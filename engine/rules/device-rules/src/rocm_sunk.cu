// RDNA 3/3.5 WMMA ragged prefill attention with sinks and bias.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_HIP)

namespace {

typedef float f32x8 __attribute__((ext_vector_type(8)));
typedef _Float16 f16x2 __attribute__((ext_vector_type(2)));
typedef _Float16 f16x16 __attribute__((ext_vector_type(16)));
typedef u32 u32x4 __attribute__((ext_vector_type(4)));
typedef u32 u32x8 __attribute__((ext_vector_type(8)));

constexpr u32 SUNK_WARPS = 4u;
constexpr u32 SUNK_BQ = SUNK_WARPS * 16u;
constexpr u32 SUNK_THREADS = SUNK_WARPS * 32u;
constexpr u32 SUNK_RD = 16u;
constexpr u32 SUNK_NONE = 0xffffffffu;
constexpr float SUNK_FLOOR = -1e30f;
constexpr float SUNK_CUT = -1e20f;
constexpr float SUNK_LOG2E = 1.4426950408889634f;

TESSERA_FN void sunk_sync() {
    asm volatile("s_waitcnt lgkmcnt(0)\ns_barrier" ::: "memory");
}

TESSERA_FN void sunk_lds_wait() {
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
}

TESSERA_FN float sunk_exp2(float x) {
    float y;
    asm("v_exp_f32 %0, %1" : "=v"(y) : "v"(x));
    return y;
}

TESSERA_FN u32 sunk_pack_f16(float a, float b) {
    float ca = fminf(fmaxf(a, -65504.0f), 65504.0f);
    float cb = fminf(fmaxf(b, -65504.0f), 65504.0f);
    auto h = __builtin_amdgcn_cvt_pkrtz(ca, cb);
    return __builtin_bit_cast(u32, h);
}

TESSERA_FN u32 sunk_kept(u32 slot, u32 pos, u32 mode, u32 param,
                         u32 pshift, u32 pmask, const u32* table) {
    if (mode == 0u) return slot * param + pos;
    if (mode == 1u) return slot * param + (pos % param);
    return (table[u64(slot) * param + (pos >> pshift)] << pshift) | (pos & pmask);
}

template <u32 D>
TESSERA_FN u32 sunk_swiz_d(u32 r, u32 c) {
    return c ^ ((r & ((D >> 4u) - 1u)) << 3u);
}

template <u32 BK>
TESSERA_FN u32 sunk_swiz(u32 d) {
    return ((d ^ (d >> 2u)) & ((BK >> 3u) - 1u)) << 3u;
}

TESSERA_FN _Float16 sunk_e4m3_f16(u32 x) {
    u32 s = (x & 0x80u) << 8u;
    u32 m = x & 0x7fu;
    _Float16 norm = __builtin_bit_cast(_Float16, static_cast<u16>(s | ((m << 7u) + 0x2000u)));
    _Float16 sub = __builtin_bit_cast(_Float16, static_cast<u16>(s | 0x1800u)) * static_cast<_Float16>(m);
    return (m < 8u) ? sub : norm;
}

template <u32 KV_FMT>
TESSERA_FN float4 sunk_load4(const u8* buf, u64 off) {
    if constexpr (KV_FMT == 2u) {
        u32 w = *reinterpret_cast<const u32*>(buf + off);
        return make_float4(
            static_cast<float>(sunk_e4m3_f16(w & 0xffu)),
            static_cast<float>(sunk_e4m3_f16((w >> 8u) & 0xffu)),
            static_cast<float>(sunk_e4m3_f16((w >> 16u) & 0xffu)),
            static_cast<float>(sunk_e4m3_f16(w >> 24u)));
    } else if constexpr (KV_FMT == 1u) {
        uint2 w = *reinterpret_cast<const uint2*>(buf + (off << 1u));
        return make_float4(
            __uint_as_float(w.x << 16u),
            __uint_as_float(w.x & 0xffff0000u),
            __uint_as_float(w.y << 16u),
            __uint_as_float(w.y & 0xffff0000u));
    }
    return *reinterpret_cast<const float4*>(buf + (off << 2u));
}

// Swizzled Q stays in LDS, K and V separate.
template <u32 D, u32 BK>
struct SunkSmem {
    _Float16 s_q[SUNK_BQ][D];
    union {
        struct {
            _Float16 s_k[BK][D];
            _Float16 s_vt[D][BK];
        } kv;
        struct {
            union {
                _Float16 s_k[BK][D];
                float rb[SUNK_WARPS][16u][16u + BK];
            } lo;
            _Float16 kr[SUNK_BQ + BK][SUNK_RD];
        } rel;
        struct {
            u32 slot_s[SUNK_BQ];
            u32 pos_s[SUNK_BQ];
            u32 from_s[SUNK_BQ];
            u32 to_s[SUNK_BQ];
        } meta;
    } stage;
};

// Loads one 16-element Q or K fragment from swizzled LDS.
template <u32 D>
TESSERA_FN f16x16 sunk_dkf(const _Float16 (&mat)[SUNK_BQ][D], u32 row, u32 ks) {
    u32x4 lo = *reinterpret_cast<const u32x4*>(&mat[row][sunk_swiz_d<D>(row, ks * 16u)]);
    u32x4 hi = *reinterpret_cast<const u32x4*>(&mat[row][sunk_swiz_d<D>(row, ks * 16u + 8u)]);
    return __builtin_bit_cast(f16x16, u32x8{lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]});
}

template <u32 D, u32 BK>
TESSERA_FN f16x16 sunk_kf(const _Float16 (&mat)[BK][D], u32 row, u32 ks) {
    u32x4 lo = *reinterpret_cast<const u32x4*>(&mat[row][sunk_swiz_d<D>(row, ks * 16u)]);
    u32x4 hi = *reinterpret_cast<const u32x4*>(&mat[row][sunk_swiz_d<D>(row, ks * 16u + 8u)]);
    return __builtin_bit_cast(f16x16, u32x8{lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]});
}

// Loads one 16-row V fragment for WMMA from swizzled LDS.
template <u32 D, u32 BK>
TESSERA_FN f16x16 sunk_vf(const SunkSmem<D, BK>& sm, u32 dt, u32 nt, u32 col16) {
    u32 d = dt * 16u + col16;
    u32 sw = sunk_swiz<BK>(d);
    u32x4 lo = *reinterpret_cast<const u32x4*>(&sm.stage.kv.s_vt[d][(nt * 16u) ^ sw]);
    u32x4 hi = *reinterpret_cast<const u32x4*>(&sm.stage.kv.s_vt[d][(nt * 16u + 8u) ^ sw]);
    u32x8 bits = {lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]};
    return __builtin_bit_cast(f16x16, bits);
}

// Stages K and V together into separate LDS tiles.
template <u32 D, u32 BK, u32 KV_FMT>
TESSERA_FN void sunk_stage_kv(
    SunkSmem<D, BK>& sm,
    const u8* k_buf,
    const u8* v_buf,
    u32 slot,
    u32 hkv,
    u32 kv_heads,
    u32 k0,
    u32 kv_end,
    u32 kept_mode,
    u32 kept_param,
    u32 page_shift,
    u32 page_mask,
    const u32* page_table,
    u32 tid) {
    constexpr u32 VECS = D / 4u;
    constexpr u32 TOT = BK * VECS;
    u32 kt = (k0 < kv_end) ? ((kv_end - k0 < BK) ? (kv_end - k0) : BK) : 0u;
    #pragma nounroll
    for (u32 idx = tid; idx < TOT; idx += SUNK_THREADS) {
        u32 kr = idx / VECS;
        u32 kc = (idx % VECS) * 4u;
        float4 kf = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 vf = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (kr < kt) {
            u32 row = sunk_kept(
                slot, k0 + kr, kept_mode, kept_param, page_shift, page_mask, page_table);
            u64 off = (u64(row) * kv_heads + hkv) * u64(D) + kc;
            kf = sunk_load4<KV_FMT>(k_buf, off);
            vf = sunk_load4<KV_FMT>(v_buf, off);
        }
        u32 k01 = sunk_pack_f16(kf.x, kf.y);
        u32 k23 = sunk_pack_f16(kf.z, kf.w);
        *reinterpret_cast<uint2*>(&sm.stage.kv.s_k[kr][sunk_swiz_d<D>(kr, kc)]) =
            make_uint2(k01, k23);
        f16x2 v01 = __builtin_bit_cast(f16x2, sunk_pack_f16(vf.x, vf.y));
        f16x2 v23 = __builtin_bit_cast(f16x2, sunk_pack_f16(vf.z, vf.w));
        sm.stage.kv.s_vt[kc][kr ^ sunk_swiz<BK>(kc)] = v01[0];
        sm.stage.kv.s_vt[kc + 1u][kr ^ sunk_swiz<BK>(kc + 1u)] = v01[1];
        sm.stage.kv.s_vt[kc + 2u][kr ^ sunk_swiz<BK>(kc + 2u)] = v23[0];
        sm.stage.kv.s_vt[kc + 3u][kr ^ sunk_swiz<BK>(kc + 3u)] = v23[1];
    }
}

// Stages one K tile and optional Toeplitz rel_proj rows.
template <u32 D, u32 BK, u32 KV_FMT>
TESSERA_FN void sunk_stage_k(
    SunkSmem<D, BK>& sm,
    const u8* k_buf,
    const u8* rel_b,
    u32 slot,
    u32 hkv,
    u32 kv_heads,
    u32 k0,
    u32 kv_end,
    u32 kept_mode,
    u32 kept_param,
    u32 page_shift,
    u32 page_mask,
    const u32* page_table,
    bool use_toep,
    int d_base,
    u32 rel_win,
    u32 rel_mode,
    u32 tid) {
    constexpr u32 VECS = D / 4u;
    constexpr u32 TOT = BK * VECS;
    u32 kt = (k0 < kv_end) ? ((kv_end - k0 < BK) ? (kv_end - k0) : BK) : 0u;
    #pragma nounroll
    for (u32 idx = tid; idx < TOT; idx += SUNK_THREADS) {
        u32 kr = idx / VECS;
        u32 kc = (idx % VECS) * 4u;
        float4 kf = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (kr < kt) {
            u32 row = sunk_kept(
                slot, k0 + kr, kept_mode, kept_param, page_shift, page_mask, page_table);
            u64 off = (u64(row) * kv_heads + hkv) * u64(D) + kc;
            kf = sunk_load4<KV_FMT>(k_buf, off);
        }
        u32 k01 = sunk_pack_f16(kf.x, kf.y);
        u32 k23 = sunk_pack_f16(kf.z, kf.w);
        *reinterpret_cast<uint2*>(&sm.stage.rel.lo.s_k[kr][sunk_swiz_d<D>(kr, kc)]) =
            make_uint2(k01, k23);
    }
    if (use_toep && tid < (SUNK_BQ + BK)) {
        int dist = d_base + int(tid);
        u32x8 bits = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        if (dist >= 0 && dist < int(rel_win)) {
            u64 base = u64(dist) * SUNK_RD;
            #pragma unroll
            for (u32 i = 0u; i < 4u; i++) {
                float4 rv = (rel_mode == 1u)
                    ? sunk_load4<1u>(rel_b, base + i * 4u)
                    : sunk_load4<0u>(rel_b, base + i * 4u);
                bits[i * 2u] = sunk_pack_f16(rv.x, rv.y);
                bits[i * 2u + 1u] = sunk_pack_f16(rv.z, rv.w);
            }
        }
        *reinterpret_cast<u32x8*>(&sm.stage.rel.kr[tid][0]) = bits;
    }
}

// Stages one V tile into swizzled LDS.
template <u32 D, u32 BK, u32 KV_FMT>
TESSERA_FN void sunk_stage_v(
    SunkSmem<D, BK>& sm,
    const u8* v_buf,
    u32 slot,
    u32 hkv,
    u32 kv_heads,
    u32 k0,
    u32 kv_end,
    u32 kept_mode,
    u32 kept_param,
    u32 page_shift,
    u32 page_mask,
    const u32* page_table,
    u32 tid) {
    constexpr u32 VECS = D / 4u;
    constexpr u32 TOT = BK * VECS;
    u32 kt = (k0 < kv_end) ? ((kv_end - k0 < BK) ? (kv_end - k0) : BK) : 0u;
    #pragma nounroll
    for (u32 idx = tid; idx < TOT; idx += SUNK_THREADS) {
        u32 kr = idx / VECS;
        u32 kc = (idx % VECS) * 4u;
        float4 vf = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (kr < kt) {
            u32 row = sunk_kept(
                slot, k0 + kr, kept_mode, kept_param, page_shift, page_mask, page_table);
            u64 off = (u64(row) * kv_heads + hkv) * u64(D) + kc;
            vf = sunk_load4<KV_FMT>(v_buf, off);
        }
        f16x2 v01 = __builtin_bit_cast(f16x2, sunk_pack_f16(vf.x, vf.y));
        f16x2 v23 = __builtin_bit_cast(f16x2, sunk_pack_f16(vf.z, vf.w));
        sm.stage.kv.s_vt[kc][kr ^ sunk_swiz<BK>(kc)] = v01[0];
        sm.stage.kv.s_vt[kc + 1u][kr ^ sunk_swiz<BK>(kc + 1u)] = v01[1];
        sm.stage.kv.s_vt[kc + 2u][kr ^ sunk_swiz<BK>(kc + 2u)] = v23[0];
        sm.stage.kv.s_vt[kc + 3u][kr ^ sunk_swiz<BK>(kc + 3u)] = v23[1];
    }
}

// Computes dot(r_row, rel_proj[dist]) when positions are non-contiguous.
TESSERA_FN float sunk_rel_dot(
    const float* rel_a, const u8* rel_b, u64 q_off, u32 dist, u32 rel_mode) {
    u64 k_off = u64(dist) * SUNK_RD;
    float sum = 0.0f;
    #pragma nounroll
    for (u32 i = 0u; i < 4u; i++) {
        float4 qa = *reinterpret_cast<const float4*>(rel_a + q_off + i * 4u);
        float4 kb = (rel_mode == 1u)
            ? sunk_load4<1u>(rel_b, k_off + i * 4u)
            : sunk_load4<0u>(rel_b, k_off + i * 4u);
        sum = fmaf(qa.x, kb.x, fmaf(qa.y, kb.y, fmaf(qa.z, kb.z, fmaf(qa.w, kb.w, sum))));
    }
    return sum * SUNK_LOG2E;
}

template <u32 D, u32 BK, u32 KV_FMT, bool HAS_REL>
TESSERA_FN void sunk_rocm_body(
    const float* q,
    const u8* k_buf,
    const u8* v_buf,
    const u32* slots,
    const u32* positions,
    const float* sinks,
    const float* rel_a,
    const u8* rel_b,
    const u32* page_table,
    float* out,
    float scale,
    u32 rows,
    u32 keys,
    u32 heads,
    u32 kv_heads,
    u32 before,
    u32 after,
    u32 sink_mode,
    u32 rel_win,
    u32 rel_mode,
    u32 kept_mode,
    u32 kept_param,
    u32 page_shift,
    u32 page_mask) {
    constexpr u32 KS = D / 16u;
    constexpr u32 DT = D / 16u;
    constexpr u32 NT_K = BK / 16u;

    __shared__ alignas(16) SunkSmem<D, BK> sm;

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 col16 = lane & 15u;
    u32 half = lane >> 4u;

    // Group GQA sibling heads, longest-window blocks first.
    u32 n_qblk = (rows + SUNK_BQ - 1u) / SUNK_BQ;
    if (n_qblk == 0u) return;
    u32 gqa = heads / kv_heads;
    u32 hkv = blockIdx.x / (n_qblk * gqa);
    if (hkv >= kv_heads) return;
    u32 rem = blockIdx.x % (n_qblk * gqa);
    u32 q_blk = (n_qblk - 1u) - (rem / gqa);
    u32 hq = hkv * gqa + (rem % gqa);
    u32 q0 = q_blk * SUNK_BQ;
    u32 live_q = (q0 < rows) ? ((rows - q0 < SUNK_BQ) ? (rows - q0) : SUNK_BQ) : 0u;
    if (live_q == 0u) return;

    if (tid < SUNK_BQ) {
        sm.stage.meta.slot_s[tid] = (tid < live_q) ? slots[q0 + tid] : SUNK_NONE;
    }

    // Stage scaled Q once into bank-conflict-free swizzled LDS.
    float sc_l2 = scale * SUNK_LOG2E;
    constexpr u32 Q_VECS = D / 4u;
    constexpr u32 Q_TOT = SUNK_BQ * Q_VECS;
    #pragma nounroll
    for (u32 idx = tid; idx < Q_TOT; idx += SUNK_THREADS) {
        u32 qr = idx / Q_VECS;
        u32 qc = (idx % Q_VECS) * 4u;
        u32 q01 = 0u;
        u32 q23 = 0u;
        if (qr < live_q) {
            const float* qp = q + (u64(q0 + qr) * heads + hq) * u64(D) + qc;
            float4 fv = *reinterpret_cast<const float4*>(qp);
            q01 = sunk_pack_f16(fv.x * sc_l2, fv.y * sc_l2);
            q23 = sunk_pack_f16(fv.z * sc_l2, fv.w * sc_l2);
        }
        *reinterpret_cast<uint2*>(&sm.s_q[qr][sunk_swiz_d<D>(qr, qc)]) = make_uint2(q01, q23);
    }
    sunk_sync();

    u32 slot0 = sm.stage.meta.slot_s[0];
    bool same_slot = true;
    for (u32 j = 1u; j < live_q; j++) {
        if (sm.stage.meta.slot_s[j] != slot0) same_slot = false;
    }
    u32 max_passes = same_slot ? 1u : live_q;

    u32 q_local = warp * 16u + col16;
    u32 my_row = q0 + q_local;
    u32 sel0 = (half == 0u) ? 0x05040100u : 0x01000504u;
    u32 sel1 = (half == 0u) ? 0x07060302u : 0x03020706u;

    for (u32 pass = 0u; pass < max_passes; pass++) {
        if (pass > 0u) {
            if (tid < SUNK_BQ) {
                sm.stage.meta.slot_s[tid] = (tid < live_q) ? slots[q0 + tid] : SUNK_NONE;
            }
            sunk_sync();
        }
        u32 slot = sm.stage.meta.slot_s[pass];
        if (slot != SUNK_NONE) {
            for (u32 j = 0u; j < pass; j++) {
                if (sm.stage.meta.slot_s[j] == slot) slot = SUNK_NONE;
            }
        }
        if (slot == SUNK_NONE) continue;

        if (tid < SUNK_BQ) {
            bool mine = (tid < live_q) && (sm.stage.meta.slot_s[tid] == slot);
            u32 p = mine ? positions[q0 + tid] : 0u;
            u32 rf = (p > before) ? (p - before) : 0u;
            u32 rt = (u64(p) + u64(after) < u64(keys)) ? (p + after + 1u) : keys;
            sm.stage.meta.pos_s[tid] = p;
            sm.stage.meta.from_s[tid] = mine ? rf : 0u;
            sm.stage.meta.to_s[tid] = mine ? rt : 0u;
        }
        sunk_sync();

        u32 my_from = sm.stage.meta.from_s[q_local];
        u32 my_to = sm.stage.meta.to_s[q_local];
        u32 my_pos = sm.stage.meta.pos_s[q_local];
        bool my_active = (my_row < rows) && (sm.stage.meta.slot_s[q_local] == slot);

        // Compute warp and block KV spans plus Toeplitz contiguity.
        u32 kv_start = keys;
        u32 kv_end = 0u;
        int block_p0 = 0;
        bool have_p = false;
        bool contig = (rel_mode > 0u) && (rel_win > 0u);
        #pragma nounroll
        for (u32 r = 0u; r < SUNK_BQ; r++) {
            u32 rf = sm.stage.meta.from_s[r];
            u32 rt = sm.stage.meta.to_s[r];
            if (rt > rf) {
                if (rf < kv_start) kv_start = rf;
                if (rt > kv_end) kv_end = rt;
                int p0 = int(sm.stage.meta.pos_s[r]) - int(r);
                if (!have_p) {
                    block_p0 = p0;
                    have_p = true;
                } else if (p0 != block_p0) {
                    contig = false;
                }
            }
        }
        u32 w_lo = keys;
        u32 w_hi = 0u;
        u32 w_max_f = 0u;
        u32 w_min_t = 0xffffffffu;
        #pragma nounroll
        for (u32 r = 0u; r < 16u; r++) {
            u32 idx = warp * 16u + r;
            u32 rf = sm.stage.meta.from_s[idx];
            u32 rt = sm.stage.meta.to_s[idx];
            if (rt > rf) {
                if (rf < w_lo) w_lo = rf;
                if (rt > w_hi) w_hi = rt;
            }
            if (idx < live_q) {
                if (rf > w_max_f) w_max_f = rf;
                if (rt < w_min_t) w_min_t = rt;
            }
        }
        // Release stage.meta before K-loop writes stage.kv.
        sunk_sync();

        f32x8 o_acc[DT];
        #pragma unroll
        for (u32 dt = 0u; dt < DT; dt++) o_acc[dt] = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};
        float m_max = SUNK_FLOOR;
        float l_sum = 0.0f;

        for (u32 k0 = kv_start; k0 < kv_end; k0 += BK) {
            int d_base = HAS_REL ? (block_p0 - int(k0 + BK - 1u)) : 0;
            bool use_toep = HAS_REL && contig && (d_base + int(SUNK_BQ + BK) > 0) &&
                            (d_base < int(rel_win));
            bool block_rel = HAS_REL && (rel_win > 0u) && (!contig || d_base < int(rel_win));
            bool warp_on = (w_lo < w_hi) && (k0 + BK > w_lo) && (k0 < w_hi);

            if (!HAS_REL || (!use_toep && !block_rel)) {
                // Fast 2-barrier path: stage K and V together.
                sunk_stage_kv<D, BK, KV_FMT>(
                    sm, k_buf, v_buf, slot, hkv, kv_heads, k0, kv_end, kept_mode, kept_param,
                    page_shift, page_mask, page_table, tid);
                sunk_sync();
            } else if constexpr (HAS_REL) {
                sunk_stage_k<D, BK, KV_FMT>(
                    sm, k_buf, rel_b, slot, hkv, kv_heads, k0, kv_end, kept_mode, kept_param,
                    page_shift, page_mask, page_table, use_toep, d_base, rel_win, rel_mode, tid);
                sunk_sync();
            }

            f32x8 sc[NT_K];
            #pragma unroll
            for (u32 nt = 0u; nt < NT_K; nt++) sc[nt] = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};
            if (warp_on) {
                #pragma nounroll
                for (u32 ks = 0u; ks < KS; ks++) {
                    f16x16 qf = sunk_dkf<D>(sm.s_q, q_local, ks);
                    #pragma unroll
                    for (u32 nt = 0u; nt < NT_K; nt++) {
                        f16x16 kf = sunk_kf<D, BK>(sm.stage.kv.s_k, nt * 16u + col16, ks);
                        sc[nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kf, qf, sc[nt]);
                    }
                }
            }

            if (HAS_REL && (use_toep || block_rel)) {
                if constexpr (HAS_REL) {
                    sunk_sync();
                    if (use_toep) {
                        if (warp_on) {
                            u32x8 rw = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
                            if (my_row < rows) {
                                const float* rp = rel_a + (u64(my_row) * heads + hq) * SUNK_RD;
                                #pragma nounroll
                                for (u32 i = 0u; i < 4u; i++) {
                                    float4 rv = *reinterpret_cast<const float4*>(rp + i * 4u);
                                    rw[i * 2u] =
                                        sunk_pack_f16(rv.x * SUNK_LOG2E, rv.y * SUNK_LOG2E);
                                    rw[i * 2u + 1u] =
                                        sunk_pack_f16(rv.z * SUNK_LOG2E, rv.w * SUNK_LOG2E);
                                }
                            }
                            f16x16 r_frag = __builtin_bit_cast(f16x16, rw);
                            #pragma nounroll
                            for (u32 rt = 0u; rt < (16u + BK) / 16u; rt++) {
                                f16x16 kr_f = *reinterpret_cast<const f16x16*>(
                                    &sm.stage.rel.kr[warp * 16u + rt * 16u + col16][0]);
                                f32x8 rb_one = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                                    kr_f, r_frag, (f32x8){0, 0, 0, 0, 0, 0, 0, 0});
                                #pragma nounroll
                                for (u32 e = 0u; e < 8u; e++) {
                                    sm.stage.rel.lo.rb[warp][col16][rt * 16u + 2u * e + half] =
                                        rb_one[e];
                                }
                            }
                            sunk_lds_wait();
                            bool all_in = (k0 >= w_max_f) && (k0 + BK <= w_min_t);
                            u32 rb_off = (BK - 1u) + col16 - half;
                            asm volatile("" : "+v"(rb_off));
                            #pragma unroll
                            for (u32 nt = 0u; nt < NT_K; nt++) {
                                #pragma nounroll
                                for (u32 e = 0u; e < 8u; e++) {
                                    u32 k_off = nt * 16u + 2u * e + half;
                                    u32 kp = k0 + k_off;
                                    bool seen =
                                        my_active && (all_in || (kp >= my_from && kp < my_to));
                                    if (!seen) {
                                        sc[nt][e] = SUNK_FLOOR;
                                    } else if (kp <= my_pos && (my_pos - kp) < rel_win) {
                                        sc[nt][e] += sm.stage.rel.lo.rb[warp][col16]
                                                                       [rb_off - (nt * 16u + 2u * e)];
                                    }
                                }
                            }
                        }
                    } else if (warp_on) {
                        bool all_in = (k0 >= w_max_f) && (k0 + BK <= w_min_t);
                        u64 my_list = u64(my_row) * heads + hq;
                        #pragma unroll
                        for (u32 nt = 0u; nt < NT_K; nt++) {
                            #pragma unroll
                            for (u32 e = 0u; e < 8u; e++) {
                                sm.stage.rel.lo.rb[warp][col16][nt * 16u + 2u * e + half] =
                                    sc[nt][e];
                            }
                        }
                        sunk_lds_wait();
                        #pragma nounroll
                        for (u32 idx = 0u; idx < BK / 2u; idx++) {
                            u32 k_off = idx * 2u + half;
                            u32 kp = k0 + k_off;
                            bool seen = my_active && (all_in || (kp >= my_from && kp < my_to));
                            if (!seen) {
                                sm.stage.rel.lo.rb[warp][col16][k_off] = SUNK_FLOOR;
                            } else if (kp <= my_pos && (my_pos - kp) < rel_win) {
                                float add = (rel_mode == 0u)
                                    ? (rel_a[my_list * rel_win + (my_pos - kp)] * SUNK_LOG2E)
                                    : sunk_rel_dot(
                                        rel_a, rel_b, my_list * SUNK_RD, my_pos - kp, rel_mode);
                                sm.stage.rel.lo.rb[warp][col16][k_off] += add;
                            }
                        }
                        sunk_lds_wait();
                        #pragma unroll
                        for (u32 nt = 0u; nt < NT_K; nt++) {
                            #pragma unroll
                            for (u32 e = 0u; e < 8u; e++) {
                                sc[nt][e] =
                                    sm.stage.rel.lo.rb[warp][col16][nt * 16u + 2u * e + half];
                            }
                        }
                    }
                    sunk_sync();
                    sunk_stage_v<D, BK, KV_FMT>(
                        sm, v_buf, slot, hkv, kv_heads, k0, kv_end, kept_mode, kept_param,
                        page_shift, page_mask, page_table, tid);
                    sunk_sync();
                }
            } else if (warp_on) {
                bool all_in = (k0 >= w_max_f) && (k0 + BK <= w_min_t);
                if (!all_in || !my_active) {
                    #pragma unroll
                    for (u32 nt = 0u; nt < NT_K; nt++) {
                        #pragma unroll
                        for (u32 e = 0u; e < 8u; e++) {
                            u32 kp = k0 + nt * 16u + 2u * e + half;
                            if (!my_active || kp < my_from || kp >= my_to) {
                                sc[nt][e] = SUNK_FLOOR;
                            }
                        }
                    }
                }
            }

            if (warp_on) {
                float rm = SUNK_FLOOR;
                #pragma unroll
                for (u32 nt = 0u; nt < NT_K; nt++) {
                    float a0 = fmaxf(fmaxf(sc[nt][0], sc[nt][1]), fmaxf(sc[nt][2], sc[nt][3]));
                    float a1 = fmaxf(fmaxf(sc[nt][4], sc[nt][5]), fmaxf(sc[nt][6], sc[nt][7]));
                    rm = fmaxf(rm, fmaxf(a0, a1));
                }
                rm = fmaxf(rm, __shfl_xor(rm, 16));
                float m_new = fmaxf(m_max, rm);
                float m_safe = (m_new > SUNK_CUT) ? m_new : 0.0f;
                float alpha = (m_max > SUNK_CUT) ? sunk_exp2(m_max - m_safe) : 0.0f;
                #pragma unroll
                for (u32 dt = 0u; dt < DT; dt++) {
                    #pragma unroll
                    for (u32 e = 0u; e < 8u; e++) o_acc[dt][e] *= alpha;
                }

                float rsum = 0.0f;
                #pragma unroll
                for (u32 nt = 0u; nt < NT_K; nt++) {
                    asm volatile("" ::: "memory");
                    f32x8 s = sc[nt];
                    float p0 = (s[0] > SUNK_CUT) ? sunk_exp2(s[0] - m_safe) : 0.0f;
                    float p1 = (s[1] > SUNK_CUT) ? sunk_exp2(s[1] - m_safe) : 0.0f;
                    float p2 = (s[2] > SUNK_CUT) ? sunk_exp2(s[2] - m_safe) : 0.0f;
                    float p3 = (s[3] > SUNK_CUT) ? sunk_exp2(s[3] - m_safe) : 0.0f;
                    float p4 = (s[4] > SUNK_CUT) ? sunk_exp2(s[4] - m_safe) : 0.0f;
                    float p5 = (s[5] > SUNK_CUT) ? sunk_exp2(s[5] - m_safe) : 0.0f;
                    float p6 = (s[6] > SUNK_CUT) ? sunk_exp2(s[6] - m_safe) : 0.0f;
                    float p7 = (s[7] > SUNK_CUT) ? sunk_exp2(s[7] - m_safe) : 0.0f;
                    rsum += ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7));
                    u32 u0 = __builtin_bit_cast(u32, __builtin_amdgcn_cvt_pkrtz(p0, p1));
                    u32 u1 = __builtin_bit_cast(u32, __builtin_amdgcn_cvt_pkrtz(p2, p3));
                    u32 u2 = __builtin_bit_cast(u32, __builtin_amdgcn_cvt_pkrtz(p4, p5));
                    u32 u3 = __builtin_bit_cast(u32, __builtin_amdgcn_cvt_pkrtz(p6, p7));
                    u32 q0p = __shfl_xor(u0, 16);
                    u32 q1p = __shfl_xor(u1, 16);
                    u32 q2p = __shfl_xor(u2, 16);
                    u32 q3p = __shfl_xor(u32(u3), 16);
                    u32x8 pw = {
                        __builtin_amdgcn_perm(q0p, u0, sel0), __builtin_amdgcn_perm(q0p, u0, sel1),
                        __builtin_amdgcn_perm(q1p, u1, sel0), __builtin_amdgcn_perm(q1p, u1, sel1),
                        __builtin_amdgcn_perm(q2p, u2, sel0), __builtin_amdgcn_perm(q2p, u2, sel1),
                        __builtin_amdgcn_perm(q3p, u3, sel0), __builtin_amdgcn_perm(q3p, u3, sel1),
                    };
                    f16x16 pf = __builtin_bit_cast(f16x16, pw);
                    asm volatile("" ::: "memory");
                    #pragma unroll
                    for (u32 dt = 0u; dt < DT; dt++) {
                        f16x16 vf = sunk_vf<D, BK>(sm, dt, nt, col16);
                        o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(vf, pf, o_acc[dt]);
                        asm volatile("" ::: "memory");
                    }
                }
                rsum += __shfl_xor(rsum, 16);
                l_sum = fmaf(l_sum, alpha, rsum);
                m_max = m_new;
            }
            if (k0 + BK < kv_end) sunk_sync();
        }

        if (my_active) {
            float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
            if (sink_mode > 0u && l_sum > 0.0f) {
                u64 list = u64(my_row) * heads + hq;
                u64 sat = (sink_mode == 1u) ? u64(hq) : list;
                float sk = sinks[sat];
                if (__float_as_uint(sk) != 0xff800000u) {
                    float sk2 = sk * SUNK_LOG2E;
                    float m_all = fmaxf(m_max, sk2);
                    float sc_o = sunk_exp2(m_max - m_all);
                    float sc_s = sunk_exp2(sk2 - m_all);
                    float denom = fmaf(l_sum, sc_o, sc_s);
                    inv = (denom > 0.0f) ? (sc_o / denom) : 0.0f;
                }
            }
            float* op = out + (u64(my_row) * heads + hq) * u64(D);
            #pragma unroll
            for (u32 dt = 0u; dt < DT; dt++) {
                #pragma unroll
                for (u32 e = 0u; e < 8u; e++) {
                    op[dt * 16u + 2u * e + half] = o_acc[dt][e] * inv;
                }
            }
        }
        if (pass + 1u < max_passes) sunk_sync();
    }
}

}  // namespace

#define ROCM_SUNK_ENTRY(NAME, DIM, BK, MIN_CTA, FMT, REL)                                     \
extern "C" __global__ __launch_bounds__(128, MIN_CTA) void NAME(                              \
    const float* q, const u8* k_buf, const u8* v_buf,                                         \
    const u32* slots, const u32* positions, const float* sinks,                               \
    const float* rel_a, const u8* rel_b, const u32* page_table, float* out,                   \
    float scale, u32 rows, u32 keys, u32 heads, u32 kv_heads,                                 \
    u32 before, u32 after, u32 sink_mode, u32 rel_win, u32 rel_mode,                          \
    u32 kept_mode, u32 kept_param, u32 page_shift, u32 page_mask) {                           \
    sunk_rocm_body<DIM, BK, FMT, REL>(                                                        \
        q, k_buf, v_buf, slots, positions, sinks, rel_a, rel_b, page_table, out,              \
        scale, rows, keys, heads, kv_heads, before, after, sink_mode,                         \
        rel_win, rel_mode, kept_mode, kept_param, page_shift, page_mask);                     \
}

ROCM_SUNK_ENTRY(rocm_flash_sunk_64_f32, 64u, 32u, 2, 0u, false)
ROCM_SUNK_ENTRY(rocm_flash_sunk_64_bf16, 64u, 32u, 2, 1u, false)
ROCM_SUNK_ENTRY(rocm_flash_sunk_64_fp8, 64u, 32u, 2, 2u, false)
ROCM_SUNK_ENTRY(rocm_flash_sunk_128_f32, 128u, 32u, 2, 0u, false)
ROCM_SUNK_ENTRY(rocm_flash_sunk_128_bf16, 128u, 32u, 2, 1u, false)
ROCM_SUNK_ENTRY(rocm_flash_sunk_128_fp8, 128u, 32u, 2, 2u, false)
ROCM_SUNK_ENTRY(rocm_flash_sunk_256_f32, 256u, 16u, 1, 0u, false)
ROCM_SUNK_ENTRY(rocm_flash_sunk_256_bf16, 256u, 16u, 1, 1u, false)
ROCM_SUNK_ENTRY(rocm_flash_sunk_256_fp8, 256u, 16u, 1, 2u, false)
ROCM_SUNK_ENTRY(rocm_flash_sunk_64_f32_rel, 64u, 32u, 2, 0u, true)
ROCM_SUNK_ENTRY(rocm_flash_sunk_64_bf16_rel, 64u, 32u, 2, 1u, true)
ROCM_SUNK_ENTRY(rocm_flash_sunk_64_fp8_rel, 64u, 32u, 2, 2u, true)
ROCM_SUNK_ENTRY(rocm_flash_sunk_128_f32_rel, 128u, 32u, 2, 0u, true)
ROCM_SUNK_ENTRY(rocm_flash_sunk_128_bf16_rel, 128u, 32u, 2, 1u, true)
ROCM_SUNK_ENTRY(rocm_flash_sunk_128_fp8_rel, 128u, 32u, 2, 2u, true)
ROCM_SUNK_ENTRY(rocm_flash_sunk_256_f32_rel, 256u, 16u, 1, 0u, true)
ROCM_SUNK_ENTRY(rocm_flash_sunk_256_bf16_rel, 256u, 16u, 1, 1u, true)
ROCM_SUNK_ENTRY(rocm_flash_sunk_256_fp8_rel, 256u, 16u, 1, 2u, true)

#endif  // defined(TESSERA_HIP)
