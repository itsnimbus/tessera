// RDNA 3/3.5 WMMA ragged prefill attention with sinks and bias.

#include <tessera/1/core>
#include "rocm_flash.cuh"

using namespace tessera;

#if defined(TESSERA_HIP)

namespace {

typedef flash_f32x8 f32x8;
typedef flash_f16x16 f16x16;
typedef flash_u32x8 u32x8;

constexpr u32 SUNK_WARPS = 4u;
constexpr u32 SUNK_BQ = SUNK_WARPS * 16u;
constexpr u32 SUNK_THREADS = SUNK_WARPS * 32u;
constexpr u32 SUNK_NONE = 0xffffffffu;

template <u32 D>
TESSERA_FN u32 sunk_swiz_d(u32 r, u32 c) {
    return c ^ ((r & ((D >> 4u) - 1u)) << 3u);
}

template <u32 D, u32 BK>
struct SunkRelStage {
    union {
        _Float16 s_k[BK][D];
        float rb[SUNK_WARPS][16u][16u + BK];
    } lo;
    _Float16 kr[SUNK_BQ + BK][FLASH_RD];
};

struct SunkNoRel {};

template <bool HAS_REL, u32 D, u32 BK>
struct SunkRelPick {
    using type = SunkRelStage<D, BK>;
};

template <u32 D, u32 BK>
struct SunkRelPick<false, D, BK> {
    using type = SunkNoRel;
};

// Swizzled Q stays in LDS, K and V separate.
template <u32 D, bool HAS_REL>
struct SunkSmem {
    static constexpr u32 BK = flash_bk<D>();
    _Float16 s_q[SUNK_BQ][D];
    union {
        struct {
            _Float16 s_k[BK][D];
            _Float16 s_vt[D][BK];
        } kv;
        typename SunkRelPick<HAS_REL, D, BK>::type rel;
        struct {
            u32 slot_s[SUNK_BQ];
            u32 pos_s[SUNK_BQ];
            u32 from_s[SUNK_BQ];
            u32 to_s[SUNK_BQ];
        } meta;
    } stage;
};

// Loads one 16-element Q or K fragment from swizzled LDS.
template <u32 R, u32 D>
TESSERA_FN f16x16 sunk_frag(const _Float16 (&mat)[R][D], u32 row, u32 ks) {
    flash_u32x4 lo = *reinterpret_cast<const flash_u32x4*>(&mat[row][sunk_swiz_d<D>(row, ks * 16u)]);
    flash_u32x4 hi =
        *reinterpret_cast<const flash_u32x4*>(&mat[row][sunk_swiz_d<D>(row, ks * 16u + 8u)]);
    return __builtin_bit_cast(
        f16x16, u32x8{lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]});
}

// Scores one 16-query warp tile from swizzled Q and K.
template <u32 D, u32 NT_K, u32 BQ, u32 BK>
TESSERA_FN void sunk_qk(const _Float16 (&s_q)[BQ][D], const _Float16 (&s_k)[BK][D], u32 q_local,
                        u32 col16, bool on, f32x8 sc[NT_K]) {
    #pragma unroll
    for (u32 nt = 0u; nt < NT_K; nt++) sc[nt] = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};
    if (!on) return;
    #pragma nounroll
    for (u32 ks = 0u; ks < D / 16u; ks++) {
        f16x16 qf = sunk_frag<BQ, D>(s_q, q_local, ks);
        #pragma unroll
        for (u32 nt = 0u; nt < NT_K; nt++) {
            f16x16 kf = sunk_frag<BK, D>(s_k, nt * 16u + col16, ks);
            sc[nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kf, qf, sc[nt]);
        }
    }
}

// Stages K, V^T, or both into swizzled LDS tiles.
template <u32 D, u32 BK, u32 KV_FMT, bool DO_K, bool DO_V>
TESSERA_FN void sunk_stage(
    _Float16 (&s_k)[BK][D],
    _Float16 (&s_vt)[D][BK],
    const u8* k_buf,
    const u8* v_buf,
    const FlashKept& kept,
    u32 slot,
    u32 hkv,
    u32 kv_heads,
    u32 k0,
    u32 kv_end,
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
            u64 off = (u64(kept.row(slot, k0 + kr)) * kv_heads + hkv) * u64(D) + kc;
            if constexpr (DO_K) kf = flash_load4<KV_FMT>(k_buf, off);
            if constexpr (DO_V) vf = flash_load4<KV_FMT>(v_buf, off);
        }
        if constexpr (DO_K) {
            u32 k01 = flash_pack_f16(kf.x, kf.y);
            u32 k23 = flash_pack_f16(kf.z, kf.w);
            *reinterpret_cast<uint2*>(&s_k[kr][sunk_swiz_d<D>(kr, kc)]) = make_uint2(k01, k23);
        }
        if constexpr (DO_V) {
            flash_store_vt<D, BK>(
                s_vt, kr, kc, flash_pack_f16(vf.x, vf.y), flash_pack_f16(vf.z, vf.w));
        }
    }
}

// Stages Toeplitz rel_proj rows into LDS.
template <u32 BK>
TESSERA_FN void sunk_stage_kr(
    _Float16 (&kr)[SUNK_BQ + BK][FLASH_RD],
    const u8* rel_b,
    bool use_toep,
    int d_base,
    u32 rel_win,
    u32 rel_mode,
    u32 tid) {
    if (!use_toep || tid >= (SUNK_BQ + BK)) return;
    int dist = d_base + int(tid);
    u32x8 bits = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    if (dist >= 0 && dist < int(rel_win)) {
        u64 base = u64(dist) * FLASH_RD;
        #pragma unroll
        for (u32 i = 0u; i < 4u; i++) {
            float4 rv = (rel_mode == 1u)
                ? flash_load4<1u>(rel_b, base + i * 4u)
                : flash_load4<0u>(rel_b, base + i * 4u);
            bits[i * 2u] = flash_pack_f16(rv.x, rv.y);
            bits[i * 2u + 1u] = flash_pack_f16(rv.z, rv.w);
        }
    }
    *reinterpret_cast<u32x8*>(&kr[tid][0]) = bits;
}

// Applies Toeplitz relative bias and masks scores in place.
template <u32 BK, u32 NT_K, u32 RT>
TESSERA_FN void sunk_toep_bias(
    const _Float16 (&kr)[SUNK_BQ + BK][FLASH_RD],
    float (&rb)[16u][16u + BK],
    f32x8 sc[NT_K],
    const float* rel_a,
    const FlashRow& row,
    u32 my_row,
    u32 rows,
    u32 k0,
    bool all_in,
    u32 rel_win,
    u32 warp,
    u32 col16,
    u32 half) {
    u32x8 rw = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    if (my_row < rows) {
        const float* rp = rel_a + row.list * FLASH_RD;
        #pragma nounroll
        for (u32 i = 0u; i < 4u; i++) {
            float4 rv = *reinterpret_cast<const float4*>(rp + i * 4u);
            rw[i * 2u] = flash_pack_f16(rv.x * FLASH_LOG2E, rv.y * FLASH_LOG2E);
            rw[i * 2u + 1u] = flash_pack_f16(rv.z * FLASH_LOG2E, rv.w * FLASH_LOG2E);
        }
    }
    f16x16 r_frag = __builtin_bit_cast(f16x16, rw);
    #pragma nounroll
    for (u32 rt = 0u; rt < RT; rt++) {
        f16x16 kr_f = *reinterpret_cast<const f16x16*>(&kr[warp * 16u + rt * 16u + col16][0]);
        f32x8 rb_one = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
            kr_f, r_frag, (f32x8){0, 0, 0, 0, 0, 0, 0, 0});
        #pragma nounroll
        for (u32 e = 0u; e < 8u; e++) rb[col16][rt * 16u + 2u * e + half] = rb_one[e];
    }
    flash_lds_wait();
    u32 rb_off = (BK - 1u) + col16 - half;
    asm volatile("" : "+v"(rb_off));
    #pragma unroll
    for (u32 nt = 0u; nt < NT_K; nt++) {
        #pragma nounroll
        for (u32 e = 0u; e < 8u; e++) {
            u32 k_off = nt * 16u + 2u * e + half;
            u32 kp = k0 + k_off;
            bool seen = row.active && (all_in || (kp >= row.from && kp < row.to));
            if (!seen) {
                sc[nt][e] = FLASH_FLOOR;
            } else if (kp <= row.pos && (row.pos - kp) < rel_win) {
                sc[nt][e] += rb[col16][rb_off - (nt * 16u + 2u * e)];
            }
        }
    }
}

template <u32 D, u32 KV_FMT, bool HAS_REL>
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
    constexpr u32 DT = D / 16u;
    constexpr u32 BK = SunkSmem<D, HAS_REL>::BK;
    constexpr u32 NT_K = BK / 16u;
    constexpr u32 RT = (16u + BK) / 16u;

    alignas(16) __shared__ SunkSmem<D, HAS_REL> sm;
    FlashKept kept{kept_mode, kept_param, page_shift, page_mask, page_table};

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
    float sc_l2 = scale * FLASH_LOG2E;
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
            q01 = flash_pack_f16(fv.x * sc_l2, fv.y * sc_l2);
            q23 = flash_pack_f16(fv.z * sc_l2, fv.w * sc_l2);
        }
        *reinterpret_cast<uint2*>(&sm.s_q[qr][sunk_swiz_d<D>(qr, qc)]) = make_uint2(q01, q23);
    }
    flash_sync();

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
    bool meta_dirty = false;

    for (u32 pass = 0u; pass < max_passes; pass++) {
        if (meta_dirty) {
            if (tid < SUNK_BQ) {
                sm.stage.meta.slot_s[tid] = (tid < live_q) ? slots[q0 + tid] : SUNK_NONE;
            }
            flash_sync();
            meta_dirty = false;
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
        flash_sync();

        u32 my_from = sm.stage.meta.from_s[q_local];
        u32 my_to = sm.stage.meta.to_s[q_local];
        u32 my_pos = sm.stage.meta.pos_s[q_local];
        bool my_active = (my_row < rows) && (sm.stage.meta.slot_s[q_local] == slot);
        FlashRow row{u64(my_row) * heads + hq, my_from, my_to, my_pos, my_active};

        // Compute warp and block KV spans plus Toeplitz contiguity.
        u32 kv_start = keys;
        u32 kv_end = 0u;
        int block_p0 = 0;
        bool have_p = false;
        bool contig = HAS_REL && (rel_mode > 0u) && (rel_win > 0u);
        #pragma nounroll
        for (u32 r = 0u; r < SUNK_BQ; r++) {
            u32 rf = sm.stage.meta.from_s[r];
            u32 rt = sm.stage.meta.to_s[r];
            if (rt > rf) {
                if (rf < kv_start) kv_start = rf;
                if (rt > kv_end) kv_end = rt;
                if constexpr (HAS_REL) {
                    int p0 = int(sm.stage.meta.pos_s[r]) - int(r);
                    if (!have_p) {
                        block_p0 = p0;
                        have_p = true;
                    } else if (p0 != block_p0) {
                        contig = false;
                    }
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
        flash_sync();
        meta_dirty = true;

        f32x8 o_acc[DT];
        #pragma unroll
        for (u32 dt = 0u; dt < DT; dt++) o_acc[dt] = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};
        float m_max = FLASH_FLOOR;
        float l_sum = 0.0f;

        for (u32 k0 = kv_start; k0 < kv_end; k0 += BK) {
            int d_base = HAS_REL ? (block_p0 - int(k0 + BK - 1u)) : 0;
            bool use_toep = HAS_REL && contig && (d_base + int(SUNK_BQ + BK) > 0) &&
                            (d_base < int(rel_win));
            bool block_rel = HAS_REL && (rel_win > 0u) && (!contig || d_base < int(rel_win));
            bool warp_on = (w_lo < w_hi) && (k0 + BK > w_lo) && (k0 < w_hi);

            if (!HAS_REL || (!use_toep && !block_rel)) {
                // Fast 2-barrier path: stage K and V together.
                sunk_stage<D, BK, KV_FMT, true, true>(
                    sm.stage.kv.s_k, sm.stage.kv.s_vt, k_buf, v_buf, kept, slot, hkv, kv_heads, k0,
                    kv_end, tid);
                flash_sync();
            } else if constexpr (HAS_REL) {
                sunk_stage<D, BK, KV_FMT, true, false>(
                    sm.stage.rel.lo.s_k, sm.stage.kv.s_vt, k_buf, v_buf, kept, slot, hkv, kv_heads,
                    k0, kv_end, tid);
                sunk_stage_kr<BK>(sm.stage.rel.kr, rel_b, use_toep, d_base, rel_win, rel_mode, tid);
                flash_sync();
            }

            f32x8 sc[NT_K];
            sunk_qk<D, NT_K, SUNK_BQ, BK>(sm.s_q, sm.stage.kv.s_k, q_local, col16, warp_on, sc);

            if (HAS_REL && (use_toep || block_rel)) {
                if constexpr (HAS_REL) {
                    flash_sync();
                    if (warp_on) {
                        bool all_in = (k0 >= w_max_f) && (k0 + BK <= w_min_t);
                        if (use_toep) {
                            sunk_toep_bias<BK, NT_K, RT>(
                                sm.stage.rel.kr, sm.stage.rel.lo.rb[warp], sc, rel_a, row, my_row,
                                rows, k0, all_in, rel_win, warp, col16, half);
                        } else {
                            flash_rel_bias<NT_K, 16u + BK>(
                                sm.stage.rel.lo.rb[warp], sc, rel_a, rel_b, row, k0, kv_end, all_in,
                                rel_win, rel_mode, col16, half);
                        }
                    }
                    flash_sync();
                    sunk_stage<D, BK, KV_FMT, false, true>(
                        sm.stage.kv.s_k, sm.stage.kv.s_vt, k_buf, v_buf, kept, slot, hkv, kv_heads,
                        k0, kv_end, tid);
                    flash_sync();
                }
            } else if (warp_on) {
                bool all_in = (k0 >= w_max_f) && (k0 + BK <= w_min_t);
                if (!all_in || !my_active) flash_mask<NT_K>(sc, row, k0, kv_end, half);
            }

            if (warp_on) {
                rocm_flash_pv<NT_K, DT, FlashSoft>(
                    sc, o_acc, m_max, l_sum, sel0, sel1, sm.stage.kv.s_vt, col16);
            }
            if (k0 + BK < kv_end) flash_sync();
        }

        if (my_active) {
            float inv = flash_sink_inv(sinks, row.list, hq, sink_mode, m_max, l_sum);
            flash_write<DT>(out + row.list * u64(D), o_acc, inv, half);
        }
        if (pass + 1u < max_passes) flash_sync();
    }
}

}  // namespace

#define ROCM_SUNK_ENTRY(NAME, DIM, FMT, REL, MIN_BLK)                                         \
extern "C" __global__ __launch_bounds__(128, MIN_BLK) void NAME(                              \
    const float* q, const u8* k_buf, const u8* v_buf,                                         \
    const u32* slots, const u32* positions, const float* sinks,                               \
    const float* rel_a, const u8* rel_b, const u32* page_table, float* out,                   \
    float scale, u32 rows, u32 keys, u32 heads, u32 kv_heads,                                 \
    u32 before, u32 after, u32 sink_mode, u32 rel_win, u32 rel_mode,                          \
    u32 kept_mode, u32 kept_param, u32 page_shift, u32 page_mask) {                           \
    sunk_rocm_body<DIM, FMT, REL>(                                                            \
        q, k_buf, v_buf, slots, positions, sinks, rel_a, rel_b, page_table, out,              \
        scale, rows, keys, heads, kv_heads, before, after, sink_mode,                         \
        rel_win, rel_mode, kept_mode, kept_param, page_shift, page_mask);                     \
}

ROCM_SUNK_ENTRY(rocm_flash_sunk_64_f32, 64u, 0u, false, 2)
ROCM_SUNK_ENTRY(rocm_flash_sunk_64_bf16, 64u, 1u, false, 2)
ROCM_SUNK_ENTRY(rocm_flash_sunk_64_fp8, 64u, 2u, false, 2)
ROCM_SUNK_ENTRY(rocm_flash_sunk_128_f32, 128u, 0u, false, 2)
ROCM_SUNK_ENTRY(rocm_flash_sunk_128_bf16, 128u, 1u, false, 2)
ROCM_SUNK_ENTRY(rocm_flash_sunk_128_fp8, 128u, 2u, false, 2)
ROCM_SUNK_ENTRY(rocm_flash_sunk_256_f32, 256u, 0u, false, 1)
ROCM_SUNK_ENTRY(rocm_flash_sunk_256_bf16, 256u, 1u, false, 1)
ROCM_SUNK_ENTRY(rocm_flash_sunk_256_fp8, 256u, 2u, false, 1)
ROCM_SUNK_ENTRY(rocm_flash_sunk_64_f32_rel, 64u, 0u, true, 2)
ROCM_SUNK_ENTRY(rocm_flash_sunk_64_bf16_rel, 64u, 1u, true, 2)
ROCM_SUNK_ENTRY(rocm_flash_sunk_64_fp8_rel, 64u, 2u, true, 2)
ROCM_SUNK_ENTRY(rocm_flash_sunk_128_f32_rel, 128u, 0u, true, 2)
ROCM_SUNK_ENTRY(rocm_flash_sunk_128_bf16_rel, 128u, 1u, true, 2)
ROCM_SUNK_ENTRY(rocm_flash_sunk_128_fp8_rel, 128u, 2u, true, 2)
ROCM_SUNK_ENTRY(rocm_flash_sunk_256_f32_rel, 256u, 0u, true, 1)
ROCM_SUNK_ENTRY(rocm_flash_sunk_256_bf16_rel, 256u, 1u, true, 1)
ROCM_SUNK_ENTRY(rocm_flash_sunk_256_fp8_rel, 256u, 2u, true, 1)

#endif  // defined(TESSERA_HIP)
