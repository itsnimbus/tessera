#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_HIP)

namespace {

typedef float flash_f32x8 __attribute__((ext_vector_type(8)));
typedef _Float16 flash_f16x2 __attribute__((ext_vector_type(2)));
typedef _Float16 flash_f16x16 __attribute__((ext_vector_type(16)));
typedef u32 flash_u32x4 __attribute__((ext_vector_type(4)));
typedef u32 flash_u32x8 __attribute__((ext_vector_type(8)));

constexpr u32 FLASH_RD = 16u;
constexpr float FLASH_FLOOR = -1e30f;
constexpr float FLASH_CUT = -1e20f;
constexpr float FLASH_LOG2E = 1.4426950408889634f;

TESSERA_FN void flash_sync() {
    asm volatile("s_waitcnt lgkmcnt(0)\ns_barrier" ::: "memory");
}

TESSERA_FN void flash_lds_wait() {
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
}

TESSERA_FN float flash_exp2(float x) {
    float y;
    asm("v_exp_f32 %0, %1" : "=v"(y) : "v"(x));
    return y;
}

TESSERA_FN u32 flash_pack_f16(float a, float b) {
    float ca = fminf(fmaxf(a, -65504.0f), 65504.0f);
    float cb = fminf(fmaxf(b, -65504.0f), 65504.0f);
    auto h = __builtin_amdgcn_cvt_pkrtz(ca, cb);
    return __builtin_bit_cast(u32, h);
}

template <u32 BK>
TESSERA_FN u32 flash_swiz(u32 d) {
    return ((d ^ (d >> 2u)) & ((BK >> 3u) - 1u)) << 3u;
}

// Key tile rows. Width 256 takes 16 to avoid spills.
template <u32 D>
constexpr u32 flash_bk() {
    return (D >= 256u) ? 16u : 32u;
}

// KV_FMT: 0 = f32, 1 = bf16, 2 = fp8 e4m3.
template <u32 KV_FMT>
TESSERA_FN float4 flash_load4(const u8* buf, u64 off) {
    if constexpr (KV_FMT == 2u) {
        return prim::from_e4m3x4(*reinterpret_cast<const u32*>(buf + off));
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

// Kept KV row lookup: dense, ring or paged.
struct FlashKept {
    u32 mode;
    u32 param;
    u32 shift;
    u32 mask;
    const u32* table;

    TESSERA_FN u32 row(u32 slot, u32 pos) const {
        if (mode == 0u) return slot * param + pos;
        if (mode == 1u) return slot * param + (pos % param);
        return (table[u64(slot) * param + (pos >> shift)] << shift) | (pos & mask);
    }
};

// Writes four packed f16 values into swizzled V^T LDS.
template <u32 D, u32 BK>
TESSERA_FN void flash_store_vt(_Float16 (&s_vt)[D][BK], u32 kr, u32 kc, u32 p01, u32 p23) {
    flash_f16x2 v01 = __builtin_bit_cast(flash_f16x2, p01);
    flash_f16x2 v23 = __builtin_bit_cast(flash_f16x2, p23);
    s_vt[kc][kr ^ flash_swiz<BK>(kc)] = v01[0];
    s_vt[kc + 1u][kr ^ flash_swiz<BK>(kc + 1u)] = v01[1];
    s_vt[kc + 2u][kr ^ flash_swiz<BK>(kc + 2u)] = v23[0];
    s_vt[kc + 3u][kr ^ flash_swiz<BK>(kc + 3u)] = v23[1];
}

// Stages one KV tile as f16 K or swizzled V^T.
template <u32 D, u32 BK, u32 THREADS, u32 KV_FMT, bool IS_V>
TESSERA_FN void flash_stage(_Float16 (&s_k)[BK][D + 8u], _Float16 (&s_vt)[D][BK], const u8* buf,
                            const FlashKept& kept, u32 slot, u32 hkv, u32 kv_heads, u32 k0,
                            u32 kv_end, u32 tid) {
    constexpr u32 VECS = D / 4u;
    constexpr u32 TOT = BK * VECS;
    u32 kt = (k0 < kv_end) ? ((kv_end - k0 < BK) ? (kv_end - k0) : BK) : 0u;
    #pragma nounroll
    for (u32 idx = tid; idx < TOT; idx += THREADS) {
        u32 kr = idx / VECS;
        u32 kc = (idx % VECS) * 4u;
        float4 f = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (kr < kt) {
            u64 off = (u64(kept.row(slot, k0 + kr)) * kv_heads + hkv) * u64(D) + kc;
            f = flash_load4<KV_FMT>(buf, off);
        }
        u32 p01 = flash_pack_f16(f.x, f.y);
        u32 p23 = flash_pack_f16(f.z, f.w);
        if constexpr (IS_V) {
            flash_store_vt<D, BK>(s_vt, kr, kc, p01, p23);
        } else {
            *reinterpret_cast<uint2*>(&s_k[kr][kc]) = make_uint2(p01, p23);
        }
    }
}

// Loads one 16-row V fragment for WMMA from swizzled LDS.
template <u32 D, u32 BK>
TESSERA_FN flash_f16x16 flash_vf(const _Float16 (&s_vt)[D][BK], u32 dt, u32 nt, u32 col16) {
    u32 d = dt * 16u + col16;
    u32 sw = flash_swiz<BK>(d);
    flash_u32x4 lo = *reinterpret_cast<const flash_u32x4*>(&s_vt[d][(nt * 16u) ^ sw]);
    flash_u32x4 hi = *reinterpret_cast<const flash_u32x4*>(&s_vt[d][(nt * 16u + 8u) ^ sw]);
    flash_u32x8 bits = {lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]};
    return __builtin_bit_cast(flash_f16x16, bits);
}

// Online softmax math for f16 WMMA tiles.
struct FlashSoft {
    static constexpr float FLOOR = FLASH_FLOOR;
    static constexpr float CUT = FLASH_CUT;
    // Loads V on use to keep VGPRs below spill.
    static constexpr bool V_PREFETCH = false;
    static TESSERA_FN float max2(float a, float b) { return fmaxf(a, b); }
    static TESSERA_FN float alpha(float m_max, float m_safe) {
        return (m_max > FLASH_CUT) ? flash_exp2(m_max - m_safe) : 0.0f;
    }
    static TESSERA_FN float prob(float s, float m_safe) {
        return (s > FLASH_CUT) ? flash_exp2(s - m_safe) : 0.0f;
    }
    static TESSERA_FN float lsum(float l, float alpha, float rsum) { return fmaf(l, alpha, rsum); }
    template <class VT>
    static TESSERA_FN flash_f16x16 load_v(const VT& s_vt, u32 dt, u32 nt, u32 col16) {
        return flash_vf(s_vt, dt, nt, col16);
    }
};

// Scores one 16-query warp tile, zero when `on` is false.
template <u32 D, u32 NT_K, u32 BQ, u32 BK>
TESSERA_FN void flash_qk(const _Float16 (&s_q)[BQ][D + 8u], const _Float16 (&s_k)[BK][D + 8u],
                         u32 q_local, u32 col16, bool on, flash_f32x8 sc[NT_K]) {
    #pragma unroll
    for (u32 nt = 0u; nt < NT_K; nt++) sc[nt] = (flash_f32x8){0, 0, 0, 0, 0, 0, 0, 0};
    if (!on) return;
    #pragma nounroll
    for (u32 ks = 0u; ks < D / 16u; ks++) {
        flash_f16x16 qf = *reinterpret_cast<const flash_f16x16*>(&s_q[q_local][ks * 16u]);
        #pragma unroll
        for (u32 nt = 0u; nt < NT_K; nt++) {
            flash_f16x16 kf =
                *reinterpret_cast<const flash_f16x16*>(&s_k[nt * 16u + col16][ks * 16u]);
            sc[nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kf, qf, sc[nt]);
        }
    }
}

// Computes dot(r_row, rel_proj[dist]) when positions are non-contiguous.
TESSERA_FN float flash_rel_dot(
    const float* rel_a, const u8* rel_b, u64 q_off, u32 dist, u32 rel_mode) {
    u64 k_off = u64(dist) * FLASH_RD;
    float sum = 0.0f;
    #pragma nounroll
    for (u32 i = 0u; i < 4u; i++) {
        float4 qa = *reinterpret_cast<const float4*>(rel_a + q_off + i * 4u);
        float4 kb = (rel_mode == 1u)
            ? flash_load4<1u>(rel_b, k_off + i * 4u)
            : flash_load4<0u>(rel_b, k_off + i * 4u);
        sum = fmaf(qa.x, kb.x, fmaf(qa.y, kb.y, fmaf(qa.z, kb.z, fmaf(qa.w, kb.w, sum))));
    }
    return sum * FLASH_LOG2E;
}

// Query row state for masks and relative bias.
struct FlashRow {
    u64 list;
    u32 from;
    u32 to;
    u32 pos;
    bool active;
};

// Adds relative bias and masks scores through warp-local LDS rows.
template <u32 NT_K, u32 W>
TESSERA_FN void flash_rel_bias(float (&rb)[16u][W], flash_f32x8 sc[NT_K], const float* rel_a,
                               const u8* rel_b, const FlashRow& r, u32 k0, u32 k_end, bool all_in,
                               u32 rel_win, u32 rel_mode, u32 col16, u32 half) {
    #pragma unroll
    for (u32 nt = 0u; nt < NT_K; nt++) {
        #pragma unroll
        for (u32 e = 0u; e < 8u; e++) rb[col16][nt * 16u + 2u * e + half] = sc[nt][e];
    }
    flash_lds_wait();
    #pragma nounroll
    for (u32 idx = 0u; idx < NT_K * 8u; idx++) {
        u32 k_off = idx * 2u + half;
        u32 kp = k0 + k_off;
        bool seen = r.active && (all_in || (kp < k_end && kp >= r.from && kp < r.to));
        if (!seen) {
            rb[col16][k_off] = FLASH_FLOOR;
        } else if (kp <= r.pos && (r.pos - kp) < rel_win) {
            float add = (rel_mode == 0u)
                ? (rel_a[r.list * rel_win + (r.pos - kp)] * FLASH_LOG2E)
                : flash_rel_dot(rel_a, rel_b, r.list * FLASH_RD, r.pos - kp, rel_mode);
            rb[col16][k_off] += add;
        }
    }
    flash_lds_wait();
    #pragma unroll
    for (u32 nt = 0u; nt < NT_K; nt++) {
        #pragma unroll
        for (u32 e = 0u; e < 8u; e++) sc[nt][e] = rb[col16][nt * 16u + 2u * e + half];
    }
}

// Floors scores outside the row window or past `k_end`.
template <u32 NT_K>
TESSERA_FN void flash_mask(flash_f32x8 sc[NT_K], const FlashRow& r, u32 k0, u32 k_end, u32 half) {
    #pragma unroll
    for (u32 nt = 0u; nt < NT_K; nt++) {
        #pragma unroll
        for (u32 e = 0u; e < 8u; e++) {
            u32 kp = k0 + nt * 16u + 2u * e + half;
            if (!r.active || kp >= k_end || kp < r.from || kp >= r.to) sc[nt][e] = FLASH_FLOOR;
        }
    }
}

// Output scale with an optional sink folded into the softmax.
TESSERA_FN float flash_sink_inv(const float* sinks, u64 list, u32 hq, u32 sink_mode, float m_max,
                                float l_sum) {
    float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    if (sink_mode > 0u && l_sum > 0.0f) {
        float sk = sinks[(sink_mode == 1u) ? u64(hq) : list];
        if (__float_as_uint(sk) != 0xff800000u) {
            float sk2 = sk * FLASH_LOG2E;
            float m_all = fmaxf(m_max, sk2);
            float sc_o = flash_exp2(m_max - m_all);
            float sc_s = flash_exp2(sk2 - m_all);
            float denom = fmaf(l_sum, sc_o, sc_s);
            inv = (denom > 0.0f) ? (sc_o / denom) : 0.0f;
        }
    }
    return inv;
}

// Writes one WMMA-owned output row times `inv`.
template <u32 DT>
TESSERA_FN void flash_write(float* op, const flash_f32x8 o_acc[DT], float inv, u32 half) {
    #pragma unroll
    for (u32 dt = 0u; dt < DT; dt++) {
        #pragma unroll
        for (u32 e = 0u; e < 8u; e++) op[dt * 16u + 2u * e + half] = o_acc[dt][e] * inv;
    }
}

// Online softmax and P.V WMMA. `Soft` holds per-kernel math.
template <u32 NT_K, u32 DT, class Soft, class Src>
TESSERA_FN void rocm_flash_pv(const flash_f32x8 sc[NT_K], flash_f32x8 o_acc[DT], float& m_max,
                              float& l_sum, u32 sel0, u32 sel1, const Src& src, u32 col16) {
    float rm = Soft::FLOOR;
#pragma unroll
    for (u32 nt = 0u; nt < NT_K; nt++) {
        float a0 = Soft::max2(Soft::max2(sc[nt][0], sc[nt][1]), Soft::max2(sc[nt][2], sc[nt][3]));
        float a1 = Soft::max2(Soft::max2(sc[nt][4], sc[nt][5]), Soft::max2(sc[nt][6], sc[nt][7]));
        rm = Soft::max2(rm, Soft::max2(a0, a1));
    }
    rm = Soft::max2(rm, __shfl_xor(rm, 16));
    float m_new = Soft::max2(m_max, rm);
    float m_safe = (m_new > Soft::CUT) ? m_new : 0.0f;
    float alpha = Soft::alpha(m_max, m_safe);
#pragma unroll
    for (u32 dt = 0u; dt < DT; dt++) {
#pragma unroll
        for (u32 e = 0u; e < 8u; e++) o_acc[dt][e] *= alpha;
    }

    float rsum = 0.0f;
#pragma unroll
    for (u32 nt = 0u; nt < NT_K; nt++) {
        float p0 = Soft::prob(sc[nt][0], m_safe);
        float p1 = Soft::prob(sc[nt][1], m_safe);
        float p2 = Soft::prob(sc[nt][2], m_safe);
        float p3 = Soft::prob(sc[nt][3], m_safe);
        float p4 = Soft::prob(sc[nt][4], m_safe);
        float p5 = Soft::prob(sc[nt][5], m_safe);
        float p6 = Soft::prob(sc[nt][6], m_safe);
        float p7 = Soft::prob(sc[nt][7], m_safe);
        rsum += ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7));
        u32 u0 = __builtin_bit_cast(u32, __builtin_amdgcn_cvt_pkrtz(p0, p1));
        u32 u1 = __builtin_bit_cast(u32, __builtin_amdgcn_cvt_pkrtz(p2, p3));
        u32 u2 = __builtin_bit_cast(u32, __builtin_amdgcn_cvt_pkrtz(p4, p5));
        u32 u3 = __builtin_bit_cast(u32, __builtin_amdgcn_cvt_pkrtz(p6, p7));
        u32 q0p = __shfl_xor(u0, 16);
        u32 q1p = __shfl_xor(u1, 16);
        u32 q2p = __shfl_xor(u2, 16);
        u32 q3p = __shfl_xor(u3, 16);
        flash_u32x8 pw = {
            __builtin_amdgcn_perm(q0p, u0, sel0), __builtin_amdgcn_perm(q0p, u0, sel1),
            __builtin_amdgcn_perm(q1p, u1, sel0), __builtin_amdgcn_perm(q1p, u1, sel1),
            __builtin_amdgcn_perm(q2p, u2, sel0), __builtin_amdgcn_perm(q2p, u2, sel1),
            __builtin_amdgcn_perm(q3p, u3, sel0), __builtin_amdgcn_perm(q3p, u3, sel1),
        };
        flash_f16x16 pf = __builtin_bit_cast(flash_f16x16, pw);
        if constexpr (Soft::V_PREFETCH) {
            flash_f16x16 vf0 = Soft::load_v(src, 0u, nt, col16);
#pragma unroll
            for (u32 dt = 0u; dt < DT; dt++) {
                flash_f16x16 vf_next;
                if (dt + 1u < DT) vf_next = Soft::load_v(src, dt + 1u, nt, col16);
                o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(vf0, pf, o_acc[dt]);
                vf0 = vf_next;
            }
        } else {
            // Compiler barriers stop the scheduler from hoisting all V loads.
            asm volatile("" ::: "memory");
#pragma unroll
            for (u32 dt = 0u; dt < DT; dt++) {
                flash_f16x16 vf = Soft::load_v(src, dt, nt, col16);
                o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(vf, pf, o_acc[dt]);
                asm volatile("" ::: "memory");
            }
        }
    }
    rsum += __shfl_xor(rsum, 16);
    l_sum = Soft::lsum(l_sum, alpha, rsum);
    m_max = m_new;
}

}  // namespace

#endif
