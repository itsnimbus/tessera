// RDNA 3/3.5 HIP GQA-shared split-K decode attention kernels.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_HIP)

namespace {

typedef float f32x8 __attribute__((ext_vector_type(8)));
typedef _Float16 f16x2 __attribute__((ext_vector_type(2)));
typedef _Float16 f16x16 __attribute__((ext_vector_type(16)));
typedef u32 u32x4 __attribute__((ext_vector_type(4)));
typedef u32 u32x8 __attribute__((ext_vector_type(8)));

constexpr u32 DEC_WARPS = 4u;
constexpr u32 DEC_THREADS = 128u;
constexpr u32 DEC_GRP_WARPS = 2u;
constexpr u32 DEC_GRP_THREADS = DEC_GRP_WARPS * 32u;
constexpr u32 DEC_GRP_BQ = DEC_GRP_WARPS * 16u;
constexpr u32 DEC_GRP_BK = 32u;
constexpr u32 DEC_GRP_BR = 8u;
constexpr u32 DEC_REL_DIM = 16u;
constexpr float DEC_FLOOR = -1e30f;
constexpr float DEC_CUT = -1e20f;
constexpr float DEC_LOG2E = 1.4426950408889634f;

TESSERA_FN float dec_neg_inf() {
    return __uint_as_float(0xff800000u);
}

TESSERA_FN bool dec_live(float v) {
    return (__float_as_uint(v) & 0x7fffffffu) != 0u;
}

TESSERA_FN bool dec_neg_inf_bits(float v) {
    return __float_as_uint(v) == 0xff800000u;
}

TESSERA_FN float dec_exp2(float x) {
    float r;
    asm("v_exp_f32 %0, %1" : "=v"(r) : "v"(x));
    return r;
}

TESSERA_FN float dec_warp_sum(float v) {
    v += __shfl_xor(v, 16);
    v += __shfl_xor(v, 8);
    v += __shfl_xor(v, 4);
    v += __shfl_xor(v, 2);
    v += __shfl_xor(v, 1);
    return v;
}

TESSERA_FN u32 dec_kept_row(u32 slot, u32 pos, u32 mode, u32 param,
                            u32 pshift, u32 pmask, const u32* table) {
    if (mode == 0u) return slot * param + pos;
    if (mode == 1u) return slot * param + (pos % param);
    return (table[u64(slot) * param + (pos >> pshift)] << pshift) | (pos & pmask);
}

TESSERA_FN _Float16 dec_e4m3_f16(u32 x) {
    u32 s = (x & 0x80u) << 8u;
    u32 m = x & 0x7fu;
    _Float16 norm = __builtin_bit_cast(_Float16, static_cast<u16>(s | ((m << 7u) + 0x2000u)));
    _Float16 sub = __builtin_bit_cast(_Float16, static_cast<u16>(s | 0x1800u)) * static_cast<_Float16>(m);
    return (m < 8u) ? sub : norm;
}

template <u32 CW, u32 KV_FMT>
TESSERA_FN void dec_load(const u8* buf, u64 off, float dst[CW]) {
    if constexpr (CW == 2u) {
        if constexpr (KV_FMT == 2u) {
            u16 w = *reinterpret_cast<const u16*>(buf + off);
            dst[0] = static_cast<float>(dec_e4m3_f16(w & 0xffu));
            dst[1] = static_cast<float>(dec_e4m3_f16(w >> 8u));
        } else if constexpr (KV_FMT == 1u) {
            u32 w = *reinterpret_cast<const u32*>(buf + (off << 1u));
            dst[0] = __uint_as_float(w << 16u);
            dst[1] = __uint_as_float(w & 0xffff0000u);
        } else {
            float2 v = *reinterpret_cast<const float2*>(buf + (off << 2u));
            dst[0] = v.x;
            dst[1] = v.y;
        }
    } else {
        if constexpr (KV_FMT == 2u) {
            u32 w = *reinterpret_cast<const u32*>(buf + off);
            dst[0] = static_cast<float>(dec_e4m3_f16(w & 0xffu));
            dst[1] = static_cast<float>(dec_e4m3_f16((w >> 8u) & 0xffu));
            dst[2] = static_cast<float>(dec_e4m3_f16((w >> 16u) & 0xffu));
            dst[3] = static_cast<float>(dec_e4m3_f16(w >> 24u));
        } else if constexpr (KV_FMT == 1u) {
            uint2 w = *reinterpret_cast<const uint2*>(buf + (off << 1u));
            dst[0] = __uint_as_float(w.x << 16u);
            dst[1] = __uint_as_float(w.x & 0xffff0000u);
            dst[2] = __uint_as_float(w.y << 16u);
            dst[3] = __uint_as_float(w.y & 0xffff0000u);
        } else {
            float4 v = *reinterpret_cast<const float4*>(buf + (off << 2u));
            dst[0] = v.x;
            dst[1] = v.y;
            dst[2] = v.z;
            dst[3] = v.w;
        }
    }
}

// Reduces warp partials in LDS to output or split.
template <u32 D>
TESSERA_FN void dec_finish(
    const float* sinks,
    float* out,
    u32 row,
    u32 qh,
    u32 heads,
    u32 splits,
    u32 sp,
    u32 sink_mode,
    u32 tid,
    float sm_o[DEC_WARPS][D],
    const float sm_m[DEC_WARPS],
    const float sm_l[DEC_WARPS]) {
    prim::block_sync();
    u64 list = u64(row) * heads + qh;
    float sk2 = dec_neg_inf();
    bool has_sk = false;
    if (splits == 1u && sink_mode > 0u) {
        u64 sat = (sink_mode == 1u) ? u64(qh) : list;
        float sk = sinks[sat];
        has_sk = !dec_neg_inf_bits(sk);
        sk2 = sk * DEC_LOG2E;
    }
    for (u32 d = tid; d < D; d += DEC_THREADS) {
        float best = dec_neg_inf();
        bool any = false;
        #pragma unroll
        for (u32 w = 0u; w < DEC_WARPS; w++) {
            if (dec_live(sm_l[w])) {
                best = any ? fmaxf(best, sm_m[w]) : sm_m[w];
                any = true;
            }
        }
        if (has_sk) {
            best = any ? fmaxf(best, sk2) : sk2;
        }
        float denom = 0.0f;
        float sum = 0.0f;
        #pragma unroll
        for (u32 w = 0u; w < DEC_WARPS; w++) {
            if (dec_live(sm_l[w])) {
                float sc = dec_exp2(sm_m[w] - best);
                denom = fmaf(sm_l[w], sc, denom);
                sum = fmaf(sm_o[w][d], sc, sum);
            }
        }
        if (splits == 1u) {
            if (has_sk) {
                denom += dec_exp2(sk2 - best);
            }
            float inv = (any && dec_live(denom)) ? (1.0f / denom) : 0.0f;
            out[list * u64(D) + d] = sum * inv;
        } else {
            u64 pbase = (list * splits + sp) * u64(D + 2u);
            if (d == 0u) {
                out[pbase] = any ? best : dec_neg_inf();
                out[pbase + 1u] = denom;
            }
            out[pbase + 2u + d] = sum;
        }
    }
    prim::block_sync();
}

// Writes zero outputs for an empty split.
template <u32 D, u32 NTHREADS>
TESSERA_FN void dec_empty(
    float* out, u32 row, u32 kvh, u32 heads, u32 gqa, u32 splits, u32 sp, u32 tid) {
    for (u32 g = 0u; g < gqa; g++) {
        u64 list = u64(row) * heads + u64(kvh * gqa + g);
        if (splits == 1u) {
            for (u32 d = tid; d < D; d += NTHREADS) {
                out[list * u64(D) + d] = 0.0f;
            }
        } else {
            u64 pbase = (list * splits + sp) * u64(D + 2u);
            if (tid == 0u) {
                out[pbase] = dec_neg_inf();
                out[pbase + 1u] = 0.0f;
            }
            for (u32 d = tid; d < D; d += NTHREADS) {
                out[pbase + 2u + d] = 0.0f;
            }
        }
    }
}

template <u32 D, u32 KV_FMT>
TESSERA_FN void dec_sunk_body(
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
    u32 splits,
    u32 before,
    u32 after,
    u32 sink_mode,
    u32 rel_win,
    u32 rel_mode,
    u32 kept_mode,
    u32 kept_param,
    u32 page_shift,
    u32 page_mask) {
    constexpr u32 NC = (D == 256u) ? 2u : 1u;
    constexpr u32 CW = (D == 64u) ? 2u : 4u;
    constexpr u32 GC = (D == 256u) ? 2u : 4u;

    __shared__ float sm_o[DEC_WARPS][D];
    __shared__ float sm_m[DEC_WARPS];
    __shared__ float sm_l[DEC_WARPS];

    u32 g_id = blockIdx.x;
    u32 sp = g_id % splits;
    u32 rk = g_id / splits;
    u32 kvh = rk % kv_heads;
    u32 row = rk / kv_heads;
    if (row >= rows) return;

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 gqa = heads / kv_heads;
    u32 slot = slots[row];
    u32 pos = positions[row];

    u32 from = (pos > before) ? (pos - before) : 0u;
    u32 to = (u64(pos) + u64(after) < u64(keys)) ? (pos + after + 1u) : keys;
    u32 total_k = (to > from) ? (to - from) : 0u;
    u32 chunk = (total_k + splits - 1u) / splits;
    u32 k_start = from + sp * chunk;
    u32 k_end = (k_start < to) ? ((k_start + chunk < to) ? (k_start + chunk) : to) : k_start;

    if (k_start >= k_end) {
        dec_empty<D, DEC_THREADS>(out, row, kvh, heads, gqa, splits, sp, tid);
        return;
    }

    float qscale = scale * DEC_LOG2E;
    for (u32 g0 = 0u; g0 < gqa; g0 += GC) {
        u32 gn = (gqa - g0 < GC) ? (gqa - g0) : GC;
        float qv[GC][NC][CW];
        float acc[GC][NC][CW];
        float rv[GC];
        float m_g[GC];
        float l_g[GC];

        #pragma unroll
        for (u32 g = 0u; g < GC; g++) {
            m_g[g] = dec_neg_inf();
            l_g[g] = 0.0f;
            rv[g] = 0.0f;
            if (g < gn) {
                u64 list = u64(row) * heads + u64(kvh * gqa + g0 + g);
                u64 qb = list * u64(D);
                #pragma unroll
                for (u32 c = 0u; c < NC; c++) {
                    dec_load<CW, false>(
                        reinterpret_cast<const u8*>(q), qb + u64(c * 128u + lane * CW), qv[g][c]);
                    #pragma unroll
                    for (u32 i = 0u; i < CW; i++) {
                        qv[g][c][i] *= qscale;
                        acc[g][c][i] = 0.0f;
                    }
                }
                if (rel_mode > 0u && lane < DEC_REL_DIM) {
                    rv[g] = rel_a[list * DEC_REL_DIM + lane] * DEC_LOG2E;
                }
            }
        }

        for (u32 t = k_start + warp; t < k_end; t += DEC_WARPS) {
            u32 kv_row = dec_kept_row(
                slot, t, kept_mode, kept_param, page_shift, page_mask, page_table);
            u64 kv_base = (u64(kv_row) * kv_heads + kvh) * u64(D);

            float kv[NC][CW];
            #pragma unroll
            for (u32 c = 0u; c < NC; c++) {
                dec_load<CW, KV_FMT>(k_buf, kv_base + u64(c * 128u + lane * CW), kv[c]);
            }

            bool has_rel = (rel_win > 0u) && (t <= pos) && ((pos - t) < rel_win);
            u32 dist = pos - t;
            float kb = 0.0f;
            if (has_rel && rel_mode > 0u && lane < DEC_REL_DIM) {
                u64 kr_off = u64(dist) * DEC_REL_DIM + lane;
                kb = (rel_mode == 1u)
                    ? prim::from_bf16(reinterpret_cast<const u16*>(rel_b)[kr_off])
                    : reinterpret_cast<const float*>(rel_b)[kr_off];
            }

            float corr_g[GC];
            float wt_g[GC];
            #pragma unroll
            for (u32 g = 0u; g < GC; g++) {
                if (g < gn) {
                    float dot = 0.0f;
                    #pragma unroll
                    for (u32 c = 0u; c < NC; c++) {
                        #pragma unroll
                        for (u32 i = 0u; i < CW; i++) {
                            dot = fmaf(qv[g][c][i], kv[c][i], dot);
                        }
                    }
                    float score = dec_warp_sum(dot);
                    if (has_rel) {
                        if (rel_mode == 0u) {
                            u64 list = u64(row) * heads + u64(kvh * gqa + g0 + g);
                            score += rel_a[list * rel_win + dist] * DEC_LOG2E;
                        } else {
                            score += dec_warp_sum(rv[g] * kb);
                        }
                    }
                    bool dropped = dec_neg_inf_bits(score);
                    bool seen = dec_live(l_g[g]);
                    float next = seen ? fmaxf(m_g[g], score) : score;
                    float corr = seen ? dec_exp2(m_g[g] - next) : 0.0f;
                    float wt = dropped ? 0.0f : dec_exp2(score - next);
                    m_g[g] = next;
                    l_g[g] = fmaf(l_g[g], corr, wt);
                    corr_g[g] = corr;
                    wt_g[g] = wt;
                }
            }

            float vv[NC][CW];
            #pragma unroll
            for (u32 c = 0u; c < NC; c++) {
                dec_load<CW, KV_FMT>(v_buf, kv_base + u64(c * 128u + lane * CW), vv[c]);
            }
            #pragma unroll
            for (u32 g = 0u; g < GC; g++) {
                if (g < gn) {
                    float cg = corr_g[g];
                    float wg = wt_g[g];
                    #pragma unroll
                    for (u32 c = 0u; c < NC; c++) {
                        #pragma unroll
                        for (u32 i = 0u; i < CW; i++) {
                            acc[g][c][i] = fmaf(vv[c][i], wg, acc[g][c][i] * cg);
                        }
                    }
                }
            }
        }

        for (u32 g = 0u; g < gn; g++) {
            u32 qh = kvh * gqa + g0 + g;
            if (lane == 0u) {
                sm_m[warp] = m_g[g];
                sm_l[warp] = l_g[g];
            }
            #pragma unroll
            for (u32 c = 0u; c < NC; c++) {
                u32 base_d = c * 128u + lane * CW;
                #pragma unroll
                for (u32 i = 0u; i < CW; i++) {
                    sm_o[warp][base_d + i] = acc[g][c][i];
                }
            }
            dec_finish<D>(
                sinks, out, row, qh, heads, splits, sp, sink_mode, tid, sm_o, sm_m, sm_l);
        }
    }
}

TESSERA_FN void dec_sync() {
    asm volatile("s_waitcnt lgkmcnt(0)\ns_barrier" ::: "memory");
}

TESSERA_FN void dec_lds_wait() {
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
}

TESSERA_FN u32 dec_pack_f16(float a, float b) {
    float ca = fminf(fmaxf(a, -65504.0f), 65504.0f);
    float cb = fminf(fmaxf(b, -65504.0f), 65504.0f);
    return __builtin_bit_cast(u32, __builtin_amdgcn_cvt_pkrtz(ca, cb));
}

template <u32 BK>
TESSERA_FN u32 dec_swiz(u32 d) {
    return ((d ^ (d >> 2u)) & ((BK >> 3u) - 1u)) << 3u;
}

TESSERA_FN u32 dec_min16(u32 v) {
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        u32 o = __shfl_xor(v, off);
        if (o < v) v = o;
    }
    return v;
}

TESSERA_FN u32 dec_max16(u32 v) {
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        u32 o = __shfl_xor(v, off);
        if (o > v) v = o;
    }
    return v;
}

// Shared LDS for Q and staged K, rb, V.
template <u32 D>
struct DecGrpSmem {
    static constexpr u32 BK = (D >= 256u) ? 16u : DEC_GRP_BK;
    _Float16 s_q[DEC_GRP_BQ][D + 8u];
    union {
        _Float16 s_k[BK][D + 8u];
        _Float16 s_vt[D][BK];
        float rb[DEC_GRP_WARPS][16u][BK];
    } stage;
};

template <u32 D>
TESSERA_FN f16x16 dec_grp_vf(const DecGrpSmem<D>& sm, u32 dt, u32 nt, u32 col16) {
    constexpr u32 BK = DecGrpSmem<D>::BK;
    u32 d = dt * 16u + col16;
    u32 sw = dec_swiz<BK>(d);
    u32x4 lo = *reinterpret_cast<const u32x4*>(&sm.stage.s_vt[d][(nt * 16u) ^ sw]);
    u32x4 hi = *reinterpret_cast<const u32x4*>(&sm.stage.s_vt[d][(nt * 16u + 8u) ^ sw]);
    u32x8 bits = {lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]};
    return __builtin_bit_cast(f16x16, bits);
}

template <u32 D, u32 KV_FMT, bool IS_V>
TESSERA_FN void dec_grp_stage_kv(
    DecGrpSmem<D>& sm,
    const u8* buf,
    u32 slot,
    u32 kvh,
    u32 kv_heads,
    u32 t0,
    u32 k_end,
    u32 kept_mode,
    u32 kept_param,
    u32 page_shift,
    u32 page_mask,
    const u32* page_table,
    u32 tid) {
    constexpr u32 BK = DecGrpSmem<D>::BK;
    constexpr u32 VECS = D / 4u;
    constexpr u32 TOT = BK * VECS;
    u32 kt = (t0 < k_end) ? ((k_end - t0 < BK) ? (k_end - t0) : BK) : 0u;
    #pragma nounroll
    for (u32 idx = tid; idx < TOT; idx += DEC_GRP_THREADS) {
        u32 kr = idx / VECS;
        u32 kc = (idx % VECS) * 4u;
        float vals[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (kr < kt) {
            u32 row = dec_kept_row(
                slot, t0 + kr, kept_mode, kept_param, page_shift, page_mask, page_table);
            u64 off = (u64(row) * kv_heads + kvh) * u64(D) + kc;
            dec_load<4u, KV_FMT>(buf, off, vals);
        }
        u32 p01 = dec_pack_f16(vals[0], vals[1]);
        u32 p23 = dec_pack_f16(vals[2], vals[3]);
        if constexpr (IS_V) {
            f16x2 v01 = __builtin_bit_cast(f16x2, p01);
            f16x2 v23 = __builtin_bit_cast(f16x2, p23);
            sm.stage.s_vt[kc][kr ^ dec_swiz<BK>(kc)] = v01[0];
            sm.stage.s_vt[kc + 1u][kr ^ dec_swiz<BK>(kc + 1u)] = v01[1];
            sm.stage.s_vt[kc + 2u][kr ^ dec_swiz<BK>(kc + 2u)] = v23[0];
            sm.stage.s_vt[kc + 3u][kr ^ dec_swiz<BK>(kc + 3u)] = v23[1];
        } else {
            *reinterpret_cast<uint2*>(&sm.stage.s_k[kr][kc]) = make_uint2(p01, p23);
        }
    }
}

TESSERA_FN f16x16 dec_pack_prob(f32x8 s, float m_safe, u32 sel0, u32 sel1, float& rsum) {
    u32x8 pw;
    #pragma unroll
    for (u32 i = 0u; i < 4u; i++) {
        float pa = (s[2u * i] > DEC_CUT) ? dec_exp2(s[2u * i] - m_safe) : 0.0f;
        float pb = (s[2u * i + 1u] > DEC_CUT) ? dec_exp2(s[2u * i + 1u] - m_safe) : 0.0f;
        rsum += pa + pb;
        u32 u = __builtin_bit_cast(u32, __builtin_amdgcn_cvt_pkrtz(pa, pb));
        u32 qp = __shfl_xor(u, 16);
        pw[2u * i] = __builtin_amdgcn_perm(qp, u, sel0);
        pw[2u * i + 1u] = __builtin_amdgcn_perm(qp, u, sel1);
    }
    return __builtin_bit_cast(f16x16, pw);
}

TESSERA_FN float dec_rel_dot(
    const float* rel_a, const u8* rel_b, u64 q_off, u32 dist, u32 rel_mode) {
    u64 k_off = u64(dist) * DEC_REL_DIM;
    float sum = 0.0f;
    #pragma nounroll
    for (u32 i = 0u; i < 4u; i++) {
        float qa[4];
        float kb[4];
        dec_load<4u, false>(reinterpret_cast<const u8*>(rel_a), q_off + i * 4u, qa);
        if (rel_mode == 1u) {
            dec_load<4u, true>(rel_b, k_off + i * 4u, kb);
        } else {
            dec_load<4u, false>(rel_b, k_off + i * 4u, kb);
        }
        sum = fmaf(qa[0], kb[0], fmaf(qa[1], kb[1], fmaf(qa[2], kb[2], fmaf(qa[3], kb[3], sum))));
    }
    return sum * DEC_LOG2E;
}

// Writes one WMMA-owned query output or split-K partial.
template <u32 D, u32 DT>
TESSERA_FN void dec_grp_store(
    const float* sinks,
    float* out,
    u64 list,
    u32 qh,
    u32 splits,
    u32 sp,
    u32 sink_mode,
    u32 half,
    float m_max,
    float l_sum,
    const f32x8 o_acc[DT]) {
    if (splits == 1u) {
        float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        if (sink_mode > 0u && l_sum > 0.0f) {
            u64 sat = (sink_mode == 1u) ? u64(qh) : list;
            float sk = sinks[sat];
            if (!dec_neg_inf_bits(sk)) {
                float sk2 = sk * DEC_LOG2E;
                float m_all = fmaxf(m_max, sk2);
                float sc_o = dec_exp2(m_max - m_all);
                float sc_s = dec_exp2(sk2 - m_all);
                float denom = fmaf(l_sum, sc_o, sc_s);
                inv = (denom > 0.0f) ? (sc_o / denom) : 0.0f;
            }
        }
        float* op = out + list * u64(D);
        #pragma unroll
        for (u32 dt = 0u; dt < DT; dt++) {
            #pragma unroll
            for (u32 e = 0u; e < 8u; e++) {
                op[dt * 16u + 2u * e + half] = o_acc[dt][e] * inv;
            }
        }
    } else {
        u64 pbase = (list * splits + sp) * u64(D + 2u);
        if (half == 0u) {
            out[pbase] = (l_sum > 0.0f) ? m_max : dec_neg_inf();
            out[pbase + 1u] = l_sum;
        }
        float* op = out + pbase + 2u;
        #pragma unroll
        for (u32 dt = 0u; dt < DT; dt++) {
            #pragma unroll
            for (u32 e = 0u; e < 8u; e++) {
                op[dt * 16u + 2u * e + half] = o_acc[dt][e];
            }
        }
    }
}

// WMMA shared-KV split-K verify attention across up to 8 rows.
template <u32 D, u32 KV_FMT>
TESSERA_FN void dec_sunk_grp_body(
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
    u32 splits,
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
    constexpr u32 BK = DecGrpSmem<D>::BK;
    constexpr u32 NT_K = BK / 16u;
    constexpr u32 Q_VECS = D / 4u;
    constexpr u32 Q_TOT = DEC_GRP_BQ * Q_VECS;

    __shared__ alignas(16) DecGrpSmem<D> sm;

    u32 g_id = blockIdx.x;
    u32 sp = g_id % splits;
    u32 gk = g_id / splits;
    u32 kvh = gk % kv_heads;
    u32 grp = gk / kv_heads;
    u32 r0 = grp * DEC_GRP_BR;
    if (r0 >= rows) return;
    u32 rn = (rows - r0 < DEC_GRP_BR) ? (rows - r0) : DEC_GRP_BR;

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 col16 = lane & 15u;
    u32 half = lane >> 4u;
    u32 sel0 = (half == 0u) ? 0x05040100u : 0x01000504u;
    u32 sel1 = (half == 0u) ? 0x07060302u : 0x03020706u;
    u32 gqa = heads / kv_heads;
    float qscale = scale * DEC_LOG2E;

    u32 sub = 0u;
    while (sub < rn) {
        u32 run_slot = slots[r0 + sub];
        u32 run_len = 1u;
        while (sub + run_len < rn && slots[r0 + sub + run_len] == run_slot) {
            run_len++;
        }
        u32 r_base = r0 + sub;
        u32 run_from = keys;
        u32 run_to = 0u;
        u32 run_min_pos = 0xffffffffu;
        u32 run_max_pos = 0u;
        for (u32 i = 0u; i < run_len; i++) {
            u32 p = positions[r_base + i];
            u32 f = (p > before) ? (p - before) : 0u;
            u32 t = (u64(p) + u64(after) < u64(keys)) ? (p + after + 1u) : keys;
            if (p < run_min_pos) run_min_pos = p;
            if (p > run_max_pos) run_max_pos = p;
            if (f < t) {
                if (f < run_from) run_from = f;
                if (t > run_to) run_to = t;
            }
        }
        u32 total_k = (run_to > run_from) ? (run_to - run_from) : 0u;
        u32 chunk = (total_k + splits - 1u) / splits;
        u32 k_start = run_from + sp * chunk;
        u32 k_end = (k_start < run_to)
            ? ((k_start + chunk < run_to) ? (k_start + chunk) : run_to)
            : k_start;

        if (k_start >= k_end) {
            for (u32 i = 0u; i < run_len; i++) {
                dec_empty<D, DEC_GRP_THREADS>(out, r_base + i, kvh, heads, gqa, splits, sp, tid);
            }
            sub += run_len;
            continue;
        }

        u32 n_q = run_len * gqa;
        for (u32 q0 = 0u; q0 < n_q; q0 += DEC_GRP_BQ) {
            u32 q_live = (n_q - q0 < DEC_GRP_BQ) ? (n_q - q0) : DEC_GRP_BQ;
            #pragma nounroll
            for (u32 idx = tid; idx < Q_TOT; idx += DEC_GRP_THREADS) {
                u32 qr = idx / Q_VECS;
                u32 qc = (idx % Q_VECS) * 4u;
                u32 q01 = 0u;
                u32 q23 = 0u;
                if (qr < q_live) {
                    u32 qi = q0 + qr;
                    u32 rr = r_base + qi / gqa;
                    u32 qh = kvh * gqa + qi % gqa;
                    const float* qp = q + (u64(rr) * heads + u64(qh)) * u64(D) + qc;
                    float4 fv = *reinterpret_cast<const float4*>(qp);
                    q01 = dec_pack_f16(fv.x * qscale, fv.y * qscale);
                    q23 = dec_pack_f16(fv.z * qscale, fv.w * qscale);
                }
                *reinterpret_cast<uint2*>(&sm.s_q[qr][qc]) = make_uint2(q01, q23);
            }
            dec_sync();

            u32 q_local = warp * 16u + col16;
            u32 my_qi = q0 + q_local;
            bool my_active = (my_qi < n_q);
            u32 my_rr = my_active ? (r_base + my_qi / gqa) : 0u;
            u32 my_qh = my_active ? (kvh * gqa + my_qi % gqa) : 0u;
            u64 my_list = u64(my_rr) * heads + u64(my_qh);
            u32 my_pos = my_active ? positions[my_rr] : 0u;
            u32 my_from = (my_pos > before) ? (my_pos - before) : 0u;
            u32 my_to = (u64(my_pos) + u64(after) < u64(keys)) ? (my_pos + after + 1u) : keys;
            if (!my_active) {
                my_from = 0u;
                my_to = 0u;
            }

            u32 w_lo = dec_min16((my_active && my_to > my_from) ? my_from : keys);
            u32 w_hi = dec_max16((my_active && my_to > my_from) ? my_to : 0u);
            u32 w_max_f = dec_max16(my_active ? my_from : 0u);
            u32 w_min_t = dec_min16(my_active ? my_to : 0xffffffffu);

            f32x8 o_acc[DT];
            #pragma unroll
            for (u32 dt = 0u; dt < DT; dt++) o_acc[dt] = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};
            float m_max = DEC_FLOOR;
            float l_sum = 0.0f;

            for (u32 t0 = k_start; t0 < k_end; t0 += BK) {
                dec_grp_stage_kv<D, KV_FMT, false>(
                    sm, k_buf, run_slot, kvh, kv_heads, t0, k_end, kept_mode, kept_param,
                    page_shift, page_mask, page_table, tid);
                dec_sync();

                bool warp_on = (w_lo < w_hi) && (t0 + BK > w_lo) && (t0 < w_hi);
                f32x8 sc[NT_K];
                #pragma unroll
                for (u32 nt = 0u; nt < NT_K; nt++) sc[nt] = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};
                if (warp_on) {
                    #pragma nounroll
                    for (u32 ks = 0u; ks < KS; ks++) {
                        f16x16 qf = *reinterpret_cast<const f16x16*>(&sm.s_q[q_local][ks * 16u]);
                        #pragma unroll
                        for (u32 nt = 0u; nt < NT_K; nt++) {
                            f16x16 kf = *reinterpret_cast<const f16x16*>(
                                &sm.stage.s_k[nt * 16u + col16][ks * 16u]);
                            sc[nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kf, qf, sc[nt]);
                        }
                    }
                }
                // Release stage.s_k before rb or stage.s_vt.
                dec_sync();

                bool tile_rel = (rel_win > 0u) && (t0 <= run_max_pos) &&
                                (u64(t0) + u64(BK) + u64(rel_win) > u64(run_min_pos) + 1u);
                bool full_in = (t0 >= w_max_f) && (t0 + BK <= w_min_t) && (t0 + BK <= k_end);
                if (tile_rel) {
                    if (warp_on) {
                        #pragma unroll
                        for (u32 nt = 0u; nt < NT_K; nt++) {
                            #pragma unroll
                            for (u32 e = 0u; e < 8u; e++) {
                                sm.stage.rb[warp][col16][nt * 16u + 2u * e + half] = sc[nt][e];
                            }
                        }
                        dec_lds_wait();
                        #pragma nounroll
                        for (u32 idx = 0u; idx < BK / 2u; idx++) {
                            u32 k_off = idx * 2u + half;
                            u32 kp = t0 + k_off;
                            bool seen = my_active &&
                                (full_in || (kp < k_end && kp >= my_from && kp < my_to));
                            if (!seen) {
                                sm.stage.rb[warp][col16][k_off] = DEC_FLOOR;
                            } else if (kp <= my_pos && (my_pos - kp) < rel_win) {
                                float add = (rel_mode == 0u)
                                    ? (rel_a[my_list * rel_win + (my_pos - kp)] * DEC_LOG2E)
                                    : dec_rel_dot(
                                        rel_a, rel_b, my_list * DEC_REL_DIM,
                                        my_pos - kp, rel_mode);
                                sm.stage.rb[warp][col16][k_off] += add;
                            }
                        }
                        dec_lds_wait();
                        #pragma unroll
                        for (u32 nt = 0u; nt < NT_K; nt++) {
                            #pragma unroll
                            for (u32 e = 0u; e < 8u; e++) {
                                sc[nt][e] = sm.stage.rb[warp][col16][nt * 16u + 2u * e + half];
                            }
                        }
                    }
                    dec_sync();
                } else if (warp_on && (!full_in || !my_active)) {
                    #pragma unroll
                    for (u32 nt = 0u; nt < NT_K; nt++) {
                        #pragma unroll
                        for (u32 e = 0u; e < 8u; e++) {
                            u32 kp = t0 + nt * 16u + 2u * e + half;
                            if (!my_active || kp >= k_end || kp < my_from || kp >= my_to) {
                                sc[nt][e] = DEC_FLOOR;
                            }
                        }
                    }
                }

                dec_grp_stage_kv<D, KV_FMT, true>(
                    sm, v_buf, run_slot, kvh, kv_heads, t0, k_end, kept_mode, kept_param,
                    page_shift, page_mask, page_table, tid);
                dec_sync();

                if (warp_on) {
                    float rm = DEC_FLOOR;
                    #pragma unroll
                    for (u32 nt = 0u; nt < NT_K; nt++) {
                        #pragma unroll
                        for (u32 e = 0u; e < 8u; e++) rm = fmaxf(rm, sc[nt][e]);
                    }
                    rm = fmaxf(rm, __shfl_xor(rm, 16));
                    float m_new = fmaxf(m_max, rm);
                    float m_safe = (m_new > DEC_CUT) ? m_new : 0.0f;
                    float alpha = (m_max > DEC_CUT) ? dec_exp2(m_max - m_safe) : 0.0f;
                    #pragma unroll
                    for (u32 dt = 0u; dt < DT; dt++) {
                        #pragma unroll
                        for (u32 e = 0u; e < 8u; e++) o_acc[dt][e] *= alpha;
                    }

                    float rsum = 0.0f;
                    #pragma unroll
                    for (u32 nt = 0u; nt < NT_K; nt++) {
                        f16x16 pf = dec_pack_prob(sc[nt], m_safe, sel0, sel1, rsum);
                        asm volatile("" ::: "memory");
                        #pragma unroll
                        for (u32 dt = 0u; dt < DT; dt++) {
                            f16x16 vf = dec_grp_vf<D>(sm, dt, nt, col16);
                            o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                                vf, pf, o_acc[dt]);
                            asm volatile("" ::: "memory");
                        }
                    }
                    rsum += __shfl_xor(rsum, 16);
                    l_sum = fmaf(l_sum, alpha, rsum);
                    m_max = m_new;
                }
                if (t0 + BK < k_end) dec_sync();
            }

            if (my_active) {
                dec_grp_store<D, DT>(
                    sinks, out, my_list, my_qh, splits, sp, sink_mode, half,
                    m_max, l_sum, o_acc);
            }
            if (q0 + DEC_GRP_BQ < n_q) dec_sync();
        }
        if (sub + run_len < rn) dec_sync();
        sub += run_len;
    }
}

}  // namespace

#define ROCM_DEC_ENTRY(NAME, BODY, NTHREADS, DIM, FMT)                                       \
extern "C" __global__ __launch_bounds__(NTHREADS) void NAME(                                 \
    const float* q, const u8* k_buf, const u8* v_buf,                                        \
    const u32* slots, const u32* positions, const float* sinks,                              \
    const float* rel_a, const u8* rel_b, const u32* page_table, float* out,                  \
    float scale, u32 rows, u32 keys, u32 heads, u32 kv_heads, u32 splits,                    \
    u32 before, u32 after, u32 sink_mode, u32 rel_win, u32 rel_mode,                         \
    u32 kept_mode, u32 kept_param, u32 page_shift, u32 page_mask) {                          \
    BODY<DIM, FMT>(                                                                          \
        q, k_buf, v_buf, slots, positions, sinks, rel_a, rel_b, page_table, out,             \
        scale, rows, keys, heads, kv_heads, splits, before, after, sink_mode,                \
        rel_win, rel_mode, kept_mode, kept_param, page_shift, page_mask);                    \
}

ROCM_DEC_ENTRY(rocm_dec_sunk_64_f32, dec_sunk_body, 128, 64u, 0u)
ROCM_DEC_ENTRY(rocm_dec_sunk_64_bf16, dec_sunk_body, 128, 64u, 1u)
ROCM_DEC_ENTRY(rocm_dec_sunk_64_fp8, dec_sunk_body, 128, 64u, 2u)
ROCM_DEC_ENTRY(rocm_dec_sunk_128_f32, dec_sunk_body, 128, 128u, 0u)
ROCM_DEC_ENTRY(rocm_dec_sunk_128_bf16, dec_sunk_body, 128, 128u, 1u)
ROCM_DEC_ENTRY(rocm_dec_sunk_128_fp8, dec_sunk_body, 128, 128u, 2u)
ROCM_DEC_ENTRY(rocm_dec_sunk_256_f32, dec_sunk_body, 128, 256u, 0u)
ROCM_DEC_ENTRY(rocm_dec_sunk_256_bf16, dec_sunk_body, 128, 256u, 1u)
ROCM_DEC_ENTRY(rocm_dec_sunk_256_fp8, dec_sunk_body, 128, 256u, 2u)
ROCM_DEC_ENTRY(rocm_dec_grp_64_f32, dec_sunk_grp_body, 64, 64u, 0u)
ROCM_DEC_ENTRY(rocm_dec_grp_64_bf16, dec_sunk_grp_body, 64, 64u, 1u)
ROCM_DEC_ENTRY(rocm_dec_grp_64_fp8, dec_sunk_grp_body, 64, 64u, 2u)
ROCM_DEC_ENTRY(rocm_dec_grp_128_f32, dec_sunk_grp_body, 64, 128u, 0u)
ROCM_DEC_ENTRY(rocm_dec_grp_128_bf16, dec_sunk_grp_body, 64, 128u, 1u)
ROCM_DEC_ENTRY(rocm_dec_grp_128_fp8, dec_sunk_grp_body, 64, 128u, 2u)
ROCM_DEC_ENTRY(rocm_dec_grp_256_f32, dec_sunk_grp_body, 64, 256u, 0u)
ROCM_DEC_ENTRY(rocm_dec_grp_256_bf16, dec_sunk_grp_body, 64, 256u, 1u)
ROCM_DEC_ENTRY(rocm_dec_grp_256_fp8, dec_sunk_grp_body, 64, 256u, 2u)

// Merges split-K partials and folds optional sinks.
extern "C" __global__ __launch_bounds__(256) void rocm_dec_merge(
    const float* parts,
    const float* sinks,
    float* out,
    u32 lists,
    u32 heads,
    u32 width,
    u32 splits,
    u32 sink_mode) {
    u32 list = blockIdx.x;
    u32 d = threadIdx.x;
    if (list >= lists || d >= width) return;

    u64 stride = u64(width + 2u);
    u64 base = u64(list) * splits * stride;
    float best = dec_neg_inf();
    bool any = false;
    for (u32 s = 0u; s < splits; s++) {
        u64 p = base + u64(s) * stride;
        if (dec_live(parts[p + 1u])) {
            float m = parts[p];
            best = any ? fmaxf(best, m) : m;
            any = true;
        }
    }
    float sk2 = dec_neg_inf();
    bool has_sk = false;
    if (sink_mode > 0u) {
        u64 sat = (sink_mode == 1u) ? u64(list % heads) : u64(list);
        float sk = sinks[sat];
        has_sk = !dec_neg_inf_bits(sk);
        sk2 = sk * DEC_LOG2E;
        if (has_sk) {
            best = any ? fmaxf(best, sk2) : sk2;
        }
    }
    float denom = has_sk ? dec_exp2(sk2 - best) : 0.0f;
    float sum = 0.0f;
    for (u32 s = 0u; s < splits; s++) {
        u64 p = base + u64(s) * stride;
        float lv = parts[p + 1u];
        if (dec_live(lv)) {
            float sc = dec_exp2(parts[p] - best);
            denom = fmaf(lv, sc, denom);
            sum = fmaf(parts[p + 2u + d], sc, sum);
        }
    }
    float inv = (any && dec_live(denom)) ? (1.0f / denom) : 0.0f;
    out[u64(list) * width + d] = sum * inv;
}

#endif  // defined(TESSERA_HIP)
