// CUDA and RDNA 3/3.5 HIP GQA-shared split-K decode attention kernels.

#include <tessera/1/core>
#include "decode.cuh"
#include "decode_grp.cuh"
#include "decode_tc.cuh"

using namespace tessera;

#if defined(TESSERA_CUDA) || defined(TESSERA_HIP)

namespace {

TESSERA_FN float dec_warp_sum(float v) {
#if defined(TESSERA_CUDA)
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
#else
    v += __shfl_xor(v, 16);
    v += __shfl_xor(v, 8);
    v += __shfl_xor(v, 4);
    v += __shfl_xor(v, 2);
    v += __shfl_xor(v, 1);
#endif
    return v;
}

// KV_FMT: 0 = f32, 1 = bf16, 2 = fp8 e4m3.
template <u32 CW, u32 KV_FMT>
TESSERA_FN void dec_load(const u8* buf, u64 off, float dst[CW]) {
    if constexpr (CW == 2u) {
        if constexpr (KV_FMT == 1u) {
            u32 w = *reinterpret_cast<const u32*>(buf + (off << 1u));
            dst[0] = __uint_as_float(w << 16u);
            dst[1] = __uint_as_float(w & 0xffff0000u);
        } else if constexpr (KV_FMT == 2u) {
            u16 w = *reinterpret_cast<const u16*>(buf + off);
            float4 v = prim::from_e4m3x4(u32(w));
            dst[0] = v.x;
            dst[1] = v.y;
        } else {
            float2 v = *reinterpret_cast<const float2*>(buf + (off << 2u));
            dst[0] = v.x;
            dst[1] = v.y;
        }
    } else {
        if constexpr (KV_FMT == 1u) {
            uint2 w = *reinterpret_cast<const uint2*>(buf + (off << 1u));
            dst[0] = __uint_as_float(w.x << 16u);
            dst[1] = __uint_as_float(w.x & 0xffff0000u);
            dst[2] = __uint_as_float(w.y << 16u);
            dst[3] = __uint_as_float(w.y & 0xffff0000u);
        } else if constexpr (KV_FMT == 2u) {
            u32 w = *reinterpret_cast<const u32*>(buf + off);
            float4 v = prim::from_e4m3x4(w);
            dst[0] = v.x;
            dst[1] = v.y;
            dst[2] = v.z;
            dst[3] = v.w;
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

// Updates online softmax for one key vector.
template <u32 GC, u32 NC, u32 CW>
TESSERA_FN void dec_score_k(
    const float qv[GC][NC][CW],
    const float rv[GC],
    const float kv[NC][CW],
    const float* rel_a,
    const u8* rel_b,
    u32 row,
    u32 pos,
    u32 t,
    u32 kvh,
    u32 g0,
    u32 gn,
    u32 gqa,
    u32 heads,
    u32 rel_win,
    u32 rel_mode,
    u32 lane,
    float m_g[GC],
    float l_g[GC],
    float corr_g[GC],
    float wt_g[GC]) {
    bool has_rel = (rel_win > 0u) && (t <= pos) && ((pos - t) < rel_win);
    u32 dist = pos - t;
    float kb = 0.0f;
    if (has_rel && rel_mode > 0u && lane < DEC_REL_DIM) {
        u64 kr_off = u64(dist) * DEC_REL_DIM + lane;
#if defined(TESSERA_CUDA)
        kb = (rel_mode == 1u)
            ? prim::from_bf16(__ldg(reinterpret_cast<const u16*>(rel_b) + kr_off))
            : __ldg(reinterpret_cast<const float*>(rel_b) + kr_off);
#else
        kb = (rel_mode == 1u)
            ? prim::from_bf16(reinterpret_cast<const u16*>(rel_b)[kr_off])
            : reinterpret_cast<const float*>(rel_b)[kr_off];
#endif
    }
    #pragma unroll
    for (u32 g = 0u; g < GC; g++) {
        corr_g[g] = 1.0f;
        wt_g[g] = 0.0f;
        if (g < gn) {
            float dot = (has_rel && rel_mode > 0u) ? (rv[g] * kb) : 0.0f;
            #pragma unroll
            for (u32 c = 0u; c < NC; c++) {
                #pragma unroll
                for (u32 i = 0u; i < CW; i++) {
                    dot = fmaf(qv[g][c][i], kv[c][i], dot);
                }
            }
            float score = dec_warp_sum(dot);
            if (has_rel && rel_mode == 0u) {
                u64 list = u64(row) * heads + u64(kvh * gqa + g0 + g);
                score += rel_a[list * rel_win + dist] * DEC_LOG2E;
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
}

// Accumulates one value vector with current softmax weights.
template <u32 GC, u32 NC, u32 CW>
TESSERA_FN void dec_accum_v(
    const float vv[NC][CW],
    u32 gn,
    const float corr_g[GC],
    const float wt_g[GC],
    float acc[GC][NC][CW]) {
    #pragma unroll
    for (u32 g = 0u; g < GC; g++) {
        if (g < gn) {
            #pragma unroll
            for (u32 c = 0u; c < NC; c++) {
                #pragma unroll
                for (u32 i = 0u; i < CW; i++) {
                    acc[g][c][i] = fmaf(vv[c][i], wt_g[g], acc[g][c][i] * corr_g[g]);
                }
            }
        }
    }
}

// Loads query and optional relative vector for one GQA group.
template <u32 D, u32 GC, u32 NC, u32 CW>
TESSERA_FN void dec_init_group(
    const float* q,
    const float* rel_a,
    u32 row,
    u32 kvh,
    u32 g0,
    u32 gn,
    u32 gqa,
    u32 heads,
    u32 rel_mode,
    u32 lane,
    float qscale,
    float qv[GC][NC][CW],
    float acc[GC][NC][CW],
    float rv[GC],
    float m_g[GC],
    float l_g[GC]) {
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
                dec_load<CW, 0u>(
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
}

// Accumulates one global-memory KV position into group state.
template <u32 D, u32 KV_FMT, u32 GC, u32 NC, u32 CW>
TESSERA_FN void dec_step_global(
    const DecArgs& a,
    const float qv[GC][NC][CW],
    const float rv[GC],
    u32 slot,
    u32 row,
    u32 pos,
    u32 t,
    u32 kvh,
    u32 g0,
    u32 gn,
    u32 gqa,
    u32 lane,
    float m_g[GC],
    float l_g[GC],
    float acc[GC][NC][CW]) {
    u32 kv_row = dec_kept_row(
        slot, t, a.kept_mode, a.kept_param, a.page_shift, a.page_mask, a.page_table);
    u64 kv_base = (u64(kv_row) * a.kv_heads + kvh) * u64(D);
    float kv[NC][CW];
    #pragma unroll
    for (u32 c = 0u; c < NC; c++) {
        dec_load<CW, KV_FMT>(a.k_buf, kv_base + u64(c * 128u + lane * CW), kv[c]);
    }
    float corr_g[GC];
    float wt_g[GC];
    dec_score_k<GC, NC, CW>(
        qv, rv, kv, a.rel_a, a.rel_b, row, pos, t, kvh, g0, gn, gqa, a.heads,
        a.rel_win, a.rel_mode, lane, m_g, l_g, corr_g, wt_g);

    float vv[NC][CW];
    #pragma unroll
    for (u32 c = 0u; c < NC; c++) {
        dec_load<CW, KV_FMT>(a.v_buf, kv_base + u64(c * 128u + lane * CW), vv[c]);
    }
    dec_accum_v<GC, NC, CW>(vv, gn, corr_g, wt_g, acc);
}

template <u32 D>
struct DecDims {
    static constexpr u32 NC = (D == 256u) ? 2u : 1u;
    static constexpr u32 CW = (D == 64u) ? 2u : 4u;
    static constexpr u32 GC = (D == 256u) ? 2u : 4u;
};

template <u32 D, u32 KV_FMT>
TESSERA_FN void dec_sunk_body(const DecArgs& a) {
    using Dim = DecDims<D>;
    __shared__ float sm_o[DEC_WARPS][D];
    __shared__ float sm_m[DEC_WARPS];
    __shared__ float sm_l[DEC_WARPS];

    u32 sp = blockIdx.x % a.splits;
    u32 rk = blockIdx.x / a.splits;
    u32 kvh = rk % a.kv_heads;
    u32 row = rk / a.kv_heads;
    if (row >= a.rows) return;

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 gqa = a.heads / a.kv_heads;
    u32 slot = a.slots[row];
    u32 pos = a.positions[row];

    u32 from, to;
    dec_window(a, pos, from, to);
    u32 k_start, k_end;
    dec_split_span(from, to, a.splits, sp, k_start, k_end);

    if (k_start >= k_end) {
        dec_empty<D>(a.out, row, kvh, a.heads, gqa, a.splits, sp, tid);
        return;
    }

    float qscale = a.scale * DEC_LOG2E;
    for (u32 g0 = 0u; g0 < gqa; g0 += Dim::GC) {
        u32 gn = (gqa - g0 < Dim::GC) ? (gqa - g0) : Dim::GC;
        float qv[Dim::GC][Dim::NC][Dim::CW];
        float acc[Dim::GC][Dim::NC][Dim::CW];
        float rv[Dim::GC];
        float m_g[Dim::GC];
        float l_g[Dim::GC];
        dec_init_group<D, Dim::GC, Dim::NC, Dim::CW>(
            a.q, a.rel_a, row, kvh, g0, gn, gqa, a.heads, a.rel_mode, lane, qscale,
            qv, acc, rv, m_g, l_g);

        for (u32 t = k_start + warp; t < k_end; t += DEC_WARPS) {
            dec_step_global<D, KV_FMT, Dim::GC, Dim::NC, Dim::CW>(
                a, qv, rv, slot, row, pos, t, kvh, g0, gn, gqa, lane, m_g, l_g, acc);
        }

        for (u32 g = 0u; g < gn; g++) {
            u32 qh = kvh * gqa + g0 + g;
            if (lane == 0u) {
                sm_m[warp] = m_g[g];
                sm_l[warp] = l_g[g];
            }
            #pragma unroll
            for (u32 c = 0u; c < Dim::NC; c++) {
                u32 base_d = c * 128u + lane * Dim::CW;
                #pragma unroll
                for (u32 i = 0u; i < Dim::CW; i++) {
                    sm_o[warp][base_d + i] = acc[g][c][i];
                }
            }
            dec_finish<D>(
                a.sinks, a.out, row, qh, a.heads, a.splits, sp, a.sink_mode, tid, sm_o, sm_m, sm_l);
        }
    }
}

// Writes one warp result directly to output or split.
template <u32 D, u32 NC, u32 CW>
TESSERA_FN void dec_warp_write(
    const float* sinks,
    float* out,
    u32 row,
    u32 qh,
    u32 heads,
    u32 splits,
    u32 sp,
    u32 sink_mode,
    u32 lane,
    float mv,
    float lv,
    const float acc[NC][CW]) {
    u64 list = u64(row) * heads + qh;
    bool seen = dec_live(lv);
    if (splits == 1u) {
        float best = mv;
        float denom = lv;
        float corr = 1.0f;
        if (sink_mode > 0u) {
            u64 sat = (sink_mode == 1u) ? u64(qh) : list;
            float sk = sinks[sat];
            if (!dec_neg_inf_bits(sk)) {
                float sk2 = sk * DEC_LOG2E;
                best = seen ? fmaxf(mv, sk2) : sk2;
                corr = seen ? dec_exp2(mv - best) : 0.0f;
                denom = fmaf(lv, corr, dec_exp2(sk2 - best));
            }
        }
        float sc = (seen && dec_live(denom)) ? (corr / denom) : 0.0f;
        #pragma unroll
        for (u32 c = 0u; c < NC; c++) {
            u32 base_d = c * 128u + lane * CW;
            #pragma unroll
            for (u32 i = 0u; i < CW; i++) {
                out[list * u64(D) + base_d + i] = acc[c][i] * sc;
            }
        }
    } else {
        u64 pbase = (list * splits + sp) * u64(D + 2u);
        if (lane == 0u) {
            out[pbase] = seen ? mv : dec_neg_inf();
            out[pbase + 1u] = lv;
        }
        #pragma unroll
        for (u32 c = 0u; c < NC; c++) {
            u32 base_d = c * 128u + lane * CW;
            #pragma unroll
            for (u32 i = 0u; i < CW; i++) {
                out[pbase + 2u + base_d + i] = acc[c][i];
            }
        }
    }
}

// Four-row shared-KV split-K verify attention, one row per warp.
template <u32 D, u32 KV_FMT>
TESSERA_FN void dec_verify_body(const DecArgs& a) {
    using Dim = DecDims<D>;
    __shared__ union {
        struct {
            float k[DEC_WARPS][D];
            float v[DEC_WARPS][D];
        } f;
        struct {
            u32 k[(KV_FMT == 2u && D == 128u) ? 16u : 1u][32u];
            u32 v[(KV_FMT == 2u && D == 128u) ? 16u : 1u][32u];
        } p8;
    } sm;
    __shared__ u32 sm_slot[DEC_WARPS];
    __shared__ u32 sm_pos[DEC_WARPS];

    u32 sp = blockIdx.x % a.splits;
    u32 rk = blockIdx.x / a.splits;
    u32 kvh = rk % a.kv_heads;
    u32 row_base = (rk / a.kv_heads) * DEC_WARPS;
    if (row_base >= a.rows) return;

    u32 warp = threadIdx.x >> 5u;
    u32 lane = threadIdx.x & 31u;
    u32 row = row_base + warp;
    u32 rn = (a.rows - row_base < DEC_WARPS) ? (a.rows - row_base) : DEC_WARPS;
    bool live = (warp < rn);
    if (lane == 0u) {
        sm_slot[warp] = live ? a.slots[row] : 0u;
        sm_pos[warp] = live ? a.positions[row] : 0u;
    }
    prim::block_sync();

    u32 slot0 = sm_slot[0];
    bool shared_slot = true;
    u32 u_from = a.keys;
    u32 u_to = 0u;
    for (u32 w = 0u; w < rn; w++) {
        if (sm_slot[w] != slot0) shared_slot = false;
        u32 pw = sm_pos[w];
        u32 fw, tw;
        dec_window(a, pw, fw, tw);
        if (fw < u_from) u_from = fw;
        if (tw > u_to) u_to = tw;
    }

    u32 gqa = a.heads / a.kv_heads;
    u32 slot_w = sm_slot[warp];
    u32 pos_w = sm_pos[warp];
    u32 my_from, my_to;
    dec_window(a, pos_w, my_from, my_to);
    u32 k_start, k_end;
    dec_split_span(
        shared_slot ? u_from : my_from, shared_slot ? u_to : my_to, a.splits, sp, k_start, k_end);

    float qscale = a.scale * DEC_LOG2E;
    for (u32 g0 = 0u; g0 < gqa; g0 += Dim::GC) {
        u32 gn = (gqa - g0 < Dim::GC) ? (gqa - g0) : Dim::GC;
        float qv[Dim::GC][Dim::NC][Dim::CW];
        float acc[Dim::GC][Dim::NC][Dim::CW];
        float rv[Dim::GC];
        float m_g[Dim::GC];
        float l_g[Dim::GC];
        if (live) {
            dec_init_group<D, Dim::GC, Dim::NC, Dim::CW>(
                a.q, a.rel_a, row, kvh, g0, gn, gqa, a.heads, a.rel_mode, lane, qscale,
                qv, acc, rv, m_g, l_g);
        }

        if (shared_slot) {
            if constexpr (KV_FMT == 2u && D == 128u) {
                for (u32 t0 = k_start; t0 < k_end; t0 += 16u) {
                    u32 rk_v[4], rv_v[4];
                    #pragma unroll
                    for (u32 s = 0u; s < 4u; s++) {
                        u32 tk = t0 + s * DEC_WARPS + warp;
                        if (tk < k_end) {
                            u32 kv_row = dec_kept_row(
                                slot0, tk, a.kept_mode, a.kept_param, a.page_shift, a.page_mask,
                                a.page_table);
                            u64 kv_base = (u64(kv_row) * a.kv_heads + kvh) * 128ull + u64(lane * 4u);
                            rk_v[s] = *reinterpret_cast<const u32*>(a.k_buf + kv_base);
                            rv_v[s] = *reinterpret_cast<const u32*>(a.v_buf + kv_base);
                        } else {
                            rk_v[s] = 0u;
                            rv_v[s] = 0u;
                        }
                    }
                    #pragma unroll
                    for (u32 s = 0u; s < 4u; s++) {
                        sm.p8.k[s * DEC_WARPS + warp][lane] = rk_v[s];
                        sm.p8.v[s * DEC_WARPS + warp][lane] = rv_v[s];
                    }
                    prim::block_sync();
                    if (live) {
                        u32 tn = (k_end - t0 < 16u) ? (k_end - t0) : 16u;
                        for (u32 j0 = 0u; j0 < tn; j0 += 4u) {
                            u32 jn = (tn - j0 < 4u) ? (tn - j0) : 4u;
                            float sc[Dim::GC][4];
                            u32 vmask = 0u;
                            #pragma unroll
                            for (u32 q = 0u; q < 4u; q++) {
                                u32 j = j0 + q;
                                u32 t = t0 + j;
                                bool ok = (q < jn) && (t >= my_from) && (t < my_to);
                                if (ok) {
                                    vmask |= (1u << q);
                                    float4 kf = prim::from_e4m3x4(sm.p8.k[j][lane]);
                                    bool has_rel = (a.rel_win > 0u) && (t <= pos_w) && ((pos_w - t) < a.rel_win);
                                    u32 dist = pos_w - t;
                                    float kb = 0.0f;
                                    if (has_rel && a.rel_mode > 0u && lane < DEC_REL_DIM) {
                                        u64 kr_off = u64(dist) * DEC_REL_DIM + lane;
#if defined(TESSERA_CUDA)
                                        kb = (a.rel_mode == 1u)
                                            ? prim::from_bf16(__ldg(reinterpret_cast<const u16*>(a.rel_b) + kr_off))
                                            : __ldg(reinterpret_cast<const float*>(a.rel_b) + kr_off);
#else
                                        kb = (a.rel_mode == 1u)
                                            ? prim::from_bf16(reinterpret_cast<const u16*>(a.rel_b)[kr_off])
                                            : reinterpret_cast<const float*>(a.rel_b)[kr_off];
#endif
                                    }
                                    #pragma unroll
                                    for (u32 g = 0u; g < Dim::GC; g++) {
                                        if (g < gn) {
                                            float dot = (has_rel && a.rel_mode > 0u) ? (rv[g] * kb) : 0.0f;
                                            dot = fmaf(qv[g][0][0], kf.x, dot);
                                            dot = fmaf(qv[g][0][1], kf.y, dot);
                                            dot = fmaf(qv[g][0][2], kf.z, dot);
                                            dot = fmaf(qv[g][0][3], kf.w, dot);
                                            float score = dec_warp_sum(dot);
                                            if (has_rel && a.rel_mode == 0u) {
                                                u64 list = u64(row) * a.heads + u64(kvh * gqa + g0 + g);
                                                score += a.rel_a[list * a.rel_win + dist] * DEC_LOG2E;
                                            }
                                            sc[g][q] = score;
                                        }
                                    }
                                }
                            }
                            if (vmask == 0u) continue;
                            #pragma unroll
                            for (u32 g = 0u; g < Dim::GC; g++) {
                                if (g < gn) {
                                    float bmax = dec_neg_inf();
                                    #pragma unroll
                                    for (u32 q = 0u; q < 4u; q++) {
                                        if ((vmask & (1u << q)) != 0u) bmax = fmaxf(bmax, sc[g][q]);
                                    }
                                    bool seen = dec_live(l_g[g]);
                                    float next = seen ? fmaxf(m_g[g], bmax) : bmax;
                                    float corr = seen ? dec_exp2(m_g[g] - next) : 0.0f;
                                    m_g[g] = next;
                                    float ls = l_g[g] * corr;
                                    #pragma unroll
                                    for (u32 q = 0u; q < 4u; q++) {
                                        bool active = ((vmask & (1u << q)) != 0u) && !dec_neg_inf_bits(sc[g][q]);
                                        float w = active ? dec_exp2(sc[g][q] - next) : 0.0f;
                                        sc[g][q] = w;
                                        ls += w;
                                    }
                                    l_g[g] = ls;
                                    #pragma unroll
                                    for (u32 i = 0u; i < 4u; i++) acc[g][0][i] *= corr;
                                }
                            }
                            #pragma unroll
                            for (u32 q = 0u; q < 4u; q++) {
                                if ((vmask & (1u << q)) == 0u) continue;
                                float4 vf = prim::from_e4m3x4(sm.p8.v[j0 + q][lane]);
                                #pragma unroll
                                for (u32 g = 0u; g < Dim::GC; g++) {
                                    if (g < gn) {
                                        float w = sc[g][q];
                                        acc[g][0][0] = fmaf(vf.x, w, acc[g][0][0]);
                                        acc[g][0][1] = fmaf(vf.y, w, acc[g][0][1]);
                                        acc[g][0][2] = fmaf(vf.z, w, acc[g][0][2]);
                                        acc[g][0][3] = fmaf(vf.w, w, acc[g][0][3]);
                                    }
                                }
                            }
                        }
                    }
                    prim::block_sync();
                }
            } else {
            for (u32 t0 = k_start; t0 < k_end; t0 += DEC_WARPS) {
                u32 tk = t0 + warp;
                if (tk < k_end) {
                    u32 kv_row = dec_kept_row(
                        slot0, tk, a.kept_mode, a.kept_param, a.page_shift, a.page_mask,
                        a.page_table);
                    u64 kv_base = (u64(kv_row) * a.kv_heads + kvh) * u64(D);
                    float tmp[Dim::CW];
                    #pragma unroll
                    for (u32 c = 0u; c < Dim::NC; c++) {
                        u32 d0 = c * 128u + lane * Dim::CW;
                        dec_load<Dim::CW, KV_FMT>(a.k_buf, kv_base + u64(d0), tmp);
                        #pragma unroll
                        for (u32 i = 0u; i < Dim::CW; i++) {
                            sm.f.k[warp][d0 + i] = tmp[i];
                        }
                        dec_load<Dim::CW, KV_FMT>(a.v_buf, kv_base + u64(d0), tmp);
                        #pragma unroll
                        for (u32 i = 0u; i < Dim::CW; i++) {
                            sm.f.v[warp][d0 + i] = tmp[i];
                        }
                    }
                }
                prim::block_sync();
                if (live) {
                    u32 tn = (k_end - t0 < DEC_WARPS) ? (k_end - t0) : DEC_WARPS;
                    for (u32 j = 0u; j < tn; j++) {
                        u32 t = t0 + j;
                        if (t < my_from || t >= my_to) continue;
                        float kv[Dim::NC][Dim::CW];
                        #pragma unroll
                        for (u32 c = 0u; c < Dim::NC; c++) {
                            u32 d0 = c * 128u + lane * Dim::CW;
                            #pragma unroll
                            for (u32 i = 0u; i < Dim::CW; i++) {
                                kv[c][i] = sm.f.k[j][d0 + i];
                            }
                        }
                        float corr_g[Dim::GC];
                        float wt_g[Dim::GC];
                        dec_score_k<Dim::GC, Dim::NC, Dim::CW>(
                            qv, rv, kv, a.rel_a, a.rel_b, row, pos_w, t, kvh, g0, gn, gqa, a.heads,
                            a.rel_win, a.rel_mode, lane, m_g, l_g, corr_g, wt_g);

                        float vv[Dim::NC][Dim::CW];
                        #pragma unroll
                        for (u32 c = 0u; c < Dim::NC; c++) {
                            u32 d0 = c * 128u + lane * Dim::CW;
                            #pragma unroll
                            for (u32 i = 0u; i < Dim::CW; i++) {
                                vv[c][i] = sm.f.v[j][d0 + i];
                            }
                        }
                        dec_accum_v<Dim::GC, Dim::NC, Dim::CW>(vv, gn, corr_g, wt_g, acc);
                    }
                }
                prim::block_sync();
            }
            }
        } else if (live) {
            for (u32 t = k_start; t < k_end; t++) {
                dec_step_global<D, KV_FMT, Dim::GC, Dim::NC, Dim::CW>(
                    a, qv, rv, slot_w, row, pos_w, t, kvh, g0, gn, gqa, lane, m_g, l_g, acc);
            }
        }

        if (live) {
            #pragma unroll
            for (u32 g = 0u; g < Dim::GC; g++) {
                if (g < gn) {
                    dec_warp_write<D, Dim::NC, Dim::CW>(
                        a.sinks, a.out, row, kvh * gqa + g0 + g, a.heads, a.splits, sp,
                        a.sink_mode, lane, m_g[g], l_g[g], acc[g]);
                }
            }
        }
    }
}

}  // namespace

#if defined(TESSERA_CUDA)
#define ROCM_DEC_BOUNDS __launch_bounds__(128, 4)
#else
#define ROCM_DEC_BOUNDS __launch_bounds__(128)
#endif

#define ROCM_DEC_ENTRY(NAME, BODY, DIM, FMT) ROCM_DEC_ENTRY_AT(NAME, BODY, DIM, FMT, ROCM_DEC_BOUNDS)

#define ROCM_DEC_ENTRY_AT(NAME, BODY, DIM, FMT, BOUNDS)                                      \
extern "C" __global__ BOUNDS void NAME(                                                      \
    const float* q, const u8* k_buf, const u8* v_buf,                                        \
    const u32* slots, const u32* positions, const float* sinks,                              \
    const float* rel_a, const u8* rel_b, const u32* page_table, float* out,                  \
    float scale, u32 rows, u32 keys, u32 heads, u32 kv_heads, u32 splits,                    \
    u32 before, u32 after, u32 sink_mode, u32 rel_win, u32 rel_mode,                         \
    u32 kept_mode, u32 kept_param, u32 page_shift, u32 page_mask) {                          \
    DecArgs args{                                                                            \
        q, k_buf, v_buf, slots, positions, sinks, rel_a, rel_b, page_table, out,             \
        scale, rows, keys, heads, kv_heads, splits, before, after, sink_mode,                \
        rel_win, rel_mode, kept_mode, kept_param, page_shift, page_mask};                    \
    BODY<DIM, FMT>(args);                                                                    \
}

ROCM_DEC_ENTRY(rocm_dec_sunk_64_f32, dec_sunk_body, 64u, 0u)
ROCM_DEC_ENTRY(rocm_dec_sunk_64_bf16, dec_sunk_body, 64u, 1u)
ROCM_DEC_ENTRY(rocm_dec_sunk_64_fp8, dec_sunk_body, 64u, 2u)
ROCM_DEC_ENTRY(rocm_dec_sunk_128_f32, dec_sunk_body, 128u, 0u)
ROCM_DEC_ENTRY(rocm_dec_sunk_128_bf16, dec_sunk_body, 128u, 1u)
ROCM_DEC_ENTRY(rocm_dec_sunk_128_fp8, dec_sunk_body, 128u, 2u)
ROCM_DEC_ENTRY(rocm_dec_sunk_256_f32, dec_sunk_body, 256u, 0u)
ROCM_DEC_ENTRY(rocm_dec_sunk_256_bf16, dec_sunk_body, 256u, 1u)
ROCM_DEC_ENTRY(rocm_dec_sunk_256_fp8, dec_sunk_body, 256u, 2u)

ROCM_DEC_ENTRY(rocm_dec_verify_64_f32, dec_verify_body, 64u, 0u)
ROCM_DEC_ENTRY(rocm_dec_verify_64_bf16, dec_verify_body, 64u, 1u)
ROCM_DEC_ENTRY(rocm_dec_verify_64_fp8, dec_verify_body, 64u, 2u)
ROCM_DEC_ENTRY(rocm_dec_verify_128_f32, dec_verify_body, 128u, 0u)
ROCM_DEC_ENTRY(rocm_dec_verify_128_bf16, dec_verify_body, 128u, 1u)
ROCM_DEC_ENTRY(rocm_dec_verify_128_fp8, dec_verify_body, 128u, 2u)
ROCM_DEC_ENTRY(rocm_dec_verify_256_f32, dec_verify_body, 256u, 0u)
ROCM_DEC_ENTRY(rocm_dec_verify_256_bf16, dec_verify_body, 256u, 1u)
ROCM_DEC_ENTRY(rocm_dec_verify_256_fp8, dec_verify_body, 256u, 2u)

#if defined(TESSERA_HIP)
ROCM_DEC_ENTRY_AT(rocm_dec_grp_64_f32, dec_grp_body, 64u, 0u, __launch_bounds__(64))
ROCM_DEC_ENTRY_AT(rocm_dec_grp_64_bf16, dec_grp_body, 64u, 1u, __launch_bounds__(64))
ROCM_DEC_ENTRY_AT(rocm_dec_grp_128_f32, dec_grp_body, 128u, 0u, __launch_bounds__(64))
ROCM_DEC_ENTRY_AT(rocm_dec_grp_128_bf16, dec_grp_body, 128u, 1u, __launch_bounds__(64))
ROCM_DEC_ENTRY_AT(rocm_dec_grp_256_f32, dec_grp_body, 256u, 0u, __launch_bounds__(64))
ROCM_DEC_ENTRY_AT(rocm_dec_grp_256_bf16, dec_grp_body, 256u, 1u, __launch_bounds__(64))
#endif

#if defined(TESSERA_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define DEC_TC_128_THREADS 128
#define DEC_TC_128_MIN_BLOCKS 4
#define DEC_TC_256_THREADS 384
#define DEC_TC_256_MIN_BLOCKS 1
#define CUDA_DEC_TC_ENTRY(NAME, BODY, DIM, FMT, BOUNDS)                                      \
extern "C" __global__ BOUNDS void NAME(                                                      \
    const float* q, const u8* k_buf, const u8* v_buf,                                        \
    const u32* slots, const u32* positions, const float* sinks,                              \
    const float* rel_a, const u8* rel_b, const u32* page_table, float* out,                  \
    float scale, u32 rows, u32 keys, u32 heads, u32 kv_heads, u32 splits,                    \
    u32 before, u32 after, u32 sink_mode, u32 rel_win, u32 rel_mode,                         \
    u32 kept_mode, u32 kept_param, u32 page_shift, u32 page_mask,                            \
    const u8* k_host, const u8* v_host) {                                                    \
    DecArgs args{                                                                            \
        q, k_buf, v_buf, slots, positions, sinks, rel_a, rel_b, page_table, out,             \
        scale, rows, keys, heads, kv_heads, splits, before, after, sink_mode,                \
        rel_win, rel_mode, kept_mode, kept_param, page_shift, page_mask};                    \
    BODY<DIM, FMT>(args, k_host, v_host);                                                    \
}

CUDA_DEC_TC_ENTRY(
    cuda_dec_verify_tc_128_fp8_v2,
    dec_verify_tc_body,
    128u,
    2u,
    __launch_bounds__(DEC_TC_128_THREADS, DEC_TC_128_MIN_BLOCKS))
CUDA_DEC_TC_ENTRY(
    cuda_dec_verify_tc_256_fp8,
    dec_verify_tc_body,
    256u,
    2u,
    __launch_bounds__(DEC_TC_256_THREADS, DEC_TC_256_MIN_BLOCKS))
#endif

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
