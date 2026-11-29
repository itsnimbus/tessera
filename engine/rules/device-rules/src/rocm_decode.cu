// RDNA 3/3.5 HIP GQA-shared split-K decode attention kernels.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_HIP)

namespace {

constexpr u32 DEC_WARPS = 4u;
constexpr u32 DEC_THREADS = 128u;
constexpr u32 DEC_REL_DIM = 16u;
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

template <u32 CW, bool BF16>
TESSERA_FN void dec_load(const u8* buf, u64 off, float dst[CW]) {
    if constexpr (CW == 2u) {
        if constexpr (BF16) {
            u32 w = *reinterpret_cast<const u32*>(buf + (off << 1u));
            dst[0] = __uint_as_float(w << 16u);
            dst[1] = __uint_as_float(w & 0xffff0000u);
        } else {
            float2 v = *reinterpret_cast<const float2*>(buf + (off << 2u));
            dst[0] = v.x;
            dst[1] = v.y;
        }
    } else {
        if constexpr (BF16) {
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
template <u32 D>
TESSERA_FN void dec_empty(
    float* out, u32 row, u32 kvh, u32 heads, u32 gqa, u32 splits, u32 sp, u32 tid) {
    for (u32 g = 0u; g < gqa; g++) {
        u64 list = u64(row) * heads + u64(kvh * gqa + g);
        if (splits == 1u) {
            for (u32 d = tid; d < D; d += DEC_THREADS) {
                out[list * u64(D) + d] = 0.0f;
            }
        } else {
            u64 pbase = (list * splits + sp) * u64(D + 2u);
            if (tid == 0u) {
                out[pbase] = dec_neg_inf();
                out[pbase + 1u] = 0.0f;
            }
            for (u32 d = tid; d < D; d += DEC_THREADS) {
                out[pbase + 2u + d] = 0.0f;
            }
        }
    }
}

template <u32 D, bool KV_BF16>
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
        dec_empty<D>(out, row, kvh, heads, gqa, splits, sp, tid);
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
                dec_load<CW, KV_BF16>(k_buf, kv_base + u64(c * 128u + lane * CW), kv[c]);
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
                dec_load<CW, KV_BF16>(v_buf, kv_base + u64(c * 128u + lane * CW), vv[c]);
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

}  // namespace

#define ROCM_DEC_ENTRY(NAME, DIM, BF16)                                                      \
extern "C" __global__ __launch_bounds__(128) void NAME(                                      \
    const float* q, const u8* k_buf, const u8* v_buf,                                        \
    const u32* slots, const u32* positions, const float* sinks,                              \
    const float* rel_a, const u8* rel_b, const u32* page_table, float* out,                  \
    float scale, u32 rows, u32 keys, u32 heads, u32 kv_heads, u32 splits,                    \
    u32 before, u32 after, u32 sink_mode, u32 rel_win, u32 rel_mode,                         \
    u32 kept_mode, u32 kept_param, u32 page_shift, u32 page_mask) {                          \
    dec_sunk_body<DIM, BF16>(                                                                \
        q, k_buf, v_buf, slots, positions, sinks, rel_a, rel_b, page_table, out,             \
        scale, rows, keys, heads, kv_heads, splits, before, after, sink_mode,                \
        rel_win, rel_mode, kept_mode, kept_param, page_shift, page_mask);                    \
}

ROCM_DEC_ENTRY(rocm_dec_sunk_64_f32, 64u, false)
ROCM_DEC_ENTRY(rocm_dec_sunk_64_bf16, 64u, true)
ROCM_DEC_ENTRY(rocm_dec_sunk_128_f32, 128u, false)
ROCM_DEC_ENTRY(rocm_dec_sunk_128_bf16, 128u, true)
ROCM_DEC_ENTRY(rocm_dec_sunk_256_f32, 256u, false)
ROCM_DEC_ENTRY(rocm_dec_sunk_256_bf16, 256u, true)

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
