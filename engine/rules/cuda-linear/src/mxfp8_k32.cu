// Fused MXFP8 HyperConn up-mix and K%32 linear CUDA kernels.

#include <tessera/1/core>
#include <tessera/1/matmul>
#include <tessera/1/mma>
#include "mxfp8_k32_tc.cuh"

#if defined(TESSERA_CUDA)

using namespace tessera;

namespace {

TESSERA_FN float mk_ld_e(const u8* p, u64 idx, bool bf16) {
    if (bf16) return __uint_as_float(u32(__ldg(reinterpret_cast<const u16*>(p) + idx)) << 16u);
    return __ldg(reinterpret_cast<const float*>(p) + idx);
}

TESSERA_FN float2 mk_ld_e2(const u8* p, u64 idx, bool bf16) {
    if (bf16) {
        u32 h = __ldg(reinterpret_cast<const u32*>(reinterpret_cast<const u16*>(p) + idx));
        return make_float2(__uint_as_float(h << 16u), __uint_as_float(h & 0xFFFF0000u));
    }
    return __ldg(reinterpret_cast<const float2*>(reinterpret_cast<const float*>(p) + idx));
}

TESSERA_FN float4 mk_ld_e4(const u8* p, u64 idx, bool bf16) {
    if (bf16) {
        uint2 h = __ldg(reinterpret_cast<const uint2*>(reinterpret_cast<const u16*>(p) + idx));
        return make_float4(__uint_as_float(h.x << 16u), __uint_as_float(h.x & 0xFFFF0000u),
                           __uint_as_float(h.y << 16u), __uint_as_float(h.y & 0xFFFF0000u));
    }
    return __ldg(reinterpret_cast<const float4*>(reinterpret_cast<const float*>(p) + idx));
}

TESSERA_FN void mk_st_e(u8* p, u64 idx, float v, bool bf16) {
    if (bf16) reinterpret_cast<u16*>(p)[idx] = mma::f32_to_bf16(v);
    else reinterpret_cast<float*>(p)[idx] = v;
}

TESSERA_FN void mk_st_e2(u8* p, u64 idx, float v0, float v1, bool bf16) {
    if (bf16) {
        *reinterpret_cast<u32*>(reinterpret_cast<u16*>(p) + idx) = mma::f32x2_to_bf16x2(v0, v1);
    } else {
        *reinterpret_cast<float2*>(reinterpret_cast<float*>(p) + idx) = make_float2(v0, v1);
    }
}

TESSERA_FN uint2 mk_ld_u8x8(const u8* q, bool safe_word) {
    if (safe_word) {
        u64 a = reinterpret_cast<u64>(q);
        u32 sh = static_cast<u32>(a & 3ull) << 3u;
        const u32* ap = reinterpret_cast<const u32*>(a & ~3ull);
        u32 w0 = __ldg(ap);
        u32 w1 = __ldg(ap + 1u);
        u32 w2 = __ldg(ap + 2u);
        return make_uint2(__funnelshift_r(w0, w1, sh), __funnelshift_r(w1, w2, sh));
    }
    u32 q0 = u32(__ldg(q)) | (u32(__ldg(q + 1u)) << 8u) |
             (u32(__ldg(q + 2u)) << 16u) | (u32(__ldg(q + 3u)) << 24u);
    u32 q1 = u32(__ldg(q + 4u)) | (u32(__ldg(q + 5u)) << 8u) |
             (u32(__ldg(q + 6u)) << 16u) | (u32(__ldg(q + 7u)) << 24u);
    return make_uint2(q0, q1);
}

TESSERA_FN uint4 mk_ld_u8x16(const u8* q, bool safe_word) {
    if (safe_word) {
        u64 a = reinterpret_cast<u64>(q);
        u32 sh = static_cast<u32>(a & 3ull) << 3u;
        const u32* ap = reinterpret_cast<const u32*>(a & ~3ull);
        u32 w0 = __ldg(ap);
        u32 w1 = __ldg(ap + 1u);
        u32 w2 = __ldg(ap + 2u);
        u32 w3 = __ldg(ap + 3u);
        u32 w4 = __ldg(ap + 4u);
        return make_uint4(__funnelshift_r(w0, w1, sh), __funnelshift_r(w1, w2, sh),
                          __funnelshift_r(w2, w3, sh), __funnelshift_r(w3, w4, sh));
    }
    uint2 lo = mk_ld_u8x8(q, false);
    uint2 hi = mk_ld_u8x8(q + 8u, false);
    return make_uint4(lo.x, lo.y, hi.x, hi.y);
}

TESSERA_FN float mk_fma8(float acc, float4 w0, float4 w1, float4 x0, float4 x1) {
    acc = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w0.z, x0.z, fmaf(w0.w, x0.w, acc))));
    return fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, fmaf(w1.z, x1.z, fmaf(w1.w, x1.w, acc))));
}

TESSERA_FN float mk_warp_sum(float v) {
#pragma unroll
    for (u32 d = 16u; d > 0u; d >>= 1u) {
        v += __shfl_xor_sync(0xffffffffu, v, static_cast<int>(d));
    }
    return v;
}

TESSERA_FN float mk_mix_val(float dot, float hv, u32 flags) {
    if ((flags & MK_R_MM) != 0u) dot = mk_r_bf16(dot);
    float sig = 1.0f / (1.0f + expf(-dot));
    if ((flags & MK_R_SIG) != 0u) sig = mk_r_bf16(sig);
    float prod = sig * hv;
    if ((flags & MK_R_MUL) != 0u) prod = mk_r_bf16(prod);
    return prod;
}

// Warp-streaming GEMV: 2 lanes per 32-elem block (16 blocks/step).
template <bool HC_MIX, u32 RM>
TESSERA_FN void mk_stream(
    const u8* __restrict__ x,
    const u8* __restrict__ w,
    const u8* __restrict__ hn,
    u8* __restrict__ out,
    u32 m,
    u32 out_cols,
    u32 k,
    u32 hc,
    u32 flags) {
    u32 col = blockIdx.x * MK_STR_WARPS + (threadIdx.x >> 5u);
    u32 m0 = blockIdx.y * RM;
    if (col >= out_cols || m0 >= m) return;
    u32 lane = threadIdx.x & 31u;
    u32 active_m = (RM == 1u) ? 1u : min(RM, m - m0);
    u32 nblk = k >> 5u;
    u64 row_bytes = u64(nblk) * 33ull;
    u32 grp0 = lane >> 1u;
    u32 half = lane & 1u;
    u32 streams = HC_MIX ? hc : 1u;
    u32 total_w_rows = streams * out_cols;
    bool x_bf16 = (flags & MK_X_BF16) != 0u;
    bool hn_bf16 = (flags & MK_HN_BF16) != 0u;
    bool y_bf16 = (flags & MK_Y_BF16) != 0u;

    // Cache x in registers across streams for RM=1, K<=512.
    bool reg_x = (HC_MIX && RM == 1u) && (nblk <= 16u);
    float4 rx0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 rx1 = rx0;
    float4 rx2 = rx0;
    float4 rx3 = rx0;
    if constexpr (HC_MIX && RM == 1u) {
        if (reg_x && grp0 < nblk) {
            u64 base = u64(m0) * u64(k) + u64((grp0 << 5u) + (half << 4u));
            rx0 = mk_ld_e4(x, base, x_bf16);
            rx1 = mk_ld_e4(x, base + 4ull, x_bf16);
            rx2 = mk_ld_e4(x, base + 8ull, x_bf16);
            rx3 = mk_ld_e4(x, base + 12ull, x_bf16);
        }
    }

    float sum[RM];
    if constexpr (HC_MIX) {
#pragma unroll
        for (u32 r = 0u; r < RM; r++) sum[r] = 0.0f;
    }

    for (u32 s = 0u; s < streams; s++) {
        u32 w_row = s * out_cols + col;
        bool not_last_row = (w_row + 1u) < total_w_rows;
        const u8* rp = w + u64(w_row) * row_bytes;
        float acc[RM];
#pragma unroll
        for (u32 r = 0u; r < RM; r++) acc[r] = 0.0f;

        if (reg_x) {
            if (grp0 < nblk) {
                const u8* gp = rp + u64(grp0) * 33ull;
                bool safe_word = not_last_row || (grp0 + 1u < nblk) || (half == 0u);
                float sc = mk_e8m0(__ldg(gp));
                uint4 q = mk_ld_u8x16(gp + 1u + (half << 4u), safe_word);
                float dot = mk_fma8(0.0f, prim::from_e4m3x4(q.x), prim::from_e4m3x4(q.y), rx0, rx1);
                dot = mk_fma8(dot, prim::from_e4m3x4(q.z), prim::from_e4m3x4(q.w), rx2, rx3);
                acc[0] = fmaf(sc, dot, acc[0]);
            }
        } else {
            for (u32 g_base = 0u; g_base < nblk; g_base += 16u) {
                u32 g = g_base + grp0;
                if (g < nblk) {
                    const u8* gp = rp + u64(g) * 33ull;
                    bool safe_word = not_last_row || (g + 1u < nblk) || (half == 0u);
                    float sc = mk_e8m0(__ldg(gp));
                    uint4 q = mk_ld_u8x16(gp + 1u + (half << 4u), safe_word);
                    float4 w0 = prim::from_e4m3x4(q.x);
                    float4 w1 = prim::from_e4m3x4(q.y);
                    float4 w2 = prim::from_e4m3x4(q.z);
                    float4 w3 = prim::from_e4m3x4(q.w);
                    u32 x_off = (g << 5u) + (half << 4u);
#pragma unroll
                    for (u32 r = 0u; r < RM; r++) {
                        if (r < active_m) {
                            u64 base = u64(m0 + r) * u64(k) + u64(x_off);
                            float dot = mk_fma8(0.0f, w0, w1, mk_ld_e4(x, base, x_bf16),
                                                mk_ld_e4(x, base + 4ull, x_bf16));
                            dot = mk_fma8(dot, w2, w3, mk_ld_e4(x, base + 8ull, x_bf16),
                                          mk_ld_e4(x, base + 12ull, x_bf16));
                            acc[r] = fmaf(sc, dot, acc[r]);
                        }
                    }
                }
            }
        }

#pragma unroll
        for (u32 r = 0u; r < RM; r++) {
            if (r < active_m) acc[r] = mk_warp_sum(acc[r]);
        }

        if (lane == 0u) {
#pragma unroll
            for (u32 r = 0u; r < RM; r++) {
                if (r < active_m) {
                    if constexpr (HC_MIX) {
                        u64 h_idx = u64(m0 + r) * u64(total_w_rows) + u64(w_row);
                        sum[r] += mk_mix_val(acc[r], mk_ld_e(hn, h_idx, hn_bf16), flags);
                    } else {
                        u64 o_idx = u64(m0 + r) * u64(out_cols) + u64(col);
                        mk_st_e(out, o_idx, acc[r], y_bf16);
                    }
                }
            }
        }
    }

    if constexpr (HC_MIX) {
        if (lane == 0u) {
            float inv_hc = 1.0f / float(streams);
#pragma unroll
            for (u32 r = 0u; r < RM; r++) {
                if (r < active_m) {
                    u64 o_idx = u64(m0 + r) * u64(out_cols) + u64(col);
                    mk_st_e(out, o_idx, sum[r] * inv_hc, y_bf16);
                }
            }
        }
    }
}

template <u32 BN, u32 SW_W, u32 THREADS, u32 MAX_NB>
TESSERA_FN void mk_stage_w(
    u32 (&sw)[BN][SW_W],
    u8 (&w_ph)[BN],
    const u8* w,
    u32 w_row0,
    u32 row_limit,
    u64 row_bytes,
    u64 w_total,
    u32 b0,
    u32 nb,
    u32 tid) {
    constexpr u32 MAX_VECS = (MAX_NB * 33u + 30u) >> 4u;
    constexpr u32 V_TOT = BN * MAX_VECS;
    u32 active_vecs = (nb * 33u + 30u) >> 4u;
    u64 b_off = u64(b0) * 33ull;
    for (u32 idx = tid; idx < V_TOT; idx += THREADS) {
        u32 r = idx / MAX_VECS;
        u32 c = idx - r * MAX_VECS;
        if (c >= active_vecs) continue;
        u32 gr = w_row0 + r;
        bool ok = gr < row_limit;
        u64 base = u64(gr) * row_bytes + b_off;
        u64 aligned = base & ~15ull;
        u64 p = aligned + (u64(c) << 4u);
        if (ok && p + 16ull <= w_total) {
            matmul::cp16(&sw[r][c << 2u], w + p, true);
        } else if (ok && p < w_total) {
            u8* dst = reinterpret_cast<u8*>(&sw[r][c << 2u]);
            u32 rem = u32(w_total - p);
#pragma unroll
            for (u32 j = 0u; j < 16u; j++) dst[j] = (j < rem) ? w[p + j] : 0u;
        } else {
            *reinterpret_cast<uint4*>(&sw[r][c << 2u]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    if (tid < BN) {
        u32 gr = w_row0 + tid;
        u64 base = u64(gr) * row_bytes + b_off;
        w_ph[tid] = (gr < row_limit) ? u8(base & 15u) : 0u;
    }
    matmul::cp_commit();
}

#if MK_BLACKWELL

template <u32 BM, u32 BN, u32 SX_W, u32 SXS_W>
struct alignas(16) MkMx8Smem {
    u32 sx[BM][SX_W];
    u8 sxs[BM][SXS_W];
    u32 sw[2][BN][44];
    u8 w_ph[2][BN];
};

template <u32 BM, u32 BN, u32 SX_W, u32 SXS_W, u32 SW_W, u32 MAX_BK, u32 WM, u32 WN>
TESSERA_FN void mk_mma_mx8(
    const u32 (&sx)[BM][SX_W],
    const u8 (&sxs)[BM][SXS_W],
    const u32 (&sw)[BN][SW_W],
    const u8 (&w_ph)[BN],
    u32 x_b0,
    u32 nb,
    u32 m_base,
    u32 n_base,
    u32 g,
    u32 t,
    float (&acc)[WM][WN][4]) {
#pragma unroll
    for (u32 bk = 0u; bk < MAX_BK; bk++) {
        if (bk >= nb) break;
        u32 xk = (x_b0 + bk) << 3u;
        u32 a[WM][4];
        u32 sa[WM];
#pragma unroll
        for (u32 mi = 0u; mi < WM; mi++) {
            u32 rm0 = m_base + (mi << 4u) + g;
            u32 rm1 = rm0 + 8u;
            a[mi][0] = sx[rm0][xk + t];
            a[mi][1] = sx[rm1][xk + t];
            a[mi][2] = sx[rm0][xk + t + 4u];
            a[mi][3] = sx[rm1][xk + t + 4u];
            sa[mi] = u32(sxs[(t & 1u) ? rm1 : rm0][x_b0 + bk]);
        }
#pragma unroll
        for (u32 ni = 0u; ni < WN; ni++) {
            u32 rn = n_base + (ni << 3u) + g;
            u32 byte_off = u32(w_ph[rn]) + bk * 33u;
            u32 sb = u32(reinterpret_cast<const u8*>(sw[rn])[byte_off]);
            u32 q_off = byte_off + 1u;
            u32 w0 = (q_off >> 2u) + t;
            u32 sh = (q_off & 3u) << 3u;
            u32 b[2];
            b[0] = __funnelshift_r(sw[rn][w0], sw[rn][w0 + 1u], sh);
            b[1] = __funnelshift_r(sw[rn][w0 + 4u], sw[rn][w0 + 5u], sh);
#pragma unroll
            for (u32 mi = 0u; mi < WM; mi++) {
                mma::mma_mx8(acc[mi][ni], a[mi], b, sa[mi], sb);
            }
        }
    }
}

#else

template <u32 BM, u32 BN>
struct alignas(16) MkF16Smem {
    u32 sx[BM][36];
    float sxs[BM][2];
    u32 sw[2][BN][28];
    u8 w_ph[2][BN];
};

template <u32 BM, u32 BN, u32 WM, u32 WN>
TESSERA_FN void mk_mma_f16(
    const u32 (&sx)[BM][36],
    const float (&sxs)[BM][2],
    const u32 (&sw)[BN][28],
    const u8 (&w_ph)[BN],
    u32 nb,
    u32 m_base,
    u32 n_base,
    u32 g,
    u32 t,
    float (&acc)[WM][WN][4]) {
    for (u32 bk = 0u; bk < nb; bk++) {
        u32 xk = bk << 4u;
        u32 a0[WM][4];
        u32 a1[WM][4];
        float sa0[WM];
        float sa1[WM];
#pragma unroll
        for (u32 mi = 0u; mi < WM; mi++) {
            u32 rm0 = m_base + (mi << 4u) + g;
            u32 rm1 = rm0 + 8u;
            a0[mi][0] = sx[rm0][xk + t];
            a0[mi][1] = sx[rm1][xk + t];
            a0[mi][2] = sx[rm0][xk + t + 4u];
            a0[mi][3] = sx[rm1][xk + t + 4u];
            a1[mi][0] = sx[rm0][xk + 8u + t];
            a1[mi][1] = sx[rm1][xk + 8u + t];
            a1[mi][2] = sx[rm0][xk + 12u + t];
            a1[mi][3] = sx[rm1][xk + 12u + t];
            sa0[mi] = sxs[rm0][bk];
            sa1[mi] = sxs[rm1][bk];
        }
#pragma unroll
        for (u32 ni = 0u; ni < WN; ni++) {
            u32 rn = n_base + (ni << 3u) + g;
            const u8* swb = reinterpret_cast<const u8*>(sw[rn]);
            u32 qb = u32(w_ph[rn]) + bk * 33u + 1u + (t << 1u);
            u32 b0[2] = {
                mma::e4m3x2_to_f16x2(mk_smem_u16(swb, qb)),
                mma::e4m3x2_to_f16x2(mk_smem_u16(swb, qb + 8u)),
            };
            u32 b1[2] = {
                mma::e4m3x2_to_f16x2(mk_smem_u16(swb, qb + 16u)),
                mma::e4m3x2_to_f16x2(mk_smem_u16(swb, qb + 24u)),
            };
            u32 rn0 = n_base + (ni << 3u) + (t << 1u);
            u32 rn1 = rn0 + 1u;
            float sb0 = mk_e8m0(reinterpret_cast<const u8*>(sw[rn0])[u32(w_ph[rn0]) + bk * 33u]);
            float sb1 = mk_e8m0(reinterpret_cast<const u8*>(sw[rn1])[u32(w_ph[rn1]) + bk * 33u]);
#pragma unroll
            for (u32 mi = 0u; mi < WM; mi++) {
                float p[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                mma::mma_m16n8k16(p, a0[mi], b0);
                mma::mma_m16n8k16(p, a1[mi], b1);
                acc[mi][ni][0] += (p[0] * sa0[mi]) * sb0;
                acc[mi][ni][1] += (p[1] * sa0[mi]) * sb1;
                acc[mi][ni][2] += (p[2] * sa1[mi]) * sb0;
                acc[mi][ni][3] += (p[3] * sa1[mi]) * sb1;
            }
        }
    }
}

#endif

template <u32 WM, u32 WN>
TESSERA_FN void mk_tc_mix(
    float (&mix)[WM][WN][4],
    const float (&acc)[WM][WN][4],
    const u8* hn,
    u32 m,
    u32 out_cols,
    u32 total_w_rows,
    u32 r0,
    u32 n0,
    u32 s_off,
    u32 m_base,
    u32 n_base,
    u32 g,
    u32 t,
    u32 flags) {
    bool hn_bf16 = (flags & MK_HN_BF16) != 0u;
#pragma unroll
    for (u32 mi = 0u; mi < WM; mi++) {
        u32 row0 = r0 + m_base + (mi << 4u) + g;
        u32 row1 = row0 + 8u;
#pragma unroll
        for (u32 ni = 0u; ni < WN; ni++) {
            u32 lcol = n0 + n_base + (ni << 3u) + (t << 1u);
            if (lcol + 1u < out_cols) {
                u32 col = s_off + lcol;
                if (row0 < m) {
                    float2 h = mk_ld_e2(hn, u64(row0) * u64(total_w_rows) + u64(col), hn_bf16);
                    mix[mi][ni][0] += mk_mix_val(acc[mi][ni][0], h.x, flags);
                    mix[mi][ni][1] += mk_mix_val(acc[mi][ni][1], h.y, flags);
                }
                if (row1 < m) {
                    float2 h = mk_ld_e2(hn, u64(row1) * u64(total_w_rows) + u64(col), hn_bf16);
                    mix[mi][ni][2] += mk_mix_val(acc[mi][ni][2], h.x, flags);
                    mix[mi][ni][3] += mk_mix_val(acc[mi][ni][3], h.y, flags);
                }
            }
        }
    }
}

template <u32 WM, u32 WN>
TESSERA_FN void mk_tc_store(
    const float (&vals)[WM][WN][4],
    u8* out,
    u32 m,
    u32 out_cols,
    u32 r0,
    u32 n0,
    u32 m_base,
    u32 n_base,
    u32 g,
    u32 t,
    float scale,
    bool y_bf16) {
#pragma unroll
    for (u32 mi = 0u; mi < WM; mi++) {
        u32 row0 = r0 + m_base + (mi << 4u) + g;
        u32 row1 = row0 + 8u;
#pragma unroll
        for (u32 ni = 0u; ni < WN; ni++) {
            u32 col = n0 + n_base + (ni << 3u) + (t << 1u);
            if (col + 1u < out_cols) {
                if (row0 < m) {
                    mk_st_e2(out, u64(row0) * u64(out_cols) + u64(col),
                             vals[mi][ni][0] * scale, vals[mi][ni][1] * scale, y_bf16);
                }
                if (row1 < m) {
                    mk_st_e2(out, u64(row1) * u64(out_cols) + u64(col),
                             vals[mi][ni][2] * scale, vals[mi][ni][3] * scale, y_bf16);
                }
            }
        }
    }
}

template <bool HC_MIX, u32 BM, u32 BN, u32 WM, u32 WN, u32 WN_WARPS, u32 THREADS, bool CACHE_X>
TESSERA_FN void mk_tc(
    const u8* __restrict__ x,
    const u8* __restrict__ w,
    const u8* __restrict__ hn,
    u8* __restrict__ out,
    u32 m,
    u32 out_cols,
    u32 k,
    u32 hc,
    u32 flags) {
    u32 nb_tiles = (out_cols + BN - 1u) / BN;
    u32 mb_tiles = (m + BM - 1u) / BM;
    u32 bx;
    u32 by;
    matmul::swizzle(nb_tiles, mb_tiles, blockIdx.x, blockIdx.y, bx, by);
    u32 n0 = bx * BN;
    u32 r0 = by * BM;
    if (n0 >= out_cols || r0 >= m) return;

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 g = lane >> 2u;
    u32 t = lane & 3u;
    u32 m_base = (warp / WN_WARPS) * (WM * 16u);
    u32 n_base = (warp % WN_WARPS) * (WN * 8u);

    u32 nblk = k >> 5u;
    u64 row_bytes = u64(nblk) * 33ull;
    u32 streams = HC_MIX ? hc : 1u;
    u32 total_w_rows = streams * out_cols;
    u64 w_total = u64(total_w_rows) * row_bytes;
    bool x_bf16 = (flags & MK_X_BF16) != 0u;
    bool y_bf16 = (flags & MK_Y_BF16) != 0u;

    float mix[WM][WN][4];
    if constexpr (HC_MIX) {
#pragma unroll
        for (u32 mi = 0u; mi < WM; mi++)
#pragma unroll
            for (u32 ni = 0u; ni < WN; ni++)
                mix[mi][ni][0] = mix[mi][ni][1] = mix[mi][ni][2] = mix[mi][ni][3] = 0.0f;
    }

#if MK_BLACKWELL
    constexpr u32 CH_SH = 2u;
    constexpr u32 CH_NB = 4u;
    constexpr u32 SW_W = 44u;
    constexpr u32 SX_W = CACHE_X ? 84u : 36u;
    constexpr u32 SXS_W = CACHE_X ? 12u : 4u;
    __shared__ MkMx8Smem<BM, BN, SX_W, SXS_W> sm;
    bool cached_x = CACHE_X && (nblk <= 10u);
    if (cached_x) {
        mk_quant_tile<BM, SX_W, SXS_W, THREADS>(sm.sx, sm.sxs, x, m, r0, k, 0u, 0u, nblk, x_bf16,
                                                tid);
    }
#else
    constexpr u32 CH_SH = 1u;
    constexpr u32 CH_NB = 2u;
    constexpr u32 SW_W = 28u;
    __shared__ MkF16Smem<BM, BN> sm;
#endif

    u32 nchunks = (nblk + CH_NB - 1u) >> CH_SH;
    u32 st = 0u;
    mk_stage_w<BN, SW_W, THREADS, CH_NB>(sm.sw[0], sm.w_ph[0], w, n0, out_cols, row_bytes, w_total,
                                         0u, min(CH_NB, nblk), tid);

    for (u32 s = 0u; s < streams; s++) {
        float acc[WM][WN][4];
#pragma unroll
        for (u32 mi = 0u; mi < WM; mi++)
#pragma unroll
            for (u32 ni = 0u; ni < WN; ni++)
                acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

        for (u32 ch = 0u; ch < nchunks; ch++) {
            u32 b0 = ch << CH_SH;
            u32 nb = min(CH_NB, nblk - b0);
            bool has_next = (ch + 1u < nchunks) || (s + 1u < streams);
            if (has_next) {
                u32 ns = (ch + 1u < nchunks) ? s : (s + 1u);
                u32 nch = (ch + 1u < nchunks) ? (ch + 1u) : 0u;
                u32 nb0 = nch << CH_SH;
                mk_stage_w<BN, SW_W, THREADS, CH_NB>(sm.sw[st ^ 1u], sm.w_ph[st ^ 1u], w,
                                                     ns * out_cols + n0, (ns + 1u) * out_cols,
                                                     row_bytes, w_total, nb0,
                                                     min(CH_NB, nblk - nb0), tid);
            }
#if MK_BLACKWELL
            if (!cached_x) {
                mk_quant_tile<BM, SX_W, SXS_W, THREADS>(sm.sx, sm.sxs, x, m, r0, k, b0, 0u, nb,
                                                        x_bf16, tid);
            }
#else
            mk_quant_tile<BM, 36u, 2u, THREADS>(sm.sx, sm.sxs, x, m, r0, k, b0, 0u, nb, x_bf16,
                                                tid);
#endif
            if (has_next) matmul::cp_wait1();
            else matmul::cp_wait0();
            prim::block_sync();
#if MK_BLACKWELL
            mk_mma_mx8<BM, BN, SX_W, SXS_W, SW_W, CH_NB, WM, WN>(sm.sx, sm.sxs, sm.sw[st],
                                                                 sm.w_ph[st], cached_x ? b0 : 0u,
                                                                 nb, m_base, n_base, g, t, acc);
#else
            mk_mma_f16<BM, BN, WM, WN>(sm.sx, sm.sxs, sm.sw[st], sm.w_ph[st], nb, m_base, n_base,
                                       g, t, acc);
#endif
            st ^= 1u;
            if (has_next) prim::block_sync();
        }
        if constexpr (HC_MIX) {
            mk_tc_mix<WM, WN>(mix, acc, hn, m, out_cols, total_w_rows, r0, n0, s * out_cols,
                              m_base, n_base, g, t, flags);
        } else {
            mk_tc_store<WM, WN>(acc, out, m, out_cols, r0, n0, m_base, n_base, g, t, 1.0f, y_bf16);
        }
    }

    if constexpr (HC_MIX) {
        mk_tc_store<WM, WN>(mix, out, m, out_cols, r0, n0, m_base, n_base, g, t,
                            1.0f / float(streams), y_bf16);
    }
}

}  // namespace

#define MK_STR_PAIR(TAG, BM, MINB)                                                                \
    extern "C" __global__ __launch_bounds__(MK_STR_THREADS, MINB) void mk_hc_##TAG(               \
        const u8* x, const u8* w, const u8* hn, u8* out, u32 m, u32 h, u32 k, u32 hc, u32 flags) { \
        mk_stream<true, BM>(x, w, hn, out, m, h, k, hc, flags);                                   \
    }                                                                                             \
    extern "C" __global__ __launch_bounds__(MK_STR_THREADS, MINB) void mk_mm_##TAG(               \
        const u8* x, const u8* w, u8* out, u32 m, u32 n, u32 k, u32 flags) {                      \
        mk_stream<false, BM>(x, w, nullptr, out, m, n, k, 1u, flags);                             \
    }

MK_STR_PAIR(m1, 1u, MK_STR_MIN)
MK_STR_PAIR(m4, 4u, MK_M4_MIN)
MK_STR_PAIR(m8, 8u, MK_M8_MIN)
#undef MK_STR_PAIR

extern "C" __global__ __launch_bounds__(MK_M16_THREADS, MK_M16_MIN) void mk_hc_m16(
    const u8* x, const u8* w, const u8* hn, u8* out, u32 m, u32 h, u32 k, u32 hc, u32 flags) {
    mk_tc<true, 16u, 16u, 1u, 1u, 2u, MK_M16_THREADS, true>(x, w, hn, out, m, h, k, hc, flags);
}

extern "C" __global__ __launch_bounds__(MK_M16_THREADS, MK_M16_MIN) void mk_mm_m16(
    const u8* x, const u8* w, u8* out, u32 m, u32 n, u32 k, u32 flags) {
    mk_tc<false, 16u, 16u, 1u, 1u, 2u, MK_M16_THREADS, false>(x, w, nullptr, out, m, n, k, 1u, flags);
}

extern "C" __global__ __launch_bounds__(MK_TC_THREADS, MK_TC_MIN) void mk_hc_tc(
    const u8* x, const u8* w, const u8* hn, u8* out, u32 m, u32 h, u32 k, u32 hc, u32 flags) {
    mk_tc<true, 64u, 64u, 2u, 4u, 2u, MK_TC_THREADS, true>(x, w, hn, out, m, h, k, hc, flags);
}

extern "C" __global__ __launch_bounds__(MK_MM_THREADS, MK_TC_MIN) void mk_hc4_tc(
    const u8* x, const u8* w, const u8* hn, u8* out, u32 m, u32 h, u32 k, u32 hc, u32 flags) {
    (void)hc;
    mk_tc_fast<true, 64u>(x, w, hn, out, m, h, k, flags);
}

extern "C" __global__ __launch_bounds__(MK_MM_THREADS, MK_128_MIN) void mk_hc4_128_tc(
    const u8* x, const u8* w, const u8* hn, u8* out, u32 m, u32 h, u32 k, u32 hc, u32 flags) {
    (void)hc;
    mk_tc_fast<true, 128u>(x, w, hn, out, m, h, k, flags);
}

extern "C" __global__ __launch_bounds__(MK_MM_THREADS, MK_TC_MIN) void mk_mm_tc(
    const u8* x, const u8* w, u8* out, u32 m, u32 n, u32 k, u32 flags) {
    mk_tc_fast<false, 64u>(x, w, nullptr, out, m, n, k, flags);
}

extern "C" __global__ __launch_bounds__(MK_MM_THREADS, MK_128_MIN) void mk_mm128_tc(
    const u8* x, const u8* w, u8* out, u32 m, u32 n, u32 k, u32 flags) {
    mk_tc_fast<false, 128u>(x, w, nullptr, out, m, n, k, flags);
}

#endif
