#include <tessera/1/core>
#include <tessera/1/epilogue>
#include <tessera/1/mma>
#include <tessera/1/matmul>
#include "prefill_util.cuh"

#if defined(TESSERA_CUDA)

using namespace tessera;

#define CMX_PREP_THREADS 256
#define CMX_PREP_MIN_BLK 4
#define CMX_256_THREADS 512
#define CMX_256_MIN_BLK 1
#define CMX_128_THREADS 256
#define CMX_128_MIN_BLK 2
#define CMX_RED_THREADS 256
#define CMX_RED_MIN_BLK 4

namespace {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define CMX_BLACKWELL 1
#else
#define CMX_BLACKWELL 0
#endif

#if CMX_BLACKWELL

#if !defined(X_BF16)
TESSERA_FN u32 cmx_f4_umax(float4 v) {
    u32 a = __float_as_uint(v.x) & 0x7FFFFFFFu;
    u32 b = __float_as_uint(v.y) & 0x7FFFFFFFu;
    u32 c = __float_as_uint(v.z) & 0x7FFFFFFFu;
    u32 d = __float_as_uint(v.w) & 0x7FFFFFFFu;
    return max(max(a, b), max(c, d));
}

TESSERA_FN u32 cmx_f4_e4m3(float4 v, float inv) {
    u16 q0 = mma::f2_e4m3x2(v.x * inv, v.y * inv);
    u16 q1 = mma::f2_e4m3x2(v.z * inv, v.w * inv);
    return u32(q0) | (u32(q1) << 16u);
}
#else
TESSERA_FN u32 cmx_bf4_e4m3(u32 a, u32 b, float inv) {
    u16 q0 = mma::f2_e4m3x2(__uint_as_float(a << 16u) * inv,
                            __uint_as_float(a & 0xFFFF0000u) * inv);
    u16 q1 = mma::f2_e4m3x2(__uint_as_float(b << 16u) * inv,
                            __uint_as_float(b & 0xFFFF0000u) * inv);
    return u32(q0) | (u32(q1) << 16u);
}

TESSERA_FN u32 cmx_bmax_nan(u32 a, u32 b) {
    u32 r;
    asm("max.NaN.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}
#endif

TESSERA_FN u32 cmx_pack_sc4(u32 e) {
    return (e & 0xFFu)
         | ((__shfl_down_sync(0xFFFFFFFFu, e, 2u) & 0xFFu) << 8u)
         | ((__shfl_down_sync(0xFFFFFFFFu, e, 4u) & 0xFFu) << 16u)
         | ((__shfl_down_sync(0xFFFFFFFFu, e, 6u) & 0xFFu) << 24u);
}

template <bool FULL>
TESSERA_FN void cmx_prep_warp(
    const mma::x_t* __restrict__ x,
    u8* __restrict__ xq,
    u8* __restrict__ xs,
    u64 total,
    u64 g0,
    u32 lane) {
    u32 sub = lane & 1u;
    u64 g = g0 + (lane >> 1u);
    u64 idx = (g << 5u) + (sub << 4u);
    bool ok = FULL || (g < total);
    u32 e = 127u;
    uint4 q = make_uint4(0u, 0u, 0u, 0u);
#if defined(X_BF16)
    uint4 h0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 h1 = h0;
    if (ok) {
        const u16* bp = x + idx;
        h0 = __ldcs(reinterpret_cast<const uint4*>(bp));
        h1 = __ldcs(reinterpret_cast<const uint4*>(bp + 8u));
    }
    u32 m0 = cmx_bmax_nan(cmx_bmax_nan(h0.x & 0x7FFF7FFFu, h0.y & 0x7FFF7FFFu),
                          cmx_bmax_nan(h0.z & 0x7FFF7FFFu, h0.w & 0x7FFF7FFFu));
    u32 m1 = cmx_bmax_nan(cmx_bmax_nan(h1.x & 0x7FFF7FFFu, h1.y & 0x7FFF7FFFu),
                          cmx_bmax_nan(h1.z & 0x7FFF7FFFu, h1.w & 0x7FFF7FFFu));
    u32 m2 = cmx_bmax_nan(m0, m1);
    u32 uam = max(m2 & 0xFFFFu, m2 >> 16u);
    uam = max(uam, __shfl_xor_sync(0xFFFFFFFFu, uam, 1u));
    if (ok) {
        float inv = 1.0f;
        e = (uam > 0x7F80u) ? 0xFFu : mma::mx_scale(__uint_as_float(uam << 16u), inv);
        q = make_uint4(cmx_bf4_e4m3(h0.x, h0.y, inv), cmx_bf4_e4m3(h0.z, h0.w, inv),
                       cmx_bf4_e4m3(h1.x, h1.y, inv), cmx_bf4_e4m3(h1.z, h1.w, inv));
    }
#else
    float4 v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 v1 = v0, v2 = v0, v3 = v0;
    if (ok) {
        const float* fp = x + idx;
        v0 = __ldcs(reinterpret_cast<const float4*>(fp));
        v1 = __ldcs(reinterpret_cast<const float4*>(fp + 4u));
        v2 = __ldcs(reinterpret_cast<const float4*>(fp + 8u));
        v3 = __ldcs(reinterpret_cast<const float4*>(fp + 12u));
    }
    u32 uam = max(max(cmx_f4_umax(v0), cmx_f4_umax(v1)),
                  max(cmx_f4_umax(v2), cmx_f4_umax(v3)));
    uam = max(uam, __shfl_xor_sync(0xFFFFFFFFu, uam, 1u));
    if (ok) {
        float inv = 1.0f;
        e = (uam > 0x7F800000u) ? 0xFFu : mma::mx_scale(__uint_as_float(uam), inv);
        q = make_uint4(cmx_f4_e4m3(v0, inv), cmx_f4_e4m3(v1, inv),
                       cmx_f4_e4m3(v2, inv), cmx_f4_e4m3(v3, inv));
    }
#endif
    if (ok) *reinterpret_cast<uint4*>(xq + idx) = q;
    if constexpr (FULL) {
        u32 p0 = cmx_pack_sc4(e);
        u32 p1 = __shfl_down_sync(0xFFFFFFFFu, p0, 8u);
        u32 p2 = __shfl_down_sync(0xFFFFFFFFu, p0, 16u);
        u32 p3 = __shfl_down_sync(0xFFFFFFFFu, p0, 24u);
        if (lane == 0u) *reinterpret_cast<uint4*>(xs + g0) = make_uint4(p0, p1, p2, p3);
    } else if (ok && sub == 0u) {
        xs[g] = u8(e);
    }
}

TESSERA_FN void cmx_prep_warp2_full(
    const mma::x_t* __restrict__ x,
    u8* __restrict__ xq,
    u8* __restrict__ xs,
    u64 g0a,
    u64 g0b,
    u32 lane) {
    u32 sub = lane & 1u;
    u64 ga = g0a + (lane >> 1u), gb = g0b + (lane >> 1u);
    u64 idxa = (ga << 5u) + (sub << 4u), idxb = (gb << 5u) + (sub << 4u);
#if defined(X_BF16)
    const u16 *bpa = x + idxa, *bpb = x + idxb;
    uint4 ha0 = __ldcs(reinterpret_cast<const uint4*>(bpa));
    uint4 ha1 = __ldcs(reinterpret_cast<const uint4*>(bpa + 8u));
    uint4 hb0 = __ldcs(reinterpret_cast<const uint4*>(bpb));
    uint4 hb1 = __ldcs(reinterpret_cast<const uint4*>(bpb + 8u));

    u32 ma0 = cmx_bmax_nan(cmx_bmax_nan(ha0.x & 0x7FFF7FFFu, ha0.y & 0x7FFF7FFFu),
                           cmx_bmax_nan(ha0.z & 0x7FFF7FFFu, ha0.w & 0x7FFF7FFFu));
    u32 ma1 = cmx_bmax_nan(cmx_bmax_nan(ha1.x & 0x7FFF7FFFu, ha1.y & 0x7FFF7FFFu),
                           cmx_bmax_nan(ha1.z & 0x7FFF7FFFu, ha1.w & 0x7FFF7FFFu));
    u32 ma2 = cmx_bmax_nan(ma0, ma1);
    u32 uama = max(ma2 & 0xFFFFu, ma2 >> 16u);
    uama = max(uama, __shfl_xor_sync(0xFFFFFFFFu, uama, 1u));
    float inva = 1.0f;
    u32 ea = (uama > 0x7F80u) ? 0xFFu : mma::mx_scale(__uint_as_float(uama << 16u), inva);
    *reinterpret_cast<uint4*>(xq + idxa) = make_uint4(
        cmx_bf4_e4m3(ha0.x, ha0.y, inva), cmx_bf4_e4m3(ha0.z, ha0.w, inva),
        cmx_bf4_e4m3(ha1.x, ha1.y, inva), cmx_bf4_e4m3(ha1.z, ha1.w, inva));

    u32 mb0 = cmx_bmax_nan(cmx_bmax_nan(hb0.x & 0x7FFF7FFFu, hb0.y & 0x7FFF7FFFu),
                           cmx_bmax_nan(hb0.z & 0x7FFF7FFFu, hb0.w & 0x7FFF7FFFu));
    u32 mb1 = cmx_bmax_nan(cmx_bmax_nan(hb1.x & 0x7FFF7FFFu, hb1.y & 0x7FFF7FFFu),
                           cmx_bmax_nan(hb1.z & 0x7FFF7FFFu, hb1.w & 0x7FFF7FFFu));
    u32 mb2 = cmx_bmax_nan(mb0, mb1);
    u32 uamb = max(mb2 & 0xFFFFu, mb2 >> 16u);
    uamb = max(uamb, __shfl_xor_sync(0xFFFFFFFFu, uamb, 1u));
    float invb = 1.0f;
    u32 eb = (uamb > 0x7F80u) ? 0xFFu : mma::mx_scale(__uint_as_float(uamb << 16u), invb);
    *reinterpret_cast<uint4*>(xq + idxb) = make_uint4(
        cmx_bf4_e4m3(hb0.x, hb0.y, invb), cmx_bf4_e4m3(hb0.z, hb0.w, invb),
        cmx_bf4_e4m3(hb1.x, hb1.y, invb), cmx_bf4_e4m3(hb1.z, hb1.w, invb));

    u32 pa0 = cmx_pack_sc4(ea);
    u32 pa1 = __shfl_down_sync(0xFFFFFFFFu, pa0, 8u);
    u32 pa2 = __shfl_down_sync(0xFFFFFFFFu, pa0, 16u);
    u32 pa3 = __shfl_down_sync(0xFFFFFFFFu, pa0, 24u);
    if (lane == 0u) *reinterpret_cast<uint4*>(xs + g0a) = make_uint4(pa0, pa1, pa2, pa3);
    u32 pb0 = cmx_pack_sc4(eb);
    u32 pb1 = __shfl_down_sync(0xFFFFFFFFu, pb0, 8u);
    u32 pb2 = __shfl_down_sync(0xFFFFFFFFu, pb0, 16u);
    u32 pb3 = __shfl_down_sync(0xFFFFFFFFu, pb0, 24u);
    if (lane == 0u) *reinterpret_cast<uint4*>(xs + g0b) = make_uint4(pb0, pb1, pb2, pb3);
#else
    cmx_prep_warp<true>(x, xq, xs, g0b + 16ull, g0a, lane);
    cmx_prep_warp<true>(x, xq, xs, g0b + 16ull, g0b, lane);
#endif
}

template <u32 SH>
TESSERA_FN void cmx_load_fa(
    const u32* sw0, const u32* sw1, u32 w_base, u32 t, u32 (&fa)[4]) {
    u32 w0 = w_base + t;
    if constexpr (SH == 0u) {
        fa[0] = sw0[w0]; fa[1] = sw1[w0];
        fa[2] = sw0[w0 + 4u]; fa[3] = sw1[w0 + 4u];
    } else {
        asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(fa[0]) : "r"(sw0[w0]), "r"(sw0[w0 + 1u]), "n"(SH));
        asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(fa[1]) : "r"(sw1[w0]), "r"(sw1[w0 + 1u]), "n"(SH));
        asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(fa[2]) : "r"(sw0[w0 + 4u]), "r"(sw0[w0 + 5u]), "n"(SH));
        asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(fa[3]) : "r"(sw1[w0 + 4u]), "r"(sw1[w0 + 5u]), "n"(SH));
    }
}

TESSERA_FN u32 cmx_swizzle_width(u32 mb) {
    return (mb <= 1u) ? 8u : (mb <= 4u) ? 2u : 1u;
}

struct CmxIdx {
    u32 tid, wm, g, t, r4, c4, xsw, n_base, m_base, odd_g, lb_row, lb_half;
};

TESSERA_FN CmxIdx cmx_make_idx(u32 k) {
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 g = lane >> 2u, t = lane & 3u, wm = warp >> 2u, wn = warp & 3u;
    u32 r4 = tid >> 2u, c4 = tid & 3u;
    return {
        tid, wm, g, t, r4, c4, prefill_swiz16(r4, c4), wn << 5u, wm << 6u,
        (((k >> 8u) & 1u) & (g & 1u)) << 3u,
        ((lane >> 4u) << 3u) | (lane & 7u), (lane >> 3u) & 1u,
    };
}

TESSERA_FN void cmx_cp16_full(void* smem, const void* gmem) {
    u32 dst = static_cast<u32>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(gmem));
}

TESSERA_FN void cmx_cp4_full(void* smem, const void* gmem) {
    u32 dst = static_cast<u32>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(dst), "l"(gmem));
}

TESSERA_FN void cmx_ldm4_off(u32 (&r)[4], u32 smem_addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem_addr));
}

template <u32 SH, u32 C_BASE, u16 BB, bool PIPE_LDM>
TESSERA_FN void cmx_run_k32_n16(
    const u32 (*sw_st)[20],
    const u32 (*sx_st)[16],
    const u32 sb4[16],
    u32 w_base,
    u32 b_off,
    const CmxIdx& idx,
    float acc[1][16][4]) {
    u32 fa0[4], sa0;
    {
        u32 nr0 = idx.n_base + idx.g, nr1 = nr0 + 8u;
        const u32 *sw0 = sw_st[nr0], *sw1 = sw_st[nr1];
        sa0 = u32(reinterpret_cast<const u8*>((idx.t & 1u) ? sw1 : sw0)[b_off]);
        cmx_load_fa<SH>(sw0, sw1, w_base, idx.t, fa0);
    }
    u32 c16 = C_BASE | idx.lb_half;
    u32 mr0 = idx.m_base + idx.lb_row;
    u32 sx_base = static_cast<u32>(__cvta_generic_to_shared(&sx_st[mr0][prefill_swiz16(idx.lb_row, c16)]));
    if constexpr (PIPE_LDM) {
        u32 fb_cur[4];
        cmx_ldm4_off(fb_cur, sx_base);
#pragma unroll
        for (u32 q = 0u; q < 8u; q++) {
            u32 fb_nxt[4];
            if (q < 7u) {
                cmx_ldm4_off(fb_nxt, sx_base + ((q + 1u) << 10u));
            }
            u32 fb0[2] = {fb_cur[0], fb_cur[1]};
            u32 fb1[2] = {fb_cur[2], fb_cur[3]};
            prefill_mma_mx8<BB>(acc[0][q << 1u], fa0, fb0, sa0, sb4[q << 1u]);
            prefill_mma_mx8<BB>(acc[0][(q << 1u) + 1u], fa0, fb1, sa0, sb4[(q << 1u) + 1u]);
            if (q < 7u) {
                fb_cur[0] = fb_nxt[0]; fb_cur[1] = fb_nxt[1];
                fb_cur[2] = fb_nxt[2]; fb_cur[3] = fb_nxt[3];
            }
        }
    } else {
#pragma unroll
        for (u32 q = 0u; q < 8u; q++) {
            u32 fb[4];
            cmx_ldm4_off(fb, sx_base + (q << 10u));
            u32 fb0[2] = {fb[0], fb[1]};
            u32 fb1[2] = {fb[2], fb[3]};
            prefill_mma_mx8<BB>(acc[0][q << 1u], fa0, fb0, sa0, sb4[q << 1u]);
            prefill_mma_mx8<BB>(acc[0][(q << 1u) + 1u], fa0, fb1, sa0, sb4[(q << 1u) + 1u]);
        }
    }
}

template <u32 PAR, u16 BB0, u16 BB1, bool PIPE_LDM>
TESSERA_FN void cmx_compute_k64_n16(
    const u32 (*sw_st)[20],
    const u32 (*sx_st)[16],
    const u32 sb4[16],
    u32 s,
    const CmxIdx& idx,
    float acc[1][16][4]) {
    u32 rem = (((s & 7u) << 1u) + idx.odd_g) & 15u;
    u32 w0 = rem >> 2u;
    constexpr u32 SH0 = (PAR == 0u) ? 8u : 24u;
    constexpr u32 SH1 = (PAR == 0u) ? 16u : 0u;
    constexpr u32 W1_ADD = (PAR == 0u) ? 8u : 9u;
    cmx_run_k32_n16<SH0, 0u, BB0, PIPE_LDM>(sw_st, sx_st, sb4, w0, rem, idx, acc);
    cmx_run_k32_n16<SH1, 2u, BB1, PIPE_LDM>(sw_st, sx_st, sb4, w0 + W1_ADD, rem + 33u, idx, acc);
}

TESSERA_FN CmxIdx cmx_make_idx_n16(u32 k) {
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 g = lane >> 2u, t = lane & 3u, wm = warp >> 3u, wn = warp & 7u;
    u32 r4 = tid >> 2u, c4 = tid & 3u;
    return {
        tid, wm, g, t, r4, c4, prefill_swiz16(r4, c4), wn << 4u, wm << 7u,
        (((k >> 8u) & 1u) & (g & 1u)) << 3u,
        ((lane >> 4u) << 3u) | (lane & 7u), (lane >> 3u) & 1u,
    };
}

TESSERA_FN void cmx_load_sb4_16(u32 sb4[16], const u32* sxs, const CmxIdx& idx) {
#pragma unroll
    for (u32 mi = 0u; mi < 16u; mi++) sb4[mi] = sxs[idx.m_base + (mi << 3u) + idx.g];
}

template <u32 SH, u32 C_BASE, u16 BB, bool PIPE_LDM>
TESSERA_FN void cmx_run_k32(
    const u32 (*sw_st)[20],
    const u32 (*sx_st)[16],
    const u32 sb4[8],
    u32 w_base,
    u32 b_off,
    const CmxIdx& idx,
    float acc[2][8][4]) {
    u32 fa0[4], fa1[4], sa0, sa1;
    {
        u32 nr0 = idx.n_base + idx.g, nr1 = nr0 + 8u;
        const u32 *sw0 = sw_st[nr0], *sw1 = sw_st[nr1];
        sa0 = u32(reinterpret_cast<const u8*>((idx.t & 1u) ? sw1 : sw0)[b_off]);
        cmx_load_fa<SH>(sw0, sw1, w_base, idx.t, fa0);
    }
    {
        u32 nr0 = idx.n_base + 16u + idx.g, nr1 = nr0 + 8u;
        const u32 *sw0 = sw_st[nr0], *sw1 = sw_st[nr1];
        sa1 = u32(reinterpret_cast<const u8*>((idx.t & 1u) ? sw1 : sw0)[b_off]);
        cmx_load_fa<SH>(sw0, sw1, w_base, idx.t, fa1);
    }
    u32 c16 = C_BASE | idx.lb_half;
    if constexpr (PIPE_LDM) {
        u32 fb_cur[4];
        {
            u32 mr0 = idx.m_base + idx.lb_row;
            prefill_ldm4(fb_cur, &sx_st[mr0][prefill_swiz16(mr0, c16)]);
        }
#pragma unroll
        for (u32 q = 0u; q < 4u; q++) {
            u32 fb_nxt[4];
            if (q < 3u) {
                u32 mr_n = idx.m_base + ((q + 1u) << 4u) + idx.lb_row;
                prefill_ldm4(fb_nxt, &sx_st[mr_n][prefill_swiz16(mr_n, c16)]);
            }
            u32 fb0[2] = {fb_cur[0], fb_cur[1]};
            u32 fb1[2] = {fb_cur[2], fb_cur[3]};
            prefill_mma_mx8<BB>(acc[0][q << 1u], fa0, fb0, sa0, sb4[q << 1u]);
            prefill_mma_mx8<BB>(acc[0][(q << 1u) + 1u], fa0, fb1, sa0, sb4[(q << 1u) + 1u]);
            prefill_mma_mx8<BB>(acc[1][q << 1u], fa1, fb0, sa1, sb4[q << 1u]);
            prefill_mma_mx8<BB>(acc[1][(q << 1u) + 1u], fa1, fb1, sa1, sb4[(q << 1u) + 1u]);
            if (q < 3u) {
                fb_cur[0] = fb_nxt[0]; fb_cur[1] = fb_nxt[1];
                fb_cur[2] = fb_nxt[2]; fb_cur[3] = fb_nxt[3];
            }
        }
    } else {
#pragma unroll
        for (u32 q = 0u; q < 4u; q++) {
            u32 mr = idx.m_base + (q << 4u) + idx.lb_row;
            u32 fb[4];
            prefill_ldm4(fb, &sx_st[mr][prefill_swiz16(mr, c16)]);
            u32 fb0[2] = {fb[0], fb[1]};
            u32 fb1[2] = {fb[2], fb[3]};
            prefill_mma_mx8<BB>(acc[0][q << 1u], fa0, fb0, sa0, sb4[q << 1u]);
            prefill_mma_mx8<BB>(acc[0][(q << 1u) + 1u], fa0, fb1, sa0, sb4[(q << 1u) + 1u]);
            prefill_mma_mx8<BB>(acc[1][q << 1u], fa1, fb0, sa1, sb4[q << 1u]);
            prefill_mma_mx8<BB>(acc[1][(q << 1u) + 1u], fa1, fb1, sa1, sb4[(q << 1u) + 1u]);
        }
    }
}

template <u32 PAR, u16 BB0, u16 BB1, bool PIPE_LDM>
TESSERA_FN void cmx_compute_k64(
    const u32 (*sw_st)[20],
    const u32 (*sx_st)[16],
    const u32 sb4[8],
    u32 s,
    const CmxIdx& idx,
    float acc[2][8][4]) {
    u32 rem = (((s & 7u) << 1u) + idx.odd_g) & 15u;
    u32 w0 = rem >> 2u;
    constexpr u32 SH0 = (PAR == 0u) ? 8u : 24u;
    constexpr u32 SH1 = (PAR == 0u) ? 16u : 0u;
    constexpr u32 W1_ADD = (PAR == 0u) ? 8u : 9u;
    cmx_run_k32<SH0, 0u, BB0, PIPE_LDM>(sw_st, sx_st, sb4, w0, rem, idx, acc);
    cmx_run_k32<SH1, 2u, BB1, PIPE_LDM>(sw_st, sx_st, sb4, w0 + W1_ADD, rem + 33u, idx, acc);
}

// 256x128x64 3-stage MXFP8 prefill matmul (80 KiB dynamic SMEM).
struct CmxSrc {
    const u8* __restrict__ xq;
    const u8* __restrict__ xs;
    const u8* __restrict__ w;
    u32 m, n, k, nblk, r0, n0;
    u64 row_bytes;
};

TESSERA_FN CmxSrc cmx_make_src(
    const float* __restrict__ xpre, const u8* __restrict__ w,
    u32 m, u32 n, u32 k, u32 r0, u32 n0) {
    const u8* xq = reinterpret_cast<const u8*>(xpre);
    return {xq, xq + u64(m) * k, w, m, n, k, k >> 5u, r0, n0, u64(k >> 5u) * 33ull};
}

TESSERA_FN void cmx_load_sb4(u32 sb4[8], const u32* sxs, const CmxIdx& idx) {
#pragma unroll
    for (u32 mi = 0u; mi < 8u; mi++) sb4[mi] = sxs[idx.m_base + (mi << 3u) + idx.g];
}

template <u32 HALF_M>
struct CmxCopy {
    const u8* x0;
    u64 w0;
    // Packed (wr0, wc0, wr1, wc1, wr2, wc2).
    u32 wrc;
    u32 okm;
};

template <u32 HALF_M>
TESSERA_FN CmxCopy<HALF_M> cmx_make_copy(const CmxSrc& src, const CmxIdx& idx) {
    u32 c_off = idx.c4 << 4u;
    const u8* x0 = (HALF_M == 128u) ? (src.xq + u64(src.r0 + idx.r4) * src.k + c_off) : nullptr;
    u32 wr0 = idx.tid / 5u, wc0 = idx.tid - wr0 * 5u;
    u32 i1 = (HALF_M == 128u) ? (idx.tid + 512u) : (idx.tid + 256u);
    u32 wr1 = i1 / 5u, wc1 = i1 - wr1 * 5u;
    u32 i2 = idx.tid + 512u;
    u32 wr2 = i2 / 5u, wc2 = i2 - wr2 * 5u;
    u64 w0 = (HALF_M == 128u) ? (u64(src.n0 + wr0) * src.row_bytes) : 0ull;
    u32 wrc = wr0 | (wc0 << 7u) | (wr1 << 10u) | (wc1 << 17u) | (wr2 << 20u) | (wc2 << 27u);
    u32 okm = u32(src.r0 + idx.r4 < src.m)
            | (u32(src.r0 + idx.r4 + HALF_M < src.m) << 1u)
            | (u32(src.r0 + idx.tid < src.m) << 2u)
            | (u32(src.n0 + wr0 < src.n) << 3u)
            | (u32(src.n0 + wr1 < src.n) << 4u)
            | (u32(src.n0 + wr2 < src.n) << 5u);
    return {x0, w0, wrc, okm};
}

template <u32 HALF_M, bool LOAD_SXS, bool FULL>
TESSERA_FN void cmx_issue(
    u32 (*sx_st)[16], u32 (*sw_st)[20], u32* sxs_dst,
    const CmxSrc& src, const CmxIdx& idx, const CmxCopy<HALF_M>& cp, u32 s) {
    u32 k_off = (s << 6u) + (idx.c4 << 4u);
    if constexpr (FULL) {
        cmx_cp16_full(&sx_st[idx.r4][idx.xsw], src.xq + u64(src.r0 + idx.r4) * src.k + k_off);
        cmx_cp16_full(&sx_st[idx.r4 + 64u][idx.xsw], src.xq + u64(src.r0 + idx.r4 + 64u) * src.k + k_off);
    } else {
        matmul::cp16(&sx_st[idx.r4][idx.xsw], src.xq + u64(src.r0 + idx.r4) * src.k + k_off, (cp.okm & 1u) != 0u);
        matmul::cp16(
            &sx_st[idx.r4 + 64u][idx.xsw], src.xq + u64(src.r0 + idx.r4 + 64u) * src.k + k_off, (cp.okm & 2u) != 0u);
    }
    u64 s_off = u64(s) * 66ull;
    {
        u32 wr0 = cp.wrc & 127u, wc0 = (cp.wrc >> 7u) & 7u;
        u64 a0 = (u64(src.n0 + wr0) * src.row_bytes + s_off) & ~15ull;
        if constexpr (FULL) cmx_cp16_full(&sw_st[wr0][wc0 << 2u], src.w + a0 + (wc0 << 4u));
        else matmul::cp16(&sw_st[wr0][wc0 << 2u], src.w + a0 + (wc0 << 4u), (cp.okm & 8u) != 0u);
        u32 wr1 = (cp.wrc >> 10u) & 127u, wc1 = (cp.wrc >> 17u) & 7u;
        u64 a1 = (u64(src.n0 + wr1) * src.row_bytes + s_off) & ~15ull;
        if constexpr (FULL) cmx_cp16_full(&sw_st[wr1][wc1 << 2u], src.w + a1 + (wc1 << 4u));
        else matmul::cp16(&sw_st[wr1][wc1 << 2u], src.w + a1 + (wc1 << 4u), (cp.okm & 16u) != 0u);
        if (idx.tid < 128u) {
            u32 wr2 = (cp.wrc >> 20u) & 127u, wc2 = (cp.wrc >> 27u) & 7u;
            u64 a2 = (u64(src.n0 + wr2) * src.row_bytes + s_off) & ~15ull;
            if constexpr (FULL) cmx_cp16_full(&sw_st[wr2][wc2 << 2u], src.w + a2 + (wc2 << 4u));
            else matmul::cp16(&sw_st[wr2][wc2 << 2u], src.w + a2 + (wc2 << 4u), (cp.okm & 32u) != 0u);
        }
    }
    if constexpr (LOAD_SXS) {
        if (idx.tid < 128u) {
            if constexpr (FULL) cmx_cp4_full(&sxs_dst[idx.tid], src.xs + u64(src.r0 + idx.tid) * src.nblk + (s << 1u));
            else prefill_cp4(
                &sxs_dst[idx.tid], src.xs + u64(src.r0 + idx.tid) * src.nblk + (s << 1u), (cp.okm & 4u) != 0u);
        }
    }
    matmul::cp_commit();
}


struct Cmx256Ptrs {
    const u8* x0;
    const u8* x1;
    const u8* xs0;
    u64 w0_off;
    u64 w1_off;
    u32 okm;
};

TESSERA_FN Cmx256Ptrs cmx_make_256_ptrs(const CmxSrc& src, const CmxIdx& idx) {
    u32 c_off = idx.c4 << 4u;
    const u8* x0 = src.xq + u64(src.r0 + idx.r4) * src.k + c_off;
    const u8* x1 = x0 + u64(128u) * src.k;
    const u8* xs0 = src.xs + u64(src.r0 + idx.tid) * src.nblk;
    u64 w0_off = u64(src.n0 + idx.r4) * src.row_bytes;
    u64 w1_off = u64(src.n0 + idx.tid) * src.row_bytes;
    u32 okm = u32(src.r0 + idx.r4 < src.m)
            | (u32(src.r0 + idx.r4 + 128u < src.m) << 1u)
            | (u32(src.r0 + idx.tid < src.m) << 2u)
            | (u32(src.n0 + idx.r4 < src.n) << 3u)
            | (u32(src.n0 + idx.tid < src.n) << 4u);
    return {x0, x1, xs0, w0_off, w1_off, okm};
}

template <bool LOAD_SXS, bool FULL>
TESSERA_FN void cmx_issue_256(
    u32 (*sx_st)[16], u32 (*sw_st)[20], u32* sxs_dst,
    const CmxSrc& src, const CmxIdx& idx, const Cmx256Ptrs& pt, u32 s) {
    u32 k_off = s << 6u;
    if constexpr (FULL) {
        cmx_cp16_full(&sx_st[idx.r4][idx.xsw], pt.x0 + k_off);
        cmx_cp16_full(&sx_st[idx.r4 + 128u][idx.xsw], pt.x1 + k_off);
    } else {
        matmul::cp16(&sx_st[idx.r4][idx.xsw], pt.x0 + k_off, (pt.okm & 1u) != 0u);
        matmul::cp16(&sx_st[idx.r4 + 128u][idx.xsw], pt.x1 + k_off, (pt.okm & 2u) != 0u);
    }
    u64 s_off = u64(s) * 66ull;
    {
        u64 a0 = (pt.w0_off + s_off) & ~15ull;
        if constexpr (FULL) cmx_cp16_full(&sw_st[idx.r4][idx.c4 << 2u], src.w + a0 + (idx.c4 << 4u));
        else matmul::cp16(&sw_st[idx.r4][idx.c4 << 2u], src.w + a0 + (idx.c4 << 4u), (pt.okm & 8u) != 0u);
    }
    if (idx.tid < 128u) {
        u64 aligned = (pt.w1_off + s_off) & ~15ull;
        if constexpr (FULL) cmx_cp16_full(&sw_st[idx.tid][16u], src.w + aligned + 64ull);
        else matmul::cp16(&sw_st[idx.tid][16u], src.w + aligned + 64ull, (pt.okm & 16u) != 0u);
    }
    if constexpr (LOAD_SXS) {
        if (idx.tid < 256u) {
            if constexpr (FULL) cmx_cp4_full(&sxs_dst[idx.tid], pt.xs0 + (s << 1u));
            else prefill_cp4(&sxs_dst[idx.tid], pt.xs0 + (s << 1u), (pt.okm & 4u) != 0u);
        }
    }
    matmul::cp_commit();
}

union alignas(16) cmx_256_smem {
    struct {
        u32 sx[3][256][16];
        u32 sw[3][128][20];
        u32 sxs[2][256];
    } k;
    float out[128][132];
};

template <u32 PAR, u16 BB0, u16 BB1, bool FULL, bool PIPE_LDM>
TESSERA_FN void cmx_256_step(
    cmx_256_smem& sm,
    const CmxSrc& src,
    const CmxIdx& idx,
    const Cmx256Ptrs& pt,
    u32 sb4[16],
    u32 s,
    u32 pbuf,
    bool has_nxt,
    u32& st,
    u32& ns,
    float acc[1][16][4]) {
    matmul::cp_wait1();
    prim::block_sync();
    if (has_nxt) {
        u32* sxs_dst = (PAR == 0u) ? sm.k.sxs[pbuf ^ 1u] : sm.k.sxs[0];
        cmx_issue_256<PAR == 0u, FULL>(sm.k.sx[ns], sm.k.sw[ns], sxs_dst, src, idx, pt, s + 2u);
    } else {
        matmul::cp_commit();
    }
    if constexpr (PAR == 0u) cmx_load_sb4_16(sb4, sm.k.sxs[pbuf], idx);
    cmx_compute_k64_n16<PAR, BB0, BB1, PIPE_LDM>(sm.k.sw[st], sm.k.sx[st], sb4, s, idx, acc);
    st = (st == 2u) ? 0u : (st + 1u);
    ns = (ns == 2u) ? 0u : (ns + 1u);
}

template <bool FULL, bool PIPE_LDM>
TESSERA_FN void cmx_256_loop(
    cmx_256_smem& sm,
    const CmxSrc& src,
    const CmxIdx& idx,
    const Cmx256Ptrs& pt,
    u32 pairs,
    float acc[1][16][4]) {
    cmx_issue_256<true, FULL>(sm.k.sx[0], sm.k.sw[0], sm.k.sxs[0], src, idx, pt, 0u);
    cmx_issue_256<false, FULL>(sm.k.sx[1], sm.k.sw[1], sm.k.sxs[0], src, idx, pt, 1u);

    u32 st = 0u, ns = 2u;
#pragma unroll 1
    for (u32 pair = 0u; pair < pairs; pair++) {
        u32 sb4[16];
        bool has_nxt = (pair + 1u) < pairs;
        cmx_256_step<0u, 0u, 1u, FULL, PIPE_LDM>(sm, src, idx, pt, sb4, pair << 1u, pair & 1u, has_nxt, st, ns, acc);
        cmx_256_step<1u, 2u, 3u, FULL, PIPE_LDM>(sm, src, idx, pt, sb4, (pair << 1u) + 1u, pair & 1u, has_nxt, st, ns, acc);
    }
    matmul::cp_wait0();
}

template <bool EPI>
TESSERA_FN void cmx_256_run(
    const float* __restrict__ xpre,
    const u8* __restrict__ w,
    const mma::o_t* __restrict__ other,
    const u8* __restrict__ bias_p,
    mma::y_t* __restrict__ out,
    u32 m,
    u32 n,
    u32 k,
    u32 mode) {
    extern __shared__ u8 raw_smem[];
    cmx_256_smem& sm = *reinterpret_cast<cmx_256_smem*>(raw_smem);

    u32 nb = (n + 127u) >> 7u, mb = (m + 255u) >> 8u;
    if (blockIdx.x >= nb || blockIdx.y >= mb) return;

    u32 bx = blockIdx.x, by = blockIdx.y;
    matmul::swizzle(nb, mb, blockIdx.x, blockIdx.y, bx, by);
    u32 n0 = bx << 7u, r0 = by << 8u;

    CmxIdx idx = cmx_make_idx_n16(k);
    CmxSrc src = cmx_make_src(xpre, w, m, n, k, r0, n0);
    Cmx256Ptrs pt = cmx_make_256_ptrs(src, idx);
    u32 pairs = k >> 7u;
    float acc[1][16][4] = {};

    if (r0 + 256u <= m && n0 + 128u <= n) {
        cmx_256_loop<true, !EPI>(sm, src, idx, pt, pairs, acc);
    } else {
        cmx_256_loop<false, !EPI>(sm, src, idx, pt, pairs, acc);
    }

    u32 sr = idx.tid >> 5u, sc4 = (idx.tid & 31u) << 2u;
    prefill_store_2pass<1u, 16u, 132u, 128u, 16u, EPI ? 2u : 0u, false>(
        sm.out, acc, other, bias_p, out, m, n, r0, n0, 0u, idx.wm << 1u, idx.n_base, idx.g, idx.t, sr, sc4, mode);
}

// 128x128x64 2-stage occ=2 MXFP8 prefill and uneven split-K.
union alignas(16) cmx_128_smem {
    struct {
        u32 sx[2][128][16];
        u32 sw[2][128][20];
        u32 sxs[128];
    } k;
    float out[64][132];
};

template <bool FULL>
TESSERA_FN void cmx_128_loop(
    cmx_128_smem& sm,
    const CmxSrc& src,
    const CmxIdx& idx,
    const CmxCopy<64u>& cp,
    u32 pair0,
    u32 pair1,
    float acc[2][8][4]) {
    if (pair0 < pair1) cmx_issue<64u, true, FULL>(sm.k.sx[0], sm.k.sw[0], sm.k.sxs, src, idx, cp, pair0 << 1u);
#pragma unroll 1
    for (u32 pair = pair0; pair < pair1; pair++) {
        u32 s0 = pair << 1u;
        bool has_nxt = (pair + 1u) < pair1;

        cmx_issue<64u, false, FULL>(sm.k.sx[1], sm.k.sw[1], sm.k.sxs, src, idx, cp, s0 + 1u);
        matmul::cp_wait1();
        prim::block_sync();
        u32 sb4[8];
        cmx_load_sb4(sb4, sm.k.sxs, idx);
        cmx_compute_k64<0u, 0u, 1u, false>(sm.k.sw[0], sm.k.sx[0], sb4, s0, idx, acc);
        prim::block_sync();

        if (has_nxt) {
            cmx_issue<64u, true, FULL>(sm.k.sx[0], sm.k.sw[0], sm.k.sxs, src, idx, cp, s0 + 2u);
            matmul::cp_wait1();
        } else {
            matmul::cp_wait0();
        }
        prim::block_sync();
        cmx_compute_k64<1u, 2u, 3u, false>(sm.k.sw[1], sm.k.sx[1], sb4, s0 + 1u, idx, acc);
        if (has_nxt) prim::block_sync();
    }
}


template <bool EPI, bool SPLIT>
TESSERA_FN void cmx_128_run(
    const float* __restrict__ xpre,
    const u8* __restrict__ w,
    const mma::o_t* __restrict__ other,
    const u8* __restrict__ bias_p,
    mma::y_t* __restrict__ out,
    u32 m,
    u32 n,
    u32 k,
    u32 mode,
    u32 ks) {
    __shared__ cmx_128_smem sm;

    u32 nb = (n + 127u) >> 7u, mb = (m + 127u) >> 7u;
    u32 ob = SPLIT ? (blockIdx.x % nb) : blockIdx.x;
    u32 p = SPLIT ? (blockIdx.x / nb) : 0u;
    if (ob >= nb || p >= ks || blockIdx.y >= mb) return;

    u32 bx = ob, by = blockIdx.y;
    if constexpr (!SPLIT) matmul::swizzle(nb, mb, ob, blockIdx.y, bx, by);
    u32 n0 = bx << 7u, r0 = by << 7u;

    u32 pairs = k >> 7u;
    u32 pair0 = SPLIT ? ((p * pairs) / ks) : 0u;
    u32 pair1 = SPLIT ? (((p + 1u) * pairs) / ks) : pairs;
    CmxSrc src = cmx_make_src(xpre, w, m, n, k, r0, n0);
    CmxIdx idx = cmx_make_idx(k);
    CmxCopy<64u> cp = cmx_make_copy<64u>(src, idx);
    float acc[2][8][4] = {};

    if constexpr (!EPI) {
        if (r0 + 128u <= m && n0 + 128u <= n) cmx_128_loop<true>(sm, src, idx, cp, pair0, pair1, acc);
        else cmx_128_loop<false>(sm, src, idx, cp, pair0, pair1, acc);
    } else {
        cmx_128_loop<false>(sm, src, idx, cp, pair0, pair1, acc);
    }

    u32 sr = idx.tid >> 5u, sc4 = (idx.tid & 31u) << 2u;
    u32 col = n0 + sc4;
    float b[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if constexpr (EPI && !SPLIT) {
        if (col < n && mode != 0u) {
            u32 code = epi::code(mode);
            if (code == EPI_BIAS_ADD) matmul::load_b4(bias_p, col, epi::bias_bf16(mode), b);
            else if (epi::per_col(code)) mma::load_o4(other + col, b);
        }
    }
#pragma unroll 1
    for (u32 q = 0u; q < 2u; q++) {
        prim::block_sync();
        if (idx.wm == q) {
#pragma unroll
            for (u32 ni = 0u; ni < 2u; ni++) {
                u32 lc0 = idx.n_base + (ni << 4u) + idx.g, lc1 = lc0 + 8u;
#pragma unroll
                for (u32 mi = 0u; mi < 8u; mi++) {
                    u32 lr = (mi << 3u) + (idx.t << 1u);
                    sm.out[lr][lc0] = acc[ni][mi][0];
                    sm.out[lr][lc1] = acc[ni][mi][2];
                    sm.out[lr + 1u][lc0] = acc[ni][mi][1];
                    sm.out[lr + 1u][lc1] = acc[ni][mi][3];
                }
            }
        }
        prim::block_sync();
#pragma unroll 1
        for (u32 dr = 0u; dr < 64u; dr += 8u) {
            u32 row = r0 + (q << 6u) + sr + dr;
            if (row < m && col < n) {
                float4 v = *reinterpret_cast<const float4*>(&sm.out[sr + dr][sc4]);
                u64 off = u64(SPLIT ? (p * m + row) : row) * n + col;
                if constexpr (EPI && !SPLIT) prefill_epi_st4(out, other, off, b, v, mode);
                else prefill_st_cs4(out + off, v);
            }
        }
    }
}

#endif  // CMX_BLACKWELL

}  // namespace

// Streaming MXFP8 activation quantizer (evict-first X loads, L2-cached xq/xs).
extern "C" __global__ __launch_bounds__(CMX_PREP_THREADS, CMX_PREP_MIN_BLK)
void cuda_mxfp8_prep(const mma::x_t* __restrict__ x, float* __restrict__ out, u32 m, u32 k) {
#if CMX_BLACKWELL
    u64 total = u64(m) * (k >> 5u);
    u32 lane = threadIdx.x & 31u, warp = threadIdx.x >> 5u;
    u8* xq = reinterpret_cast<u8*>(out);
    u8* xs = xq + u64(m) * k;
    u64 g0 = (u64(blockIdx.x) * 8ull + warp) << 4u;
    if (g0 >= total) return;
    if (g0 + 16ull <= total) cmx_prep_warp<true>(x, xq, xs, total, g0, lane);
    else cmx_prep_warp<false>(x, xq, xs, total, g0, lane);
#else
    (void)x; (void)out; (void)m; (void)k;
#endif
}

#if CMX_BLACKWELL
#define CMX_BODY(LIVE, STUB) LIVE
#else
#define CMX_BODY(LIVE, STUB) STUB
#endif
#define CMX_PLAIN_ENTRY(NAME, TH, MB, CALL) \
    extern "C" __global__ __launch_bounds__(TH, MB) void NAME( \
        const float* __restrict__ xpre, const u8* __restrict__ w, mma::y_t* __restrict__ out, u32 m, u32 n, u32 k) { \
        CMX_BODY(CALL, ((void)xpre, (void)w, (void)out, (void)m, (void)n, (void)k)); }
#define CMX_EPI_ENTRY(NAME, TH, MB, CALL) \
    extern "C" __global__ __launch_bounds__(TH, MB) void NAME( \
        const float* __restrict__ xpre, const u8* __restrict__ w, const mma::o_t* __restrict__ other, \
        const u8* __restrict__ bias_p, mma::y_t* __restrict__ out, u32 m, u32 n, u32 k, u32 mode) { \
        CMX_BODY(CALL, ((void)xpre, (void)w, (void)other, (void)bias_p, (void)out, (void)m, (void)n, (void)k, (void)mode)); }

// Blackwell MXFP8 256x128 and 128x128 prefill matmul entry points.
CMX_PLAIN_ENTRY(cuda_mxfp8_256x128_plain, CMX_256_THREADS, CMX_256_MIN_BLK,
    (cmx_256_run<false>(xpre, w, nullptr, nullptr, out, m, n, k, 0u)))
CMX_EPI_ENTRY(cuda_mxfp8_256x128_epi, CMX_256_THREADS, CMX_256_MIN_BLK,
    (cmx_256_run<true>(xpre, w, other, bias_p, out, m, n, k, mode)))
CMX_PLAIN_ENTRY(cuda_mxfp8_128_plain, CMX_128_THREADS, CMX_128_MIN_BLK,
    (cmx_128_run<false, false>(xpre, w, nullptr, nullptr, out, m, n, k, 0u, 1u)))
CMX_EPI_ENTRY(cuda_mxfp8_128_epi, CMX_128_THREADS, CMX_128_MIN_BLK,
    (cmx_128_run<true, false>(xpre, w, other, bias_p, out, m, n, k, mode, 1u)))

// 128x128x64 2-stage occ=2 Blackwell MXFP8 uneven split-K matmul.
extern "C" __global__ __launch_bounds__(CMX_128_THREADS, CMX_128_MIN_BLK)
void cuda_mxfp8_128_sk(
    const float* __restrict__ xpre, const u8* __restrict__ w, mma::y_t* __restrict__ out,
    u32 m, u32 n, u32 k, u32 ks) {
    CMX_BODY(
        (cmx_128_run<false, true>(xpre, w, nullptr, nullptr, out, m, n, k, 0u, ks)),
        ((void)xpre, (void)w, (void)out, (void)m, (void)n, (void)k, (void)ks));
}
#undef CMX_EPI_ENTRY
#undef CMX_PLAIN_ENTRY
#undef CMX_BODY

// Split-K reduction with optional epilogue.
extern "C" __global__ __launch_bounds__(CMX_RED_THREADS, CMX_RED_MIN_BLK)
void cuda_mxfp8_reduce(
    const float* __restrict__ part, const mma::o_t* __restrict__ other,
    const u8* __restrict__ bias_p, mma::y_t* __restrict__ out,
    u32 m, u32 n, u32 ks, u32 mode) {
#if CMX_BLACKWELL
    u64 idx = u64(blockIdx.x) * 256ull + threadIdx.x;
    u32 n4 = n >> 2u;
    u64 total = u64(m) * n4;
    if (idx >= total) return;
    u32 row = u32(idx / n4);
    u32 col = u32(idx - u64(row) * n4) << 2u;
    u64 off = u64(row) * n + col;
    u64 mn = u64(m) * n;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (u32 p = 0u; p < ks; p++) {
        float4 s = *reinterpret_cast<const float4*>(part + u64(p) * mn + off);
        acc.x += s.x; acc.y += s.y; acc.z += s.z; acc.w += s.w;
    }
    if (mode == 0u) {
        prefill_st_cs4(out + off, acc);
    } else {
        float b[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        u32 code = epi::code(mode);
        if (code == EPI_BIAS_ADD) matmul::load_b4(bias_p, col, epi::bias_bf16(mode), b);
        else if (epi::per_col(code)) mma::load_o4(other + col, b);
        prefill_epi_st4(out, other, off, b, acc, mode);
    }
#else
    (void)part; (void)other; (void)bias_p; (void)out; (void)m; (void)n; (void)ks; (void)mode;
#endif
}

#endif
