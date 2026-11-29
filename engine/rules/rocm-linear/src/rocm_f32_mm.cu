// RDNA 3/3.5 HIP float4 F32-weight GEMV and tiled GEMM kernels.

#if defined(TESSERA_HIP)

namespace {

template <bool SPLIT>
TESSERA_FN void rocm_mm_f32_run(const float* x, const float* w, const float* other,
                                const u8* bias_p, float* y, u32 m, u32 n, u32 k, u32 mode,
                                u32 ks) {
    constexpr u32 BM = 32u, BN = 32u, BK = 32u;
    u32 tid = threadIdx.x, ty = tid >> 3u, tx = tid & 7u, tc = tx << 2u;
    u32 bx = blockIdx.x, bn = SPLIT ? bx / ks : bx, split = SPLIT ? bx - bn * ks : 0u;
    u32 c0 = bn * BN, r0 = blockIdx.y * BM;
    u32 k_tiles = (k + BK - 1u) >> 5u;
    u32 t0 = SPLIT ? (split * k_tiles) / ks : 0u;
    u32 t1 = SPLIT ? ((split + 1u) * k_tiles) / ks : k_tiles;

    __shared__ float s_x[BM][BK + 1u];
    __shared__ float s_w[BN][BK + 1u];
    float acc[2][4] = {};

    for (u32 t = t0; t < t1; t++) {
        u32 kb = t << 5u;
#pragma unroll
        for (u32 s = 0u; s < 2u; s++) {
            u32 rl = ty + s * 16u, row = r0 + rl;
            float4 xv = (row < m && kb + tc < k)
                            ? *reinterpret_cast<const float4*>(x + u64(row) * k + kb + tc)
                            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            s_x[rl][tc] = xv.x;
            s_x[rl][tc + 1u] = xv.y;
            s_x[rl][tc + 2u] = xv.z;
            s_x[rl][tc + 3u] = xv.w;

            u32 cl = ty + s * 16u, col = c0 + cl;
            float4 wv = (col < n && kb + tc < k)
                            ? *reinterpret_cast<const float4*>(w + u64(col) * k + kb + tc)
                            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            s_w[cl][tc] = wv.x;
            s_w[cl][tc + 1u] = wv.y;
            s_w[cl][tc + 2u] = wv.z;
            s_w[cl][tc + 3u] = wv.w;
        }
        prim::block_sync();
#pragma unroll 4
        for (u32 kk = 0u; kk < BK; kk++) {
            float x0 = s_x[ty][kk], x1 = s_x[ty + 16u][kk];
            float w0 = s_w[tc][kk], w1 = s_w[tc + 1u][kk];
            float w2 = s_w[tc + 2u][kk], w3 = s_w[tc + 3u][kk];
            acc[0][0] = fmaf(x0, w0, acc[0][0]);
            acc[0][1] = fmaf(x0, w1, acc[0][1]);
            acc[0][2] = fmaf(x0, w2, acc[0][2]);
            acc[0][3] = fmaf(x0, w3, acc[0][3]);
            acc[1][0] = fmaf(x1, w0, acc[1][0]);
            acc[1][1] = fmaf(x1, w1, acc[1][1]);
            acc[1][2] = fmaf(x1, w2, acc[1][2]);
            acc[1][3] = fmaf(x1, w3, acc[1][3]);
        }
        prim::block_sync();
    }

    u64 plane = u64(m) * n;
#pragma unroll
    for (u32 i = 0u; i < 2u; i++) {
        u32 row = r0 + ty + i * 16u;
        if (row >= m) continue;
#pragma unroll
        for (u32 j = 0u; j < 4u; j++) {
            u32 col = c0 + tc + j;
            if (col >= n) continue;
            u64 idx = u64(row) * n + col;
            if (SPLIT) {
                y[u64(split) * plane + idx] = acc[i][j];
            } else {
                y[idx] = apply_mm_act(acc[i][j], mode, other, bias_p, idx, col);
            }
        }
    }
}

// K=128 FP16-WMMA GEMM for INT4_G32 and Q4_0.
template <u32 BM, bool SPLIT, bool Q4_0 = false>
TESSERA_FN void rocm_mm_int4_k128_run(const float* x, const u8* w, const float* other,
                                      const u8* bias_p, float* y, u32 m, u32 n, u32 k, u32 mode,
                                      u32 ks) {
    typedef _Float16 f16x4 __attribute__((ext_vector_type(4)));
    constexpr u32 BN = 64u, BK = 128u, WM = BM / 16u;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, lane16 = lane & 15u;
    u32 bx = blockIdx.x, bn = SPLIT ? bx / ks : bx, split = SPLIT ? bx - bn * ks : 0u;
    u32 c0 = bn * BN, r0 = blockIdx.y * BM, ng = k >> 5u, k_chunks = (ng + 3u) >> 2u;
    u32 s0 = SPLIT ? (split * k_chunks) / ks : 0u;
    u32 s1 = SPLIT ? ((split + 1u) * k_chunks) / ks : k_chunks;
    __shared__ alignas(16) _Float16 s_x[BM][BK];
    __shared__ alignas(16) _Float16 s_w[BN][BK];
    v8f acc[WM][1] = {};
    u32 sw = bf16_swizzle<BK>(lane16);
    u32 tr = tid >> 5u, tc = (tid & 31u) << 2u;
    for (u32 ch = s0; ch < s1; ch++) {
        u32 g0 = ch * 4u, kb = g0 << 5u;
#pragma unroll
        for (u32 s = 0u; s < BM / 4u; s++) {
            u32 rl = s * 4u + tr, row = r0 + rl;
            float4 v = (row < m && kb + tc < k)
                           ? *reinterpret_cast<const float4*>(x + u64(row) * k + kb + tc)
                           : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            *reinterpret_cast<f16x4*>(&s_x[rl][tc ^ bf16_swizzle<BK>(rl)]) =
                (f16x4){to_f16_safe(v.x), to_f16_safe(v.y), to_f16_safe(v.z), to_f16_safe(v.w)};
        }
#pragma unroll
        for (u32 p = 0u; p < 2u; p++) {
            u32 gid = p * 128u + tid, cl = gid >> 2u, gi = gid & 3u, col = c0 + cl, g = g0 + gi;
            u32 rsw = bf16_swizzle<BK>(cl), k0 = gi << 5u;
            if (col < n && g < ng) {
                const u16* b16 = reinterpret_cast<const u16*>(w + (u64(col) * ng + g) * 18u);
                _Float16 hsc = __builtin_bit_cast(_Float16, b16[0]);
#pragma unroll
                for (u32 q = 0u; q < 4u; q++) {
                    u32 w4 = u32(b16[1u + q * 2u]) | (u32(b16[2u + q * 2u]) << 16u);
                    if constexpr (Q4_0) {
                        f16x4 lo = {hsc * _Float16(int(w4 & 15u) - 8),
                                    hsc * _Float16(int((w4 >> 8u) & 15u) - 8),
                                    hsc * _Float16(int((w4 >> 16u) & 15u) - 8),
                                    hsc * _Float16(int((w4 >> 24u) & 15u) - 8)};
                        f16x4 hi = {hsc * _Float16(int((w4 >> 4u) & 15u) - 8),
                                    hsc * _Float16(int((w4 >> 12u) & 15u) - 8),
                                    hsc * _Float16(int((w4 >> 20u) & 15u) - 8),
                                    hsc * _Float16(int((w4 >> 28u) & 15u) - 8)};
                        *reinterpret_cast<f16x4*>(&s_w[cl][(k0 + q * 4u) ^ rsw]) = lo;
                        *reinterpret_cast<f16x4*>(&s_w[cl][(k0 + 16u + q * 4u) ^ rsw]) = hi;
                    } else {
                        f16x4 lo = {hsc * _Float16(int(w4 & 15u) - 8),
                                    hsc * _Float16(int((w4 >> 4u) & 15u) - 8),
                                    hsc * _Float16(int((w4 >> 8u) & 15u) - 8),
                                    hsc * _Float16(int((w4 >> 12u) & 15u) - 8)};
                        f16x4 hi = {hsc * _Float16(int((w4 >> 16u) & 15u) - 8),
                                    hsc * _Float16(int((w4 >> 20u) & 15u) - 8),
                                    hsc * _Float16(int((w4 >> 24u) & 15u) - 8),
                                    hsc * _Float16(int((w4 >> 28u) & 15u) - 8)};
                        *reinterpret_cast<f16x4*>(&s_w[cl][(k0 + q * 8u) ^ rsw]) = lo;
                        *reinterpret_cast<f16x4*>(&s_w[cl][(k0 + q * 8u + 4u) ^ rsw]) = hi;
                    }
                }
            } else {
#pragma unroll
                for (u32 q = 0u; q < 8u; q++) {
                    *reinterpret_cast<f16x4*>(&s_w[cl][(k0 + q * 4u) ^ rsw]) = (f16x4){0, 0, 0, 0};
                }
            }
        }
        lds_sync();
#pragma clang loop unroll(disable)
        for (u32 kk = 0u; kk < BK; kk += 16u) {
            u32 lc = warp * 16u + lane16;
            uint4 wlo = *reinterpret_cast<const uint4*>(&s_w[lc][kk ^ sw]);
            uint4 whi = *reinterpret_cast<const uint4*>(&s_w[lc][(kk + 8u) ^ sw]);
            u32 wv[8] = {wlo.x, wlo.y, wlo.z, wlo.w, whi.x, whi.y, whi.z, whi.w};
            f16x16 wf = __builtin_bit_cast(f16x16, wv);
#pragma unroll
            for (u32 mi = 0u; mi < WM; mi++) {
                u32 lr = mi * 16u + lane16;
                uint4 xlo = *reinterpret_cast<const uint4*>(&s_x[lr][kk ^ sw]);
                uint4 xhi = *reinterpret_cast<const uint4*>(&s_x[lr][(kk + 8u) ^ sw]);
                u32 xv[8] = {xlo.x, xlo.y, xlo.z, xlo.w, xhi.x, xhi.y, xhi.z, xhi.w};
                acc[mi][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                    __builtin_bit_cast(f16x16, xv), wf, acc[mi][0]);
            }
        }
        lds_sync();
    }
    store_wmma_grid<WM, 1u, SPLIT>(acc, other, bias_p, y, r0, c0, 0u, warp, m, n, mode, split, lane);
}

}  // namespace

extern "C" __global__ __launch_bounds__(256) void rocm_gemv_f32_narrow(
    const float* x, const float* w, const float* other, float* y, u32 n, u32 k, u32 mode, float a,
    float b) {
    u32 row = blockIdx.x;
    if (row >= n) return;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    __shared__ float sm[8];
    const float* wr = w + u64(row) * k;
    float s = 0.0f;
    for (u32 kk = tid * 4u; kk < k; kk += 1024u) {
        float4 xv = *reinterpret_cast<const float4*>(x + kk);
        float4 wv = *reinterpret_cast<const float4*>(wr + kk);
        s = fmaf(wv.x, xv.x, s);
        s = fmaf(wv.y, xv.y, s);
        s = fmaf(wv.z, xv.z, s);
        s = fmaf(wv.w, xv.w, s);
    }
    float v = wave_sum(s);
    if (lane == 0u) sm[warp] = v;
    prim::block_sync();
    if (warp == 0u) {
        float tot = (lane < 8u) ? sm[lane] : 0.0f;
        tot = wave_sum(tot);
        if (lane == 0u) y[row] = apply_gemv_act(tot, mode, a, b, other, row);
    }
}

extern "C" __global__ __launch_bounds__(128) void rocm_gemv_f32(
    const float* x, const float* w, const float* other, float* y, u32 n, u32 k, u32 mode, float a,
    float b) {
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 row = blockIdx.x * 4u + warp;
    if (row >= n) return;
    const float* wr = w + u64(row) * k;
    float s = 0.0f;
    for (u32 kk = lane * 4u; kk < k; kk += 128u) {
        float4 xv = *reinterpret_cast<const float4*>(x + kk);
        float4 wv = *reinterpret_cast<const float4*>(wr + kk);
        s = fmaf(wv.x, xv.x, s);
        s = fmaf(wv.y, xv.y, s);
        s = fmaf(wv.z, xv.z, s);
        s = fmaf(wv.w, xv.w, s);
    }
    float v = wave_sum(s);
    if (lane == 0u) y[row] = apply_gemv_act(v, mode, a, b, other, row);
}

extern "C" __global__ __launch_bounds__(128) void rocm_mm_f32(
    const float* x, const float* w, const float* other, const u8* bias_p, float* y, u32 m, u32 n,
    u32 k, u32 mode, u32 ks) {
    rocm_mm_f32_run<false>(x, w, other, bias_p, y, m, n, k, mode, ks);
}

extern "C" __global__ __launch_bounds__(128) void rocm_mm_f32_sk(
    const float* x, const float* w, const float* other, const u8* bias_p, float* y, u32 m, u32 n,
    u32 k, u32 mode, u32 ks) {
    rocm_mm_f32_run<true>(x, w, other, bias_p, y, m, n, k, mode, ks);
}

extern "C" __global__ __launch_bounds__(64) void rocm_gemv_q4_0(
    const float* x, const u8* w, const float* other, float* y, u32 n, u32 k, u32 mode, float a,
    float b) {
    u32 warp = threadIdx.x >> 5u;
    u32 lane = threadIdx.x & 31u;
    u32 base = blockIdx.x * 16u + warp * 8u;
    u32 ng = k >> 5u;
    __shared__ alignas(16) u32 sb[2][144];
    for (u32 off = 0u; off < 8u; off++) {
        u32 row = base + off;
        if (row >= n) return;
        float s = gemv_int4_row<true>(x, w + u64(row) * ng * 18u, ng, lane, sb[warp]);
        if (lane == 0u) y[row] = apply_gemv_act(s, mode, a, b, other, row);
    }
}

#define ROCM_MM_INT4_K128_DEF(NAME, BM, SPLIT, Q4_0)                                         \
    extern "C" __global__ __launch_bounds__(128) void NAME(                                  \
        const float* x, const u8* w, const float* other, const u8* bias_p, float* y, u32 m,  \
        u32 n, u32 k, u32 mode, u32 ks) {                                                    \
        rocm_mm_int4_k128_run<BM, SPLIT, Q4_0>(x, w, other, bias_p, y, m, n, k, mode, ks);   \
    }

ROCM_MM_INT4_K128_DEF(rocm_mm_int4_r16, 16u, false, false)
ROCM_MM_INT4_K128_DEF(rocm_mm_int4_r16_sk, 16u, true, false)
ROCM_MM_INT4_K128_DEF(rocm_mm_int4_r32, 32u, false, false)
ROCM_MM_INT4_K128_DEF(rocm_mm_int4_r32_sk, 32u, true, false)
ROCM_MM_INT4_K128_DEF(rocm_mm_q4_0_r16, 16u, false, true)
ROCM_MM_INT4_K128_DEF(rocm_mm_q4_0_r16_sk, 16u, true, true)
ROCM_MM_INT4_K128_DEF(rocm_mm_q4_0_r32, 32u, false, true)
ROCM_MM_INT4_K128_DEF(rocm_mm_q4_0_r32_sk, 32u, true, true)
#undef ROCM_MM_INT4_K128_DEF

#endif
