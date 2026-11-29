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

#endif
