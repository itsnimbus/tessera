// RDNA 3/3.5 HIP GEMV kernels.

#include <tessera/1/core>
#include "common.cuh"

using namespace tessera;

#if defined(TESSERA_HIP)

namespace {

TESSERA_FN float f16_to_f32(u16 h) {
    return static_cast<float>(__builtin_bit_cast(_Float16, h));
}

TESSERA_FN float dot8_bf16(uint4 wv, const float* xp) {
    float wf[8];
    unpack8_bf16(wv, wf);
    return fma8(0.0f, wf, *reinterpret_cast<const float4*>(xp),
                *reinterpret_cast<const float4*>(xp + 4u));
}

TESSERA_FN float dot_int4_blk(const u8* bp, const float* xp) {
    float sc = f16_to_f32(u16(bp[0]) | (u16(bp[1]) << 8u));
    float part = 0.0f;
#pragma unroll
    for (u32 q = 0u; q < 4u; q++) {
        u32 w4 = u32(bp[2u + q * 4u]) | (u32(bp[3u + q * 4u]) << 8u) |
                 (u32(bp[4u + q * 4u]) << 16u) | (u32(bp[5u + q * 4u]) << 24u);
        float4 x0 = *reinterpret_cast<const float4*>(xp + q * 8u);
        float4 x1 = *reinterpret_cast<const float4*>(xp + q * 8u + 4u);
        part += float(int(w4 & 15u) - 8) * x0.x;
        part += float(int((w4 >> 4u) & 15u) - 8) * x0.y;
        part += float(int((w4 >> 8u) & 15u) - 8) * x0.z;
        part += float(int((w4 >> 12u) & 15u) - 8) * x0.w;
        part += float(int((w4 >> 16u) & 15u) - 8) * x1.x;
        part += float(int((w4 >> 20u) & 15u) - 8) * x1.y;
        part += float(int((w4 >> 24u) & 15u) - 8) * x1.z;
        part += float(int((w4 >> 28u) & 15u) - 8) * x1.w;
    }
    return sc * part;
}

TESSERA_FN float dot_mxfp8_blk(const u8* bp, const float* xp, const float* lut) {
    float sc = __uint_as_float(u32(bp[0]) << 23u);
    float part = 0.0f;
#pragma unroll
    for (u32 q = 0u; q < 8u; q++) {
        float4 xv = *reinterpret_cast<const float4*>(xp + q * 4u);
        part += lut[bp[1u + q * 4u]] * xv.x;
        part += lut[bp[2u + q * 4u]] * xv.y;
        part += lut[bp[3u + q * 4u]] * xv.z;
        part += lut[bp[4u + q * 4u]] * xv.w;
    }
    return sc * part;
}

TESSERA_FN float gemv_int4_row(const float* x, const u8* wr, u32 ng, u32 lane, u32* dst) {
    float sum = 0.0f;
    u32 g = 0u;
    for (; g + 32u <= ng; g += 32u) {
        const u32* src = reinterpret_cast<const u32*>(wr + u64(g) * 18u);
        for (u32 idx = lane; idx < 144u; idx += 32u) dst[idx] = src[idx];
        asm volatile("" ::: "memory");
        const u8* bp = reinterpret_cast<const u8*>(dst) + lane * 18u;
        sum += dot_int4_blk(bp, x + ((g + lane) << 5u));
    }
    if (g + lane < ng) {
        sum += dot_int4_blk(wr + u64(g + lane) * 18u, x + ((g + lane) << 5u));
    }
    return wave_sum(sum);
}

TESSERA_FN float gemv_mxfp8_row(const float* x, const u8* wr, u32 ng, u32 lane, u32* dst,
                                const float* lut) {
    float sum = 0.0f;
    u32 g = 0u;
    for (; g + 32u <= ng; g += 32u) {
        const u32* src = reinterpret_cast<const u32*>(wr + u64(g) * 33u);
        for (u32 idx = lane; idx < 264u; idx += 32u) dst[idx] = src[idx];
        asm volatile("" ::: "memory");
        const u8* bp = reinterpret_cast<const u8*>(dst) + lane * 33u;
        sum += dot_mxfp8_blk(bp, x + ((g + lane) << 5u), lut);
    }
    if (g + lane < ng) {
        sum += dot_mxfp8_blk(wr + u64(g + lane) * 33u, x + ((g + lane) << 5u), lut);
    }
    return wave_sum(sum);
}

template <u32 NT>
TESSERA_FN void gemv_bf16_narrow_run(const float* x, const u16* w, const float* other, float* y,
                                     u32 n, u32 k, u32 mode, float a, float b) {
    constexpr u32 NW = NT / 32u;
    u32 row = blockIdx.x;
    if (row >= n) return;
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    const u16* wr = w + u64(row) * k;
    float sum = 0.0f;
    for (u32 kk = tid * 8u; kk < k; kk += NT * 8u) {
        uint4 wv = *reinterpret_cast<const uint4*>(wr + kk);
        sum += dot8_bf16(wv, x + kk);
    }
    sum = wave_sum(sum);
    __shared__ float partial[NW];
    if (lane == 0u) partial[warp] = sum;
    prim::block_sync();
    if (tid == 0u) {
        float total = 0.0f;
#pragma unroll
        for (u32 i = 0u; i < NW; i++) total += partial[i];
        y[row] = dl_gemv_act(total, mode, a, b, other, row);
    }
}

template <u32 RN>
TESSERA_FN void gemv_bf16_run(const float* x, const u16* w, const float* other, float* y, u32 n,
                              u32 k, u32 mode, float a, float b) {
    u32 warp = threadIdx.x >> 5u;
    u32 lane = threadIdx.x & 31u;
    constexpr u32 WG_ROWS = 2u * RN;
    for (u32 r0 = blockIdx.x * WG_ROWS + warp * RN; r0 < n; r0 += gridDim.x * WG_ROWS) {
        u32 cnt = (n - r0 > RN) ? RN : (n - r0);
        float s[RN] = {};
        if constexpr (RN == 1u) {
            const u16* wr = w + u64(r0) * k;
            u32 kk = lane * 8u;
            for (; kk + 256u < k; kk += 512u) {
                uint4 w0 = *reinterpret_cast<const uint4*>(wr + kk);
                uint4 w1 = *reinterpret_cast<const uint4*>(wr + kk + 256u);
                s[0] += dot8_bf16(w0, x + kk) + dot8_bf16(w1, x + kk + 256u);
            }
            if (kk < k) {
                uint4 w0 = *reinterpret_cast<const uint4*>(wr + kk);
                s[0] += dot8_bf16(w0, x + kk);
            }
        } else {
            for (u32 kk = lane * 8u; kk < k; kk += 256u) {
                const float* xp = x + kk;
                float4 x0 = *reinterpret_cast<const float4*>(xp);
                float4 x1 = *reinterpret_cast<const float4*>(xp + 4u);
                uint4 wv[RN];
#pragma unroll
                for (u32 r = 0u; r < RN; r++) {
                    if (r < cnt) wv[r] = *reinterpret_cast<const uint4*>(w + u64(r0 + r) * k + kk);
                }
#pragma unroll
                for (u32 r = 0u; r < RN; r++) {
                    if (r < cnt) {
                        float wf[8];
                        unpack8_bf16(wv[r], wf);
                        s[r] = fma8(s[r], wf, x0, x1);
                    }
                }
            }
        }
#pragma unroll
        for (u32 r = 0u; r < RN; r++) {
            float v = wave_sum(s[r]);
            if (lane == 0u && r < cnt) y[r0 + r] = dl_gemv_act(v, mode, a, b, other, r0 + r);
        }
    }
}

}  // namespace

#define ROCM_GEMV_BF16_DEF(NAME, RN)                                                      \
    extern "C" __global__ __launch_bounds__(64) void NAME(                                \
        const float* x, const u16* w, const float* other, float* y, u32 n, u32 k,         \
        u32 mode, float a, float b) {                                                     \
        gemv_bf16_run<RN>(x, w, other, y, n, k, mode, a, b);                              \
    }

ROCM_GEMV_BF16_DEF(rocm_gemv_bf16, 4u)
ROCM_GEMV_BF16_DEF(rocm_gemv_bf16_r4, 2u)
ROCM_GEMV_BF16_DEF(rocm_gemv_bf16_r2, 1u)
#undef ROCM_GEMV_BF16_DEF

extern "C" __global__ __launch_bounds__(256) void rocm_gemv_bf16_narrow(
    const float* x, const u16* w, const float* other, float* y, u32 n, u32 k, u32 mode, float a,
    float b) {
    gemv_bf16_narrow_run<256u>(x, w, other, y, n, k, mode, a, b);
}

extern "C" __global__ __launch_bounds__(128) void rocm_gemv_bf16_narrow4(
    const float* x, const u16* w, const float* other, float* y, u32 n, u32 k, u32 mode, float a,
    float b) {
    gemv_bf16_narrow_run<128u>(x, w, other, y, n, k, mode, a, b);
}

extern "C" __global__ __launch_bounds__(64) void rocm_gemv_int4(
    const float* x, const u8* w, float* y, u32 n, u32 k) {
    u32 warp = threadIdx.x >> 5u;
    u32 lane = threadIdx.x & 31u;
    u32 base = blockIdx.x * 16u + warp * 8u;
    u32 ng = k >> 5u;
    __shared__ alignas(16) u32 sb[2][144];
    for (u32 off = 0u; off < 8u; off++) {
        u32 row = base + off;
        if (row >= n) return;
        float s = gemv_int4_row(x, w + u64(row) * ng * 18u, ng, lane, sb[warp]);
        if (lane == 0u) y[row] = s;
    }
}

extern "C" __global__ __launch_bounds__(64) void rocm_gemv_mxfp8(
    const float* x, const u8* w, float* y, u32 n, u32 k) {
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 base = blockIdx.x * 16u + warp * 8u;
    u32 ng = k >> 5u;
    __shared__ alignas(16) u32 sb[2][264];
    __shared__ float lut[256];
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) {
        lut[i * 64u + tid] = prim::from_e4m3(static_cast<u8>(i * 64u + tid));
    }
    prim::block_sync();
    for (u32 off = 0u; off < 8u; off++) {
        u32 row = base + off;
        if (row >= n) return;
        float s = gemv_mxfp8_row(x, w + u64(row) * ng * 33u, ng, lane, sb[warp], lut);
        if (lane == 0u) y[row] = s;
    }
}

#endif
