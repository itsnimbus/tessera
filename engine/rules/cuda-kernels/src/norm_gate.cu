// Zero-shared-memory fused RMSNorm * gate(z) CUDA kernels.

#include <tessera/1/core>

using namespace tessera;

#ifndef NG_W1_THREADS
#define NG_W1_THREADS 32
#endif
#ifndef NG_W1_MIN_GROUPS
#define NG_W1_MIN_GROUPS 8
#endif
#ifndef NG_W4_THREADS
#define NG_W4_THREADS 128
#endif
#ifndef NG_W4_MIN_GROUPS
#define NG_W4_MIN_GROUPS 4
#endif

#if defined(TESSERA_CUDA)

namespace {

TESSERA_FN float ng_warp_reduce(float val) {
#pragma unroll
    for (u32 delta = 16u; delta > 0u; delta >>= 1u) {
        val += __shfl_xor_sync(0xffffffffu, val, static_cast<int>(delta));
    }
    return val;
}

TESSERA_FN float ng_gate_val(float z, u32 act_silu) {
    float sig = 1.0f / (1.0f + expf(-z));
    return act_silu != 0u ? (z * sig) : sig;
}

TESSERA_FN float4 ng_load_w4(const float* w, u32 col) {
    return *reinterpret_cast<const float4*>(w + col);
}

TESSERA_FN float4 ng_load_w4(const u16* w, u32 col) {
    uint2 packed = *reinterpret_cast<const uint2*>(w + col);
    return make_float4(
        __uint_as_float(packed.x << 16u),
        __uint_as_float(packed.x & 0xffff0000u),
        __uint_as_float(packed.y << 16u),
        __uint_as_float(packed.y & 0xffff0000u));
}

TESSERA_FN float4 ng_apply4(float4 xv, float4 wv, float4 zv, float inv, u32 act_silu) {
    return make_float4(
        ((xv.x * inv) * wv.x) * ng_gate_val(zv.x, act_silu),
        ((xv.y * inv) * wv.y) * ng_gate_val(zv.y, act_silu),
        ((xv.z * inv) * wv.z) * ng_gate_val(zv.z, act_silu),
        ((xv.w * inv) * wv.w) * ng_gate_val(zv.w, act_silu));
}

template <typename W, u32 BLOCK_WARPS>
TESSERA_FN void ng_run_row(
    const float* __restrict__ x,
    const W* __restrict__ w,
    const float* __restrict__ z,
    float* __restrict__ out,
    float eps,
    u32 rows,
    u32 width,
    u32 act_silu) {
    u32 row = blockIdx.x * BLOCK_WARPS + (threadIdx.x >> 5u);
    if (row >= rows) return;
    u32 lane = threadIdx.x & 31u;
    u64 base = u64(row) * u64(width);
    float inv_width = 1.0f / static_cast<float>(width);

    if (width == 128u) {
        u32 col = lane << 2u;
        float4 xv = *reinterpret_cast<const float4*>(x + base + col);
        float4 zv = *reinterpret_cast<const float4*>(z + base + col);
        float4 wv = ng_load_w4(w, col);
        float ss = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, xv.w * xv.w)));
        float inv = rsqrtf(ng_warp_reduce(ss) * inv_width + eps);
        *reinterpret_cast<float4*>(out + base + col) = ng_apply4(xv, wv, zv, inv, act_silu);
        return;
    }

    float ss = 0.0f;
    for (u32 col = lane << 2u; col < width; col += 128u) {
        float4 xv = *reinterpret_cast<const float4*>(x + base + col);
        ss = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, fmaf(xv.w, xv.w, ss))));
    }
    float inv = rsqrtf(ng_warp_reduce(ss) * inv_width + eps);
    for (u32 col = lane << 2u; col < width; col += 128u) {
        float4 xv = *reinterpret_cast<const float4*>(x + base + col);
        float4 zv = *reinterpret_cast<const float4*>(z + base + col);
        float4 wv = ng_load_w4(w, col);
        *reinterpret_cast<float4*>(out + base + col) = ng_apply4(xv, wv, zv, inv, act_silu);
    }
}

}  // namespace

extern "C" __global__ __launch_bounds__(NG_W1_THREADS, NG_W1_MIN_GROUPS) void ng_w1_f32(
    const float* x, const float* w, const float* z, float* out,
    float eps, u32 rows, u32 width, u32 act_silu) {
    ng_run_row<float, 1u>(x, w, z, out, eps, rows, width, act_silu);
}

extern "C" __global__ __launch_bounds__(NG_W1_THREADS, NG_W1_MIN_GROUPS) void ng_w1_bf16(
    const float* x, const u16* w, const float* z, float* out,
    float eps, u32 rows, u32 width, u32 act_silu) {
    ng_run_row<u16, 1u>(x, w, z, out, eps, rows, width, act_silu);
}

extern "C" __global__ __launch_bounds__(NG_W4_THREADS, NG_W4_MIN_GROUPS) void ng_w4_f32(
    const float* x, const float* w, const float* z, float* out,
    float eps, u32 rows, u32 width, u32 act_silu) {
    ng_run_row<float, 4u>(x, w, z, out, eps, rows, width, act_silu);
}

extern "C" __global__ __launch_bounds__(NG_W4_THREADS, NG_W4_MIN_GROUPS) void ng_w4_bf16(
    const float* x, const u16* w, const float* z, float* out,
    float eps, u32 rows, u32 width, u32 act_silu) {
    ng_run_row<u16, 4u>(x, w, z, out, eps, rows, width, act_silu);
}

#endif
