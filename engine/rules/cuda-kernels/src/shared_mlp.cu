// Single-row fused SharedMlp SwiGLU and scalar-gated down CUDA kernels.

#include <tessera/1/core>

using namespace tessera;

#ifndef SMLP_MIN_GROUPS
#define SMLP_MIN_GROUPS 8
#endif

#if defined(TESSERA_CUDA)

namespace {

constexpr u32 SMLP_WARPS = 2u;
constexpr u32 SMLP_THREADS = SMLP_WARPS * 32u;

TESSERA_FN float smlp_warp_sum(float v) {
#pragma unroll
    for (u32 delta = 16u; delta > 0u; delta >>= 1u) {
        v += __shfl_xor_sync(0xffffffffu, v, static_cast<int>(delta));
    }
    return v;
}

TESSERA_FN float smlp_silu(float v) {
    return v / (1.0f + expf(-v));
}

TESSERA_FN float smlp_dot8_bf16(float acc, uint4 wv, float4 x0, float4 x1) {
    acc = fmaf(__uint_as_float(wv.x << 16u), x0.x,
               fmaf(__uint_as_float(wv.x & 0xffff0000u), x0.y,
                    fmaf(__uint_as_float(wv.y << 16u), x0.z,
                         fmaf(__uint_as_float(wv.y & 0xffff0000u), x0.w, acc))));
    return fmaf(__uint_as_float(wv.z << 16u), x1.x,
                fmaf(__uint_as_float(wv.z & 0xffff0000u), x1.y,
                     fmaf(__uint_as_float(wv.w << 16u), x1.z,
                          fmaf(__uint_as_float(wv.w & 0xffff0000u), x1.w, acc))));
}

TESSERA_FN float smlp_dot4_bf16(float acc, uint2 wv, float4 xv) {
    return fmaf(__uint_as_float(wv.x << 16u), xv.x,
                fmaf(__uint_as_float(wv.x & 0xffff0000u), xv.y,
                     fmaf(__uint_as_float(wv.y << 16u), xv.z,
                          fmaf(__uint_as_float(wv.y & 0xffff0000u), xv.w, acc))));
}

TESSERA_FN float smlp_dot4_nibbles(float acc, u32 packed, float sc, float4 xv) {
    float w0 = static_cast<float>(static_cast<int>(packed & 0xfu) - 8) * sc;
    float w1 = static_cast<float>(static_cast<int>((packed >> 4u) & 0xfu) - 8) * sc;
    float w2 = static_cast<float>(static_cast<int>((packed >> 8u) & 0xfu) - 8) * sc;
    float w3 = static_cast<float>(static_cast<int>((packed >> 12u) & 0xfu) - 8) * sc;
    return fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc))));
}

TESSERA_FN uint2 smlp_load_u8x8(const u8* q, bool safe_word) {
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

TESSERA_FN float smlp_dot8_mxfp8(
    float acc,
    const u8* gp,
    u32 elem_oct,
    float4 x0,
    float4 x1,
    bool safe_word) {
    u32 eb = __ldg(gp);
    float sc = __uint_as_float(eb == 0u ? 0x00400000u : (eb << 23u));
    uint2 q = smlp_load_u8x8(gp + 1u + (elem_oct << 3u), safe_word);
    float4 w0 = prim::from_e4m3x4(q.x);
    float4 w1 = prim::from_e4m3x4(q.y);
    acc = fmaf(w0.x * sc, x0.x,
               fmaf(w0.y * sc, x0.y,
                    fmaf(w0.z * sc, x0.z, fmaf(w0.w * sc, x0.w, acc))));
    return fmaf(w1.x * sc, x1.x,
                fmaf(w1.y * sc, x1.y,
                     fmaf(w1.z * sc, x1.z, fmaf(w1.w * sc, x1.w, acc))));
}

TESSERA_FN float smlp_dot8_int4(
    float acc,
    const u8* gp,
    u32 elem_oct,
    float4 x0,
    float4 x1) {
    float sc = prim::from_fp16(__ldg(reinterpret_cast<const u16*>(gp)));
    u32 n0 = __ldg(reinterpret_cast<const u16*>(gp + 2u + (elem_oct << 2u)));
    u32 n1 = __ldg(reinterpret_cast<const u16*>(gp + 4u + (elem_oct << 2u)));
    acc = smlp_dot4_nibbles(acc, n0, sc, x0);
    return smlp_dot4_nibbles(acc, n1, sc, x1);
}

template <bool DUAL>
TESSERA_FN void smlp_finish(
    float acc0,
    float acc1,
    const float* scale,
    const float* residual,
    float* out,
    u32 row,
    u32 lane,
    u32 has_res) {
    float s0 = smlp_warp_sum(acc0);
    if constexpr (DUAL) {
        float s1 = smlp_warp_sum(acc1);
        if (lane == 0u) out[row] = smlp_silu(s0) * s1;
    } else if (lane == 0u) {
        float val = s0 * __ldg(scale);
        out[row] = has_res != 0u ? (val + residual[row]) : val;
    }
}

template <bool DUAL>
TESSERA_FN void smlp_bf16_gemv(
    const float* __restrict__ x,
    const u16* __restrict__ w0,
    const u16* __restrict__ w1,
    const float* __restrict__ scale,
    const float* __restrict__ residual,
    float* __restrict__ out,
    u32 n,
    u32 k,
    u32 has_res) {
    u32 row = blockIdx.x * SMLP_WARPS + (threadIdx.x >> 5u);
    if (row >= n) return;
    u32 lane = threadIdx.x & 31u;
    u64 row_off = u64(row) * u64(k);
    const u16* r0 = w0 + row_off;
    const u16* r1 = DUAL ? (w1 + row_off) : nullptr;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    u32 i = 0u;
    for (; k - i >= 256u; i += 256u) {
        u32 col = i + (lane << 3u);
        float4 x0 = __ldg(reinterpret_cast<const float4*>(x + col));
        float4 x1 = __ldg(reinterpret_cast<const float4*>(x + col + 4u));
        acc0 = smlp_dot8_bf16(acc0, __ldg(reinterpret_cast<const uint4*>(r0 + col)), x0, x1);
        if constexpr (DUAL) {
            acc1 = smlp_dot8_bf16(acc1, __ldg(reinterpret_cast<const uint4*>(r1 + col)), x0, x1);
        }
    }
    if (k - i >= 128u) {
        u32 col = i + (lane << 2u);
        float4 xv = __ldg(reinterpret_cast<const float4*>(x + col));
        acc0 = smlp_dot4_bf16(acc0, __ldg(reinterpret_cast<const uint2*>(r0 + col)), xv);
        if constexpr (DUAL) {
            acc1 = smlp_dot4_bf16(acc1, __ldg(reinterpret_cast<const uint2*>(r1 + col)), xv);
        }
        i += 128u;
    }
    for (; i < k; i += 32u) {
        u32 col = i + lane;
        float xv = __ldg(x + col);
        acc0 = fmaf(prim::from_bf16(__ldg(r0 + col)), xv, acc0);
        if constexpr (DUAL) {
            acc1 = fmaf(prim::from_bf16(__ldg(r1 + col)), xv, acc1);
        }
    }
    smlp_finish<DUAL>(acc0, acc1, scale, residual, out, row, lane, has_res);
}

template <bool INT4, bool DUAL>
TESSERA_FN void smlp_group_gemv(
    const float* __restrict__ x,
    const u8* __restrict__ w0,
    const u8* __restrict__ w1,
    const float* __restrict__ scale,
    const float* __restrict__ residual,
    float* __restrict__ out,
    u32 n,
    u32 k,
    u32 has_res) {
    u32 row = blockIdx.x * SMLP_WARPS + (threadIdx.x >> 5u);
    if (row >= n) return;
    u32 lane = threadIdx.x & 31u;
    u32 total_groups = k >> 5u;
    constexpr u64 GRP_BYTES = INT4 ? 18ull : 33ull;
    u64 row_bytes = u64(total_groups) * GRP_BYTES;
    const u8* r0 = w0 + u64(row) * row_bytes;
    const u8* r1 = DUAL ? (w1 + u64(row) * row_bytes) : nullptr;
    u32 grp_in_step = lane >> 2u;
    u32 elem_oct = lane & 3u;
    bool not_last_row = (row + 1u) < n;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (u32 g_base = 0u; g_base < total_groups; g_base += 8u) {
        u32 g = g_base + grp_in_step;
        if (g < total_groups) {
            u32 x_off = (g << 5u) + (elem_oct << 3u);
            float4 x0 = __ldg(reinterpret_cast<const float4*>(x + x_off));
            float4 x1 = __ldg(reinterpret_cast<const float4*>(x + x_off + 4u));
            u64 g_off = u64(g) * GRP_BYTES;
            bool safe_word = not_last_row || (g + 1u < total_groups) || (elem_oct < 3u);
            if constexpr (INT4) {
                acc0 = smlp_dot8_int4(acc0, r0 + g_off, elem_oct, x0, x1);
                if constexpr (DUAL) {
                    acc1 = smlp_dot8_int4(acc1, r1 + g_off, elem_oct, x0, x1);
                }
            } else {
                acc0 = smlp_dot8_mxfp8(acc0, r0 + g_off, elem_oct, x0, x1, safe_word);
                if constexpr (DUAL) {
                    acc1 = smlp_dot8_mxfp8(acc1, r1 + g_off, elem_oct, x0, x1, safe_word);
                }
            }
        }
    }
    smlp_finish<DUAL>(acc0, acc1, scale, residual, out, row, lane, has_res);
}

}  // namespace

extern "C" __global__ __launch_bounds__(SMLP_THREADS, SMLP_MIN_GROUPS) void smlp_swiglu_bf16(
    const float* x, const u16* w_gate, const u16* w_up, float* out, u32 n, u32 k) {
    smlp_bf16_gemv<true>(x, w_gate, w_up, nullptr, nullptr, out, n, k, 0u);
}

extern "C" __global__ __launch_bounds__(SMLP_THREADS, SMLP_MIN_GROUPS) void smlp_swiglu_mxfp8(
    const float* x, const u8* w_gate, const u8* w_up, float* out, u32 n, u32 k) {
    smlp_group_gemv<false, true>(x, w_gate, w_up, nullptr, nullptr, out, n, k, 0u);
}

extern "C" __global__ __launch_bounds__(SMLP_THREADS, SMLP_MIN_GROUPS) void smlp_swiglu_int4(
    const float* x, const u8* w_gate, const u8* w_up, float* out, u32 n, u32 k) {
    smlp_group_gemv<true, true>(x, w_gate, w_up, nullptr, nullptr, out, n, k, 0u);
}

extern "C" __global__ __launch_bounds__(SMLP_THREADS, SMLP_MIN_GROUPS) void smlp_down_bf16(
    const float* x, const u16* w, const float* scale, const float* residual,
    float* out, u32 n, u32 k, u32 has_res) {
    smlp_bf16_gemv<false>(x, w, nullptr, scale, residual, out, n, k, has_res);
}

extern "C" __global__ __launch_bounds__(SMLP_THREADS, SMLP_MIN_GROUPS) void smlp_down_mxfp8(
    const float* x, const u8* w, const float* scale, const float* residual,
    float* out, u32 n, u32 k, u32 has_res) {
    smlp_group_gemv<false, false>(x, w, nullptr, scale, residual, out, n, k, has_res);
}

extern "C" __global__ __launch_bounds__(SMLP_THREADS, SMLP_MIN_GROUPS) void smlp_down_int4(
    const float* x, const u8* w, const float* scale, const float* residual,
    float* out, u32 n, u32 k, u32 has_res) {
    smlp_group_gemv<true, false>(x, w, nullptr, scale, residual, out, n, k, has_res);
}

#endif
