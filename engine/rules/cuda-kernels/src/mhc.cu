// Fused 4-stream mHC Sinkhorn and post-mix CUDA kernels.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_CUDA)

namespace {

TESSERA_FN float mhc_load_f(const void* p, u64 idx, u32 is_bf16) {
    if (is_bf16 != 0u) {
        u16 bits = static_cast<const u16*>(p)[idx];
        return __uint_as_float(u32(bits) << 16u);
    }
    return static_cast<const float*>(p)[idx];
}

TESSERA_FN void mhc_store_f(void* p, u64 idx, float v, u32 is_bf16) {
    if (is_bf16 != 0u) {
        u32 bits;
        asm("cvt.rn.bf16x2.f32 %0, %1, %1;" : "=r"(bits) : "f"(v));
        static_cast<u16*>(p)[idx] = u16(bits & 0xFFFFu);
    } else {
        static_cast<float*>(p)[idx] = v;
    }
}

TESSERA_FN float4 mhc_load4(const void* p, u64 idx, u32 is_bf16) {
    if (is_bf16 != 0u) {
        uint2 v = *reinterpret_cast<const uint2*>(static_cast<const u16*>(p) + idx);
        return make_float4(
            __uint_as_float(v.x << 16u),
            __uint_as_float(v.x & 0xFFFF0000u),
            __uint_as_float(v.y << 16u),
            __uint_as_float(v.y & 0xFFFF0000u));
    }
    return *reinterpret_cast<const float4*>(static_cast<const float*>(p) + idx);
}

TESSERA_FN void mhc_store4(void* p, u64 idx, float4 v, u32 is_bf16) {
    if (is_bf16 != 0u) {
        u32 lo, hi;
        asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(lo) : "f"(v.x), "f"(v.y));
        asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(hi) : "f"(v.z), "f"(v.w));
        *reinterpret_cast<uint2*>(static_cast<u16*>(p) + idx) = make_uint2(lo, hi);
    } else {
        *reinterpret_cast<float4*>(static_cast<float*>(p) + idx) = v;
    }
}

}  // namespace

// 16 lanes per row across 8 rows per block.
extern "C" __global__ __launch_bounds__(MHC_SINKHORN_THREADS) void tessera_mhc_sinkhorn(
    const void* src,
    void* dst,
    u32 rows,
    u32 iters,
    float eps,
    u32 in_bf16,
    u32 out_bf16) {
    u32 tid = threadIdx.x;
    u32 row = blockIdx.x * 8u + (tid >> 4u);
    u32 local = tid & 15u;
    u32 r = local >> 2u;
    u32 c = local & 3u;
    u64 base = u64(row) * 16ull;

    float v = (row < rows) ? mhc_load_f(src, base + local, in_bf16) : 0.0f;

    // Row-wise softmax across c = 0..3 (lanes differing in bits 0..1).
    float mx = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1u));
    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2u));
    float e = __expf(v - mx);
    float s = e + __shfl_xor_sync(0xFFFFFFFFu, e, 1u);
    s += __shfl_xor_sync(0xFFFFFFFFu, s, 2u);
    v = (e / s) + eps;

    // Initial column normalization across the four streams.
    float cs = v + __shfl_xor_sync(0xFFFFFFFFu, v, 4u);
    cs += __shfl_xor_sync(0xFFFFFFFFu, cs, 8u);
    v /= (cs + eps);

    // Remaining (iters - 1) pairs of row norm then col norm.
    for (u32 it = 1u; it < iters; it++) {
        float rs = v + __shfl_xor_sync(0xFFFFFFFFu, v, 1u);
        rs += __shfl_xor_sync(0xFFFFFFFFu, rs, 2u);
        v /= (rs + eps);

        float cs2 = v + __shfl_xor_sync(0xFFFFFFFFu, v, 4u);
        cs2 += __shfl_xor_sync(0xFFFFFFFFu, cs2, 8u);
        v /= (cs2 + eps);
    }

    // Store transposed comb^T: dst[row, c, r] = comb[row, r, c].
    if (row < rows) mhc_store_f(dst, base + u64(c * 4u + r), v, out_bf16);
}

// Vectorized over four channels across all four streams.
extern "C" __global__ __launch_bounds__(MHC_MIX_THREADS) void tessera_mhc_post_mix(
    const void* hyper,
    const void* y,
    const void* post,
    const void* comb_t,
    void* out,
    u32 rows,
    u32 dim,
    u32 h_bf16,
    u32 y_bf16,
    u32 p_bf16,
    u32 c_bf16,
    u32 o_bf16) {
    u32 d4_count = dim >> 2u;
    u64 idx = u64(blockIdx.x) * 256ull + u64(threadIdx.x);
    u64 total = u64(rows) * u64(d4_count);
    if (idx >= total) return;
    u32 row = u32(idx / d4_count);
    u32 d4 = u32(idx - u64(row) * d4_count) << 2u;

    u64 y_off = u64(row) * u64(dim) + u64(d4);
    float4 yv = mhc_load4(y, y_off, y_bf16);

    u64 h_base = u64(row) * 4ull * u64(dim) + u64(d4);
    float4 h0 = mhc_load4(hyper, h_base + 0ull * u64(dim), h_bf16);
    float4 h1 = mhc_load4(hyper, h_base + 1ull * u64(dim), h_bf16);
    float4 h2 = mhc_load4(hyper, h_base + 2ull * u64(dim), h_bf16);
    float4 h3 = mhc_load4(hyper, h_base + 3ull * u64(dim), h_bf16);

    u64 p_base = u64(row) * 4ull;
    u64 c_base = u64(row) * 16ull;

    #pragma unroll
    for (u32 i = 0u; i < 4u; i++) {
        float pi = mhc_load_f(post, p_base + i, p_bf16);
        float c0 = mhc_load_f(comb_t, c_base + i * 4u + 0u, c_bf16);
        float c1 = mhc_load_f(comb_t, c_base + i * 4u + 1u, c_bf16);
        float c2 = mhc_load_f(comb_t, c_base + i * 4u + 2u, c_bf16);
        float c3 = mhc_load_f(comb_t, c_base + i * 4u + 3u, c_bf16);
        float4 o;
        o.x = fmaf(pi, yv.x, fmaf(c0, h0.x, fmaf(c1, h1.x, fmaf(c2, h2.x, c3 * h3.x))));
        o.y = fmaf(pi, yv.y, fmaf(c0, h0.y, fmaf(c1, h1.y, fmaf(c2, h2.y, c3 * h3.y))));
        o.z = fmaf(pi, yv.z, fmaf(c0, h0.z, fmaf(c1, h1.z, fmaf(c2, h2.z, c3 * h3.z))));
        o.w = fmaf(pi, yv.w, fmaf(c0, h0.w, fmaf(c1, h1.w, fmaf(c2, h2.w, c3 * h3.w))));
        mhc_store4(out, h_base + u64(i) * u64(dim), o, o_bf16);
    }
}


// Fused mHC projection scale and bias kernel.
extern "C" __global__ __launch_bounds__(MHC_MIX_THREADS) void tessera_mhc_scale_bias(
    const void* proj,
    const void* scale,
    const void* base,
    void* out,
    u32 rows,
    u32 p_bf16,
    u32 s_bf16,
    u32 b_bf16,
    u32 o_bf16) {
    u64 idx = u64(blockIdx.x) * 256ull + u64(threadIdx.x);
    u64 total = u64(rows) * 24ull;
    if (idx >= total) return;
    u32 col = u32(idx % 24ull);
    u32 si = (col < 4u) ? 0u : ((col < 8u) ? 1u : 2u);
    float v = fmaf(
        mhc_load_f(proj, idx, p_bf16),
        mhc_load_f(scale, u64(si), s_bf16),
        mhc_load_f(base, u64(col), b_bf16));
    mhc_store_f(out, idx, v, o_bf16);
}

#endif
