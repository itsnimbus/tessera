// Fused CUDA PleBlock pre-conv kernel (HC=4, D=2560, PLE_DIM=16).
#include <tessera/1/core>
#include <tessera/1/mma>

using namespace tessera;

#ifndef PLE_PRE_THREADS
#define PLE_PRE_THREADS 256
#endif
#ifndef PLE_PRE_MIN_GROUPS
#define PLE_PRE_MIN_GROUPS 2
#endif

#if defined(TESSERA_CUDA)

namespace {

static __device__ __forceinline__ float ple_load_f(const void* p, u64 idx, bool is_bf16) {
    if (is_bf16) {
        return __uint_as_float(u32(reinterpret_cast<const u16*>(p)[idx]) << 16u);
    }
    return reinterpret_cast<const float*>(p)[idx];
}

static __device__ __forceinline__ void ple_store_f(void* p, u64 idx, float v, bool is_bf16) {
    if (is_bf16) {
        reinterpret_cast<u16*>(p)[idx] = mma::f32_to_bf16(v);
    } else {
        reinterpret_cast<float*>(p)[idx] = v;
    }
}

static __device__ __forceinline__ float ple_maybe_bf16(float v, u32 mid, u32 mask) {
    return (mid & mask) ? prim::round_bf16(v) : v;
}

static __device__ __forceinline__ float ple_signed_sqrt(float v) {
    if (v > 0.0f) return sqrtf(fmaxf(v, 1e-6f));
    if (v < 0.0f) return -sqrtf(fmaxf(-v, 1e-6f));
    return 0.0f;
}

static __device__ __forceinline__ float ple_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

static __device__ __forceinline__ float ple_warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

static __device__ __forceinline__ float ple_dot16_bf16(
    const float p[16], const u16* __restrict__ wrow) {
    const uint4* w4 = reinterpret_cast<const uint4*>(wrow);
    uint4 lo = w4[0];
    uint4 hi = w4[1];
    float acc = 0.0f;
    acc = fmaf(p[0],  __uint_as_float(lo.x << 16u),        acc);
    acc = fmaf(p[1],  __uint_as_float(lo.x & 0xffff0000u), acc);
    acc = fmaf(p[2],  __uint_as_float(lo.y << 16u),        acc);
    acc = fmaf(p[3],  __uint_as_float(lo.y & 0xffff0000u), acc);
    acc = fmaf(p[4],  __uint_as_float(lo.z << 16u),        acc);
    acc = fmaf(p[5],  __uint_as_float(lo.z & 0xffff0000u), acc);
    acc = fmaf(p[6],  __uint_as_float(lo.w << 16u),        acc);
    acc = fmaf(p[7],  __uint_as_float(lo.w & 0xffff0000u), acc);
    acc = fmaf(p[8],  __uint_as_float(hi.x << 16u),        acc);
    acc = fmaf(p[9],  __uint_as_float(hi.x & 0xffff0000u), acc);
    acc = fmaf(p[10], __uint_as_float(hi.y << 16u),        acc);
    acc = fmaf(p[11], __uint_as_float(hi.y & 0xffff0000u), acc);
    acc = fmaf(p[12], __uint_as_float(hi.z << 16u),        acc);
    acc = fmaf(p[13], __uint_as_float(hi.z & 0xffff0000u), acc);
    acc = fmaf(p[14], __uint_as_float(hi.w << 16u),        acc);
    acc = fmaf(p[15], __uint_as_float(hi.w & 0xffff0000u), acc);
    return acc;
}

static __device__ __forceinline__ float ple_block_sum(float v, float* s_red, u32 lane, u32 wid) {
    constexpr u32 NWARPS = PLE_PRE_THREADS / 32u;
    v = ple_warp_sum(v);
    if (lane == 0u) s_red[wid] = v;
    prim::block_sync();
    if (wid == 0u) {
        float x = (lane < NWARPS) ? s_red[lane] : 0.0f;
        x = ple_warp_sum(x);
        if (lane == 0u) s_red[0] = x;
    }
    prim::block_sync();
    float out = s_red[0];
    prim::block_sync();
    return out;
}

static __device__ __forceinline__ float ple_block_max(float v, float* s_red, u32 lane, u32 wid) {
    constexpr u32 NWARPS = PLE_PRE_THREADS / 32u;
    v = ple_warp_max(v);
    if (lane == 0u) s_red[wid] = v;
    prim::block_sync();
    if (wid == 0u) {
        float x = (lane < NWARPS) ? s_red[lane] : 0.0f;
        x = ple_warp_max(x);
        if (lane == 0u) s_red[0] = x;
    }
    prim::block_sync();
    float out = s_red[0];
    prim::block_sync();
    return out;
}

template <u32 EPT>
static __device__ __forceinline__ float ple_inv_rms_prescaled(
    const float vals[EPT], float eps, float* s_red, u32 lane, u32 wid) {
    constexpr float INV_D = 1.0f / 2560.0f;
    float amax = 0.0f;
#pragma unroll
    for (u32 e = 0u; e < EPT; e++) {
        amax = fmaxf(amax, fabsf(vals[e]));
    }
    float peak = ple_block_max(amax, s_red, lane, wid);
    if (!isfinite(peak) || peak <= 0.0f) {
        return rsqrtf(peak * peak * INV_D + eps);
    }
    float inv_p = 1.0f / peak;
    float sq = 0.0f;
#pragma unroll
    for (u32 e = 0u; e < EPT; e++) {
        float s = vals[e] * inv_p;
        sq = fmaf(s, s, sq);
    }
    float total_sq = ple_block_sum(sq, s_red, lane, wid);
    float eps_s = (eps * inv_p) * inv_p;
    return inv_p * rsqrtf(total_sq * INV_D + eps_s);
}

template <bool FAST_BF16>
static __device__ __forceinline__ void ple_pre_body(
    const void* __restrict__ ple_p,
    const u16* __restrict__ w_key,
    const u16* __restrict__ w_val,
    const void* __restrict__ hyper_p,
    const void* __restrict__ norm_key,
    const void* __restrict__ norm_query,
    const void* __restrict__ norm_conv,
    void* __restrict__ out_gvn_p,
    void* __restrict__ out_gv_p,
    u32 rows,
    float eps,
    float scale,
    u32 flags,
    u32 mid_flags) {
    constexpr u32 D = 2560u;
    constexpr u32 HC = 4u;
    constexpr u32 THREADS = PLE_PRE_THREADS;
    constexpr u32 EPT = D / THREADS; // 10
    constexpr u32 NWARPS = THREADS / 32u;
    constexpr float INV_D = 1.0f / float(D);

    __shared__ float s_red[NWARPS * 2u];
    __shared__ float s_ple[16];

    u32 row = blockIdx.x;
    if (row >= rows) return;

    u32 tid = threadIdx.x;
    u32 lane = tid & 31u;
    u32 wid = tid >> 5u;

    bool ple_bf16 = (flags & 1u) != 0u;
    bool hyp_bf16 = FAST_BF16 || ((flags & 2u) != 0u);
    bool nk_bf16  = (flags & 4u) != 0u;
    bool nq_bf16  = (flags & 8u) != 0u;
    bool nc_bf16  = (flags & 16u) != 0u;
    bool gvn_bf16 = FAST_BF16 || ((flags & 32u) != 0u);
    bool gv_bf16  = FAST_BF16 || ((flags & 64u) != 0u);
    bool ple_mm_bf16 = (flags & 128u) != 0u;

    if (tid < 16u) {
        float pv = ple_load_f(ple_p, u64(row) * 16ull + tid, ple_bf16);
        if (ple_mm_bf16) pv = prim::round_bf16(pv);
        s_ple[tid] = pv;
    }
    prim::block_sync();
    float p[16];
#pragma unroll
    for (u32 i = 0u; i < 16u; i++) p[i] = s_ple[i];

    float val_r[EPT];
#pragma unroll
    for (u32 e = 0u; e < EPT; e++) {
        u32 d = tid + e * THREADS;
        val_r[e] = ple_maybe_bf16(ple_dot16_bf16(p, w_val + u64(d) * 16ull), mid_flags, 1u);
    }

    for (u32 s = 0u; s < HC; s++) {
        u64 s_off = u64(s) * D;
        u64 row_s_off = (u64(row) * HC + s) * D;

        float kr[EPT], hr[EPT];
        float k_sq = 0.0f, h_sq = 0.0f;
#pragma unroll
        for (u32 e = 0u; e < EPT; e++) {
            u32 d = tid + e * THREADS;
            float kv = ple_maybe_bf16(ple_dot16_bf16(p, w_key + (s_off + d) * 16ull), mid_flags, 2u);
            float hv = ple_load_f(hyper_p, row_s_off + d, hyp_bf16);
            kr[e] = kv;
            hr[e] = hv;
            k_sq = fmaf(kv, kv, k_sq);
            h_sq = fmaf(hv, hv, h_sq);
        }

        k_sq = ple_warp_sum(k_sq);
        h_sq = ple_warp_sum(h_sq);
        if (lane == 0u) {
            s_red[wid] = k_sq;
            s_red[NWARPS + wid] = h_sq;
        }
        prim::block_sync();
        if (wid == 0u) {
            float xk = (lane < NWARPS) ? s_red[lane] : 0.0f;
            float xh = (lane < NWARPS) ? s_red[NWARPS + lane] : 0.0f;
            xk = ple_warp_sum(xk);
            xh = ple_warp_sum(xh);
            if (lane == 0u) {
                s_red[0] = xk;
                s_red[NWARPS] = xh;
            }
        }
        prim::block_sync();
        float xk_tot = s_red[0];
        float xh_tot = s_red[NWARPS];
        prim::block_sync();
        float inv_k = isfinite(xk_tot)
            ? rsqrtf(xk_tot * INV_D + eps)
            : ple_inv_rms_prescaled<EPT>(kr, eps, s_red, lane, wid);
        float inv_h = isfinite(xh_tot)
            ? rsqrtf(xh_tot * INV_D + eps)
            : ple_inv_rms_prescaled<EPT>(hr, eps, s_red, lane, wid);

        float dot_acc = 0.0f;
#pragma unroll
        for (u32 e = 0u; e < EPT; e++) {
            u32 d = tid + e * THREADS;
            float kr_r = kr[e] * inv_k;
            float kn = ple_maybe_bf16(
                kr_r + kr_r * ple_load_f(norm_key, s_off + d, nk_bf16), mid_flags, 4u);
            float hr_r = hr[e] * inv_h;
            float qn = ple_maybe_bf16(
                hr_r + hr_r * ple_load_f(norm_query, s_off + d, nq_bf16), mid_flags, 8u);
            float prod = ple_maybe_bf16(kn * qn, mid_flags, 16u);
            dot_acc += prod;
        }
        float xd = ple_block_sum(dot_acc, s_red, lane, wid);
        float mean_v = ple_maybe_bf16(xd * INV_D, mid_flags, 32u);
        float gate = ple_maybe_bf16(
            1.0f / (1.0f + expf(-ple_signed_sqrt(mean_v * scale))), mid_flags, 64u);

        float gv_sq = 0.0f;
#pragma unroll
        for (u32 e = 0u; e < EPT; e++) {
            float gv = gv_bf16 ? prim::round_bf16(val_r[e] * gate) : (val_r[e] * gate);
            kr[e] = gv;
            gv_sq = fmaf(gv, gv, gv_sq);
        }
        float total_gv_sq = ple_block_sum(gv_sq, s_red, lane, wid);
        float inv_gv = isfinite(total_gv_sq)
            ? rsqrtf(total_gv_sq * INV_D + eps)
            : ple_inv_rms_prescaled<EPT>(kr, eps, s_red, lane, wid);

#pragma unroll
        for (u32 e = 0u; e < EPT; e++) {
            u32 d = tid + e * THREADS;
            float gv = kr[e];
            float gv_r = gv * inv_gv;
            float gvn = gv_r + gv_r * ple_load_f(norm_conv, s_off + d, nc_bf16);
            ple_store_f(out_gvn_p, row_s_off + d, gvn, gvn_bf16);
            ple_store_f(out_gv_p,  row_s_off + d, gv,  gv_bf16);
        }
    }
}

} // namespace

extern "C" __global__ __launch_bounds__(PLE_PRE_THREADS, PLE_PRE_MIN_GROUPS) void cuda_ple_pre_f32(
    const void* ple_p, const u16* w_key, const u16* w_val, const void* hyper_p,
    const void* norm_key, const void* norm_query, const void* norm_conv,
    void* out_gvn_p, void* out_gv_p, u32 rows, float eps, float scale, u32 flags, u32 mid_flags) {
    ple_pre_body<false>(
        ple_p, w_key, w_val, hyper_p, norm_key, norm_query, norm_conv,
        out_gvn_p, out_gv_p, rows, eps, scale, flags, mid_flags);
}

extern "C" __global__ __launch_bounds__(PLE_PRE_THREADS, PLE_PRE_MIN_GROUPS) void cuda_ple_pre_bf16(
    const void* ple_p, const u16* w_key, const u16* w_val, const void* hyper_p,
    const void* norm_key, const void* norm_query, const void* norm_conv,
    void* out_gvn_p, void* out_gv_p, u32 rows, float eps, float scale, u32 flags, u32 mid_flags) {
    ple_pre_body<true>(
        ple_p, w_key, w_val, hyper_p, norm_key, norm_query, norm_conv,
        out_gvn_p, out_gv_p, rows, eps, scale, flags, mid_flags);
}

#endif
