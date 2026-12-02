// Single-row fused CUDA causal conv with SiLU and RMS.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_CUDA)

namespace {

constexpr u32 WARP_SZ = 32u;

TESSERA_FN float4 zero4() {
    return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
}

TESSERA_FN float4 ld_f4(const float* p) {
    return *reinterpret_cast<const float4*>(p);
}

TESSERA_FN void st_f4(float* p, float4 v) {
    *reinterpret_cast<float4*>(p) = v;
}

TESSERA_FN float dot4_bf16_u2(u32 lo_pair, u32 hi_pair, float h0, float h1, float h2, float cur) {
    float t0 = __uint_as_float(lo_pair << 16u);
    float t1 = __uint_as_float(lo_pair & 0xffff0000u);
    float t2 = __uint_as_float(hi_pair << 16u);
    float t3 = __uint_as_float(hi_pair & 0xffff0000u);
    return fmaf(cur, t3, fmaf(h2, t2, fmaf(h1, t1, h0 * t0)));
}

template <bool W_BF16>
TESSERA_FN float load_tap(const u8* w, u64 idx) {
    if constexpr (W_BF16) {
        return prim::from_bf16(reinterpret_cast<const u16*>(w)[idx]);
    }
    return reinterpret_cast<const float*>(w)[idx];
}

TESSERA_FN float apply_silu(float v) {
    return v / (1.0f + expf(-v));
}

template <bool POST_RMS>
TESSERA_FN float4 finish_post(float4 sum, float eps, float scale, u32 rms_dim) {
    float4 y = make_float4(
        apply_silu(sum.x), apply_silu(sum.y), apply_silu(sum.z), apply_silu(sum.w));
    if constexpr (!POST_RMS) {
        return y;
    }
    float ss = fmaf(y.x, y.x, fmaf(y.y, y.y, fmaf(y.z, y.z, y.w * y.w)));
    for (u32 off = rms_dim >> 3u; off > 0u; off >>= 1u) {
        ss += __shfl_xor_sync(0xFFFFFFFFu, ss, int(off));
    }
    float inv = rsqrtf(ss / float(rms_dim) + eps);
    return make_float4(
        __fmul_rn(__fmul_rn(y.x, inv), scale),
        __fmul_rn(__fmul_rn(y.y, inv), scale),
        __fmul_rn(__fmul_rn(y.z, inv), scale),
        __fmul_rn(__fmul_rn(y.w, inv), scale));
}

// Shifts kept conv history for one decoded row.
TESSERA_FN void shift_history(
    const float* state, float* keep, u64 base, u32 width, u32 hist, u32 pos, float4 cur) {
    for (u32 k = 0u; k + 1u < hist; k++) {
        float4 hv = (pos == 0u) ? zero4() : ld_f4(state + base + u64(k + 1u) * width);
        st_f4(keep + base + u64(k) * width, hv);
    }
    st_f4(keep + base + u64(hist - 1u) * width, cur);
}

// Single-row zero-smem decode kernel launching only active channel CTAs.
template <bool W_BF16, bool POST_RMS>
TESSERA_FN void row1_fused_impl(
    const float* __restrict__ x, const u8* __restrict__ w, const u32* __restrict__ slots,
    const u32* __restrict__ positions, const float* state, float* __restrict__ out, float* keep,
    float eps, float scale, u32 rows, u32 seqs, u32 width, u32 taps, u32 dilation, u32 rms_dim) {
    if (rows == 0u) return;
    u32 s = slots[0];
    if (s >= seqs) return;
    u32 c = (blockIdx.x * WARP_SZ + threadIdx.x) << 2u;
    if (c >= width) return;
    u32 pos = positions[0];
    u32 hist = (taps - 1u) * dilation;
    u64 base = (u64(s) * hist) * width + c;
    float4 cur = ld_f4(x + c);

    float4 sum = zero4();
    if (taps == 4u) {
        float4 h0 = zero4(), h1 = zero4(), h2 = zero4();
        if (pos != 0u) {
            u64 stride = u64(dilation) * width;
            h0 = ld_f4(state + base);
            h1 = ld_f4(state + base + stride);
            h2 = ld_f4(state + base + 2ull * stride);
        }
        if constexpr (W_BF16) {
            const uint4* wp = reinterpret_cast<const uint4*>(w + (u64(c) << 3u));
            uint4 q0 = wp[0];
            uint4 q1 = wp[1];
            sum = make_float4(
                dot4_bf16_u2(q0.x, q0.y, h0.x, h1.x, h2.x, cur.x),
                dot4_bf16_u2(q0.z, q0.w, h0.y, h1.y, h2.y, cur.y),
                dot4_bf16_u2(q1.x, q1.y, h0.z, h1.z, h2.z, cur.z),
                dot4_bf16_u2(q1.z, q1.w, h0.w, h1.w, h2.w, cur.w));
        } else {
            const float4* wp = reinterpret_cast<const float4*>(w) + c;
            float4 t0 = wp[0], t1 = wp[1], t2 = wp[2], t3 = wp[3];
            sum = make_float4(
                fmaf(cur.x, t0.w, fmaf(h2.x, t0.z, fmaf(h1.x, t0.y, h0.x * t0.x))),
                fmaf(cur.y, t1.w, fmaf(h2.y, t1.z, fmaf(h1.y, t1.y, h0.y * t1.x))),
                fmaf(cur.z, t2.w, fmaf(h2.z, t2.z, fmaf(h1.z, t2.y, h0.z * t2.x))),
                fmaf(cur.w, t3.w, fmaf(h2.w, t3.z, fmaf(h1.w, t3.y, h0.w * t3.x))));
        }
        st_f4(out + c, finish_post<POST_RMS>(sum, eps, scale, rms_dim));
        if (dilation == 1u) {
            st_f4(keep + base, h1);
            st_f4(keep + base + width, h2);
            st_f4(keep + base + 2ull * width, cur);
        } else {
            shift_history(state, keep, base, width, hist, pos, cur);
        }
        return;
    }

    if (pos != 0u) {
        for (u32 j = 0u; j + 1u < taps; j++) {
            float4 hv = ld_f4(state + base + u64(j * dilation) * width);
            sum.x = fmaf(hv.x, load_tap<W_BF16>(w, u64(c + 0u) * taps + j), sum.x);
            sum.y = fmaf(hv.y, load_tap<W_BF16>(w, u64(c + 1u) * taps + j), sum.y);
            sum.z = fmaf(hv.z, load_tap<W_BF16>(w, u64(c + 2u) * taps + j), sum.z);
            sum.w = fmaf(hv.w, load_tap<W_BF16>(w, u64(c + 3u) * taps + j), sum.w);
        }
    }
    u32 last_tap = taps - 1u;
    sum.x = fmaf(cur.x, load_tap<W_BF16>(w, u64(c + 0u) * taps + last_tap), sum.x);
    sum.y = fmaf(cur.y, load_tap<W_BF16>(w, u64(c + 1u) * taps + last_tap), sum.y);
    sum.z = fmaf(cur.z, load_tap<W_BF16>(w, u64(c + 2u) * taps + last_tap), sum.z);
    sum.w = fmaf(cur.w, load_tap<W_BF16>(w, u64(c + 3u) * taps + last_tap), sum.w);
    st_f4(out + c, finish_post<POST_RMS>(sum, eps, scale, rms_dim));
    shift_history(state, keep, base, width, hist, pos, cur);
}

}  // namespace

extern "C" __global__ __launch_bounds__(32, 8) void cf_row1_commit(
    const float* __restrict__ x, const u32* __restrict__ slots, const u32* __restrict__ positions,
    const float* state, float* keep, u32 rows, u32 seqs, u32 width, u32 hist) {
    if (rows == 0u) return;
    u32 s = slots[0];
    if (s >= seqs) return;
    u32 c = (blockIdx.x * WARP_SZ + threadIdx.x) << 2u;
    if (c >= width) return;
    u32 pos = positions[0];
    u64 base = (u64(s) * hist) * width + c;
    shift_history(state, keep, base, width, hist, pos, ld_f4(x + c));
}

#define CF_ROW1_ENTRY(NAME, W_BF16, POST_RMS)                                                      \
extern "C" __global__ __launch_bounds__(32, 8) void NAME(                                          \
    const float* __restrict__ x, const u8* __restrict__ w, const u32* __restrict__ slots,          \
    const u32* __restrict__ positions, const float* state, float* __restrict__ out, float* keep,   \
    float eps, float scale, u32 rows, u32 seqs, u32 width, u32 taps, u32 dilation, u32 rms_dim) {  \
    row1_fused_impl<W_BF16, POST_RMS>(                                                             \
        x, w, slots, positions, state, out, keep, eps, scale, rows, seqs, width, taps, dilation,   \
        rms_dim);                                                                                  \
}

CF_ROW1_ENTRY(cf_row1_silu_f32, false, false)
CF_ROW1_ENTRY(cf_row1_silu_bf16, true, false)
CF_ROW1_ENTRY(cf_row1_rms_f32, false, true)
CF_ROW1_ENTRY(cf_row1_rms_bf16, true, true)

#endif
