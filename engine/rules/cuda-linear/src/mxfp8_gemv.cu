#include <tessera/1/core>
#include <tessera/1/mma>

#if defined(TESSERA_CUDA)

using namespace tessera;

namespace {

TESSERA_FN float mxg_warp_sum(float v) {
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
}

TESSERA_FN u64 mxg_evict_pol() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u64 pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}

template <int LOAD_HINT>
TESSERA_FN uint4 mxg_ld4(const void* p, u64 pol) {
    if constexpr (LOAD_HINT == 1) {
        (void)pol;
        uint4 v;
        asm("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
            : "l"(p));
        return v;
    } else if constexpr (LOAD_HINT == 2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        uint4 v;
        asm("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
            : "l"(p), "l"(pol));
        return v;
#else
        (void)pol;
        u32 d[4];
        mma::ld_nc_v4(static_cast<const u8*>(p), d);
        return make_uint4(d[0], d[1], d[2], d[3]);
#endif
    } else {
        (void)pol;
        u32 d[4];
        mma::ld_nc_v4(static_cast<const u8*>(p), d);
        return make_uint4(d[0], d[1], d[2], d[3]);
    }
}

TESSERA_FN float mxg_dot4(float2 w0, float2 w1, float4 x, float init) {
    return fmaf(w0.x, x.x, fmaf(w0.y, x.y, fmaf(w1.x, x.z, fmaf(w1.y, x.w, init))));
}

// 8 elements/lane (256 elements per step).
template <u32 STEPS, u32 UNROLL = STEPS>
TESSERA_FN float mxg_accum8_l1(float acc, const u32* sm_u32, const u8* sm_u8,
                               const mma::x_t* __restrict__ x_ch, u32 lane) {
    u32 b_off = (lane >> 2) * 33u;
    u32 q_off = b_off + 1u + ((lane & 3u) << 3);
    u32 w_idx = q_off >> 2;
    u32 sh = (q_off & 3u) << 3;
    const mma::x_t* xp = x_ch + (lane << 3);

#pragma unroll UNROLL
    for (u32 step = 0u; step < STEPS; step++) {
        u32 eb = sm_u8[b_off + step * 264u];
        float sc = __uint_as_float(eb == 0u ? 0x00400000u : (eb << 23));
        u32 wi = w_idx + step * 66u;
        u32 q0 = sm_u32[wi];
        u32 q1 = sm_u32[wi + 1u];
        if (sh != 0u) {
            u32 q2 = sm_u32[wi + 2u];
            q0 = __funnelshift_rc(q0, q1, sh);
            q1 = __funnelshift_rc(q1, q2, sh);
        }
        float2 wa0 = mma::e4m3x2_to_f32x2(q0);
        float2 wa1 = mma::e4m3x2_to_f32x2(q0 >> 16u);
        float2 wb0 = mma::e4m3x2_to_f32x2(q1);
        float2 wb1 = mma::e4m3x2_to_f32x2(q1 >> 16u);
        const mma::x_t* xs = xp + (step << 8);
#if defined(X_BF16)
        uint4 h = *reinterpret_cast<const uint4*>(xs);
        float4 xa = make_float4(__uint_as_float(h.x << 16u), __uint_as_float(h.x & 0xFFFF0000u),
                                __uint_as_float(h.y << 16u), __uint_as_float(h.y & 0xFFFF0000u));
        float4 xb = make_float4(__uint_as_float(h.z << 16u), __uint_as_float(h.z & 0xFFFF0000u),
                                __uint_as_float(h.w << 16u), __uint_as_float(h.w & 0xFFFF0000u));
#else
        float4 xa = *reinterpret_cast<const float4*>(xs);
        float4 xb = *reinterpret_cast<const float4*>(xs + 4);
#endif
        float d = mxg_dot4(wb0, wb1, xb, mxg_dot4(wa0, wa1, xa, 0.0f));
        acc = fmaf(sc, d, acc);
    }
    return acc;
}

#if !defined(GEMV_MXFP8_PLAIN) && !defined(GEMV_MXFP8_NO_T256)
// Cold tail for odd 256-elem multiples (k % 512 == 256).
TESSERA_FN float mxg_tail256(float acc, const mma::x_t* __restrict__ x, const u8* __restrict__ w,
                             u32 row, u32 k, u32 lane) {
    u32 base = k & ~256u;
    const u8* blk =
        w + (u64(row) * u64(k >> 5) + u64(base >> 5) + u64(lane >> 2)) * 33ull;
    float sc = __uint_as_float(blk[0] == 0u ? 0x00400000u : (u32(blk[0]) << 23));
    const u8* qp = blk + 1u + ((lane & 3u) << 3);
    u64 col = u64(base) + u64(lane << 3);
#pragma unroll 1
    for (u32 i = 0u; i < 8u; i++) {
        acc = fmaf(mma::e4m3_to_f32(qp[i]) * sc, mma::load_e(x, col + u64(i)), acc);
    }
    return acc;
}
#endif

TESSERA_FN float mxg_round_mid(float v) {
#if defined(MID_BF16)
    return __uint_as_float(u32(mma::f32_to_bf16(v)) << 16u);
#else
    return v;
#endif
}

TESSERA_FN float mxg_act(float v, u32 mode, float a, float b, const float* __restrict__ other,
                         u32 row) {
#if defined(GEMV_MXFP8_PLAIN)
    (void)mode;
    (void)a;
    (void)b;
    (void)other;
    (void)row;
    return v;
#else
    switch (mode) {
        case 1u: {
            float z = a * v;
            return z / (1.0f + expf(-z));
        }
        case 2u: return b / (1.0f + expf(-(a * v)));
        case 3u: return tanhf(a * v);
        case 4u: return (1.0f / (1.0f + expf(-v))) * other[row];
        case 5u: return tanhf(v) * other[row];
        case 6u: {
            float r = fmaxf(mxg_round_mid(v), 0.0f);
            return r * r;
        }
        default: return v;
    }
#endif
}

// Accumulates strided 512-elem weight chunks for one output row.
template <u32 STRIDE, bool PREFETCH, int LOAD_HINT, u32 UNROLL>
TESSERA_FN float mxg_row_accum(u32* sm_u32, const mma::x_t* __restrict__ x,
                               const u8* __restrict__ w, u32 row, u32 k, u32 start_ch, u32 lane,
                               bool do_t256) {
    u32 chunks = k >> 9;
    u64 row_off = u64(row) * (u64(k >> 5) * 33ull);
    bool align16 = (row_off & 15ull) == 0ull;
    const u8* w0_a = w + (align16 ? row_off : (row_off - 8ull));
    u32* sm_m_u32 = align16 ? sm_u32 : (sm_u32 + 2u);
    const u8* sm_m_u8 = reinterpret_cast<const u8*>(sm_m_u32);
    u32 tail_lanes = align16 ? 1u : 2u;
    u64 pol = (LOAD_HINT == 2) ? mxg_evict_pol() : 0ull;

    float acc = 0.0f;
    if constexpr (PREFETCH) {
        uint4 cur0, cur1;
        auto fetch = [&](u32 ch) {
            const u8* p = w0_a + u64(ch) * 528ull;
            cur0 = mxg_ld4<LOAD_HINT>(p + (lane << 4), pol);
            if (lane < tail_lanes) cur1 = mxg_ld4<LOAD_HINT>(p + 512u + (lane << 4), pol);
        };
        if (start_ch < chunks) fetch(start_ch);
        for (u32 ch = start_ch; ch < chunks; ch += STRIDE) {
            *reinterpret_cast<uint4*>(sm_u32 + (lane << 2)) = cur0;
            if (lane < tail_lanes) *reinterpret_cast<uint4*>(sm_u32 + 128u + (lane << 2)) = cur1;
            __syncwarp();
            if (ch + STRIDE < chunks) fetch(ch + STRIDE);
            acc = mxg_accum8_l1<2u, UNROLL>(acc, sm_m_u32, sm_m_u8, x + (u64(ch) << 9), lane);
            __syncwarp();
        }
    } else {
        for (u32 ch = start_ch; ch < chunks; ch += STRIDE) {
            const u8* p = w0_a + u64(ch) * 528ull;
            *reinterpret_cast<uint4*>(sm_u32 + (lane << 2)) =
                mxg_ld4<LOAD_HINT>(p + (lane << 4), pol);
            if (lane < tail_lanes) {
                *reinterpret_cast<uint4*>(sm_u32 + 128u + (lane << 2)) =
                    mxg_ld4<LOAD_HINT>(p + 512u + (lane << 4), pol);
            }
            __syncwarp();
            acc = mxg_accum8_l1<2u, UNROLL>(acc, sm_m_u32, sm_m_u8, x + (u64(ch) << 9), lane);
            __syncwarp();
        }
    }
#if defined(GEMV_MXFP8_PLAIN) || defined(GEMV_MXFP8_NO_T256)
    (void)do_t256;
#else
    if (do_t256 && (k & 256u) != 0u) acc = mxg_tail256(acc, x, w, row, k, lane);
#endif
    return acc;
}

#if !defined(GEMV_MXFP8_NARROW_LOAD)
#define GEMV_MXFP8_NARROW_LOAD 2
#endif

template <u32 W_WARPS, bool PREFETCH>
TESSERA_FN void mxg_narrow_run(const mma::x_t* __restrict__ x, const u8* __restrict__ w,
                               const float* __restrict__ other, mma::y_t* __restrict__ out, u32 n,
                               u32 k, u32 mode, float a, float b) {
    __shared__ __align__(16) u32 sm_buf[W_WARPS][136];
    __shared__ float part[W_WARPS];
    u32 row = blockIdx.x;
    if (row >= n) return;
    u32 warp = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    float acc = mxg_row_accum<W_WARPS, PREFETCH, GEMV_MXFP8_NARROW_LOAD, 2u>(
        sm_buf[warp], x, w, row, k, warp, lane, warp == 0u);
    float ws = mxg_warp_sum(acc);
    if (lane == 0u) part[warp] = ws;
    prim::block_sync();
    if (threadIdx.x == 0u) {
        float s = 0.0f;
#pragma unroll
        for (u32 wi = 0u; wi < W_WARPS; wi++) s += part[wi];
        mma::store_y(out, row, mxg_act(s, mode, a, b, other, row));
    }
}

}  // namespace

// Narrow 1-row/CTA 4-warp K-split MXFP8 decode GEMV.
#define GEMV_MXFP8_NARROW4_THREADS 128
#if !defined(GEMV_MXFP8_NARROW_BLK)
#define GEMV_MXFP8_NARROW_BLK 8
#endif
extern "C" __global__ __launch_bounds__(GEMV_MXFP8_NARROW4_THREADS, GEMV_MXFP8_NARROW_BLK) void
tessera_gemv_mxfp8_narrow(const mma::x_t* __restrict__ x, const u8* __restrict__ w,
                          const float* __restrict__ other, mma::y_t* __restrict__ out, u32 n, u32 k,
                          u32 mode, float a, float b) {
    mxg_narrow_run<4u, true>(x, w, other, out, n, k, mode, a, b);
}

// Narrow 1-row/CTA 8-warp K-split MXFP8 decode GEMV (k >= 4096).
#define GEMV_MXFP8_NARROW8_THREADS 256
#if !defined(GEMV_MXFP8_NARROW8_BLK)
#define GEMV_MXFP8_NARROW8_BLK 4
#endif
extern "C" __global__ __launch_bounds__(GEMV_MXFP8_NARROW8_THREADS, GEMV_MXFP8_NARROW8_BLK) void
tessera_gemv_mxfp8_narrow8(const mma::x_t* __restrict__ x, const u8* __restrict__ w,
                           const float* __restrict__ other, mma::y_t* __restrict__ out, u32 n,
                           u32 k, u32 mode, float a, float b) {
    mxg_narrow_run<8u, true>(x, w, other, out, n, k, mode, a, b);
}

// Narrow 1-row/CTA 16-warp K-split MXFP8 decode GEMV (k >= 8192).
#define GEMV_MXFP8_NARROW16_THREADS 512
#if !defined(GEMV_MXFP8_NARROW16_BLK)
#define GEMV_MXFP8_NARROW16_BLK 2
#endif
extern "C" __global__ __launch_bounds__(GEMV_MXFP8_NARROW16_THREADS, GEMV_MXFP8_NARROW16_BLK) void
tessera_gemv_mxfp8_narrow16(const mma::x_t* __restrict__ x, const u8* __restrict__ w,
                            const float* __restrict__ other, mma::y_t* __restrict__ out, u32 n,
                            u32 k, u32 mode, float a, float b) {
    mxg_narrow_run<16u, false>(x, w, other, out, n, k, mode, a, b);
}

// 8-warp direct-L1 MXFP8 decode GEMV with fused ReLU^2.
#define GEMV_MXFP8_RELU2_THREADS 256
#if !defined(GEMV_MXFP8_RELU2_BLK)
#define GEMV_MXFP8_RELU2_BLK 4
#endif
#if !defined(GEMV_MXFP8_RELU2_LOAD)
#define GEMV_MXFP8_RELU2_LOAD 2
#endif
#if !defined(GEMV_MXFP8_RELU2_UNROLL)
#define GEMV_MXFP8_RELU2_UNROLL 2
#endif
extern "C" __global__ __launch_bounds__(GEMV_MXFP8_RELU2_THREADS, GEMV_MXFP8_RELU2_BLK) void
tessera_gemv_mxfp8_relu2(const mma::x_t* __restrict__ x, const u8* __restrict__ w,
                         mma::y_t* __restrict__ out, u32 n, u32 k) {
    __shared__ __align__(16) u32 sm_buf[8][136];
    u32 warp = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 row0 = blockIdx.x * 8u + warp;
    if (row0 >= n) return;
    constexpr u32 UNROLL = (GEMV_MXFP8_RELU2_UNROLL < 2) ? 1u : 2u;
    float acc = mxg_row_accum<1u, true, GEMV_MXFP8_RELU2_LOAD, UNROLL>(
        sm_buf[warp], x, w, row0, k, 0u, lane, true);
    float s0 = mxg_warp_sum(acc);
    if (lane == 0u) {
        float r = fmaxf(mxg_round_mid(s0), 0.0f);
        mma::store_y(out, row0, r * r);
    }
}

#endif
