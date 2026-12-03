// High-occupancy direct-FMA MXFP8 thin-decode kernels (M = 1..4).

#include <tessera/1/core>
#include <tessera/1/epilogue>
#include <tessera/1/mma>

#define MXD_WIDE_THREADS 128
#define MXD_WIDE_M1_BLK 8
#define MXD_WIDE_MN_BLK 6
#define MXD_NAR4_THREADS 128
#define MXD_NAR4_BLK 6
#define MXD_NAR8_THREADS 256
#define MXD_NAR8_BLK 3

#if defined(TESSERA_CUDA)

using namespace tessera;

namespace {

TESSERA_FN float mxd_warp_sum(float v) {
    v += __shfl_down_sync(0xFFFFFFFFu, v, 16u);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 8u);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 4u);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 2u);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 1u);
    return v;
}

TESSERA_FN u64 mxd_evict_pol() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u64 pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}

TESSERA_FN uint4 mxd_ld4(const void* p, u64 pol) {
    uint4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(p), "l"(pol));
#else
    (void)pol;
    asm("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(p));
#endif
    return v;
}

#if defined(X_BF16)
TESSERA_FN void mxd_load_x8(const u16* __restrict__ p, float4& a, float4& b) {
    uint4 h = *reinterpret_cast<const uint4*>(p);
    a = make_float4(__uint_as_float(h.x << 16u), __uint_as_float(h.x & 0xFFFF0000u),
                    __uint_as_float(h.y << 16u), __uint_as_float(h.y & 0xFFFF0000u));
    b = make_float4(__uint_as_float(h.z << 16u), __uint_as_float(h.z & 0xFFFF0000u),
                    __uint_as_float(h.w << 16u), __uint_as_float(h.w & 0xFFFF0000u));
}
#endif

TESSERA_FN uint2 mxd_ld_sm2(const u32* s, u32 w, u32 sh) {
    if (sh == 0u) return make_uint2(s[w], s[w + 1u]);
    u32 a = s[w];
    u32 b = s[w + 1u];
    u32 c = s[w + 2u];
    u32 o0, o1;
    asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(o0) : "r"(a), "r"(b), "r"(sh));
    asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(o1) : "r"(b), "r"(c), "r"(sh));
    return make_uint2(o0, o1);
}

// 8 elements/lane (256 elements per step).
template <u32 M, u32 STEPS, u32 UNROLL = STEPS>
TESSERA_FN void mxd_accum8(float acc[M], const u32* sm_u32, const u8* sm_u8,
                           const mma::x_t* __restrict__ x, u64 k_off, u32 k, u32 lane) {
    u32 b_off0 = (lane >> 2) * 33u;
    u32 q_off0 = b_off0 + 1u + ((lane & 3u) << 3);
    u32 w0_idx = q_off0 >> 2;
    u32 sh = (q_off0 & 3u) << 3;
    u64 col0 = k_off + u64(lane << 3);

#pragma unroll UNROLL
    for (u32 step = 0u; step < STEPS; step++) {
        u32 eb = sm_u8[b_off0 + step * 264u];
        float sc = __uint_as_float(eb == 0u ? 0x00400000u : (eb << 23));
        uint2 qw = mxd_ld_sm2(sm_u32, w0_idx + step * 66u, sh);
        u64 col = col0 + u64(step << 8);
#if defined(X_BF16)
        float2 wa0 = mma::e4m3x2_to_f32x2(qw.x);
        float2 wa1 = mma::e4m3x2_to_f32x2(qw.x >> 16u);
        float2 wb0 = mma::e4m3x2_to_f32x2(qw.y);
        float2 wb1 = mma::e4m3x2_to_f32x2(qw.y >> 16u);
#pragma unroll
        for (u32 r = 0u; r < M; r++) {
            float4 xa, xb;
            mxd_load_x8(x + u64(r) * u64(k) + col, xa, xb);
            float d = fmaf(wa0.x, xa.x, fmaf(wa0.y, xa.y, fmaf(wa1.x, xa.z, wa1.y * xa.w)));
            d = fmaf(wb0.x, xb.x, fmaf(wb0.y, xb.y, fmaf(wb1.x, xb.z, fmaf(wb1.y, xb.w, d))));
            acc[r] = fmaf(sc, d, acc[r]);
        }
#else
        float2 wa0 = mma::e4m3x2_to_f32x2(qw.x);
        float2 wa1 = mma::e4m3x2_to_f32x2(qw.x >> 16u);
#pragma unroll
        for (u32 r = 0u; r < M; r++) {
            float4 xa = *reinterpret_cast<const float4*>(x + u64(r) * u64(k) + col);
            float d = fmaf(wa0.x, xa.x, fmaf(wa0.y, xa.y, fmaf(wa1.x, xa.z, wa1.y * xa.w)));
            acc[r] = fmaf(sc, d, acc[r]);
        }
        float2 wb0 = mma::e4m3x2_to_f32x2(qw.y);
        float2 wb1 = mma::e4m3x2_to_f32x2(qw.y >> 16u);
#pragma unroll
        for (u32 r = 0u; r < M; r++) {
            float4 xb = *reinterpret_cast<const float4*>(x + u64(r) * u64(k) + col + 4u);
            float d = fmaf(wb0.x, xb.x, fmaf(wb0.y, xb.y, fmaf(wb1.x, xb.z, wb1.y * xb.w)));
            acc[r] = fmaf(sc, d, acc[r]);
        }
#endif
    }
}

#if !defined(MXD_PLAIN)
// Cold tail for odd 256-elem multiples (k % 512 == 256).
template <u32 M>
TESSERA_FN void mxd_tail256(float acc[M], const mma::x_t* __restrict__ x, const u8* __restrict__ w,
                            u32 row, u32 k, u32 lane) {
    u32 k_base = k & ~256u;
    u64 row_off = u64(row) * (u64(k >> 5) * 33ull);
    const u8* bp = w + row_off + u64(k_base >> 5) * 33ull + u64(lane >> 2) * 33ull;
    u32 eb = bp[0];
    float sc = __uint_as_float(eb == 0u ? 0x00400000u : (eb << 23));
    const u8* qp = bp + 1u + ((lane & 3u) << 3);
    u64 col0 = u64(k_base) + u64(lane << 3);
#pragma unroll 1
    for (u32 i = 0u; i < 8u; i++) {
        float wv = mma::e4m3_to_f32(qp[i]) * sc;
#pragma unroll
        for (u32 r = 0u; r < M; r++) {
            acc[r] = fmaf(wv, mma::load_e(x, u64(r) * u64(k) + col0 + u64(i)), acc[r]);
        }
    }
}
#endif

TESSERA_FN float mxd_epi(float v, u32 mode, const mma::o_t* __restrict__ other, u32 r, u32 row,
                         u32 n) {
#if defined(MXD_PLAIN)
    (void)mode;
    (void)other;
    (void)r;
    (void)row;
    (void)n;
    return v;
#else
    if (mode == 0u) return v;
    u32 c = epi::code(mode);
    float o = 0.0f;
    if (epi::per_out(c)) {
        o = mma::load_o(other, u64(r) * u64(n) + u64(row));
    } else if (epi::per_col(c)) {
        o = mma::load_o(other, u64(row));
    }
    return epi::apply(v, c, o);
#endif
}

// Accumulates strided 512-elem chunks and optional 256-elem tail.
template <u32 M, u32 STRIDE, bool PREFETCH>
TESSERA_FN void mxd_row_accum(float acc[M], u32* sm_u32, const mma::x_t* __restrict__ x,
                              const u8* __restrict__ w, u32 row, u32 k, u32 start_ch, u32 lane,
                              bool do_t256) {
    u32 chunks = k >> 9;
    u64 row_off = u64(row) * (u64(k >> 5) * 33ull);
    bool align16 = (row_off & 15ull) == 0ull;
    const u8* w0_a = w + (align16 ? row_off : (row_off - 8ull));
    u32* sm_m_u32 = align16 ? sm_u32 : (sm_u32 + 2u);
    const u8* sm_m_u8 = reinterpret_cast<const u8*>(sm_m_u32);
    u32 tail_lanes = align16 ? 1u : 2u;
    u64 pol = mxd_evict_pol();

#pragma unroll
    for (u32 r = 0u; r < M; r++) acc[r] = 0.0f;

    if constexpr (PREFETCH) {
        uint4 cur0, cur1;
        auto prefetch = [&](u32 ch) {
            const u8* p = w0_a + u64(ch) * 528ull;
            cur0 = mxd_ld4(p + (lane << 4), pol);
            if (lane < tail_lanes) cur1 = mxd_ld4(p + 512u + (lane << 4), pol);
        };
        if (start_ch < chunks) prefetch(start_ch);
        for (u32 ch = start_ch; ch < chunks; ch += STRIDE) {
            *reinterpret_cast<uint4*>(sm_u32 + (lane << 2)) = cur0;
            if (lane < tail_lanes) *reinterpret_cast<uint4*>(sm_u32 + 128u + (lane << 2)) = cur1;
            __syncwarp();
            if (ch + STRIDE < chunks) prefetch(ch + STRIDE);
#if defined(X_BF16)
            mxd_accum8<M, 2u, 2u>(acc, sm_m_u32, sm_m_u8, x, u64(ch) << 9, k, lane);
#else
            mxd_accum8<M, 2u, 1u>(acc, sm_m_u32, sm_m_u8, x, u64(ch) << 9, k, lane);
#endif
            __syncwarp();
        }
    } else {
        for (u32 ch = start_ch; ch < chunks; ch += STRIDE) {
            const u8* p = w0_a + u64(ch) * 528ull;
            *reinterpret_cast<uint4*>(sm_u32 + (lane << 2)) = mxd_ld4(p + (lane << 4), pol);
            if (lane < tail_lanes) {
                *reinterpret_cast<uint4*>(sm_u32 + 128u + (lane << 2)) =
                    mxd_ld4(p + 512u + (lane << 4), pol);
            }
            __syncwarp();
#if defined(X_BF16)
            mxd_accum8<M, 2u, 2u>(acc, sm_m_u32, sm_m_u8, x, u64(ch) << 9, k, lane);
#else
            mxd_accum8<M, 2u, 1u>(acc, sm_m_u32, sm_m_u8, x, u64(ch) << 9, k, lane);
#endif
            __syncwarp();
        }
    }
#if defined(MXD_PLAIN)
    (void)do_t256;
#else
    if (do_t256 && (k & 256u) != 0u) mxd_tail256<M>(acc, x, w, row, k, lane);
#endif
}

// 4-warp, 4-rows/CTA direct-L1 MXFP8 decode (zero K-loop block_sync).
template <u32 M>
TESSERA_FN void mxd_wide_run(const mma::x_t* __restrict__ x, const u8* __restrict__ w,
                             const mma::o_t* __restrict__ other, mma::y_t* __restrict__ out, u32 n,
                             u32 k, u32 mode) {
    __shared__ __align__(16) u32 sm_buf[4][136];
    u32 warp = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 row = (blockIdx.x << 2) + warp;
    if (row >= n) return;
    float acc[M];
    mxd_row_accum<M, 1u, true>(acc, sm_buf[warp], x, w, row, k, 0u, lane, true);
#pragma unroll
    for (u32 r = 0u; r < M; r++) {
        float s = mxd_warp_sum(acc[r]);
        if (lane == 0u) {
            mma::store_y(out, u64(r) * u64(n) + u64(row), mxd_epi(s, mode, other, r, row, n));
        }
    }
}

// 1-row/CTA, W_WARPS K-split MXFP8 narrow decode (zero global atomics).
template <u32 M, u32 W_WARPS>
TESSERA_FN void mxd_nar_run(const mma::x_t* __restrict__ x, const u8* __restrict__ w,
                            const mma::o_t* __restrict__ other, mma::y_t* __restrict__ out, u32 n,
                            u32 k, u32 mode) {
    __shared__ __align__(16) u32 sm_buf[W_WARPS][136];
    __shared__ float part[M][W_WARPS];
    u32 row = blockIdx.x;
    if (row >= n) return;
    u32 warp = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    float acc[M];
    mxd_row_accum<M, W_WARPS, (W_WARPS == 4u)>(acc, sm_buf[warp], x, w, row, k, warp, lane,
                                               warp == 0u);
#pragma unroll
    for (u32 r = 0u; r < M; r++) {
        float ws = mxd_warp_sum(acc[r]);
        if (lane == 0u) part[r][warp] = ws;
    }
    prim::block_sync();
    if (threadIdx.x < M) {
        u32 r = threadIdx.x;
        float s = 0.0f;
#pragma unroll
        for (u32 wi = 0u; wi < W_WARPS; wi++) s += part[r][wi];
        mma::store_y(out, u64(r) * u64(n) + u64(row), mxd_epi(s, mode, other, r, row, n));
    }
}

}  // namespace

#define MXD_WIDE_DEF(NAME, M, BLK)                                                                \
    extern "C" __global__ __launch_bounds__(MXD_WIDE_THREADS, BLK) void NAME(                     \
        const mma::x_t* __restrict__ x, const u8* __restrict__ w,                                 \
        const mma::o_t* __restrict__ other, mma::y_t* __restrict__ out, u32 n, u32 k, u32 mode) { \
        mxd_wide_run<M>(x, w, other, out, n, k, mode);                                            \
    }

#define MXD_NAR_DEF(NAME, M, W, THREADS, BLK)                                                     \
    extern "C" __global__ __launch_bounds__(THREADS, BLK) void NAME(                              \
        const mma::x_t* __restrict__ x, const u8* __restrict__ w,                                 \
        const mma::o_t* __restrict__ other, mma::y_t* __restrict__ out, u32 n, u32 k, u32 mode) { \
        mxd_nar_run<M, W>(x, w, other, out, n, k, mode);                                          \
    }

MXD_WIDE_DEF(cuda_mxfp8_dec_wide_m1, 1u, MXD_WIDE_M1_BLK)
MXD_WIDE_DEF(cuda_mxfp8_dec_wide_m2, 2u, MXD_WIDE_MN_BLK)
MXD_WIDE_DEF(cuda_mxfp8_dec_wide_m3, 3u, MXD_WIDE_MN_BLK)
MXD_WIDE_DEF(cuda_mxfp8_dec_wide_m4, 4u, MXD_WIDE_MN_BLK)

MXD_NAR_DEF(cuda_mxfp8_dec_nar4_m2, 2u, 4u, MXD_NAR4_THREADS, MXD_NAR4_BLK)
MXD_NAR_DEF(cuda_mxfp8_dec_nar4_m3, 3u, 4u, MXD_NAR4_THREADS, MXD_NAR4_BLK)
MXD_NAR_DEF(cuda_mxfp8_dec_nar4_m4, 4u, 4u, MXD_NAR4_THREADS, MXD_NAR4_BLK)

MXD_NAR_DEF(cuda_mxfp8_dec_nar8_m2, 2u, 8u, MXD_NAR8_THREADS, MXD_NAR8_BLK)
MXD_NAR_DEF(cuda_mxfp8_dec_nar8_m3, 3u, 8u, MXD_NAR8_THREADS, MXD_NAR8_BLK)
MXD_NAR_DEF(cuda_mxfp8_dec_nar8_m4, 4u, 8u, MXD_NAR8_THREADS, MXD_NAR8_BLK)

#endif
