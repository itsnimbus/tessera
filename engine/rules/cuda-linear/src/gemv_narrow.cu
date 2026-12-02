#include <tessera/1/core>
#include <tessera/1/matmul>
#include <tessera/1/mma>

#ifndef GN_BF16_WARPS
#define GN_BF16_WARPS 4
#endif
#ifndef GN_Q_WARPS
#define GN_Q_WARPS 8
#endif
#ifndef GN_BLK
#define GN_BLK 2
#endif

#if defined(TESSERA_CUDA)

using namespace tessera;

#define GN_CAT2(a, b) a##b
#define GN_CAT(a, b) GN_CAT2(a, b)
#if defined(X_BF16) && defined(Y_BF16)
#define GN_IO_TAG _bf16_bf16
#elif defined(X_BF16)
#define GN_IO_TAG _bf16_f32
#elif defined(Y_BF16)
#define GN_IO_TAG _f32_bf16
#else
#define GN_IO_TAG _f32_f32
#endif

#define GN_BF16_K64_ENTRY GN_CAT(GN_CAT(cuda_gemv_bf16_k64_w, GN_BF16_WARPS), GN_IO_TAG)
#define GN_MXFP8_ENTRY GN_CAT(GN_CAT(cuda_gemv_mxfp8_narrow_w, GN_Q_WARPS), GN_IO_TAG)
#define GN_INT4_ENTRY GN_CAT(GN_CAT(cuda_gemv_int4_narrow_w, GN_Q_WARPS), GN_IO_TAG)

static __device__ __forceinline__ float gn_warp_sum(float v) {
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

static __device__ __forceinline__ uint4 gn_ld_nc4(const void* p) {
    u32 d[4];
    mma::ld_nc_v4(static_cast<const u8*>(p), d);
    return make_uint4(d[0], d[1], d[2], d[3]);
}

static __device__ __forceinline__ float gn_act(float v, u32 mode, float a, float b,
                                               const float* other, u32 row) {
    if (mode == 1u) return epi::silu(a * v);
    if (mode == 2u) return b / (1.0f + expf(-(a * v)));
    if (mode == 3u) return tanhf(a * v);
    if (mode == 4u) return (1.0f / (1.0f + expf(-v))) * other[row];
    if (mode == 5u) return tanhf(v) * other[row];
    return v;
}

static __device__ __forceinline__ float gn_dot8_bf16(float acc, const mma::x_t* x,
                                                     const u16* wr, u32 i) {
    uint4 h = gn_ld_nc4(wr + i);
    float4 x0 = mma::load_x4(x + i), x1 = mma::load_x4(x + i + 4u);
    acc = fmaf(__uint_as_float(h.x << 16), x0.x,
               fmaf(__uint_as_float(h.x & 0xFFFF0000u), x0.y,
                    fmaf(__uint_as_float(h.y << 16), x0.z,
                         fmaf(__uint_as_float(h.y & 0xFFFF0000u), x0.w, acc))));
    return fmaf(__uint_as_float(h.z << 16), x1.x,
                fmaf(__uint_as_float(h.z & 0xFFFF0000u), x1.y,
                     fmaf(__uint_as_float(h.w << 16), x1.z,
                          fmaf(__uint_as_float(h.w & 0xFFFF0000u), x1.w, acc))));
}

static __device__ __forceinline__ void gn_store_y(mma::y_t* out, u64 idx, float v) {
#if defined(Y_BF16) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    u32 u = __float_as_uint(v);
    out[idx] = static_cast<u16>(((u & 0x7FFFFFFFu) > 0x7F800000u)
                                    ? ((u >> 16) | 0x0040u)
                                    : ((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16));
#else
    mma::store_y(out, idx, v);
#endif
}

// Sub-warp 8-BF16 decode GEMV, eight lanes per row.
extern "C" __global__ __launch_bounds__(GN_BF16_WARPS * 32, GN_BLK) void GN_BF16_K64_ENTRY(
    const mma::x_t* x, const u16* w, const float* other, mma::y_t* out, u32 n, u32 k,
    u32 mode, float a, float b) {
    u32 lane = threadIdx.x & 31u;
    u64 row64 = ((u64(blockIdx.x) * GN_BF16_WARPS + (threadIdx.x >> 5)) << 2) + (lane >> 3);
    bool live = row64 < n;
    u32 row = static_cast<u32>(row64);
    u32 sub = lane & 7u;
    float acc = 0.0f;
    if (live) {
        const u16* wr = w + u64(row) * k;
        for (u32 i = sub << 3; i < k; i += 64u) acc = gn_dot8_bf16(acc, x, wr, i);
    }
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4u);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2u);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1u);
    if (live && sub == 0u) gn_store_y(out, row, gn_act(acc, mode, a, b, other, row));
}

static __device__ __forceinline__ uint2 gn_load_u8x8(const u8* p, const u8* end) {
    u64 addr = reinterpret_cast<u64>(p);
    u32 off = static_cast<u32>(addr & 3ull);
    const u8* aligned = p - off;
    if (static_cast<u64>(end - aligned) >= 12ull) {
        const u32* q = reinterpret_cast<const u32*>(aligned);
        u32 w0 = __ldg(q), w1 = __ldg(q + 1u), w2 = __ldg(q + 2u);
        u32 sh = off << 3;
        return make_uint2(__funnelshift_r(w0, w1, sh), __funnelshift_r(w1, w2, sh));
    }
    u32 r0 = 0u, r1 = 0u;
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) {
        r0 |= static_cast<u32>(__ldg(p + i)) << (i << 3);
        r1 |= static_cast<u32>(__ldg(p + 4u + i)) << (i << 3);
    }
    return make_uint2(r0, r1);
}

static __device__ __forceinline__ float gn_mxfp8_dot4(float acc, u32 qw, float sc, float4 xv) {
    u32 h0 = mma::e4m3x2_to_f16x2(static_cast<u16>(qw));
    u32 h1 = mma::e4m3x2_to_f16x2(static_cast<u16>(qw >> 16));
    float w0 = mma::f16_to_f32(h0 & 0xFFFFu) * sc;
    float w1 = mma::f16_to_f32(h0 >> 16) * sc;
    float w2 = mma::f16_to_f32(h1 & 0xFFFFu) * sc;
    float w3 = mma::f16_to_f32(h1 >> 16) * sc;
    return fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc))));
}

static __device__ __forceinline__ float gn_int4_dot4(float acc, u32 q, float sc, float4 xv) {
    float w0 = static_cast<float>(static_cast<int>(q & 0xFu) - 8) * sc;
    float w1 = static_cast<float>(static_cast<int>((q >> 4) & 0xFu) - 8) * sc;
    float w2 = static_cast<float>(static_cast<int>((q >> 8) & 0xFu) - 8) * sc;
    float w3 = static_cast<float>(static_cast<int>((q >> 12) & 0xFu) - 8) * sc;
    return fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc))));
}

// Narrow MXFP8 or INT4_G32 decode GEMV, one block per row.
template <bool INT4, u32 BLK_WARPS>
static __device__ __forceinline__ void gn_quant_narrow(
    const mma::x_t* x, const u8* w, const float* other, mma::y_t* out, u32 n, u32 k,
    u32 mode, float a, float b) {
    __shared__ float part[BLK_WARPS];
    u32 row = blockIdx.x;
    if (row >= n) return;
    u32 tid = threadIdx.x;
    u32 nb = k >> 5;
    constexpr u64 BLK_BYTES = INT4 ? 18ull : 33ull;
    u64 row_bytes = u64(nb) * BLK_BYTES;
    const u8* wr = w + u64(row) * row_bytes;
    const u8* w_end = w + u64(n) * row_bytes;
    u32 g = tid >> 2;
    u32 sub = tid & 3u;
    constexpr u32 GSTRIDE = (BLK_WARPS * 32u) >> 2;
    float acc = 0.0f;
    for (u32 blk = g; blk < nb; blk += GSTRIDE) {
        const u8* bp = wr + u64(blk) * BLK_BYTES;
        u32 x_off = (blk << 5) + (sub << 3);
        float4 x0 = mma::load_x4(x + x_off);
        float4 x1 = mma::load_x4(x + x_off + 4u);
        if constexpr (INT4) {
            float sc = mma::f16_to_f32(__ldg(reinterpret_cast<const u16*>(bp)));
            const u16* qp = reinterpret_cast<const u16*>(bp + 2u + (sub << 2));
            acc = gn_int4_dot4(acc, __ldg(qp), sc, x0);
            acc = gn_int4_dot4(acc, __ldg(qp + 1u), sc, x1);
        } else {
            u32 eb = __ldg(bp);
            float sc = __uint_as_float(
                eb == 0u ? 0x00400000u : (eb == 0xFFu ? 0x7FC00000u : (eb << 23)));
            uint2 q = gn_load_u8x8(bp + 1u + (sub << 3), w_end);
            acc = gn_mxfp8_dot4(acc, q.x, sc, x0);
            acc = gn_mxfp8_dot4(acc, q.y, sc, x1);
        }
    }
    float ws = gn_warp_sum(acc);
    if constexpr (BLK_WARPS > 1u) {
        if ((tid & 31u) == 0u) part[tid >> 5] = ws;
        prim::block_sync();
        if (tid == 0u) {
            float s = 0.0f;
#pragma unroll
            for (u32 wi = 0u; wi < BLK_WARPS; wi++) s += part[wi];
            gn_store_y(out, row, gn_act(s, mode, a, b, other, row));
        }
    } else if (tid == 0u) {
        gn_store_y(out, row, gn_act(ws, mode, a, b, other, row));
    }
}

extern "C" __global__ __launch_bounds__(GN_Q_WARPS * 32, GN_Q_WARPS > 8 ? 1 : GN_BLK) void GN_MXFP8_ENTRY(
    const mma::x_t* x, const u8* w, const float* other, mma::y_t* out, u32 n, u32 k,
    u32 mode, float a, float b) {
    gn_quant_narrow<false, GN_Q_WARPS>(x, w, other, out, n, k, mode, a, b);
}

extern "C" __global__ __launch_bounds__(GN_Q_WARPS * 32, GN_Q_WARPS > 8 ? 1 : GN_BLK) void GN_INT4_ENTRY(
    const mma::x_t* x, const u8* w, const float* other, mma::y_t* out, u32 n, u32 k,
    u32 mode, float a, float b) {
    gn_quant_narrow<true, GN_Q_WARPS>(x, w, other, out, n, k, mode, a, b);
}

#endif
