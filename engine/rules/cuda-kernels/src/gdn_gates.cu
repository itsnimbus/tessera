#include <tessera/1/core>

using namespace tessera;

#ifndef GDN_DUAL_THREADS
#define GDN_DUAL_THREADS 128
#endif
#ifndef GDN_DUAL_MIN_GROUPS
#define GDN_DUAL_MIN_GROUPS 4
#endif
#ifndef GDN_EPI_THREADS
#define GDN_EPI_THREADS 256
#endif
#ifndef GDN_EPI_MIN_GROUPS
#define GDN_EPI_MIN_GROUPS 4
#endif

#if defined(TESSERA_CUDA)

namespace gdn {

constexpr u32 F_X_BF16 = 1u << 0;
constexpr u32 F_W_BF16 = 1u << 1;
constexpr u32 F_BIAS_BF16 = 1u << 2;
constexpr u32 F_ALOG_BF16 = 1u << 3;
constexpr u32 F_RATE_BF16 = 1u << 4;
constexpr u32 F_DECAY_BF16 = 1u << 5;
constexpr u32 F_ROUND_A = 1u << 6;
constexpr u32 F_ROUND_B = 1u << 7;
constexpr u32 F_ROUND_EXP = 1u << 8;

static __device__ __forceinline__ float bf16_to_f32(u16 bits) {
    return __uint_as_float(static_cast<u32>(bits) << 16u);
}

static __device__ __forceinline__ u16 f32_to_bf16(float v) {
    u32 b = __float_as_uint(v);
    if ((b & 0x7fffffffu) > 0x7f800000u) return static_cast<u16>((b >> 16u) | 0x0040u);
    return static_cast<u16>((b + 0x7fffu + ((b >> 16u) & 1u)) >> 16u);
}

static __device__ __forceinline__ float round_bf16(float v) {
    return bf16_to_f32(f32_to_bf16(v));
}

static __device__ __forceinline__ float load_elem(const u8* p, u64 idx, bool bf16) {
    if (bf16) return bf16_to_f32(reinterpret_cast<const u16*>(p)[idx]);
    return reinterpret_cast<const float*>(p)[idx];
}

static __device__ __forceinline__ void store_elem(u8* p, u64 idx, bool bf16, float v) {
    if (bf16) reinterpret_cast<u16*>(p)[idx] = f32_to_bf16(v);
    else reinterpret_cast<float*>(p)[idx] = v;
}

// Matches Tessera's stock map Softplus formula bit-for-bit, including negative tails.
static __device__ __forceinline__ float softplus(float x) {
    float most = fmaxf(x, -x);
    return fmaxf(x, 0.0f) + logf(1.0f + expf(-most));
}

static __device__ __forceinline__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static __device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

struct vec8 {
    float v0, v1, v2, v3, v4, v5, v6, v7;
};

static __device__ __forceinline__ vec8 load_w8(const u8* p, bool w_bf16) {
    vec8 out;
    if (w_bf16) {
        uint4 raw = *reinterpret_cast<const uint4*>(p);
        out.v0 = __uint_as_float(raw.x << 16u);
        out.v1 = __uint_as_float(raw.x & 0xffff0000u);
        out.v2 = __uint_as_float(raw.y << 16u);
        out.v3 = __uint_as_float(raw.y & 0xffff0000u);
        out.v4 = __uint_as_float(raw.z << 16u);
        out.v5 = __uint_as_float(raw.z & 0xffff0000u);
        out.v6 = __uint_as_float(raw.w << 16u);
        out.v7 = __uint_as_float(raw.w & 0xffff0000u);
    } else {
        const float* fp = reinterpret_cast<const float*>(p);
        float4 lo = *reinterpret_cast<const float4*>(fp);
        float4 hi = *reinterpret_cast<const float4*>(fp + 4);
        out.v0 = lo.x;
        out.v1 = lo.y;
        out.v2 = lo.z;
        out.v3 = lo.w;
        out.v4 = hi.x;
        out.v5 = hi.y;
        out.v6 = hi.z;
        out.v7 = hi.w;
    }
    return out;
}

static __device__ __forceinline__ float dot8(float acc, const u8* xp, bool x_bf16, vec8 w) {
    if (x_bf16) {
        uint4 raw = *reinterpret_cast<const uint4*>(xp);
        acc = fmaf(__uint_as_float(raw.x << 16u), w.v0, acc);
        acc = fmaf(__uint_as_float(raw.x & 0xffff0000u), w.v1, acc);
        acc = fmaf(__uint_as_float(raw.y << 16u), w.v2, acc);
        acc = fmaf(__uint_as_float(raw.y & 0xffff0000u), w.v3, acc);
        acc = fmaf(__uint_as_float(raw.z << 16u), w.v4, acc);
        acc = fmaf(__uint_as_float(raw.z & 0xffff0000u), w.v5, acc);
        acc = fmaf(__uint_as_float(raw.w << 16u), w.v6, acc);
        acc = fmaf(__uint_as_float(raw.w & 0xffff0000u), w.v7, acc);
    } else {
        const float* fp = reinterpret_cast<const float*>(xp);
        float4 lo = *reinterpret_cast<const float4*>(fp);
        float4 hi = *reinterpret_cast<const float4*>(fp + 4);
        acc = fmaf(lo.x, w.v0, acc);
        acc = fmaf(lo.y, w.v1, acc);
        acc = fmaf(lo.z, w.v2, acc);
        acc = fmaf(lo.w, w.v3, acc);
        acc = fmaf(hi.x, w.v4, acc);
        acc = fmaf(hi.y, w.v5, acc);
        acc = fmaf(hi.z, w.v6, acc);
        acc = fmaf(hi.w, w.v7, acc);
    }
    return acc;
}

}  // namespace gdn

// Single-row fused GDN decay and rate projection.
extern "C" __global__ __launch_bounds__(GDN_DUAL_THREADS, GDN_DUAL_MIN_GROUPS) void gdn_gates_dual_m1(
    const u8* x, const u8* w_a, const u8* dt_bias, const u8* a_log, const u8* w_b, u8* rate_out,
    u8* decay_out, u32 n, u32 k, float decay_scale, u32 flags) {
    __shared__ float part[4];
    u32 bid = blockIdx.x;
    bool is_b = bid >= n;
    u32 col = is_b ? (bid - n) : bid;
    if (col >= n) return;
    u32 tid = threadIdx.x;
    bool x_bf16 = (flags & gdn::F_X_BF16) != 0u;
    bool w_bf16 = (flags & gdn::F_W_BF16) != 0u;
    u64 x_elem = x_bf16 ? 2ull : 4ull;
    u64 w_elem = w_bf16 ? 2ull : 4ull;
    const u8* wr = (is_b ? w_b : w_a) + u64(col) * u64(k) * w_elem;
    float acc = 0.0f;
    for (u32 i = tid << 3; i < k; i += 1024u) {
        gdn::vec8 wv = gdn::load_w8(wr + u64(i) * w_elem, w_bf16);
        acc = gdn::dot8(acc, x + u64(i) * x_elem, x_bf16, wv);
    }
    float ws = gdn::warp_sum(acc);
    if ((tid & 31u) == 0u) part[tid >> 5] = ws;
    prim::block_sync();
    if (tid == 0u) {
        float s = part[0] + part[1] + part[2] + part[3];
        if (is_b) {
            if (flags & gdn::F_ROUND_B) s = gdn::round_bf16(s);
            gdn::store_elem(rate_out, col, (flags & gdn::F_RATE_BF16) != 0u, gdn::sigmoid(s));
        } else {
            if (flags & gdn::F_ROUND_A) s = gdn::round_bf16(s);
            float bias = gdn::load_elem(dt_bias, col, (flags & gdn::F_BIAS_BF16) != 0u);
            float alog = gdn::load_elem(a_log, col, (flags & gdn::F_ALOG_BF16) != 0u);
            float sp = gdn::softplus(s + bias);
            float ea = expf(alog);
            if (flags & gdn::F_ROUND_EXP) ea = gdn::round_bf16(ea);
            gdn::store_elem(decay_out, col, (flags & gdn::F_DECAY_BF16) != 0u,
                            decay_scale * (sp * ea));
        }
    }
}

// Multi-row fused GDN decay/rate projection (4 rows/block).
extern "C" __global__ __launch_bounds__(GDN_DUAL_THREADS, GDN_DUAL_MIN_GROUPS) void gdn_gates_dual_rm4(
    const u8* x, const u8* w_a, const u8* dt_bias, const u8* a_log, const u8* w_b, u8* rate_out,
    u8* decay_out, u32 m, u32 n, u32 k, float decay_scale, u32 flags) {
    __shared__ float part[4][4];
    u32 bid = blockIdx.x;
    bool is_b = bid >= n;
    u32 col = is_b ? (bid - n) : bid;
    u32 row0 = blockIdx.y * 4u;
    if (col >= n || row0 >= m) return;
    u32 rem = m - row0;
    u32 nr = rem < 4u ? rem : 4u;
    u32 tid = threadIdx.x;
    bool x_bf16 = (flags & gdn::F_X_BF16) != 0u;
    bool w_bf16 = (flags & gdn::F_W_BF16) != 0u;
    u64 x_elem = x_bf16 ? 2ull : 4ull;
    u64 w_elem = w_bf16 ? 2ull : 4ull;
    u64 x_row_bytes = u64(k) * x_elem;
    const u8* wr = (is_b ? w_b : w_a) + u64(col) * u64(k) * w_elem;
    const u8* x0 = x + u64(row0) * x_row_bytes;
    const u8* x1 = x + u64(row0 + (nr > 1u ? 1u : 0u)) * x_row_bytes;
    const u8* x2 = x + u64(row0 + (nr > 2u ? 2u : 0u)) * x_row_bytes;
    const u8* x3 = x + u64(row0 + (nr > 3u ? 3u : 0u)) * x_row_bytes;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (u32 i = tid << 3; i < k; i += 1024u) {
        gdn::vec8 wv = gdn::load_w8(wr + u64(i) * w_elem, w_bf16);
        u64 x_off = u64(i) * x_elem;
        a0 = gdn::dot8(a0, x0 + x_off, x_bf16, wv);
        if (nr > 1u) a1 = gdn::dot8(a1, x1 + x_off, x_bf16, wv);
        if (nr > 2u) a2 = gdn::dot8(a2, x2 + x_off, x_bf16, wv);
        if (nr > 3u) a3 = gdn::dot8(a3, x3 + x_off, x_bf16, wv);
    }
    a0 = gdn::warp_sum(a0);
    a1 = gdn::warp_sum(a1);
    a2 = gdn::warp_sum(a2);
    a3 = gdn::warp_sum(a3);
    if ((tid & 31u) == 0u) {
        u32 w = tid >> 5;
        part[w][0] = a0;
        part[w][1] = a1;
        part[w][2] = a2;
        part[w][3] = a3;
    }
    prim::block_sync();
    if (tid < nr) {
        float s = part[0][tid] + part[1][tid] + part[2][tid] + part[3][tid];
        u64 out_idx = u64(row0 + tid) * u64(n) + u64(col);
        if (is_b) {
            if (flags & gdn::F_ROUND_B) s = gdn::round_bf16(s);
            gdn::store_elem(rate_out, out_idx, (flags & gdn::F_RATE_BF16) != 0u, gdn::sigmoid(s));
        } else {
            if (flags & gdn::F_ROUND_A) s = gdn::round_bf16(s);
            float bias = gdn::load_elem(dt_bias, col, (flags & gdn::F_BIAS_BF16) != 0u);
            float alog = gdn::load_elem(a_log, col, (flags & gdn::F_ALOG_BF16) != 0u);
            float sp = gdn::softplus(s + bias);
            float ea = expf(alog);
            if (flags & gdn::F_ROUND_EXP) ea = gdn::round_bf16(ea);
            gdn::store_elem(decay_out, out_idx, (flags & gdn::F_DECAY_BF16) != 0u,
                            decay_scale * (sp * ea));
        }
    }
}

// Fused GDN decay epilogue with inline exp(a_log).
extern "C" __global__ __launch_bounds__(GDN_EPI_THREADS, GDN_EPI_MIN_GROUPS) void gdn_decay_epi(
    const u8* a_in, const u8* dt_bias, const u8* a_log, u8* decay_out, u32 total, u32 n,
    float decay_scale, u32 flags) {
    u32 idx = blockIdx.x * 256u + threadIdx.x;
    if (idx >= total) return;
    u32 col = idx % n;
    float av = gdn::load_elem(a_in, idx, (flags & gdn::F_X_BF16) != 0u);
    float bias = gdn::load_elem(dt_bias, col, (flags & gdn::F_BIAS_BF16) != 0u);
    float alog = gdn::load_elem(a_log, col, (flags & gdn::F_ALOG_BF16) != 0u);
    float sp = gdn::softplus(av + bias);
    float ea = expf(alog);
    if (flags & gdn::F_ROUND_EXP) ea = gdn::round_bf16(ea);
    gdn::store_elem(decay_out, idx, (flags & gdn::F_DECAY_BF16) != 0u, decay_scale * (sp * ea));
}

// Multi-row scalar sigmoid projection, one warp per row.
extern "C" __global__ __launch_bounds__(GDN_DUAL_THREADS, GDN_DUAL_MIN_GROUPS) void gdn_scalar_gate_mr(
    const u8* x, const u8* w, u8* out, u32 m, u32 k, u32 flags) {
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;
    u32 row = blockIdx.x * 4u + warp;
    if (row >= m) return;
    bool x_bf16 = (flags & gdn::F_X_BF16) != 0u;
    bool w_bf16 = (flags & gdn::F_W_BF16) != 0u;
    u64 x_elem = x_bf16 ? 2ull : 4ull;
    u64 w_elem = w_bf16 ? 2ull : 4ull;
    const u8* xr = x + u64(row) * u64(k) * x_elem;
    float acc = 0.0f;
    for (u32 i = lane << 3; i < k; i += 256u) {
        gdn::vec8 wv = gdn::load_w8(w + u64(i) * w_elem, w_bf16);
        acc = gdn::dot8(acc, xr + u64(i) * x_elem, x_bf16, wv);
    }
    float ws = gdn::warp_sum(acc);
    if (lane == 0u) {
        if (flags & gdn::F_ROUND_B) ws = gdn::round_bf16(ws);
        gdn::store_elem(out, row, (flags & gdn::F_RATE_BF16) != 0u, gdn::sigmoid(ws));
    }
}

#endif
