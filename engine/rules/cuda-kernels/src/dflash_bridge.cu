// Fused CUDA KFly/DFlash bridge and refine kernels.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_CUDA)

#ifndef DB_THREADS
#define DB_THREADS 128u
#endif

#define DB_WARPS (DB_THREADS >> 5u)

namespace {

TESSERA_FN float db_ld1(const void* p, u64 o, bool bf16) {
    return bf16 ? prim::from_bf16(static_cast<const u16*>(p)[o])
                : static_cast<const float*>(p)[o];
}

TESSERA_FN void db_st1(void* p, u64 o, bool bf16, float v) {
    if (bf16) {
        static_cast<u16*>(p)[o] = prim::to_bf16(v);
    } else {
        static_cast<float*>(p)[o] = v;
    }
}

TESSERA_FN float4 db_ld4(const void* p, u64 o, bool bf16) {
    if (!bf16) {
        return *reinterpret_cast<const float4*>(static_cast<const float*>(p) + o);
    }
    uint2 u = *reinterpret_cast<const uint2*>(static_cast<const u16*>(p) + o);
    return make_float4(prim::from_bf16(u16(u.x)), prim::from_bf16(u16(u.x >> 16u)),
                       prim::from_bf16(u16(u.y)), prim::from_bf16(u16(u.y >> 16u)));
}

TESSERA_FN void db_st4(void* p, u64 o, bool bf16, float4 v) {
    if (!bf16) {
        *reinterpret_cast<float4*>(static_cast<float*>(p) + o) = v;
        return;
    }
    uint2 u = make_uint2(prim::to_bf16x2(v.x, v.y), prim::to_bf16x2(v.z, v.w));
    *reinterpret_cast<uint2*>(static_cast<u16*>(p) + o) = u;
}

TESSERA_FN float db_warp_sum(float v) {
#pragma unroll
    for (u32 d = 16u; d > 0u; d >>= 1u) {
        v += __shfl_xor_sync(0xffffffffu, v, static_cast<int>(d));
    }
    return v;
}

TESSERA_FN float db_block_sum(float v, float* smem) {
    v = db_warp_sum(v);
    const u32 tid = threadIdx.x;
    const u32 lane = tid & 31u;
    const u32 warp = tid >> 5u;
    if (lane == 0u) {
        smem[warp] = v;
    }
    __syncthreads();
    float tot = 0.0f;
    if (warp == 0u) {
        tot = (lane < DB_WARPS) ? smem[lane] : 0.0f;
        tot = db_warp_sum(tot);
        if (lane == 0u) {
            smem[0] = tot;
        }
    }
    __syncthreads();
    return smem[0];
}

TESSERA_FN float db_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

TESSERA_FN float db_maybe_bf16(float x, bool round) {
    return round ? prim::round_bf16(x) : x;
}

TESSERA_FN float4 db_mul_add(float4 rv, float4 dv, float s, bool mul_bf16, bool add_bf16) {
    float x0 = db_maybe_bf16(rv.x + db_maybe_bf16(s * dv.x, mul_bf16), add_bf16);
    float x1 = db_maybe_bf16(rv.y + db_maybe_bf16(s * dv.y, mul_bf16), add_bf16);
    float x2 = db_maybe_bf16(rv.z + db_maybe_bf16(s * dv.z, mul_bf16), add_bf16);
    float x3 = db_maybe_bf16(rv.w + db_maybe_bf16(s * dv.w, mul_bf16), add_bf16);
    return make_float4(x0, x1, x2, x3);
}

TESSERA_FN float db_gate_lane(
    float q,
    float s,
    float b,
    bool add1_bf16,
    bool add2_bf16,
    bool sig_bf16) {
    const float a1 = db_maybe_bf16(q + s, add1_bf16);
    const float a2 = db_maybe_bf16(a1 + b, add2_bf16);
    return db_maybe_bf16(db_sigmoid(a2), sig_bf16);
}

TESSERA_FN void db_gate_apply(
    const void* q,
    const void* s,
    const void* bias,
    const void* v,
    void* out,
    u32 picks,
    u32 block,
    u32 k_cand,
    u32 rank,
    u32 flags,
    bool refine) {
    const u32 n = block - 1u;
    const u32 r4 = rank >> 2u;
    const u32 gid = blockIdx.x * DB_THREADS + threadIdx.x;
    const u32 total = refine ? (picks * n * k_cand * r4) : (picks * n * r4);
    if (gid >= total) {
        return;
    }
    const u32 row = gid / r4;
    const u32 c = (gid % r4) << 2u;
    const u32 pn_idx = refine ? (row / k_cand) : row;
    const u32 base_row = (pn_idx / n) * block + (pn_idx % n);
    const u64 q_off = static_cast<u64>(base_row + 1u) * static_cast<u64>(rank) + c;
    const u64 sv_off = static_cast<u64>(refine ? row : base_row) * static_cast<u64>(rank) + c;
    const u64 out_off = static_cast<u64>(row) * static_cast<u64>(rank) + c;
    const float4 qv = db_ld4(q, q_off, (flags & 1u) != 0u);
    const float4 sv = db_ld4(s, sv_off, (flags & 2u) != 0u);
    const float4 bv = db_ld4(bias, static_cast<u64>(c), (flags & 4u) != 0u);
    const float4 vv = db_ld4(v, sv_off, (flags & 8u) != 0u);
    const bool a1 = (flags & 32u) != 0u;
    const bool a2 = (flags & 64u) != 0u;
    const bool sg = (flags & 128u) != 0u;
    db_st4(
        out,
        out_off,
        (flags & 16u) != 0u,
        make_float4(
            db_gate_lane(qv.x, sv.x, bv.x, a1, a2, sg) * vv.x,
            db_gate_lane(qv.y, sv.y, bv.y, a1, a2, sg) * vv.y,
            db_gate_lane(qv.z, sv.z, bv.z, a1, a2, sg) * vv.z,
            db_gate_lane(qv.w, sv.w, bv.w, a1, a2, sg) * vv.w));
}

}  // namespace

// Assembles anchor codebook codes and RMS-normalized draft codes.
extern "C" __global__ __launch_bounds__(DB_THREADS) void cuda_dflash_codes(
    const void* __restrict__ proj_in,
    const void* __restrict__ codebook,
    const u32* __restrict__ block_tokens,
    void* __restrict__ out,
    u32 picks,
    u32 block,
    u32 width,
    u32 vocab,
    u32 first,
    float eps,
    float scale,
    u32 flags) {
    const u32 row = blockIdx.x;
    if (row >= picks * block) {
        return;
    }
    const u32 tid = threadIdx.x;
    const u32 t = row % block;
    const bool proj_bf16 = (flags & 1u) != 0u;
    const bool cb_bf16 = (flags & 2u) != 0u;
    const bool out_bf16 = (flags & 4u) != 0u;
    const u64 row_off = static_cast<u64>(row) * static_cast<u64>(width);

    if (t == 0u) {
        const u32 id = block_tokens[row];
        const bool ok = (id >= first) && ((id - first) < vocab);
        const u64 cb_off = ok ? static_cast<u64>(id - first) * static_cast<u64>(width) : 0ull;
        for (u32 c = tid * 4u; c < width; c += DB_THREADS * 4u) {
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (ok) {
                v = db_ld4(codebook, cb_off + c, cb_bf16);
                v.x *= scale;
                v.y *= scale;
                v.z *= scale;
                v.w *= scale;
            }
            db_st4(out, row_off + c, out_bf16, v);
        }
        return;
    }

    __shared__ float smem[DB_WARPS];
    float sq = 0.0f;
    for (u32 c = tid * 4u; c < width; c += DB_THREADS * 4u) {
        float4 v = db_ld4(proj_in, row_off + c, proj_bf16);
        sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
    }
    const float inv = rsqrtf(db_block_sum(sq, smem) / static_cast<float>(width) + eps);
    for (u32 c = tid * 4u; c < width; c += DB_THREADS * 4u) {
        float4 v = db_ld4(proj_in, row_off + c, proj_bf16);
        db_st4(out, row_off + c, out_bf16,
               make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv));
    }
}

// Row-wise mean of `a * b` with optional BF16 rounding.
extern "C" __global__ __launch_bounds__(DB_THREADS) void cuda_dflash_rms(
    const void* __restrict__ a,
    const void* __restrict__ b,
    void* __restrict__ out,
    u32 rows,
    u32 width,
    u32 flags) {
    const u32 row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    const u32 tid = threadIdx.x;
    const bool a_bf16 = (flags & 1u) != 0u;
    const bool b_bf16 = (flags & 2u) != 0u;
    const bool out_bf16 = (flags & 4u) != 0u;
    const bool mid_bf16 = (flags & 8u) != 0u;
    const u64 row_off = static_cast<u64>(row) * static_cast<u64>(width);

    __shared__ float smem[DB_WARPS];
    float sum = 0.0f;
    for (u32 c = tid * 4u; c < width; c += DB_THREADS * 4u) {
        float4 av = db_ld4(a, row_off + c, a_bf16);
        float4 bv = db_ld4(b, row_off + c, b_bf16);
        sum += db_maybe_bf16(av.x * bv.x, mid_bf16);
        sum += db_maybe_bf16(av.y * bv.y, mid_bf16);
        sum += db_maybe_bf16(av.z * bv.z, mid_bf16);
        sum += db_maybe_bf16(av.w * bv.w, mid_bf16);
    }
    const float tot = db_block_sum(sum, smem);
    if (tid == 0u) {
        db_st1(out, static_cast<u64>(row), out_bf16, tot / static_cast<float>(width));
    }
}

// Fused bridge gate: `sigmoid(q[1:] + s[:-1] + bias) * v[:-1]`.
extern "C" __global__ __launch_bounds__(DB_THREADS) void cuda_dflash_gate(
    const void* __restrict__ q,
    const void* __restrict__ s,
    const void* __restrict__ bias,
    const void* __restrict__ v,
    void* __restrict__ out,
    u32 picks,
    u32 block,
    u32 rank,
    u32 flags) {
    db_gate_apply(q, s, bias, v, out, picks, block, 1u, rank, flags, false);
}

// Fused refine gate: `sigmoid(tail_k(q) + s + bias) * v`.
extern "C" __global__ __launch_bounds__(DB_THREADS) void cuda_dflash_refine_gate(
    const void* __restrict__ q,
    const void* __restrict__ s,
    const void* __restrict__ bias,
    const void* __restrict__ v,
    void* __restrict__ out,
    u32 picks,
    u32 block,
    u32 k_cand,
    u32 rank,
    u32 flags) {
    db_gate_apply(q, s, bias, v, out, picks, block, k_cand, rank, flags, true);
}

// Fused bridge residual output joining anchor and updated slots.
extern "C" __global__ __launch_bounds__(DB_THREADS) void cuda_dflash_out(
    const void* __restrict__ raw,
    const void* __restrict__ rms,
    const void* __restrict__ delta,
    void* __restrict__ out,
    u32 picks,
    u32 block,
    u32 hidden,
    u32 flags) {
    const u32 h4 = hidden >> 2u;
    const u32 gid = blockIdx.x * DB_THREADS + threadIdx.x;
    if (gid >= picks * block * h4) {
        return;
    }
    const u32 c4 = gid % h4;
    const u32 row = gid / h4;
    const u32 t = row % block;
    const u32 p = row / block;
    const u32 c = c4 << 2u;
    const u64 raw_off = static_cast<u64>(row) * static_cast<u64>(hidden) + c;
    const float4 rv = db_ld4(raw, raw_off, (flags & 1u) != 0u);
    const bool out_bf16 = (flags & 8u) != 0u;
    if (t == 0u) {
        db_st4(out, raw_off, out_bf16, rv);
        return;
    }
    const u32 d_row = p * (block - 1u) + (t - 1u);
    const u64 d_off = static_cast<u64>(d_row) * static_cast<u64>(hidden) + c;
    const float s = db_ld1(rms, static_cast<u64>(row), (flags & 2u) != 0u);
    const float4 dv = db_ld4(delta, d_off, (flags & 4u) != 0u);
    const bool mul_bf16 = (flags & 16u) != 0u;
    db_st4(out, raw_off, out_bf16, db_mul_add(rv, dv, s, mul_bf16, false));
}

// Fused predecessor token gather with optional output scaling.
extern "C" __global__ __launch_bounds__(DB_THREADS) void cuda_dflash_gather_pred(
    const void* __restrict__ codebook,
    const u32* __restrict__ block_tokens,
    const u32* __restrict__ cands_flat,
    void* __restrict__ out,
    u32 picks,
    u32 block,
    u32 k_cand,
    u32 width,
    u32 vocab,
    u32 first,
    float scale,
    u32 flags) {
    const u32 n = block - 1u;
    const u32 w4 = width >> 2u;
    const u32 gid = blockIdx.x * DB_THREADS + threadIdx.x;
    if (gid >= picks * n * k_cand * w4) {
        return;
    }
    const u32 c4 = gid % w4;
    const u32 row = gid / w4;
    const u32 j = row % k_cand;
    const u32 pn_idx = row / k_cand;
    const u32 s = pn_idx % n;
    const u32 p = pn_idx / n;
    const u32 c = c4 << 2u;
    const u32 id = (s == 0u) ? block_tokens[p * block]
                             : cands_flat[(p * n + (s - 1u)) * k_cand + j];
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (id >= first && (id - first) < vocab) {
        const u64 cb_off = static_cast<u64>(id - first) * static_cast<u64>(width) + c;
        v = db_ld4(codebook, cb_off, (flags & 1u) != 0u);
        if ((flags & 4u) != 0u) {
            v.x *= scale;
            v.y *= scale;
            v.z *= scale;
            v.w *= scale;
        }
    }
    const u64 o_off = static_cast<u64>(row) * static_cast<u64>(width) + c;
    db_st4(out, o_off, (flags & 2u) != 0u, v);
}

// Fused refine residual add and weighted RMS norm.
extern "C" __global__ __launch_bounds__(DB_THREADS) void cuda_dflash_refine_norm(
    const void* __restrict__ raw,
    const void* __restrict__ rms,
    const void* __restrict__ delta,
    const void* __restrict__ norm_w,
    void* __restrict__ out,
    u32 picks,
    u32 block,
    u32 k_cand,
    u32 hidden,
    float eps,
    u32 flags) {
    const u32 n = block - 1u;
    const u32 row = blockIdx.x;
    if (row >= picks * n * k_cand) {
        return;
    }
    const u32 tid = threadIdx.x;
    const u32 pn_idx = row / k_cand;
    const u32 t = pn_idx % n;
    const u32 p = pn_idx / n;
    const u32 raw_row = p * block + t + 1u;

    const bool raw_bf16 = (flags & 1u) != 0u;
    const bool rms_bf16 = (flags & 2u) != 0u;
    const bool delta_bf16 = (flags & 4u) != 0u;
    const bool w_bf16 = (flags & 8u) != 0u;
    const bool out_bf16 = (flags & 16u) != 0u;
    const bool mul_bf16 = (flags & 32u) != 0u;
    const bool add_bf16 = (flags & 64u) != 0u;

    const float s = db_ld1(rms, static_cast<u64>(raw_row), rms_bf16);
    const u64 raw_base = static_cast<u64>(raw_row) * static_cast<u64>(hidden);
    const u64 row_base = static_cast<u64>(row) * static_cast<u64>(hidden);

    __shared__ float smem[DB_WARPS];
    float sq = 0.0f;
    for (u32 c = tid * 4u; c < hidden; c += DB_THREADS * 4u) {
        float4 rv = db_ld4(raw, raw_base + c, raw_bf16);
        float4 dv = db_ld4(delta, row_base + c, delta_bf16);
        float4 xv = db_mul_add(rv, dv, s, mul_bf16, add_bf16);
        sq = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, fmaf(xv.w, xv.w, sq))));
    }
    const float inv = rsqrtf(db_block_sum(sq, smem) / static_cast<float>(hidden) + eps);
    for (u32 c = tid * 4u; c < hidden; c += DB_THREADS * 4u) {
        float4 rv = db_ld4(raw, raw_base + c, raw_bf16);
        float4 dv = db_ld4(delta, row_base + c, delta_bf16);
        float4 xv = db_mul_add(rv, dv, s, mul_bf16, add_bf16);
        float4 wv = db_ld4(norm_w, static_cast<u64>(c), w_bf16);
        db_st4(out, row_base + c, out_bf16,
               make_float4(xv.x * (inv * wv.x), xv.y * (inv * wv.y),
                           xv.z * (inv * wv.z), xv.w * (inv * wv.w)));
    }
}

// Warp-reduced BF16/F32 batched row dot product.
extern "C" __global__ __launch_bounds__(DB_THREADS) void cuda_dflash_dot(
    const void* __restrict__ x,
    const void* __restrict__ w,
    void* __restrict__ out,
    u32 batches,
    u32 m,
    u32 n,
    u32 k,
    u32 x_div,
    u32 flags) {
    const u32 warp = threadIdx.x >> 5u;
    const u32 lane = threadIdx.x & 31u;
    const u32 out_idx = blockIdx.x * DB_WARPS + warp;
    if (out_idx >= batches * m * n) {
        return;
    }
    const u32 mn = m * n;
    const u32 b = out_idx / mn;
    const u32 rem = out_idx - b * mn;
    const u32 mi = rem / n;
    const u32 ni = rem - mi * n;
    const u32 x_row = (b * m + mi) / x_div;
    const u32 w_row = b * n + ni;

    const bool x_bf16 = (flags & 1u) != 0u;
    const bool w_bf16 = (flags & 2u) != 0u;
    const bool out_bf16 = (flags & 4u) != 0u;
    const u64 x_base = static_cast<u64>(x_row) * static_cast<u64>(k);
    const u64 w_base = static_cast<u64>(w_row) * static_cast<u64>(k);

    float acc = 0.0f;
    for (u32 c = lane * 4u; c < k; c += 128u) {
        float4 xv = db_ld4(x, x_base + c, x_bf16);
        float4 wv = db_ld4(w, w_base + c, w_bf16);
        acc = fmaf(xv.x, wv.x, fmaf(xv.y, wv.y, fmaf(xv.z, wv.z, fmaf(xv.w, wv.w, acc))));
    }
    acc = db_warp_sum(acc);
    if (lane == 0u) {
        db_st1(out, static_cast<u64>(out_idx), out_bf16, acc);
    }
}

// Warp-reduced BF16/F32 batched dot with fused table gather.
extern "C" __global__ __launch_bounds__(DB_THREADS) void cuda_dflash_gather_dot(
    const void* __restrict__ x,
    const void* __restrict__ table,
    const u32* __restrict__ ids,
    void* __restrict__ out,
    u32 batches,
    u32 m,
    u32 n,
    u32 k,
    u32 x_div,
    u32 vocab,
    u32 first,
    u32 flags) {
    const u32 warp = threadIdx.x >> 5u;
    const u32 lane = threadIdx.x & 31u;
    const u32 out_idx = blockIdx.x * DB_WARPS + warp;
    if (out_idx >= batches * m * n) {
        return;
    }
    const u32 mn = m * n;
    const u32 b = out_idx / mn;
    const u32 rem = out_idx - b * mn;
    const u32 mi = rem / n;
    const u32 ni = rem - mi * n;
    const u32 id = ids[b * n + ni];
    const bool out_bf16 = (flags & 4u) != 0u;
    if (id < first || (id - first) >= vocab) {
        if (lane == 0u) {
            db_st1(out, static_cast<u64>(out_idx), out_bf16, 0.0f);
        }
        return;
    }
    const u32 x_row = (b * m + mi) / x_div;
    const u32 w_row = id - first;
    const bool x_bf16 = (flags & 1u) != 0u;
    const bool w_bf16 = (flags & 2u) != 0u;
    const u64 x_base = static_cast<u64>(x_row) * static_cast<u64>(k);
    const u64 w_base = static_cast<u64>(w_row) * static_cast<u64>(k);

    float acc = 0.0f;
    for (u32 c = lane * 4u; c < k; c += 128u) {
        float4 xv = db_ld4(x, x_base + c, x_bf16);
        float4 wv = db_ld4(table, w_base + c, w_bf16);
        acc = fmaf(xv.x, wv.x, fmaf(xv.y, wv.y, fmaf(xv.z, wv.z, fmaf(xv.w, wv.w, acc))));
    }
    acc = db_warp_sum(acc);
    if (lane == 0u) {
        db_st1(out, static_cast<u64>(out_idx), out_bf16, acc);
    }
}

#endif  // defined(TESSERA_CUDA)
