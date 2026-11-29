// Wave32 HIP fused dual-RMS concat and cross-pass gate kernels.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_HIP)

namespace {

constexpr u32 GATE_THREADS = 256u;
constexpr u32 GATE_WARPS = GATE_THREADS / 32u;
constexpr u32 GATE_MAX_REG = 16u;

TESSERA_FN float gate_sum_block(float* sm, float val) {
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor(val, mask);
    }
    if (lane == 0u) {
        sm[warp] = val;
    }
    prim::block_sync();
    if (warp == 0u) {
        float wv = (lane < GATE_WARPS) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int mask = 4; mask > 0; mask >>= 1) {
            wv += __shfl_xor(wv, mask);
        }
        if (lane == 0u) {
            sm[0] = wv;
        }
    }
    prim::block_sync();
    return sm[0];
}

TESSERA_FN float gate_weight_at(const u8* w, u32 idx, u32 w_bf16) {
    if (w_bf16 != 0u) {
        return prim::from_bf16(reinterpret_cast<const u16*>(w)[idx]);
    }
    return reinterpret_cast<const float*>(w)[idx];
}

TESSERA_FN float gate_eval(
    const float* h,
    const float* a,
    const float* b,
    const float* fg,
    const float* mg,
    u64 h_base,
    u64 m_base,
    u64 row_base,
    u32 idx,
    float scale_a,
    u32 mode) {
    float hv = h[h_base + idx];
    if (mode == 0u) {
        return hv + scale_a * a[row_base + idx] + b[row_base + idx];
    }
    float mv = a[m_base + idx];
    float fv = fg[row_base + idx];
    float gv = mg[row_base + idx];
    if (mode == 2u) {
        fv = tanhf(fv);
        gv = tanhf(gv);
    }
    return hv + scale_a * (hv * fv) + mv * gv;
}

}  // namespace

// Fuses rms(a) and rms(b) directly into concatenated output rows.
extern "C" __global__ __launch_bounds__(256) void rocm_rms_concat_k(
    const float* a,
    const float* b,
    float* out,
    float eps_a,
    float eps_b,
    u32 rows,
    u32 w_a,
    u32 w_b,
    u32 stride_a,
    u32 off_a,
    u32 stride_b,
    u32 off_b) {
    u32 row = blockIdx.x >> 1u;
    u32 side = blockIdx.x & 1u;
    if (row >= rows) return;

    __shared__ float sm[GATE_WARPS];
    u32 tid = threadIdx.x;
    const float* src = (side == 0u) ? a : b;
    u32 w = (side == 0u) ? w_a : w_b;
    float eps = (side == 0u) ? eps_a : eps_b;
    u64 src_base = (side == 0u)
        ? (u64(row) * stride_a + off_a)
        : (u64(row) * stride_b + off_b);
    u64 out_base = u64(row) * (w_a + w_b) + ((side == 0u) ? 0u : w_a);

    float sum = 0.0f;
    if (w <= GATE_THREADS * GATE_MAX_REG) {
        float reg[GATE_MAX_REG];
        #pragma unroll
        for (u32 j = 0u; j < GATE_MAX_REG; j++) {
            u32 idx = j * GATE_THREADS + tid;
            float v = (idx < w) ? src[src_base + idx] : 0.0f;
            reg[j] = v;
            sum += v * v;
        }
        float inv = rsqrtf(gate_sum_block(sm, sum) / float(w) + eps);
        #pragma unroll
        for (u32 j = 0u; j < GATE_MAX_REG; j++) {
            u32 idx = j * GATE_THREADS + tid;
            if (idx < w) {
                out[out_base + idx] = reg[j] * inv;
            }
        }
    } else {
        for (u32 idx = tid; idx < w; idx += GATE_THREADS) {
            float v = src[src_base + idx];
            sum += v * v;
        }
        float inv = rsqrtf(gate_sum_block(sm, sum) / float(w) + eps);
        for (u32 idx = tid; idx < w; idx += GATE_THREADS) {
            out[out_base + idx] = src[src_base + idx] * inv;
        }
    }
}

// Fuses cross-pass gate blend and trailing weighted RMS norm.
extern "C" __global__ __launch_bounds__(256) void rocm_gate_norm_k(
    const float* h,
    const float* a,
    const float* b,
    const float* fg,
    const float* mg,
    const u8* norm_w,
    float* out,
    float scale_a,
    float eps,
    u32 rows,
    u32 width,
    u32 stride_h,
    u32 off_h,
    u32 stride_m,
    u32 off_m,
    u32 mode,
    u32 w_bf16) {
    u32 row = blockIdx.x;
    if (row >= rows) return;

    __shared__ float sm[GATE_WARPS];
    u32 tid = threadIdx.x;
    u64 row_base = u64(row) * width;
    u64 h_base = u64(row) * stride_h + off_h;
    u64 m_base = u64(row) * stride_m + off_m;

    float sum = 0.0f;
    if (width <= GATE_THREADS * GATE_MAX_REG) {
        float reg[GATE_MAX_REG];
        #pragma unroll
        for (u32 j = 0u; j < GATE_MAX_REG; j++) {
            u32 idx = j * GATE_THREADS + tid;
            float v = (idx < width)
                ? gate_eval(h, a, b, fg, mg, h_base, m_base, row_base, idx, scale_a, mode)
                : 0.0f;
            reg[j] = v;
            sum += v * v;
        }
        float inv = rsqrtf(gate_sum_block(sm, sum) / float(width) + eps);
        #pragma unroll
        for (u32 j = 0u; j < GATE_MAX_REG; j++) {
            u32 idx = j * GATE_THREADS + tid;
            if (idx < width) {
                out[row_base + idx] = reg[j] * inv * gate_weight_at(norm_w, idx, w_bf16);
            }
        }
    } else {
        for (u32 idx = tid; idx < width; idx += GATE_THREADS) {
            float v = gate_eval(h, a, b, fg, mg, h_base, m_base, row_base, idx, scale_a, mode);
            sum += v * v;
        }
        float inv = rsqrtf(gate_sum_block(sm, sum) / float(width) + eps);
        for (u32 idx = tid; idx < width; idx += GATE_THREADS) {
            float v = gate_eval(h, a, b, fg, mg, h_base, m_base, row_base, idx, scale_a, mode);
            out[row_base + idx] = v * inv * gate_weight_at(norm_w, idx, w_bf16);
        }
    }
}

// Fuses standalone cross-pass gate blend without trailing RMS norm.
extern "C" __global__ __launch_bounds__(256) void rocm_gate_blend_k(
    const float* h,
    const float* a,
    const float* b,
    const float* fg,
    const float* mg,
    float* out,
    float scale_a,
    u32 rows,
    u32 width,
    u32 stride_h,
    u32 off_h,
    u32 stride_m,
    u32 off_m,
    u32 mode) {
    u64 gid = u64(blockIdx.x) * GATE_THREADS + threadIdx.x;
    u64 total = u64(rows) * width;
    if (gid >= total) return;

    u32 row = u32(gid / width);
    u32 idx = u32(gid % width);
    u64 row_base = u64(row) * width;
    u64 h_base = u64(row) * stride_h + off_h;
    u64 m_base = u64(row) * stride_m + off_m;
    out[gid] = gate_eval(h, a, b, fg, mg, h_base, m_base, row_base, idx, scale_a, mode);
}

#endif  // defined(TESSERA_HIP)
