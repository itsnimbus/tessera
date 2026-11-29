// Fused ROCm wave32 BF16 lm_head + optional softcap + block argmax.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_HIP)

#define LM_THREADS 128u
#define LM_WARPS 4u
#define LM_COLS 64u
#define LM_MAX_M 8u
#define LM_FIN_THREADS 256u
#define LM_FIN_WARPS 8u

TESSERA_FN float lm_neg_inf() {
    return -__builtin_huge_valf();
}

TESSERA_FN void lm_update(float v, u32 i, float& best, u32& arg) {
    bool better = (v > best) || (v == best && i < arg);
    if (better) {
        best = v;
        arg = i;
    }
}

TESSERA_FN float lm_wave_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down(v, off, 32);
    }
    return v;
}

TESSERA_FN void lm_wave_best(float& v, u32& i, int lim) {
    for (int off = lim; off > 0; off >>= 1) {
        float ov = __shfl_down(v, off, 32);
        u32 oi = __shfl_down(i, off, 32);
        lm_update(ov, oi, v, i);
    }
}

TESSERA_FN float lm_bf16_dot8(
    const float* x_row, u32 k_off, uint4 wv, u32 x_bf16) {
    u32 w0 = wv.x, w1 = wv.y, w2 = wv.z, w3 = wv.w;
    float w_f[8];
    w_f[0] = prim::from_bf16(static_cast<u16>(w0 & 0xFFFFu));
    w_f[1] = prim::from_bf16(static_cast<u16>(w0 >> 16u));
    w_f[2] = prim::from_bf16(static_cast<u16>(w1 & 0xFFFFu));
    w_f[3] = prim::from_bf16(static_cast<u16>(w1 >> 16u));
    w_f[4] = prim::from_bf16(static_cast<u16>(w2 & 0xFFFFu));
    w_f[5] = prim::from_bf16(static_cast<u16>(w2 >> 16u));
    w_f[6] = prim::from_bf16(static_cast<u16>(w3 & 0xFFFFu));
    w_f[7] = prim::from_bf16(static_cast<u16>(w3 >> 16u));
    if (x_bf16 == 0u) {
        const float4* xp = reinterpret_cast<const float4*>(x_row + k_off);
        float4 a = xp[0];
        float4 b = xp[1];
        return a.x * w_f[0] + a.y * w_f[1] + a.z * w_f[2] + a.w * w_f[3] +
               b.x * w_f[4] + b.y * w_f[5] + b.z * w_f[6] + b.w * w_f[7];
    }
    const uint4* xp = reinterpret_cast<const uint4*>(
        reinterpret_cast<const u16*>(x_row) + k_off);
    uint4 xv = xp[0];
    return prim::from_bf16(static_cast<u16>(xv.x & 0xFFFFu)) * w_f[0] +
           prim::from_bf16(static_cast<u16>(xv.x >> 16u)) * w_f[1] +
           prim::from_bf16(static_cast<u16>(xv.y & 0xFFFFu)) * w_f[2] +
           prim::from_bf16(static_cast<u16>(xv.y >> 16u)) * w_f[3] +
           prim::from_bf16(static_cast<u16>(xv.z & 0xFFFFu)) * w_f[4] +
           prim::from_bf16(static_cast<u16>(xv.z >> 16u)) * w_f[5] +
           prim::from_bf16(static_cast<u16>(xv.w & 0xFFFFu)) * w_f[6] +
           prim::from_bf16(static_cast<u16>(xv.w >> 16u)) * w_f[7];
}

// Stage 1: fused BF16 matmul, softcap, and block argmax.
extern "C" __global__ void rocm_lmhead_part(
    const u8* x,
    const u16* w,
    u32* out_pairs,
    u32 rows,
    u32 width,
    u32 k,
    u32 parts,
    u32 x_bf16,
    float cap) {
    u32 part = blockIdx.x;
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 col_start = part * LM_COLS;
    u32 k8 = k >> 3u;
    unsigned long long x_stride =
        static_cast<unsigned long long>(k) * (x_bf16 != 0u ? 2ull : 4ull);

    float best_v[LM_MAX_M];
    u32 best_i[LM_MAX_M];
    for (u32 m = 0u; m < LM_MAX_M; ++m) {
        best_v[m] = lm_neg_inf();
        best_i[m] = width;
    }

    float inv_cap = (cap > 0.0f) ? (1.0f / cap) : 0.0f;
    for (u32 c_off = warp; c_off < LM_COLS; c_off += LM_WARPS) {
        u32 col = col_start + c_off;
        if (col >= width) break;
        const uint4* w_row = reinterpret_cast<const uint4*>(
            w + static_cast<unsigned long long>(col) * static_cast<unsigned long long>(k));
        float acc[LM_MAX_M];
        for (u32 m = 0u; m < LM_MAX_M; ++m) acc[m] = 0.0f;
        for (u32 j = lane; j < k8; j += 32u) {
            uint4 wv = w_row[j];
            u32 k_off = j << 3u;
            for (u32 m = 0u; m < rows; ++m) {
                const float* xr = reinterpret_cast<const float*>(x + m * x_stride);
                acc[m] += lm_bf16_dot8(xr, k_off, wv, x_bf16);
            }
        }
        for (u32 m = 0u; m < rows; ++m) {
            float sum = lm_wave_sum(acc[m]);
            if (lane == 0u) {
                if (cap > 0.0f) sum = cap * tanhf(sum * inv_cap);
                lm_update(sum, col, best_v[m], best_i[m]);
            }
        }
    }

    __shared__ float sm_v[LM_MAX_M * LM_WARPS];
    __shared__ u32 sm_i[LM_MAX_M * LM_WARPS];
    if (lane == 0u) {
        for (u32 m = 0u; m < rows; ++m) {
            sm_v[m * LM_WARPS + warp] = best_v[m];
            sm_i[m * LM_WARPS + warp] = best_i[m];
        }
    }
    __syncthreads();

    if (warp == 0u && lane < rows) {
        u32 m = lane;
        float bv = lm_neg_inf();
        u32 bi = width;
        for (u32 w_id = 0u; w_id < LM_WARPS; ++w_id) {
            lm_update(sm_v[m * LM_WARPS + w_id], sm_i[m * LM_WARPS + w_id], bv, bi);
        }
        unsigned long long dst =
            (static_cast<unsigned long long>(m) * static_cast<unsigned long long>(parts) +
             static_cast<unsigned long long>(part)) * 2ull;
        out_pairs[dst + 0ull] = __float_as_uint(bv);
        out_pairs[dst + 1ull] = bi;
    }
}

// Stage 2: reduces block pairs to token IDs.
extern "C" __global__ void rocm_lmhead_fin(
    const u32* pairs,
    u32* out,
    u32 rows,
    u32 width,
    u32 parts,
    u32 first,
    u32 whole) {
    u32 row = blockIdx.x;
    if (row >= rows) return;
    u32 tid = threadIdx.x;
    u32 lane = tid & 31u;
    u32 warp = tid >> 5u;
    const u32* row_pairs =
        pairs + static_cast<unsigned long long>(row) * static_cast<unsigned long long>(parts) * 2ull;

    float best = lm_neg_inf();
    u32 arg = width;
    for (u32 p = tid; p < parts; p += LM_FIN_THREADS) {
        float v = __uint_as_float(row_pairs[p * 2u + 0u]);
        u32 idx = row_pairs[p * 2u + 1u];
        if (idx < width) lm_update(v, idx, best, arg);
    }

    __shared__ float sm_v[LM_FIN_WARPS];
    __shared__ u32 sm_i[LM_FIN_WARPS];
    lm_wave_best(best, arg, 16);
    if (lane == 0u) {
        sm_v[warp] = best;
        sm_i[warp] = arg;
    }
    __syncthreads();
    if (warp == 0u) {
        best = (lane < LM_FIN_WARPS) ? sm_v[lane] : lm_neg_inf();
        arg = (lane < LM_FIN_WARPS) ? sm_i[lane] : width;
        lm_wave_best(best, arg, 4);
        if (lane == 0u) {
            out[row] = (arg < width) ? (first + arg) : (whole > 0u ? 0u : first);
        }
    }
}

#endif
