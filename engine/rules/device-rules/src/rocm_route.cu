// Wave32 HIP fused MoE top-k router and small-width top-k kernels.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_HIP)

namespace {

constexpr u32 ROUTE_MAX_K = 32u;
constexpr u32 ROUTE_REG_W = 256u;
constexpr u32 ROUTE_PER_LANE = ROUTE_REG_W / 32u;
constexpr u32 ROUTE_WIDE_THREADS = 256u;
constexpr u32 ROUTE_WIDE_WARPS = ROUTE_WIDE_THREADS / 32u;

TESSERA_FN float route_neg_inf() {
    return __uint_as_float(0xff800000u);
}

TESSERA_FN float route_bias_at(const u8* bias, u32 idx, u32 bias_bf16) {
    if (bias_bf16 != 0u) {
        return prim::from_bf16(reinterpret_cast<const u16*>(bias)[idx]);
    }
    return reinterpret_cast<const float*>(bias)[idx];
}

TESSERA_FN bool route_better(float av, u32 ai, float bv, u32 bi) {
    return (av > bv) || (av == bv && ai < bi);
}

// Reduces (val, idx) across a wave32 with lowest-index tie break.
TESSERA_FN void route_wave_best(float& val, u32& idx) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        float ov = __shfl_xor(val, mask);
        u32 oi = __shfl_xor(idx, mask);
        if (route_better(ov, oi, val, idx)) {
            val = ov;
            idx = oi;
        }
    }
}

}  // namespace

// Register-resident 1-wave/row fused router or top-k for width <= 256.
extern "C" __global__ __launch_bounds__(32) void rocm_route_wave(
    const float* scores,
    const u8* bias,
    float* out_gates,
    u32* out_ids,
    float route_scale,
    u32 rows,
    u32 width,
    u32 k,
    u32 first,
    u32 whole,
    u32 has_bias,
    u32 bias_bf16,
    u32 route_mode,
    u32 write_ids) {
    u32 row = blockIdx.x;
    if (row >= rows) return;

    u32 lane = threadIdx.x;
    float neg_inf = route_neg_inf();
    u64 base = u64(row) * width;

    float reg_val[ROUTE_PER_LANE];
    float reg_sc[ROUTE_PER_LANE];
    #pragma unroll
    for (u32 j = 0u; j < ROUTE_PER_LANE; j++) {
        u32 idx = j * 32u + lane;
        if (idx < width) {
            float sc = scores[base + idx];
            reg_sc[j] = sc;
            reg_val[j] = (has_bias != 0u) ? (sc + route_bias_at(bias, idx, bias_bf16)) : sc;
        } else {
            reg_sc[j] = 0.0f;
            reg_val[j] = neg_inf;
        }
    }

    __shared__ float sm_sc[ROUTE_MAX_K];
    u64 out_base = u64(row) * k;
    float sum = 0.0f;

    for (u32 p = 0u; p < k; p++) {
        float bv = neg_inf;
        u32 bi = 0xffffffffu;
        #pragma unroll
        for (u32 j = 0u; j < ROUTE_PER_LANE; j++) {
            float v = reg_val[j];
            u32 idx = j * 32u + lane;
            if (v > neg_inf && route_better(v, idx, bv, bi)) {
                bv = v;
                bi = idx;
            }
        }
        route_wave_best(bv, bi);

        u32 win_lane = bi & 31u;
        u32 win_slot = bi >> 5u;
        float my_sc = 0.0f;
        if (bi < width && lane == win_lane) {
            #pragma unroll
            for (u32 j = 0u; j < ROUTE_PER_LANE; j++) {
                if (j == win_slot) {
                    my_sc = reg_sc[j];
                    reg_val[j] = neg_inf;
                }
            }
        }
        float win_sc = __shfl(my_sc, int(win_lane));
        if (lane == 0u) {
            if (write_ids != 0u) {
                out_ids[out_base + p] = (bi < width) ? (first + bi) : whole;
            }
            if (route_mode != 0u) {
                float wsc = (bi < width) ? win_sc : 0.0f;
                sm_sc[p] = wsc;
                sum += wsc;
            }
        }
    }

    if (route_mode != 0u) {
        sum = __shfl(sum, 0);
        prim::block_sync();
        if (lane < k) {
            out_gates[out_base + lane] = (sm_sc[lane] / sum) * route_scale;
        }
    }
}

// Streaming 8-wave/row fused router or top-k for arbitrary width.
extern "C" __global__ __launch_bounds__(256) void rocm_route_wide(
    const float* scores,
    const u8* bias,
    float* out_gates,
    u32* out_ids,
    float route_scale,
    u32 rows,
    u32 width,
    u32 k,
    u32 first,
    u32 whole,
    u32 has_bias,
    u32 bias_bf16,
    u32 route_mode,
    u32 write_ids) {
    u32 row = blockIdx.x;
    if (row >= rows) return;

    __shared__ float sm_v[ROUTE_WIDE_WARPS];
    __shared__ u32 sm_i[ROUTE_WIDE_WARPS];
    __shared__ u32 sm_pick[ROUTE_MAX_K];
    __shared__ float sm_sc[ROUTE_MAX_K];

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    float neg_inf = route_neg_inf();
    u64 base = u64(row) * width;

    for (u32 p = 0u; p < k; p++) {
        float bv = neg_inf;
        u32 bi = 0xffffffffu;
        for (u32 idx = tid; idx < width; idx += ROUTE_WIDE_THREADS) {
            bool used = false;
            for (u32 prev = 0u; prev < p; prev++) {
                if (sm_pick[prev] == idx) {
                    used = true;
                    break;
                }
            }
            if (!used) {
                float v = scores[base + idx];
                if (has_bias != 0u) {
                    v += route_bias_at(bias, idx, bias_bf16);
                }
                if (v > neg_inf && route_better(v, idx, bv, bi)) {
                    bv = v;
                    bi = idx;
                }
            }
        }
        route_wave_best(bv, bi);
        if (lane == 0u) {
            sm_v[warp] = bv;
            sm_i[warp] = bi;
        }
        prim::block_sync();

        if (warp == 0u) {
            float wv = (lane < ROUTE_WIDE_WARPS) ? sm_v[lane] : neg_inf;
            u32 wi = (lane < ROUTE_WIDE_WARPS) ? sm_i[lane] : 0xffffffffu;
            route_wave_best(wv, wi);
            if (lane == 0u) {
                sm_pick[p] = wi;
                sm_sc[p] = (wi < width) ? scores[base + wi] : 0.0f;
            }
        }
        prim::block_sync();
    }

    if (tid == 0u && route_mode != 0u) {
        float sum = 0.0f;
        for (u32 p = 0u; p < k; p++) {
            sum += sm_sc[p];
        }
        sm_v[0] = sum;
    }
    prim::block_sync();

    if (tid < k) {
        u64 out_base = u64(row) * k;
        u32 wi = sm_pick[tid];
        if (write_ids != 0u) {
            out_ids[out_base + tid] = (wi < width) ? (first + wi) : whole;
        }
        if (route_mode != 0u) {
            out_gates[out_base + tid] = (sm_sc[tid] / sm_v[0]) * route_scale;
        }
    }
}

#endif  // defined(TESSERA_HIP)
