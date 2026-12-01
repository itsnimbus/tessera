// Wave32 CUDA and HIP fused MoE router and top-k kernels.

#include <tessera/1/core>

using namespace tessera;

// The rule defines TESSERA_LANES and each ROUTE_ name here.
#if defined(TESSERA_CUDA) || defined(TESSERA_HIP)

namespace {

constexpr u32 ROUTE_WIDE_THREADS = ROUTE_WIDE_WARPS * 32u;

// Value of `v` held by `lane` in this wave.
TESSERA_FN float route_lane(float v, u32 lane) {
#if defined(TESSERA_CUDA)
    return __shfl_sync(0xffffffffu, v, static_cast<int>(lane));
#else
    return __builtin_bit_cast(
        float, __builtin_amdgcn_ds_bpermute(int(lane << 2u), __builtin_bit_cast(int, v)));
#endif
}

TESSERA_FN float route_neg_inf() {
    return __uint_as_float(0xff800000u);
}

TESSERA_FN float route_bias_at(const u8* bias, u32 idx, u32 bias_bf16) {
    if (bias_bf16 != 0u) {
        return prim::from_bf16(reinterpret_cast<const u16*>(bias)[idx]);
    }
    return reinterpret_cast<const float*>(bias)[idx];
}

TESSERA_FN float route_score_at(const float* scores, u64 idx, u32 scores_bf16) {
    if (scores_bf16 != 0u) {
        return prim::from_bf16(reinterpret_cast<const u16*>(scores)[idx]);
    }
    return scores[idx];
}

TESSERA_FN float route_add_bias(
    float sc, const u8* bias, u32 idx, u32 bias_bf16, u32 add_bf16) {
    float v = sc + route_bias_at(bias, idx, bias_bf16);
    return (add_bf16 != 0u) ? prim::round_bf16(v) : v;
}

TESSERA_FN void route_store_gate(float* out_gates, u64 idx, float v, u32 out_bf16) {
    if (out_bf16 != 0u) {
        reinterpret_cast<u16*>(out_gates)[idx] = prim::to_bf16(v);
    } else {
        out_gates[idx] = v;
    }
}

TESSERA_FN void route_store_norm_gate(
    float* out_gates, u64 idx, float sc, float sum, float route_scale, u32 unit_bf16,
    u32 out_bf16) {
    float g = sc / sum;
    if (unit_bf16 != 0u) g = prim::round_bf16(g);
    route_store_gate(out_gates, idx, g * route_scale, out_bf16);
}

TESSERA_FN bool route_better(float av, u32 ai, float bv, u32 bi) {
    return (av > bv) || (av == bv && ai < bi);
}

// Reduces (val, idx) across a wave32 with lowest-index tie break.
TESSERA_FN void route_wave_best(float& val, u32& idx) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
#if defined(TESSERA_CUDA)
        float ov = __shfl_xor_sync(0xffffffffu, val, mask);
        u32 oi = __shfl_xor_sync(0xffffffffu, idx, mask);
#else
        float ov = __shfl_xor(val, mask);
        u32 oi = __shfl_xor(idx, mask);
#endif
        if (route_better(ov, oi, val, idx)) {
            val = ov;
            idx = oi;
        }
    }
}

}  // namespace

// Shared kernel parameter list for all router entry points.
#define ROUTE_PARAMS                                                      \
    const float* scores, const u8* bias, float* out_gates, u32* out_ids,  \
    float route_scale, u32 rows, u32 width, u32 k, u32 first, u32 whole,  \
    u32 has_bias, u32 bias_bf16, u32 route_mode, u32 write_ids

namespace {

template <bool EXT_BF16>
TESSERA_FN void route_wave_body(ROUTE_PARAMS) {
    u32 scores_bf16 = 0u;
    u32 out_bf16 = 0u;
    u32 add_bf16 = 0u;
    u32 unit_bf16 = 0u;
    if constexpr (EXT_BF16) {
        scores_bf16 = (route_mode >> 8u) & 1u;
        out_bf16 = (route_mode >> 9u) & 1u;
        add_bf16 = (route_mode >> 10u) & 1u;
        unit_bf16 = (route_mode >> 11u) & 1u;
        route_mode &= 0xffu;
    }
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
            float sc = route_score_at(scores, base + idx, scores_bf16);
            reg_sc[j] = sc;
            reg_val[j] = (has_bias != 0u)
                ? route_add_bias(sc, bias, idx, bias_bf16, add_bf16)
                : sc;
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
        float win_sc = route_lane(my_sc, win_lane);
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
        sum = route_lane(sum, 0u);
        prim::block_sync();
        if (lane < k) {
            route_store_norm_gate(
                out_gates, out_base + lane, sm_sc[lane], sum, route_scale, unit_bf16, out_bf16);
        }
    }
}

}  // namespace

// Register-resident 1-wave/row fused router or top-k for narrow F32 rows.
extern "C" __global__ __launch_bounds__(TESSERA_LANES) void rocm_route_wave(ROUTE_PARAMS) {
    route_wave_body<false>(
        scores, bias, out_gates, out_ids, route_scale, rows, width, k, first, whole, has_bias,
        bias_bf16, route_mode, write_ids);
}

// 1-wave/row fused router or top-k for narrow BF16 rows.
extern "C" __global__ __launch_bounds__(TESSERA_LANES) void rocm_route_wave_bf16(ROUTE_PARAMS) {
    route_wave_body<true>(
        scores, bias, out_gates, out_ids, route_scale, rows, width, k, first, whole, has_bias,
        bias_bf16, route_mode, write_ids);
}

// Safe launch bound across wave512_warps 1..=8 (max 256 threads).
constexpr u32 ROUTE_WAVE512_MAX_WARPS = ROUTE_WAVE512_WARPS > 8u ? ROUTE_WAVE512_WARPS : 8u;

// Register-resident 1-wave/row router for 256 < width <= 512.
extern "C" __global__ __launch_bounds__(ROUTE_WAVE512_MAX_WARPS * TESSERA_LANES) void
rocm_route_wave512(ROUTE_PARAMS) {
    u32 scores_bf16 = (route_mode >> 8u) & 1u;
    u32 out_bf16 = (route_mode >> 9u) & 1u;
    u32 add_bf16 = (route_mode >> 10u) & 1u;
    u32 unit_bf16 = (route_mode >> 11u) & 1u;
    route_mode &= 0xffu;

    u32 warp = threadIdx.x >> 5u;
    u32 lane = threadIdx.x & 31u;
    u32 row = blockIdx.x * (blockDim.x >> 5u) + warp;
    if (row >= rows) return;

    float neg_inf = route_neg_inf();
    u64 base = u64(row) * width;
    float reg_val[16];
    bool fast512 = (width == 512u) && (scores_bf16 != 0u) && (has_bias == 0u)
        && ((reinterpret_cast<u64>(scores) & 15u) == 0u);

    if (fast512) {
        const u16* s16 = reinterpret_cast<const u16*>(scores) + base;
        #pragma unroll
        for (u32 h = 0u; h < 2u; h++) {
            u32 off = (h << 8u) + (lane << 3u);
            uint4 v = *reinterpret_cast<const uint4*>(s16 + off);
            u32 words[4] = {v.x, v.y, v.z, v.w};
            #pragma unroll
            for (u32 w = 0u; w < 4u; w++) {
                reg_val[(h << 3u) + (w << 1u)] = prim::from_bf16(u16(words[w] & 0xffffu));
                reg_val[(h << 3u) + (w << 1u) + 1u] = prim::from_bf16(u16(words[w] >> 16u));
            }
        }
    } else {
        #pragma unroll
        for (u32 j = 0u; j < 16u; j++) {
            u32 idx = j * 32u + lane;
            if (idx < width) {
                float sc = route_score_at(scores, base + idx, scores_bf16);
                reg_val[j] = (has_bias != 0u)
                    ? route_add_bias(sc, bias, idx, bias_bf16, add_bf16)
                    : sc;
            } else {
                reg_val[j] = neg_inf;
            }
        }
    }

    u64 out_base = u64(row) * k;
    float my_gate_sc = 0.0f;
    float sum = 0.0f;

    for (u32 p = 0u; p < k; p++) {
        float bv = neg_inf;
        u32 bi = 0xffffffffu;
        if (fast512) {
            #pragma unroll
            for (u32 j = 0u; j < 16u; j++) {
                u32 idx = ((j >> 3u) << 8u) | (lane << 3u) | (j & 7u);
                float v = reg_val[j];
                if (v > neg_inf && route_better(v, idx, bv, bi)) {
                    bv = v;
                    bi = idx;
                }
            }
        } else {
            #pragma unroll
            for (u32 j = 0u; j < 16u; j++) {
                u32 idx = j * 32u + lane;
                float v = reg_val[j];
                if (v > neg_inf && route_better(v, idx, bv, bi)) {
                    bv = v;
                    bi = idx;
                }
            }
        }
        route_wave_best(bv, bi);

        if (bi < width) {
            u32 win_lane = fast512 ? ((bi >> 3u) & 31u) : (bi & 31u);
            u32 win_slot = fast512 ? (((bi >> 8u) << 3u) | (bi & 7u)) : (bi >> 5u);
            if (lane == win_lane) {
                #pragma unroll
                for (u32 j = 0u; j < 16u; j++) {
                    if (j == win_slot) reg_val[j] = neg_inf;
                }
            }
        }

        if (route_mode != 0u) {
            float wsc = 0.0f;
            if (bi < width) {
                if (has_bias == 0u) {
                    wsc = bv;
                } else {
                    float raw = (lane == 0u) ? route_score_at(scores, base + bi, scores_bf16) : 0.0f;
                    wsc = route_lane(raw, 0u);
                }
            }
            if (lane == p) my_gate_sc = wsc;
            if (lane == 0u) sum += wsc;
        }
        if (lane == 0u && write_ids != 0u) {
            out_ids[out_base + p] = (bi < width) ? (first + bi) : whole;
        }
    }

    if (route_mode != 0u) {
        sum = route_lane(sum, 0u);
        if (lane < k) {
            route_store_norm_gate(
                out_gates, out_base + lane, my_gate_sc, sum, route_scale, unit_bf16, out_bf16);
        }
    }
}

#define ROUTE_WIDE_ENTRY(NAME, EXT_BF16)                                                        \
extern "C" __global__ __launch_bounds__(ROUTE_WIDE_WARPS * TESSERA_LANES) void NAME(            \
    ROUTE_PARAMS) {                                                                             \
    u32 scores_bf16 = (EXT_BF16) ? ((route_mode >> 8u) & 1u) : 0u;                              \
    u32 out_bf16 = (EXT_BF16) ? ((route_mode >> 9u) & 1u) : 0u;                                 \
    u32 add_bf16 = (EXT_BF16) ? ((route_mode >> 10u) & 1u) : 0u;                                \
    u32 unit_bf16 = (EXT_BF16) ? ((route_mode >> 11u) & 1u) : 0u;                               \
    if (EXT_BF16) route_mode &= 0xffu;                                                          \
    u32 row = blockIdx.x;                                                                       \
    if (row >= rows) return;                                                                    \
    __shared__ float sm_v[ROUTE_WIDE_WARPS];                                                    \
    __shared__ u32 sm_i[ROUTE_WIDE_WARPS];                                                      \
    __shared__ u32 sm_pick[ROUTE_MAX_K];                                                        \
    __shared__ float sm_sc[ROUTE_MAX_K];                                                        \
    u32 tid = threadIdx.x;                                                                      \
    u32 warp = tid >> 5u;                                                                       \
    u32 lane = tid & 31u;                                                                       \
    float neg_inf = route_neg_inf();                                                            \
    u64 base = u64(row) * width;                                                                \
    for (u32 p = 0u; p < k; p++) {                                                              \
        float bv = neg_inf;                                                                     \
        u32 bi = 0xffffffffu;                                                                   \
        for (u32 idx = tid; idx < width; idx += ROUTE_WIDE_THREADS) {                           \
            bool used = false;                                                                  \
            for (u32 prev = 0u; prev < p; prev++) {                                             \
                if (sm_pick[prev] == idx) {                                                     \
                    used = true;                                                                \
                    break;                                                                      \
                }                                                                               \
            }                                                                                   \
            if (!used) {                                                                        \
                float sc = (EXT_BF16) ? route_score_at(scores, base + idx, scores_bf16)         \
                                      : scores[base + idx];                                     \
                float v = sc;                                                                   \
                if (has_bias != 0u) {                                                           \
                    v = (EXT_BF16) ? route_add_bias(sc, bias, idx, bias_bf16, add_bf16)         \
                                   : (sc + route_bias_at(bias, idx, bias_bf16));                \
                }                                                                               \
                if (v > neg_inf && route_better(v, idx, bv, bi)) {                              \
                    bv = v;                                                                     \
                    bi = idx;                                                                   \
                }                                                                               \
            }                                                                                   \
        }                                                                                       \
        route_wave_best(bv, bi);                                                                \
        if (lane == 0u) {                                                                       \
            sm_v[warp] = bv;                                                                    \
            sm_i[warp] = bi;                                                                    \
        }                                                                                       \
        prim::block_sync();                                                                     \
        if (warp == 0u) {                                                                       \
            float wv = (lane < ROUTE_WIDE_WARPS) ? sm_v[lane] : neg_inf;                        \
            u32 wi = (lane < ROUTE_WIDE_WARPS) ? sm_i[lane] : 0xffffffffu;                      \
            route_wave_best(wv, wi);                                                            \
            if (lane == 0u) {                                                                   \
                sm_pick[p] = wi;                                                                \
                sm_sc[p] = (wi < width)                                                         \
                    ? ((EXT_BF16) ? route_score_at(scores, base + wi, scores_bf16)              \
                                  : scores[base + wi])                                          \
                    : 0.0f;                                                                     \
            }                                                                                   \
        }                                                                                       \
        prim::block_sync();                                                                     \
    }                                                                                           \
    if (tid == 0u && route_mode != 0u) {                                                        \
        float sum = 0.0f;                                                                       \
        for (u32 p = 0u; p < k; p++) sum += sm_sc[p];                                           \
        sm_v[0] = sum;                                                                          \
    }                                                                                           \
    prim::block_sync();                                                                         \
    if (tid < k) {                                                                              \
        u64 out_base = u64(row) * k;                                                            \
        u32 wi = sm_pick[tid];                                                                  \
        if (write_ids != 0u) out_ids[out_base + tid] = (wi < width) ? (first + wi) : whole;     \
        if (route_mode != 0u) {                                                                 \
            if (EXT_BF16) {                                                                     \
                route_store_norm_gate(                                                          \
                    out_gates, out_base + tid, sm_sc[tid], sm_v[0], route_scale, unit_bf16,     \
                    out_bf16);                                                                  \
            } else {                                                                            \
                out_gates[out_base + tid] = (sm_sc[tid] / sm_v[0]) * route_scale;               \
            }                                                                                   \
        }                                                                                       \
    }                                                                                           \
}

// Streaming fused router or top-k for arbitrary F32 width.
ROUTE_WIDE_ENTRY(rocm_route_wide, false)

// Streaming fused router or top-k for wide BF16 rows.
ROUTE_WIDE_ENTRY(rocm_route_wide_bf16, true)

#endif
