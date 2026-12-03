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

TESSERA_FN float route_neg_inf() { return __uint_as_float(0xff800000u); }
TESSERA_FN float route_pos_inf() { return __uint_as_float(0x7f800000u); }
TESSERA_FN float route_nan() { return __uint_as_float(0x7fc00000u); }

TESSERA_FN float route_bias_at(const u8* bias, u32 idx, u32 bias_bf16) {
    return (bias_bf16 != 0u) ? prim::from_bf16(reinterpret_cast<const u16*>(bias)[idx])
                             : reinterpret_cast<const float*>(bias)[idx];
}

TESSERA_FN float route_score_at(const float* scores, u64 idx, u32 scores_bf16) {
    return (scores_bf16 != 0u) ? prim::from_bf16(reinterpret_cast<const u16*>(scores)[idx])
                               : scores[idx];
}

TESSERA_FN float route_add_bias(float sc, const u8* bias, u32 idx, u32 bias_bf16, u32 add_bf16) {
    float v = sc + route_bias_at(bias, idx, bias_bf16);
    return (add_bf16 != 0u) ? prim::round_bf16(v) : v;
}

TESSERA_FN void route_store_gate(float* out_gates, u64 idx, float v, u32 out_bf16) {
    if (out_bf16 != 0u) reinterpret_cast<u16*>(out_gates)[idx] = prim::to_bf16(v);
    else out_gates[idx] = v;
}

TESSERA_FN void route_store_norm_gate(
    float* out_gates, u64 idx, float sc, float sum, float route_scale, u32 unit_bf16, u32 out_bf16) {
    float g = sc / sum;
    if (unit_bf16 != 0u) g = prim::round_bf16(g);
    route_store_gate(out_gates, idx, g * route_scale, out_bf16);
}

TESSERA_FN float route_warp_sum_f32(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
#if defined(TESSERA_CUDA)
        v += __shfl_xor_sync(0xffffffffu, v, mask);
#else
        v += __shfl_xor(v, mask);
#endif
    }
    return v;
}

template <bool IS_MIN>
TESSERA_FN u32 route_warp_ext_u32(u32 v) {
#if defined(TESSERA_CUDA) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return IS_MIN ? __reduce_min_sync(0xffffffffu, v) : __reduce_max_sync(0xffffffffu, v);
#else
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
#if defined(TESSERA_CUDA)
        u32 o = __shfl_xor_sync(0xffffffffu, v, mask);
#else
        u32 o = __shfl_xor(v, mask);
#endif
        if (IS_MIN ? (o < v) : (o > v)) v = o;
    }
    return v;
#endif
}

TESSERA_FN u32 route_f32_ord(float v) {
    u32 b = __float_as_uint(v + 0.0f);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

TESSERA_FN float route_f32_unord(u32 ord) {
    return __uint_as_float((ord & 0x80000000u) ? (ord & 0x7fffffffu) : ~ord);
}

TESSERA_FN bool route_warp_any(bool p) {
#if defined(TESSERA_CUDA)
    return __any_sync(0xffffffffu, p);
#else
    return route_warp_ext_u32<false>(p ? 1u : 0u) != 0u;
#endif
}

TESSERA_FN void route_emit_poison(
    float* out_gates, u32* out_ids, u64 out_base, u32 lane, u32 k, u32 whole, u32 write_ids,
    u32 out_bf16) {
    if (lane < k) {
        if (write_ids != 0u) out_ids[out_base + lane] = whole;
        route_store_gate(out_gates, out_base + lane, route_nan(), out_bf16);
    }
}

TESSERA_FN u32 route_pack_bf16_key(u32 b, u32 idx) {
    bool bad = ((b & 0x7fffu) > 0x7f80u) || (b == 0xff80u);
    if (b == 0x8000u) b = 0u;
    u32 ord = (b & 0x8000u) ? ((~b) & 0xffffu) : (b | 0x8000u);
    return bad ? 0u : ((ord << 16u) | (0xffffu - idx));
}

TESSERA_FN float route_unpack_bf16_val(u32 key) {
    u32 ord = key >> 16u;
    u32 b = (ord & 0x8000u) ? (ord & 0x7fffu) : ((~ord) & 0xffffu);
    return prim::from_bf16(u16(b));
}

TESSERA_FN void route_store_wave_gates(
    float* out_gates, u64 out_base, u32 lane, u32 k, float my_sc, bool my_valid,
    float max_sc, float route_scale, u32 route_mode, u32 unit_bf16, u32 out_bf16) {
    bool active = (lane < k) && (my_valid || route_mode == 2u);
    float w = active ? ((route_mode >= 2u) ? expf(my_sc - max_sc) : my_sc) : 0.0f;
    float sum = route_warp_sum_f32(w);
    if (lane < k) route_store_norm_gate(out_gates, out_base + lane, w, sum, route_scale, unit_bf16, out_bf16);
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
        if (route_better(ov, oi, val, idx)) { val = ov; idx = oi; }
    }
}

}  // namespace

// Shared kernel parameter list for all router entry points.
#define ROUTE_PARAMS                                                     \
    const float* scores, const u8* bias, float* out_gates, u32* out_ids, \
    float route_scale, u32 rows, u32 width, u32 k, u32 first, u32 whole, \
    u32 has_bias, u32 bias_bf16, u32 route_mode, u32 write_ids

namespace {

template <u32 N_U4>
TESSERA_FN void route_fast_bf16(
    const float* scores, float* out_gates, u32* out_ids, float route_scale, u32 k, u32 first,
    u32 whole, u32 route_mode, u32 write_ids, u32 unit_bf16, u32 out_bf16, u64 base, u64 out_base,
    u32 lane) {
    constexpr u32 N_EL = N_U4 * 8u;
    const u16* s16 = reinterpret_cast<const u16*>(scores) + base;
    u32 rk[N_EL], top1 = 0u, top2 = 0u;
    bool lane_bad = false;
#pragma unroll
    for (u32 h = 0u; h < N_U4; h++) {
        u32 off = (h << 8u) + (lane << 3u);
        uint4 v = *reinterpret_cast<const uint4*>(s16 + off);
        u32 words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (u32 w = 0u; w < 4u; w++) {
            u32 idx0 = off + (w << 1u), b0 = words[w] & 0xffffu, b1 = words[w] >> 16u;
            if ((b0 != 0xff80u && (b0 & 0x7fffu) >= 0x7f80u) || (b1 != 0xff80u && (b1 & 0x7fffu) >= 0x7f80u)) lane_bad = true;
            u32 k0 = route_pack_bf16_key(b0, idx0), k1 = route_pack_bf16_key(b1, idx0 + 1u);
            rk[(h << 3u) + (w << 1u)] = k0; rk[(h << 3u) + (w << 1u) + 1u] = k1;
            u32 hi = (k0 > k1) ? k0 : k1, lo = (k0 > k1) ? k1 : k0;
            if (hi > top1) { top2 = (top1 > lo) ? top1 : lo; top1 = hi; }
            else if (hi > top2) top2 = hi;
        }
    }
    if (route_mode == 3u && route_warp_any(lane_bad)) {
        route_emit_poison(out_gates, out_ids, out_base, lane, k, whole, write_ids, out_bf16);
        return;
    }
    u32 cur = top1, wins = 0u, my_idx = whole;
    float my_sc = 0.0f, max_sc = 0.0f;
    bool my_valid = false;
    for (u32 p = 0u; p < k; p++) {
        u32 win = route_warp_ext_u32<false>(cur);
        if (cur == win && win != 0u) {
            if (wins == 0u) cur = top2;
            else {
                u32 nc = 0u;
#pragma unroll
                for (u32 j = 0u; j < N_EL; j++) if (rk[j] < win && rk[j] > nc) nc = rk[j];
                cur = nc;
            }
            wins++;
        }
        bool valid = (win != 0u);
        float wval = valid ? route_unpack_bf16_val(win) : 0.0f;
        if (p == 0u) max_sc = wval;
        else if (route_mode == 2u && !valid && 0.0f > max_sc) max_sc = 0.0f;
        if (lane == p) { my_valid = valid; my_sc = wval; my_idx = valid ? (first + (0xffffu - (win & 0xffffu))) : whole; }
    }
    if (write_ids != 0u && lane < k) out_ids[out_base + lane] = my_idx;
    if (route_mode != 0u)
        route_store_wave_gates(out_gates, out_base, lane, k, my_sc, my_valid, max_sc, route_scale, route_mode, unit_bf16, out_bf16);
}

template <bool EXT_BF16>
TESSERA_FN void route_load_contig256(const float* scores, u64 off, u32 scores_bf16, float sc_buf[8]) {
    if constexpr (EXT_BF16) if (scores_bf16 != 0u) {
        uint4 v = *reinterpret_cast<const uint4*>(reinterpret_cast<const u16*>(scores) + off);
        u32 w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) {
            sc_buf[i << 1u] = prim::from_bf16(u16(w[i]));
            sc_buf[(i << 1u) | 1u] = prim::from_bf16(u16(w[i] >> 16u));
        }
        return;
    }
    float4 v0 = *reinterpret_cast<const float4*>(scores + off), v1 = *reinterpret_cast<const float4*>(scores + off + 4u);
    sc_buf[0] = v0.x; sc_buf[1] = v0.y; sc_buf[2] = v0.z; sc_buf[3] = v0.w;
    sc_buf[4] = v1.x; sc_buf[5] = v1.y; sc_buf[6] = v1.z; sc_buf[7] = v1.w;
}

template <bool EXT_BF16>
TESSERA_FN void route_wave_body(ROUTE_PARAMS) {
    u32 scores_bf16 = 0u, out_bf16 = 0u, add_bf16 = 0u, unit_bf16 = 0u;
    if constexpr (EXT_BF16) {
        scores_bf16 = (route_mode >> 8u) & 1u; out_bf16 = (route_mode >> 9u) & 1u;
        add_bf16 = (route_mode >> 10u) & 1u; unit_bf16 = (route_mode >> 11u) & 1u;
        route_mode &= 0xffu;
    }
    u32 row = blockIdx.x, lane = threadIdx.x;
    if (row >= rows) return;
    u64 base = u64(row) * width, out_base = u64(row) * k;
    if constexpr (EXT_BF16) if (width == 256u && scores_bf16 != 0u && has_bias == 0u && ((reinterpret_cast<u64>(scores) & 15u) == 0u)) {
        route_fast_bf16<1u>(scores, out_gates, out_ids, route_scale, k, first, whole, route_mode, write_ids, unit_bf16, out_bf16, base, out_base, lane);
        return;
    }
    float neg_inf = route_neg_inf(), reg_sc[ROUTE_PER_LANE], cur_sc = 0.0f, sc_buf[8];
    u32 reg_ord[ROUTE_PER_LANE], cur_ord = 0u, cur_idx = 0xffffffffu, cur_slot = 0u;
    bool lane_bad = false, contig256 = (ROUTE_PER_LANE >= 8u) && (width == 256u) && ((reinterpret_cast<u64>(scores) & 15u) == 0u);
    u32 idx_base = contig256 ? (lane << 3u) : lane, idx_step = contig256 ? 1u : 32u;
    if constexpr (ROUTE_PER_LANE >= 8u) if (contig256) route_load_contig256<EXT_BF16>(scores, base + idx_base, scores_bf16, sc_buf);
#pragma unroll
    for (u32 j = 0u; j < ROUTE_PER_LANE; j++) {
        u32 idx = idx_base + j * idx_step;
        if (contig256 ? (j < 8u) : (idx < width)) {
            float sc = (ROUTE_PER_LANE >= 8u && contig256) ? sc_buf[j < 8u ? j : 0u] : route_score_at(scores, base + idx, scores_bf16);
            if (!(sc < route_pos_inf())) lane_bad = true;
            float v = (has_bias != 0u) ? route_add_bias(sc, bias, idx, bias_bf16, add_bf16) : sc;
            u32 ord = (v > neg_inf) ? route_f32_ord(v) : 0u;
            reg_sc[j] = sc; reg_ord[j] = ord;
            if (ord > cur_ord) { cur_ord = ord; cur_idx = idx; cur_sc = sc; cur_slot = j; }
        } else { reg_sc[j] = 0.0f; reg_ord[j] = 0u; }
    }
    if (route_mode == 3u && route_warp_any(lane_bad)) {
        route_emit_poison(out_gates, out_ids, out_base, lane, k, whole, write_ids, out_bf16);
        return;
    }
    float my_sc = 0.0f, max_sc = neg_inf;
    u32 my_idx = whole;
    bool my_valid = false;
    for (u32 p = 0u; p < k; p++) {
        u32 max_ord = route_warp_ext_u32<false>(cur_ord);
        bool valid = (max_ord != 0u);
        u32 win_idx = valid ? route_warp_ext_u32<true>((cur_ord == max_ord) ? cur_idx : 0xffffffffu) : 0xffffffffu;
        float win_sc = valid ? ((has_bias == 0u) ? route_f32_unord(max_ord)
                                                 : route_lane(cur_sc, contig256 ? (win_idx >> 3u) : (win_idx & 31u))) : 0.0f;
        if (valid && cur_ord == max_ord && cur_idx == win_idx) {
            u32 old_slot = cur_slot, next_ord = 0u, next_idx = 0xffffffffu;
            float next_sc = 0.0f;
#pragma unroll
            for (u32 j = 0u; j < ROUTE_PER_LANE; j++) {
                if (j == old_slot) reg_ord[j] = 0u;
                u32 o = reg_ord[j];
                if (o > next_ord) { next_ord = o; next_idx = idx_base + j * idx_step; next_sc = reg_sc[j]; cur_slot = j; }
            }
            cur_ord = next_ord; cur_idx = next_idx; cur_sc = next_sc;
        }
        if ((valid || route_mode == 2u) && win_sc > max_sc) max_sc = win_sc;
        if (lane == p) { my_valid = valid; my_sc = win_sc; my_idx = valid ? (first + win_idx) : whole; }
    }
    if (write_ids != 0u && lane < k) out_ids[out_base + lane] = my_idx;
    if (route_mode != 0u)
        route_store_wave_gates(out_gates, out_base, lane, k, my_sc, my_valid, max_sc, route_scale, route_mode, unit_bf16, out_bf16);
}

}  // namespace

#define ROUTE_ARGS \
    scores, bias, out_gates, out_ids, route_scale, rows, width, k, first, whole, has_bias, \
    bias_bf16, route_mode, write_ids

// Register-resident 1-wave/row fused router or top-k for narrow F32 rows.
extern "C" __global__ __launch_bounds__(TESSERA_LANES) void rocm_route_wave(ROUTE_PARAMS) {
    route_wave_body<false>(ROUTE_ARGS);
}

// 1-wave/row fused router or top-k for narrow BF16 rows.
extern "C" __global__ __launch_bounds__(TESSERA_LANES) void rocm_route_wave_bf16(ROUTE_PARAMS) {
    route_wave_body<true>(ROUTE_ARGS);
}

namespace {

TESSERA_FN u64 route_pack_key(float v, u32 idx, float neg_inf) {
    return (v > neg_inf) ? ((u64(route_f32_ord(v)) << 32u) | u64(0xffffffffu - idx)) : 0ull;
}

TESSERA_FN void route_shfl_max64(u64& key, float& sc, int start_mask) {
#pragma unroll
    for (int mask = start_mask; mask > 0; mask >>= 1) {
        u32 lo = u32(key), hi = u32(key >> 32u);
#if defined(TESSERA_CUDA)
        u32 olo = __shfl_xor_sync(0xffffffffu, lo, mask);
        u32 ohi = __shfl_xor_sync(0xffffffffu, hi, mask);
        float osc = __shfl_xor_sync(0xffffffffu, sc, mask);
#else
        u32 olo = __shfl_xor(lo, mask);
        u32 ohi = __shfl_xor(hi, mask);
        float osc = __shfl_xor(sc, mask);
#endif
        u64 okey = (u64(ohi) << 32u) | u64(olo);
        if (okey > key) { key = okey; sc = osc; }
    }
}

// 4-warp parallel single-row top-k for width <= 512.
TESSERA_FN void route_wave512_block(
    const float* scores, const u8* bias, float* out_gates, u32* out_ids,
    float route_scale, u32 width, u32 k, u32 first, u32 whole, u32 has_bias,
    u32 bias_bf16, u32 route_mode, u32 write_ids, u32 scores_bf16, u32 out_bf16,
    u32 add_bf16, u32 unit_bf16, u32 row) {
    __shared__ u64 sm_k[4][ROUTE_MAX_K];
    __shared__ float sm_s[4][ROUTE_MAX_K];
    __shared__ u32 sm_nan[4];
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    float neg_inf = route_neg_inf();
    u64 base = u64(row) * width;
    u64 rk[4];
    float rs[4];
    bool lane_bad = false;
#pragma unroll
    for (u32 j = 0u; j < 4u; j++) {
        u32 idx = tid + (j << 7u);
        if (idx < width) {
            float sc = route_score_at(scores, base + idx, scores_bf16);
            if (!(sc < route_pos_inf())) lane_bad = true;
            float v = (has_bias != 0u) ? route_add_bias(sc, bias, idx, bias_bf16, add_bf16) : sc;
            rk[j] = route_pack_key(v, idx, neg_inf); rs[j] = sc;
        } else { rk[j] = 0ull; rs[j] = 0.0f; }
    }
    bool w_bad = route_warp_any(lane_bad);
    if (lane == 0u) sm_nan[warp] = w_bad ? 1u : 0u;
#define ROUTE_SWAP(a, b) if (rk[b] > rk[a]) { u64 tk = rk[a]; rk[a] = rk[b]; rk[b] = tk; float ts = rs[a]; rs[a] = rs[b]; rs[b] = ts; }
    ROUTE_SWAP(0, 1); ROUTE_SWAP(2, 3); ROUTE_SWAP(0, 2); ROUTE_SWAP(1, 3); ROUTE_SWAP(1, 2);
#undef ROUTE_SWAP
    u32 head = 0u;
    for (u32 p = 0u; p < k; p++) {
        u64 bk = (head == 0u) ? rk[0] : (head == 1u) ? rk[1] : (head == 2u) ? rk[2] : (head == 3u) ? rk[3] : 0ull, mk = bk;
        float bs = (head == 0u) ? rs[0] : (head == 1u) ? rs[1] : (head == 2u) ? rs[2] : (head == 3u) ? rs[3] : 0.0f, ms = bs;
        route_shfl_max64(mk, ms, 16);
        if (bk == mk && mk != 0ull) head++;
        if (lane == 0u) { sm_k[warp][p] = mk; sm_s[warp][p] = ms; }
    }
    prim::block_sync();
    if (warp != 0u) return;
    u64 out_base = u64(row) * k;
    if (route_mode == 3u && (sm_nan[0] | sm_nan[1] | sm_nan[2] | sm_nan[3]) != 0u) {
        route_emit_poison(out_gates, out_ids, out_base, lane, k, whole, write_ids, out_bf16);
        return;
    }
    u32 ptr = 0u;
    float my_sc = 0.0f, max_sc = neg_inf;
    bool my_valid = false;
    for (u32 p = 0u; p < k; p++) {
        u64 ck = (lane < 4u && ptr < k) ? sm_k[lane][ptr] : 0ull, mk = ck;
        float cs = (lane < 4u && ptr < k) ? sm_s[lane][ptr] : 0.0f, ms = cs;
        route_shfl_max64(mk, ms, 2);
        if (lane < 4u && ck == mk && mk != 0ull) ptr++;
        bool valid = (route_lane((mk != 0ull) ? 1.0f : 0.0f, 0u) != 0.0f);
        float wsc = route_lane((mk != 0ull) ? ms : 0.0f, 0u);
        if ((valid || route_mode == 2u) && wsc > max_sc) max_sc = wsc;
        if (lane == p) { my_valid = valid; my_sc = wsc; }
        if (lane == 0u && write_ids != 0u) {
            u32 bi = (mk != 0ull) ? (0xffffffffu - u32(mk)) : 0xffffffffu;
            out_ids[out_base + p] = (bi < width) ? (first + bi) : whole;
        }
    }
    if (route_mode != 0u)
        route_store_wave_gates(out_gates, out_base, lane, k, my_sc, my_valid, max_sc, route_scale, route_mode, unit_bf16, out_bf16);
}

}  // namespace

// Safe launch bound across wave512_warps 1..=8 (max 256 threads).
constexpr u32 ROUTE_WAVE512_MAX_WARPS = ROUTE_WAVE512_WARPS > 8u ? ROUTE_WAVE512_WARPS : 8u;

// Register-resident 1-wave/row or 4-warp/row router for 256 < width <= 512.
extern "C" __global__ __launch_bounds__(ROUTE_WAVE512_MAX_WARPS * TESSERA_LANES) void
rocm_route_wave512(ROUTE_PARAMS) {
    u32 scores_bf16 = (route_mode >> 8u) & 1u, out_bf16 = (route_mode >> 9u) & 1u;
    u32 add_bf16 = (route_mode >> 10u) & 1u, unit_bf16 = (route_mode >> 11u) & 1u;
    route_mode &= 0xffu;
    bool fast512 = (width == 512u) && (scores_bf16 != 0u) && (has_bias == 0u) && ((reinterpret_cast<u64>(scores) & 15u) == 0u);
    if (!fast512 && gridDim.x == rows && (blockDim.x >> 5u) == 4u && k <= ROUTE_MAX_K) {
        if (blockIdx.x < rows)
            route_wave512_block(scores, bias, out_gates, out_ids, route_scale, width, k, first, whole, has_bias,
                bias_bf16, route_mode, write_ids, scores_bf16, out_bf16, add_bf16, unit_bf16, blockIdx.x);
        return;
    }
    u32 warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    u32 row = blockIdx.x * (blockDim.x >> 5u) + warp;
    if (row >= rows) return;
    u64 base = u64(row) * width, out_base = u64(row) * k;
    if (fast512) {
        route_fast_bf16<2u>(scores, out_gates, out_ids, route_scale, k, first, whole, route_mode, write_ids, unit_bf16, out_bf16, base, out_base, lane);
        return;
    }
    float neg_inf = route_neg_inf(), reg_val[16];
    bool lane_bad = false;
#pragma unroll
    for (u32 j = 0u; j < 16u; j++) {
        u32 idx = j * 32u + lane;
        if (idx < width) {
            float sc = route_score_at(scores, base + idx, scores_bf16);
            if (!(sc < route_pos_inf())) lane_bad = true;
            reg_val[j] = (has_bias != 0u) ? route_add_bias(sc, bias, idx, bias_bf16, add_bf16) : sc;
        } else reg_val[j] = neg_inf;
    }
    if (route_mode == 3u && route_warp_any(lane_bad)) {
        route_emit_poison(out_gates, out_ids, out_base, lane, k, whole, write_ids, out_bf16);
        return;
    }
    float my_gate_sc = 0.0f, max_sc = neg_inf;
    bool my_valid = false;
    for (u32 p = 0u; p < k; p++) {
        float bv = neg_inf;
        u32 bi = 0xffffffffu;
#pragma unroll
        for (u32 j = 0u; j < 16u; j++) {
            u32 idx = j * 32u + lane;
            float v = reg_val[j];
            if (v > neg_inf && route_better(v, idx, bv, bi)) { bv = v; bi = idx; }
        }
        route_wave_best(bv, bi);
        bool valid = (bi < width);
        if (valid && lane == (bi & 31u)) {
            u32 win_slot = bi >> 5u;
#pragma unroll
            for (u32 j = 0u; j < 16u; j++) if (j == win_slot) reg_val[j] = neg_inf;
        }
        if (route_mode != 0u) {
            float wsc = !valid ? 0.0f : (has_bias == 0u) ? bv
                : route_lane((lane == 0u) ? route_score_at(scores, base + bi, scores_bf16) : 0.0f, 0u);
            if ((valid || route_mode == 2u) && wsc > max_sc) max_sc = wsc;
            if (lane == p) { my_valid = valid; my_gate_sc = wsc; }
        }
        if (lane == 0u && write_ids != 0u) out_ids[out_base + p] = valid ? (first + bi) : whole;
    }
    if (route_mode != 0u)
        route_store_wave_gates(out_gates, out_base, lane, k, my_gate_sc, my_valid, max_sc, route_scale, route_mode, unit_bf16, out_bf16);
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
    __shared__ float sm_v[ROUTE_WIDE_WARPS], sm_sc[ROUTE_MAX_K];                                \
    __shared__ u32 sm_i[ROUTE_WIDE_WARPS], sm_nan[ROUTE_WIDE_WARPS], sm_pick[ROUTE_MAX_K];      \
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;                                  \
    float neg_inf = route_neg_inf();                                                            \
    u64 base = u64(row) * width;                                                                \
    for (u32 p = 0u; p < k; p++) {                                                              \
        float bv = neg_inf;                                                                     \
        u32 bi = 0xffffffffu;                                                                   \
        bool lane_bad = false;                                                                  \
        for (u32 idx = tid; idx < width; idx += ROUTE_WIDE_THREADS) {                           \
            bool used = false;                                                                  \
            for (u32 prev = 0u; prev < p; prev++) if (sm_pick[prev] == idx) { used = true; break; } \
            if (!used) {                                                                        \
                float sc = (EXT_BF16) ? route_score_at(scores, base + idx, scores_bf16) : scores[base + idx]; \
                if (p == 0u && !(sc < route_pos_inf())) lane_bad = true;                        \
                float v = sc;                                                                   \
                if (has_bias != 0u) {                                                           \
                    v = (EXT_BF16) ? route_add_bias(sc, bias, idx, bias_bf16, add_bf16)         \
                                   : (sc + route_bias_at(bias, idx, bias_bf16));                \
                }                                                                               \
                if (v > neg_inf && route_better(v, idx, bv, bi)) { bv = v; bi = idx; }          \
            }                                                                                   \
        }                                                                                       \
        bool w_bad = (p == 0u) && route_warp_any(lane_bad);                                     \
        route_wave_best(bv, bi);                                                                \
        if (lane == 0u) { sm_v[warp] = bv; sm_i[warp] = bi; if (p == 0u) sm_nan[warp] = w_bad ? 1u : 0u; } \
        prim::block_sync();                                                                     \
        if (warp == 0u) {                                                                       \
            float wv = (lane < ROUTE_WIDE_WARPS) ? sm_v[lane] : neg_inf;                        \
            u32 wi = (lane < ROUTE_WIDE_WARPS) ? sm_i[lane] : 0xffffffffu;                      \
            route_wave_best(wv, wi);                                                            \
            if (lane == 0u) {                                                                   \
                sm_pick[p] = wi;                                                                \
                sm_sc[p] = (wi < width) ? ((EXT_BF16) ? route_score_at(scores, base + wi, scores_bf16) : scores[base + wi]) : 0.0f; \
            }                                                                                   \
        }                                                                                       \
        prim::block_sync();                                                                     \
    }                                                                                           \
    if (tid == 0u && route_mode != 0u) {                                                        \
        bool poison = false;                                                                    \
        if (route_mode == 3u) for (u32 w = 0u; w < ROUTE_WIDE_WARPS; w++) poison |= (sm_nan[w] != 0u); \
        float sum = 0.0f;                                                                       \
        if (poison) {                                                                           \
            for (u32 p = 0u; p < k; p++) { sm_pick[p] = width; sm_sc[p] = route_nan(); }        \
            sum = 1.0f;                                                                         \
        } else if (route_mode >= 2u) {                                                          \
            float mx = neg_inf;                                                                 \
            for (u32 p = 0u; p < k; p++) {                                                      \
                if ((sm_pick[p] < width || route_mode == 2u) && sm_sc[p] > mx) mx = sm_sc[p];   \
            }                                                                                   \
            for (u32 p = 0u; p < k; p++) {                                                      \
                float w = (sm_pick[p] < width || route_mode == 2u) ? expf(sm_sc[p] - mx) : 0.0f; \
                sm_sc[p] = w; sum += w;                                                         \
            }                                                                                   \
        } else for (u32 p = 0u; p < k; p++) sum += sm_sc[p];                                    \
        sm_v[0] = sum;                                                                          \
    }                                                                                           \
    prim::block_sync();                                                                         \
    if (tid < k) {                                                                              \
        u64 out_base = u64(row) * k;                                                            \
        u32 wi = sm_pick[tid];                                                                  \
        if (write_ids != 0u) out_ids[out_base + tid] = (wi < width) ? (first + wi) : whole;     \
        if (route_mode != 0u) {                                                                 \
            if (EXT_BF16) route_store_norm_gate(out_gates, out_base + tid, sm_sc[tid], sm_v[0], route_scale, unit_bf16, out_bf16); \
            else out_gates[out_base + tid] = (sm_sc[tid] / sm_v[0]) * route_scale;              \
        }                                                                                       \
    }                                                                                           \
}

// Streaming fused router or top-k for arbitrary F32 width.
ROUTE_WIDE_ENTRY(rocm_route_wide, false)

// Streaming fused router or top-k for wide BF16 rows.
ROUTE_WIDE_ENTRY(rocm_route_wide_bf16, true)

#endif
