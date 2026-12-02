// Indexer shares mla.cu helpers in one CUDA unit.
#if defined(TESSERA_CUDA)

constexpr u32 IDX_SM_WORDS = 4608u;
struct alignas(16) idx_smem { u32 q[IDX_SM_WORDS], k[IDX_SM_WORDS]; float w[128]; };
static __device__ __forceinline__ u32 idx_e4m3x2_bf16x2(u16 q) {
    u32 h = attn_e4m3_f16x2(q);
    return attn_pack2<true>(mma::f16_to_f32(h & 0xFFFFu), mma::f16_to_f32(h >> 16u));
}

template <u32 KV_FMT>
static __device__ __forceinline__ void idx_load_k16(
    const void* kp, u32* sk, u32 slot, u32 ctx, u32 dim, u32 stride, u32 j0, u32 to,
    const u32* pt, u32 sh, u32 lane) {
    u32 qw = dim >> 2, tot = qw << 4;
    for (u32 idx = lane; idx < tot; idx += 32u) {
        u32 kr = idx / qw, q4 = idx % qw, j = j0 + kr;
        uint2 pk = make_uint2(0u, 0u);
        if (j < to) {
            u64 b = kv_row_at(pt, slot, j, ctx, sh) * dim + (u64(q4) << 2);
            if constexpr (KV_FMT == 0u) {
                u32 r = *reinterpret_cast<const u32*>(static_cast<const u8*>(kp) + b);
                pk = make_uint2(idx_e4m3x2_bf16x2(u16(r)), idx_e4m3x2_bf16x2(u16(r >> 16)));
            } else if constexpr (KV_FMT == 1u) {
                pk = *reinterpret_cast<const uint2*>(static_cast<const u16*>(kp) + b);
            } else {
                float4 v = *reinterpret_cast<const float4*>(static_cast<const float*>(kp) + b);
                pk = make_uint2(attn_pack2<true>(v.x, v.y), attn_pack2<true>(v.z, v.w));
            }
        }
        *reinterpret_cast<uint2*>(sk + kr * stride + (q4 << 1)) = pk;
    }
}

template <u32 KV_FMT>
static __device__ __forceinline__ void idx_body(
    const mma::x_t* q, const void* k_ptr, const mma::o_t* weights, const u32* slots,
    const u32* positions, mma::y_t* out, u32 rows, u32 out_keys, u32 live_keys, u32 context,
    u32 heads, u32 dim, u32 masked, u32 tile_keys, const u32* page_table, u32 page_shift,
    idx_smem& sm) {
    u32 row = blockIdx.y, j_begin = blockIdx.x * tile_keys, j_end = j_begin + tile_keys;
    if (j_end > out_keys) j_end = out_keys;
    if (row >= rows || j_begin >= j_end) return;
    u32 tid = threadIdx.x, slot = slots[row], to = live_keys;
    if (masked == 1u && positions[row] < to) to = positions[row] + 1u;
    mma::y_t* out_row = out + u64(row) * out_keys;
    float neg = attn_neg_inf();
    if (j_begin >= to) {
        for (u32 j = j_begin + tid; j < j_end; j += 128u) mma::store_y(out_row, j, neg);
        return;
    }
    if (tid < heads) sm.w[tid] = mma::load_o(weights, u64(row) * heads + tid);
    u32 stride = (dim >> 1) + 2u, q_words = dim >> 2, total_q4 = heads * q_words;
    const mma::x_t* q_base = q + u64(row) * heads * dim;
    for (u32 idx = tid; idx < total_q4; idx += 128u) {
        u32 h = idx / q_words, q4 = idx % q_words;
        *reinterpret_cast<uint2*>(sm.q + h * stride + (q4 << 1)) =
            attn_load_pack4_bf16(q_base + u64(h) * dim + (u64(q4) << 2));
    }
    prim::block_sync();
    u32 warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u, d_steps = dim >> 4;
    u32* sk = sm.k + warp * 16u * stride;
    for (u32 j0 = j_begin + (warp << 4); j0 < j_end; j0 += 64u) {
        if (j0 >= to) { if (lane < 16u && j0 + lane < j_end) mma::store_y(out_row, j0 + lane, neg); continue; }
        idx_load_k16<KV_FMT>(k_ptr, sk, slot, context, dim, stride, j0, to, page_table, page_shift, lane);
        __syncwarp();
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        for (u32 h0 = 0u; h0 < heads; h0 += 16u) {
            float s0[4] = {0.f, 0.f, 0.f, 0.f}, s1[4] = {0.f, 0.f, 0.f, 0.f};
            for (u32 ds = 0u; ds < d_steps; ds++) {
                u32 k0 = ds << 3;
                u32 a[4] = {sm.q[(h0 + g) * stride + k0 + t], sm.q[(h0 + g + 8u) * stride + k0 + t],
                            sm.q[(h0 + g) * stride + k0 + t + 4u], sm.q[(h0 + g + 8u) * stride + k0 + t + 4u]};
                u32 b0[2] = {sk[g * stride + k0 + t], sk[g * stride + k0 + t + 4u]};
                u32 b1[2] = {sk[(g + 8u) * stride + k0 + t], sk[(g + 8u) * stride + k0 + t + 4u]};
                attn_mma<true>(s0, a, b0); attn_mma<true>(s1, a, b1);
            }
            float w0 = sm.w[h0 + g], w1 = sm.w[h0 + g + 8u];
            acc[0] += fmaxf(s0[0], 0.f) * w0 + fmaxf(s0[2], 0.f) * w1;
            acc[1] += fmaxf(s0[1], 0.f) * w0 + fmaxf(s0[3], 0.f) * w1;
            acc[2] += fmaxf(s1[0], 0.f) * w0 + fmaxf(s1[2], 0.f) * w1;
            acc[3] += fmaxf(s1[1], 0.f) * w0 + fmaxf(s1[3], 0.f) * w1;
        }
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) {
            acc[i] += __shfl_xor_sync(0xFFFFFFFFu, acc[i], 4u);
            acc[i] += __shfl_xor_sync(0xFFFFFFFFu, acc[i], 8u);
            acc[i] += __shfl_xor_sync(0xFFFFFFFFu, acc[i], 16u);
        }
        if (g == 0u) {
            u32 k0 = j0 + (t << 1), k2 = j0 + 8u + (t << 1);
            if (k0 < j_end) mma::store_y(out_row, k0, (k0 < to) ? acc[0] : neg);
            if (k0 + 1u < j_end) mma::store_y(out_row, k0 + 1u, (k0 + 1u < to) ? acc[1] : neg);
            if (k2 < j_end) mma::store_y(out_row, k2, (k2 < to) ? acc[2] : neg);
            if (k2 + 1u < j_end) mma::store_y(out_row, k2 + 1u, (k2 + 1u < to) ? acc[3] : neg);
        }
    }
}

static __device__ __forceinline__ void idx_relu_accum(float acc[2], const float s[4], float w0, float w1) {
    acc[0] += fmaxf(s[0], 0.f) * w0 + fmaxf(s[2], 0.f) * w1;
    acc[1] += fmaxf(s[1], 0.f) * w0 + fmaxf(s[3], 0.f) * w1;
}
static __device__ __forceinline__ void idx_fill_neg_inf(
    mma::y_t* out, u64 out_off, u32 j_begin, u32 j_end, u32 lane, u32 step) {
    float neg = attn_neg_inf();
    u32 j = j_begin;
    if (((out_off + j) & 3ull) == 0ull) {
        u32 j4_end = j_begin + ((j_end - j_begin) & ~3u);
        float4 nv = make_float4(neg, neg, neg, neg);
        for (u32 p = j_begin + (lane << 2u); p < j4_end; p += step << 2u) {
            mma::store_y4(out + out_off + p, nv);
        }
        j = j4_end;
    }
    for (u32 p = j + lane; p < j_end; p += step) mma::store_y(out, out_off + p, neg);
}

static __device__ __forceinline__ void idx_qt_store_pair(
    mma::y_t* out, u64 out_off, u32 j0, u32 j_end, u32 my_to, u32 g, u32 t, float q0, float q1) {
    if (g >= 4u) return;
    u32 c = ((g & 1u) << 1u) | (g >> 1u);
    u32 k0 = j0 + (c << 3u) + (t << 1u);
    float neg = attn_neg_inf();
    if (k0 + 1u < j_end && ((out_off + k0) & 1ull) == 0ull) {
        mma::store_y2(out + out_off + k0, (k0 < my_to) ? q0 : neg,
                          (k0 + 1u < my_to) ? q1 : neg);
    } else {
        if (k0 < j_end) mma::store_y(out, out_off + k0, (k0 < my_to) ? q0 : neg);
        if (k0 + 1u < j_end) mma::store_y(out, out_off + k0 + 1u, (k0 + 1u < my_to) ? q1 : neg);
    }
}

static __device__ __forceinline__ void idx_qt_reduce_store(
    float acc[8], mma::y_t* out, u64 out_off, u32 j0, u32 j_end, u32 my_to, u32 g, u32 t) {
    bool hi1 = (g & 1u) != 0u;
    float p0 = (hi1 ? acc[4] : acc[0]) + __shfl_xor_sync(0xFFFFFFFFu, hi1 ? acc[0] : acc[4], 4u);
    float p1 = (hi1 ? acc[5] : acc[1]) + __shfl_xor_sync(0xFFFFFFFFu, hi1 ? acc[1] : acc[5], 4u);
    float p2 = (hi1 ? acc[6] : acc[2]) + __shfl_xor_sync(0xFFFFFFFFu, hi1 ? acc[2] : acc[6], 4u);
    float p3 = (hi1 ? acc[7] : acc[3]) + __shfl_xor_sync(0xFFFFFFFFu, hi1 ? acc[3] : acc[7], 4u);
    bool hi2 = (g & 2u) != 0u;
    float q0 = (hi2 ? p2 : p0) + __shfl_xor_sync(0xFFFFFFFFu, hi2 ? p0 : p2, 8u);
    float q1 = (hi2 ? p3 : p1) + __shfl_xor_sync(0xFFFFFFFFu, hi2 ? p1 : p3, 8u);
    q0 += __shfl_xor_sync(0xFFFFFFFFu, q0, 16u);
    q1 += __shfl_xor_sync(0xFFFFFFFFu, q1, 16u);
    idx_qt_store_pair(out, out_off, j0, j_end, my_to, g, t, q0, q1);
}

struct alignas(16) idx_qt_smem {
    u16 k[2][32][136];
    float w[8][32];
    float a_tmp[256][2];
    u32 my_to[8], max_to, same_slot, r0, nr, j_begin, j_end, cur_slot, lim, j_lim;
};

template <u32 KV_FMT>
static __device__ __forceinline__ void idx_qt_load_k(
    const void* kp, u16 dst[32][136], u32 slot, u32 ctx, u32 j0, u32 lim,
    const u32* pt, u32 sh, u32 tid) {
    u32 kr = tid >> 3, c = tid & 7u, j = j0 + kr;
    u32* d = reinterpret_cast<u32*>(dst[kr]) + c * 8u;
    if (j >= lim) {
        *reinterpret_cast<uint4*>(d) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(d + 4u) = make_uint4(0u, 0u, 0u, 0u);
        return;
    }
    u64 b = kv_row_at(pt, slot, j, ctx, sh) * 128ull + u64(c) * 16ull;
    if constexpr (KV_FMT == 0u) {
        uint4 r = *reinterpret_cast<const uint4*>(static_cast<const u8*>(kp) + b);
        *reinterpret_cast<uint4*>(d) = make_uint4(idx_e4m3x2_bf16x2(u16(r.x)), idx_e4m3x2_bf16x2(u16(r.x >> 16)), idx_e4m3x2_bf16x2(u16(r.y)), idx_e4m3x2_bf16x2(u16(r.y >> 16)));
        *reinterpret_cast<uint4*>(d + 4u) = make_uint4(idx_e4m3x2_bf16x2(u16(r.z)), idx_e4m3x2_bf16x2(u16(r.z >> 16)), idx_e4m3x2_bf16x2(u16(r.w)), idx_e4m3x2_bf16x2(u16(r.w >> 16)));
    } else if constexpr (KV_FMT == 1u) {
        const u16* p = static_cast<const u16*>(kp) + b;
        *reinterpret_cast<uint4*>(d) = *reinterpret_cast<const uint4*>(p);
        *reinterpret_cast<uint4*>(d + 4u) = *reinterpret_cast<const uint4*>(p + 8u);
    } else {
        const float* p = static_cast<const float*>(kp) + b;
        float4 v0 = *reinterpret_cast<const float4*>(p), v1 = *reinterpret_cast<const float4*>(p + 4u);
        float4 v2 = *reinterpret_cast<const float4*>(p + 8u), v3 = *reinterpret_cast<const float4*>(p + 12u);
        *reinterpret_cast<uint4*>(d) = make_uint4(attn_pack2<true>(v0.x, v0.y), attn_pack2<true>(v0.z, v0.w), attn_pack2<true>(v1.x, v1.y), attn_pack2<true>(v1.z, v1.w));
        *reinterpret_cast<uint4*>(d + 4u) = make_uint4(attn_pack2<true>(v2.x, v2.y), attn_pack2<true>(v2.z, v2.w), attn_pack2<true>(v3.x, v3.y), attn_pack2<true>(v3.z, v3.w));
    }
}

template <u32 KV_FMT>
static __device__ __forceinline__ void idx_qtile_body(
    const mma::x_t* q, const void* k_ptr, const mma::o_t* weights, const u32* slots,
    const u32* positions, mma::y_t* out, u32 rows, u32 out_keys, u32 live_keys, u32 context,
    u32 masked, u32 tile_keys, const u32* page_table, u32 page_shift, idx_qt_smem& sm) {
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 r0 = blockIdx.y << 3u, row = r0 + warp;
    u32 j_begin = blockIdx.x * tile_keys, j_end = min(j_begin + tile_keys, out_keys);
    if (r0 >= rows || j_begin >= j_end) return;
    u32 nr = min(rows - r0, 8u);
    if (tid < 8u) {
        u32 r = r0 + tid, ok = tid < nr;
        u32 to = ok ? ((masked == 1u && positions[r] < live_keys) ? (positions[r] + 1u) : live_keys) : 0u;
        sm.my_to[tid] = to;
        u32 same = ok ? (slots[r] == slots[r0] ? 1u : 0u) : 1u;
        for (u32 o = 1u; o < 8u; o <<= 1u) { to = max(to, __shfl_xor_sync(0xFFu, to, o)); same &= __shfl_xor_sync(0xFFu, same, o); }
        if (tid == 0u) { sm.max_to = to; sm.same_slot = same; sm.r0 = r0; sm.nr = nr; sm.j_begin = j_begin; sm.j_end = j_end; }
    }
    if (row < rows) sm.w[warp][lane] = mma::load_o(weights, u64(row) * 32ull + lane);
    prim::block_sync();
    if (sm.j_begin >= sm.max_to) {
        if (row < rows) idx_fill_neg_inf(out, u64(row) * out_keys, sm.j_begin, sm.j_end, lane, 32u);
        return;
    }
    u32 q_reg[2][8][4];
    if (row < rows) {
        const mma::x_t* qb = q + u64(row) * 4096ull;
#pragma unroll
        for (u32 hi = 0u; hi < 2u; hi++) {
            u32 h0 = hi * 16u;
            const mma::x_t* q0 = qb + u64(h0 + (lane >> 2u)) * 128ull;
            const mma::x_t* q8 = qb + u64(h0 + (lane >> 2u) + 8u) * 128ull;
#pragma unroll
            for (u32 ds = 0u; ds < 8u; ds++) {
                u32 k0 = ds * 16u + ((lane & 3u) << 1u);
                q_reg[hi][ds][0] = attn_load_pack2<true>(q0 + k0); q_reg[hi][ds][1] = attn_load_pack2<true>(q8 + k0);
                q_reg[hi][ds][2] = attn_load_pack2<true>(q0 + k0 + 8u); q_reg[hi][ds][3] = attn_load_pack2<true>(q8 + k0 + 8u);
            }
        }
    }
    for (u32 pass = 0u; pass < (sm.same_slot ? 1u : sm.nr); pass++) {
        if (tid == 0u) {
            sm.cur_slot = slots[sm.r0 + pass];
            sm.lim = sm.same_slot ? sm.max_to : sm.my_to[pass];
            sm.j_lim = min(sm.lim, sm.j_end);
        }
        prim::block_sync();
        u32 st = 0u, j0 = sm.j_begin;
        if (j0 < sm.j_lim) idx_qt_load_k<KV_FMT>(k_ptr, sm.k[0], sm.cur_slot, context, j0, sm.lim, page_table, page_shift, tid);
        prim::block_sync();
        for (; j0 < sm.j_lim; j0 += 32u) {
            u32 nst = st ^ 1u;
            bool has_next = (j0 + 32u < sm.j_lim);
            if (has_next) idx_qt_load_k<KV_FMT>(k_ptr, sm.k[nst], sm.cur_slot, context, j0 + 32u, sm.lim, page_table, page_shift, tid);
            if (sm.same_slot ? (row < rows) : (warp == pass)) {
                u32 my_to = sm.my_to[warp];
                u64 out_off = u64(row) * out_keys;
                if (j0 >= my_to) {
                    if (j0 + lane < sm.j_end) mma::store_y(out, out_off + j0 + lane, attn_neg_inf());
                } else {
                    float acc[8] = {};
                    u32 krow0 = ((lane >> 4u) << 3u) + (lane & 7u), kcol = ((lane >> 3u) & 1u) * 8u;
#pragma unroll
                    for (u32 hi = 0u; hi < 2u; hi++) {
                        float s0[4] = {}, s1[4] = {}, s2[4] = {}, s3[4] = {};
#pragma unroll
                        for (u32 ds = 0u; ds < 8u; ds++) {
                            u32 b[4];
                            attn_ldm_x4(b, &sm.k[st][krow0][ds * 16u + kcol]);
                            attn_mma<true>(s0, q_reg[hi][ds], b);
                            attn_mma<true>(s1, q_reg[hi][ds], b + 2u);
                            attn_ldm_x4(b, &sm.k[st][krow0 + 16u][ds * 16u + kcol]);
                            attn_mma<true>(s2, q_reg[hi][ds], b);
                            attn_mma<true>(s3, q_reg[hi][ds], b + 2u);
                        }
                        float w0 = sm.w[warp][hi * 16u + (lane >> 2u)], w1 = sm.w[warp][hi * 16u + (lane >> 2u) + 8u];
                        idx_relu_accum(acc + 0u, s0, w0, w1); idx_relu_accum(acc + 2u, s1, w0, w1);
                        if (hi == 0u) {
                            float t2[2] = {};
                            idx_relu_accum(t2, s2, w0, w1);
                            sm.a_tmp[tid][0] = t2[0]; sm.a_tmp[tid][1] = t2[1];
                        } else {
                            acc[4] = sm.a_tmp[tid][0]; acc[5] = sm.a_tmp[tid][1];
                            idx_relu_accum(acc + 4u, s2, w0, w1);
                        }
                        idx_relu_accum(acc + 6u, s3, w0, w1);
                    }
                    idx_qt_reduce_store(acc, out, out_off, j0, sm.j_end, my_to, lane >> 2u, lane & 3u);
                }
            }
            if (has_next) prim::block_sync();
            st = nst;
        }
        if ((sm.same_slot ? (row < rows) : (warp == pass)) && j0 < sm.j_end) {
            idx_fill_neg_inf(out, u64(row) * out_keys, j0, sm.j_end, lane, 32u);
        }
        if (pass + 1u < (sm.same_slot ? 1u : sm.nr)) prim::block_sync();
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
struct alignas(16) idx_qt_fp8_smem {
    u8 k[3][64][128];
    u32 max_to, same_slot, r0, nr, j_begin, j_end;
};
struct alignas(16) idx_fp8_smem {
    u8 q[64][128];
    u8 k[4][16][128];
    u32 q_sc[64][4];
    float w[64];
};
static __device__ __forceinline__ void idx_qt_stage64_fp8(
    const void* kp, u8 dst[64][128], u32 slot, u32 ctx, u32 j0, u32 lim, const u32* pt, u32 sh, u32 tid) {
    u32 kr0 = tid >> 3u, c = tid & 7u;
    const u8* base = static_cast<const u8*>(kp);
    bool one_page = ((j0 & 63u) == 0u) && sh >= 6u && sh < 32u;
    u32 page0 = (one_page && j0 < lim) ? __ldg(pt + u64(slot) * ctx + (j0 >> sh)) : 0u;
#pragma unroll
    for (u32 half = 0u; half < 2u; half++) {
        u32 kr = kr0 + (half << 5u), j = j0 + kr, bytes = (j < lim) ? 16u : 0u;
        u64 row_idx = 0ull;
        if (j < lim) {
            row_idx = one_page ? ((u64(page0) << sh) | u64(j & ((1u << sh) - 1u)))
                               : kv_row_at(pt, slot, j, ctx, sh);
        }
        const u8* src = (j < lim) ? (base + row_idx * 128ull + u64(c) * 16ull) : base;
        attn_cp_async16(&dst[kr][(c ^ (kr & 7u)) << 4u], src, bytes);
    }
    attn_cp_commit();
}
template <bool FLUSH_PREV>
static __device__ __forceinline__ void idx_qt_fp8_score_pipe(
    const u8 tile[32][128], const u32 qa[2][4][4], const u32 q_sa[2], const float w_reg[2][2],
    u32 krow0, u32 krow1, u32 l_ch, u32 l_row7, float acc[8],
    mma::y_t* out, u64 out_off, u32 prev_j0, u32 j_end, u32 my_to, u32 g, u32 t) {
    float s0[4][4] = {}, s1[4][4] = {};
    u32 kb0[4], kb1[4], sw0 = (l_ch ^ l_row7) << 4u;
    attn_ldm_x4(kb0, &tile[krow0][sw0]);
    attn_ldm_x4(kb1, &tile[krow1][sw0]);
    float p0, p1, p2, p3, q0, q1;
    // ds = 0: interleave previous tile's first shuffle stage.
    {
        u32 sa0 = q_sa[0], sa1 = q_sa[1], sw_n = ((2u | l_ch) ^ l_row7) << 4u;
        mma::mma_mx8(s0[0], qa[0][0], kb0, sa0, 0x7F7F7F7Fu);
        mma::mma_mx8(s1[0], qa[1][0], kb0, sa1, 0x7F7F7F7Fu);
        if constexpr (FLUSH_PREV) {
            bool hi1 = (g & 1u) != 0u;
            p0 = (hi1 ? acc[4] : acc[0]) + __shfl_xor_sync(0xFFFFFFFFu, hi1 ? acc[0] : acc[4], 4u);
            p1 = (hi1 ? acc[5] : acc[1]) + __shfl_xor_sync(0xFFFFFFFFu, hi1 ? acc[1] : acc[5], 4u);
        }
        mma::mma_mx8(s0[1], qa[0][0], kb0 + 2u, sa0, 0x7F7F7F7Fu);
        mma::mma_mx8(s1[1], qa[1][0], kb0 + 2u, sa1, 0x7F7F7F7Fu);
        attn_ldm_x4(kb0, &tile[krow0][sw_n]);
        if constexpr (FLUSH_PREV) {
            bool hi1 = (g & 1u) != 0u;
            p2 = (hi1 ? acc[6] : acc[2]) + __shfl_xor_sync(0xFFFFFFFFu, hi1 ? acc[2] : acc[6], 4u);
            p3 = (hi1 ? acc[7] : acc[3]) + __shfl_xor_sync(0xFFFFFFFFu, hi1 ? acc[3] : acc[7], 4u);
        }
        mma::mma_mx8(s0[2], qa[0][0], kb1, sa0, 0x7F7F7F7Fu);
        mma::mma_mx8(s1[2], qa[1][0], kb1, sa1, 0x7F7F7F7Fu);
        mma::mma_mx8(s0[3], qa[0][0], kb1 + 2u, sa0, 0x7F7F7F7Fu);
        mma::mma_mx8(s1[3], qa[1][0], kb1 + 2u, sa1, 0x7F7F7F7Fu);
        attn_ldm_x4(kb1, &tile[krow1][sw_n]);
    }
    // ds = 1: interleave remaining warp reduction shuffles.
    {
        u32 sa0 = q_sa[0] >> 8u, sa1 = q_sa[1] >> 8u, sw_n = ((4u | l_ch) ^ l_row7) << 4u;
        mma::mma_mx8(s0[0], qa[0][1], kb0, sa0, 0x7F7F7F7Fu);
        mma::mma_mx8(s1[0], qa[1][1], kb0, sa1, 0x7F7F7F7Fu);
        if constexpr (FLUSH_PREV) {
            bool hi2 = (g & 2u) != 0u;
            q0 = (hi2 ? p2 : p0) + __shfl_xor_sync(0xFFFFFFFFu, hi2 ? p0 : p2, 8u);
            q1 = (hi2 ? p3 : p1) + __shfl_xor_sync(0xFFFFFFFFu, hi2 ? p1 : p3, 8u);
        }
        mma::mma_mx8(s0[1], qa[0][1], kb0 + 2u, sa0, 0x7F7F7F7Fu);
        mma::mma_mx8(s1[1], qa[1][1], kb0 + 2u, sa1, 0x7F7F7F7Fu);
        attn_ldm_x4(kb0, &tile[krow0][sw_n]);
        if constexpr (FLUSH_PREV) {
            q0 += __shfl_xor_sync(0xFFFFFFFFu, q0, 16u);
            q1 += __shfl_xor_sync(0xFFFFFFFFu, q1, 16u);
        }
        mma::mma_mx8(s0[2], qa[0][1], kb1, sa0, 0x7F7F7F7Fu);
        mma::mma_mx8(s1[2], qa[1][1], kb1, sa1, 0x7F7F7F7Fu);
        mma::mma_mx8(s0[3], qa[0][1], kb1 + 2u, sa0, 0x7F7F7F7Fu);
        mma::mma_mx8(s1[3], qa[1][1], kb1 + 2u, sa1, 0x7F7F7F7Fu);
        attn_ldm_x4(kb1, &tile[krow1][sw_n]);
    }
    // ds = 2: overlap previous tile's output store with MMAs.
    {
        u32 sa0 = q_sa[0] >> 16u, sa1 = q_sa[1] >> 16u, sw_n = ((6u | l_ch) ^ l_row7) << 4u;
        mma::mma_mx8(s0[0], qa[0][2], kb0, sa0, 0x7F7F7F7Fu);
        mma::mma_mx8(s1[0], qa[1][2], kb0, sa1, 0x7F7F7F7Fu);
        if constexpr (FLUSH_PREV) idx_qt_store_pair(out, out_off, prev_j0, j_end, my_to, g, t, q0, q1);
        mma::mma_mx8(s0[1], qa[0][2], kb0 + 2u, sa0, 0x7F7F7F7Fu);
        mma::mma_mx8(s1[1], qa[1][2], kb0 + 2u, sa1, 0x7F7F7F7Fu);
        attn_ldm_x4(kb0, &tile[krow0][sw_n]);
        mma::mma_mx8(s0[2], qa[0][2], kb1, sa0, 0x7F7F7F7Fu);
        mma::mma_mx8(s1[2], qa[1][2], kb1, sa1, 0x7F7F7F7Fu);
        mma::mma_mx8(s0[3], qa[0][2], kb1 + 2u, sa0, 0x7F7F7F7Fu);
        mma::mma_mx8(s1[3], qa[1][2], kb1 + 2u, sa1, 0x7F7F7F7Fu);
        attn_ldm_x4(kb1, &tile[krow1][sw_n]);
    }
    // ds = 3: overwrite acc in place with peeled ReLU.
    {
        u32 sa0 = q_sa[0] >> 24u, sa1 = q_sa[1] >> 24u;
        float w00 = w_reg[0][0], w01 = w_reg[0][1], w10 = w_reg[1][0], w11 = w_reg[1][1];
        mma::mma_mx8(s0[0], qa[0][3], kb0, sa0, 0x7F7F7F7Fu);
        mma::mma_mx8(s1[0], qa[1][3], kb0, sa1, 0x7F7F7F7Fu);
        mma::mma_mx8(s0[1], qa[0][3], kb0 + 2u, sa0, 0x7F7F7F7Fu);
        acc[0] = fmaxf(s0[0][0], 0.f) * w00 + fmaxf(s0[0][2], 0.f) * w01;
        acc[1] = fmaxf(s0[0][1], 0.f) * w00 + fmaxf(s0[0][3], 0.f) * w01;
        mma::mma_mx8(s1[1], qa[1][3], kb0 + 2u, sa1, 0x7F7F7F7Fu);
        idx_relu_accum(acc + 0u, s1[0], w10, w11);
        mma::mma_mx8(s0[2], qa[0][3], kb1, sa0, 0x7F7F7F7Fu);
        acc[2] = fmaxf(s0[1][0], 0.f) * w00 + fmaxf(s0[1][2], 0.f) * w01;
        acc[3] = fmaxf(s0[1][1], 0.f) * w00 + fmaxf(s0[1][3], 0.f) * w01;
        mma::mma_mx8(s1[2], qa[1][3], kb1, sa1, 0x7F7F7F7Fu);
        idx_relu_accum(acc + 2u, s1[1], w10, w11);
        mma::mma_mx8(s0[3], qa[0][3], kb1 + 2u, sa0, 0x7F7F7F7Fu);
        acc[4] = fmaxf(s0[2][0], 0.f) * w00 + fmaxf(s0[2][2], 0.f) * w01;
        acc[5] = fmaxf(s0[2][1], 0.f) * w00 + fmaxf(s0[2][3], 0.f) * w01;
        mma::mma_mx8(s1[3], qa[1][3], kb1 + 2u, sa1, 0x7F7F7F7Fu);
        idx_relu_accum(acc + 4u, s1[2], w10, w11);
        acc[6] = fmaxf(s0[3][0], 0.f) * w00 + fmaxf(s0[3][2], 0.f) * w01;
        acc[7] = fmaxf(s0[3][1], 0.f) * w00 + fmaxf(s0[3][3], 0.f) * w01;
        idx_relu_accum(acc + 6u, s1[3], w10, w11);
    }
}
static __device__ __forceinline__ void idx_qtile_fp8_subtile(
    const u8 tile[32][128], const u32 qa[2][4][4], const u32 q_sa[2], const float w_reg[2][2],
    u32 krow0, u32 krow1, u32 l_ch, u32 l_row7, float acc[8], bool& has_prev, u32& prev_j,
    mma::y_t* out, u64 out_off, u32 j, u32 je, u32 my_to, u32 lane, u32 g, u32 t) {
    if (j < my_to) {
        if (has_prev) idx_qt_fp8_score_pipe<true>(tile, qa, q_sa, w_reg, krow0, krow1, l_ch, l_row7, acc, out, out_off, prev_j, je, my_to, g, t);
        else idx_qt_fp8_score_pipe<false>(tile, qa, q_sa, w_reg, krow0, krow1, l_ch, l_row7, acc, out, out_off, 0u, je, my_to, g, t);
        prev_j = j; has_prev = true;
    } else {
        if (has_prev) { idx_qt_reduce_store(acc, out, out_off, prev_j, je, my_to, g, t); has_prev = false; }
        if (j + lane < je) mma::store_y(out, out_off + j + lane, attn_neg_inf());
    }
}
static __device__ __forceinline__ void idx_qtile_fp8_body(
    const mma::x_t* q, const void* k_ptr, const mma::o_t* weights, const u32* slots, const u32* positions,
    mma::y_t* out, u32 rows, u32 out_keys, u32 live_keys, u32 context, u32 masked, u32 tile_keys,
    const u32* page_table, u32 page_shift, idx_qt_fp8_smem& sm) {
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 r0 = blockIdx.y << 3u, row = r0 + warp;
    u32 j_begin = blockIdx.x * tile_keys, j_end = min(j_begin + tile_keys, out_keys);
    if (r0 >= rows || j_begin >= j_end) return;
    u32 nr = min(rows - r0, 8u);
    if (tid < 8u) {
        u32 r = r0 + tid, ok = tid < nr;
        u32 to = ok ? ((masked == 1u && positions[r] < live_keys) ? (positions[r] + 1u) : live_keys) : 0u;
        u32 same = ok ? (slots[r] == slots[r0] ? 1u : 0u) : 1u;
        for (u32 o = 1u; o < 8u; o <<= 1u) { to = max(to, __shfl_xor_sync(0xFFu, to, o)); same &= __shfl_xor_sync(0xFFu, same, o); }
        if (tid == 0u) { sm.max_to = to; sm.same_slot = same; sm.r0 = r0; sm.nr = nr; sm.j_begin = j_begin; sm.j_end = j_end; }
    }
    prim::block_sync();
    u32 my_to = (row < rows) ? ((masked == 1u && positions[row] < live_keys) ? (positions[row] + 1u) : live_keys) : 0u;
    u64 out_off = u64(row) * out_keys;
    if (sm.j_begin >= sm.max_to) {
        if (row < rows) idx_fill_neg_inf(out, out_off, sm.j_begin, sm.j_end, lane, 32u);
        return;
    }
    u32 qa[2][4][4], q_sa[2];
    float w_reg[2][2];
    if (row < rows) {
        const mma::x_t* qb = q + u64(row) * 4096ull;
        const mma::o_t* wb = weights + u64(row) * 32ull;
#pragma unroll
        for (u32 hi = 0u; hi < 2u; hi++) {
            u32 h0 = hi * 16u, sa_pack = 0u;
            w_reg[hi][0] = mma::load_o(wb, h0 + g); w_reg[hi][1] = mma::load_o(wb, h0 + g + 8u);
            const mma::x_t* q0 = qb + u64(h0 + g) * 128ull;
            const mma::x_t* q8 = qb + u64(h0 + g + 8u) * 128ull;
#pragma unroll
            for (u32 ds = 0u; ds < 4u; ds++) {
                u32 k0 = (ds << 5u) + (t << 2u);
                float inv0, inv1;
                float4 a0 = mma::load_x4(q0 + k0);
                float4 b0 = mma::load_x4(q0 + k0 + 16u);
                float4 a1 = mma::load_x4(q8 + k0);
                float4 b1 = mma::load_x4(q8 + k0 + 16u);
                u32 sc0 = mla_max4_scale(a0, b0, inv0), sc1 = mla_max4_scale(a1, b1, inv1);
                sa_pack |= (((lane & 1u) ? sc1 : sc0) & 0xFFu) << (ds << 3u);
                qa[hi][ds][0] = mla_pack4_fp8(a0, inv0); qa[hi][ds][1] = mla_pack4_fp8(a1, inv1);
                qa[hi][ds][2] = mla_pack4_fp8(b0, inv0); qa[hi][ds][3] = mla_pack4_fp8(b1, inv1);
            }
            q_sa[hi] = sa_pack;
        }
    }
    u32 krow0 = ((lane >> 4u) << 3u) + (lane & 7u), krow1 = 16u + krow0, l_ch = (lane >> 3u) & 1u, l_row7 = lane & 7u;
    u32 passes = sm.same_slot ? 1u : sm.nr;
    for (u32 pass = 0u; pass < passes; pass++) {
        u32 cur_slot = slots[sm.r0 + pass];
        bool active = sm.same_slot ? (row < rows) : (warp == pass);
        u32 lim = sm.same_slot ? sm.max_to : ((masked == 1u && positions[sm.r0 + pass] < live_keys) ? (positions[sm.r0 + pass] + 1u) : live_keys);
        u32 je = sm.j_end, jb = sm.j_begin, j_lim = min(lim, je);
        if (jb < j_lim) idx_qt_stage64_fp8(k_ptr, sm.k[0], cur_slot, context, jb, lim, page_table, page_shift, tid);
        if (jb + 64u < j_lim) idx_qt_stage64_fp8(k_ptr, sm.k[1], cur_slot, context, jb + 64u, lim, page_table, page_shift, tid);
        u32 st = 0u, j0 = jb, prev_j = 0u;
        bool has_prev = false;
        float acc[8];
        for (; j0 < j_lim; j0 += 64u) {
            if (j0 + 64u < j_lim) attn_cp_wait1();
            else attn_cp_wait0();
            prim::block_sync();
            if (j0 + 128u < j_lim) {
                u32 wr = (st == 0u) ? 2u : (st - 1u);
                idx_qt_stage64_fp8(k_ptr, sm.k[wr], cur_slot, context, j0 + 128u, lim, page_table, page_shift, tid);
            }
            if (active) {
                idx_qtile_fp8_subtile(sm.k[st], qa, q_sa, w_reg, krow0, krow1, l_ch, l_row7, acc, has_prev, prev_j, out, out_off, j0, je, my_to, lane, g, t);
                if (j0 + 32u < je) {
                    idx_qtile_fp8_subtile(sm.k[st] + 32u, qa, q_sa, w_reg, krow0, krow1, l_ch, l_row7, acc, has_prev, prev_j, out, out_off, j0 + 32u, je, my_to, lane, g, t);
                }
            }
            st = (st == 2u) ? 0u : (st + 1u);
        }
        if (active && has_prev) idx_qt_reduce_store(acc, out, out_off, prev_j, je, my_to, g, t);
        if (active && j0 < je) idx_fill_neg_inf(out, out_off, j0, je, lane, 32u);
        if (pass + 1u < passes) prim::block_sync();
    }
}
static __device__ __forceinline__ void idx_fp8_d128_body(
    const mma::x_t* q, const void* k_ptr, const mma::o_t* weights, const u32* slots, const u32* positions,
    mma::y_t* out, u32 rows, u32 out_keys, u32 live_keys, u32 context, u32 heads, u32 masked, u32 tile_keys,
    const u32* page_table, u32 page_shift, idx_fp8_smem& sm) {
    u32 row = blockIdx.y, j_begin = blockIdx.x * tile_keys, j_end = min(j_begin + tile_keys, out_keys);
    if (row >= rows || j_begin >= j_end) return;
    u32 tid = threadIdx.x, slot = slots[row], to = (masked == 1u && positions[row] < live_keys) ? (positions[row] + 1u) : live_keys;
    mma::y_t* out_row = out + u64(row) * out_keys;
    float neg = attn_neg_inf();
    if (j_begin >= to) { for (u32 j = j_begin + tid; j < j_end; j += 128u) mma::store_y(out_row, j, neg); return; }
    if (tid < heads) sm.w[tid] = mma::load_o(weights, u64(row) * heads + tid);
    u32 grp4 = tid >> 2u, t = tid & 3u, total_blocks = heads << 2u;
    const mma::x_t* q_base = q + u64(row) * heads * 128ull;
    for (u32 blk = grp4; blk < total_blocks; blk += 32u) {
        u32 h = blk >> 2u, ds = blk & 3u;
        const mma::x_t* qp = q_base + u64(h) * 128ull + u64(ds << 5u) + u64(t << 2u);
        float inv;
        float4 a0 = mma::load_x4(qp);
        float4 b0 = mma::load_x4(qp + 16u);
        u32 sc = mla_max4_scale(a0, b0, inv), ch0 = (ds << 1u) ^ (h & 7u), ch1 = ((ds << 1u) | 1u) ^ (h & 7u);
        *reinterpret_cast<u32*>(&sm.q[h][(ch0 << 4u) + (t << 2u)]) = mla_pack4_fp8(a0, inv);
        *reinterpret_cast<u32*>(&sm.q[h][(ch1 << 4u) + (t << 2u)]) = mla_pack4_fp8(b0, inv);
        if (t == 0u) sm.q_sc[h][ds] = sc;
    }
    prim::block_sync();
    u32 warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, q_r_off = lane & 15u, q_ch_bit = lane >> 4u;
    u32 k_r = ((lane >> 4u) << 3u) + (lane & 7u), k_ch_bit = (lane >> 3u) & 1u, l_row7 = lane & 7u;
    const u8* kp = static_cast<const u8*>(k_ptr);
    for (u32 j0 = j_begin + (warp << 4u); j0 < j_end; j0 += 64u) {
        if (j0 >= to) { if (lane < 16u && j0 + lane < j_end) mma::store_y(out_row, j0 + lane, neg); continue; }
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) {
            u32 idx = lane + (i << 5u), kr = idx >> 3u, c = idx & 7u, j = j0 + kr;
            uint4 pk = (j < to) ? *reinterpret_cast<const uint4*>(kp + kv_row_at(page_table, slot, j, context, page_shift) * 128ull + u64(c) * 16ull) : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sm.k[warp][kr][(c ^ (kr & 7u)) << 4u]) = pk;
        }
        __syncwarp();
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        for (u32 h0 = 0u; h0 < heads; h0 += 16u) {
            float s0[4] = {}, s1[4] = {};
            u32 q_r = h0 + q_r_off, qr7 = q_r & 7u;
#pragma unroll
            for (u32 ds = 0u; ds < 4u; ds++) {
                u32 qa[4], kb[4], q_sw = (((ds << 1u) | q_ch_bit) ^ qr7) << 4u, k_sw = (((ds << 1u) | k_ch_bit) ^ l_row7) << 4u;
                attn_ldm_x4(qa, &sm.q[q_r][q_sw]); attn_ldm_x4(kb, &sm.k[warp][k_r][k_sw]);
                u32 b0[2] = {kb[0], kb[1]}, b1[2] = {kb[2], kb[3]}, sa = sm.q_sc[h0 + g + ((lane & 1u) << 3u)][ds];
                mma::mma_mx8(s0, qa, b0, sa, 0x7F7F7F7Fu); mma::mma_mx8(s1, qa, b1, sa, 0x7F7F7F7Fu);
            }
            float w0 = sm.w[h0 + g], w1 = sm.w[h0 + g + 8u];
            acc[0] += fmaxf(s0[0], 0.f) * w0 + fmaxf(s0[2], 0.f) * w1; acc[1] += fmaxf(s0[1], 0.f) * w0 + fmaxf(s0[3], 0.f) * w1;
            acc[2] += fmaxf(s1[0], 0.f) * w0 + fmaxf(s1[2], 0.f) * w1; acc[3] += fmaxf(s1[1], 0.f) * w0 + fmaxf(s1[3], 0.f) * w1;
        }
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) {
            acc[i] += __shfl_xor_sync(0xFFFFFFFFu, acc[i], 4u);
            acc[i] += __shfl_xor_sync(0xFFFFFFFFu, acc[i], 8u);
            acc[i] += __shfl_xor_sync(0xFFFFFFFFu, acc[i], 16u);
        }
        if (g == 0u) {
            u32 k0 = j0 + (t << 1u), k2 = j0 + 8u + (t << 1u);
            if (k0 < j_end) mma::store_y(out_row, k0, (k0 < to) ? acc[0] : neg);
            if (k0 + 1u < j_end) mma::store_y(out_row, k0 + 1u, (k0 + 1u < to) ? acc[1] : neg);
            if (k2 < j_end) mma::store_y(out_row, k2, (k2 < to) ? acc[2] : neg);
            if (k2 + 1u < j_end) mma::store_y(out_row, k2 + 1u, (k2 + 1u < to) ? acc[3] : neg);
        }
    }
}
#endif

#define IDX_DEF(NAME, QT_NAME, FMT) \
    extern "C" __global__ IDX_BOUNDS void NAME(const mma::x_t* q, const void* k, const mma::o_t* weights, const u32* slots, const u32* positions, mma::y_t* out, u32 rows, u32 out_keys, u32 live_keys, u32 context, u32 heads, u32 dim, u32 masked, u32 tile_keys, const u32* page_table, u32 page_shift) { \
        __shared__ idx_smem sm; \
        idx_body<FMT>(q, k, weights, slots, positions, out, rows, out_keys, live_keys, context, heads, dim, masked, tile_keys, page_table, page_shift, sm); \
    } \
    extern "C" __global__ __launch_bounds__(256, IDX_QT_MIN_BLOCKS) void QT_NAME(const mma::x_t* q, const void* k, const mma::o_t* weights, const u32* slots, const u32* positions, mma::y_t* out, u32 rows, u32 out_keys, u32 live_keys, u32 context, u32 heads, u32 dim, u32 masked, u32 tile_keys, const u32* page_table, u32 page_shift) { \
        (void)heads; (void)dim; __shared__ idx_qt_smem sm; \
        idx_qtile_body<FMT>(q, k, weights, slots, positions, out, rows, out_keys, live_keys, context, masked, tile_keys, page_table, page_shift, sm); \
    }

IDX_DEF(tessera_indexer_fp8, tessera_indexer_qt_fp8, 0u)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
extern "C" __global__ IDX_D128_BOUNDS void tessera_indexer_mx8(const mma::x_t* q, const void* k, const mma::o_t* weights, const u32* slots, const u32* positions, mma::y_t* out, u32 rows, u32 out_keys, u32 live_keys, u32 context, u32 heads, u32 dim, u32 masked, u32 tile_keys, const u32* page_table, u32 page_shift) {
    (void)dim;
    __shared__ idx_fp8_smem sm;
    idx_fp8_d128_body(q, k, weights, slots, positions, out, rows, out_keys, live_keys, context, heads, masked, tile_keys, page_table, page_shift, sm);
}
extern "C" __global__ __launch_bounds__(256, IDX_QT_MIN_BLOCKS) void tessera_indexer_qt_mx8(const mma::x_t* q, const void* k, const mma::o_t* weights, const u32* slots, const u32* positions, mma::y_t* out, u32 rows, u32 out_keys, u32 live_keys, u32 context, u32 heads, u32 dim, u32 masked, u32 tile_keys, const u32* page_table, u32 page_shift) {
    (void)heads; (void)dim;
    __shared__ idx_qt_fp8_smem sm;
    idx_qtile_fp8_body(q, k, weights, slots, positions, out, rows, out_keys, live_keys, context, masked, tile_keys, page_table, page_shift, sm);
}
#else
extern "C" __global__ IDX_D128_BOUNDS void tessera_indexer_mx8(const mma::x_t* q, const void* k, const mma::o_t* weights, const u32* slots, const u32* positions, mma::y_t* out, u32 rows, u32 out_keys, u32 live_keys, u32 context, u32 heads, u32 dim, u32 masked, u32 tile_keys, const u32* page_table, u32 page_shift) {
    __shared__ idx_smem sm;
    idx_body<0u>(q, k, weights, slots, positions, out, rows, out_keys, live_keys, context, heads, dim, masked, tile_keys, page_table, page_shift, sm);
}
extern "C" __global__ __launch_bounds__(256, IDX_QT_MIN_BLOCKS) void tessera_indexer_qt_mx8(const mma::x_t* q, const void* k, const mma::o_t* weights, const u32* slots, const u32* positions, mma::y_t* out, u32 rows, u32 out_keys, u32 live_keys, u32 context, u32 heads, u32 dim, u32 masked, u32 tile_keys, const u32* page_table, u32 page_shift) {
    (void)heads; (void)dim;
    __shared__ idx_qt_smem sm;
    idx_qtile_body<0u>(q, k, weights, slots, positions, out, rows, out_keys, live_keys, context, masked, tile_keys, page_table, page_shift, sm);
}
#endif
IDX_DEF(tessera_indexer_bf16, tessera_indexer_qt_bf16, 1u)
IDX_DEF(tessera_indexer_f32, tessera_indexer_qt_f32, 2u)

#endif
