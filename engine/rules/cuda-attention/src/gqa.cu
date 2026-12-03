#include <tessera/1/core>
#include <tessera/1/mma>
#include "mla_common.cuh"

#if defined(TESSERA_CUDA)

#define GQA_THREAD_NAME(N, NAME) t ## N ## _ ## NAME
#define GQA_THREAD_ENTRY(N, NAME) GQA_THREAD_NAME(N, NAME)
#ifdef Y_BF16
#define GQA_REDUCE_FORM_(NAME) bf16_ ## NAME
#define GQA_REDUCE_FORM(NAME) GQA_REDUCE_FORM_(NAME)
#else
#define GQA_REDUCE_FORM(NAME) NAME
#endif
#ifndef GQA_MIN_BLOCKS
#define GQA_MIN_BLOCKS 4
#endif
#ifndef GQA_REDUCE_MIN_BLOCKS
#define GQA_REDUCE_MIN_BLOCKS 4
#endif

struct alignas(16) gqa_smem {
    u32 k[16][64], v[16][64];
    float red[4][16][16];
    u32 p16[16][8];
    float m[16], l[16], corr[16];
    u32 r_slot[16], r_from[16], r_to[16];
};

static __device__ __forceinline__ u32 gqa_sw(u32 r, u32 c) {
    return c ^ (r & 7u) ^ ((c >> 3u) & 1u);
}

static __device__ __forceinline__ float gqa_exp2(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

static __device__ __forceinline__ u64 gqa_kv_base(
    const u32* pt_slot, u64 slot_ctx, u32 j, u32 ring_j, u32 page_shift, u32 page_mask,
    u32 kv_heads, u32 kv_head, bool& is_host) {
    u64 row;
    if (page_shift == 0u) {
        is_host = false;
        row = slot_ctx + j;
    } else if (page_shift == 32u) {
        is_host = false;
        row = slot_ctx + ring_j;
    } else {
        u32 e = __ldg(pt_slot + (j >> page_shift));
        is_host = (e >> 30u) != 0u;
        row = (u64(e & 0x3FFFFFFFu) << page_shift) | u64(j & page_mask);
    }
    return (row * kv_heads + kv_head) << 7u;
}

static __device__ __forceinline__ uint4 gqa_load_fp8(
    const void* dev, const void* host, u64 kb, u32 l8, bool valid, bool is_host) {
    if (!valid) return make_uint4(0u, 0u, 0u, 0u);
    const u8* p = static_cast<const u8*>(is_host ? host : dev) + kb + u64(l8) * 16ull;
    return is_host ? *reinterpret_cast<const uint4*>(p)
                   : __ldg(reinterpret_cast<const uint4*>(p));
}

static __device__ __forceinline__ void gqa_unpack_fp8_sw(uint4 r, u32 tk, u32 l8, u32 dst[64]) {
    u32 c0 = gqa_sw(tk, l8 << 1u) << 2u;
    u32 c1 = gqa_sw(tk, (l8 << 1u) | 1u) << 2u;
    *reinterpret_cast<uint4*>(dst + c0) = make_uint4(
        attn_e4m3_f16x2(u16(r.x)), attn_e4m3_f16x2(u16(r.x >> 16u)),
        attn_e4m3_f16x2(u16(r.y)), attn_e4m3_f16x2(u16(r.y >> 16u)));
    *reinterpret_cast<uint4*>(dst + c1) = make_uint4(
        attn_e4m3_f16x2(u16(r.z)), attn_e4m3_f16x2(u16(r.z >> 16u)),
        attn_e4m3_f16x2(u16(r.w)), attn_e4m3_f16x2(u16(r.w >> 16u)));
}

static __device__ __forceinline__ void gqa_stage_bf16_sw(
    const void* dev, const void* host, u64 kb, u32 tk, u32 l8, bool valid, bool is_host,
    u32 dst[64]) {
    const u16* src = static_cast<const u16*>(is_host ? host : dev) + kb;
    u32* d0 = dst + (gqa_sw(tk, l8) << 2u);
    u32* d1 = dst + (gqa_sw(tk, l8 + 8u) << 2u);
    if (is_host) {
        *reinterpret_cast<uint4*>(d0) = valid ? *reinterpret_cast<const uint4*>(src + l8 * 8u) : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(d1) = valid ? *reinterpret_cast<const uint4*>(src + (l8 + 8u) * 8u) : make_uint4(0u, 0u, 0u, 0u);
    } else {
        u32 bytes = valid ? 16u : 0u;
        attn_cp_async16(d0, src + l8 * 8u, bytes);
        attn_cp_async16(d1, src + (l8 + 8u) * 8u, bytes);
    }
    attn_cp_commit();
}

static __device__ __forceinline__ void gqa_stage_f32_sw(
    const void* dev, const void* host, u64 kb, u32 tk, u32 l8, bool valid, bool is_host,
    u32 dst[64]) {
    const float* src = static_cast<const float*>(is_host ? host : dev) + kb;
#pragma unroll
    for (u32 h = 0u; h < 2u; h++) {
        u32 c = l8 + (h << 3u);
        uint4 packed = make_uint4(0u, 0u, 0u, 0u);
        if (valid) {
            float4 a = *reinterpret_cast<const float4*>(src + u64(c) * 8ull);
            float4 b = *reinterpret_cast<const float4*>(src + u64(c) * 8ull + 4ull);
            packed = make_uint4(
                mma::f32x2_to_f16x2(a.x, a.y), mma::f32x2_to_f16x2(a.z, a.w),
                mma::f32x2_to_f16x2(b.x, b.y), mma::f32x2_to_f16x2(b.z, b.w));
        }
        *reinterpret_cast<uint4*>(dst + (gqa_sw(tk, c) << 2u)) = packed;
    }
}

template <bool USE_BF16>
static __device__ __forceinline__ void gqa_qk_sw(
    const u32 q_reg[2][4], const u32 sm_k[16][64], float red[4][16][16],
    u32 warp, u32 lane, u32 g, u32 t) {
    float s0[4] = {0.f, 0.f, 0.f, 0.f}, s1[4] = {0.f, 0.f, 0.f, 0.f};
    u32 krow = ((lane >> 4u) << 3u) | (lane & 7u), kchk = (lane >> 3u) & 1u;
#pragma unroll
    for (u32 step = 0u; step < 2u; step++) {
        u32 c = (warp << 2u) + (step << 1u) + kchk;
        u32 kb[4];
        attn_ldm_x4(kb, &sm_k[krow][gqa_sw(krow, c) << 2u]);
        u32 b0[2] = {kb[0], kb[1]}, b1[2] = {kb[2], kb[3]};
        attn_mma<USE_BF16>(s0, q_reg[step], b0);
        attn_mma<USE_BF16>(s1, q_reg[step], b1);
    }
    *reinterpret_cast<float2*>(&red[warp][g][t << 1u]) = make_float2(s0[0], s0[1]);
    *reinterpret_cast<float2*>(&red[warp][g + 8u][t << 1u]) = make_float2(s0[2], s0[3]);
    *reinterpret_cast<float2*>(&red[warp][g][8u + (t << 1u)]) = make_float2(s1[0], s1[1]);
    *reinterpret_cast<float2*>(&red[warp][g + 8u][8u + (t << 1u)]) = make_float2(s1[2], s1[3]);
}

template <bool USE_BF16>
static __device__ __forceinline__ void gqa_softmax_128(
    const float red[4][16][16], u32 r_sm, u32 k8, u32 j0, u32 r_from, u32 r_to,
    float sc_log2, float m[16], float l[16], float corr[16], u32 p16[16][8]) {
    u32 c2 = k8 << 1u, k0 = j0 + c2;
    bool ok0 = (k0 >= r_from && k0 < r_to), ok1 = (k0 + 1u >= r_from && k0 + 1u < r_to);
    float2 r0 = *reinterpret_cast<const float2*>(&red[0][r_sm][c2]);
    float2 r1 = *reinterpret_cast<const float2*>(&red[1][r_sm][c2]);
    float2 r2 = *reinterpret_cast<const float2*>(&red[2][r_sm][c2]);
    float2 r3 = *reinterpret_cast<const float2*>(&red[3][r_sm][c2]);
    float neg_inf = attn_neg_inf();
    float x0 = ok0 ? (r0.x + r1.x + r2.x + r3.x) * sc_log2 : neg_inf;
    float x1 = ok1 ? (r0.y + r1.y + r2.y + r3.y) * sc_log2 : neg_inf;
    float tmax = fmaxf(x0, x1);
    tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 1u, 8));
    tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 2u, 8));
    tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 4u, 8));
    float om = m[r_sm], nm = fmaxf(om, tmax);
    float p0 = ok0 ? gqa_exp2(x0 - nm) : 0.0f;
    float p1 = ok1 ? gqa_exp2(x1 - nm) : 0.0f;
    p16[r_sm][k8] = attn_pack2<USE_BF16>(p0, p1);
    float ps = p0 + p1;
    ps += __shfl_xor_sync(0xFFFFFFFFu, ps, 1u, 8);
    ps += __shfl_xor_sync(0xFFFFFFFFu, ps, 2u, 8);
    ps += __shfl_xor_sync(0xFFFFFFFFu, ps, 4u, 8);
    if (k8 == 0u) {
        float ol = l[r_sm];
        float alpha = (ol > 0.0f) ? gqa_exp2(om - nm) : 0.0f;
        m[r_sm] = nm;
        l[r_sm] = ol * alpha + ps;
        corr[r_sm] = alpha;
    }
}

template <bool USE_BF16>
static __device__ __forceinline__ void gqa_pv_sw(
    float o[4][4], const u32 p16[16][8], const float corr[16], const u32 sm_v[16][64],
    u32 warp, u32 lane, u32 g, u32 t) {
    u32 a_p[4] = {p16[g][t], p16[g + 8u][t], p16[g][t + 4u], p16[g + 8u][t + 4u]};
    float c0 = corr[g], c1 = corr[g + 8u];
#pragma unroll
    for (u32 nt = 0u; nt < 4u; nt++) {
        o[nt][0] *= c0; o[nt][1] *= c0; o[nt][2] *= c1; o[nt][3] *= c1;
    }
    u32 vrow = lane & 15u, vchk = lane >> 4u;
#pragma unroll
    for (u32 nt = 0u; nt < 4u; nt += 2u) {
        u32 c = (warp << 2u) + nt + vchk;
        u32 bv[4];
        attn_ldm_x4_t(bv, &sm_v[vrow][gqa_sw(vrow, c) << 2u]);
        u32 b0[2] = {bv[0], bv[1]}, b1[2] = {bv[2], bv[3]};
        attn_mma<USE_BF16>(o[nt], a_p, b0);
        attn_mma<USE_BF16>(o[nt + 1u], a_p, b1);
    }
}

template <u32 KV_FMT>
static __device__ __forceinline__ void gqa_attend_body(
    const mma::x_t* q, const void* k_ptr, const void* v_ptr, const u32* slots,
    const u32* positions, const float* sinks, mma::y_t* part, float scale, u32 rows, u32 keys,
    u32 context, u32 heads, u32 kv_heads, u32 before, u32 after, u32 splits,
    const u32* page_table, u32 page_shift, u32 has_sinks, const void* k_host, const void* v_host,
    gqa_smem& sm) {
    constexpr bool USE_BF16 = (KV_FMT == 1u);
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2 = 0.6931471805599453f;
    float sc_log2 = scale * LOG2E;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 gqa = heads / kv_heads, nh = (gqa < 16u) ? gqa : 16u, per_kv = (gqa + 15u) >> 4u;
    u32 r_tile = (KV_FMT != 2u && gqa <= 8u) ? ((16u / gqa < rows) ? (16u / gqa) : rows) : 1u;
    u32 row_groups = (rows + r_tile - 1u) / r_tile;
    u32 kg_groups = kv_heads * per_kv, split = blockIdx.x, rg = blockIdx.y / kg_groups, kg = blockIdx.y % kg_groups;
    if (rg >= row_groups || split >= splits) return;
    u32 r_start = ((row_groups - 1u) - rg) * r_tile;
    u32 nr = (r_start + r_tile <= rows) ? r_tile : (rows - r_start), nm = nr * nh;
    u32 kv_head = kg / per_kv, h0 = kv_head * gqa + ((kg % per_kv) << 4u);
    if (tid < nr) {
        u32 r = r_start + tid, pos = positions[r];
        sm.r_slot[tid] = slots[r];
        sm.r_from[tid] = (pos > before) ? (pos - before) : 0u;
        sm.r_to[tid] = (pos + after < keys) ? (pos + after + 1u) : keys;
    }
    // Load Q directly into MMA registers.
    bool q_ok0 = g < nm, q_ok8 = (g + 8u) < nm;
    const mma::x_t* qp0 = q_ok0 ? (q + u64((r_start + g / nh) * heads + h0 + g % nh) * 128ull) : nullptr;
    const mma::x_t* qp8 = q_ok8 ? (q + u64((r_start + (g + 8u) / nh) * heads + h0 + (g + 8u) % nh) * 128ull) : nullptr;
    u32 q_reg[2][4];
#pragma unroll
    for (u32 step = 0u; step < 2u; step++) {
        u32 off = (warp * 2u + step) * 16u + (t << 1u);
        q_reg[step][0] = q_ok0 ? attn_load_pack2<USE_BF16>(qp0 + off) : 0u;
        q_reg[step][1] = q_ok8 ? attn_load_pack2<USE_BF16>(qp8 + off) : 0u;
        q_reg[step][2] = q_ok0 ? attn_load_pack2<USE_BF16>(qp0 + off + 8u) : 0u;
        q_reg[step][3] = q_ok8 ? attn_load_pack2<USE_BF16>(qp8 + off + 8u) : 0u;
    }
    prim::block_sync();
    u32 tk = tid >> 3u, lane8 = tid & 7u, d_base = warp << 5u;
    u32 page_mask = (page_shift > 0u && page_shift < 32u) ? ((1u << page_shift) - 1u) : 0u;
    u32 ring_step = (page_shift == 32u) ? ((context >= 16u) ? 16u : (16u % context)) : 0u;
    u32 done = 0u, all_mask = (1u << nr) - 1u;
    for (u32 first = 0u; first < nr; first++) {
        if ((done >> first) & 1u) continue;
        u32 cur_slot = sm.r_slot[first];
        u32 u_from = sm.r_from[first], u_to = sm.r_to[first], grp = 1u << first;
        for (u32 pass = 0u; pass < nr; pass++) {
            bool grew = false;
            for (u32 ri = first + 1u; ri < nr; ri++) {
                if ((((done | grp) >> ri) & 1u) || sm.r_slot[ri] != cur_slot) continue;
                u32 rf = sm.r_from[ri], rt = sm.r_to[ri];
                if (rf <= u_to && rt >= u_from) {
                    if (rf < u_from) u_from = rf;
                    if (rt > u_to) u_to = rt;
                    grp |= 1u << ri;
                    grew = true;
                }
            }
            if (!grew) break;
        }
        done |= grp;
        u32 total_p = (u_to > u_from) ? (u_to - u_from) : 0u;
        u32 per = ((((total_p + 15u) >> 4u) + splits - 1u) / splits) << 4u;
        u32 p_begin = u_from + split * per, p_end = p_begin + per;
        if (p_begin > u_to) p_begin = u_to;
        if (p_end > u_to) p_end = u_to;
        if (p_begin >= p_end) {
            for (u32 ri = first; ri < nr; ri++)
                if ((grp >> ri) & 1u)
                    attn_store_empty<128u, 132u, 128u>(part, sinks, has_sinks, r_start + ri, heads, h0, nh, split, splits, tid);
            continue;
        }
        if (tid < 16u) {
            if (tid < nm && ((grp >> (tid / nh)) & 1u)) {
                attn_init_head_state(sm.m[tid], sm.l[tid], sinks, has_sinks, split, h0 + tid % nh);
                if (sm.l[tid] > 0.0f) sm.m[tid] *= LOG2E;
            } else { sm.m[tid] = attn_neg_inf(); sm.l[tid] = 0.0f; }
            sm.corr[tid] = 0.0f;
        }
        // Hoist per-row softmax bounds and ring index.
        u32 r_ri = tk / nh;
        bool r_active = (tk < nm) && (((grp >> r_ri) & 1u) != 0u);
        u32 r_from = r_active ? sm.r_from[r_ri] : 1u;
        u32 r_to = r_active ? ((sm.r_to[r_ri] < p_end) ? sm.r_to[r_ri] : p_end) : 0u;
        u64 slot_ctx = u64(cur_slot) * context;
        const u32* pt_slot = page_table + slot_ctx;
        u32 ring_j = (page_shift == 32u) ? ((p_begin + tk) % context) : 0u;
        float o[4][4];
#pragma unroll
        for (u32 nt = 0u; nt < 4u; nt++) o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.0f;
        auto advance_kv = [&](u32 j, bool& valid, bool& is_host) -> u64 {
            if (page_shift == 32u) { ring_j += ring_step; if (ring_j >= context) ring_j -= context; }
            valid = j < p_end;
            is_host = false;
            return valid ? gqa_kv_base(pt_slot, slot_ctx, j, ring_j, page_shift, page_mask, kv_heads, kv_head, is_host) : 0ull;
        };
        if constexpr (KV_FMT < 2u) {
            bool v0 = (p_begin + tk) < p_end, ih0 = false;
            u64 kb0 = v0 ? gqa_kv_base(pt_slot, slot_ctx, p_begin + tk, ring_j, page_shift, page_mask, kv_heads, kv_head, ih0) : 0ull;
            if constexpr (KV_FMT == 0u) {
                uint4 k_cur = gqa_load_fp8(k_ptr, k_host, kb0, lane8, v0, ih0);
                uint4 v_cur = gqa_load_fp8(v_ptr, v_host, kb0, lane8, v0, ih0);
                gqa_unpack_fp8_sw(k_cur, tk, lane8, sm.k[tk]);
                prim::block_sync();
                for (u32 j0 = p_begin; j0 < p_end; j0 += 16u) {
                    bool has_next = (j0 + 16u) < p_end, v_next = false, ih_next = false;
                    uint4 k_next;
                    u64 kb_next = has_next ? advance_kv(j0 + 16u + tk, v_next, ih_next) : 0ull;
                    if (has_next) k_next = gqa_load_fp8(k_ptr, k_host, kb_next, lane8, v_next, ih_next);
                    gqa_qk_sw<false>(q_reg, sm.k, sm.red, warp, lane, g, t);
                    prim::block_sync();
                    gqa_unpack_fp8_sw(v_cur, tk, lane8, sm.v[tk]);
                    if (has_next) v_cur = gqa_load_fp8(v_ptr, v_host, kb_next, lane8, v_next, ih_next);
                    gqa_softmax_128<false>(sm.red, tk, lane8, j0, r_from, r_to, sc_log2, sm.m, sm.l, sm.corr, sm.p16);
                    prim::block_sync();
                    gqa_pv_sw<false>(o, sm.p16, sm.corr, sm.v, warp, lane, g, t);
                    if (has_next) { gqa_unpack_fp8_sw(k_next, tk, lane8, sm.k[tk]); prim::block_sync(); }
                }
            } else {
                auto stage_v_sync = [&](u64 kb, bool valid, bool ih) {
                    gqa_stage_bf16_sw(v_ptr, v_host, kb, tk, lane8, valid, ih, sm.v[tk]);
                    attn_cp_wait1();
                    prim::block_sync();
                };
                gqa_stage_bf16_sw(k_ptr, k_host, kb0, tk, lane8, v0, ih0, sm.k[tk]);
                stage_v_sync(kb0, v0, ih0);
                for (u32 j0 = p_begin; j0 < p_end; j0 += 16u) {
                    bool has_next = (j0 + 16u) < p_end, v_next = false, ih_next = false;
                    gqa_qk_sw<true>(q_reg, sm.k, sm.red, warp, lane, g, t);
                    prim::block_sync();
                    u64 kb_next = has_next ? advance_kv(j0 + 16u + tk, v_next, ih_next) : 0ull;
                    if (has_next) gqa_stage_bf16_sw(k_ptr, k_host, kb_next, tk, lane8, v_next, ih_next, sm.k[tk]);
                    gqa_softmax_128<true>(sm.red, tk, lane8, j0, r_from, r_to, sc_log2, sm.m, sm.l, sm.corr, sm.p16);
                    if (has_next) attn_cp_wait1(); else attn_cp_wait0();
                    prim::block_sync();
                    gqa_pv_sw<true>(o, sm.p16, sm.corr, sm.v, warp, lane, g, t);
                    if (has_next) { prim::block_sync(); stage_v_sync(kb_next, v_next, ih_next); }
                }
            }
        } else {
            prim::block_sync();
            for (u32 j0 = p_begin; j0 < p_end; j0 += 16u) {
                u32 j = j0 + tk;
                bool valid = j < p_end, is_host = false;
                u64 kb = valid ? gqa_kv_base(pt_slot, slot_ctx, j, ring_j, page_shift, page_mask, kv_heads, kv_head, is_host) : 0ull;
                if (page_shift == 32u) { ring_j += ring_step; if (ring_j >= context) ring_j -= context; }
                gqa_stage_f32_sw(k_ptr, k_host, kb, tk, lane8, valid, is_host, sm.k[tk]);
                gqa_stage_f32_sw(v_ptr, v_host, kb, tk, lane8, valid, is_host, sm.v[tk]);
                prim::block_sync();
                gqa_qk_sw<false>(q_reg, sm.k, sm.red, warp, lane, g, t);
                prim::block_sync();
                gqa_softmax_128<false>(sm.red, tk, lane8, j0, r_from, r_to, sc_log2, sm.m, sm.l, sm.corr, sm.p16);
                prim::block_sync();
                gqa_pv_sw<false>(o, sm.p16, sm.corr, sm.v, warp, lane, g, t);
                if (j0 + 16u < p_end) prim::block_sync();
            }
        }
#pragma unroll
        for (u32 h = 0u; h < 2u; h++) {
            u32 gh = g + (h << 3u);
            if (gh >= nm || !((grp >> (gh / nh)) & 1u)) continue;
            u32 row_i = r_start + gh / nh, head_i = h0 + gh % nh;
            float sc = (splits == 1u) ? ((sm.l[gh] > 0.0f) ? (1.0f / sm.l[gh]) : 0.0f) : 1.0f;
            mma::y_t* pg = part + ((splits == 1u) ? u64(row_i * heads + head_i) * 128ull
                                                  : (u64(row_i * heads + head_i) * splits + split) * 132ull);
#pragma unroll
            for (u32 nt = 0u; nt < 4u; nt++)
                mma::store_y2(pg + d_base + nt * 8u + (t << 1u), o[nt][h * 2u] * sc, o[nt][h * 2u + 1u] * sc);
        }
        if (splits > 1u && tid < nm && ((grp >> (tid / nh)) & 1u)) {
            u64 ob = (u64((r_start + tid / nh) * heads + h0 + tid % nh) * splits + split) * 132ull;
            float out_m = (sm.l[tid] > 0.0f) ? (sm.m[tid] * LN2) : attn_neg_inf();
            mma::store_y(part, ob + 128u, out_m);
            mma::store_y(part, ob + 129u, sm.l[tid]);
        }
        if (done != all_mask) prim::block_sync();
    }
}

#define GQA_DEF(NAME, T, FMT) \
    extern "C" __global__ __launch_bounds__(128, GQA_MIN_BLOCKS) void NAME(const mma::x_t* q, const T* k, const T* v, const u32* slots, const u32* positions, const float* sinks, mma::y_t* part, float scale, u32 rows, u32 keys, u32 context, u32 heads, u32 kv_heads, u32 before, u32 after, u32 splits, const u32* page_table, u32 page_shift, u32 has_sinks, const T* k_host, const T* v_host) { \
        __shared__ gqa_smem sm; \
        gqa_attend_body<FMT>(q, k, v, slots, positions, sinks, part, scale, rows, keys, context, heads, kv_heads, before, after, splits, page_table, page_shift, has_sinks, k_host, v_host, sm); \
    }

GQA_DEF(tessera_gqa_attend_fp8, u8, 0u)
GQA_DEF(tessera_gqa_attend_bf16, u16, 1u)
GQA_DEF(tessera_gqa_attend_f32, float, 2u)

// Warp-level reduction of split-K GQA partials for head_dim 128.
#ifndef GQA_REDUCE_THREADS
#define GQA_REDUCE_THREADS 128
#endif
#if GQA_REDUCE_THREADS == 128
#define GQA_REDUCE_NAME tessera_gqa_reduce
#else
#define GQA_REDUCE_NAME GQA_THREAD_ENTRY(GQA_REDUCE_THREADS, tessera_gqa_reduce)
#endif
extern "C" __global__ __launch_bounds__(GQA_REDUCE_THREADS, GQA_REDUCE_MIN_BLOCKS) void GQA_REDUCE_FORM(GQA_REDUCE_NAME)(
    const float* part, mma::y_t* out, u32 lists, u32 splits) {
    u32 list = blockIdx.x * (GQA_REDUCE_THREADS / 32u) + (threadIdx.x >> 5), lane = threadIdx.x & 31u;
    if (list >= lists) return;
    const float* base = part + u64(list) * splits * 132ull;
    float my_m = (lane < splits) ? base[u64(lane) * 132ull + 128ull] : attn_neg_inf();
    float my_l = (lane < splits) ? base[u64(lane) * 132ull + 129ull] : 0.0f;
    float best = (my_l > 0.0f) ? my_m : attn_neg_inf();
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1) best = fmaxf(best, __shfl_xor_sync(0xFFFFFFFFu, best, off));
    float my_w = (lane < splits && my_l > 0.0f) ? __expf(my_m - best) : 0.0f, denom = my_l * my_w;
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1) denom += __shfl_xor_sync(0xFFFFFFFFu, denom, off);
    float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
    u32 d4 = lane << 2;
    for (u32 s = 0u; s < splits; s++) {
        float w = __shfl_sync(0xFFFFFFFFu, my_w, s);
        if (w > 0.0f) attn_fma4(sum, base + u64(s) * 132ull + d4, w);
    }
    mma::store_y4(out + u64(list) * 128ull + d4, make_float4(sum.x * inv, sum.y * inv, sum.z * inv, sum.w * inv));
}

#endif
