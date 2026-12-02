#include <tessera/1/core>
#include <tessera/1/mma>
#include "mla_common.cuh"

#if defined(TESSERA_CUDA)

#ifndef GQA256_MIN_BLOCKS
#define GQA256_MIN_BLOCKS 2
#endif
#ifndef GQA256_FP8_MIN_BLOCKS
#define GQA256_FP8_MIN_BLOCKS 3
#endif
#ifndef GQA256_REDUCE_MIN_BLOCKS
#define GQA256_REDUCE_MIN_BLOCKS 4
#endif
#ifdef Y_BF16
#define GQA256_RED_NAME bf16_tessera_gqa256_reduce
#else
#define GQA256_RED_NAME tessera_gqa256_reduce
#endif
#if defined(X_BF16) && defined(Y_BF16)
#define GQA256_ATTN_NAME(BASE) bf16xy_##BASE
#elif defined(X_BF16)
#define GQA256_ATTN_NAME(BASE) bf16x_##BASE
#elif defined(Y_BF16)
#define GQA256_ATTN_NAME(BASE) bf16y_##BASE
#else
#define GQA256_ATTN_NAME(BASE) BASE
#endif

struct alignas(16) gqa256_smem {
    u16 k[16][264];
    u16 v[16][264];
    float red[4][16][16];
    u32 p16[16][8];
    float m[16], l[16], corr[16];
    u32 valid_mask;
};

static __device__ __forceinline__ u32 gqa256_pick(
    const u32* ids, u32 row, u32 picks, u32 from, u32 to, u32 p, u32 p_end) {
    if (p >= p_end) return 0xFFFFFFFFu;
    u32 c = ids[u64(row) * picks + p];
    return (c >= from && c < to) ? c : 0xFFFFFFFFu;
}

static __device__ __forceinline__ float gqa_exp2(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

static __device__ __forceinline__ float gqa_fmax(float a, float b) {
    return (a >= b || isnan(a)) ? a : b;
}

static __device__ __forceinline__ u32 gqa_e4m3x2_bf16x2(u16 pair) {
    u32 h = attn_e4m3_f16x2(pair);
    float f0, f1;
    asm("{.reg .b16 lo, hi; mov.b32 {lo, hi}, %2; cvt.f32.f16 %0, lo; cvt.f32.f16 %1, hi;}"
        : "=f"(f0), "=f"(f1) : "r"(h));
    return attn_pack2<true>(f0, f1);
}

static __device__ __forceinline__ uint4 gqa_fp8_unpack8(uint2 r) {
    return make_uint4(
        gqa_e4m3x2_bf16x2(u16(r.x)), gqa_e4m3x2_bf16x2(u16(r.x >> 16u)),
        gqa_e4m3x2_bf16x2(u16(r.y)), gqa_e4m3x2_bf16x2(u16(r.y >> 16u)));
}

struct alignas(16) gqa256_fp8_smem {
    u16 kv[32][264];
    float s[4][16][40];
    u32 p16[16][16];
    u64 row_off[2][32];
    float m[16];
    float l[16];
    float corr[16];
    u32 vmask[2];
    u32 host_mask[2];
    u32 p_next[2];
};

static __device__ __forceinline__ void gqa_fp8_resolve(
    const u32* ids, const u32* pt, u32 row, u32 slot, u32 kv_head, u32 kv_heads,
    u32 ctx, u32 sh, u32 picks, u32 from, u32 to, u32 p_start, u32 p_end,
    u32 tid, u32 buf, gqa256_fp8_smem& sm) {
    if (tid >= 32u) return;
    u32 p = p_start, vmask = 0u, j = 0xFFFFFFFFu;
    while (p < p_end) {
        j = gqa256_pick(ids, row, picks, from, to, p + tid, p_end);
        vmask = __ballot_sync(0xFFFFFFFFu, j != 0xFFFFFFFFu);
        if (vmask != 0u) break;
        p += 32u;
    }
    bool is_host = false;
    u64 off = 0ull;
    if (j != 0xFFFFFFFFu) {
        off = (kv_row_tier(pt, slot, j, ctx, sh, is_host) * kv_heads + kv_head) * 256ull;
    }
    u32 hmask = __ballot_sync(0xFFFFFFFFu, is_host);
    sm.row_off[buf][tid] = off;
    if (tid == 0u) {
        sm.vmask[buf] = vmask;
        sm.host_mask[buf] = hmask;
        sm.p_next[buf] = (vmask != 0u) ? (p + 32u) : p_end;
    }
}

static __device__ __forceinline__ void gqa_fp8_load_u4(
    const u8* dev, const u8* host, const u64 row_off[32], u32 vmask, u32 hmask,
    u32 tk, u32 l16, uint4 out[2]) {
    u64 c_off = u64(l16) << 4u;
    if (hmask == 0u) {
#pragma unroll
        for (u32 it = 0u; it < 2u; it++) {
            u32 rr = tk + (it << 4u);
            out[it] = (((vmask >> rr) & 1u) != 0u)
                ? __ldg(reinterpret_cast<const uint4*>(dev + row_off[rr] + c_off))
                : make_uint4(0u, 0u, 0u, 0u);
        }
    } else {
#pragma unroll
        for (u32 it = 0u; it < 2u; it++) {
            u32 rr = tk + (it << 4u);
            if (((vmask >> rr) & 1u) != 0u) {
                bool is_host = ((hmask >> rr) & 1u) != 0u;
                const u8* p = (is_host ? host : dev) + row_off[rr] + c_off;
                out[it] = is_host ? *reinterpret_cast<const uint4*>(p)
                                  : __ldg(reinterpret_cast<const uint4*>(p));
            } else {
                out[it] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
}

static __device__ __forceinline__ void gqa_fp8_store_u4(
    const uint4 raw[2], u32 tk, u32 l16, u16 kv[32][264]) {
    u32 col = l16 << 4u;
    u32 flip = (l16 & 4u) << 1u;
#pragma unroll
    for (u32 it = 0u; it < 2u; it++) {
        u32 rr = tk + (it << 4u);
        uint4 lo = gqa_fp8_unpack8(make_uint2(raw[it].x, raw[it].y));
        uint4 hi = gqa_fp8_unpack8(make_uint2(raw[it].z, raw[it].w));
        *reinterpret_cast<uint4*>(&kv[rr][col + flip]) = (flip != 0u) ? hi : lo;
        *reinterpret_cast<uint4*>(&kv[rr][col + (flip ^ 8u)]) = (flip != 0u) ? lo : hi;
    }
}

static __device__ __forceinline__ void gqa256_store_empty(
    mma::y_t* part, const float* sinks, u32 has_sinks, u32 row, u32 heads, u32 h0, u32 nh,
    u32 split, u32 splits, u32 tid) {
    attn_store_empty<256u, 260u, 256u>(
        part, sinks, has_sinks, row, heads, h0, nh, split, splits, tid);
    if (splits > 1u && has_sinks != 0u && split == 0u) {
        for (u32 q4 = tid; q4 < nh * 64u; q4 += 256u) {
            u32 lh = q4 >> 6u, d4 = (q4 & 63u) << 2u;
            u64 ob = (u64(row * heads + h0 + lh) * splits + split) * 260ull;
            mma::store_y4(part + ob + d4, make_float4(0.f, 0.f, 0.f, 0.f));
        }
    }
}

static __device__ __forceinline__ void gqa256_fp8_body(
    const mma::x_t* q, const u8* k_ptr, const u8* v_ptr, const u32* ids,
    const u32* slots, const u32* positions, const float* sinks, mma::y_t* part,
    float scale, u32 rows, u32 queries, u32 keys, u32 context, u32 heads, u32 kv_heads,
    u32 picks, u32 ragged, u32 before, u32 after, u32 splits, const u32* page_table,
    u32 page_shift, u32 has_sinks, const u8* k_host, const u8* v_host,
    gqa256_fp8_smem& sm) {
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2 = 0.6931471805599453f;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 g = lane >> 2u, t = lane & 3u, wg = warp >> 2u, wl = warp & 3u;
    u32 d_wl = wl << 6u, d_pv = warp << 5u;
    u32 gqa = heads / kv_heads, per_kv = (gqa + 15u) >> 4u, kg_groups = kv_heads * per_kv;
    u32 split = blockIdx.x, rb = blockIdx.y / kg_groups, kg = blockIdx.y % kg_groups;
    if (rb >= rows || split >= splits) return;
    u32 row = (rows - 1u) - rb;
    u32 kv_head = kg / per_kv, h_sub = (kg % per_kv) << 4u, h0 = kv_head * gqa + h_sub;
    u32 nh = (gqa - h_sub < 16u) ? (gqa - h_sub) : 16u;
    u32 slot = (ragged != 0u) ? slots[row] : (row / queries);
    u32 past = (keys > queries) ? (keys - queries) : 0u;
    u32 pos = (ragged != 0u) ? positions[row] : (past + (row % queries));
    u32 from = (pos > before) ? (pos - before) : 0u;
    u32 to = (after < keys && pos < keys - after) ? (pos + after + 1u) : keys;
    u32 per = ((((picks + 31u) >> 5u) + splits - 1u) / splits) << 5u;
    u32 p_begin = split * per, p_end = p_begin + per;
    if (p_begin > picks) p_begin = picks;
    if (p_end > picks) p_end = picks;
    if (tid < 16u) {
        float neg_inf = attn_neg_inf();
        float mi = neg_inf, li = 0.0f;
        if (tid < nh && has_sinks != 0u && split == 0u) {
            float sv = sinks[h0 + tid];
            if (sv > neg_inf || isnan(sv)) { mi = sv * LOG2E; li = 1.0f; }
        }
        sm.m[tid] = mi;
        sm.l[tid] = li;
        sm.corr[tid] = 0.0f;
    }
    gqa_fp8_resolve(
        ids, page_table, row, slot, kv_head, kv_heads, context, page_shift,
        picks, from, to, p_begin, p_end, tid, 0u, sm);
    prim::block_sync();
    u32 cur = 0u, vmask = sm.vmask[0];
    if (vmask == 0u) {
        gqa256_store_empty(part, sinks, has_sinks, row, heads, h0, nh, split, splits, tid);
        return;
    }
    u32 qr0 = g, qr1 = g + 8u;
    bool v0 = qr0 < nh, v1 = qr1 < nh;
    const mma::x_t* qp0 = v0 ? (q + u64(row * heads + h0 + qr0) * 256ull + d_wl) : nullptr;
    const mma::x_t* qp1 = v1 ? (q + u64(row * heads + h0 + qr1) * 256ull + d_wl) : nullptr;
    float sc_h = scale * LOG2E;
    u32 qf[4][4];
#pragma unroll
    for (u32 ks = 0u; ks < 4u; ks++) {
        u32 dc = (ks << 4u) + (t << 1u);
        qf[ks][0] = v0 ? attn_load_pack2<true>(qp0 + dc) : 0u;
        qf[ks][1] = v1 ? attn_load_pack2<true>(qp1 + dc) : 0u;
        qf[ks][2] = v0 ? attn_load_pack2<true>(qp0 + dc + 8u) : 0u;
        qf[ks][3] = v1 ? attn_load_pack2<true>(qp1 + dc + 8u) : 0u;
    }
    float acc[4][4];
#pragma unroll
    for (u32 nt = 0u; nt < 4u; nt++) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
    float neg_inf = attn_neg_inf();
    u32 tk = tid >> 4u, l16 = tid & 15u;
    u32 kr_sub = (wg << 4u) + ((lane >> 4u) << 3u) + (lane & 7u);
    u32 kc_sub = ((lane >> 3u) & 1u) << 3u;
    u32 vr_sub = lane & 15u, vc_sub = (lane >> 4u) << 3u;
    u32 hmask = sm.host_mask[0];
    uint4 kr[2];
    gqa_fp8_load_u4(k_ptr, k_host, sm.row_off[0], vmask, hmask, tk, l16, kr);
    gqa_fp8_store_u4(kr, tk, l16, sm.kv);
    while (vmask != 0u) {
        u32 nxt = cur ^ 1u;
        prim::block_sync();
        float s0[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
        for (u32 ks = 0u; ks < 4u; ks++) {
            u32 dc = d_wl + (ks << 4u) + kc_sub;
            u32 kb[4];
            attn_ldm_x4(kb, &sm.kv[kr_sub][dc]);
            u32 b0[2] = {kb[0], kb[1]}, b1[2] = {kb[2], kb[3]};
            attn_mma<true>(s0[0], qf[ks], b0);
            attn_mma<true>(s0[1], qf[ks], b1);
        }
#pragma unroll
        for (u32 kt = 0u; kt < 2u; kt++) {
            u32 sc = (wg << 4u) + (kt << 3u) + (t << 1u);
            *reinterpret_cast<float2*>(&sm.s[wl][qr0][sc]) = make_float2(s0[kt][0], s0[kt][1]);
            *reinterpret_cast<float2*>(&sm.s[wl][qr1][sc]) = make_float2(s0[kt][2], s0[kt][3]);
        }
        prim::block_sync();
        uint4 vr[2];
        gqa_fp8_load_u4(v_ptr, v_host, sm.row_off[cur], vmask, hmask, tk, l16, vr);
        gqa_fp8_resolve(
            ids, page_table, row, slot, kv_head, kv_heads, context, page_shift,
            picks, from, to, sm.p_next[cur], p_end, tid, nxt, sm);
        u32 k2 = l16 << 1u;
        float2 s_0 = *reinterpret_cast<const float2*>(&sm.s[0][tk][k2]);
        float2 s_1 = *reinterpret_cast<const float2*>(&sm.s[1][tk][k2]);
        float2 s_2 = *reinterpret_cast<const float2*>(&sm.s[2][tk][k2]);
        float2 s_3 = *reinterpret_cast<const float2*>(&sm.s[3][tk][k2]);
        bool ok0 = ((vmask >> k2) & 1u) != 0u;
        bool ok1 = ((vmask >> (k2 + 1u)) & 1u) != 0u;
        float x0 = ok0 ? ((s_0.x + s_1.x + s_2.x + s_3.x) * sc_h) : neg_inf;
        float x1 = ok1 ? ((s_0.y + s_1.y + s_2.y + s_3.y) * sc_h) : neg_inf;
        float tmax = gqa_fmax(x0, x1);
        tmax = gqa_fmax(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 1u));
        tmax = gqa_fmax(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 2u));
        tmax = gqa_fmax(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 4u));
        tmax = gqa_fmax(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 8u));
        float om = sm.m[tk];
        float nm = gqa_fmax(om, tmax);
        float p0 = ok0 ? gqa_exp2(x0 - nm) : 0.0f;
        float p1 = ok1 ? gqa_exp2(x1 - nm) : 0.0f;
        sm.p16[tk][l16] = attn_pack2<true>(p0, p1);
        float ps = p0 + p1;
        ps += __shfl_xor_sync(0xFFFFFFFFu, ps, 1u);
        ps += __shfl_xor_sync(0xFFFFFFFFu, ps, 2u);
        ps += __shfl_xor_sync(0xFFFFFFFFu, ps, 4u);
        ps += __shfl_xor_sync(0xFFFFFFFFu, ps, 8u);
        if (l16 == 0u) {
            float ol = sm.l[tk];
            float alpha = (ol != 0.0f) ? gqa_exp2(om - nm) : 0.0f;
            sm.m[tk] = nm;
            sm.l[tk] = ol * alpha + ps;
            sm.corr[tk] = alpha;
        }
        gqa_fp8_store_u4(vr, tk, l16, sm.kv);
        prim::block_sync();
        u32 next_vmask = sm.vmask[nxt], next_hmask = sm.host_mask[nxt];
        if (next_vmask != 0u) {
            gqa_fp8_load_u4(k_ptr, k_host, sm.row_off[nxt], next_vmask, next_hmask, tk, l16, kr);
        }
        mla_rescale<4u>(acc, sm.corr, g);
#pragma unroll
        for (u32 ks = 0u; ks < 2u; ks++) {
            u32 po = ks << 3u;
            u32 ap[4] = {
                sm.p16[g][po + t], sm.p16[g + 8u][po + t],
                sm.p16[g][po + t + 4u], sm.p16[g + 8u][po + t + 4u]
            };
            u32 vr_i = (ks << 4u) + vr_sub;
#pragma unroll
            for (u32 nt = 0u; nt < 4u; nt += 2u) {
                u32 bv[4];
                attn_ldm_x4_t(bv, &sm.kv[vr_i][d_pv + (nt << 3u) + vc_sub]);
                u32 b0[2] = {bv[0], bv[1]}, b1[2] = {bv[2], bv[3]};
                attn_mma<true>(acc[nt], ap, b0);
                attn_mma<true>(acc[nt + 1u], ap, b1);
            }
        }
        if (next_vmask != 0u) {
            prim::block_sync();
            gqa_fp8_store_u4(kr, tk, l16, sm.kv);
        }
        cur = nxt;
        vmask = next_vmask;
        hmask = next_hmask;
    }
    if (splits > 1u && tid < nh) sm.m[tid] *= LN2;
    attn_store_partials<4u, 256u, 260u>(
        part, acc, sm.m, sm.l, row, heads, h0, nh, split, splits, d_pv, g, t, tid);
}

template <u32 KV_FMT>
static __device__ __forceinline__ void gqa256_stage(
    const void* dev, const void* host, const u32* pt, u32 slot, u32 kv_head, u32 kv_heads,
    u32 j, u32 ctx, u32 sh, u32 l16, u16* dst) {
    bool is_host = false;
    u64 row_idx = (j != 0xFFFFFFFFu)
        ? (kv_row_tier(pt, slot, j, ctx, sh, is_host) * kv_heads + kv_head)
        : 0ull;
    const void* base = is_host ? host : dev;
    if constexpr (KV_FMT == 1u) {
        const u16* rp = static_cast<const u16*>(base) + row_idx * 256ull;
        if (is_host) {
#pragma unroll
            for (u32 step = 0u; step < 2u; step++) {
                u32 q8 = l16 + step * 16u;
                *reinterpret_cast<uint4*>(dst + q8 * 8u) =
                    *reinterpret_cast<const uint4*>(rp + u64(q8) * 8ull);
            }
        } else {
            u32 bytes = (j != 0xFFFFFFFFu) ? 16u : 0u;
#pragma unroll
            for (u32 step = 0u; step < 2u; step++) {
                u32 q8 = l16 + step * 16u;
                attn_cp_async16(dst + q8 * 8u, rp + u64(q8) * 8ull, bytes);
            }
        }
    } else {
        const float* rp = (j != 0xFFFFFFFFu)
            ? (static_cast<const float*>(base) + row_idx * 256ull)
            : nullptr;
        u32* d32 = reinterpret_cast<u32*>(dst);
#pragma unroll
        for (u32 step = 0u; step < 4u; step++) {
            u32 q4 = l16 + step * 16u;
            uint2 o2 = make_uint2(0u, 0u);
            if (rp != nullptr) {
                float4 r = *reinterpret_cast<const float4*>(rp + u64(q4) * 4ull);
                o2 = make_uint2(attn_pack2<true>(r.x, r.y), attn_pack2<true>(r.z, r.w));
            }
            *reinterpret_cast<uint2*>(d32 + q4 * 2u) = o2;
        }
    }
}

template <u32 KV_FMT>
static __device__ __forceinline__ void gqa256_attend_body(
    const mma::x_t* q, const void* k_ptr, const void* v_ptr, const u32* ids,
    const u32* slots, const u32* positions, const float* sinks, mma::y_t* part,
    float scale, u32 rows, u32 queries, u32 keys, u32 context, u32 heads, u32 kv_heads,
    u32 picks, u32 ragged, u32 before, u32 after, u32 splits, const u32* page_table,
    u32 page_shift, u32 has_sinks, const void* k_host, const void* v_host,
    gqa256_smem& sm) {
    constexpr bool USE_BF16 = true;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 g = lane >> 2u, t = lane & 3u, wg = warp >> 2u, wl = warp & 3u;
    u32 gqa = heads / kv_heads, per_kv = (gqa + 15u) >> 4u, kg_groups = kv_heads * per_kv;
    u32 split = blockIdx.x, rb = blockIdx.y / kg_groups, kg = blockIdx.y % kg_groups;
    if (rb >= rows || split >= splits) return;
    u32 row = (rows - 1u) - rb;
    u32 kv_head = kg / per_kv, h_sub = (kg % per_kv) << 4u, h0 = kv_head * gqa + h_sub;
    u32 nh = (gqa - h_sub < 16u) ? (gqa - h_sub) : 16u;
    u32 slot = (ragged != 0u) ? slots[row] : (row / queries);
    u32 past = (keys > queries) ? (keys - queries) : 0u;
    u32 pos = (ragged != 0u) ? positions[row] : (past + (row % queries));
    u32 from = (pos > before) ? (pos - before) : 0u;
    u32 to = (after < keys && pos < keys - after) ? (pos + after + 1u) : keys;
    if (tid < 16u) {
        if (tid < nh) attn_init_head_state(sm.m[tid], sm.l[tid], sinks, has_sinks, split, h0 + tid);
        else { sm.m[tid] = attn_neg_inf(); sm.l[tid] = 0.0f; }
        sm.corr[tid] = 0.0f;
    }
    u32 per = ((((picks + 15u) >> 4u) + splits - 1u) / splits) << 4u;
    u32 p_begin = split * per, p_end = p_begin + per;
    if (p_begin > picks) p_begin = picks;
    if (p_end > picks) p_end = picks;
    u32 p_cur = p_begin, vmask = 0u;
    while (p_cur < p_end) {
        prim::block_sync();
        if (tid < 32u) {
            bool ok = (tid < 16u) && (gqa256_pick(ids, row, picks, from, to, p_cur + tid, p_end) != 0xFFFFFFFFu);
            u32 mask = __ballot_sync(0xFFFFFFFFu, ok);
            if (tid == 0u) sm.valid_mask = mask;
        }
        prim::block_sync();
        vmask = sm.valid_mask;
        if (vmask != 0u) break;
        p_cur += 16u;
    }
    if (p_cur >= p_end) {
        gqa256_store_empty(part, sinks, has_sinks, row, heads, h0, nh, split, splits, tid);
        return;
    }
    u32 q_reg[4][4];
    const mma::x_t* q0 = (g < nh) ? (q + u64(row * heads + h0 + g) * 256ull) : nullptr;
    const mma::x_t* q8 = (g + 8u < nh) ? (q + u64(row * heads + h0 + g + 8u) * 256ull) : nullptr;
#pragma unroll
    for (u32 s = 0u; s < 4u; s++) {
        u32 k0 = (wl * 4u + s) * 16u + (t << 1u);
        q_reg[s][0] = (q0 != nullptr) ? attn_load_pack2<USE_BF16>(q0 + k0) : 0u;
        q_reg[s][1] = (q8 != nullptr) ? attn_load_pack2<USE_BF16>(q8 + k0) : 0u;
        q_reg[s][2] = (q0 != nullptr) ? attn_load_pack2<USE_BF16>(q0 + k0 + 8u) : 0u;
        q_reg[s][3] = (q8 != nullptr) ? attn_load_pack2<USE_BF16>(q8 + k0 + 8u) : 0u;
    }
    float o[4][4];
#pragma unroll
    for (u32 nt = 0u; nt < 4u; nt++) o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.0f;
    u32 tk = tid >> 4u, l16 = tid & 15u, d_base = warp << 5u;
    u32 krow = wg * 8u + (lane & 7u), kcol = ((lane >> 3u) & 1u) * 8u, cb = wg * 8u;
    u32 vrow = lane & 15u, vcol = (lane >> 4u) << 3u;
    u32 h = tid >> 4u, c = tid & 15u;
    u32 j_cur = gqa256_pick(ids, row, picks, from, to, p_cur + tk, p_end);
    if constexpr (KV_FMT == 1u) {
        gqa256_stage<1u>(k_ptr, k_host, page_table, slot, kv_head, kv_heads, j_cur, context, page_shift, l16, sm.k[tk]);
        attn_cp_commit();
    }
    while (p_cur < p_end) {
        if constexpr (KV_FMT == 1u) {
            gqa256_stage<1u>(v_ptr, v_host, page_table, slot, kv_head, kv_heads, j_cur, context, page_shift, l16, sm.v[tk]);
            attn_cp_commit();
            attn_cp_wait1();
        } else {
            gqa256_stage<KV_FMT>(k_ptr, k_host, page_table, slot, kv_head, kv_heads, j_cur, context, page_shift, l16, sm.k[tk]);
            gqa256_stage<KV_FMT>(v_ptr, v_host, page_table, slot, kv_head, kv_heads, j_cur, context, page_shift, l16, sm.v[tk]);
        }
        prim::block_sync();
        float s0[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (u32 s = 0u; s < 4u; s++) {
            u32 b0[2];
            attn_ldm_x2(b0, &sm.k[krow][(wl * 4u + s) * 16u + kcol]);
            attn_mma<USE_BF16>(s0, q_reg[s], b0);
        }
        *reinterpret_cast<float2*>(&sm.red[wl][g][cb + t * 2u]) = make_float2(s0[0], s0[1]);
        *reinterpret_cast<float2*>(&sm.red[wl][g + 8u][cb + t * 2u]) = make_float2(s0[2], s0[3]);
        prim::block_sync();
        bool ok = ((vmask >> c) & 1u) != 0u;
        float sc = ok
            ? (sm.red[0][h][c] + sm.red[1][h][c] + sm.red[2][h][c] + sm.red[3][h][c]) * scale
            : attn_neg_inf();
        float tmax = sc;
        tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 1u));
        tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 2u));
        tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 4u));
        tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 8u));
        float om = sm.m[h], ol = sm.l[h], nm = (om > tmax) ? om : tmax;
        float cv = (ol > 0.0f) ? __expf(om - nm) : 0.0f;
        float pv = ok ? __expf(sc - nm) : 0.0f;
        float pvn = __shfl_xor_sync(0xFFFFFFFFu, pv, 1u);
        if ((c & 1u) == 0u) sm.p16[h][c >> 1u] = attn_pack2<USE_BF16>(pv, pvn);
        float ps = pv;
        ps += __shfl_xor_sync(0xFFFFFFFFu, ps, 1u);
        ps += __shfl_xor_sync(0xFFFFFFFFu, ps, 2u);
        ps += __shfl_xor_sync(0xFFFFFFFFu, ps, 4u);
        ps += __shfl_xor_sync(0xFFFFFFFFu, ps, 8u);
        if (c == 0u) { sm.m[h] = nm; sm.l[h] = ol * cv + ps; sm.corr[h] = cv; }
        u32 p_next = p_cur + 16u;
        if (p_next < p_end && tid < 32u) {
            bool nok = (tid < 16u) && (gqa256_pick(ids, row, picks, from, to, p_next + tid, p_end) != 0xFFFFFFFFu);
            u32 nmask = __ballot_sync(0xFFFFFFFFu, nok);
            if (tid == 0u) sm.valid_mask = nmask;
        }
        if constexpr (KV_FMT == 1u) attn_cp_wait0();
        prim::block_sync();
        u32 next_mask = (p_next < p_end) ? sm.valid_mask : 0u;
        if (p_next < p_end && next_mask == 0u) {
            do {
                p_next += 16u;
                if (p_next >= p_end) break;
                prim::block_sync();
                if (tid < 32u) {
                    bool nok = (tid < 16u) && (gqa256_pick(ids, row, picks, from, to, p_next + tid, p_end) != 0xFFFFFFFFu);
                    u32 nmask = __ballot_sync(0xFFFFFFFFu, nok);
                    if (tid == 0u) sm.valid_mask = nmask;
                }
                prim::block_sync();
                next_mask = sm.valid_mask;
            } while (next_mask == 0u);
        }
        if (p_next < p_end) {
            j_cur = gqa256_pick(ids, row, picks, from, to, p_next + tk, p_end);
            if constexpr (KV_FMT == 1u) {
                gqa256_stage<1u>(k_ptr, k_host, page_table, slot, kv_head, kv_heads, j_cur, context, page_shift, l16, sm.k[tk]);
                attn_cp_commit();
            }
        }
        mla_rescale<4u>(o, sm.corr, g);
        u32 ap[4] = {sm.p16[g][t], sm.p16[g + 8u][t], sm.p16[g][t + 4u], sm.p16[g + 8u][t + 4u]};
#pragma unroll
        for (u32 nt = 0u; nt < 4u; nt += 2u) {
            u32 bv[4];
            attn_ldm_x4_t(bv, &sm.v[vrow][d_base + nt * 8u + vcol]);
            u32 b0[2] = {bv[0], bv[1]}, b1[2] = {bv[2], bv[3]};
            attn_mma<USE_BF16>(o[nt], ap, b0);
            attn_mma<USE_BF16>(o[nt + 1u], ap, b1);
        }
        if (p_next < p_end) prim::block_sync();
        p_cur = p_next;
        vmask = next_mask;
    }
    attn_store_partials<4u, 256u, 260u>(
        part, o, sm.m, sm.l, row, heads, h0, nh, split, splits, d_base, g, t, tid);
}

#define GQA256_DEF(NAME, T, FMT) \
    extern "C" __global__ __launch_bounds__(256, GQA256_MIN_BLOCKS) void GQA256_ATTN_NAME(NAME)( \
        const mma::x_t* q, const T* k, const T* v, const u32* ids, const u32* slots, \
        const u32* positions, const float* sinks, mma::y_t* part, float scale, u32 rows, \
        u32 queries, u32 keys, u32 context, u32 heads, u32 kv_heads, u32 picks, u32 ragged, \
        u32 before, u32 after, u32 splits, const u32* page_table, u32 page_shift, \
        u32 has_sinks, const T* k_host, const T* v_host) { \
        __shared__ gqa256_smem sm; \
        gqa256_attend_body<FMT>( \
            q, k, v, ids, slots, positions, sinks, part, scale, rows, queries, keys, context, \
            heads, kv_heads, picks, ragged, before, after, splits, page_table, page_shift, \
            has_sinks, k_host, v_host, sm); \
    }

extern "C" __global__ __launch_bounds__(256, GQA256_FP8_MIN_BLOCKS) void GQA256_ATTN_NAME(
    tessera_gqa256_attend_fp8)(
    const mma::x_t* q, const u8* k, const u8* v, const u32* ids, const u32* slots,
    const u32* positions, const float* sinks, mma::y_t* part, float scale, u32 rows,
    u32 queries, u32 keys, u32 context, u32 heads, u32 kv_heads, u32 picks, u32 ragged,
    u32 before, u32 after, u32 splits, const u32* page_table, u32 page_shift,
    u32 has_sinks, const u8* k_host, const u8* v_host) {
    __shared__ gqa256_fp8_smem sm;
    gqa256_fp8_body(
        q, k, v, ids, slots, positions, sinks, part, scale, rows, queries, keys, context,
        heads, kv_heads, picks, ragged, before, after, splits, page_table, page_shift,
        has_sinks, k_host, v_host, sm);
}
GQA256_DEF(tessera_gqa256_attend_bf16, u16, 1u)
GQA256_DEF(tessera_gqa256_attend_f32, float, 2u)

// Warp-level reduction of split-K GQA-256 partials.
extern "C" __global__ __launch_bounds__(128, GQA256_REDUCE_MIN_BLOCKS) void GQA256_RED_NAME(
    const float* part, mma::y_t* out, u32 lists, u32 splits) {
    u32 list = blockIdx.x * 4u + (threadIdx.x >> 5u), lane = threadIdx.x & 31u;
    if (list >= lists) return;
    const float* base = part + u64(list) * splits * 260ull;
    float my_m = (lane < splits) ? base[u64(lane) * 260ull + 256ull] : attn_neg_inf();
    float my_l = (lane < splits) ? base[u64(lane) * 260ull + 257ull] : 0.0f;
    float best = (my_l > 0.0f) ? my_m : attn_neg_inf();
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u)
        best = fmaxf(best, __shfl_xor_sync(0xFFFFFFFFu, best, off));
    float my_w = (lane < splits && my_l > 0.0f) ? __expf(my_m - best) : 0.0f;
    float denom = my_l * my_w;
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u)
        denom += __shfl_xor_sync(0xFFFFFFFFu, denom, off);
    float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    float4 s0 = make_float4(0.f, 0.f, 0.f, 0.f), s1 = make_float4(0.f, 0.f, 0.f, 0.f);
    u32 d0 = lane << 2u, d1 = d0 + 128u;
    for (u32 s = 0u; s < splits; s++) {
        float w = __shfl_sync(0xFFFFFFFFu, my_w, s);
        if (w > 0.0f) {
            const float* ps = base + u64(s) * 260ull;
            attn_fma4(s0, ps + d0, w);
            attn_fma4(s1, ps + d1, w);
        }
    }
    mma::y_t* dst = out + u64(list) * 256ull;
    mma::store_y4(dst + d0, make_float4(s0.x * inv, s0.y * inv, s0.z * inv, s0.w * inv));
    mma::store_y4(dst + d1, make_float4(s1.x * inv, s1.y * inv, s1.z * inv, s1.w * inv));
}

#endif
