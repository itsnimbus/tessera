#include <tessera/1/core>
#include <tessera/1/mma>
#include "mla_common.cuh"

#if defined(TESSERA_CUDA)

// Per-CTA geometry for exact-FP32 GQA-256 attention.
struct gqa_f32_ctx {
    u32 row, kv_head, h0, nh, slot, from, to;
};

static __device__ __forceinline__ bool gqa_f32_setup(
    const u32* slots, const u32* positions, u32 rows, u32 queries, u32 keys,
    u32 heads, u32 kv_heads, u32 ragged, u32 before, u32 after, gqa_f32_ctx& c) {
    u32 gqa = heads / kv_heads;
    u32 per_kv = (gqa + 15u) >> 4u;
    u32 kg_groups = kv_heads * per_kv;
    u32 rb = blockIdx.y / kg_groups, kg = blockIdx.y % kg_groups;
    if (rb >= rows || blockIdx.x != 0u) return false;
    c.row = (rows - 1u) - rb;
    c.kv_head = kg / per_kv;
    u32 h_sub = (kg % per_kv) << 4u;
    c.h0 = c.kv_head * gqa + h_sub;
    c.nh = (gqa - h_sub < 16u) ? (gqa - h_sub) : 16u;
    c.slot = (ragged != 0u) ? slots[c.row] : (c.row / queries);
    u32 past = (keys > queries) ? (keys - queries) : 0u;
    u32 pos = (ragged != 0u) ? positions[c.row] : (past + (c.row % queries));
    c.from = (pos > before) ? (pos - before) : 0u;
    c.to = (after < keys && pos < keys - after) ? (pos + after + 1u) : keys;
    return true;
}

#ifndef GQA256_F32_MIN_BLOCKS
#define GQA256_F32_MIN_BLOCKS 3
#endif

#if defined(X_BF16) && defined(Y_BF16)
#define F32_ENTRY(FMT) bf16xy_tessera_gqa256_f32_##FMT
#elif defined(X_BF16)
#define F32_ENTRY(FMT) bf16x_tessera_gqa256_f32_##FMT
#elif defined(Y_BF16)
#define F32_ENTRY(FMT) bf16y_tessera_gqa256_f32_##FMT
#else
#define F32_ENTRY(FMT) tessera_gqa256_f32_##FMT
#endif

template <u32 KV_FMT>
struct alignas(16) gqa256_f32_smem;

template <>
struct alignas(16) gqa256_f32_smem<0u> {
    u8 k[16][256];
    u8 v[16][256];
    u32 valid_mask;
};

template <>
struct alignas(16) gqa256_f32_smem<1u> {
    u16 k[16][256];
    u16 v[16][256];
    u32 valid_mask;
};

template <>
struct alignas(16) gqa256_f32_smem<2u> {
    float k[8][256];
    float v[8][256];
    u32 valid_mask;
};

static __device__ __forceinline__ u32 gqa_f32_pick(
    const u32* ids, u32 row, u32 picks, u32 from, u32 to, u32 p, u32 p_end) {
    if (p >= p_end) return 0xFFFFFFFFu;
    u32 c = ids[u64(row) * picks + p];
    return (c >= from && c < to) ? c : 0xFFFFFFFFu;
}

static __device__ __forceinline__ void gqa_f32_cp16(void* dst, const void* src, u32 bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    attn_cp_async16(dst, src, bytes);
#else
    *reinterpret_cast<uint4*>(dst) =
        (bytes != 0u) ? *reinterpret_cast<const uint4*>(src) : make_uint4(0u, 0u, 0u, 0u);
#endif
}

static __device__ __forceinline__ void gqa_f32_cp_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    attn_cp_commit();
#endif
}

static __device__ __forceinline__ void gqa_f32_cp_wait1() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    attn_cp_wait1();
#endif
}

static __device__ __forceinline__ void gqa_f32_cp_wait0() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    attn_cp_wait0();
#endif
}

template <u32 KV_FMT, typename T>
static __device__ __forceinline__ void gqa_f32_stage(
    const void* dev, const void* host, const u32* pt, u32 slot, u32 kv_head, u32 kv_heads,
    u32 j, u32 ctx, u32 sh, u32 chunk, T* dst) {
    bool is_host = false;
    u64 row_idx = (j != 0xFFFFFFFFu)
        ? (kv_row_tier(pt, slot, j, ctx, sh, is_host) * kv_heads + kv_head)
        : 0ull;
    const u8* rp = static_cast<const u8*>(is_host ? host : dev)
        + row_idx * (256ull * sizeof(T));
    u8* dp = reinterpret_cast<u8*>(dst);
    constexpr u32 STEPS = (KV_FMT == 0u) ? 1u : 2u;
    constexpr u32 STRIDE = (KV_FMT == 2u) ? 32u : 16u;
    if (is_host) {
#pragma unroll
        for (u32 step = 0u; step < STEPS; step++) {
            u32 off = (chunk + step * STRIDE) * 16u;
            *reinterpret_cast<uint4*>(dp + off) = *reinterpret_cast<const uint4*>(rp + off);
        }
    } else {
        u32 bytes = (j != 0xFFFFFFFFu) ? 16u : 0u;
#pragma unroll
        for (u32 step = 0u; step < STEPS; step++) {
            u32 off = (chunk + step * STRIDE) * 16u;
            gqa_f32_cp16(dp + off, rp + off, bytes);
        }
    }
}

template <u32 KV_FMT, typename T>
static __device__ __forceinline__ void gqa_f32_load_vec(
    const T* row, u32 d0, u32 d1, float4& v0, float4& v1) {
    if constexpr (KV_FMT == 0u) {
        u32 p0 = *reinterpret_cast<const u32*>(row + d0);
        u32 p1 = *reinterpret_cast<const u32*>(row + d1);
        float2 a0 = mma::e4m3x2_to_f32x2(p0 & 0xFFFFu);
        float2 a1 = mma::e4m3x2_to_f32x2(p0 >> 16u);
        float2 b0 = mma::e4m3x2_to_f32x2(p1 & 0xFFFFu);
        float2 b1 = mma::e4m3x2_to_f32x2(p1 >> 16u);
        v0 = make_float4(a0.x, a0.y, a1.x, a1.y);
        v1 = make_float4(b0.x, b0.y, b1.x, b1.y);
    } else if constexpr (KV_FMT == 1u) {
        v0 = mma::load_e4(row + d0);
        v1 = mma::load_e4(row + d1);
    } else {
        v0 = *reinterpret_cast<const float4*>(row + d0);
        v1 = *reinterpret_cast<const float4*>(row + d1);
    }
}

static __device__ __forceinline__ bool gqa_f32_is_huge(float v) {
    u32 mag = __float_as_uint(v) & 0x7fffffffu;
    return (mag >= 0x6d800000u) && (mag < 0x7f800000u);
}

static __device__ __forceinline__ bool gqa_f32_any_huge(float4 v0, float4 v1) {
    return gqa_f32_is_huge(v0.x) || gqa_f32_is_huge(v0.y)
        || gqa_f32_is_huge(v0.z) || gqa_f32_is_huge(v0.w)
        || gqa_f32_is_huge(v1.x) || gqa_f32_is_huge(v1.y)
        || gqa_f32_is_huge(v1.z) || gqa_f32_is_huge(v1.w);
}

static __device__ __forceinline__ void gqa_f32_muladd8(
    float o[8], float w, float4 v0, float4 v1) {
    o[0] = __fadd_rn(o[0], __fmul_rn(w, v0.x));
    o[1] = __fadd_rn(o[1], __fmul_rn(w, v0.y));
    o[2] = __fadd_rn(o[2], __fmul_rn(w, v0.z));
    o[3] = __fadd_rn(o[3], __fmul_rn(w, v0.w));
    o[4] = __fadd_rn(o[4], __fmul_rn(w, v1.x));
    o[5] = __fadd_rn(o[5], __fmul_rn(w, v1.y));
    o[6] = __fadd_rn(o[6], __fmul_rn(w, v1.z));
    o[7] = __fadd_rn(o[7], __fmul_rn(w, v1.w));
}

static __device__ __forceinline__ void gqa_f32_acc1(
    float& o, u32& scaled, u32 bit, float w, float v) {
    float s_dn = __uint_as_float(0x2e800000u);
    float s_up = __uint_as_float(0x50800000u);
    if ((scaled & bit) == 0u) {
        if (w != 0.0f && gqa_f32_is_huge(v)) {
            scaled |= bit;
            o = __fadd_rn(__fmul_rn(o, s_dn), __fmul_rn(w, __fmul_rn(v, s_dn)));
        } else {
            o = __fadd_rn(o, __fmul_rn(w, v));
            return;
        }
    } else {
        o = __fadd_rn(o, __fmul_rn(w, __fmul_rn(v, s_dn)));
    }
    if ((__float_as_uint(o) & 0x7fffffffu) < 0x6b800000u) {
        o = __fmul_rn(o, s_up);
        scaled &= ~bit;
    }
}

template <u32 KV_FMT>
static __device__ __forceinline__ void gqa_f32_rescale8(
    float o[8], u32& scaled, float old_s) {
    if constexpr (KV_FMT != 0u) {
        if (old_s == 0.0f) scaled = 0u;
    }
#pragma unroll
    for (u32 i = 0u; i < 8u; i++) o[i] = __fmul_rn(o[i], old_s);
    if constexpr (KV_FMT != 0u) {
        if (scaled != 0u) {
            float s_up = __uint_as_float(0x50800000u);
#pragma unroll
            for (u32 i = 0u; i < 8u; i++) {
                u32 bit = 1u << i;
                if ((scaled & bit) != 0u && (__float_as_uint(o[i]) & 0x7fffffffu) < 0x6b800000u) {
                    o[i] = __fmul_rn(o[i], s_up);
                    scaled &= ~bit;
                }
            }
        }
    }
}

static __device__ __forceinline__ void gqa_f32_acc8(
    float o[8], u32& scaled, float w, float4 v0, float4 v1) {
    gqa_f32_acc1(o[0], scaled, 1u, w, v0.x);
    gqa_f32_acc1(o[1], scaled, 2u, w, v0.y);
    gqa_f32_acc1(o[2], scaled, 4u, w, v0.z);
    gqa_f32_acc1(o[3], scaled, 8u, w, v0.w);
    gqa_f32_acc1(o[4], scaled, 16u, w, v1.x);
    gqa_f32_acc1(o[5], scaled, 32u, w, v1.y);
    gqa_f32_acc1(o[6], scaled, 64u, w, v1.z);
    gqa_f32_acc1(o[7], scaled, 128u, w, v1.w);
}

static __device__ __forceinline__ float gqa_f32_fin(float o, u32 scaled, u32 bit, float l) {
    float q = __fdiv_rn(o, l);
    if ((scaled & bit) == 0u) return q;
    float r = __fmul_rn(q, __uint_as_float(0x50800000u));
    bool fin = (__float_as_uint(q) & 0x7f800000u) != 0x7f800000u;
    if (!fin) return r;
    float hi = __uint_as_float(0x7f7fffffu);
    return fminf(fmaxf(r, -hi), hi);
}

static __device__ __forceinline__ float gqa_f32_warp_sum(float v) {
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u)
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

static __device__ __forceinline__ float gqa_f32_tile_softmax(
    float my_sc, bool valid, float& m, float& l, bool& any_hit, float& old_s) {
    float sc = valid ? my_sc : attn_neg_inf();
    bool has_nan = __ballot_sync(0xFFFFFFFFu, valid && isnan(sc)) != 0u;
    float tmax = sc;
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u)
        tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, off));
    if (has_nan) tmax = __int_as_float(0x7fc00000u);
    bool seen = (__float_as_uint(l) & 0x7fffffffu) != 0u;
    float nm = seen
        ? ((isnan(m) || isnan(tmax)) ? __int_as_float(0x7fc00000u) : fmaxf(m, tmax))
        : tmax;
    float corr = seen ? expf(m - nm) : 0.0f;
    float prev = seen ? (l * corr) : 0.0f;
    bool dropped = (__float_as_uint(sc) == 0xff800000u);
    float pv = valid ? expf(sc - (dropped ? 0.0f : nm)) : 0.0f;
    float tsum = gqa_f32_warp_sum(pv);
    old_s = corr;
    m = nm;
    l = prev + tsum;
    any_hit = true;
    return pv;
}

static __device__ __forceinline__ void gqa_f32_init_head(
    float& m, float& l, bool& hit, const float* sinks, u32 has_sinks, u32 h) {
    m = attn_neg_inf();
    l = 0.0f;
    hit = false;
    if (has_sinks != 0u) {
        float sv = sinks[h];
        if (__float_as_uint(sv) != 0xff800000u) {
            m = sv;
            l = 1.0f;
        }
    }
}

static __device__ __forceinline__ void gqa_f32_store_head(
    mma::y_t* out, const float o[8], u32 scaled, float m, float l, bool any_hit,
    u32 row, u32 heads, u32 h, u32 d0, u32 d1) {
    bool live = (__float_as_uint(l) & 0x7fffffffu) != 0u;
    mma::y_t* dst = out + u64(row * heads + h) * 256ull;
    if (!any_hit) {
        mma::store_y4(dst + d0, make_float4(0.f, 0.f, 0.f, 0.f));
        mma::store_y4(dst + d1, make_float4(0.f, 0.f, 0.f, 0.f));
    } else if (!live) {
        float nan = m * l;
        mma::store_y4(dst + d0, make_float4(nan, nan, nan, nan));
        mma::store_y4(dst + d1, make_float4(nan, nan, nan, nan));
    } else {
        float4 o0 = make_float4(
            gqa_f32_fin(o[0], scaled, 1u, l), gqa_f32_fin(o[1], scaled, 2u, l),
            gqa_f32_fin(o[2], scaled, 4u, l), gqa_f32_fin(o[3], scaled, 8u, l));
        float4 o1 = make_float4(
            gqa_f32_fin(o[4], scaled, 16u, l), gqa_f32_fin(o[5], scaled, 32u, l),
            gqa_f32_fin(o[6], scaled, 64u, l), gqa_f32_fin(o[7], scaled, 128u, l));
        mma::store_y4(dst + d0, o0);
        mma::store_y4(dst + d1, o1);
    }
}

template <u32 TK>
static __device__ __forceinline__ u32 gqa_f32_probe_mask(
    const u32* ids, u32 row, u32 picks, u32 from, u32 to, u32 p0, u32 p_end,
    u32 tid, u32& valid_mask) {
    prim::block_sync();
    if (tid < 32u) {
        bool ok = (tid < TK) && (gqa_f32_pick(ids, row, picks, from, to, p0 + tid, p_end) != 0xFFFFFFFFu);
        u32 mask = __ballot_sync(0xFFFFFFFFu, ok);
        if (tid == 0u) valid_mask = mask;
    }
    prim::block_sync();
    return valid_mask;
}

template <u32 KV_FMT>
static __device__ __forceinline__ void gqa256_f32_body(
    const mma::x_t* q, const void* k_ptr, const void* v_ptr, const u32* ids,
    const u32* slots, const u32* positions, const float* sinks, mma::y_t* out,
    float scale, u32 rows, u32 queries, u32 keys, u32 context, u32 heads, u32 kv_heads,
    u32 picks, u32 ragged, u32 before, u32 after, const u32* page_table,
    u32 page_shift, u32 has_sinks, const void* k_host, const void* v_host,
    gqa256_f32_smem<KV_FMT>& sm) {
    constexpr u32 TK = (KV_FMT == 2u) ? 8u : 16u;
    gqa_f32_ctx c;
    if (!gqa_f32_setup(slots, positions, rows, queries, keys, heads, kv_heads, ragged, before, after, c)) {
        return;
    }
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 row = c.row, kv_head = c.kv_head, h0 = c.h0, nh = c.nh;
    u32 slot = c.slot, from = c.from, to = c.to, p_cur = 0u, p_end = picks;
    u32 vmask = 0u;
    while (p_cur < p_end) {
        vmask = gqa_f32_probe_mask<TK>(ids, row, picks, from, to, p_cur, p_end, tid, sm.valid_mask);
        if (vmask != 0u) break;
        p_cur += TK;
    }
    if (p_cur >= p_end) {
        mma::y_t* base = out + u64(row * heads + h0) * 256ull;
        for (u32 q4 = tid; q4 < nh * 64u; q4 += 256u)
            mma::store_y4(base + (q4 << 2u), make_float4(0.f, 0.f, 0.f, 0.f));
        return;
    }
    bool has_a = warp < nh;
    bool has_b = (warp + 8u) < nh;
    u32 d0 = lane << 2u, d1 = d0 + 128u;
    float qa[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float qb[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (has_a) {
        const mma::x_t* qp = q + u64(row * heads + h0 + warp) * 256ull;
        mma::load_x4(qp + d0, qa);
        mma::load_x4(qp + d1, qa + 4);
    }
    if (has_b) {
        const mma::x_t* qp = q + u64(row * heads + h0 + warp + 8u) * 256ull;
        mma::load_x4(qp + d0, qb);
        mma::load_x4(qp + d1, qb + 4);
    }
    float oa[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float ob[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    u32 scaled_a = 0u, scaled_b = 0u;
    float ma = attn_neg_inf(), la = 0.0f, mb = attn_neg_inf(), lb = 0.0f;
    bool hit_a = false, hit_b = false;
    if (has_a) gqa_f32_init_head(ma, la, hit_a, sinks, has_sinks, h0 + warp);
    if (has_b) gqa_f32_init_head(mb, lb, hit_b, sinks, has_sinks, h0 + warp + 8u);
    u32 tk = (KV_FMT == 2u) ? (tid >> 5u) : (tid >> 4u);
    u32 chunk = (KV_FMT == 2u) ? (tid & 31u) : (tid & 15u);
    u32 j_cur = gqa_f32_pick(ids, row, picks, from, to, p_cur + tk, p_end);
    gqa_f32_stage<KV_FMT>(k_ptr, k_host, page_table, slot, kv_head, kv_heads, j_cur, context, page_shift, chunk, sm.k[tk]);
    gqa_f32_cp_commit();
    while (p_cur < p_end) {
        gqa_f32_stage<KV_FMT>(v_ptr, v_host, page_table, slot, kv_head, kv_heads, j_cur, context, page_shift, chunk, sm.v[tk]);
        gqa_f32_cp_commit();
        gqa_f32_cp_wait1();
        prim::block_sync();
        float my_sc_a = attn_neg_inf(), my_sc_b = attn_neg_inf();
        if (has_a) {
#pragma unroll 1
            for (u32 t = 0u; t < TK; t++) {
                if (((vmask >> t) & 1u) == 0u) continue;
                float4 k0, k1;
                gqa_f32_load_vec<KV_FMT>(sm.k[t], d0, d1, k0, k1);
                float da = qa[0] * k0.x + qa[1] * k0.y + qa[2] * k0.z + qa[3] * k0.w
                         + qa[4] * k1.x + qa[5] * k1.y + qa[6] * k1.z + qa[7] * k1.w;
                da = gqa_f32_warp_sum(da);
                if (lane == t) my_sc_a = da * scale;
                if (has_b) {
                    float db = qb[0] * k0.x + qb[1] * k0.y + qb[2] * k0.z + qb[3] * k0.w
                             + qb[4] * k1.x + qb[5] * k1.y + qb[6] * k1.z + qb[7] * k1.w;
                    db = gqa_f32_warp_sum(db);
                    if (lane == t) my_sc_b = db * scale;
                }
            }
        }
        bool valid_lane = (lane < TK) && (((vmask >> lane) & 1u) != 0u);
        float old_sa = 1.0f, old_sb = 1.0f, my_wa = 0.0f, my_wb = 0.0f;
        if (has_a) my_wa = gqa_f32_tile_softmax(my_sc_a, valid_lane, ma, la, hit_a, old_sa);
        if (has_b) my_wb = gqa_f32_tile_softmax(my_sc_b, valid_lane, mb, lb, hit_b, old_sb);
        u32 p_next = p_cur + TK;
        if (p_next < p_end && tid < 32u) {
            bool nok = (tid < TK) && (gqa_f32_pick(ids, row, picks, from, to, p_next + tid, p_end) != 0xFFFFFFFFu);
            u32 nmask = __ballot_sync(0xFFFFFFFFu, nok);
            if (tid == 0u) sm.valid_mask = nmask;
        }
        gqa_f32_cp_wait0();
        prim::block_sync();
        u32 next_mask = (p_next < p_end) ? sm.valid_mask : 0u;
        while (p_next < p_end && next_mask == 0u) {
            p_next += TK;
            if (p_next >= p_end) break;
            next_mask = gqa_f32_probe_mask<TK>(ids, row, picks, from, to, p_next, p_end, tid, sm.valid_mask);
        }
        if (p_next < p_end) {
            j_cur = gqa_f32_pick(ids, row, picks, from, to, p_next + tk, p_end);
            gqa_f32_stage<KV_FMT>(k_ptr, k_host, page_table, slot, kv_head, kv_heads, j_cur, context, page_shift, chunk, sm.k[tk]);
            gqa_f32_cp_commit();
        }
        if (has_a) {
            gqa_f32_rescale8<KV_FMT>(oa, scaled_a, old_sa);
            if (has_b) gqa_f32_rescale8<KV_FMT>(ob, scaled_b, old_sb);
#pragma unroll 1
            for (u32 t = 0u; t < TK; t++) {
                if (((vmask >> t) & 1u) == 0u) continue;
                float wa = __shfl_sync(0xFFFFFFFFu, my_wa, t);
                float4 v0, v1;
                gqa_f32_load_vec<KV_FMT>(sm.v[t], d0, d1, v0, v1);
                if constexpr (KV_FMT != 0u) {
                    bool huge = gqa_f32_any_huge(v0, v1);
                    if (huge || scaled_a != 0u) {
                        gqa_f32_acc8(oa, scaled_a, wa, v0, v1);
                    } else {
                        gqa_f32_muladd8(oa, wa, v0, v1);
                    }
                    if (has_b) {
                        float wb = __shfl_sync(0xFFFFFFFFu, my_wb, t);
                        if (huge || scaled_b != 0u) {
                            gqa_f32_acc8(ob, scaled_b, wb, v0, v1);
                        } else {
                            gqa_f32_muladd8(ob, wb, v0, v1);
                        }
                    }
                } else {
                    gqa_f32_muladd8(oa, wa, v0, v1);
                    if (has_b) {
                        float wb = __shfl_sync(0xFFFFFFFFu, my_wb, t);
                        gqa_f32_muladd8(ob, wb, v0, v1);
                    }
                }
            }
        }
        if (p_next < p_end) prim::block_sync();
        p_cur = p_next;
        vmask = next_mask;
    }
    if (has_a) gqa_f32_store_head(out, oa, scaled_a, ma, la, hit_a, row, heads, h0 + warp, d0, d1);
    if (has_b) gqa_f32_store_head(out, ob, scaled_b, mb, lb, hit_b, row, heads, h0 + warp + 8u, d0, d1);
}

#define GQA_F32_KERNEL(TAG, ELEM, FMT) \
    extern "C" __global__ __launch_bounds__(256, GQA256_F32_MIN_BLOCKS) void F32_ENTRY(TAG)( \
        const mma::x_t* q_in, const ELEM* k_in, const ELEM* v_in, const u32* pick_ids, \
        const u32* row_slots, const u32* row_pos, const float* sink_buf, mma::y_t* out_buf, \
        float inv_sqrt_d, u32 n_rows, u32 n_queries, u32 n_keys, u32 ctx_stride, u32 n_heads, \
        u32 n_kv, u32 n_picks, u32 is_ragged, u32 win_back, u32 win_fwd, u32 n_splits, \
        const u32* pages, u32 pshift, u32 use_sinks, const ELEM* k_tier, const ELEM* v_tier) { \
        (void)n_splits; \
        __shared__ gqa256_f32_smem<FMT> buf; \
        gqa256_f32_body<FMT>( \
            q_in, k_in, v_in, pick_ids, row_slots, row_pos, sink_buf, out_buf, inv_sqrt_d, \
            n_rows, n_queries, n_keys, ctx_stride, n_heads, n_kv, n_picks, is_ragged, win_back, \
            win_fwd, pages, pshift, use_sinks, k_tier, v_tier, buf); \
    }

GQA_F32_KERNEL(fp8, u8, 0u)
GQA_F32_KERNEL(bf16, u16, 1u)
GQA_F32_KERNEL(f32, float, 2u)

#endif
