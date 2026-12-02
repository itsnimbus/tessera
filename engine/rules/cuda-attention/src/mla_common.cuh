#if defined(TESSERA_CUDA)

using namespace tessera;

static __device__ __forceinline__ float attn_neg_inf() {
    return __int_as_float(0xff800000u);
}

static __device__ __forceinline__ void attn_fma4(float4& s, const float* p, float w) {
    float4 v = *reinterpret_cast<const float4*>(p);
    s.x = fmaf(v.x, w, s.x); s.y = fmaf(v.y, w, s.y);
    s.z = fmaf(v.z, w, s.z); s.w = fmaf(v.w, w, s.w);
}

static __device__ __forceinline__ u32 attn_e4m3_f16x2(u16 q) {
    return mma::e4m3x2_to_f16x2(q);
}

static __device__ __forceinline__ void attn_unpack_fp8(uint4 r, u32* d) {
    *reinterpret_cast<uint4*>(d) = make_uint4(
        attn_e4m3_f16x2(u16(r.x)), attn_e4m3_f16x2(u16(r.x >> 16)),
        attn_e4m3_f16x2(u16(r.y)), attn_e4m3_f16x2(u16(r.y >> 16)));
    *reinterpret_cast<uint4*>(d + 4u) = make_uint4(
        attn_e4m3_f16x2(u16(r.z)), attn_e4m3_f16x2(u16(r.z >> 16)),
        attn_e4m3_f16x2(u16(r.w)), attn_e4m3_f16x2(u16(r.w >> 16)));
}

template <bool BF16>
static __device__ __forceinline__ u32 attn_pack2(float lo, float hi) {
    if constexpr (BF16) { u32 o; asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(o) : "f"(lo), "f"(hi)); return o; }
    return mma::f32x2_to_f16x2(lo, hi);
}

static __device__ __forceinline__ float attn_f16_to_f32(u16 h) {
    float r;
    asm("{.reg .b16 t; mov.b16 t, %1; cvt.f32.f16 %0, t;}" : "=f"(r) : "h"(h));
    return r;
}

static __device__ __forceinline__ void attn_unpack_int4_word(u32 w, float sc, u32* d) {
    float x0 = float(int(w & 0xFu) - 8) * sc;
    float x1 = float(int((w >> 4u) & 0xFu) - 8) * sc;
    float x2 = float(int((w >> 8u) & 0xFu) - 8) * sc;
    float x3 = float(int((w >> 12u) & 0xFu) - 8) * sc;
    float x4 = float(int((w >> 16u) & 0xFu) - 8) * sc;
    float x5 = float(int((w >> 20u) & 0xFu) - 8) * sc;
    float x6 = float(int((w >> 24u) & 0xFu) - 8) * sc;
    float x7 = float(int((w >> 28u) & 0xFu) - 8) * sc;
    *reinterpret_cast<uint4*>(d) = make_uint4(
        attn_pack2<true>(x0, x1), attn_pack2<true>(x2, x3),
        attn_pack2<true>(x4, x5), attn_pack2<true>(x6, x7));
}
template <bool BF16>
static __device__ __forceinline__ u32 attn_load_pack2(const mma::x_t* p) {
#if defined(X_BF16)
    if constexpr (BF16) return *reinterpret_cast<const u32*>(p);
#endif
    float2 a = mma::load_x2(p);
    return attn_pack2<BF16>(a.x, a.y);
}
static __device__ __forceinline__ uint2 attn_load_pack4_bf16(const mma::x_t* p) {
#if defined(X_BF16)
    return *reinterpret_cast<const uint2*>(p);
#else
    float4 v = *reinterpret_cast<const float4*>(p);
    return make_uint2(attn_pack2<true>(v.x, v.y), attn_pack2<true>(v.z, v.w));
#endif
}

template <bool BF16>
static __device__ __forceinline__ void attn_mma(float d[4], const u32 a[4], const u32 b[2]) {
    if constexpr (BF16) {
        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
    } else { mma::mma_m16n8k16(d, a, b); }
}

template <u32 NT, u32 WIDTH, u32 STRIDE>
static __device__ __forceinline__ void attn_store_partials(
    mma::y_t* part, const float o[NT][4], const float m[16], const float l[16], u32 row,
    u32 heads, u32 h0, u32 nh, u32 split, u32 splits, u32 d_base, u32 g, u32 t, u32 tid) {
#pragma unroll
    for (u32 h = 0u; h < 2u; h++) {
        u32 gh = g + (h << 3u);
        if (gh >= nh) continue;
        float sc = (splits == 1u) ? ((l[gh] > 0.0f) ? (1.0f / l[gh]) : 0.0f) : 1.0f;
        mma::y_t* pg = part + ((splits == 1u) ? u64(row * heads + h0 + gh) * WIDTH
                                                  : (u64(row * heads + h0 + gh) * splits + split) * STRIDE);
#pragma unroll
        for (u32 nt = 0u; nt < NT; nt++)
            mma::store_y2(pg + d_base + nt * 8u + (t << 1), o[nt][h * 2u] * sc, o[nt][h * 2u + 1u] * sc);
    }
    if (splits > 1u && tid < nh) {
        u64 ob = (u64(row * heads + h0 + tid) * splits + split) * STRIDE;
        mma::store_y(part, ob + WIDTH, m[tid]);
        mma::store_y(part, ob + WIDTH + 1u, l[tid]);
    }
}

static __device__ __forceinline__ void attn_init_head_state(
    float& m, float& l, const float* sinks, u32 has_sinks, u32 split, u32 h) {
    if (has_sinks != 0u && split == 0u) {
        float sv = sinks[h];
        m = sv;
        l = (sv > attn_neg_inf()) ? 1.0f : 0.0f;
    } else {
        m = attn_neg_inf();
        l = 0.0f;
    }
}

template <u32 WIDTH, u32 STRIDE, u32 NTH>
static __device__ __forceinline__ void attn_store_empty(
    mma::y_t* part, const float* sinks, u32 has_sinks, u32 row, u32 heads, u32 h0, u32 nh,
    u32 split, u32 splits, u32 tid) {
    if (splits == 1u) {
        mma::y_t* base = part + u64(row * heads + h0) * WIDTH;
        for (u32 q = tid; q < nh * (WIDTH >> 2); q += NTH)
            mma::store_y4(base + (q << 2u), make_float4(0.f, 0.f, 0.f, 0.f));
    } else if (tid < nh) {
        u64 ob = (u64(row * heads + h0 + tid) * splits + split) * STRIDE;
        float m, l;
        attn_init_head_state(m, l, sinks, has_sinks, split, h0 + tid);
        mma::store_y(part, ob + WIDTH, m);
        mma::store_y(part, ob + WIDTH + 1u, l);
    }
}

static __device__ __forceinline__ void attn_ldm_x2(u32 d[2], const void* s) {
    u32 a = u32(__cvta_generic_to_shared(s));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(d[0]), "=r"(d[1]) : "r"(a));
}

static __device__ __forceinline__ void attn_ldm_x4(u32 d[4], const void* s) {
    u32 a = u32(__cvta_generic_to_shared(s));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a));
}

static __device__ __forceinline__ void attn_ldm_x2_t(u32 d[2], const void* s) {
    u32 a = u32(__cvta_generic_to_shared(s));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(d[0]), "=r"(d[1]) : "r"(a));
}

static __device__ __forceinline__ void attn_ldm_x4_t(u32 d[4], const void* s) {
    u32 a = u32(__cvta_generic_to_shared(s));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a));
}

static __device__ __forceinline__ void attn_cp_async16(void* dst, const void* src, u32 bytes) {
    u32 a = u32(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(a), "l"(src), "r"(bytes) : "memory");
}

static __device__ __forceinline__ void attn_cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

static __device__ __forceinline__ void attn_cp_wait1() {
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
}

static __device__ __forceinline__ void attn_cp_wait0() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

static __device__ __forceinline__ u32 mla_pick_id(
    const u32* ids, const u32* stage_ids, u32 row, u32 picks, u32 fl,
    u32 from, u32 to, u32 p, u32 p_end) {
    if (p >= p_end) return 0xFFFFFFFFu;
    if (stage_ids != nullptr) return stage_ids[u64(row) * picks + p];
    u32 c = (fl == 1u) ? ids[u64(row) * picks + p] : p;
    return (c >= from && c < to) ? c : 0xFFFFFFFFu;
}

static __device__ __forceinline__ u64 kv_row_at(const u32* pt, u32 slot, u32 pos, u32 ctx, u32 sh) {
    if (sh == 0u) return u64(slot) * ctx + pos;
    if (sh == 32u) return u64(slot) * ctx + (pos % ctx);
    return (u64(pt[u64(slot) * ctx + (pos >> sh)] & 0x3FFFFFFFu) << sh) | u64(pos & ((1u << sh) - 1u));
}

static __device__ __forceinline__ u64 kv_row_tier(
    const u32* pt, u32 slot, u32 pos, u32 ctx, u32 sh, bool& is_host) {
    if (sh == 0u || sh == 32u) {
        is_host = false;
        return kv_row_at(pt, slot, pos, ctx, sh);
    }
    u32 e = pt[u64(slot) * ctx + (pos >> sh)];
    is_host = (e >> 30) != 0u;
    return (u64(e & 0x3FFFFFFFu) << sh) | u64(pos & ((1u << sh) - 1u));
}

static __device__ __forceinline__ const u8* kv_row_ptr(
    const void* dev, const void* host, const void* stage_kv, const u32* pt, u32 slot, u32 pos,
    u32 ctx, u32 sh, u64 row_bytes, bool& is_host) {
    if (stage_kv != nullptr && (pos & 0x80000000u) != 0u) {
        is_host = false;
        return static_cast<const u8*>(stage_kv) + u64(pos & 0x7FFFFFFFu) * row_bytes;
    }
    u64 row = kv_row_tier(pt, slot, pos, ctx, sh, is_host);
    const u8* base = static_cast<const u8*>(is_host ? host : dev);
    return base + row * row_bytes;
}

struct mla_args {
    const mma::x_t* q;
    const void* kv;
    const void* kv_host;
    const u32* ids;
    const u32* slots;
    const u32* positions;
    const float* sinks;
    mma::y_t* part;
    float scale;
    u32 rows, keys, context, heads, picks, from_list, before, after, splits;
    const u32* page_table;
    u32 page_shift, has_sinks;
    const u32* stage;
    u32 stage_ids_off, stage_kv_off;
    const mma::x_t* q_rope;
    u32 q_nope_rs, q_nope_hs, q_rope_rs, q_rope_hs, q_rope_off;
};

struct mla_stage {
    const u32* ids;
    const void* kv;
};

static __device__ __forceinline__ mla_stage mla_stage_for(const mla_args& a) {
    if (a.stage_kv_off != 0u && a.kv_host != nullptr && a.page_shift > 0u && a.page_shift < 31u &&
        a.stage[0] != 0u) {
        return {a.stage + a.stage_ids_off, static_cast<const void*>(a.stage + a.stage_kv_off)};
    }
    return {nullptr, nullptr};
}

template <u32 STEP>
static __device__ __forceinline__ void mla_stage_bf16(
    const u16* kv, const u16* kv_host, const void* stage_kv, const u32* pt, u32 slot, u32 j,
    u32 ctx, u32 sh, u32 lane, u16* dst) {
    bool is_host = false;
    const u16* row_p = (j != 0xFFFFFFFFu)
        ? reinterpret_cast<const u16*>(kv_row_ptr(kv, kv_host, stage_kv, pt, slot, j, ctx, sh, 576ull * 2ull, is_host))
        : kv;
    if (is_host) {
#pragma unroll
        for (u32 q8 = lane; q8 < 72u; q8 += STEP)
            *reinterpret_cast<uint4*>(dst + q8 * 8u) = *reinterpret_cast<const uint4*>(row_p + u64(q8) * 8ull);
    } else {
        u32 bytes = (j != 0xFFFFFFFFu) ? 16u : 0u;
#pragma unroll
        for (u32 q8 = lane; q8 < 72u; q8 += STEP)
            attn_cp_async16(dst + q8 * 8u, row_p + u64(q8) * 8ull, bytes);
    }
}

struct mla_window {
    u32 row, h0, slot, from, to, p_begin, p_end;
};

template <u32 TILE_SHIFT, u32 HEAD_SHIFT, typename SM>
static __device__ __forceinline__ mla_window mla_window_for(const mla_args& a, SM& sm) {
    constexpr u32 MASK = (1u << TILE_SHIFT) - 1u;
    constexpr u32 NH = 1u << HEAD_SHIFT;
    u32 tid = threadIdx.x, split = blockIdx.x, hgroups = (a.heads + NH - 1u) >> HEAD_SHIFT;
    u32 row = a.rows - 1u - blockIdx.y / hgroups;
    u32 h0 = (blockIdx.y % hgroups) << HEAD_SHIFT, slot = a.slots[row], pos = a.positions[row];
    u32 nh = (h0 + NH <= a.heads) ? NH : (a.heads - h0);
    u32 from = (pos > a.before) ? (pos - a.before) : 0u;
    u32 to = (pos + a.after < a.keys) ? (pos + a.after + 1u) : a.keys;
    u32 start = (a.from_list == 0u) ? from : 0u;
    if (tid == 0u) {
        u32 stop = (a.from_list == 0u && to < a.picks) ? to : a.picks;
        if (a.from_list == 1u && a.picks > 0u && a.ids[u64(row) * a.picks + a.picks - 1u] >= a.keys) {
            u32 lo = 0u, hi = a.picks;
            for (u32 s = 0u; s < 16u; s++) {
                u32 mid = (lo + hi) >> 1u;
                if (mid < hi) { if (a.ids[u64(row) * a.picks + mid] < a.keys) lo = mid + 1u; else hi = mid; }
            }
            stop = lo;
        }
        sm.stop = stop;
    }
    if (tid < nh) {
        attn_init_head_state(sm.m[tid], sm.l[tid], a.sinks, a.has_sinks, split, h0 + tid);
    } else if (tid < NH) {
        sm.m[tid] = attn_neg_inf();
        sm.l[tid] = 0.0f;
    }
    prim::block_sync();
    u32 stop = sm.stop, total_p = (stop > start) ? (stop - start) : 0u;
    u32 per = ((((total_p + MASK) >> TILE_SHIFT) + a.splits - 1u) / a.splits) << TILE_SHIFT;
    u32 p_begin = start + split * per, p_end = p_begin + per;
    if (p_begin > stop) p_begin = stop;
    if (p_end > stop) p_end = stop;
    return {row, h0, slot, from, to, p_begin, p_end};
}

static __device__ __forceinline__ void mla_set_mask(
    const u32* ids, const u32* stage_ids, u32 row, u32 picks, u32 fl, u32 from, u32 to, u32 p0,
    u32 p_end, u32 tid, u32* out_mask) {
    if (tid < 32u) {
        bool ok = mla_pick_id(ids, stage_ids, row, picks, fl, from, to, p0 + tid, p_end) != 0xFFFFFFFFu;
        u32 m = __ballot_sync(0xFFFFFFFFu, ok);
        if (tid == 0u) *out_mask = m;
    }
}

template <bool USE_BF16>
static __device__ __forceinline__ void mla_load_q(
    const mla_args& a, u32 row, u32 h0, u32 wl, u32 g, u32 t, u32 q_reg[9][4]) {
    bool ok0 = h0 + g < a.heads, ok8 = h0 + g + 8u < a.heads;
    u64 n_off = u64(row) * a.q_nope_rs + u64(h0 + g) * a.q_nope_hs;
    const mma::x_t* q0 = ok0 ? (a.q + n_off) : nullptr;
    const mma::x_t* q8 = ok8 ? (a.q + n_off + u64(8u) * a.q_nope_hs) : nullptr;
    u64 r_off = u64(row) * a.q_rope_rs + u64(h0 + g) * a.q_rope_hs + a.q_rope_off;
    const mma::x_t* qr0 = ok0 ? (a.q_rope + r_off) : nullptr;
    const mma::x_t* qr8 = ok8 ? (a.q_rope + r_off + u64(8u) * a.q_rope_hs) : nullptr;
#pragma unroll
    for (u32 s = 0u; s < 9u; s++) {
        u32 step = wl * 9u + s;
        bool rope = step >= 32u;
        u32 off = rope ? ((step - 32u) * 16u + (t << 1)) : (step * 16u + (t << 1));
        const mma::x_t* p0 = ok0 ? ((rope ? qr0 : q0) + off) : nullptr;
        const mma::x_t* p8 = ok8 ? ((rope ? qr8 : q8) + off) : nullptr;
        q_reg[s][0] = ok0 ? attn_load_pack2<USE_BF16>(p0) : 0u;
        q_reg[s][1] = ok8 ? attn_load_pack2<USE_BF16>(p8) : 0u;
        q_reg[s][2] = ok0 ? attn_load_pack2<USE_BF16>(p0 + 8u) : 0u;
        q_reg[s][3] = ok8 ? attn_load_pack2<USE_BF16>(p8 + 8u) : 0u;
    }
}

template <u32 NT>
static __device__ __forceinline__ void mla_rescale(float o[NT][4], const float* corr, u32 g) {
    float c0 = corr[g], c1 = corr[g + 8u];
#pragma unroll
    for (u32 nt = 0u; nt < NT; nt++) {
        o[nt][0] *= c0; o[nt][1] *= c0; o[nt][2] *= c1; o[nt][3] *= c1;
    }
}

template <bool USE_BF16, u32 NT>
static __device__ __forceinline__ void mla_pv_half(
    const u16 (*kv)[584], const u32 (*p16)[16], u32 p_off, u32 d_base, u32 vrow, u32 vcol,
    u32 g, u32 t, float o[NT][4]) {
    u32 ap[4] = {p16[g][p_off + t], p16[g + 8u][p_off + t],
                 p16[g][p_off + t + 4u], p16[g + 8u][p_off + t + 4u]};
#pragma unroll
    for (u32 nt = 0u; nt < (NT & ~1u); nt += 2u) {
        u32 bv[4];
        attn_ldm_x4_t(bv, &kv[vrow][d_base + nt * 8u + vcol]);
        u32 b0[2] = {bv[0], bv[1]}, b1[2] = {bv[2], bv[3]};
        attn_mma<USE_BF16>(o[nt], ap, b0);
        attn_mma<USE_BF16>(o[nt + 1u], ap, b1);
    }
    if constexpr ((NT & 1u) != 0u) {
        u32 b8[2];
        attn_ldm_x2_t(b8, &kv[vrow][d_base + (NT - 1u) * 8u]);
        attn_mma<USE_BF16>(o[NT - 1u], ap, b8);
    }
}

template <u32 HEAD_SHIFT, u32 NTH, u32 OUT_W, bool USE_BF16, u32 NT, typename SM>
static __device__ __forceinline__ bool mla_attend_init(
    const mla_args& a, SM& sm, u32 h_off, u32 wl, u32 g, u32 t,
    u32 q_reg[9][4], float o[NT][4], mla_window& win) {
    constexpr u32 NH = 1u << HEAD_SHIFT;
    constexpr u32 OUT_STRIDE = OUT_W + 4u;
    u32 split = blockIdx.x, hgroups = (a.heads + NH - 1u) >> HEAD_SHIFT;
    if (blockIdx.y / hgroups >= a.rows || split >= a.splits) return false;
    win = mla_window_for<5u, HEAD_SHIFT>(a, sm);
    if (win.p_begin >= win.p_end) {
        u32 nh = (win.h0 + NH <= a.heads) ? NH : (a.heads - win.h0);
        attn_store_empty<OUT_W, OUT_STRIDE, NTH>(
            a.part, a.sinks, a.has_sinks, win.row, a.heads, win.h0, nh, split, a.splits, threadIdx.x);
        return false;
    }
    mla_load_q<USE_BF16>(a, win.row, win.h0 + h_off, wl, g, t, q_reg);
#pragma unroll
    for (u32 nt = 0u; nt < NT; nt++) o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.0f;
    return true;
}

#define MLA_EXTRA_PARAMS \
    , const mma::x_t* q_rope, u32 q_nope_rs, u32 q_nope_hs, u32 q_rope_rs, u32 q_rope_hs, \
    u32 q_rope_off

#define MLA_PACK_ARGS \
    mla_args{q, kv, kv_host, ids, slots, positions, sinks, part, scale, rows, keys, context, \
             heads, picks, from_list, before, after, splits, page_table, page_shift, has_sinks, \
             stage, stage_ids_off, stage_kv_off, q_rope, q_nope_rs, q_nope_hs, q_rope_rs, \
             q_rope_hs, q_rope_off}

#endif
