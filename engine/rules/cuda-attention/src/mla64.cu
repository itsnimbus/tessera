#include <tessera/1/core>
#include <tessera/1/mma>
#include "mla_common.cuh"

#if defined(TESSERA_CUDA)

#ifndef MLA64_MIN_BLOCKS
#define MLA64_MIN_BLOCKS 1
#endif

struct alignas(16) mla64_smem {
    u16 kv[2][16][584];
    float red[4][4][16][36];
    u32 p16[4][16][16];
    float m[64], l[64], corr[64];
    u32 stop, valid_mask, from, to;
};

static_assert(sizeof(mla64_smem) == 79120u, "mla64_smem size mismatch");

static __device__ __forceinline__ void mla64_pack_f32(float4 v, u32* dst) {
    *reinterpret_cast<uint2*>(dst) = make_uint2(
        mma::f32x2_to_f16x2(v.x, v.y), mma::f32x2_to_f16x2(v.z, v.w));
}

static __device__ __forceinline__ float4 mla64_ldg_f4(const float* p, u32 q4) {
    return (p != nullptr && q4 < 144u)
        ? __ldg(reinterpret_cast<const float4*>(p + u64(q4) * 4ull))
        : make_float4(0.f, 0.f, 0.f, 0.f);
}

static __device__ __forceinline__ void mla64_stage_f32(
    const float* kv, const float* kv_host, const void* stage_kv, const u32* pt, u32 slot, u32 j0,
    u32 j1, bool has_hi, u32 ctx, u32 sh, u32 l32, u32* d0, u32* d1) {
    bool h0 = false, h1 = false;
    const float* r0 = (j0 != 0xFFFFFFFFu)
        ? reinterpret_cast<const float*>(kv_row_ptr(kv, kv_host, stage_kv, pt, slot, j0, ctx, sh, 576ull * 4ull, h0))
        : nullptr;
    const float* r1 = (j1 != 0xFFFFFFFFu)
        ? reinterpret_cast<const float*>(kv_row_ptr(kv, kv_host, stage_kv, pt, slot, j1, ctx, sh, 576ull * 4ull, h1))
        : nullptr;
#pragma unroll
    for (u32 i = 0u; i < 4u; i += 2u) {
        u32 qa = l32 + i * 32u, qb = qa + 32u;
        float4 a0 = mla64_ldg_f4(r0, qa), b0 = mla64_ldg_f4(r1, qa);
        float4 a1 = mla64_ldg_f4(r0, qb), b1 = mla64_ldg_f4(r1, qb);
        mla64_pack_f32(a0, d0 + qa * 2u);
        mla64_pack_f32(a1, d0 + qb * 2u);
        if (has_hi) {
            mla64_pack_f32(b0, d1 + qa * 2u);
            mla64_pack_f32(b1, d1 + qb * 2u);
        }
    }
    u32 q4 = l32 + 128u;
    if (q4 < 144u) {
        float4 a4 = mla64_ldg_f4(r0, q4), b4 = mla64_ldg_f4(r1, q4);
        mla64_pack_f32(a4, d0 + q4 * 2u);
        if (has_hi) mla64_pack_f32(b4, d1 + q4 * 2u);
    }
}

static __device__ __forceinline__ void mla64_stage_fp8(
    const u8* kv, const u8* kv_host, const void* stage_kv, const u32* pt, u32 slot, u32 j0, u32 j1,
    bool has_hi, u32 ctx, u32 sh, u32 l32, u32* d0, u32* d1) {
    bool h0 = false, h1 = false;
    const u8* r0 = (j0 != 0xFFFFFFFFu)
        ? kv_row_ptr(kv, kv_host, stage_kv, pt, slot, j0, ctx, sh, 576ull, h0) : nullptr;
    const u8* r1 = (j1 != 0xFFFFFFFFu)
        ? kv_row_ptr(kv, kv_host, stage_kv, pt, slot, j1, ctx, sh, 576ull, h1) : nullptr;
    uint4 p0a = (r0 != nullptr) ? __ldg(reinterpret_cast<const uint4*>(r0 + u64(l32) * 16ull)) : make_uint4(0u, 0u, 0u, 0u);
    uint4 p1a = (r1 != nullptr) ? __ldg(reinterpret_cast<const uint4*>(r1 + u64(l32) * 16ull)) : make_uint4(0u, 0u, 0u, 0u);
    attn_unpack_fp8(p0a, d0 + l32 * 8u);
    if (has_hi) attn_unpack_fp8(p1a, d1 + l32 * 8u);
    if (l32 < 4u) {
        u64 off = u64(l32 + 32u) * 16ull;
        uint4 p0b = (r0 != nullptr) ? __ldg(reinterpret_cast<const uint4*>(r0 + off)) : make_uint4(0u, 0u, 0u, 0u);
        uint4 p1b = (r1 != nullptr) ? __ldg(reinterpret_cast<const uint4*>(r1 + off)) : make_uint4(0u, 0u, 0u, 0u);
        attn_unpack_fp8(p0b, d0 + (l32 + 32u) * 8u);
        if (has_hi) attn_unpack_fp8(p1b, d1 + (l32 + 32u) * 8u);
    }
}

static __device__ __forceinline__ void mla64_stage_int4_one(const u8* r, u32 l32, u32* d) {
    if (r != nullptr) {
        uint2 cw = __ldg(reinterpret_cast<const uint2*>(r + u64(l32) * 8ull));
        float sc = attn_f16_to_f32(__ldg(reinterpret_cast<const u16*>(r + 256ull + u64(l32 >> 1u) * 2ull)));
        attn_unpack_int4_word(cw.x, sc, d + l32 * 8u);
        attn_unpack_int4_word(cw.y, sc, d + l32 * 8u + 4u);
        if (l32 < 8u) {
            *reinterpret_cast<uint4*>(d + 256u + l32 * 4u) =
                __ldg(reinterpret_cast<const uint4*>(r + 288ull + u64(l32) * 16ull));
        }
    } else {
        *reinterpret_cast<uint4*>(d + l32 * 8u) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(d + l32 * 8u + 4u) = make_uint4(0u, 0u, 0u, 0u);
        if (l32 < 8u) *reinterpret_cast<uint4*>(d + 256u + l32 * 4u) = make_uint4(0u, 0u, 0u, 0u);
    }
}

static __device__ __forceinline__ void mla64_stage_int4(
    const u8* kv, const u8* kv_host, const void* stage_kv, const u32* pt, u32 slot, u32 j0, u32 j1,
    bool has_hi, u32 ctx, u32 sh, u32 l32, u32* d0, u32* d1) {
    bool h0 = false, h1 = false;
    const u8* r0 = (j0 != 0xFFFFFFFFu)
        ? kv_row_ptr(kv, kv_host, stage_kv, pt, slot, j0, ctx, sh, 416ull, h0) : nullptr;
    const u8* r1 = (j1 != 0xFFFFFFFFu)
        ? kv_row_ptr(kv, kv_host, stage_kv, pt, slot, j1, ctx, sh, 416ull, h1) : nullptr;
    mla64_stage_int4_one(r0, l32, d0);
    if (has_hi) mla64_stage_int4_one(r1, l32, d1);
}

template <bool USE_BF16>
static __device__ __forceinline__ void mla64_qk_half(
    const u16 (*kv)[584], const u32 q_reg[9][4], float red[16][36], u32 c_off,
    u32 wl, u32 krow, u32 kcol, u32 g, u32 t) {
    float s0[4] = {0.f, 0.f, 0.f, 0.f}, s1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (u32 s = 0u; s < 9u; s++) {
        u32 bk[4];
        attn_ldm_x4(bk, &kv[krow][(wl * 9u + s) * 16u + kcol]);
        u32 a0[2] = {bk[0], bk[2]}, a1[2] = {bk[1], bk[3]};
        attn_mma<USE_BF16>(s0, q_reg[s], a0);
        attn_mma<USE_BF16>(s1, q_reg[s], a1);
    }
    *reinterpret_cast<float2*>(&red[g][c_off + t * 2u]) = make_float2(s0[0], s0[1]);
    *reinterpret_cast<float2*>(&red[g + 8u][c_off + t * 2u]) = make_float2(s0[2], s0[3]);
    *reinterpret_cast<float2*>(&red[g][c_off + 8u + t * 2u]) = make_float2(s1[0], s1[1]);
    *reinterpret_cast<float2*>(&red[g + 8u][c_off + 8u + t * 2u]) = make_float2(s1[2], s1[3]);
}

template <bool USE_BF16>
static __device__ __forceinline__ void mla64_softmax(
    mla64_smem& sm, u32 vmask, float scale, u32 tid) {
    u32 sh = tid >> 3u, sc_pair = tid & 7u, shg = sh >> 4u, shl = sh & 15u, c0 = sc_pair << 1u;
    float2 sum0 = *reinterpret_cast<const float2*>(&sm.red[shg][0][shl][c0]);
    float2 sum1 = *reinterpret_cast<const float2*>(&sm.red[shg][0][shl][c0 + 16u]);
#pragma unroll
    for (u32 w = 1u; w < 4u; w++) {
        float2 t0 = *reinterpret_cast<const float2*>(&sm.red[shg][w][shl][c0]);
        float2 t1 = *reinterpret_cast<const float2*>(&sm.red[shg][w][shl][c0 + 16u]);
        sum0.x += t0.x; sum0.y += t0.y;
        sum1.x += t1.x; sum1.y += t1.y;
    }
    bool ok0 = ((vmask >> c0) & 1u) != 0u, ok1 = ((vmask >> (c0 + 1u)) & 1u) != 0u;
    bool ok2 = ((vmask >> (c0 + 16u)) & 1u) != 0u, ok3 = ((vmask >> (c0 + 17u)) & 1u) != 0u;
    float v0 = ok0 ? sum0.x * scale : attn_neg_inf();
    float v1 = ok1 ? sum0.y * scale : attn_neg_inf();
    float v2 = ok2 ? sum1.x * scale : attn_neg_inf();
    float v3 = ok3 ? sum1.y * scale : attn_neg_inf();
    float tmax = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
    tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 1u));
    tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 2u));
    tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 4u));
    float om = sm.m[sh], ol = sm.l[sh], nm = fmaxf(om, tmax);
    float cv = (ol > 0.0f) ? __expf(om - nm) : 0.0f;
    float pv0 = ok0 ? __expf(v0 - nm) : 0.0f, pv1 = ok1 ? __expf(v1 - nm) : 0.0f;
    float pv2 = ok2 ? __expf(v2 - nm) : 0.0f, pv3 = ok3 ? __expf(v3 - nm) : 0.0f;
    sm.p16[shg][shl][sc_pair] = attn_pack2<USE_BF16>(pv0, pv1);
    sm.p16[shg][shl][8u + sc_pair] = attn_pack2<USE_BF16>(pv2, pv3);
    float ps = (pv0 + pv1) + (pv2 + pv3);
    ps += __shfl_xor_sync(0xFFFFFFFFu, ps, 1u);
    ps += __shfl_xor_sync(0xFFFFFFFFu, ps, 2u);
    ps += __shfl_xor_sync(0xFFFFFFFFu, ps, 4u);
    if (sc_pair == 0u) { sm.m[sh] = nm; sm.l[sh] = ol * cv + ps; sm.corr[sh] = cv; }
}

template <u32 KV_FMT>
static __device__ __forceinline__ void mla64_stage_tile(
    const mla_args& a, const mla_window& win, const mla_stage& st, u32 p0, bool has_hi, u32 tk,
    u32 l32, mla64_smem& sm) {
    u32 from = sm.from, to = sm.to;
    u32 j1 = has_hi ? mla_pick_id(a.ids, st.ids, win.row, a.picks, a.from_list, from, to, p0 + 16u + tk, win.p_end) : 0xFFFFFFFFu;
    mla_set_mask(a.ids, st.ids, win.row, a.picks, a.from_list, from, to, p0, win.p_end, threadIdx.x, &sm.valid_mask);
    if constexpr (KV_FMT == 1u) {
        if (has_hi) {
            mla_stage_bf16<32u>(static_cast<const u16*>(a.kv), static_cast<const u16*>(a.kv_host),
                             st.kv, a.page_table, win.slot, j1, a.context, a.page_shift, l32, sm.kv[1][tk]);
            attn_cp_commit();
            attn_cp_wait1();
        } else {
            attn_cp_wait0();
        }
        return;
    }
    u32 j0 = mla_pick_id(a.ids, st.ids, win.row, a.picks, a.from_list, from, to, p0 + tk, win.p_end);
    u32* d0 = reinterpret_cast<u32*>(sm.kv[0][tk]);
    u32* d1 = reinterpret_cast<u32*>(sm.kv[1][tk]);
    if constexpr (KV_FMT == 2u) {
        mla64_stage_f32(static_cast<const float*>(a.kv), static_cast<const float*>(a.kv_host),
                        st.kv, a.page_table, win.slot, j0, j1, has_hi, a.context, a.page_shift, l32, d0, d1);
    } else if constexpr (KV_FMT == 3u) {
        mla64_stage_int4(static_cast<const u8*>(a.kv), static_cast<const u8*>(a.kv_host),
                         st.kv, a.page_table, win.slot, j0, j1, has_hi, a.context, a.page_shift, l32, d0, d1);
    } else {
        mla64_stage_fp8(static_cast<const u8*>(a.kv), static_cast<const u8*>(a.kv_host),
                        st.kv, a.page_table, win.slot, j0, j1, has_hi, a.context, a.page_shift, l32, d0, d1);
    }
}

template <u32 KV_FMT, u32 OUT_W>
static __device__ __forceinline__ void mla64_attend_body(const mla_args& a, mla64_smem& sm) {
    constexpr u32 NT = OUT_W >> 5u;
    constexpr u32 OUT_STRIDE = OUT_W + 4u;
    constexpr bool USE_BF16 = (KV_FMT == 1u || KV_FMT == 3u);
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 hg = warp >> 2u, wl = warp & 3u;
    u32 q_reg[9][4];
    float o[NT][4];
    mla_window win;
    if (!mla_attend_init<6u, 512u, OUT_W, USE_BF16, NT>(a, sm, hg << 4u, wl, g, t, q_reg, o, win))
        return;
    if (tid == 0u) { sm.from = win.from; sm.to = win.to; }
    prim::block_sync();
    mla_stage st = mla_stage_for(a);
    u32 tk = tid >> 5u, l32 = tid & 31u, d_base = wl * (NT * 8u);
    u32 krow = lane & 15u, kcol = (lane >> 4u) << 3u;
    if constexpr (KV_FMT == 1u) {
        u32 j0 = mla_pick_id(a.ids, st.ids, win.row, a.picks, a.from_list, sm.from, sm.to, win.p_begin + tk, win.p_end);
        mla_stage_bf16<32u>(static_cast<const u16*>(a.kv), static_cast<const u16*>(a.kv_host),
                         st.kv, a.page_table, win.slot, j0, a.context, a.page_shift, l32, sm.kv[0][tk]);
        attn_cp_commit();
    }
    for (u32 p0 = win.p_begin; p0 < win.p_end; p0 += 32u) {
        bool has_hi = (p0 + 16u < win.p_end), has_next = (p0 + 32u < win.p_end);
        mla64_stage_tile<KV_FMT>(a, win, st, p0, has_hi, tk, l32, sm);
        prim::block_sync();
        u32 vmask = sm.valid_mask;
        if (vmask == 0u) {
            if constexpr (KV_FMT == 1u) { if (has_hi) attn_cp_wait0(); }
            if (has_next) {
                prim::block_sync();
                if constexpr (KV_FMT == 1u) {
                    u32 nj0 = mla_pick_id(a.ids, st.ids, win.row, a.picks, a.from_list, sm.from, sm.to, p0 + 32u + tk, win.p_end);
                    mla_stage_bf16<32u>(static_cast<const u16*>(a.kv), static_cast<const u16*>(a.kv_host),
                                     st.kv, a.page_table, win.slot, nj0, a.context, a.page_shift, l32, sm.kv[0][tk]);
                    attn_cp_commit();
                }
            }
            continue;
        }
        if ((vmask & 0xFFFFu) != 0u)
            mla64_qk_half<USE_BF16>(sm.kv[0], q_reg, sm.red[hg][wl], 0u, wl, krow, kcol, g, t);
        if (has_hi) {
            if constexpr (KV_FMT == 1u) { attn_cp_wait0(); prim::block_sync(); }
            if ((vmask >> 16u) != 0u)
                mla64_qk_half<USE_BF16>(sm.kv[1], q_reg, sm.red[hg][wl], 16u, wl, krow, kcol, g, t);
        }
        prim::block_sync();
        mla64_softmax<USE_BF16>(sm, vmask, a.scale, tid);
        prim::block_sync();
        mla_rescale<NT>(o, sm.corr + (hg << 4u), g);
        if ((vmask & 0xFFFFu) != 0u)
            mla_pv_half<USE_BF16, NT>(sm.kv[0], sm.p16[hg], 0u, d_base, krow, kcol, g, t, o);
        if constexpr (KV_FMT == 1u) {
            if (has_next) {
                prim::block_sync();
                u32 nj0 = mla_pick_id(a.ids, st.ids, win.row, a.picks, a.from_list, sm.from, sm.to, p0 + 32u + tk, win.p_end);
                mla_stage_bf16<32u>(static_cast<const u16*>(a.kv), static_cast<const u16*>(a.kv_host),
                                 st.kv, a.page_table, win.slot, nj0, a.context, a.page_shift, l32, sm.kv[0][tk]);
                attn_cp_commit();
            }
        }
        if ((vmask >> 16u) != 0u)
            mla_pv_half<USE_BF16, NT>(sm.kv[1], sm.p16[hg], 8u, d_base, krow, kcol, g, t, o);
        if (has_next) prim::block_sync();
    }
    u32 h0 = (blockIdx.y % (a.heads >> 6u)) << 6u;
    attn_store_partials<NT, OUT_W, OUT_STRIDE>(
        a.part, o, sm.m + (hg << 4u), sm.l + (hg << 4u), win.row, a.heads, h0 + (hg << 4u),
        16u, blockIdx.x, a.splits, d_base, g, t, tid & 127u);
}

#define MLA64_DEF(NAME, NAME512, T, FMT) \
    extern "C" __global__ __launch_bounds__(512, MLA64_MIN_BLOCKS) void NAME(const mma::x_t* q, const T* kv, const u32* ids, const u32* slots, const u32* positions, const float* sinks, mma::y_t* part, float scale, u32 rows, u32 keys, u32 context, u32 heads, u32 picks, u32 from_list, u32 before, u32 after, u32 splits, const u32* page_table, u32 page_shift, u32 has_sinks, const T* kv_host, const u32* stage, u32 stage_ids_off, u32 stage_kv_off MLA_EXTRA_PARAMS) { \
        extern __shared__ u8 raw_smem[]; \
        mla64_attend_body<FMT, 576u>(MLA_PACK_ARGS, *reinterpret_cast<mla64_smem*>(raw_smem)); \
    } \
    extern "C" __global__ __launch_bounds__(512, MLA64_MIN_BLOCKS) void NAME512(const mma::x_t* q, const T* kv, const u32* ids, const u32* slots, const u32* positions, const float* sinks, mma::y_t* part, float scale, u32 rows, u32 keys, u32 context, u32 heads, u32 picks, u32 from_list, u32 before, u32 after, u32 splits, const u32* page_table, u32 page_shift, u32 has_sinks, const T* kv_host, const u32* stage, u32 stage_ids_off, u32 stage_kv_off MLA_EXTRA_PARAMS) { \
        extern __shared__ u8 raw_smem[]; \
        mla64_attend_body<FMT, 512u>(MLA_PACK_ARGS, *reinterpret_cast<mla64_smem*>(raw_smem)); \
    }

MLA64_DEF(tessera_mla_attend_64_fp8, tessera_mla_attend_64_512_fp8, u8, 0u)
MLA64_DEF(tessera_mla_attend_64_bf16, tessera_mla_attend_64_512_bf16, u16, 1u)
MLA64_DEF(tessera_mla_attend_64_f32, tessera_mla_attend_64_512_f32, float, 2u)
MLA64_DEF(tessera_mla_attend_64_int4, tessera_mla_attend_64_512_int4, u8, 3u)

#endif
