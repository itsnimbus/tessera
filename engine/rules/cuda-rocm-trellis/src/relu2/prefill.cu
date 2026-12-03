#include <tessera/1/core>
#include <tessera/1/matmul>
#include <tessera/1/trellis>

#if defined(TESSERA_CUDA)

using namespace tessera;

#ifndef R2_THREADS
#define R2_THREADS 256
#endif
#ifndef R2_PF_UP8_K2_BLK
#ifdef R2_PF_UP_BLK
#define R2_PF_UP8_K2_BLK R2_PF_UP_BLK
#else
#define R2_PF_UP8_K2_BLK (R2_PF_MX8 ? 3 : 2)
#endif
#endif
#ifndef R2_PF_UP_BLK
#define R2_PF_UP_BLK 2
#endif
#ifndef R2_PF_DN_BLK
#define R2_PF_DN_BLK 2
#endif
#ifndef R2_PF_DN_SWIZZLE
#define R2_PF_DN_SWIZZLE 0
#endif
#ifndef R2_PF_PRE_CS
#define R2_PF_PRE_CS 0
#endif

#if !defined(R2_FORCE_FP16) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define R2_PF_MX8 1
#ifndef R2_PF_PREP_BLK
#define R2_PF_PREP_BLK 6
#endif
#else
#define R2_PF_MX8 0
#ifndef R2_PF_PREP_BLK
#define R2_PF_PREP_BLK 4
#endif
#endif

enum : u32 {
#if R2_PF_MX8
    R2_PF_TILE = trellis::MX8_TILE,
#else
    R2_PF_TILE = 512u,
#endif
    R2_X_BF16 = 1u << 1u,
    R2_HAS_SIGNS_IN = 1u << 2u,
    R2_SIGNS_IN_BF16 = 1u << 3u,
    R2_X_ROUND_BF16 = 1u << 4u,
    R2_UP_Y_BF16 = 1u << 5u,
    R2_RELU_BF16 = 1u << 6u,
    R2_INNER_BF16 = 1u << 7u,
    R2_HAS_SIGNS_OUT = 1u << 1u,
    R2_SIGNS_OUT_BF16 = 1u << 2u,
    R2_OUT_BF16 = 1u << 3u,
    R2_SKIP_ZERO = 1u << 4u,
    R2_DN_SPLIT_HALF = 1u << 5u,
};

static __device__ __forceinline__ void r2p_load4(const void* p, u64 off, bool bf16, float v[4]) {
    if (bf16) trellis::load_e4(reinterpret_cast<const u16*>(p) + off, v);
    else trellis::load_e4(reinterpret_cast<const float*>(p) + off, v);
}

static __device__ __forceinline__ void r2p_store4(void* p, u64 off, bool bf16, float4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    if (bf16) {
        u32 lo = trellis::f32x2_to_bf16x2(v.x, v.y);
        u32 hi = trellis::f32x2_to_bf16x2(v.z, v.w);
        u16* dst = reinterpret_cast<u16*>(p) + off;
        asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};"
                     :: "l"(dst), "r"(lo), "r"(hi)
                     : "memory");
    } else {
        float* dst = reinterpret_cast<float*>(p) + off;
        asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                     :: "l"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                     : "memory");
    }
#else
    if (bf16) trellis::store_e4(reinterpret_cast<u16*>(p) + off, v);
    else trellis::store_e4(reinterpret_cast<float*>(p) + off, v);
#endif
}

static __device__ __forceinline__ void r2p_st_v4_cs(uint4* dst, uint4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
#else
    *dst = v;
#endif
}

static __device__ __forceinline__ void r2p_st_v4(uint4* dst, uint4 v) {
#if R2_PF_PRE_CS && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    r2p_st_v4_cs(dst, v);
#else
    *dst = v;
#endif
}

static __device__ __forceinline__ float r2p_act(float v, u32 flags) {
    if ((flags & R2_UP_Y_BF16) != 0u) v = prim::round_bf16(v);
    float r = (v > 0.0f) ? v : 0.0f;
    if ((flags & R2_RELU_BF16) != 0u) r = prim::round_bf16(r);
    float sq = r * r;
    if ((flags & R2_INNER_BF16) != 0u) sq = prim::round_bf16(sq);
    return sq;
}

static __device__ __forceinline__ const u8* r2p_mat(
    const u8* w, u32 n, u32 k, u32 k2, u32 e, u32& ek) {
    if (k2 == 0u) {
        const u8* row = w + trellis::MIX_TABLE + u64(e) * trellis::MIX_ROW;
        ek = (*reinterpret_cast<const u32*>(row + 8u)) << 1u;
        return w + *reinterpret_cast<const u64*>(row);
    }
    ek = k2;
    if (trellis::word(w, 8u) & trellis::PAGED) {
        return w + *reinterpret_cast<const u64*>(w + trellis::TABLE + u64(e) * 8u);
    }
    return w + trellis::HEAD + u64(e) * u64(k >> 4u) * u64(n >> 4u) * u64(16u * k2);
}

#if R2_PF_MX8
static __device__ __forceinline__ void r2p_store_bfrag_mx8(
    u32* tile, u32 row, u32 lane, const float v[4]) {
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
    for (u32 off = 4u; off > 0u; off >>= 1u) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off, 8));
    }
    float inv;
    u32 sb = trellis::mx_scale(amax, inv);
    u16 q0 = trellis::f2_e4m3x2(v[0] * inv, v[1] * inv);
    u16 q1 = trellis::f2_e4m3x2(v[2] * inv, v[3] * inv);
    u32 q01 = u32(q0) | (u32(q1) << 16u);
    u32 peer = __shfl_xor_sync(0xFFFFFFFFu, q01, 2u, 8);
    u32 ks32 = lane >> 3u, sub = lane & 7u;
    if (((sub >> 1u) & 1u) == 0u) {
        u32 reg = sub >> 2u, t0 = (sub & 1u) << 1u;
        u32 base = (ks32 * 32u + row * 4u + t0) * 2u + reg;
        tile[base] = u32(q0) | ((peer & 0xFFFFu) << 16u);
        tile[base + 2u] = u32(q1) | (peer & 0xFFFF0000u);
    }
    if (sub == 0u) reinterpret_cast<u8*>(tile + 256u)[ks32 * 8u + row] = u8(sb);
}
#endif

static __device__ __forceinline__ void r2p_store_frag(
    u32* tile, u32 row, u32 lane, bool valid, const float v[4]) {
#if R2_PF_MX8
    if (valid) {
        r2p_store_bfrag_mx8(tile, row, lane, v);
    } else {
        u32 ks32 = lane >> 3u, sub = lane & 7u;
        if (((sub >> 1u) & 1u) == 0u) {
            u32 reg = sub >> 2u, t0 = (sub & 1u) << 1u;
            u32 base = (ks32 * 32u + row * 4u + t0) * 2u + reg;
            tile[base] = 0u;
            tile[base + 2u] = 0u;
        }
        if (sub == 0u) reinterpret_cast<u8*>(tile + 256u)[ks32 * 8u + row] = 0u;
    }
#else
    if (valid) {
        trellis::store_bfrag(tile, row, lane, v);
    } else {
        float z[4] = {};
        trellis::store_bfrag(tile, row, lane, z);
    }
#endif
}

static __device__ __forceinline__ u64 r2p_w_pol(bool keep_l2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u64 pol;
    if (keep_l2) {
        asm("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));
    } else {
        asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    }
    return pol;
#else
    (void)keep_l2;
    return 0ull;
#endif
}

static __device__ __forceinline__ u32 r2p_ld_w_u32(const u8* p, u64 pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 out;
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(out)
                 : "l"(p), "l"(pol));
    return out;
#else
    (void)pol;
    u32 out;
    asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(out) : "l"(p));
    return out;
#endif
}

#if R2_PF_MX8
static __device__ __forceinline__ u32 r2p_h2x2_e4m3x4(u32 h0, u32 h1) {
    u32 r;
    asm("{.reg .b16 q0, q1; cvt.rn.satfinite.e4m3x2.f16x2 q0, %1; "
        "cvt.rn.satfinite.e4m3x2.f16x2 q1, %2; mov.b32 %0, {q0, q1};}"
        : "=r"(r)
        : "r"(h0), "r"(h1));
    return r;
}

static __device__ __forceinline__ void r2p_decode_k2_mul1_half(
    u32 raw, u32 i0, u32 i1, u32 sh, u32& r_lo, u32& r_hi) {
    u32 a = __shfl_sync(0xFFFFFFFFu, raw, i0);
    u32 b = __shfl_sync(0xFFFFFFFFu, raw, i1);
    u32 hi = trellis::shf_l(b, a, sh);
    u32 h01 = trellis::decode_pair_f16x2<trellis::BOOK_MUL1>(
        hi >> 16u, (hi >> 14u) & 0xFFFFu);
    u32 h23 = trellis::decode_pair_f16x2<trellis::BOOK_MUL1>(
        (hi >> 12u) & 0xFFFFu, (hi >> 10u) & 0xFFFFu);
    r_lo = r2p_h2x2_e4m3x4(h01, h23);
    u32 h45 = trellis::decode_pair_f16x2<trellis::BOOK_MUL1>(
        (hi >> 8u) & 0xFFFFu, (hi >> 6u) & 0xFFFFu);
    u32 h67 = trellis::decode_pair_f16x2<trellis::BOOK_MUL1>(
        (hi >> 4u) & 0xFFFFu, (hi >> 2u) & 0xFFFFu);
    r_hi = r2p_h2x2_e4m3x4(h45, h67);
}

template <u32 NT_EFF>
static __device__ __forceinline__ void r2p_blk_mma_k2_mul1_mx8(
    const u8* wg_nxt, bool has_nxt, u64 pol, const u32* btab, u32 lane, u32 i0, u32 i1, u32 sh,
    u32 raw[4], float acc[][4]) {
    u32 g = lane >> 2u;
#pragma unroll
    for (u32 p = 0u; p < 4u; p++) {
        u32 fa[4];
        r2p_decode_k2_mul1_half(raw[p], i0, i1, sh, fa[0], fa[1]);
        r2p_decode_k2_mul1_half(raw[p], i0 | 16u, i1 | 16u, sh, fa[2], fa[3]);
        if (has_nxt) raw[p] = r2p_ld_w_u32(wg_nxt + (p << 10u), pol);
#pragma unroll
        for (u32 ti = 0u; ti < NT_EFF; ti++) {
            const u32* tile = btab + ti * trellis::MX8_TILE;
            uint2 b2 = *reinterpret_cast<const uint2*>(tile + p * 64u + (lane << 1u));
            u32 fb[2] = {b2.x, b2.y};
            u32 sb = reinterpret_cast<const u8*>(tile + 256u)[p * 8u + g];
            trellis::mma_mx8(acc[ti], fa, fb, 127u, sb);
        }
    }
}

template <u32 NT>
static __device__ __forceinline__ void r2p_run_mma_k2_mul1(
    const u8* wg_nxt, bool has_nxt, u64 pol, const u32* btab, u32 lane, u32 i0, u32 i1, u32 sh,
    u32 active_ti, u32 raw[4], float acc[NT][4]) {
    if constexpr (NT == 8u) {
        if (active_ti <= 2u) r2p_blk_mma_k2_mul1_mx8<2u>(wg_nxt, has_nxt, pol, btab, lane, i0, i1, sh, raw, acc);
        else if (active_ti <= 4u) r2p_blk_mma_k2_mul1_mx8<4u>(wg_nxt, has_nxt, pol, btab, lane, i0, i1, sh, raw, acc);
        else if (active_ti <= 6u) r2p_blk_mma_k2_mul1_mx8<6u>(wg_nxt, has_nxt, pol, btab, lane, i0, i1, sh, raw, acc);
        else r2p_blk_mma_k2_mul1_mx8<8u>(wg_nxt, has_nxt, pol, btab, lane, i0, i1, sh, raw, acc);
    } else {
        if (active_ti <= 2u) r2p_blk_mma_k2_mul1_mx8<2u>(wg_nxt, has_nxt, pol, btab, lane, i0, i1, sh, raw, acc);
        else if (active_ti <= 4u) r2p_blk_mma_k2_mul1_mx8<4u>(wg_nxt, has_nxt, pol, btab, lane, i0, i1, sh, raw, acc);
        else if (active_ti <= 6u) r2p_blk_mma_k2_mul1_mx8<6u>(wg_nxt, has_nxt, pol, btab, lane, i0, i1, sh, raw, acc);
        else if (active_ti <= 8u) r2p_blk_mma_k2_mul1_mx8<8u>(wg_nxt, has_nxt, pol, btab, lane, i0, i1, sh, raw, acc);
        else if (active_ti <= 10u) r2p_blk_mma_k2_mul1_mx8<10u>(wg_nxt, has_nxt, pol, btab, lane, i0, i1, sh, raw, acc);
        else if (active_ti <= 12u) r2p_blk_mma_k2_mul1_mx8<12u>(wg_nxt, has_nxt, pol, btab, lane, i0, i1, sh, raw, acc);
        else if (active_ti <= 14u) r2p_blk_mma_k2_mul1_mx8<14u>(wg_nxt, has_nxt, pol, btab, lane, i0, i1, sh, raw, acc);
        else r2p_blk_mma_k2_mul1_mx8<NT>(wg_nxt, has_nxt, pol, btab, lane, i0, i1, sh, raw, acc);
    }
}

template <u32 NT_EFF>
static __device__ __forceinline__ void r2p_blk_mma_k2_mul1_dual_mx8(
    const u8* wg0_nxt, const u8* wg1_nxt, bool has_nxt, bool has1, u64 pol, const u32* btab,
    u32 lane, u32 i0, u32 i1, u32 sh, u32 raw0[4], u32 raw1[4], float acc0[][4], float acc1[][4]) {
    u32 g = lane >> 2u;
#pragma unroll
    for (u32 p = 0u; p < 4u; p++) {
        u32 fa0[4], fa1[4];
        r2p_decode_k2_mul1_half(raw0[p], i0, i1, sh, fa0[0], fa0[1]);
        r2p_decode_k2_mul1_half(raw0[p], i0 | 16u, i1 | 16u, sh, fa0[2], fa0[3]);
        if (has1) {
            r2p_decode_k2_mul1_half(raw1[p], i0, i1, sh, fa1[0], fa1[1]);
            r2p_decode_k2_mul1_half(raw1[p], i0 | 16u, i1 | 16u, sh, fa1[2], fa1[3]);
        }
        if (has_nxt) {
            raw0[p] = r2p_ld_w_u32(wg0_nxt + (p << 10u), pol);
            if (has1) raw1[p] = r2p_ld_w_u32(wg1_nxt + (p << 10u), pol);
        }
#pragma unroll
        for (u32 ti = 0u; ti < NT_EFF; ti++) {
            const u32* tile = btab + ti * trellis::MX8_TILE;
            uint2 b2 = *reinterpret_cast<const uint2*>(tile + p * 64u + (lane << 1u));
            u32 fb[2] = {b2.x, b2.y};
            u32 sb = reinterpret_cast<const u8*>(tile + 256u)[p * 8u + g];
            trellis::mma_mx8(acc0[ti], fa0, fb, 127u, sb);
            if (has1) trellis::mma_mx8(acc1[ti], fa1, fb, 127u, sb);
        }
    }
}

template <u32 NT>
static __device__ __forceinline__ void r2p_run_mma_k2_mul1_dual(
    const u8* wg0_nxt, const u8* wg1_nxt, bool has_nxt, bool has1, u64 pol, const u32* btab,
    u32 lane, u32 i0, u32 i1, u32 sh, u32 active_ti, u32 raw0[4], u32 raw1[4], float acc0[NT][4],
    float acc1[NT][4]) {
    if (active_ti <= 2u) r2p_blk_mma_k2_mul1_dual_mx8<2u>(wg0_nxt, wg1_nxt, has_nxt, has1, pol, btab, lane, i0, i1, sh, raw0, raw1, acc0, acc1);
    else if (active_ti <= 4u) r2p_blk_mma_k2_mul1_dual_mx8<4u>(wg0_nxt, wg1_nxt, has_nxt, has1, pol, btab, lane, i0, i1, sh, raw0, raw1, acc0, acc1);
    else if (active_ti <= 6u) r2p_blk_mma_k2_mul1_dual_mx8<6u>(wg0_nxt, wg1_nxt, has_nxt, has1, pol, btab, lane, i0, i1, sh, raw0, raw1, acc0, acc1);
    else r2p_blk_mma_k2_mul1_dual_mx8<8u>(wg0_nxt, wg1_nxt, has_nxt, has1, pol, btab, lane, i0, i1, sh, raw0, raw1, acc0, acc1);
}
#endif

template <u32 K2, u32 BOOK>
static __device__ __forceinline__ trellis::word_map r2p_map(u32 lane) {
#if R2_PF_MX8
    return trellis::map_word<K2 / 2u>(lane);
#else
    if constexpr (BOOK == trellis::BOOK_PMCGX || BOOK == trellis::BOOK_PMUL1X_F16) {
        return trellis::map_word_pair<K2>(lane);
    } else {
        return trellis::map_word<K2 / 2u>(lane);
    }
#endif
}

template <u32 BOOK, u32 NT>
static __device__ __forceinline__ void r2p_scale_acc(float acc[NT][4]) {
    if constexpr (BOOK == trellis::BOOK_PMUL1X_F16) {
        constexpr float s = trellis::book_scale<BOOK>();
#pragma unroll
        for (u32 ti = 0u; ti < NT; ti++) {
            acc[ti][0] *= s; acc[ti][1] *= s; acc[ti][2] *= s; acc[ti][3] *= s;
        }
    }
}

template <u32 K2>
static __device__ __forceinline__ void r2p_ld_w(
    const u8* base, u32 tid, bool aligned, bool keep_l2, u32 pref[8]) {
    if (keep_l2) trellis::blk_load_k2<K2, false>(base, tid, aligned, pref);
    else trellis::blk_load_k2<K2, true>(base, tid, aligned, pref);
}

template <u32 NT>
static __device__ __forceinline__ void r2p_cp_btab(
    u32* dst, const u32* src, u32 tid, u32 active_ti) {
    u32 n_v4 = active_ti * (R2_PF_TILE >> 2u);
#if R2_PF_MX8
    constexpr u32 STEP = 2u;
    u32 tot_v4 = ((active_ti + STEP - 1u) & ~(STEP - 1u)) * (R2_PF_TILE >> 2u);
    for (u32 i = tid; i < tot_v4; i += 256u) {
        matmul::cp16(dst + (i << 2u), src + (i << 2u), i < n_v4);
    }
    matmul::cp_commit();
#else
    for (u32 i = tid; i < n_v4; i += 256u) matmul::cp16(dst + (i << 2u), src + (i << 2u), true);
    matmul::cp_commit();
    for (u32 i = n_v4 + tid; i < NT * (R2_PF_TILE >> 2u); i += 256u) {
        reinterpret_cast<uint4*>(dst)[i] = make_uint4(0u, 0u, 0u, 0u);
    }
#endif
}

template <u32 K2, u32 BOOK, u32 NT>
static __device__ __forceinline__ void r2p_run_mma(
    const u32* wtiles, const u32* btab, u32 j, u32 lane, u32 active_ti,
    const trellis::word_map& wm, float acc[NT][4]) {
#if R2_PF_MX8
    if constexpr ((K2 % 2u) == 0u && BOOK != trellis::BOOK_PMUL1X_F16) {
        constexpr u32 K = K2 / 2u;
        if constexpr (NT == 8u) {
            if (active_ti <= 2u) trellis::blk_mma_mx8<K, BOOK, 2u, false>(wtiles, btab, j, lane, wm, acc);
            else if (active_ti <= 4u) trellis::blk_mma_mx8<K, BOOK, 4u, false>(wtiles, btab, j, lane, wm, acc);
            else if (active_ti <= 6u) trellis::blk_mma_mx8<K, BOOK, 6u, false>(wtiles, btab, j, lane, wm, acc);
            else trellis::blk_mma_mx8<K, BOOK, 8u, false>(wtiles, btab, j, lane, wm, acc);
        } else {
            if (active_ti <= 2u) trellis::blk_mma_mx8<K, BOOK, 2u, false>(wtiles, btab, j, lane, wm, acc);
            else if (active_ti <= 4u) trellis::blk_mma_mx8<K, BOOK, 4u, false>(wtiles, btab, j, lane, wm, acc);
            else if (active_ti <= 6u) trellis::blk_mma_mx8<K, BOOK, 6u, false>(wtiles, btab, j, lane, wm, acc);
            else if (active_ti <= 8u) trellis::blk_mma_mx8<K, BOOK, 8u, false>(wtiles, btab, j, lane, wm, acc);
            else if (active_ti <= 10u) trellis::blk_mma_mx8<K, BOOK, 10u, false>(wtiles, btab, j, lane, wm, acc);
            else if (active_ti <= 12u) trellis::blk_mma_mx8<K, BOOK, 12u, false>(wtiles, btab, j, lane, wm, acc);
            else if (active_ti <= 14u) trellis::blk_mma_mx8<K, BOOK, 14u, false>(wtiles, btab, j, lane, wm, acc);
            else trellis::blk_mma_mx8<K, BOOK, NT, false>(wtiles, btab, j, lane, wm, acc);
        }
    }
#else
    (void)active_ti;
    trellis::blk_mma_k2<K2, BOOK, NT>(wtiles, btab + (lane << 1u), 512u, j, wm, acc);
#endif
}

template <template <u32, u32> class Run, class... A>
static __device__ void r2p_dispatch(u32 k2, u32 book, A&&... a) {
    u32 ek = (k2 == 4u || k2 == 6u) ? k2 : 8u;
    switch ((book << 4u) | ek) {
        case (trellis::BOOK_PMCGX << 4u) | 4u: Run<4u, trellis::BOOK_PMCGX>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_PMCGX << 4u) | 6u: Run<6u, trellis::BOOK_PMCGX>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_PMCGX << 4u) | 8u: Run<8u, trellis::BOOK_PMCGX>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_MUL1 << 4u) | 4u: Run<4u, trellis::BOOK_MUL1>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_MUL1 << 4u) | 6u: Run<6u, trellis::BOOK_MUL1>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_MUL1 << 4u) | 8u: Run<8u, trellis::BOOK_MUL1>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_MCG << 4u) | 4u: Run<4u, trellis::BOOK_MCG>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_MCG << 4u) | 6u: Run<6u, trellis::BOOK_MCG>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_MCG << 4u) | 8u: Run<8u, trellis::BOOK_MCG>::run(static_cast<A&&>(a)...); break;
        default: break;
    }
}

template <template <u32, u32> class Run, class... A>
static __device__ void r2p_k2_dispatch(u32 k2, u32 book, A&&... a) {
    if (book != trellis::BOOK_PMUL1X_F16 && book != trellis::BOOK_PMCGX) {
        r2p_dispatch<Run>(k2, book, static_cast<A&&>(a)...);
        return;
    }
    u32 hk = (k2 >= 3u && k2 <= 6u) ? k2 : 8u;
    if (book == trellis::BOOK_PMUL1X_F16) {
        if (hk == 3u) Run<3u, trellis::BOOK_PMUL1X_F16>::run(static_cast<A&&>(a)...);
        else if (hk == 4u) Run<4u, trellis::BOOK_PMUL1X_F16>::run(static_cast<A&&>(a)...);
        else if (hk == 5u) Run<5u, trellis::BOOK_PMUL1X_F16>::run(static_cast<A&&>(a)...);
        else if (hk == 6u) Run<6u, trellis::BOOK_PMUL1X_F16>::run(static_cast<A&&>(a)...);
        else Run<8u, trellis::BOOK_PMUL1X_F16>::run(static_cast<A&&>(a)...);
    } else {
        if (hk == 3u) Run<3u, trellis::BOOK_PMCGX>::run(static_cast<A&&>(a)...);
        else if (hk == 4u) Run<4u, trellis::BOOK_PMCGX>::run(static_cast<A&&>(a)...);
        else if (hk == 5u) Run<5u, trellis::BOOK_PMCGX>::run(static_cast<A&&>(a)...);
        else if (hk == 6u) Run<6u, trellis::BOOK_PMCGX>::run(static_cast<A&&>(a)...);
        else Run<8u, trellis::BOOK_PMCGX>::run(static_cast<A&&>(a)...);
    }
}

template <u32 WW, u32 NT>
struct r2p_k_smem {
#if R2_PF_MX8
    static constexpr u32 BS = (NT == 8u) ? 3u : 2u;
    static constexpr u32 WS = (NT == 8u) ? 2u : 1u;
    u32 btab[BS][NT * R2_PF_TILE];
    u32 wtiles[WS][WW];
#else
    static constexpr u32 BS = 2u;
    static constexpr u32 WS = 1u;
    u32 btab[2][NT * R2_PF_TILE];
    u32 wtiles[1][WW];
#endif
};

template <u32 NT>
struct r2p_k_smem<0u, NT> {
    static constexpr u32 BS = 2u;
    static constexpr u32 WS = 0u;
    u32 btab[2][NT * R2_PF_TILE];
};

#if !defined(R2_PF_KIND) || R2_PF_KIND == 1

#if defined(R2_FORCE_FP16)
#define R2_PF_PREP_NAME r2_pf_prep_f16
#else
#define R2_PF_PREP_NAME r2_pf_prep
#endif

// Rotates routed prefill inputs into one up-projection slot.
extern "C" __global__ __launch_bounds__(R2_THREADS, R2_PF_PREP_BLK) void R2_PF_PREP_NAME(
    const void* x, const u32* meta, const float* up_su, const void* signs_in, float* out,
    u32 rows, u32 hidden, u32 count, u32 repeat, u32 first, u32 bm, u32 flags) {
    u32 t = blockIdx.x, c0 = blockIdx.y, nblk = hidden >> 7u;
    if (c0 >= nblk || t >= meta[0]) return;
    u32 max_t = min(rows, (rows / bm) + count + 1u);
    const u32* tiles = meta + 1u;
    const u32* order = tiles + 3u * max_t;
    u32 b = tiles[3u * t], off = tiles[3u * t + 1u], nr = tiles[3u * t + 2u];
    if (b >= count || nr == 0u) return;

#if R2_PF_MX8
    constexpr u32 BATCH = 8u;
#else
    constexpr u32 BATCH = 4u;
#endif
    __shared__ u32 sm_rids[128];
    __shared__ alignas(16) u32 btab[BATCH * R2_PF_TILE];
    u32 tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u;
    u32 col = (c0 << 7u) + (lane << 2u);
    bool x_bf16 = (flags & R2_X_BF16) != 0u, has_sg = (flags & R2_HAS_SIGNS_IN) != 0u;
    bool sg_bf16 = (flags & R2_SIGNS_IN_BF16) != 0u;
    bool x_rnd = has_sg && ((flags & R2_X_ROUND_BF16) != 0u);
    if (tid < nr) {
        u32 oid = order[off + tid];
        sm_rids[tid] = ((repeat & (repeat - 1u)) == 0u) ? (oid >> (__ffs(repeat) - 1)) : (oid / repeat);
    }
    prim::block_sync();

    float usu[4], sg[4];
    trellis::load4(up_su + u64(first + b) * hidden + col, usu);
    if (has_sg) {
        r2p_load4(signs_in, col, sg_bf16, sg);
        if (!x_rnd) {
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) usu[i] *= sg[i];
        }
    }

    u32 stride = (bm >> 3u) * R2_PF_TILE;
    u32* base_out = reinterpret_cast<u32*>(out) + (u64(t) * nblk + c0) * stride;
    u32 active_ti = (nr + 7u) >> 3u;
    auto rot_row = [&](float v[4]) {
        if (x_rnd) {
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) v[i] = prim::round_bf16(v[i] * sg[i]);
        }
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) v[i] *= usu[i];
        trellis::wht128(v, trellis::INV_SQRT128);
    };
    for (u32 t0 = 0u; t0 < active_ti; t0 += BATCH) {
        if (t0 > 0u) prim::block_sync();
        u32 cnt = min(BATCH, active_ti - t0);
        for (u32 dt = 0u; dt < cnt; dt += 2u) {
            u32 lr0 = ((t0 + dt) << 3u) + j;
            u32 lr1 = ((t0 + dt + 1u) << 3u) + j;
            bool ok0 = lr0 < nr;
            bool has1 = (dt + 1u) < cnt;
            bool ok1 = has1 && (lr1 < nr);
            float v0[4] = {}, v1[4] = {};
            if (ok0) r2p_load4(x, u64(sm_rids[lr0]) * hidden + col, x_bf16, v0);
            if (ok1) r2p_load4(x, u64(sm_rids[lr1]) * hidden + col, x_bf16, v1);
            if (ok0) rot_row(v0);
            r2p_store_frag(btab + dt * R2_PF_TILE, j, lane, ok0, v0);
            if (has1) {
                if (ok1) rot_row(v1);
                r2p_store_frag(btab + (dt + 1u) * R2_PF_TILE, j, lane, ok1, v1);
            }
        }
        prim::block_sync();
        u32 n_v4 = cnt * (R2_PF_TILE >> 2u), off_v4 = t0 * (R2_PF_TILE >> 2u);
        uint4* dst = reinterpret_cast<uint4*>(base_out) + off_v4;
        bool stream_out = (u64(rows) * hidden) >= (32ull << 20u);
        for (u32 i = tid; i < n_v4; i += 256u) {
            if (stream_out) r2p_st_v4_cs(dst + i, reinterpret_cast<const uint4*>(btab)[i]);
            else r2p_st_v4(dst + i, reinterpret_cast<const uint4*>(btab)[i]);
        }
    }
}

#endif

#if !defined(R2_PF_KIND) || R2_PF_KIND == 2 || R2_PF_KIND == 5

template <u32 WW, u32 NT>
union alignas(16) r2_pf_up_smem {
    r2p_k_smem<WW, NT> k;
    struct {
        float u[32][132];
        u32 rot[4u * R2_PF_TILE];
    } ep;
};

struct r2_pf_up_tile {
    u32 c, t, b, raw, nr, active_ti, ek;
    bool keep_l2;
    const u8* mat;
    const u32* xslot;
};

template <u32 NT>
static __device__ __forceinline__ bool r2p_up_start(
    const float* xpre_f, const u32* meta, const u8* up_w, u32 hidden, u32 ffn, u32 count,
    u32 first, u32 uk2, r2_pf_up_tile& pt) {
    u32 chunks = ffn >> 7u, num_t = meta[0];
    pt.c = blockIdx.x; pt.t = blockIdx.y;
    if (pt.c >= chunks || pt.t >= num_t) return false;
    const u32* td = meta + 1u + 3u * pt.t;
    pt.b = td[0]; pt.nr = td[2];
    if (pt.b >= count || pt.nr == 0u) return false;
    pt.raw = first + pt.b;
    pt.active_ti = (pt.nr + 7u) >> 3u;
    pt.keep_l2 = (pt.t + 1u < num_t && td[3] == pt.b);
    if (uk2 != 0u && threadIdx.x == 0u && pt.c == 0u && (pt.t == 0u || td[-3] != pt.b)) {
        trellis::note_hit(up_w, pt.b);
    }
    pt.mat = r2p_mat(up_w, ffn, hidden, uk2, pt.b, pt.ek);
    pt.xslot = reinterpret_cast<const u32*>(xpre_f) + u64(pt.t) * (hidden >> 7u) * (NT * R2_PF_TILE);
    return true;
}

template <u32 K2, u32 BOOK, u32 WW, u32 NT>
static __device__ __forceinline__ void r2p_up_body(
    const u8* up_w, const float* up_sv, const float* down_su, float* down_pre, u32 hidden, u32 ffn,
    u32 flags, const r2_pf_up_tile& pt, r2_pf_up_smem<WW, NT>& sm) {
    constexpr u32 TB = 16u * K2;
    constexpr u32 BS = r2p_k_smem<WW, NT>::BS;
    constexpr u32 WS = r2p_k_smem<WW, NT>::WS;
    constexpr u32 STRIDE = NT * R2_PF_TILE;
    u32 tid = threadIdx.x, j = tid >> 5u, lane = tid & 31u, nblk = hidden >> 7u;
    bool u_in = (trellis::word(up_w, 8u) & trellis::SIDE_MASK) == trellis::INPUT_SIDE;
    u64 u_stride = (u_in ? u64(ffn >> 1u) : 64ull) * u64(TB);
    const u8* u_base = pt.mat + (u_in ? (u64(pt.c) * 64u) : (u64(pt.c) * (hidden >> 1u))) * TB;
    bool u_aln = (reinterpret_cast<u64>(pt.mat) & 15ull) == 0ull;
    float acc[NT][4] = {};
#if R2_PF_MX8
    if constexpr (WW == 0u && K2 == 4u && BOOK == trellis::BOOK_MUL1) {
        u32 w_off = (j << 6u) + ((lane >> 4u) << 9u) + ((lane & 15u) << 2u);
        const u8* wg = u_base + w_off;
        u32 i0 = ((lane + 31u) >> 1u) & 15u;
        u32 i1 = ((lane + 1u) >> 1u) & 15u;
        u32 sh = (lane & 1u) ? 2u : 18u;
        u64 pol = r2p_w_pol(pt.keep_l2);
        r2p_cp_btab<NT>(sm.k.btab[0], pt.xslot, tid, pt.active_ti);
        u32 raw[4];
#pragma unroll
        for (u32 p = 0u; p < 4u; p++) raw[p] = r2p_ld_w_u32(wg + (p << 10u), pol);
        for (u32 blk = 0u; blk < nblk; blk++) {
            u32 bst = blk & 1u;
            bool has_nxt = (blk + 1u < nblk);
            matmul::cp_wait0();
            prim::block_sync();
            if (has_nxt) {
                r2p_cp_btab<NT>(sm.k.btab[bst ^ 1u], pt.xslot + u64(blk + 1u) * STRIDE, tid,
                                pt.active_ti);
                wg += u_stride;
            }
            r2p_run_mma_k2_mul1<NT>(wg, has_nxt, pol, sm.k.btab[bst], lane, i0, i1, sh,
                                    pt.active_ti, raw, acc);
        }
    } else
#endif
    {
        trellis::word_map wm = r2p_map<K2, BOOK>(lane);
        u32 pref[8];
        r2p_cp_btab<NT>(sm.k.btab[0], pt.xslot, tid, pt.active_ti);
        r2p_ld_w<K2>(u_base, tid, u_aln, pt.keep_l2, pref);
        if constexpr (WS == 2u) trellis::blk_store_k2<K2>(pref, tid, sm.k.wtiles[0]);
        u32 bs = 0u;
        for (u32 blk = 0u; blk < nblk; blk++) {
            u32 bs_cur = bs;
            u32 bs_nxt = (BS == 3u) ? ((bs + 1u == 3u) ? 0u : (bs + 1u)) : (bs ^ 1u);
            u32* wt0 = (WS == 2u && (blk & 1u)) ? sm.k.wtiles[1] : sm.k.wtiles[0];
            if constexpr (WS == 1u) trellis::blk_store_k2<K2>(pref, tid, wt0);
            if (blk + 1u < nblk) {
                if constexpr (WS == 1u) {
                    u_base += u_stride;
                    r2p_ld_w<K2>(u_base, tid, u_aln, pt.keep_l2, pref);
                }
                r2p_cp_btab<NT>(sm.k.btab[bs_nxt], pt.xslot + u64(blk + 1u) * STRIDE, tid,
                                pt.active_ti);
                matmul::cp_wait1();
            } else matmul::cp_wait0();
            prim::block_sync();
            if constexpr (WS == 2u) {
                if (blk + 1u < nblk) {
                    u_base += u_stride;
                    r2p_ld_w<K2>(u_base, tid, u_aln, pt.keep_l2, pref);
                }
            }
            r2p_run_mma<K2, BOOK, NT>(wt0, sm.k.btab[bs_cur], j, lane, pt.active_ti, wm, acc);
            if (blk + 1u < nblk) {
                if constexpr (WS == 2u) {
                    u32* wt1 = (blk & 1u) ? sm.k.wtiles[0] : sm.k.wtiles[1];
                    trellis::blk_store_k2<K2>(pref, tid, wt1);
                } else {
                    prim::block_sync();
                }
            }
            bs = bs_nxt;
        }
    }
    r2p_scale_acc<BOOK, NT>(acc);
    prim::block_sync();

    u32 chunks = ffn >> 7u, off_c = (pt.c << 7u) + (lane << 2u);
    u64 ev_off = u64(pt.raw) * ffn + off_c;
    float usv[4], dsu[4];
    trellis::load4(up_sv + ev_off, usv);
    trellis::load4(down_su + ev_off, dsu);
    u32 col = (j << 4u) + (lane >> 2u), rc = (lane & 3u) << 1u;
    u32* base_dst = reinterpret_cast<u32*>(down_pre) + (u64(pt.t) * chunks + pt.c) * STRIDE;
    const uint4* src = reinterpret_cast<const uint4*>(sm.ep.rot);

#pragma unroll
    for (u32 h = 0u; h < NT; h += 4u) {
        if (h >= pt.active_ti) break;
        u32 n_ti = min(4u, pt.active_ti - h);
#pragma unroll
        for (u32 dt = 0u; dt < 4u; dt++) {
            u32 ti = h + dt;
            if (ti < pt.active_ti) {
                u32 lr = (dt << 3u) + rc;
                sm.ep.u[lr][col] = acc[ti][0]; sm.ep.u[lr][col + 8u] = acc[ti][2];
                sm.ep.u[lr + 1u][col] = acc[ti][1]; sm.ep.u[lr + 1u][col + 8u] = acc[ti][3];
            }
        }
        prim::block_sync();
#pragma unroll 1
        for (u32 dt = 0u; dt < n_ti; dt++) {
            u32 ti = h + dt, lr = (dt << 3u) + j, r = (ti << 3u) + j;
            float a[4] = {};
            if (r < pt.nr) {
                float uv[4];
                trellis::load4(&sm.ep.u[lr][lane << 2u], uv);
                trellis::wht128(uv, trellis::INV_SQRT128);
#pragma unroll
                for (u32 i = 0u; i < 4u; i++) a[i] = r2p_act(uv[i] * usv[i], flags) * dsu[i];
                trellis::wht128(a, trellis::INV_SQRT128);
            }
            r2p_store_frag(sm.ep.rot + dt * R2_PF_TILE, j, lane, r < pt.nr, a);
        }
        prim::block_sync();
        u32 n_v4 = n_ti * (R2_PF_TILE >> 2u);
        uint4* dst = reinterpret_cast<uint4*>(base_dst + h * R2_PF_TILE);
        for (u32 i = tid; i < n_v4; i += 256u) r2p_st_v4(dst + i, src[i]);
    }
}

template <u32 NT>
struct r2_pf_up_run {
    template <u32 K2, u32 BOOK>
    struct at {
        static __device__ __noinline__ void run(
            const u8* up_w, const float* up_sv, const float* down_su, float* down_pre, u32 hidden,
            u32 ffn, u32 flags, r2_pf_up_tile pt, r2_pf_up_smem<2048u, NT>& sm) {
            r2p_up_body<K2, BOOK, 2048u, NT>(up_w, up_sv, down_su, down_pre, hidden, ffn, flags,
                                             pt, sm);
        }
    };
};

#define R2_PF_UP_ARGS                                                                              \
    const float* xpre_f, const u32* meta, const u8* up_w, const float* up_sv,                      \
    const float* down_su, float* down_pre, u32 rows, u32 hidden, u32 ffn, u32 count, u32 first,    \
    u32 uk2, u32 ubook, u32 flags

#define R2_PF_UP_FAST(NAME, K2, BOOK, WW, NT)                                                      \
    extern "C" __global__ __launch_bounds__(R2_THREADS, R2_PF_UP_BLK) void NAME(R2_PF_UP_ARGS) {   \
        (void)rows; (void)uk2; (void)ubook;                                                        \
        r2_pf_up_tile pt;                                                                          \
        if (!r2p_up_start<NT>(xpre_f, meta, up_w, hidden, ffn, count, first, K2, pt)) return;      \
        __shared__ r2_pf_up_smem<WW, NT> sm;                                                       \
        r2p_up_body<K2, BOOK, WW, NT>(up_w, up_sv, down_su, down_pre, hidden, ffn, flags, pt, sm); \
    }

#define R2_PF_UP_GEN(NAME, NT)                                                                     \
    extern "C" __global__ __launch_bounds__(R2_THREADS, R2_PF_UP_BLK) void NAME(R2_PF_UP_ARGS) {   \
        (void)rows;                                                                                \
        r2_pf_up_tile pt;                                                                          \
        if (!r2p_up_start<NT>(xpre_f, meta, up_w, hidden, ffn, count, first, uk2, pt)) return;     \
        __shared__ r2_pf_up_smem<2048u, NT> sm;                                                    \
        r2p_dispatch<r2_pf_up_run<NT>::at>(pt.ek, ubook, up_w, up_sv, down_su, down_pre, hidden,   \
                                           ffn, flags, pt, sm);                                    \
    }

#if !defined(R2_PF_KIND) || R2_PF_KIND == 2
#if !defined(R2_ONLY_K2_GEN)
extern "C" __global__ __launch_bounds__(R2_THREADS, R2_PF_UP8_K2_BLK) void r2_pf_up_k2_mul1(
    R2_PF_UP_ARGS) {
    (void)rows; (void)uk2; (void)ubook;
    r2_pf_up_tile pt;
    if (!r2p_up_start<8u>(xpre_f, meta, up_w, hidden, ffn, count, first, 4u, pt)) return;
    __shared__ r2_pf_up_smem<(R2_PF_MX8 ? 0u : 1024u), 8u> sm;
    r2p_up_body<4u, trellis::BOOK_MUL1, (R2_PF_MX8 ? 0u : 1024u), 8u>(
        up_w, up_sv, down_su, down_pre, hidden, ffn, flags, pt, sm);
}
R2_PF_UP_FAST(r2_pf_up_k3_mul1, 6u, trellis::BOOK_MUL1, 1536u, 8u)
R2_PF_UP_FAST(r2_pf_up_k4_mul1, 8u, trellis::BOOK_MUL1, 2048u, 8u)
R2_PF_UP_FAST(r2_pf_up_k3_pmcgx, 6u, trellis::BOOK_PMCGX, 1536u, 8u)
R2_PF_UP_FAST(r2_pf_up_k4_pmcgx, 8u, trellis::BOOK_PMCGX, 2048u, 8u)
R2_PF_UP_GEN(r2_pf_up_gen, 8u)
#elif !R2_PF_MX8
extern "C" __global__ __launch_bounds__(R2_THREADS, R2_PF_UP_BLK) void r2_pf_up_k2(
    R2_PF_UP_ARGS) {
    (void)rows;
    r2_pf_up_tile pt;
    if (!r2p_up_start<8u>(xpre_f, meta, up_w, hidden, ffn, count, first, uk2, pt)) return;
    __shared__ r2_pf_up_smem<2048u, 8u> sm;
    r2p_k2_dispatch<r2_pf_up_run<8u>::at>(pt.ek, ubook, up_w, up_sv, down_su, down_pre, hidden,
                                          ffn, flags, pt, sm);
}
#endif
#endif

#if R2_PF_MX8 && !defined(R2_ONLY_K2_GEN) && (!defined(R2_PF_KIND) || R2_PF_KIND == 5)
R2_PF_UP_FAST(r2_pf16_up_k2_mul1, 4u, trellis::BOOK_MUL1, 0u, 16u)
R2_PF_UP_FAST(r2_pf16_up_k3_mul1, 6u, trellis::BOOK_MUL1, 1536u, 16u)
R2_PF_UP_FAST(r2_pf16_up_k4_mul1, 8u, trellis::BOOK_MUL1, 2048u, 16u)
R2_PF_UP_FAST(r2_pf16_up_k3_pmcgx, 6u, trellis::BOOK_PMCGX, 1536u, 16u)
R2_PF_UP_FAST(r2_pf16_up_k4_pmcgx, 8u, trellis::BOOK_PMCGX, 2048u, 16u)
R2_PF_UP_GEN(r2_pf16_up_gen, 16u)
#endif

#undef R2_PF_UP_FAST
#undef R2_PF_UP_GEN
#endif

#if !defined(R2_PF_KIND) || R2_PF_KIND == 3 || R2_PF_KIND == 4 || R2_PF_KIND == 6

template <u32 WW, u32 NT>
union alignas(16) r2_pf_dn_smem {
    r2p_k_smem<WW, NT> k;
    struct {
        float out[32][132];
        u32 rids[NT * 8u];
    } e;
};

struct r2_pf_dn_tile {
    u32 ob0, t, half, b, raw, nr, active_ti, ek;
    bool has1, keep_l2;
    const u8* mat;
    const u32* rids;
};

template <bool DUAL, u32 NT>
static __device__ __forceinline__ u32 r2p_dn_start(
    const u32* meta, const u8* down_w, u32 rows, u32 n, u32 ffn, u32 count, u32 first, u32 dk2,
    u32 flags, r2_pf_dn_tile& pt) {
    bool split = (flags & R2_DN_SPLIT_HALF) != 0u;
    u32 n_ob = n >> 7u, across = DUAL ? ((n_ob + 1u) >> 1u) : n_ob;
    u32 num_t = meta[0], num_ht = split ? (num_t << 1u) : num_t;
    if (blockIdx.x >= across || blockIdx.y >= num_ht) return 0u;
    u32 bx, ht;
#if R2_PF_DN_SWIZZLE > 0
    matmul::swizzle(across, num_ht, blockIdx.x, blockIdx.y, bx, ht, u32(R2_PF_DN_SWIZZLE));
#else
    bx = blockIdx.x;
    ht = blockIdx.y;
#endif
    pt.ob0 = DUAL ? (bx << 1u) : bx;
    pt.has1 = DUAL && ((pt.ob0 + 1u) < n_ob);
    pt.t = split ? (ht >> 1u) : ht;
    pt.half = split ? (ht & 1u) : 0u;
    u32 tile_bm = split ? (NT * 16u) : (NT * 8u);
    u32 max_t = min(rows, (rows / tile_bm) + count + 1u);
    const u32* td = meta + 1u + 3u * pt.t;
    pt.b = td[0]; u32 off = td[1]; u32 tile_nr = td[2];
    u32 row_off = pt.half * (NT * 8u);
    if (tile_nr <= row_off) return 0u;
    pt.nr = min(NT * 8u, tile_nr - row_off);
    pt.rids = meta + 1u + 3u * max_t + off + row_off;
    if (pt.b >= count) return ((flags & R2_SKIP_ZERO) != 0u) ? 0u : 1u;
    pt.raw = first + pt.b;
    pt.active_ti = (pt.nr + 7u) >> 3u;
    pt.keep_l2 = (split && pt.half == 0u && tile_nr > (NT * 8u))
                 || (pt.t + 1u < num_t && td[3] == pt.b);
    if (dk2 != 0u && pt.ob0 == 0u && pt.half == 0u && (pt.t == 0u || td[-3] != pt.b)) {
        trellis::note_hit(down_w, pt.b);
    }
    pt.mat = r2p_mat(down_w, n, ffn, dk2, pt.b, pt.ek);
    return 2u;
}

template <bool DUAL, u32 NT>
static __device__ __forceinline__ void r2p_dn_zero(
    const r2_pf_dn_tile& pt, void* out, u32 n, u32 flags, u32 rids[NT * 8u]) {
    u32 tid = threadIdx.x, j = tid >> 5u, lane = tid & 31u;
    if (tid < pt.nr) rids[tid] = pt.rids[tid];
    prim::block_sync();
    bool out_bf16 = (flags & R2_OUT_BF16) != 0u;
    float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (u32 r = j; r < pt.nr; r += 8u) {
        u64 rbase = u64(rids[r]) * n + (lane << 2u);
        r2p_store4(out, rbase + (pt.ob0 << 7u), out_bf16, z);
        if constexpr (DUAL) {
            if (pt.has1) r2p_store4(out, rbase + ((pt.ob0 + 1u) << 7u), out_bf16, z);
        }
    }
}

template <u32 WW, u32 NT>
static __device__ __forceinline__ void r2p_dn_epi_slab(
    const float a0[4], const float a1[4], const float a2[4], const float a3[4], u32 r_off,
    bool pre_sync, const float sc[4], void* out, u32 base_col, u32 nr, u32 n, bool out_bf16,
    u32 col, u32 rc, u32 j, u32 lane, r2_pf_dn_smem<WW, NT>& sm) {
    if (r_off >= nr) return;
    u32 cnt = min(32u, nr - r_off);
    if (pre_sync) prim::block_sync();
    sm.e.out[rc][col] = a0[0]; sm.e.out[rc][col + 8u] = a0[2];
    sm.e.out[rc + 1u][col] = a0[1]; sm.e.out[rc + 1u][col + 8u] = a0[3];
    sm.e.out[8u + rc][col] = a1[0]; sm.e.out[8u + rc][col + 8u] = a1[2];
    sm.e.out[9u + rc][col] = a1[1]; sm.e.out[9u + rc][col + 8u] = a1[3];
    sm.e.out[16u + rc][col] = a2[0]; sm.e.out[16u + rc][col + 8u] = a2[2];
    sm.e.out[17u + rc][col] = a2[1]; sm.e.out[17u + rc][col + 8u] = a2[3];
    sm.e.out[24u + rc][col] = a3[0]; sm.e.out[24u + rc][col + 8u] = a3[2];
    sm.e.out[25u + rc][col] = a3[1]; sm.e.out[25u + rc][col + 8u] = a3[3];
    prim::block_sync();
#pragma unroll 1
    for (u32 r = j; r < cnt; r += 8u) {
        u32 rid = sm.e.rids[r_off + r];
        float v[4];
        trellis::load4(&sm.e.out[r][lane << 2u], v);
        trellis::wht128(v, trellis::INV_SQRT128);
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) v[i] *= sc[i];
        r2p_store4(out, u64(rid) * n + base_col, out_bf16,
                   make_float4(v[0], v[1], v[2], v[3]));
    }
}

template <u32 WW, u32 NT>
static __device__ __forceinline__ void r2p_dn_epi(
    const float acc[NT][4], const float* down_sv, const void* signs_out, void* out, u32 ob, u32 nr,
    u32 raw, u32 n, u32 flags, bool sync0, u32 j, u32 lane, r2_pf_dn_smem<WW, NT>& sm) {
    u32 base_col = (ob << 7u) + (lane << 2u);
    float sc[4];
    trellis::load4(down_sv + u64(raw) * n + base_col, sc);
    if ((flags & R2_HAS_SIGNS_OUT) != 0u) {
        float sg[4];
        r2p_load4(signs_out, base_col, (flags & R2_SIGNS_OUT_BF16) != 0u, sg);
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) sc[i] *= sg[i];
    }
    bool out_bf16 = (flags & R2_OUT_BF16) != 0u;
    u32 col = (j << 4u) + (lane >> 2u), rc = (lane & 3u) << 1u;
    r2p_dn_epi_slab<WW, NT>(acc[0], acc[1], acc[2], acc[3], 0u, sync0, sc, out, base_col, nr, n,
                            out_bf16, col, rc, j, lane, sm);
    r2p_dn_epi_slab<WW, NT>(acc[4], acc[5], acc[6], acc[7], 32u, true, sc, out, base_col, nr, n,
                            out_bf16, col, rc, j, lane, sm);
    if constexpr (NT > 8u) {
        r2p_dn_epi_slab<WW, NT>(acc[8], acc[9], acc[10], acc[11], 64u, true, sc, out, base_col, nr,
                                n, out_bf16, col, rc, j, lane, sm);
        r2p_dn_epi_slab<WW, NT>(acc[12], acc[13], acc[14], acc[15], 96u, true, sc, out, base_col,
                                nr, n, out_bf16, col, rc, j, lane, sm);
    }
}

template <u32 K2, u32 BOOK, bool DUAL, u32 WW, u32 NT>
static __device__ __forceinline__ void r2p_dn_body(
    const float* down_pre_f, const u8* down_w, const float* down_sv, const void* signs_out,
    void* out, u32 n, u32 ffn, u32 flags, const r2_pf_dn_tile& pt, r2_pf_dn_smem<WW, NT>& sm) {
    constexpr u32 TB = 16u * K2;
    constexpr u32 BS = r2p_k_smem<WW, NT>::BS;
    constexpr u32 WS = r2p_k_smem<WW, NT>::WS;
    constexpr u32 STRIDE = NT * R2_PF_TILE;
    u32 tid = threadIdx.x, j = tid >> 5u, lane = tid & 31u, chunks = ffn >> 7u;
    u32 c_step = ((flags & R2_DN_SPLIT_HALF) != 0u) ? (2u * STRIDE) : STRIDE;
    const u32* dslot = reinterpret_cast<const u32*>(down_pre_f) + u64(pt.t) * chunks * c_step
                       + (pt.half ? u64(STRIDE) : 0ull);
    bool in_side = (trellis::word(down_w, 8u) & trellis::SIDE_MASK) == trellis::INPUT_SIDE;
    u64 stride = (in_side ? u64(n >> 1u) : 64ull) * u64(TB);
    u64 ob_step = (in_side ? 64ull : u64(ffn >> 1u)) * u64(TB);
    const u8* base0 = pt.mat + u64(pt.ob0) * ob_step;
    bool aln = (reinterpret_cast<u64>(pt.mat) & 15ull) == 0ull;

#if R2_PF_MX8
    if constexpr (WW == 0u && K2 == 4u && BOOK == trellis::BOOK_MUL1) {
        u32 w_off = (j << 6u) + ((lane >> 4u) << 9u) + ((lane & 15u) << 2u);
        const u8* wg0 = base0 + w_off;
        u32 i0 = ((lane + 31u) >> 1u) & 15u;
        u32 i1 = ((lane + 1u) >> 1u) & 15u;
        u32 sh = (lane & 1u) ? 2u : 18u;
        u64 pol = r2p_w_pol(pt.keep_l2);
        r2p_cp_btab<NT>(sm.k.btab[0], dslot, tid, pt.active_ti);
        if constexpr (!DUAL) {
            u32 raw0[4];
#pragma unroll
            for (u32 p = 0u; p < 4u; p++) raw0[p] = r2p_ld_w_u32(wg0 + (p << 10u), pol);
            float acc0[NT][4] = {};
            for (u32 c = 0u; c < chunks; c++) {
                u32 bst = c & 1u;
                bool has_nxt = (c + 1u < chunks);
                matmul::cp_wait0();
                prim::block_sync();
                if (has_nxt) {
                    dslot += c_step;
                    r2p_cp_btab<NT>(sm.k.btab[bst ^ 1u], dslot, tid, pt.active_ti);
                    wg0 += stride;
                }
                r2p_run_mma_k2_mul1<NT>(wg0, has_nxt, pol, sm.k.btab[bst], lane, i0, i1, sh,
                                        pt.active_ti, raw0, acc0);
            }
            r2p_scale_acc<BOOK, NT>(acc0);
            prim::block_sync();
            if (tid < pt.nr) sm.e.rids[tid] = pt.rids[tid];
            r2p_dn_epi<WW, NT>(acc0, down_sv, signs_out, out, pt.ob0, pt.nr, pt.raw, n, flags,
                               false, j, lane, sm);
        } else {
            const u8* wg1 = wg0 + ob_step;
            u32 raw0[4], raw1[4];
#pragma unroll
            for (u32 p = 0u; p < 4u; p++) {
                raw0[p] = r2p_ld_w_u32(wg0 + (p << 10u), pol);
                raw1[p] = pt.has1 ? r2p_ld_w_u32(wg1 + (p << 10u), pol) : 0u;
            }
            float acc0[NT][4] = {}, acc1[NT][4] = {};
            for (u32 c = 0u; c < chunks; c++) {
                u32 bst = c & 1u;
                bool has_nxt = (c + 1u < chunks);
                matmul::cp_wait0();
                prim::block_sync();
                if (has_nxt) {
                    dslot += c_step;
                    r2p_cp_btab<NT>(sm.k.btab[bst ^ 1u], dslot, tid, pt.active_ti);
                    wg0 += stride;
                    wg1 += stride;
                }
                r2p_run_mma_k2_mul1_dual<NT>(wg0, wg1, has_nxt, pt.has1, pol, sm.k.btab[bst], lane,
                                             i0, i1, sh, pt.active_ti, raw0, raw1, acc0, acc1);
            }
            r2p_scale_acc<BOOK, NT>(acc0);
            if (pt.has1) r2p_scale_acc<BOOK, NT>(acc1);
            prim::block_sync();
            if (tid < pt.nr) sm.e.rids[tid] = pt.rids[tid];
            r2p_dn_epi<WW, NT>(acc0, down_sv, signs_out, out, pt.ob0, pt.nr, pt.raw, n, flags,
                               false, j, lane, sm);
            if (pt.has1) {
                r2p_dn_epi<WW, NT>(acc1, down_sv, signs_out, out, pt.ob0 + 1u, pt.nr, pt.raw, n,
                                   flags, true, j, lane, sm);
            }
        }
        return;
    } else
#endif
    {
    trellis::word_map wm = r2p_map<K2, BOOK>(lane);

    u32 pref[8];
    r2p_cp_btab<NT>(sm.k.btab[0], dslot, tid, pt.active_ti);
    r2p_ld_w<K2>(base0, tid, aln, pt.keep_l2, pref);
    if constexpr (WS == 2u) trellis::blk_store_k2<K2>(pref, tid, sm.k.wtiles[0]);
    u32 bs = 0u;
    if constexpr (!DUAL) {
        float acc0[NT][4] = {};
        for (u32 c = 0u; c < chunks; c++) {
            u32 bs_cur = bs;
            u32 bs_nxt = (BS == 3u) ? ((bs + 1u == 3u) ? 0u : (bs + 1u)) : (bs ^ 1u);
            u32* wt0 = (WS == 2u && (c & 1u)) ? sm.k.wtiles[1] : sm.k.wtiles[0];
            if constexpr (WS == 1u) trellis::blk_store_k2<K2>(pref, tid, wt0);
            if (c + 1u < chunks) {
                if constexpr (WS == 1u) {
                    base0 += stride;
                    r2p_ld_w<K2>(base0, tid, aln, pt.keep_l2, pref);
                }
                dslot += c_step;
                r2p_cp_btab<NT>(sm.k.btab[bs_nxt], dslot, tid, pt.active_ti);
                matmul::cp_wait1();
            } else matmul::cp_wait0();
            prim::block_sync();
            if constexpr (WS == 2u) {
                if (c + 1u < chunks) {
                    base0 += stride;
                    r2p_ld_w<K2>(base0, tid, aln, pt.keep_l2, pref);
                }
            }
            r2p_run_mma<K2, BOOK, NT>(wt0, sm.k.btab[bs_cur], j, lane, pt.active_ti, wm, acc0);
            if (c + 1u < chunks) {
                if constexpr (WS == 2u) {
                    u32* wt1 = (c & 1u) ? sm.k.wtiles[0] : sm.k.wtiles[1];
                    trellis::blk_store_k2<K2>(pref, tid, wt1);
                } else {
                    prim::block_sync();
                }
            }
            bs = bs_nxt;
        }
        r2p_scale_acc<BOOK, NT>(acc0);
        prim::block_sync();
        if (tid < pt.nr) sm.e.rids[tid] = pt.rids[tid];
        r2p_dn_epi<WW, NT>(acc0, down_sv, signs_out, out, pt.ob0, pt.nr, pt.raw, n, flags, false, j,
                           lane, sm);
    } else {
        float acc0[NT][4] = {}, acc1[NT][4] = {};
        for (u32 c = 0u; c < chunks; c++) {
            u32 bs_cur = bs;
            u32 bs_nxt = (BS == 3u) ? ((bs + 1u == 3u) ? 0u : (bs + 1u)) : (bs ^ 1u);
            u32* wt0 = sm.k.wtiles[0];
            u32* wt1 = (WS == 2u) ? sm.k.wtiles[1] : sm.k.wtiles[0];
            if constexpr (WS == 1u) trellis::blk_store_k2<K2>(pref, tid, wt0);
            if (c + 1u < chunks) {
                dslot += c_step;
                r2p_cp_btab<NT>(sm.k.btab[bs_nxt], dslot, tid, pt.active_ti);
                matmul::cp_wait1();
            } else matmul::cp_wait0();
            prim::block_sync();
            if (pt.has1) r2p_ld_w<K2>(base0 + ob_step, tid, aln, pt.keep_l2, pref);
            r2p_run_mma<K2, BOOK, NT>(wt0, sm.k.btab[bs_cur], j, lane, pt.active_ti, wm, acc0);
            if (pt.has1) {
                if constexpr (WS == 1u) prim::block_sync();
                trellis::blk_store_k2<K2>(pref, tid, wt1);
                prim::block_sync();
            }
            if (c + 1u < chunks) {
                base0 += stride;
                r2p_ld_w<K2>(base0, tid, aln, pt.keep_l2, pref);
            }
            if (pt.has1) {
                r2p_run_mma<K2, BOOK, NT>(wt1, sm.k.btab[bs_cur], j, lane, pt.active_ti, wm, acc1);
            }
            if (c + 1u < chunks) {
                if constexpr (WS == 2u) {
                    if (!pt.has1) prim::block_sync();
                    trellis::blk_store_k2<K2>(pref, tid, wt0);
                } else {
                    prim::block_sync();
                }
            }
            bs = bs_nxt;
        }
        r2p_scale_acc<BOOK, NT>(acc0);
        if (pt.has1) r2p_scale_acc<BOOK, NT>(acc1);
        prim::block_sync();
        if (tid < pt.nr) sm.e.rids[tid] = pt.rids[tid];
        r2p_dn_epi<WW, NT>(acc0, down_sv, signs_out, out, pt.ob0, pt.nr, pt.raw, n, flags, false, j,
                           lane, sm);
        if (pt.has1) {
            r2p_dn_epi<WW, NT>(acc1, down_sv, signs_out, out, pt.ob0 + 1u, pt.nr, pt.raw, n, flags,
                               true, j, lane, sm);
        }
    }
    }
}

template <bool DUAL, u32 NT>
struct r2_pf_dn_run {
    template <u32 K2, u32 BOOK>
    struct at {
        static __device__ __noinline__ void run(
            const float* down_pre_f, const u8* down_w, const float* down_sv,
            const void* signs_out, void* out, u32 n, u32 ffn, u32 flags, const r2_pf_dn_tile& pt,
            r2_pf_dn_smem<2048u, NT>& sm) {
            r2p_dn_body<K2, BOOK, DUAL, 2048u, NT>(down_pre_f, down_w, down_sv, signs_out, out, n,
                                                   ffn, flags, pt, sm);
        }
    };
};

#define R2_PF_DN_ARGS                                                                              \
    const float* down_pre_f, const u32* meta, const u8* down_w, const float* down_sv,              \
    const void* signs_out, void* out, u32 rows, u32 n, u32 ffn, u32 count, u32 first, u32 dk2,     \
    u32 dbook, u32 flags

#define R2_PF_DN_PROLOGUE(DUAL, K2ARG, WW, NT)                                                     \
    if (blockIdx.y >= (meta[0] << (((flags & R2_DN_SPLIT_HALF) != 0u) ? 1u : 0u))) return;         \
    __shared__ r2_pf_dn_tile pt;                                                                   \
    __shared__ u32 status;                                                                         \
    __shared__ r2_pf_dn_smem<WW, NT> sm;                                                           \
    if (threadIdx.x == 0u) {                                                                       \
        status =                                                                                   \
            r2p_dn_start<DUAL, NT>(meta, down_w, rows, n, ffn, count, first, K2ARG, flags, pt);    \
    }                                                                                              \
    prim::block_sync();                                                                            \
    if (status == 0u) return;                                                                      \
    if (status == 1u) {                                                                            \
        r2p_dn_zero<DUAL, NT>(pt, out, n, flags, sm.e.rids);                                       \
        return;                                                                                    \
    }

#if !defined(R2_ONLY_K2_GEN)
#define R2_PF_DN_FAST(NAME, K2, BOOK, DUAL, WW, NT)                                                \
    extern "C" __global__ __launch_bounds__(R2_THREADS, R2_PF_DN_BLK) void NAME(R2_PF_DN_ARGS) {   \
        (void)dk2; (void)dbook;                                                                    \
        R2_PF_DN_PROLOGUE(DUAL, K2, WW, NT)                                                        \
        r2p_dn_body<K2, BOOK, DUAL, WW, NT>(down_pre_f, down_w, down_sv, signs_out, out, n, ffn,   \
                                            flags, pt, sm);                                        \
    }

#define R2_PF_DN_GEN(NAME, DUAL, NT)                                                               \
    extern "C" __global__ __launch_bounds__(R2_THREADS, R2_PF_DN_BLK) void NAME(R2_PF_DN_ARGS) {   \
        R2_PF_DN_PROLOGUE(DUAL, dk2, 2048u, NT)                                                    \
        r2p_dispatch<r2_pf_dn_run<DUAL, NT>::at>(pt.ek, dbook, down_pre_f, down_w, down_sv,        \
                                                 signs_out, out, n, ffn, flags, pt, sm);           \
    }

#if !defined(R2_PF_KIND) || R2_PF_KIND == 3
R2_PF_DN_FAST(r2_pf_dn1_k2_mul1, 4u, trellis::BOOK_MUL1, false, (R2_PF_MX8 ? 0u : 1024u), 8u)
R2_PF_DN_FAST(r2_pf_dn1_k3_mul1, 6u, trellis::BOOK_MUL1, false, 1536u, 8u)
R2_PF_DN_FAST(r2_pf_dn1_k4_mul1, 8u, trellis::BOOK_MUL1, false, 2048u, 8u)
R2_PF_DN_FAST(r2_pf_dn1_k3_pmcgx, 6u, trellis::BOOK_PMCGX, false, 1536u, 8u)
R2_PF_DN_FAST(r2_pf_dn1_k4_pmcgx, 8u, trellis::BOOK_PMCGX, false, 2048u, 8u)
R2_PF_DN_GEN(r2_pf_dn1_gen, false, 8u)
#endif
#if !defined(R2_PF_KIND) || R2_PF_KIND == 4
R2_PF_DN_FAST(r2_pf_dn2_k2_mul1, 4u, trellis::BOOK_MUL1, true, (R2_PF_MX8 ? 0u : 1024u), 8u)
R2_PF_DN_FAST(r2_pf_dn2_k3_mul1, 6u, trellis::BOOK_MUL1, true, 1536u, 8u)
R2_PF_DN_FAST(r2_pf_dn2_k4_mul1, 8u, trellis::BOOK_MUL1, true, 2048u, 8u)
R2_PF_DN_FAST(r2_pf_dn2_k3_pmcgx, 6u, trellis::BOOK_PMCGX, true, 1536u, 8u)
R2_PF_DN_FAST(r2_pf_dn2_k4_pmcgx, 8u, trellis::BOOK_PMCGX, true, 2048u, 8u)
R2_PF_DN_GEN(r2_pf_dn2_gen, true, 8u)
#endif
#if R2_PF_MX8 && (!defined(R2_PF_KIND) || R2_PF_KIND == 6)
R2_PF_DN_FAST(r2_pf16_dn1_k2_mul1, 4u, trellis::BOOK_MUL1, false, 0u, 16u)
R2_PF_DN_FAST(r2_pf16_dn1_k3_mul1, 6u, trellis::BOOK_MUL1, false, 1536u, 16u)
R2_PF_DN_FAST(r2_pf16_dn1_k4_mul1, 8u, trellis::BOOK_MUL1, false, 2048u, 16u)
R2_PF_DN_FAST(r2_pf16_dn1_k3_pmcgx, 6u, trellis::BOOK_PMCGX, false, 1536u, 16u)
R2_PF_DN_FAST(r2_pf16_dn1_k4_pmcgx, 8u, trellis::BOOK_PMCGX, false, 2048u, 16u)
R2_PF_DN_GEN(r2_pf16_dn1_gen, false, 16u)
#endif
#undef R2_PF_DN_FAST
#undef R2_PF_DN_GEN

#elif !R2_PF_MX8
#define R2_PF_DN_K2(NAME, DUAL)                                                                    \
    extern "C" __global__ __launch_bounds__(R2_THREADS, R2_PF_DN_BLK) void NAME(R2_PF_DN_ARGS) {   \
        R2_PF_DN_PROLOGUE(DUAL, dk2, 2048u, 8u)                                                    \
        r2p_k2_dispatch<r2_pf_dn_run<DUAL, 8u>::at>(pt.ek, dbook, down_pre_f, down_w, down_sv,     \
                                                    signs_out, out, n, ffn, flags, pt, sm);        \
    }

#if !defined(R2_PF_KIND) || R2_PF_KIND == 3
R2_PF_DN_K2(r2_pf_dn1_k2, false)
#endif
#if !defined(R2_PF_KIND) || R2_PF_KIND == 4
R2_PF_DN_K2(r2_pf_dn2_k2, true)
#endif
#undef R2_PF_DN_K2
#endif

#undef R2_PF_DN_PROLOGUE
#endif

#endif
