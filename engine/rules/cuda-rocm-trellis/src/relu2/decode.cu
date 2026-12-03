#include <tessera/1/core>
#include <tessera/1/trellis>

#if defined(TESSERA_CUDA)

using namespace tessera;

#ifndef R2_THREADS
#define R2_THREADS 256
#endif
#ifndef R2_DEC_K2_BLK
#define R2_DEC_K2_BLK 4
#endif
#ifndef R2_DEC_K3_BLK
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1200
#define R2_DEC_K3_BLK 3
#else
#define R2_DEC_K3_BLK 4
#endif
#endif
#ifndef R2_DEC_GEN_BLK
#define R2_DEC_GEN_BLK 2
#endif
#ifndef R2_UP_BTAB
#define R2_UP_BTAB 2048u
#endif

namespace {
enum : u32 {
    R2_GROUPED = 1u << 0u, R2_X_BF16 = 1u << 1u, R2_HAS_SIGNS_IN = 1u << 2u,
    R2_SIGNS_IN_BF16 = 1u << 3u, R2_X_ROUND_BF16 = 1u << 4u, R2_UP_Y_BF16 = 1u << 5u,
    R2_RELU_BF16 = 1u << 6u, R2_INNER_BF16 = 1u << 7u, R2_BM4 = 1u << 8u,
    R2_HAS_SIGNS_OUT = 1u << 1u, R2_SIGNS_OUT_BF16 = 1u << 2u, R2_OUT_BF16 = 1u << 3u,
};
}  // namespace

static __device__ __forceinline__ void r2_load4(const void* p, u64 off, bool bf16, float v[4]) {
    if (bf16) trellis::load_e4(reinterpret_cast<const u16*>(p) + off, v);
    else trellis::load_e4(reinterpret_cast<const float*>(p) + off, v);
}

static __device__ __forceinline__ void r2_store4(void* p, u64 off, bool bf16, float4 v) {
    if (bf16) trellis::store_e4(reinterpret_cast<u16*>(p) + off, v);
    else trellis::store_e4(reinterpret_cast<float*>(p) + off, v);
}

static __device__ __forceinline__ float r2_act(float v, u32 flags) {
    if ((flags & R2_UP_Y_BF16) != 0u) v = prim::round_bf16(v);
    float r = (v > 0.0f) ? v : 0.0f;
    if ((flags & R2_RELU_BF16) != 0u) r = prim::round_bf16(r);
    float sq = r * r;
    if ((flags & R2_INNER_BF16) != 0u) sq = prim::round_bf16(sq);
    return sq;
}

static __device__ __forceinline__ const u8* r2_mat(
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

template <u32 K2, u32 BOOK>
static __device__ __forceinline__ trellis::word_map r2_dec_map(u32 lane) {
    if constexpr (BOOK == trellis::BOOK_PMCGX || BOOK == trellis::BOOK_PMUL1X_F16) {
        return trellis::map_word_pair<K2>(lane);
    } else {
        return trellis::map_word<K2 / 2u>(lane);
    }
}

template <u32 BOOK>
static __device__ __forceinline__ void r2_scale_acc(float acc[1][4]) {
    if constexpr (BOOK == trellis::BOOK_PMUL1X_F16) {
        constexpr float s = trellis::book_scale<BOOK>();
        acc[0][0] *= s; acc[0][1] *= s; acc[0][2] *= s; acc[0][3] *= s;
    }
}

template <template <u32, u32> class Run, class... A>
static __device__ void r2_dispatch(u32 k2, u32 book, A&&... a) {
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
static __device__ void r2_k2_dispatch(u32 k2, u32 book, A&&... a) {
    if (book != trellis::BOOK_PMUL1X_F16 && book != trellis::BOOK_PMCGX) {
        r2_dispatch<Run>(k2, book, static_cast<A&&>(a)...); return;
    }
    u32 hk = (k2 >= 3u && k2 <= 6u) ? k2 : 8u;
    switch ((book << 4u) | hk) {
        case (trellis::BOOK_PMUL1X_F16 << 4u) | 3u: Run<3u, trellis::BOOK_PMUL1X_F16>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_PMUL1X_F16 << 4u) | 4u: Run<4u, trellis::BOOK_PMUL1X_F16>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_PMUL1X_F16 << 4u) | 5u: Run<5u, trellis::BOOK_PMUL1X_F16>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_PMUL1X_F16 << 4u) | 6u: Run<6u, trellis::BOOK_PMUL1X_F16>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_PMUL1X_F16 << 4u) | 8u: Run<8u, trellis::BOOK_PMUL1X_F16>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_PMCGX << 4u) | 3u: Run<3u, trellis::BOOK_PMCGX>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_PMCGX << 4u) | 4u: Run<4u, trellis::BOOK_PMCGX>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_PMCGX << 4u) | 5u: Run<5u, trellis::BOOK_PMCGX>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_PMCGX << 4u) | 6u: Run<6u, trellis::BOOK_PMCGX>::run(static_cast<A&&>(a)...); break;
        default: Run<8u, trellis::BOOK_PMCGX>::run(static_cast<A&&>(a)...); break;
    }
}

static __device__ __forceinline__ u32 r2_bm(u32 flags) {
    return ((flags & R2_GROUPED) == 0u) ? 1u : (((flags & R2_BM4) != 0u) ? 4u : 8u);
}
static __device__ __forceinline__ u32 r2_btab_words(u32 flags) { return r2_bm(flags) << 6u; }
static __device__ __forceinline__ u32 r2_max_t(u32 total_rows, u32 count, u32 flags) {
    u32 sh = ((flags & R2_BM4) != 0u) ? 2u : 3u;
    return min(total_rows, (total_rows >> sh) + count + 1u);
}

struct r2_dec_slot { u32 b, raw, row0, nr, ek; const u8* mat; };

template <u32 WT_WORDS, u32 BTAB_W = 1024u>
union alignas(16) r2_dec_smem {
    struct { u32 btab[BTAB_W]; u32 wtiles[2][WT_WORDS]; } k;
    float out[2][8][128];
};

static __device__ __forceinline__ void r2_stage_acc_nosync(
    const float acc[1][4], u32 nr, u32 j, u32 lane, float out[8][128]) {
    u32 col = (j << 4u) + (lane >> 2u), r2 = (lane & 3u) << 1u;
    if (r2 < nr) { out[r2][col] = acc[0][0]; out[r2][col + 8u] = acc[0][2]; }
    if (r2 + 1u < nr) { out[r2 + 1u][col] = acc[0][1]; out[r2 + 1u][col + 8u] = acc[0][3]; }
}

static __device__ __forceinline__ void r2_stage_acc(
    const float acc[1][4], u32 nr, u32 j, u32 lane, float out[8][128]) {
    prim::block_sync(); r2_stage_acc_nosync(acc, nr, j, lane, out); prim::block_sync();
}

static __device__ __forceinline__ u64 r2_evict_pol() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u64 pol; asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol)); return pol;
#else
    return 0ull;
#endif
}

static __device__ __forceinline__ void r2_ld_k2_evict(
    const u8* p, bool aligned, u64 pol, u32 dst[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (aligned) {
        asm("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
            : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3]) : "l"(p), "l"(pol));
        return;
    }
#else
    (void)pol;
    if (aligned) {
        uint4 v = *reinterpret_cast<const uint4*>(p);
        dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w; return;
    }
#endif
    dst[0] = trellis::ld_nc_u32(p); dst[1] = trellis::ld_nc_u32(p + 4u);
    dst[2] = trellis::ld_nc_u32(p + 8u); dst[3] = trellis::ld_nc_u32(p + 12u);
}

static __device__ __forceinline__ void r2_st_k2_smem(const u32 reg[4], u32 tid, u32* smem) {
    reinterpret_cast<uint4*>(smem)[tid] = make_uint4(reg[0], reg[1], reg[2], reg[3]);
}

static __device__ __forceinline__ void r2_k2_mma1(
    const u32* wt, const u32* xb, u32 j, u32 u_stride, bool act,
    const trellis::word_map& wm, float acc[1][4]) {
#pragma unroll
    for (u32 u = 0u; u < 8u; u++) {
        u32 fa[4];
        trellis::decode_tile_k2<4u, trellis::BOOK_MUL1>(wt + (u * 8u + j) * 16u, wm, fa);
        uint2 b2 = act ? *reinterpret_cast<const uint2*>(xb + u * u_stride) : make_uint2(0u, 0u);
        u32 fb[2] = {b2.x, b2.y};
        trellis::mma_m16n8k16(acc[0], fa, fb);
    }
}

static __device__ __forceinline__ void r2_k2_mma2(
    const u32* wt0, const u32* wt1, const u32* xb, u32 j, u32 u_stride, bool act, bool has1,
    const trellis::word_map& wm, float acc0[1][4], float acc1[1][4]) {
#pragma unroll
    for (u32 u = 0u; u < 8u; u++) {
        uint2 b2 = act ? *reinterpret_cast<const uint2*>(xb + u * u_stride) : make_uint2(0u, 0u);
        u32 fb[2] = {b2.x, b2.y}, fa[4];
        trellis::decode_tile_k2<4u, trellis::BOOK_MUL1>(wt0 + (u * 8u + j) * 16u, wm, fa);
        trellis::mma_m16n8k16(acc0[0], fa, fb);
        if (has1) {
            trellis::decode_tile_k2<4u, trellis::BOOK_MUL1>(wt1 + (u * 8u + j) * 16u, wm, fa);
            trellis::mma_m16n8k16(acc1[0], fa, fb);
        }
    }
}

#define R2_DEC_EMIT_FAST(FAST, GEN, DUAL, K2_BW, K2, K3M, K4M, K3P, K4P, GN)                       \
    FAST(K2, 4u, trellis::BOOK_MUL1, DUAL, 1024u, K2_BW, R2_DEC_K2_BLK)                            \
    FAST(K3M, 6u, trellis::BOOK_MUL1, DUAL, 1536u, 1024u, R2_DEC_K3_BLK)                           \
    FAST(K4M, 8u, trellis::BOOK_MUL1, DUAL, 2048u, 1024u, R2_DEC_GEN_BLK)                          \
    FAST(K3P, 6u, trellis::BOOK_PMCGX, DUAL, 1536u, 1024u, R2_DEC_K3_BLK)                          \
    FAST(K4P, 8u, trellis::BOOK_PMCGX, DUAL, 2048u, 1024u, R2_DEC_GEN_BLK)                         \
    GEN(GN, DUAL)

#if !defined(R2_ONLY_KIND) || R2_ONLY_KIND == 1 || R2_ONLY_KIND == 4

template <bool DUAL>
static __device__ __forceinline__ bool r2_up_setup(
    const u32* meta, const u8* up_w, u32 total_rows, u32 hidden, u32 ffn, u32 count, u32 repeat,
    u32 first, u32 sk, u32 uk2, u32 flags, u32& c, bool& has1, u32& sk_idx, u32& slot,
    u32& rid_lane, r2_dec_slot& ds) {
    u32 chunks = ffn >> 7u;
    if constexpr (!DUAL) {
        sk_idx = blockIdx.x / chunks;
        if (sk_idx >= sk) return false;
        c = blockIdx.x - sk_idx * chunks; has1 = false;
    } else {
        (void)sk; sk_idx = 0u; c = blockIdx.x << 1u;
        if (c >= chunks) return false;
        has1 = (c + 1u) < chunks;
    }
    slot = blockIdx.y;
    u32 tid = threadIdx.x, lane = tid & 31u;
    rid_lane = 0u;
    if ((flags & R2_GROUPED) != 0u) {
        if (slot >= meta[0]) return false;
        u32 max_t = r2_max_t(total_rows, count, flags);
        const u32* td = meta + 1u + 3u * slot;
        u32 b = td[0], off = td[1], nr = td[2];
        if (b >= count || nr == 0u) return false;
        if (lane < nr) rid_lane = (meta + 1u + 3u * max_t + off)[lane] / repeat;
        ds.b = b; ds.raw = first + b; ds.row0 = off; ds.nr = nr;
        if (uk2 != 0u && c == 0u && sk_idx == 0u && tid == 0u && (slot == 0u || td[-3] != b)) {
            trellis::note_hit(up_w, b);
        }
    } else {
        if (slot >= total_rows) return false;
        u32 raw = meta[slot];
        if (raw < first || raw - first >= count) return false;
        u32 b = raw - first;
        ds.b = b; ds.raw = raw; ds.row0 = slot; ds.nr = 1u;
        if (uk2 != 0u && c == 0u && sk_idx == 0u && tid == 0u) trellis::note_hit(up_w, b);
    }
    ds.mat = r2_mat(up_w, ffn, hidden, uk2, ds.b, ds.ek);
    return true;
}

static __device__ __forceinline__ void r2_up_pack_tile(
    float uv[4], const float* up_sv, const float* down_su, u32 ffn, u32 flags, u32 c, u32 raw,
    u32 nr, u32 j, u32 lane, u32* sm_btab) {
    u32 bm = r2_bm(flags);
    float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (j < nr) {
        u32 base = (c << 7u) + (lane << 2u);
        trellis::wht128(uv, trellis::INV_SQRT128);
        float usv[4], dsu[4];
        trellis::load4(up_sv + u64(raw) * ffn + base, usv);
        trellis::load4(down_su + u64(raw) * ffn + base, dsu);
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) a[i] = r2_act(uv[i] * usv[i], flags) * dsu[i];
        trellis::wht128(a, trellis::INV_SQRT128);
    }
    if (j < bm) {
        u32 ks = lane >> 2u, q = lane & 3u, reg = q >> 1u, cl = (q & 1u) << 1u;
        u32* p = sm_btab + (ks * (bm << 3u) + (j << 3u) + (cl << 1u) + reg);
        p[0] = trellis::f32x2_to_f16x2(a[0], a[1]);
        p[2] = trellis::f32x2_to_f16x2(a[2], a[3]);
    }
}

static __device__ __forceinline__ void r2_up_pack(
    float uv[4], const float* up_sv, const float* down_su, u32* down_btab, u32 ffn, u32 flags,
    u32 c, u32 slot, u32 raw, u32 nr, u32 tid, u32 j, u32 lane, u32* sm_btab) {
    u32 chunks = ffn >> 7u, bwords = r2_btab_words(flags);
    r2_up_pack_tile(uv, up_sv, down_su, ffn, flags, c, raw, nr, j, lane, sm_btab);
    prim::block_sync();
    if (tid < (bwords >> 2u)) {
        u32* bdst = down_btab + (u64(slot) * chunks + c) * bwords;
        reinterpret_cast<uint4*>(bdst)[tid] = reinterpret_cast<const uint4*>(sm_btab)[tid];
    }
}

#if !defined(R2_ONLY_KIND) || R2_ONLY_KIND == 1
static __device__ __noinline__ void r2_up_reduce(
    const float* up_sv, const float* down_su, const float* mid_part, u32* down_btab,
    u32 total_rows, u32 ffn, u32 sk, u32 flags, u32 c, u32 slot, u32 raw, u32 row0, u32 nr,
    u32* sm_btab) {
    u32 tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u;
    float uv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (j < nr) {
        u64 u0 = ((u64(c) * total_rows + row0 + j) * sk) * 128u + (lane << 2u);
        for (u32 s = 0u; s < sk; s++) {
            float4 tu = trellis::ld_cg_f4(mid_part + u0 + u64(s) * 128u);
            uv[0] += tu.x; uv[1] += tu.y; uv[2] += tu.z; uv[3] += tu.w;
        }
    }
    r2_up_pack(uv, up_sv, down_su, down_btab, ffn, flags, c, slot, raw, nr, tid, j, lane, sm_btab);
}
#endif

static __device__ __forceinline__ void r2_up_apply_wht(
    float v[4], const float su4[4], const float sg4[4], u32 flags) {
    if ((flags & R2_HAS_SIGNS_IN) != 0u) {
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) {
            v[i] *= sg4[i];
            if ((flags & R2_X_ROUND_BF16) != 0u) v[i] = prim::round_bf16(v[i]);
        }
    }
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) v[i] *= su4[i];
    trellis::wht128(v, trellis::INV_SQRT128);
}

static __device__ __forceinline__ void r2_up_rot1(
    const void* x, const void* signs_in, const float* sur, u32 hidden, u32 flags, u32 xr0,
    u32 nr, u32 rid_lane, u32 c0, u32 j, u32 lane, u32* btab) {
    if (j >= nr) return;
    u32 col = (c0 << 7u) + (lane << 2u);
    float su4[4], sg4[4], v[4];
    trellis::load4(sur + col, su4);
    if ((flags & R2_HAS_SIGNS_IN) != 0u) {
        r2_load4(signs_in, col, (flags & R2_SIGNS_IN_BF16) != 0u, sg4);
    }
    u32 xr = ((flags & R2_GROUPED) != 0u) ? __shfl_sync(0xFFFFFFFFu, rid_lane, j) : xr0;
    r2_load4(x, u64(xr) * hidden + col, (flags & R2_X_BF16) != 0u, v);
    r2_up_apply_wht(v, su4, sg4, flags);
    trellis::store_bfrag(btab, j, lane, v);
}

static __device__ __forceinline__ void r2_up_rot_batch(
    const void* x, const void* signs_in, const float* sur, u32 hidden, u32 flags, u32 xr0,
    u32 nr, u32 bm, u32 bwords, u32 rid_lane, u32 blk0, u32 nb, u32 j, u32 lane, u32* sm_btab) {
    u32 wpb = (nb <= 1u) ? 8u : ((nb <= 2u) ? 4u : ((nb <= 4u) ? 2u : 1u));
    u32 kb = j / wpb, r_start = j - kb * wpb;
    if (kb >= nb || r_start >= nr) return;
    u32 col = ((blk0 + kb) << 7u) + (lane << 2u);
    float su4[4], sg4[4];
    trellis::load4(sur + col, su4);
    if ((flags & R2_HAS_SIGNS_IN) != 0u) {
        r2_load4(signs_in, col, (flags & R2_SIGNS_IN_BF16) != 0u, sg4);
    }
    u32 ks = lane >> 2u, q = lane & 3u, reg = q >> 1u, cl = (q & 1u) << 1u;
    u32* btab = sm_btab + kb * bwords + ks * (bm << 3u) + (cl << 1u) + reg;
    for (u32 r = r_start; r < nr; r += wpb) {
        float v[4];
        u32 xr = ((flags & R2_GROUPED) != 0u) ? __shfl_sync(0xFFFFFFFFu, rid_lane, r) : xr0;
        r2_load4(x, u64(xr) * hidden + col, (flags & R2_X_BF16) != 0u, v);
        r2_up_apply_wht(v, su4, sg4, flags);
        u32* p = btab + (r << 3u);
        p[0] = trellis::f32x2_to_f16x2(v[0], v[1]);
        p[2] = trellis::f32x2_to_f16x2(v[2], v[3]);
    }
}

template <u32 K2, u32 BOOK, bool DUAL, u32 WT_WORDS, u32 BTAB_W>
static __device__ __forceinline__ void r2_up_body(
    const void* x, const void* signs_in, const u8* up_w, const u8* mat, const float* up_su,
    const float* up_sv, const float* down_su, u32* down_btab, float* mid_part, u32* cnt,
    u32 total_rows, u32 hidden, u32 ffn, u32 repeat, u32 sk, u32 flags, u32 c, bool has1,
    u32 sk_idx, u32 slot, u32 raw, u32 row0, u32 nr, u32 rid_lane,
    r2_dec_smem<WT_WORDS, BTAB_W>& sm) {
    constexpr u32 TB = 16u * K2;
    u32 tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u, blk_per = hidden >> 7u;
    u32 xr0 = ((flags & R2_GROUPED) != 0u) ? 0u : (slot / repeat);
    bool input_side = (trellis::word(up_w, 8u) & trellis::SIDE_MASK) == trellis::INPUT_SIDE;
    u64 sG = (input_side ? u64(ffn >> 1u) : 64ull) * u64(TB);
    const float* sur = up_su + u64(raw) * hidden;
    trellis::word_map wm = r2_dec_map<K2, BOOK>(lane);

    if constexpr (!DUAL) {
        u32 k_start = (blk_per * sk_idx) / sk, k_end = (blk_per * (sk_idx + 1u)) / sk;
        float acc[1][4] = {};
        if (k_start < k_end) {
            u64 local = input_side ? (u64(c) * 64u) : (u64(c) * (hidden >> 1u));
            if constexpr (K2 == 4u && BOOK == trellis::BOOK_MUL1) {
                u32 sG32 = (input_side ? (ffn >> 1u) : 64u) * TB;
                u32 bm = r2_bm(flags), bwords = bm << 6u, u_stride = bm << 3u;
                u32 chunk = min(8u, BTAB_W / bwords), nw[4], wbuf = 0u;
                bool act = lane < (nr << 2u);
                u64 pol = r2_evict_pol();
                const u8* gb = mat + local * TB + u64(k_start) * sG32 + (tid << 4u);
                bool aligned = (reinterpret_cast<u64>(gb) & 15ull) == 0ull;
                r2_ld_k2_evict(gb, aligned, pol, nw);
                for (u32 c0 = k_start; c0 < k_end; c0 += chunk) {
                    u32 nb = min(chunk, k_end - c0);
                    if (c0 > k_start) prim::block_sync();
                    r2_up_rot_batch(x, signs_in, sur, hidden, flags, xr0, nr, bm, bwords, rid_lane,
                                    c0, nb, j, lane, sm.k.btab);
                    const u32* xb = sm.k.btab + (lane << 1u);
                    for (u32 g = 0u; g < nb; g++) {
                        r2_st_k2_smem(nw, tid, sm.k.wtiles[wbuf]);
                        prim::block_sync();
                        if (c0 + g + 1u < k_end) { gb += sG32; r2_ld_k2_evict(gb, aligned, pol, nw); }
                        r2_k2_mma1(sm.k.wtiles[wbuf], xb, j, u_stride, act, wm, acc);
                        xb += bwords; wbuf ^= 1u;
                    }
                }
            } else {
                const u8* gb = mat + local * TB + u64(k_start) * sG;
                bool aligned = (reinterpret_cast<u64>(gb) & 15ull) == 0ull;
                u32 nw[8], buf = 0u;
                trellis::blk_load_k2<K2, true>(gb, tid, aligned, nw);
                r2_up_rot1(x, signs_in, sur, hidden, flags, xr0, nr, rid_lane, k_start, j, lane,
                           sm.k.btab);
                for (u32 c0 = k_start; c0 < k_end; c0++) {
                    trellis::blk_store_k2<K2>(nw, tid, sm.k.wtiles[buf]);
                    prim::block_sync();
                    if (c0 + 1u < k_end) {
                        gb += sG; trellis::blk_load_k2<K2, true>(gb, tid, aligned, nw);
                        r2_up_rot1(x, signs_in, sur, hidden, flags, xr0, nr, rid_lane, c0 + 1u, j,
                                   lane, sm.k.btab + ((buf ^ 1u) << 9u));
                    }
                    trellis::blk_mma_k2<K2, BOOK, 1u>(sm.k.wtiles[buf],
                                                      sm.k.btab + (buf << 9u) + (lane << 1u), 512u,
                                                      j, wm, acc);
                    buf ^= 1u;
                }
                r2_scale_acc<BOOK>(acc);
            }
        }
        r2_stage_acc(acc, nr, j, lane, sm.out[0]);
        if (sk == 1u) {
            float uv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (j < nr) trellis::load4(&sm.out[0][j][lane << 2u], uv);
            prim::block_sync();
            r2_up_pack(uv, up_sv, down_su, down_btab, ffn, flags, c, slot, raw, nr, tid, j, lane,
                       sm.k.btab);
            return;
        }
        if (j < nr) {
            u64 mrow = (u64(c) * total_rows + row0 + j) * sk + sk_idx;
            float v[4]; trellis::load4(&sm.out[0][j][lane << 2u], v);
            *reinterpret_cast<float4*>(mid_part + mrow * 128u + (lane << 2u)) =
                make_float4(v[0], v[1], v[2], v[3]);
        }
        __threadfence(); prim::block_sync();
        if (tid == 0u) {
            u32 cidx = slot * (ffn >> 7u) + c;
            u32 last = (prim::fetch_add_gpu(cnt + cidx, 1u) + 1u == sk) ? 1u : 0u;
            if (last) prim::store_relaxed_gpu(cnt + cidx, 0u);
            sm.k.btab[0] = last;
        }
        prim::block_sync(); u32 last = sm.k.btab[0]; prim::block_sync();
        if (!last) return;
#if !defined(R2_ONLY_KIND) || R2_ONLY_KIND == 1
        r2_up_reduce(up_sv, down_su, mid_part, down_btab, total_rows, ffn, sk, flags, c, slot, raw,
                     row0, nr, sm.k.btab);
#endif
    } else {
        (void)mid_part; (void)cnt; (void)total_rows; (void)sk; (void)sk_idx; (void)row0;
        u32 c1 = c + 1u;
        float acc0[1][4] = {}, acc1[1][4] = {};
        if constexpr (K2 == 4u && BOOK == trellis::BOOK_MUL1) {
            if (blk_per > 0u) {
                u32 sG32 = (input_side ? (ffn >> 1u) : 64u) * TB;
                u32 dgb = (input_side ? 64u : (hidden >> 1u)) * TB;
                u32 bm = r2_bm(flags), bwords = bm << 6u, u_stride = bm << 3u;
                u32 chunk = min(8u, BTAB_W / bwords), nw0[4], nw1[4];
                bool act = lane < (nr << 2u);
                u64 pol = r2_evict_pol();
                u64 local0 = input_side ? (u64(c) * 64u) : (u64(c) * (hidden >> 1u));
                const u8* gb0 = mat + local0 * TB + (tid << 4u);
                bool aligned = (reinterpret_cast<u64>(gb0) & 15ull) == 0ull;
                r2_ld_k2_evict(gb0, aligned, pol, nw0);
                if (has1) r2_ld_k2_evict(gb0 + dgb, aligned, pol, nw1);
                for (u32 c0 = 0u; c0 < blk_per; c0 += chunk) {
                    u32 nb = min(chunk, blk_per - c0);
                    if (c0 > 0u) prim::block_sync();
                    r2_up_rot_batch(x, signs_in, sur, hidden, flags, xr0, nr, bm, bwords, rid_lane,
                                    c0, nb, j, lane, sm.k.btab);
                    const u32* xb = sm.k.btab + (lane << 1u);
                    for (u32 g = 0u; g < nb; g++) {
                        if (g > 0u) prim::block_sync();
                        r2_st_k2_smem(nw0, tid, sm.k.wtiles[0]);
                        if (has1) r2_st_k2_smem(nw1, tid, sm.k.wtiles[1]);
                        prim::block_sync();
                        if (c0 + g + 1u < blk_per) {
                            gb0 += sG32; r2_ld_k2_evict(gb0, aligned, pol, nw0);
                            if (has1) r2_ld_k2_evict(gb0 + dgb, aligned, pol, nw1);
                        }
                        r2_k2_mma2(sm.k.wtiles[0], sm.k.wtiles[1], xb, j, u_stride, act, has1, wm,
                                   acc0, acc1);
                        xb += bwords;
                    }
                }
            }
        } else {
            u64 local0 = input_side ? (u64(c) * 64u) : (u64(c) * (hidden >> 1u));
            u64 local1 = has1 ? (input_side ? (u64(c1) * 64u) : (u64(c1) * (hidden >> 1u))) : local0;
            const u8 *gb0 = mat + local0 * TB, *gb1 = mat + local1 * TB;
            bool aln0 = (reinterpret_cast<u64>(gb0) & 15ull) == 0ull;
            bool aln1 = has1 && ((reinterpret_cast<u64>(gb1) & 15ull) == 0ull);
            u32 nw[8], bbuf = 0u;
            trellis::blk_load_k2<K2, true>(gb0, tid, aln0, nw);
            r2_up_rot1(x, signs_in, sur, hidden, flags, xr0, nr, rid_lane, 0u, j, lane, sm.k.btab);
            for (u32 k = 0u; k < blk_per; k++) {
                trellis::blk_store_k2<K2>(nw, tid, sm.k.wtiles[0]);
                prim::block_sync();
                if (has1) { trellis::blk_load_k2<K2, true>(gb1, tid, aln1, nw); gb1 += sG; }
                else if (k + 1u < blk_per) { gb0 += sG; trellis::blk_load_k2<K2, true>(gb0, tid, aln0, nw); }
                const u32* xb = sm.k.btab + (bbuf << 9u) + (lane << 1u);
                trellis::blk_mma_k2<K2, BOOK, 1u>(sm.k.wtiles[0], xb, 512u, j, wm, acc0);
                if (has1) {
                    trellis::blk_store_k2<K2>(nw, tid, sm.k.wtiles[1]);
                    prim::block_sync();
                    if (k + 1u < blk_per) {
                        gb0 += sG; trellis::blk_load_k2<K2, true>(gb0, tid, aln0, nw);
                        r2_up_rot1(x, signs_in, sur, hidden, flags, xr0, nr, rid_lane, k + 1u, j,
                                   lane, sm.k.btab + ((bbuf ^ 1u) << 9u));
                    }
                    trellis::blk_mma_k2<K2, BOOK, 1u>(sm.k.wtiles[1], xb, 512u, j, wm, acc1);
                } else if (k + 1u < blk_per) {
                    r2_up_rot1(x, signs_in, sur, hidden, flags, xr0, nr, rid_lane, k + 1u, j, lane,
                               sm.k.btab + ((bbuf ^ 1u) << 9u));
                    prim::block_sync();
                }
                bbuf ^= 1u;
            }
            r2_scale_acc<BOOK>(acc0);
            if (has1) r2_scale_acc<BOOK>(acc1);
        }
        prim::block_sync();
        r2_stage_acc_nosync(acc0, nr, j, lane, sm.out[0]);
        if (has1) r2_stage_acc_nosync(acc1, nr, j, lane, sm.out[1]);
        prim::block_sync();
        float uv0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, uv1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (j < nr) {
            trellis::load4(&sm.out[0][j][lane << 2u], uv0);
            if (has1) trellis::load4(&sm.out[1][j][lane << 2u], uv1);
        }
        prim::block_sync();
        r2_up_pack_tile(uv0, up_sv, down_su, ffn, flags, c, raw, nr, j, lane, sm.k.btab);
        if (has1) r2_up_pack_tile(uv1, up_sv, down_su, ffn, flags, c1, raw, nr, j, lane, sm.k.btab + 512u);
        prim::block_sync();
        u32 chunks = ffn >> 7u, bwords = r2_btab_words(flags);
        if (tid < (bwords >> 2u)) {
            u32* bdst0 = down_btab + (u64(slot) * chunks + c) * bwords;
            reinterpret_cast<uint4*>(bdst0)[tid] = reinterpret_cast<const uint4*>(sm.k.btab)[tid];
            if (has1) {
                u32* bdst1 = down_btab + (u64(slot) * chunks + c1) * bwords;
                reinterpret_cast<uint4*>(bdst1)[tid] =
                    reinterpret_cast<const uint4*>(sm.k.btab + 512u)[tid];
            }
        }
    }
}

template <bool DUAL>
struct r2_dec_up_run {
    template <u32 K2, u32 BOOK>
    struct at {
        template <class... A>
        static __device__ __noinline__ void run(A&&... a) {
            r2_up_body<K2, BOOK, DUAL, 2048u, 1024u>(static_cast<A&&>(a)...);
        }
    };
};

#define R2_DEC_UP_ARGS                                                                             \
    const void* x, const u32* meta, const u8* up_w, const float* up_su, const float* up_sv,        \
    const float* down_su, const void* signs_in, u32* down_btab, float* mid_part, u32* cnt,         \
    u32 total_rows, u32 hidden, u32 ffn, u32 count, u32 repeat, u32 first, u32 sk, u32 uk2,        \
    u32 ubook, u32 flags

#define R2_DEC_UP_FAST(NAME, K2, BOOK, DUAL, WT_WORDS, BTAB_W, BLK)                                \
    extern "C" __global__ __launch_bounds__(R2_THREADS, BLK) void NAME(R2_DEC_UP_ARGS) {           \
        (void)uk2; (void)ubook;                                                                    \
        __shared__ r2_dec_smem<WT_WORDS, BTAB_W> sm;                                               \
        u32 c, sk_idx, slot, rid_lane; bool has1; r2_dec_slot ds;                                  \
        if (!r2_up_setup<DUAL>(meta, up_w, total_rows, hidden, ffn, count, repeat, first, sk, K2,  \
                               flags, c, has1, sk_idx, slot, rid_lane, ds)) return;                \
        r2_up_body<K2, BOOK, DUAL, WT_WORDS, BTAB_W>(                                              \
            x, signs_in, up_w, ds.mat, up_su, up_sv, down_su, down_btab, mid_part, cnt,            \
            total_rows, hidden, ffn, repeat, sk, flags, c, has1, sk_idx, slot, ds.raw, ds.row0,    \
            ds.nr, rid_lane, sm);                                                                  \
    }

#define R2_DEC_UP_DISP(NAME, DUAL, DISP)                                                           \
    extern "C" __global__ __launch_bounds__(R2_THREADS, R2_DEC_GEN_BLK) void NAME(R2_DEC_UP_ARGS) {\
        __shared__ r2_dec_smem<2048u, 1024u> sm;                                                   \
        u32 c, sk_idx, slot, rid_lane; bool has1; r2_dec_slot ds;                                  \
        if (!r2_up_setup<DUAL>(meta, up_w, total_rows, hidden, ffn, count, repeat, first, sk, uk2, \
                               flags, c, has1, sk_idx, slot, rid_lane, ds)) return;                \
        DISP<r2_dec_up_run<DUAL>::at>(ds.ek, ubook, x, signs_in, up_w, ds.mat, up_su, up_sv,       \
                                      down_su, down_btab, mid_part, cnt, total_rows, hidden, ffn,  \
                                      repeat, sk, flags, c, has1, sk_idx, slot, ds.raw, ds.row0,   \
                                      ds.nr, rid_lane, sm);                                        \
    }
#define R2_DEC_UP_GEN(NAME, DUAL) R2_DEC_UP_DISP(NAME, DUAL, r2_dispatch)
#define R2_DEC_UP_K2(NAME, DUAL) R2_DEC_UP_DISP(NAME, DUAL, r2_k2_dispatch)

#if !defined(R2_ONLY_K2_GEN)
#if !defined(R2_ONLY_KIND) || R2_ONLY_KIND == 1
R2_DEC_EMIT_FAST(R2_DEC_UP_FAST, R2_DEC_UP_GEN, false, R2_UP_BTAB, r2_dec_up_k2_mul1,
                 r2_dec_up_k3_mul1, r2_dec_up_k4_mul1, r2_dec_up_k3_pmcgx, r2_dec_up_k4_pmcgx,
                 r2_dec_up_gen)
#endif
#if !defined(R2_ONLY_KIND) || R2_ONLY_KIND == 4
R2_DEC_EMIT_FAST(R2_DEC_UP_FAST, R2_DEC_UP_GEN, true, 2048u, r2_dec_up2_k2_mul1,
                 r2_dec_up2_k3_mul1, r2_dec_up2_k4_mul1, r2_dec_up2_k3_pmcgx, r2_dec_up2_k4_pmcgx,
                 r2_dec_up2_gen)
#endif
#else
#if !defined(R2_ONLY_KIND) || R2_ONLY_KIND == 1
R2_DEC_UP_K2(r2_dec_up_k2_gen, false)
#endif
#if !defined(R2_ONLY_KIND) || R2_ONLY_KIND == 4
R2_DEC_UP_K2(r2_dec_up2_k2_gen, true)
#endif
#endif

#undef R2_DEC_UP_FAST
#undef R2_DEC_UP_DISP
#undef R2_DEC_UP_GEN
#undef R2_DEC_UP_K2
#endif

#if !defined(R2_ONLY_KIND) || R2_ONLY_KIND == 2 || R2_ONLY_KIND == 3

template <bool DUAL>
static __device__ __forceinline__ void r2_dn_zero(
    void* out, u32 rid, u32 out_dim, u32 ob0, bool has1, u32 lane, bool out_bf16) {
    float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    u64 rbase = u64(rid) * out_dim + (lane << 2u);
    r2_store4(out, rbase + (ob0 << 7u), out_bf16, z);
    if constexpr (DUAL) { if (has1) r2_store4(out, rbase + ((ob0 + 1u) << 7u), out_bf16, z); }
}

template <bool DUAL>
static __device__ __forceinline__ bool r2_dn_setup(
    const u32* meta, const u8* down_w, void* out, u32 total_rows, u32 out_dim, u32 ffn, u32 count,
    u32 first, u32 dk2, u32 flags, u32& ob0, bool& has1, u32& slot, r2_dec_slot& ds) {
    u32 n_ob = out_dim >> 7u;
    if constexpr (!DUAL) { ob0 = blockIdx.x; has1 = false; }
    else { ob0 = blockIdx.x << 1u; has1 = (ob0 + 1u) < n_ob; }
    if (ob0 >= n_ob) return false;
    slot = blockIdx.y;
    u32 tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u;
    bool out_bf16 = (flags & R2_OUT_BF16) != 0u;
    if ((flags & R2_GROUPED) != 0u) {
        if (slot >= meta[0]) return false;
        u32 max_t = r2_max_t(total_rows, count, flags);
        const u32* td = meta + 1u + 3u * slot;
        u32 b = td[0], off = td[1], nr = td[2];
        if (nr == 0u) return false;
        if (b >= count) {
            if (j < nr) r2_dn_zero<DUAL>(out, meta[1u + 3u * max_t + off + j], out_dim, ob0, has1, lane, out_bf16);
            return false;
        }
        ds.b = b; ds.raw = first + b; ds.row0 = off; ds.nr = nr;
        if (dk2 != 0u && ob0 == 0u && tid == 0u && (slot == 0u || td[-3] != b)) trellis::note_hit(down_w, b);
    } else {
        if (slot >= total_rows) return false;
        u32 raw = meta[slot];
        if (raw < first || raw - first >= count) {
            if (j == 0u) r2_dn_zero<DUAL>(out, slot, out_dim, ob0, has1, lane, out_bf16);
            return false;
        }
        u32 b = raw - first;
        ds.b = b; ds.raw = raw; ds.row0 = slot; ds.nr = 1u;
        if (dk2 != 0u && ob0 == 0u && tid == 0u) trellis::note_hit(down_w, b);
    }
    ds.mat = r2_mat(down_w, out_dim, ffn, dk2, ds.b, ds.ek);
    return true;
}

template <u32 K2, u32 BOOK>
static __device__ __forceinline__ void r2_dn_mma(
    const u32* wtiles, const u32* btab, u32 j, u32 lane, u32 bm,
    const trellis::word_map& wm, float acc[1][4]) {
    constexpr u32 TW = 4u * K2;
    bool act = lane < (bm << 2u);
    u32 u_stride = bm << 3u;
    const u32* xb = btab + (lane << 1u);
#pragma unroll
    for (u32 u = 0u; u < 8u; u++) {
        u32 fa[4];
        trellis::decode_tile_k2<K2, BOOK>(wtiles + (u * 8u + j) * TW, wm, fa);
        uint2 b2 = act ? *reinterpret_cast<const uint2*>(xb + u * u_stride) : make_uint2(0u, 0u);
        u32 fb[2] = {b2.x, b2.y};
        trellis::mma_m16n8k16(acc[0], fa, fb);
    }
}

static __device__ __forceinline__ void r2_dn_epi_row(
    const float sm_out[8][128], const float* down_sv, const void* signs_out, void* out, u32 out_dim,
    u32 flags, u32 rid, u32 ob, u32 raw, u32 j, u32 lane) {
    u32 base = (ob << 7u) + (lane << 2u);
    float v[4], sv[4];
    trellis::load4(&sm_out[j][lane << 2u], v);
    trellis::wht128(v, trellis::INV_SQRT128);
    trellis::load4(down_sv + u64(raw) * out_dim + base, sv);
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) v[i] *= sv[i];
    if ((flags & R2_HAS_SIGNS_OUT) != 0u) {
        float sg[4];
        r2_load4(signs_out, base, (flags & R2_SIGNS_OUT_BF16) != 0u, sg);
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) v[i] *= sg[i];
    }
    r2_store4(out, u64(rid) * out_dim + base, (flags & R2_OUT_BF16) != 0u,
              make_float4(v[0], v[1], v[2], v[3]));
}

static __device__ __forceinline__ u32 r2_dn_rid(
    const u32* meta, u32 total_rows, u32 count, u32 flags, u32 slot, u32 j) {
    if ((flags & R2_GROUPED) == 0u) return slot;
    return meta[1u + 3u * r2_max_t(total_rows, count, flags) + meta[2u + 3u * slot] + j];
}

template <u32 K2, u32 BOOK, bool DUAL, u32 WT_WORDS, u32 BTAB_W>
static __device__ __forceinline__ void r2_dn_body(
    const u32* down_btab, const u32* meta, const u8* down_w, const u8* mat, const float* down_sv,
    const void* signs_out, void* out, u32 total_rows, u32 out_dim, u32 ffn, u32 count, u32 flags,
    u32 ob0, bool has1, u32 slot, u32 raw, u32 nr, r2_dec_smem<WT_WORDS, BTAB_W>& sm) {
    constexpr u32 TB = 16u * K2;
    u32 tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u, chunks = ffn >> 7u;
    u32 bm = r2_bm(flags), bwords = bm << 6u;
    bool input_side = (trellis::word(down_w, 8u) & trellis::SIDE_MASK) == trellis::INPUT_SIDE;
    u64 sG = (input_side ? u64(out_dim >> 1u) : 64ull) * u64(TB);
    u64 local0 = input_side ? (u64(ob0) * 64u) : (u64(ob0) * (ffn >> 1u));
    const u8* base0 = mat + local0 * TB;
    trellis::word_map wm = r2_dec_map<K2, BOOK>(lane);
    const u32* bbase = down_btab + u64(slot) * chunks * bwords;

    if constexpr (!DUAL) {
        float acc[1][4] = {};
        if constexpr (K2 == 4u && BOOK == trellis::BOOK_MUL1) {
            if (chunks > 0u) {
                u32 sG32 = (input_side ? (out_dim >> 1u) : 64u) * TB, u_stride = bm << 3u;
                u32 chunk = min(chunks, BTAB_W / bwords), nw[4], wbuf = 0u;
                bool act = lane < (nr << 2u);
                u64 pol = r2_evict_pol();
                const u8* gb = base0 + (tid << 4u);
                bool aligned = (reinterpret_cast<u64>(gb) & 15ull) == 0ull;
                r2_ld_k2_evict(gb, aligned, pol, nw);
                for (u32 c0 = 0u; c0 < chunks; c0 += chunk) {
                    u32 nb = min(chunk, chunks - c0);
                    if (c0 > 0u) prim::block_sync();
                    u32 n_v4 = (nb * bwords) >> 2u;
                    const uint4* src = reinterpret_cast<const uint4*>(bbase + u64(c0) * bwords);
                    if (tid < n_v4) reinterpret_cast<uint4*>(sm.k.btab)[tid] = src[tid];
                    const u32* xb = sm.k.btab + (lane << 1u);
                    for (u32 g = 0u; g < nb; g++) {
                        r2_st_k2_smem(nw, tid, sm.k.wtiles[wbuf]);
                        prim::block_sync();
                        if (c0 + g + 1u < chunks) { gb += sG32; r2_ld_k2_evict(gb, aligned, pol, nw); }
                        r2_k2_mma1(sm.k.wtiles[wbuf], xb, j, u_stride, act, wm, acc);
                        xb += bwords; wbuf ^= 1u;
                    }
                }
            }
        } else {
            bool aln0 = (reinterpret_cast<u64>(base0) & 15ull) == 0ull;
            u32 n_v4 = bwords >> 2u, nw[8], buf = 0u;
            uint4 b4 = make_uint4(0u, 0u, 0u, 0u);
            trellis::blk_load_k2<K2, true>(base0, tid, aln0, nw);
            if (tid < n_v4) b4 = reinterpret_cast<const uint4*>(bbase)[tid];
            const u8* gb = base0;
            for (u32 c = 0u; c < chunks; c++) {
                trellis::blk_store_k2<K2>(nw, tid, sm.k.wtiles[buf]);
                if (tid < n_v4) reinterpret_cast<uint4*>(sm.k.btab + (buf << 9u))[tid] = b4;
                prim::block_sync();
                if (c + 1u < chunks) {
                    gb += sG; trellis::blk_load_k2<K2, true>(gb, tid, aln0, nw);
                    if (tid < n_v4) b4 = reinterpret_cast<const uint4*>(bbase + u64(c + 1u) * bwords)[tid];
                }
                r2_dn_mma<K2, BOOK>(sm.k.wtiles[buf], sm.k.btab + (buf << 9u), j, lane, bm, wm, acc);
                buf ^= 1u;
            }
            r2_scale_acc<BOOK>(acc);
        }
        r2_stage_acc(acc, nr, j, lane, sm.out[0]);
        if (j < nr) {
            u32 rid = r2_dn_rid(meta, total_rows, count, flags, slot, j);
            r2_dn_epi_row(sm.out[0], down_sv, signs_out, out, out_dim, flags, rid, ob0, raw, j, lane);
        }
    } else {
        u32 ob1 = ob0 + 1u;
        float acc0[1][4] = {}, acc1[1][4] = {};
        if constexpr (K2 == 4u && BOOK == trellis::BOOK_MUL1) {
            if (chunks > 0u) {
                u32 sG32 = (input_side ? (out_dim >> 1u) : 64u) * TB, u_stride = bm << 3u;
                u32 dgb = (input_side ? 64u : (ffn >> 1u)) * TB;
                u32 chunk = min(chunks, BTAB_W / bwords), nw0[4], nw1[4];
                bool act = lane < (nr << 2u);
                u64 pol = r2_evict_pol();
                const u8* gb0 = base0 + (tid << 4u);
                bool aligned = (reinterpret_cast<u64>(gb0) & 15ull) == 0ull;
                r2_ld_k2_evict(gb0, aligned, pol, nw0);
                if (has1) r2_ld_k2_evict(gb0 + dgb, aligned, pol, nw1);
                for (u32 c0 = 0u; c0 < chunks; c0 += chunk) {
                    u32 nb = min(chunk, chunks - c0);
                    if (c0 > 0u) prim::block_sync();
                    u32 n_v4 = (nb * bwords) >> 2u;
                    const uint4* src = reinterpret_cast<const uint4*>(bbase + u64(c0) * bwords);
                    uint4* dst = reinterpret_cast<uint4*>(sm.k.btab);
                    for (u32 i = tid; i < n_v4; i += 256u) dst[i] = src[i];
                    const u32* xb = sm.k.btab + (lane << 1u);
                    for (u32 g = 0u; g < nb; g++) {
                        if (g > 0u) prim::block_sync();
                        r2_st_k2_smem(nw0, tid, sm.k.wtiles[0]);
                        if (has1) r2_st_k2_smem(nw1, tid, sm.k.wtiles[1]);
                        prim::block_sync();
                        if (c0 + g + 1u < chunks) {
                            gb0 += sG32; r2_ld_k2_evict(gb0, aligned, pol, nw0);
                            if (has1) r2_ld_k2_evict(gb0 + dgb, aligned, pol, nw1);
                        }
                        r2_k2_mma2(sm.k.wtiles[0], sm.k.wtiles[1], xb, j, u_stride, act, has1, wm,
                                   acc0, acc1);
                        xb += bwords;
                    }
                }
            }
        } else {
            bool aln0 = (reinterpret_cast<u64>(base0) & 15ull) == 0ull;
            u32 n_v4 = bwords >> 2u, nw[8], bbuf = 0u;
            uint4 b4 = make_uint4(0u, 0u, 0u, 0u);
            trellis::blk_load_k2<K2, true>(base0, tid, aln0, nw);
            if (tid < n_v4) b4 = reinterpret_cast<const uint4*>(bbase)[tid];
            u64 local1 = has1 ? (input_side ? (u64(ob1) * 64u) : (u64(ob1) * (ffn >> 1u))) : local0;
            const u8 *gb0 = base0, *gb1 = mat + local1 * TB;
            bool aln1 = has1 && ((reinterpret_cast<u64>(gb1) & 15ull) == 0ull);
            for (u32 c = 0u; c < chunks; c++) {
                trellis::blk_store_k2<K2>(nw, tid, sm.k.wtiles[0]);
                if (tid < n_v4) reinterpret_cast<uint4*>(sm.k.btab + (bbuf << 9u))[tid] = b4;
                prim::block_sync();
                if (has1) { trellis::blk_load_k2<K2, true>(gb1, tid, aln1, nw); gb1 += sG; }
                else if (c + 1u < chunks) { gb0 += sG; trellis::blk_load_k2<K2, true>(gb0, tid, aln0, nw); }
                if (c + 1u < chunks && tid < n_v4) {
                    b4 = reinterpret_cast<const uint4*>(bbase + u64(c + 1u) * bwords)[tid];
                }
                r2_dn_mma<K2, BOOK>(sm.k.wtiles[0], sm.k.btab + (bbuf << 9u), j, lane, bm, wm, acc0);
                if (has1) {
                    trellis::blk_store_k2<K2>(nw, tid, sm.k.wtiles[1]);
                    prim::block_sync();
                    if (c + 1u < chunks) { gb0 += sG; trellis::blk_load_k2<K2, true>(gb0, tid, aln0, nw); }
                    r2_dn_mma<K2, BOOK>(sm.k.wtiles[1], sm.k.btab + (bbuf << 9u), j, lane, bm, wm, acc1);
                } else if (c + 1u < chunks) {
                    prim::block_sync();
                }
                bbuf ^= 1u;
            }
            r2_scale_acc<BOOK>(acc0);
            if (has1) r2_scale_acc<BOOK>(acc1);
        }
        prim::block_sync();
        r2_stage_acc_nosync(acc0, nr, j, lane, sm.out[0]);
        if (has1) r2_stage_acc_nosync(acc1, nr, j, lane, sm.out[1]);
        prim::block_sync();
        if (j < nr) {
            u32 rid = r2_dn_rid(meta, total_rows, count, flags, slot, j);
            r2_dn_epi_row(sm.out[0], down_sv, signs_out, out, out_dim, flags, rid, ob0, raw, j, lane);
            if (has1) {
                r2_dn_epi_row(sm.out[1], down_sv, signs_out, out, out_dim, flags, rid, ob1, raw, j, lane);
            }
        }
    }
}

template <bool DUAL>
struct r2_dec_dn_run {
    template <u32 K2, u32 BOOK>
    struct at {
        template <class... A>
        static __device__ __noinline__ void run(A&&... a) {
            r2_dn_body<K2, BOOK, DUAL, 2048u, 1024u>(static_cast<A&&>(a)...);
        }
    };
};

#define R2_DEC_DN_ARGS                                                                             \
    const u32* down_btab, const u32* meta, const u8* down_w, const float* down_sv,                 \
    const void* signs_out, void* out, u32 total_rows, u32 out_dim, u32 ffn, u32 count, u32 first,  \
    u32 dk2, u32 dbook, u32 flags

#define R2_DEC_DN_FAST(NAME, K2, BOOK, DUAL, WT_WORDS, BTAB_W, BLK)                                \
    extern "C" __global__ __launch_bounds__(R2_THREADS, BLK) void NAME(R2_DEC_DN_ARGS) {           \
        (void)dk2; (void)dbook;                                                                    \
        __shared__ r2_dec_smem<WT_WORDS, BTAB_W> sm;                                               \
        u32 ob0, slot; bool has1; r2_dec_slot ds;                                                  \
        if (!r2_dn_setup<DUAL>(meta, down_w, out, total_rows, out_dim, ffn, count, first, K2,      \
                               flags, ob0, has1, slot, ds)) return;                                \
        r2_dn_body<K2, BOOK, DUAL, WT_WORDS, BTAB_W>(down_btab, meta, down_w, ds.mat, down_sv,     \
                                                     signs_out, out, total_rows, out_dim, ffn,     \
                                                     count, flags, ob0, has1, slot, ds.raw, ds.nr, \
                                                     sm);                                          \
    }

#define R2_DEC_DN_DISP(NAME, DUAL, DISP)                                                           \
    extern "C" __global__ __launch_bounds__(R2_THREADS, R2_DEC_GEN_BLK) void NAME(R2_DEC_DN_ARGS) {\
        __shared__ r2_dec_smem<2048u, 1024u> sm;                                                   \
        u32 ob0, slot; bool has1; r2_dec_slot ds;                                                  \
        if (!r2_dn_setup<DUAL>(meta, down_w, out, total_rows, out_dim, ffn, count, first, dk2,     \
                               flags, ob0, has1, slot, ds)) return;                                \
        DISP<r2_dec_dn_run<DUAL>::at>(ds.ek, dbook, down_btab, meta, down_w, ds.mat, down_sv,      \
                                      signs_out, out, total_rows, out_dim, ffn, count, flags, ob0, \
                                      has1, slot, ds.raw, ds.nr, sm);                              \
    }
#define R2_DEC_DN_GEN(NAME, DUAL) R2_DEC_DN_DISP(NAME, DUAL, r2_dispatch)
#define R2_DEC_DN_K2(NAME, DUAL) R2_DEC_DN_DISP(NAME, DUAL, r2_k2_dispatch)

#if !defined(R2_ONLY_K2_GEN)
#if !defined(R2_ONLY_KIND) || R2_ONLY_KIND == 2
R2_DEC_EMIT_FAST(R2_DEC_DN_FAST, R2_DEC_DN_GEN, false, 1024u, r2_dec_dn1_k2_mul1,
                 r2_dec_dn1_k3_mul1, r2_dec_dn1_k4_mul1, r2_dec_dn1_k3_pmcgx, r2_dec_dn1_k4_pmcgx,
                 r2_dec_dn1_gen)
#endif
#if !defined(R2_ONLY_KIND) || R2_ONLY_KIND == 3
R2_DEC_EMIT_FAST(R2_DEC_DN_FAST, R2_DEC_DN_GEN, true, 2048u, r2_dec_dn2_k2_mul1,
                 r2_dec_dn2_k3_mul1, r2_dec_dn2_k4_mul1, r2_dec_dn2_k3_pmcgx, r2_dec_dn2_k4_pmcgx,
                 r2_dec_dn2_gen)
#endif
#else
#if !defined(R2_ONLY_KIND) || R2_ONLY_KIND == 2
R2_DEC_DN_K2(r2_dec_dn1_k2_gen, false)
#endif
#if !defined(R2_ONLY_KIND) || R2_ONLY_KIND == 3
R2_DEC_DN_K2(r2_dec_dn2_k2_gen, true)
#endif
#endif

#undef R2_DEC_DN_FAST
#undef R2_DEC_DN_DISP
#undef R2_DEC_DN_GEN
#undef R2_DEC_DN_K2
#endif

#undef R2_DEC_EMIT_FAST
#endif
