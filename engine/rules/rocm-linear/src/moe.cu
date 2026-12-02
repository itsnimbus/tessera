// RDNA 3/3.5 HIP picked trellis MoE decode and prefill.

#include "moe.cuh"

using namespace tessera;

#if defined(TESSERA_HIP)

namespace {

constexpr u32 ROCM_GROUP_BUCKETS = 2048u;

// Applies output WHT128, `sv`, optional post-op, and stores float4.
template <bool TURNED>
TESSERA_FN void rocm_post_store(float v[4], const float sc[4], const float ex1[4],
                                const float* extra, float* out, u32 n, u32 post, float cap,
                                u32 row, u32 base) {
    if constexpr (TURNED) {
        trellis::wht128(v, trellis::INV_SQRT128);
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) v[i] *= sc[i];
        if (post == 1u) {
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) v[i] *= ex1[i];
        } else if (post == 2u) {
            float ex[4];
            trellis::load4(extra + u64(row) * n + base, ex);
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) v[i] = (v[i] / (1.0f + expf(-v[i]))) * ex[i];
        } else if (post == 3u) {
            float inv = 1.0f / cap;
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) v[i] = cap * tanhf(v[i] * inv);
        } else if (post == 4u) {
            float ex[4], inv = 1.0f / cap;
            trellis::load4(extra + u64(row) * n + base, ex);
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) {
                float half = (cap * tanhf(v[i] * inv)) * 0.5f;
                v[i] = (half + half * tanhf(0.5f * v[i])) * ex[i];
            }
        }
    }
    *reinterpret_cast<float4*>(out + u64(row) * n + base) = make_float4(v[0], v[1], v[2], v[3]);
}

// Output column, `sv` scales and post-op factors of one lane.
struct rocm_strip {
    u32 base;
    float sc[4];
    float ex1[4];
};

// Loads lane scales for column strip `ob` of expert `e`.
TESSERA_FN rocm_strip rocm_strip_load(const float* sv, const float* extra, u32 n, u32 post, u32 e,
                                      u32 ob, u32 lane) {
    rocm_strip s;
    s.base = (ob << 7u) + (lane << 2u);
    trellis::load4(sv + u64(e) * n + s.base, s.sc);
    if (post == 1u) trellis::load4(extra + s.base, s.ex1);
    return s;
}

// Stores one staged LDS row to output `row`.
template <bool TURNED>
TESSERA_FN void rocm_strip_put(const rocm_strip& s, const float* staged, const float* extra,
                               float* out, u32 n, u32 post, float cap, u32 row, u32 lane) {
    float v[4];
    trellis::load4(staged + (lane << 2u), v);
    rocm_post_store<TURNED>(v, s.sc, s.ex1, extra, out, n, post, cap, row, s.base);
}

// Up to R decode rows on one picked matrix.
template <u32 K, u32 BOOK, bool TURNED, u32 R>
TESSERA_FN void rocm_ptr_body(rocm_ptr_smem<R>& sm, const u32* row_ids, const float* x,
                              const u8* w, const u8* mat, const float* su, const float* sv,
                              const float* extra, float* out, u32 rows, u32 n, u32 k, u32 repeat,
                              u32 post, float cap, u32 e, u32 ob, u32 nr, u32 ks, u32 split) {
    const float* sur = TURNED ? (su + u64(e) * k) : nullptr;
    float acc0[R], acc1[R];
    rocm_ptr_acc<K, BOOK, TURNED, R>(sm, row_ids, x, w, mat, sur, n, k, repeat, ob, nr, ks, split,
                                     acc0, acc1);
    if (!TURNED || ks > 1u) {
        rocm_ptr_part<R>(out, row_ids, rows, n, ob, split, nr, acc0, acc1);
        return;
    }
    rocm_ptr_stage<R>(sm, nr, acc0, acc1);
    u32 j = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    if (j < nr) {
        rocm_strip s = rocm_strip_load(sv, extra, n, post, e, ob, lane);
        rocm_strip_put<true>(s, sm.out[j], extra, out, n, post, cap, rocm_ptr_row<R>(row_ids, j), lane);
    }
}

// Grouped-expert WMMA tile body reading packed f16 subtiles.
template <u32 K, u32 BOOK, u32 NT, bool TURNED>
TESSERA_FN void rocm_pf_body(rocm_pf_smem<NT>& sm, const u32* row_ids, const u16* pre, const u8* w,
                             const u8* mat, const float* sv, const float* extra, float* out, u32 n,
                             u32 k, u32 post, float cap, u32 e, u32 ob, u32 st, u32 total_sub,
                             u32 nr) {
    constexpr u32 PT = (NT > 1u) ? 2u : 1u, PR = PT * 16u;
    constexpr u32 PASSES = (NT + PT - 1u) / PT;
    u32 j = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    trellis::v8f acc[NT];
    rocm_pf_acc<K, BOOK, NT>(sm, pre, w, mat, n, k, ob, st, total_sub, nr, acc);
    rocm_strip s{(ob << 7u) + (lane << 2u), {}, {}};
    if constexpr (TURNED) s = rocm_strip_load(sv, extra, n, post, e, ob, lane);
#pragma unroll
    for (u32 q = 0u; q < PASSES; q++) {
        u32 r0 = q * PR;
        if (r0 >= nr) break;
        rocm_pf_stage<NT>(sm, acc, q);
        u32 end_r = (nr - r0 < PR) ? (nr - r0) : PR;
        for (u32 r = j; r < end_r; r += 8u) {
            rocm_strip_put<TURNED>(s, sm.out[r], extra, out, n, post, cap, row_ids[r0 + r], lane);
        }
    }
}

template <u32 BOOK, bool TURNED, u32 R>
__device__ __attribute__((noinline)) void rocm_ptr_bits(
    rocm_ptr_smem<R>& sm, const u32* row_ids, const float* x, const u8* w, const u8* mat,
    const float* su, const float* sv, const float* extra, float* out, u32 rows, u32 n, u32 k,
    u32 repeat, u32 post, float cap, u32 e, u32 ob, u32 nr, u32 ks, u32 split, u32 ek) {
    ROCM_BY_WIDTH(ek, rocm_ptr_body, BOOK, TURNED, sm, row_ids, x, w, mat, su, sv, extra, out, rows, n, k, repeat, post, cap, e, ob, nr, ks, split)
}

template <u32 BOOK, u32 NT, bool TURNED>
__device__ __attribute__((noinline)) void rocm_pf_bits(
    rocm_pf_smem<NT>& sm, const u32* row_ids, const u16* pre, const u8* w, const u8* mat,
    const float* sv, const float* extra, float* out, u32 n, u32 k, u32 post, float cap, u32 e,
    u32 ob, u32 st, u32 total_sub, u32 nr, u32 ek) {
    if (ek == 2u) rocm_pf_body<2u, BOOK, NT, TURNED>(sm, row_ids, pre, w, mat, sv, extra, out, n, k, post, cap, e, ob, st, total_sub, nr);
    else if (ek == 3u) rocm_pf_body<3u, BOOK, NT, TURNED>(sm, row_ids, pre, w, mat, sv, extra, out, n, k, post, cap, e, ob, st, total_sub, nr);
    else rocm_pf_body<4u, BOOK, NT, TURNED>(sm, row_ids, pre, w, mat, sv, extra, out, n, k, post, cap, e, ob, st, total_sub, nr);
}

// Encodes one E4M3-rounded f16 bit pattern to an E4M3 byte.
TESSERA_FN u32 rocm_f16_to_e4m3(u32 h) {
    u32 s = (h >> 8u) & 0x80u, mag = h & 0x7FFFu;
    if (__builtin_expect(mag >= 0x2400u, 1)) return s | (((mag >> 7u) - 0x40u) & 0x7Fu);
    float f = static_cast<float>(__builtin_bit_cast(_Float16, static_cast<u16>(mag)));
    return s | (static_cast<u32>(f * 512.0f + 0.5f) & 7u);
}

// Packs two E4M3-rounded f16 values into two E4M3 bytes.
TESSERA_FN u16 rocm_pack_e4m3x2(u32 h2) {
    return static_cast<u16>(rocm_f16_to_e4m3(h2 & 0xFFFFu) | (rocm_f16_to_e4m3(h2 >> 16u) << 8u));
}

// Expands two E4M3 bytes selected by `sel` into exact f16x2.
TESSERA_FN u32 rocm_e4m3x2_f16x2(u32 w, u32 sel) {
    u32 p = __builtin_amdgcn_perm(0u, w, sel);
    u32 h = ((p << 8u) & 0x80008000u) | ((p << 7u) & 0x3FFF3FFFu);
    trellis::f16x2 v = __builtin_bit_cast(trellis::f16x2, h) *
                       (trellis::f16x2){static_cast<_Float16>(256.0f), static_cast<_Float16>(256.0f)};
    return __builtin_bit_cast(u32, v);
}

// Unpacks 16 tile-packed E4M3 weights into one f16x16 fragment.
TESSERA_FN trellis::f16x16 rocm_unpack_e4m3(uint4 q) {
    u32 out[8] = {
        rocm_e4m3x2_f16x2(q.x, 0x04010400u), rocm_e4m3x2_f16x2(q.x, 0x04030402u),
        rocm_e4m3x2_f16x2(q.y, 0x04010400u), rocm_e4m3x2_f16x2(q.y, 0x04030402u),
        rocm_e4m3x2_f16x2(q.z, 0x04010400u), rocm_e4m3x2_f16x2(q.z, 0x04030402u),
        rocm_e4m3x2_f16x2(q.w, 0x04010400u), rocm_e4m3x2_f16x2(q.w, 0x04030402u),
    };
    return __builtin_bit_cast(trellis::f16x16, out);
}

struct alignas(16) rocm_dec_smem {
    u32 wtiles[2][2048];
    u16 tile[8][16][8];
};

// Decodes one expert's 128-col trellis strip into tile-packed E4M3.
template <u32 K>
TESSERA_FN void rocm_dec_e4m3_body(rocm_dec_smem& sm, const u8* w, const u8* mat, u8* dst, u32 n,
                                   u32 k, u32 e, u32 ob) {
    constexpr u32 TW = 8u * K;
    u32 tid = threadIdx.x, j = tid >> 5u, lane = tid & 31u, g = lane >> 2u, p = lane & 3u;
    rocm_walk wk = rocm_walk_init<K>(w, mat, n, k, ob);
    trellis::word_map wm = trellis::map_word<K>(lane);
    u8* dst_base = dst + (u64(e) * (n >> 7u) + ob) * u64(k >> 4u) * 2048u;
    u32 nw[8];
    if (wk.blk_per > 0u) {
        trellis::blk_load<K>(wk.gb, tid, wk.aligned, nw);
        trellis::blk_store<K>(nw, tid, sm.wtiles[0]);
        prim::block_sync();
    }
    for (u32 ib = 0u; ib < wk.blk_per; ib++) {
        u32 cur = ib & 1u, nxt = cur ^ 1u;
        if (ib + 1u < wk.blk_per) {
            wk.gb += wk.sG;
            trellis::blk_load<K>(wk.gb, tid, wk.aligned, nw);
        }
#pragma clang loop unroll(disable)
        for (u32 u = 0u; u < 8u; u++) {
            u32 raw = (K == 4u || lane < TW) ? sm.wtiles[cur][(u * 8u + j) * TW + lane] : 0u;
            u32 fa[4];
            trellis::decode_word<K, trellis::BOOK_PMCGX>(raw, wm, fa);
            sm.tile[j][g][p] = rocm_pack_e4m3x2(fa[0]);
            sm.tile[j][g + 8u][p] = rocm_pack_e4m3x2(fa[1]);
            sm.tile[j][g][p + 4u] = rocm_pack_e4m3x2(fa[2]);
            sm.tile[j][g + 8u][p + 4u] = rocm_pack_e4m3x2(fa[3]);
            asm volatile("" ::: "memory");
            if (lane < 16u) {
                uint4 q = *reinterpret_cast<const uint4*>(sm.tile[j][lane]);
                *reinterpret_cast<uint4*>(dst_base + u64(ib * 8u + u) * 2048u + u64(j) * 256u +
                                          lane * 16u) = q;
            }
        }
        if (ib + 1u < wk.blk_per) {
            trellis::blk_store<K>(nw, tid, sm.wtiles[nxt]);
            prim::block_sync();
        }
    }
}

struct alignas(16) rocm_pf_e4m3_smem {
    float out[32][128];
};

// Inner K-loop for 2-N-tile E4M3 WMMA prefill.
template <u32 NH, bool FULL>
TESSERA_FN void rocm_e4m3_kloop(const u8* wp, const _Float16* pre_p, u32 ibs, u64 ib_stride,
                                u32 my_rem, trellis::v8f (&acc0)[NH], trellis::v8f (&acc1)[NH]) {
    for (u32 ib = 0u; ib < ibs; ib++) {
#pragma clang loop unroll(disable)
        for (u32 u = 0u; u < 8u; u++) {
            const u8* wu = wp + u64(u) * 2048u;
            trellis::f16x16 wf0 = rocm_unpack_e4m3(*reinterpret_cast<const uint4*>(wu));
            trellis::f16x16 wf1 = rocm_unpack_e4m3(*reinterpret_cast<const uint4*>(wu + 256u));
            const _Float16* xp = pre_p + u * 256u;
#pragma unroll
            for (u32 ti = 0u; ti < NH; ti++) {
                if (FULL || ti < my_rem) {
                    trellis::f16x16 xh =
                        *reinterpret_cast<const trellis::f16x16*>(xp + u64(ti) * 2048u);
                    acc0[ti] = trellis::wmma_f16(acc0[ti], xh, wf0);
                    acc1[ti] = trellis::wmma_f16(acc1[ti], xh, wf1);
                }
            }
        }
        wp += 8u * 2048u;
        pre_p += ib_stride;
    }
}

// Grouped prefill WMMA body over tile-packed E4M3 weights.
template <u32 NT>
TESSERA_FN void rocm_pf_e4m3_body(rocm_pf_e4m3_smem& sm, const u32* row_ids, const u16* pre,
                                  const u8* w_e4m3, const float* sv, const float* extra, float* out,
                                  u32 n, u32 k, u32 post, float cap, u32 e, u32 ob, u32 st,
                                  u32 total_sub, u32 nr) {
    constexpr u32 NH = NT / 2u;
    u32 tid = threadIdx.x, j = tid >> 5u, lane = tid & 31u, ibs = k >> 7u;
    u32 wn = j & 3u, wm = j >> 2u, rem_t = (nr + 15u) >> 4u, my_base = wm * NH;
    u64 w_off = ((u64(e) * (n >> 7u) + ob) * (k >> 4u)) * 2048u + (lane & 15u) * 16u;
    u64 ib_stride = u64(total_sub) * 2048u;
    trellis::v8f acc0[NH], acc1[NH];
#pragma unroll
    for (u32 ti = 0u; ti < NH; ti++) {
        acc0[ti] = (trellis::v8f){0, 0, 0, 0, 0, 0, 0, 0};
        acc1[ti] = (trellis::v8f){0, 0, 0, 0, 0, 0, 0, 0};
    }
    if (my_base < rem_t) {
        u32 my_rem = rem_t - my_base;
        const u8* wp = w_e4m3 + w_off + u64(wn * 2u) * 256u;
        const _Float16* pre_p = reinterpret_cast<const _Float16*>(pre) +
                                u64(st + my_base) * 2048u + (lane & 15u) * 16u;
        if (my_rem >= NH) rocm_e4m3_kloop<NH, true>(wp, pre_p, ibs, ib_stride, my_rem, acc0, acc1);
        else rocm_e4m3_kloop<NH, false>(wp, pre_p, ibs, ib_stride, my_rem, acc0, acc1);
    }
    rocm_strip s = rocm_strip_load(sv, extra, n, post, e, ob, lane);
#pragma unroll
    for (u32 q = 0u; q < NH; q++) {
        u32 r0 = q * 16u;
        if (r0 >= nr) break;
        prim::block_sync();
        if (my_base + q < rem_t) {
            const trellis::v8f a0 = acc0[q], a1 = acc1[q];
#pragma unroll
            for (u32 el = 0u; el < 8u; el++) {
                u32 sr = wm * 16u + 2u * el + (lane >> 4u), sc0 = wn * 32u + (lane & 15u);
                sm.out[sr][sc0] = a0[el];
                sm.out[sr][sc0 + 16u] = a1[el];
            }
        }
        prim::block_sync();
#pragma unroll
        for (u32 r = j; r < 32u; r += 8u) {
            u32 rt = (r < 16u) ? (r0 + r) : ((NH + q) * 16u + (r - 16u));
            if (rt < nr) {
                rocm_strip_put<true>(s, sm.out[r], extra, out, n, post, cap, row_ids[rt], lane);
            }
        }
    }
}

}  // namespace

#define ROCM_DISPATCH_BOOK(CALL, BOOK_VAR, TURNED_VAR)                     \
    if (BOOK_VAR == trellis::BOOK_PMCGX) {                                 \
        if (TURNED_VAR) CALL(trellis::BOOK_PMCGX, true, post);             \
        else CALL(trellis::BOOK_PMCGX, false, 0u);                         \
    } else if (BOOK_VAR == trellis::BOOK_MUL1) {                           \
        if (TURNED_VAR) CALL(trellis::BOOK_MUL1, true, post);              \
        else CALL(trellis::BOOK_MUL1, false, 0u);                          \
    } else if (TURNED_VAR) {                                               \
        CALL(trellis::BOOK_MCG, true, post);                               \
    } else {                                                               \
        CALL(trellis::BOOK_MCG, false, 0u);                                \
    }

#define ROCM_MOE_THREADS 256
#define ROCM_MOE_RED_THREADS 32
#ifdef ROCM_MOE_WAVES
#define ROCM_MOE_BOUNDS \
    __launch_bounds__(ROCM_MOE_THREADS) __attribute__((amdgpu_waves_per_eu(ROCM_MOE_WAVES, 16)))
#else
#define ROCM_MOE_BOUNDS __launch_bounds__(ROCM_MOE_THREADS)
#endif
#ifdef ROCM_MOE_PREP_WAVES
#define ROCM_MOE_PREP_BOUNDS                                                                 \
    __launch_bounds__(ROCM_MOE_THREADS)                                                      \
        __attribute__((amdgpu_waves_per_eu(ROCM_MOE_PREP_WAVES, 16)))
#else
#define ROCM_MOE_PREP_BOUNDS __launch_bounds__(ROCM_MOE_THREADS)
#endif
#ifdef ROCM_MOE_RED_WAVES
#define ROCM_MOE_RED_BOUNDS                                                                  \
    __launch_bounds__(ROCM_MOE_RED_THREADS)                                                  \
        __attribute__((amdgpu_waves_per_eu(ROCM_MOE_RED_WAVES, 16)))
#else
#define ROCM_MOE_RED_BOUNDS __launch_bounds__(ROCM_MOE_RED_THREADS)
#endif
#define ROCM_MOE_AUX_BOUNDS __launch_bounds__(ROCM_MOE_THREADS)

// Rotated PMCGX picked experts, uniform or mixed width.
extern "C" __global__ ROCM_MOE_BOUNDS void rocm_pick_pmcgx_t(
    const float* x, const u8* w, const u32* ids, const float* su, const float* sv,
    const float* extra, float* out, u32 rows, u32 n, u32 k, u32 count, u32 repeat, u32 first,
    u32 bits, u32, u32, u32 post, float cap, u32 ks) {
    __shared__ rocm_ptr_smem<1u> sm;
    u32 ob, split, r, e, ek; const u8* mat;
    if (!rocm_pick_start(w, ids, out, rows, n, k, count, first, bits, ks, ob, split, r, e, ek, mat)) return;
    ROCM_BY_WIDTH(ek, rocm_ptr_body, trellis::BOOK_PMCGX, true, sm, nullptr, x, w, mat, su, sv, extra, out, rows, n, k, repeat, post, cap, e, ob, 1u, ks, split)
}

// Generic picked trellis experts for any width, book, rotation.
extern "C" __global__ ROCM_MOE_BOUNDS void rocm_pick_gen(
    const float* x, const u8* w, const u32* ids, const float* su, const float* sv,
    const float* extra, float* out, u32 rows, u32 n, u32 k, u32 count, u32 repeat, u32 first,
    u32 bits, u32 book, u32 turned, u32 post, float cap, u32 ks) {
    __shared__ rocm_ptr_smem<1u> sm;
    u32 ob, split, r, e, ek; const u8* mat;
    if (!rocm_pick_start(w, ids, out, rows, n, k, count, first, bits, ks, ob, split, r, e, ek, mat)) return;
#define CALL_PTR(B, T, P) rocm_ptr_bits<B, T>(sm, nullptr, x, w, mat, su, sv, extra, out, rows, n, k, repeat, P, cap, e, ob, 1u, ks, split, ek)
    ROCM_DISPATCH_BOOK(CALL_PTR, book, turned != 0u)
#undef CALL_PTR
}

// Grouped rotated PMCGX decode across up to eight rows.
extern "C" __global__ ROCM_MOE_BOUNDS void rocm_pick_grp_pmcgxt(
    const float* x, const u8* w, const u32* meta, const float* su, const float* sv,
    const float* extra, float* out, u32 rows, u32 n, u32 k, u32 count, u32 repeat, u32,
    u32 bits, u32, u32, u32 post, float cap, u32 ks) {
    __shared__ rocm_ptr_smem<8u> sm; __shared__ u32 row_ids[8];
    u32 ob, split, e, ek, nr, st; const u8* mat;
    if (!rocm_pf_start<8u>(w, meta, out, rows, n, k, count, bits, ks, row_ids, ob, split, e, ek, nr, st, mat)) return;
    ROCM_BY_WIDTH(ek, rocm_ptr_body, trellis::BOOK_PMCGX, true, sm, row_ids, x, w, mat, su, sv, extra, out, rows, n, k, repeat, post, cap, e, ob, nr, ks, split)
}

// Generic grouped decode sharing weights across up to eight rows.
extern "C" __global__ ROCM_MOE_BOUNDS void rocm_pick_grp_gen(
    const float* x, const u8* w, const u32* meta, const float* su, const float* sv,
    const float* extra, float* out, u32 rows, u32 n, u32 k, u32 count, u32 repeat, u32,
    u32 bits, u32 book, u32 turned, u32 post, float cap, u32 ks) {
    __shared__ rocm_ptr_smem<8u> sm; __shared__ u32 row_ids[8];
    u32 ob, split, e, ek, nr, st; const u8* mat;
    if (!rocm_pf_start<8u>(w, meta, out, rows, n, k, count, bits, ks, row_ids, ob, split, e, ek, nr, st, mat)) return;
#define CALL_GRP(B, T, P) rocm_ptr_bits<B, T>(sm, row_ids, x, w, mat, su, sv, extra, out, rows, n, k, repeat, P, cap, e, ob, nr, ks, split, ek)
    ROCM_DISPATCH_BOOK(CALL_GRP, book, turned != 0u)
#undef CALL_GRP
}

// Reduces split-K picked partials and applies rotated epilogue.
extern "C" __global__ ROCM_MOE_RED_BOUNDS void rocm_pick_reduce(
    const float* part, const u32* ids, const float* sv, const float* extra, float* out, u32 rows,
    u32 n, u32 count, u32 first, u32 ks, u32 turned, u32 post, float cap) {
    u32 ob = blockIdx.x, r = blockIdx.y, lane = threadIdx.x;
    if (ob >= (n >> 7u) || r >= rows) return;
    u32 base = (ob << 7u) + (lane << 2u), raw = ids[r];
    u64 off = u64(r) * n + base;
    if (raw < first || raw - first >= count) {
        *reinterpret_cast<float4*>(out + off) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }
    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    u64 stride = u64(rows) * n;
    for (u32 s = 0u; s < ks; s++) {
        float p[4];
        trellis::load4(part + u64(s) * stride + off, p);
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) v[i] += p[i];
    }
    if (turned != 0u) {
        float sc[4], ex1[4];
        trellis::load4(sv + u64(raw) * n + base, sc);
        if (post == 1u) trellis::load4(extra + base, ex1);
        rocm_post_store<true>(v, sc, ex1, extra, out, n, post, cap, r, base);
    } else {
        *reinterpret_cast<float4*>(out + off) = make_float4(v[0], v[1], v[2], v[3]);
    }
}

// Groups routed rows by expert into work tiles.
extern "C" __global__ ROCM_MOE_AUX_BOUNDS void rocm_pick_group(
    const u32* ids, u32* meta, u32 rows, u32 count, u32 first, u32 bm) {
    __shared__ u32 tg_counts[ROCM_GROUP_BUCKETS];
    __shared__ u32 tg_cursor[ROCM_GROUP_BUCKETS];
    u32 tid = threadIdx.x, buckets = count + 1u;
    for (u32 e = tid; e < buckets; e += 256u) tg_counts[e] = 0u;
    prim::block_sync();
    for (u32 r = tid; r < rows; r += 256u) {
        u32 raw = ids[r];
        u32 b = (raw >= first && raw - first < count) ? (raw - first) : count;
        __hip_atomic_fetch_add(&tg_counts[b], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
    }
    prim::block_sync();
    u32 max_tiles = rocm_max_tiles(rows, count, bm);
    u32* tiles = meta + 2u;
    u32* order = meta + 2u + 4u * max_tiles;
    if (tid == 0u) {
        u32 sum = 0u, nt = 0u, st = 0u;
        for (u32 b = 0u; b < buckets; b++) {
            u32 c = tg_counts[b];
            tg_cursor[b] = sum;
            for (u32 off = 0u; off < c; off += bm) {
                u32 nr = (c - off < bm) ? (c - off) : bm;
                tiles[4u * nt] = b; tiles[4u * nt + 1u] = sum + off;
                tiles[4u * nt + 2u] = nr; tiles[4u * nt + 3u] = st;
                if (b < count) st += (nr + 15u) >> 4u;
                nt++;
            }
            sum += c;
        }
        meta[0] = nt;
        meta[1] = st;
    }
    prim::block_sync();
    for (u32 r = tid; r < rows; r += 256u) {
        u32 raw = ids[r];
        u32 b = (raw >= first && raw - first < count) ? (raw - first) : count;
        order[__hip_atomic_fetch_add(&tg_cursor[b], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP)] = r;
    }
}

// Pre-rotates active 16-row subtiles into packed WMMA f16 layout.
extern "C" __global__ ROCM_MOE_PREP_BOUNDS void rocm_pick_prep(
    const float* x, const u32* meta, const float* su, u16* out, u32 rows, u32 k, u32 count,
    u32 repeat, u32 bm, u32 turned) {
    typedef _Float16 f16x4 __attribute__((ext_vector_type(4)));
    u32 tid = threadIdx.x, j = tid >> 5u, lane = tid & 31u;
    u32 ib = blockIdx.x, t = blockIdx.y, ibs = k >> 7u;
    if (ib >= ibs || t >= meta[0]) return;
    u32 total_sub = meta[1], e = meta[2u + 4u * t];
    if (e == count) return;
    u32 start = meta[3u + 4u * t], nr = meta[4u + 4u * t], st = meta[5u + 4u * t];
    const u32* order = meta + 2u + 4u * rocm_max_tiles(rows, count, bm);
    u32 k_off = (ib << 7u) + (lane << 2u);
    float su_v[4];
    if (turned != 0u) trellis::load4(su + u64(e) * k + k_off, su_v);
    __shared__ alignas(16) _Float16 sh[8][16][16];
    u32 u = lane >> 2u, kk = (lane & 3u) << 2u;
    u32 su_i = tid >> 5u, rem = tid & 31u, sr = rem >> 1u, half = (rem & 1u) << 3u;
    u32 rem_t = (nr + 15u) >> 4u;
    for (u32 ti = 0u; ti < rem_t; ti++) {
        u32 r0 = ti << 4u;
#pragma unroll
        for (u32 r = j; r < 16u; r += 8u) {
            float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (r0 + r < nr) {
                trellis::load4(x + u64(order[start + r0 + r] / repeat) * k + k_off, v);
                if (turned != 0u) {
#pragma unroll
                    for (u32 i = 0u; i < 4u; i++) v[i] *= su_v[i];
                    trellis::wht128(v, trellis::INV_SQRT128);
                }
            }
            *reinterpret_cast<f16x4*>(&sh[u][r ^ u][kk]) =
                (f16x4){static_cast<_Float16>(v[0]), static_cast<_Float16>(v[1]),
                        static_cast<_Float16>(v[2]), static_cast<_Float16>(v[3])};
        }
        prim::block_sync();
        uint4* dst = reinterpret_cast<uint4*>(out + (u64(ib) * total_sub + st + ti) * 2048u);
        dst[tid] = *reinterpret_cast<const uint4*>(&sh[su_i][sr ^ su_i][half]);
        if (ti + 1u < rem_t) prim::block_sync();
    }
}

#define ROCM_PF_PMCGX_DEF(NAME, NT)                                                            \
    extern "C" __global__ ROCM_MOE_BOUNDS void NAME(                                           \
        const u16* pre, const u8* w, const u32* meta, const float* sv, const float* extra,     \
        float* out, u32 rows, u32 n, u32 k, u32 count, u32 bits, u32, u32, u32 post,           \
        float cap) {                                                                           \
        __shared__ rocm_pf_smem<NT> sm; __shared__ u32 row_ids[16u * NT];                      \
        u32 ob, split, e, ek, nr, st; const u8* mat;                                           \
        if (!rocm_pf_start<16u * NT>(w, meta, out, rows, n, k, count, bits, 1u, row_ids, ob, split, e, ek, nr, st, mat)) return; \
        u32 tsub = meta[1];                                                                    \
        if (ek == 2u) rocm_pf_body<2u, trellis::BOOK_PMCGX, NT, true>(sm, row_ids, pre, w, mat, sv, extra, out, n, k, post, cap, e, ob, st, tsub, nr); \
        else if (ek == 3u) rocm_pf_body<3u, trellis::BOOK_PMCGX, NT, true>(sm, row_ids, pre, w, mat, sv, extra, out, n, k, post, cap, e, ob, st, tsub, nr); \
        else rocm_pf_body<4u, trellis::BOOK_PMCGX, NT, true>(sm, row_ids, pre, w, mat, sv, extra, out, n, k, post, cap, e, ob, st, tsub, nr); \
    }

#define ROCM_PF_GEN_DEF(NAME, NT)                                                              \
    extern "C" __global__ ROCM_MOE_BOUNDS void NAME(                                           \
        const u16* pre, const u8* w, const u32* meta, const float* sv, const float* extra,     \
        float* out, u32 rows, u32 n, u32 k, u32 count, u32 bits, u32 book, u32 turned,         \
        u32 post, float cap) {                                                                 \
        __shared__ rocm_pf_smem<NT> sm; __shared__ u32 row_ids[16u * NT];                      \
        u32 ob, split, e, ek, nr, st; const u8* mat;                                           \
        if (!rocm_pf_start<16u * NT>(w, meta, out, rows, n, k, count, bits, 1u, row_ids, ob, split, e, ek, nr, st, mat)) return; \
        u32 tsub = meta[1];                                                                    \
        ROCM_DISPATCH_BOOK(CALL_PF_##NT, book, turned != 0u)                                   \
    }

#define CALL_PF_1u(B, T, P) rocm_pf_bits<B, 1u, T>(sm, row_ids, pre, w, mat, sv, extra, out, n, k, P, cap, e, ob, st, tsub, nr, ek)
#define CALL_PF_2u(B, T, P) rocm_pf_bits<B, 2u, T>(sm, row_ids, pre, w, mat, sv, extra, out, n, k, P, cap, e, ob, st, tsub, nr, ek)
#define CALL_PF_4u(B, T, P) rocm_pf_bits<B, 4u, T>(sm, row_ids, pre, w, mat, sv, extra, out, n, k, P, cap, e, ob, st, tsub, nr, ek)
#define CALL_PF_8u(B, T, P) rocm_pf_bits<B, 8u, T>(sm, row_ids, pre, w, mat, sv, extra, out, n, k, P, cap, e, ob, st, tsub, nr, ek)
ROCM_PF_PMCGX_DEF(rocm_pick_pf16_pmcgx, 1u)
ROCM_PF_PMCGX_DEF(rocm_pick_pf32_pmcgx, 2u)
ROCM_PF_PMCGX_DEF(rocm_pick_pf64_pmcgx, 4u)
ROCM_PF_PMCGX_DEF(rocm_pick_pf128_pmcgx, 8u)
ROCM_PF_GEN_DEF(rocm_pick_pf16_gen, 1u)
ROCM_PF_GEN_DEF(rocm_pick_pf32_gen, 2u)
ROCM_PF_GEN_DEF(rocm_pick_pf64_gen, 4u)
ROCM_PF_GEN_DEF(rocm_pick_pf128_gen, 8u)
// Decodes PMCGX trellis experts into tile-packed E4M3 weights.
extern "C" __global__ ROCM_MOE_AUX_BOUNDS void rocm_decode_e4m3(
    const u8* w, u8* dst, u32 n, u32 k, u32 count, u32 bits) {
    __shared__ rocm_dec_smem sm;
    u32 ob = blockIdx.x, e = blockIdx.y;
    if (ob >= (n >> 7u) || e >= count) return;
    u32 ek;
    const u8* mat = rocm_picked_mat(w, n, k, bits, e, ek);
    if (ek == 2u) rocm_dec_e4m3_body<2u>(sm, w, mat, dst, n, k, e, ob);
    else if (ek == 3u) rocm_dec_e4m3_body<3u>(sm, w, mat, dst, n, k, e, ob);
    else rocm_dec_e4m3_body<4u>(sm, w, mat, dst, n, k, e, ob);
}

#define ROCM_PF_E4M3_DEF(NAME, NT)                                                             \
    extern "C" __global__ ROCM_MOE_BOUNDS void NAME(                                           \
        const u16* pre, const u8* w_e4m3, const u32* meta, const float* sv, const float* extra,\
        float* out, u32 rows, u32 n, u32 k, u32 count, u32, u32, u32, u32 post, float cap) {   \
        __shared__ rocm_pf_e4m3_smem sm; __shared__ u32 row_ids[16u * NT];                     \
        u32 ob, split, e, nr, st;                                                              \
        if (!rocm_pf_tile_init<16u * NT>(meta, out, rows, n, count, 1u, row_ids, ob, split, e, nr, st)) return; \
        if constexpr (NT == 8u) {                                                              \
            if (nr <= 64u) {                                                                   \
                rocm_pf_e4m3_body<4u>(sm, row_ids, pre, w_e4m3, sv, extra, out, n, k, post, cap, e, ob, st, meta[1], nr); \
                return;                                                                        \
            }                                                                                  \
        }                                                                                      \
        rocm_pf_e4m3_body<NT>(sm, row_ids, pre, w_e4m3, sv, extra, out, n, k, post, cap, e, ob, st, meta[1], nr); \
    }

ROCM_PF_E4M3_DEF(rocm_pick_pf64_e4m3, 4u)
ROCM_PF_E4M3_DEF(rocm_pick_pf128_e4m3, 8u)
#undef ROCM_PF_E4M3_DEF
#undef CALL_PF_1u
#undef CALL_PF_2u
#undef CALL_PF_4u
#undef CALL_PF_8u
#undef ROCM_PF_PMCGX_DEF
#undef ROCM_PF_GEN_DEF
#undef ROCM_DISPATCH_BOOK
#undef ROCM_BY_WIDTH
#undef ROCM_MOE_BOUNDS
#undef ROCM_MOE_PREP_BOUNDS
#undef ROCM_MOE_RED_BOUNDS
#undef ROCM_MOE_AUX_BOUNDS
#undef ROCM_MOE_THREADS
#undef ROCM_MOE_RED_THREADS

#endif
