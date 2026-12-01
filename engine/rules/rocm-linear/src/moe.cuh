// Shared RDNA 3/3.5 picked trellis decode and prefill helpers.

#include <tessera/1/core>
#include <tessera/1/trellis>
#include "dot.cuh"

using namespace tessera;

#if defined(TESSERA_HIP)

namespace {

// Decode LDS: ping-pong weights and inputs, or output rows.
template <u32 R>
union alignas(16) rocm_ptr_smem {
    struct {
        u32 wtiles[2][2048];
        _Float16 xs[2][R][128];
    } k;
    float out[R][128];
};

// Tight upper bound on grouped work tiles.
TESSERA_FN u32 rocm_max_tiles(u32 rows, u32 count, u32 bm) {
    u32 cap = (rows / bm) + count + 1u;
    return (rows < cap) ? rows : cap;
}

// Grouped prefill LDS: ping-pong weights, scratch, or output block.
template <u32 NT>
union alignas(16) rocm_pf_smem {
    struct {
        u32 wtiles[2][2048];
        u32 w_lds[8][128];
    } k;
    float out[(NT > 1u ? 32u : 16u)][128];
};

struct rocm_walk {
    const u8* gb;
    u64 sG;
    u32 blk_per;
    bool aligned;
};

template <u32 K>
TESSERA_FN rocm_walk rocm_walk_init(const u8* w, const u8* mat, u32 n, u32 k, u32 ob) {
    bool in_side = (trellis::word(w, 8u) & trellis::SIDE_MASK) == trellis::INPUT_SIDE;
    u64 local = in_side ? (u64(ob) * 64u) : (u64(ob) * (k >> 1u));
    const u8* gb = mat + local * (32u * K);
    u64 sG = (in_side ? u64(n >> 1u) : 64ull) * u64(32u * K);
    return {gb, sG, k >> 7u, (reinterpret_cast<u64>(gb) & 15ull) == 0ull};
}

// Matrix `e` base pointer and code width.
TESSERA_FN const u8* rocm_picked_mat(const u8* w, u32 n, u32 k, u32 bits, u32 e, u32& ek) {
    if (bits == 0u) {
        const u8* meta = w + trellis::MIX_TABLE + u64(e) * trellis::MIX_ROW;
        ek = *reinterpret_cast<const u32*>(meta + 8u);
        return w + *reinterpret_cast<const u64*>(meta);
    }
    ek = bits;
    if (trellis::word(w, 8u) & trellis::PAGED) {
        return w + *reinterpret_cast<const u64*>(w + trellis::TABLE + u64(e) * 8u);
    }
    return w + trellis::HEAD + u64(e) * u64(k >> 4u) * u64(n >> 4u) * u64(32u * bits);
}

// Rotates four input lanes if turned and stages f16.
template <bool TURNED>
TESSERA_FN void rocm_stage_x(float v[4], const float sc[4], _Float16* dst) {
    if constexpr (TURNED) {
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) v[i] *= sc[i];
        trellis::wht128(v, trellis::INV_SQRT128);
    }
    dst[0] = static_cast<_Float16>(v[0]);
    dst[1] = static_cast<_Float16>(v[1]);
    dst[4] = static_cast<_Float16>(v[2]);
    dst[5] = static_cast<_Float16>(v[3]);
}

// Decodes one K-block for the first `NR` of `R` rows.
template <u32 K, u32 BOOK, u32 R, u32 NR>
TESSERA_FN void rocm_ptr_u_loop(const u32* wtile, const _Float16 (&xs)[R][128],
                                const trellis::word_map& wm, u32 j, u32 lane, u32 p, u32 nr,
                                float (&acc0)[R], float (&acc1)[R]) {
    constexpr u32 TW = 8u * K;
#pragma clang loop unroll(disable)
    for (u32 u = 0u; u < 8u; u++) {
        u32 raw = (K == 4u || lane < TW) ? wtile[(u * 8u + j) * TW + lane] : 0u;
        u32 fa[4];
        trellis::decode_word<K, BOOK>(raw, wm, fa);
        u32 xoff = u * 16u + (p << 2u);
#pragma unroll
        for (u32 ri = 0u; ri < NR; ri++) {
            if (NR == 1u || ri < nr) {
                const auto* xp = reinterpret_cast<const trellis::f16x2*>(&xs[ri][xoff]);
                dot_frag_f16(fa, xp, acc0[ri], acc1[ri]);
            }
        }
    }
}

// Row of decode slot `i`: block row or grouped row.
template <u32 R>
TESSERA_FN u32 rocm_ptr_row(const u32* row_ids, u32 i) {
    return (R == 1u) ? u32(blockIdx.y) : row_ids[i];
}

// Sums up to R decode rows over K split `split`.
template <u32 K, u32 BOOK, bool TURNED, u32 R>
TESSERA_FN void rocm_ptr_acc(rocm_ptr_smem<R>& sm, const u32* row_ids, const float* x, const u8* w,
                             const u8* mat, const float* sur, u32 n, u32 k, u32 repeat, u32 ob,
                             u32 nr, u32 ks, u32 split, float (&acc0)[R], float (&acc1)[R]) {
    u32 tid = threadIdx.x, j = tid >> 5u, lane = tid & 31u, p = lane & 3u;
    rocm_walk wk = rocm_walk_init<K>(w, mat, n, k, ob);
    u32 b0 = (split * wk.blk_per) / ks, b1 = ((split + 1u) * wk.blk_per) / ks;
    wk.gb += u64(b0) * wk.sG;
    trellis::word_map wm = trellis::map_word<K>(lane);
    const float* xr = (j < nr) ? (x + u64(rocm_ptr_row<R>(row_ids, j) / repeat) * k) : nullptr;
    u32 put = ((lane >> 2u) << 4u) + ((lane & 1u) << 3u) + (lane & 2u);
    u32 nw[8];
    float xv[4], sc[4];
    if (b0 < b1) {
        trellis::blk_load<K>(wk.gb, tid, wk.aligned, nw);
        trellis::blk_store<K>(nw, tid, sm.k.wtiles[0]);
        if (j < nr) {
            u32 col = (b0 << 7u) + (lane << 2u);
            trellis::load4(xr + col, xv);
            if constexpr (TURNED) trellis::load4(sur + col, sc);
            rocm_stage_x<TURNED>(xv, sc, &sm.k.xs[0][j][put]);
        }
        prim::block_sync();
    }
#pragma unroll
    for (u32 ri = 0u; ri < R; ri++) {
        acc0[ri] = 0.0f;
        acc1[ri] = 0.0f;
    }
    for (u32 ib = b0; ib < b1; ib++) {
        u32 cur = (ib - b0) & 1u, nxt = cur ^ 1u;
        if (ib + 1u < b1) {
            wk.gb += wk.sG;
            trellis::blk_load<K>(wk.gb, tid, wk.aligned, nw);
            if (j < nr) {
                u32 col = ((ib + 1u) << 7u) + (lane << 2u);
                trellis::load4(xr + col, xv);
                if constexpr (TURNED) trellis::load4(sur + col, sc);
            }
        }
        const u32* wt = sm.k.wtiles[cur];
        if constexpr (R == 1u) {
            rocm_ptr_u_loop<K, BOOK, R, 1u>(wt, sm.k.xs[cur], wm, j, lane, p, nr, acc0, acc1);
        } else {
            if (nr == 1u) {
                rocm_ptr_u_loop<K, BOOK, R, 1u>(wt, sm.k.xs[cur], wm, j, lane, p, nr, acc0, acc1);
            } else if (nr <= R / 2u) {
                rocm_ptr_u_loop<K, BOOK, R, R / 2u>(wt, sm.k.xs[cur], wm, j, lane, p, nr, acc0,
                                                    acc1);
            } else {
                rocm_ptr_u_loop<K, BOOK, R, R>(wt, sm.k.xs[cur], wm, j, lane, p, nr, acc0, acc1);
            }
        }
        if (ib + 1u < b1) {
            trellis::blk_store<K>(nw, tid, sm.k.wtiles[nxt]);
            if (j < nr) rocm_stage_x<TURNED>(xv, sc, &sm.k.xs[nxt][j][put]);
            prim::block_sync();
        }
    }
#pragma unroll
    for (u32 ri = 0u; ri < R; ri++) {
        if (ri < nr) {
            acc0[ri] += trellis::shfl_xor_f32(acc0[ri], 1u);
            acc0[ri] += trellis::shfl_xor_f32(acc0[ri], 2u);
            acc1[ri] += trellis::shfl_xor_f32(acc1[ri], 1u);
            acc1[ri] += trellis::shfl_xor_f32(acc1[ri], 2u);
        }
    }
}

// Writes split `split` partial sums of up to R rows.
template <u32 R>
TESSERA_FN void rocm_ptr_part(float* out, const u32* row_ids, u32 rows, u32 n, u32 ob, u32 split,
                              u32 nr, const float (&acc0)[R], const float (&acc1)[R]) {
    u32 lane = threadIdx.x & 31u, lcol = ((threadIdx.x >> 5u) << 4u) + (lane >> 2u);
    if ((lane & 3u) != 0u) return;
#pragma unroll
    for (u32 ri = 0u; ri < R; ri++) {
        if (ri < nr) {
            float* dst = out + (u64(split) * rows + rocm_ptr_row<R>(row_ids, ri)) * n + (ob << 7u);
            dst[lcol] = acc0[ri];
            dst[lcol + 8u] = acc1[ri];
        }
    }
}

// Stages the sums of up to R rows in `sm.out`.
template <u32 R>
TESSERA_FN void rocm_ptr_stage(rocm_ptr_smem<R>& sm, u32 nr, const float (&acc0)[R],
                               const float (&acc1)[R]) {
    u32 lane = threadIdx.x & 31u, lcol = ((threadIdx.x >> 5u) << 4u) + (lane >> 2u);
    prim::block_sync();
    if ((lane & 3u) == 0u) {
#pragma unroll
        for (u32 ri = 0u; ri < R; ri++) {
            if (ri < nr) {
                sm.out[ri][lcol] = acc0[ri];
                sm.out[ri][lcol + 8u] = acc1[ri];
            }
        }
    }
    prim::block_sync();
}

// Loads one XOR-swizzled 16x16 f16 WMMA fragment from LDS.
TESSERA_FN trellis::f16x16 rocm_load_swizzled(const u32* base, u32 r, u32 rsw) {
    uint4 lo = *reinterpret_cast<const uint4*>(base + r * 8u + rsw);
    uint4 hi = *reinterpret_cast<const uint4*>(base + r * 8u + (rsw ^ 4u));
    u32 out[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    return __builtin_bit_cast(trellis::f16x16, out);
}

// Decodes one 16x16 tile into an RDNA WMMA fragment.
template <u32 K, u32 BOOK>
TESSERA_FN trellis::f16x16 rocm_decode_wmma(u32 raw, const trellis::word_map& wm, u32 lane,
                                            u32* w_lds) {
    u32 fa[4];
    trellis::decode_word<K, BOOK>(raw, wm, fa);
    u32 g = lane >> 2u, p = lane & 3u, sw = g & 4u;
    w_lds[g * 8u + (p ^ sw)] = fa[0];
    w_lds[(g + 8u) * 8u + (p ^ sw)] = fa[1];
    w_lds[g * 8u + ((p + 4u) ^ sw)] = fa[2];
    w_lds[(g + 8u) * 8u + ((p + 4u) ^ sw)] = fa[3];
    asm volatile("" ::: "memory");
    u32 r = lane & 15u;
    return rocm_load_swizzled(w_lds, r, r & 4u);
}

// Sums the grouped-expert WMMA tiles of packed f16 subtiles.
template <u32 K, u32 BOOK, u32 NT>
TESSERA_FN void rocm_pf_acc(rocm_pf_smem<NT>& sm, const u16* pre, const u8* w, const u8* mat, u32 n,
                            u32 k, u32 ob, u32 st, u32 total_sub, u32 nr,
                            trellis::v8f (&acc)[NT]) {
    constexpr u32 TW = 8u * K;
    u32 tid = threadIdx.x, j = tid >> 5u, lane = tid & 31u;
    rocm_walk wk = rocm_walk_init<K>(w, mat, n, k, ob);
    u32 nw[8];
    if (wk.blk_per > 0u) {
        trellis::blk_load<K>(wk.gb, tid, wk.aligned, nw);
        trellis::blk_store<K>(nw, tid, sm.k.wtiles[0]);
        prim::block_sync();
    }
    trellis::word_map wm = trellis::map_word<K>(lane);
    u32 rem_t = (nr + 15u) >> 4u;
    bool full_m = rem_t >= NT;
    u64 ib_stride = u64(total_sub) * 2048u;
    const _Float16* pre_p =
        reinterpret_cast<const _Float16*>(pre) + u64(st) * 2048u + (lane & 15u) * 16u;
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) acc[ti] = (trellis::v8f){0, 0, 0, 0, 0, 0, 0, 0};

    u32* w_buf = sm.k.w_lds[j];
    for (u32 ib = 0u; ib < wk.blk_per; ib++) {
        u32 cur = ib & 1u;
        if (ib + 1u < wk.blk_per) {
            wk.gb += wk.sG;
            trellis::blk_load<K>(wk.gb, tid, wk.aligned, nw);
        }
#pragma clang loop unroll(disable)
        for (u32 u = 0u; u < 8u; u++) {
            u32 raw = (K == 4u || lane < TW) ? sm.k.wtiles[cur][(u * 8u + j) * TW + lane] : 0u;
            trellis::f16x16 wf = rocm_decode_wmma<K, BOOK>(raw, wm, lane, w_buf);
            const _Float16* xp = pre_p + u * 256u;
#pragma unroll
            for (u32 ti = 0u; ti < NT; ti++) {
                if (full_m || ti < rem_t) {
                    trellis::f16x16 xh =
                        *reinterpret_cast<const trellis::f16x16*>(xp + u64(ti) * 2048u);
                    acc[ti] = trellis::wmma_f16(acc[ti], xh, wf);
                }
            }
        }
        pre_p += ib_stride;
        if (ib + 1u < wk.blk_per) {
            trellis::blk_store<K>(nw, tid, sm.k.wtiles[cur ^ 1u]);
            prim::block_sync();
        }
    }
}

// Stages the WMMA tiles of output pass `q` in `sm.out`.
template <u32 NT>
TESSERA_FN void rocm_pf_stage(rocm_pf_smem<NT>& sm, const trellis::v8f (&acc)[NT], u32 q) {
    constexpr u32 PT = (NT > 1u) ? 2u : 1u;
    u32 j = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    prim::block_sync();
#pragma unroll
    for (u32 ti = 0u; ti < PT; ti++) {
        const trellis::v8f a = acc[q * PT + ti];
#pragma unroll
        for (u32 el = 0u; el < 8u; el++) {
            sm.out[ti * 16u + 2u * el + (lane >> 4u)][j * 16u + (lane & 15u)] = a[el];
        }
    }
    prim::block_sync();
}

// Calls FN for trellis width EK.
#define ROCM_BY_WIDTH(EK, FN, BOOK, TURNED, ...)            \
    if (EK == 2u) FN<2u, BOOK, TURNED>(__VA_ARGS__);        \
    else if (EK == 3u) FN<3u, BOOK, TURNED>(__VA_ARGS__);   \
    else FN<4u, BOOK, TURNED>(__VA_ARGS__);

// Resolves expert matrix and zeros off-rank output rows.
TESSERA_FN bool rocm_pick_start(const u8* w, const u32* ids, float* out, u32 rows, u32 n, u32 k,
                                u32 count, u32 first, u32 bits, u32 ks, u32& ob, u32& split, u32& r,
                                u32& e, u32& ek, const u8*& mat) {
    u32 bx = blockIdx.x;
    ob = (ks > 1u) ? (bx / ks) : bx;
    split = (ks > 1u) ? (bx - ob * ks) : 0u;
    r = blockIdx.y;
    if (ob >= (n >> 7u) || r >= rows) return false;
    u32 tid = threadIdx.x, raw = ids[r];
    if (raw < first || raw - first >= count) {
        if (ks == 1u && tid < 128u) out[u64(r) * n + (ob << 7u) + tid] = 0.0f;
        return false;
    }
    e = raw - first;
    if (bits != 0u && tid == 0u && ob == 0u && split == 0u) trellis::note_hit(w, e);
    mat = rocm_picked_mat(w, n, k, bits, e, ek);
    e = raw;
    return true;
}

// Loads grouped work tile header and zeros off-rank rows.
template <u32 BM>
TESSERA_FN bool rocm_pf_tile_init(const u32* meta, float* out, u32 rows, u32 n, u32 count, u32 ks,
                                  u32* row_ids, u32& ob, u32& split, u32& e, u32& nr, u32& st) {
    u32 bx = blockIdx.x;
    ob = (ks > 1u) ? (bx / ks) : bx;
    split = (ks > 1u) ? (bx - ob * ks) : 0u;
    u32 t = blockIdx.y;
    if (ob >= (n >> 7u) || t >= meta[0]) return false;
    u32 tid = threadIdx.x, b = meta[2u + 4u * t], start = meta[3u + 4u * t];
    nr = meta[4u + 4u * t];
    st = meta[5u + 4u * t];
    const u32* order = meta + 2u + 4u * rocm_max_tiles(rows, count, BM);
    if (b == count) {
        if (ks == 1u) {
            for (u32 i = 0u; i < nr; i++) {
                if (tid < 128u) out[u64(order[start + i]) * n + (ob << 7u) + tid] = 0.0f;
            }
        }
        return false;
    }
    if (tid < nr) row_ids[tid] = order[start + tid];
    prim::block_sync();
    e = b;
    return true;
}

// Loads one grouped work tile and resolves its trellis matrix.
template <u32 BM>
TESSERA_FN bool rocm_pf_start(const u8* w, const u32* meta, float* out, u32 rows, u32 n, u32 k,
                              u32 count, u32 bits, u32 ks, u32* row_ids, u32& ob, u32& split,
                              u32& e, u32& ek, u32& nr, u32& st, const u8*& mat) {
    if (!rocm_pf_tile_init<BM>(meta, out, rows, n, count, ks, row_ids, ob, split, e, nr, st)) {
        return false;
    }
    if (bits != 0u && threadIdx.x == 0u && ob == 0u && split == 0u) trellis::note_hit(w, e);
    mat = rocm_picked_mat(w, n, k, bits, e, ek);
    return true;
}

}  // namespace

#endif
