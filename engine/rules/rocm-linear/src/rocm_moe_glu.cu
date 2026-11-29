// Fused ROCm RDNA 3/3.5 picked trellis gate+up+SwiGLU kernels.

#include <tessera/1/core>
#include <tessera/1/trellis>

using namespace tessera;

#if defined(TESSERA_HIP)

namespace {

struct glu_walk {
    const u8* gb;
    u64 sG;
    u32 blk_per;
    bool aligned;
};

struct glu_smem {
    union {
        struct {
            u32 wtiles[2][2048];
            _Float16 xs[2][128];
        } k;
        float out[128];
    };
};

struct glu_grp_smem {
    union {
        struct {
            u32 wtiles[2][2048];
            _Float16 xs[2][8][128];
        } k;
        float out[8][128];
    };
};

struct glu_pf_smem {
    union {
        struct {
            u32 wtiles[2][2048];
            u32 w_lds[8][128];
        } k;
        float out[32][128];
    };
};

TESSERA_FN u32 glu_max_tiles(u32 rows, u32 count, u32 bm) {
    u32 t = rows / bm + count + 1u;
    return (t < rows) ? t : rows;
}

TESSERA_FN const u8* glu_mat(const u8* w, u32 n, u32 k, u32 bits, u32 e, u32& ek) {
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

template <u32 K>
TESSERA_FN glu_walk glu_walk_init(const u8* w, const u8* mat, u32 n, u32 k, u32 ob) {
    bool in_side = (trellis::word(w, 8u) & trellis::SIDE_MASK) == trellis::INPUT_SIDE;
    u64 local = in_side ? (u64(ob) * 64u) : (u64(ob) * (k >> 1u));
    const u8* gb = mat + local * (32u * K);
    u64 sG = (in_side ? u64(n >> 1u) : 64ull) * u64(32u * K);
    return {gb, sG, k >> 7u, (reinterpret_cast<u64>(gb) & 15ull) == 0ull};
}

TESSERA_FN void glu_stage_x(const float xv[4], const float sc[4], _Float16* dst) {
    float v[4] = {xv[0] * sc[0], xv[1] * sc[1], xv[2] * sc[2], xv[3] * sc[3]};
    trellis::wht128(v, trellis::INV_SQRT128);
    dst[0] = static_cast<_Float16>(v[0]);
    dst[1] = static_cast<_Float16>(v[1]);
    dst[4] = static_cast<_Float16>(v[2]);
    dst[5] = static_cast<_Float16>(v[3]);
}

TESSERA_FN void glu_dot_f16(const u32 fa[4], const _Float16* xp, float& acc0, float& acc1) {
    trellis::f16x2 x0 = *reinterpret_cast<const trellis::f16x2*>(xp);
    trellis::f16x2 x1 = *reinterpret_cast<const trellis::f16x2*>(xp + 2u);
    acc0 = __builtin_amdgcn_fdot2(__builtin_bit_cast(trellis::f16x2, fa[0]), x0, acc0, false);
    acc0 = __builtin_amdgcn_fdot2(__builtin_bit_cast(trellis::f16x2, fa[2]), x1, acc0, false);
    acc1 = __builtin_amdgcn_fdot2(__builtin_bit_cast(trellis::f16x2, fa[1]), x0, acc1, false);
    acc1 = __builtin_amdgcn_fdot2(__builtin_bit_cast(trellis::f16x2, fa[3]), x1, acc1, false);
}

TESSERA_FN void glu_gate_act(float v[4], const float sv[4], u32 gpost, float gcap) {
    trellis::wht128(v, trellis::INV_SQRT128);
    if (gpost == 4u) {
        float inv = 1.0f / gcap;
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) {
            float g = v[i] * sv[i];
            float half = (gcap * tanhf(g * inv)) * 0.5f;
            v[i] = half + half * tanhf(0.5f * g);
        }
    } else {
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) {
            float g = v[i] * sv[i];
            v[i] = g / (1.0f + expf(-g));
        }
    }
}

TESSERA_FN void glu_up_store(float vu[4], const float vg[4], const float sv[4], u32 upost,
                             float ucap, float* out, u32 n, u32 row, u32 base) {
    trellis::wht128(vu, trellis::INV_SQRT128);
    if (upost == 3u) {
        float inv = 1.0f / ucap;
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) vu[i] = vg[i] * (ucap * tanhf((vu[i] * sv[i]) * inv));
    } else {
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) vu[i] = vg[i] * (vu[i] * sv[i]);
    }
    *reinterpret_cast<float4*>(out + u64(row) * n + base) = make_float4(vu[0], vu[1], vu[2], vu[3]);
}

template <u32 K>
TESSERA_FN void glu_row_accum(glu_smem& sm, const float* xr, const u8* w, const u8* mat,
                              const float* sur, u32 n, u32 k, u32 ob, u32 ks, u32 split,
                              float& acc0, float& acc1) {
    constexpr u32 TW = 8u * K;
    u32 tid = threadIdx.x, j = tid >> 5u, lane = tid & 31u, p = lane & 3u;
    glu_walk wk = glu_walk_init<K>(w, mat, n, k, ob);
    u32 b0 = (split * wk.blk_per) / ks, b1 = ((split + 1u) * wk.blk_per) / ks;
    wk.gb += u64(b0) * wk.sG;
    trellis::word_map wm = trellis::map_word<K>(lane);
    u32 put = ((lane >> 2u) << 4u) + ((lane & 1u) << 3u) + (lane & 2u);
    u32 nw[8];
    float xv[4], sc[4];
    if (b0 < b1) {
        trellis::blk_load<K>(wk.gb, tid, wk.aligned, nw);
        trellis::blk_store<K>(nw, tid, sm.k.wtiles[0]);
        if (j == 0u) {
            u32 col = (b0 << 7u) + (lane << 2u);
            trellis::load4(xr + col, xv);
            trellis::load4(sur + col, sc);
            glu_stage_x(xv, sc, &sm.k.xs[0][put]);
        }
        prim::block_sync();
    }
    acc0 = 0.0f;
    acc1 = 0.0f;
    for (u32 ib = b0; ib < b1; ib++) {
        u32 cur = (ib - b0) & 1u, nxt = cur ^ 1u;
        if (ib + 1u < b1) {
            wk.gb += wk.sG;
            trellis::blk_load<K>(wk.gb, tid, wk.aligned, nw);
            if (j == 0u) {
                u32 col = ((ib + 1u) << 7u) + (lane << 2u);
                trellis::load4(xr + col, xv);
                trellis::load4(sur + col, sc);
            }
        }
#pragma clang loop unroll(disable)
        for (u32 u = 0u; u < 8u; u++) {
            u32 raw = (K == 4u || lane < TW) ? sm.k.wtiles[cur][(u * 8u + j) * TW + lane] : 0u;
            u32 fa[4];
            trellis::decode_word<K, trellis::BOOK_PMCGX>(raw, wm, fa);
            glu_dot_f16(fa, &sm.k.xs[cur][u * 16u + (p << 2u)], acc0, acc1);
        }
        if (ib + 1u < b1) {
            trellis::blk_store<K>(nw, tid, sm.k.wtiles[nxt]);
            if (j == 0u) glu_stage_x(xv, sc, &sm.k.xs[nxt][put]);
            prim::block_sync();
        }
    }
    acc0 += trellis::shfl_xor_f32(acc0, 1u);
    acc0 += trellis::shfl_xor_f32(acc0, 2u);
    acc1 += trellis::shfl_xor_f32(acc1, 1u);
    acc1 += trellis::shfl_xor_f32(acc1, 2u);
}

TESSERA_FN void glu_row_pass(glu_smem& sm, const float* xr, const u8* w, const u8* mat,
                             const float* sur, u32 n, u32 k, u32 ob, u32 ks, u32 split, u32 ek,
                             float& acc0, float& acc1) {
    if (ek == 2u) glu_row_accum<2u>(sm, xr, w, mat, sur, n, k, ob, ks, split, acc0, acc1);
    else if (ek == 3u) glu_row_accum<3u>(sm, xr, w, mat, sur, n, k, ob, ks, split, acc0, acc1);
    else glu_row_accum<4u>(sm, xr, w, mat, sur, n, k, ob, ks, split, acc0, acc1);
}

template <u32 K, u32 NR>
TESSERA_FN void glu_grp_u_loop(const u32* wtile, const _Float16 (&xs)[8][128],
                               const trellis::word_map& wm, u32 j, u32 lane, u32 p, u32 nr,
                               float (&acc0)[8], float (&acc1)[8]) {
    constexpr u32 TW = 8u * K;
#pragma clang loop unroll(disable)
    for (u32 u = 0u; u < 8u; u++) {
        u32 raw = (K == 4u || lane < TW) ? wtile[(u * 8u + j) * TW + lane] : 0u;
        u32 fa[4];
        trellis::decode_word<K, trellis::BOOK_PMCGX>(raw, wm, fa);
        u32 xoff = u * 16u + (p << 2u);
#pragma unroll
        for (u32 ri = 0u; ri < NR; ri++) {
            if (NR == 1u || ri < nr) glu_dot_f16(fa, &xs[ri][xoff], acc0[ri], acc1[ri]);
        }
    }
}

template <u32 K>
TESSERA_FN void glu_grp_accum(glu_grp_smem& sm, const u32* row_ids, const float* x, const u8* w,
                              const u8* mat, const float* sur, u32 n, u32 k, u32 repeat, u32 ob,
                              u32 nr, u32 ks, u32 split, float (&acc0)[8], float (&acc1)[8]) {
    u32 tid = threadIdx.x, j = tid >> 5u, lane = tid & 31u, p = lane & 3u;
    glu_walk wk = glu_walk_init<K>(w, mat, n, k, ob);
    u32 b0 = (split * wk.blk_per) / ks, b1 = ((split + 1u) * wk.blk_per) / ks;
    wk.gb += u64(b0) * wk.sG;
    trellis::word_map wm = trellis::map_word<K>(lane);
    const float* xr = (j < nr) ? (x + u64(row_ids[j] / repeat) * k) : nullptr;
    u32 put = ((lane >> 2u) << 4u) + ((lane & 1u) << 3u) + (lane & 2u);
    u32 nw[8];
    float xv[4], sc[4];
    if (b0 < b1) {
        trellis::blk_load<K>(wk.gb, tid, wk.aligned, nw);
        trellis::blk_store<K>(nw, tid, sm.k.wtiles[0]);
        if (j < nr) {
            u32 col = (b0 << 7u) + (lane << 2u);
            trellis::load4(xr + col, xv);
            trellis::load4(sur + col, sc);
            glu_stage_x(xv, sc, &sm.k.xs[0][j][put]);
        }
        prim::block_sync();
    }
#pragma unroll
    for (u32 ri = 0u; ri < 8u; ri++) { acc0[ri] = 0.0f; acc1[ri] = 0.0f; }
    for (u32 ib = b0; ib < b1; ib++) {
        u32 cur = (ib - b0) & 1u, nxt = cur ^ 1u;
        if (ib + 1u < b1) {
            wk.gb += wk.sG;
            trellis::blk_load<K>(wk.gb, tid, wk.aligned, nw);
            if (j < nr) {
                u32 col = ((ib + 1u) << 7u) + (lane << 2u);
                trellis::load4(xr + col, xv);
                trellis::load4(sur + col, sc);
            }
        }
        if (nr == 1u) glu_grp_u_loop<K, 1u>(sm.k.wtiles[cur], sm.k.xs[cur], wm, j, lane, p, nr, acc0, acc1);
        else if (nr <= 4u) glu_grp_u_loop<K, 4u>(sm.k.wtiles[cur], sm.k.xs[cur], wm, j, lane, p, nr, acc0, acc1);
        else glu_grp_u_loop<K, 8u>(sm.k.wtiles[cur], sm.k.xs[cur], wm, j, lane, p, nr, acc0, acc1);
        if (ib + 1u < b1) {
            trellis::blk_store<K>(nw, tid, sm.k.wtiles[nxt]);
            if (j < nr) glu_stage_x(xv, sc, &sm.k.xs[nxt][j][put]);
            prim::block_sync();
        }
    }
#pragma unroll
    for (u32 ri = 0u; ri < 8u; ri++) {
        if (ri < nr) {
            acc0[ri] += trellis::shfl_xor_f32(acc0[ri], 1u);
            acc0[ri] += trellis::shfl_xor_f32(acc0[ri], 2u);
            acc1[ri] += trellis::shfl_xor_f32(acc1[ri], 1u);
            acc1[ri] += trellis::shfl_xor_f32(acc1[ri], 2u);
        }
    }
}

TESSERA_FN void glu_grp_pass(
    glu_grp_smem& sm, const u32* row_ids, const float* x, const u8* w, const u8* mat,
    const float* sur, float* part, u32 rows, u32 n, u32 k, u32 repeat, u32 ob, u32 nr, u32 ks,
    u32 split, u32 ek) {
    float acc0[8], acc1[8];
    if (ek == 2u) glu_grp_accum<2u>(sm, row_ids, x, w, mat, sur, n, k, repeat, ob, nr, ks, split, acc0, acc1);
    else if (ek == 3u) glu_grp_accum<3u>(sm, row_ids, x, w, mat, sur, n, k, repeat, ob, nr, ks, split, acc0, acc1);
    else glu_grp_accum<4u>(sm, row_ids, x, w, mat, sur, n, k, repeat, ob, nr, ks, split, acc0, acc1);
    u32 tid = threadIdx.x, j = tid >> 5u, lane = tid & 31u, p = lane & 3u;
    u32 lcol = (j << 4u) + (lane >> 2u);
    if (ks > 1u) {
        if (p == 0u) {
#pragma unroll
            for (u32 ri = 0u; ri < 8u; ri++) {
                if (ri < nr) {
                    float* dst = part + (u64(split) * rows + row_ids[ri]) * n + (ob << 7u);
                    dst[lcol] = acc0[ri];
                    dst[lcol + 8u] = acc1[ri];
                }
            }
        }
        return;
    }
    prim::block_sync();
    if (p == 0u) {
#pragma unroll
        for (u32 ri = 0u; ri < 8u; ri++) {
            if (ri < nr) { sm.out[ri][lcol] = acc0[ri]; sm.out[ri][lcol + 8u] = acc1[ri]; }
        }
    }
    prim::block_sync();
}

TESSERA_FN trellis::f16x16 glu_load_swizzled(const u32* base, u32 r, u32 rsw) {
    uint4 lo = *reinterpret_cast<const uint4*>(base + r * 8u + rsw);
    uint4 hi = *reinterpret_cast<const uint4*>(base + r * 8u + (rsw ^ 4u));
    u32 out[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    return __builtin_bit_cast(trellis::f16x16, out);
}

template <u32 K>
TESSERA_FN trellis::f16x16 glu_decode_wmma(u32 raw, const trellis::word_map& wm, u32 lane,
                                           u32* w_lds) {
    u32 fa[4];
    trellis::decode_word<K, trellis::BOOK_PMCGX>(raw, wm, fa);
    u32 g = lane >> 2u, p = lane & 3u, sw = g & 4u;
    w_lds[g * 8u + (p ^ sw)] = fa[0];
    w_lds[(g + 8u) * 8u + (p ^ sw)] = fa[1];
    w_lds[g * 8u + ((p + 4u) ^ sw)] = fa[2];
    w_lds[(g + 8u) * 8u + ((p + 4u) ^ sw)] = fa[3];
    asm volatile("" ::: "memory");
    u32 r = lane & 15u;
    return glu_load_swizzled(w_lds, r, r & 4u);
}

template <u32 K, u32 NT>
TESSERA_FN void glu_pf_accum(glu_pf_smem& sm, const u16* pre, const u8* w, const u8* mat, u32 n,
                             u32 k, u32 ob, u32 st, u32 total_sub, u32 nr,
                             trellis::v8f (&acc)[NT]) {
    constexpr u32 TW = 8u * K;
    u32 tid = threadIdx.x, j = tid >> 5u, lane = tid & 31u;
    glu_walk wk = glu_walk_init<K>(w, mat, n, k, ob);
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
            trellis::f16x16 wf = glu_decode_wmma<K>(raw, wm, lane, w_buf);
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

template <u32 NT>
TESSERA_FN void glu_pf_pass(
    glu_pf_smem& sm, const u16* pre, const u8* w, const u8* mat, u32 n, u32 k, u32 ob, u32 st,
    u32 total_sub, u32 nr, u32 ek) {
    trellis::v8f acc[NT];
    if (ek == 2u) glu_pf_accum<2u, NT>(sm, pre, w, mat, n, k, ob, st, total_sub, nr, acc);
    else if (ek == 3u) glu_pf_accum<3u, NT>(sm, pre, w, mat, n, k, ob, st, total_sub, nr, acc);
    else glu_pf_accum<4u, NT>(sm, pre, w, mat, n, k, ob, st, total_sub, nr, acc);
    u32 tid = threadIdx.x, j = tid >> 5u, lane = tid & 31u;
    prim::block_sync();
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        const trellis::v8f a = acc[ti];
#pragma unroll
        for (u32 el = 0u; el < 8u; el++) {
            sm.out[ti * 16u + 2u * el + (lane >> 4u)][j * 16u + (lane & 15u)] = a[el];
        }
    }
    prim::block_sync();
}

template <u32 BM>
TESSERA_FN bool glu_tile_init(const u32* meta, float* out, u32 rows, u32 n, u32 count, u32 ks,
                              u32 row_ids[BM], u32& ob, u32& split, u32& e, u32& nr, u32& st) {
    u32 tid = threadIdx.x, ob_ks = blockIdx.x, t = blockIdx.y;
    ob = ob_ks / ks;
    split = ob_ks - ob * ks;
    if (ob >= (n >> 7u) || t >= meta[0]) return false;
    e = meta[2u + 4u * t];
    u32 start = meta[3u + 4u * t];
    nr = meta[4u + 4u * t];
    st = meta[5u + 4u * t];
    const u32* order = meta + 2u + 4u * glu_max_tiles(rows, count, BM);
    if (e == count) {
        if (split == 0u) {
            u32 j = tid >> 5u, lane = tid & 31u, base = (ob << 7u) + (lane << 2u);
            for (u32 ri = j; ri < nr; ri += 8u) {
                u32 row = order[start + ri];
                *reinterpret_cast<float4*>(out + u64(row) * n + base) =
                    make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        return false;
    }
    for (u32 i = tid; i < nr; i += 256u) row_ids[i] = order[start + i];
    prim::block_sync();
    return true;
}

template <u32 NT>
TESSERA_FN void glu_pf_run(const u16* pre, const u8* wg, const u8* wu, const u32* meta,
                           const float* svg, const float* svu, float* out, u32 rows, u32 n, u32 k,
                           u32 count, u32 gbits, u32 ubits, u32 gpost, float gcap, u32 upost,
                           float ucap) {
    constexpr u32 BM = 16u * NT, RP = 2u * NT;
    __shared__ glu_pf_smem sm;
    __shared__ u32 row_ids[BM];
    u32 ob, split, e, nr, st;
    if (!glu_tile_init<BM>(meta, out, rows, n, count, 1u, row_ids, ob, split, e, nr, st)) return;
    u32 tsub = meta[1], tid = threadIdx.x, j = tid >> 5u, lane = tid & 31u;
    u32 base = (ob << 7u) + (lane << 2u);
    u64 pre_half = u64(k >> 7u) * u64(tsub) * 2048u;
    u32 ek_g, ek_u;
    const u8* mat_g = glu_mat(wg, n, k, gbits, e, ek_g);
    const u8* mat_u = glu_mat(wu, n, k, ubits, e, ek_u);

    float vg[RP][4];
#pragma clang loop unroll(disable)
    for (u32 pass = 0u; pass < 2u; pass++) {
        const u16* p_pre = (pass == 0u) ? pre : (pre + pre_half);
        const u8* p_w = (pass == 0u) ? wg : wu;
        const u8* p_mat = (pass == 0u) ? mat_g : mat_u;
        u32 p_ek = (pass == 0u) ? ek_g : ek_u;
        glu_pf_pass<NT>(sm, p_pre, p_w, p_mat, n, k, ob, st, tsub, nr, p_ek);
        float sv_v[4];
        trellis::load4(((pass == 0u) ? svg : svu) + u64(e) * n + base, sv_v);
#pragma unroll
        for (u32 ri = 0u; ri < RP; ri++) {
            u32 r = ri * 8u + j;
            if (r < nr) {
                if (pass == 0u) {
                    trellis::load4(&sm.out[r][lane << 2u], vg[ri]);
                    glu_gate_act(vg[ri], sv_v, gpost, gcap);
                } else {
                    float vu[4];
                    trellis::load4(&sm.out[r][lane << 2u], vu);
                    glu_up_store(vu, vg[ri], sv_v, upost, ucap, out, n, row_ids[r], base);
                }
            }
        }
        if (pass == 0u) prim::block_sync();
    }
}

}  // namespace

// Single-row fused rotated PMCGX gate+up+SwiGLU decode kernel.
extern "C" __global__ __launch_bounds__(256) void rocm_pick_glu_pmcgx_t(
    const float* x, const u8* wg, const u8* wu, const u32* ids, const float* sug, const float* svg,
    const float* suu, const float* svu, float* out, u32 rows, u32 n, u32 k, u32 count, u32 repeat,
    u32 first, u32 gbits, u32 ubits, u32 gpost, float gcap, u32 upost, float ucap, u32 ks) {
    __shared__ glu_smem sm;
    u32 ob_ks = blockIdx.x, r = blockIdx.y;
    u32 ob = ob_ks / ks, split = ob_ks - ob * ks;
    if (ob >= (n >> 7u) || r >= rows) return;
    u32 tid = threadIdx.x, j = tid >> 5u, lane = tid & 31u, p = lane & 3u;
    u32 raw_id = ids[r];
    if (raw_id < first || raw_id - first >= count) {
        if (ks == 1u && j == 0u) {
            u32 base = (ob << 7u) + (lane << 2u);
            *reinterpret_cast<float4*>(out + u64(r) * n + base) =
                make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        return;
    }
    u32 e = raw_id - first, ek_g, ek_u;
    const u8* mat_g = glu_mat(wg, n, k, gbits, e, ek_g);
    const u8* mat_u = glu_mat(wu, n, k, ubits, e, ek_u);
    const float* xr = x + u64(r / repeat) * k;
    float acc0, acc1;
    glu_row_pass(sm, xr, wg, mat_g, sug + u64(e) * k, n, k, ob, ks, split, ek_g, acc0, acc1);
    u32 lcol = (j << 4u) + (lane >> 2u);
    if (ks > 1u) {
        if (p == 0u) {
            float* dst = out + (u64(split) * rows + r) * n + (ob << 7u);
            dst[lcol] = acc0;
            dst[lcol + 8u] = acc1;
        }
        prim::block_sync();
        glu_row_pass(sm, xr, wu, mat_u, suu + u64(e) * k, n, k, ob, ks, split, ek_u, acc0, acc1);
        if (p == 0u) {
            float* dst = out + (u64(ks + split) * rows + r) * n + (ob << 7u);
            dst[lcol] = acc0;
            dst[lcol + 8u] = acc1;
        }
        return;
    }
    prim::block_sync();
    if (p == 0u) { sm.out[lcol] = acc0; sm.out[lcol + 8u] = acc1; }
    prim::block_sync();
    u32 base = (ob << 7u) + (lane << 2u);
    float vg[4];
    if (j == 0u) {
        float sv_g[4];
        trellis::load4(&sm.out[lane << 2u], vg);
        trellis::load4(svg + u64(e) * n + base, sv_g);
        glu_gate_act(vg, sv_g, gpost, gcap);
    }
    prim::block_sync();
    glu_row_pass(sm, xr, wu, mat_u, suu + u64(e) * k, n, k, ob, 1u, 0u, ek_u, acc0, acc1);
    prim::block_sync();
    if (p == 0u) { sm.out[lcol] = acc0; sm.out[lcol + 8u] = acc1; }
    prim::block_sync();
    if (j == 0u) {
        float vu[4], sv_u[4];
        trellis::load4(&sm.out[lane << 2u], vu);
        trellis::load4(svu + u64(e) * n + base, sv_u);
        glu_up_store(vu, vg, sv_u, upost, ucap, out, n, r, base);
    }
}

// Grouped rotated PMCGX gate+up+SwiGLU across up to eight rows.
extern "C" __global__ __launch_bounds__(256) void rocm_pick_glu_grp_pmcgx_t(
    const float* x, const u8* wg, const u8* wu, const u32* meta, const float* sug, const float* svg,
    const float* suu, const float* svu, float* out, u32 rows, u32 n, u32 k, u32 count, u32 repeat,
    u32, u32 gbits, u32 ubits, u32 gpost, float gcap, u32 upost, float ucap, u32 ks) {
    __shared__ glu_grp_smem sm;
    __shared__ u32 row_ids[8];
    u32 ob, split, e, nr, st;
    if (!glu_tile_init<8u>(meta, out, rows, n, count, ks, row_ids, ob, split, e, nr, st)) return;
    u32 tid = threadIdx.x, j = tid >> 5u, lane = tid & 31u;
    u32 ek_g, ek_u;
    const u8* mat_g = glu_mat(wg, n, k, gbits, e, ek_g);
    const u8* mat_u = glu_mat(wu, n, k, ubits, e, ek_u);
    u32 base = (ob << 7u) + (lane << 2u);
    float vg[4];
#pragma clang loop unroll(disable)
    for (u32 pass = 0u; pass < 2u; pass++) {
        const u8* p_w = (pass == 0u) ? wg : wu;
        const u8* p_mat = (pass == 0u) ? mat_g : mat_u;
        const float* p_su = ((pass == 0u) ? sug : suu) + u64(e) * k;
        u32 p_ek = (pass == 0u) ? ek_g : ek_u;
        float* p_part = (pass == 0u) ? out : (out + u64(ks) * rows * n);
        glu_grp_pass(sm, row_ids, x, p_w, p_mat, p_su, p_part, rows, n, k, repeat, ob, nr, ks,
                     split, p_ek);
        if (ks == 1u && j < nr) {
            float sv_v[4];
            trellis::load4(((pass == 0u) ? svg : svu) + u64(e) * n + base, sv_v);
            if (pass == 0u) {
                trellis::load4(&sm.out[j][lane << 2u], vg);
                glu_gate_act(vg, sv_v, gpost, gcap);
            } else {
                float vu[4];
                trellis::load4(&sm.out[j][lane << 2u], vu);
                glu_up_store(vu, vg, sv_v, upost, ucap, out, n, row_ids[j], base);
            }
        }
        if (pass == 0u) prim::block_sync();
    }
}

// Reduces split-K gate+up partials and applies SwiGLU epilogue.
extern "C" __global__ __launch_bounds__(32) void rocm_pick_glu_reduce(
    const float* part, const u32* ids, const float* svg, const float* svu, float* out, u32 rows,
    u32 n, u32 count, u32 first, u32 ks, u32 gpost, float gcap, u32 upost, float ucap) {
    u32 ob = blockIdx.x, r = blockIdx.y, lane = threadIdx.x;
    if (ob >= (n >> 7u) || r >= rows) return;
    u32 base = (ob << 7u) + (lane << 2u), raw = ids[r];
    u64 off = u64(r) * n + base;
    if (raw < first || raw - first >= count) {
        *reinterpret_cast<float4*>(out + off) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }
    u32 e = raw - first;
    float vg[4] = {0.0f, 0.0f, 0.0f, 0.0f}, vu[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    u64 stride = u64(rows) * n, half_off = u64(ks) * stride;
    for (u32 s = 0u; s < ks; s++) {
        float pg[4], pu[4];
        trellis::load4(part + u64(s) * stride + off, pg);
        trellis::load4(part + half_off + u64(s) * stride + off, pu);
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) { vg[i] += pg[i]; vu[i] += pu[i]; }
    }
    float sv_g[4], sv_u[4];
    trellis::load4(svg + u64(e) * n + base, sv_g);
    trellis::load4(svu + u64(e) * n + base, sv_u);
    glu_gate_act(vg, sv_g, gpost, gcap);
    glu_up_store(vu, vg, sv_u, upost, ucap, out, n, r, base);
}

// Pre-rotates active subtiles for gate and up together.
extern "C" __global__ __launch_bounds__(256) void rocm_pick_glu_prep(
    const float* x, const u32* meta, const float* sug, const float* suu, u16* out, u32 rows, u32 k,
    u32 count, u32 repeat, u32 bm) {
    typedef _Float16 f16x4 __attribute__((ext_vector_type(4)));
    u32 tid = threadIdx.x, j = tid >> 5u, lane = tid & 31u;
    u32 ib = blockIdx.x, t = blockIdx.y, ibs = k >> 7u;
    if (ib >= ibs || t >= meta[0]) return;
    u32 total_sub = meta[1], e = meta[2u + 4u * t];
    if (e == count) return;
    u32 start = meta[3u + 4u * t], nr = meta[4u + 4u * t], st = meta[5u + 4u * t];
    const u32* order = meta + 2u + 4u * glu_max_tiles(rows, count, bm);
    u32 k_off = (ib << 7u) + (lane << 2u);
    float sg[4], su[4];
    trellis::load4(sug + u64(e) * k + k_off, sg);
    trellis::load4(suu + u64(e) * k + k_off, su);
    __shared__ alignas(16) _Float16 sh_g[8][16][16];
    __shared__ alignas(16) _Float16 sh_u[8][16][16];
    u32 u = lane >> 2u, kk = (lane & 3u) << 2u;
    u32 su_i = tid >> 5u, rem = tid & 31u, sr = rem >> 1u, half = (rem & 1u) << 3u;
    u32 rem_t = (nr + 15u) >> 4u;
    u64 pre_half = u64(ibs) * u64(total_sub) * 2048u;
    for (u32 ti = 0u; ti < rem_t; ti++) {
        u32 r0 = ti << 4u;
#pragma unroll
        for (u32 r = j; r < 16u; r += 8u) {
            float vg[4] = {0.0f, 0.0f, 0.0f, 0.0f}, vu[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (r0 + r < nr) {
                float xv[4];
                trellis::load4(x + u64(order[start + r0 + r] / repeat) * k + k_off, xv);
#pragma unroll
                for (u32 i = 0u; i < 4u; i++) { vg[i] = xv[i] * sg[i]; vu[i] = xv[i] * su[i]; }
                trellis::wht128(vg, trellis::INV_SQRT128);
                trellis::wht128(vu, trellis::INV_SQRT128);
            }
            *reinterpret_cast<f16x4*>(&sh_g[u][r ^ u][kk]) =
                (f16x4){static_cast<_Float16>(vg[0]), static_cast<_Float16>(vg[1]),
                        static_cast<_Float16>(vg[2]), static_cast<_Float16>(vg[3])};
            *reinterpret_cast<f16x4*>(&sh_u[u][r ^ u][kk]) =
                (f16x4){static_cast<_Float16>(vu[0]), static_cast<_Float16>(vu[1]),
                        static_cast<_Float16>(vu[2]), static_cast<_Float16>(vu[3])};
        }
        prim::block_sync();
        u64 slot = (u64(ib) * total_sub + st + ti) * 2048u;
        reinterpret_cast<uint4*>(out + slot)[tid] =
            *reinterpret_cast<const uint4*>(&sh_g[su_i][sr ^ su_i][half]);
        reinterpret_cast<uint4*>(out + pre_half + slot)[tid] =
            *reinterpret_cast<const uint4*>(&sh_u[su_i][sr ^ su_i][half]);
        if (ti + 1u < rem_t) prim::block_sync();
    }
}

extern "C" __global__ __launch_bounds__(256) void rocm_pick_glu_pf16_pmcgx(
    const u16* pre, const u8* wg, const u8* wu, const u32* meta, const float* svg, const float* svu,
    float* out, u32 rows, u32 n, u32 k, u32 count, u32 gbits, u32 ubits, u32 gpost, float gcap,
    u32 upost, float ucap) {
    glu_pf_run<1u>(pre, wg, wu, meta, svg, svu, out, rows, n, k, count, gbits, ubits, gpost, gcap,
                   upost, ucap);
}

extern "C" __global__ __launch_bounds__(256) void rocm_pick_glu_pf32_pmcgx(
    const u16* pre, const u8* wg, const u8* wu, const u32* meta, const float* svg, const float* svu,
    float* out, u32 rows, u32 n, u32 k, u32 count, u32 gbits, u32 ubits, u32 gpost, float gcap,
    u32 upost, float ucap) {
    glu_pf_run<2u>(pre, wg, wu, meta, svg, svu, out, rows, n, k, count, gbits, ubits, gpost, gcap,
                   upost, ucap);
}

#endif
