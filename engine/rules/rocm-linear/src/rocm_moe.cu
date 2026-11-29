// RDNA 3/3.5 HIP picked trellis MoE decode and prefill.

#include <tessera/1/core>
#include <tessera/1/trellis>

using namespace tessera;

#if defined(TESSERA_HIP)

namespace {

constexpr u32 ROCM_GROUP_BUCKETS = 2048u;

// Ping-pong weight tiles and rotated inputs, or output block.
union alignas(16) rocm_ptr_smem {
    struct {
        u32 wtiles[2][2048];
        float xs[2][128];
    } k;
    float out[128];
};

// Grouped decode LDS: ping-pong weights and inputs, or output rows.
union alignas(16) rocm_ptr_grp_smem {
    struct {
        u32 wtiles[2][2048];
        float xs[2][4][128];
    } k;
    float out[4][128];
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

// Unpacks four f16x2 weight pairs into two float4 halves.
TESSERA_FN void rocm_unpack_tile(const u32 fa[4], float f0[4], float f1[4]) {
    trellis::f16x2 w0 = __builtin_bit_cast(trellis::f16x2, fa[0]);
    trellis::f16x2 w2 = __builtin_bit_cast(trellis::f16x2, fa[2]);
    trellis::f16x2 w1 = __builtin_bit_cast(trellis::f16x2, fa[1]);
    trellis::f16x2 w3 = __builtin_bit_cast(trellis::f16x2, fa[3]);
    f0[0] = static_cast<float>(w0[0]); f0[1] = static_cast<float>(w0[1]);
    f0[2] = static_cast<float>(w2[0]); f0[3] = static_cast<float>(w2[1]);
    f1[0] = static_cast<float>(w1[0]); f1[1] = static_cast<float>(w1[1]);
    f1[2] = static_cast<float>(w3[0]); f1[3] = static_cast<float>(w3[1]);
}

// Accumulates two unpacked float4 weight rows against four inputs.
TESSERA_FN void rocm_dot_f32(const float f0[4], const float f1[4], float4 xv, float& acc0,
                             float& acc1) {
    acc0 = fmaf(f0[0], xv.x, acc0); acc0 = fmaf(f0[1], xv.y, acc0);
    acc0 = fmaf(f0[2], xv.z, acc0); acc0 = fmaf(f0[3], xv.w, acc0);
    acc1 = fmaf(f1[0], xv.x, acc1); acc1 = fmaf(f1[1], xv.y, acc1);
    acc1 = fmaf(f1[2], xv.z, acc1); acc1 = fmaf(f1[3], xv.w, acc1);
}

// Rotates four input lanes if turned and stages into LDS.
template <bool TURNED>
TESSERA_FN void rocm_stage_x(float v[4], const float sc[4], float* dst) {
    if constexpr (TURNED) {
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) v[i] *= sc[i];
        trellis::wht128(v, trellis::INV_SQRT128);
    }
    dst[0] = v[0]; dst[1] = v[1]; dst[4] = v[2]; dst[5] = v[3];
}

// Reduces lane partials and writes optional rotated epilogue.
template <bool TURNED>
TESSERA_FN void rocm_ptr_finish(rocm_ptr_smem& sm, float acc0, float acc1, const float* sv,
                                const float* extra, float* out, u32 rows, u32 n, u32 post,
                                float cap, u32 e, u32 ob, u32 r, u32 ks, u32 split, u32 j,
                                u32 lane) {
    acc0 += trellis::shfl_xor_f32(acc0, 1u);
    acc0 += trellis::shfl_xor_f32(acc0, 2u);
    acc1 += trellis::shfl_xor_f32(acc1, 1u);
    acc1 += trellis::shfl_xor_f32(acc1, 2u);
    u32 p = lane & 3u, lcol = (j << 4u) + (lane >> 2u);
    if (!TURNED || ks > 1u) {
        if (p == 0u) {
            float* dst = out + (u64(split) * rows + r) * n + (ob << 7u);
            dst[lcol] = acc0;
            dst[lcol + 8u] = acc1;
        }
        return;
    }
    prim::block_sync();
    if (p == 0u) {
        sm.out[lcol] = acc0;
        sm.out[lcol + 8u] = acc1;
    }
    prim::block_sync();
    if (j == 0u) {
        u32 base = (ob << 7u) + (lane << 2u);
        float v[4], sc[4], ex1[4];
        trellis::load4(sm.out + (lane << 2u), v);
        trellis::load4(sv + u64(e) * n + base, sc);
        if (post == 1u) trellis::load4(extra + base, ex1);
        rocm_post_store<true>(v, sc, ex1, extra, out, n, post, cap, r, base);
    }
}

// One output row and 128-col block on its picked matrix.
template <u32 K, u32 BOOK, bool TURNED>
TESSERA_FN void rocm_ptr_body(rocm_ptr_smem& sm, const float* x, const u8* w, const u8* mat,
                              const float* su, const float* sv, const float* extra, float* out,
                              u32 rows, u32 n, u32 k, u32 repeat, u32 post, float cap, u32 e,
                              u32 ob, u32 r, u32 ks, u32 split) {
    constexpr u32 TW = 8u * K;
    u32 tid = threadIdx.x, j = tid >> 5u, lane = tid & 31u, p = lane & 3u;
    rocm_walk wk = rocm_walk_init<K>(w, mat, n, k, ob);
    u32 b0 = (split * wk.blk_per) / ks, b1 = ((split + 1u) * wk.blk_per) / ks;
    wk.gb += u64(b0) * wk.sG;
    trellis::word_map wm = trellis::map_word<K>(lane);
    const float* xr = x + u64(r / repeat) * k;
    const float* sur = TURNED ? (su + u64(e) * k) : nullptr;
    u32 put = ((lane >> 2u) << 4u) + ((lane & 1u) << 3u) + (lane & 2u);
    u32 nw[8];
    float xv[4], sc[4];
    if (b0 < b1) {
        trellis::blk_load<K>(wk.gb, tid, wk.aligned, nw);
        trellis::blk_store<K>(nw, tid, sm.k.wtiles[0]);
        if (j == 0u) {
            u32 col = (b0 << 7u) + (lane << 2u);
            trellis::load4(xr + col, xv);
            if constexpr (TURNED) trellis::load4(sur + col, sc);
            rocm_stage_x<TURNED>(xv, sc, &sm.k.xs[0][put]);
        }
        prim::block_sync();
    }
    float acc0 = 0.0f, acc1 = 0.0f;
    for (u32 ib = b0; ib < b1; ib++) {
        u32 cur = (ib - b0) & 1u, nxt = cur ^ 1u;
        if (ib + 1u < b1) {
            wk.gb += wk.sG;
            trellis::blk_load<K>(wk.gb, tid, wk.aligned, nw);
            if (j == 0u) {
                u32 col = ((ib + 1u) << 7u) + (lane << 2u);
                trellis::load4(xr + col, xv);
                if constexpr (TURNED) trellis::load4(sur + col, sc);
            }
        }
#pragma clang loop unroll(disable)
        for (u32 u = 0u; u < 8u; u++) {
            u32 raw = (K == 4u || lane < TW) ? sm.k.wtiles[cur][(u * 8u + j) * TW + lane] : 0u;
            u32 fa[4];
            float f0[4], f1[4];
            trellis::decode_word<K, BOOK>(raw, wm, fa);
            rocm_unpack_tile(fa, f0, f1);
            float4 xi = *reinterpret_cast<const float4*>(&sm.k.xs[cur][u * 16u + (p << 2u)]);
            rocm_dot_f32(f0, f1, xi, acc0, acc1);
        }
        if (ib + 1u < b1) {
            trellis::blk_store<K>(nw, tid, sm.k.wtiles[nxt]);
            if (j == 0u) rocm_stage_x<TURNED>(xv, sc, &sm.k.xs[nxt][put]);
            prim::block_sync();
        }
    }
    rocm_ptr_finish<TURNED>(sm, acc0, acc1, sv, extra, out, rows, n, post, cap, e, ob, r, ks,
                            split, j, lane);
}

// Up to four grouped decode rows sharing expert weights.
template <u32 K, u32 BOOK, bool TURNED>
TESSERA_FN void rocm_ptr_grp_body(rocm_ptr_grp_smem& sm, const u32* row_ids, const float* x,
                                  const u8* w, const u8* mat, const float* su, const float* sv,
                                  const float* extra, float* out, u32 rows, u32 n, u32 k,
                                  u32 repeat, u32 post, float cap, u32 e, u32 ob, u32 nr, u32 ks,
                                  u32 split) {
    constexpr u32 TW = 8u * K;
    u32 tid = threadIdx.x, j = tid >> 5u, lane = tid & 31u, p = lane & 3u;
    rocm_walk wk = rocm_walk_init<K>(w, mat, n, k, ob);
    u32 b0 = (split * wk.blk_per) / ks, b1 = ((split + 1u) * wk.blk_per) / ks;
    wk.gb += u64(b0) * wk.sG;
    trellis::word_map wm = trellis::map_word<K>(lane);
    const float* xr = (j < nr) ? (x + u64(row_ids[j] / repeat) * k) : nullptr;
    const float* sur = TURNED ? (su + u64(e) * k) : nullptr;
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
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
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
#pragma clang loop unroll(disable)
        for (u32 u = 0u; u < 8u; u++) {
            u32 raw = (K == 4u || lane < TW) ? sm.k.wtiles[cur][(u * 8u + j) * TW + lane] : 0u;
            u32 fa[4];
            float f0[4], f1[4];
            trellis::decode_word<K, BOOK>(raw, wm, fa);
            rocm_unpack_tile(fa, f0, f1);
            u32 xoff = u * 16u + (p << 2u);
#pragma unroll
            for (u32 ri = 0u; ri < 4u; ri++) {
                if (ri < nr) {
                    float4 xi = *reinterpret_cast<const float4*>(&sm.k.xs[cur][ri][xoff]);
                    rocm_dot_f32(f0, f1, xi, acc0[ri], acc1[ri]);
                }
            }
        }
        if (ib + 1u < b1) {
            trellis::blk_store<K>(nw, tid, sm.k.wtiles[nxt]);
            if (j < nr) rocm_stage_x<TURNED>(xv, sc, &sm.k.xs[nxt][j][put]);
            prim::block_sync();
        }
    }
#pragma unroll
    for (u32 ri = 0u; ri < 4u; ri++) {
        if (ri < nr) {
            acc0[ri] += trellis::shfl_xor_f32(acc0[ri], 1u);
            acc0[ri] += trellis::shfl_xor_f32(acc0[ri], 2u);
            acc1[ri] += trellis::shfl_xor_f32(acc1[ri], 1u);
            acc1[ri] += trellis::shfl_xor_f32(acc1[ri], 2u);
        }
    }
    u32 lcol = (j << 4u) + (lane >> 2u);
    if (!TURNED || ks > 1u) {
        if (p == 0u) {
#pragma unroll
            for (u32 ri = 0u; ri < 4u; ri++) {
                if (ri < nr) {
                    float* dst = out + (u64(split) * rows + row_ids[ri]) * n + (ob << 7u);
                    dst[lcol] = acc0[ri]; dst[lcol + 8u] = acc1[ri];
                }
            }
        }
        return;
    }
    prim::block_sync();
    if (p == 0u) {
#pragma unroll
        for (u32 ri = 0u; ri < 4u; ri++) {
            if (ri < nr) { sm.out[ri][lcol] = acc0[ri]; sm.out[ri][lcol + 8u] = acc1[ri]; }
        }
    }
    prim::block_sync();
    if (j < nr) {
        u32 base = (ob << 7u) + (lane << 2u);
        float v[4], sv_v[4], ex1[4];
        trellis::load4(&sm.out[j][lane << 2u], v);
        trellis::load4(sv + u64(e) * n + base, sv_v);
        if (post == 1u) trellis::load4(extra + base, ex1);
        rocm_post_store<true>(v, sv_v, ex1, extra, out, n, post, cap, row_ids[j], base);
    }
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

// Grouped-expert WMMA tile body reading packed f16 subtiles.
template <u32 K, u32 BOOK, u32 NT, bool TURNED>
TESSERA_FN void rocm_pf_body(rocm_pf_smem<NT>& sm, const u32* row_ids, const u16* pre, const u8* w,
                             const u8* mat, const float* sv, const float* extra, float* out, u32 n,
                             u32 k, u32 post, float cap, u32 e, u32 ob, u32 st, u32 total_sub,
                             u32 nr) {
    constexpr u32 TW = 8u * K, PT = (NT > 1u) ? 2u : 1u, PR = PT * 16u;
    constexpr u32 PASSES = (NT + PT - 1u) / PT;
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
    trellis::v8f acc[NT];
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) acc[ti] = (trellis::v8f){0, 0, 0, 0, 0, 0, 0, 0};

    u32* w_buf = sm.k.w_lds[j];
    for (u32 ib = 0u; ib < wk.blk_per; ib++) {
        u32 cur = ib & 1u;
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
            wk.gb += wk.sG;
            trellis::blk_load<K>(wk.gb, tid, wk.aligned, nw);
            trellis::blk_store<K>(nw, tid, sm.k.wtiles[cur ^ 1u]);
            prim::block_sync();
        }
    }
    u32 base = (ob << 7u) + (lane << 2u);
    float sc[4], ex1[4];
    if constexpr (TURNED) {
        trellis::load4(sv + u64(e) * n + base, sc);
        if (post == 1u) trellis::load4(extra + base, ex1);
    }
#pragma unroll
    for (u32 q = 0u; q < PASSES; q++) {
        u32 r0 = q * PR;
        if (r0 >= nr) break;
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
        u32 end_r = (nr - r0 < PR) ? (nr - r0) : PR;
        for (u32 r = j; r < end_r; r += 8u) {
            float v[4];
            trellis::load4(&sm.out[r][lane << 2u], v);
            rocm_post_store<TURNED>(v, sc, ex1, extra, out, n, post, cap, row_ids[r0 + r], base);
        }
    }
}

template <u32 BOOK, bool TURNED>
__device__ __attribute__((noinline)) void rocm_ptr_bits(
    rocm_ptr_smem& sm, const float* x, const u8* w, const u8* mat, const float* su, const float* sv,
    const float* extra, float* out, u32 rows, u32 n, u32 k, u32 repeat, u32 post, float cap, u32 e,
    u32 ob, u32 r, u32 ks, u32 split, u32 ek) {
    if (ek == 2u) rocm_ptr_body<2u, BOOK, TURNED>(sm, x, w, mat, su, sv, extra, out, rows, n, k, repeat, post, cap, e, ob, r, ks, split);
    else if (ek == 3u) rocm_ptr_body<3u, BOOK, TURNED>(sm, x, w, mat, su, sv, extra, out, rows, n, k, repeat, post, cap, e, ob, r, ks, split);
    else rocm_ptr_body<4u, BOOK, TURNED>(sm, x, w, mat, su, sv, extra, out, rows, n, k, repeat, post, cap, e, ob, r, ks, split);
}

template <u32 BOOK, bool TURNED>
__device__ __attribute__((noinline)) void rocm_ptr_grp_bits(
    rocm_ptr_grp_smem& sm, const u32* row_ids, const float* x, const u8* w, const u8* mat,
    const float* su, const float* sv, const float* extra, float* out, u32 rows, u32 n, u32 k,
    u32 repeat, u32 post, float cap, u32 e, u32 ob, u32 nr, u32 ks, u32 split, u32 ek) {
    if (ek == 2u) rocm_ptr_grp_body<2u, BOOK, TURNED>(sm, row_ids, x, w, mat, su, sv, extra, out, rows, n, k, repeat, post, cap, e, ob, nr, ks, split);
    else if (ek == 3u) rocm_ptr_grp_body<3u, BOOK, TURNED>(sm, row_ids, x, w, mat, su, sv, extra, out, rows, n, k, repeat, post, cap, e, ob, nr, ks, split);
    else rocm_ptr_grp_body<4u, BOOK, TURNED>(sm, row_ids, x, w, mat, su, sv, extra, out, rows, n, k, repeat, post, cap, e, ob, nr, ks, split);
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
    return true;
}

// Loads one grouped work tile and zeros off-rank rows.
template <u32 BM>
TESSERA_FN bool rocm_pf_start(const u8* w, const u32* meta, float* out, u32 rows, u32 n, u32 k,
                              u32 count, u32 bits, u32 ks, u32* row_ids, u32& ob, u32& split,
                              u32& e, u32& ek, u32& nr, u32& st, const u8*& mat) {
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
    if (bits != 0u && tid == 0u && ob == 0u && split == 0u) trellis::note_hit(w, e);
    mat = rocm_picked_mat(w, n, k, bits, e, ek);
    return true;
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

// Rotated PMCGX picked experts, uniform or mixed width.
extern "C" __global__ __launch_bounds__(256) void rocm_pick_pmcgx_t(
    const float* x, const u8* w, const u32* ids, const float* su, const float* sv,
    const float* extra, float* out, u32 rows, u32 n, u32 k, u32 count, u32 repeat, u32 first,
    u32 bits, u32, u32, u32 post, float cap, u32 ks) {
    __shared__ rocm_ptr_smem sm;
    u32 ob, split, r, e, ek; const u8* mat;
    if (!rocm_pick_start(w, ids, out, rows, n, k, count, first, bits, ks, ob, split, r, e, ek, mat)) return;
    if (ek == 2u) rocm_ptr_body<2u, trellis::BOOK_PMCGX, true>(sm, x, w, mat, su, sv, extra, out, rows, n, k, repeat, post, cap, e, ob, r, ks, split);
    else if (ek == 3u) rocm_ptr_body<3u, trellis::BOOK_PMCGX, true>(sm, x, w, mat, su, sv, extra, out, rows, n, k, repeat, post, cap, e, ob, r, ks, split);
    else rocm_ptr_body<4u, trellis::BOOK_PMCGX, true>(sm, x, w, mat, su, sv, extra, out, rows, n, k, repeat, post, cap, e, ob, r, ks, split);
}

// Generic picked trellis experts for any width, book, rotation.
extern "C" __global__ __launch_bounds__(256) void rocm_pick_gen(
    const float* x, const u8* w, const u32* ids, const float* su, const float* sv,
    const float* extra, float* out, u32 rows, u32 n, u32 k, u32 count, u32 repeat, u32 first,
    u32 bits, u32 book, u32 turned, u32 post, float cap, u32 ks) {
    __shared__ rocm_ptr_smem sm;
    u32 ob, split, r, e, ek; const u8* mat;
    if (!rocm_pick_start(w, ids, out, rows, n, k, count, first, bits, ks, ob, split, r, e, ek, mat)) return;
#define CALL_PTR(B, T, P) rocm_ptr_bits<B, T>(sm, x, w, mat, su, sv, extra, out, rows, n, k, repeat, P, cap, e, ob, r, ks, split, ek)
    ROCM_DISPATCH_BOOK(CALL_PTR, book, turned != 0u)
#undef CALL_PTR
}

// Grouped rotated PMCGX decode across up to four rows.
extern "C" __global__ __launch_bounds__(256) void rocm_pick_grp_pmcgx_t(
    const float* x, const u8* w, const u32* meta, const float* su, const float* sv,
    const float* extra, float* out, u32 rows, u32 n, u32 k, u32 count, u32 repeat, u32,
    u32 bits, u32, u32, u32 post, float cap, u32 ks) {
    __shared__ rocm_ptr_grp_smem sm; __shared__ u32 row_ids[4];
    u32 ob, split, e, ek, nr, st; const u8* mat;
    if (!rocm_pf_start<4u>(w, meta, out, rows, n, k, count, bits, ks, row_ids, ob, split, e, ek, nr, st, mat)) return;
    if (ek == 2u) rocm_ptr_grp_body<2u, trellis::BOOK_PMCGX, true>(sm, row_ids, x, w, mat, su, sv, extra, out, rows, n, k, repeat, post, cap, e, ob, nr, ks, split);
    else if (ek == 3u) rocm_ptr_grp_body<3u, trellis::BOOK_PMCGX, true>(sm, row_ids, x, w, mat, su, sv, extra, out, rows, n, k, repeat, post, cap, e, ob, nr, ks, split);
    else rocm_ptr_grp_body<4u, trellis::BOOK_PMCGX, true>(sm, row_ids, x, w, mat, su, sv, extra, out, rows, n, k, repeat, post, cap, e, ob, nr, ks, split);
}

// Generic grouped decode sharing weights across up to four rows.
extern "C" __global__ __launch_bounds__(256) void rocm_pick_grp_gen(
    const float* x, const u8* w, const u32* meta, const float* su, const float* sv,
    const float* extra, float* out, u32 rows, u32 n, u32 k, u32 count, u32 repeat, u32,
    u32 bits, u32 book, u32 turned, u32 post, float cap, u32 ks) {
    __shared__ rocm_ptr_grp_smem sm; __shared__ u32 row_ids[4];
    u32 ob, split, e, ek, nr, st; const u8* mat;
    if (!rocm_pf_start<4u>(w, meta, out, rows, n, k, count, bits, ks, row_ids, ob, split, e, ek, nr, st, mat)) return;
#define CALL_GRP(B, T, P) rocm_ptr_grp_bits<B, T>(sm, row_ids, x, w, mat, su, sv, extra, out, rows, n, k, repeat, P, cap, e, ob, nr, ks, split, ek)
    ROCM_DISPATCH_BOOK(CALL_GRP, book, turned != 0u)
#undef CALL_GRP
}

// Reduces split-K picked partials and applies rotated epilogue.
extern "C" __global__ __launch_bounds__(32) void rocm_pick_reduce(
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
    u32 e = raw - first;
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
        trellis::load4(sv + u64(e) * n + base, sc);
        if (post == 1u) trellis::load4(extra + base, ex1);
        rocm_post_store<true>(v, sc, ex1, extra, out, n, post, cap, r, base);
    } else {
        *reinterpret_cast<float4*>(out + off) = make_float4(v[0], v[1], v[2], v[3]);
    }
}

// Groups routed rows by expert into work tiles.
extern "C" __global__ __launch_bounds__(256) void rocm_pick_group(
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
extern "C" __global__ __launch_bounds__(256) void rocm_pick_prep(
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
    extern "C" __global__ __launch_bounds__(256) void NAME(                                    \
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
    extern "C" __global__ __launch_bounds__(256) void NAME(                                    \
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
#undef CALL_PF_1u
#undef CALL_PF_2u
#undef CALL_PF_4u
#undef CALL_PF_8u
#undef ROCM_PF_PMCGX_DEF
#undef ROCM_PF_GEN_DEF
#undef ROCM_DISPATCH_BOOK

#endif
