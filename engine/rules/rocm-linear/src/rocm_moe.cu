// RDNA 3/3.5 HIP picked trellis MoE decode kernels.

#include <tessera/1/core>
#include <tessera/1/trellis>

using namespace tessera;

#if defined(TESSERA_HIP)

namespace {

// Staged weight tiles and rotated inputs, or output block.
union alignas(16) rocm_ptr_smem {
    struct {
        u32 wtiles[2048];
        float xs[4][128];
    } k;
    float out[128];
};

// Matrix `e` base pointer and code width.
TESSERA_FN const u8* rocm_picked_mat(const u8* w, u32 n, u32 k, u32 bits, u32 e, u32& ek) {
    if (bits == 0u) {
        const u8* meta = w + trellis::MIX_TABLE + u64(e) * trellis::MIX_ROW;
        ek = *reinterpret_cast<const u32*>(meta + 8u);
        return w + *reinterpret_cast<const u64*>(meta);
    }
    ek = bits;
    u32 side = trellis::word(w, 8u);
    if (side & trellis::PAGED) {
        return w + *reinterpret_cast<const u64*>(w + trellis::TABLE + u64(e) * 8u);
    }
    return w + trellis::HEAD + u64(e) * u64(k >> 4u) * u64(n >> 4u) * u64(32u * bits);
}

// Accumulates four f16x2 weight pairs against four inputs.
TESSERA_FN void rocm_dot_tile(const u32 fa[4], float4 xv, float& acc0, float& acc1) {
    trellis::f16x2 w0 = __builtin_bit_cast(trellis::f16x2, fa[0]);
    trellis::f16x2 w2 = __builtin_bit_cast(trellis::f16x2, fa[2]);
    trellis::f16x2 w1 = __builtin_bit_cast(trellis::f16x2, fa[1]);
    trellis::f16x2 w3 = __builtin_bit_cast(trellis::f16x2, fa[3]);
    acc0 = fmaf(static_cast<float>(w0[0]), xv.x, acc0);
    acc0 = fmaf(static_cast<float>(w0[1]), xv.y, acc0);
    acc0 = fmaf(static_cast<float>(w2[0]), xv.z, acc0);
    acc0 = fmaf(static_cast<float>(w2[1]), xv.w, acc0);
    acc1 = fmaf(static_cast<float>(w1[0]), xv.x, acc1);
    acc1 = fmaf(static_cast<float>(w1[1]), xv.y, acc1);
    acc1 = fmaf(static_cast<float>(w3[0]), xv.z, acc1);
    acc1 = fmaf(static_cast<float>(w3[1]), xv.w, acc1);
}

// Reduces lane partials and writes optional rotated epilogue.
template <bool TURNED>
TESSERA_FN void rocm_ptr_finish(rocm_ptr_smem& sm, float acc0, float acc1, const float* sv,
                                const float* extra, float* out, u32 n, u32 post, u32 e, u32 ob,
                                u32 r, u32 j, u32 lane) {
    acc0 += trellis::shfl_xor_f32(acc0, 1u);
    acc0 += trellis::shfl_xor_f32(acc0, 2u);
    acc1 += trellis::shfl_xor_f32(acc1, 1u);
    acc1 += trellis::shfl_xor_f32(acc1, 2u);
    trellis::picked_epilogue<TURNED>(
        sm.out, acc0, acc1, sv, n, post, e, ob, r, j, lane,
        [&](u64 off, float ex[4]) { trellis::load4(extra + off, ex); },
        [&](u64 at, float val) { out[at] = val; },
        [&](u64 at, float4 val) { *reinterpret_cast<float4*>(out + at) = val; });
}

// One output row and 128-col block on its picked matrix.
template <u32 K, u32 BOOK, bool TURNED>
TESSERA_FN void rocm_ptr_body(rocm_ptr_smem& sm, const float* x, const u8* w, const u8* mat,
                              const float* su, const float* sv, const float* extra, float* out,
                              u32 n, u32 k, u32 repeat, u32 post, u32 e, u32 ob, u32 r) {
    constexpr u32 TW = 8u * K;
    u32 tid = threadIdx.x;
    u32 j = tid >> 5u;
    u32 lane = tid & 31u;
    u32 p = lane & 3u;
    u32 blk_per = k >> 7u;
    bool in_side = (trellis::word(w, 8u) & trellis::SIDE_MASK) == trellis::INPUT_SIDE;
    u64 local = in_side ? (u64(ob) * 64u) : (u64(ob) * (k >> 1u));
    u64 sG = (in_side ? u64(n >> 1u) : 64ull) * u64(32u * K);
    const u8* gb = mat + local * (32u * K);
    bool aligned = (reinterpret_cast<u64>(gb) & 15ull) == 0ull;

    u32 nw[8];
    if (blk_per > 0u) trellis::blk_load<K>(gb, tid, aligned, nw);
    trellis::word_map wm = trellis::map_word<K>(lane);
    const float* xr = x + u64(r / repeat) * k;
    const float* sur = TURNED ? (su + u64(e) * k) : nullptr;
    u32 put = ((lane >> 2u) << 4u) + ((lane & 1u) << 3u) + (lane & 2u);
    float acc0 = 0.0f, acc1 = 0.0f;

    for (u32 c0 = 0u; c0 < blk_per; c0 += 4u) {
        u32 nb = (blk_per - c0 < 4u) ? (blk_per - c0) : 4u;
        for (u32 b = 0u; b < nb; b++) {
            if (c0 + b > 0u) prim::block_sync();
            trellis::blk_store<K>(nw, tid, sm.k.wtiles);
            if (b == 0u && j < nb) {
                u32 col = ((c0 + j) << 7u) + (lane << 2u);
                float v[4];
                trellis::load4(xr + col, v);
                if constexpr (TURNED) {
                    float sc[4];
                    trellis::load4(sur + col, sc);
#pragma unroll
                    for (u32 i = 0u; i < 4u; i++) v[i] *= sc[i];
                    trellis::wht128(v, trellis::INV_SQRT128);
                }
                float* dst = &sm.k.xs[j][put];
                dst[0] = v[0];
                dst[1] = v[1];
                dst[4] = v[2];
                dst[5] = v[3];
            }
            prim::block_sync();
            if (c0 + b + 1u < blk_per) {
                gb += sG;
                trellis::blk_load<K>(gb, tid, aligned, nw);
            }
#pragma clang loop unroll(disable)
            for (u32 u = 0u; u < 8u; u++) {
                u32 raw = (K == 4u || lane < TW) ? sm.k.wtiles[(u * 8u + j) * TW + lane] : 0u;
                u32 fa[4];
                trellis::decode_word<K, BOOK>(raw, wm, fa);
                float4 xv = *reinterpret_cast<const float4*>(&sm.k.xs[b][u * 16u + (p << 2u)]);
                rocm_dot_tile(fa, xv, acc0, acc1);
            }
        }
    }
    rocm_ptr_finish<TURNED>(sm, acc0, acc1, sv, extra, out, n, post, e, ob, r, j, lane);
}

// Dispatches code width for generic book and rotation.
template <u32 BOOK, bool TURNED>
__device__ __attribute__((noinline)) void rocm_ptr_bits(
    rocm_ptr_smem& sm, const float* x, const u8* w, const u8* mat, const float* su, const float* sv,
    const float* extra, float* out, u32 n, u32 k, u32 repeat, u32 post, u32 e, u32 ob, u32 r,
    u32 ek) {
    if (ek == 2u) {
        rocm_ptr_body<2u, BOOK, TURNED>(sm, x, w, mat, su, sv, extra, out, n, k, repeat, post, e,
                                        ob, r);
    } else if (ek == 3u) {
        rocm_ptr_body<3u, BOOK, TURNED>(sm, x, w, mat, su, sv, extra, out, n, k, repeat, post, e,
                                        ob, r);
    } else {
        rocm_ptr_body<4u, BOOK, TURNED>(sm, x, w, mat, su, sv, extra, out, n, k, repeat, post, e,
                                        ob, r);
    }
}

// Resolves expert matrix and zeros off-rank output rows.
TESSERA_FN bool rocm_pick_start(const u8* w, const u32* ids, float* out, u32 rows, u32 n, u32 k,
                                u32 count, u32 first, u32 bits, u32& ob, u32& r, u32& e, u32& ek,
                                const u8*& mat) {
    ob = blockIdx.x;
    r = blockIdx.y;
    if (ob >= (n >> 7u) || r >= rows) return false;
    u32 tid = threadIdx.x;
    u32 raw = ids[r];
    if (raw < first || raw - first >= count) {
        if (tid < 128u) out[u64(r) * n + (ob << 7u) + tid] = 0.0f;
        return false;
    }
    e = raw - first;
    if (bits != 0u && tid == 0u && ob == 0u) trellis::note_hit(w, e);
    mat = rocm_picked_mat(w, n, k, bits, e, ek);
    return true;
}

}  // namespace

// Rotated PMCGX picked experts, uniform or mixed width.
extern "C" __global__ __launch_bounds__(256) void rocm_pick_pmcgx_t(
    const float* x, const u8* w, const u32* ids, const float* su, const float* sv,
    const float* extra, float* out, u32 rows, u32 n, u32 k, u32 count, u32 repeat, u32 first,
    u32 bits, u32, u32, u32 post) {
    __shared__ rocm_ptr_smem sm;
    u32 ob, r, e, ek;
    const u8* mat;
    if (!rocm_pick_start(w, ids, out, rows, n, k, count, first, bits, ob, r, e, ek, mat)) return;
    if (ek == 2u) {
        rocm_ptr_body<2u, trellis::BOOK_PMCGX, true>(sm, x, w, mat, su, sv, extra, out, n, k,
                                                     repeat, post, e, ob, r);
    } else if (ek == 3u) {
        rocm_ptr_body<3u, trellis::BOOK_PMCGX, true>(sm, x, w, mat, su, sv, extra, out, n, k,
                                                     repeat, post, e, ob, r);
    } else {
        rocm_ptr_body<4u, trellis::BOOK_PMCGX, true>(sm, x, w, mat, su, sv, extra, out, n, k,
                                                     repeat, post, e, ob, r);
    }
}

// Generic picked trellis experts for any width, book, rotation.
extern "C" __global__ __launch_bounds__(256) void rocm_pick_gen(
    const float* x, const u8* w, const u32* ids, const float* su, const float* sv,
    const float* extra, float* out, u32 rows, u32 n, u32 k, u32 count, u32 repeat, u32 first,
    u32 bits, u32 book, u32 turned, u32 post) {
    __shared__ rocm_ptr_smem sm;
    u32 ob, r, e, ek;
    const u8* mat;
    if (!rocm_pick_start(w, ids, out, rows, n, k, count, first, bits, ob, r, e, ek, mat)) return;
    if (book == trellis::BOOK_PMCGX) {
        if (turned != 0u) {
            rocm_ptr_bits<trellis::BOOK_PMCGX, true>(sm, x, w, mat, su, sv, extra, out, n, k,
                                                     repeat, post, e, ob, r, ek);
        } else {
            rocm_ptr_bits<trellis::BOOK_PMCGX, false>(sm, x, w, mat, su, sv, extra, out, n, k,
                                                      repeat, 0u, e, ob, r, ek);
        }
    } else if (book == trellis::BOOK_MUL1) {
        if (turned != 0u) {
            rocm_ptr_bits<trellis::BOOK_MUL1, true>(sm, x, w, mat, su, sv, extra, out, n, k, repeat,
                                                    post, e, ob, r, ek);
        } else {
            rocm_ptr_bits<trellis::BOOK_MUL1, false>(sm, x, w, mat, su, sv, extra, out, n, k,
                                                     repeat, 0u, e, ob, r, ek);
        }
    } else if (turned != 0u) {
        rocm_ptr_bits<trellis::BOOK_MCG, true>(sm, x, w, mat, su, sv, extra, out, n, k, repeat,
                                               post, e, ob, r, ek);
    } else {
        rocm_ptr_bits<trellis::BOOK_MCG, false>(sm, x, w, mat, su, sv, extra, out, n, k, repeat, 0u,
                                                e, ob, r, ek);
    }
}

#endif
