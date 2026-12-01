#include <tessera/1/core>
#include <tessera/1/trellis>

using namespace tessera;

#ifndef DTR_T1_BLK
#define DTR_T1_BLK 4
#endif
#ifndef DTR_T2_BLK
#define DTR_T2_BLK 2
#endif
#ifndef DTR_T4_BLK
#define DTR_T4_BLK 2
#endif
#ifndef DTR_GEN_BLK
#define DTR_GEN_BLK 2
#endif
#ifndef DTR_RED_BLK
#define DTR_RED_BLK 4
#endif
#ifndef PTR_CHUNK
#define PTR_CHUNK 4u
#endif
#ifndef PTR_K3_MIN_BLOCKS
#define PTR_K3_MIN_BLOCKS 4
#endif
#ifndef PTR_GEN_MIN_BLOCKS
#define PTR_GEN_MIN_BLOCKS 2
#endif

#if defined(TESSERA_CUDA)

// Pulls the line holding `p` into L1 ahead of use.
static __device__ __forceinline__ void prefetch_l1(const void* p) {
    asm volatile("prefetch.global.L1 [%0];" ::"l"(p));
}

// Warps that stage each block of an `nb`-block chunk.
static __device__ __forceinline__ u32 stage_wpb(u32 nb) {
    return (nb <= 2u) ? (8u / nb) : 2u;
}

// Rotates one 128-vector and stores a B fragment.
template <bool TURNED>
static __device__ __forceinline__ void stage_row(const trellis::x_t* xp, const float (&sc)[4], u32* tab,
                                                 u32 row, u32 lane) {
    float v[4];
    trellis::load_x4(xp, v);
    if constexpr (TURNED) {
        v[0] *= sc[0]; v[1] *= sc[1]; v[2] *= sc[2]; v[3] *= sc[3];
        trellis::wht128(v, trellis::INV_SQRT128);
    }
    trellis::store_bfrag(tab, row, lane, v);
}

template <template <u32, u32> class Run, u32 BOOK, class... A>
static __device__ void trellis_by_bits(u32 bits, A&&... a) {
    if (bits == 2u) Run<2u, BOOK>::run(static_cast<A&&>(a)...);
    else if (bits == 3u) Run<3u, BOOK>::run(static_cast<A&&>(a)...);
    else Run<4u, BOOK>::run(static_cast<A&&>(a)...);
}

// Calls Run<K, BOOK>::run for bits and codebook.
template <template <u32, u32> class Run, class... A>
static __device__ void trellis_dispatch(u32 bits, u32 book, A&&... a) {
    if (book == trellis::BOOK_PMCGX) {
        trellis_by_bits<Run, trellis::BOOK_PMCGX>(bits, static_cast<A&&>(a)...);
    } else if (book == trellis::BOOK_MUL1) {
        trellis_by_bits<Run, trellis::BOOK_MUL1>(bits, static_cast<A&&>(a)...);
    } else {
        trellis_by_bits<Run, trellis::BOOK_MCG>(bits, static_cast<A&&>(a)...);
    }
}

using dtr_smem = trellis::stage_smem<float[32][128]>;
using ptr_smem = trellis::stage_smem<float[128]>;

static __device__ __forceinline__ void dtr_reduce_rows(
    const float* part, const float* svh, trellis::y_t* out, u32 ob, u32 r0, u32 nr, u32 m, u32 n,
    u32 ks, bool turned, u32 j, u32 lane) {
    u32 base = (ob << 7u) + (lane << 2u);
    float sc[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    if (turned) trellis::load4(svh + base, sc);
    u64 ob_base = u64(ob) * ks * m * 128u + (lane << 2u);
    u64 p_stride = u64(m) * 128u;
    for (u32 dr = j; dr < nr; dr += 8u) {
        u32 r = r0 + dr;
        const float* pb = part + ob_base + u64(r) * 128u;
        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (u32 p = 0u; p < ks; p++) {
            float4 w = trellis::ld_cg_f4(pb + u64(p) * p_stride);
            v[0] += w.x; v[1] += w.y; v[2] += w.z; v[3] += w.w;
        }
        if (turned) {
            trellis::wht128(v, trellis::INV_SQRT128);
            v[0] *= sc[0]; v[1] *= sc[1]; v[2] *= sc[2]; v[3] *= sc[3];
        }
        trellis::store_y4(out + u64(r) * n + base, make_float4(v[0], v[1], v[2], v[3]));
    }
}

template <bool TURNED>
static __device__ __forceinline__ void dtr_finish_split(
    const float* part, const float* svh, trellis::y_t* out, u32* cnt, u32& is_last,
    u32 ob, u32 nblk, u32 r0, u32 nr, u32 m, u32 n, u32 ks, u32 tid, u32 j, u32 lane) {
    __threadfence();
    prim::block_sync();
    u32 cidx = blockIdx.y * nblk + ob;
    if (tid == 0u) {
        u32 done = prim::fetch_add_gpu(cnt + cidx, 1u) + 1u;
        is_last = (done == ks) ? 1u : 0u;
        if (is_last) prim::store_relaxed_gpu(cnt + cidx, 0u);
    }
    prim::block_sync();
    if (!is_last) return;
    dtr_reduce_rows(part, svh, out, ob, r0, nr, m, n, ks, TURNED, j, lane);
}

// Matrix `e` base pointer and code width.
static __device__ __forceinline__ const u8* ptr_mat(
    const u8* w, u32 n, u32 k, u32 bits, u32 e, u32& ek) {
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

template <u32 K, u32 BOOK, u32 NT, bool TURNED, typename RowOf>
static __device__ __forceinline__ void mma_tile(
    const trellis::x_t* x, const u8* w, const u8* mat, const float* su, u32 ib0, u32 blk_per,
    u32 ob, u32 n, u32 k, u32 nr, RowOf row_of, dtr_smem& sm, float acc[NT][4]) {
    constexpr u32 TB = 32u * K;
    constexpr u32 CHUNK = 4u / NT;
    u32 tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u;
    bool input_side =
        (*reinterpret_cast<const u32*>(w + 8u) & trellis::SIDE_MASK) == trellis::INPUT_SIDE;
    u64 local = input_side ? (u64(ib0) * (n >> 1u) + u64(ob) * 64u)
                           : (u64(ob) * (k >> 1u) + u64(ib0) * 64u);
    const u8* gb = mat + local * TB;
    bool aligned = (reinterpret_cast<u64>(gb) & 15ull) == 0ull;
    u64 sG = (input_side ? u64(n >> 1u) : 64ull) * u64(TB);
    u32 nw[8];
    trellis::blk_load<K, true>(gb, tid, aligned, nw);
    trellis::word_map wm = trellis::map_word<K>(lane);
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) acc[ti][0] = acc[ti][1] = acc[ti][2] = acc[ti][3] = 0.0f;
    for (u32 c0 = 0u; c0 < blk_per; c0 += CHUNK) {
        u32 nb = min(CHUNK, blk_per - c0);
        if (c0 > 0u) prim::block_sync();
        u32 wpb = stage_wpb(nb), b = j / wpb, r_base = j - b * wpb;
        if (b < nb && r_base < nr) {
            u32 col = ((ib0 + c0 + b) << 7u) + (lane << 2u);
            float sc[4];
            if constexpr (TURNED) trellis::load4(su + col, sc);
            for (u32 r = r_base; r < nr; r += wpb) {
                stage_row<TURNED>(x + u64(row_of(r)) * k + col, sc,
                                  sm.k.btab + ((r >> 3u) * nb + b) * 512u, r & 7u, lane);
            }
        }
        if (c0 + CHUNK < blk_per) {
            u32 pn = min(CHUNK, blk_per - c0 - CHUNK), pw = stage_wpb(pn), pb = j / pw;
            if (pb < pn) {
                u32 col = ((ib0 + c0 + CHUNK + pb) << 7u) + (lane << 2u);
                if constexpr (TURNED) prefetch_l1(su + col);
                for (u32 r = j - pb * pw; r < nr; r += pw) prefetch_l1(x + u64(row_of(r)) * k + col);
            }
        }
        trellis::blk_stream<K, BOOK, NT, true>(gb, sG, c0, nb, blk_per, tid, j, aligned, wm, nw,
                                               sm.k.wtiles, sm.k.btab + (lane << 1u), nb * 512u, acc);
    }
}

template <u32 NT>
static __device__ __forceinline__ void stage_acc(
    const float acc[NT][4], u32 nr, u32 col, u32 c, float out[32][128]) {
    prim::block_sync();
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        u32 lr = (ti << 3u) + (c << 1u);
        if (lr < nr) { out[lr][col] = acc[ti][0]; out[lr][col + 8u] = acc[ti][2]; }
        if (lr + 1u < nr) { out[lr + 1u][col] = acc[ti][1]; out[lr + 1u][col + 8u] = acc[ti][3]; }
    }
    prim::block_sync();
}

template <u32 K, u32 BOOK, u32 NT, bool TURNED, bool SPLIT>
static __device__ __forceinline__ void dtr_body(const trellis::x_t* x, const u8* w, const float* suh,
                                                const float* svh, trellis::y_t* out, float* part,
                                                u32* cnt, u32 m, u32 n, u32 k, u32 ks,
                                                dtr_smem& sm, u32& is_last) {
    u32 nblk = n >> 7u, ob = blockIdx.x % nblk, p = blockIdx.x / nblk, r0 = blockIdx.y * (8u * NT);
    if (ob >= nblk || p >= ks || r0 >= m) return;
    u32 nr = min(8u * NT, m - r0), tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u;
    u32 blk_per = (k >> 7u) / ks, ib0 = p * blk_per, ek;
    const u8* mat = ptr_mat(w, n, k, K, 0u, ek);
    float acc[NT][4];
    mma_tile<K, BOOK, NT, TURNED>(x, w, mat, suh, ib0, blk_per, ob, n, k, nr,
                                  [&](u32 r) { return r0 + r; }, sm, acc);
    u32 col = (j << 4u) + (lane >> 2u), c = lane & 3u;
    if constexpr (SPLIT) {
        float* pp = part + (u64(ob) * ks + p) * m * 128u;
#pragma unroll
        for (u32 ti = 0u; ti < NT; ti++) {
            u32 r = r0 + (ti << 3u) + (c << 1u);
            if (r < m) {
                pp[u64(r) * 128u + col] = acc[ti][0];
                pp[u64(r) * 128u + col + 8u] = acc[ti][2];
            }
            if (r + 1u < m) {
                pp[u64(r + 1u) * 128u + col] = acc[ti][1];
                pp[u64(r + 1u) * 128u + col + 8u] = acc[ti][3];
            }
        }
        dtr_finish_split<TURNED>(part, svh, out, cnt, is_last, ob, nblk, r0, nr, m, n, ks, tid, j, lane);
    } else if constexpr (!TURNED) {
        trellis::store_tile<NT>(out, r0, m, n, ob << 7u, col, c << 1u, acc);
    } else {
        stage_acc<NT>(acc, nr, col, c, sm.out);
        u32 base = (ob << 7u) + (lane << 2u);
        float sc[4];
        trellis::load4(svh + base, sc);
        for (u32 r = j; r < nr; r += 8u) {
            float v[4];
            trellis::load4(&sm.out[r][lane << 2u], v);
            trellis::wht128(v, trellis::INV_SQRT128);
            trellis::store_y4(out + u64(r0 + r) * n + base,
                              make_float4(v[0] * sc[0], v[1] * sc[1], v[2] * sc[2], v[3] * sc[3]));
        }
    }
}

template <u32 NT>
struct dtr_run {
    template <u32 K, u32 BOOK>
    struct at {
        static __device__ __noinline__ void run(const trellis::x_t* x, const u8* w, const float* suh,
                                                const float* svh, trellis::y_t* out, float* part,
                                                u32* cnt, u32 m, u32 n, u32 k, u32 ks, u32 turned,
                                                dtr_smem& sm, u32& is_last) {
            if (ks > 1u) {
                if (turned != 0u) dtr_body<K, BOOK, NT, true, true>(x, w, suh, svh, out, part, cnt, m, n, k, ks, sm, is_last);
                else dtr_body<K, BOOK, NT, false, true>(x, w, suh, svh, out, part, cnt, m, n, k, ks, sm, is_last);
            } else {
                if (turned != 0u) dtr_body<K, BOOK, NT, true, false>(x, w, suh, svh, out, part, cnt, m, n, k, 1u, sm, is_last);
                else dtr_body<K, BOOK, NT, false, false>(x, w, suh, svh, out, part, cnt, m, n, k, 1u, sm, is_last);
            }
        }
    };
};

#define DTR_DEF(NAME, K, BOOK, NT, TURNED, SPLIT, MIN_BLK)                                    \
    extern "C" __global__ __launch_bounds__(256, MIN_BLK) void NAME(                          \
        const trellis::x_t* x, const u8* w, const float* suh, const float* svh,               \
        trellis::y_t* out, u32 m, u32 n, u32 k, u32 ks, u32 bits, u32 book, u32 turned,       \
        float* part, u32* cnt) {                                                              \
        (void)bits;                                                                           \
        (void)book;                                                                           \
        (void)turned;                                                                         \
        __shared__ dtr_smem sm;                                                               \
        __shared__ u32 is_last;                                                               \
        dtr_body<K, BOOK, NT, TURNED, SPLIT>(x, w, suh, svh, out, part, cnt, m, n, k, ks, sm, \
                                             is_last);                                        \
    }

DTR_DEF(dtr_k4_t1s, 4u, trellis::BOOK_MCG, 1u, true, true, DTR_T1_BLK)
DTR_DEF(dtr_k4_t1, 4u, trellis::BOOK_MCG, 1u, true, false, DTR_T1_BLK)
DTR_DEF(dtr_k4_p1s, 4u, trellis::BOOK_MCG, 1u, false, true, DTR_T1_BLK)
DTR_DEF(dtr_k4_p1, 4u, trellis::BOOK_MCG, 1u, false, false, DTR_T1_BLK)
DTR_DEF(dtr_k4_t2s, 4u, trellis::BOOK_MCG, 2u, true, true, DTR_T2_BLK)
DTR_DEF(dtr_k4_t2, 4u, trellis::BOOK_MCG, 2u, true, false, DTR_T2_BLK)
DTR_DEF(dtr_k4_t4s, 4u, trellis::BOOK_MCG, 4u, true, true, DTR_T4_BLK)
DTR_DEF(dtr_k4_t4, 4u, trellis::BOOK_MCG, 4u, true, false, DTR_T4_BLK)

#define DTR_GEN_DEF(NAME, NT)                                                                 \
    extern "C" __global__ __launch_bounds__(256, DTR_GEN_BLK) void NAME(                      \
        const trellis::x_t* x, const u8* w, const float* suh, const float* svh,               \
        trellis::y_t* out, u32 m, u32 n, u32 k, u32 ks, u32 bits, u32 book, u32 turned,       \
        float* part, u32* cnt) {                                                              \
        __shared__ dtr_smem sm;                                                               \
        __shared__ u32 is_last;                                                               \
        trellis_dispatch<dtr_run<NT>::at>(bits, book, x, w, suh, svh, out, part, cnt, m, n,   \
                                          k, ks, turned, sm, is_last);                        \
    }

// Generic dense trellis matmul, 8, 16 or 32 rows.
DTR_GEN_DEF(dtr_gen1, 1u)
DTR_GEN_DEF(dtr_gen2, 2u)
DTR_GEN_DEF(dtr_gen4, 4u)

// Sums split-K partials in order and applies output rotation.
extern "C" __global__ __launch_bounds__(256, DTR_RED_BLK) void dtr_reduce(
    const float* part, const float* svh, trellis::y_t* out, u32 m, u32 n, u32 ks, u32 turned) {
    u32 ob = blockIdx.x;
    if (ob >= (n >> 7u)) return;
    dtr_reduce_rows(part, svh, out, ob, 0u, m, m, n, ks, turned != 0u, threadIdx.x >> 5u,
                    threadIdx.x & 31u);
}

// Resolves expert matrix and zeros off-rank output rows.
static __device__ __forceinline__ bool ptr_start(
    const u8* w, const u32* ids, trellis::y_t* out, u32 rows, u32 n, u32 k, u32 count,
    u32 first, u32 bits, u32& ob, u32& r, u32& raw, u32& ek, const u8*& mat) {
    ob = blockIdx.x;
    r = blockIdx.y;
    if (ob >= (n >> 7u) || r >= rows) return false;
    u32 tid = threadIdx.x;
    raw = ids[r];
    if (raw < first || raw - first >= count) {
        if (tid < 128u) trellis::store_y(out, u64(r) * n + (ob << 7u) + tid, 0.0f);
        return false;
    }
    u32 e = raw - first;
    if (bits != 0u && tid == 0u && ob == 0u) trellis::note_hit(w, e);
    mat = ptr_mat(w, n, k, bits, e, ek);
    return true;
}

template <u32 K, u32 BOOK, bool TURNED>
static __device__ __forceinline__ void ptr_body(
    const trellis::x_t* x, const u8* w, const u8* mat, const float* su, const float* sv,
    const trellis::o_t* extra, trellis::y_t* out, u32 n, u32 k, u32 repeat, u32 post, float cap,
    u32 raw, u32 ob, u32 r, ptr_smem& sm) {
    constexpr u32 TB = 32u * K;
    constexpr u32 CHUNK = PTR_CHUNK;
    u32 tid = threadIdx.x;
    u32 lane = tid & 31u;
    u32 j = tid >> 5u;
    u32 blk_per = k >> 7u;
    bool input_side = (trellis::word(w, 8u) & trellis::SIDE_MASK) == trellis::INPUT_SIDE;
    u64 local = input_side ? (u64(ob) * 64u) : (u64(ob) * (k >> 1u));
    const u8* gb = mat + local * TB;
    u64 sG = (input_side ? u64(n >> 1u) : 64ull) * u64(TB);
    bool aligned = (reinterpret_cast<u64>(gb) & 15ull) == 0ull;
    u32 nw[8];
    trellis::blk_load<K, true>(gb, tid, aligned, nw);
    trellis::word_map wm = trellis::map_word<K>(lane);
    float acc[1][4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
    const trellis::x_t* xr = x + u64(r / repeat) * k;
    const float* sur = TURNED ? (su + u64(raw) * k) : nullptr;
    for (u32 c0 = 0u; c0 < blk_per; c0 += CHUNK) {
        u32 nb = min(CHUNK, blk_per - c0);
        if (c0 > 0u) prim::block_sync();
        if (j < nb) {
            u32 col = ((c0 + j) << 7u) + (lane << 2u);
            float sc[4];
            if constexpr (TURNED) trellis::load4(sur + col, sc);
            stage_row<TURNED>(xr + col, sc, sm.k.btab + j * 512u, 0u, lane);
        }
        trellis::blk_stream<K, BOOK, 1u, true>(gb, sG, c0, nb, blk_per, tid, j, aligned, wm, nw,
                                               sm.k.wtiles, sm.k.btab + (lane << 1u), nb * 512u, acc);
    }
    trellis::picked_epilogue<TURNED>(
        sm.out, acc[0][0], acc[0][2], sv, n, post, cap, raw, ob, r, j, lane,
        [&](u64 off, float ex[4]) { trellis::load_o4(extra + off, ex); },
        [&](u64 at, float val) { trellis::store_y(out, at, val); },
        [&](u64 at, float4 val) { trellis::store_y4(out + at, val); });
}

template <u32 K, u32 BOOK>
struct ptr_run {
    static __device__ __noinline__ void run(
        const trellis::x_t* x, const u8* w, const u8* mat, const float* su, const float* sv,
        const trellis::o_t* extra, trellis::y_t* out, u32 n, u32 k, u32 repeat, u32 turned, u32 post,
        float cap, u32 raw, u32 ob, u32 r, ptr_smem& sm) {
        if (turned != 0u) {
            ptr_body<K, BOOK, true>(x, w, mat, su, sv, extra, out, n, k, repeat, post, cap, raw,
                                    ob, r, sm);
        } else {
            ptr_body<K, BOOK, false>(x, w, mat, su, sv, extra, out, n, k, repeat, 0u, 0.0f, raw,
                                     ob, r, sm);
        }
    }
};

template <u32 K>
static __device__ __noinline__ void ptr_pmcgx_call(
    const trellis::x_t* x, const u8* w, const u8* mat, const float* su, const float* sv,
    const trellis::o_t* extra, trellis::y_t* out, u32 n, u32 k, u32 repeat, u32 post, float cap,
    u32 raw, u32 ob, u32 r, ptr_smem& sm) {
    ptr_body<K, trellis::BOOK_PMCGX, true>(x, w, mat, su, sv, extra, out, n, k, repeat, post, cap,
                                           raw, ob, r, sm);
}

#define PTR_PMCGX_DEF(NAME, K)                                                                   \
    extern "C" __global__ __launch_bounds__(256, PTR_K3_MIN_BLOCKS) void NAME(                   \
        const trellis::x_t* x, const u8* w, const u32* ids, const float* su, const float* sv,    \
        const trellis::o_t* extra, trellis::y_t* out, u32 rows, u32 n, u32 k, u32 count,         \
        u32 repeat, u32 first, u32 bits, u32 book, u32 turned, u32 post, float cap) {            \
        (void)bits;                                                                              \
        (void)book;                                                                              \
        (void)turned;                                                                            \
        __shared__ ptr_smem sm;                                                                  \
        u32 ob, r, raw, ek;                                                                      \
        const u8* mat;                                                                           \
        if (!ptr_start(w, ids, out, rows, n, k, count, first, K, ob, r, raw, ek, mat)) return;   \
        ptr_body<K, trellis::BOOK_PMCGX, true>(x, w, mat, su, sv, extra, out, n, k, repeat,      \
                                               post, cap, raw, ob, r, sm);                       \
    }

// Fast specialized PMCGX rotated picked expert matmuls.
PTR_PMCGX_DEF(ptr_k3_pmcgx_t, 3u)
PTR_PMCGX_DEF(ptr_k4_pmcgx_t, 4u)
#undef PTR_PMCGX_DEF

// Rotated PMCGX picked expert matmul for mixed or K2 widths.
extern "C" __global__ __launch_bounds__(256, PTR_K3_MIN_BLOCKS) void ptr_pmcgx_t(
    const trellis::x_t* x, const u8* w, const u32* ids, const float* su, const float* sv,
    const trellis::o_t* extra, trellis::y_t* out, u32 rows, u32 n, u32 k, u32 count, u32 repeat,
    u32 first, u32 bits, u32 book, u32 turned, u32 post, float cap) {
    (void)book;
    (void)turned;
    __shared__ ptr_smem sm;
    u32 ob, r, raw, ek;
    const u8* mat;
    if (!ptr_start(w, ids, out, rows, n, k, count, first, bits, ob, r, raw, ek, mat)) return;
    if (ek == 2u) {
        ptr_pmcgx_call<2u>(x, w, mat, su, sv, extra, out, n, k, repeat, post, cap, raw, ob, r, sm);
    } else if (ek == 3u) {
        ptr_pmcgx_call<3u>(x, w, mat, su, sv, extra, out, n, k, repeat, post, cap, raw, ob, r, sm);
    } else {
        ptr_pmcgx_call<4u>(x, w, mat, su, sv, extra, out, n, k, repeat, post, cap, raw, ob, r, sm);
    }
}

// Generic picked trellis expert matmul (uniform or mixed, MCG/MUL1/PMCGX).
extern "C" __global__ __launch_bounds__(256, PTR_GEN_MIN_BLOCKS) void ptr_gen(
    const trellis::x_t* x, const u8* w, const u32* ids, const float* su, const float* sv,
    const trellis::o_t* extra, trellis::y_t* out, u32 rows, u32 n, u32 k, u32 count, u32 repeat,
    u32 first, u32 bits, u32 book, u32 turned, u32 post, float cap) {
    __shared__ ptr_smem sm;
    u32 ob, r, raw, ek;
    const u8* mat;
    if (!ptr_start(w, ids, out, rows, n, k, count, first, bits, ob, r, raw, ek, mat)) return;
    trellis_dispatch<ptr_run>(ek, book, x, w, mat, su, sv, extra, out, n, k, repeat, turned, post,
                              cap, raw, ob, r, sm);
}

// Groups routed row indices by expert into fixed-size tiles.
extern "C" __global__ __launch_bounds__(256) void ptr_group(
    const u32* ids, u32* meta, u32 rows, u32 count, u32 first, u32 bm) {
    __shared__ u32 sh[2048];
    __shared__ u32 wc_tot[8], wt_tot[8];
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 buckets = count + 1u, max_tiles = min(rows, (rows / bm) + buckets);
    u32* tiles = meta + 1u;
    u32* order = tiles + 3u * max_tiles;
    u32* counts = (buckets <= 1024u) ? sh : (order + rows);
    u32* cursor = (buckets <= 1024u) ? (sh + buckets) : (counts + buckets);
    for (u32 b = tid; b < buckets; b += 256u) counts[b] = 0u;
    prim::block_sync();
    for (u32 r = tid; r < rows; r += 256u) {
        u32 raw = ids[r];
        atomicAdd(counts + ((raw >= first && raw - first < count) ? (raw - first) : count), 1u);
    }
    prim::block_sync();
    u32 c_carry = 0u, t_carry = 0u;
    for (u32 base = 0u; base < buckets; base += 256u) {
        u32 b = base + tid;
        u32 c = (b < buckets) ? counts[b] : 0u;
        u32 nt_b = (c > 0u) ? ((c + bm - 1u) / bm) : 0u;
        u32 c_sc = c, t_sc = nt_b;
#pragma unroll
        for (u32 off = 1u; off < 32u; off <<= 1u) {
            u32 pc = __shfl_up_sync(0xFFFFFFFFu, c_sc, off);
            u32 pt = __shfl_up_sync(0xFFFFFFFFu, t_sc, off);
            if (lane >= off) { c_sc += pc; t_sc += pt; }
        }
        if (lane == 31u) { wc_tot[warp] = c_sc; wt_tot[warp] = t_sc; }
        prim::block_sync();
        if (warp == 0u) {
            u32 vc = (lane < 8u) ? wc_tot[lane] : 0u;
            u32 vt = (lane < 8u) ? wt_tot[lane] : 0u;
#pragma unroll
            for (u32 off = 1u; off < 8u; off <<= 1u) {
                u32 pc = __shfl_up_sync(0xFFFFFFFFu, vc, off);
                u32 pt = __shfl_up_sync(0xFFFFFFFFu, vt, off);
                if (lane >= off) { vc += pc; vt += pt; }
            }
            if (lane < 8u) { wc_tot[lane] = vc; wt_tot[lane] = vt; }
        }
        prim::block_sync();
        u32 c_pre = c_carry + c_sc - c + (warp > 0u ? wc_tot[warp - 1u] : 0u);
        u32 t_pre = t_carry + t_sc - nt_b + (warp > 0u ? wt_tot[warp - 1u] : 0u);
        if (b < buckets) {
            cursor[b] = c_pre;
            for (u32 i = 0u; i < nt_b; i++) {
                u32 off = i * bm;
                u32 t_idx = t_pre + i;
                tiles[3u * t_idx] = b;
                tiles[3u * t_idx + 1u] = c_pre + off;
                tiles[3u * t_idx + 2u] = min(bm, c - off);
            }
        }
        c_carry += wc_tot[7];
        t_carry += wt_tot[7];
        if (base + 256u < buckets) prim::block_sync();
    }
    if (tid == 0u) meta[0] = t_carry;
    prim::block_sync();
    for (u32 r = tid; r < rows; r += 256u) {
        u32 raw = ids[r];
        u32 b = (raw >= first && raw - first < count) ? (raw - first) : count;
        order[atomicAdd(cursor + b, 1u)] = r;
    }
}

template <u32 NT>
static __device__ __forceinline__ bool ptr_pf_start(
    const u8* w, const u32* meta, trellis::y_t* out, u32 rows, u32 n, u32 k, u32 count, u32 first,
    u32 bits, u32& ob, u32& raw, u32& nr, u32& ek, const u8*& mat, u32 sm_rids[32]) {
    ob = blockIdx.x;
    u32 t = blockIdx.y, tid = threadIdx.x;
    if (ob >= (n >> 7u) || t >= meta[0]) return false;
    const u32* tiles = meta + 1u;
    const u32* order = tiles + 3u * min(rows, (rows / (8u * NT)) + count + 1u);
    u32 b = tiles[3u * t], off = tiles[3u * t + 1u];
    nr = tiles[3u * t + 2u];
    if (tid < nr) sm_rids[tid] = order[off + tid];
    prim::block_sync();
    if (b >= count) {
        for (u32 r = tid >> 7u; r < nr; r += 2u) {
            trellis::store_y(out, u64(sm_rids[r]) * n + (ob << 7u) + (tid & 127u), 0.0f);
        }
        return false;
    }
    raw = first + b;
    if (bits != 0u && tid == 0u && ob == 0u && (t == 0u || tiles[3u * (t - 1u)] != b)) {
        trellis::note_hit(w, b);
    }
    mat = ptr_mat(w, n, k, bits, b, ek);
    return true;
}

template <u32 K, u32 BOOK, u32 NT, bool TURNED>
static __device__ __forceinline__ void ptr_pf_body(
    const trellis::x_t* x, const u8* w, const u8* mat, const float* su, const float* sv,
    const trellis::o_t* extra, trellis::y_t* out, u32 n, u32 k, u32 repeat, u32 post, float cap,
    u32 raw, u32 ob, u32 nr, dtr_smem& sm, u32 sm_rids[32]) {
    u32 tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u;
    float acc[NT][4];
    mma_tile<K, BOOK, NT, TURNED>(x, w, mat, TURNED ? (su + u64(raw) * k) : nullptr, 0u, k >> 7u,
                                  ob, n, k, nr, [&](u32 r) { return sm_rids[r] / repeat; }, sm,
                                  acc);
    u32 col = (j << 4u) + (lane >> 2u), c = lane & 3u;
    if constexpr (!TURNED) {
#pragma unroll
        for (u32 ti = 0u; ti < NT; ti++) {
            u32 lr = (ti << 3u) + (c << 1u);
            if (lr < nr) {
                u64 at = u64(sm_rids[lr]) * n + (ob << 7u) + col;
                trellis::store_y(out, at, acc[ti][0]); trellis::store_y(out, at + 8u, acc[ti][2]);
            }
            if (lr + 1u < nr) {
                u64 at = u64(sm_rids[lr + 1u]) * n + (ob << 7u) + col;
                trellis::store_y(out, at, acc[ti][1]); trellis::store_y(out, at + 8u, acc[ti][3]);
            }
        }
    } else {
        stage_acc<NT>(acc, nr, col, c, sm.out);
        u32 base = (ob << 7u) + (lane << 2u);
        for (u32 r = j; r < nr; r += 8u) {
            u32 row_id = sm_rids[r];
            float v[4];
            trellis::load4(&sm.out[r][lane << 2u], v);
            trellis::picked_post(v, sv, n, raw, row_id, base, post, cap,
                                 [&](u64 oe, float ex[4]) { trellis::load_o4(extra + oe, ex); });
            trellis::store_y4(out + u64(row_id) * n + base, make_float4(v[0], v[1], v[2], v[3]));
        }
    }
}

template <u32 NT, u32 K>
struct ptr_pf_pmcgx_run {
    static __device__ __noinline__ void run(
        const trellis::x_t* x, const u8* w, const u8* mat, const float* su, const float* sv,
        const trellis::o_t* extra, trellis::y_t* out, u32 n, u32 k, u32 repeat, u32 post, float cap,
        u32 raw, u32 ob, u32 nr, dtr_smem& sm, u32 sm_rids[32]) {
        ptr_pf_body<K, trellis::BOOK_PMCGX, NT, true>(x, w, mat, su, sv, extra, out, n, k, repeat,
                                                      post, cap, raw, ob, nr, sm, sm_rids);
    }
};

template <u32 NT>
struct ptr_pf_run {
    template <u32 K, u32 BOOK>
    struct at {
        static __device__ __noinline__ void run(
            const trellis::x_t* x, const u8* w, const u8* mat, const float* su, const float* sv,
            const trellis::o_t* extra, trellis::y_t* out, u32 n, u32 k, u32 repeat, u32 turned,
            u32 post, float cap, u32 raw, u32 ob, u32 nr, dtr_smem& sm, u32 sm_rids[32]) {
            if (turned != 0u) {
                ptr_pf_body<K, BOOK, NT, true>(x, w, mat, su, sv, extra, out, n, k, repeat, post,
                                               cap, raw, ob, nr, sm, sm_rids);
            } else {
                ptr_pf_body<K, BOOK, NT, false>(x, w, mat, su, sv, extra, out, n, k, repeat, 0u,
                                                0.0f, raw, ob, nr, sm, sm_rids);
            }
        }
    };
};

#define PTR_PF_ARGS                                                                           \
    const trellis::x_t* x, const u8* w, const u32* meta, const float* su, const float* sv,    \
    const trellis::o_t* extra, trellis::y_t* out, u32 rows, u32 n, u32 k, u32 count,          \
    u32 repeat, u32 first, u32 bits, u32 book, u32 turned, u32 post, float cap
#define PTR_PF_FAST(NAME, K, NT, BLK)                                                         \
    extern "C" __global__ __launch_bounds__(256, BLK) void NAME(PTR_PF_ARGS) {                \
        (void)bits; (void)book; (void)turned; __shared__ dtr_smem sm; __shared__ u32 r[32];   \
        u32 ob, raw, nr, ek; const u8* mat;                                                   \
        if (!ptr_pf_start<NT>(w, meta, out, rows, n, k, count, first, K, ob, raw, nr, ek,     \
                              mat, r)) return;                                                \
        ptr_pf_body<K, trellis::BOOK_PMCGX, NT, true>(x, w, mat, su, sv, extra, out, n, k,    \
                                                      repeat, post, cap, raw, ob, nr, sm, r); \
    }
#define PTR_PF_PMCGX(NAME, NT, BLK)                                                           \
    extern "C" __global__ __launch_bounds__(256, BLK) void NAME(PTR_PF_ARGS) {                \
        (void)book; (void)turned; __shared__ dtr_smem sm; __shared__ u32 r[32];               \
        u32 ob, raw, nr, ek; const u8* mat;                                                   \
        if (!ptr_pf_start<NT>(w, meta, out, rows, n, k, count, first, bits, ob, raw, nr, ek,  \
                              mat, r)) return;                                                \
        if (ek == 2u) ptr_pf_pmcgx_run<NT, 2u>::run(x, w, mat, su, sv, extra, out, n, k,      \
                                                    repeat, post, cap, raw, ob, nr, sm, r);   \
        else if (ek == 3u) ptr_pf_pmcgx_run<NT, 3u>::run(x, w, mat, su, sv, extra, out, n, k, \
                                                         repeat, post, cap, raw, ob, nr, sm,  \
                                                         r);                                  \
        else ptr_pf_pmcgx_run<NT, 4u>::run(x, w, mat, su, sv, extra, out, n, k,               \
                                           repeat, post, cap, raw, ob, nr, sm, r);            \
    }
#define PTR_PF_GEN(NAME, NT)                                                                  \
    extern "C" __global__ __launch_bounds__(256, DTR_GEN_BLK) void NAME(PTR_PF_ARGS) {        \
        __shared__ dtr_smem sm; __shared__ u32 r[32];                                         \
        u32 ob, raw, nr, ek; const u8* mat;                                                   \
        if (!ptr_pf_start<NT>(w, meta, out, rows, n, k, count, first, bits, ob, raw, nr, ek,  \
                              mat, r)) return;                                                \
        trellis_dispatch<ptr_pf_run<NT>::at>(ek, book, x, w, mat, su, sv, extra, out, n, k,   \
                                             repeat, turned, post, cap, raw, ob, nr, sm, r);  \
    }

PTR_PF_FAST(ptr_pf1_t, 3u, 1u, DTR_T1_BLK)
PTR_PF_FAST(ptr_pf2_t, 3u, 2u, DTR_T2_BLK)
PTR_PF_FAST(ptr_pf4_t, 3u, 4u, DTR_T4_BLK)
PTR_PF_FAST(ptr_pf1_k4_t, 4u, 1u, DTR_T1_BLK)
PTR_PF_FAST(ptr_pf2_k4_t, 4u, 2u, DTR_T2_BLK)
PTR_PF_FAST(ptr_pf4_k4_t, 4u, 4u, DTR_T4_BLK)
PTR_PF_PMCGX(ptr_pf1_pmcgx_t, 1u, DTR_T1_BLK)
PTR_PF_PMCGX(ptr_pf2_pmcgx_t, 2u, DTR_T2_BLK)
PTR_PF_PMCGX(ptr_pf4_pmcgx_t, 4u, DTR_T4_BLK)
PTR_PF_GEN(ptr_pf1_gen, 1u)
PTR_PF_GEN(ptr_pf2_gen, 2u)
PTR_PF_GEN(ptr_pf4_gen, 4u)

#endif
