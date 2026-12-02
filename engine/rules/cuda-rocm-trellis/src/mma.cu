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
#ifndef PTR_EVICT
#define PTR_EVICT 1
#endif
#ifndef PTR_RED_MIN_BLOCKS
#define PTR_RED_MIN_BLOCKS 8
#endif

#if defined(TESSERA_CUDA)

#if defined(PTR_ONLY_REDUCE)

// Sums picked split-K partials in order and applies picked epilogue.
extern "C" __global__ __launch_bounds__(32, PTR_RED_MIN_BLOCKS) void ptr_split_reduce(
    const float* part, const u32* ids, const float* sv, const trellis::o_t* extra,
    trellis::y_t* out, u32 rows, u32 n, u32 count, u32 first, u32 ks, u32 turned, u32 post,
    float cap) {
    u32 ob = blockIdx.x;
    u32 r = blockIdx.y;
    u32 nblk = n >> 7u;
    if (ob >= nblk || r >= rows) return;
    u32 lane = threadIdx.x;
    u32 base = (ob << 7u) + (lane << 2u);
    u32 raw = ids[r];
    if (raw < first || raw - first >= count) {
        trellis::store_y4(out + u64(r) * n + base, make_float4(0.0f, 0.0f, 0.0f, 0.0f));
        return;
    }
    const float* pb = part + (u64(r) * nblk + ob) * ks * 128u + (lane << 2u);
    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (u32 p = 0u; p < ks; p++) {
        float4 w = trellis::ld_cg_f4(pb + u64(p) * 128u);
        v[0] += w.x; v[1] += w.y; v[2] += w.z; v[3] += w.w;
    }
    if (turned != 0u) {
        trellis::picked_post(v, sv, n, raw, r, base, post, cap,
                             [&](u64 oe, float ex[4]) { trellis::load_o4(extra + oe, ex); });
    }
    trellis::store_y4(out + u64(r) * n + base, make_float4(v[0], v[1], v[2], v[3]));
}

#else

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

template <u32 BOOK, u32 NT>
static __device__ __forceinline__ void scale_acc(float acc[NT][4]) {
    if constexpr (BOOK == trellis::BOOK_PMUL1X_F16) {
        constexpr float s = trellis::book_scale<BOOK>();
#pragma unroll
        for (u32 ti = 0u; ti < NT; ti++) {
            acc[ti][0] *= s; acc[ti][1] *= s; acc[ti][2] *= s; acc[ti][3] *= s;
        }
    }
}

template <u32 K2, u32 BOOK>
static __device__ __forceinline__ trellis::word_map trellis_map(u32 lane) {
    if constexpr (BOOK == trellis::BOOK_PMCGX || BOOK == trellis::BOOK_PMUL1X_F16) {
        return trellis::map_word_pair<K2>(lane);
    } else {
        return trellis::map_word<K2 / 2u>(lane);
    }
}

template <template <u32, u32> class Run, u32 BOOK, class... A>
static __device__ void trellis_by_bits(u32 k2, A&&... a) {
    if (k2 == 4u) Run<4u, BOOK>::run(static_cast<A&&>(a)...);
    else if (k2 == 6u) Run<6u, BOOK>::run(static_cast<A&&>(a)...);
    else Run<8u, BOOK>::run(static_cast<A&&>(a)...);
}

template <template <u32, u32> class Run, u32 BOOK, class... A>
static __device__ void trellis_k2_by_bits(u32 k2, A&&... a) {
    if (k2 == 3u) Run<3u, BOOK>::run(static_cast<A&&>(a)...);
    else if (k2 == 4u) Run<4u, BOOK>::run(static_cast<A&&>(a)...);
    else if (k2 == 5u) Run<5u, BOOK>::run(static_cast<A&&>(a)...);
    else if (k2 == 6u) Run<6u, BOOK>::run(static_cast<A&&>(a)...);
    else Run<8u, BOOK>::run(static_cast<A&&>(a)...);
}

// Legacy runtime dispatch for integer-bit codebooks.
template <template <u32, u32> class Run, class... A>
static __device__ void trellis_dispatch(u32 k2, u32 book, A&&... a) {
    if (book == trellis::BOOK_PMCGX) { trellis_by_bits<Run, trellis::BOOK_PMCGX>(k2, static_cast<A&&>(a)...); return; }
    if (book == trellis::BOOK_MUL1) { trellis_by_bits<Run, trellis::BOOK_MUL1>(k2, static_cast<A&&>(a)...); return; }
    if (book == trellis::BOOK_MCG) trellis_by_bits<Run, trellis::BOOK_MCG>(k2, static_cast<A&&>(a)...);
}

// Runtime dispatch for half-bit and pmul1x-f16 codebooks.
template <template <u32, u32> class Run, class... A>
static __device__ void trellis_k2_dispatch(u32 k2, u32 book, A&&... a) {
    if (book == trellis::BOOK_PMUL1X_F16) { trellis_k2_by_bits<Run, trellis::BOOK_PMUL1X_F16>(k2, static_cast<A&&>(a)...); return; }
    if (book == trellis::BOOK_PMCGX) trellis_k2_by_bits<Run, trellis::BOOK_PMCGX>(k2, static_cast<A&&>(a)...);
}

using dtr_smem = trellis::stage_smem<float[32][128]>;
using ptr_smem = trellis::stage_smem<float[128]>;

// Matrix `e` base pointer and half-bit width.
static __device__ __forceinline__ const u8* ptr_mat(
    const u8* w, u32 n, u32 k, u32 bits, u32 e, u32& ek) {
    if (bits == 0u) {
        const u8* meta = w + trellis::MIX_TABLE + u64(e) * trellis::MIX_ROW;
        ek = 2u * (*reinterpret_cast<const u32*>(meta + 8u));
        return w + *reinterpret_cast<const u64*>(meta);
    }
    ek = bits;
    if (trellis::word(w, 8u) & trellis::PAGED) {
        return w + *reinterpret_cast<const u64*>(w + trellis::TABLE + u64(e) * 8u);
    }
    return w + trellis::HEAD + u64(e) * u64(k >> 4u) * u64(n >> 4u) * u64(16u * bits);
}

#ifndef PTR_ONLY_SPLIT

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

template <u32 K2, u32 BOOK, u32 NT, bool TURNED, typename RowOf>
static __device__ __forceinline__ void mma_tile(
    const trellis::x_t* x, const u8* w, const u8* mat, const float* su, u32 ib0, u32 blk_per,
    u32 ob, u32 n, u32 k, u32 nr, RowOf row_of, dtr_smem& sm, float acc[NT][4]) {
    constexpr u32 TB = 16u * K2;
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
    trellis::blk_load_k2<K2, true>(gb, tid, aligned, nw);
    trellis::word_map wm = trellis_map<K2, BOOK>(lane);
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) acc[ti][0] = acc[ti][1] = acc[ti][2] = acc[ti][3] = 0.0f;
    for (u32 c0 = 0u; c0 < blk_per; c0 += CHUNK) {
        u32 nb = min(CHUNK, blk_per - c0);
        if (c0 > 0u) prim::block_sync();
        u32 wpb = (nb <= 2u) ? (8u / nb) : 2u, b = j / wpb, r_base = j - b * wpb;
        if (b < nb && r_base < nr) {
            u32 col = ((ib0 + c0 + b) << 7u) + (lane << 2u);
            float sc[4];
            if constexpr (TURNED) trellis::load4(su + col, sc);
            for (u32 r = r_base; r < nr; r += wpb) {
                stage_row<TURNED>(x + u64(row_of(r)) * k + col, sc,
                                  sm.k.btab + ((r >> 3u) * nb + b) * 512u, r & 7u, lane);
            }
        }
        trellis::blk_stream_k2<K2, BOOK, NT, true>(gb, sG, c0, nb, blk_per, tid, j, aligned, wm, nw,
                                                   sm.k.wtiles, sm.k.btab + (lane << 1u),
                                                   nb * 512u, acc);
    }
    scale_acc<BOOK, NT>(acc);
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

#if !defined(MMA_ONLY_KIND) || MMA_ONLY_KIND == 1
#if !defined(MMA_ONLY_K2_GEN)
DTR_DEF(dtr_k4_t1s, 8u, trellis::BOOK_MCG, 1u, true, true, DTR_T1_BLK)
DTR_DEF(dtr_k4_t1, 8u, trellis::BOOK_MCG, 1u, true, false, DTR_T1_BLK)
DTR_DEF(dtr_k4_p1s, 8u, trellis::BOOK_MCG, 1u, false, true, DTR_T1_BLK)
DTR_DEF(dtr_k4_p1, 8u, trellis::BOOK_MCG, 1u, false, false, DTR_T1_BLK)
DTR_DEF(dtr_k4_t2s, 8u, trellis::BOOK_MCG, 2u, true, true, DTR_T2_BLK)
DTR_DEF(dtr_k4_t2, 8u, trellis::BOOK_MCG, 2u, true, false, DTR_T2_BLK)
DTR_DEF(dtr_k4_t4s, 8u, trellis::BOOK_MCG, 4u, true, true, DTR_T4_BLK)
DTR_DEF(dtr_k4_t4, 8u, trellis::BOOK_MCG, 4u, true, false, DTR_T4_BLK)

#define DTR_GEN_DEF(NAME, NT)                                                                 \
    extern "C" __global__ __launch_bounds__(256, DTR_GEN_BLK) void NAME(                      \
        const trellis::x_t* x, const u8* w, const float* suh, const float* svh,               \
        trellis::y_t* out, u32 m, u32 n, u32 k, u32 ks, u32 bits, u32 book, u32 turned,       \
        float* part, u32* cnt) {                                                              \
        __shared__ dtr_smem sm;                                                               \
        __shared__ u32 is_last;                                                               \
        trellis_dispatch<dtr_run<NT>::at>(2u * bits, book, x, w, suh, svh, out, part, cnt, m, \
                                          n, k, ks, turned, sm, is_last);                     \
    }

// Generic dense trellis matmul, 8, 16 or 32 rows.
DTR_GEN_DEF(dtr_gen1, 1u)
DTR_GEN_DEF(dtr_gen2, 2u)
DTR_GEN_DEF(dtr_gen4, 4u)
#else
#define DTR_K2_DEF(NAME, NT)                                                                  \
    extern "C" __global__ __launch_bounds__(256, DTR_GEN_BLK) void NAME(                      \
        const trellis::x_t* x, const u8* w, const float* suh, const float* svh,               \
        trellis::y_t* out, u32 m, u32 n, u32 k, u32 ks, u32 k2, u32 book, u32 turned,         \
        float* part, u32* cnt) {                                                              \
        __shared__ dtr_smem sm;                                                               \
        __shared__ u32 is_last;                                                               \
        trellis_k2_dispatch<dtr_run<NT>::at>(k2, book, x, w, suh, svh, out, part, cnt, m, n,  \
                                             k, ks, turned, sm, is_last);                     \
    }

DTR_K2_DEF(dtr_k2_gen1, 1u)
DTR_K2_DEF(dtr_k2_gen2, 2u)
DTR_K2_DEF(dtr_k2_gen4, 4u)
#endif
#endif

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

#endif // !PTR_ONLY_SPLIT

template <u32 K2, u32 BOOK, bool TURNED>
static __device__ __forceinline__ void ptr_accum(
    const trellis::x_t* x, const u8* w, const u8* mat, const float* su, u32 n, u32 k, u32 repeat,
    u32 raw, u32 ob, u32 r, u32 ib0, u32 ib1, ptr_smem& sm, float acc[1][4]) {
    constexpr u32 TB = 16u * K2;
    constexpr u32 CHUNK = PTR_CHUNK;
    constexpr bool EVICT = PTR_EVICT != 0;
    u32 tid = threadIdx.x;
    u32 lane = tid & 31u;
    u32 j = tid >> 5u;
    bool input_side = (trellis::word(w, 8u) & trellis::SIDE_MASK) == trellis::INPUT_SIDE;
    u64 local = input_side ? (u64(ob) * 64u) : (u64(ob) * (k >> 1u));
    u64 sG = (input_side ? u64(n >> 1u) : 64ull) * u64(TB);
    const u8* gb = mat + local * TB + u64(ib0) * sG;
    bool aligned = (reinterpret_cast<u64>(gb) & 15ull) == 0ull;
    u32 nw[8];
    trellis::blk_load_k2<K2, EVICT>(gb, tid, aligned, nw);
    trellis::word_map wm = trellis_map<K2, BOOK>(lane);
    acc[0][0] = 0.0f; acc[0][1] = 0.0f; acc[0][2] = 0.0f; acc[0][3] = 0.0f;
    const trellis::x_t* xr = x + u64(r / repeat) * k;
    const float* sur = TURNED ? (su + u64(raw) * k) : nullptr;
    for (u32 c0 = ib0; c0 < ib1; c0 += CHUNK) {
        u32 nb = min(CHUNK, ib1 - c0);
        if (c0 > ib0) prim::block_sync();
        if (j < nb) {
            u32 col = ((c0 + j) << 7u) + (lane << 2u);
            float sc[4];
            if constexpr (TURNED) trellis::load4(sur + col, sc);
            stage_row<TURNED>(xr + col, sc, sm.k.btab + j * 512u, 0u, lane);
        }
        trellis::blk_stream_k2<K2, BOOK, 1u, EVICT>(gb, sG, c0, nb, ib1, tid, j, aligned, wm, nw,
                                                    sm.k.wtiles, sm.k.btab + (lane << 1u),
                                                    nb * 512u, acc);
    }
    scale_acc<BOOK, 1u>(acc);
}

template <u32 K2, u32 BOOK, bool TURNED>
static __device__ __forceinline__ void ptr_body(
    const trellis::x_t* x, const u8* w, const u8* mat, const float* su, const float* sv,
    const trellis::o_t* extra, trellis::y_t* out, u32 n, u32 k, u32 repeat, u32 post, float cap,
    u32 raw, u32 ob, u32 r, ptr_smem& sm) {
    u32 tid = threadIdx.x;
    u32 lane = tid & 31u;
    u32 j = tid >> 5u;
    float acc[1][4];
    ptr_accum<K2, BOOK, TURNED>(x, w, mat, su, n, k, repeat, raw, ob, r, 0u, k >> 7u, sm, acc);
    trellis::picked_epilogue<TURNED>(
        sm.out, acc[0][0], acc[0][2], sv, n, post, cap, raw, ob, r, j, lane,
        [&](u64 off, float ex[4]) { trellis::load_o4(extra + off, ex); },
        [&](u64 at, float val) { trellis::store_y(out, at, val); },
        [&](u64 at, float4 val) { trellis::store_y4(out + at, val); });
}

#ifdef PTR_ONLY_SPLIT

static __device__ __forceinline__ bool ptr_split_start(
    const u8* w, const u32* ids, u32 rows, u32 n, u32 k, u32 count, u32 first, u32 bits, u32 ks,
    u32& ob, u32& p, u32& r, u32& raw, u32& ek, const u8*& mat) {
    u32 bx = blockIdx.x;
    ob = bx / ks;
    p = bx - ob * ks;
    r = blockIdx.y;
    if (ob >= (n >> 7u) || r >= rows) return false;
    raw = ids[r];
    if (raw < first || raw - first >= count) return false;
    u32 e = raw - first;
    if (bits != 0u && threadIdx.x == 0u && ob == 0u && p == 0u) trellis::note_hit(w, e);
    mat = ptr_mat(w, n, k, bits, e, ek);
    return true;
}

template <u32 K2, u32 BOOK, bool TURNED>
static __device__ __forceinline__ void ptr_split_body(
    const trellis::x_t* x, const u8* w, const u8* mat, const float* su, float* part, u32 n, u32 k,
    u32 repeat, u32 ks, u32 raw, u32 ob, u32 p, u32 r, ptr_smem& sm) {
    u32 blk_per = k >> 7u;
    u32 ib0 = (p * blk_per) / ks;
    u32 ib1 = ((p + 1u) * blk_per) / ks;
    if (ib0 >= ib1) return;
    float acc[1][4];
    ptr_accum<K2, BOOK, TURNED>(x, w, mat, su, n, k, repeat, raw, ob, r, ib0, ib1, sm, acc);
    u32 tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u;
    u32 col = (j << 4u) + (lane >> 2u), c = lane & 3u;
    prim::block_sync();
    if (c == 0u) {
        sm.out[col] = acc[0][0];
        sm.out[col + 8u] = acc[0][2];
    }
    prim::block_sync();
    if (j == 0u) {
        u32 nblk = n >> 7u;
        float* dst = part + ((u64(r) * nblk + ob) * ks + p) * 128u + (lane << 2u);
        *reinterpret_cast<float4*>(dst) =
            *reinterpret_cast<const float4*>(sm.out + (lane << 2u));
    }
}

template <u32 K2, u32 BOOK>
struct ptr_split_run {
    static __device__ __noinline__ void run(
        const trellis::x_t* x, const u8* w, const u8* mat, const float* su, float* part, u32 n,
        u32 k, u32 repeat, u32 turned, u32 ks, u32 raw, u32 ob, u32 p, u32 r, ptr_smem& sm) {
        if (turned != 0u) {
            ptr_split_body<K2, BOOK, true>(x, w, mat, su, part, n, k, repeat, ks, raw, ob, p, r,
                                           sm);
        } else {
            ptr_split_body<K2, BOOK, false>(x, w, mat, su, part, n, k, repeat, ks, raw, ob, p, r,
                                            sm);
        }
    }
};

template <u32 K2>
static __device__ __noinline__ void ptr_pmcgx_split_call(
    const trellis::x_t* x, const u8* w, const u8* mat, const float* su, float* part, u32 n, u32 k,
    u32 repeat, u32 ks, u32 raw, u32 ob, u32 p, u32 r, ptr_smem& sm) {
    ptr_split_body<K2, trellis::BOOK_PMCGX, true>(x, w, mat, su, part, n, k, repeat, ks, raw, ob,
                                                  p, r, sm);
}

#if PTR_K3_MIN_BLOCKS > 4
#define PTR_SK_K3_BLK 4
#else
#define PTR_SK_K3_BLK PTR_K3_MIN_BLOCKS
#endif
#if PTR_GEN_MIN_BLOCKS > 4
#define PTR_SK_GEN_BLK 4
#else
#define PTR_SK_GEN_BLK PTR_GEN_MIN_BLOCKS
#endif

#define PTR_PMCGX_SK_DEF(NAME, K2)                                                                \
    extern "C" __global__ __launch_bounds__(256, PTR_SK_K3_BLK) void NAME(                        \
        const trellis::x_t* x, const u8* w, const u32* ids, const float* su, float* part,         \
        u32 rows, u32 n, u32 k, u32 count, u32 repeat, u32 first, u32 bits, u32 book, u32 turned, \
        u32 ks) {                                                                                 \
        (void)bits;                                                                               \
        (void)book;                                                                               \
        (void)turned;                                                                             \
        __shared__ ptr_smem sm;                                                                   \
        u32 ob, p, r, raw, ek;                                                                    \
        const u8* mat;                                                                            \
        if (!ptr_split_start(w, ids, rows, n, k, count, first, K2, ks, ob, p, r, raw, ek, mat))   \
            return;                                                                               \
        ptr_split_body<K2, trellis::BOOK_PMCGX, true>(x, w, mat, su, part, n, k, repeat, ks, raw, \
                                                      ob, p, r, sm);                              \
    }

PTR_PMCGX_SK_DEF(ptr_k3_pmcgx_sk_t, 6u)
PTR_PMCGX_SK_DEF(ptr_k4_pmcgx_sk_t, 8u)
#undef PTR_PMCGX_SK_DEF

extern "C" __global__ __launch_bounds__(256, PTR_SK_K3_BLK) void ptr_pmcgx_sk_t(
    const trellis::x_t* x, const u8* w, const u32* ids, const float* su, float* part, u32 rows,
    u32 n, u32 k, u32 count, u32 repeat, u32 first, u32 bits, u32 book, u32 turned, u32 ks) {
    (void)book;
    (void)turned;
    __shared__ ptr_smem sm;
    u32 ob, p, r, raw, ek;
    const u8* mat;
    if (!ptr_split_start(w, ids, rows, n, k, count, first, 2u * bits, ks, ob, p, r, raw, ek, mat))
        return;
    if (ek == 4u) {
        ptr_pmcgx_split_call<4u>(x, w, mat, su, part, n, k, repeat, ks, raw, ob, p, r, sm);
    } else if (ek == 6u) {
        ptr_pmcgx_split_call<6u>(x, w, mat, su, part, n, k, repeat, ks, raw, ob, p, r, sm);
    } else {
        ptr_pmcgx_split_call<8u>(x, w, mat, su, part, n, k, repeat, ks, raw, ob, p, r, sm);
    }
}

extern "C" __global__ __launch_bounds__(256, PTR_SK_GEN_BLK) void ptr_gen_sk(
    const trellis::x_t* x, const u8* w, const u32* ids, const float* su, float* part, u32 rows,
    u32 n, u32 k, u32 count, u32 repeat, u32 first, u32 bits, u32 book, u32 turned, u32 ks) {
    __shared__ ptr_smem sm;
    u32 ob, p, r, raw, ek;
    const u8* mat;
    if (!ptr_split_start(w, ids, rows, n, k, count, first, 2u * bits, ks, ob, p, r, raw, ek, mat))
        return;
    trellis_dispatch<ptr_split_run>(ek, book, x, w, mat, su, part, n, k, repeat, turned, ks, raw,
                                    ob, p, r, sm);
}

#else // !PTR_ONLY_SPLIT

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

#if !defined(MMA_ONLY_KIND) || MMA_ONLY_KIND == 2
#if !defined(MMA_ONLY_K2_GEN)
// Fast specialized PMCGX rotated picked expert matmuls.
PTR_PMCGX_DEF(ptr_k3_pmcgx_t, 6u)
PTR_PMCGX_DEF(ptr_k4_pmcgx_t, 8u)
#undef PTR_PMCGX_DEF

// Rotated PMCGX picked expert matmul for mixed or legacy widths.
extern "C" __global__ __launch_bounds__(256, PTR_K3_MIN_BLOCKS) void ptr_pmcgx_t(
    const trellis::x_t* x, const u8* w, const u32* ids, const float* su, const float* sv,
    const trellis::o_t* extra, trellis::y_t* out, u32 rows, u32 n, u32 k, u32 count, u32 repeat,
    u32 first, u32 bits, u32 book, u32 turned, u32 post, float cap) {
    (void)book;
    (void)turned;
    __shared__ ptr_smem sm;
    u32 ob, r, raw, ek;
    const u8* mat;
    if (!ptr_start(w, ids, out, rows, n, k, count, first, 2u * bits, ob, r, raw, ek, mat)) return;
    if (ek == 4u) {
        ptr_pmcgx_call<4u>(x, w, mat, su, sv, extra, out, n, k, repeat, post, cap, raw, ob, r, sm);
    } else if (ek == 6u) {
        ptr_pmcgx_call<6u>(x, w, mat, su, sv, extra, out, n, k, repeat, post, cap, raw, ob, r, sm);
    } else {
        ptr_pmcgx_call<8u>(x, w, mat, su, sv, extra, out, n, k, repeat, post, cap, raw, ob, r, sm);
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
    if (!ptr_start(w, ids, out, rows, n, k, count, first, 2u * bits, ob, r, raw, ek, mat)) return;
    trellis_dispatch<ptr_run>(ek, book, x, w, mat, su, sv, extra, out, n, k, repeat, turned, post,
                              cap, raw, ob, r, sm);
}
#else
// Picked trellis expert matmul for half-bit and pmul1x-f16 forms.
extern "C" __global__ __launch_bounds__(256, PTR_GEN_MIN_BLOCKS) void ptr_k2_gen(
    const trellis::x_t* x, const u8* w, const u32* ids, const float* su, const float* sv,
    const trellis::o_t* extra, trellis::y_t* out, u32 rows, u32 n, u32 k, u32 count, u32 repeat,
    u32 first, u32 k2, u32 book, u32 turned, u32 post, float cap) {
    __shared__ ptr_smem sm;
    u32 ob, r, raw, ek;
    const u8* mat;
    if (!ptr_start(w, ids, out, rows, n, k, count, first, k2, ob, r, raw, ek, mat)) return;
    trellis_k2_dispatch<ptr_run>(ek, book, x, w, mat, su, sv, extra, out, n, k, repeat, turned,
                                 post, cap, raw, ob, r, sm);
}
#endif
#endif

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
template <u32 NT>
static __device__ void ptr_pf_pmcgx_go(
    const trellis::x_t* x, const u8* w, const u8* mat, const float* su, const float* sv,
    const trellis::o_t* extra, trellis::y_t* out, u32 n, u32 k, u32 repeat, u32 post, float cap,
    u32 raw, u32 ob, u32 nr, u32 ek, dtr_smem& sm, u32* r) {
    if (ek == 4u) ptr_pf_pmcgx_run<NT, 4u>::run(x, w, mat, su, sv, extra, out, n, k, repeat, post, cap, raw, ob, nr, sm, r);
    else if (ek == 6u) ptr_pf_pmcgx_run<NT, 6u>::run(x, w, mat, su, sv, extra, out, n, k, repeat, post, cap, raw, ob, nr, sm, r);
    else ptr_pf_pmcgx_run<NT, 8u>::run(x, w, mat, su, sv, extra, out, n, k, repeat, post, cap, raw, ob, nr, sm, r);
}

#define PTR_PF_PMCGX(NAME, NT, BLK)                                                           \
    extern "C" __global__ __launch_bounds__(256, BLK) void NAME(PTR_PF_ARGS) {                \
        (void)book; (void)turned; __shared__ dtr_smem sm; __shared__ u32 r[32];               \
        u32 ob, raw, nr, ek; const u8* mat;                                                   \
        if (!ptr_pf_start<NT>(w, meta, out, rows, n, k, count, first, 2u * bits, ob, raw, nr, \
                              ek, mat, r)) return;                                            \
        ptr_pf_pmcgx_go<NT>(x, w, mat, su, sv, extra, out, n, k, repeat, post, cap, raw, ob,  \
                            nr, ek, sm, r);                                                   \
    }
#define PTR_PF_GEN(NAME, NT)                                                                  \
    extern "C" __global__ __launch_bounds__(256, DTR_GEN_BLK) void NAME(PTR_PF_ARGS) {        \
        __shared__ dtr_smem sm; __shared__ u32 r[32];                                         \
        u32 ob, raw, nr, ek; const u8* mat;                                                   \
        if (!ptr_pf_start<NT>(w, meta, out, rows, n, k, count, first, 2u * bits, ob, raw, nr, \
                              ek, mat, r)) return;                                            \
        trellis_dispatch<ptr_pf_run<NT>::at>(ek, book, x, w, mat, su, sv, extra, out, n, k,   \
                                             repeat, turned, post, cap, raw, ob, nr, sm, r);  \
    }
#define PTR_PF_K2_GEN(NAME, NT)                                                               \
    extern "C" __global__ __launch_bounds__(256, DTR_GEN_BLK) void NAME(PTR_PF_ARGS) {        \
        __shared__ dtr_smem sm; __shared__ u32 r[32];                                         \
        u32 ob, raw, nr, ek; const u8* mat;                                                   \
        if (!ptr_pf_start<NT>(w, meta, out, rows, n, k, count, first, bits, ob, raw, nr, ek,  \
                              mat, r)) return;                                                \
        trellis_k2_dispatch<ptr_pf_run<NT>::at>(ek, book, x, w, mat, su, sv, extra, out, n,   \
                                                k, repeat, turned, post, cap, raw, ob, nr,    \
                                                sm, r);                                       \
    }

#if !defined(MMA_ONLY_KIND) || MMA_ONLY_KIND == 3
#if !defined(MMA_ONLY_K2_GEN)
PTR_PF_FAST(ptr_pf1_t, 6u, 1u, DTR_T1_BLK)
PTR_PF_FAST(ptr_pf2_t, 6u, 2u, DTR_T2_BLK)
PTR_PF_FAST(ptr_pf4_t, 6u, 4u, DTR_T4_BLK)
PTR_PF_FAST(ptr_pf1_k4_t, 8u, 1u, DTR_T1_BLK)
PTR_PF_FAST(ptr_pf2_k4_t, 8u, 2u, DTR_T2_BLK)
PTR_PF_FAST(ptr_pf4_k4_t, 8u, 4u, DTR_T4_BLK)
PTR_PF_PMCGX(ptr_pf1_pmcgx_t, 1u, DTR_T1_BLK)
PTR_PF_PMCGX(ptr_pf2_pmcgx_t, 2u, DTR_T2_BLK)
PTR_PF_PMCGX(ptr_pf4_pmcgx_t, 4u, DTR_T4_BLK)
PTR_PF_GEN(ptr_pf1_gen, 1u)
PTR_PF_GEN(ptr_pf2_gen, 2u)
PTR_PF_GEN(ptr_pf4_gen, 4u)
#else
PTR_PF_K2_GEN(ptr_pf1_k2_gen, 1u)
PTR_PF_K2_GEN(ptr_pf2_k2_gen, 2u)
PTR_PF_K2_GEN(ptr_pf4_k2_gen, 4u)
#endif
#endif

#endif // !PTR_ONLY_SPLIT
#endif // !PTR_ONLY_REDUCE
#endif
