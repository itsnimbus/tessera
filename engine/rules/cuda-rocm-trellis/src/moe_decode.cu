#include <tessera/1/core>
#include <tessera/1/trellis>

#if defined(TESSERA_CUDA)

using namespace tessera;

namespace {
constexpr u32 DEC_GROUPED = 1u << 0u;
#if !defined(DEC_ONLY_KIND) || DEC_ONLY_KIND == 1
constexpr u32 DEC_X_BF16 = 1u << 1u;
constexpr u32 DEC_HAS_SIGNS_IN = 1u << 2u;
constexpr u32 DEC_SIGNS_IN_BF16 = 1u << 3u;
constexpr u32 DEC_X_ROUND_BF16 = 1u << 4u;
constexpr u32 DEC_UP_SOFTCAP = 1u << 5u;
constexpr u32 DEC_UP_Y_BF16 = 1u << 6u;
constexpr u32 DEC_GATE_SOFTCAP = 1u << 7u;
constexpr u32 DEC_INNER_BF16 = 1u << 8u;
#endif
#if !defined(DEC_ONLY_KIND) || DEC_ONLY_KIND == 2 || DEC_ONLY_KIND == 3
constexpr u32 DEC_HAS_SIGNS_OUT = 1u << 3u;
constexpr u32 DEC_SIGNS_OUT_BF16 = 1u << 4u;
constexpr u32 DEC_DOWN_Y_BF16 = 1u << 5u;
constexpr u32 DEC_W_BF16 = 1u << 6u;
constexpr u32 DEC_ZERO_PHASE = 1u << 24u;
#endif
}  // namespace

#ifndef DEC_THREADS
#define DEC_THREADS 256
#endif
#ifndef DEC_K3_BLK
#define DEC_K3_BLK 4
#endif
#ifndef DEC_FC1_K3_BLK
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1200
#define DEC_FC1_K3_BLK 3
#else
#define DEC_FC1_K3_BLK 4
#endif
#endif
#ifndef DEC_PMCGX_BLK
#define DEC_PMCGX_BLK 2
#endif
#ifndef DEC_GEN_BLK
#define DEC_GEN_BLK 2
#endif

template <u32 WT_WORDS>
union alignas(16) dec_fc1_smem {
    struct {
        u32 btab[2048];
        u32 wtiles[2][WT_WORDS];
    } k;
    float out[8][128];
};

template <u32 WT_WORDS>
union alignas(16) dec_down_smem {
    struct {
        u32 wtiles[2][WT_WORDS];
        u32 btab[2][512];
    } k;
    float out[8][128];
};

static __device__ __forceinline__ u32 dec_btab_words(bool grouped) {
    return grouped ? 512u : 64u;
}

static __device__ __forceinline__ void dec_load4(const void* p, u64 off, bool bf16, float v[4]) {
    if (bf16) trellis::load_e4(reinterpret_cast<const u16*>(p) + off, v);
    else trellis::load_e4(reinterpret_cast<const float*>(p) + off, v);
}

template <u32 BOOK>
static __device__ __forceinline__ void dec_scale_acc(float acc[1][4]) {
    if constexpr (BOOK == trellis::BOOK_PMUL1X_F16) {
        constexpr float s = trellis::book_scale<BOOK>();
        acc[0][0] *= s;
        acc[0][1] *= s;
        acc[0][2] *= s;
        acc[0][3] *= s;
    }
}

template <u32 K2, u32 BOOK>
static __device__ __forceinline__ trellis::word_map dec_map(u32 lane) {
    if constexpr (BOOK == trellis::BOOK_PMCGX || BOOK == trellis::BOOK_PMUL1X_F16) {
        return trellis::map_word_pair<K2>(lane);
    } else {
        return trellis::map_word<K2 / 2u>(lane);
    }
}

static __device__ __forceinline__ const u8* dec_mat(
    const u8* w, u32 n, u32 k, u32 k2, u32 e, u32& ek) {
    if (k2 == 0u) {
        const u8* row = w + trellis::MIX_TABLE + u64(e) * trellis::MIX_ROW;
        ek = 2u * (*reinterpret_cast<const u32*>(row + 8u));
        return w + *reinterpret_cast<const u64*>(row);
    }
    ek = k2;
    if (trellis::word(w, 8u) & trellis::PAGED) {
        return w + *reinterpret_cast<const u64*>(w + trellis::TABLE + u64(e) * 8u);
    }
    return w + trellis::HEAD + u64(e) * u64(k >> 4u) * u64(n >> 4u) * u64(16u * k2);
}

struct dec_slot {
    u32 b, raw, row0, nr, ek;
    const u8* mat;
};

static __device__ __forceinline__ bool dec_resolve_slot(
    const u8* w, const u32* meta, u32 slot, bool mark_hit, u32 total_rows, u32 n, u32 k, u32 count,
    u32 first, u32 k2, bool grouped, u32 sm_rids[8], dec_slot& ds) {
    u32 tid = threadIdx.x;
    if (grouped) {
        if (slot >= meta[0]) return false;
        u32 max_t = min(total_rows, (total_rows >> 3u) + count + 1u);
        const u32* td = meta + 1u + 3u * slot;
        u32 b = td[0];
        if (b >= count) return false;
        u32 off = td[1];
        u32 nr = td[2];
        const u32* rids = meta + 1u + 3u * max_t + off;
        if (tid < nr) sm_rids[tid] = rids[tid];
        prim::block_sync();
        ds.b = b;
        ds.raw = first + b;
        ds.row0 = off;
        ds.nr = nr;
        if (k2 != 0u && mark_hit && tid == 0u && (slot == 0u || td[-3] != b)) {
            trellis::note_hit(w, b);
        }
    } else {
        if (slot >= total_rows) return false;
        u32 raw = meta[slot];
        if (raw < first || raw - first >= count) return false;
        u32 b = raw - first;
        ds.b = b;
        ds.raw = raw;
        ds.row0 = slot;
        ds.nr = 1u;
        if (k2 != 0u && mark_hit && tid == 0u) trellis::note_hit(w, b);
    }
    ds.mat = dec_mat(w, n, k, k2, ds.b, ds.ek);
    return true;
}

static __device__ __forceinline__ void dec_stage_acc(
    const float acc[1][4], u32 nr, u32 j, u32 lane, float out[8][128]) {
    u32 col = (j << 4u) + (lane >> 2u);
    u32 r2 = (lane & 3u) << 1u;
    prim::block_sync();
    if (r2 < nr) {
        out[r2][col] = acc[0][0];
        out[r2][col + 8u] = acc[0][2];
    }
    if (r2 + 1u < nr) {
        out[r2 + 1u][col] = acc[0][1];
        out[r2 + 1u][col + 8u] = acc[0][3];
    }
    prim::block_sync();
}

template <template <u32, u32> class Run, u32 BOOK, class... A>
static __device__ void dec_by_bits(u32 k2, A&&... a) {
    switch (k2) {
        case 4u: Run<4u, BOOK>::run(static_cast<A&&>(a)...); break;
        case 6u: Run<6u, BOOK>::run(static_cast<A&&>(a)...); break;
        default: Run<8u, BOOK>::run(static_cast<A&&>(a)...); break;
    }
}

template <template <u32, u32> class Run, u32 BOOK, class... A>
static __device__ void dec_k2_by_bits(u32 k2, A&&... a) {
    switch (k2) {
        case 3u: Run<3u, BOOK>::run(static_cast<A&&>(a)...); break;
        case 4u: Run<4u, BOOK>::run(static_cast<A&&>(a)...); break;
        case 5u: Run<5u, BOOK>::run(static_cast<A&&>(a)...); break;
        case 6u: Run<6u, BOOK>::run(static_cast<A&&>(a)...); break;
        default: Run<8u, BOOK>::run(static_cast<A&&>(a)...); break;
    }
}

template <template <u32, u32> class Run, class... A>
static __device__ void dec_dispatch(u32 k2, u32 book, A&&... a) {
    switch (book) {
        case trellis::BOOK_PMCGX: dec_by_bits<Run, trellis::BOOK_PMCGX>(k2, static_cast<A&&>(a)...); break;
        case trellis::BOOK_MUL1: dec_by_bits<Run, trellis::BOOK_MUL1>(k2, static_cast<A&&>(a)...); break;
        case trellis::BOOK_MCG: dec_by_bits<Run, trellis::BOOK_MCG>(k2, static_cast<A&&>(a)...); break;
        default: break;
    }
}

template <template <u32, u32> class Run, class... A>
static __device__ void dec_k2_dispatch(u32 k2, u32 book, A&&... a) {
    switch (book) {
        case trellis::BOOK_PMUL1X_F16: dec_k2_by_bits<Run, trellis::BOOK_PMUL1X_F16>(k2, static_cast<A&&>(a)...); break;
        case trellis::BOOK_PMCGX: dec_k2_by_bits<Run, trellis::BOOK_PMCGX>(k2, static_cast<A&&>(a)...); break;
        case trellis::BOOK_MUL1: dec_by_bits<Run, trellis::BOOK_MUL1>(k2, static_cast<A&&>(a)...); break;
        case trellis::BOOK_MCG: dec_by_bits<Run, trellis::BOOK_MCG>(k2, static_cast<A&&>(a)...); break;
        default: break;
    }
}

#if !defined(DEC_ONLY_KIND) || DEC_ONLY_KIND == 1

static __device__ __noinline__ void dec_fc1_prep(
    const float* gate_sv, const float* up_sv, const float* down_su, const float* mid_part,
    u32* down_btab, u32 total_rows, u32 ffn, u32 sk, u32 flags, float up_cap, float gate_cap,
    u32 c, u32 slot, u32 raw, u32 row0, u32 nr, u32* sm_btab) {
    u32 tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u;
    u32 chunks = ffn >> 7u;
    bool grouped = (flags & DEC_GROUPED) != 0u;
    u32 bwords = dec_btab_words(grouped);
    if (j < nr) {
        u64 row = u64(row0) + j;
        u64 g0 = ((u64(c) * 2u * total_rows + row) * sk) * 128u + (lane << 2u);
        u64 u0 = (((u64(c) * 2u + 1u) * total_rows + row) * sk) * 128u + (lane << 2u);
        float gv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float uv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (u32 s = 0u; s < sk; s++) {
            float4 tg = trellis::ld_cg_f4(mid_part + g0 + u64(s) * 128u);
            float4 tu = trellis::ld_cg_f4(mid_part + u0 + u64(s) * 128u);
            gv[0] += tg.x;
            gv[1] += tg.y;
            gv[2] += tg.z;
            gv[3] += tg.w;
            uv[0] += tu.x;
            uv[1] += tu.y;
            uv[2] += tu.z;
            uv[3] += tu.w;
        }
        u32 base = (c << 7u) + (lane << 2u);
        trellis::wht128(gv, trellis::INV_SQRT128);
        trellis::wht128(uv, trellis::INV_SQRT128);
        float gsc[4], usc[4], dsu[4];
        trellis::load4(gate_sv + u64(raw) * ffn + base, gsc);
        trellis::load4(up_sv + u64(raw) * ffn + base, usc);
        trellis::load4(down_su + u64(raw) * ffn + base, dsu);
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) {
            gv[i] *= gsc[i];
            uv[i] *= usc[i];
        }
        if ((flags & DEC_UP_SOFTCAP) != 0u) {
            float inv = 1.0f / up_cap;
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) uv[i] = up_cap * tanhf(uv[i] * inv);
        }
        if ((flags & DEC_UP_Y_BF16) != 0u) {
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) uv[i] = prim::round_bf16(uv[i]);
        }
        bool soft = (flags & DEC_GATE_SOFTCAP) != 0u;
        bool in_bf16 = (flags & DEC_INNER_BF16) != 0u;
        float inv_cap = soft ? (1.0f / gate_cap) : 0.0f;
        float a[4];
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) {
            float act;
            if (soft) {
                float half = (gate_cap * tanhf(gv[i] * inv_cap)) * 0.5f;
                act = (half + half * tanhf(0.5f * gv[i])) * uv[i];
            } else {
                act = (gv[i] / (1.0f + expf(-gv[i]))) * uv[i];
            }
            if (in_bf16) act = prim::round_bf16(act);
            a[i] = act * dsu[i];
        }
        trellis::wht128(a, trellis::INV_SQRT128);
        if (grouped) {
            trellis::store_bfrag(sm_btab, j, lane, a);
        } else {
            u32 ks = lane >> 2u, q = lane & 3u, reg = q >> 1u, cl = (q & 1u) << 1u;
            u32* p = sm_btab + (ks * 8u + cl * 2u + reg);
            p[0] = trellis::f32x2_to_f16x2(a[0], a[1]);
            p[2] = trellis::f32x2_to_f16x2(a[2], a[3]);
        }
    }
    prim::block_sync();
    u32 n_v4 = bwords >> 2u;
    if (tid < n_v4) {
        u32* bdst = down_btab + (u64(slot) * chunks + c) * bwords;
        reinterpret_cast<uint4*>(bdst)[tid] = reinterpret_cast<const uint4*>(sm_btab)[tid];
    }
}

static __device__ __forceinline__ void dec_fc1_arrive(
    const float* gate_sv, const float* up_sv, const float* down_su, const float* mid_part,
    u32* down_btab, u32* cnt, u32 total_rows, u32 ffn, u32 sk, u32 flags, float up_cap,
    float gate_cap, u32 c, u32 slot, u32 raw, u32 row0, u32 nr, u32* sm_btab, u32& sm_last) {
    u32 tid = threadIdx.x;
    u32 chunks = ffn >> 7u;
    __threadfence();
    prim::block_sync();
    if (tid == 0u) {
        u32 cidx = slot * chunks + c;
        u32 done = prim::fetch_add_gpu(cnt + cidx, 1u) + 1u;
        sm_last = (done == 2u * sk) ? 1u : 0u;
        if (sm_last) prim::store_relaxed_gpu(cnt + cidx, 0u);
    }
    prim::block_sync();
    if (!sm_last) return;
    dec_fc1_prep(gate_sv, up_sv, down_su, mid_part, down_btab, total_rows, ffn, sk, flags, up_cap,
                 gate_cap, c, slot, raw, row0, nr, sm_btab);
}

template <u32 K2, u32 BOOK, u32 WT_WORDS>
static __device__ __forceinline__ void dec_fc1_body(
    const void* x, const void* signs_in, const u8* w, const u8* mat, const float* su,
    float* mid_part, u32 total_rows, u32 hidden, u32 ffn, u32 repeat, u32 sk, u32 flags, u32 c,
    u32 mat_id, u32 sk_idx, u32 slot, u32 raw, u32 row0, u32 nr, const u32 sm_rids[8],
    dec_fc1_smem<WT_WORDS>& sm) {
    constexpr u32 TB = 16u * K2;
    constexpr u32 CHUNK = 4u;
    u32 tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u;
    bool grouped = (flags & DEC_GROUPED) != 0u;
    bool x_bf16 = (flags & DEC_X_BF16) != 0u;
    bool has_sg = (flags & DEC_HAS_SIGNS_IN) != 0u;
    bool sg_bf16 = (flags & DEC_SIGNS_IN_BF16) != 0u;
    bool x_rnd = (flags & DEC_X_ROUND_BF16) != 0u;

    u32 blk_per = hidden >> 7u;
    u32 k_per = (blk_per + sk - 1u) / sk;
    u32 k_start = sk_idx * k_per;
    u32 k_end = min(blk_per, k_start + k_per);
    float acc[1][4] = {};
    if (k_start < k_end) {
        bool input_side = (trellis::word(w, 8u) & trellis::SIDE_MASK) == trellis::INPUT_SIDE;
        u64 local = input_side ? (u64(c) * 64u) : (u64(c) * (hidden >> 1u));
        u64 sG = (input_side ? u64(ffn >> 1u) : 64ull) * u64(TB);
        const u8* gb = mat + local * TB + u64(k_start) * sG;
        bool aligned = (reinterpret_cast<u64>(gb) & 15ull) == 0ull;
        u32 nw[8];
        trellis::blk_load_k2<K2, true>(gb, tid, aligned, nw);
        trellis::word_map wm = dec_map<K2, BOOK>(lane);

        const float* sur = su + u64(raw) * hidden;
        u32 buf = 0u;
        for (u32 c0 = k_start; c0 < k_end; c0 += CHUNK) {
            u32 nb = min(CHUNK, k_end - c0);
            if (c0 > k_start) prim::block_sync();
            u32 wpb = (nb <= 2u) ? (8u / nb) : 2u;
            u32 sub = j / wpb, r_base = j - sub * wpb;
            if (sub < nb && r_base < nr) {
                u32 col = ((c0 + sub) << 7u) + (lane << 2u);
                float su4[4], sg4[4];
                trellis::load4(sur + col, su4);
                if (has_sg) dec_load4(signs_in, col, sg_bf16, sg4);
                for (u32 r = r_base; r < nr; r += wpb) {
                    u32 rid = grouped ? sm_rids[r] : slot;
                    u32 xr = rid / repeat;
                    float v[4];
                    dec_load4(x, u64(xr) * hidden + col, x_bf16, v);
                    if (has_sg) {
#pragma unroll
                        for (u32 i = 0u; i < 4u; i++) {
                            v[i] *= sg4[i];
                            if (x_rnd) v[i] = prim::round_bf16(v[i]);
                        }
                    }
#pragma unroll
                    for (u32 i = 0u; i < 4u; i++) v[i] *= su4[i];
                    trellis::wht128(v, trellis::INV_SQRT128);
                    trellis::store_bfrag(sm.k.btab + sub * 512u, r, lane, v);
                }
            }
            const u32* xb = sm.k.btab + (lane << 1u);
            for (u32 g = 0u; g < nb; g++) {
                trellis::blk_store_k2<K2>(nw, tid, sm.k.wtiles[buf]);
                prim::block_sync();
                if (c0 + g + 1u < k_end) {
                    gb += sG;
                    trellis::blk_load_k2<K2, true>(gb, tid, aligned, nw);
                }
                trellis::blk_mma_k2<K2, BOOK, 1u>(sm.k.wtiles[buf], xb, nb * 512u, j, wm, acc);
                xb += 512u;
                buf ^= 1u;
            }
        }
        dec_scale_acc<BOOK>(acc);
    }
    dec_stage_acc(acc, nr, j, lane, sm.out);
    if (j < nr) {
        u64 mrow = ((u64(c) * 2u + mat_id) * total_rows + row0 + j) * sk + sk_idx;
        float v[4];
        trellis::load4(&sm.out[j][lane << 2u], v);
        *reinterpret_cast<float4*>(mid_part + mrow * 128u + (lane << 2u)) =
            make_float4(v[0], v[1], v[2], v[3]);
    }
}

template <u32 K2, u32 BOOK>
struct dec_fc1_run {
    static __device__ __noinline__ void run(
        const void* x, const void* signs_in, const u8* w, const u8* mat, const float* su,
        float* mid_part, u32 total_rows, u32 hidden, u32 ffn, u32 repeat, u32 sk, u32 flags, u32 c,
        u32 mat_id, u32 sk_idx, u32 slot, u32 raw, u32 row0, u32 nr, const u32 sm_rids[8],
        dec_fc1_smem<2048u>& sm) {
        dec_fc1_body<K2, BOOK, 2048u>(x, signs_in, w, mat, su, mid_part, total_rows, hidden, ffn,
                                      repeat, sk, flags, c, mat_id, sk_idx, slot, raw, row0, nr,
                                      sm_rids, sm);
    }
};

#define DEC_FC1_ARGS                                                                             \
    const void* x, const u32* meta, const u8* gate_w, const float* gate_su, const float* gate_sv,\
    const u8* up_w, const float* up_su, const float* up_sv, const float* down_su,                \
    const void* signs_in, u32* down_btab, float* mid_part, u32* cnt, u32 total_rows, u32 hidden, \
    u32 ffn, u32 count, u32 repeat, u32 first, u32 sk, u32 gk2, u32 gbook, u32 uk2, u32 ubook,   \
    u32 flags, float up_cap, float gate_cap

static __device__ __forceinline__ bool dec_fc1_setup(
    const u32* meta, const u8* gate_w, const float* gate_su, const u8* up_w, const float* up_su,
    u32 total_rows, u32 hidden, u32 ffn, u32 count, u32 first, u32 sk, u32 gk2, u32 gbook, u32 uk2,
    u32 ubook, u32 flags, u32& c, u32& mat_id, u32& sk_idx, u32& slot, u32& book, const u8*& w,
    const float*& su, u32 sm_rids[8], dec_slot& ds) {
    u32 chunks = ffn >> 7u;
    u32 n_cm = chunks * 2u;
    sk_idx = blockIdx.x / n_cm;
    if (sk_idx >= sk) return false;
    u32 cm = blockIdx.x - sk_idx * n_cm;
    c = cm % chunks;
    mat_id = cm / chunks;
    slot = blockIdx.y;
    w = mat_id ? up_w : gate_w;
    su = mat_id ? up_su : gate_su;
    u32 k2 = mat_id ? uk2 : gk2;
    book = mat_id ? ubook : gbook;
    bool grouped = (flags & DEC_GROUPED) != 0u;
    return dec_resolve_slot(w, meta, slot, c == 0u && sk_idx == 0u, total_rows, ffn, hidden, count,
                            first, k2, grouped, sm_rids, ds);
}

#if !defined(DEC_ONLY_K2_GEN)
#define DEC_FC1_FAST(NAME, K2, WT_WORDS, BLK)                                                    \
    extern "C" __global__ __launch_bounds__(DEC_THREADS, BLK) void NAME(DEC_FC1_ARGS) {          \
        (void)gk2; (void)gbook; (void)uk2; (void)ubook;                                          \
        __shared__ dec_fc1_smem<WT_WORDS> sm; __shared__ u32 sm_rids[8]; __shared__ u32 sm_last; \
        u32 c, mat_id, sk_idx, slot, book; const u8* w; const float* su; dec_slot ds;            \
        if (!dec_fc1_setup(meta, gate_w, gate_su, up_w, up_su, total_rows, hidden, ffn, count,   \
                           first, sk, K2, trellis::BOOK_PMCGX, K2, trellis::BOOK_PMCGX, flags,   \
                           c, mat_id, sk_idx, slot, book, w, su, sm_rids, ds)) return;           \
        dec_fc1_body<K2, trellis::BOOK_PMCGX, WT_WORDS>(                                         \
            x, signs_in, w, ds.mat, su, mid_part, total_rows, hidden, ffn, repeat, sk, flags, c, \
            mat_id, sk_idx, slot, ds.raw, ds.row0, ds.nr, sm_rids, sm);                          \
        dec_fc1_arrive(gate_sv, up_sv, down_su, mid_part, down_btab, cnt, total_rows, ffn, sk,   \
                       flags, up_cap, gate_cap, c, slot, ds.raw, ds.row0, ds.nr, sm.k.btab,      \
                       sm_last);                                                                 \
    }

// Fused decode split-K gate, up, and SwiGLU prep for PMCGX.
DEC_FC1_FAST(dec_fc1_k3_pmcgx_v2, 6u, 1536u, DEC_FC1_K3_BLK)
DEC_FC1_FAST(dec_fc1_k4_pmcgx_v2, 8u, 2048u, DEC_PMCGX_BLK)
#undef DEC_FC1_FAST

// Fused decode split-K gate and up for mixed PMCGX.
extern "C" __global__ __launch_bounds__(DEC_THREADS, DEC_PMCGX_BLK) void dec_fc1_pmcgx_v2(
    DEC_FC1_ARGS) {
    (void)gbook; (void)ubook;
    __shared__ dec_fc1_smem<2048u> sm; __shared__ u32 sm_rids[8]; __shared__ u32 sm_last;
    u32 c, mat_id, sk_idx, slot, book; const u8* w; const float* su; dec_slot ds;
    if (!dec_fc1_setup(meta, gate_w, gate_su, up_w, up_su, total_rows, hidden, ffn, count, first,
                       sk, gk2, trellis::BOOK_PMCGX, uk2, trellis::BOOK_PMCGX, flags, c, mat_id,
                       sk_idx, slot, book, w, su, sm_rids, ds)) return;
    dec_by_bits<dec_fc1_run, trellis::BOOK_PMCGX>(
        ds.ek, x, signs_in, w, ds.mat, su, mid_part, total_rows, hidden, ffn, repeat, sk, flags, c,
        mat_id, sk_idx, slot, ds.raw, ds.row0, ds.nr, sm_rids, sm);
    dec_fc1_arrive(gate_sv, up_sv, down_su, mid_part, down_btab, cnt, total_rows, ffn, sk, flags,
                   up_cap, gate_cap, c, slot, ds.raw, ds.row0, ds.nr, sm.k.btab, sm_last);
}

// Generic fused decode split-K gate/up for integer-bit codebooks.
extern "C" __global__ __launch_bounds__(DEC_THREADS, DEC_GEN_BLK) void dec_fc1_gen_v2(
    DEC_FC1_ARGS) {
    __shared__ dec_fc1_smem<2048u> sm; __shared__ u32 sm_rids[8]; __shared__ u32 sm_last;
    u32 c, mat_id, sk_idx, slot, book; const u8* w; const float* su; dec_slot ds;
    if (!dec_fc1_setup(meta, gate_w, gate_su, up_w, up_su, total_rows, hidden, ffn, count, first,
                       sk, gk2, gbook, uk2, ubook, flags, c, mat_id, sk_idx, slot, book, w, su,
                       sm_rids, ds)) return;
    dec_dispatch<dec_fc1_run>(ds.ek, book, x, signs_in, w, ds.mat, su, mid_part, total_rows, hidden,
                              ffn, repeat, sk, flags, c, mat_id, sk_idx, slot, ds.raw, ds.row0,
                              ds.nr, sm_rids, sm);
    dec_fc1_arrive(gate_sv, up_sv, down_su, mid_part, down_btab, cnt, total_rows, ffn, sk, flags,
                   up_cap, gate_cap, c, slot, ds.raw, ds.row0, ds.nr, sm.k.btab, sm_last);
}
#else
// Generic fused decode split-K gate/up for half-bit forms.
extern "C" __global__ __launch_bounds__(DEC_THREADS, DEC_GEN_BLK) void dec_fc1_k2_gen_v2(
    DEC_FC1_ARGS) {
    __shared__ dec_fc1_smem<2048u> sm; __shared__ u32 sm_rids[8]; __shared__ u32 sm_last;
    u32 c, mat_id, sk_idx, slot, book; const u8* w; const float* su; dec_slot ds;
    if (!dec_fc1_setup(meta, gate_w, gate_su, up_w, up_su, total_rows, hidden, ffn, count, first,
                       sk, gk2, gbook, uk2, ubook, flags, c, mat_id, sk_idx, slot, book, w, su,
                       sm_rids, ds)) return;
    dec_k2_dispatch<dec_fc1_run>(ds.ek, book, x, signs_in, w, ds.mat, su, mid_part, total_rows,
                                 hidden, ffn, repeat, sk, flags, c, mat_id, sk_idx, slot, ds.raw,
                                 ds.row0, ds.nr, sm_rids, sm);
    dec_fc1_arrive(gate_sv, up_sv, down_su, mid_part, down_btab, cnt, total_rows, ffn, sk, flags,
                   up_cap, gate_cap, c, slot, ds.raw, ds.row0, ds.nr, sm.k.btab, sm_last);
}
#endif
#endif // FC1

#if !defined(DEC_ONLY_KIND) || DEC_ONLY_KIND == 2 || DEC_ONLY_KIND == 3

static __device__ __forceinline__ bool dec_maybe_zero(
    float* out, u32 total_rows, u32 k_top, u32 out_dim, u32 flags) {
    if ((flags & DEC_ZERO_PHASE) == 0u) return false;
    u64 idx = u64(blockIdx.x) * 256ull + threadIdx.x;
    u64 n_v4 = (u64(total_rows / k_top) * out_dim) >> 2u;
    if (idx < n_v4) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                     :: "l"(reinterpret_cast<uint4*>(out) + idx), "r"(0u), "r"(0u), "r"(0u), "r"(0u)
                     : "memory");
#else
        reinterpret_cast<float4*>(out)[idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#endif
    }
    return true;
}

template <u32 K2, u32 BOOK>
static __device__ __forceinline__ void dec_down_mma(
    const u32* wtiles, const u32* btab, u32 j, u32 lane, bool grouped,
    const trellis::word_map& wm, float acc[1][4]) {
    if (grouped) {
        trellis::blk_mma_k2<K2, BOOK, 1u>(wtiles, btab + (lane << 1u), 512u, j, wm, acc);
    } else {
        constexpr u32 TW = 4u * K2;
        bool act = (lane < 4u);
        const u32* xb = btab + (lane << 1u);
#pragma unroll
        for (u32 u = 0u; u < 8u; u++) {
            u32 fa[4];
            trellis::decode_tile_k2<K2, BOOK>(wtiles + (u * 8u + j) * TW, wm, fa);
            uint2 b2 = act ? *reinterpret_cast<const uint2*>(xb + u * 8u) : make_uint2(0u, 0u);
            u32 fb[2] = {b2.x, b2.y};
            trellis::mma_m16n8k16(acc[0], fa, fb);
        }
    }
}

static __device__ __forceinline__ void dec_down_epilogue(
    const float acc[1][4], const float* down_sv, const void* signs_out, const void* wts,
    float* out, u32 out_dim, u32 k_top, u32 flags, u32 slot, u32 ob, u32 raw, u32 nr,
    const u32 sm_rids[8], u32 j, u32 lane, float sm_out[8][128]) {
    dec_stage_acc(acc, nr, j, lane, sm_out);
    if (j >= nr) return;
    u32 base = (ob << 7u) + (lane << 2u);
    float v[4], sv[4];
    trellis::load4(&sm_out[j][lane << 2u], v);
    trellis::wht128(v, trellis::INV_SQRT128);
    trellis::load4(down_sv + u64(raw) * out_dim + base, sv);
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) v[i] *= sv[i];
    if ((flags & DEC_HAS_SIGNS_OUT) != 0u) {
        float sg[4];
        dec_load4(signs_out, base, (flags & DEC_SIGNS_OUT_BF16) != 0u, sg);
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) v[i] *= sg[i];
    }
    if ((flags & DEC_DOWN_Y_BF16) != 0u) {
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) v[i] = prim::round_bf16(v[i]);
    }
    bool grouped = (flags & DEC_GROUPED) != 0u;
    u32 rid = grouped ? sm_rids[j] : slot;
    u32 tok = rid / k_top;
    float wt = ((flags & DEC_W_BF16) != 0u)
                   ? prim::from_bf16(reinterpret_cast<const u16*>(wts)[rid])
                   : reinterpret_cast<const float*>(wts)[rid];
    float r0 = v[0] * wt, r1 = v[1] * wt, r2 = v[2] * wt, r3 = v[3] * wt;
    float* dst = out + u64(tok) * out_dim + base;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(dst), "f"(r0), "f"(r1), "f"(r2), "f"(r3) : "memory");
#else
    atomicAdd(dst + 0u, r0);
    atomicAdd(dst + 1u, r1);
    atomicAdd(dst + 2u, r2);
    atomicAdd(dst + 3u, r3);
#endif
}

template <u32 K2, u32 BOOK, bool DUAL, u32 WT_WORDS>
static __device__ __forceinline__ void dec_down_body(
    const u32* down_btab, const u8* down_w, const u8* mat, const float* down_sv, const void* wts,
    const void* signs_out, float* out, u32 out_dim, u32 ffn, u32 k_top, u32 flags, u32 ob0,
    bool has1, u32 slot, u32 raw, u32 nr, const u32 sm_rids[8], dec_down_smem<WT_WORDS>& sm) {
    constexpr u32 TB = 16u * K2;
    u32 tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u;
    u32 chunks = ffn >> 7u;
    bool grouped = (flags & DEC_GROUPED) != 0u;
    bool input_side = (trellis::word(down_w, 8u) & trellis::SIDE_MASK) == trellis::INPUT_SIDE;
    u64 sG = (input_side ? u64(out_dim >> 1u) : 64ull) * u64(TB);
    u64 local0 = input_side ? (u64(ob0) * 64u) : (u64(ob0) * (ffn >> 1u));
    const u8* base0 = mat + local0 * TB;
    bool aln0 = (reinterpret_cast<u64>(base0) & 15ull) == 0ull;
    trellis::word_map wm = dec_map<K2, BOOK>(lane);
    u32 bwords = dec_btab_words(grouped);
    u32 n_v4 = bwords >> 2u;
    const u32* bbase = down_btab + u64(slot) * chunks * bwords;

    u32 nw[8];
    uint4 b4 = make_uint4(0u, 0u, 0u, 0u);
    trellis::blk_load_k2<K2, true>(base0, tid, aln0, nw);
    if (tid < n_v4) b4 = reinterpret_cast<const uint4*>(bbase)[tid];

    if constexpr (!DUAL) {
        const u8* gb = base0;
        float acc[1][4] = {};
        u32 buf = 0u;
        for (u32 c = 0u; c < chunks; c++) {
            trellis::blk_store_k2<K2>(nw, tid, sm.k.wtiles[buf]);
            if (tid < n_v4) reinterpret_cast<uint4*>(sm.k.btab[buf])[tid] = b4;
            prim::block_sync();
            if (c + 1u < chunks) {
                gb += sG;
                trellis::blk_load_k2<K2, true>(gb, tid, aln0, nw);
                if (tid < n_v4) {
                    b4 = reinterpret_cast<const uint4*>(bbase + u64(c + 1u) * bwords)[tid];
                }
            }
            dec_down_mma<K2, BOOK>(sm.k.wtiles[buf], sm.k.btab[buf], j, lane, grouped, wm, acc);
            buf ^= 1u;
        }
        dec_scale_acc<BOOK>(acc);
        dec_down_epilogue(acc, down_sv, signs_out, wts, out, out_dim, k_top, flags, slot, ob0, raw,
                          nr, sm_rids, j, lane, sm.out);
    } else {
        u32 ob1 = ob0 + 1u;
        u64 local1 = has1 ? (input_side ? (u64(ob1) * 64u) : (u64(ob1) * (ffn >> 1u))) : local0;
        const u8* gb0 = base0;
        const u8* gb1 = mat + local1 * TB;
        bool aln1 = has1 && ((reinterpret_cast<u64>(gb1) & 15ull) == 0ull);
        float acc0[1][4] = {}, acc1[1][4] = {};
        u32 bbuf = 0u;
        for (u32 c = 0u; c < chunks; c++) {
            trellis::blk_store_k2<K2>(nw, tid, sm.k.wtiles[0]);
            if (tid < n_v4) reinterpret_cast<uint4*>(sm.k.btab[bbuf])[tid] = b4;
            prim::block_sync();
            if (has1) {
                trellis::blk_load_k2<K2, true>(gb1, tid, aln1, nw);
                gb1 += sG;
            } else if (c + 1u < chunks) {
                gb0 += sG;
                trellis::blk_load_k2<K2, true>(gb0, tid, aln0, nw);
            }
            if (c + 1u < chunks && tid < n_v4) {
                b4 = reinterpret_cast<const uint4*>(bbase + u64(c + 1u) * bwords)[tid];
            }
            dec_down_mma<K2, BOOK>(sm.k.wtiles[0], sm.k.btab[bbuf], j, lane, grouped, wm, acc0);
            if (has1) {
                trellis::blk_store_k2<K2>(nw, tid, sm.k.wtiles[1]);
                prim::block_sync();
                if (c + 1u < chunks) {
                    gb0 += sG;
                    trellis::blk_load_k2<K2, true>(gb0, tid, aln0, nw);
                }
                dec_down_mma<K2, BOOK>(sm.k.wtiles[1], sm.k.btab[bbuf], j, lane, grouped, wm, acc1);
            }
            bbuf ^= 1u;
        }
        dec_scale_acc<BOOK>(acc0);
        dec_down_epilogue(acc0, down_sv, signs_out, wts, out, out_dim, k_top, flags, slot, ob0,
                          raw, nr, sm_rids, j, lane, sm.out);
        if (has1) {
            dec_scale_acc<BOOK>(acc1);
            dec_down_epilogue(acc1, down_sv, signs_out, wts, out, out_dim, k_top, flags, slot, ob1,
                              raw, nr, sm_rids, j, lane, sm.out);
        }
    }
}

template <bool DUAL>
struct dec_down_run {
    template <u32 K2, u32 BOOK>
    struct at {
        static __device__ __noinline__ void run(
            const u32* down_btab, const u8* down_w, const u8* mat, const float* down_sv,
            const void* wts, const void* signs_out, float* out, u32 out_dim, u32 ffn, u32 k_top,
            u32 flags, u32 ob0, bool has1, u32 slot, u32 raw, u32 nr, const u32 sm_rids[8],
            dec_down_smem<2048u>& sm) {
            dec_down_body<K2, BOOK, DUAL, 2048u>(down_btab, down_w, mat, down_sv, wts, signs_out,
                                                 out, out_dim, ffn, k_top, flags, ob0, has1, slot,
                                                 raw, nr, sm_rids, sm);
        }
    };
};

#define DEC_DOWN_ARGS                                                                            \
    const u32* down_btab, const u32* meta, const u8* down_w, const float* down_sv,               \
    const void* wts, const void* signs_out, float* out, u32 total_rows, u32 out_dim, u32 ffn,    \
    u32 count, u32 k_top, u32 first, u32 k2, u32 book, u32 flags

template <bool DUAL>
static __device__ __forceinline__ bool dec_down_setup(
    const u32* meta, const u8* down_w, u32 total_rows, u32 out_dim, u32 ffn, u32 count, u32 first,
    u32 k2, u32 flags, u32& ob0, bool& has1, u32& slot, u32 sm_rids[8], dec_slot& ds) {
    u32 n_ob = out_dim >> 7u;
    if constexpr (!DUAL) {
        ob0 = blockIdx.x;
        has1 = false;
    } else {
        ob0 = blockIdx.x << 1u;
        has1 = (ob0 + 1u) < n_ob;
    }
    if (ob0 >= n_ob) return false;
    slot = blockIdx.y;
    return dec_resolve_slot(down_w, meta, slot, ob0 == 0u, total_rows, out_dim, ffn, count, first,
                            k2, (flags & DEC_GROUPED) != 0u, sm_rids, ds);
}

#define DEC_DOWN_FAST(NAME, K2, DUAL, WT_WORDS)                                                  \
    extern "C" __global__ __launch_bounds__(DEC_THREADS, DEC_K3_BLK) void NAME(DEC_DOWN_ARGS) {  \
        (void)k2; (void)book;                                                                    \
        if (dec_maybe_zero(out, total_rows, k_top, out_dim, flags)) return;                      \
        __shared__ dec_down_smem<WT_WORDS> sm; __shared__ u32 sm_rids[8];                        \
        u32 ob0, slot; bool has1; dec_slot ds;                                                   \
        if (!dec_down_setup<DUAL>(meta, down_w, total_rows, out_dim, ffn, count, first, K2,      \
                                  flags, ob0, has1, slot, sm_rids, ds)) return;                  \
        dec_down_body<K2, trellis::BOOK_PMCGX, DUAL, WT_WORDS>(                                  \
            down_btab, down_w, ds.mat, down_sv, wts, signs_out, out, out_dim, ffn, k_top, flags, \
            ob0, has1, slot, ds.raw, ds.nr, sm_rids, sm);                                        \
    }

#define DEC_DOWN_PMCGX(NAME, DUAL)                                                               \
    extern "C" __global__ __launch_bounds__(DEC_THREADS, DEC_PMCGX_BLK) void NAME(DEC_DOWN_ARGS) {\
        (void)book;                                                                              \
        if (dec_maybe_zero(out, total_rows, k_top, out_dim, flags)) return;                      \
        __shared__ dec_down_smem<2048u> sm; __shared__ u32 sm_rids[8];                           \
        u32 ob0, slot; bool has1; dec_slot ds;                                                   \
        if (!dec_down_setup<DUAL>(meta, down_w, total_rows, out_dim, ffn, count, first, k2,      \
                                  flags, ob0, has1, slot, sm_rids, ds)) return;                  \
        dec_by_bits<dec_down_run<DUAL>::at, trellis::BOOK_PMCGX>(                                \
            ds.ek, down_btab, down_w, ds.mat, down_sv, wts, signs_out, out, out_dim, ffn, k_top, \
            flags, ob0, has1, slot, ds.raw, ds.nr, sm_rids, sm);                                 \
    }

#define DEC_DOWN_GEN(NAME, DUAL)                                                                 \
    extern "C" __global__ __launch_bounds__(DEC_THREADS, DEC_GEN_BLK) void NAME(DEC_DOWN_ARGS) { \
        if (dec_maybe_zero(out, total_rows, k_top, out_dim, flags)) return;                      \
        __shared__ dec_down_smem<2048u> sm; __shared__ u32 sm_rids[8];                           \
        u32 ob0, slot; bool has1; dec_slot ds;                                                   \
        if (!dec_down_setup<DUAL>(meta, down_w, total_rows, out_dim, ffn, count, first, k2,      \
                                  flags, ob0, has1, slot, sm_rids, ds)) return;                  \
        dec_dispatch<dec_down_run<DUAL>::at>(                                                    \
            ds.ek, book, down_btab, down_w, ds.mat, down_sv, wts, signs_out, out, out_dim, ffn,  \
            k_top, flags, ob0, has1, slot, ds.raw, ds.nr, sm_rids, sm);                          \
    }

#define DEC_DOWN_K2_GEN(NAME, DUAL)                                                              \
    extern "C" __global__ __launch_bounds__(DEC_THREADS, DEC_GEN_BLK) void NAME(DEC_DOWN_ARGS) { \
        if (dec_maybe_zero(out, total_rows, k_top, out_dim, flags)) return;                      \
        __shared__ dec_down_smem<2048u> sm; __shared__ u32 sm_rids[8];                           \
        u32 ob0, slot; bool has1; dec_slot ds;                                                   \
        if (!dec_down_setup<DUAL>(meta, down_w, total_rows, out_dim, ffn, count, first, k2,      \
                                  flags, ob0, has1, slot, sm_rids, ds)) return;                  \
        dec_k2_dispatch<dec_down_run<DUAL>::at>(                                                 \
            ds.ek, book, down_btab, down_w, ds.mat, down_sv, wts, signs_out, out, out_dim, ffn,  \
            k_top, flags, ob0, has1, slot, ds.raw, ds.nr, sm_rids, sm);                          \
    }

#if !defined(DEC_ONLY_KIND) || DEC_ONLY_KIND == 2
#if !defined(DEC_ONLY_K2_GEN)
// Single-ob fused decode down projection and Mix accumulation.
DEC_DOWN_FAST(dec_down_s_k3_pmcgx_v2, 6u, false, 1536u)
DEC_DOWN_FAST(dec_down_s_k4_pmcgx_v2, 8u, false, 2048u)
DEC_DOWN_PMCGX(dec_down_s_pmcgx_v2, false)
DEC_DOWN_GEN(dec_down_s_gen_v2, false)
#else
// Single-ob fused decode down/Mix for half-bit forms.
DEC_DOWN_K2_GEN(dec_down_s_k2_gen_v2, false)
#endif
#endif

#if !defined(DEC_ONLY_KIND) || DEC_ONLY_KIND == 3
#if !defined(DEC_ONLY_K2_GEN)
// Dual-ob fused decode down projection and Mix accumulation.
DEC_DOWN_FAST(dec_down_d_k3_pmcgx_v2, 6u, true, 1536u)
DEC_DOWN_FAST(dec_down_d_k4_pmcgx_v2, 8u, true, 2048u)
DEC_DOWN_PMCGX(dec_down_d_pmcgx_v2, true)
DEC_DOWN_GEN(dec_down_d_gen_v2, true)
#else
// Dual-ob fused decode down/Mix for half-bit forms.
DEC_DOWN_K2_GEN(dec_down_d_k2_gen_v2, true)
#endif
#endif

#endif // DOWN

#endif
