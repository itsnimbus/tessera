// RDNA 3/3.5 HIP WMMA GEMM kernels.

#include <tessera/1/core>
#include "common.cuh"
#include <tessera/1/epilogue>

using namespace tessera;

#if defined(TESSERA_HIP)

namespace {

typedef float v8f __attribute__((ext_vector_type(8)));
typedef _Float16 f16x16 __attribute__((ext_vector_type(16)));
typedef short bf16x16 __attribute__((ext_vector_type(16)));

// Branchless RNE f32 pair to packed bf16.
TESSERA_FN u32 pack2_bf16_fast(float a, float b) {
    u32 ba = __float_as_uint(a);
    u32 bb = __float_as_uint(b);
    ba += 0x7FFFu + ((ba >> 16u) & 1u);
    bb += 0x7FFFu + ((bb >> 16u) & 1u);
    return __builtin_amdgcn_perm(bb, ba, 0x07060302u);
}

TESSERA_FN float load_bias_1(const u8* p, u32 col, bool bf16) {
    return bf16 ? prim::from_bf16(reinterpret_cast<const u16*>(p)[col])
                : reinterpret_cast<const float*>(p)[col];
}

TESSERA_FN float apply_mm_act(float v, u32 mode, const float* other, const u8* bias_p, u64 idx,
                              u32 col) {
    u32 code = epi::code(mode);
    bool bf16 = epi::bias_bf16(mode);
    if (code == EPI_BIAS_ADD) v = v + load_bias_1(bias_p, col, bf16);
    float o = 0.0f;
    if (epi::per_out(code)) o = other[idx];
    else if (epi::per_col(code)) o = load_bias_1(reinterpret_cast<const u8*>(other), col, bf16);
    return epi::apply(v, code, o);
}

TESSERA_FN float load_mm_bias(u32 mode, const float* other, const u8* bias_p, u32 col) {
    u32 code = epi::code(mode);
    bool bf16 = epi::bias_bf16(mode);
    if (epi::per_col(code)) return load_bias_1(reinterpret_cast<const u8*>(other), col, bf16);
    return code == EPI_BIAS_ADD ? load_bias_1(bias_p, col, bf16) : 0.0f;
}

// Bias and residual add before `v` for EPI_BIAS_ADD.
TESSERA_FN float mm_act_val(float v, u32 code, float bv, const float* other, u64 idx) {
    float o = bv;
    if (epi::per_out(code)) o = code == EPI_BIAS_ADD ? bv + other[idx] : other[idx];
    return epi::apply(v, code, o);
}

TESSERA_FN void store_tile_act(v8f a, const float* other, const u8* bias_p, float* y, u32 rm,
                               u32 col, u32 m, u32 n, u32 mode, u32 half_r) {
    if (col >= n) return;
    u32 code = epi::code(mode);
    float bv = load_mm_bias(mode, other, bias_p, col);
#pragma unroll
    for (u32 e = 0u; e < 8u; e++) {
        u32 row = rm + 2u * e + half_r;
        if (row < m) {
            u64 idx = u64(row) * n + col;
            y[idx] = mm_act_val(a[e], code, bv, other, idx);
        }
    }
}

template <u32 WM, u32 WN, bool SPLIT>
TESSERA_FN void store_wmma_grid(const v8f acc[WM][WN], const float* other, const u8* bias_p,
                                float* y, u32 r0, u32 c0, u32 wm_id, u32 wn_id, u32 m, u32 n,
                                u32 mode, u32 split, u32 lane) {
    u32 half_r = lane >> 4u;
    u32 lane16 = lane & 15u;
    if (SPLIT || mode == 0u) {
        u64 base = SPLIT ? u64(split) * m : 0ull;
#pragma unroll
        for (u32 mi = 0u; mi < WM; mi++) {
#pragma unroll
            for (u32 ni = 0u; ni < WN; ni++) {
                u32 col = c0 + (wn_id * WN + ni) * 16u + lane16;
                if (col < n) {
                    u32 rm = r0 + (wm_id * WM + mi) * 16u;
#pragma unroll
                    for (u32 e = 0u; e < 8u; e++) {
                        u32 row = rm + 2u * e + half_r;
                        if (row < m) y[(base + row) * n + col] = acc[mi][ni][e];
                    }
                }
            }
        }
        return;
    }
#pragma unroll
    for (u32 mi = 0u; mi < WM; mi++) {
#pragma unroll
        for (u32 ni = 0u; ni < WN; ni++) {
            u32 col = c0 + (wn_id * WN + ni) * 16u + lane16;
            u32 rm = r0 + (wm_id * WM + mi) * 16u;
            store_tile_act(acc[mi][ni], other, bias_p, y, rm, col, m, n, mode, half_r);
        }
    }
}

// Clamps finite f32 to f16 range and converts.
TESSERA_FN _Float16 to_f16_safe(float x) {
    return static_cast<_Float16>(fminf(fmaxf(x, -65504.0f), 65504.0f));
}

// Loads FP16 activation tile into LDS buffers.
template <u32 BM, u32 NT, bool HI_LO>
TESSERA_FN void load_x_tile(const float* x, _Float16 s_xh[BM][40],
                            _Float16 s_xl[HI_LO ? BM : 1u][40], u32 r0, u32 kb, u32 m, u32 k,
                            u32 tid) {
    typedef _Float16 f16x4 __attribute__((ext_vector_type(4)));
    constexpr u32 RSTEP = NT / 8u;
    u32 tr = tid >> 3u;
    u32 tc = (tid & 7u) << 2u;
#pragma unroll
    for (u32 s = 0u; s < BM / RSTEP; s++) {
        u32 rl = s * RSTEP + tr;
        u32 row = r0 + rl;
        u32 ck = kb + tc;
        float4 v = (row < m && ck < k) ? *reinterpret_cast<const float4*>(x + u64(row) * k + ck)
                                       : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        _Float16 h0 = to_f16_safe(v.x);
        _Float16 h1 = to_f16_safe(v.y);
        _Float16 h2 = to_f16_safe(v.z);
        _Float16 h3 = to_f16_safe(v.w);
        *reinterpret_cast<f16x4*>(&s_xh[rl][tc]) = (f16x4){h0, h1, h2, h3};
        if constexpr (HI_LO) {
            *reinterpret_cast<f16x4*>(&s_xl[rl][tc]) = (f16x4){
                to_f16_safe(v.x - float(h0)), to_f16_safe(v.y - float(h1)),
                to_f16_safe(v.z - float(h2)), to_f16_safe(v.w - float(h3))};
        }
    }
}

template <u32 BK>
TESSERA_FN u32 bf16_swizzle(u32 idx) {
    return (BK >= 64u) ? ((idx & 7u) << 3u) : (((idx >> 1u) & 3u) << 3u);
}

// Prefetches FP32 activations for one K=BK BF16 WMMA tile.
template <u32 BM, u32 BK, u32 NT>
TESSERA_FN void fetch_x_bf16(const float* x, float4 rx[BM / (NT / (BK / 4u))], u32 r0, u32 kb,
                             u32 m, u32 k, u32 tid) {
    constexpr u32 XTP = BK / 4u;
    constexpr u32 RSTEP = NT / XTP;
    u32 tr = tid / XTP, tc = (tid & (XTP - 1u)) << 2u;
#pragma unroll
    for (u32 s = 0u; s < BM / RSTEP; s++) {
        u32 row = r0 + s * RSTEP + tr, ck = kb + tc;
        rx[s] = (row < m && ck < k) ? *reinterpret_cast<const float4*>(x + u64(row) * k + ck)
                                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}

// Converts prefetched activations to BF16 in XOR-swizzled LDS.
template <u32 BM, u32 BK, u32 NT>
TESSERA_FN void store_x_bf16(const float4 rx[BM / (NT / (BK / 4u))], short s_x[BM][BK], u32 tid) {
    constexpr u32 XTP = BK / 4u;
    constexpr u32 RSTEP = NT / XTP;
    u32 tr = tid / XTP, tc = (tid & (XTP - 1u)) << 2u;
#pragma unroll
    for (u32 s = 0u; s < BM / RSTEP; s++) {
        u32 rl = s * RSTEP + tr;
        u32 sw = bf16_swizzle<BK>(rl);
        *reinterpret_cast<uint2*>(&s_x[rl][tc ^ sw]) =
            make_uint2(pack2_bf16_fast(rx[s].x, rx[s].y), pack2_bf16_fast(rx[s].z, rx[s].w));
    }
}

// Prefetches raw BF16 weights for one K=BK tile.
template <u32 BN, u32 BK, u32 NT>
TESSERA_FN void fetch_w_bf16(const u16* w, uint4 rw[BN / (NT / (BK / 8u))], u32 c0, u32 kb, u32 n,
                             u32 k, u32 tid) {
    constexpr u32 WTP = BK / 8u;
    constexpr u32 CSTEP = NT / WTP;
    u32 wr = tid / WTP, wc = (tid & (WTP - 1u)) << 3u;
#pragma unroll
    for (u32 s = 0u; s < BN / CSTEP; s++) {
        u32 col = c0 + s * CSTEP + wr, ck = kb + wc;
        rw[s] = (col < n && ck < k) ? *reinterpret_cast<const uint4*>(w + u64(col) * k + ck)
                                    : make_uint4(0u, 0u, 0u, 0u);
    }
}

// Writes prefetched BF16 weights into XOR-swizzled LDS.
template <u32 BN, u32 BK, u32 NT>
TESSERA_FN void store_w_bf16(const uint4 rw[BN / (NT / (BK / 8u))], short s_w[BN][BK], u32 tid) {
    constexpr u32 WTP = BK / 8u;
    constexpr u32 CSTEP = NT / WTP;
    u32 wr = tid / WTP, wc = (tid & (WTP - 1u)) << 3u;
#pragma unroll
    for (u32 s = 0u; s < BN / CSTEP; s++) {
        u32 cl = s * CSTEP + wr;
        u32 sw = bf16_swizzle<BK>(cl);
        *reinterpret_cast<uint4*>(&s_w[cl][wc ^ sw]) = rw[s];
    }
}

// Loads one 16-element 16-bit WMMA fragment from swizzled LDS.
template <u32 BK, typename V = bf16x16, typename E>
TESSERA_FN V load_bf16_frag(const E row_p[BK], u32 sw, u32 kk) {
    uint4 lo = *reinterpret_cast<const uint4*>(&row_p[kk ^ sw]);
    uint4 hi = *reinterpret_cast<const uint4*>(&row_p[(kk + 8u) ^ sw]);
    u32 v[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    return __builtin_bit_cast(V, v);
}

template <u32 WM, u32 WN, u32 BM, u32 BN, u32 BK>
TESSERA_FN void wmma_bf16_k(const short s_x[BM][BK], const short s_w[BN][BK], u32 wm_id, u32 wn_id,
                            u32 lane16, u32 sw, v8f (&acc)[WM][WN]) {
#pragma clang loop unroll(disable)
    for (u32 kk = 0u; kk < BK; kk += 16u) {
        bf16x16 wf[WN];
#pragma unroll
        for (u32 ni = 0u; ni < WN; ni++) {
            u32 lc = (wn_id * WN + ni) * 16u + lane16;
            wf[ni] = load_bf16_frag<BK>(s_w[lc], sw, kk);
        }
#pragma unroll
        for (u32 mi = 0u; mi < WM; mi++) {
            u32 lr = (wm_id * WM + mi) * 16u + lane16;
            bf16x16 xh = load_bf16_frag<BK>(s_x[lr], sw, kk);
#pragma unroll
            for (u32 ni = 0u; ni < WN; ni++) {
                acc[mi][ni] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(xh, wf[ni], acc[mi][ni]);
            }
        }
    }
}

// Loads INT4_G32, Q4_0 or MXFP8 weights into FP16 LDS.
template <bool IS_MXFP8, u32 BN, u32 NT, bool Q4_0>
TESSERA_FN void load_w_blk(const u8* w, _Float16 s_w[BN][40], float s_sc[IS_MXFP8 ? BN : 1u],
                           const _Float16* lut, u32 c0, u32 g, u32 ng, u32 n, u32 tid) {
    constexpr u32 TPC = NT / BN;
    constexpr u32 ELEMS = 32u / TPC;
    constexpr u32 BLK_BYTES = IS_MXFP8 ? 33u : 18u;
    u32 cl = tid / TPC;
    u32 part = tid % TPC;
    u32 col = c0 + cl;
    _Float16* wd = &s_w[cl][part * ELEMS];
    if (col < n) {
        const u8* bp = w + (u64(col) * ng + g) * BLK_BYTES;
        if constexpr (IS_MXFP8) {
            if (part == 0u) s_sc[cl] = __uint_as_float(u32(bp[0]) << 23u);
            const u8* qp = bp + 1u + part * ELEMS;
#pragma unroll
            for (u32 i = 0u; i < ELEMS; i++) wd[i] = lut[qp[i]];
        } else {
            const u16* b16 = reinterpret_cast<const u16*>(bp);
            _Float16 hsc = __builtin_bit_cast(_Float16, b16[0]);
            const u16* qp = b16 + 1u + part * (ELEMS / 4u);
#pragma unroll
            for (u32 q = 0u; q < ELEMS / 4u; q++) {
                u32 w2 = qp[q];
                u32 n0 = (part * (ELEMS / 4u) + q) * 4u;
#pragma unroll
                for (u32 s = 0u; s < 4u; s++) {
                    s_w[cl][int4_elem<Q4_0>(n0 + s)] =
                        hsc * static_cast<_Float16>(int4_nib(w2, s));
                }
            }
        }
    } else {
        if constexpr (IS_MXFP8) {
            if (part == 0u) s_sc[cl] = 0.0f;
        }
#pragma unroll
        for (u32 i = 0u; i < ELEMS; i++) wd[i] = static_cast<_Float16>(0.0f);
    }
}

TESSERA_FN void lds_sync() {
    asm volatile("s_waitcnt lgkmcnt(0)\ns_barrier" ::: "memory");
}

template <u32 BM, u32 BN, u32 BK, u32 NT, bool SPLIT, bool DBUF>
TESSERA_FN void rocm_mm_bf16_run(const float* x, const u16* w, const float* other,
                                 const u8* bias_p, float* y, u32 m, u32 n, u32 k, u32 mode,
                                 u32 ks) {
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 bx = blockIdx.x;
    u32 bn = SPLIT ? bx / ks : bx;
    u32 bm = blockIdx.y;
    u32 split = SPLIT ? bx - bn * ks : 0u;
    if constexpr (!SPLIT && BM >= 64u) {
        u32 tm = gridDim.y, tn = gridDim.x;
        if (tm >= 4u && tn >= 4u) {
            constexpr u32 GRP = 3u;
            u32 lin = bm * tn + bn;
            u32 gt = GRP * tm;
            u32 g = lin / gt, rem = lin % gt;
            u32 gw = (g * GRP + GRP <= tn) ? GRP : (tn - g * GRP);
            bm = rem / gw;
            if (g & 1u) bm = (tm - 1u) - bm;
            bn = g * GRP + (rem % gw);
        }
    }
    u32 r0 = bm * BM;
    u32 c0 = bn * BN;
    u32 k_chunks = (k + BK - 1u) / BK;
    u32 step0 = SPLIT ? (split * k_chunks) / ks : 0u;
    u32 step1 = SPLIT ? ((split + 1u) * k_chunks) / ks : k_chunks;

    constexpr u32 WARPS = NT / 32u;
    constexpr u32 WN_W = (BM <= 32u || BN == 128u) ? 4u : 2u;
    constexpr u32 WM_W = WARPS / WN_W;
    constexpr u32 WM = BM / (WM_W * 16u);
    constexpr u32 WN = BN / (WN_W * 16u);
    u32 wm_id = warp / WN_W;
    u32 wn_id = warp % WN_W;

    v8f acc[WM][WN] = {};

    u32 lane16 = lane & 15u;
    u32 sw = bf16_swizzle<BK>(lane16);
    constexpr u32 BUFS = DBUF ? 2u : 1u;
    alignas(16) __shared__ short s_x[BUFS][BM][BK];
    alignas(16) __shared__ short s_w[BUFS][BN][BK];

    if (step0 < step1) {
        float4 rx[BM / (NT / (BK / 4u))];
        uint4 rw[BN / (NT / (BK / 8u))];
        u32 kb0 = step0 * BK;
        fetch_x_bf16<BM, BK, NT>(x, rx, r0, kb0, m, k, tid);
        fetch_w_bf16<BN, BK, NT>(w, rw, c0, kb0, n, k, tid);
        store_x_bf16<BM, BK, NT>(rx, s_x[0], tid);
        store_w_bf16<BN, BK, NT>(rw, s_w[0], tid);
        lds_sync();
        u32 cur = 0u;
        for (u32 st = step0; st < step1; st++) {
            u32 nxt = DBUF ? (cur ^ 1u) : 0u;
            if (st + 1u < step1) {
                u32 kb = (st + 1u) * BK;
                fetch_x_bf16<BM, BK, NT>(x, rx, r0, kb, m, k, tid);
                fetch_w_bf16<BN, BK, NT>(w, rw, c0, kb, n, k, tid);
            }
            wmma_bf16_k<WM, WN, BM, BN, BK>(s_x[cur], s_w[cur], wm_id, wn_id, lane16, sw, acc);
            if (st + 1u < step1) {
                if constexpr (!DBUF) lds_sync();
                store_x_bf16<BM, BK, NT>(rx, s_x[nxt], tid);
                store_w_bf16<BN, BK, NT>(rw, s_w[nxt], tid);
                lds_sync();
            }
            cur = nxt;
        }
    }

    store_wmma_grid<WM, WN, SPLIT>(acc, other, bias_p, y, r0, c0, wm_id, wn_id, m, n, mode, split,
                                   lane);
}

template <u32 WM, u32 WN, u32 BM, u32 BN, bool HI_LO>
TESSERA_FN void wmma_blk_k32(const _Float16 (&s_xh)[BM][40],
                             const _Float16 (&s_xl)[HI_LO ? BM : 1u][40],
                             const _Float16 (&s_w)[BN][40], u32 wm_id, u32 wn_id, u32 lane16,
                             v8f (&dst)[WM][WN]) {
#pragma unroll
    for (u32 kk = 0u; kk < 32u; kk += 16u) {
        f16x16 xh[WM], wf[WN];
#pragma unroll
        for (u32 mi = 0u; mi < WM; mi++) {
            u32 lr = (wm_id * WM + mi) * 16u + lane16;
            xh[mi] = *reinterpret_cast<const f16x16*>(&s_xh[lr][kk]);
        }
#pragma unroll
        for (u32 ni = 0u; ni < WN; ni++) {
            u32 lc = (wn_id * WN + ni) * 16u + lane16;
            wf[ni] = *reinterpret_cast<const f16x16*>(&s_w[lc][kk]);
        }
#pragma unroll
        for (u32 mi = 0u; mi < WM; mi++) {
#pragma unroll
            for (u32 ni = 0u; ni < WN; ni++) {
                dst[mi][ni] =
                    __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(xh[mi], wf[ni], dst[mi][ni]);
            }
        }
        if constexpr (HI_LO) {
            f16x16 xl = *reinterpret_cast<const f16x16*>(&s_xl[lane16][kk]);
            dst[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(xl, wf[0], dst[0][0]);
        }
    }
}

template <bool IS_MXFP8, u32 BM, u32 BN, u32 NT, bool SPLIT, bool Q4_0>
TESSERA_FN void rocm_mm_blk_run(const float* x, const u8* w, const float* other, const u8* bias_p,
                                float* y, u32 m, u32 n, u32 k, u32 mode, u32 ks) {
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 bx = blockIdx.x;
    u32 bn = SPLIT ? bx / ks : bx;
    u32 split = SPLIT ? bx - bn * ks : 0u;
    u32 r0 = blockIdx.y * BM;
    u32 c0 = bn * BN;
    u32 ng = k >> 5u;
    u32 g0 = SPLIT ? (split * ng) / ks : 0u;
    u32 g1 = SPLIT ? ((split + 1u) * ng) / ks : ng;

    constexpr bool HI_LO = (BM == 16u);
    alignas(16) __shared__ _Float16 s_xh[BM][40];
    alignas(16) __shared__ _Float16 s_xl[HI_LO ? BM : 1u][40];
    alignas(16) __shared__ _Float16 s_w[BN][40];
    __shared__ float s_sc[IS_MXFP8 ? BN : 1u];
    __shared__ _Float16 lut[IS_MXFP8 ? 256u : 1u];

    if constexpr (IS_MXFP8) {
        for (u32 i = tid; i < 256u; i += NT) {
            lut[i] = static_cast<_Float16>(prim::from_e4m3(static_cast<u8>(i)));
        }
        prim::block_sync();
    }

    constexpr u32 WARPS_N = (BM == 16u) ? 4u : (BN == 128u ? 4u : 2u);
    constexpr u32 WARPS_M = (NT / 32u) / WARPS_N;
    constexpr u32 WM = BM / (WARPS_M * 16u);
    constexpr u32 WN = BN / (WARPS_N * 16u);
    u32 wm_id = warp / WARPS_N;
    u32 wn_id = warp % WARPS_N;

    v8f acc[WM][WN] = {};

    u32 lane16 = lane & 15u;
    for (u32 g = g0; g < g1; g++) {
        load_x_tile<BM, NT, HI_LO>(x, s_xh, s_xl, r0, g << 5u, m, k, tid);
        load_w_blk<IS_MXFP8, BN, NT, Q4_0>(w, s_w, s_sc, lut, c0, g, ng, n, tid);
        prim::block_sync();
        if constexpr (!IS_MXFP8) {
            wmma_blk_k32<WM, WN, BM, BN, HI_LO>(s_xh, s_xl, s_w, wm_id, wn_id, lane16, acc);
        } else {
            v8f tmp[WM][WN] = {};
            wmma_blk_k32<WM, WN, BM, BN, HI_LO>(s_xh, s_xl, s_w, wm_id, wn_id, lane16, tmp);
#pragma unroll
            for (u32 ni = 0u; ni < WN; ni++) {
                float sc = s_sc[(wn_id * WN + ni) * 16u + lane16];
#pragma unroll
                for (u32 mi = 0u; mi < WM; mi++) {
#pragma unroll
                    for (u32 e = 0u; e < 8u; e++) acc[mi][ni][e] += sc * tmp[mi][ni][e];
                }
            }
        }
        prim::block_sync();
    }

    store_wmma_grid<WM, WN, SPLIT>(acc, other, bias_p, y, r0, c0, wm_id, wn_id, m, n, mode, split,
                                   lane);
}

template <u32 M_TILE, u32 RN, bool SPLIT>
TESSERA_FN void rocm_mm_bf16_mv_run(const float* x, const u16* w, const float* other,
                                    const u8* bias_p, float* y, u32 m, u32 n, u32 k, u32 mode,
                                    u32 ks) {
    u32 warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u, bx = blockIdx.x;
    u32 bn0 = SPLIT ? bx / ks : bx, split = SPLIT ? bx - bn0 * ks : 0u;
    u32 bn_step = SPLIT ? (gridDim.x / ks) : gridDim.x;
    u32 k8 = k >> 3u;
    u32 s0 = SPLIT ? (split * k8) / ks : 0u, s1 = SPLIT ? ((split + 1u) * k8) / ks : k8;
    for (u32 bn = bn0; bn * (2u * RN) < n; bn += bn_step) {
        u32 c0 = bn * (2u * RN) + warp * RN;
        if (c0 >= n) return;
        u32 cnt = (n - c0 > RN) ? RN : (n - c0);
        float acc[M_TILE][RN] = {};
        for (u32 idx = s0 + lane; idx < s1; idx += 32u) {
            u32 kk = idx << 3u;
            float4 x0[M_TILE], x1[M_TILE];
#pragma unroll
            for (u32 mi = 0u; mi < M_TILE; mi++) {
                const float* xp = x + u64(mi) * k + kk;
                x0[mi] = *reinterpret_cast<const float4*>(xp);
                x1[mi] = *reinterpret_cast<const float4*>(xp + 4u);
            }
            uint4 wv[RN];
#pragma unroll
            for (u32 r = 0u; r < RN; r++) {
                if (r < cnt) wv[r] = *reinterpret_cast<const uint4*>(w + u64(c0 + r) * k + kk);
            }
#pragma unroll
            for (u32 r = 0u; r < RN; r++) {
                if (r < cnt) {
                    float wf[8];
                    unpack8_bf16(wv[r], wf);
#pragma unroll
                    for (u32 mi = 0u; mi < M_TILE; mi++) {
                        acc[mi][r] = fma8(acc[mi][r], wf, x0[mi], x1[mi]);
                    }
                }
            }
        }
#pragma unroll
        for (u32 r = 0u; r < RN; r++) {
            if (r >= cnt) continue;
            u32 col = c0 + r;
            float bv =
                (!SPLIT && lane == 0u && mode != 0u) ? load_mm_bias(mode, other, bias_p, col) : 0.0f;
#pragma unroll
            for (u32 mi = 0u; mi < M_TILE; mi++) {
                if (mi >= m) continue;
                float v = wave_sum(acc[mi][r]);
                if (lane != 0u) continue;
                u64 idx = u64(mi) * n + col;
                if constexpr (SPLIT) {
                    y[(u64(split) * m + mi) * n + col] = v;
                } else {
                    y[idx] = (mode == 0u) ? v : mm_act_val(v, epi::code(mode), bv, other, idx);
                }
            }
        }
    }
}

// K=128 FP16-WMMA GEMM for INT4_G32 or Q4_0, BN=64.
template <u32 BM, bool SPLIT, bool Q4_0>
TESSERA_FN void rocm_mm_int4_k128_run(const float* x, const u8* w, const float* other,
                                      const u8* bias_p, float* y, u32 m, u32 n, u32 k, u32 mode,
                                      u32 ks) {
    typedef _Float16 f16x4 __attribute__((ext_vector_type(4)));
    constexpr u32 BN = 64u, BK = 128u, WM = BM / 16u;
    // Nibble step per lane, and the second f16x4 start nibble.
    constexpr u32 STEP = Q4_0 ? 2u : 1u;
    constexpr u32 HI = Q4_0 ? 1u : 4u;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, lane16 = lane & 15u;
    u32 bx = blockIdx.x, bn = SPLIT ? bx / ks : bx, split = SPLIT ? bx - bn * ks : 0u;
    u32 c0 = bn * BN, r0 = blockIdx.y * BM, ng = k >> 5u, k_chunks = (ng + 3u) >> 2u;
    u32 s0 = SPLIT ? (split * k_chunks) / ks : 0u;
    u32 s1 = SPLIT ? ((split + 1u) * k_chunks) / ks : k_chunks;
    alignas(16) __shared__ _Float16 s_x[BM][BK];
    alignas(16) __shared__ _Float16 s_w[BN][BK];
    v8f acc[WM][1] = {};
    u32 sw = bf16_swizzle<BK>(lane16);
    u32 tr = tid >> 5u, tc = (tid & 31u) << 2u;
    for (u32 ch = s0; ch < s1; ch++) {
        u32 g0 = ch * 4u, kb = g0 << 5u;
#pragma unroll
        for (u32 s = 0u; s < BM / 4u; s++) {
            u32 rl = s * 4u + tr, row = r0 + rl;
            float4 v = (row < m && kb + tc < k)
                           ? *reinterpret_cast<const float4*>(x + u64(row) * k + kb + tc)
                           : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            *reinterpret_cast<f16x4*>(&s_x[rl][tc ^ bf16_swizzle<BK>(rl)]) =
                (f16x4){to_f16_safe(v.x), to_f16_safe(v.y), to_f16_safe(v.z), to_f16_safe(v.w)};
        }
#pragma unroll
        for (u32 p = 0u; p < 2u; p++) {
            u32 gid = p * 128u + tid, cl = gid >> 2u, gi = gid & 3u, col = c0 + cl, g = g0 + gi;
            u32 rsw = bf16_swizzle<BK>(cl), k0 = gi << 5u;
            if (col < n && g < ng) {
                const u16* b16 = reinterpret_cast<const u16*>(w + (u64(col) * ng + g) * 18u);
                _Float16 hsc = __builtin_bit_cast(_Float16, b16[0]);
#pragma unroll
                for (u32 q = 0u; q < 4u; q++) {
                    u32 w4 = u32(b16[1u + q * 2u]) | (u32(b16[2u + q * 2u]) << 16u);
                    f16x4 lo = {hsc * _Float16(int4_nib(w4, 0u)),
                                hsc * _Float16(int4_nib(w4, STEP)),
                                hsc * _Float16(int4_nib(w4, 2u * STEP)),
                                hsc * _Float16(int4_nib(w4, 3u * STEP))};
                    f16x4 hi = {hsc * _Float16(int4_nib(w4, HI)),
                                hsc * _Float16(int4_nib(w4, HI + STEP)),
                                hsc * _Float16(int4_nib(w4, HI + 2u * STEP)),
                                hsc * _Float16(int4_nib(w4, HI + 3u * STEP))};
                    u32 at_lo = k0 + int4_elem<Q4_0>(q * 8u);
                    u32 at_hi = k0 + int4_elem<Q4_0>(q * 8u + HI);
                    *reinterpret_cast<f16x4*>(&s_w[cl][at_lo ^ rsw]) = lo;
                    *reinterpret_cast<f16x4*>(&s_w[cl][at_hi ^ rsw]) = hi;
                }
            } else {
#pragma unroll
                for (u32 q = 0u; q < 8u; q++) {
                    *reinterpret_cast<f16x4*>(&s_w[cl][(k0 + q * 4u) ^ rsw]) = (f16x4){0, 0, 0, 0};
                }
            }
        }
        lds_sync();
#pragma clang loop unroll(disable)
        for (u32 kk = 0u; kk < BK; kk += 16u) {
            f16x16 wf = load_bf16_frag<BK, f16x16>(s_w[warp * 16u + lane16], sw, kk);
#pragma unroll
            for (u32 mi = 0u; mi < WM; mi++) {
                f16x16 xh = load_bf16_frag<BK, f16x16>(s_x[mi * 16u + lane16], sw, kk);
                acc[mi][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(xh, wf, acc[mi][0]);
            }
        }
        lds_sync();
    }
    store_wmma_grid<WM, 1u, SPLIT>(acc, other, bias_p, y, r0, c0, 0u, warp, m, n, mode, split, lane);
}

template <bool SPLIT>
TESSERA_FN void rocm_mm_f32_run(const float* x, const float* w, const float* other,
                                const u8* bias_p, float* y, u32 m, u32 n, u32 k, u32 mode,
                                u32 ks) {
    constexpr u32 BM = 32u, BN = 32u, BK = 32u;
    u32 tid = threadIdx.x, ty = tid >> 3u, tx = tid & 7u, tc = tx << 2u;
    u32 bx = blockIdx.x, bn = SPLIT ? bx / ks : bx, split = SPLIT ? bx - bn * ks : 0u;
    u32 c0 = bn * BN, r0 = blockIdx.y * BM;
    u32 k_tiles = (k + BK - 1u) >> 5u;
    u32 t0 = SPLIT ? (split * k_tiles) / ks : 0u;
    u32 t1 = SPLIT ? ((split + 1u) * k_tiles) / ks : k_tiles;

    __shared__ float s_x[BM][BK + 1u];
    __shared__ float s_w[BN][BK + 1u];
    float acc[2][4] = {};

    for (u32 t = t0; t < t1; t++) {
        u32 kb = t << 5u;
#pragma unroll
        for (u32 s = 0u; s < 2u; s++) {
            u32 rl = ty + s * 16u, row = r0 + rl;
            float4 xv = (row < m && kb + tc < k)
                            ? *reinterpret_cast<const float4*>(x + u64(row) * k + kb + tc)
                            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            s_x[rl][tc] = xv.x;
            s_x[rl][tc + 1u] = xv.y;
            s_x[rl][tc + 2u] = xv.z;
            s_x[rl][tc + 3u] = xv.w;

            u32 cl = ty + s * 16u, col = c0 + cl;
            float4 wv = (col < n && kb + tc < k)
                            ? *reinterpret_cast<const float4*>(w + u64(col) * k + kb + tc)
                            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            s_w[cl][tc] = wv.x;
            s_w[cl][tc + 1u] = wv.y;
            s_w[cl][tc + 2u] = wv.z;
            s_w[cl][tc + 3u] = wv.w;
        }
        prim::block_sync();
#pragma unroll 4
        for (u32 kk = 0u; kk < BK; kk++) {
            float x0 = s_x[ty][kk], x1 = s_x[ty + 16u][kk];
            float w0 = s_w[tc][kk], w1 = s_w[tc + 1u][kk];
            float w2 = s_w[tc + 2u][kk], w3 = s_w[tc + 3u][kk];
            acc[0][0] = fmaf(x0, w0, acc[0][0]);
            acc[0][1] = fmaf(x0, w1, acc[0][1]);
            acc[0][2] = fmaf(x0, w2, acc[0][2]);
            acc[0][3] = fmaf(x0, w3, acc[0][3]);
            acc[1][0] = fmaf(x1, w0, acc[1][0]);
            acc[1][1] = fmaf(x1, w1, acc[1][1]);
            acc[1][2] = fmaf(x1, w2, acc[1][2]);
            acc[1][3] = fmaf(x1, w3, acc[1][3]);
        }
        prim::block_sync();
    }

    u64 plane = u64(m) * n;
#pragma unroll
    for (u32 i = 0u; i < 2u; i++) {
        u32 row = r0 + ty + i * 16u;
        if (row >= m) continue;
#pragma unroll
        for (u32 j = 0u; j < 4u; j++) {
            u32 col = c0 + tc + j;
            if (col >= n) continue;
            u64 idx = u64(row) * n + col;
            if (SPLIT) {
                y[u64(split) * plane + idx] = acc[i][j];
            } else {
                y[idx] = apply_mm_act(acc[i][j], mode, other, bias_p, idx, col);
            }
        }
    }
}

}  // namespace

#define ROCM_MM_MV_THREADS 64
#define ROCM_MM_K128_THREADS 128
#define ROCM_MM_F32_THREADS 128
#define ROCM_MM_RED_THREADS 256
#ifdef ROCM_MM_WAVES
#define ROCM_MM_BOUNDS(NT) \
    __launch_bounds__(NT) __attribute__((amdgpu_waves_per_eu(ROCM_MM_WAVES, 16)))
#define ROCM_MM_BF16_BOUNDS(NT, MINW) \
    __launch_bounds__(NT) __attribute__((amdgpu_waves_per_eu(ROCM_MM_WAVES, 16)))
#else
#define ROCM_MM_BOUNDS(NT) __launch_bounds__(NT)
#define ROCM_MM_BF16_BOUNDS(NT, MINW) \
    __launch_bounds__(NT) __attribute__((amdgpu_waves_per_eu(MINW, 16)))
#endif
#ifdef ROCM_MM_RED_WAVES
#define ROCM_MM_RED_BOUNDS                                                                   \
    __launch_bounds__(ROCM_MM_RED_THREADS)                                                   \
        __attribute__((amdgpu_waves_per_eu(ROCM_MM_RED_WAVES, 16)))
#else
#define ROCM_MM_RED_BOUNDS __launch_bounds__(ROCM_MM_RED_THREADS)
#endif

#define ROCM_MM_BF16_MV_PAIR(NAME, SK_NAME, MT, RN)                                          \
    extern "C" __global__ ROCM_MM_BOUNDS(ROCM_MM_MV_THREADS) void NAME(                      \
        const float* x, const u16* w, const float* other, const u8* bias_p, float* y, u32 m, \
        u32 n, u32 k, u32 mode, u32 ks) {                                                    \
        rocm_mm_bf16_mv_run<MT, RN, false>(x, w, other, bias_p, y, m, n, k, mode, ks);       \
    }                                                                                        \
    extern "C" __global__ ROCM_MM_BOUNDS(ROCM_MM_MV_THREADS) void SK_NAME(                   \
        const float* x, const u16* w, const float* other, const u8* bias_p, float* y, u32 m, \
        u32 n, u32 k, u32 mode, u32 ks) {                                                    \
        rocm_mm_bf16_mv_run<MT, RN, true>(x, w, other, bias_p, y, m, n, k, mode, ks);        \
    }

ROCM_MM_BF16_MV_PAIR(rocm_mm_bf16_mv2, rocm_mm_bf16_mv2_sk, 2u, 2u)
ROCM_MM_BF16_MV_PAIR(rocm_mm_bf16_mv3, rocm_mm_bf16_mv3_sk, 3u, 2u)
ROCM_MM_BF16_MV_PAIR(rocm_mm_bf16_mv4, rocm_mm_bf16_mv4_sk, 4u, 2u)
#undef ROCM_MM_BF16_MV_PAIR

#define ROCM_MM_BF16_DEF(NAME, BM, BN, BK, NT, SPLIT, DBUF, MINW)                             \
    extern "C" __global__ ROCM_MM_BF16_BOUNDS(NT, MINW) void NAME(                            \
        const float* x, const u16* w, const float* other, const u8* bias_p, float* y, u32 m,  \
        u32 n, u32 k, u32 mode, u32 ks) {                                                     \
        rocm_mm_bf16_run<BM, BN, BK, NT, SPLIT, DBUF>(x, w, other, bias_p, y, m, n, k, mode,  \
                                                      ks);                                    \
    }

ROCM_MM_BF16_DEF(rocm_mm_bf16_r16, 16u, 64u, 128u, 128u, false, false, 3)
ROCM_MM_BF16_DEF(rocm_mm_bf16_r16_sk, 16u, 64u, 128u, 128u, true, false, 3)
ROCM_MM_BF16_DEF(rocm_mm_bf16_r32, 32u, 64u, 128u, 128u, false, false, 2)
ROCM_MM_BF16_DEF(rocm_mm_bf16_r32_sk, 32u, 64u, 128u, 128u, true, false, 2)
ROCM_MM_BF16_DEF(rocm_mm_bf16_r64, 64u, 64u, 64u, 128u, false, false, 4)
ROCM_MM_BF16_DEF(rocm_mm_bf16_r64_sk, 64u, 64u, 64u, 128u, true, false, 4)
ROCM_MM_BF16_DEF(rocm_mm_bf16_r64x128, 64u, 128u, 64u, 256u, false, false, 4)
ROCM_MM_BF16_DEF(rocm_mm_bf16_r64x128_sk, 64u, 128u, 64u, 256u, true, false, 4)
ROCM_MM_BF16_DEF(rocm_mm_bf16_r128, 128u, 128u, 64u, 256u, false, false, 4)
ROCM_MM_BF16_DEF(rocm_mm_bf16_r128_sk, 128u, 128u, 64u, 256u, true, false, 4)
#undef ROCM_MM_BF16_DEF

#define ROCM_MM_BLK_DEF(NAME, MX8, BM, BN, NT, SPLIT, Q4_0)                               \
    extern "C" __global__ ROCM_MM_BOUNDS(NT) void NAME(                                   \
        const float* x, const u8* w, const float* other, const u8* bias_p, float* y,      \
        u32 m, u32 n, u32 k, u32 mode, u32 ks) {                                          \
        rocm_mm_blk_run<MX8, BM, BN, NT, SPLIT, Q4_0>(x, w, other, bias_p, y, m, n, k,    \
                                                      mode, ks);                          \
    }

#define ROCM_MM_INT4_K128_DEF(NAME, BM, SPLIT, Q4_0)                                         \
    extern "C" __global__ ROCM_MM_BOUNDS(ROCM_MM_K128_THREADS) void NAME(                    \
        const float* x, const u8* w, const float* other, const u8* bias_p, float* y, u32 m,  \
        u32 n, u32 k, u32 mode, u32 ks) {                                                    \
        rocm_mm_int4_k128_run<BM, SPLIT, Q4_0>(x, w, other, bias_p, y, m, n, k, mode, ks);   \
    }

// One nibble form: K=128 tiles, then block tiles.
#define ROCM_MM_INT4_FORM(PRE, Q4_0)                                     \
    ROCM_MM_INT4_K128_DEF(PRE##_r16, 16u, false, Q4_0)                   \
    ROCM_MM_INT4_K128_DEF(PRE##_r16_sk, 16u, true, Q4_0)                 \
    ROCM_MM_INT4_K128_DEF(PRE##_r32, 32u, false, Q4_0)                   \
    ROCM_MM_INT4_K128_DEF(PRE##_r32_sk, 32u, true, Q4_0)                 \
    ROCM_MM_BLK_DEF(PRE##_r64, false, 64u, 64u, 128u, false, Q4_0)       \
    ROCM_MM_BLK_DEF(PRE##_r64_sk, false, 64u, 64u, 128u, true, Q4_0)     \
    ROCM_MM_BLK_DEF(PRE##_r128, false, 128u, 128u, 256u, false, Q4_0)    \
    ROCM_MM_BLK_DEF(PRE##_r128_sk, false, 128u, 128u, 256u, true, Q4_0)

ROCM_MM_INT4_FORM(rocm_mm_int4, false)
ROCM_MM_INT4_FORM(rocm_mm_q4_0, true)
#undef ROCM_MM_INT4_FORM
#undef ROCM_MM_INT4_K128_DEF
ROCM_MM_BLK_DEF(rocm_mm_mxfp8_r16, true, 16u, 64u, 128u, false, false)
ROCM_MM_BLK_DEF(rocm_mm_mxfp8_r16_sk, true, 16u, 64u, 128u, true, false)
ROCM_MM_BLK_DEF(rocm_mm_mxfp8_r64, true, 64u, 64u, 128u, false, false)
ROCM_MM_BLK_DEF(rocm_mm_mxfp8_r64_sk, true, 64u, 64u, 128u, true, false)
ROCM_MM_BLK_DEF(rocm_mm_mxfp8_r128, true, 128u, 64u, 256u, false, false)
ROCM_MM_BLK_DEF(rocm_mm_mxfp8_r128_sk, true, 128u, 64u, 256u, true, false)
#undef ROCM_MM_BLK_DEF

extern "C" __global__ ROCM_MM_BOUNDS(ROCM_MM_F32_THREADS) void rocm_mm_f32(
    const float* x, const float* w, const float* other, const u8* bias_p, float* y, u32 m, u32 n,
    u32 k, u32 mode, u32 ks) {
    rocm_mm_f32_run<false>(x, w, other, bias_p, y, m, n, k, mode, ks);
}

extern "C" __global__ ROCM_MM_BOUNDS(ROCM_MM_F32_THREADS) void rocm_mm_f32_sk(
    const float* x, const float* w, const float* other, const u8* bias_p, float* y, u32 m, u32 n,
    u32 k, u32 mode, u32 ks) {
    rocm_mm_f32_run<true>(x, w, other, bias_p, y, m, n, k, mode, ks);
}

extern "C" __global__ ROCM_MM_RED_BOUNDS void rocm_mm_reduce(
    const float* part, const float* other, const u8* bias_p, float* y, u32 m, u32 n, u32 ks,
    u32 mode) {
    u64 idx = u64(blockIdx.x) * 256u + threadIdx.x;
    u64 total = u64(m) * n;
    if (idx >= total) return;
    float sum = 0.0f;
    for (u32 s = 0u; s < ks; s++) sum += part[u64(s) * total + idx];
    u32 col = static_cast<u32>(idx % n);
    y[idx] = apply_mm_act(sum, mode, other, bias_p, idx, col);
}

#undef ROCM_MM_BOUNDS
#undef ROCM_MM_BF16_BOUNDS
#undef ROCM_MM_RED_BOUNDS
#undef ROCM_MM_MV_THREADS
#undef ROCM_MM_K128_THREADS
#undef ROCM_MM_F32_THREADS
#undef ROCM_MM_RED_THREADS

#endif
