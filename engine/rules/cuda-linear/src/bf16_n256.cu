#include <tessera/1/core>
#include <tessera/1/epilogue>
#include <tessera/1/mma>
#include <tessera/1/matmul>
#include "prefill_util.cuh"

#if defined(TESSERA_CUDA)

using namespace tessera;

#define CBF_THREADS 512
#define CBF_MIN_BLK 1
#define CBF_RED_THREADS 256
#define CBF_RED_MIN_BLK 4

namespace {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define CBF_AMPERE 1
#else
#define CBF_AMPERE 0
#endif

#if CBF_AMPERE

// 128x256x32 3-stage dynamic SMEM: 3*(128*64 + 256*64) = 73,728 B (72.0 KiB)
union alignas(16) cbf_smem {
    struct {
        u32 sx[3][128][16];
        u32 sw[3][256][16];
    } k;
    float out[64][260];
};

TESSERA_FN void cbf_mma_stage(
    const u32 (*sx)[16], const u32 (*sw)[16], u32 m_base, u32 n_base, u32 lane,
    float acc[4][4][4]) {
    u32 lar = lane & 15u, lah = lane >> 4u;
    u32 lbr = (lah << 3u) | (lane & 7u), lbh = (lane >> 3u) & 1u;
#pragma unroll
    for (u32 kk = 0u; kk < 2u; kk++) {
        u32 b[4][2];
#pragma unroll
        for (u32 q = 0u; q < 2u; q++) {
            u32 br = m_base + (q << 4u) + lbr, tmp[4];
            prefill_ldm4(tmp, &sx[br][prefill_swiz16(br, (kk << 1u) | lbh)]);
            b[q << 1u][0] = tmp[0]; b[q << 1u][1] = tmp[1];
            b[(q << 1u) + 1u][0] = tmp[2]; b[(q << 1u) + 1u][1] = tmp[3];
        }
        u32 a_cur[4];
        {
            u32 ar0 = n_base + lar;
            prefill_ldm4(a_cur, &sw[ar0][prefill_swiz16(ar0, (kk << 1u) | lah)]);
        }
#pragma unroll
        for (u32 ni = 0u; ni < 4u; ni++) {
            u32 a_nxt[4];
            if (ni < 3u) {
                u32 arn = n_base + ((ni + 1u) << 4u) + lar;
                prefill_ldm4(a_nxt, &sw[arn][prefill_swiz16(arn, (kk << 1u) | lah)]);
            }
#pragma unroll
            for (u32 mi = 0u; mi < 4u; mi++) prefill_mma_bf16(acc[ni][mi], a_cur, b[mi]);
            if (ni < 3u) {
                a_cur[0] = a_nxt[0]; a_cur[1] = a_nxt[1];
                a_cur[2] = a_nxt[2]; a_cur[3] = a_nxt[3];
            }
        }
    }
}

#if !defined(X_BF16)
TESSERA_FN uint4 cbf_pk8(float4 a, float4 b) {
    return make_uint4(mma::f32x2_to_bf16x2(a.x, a.y), mma::f32x2_to_bf16x2(a.z, a.w),
                      mma::f32x2_to_bf16x2(b.x, b.y), mma::f32x2_to_bf16x2(b.z, b.w));
}

TESSERA_FN void cbf_ld8_cs(
    const float* __restrict__ x, u32 row, u32 k, u32 kk, bool ok, float4& a, float4& b) {
    if (ok) {
        const float* p = x + u64(row) * k + kk;
        a = __ldcs(reinterpret_cast<const float4*>(p));
        b = __ldcs(reinterpret_cast<const float4*>(p + 4u));
    }
}
#endif

TESSERA_FN void cbf_issue(
    cbf_smem& sm, u32 st, u32 si, const mma::x_t* __restrict__ xp,
    const u16* __restrict__ w0, const u16* __restrict__ w1,
    u32 k, u32 tr, u32 tc, u32 tsw, u32 okm) {
    u32 kk = (si << 5u) + (tc << 3u);
    bool kok = kk < k;
    matmul::cp16(&sm.k.sw[st][tr][tsw], w0 + kk, (okm & 1u) && kok);
    matmul::cp16(&sm.k.sw[st][tr + 128u][tsw], w1 + kk, (okm & 2u) && kok);
#if defined(X_BF16)
    matmul::cp16(&sm.k.sx[st][tr][tsw], xp + kk, (okm & 4u) && kok);
#else
    (void)xp;
#endif
    matmul::cp_commit();
}

template <u32 OUT_MODE, bool SPLIT>
TESSERA_FN void cbf_n256_run(
    const mma::x_t* __restrict__ x,
    const u16* __restrict__ w,
    const mma::o_t* __restrict__ other,
    const u8* __restrict__ bias_p,
    mma::y_t* __restrict__ out,
    u32 m,
    u32 n,
    u32 k,
    u32 mode,
    u32 ks) {
    extern __shared__ u8 raw_smem[];
    cbf_smem& sm = *reinterpret_cast<cbf_smem*>(raw_smem);

    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 wm = warp >> 2u, wn = warp & 3u;
    u32 mb = (m + 127u) >> 7u;
    u32 p = SPLIT ? blockIdx.x : 0u;
    if (p >= ks || blockIdx.y >= mb) return;

    u32 r0 = blockIdx.y << 7u;
    u32 m_base = wm << 5u, n_base = wn << 6u;
    u32 steps = (k + 31u) >> 5u;
    u32 s0 = SPLIT ? ((p * steps) / ks) : 0u;
    u32 s1 = SPLIT ? (((p + 1u) * steps) / ks) : steps;

    u32 tr = tid >> 2u, tc = tid & 3u;
    u32 tsw = prefill_swiz16(tr, tc);
    u32 okm = u32(tr < n) | (u32(tr + 128u < n) << 1u) | (u32(r0 + tr < m) << 2u);
    const u16* w0 = w + u64(tr) * k;
    const u16* w1 = w0 + u64(128u) * k;
    const mma::x_t* xp = x + u64(r0 + tr) * k;

    float acc[4][4][4];
#pragma unroll
    for (u32 ni = 0u; ni < 4u; ni++)
#pragma unroll
        for (u32 mi = 0u; mi < 4u; mi++)
            acc[ni][mi][0] = acc[ni][mi][1] = acc[ni][mi][2] = acc[ni][mi][3] = 0.0f;

#pragma unroll
    for (u32 pr = 0u; pr < 2u; pr++) {
        u32 si = s0 + pr;
        if (si < s1) {
            cbf_issue(sm, pr, si, xp, w0, w1, k, tr, tc, tsw, okm);
#if !defined(X_BF16)
            u32 kk = (si << 5u) + (tc << 3u);
            bool xok = ((okm & 4u) != 0u) && (kk < k);
            float4 v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), v1 = v0;
            cbf_ld8_cs(x, r0 + tr, k, kk, xok, v0, v1);
            *reinterpret_cast<uint4*>(&sm.k.sx[pr][tr][tsw]) =
                xok ? cbf_pk8(v0, v1) : make_uint4(0u, 0u, 0u, 0u);
#endif
        } else {
            matmul::cp_commit();
        }
    }

    u32 st = 0u, ns = 2u;
#pragma unroll 1
    for (u32 s = s0; s < s1; s++) {
        u32 nxt = s + 2u;
        bool hn = nxt < s1;
        matmul::cp_wait1();
        prim::block_sync();
        if (hn) cbf_issue(sm, ns, nxt, xp, w0, w1, k, tr, tc, tsw, okm);
        else matmul::cp_commit();
#if !defined(X_BF16)
        u32 kn = (nxt << 5u) + (tc << 3u);
        bool xok = hn && ((okm & 4u) != 0u) && (kn < k);
        float4 v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), v1 = v0;
        cbf_ld8_cs(x, r0 + tr, k, kn, xok, v0, v1);
        cbf_mma_stage(sm.k.sx[st], sm.k.sw[st], m_base, n_base, lane, acc);
        if (hn) {
            *reinterpret_cast<uint4*>(&sm.k.sx[ns][tr][tsw]) =
                xok ? cbf_pk8(v0, v1) : make_uint4(0u, 0u, 0u, 0u);
        }
#else
        cbf_mma_stage(sm.k.sx[st], sm.k.sw[st], m_base, n_base, lane, acc);
#endif
        st = (st == 2u) ? 0u : (st + 1u);
        ns = (ns == 2u) ? 0u : (ns + 1u);
    }
    matmul::cp_wait0();

    u32 g = lane >> 2u, t = lane & 3u;
    u32 sr = tid >> 6u, sc4 = (tid & 63u) << 2u;
    prefill_store_2pass<4u, 4u, 260u, 64u, 8u, OUT_MODE, SPLIT>(
        sm.out, acc, other, bias_p, out, m, n, r0, 0u, p, wm, n_base, g, t, sr, sc4, mode);
}

template <u32 OUT_MODE>
TESSERA_FN void cbf_reduce_run(
    const float* __restrict__ part,
    const mma::o_t* __restrict__ other,
    const u8* __restrict__ bias_p,
    mma::y_t* __restrict__ out,
    u32 m,
    u32 n,
    u32 ks,
    u32 mode) {
    u64 idx = u64(blockIdx.x) * 256ull + threadIdx.x;
    u32 n4 = n >> 2u;
    u64 total = u64(m) * n4;
    if (idx >= total) return;
    u32 row = u32(idx / n4);
    u32 col = u32(idx - u64(row) * n4) << 2u;
    u64 off = u64(row) * n + col;
    u64 mn = u64(m) * n;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (u32 p = 0u; p < ks; p++) {
        float4 s = *reinterpret_cast<const float4*>(part + u64(p) * mn + off);
        acc.x += s.x; acc.y += s.y; acc.z += s.z; acc.w += s.w;
    }
    if constexpr (OUT_MODE == 0u) {
        prefill_st_cs4(out + off, acc);
    } else if constexpr (OUT_MODE == 1u) {
        acc.x = epi::apply(acc.x, EPI_SIGMOID, 0.0f);
        acc.y = epi::apply(acc.y, EPI_SIGMOID, 0.0f);
        acc.z = epi::apply(acc.z, EPI_SIGMOID, 0.0f);
        acc.w = epi::apply(acc.w, EPI_SIGMOID, 0.0f);
        prefill_st_cs4(out + off, acc);
    } else {
        float b[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        u32 code = epi::code(mode);
        if (code == EPI_BIAS_ADD) matmul::load_b4(bias_p, col, epi::bias_bf16(mode), b);
        else if (epi::per_col(code)) mma::load_o4(other + col, b);
        prefill_epi_st4(out, other, off, b, acc, mode);
    }
}

#endif  // CBF_AMPERE

}  // namespace

// 128x256x32 3-stage streaming-X BF16 matmul (plain epilogue).
extern "C" __global__ __launch_bounds__(CBF_THREADS, CBF_MIN_BLK)
void cuda_bf16_n256_plain(
    const mma::x_t* __restrict__ x, const u16* __restrict__ w, const mma::o_t* __restrict__ o,
    const u8* __restrict__ b, mma::y_t* __restrict__ y, u32 m, u32 n, u32 k, u32 mode) {
#if CBF_AMPERE
    cbf_n256_run<0u, false>(x, w, o, b, y, m, n, k, mode, 1u);
#else
    (void)x; (void)w; (void)o; (void)b; (void)y; (void)m; (void)n; (void)k; (void)mode;
#endif
}

// 128x256x32 3-stage streaming-X BF16 matmul (fused sigmoid).
extern "C" __global__ __launch_bounds__(CBF_THREADS, CBF_MIN_BLK)
void cuda_bf16_n256_sig(
    const mma::x_t* __restrict__ x, const u16* __restrict__ w, const mma::o_t* __restrict__ o,
    const u8* __restrict__ b, mma::y_t* __restrict__ y, u32 m, u32 n, u32 k, u32 mode) {
#if CBF_AMPERE
    cbf_n256_run<1u, false>(x, w, o, b, y, m, n, k, mode, 1u);
#else
    (void)x; (void)w; (void)o; (void)b; (void)y; (void)m; (void)n; (void)k; (void)mode;
#endif
}

// 128x256x32 3-stage streaming-X BF16 matmul (general epilogue).
extern "C" __global__ __launch_bounds__(CBF_THREADS, CBF_MIN_BLK)
void cuda_bf16_n256_epi(
    const mma::x_t* __restrict__ x, const u16* __restrict__ w, const mma::o_t* __restrict__ o,
    const u8* __restrict__ b, mma::y_t* __restrict__ y, u32 m, u32 n, u32 k, u32 mode) {
#if CBF_AMPERE
    cbf_n256_run<2u, false>(x, w, o, b, y, m, n, k, mode, 1u);
#else
    (void)x; (void)w; (void)o; (void)b; (void)y; (void)m; (void)n; (void)k; (void)mode;
#endif
}

// 128x256x32 3-stage uneven split-K BF16 matmul (writes f32 partials).
extern "C" __global__ __launch_bounds__(CBF_THREADS, CBF_MIN_BLK)
void cuda_bf16_n256_sk(
    const mma::x_t* __restrict__ x, const u16* __restrict__ w, mma::y_t* __restrict__ part,
    u32 m, u32 n, u32 k, u32 ks) {
#if CBF_AMPERE
    cbf_n256_run<0u, true>(x, w, nullptr, nullptr, part, m, n, k, 0u, ks);
#else
    (void)x; (void)w; (void)part; (void)m; (void)n; (void)k; (void)ks;
#endif
}

// Split-K reduction for cuda_bf16_n256_sk (plain).
extern "C" __global__ __launch_bounds__(CBF_RED_THREADS, CBF_RED_MIN_BLK)
void cuda_bf16_n256_reduce_plain(
    const float* __restrict__ part, const mma::o_t* __restrict__ o, const u8* __restrict__ b,
    mma::y_t* __restrict__ y, u32 m, u32 n, u32 ks, u32 mode) {
#if CBF_AMPERE
    cbf_reduce_run<0u>(part, o, b, y, m, n, ks, mode);
#else
    (void)part; (void)o; (void)b; (void)y; (void)m; (void)n; (void)ks; (void)mode;
#endif
}

// Split-K reduction for cuda_bf16_n256_sk (fused sigmoid).
extern "C" __global__ __launch_bounds__(CBF_RED_THREADS, CBF_RED_MIN_BLK)
void cuda_bf16_n256_reduce_sig(
    const float* __restrict__ part, const mma::o_t* __restrict__ o, const u8* __restrict__ b,
    mma::y_t* __restrict__ y, u32 m, u32 n, u32 ks, u32 mode) {
#if CBF_AMPERE
    cbf_reduce_run<1u>(part, o, b, y, m, n, ks, mode);
#else
    (void)part; (void)o; (void)b; (void)y; (void)m; (void)n; (void)ks; (void)mode;
#endif
}

// Split-K reduction for cuda_bf16_n256_sk (general epilogue).
extern "C" __global__ __launch_bounds__(CBF_RED_THREADS, CBF_RED_MIN_BLK)
void cuda_bf16_n256_reduce_epi(
    const float* __restrict__ part, const mma::o_t* __restrict__ o, const u8* __restrict__ b,
    mma::y_t* __restrict__ y, u32 m, u32 n, u32 ks, u32 mode) {
#if CBF_AMPERE
    cbf_reduce_run<2u>(part, o, b, y, m, n, ks, mode);
#else
    (void)part; (void)o; (void)b; (void)y; (void)m; (void)n; (void)ks; (void)mode;
#endif
}

#endif
