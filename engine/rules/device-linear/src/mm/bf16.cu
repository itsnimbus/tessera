#include <tessera/1/core>
#include <tessera/1/mma>
#include "common.cuh"

#if defined(TESSERA_CUDA)

#ifndef MM_BF64_BLK
#define MM_BF64_BLK 3
#endif
#ifndef MM_BF64_SK_BLK
#define MM_BF64_SK_BLK 3
#endif
#ifndef MM_BF128_BLK
#define MM_BF128_BLK 2
#endif
#ifndef MM_BF128X128_BLK
#define MM_BF128X128_BLK 2
#endif

static __device__ __forceinline__ void bf_ldm4(u32 (&r)[4], const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(static_cast<u32>(__cvta_generic_to_shared(p))));
#else
    (void)p; r[0] = r[1] = r[2] = r[3] = 0u;
#endif
}
template <u32 KS> static __device__ __forceinline__ u32 bf_swiz(u32 r, u32 c) {
    return (c ^ (KS == 32u ? (r & 7u) : ((r >> 1u) & 3u))) << 2u;
}
template <u32 KS_N, u32 NI, u32 KS>
static __device__ __forceinline__ void bf_mma_stage(
    const u32 (*sx)[KS], const u32 (*sw)[KS], u32 mb, u32 nb, u32 lane, float acc[NI][4][4]) {
    u32 lar = lane & 15u, lah = lane >> 4u, lbr = (lah << 3u) | (lane & 7u), lbh = (lane >> 3u) & 1u;
#pragma unroll
    for (u32 k = 0u; k < KS_N; k++) {
        u32 b[4][2];
#pragma unroll
        for (u32 q = 0u; q < 2u; q++) {
            u32 br = mb + (q << 4u) + lbr, t[4]; bf_ldm4(t, &sx[br][bf_swiz<KS>(br, (k << 1u) | lbh)]);
            b[q << 1u][0] = t[0]; b[q << 1u][1] = t[1]; b[(q << 1u) + 1u][0] = t[2]; b[(q << 1u) + 1u][1] = t[3];
        }
#pragma unroll
        for (u32 ni = 0u; ni < NI; ni++) {
            u32 ar = nb + (ni << 4u) + lar, a[4]; bf_ldm4(a, &sw[ar][bf_swiz<KS>(ar, (k << 1u) | lah)]);
#pragma unroll
            for (u32 mi = 0u; mi < 4u; mi++) dl_mma_bf16(acc[ni][mi], a, b[mi]);
        }
    }
}
template <u32 NI, u32 OS>
static __device__ __forceinline__ void bf_stage_out(
    float (&sm)[64][OS], const float acc[NI][4][4], u32 ro, u32 nb, u32 lane) {
    u32 g = lane >> 2u, t = lane & 3u;
#pragma unroll
    for (u32 ni = 0u; ni < NI; ni++) {
        u32 c0 = nb + (ni << 4u) + g, c1 = c0 + 8u;
#pragma unroll
        for (u32 mi = 0u; mi < 4u; mi++) {
            u32 r = ro + (mi << 3u) + (t << 1u);
            sm[r][c0] = acc[ni][mi][0]; sm[r][c1] = acc[ni][mi][2];
            sm[r + 1u][c0] = acc[ni][mi][1]; sm[r + 1u][c1] = acc[ni][mi][3];
        }
    }
}

#if !defined(X_BF16)
template <bool NC> static __device__ __forceinline__ float4 bf_ld4(const float* p) {
    if constexpr (NC) { uint4 u = fg_ld_nc4(p); return make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w)); }
    return *reinterpret_cast<const float4*>(p);
}
static __device__ __forceinline__ uint4 bf_pk8(float4 a, float4 b) {
    return make_uint4(mma::f32x2_to_bf16x2(a.x, a.y), mma::f32x2_to_bf16x2(a.z, a.w),
                      mma::f32x2_to_bf16x2(b.x, b.y), mma::f32x2_to_bf16x2(b.z, b.w));
}
template <bool NC> static __device__ __forceinline__ void bf_ld8(
    const float* x, u32 r, u32 k, u32 kk, bool ok, float4& a, float4& b) {
    if (ok) { const float* p = x + u64(r) * k + kk; a = bf_ld4<NC>(p); b = bf_ld4<NC>(p + 4u); }
}
template <bool NC> static __device__ __forceinline__ void bf_pk_sm(
    u32* d, const float* x, u32 r, u32 k, u32 kk, bool ok) {
    float4 a = make_float4(0, 0, 0, 0), b = a; bf_ld8<NC>(x, r, k, kk, ok, a, b);
    *reinterpret_cast<uint4*>(d) = ok ? bf_pk8(a, b) : make_uint4(0, 0, 0, 0);
}
template <bool NC, u32 HALF, u32 KS> static __device__ __forceinline__ void bf_pk_pair(
    u32 (*sx)[KS], u32 tr, u32 tsw0, u32 tsw1, const float* x, u32 r0, u32 k, u32 kk, bool x0, bool x1) {
    bool ok = kk < k;
    bf_pk_sm<NC>(&sx[tr][tsw0], x, r0 + tr, k, kk, x0 && ok);
    bf_pk_sm<NC>(&sx[tr + HALF][tsw1], x, r0 + tr + HALF, k, kk, x1 && ok);
}
template <bool NC, u32 KS_N, u32 NI, u32 KS, u32 HALF>
static __device__ __forceinline__ void bf_mma_step(
    u32 (*sx_cur)[KS], u32 (*sx_nxt)[KS], const u32 (*sw_cur)[KS], const float* x,
    u32 r0, u32 k, u32 kn, u32 tr, u32 tsw0, u32 tsw1, bool x0, bool x1, bool hn,
    u32 m_base, u32 n_base, u32 lane, float acc[NI][4][4]) {
    float4 v00 = make_float4(0, 0, 0, 0), v01 = v00, v10 = v00, v11 = v00;
    bool ko = hn && kn < k;
    bf_ld8<NC>(x, r0 + tr, k, kn, ko && x0, v00, v01);
    bf_ld8<NC>(x, r0 + tr + HALF, k, kn, ko && x1, v10, v11);
    bf_mma_stage<KS_N, NI, KS>(sx_cur, sw_cur, m_base, n_base, lane, acc);
    if (hn) {
        *reinterpret_cast<uint4*>(&sx_nxt[tr][tsw0]) = (ko && x0) ? bf_pk8(v00, v01) : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sx_nxt[tr + HALF][tsw1]) = (ko && x1) ? bf_pk8(v10, v11) : make_uint4(0, 0, 0, 0);
    }
}
#endif

template <u32 SH, u32 OS, bool SPLIT>
static __device__ __forceinline__ void bf_drain_out(
    const float (&sm)[64][OS], const mma::o_t* other, const u8* bias_p,
    mma::y_t* out, u32 br, u32 n0, u32 m, u32 n, u32 mode, u32 p, u32 tid) {
    u32 sr = tid >> SH, sc4 = (tid & ((1u << SH) - 1u)) << 2u, col = n0 + sc4;
    bool vec4 = (n & 3u) == 0u;
#pragma unroll
    for (u32 dr = 0u; dr < 64u; dr += (256u >> SH)) {
        u32 row = br + sr + dr;
        if (row >= m || col >= n) continue;
        float4 v = *reinterpret_cast<const float4*>(&sm[sr + dr][sc4]);
        float vals[4] = {v.x, v.y, v.z, v.w};
        u64 off = u64(SPLIT ? (p * m + row) : row) * n + col;
        if (vec4 && col + 3u < n) {
#if defined(MM_ROW_SCALE_ADD)
            if (!SPLIT) {
                float s = matmul::load_b1(bias_p, row, epi::bias_bf16(mode)), o[4]; mma::load_o4(other + off, o);
                for (u32 j = 0u; j < 4u; j++) vals[j] = vals[j] * s + o[j];
            }
#else
            if (!SPLIT && mode != 0u) {
                u32 code = epi::code(mode); float b[4] = {0, 0, 0, 0};
                if (code == EPI_BIAS_ADD) matmul::load_b4(bias_p, col, epi::bias_bf16(mode), b);
                else if (epi::per_col(code)) mma::load_o4(other + col, b);
                matmul::apply_epi4(other, off, b, vals, mode);
            }
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#if defined(Y_BF16)
            u32 lo = mma::f32x2_to_bf16x2(vals[0], vals[1]), hi = mma::f32x2_to_bf16x2(vals[2], vals[3]);
            asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};" :: "l"(out + off), "r"(lo), "r"(hi));
#else
            asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(out + off), "f"(vals[0]), "f"(vals[1]), "f"(vals[2]), "f"(vals[3]));
#endif
#else
            mma::store_y4(out + off, make_float4(vals[0], vals[1], vals[2], vals[3]));
#endif
        } else {
#if defined(MM_ROW_SCALE_ADD)
            float s = SPLIT ? 1.0f : matmul::load_b1(bias_p, row, epi::bias_bf16(mode));
            for (u32 j = 0u; j < 4u; j++) if (col + j < n) mma::store_y(out, off + j, SPLIT ? vals[j] : (vals[j] * s + mma::load_o(other, off + j)));
#else
#pragma unroll
            for (u32 j = 0u; j < 4u; j++) if (col + j < n)
                mma::store_y(out, off + j, SPLIT ? vals[j] : matmul::epilogue(vals[j], other, off + j, col + j, mode, bias_p));
#endif
        }
    }
}

template <u32 BN> union alignas(16) bf_smem { struct { u32 sw[2][BN][32]; u32 sx[2][64][32]; } k; float out[64][BN + 4u]; };
union alignas(16) bf128x128_smem { struct { u32 sw[3][128][16]; u32 sx[3][128][16]; } k; float out[64][132]; };

template <u32 BN, bool SPLIT>
static __device__ __forceinline__ void fg_bf16_tile(
    const mma::x_t* x, const u16* w, const mma::o_t* other, const u8* bias_p,
    mma::y_t* out, u32 m, u32 n, u32 k, u32 mode, u32 ks, bf_smem<BN>& sm) {
    constexpr u32 NI = BN >> 6u, NSH = (BN == 128u) ? 7u : 6u, WNS = (BN == 128u) ? 5u : 4u;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, nb = (n + BN - 1u) >> NSH, mb = (m + 63u) >> 6u;
    u32 ob = SPLIT ? (blockIdx.x % nb) : blockIdx.x, p = SPLIT ? (blockIdx.x / nb) : 0u;
    if (ob >= nb || p >= ks || blockIdx.y >= mb) return;
    u32 bx = ob, by = blockIdx.y; if constexpr (!SPLIT) matmul::swizzle(nb, mb, ob, blockIdx.y, bx, by);
    u32 n0 = bx << NSH, r0 = by << 6u, n_base = (warp & 3u) << WNS, m_base = (warp >> 2u) << 5u;
    u32 steps = (k + 63u) >> 6u, sp = SPLIT ? ((steps + ks - 1u) / ks) : steps;
    u32 s0 = SPLIT ? (p * sp) : 0u, s1 = SPLIT ? min(steps, s0 + sp) : steps;
    u32 tr = tid >> 3u, tc = tid & 7u, tsw = bf_swiz<32u>(tr, tc);
    bool w_ok[4] = {n0 + tr < n, n0 + tr + 32u < n, BN == 128u && n0 + tr + 64u < n, BN == 128u && n0 + tr + 96u < n};
    bool x0 = r0 + tr < m, x1 = r0 + tr + 32u < m; float acc[NI][4][4] = {}; u64 wp = matmul::evict_pol();
    auto issue = [&](u32 st, u32 si) {
        u32 kk = (si << 6u) + (tc << 3u); bool kok = kk < k;
#pragma unroll
        for (u32 q = 0u; q < (BN >> 5u); q++)
            matmul::cp16_evict(&sm.k.sw[st][tr + (q << 5u)][tsw], w + u64(n0 + tr + (q << 5u)) * k + kk, w_ok[q] && kok, wp);
#if defined(X_BF16)
        matmul::cp16(&sm.k.sx[st][tr][tsw], x + u64(r0 + tr) * k + kk, x0 && kok);
        matmul::cp16(&sm.k.sx[st][tr + 32u][tsw], x + u64(r0 + tr + 32u) * k + kk, x1 && kok);
#endif
        matmul::cp_commit();
    };
    if (s0 < s1) {
        issue(0u, s0);
#if !defined(X_BF16)
        bf_pk_pair<false, 32u, 32u>(sm.k.sx[0], tr, tsw, tsw, x, r0, k, (s0 << 6u) + (tc << 3u), x0, x1);
#endif
    }
    for (u32 s = s0; s < s1; s++) {
        u32 st = (s - s0) & 1u, nxt = st ^ 1u; bool hn = s + 1u < s1;
        if (hn) { issue(nxt, s + 1u); matmul::cp_wait1(); } else { matmul::cp_wait0(); }
        prim::block_sync();
#if !defined(X_BF16)
        bf_mma_step<false, 4u, NI, 32u, 32u>(sm.k.sx[st], sm.k.sx[nxt], sm.k.sw[st], x, r0, k, ((s + 1u) << 6u) + (tc << 3u), tr, tsw, tsw, x0, x1, hn, m_base, n_base, lane, acc);
#else
        bf_mma_stage<4u, NI, 32u>(sm.k.sx[st], sm.k.sw[st], m_base, n_base, lane, acc);
#endif
        if (hn) prim::block_sync();
    }
    prim::block_sync(); bf_stage_out<NI, BN + 4u>(sm.out, acc, m_base, n_base, lane); prim::block_sync();
    bf_drain_out<(BN == 128u) ? 5u : 4u, BN + 4u, SPLIT>(sm.out, other, bias_p, out, r0, n0, m, n, mode, p, tid);
}

static __device__ __forceinline__ void bf128x128_swizzle(
    u32 nb, u32 mb, u32 ob, u32 by_in, u32 k, u32& bx, u32& by) {
    // 12 MiB L2 strip swizzle with lower DRAM sweep.
    u32 kk = max(k, 1u), sw_n = min(nb, max(4u, 49152u / kk));
#if defined(X_BF16)
    constexpr u64 XM = 1ull; u32 sw_m = min(mb, max(4u, 49152u / kk));
#else
    constexpr u64 XM = 2ull; u32 sw_m = min(mb, max(4u, 24576u / kk));
#endif
    u32 sn = (nb + sw_n - 1u) / sw_n, sm = (mb + sw_m - 1u) / sw_m, lin = by_in * nb + ob;
    if (u64(mb) * XM + u64(sm) * u64(nb) < u64(nb) + u64(sn) * u64(mb) * XM) {
        u32 grp = sw_m * nb, g = lin / grp, rem = lin - g * grp, ht = min(sw_m, mb - g * sw_m);
        u32 xi = rem / ht; bx = (g & 1u) ? (nb - 1u - xi) : xi; by = g * sw_m + (rem - xi * ht);
    } else {
        u32 grp = sw_n * mb, g = lin / grp, rem = lin - g * grp, wd = min(sw_n, nb - g * sw_n);
        u32 yi = rem / wd; by = (g & 1u) ? (mb - 1u - yi) : yi; bx = g * sw_n + (rem - yi * wd);
    }
}

static __device__ __forceinline__ void fg_bf16_128x128(
    const mma::x_t* x, const u16* w, const mma::o_t* other, const u8* bias_p,
    mma::y_t* out, u32 m, u32 n, u32 k, u32 mode, bf128x128_smem& sm) {
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, wm = warp >> 1u;
    u32 nb = (n + 127u) >> 7u, mb = (m + 127u) >> 7u; if (blockIdx.x >= nb || blockIdx.y >= mb) return;
    u32 bx = blockIdx.x, by = blockIdx.y; bf128x128_swizzle(nb, mb, blockIdx.x, blockIdx.y, k, bx, by);
    u32 n0 = bx << 7u, r0 = by << 7u, m_base = wm << 5u, n_base = (warp & 1u) << 6u, steps = (k + 31u) >> 5u;
    u32 tr = tid >> 2u, tc = tid & 3u, tsw = bf_swiz<16u>(tr, tc);
    u32 okm = u32(n0 + tr < n) | (u32(n0 + tr + 64u < n) << 1u) | (u32(r0 + tr < m) << 2u) | (u32(r0 + tr + 64u < m) << 3u);
    float acc[4][4][4] = {}; u64 wp = matmul::evict_pol();
#if defined(X_BF16)
    const u16 *wp0 = w + u64(n0 + tr) * k + (tc << 3u), *xp0 = x + u64(r0 + tr) * k + (tc << 3u);
    auto issue = [&](u32 st, u32 si) {
        u32 off = si << 5u; bool kok = off + (tc << 3u) < k; u64 k64 = u64(k) << 6u;
        const u16 *wpi = wp0 + off, *xpi = xp0 + off;
        matmul::cp16_evict(&sm.k.sw[st][tr][tsw], wpi, (okm & 1u) && kok, wp);
        matmul::cp16_evict(&sm.k.sw[st][tr + 64u][tsw], wpi + k64, (okm & 2u) && kok, wp);
        matmul::cp16(&sm.k.sx[st][tr][tsw], xpi, (okm & 4u) && kok);
        matmul::cp16(&sm.k.sx[st][tr + 64u][tsw], xpi + k64, (okm & 8u) && kok);
        matmul::cp_commit();
    };
#else
    auto issue = [&](u32 st, u32 si) {
        u32 kk = (si << 5u) + (tc << 3u); bool kok = kk < k;
        matmul::cp16_evict(&sm.k.sw[st][tr][tsw], w + u64(n0 + tr) * k + kk, (okm & 1u) && kok, wp);
        matmul::cp16_evict(&sm.k.sw[st][tr + 64u][tsw], w + u64(n0 + tr + 64u) * k + kk, (okm & 2u) && kok, wp);
        matmul::cp_commit();
    };
#endif
#pragma unroll
    for (u32 p = 0u; p < 2u; p++) {
        if (p < steps) {
            issue(p, p);
#if !defined(X_BF16)
            bf_pk_pair<true, 64u, 16u>(sm.k.sx[p], tr, tsw, tsw, x, r0, k, (p << 5u) + (tc << 3u), (okm & 4u) != 0u, (okm & 8u) != 0u);
#endif
        } else { matmul::cp_commit(); }
    }
    auto step_s = [&](u32 st, u32 ns, u32 s) {
        u32 nxt = s + 2u; bool hn = nxt < steps; matmul::cp_wait1(); prim::block_sync();
        if (hn) issue(ns, nxt); else matmul::cp_commit();
#if !defined(X_BF16)
        bf_mma_step<true, 2u, 4u, 16u, 64u>(sm.k.sx[st], sm.k.sx[ns], sm.k.sw[st], x, r0, k, (nxt << 5u) + (tc << 3u), tr, tsw, tsw, (okm & 4u) != 0u, (okm & 8u) != 0u, hn, m_base, n_base, lane, acc);
#else
        bf_mma_stage<2u, 4u, 16u>(sm.k.sx[st], sm.k.sw[st], m_base, n_base, lane, acc);
#endif
    };
#if defined(X_BF16)
    u32 s = 0u;
#pragma unroll 1
    for (; s + 2u < steps; s += 3u) { step_s(0u, 2u, s); step_s(1u, 0u, s + 1u); step_s(2u, 1u, s + 2u); }
    if (s < steps) { step_s(0u, 2u, s); s++; }
    if (s < steps) { step_s(1u, 0u, s); }
#else
    for (u32 s = 0u, st = 0u, ns = 2u; s < steps; s++, st = (st == 2u) ? 0u : st + 1u, ns = (ns == 2u) ? 0u : ns + 1u) step_s(st, ns, s);
#endif
    matmul::cp_wait0();
#pragma unroll 1
    for (u32 pass = 0u; pass < 2u; pass++) {
        prim::block_sync(); if ((wm >> 1u) == pass) bf_stage_out<4u, 132u>(sm.out, acc, (wm & 1u) << 5u, n_base, lane); prim::block_sync();
        bf_drain_out<5u, 132u, false>(sm.out, other, bias_p, out, r0 + (pass << 6u), n0, m, n, mode, 0u, tid);
    }
}

#if defined(MM_ROW_SCALE_ADD)
// BF16 Tensor-Core matmuls with row-scaled residual add.
extern "C" __global__ __launch_bounds__(256, MM_BF128X128_BLK) void tessera_mm_bf128x128_rsa(const mma::x_t* x, const u16* w, const mma::o_t* o, const u8* b, mma::y_t* y, u32 m, u32 n, u32 k, u32 md) { __shared__ bf128x128_smem sm; fg_bf16_128x128(x, w, o, b, y, m, n, k, md, sm); }
extern "C" __global__ __launch_bounds__(256, MM_BF128_BLK) void tessera_mm_bf128_rsa(const mma::x_t* x, const u16* w, const mma::o_t* o, const u8* b, mma::y_t* y, u32 m, u32 n, u32 k, u32 md) { __shared__ bf_smem<128u> sm; fg_bf16_tile<128u, false>(x, w, o, b, y, m, n, k, md, 1u, sm); }
extern "C" __global__ __launch_bounds__(256, MM_BF64_BLK) void tessera_mm_bf64_rsa(const mma::x_t* x, const u16* w, const mma::o_t* o, const u8* b, mma::y_t* y, u32 m, u32 n, u32 k, u32 md) { __shared__ bf_smem<64u> sm; fg_bf16_tile<64u, false>(x, w, o, b, y, m, n, k, md, 1u, sm); }
#else
// 3-stage pipelined native BF16 Tensor-Core matmul, 128x128 per block.
extern "C" __global__ __launch_bounds__(256, MM_BF128X128_BLK) void tessera_mm_bf128x128(const mma::x_t* x, const u16* w, const mma::o_t* o, const u8* b, mma::y_t* y, u32 m, u32 n, u32 k, u32 md) { __shared__ bf128x128_smem sm; fg_bf16_128x128(x, w, o, b, y, m, n, k, md, sm); }
// Pipelined native BF16 Tensor-Core matmul, 64x128 per block.
extern "C" __global__ __launch_bounds__(256, MM_BF128_BLK) void tessera_mm_bf128(const mma::x_t* x, const u16* w, const mma::o_t* o, const u8* b, mma::y_t* y, u32 m, u32 n, u32 k, u32 md) { __shared__ bf_smem<128u> sm; fg_bf16_tile<128u, false>(x, w, o, b, y, m, n, k, md, 1u, sm); }
// Pipelined native BF16 Tensor-Core matmul, 64x64 per block.
extern "C" __global__ __launch_bounds__(256, MM_BF64_BLK) void tessera_mm_bf64(const mma::x_t* x, const u16* w, const mma::o_t* o, const u8* b, mma::y_t* y, u32 m, u32 n, u32 k, u32 md) { __shared__ bf_smem<64u> sm; fg_bf16_tile<64u, false>(x, w, o, b, y, m, n, k, md, 1u, sm); }
// Split-K pipelined native BF16 Tensor-Core matmul, 64x64 per block.
extern "C" __global__ __launch_bounds__(256, MM_BF64_SK_BLK) void tessera_mm_bf64_sk(const mma::x_t* x, const u16* w, const mma::o_t* o, const u8* b, mma::y_t* y, u32 m, u32 n, u32 k, u32 md, u32 ks) { __shared__ bf_smem<64u> sm; fg_bf16_tile<64u, true>(x, w, o, b, y, m, n, k, md, ks, sm); }
#endif

#endif
