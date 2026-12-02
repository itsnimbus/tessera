// Blackwell MXFP8 low-rank matmul kernels (128x64 prepped, 32xN direct).

#include <tessera/1/core>
#include <tessera/1/mma>

#if defined(TESSERA_CUDA)

#ifndef LR_THREADS
#define LR_THREADS 256
#endif
#ifndef LR_PREP_GROUPS
#define LR_PREP_GROUPS 4
#endif
#ifndef LR_MM_GROUPS
#define LR_MM_GROUPS 1
#endif
#ifndef LR_DIR_GROUPS
#define LR_DIR_GROUPS 2
#endif
#ifndef LR_RED_GROUPS
#define LR_RED_GROUPS 4
#endif

using namespace tessera;

namespace {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define LR_MX8 1
#else
#define LR_MX8 0
#endif

constexpr u32 LR_FLAG_ROUND_MAT = 1u;
constexpr u32 LR_FLAG_ROUND_SC1 = 2u;
constexpr u32 LR_FLAG_ROUND_ACT = 4u;

TESSERA_FN float lr_round_bf16(float v) {
    return __uint_as_float(u32(mma::f32_to_bf16(v)) << 16u);
}

TESSERA_FN float lr_apply_epi(float v, u32 mode, float a, float b, u32 flags) {
    if ((flags & LR_FLAG_ROUND_MAT) != 0u) v = lr_round_bf16(v);
    if (a != 1.0f) v *= a;
    if ((flags & LR_FLAG_ROUND_SC1) != 0u) v = lr_round_bf16(v);
    if (mode == 1u) {
        v = v / (1.0f + expf(-v));
    } else if (mode == 2u) {
        v = 1.0f / (1.0f + expf(-v));
    } else if (mode == 3u) {
        v = tanhf(v);
    } else if (mode == 4u) {
        v = v > 0.0f ? v : 0.0f;
    }
    if ((flags & LR_FLAG_ROUND_ACT) != 0u) v = lr_round_bf16(v);
    if (mode != 0u && b != 1.0f) v *= b;
    return v;
}

#if LR_MX8
TESSERA_FN u32 lr_quant4(float4 v, u32& sb) {
    float hi = fmaxf(fabsf(v.x), fabsf(v.y));
    float lo = fmaxf(fabsf(v.z), fabsf(v.w));
    float peak = fmaxf(hi, lo);
    peak = fmaxf(peak, __shfl_xor_sync(0xFFFFFFFFu, peak, 1u));
    peak = fmaxf(peak, __shfl_xor_sync(0xFFFFFFFFu, peak, 2u));
    peak = fmaxf(peak, __shfl_xor_sync(0xFFFFFFFFu, peak, 4u));
    float inv;
    sb = mma::mx_scale(peak, inv);
    u16 q0 = mma::f2_e4m3x2(v.x * inv, v.y * inv);
    u16 q1 = mma::f2_e4m3x2(v.z * inv, v.w * inv);
    return u32(q0) | (u32(q1) << 16u);
}
#endif

template <typename X>
TESSERA_FN void lr_prep_body(const X* __restrict__ x, float* __restrict__ out, u32 m, u32 k) {
#if LR_MX8
    u32 row = blockIdx.y;
    u32 nblk = k >> 5u;
    u32 blk = (blockIdx.x << 5u) + (threadIdx.x >> 3u);
    if (row >= m || blk >= nblk) return;
    u32 sub = threadIdx.x & 7u;
    u64 off = u64(row) * k + (u64(blk) << 5u) + (sub << 2u);
    u32 sb;
    u32 packed = lr_quant4(mma::load_e4(x + off), sb);
    u8* xq = reinterpret_cast<u8*>(out);
    u8* xs = xq + u64(m) * k;
    *reinterpret_cast<u32*>(xq + off) = packed;
    if (sub == 0u) xs[u64(row) * nblk + blk] = u8(sb);
#else
    (void)x;
    (void)out;
    (void)m;
    (void)k;
#endif
}

#if LR_MX8
struct alignas(16) lr_128x64_smem {
    u32 sw[2][64][36];
    u32 sx[2][128][32];
    u32 sxs[2][128];
};

TESSERA_FN void lr_ldm4(u32 (&r)[4], const void* p) {
    u32 addr = static_cast<u32>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

TESSERA_FN void lr_cp16(void* dst, const void* src, bool pred) {
    u32 sm = static_cast<u32>(__cvta_generic_to_shared(dst));
    if (pred) {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"(sm), "l"(src));
    } else {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
    }
}

TESSERA_FN void lr_cp4(void* dst, const void* src, bool pred) {
    u32 sm = static_cast<u32>(__cvta_generic_to_shared(dst));
    if (pred) {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(sm), "l"(src));
    } else {
        *reinterpret_cast<u32*>(dst) = 0u;
    }
}

TESSERA_FN void lr_cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
TESSERA_FN void lr_cp_wait0() { asm volatile("cp.async.wait_group 0;\n" ::); }
TESSERA_FN void lr_cp_wait1() { asm volatile("cp.async.wait_group 1;\n" ::); }

template <u32 SH>
TESSERA_FN void lr_load_fa(const u32* sw0, const u32* sw1, u32 w_base, u32 t, u32 (&fa)[4]) {
    u32 w0 = w_base + t;
    if constexpr (SH == 0u) {
        fa[0] = sw0[w0];
        fa[1] = sw1[w0];
        fa[2] = sw0[w0 + 4u];
        fa[3] = sw1[w0 + 4u];
    } else {
        asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(fa[0]) : "r"(sw0[w0]), "r"(sw0[w0 + 1u]), "n"(SH));
        asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(fa[1]) : "r"(sw1[w0]), "r"(sw1[w0 + 1u]), "n"(SH));
        asm("shf.r.clamp.b32 %0, %1, %2, %3;"
            : "=r"(fa[2])
            : "r"(sw0[w0 + 4u]), "r"(sw0[w0 + 5u]), "n"(SH));
        asm("shf.r.clamp.b32 %0, %1, %2, %3;"
            : "=r"(fa[3])
            : "r"(sw1[w0 + 4u]), "r"(sw1[w0 + 5u]), "n"(SH));
    }
}

TESSERA_FN void lr_load_stage(
    lr_128x64_smem& sm, u32 st, u32 ch, const u8* xq, const u8* xs, const u8* w,
    u32 m, u32 n, u32 k, u32 nblk, u64 row_bytes, u32 n0, u32 r0, u32 tid) {
    u32 r0_t = tid >> 3u;
    u32 col16 = tid & 7u;
    u64 ch_off = u64(ch) * 132ull;
#pragma unroll
    for (u32 dr = 0u; dr < 64u; dr += 32u) {
        u32 nr = r0_t + dr;
        u64 aligned = (u64(n0 + nr) * row_bytes + ch_off) & ~15ull;
        lr_cp16(&sm.sw[st][nr][col16 << 2u], w + aligned + (col16 << 4u), n0 + nr < n);
    }
    if (tid < 64u) {
        u64 aligned = (u64(n0 + tid) * row_bytes + ch_off) & ~15ull;
        lr_cp16(&sm.sw[st][tid][32u], w + aligned + 128u, n0 + tid < n);
    }
    u64 k_off = u64(ch) << 7u;
#pragma unroll
    for (u32 dr = 0u; dr < 128u; dr += 32u) {
        u32 mr = r0_t + dr;
        lr_cp16(&sm.sx[st][mr][(col16 ^ (mr & 7u)) << 2u],
                xq + u64(r0 + mr) * k + k_off + (col16 << 4u), r0 + mr < m);
    }
    if (tid < 128u) {
        lr_cp4(&sm.sxs[st][tid], xs + u64(r0 + tid) * nblk + (u64(ch) << 2u), r0 + tid < m);
    }
    lr_cp_commit();
}

TESSERA_FN void lr_ldm4_pair(
    const u32 (*sx_st)[32], u32 row, u32 blk, u32 lb_half, u32 (&lo)[2], u32 (&hi)[2]) {
    u32 col = (((blk << 1u) | lb_half) ^ (row & 7u)) << 2u;
    u32 raw[4];
    lr_ldm4(raw, &sx_st[row][col]);
    lo[0] = raw[0];
    lo[1] = raw[1];
    hi[0] = raw[2];
    hi[1] = raw[3];
}

template <u32 PH, u32 BLK>
TESSERA_FN void lr_run_blk(
    const u32 (*sw_st)[36], const u32 (*sx_st)[32], const u32 sb4[4],
    u32 n_base, u32 m_base, u32 g, u32 t, u32 odd_g, u32 lb_row, u32 lb_half, float acc[2][4][4]) {
    constexpr u32 B_OFF0 = PH * 4u + BLK * 33u;
    constexpr u32 Q_BASE0 = B_OFF0 + 1u;
    constexpr u32 SH = (Q_BASE0 & 3u) << 3u;
    constexpr u32 W_BASE0 = Q_BASE0 >> 2u;
    u32 b_off = (PH < 2u) ? (B_OFF0 + (odd_g << 3u)) : (B_OFF0 - (odd_g << 3u));
    u32 w_base = (PH < 2u) ? (W_BASE0 + (odd_g << 1u)) : (W_BASE0 - (odd_g << 1u));
    u32 fb[4][2];
    u32 sb[4];
    lr_ldm4_pair(sx_st, m_base + lb_row, BLK, lb_half, fb[0], fb[1]);
    lr_ldm4_pair(sx_st, m_base + 16u + lb_row, BLK, lb_half, fb[2], fb[3]);
#pragma unroll
    for (u32 mi = 0u; mi < 4u; mi++) sb[mi] = (sb4[mi] >> (BLK << 3u)) & 0xFFu;

    u32 fa0[4], fa1[4];
    const u32* sw0a = sw_st[n_base + g];
    const u32* sw1a = sw_st[n_base + g + 8u];
    u32 sa0 = u32(reinterpret_cast<const u8*>((t & 1u) ? sw1a : sw0a)[b_off]);
    lr_load_fa<SH>(sw0a, sw1a, w_base, t, fa0);

    const u32* sw0b = sw_st[n_base + 16u + g];
    const u32* sw1b = sw_st[n_base + 16u + g + 8u];
    u32 sa1 = u32(reinterpret_cast<const u8*>((t & 1u) ? sw1b : sw0b)[b_off]);
    lr_load_fa<SH>(sw0b, sw1b, w_base, t, fa1);

#pragma unroll
    for (u32 mi = 0u; mi < 4u; mi++) mma::mma_mx8(acc[0][mi], fa0, fb[mi], sa0, sb[mi]);
#pragma unroll
    for (u32 mi = 0u; mi < 4u; mi++) mma::mma_mx8(acc[1][mi], fa1, fb[mi], sa1, sb[mi]);
}

template <u32 PH>
TESSERA_FN void lr_step_phase(
    lr_128x64_smem& sm, u32 st, u32 nxt, bool hn, const u8* xq, const u8* xs, const u8* w,
    u32 m, u32 n, u32 k, u32 nblk, u64 row_bytes, u32 n0, u32 r0, u32 tid,
    u32 n_base, u32 m_base, u32 g, u32 t, u32 odd_g, u32 lb_row, u32 lb_half, float acc[2][4][4]) {
    if (hn) {
        lr_load_stage(sm, st ^ 1u, nxt, xq, xs, w, m, n, k, nblk, row_bytes, n0, r0, tid);
        lr_cp_wait1();
    } else {
        lr_cp_wait0();
    }
    __syncthreads();
    u32 sb4[4];
#pragma unroll
    for (u32 mi = 0u; mi < 4u; mi++) sb4[mi] = sm.sxs[st][m_base + (mi << 3u) + g];
    lr_run_blk<PH, 0u>(sm.sw[st], sm.sx[st], sb4, n_base, m_base, g, t, odd_g, lb_row, lb_half, acc);
    lr_run_blk<PH, 1u>(sm.sw[st], sm.sx[st], sb4, n_base, m_base, g, t, odd_g, lb_row, lb_half, acc);
    lr_run_blk<PH, 2u>(sm.sw[st], sm.sx[st], sb4, n_base, m_base, g, t, odd_g, lb_row, lb_half, acc);
    lr_run_blk<PH, 3u>(sm.sw[st], sm.sx[st], sb4, n_base, m_base, g, t, odd_g, lb_row, lb_half, acc);
    if (hn) __syncthreads();
}

template <bool SPLIT, typename Y>
TESSERA_FN void lr_128x64_body(
    const float* __restrict__ xp, const u8* __restrict__ w, Y* __restrict__ out,
    u32 m, u32 n, u32 k, u32 ks, u32 mode, float a, float b, u32 flags) {
    extern __shared__ u8 raw_smem[];
    lr_128x64_smem& sm = *reinterpret_cast<lr_128x64_smem*>(raw_smem);

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 g = lane >> 2u;
    u32 t = lane & 3u;
    u32 n_base = (warp & 1u) << 5u;
    u32 m_base = (warp >> 1u) << 5u;
    u32 lb_row = ((lane >> 4u) << 3u) | (lane & 7u);
    u32 lb_half = (lane >> 3u) & 1u;

    u32 nb = (n + 63u) >> 6u;
    u32 ob = SPLIT ? (blockIdx.x % nb) : blockIdx.x;
    u32 kp = SPLIT ? (blockIdx.x / nb) : 0u;
    u32 n0 = ob << 6u;
    u32 r0 = blockIdx.y << 7u;
    if (n0 >= n || r0 >= m) return;

    const u8* xq = reinterpret_cast<const u8*>(xp);
    const u8* xs = xq + u64(m) * k;
    u32 nblk = k >> 5u;
    u64 row_bytes = u64(nblk) * 33ull;
    u32 odd_g = ((k >> 8u) & 1u) & (g & 1u);
    u32 total_ch = k >> 7u;
    u32 sp = SPLIT ? (total_ch / ks) : total_ch;
    u32 c0 = kp * sp;
    u32 c1 = c0 + sp;

    float acc[2][4][4] = {};
    if (c0 < c1) {
        lr_load_stage(sm, 0u, c0, xq, xs, w, m, n, k, nblk, row_bytes, n0, r0, tid);
    }
    for (u32 ch = c0; ch < c1; ch += 4u) {
        lr_step_phase<0u>(sm, 0u, ch + 1u, ch + 1u < c1, xq, xs, w, m, n, k, nblk, row_bytes,
                          n0, r0, tid, n_base, m_base, g, t, odd_g, lb_row, lb_half, acc);
        if (ch + 1u < c1) {
            lr_step_phase<1u>(sm, 1u, ch + 2u, ch + 2u < c1, xq, xs, w, m, n, k, nblk, row_bytes,
                              n0, r0, tid, n_base, m_base, g, t, odd_g, lb_row, lb_half, acc);
        }
        if (ch + 2u < c1) {
            lr_step_phase<2u>(sm, 0u, ch + 3u, ch + 3u < c1, xq, xs, w, m, n, k, nblk, row_bytes,
                              n0, r0, tid, n_base, m_base, g, t, odd_g, lb_row, lb_half, acc);
        }
        if (ch + 3u < c1) {
            lr_step_phase<3u>(sm, 1u, ch + 4u, ch + 4u < c1, xq, xs, w, m, n, k, nblk, row_bytes,
                              n0, r0, tid, n_base, m_base, g, t, odd_g, lb_row, lb_half, acc);
        }
    }

    Y* dst = SPLIT ? (out + u64(kp) * m * n) : out;
#pragma unroll
    for (u32 ni = 0u; ni < 2u; ni++) {
        u32 col0 = n0 + n_base + (ni << 4u) + g;
        u32 col1 = col0 + 8u;
#pragma unroll
        for (u32 mi = 0u; mi < 4u; mi++) {
            u32 ra = r0 + m_base + (mi << 3u) + (t << 1u);
            u32 rb = ra + 1u;
            float v0 = SPLIT ? acc[ni][mi][0] : lr_apply_epi(acc[ni][mi][0], mode, a, b, flags);
            float v1 = SPLIT ? acc[ni][mi][1] : lr_apply_epi(acc[ni][mi][1], mode, a, b, flags);
            float v2 = SPLIT ? acc[ni][mi][2] : lr_apply_epi(acc[ni][mi][2], mode, a, b, flags);
            float v3 = SPLIT ? acc[ni][mi][3] : lr_apply_epi(acc[ni][mi][3], mode, a, b, flags);
            if (ra < m) {
                if (col0 < n) mma::store_e(dst, u64(ra) * n + col0, v0);
                if (col1 < n) mma::store_e(dst, u64(ra) * n + col1, v2);
            }
            if (rb < m) {
                if (col0 < n) mma::store_e(dst, u64(rb) * n + col0, v1);
                if (col1 < n) mma::store_e(dst, u64(rb) * n + col1, v3);
            }
        }
    }
}

struct alignas(16) lr_dir_smem {
    u32 sw[2][128][36];
    u32 sx[32][32];
    u32 sxs[32];
};

TESSERA_FN u32 lr_unaligned_u32(const u32* sw, u32 byte_off) {
    u32 w = byte_off >> 2u;
    u32 sh = (byte_off & 3u) << 3u;
    if (sh == 0u) return sw[w];
    u32 out;
    asm("shf.r.clamp.b32 %0, %1, %2, %3;"
        : "=r"(out)
        : "r"(sw[w]), "r"(sw[w + 1u]), "r"(sh));
    return out;
}

TESSERA_FN void lr_dir_load_w(
    lr_dir_smem& sm, u32 st, u32 n0, u32 rows_w, u32 ch,
    const u8* w, u32 n, u64 row_bytes, u32 tid) {
    u32 r0_t = tid >> 3u;
    u32 col16 = tid & 7u;
    u64 ch_off = u64(ch) * 132ull;
    for (u32 dr = 0u; dr < rows_w; dr += 32u) {
        u32 nr = r0_t + dr;
        u64 aligned = (u64(n0 + nr) * row_bytes + ch_off) & ~15ull;
        lr_cp16(&sm.sw[st][nr][col16 << 2u], w + aligned + (col16 << 4u), n0 + nr < n);
    }
    if (tid < rows_w) {
        u64 aligned = (u64(n0 + tid) * row_bytes + ch_off) & ~15ull;
        lr_cp16(&sm.sw[st][tid][32u], w + aligned + 128u, n0 + tid < n);
    }
    lr_cp_commit();
}

template <typename X>
TESSERA_FN void lr_dir_quant_x(
    lr_dir_smem& sm, const X* x, u32 m, u32 k, u32 r0, u32 ch,
    u32 warp, u32 lane, u32 blk_w, u32 sub, u32 sx_col) {
    u64 k_off = u64(ch) << 7u;
#pragma unroll
    for (u32 dr = 0u; dr < 32u; dr += 8u) {
        u32 mr = dr + warp;
        u32 row = r0 + mr;
        if (row < m) {
            u64 off = u64(row) * k + k_off + (u64(lane) << 2u);
            u32 sb;
            sm.sx[mr][sx_col] = lr_quant4(mma::load_e4(x + off), sb);
            if (sub == 0u) reinterpret_cast<u8*>(&sm.sxs[mr])[blk_w] = u8(sb);
        } else {
            sm.sx[mr][sx_col] = 0u;
            if (sub == 0u) reinterpret_cast<u8*>(&sm.sxs[mr])[blk_w] = 127u;
        }
    }
}

template <bool TWO_N>
TESSERA_FN void lr_dir_mma_stage(
    const u32 (*sw_st)[36], const u32 (*sx_st)[32], const u32 sb4[2], u32 base_off,
    u32 n_base, u32 m_base, u32 g, u32 t, u32 lb_row, u32 lb_half,
    float acc0[2][4], float acc1[2][4]) {
#pragma unroll
    for (u32 blk = 0u; blk < 4u; blk++) {
        u32 b_off = base_off + blk * 33u;
        u32 q_off = b_off + 1u + (t << 2u);
        u32 fb0[2], fb1[2];
        lr_ldm4_pair(sx_st, m_base + lb_row, blk, lb_half, fb0, fb1);
        u32 sb0 = (sb4[0] >> (blk << 3u)) & 0xFFu;
        u32 sb1 = (sb4[1] >> (blk << 3u)) & 0xFFu;
        {
            const u32* sw0 = sw_st[n_base + g];
            const u32* sw1 = sw_st[n_base + g + 8u];
            u32 sa = u32(reinterpret_cast<const u8*>((t & 1u) ? sw1 : sw0)[b_off]);
            u32 fa[4] = {
                lr_unaligned_u32(sw0, q_off), lr_unaligned_u32(sw1, q_off),
                lr_unaligned_u32(sw0, q_off + 16u), lr_unaligned_u32(sw1, q_off + 16u),
            };
            mma::mma_mx8(acc0[0], fa, fb0, sa, sb0);
            mma::mma_mx8(acc0[1], fa, fb1, sa, sb1);
        }
        if constexpr (TWO_N) {
            const u32* sw0 = sw_st[n_base + 16u + g];
            const u32* sw1 = sw_st[n_base + 16u + g + 8u];
            u32 sa = u32(reinterpret_cast<const u8*>((t & 1u) ? sw1 : sw0)[b_off]);
            u32 fa[4] = {
                lr_unaligned_u32(sw0, q_off), lr_unaligned_u32(sw1, q_off),
                lr_unaligned_u32(sw0, q_off + 16u), lr_unaligned_u32(sw1, q_off + 16u),
            };
            mma::mma_mx8(acc1[0], fa, fb0, sa, sb0);
            mma::mma_mx8(acc1[1], fa, fb1, sa, sb1);
        }
    }
}

template <bool SPLIT, typename Y>
TESSERA_FN void lr_dir_store_tile(
    Y* dst, u32 m, u32 n, u32 r0, u32 m_base, u32 col0, u32 t,
    const float a[2][4], u32 mode, float sa, float sb, u32 flags) {
    u32 col1 = col0 + 8u;
#pragma unroll
    for (u32 mi = 0u; mi < 2u; mi++) {
        u32 ra = r0 + m_base + (mi << 3u) + (t << 1u);
        u32 rb = ra + 1u;
        float v0 = SPLIT ? a[mi][0] : lr_apply_epi(a[mi][0], mode, sa, sb, flags);
        float v1 = SPLIT ? a[mi][1] : lr_apply_epi(a[mi][1], mode, sa, sb, flags);
        float v2 = SPLIT ? a[mi][2] : lr_apply_epi(a[mi][2], mode, sa, sb, flags);
        float v3 = SPLIT ? a[mi][3] : lr_apply_epi(a[mi][3], mode, sa, sb, flags);
        if (ra < m) {
            if (col0 < n) mma::store_e(dst, u64(ra) * n + col0, v0);
            if (col1 < n) mma::store_e(dst, u64(ra) * n + col1, v2);
        }
        if (rb < m) {
            if (col0 < n) mma::store_e(dst, u64(rb) * n + col0, v1);
            if (col1 < n) mma::store_e(dst, u64(rb) * n + col1, v3);
        }
    }
}

template <bool SPLIT, typename X, typename Y>
TESSERA_FN void lr_dir_body(
    const X* __restrict__ x, const u8* __restrict__ w, Y* __restrict__ out,
    u32 m, u32 n, u32 k, u32 ks, u32 mode, float a, float b, u32 flags) {
    extern __shared__ u8 raw_smem[];
    lr_dir_smem& sm = *reinterpret_cast<lr_dir_smem*>(raw_smem);

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 g = lane >> 2u;
    u32 t = lane & 3u;
    u32 wn = warp & 3u;
    u32 wm = warp >> 2u;
    u32 n_base32 = wn << 5u;
    u32 n_base16 = wn << 4u;
    u32 m_base = wm << 4u;
    u32 lb_row = ((lane >> 4u) << 3u) | (lane & 7u);
    u32 lb_half = (lane >> 3u) & 1u;

    u32 kp = SPLIT ? blockIdx.x : 0u;
    u32 r0 = blockIdx.y << 5u;
    if (r0 >= m) return;

    u32 nblk = k >> 5u;
    u64 row_bytes = u64(nblk) * 33ull;
    u32 odd_g = ((k >> 8u) & 1u) & (g & 1u);
    u32 total_ch = k >> 7u;
    u32 sp = SPLIT ? (total_ch / ks) : total_ch;
    u32 c0 = kp * sp;
    u32 c1 = c0 + sp;
    u32 blk_w = lane >> 3u;
    u32 sub = lane & 7u;
    u32 sx_col = (((lane >> 2u) ^ (warp & 7u)) << 2u) | (lane & 3u);

    float acc[5][2][4];
#pragma unroll
    for (u32 s = 0u; s < 5u; s++) {
        acc[s][0][0] = acc[s][0][1] = acc[s][0][2] = acc[s][0][3] = 0.0f;
        acc[s][1][0] = acc[s][1][1] = acc[s][1][2] = acc[s][1][3] = 0.0f;
    }

    if (c0 < c1) lr_dir_load_w(sm, 0u, 0u, 128u, c0, w, n, row_bytes, tid);
    for (u32 ch = c0; ch < c1; ch++) {
        u32 base_off = ((ch & 3u) << 2u) ^ (odd_g << 3u);
        lr_dir_quant_x(sm, x, m, k, r0, ch, warp, lane, blk_w, sub, sx_col);
        if (n > 128u) {
            lr_dir_load_w(sm, 1u, 128u, 128u, ch, w, n, row_bytes, tid);
            lr_cp_wait1();
        } else {
            lr_cp_wait0();
        }
        __syncthreads();
        u32 sb4[2] = {sm.sxs[m_base + g], sm.sxs[m_base + 8u + g]};
        lr_dir_mma_stage<true>(sm.sw[0], sm.sx, sb4, base_off, n_base32, m_base, g, t,
                               lb_row, lb_half, acc[0], acc[1]);
        if (n > 128u) {
            __syncthreads();
            if (n > 256u) {
                lr_dir_load_w(sm, 0u, 256u, 64u, ch, w, n, row_bytes, tid);
                lr_cp_wait1();
            } else {
                lr_cp_wait0();
            }
            __syncthreads();
            lr_dir_mma_stage<true>(sm.sw[1], sm.sx, sb4, base_off, n_base32, m_base, g, t,
                                   lb_row, lb_half, acc[2], acc[3]);
            if (n > 256u) {
                lr_cp_wait0();
                __syncthreads();
                lr_dir_mma_stage<false>(sm.sw[0], sm.sx, sb4, base_off, n_base16, m_base, g, t,
                                        lb_row, lb_half, acc[4], acc[4]);
            }
        }
        if (ch + 1u < c1) {
            __syncthreads();
            lr_dir_load_w(sm, 0u, 0u, 128u, ch + 1u, w, n, row_bytes, tid);
        }
    }

    Y* dst = SPLIT ? (out + u64(kp) * m * n) : out;
    lr_dir_store_tile<SPLIT>(dst, m, n, r0, m_base, n_base32 + g, t, acc[0], mode, a, b, flags);
    lr_dir_store_tile<SPLIT>(dst, m, n, r0, m_base, n_base32 + 16u + g, t, acc[1], mode, a, b, flags);
    if (n > 128u) {
        lr_dir_store_tile<SPLIT>(dst, m, n, r0, m_base, 128u + n_base32 + g, t, acc[2], mode, a, b, flags);
        lr_dir_store_tile<SPLIT>(dst, m, n, r0, m_base, 128u + n_base32 + 16u + g, t, acc[3], mode, a, b, flags);
    }
    if (n > 256u) {
        lr_dir_store_tile<SPLIT>(dst, m, n, r0, m_base, 256u + n_base16 + g, t, acc[4], mode, a, b, flags);
    }
}
#endif

template <typename Y>
TESSERA_FN void lr_reduce_body(
    const float* __restrict__ part, Y* __restrict__ out,
    u32 m, u32 n, u32 ks, u32 mode, float a, float b, u32 flags) {
    u64 idx = u64(blockIdx.x) * 256ull + threadIdx.x;
    u64 total4 = (u64(m) * n) >> 2u;
    if (idx >= total4) return;
    const float4* p4 = reinterpret_cast<const float4*>(part);
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (u32 p = 0u; p < ks; p++) {
        float4 v = p4[u64(p) * total4 + idx];
        acc.x += v.x;
        acc.y += v.y;
        acc.z += v.z;
        acc.w += v.w;
    }
    acc.x = lr_apply_epi(acc.x, mode, a, b, flags);
    acc.y = lr_apply_epi(acc.y, mode, a, b, flags);
    acc.z = lr_apply_epi(acc.z, mode, a, b, flags);
    acc.w = lr_apply_epi(acc.w, mode, a, b, flags);
    mma::store_e4(out + (idx << 2u), acc);
}

}  // namespace

extern "C" __global__ __launch_bounds__(LR_THREADS, LR_PREP_GROUPS) void cuda_mm_mxfp8_lr_prep_f32(
    const float* __restrict__ x, float* __restrict__ out, u32 m, u32 k) {
    lr_prep_body(x, out, m, k);
}

extern "C" __global__ __launch_bounds__(LR_THREADS, LR_PREP_GROUPS) void cuda_mm_mxfp8_lr_prep_bf16(
    const u16* __restrict__ x, float* __restrict__ out, u32 m, u32 k) {
    lr_prep_body(x, out, m, k);
}

#if LR_MX8
#define LR_MM_CALL(xp, w, out, m, n, k, mode, a, b, flags) \
    lr_128x64_body<false>(xp, w, out, m, n, k, 1u, mode, a, b, flags)
#else
#define LR_MM_CALL(xp, w, out, m, n, k, mode, a, b, flags) \
    (void)xp; (void)w; (void)out; (void)m; (void)n; (void)k; (void)mode; (void)a; (void)b; (void)flags
#endif

#define LR_MM_ENTRY(name, Y)                                                                  \
    extern "C" __global__ __launch_bounds__(LR_THREADS, LR_MM_GROUPS) void name(              \
        const float* __restrict__ xp, const u8* __restrict__ w, Y* __restrict__ out,          \
        u32 m, u32 n, u32 k, u32 mode, float a, float b, u32 flags) {                         \
        LR_MM_CALL(xp, w, out, m, n, k, mode, a, b, flags);                                   \
    }

LR_MM_ENTRY(cuda_mm_mxfp8_lr_128x64_f32, float)
LR_MM_ENTRY(cuda_mm_mxfp8_lr_128x64_bf16, u16)

#undef LR_MM_ENTRY
#undef LR_MM_CALL

extern "C" __global__ __launch_bounds__(LR_THREADS, LR_MM_GROUPS) void cuda_mm_mxfp8_lr_128x64_sk(
    const float* __restrict__ xp, const u8* __restrict__ w, float* __restrict__ out,
    u32 m, u32 n, u32 k, u32 ks) {
#if LR_MX8
    lr_128x64_body<true>(xp, w, out, m, n, k, ks, 0u, 1.0f, 1.0f, 0u);
#else
    (void)xp; (void)w; (void)out; (void)m; (void)n; (void)k; (void)ks;
#endif
}

#if LR_MX8
#define LR_DIR_CALL(x, w, out, m, n, k, mode, a, b, flags) \
    lr_dir_body<false>(x, w, out, m, n, k, 1u, mode, a, b, flags)
#else
#define LR_DIR_CALL(x, w, out, m, n, k, mode, a, b, flags) \
    (void)x; (void)w; (void)out; (void)m; (void)n; (void)k; (void)mode; (void)a; (void)b; (void)flags
#endif

#define LR_DIR_ENTRY(name, X, Y)                                                              \
    extern "C" __global__ __launch_bounds__(LR_THREADS, LR_DIR_GROUPS) void name(             \
        const X* __restrict__ x, const u8* __restrict__ w, Y* __restrict__ out,               \
        u32 m, u32 n, u32 k, u32 mode, float a, float b, u32 flags) {                         \
        LR_DIR_CALL(x, w, out, m, n, k, mode, a, b, flags);                                   \
    }

LR_DIR_ENTRY(cuda_mm_mxfp8_lr_dir_f32_f32, float, float)
LR_DIR_ENTRY(cuda_mm_mxfp8_lr_dir_f32_bf16, float, u16)
LR_DIR_ENTRY(cuda_mm_mxfp8_lr_dir_bf16_f32, u16, float)
LR_DIR_ENTRY(cuda_mm_mxfp8_lr_dir_bf16_bf16, u16, u16)

#undef LR_DIR_ENTRY
#undef LR_DIR_CALL

extern "C" __global__ __launch_bounds__(LR_THREADS, LR_DIR_GROUPS) void cuda_mm_mxfp8_lr_dir_f32_sk(
    const float* __restrict__ x, const u8* __restrict__ w, float* __restrict__ out,
    u32 m, u32 n, u32 k, u32 ks) {
#if LR_MX8
    lr_dir_body<true>(x, w, out, m, n, k, ks, 0u, 1.0f, 1.0f, 0u);
#else
    (void)x; (void)w; (void)out; (void)m; (void)n; (void)k; (void)ks;
#endif
}

extern "C" __global__ __launch_bounds__(LR_THREADS, LR_RED_GROUPS) void cuda_mm_mxfp8_lr_reduce_f32(
    const float* __restrict__ part, float* __restrict__ out,
    u32 m, u32 n, u32 ks, u32 mode, float a, float b, u32 flags) {
    lr_reduce_body(part, out, m, n, ks, mode, a, b, flags);
}

extern "C" __global__ __launch_bounds__(LR_THREADS, LR_RED_GROUPS) void cuda_mm_mxfp8_lr_reduce_bf16(
    const float* __restrict__ part, u16* __restrict__ out,
    u32 m, u32 n, u32 ks, u32 mode, float a, float b, u32 flags) {
    lr_reduce_body(part, out, m, n, ks, mode, a, b, flags);
}

#endif  // TESSERA_CUDA
