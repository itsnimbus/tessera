// Single-pass fused dual-RMS concat and Blackwell MXFP8 Gate::down matmul.
#include <tessera/1/core>

using namespace tessera;
namespace {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define GD_MX8 1
#else
#define GD_MX8 0
#endif

// The rule defines GD_WARPS and GD_MIN_GROUPS.
#ifndef GD_WARPS
#define GD_WARPS 4u
#endif
#ifndef GD_MIN_GROUPS
#define GD_MIN_GROUPS 4u
#endif
constexpr u32 GD_THREADS = GD_WARPS * 32u;

TESSERA_FN void gd_cp16(void* smem, const void* gmem, bool pred) {
    u32 dst = u32(__cvta_generic_to_shared(smem));
    if (pred) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(gmem));
    else *reinterpret_cast<uint4*>(smem) = make_uint4(0u, 0u, 0u, 0u);
}

TESSERA_FN void gd_cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
TESSERA_FN void gd_cp_wait() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }

#if GD_MX8
TESSERA_FN u32 gd_mx_scale(float amax, float& inv) {
    u32 u = __float_as_uint(__fmul_rn(amax, 0.002232142857f));
    int e = int(u >> 23u) - 127 + ((u & 0x7FFFFFu) != 0u ? 1 : 0);
    if (amax == 0.0f) e = 0;
    if (e < -126) e = -126;
    if (e > 127) e = 127;
    inv = __uint_as_float(u32(127 - e) << 23u);
    return u32(e + 127);
}

TESSERA_FN u16 gd_f2_e4m3x2(float a, float b) {
    u16 r;
    asm("{.reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, %2, %1; mov.b16 %0, t;}"
        : "=h"(r) : "f"(a), "f"(b));
    return r;
}

TESSERA_FN void gd_mma_mx8(float d[4], const u32 a[4], const u32 b[2], u32 sa, u32 sb) {
    const u16 z = 0u;
    asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
          "r"(sa), "h"(z), "h"(z), "r"(sb), "h"(z), "h"(z));
}

template <u32 SH>
TESSERA_FN void gd_load_b(const u32* sw, u32 w_base, u32 t, u32 b[2]) {
    u32 w0 = w_base + t;
    if constexpr (SH == 0u) {
        b[0] = sw[w0];
        b[1] = sw[w0 + 4u];
    } else {
        asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(b[0]) : "r"(sw[w0]), "r"(sw[w0 + 1u]), "n"(SH));
        asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(b[1]) : "r"(sw[w0 + 4u]), "r"(sw[w0 + 5u]), "n"(SH));
    }
}

template <u32 BM, u32 BN>
struct alignas(16) GdSmem {
    u32 sx[BM][32];
    u8 sxs[BM][4];
    u32 sw[BN][36];
    u8 w_ph[BN];
    float sq[BM];
    float inv_h[BM];
    float inv_m[BM];
    u32 warp_bad[GD_WARPS];
    u8 row_bad[BM];
    u32 is_last;
};

struct alignas(16) GdF32Smem {
    float sx[4][128];
    u32 sw[16][40];
    u8 w_ph[16];
    float inv_h[4];
    float inv_m[4];
    u8 row_bad[4];
    u32 is_last;
};

template <u32 BN, u32 SW_W>
TESSERA_FN void gd_load_w128(
    u32 (&sw)[BN][SW_W], u8 (&w_ph)[BN], const u8* w, u32 n0, u32 n, u64 row_bytes, u64 w_total, u32 st, u32 tid) {
    constexpr u32 VECS = BN * 8u;
    u64 st_off = u64(st) * 132ull;
#pragma unroll
    for (u32 idx = tid; idx < VECS; idx += GD_THREADS) {
        u32 r = idx >> 3u;
        u32 c = idx & 7u;
        bool ok = (n0 + r) < n;
        u64 base = u64(n0 + r) * row_bytes + st_off;
        u64 aligned = base & ~15ull;
        gd_cp16(&sw[r][c << 2u], w + aligned + (u64(c) << 4u), ok);
    }
    if (tid < BN) {
        bool ok = (n0 + tid) < n;
        u64 base = u64(n0 + tid) * row_bytes + st_off;
        u64 aligned = base & ~15ull;
        w_ph[tid] = u8((base & 15u) >> 2u);
        if (ok && aligned + 144ull <= w_total) {
            gd_cp16(&sw[tid][32u], w + aligned + 128ull, true);
        } else {
            u32* dst = &sw[tid][32u];
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) {
                u64 p = aligned + 128ull + u64(i) * 4ull;
                dst[i] = (ok && p + 4ull <= w_total) ? *reinterpret_cast<const u32*>(w + p) : 0u;
            }
        }
    }
    gd_cp_commit();
}

template <u32 BM>
TESSERA_FN void gd_quant_x128(
    u32 (&sx)[BM][32], u8 (&sxs)[BM][4], float (&reg_sq)[(BM + 7u) / 8u],
    const float* x, u32 m, u32 r0, u32 k0, u32 stride_x, u32 off_x, u32 tid) {
    constexpr u32 ROWS_PER_IT = GD_THREADS / 16u;
    constexpr u32 X_ITERS = (BM + ROWS_PER_IT - 1u) / ROWS_PER_IT;
    u32 row_in_it = tid >> 4u;
    u32 lane16 = tid & 15u;
    u32 bk = lane16 >> 2u;
    u32 sub = lane16 & 3u;
#pragma unroll
    for (u32 it = 0u; it < X_ITERS; it++) {
        u32 r = it * ROWS_PER_IT + row_in_it;
        if (r < BM) {
            u32 gr = r0 + r;
            float4 v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 v1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (gr < m) {
                const float* xp = x + u64(gr) * u64(stride_x) + u64(off_x) + k0 + bk * 32u + sub * 8u;
                v0 = *reinterpret_cast<const float4*>(xp);
                v1 = *reinterpret_cast<const float4*>(xp + 4u);
            }
            float sq = v0.x * v0.x + v0.y * v0.y + v0.z * v0.z + v0.w * v0.w
                     + v1.x * v1.x + v1.y * v1.y + v1.z * v1.z + v1.w * v1.w;
            float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
            am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
            if (am > 1e12f || (am > 0.0f && am < 1e-12f) || !isfinite(am) || !isfinite(sq)) {
                sq = __uint_as_float(0x7fc00000u);
            }
            sq += __shfl_xor_sync(0xffffffffu, sq, 1);
            sq += __shfl_xor_sync(0xffffffffu, sq, 2);
            sq += __shfl_xor_sync(0xffffffffu, sq, 4);
            sq += __shfl_xor_sync(0xffffffffu, sq, 8);
            float inv;
            u32 sc = gd_mx_scale(am, inv);
            u16 q0 = gd_f2_e4m3x2(v0.x * inv, v0.y * inv);
            u16 q1 = gd_f2_e4m3x2(v0.z * inv, v0.w * inv);
            u16 q2 = gd_f2_e4m3x2(v1.x * inv, v1.y * inv);
            u16 q3 = gd_f2_e4m3x2(v1.z * inv, v1.w * inv);
            sx[r][bk * 8u + sub * 2u + 0u] = u32(q0) | (u32(q1) << 16u);
            sx[r][bk * 8u + sub * 2u + 1u] = u32(q2) | (u32(q3) << 16u);
            if (sub == 0u) sxs[r][bk] = u8(sc);
            if (lane16 == 0u) reg_sq[it] += sq;
        }
    }
}

template <u32 BM, u32 BN, u32 BK_IDX, u32 TN>
TESSERA_FN void gd_mma_bk(
    const GdSmem<BM, BN>& sm, u32 wn, u32 g, u32 t, float (&acc)[TN][4], u32& w_bad_mask) {
    constexpr u32 B_OFF0 = BK_IDX * 33u;
    constexpr u32 Q_BASE0 = B_OFF0 + 1u;
    constexpr u32 SH = (Q_BASE0 & 3u) << 3u;
    constexpr u32 W_BASE0 = Q_BASE0 >> 2u;
    u32 rm0 = g, rm1 = g + 8u;
    u32 a[4];
    if constexpr (BM >= 16u) {
        a[0] = sm.sx[rm0][BK_IDX * 8u + t];
        a[1] = sm.sx[rm1][BK_IDX * 8u + t];
        a[2] = sm.sx[rm0][BK_IDX * 8u + t + 4u];
        a[3] = sm.sx[rm1][BK_IDX * 8u + t + 4u];
        u32 sa = (t & 1u) ? u32(sm.sxs[rm1][BK_IDX]) : u32(sm.sxs[rm0][BK_IDX]);
#pragma unroll
        for (u32 in = 0u; in < TN; in++) {
            u32 rn = (wn * TN + in) * 8u + g;
            u32 pw = u32(sm.w_ph[rn]);
            u32 sb = u32(reinterpret_cast<const u8*>(sm.sw[rn])[pw * 4u + B_OFF0]);
            u32 b[2];
            gd_load_b<SH>(sm.sw[rn], pw + W_BASE0, t, b);
            u32 bad = u32(sb > 167u) | u32((sb < 87u) && ((b[0] | b[1]) != 0u));
            w_bad_mask |= bad << (in * 8u + g);
            gd_mma_mx8(acc[in], a, b, sa, sb);
        }
    } else {
        a[0] = sm.sx[rm0][BK_IDX * 8u + t];
        a[1] = 0u;
        a[2] = sm.sx[rm0][BK_IDX * 8u + t + 4u];
        a[3] = 0u;
        u32 sa = (t & 1u) ? 127u : u32(sm.sxs[rm0][BK_IDX]);
#pragma unroll
        for (u32 in = 0u; in < TN; in++) {
            u32 rn = (wn * TN + in) * 8u + g;
            u32 pw = u32(sm.w_ph[rn]);
            u32 sb = u32(reinterpret_cast<const u8*>(sm.sw[rn])[pw * 4u + B_OFF0]);
            u32 b[2];
            gd_load_b<SH>(sm.sw[rn], pw + W_BASE0, t, b);
            u32 bad = u32(sb > 167u) | u32((sb < 87u) && ((b[0] | b[1]) != 0u));
            w_bad_mask |= bad << (in * 8u + g);
            gd_mma_mx8(acc[in], a, b, sa, sb);
        }
    }
}

// Matches parent lane_norm / pair_rms_concat warp count.
TESSERA_FN u32 gd_parent_rms_warps(u32 m, u32 w_a, u32 w_b, u32 width) {
    u32 eff_rows = (w_a == w_b) ? (m * 2u) : m;
    bool block = (eff_rows <= 16u && width >= 512u) || (width >= 1024u);
    if (!block) return 1u;
    return (width >= 4096u) ? 16u : 8u;
}

// Matches parent lane_rms / pair_block_rms reduction tree.
TESSERA_FN float gd_parent_rms_inv(
    const float* xp, u32 width, float eps, u32 warps, u32 lane) {
    u32 step = warps * 128u;
    float total = 0.0f;
    for (u32 w = 0u; w < warps; w++) {
        float sq = 0.0f;
        for (u32 col = (w * 32u + lane) * 4u; col < width; col += step) {
            float4 v = *reinterpret_cast<const float4*>(xp + col);
            sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        sq += __shfl_xor_sync(0xffffffffu, sq, 16);
        sq += __shfl_xor_sync(0xffffffffu, sq, 8);
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 2);
        sq += __shfl_xor_sync(0xffffffffu, sq, 1);
        total += sq;
    }
    return rsqrtf(total / float(width) + eps);
}

TESSERA_FN float gd_safe_dot(
    const float* xp, const u8* wr, u32 blk0, u32 blks, float inv) {
    float acc = 0.0f;
    for (u32 b = 0u; b < blks; b++) {
        const u8* bp = wr + u64(blk0 + b) * 33ull;
        float ws = ldexpf(1.0f, int(bp[0]) - 127);
        float bsum = 0.0f;
        const float* xq = xp + u64(b) * 32ull;
        for (u32 j = 0u; j < 8u; j++) {
            u32 q4 = u32(bp[1u + j * 4u]) | (u32(bp[2u + j * 4u]) << 8u)
                   | (u32(bp[3u + j * 4u]) << 16u) | (u32(bp[4u + j * 4u]) << 24u);
            float4 wf = prim::from_e4m3x4(q4);
            float4 xf = *reinterpret_cast<const float4*>(xq + j * 4u);
            bsum += (xf.x * inv) * wf.x + (xf.y * inv) * wf.y
                  + (xf.z * inv) * wf.z + (xf.w * inv) * wf.w;
        }
        acc += bsum * ws;
    }
    return acc;
}

template <u32 BM, u32 BN>
TESSERA_FN void gd_epilogue(
    float (&inv_h)[BM], float (&inv_m)[BM], u8 (&row_bad)[BM],
    const float* h, const float* msg, const u8* w, float* out,
    const float* part_out, const float* part_sq,
    float eps_a, float eps_b,
    u32 m, u32 n, u32 w_a, u32 w_b, u32 stride_a, u32 off_a, u32 stride_b, u32 off_b,
    u32 sk_h, u32 total_z, u32 tile_x, u32 r0, u32 n0, u64 row_bytes,
    u32 tid, u32 warp, u32 lane) {
    if (tid < BM) {
        if (r0 + tid < m) {
            float sh = 0.0f, smv = 0.0f;
            for (u32 s = 0u; s < sk_h; s++) {
                sh += __ldcg(part_sq + (u64(tile_x) * total_z + s) * u64(m) + r0 + tid);
                smv += __ldcg(part_sq + (u64(tile_x) * total_z + sk_h + s) * u64(m) + r0 + tid);
            }
            if (!isfinite(sh) || !isfinite(smv)) {
                row_bad[tid] = 1u;
            } else {
                row_bad[tid] = 0u;
                inv_h[tid] = rsqrtf(sh / float(w_a) + eps_a);
                inv_m[tid] = rsqrtf(smv / float(w_b) + eps_b);
            }
        } else {
            row_bad[tid] = 0u;
        }
    }
    prim::block_sync();

    if (warp == 0u) {
        u32 wa = gd_parent_rms_warps(m, w_a, w_b, w_a);
        u32 wb = gd_parent_rms_warps(m, w_a, w_b, w_b);
        for (u32 r = 0u; r < BM; r++) {
            if (r0 + r < m && row_bad[r] != 0u) {
                const float* hp = h + u64(r0 + r) * u64(stride_a) + u64(off_a);
                const float* mp = msg + u64(r0 + r) * u64(stride_b) + u64(off_b);
                float ih = gd_parent_rms_inv(hp, w_a, eps_a, wa, lane);
                float im = gd_parent_rms_inv(mp, w_b, eps_b, wb, lane);
                if (lane == 0u) {
                    inv_h[r] = ih;
                    inv_m[r] = im;
                }
            }
        }
    }
    prim::block_sync();

    u64 plane = u64(m) * u64(n);
    u32 blks_a = w_a >> 5u;
    u32 blks_b = w_b >> 5u;
    for (u32 idx = tid; idx < BM * BN; idx += GD_THREADS) {
        u32 lr = idx / BN, lc = idx % BN;
        if (r0 + lr < m && n0 + lc < n) {
            u64 off = u64(r0 + lr) * n + n0 + lc;
            float sh = 0.0f, smv = 0.0f;
            if (row_bad[lr] == 0u) {
                for (u32 s = 0u; s < sk_h; s++) {
                    sh += __ldcg(part_out + u64(s) * plane + off);
                    smv += __ldcg(part_out + u64(sk_h + s) * plane + off);
                }
            }
            if (row_bad[lr] == 0u && isfinite(sh) && isfinite(smv)) {
                out[off] = sh * inv_h[lr] + smv * inv_m[lr];
            } else {
                const float* hp = h + u64(r0 + lr) * u64(stride_a) + u64(off_a);
                const float* mp = msg + u64(r0 + lr) * u64(stride_b) + u64(off_b);
                const u8* wr = w + u64(n0 + lc) * row_bytes;
                float va = gd_safe_dot(hp, wr, 0u, blks_a, inv_h[lr]);
                float vb = gd_safe_dot(mp, wr, blks_a, blks_b, inv_m[lr]);
                out[off] = va + vb;
            }
        }
    }
}

struct GdPlan {
    u32 total_z, tile_x, z, n_tiles, r0, n0;
    u32 s_begin, s_end, st_base;
    u64 row_bytes, w_total;
    const float* x_ptr;
    u32 stride_x, off_x;
};

template <u32 BM, u32 BN>
TESSERA_FN GdPlan gd_make_plan(
    const float* h, const float* msg, u32 n, u32 w_a, u32 w_b,
    u32 stride_a, u32 off_a, u32 stride_b, u32 off_b, u32 sk_h) {
    GdPlan p;
    p.total_z = 2u * sk_h;
    p.tile_x = blockIdx.x / p.total_z;
    p.z = blockIdx.x % p.total_z;
    p.n_tiles = n / BN;
    p.r0 = blockIdx.y * BM;
    p.n0 = p.tile_x * BN;
    u32 is_msg = (p.z >= sk_h) ? 1u : 0u;
    u32 sp = is_msg ? (p.z - sk_h) : p.z;
    u32 st_a = w_a >> 7u;
    u32 st_b = w_b >> 7u;
    u32 st_total = is_msg ? st_b : st_a;
    p.st_base = is_msg ? st_a : 0u;
    p.s_begin = (sp * st_total) / sk_h;
    p.s_end = ((sp + 1u) * st_total) / sk_h;
    p.row_bytes = u64((w_a + w_b) >> 5u) * 33ull;
    p.w_total = u64(n) * p.row_bytes;
    p.x_ptr = is_msg ? msg : h;
    p.stride_x = is_msg ? stride_b : stride_a;
    p.off_x = is_msg ? off_b : off_a;
    return p;
}

// Exact F32-activation small-row split-K path (BM=4, BN=16).
TESSERA_FN void gd_run_splitk_f32(
    const float* h, const float* msg, const u8* w, float* out,
    float* scratch, u32* cnt,
    float eps_a, float eps_b,
    u32 m, u32 n, u32 w_a, u32 w_b, u32 stride_a, u32 off_a, u32 stride_b, u32 off_b, u32 sk_h) {
    constexpr u32 BM = 4u;
    constexpr u32 BN = 16u;
    __shared__ GdF32Smem sm;

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    GdPlan p = gd_make_plan<BM, BN>(h, msg, n, w_a, w_b, stride_a, off_a, stride_b, off_b, sk_h);
    if (p.r0 >= m) return;
    u32 active_m = (m - p.r0 < BM) ? (m - p.r0) : BM;

    u32 col = tid >> 3u;
    u32 sub = tid & 7u;
    u32 bk = sub >> 1u;
    u32 half = sub & 1u;
    u32 k_local = sub << 4u;
    u32 b_off = bk * 33u;

    float acc[BM] = {0.0f, 0.0f, 0.0f, 0.0f};
    float reg_sq = 0.0f;
    float row_am = 0.0f;
    u32 row_nonfin = 0u;
    u32 w_bad = 0u;

    for (u32 s = p.s_begin; s < p.s_end; s++) {
        gd_load_w128<BN, 40u>(sm.sw, sm.w_ph, w, p.n0, n, p.row_bytes, p.w_total, p.st_base + s, tid);
        if (warp < active_m) {
            const float* xp = p.x_ptr + u64(p.r0 + warp) * u64(p.stride_x) + u64(p.off_x) + (s << 7u) + (lane << 2u);
            float4 v = *reinterpret_cast<const float4*>(xp);
            *reinterpret_cast<float4*>(&sm.sx[warp][lane << 2u]) = v;
            float sq = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            row_am = fmaxf(row_am, am);
            if (!isfinite(sq)) row_nonfin = 1u;
            reg_sq += sq;
        }
        gd_cp_wait();
        prim::block_sync();

        u32 pw = u32(sm.w_ph[col]);
        u32 sb = u32(reinterpret_cast<const u8*>(sm.sw[col])[pw * 4u + b_off]);
        float ws = __uint_as_float(sb == 0u ? 0x00400000u : (sb << 23u));
        u32 q_byte = pw * 4u + b_off + 1u + (half << 4u);
        u32 w_base = q_byte >> 2u;
        u32 sh = (q_byte & 3u) << 3u;
        float ps[BM] = {0.0f, 0.0f, 0.0f, 0.0f};
        u32 q_or = 0u;
#pragma unroll
        for (u32 j = 0u; j < 4u; j++) {
            u32 w0 = w_base + j;
            u32 q;
            asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(q) : "r"(sm.sw[col][w0]), "r"(sm.sw[col][w0 + 1u]), "r"(sh));
            q_or |= q;
            float4 wf = prim::from_e4m3x4(q);
#pragma unroll
            for (u32 r = 0u; r < BM; r++) {
                if (r < active_m) {
                    float4 xv = *reinterpret_cast<const float4*>(&sm.sx[r][k_local + (j << 2u)]);
                    ps[r] += wf.x * xv.x + wf.y * xv.y + wf.z * xv.z + wf.w * xv.w;
                }
            }
        }
        w_bad |= u32(sb > 167u) | u32((sb < 87u) && (q_or != 0u));
#pragma unroll
        for (u32 r = 0u; r < BM; r++) {
            if (r < active_m) acc[r] = fmaf(ps[r], ws, acc[r]);
        }
        prim::block_sync();
    }

    reg_sq += __shfl_xor_sync(0xffffffffu, reg_sq, 16);
    reg_sq += __shfl_xor_sync(0xffffffffu, reg_sq, 8);
    reg_sq += __shfl_xor_sync(0xffffffffu, reg_sq, 4);
    reg_sq += __shfl_xor_sync(0xffffffffu, reg_sq, 2);
    reg_sq += __shfl_xor_sync(0xffffffffu, reg_sq, 1);
    row_am = fmaxf(row_am, __shfl_xor_sync(0xffffffffu, row_am, 16));
    row_am = fmaxf(row_am, __shfl_xor_sync(0xffffffffu, row_am, 8));
    row_am = fmaxf(row_am, __shfl_xor_sync(0xffffffffu, row_am, 4));
    row_am = fmaxf(row_am, __shfl_xor_sync(0xffffffffu, row_am, 2));
    row_am = fmaxf(row_am, __shfl_xor_sync(0xffffffffu, row_am, 1));
    u32 x_bad = __any_sync(0xffffffffu, row_nonfin != 0u) ? 1u : 0u;
    if (row_am > 1e12f || (row_am > 0.0f && row_am < 1e-12f) || !isfinite(reg_sq)) x_bad = 1u;

    w_bad |= __shfl_xor_sync(0xffffffffu, w_bad, 1);
    w_bad |= __shfl_xor_sync(0xffffffffu, w_bad, 2);
    w_bad |= __shfl_xor_sync(0xffffffffu, w_bad, 4);
#pragma unroll
    for (u32 r = 0u; r < BM; r++) {
        acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], 1);
        acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], 2);
        acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], 4);
    }

    float* part_out = scratch;
    float* part_sq = scratch + u64(p.total_z) * u64(m) * u64(n);
    u64 z_out_base = u64(p.z) * u64(m) * u64(n);
    u64 z_sq_base = (u64(p.tile_x) * u64(p.total_z) + u64(p.z)) * u64(m);
    if (lane == 0u && warp < active_m) {
        part_sq[z_sq_base + p.r0 + warp] = (x_bad != 0u) ? __uint_as_float(0x7fc00000u) : reg_sq;
    }
    if (sub == 0u && p.n0 + col < n) {
        float nan_v = __uint_as_float(0x7fc00000u);
#pragma unroll
        for (u32 r = 0u; r < BM; r++) {
            if (r < active_m) {
                part_out[z_out_base + u64(p.r0 + r) * n + p.n0 + col] = (w_bad != 0u) ? nan_v : acc[r];
            }
        }
    }

    prim::block_sync();
    __threadfence();
    u32 tile_id = blockIdx.y * p.n_tiles + p.tile_x;
    if (tid == 0u) {
        u32 done = prim::fetch_add_gpu(cnt + tile_id, 1u) + 1u;
        sm.is_last = (done == p.total_z) ? 1u : 0u;
        if (sm.is_last) prim::store_relaxed_gpu(cnt + tile_id, 0u);
    }
    prim::block_sync();
    if (!sm.is_last) return;

    gd_epilogue<BM, BN>(
        sm.inv_h, sm.inv_m, sm.row_bad,
        h, msg, w, out, part_out, part_sq,
        eps_a, eps_b, m, n, w_a, w_b, stride_a, off_a, stride_b, off_b,
        sk_h, p.total_z, p.tile_x, p.r0, p.n0, p.row_bytes, tid, warp, lane);
}

template <u32 BM, u32 BN>
TESSERA_FN void gd_run_splitk(
    const float* h, const float* msg, const u8* w, float* out,
    float* scratch, u32* cnt,
    float eps_a, float eps_b,
    u32 m, u32 n, u32 w_a, u32 w_b, u32 stride_a, u32 off_a, u32 stride_b, u32 off_b, u32 sk_h) {
    constexpr u32 WN_TILES = BN / 8u;
    constexpr u32 WARP_N = (WN_TILES >= GD_WARPS) ? GD_WARPS : WN_TILES;
    constexpr u32 KS_SPLIT = GD_WARPS / WARP_N;
    constexpr u32 TN = WN_TILES / WARP_N;
    constexpr u32 ROWS_PER_IT = GD_THREADS / 16u;
    constexpr u32 X_ITERS = (BM + ROWS_PER_IT - 1u) / ROWS_PER_IT;

    __shared__ GdSmem<BM, BN> sm;
    __shared__ float red[KS_SPLIT > 1u ? KS_SPLIT : 1u][KS_SPLIT > 1u ? BM : 1u][KS_SPLIT > 1u ? BN : 1u];

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 g = lane >> 2u;
    u32 t = lane & 3u;
    GdPlan p = gd_make_plan<BM, BN>(h, msg, n, w_a, w_b, stride_a, off_a, stride_b, off_b, sk_h);
    if (p.r0 >= m) return;

    u32 ks_id = warp / WARP_N;
    u32 wn = warp % WARP_N;

    float acc[TN][4];
#pragma unroll
    for (u32 in = 0u; in < TN; in++) acc[in][0] = acc[in][1] = acc[in][2] = acc[in][3] = 0.0f;

    float reg_sq[X_ITERS];
#pragma unroll
    for (u32 it = 0u; it < X_ITERS; it++) reg_sq[it] = 0.0f;

    u32 w_bad_mask = 0u;

    for (u32 s = p.s_begin; s < p.s_end; s++) {
        gd_load_w128<BN, 36u>(sm.sw, sm.w_ph, w, p.n0, n, p.row_bytes, p.w_total, p.st_base + s, tid);
        gd_quant_x128<BM>(sm.sx, sm.sxs, reg_sq, p.x_ptr, m, p.r0, s << 7u, p.stride_x, p.off_x, tid);
        gd_cp_wait();
        prim::block_sync();
        if constexpr (KS_SPLIT == 1u) {
            gd_mma_bk<BM, BN, 0u, TN>(sm, wn, g, t, acc, w_bad_mask);
            gd_mma_bk<BM, BN, 1u, TN>(sm, wn, g, t, acc, w_bad_mask);
            gd_mma_bk<BM, BN, 2u, TN>(sm, wn, g, t, acc, w_bad_mask);
            gd_mma_bk<BM, BN, 3u, TN>(sm, wn, g, t, acc, w_bad_mask);
        } else {
            if (ks_id == 0u) {
                gd_mma_bk<BM, BN, 0u, TN>(sm, wn, g, t, acc, w_bad_mask);
                gd_mma_bk<BM, BN, 2u, TN>(sm, wn, g, t, acc, w_bad_mask);
            } else {
                gd_mma_bk<BM, BN, 1u, TN>(sm, wn, g, t, acc, w_bad_mask);
                gd_mma_bk<BM, BN, 3u, TN>(sm, wn, g, t, acc, w_bad_mask);
            }
        }
        prim::block_sync();
    }

    w_bad_mask |= __shfl_xor_sync(0xffffffffu, w_bad_mask, 1);
    w_bad_mask |= __shfl_xor_sync(0xffffffffu, w_bad_mask, 2);
    w_bad_mask |= __shfl_xor_sync(0xffffffffu, w_bad_mask, 4);
    w_bad_mask |= __shfl_xor_sync(0xffffffffu, w_bad_mask, 8);
    w_bad_mask |= __shfl_xor_sync(0xffffffffu, w_bad_mask, 16);
    if (lane == 0u) sm.warp_bad[warp] = w_bad_mask;
    if ((tid & 15u) == 0u) {
        u32 row_in_it = tid >> 4u;
#pragma unroll
        for (u32 it = 0u; it < X_ITERS; it++) {
            u32 r = it * ROWS_PER_IT + row_in_it;
            if (r < BM) sm.sq[r] = reg_sq[it];
        }
    }
    prim::block_sync();

    float* part_out = scratch;
    float* part_sq = scratch + u64(p.total_z) * u64(m) * u64(n);
    u64 z_out_base = u64(p.z) * u64(m) * u64(n);
    u64 z_sq_base = (u64(p.tile_x) * u64(p.total_z) + u64(p.z)) * u64(m);
    if (tid < BM && p.r0 + tid < m) {
        part_sq[z_sq_base + p.r0 + tid] = sm.sq[tid];
    }

    float nan_v = __uint_as_float(0x7fc00000u);
    if constexpr (KS_SPLIT == 1u) {
#pragma unroll
        for (u32 in = 0u; in < TN; in++) {
            u32 b0 = in * 8u + (t << 1u);
            bool bad0 = ((w_bad_mask >> b0) & 1u) != 0u;
            bool bad1 = ((w_bad_mask >> (b0 + 1u)) & 1u) != 0u;
            u32 c0 = p.n0 + (wn * TN + in) * 8u + (t << 1u);
            if (p.r0 + g < m) {
                part_out[z_out_base + u64(p.r0 + g) * n + c0 + 0u] = bad0 ? nan_v : acc[in][0];
                part_out[z_out_base + u64(p.r0 + g) * n + c0 + 1u] = bad1 ? nan_v : acc[in][1];
            }
            if constexpr (BM >= 16u) {
                if (p.r0 + g + 8u < m) {
                    part_out[z_out_base + u64(p.r0 + g + 8u) * n + c0 + 0u] = bad0 ? nan_v : acc[in][2];
                    part_out[z_out_base + u64(p.r0 + g + 8u) * n + c0 + 1u] = bad1 ? nan_v : acc[in][3];
                }
            }
        }
    } else {
#pragma unroll
        for (u32 in = 0u; in < TN; in++) {
            u32 lc0 = (wn * TN + in) * 8u + (t << 1u);
            red[ks_id][g][lc0 + 0u] = acc[in][0];
            red[ks_id][g][lc0 + 1u] = acc[in][1];
            if constexpr (BM >= 16u) {
                red[ks_id][g + 8u][lc0 + 0u] = acc[in][2];
                red[ks_id][g + 8u][lc0 + 1u] = acc[in][3];
            }
        }
        prim::block_sync();
        for (u32 idx = tid; idx < BM * BN; idx += GD_THREADS) {
            u32 lr = idx / BN, lc = idx % BN;
            if (p.r0 + lr < m) {
                float s = 0.0f;
#pragma unroll
                for (u32 k = 0u; k < KS_SPLIT; k++) s += red[k][lr][lc];
                u32 wn_c = lc / (TN * 8u);
                u32 bit_c = lc % (TN * 8u);
                u32 col_bad = 0u;
#pragma unroll
                for (u32 k = 0u; k < KS_SPLIT; k++) col_bad |= sm.warp_bad[k * WARP_N + wn_c];
                bool bad = ((col_bad >> bit_c) & 1u) != 0u;
                part_out[z_out_base + u64(p.r0 + lr) * n + p.n0 + lc] = bad ? nan_v : s;
            }
        }
    }

    prim::block_sync();
    __threadfence();
    u32 tile_id = blockIdx.y * p.n_tiles + p.tile_x;
    if (tid == 0u) {
        u32 done = prim::fetch_add_gpu(cnt + tile_id, 1u) + 1u;
        sm.is_last = (done == p.total_z) ? 1u : 0u;
        if (sm.is_last) prim::store_relaxed_gpu(cnt + tile_id, 0u);
    }
    prim::block_sync();
    if (!sm.is_last) return;

    gd_epilogue<BM, BN>(
        sm.inv_h, sm.inv_m, sm.row_bad,
        h, msg, w, out, part_out, part_sq,
        eps_a, eps_b, m, n, w_a, w_b, stride_a, off_a, stride_b, off_b,
        sk_h, p.total_z, p.tile_x, p.r0, p.n0, p.row_bytes, tid, warp, lane);
}
#endif

} // namespace

#if GD_MX8
extern "C" __global__ __launch_bounds__(GD_THREADS, GD_MIN_GROUPS) void cuda_gatedown_f32_b4n16(
    const float* __restrict__ h, const float* __restrict__ msg, const u8* __restrict__ w,
    float* __restrict__ out, float* __restrict__ scratch, u32* __restrict__ cnt,
    float eps_a, float eps_b, u32 m, u32 n, u32 w_a, u32 w_b, u32 stride_a, u32 off_a,
    u32 stride_b, u32 off_b, u32 sk_h) {
    gd_run_splitk_f32(
        h, msg, w, out, scratch, cnt, eps_a, eps_b, m, n, w_a, w_b, stride_a, off_a,
        stride_b, off_b, sk_h);
}

#define GD_ENTRY(NAME, BM, BN)                                                                    \
    extern "C" __global__ __launch_bounds__(GD_THREADS, GD_MIN_GROUPS) void NAME(                 \
        const float* __restrict__ h, const float* __restrict__ msg, const u8* __restrict__ w,     \
        float* __restrict__ out, float* __restrict__ scratch, u32* __restrict__ cnt,              \
        float eps_a, float eps_b, u32 m, u32 n, u32 w_a, u32 w_b, u32 stride_a, u32 off_a,        \
        u32 stride_b, u32 off_b, u32 sk_h) {                                                      \
        gd_run_splitk<BM, BN>(                                                                    \
            h, msg, w, out, scratch, cnt, eps_a, eps_b, m, n, w_a, w_b, stride_a, off_a,          \
            stride_b, off_b, sk_h);                                                               \
    }
#else
extern "C" __global__ void cuda_gatedown_f32_b4n16(
    const float* __restrict__, const float* __restrict__, const u8* __restrict__,
    float* __restrict__, float* __restrict__, u32* __restrict__,
    float, float, u32, u32, u32, u32, u32, u32, u32, u32, u32) {}

#define GD_ENTRY(NAME, BM, BN)                                                                    \
    extern "C" __global__ void NAME(                                                              \
        const float* __restrict__, const float* __restrict__, const u8* __restrict__,             \
        float* __restrict__, float* __restrict__, u32* __restrict__,                              \
        float, float, u32, u32, u32, u32, u32, u32, u32, u32, u32) {}
#endif

GD_ENTRY(cuda_gatedown_mx8_b8n16, 8u, 16u)
GD_ENTRY(cuda_gatedown_mx8_b16n64, 16u, 64u)

#undef GD_ENTRY
