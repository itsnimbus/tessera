// Batched fused SharedMlp SwiGLU and scaled-down CUDA kernels.

#include <tessera/1/core>
#include <tessera/1/mma>

#if defined(TESSERA_CUDA)

using namespace tessera;

namespace {

constexpr u32 SMLB_THREADS = 128u;
constexpr u32 SMLB_ROUND_GATE = 1u;
constexpr u32 SMLB_ROUND_UP = 2u;
constexpr u32 SMLB_ROUND_SILU = 4u;
constexpr u32 SMLB_ROUND_MAT = 1u;
constexpr u32 SMLB_ROUND_MUL = 2u;

#if defined(S_BF16)
using smlb_s_t = u16;
#else
using smlb_s_t = float;
#endif

#if defined(R_BF16)
using smlb_r_t = u16;
#else
using smlb_r_t = float;
#endif

TESSERA_FN float smlb_round_bf16(float v) {
    return __uint_as_float(u32(mma::f32_to_bf16(v)) << 16u);
}

TESSERA_FN float smlb_silu(float v) {
    return v / (1.0f + expf(-v));
}

TESSERA_FN void smlb_mma_bf16(float d[4], const u32 a[4], const u32 b[2]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    (void)d;
    (void)a;
    (void)b;
#endif
}

TESSERA_FN u64 smlb_evict_pol() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u64 pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}

TESSERA_FN uint4 smlb_ld_evict4(const void* p, u64 pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4 v;
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p), "l"(pol));
    return v;
#else
    (void)pol;
    return *reinterpret_cast<const uint4*>(p);
#endif
}

TESSERA_FN void smlb_cp16_ca(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 sm = static_cast<u32>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"(sm), "l"(src) : "memory");
#else
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
#endif
}

TESSERA_FN void smlb_cp16_cg(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 sm = static_cast<u32>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sm), "l"(src) : "memory");
#else
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
#endif
}

TESSERA_FN void smlb_cp_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

TESSERA_FN void smlb_cp_wait0() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

TESSERA_FN void smlb_cp_wait1() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
#endif
}

TESSERA_FN u32 smlb_unaligned_u32(const u32* s, u32 byte_off) {
    u32 w = byte_off >> 2u;
    u32 sh = (byte_off & 3u) << 3u;
    if (sh == 0u) return s[w];
    u32 out;
    asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(s[w]), "r"(s[w + 1u]), "r"(sh));
    return out;
}

TESSERA_FN void smlb_store_swiglu(float gate, float up, mma::y_t* out, u64 off, u32 flags) {
    if ((flags & SMLB_ROUND_GATE) != 0u) gate = smlb_round_bf16(gate);
    if ((flags & SMLB_ROUND_UP) != 0u) up = smlb_round_bf16(up);
    float sg = smlb_silu(gate);
    if ((flags & SMLB_ROUND_SILU) != 0u) sg = smlb_round_bf16(sg);
    mma::store_y(out, off, sg * up);
}

TESSERA_FN void smlb_store_down(
    float v,
    const smlb_s_t* scale,
    const smlb_r_t* resid,
    mma::y_t* out,
    u32 row,
    u64 off,
    u32 has_res,
    u32 flags) {
    if ((flags & SMLB_ROUND_MAT) != 0u) v = smlb_round_bf16(v);
    v *= mma::load_e(scale, row);
    if ((flags & SMLB_ROUND_MUL) != 0u) v = smlb_round_bf16(v);
    if (has_res != 0u) v += mma::load_e(resid, off);
    mma::store_y(out, off, v);
}

template <bool DUAL, u32 NT, bool SPLIT>
TESSERA_FN void smlb_finish(
    float (&red)[4][16][20],
    const float acc[NT][4],
    const smlb_s_t* scale,
    const smlb_r_t* resid,
    mma::y_t* out,
    float* part,
    u32* cnt,
    u32& is_last,
    u32 m,
    u32 n,
    u32 n0,
    u32 r0,
    u32 ob,
    u32 nb,
    u32 p,
    u32 ks,
    u32 has_res,
    u32 flags) {
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 g = lane >> 2u;
    u32 t = lane & 3u;
    prim::block_sync();
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        u32 tr = (ti << 3u) + (t << 1u);
        red[warp][tr][g] = acc[ti][0];
        red[warp][tr + 1u][g] = acc[ti][1];
        red[warp][tr][g + 8u] = acc[ti][2];
        red[warp][tr + 1u][g + 8u] = acc[ti][3];
    }
    prim::block_sync();
    if constexpr (SPLIT) {
        u64 ob_base = u64(ob) * u64(ks) * (u64(m) << 4u);
        u32 col16 = tid & 15u;
        u32 tr0 = tid >> 4u;
#pragma unroll
        for (u32 ti = 0u; ti < NT; ti++) {
            u32 lr = tr0 + (ti << 3u);
            if (r0 + lr < m) {
                float v = red[0][lr][col16] + red[1][lr][col16] + red[2][lr][col16] +
                          red[3][lr][col16];
                part[ob_base + (u64(p) * m + r0 + lr) * 16ull + col16] = v;
            }
        }
        __threadfence();
        prim::block_sync();
        u32 cidx = blockIdx.y * nb + ob;
        if (tid == 0u) {
            u32 done = prim::fetch_add_gpu(cnt + cidx, 1u) + 1u;
            is_last = (done == ks) ? 1u : 0u;
            if (is_last != 0u) prim::store_relaxed_gpu(cnt + cidx, 0u);
        }
        prim::block_sync();
        if (is_last == 0u) return;
        u64 p_stride = u64(m) << 4u;
        if constexpr (DUAL) {
            u32 col = tid & 7u;
            u32 lr = tid >> 3u;
            if (lr < (NT << 3u) && r0 + lr < m) {
                const float* pb = part + ob_base + (u64(r0 + lr) << 4u) + col;
                float gate = 0.0f;
                float up = 0.0f;
                for (u32 sp = 0u; sp < ks; sp++) {
                    const float* q = pb + u64(sp) * p_stride;
                    gate += __ldcg(q);
                    up += __ldcg(q + 8u);
                }
                smlb_store_swiglu(gate, up, out, u64(r0 + lr) * n + n0 + col, flags);
            }
        } else {
#pragma unroll
            for (u32 ti = 0u; ti < NT; ti++) {
                u32 lr = tr0 + (ti << 3u);
                u32 row = r0 + lr;
                if (row < m) {
                    const float* pb = part + ob_base + (u64(row) << 4u) + col16;
                    float v = 0.0f;
                    for (u32 sp = 0u; sp < ks; sp++) v += __ldcg(pb + u64(sp) * p_stride);
                    smlb_store_down(
                        v, scale, resid, out, row, u64(row) * n + n0 + col16, has_res, flags);
                }
            }
        }
    } else if constexpr (DUAL) {
        u32 col = tid & 7u;
        u32 lr = tid >> 3u;
        if (lr < (NT << 3u) && r0 + lr < m) {
            float gate = red[0][lr][col] + red[1][lr][col] + red[2][lr][col] + red[3][lr][col];
            float up = red[0][lr][col + 8u] + red[1][lr][col + 8u] + red[2][lr][col + 8u] +
                       red[3][lr][col + 8u];
            smlb_store_swiglu(gate, up, out, u64(r0 + lr) * n + n0 + col, flags);
        }
    } else {
        u32 col = tid & 15u;
        u32 tr0 = tid >> 4u;
#pragma unroll
        for (u32 ti = 0u; ti < NT; ti++) {
            u32 lr = tr0 + (ti << 3u);
            u32 row = r0 + lr;
            if (row < m) {
                float v = red[0][lr][col] + red[1][lr][col] + red[2][lr][col] + red[3][lr][col];
                smlb_store_down(
                    v, scale, resid, out, row, u64(row) * n + n0 + col, has_res, flags);
            }
        }
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200

union alignas(16) smlb_mx_smem {
    u32 sw5[16][140];
    u32 sw128[2][16][36];
    float red[4][16][20];
};

TESSERA_FN float smlb_absmax4(float4 v) {
    return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
}

TESSERA_FN u32 smlb_pack_e4m3(float4 v, float inv) {
    u32 lo = u32(mma::f2_e4m3x2(v.x * inv, v.y * inv));
    u32 hi = u32(mma::f2_e4m3x2(v.z * inv, v.w * inv));
    return lo | (hi << 16u);
}

TESSERA_FN u32 smlb_quant_x(
    const mma::x_t* x,
    u32 tok,
    u32 m,
    u32 k,
    u32 k_col,
    u32 b[2]) {
    float4 hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 lo = hi;
    if (tok < m) {
        const mma::x_t* row = x + u64(tok) * k + k_col;
        lo = mma::load_x4(row);
        hi = mma::load_x4(row + 16u);
    }
    float peak = fmaxf(smlb_absmax4(lo), smlb_absmax4(hi));
    peak = fmaxf(peak, __shfl_xor_sync(0xFFFFFFFFu, peak, 1u, 4));
    peak = fmaxf(peak, __shfl_xor_sync(0xFFFFFFFFu, peak, 2u, 4));
    float inv;
    u32 sb = mma::mx_scale(peak, inv);
    b[0] = smlb_pack_e4m3(lo, inv);
    b[1] = smlb_pack_e4m3(hi, inv);
    return sb;
}

template <u32 NT>
TESSERA_FN void smlb_mx_mma(
    const u32* sw0,
    const u32* sw1,
    u32 b_off,
    const mma::x_t* x,
    u32 m,
    u32 k,
    u32 r0,
    u32 k_col,
    u32 g,
    u32 t,
    u32 lane,
    float acc[NT][4]) {
    const u8* sb0 = reinterpret_cast<const u8*>(sw0);
    const u8* sb1 = reinterpret_cast<const u8*>(sw1);
    u32 sa = (lane & 1u) != 0u ? u32(sb1[b_off]) : u32(sb0[b_off]);
    u32 q_off = b_off + 1u + (t << 2u);
    u32 a[4] = {
        smlb_unaligned_u32(sw0, q_off),
        smlb_unaligned_u32(sw1, q_off),
        smlb_unaligned_u32(sw0, q_off + 16u),
        smlb_unaligned_u32(sw1, q_off + 16u),
    };
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        u32 b[2];
        u32 sb = smlb_quant_x(x, r0 + (ti << 3u) + g, m, k, k_col, b);
        mma::mma_mx8(acc[ti], a, b, sa, sb);
    }
}

template <bool DUAL>
TESSERA_FN void smlb_mx_stage128(
    u32 (*sw)[36],
    const u8* w0,
    const u8* w1,
    u32 n0,
    u64 row_bytes,
    u32 ch,
    u32 tid) {
    u64 ch_off = u64(ch) * 132ull;
    u32 wr = tid >> 3u;
    u32 wc = tid & 7u;
    const u8* wm = (DUAL && wr >= 8u) ? w1 : w0;
    u32 row_idx = DUAL ? (n0 + (wr & 7u)) : (n0 + wr);
    u64 aligned = (u64(row_idx) * row_bytes + ch_off) & ~15ull;
    smlb_cp16_ca(&sw[wr][wc << 2u], wm + aligned + (u64(wc) << 4u));
    if (tid < 16u) {
        const u8* wmt = (DUAL && tid >= 8u) ? w1 : w0;
        u32 rt = DUAL ? (n0 + (tid & 7u)) : (n0 + tid);
        u64 al_t = (u64(rt) * row_bytes + ch_off) & ~15ull;
        smlb_cp16_ca(&sw[tid][32u], wmt + al_t + 128ull);
    }
    smlb_cp_commit();
}

#endif

template <bool DUAL, u32 NT, bool SPLIT>
TESSERA_FN void smlb_mx_body(
    const mma::x_t* x,
    const u8* w0,
    const u8* w1,
    const smlb_s_t* scale,
    const smlb_r_t* resid,
    mma::y_t* out,
    float* part,
    u32* cnt,
    u32 m,
    u32 n,
    u32 k,
    u32 ks,
    u32 has_res,
    u32 flags) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    __shared__ smlb_mx_smem sm;
    __shared__ u32 is_last;
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 g = lane >> 2u;
    u32 t = lane & 3u;
    u32 nb = DUAL ? (n >> 3u) : (n >> 4u);
    u32 ob = SPLIT ? (blockIdx.x % nb) : blockIdx.x;
    u32 p = SPLIT ? (blockIdx.x / nb) : 0u;
    u32 n0 = ob << (DUAL ? 3u : 4u);
    u32 r0 = blockIdx.y * (NT << 3u);
    u32 chunks = k >> 7u;
    u32 ch_per = SPLIT ? (chunks / ks) : chunks;
    u32 ch0 = SPLIT ? (p * ch_per) : 0u;
    u32 ch1 = ch0 + ch_per;
    u64 row_bytes = u64(k >> 5u) * 33ull;
    float acc[NT][4];
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        acc[ti][0] = acc[ti][1] = acc[ti][2] = acc[ti][3] = 0.0f;
    }
    if ((ch0 & 3u) == 0u && (ch_per & 3u) == 0u) {
        u64 pol = smlb_evict_pol();
        u32 r_base = warp << 2u;
        const u8* w_mat = (DUAL && warp >= 2u) ? w1 : w0;
        u32 mat_r = DUAL ? (n0 + ((warp & 1u) << 2u)) : (n0 + r_base);
        const u8* wr = w_mat + u64(mat_r) * row_bytes;
        u64 off = u64(ch0 >> 2u) * 528ull;
        u64 l16 = u64(lane) << 4u;
        uint4 c0 = smlb_ld_evict4(wr + off + l16, pol);
        uint4 c1 = smlb_ld_evict4(wr + row_bytes + off + l16, pol);
        uint4 c2 = smlb_ld_evict4(wr + 2ull * row_bytes + off + l16, pol);
        uint4 c3 = smlb_ld_evict4(wr + 3ull * row_bytes + off + l16, pol);
        uint4 c4;
        if (lane < 4u) c4 = smlb_ld_evict4(wr + u64(lane) * row_bytes + off + 512u, pol);
        u32 warp_off = warp * 132u;
        u32 x_off = warp << 7u;
        for (u32 ch = ch0; ch < ch1; ch += 4u) {
            if (ch > ch0) prim::block_sync();
            *reinterpret_cast<uint4*>(&sm.sw5[r_base][lane << 2u]) = c0;
            *reinterpret_cast<uint4*>(&sm.sw5[r_base + 1u][lane << 2u]) = c1;
            *reinterpret_cast<uint4*>(&sm.sw5[r_base + 2u][lane << 2u]) = c2;
            *reinterpret_cast<uint4*>(&sm.sw5[r_base + 3u][lane << 2u]) = c3;
            if (lane < 4u) *reinterpret_cast<uint4*>(&sm.sw5[r_base + lane][128u]) = c4;
            prim::block_sync();
            if (ch + 4u < ch1) {
                off += 528ull;
                c0 = smlb_ld_evict4(wr + off + l16, pol);
                c1 = smlb_ld_evict4(wr + row_bytes + off + l16, pol);
                c2 = smlb_ld_evict4(wr + 2ull * row_bytes + off + l16, pol);
                c3 = smlb_ld_evict4(wr + 3ull * row_bytes + off + l16, pol);
                if (lane < 4u) c4 = smlb_ld_evict4(wr + u64(lane) * row_bytes + off + 512u, pol);
            }
            const u32* sw0 = sm.sw5[g];
            const u32* sw1 = sm.sw5[g + 8u];
#pragma unroll
            for (u32 blk = 0u; blk < 4u; blk++) {
                u32 b_off = warp_off + blk * 33u;
                u32 k_col = (ch << 7u) + x_off + (blk << 5u) + (t << 2u);
                smlb_mx_mma<NT>(sw0, sw1, b_off, x, m, k, r0, k_col, g, t, lane, acc);
            }
        }
    } else {
        u32 warp_off = warp * 33u;
        u32 x_off = warp << 5u;
        u32 row_base_mod = u32((u64(n0 + g) * row_bytes) & 15ull);
        if (ch0 < ch1) smlb_mx_stage128<DUAL>(sm.sw128[0], w0, w1, n0, row_bytes, ch0, tid);
        for (u32 ch = ch0; ch < ch1; ch++) {
            u32 st = (ch - ch0) & 1u;
            bool has_nxt = ch + 1u < ch1;
            if (has_nxt) {
                smlb_mx_stage128<DUAL>(sm.sw128[st ^ 1u], w0, w1, n0, row_bytes, ch + 1u, tid);
                smlb_cp_wait1();
            } else {
                smlb_cp_wait0();
            }
            prim::block_sync();
            u32 row_shift = (row_base_mod + ((ch & 3u) << 2u)) & 15u;
            u32 k_col = (ch << 7u) + x_off + (t << 2u);
            smlb_mx_mma<NT>(
                sm.sw128[st][g], sm.sw128[st][g + 8u], row_shift + warp_off, x, m, k, r0, k_col,
                g, t, lane, acc);
            if (has_nxt) prim::block_sync();
        }
    }
    smlb_finish<DUAL, NT, SPLIT>(
        sm.red, acc, scale, resid, out, part, cnt, is_last, m, n, n0, r0, ob, nb, p, ks, has_res,
        flags);
#else
    (void)x;
    (void)w0;
    (void)w1;
    (void)scale;
    (void)resid;
    (void)out;
    (void)part;
    (void)cnt;
    (void)m;
    (void)n;
    (void)k;
    (void)ks;
    (void)has_res;
    (void)flags;
#endif
}

union alignas(16) smlb_bf_smem {
    u32 sw128[2][16][68];
    u32 sw64[2][16][36];
    float red[4][16][20];
};

template <u32 NT>
TESSERA_FN void smlb_bf_mma(
    const u32* sw0,
    const u32* sw1,
    u32 off,
    const mma::x_t* x,
    u32 m,
    u32 k,
    u32 r0,
    u32 k_col,
    u32 g,
    float acc[NT][4]) {
    u32 a[4] = {sw0[off], sw1[off], sw0[off + 4u], sw1[off + 4u]};
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        u32 tok = r0 + (ti << 3u) + g;
#if defined(X_BF16)
        u32 b[2] = {0u, 0u};
        if (tok < m) {
            const u16* xp = x + u64(tok) * k + k_col;
            b[0] = *reinterpret_cast<const u32*>(xp);
            b[1] = *reinterpret_cast<const u32*>(xp + 8u);
        }
        smlb_mma_bf16(acc[ti], a, b);
#elif defined(BF16_EXACT)
        u32 bh[2] = {0u, 0u};
        u32 bl[2] = {0u, 0u};
        if (tok < m) {
            const float* xp = x + u64(tok) * k + k_col;
            float2 v0 = mma::load_e2(xp);
            float2 v1 = mma::load_e2(xp + 8u);
            bh[0] = mma::f32x2_to_bf16x2(v0.x, v0.y);
            bh[1] = mma::f32x2_to_bf16x2(v1.x, v1.y);
            bl[0] = mma::f32x2_to_bf16x2(
                v0.x - __uint_as_float(bh[0] << 16u), v0.y - __uint_as_float(bh[0] & 0xFFFF0000u));
            bl[1] = mma::f32x2_to_bf16x2(
                v1.x - __uint_as_float(bh[1] << 16u), v1.y - __uint_as_float(bh[1] & 0xFFFF0000u));
        }
        smlb_mma_bf16(acc[ti], a, bh);
        smlb_mma_bf16(acc[ti], a, bl);
#else
        u32 b[2] = {0u, 0u};
        if (tok < m) {
            const float* xp = x + u64(tok) * k + k_col;
            float2 v0 = mma::load_e2(xp);
            float2 v1 = mma::load_e2(xp + 8u);
            b[0] = mma::f32x2_to_bf16x2(v0.x, v0.y);
            b[1] = mma::f32x2_to_bf16x2(v1.x, v1.y);
        }
        smlb_mma_bf16(acc[ti], a, b);
#endif
    }
}

template <bool DUAL, u32 BK, u32 STRIDE>
TESSERA_FN void smlb_bf_stage(
    u32 (*sw)[STRIDE],
    const u16* w0,
    const u16* w1,
    u32 n0,
    u32 k,
    u32 k_step,
    u32 tid) {
    u32 wr = tid >> 3u;
    u32 wc = tid & 7u;
    const u16* wm = (DUAL && wr >= 8u) ? w1 : w0;
    u32 row_idx = DUAL ? (n0 + (wr & 7u)) : (n0 + wr);
    const u16* wp = wm + u64(row_idx) * k + k_step;
    smlb_cp16_cg(&sw[wr][wc << 2u], wp + (wc << 3u));
    if constexpr (BK == 128u) {
        smlb_cp16_cg(&sw[wr][32u + (wc << 2u)], wp + 64u + (wc << 3u));
    }
    smlb_cp_commit();
}

template <bool DUAL, u32 NT, u32 BK, u32 STRIDE>
TESSERA_FN void smlb_bf_loop(
    u32 (*sw_buf)[16][STRIDE],
    const mma::x_t* x,
    const u16* w0,
    const u16* w1,
    u32 m,
    u32 k,
    u32 n0,
    u32 r0,
    u32 k_begin,
    u32 k_end,
    float acc[NT][4]) {
    constexpr u32 STEPS_W = BK >> 6u;
    constexpr u32 WARP_U32 = STEPS_W << 3u;
    constexpr u32 WARP_K = STEPS_W << 4u;
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 g = lane >> 2u;
    u32 t = lane & 3u;
    if (k_begin < k_end) smlb_bf_stage<DUAL, BK, STRIDE>(sw_buf[0], w0, w1, n0, k, k_begin, tid);
    u32 st = 0u;
    for (u32 k0 = k_begin; k0 < k_end; k0 += BK, st ^= 1u) {
        bool has_nxt = k0 + BK < k_end;
        if (has_nxt) {
            smlb_bf_stage<DUAL, BK, STRIDE>(sw_buf[st ^ 1u], w0, w1, n0, k, k0 + BK, tid);
            smlb_cp_wait1();
        } else {
            smlb_cp_wait0();
        }
        prim::block_sync();
        const u32* sw0 = sw_buf[st][g];
        const u32* sw1 = sw_buf[st][g + 8u];
#pragma unroll
        for (u32 ki = 0u; ki < STEPS_W; ki++) {
            u32 off = warp * WARP_U32 + (ki << 3u) + t;
            u32 k_col = k0 + warp * WARP_K + (ki << 4u) + (t << 1u);
            smlb_bf_mma<NT>(sw0, sw1, off, x, m, k, r0, k_col, g, acc);
        }
        if (has_nxt) prim::block_sync();
    }
}

template <bool DUAL, u32 NT, bool SPLIT>
TESSERA_FN void smlb_bf_body(
    const mma::x_t* x,
    const u16* w0,
    const u16* w1,
    const smlb_s_t* scale,
    const smlb_r_t* resid,
    mma::y_t* out,
    float* part,
    u32* cnt,
    u32 m,
    u32 n,
    u32 k,
    u32 ks,
    u32 has_res,
    u32 flags) {
    __shared__ smlb_bf_smem sm;
    __shared__ u32 is_last;
    u32 nb = DUAL ? (n >> 3u) : (n >> 4u);
    u32 ob = SPLIT ? (blockIdx.x % nb) : blockIdx.x;
    u32 p = SPLIT ? (blockIdx.x / nb) : 0u;
    u32 n0 = ob << (DUAL ? 3u : 4u);
    u32 r0 = blockIdx.y * (NT << 3u);
    u32 chunks = k >> 6u;
    u32 ch_per = SPLIT ? (chunks / ks) : chunks;
    u32 ch0 = SPLIT ? (p * ch_per) : 0u;
    u32 k_begin = ch0 << 6u;
    u32 k_end = (ch0 + ch_per) << 6u;
    float acc[NT][4];
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        acc[ti][0] = acc[ti][1] = acc[ti][2] = acc[ti][3] = 0.0f;
    }
    if ((ch0 & 1u) == 0u && (ch_per & 1u) == 0u) {
        smlb_bf_loop<DUAL, NT, 128u, 68u>(sm.sw128, x, w0, w1, m, k, n0, r0, k_begin, k_end, acc);
    } else {
        smlb_bf_loop<DUAL, NT, 64u, 36u>(sm.sw64, x, w0, w1, m, k, n0, r0, k_begin, k_end, acc);
    }
    smlb_finish<DUAL, NT, SPLIT>(
        sm.red, acc, scale, resid, out, part, cnt, is_last, m, n, n0, r0, ob, nb, p, ks, has_res,
        flags);
}

}  // namespace

#define SMLB_GLOBAL extern "C" __global__ __launch_bounds__(SMLB_THREADS, 4) void

#define SMLB_SW_PAIR(PFX, WT, BODY)                                                               \
    SMLB_GLOBAL PFX##_r8(                                                                         \
        const mma::x_t* x, const WT* wg, const WT* wu, mma::y_t* y, u32 m, u32 n, u32 k, u32 f) { \
        BODY<true, 1u, false>(x, wg, wu, nullptr, nullptr, y, nullptr, nullptr, m, n, k, 1u, 0u,  \
                              f);                                                                 \
    }                                                                                             \
    SMLB_GLOBAL PFX##_r16(                                                                        \
        const mma::x_t* x, const WT* wg, const WT* wu, mma::y_t* y, u32 m, u32 n, u32 k, u32 f) { \
        BODY<true, 2u, false>(x, wg, wu, nullptr, nullptr, y, nullptr, nullptr, m, n, k, 1u, 0u,  \
                              f);                                                                 \
    }                                                                                             \
    SMLB_GLOBAL PFX##_r8_sk(                                                                      \
        const mma::x_t* x, const WT* wg, const WT* wu, mma::y_t* y, float* p, u32* c, u32 m,      \
        u32 n, u32 k, u32 ks, u32 f) {                                                            \
        BODY<true, 1u, true>(x, wg, wu, nullptr, nullptr, y, p, c, m, n, k, ks, 0u, f);           \
    }                                                                                             \
    SMLB_GLOBAL PFX##_r16_sk(                                                                     \
        const mma::x_t* x, const WT* wg, const WT* wu, mma::y_t* y, float* p, u32* c, u32 m,      \
        u32 n, u32 k, u32 ks, u32 f) {                                                            \
        BODY<true, 2u, true>(x, wg, wu, nullptr, nullptr, y, p, c, m, n, k, ks, 0u, f);           \
    }

#define SMLB_DN_PAIR(PFX, WT, BODY)                                                               \
    SMLB_GLOBAL PFX##_r8(                                                                         \
        const mma::x_t* x, const WT* w, const smlb_s_t* sc, const smlb_r_t* rs, mma::y_t* y,      \
        u32 m, u32 n, u32 k, u32 hr, u32 f) {                                                     \
        BODY<false, 1u, false>(x, w, nullptr, sc, rs, y, nullptr, nullptr, m, n, k, 1u, hr, f);   \
    }                                                                                             \
    SMLB_GLOBAL PFX##_r16(                                                                        \
        const mma::x_t* x, const WT* w, const smlb_s_t* sc, const smlb_r_t* rs, mma::y_t* y,      \
        u32 m, u32 n, u32 k, u32 hr, u32 f) {                                                     \
        BODY<false, 2u, false>(x, w, nullptr, sc, rs, y, nullptr, nullptr, m, n, k, 1u, hr, f);   \
    }                                                                                             \
    SMLB_GLOBAL PFX##_r8_sk(                                                                      \
        const mma::x_t* x, const WT* w, const smlb_s_t* sc, const smlb_r_t* rs, mma::y_t* y,      \
        float* p, u32* c, u32 m, u32 n, u32 k, u32 ks, u32 hr, u32 f) {                           \
        BODY<false, 1u, true>(x, w, nullptr, sc, rs, y, p, c, m, n, k, ks, hr, f);                \
    }                                                                                             \
    SMLB_GLOBAL PFX##_r16_sk(                                                                     \
        const mma::x_t* x, const WT* w, const smlb_s_t* sc, const smlb_r_t* rs, mma::y_t* y,      \
        float* p, u32* c, u32 m, u32 n, u32 k, u32 ks, u32 hr, u32 f) {                           \
        BODY<false, 2u, true>(x, w, nullptr, sc, rs, y, p, c, m, n, k, ks, hr, f);                \
    }

SMLB_SW_PAIR(smlb_swiglu_mxfp8, u8, smlb_mx_body)
SMLB_SW_PAIR(smlb_swiglu_bf16, u16, smlb_bf_body)
SMLB_DN_PAIR(smlb_down_mxfp8, u8, smlb_mx_body)
SMLB_DN_PAIR(smlb_down_bf16, u16, smlb_bf_body)

#endif
