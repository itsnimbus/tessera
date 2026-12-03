#include <tessera/1/core>
#include <tessera/1/trellis>
#include <tessera/1/matmul>
using namespace tessera;
#if defined(TESSERA_CUDA)

#if !defined(DTR_FORCE_FP16) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define DTR_MX8 1
constexpr u32 DTR_TILE = trellis::MX8_TILE;
#else
#define DTR_MX8 0
constexpr u32 DTR_TILE = 512u;
#endif
constexpr u32 DTR_STRIDE = 8u * DTR_TILE;

#ifndef SR2_DEC_T1_BLK
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
#define SR2_DEC_T1_BLK 4
#else
#define SR2_DEC_T1_BLK 5
#endif
#endif
#ifndef SR2_DEC_DN_T1_BLK
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define SR2_DEC_DN_T1_BLK 6
#else
#define SR2_DEC_DN_T1_BLK SR2_DEC_T1_BLK
#endif
#endif
#ifndef SR2_DEC_T2_BLK
#define SR2_DEC_T2_BLK 2
#endif
#ifndef SR2_DEC_T4_BLK
#define SR2_DEC_T4_BLK 2
#endif
#ifndef SR2_PRE_T4_BLK
#define SR2_PRE_T4_BLK (DTR_MX8 ? 3 : 2)
#endif
#ifndef SR2_PRE_T8_BLK
#define SR2_PRE_T8_BLK (DTR_MX8 ? 3 : 2)
#endif
#ifndef SR2_PRE_T16_BLK
#define SR2_PRE_T16_BLK (DTR_MX8 ? 2 : 1)
#endif
static __device__ __forceinline__ const u8* sr2_mat(const u8* w) { return (trellis::word(w, 8u) & trellis::PAGED) ? (w + *reinterpret_cast<const u64*>(w + trellis::TABLE)) : (w + trellis::HEAD); }
static __device__ __forceinline__ void sr2_relu2_4(float v[4]) {
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) {
        float x = v[i];
#if defined(SR2_RELU_BF16) && SR2_RELU_BF16
        x = prim::round_bf16(x);
#endif
        float r = fmaxf(x, 0.0f), sq = r * r;
#if defined(SR2_SQ_BF16) && SR2_SQ_BF16
        sq = prim::round_bf16(sq);
#endif
        v[i] = sq;
    }
}
#if DTR_MX8
static __device__ __forceinline__ void sr2_store_bfrag_mx8(u32* tile, u32 row, u32 lane, const float v[4]) {
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
    for (u32 off = 4u; off > 0u; off >>= 1u) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off, 8));
    float inv;
    u32 sb = trellis::mx_scale(amax, inv);
    u16 q0 = trellis::f2_e4m3x2(v[0] * inv, v[1] * inv), q1 = trellis::f2_e4m3x2(v[2] * inv, v[3] * inv);
    u32 q01 = u32(q0) | (u32(q1) << 16u), peer = __shfl_xor_sync(0xFFFFFFFFu, q01, 2u, 8);
    u32 ks32 = lane >> 3u, sub = lane & 7u;
    if (((sub >> 1u) & 1u) == 0u) {
        u32 reg = sub >> 2u, t0 = (sub & 1u) << 1u, base = (ks32 * 32u + row * 4u + t0) * 2u + reg;
        tile[base] = u32(q0) | ((peer & 0xFFFFu) << 16u);
        tile[base + 2u] = u32(q1) | (peer & 0xFFFF0000u);
    }
    if (sub == 0u) reinterpret_cast<u8*>(tile + 256u)[ks32 * 8u + row] = u8(sb);
}
#endif
static __device__ __forceinline__ void sr2_put_bfrag(u32* tile, u32 row, u32 lane, bool ok, const float v[4]) {
    float p[4] = {ok ? v[0] : 0.0f, ok ? v[1] : 0.0f, ok ? v[2] : 0.0f, ok ? v[3] : 0.0f};
#if DTR_MX8
    sr2_store_bfrag_mx8(tile, row, lane, p);
#else
    trellis::store_bfrag(tile, row, lane, p);
#endif
}
// Decode kernels (M < prefill_min_rows).
#if !defined(SR2_ONLY_KIND) || SR2_ONLY_KIND == 1
union alignas(16) sr2_dec_dn_t1_smem {
    struct { u32 btab[2048]; } k;
    float out[8][128];
};
template <u32 NT, bool PREROT>
struct sr2_dec_smem_t { using type = trellis::stage_smem<float[32][128]>; };
template <>
struct sr2_dec_smem_t<1u, true> { using type = sr2_dec_dn_t1_smem; };
template <u32 NT, bool PREROT>
using sr2_dec_smem = typename sr2_dec_smem_t<NT, PREROT>::type;
static __device__ __forceinline__ u64 sr2_dec_evict_pol() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u64 pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}
static __device__ __forceinline__ u32 sr2_dec_ld_evict(const u8* p, u64 pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 out;
    asm("ld.global.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(out) : "l"(p), "l"(pol));
    return out;
#else
    (void)pol;
    return trellis::ld_nc_u32(p);
#endif
}
static __device__ __forceinline__ void sr2_dec_decode_k4_mul1(u32 raw, u32 prev_lane, u32 fa[4]) {
    u32 a = __shfl_sync(0xFFFFFFFFu, raw, prev_lane);
    fa[1] = trellis::decode_pair<trellis::BOOK_MUL1>((raw >> 12u) & 0xFFFFu, trellis::prmt(raw, 0u, 0x4421u));
    fa[3] = trellis::decode_pair<trellis::BOOK_MUL1>((raw >> 4u) & 0xFFFFu, raw & 0xFFFFu);
    u32 hi = trellis::shf_l(raw, a, 20u);
    fa[0] = trellis::decode_pair<trellis::BOOK_MUL1>(hi >> 16u, (hi >> 12u) & 0xFFFFu);
    fa[2] = trellis::decode_pair<trellis::BOOK_MUL1>(trellis::prmt(hi, 0u, 0x4421u), raw >> 16u);
}
static __device__ __forceinline__ void sr2_stage_turned(const trellis::x_t* xp, const float (&sc)[4], u32* tab, u32 row, u32 lane) { float v[4]; trellis::load_x4(xp, v); v[0] *= sc[0]; v[1] *= sc[1]; v[2] *= sc[2]; v[3] *= sc[3]; trellis::wht128(v, trellis::INV_SQRT128); trellis::store_bfrag(tab, row, lane, v); }
static __device__ __forceinline__ void sr2_stage_prerot(const u32* xp, u32* tab, u32 row, u32 lane) { uint2 h = *reinterpret_cast<const uint2*>(xp); u32 ks = lane >> 2u, q = lane & 3u; u32* p = tab + ((ks * 32u + row * 4u + ((q & 1u) << 1u)) * 2u + (q >> 1u)); p[0] = h.x; p[2] = h.y; }
template <u32 NT, bool PREROT>
static __device__ __forceinline__ void sr2_dec_mma(const void* x_raw, const u8* w, const float* suh, u32 ib0, u32 blk_per, u32 ob, u32 n, u32 k, u32 r0, u32 nr, sr2_dec_smem<NT, PREROT>& sm, float acc[NT][4]) {
    constexpr u32 K2 = 8u, TB = 16u * K2, CHUNK = 4u / NT; u32 tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u;
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) acc[ti][0] = acc[ti][1] = acc[ti][2] = acc[ti][3] = 0.0f;
    if (blk_per == 0u) return;
    bool input_side = (*reinterpret_cast<const u32*>(w + 8u) & trellis::SIDE_MASK) == trellis::INPUT_SIDE;
    u64 local = input_side ? (u64(ib0) * (n >> 1u) + u64(ob) * 64u) : (u64(ob) * (k >> 1u) + u64(ib0) * 64u);
    u64 sG = (input_side ? u64(n >> 1u) : 64ull) * u64(TB);
    if constexpr (PREROT && NT == 1u) {
        const u32* xu = reinterpret_cast<const u32*>(x_raw);
        const u8* wg = sr2_mat(w) + local * TB + (j << 7u) + (lane << 2u);
        u32 prev_lane = (lane - 1u) & 31u;
        u64 pol = sr2_dec_evict_pol();
        u32 raw[8];
#pragma unroll
        for (u32 u = 0u; u < 8u; u++) raw[u] = sr2_dec_ld_evict(wg + u * 1024u, pol);
        for (u32 c0 = 0u; c0 < blk_per; c0 += 4u) {
            u32 nb = min(4u, blk_per - c0); if (c0 > 0u) prim::block_sync();
            u32 wpb = (nb <= 2u) ? (8u / nb) : 2u, b = j / wpb, r_base = j - b * wpb;
            if (b < nb && r_base < nr) {
                u32 ib = ib0 + c0 + b, col2 = (ib << 6u) + (lane << 1u);
                for (u32 r = r_base; r < nr; r += wpb) sr2_stage_prerot(xu + u64(r0 + r) * (k >> 1u) + col2, sm.k.btab + b * 512u, r & 7u, lane);
            }
            prim::block_sync();
            const u32* xb = sm.k.btab + (lane << 1u);
            for (u32 g = 0u; g < nb; g++) {
                bool has_nxt = (c0 + g + 1u) < blk_per;
                if (has_nxt) wg += sG;
#pragma unroll
                for (u32 u = 0u; u < 8u; u++) {
                    u32 fa[4];
                    sr2_dec_decode_k4_mul1(raw[u], prev_lane, fa);
                    if (has_nxt) raw[u] = sr2_dec_ld_evict(wg + u * 1024u, pol);
                    uint2 b2 = *reinterpret_cast<const uint2*>(xb + u * 64u);
                    u32 fb[2] = {b2.x, b2.y};
                    trellis::mma_m16n8k16(acc[0], fa, fb);
                }
                xb += 512u;
            }
        }
    } else {
        const u8* gb = sr2_mat(w) + local * TB; bool aligned = (reinterpret_cast<u64>(gb) & 15ull) == 0ull;
        u32 nw[8]; trellis::blk_load_k2<K2, true>(gb, tid, aligned, nw); trellis::word_map wm = trellis::map_word<4u>(lane);
        for (u32 c0 = 0u; c0 < blk_per; c0 += CHUNK) {
            u32 nb = min(CHUNK, blk_per - c0); if (c0 > 0u) prim::block_sync();
            u32 wpb = (nb <= 2u) ? (8u / nb) : 2u, b = j / wpb, r_base = j - b * wpb;
            if (b < nb && r_base < nr) { u32 ib = ib0 + c0 + b;
                if constexpr (PREROT) { const u32* xu = reinterpret_cast<const u32*>(x_raw); u32 col2 = (ib << 6u) + (lane << 1u); for (u32 r = r_base; r < nr; r += wpb) sr2_stage_prerot(xu + u64(r0 + r) * (k >> 1u) + col2, sm.k.btab + ((NT == 1u ? 0u : (r >> 3u) * nb) + b) * 512u, r & 7u, lane); }
                else { const trellis::x_t* xi = reinterpret_cast<const trellis::x_t*>(x_raw); u32 col = (ib << 7u) + (lane << 2u); float sc[4]; trellis::load4(suh + col, sc); for (u32 r = r_base; r < nr; r += wpb) sr2_stage_turned(xi + u64(r0 + r) * k + col, sc, sm.k.btab + ((NT == 1u ? 0u : (r >> 3u) * nb) + b) * 512u, r & 7u, lane); }
            }
            trellis::blk_stream<4u, trellis::BOOK_MUL1, NT, true>(gb, sG, c0, nb, blk_per, tid, j, lane, aligned, wm, nw, sm.k.wtiles, sm.k.btab + (lane << 1u), nb * 512u, acc);
        }
    }
}
template <bool RELU2, bool ROT_OUT>
static __device__ __forceinline__ void sr2_dec_emit(float v[4], const float* svh, const float* suh_dn, trellis::y_t* out, u32 r, u32 ob, u32 n, u32 lane) {
    u32 base = (ob << 7u) + (lane << 2u);
    trellis::wht128(v, trellis::INV_SQRT128);
    { float sv[4]; trellis::load4(svh + base, sv); v[0] *= sv[0]; v[1] *= sv[1]; v[2] *= sv[2]; v[3] *= sv[3]; }
    if constexpr (RELU2) sr2_relu2_4(v);
    if constexpr (ROT_OUT) {
        { float su_dn[4]; trellis::load4(suh_dn + base, su_dn); v[0] *= su_dn[0]; v[1] *= su_dn[1]; v[2] *= su_dn[2]; v[3] *= su_dn[3]; }
        trellis::wht128(v, trellis::INV_SQRT128);
        *reinterpret_cast<uint2*>(reinterpret_cast<u32*>(out) + u64(r) * (n >> 1u) + (ob << 6u) + (lane << 1u)) = make_uint2(trellis::f32x2_to_f16x2(v[0], v[1]), trellis::f32x2_to_f16x2(v[2], v[3]));
    } else trellis::store_y4(out + u64(r) * n + base, make_float4(v[0], v[1], v[2], v[3]));
}
template <u32 NT, bool PREROT, bool SPLIT, bool RELU2, bool ROT_OUT>
static __device__ __forceinline__ void sr2_dec_body(const void* x, const u8* w, const float* suh, const float* svh, const float* suh_dn, trellis::y_t* out, float* part, u32* cnt, u32 m, u32 n, u32 k, u32 ks, sr2_dec_smem<NT, PREROT>& sm) {
    u32 nblk = n >> 7u, ob = blockIdx.x % nblk, p = blockIdx.x / nblk, r0 = blockIdx.y * (8u * NT); if (ob >= nblk || p >= ks || r0 >= m) return;
    u32 nr = min(8u * NT, m - r0), tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u, ibs = k >> 7u, ib0 = (ibs * p) / ks, blk_per = (ibs * (p + 1u)) / ks - ib0;
    float acc[NT][4]; sr2_dec_mma<NT, PREROT>(x, w, suh, ib0, blk_per, ob, n, k, r0, nr, sm, acc);
    u32 col = (j << 4u) + (lane >> 2u), c = lane & 3u; prim::block_sync();
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) { u32 lr = (ti << 3u) + (c << 1u); if (lr < nr) { sm.out[lr][col] = acc[ti][0]; sm.out[lr][col + 8u] = acc[ti][2]; } if (lr + 1u < nr) { sm.out[lr + 1u][col] = acc[ti][1]; sm.out[lr + 1u][col + 8u] = acc[ti][3]; } }
    prim::block_sync();
    if constexpr (SPLIT) {
        float* pp = part + (u64(ob) * ks + p) * m * 128u;
        if constexpr (NT == 1u) { if (j < nr) { float v[4]; trellis::load4(&sm.out[j][lane << 2u], v); *reinterpret_cast<float4*>(pp + u64(r0 + j) * 128u + (lane << 2u)) = make_float4(v[0], v[1], v[2], v[3]); } }
        else { for (u32 dr = j; dr < nr; dr += 8u) { float v[4]; trellis::load4(&sm.out[dr][lane << 2u], v); *reinterpret_cast<float4*>(pp + u64(r0 + dr) * 128u + (lane << 2u)) = make_float4(v[0], v[1], v[2], v[3]); } }
        __threadfence(); prim::block_sync(); u32 cidx = blockIdx.y * nblk + ob;
        if (tid == 0u) { u32 last = (prim::fetch_add_gpu(cnt + cidx, 1u) + 1u == ks) ? 1u : 0u; if (last) prim::store_relaxed_gpu(cnt + cidx, 0u); sm.k.btab[0] = last; }
        prim::block_sync(); if (!sm.k.btab[0]) return;
        u64 ob_base = u64(ob) * ks * m * 128u + (lane << 2u), p_stride = u64(m) * 128u;
        if constexpr (NT == 1u) { if (j < nr) { u32 r = r0 + j; const float* pb = part + ob_base + u64(r) * 128u; float v[4] = {}; for (u32 sp = 0u; sp < ks; sp++) { float4 pw = trellis::ld_cg_f4(pb + u64(sp) * p_stride); v[0] += pw.x; v[1] += pw.y; v[2] += pw.z; v[3] += pw.w; } sr2_dec_emit<RELU2, ROT_OUT>(v, svh, suh_dn, out, r, ob, n, lane); } }
        else { for (u32 dr = j; dr < nr; dr += 8u) { u32 r = r0 + dr; const float* pb = part + ob_base + u64(r) * 128u; float v[4] = {}; for (u32 sp = 0u; sp < ks; sp++) { float4 pw = trellis::ld_cg_f4(pb + u64(sp) * p_stride); v[0] += pw.x; v[1] += pw.y; v[2] += pw.z; v[3] += pw.w; } sr2_dec_emit<RELU2, ROT_OUT>(v, svh, suh_dn, out, r, ob, n, lane); } }
    } else if constexpr (NT == 1u) { if (j < nr) { float v[4]; trellis::load4(&sm.out[j][lane << 2u], v); sr2_dec_emit<RELU2, ROT_OUT>(v, svh, suh_dn, out, r0 + j, ob, n, lane); } }
    else { for (u32 r = j; r < nr; r += 8u) { float v[4]; trellis::load4(&sm.out[r][lane << 2u], v); sr2_dec_emit<RELU2, ROT_OUT>(v, svh, suh_dn, out, r0 + r, ob, n, lane); } }
}
#define SR2_DEC_DEF(NAME, NT, PREROT, SPLIT, RELU2, ROT_OUT, MIN_BLK) extern "C" __global__ __launch_bounds__(256, MIN_BLK) void NAME(const void* x, const u8* w, const float* suh, const float* svh, const float* suh_dn, trellis::y_t* out, u32 m, u32 n, u32 k, u32 ks, float* part, u32* cnt) { __shared__ sr2_dec_smem<NT, PREROT> sm; sr2_dec_body<NT, PREROT, SPLIT, RELU2, ROT_OUT>(x, w, suh, svh, suh_dn, out, part, cnt, m, n, k, ks, sm); }
#define SR2_DEC_PAIR(BASE, NT, PREROT, RELU2, ROT_OUT, BLK) SR2_DEC_DEF(BASE, NT, PREROT, false, RELU2, ROT_OUT, BLK) SR2_DEC_DEF(BASE##s, NT, PREROT, true, RELU2, ROT_OUT, BLK)
SR2_DEC_PAIR(dtr_sr2_up_mul1_t1, 1u, false, true, true, SR2_DEC_T1_BLK)
SR2_DEC_PAIR(dtr_sr2_up_mul1_t2, 2u, false, true, true, SR2_DEC_T2_BLK)
SR2_DEC_PAIR(dtr_sr2_up_mul1_t4, 4u, false, true, true, SR2_DEC_T4_BLK)
SR2_DEC_PAIR(dtr_sr2_r2_mul1_t1, 1u, false, true, false, SR2_DEC_T1_BLK)
SR2_DEC_PAIR(dtr_sr2_r2_mul1_t2, 2u, false, true, false, SR2_DEC_T2_BLK)
SR2_DEC_PAIR(dtr_sr2_r2_mul1_t4, 4u, false, true, false, SR2_DEC_T4_BLK)
SR2_DEC_PAIR(dtr_sr2_dn_mul1_t1, 1u, true, false, false, SR2_DEC_DN_T1_BLK)
SR2_DEC_PAIR(dtr_sr2_dn_mul1_t2, 2u, true, false, false, SR2_DEC_T2_BLK)
SR2_DEC_PAIR(dtr_sr2_dn_mul1_t4, 4u, true, false, false, SR2_DEC_T4_BLK)
#undef SR2_DEC_PAIR
#undef SR2_DEC_DEF
#endif

// Prefill kernels (M >= prefill_min_rows).
#if !defined(SR2_ONLY_KIND) || SR2_ONLY_KIND == 2
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
static __device__ __forceinline__ void sr2_store_y4_cs(float* p, float4 v) { asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory"); }
static __device__ __forceinline__ void sr2_store_y4_cs(u16* p, float4 v) { u32 lo = trellis::f32x2_to_bf16x2(v.x, v.y), hi = trellis::f32x2_to_bf16x2(v.z, v.w); asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};" :: "l"(p), "r"(lo), "r"(hi) : "memory"); }
#else
static __device__ __forceinline__ void sr2_store_y4_cs(trellis::y_t* p, float4 v) { trellis::store_y4(p, v); }
#endif
template <u32 ES, bool ROT_OUT> struct sr2_epi_smem { float out[ES * 8u][132]; u32 rot[ES * DTR_TILE]; };
template <u32 ES> struct sr2_epi_smem<ES, false> { float out[ES * 8u][132]; };
template <u32 NT, bool ROT_OUT> union alignas(16) sr2_pre_smem {
    static constexpr u32 BS = (NT <= 8u || DTR_MX8) ? 2u : 1u, ES = (NT == 16u && (DTR_MX8 || !ROT_OUT)) ? 8u : 4u;
    struct { u32 btab[BS][NT * DTR_TILE]; } k;
    sr2_epi_smem<ES, ROT_OUT> e;
};
static __device__ __forceinline__ u32 sr2_ld_nc_u32(const u8* p) { u32 out; asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(out) : "l"(p)); return out; }
static __device__ __forceinline__ void sr2_cp16_zfill(void* smem, const void* gmem, bool pred) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 dst = static_cast<u32>(__cvta_generic_to_shared(smem)), sz = pred ? 16u : 0u;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(gmem), "r"(sz));
#else
    matmul::cp16(smem, gmem, pred);
#endif
}
#if DTR_MX8
static __device__ __forceinline__ u32 sr2_h2x2_e4m3x4(u32 h0, u32 h1) {
    u32 r;
    asm("{.reg .b16 q0, q1; cvt.rn.satfinite.e4m3x2.f16x2 q0, %1; cvt.rn.satfinite.e4m3x2.f16x2 q1, %2; mov.b32 %0, {q0, q1};}" : "=r"(r) : "r"(h0), "r"(h1));
    return r;
}
static __device__ __forceinline__ void sr2_decode_k4_mul1_e4m3(u32 raw, u32 prev_lane, u32& r_lo, u32& r_hi) {
    u32 a = __shfl_sync(0xFFFFFFFFu, raw, prev_lane);
    u32 h45 = trellis::decode_pair_f16x2<trellis::BOOK_MUL1>((raw >> 12u) & 0xFFFFu, trellis::prmt(raw, 0u, 0x4421u));
    u32 h67 = trellis::decode_pair_f16x2<trellis::BOOK_MUL1>((raw >> 4u) & 0xFFFFu, raw & 0xFFFFu);
    r_hi = sr2_h2x2_e4m3x4(h45, h67);
    u32 hi = trellis::shf_l(raw, a, 20u);
    u32 h01 = trellis::decode_pair_f16x2<trellis::BOOK_MUL1>(hi >> 16u, (hi >> 12u) & 0xFFFFu);
    u32 h23 = trellis::decode_pair_f16x2<trellis::BOOK_MUL1>(trellis::prmt(hi, 0u, 0x4421u), raw >> 16u);
    r_lo = sr2_h2x2_e4m3x4(h01, h23);
}
template <u32 NT> static __device__ __forceinline__ void sr2_blk_mma_mx8(const u8*& wg, u64 sG, bool has_nxt, const u32* btab, u32 lane, u32 prev_lane, u32& raw0, u32& raw1, float acc[NT][4]) {
    u32 g = lane >> 2u;
#pragma unroll
    for (u32 p = 0u; p < 4u; p++) {
        u32 fa[4]; sr2_decode_k4_mul1_e4m3(raw0, prev_lane, fa[0], fa[1]); sr2_decode_k4_mul1_e4m3(raw1, prev_lane, fa[2], fa[3]);
        if (p < 3u) { raw0 = sr2_ld_nc_u32(wg + (p + 1u) * 2048u); raw1 = sr2_ld_nc_u32(wg + (p + 1u) * 2048u + 1024u); }
        else if (has_nxt) { wg += sG; raw0 = sr2_ld_nc_u32(wg); raw1 = sr2_ld_nc_u32(wg + 1024u); }
#pragma unroll
        for (u32 ti = 0u; ti < NT; ti++) {
            const u32* tile = btab + ti * trellis::MX8_TILE;
            uint2 b2 = *reinterpret_cast<const uint2*>(tile + p * 64u + (lane << 1u));
            u32 fb[2] = {b2.x, b2.y}, sb = reinterpret_cast<const u8*>(tile + 256u)[p * 8u + g];
            trellis::mma_mx8(acc[ti], fa, fb, 127u, sb);
        }
    }
}
#else
static __device__ __forceinline__ void sr2_decode_k4_mul1_f16(u32 raw, u32 prev_lane, u32 fa[4]) {
    u32 a = __shfl_sync(0xFFFFFFFFu, raw, prev_lane);
    fa[1] = trellis::decode_pair<trellis::BOOK_MUL1>((raw >> 12u) & 0xFFFFu, trellis::prmt(raw, 0u, 0x4421u));
    fa[3] = trellis::decode_pair<trellis::BOOK_MUL1>((raw >> 4u) & 0xFFFFu, raw & 0xFFFFu);
    u32 hi = trellis::shf_l(raw, a, 20u);
    fa[0] = trellis::decode_pair<trellis::BOOK_MUL1>(hi >> 16u, (hi >> 12u) & 0xFFFFu);
    fa[2] = trellis::decode_pair<trellis::BOOK_MUL1>(trellis::prmt(hi, 0u, 0x4421u), raw >> 16u);
}
template <u32 NT> static __device__ __forceinline__ void sr2_blk_mma_f16(const u8*& wg, u64 sG, bool has_nxt, const u32* btab, u32 lane, u32 prev_lane, u32& raw, float acc[NT][4]) {
    const u32* xb = btab + (lane << 1u);
#pragma unroll
    for (u32 u = 0u; u < 8u; u++) {
        u32 fa[4]; sr2_decode_k4_mul1_f16(raw, prev_lane, fa);
        if (u < 7u) raw = sr2_ld_nc_u32(wg + (u + 1u) * 1024u);
        else if (has_nxt) { wg += sG; raw = sr2_ld_nc_u32(wg); }
#pragma unroll
        for (u32 ti = 0u; ti < NT; ti++) {
            uint2 b2 = *reinterpret_cast<const uint2*>(xb + ti * 512u + u * 64u);
            u32 fb[2] = {b2.x, b2.y}; trellis::mma_m16n8k16(acc[ti], fa, fb);
        }
    }
}
#endif
template <u32 NT> static __device__ __forceinline__ void sr2_load_x_sub(u32* dst, const u32* src, u32 n_v4, u32 tid) {
    constexpr u32 SUB_V4 = (NT < 8u ? NT : 8u) * (DTR_TILE >> 2u), ITERS = (SUB_V4 + 255u) / 256u;
#pragma unroll
    for (u32 k = 0u; k < ITERS; k++) { u32 i = k * 256u + tid; if (i < SUB_V4) sr2_cp16_zfill(dst + (i << 2u), src + (i << 2u), i < n_v4); }
}
template <u32 NT> static __device__ __forceinline__ void sr2_load_x_ptr(u32* dst, const u32* x0, const u32* x1, u32 nv0, u32 nv1, u32 tid) {
    sr2_load_x_sub<NT>(dst, x0, nv0, tid);
    if constexpr (NT == 16u) sr2_load_x_sub<NT>(dst + DTR_STRIDE, x1, nv1, tid);
}
template <u32 NT, bool RELU2, bool ROT_OUT> static __device__ __forceinline__ void sr2_pre_body(const float* xpre_f, const u8* w, const float* svh, const float* suh_dn, trellis::y_t* out, u32 m, u32 n, u32 k, sr2_pre_smem<NT, ROT_OUT>& sm) {
    constexpr u32 TB = 128u, BS = sr2_pre_smem<NT, ROT_OUT>::BS, E_STEP = sr2_pre_smem<NT, ROT_OUT>::ES;
    u32 blk_total = k >> 7u, nblk = n >> 7u, mb = (m + 8u * NT - 1u) / (8u * NT); if (blockIdx.x >= nblk || blockIdx.y >= mb) return;
    u32 ob, rblk; matmul::swizzle(nblk, mb, blockIdx.x, blockIdx.y, ob, rblk, (nblk > 16u) ? 8u : 16u); u32 r0 = rblk * (8u * NT); if (r0 >= m) return;
    u32 nr = min(8u * NT, m - r0), active_ti = (nr + 7u) >> 3u, tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u, prev_lane = (lane - 1u) & 31u;
    const u32* xpre = reinterpret_cast<const u32*>(xpre_f); bool input_side = (*reinterpret_cast<const u32*>(w + 8u) & trellis::SIDE_MASK) == trellis::INPUT_SIDE;
    u64 sG = (input_side ? u64(n >> 1u) : 64ull) * u64(TB); const u8* wg = trellis::tile_ptr_k2<8u>(w, k, n, 0u, 0u, ob, input_side) + (j << 7u) + (lane << 2u);
    const u32* x0 = (NT < 8u) ? (xpre + u64(r0 >> 6u) * blk_total * DTR_STRIDE + ((r0 >> 3u) & 7u) * DTR_TILE) : (xpre + u64(rblk * (NT / 8u)) * blk_total * DTR_STRIDE);
    const u32* x1 = (NT == 16u && active_ti > 8u) ? (x0 + u64(blk_total) * DTR_STRIDE) : x0;
    u32 nv0 = ((NT == 16u && active_ti > 8u) ? 8u : active_ti) * (DTR_TILE >> 2u), nv1 = (NT == 16u && active_ti > 8u) ? ((active_ti - 8u) * (DTR_TILE >> 2u)) : 0u;
    float acc[NT][4];
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) acc[ti][0] = acc[ti][1] = acc[ti][2] = acc[ti][3] = 0.0f;
    if constexpr (BS == 2u) {
        sr2_load_x_ptr<NT>(sm.k.btab[0], x0, x1, nv0, nv1, tid); matmul::cp_commit();
#if DTR_MX8
        u32 raw0 = sr2_ld_nc_u32(wg), raw1 = sr2_ld_nc_u32(wg + 1024u);
#else
        u32 raw = sr2_ld_nc_u32(wg);
#endif
        for (u32 c0 = 0u; c0 < blk_total; c0++) {
            u32 bst = c0 & 1u; bool has_nxt = (c0 + 1u < blk_total);
            matmul::cp_wait0(); prim::block_sync();
            if (has_nxt) { x0 += DTR_STRIDE; if constexpr (NT == 16u) x1 += DTR_STRIDE; sr2_load_x_ptr<NT>(sm.k.btab[bst ^ 1u], x0, x1, nv0, nv1, tid); matmul::cp_commit(); }
#if DTR_MX8
            sr2_blk_mma_mx8<NT>(wg, sG, has_nxt, sm.k.btab[bst], lane, prev_lane, raw0, raw1, acc);
#else
            sr2_blk_mma_f16<NT>(wg, sG, has_nxt, sm.k.btab[bst], lane, prev_lane, raw, acc);
#endif
        }
    } else {
#if DTR_MX8
        u32 raw0 = sr2_ld_nc_u32(wg), raw1 = sr2_ld_nc_u32(wg + 1024u);
#else
        u32 raw = sr2_ld_nc_u32(wg);
#endif
        for (u32 c0 = 0u; c0 < blk_total; c0++) {
            bool has_nxt = (c0 + 1u < blk_total);
            sr2_load_x_ptr<NT>(sm.k.btab[0], x0, x1, nv0, nv1, tid); matmul::cp_commit(); matmul::cp_wait0(); prim::block_sync();
#if DTR_MX8
            sr2_blk_mma_mx8<NT>(wg, sG, has_nxt, sm.k.btab[0], lane, prev_lane, raw0, raw1, acc);
#else
            sr2_blk_mma_f16<NT>(wg, sG, has_nxt, sm.k.btab[0], lane, prev_lane, raw, acc);
#endif
            if (has_nxt) { x0 += DTR_STRIDE; if constexpr (NT == 16u) x1 += DTR_STRIDE; prim::block_sync(); }
        }
    }
    u32 col = (j << 4u) + (lane >> 2u), rc = (lane & 3u) << 1u, base = (ob << 7u) + (lane << 2u);
#pragma unroll
    for (u32 h = 0u; h < NT; h += E_STEP) {
        if (h >= active_ti) break;
        prim::block_sync();
#pragma unroll
        for (u32 ti = 0u; ti < E_STEP; ti++) { u32 r = ((h + ti) << 3u) + rc, lr = (ti << 3u) + rc; if (r < nr) { sm.e.out[lr][col] = acc[h + ti][0]; sm.e.out[lr][col + 8u] = acc[h + ti][2]; } if (r + 1u < nr) { sm.e.out[lr + 1u][col] = acc[h + ti][1]; sm.e.out[lr + 1u][col + 8u] = acc[h + ti][3]; } }
        prim::block_sync(); u32 n_ti = min(E_STEP, active_ti - h);
        if constexpr (ROT_OUT) {
#pragma unroll 1
            for (u32 ti = 0u; ti < n_ti; ti++) {
                u32 r = ((h + ti) << 3u) + j; float v[4] = {};
                if (r < nr) { float sv[4], su_dn[4]; trellis::load4(svh + base, sv); trellis::load4(suh_dn + base, su_dn); trellis::load4(&sm.e.out[(ti << 3u) + j][lane << 2u], v); trellis::wht128(v, trellis::INV_SQRT128); v[0] *= sv[0]; v[1] *= sv[1]; v[2] *= sv[2]; v[3] *= sv[3]; if constexpr (RELU2) sr2_relu2_4(v); v[0] *= su_dn[0]; v[1] *= su_dn[1]; v[2] *= su_dn[2]; v[3] *= su_dn[3]; trellis::wht128(v, trellis::INV_SQRT128); }
                sr2_put_bfrag(sm.e.rot + ti * DTR_TILE, j, lane, r < nr, v);
            }
            prim::block_sync(); u32 rt = (r0 >> 6u) + (h >> 3u), n_v4 = n_ti * (DTR_TILE >> 2u), sub_ti = ((r0 >> 3u) & 7u) + (h & 7u); uint4* dst = reinterpret_cast<uint4*>(reinterpret_cast<u32*>(out) + (u64(rt) * nblk + ob) * DTR_STRIDE + sub_ti * DTR_TILE); const uint4* src = reinterpret_cast<const uint4*>(sm.e.rot); for (u32 i = tid; i < n_v4; i += 256u) dst[i] = src[i];
        } else {
            float sv[4]; trellis::load4(svh + base, sv);
#pragma unroll 1
            for (u32 ti = 0u; ti < n_ti; ti++) {
                u32 r = ((h + ti) << 3u) + j;
                if (r < nr) { float v[4]; trellis::load4(&sm.e.out[(ti << 3u) + j][lane << 2u], v); trellis::wht128(v, trellis::INV_SQRT128); v[0] *= sv[0]; v[1] *= sv[1]; v[2] *= sv[2]; v[3] *= sv[3]; if constexpr (RELU2) sr2_relu2_4(v); sr2_store_y4_cs(out + u64(r0 + r) * n + base, make_float4(v[0], v[1], v[2], v[3])); }
            }
        }
    }
}
#define SR2_PRE_DEF(NAME, NT, RELU2, ROT_OUT, MIN_BLK) extern "C" __global__ __launch_bounds__(256, MIN_BLK) void NAME(const float* xpre, const u8* w, const float* svh, const float* suh_dn, trellis::y_t* out, u32 m, u32 n, u32 k) { __shared__ sr2_pre_smem<NT, ROT_OUT> sm; sr2_pre_body<NT, RELU2, ROT_OUT>(xpre, w, svh, suh_dn, out, m, n, k, sm); }
#define SR2_PRE_SET(BASE, NT, BLK) SR2_PRE_DEF(BASE, NT, false, false, BLK) SR2_PRE_DEF(BASE##r, NT, true, true, BLK) SR2_PRE_DEF(BASE##u, NT, true, false, BLK)
#if !defined(SR2_ONLY_NT) || SR2_ONLY_NT == 4
SR2_PRE_SET(dtr_sr2_pre_mul1_t4, 4u, SR2_PRE_T4_BLK)
#endif
#if !defined(SR2_ONLY_NT) || SR2_ONLY_NT == 8
SR2_PRE_SET(dtr_sr2_pre_mul1_t8, 8u, SR2_PRE_T8_BLK)
#endif
#if !defined(SR2_ONLY_NT) || SR2_ONLY_NT == 16
SR2_PRE_SET(dtr_sr2_pre_mul1_t16, 16u, SR2_PRE_T16_BLK)
#endif
#undef SR2_PRE_SET
#undef SR2_PRE_DEF
#endif
#endif
