// RDNA 3/3.5 HIP fused picked trellis gate, up and SwiGLU.

#include "moe.cuh"

using namespace tessera;

#if defined(TESSERA_HIP)

namespace {

// Gate output WHT128, `sv`, then SiLU or softcapped SiLU.
TESSERA_FN void rocm_glu_gate(float v[4], const float sv[4], u32 gpost, float gcap) {
    trellis::wht128(v, trellis::INV_SQRT128);
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) {
        float g = v[i] * sv[i];
        if (gpost == 4u) {
            float half = (gcap * tanhf(g * (1.0f / gcap))) * 0.5f;
            v[i] = half + half * tanhf(0.5f * g);
        } else {
            v[i] = g / (1.0f + expf(-g));
        }
    }
}

// Up output WHT128, `sv`, softcap, times gate, then store.
TESSERA_FN void rocm_glu_put(float vu[4], const float vg[4], const float sv[4], u32 upost,
                             float ucap, float* out, u32 n, u32 row, u32 base) {
    trellis::wht128(vu, trellis::INV_SQRT128);
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) {
        float u = vu[i] * sv[i];
        vu[i] = vg[i] * ((upost == 3u) ? ucap * tanhf(u * (1.0f / ucap)) : u);
    }
    *reinterpret_cast<float4*>(out + u64(row) * n + base) = make_float4(vu[0], vu[1], vu[2], vu[3]);
}

// Staged row epilogue: keep the gate, or store the product.
TESSERA_FN void rocm_glu_row(const float* staged, const float* sv_e, float vg[4], u32 pass,
                             u32 gpost, float gcap, u32 upost, float ucap, float* out, u32 n,
                             u32 row, u32 base) {
    float v[4], sv[4];
    trellis::load4(staged + ((threadIdx.x & 31u) << 2u), v);
    trellis::load4(sv_e + base, sv);
    if (pass == 0u) {
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) vg[i] = v[i];
        rocm_glu_gate(vg, sv, gpost, gcap);
    } else {
        rocm_glu_put(v, vg, sv, upost, ucap, out, n, row, base);
    }
}

// Operands of one expert matrix.
struct rocm_glu_side {
    const u8* w;
    const u8* mat;
    const float* su;
    const float* sv;
    u32 ek;
};

// Gate and up operands of one expert.
struct rocm_glu_pair {
    rocm_glu_side gate, up;

    // Picks a side without a dynamic array index.
    TESSERA_FN const rocm_glu_side& at(u32 pass) const { return pass == 0u ? gate : up; }
};

// Resolves the up matrix of local expert `e`.
TESSERA_FN void rocm_glu_up(rocm_glu_pair& g, const u8* wu, const float* suu, const float* svu,
                            u32 n, u32 k, u32 bits, u32 e, u32 ob, u32 split) {
    if (bits != 0u && threadIdx.x == 0u && ob == 0u && split == 0u) trellis::note_hit(wu, e);
    g.up.w = wu;
    g.up.mat = rocm_picked_mat(wu, n, k, bits, e, g.up.ek);
    g.up.su = suu;
    g.up.sv = svu;
}

template <u32 R>
TESSERA_FN void rocm_glu_acc(
    rocm_ptr_smem<R>& sm, const u32* row_ids, const float* x, const u8* w, const u8* mat,
    const float* sur, u32 n, u32 k, u32 repeat, u32 ob, u32 nr, u32 ks, u32 split, u32 ek,
    float (&acc0)[R], float (&acc1)[R]) {
    ROCM_BY_WIDTH(ek, rocm_ptr_acc, trellis::BOOK_PMCGX, true, sm, row_ids, x, w, mat, sur, n, k, repeat, ob, nr, ks, split, acc0, acc1)
}

// Up to R decode rows: gate pass, then up pass.
template <u32 R>
TESSERA_FN void rocm_glu_dec(rocm_ptr_smem<R>& sm, const u32* row_ids, const float* x,
                             const rocm_glu_pair& g, float* out, u32 rows, u32 n, u32 k,
                             u32 repeat, u32 gpost, float gcap, u32 upost, float ucap, u32 e,
                             u32 ob, u32 nr, u32 ks, u32 split) {
    u32 j = threadIdx.x >> 5u, lane = threadIdx.x & 31u, base = (ob << 7u) + (lane << 2u);
    float vg[4];
#pragma unroll
    for (u32 pass = 0u; pass < 2u; pass++) {
        const rocm_glu_side& side = g.at(pass);
        float acc0[R], acc1[R];
        rocm_glu_acc<R>(sm, row_ids, x, side.w, side.mat, side.su + u64(e) * k, n, k, repeat, ob,
                        nr, ks, split, side.ek, acc0, acc1);
        if (ks > 1u) {
            float* part = out + u64(pass) * ks * rows * n;
            rocm_ptr_part<R>(part, row_ids, rows, n, ob, split, nr, acc0, acc1);
        } else {
            rocm_ptr_stage<R>(sm, nr, acc0, acc1);
            if (j < nr) {
                rocm_glu_row(sm.out[j], side.sv + u64(e) * n, vg, pass, gpost, gcap, upost, ucap,
                             out, n, rocm_ptr_row<R>(row_ids, j), base);
            }
        }
        prim::block_sync();
    }
}

template <u32 NT>
TESSERA_FN void rocm_glu_pf_acc(
    rocm_pf_smem<NT>& sm, const u16* pre, const u8* w, const u8* mat, u32 n, u32 k, u32 ob,
    u32 st, u32 total_sub, u32 nr, u32 ek, trellis::v8f (&acc)[NT]) {
    if (ek == 2u) rocm_pf_acc<2u, trellis::BOOK_PMCGX, NT>(sm, pre, w, mat, n, k, ob, st, total_sub, nr, acc);
    else if (ek == 3u) rocm_pf_acc<3u, trellis::BOOK_PMCGX, NT>(sm, pre, w, mat, n, k, ob, st, total_sub, nr, acc);
    else rocm_pf_acc<4u, trellis::BOOK_PMCGX, NT>(sm, pre, w, mat, n, k, ob, st, total_sub, nr, acc);
}

// Grouped WMMA prefill: gate pass, then up pass.
template <u32 NT>
TESSERA_FN void rocm_glu_pf(const u16* pre_g, const u16* pre_u, const u8* wg, const u8* wu,
                            const u32* meta, const float* svg, const float* svu, float* out,
                            u32 rows, u32 n, u32 k, u32 count, u32 gbits, u32 ubits, u32 gpost,
                            float gcap, u32 upost, float ucap) {
    constexpr u32 RP = 2u * NT;
    __shared__ rocm_pf_smem<NT> sm;
    __shared__ u32 row_ids[16u * NT];
    rocm_glu_pair g;
    u32 ob, split, e, nr, st;
    if (!rocm_pf_start<16u * NT>(wg, meta, out, rows, n, k, count, gbits, 1u, row_ids, ob, split, e,
                                 g.gate.ek, nr, st, g.gate.mat)) {
        return;
    }
    g.gate.w = wg;
    g.gate.sv = svg;
    rocm_glu_up(g, wu, nullptr, svu, n, k, ubits, e, ob, split);
    u32 j = threadIdx.x >> 5u, lane = threadIdx.x & 31u, base = (ob << 7u) + (lane << 2u);
    float vg[RP][4];
#pragma clang loop unroll(disable)
    for (u32 pass = 0u; pass < 2u; pass++) {
        const rocm_glu_side& side = g.at(pass);
        trellis::v8f acc[NT];
        rocm_glu_pf_acc<NT>(sm, pass == 0u ? pre_g : pre_u, side.w, side.mat, n, k, ob, st,
                            meta[1], nr, side.ek, acc);
        rocm_pf_stage<NT>(sm, acc, 0u);
#pragma unroll
        for (u32 ri = 0u; ri < RP; ri++) {
            u32 r = ri * 8u + j;
            if (r < nr) {
                rocm_glu_row(sm.out[r], side.sv + u64(e) * n, vg[ri], pass, gpost, gcap, upost,
                             ucap, out, n, row_ids[r], base);
            }
        }
        prim::block_sync();
    }
}

}  // namespace

#define ROCM_GLU_THREADS 256
#define ROCM_GLU_RED_THREADS 32
#ifdef ROCM_GLU_WAVES
#define ROCM_GLU_BOUNDS \
    __launch_bounds__(ROCM_GLU_THREADS) __attribute__((amdgpu_waves_per_eu(ROCM_GLU_WAVES, 16)))
#else
#define ROCM_GLU_BOUNDS __launch_bounds__(ROCM_GLU_THREADS)
#endif
#ifdef ROCM_GLU_RED_WAVES
#define ROCM_GLU_RED_BOUNDS                                                                  \
    __launch_bounds__(ROCM_GLU_RED_THREADS)                                                  \
        __attribute__((amdgpu_waves_per_eu(ROCM_GLU_RED_WAVES, 16)))
#else
#define ROCM_GLU_RED_BOUNDS __launch_bounds__(ROCM_GLU_RED_THREADS)
#endif

// Rotated PMCGX gate, up and SwiGLU, one row per tile.
extern "C" __global__ ROCM_GLU_BOUNDS void rocm_pick_glu_pmcgxt(
    const float* x, const u8* wg, const u8* wu, const u32* ids, const float* sug, const float* svg,
    const float* suu, const float* svu, float* out, u32 rows, u32 n, u32 k, u32 count, u32 repeat,
    u32 first, u32 gbits, u32 ubits, u32 gpost, float gcap, u32 upost, float ucap, u32 ks) {
    __shared__ rocm_ptr_smem<1u> sm;
    rocm_glu_pair g;
    u32 ob, split, r, e;
    if (!rocm_pick_start(wg, ids, out, rows, n, k, count, first, gbits, ks, ob, split, r, e,
                         g.gate.ek, g.gate.mat)) {
        return;
    }
    g.gate.w = wg;
    g.gate.su = sug;
    g.gate.sv = svg;
    rocm_glu_up(g, wu, suu, svu, n, k, ubits, e - first, ob, split);
    rocm_glu_dec<1u>(sm, nullptr, x, g, out, rows, n, k, repeat, gpost, gcap, upost, ucap, e, ob,
                     1u, ks, split);
}

// Rotated PMCGX gate, up and SwiGLU on eight grouped rows.
extern "C" __global__ ROCM_GLU_BOUNDS void rocm_pick_glu_grpt(
    const float* x, const u8* wg, const u8* wu, const u32* meta, const float* sug, const float* svg,
    const float* suu, const float* svu, float* out, u32 rows, u32 n, u32 k, u32 count, u32 repeat,
    u32, u32 gbits, u32 ubits, u32 gpost, float gcap, u32 upost, float ucap, u32 ks) {
    __shared__ rocm_ptr_smem<8u> sm;
    __shared__ u32 row_ids[8];
    rocm_glu_pair g;
    u32 ob, split, e, nr, st;
    if (!rocm_pf_start<8u>(wg, meta, out, rows, n, k, count, gbits, ks, row_ids, ob, split, e,
                           g.gate.ek, nr, st, g.gate.mat)) {
        return;
    }
    g.gate.w = wg;
    g.gate.su = sug;
    g.gate.sv = svg;
    rocm_glu_up(g, wu, suu, svu, n, k, ubits, e, ob, split);
    rocm_glu_dec<8u>(sm, row_ids, x, g, out, rows, n, k, repeat, gpost, gcap, upost, ucap, e, ob,
                     nr, ks, split);
}

// Sums split-K gate and up partials and applies SwiGLU.
extern "C" __global__ ROCM_GLU_RED_BOUNDS void rocm_pick_glu_reduce(
    const float* part, const u32* ids, const float* svg, const float* svu, float* out, u32 rows,
    u32 n, u32 count, u32 first, u32 ks, u32 gpost, float gcap, u32 upost, float ucap) {
    u32 ob = blockIdx.x, r = blockIdx.y, lane = threadIdx.x;
    if (ob >= (n >> 7u) || r >= rows) return;
    u32 base = (ob << 7u) + (lane << 2u), raw = ids[r];
    u64 off = u64(r) * n + base, stride = u64(rows) * n;
    if (raw < first || raw - first >= count) {
        *reinterpret_cast<float4*>(out + off) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }
    float vg[4] = {}, vu[4] = {};
    for (u32 s = 0u; s < ks; s++) {
        float pg[4], pu[4];
        trellis::load4(part + u64(s) * stride + off, pg);
        trellis::load4(part + u64(ks + s) * stride + off, pu);
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) {
            vg[i] += pg[i];
            vu[i] += pu[i];
        }
    }
    float sv_g[4], sv_u[4];
    trellis::load4(svg + u64(raw) * n + base, sv_g);
    trellis::load4(svu + u64(raw) * n + base, sv_u);
    rocm_glu_gate(vg, sv_g, gpost, gcap);
    rocm_glu_put(vu, vg, sv_u, upost, ucap, out, n, r, base);
}

#define ROCM_GLU_PF_DEF(NAME, NT)                                                              \
    extern "C" __global__ ROCM_GLU_BOUNDS void NAME(                                           \
        const u16* pre_g, const u16* pre_u, const u8* wg, const u8* wu, const u32* meta,       \
        const float* svg, const float* svu, float* out, u32 rows, u32 n, u32 k, u32 count,     \
        u32 gbits, u32 ubits, u32 gpost, float gcap, u32 upost, float ucap) {                  \
        rocm_glu_pf<NT>(pre_g, pre_u, wg, wu, meta, svg, svu, out, rows, n, k, count, gbits,   \
                        ubits, gpost, gcap, upost, ucap);                                      \
    }

ROCM_GLU_PF_DEF(rocm_pick_glu_pf16_pmcgx, 1u)
ROCM_GLU_PF_DEF(rocm_pick_glu_pf32_pmcgx, 2u)
#undef ROCM_GLU_PF_DEF
#undef ROCM_GLU_BOUNDS
#undef ROCM_GLU_RED_BOUNDS
#undef ROCM_GLU_THREADS
#undef ROCM_GLU_RED_THREADS

#endif
