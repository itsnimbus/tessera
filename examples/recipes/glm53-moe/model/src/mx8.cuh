// Blackwell block-scaled FP8 MMA helpers for MoE prefill.
using tessera::u8; using tessera::u16; using tessera::u32; using tessera::u64;
namespace prim = tessera::prim;
namespace trellis = tessera::trellis;
#ifndef GLM53_USE_MX8
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define GLM53_USE_MX8 1
#else
#define GLM53_USE_MX8 0
#endif
#endif
#ifndef GLM53_INLINE_TURN
#define GLM53_INLINE_TURN 0
#endif
#ifndef GLM53_PF1_SLOTS
#define GLM53_PF1_SLOTS 8u
#endif
#ifndef ROUTE_MIN_BLOCKS
#define ROUTE_MIN_BLOCKS 2
#endif
#ifndef ROUTE_TC_BF16_MIN_BLOCKS
#define ROUTE_TC_BF16_MIN_BLOCKS 4
#endif
#ifndef ROUTE_PICK_MIN_BLOCKS
#define ROUTE_PICK_MIN_BLOCKS 4
#endif
#ifndef FC1_CHUNK
#define FC1_CHUNK 4u
#endif
#ifndef FC1_MIN_BLOCKS
#define FC1_MIN_BLOCKS 4
#endif
#ifndef FC2_MIN_BLOCKS
#define FC2_MIN_BLOCKS 4
#endif
#ifndef FC1_TURN_MIN_BLOCKS
#define FC1_TURN_MIN_BLOCKS 2
#endif
#ifndef FC1_PF_MIN_BLOCKS
#if GLM53_PF1_SLOTS == 1u
#define FC1_PF_MIN_BLOCKS 4
#elif GLM53_PF1_SLOTS <= 4u
#define FC1_PF_MIN_BLOCKS 3
#else
#define FC1_PF_MIN_BLOCKS 2
#endif
#endif
#ifndef FC2_PF_MIN_BLOCKS
#if GLM53_PF1_SLOTS == 1u
#define FC2_PF_MIN_BLOCKS 4
#elif GLM53_USE_MX8 && GLM53_PF1_SLOTS == 8u && defined(GLM53_K) && GLM53_K == 3u
#define FC2_PF_MIN_BLOCKS 4
#else
#define FC2_PF_MIN_BLOCKS 3
#endif
#endif
#ifdef PACK_MIN_BLOCKS
#define PACK_BOUNDS __launch_bounds__(256, PACK_MIN_BLOCKS)
#else
#define PACK_BOUNDS
#endif
#ifndef FINISH_MAX_THREADS
#define FINISH_MAX_THREADS 288
#endif
#ifdef FINISH_MIN_BLOCKS
#define FINISH_BOUNDS __launch_bounds__(FINISH_MAX_THREADS, FINISH_MIN_BLOCKS)
#else
#define FINISH_BOUNDS
#endif
#ifndef ROUTE_PF64_MIN_ROWS
#define ROUTE_PF64_MIN_ROWS 512u
#endif
#ifndef ROUTE_GEMV_MAX_ROWS
#define ROUTE_GEMV_MAX_ROWS 6u
#endif
#ifndef GLM53_SLOT_CAP
#define GLM53_SLOT_CAP (rows > 16u ? 64u : 8u)
#endif

#if GLM53_USE_MX8
constexpr u32 MX8_TILE = trellis::MX8_TILE;

static __device__ __forceinline__ void pf_store_bfrag(
    u32* btab, u32 ti, u32 row, u32 lane, bool valid, const float v[4]) {
  if (valid) trellis::store_bfrag_mx8(btab + ti * MX8_TILE, row, lane, v);
}

template <u32 K, u32 BOOK, u32 NT>
static __device__ __forceinline__ void pf_blk_mma(
    const u32* wtiles, const u32* btab, u32 j, u32 lane, const trellis::word_map& wm,
    float acc[NT][4]) {
  trellis::blk_mma_mx8<K, BOOK, NT>(wtiles, btab, j, lane, wm, acc);
}
#else
constexpr u32 MX8_TILE = 512u;

static __device__ __forceinline__ void pf_store_bfrag(
    u32* btab, u32 ti, u32 row, u32 lane, bool valid, const float v[4]) {
  if (valid) trellis::store_bfrag(btab + ti * 512u, row, lane, v);
}

template <u32 K, u32 BOOK, u32 NT>
static __device__ __forceinline__ void pf_blk_mma(
    const u32* wtiles, const u32* btab, u32 j, u32 lane, const trellis::word_map& wm,
    float acc[NT][4]) {
  trellis::blk_mma<K, BOOK, NT>(wtiles, btab + (lane << 1u), NT > 1u ? 512u : 0u, j, lane, wm, acc);
}
#endif

#if GLM53_USE_MX8
constexpr u32 MX8_V4 = MX8_TILE >> 2u;
constexpr u32 PF_OUT_STRIDE = (GLM53_PF1_SLOTS > 1u) ? 132u : 128u;
static __device__ __forceinline__ void pf_cp_async16(void* dst, const void* src) {
  u32 addr = static_cast<u32>(__cvta_generic_to_shared(dst));
#if GLM53_PF1_SLOTS > 1u
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(addr), "l"(src));
#else
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(addr), "l"(src));
#endif
}
static __device__ __forceinline__ void pf_cp_w16(void* dst, const void* src) {
  u32 addr = static_cast<u32>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.ca.shared.global.L2::256B [%0], [%1], 16;" :: "r"(addr), "l"(src));
}
template <u32 K>
static __device__ __forceinline__ void pf_cp_wtile(u32* dst, const u8* gb, u32 tid) {
  pf_cp_w16(dst + (tid << 2u), gb + (tid << 4u));
  if constexpr (K == 3u) {
    if (tid < 128u) pf_cp_w16(dst + 1024u + (tid << 2u), gb + 4096u + (tid << 4u));
  } else if constexpr (K == 4u) {
    pf_cp_w16(dst + 1024u + (tid << 2u), gb + 4096u + (tid << 4u));
  }
}
constexpr u32 PF_OUT_ROWS = (GLM53_PF1_SLOTS == 1u) ? 8u : 32u;
#if defined(GLM53_K) && GLM53_PF1_SLOTS == 8u
constexpr u32 PF2_W_U32 = 512u * GLM53_K;
#ifndef PF2_WTILE_BUFS_DEF
#define PF2_WTILE_BUFS_DEF ((GLM53_K == 2u) ? 2u : 1u)
#endif
#ifndef PF2_K4_BBUFS_DEF
#define PF2_K4_BBUFS_DEF ((GLM53_K == 3u) ? 1u : 2u)
#endif
#else
constexpr u32 PF2_W_U32 = 2048u;
#ifndef PF2_WTILE_BUFS_DEF
#define PF2_WTILE_BUFS_DEF ((GLM53_PF1_SLOTS <= 4u) ? 2u : 1u)
#endif
#ifndef PF2_K4_BBUFS_DEF
#define PF2_K4_BBUFS_DEF 2u
#endif
#endif
constexpr u32 PF2_WTILE_BUFS = PF2_WTILE_BUFS_DEF;
constexpr u32 PF2_K4_BBUFS = PF2_K4_BBUFS_DEF;
union alignas(16) Pf1Smem { struct { u32 btab[2][GLM53_PF1_SLOTS * MX8_TILE], wtiles[2][2048]; } k; float out[PF_OUT_ROWS][PF_OUT_STRIDE]; };
struct alignas(16) Pf1TurnSmem { u32 btab_g[8u * MX8_TILE], btab_u[8u * MX8_TILE]; };
union alignas(16) Pf2Smem {
  struct { u32 btab[2][GLM53_PF1_SLOTS * MX8_TILE], wtiles[PF2_WTILE_BUFS][PF2_W_U32]; } k;
  struct { u32 btab[PF2_K4_BBUFS][GLM53_PF1_SLOTS * MX8_TILE], wtiles[1][2048]; } s;
  float out[PF_OUT_ROWS][PF_OUT_STRIDE];
};

// Rotates and packs gate/up activations for one slot block.
template <typename TokFn>
static __device__ __forceinline__ void pf_turn_slot_blk(
    const float* x, const float* signs, const float* gsu, const float* usu, u32* dst_blk,
    Pf1TurnSmem& sm, u32 c0, u32 hidden, u32 n, TokFn get_tok) {
  u32 tid = threadIdx.x, j = tid >> 5u, lane = tid & 31u, at = (c0 << 7u) + (lane << 2u);
  u32 nt = (n + 7u) >> 3u;
  if (j < n) {
    float4 gsv4 = *(const float4*)(gsu + at), usv4 = *(const float4*)(usu + at);
    float4 sg = signs ? *(const float4*)(signs + at) : make_float4(1.f, 1.f, 1.f, 1.f);
    float scg[4] = {gsv4.x * sg.x, gsv4.y * sg.y, gsv4.z * sg.z, gsv4.w * sg.w};
    float scu[4] = {usv4.x * sg.x, usv4.y * sg.y, usv4.z * sg.z, usv4.w * sg.w};
    for (u32 ti = 0u; ti < nt; ti++) {
      u32 r = (ti << 3u) + j;
      if (r < n) {
        u32 tok = get_tok(r);
        float4 xv = *(const float4*)(x + (u64)tok * hidden + at);
        float vg[4] = {xv.x * scg[0], xv.y * scg[1], xv.z * scg[2], xv.w * scg[3]};
        float vu[4] = {xv.x * scu[0], xv.y * scu[1], xv.z * scu[2], xv.w * scu[3]};
        trellis::wht128(vg, trellis::INV_SQRT128); trellis::wht128(vu, trellis::INV_SQRT128);
        pf_store_bfrag(sm.btab_g, ti, j, lane, true, vg);
        pf_store_bfrag(sm.btab_u, ti, j, lane, true, vu);
      }
    }
  }
  prim::block_sync();
  uint4* dg = reinterpret_cast<uint4*>(dst_blk);
  uint4* du = dg + 8u * MX8_V4;
  const uint4* sg4 = reinterpret_cast<const uint4*>(sm.btab_g);
  const uint4* su4 = reinterpret_cast<const uint4*>(sm.btab_u);
  for (u32 i = tid; i < nt * MX8_V4; i += 256u) { dg[i] = sg4[i]; du[i] = su4[i]; }
}

template <tessera::u32 NT>
static __device__ __forceinline__ void pf_cp_act(
    const u32* src, u32* dst, u32 tid, u32 nv4) {
  const uint4* s4 = reinterpret_cast<const uint4*>(src);
  uint4* d4 = reinterpret_cast<uint4*>(dst);
#pragma unroll
  for (u32 i = tid; i < NT * MX8_V4; i += 256u) {
    if (i < nv4) pf_cp_async16(d4 + i, s4 + i);
  }
}

template <tessera::u32 NT>
static __device__ __forceinline__ void pf_cp_one(
    const u32* src, u32* dst, u32 tid, u32 nv4) {
  pf_cp_act<NT>(src, dst, tid, nv4);
  asm volatile("cp.async.commit_group;");
}

template <u32 K, u32 NT>
static __device__ __forceinline__ void pf_cp_pair(
    const u32* act, u32* btab, u32* wtile, const u8* gb, u32 tid, u32 nv4) {
  pf_cp_act<NT>(act, btab, tid, nv4);
  pf_cp_wtile<K>(wtile, gb, tid);
  asm volatile("cp.async.commit_group;");
}

// Runs pipelined MXFP8 fc1 gate/up loop across hidden blocks.
template <u32 K, u32 BOOK, u32 NT>
static __device__ __forceinline__ void pf_fc1_loop(
    const u32* x_slot, const u8* gbp, const u8* ubp, u32 sGg, u32 sGu, u32 nblk, u32 nv4,
    bool has_reuse, u32 tid, u32 j, u32 lane, const trellis::word_map& wm, Pf1Smem& sm,
    float ag[NT][4], float au[NT][4]) {
  bool g_al = (reinterpret_cast<u64>(gbp) & 15ull) == 0ull;
  bool u_al = (reinterpret_cast<u64>(ubp) & 15ull) == 0ull;
#if GLM53_PF1_SLOTS > 1u
  if (has_reuse && g_al && u_al) {
    pf_cp_pair<K, NT>(x_slot, sm.k.btab[0], sm.k.wtiles[0], gbp, tid, nv4);
    for (u32 c0 = 0u; c0 < nblk; c0++) {
      asm volatile("cp.async.wait_group 0;");
      prim::block_sync();
      pf_cp_pair<K, NT>(x_slot + (u64)c0 * (16u * MX8_TILE) + 8u * MX8_TILE, sm.k.btab[1], sm.k.wtiles[1], ubp, tid, nv4);
      pf_blk_mma<K, BOOK, NT>(sm.k.wtiles[0], sm.k.btab[0], j, lane, wm, ag);
      asm volatile("cp.async.wait_group 0;");
      prim::block_sync();
      if (c0 + 1u < nblk) {
        gbp += sGg; ubp += sGu;
        pf_cp_pair<K, NT>(x_slot + (u64)(c0 + 1u) * (16u * MX8_TILE), sm.k.btab[0], sm.k.wtiles[0], gbp, tid, nv4);
      }
      pf_blk_mma<K, BOOK, NT>(sm.k.wtiles[1], sm.k.btab[1], j, lane, wm, au);
    }
    return;
  }
#else
  (void)has_reuse;
#endif
  u32 nw[8];
  trellis::blk_load<K, true>(gbp, tid, g_al, nw);
  pf_cp_one<NT>(x_slot, sm.k.btab[0], tid, nv4);
  for (u32 c0 = 0u; c0 < nblk; c0++) {
    const u32* up_x = x_slot + (u64)c0 * (16u * MX8_TILE) + 8u * MX8_TILE;
    if constexpr (GLM53_PF1_SLOTS == 1u) pf_cp_one<NT>(up_x, sm.k.btab[1], tid, nv4);
    trellis::blk_store<K>(nw, tid, sm.k.wtiles[0]);
    if constexpr (GLM53_PF1_SLOTS == 1u) asm volatile("cp.async.wait_group 1;");
    else asm volatile("cp.async.wait_group 0;");
    prim::block_sync();
    if constexpr (GLM53_PF1_SLOTS > 1u) pf_cp_one<NT>(up_x, sm.k.btab[1], tid, nv4);
    trellis::blk_load<K, true>(ubp, tid, u_al, nw);
    pf_blk_mma<K, BOOK, NT>(sm.k.wtiles[0], sm.k.btab[0], j, lane, wm, ag);
    trellis::blk_store<K>(nw, tid, sm.k.wtiles[1]);
    asm volatile("cp.async.wait_group 0;");
    prim::block_sync();
    if (c0 + 1u < nblk) {
      pf_cp_one<NT>(x_slot + (u64)(c0 + 1u) * (16u * MX8_TILE), sm.k.btab[0], tid, nv4);
      gbp += sGg; ubp += sGu;
      trellis::blk_load<K, true>(gbp, tid, g_al, nw);
    }
    pf_blk_mma<K, BOOK, NT>(sm.k.wtiles[1], sm.k.btab[1], j, lane, wm, au);
    if constexpr (GLM53_PF1_SLOTS == 1u) { if (c0 + 1u < nblk) prim::block_sync(); }
  }
}
#else
constexpr u32 PF_OUT_STRIDE = 128u;
constexpr u32 PF_OUT_ROWS = (GLM53_PF1_SLOTS == 1u) ? 8u : 32u;
union alignas(16) Pf1Smem { struct { u32 btab[2][GLM53_PF1_SLOTS * MX8_TILE], wtiles[1][2048]; } k; float out[PF_OUT_ROWS][PF_OUT_STRIDE]; };
union alignas(16) Pf2Smem { struct { u32 btab[1][GLM53_PF1_SLOTS * MX8_TILE], wtiles[1][2048]; } k; float out[PF_OUT_ROWS][PF_OUT_STRIDE]; };
#endif
constexpr u32 ACT_CHUNK = GLM53_PF1_SLOTS * MX8_TILE;

template <u32 SPAN>
static __device__ __forceinline__ void pf_scatter_acc(
    const float acc[][4], u32 t0, float sm_out[][PF_OUT_STRIDE], u32 n, u32 col, u32 rc) {
  prim::block_sync();
#pragma unroll
  for (u32 ti = 0u; ti < SPAN; ti++) {
    u32 r = ((t0 + ti) << 3u) + rc, lr = (ti << 3u) + rc;
    if (r < n) { sm_out[lr][col] = acc[t0 + ti][0]; sm_out[lr][col + 8u] = acc[t0 + ti][2]; }
    if (r + 1u < n) { sm_out[lr + 1u][col] = acc[t0 + ti][1]; sm_out[lr + 1u][col + 8u] = acc[t0 + ti][3]; }
  }
  prim::block_sync();
}

// Transposes MMA accumulators via smem into per-warp row vectors.
template <u32 NT>
static __device__ __forceinline__ void transpose_acc(
    const float acc[NT][4], float sm_out[][PF_OUT_STRIDE], float dst[NT][4], u32 n) {
  u32 tid = threadIdx.x, j = tid >> 5u, lane = tid & 31u;
  u32 col = (j << 4u) + (lane >> 2u), rc = (lane & 3u) << 1u;
#pragma unroll
  for (u32 t0 = 0u; t0 < NT; t0 += 4u) {
    constexpr u32 SPAN = (NT < 4u) ? NT : 4u;
    pf_scatter_acc<SPAN>(acc, t0, sm_out, n, col, rc);
#pragma unroll
    for (u32 ti = 0u; ti < SPAN; ti++) {
      u32 r = ((t0 + ti) << 3u) + j;
      if (r < n) trellis::load4(&sm_out[(ti << 3u) + j][lane << 2u], dst[t0 + ti]);
    }
  }
}

template <u32 NT>
static __device__ __forceinline__ void pf_stage_fc2_act(
    const u32* act_src, u32* btab, u32 tid, u32 nv4) {
#if GLM53_USE_MX8
#if GLM53_PF1_SLOTS > 1u
  pf_cp_one<NT>(act_src, btab, tid, nv4);
#else
  (void)nv4;
  const uint4* bsrc4 = reinterpret_cast<const uint4*>(act_src);
  uint4* bdst4 = reinterpret_cast<uint4*>(btab);
  for (u32 i = tid; i < NT * MX8_V4; i += 256u) pf_cp_async16(bdst4 + i, bsrc4 + i);
  asm volatile("cp.async.commit_group;");
#endif
#else
  (void)nv4;
  const uint4* bsrc4 = reinterpret_cast<const uint4*>(act_src);
  uint4* bdst4 = reinterpret_cast<uint4*>(btab);
  for (u32 i = tid; i < NT * (MX8_TILE >> 2u); i += 256u) bdst4[i] = bsrc4[i];
#endif
}

// Applies output turn and writes coalesced fp16 partials per pick.
template <u32 NT, typename TokFn, typename PickFn, typename WeightFn>
static __device__ __forceinline__ void pf_store_fc2(
    const float acc[NT][4], Pf2Smem& sm, const float* sv_p, const float* sg_p, u16* z,
    u32 ob, u32 hidden, u32 picks, u32 n, TokFn get_tok, PickFn get_pick, WeightFn get_w) {
  u32 tid = threadIdx.x, j = tid >> 5u, lane = tid & 31u;
  u32 col = (j << 4u) + (lane >> 2u), rc = (lane & 3u) << 1u, base = (ob << 7u) + (lane << 2u);
  float4 sv = *reinterpret_cast<const float4*>(sv_p + base);
  float4 sg = sg_p ? *reinterpret_cast<const float4*>(sg_p + base) : make_float4(1.f, 1.f, 1.f, 1.f);
  float sc[4] = {sv.x * sg.x, sv.y * sg.y, sv.z * sg.z, sv.w * sg.w};
#pragma unroll
  for (u32 t0 = 0u; t0 < NT; t0 += 4u) {
    constexpr u32 SPAN = (NT < 4u) ? NT : 4u;
    pf_scatter_acc<SPAN>(acc, t0, sm.out, n, col, rc);
#pragma unroll
    for (u32 ti = 0u; ti < SPAN; ti++) {
      u32 r = ((t0 + ti) << 3u) + j;
      if (r < n) {
        float v[4];
        trellis::load4(&sm.out[(ti << 3u) + j][lane << 2u], v);
        trellis::wht128(v, trellis::INV_SQRT128);
        u32 tok = get_tok(r), pk = get_pick(r);
        float gw = get_w(tok, pk);
        v[0] *= sc[0] * gw; v[1] *= sc[1] * gw; v[2] *= sc[2] * gw; v[3] *= sc[3] * gw;
        u32 h0 = trellis::f32x2_to_f16x2(v[0], v[1]), h1 = trellis::f32x2_to_f16x2(v[2], v[3]);
        *reinterpret_cast<uint2*>(z + ((u64)tok * (picks + 1u) + pk) * hidden + base) = make_uint2(h0, h1);
      }
    }
  }
}

// Runs pipelined MXFP8 fc2 chunk loop across all ffn blocks.
template <u32 K, u32 BOOK, u32 NT>
static __device__ __forceinline__ void pf_fc2_loop(
    const u32* act_slot, const u8* gb, u64 sG, bool aligned, bool has_reuse, u32 upto, u32 n,
    u32 tid, u32 j, u32 lane, const trellis::word_map& wm, Pf2Smem& sm, float acc[NT][4]) {
#if GLM53_USE_MX8
  u32 nv4 = ((n + 7u) >> 3u) * MX8_V4;
  constexpr bool USE_S = (K * 512u > PF2_W_U32);
  constexpr u32 EFF_WBUF = USE_S ? 1u : PF2_WTILE_BUFS;
  constexpr u32 EFF_BBUF = USE_S ? PF2_K4_BBUFS : 2u;
  auto btab_p = [&](u32 st) -> u32* {
    if constexpr (USE_S) return sm.s.btab[(EFF_BBUF == 1u) ? 0u : st];
    else return sm.k.btab[st];
  };
  auto wtile_p = [&](u32 st) -> u32* {
    if constexpr (USE_S) return sm.s.wtiles[0];
    else return sm.k.wtiles[st];
  };
#if GLM53_PF1_SLOTS > 1u
  if (has_reuse && aligned) {
    if constexpr (EFF_BBUF > 1u) pf_cp_pair<K, NT>(act_slot, btab_p(0), wtile_p(0), gb, tid, nv4);
    for (u32 c = 0u; c < upto; c++) {
      u32 st = (EFF_BBUF > 1u) ? (c & 1u) : 0u;
      u32 wst = (EFF_WBUF > 1u) ? st : 0u;
      if constexpr (EFF_BBUF == 1u) {
        if (c > 0u) prim::block_sync();
        pf_cp_pair<K, NT>(act_slot + (u64)c * ACT_CHUNK, btab_p(0), wtile_p(0), gb + (u64)c * sG, tid, nv4);
        asm volatile("cp.async.wait_group 0;");
      } else if constexpr (EFF_WBUF > 1u) {
        asm volatile("cp.async.wait_group 0;");
      } else if (c + 1u < upto) {
        pf_cp_one<NT>(act_slot + (u64)(c + 1u) * ACT_CHUNK, btab_p(st ^ 1u), tid, nv4);
        asm volatile("cp.async.wait_group 1;");
      } else {
        asm volatile("cp.async.wait_group 0;");
      }
      prim::block_sync();
      if constexpr (EFF_WBUF > 1u) {
        if (c + 1u < upto) {
          pf_cp_pair<K, NT>(act_slot + (u64)(c + 1u) * ACT_CHUNK, btab_p(st ^ 1u), wtile_p(st ^ 1u), gb + (u64)(c + 1u) * sG, tid, nv4);
        }
      }
      pf_blk_mma<K, BOOK, NT>(wtile_p(wst), btab_p(st), j, lane, wm, acc);
      if constexpr (EFF_BBUF > 1u && EFF_WBUF == 1u) {
        if (c + 1u < upto) {
          prim::block_sync();
          pf_cp_wtile<K>(wtile_p(0), gb + (u64)(c + 1u) * sG, tid);
          asm volatile("cp.async.commit_group;");
        }
      }
    }
    return;
  }
#else
  (void)has_reuse;
#endif
  u32 nw[8];
  trellis::blk_load<K, true>(gb, tid, aligned, nw);
  if constexpr (EFF_BBUF > 1u) pf_stage_fc2_act<NT>(act_slot, btab_p(0), tid, nv4);
  for (u32 c = 0u; c < upto; c++) {
    u32 st = (EFF_BBUF > 1u) ? (c & 1u) : 0u;
    u32 wst = (EFF_WBUF > 1u) ? st : 0u;
    if constexpr (EFF_BBUF == 1u) {
      if (c > 0u) prim::block_sync();
      pf_stage_fc2_act<NT>(act_slot + (u64)c * ACT_CHUNK, btab_p(0), tid, nv4);
    } else if constexpr (EFF_WBUF == 1u) {
      if (c + 1u < upto) pf_stage_fc2_act<NT>(act_slot + (u64)(c + 1u) * ACT_CHUNK, btab_p(st ^ 1u), tid, nv4);
    }
    trellis::blk_store<K>(nw, tid, wtile_p(wst));
    if (EFF_BBUF > 1u && EFF_WBUF == 1u && c + 1u < upto) asm volatile("cp.async.wait_group 1;");
    else asm volatile("cp.async.wait_group 0;");
    prim::block_sync();
    if (c + 1u < upto) {
      if constexpr (EFF_WBUF > 1u) pf_stage_fc2_act<NT>(act_slot + (u64)(c + 1u) * ACT_CHUNK, btab_p(st ^ 1u), tid, nv4);
      gb += sG; trellis::blk_load<K, true>(gb, tid, aligned, nw);
    }
    pf_blk_mma<K, BOOK, NT>(wtile_p(wst), btab_p(st), j, lane, wm, acc);
    if constexpr (EFF_BBUF > 1u && EFF_WBUF == 1u) { if (c + 1u < upto) prim::block_sync(); }
  }
#else
  (void)has_reuse; (void)n;
  u32 nw[8];
  trellis::blk_load<K, true>(gb, tid, aligned, nw);
  for (u32 c = 0u; c < upto; c++) {
    if (c > 0u) prim::block_sync();
    pf_stage_fc2_act<NT>(act_slot + (u64)c * ACT_CHUNK, sm.k.btab[0], tid, 0u);
    trellis::blk_store<K>(nw, tid, sm.k.wtiles[0]);
    prim::block_sync();
    if (c + 1u < upto) { gb += sG; trellis::blk_load<K, true>(gb, tid, aligned, nw); }
    pf_blk_mma<K, BOOK, NT>(sm.k.wtiles[0], sm.k.btab[0], j, lane, wm, acc);
  }
#endif
}

// Sums weighted fp16 partials in pick order per warp.
template <typename ValidFn>
static __device__ __forceinline__ void pf_finish_row(
    const u16* z, float* y, u32 row, u32 base, u32 hidden, u32 picks, ValidFn has_pick) {
  const u16* rb = z + (u64)row * (picks + 1u) * hidden + base;
  float acc[4] = {};
  for (u32 p = 0u; p <= picks; p++) {
    if (p < picks && !has_pick(p)) continue;
    uint2 h = *reinterpret_cast<const uint2*>(rb + (u64)p * hidden);
    acc[0] += trellis::f16_to_f32(h.x & 0xFFFFu); acc[1] += trellis::f16_to_f32(h.x >> 16u);
    acc[2] += trellis::f16_to_f32(h.y & 0xFFFFu); acc[3] += trellis::f16_to_f32(h.y >> 16u);
  }
  *reinterpret_cast<float4*>(y + (u64)row * hidden + base) = make_float4(acc[0], acc[1], acc[2], acc[3]);
}
