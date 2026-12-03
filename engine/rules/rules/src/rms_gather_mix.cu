// Vectorized CUDA RMS norm, table gather, and weighted mix.

#include <tessera/1/core>

#if defined(TESSERA_CUDA)

using namespace tessera;

#ifndef RGM_PF_THREADS
#define RGM_PF_THREADS 512
#endif
#ifndef RGM_PF_MIN_BLOCKS_ERGO
#define RGM_PF_MIN_BLOCKS_ERGO 1
#endif
#ifndef RGM_PF_MIN_BLOCKS_BF16
#define RGM_PF_MIN_BLOCKS_BF16 1
#endif
#ifndef RGM_PF_MIN_BLOCKS_F32
#define RGM_PF_MIN_BLOCKS_F32 1
#endif
#ifndef RGM_SM_THREADS
#define RGM_SM_THREADS 64
#endif
#ifndef RGM_SM_MIN_BLOCKS
#define RGM_SM_MIN_BLOCKS 4
#endif

namespace {

constexpr u32 RGM_F_X_BF16 = 1u << 0;
constexpr u32 RGM_F_T_BF16 = 1u << 1;
constexpr u32 RGM_F_W_BF16 = 1u << 2;
constexpr u32 RGM_F_O_BF16 = 1u << 3;
constexpr u32 RGM_SM_MAX_EXPERTS = 8u;

TESSERA_FN float rgm_warp_sum(float v) {
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

TESSERA_FN uint4 rgm_ldcs_u4(const void* p) {
    uint4 r;
    asm("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
        : "l"(p));
    return r;
}

TESSERA_FN float4 rgm_ldcs_f4(const void* p) {
    float4 r;
    asm("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];"
        : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w)
        : "l"(p));
    return r;
}

TESSERA_FN uint4 rgm_ldg_u4(const void* p) {
    uint4 r;
    asm("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
        : "l"(p));
    return r;
}

TESSERA_FN float4 rgm_ldg_f4(const void* p) {
    float4 r;
    asm("ld.global.nc.v4.f32 {%0, %1, %2, %3}, [%4];"
        : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w)
        : "l"(p));
    return r;
}

TESSERA_FN void rgm_prefetch_l1(const u8* p, u64 elem_off, bool bf16) {
    const void* addr = bf16
        ? static_cast<const void*>(reinterpret_cast<const u16*>(p) + elem_off)
        : static_cast<const void*>(reinterpret_cast<const float*>(p) + elem_off);
    asm volatile("prefetch.global.L1 [%0];" :: "l"(addr));
}

TESSERA_FN float rgm_ld1_nc(const u8* p, u64 elem_off, bool bf16) {
    if (bf16) {
        u16 h = __ldg(reinterpret_cast<const u16*>(p) + elem_off);
        return __uint_as_float(u32(h) << 16u);
    }
    return __ldg(reinterpret_cast<const float*>(p) + elem_off);
}

TESSERA_FN float4 rgm_unpack_bf16x4(u32 w0, u32 w1) {
    return make_float4(
        __uint_as_float(w0 << 16u), __uint_as_float(w0 & 0xFFFF0000u),
        __uint_as_float(w1 << 16u), __uint_as_float(w1 & 0xFFFF0000u));
}

TESSERA_FN float rgm_sq4(float4 v) {
    return fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w)));
}

TESSERA_FN float rgm_sq_bf16x8(uint4 pk) {
    return rgm_sq4(rgm_unpack_bf16x4(pk.x, pk.y)) + rgm_sq4(rgm_unpack_bf16x4(pk.z, pk.w));
}

TESSERA_FN void rgm_fma4(float4& a, float4 v, float4 g, float s) {
    a.x = fmaf(v.x * s, g.x, a.x);
    a.y = fmaf(v.y * s, g.y, a.y);
    a.z = fmaf(v.z * s, g.z, a.z);
    a.w = fmaf(v.w * s, g.w, a.w);
}

TESSERA_FN void rgm_ldg8_fma_bf16(const u8* table, u64 elem_off, bool t_bf16,
                                  uint4 pk, float s, float4& a0, float4& a1) {
    if (t_bf16) {
        uint4 gp = rgm_ldg_u4(reinterpret_cast<const u16*>(table) + elem_off);
        rgm_fma4(a0, rgm_unpack_bf16x4(pk.x, pk.y), rgm_unpack_bf16x4(gp.x, gp.y), s);
        rgm_fma4(a1, rgm_unpack_bf16x4(pk.z, pk.w), rgm_unpack_bf16x4(gp.z, gp.w), s);
    } else {
        const float* fp = reinterpret_cast<const float*>(table) + elem_off;
        rgm_fma4(a0, rgm_unpack_bf16x4(pk.x, pk.y), rgm_ldg_f4(fp), s);
        rgm_fma4(a1, rgm_unpack_bf16x4(pk.z, pk.w), rgm_ldg_f4(fp + 4u), s);
    }
}

TESSERA_FN void rgm_ldg8_fma(const u8* table, u64 elem_off, bool t_bf16,
                             float4 v0, float4 v1, float s, float4& a0, float4& a1) {
    if (t_bf16) {
        uint4 gp = rgm_ldg_u4(reinterpret_cast<const u16*>(table) + elem_off);
        rgm_fma4(a0, v0, rgm_unpack_bf16x4(gp.x, gp.y), s);
        rgm_fma4(a1, v1, rgm_unpack_bf16x4(gp.z, gp.w), s);
    } else {
        const float* fp = reinterpret_cast<const float*>(table) + elem_off;
        rgm_fma4(a0, v0, rgm_ldg_f4(fp), s);
        rgm_fma4(a1, v1, rgm_ldg_f4(fp + 4u), s);
    }
}

TESSERA_FN void rgm_ld8(const u8* p, u64 elem_off, bool bf16, float4& a, float4& b) {
    if (bf16) {
        uint4 pk = *reinterpret_cast<const uint4*>(reinterpret_cast<const u16*>(p) + elem_off);
        a = rgm_unpack_bf16x4(pk.x, pk.y);
        b = rgm_unpack_bf16x4(pk.z, pk.w);
    } else {
        const float4* fp = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(p) + elem_off);
        a = fp[0];
        b = fp[1];
    }
}

TESSERA_FN void rgm_st8(u8* p, u64 elem_off, float4 a, float4 b, bool bf16) {
    if (bf16) {
        uint4 pk = make_uint4(
            prim::to_bf16x2(a.x, a.y), prim::to_bf16x2(a.z, a.w),
            prim::to_bf16x2(b.x, b.y), prim::to_bf16x2(b.z, b.w));
        *reinterpret_cast<uint4*>(reinterpret_cast<u16*>(p) + elem_off) = pk;
    } else {
        float4* fp = reinterpret_cast<float4*>(reinterpret_cast<float*>(p) + elem_off);
        fp[0] = a;
        fp[1] = b;
    }
}

// Block barrier that degrades to a warp barrier for single-warp CTAs.
template <u32 THREADS>
TESSERA_FN void rgm_sm_sync() {
    if constexpr (THREADS == 32u) {
        __syncwarp();
    } else {
        prim::block_sync();
    }
}

// Grid-wide row reduction across `splits` CTAs, run by all 32 lanes of warp 0.
// Lane k < n_own publishes this CTA's partial `v` for owned expert k; after the
// arrival barrier every lane reads whole splits in parallel and a butterfly sums them.
TESSERA_FN void rgm_grid_scales(
    float* part, u32* cnt, const u8* w, const u32* sm_own_e, float* sm_scale, float v,
    u32 o, u32 sp, u32 splits, u32 n_own, u64 base_pick, u32 inner, float eps, bool w_bf16,
    u32 lane) {
    u32* arr = cnt + o * 2u;
    float* row = part + u64(o) * u64(splits) * RGM_SM_MAX_EXPERTS;
    float tot[RGM_SM_MAX_EXPERTS];
#pragma unroll
    for (u32 k = 0u; k < RGM_SM_MAX_EXPERTS; k++) tot[k] = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    if (lane < n_own) {
        asm volatile("st.relaxed.gpu.global.f32 [%0], %1;"
                     :: "l"(row + sp * RGM_SM_MAX_EXPERTS + lane), "f"(v) : "memory");
    }
    __syncwarp();
    if (lane == 0u) {
        u32 dummy;
        asm volatile("atom.release.gpu.global.add.u32 %0, [%1], %2;"
                     : "=r"(dummy) : "l"(arr), "r"(1u) : "memory");
    }
    u32 seen = 0u;
    while (seen < splits) {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(seen) : "l"(arr) : "memory");
    }
    // Each lane already acquired the counter, so L2-coherent .cg loads see every split.
    for (u32 s = lane; s < splits; s += 32u) {
        const float* pp = row + s * RGM_SM_MAX_EXPERTS;
        float4 p0, p1 = make_float4(0.f, 0.f, 0.f, 0.f);
        asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
                     : "=f"(p0.x), "=f"(p0.y), "=f"(p0.z), "=f"(p0.w) : "l"(pp) : "memory");
        if (n_own > 4u) {
            asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
                         : "=f"(p1.x), "=f"(p1.y), "=f"(p1.z), "=f"(p1.w) : "l"(pp + 4u) : "memory");
        }
        tot[0] += p0.x; tot[1] += p0.y; tot[2] += p0.z; tot[3] += p0.w;
        tot[4] += p1.x; tot[5] += p1.y; tot[6] += p1.z; tot[7] += p1.w;
    }
#else
    if (lane < n_own) row[sp * RGM_SM_MAX_EXPERTS + lane] = v;
    __threadfence();
    __syncwarp();
    if (lane == 0u) atomicAdd(arr, 1u);
    while (atomicAdd(arr, 0u) < splits) {}
    __threadfence();
    for (u32 s = lane; s < splits; s += 32u) {
#pragma unroll
        for (u32 k = 0u; k < RGM_SM_MAX_EXPERTS; k++) {
            if (k < n_own) tot[k] += row[s * RGM_SM_MAX_EXPERTS + k];
        }
    }
#endif
    float mine = 0.0f;
#pragma unroll
    for (u32 k = 0u; k < RGM_SM_MAX_EXPERTS; k++) {
        if (k < n_own) {
            float t = rgm_warp_sum(tot[k]);
            if (lane == k) mine = t;
        }
    }
    if (lane < n_own) {
        sm_scale[lane] = rsqrtf(mine * (1.0f / float(inner)) + eps)
                       * rgm_ld1_nc(w, base_pick + u64(sm_own_e[lane]), w_bf16);
    }
}

// Resets the row's arrival counters once every split has finished with them.
TESSERA_FN void rgm_grid_release(u32* cnt, u32 o, u32 splits) {
    u32* arr = cnt + o * 2u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    u32 done;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
                 : "=r"(done) : "l"(arr + 1u), "r"(1u) : "memory");
    if (done + 1u == splits) {
        asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(arr), "r"(0u) : "memory");
        asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(arr + 1u), "r"(0u) : "memory");
    }
#else
    __threadfence();
    if (atomicAdd(arr + 1u, 1u) + 1u == splits) {
        arr[0] = 0u;
        arr[1] = 0u;
    }
#endif
}

// Prefill kernel: one 512-thread CTA per row.
template <u32 IO_MODE, u32 TRIPS>
TESSERA_FN void rgm_pf_run(
    const u8* x, const u8* table, const u32* ids, const u8* w, u8* out,
    u32 outer, u32 count, u32 inner, u32 table_rows, u32 first, float eps, u32 flags) {
    constexpr bool X_BF16 = (IO_MODE != 0u);
    u32 o = blockIdx.x;
    if (o >= outer) return;
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    bool t_bf16 = (IO_MODE == 1u) ? false : ((flags & RGM_F_T_BF16) != 0u);
    bool w_bf16 = (flags & RGM_F_W_BF16) != 0u;
    bool o_bf16 = (IO_MODE == 1u) ? true : ((flags & RGM_F_O_BF16) != 0u);
    u64 base_pick = u64(o) * u64(count);
    u64 out_base = u64(o) * u64(inner);

    // Fast zero fill for empty EP rows.
    u32 n_own = 0u;
    for (u32 e = 0u; e < count; e++) {
        u32 id = __ldg(ids + base_pick + e);
        if (id >= first && (id - first) < table_rows) n_own++;
    }
    if (n_own == 0u) {
        float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (u32 t = 0u; t < TRIPS; t++) {
            u32 col = (tid + t * RGM_PF_THREADS) << 3u;
            if (col < inner) rgm_st8(out, out_base + u64(col), z, z, o_bf16);
        }
        return;
    }

    __shared__ float sm_red[2][RGM_PF_THREADS / 32];
    float inv_inner = 1.0f / float(inner);

    float4 a0[TRIPS], a1[TRIPS];
#pragma unroll
    for (u32 t = 0u; t < TRIPS; t++) {
        a0[t] = make_float4(0.f, 0.f, 0.f, 0.f);
        a1[t] = make_float4(0.f, 0.f, 0.f, 0.f);
    }

    u32 slot = 0u;
    for (u32 e = 0u; e < count; e++) {
        u64 pick = base_pick + u64(e);
        u32 id = __ldg(ids + pick);
        if (id < first || (id - first) >= table_rows) continue;
        u32 local_id = id - first;
        u64 row_off = pick * u64(inner);
        u64 tbl_off = u64(local_id) * u64(inner);

        uint4 vx[X_BF16 ? TRIPS : 1u];
        float4 vf0[X_BF16 ? 1u : TRIPS], vf1[X_BF16 ? 1u : TRIPS];
        float sq = 0.0f;
#pragma unroll
        for (u32 t = 0u; t < TRIPS; t++) {
            u32 col = (tid + t * RGM_PF_THREADS) << 3u;
            if (col < inner) {
                rgm_prefetch_l1(table, tbl_off + u64(col), t_bf16);
                if constexpr (X_BF16) {
                    uint4 pk = rgm_ldcs_u4(reinterpret_cast<const u16*>(x) + row_off + u64(col));
                    vx[t] = pk;
                    sq += rgm_sq_bf16x8(pk);
                } else {
                    const float* xp = reinterpret_cast<const float*>(x) + row_off + u64(col);
                    float4 v0 = rgm_ldcs_f4(xp);
                    float4 v1 = rgm_ldcs_f4(xp + 4u);
                    vf0[t] = v0;
                    vf1[t] = v1;
                    sq += rgm_sq4(v0) + rgm_sq4(v1);
                }
            }
        }
        sq = rgm_warp_sum(sq);
        if (lane == 0u) sm_red[slot][warp] = sq;
        prim::block_sync();
        // Reduce 16 warps via four warp shuffles.
        float tot = sm_red[slot][lane & 15u];
        tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 8u, 16);
        tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 4u, 16);
        tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 2u, 16);
        tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 1u, 16);
        slot ^= 1u;

        float scale = rsqrtf(tot * inv_inner + eps) * rgm_ld1_nc(w, pick, w_bf16);
#pragma unroll
        for (u32 t = 0u; t < TRIPS; t++) {
            u32 col = (tid + t * RGM_PF_THREADS) << 3u;
            if (col < inner) {
                if constexpr (X_BF16) {
                    rgm_ldg8_fma_bf16(table, tbl_off + u64(col), t_bf16,
                                      vx[t], scale, a0[t], a1[t]);
                } else {
                    rgm_ldg8_fma(table, tbl_off + u64(col), t_bf16,
                                 vf0[t], vf1[t], scale, a0[t], a1[t]);
                }
            }
        }
    }

#pragma unroll
    for (u32 t = 0u; t < TRIPS; t++) {
        u32 col = (tid + t * RGM_PF_THREADS) << 3u;
        if (col < inner) rgm_st8(out, out_base + u64(col), a0[t], a1[t], o_bf16);
    }
}

// Single-launch split-width decode kernel with `THREADS` threads per CTA.
template <bool CACHE_X_SMEM, u32 TRIPS, u32 THREADS>
TESSERA_FN void rgm_sm_run(
    const u8* x, const u8* table, const u32* ids, const u8* w, u8* out,
    float* part, u32* cnt,
    u32 count, u32 inner, u32 splits, u32 table_rows, u32 first, float eps, u32 flags) {
    constexpr u32 WARPS = THREADS / 32u;
    constexpr u32 STRIDE = THREADS << 3u;
    __shared__ float sm_w[WARPS][RGM_SM_MAX_EXPERTS];
    __shared__ float sm_scale[RGM_SM_MAX_EXPERTS];
    __shared__ u32 sm_own_e[RGM_SM_MAX_EXPERTS];
    __shared__ u32 sm_own_lid[RGM_SM_MAX_EXPERTS];

    u32 sp = blockIdx.x;
    u32 o = blockIdx.y;
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    bool x_bf16 = CACHE_X_SMEM || ((flags & RGM_F_X_BF16) != 0u);
    bool t_bf16 = (flags & RGM_F_T_BF16) != 0u;
    bool w_bf16 = (flags & RGM_F_W_BF16) != 0u;
    bool o_bf16 = (flags & RGM_F_O_BF16) != 0u;

    u32 col0 = sp * (TRIPS * STRIDE) + (tid << 3u);
    u64 base_pick = u64(o) * u64(count);
    u64 out_base = u64(o) * u64(inner);

    // Owned-expert scan: every warp ballots the same ids, so n_own needs no barrier.
    u32 id = 0u;
    bool own = false;
    if (lane < count && lane < RGM_SM_MAX_EXPERTS) {
        id = __ldg(ids + base_pick + lane);
        own = id >= first && (id - first) < table_rows;
    }
    u32 mask = __ballot_sync(0xFFFFFFFFu, own);
    // Clamp is a no-op (count <= 8) but tells the compiler every k < n_own is in bounds.
    u32 n_own = min(u32(__popc(mask)), RGM_SM_MAX_EXPERTS);
    if (n_own == 0u) {
        float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (u32 t = 0u; t < TRIPS; t++) {
            u32 col = col0 + t * STRIDE;
            rgm_st8(out, out_base + u64(col), z, z, o_bf16);
        }
        return;
    }
    if (warp == 0u && own) {
        u32 k = u32(__popc(mask & ((1u << lane) - 1u)));
        sm_own_e[k] = lane;
        sm_own_lid[k] = id - first;
    }
    rgm_sm_sync<THREADS>();

    // Phase 0: partial sum-of-squares for all owned experts. The BF16-x path also
    // loads its x and table slices into registers here, so their DRAM latency
    // overlaps the grid barrier instead of following it.
    uint4 xr[CACHE_X_SMEM ? RGM_SM_MAX_EXPERTS : 1u];
    uint4 ta[CACHE_X_SMEM ? RGM_SM_MAX_EXPERTS : 1u];
    uint4 tb[CACHE_X_SMEM ? RGM_SM_MAX_EXPERTS : 1u];
    if constexpr (CACHE_X_SMEM) {
#pragma unroll
        for (u32 k = 0u; k < RGM_SM_MAX_EXPERTS; k++) {
            xr[k] = make_uint4(0u, 0u, 0u, 0u);
            ta[k] = xr[k];
            tb[k] = xr[k];
            if (k < n_own) {
                u64 row_off = (base_pick + u64(sm_own_e[k])) * u64(inner);
                u64 tbl_off = u64(sm_own_lid[k]) * u64(inner) + u64(col0);
                xr[k] = *reinterpret_cast<const uint4*>(
                    reinterpret_cast<const u16*>(x) + row_off + u64(col0));
                if (t_bf16) {
                    ta[k] = rgm_ldg_u4(reinterpret_cast<const u16*>(table) + tbl_off);
                } else {
                    const float* fp = reinterpret_cast<const float*>(table) + tbl_off;
                    float4 g0 = rgm_ldg_f4(fp);
                    float4 g1 = rgm_ldg_f4(fp + 4u);
                    ta[k] = make_uint4(__float_as_uint(g0.x), __float_as_uint(g0.y),
                                       __float_as_uint(g0.z), __float_as_uint(g0.w));
                    tb[k] = make_uint4(__float_as_uint(g1.x), __float_as_uint(g1.y),
                                       __float_as_uint(g1.z), __float_as_uint(g1.w));
                }
            }
        }
#pragma unroll
        for (u32 k = 0u; k < RGM_SM_MAX_EXPERTS; k++) {
            if (k < n_own) {
                float sq = rgm_warp_sum(rgm_sq_bf16x8(xr[k]));
                if (lane == 0u) sm_w[warp][k] = sq;
            }
        }
    } else {
        for (u32 k = 0u; k < n_own; k++) {
            u64 row_off = (base_pick + u64(sm_own_e[k])) * u64(inner);
            u64 tbl_off = u64(sm_own_lid[k]) * u64(inner);
            float sq = 0.0f;
#pragma unroll
            for (u32 t = 0u; t < TRIPS; t++) {
                u32 col = col0 + t * STRIDE;
                rgm_prefetch_l1(table, tbl_off + u64(col), t_bf16);
                float4 v0, v1;
                rgm_ld8(x, row_off + u64(col), x_bf16, v0, v1);
                sq += rgm_sq4(v0) + rgm_sq4(v1);
            }
            sq = rgm_warp_sum(sq);
            if (lane == 0u) sm_w[warp][k] = sq;
        }
    }
    rgm_sm_sync<THREADS>();

    // One grid-wide atomic barrier for all owned experts, reduced by warp 0.
    if (warp == 0u) {
        float v = 0.0f;
        if (lane < n_own) {
#pragma unroll
            for (u32 wi = 0u; wi < WARPS; wi++) v += sm_w[wi][lane];
        }
        rgm_grid_scales(part, cnt, w, sm_own_e, sm_scale, v, o, sp, splits, n_own,
                        base_pick, inner, eps, w_bf16, lane);
    }
    rgm_sm_sync<THREADS>();

    // Phase 1: gather table weights, accumulate, and write vectorized output.
    float4 a0[TRIPS], a1[TRIPS];
#pragma unroll
    for (u32 t = 0u; t < TRIPS; t++) {
        a0[t] = make_float4(0.f, 0.f, 0.f, 0.f);
        a1[t] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    if constexpr (CACHE_X_SMEM) {
#pragma unroll
        for (u32 k = 0u; k < RGM_SM_MAX_EXPERTS; k++) {
            if (k < n_own) {
                float scale = sm_scale[k];
                float4 xa = rgm_unpack_bf16x4(xr[k].x, xr[k].y);
                float4 xb = rgm_unpack_bf16x4(xr[k].z, xr[k].w);
                if (t_bf16) {
                    rgm_fma4(a0[0], xa, rgm_unpack_bf16x4(ta[k].x, ta[k].y), scale);
                    rgm_fma4(a1[0], xb, rgm_unpack_bf16x4(ta[k].z, ta[k].w), scale);
                } else {
                    rgm_fma4(a0[0], xa, make_float4(__uint_as_float(ta[k].x), __uint_as_float(ta[k].y),
                                                    __uint_as_float(ta[k].z), __uint_as_float(ta[k].w)), scale);
                    rgm_fma4(a1[0], xb, make_float4(__uint_as_float(tb[k].x), __uint_as_float(tb[k].y),
                                                    __uint_as_float(tb[k].z), __uint_as_float(tb[k].w)), scale);
                }
            }
        }
    } else {
        for (u32 k = 0u; k < n_own; k++) {
            float scale = sm_scale[k];
            u64 tbl_off = u64(sm_own_lid[k]) * u64(inner);
            u64 row_off = (base_pick + u64(sm_own_e[k])) * u64(inner);
#pragma unroll
            for (u32 t = 0u; t < TRIPS; t++) {
                u32 col = col0 + t * STRIDE;
                float4 v0, v1;
                rgm_ld8(x, row_off + u64(col), x_bf16, v0, v1);
                rgm_ldg8_fma(table, tbl_off + u64(col), t_bf16, v0, v1, scale, a0[t], a1[t]);
            }
        }
    }
#pragma unroll
    for (u32 t = 0u; t < TRIPS; t++) {
        u32 col = col0 + t * STRIDE;
        rgm_st8(out, out_base + u64(col), a0[t], a1[t], o_bf16);
    }
    // Counter reset is off the critical path: after this CTA's output stores.
    if (tid == 0u) rgm_grid_release(cnt, o, splits);
}

}  // namespace

#define RGM_PF_DEF(NAME, IO_MODE, TRIPS, MIN_BLKS)                                             \
    extern "C" __global__ __launch_bounds__(RGM_PF_THREADS, MIN_BLKS) void NAME(               \
        const u8* x, const u8* table, const u32* ids, const u8* w, u8* out,                    \
        u32 outer, u32 count, u32 inner, u32 table_rows, u32 first, float eps, u32 flags) {    \
        rgm_pf_run<IO_MODE, TRIPS>(x, table, ids, w, out, outer, count, inner, table_rows,     \
                                   first, eps, flags);                                         \
    }

#define RGM_SM_DEF(NAME, CACHE_X_SMEM, TRIPS, THREADS)                                         \
    extern "C" __global__ __launch_bounds__(THREADS, RGM_SM_MIN_BLOCKS) void NAME(             \
        const u8* x, const u8* table, const u32* ids, const u8* w, u8* out,                    \
        float* part, u32* cnt,                                                                 \
        u32 count, u32 inner, u32 splits, u32 table_rows, u32 first, float eps, u32 flags) {   \
        rgm_sm_run<CACHE_X_SMEM, TRIPS, THREADS>(x, table, ids, w, out, part, cnt, count,     \
                                                 inner, splits, table_rows, first, eps, flags); \
    }

RGM_PF_DEF(cuda_rgm_pf_t1_ergo, 1u, 1u, RGM_PF_MIN_BLOCKS_ERGO)
RGM_PF_DEF(cuda_rgm_pf_t2_ergo, 1u, 2u, RGM_PF_MIN_BLOCKS_ERGO)
RGM_PF_DEF(cuda_rgm_pf_t1_bf16, 2u, 1u, RGM_PF_MIN_BLOCKS_BF16)
RGM_PF_DEF(cuda_rgm_pf_t2_bf16, 2u, 2u, RGM_PF_MIN_BLOCKS_BF16)
RGM_PF_DEF(cuda_rgm_pf_t1_f32,  0u, 1u, RGM_PF_MIN_BLOCKS_F32)
RGM_PF_DEF(cuda_rgm_pf_t2_f32,  0u, 2u, RGM_PF_MIN_BLOCKS_F32)

RGM_SM_DEF(cuda_rgm_sm_t1_bf16, true, 1u, RGM_SM_THREADS)
RGM_SM_DEF(cuda_rgm_sm_t1_mix, false, 1u, RGM_SM_THREADS)
RGM_SM_DEF(cuda_rgm_sm_t2_mix, false, 2u, RGM_SM_THREADS)
RGM_SM_DEF(cuda_rgm_sm_t3_mix, false, 3u, RGM_SM_THREADS)
RGM_SM_DEF(cuda_rgm_sm_t4_mix, false, 4u, RGM_SM_THREADS)

#endif
