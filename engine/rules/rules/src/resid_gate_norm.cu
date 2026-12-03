// Vectorized CUDA fused RMSNorm and residual gate prefill kernels.

#include <tessera/1/core>

#if defined(TESSERA_CUDA)

using namespace tessera;

#ifndef RGN_PF_THREADS
#define RGN_PF_THREADS 512
#endif
#ifndef RGN_PF_MIN_BLOCKS
#define RGN_PF_MIN_BLOCKS 1
#endif

namespace {

constexpr u32 RGN_F_HAS_INNER = 1u << 0;
constexpr u32 RGN_F_INNER_W   = 1u << 1;
constexpr u32 RGN_F_HAS_ADD   = 1u << 2;
constexpr u32 RGN_F_HAS_POST  = 1u << 3;
constexpr u32 RGN_F_POST_W    = 1u << 4;
constexpr u32 RGN_F_HAS_NEXT  = 1u << 5;
constexpr u32 RGN_F_NEXT_W    = 1u << 6;
constexpr u32 RGN_F_SAVE_X    = 1u << 7;

constexpr u32 RGN_B_A    = 1u << 8;
constexpr u32 RGN_B_B    = 1u << 9;
constexpr u32 RGN_B_R    = 1u << 10;
constexpr u32 RGN_B_WI   = 1u << 11;
constexpr u32 RGN_B_WP   = 1u << 12;
constexpr u32 RGN_B_G    = 1u << 13;
constexpr u32 RGN_B_WN   = 1u << 14;
constexpr u32 RGN_B_OUT  = 1u << 15;
constexpr u32 RGN_B_OUTX = 1u << 16;

TESSERA_FN float rgn_pf_warp_sum(float v) {
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

TESSERA_FN float rgn_pf_block_sum(float sq, float sm_red[2][RGN_PF_THREADS / 32],
                                  u32 warp, u32 lane, u32& slot) {
    sq = rgn_pf_warp_sum(sq);
    if (lane == 0u) sm_red[slot][warp] = sq;
    prim::block_sync();
    // Reduce 16 warps via four warp shuffles.
    float tot = sm_red[slot][lane & 15u];
    tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 8u, 16);
    tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 4u, 16);
    tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 2u, 16);
    tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 1u, 16);
    slot ^= 1u;
    return tot;
}

// Single-exp branchless residual gate blend for four lanes.
TESSERA_FN float4 rgn_pf_blend4(float4 br, float4 rv, float4 gv) {
    auto blend = [](float branch, float resid, float w) {
        float e = expf(-0.5f * fabsf(w));
        float e2 = e * e;
        float d = 1.0f / (1.0f + e2);
        bool pos = w >= 0.0f;
        float b = pos ? d : (e2 * d);
        float r = (pos ? e : 1.0f) * sqrtf(d * (1.0f + b));
        return fmaf(branch, b, resid * r);
    };
    return make_float4(
        blend(br.x, rv.x, gv.x), blend(br.y, rv.y, gv.y),
        blend(br.z, rv.z, gv.z), blend(br.w, rv.w, gv.w));
}

TESSERA_FN float rgn_pf_sq4(float4 v) {
    return fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w)));
}

TESSERA_FN float4 rgn_pf_scale4(float4 v, float inv, bool weighted, float4 g) {
    float4 o = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
    if (weighted) {
        o.x *= g.x;
        o.y *= g.y;
        o.z *= g.z;
        o.w *= g.w;
    }
    return o;
}

TESSERA_FN uint4 rgn_pf_ldg_u4(const void* p) {
    uint4 r;
    asm("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
        : "l"(p));
    return r;
}

TESSERA_FN float4 rgn_pf_ldg_f4(const void* p) {
    float4 r;
    asm("ld.global.nc.v4.f32 {%0, %1, %2, %3}, [%4];"
        : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w)
        : "l"(p));
    return r;
}

TESSERA_FN float4 rgn_pf_unpack4(u32 w0, u32 w1) {
    return make_float4(
        __uint_as_float(w0 << 16u), __uint_as_float(w0 & 0xFFFF0000u),
        __uint_as_float(w1 << 16u), __uint_as_float(w1 & 0xFFFF0000u));
}

template <bool MIX>
TESSERA_FN void rgn_pf_ld8(const u8* p, u64 elem_off, bool bf16, float4& a, float4& b) {
    if constexpr (MIX) {
        if (bf16) {
            uint4 pk = *reinterpret_cast<const uint4*>(reinterpret_cast<const u16*>(p) + elem_off);
            a = rgn_pf_unpack4(pk.x, pk.y);
            b = rgn_pf_unpack4(pk.z, pk.w);
            return;
        }
    }
    (void)bf16;
    const float4* fp = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(p) + elem_off);
    a = fp[0];
    b = fp[1];
}

template <bool MIX>
TESSERA_FN void rgn_pf_ldg8(const u8* p, u64 elem_off, bool bf16, float4& a, float4& b) {
    if constexpr (MIX) {
        if (bf16) {
            uint4 pk = rgn_pf_ldg_u4(reinterpret_cast<const u16*>(p) + elem_off);
            a = rgn_pf_unpack4(pk.x, pk.y);
            b = rgn_pf_unpack4(pk.z, pk.w);
            return;
        }
    }
    (void)bf16;
    const float* fp = reinterpret_cast<const float*>(p) + elem_off;
    a = rgn_pf_ldg_f4(fp);
    b = rgn_pf_ldg_f4(fp + 4u);
}

template <bool MIX>
TESSERA_FN void rgn_pf_st8(u8* p, u64 elem_off, float4 a, float4 b, bool bf16) {
    if constexpr (MIX) {
        if (bf16) {
            uint4 pk = make_uint4(
                prim::to_bf16x2(a.x, a.y), prim::to_bf16x2(a.z, a.w),
                prim::to_bf16x2(b.x, b.y), prim::to_bf16x2(b.z, b.w));
            *reinterpret_cast<uint4*>(reinterpret_cast<u16*>(p) + elem_off) = pk;
            return;
        }
    }
    (void)bf16;
    float4* fp = reinterpret_cast<float4*>(reinterpret_cast<float*>(p) + elem_off);
    fp[0] = a;
    fp[1] = b;
}

template <bool MIX>
TESSERA_FN void rgn_pf_prefetch(const u8* p, u64 elem_off, bool bf16) {
    const void* addr = (MIX && bf16)
        ? static_cast<const void*>(reinterpret_cast<const u16*>(p) + elem_off)
        : static_cast<const void*>(reinterpret_cast<const float*>(p) + elem_off);
    asm volatile("prefetch.global.L1 [%0];" :: "l"(addr));
}

// IO_MODE: 0 F32, 1 BF16/F32, 2 dynamic.
template <u32 IO_MODE>
TESSERA_FN void rgn_pf_ld8_act(const u8* p, u64 elem_off, u32 flags, u32 bit, float4& a, float4& b) {
    if constexpr (IO_MODE == 1u) {
        (void)flags; (void)bit;
        uint4 pk = *reinterpret_cast<const uint4*>(reinterpret_cast<const u16*>(p) + elem_off);
        a = rgn_pf_unpack4(pk.x, pk.y);
        b = rgn_pf_unpack4(pk.z, pk.w);
    } else if constexpr (IO_MODE == 0u) {
        (void)flags; (void)bit;
        const float4* fp = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(p) + elem_off);
        a = fp[0];
        b = fp[1];
    } else {
        rgn_pf_ld8<true>(p, elem_off, (flags & bit) != 0u, a, b);
    }
}

template <u32 IO_MODE>
TESSERA_FN void rgn_pf_ldg8_wt(const u8* p, u64 elem_off, u32 flags, u32 bit, float4& a, float4& b) {
    if constexpr (IO_MODE == 0u || IO_MODE == 1u) {
        (void)flags; (void)bit;
        const float* fp = reinterpret_cast<const float*>(p) + elem_off;
        a = rgn_pf_ldg_f4(fp);
        b = rgn_pf_ldg_f4(fp + 4u);
    } else {
        rgn_pf_ldg8<true>(p, elem_off, (flags & bit) != 0u, a, b);
    }
}

template <u32 IO_MODE>
TESSERA_FN void rgn_pf_st8_act(u8* p, u64 elem_off, float4 a, float4 b, u32 flags, u32 bit) {
    if constexpr (IO_MODE == 1u) {
        (void)flags; (void)bit;
        uint4 pk = make_uint4(
            prim::to_bf16x2(a.x, a.y), prim::to_bf16x2(a.z, a.w),
            prim::to_bf16x2(b.x, b.y), prim::to_bf16x2(b.z, b.w));
        *reinterpret_cast<uint4*>(reinterpret_cast<u16*>(p) + elem_off) = pk;
    } else if constexpr (IO_MODE == 0u) {
        (void)flags; (void)bit;
        float4* fp = reinterpret_cast<float4*>(reinterpret_cast<float*>(p) + elem_off);
        fp[0] = a;
        fp[1] = b;
    } else {
        rgn_pf_st8<true>(p, elem_off, a, b, (flags & bit) != 0u);
    }
}

// MODE 0 generic, 1..5 fused Ergo prefill shapes.
template <u32 IO_MODE, u32 TRIPS, u32 MODE>
TESSERA_FN void rgn_pf_run(
    const u8* a, const u8* b, const u8* resid, const u8* w_inner, const u8* w_post,
    const u8* gate, const u8* w_next, u8* out, u8* out_x,
    u32 rows, u32 width, u32 flags, float eps_inner, float eps_post, float eps_next) {
    u32 row = blockIdx.x;
    if (row >= rows) return;
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u64 row_base = u64(row) * u64(width);
    float inv_w = 1.0f / float(width);

    const bool has_inner = (MODE == 1u || MODE == 3u) ? true  : (MODE != 0u) ? false : ((flags & RGN_F_HAS_INNER) != 0u);
    const bool inner_w   = (MODE == 1u || MODE == 3u) ? true  : (MODE != 0u) ? false : ((flags & RGN_F_INNER_W) != 0u);
    const bool has_add   = (MODE == 1u || MODE == 3u || MODE == 5u) ? true : (MODE != 0u) ? false : ((flags & RGN_F_HAS_ADD) != 0u);
    const bool has_post  = (MODE != 0u) ? true : ((flags & RGN_F_HAS_POST) != 0u);
    const bool post_w    = (MODE != 0u) ? true : ((flags & RGN_F_POST_W) != 0u);
    const bool has_next  = (MODE != 0u) ? true : ((flags & RGN_F_HAS_NEXT) != 0u);
    const bool next_w    = (MODE != 0u) ? true : ((flags & RGN_F_NEXT_W) != 0u);
    const bool save_x    = (MODE == 1u || MODE == 2u || MODE == 5u) ? true : (MODE != 0u) ? false : ((flags & RGN_F_SAVE_X) != 0u);

    __shared__ float sm_red[2][RGN_PF_THREADS / 32];
    u32 slot = 0u;
    float4 v0[TRIPS], v1[TRIPS];

    // Stage 1: inner RMS norm and add.
    if (has_inner) {
        float sq0 = 0.0f;
#pragma unroll
        for (u32 t = 0u; t < TRIPS; t++) {
            u32 col = (tid + t * RGN_PF_THREADS) << 3u;
            if (col < width) {
                rgn_pf_ld8_act<IO_MODE>(a, row_base + u64(col), flags, RGN_B_A, v0[t], v1[t]);
                sq0 += rgn_pf_sq4(v0[t]) + rgn_pf_sq4(v1[t]);
            }
        }
        float tot0 = rgn_pf_block_sum(sq0, sm_red, warp, lane, slot);
        float inv_inner = rsqrtf(tot0 * inv_w + eps_inner);
#pragma unroll
        for (u32 t = 0u; t < TRIPS; t++) {
            u32 col = (tid + t * RGN_PF_THREADS) << 3u;
            if (col < width) {
                u64 off = row_base + u64(col);
                float4 wi0 = make_float4(1.f, 1.f, 1.f, 1.f), wi1 = make_float4(1.f, 1.f, 1.f, 1.f);
                if (inner_w) rgn_pf_ldg8_wt<IO_MODE>(w_inner, u64(col), flags, RGN_B_WI, wi0, wi1);
                float4 b0, b1;
                rgn_pf_ld8_act<IO_MODE>(b, off, flags, RGN_B_B, b0, b1);
                float4 s0 = rgn_pf_scale4(v0[t], inv_inner, inner_w, wi0);
                float4 s1 = rgn_pf_scale4(v1[t], inv_inner, inner_w, wi1);
                v0[t] = make_float4(b0.x + s0.x, b0.y + s0.y, b0.z + s0.z, b0.w + s0.w);
                v1[t] = make_float4(b1.x + s1.x, b1.y + s1.y, b1.z + s1.z, b1.w + s1.w);
            }
        }
    } else if (has_post) {
#pragma unroll
        for (u32 t = 0u; t < TRIPS; t++) {
            u32 col = (tid + t * RGN_PF_THREADS) << 3u;
            if (col < width) {
                u64 off = row_base + u64(col);
                rgn_pf_ld8_act<IO_MODE>(a, off, flags, RGN_B_A, v0[t], v1[t]);
                if (has_add) {
                    float4 b0, b1;
                    rgn_pf_ld8_act<IO_MODE>(b, off, flags, RGN_B_B, b0, b1);
                    v0[t] = make_float4(v0[t].x + b0.x, v0[t].y + b0.y, v0[t].z + b0.z, v0[t].w + b0.w);
                    v1[t] = make_float4(v1[t].x + b1.x, v1[t].y + b1.y, v1[t].z + b1.z, v1[t].w + b1.w);
                }
            }
        }
    }

    // Stage 2: optional post RMS norm.
    float inv_post = 0.0f;
    if (has_post) {
        float sq1 = 0.0f;
#pragma unroll
        for (u32 t = 0u; t < TRIPS; t++) {
            u32 col = (tid + t * RGN_PF_THREADS) << 3u;
            if (col < width) {
                sq1 += rgn_pf_sq4(v0[t]) + rgn_pf_sq4(v1[t]);
            }
        }
        float tot1 = rgn_pf_block_sum(sq1, sm_red, warp, lane, slot);
        inv_post = rsqrtf(tot1 * inv_w + eps_post);
    }

    // Stage 3: residual gate blend + optional save_x + next norm sum-of-squares.
    float sq2 = 0.0f;
#pragma unroll
    for (u32 t = 0u; t < TRIPS; t++) {
        u32 col = (tid + t * RGN_PF_THREADS) << 3u;
        if (col < width) {
            u64 off = row_base + u64(col);
            float4 br0, br1;
            if (has_post) {
                float4 wp0 = make_float4(1.f, 1.f, 1.f, 1.f), wp1 = make_float4(1.f, 1.f, 1.f, 1.f);
                if (post_w) rgn_pf_ldg8_wt<IO_MODE>(w_post, u64(col), flags, RGN_B_WP, wp0, wp1);
                br0 = rgn_pf_scale4(v0[t], inv_post, post_w, wp0);
                br1 = rgn_pf_scale4(v1[t], inv_post, post_w, wp1);
            } else {
                rgn_pf_ld8_act<IO_MODE>(a, off, flags, RGN_B_A, br0, br1);
            }
            float4 r0, r1, g0, g1;
            rgn_pf_ld8_act<IO_MODE>(resid, off, flags, RGN_B_R, r0, r1);
            rgn_pf_ldg8_wt<IO_MODE>(gate, u64(col), flags, RGN_B_G, g0, g1);
            float4 x0 = rgn_pf_blend4(br0, r0, g0);
            float4 x1 = rgn_pf_blend4(br1, r1, g1);
            if (has_next) {
                if (save_x) rgn_pf_st8_act<IO_MODE>(out_x, off, x0, x1, flags, RGN_B_OUTX);
                v0[t] = x0;
                v1[t] = x1;
                sq2 += rgn_pf_sq4(x0) + rgn_pf_sq4(x1);
            } else {
                rgn_pf_st8_act<IO_MODE>(out, off, x0, x1, flags, RGN_B_OUT);
            }
        }
    }

    // Stage 4: optional trailing RMS norm.
    if (has_next) {
        float tot2 = rgn_pf_block_sum(sq2, sm_red, warp, lane, slot);
        float inv_next = rsqrtf(tot2 * inv_w + eps_next);
#pragma unroll
        for (u32 t = 0u; t < TRIPS; t++) {
            u32 col = (tid + t * RGN_PF_THREADS) << 3u;
            if (col < width) {
                float4 wn0 = make_float4(1.f, 1.f, 1.f, 1.f), wn1 = make_float4(1.f, 1.f, 1.f, 1.f);
                if (next_w) rgn_pf_ldg8_wt<IO_MODE>(w_next, u64(col), flags, RGN_B_WN, wn0, wn1);
                float4 h0 = rgn_pf_scale4(v0[t], inv_next, next_w, wn0);
                float4 h1 = rgn_pf_scale4(v1[t], inv_next, next_w, wn1);
                rgn_pf_st8_act<IO_MODE>(out, row_base + u64(col), h0, h1, flags, RGN_B_OUT);
            }
        }
    }
}

}  // namespace

#define RGN_PF_DEF(NAME, IO_MODE, TRIPS, MODE)                                                \
    extern "C" __global__ __launch_bounds__(RGN_PF_THREADS, RGN_PF_MIN_BLOCKS) void NAME(     \
        const u8* a, const u8* b, const u8* resid, const u8* w_inner, const u8* w_post,       \
        const u8* gate, const u8* w_next, u8* out, u8* out_x,                                 \
        u32 rows, u32 width, u32 flags, float eps_inner, float eps_post, float eps_next) {    \
        rgn_pf_run<IO_MODE, TRIPS, MODE>(a, b, resid, w_inner, w_post, gate, w_next, out,     \
                                         out_x, rows, width, flags, eps_inner, eps_post,      \
                                         eps_next);                                           \
    }

// Ergo BF16-activations + F32-weights fast path (zero runtime dtype branches).
RGN_PF_DEF(cuda_rgn_pf_t1_moe_bf16,     1u, 1u, 1u)
RGN_PF_DEF(cuda_rgn_pf_t1_post_bf16,    1u, 1u, 2u)
RGN_PF_DEF(cuda_rgn_pf_t2_moe_bf16,     1u, 2u, 1u)
RGN_PF_DEF(cuda_rgn_pf_t2_post_bf16,    1u, 2u, 2u)
RGN_PF_DEF(cuda_rgn_pf_t2_moe_ns_bf16,  1u, 2u, 3u)
RGN_PF_DEF(cuda_rgn_pf_t2_post_ns_bf16, 1u, 2u, 4u)
RGN_PF_DEF(cuda_rgn_pf_t2_add_bf16,     1u, 2u, 5u)

// All-F32 fast path.
RGN_PF_DEF(cuda_rgn_pf_t2_moe_f32,      0u, 2u, 1u)
RGN_PF_DEF(cuda_rgn_pf_t2_post_f32,     0u, 2u, 2u)
RGN_PF_DEF(cuda_rgn_pf_t2_moe_ns_f32,   0u, 2u, 3u)
RGN_PF_DEF(cuda_rgn_pf_t2_post_ns_f32,  0u, 2u, 4u)
RGN_PF_DEF(cuda_rgn_pf_t2_add_f32,      0u, 2u, 5u)

// Dynamic mixed BF16/F32 path (e.g. all-BF16 weights + activations).
RGN_PF_DEF(cuda_rgn_pf_t2_moe_mix,      2u, 2u, 1u)
RGN_PF_DEF(cuda_rgn_pf_t2_post_mix,     2u, 2u, 2u)
RGN_PF_DEF(cuda_rgn_pf_t2_moe_ns_mix,   2u, 2u, 3u)
RGN_PF_DEF(cuda_rgn_pf_t2_post_ns_mix,  2u, 2u, 4u)
RGN_PF_DEF(cuda_rgn_pf_t2_add_mix,      2u, 2u, 5u)

// Generic variants covering all chain shapes up to 8192.
RGN_PF_DEF(cuda_rgn_pf_t1_gen_f32,      0u, 1u, 0u)
RGN_PF_DEF(cuda_rgn_pf_t1_gen_mix,      2u, 1u, 0u)
RGN_PF_DEF(cuda_rgn_pf_t2_gen_mix,      2u, 2u, 0u)

#endif
