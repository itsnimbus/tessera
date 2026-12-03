// Multi-CTA split-width fused Ergo RMSNorm + residual gate for small-row decode.

#include <tessera/1/core>
#include <tessera/1/mma>

#if defined(TESSERA_CUDA)

using namespace tessera;

namespace {

constexpr u32 F_HAS_INNER = 1u << 0;
constexpr u32 F_INNER_W   = 1u << 1;
constexpr u32 F_HAS_ADD   = 1u << 2;
constexpr u32 F_HAS_POST  = 1u << 3;
constexpr u32 F_POST_W    = 1u << 4;
constexpr u32 F_HAS_NEXT  = 1u << 5;
constexpr u32 F_NEXT_W    = 1u << 6;
constexpr u32 F_SAVE_X    = 1u << 7;

constexpr u32 B_A    = 1u << 8;
constexpr u32 B_B    = 1u << 9;
constexpr u32 B_R    = 1u << 10;
constexpr u32 B_WI   = 1u << 11;
constexpr u32 B_WP   = 1u << 12;
constexpr u32 B_G    = 1u << 13;
constexpr u32 B_WN   = 1u << 14;
constexpr u32 B_OUT  = 1u << 15;
constexpr u32 B_OUTX = 1u << 16;

TESSERA_FN float rgn_warp_sum(float v) {
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

TESSERA_FN float rgn_blend_one(float branch, float resid, float w) {
    float b = 1.0f / (1.0f + expf(-w));
    float sp = fmaxf(w, 0.0f) + logf(1.0f + expf(-fabsf(w)));
    float p = b + 1.0f;
    float r = p * rsqrtf(p) * expf(-0.5f * sp);
    return fmaf(branch, b, resid * r);
}

TESSERA_FN float4 rgn_blend4(float4 br, float4 rv, float4 gv) {
    return make_float4(
        rgn_blend_one(br.x, rv.x, gv.x),
        rgn_blend_one(br.y, rv.y, gv.y),
        rgn_blend_one(br.z, rv.z, gv.z),
        rgn_blend_one(br.w, rv.w, gv.w));
}

TESSERA_FN float rgn_sq4(float4 v) {
    return fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w)));
}

TESSERA_FN float4 rgn_scale4(float4 v, float inv, bool weighted, float4 g) {
    float4 o = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
    if (weighted) {
        o.x *= g.x;
        o.y *= g.y;
        o.z *= g.z;
        o.w *= g.w;
    }
    return o;
}

template <bool MIX>
TESSERA_FN float4 rgn_ld4(const u8* p, u64 elem_off, bool bf16) {
    if constexpr (MIX) {
        if (bf16) {
            uint2 h = *reinterpret_cast<const uint2*>(reinterpret_cast<const u16*>(p) + elem_off);
            return make_float4(
                __uint_as_float(h.x << 16u), __uint_as_float(h.x & 0xFFFF0000u),
                __uint_as_float(h.y << 16u), __uint_as_float(h.y & 0xFFFF0000u));
        }
    }
    (void)bf16;
    return *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(p) + elem_off);
}

template <bool MIX>
TESSERA_FN void rgn_st4(u8* p, u64 elem_off, float4 v, bool bf16) {
    if constexpr (MIX) {
        if (bf16) {
            uint2 h = make_uint2(mma::f32x2_to_bf16x2(v.x, v.y), mma::f32x2_to_bf16x2(v.z, v.w));
            *reinterpret_cast<uint2*>(reinterpret_cast<u16*>(p) + elem_off) = h;
            return;
        }
    }
    (void)bf16;
    *reinterpret_cast<float4*>(reinterpret_cast<float*>(p) + elem_off) = v;
}

template <bool MIX>
TESSERA_FN void rgn_prefetch(const u8* p, u64 elem_off, bool bf16) {
    const void* addr = (MIX && bf16)
        ? static_cast<const void*>(reinterpret_cast<const u16*>(p) + elem_off)
        : static_cast<const void*>(reinterpret_cast<const float*>(p) + elem_off);
    asm volatile("prefetch.global.L1 [%0];" :: "l"(addr));
}

TESSERA_FN u32 rgn_atom_add_rel(u32* p, u32 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    u32 old;
    asm volatile("atom.release.gpu.global.add.u32 %0, [%1], %2;"
                 : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
#else
    __threadfence();
    return atomicAdd(p, v);
#endif
}

TESSERA_FN u32 rgn_atom_add_acqrel(u32* p, u32 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    u32 old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
                 : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
#else
    __threadfence();
    return atomicAdd(p, v);
#endif
}

TESSERA_FN u32 rgn_ld_acq(const u32* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    u32 v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
#else
    u32 v;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
#endif
}

TESSERA_FN void rgn_st_rel_f32(float* p, float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.relaxed.gpu.global.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory");
#else
    asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory");
#endif
}

TESSERA_FN float rgn_ld_rel_f32(const float* p) {
    float v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("ld.relaxed.gpu.global.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
#else
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
#endif
    return v;
}

TESSERA_FN void rgn_st_rel_u32(u32* p, u32 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#else
    asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#endif
}

// Grid-wide sum across `splits` CTAs. Warp 0 publishes, spins, then reads all
// split partials in parallel (one per lane) and reduces them with a butterfly.
TESSERA_FN float rgn_grid_sum(float sq, float* sm_w, float& sm_tot, float* part, u32* cnt,
                              u32 row, u32 sp, u32 splits, u32 phase, u32 tid) {
    float ws = rgn_warp_sum(sq);
    if ((tid & 31u) == 0u) sm_w[tid >> 5] = ws;
    prim::block_sync();
    if (tid < 32u) {
        u32 p_base = (row * 3u + phase) * splits;
        u32* c_ptr = cnt + row * 4u + phase;
        if (tid == 0u) {
            float blk = sm_w[0] + sm_w[1] + sm_w[2] + sm_w[3];
            rgn_st_rel_f32(part + p_base + sp, blk);
            rgn_atom_add_rel(c_ptr, 1u);
        }
        while (rgn_ld_acq(c_ptr) < splits) {}
        if (tid == 0u && phase > 0u && sp == 0u) {
            rgn_st_rel_u32(cnt + row * 4u + (phase - 1u), 0u);
        }
        float tot = 0.0f;
        for (u32 i = tid; i < splits; i += 32u) tot += rgn_ld_rel_f32(part + p_base + i);
        tot = rgn_warp_sum(tot);
        if (tid == 0u) sm_tot = tot;
    }
    prim::block_sync();
    return sm_tot;
}

TESSERA_FN void rgn_finish_counters(u32* cnt, u32 row, u32 splits, u32 n_phases, u32 tid) {
    if (tid == 0u && n_phases > 0u) {
        u32 done = rgn_atom_add_acqrel(cnt + row * 4u + 3u, 1u) + 1u;
        if (done == splits) {
            rgn_st_rel_u32(cnt + row * 4u + (n_phases - 1u), 0u);
            rgn_st_rel_u32(cnt + row * 4u + 3u, 0u);
        }
    }
}

// Fast register-preloaded path when trips == 1 (1 float4 per thread).
template <bool MIX>
TESSERA_FN void rgn_small_t1_run(
    const u8* a, const u8* b, const u8* resid, const u8* w_inner, const u8* w_post,
    const u8* gate, const u8* w_next, u8* out, u8* out_x, float* part, u32* cnt,
    u32 width, u32 splits, u32 flags, float eps_inner, float eps_post, float eps_next) {
    __shared__ float sm_w[4];
    __shared__ float sm_tot;
    u32 sp = blockIdx.x;
    u32 row = blockIdx.y;
    u32 tid = threadIdx.x;
    u32 col = (sp << 9) + (tid << 2);
    u64 off = u64(row) * u64(width) + u64(col);
    float inv_w = 1.0f / float(width);

    bool has_inner = (flags & F_HAS_INNER) != 0u;
    bool inner_w = (flags & F_INNER_W) != 0u;
    bool has_add = (flags & F_HAS_ADD) != 0u;
    bool has_post = (flags & F_HAS_POST) != 0u;
    bool post_w = (flags & F_POST_W) != 0u;
    bool has_next = (flags & F_HAS_NEXT) != 0u;
    bool next_w = (flags & F_NEXT_W) != 0u;
    bool save_x = (flags & F_SAVE_X) != 0u;

    // Issue all active global vector loads upfront.
    float4 va = rgn_ld4<MIX>(a, off, (flags & B_A) != 0u);
    float4 vb = has_add ? rgn_ld4<MIX>(b, off, (flags & B_B) != 0u) : make_float4(0.f, 0.f, 0.f, 0.f);
    float4 rv = rgn_ld4<MIX>(resid, off, (flags & B_R) != 0u);
    float4 wi = (has_inner && inner_w) ? rgn_ld4<MIX>(w_inner, u64(col), (flags & B_WI) != 0u)
                                       : make_float4(1.f, 1.f, 1.f, 1.f);
    float4 wp = (has_post && post_w) ? rgn_ld4<MIX>(w_post, u64(col), (flags & B_WP) != 0u)
                                     : make_float4(1.f, 1.f, 1.f, 1.f);
    float4 gv = rgn_ld4<MIX>(gate, u64(col), (flags & B_G) != 0u);
    float4 wn = (has_next && next_w) ? rgn_ld4<MIX>(w_next, u64(col), (flags & B_WN) != 0u)
                                     : make_float4(1.f, 1.f, 1.f, 1.f);

    u32 phase = 0u;
    float4 cur = va;
    if (has_inner) {
        float tot0 = rgn_grid_sum(rgn_sq4(cur), sm_w, sm_tot, part, cnt, row, sp, splits, phase++, tid);
        float inv_inner = rsqrtf(tot0 * inv_w + eps_inner);
        float4 sh = rgn_scale4(cur, inv_inner, inner_w, wi);
        cur = make_float4(vb.x + sh.x, vb.y + sh.y, vb.z + sh.z, vb.w + sh.w);
    } else if (has_add) {
        cur = make_float4(cur.x + vb.x, cur.y + vb.y, cur.z + vb.z, cur.w + vb.w);
    }
    if (has_post) {
        float tot1 = rgn_grid_sum(rgn_sq4(cur), sm_w, sm_tot, part, cnt, row, sp, splits, phase++, tid);
        float inv_post = rsqrtf(tot1 * inv_w + eps_post);
        cur = rgn_scale4(cur, inv_post, post_w, wp);
    }
    float4 xv = rgn_blend4(cur, rv, gv);
    if (has_next) {
        if (save_x) {
            rgn_st4<MIX>(out_x, off, xv, (flags & B_OUTX) != 0u);
        }
        float tot2 = rgn_grid_sum(rgn_sq4(xv), sm_w, sm_tot, part, cnt, row, sp, splits, phase++, tid);
        float inv_next = rsqrtf(tot2 * inv_w + eps_next);
        float4 hv = rgn_scale4(xv, inv_next, next_w, wn);
        rgn_st4<MIX>(out, off, hv, (flags & B_OUT) != 0u);
    } else {
        rgn_st4<MIX>(out, off, xv, (flags & B_OUT) != 0u);
    }
    rgn_finish_counters(cnt, row, splits, phase, tid);
}

// Two-trip path with all operands preloaded into registers.
template <bool MIX, u32 TRIPS>
TESSERA_FN void rgn_small_tn_run(
    const u8* a, const u8* b, const u8* resid, const u8* w_inner, const u8* w_post,
    const u8* gate, const u8* w_next, u8* out, u8* out_x, float* part, u32* cnt,
    u32 width, u32 splits, u32 flags, float eps_inner, float eps_post, float eps_next) {
    __shared__ float sm_w[4];
    __shared__ float sm_tot;
    u32 sp = blockIdx.x;
    u32 row = blockIdx.y;
    u32 tid = threadIdx.x;
    u32 chunk_w = TRIPS << 9;
    u32 col0 = sp * chunk_w + (tid << 2);
    u64 row_base = u64(row) * u64(width);
    float inv_w = 1.0f / float(width);

    bool has_inner = (flags & F_HAS_INNER) != 0u;
    bool inner_w = (flags & F_INNER_W) != 0u;
    bool has_add = (flags & F_HAS_ADD) != 0u;
    bool has_post = (flags & F_HAS_POST) != 0u;
    bool post_w = (flags & F_POST_W) != 0u;
    bool has_next = (flags & F_HAS_NEXT) != 0u;
    bool next_w = (flags & F_NEXT_W) != 0u;
    bool save_x = (flags & F_SAVE_X) != 0u;

    // Load every operand into registers upfront so DRAM latency overlaps the
    // first grid barrier instead of following each one.
    float4 one4 = make_float4(1.f, 1.f, 1.f, 1.f);
    float4 zero4 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 vals[TRIPS], vb[TRIPS], rv[TRIPS], gv[TRIPS], wi[TRIPS], wp[TRIPS], wn[TRIPS];
#pragma unroll
    for (u32 t = 0u; t < TRIPS; t++) {
        u32 col = col0 + (t << 9);
        u64 off = row_base + u64(col);
        vals[t] = rgn_ld4<MIX>(a, off, (flags & B_A) != 0u);
        vb[t] = has_add ? rgn_ld4<MIX>(b, off, (flags & B_B) != 0u) : zero4;
        rv[t] = rgn_ld4<MIX>(resid, off, (flags & B_R) != 0u);
        gv[t] = rgn_ld4<MIX>(gate, u64(col), (flags & B_G) != 0u);
        wi[t] = (has_inner && inner_w) ? rgn_ld4<MIX>(w_inner, u64(col), (flags & B_WI) != 0u) : one4;
        wp[t] = (has_post && post_w) ? rgn_ld4<MIX>(w_post, u64(col), (flags & B_WP) != 0u) : one4;
        wn[t] = (has_next && next_w) ? rgn_ld4<MIX>(w_next, u64(col), (flags & B_WN) != 0u) : one4;
    }

    u32 phase = 0u;
    if (has_inner) {
        float sq0 = 0.0f;
#pragma unroll
        for (u32 t = 0u; t < TRIPS; t++) sq0 += rgn_sq4(vals[t]);
        float tot0 = rgn_grid_sum(sq0, sm_w, sm_tot, part, cnt, row, sp, splits, phase++, tid);
        float inv_inner = rsqrtf(tot0 * inv_w + eps_inner);
#pragma unroll
        for (u32 t = 0u; t < TRIPS; t++) {
            float4 sh = rgn_scale4(vals[t], inv_inner, inner_w, wi[t]);
            vals[t] = make_float4(vb[t].x + sh.x, vb[t].y + sh.y, vb[t].z + sh.z, vb[t].w + sh.w);
        }
    } else {
#pragma unroll
        for (u32 t = 0u; t < TRIPS; t++) {
            vals[t] = make_float4(vals[t].x + vb[t].x, vals[t].y + vb[t].y,
                                  vals[t].z + vb[t].z, vals[t].w + vb[t].w);
        }
    }
    if (has_post) {
        float sq1 = 0.0f;
#pragma unroll
        for (u32 t = 0u; t < TRIPS; t++) sq1 += rgn_sq4(vals[t]);
        float tot1 = rgn_grid_sum(sq1, sm_w, sm_tot, part, cnt, row, sp, splits, phase++, tid);
        float inv_post = rsqrtf(tot1 * inv_w + eps_post);
#pragma unroll
        for (u32 t = 0u; t < TRIPS; t++) vals[t] = rgn_scale4(vals[t], inv_post, post_w, wp[t]);
    }
    float sq2 = 0.0f;
#pragma unroll
    for (u32 t = 0u; t < TRIPS; t++) {
        u64 off = row_base + u64(col0 + (t << 9));
        float4 xv = rgn_blend4(vals[t], rv[t], gv[t]);
        if (has_next) {
            if (save_x) rgn_st4<MIX>(out_x, off, xv, (flags & B_OUTX) != 0u);
            vals[t] = xv;
            sq2 += rgn_sq4(xv);
        } else {
            rgn_st4<MIX>(out, off, xv, (flags & B_OUT) != 0u);
        }
    }
    if (has_next) {
        float tot2 = rgn_grid_sum(sq2, sm_w, sm_tot, part, cnt, row, sp, splits, phase++, tid);
        float inv_next = rsqrtf(tot2 * inv_w + eps_next);
#pragma unroll
        for (u32 t = 0u; t < TRIPS; t++) {
            u64 off = row_base + u64(col0 + (t << 9));
            rgn_st4<MIX>(out, off, rgn_scale4(vals[t], inv_next, next_w, wn[t]), (flags & B_OUT) != 0u);
        }
    }
    rgn_finish_counters(cnt, row, splits, phase, tid);
}

// Multi-trip path for TRIPS = 3..4 with upfront L1 prefetches (register budget
// is too tight to preload every operand).
template <bool MIX, u32 TRIPS>
TESSERA_FN void rgn_small_tn_lazy_run(
    const u8* a, const u8* b, const u8* resid, const u8* w_inner, const u8* w_post,
    const u8* gate, const u8* w_next, u8* out, u8* out_x, float* part, u32* cnt,
    u32 width, u32 splits, u32 flags, float eps_inner, float eps_post, float eps_next) {
    __shared__ float sm_w[4];
    __shared__ float sm_tot;
    u32 sp = blockIdx.x;
    u32 row = blockIdx.y;
    u32 tid = threadIdx.x;
    u32 chunk_w = TRIPS << 9;
    u32 col0 = sp * chunk_w + (tid << 2);
    u64 row_base = u64(row) * u64(width);
    float inv_w = 1.0f / float(width);

    bool has_inner = (flags & F_HAS_INNER) != 0u;
    bool inner_w = (flags & F_INNER_W) != 0u;
    bool has_add = (flags & F_HAS_ADD) != 0u;
    bool has_post = (flags & F_HAS_POST) != 0u;
    bool post_w = (flags & F_POST_W) != 0u;
    bool has_next = (flags & F_HAS_NEXT) != 0u;
    bool next_w = (flags & F_NEXT_W) != 0u;
    bool save_x = (flags & F_SAVE_X) != 0u;

    // Issue non-blocking L1 prefetches for downstream vectors upfront.
#pragma unroll
    for (u32 t = 0u; t < TRIPS; t++) {
        u32 col = col0 + (t << 9);
        u64 off = row_base + u64(col);
        if (has_add) rgn_prefetch<MIX>(b, off, (flags & B_B) != 0u);
        rgn_prefetch<MIX>(resid, off, (flags & B_R) != 0u);
        if (has_inner && inner_w) rgn_prefetch<MIX>(w_inner, u64(col), (flags & B_WI) != 0u);
        if (has_post && post_w) rgn_prefetch<MIX>(w_post, u64(col), (flags & B_WP) != 0u);
        rgn_prefetch<MIX>(gate, u64(col), (flags & B_G) != 0u);
        if (has_next && next_w) rgn_prefetch<MIX>(w_next, u64(col), (flags & B_WN) != 0u);
    }

    float4 vals[TRIPS];
    u32 phase = 0u;
    if (has_inner) {
        float sq0 = 0.0f;
#pragma unroll
        for (u32 t = 0u; t < TRIPS; t++) {
            u64 off = row_base + u64(col0 + (t << 9));
            vals[t] = rgn_ld4<MIX>(a, off, (flags & B_A) != 0u);
            sq0 += rgn_sq4(vals[t]);
        }
        float tot0 = rgn_grid_sum(sq0, sm_w, sm_tot, part, cnt, row, sp, splits, phase++, tid);
        float inv_inner = rsqrtf(tot0 * inv_w + eps_inner);
#pragma unroll
        for (u32 t = 0u; t < TRIPS; t++) {
            u32 col = col0 + (t << 9);
            u64 off = row_base + u64(col);
            float4 wi = inner_w ? rgn_ld4<MIX>(w_inner, u64(col), (flags & B_WI) != 0u)
                                : make_float4(1.f, 1.f, 1.f, 1.f);
            float4 sh = rgn_scale4(vals[t], inv_inner, inner_w, wi);
            float4 vb = rgn_ld4<MIX>(b, off, (flags & B_B) != 0u);
            vals[t] = make_float4(vb.x + sh.x, vb.y + sh.y, vb.z + sh.z, vb.w + sh.w);
        }
    } else {
#pragma unroll
        for (u32 t = 0u; t < TRIPS; t++) {
            u64 off = row_base + u64(col0 + (t << 9));
            float4 va = rgn_ld4<MIX>(a, off, (flags & B_A) != 0u);
            if (has_add) {
                float4 vb = rgn_ld4<MIX>(b, off, (flags & B_B) != 0u);
                va = make_float4(va.x + vb.x, va.y + vb.y, va.z + vb.z, va.w + vb.w);
            }
            vals[t] = va;
        }
    }
    if (has_post) {
        float sq1 = 0.0f;
#pragma unroll
        for (u32 t = 0u; t < TRIPS; t++) sq1 += rgn_sq4(vals[t]);
        float tot1 = rgn_grid_sum(sq1, sm_w, sm_tot, part, cnt, row, sp, splits, phase++, tid);
        float inv_post = rsqrtf(tot1 * inv_w + eps_post);
#pragma unroll
        for (u32 t = 0u; t < TRIPS; t++) {
            u32 col = col0 + (t << 9);
            float4 wp = post_w ? rgn_ld4<MIX>(w_post, u64(col), (flags & B_WP) != 0u)
                               : make_float4(1.f, 1.f, 1.f, 1.f);
            vals[t] = rgn_scale4(vals[t], inv_post, post_w, wp);
        }
    }
    float sq2 = 0.0f;
#pragma unroll
    for (u32 t = 0u; t < TRIPS; t++) {
        u32 col = col0 + (t << 9);
        u64 off = row_base + u64(col);
        float4 rv = rgn_ld4<MIX>(resid, off, (flags & B_R) != 0u);
        float4 gv = rgn_ld4<MIX>(gate, u64(col), (flags & B_G) != 0u);
        float4 xv = rgn_blend4(vals[t], rv, gv);
        if (has_next) {
            if (save_x) rgn_st4<MIX>(out_x, off, xv, (flags & B_OUTX) != 0u);
            vals[t] = xv;
            sq2 += rgn_sq4(xv);
        } else {
            rgn_st4<MIX>(out, off, xv, (flags & B_OUT) != 0u);
        }
    }
    if (has_next) {
        float tot2 = rgn_grid_sum(sq2, sm_w, sm_tot, part, cnt, row, sp, splits, phase++, tid);
        float inv_next = rsqrtf(tot2 * inv_w + eps_next);
#pragma unroll
        for (u32 t = 0u; t < TRIPS; t++) {
            u32 col = col0 + (t << 9);
            u64 off = row_base + u64(col);
            float4 wn = next_w ? rgn_ld4<MIX>(w_next, u64(col), (flags & B_WN) != 0u)
                               : make_float4(1.f, 1.f, 1.f, 1.f);
            float4 hv = rgn_scale4(vals[t], inv_next, next_w, wn);
            rgn_st4<MIX>(out, off, hv, (flags & B_OUT) != 0u);
        }
    }
    rgn_finish_counters(cnt, row, splits, phase, tid);
}

}  // namespace

#define RGN_T1_DEF(NAME, MIX)                                                                 \
    extern "C" __global__ __launch_bounds__(128, 4) void NAME(                                \
        const u8* a, const u8* b, const u8* resid, const u8* w_inner, const u8* w_post,       \
        const u8* gate, const u8* w_next, u8* out, u8* out_x, float* part, u32* cnt,          \
        u32 width, u32 splits, u32 flags, float eps_inner, float eps_post, float eps_next) {  \
        rgn_small_t1_run<MIX>(a, b, resid, w_inner, w_post, gate, w_next, out, out_x, part,   \
                              cnt, width, splits, flags, eps_inner, eps_post, eps_next);      \
    }

#define RGN_TN_DEF(NAME, MIX, TRIPS, RUN)                                                          \
    extern "C" __global__ __launch_bounds__(128, 4) void NAME(                                \
        const u8* a, const u8* b, const u8* resid, const u8* w_inner, const u8* w_post,       \
        const u8* gate, const u8* w_next, u8* out, u8* out_x, float* part, u32* cnt,          \
        u32 width, u32 splits, u32 flags, float eps_inner, float eps_post, float eps_next) {  \
        RUN<MIX, TRIPS>(a, b, resid, w_inner, w_post, gate, w_next, out, out_x,               \
                                     part, cnt, width, splits, flags, eps_inner, eps_post,    \
                                     eps_next);                                               \
    }

RGN_T1_DEF(cuda_rgn_small_t1_f32, false)
RGN_T1_DEF(cuda_rgn_small_t1_mix, true)
RGN_TN_DEF(cuda_rgn_small_t2_f32, false, 2u, rgn_small_tn_run)
RGN_TN_DEF(cuda_rgn_small_t2_mix, true, 2u, rgn_small_tn_run)
RGN_TN_DEF(cuda_rgn_small_t3_f32, false, 3u, rgn_small_tn_lazy_run)
RGN_TN_DEF(cuda_rgn_small_t3_mix, true, 3u, rgn_small_tn_lazy_run)
RGN_TN_DEF(cuda_rgn_small_t4_f32, false, 4u, rgn_small_tn_lazy_run)
RGN_TN_DEF(cuda_rgn_small_t4_mix, true, 4u, rgn_small_tn_lazy_run)

#endif
