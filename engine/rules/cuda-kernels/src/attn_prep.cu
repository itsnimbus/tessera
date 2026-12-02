// Fused CUDA attention prep, KV scatter, and gated multiply.

#include <tessera/1/core>

using namespace tessera;

#ifndef AP_NR_THREADS
#define AP_NR_THREADS 128
#endif
#ifndef AP_NR_MIN_GROUPS
#define AP_NR_MIN_GROUPS 4
#endif
#ifndef AP_VEC_THREADS
#define AP_VEC_THREADS 256
#endif

#if defined(TESSERA_CUDA)

namespace {

// Format codes: 0 = f32, 1 = bf16, 2 = fp8 e4m3.
template <u32 FMT>
TESSERA_FN float4 ap_load4(const u8* buf, u64 off) {
    if constexpr (FMT == 1u) {
        uint2 w = *reinterpret_cast<const uint2*>(buf + (off << 1u));
        return make_float4(
            __uint_as_float(w.x << 16u),
            __uint_as_float(w.x & 0xffff0000u),
            __uint_as_float(w.y << 16u),
            __uint_as_float(w.y & 0xffff0000u));
    }
    return *reinterpret_cast<const float4*>(buf + (off << 2u));
}

template <u32 FMT>
TESSERA_FN void ap_store4(u8* buf, u64 off, float4 v) {
    if constexpr (FMT == 1u) {
        *reinterpret_cast<uint2*>(buf + (off << 1u)) = make_uint2(
            prim::to_bf16x2(v.x, v.y),
            prim::to_bf16x2(v.z, v.w));
    } else if constexpr (FMT == 2u) {
        *reinterpret_cast<u32*>(buf + off) = prim::to_e4m3x4(v);
    } else {
        *reinterpret_cast<float4*>(buf + (off << 2u)) = v;
    }
}

// Kept layout mode: dense=0, ring=1, paged=2, interleaved=3.
TESSERA_FN u64 ap_kept_row(
    u32 mode,
    u32 param,
    u32 shift,
    u32 mask,
    const u32* table,
    u32 slot,
    u32 pos) {
    if (mode == 0u) return u64(slot) * u64(param) + u64(pos);
    if (mode == 1u) return u64(slot) * u64(param) + u64(pos % param);
    if (mode == 3u) return u64(pos) * u64(param) + u64(slot);
    u32 entry = table[u64(slot) * u64(param) + u64(pos >> shift)] & 0x3fffffffu;
    return (u64(entry) << shift) | u64(pos & mask);
}

TESSERA_FN float ap_warp_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

TESSERA_FN float4 ap_norm_chunk(float4 v, float4 g, float inv, bool plus_one) {
    float r0 = v.x * inv;
    float r1 = v.y * inv;
    float r2 = v.z * inv;
    float r3 = v.w * inv;
    if (plus_one) {
        return make_float4(
            fmaf(r0, g.x, r0),
            fmaf(r1, g.y, r1),
            fmaf(r2, g.z, r2),
            fmaf(r3, g.w, r3));
    }
    return make_float4(r0 * g.x, r1 * g.y, r2 * g.z, r3 * g.w);
}

TESSERA_FN float4 ap_bf16_round4(float4 v) {
    u32 lo = prim::to_bf16x2(v.x, v.y);
    u32 hi = prim::to_bf16x2(v.z, v.w);
    return make_float4(
        __uint_as_float(lo << 16u),
        __uint_as_float(lo & 0xffff0000u),
        __uint_as_float(hi << 16u),
        __uint_as_float(hi & 0xffff0000u));
}

// Cody-Waite for pos <= 131072, f64 reduction above.
TESSERA_FN void ap_rope_sincos(
    float pos_f,
    u32 pair,
    u32 rope_w,
    float log_step,
    float theta,
    bool is_full,
    float& sn,
    float& cs) {
    float ang = is_full
        ? (pos_f * powf(theta, -float(2u * pair) / float(rope_w)))
        : (pos_f * expf(float(pair) * log_step));
    float r;
    if (pos_f <= 131072.0f) {
        float k = rintf(ang * 0.15915494309189535f);
        r = fmaf(k, 1.7484555314695172e-7f, fmaf(-k, 6.2831854820251465f, ang));
    } else {
        double d = static_cast<double>(ang);
        double k = rint(d * 0.15915494309189533577);
        double rem = fma(-k, 6.28318530717958623200, d);
        r = static_cast<float>(fma(-k, 2.44929359829470641392e-16, rem));
    }
    sn = __sinf(r);
    cs = __cosf(r);
}

TESSERA_FN float ap_rot_half_elem(
    float cur,
    float partner,
    u32 pair,
    u32 rope_w,
    u32 turned,
    bool is_hi,
    float pos_f,
    float log_step,
    float theta,
    bool is_full) {
    if (pair >= turned) return cur;
    float sn, cs;
    ap_rope_sincos(pos_f, pair, rope_w, log_step, theta, is_full, sn, cs);
    return is_hi ? fmaf(partner, sn, cur * cs) : fmaf(-partner, sn, cur * cs);
}

TESSERA_FN void ap_rope_halves_chunk(
    float4& v,
    u32 chunk_base,
    u32 lane,
    u32 rot_off,
    u32 rope_w,
    u32 turned,
    float pos_f,
    float log_step,
    float theta,
    bool is_full) {
    u32 pairs = rope_w >> 1u;
    u32 xor_mask = pairs >> 2u;
    // All 32 lanes must execute warp shuffles unconditionally.
    float px = __shfl_xor_sync(0xffffffffu, v.x, xor_mask);
    float py = __shfl_xor_sync(0xffffffffu, v.y, xor_mask);
    float pz = __shfl_xor_sync(0xffffffffu, v.z, xor_mask);
    float pw = __shfl_xor_sync(0xffffffffu, v.w, xor_mask);
    u32 col = chunk_base + (lane << 2u);
    if (col >= rot_off && col < rot_off + rope_w) {
        u32 rel = col - rot_off;
        bool is_hi = rel >= pairs;
        u32 p0 = is_hi ? (rel - pairs) : rel;
        v.x = ap_rot_half_elem(v.x, px, p0, rope_w, turned, is_hi, pos_f, log_step, theta, is_full);
        v.y = ap_rot_half_elem(v.y, py, p0 + 1u, rope_w, turned, is_hi, pos_f, log_step, theta, is_full);
        v.z = ap_rot_half_elem(v.z, pz, p0 + 2u, rope_w, turned, is_hi, pos_f, log_step, theta, is_full);
        v.w = ap_rot_half_elem(v.w, pw, p0 + 3u, rope_w, turned, is_hi, pos_f, log_step, theta, is_full);
    }
}

TESSERA_FN void ap_rope_adj_chunk(
    float4& v,
    u32 chunk_base,
    u32 lane,
    u32 rot_off,
    u32 rope_w,
    u32 turned,
    float pos_f,
    float log_step,
    float theta,
    bool is_full) {
    u32 col = chunk_base + (lane << 2u);
    if (col >= rot_off && col < rot_off + rope_w) {
        u32 p0 = (col - rot_off) >> 1u;
        if (p0 < turned) {
            float sn, cs;
            ap_rope_sincos(pos_f, p0, rope_w, log_step, theta, is_full, sn, cs);
            float a = v.x;
            float b = v.y;
            v.x = fmaf(-b, sn, a * cs);
            v.y = fmaf(a, sn, b * cs);
        }
        u32 p1 = p0 + 1u;
        if (p1 < turned) {
            float sn, cs;
            ap_rope_sincos(pos_f, p1, rope_w, log_step, theta, is_full, sn, cs);
            float a = v.z;
            float b = v.w;
            v.z = fmaf(-b, sn, a * cs);
            v.w = fmaf(a, sn, b * cs);
        }
    }
}

TESSERA_FN void ap_rope_full256_halves(
    float4& lo,
    float4& hi,
    u32 lane,
    u32 turned,
    float pos_f,
    float log_step,
    float theta) {
    u32 p0 = lane << 2u;
    auto rot_pair = [&](float& a, float& b, u32 p) {
        if (p >= turned) return;
        float sn, cs;
        ap_rope_sincos(pos_f, p, 256u, log_step, theta, true, sn, cs);
        float x0 = a;
        float x1 = b;
        a = fmaf(-x1, sn, x0 * cs);
        b = fmaf(x0, sn, x1 * cs);
    };
    rot_pair(lo.x, hi.x, p0);
    rot_pair(lo.y, hi.y, p0 + 1u);
    rot_pair(lo.z, hi.z, p0 + 2u);
    rot_pair(lo.w, hi.w, p0 + 3u);
}

// One warp per (token, head): norm, RoPE, optional scatter.
template <u32 CHUNKS, u32 X_FMT, u32 W_FMT, u32 OUT_FMT, bool SCATTER>
TESSERA_FN void ap_norm_rope_body(
    const u8* __restrict__ x,
    const u8* __restrict__ w,
    const u32* __restrict__ pos,
    const u32* __restrict__ slots,
    const u32* __restrict__ table,
    u8* __restrict__ out,
    u32 rows,
    u32 heads,
    u32 head_dim,
    u32 in_row_stride,
    u32 in_head_stride,
    u32 in_off,
    u32 rot_off,
    u32 rope_w,
    u32 turned,
    u32 flags,
    float eps,
    float theta,
    float log_step,
    u32 kept_mode,
    u32 kept_param,
    u32 kept_shift,
    u32 kept_mask) {
    u32 warp_id = blockIdx.x * (blockDim.x >> 5u) + (threadIdx.x >> 5u);
    u32 total = rows * heads;
    if (warp_id >= total) return;
    u32 lane = threadIdx.x & 31u;
    u32 tok = warp_id / heads;
    u32 head = warp_id - tok * heads;
    u64 x_base = u64(tok) * u64(in_row_stride) + u64(head) * u64(in_head_stride) + u64(in_off);
    u32 c0 = lane << 2u;
    float4 v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float ss = 0.0f;
    if (c0 < head_dim) {
        v0 = ap_load4<X_FMT>(x, x_base + u64(c0));
        ss = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, v0.w * v0.w)));
    }
    float4 v1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if constexpr (CHUNKS == 2u) {
        u32 c1 = 128u + c0;
        if (c1 < head_dim) {
            v1 = ap_load4<X_FMT>(x, x_base + u64(c1));
            ss = fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, fmaf(v1.w, v1.w, ss))));
        }
    }
    float inv = rsqrtf(ap_warp_sum(ss) / float(head_dim) + eps);
    bool plus_one = (flags & 1u) != 0u;
    bool adjacent = (flags & 2u) != 0u;
    bool norm_bf16 = (flags & 4u) != 0u;
    bool rope_bf16 = (flags & 8u) != 0u;
    if (c0 < head_dim) {
        v0 = ap_norm_chunk(v0, ap_load4<W_FMT>(w, u64(c0)), inv, plus_one);
        if (norm_bf16) v0 = ap_bf16_round4(v0);
    }
    if constexpr (CHUNKS == 2u) {
        u32 c1 = 128u + c0;
        if (c1 < head_dim) {
            v1 = ap_norm_chunk(v1, ap_load4<W_FMT>(w, u64(c1)), inv, plus_one);
            if (norm_bf16) v1 = ap_bf16_round4(v1);
        }
    }
    u32 p_val = pos[tok];
    float pos_f = float(p_val);
    bool is_full = (rope_w == head_dim);
    if (adjacent) {
        ap_rope_adj_chunk(v0, 0u, lane, rot_off, rope_w, turned, pos_f, log_step, theta, is_full);
        if constexpr (CHUNKS == 2u) {
            ap_rope_adj_chunk(
                v1, 128u, lane, rot_off, rope_w, turned, pos_f, log_step, theta, is_full);
        }
    } else if constexpr (CHUNKS == 2u) {
        if (rope_w == 256u) {
            ap_rope_full256_halves(v0, v1, lane, turned, pos_f, log_step, theta);
        } else if (rot_off < 128u) {
            ap_rope_halves_chunk(
                v0, 0u, lane, rot_off, rope_w, turned, pos_f, log_step, theta, is_full);
        } else {
            ap_rope_halves_chunk(
                v1, 128u, lane, rot_off, rope_w, turned, pos_f, log_step, theta, is_full);
        }
    } else {
        ap_rope_halves_chunk(
            v0, 0u, lane, rot_off, rope_w, turned, pos_f, log_step, theta, is_full);
    }
    u64 dst_row = SCATTER
        ? ap_kept_row(kept_mode, kept_param, kept_shift, kept_mask, table, slots[tok], p_val)
        : u64(tok);
    u64 out_base = (dst_row * u64(heads) + u64(head)) * u64(head_dim);
    if (c0 < head_dim) {
        if (rope_bf16) v0 = ap_bf16_round4(v0);
        ap_store4<OUT_FMT>(out, out_base + u64(c0), v0);
    }
    if constexpr (CHUNKS == 2u) {
        u32 c1 = 128u + c0;
        if (c1 < head_dim) {
            if (rope_bf16) v1 = ap_bf16_round4(v1);
            ap_store4<OUT_FMT>(out, out_base + u64(c1), v1);
        }
    }
}

template <u32 X_FMT, u32 OUT_FMT>
TESSERA_FN void ap_slice_scatter_body(
    const u8* __restrict__ src,
    const u32* __restrict__ slots,
    const u32* __restrict__ pos,
    const u32* __restrict__ table,
    u8* __restrict__ out,
    u32 rows,
    u32 width,
    u32 in_stride,
    u32 in_off,
    u32 kept_mode,
    u32 kept_param,
    u32 kept_shift,
    u32 kept_mask) {
    u32 quads = width >> 2u;
    u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * quads) return;
    u32 r = idx / quads;
    u32 c = (idx - r * quads) << 2u;
    u64 src_off = u64(r) * u64(in_stride) + u64(in_off) + u64(c);
    u64 dst_row = ap_kept_row(kept_mode, kept_param, kept_shift, kept_mask, table, slots[r], pos[r]);
    u64 dst_off = dst_row * u64(width) + u64(c);
    ap_store4<OUT_FMT>(out, dst_off, ap_load4<X_FMT>(src, src_off));
}

TESSERA_FN float ap_gate_act(float v, u32 act_kind) {
    float s = 1.0f / (1.0f + expf(-v));
    return (act_kind == 0u) ? s : (v * s);
}

template <u32 O_FMT, u32 G_FMT, u32 Y_FMT>
TESSERA_FN void ap_strided_gate_mul_body(
    const u8* __restrict__ a,
    const u8* __restrict__ gate_src,
    u8* __restrict__ out,
    u32 rows,
    u32 width,
    u32 in_stride,
    u32 in_off,
    u32 act_kind) {
    u32 quads = width >> 2u;
    u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * quads) return;
    u32 r = idx / quads;
    u32 c = (idx - r * quads) << 2u;
    u64 a_off = u64(r) * u64(width) + u64(c);
    u64 g_off = u64(r) * u64(in_stride) + u64(in_off) + u64(c);
    float4 av = ap_load4<O_FMT>(a, a_off);
    float4 gv = ap_load4<G_FMT>(gate_src, g_off);
    float4 y = make_float4(
        av.x * ap_gate_act(gv.x, act_kind),
        av.y * ap_gate_act(gv.y, act_kind),
        av.z * ap_gate_act(gv.z, act_kind),
        av.w * ap_gate_act(gv.w, act_kind));
    ap_store4<Y_FMT>(out, a_off, y);
}

}  // namespace

#define AP_NORM_ROPE_DEF(NAME, CHUNKS, XF, WF, OF)                                                \
    extern "C" __global__ __launch_bounds__(AP_NR_THREADS, AP_NR_MIN_GROUPS) void NAME(           \
        const u8* x, const u8* w, const u32* pos, u8* out, u32 rows, u32 heads, u32 head_dim,     \
        u32 in_row_stride, u32 in_head_stride, u32 in_off, u32 rot_off, u32 rope_w, u32 turned,   \
        u32 flags, float eps, float theta, float log_step) {                                      \
        ap_norm_rope_body<CHUNKS, XF, WF, OF, false>(                                             \
            x, w, pos, nullptr, nullptr, out, rows, heads, head_dim, in_row_stride,               \
            in_head_stride, in_off, rot_off, rope_w, turned, flags, eps, theta, log_step, 0u, 0u, \
            0u, 0u);                                                                              \
    }

#define AP_NORM_ROPE_SCAT_DEF(NAME, CHUNKS, XF, WF, OF)                                           \
    extern "C" __global__ __launch_bounds__(AP_NR_THREADS, AP_NR_MIN_GROUPS) void NAME(           \
        const u8* x, const u8* w, const u32* pos, const u32* slots, const u32* table, u8* out,    \
        u32 rows, u32 heads, u32 head_dim, u32 in_row_stride, u32 in_head_stride, u32 in_off,     \
        u32 rot_off, u32 rope_w, u32 turned, u32 flags, float eps, float theta, float log_step,   \
        u32 kept_mode, u32 kept_param, u32 kept_shift, u32 kept_mask) {                           \
        ap_norm_rope_body<CHUNKS, XF, WF, OF, true>(                                              \
            x, w, pos, slots, table, out, rows, heads, head_dim, in_row_stride, in_head_stride,   \
            in_off, rot_off, rope_w, turned, flags, eps, theta, log_step, kept_mode, kept_param,  \
            kept_shift, kept_mask);                                                               \
    }

#define AP_NORM_ROPE_PAIR(TAG, CHUNKS, XF, WF)                                                    \
    AP_NORM_ROPE_DEF(cuda_norm_rope_##TAG##_f32, CHUNKS, XF, WF, 0u)                              \
    AP_NORM_ROPE_DEF(cuda_norm_rope_##TAG##_bf16, CHUNKS, XF, WF, 1u)                             \
    AP_NORM_ROPE_SCAT_DEF(cuda_norm_rope_scat_##TAG##_f32, CHUNKS, XF, WF, 0u)                    \
    AP_NORM_ROPE_SCAT_DEF(cuda_norm_rope_scat_##TAG##_bf16, CHUNKS, XF, WF, 1u)                   \
    AP_NORM_ROPE_SCAT_DEF(cuda_norm_rope_scat_##TAG##_fp8, CHUNKS, XF, WF, 2u)

AP_NORM_ROPE_PAIR(c1_ff, 1u, 0u, 0u)
AP_NORM_ROPE_PAIR(c1_fb, 1u, 0u, 1u)
AP_NORM_ROPE_PAIR(c1_bf, 1u, 1u, 0u)
AP_NORM_ROPE_PAIR(c1_bb, 1u, 1u, 1u)
AP_NORM_ROPE_PAIR(c2_ff, 2u, 0u, 0u)
AP_NORM_ROPE_PAIR(c2_fb, 2u, 0u, 1u)
AP_NORM_ROPE_PAIR(c2_bf, 2u, 1u, 0u)
AP_NORM_ROPE_PAIR(c2_bb, 2u, 1u, 1u)

#define AP_SLICE_SCAT_DEF(NAME, XF, OF)                                                           \
    extern "C" __global__ __launch_bounds__(AP_VEC_THREADS) void NAME(                            \
        const u8* src, const u32* slots, const u32* pos, const u32* table, u8* out, u32 rows,     \
        u32 width, u32 in_stride, u32 in_off, u32 kept_mode, u32 kept_param, u32 kept_shift,      \
        u32 kept_mask) {                                                                          \
        ap_slice_scatter_body<XF, OF>(                                                            \
            src, slots, pos, table, out, rows, width, in_stride, in_off, kept_mode, kept_param,   \
            kept_shift, kept_mask);                                                               \
    }

AP_SLICE_SCAT_DEF(cuda_slice_scat_f32_f32, 0u, 0u)
AP_SLICE_SCAT_DEF(cuda_slice_scat_f32_bf16, 0u, 1u)
AP_SLICE_SCAT_DEF(cuda_slice_scat_f32_fp8, 0u, 2u)
AP_SLICE_SCAT_DEF(cuda_slice_scat_bf16_f32, 1u, 0u)
AP_SLICE_SCAT_DEF(cuda_slice_scat_bf16_bf16, 1u, 1u)
AP_SLICE_SCAT_DEF(cuda_slice_scat_bf16_fp8, 1u, 2u)

#define AP_GATE_MUL_DEF(NAME, OF, GF, YF)                                                         \
    extern "C" __global__ __launch_bounds__(AP_VEC_THREADS) void NAME(                            \
        const u8* a, const u8* gate_src, u8* out, u32 rows, u32 width, u32 in_stride,             \
        u32 in_off, u32 act_kind) {                                                               \
        ap_strided_gate_mul_body<OF, GF, YF>(                                                     \
            a, gate_src, out, rows, width, in_stride, in_off, act_kind);                          \
    }

AP_GATE_MUL_DEF(cuda_strided_gate_mul_fff, 0u, 0u, 0u)
AP_GATE_MUL_DEF(cuda_strided_gate_mul_ffb, 0u, 0u, 1u)
AP_GATE_MUL_DEF(cuda_strided_gate_mul_fbf, 0u, 1u, 0u)
AP_GATE_MUL_DEF(cuda_strided_gate_mul_fbb, 0u, 1u, 1u)
AP_GATE_MUL_DEF(cuda_strided_gate_mul_bff, 1u, 0u, 0u)
AP_GATE_MUL_DEF(cuda_strided_gate_mul_bfb, 1u, 0u, 1u)
AP_GATE_MUL_DEF(cuda_strided_gate_mul_bbf, 1u, 1u, 0u)
AP_GATE_MUL_DEF(cuda_strided_gate_mul_bbb, 1u, 1u, 1u)

#endif  // TESSERA_CUDA
