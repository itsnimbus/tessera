// Fused CUDA HyperConn residual injection kernels.

#include <tessera/1/core>

using namespace tessera;

#ifndef HCP_THREADS
#define HCP_THREADS 256
#endif
#ifndef HCP_NORM_THREADS
#define HCP_NORM_THREADS 320
#endif

#if defined(TESSERA_CUDA)

namespace {

TESSERA_FN float hc_ld1(const void* p, u64 o, bool bf16) {
    return bf16 ? prim::from_bf16(static_cast<const u16*>(p)[o]) : static_cast<const float*>(p)[o];
}

TESSERA_FN float4 hc_ld4(const void* p, u64 o, bool bf16) {
    if (bf16) {
        uint2 u = *reinterpret_cast<const uint2*>(static_cast<const u16*>(p) + o);
        return make_float4(
            prim::from_bf16(u16(u.x)), prim::from_bf16(u16(u.x >> 16u)),
            prim::from_bf16(u16(u.y)), prim::from_bf16(u16(u.y >> 16u)));
    }
    return *reinterpret_cast<const float4*>(static_cast<const float*>(p) + o);
}

TESSERA_FN void hc_ld8(const void* p, u64 o, bool bf16, float4& a, float4& b) {
    if (bf16) {
        uint4 u = *reinterpret_cast<const uint4*>(static_cast<const u16*>(p) + o);
        a = make_float4(
            prim::from_bf16(u16(u.x)), prim::from_bf16(u16(u.x >> 16u)),
            prim::from_bf16(u16(u.y)), prim::from_bf16(u16(u.y >> 16u)));
        b = make_float4(
            prim::from_bf16(u16(u.z)), prim::from_bf16(u16(u.z >> 16u)),
            prim::from_bf16(u16(u.w)), prim::from_bf16(u16(u.w >> 16u)));
    } else {
        const float4* f = reinterpret_cast<const float4*>(static_cast<const float*>(p) + o);
        a = f[0];
        b = f[1];
    }
}

TESSERA_FN void hc_st1(void* p, u64 o, bool bf16, float v) {
    if (bf16) {
        static_cast<u16*>(p)[o] = prim::to_bf16(v);
    } else {
        static_cast<float*>(p)[o] = v;
    }
}

TESSERA_FN void hc_st8(void* p, u64 o, bool bf16, float4 a, float4 b) {
    if (bf16) {
        *reinterpret_cast<uint4*>(static_cast<u16*>(p) + o) = make_uint4(
            prim::to_bf16x2(a.x, a.y), prim::to_bf16x2(a.z, a.w),
            prim::to_bf16x2(b.x, b.y), prim::to_bf16x2(b.z, b.w));
    } else {
        float4* f = reinterpret_cast<float4*>(static_cast<float*>(p) + o);
        f[0] = a;
        f[1] = b;
    }
}

TESSERA_FN void hc_st8_round(void* p, u64 o, bool bf16, float4& a, float4& b) {
    if (bf16) {
        uint4 u = make_uint4(
            prim::to_bf16x2(a.x, a.y), prim::to_bf16x2(a.z, a.w),
            prim::to_bf16x2(b.x, b.y), prim::to_bf16x2(b.z, b.w));
        *reinterpret_cast<uint4*>(static_cast<u16*>(p) + o) = u;
        a = make_float4(
            prim::from_bf16(u16(u.x)), prim::from_bf16(u16(u.x >> 16u)),
            prim::from_bf16(u16(u.y)), prim::from_bf16(u16(u.y >> 16u)));
        b = make_float4(
            prim::from_bf16(u16(u.z)), prim::from_bf16(u16(u.z >> 16u)),
            prim::from_bf16(u16(u.w)), prim::from_bf16(u16(u.w >> 16u)));
    } else {
        float4* f = reinterpret_cast<float4*>(static_cast<float*>(p) + o);
        f[0] = a;
        f[1] = b;
    }
}

TESSERA_FN float hc_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

TESSERA_FN float4 hc_axpy4(float4 a, float4 y, float iv) {
    return make_float4(a.x + y.x * iv, a.y + y.y * iv, a.z + y.z * iv, a.w + y.w * iv);
}

template <bool GATED>
TESSERA_FN void hc_post_body(
    const void* __restrict__ hyper, const void* __restrict__ y, const void* __restrict__ inj,
    const void* __restrict__ y2, const void* __restrict__ gate,
    void* __restrict__ out, u32 rows, u32 hc, u32 hidden,
    bool h_bf16, bool y_bf16, bool i_bf16, bool o_bf16, bool y2_bf16, bool g2_bf16) {
    u64 idx = u64(blockIdx.x) * 256u + threadIdx.x;
    if ((hidden & 7u) == 0u) {
        u32 h8 = hidden >> 3u;
        if (idx >= u64(rows) * h8) return;
        u64 r = idx / h8, c8 = idx - r * h8;
        float4 y0, y1;
        hc_ld8(y, idx << 3u, y_bf16, y0, y1);
        if constexpr (GATED) {
            float sg = hc_sigmoid(hc_ld1(gate, r, g2_bf16));
            float4 s0, s1;
            hc_ld8(y2, idx << 3u, y2_bf16, s0, s1);
            y0 = hc_axpy4(y0, s0, sg);
            y1 = hc_axpy4(y1, s1, sg);
        }
        if (hc == 4u) {
            float4 iv4 = hc_ld4(inj, r * 4u, i_bf16);
            float ivs[4] = {iv4.x, iv4.y, iv4.z, iv4.w};
            u64 base = (r * 4u) * hidden + (c8 << 3u);
            float4 h0[4], h1[4];
#pragma unroll
            for (u32 h = 0u; h < 4u; h++) hc_ld8(hyper, base + u64(h) * hidden, h_bf16, h0[h], h1[h]);
#pragma unroll
            for (u32 h = 0u; h < 4u; h++) {
                hc_st8(
                    out, base + u64(h) * hidden, o_bf16,
                    hc_axpy4(h0[h], y0, ivs[h]), hc_axpy4(h1[h], y1, ivs[h]));
            }
            return;
        }
        for (u32 h = 0u; h < hc; h++) {
            u64 off = (r * hc + h) * hidden + (c8 << 3u);
            float4 h0, h1;
            hc_ld8(hyper, off, h_bf16, h0, h1);
            float iv = hc_ld1(inj, r * hc + h, i_bf16);
            hc_st8(out, off, o_bf16, hc_axpy4(h0, y0, iv), hc_axpy4(h1, y1, iv));
        }
    } else if (idx < u64(rows) * hidden) {
        u64 r = idx / hidden, c = idx - r * hidden;
        float yv = hc_ld1(y, idx, y_bf16);
        if constexpr (GATED) {
            yv += hc_ld1(y2, idx, y2_bf16) * hc_sigmoid(hc_ld1(gate, r, g2_bf16));
        }
        for (u32 h = 0u; h < hc; h++) {
            u64 off = (r * hc + h) * hidden + c;
            hc_st1(out, off, o_bf16, hc_ld1(hyper, off, h_bf16) + yv * hc_ld1(inj, r * hc + h, i_bf16));
        }
    }
}

// Fused HyperConn residual injection and grouped RMSNorm.
template <bool GATED>
TESSERA_FN void hc_post_norm_body(
    const void* __restrict__ hyper, const void* __restrict__ y, const void* __restrict__ inj,
    const void* __restrict__ gain, const void* __restrict__ y2, const void* __restrict__ gate,
    void* __restrict__ hn, void* __restrict__ hyper_next,
    u32 rows, u32 hc, u32 hidden, float eps,
    bool h_bf16, bool y_bf16, bool i_bf16, bool g_bf16, bool hn_bf16, bool o_bf16,
    bool y2_bf16, bool g2_bf16) {
    u32 rh = blockIdx.x;
    u32 r = rh / hc;
    u32 h = rh - r * hc;
    if (r >= rows) return;

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    __shared__ float ws[10];

    float iv = hc_ld1(inj, u64(r) * hc + h, i_bf16);
    float sg = 0.0f;
    if constexpr (GATED) sg = hc_sigmoid(hc_ld1(gate, r, g2_bf16));
    u64 off_h = u64(rh) * hidden;
    u64 off_y = u64(r) * hidden;
    u64 off_g = u64(h) * hidden;

    if ((hidden & 7u) == 0u && hidden <= 2560u) {
        u32 c = tid << 3u;
        float4 o0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 o1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float s = 0.0f;
        if (c < hidden) {
            float4 h0, h1, y0, y1;
            hc_ld8(hyper, off_h + c, h_bf16, h0, h1);
            hc_ld8(y, off_y + c, y_bf16, y0, y1);
            if constexpr (GATED) {
                float4 s0, s1;
                hc_ld8(y2, off_y + c, y2_bf16, s0, s1);
                y0 = hc_axpy4(y0, s0, sg);
                y1 = hc_axpy4(y1, s1, sg);
            }
            o0 = hc_axpy4(h0, y0, iv);
            o1 = hc_axpy4(h1, y1, iv);
            hc_st8_round(hyper_next, off_h + c, o_bf16, o0, o1);
            s = o0.x * o0.x + o0.y * o0.y + o0.z * o0.z + o0.w * o0.w
              + o1.x * o1.x + o1.y * o1.y + o1.z * o1.z + o1.w * o1.w;
        }
#pragma unroll
        for (u32 off = 16u; off > 0u; off >>= 1u) s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
        if (lane == 0u) ws[warp] = s;
        prim::block_sync();
        float tot = (lane < 10u) ? ws[lane] : 0.0f;
#pragma unroll
        for (u32 off = 16u; off > 0u; off >>= 1u) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, off);
        float inv = rsqrtf(tot / float(hidden) + eps);
        if (c < hidden) {
            float4 ga, gb;
            hc_ld8(gain, off_g + c, g_bf16, ga, gb);
            float4 n0 = make_float4(
                fmaf(o0.x * inv, ga.x, o0.x * inv), fmaf(o0.y * inv, ga.y, o0.y * inv),
                fmaf(o0.z * inv, ga.z, o0.z * inv), fmaf(o0.w * inv, ga.w, o0.w * inv));
            float4 n1 = make_float4(
                fmaf(o1.x * inv, gb.x, o1.x * inv), fmaf(o1.y * inv, gb.y, o1.y * inv),
                fmaf(o1.z * inv, gb.z, o1.z * inv), fmaf(o1.w * inv, gb.w, o1.w * inv));
            hc_st8(hn, off_h + c, hn_bf16, n0, n1);
        }
        return;
    }

    float s = 0.0f;
    for (u64 c = tid; c < hidden; c += 320u) {
        float yv = hc_ld1(y, off_y + c, y_bf16);
        if constexpr (GATED) yv += hc_ld1(y2, off_y + c, y2_bf16) * sg;
        float v = hc_ld1(hyper, off_h + c, h_bf16) + yv * iv;
        if (o_bf16) {
            u16 bv = prim::to_bf16(v);
            static_cast<u16*>(hyper_next)[off_h + c] = bv;
            v = prim::from_bf16(bv);
        } else {
            static_cast<float*>(hyper_next)[off_h + c] = v;
        }
        s += v * v;
    }
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u) s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
    if (lane == 0u) ws[warp] = s;
    prim::block_sync();
    float tot = (lane < 10u) ? ws[lane] : 0.0f;
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, off);
    float inv = rsqrtf(tot / float(hidden) + eps);
    for (u64 c = tid; c < hidden; c += 320u) {
        float rv = hc_ld1(hyper_next, off_h + c, o_bf16) * inv;
        float gv = hc_ld1(gain, off_g + c, g_bf16);
        hc_st1(hn, off_h + c, hn_bf16, fmaf(rv, gv, rv));
    }
}

}  // namespace

#define HC_POST_ENTRY(NAME, GATED, H, Y, I, O, Y2, G2)                                             \
    extern "C" __global__ __launch_bounds__(HCP_THREADS) void NAME(                                \
        const void* __restrict__ hyper, const void* __restrict__ y, const void* __restrict__ inj,  \
        void* __restrict__ out, u32 rows, u32 hc, u32 hidden, u32 flags) {                         \
        (void)flags;                                                                               \
        hc_post_body<GATED>(hyper, y, inj, nullptr, nullptr, out, rows, hc, hidden, H, Y, I, O,    \
                            Y2, G2);                                                               \
    }

#define HC_POST_GATED_ENTRY(NAME, H, Y, I, O, Y2, G2)                                              \
    extern "C" __global__ __launch_bounds__(HCP_THREADS) void NAME(                                \
        const void* __restrict__ hyper, const void* __restrict__ y, const void* __restrict__ inj,  \
        const void* __restrict__ y2, const void* __restrict__ gate, void* __restrict__ out,        \
        u32 rows, u32 hc, u32 hidden, u32 flags) {                                                 \
        (void)flags;                                                                               \
        hc_post_body<true>(hyper, y, inj, y2, gate, out, rows, hc, hidden, H, Y, I, O, Y2, G2);    \
    }

#define HC_PN_ENTRY(NAME, H, Y, I, G, HN, O)                                                       \
    extern "C" __global__ __launch_bounds__(HCP_NORM_THREADS) void NAME(                           \
        const void* __restrict__ hyper, const void* __restrict__ y, const void* __restrict__ inj,  \
        const void* __restrict__ gain, void* __restrict__ hn, void* __restrict__ hyper_next,       \
        u32 rows, u32 hc, u32 hidden, float eps, u32 flags) {                                      \
        (void)flags;                                                                               \
        hc_post_norm_body<false>(hyper, y, inj, gain, nullptr, nullptr, hn, hyper_next, rows, hc,  \
                                 hidden, eps, H, Y, I, G, HN, O, false, false);                    \
    }

#define HC_PN_GATED_ENTRY(NAME, H, Y, I, G, HN, O, Y2, G2)                                         \
    extern "C" __global__ __launch_bounds__(HCP_NORM_THREADS) void NAME(                           \
        const void* __restrict__ hyper, const void* __restrict__ y, const void* __restrict__ inj,  \
        const void* __restrict__ gain, const void* __restrict__ y2, const void* __restrict__ gate, \
        void* __restrict__ hn, void* __restrict__ hyper_next, u32 rows, u32 hc, u32 hidden,        \
        float eps, u32 flags) {                                                                    \
        (void)flags;                                                                               \
        hc_post_norm_body<true>(hyper, y, inj, gain, y2, gate, hn, hyper_next, rows, hc, hidden,   \
                                eps, H, Y, I, G, HN, O, Y2, G2);                                   \
    }

HC_POST_ENTRY(cuda_hc_post_f32, false, false, false, false, false, false, false)
HC_POST_ENTRY(cuda_hc_post_bf16, false, true, true, true, true, false, false)
HC_POST_ENTRY(cuda_hc_post_mixed, false, (flags & 1u) != 0u, (flags & 2u) != 0u,
              (flags & 4u) != 0u, (flags & 8u) != 0u, false, false)
HC_POST_GATED_ENTRY(cuda_hc_post_gated_bf16, true, true, true, true, true, true)
HC_POST_GATED_ENTRY(cuda_hc_post_gated_mixed, (flags & 1u) != 0u, (flags & 2u) != 0u,
                    (flags & 4u) != 0u, (flags & 8u) != 0u, (flags & 16u) != 0u,
                    (flags & 32u) != 0u)

HC_PN_ENTRY(cuda_hc_post_norm_bf16, true, true, true, true, true, true)
HC_PN_ENTRY(cuda_hc_post_norm_f32, false, false, false, false, false, false)
HC_PN_ENTRY(cuda_hc_post_norm_mixed, (flags & 1u) != 0u, (flags & 2u) != 0u, (flags & 4u) != 0u,
            (flags & 8u) != 0u, (flags & 16u) != 0u, (flags & 32u) != 0u)
HC_PN_GATED_ENTRY(cuda_hc_post_norm_gated_bf16, true, true, true, true, true, true, true, true)
HC_PN_GATED_ENTRY(cuda_hc_post_norm_gated_mixed, (flags & 1u) != 0u, (flags & 2u) != 0u,
                  (flags & 4u) != 0u, (flags & 8u) != 0u, (flags & 16u) != 0u, (flags & 32u) != 0u,
                  (flags & 64u) != 0u, (flags & 128u) != 0u)

#undef HC_POST_ENTRY
#undef HC_POST_GATED_ENTRY
#undef HC_PN_ENTRY
#undef HC_PN_GATED_ENTRY

#endif  // defined(TESSERA_CUDA)
