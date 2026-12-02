// CUDA fused low-rank gate, blend and RMS norm kernels.

#include <tessera/1/core>

using namespace tessera;

// The rule defines GATE_MM_WARPS, GATE_MM_COLS and GATE_MM_PITCH.

namespace {

TESSERA_FN float4 cuda_gate_weight4(const u8* w, u32 idx4, u32 w_bf16) {
    if (w_bf16 != 0u) {
        uint2 v = *reinterpret_cast<const uint2*>(reinterpret_cast<const u16*>(w) + idx4);
        return make_float4(__uint_as_float(v.x << 16u), __uint_as_float(v.x & 0xFFFF0000u),
                           __uint_as_float(v.y << 16u), __uint_as_float(v.y & 0xFFFF0000u));
    }
    return *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(w) + idx4);
}

TESSERA_FN u32 gate_pack_bf16(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(lo), "f"(hi));
    return out;
#else
    return u32(prim::to_bf16(lo)) | (u32(prim::to_bf16(hi)) << 16u);
#endif
}

TESSERA_FN void gate_mma_bf16(float d[4], const u32 a[4], const u32 b[2]) {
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

TESSERA_FN float gate_tanh(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
#else
    return tanhf(x);
#endif
}

TESSERA_FN float4 gate_load_f4_cs(const float* base, u64 off, bool aligned4) {
    const float* p = base + off;
    if (aligned4) {
#if defined(__CUDA_ARCH__)
        float4 v;
        asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
                     : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                     : "l"(p));
        return v;
#else
        return *reinterpret_cast<const float4*>(p);
#endif
    }
    float2 lo = *reinterpret_cast<const float2*>(p);
    float2 hi = *reinterpret_cast<const float2*>(p + 2u);
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

TESSERA_FN void gate_store_f4_cs(float* p, float4 v) {
#if defined(__CUDA_ARCH__)
    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
#else
    *reinterpret_cast<float4*>(p) = v;
#endif
}

template <u32 KS>
TESSERA_FN void cuda_gate_mm_norm_body(
    const float* __restrict__ h,
    const float* __restrict__ m,
    const float* __restrict__ g,
    const u16* __restrict__ w_fg,
    const u16* __restrict__ w_mg,
    const u8* __restrict__ norm_w,
    float* __restrict__ out,
    float scale_a,
    float eps,
    u32 rows,
    u32 width,
    u32 stride_h,
    u32 off_h,
    u32 stride_m,
    u32 off_m,
    u32 w_bf16) {
    constexpr u32 RANK = KS * 16u;
    u32 row0 = blockIdx.x * GATE_MM_WARPS;
    if (row0 >= rows) return;

    __shared__ float sm_fg[2][GATE_MM_WARPS][GATE_MM_PITCH];
    __shared__ float sm_mg[2][GATE_MM_WARPS][GATE_MM_PITCH];
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 grp = lane >> 2u;
    u32 l = lane & 3u;

    u32 b_frag[KS][2];
    const float* gp =
        (grp < GATE_MM_WARPS && row0 + grp < rows) ? (g + u64(row0 + grp) * RANK) : nullptr;
#pragma unroll
    for (u32 ks = 0u; ks < KS; ks++) {
        u32 k0 = (ks << 4u) + (l << 1u);
        if (gp != nullptr) {
            float2 v0 = *reinterpret_cast<const float2*>(gp + k0);
            float2 v1 = *reinterpret_cast<const float2*>(gp + k0 + 8u);
            b_frag[ks][0] = gate_pack_bf16(v0.x, v0.y);
            b_frag[ks][1] = gate_pack_bf16(v1.x, v1.y);
        } else {
            b_frag[ks][0] = 0u;
            b_frag[ks][1] = 0u;
        }
    }

    u32 my_r = warp;
    u32 my_c4 = lane << 2u;
    u32 abs_r = row0 + my_r;
    bool row_ok = abs_r < rows;
    u64 h_base = u64(abs_r) * stride_h + off_h;
    u64 m_base = u64(abs_r) * stride_m + off_m;
    u64 o_base = u64(abs_r) * width;
    bool h_aligned4 = ((stride_h | off_h) & 3u) == 0u;
    bool m_aligned4 = ((stride_m | off_m) & 3u) == 0u;
    float my_sq = 0.0f;
    u32 stage = 0u;

    for (u32 c_base = 0u; c_base < width; c_base += GATE_MM_COLS) {
        u32 st = stage & 1u;
#pragma unroll
        for (u32 sub = 0u; sub < GATE_MM_COLS / (GATE_MM_WARPS * 8u); sub++) {
            u32 c_local = sub * (GATE_MM_WARPS * 8u) + (warp << 3u);
            u32 wn = c_base + c_local + grp;
            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (wn < width) {
                const u16* wf_row = w_fg + u64(wn) * RANK;
                const u16* wm_row = w_mg + u64(wn) * RANK;
#pragma unroll
                for (u32 ks = 0u; ks < KS; ks++) {
                    u32 k0 = (ks << 4u) + (l << 1u);
                    u32 a[4] = {
                        *reinterpret_cast<const u32*>(wf_row + k0),
                        *reinterpret_cast<const u32*>(wm_row + k0),
                        *reinterpret_cast<const u32*>(wf_row + k0 + 8u),
                        *reinterpret_cast<const u32*>(wm_row + k0 + 8u),
                    };
                    gate_mma_bf16(d, a, b_frag[ks]);
                }
            }
            u32 rl = l << 1u;
            if (rl >= GATE_MM_WARPS) continue;
            sm_fg[st][rl][c_local + grp] = d[0];
            sm_fg[st][rl + 1u][c_local + grp] = d[1];
            sm_mg[st][rl][c_local + grp] = d[2];
            sm_mg[st][rl + 1u][c_local + grp] = d[3];
        }
        prim::block_sync();
        u32 col = c_base + my_c4;
        if (row_ok && my_c4 < GATE_MM_COLS && col < width) {
            float4 hv = gate_load_f4_cs(h, h_base + col, h_aligned4);
            float4 mv = gate_load_f4_cs(m, m_base + col, m_aligned4);
            float4 fgv = *reinterpret_cast<const float4*>(&sm_fg[st][my_r][my_c4]);
            float4 mgv = *reinterpret_cast<const float4*>(&sm_mg[st][my_r][my_c4]);
            float4 vv;
            vv.x = hv.x + scale_a * (hv.x * gate_tanh(fgv.x)) + mv.x * gate_tanh(mgv.x);
            vv.y = hv.y + scale_a * (hv.y * gate_tanh(fgv.y)) + mv.y * gate_tanh(mgv.y);
            vv.z = hv.z + scale_a * (hv.z * gate_tanh(fgv.z)) + mv.z * gate_tanh(mgv.z);
            vv.w = hv.w + scale_a * (hv.w * gate_tanh(fgv.w)) + mv.w * gate_tanh(mgv.w);
            my_sq = fmaf(vv.w, vv.w, fmaf(vv.z, vv.z, fmaf(vv.y, vv.y, fmaf(vv.x, vv.x, my_sq))));
            *reinterpret_cast<float4*>(out + o_base + col) = vv;
        }
        stage++;
    }

#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u) {
        my_sq += __shfl_xor_sync(0xffffffffu, my_sq, off);
    }
    float sc = rsqrtf(my_sq / float(width) + eps);
    if (row_ok && my_c4 < GATE_MM_COLS) {
        for (u32 col = my_c4; col < width; col += GATE_MM_COLS) {
            float4 wv = cuda_gate_weight4(norm_w, col, w_bf16);
            float* p = out + o_base + col;
            float4 vv = *reinterpret_cast<const float4*>(p);
            gate_store_f4_cs(
                p,
                make_float4(vv.x * sc * wv.x, vv.y * sc * wv.y, vv.z * sc * wv.z, vv.w * sc * wv.w));
        }
    }
}

}  // namespace

#define CUDA_GATE_MM_NORM_ENTRY(NAME, KS)                                                      \
    extern "C" __global__ __launch_bounds__(GATE_MM_WARPS * TESSERA_LANES) void NAME(          \
        const float* __restrict__ h, const float* __restrict__ m, const float* __restrict__ g, \
        const u16* __restrict__ w_fg, const u16* __restrict__ w_mg,                            \
        const u8* __restrict__ norm_w, float* __restrict__ out, float scale_a, float eps,      \
        u32 rows, u32 width, u32 stride_h, u32 off_h, u32 stride_m, u32 off_m, u32 w_bf16) {   \
        cuda_gate_mm_norm_body<KS>(                                                            \
            h, m, g, w_fg, w_mg, norm_w, out, scale_a, eps, rows, width,                       \
            stride_h, off_h, stride_m, off_m, w_bf16);                                         \
    }

#if GATE_MM_WARPS == 8
CUDA_GATE_MM_NORM_ENTRY(cuda_gate_mm_norm_r8_32_k, 2u)
CUDA_GATE_MM_NORM_ENTRY(cuda_gate_mm_norm_r8_64_k, 4u)
CUDA_GATE_MM_NORM_ENTRY(cuda_gate_mm_norm_r8_128_k, 8u)
#else
#define GATE_MM_RANKS(PREFIX)                         \
    CUDA_GATE_MM_NORM_ENTRY(PREFIX##32_k, 2u)         \
    CUDA_GATE_MM_NORM_ENTRY(PREFIX##64_k, 4u)         \
    CUDA_GATE_MM_NORM_ENTRY(PREFIX##128_k, 8u)
#if GATE_MM_COLS == 64
GATE_MM_RANKS(cuda_gate_mm_r4_c64_f32_)
GATE_MM_RANKS(cuda_gate_mm_r4_c64_bf16_)
#else
GATE_MM_RANKS(cuda_gate_mm_r4_c128_f32_)
GATE_MM_RANKS(cuda_gate_mm_r4_c128_bf16_)
#endif
#endif
