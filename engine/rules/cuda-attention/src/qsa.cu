#include <tessera/1/core>
#include <tessera/1/mma>
#include "mla_common.cuh"
#include "qsa_batch.cuh"

#if defined(TESSERA_CUDA)

#define QSA_KEY_THREADS 128
#define QSA_TC_MIN_BLOCKS 4

constexpr u32 QSA_KEY_SMEM = 512u;

static __device__ __forceinline__ float qsa_load_f(const void* p, u64 idx, u32 is_bf16) {
    return (is_bf16 != 0u)
        ? __int_as_float(u32(static_cast<const u16*>(p)[idx]) << 16u)
        : static_cast<const float*>(p)[idx];
}

static __device__ __forceinline__ u16 qsa_f32_to_bf16_rn(float v) {
    u32 bits = __float_as_uint(v);
    u32 mag = bits & 0x7FFFFFFFu;
    if (mag > 0x7F800000u) return u16((bits >> 16u) | 0x0040u);
    if (mag == 0x7F800000u) return u16(bits >> 16u);
    u32 lsb = (bits >> 16u) & 1u;
    return u16((bits + (0x7FFFu + lsb)) >> 16u);
}

static __device__ __forceinline__ void qsa_store_bk(void* p, u64 idx, float v, u32 is_bf16) {
    if (is_bf16 != 0u) {
        static_cast<u16*>(p)[idx] = qsa_f32_to_bf16_rn(v);
    } else {
        static_cast<float*>(p)[idx] = v;
    }
}

static __device__ __forceinline__ float qsa_load_k(const void* p, u64 idx, u32 fmt) {
    if (fmt == 0u) {
        u8 b = static_cast<const u8*>(p)[idx];
        u32 h = attn_e4m3_f16x2(u16(b));
        return attn_f16_to_f32(u16(h & 0xFFFFu));
    }
    if (fmt == 1u) {
        u16 bits = static_cast<const u16*>(p)[idx];
        return __int_as_float(u32(bits) << 16u);
    }
    return static_cast<const float*>(p)[idx];
}

static __device__ __forceinline__ void qsa_sincos(float ang, float &sn, float &cs) {
    float abs_a = fabsf(ang);
    int k;
    float z;
    if (abs_a < 105615.0f) {
        k = __float2int_rn(ang * __uint_as_float(0x3f22f983u));
        float kf = float(k);
        z = fmaf(kf, __uint_as_float(0xbfc90fdau), ang);
        z = fmaf(kf, __uint_as_float(0xb3a22168u), z);
        z = fmaf(kf, __uint_as_float(0xa7c234c5u), z);
    } else if (abs_a == __uint_as_float(0x7f800000u) || isnan(ang)) {
        k = 0;
        z = ang * 0.0f;
    } else {
        u32 bits = __float_as_uint(ang);
        u32 m = (bits << 8u) | 0x80000000u;
        u32 exp_bits = (bits >> 23u) & 0xffu;
        u32 sh = exp_bits & 31u;
        u32 q = ((exp_bits & 224u) - 128u) >> 5u;
        u32 need = 6u - ((q > 4u) ? 4u : q);
        u32 w0 = 0u, w1 = 0u, w2 = 0u;
        u64 c = 0ull;
        const u32 tab[6] = {
            0x3c439041u, 0xdb629599u, 0xf534ddc0u,
            0xfc2757d1u, 0x4e441529u, 0xa2f9836eu
        };
#pragma unroll
        for (u32 i = 0u; i < 6u; i++) {
            u64 t = u64(tab[i]) * u64(m) + c;
            c = t >> 32;
            if (i <= need) {
                w2 = w1;
                w1 = w0;
                w0 = u32(t);
            }
        }
        if (need == 6u) {
            w2 = w1;
            w1 = w0;
            w0 = u32(c);
        }
        if (sh != 0u) {
            w0 = __funnelshift_l(w1, w0, sh);
            w1 = __funnelshift_l(w2, w1, sh);
        }
        u32 hi = w0 >> 30u;
        u32 f0 = __funnelshift_l(w1, w0, 2u);
        u32 f1 = w1 << 2u;
        int ki = int(hi + (f0 >> 31u));
        k = (int(bits) < 0) ? -ki : ki;
        u32 sgn = f0 ^ bits;
        u32 mask = u32(int(f0) >> 31);
        u64 mag = (u64(f0 ^ mask) << 32) | u64(f1 ^ mask);
        float zr = float(double(static_cast<long long>(mag)) * __longlong_as_double(0x3bf921fb54442d19ll));
        z = (int(sgn) < 0) ? -zr : zr;
    }
    float z2 = z * z;
    bool odd = (k & 1) != 0;
    float pc = fmaf(z2, __uint_as_float(0x37cbac00u), __uint_as_float(0xbab607edu));
    pc = fmaf(pc, z2, __uint_as_float(0x3d2aaabbu));
    pc = fmaf(pc, z2, __uint_as_float(0xbeffffffu));
    float cv = fmaf(pc, fmaf(z2, 1.0f, 0.0f), 1.0f);
    float ps = fmaf(__uint_as_float(0xb94d4153u), z2, __uint_as_float(0x3c0885e4u));
    ps = fmaf(ps, z2, __uint_as_float(0xbe2aaaa8u));
    float sv = fmaf(ps, fmaf(z2, z, 0.0f), z);
    float co = odd ? sv : cv;
    float so = odd ? cv : sv;
    cs = ((k + 1) & 2) ? (0.0f - co) : co;
    sn = (k & 2) ? (0.0f - so) : so;
}

static __device__ __forceinline__ void qsa_rms_scale(
    const float* src, u32 dim, float eps, float& out_scale, float& out_inv) {
    float max_abs = 0.0f;
#pragma unroll 1
    for (u32 d = 0u; d < dim; d++) {
        float a = fabsf(src[d]);
        if (a > max_abs) max_abs = a;
    }
    if (isfinite(max_abs) && (max_abs > 1e10f || (max_abs > 0.0f && max_abs < 1e-10f))) {
        float sc = fmaxf(max_abs, sqrtf(eps));
        if (sc > 0.0f) {
            float sq = 0.0f;
#pragma unroll 1
            for (u32 d = 0u; d < dim; d++) {
                float u = src[d] / sc;
                sq = fmaf(u, u, sq);
            }
            float eps_s = (eps / sc) / sc;
            out_scale = sc;
            out_inv = rsqrtf(sq / float(dim) + eps_s);
            return;
        }
    }
    float sq = 0.0f;
#pragma unroll 1
    for (u32 d = 0u; d < dim; d++) {
        float m = src[d];
        sq = fmaf(m, m, sq);
    }
    out_scale = 1.0f;
    out_inv = rsqrtf(sq / float(dim) + eps);
}

struct qsa_pool_acc {
    float h0, h1, l0, l1;
    __device__ __forceinline__ qsa_pool_acc() : h0(0.0f), h1(0.0f), l0(0.0f), l1(0.0f) {}
    __device__ __forceinline__ void add(float v) {
        if (v > -1.0f && v < 1.0f) {
            float x = __fmul_rn(v, __uint_as_float(0x5f800000u));
            float t = __fadd_rn(l0, x);
            float bb = __fsub_rn(t, l0);
            float e = __fadd_rn(__fsub_rn(l0, __fsub_rn(t, bb)), __fsub_rn(x, bb));
            l1 = __fadd_rn(l1, e);
            l0 = t;
        } else {
            float x = __fmul_rn(v, __uint_as_float(0x1f800000u));
            float t = __fadd_rn(h0, x);
            if ((__float_as_uint(t) & 0x7f800000u) != 0x7f800000u) {
                float bb = __fsub_rn(t, h0);
                float e = __fadd_rn(__fsub_rn(h0, __fsub_rn(t, bb)), __fsub_rn(x, bb));
                h1 = __fadd_rn(h1, e);
            }
            h0 = t;
        }
    }
    __device__ __forceinline__ float finish(u32 r) const {
        float rf = float(r);
        float hi = __fmul_rn(
            __fadd_rn(__fdiv_rn(h0, rf), __fdiv_rn(h1, rf)),
            __uint_as_float(0x5f800000u));
        float lo = __fmul_rn(
            __fadd_rn(__fdiv_rn(l0, rf), __fdiv_rn(l1, rf)),
            __uint_as_float(0x1f800000u));
        return __fadd_rn(hi, lo);
    }
};

extern "C" __global__ __launch_bounds__(QSA_KEY_THREADS) void tessera_qsa_keys(
    const void* k_ptr, const void* kn_ptr, float* out, const u32* page_table,
    const void* k_host, float theta, float eps, u32 seqs, u32 max_blocks,
    u32 live_keys, u32 dim, u32 compress, u32 rotary, u32 ctx_param, u32 page_shift,
    u32 k_fmt, u32 kn_bf16) {
    u32 b = blockIdx.x;
    u32 s = blockIdx.y;
    if (s >= seqs || b >= max_blocks) return;
    u32 tid = threadIdx.x;
    u64 dst = (u64(s) * u64(max_blocks) + u64(b)) * u64(dim);
    u32 live_blocks = live_keys / compress;
    if (b >= live_blocks) {
        for (u32 d = tid; d < dim; d += QSA_KEY_THREADS) out[dst + d] = 0.0f;
        return;
    }
    __shared__ float s_scale;
    __shared__ float s_inv;
    __shared__ float s_pool[QSA_KEY_SMEM];
    for (u32 d = tid; d < dim; d += QSA_KEY_THREADS) {
        qsa_pool_acc acc;
#pragma unroll 1
        for (u32 o = 0u; o < compress; o++) {
            bool is_host = false;
            u64 row = kv_row_tier(page_table, s, b * compress + o, ctx_param, page_shift, is_host);
            acc.add(qsa_load_k(is_host ? k_host : k_ptr, row * u64(dim) + d, k_fmt));
        }
        float m = acc.finish(compress);
        if (dim <= QSA_KEY_SMEM) s_pool[d] = m;
        else out[dst + d] = m;
    }
    prim::block_sync();
    if (tid == 0u) {
        const float* src = (dim <= QSA_KEY_SMEM) ? s_pool : (out + dst);
        qsa_rms_scale(src, dim, eps, s_scale, s_inv);
    }
    prim::block_sync();
    float sc = s_scale;
    float inv = s_inv;
    for (u32 d = tid; d < dim; d += QSA_KEY_THREADS) {
        float raw = (dim <= QSA_KEY_SMEM) ? s_pool[d] : out[dst + d];
        float base = (sc == 1.0f) ? raw : (raw / sc);
        float v = base * inv * (1.0f + qsa_load_f(kn_ptr, d, kn_bf16));
        if (dim <= QSA_KEY_SMEM) s_pool[d] = v;
        else out[dst + d] = v;
    }
    prim::block_sync();
    u32 pairs = rotary >> 1u;
    float pos = float(b * compress);
    for (u32 j = tid; j < pairs; j += QSA_KEY_THREADS) {
        float ang = pos * powf(theta, -float(j << 1u) / float(rotary));
        float sn, cs;
        qsa_sincos(ang, sn, cs);
        float a = (dim <= QSA_KEY_SMEM) ? s_pool[j] : out[dst + j];
        float c = (dim <= QSA_KEY_SMEM) ? s_pool[j + pairs] : out[dst + j + pairs];
        out[dst + j] = a * cs - c * sn;
        out[dst + j + pairs] = fmaf(c, cs, __fmul_rn(a, sn));
    }
    if (dim <= QSA_KEY_SMEM) {
        for (u32 d = rotary + tid; d < dim; d += QSA_KEY_THREADS) out[dst + d] = s_pool[d];
    }
}

extern "C" __global__ __launch_bounds__(QSA_KEY_THREADS) void tessera_qsa_keys_inc(
    const void* k_ptr, const void* kn_ptr, const u32* slots, const u32* positions,
    void* bk_ptr, const u32* page_table, const void* k_host, void* bk_host,
    float theta, float eps, u32 seqs, u32 max_blocks, u32 live_rows,
    u32 dim, u32 compress, u32 rotary, u32 ctx_param, u32 page_shift,
    u32 k_fmt, u32 kn_bf16, u32 bk_bf16) {
    u32 g = blockIdx.x;
    if (g >= live_rows) return;
    u32 pos = positions[g];
    u32 b = pos / compress;
    if (b >= max_blocks) return;
    u32 s = slots[g];
    if (s >= seqs) return;
    for (u32 j = g + 1u; j < live_rows; j++) {
        if (slots[j] == s && (positions[j] / compress) == b) return;
    }
    u32 tid = threadIdx.x;
    __shared__ float s_scale;
    __shared__ float s_inv;
    __shared__ float s_pool[QSA_KEY_SMEM];
    u32 start = b * compress;
    bool is_host = false;
    u64 row0 = kv_row_tier(page_table, s, start, ctx_param, page_shift, is_host);
    const void* k_src = is_host ? k_host : k_ptr;
    void* bk_dst = is_host ? bk_host : bk_ptr;
    for (u32 d = tid; d < dim; d += QSA_KEY_THREADS) {
        qsa_pool_acc acc;
        u64 idx = row0 * u64(dim) + u64(d);
#pragma unroll 1
        for (u32 o = 0u; o < compress; o++) {
            acc.add(qsa_load_k(k_src, idx, k_fmt));
            idx += u64(dim);
        }
        s_pool[d] = acc.finish(compress);
    }
    prim::block_sync();
    if (tid == 0u) {
        qsa_rms_scale(s_pool, dim, eps, s_scale, s_inv);
    }
    prim::block_sync();
    float sc = s_scale;
    float inv = s_inv;
    for (u32 d = tid; d < dim; d += QSA_KEY_THREADS) {
        float raw = s_pool[d];
        float base = (sc == 1.0f) ? raw : (raw / sc);
        s_pool[d] = base * inv * (1.0f + qsa_load_f(kn_ptr, d, kn_bf16));
    }
    prim::block_sync();
    u64 bk_base = row0 * u64(dim / compress);
    u32 pairs = rotary >> 1u;
    float fpos = float(start);
    for (u32 j = tid; j < pairs; j += QSA_KEY_THREADS) {
        float ang = fpos * powf(theta, -float(j << 1u) / float(rotary));
        float sn, cs;
        qsa_sincos(ang, sn, cs);
        float a = s_pool[j];
        float c = s_pool[j + pairs];
        qsa_store_bk(bk_dst, bk_base + u64(j), a * cs - c * sn, bk_bf16);
        qsa_store_bk(bk_dst, bk_base + u64(j + pairs), fmaf(c, cs, __fmul_rn(a, sn)), bk_bf16);
    }
    for (u32 d = rotary + tid; d < dim; d += QSA_KEY_THREADS) {
        qsa_store_bk(bk_dst, bk_base + u64(d), s_pool[d], bk_bf16);
    }
}

struct alignas(16) qsa_score_smem {
    float q[32][2][17];
    float k[64][17];
    const void* k_ptr[64];
    u32 slot[32];
    u32 comp[32];
    u32 max_comp;
    u32 same_slot;
    u32 rem_mask;
    u32 cur_slot;
    u32 cur_max;
};

struct alignas(16) qsa_score_tc_smem {
    u16 q[64][40];
    u16 k[64][40];
    float tot[16][64];
    const void* k_ptr[64];
    u32 slot[16];
    u32 comp[16];
    u32 max_comp;
    u32 same_slot;
    u32 rem_mask;
    u32 cur_slot;
    u32 cur_max;
};

union alignas(16) qsa_batch_smem {
    qsa_score_smem sc;
    qsa_topk_smem tk;
};

union alignas(16) qsa_batch_tc_smem {
    qsa_score_tc_smem sc;
    qsa_topk_smem tk;
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

static __device__ __forceinline__ void qsa_load_bf16_8(
    const void* row_ptr, u32 d0, u32 di, u32 dim, u32 is_bf16, u16* dst) {
    u32 c = d0 + di;
    if (c + 8u <= dim) {
        if (is_bf16 != 0u) {
            const u16* p = static_cast<const u16*>(row_ptr) + c;
            if ((reinterpret_cast<u64>(p) & 15ull) == 0ull) {
                *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(p);
                return;
            }
            for (u32 i = 0u; i < 8u; i++) dst[i] = p[i];
            return;
        }
        const float* p = static_cast<const float*>(row_ptr) + c;
        if ((reinterpret_cast<u64>(p) & 15ull) == 0ull) {
            float4 v0 = *reinterpret_cast<const float4*>(p);
            float4 v1 = *reinterpret_cast<const float4*>(p + 4u);
            *reinterpret_cast<uint4*>(dst) = make_uint4(
                attn_pack2<true>(v0.x, v0.y), attn_pack2<true>(v0.z, v0.w),
                attn_pack2<true>(v1.x, v1.y), attn_pack2<true>(v1.z, v1.w));
            return;
        }
        for (u32 i = 0u; i < 8u; i++) dst[i] = qsa_f32_to_bf16_rn(p[i]);
        return;
    }
    for (u32 i = 0u; i < 8u; i++) {
        u32 col = c + i;
        if (col < dim) {
            dst[i] = (is_bf16 != 0u)
                ? static_cast<const u16*>(row_ptr)[col]
                : qsa_f32_to_bf16_rn(static_cast<const float*>(row_ptr)[col]);
        } else {
            dst[i] = 0u;
        }
    }
}

static __device__ __forceinline__ void qsa_tc_emit(
    const float a[4], u32 nt, bool h_ok, bool first_h, bool last_h,
    u32 hl, u32 t, u32 wn, u32 b0, u32 rl0, u32 rl1, bool active0, bool active1,
    u32 mc0, u32 mc1, float* dst0, float* dst1, float tot[16][64]) {
    float v0 = (h_ok && a[0] > 0.0f) ? a[0] : 0.0f;
    float v1 = (h_ok && a[1] > 0.0f) ? a[1] : 0.0f;
    float v2 = (h_ok && a[2] > 0.0f) ? a[2] : 0.0f;
    float v3 = (h_ok && a[3] > 0.0f) ? a[3] : 0.0f;
    v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 4u);
    v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 8u);
    v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 4u);
    v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 8u);
    v2 += __shfl_xor_sync(0xFFFFFFFFu, v2, 4u);
    v2 += __shfl_xor_sync(0xFFFFFFFFu, v2, 8u);
    v3 += __shfl_xor_sync(0xFFFFFFFFu, v3, 4u);
    v3 += __shfl_xor_sync(0xFFFFFFFFu, v3, 8u);
    if (hl != 0u) return;
    u32 lb = (wn << 5u) + (nt << 3u) + (t << 1u);
    u32 c0 = b0 + lb;
    if (active0) {
        float s0 = first_h ? v0 : (tot[rl0][lb] + v0);
        float s1 = first_h ? v1 : (tot[rl0][lb + 1u] + v1);
        if (last_h) {
            if (c0 < mc0) dst0[c0] = s0;
            if (c0 + 1u < mc0) dst0[c0 + 1u] = s1;
        } else {
            tot[rl0][lb] = s0;
            tot[rl0][lb + 1u] = s1;
        }
    }
    if (active1) {
        float s2 = first_h ? v2 : (tot[rl1][lb] + v2);
        float s3 = first_h ? v3 : (tot[rl1][lb + 1u] + v3);
        if (last_h) {
            if (c0 < mc1) dst1[c0] = s2;
            if (c0 + 1u < mc1) dst1[c0 + 1u] = s3;
        } else {
            tot[rl1][lb] = s2;
            tot[rl1][lb + 1u] = s3;
        }
    }
}

static __device__ __forceinline__ void qsa_score_tc_body(
    const void* q, const void* bk, const u32* slots, const u32* positions,
    float* scores, const u32* page_table, const void* bk_host, u32 m0, u32 nm,
    u32 live_rows, u32 seqs, u32 queries, u32 max_blocks, u32 heads, u32 dim,
    u32 compress, u32 block_topk, u32 ragged, u32 q_bf16, u32 bk_bf16,
    u32 cached, u32 ctx_param, u32 page_shift, qsa_score_tc_smem& sm) {
    if (m0 >= live_rows) return;
    u32 eff_nm = live_rows - m0;
    if (eff_nm > nm) eff_nm = nm;
    u32 r0 = blockIdx.y * 16u;
    if (r0 >= eff_nm) return;
    u32 b0 = blockIdx.x * 64u;
    if (b0 >= max_blocks) return;
    u32 nr = eff_nm - r0;
    if (nr > 16u) nr = 16u;
    u32 tid = threadIdx.x;
    if (!qsa_init_rows<16u>(
            slots, positions, m0, r0, nr, seqs, queries, max_blocks, compress,
            block_topk, ragged, b0, sm.slot, sm.comp, sm.max_comp, sm.same_slot,
            sm.rem_mask)) {
        return;
    }
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 wm = warp >> 1u;
    u32 wn = warp & 1u;
    while (qsa_next_slot(sm.slot, sm.comp, nr, sm.max_comp, sm.same_slot, sm.rem_mask, sm.cur_slot, sm.cur_max)) {
        u32 cur_slot = sm.cur_slot;
        u32 max_comp = sm.cur_max;
        if (max_comp <= block_topk || b0 >= max_comp) {
            prim::block_sync();
            continue;
        }
        qsa_fill_kptrs(
            bk, bk_host, page_table, cur_slot, b0, max_comp, max_blocks, dim,
            compress, bk_bf16, cached, ctx_param, page_shift, sm.k_ptr);
        u32 wn_b0 = b0 + (wn << 5u);
        u32 rl0 = (wm << 2u) + (lane >> 4u);
        u32 rl1 = rl0 + 2u;
        bool active0 = (rl0 < nr) && (sm.slot[rl0] == cur_slot) && (sm.comp[rl0] > block_topk) && (wn_b0 < sm.comp[rl0]);
        bool active1 = (rl1 < nr) && (sm.slot[rl1] == cur_slot) && (sm.comp[rl1] > block_topk) && (wn_b0 < sm.comp[rl1]);
        bool warp_active = __any_sync(0xFFFFFFFFu, active0 || active1);
        u32 q_idx = tid >> 2u;
        u32 ld_di = (tid & 3u) << 3u;
#pragma unroll 1
        for (u32 h0 = 0u; h0 < heads; h0 += 4u) {
            float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float a2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float a3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const void* q_row = nullptr;
            if ((q_idx >> 2u) < nr && (h0 + (q_idx & 3u)) < heads) {
                u64 qoff = (u64(m0 + r0 + (q_idx >> 2u)) * u64(heads) + u64(h0 + (q_idx & 3u))) * u64(dim);
                q_row = static_cast<const u8*>(q) + qoff * ((q_bf16 != 0u) ? 2ull : 4ull);
            }
            const void* k_row = sm.k_ptr[q_idx];
#pragma unroll 1
            for (u32 d0 = 0u; d0 < dim; d0 += 32u) {
                if (q_row != nullptr) {
                    qsa_load_bf16_8(q_row, d0, ld_di, dim, q_bf16, &sm.q[q_idx][ld_di]);
                } else {
                    *reinterpret_cast<uint4*>(&sm.q[q_idx][ld_di]) = make_uint4(0u, 0u, 0u, 0u);
                }
                if (k_row != nullptr) {
                    qsa_load_bf16_8(k_row, d0, ld_di, dim, bk_bf16, &sm.k[q_idx][ld_di]);
                } else {
                    *reinterpret_cast<uint4*>(&sm.k[q_idx][ld_di]) = make_uint4(0u, 0u, 0u, 0u);
                }
                prim::block_sync();
                if (warp_active) {
                    u32 q_row_sm = (wm << 4u) + (lane & 15u);
                    u32 q_col_sm = (lane >> 4u) << 3u;
                    u32 k_row_sm = (wn << 5u) + ((lane >> 4u) << 3u) + (lane & 7u);
                    u32 k_col_sm = ((lane >> 3u) & 1u) << 3u;
#pragma unroll
                    for (u32 ks = 0u; ks < 2u; ks++) {
                        u32 k_off = ks << 4u;
                        u32 qa[4], kb[4];
                        attn_ldm_x4(qa, &sm.q[q_row_sm][k_off + q_col_sm]);
                        attn_ldm_x4(kb, &sm.k[k_row_sm][k_off + k_col_sm]);
                        attn_mma<true>(a0, qa, kb);
                        attn_mma<true>(a1, qa, kb + 2u);
                        attn_ldm_x4(kb, &sm.k[k_row_sm + 16u][k_off + k_col_sm]);
                        attn_mma<true>(a2, qa, kb);
                        attn_mma<true>(a3, qa, kb + 2u);
                    }
                }
                prim::block_sync();
            }
            if (warp_active) {
                u32 hl = (lane >> 2u) & 3u;
                u32 t = lane & 3u;
                bool h_ok = (h0 + hl) < heads;
                bool first_h = (h0 == 0u);
                bool last_h = (h0 + 4u >= heads);
                float* dst0 = scores + u64(r0 + rl0) * u64(max_blocks);
                float* dst1 = scores + u64(r0 + rl1) * u64(max_blocks);
                u32 mc0 = active0 ? sm.comp[rl0] : 0u;
                u32 mc1 = active1 ? sm.comp[rl1] : 0u;
                qsa_tc_emit(a0, 0u, h_ok, first_h, last_h, hl, t, wn, b0, rl0, rl1, active0, active1, mc0, mc1, dst0, dst1, sm.tot);
                qsa_tc_emit(a1, 1u, h_ok, first_h, last_h, hl, t, wn, b0, rl0, rl1, active0, active1, mc0, mc1, dst0, dst1, sm.tot);
                qsa_tc_emit(a2, 2u, h_ok, first_h, last_h, hl, t, wn, b0, rl0, rl1, active0, active1, mc0, mc1, dst0, dst1, sm.tot);
                qsa_tc_emit(a3, 3u, h_ok, first_h, last_h, hl, t, wn, b0, rl0, rl1, active0, active1, mc0, mc1, dst0, dst1, sm.tot);
            }
        }
        if (sm.same_slot != 0u) break;
    }
}

#endif

static __device__ __forceinline__ void qsa_score_body(
    const void* q, const void* bk, const u32* slots, const u32* positions,
    float* scores, const u32* page_table, const void* bk_host, u32 m0, u32 nm,
    u32 live_rows, u32 seqs, u32 queries, u32 max_blocks, u32 heads, u32 dim,
    u32 compress, u32 block_topk, u32 ragged, u32 q_bf16, u32 bk_bf16,
    u32 cached, u32 ctx_param, u32 page_shift, qsa_score_smem& sm) {
    if (m0 >= live_rows) return;
    u32 eff_nm = live_rows - m0;
    if (eff_nm > nm) eff_nm = nm;
    u32 r0 = blockIdx.y * 32u;
    if (r0 >= eff_nm) return;
    u32 b0 = blockIdx.x * 64u;
    if (b0 >= max_blocks) return;
    u32 nr = eff_nm - r0;
    if (nr > 32u) nr = 32u;
    u32 tid = threadIdx.x;
    if (!qsa_init_rows<32u>(
            slots, positions, m0, r0, nr, seqs, queries, max_blocks, compress,
            block_topk, ragged, b0, sm.slot, sm.comp, sm.max_comp, sm.same_slot,
            sm.rem_mask)) {
        return;
    }
    u32 ty = tid >> 3u;
    u32 tx = tid & 7u;
    while (qsa_next_slot(sm.slot, sm.comp, nr, sm.max_comp, sm.same_slot, sm.rem_mask, sm.cur_slot, sm.cur_max)) {
        u32 cur_slot = sm.cur_slot;
        u32 max_comp = sm.cur_max;
        if (max_comp <= block_topk || b0 >= max_comp) {
            prim::block_sync();
            continue;
        }
        qsa_fill_kptrs(
            bk, bk_host, page_table, cur_slot, b0, max_comp, max_blocks, dim,
            compress, bk_bf16, cached, ctx_param, page_shift, sm.k_ptr);
        bool active = (ty < nr) && (sm.slot[ty] == cur_slot) && (sm.comp[ty] > block_topk) && (b0 < sm.comp[ty]);
        float tot[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (u32 h0 = 0u; h0 < heads; h0 += 2u) {
            float acc[2][8];
#pragma unroll
            for (u32 hi = 0u; hi < 2u; hi++) {
#pragma unroll
                for (u32 bi = 0u; bi < 8u; bi++) acc[hi][bi] = 0.0f;
            }
            for (u32 d0 = 0u; d0 < dim; d0 += 16u) {
#pragma unroll 1
                for (u32 p = 0u; p < 4u; p++) {
                    u32 idx = p * 256u + tid;
                    u32 ri = idx >> 5u;
                    u32 hi = (idx >> 4u) & 1u;
                    u32 di = idx & 15u;
                    float v = 0.0f;
                    if (ri < nr && (h0 + hi) < heads && (d0 + di) < dim) {
                        u64 qoff = (u64(m0 + r0 + ri) * u64(heads) + u64(h0 + hi)) * u64(dim) + u64(d0 + di);
                        v = qsa_load_f(q, qoff, q_bf16);
                    }
                    sm.q[ri][hi][di] = v;
                }
#pragma unroll 1
                for (u32 p = 0u; p < 4u; p++) {
                    u32 idx = p * 256u + tid;
                    u32 kb = idx >> 4u;
                    u32 kd = idx & 15u;
                    float v = 0.0f;
                    if ((b0 + kb) < max_comp && (d0 + kd) < dim) {
                        v = qsa_load_f(sm.k_ptr[kb], u64(d0 + kd), bk_bf16);
                    }
                    sm.k[kb][kd] = v;
                }
                prim::block_sync();
                if (active) {
#pragma unroll 1
                    for (u32 kk = 0u; kk < 16u; kk++) {
                        float q0 = sm.q[ty][0][kk];
                        float q1 = sm.q[ty][1][kk];
#pragma unroll
                        for (u32 bi = 0u; bi < 8u; bi++) {
                            float kv = sm.k[bi * 8u + tx][kk];
                            acc[0][bi] = fmaf(q0, kv, acc[0][bi]);
                            acc[1][bi] = fmaf(q1, kv, acc[1][bi]);
                        }
                    }
                }
                prim::block_sync();
            }
            if (active) {
#pragma unroll
                for (u32 bi = 0u; bi < 8u; bi++) {
                    float t = tot[bi];
                    if (acc[0][bi] > 0.0f) t += acc[0][bi];
                    if (acc[1][bi] > 0.0f) t += acc[1][bi];
                    tot[bi] = t;
                }
            }
        }
        if (active) {
            float* dst = scores + u64(r0 + ty) * u64(max_blocks);
            u32 mc = sm.comp[ty];
#pragma unroll
            for (u32 bi = 0u; bi < 8u; bi++) {
                u32 b = b0 + bi * 8u + tx;
                if (b < mc) dst[b] = tot[bi];
            }
        }
        if (sm.same_slot != 0u) break;
    }
}

QSA_BATCH_ENTRY(tessera_qsa_batch_v2, (QSA_BATCH_THREADS), qsa_batch_smem, qsa_score_body)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
QSA_BATCH_ENTRY(tessera_qsa_batch_tc, (QSA_BATCH_THREADS, QSA_TC_MIN_BLOCKS), qsa_batch_tc_smem, qsa_score_tc_body)
#endif

#undef QSA_BATCH_ENTRY

#endif
