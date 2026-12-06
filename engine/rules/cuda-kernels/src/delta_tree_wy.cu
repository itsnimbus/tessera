// WY GDN kernel: BF16 QK MMA, F32 state.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_CUDA)

#ifndef TWY_THREADS
#define TWY_THREADS 128
#endif
#ifndef TWY_GROUPS
#define TWY_GROUPS 2
#endif

namespace {

constexpr u32 TWY_DK = 128u;
constexpr u32 TWY_CHUNK = 32u;
constexpr u32 TWY_VTILE = 32u;
constexpr u32 TWY_STRIDE_K = 68u;
constexpr u32 TWY_STRIDE_U = 20u;

TESSERA_FN float twy_f16_f32(u16 bits) {
    float out;
    asm("{.reg .b16 tmp; mov.b16 tmp, %1; cvt.f32.f16 %0, tmp;}" : "=f"(out) : "h"(bits));
    return out;
}

TESSERA_FN u16 twy_f32_f16(float v) {
    u16 out;
    asm("{.reg .b16 tmp; cvt.rn.f16.f32 tmp, %1; mov.b16 %0, tmp;}" : "=h"(out) : "f"(v));
    return out;
}

TESSERA_FN float twy_load_io(const void* p, u64 idx, u32 fmt) {
    if (fmt == 1u) {
        return prim::from_bf16(static_cast<const u16*>(p)[idx]);
    }
    if (fmt == 2u) {
        return twy_f16_f32(static_cast<const u16*>(p)[idx]);
    }
    return static_cast<const float*>(p)[idx];
}

TESSERA_FN float2 twy_load_pair(const void* p, u64 pair_idx, u32 fmt) {
    if (fmt == 1u) {
        u32 bits = static_cast<const u32*>(p)[pair_idx];
        return make_float2(prim::from_bf16(u16(bits)), prim::from_bf16(u16(bits >> 16u)));
    }
    if (fmt == 2u) {
        u32 bits = static_cast<const u32*>(p)[pair_idx];
        return make_float2(twy_f16_f32(u16(bits)), twy_f16_f32(u16(bits >> 16u)));
    }
    return static_cast<const float2*>(p)[pair_idx];
}

TESSERA_FN void twy_store_io(void* p, u64 idx, float v, u32 fmt) {
    if (fmt == 1u) {
        static_cast<u16*>(p)[idx] = prim::to_bf16(v);
    } else if (fmt == 2u) {
        static_cast<u16*>(p)[idx] = twy_f32_f16(v);
    } else {
        static_cast<float*>(p)[idx] = v;
    }
}

TESSERA_FN void twy_copy_io(void* p, u64 dst, u64 src, bool has_src, u32 fmt) {
    if (fmt == 0u) {
        float* fp = static_cast<float*>(p);
        fp[dst] = has_src ? fp[src] : 0.0f;
    } else {
        u16* hp = static_cast<u16*>(p);
        hp[dst] = has_src ? hp[src] : u16(0u);
    }
}

// Shared workspace for 32-row WY chunk recurrence.
struct alignas(16) TwySmem {
    u32 row_idx[TWY_CHUNK];
    u32 pos[TWY_CHUNK];
    u32 meta[8];
    float g[TWY_CHUNK];
    float gc[TWY_CHUNK];
    float egc[TWY_CHUNK];
    float beta[TWY_CHUNK];
    float cdec[TWY_CHUNK];
    u32 buf_k[TWY_CHUNK][TWY_STRIDE_K];
    union {
        float L[TWY_CHUNK][33];
        u32 u_hilo[2][TWY_VTILE][TWY_STRIDE_U];
    } u_buf;
    float CQ[TWY_CHUNK][33];
    float rhs[TWY_CHUNK][33];
    union {
        u32 buf_q[TWY_CHUNK][TWY_STRIDE_K];
        float out_s0[TWY_CHUNK][33];
        u32 kdec_hi[TWY_DK][TWY_STRIDE_U];
        struct {
            float q[TWY_DK];
            float k[TWY_DK];
            float v[TWY_VTILE];
            float pred[4][TWY_VTILE];
            float out[4][TWY_VTILE];
        } seq;
    } work_a;
    union {
        u32 buf_s[TWY_VTILE][TWY_STRIDE_K];
        u32 kdec_lo[TWY_DK][TWY_STRIDE_U];
    } work_b;
};

static_assert(sizeof(TwySmem) == 43680u, "TwySmem size");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

TESSERA_FN u32 twy_pack_bf16(float a, float b) {
    u32 r;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
    return r;
}

TESSERA_FN u32 twy_pack_lo(float a, float b) {
    u32 hi = twy_pack_bf16(a, b);
    return twy_pack_bf16(a - prim::from_bf16(u16(hi)), b - prim::from_bf16(u16(hi >> 16u)));
}

TESSERA_FN u32 twy_smem_addr(const void* ptr) {
    return static_cast<u32>(__cvta_generic_to_shared(ptr));
}

TESSERA_FN void twy_ldm4(u32 (&r)[4], u32 addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

TESSERA_FN void twy_mma(float d[4], const u32 a[4], const u32 b[2]) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

TESSERA_FN float twy_reduce_g(float x) {
    x += __shfl_xor_sync(0xFFFFFFFFu, x, 4);
    x += __shfl_xor_sync(0xFFFFFFFFu, x, 8);
    return x + __shfl_xor_sync(0xFFFFFFFFu, x, 16);
}

template <u32 A_STRIDE, u32 B_STRIDE, u32 N_HALVES>
TESSERA_FN void twy_gemm_16xn(
    float acc[N_HALVES * 2u][4], u32 am, u32 bm, u32 mb, u32 nb, u32 k_steps) {
    u32 lane = threadIdx.x & 31u;
    u32 ar = mb + (lane & 15u);
    u32 br = nb + (((lane >> 4u) << 3u) | (lane & 7u));
    u32 a_addr = am + ((ar * A_STRIDE + ((lane >> 4u) << 2u)) << 2u);
    u32 b_addr = bm + ((br * B_STRIDE + (((lane >> 3u) & 1u) << 2u)) << 2u);
    u32 b_step = (16u * B_STRIDE) << 2u;
#pragma unroll 1
    for (u32 step = 0u; step < k_steps; step++) {
        u32 a_frag[4];
        twy_ldm4(a_frag, a_addr + (step << 5u));
#pragma unroll
        for (u32 h = 0u; h < N_HALVES; h++) {
            u32 b_frag[4];
            twy_ldm4(b_frag, b_addr + h * b_step + (step << 5u));
            twy_mma(acc[h << 1u], a_frag, b_frag);
            twy_mma(acc[(h << 1u) + 1u], a_frag, b_frag + 2u);
        }
    }
}

TESSERA_FN void twy_zero_s(float s_reg[2][4][4]) {
#pragma unroll
    for (u32 mi = 0u; mi < 2u; mi++) {
#pragma unroll
        for (u32 ni = 0u; ni < 4u; ni++) {
            s_reg[mi][ni][0] = 0.0f;
            s_reg[mi][ni][1] = 0.0f;
            s_reg[mi][ni][2] = 0.0f;
            s_reg[mi][ni][3] = 0.0f;
        }
    }
}

TESSERA_FN void twy_load_s(
    float s_reg[2][4][4], const float* state, u64 state_base,
    u32 width, u32 v_base, u32 warp, u32 g, u32 t) {
#pragma unroll
    for (u32 mi = 0u; mi < 2u; mi++) {
        u32 d0 = (warp << 5u) + (mi << 4u) + g;
        u32 d1 = d0 + 8u;
#pragma unroll
        for (u32 ni = 0u; ni < 4u; ni++) {
            u32 vl = (ni << 3u) + (t << 1u);
            if (v_base + vl < width) {
                float2 f0 = *reinterpret_cast<const float2*>(
                    state + state_base + u64(d0) * u64(width) + u64(vl));
                float2 f1 = *reinterpret_cast<const float2*>(
                    state + state_base + u64(d1) * u64(width) + u64(vl));
                s_reg[mi][ni][0] = f0.x;
                s_reg[mi][ni][1] = f0.y;
                s_reg[mi][ni][2] = f1.x;
                s_reg[mi][ni][3] = f1.y;
            } else {
                s_reg[mi][ni][0] = 0.0f;
                s_reg[mi][ni][1] = 0.0f;
                s_reg[mi][ni][2] = 0.0f;
                s_reg[mi][ni][3] = 0.0f;
            }
        }
    }
}

TESSERA_FN void twy_store_s(
    const float s_reg[2][4][4], float* keep, u64 state_base,
    u32 width, u32 v_base, u32 warp, u32 g, u32 t) {
#pragma unroll
    for (u32 mi = 0u; mi < 2u; mi++) {
        u32 d0 = (warp << 5u) + (mi << 4u) + g;
        u32 d1 = d0 + 8u;
#pragma unroll
        for (u32 ni = 0u; ni < 4u; ni++) {
            u32 vl = (ni << 3u) + (t << 1u);
            if (v_base + vl < width) {
                *reinterpret_cast<float2*>(
                    keep + state_base + u64(d0) * u64(width) + u64(vl)) =
                    make_float2(s_reg[mi][ni][0], s_reg[mi][ni][1]);
                *reinterpret_cast<float2*>(
                    keep + state_base + u64(d1) * u64(width) + u64(vl)) =
                    make_float2(s_reg[mi][ni][2], s_reg[mi][ni][3]);
            }
        }
    }
}

template <bool LO>
TESSERA_FN void twy_pack_s0(
    u32 dst[TWY_VTILE][TWY_STRIDE_K], const float s_reg[2][4][4],
    u32 warp, u32 g, u32 t) {
    auto encode = [](float x, float y) -> u32 {
        return LO ? twy_pack_lo(x, y) : twy_pack_bf16(x, y);
    };
#pragma unroll
    for (u32 ni = 0u; ni < 4u; ni++) {
        u32 col0 = (ni << 3u) + (t << 1u);
#pragma unroll
        for (u32 mi = 0u; mi < 2u; mi++) {
            u32 base_cu = ((warp << 5u) + (mi << 4u) + g) >> 1u;
#pragma unroll
            for (u32 half = 0u; half < 2u; half++) {
                float a = s_reg[mi][ni][half << 1u];
                float b = s_reg[mi][ni][(half << 1u) + 1u];
                float pa = __shfl_xor_sync(0xFFFFFFFFu, a, 4);
                float pb = __shfl_xor_sync(0xFFFFFFFFu, b, 4);
                if ((g & 1u) == 0u) {
                    u32 cu = base_cu + (half << 2u);
                    dst[col0][cu] = encode(a, pa);
                    dst[col0 + 1u][cu] = encode(b, pb);
                }
            }
        }
    }
}

// One exact F32 sequential recurrence step for fallback.
TESSERA_FN void twy_seq_step(
    TwySmem& sm, float s_reg[2][4][4], const void* q, const void* k, const void* v,
    const void* decay, const void* rate, void* out, float scale,
    u32 heads, u32 kv_heads, u32 width, u32 h, u32 kh, u32 v_base,
    u32 row, u32 io_mask, u32 tid, u32 warp, u32 g, u32 t) {
    u32 q_fmt = io_mask & 3u;
    u32 k_fmt = (io_mask >> 2u) & 3u;
    u32 v_fmt = (io_mask >> 4u) & 3u;
    u32 g_fmt = (io_mask >> 6u) & 3u;
    u32 r_fmt = (io_mask >> 8u) & 3u;
    u32 o_fmt = (io_mask >> 10u) & 3u;
    u64 rh = u64(row) * u64(heads) + u64(h);
    float fade = expf(twy_load_io(decay, rh, g_fmt));
    float bv = twy_load_io(rate, rh, r_fmt);
    u64 kq = (u64(row) * u64(kv_heads) + u64(kh)) * u64(TWY_DK) + u64(tid);
    sm.work_a.seq.q[tid] = twy_load_io(q, kq, q_fmt);
    sm.work_a.seq.k[tid] = twy_load_io(k, kq, k_fmt);
    if (tid < TWY_VTILE) {
        u32 col = v_base + tid;
        sm.work_a.seq.v[tid] = (col < width)
            ? twy_load_io(v, rh * u64(width) + u64(col), v_fmt)
            : 0.0f;
    }
    __syncthreads();
#pragma unroll
    for (u32 ni = 0u; ni < 4u; ni++) {
        u32 vl = (ni << 3u) + (t << 1u);
        float p0 = 0.0f, p1 = 0.0f;
#pragma unroll
        for (u32 mi = 0u; mi < 2u; mi++) {
            u32 d0 = (warp << 5u) + (mi << 4u) + g;
            float k0 = sm.work_a.seq.k[d0];
            float k1 = sm.work_a.seq.k[d0 + 8u];
            s_reg[mi][ni][0] *= fade;
            s_reg[mi][ni][1] *= fade;
            s_reg[mi][ni][2] *= fade;
            s_reg[mi][ni][3] *= fade;
            p0 = fmaf(s_reg[mi][ni][0], k0, fmaf(s_reg[mi][ni][2], k1, p0));
            p1 = fmaf(s_reg[mi][ni][1], k0, fmaf(s_reg[mi][ni][3], k1, p1));
        }
        p0 = twy_reduce_g(p0);
        p1 = twy_reduce_g(p1);
        if (g == 0u) {
            sm.work_a.seq.pred[warp][vl] = p0;
            sm.work_a.seq.pred[warp][vl + 1u] = p1;
        }
    }
    __syncthreads();
#pragma unroll
    for (u32 ni = 0u; ni < 4u; ni++) {
        u32 vl = (ni << 3u) + (t << 1u);
        float pr0 = sm.work_a.seq.pred[0][vl] + sm.work_a.seq.pred[1][vl]
                  + sm.work_a.seq.pred[2][vl] + sm.work_a.seq.pred[3][vl];
        float pr1 = sm.work_a.seq.pred[0][vl + 1u] + sm.work_a.seq.pred[1][vl + 1u]
                  + sm.work_a.seq.pred[2][vl + 1u] + sm.work_a.seq.pred[3][vl + 1u];
        float d0v = bv * (sm.work_a.seq.v[vl] - pr0);
        float d1v = bv * (sm.work_a.seq.v[vl + 1u] - pr1);
        float o0 = 0.0f, o1 = 0.0f;
#pragma unroll
        for (u32 mi = 0u; mi < 2u; mi++) {
            u32 d0 = (warp << 5u) + (mi << 4u) + g;
            float k0 = sm.work_a.seq.k[d0];
            float k1 = sm.work_a.seq.k[d0 + 8u];
            float q0 = sm.work_a.seq.q[d0];
            float q1 = sm.work_a.seq.q[d0 + 8u];
            s_reg[mi][ni][0] = fmaf(k0, d0v, s_reg[mi][ni][0]);
            s_reg[mi][ni][1] = fmaf(k0, d1v, s_reg[mi][ni][1]);
            s_reg[mi][ni][2] = fmaf(k1, d0v, s_reg[mi][ni][2]);
            s_reg[mi][ni][3] = fmaf(k1, d1v, s_reg[mi][ni][3]);
            o0 = fmaf(s_reg[mi][ni][0], q0, fmaf(s_reg[mi][ni][2], q1, o0));
            o1 = fmaf(s_reg[mi][ni][1], q0, fmaf(s_reg[mi][ni][3], q1, o1));
        }
        o0 = twy_reduce_g(o0);
        o1 = twy_reduce_g(o1);
        if (g == 0u) {
            sm.work_a.seq.out[warp][vl] = o0;
            sm.work_a.seq.out[warp][vl + 1u] = o1;
        }
    }
    __syncthreads();
    if (tid < TWY_VTILE && v_base + tid < width) {
        float ov = sm.work_a.seq.out[0][tid] + sm.work_a.seq.out[1][tid]
                 + sm.work_a.seq.out[2][tid] + sm.work_a.seq.out[3][tid];
        twy_store_io(out, rh * u64(width) + u64(v_base + tid), ov * scale, o_fmt);
    }
    __syncthreads();
}

// BF16/F16 scalar-decay chunked WY recurrence body.
TESSERA_FN void twy_run(
    const void* q, const void* k, const void* v, const void* decay, const void* rate,
    const u32* slots, const u32* positions, const float* state, void* out, float* keep,
    float scale, u32 seqs, u32 heads, u32 kv_heads, u32 width, u32 rows,
    u32 store, u32 io_mask) {
    u32 v_tiles = (width + TWY_VTILE - 1u) >> 5u;
    u32 v_tile = blockIdx.x % v_tiles;
    u32 sh = blockIdx.x / v_tiles;
    u32 s = sh / heads;
    u32 h = sh % heads;
    u32 v_base = v_tile << 5u;
    if (s >= seqs || rows == 0u) return;

    u32 tid = threadIdx.x;
    {
        bool hit = false;
        for (u32 r = tid; r < rows; r += TWY_THREADS) {
            if (slots[r] == s) {
                hit = true;
                break;
            }
        }
        if (__syncthreads_or(hit ? 1 : 0) == 0) return;
    }

    u32 kh = h / (heads / kv_heads);
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 g = lane >> 2u;
    u32 t = lane & 3u;
    u32 wm = warp >> 1u;
    u32 wn = warp & 1u;

    u32 q_fmt = io_mask & 3u;
    u32 k_fmt = (io_mask >> 2u) & 3u;
    u32 v_fmt = (io_mask >> 4u) & 3u;
    u32 g_fmt = (io_mask >> 6u) & 3u;
    u32 r_fmt = (io_mask >> 8u) & 3u;
    u32 o_fmt = (io_mask >> 10u) & 3u;

    __shared__ TwySmem sm;
    if (tid == 0u) {
        sm.meta[4] = 0u;
        sm.meta[5] = 0xFFFFFFFFu;
        sm.meta[6] = 0xFFFFFFFFu;
        sm.meta[7] = 0u;
    }
    __syncthreads();

    u64 state_base = u64(sh) * u64(TWY_DK) * u64(width) + u64(v_base);
    float s_reg[2][4][4];
    twy_zero_s(s_reg);

    while (sm.meta[7] < rows) {
        u32 cursor = sm.meta[7];
        if (tid == 0u) {
            u32 c = 0u, cur = cursor, act = 0u;
            u32 l_loaded = sm.meta[4], l_prev = sm.meta[5], l_dup = 0xFFFFFFFFu;
            while (cur < rows && c < TWY_CHUNK) {
                if (slots[cur] != s) {
                    cur++;
                    continue;
                }
                u32 po = positions[cur];
                if (l_loaded == 0u) {
                    l_loaded = 1u;
                    act = (po == 0u) ? 2u : 1u;
                } else if (po == l_prev) {
                    if (c > 0u) break;
                    l_dup = cur;
                    cur++;
                    break;
                } else if (po == 0u) {
                    if (c > 0u) break;
                    act = 2u;
                }
                sm.row_idx[c] = cur;
                sm.pos[c] = po;
                l_prev = po;
                c++;
                cur++;
            }
            sm.meta[0] = c;
            sm.meta[1] = cur;
            sm.meta[2] = act;
            sm.meta[3] = l_dup;
        }
        __syncthreads();

        u32 cnt = sm.meta[0];
        u32 action = sm.meta[2];
        u32 dup_r = sm.meta[3];
        if (dup_r != 0xFFFFFFFFu) {
            if (tid < TWY_VTILE && v_base + tid < width) {
                u32 pr = sm.meta[6];
                u64 dst = (u64(dup_r) * u64(heads) + u64(h)) * u64(width) + u64(v_base + tid);
                u64 src = (pr != 0xFFFFFFFFu)
                    ? ((u64(pr) * u64(heads) + u64(h)) * u64(width) + u64(v_base + tid))
                    : 0ull;
                twy_copy_io(out, dst, src, pr != 0xFFFFFFFFu, o_fmt);
            }
            __syncthreads();
            if (tid == 0u) sm.meta[7] = sm.meta[1];
            __syncthreads();
            continue;
        }
        if (cnt == 0u) break;

        u32 leaf = cnt - 1u;
        if (tid == 0u) {
            u32 pr = sm.row_idx[leaf];
            sm.meta[4] = 1u;
            sm.meta[5] = sm.pos[leaf];
            sm.meta[6] = pr;
            sm.meta[7] = sm.meta[1];
        }

        if (action == 2u) {
            twy_zero_s(s_reg);
        } else if (action == 1u) {
            twy_load_s(s_reg, state, state_base, width, v_base, warp, g, t);
        }
        __syncthreads();

        // Single-row chunk uses exact F32 step directly.
        if (cnt == 1u) {
            twy_seq_step(
                sm, s_reg, q, k, v, decay, rate, out, scale,
                heads, kv_heads, width, h, kh, v_base,
                sm.row_idx[0], io_mask, tid, warp, g, t);
            if (store == 0u && sm.meta[7] >= rows) break;
            continue;
        }

        bool bad = false;
        if (tid < TWY_CHUNK) {
            if (tid < cnt) {
                u64 rh = u64(sm.row_idx[tid]) * u64(heads) + u64(h);
                float raw_g = twy_load_io(decay, rh, g_fmt);
                float bv = twy_load_io(rate, rh, r_fmt);
                if (!(raw_g <= 0.0f && raw_g >= -88.0f)) bad = true;
                if (!(fabsf(bv) <= 16.0f)) bad = true;
                sm.g[tid] = fmaxf(fminf(raw_g, 0.0f), -88.0f);
                sm.beta[tid] = bv;
            } else {
                sm.g[tid] = 0.0f;
                sm.beta[tid] = 0.0f;
            }
        }

        // Stage K and Q as padded BF16 shared tiles.
#pragma unroll 1
        for (u32 it = 0u; it < 16u; it++) {
            u32 lin = tid + (it << 7u);
            u32 r = lin >> 6u;
            u32 cu = lin & 63u;
            float2 kv = make_float2(0.0f, 0.0f);
            float2 qv = make_float2(0.0f, 0.0f);
            if (r < cnt) {
                u64 p_idx = (u64(sm.row_idx[r]) * u64(kv_heads) + u64(kh)) * 64ull + u64(cu);
                kv = twy_load_pair(k, p_idx, k_fmt);
                qv = twy_load_pair(q, p_idx, q_fmt);
                if (!(fabsf(kv.x) <= 64.0f && fabsf(kv.y) <= 64.0f)) bad = true;
            }
            sm.buf_k[r][cu] = twy_pack_bf16(kv.x, kv.y);
            sm.work_a.buf_q[r][cu] = twy_pack_bf16(qv.x, qv.y);
        }
        __syncthreads();

        // Prefix-sum chunk log decays.
        if (tid == 0u) {
            float acc = 0.0f;
            for (u32 n = 0u; n < cnt; n++) {
                acc += sm.g[n];
                sm.gc[n] = acc;
            }
            for (u32 n = cnt; n < TWY_CHUNK; n++) {
                sm.gc[n] = 0.0f;
            }
        }
        __syncthreads();

        if (tid < TWY_CHUNK) {
            float eg = (tid < cnt) ? __expf(sm.gc[tid]) : 0.0f;
            float cd = (tid < cnt) ? __expf(sm.gc[leaf] - sm.gc[tid]) : 0.0f;
            sm.egc[tid] = eg;
            sm.cdec[tid] = cd;
            if (!(fabsf(eg) <= 64.0f && fabsf(cd) <= 64.0f)) bad = true;
        }
        __syncthreads();

        // Build strictly lower L and lower CQ via Tensor Cores.
        u32 r0 = (wm << 4u) + g;
        u32 r1 = r0 + 8u;
        u32 a_k = twy_smem_addr(&sm.buf_k[0][0]);
        u32 a_q = twy_smem_addr(&sm.work_a.buf_q[0][0]);
        {
            float kk[2][4] = {{0}};
            twy_gemm_16xn<TWY_STRIDE_K, TWY_STRIDE_K, 1u>(kk, a_k, a_k, wm << 4u, wn << 4u, 8u);
            float gr0 = sm.gc[r0], gr1 = sm.gc[r1];
            float br0 = sm.beta[r0], br1 = sm.beta[r1];
#pragma unroll
            for (u32 ni = 0u; ni < 2u; ni++) {
                u32 c0 = (wn << 4u) + (ni << 3u) + (t << 1u);
                u32 c1 = c0 + 1u;
                if (r0 < cnt) {
                    if (c0 == r0 && !(br0 * kk[ni][0] >= -1.0f && br0 * kk[ni][0] <= 2.0f)) bad = true;
                    if (c1 == r0 && !(br0 * kk[ni][1] >= -1.0f && br0 * kk[ni][1] <= 2.0f)) bad = true;
                }
                if (r1 < cnt) {
                    if (c0 == r1 && !(br1 * kk[ni][2] >= -1.0f && br1 * kk[ni][2] <= 2.0f)) bad = true;
                    if (c1 == r1 && !(br1 * kk[ni][3] >= -1.0f && br1 * kk[ni][3] <= 2.0f)) bad = true;
                }
                float l00 = (r0 < cnt && c0 < r0) ? (br0 * __expf(gr0 - sm.gc[c0]) * kk[ni][0]) : 0.0f;
                float l01 = (r0 < cnt && c1 < r0) ? (br0 * __expf(gr0 - sm.gc[c1]) * kk[ni][1]) : 0.0f;
                float l10 = (r1 < cnt && c0 < r1) ? (br1 * __expf(gr1 - sm.gc[c0]) * kk[ni][2]) : 0.0f;
                float l11 = (r1 < cnt && c1 < r1) ? (br1 * __expf(gr1 - sm.gc[c1]) * kk[ni][3]) : 0.0f;
                if (!(fabsf(l00) <= 4.0f && fabsf(l01) <= 4.0f &&
                      fabsf(l10) <= 4.0f && fabsf(l11) <= 4.0f)) {
                    bad = true;
                }
                sm.u_buf.L[r0][c0] = l00;
                sm.u_buf.L[r0][c1] = l01;
                sm.u_buf.L[r1][c0] = l10;
                sm.u_buf.L[r1][c1] = l11;
            }
        }
        {
            float qk[2][4] = {{0}};
            twy_gemm_16xn<TWY_STRIDE_K, TWY_STRIDE_K, 1u>(qk, a_q, a_k, wm << 4u, wn << 4u, 8u);
            float gr0 = sm.gc[r0], gr1 = sm.gc[r1];
#pragma unroll
            for (u32 ni = 0u; ni < 2u; ni++) {
                u32 c0 = (wn << 4u) + (ni << 3u) + (t << 1u);
                u32 c1 = c0 + 1u;
                sm.CQ[r0][c0] = (r0 < cnt && c0 <= r0) ? (__expf(gr0 - sm.gc[c0]) * qk[ni][0]) : 0.0f;
                sm.CQ[r0][c1] = (r0 < cnt && c1 <= r0) ? (__expf(gr0 - sm.gc[c1]) * qk[ni][1]) : 0.0f;
                sm.CQ[r1][c0] = (r1 < cnt && c0 <= r1) ? (__expf(gr1 - sm.gc[c0]) * qk[ni][2]) : 0.0f;
                sm.CQ[r1][c1] = (r1 < cnt && c1 <= r1) ? (__expf(gr1 - sm.gc[c1]) * qk[ni][3]) : 0.0f;
            }
        }
        if (__syncthreads_or(bad ? 1 : 0) != 0) {
#pragma unroll 1
            for (u32 step = 0u; step < cnt; step++) {
                twy_seq_step(
                    sm, s_reg, q, k, v, decay, rate, out, scale,
                    heads, kv_heads, width, h, kh, v_base,
                    sm.row_idx[step], io_mask, tid, warp, g, t);
            }
            continue;
        }

        // Project S0 with K and Q via hi+lo MMA.
        float pk[2][4] = {{0}};
        float pq[2][4] = {{0}};
        u32 a_s = twy_smem_addr(&sm.work_b.buf_s[0][0]);
        twy_pack_s0<false>(sm.work_b.buf_s, s_reg, warp, g, t);
        __syncthreads();
        twy_gemm_16xn<TWY_STRIDE_K, TWY_STRIDE_K, 1u>(pk, a_k, a_s, wm << 4u, wn << 4u, 8u);
        twy_gemm_16xn<TWY_STRIDE_K, TWY_STRIDE_K, 1u>(pq, a_q, a_s, wm << 4u, wn << 4u, 8u);
        __syncthreads();
        twy_pack_s0<true>(sm.work_b.buf_s, s_reg, warp, g, t);
        __syncthreads();
        twy_gemm_16xn<TWY_STRIDE_K, TWY_STRIDE_K, 1u>(pk, a_k, a_s, wm << 4u, wn << 4u, 8u);
        twy_gemm_16xn<TWY_STRIDE_K, TWY_STRIDE_K, 1u>(pq, a_q, a_s, wm << 4u, wn << 4u, 8u);
        __syncthreads();

        // Populate RHS and inter-chunk query projections in shared memory.
        u32 rows2[2] = {r0, r1};
#pragma unroll
        for (u32 ri = 0u; ri < 2u; ri++) {
            u32 rr = rows2[ri];
            float br = sm.beta[rr];
            float eg = sm.egc[rr];
            u64 v_row = (rr < cnt)
                ? ((u64(sm.row_idx[rr]) * u64(heads) + u64(h)) * u64(width) + u64(v_base))
                : 0ull;
#pragma unroll
            for (u32 ni = 0u; ni < 2u; ni++) {
                u32 c0 = (wn << 4u) + (ni << 3u) + (t << 1u);
                u32 c1 = c0 + 1u;
                float pk0 = pk[ni][ri << 1u];
                float pk1 = pk[ni][(ri << 1u) + 1u];
                float pq0 = pq[ni][ri << 1u];
                float pq1 = pq[ni][(ri << 1u) + 1u];
                if (rr < cnt && v_base + c0 < width) {
                    float vv0 = twy_load_io(v, v_row + u64(c0), v_fmt);
                    sm.rhs[rr][c0] = br * (vv0 - eg * pk0);
                    sm.work_a.out_s0[rr][c0] = eg * pq0;
                } else {
                    sm.rhs[rr][c0] = 0.0f;
                    sm.work_a.out_s0[rr][c0] = 0.0f;
                }
                if (rr < cnt && v_base + c1 < width) {
                    float vv1 = twy_load_io(v, v_row + u64(c1), v_fmt);
                    sm.rhs[rr][c1] = br * (vv1 - eg * pk1);
                    sm.work_a.out_s0[rr][c1] = eg * pq1;
                } else {
                    sm.rhs[rr][c1] = 0.0f;
                    sm.work_a.out_s0[rr][c1] = 0.0f;
                }
            }
        }
        __syncthreads();

        // Forward-substitute L U in F32.
        if (tid < TWY_VTILE && v_base + tid < width) {
#pragma unroll 1
            for (u32 n = 0u; n < cnt; n++) {
                float x = sm.rhs[n][tid];
#pragma unroll 1
                for (u32 a = 0u; a < n; a++) {
                    x = fmaf(-sm.u_buf.L[n][a], sm.rhs[a][tid], x);
                }
                sm.rhs[n][tid] = x;
            }
        }
        __syncthreads();

        // Combine inter-chunk and intra-chunk outputs in F32.
        if (v_base + lane < width) {
#pragma unroll 1
            for (u32 m = warp; m < cnt; m += 4u) {
                float acc_o = sm.work_a.out_s0[m][lane];
#pragma unroll 1
                for (u32 a = 0u; a <= m; a++) {
                    acc_o = fmaf(sm.CQ[m][a], sm.rhs[a][lane], acc_o);
                }
                u64 off = (u64(sm.row_idx[m]) * u64(heads) + u64(h)) * u64(width)
                        + u64(v_base + lane);
                twy_store_io(out, off, acc_o * scale, o_fmt);
            }
        }

        // Skip state update on final peeking chunk.
        if (store == 0u && sm.meta[7] >= rows) break;
        __syncthreads();

        // Decay state and apply rank-cnt update via hi+lo MMA.
        float dec_leaf = sm.egc[leaf];
#pragma unroll
        for (u32 mi = 0u; mi < 2u; mi++) {
#pragma unroll
            for (u32 ni = 0u; ni < 4u; ni++) {
                s_reg[mi][ni][0] *= dec_leaf;
                s_reg[mi][ni][1] *= dec_leaf;
                s_reg[mi][ni][2] *= dec_leaf;
                s_reg[mi][ni][3] *= dec_leaf;
            }
        }
#pragma unroll 1
        for (u32 it = 0u; it < 8u; it++) {
            u32 lin = tid + (it << 7u);
            u32 dp = lin >> 4u;
            u32 ap = lin & 15u;
            u32 a0 = ap << 1u;
            u32 a1 = a0 + 1u;
            u32 d0 = dp << 1u;
            u32 pk0 = sm.buf_k[a0][dp];
            u32 pk1 = sm.buf_k[a1][dp];
            float s0 = sm.cdec[a0];
            float s1 = sm.cdec[a1];
            float k00 = prim::from_bf16(u16(pk0)) * s0;
            float k01 = prim::from_bf16(u16(pk1)) * s1;
            float k10 = prim::from_bf16(u16(pk0 >> 16u)) * s0;
            float k11 = prim::from_bf16(u16(pk1 >> 16u)) * s1;
            sm.work_a.kdec_hi[d0][ap] = twy_pack_bf16(k00, k01);
            sm.work_b.kdec_lo[d0][ap] = twy_pack_lo(k00, k01);
            sm.work_a.kdec_hi[d0 + 1u][ap] = twy_pack_bf16(k10, k11);
            sm.work_b.kdec_lo[d0 + 1u][ap] = twy_pack_lo(k10, k11);
        }
#pragma unroll 1
        for (u32 it = 0u; it < 4u; it++) {
            u32 lin = tid + (it << 7u);
            u32 j = lin >> 4u;
            u32 ap = lin & 15u;
            u32 a0 = ap << 1u;
            u32 a1 = a0 + 1u;
            float u0 = (a0 < cnt) ? sm.rhs[a0][j] : 0.0f;
            float u1 = (a1 < cnt) ? sm.rhs[a1][j] : 0.0f;
            sm.u_buf.u_hilo[0][j][ap] = twy_pack_bf16(u0, u1);
            sm.u_buf.u_hilo[1][j][ap] = twy_pack_lo(u0, u1);
        }
        __syncthreads();

        u32 a_kd0 = twy_smem_addr(&sm.work_a.kdec_hi[0][0]);
        u32 a_kd1 = twy_smem_addr(&sm.work_b.kdec_lo[0][0]);
        u32 a_u0 = twy_smem_addr(&sm.u_buf.u_hilo[0][0][0]);
        u32 a_u1 = twy_smem_addr(&sm.u_buf.u_hilo[1][0][0]);
        u32 k_steps = (cnt <= 16u) ? 1u : 2u;
#pragma unroll
        for (u32 mi = 0u; mi < 2u; mi++) {
            u32 mr = (warp << 5u) + (mi << 4u);
            twy_gemm_16xn<TWY_STRIDE_U, TWY_STRIDE_U, 2u>(s_reg[mi], a_kd0, a_u0, mr, 0u, k_steps);
            twy_gemm_16xn<TWY_STRIDE_U, TWY_STRIDE_U, 2u>(s_reg[mi], a_kd0, a_u1, mr, 0u, k_steps);
            twy_gemm_16xn<TWY_STRIDE_U, TWY_STRIDE_U, 2u>(s_reg[mi], a_kd1, a_u0, mr, 0u, k_steps);
        }
        __syncthreads();
    }

    if (store != 0u && sm.meta[4] != 0u) {
        twy_store_s(s_reg, keep, state_base, width, v_base, warp, g, t);
    }
}

#endif  // defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

}  // namespace

// Linear-chain BF16/F16 scalar-decay WY entry point.
extern "C" __global__ __launch_bounds__(TWY_THREADS, TWY_GROUPS) void cuda_delta_tree_wy_128(
    const void* q, const void* k, const void* v, const void* decay, const void* rate,
    const u32* slots, const u32* positions, const float* state, void* out, float* keep,
    float scale, u32 seqs, u32 heads, u32 kv_heads, u32 width, u32 rows,
    u32 store, u32 io_mask) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    twy_run(
        q, k, v, decay, rate, slots, positions, state, out, keep,
        scale, seqs, heads, kv_heads, width, rows, store, io_mask);
#else
    (void)q; (void)k; (void)v; (void)decay; (void)rate;
    (void)slots; (void)positions; (void)state; (void)out; (void)keep;
    (void)scale; (void)seqs; (void)heads; (void)kv_heads;
    (void)width; (void)rows; (void)store; (void)io_mask;
#endif
}

#endif  // defined(TESSERA_CUDA)
