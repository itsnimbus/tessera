// Dense causal D=256 FlashAttention for QSA ctx <= picks.
#include <tessera/1/core>
#include <tessera/1/mma>

#if defined(TESSERA_CUDA)

using namespace tessera;

#define QSA_DENSE_THREADS 256
#define QSA_DENSE_MIN_BLOCKS 1

#if defined(X_BF16) && defined(Y_BF16)
#define QSA_DENSE_NAME(BASE) bf16xy_##BASE
#elif defined(X_BF16)
#define QSA_DENSE_NAME(BASE) bf16x_##BASE
#elif defined(Y_BF16)
#define QSA_DENSE_NAME(BASE) bf16y_##BASE
#else
#define QSA_DENSE_NAME(BASE) BASE
#endif

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
namespace {

constexpr u32 QD_DIM = 256u;
constexpr u32 QD_QBLK = 128u;
constexpr u32 QD_BK = 32u;
constexpr u32 QD_THREADS = 256u;
constexpr u32 QD_WARPS = 8u;
constexpr u32 QD_KS = QD_DIM >> 4u;
constexpr u32 QD_Q_SK = 12u;
constexpr u32 QD_Q_RK = QD_KS - QD_Q_SK;
constexpr u32 QD_NT = QD_DIM >> 3u;
constexpr u32 QD_ROW_V4 = QD_DIM >> 3u;
constexpr float QD_LOG2E = 1.4426950408889634f;

struct alignas(16) qd_smem {
    u16 kv[QD_BK][QD_DIM];
    alignas(16) u32 q_s[QD_WARPS][QD_Q_SK][32u][4u];
    u32 slot[QD_QBLK];
    u32 pos[QD_QBLK];
    u32 to[QD_QBLK];
    u32 lo[QD_QBLK];
    u32 w_min_to[QD_WARPS];
    u32 w_max_lo[QD_WARPS];
    u32 meta[8u];
};
static_assert(sizeof(qd_smem) == 67680u, "qd_smem size must match QSA_DENSE_SMEM");

TESSERA_FN float qd_neg_inf() {
    return __int_as_float(0xff800000u);
}

TESSERA_FN float qd_exp2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

TESSERA_FN u32 qd_bf16x2(float lo, float hi) {
    u32 out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(lo), "f"(hi));
    return out;
}

TESSERA_FN u32 qd_load_q_bf16x2(const void* base, u64 off) {
#if defined(X_BF16)
    return *reinterpret_cast<const u32*>(static_cast<const u16*>(base) + off);
#else
    float2 v = *reinterpret_cast<const float2*>(static_cast<const float*>(base) + off);
    return qd_bf16x2(v.x, v.y);
#endif
}

TESSERA_FN void qd_store_y2(void* base, u64 off, float a, float b) {
#if defined(Y_BF16)
    *reinterpret_cast<u32*>(static_cast<u16*>(base) + off) = qd_bf16x2(a, b);
#else
    *reinterpret_cast<float2*>(static_cast<float*>(base) + off) = make_float2(a, b);
#endif
}

TESSERA_FN void qd_mma_bf16(float d[4], const u32 a[4], const u32 b[2]) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

template <bool TRANS>
TESSERA_FN void qd_ldmatrix(u32 (&frag)[4], const void* ptr) {
    u32 smem_addr = static_cast<u32>(__cvta_generic_to_shared(ptr));
    if constexpr (TRANS) {
        asm volatile(
            "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
            : "=r"(frag[0]), "=r"(frag[1]), "=r"(frag[2]), "=r"(frag[3])
            : "r"(smem_addr));
    } else {
        asm volatile(
            "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
            : "=r"(frag[0]), "=r"(frag[1]), "=r"(frag[2]), "=r"(frag[3])
            : "r"(smem_addr));
    }
}

TESSERA_FN void qd_async_copy16(void* smem_dst, const void* gmem_src) {
    u32 dst_addr = static_cast<u32>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst_addr), "l"(gmem_src) : "memory");
}

TESSERA_FN void qd_async_fence_wait() {
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::: "memory");
}

TESSERA_FN u32 qd_swiz(u32 row, u32 col) {
    return col ^ ((row & 7u) << 3u);
}

TESSERA_FN float qd_row4_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1u));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2u));
}

TESSERA_FN float qd_row4_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1u);
    return v + __shfl_xor_sync(0xffffffffu, v, 2u);
}

TESSERA_FN u32 qd_e4m3x2_to_bf16x2(u16 pair) {
    u32 h = mma::e4m3x2_to_f16x2(pair);
    return qd_bf16x2(mma::f16_to_f32(h & 0xffffu), mma::f16_to_f32(h >> 16u));
}

TESSERA_FN u64 qd_kept_row(
    u32 slot, u32 pos, u32 mode, u32 param, u32 pshift, u32 pmask,
    const u32* page_table, bool& is_host) {
    if (mode == 0u) {
        is_host = false;
        return u64(slot) * param + pos;
    }
    if (mode == 1u) {
        is_host = false;
        return u64(slot) * param + (pos % param);
    }
    u32 entry = page_table[u64(slot) * param + (pos >> pshift)];
    is_host = (entry >> 30u) != 0u;
    return (u64(entry & 0x3fffffffu) << pshift) | u64(pos & pmask);
}

template <u32 KV_FMT>
TESSERA_FN uint4 qd_load8_kv(const void* buf, u64 off) {
    if constexpr (KV_FMT == 0u) {
        uint2 raw = __ldg(reinterpret_cast<const uint2*>(static_cast<const u8*>(buf) + off));
        return make_uint4(
            qd_e4m3x2_to_bf16x2(u16(raw.x)),
            qd_e4m3x2_to_bf16x2(u16(raw.x >> 16u)),
            qd_e4m3x2_to_bf16x2(u16(raw.y)),
            qd_e4m3x2_to_bf16x2(u16(raw.y >> 16u)));
    } else if constexpr (KV_FMT == 1u) {
        return __ldg(reinterpret_cast<const uint4*>(static_cast<const u16*>(buf) + off));
    } else {
        const float* fp = static_cast<const float*>(buf) + off;
        float4 v0 = __ldg(reinterpret_cast<const float4*>(fp));
        float4 v1 = __ldg(reinterpret_cast<const float4*>(fp + 4u));
        return make_uint4(
            qd_bf16x2(v0.x, v0.y),
            qd_bf16x2(v0.z, v0.w),
            qd_bf16x2(v1.x, v1.y),
            qd_bf16x2(v1.z, v1.w));
    }
}

TESSERA_FN void qd_pack_exp2_16(
    const float s0[4], const float s1[4], float m0, float m1, float neg_inf,
    u32 pa[4], float& ps0, float& ps1) {
    float p00 = (s0[0] == neg_inf) ? 0.0f : qd_exp2(s0[0] - m0);
    float p01 = (s0[1] == neg_inf) ? 0.0f : qd_exp2(s0[1] - m0);
    float p02 = (s0[2] == neg_inf) ? 0.0f : qd_exp2(s0[2] - m1);
    float p03 = (s0[3] == neg_inf) ? 0.0f : qd_exp2(s0[3] - m1);
    float p10 = (s1[0] == neg_inf) ? 0.0f : qd_exp2(s1[0] - m0);
    float p11 = (s1[1] == neg_inf) ? 0.0f : qd_exp2(s1[1] - m0);
    float p12 = (s1[2] == neg_inf) ? 0.0f : qd_exp2(s1[2] - m1);
    float p13 = (s1[3] == neg_inf) ? 0.0f : qd_exp2(s1[3] - m1);
    ps0 += p00 + p01 + p10 + p11;
    ps1 += p02 + p03 + p12 + p13;
    pa[0] = qd_bf16x2(p00, p01);
    pa[1] = qd_bf16x2(p02, p03);
    pa[2] = qd_bf16x2(p10, p11);
    pa[3] = qd_bf16x2(p12, p13);
}

TESSERA_FN float qd_sink_inv(
    float m_max, float l_sum, const float* sinks, u32 sink_mode, u32 q_head, u64 list) {
    if (l_sum <= 0.0f) return 0.0f;
    float inv = 1.0f / l_sum;
    if (sink_mode > 0u) {
        float sk = sinks[(sink_mode == 1u) ? u64(q_head) : list];
        if (__float_as_uint(sk) != 0xff800000u && !isnan(sk)) {
            float sk2 = sk * QD_LOG2E;
            float m_all = fmaxf(m_max, sk2);
            float sc_o = qd_exp2(m_max - m_all);
            float denom = fmaf(l_sum, sc_o, qd_exp2(sk2 - m_all));
            inv = (denom > 0.0f) ? (sc_o / denom) : 0.0f;
        }
    }
    return inv;
}

template <u32 KV_FMT>
TESSERA_FN void qd_stage_one_tile(
    u16 dst[QD_BK][QD_DIM], const void* dev, const void* host, const u32* page_table,
    u32 slot, u32 kvh, u32 kv_heads, u32 k0, u32 k_end, u32 kept_mode, u32 kept_param,
    u32 page_shift, u32 tid) {
    u32 col8 = tid & (QD_ROW_V4 - 1u);
    u32 r_off = tid >> 5u;
    u32 pmask = (kept_mode == 2u) ? ((1u << page_shift) - 1u) : 0u;
    bool used_async = false;
#pragma unroll
    for (u32 it = 0u; it < 4u; it++) {
        u32 r = (it << 3u) + r_off;
        u32 pos = k0 + r;
        u32 scol = qd_swiz(r, col8 << 3u);
        if (pos < k_end) {
            bool is_host = false;
            u64 row_id = qd_kept_row(slot, pos, kept_mode, kept_param, page_shift, pmask, page_table, is_host);
            u64 base = (row_id * kv_heads + kvh) * QD_DIM + (col8 << 3u);
            if constexpr (KV_FMT == 1u) {
                if (!is_host) {
                    qd_async_copy16(&dst[r][scol], static_cast<const u16*>(dev) + base);
                    used_async = true;
                } else {
                    *reinterpret_cast<uint4*>(&dst[r][scol]) = qd_load8_kv<KV_FMT>(host, base);
                }
            } else {
                const void* src = is_host ? host : dev;
                *reinterpret_cast<uint4*>(&dst[r][scol]) = qd_load8_kv<KV_FMT>(src, base);
            }
        } else {
            *reinterpret_cast<uint4*>(&dst[r][scol]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    if constexpr (KV_FMT == 1u) {
        if (used_async) {
            qd_async_fence_wait();
        }
    }
}

template <u32 KV_FMT>
TESSERA_FN void qsa_dense_body(
    const void* q,
    const void* k,
    const void* v,
    const u32* slots,
    const u32* positions,
    const float* sinks,
    void* out,
    const u32* page_table,
    const void* k_host,
    const void* v_host,
    float scale,
    u32 rows,
    u32 queries,
    u32 keys,
    u32 heads,
    u32 kv_heads,
    u32 g_pack,
    u32 window,
    u32 ragged,
    u32 sink_mode,
    u32 kept_mode,
    u32 kept_param,
    u32 page_shift) {
    extern __shared__ u8 sm_raw[];
    qd_smem& sm = *reinterpret_cast<qd_smem*>(sm_raw);
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 g = lane >> 2u;
    u32 t = lane & 3u;

    u32 g_ratio = heads / kv_heads;
    u32 g_groups = g_ratio / g_pack;
    u32 t_blk = QD_QBLK / g_pack;
    u32 tb = (gridDim.y - 1u) - blockIdx.y;
    u32 tok0 = tb * t_blk;
    if (tok0 >= rows) return;

    u32 kvh = blockIdx.x / g_groups;
    if (tid == 0u) {
        sm.meta[0] = g_ratio;
        sm.meta[1] = g_groups;
        sm.meta[2] = t_blk;
        sm.meta[3] = tok0;
        sm.meta[4] = kvh;
    }

    if (tid < t_blk) {
        u32 rt = tok0 + tid;
        if (rt < rows) {
            sm.slot[tid] = (ragged != 0u) ? slots[rt] : (rt / queries);
            sm.pos[tid] = (ragged != 0u) ? positions[rt] : (rt % queries);
        } else {
            sm.slot[tid] = 0xffffffffu;
            sm.pos[tid] = 0u;
        }
    }

    u32 qf[QD_Q_RK][4];
    {
        u32 gg = blockIdx.x - kvh * g_groups;
        u32 h0 = kvh * g_ratio + gg * g_pack;
        u32 qr0 = (warp << 4u) + g;
        u32 qr1 = qr0 + 8u;
        u32 ltok0 = qr0 / g_pack;
        u32 lh0 = qr0 - ltok0 * g_pack;
        u32 ltok1 = qr1 / g_pack;
        u32 lh1 = qr1 - ltok1 * g_pack;
        u32 q_tok0 = tok0 + ltok0;
        u32 q_tok1 = tok0 + ltok1;
        bool valid0 = (ltok0 < t_blk) && (q_tok0 < rows);
        bool valid1 = (ltok1 < t_blk) && (q_tok1 < rows);
        u64 qoff0 = (u64(q_tok0) * heads + (h0 + lh0)) * QD_DIM;
        u64 qoff1 = (u64(q_tok1) * heads + (h0 + lh1)) * QD_DIM;
#pragma unroll
        for (u32 ks = 0u; ks < QD_KS; ks++) {
            u32 dc = (ks << 4u) + (t << 1u);
            u32 r0 = valid0 ? qd_load_q_bf16x2(q, qoff0 + dc) : 0u;
            u32 r1 = valid1 ? qd_load_q_bf16x2(q, qoff1 + dc) : 0u;
            u32 r2 = valid0 ? qd_load_q_bf16x2(q, qoff0 + dc + 8u) : 0u;
            u32 r3 = valid1 ? qd_load_q_bf16x2(q, qoff1 + dc + 8u) : 0u;
            if (ks < QD_Q_RK) {
                qf[ks][0] = r0;
                qf[ks][1] = r1;
                qf[ks][2] = r2;
                qf[ks][3] = r3;
            } else {
                *reinterpret_cast<uint4*>(sm.q_s[warp][ks - QD_Q_RK][lane]) =
                    make_uint4(r0, r1, r2, r3);
            }
        }
    }
    prim::block_sync();

    for (u32 pass = 0u; pass < sm.meta[2]; pass++) {
        u32 tok0_p = sm.meta[3];
        if (tok0_p + pass >= rows) break;
        u32 slot = sm.slot[pass];
        bool fresh = true;
        for (u32 j = 0u; j < pass; j++) {
            if (sm.slot[j] == slot) {
                fresh = false;
                break;
            }
        }
        if (!fresh) continue;

        if (tid < QD_QBLK) {
            u32 lt = tid / g_pack;
            bool act = (lt < sm.meta[2]) && (tok0_p + lt < rows) && (sm.slot[lt] == slot);
            u32 p_end = act ? (sm.pos[lt] + 1u) : 0u;
            u32 t_clamped = act ? min(p_end, keys) : 0u;
            sm.to[tid] = t_clamped;
            sm.lo[tid] = (act && window > 0u && p_end > window) ? (p_end - window) : 0u;
        }
        prim::block_sync();

        u32 k_end = 0u;
        u32 first_k = keys;
        for (u32 i = 0u; i < QD_QBLK; i++) {
            u32 t_i = sm.to[i];
            k_end = max(k_end, t_i);
            if (t_i > 0u) first_k = min(first_k, sm.lo[i]);
        }
        if (window == 0u || first_k >= k_end) first_k = 0u;
        u32 k_start = first_k & ~31u;
        if (tid == 0u) {
            sm.meta[5] = slot;
            sm.meta[6] = k_end;
            sm.meta[7] = pass;
        }

        {
            u32 qr0 = (warp << 4u) + g;
            u32 w_min_to = min(sm.to[qr0], sm.to[qr0 + 8u]);
            u32 w_max_lo = max(sm.lo[qr0], sm.lo[qr0 + 8u]);
            for (u32 off = 16u; off > 0u; off >>= 1u) {
                w_min_to = min(w_min_to, __shfl_xor_sync(0xffffffffu, w_min_to, off));
                w_max_lo = max(w_max_lo, __shfl_xor_sync(0xffffffffu, w_max_lo, off));
            }
            if (lane == 0u) {
                sm.w_min_to[warp] = w_min_to;
                sm.w_max_lo[warp] = w_max_lo;
            }
        }
        prim::block_sync();

        float acc[QD_NT][4];
#pragma unroll
        for (u32 nt = 0u; nt < QD_NT; nt++) {
            acc[nt][0] = 0.0f;
            acc[nt][1] = 0.0f;
            acc[nt][2] = 0.0f;
            acc[nt][3] = 0.0f;
        }
        float m0 = qd_neg_inf(), m1 = qd_neg_inf(), l0 = 0.0f, l1 = 0.0f;

        for (u32 k0 = k_start; k0 < sm.meta[6]; k0 += QD_BK) {
            qd_stage_one_tile<KV_FMT>(
                sm.kv, k, k_host, page_table, sm.meta[5], sm.meta[4], kv_heads, k0,
                sm.meta[6], kept_mode, kept_param, page_shift, tid);
            prim::block_sync();

            u32 pa[2][4];
            bool warp_on = ((warp << 4u) < sm.meta[2] * g_pack) && ((sm.meta[3] + ((warp << 4u) / g_pack)) < rows);
            if (warp_on) {
                float s[4][4] = {
                    {0.0f, 0.0f, 0.0f, 0.0f},
                    {0.0f, 0.0f, 0.0f, 0.0f},
                    {0.0f, 0.0f, 0.0f, 0.0f},
                    {0.0f, 0.0f, 0.0f, 0.0f},
                };
#pragma unroll
                for (u32 ks = 0u; ks < QD_KS; ks++) {
                    u32 qa_sm[4];
                    if (ks >= QD_Q_RK) {
                        uint4 qv = *reinterpret_cast<const uint4*>(sm.q_s[warp][ks - QD_Q_RK][lane]);
                        qa_sm[0] = qv.x;
                        qa_sm[1] = qv.y;
                        qa_sm[2] = qv.z;
                        qa_sm[3] = qv.w;
                    }
                    const u32* qa = (ks < QD_Q_RK) ? qf[ks] : qa_sm;
#pragma unroll
                    for (u32 nt = 0u; nt < 4u; nt += 2u) {
                        u32 kr = (nt + (lane >> 4u)) * 8u + (lane & 7u);
                        u32 kb[4];
                        qd_ldmatrix<false>(kb, &sm.kv[kr][qd_swiz(kr, (ks << 4u) + (lane & 8u))]);
                        qd_mma_bf16(s[nt], qa, kb);
                        qd_mma_bf16(s[nt + 1u], qa, kb + 2u);
                    }
                }
                const float neg_inf = qd_neg_inf();
                const float sc_l2 = scale * QD_LOG2E;
                bool all_in = (k0 >= sm.w_max_lo[warp]) && (k0 + QD_BK <= sm.w_min_to[warp]);
                float rmax0 = neg_inf, rmax1 = neg_inf;
                u32 qr0 = (warp << 4u) + g;
                u32 to0 = 0u, to1 = 0u, lo0 = 0u, lo1 = 0u;
                if (!all_in) {
                    to0 = sm.to[qr0];
                    to1 = sm.to[qr0 + 8u];
                    lo0 = sm.lo[qr0];
                    lo1 = sm.lo[qr0 + 8u];
                }
#pragma unroll
                for (u32 kt = 0u; kt < 4u; kt++) {
                    s[kt][0] *= sc_l2;
                    s[kt][1] *= sc_l2;
                    s[kt][2] *= sc_l2;
                    s[kt][3] *= sc_l2;
                    if (!all_in) {
                        u32 kc0 = k0 + (kt << 3u) + (t << 1u);
                        u32 kc1 = kc0 + 1u;
                        if (kc0 < lo0 || kc0 >= to0) s[kt][0] = neg_inf;
                        if (kc1 < lo0 || kc1 >= to0) s[kt][1] = neg_inf;
                        if (kc0 < lo1 || kc0 >= to1) s[kt][2] = neg_inf;
                        if (kc1 < lo1 || kc1 >= to1) s[kt][3] = neg_inf;
                    }
                    rmax0 = fmaxf(rmax0, fmaxf(s[kt][0], s[kt][1]));
                    rmax1 = fmaxf(rmax1, fmaxf(s[kt][2], s[kt][3]));
                }
                rmax0 = qd_row4_max(rmax0);
                rmax1 = qd_row4_max(rmax1);
                float m_new0 = fmaxf(m0, rmax0);
                float m_new1 = fmaxf(m1, rmax1);
                float alpha0 = (m0 == neg_inf) ? 0.0f : qd_exp2(m0 - m_new0);
                float alpha1 = (m1 == neg_inf) ? 0.0f : qd_exp2(m1 - m_new1);
#pragma unroll
                for (u32 nt = 0u; nt < QD_NT; nt++) {
                    acc[nt][0] *= alpha0;
                    acc[nt][1] *= alpha0;
                    acc[nt][2] *= alpha1;
                    acc[nt][3] *= alpha1;
                }
                float psum0 = 0.0f, psum1 = 0.0f;
#pragma unroll
                for (u32 ks = 0u; ks < 2u; ks++) {
                    u32 k0t = ks << 1u;
                    qd_pack_exp2_16(
                        s[k0t], s[k0t + 1u], m_new0, m_new1, neg_inf, pa[ks], psum0, psum1);
                }
                l0 = l0 * alpha0 + qd_row4_sum(psum0);
                l1 = l1 * alpha1 + qd_row4_sum(psum1);
                m0 = m_new0;
                m1 = m_new1;
            }
            prim::block_sync();

            qd_stage_one_tile<KV_FMT>(
                sm.kv, v, v_host, page_table, sm.meta[5], sm.meta[4], kv_heads, k0,
                sm.meta[6], kept_mode, kept_param, page_shift, tid);
            prim::block_sync();

            if (warp_on) {
#pragma unroll
                for (u32 ks = 0u; ks < 2u; ks++) {
                    u32 vr = (ks << 4u) + (lane & 15u);
#pragma unroll
                    for (u32 nt = 0u; nt < QD_NT; nt += 2u) {
                        u32 vc = (nt << 3u) + ((lane >> 4u) << 3u);
                        u32 vb[4];
                        qd_ldmatrix<true>(vb, &sm.kv[vr][qd_swiz(vr, vc)]);
                        qd_mma_bf16(acc[nt], pa[ks], vb);
                        qd_mma_bf16(acc[nt + 1u], pa[ks], vb + 2u);
                    }
                }
            }
            prim::block_sync();
        }

        {
            u32 m_ratio = sm.meta[0];
            u32 m_groups = sm.meta[1];
            u32 m_tblk = sm.meta[2];
            u32 m_tok0 = sm.meta[3];
            u32 m_kvh = sm.meta[4];
            u32 m_slot = sm.meta[5];
            u32 gg = blockIdx.x - m_kvh * m_groups;
            u32 h0 = m_kvh * m_ratio + gg * g_pack;
            u32 qr0 = (warp << 4u) + g;
            u32 qr1 = qr0 + 8u;
            u32 ltok0 = qr0 / g_pack;
            u32 lh0 = qr0 - ltok0 * g_pack;
            u32 ltok1 = qr1 / g_pack;
            u32 lh1 = qr1 - ltok1 * g_pack;
            u32 q_tok0 = m_tok0 + ltok0;
            u32 q_tok1 = m_tok0 + ltok1;
            bool hit0 = (ltok0 < m_tblk) && (q_tok0 < rows) && (sm.slot[ltok0] == m_slot);
            bool hit1 = (ltok1 < m_tblk) && (q_tok1 < rows) && (sm.slot[ltok1] == m_slot);
            if (hit0) {
                u32 q_head0 = h0 + lh0;
                u64 list0 = u64(q_tok0) * heads + q_head0;
                float inv0 = qd_sink_inv(m0, l0, sinks, sink_mode, q_head0, list0);
                u64 o0 = list0 * QD_DIM;
#pragma unroll
                for (u32 nt = 0u; nt < QD_NT; nt++) {
                    u32 c = (nt << 3u) + (t << 1u);
                    qd_store_y2(out, o0 + c, acc[nt][0] * inv0, acc[nt][1] * inv0);
                }
            }
            if (hit1) {
                u32 q_head1 = h0 + lh1;
                u64 list1 = u64(q_tok1) * heads + q_head1;
                float inv1 = qd_sink_inv(m1, l1, sinks, sink_mode, q_head1, list1);
                u64 o1 = list1 * QD_DIM;
#pragma unroll
                for (u32 nt = 0u; nt < QD_NT; nt++) {
                    u32 c = (nt << 3u) + (t << 1u);
                    qd_store_y2(out, o1 + c, acc[nt][2] * inv1, acc[nt][3] * inv1);
                }
            }
        }
        pass = sm.meta[7];
        prim::block_sync();
    }
}

}  // namespace

#define QSA_DENSE_ENTRY(NAME, KV_FMT)                                                              \
    extern "C" __global__ __launch_bounds__(QSA_DENSE_THREADS, QSA_DENSE_MIN_BLOCKS) void          \
        QSA_DENSE_NAME(NAME)(                                                                      \
        const void* q, const void* k, const void* v, const u32* slots, const u32* positions,       \
        const float* sinks, void* out, const u32* page_table, const void* k_host,                  \
        const void* v_host, float scale, u32 rows, u32 queries, u32 keys, u32 heads, u32 kv_heads, \
        u32 g_pack, u32 window, u32 ragged, u32 sink_mode, u32 kept_mode, u32 kept_param,          \
        u32 page_shift) {                                                                          \
        qsa_dense_body<KV_FMT>(                                                                    \
            q, k, v, slots, positions, sinks, out, page_table, k_host, v_host, scale, rows,        \
            queries, keys, heads, kv_heads, g_pack, window, ragged, sink_mode, kept_mode,          \
            kept_param, page_shift);                                                               \
    }
#else
#define QSA_DENSE_ENTRY(NAME, KV_FMT)                                                              \
    extern "C" __global__ __launch_bounds__(QSA_DENSE_THREADS, QSA_DENSE_MIN_BLOCKS) void          \
        QSA_DENSE_NAME(NAME)(                                                                      \
        const void*, const void*, const void*, const u32*, const u32*, const float*, void*,        \
        const u32*, const void*, const void*, float, u32, u32, u32, u32, u32, u32, u32, u32, u32,  \
        u32, u32, u32) {}
#endif

QSA_DENSE_ENTRY(tessera_qsa_dense_256_fp8, 0u)
QSA_DENSE_ENTRY(tessera_qsa_dense_256_bf16, 1u)
QSA_DENSE_ENTRY(tessera_qsa_dense_256_f32, 2u)

#endif
