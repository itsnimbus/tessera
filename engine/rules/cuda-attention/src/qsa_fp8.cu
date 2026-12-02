#include <tessera/1/core>
#include <tessera/1/mma>
#include "mla_common.cuh"
#include "qsa_batch.cuh"

#if defined(TESSERA_CUDA)

#define QSA_FP8_MIN_BLOCKS 2

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200

struct alignas(16) qsa_score_fp8_smem {
    u8 q[128][128];
    u8 k[64][64];
    u8 q_sc[128][4];
    u8 k_sc[64][2];
    u32 slot[32];
    u32 comp[32];
    u32 max_comp;
    u32 same_slot;
    u32 rem_mask;
    u32 cur_slot;
    u32 cur_max;
};

struct alignas(16) qsa_topk_u16_smem {
    union {
        u32 hist[2][2048];
        struct {
            u32 idxs[QSA_MAX_TOPK];
            u16 keys[QSA_MAX_TOPK];
        } kv;
    } u;
    u32 sub_hist[16];
    u32 scan[8];
    u32 pref11;
    u32 rem;
    u32 eq_cnt;
    u32 eq_stash;
    u32 thr16;
    u32 eq_thr;
    u32 eq16_cnt;
    u32 cnt_pack;
    u32 cnt;
};

union alignas(16) qsa_batch_fp8_smem {
    qsa_score_fp8_smem sc;
    qsa_topk_u16_smem tk;
};

static __device__ __forceinline__ u32 qsa_mx_scale(float amax, float& inv) {
    if (!(amax > 0.0f)) {
        inv = 1.0f;
        return 127u;
    }
    u32 u = __float_as_uint(__fmul_rn(amax, 0.002232142857f));
    int e = int(u >> 23u) - 127 + ((u & 0x7FFFFFu) != 0u ? 1 : 0);
    if (e < -126) e = -126;
    if (e > 127) e = 127;
    int inv_e = (e > 126) ? 126 : e;
    inv = __uint_as_float(u32(127 - inv_e) << 23u);
    return u32(e + 127);
}

static __device__ __forceinline__ u16 qsa_f32_to_u16_ord(float v) {
    u32 b = __float_as_uint(v);
    if ((b & 0x80000000u) != 0u || b > 0x7F800000u || b == 0u) return 0u;
    if (b == 0x7F800000u) return 0x7F80u;
    u32 r = (b + 0x7FFFu + ((b >> 16u) & 1u)) >> 16u;
    if (r == 0u) r = 1u;
    if (r > 0x7F7Fu) r = 0x7F7Fu;
    return u16(r);
}

static __device__ __forceinline__ void qsa_load_f32_8(
    const void* row_ptr, u32 c, u32 dim, u32 is_bf16, float4& v0, float4& v1) {
    if (row_ptr == nullptr || c >= dim) {
        v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        v1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }
    if (c + 8u <= dim) {
        if (is_bf16 != 0u) {
            const u16* p = static_cast<const u16*>(row_ptr) + c;
            if ((reinterpret_cast<u64>(p) & 15ull) == 0ull) {
                uint4 raw = *reinterpret_cast<const uint4*>(p);
                v0 = make_float4(
                    __uint_as_float(raw.x << 16u), __uint_as_float(raw.x & 0xFFFF0000u),
                    __uint_as_float(raw.y << 16u), __uint_as_float(raw.y & 0xFFFF0000u));
                v1 = make_float4(
                    __uint_as_float(raw.z << 16u), __uint_as_float(raw.z & 0xFFFF0000u),
                    __uint_as_float(raw.w << 16u), __uint_as_float(raw.w & 0xFFFF0000u));
                return;
            }
            v0 = make_float4(
                __uint_as_float(u32(p[0]) << 16u), __uint_as_float(u32(p[1]) << 16u),
                __uint_as_float(u32(p[2]) << 16u), __uint_as_float(u32(p[3]) << 16u));
            v1 = make_float4(
                __uint_as_float(u32(p[4]) << 16u), __uint_as_float(u32(p[5]) << 16u),
                __uint_as_float(u32(p[6]) << 16u), __uint_as_float(u32(p[7]) << 16u));
            return;
        }
        const float* p = static_cast<const float*>(row_ptr) + c;
        if ((reinterpret_cast<u64>(p) & 15ull) == 0ull) {
            v0 = *reinterpret_cast<const float4*>(p);
            v1 = *reinterpret_cast<const float4*>(p + 4u);
            return;
        }
        v0 = make_float4(p[0], p[1], p[2], p[3]);
        v1 = make_float4(p[4], p[5], p[6], p[7]);
        return;
    }
    float vals[8];
#pragma unroll
    for (u32 i = 0u; i < 8u; i++) {
        u32 col = c + i;
        if (col < dim) {
            vals[i] = (is_bf16 != 0u)
                ? __uint_as_float(u32(static_cast<const u16*>(row_ptr)[col]) << 16u)
                : static_cast<const float*>(row_ptr)[col];
        } else {
            vals[i] = 0.0f;
        }
    }
    v0 = make_float4(vals[0], vals[1], vals[2], vals[3]);
    v1 = make_float4(vals[4], vals[5], vals[6], vals[7]);
}

static __device__ __forceinline__ void qsa_quant_row_blk32(
    const void* row_ptr, u32 c0, u32 dim, u32 is_bf16, u32 sub,
    u8* dst_blk, u8* dst_sc) {
    float4 v0, v1;
    qsa_load_f32_8(row_ptr, c0 + (sub << 3u), dim, is_bf16, v0, v1);
    float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
    u32 mask4 = 0xFu << (threadIdx.x & 28u);
    am = fmaxf(am, __shfl_xor_sync(mask4, am, 1u, 4));
    am = fmaxf(am, __shfl_xor_sync(mask4, am, 2u, 4));
    float inv;
    u32 sc = qsa_mx_scale(am, inv);
    u32 p0 = u32(mma::f2_e4m3x2(v0.x * inv, v0.y * inv)) |
             (u32(mma::f2_e4m3x2(v0.z * inv, v0.w * inv)) << 16u);
    u32 p1 = u32(mma::f2_e4m3x2(v1.x * inv, v1.y * inv)) |
             (u32(mma::f2_e4m3x2(v1.z * inv, v1.w * inv)) << 16u);
    *reinterpret_cast<uint2*>(dst_blk + (sub << 3u)) = make_uint2(p0, p1);
    if (sub == 0u) *dst_sc = u8(sc);
}

static __device__ __forceinline__ void qsa_quant_q_body(
    const void* q, u8* q_fp8, u8* q_sc, u32 live_rows, u32 heads, u32 dim,
    u32 dim_pad, u32 q_bf16) {
    u32 n_sc = dim_pad >> 5u;
    u32 gid = blockIdx.x * QSA_BATCH_THREADS + threadIdx.x;
    u32 blk = gid >> 2u;
    u32 sub = gid & 3u;
    u32 total = live_rows * heads * n_sc;
    if (blk >= total) return;
    u32 row_h = blk / n_sc;
    u32 s_idx = blk - row_h * n_sc;
    u64 eb = (q_bf16 != 0u) ? 2ull : 4ull;
    const void* rp = static_cast<const u8*>(q) + u64(row_h) * u64(dim) * eb;
    qsa_quant_row_blk32(
        rp, s_idx << 5u, dim, q_bf16, sub,
        q_fp8 + u64(blk) * 32ull, q_sc + u64(blk));
}

static __device__ __forceinline__ void qsa_quant_k_body(
    const void* bk, const void* bk_host, const u32* page_table,
    u8* k_fp8, u8* k_sc, u32 seqs, u32 max_blocks, u32 dim, u32 dim_pad,
    u32 compress, u32 bk_bf16, u32 cached, u32 ctx_param, u32 page_shift) {
    u32 slot = blockIdx.y;
    if (slot >= seqs) return;
    u32 n_sc = dim_pad >> 5u;
    u32 gid = blockIdx.x * QSA_BATCH_THREADS + threadIdx.x;
    u32 blk = gid >> 2u;
    u32 sub = gid & 3u;
    u32 total = max_blocks * n_sc;
    if (blk >= total) return;
    u32 b = blk / n_sc;
    u32 s_idx = blk - b * n_sc;
    u64 eb = (bk_bf16 != 0u) ? 2ull : 4ull;
    const void* rp = nullptr;
    if (cached != 0u) {
        bool is_host = false;
        u64 r = kv_row_tier(page_table, slot, b * compress, ctx_param, page_shift, is_host);
        const u8* base = static_cast<const u8*>(is_host ? bk_host : bk);
        rp = base + r * u64(dim / compress) * eb;
    } else {
        const u8* base = static_cast<const u8*>(bk);
        rp = base + (u64(slot) * u64(max_blocks) + u64(b)) * u64(dim) * eb;
    }
    u64 out_blk = (u64(slot) * u64(max_blocks) + u64(b)) * u64(n_sc) + u64(s_idx);
    qsa_quant_row_blk32(
        rp, s_idx << 5u, dim, bk_bf16, sub,
        k_fp8 + out_blk * 32ull, k_sc + out_blk);
}

static __device__ __forceinline__ void qsa_fp8_mma_step(
    const qsa_score_fp8_smem& sm, u32 ks, u32 wm, u32 wn, u32 lane,
    u32 q_col_off, u32 q_sc_off, float a[2][4][4]) {
    u32 qb = wm << 5u;
    u32 kb_base = wn << 5u;
    u32 g = lane >> 2u;
    u32 t = lane & 3u;
    u32 qr0 = qb + (lane & 15u);
    u32 qr1 = qr0 + 16u;
    u32 qc = (ks << 1u) | (lane >> 4u);
    u32 kr0 = kb_base + ((lane >> 4u) << 3u) + (lane & 7u);
    u32 kr1 = kr0 + 16u;
    u32 kc = (ks << 1u) | ((lane >> 3u) & 1u);
    u32 qa0[4], qa1[4], kb[4];
    attn_ldm_x4(qa0, &sm.q[qr0][q_col_off + ((qc ^ ((qr0 >> 1u) & 3u)) << 4u)]);
    attn_ldm_x4(qa1, &sm.q[qr1][q_col_off + ((qc ^ ((qr1 >> 1u) & 3u)) << 4u)]);
    u32 sa0 = u32(sm.q_sc[qb + g + ((t & 1u) << 3u)][q_sc_off + ks]);
    u32 sa1 = u32(sm.q_sc[qb + 16u + g + ((t & 1u) << 3u)][q_sc_off + ks]);
    attn_ldm_x4(kb, &sm.k[kr0][(kc ^ ((kr0 >> 1u) & 3u)) << 4u]);
    u32 sk0 = u32(sm.k_sc[kb_base + g][ks]);
    u32 sk1 = u32(sm.k_sc[kb_base + 8u + g][ks]);
    mma::mma_mx8(a[0][0], qa0, kb, sa0, sk0);
    mma::mma_mx8(a[0][1], qa0, kb + 2u, sa0, sk1);
    mma::mma_mx8(a[1][0], qa1, kb, sa1, sk0);
    mma::mma_mx8(a[1][1], qa1, kb + 2u, sa1, sk1);
    attn_ldm_x4(kb, &sm.k[kr1][(kc ^ ((kr1 >> 1u) & 3u)) << 4u]);
    u32 sk2 = u32(sm.k_sc[kb_base + 16u + g][ks]);
    u32 sk3 = u32(sm.k_sc[kb_base + 24u + g][ks]);
    mma::mma_mx8(a[0][2], qa0, kb, sa0, sk2);
    mma::mma_mx8(a[0][3], qa0, kb + 2u, sa0, sk3);
    mma::mma_mx8(a[1][2], qa1, kb, sa1, sk2);
    mma::mma_mx8(a[1][3], qa1, kb + 2u, sa1, sk3);
}

static __device__ __forceinline__ void qsa_fp8_zero_acc(float a[2][4][4]) {
#pragma unroll
    for (u32 mi = 0u; mi < 2u; mi++) {
#pragma unroll
        for (u32 nt = 0u; nt < 4u; nt++) {
            a[mi][nt][0] = 0.0f;
            a[mi][nt][1] = 0.0f;
            a[mi][nt][2] = 0.0f;
            a[mi][nt][3] = 0.0f;
        }
    }
}

static __device__ __forceinline__ void qsa_fp8_mma_pair(
    const qsa_score_fp8_smem& sm, u32 wm, u32 wn, u32 lane,
    u32 q_col_off, u32 q_sc_off, float a[2][4][4]) {
    qsa_fp8_mma_step(sm, 0u, wm, wn, lane, q_col_off, q_sc_off, a);
    qsa_fp8_mma_step(sm, 1u, wm, wn, lane, q_col_off, q_sc_off, a);
}

static __device__ __forceinline__ void qsa_fp8_accum_heads(
    const float a[4][4], bool h_ok, bool first_h, u32 hl, float tot[4]) {
#pragma unroll
    for (u32 nt = 0u; nt < 4u; nt++) {
        float v0 = (h_ok && a[nt][0] > 0.0f) ? a[nt][0] : 0.0f;
        float v1 = (h_ok && a[nt][1] > 0.0f) ? a[nt][1] : 0.0f;
        float v2 = (h_ok && a[nt][2] > 0.0f) ? a[nt][2] : 0.0f;
        float v3 = (h_ok && a[nt][3] > 0.0f) ? a[nt][3] : 0.0f;
        v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 4u);
        v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 8u);
        v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 4u);
        v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 8u);
        v2 += __shfl_xor_sync(0xFFFFFFFFu, v2, 4u);
        v2 += __shfl_xor_sync(0xFFFFFFFFu, v2, 8u);
        v3 += __shfl_xor_sync(0xFFFFFFFFu, v3, 4u);
        v3 += __shfl_xor_sync(0xFFFFFFFFu, v3, 8u);
        if (hl == nt) {
            if (first_h) {
                tot[0] = v0;
                tot[1] = v1;
                tot[2] = v2;
                tot[3] = v3;
            } else {
                tot[0] += v0;
                tot[1] += v1;
                tot[2] += v2;
                tot[3] += v3;
            }
        }
    }
}

static __device__ __forceinline__ void qsa_fp8_store_row_u16(
    u16* scores, u32 r0, u32 rl, u32 sc_stride, u32 c0, u32 mc, bool active,
    float v0, float v1) {
    if (!active || c0 >= mc) return;
    u16* dst = scores + u64(r0 + rl) * u64(sc_stride) + u64(c0);
    u16 o0 = qsa_f32_to_u16_ord(v0);
    if (c0 + 1u < mc) {
        u16 o1 = qsa_f32_to_u16_ord(v1);
        *reinterpret_cast<u32*>(dst) = u32(o0) | (u32(o1) << 16u);
    } else {
        dst[0] = o0;
    }
}

static __device__ __forceinline__ void qsa_score_fp8_body(
    const u8* q_fp8, const u8* q_sc, const u8* k_fp8, const u8* k_sc,
    const u32* slots, const u32* positions, u16* scores, u32 m0, u32 nm,
    u32 live_rows, u32 seqs, u32 queries, u32 max_blocks, u32 heads, u32 dim_pad,
    u32 compress, u32 block_topk, u32 ragged, u32 sc_stride, u32 btiles,
    qsa_score_fp8_smem& sm) {
    if (m0 >= live_rows) return;
    u32 eff_nm = live_rows - m0;
    if (eff_nm > nm) eff_nm = nm;
    u32 r0 = blockIdx.y * 32u;
    if (r0 >= eff_nm) return;
    u32 b_start = blockIdx.x * 64u * btiles;
    if (b_start >= max_blocks) return;
    u32 nr = eff_nm - r0;
    if (nr > 32u) nr = 32u;
    u32 tid = threadIdx.x;
    if (!qsa_init_rows<32u>(
            slots, positions, m0, r0, nr, seqs, queries, max_blocks, compress,
            block_topk, ragged, b_start, sm.slot, sm.comp, sm.max_comp, sm.same_slot,
            sm.rem_mask)) {
        return;
    }
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 wm = warp >> 1u;
    u32 wn = warp & 1u;
    u32 r_ld = tid >> 2u;
    u32 ch_ld = tid & 3u;
    u32 sw0 = (ch_ld ^ ((r_ld >> 1u) & 3u)) << 4u;
    u32 sw1 = (ch_ld ^ (((r_ld + 64u) >> 1u) & 3u)) << 4u;
    u32 n_sc = dim_pad >> 5u;
    bool q_res = (dim_pad <= 128u && heads <= 4u);
    if (q_res) {
        u32 qh0 = r_ld & 3u;
        u32 qr0 = r_ld >> 2u;
        const u8* qp0 = (qh0 < heads && qr0 < nr)
            ? (q_fp8 + (u64(m0 + r0 + qr0) * u64(heads) + u64(qh0)) * u64(dim_pad))
            : nullptr;
        u32 qr1 = qr0 + 16u;
        const u8* qp1 = (qh0 < heads && qr1 < nr)
            ? (q_fp8 + (u64(m0 + r0 + qr1) * u64(heads) + u64(qh0)) * u64(dim_pad))
            : nullptr;
        *reinterpret_cast<uint4*>(&sm.q[r_ld][sw0]) = (qp0 != nullptr)
            ? __ldg(reinterpret_cast<const uint4*>(qp0 + (ch_ld << 4u)))
            : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&sm.q[r_ld + 64u][sw1]) = (qp1 != nullptr)
            ? __ldg(reinterpret_cast<const uint4*>(qp1 + (ch_ld << 4u)))
            : make_uint4(0u, 0u, 0u, 0u);
        if (dim_pad == 128u) {
            *reinterpret_cast<uint4*>(&sm.q[r_ld][64u + sw0]) = (qp0 != nullptr)
                ? __ldg(reinterpret_cast<const uint4*>(qp0 + 64u + (ch_ld << 4u)))
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sm.q[r_ld + 64u][64u + sw1]) = (qp1 != nullptr)
                ? __ldg(reinterpret_cast<const uint4*>(qp1 + 64u + (ch_ld << 4u)))
                : make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < 128u) {
            u32 qsr = tid >> 2u;
            u32 qsh = tid & 3u;
            const u8* qsp = (qsr < nr && qsh < heads)
                ? (q_sc + (u64(m0 + r0 + qsr) * u64(heads) + u64(qsh)) * u64(n_sc))
                : nullptr;
            if (dim_pad == 128u) {
                *reinterpret_cast<u32*>(&sm.q_sc[tid][0]) = (qsp != nullptr)
                    ? *reinterpret_cast<const u32*>(qsp)
                    : 0x7F7F7F7Fu;
            } else {
                *reinterpret_cast<u16*>(&sm.q_sc[tid][0]) = (qsp != nullptr)
                    ? *reinterpret_cast<const u16*>(qsp)
                    : u16(0x7F7Fu);
            }
        }
    }
    while (qsa_next_slot(sm.slot, sm.comp, nr, sm.max_comp, sm.same_slot, sm.rem_mask, sm.cur_slot, sm.cur_max)) {
        u32 cur_slot = sm.cur_slot;
        u32 max_comp = sm.cur_max;
        if (max_comp <= block_topk || b_start >= max_comp) {
            prim::block_sync();
            continue;
        }
        u64 k_slot_base = u64(cur_slot) * u64(max_blocks);
#pragma unroll 1
        for (u32 bt = 0u; bt < btiles; bt++) {
            u32 b0 = b_start + bt * 64u;
            if (b0 >= max_comp) break;
            u32 wn_b0 = b0 + (wn << 5u);
            u32 rl0 = (wm << 3u) + (lane >> 4u);
            bool act0 = (rl0 < nr) && (sm.slot[rl0] == cur_slot) && (sm.comp[rl0] > block_topk) && (wn_b0 < sm.comp[rl0]);
            bool act1 = (rl0 + 2u < nr) && (sm.slot[rl0 + 2u] == cur_slot) && (sm.comp[rl0 + 2u] > block_topk) && (wn_b0 < sm.comp[rl0 + 2u]);
            bool act2 = (rl0 + 4u < nr) && (sm.slot[rl0 + 4u] == cur_slot) && (sm.comp[rl0 + 4u] > block_topk) && (wn_b0 < sm.comp[rl0 + 4u]);
            bool act3 = (rl0 + 6u < nr) && (sm.slot[rl0 + 6u] == cur_slot) && (sm.comp[rl0 + 6u] > block_topk) && (wn_b0 < sm.comp[rl0 + 6u]);
            bool warp_active = __any_sync(0xFFFFFFFFu, act0 || act1 || act2 || act3);
            const u8* k_row_p = ((b0 + r_ld) < max_comp)
                ? (k_fp8 + (k_slot_base + u64(b0 + r_ld)) * u64(dim_pad))
                : nullptr;
            bool need_tail_sync = (bt + 1u < btiles && b0 + 64u < max_comp) || (sm.same_slot == 0u);
            float tot0[4], tot1[4];
            if (q_res) {
                float a[2][4][4];
                qsa_fp8_zero_acc(a);
#pragma unroll 1
                for (u32 d0 = 0u; d0 < dim_pad; d0 += 64u) {
                    *reinterpret_cast<uint4*>(&sm.k[r_ld][sw0]) = (k_row_p != nullptr)
                        ? __ldg(reinterpret_cast<const uint4*>(k_row_p + d0 + (ch_ld << 4u)))
                        : make_uint4(0u, 0u, 0u, 0u);
                    if (tid < 64u) {
                        u32 s0 = d0 >> 5u;
                        *reinterpret_cast<u16*>(&sm.k_sc[tid][0]) = ((b0 + tid) < max_comp)
                            ? *reinterpret_cast<const u16*>(k_sc + (k_slot_base + u64(b0 + tid)) * u64(n_sc) + u64(s0))
                            : u16(0x7F7Fu);
                    }
                    prim::block_sync();
                    if (warp_active) {
                        qsa_fp8_mma_pair(sm, wm, wn, lane, d0, d0 >> 5u, a);
                    }
                    if (d0 + 64u < dim_pad || need_tail_sync) {
                        prim::block_sync();
                    }
                }
                if (warp_active) {
                    u32 hl = (lane >> 2u) & 3u;
                    qsa_fp8_accum_heads(a[0], hl < heads, true, hl, tot0);
                    qsa_fp8_accum_heads(a[1], hl < heads, true, hl, tot1);
                }
            } else {
#pragma unroll 1
                for (u32 h0 = 0u; h0 < heads; h0 += 4u) {
                    float a[2][4][4];
                    qsa_fp8_zero_acc(a);
                    u32 qh = h0 + (r_ld & 3u);
                    u32 qr0 = r_ld >> 2u;
                    u32 qr1 = qr0 + 16u;
                    const u8* qp0 = (qh < heads && qr0 < nr)
                        ? (q_fp8 + (u64(m0 + r0 + qr0) * u64(heads) + u64(qh)) * u64(dim_pad))
                        : nullptr;
                    const u8* qp1 = (qh < heads && qr1 < nr)
                        ? (q_fp8 + (u64(m0 + r0 + qr1) * u64(heads) + u64(qh)) * u64(dim_pad))
                        : nullptr;
#pragma unroll 1
                    for (u32 d0 = 0u; d0 < dim_pad; d0 += 64u) {
                        u32 d_off = d0 + (ch_ld << 4u);
                        *reinterpret_cast<uint4*>(&sm.q[r_ld][sw0]) = (qp0 != nullptr)
                            ? __ldg(reinterpret_cast<const uint4*>(qp0 + d_off))
                            : make_uint4(0u, 0u, 0u, 0u);
                        *reinterpret_cast<uint4*>(&sm.q[r_ld + 64u][sw1]) = (qp1 != nullptr)
                            ? __ldg(reinterpret_cast<const uint4*>(qp1 + d_off))
                            : make_uint4(0u, 0u, 0u, 0u);
                        *reinterpret_cast<uint4*>(&sm.k[r_ld][sw0]) = (k_row_p != nullptr)
                            ? __ldg(reinterpret_cast<const uint4*>(k_row_p + d_off))
                            : make_uint4(0u, 0u, 0u, 0u);
                        if (tid < 128u) {
                            u32 s0 = d0 >> 5u;
                            u32 qsr = tid >> 2u;
                            u32 qsh = h0 + (tid & 3u);
                            *reinterpret_cast<u16*>(&sm.q_sc[tid][0]) = (qsr < nr && qsh < heads)
                                ? *reinterpret_cast<const u16*>(q_sc + (u64(m0 + r0 + qsr) * u64(heads) + u64(qsh)) * u64(n_sc) + u64(s0))
                                : u16(0x7F7Fu);
                            if (tid < 64u) {
                                *reinterpret_cast<u16*>(&sm.k_sc[tid][0]) = ((b0 + tid) < max_comp)
                                    ? *reinterpret_cast<const u16*>(k_sc + (k_slot_base + u64(b0 + tid)) * u64(n_sc) + u64(s0))
                                    : u16(0x7F7Fu);
                            }
                        }
                        prim::block_sync();
                        if (warp_active) {
                            qsa_fp8_mma_pair(sm, wm, wn, lane, 0u, 0u, a);
                        }
                        if (d0 + 64u < dim_pad || h0 + 4u < heads || need_tail_sync) {
                            prim::block_sync();
                        }
                    }
                    if (warp_active) {
                        u32 hl = (lane >> 2u) & 3u;
                        qsa_fp8_accum_heads(a[0], (h0 + hl) < heads, h0 == 0u, hl, tot0);
                        qsa_fp8_accum_heads(a[1], (h0 + hl) < heads, h0 == 0u, hl, tot1);
                    }
                }
            }
            if (warp_active) {
                u32 hl = (lane >> 2u) & 3u;
                u32 t = lane & 3u;
                u32 c0 = wn_b0 + (hl << 3u) + (t << 1u);
                qsa_fp8_store_row_u16(scores, r0, rl0, sc_stride, c0, act0 ? sm.comp[rl0] : 0u, act0, tot0[0], tot0[1]);
                qsa_fp8_store_row_u16(scores, r0, rl0 + 2u, sc_stride, c0, act1 ? sm.comp[rl0 + 2u] : 0u, act1, tot0[2], tot0[3]);
                qsa_fp8_store_row_u16(scores, r0, rl0 + 4u, sc_stride, c0, act2 ? sm.comp[rl0 + 4u] : 0u, act2, tot1[0], tot1[1]);
                qsa_fp8_store_row_u16(scores, r0, rl0 + 6u, sc_stride, c0, act3 ? sm.comp[rl0 + 6u] : 0u, act3, tot1[2], tot1[3]);
            }
        }
        if (sm.same_slot != 0u) break;
    }
}

static __device__ __forceinline__ u16 qsa_u16_at(uint4 v, u32 j) {
    u32 w = (j < 4u) ? ((j < 2u) ? v.x : v.y) : ((j < 6u) ? v.z : v.w);
    return u16((j & 1u) ? (w >> 16u) : (w & 0xFFFFu));
}

static __device__ __forceinline__ void qsa_u16_emit_slot(
    bool hit, u16 k, u32 idx, u32 lane, u32 base_off, u32 cap, u32& counter,
    qsa_topk_u16_smem& sm) {
    u32 bm = __ballot_sync(0xFFFFFFFFu, hit);
    if (bm != 0u) {
        u32 wb = 0u;
        if (lane == 0u) wb = atomicAdd(&counter, __popc(bm));
        wb = __shfl_sync(0xFFFFFFFFu, wb, 0u);
        if (hit) {
            u32 si = wb + __popc(bm & ((1u << lane) - 1u));
            if (si < cap) {
                sm.u.kv.keys[base_off + si] = k;
                sm.u.kv.idxs[base_off + si] = idx;
            }
        }
    }
}

static __device__ __forceinline__ void qsa_topk_u16_body(
    const u16* scores, const u32* positions, u32* out,
    u32 m0, u32 nm, u32 live_rows, u32 queries, u32 max_blocks, u32 sc_stride,
    u32 picks, u32 block_topk, u32 compress, u32 ragged, qsa_topk_u16_smem& sm) {
    u32 lm = blockIdx.x;
    if (lm >= nm || m0 + lm >= live_rows) return;
    u32 m = m0 + lm;
    u32 tid = threadIdx.x;
    u32 pos = (ragged != 0u) ? positions[m] : (m % queries);
    u32 complete = (pos == 0xFFFFFFFFu) ? max_blocks : ((pos + 1u) / compress);
    if (complete > max_blocks) complete = max_blocks;
    u32* dst = out + u64(m) * u64(picks);
    if (complete <= block_topk) {
        for (u32 i = tid; i < picks; i += QSA_BATCH_THREADS) {
            dst[i] = (i <= pos) ? i : QSA_SKIP;
        }
        return;
    }
    const u16* sc = scores + u64(lm) * u64(sc_stride);
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 hc = warp & 1u;
    for (u32 i = tid; i < 4096u; i += QSA_BATCH_THREADS) sm.u.hist[i >> 11u][i & 2047u] = 0u;
    if (tid < 16u) sm.sub_hist[tid] = 0u;
    if (tid == 0u) {
        sm.cnt_pack = 0u;
        sm.cnt = 0u;
        sm.eq_stash = 0u;
        sm.eq16_cnt = 0u;
    }
    prim::block_sync();

    // Pass 0: vectorized u16 scan into 2-way 11-bit histogram.
    u32 n8 = complete >> 3u;
    for (u32 g8 = tid; g8 < n8; g8 += QSA_BATCH_THREADS) {
        uint4 v = __ldg(reinterpret_cast<const uint4*>(sc) + g8);
        u32 w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (u32 j = 0u; j < 4u; j++) {
            u32 b0 = (w[j] & 0x7FF0u) >> 4u;
            u32 b1 = (w[j] >> 20u) & 0x7FFu;
            if (b0 != 0u) atomicAdd(&sm.u.hist[hc][b0], 1u);
            if (b1 != 0u) atomicAdd(&sm.u.hist[hc][b1], 1u);
        }
    }
    u32 tail_base = n8 << 3u;
    if (tail_base + tid < complete) {
        u32 b = (u32(sc[tail_base + tid]) & 0x7FF0u) >> 4u;
        if (b != 0u) atomicAdd(&sm.u.hist[hc][b], 1u);
    }
    prim::block_sync();

    u32 base_b = (255u - tid) << 3u;
    u32 my_sum = 0u;
#pragma unroll
    for (u32 k = 0u; k < 8u; k++) {
        u32 bi = base_b + 7u - k;
        my_sum += sm.u.hist[0][bi] + sm.u.hist[1][bi];
    }
    u32 wsum = my_sum;
#pragma unroll
    for (u32 off = 1u; off < 32u; off <<= 1u) {
        u32 n = __shfl_up_sync(0xFFFFFFFFu, wsum, off);
        if (lane >= off) wsum += n;
    }
    if (lane == 31u) sm.scan[warp] = wsum;
    prim::block_sync();
    u32 w_off = 0u;
    for (u32 w = 0u; w < warp; w++) w_off += sm.scan[w];
    u32 end_c = w_off + wsum;
    u32 start_c = end_c - my_sum;
    if (start_c < block_topk && end_c >= block_topk) {
        u32 cur = start_c;
        for (int k = 7; k >= 0; k--) {
            u32 bi = base_b + u32(k);
            u32 c = sm.u.hist[0][bi] + sm.u.hist[1][bi];
            if (cur + c >= block_topk) {
                sm.pref11 = bi;
                sm.rem = block_topk - cur;
                sm.eq_cnt = c;
                break;
            }
            cur += c;
        }
    } else if (tid == 255u && end_c < block_topk) {
        sm.pref11 = 0u;
        sm.rem = block_topk - end_c;
        sm.eq_cnt = complete - end_c;
    }
    prim::block_sync();

    u32 pref11 = sm.pref11;
    bool need_refine = (sm.eq_cnt > sm.rem);
    u32 stash_pow2 = need_refine ? qsa_next_pow2(sm.eq_cnt) : 0u;
    bool stash_eq = need_refine && (block_topk + stash_pow2 <= QSA_MAX_TOPK);
    u32 stash_cap = stash_eq ? sm.eq_cnt : 0u;
    u32 n8_w = (n8 + 31u) & ~31u;
    for (u32 g8 = tid; g8 < n8_w; g8 += QSA_BATCH_THREADS) {
        bool in8 = g8 < n8;
        uint4 v = in8 ? __ldg(reinterpret_cast<const uint4*>(sc) + g8) : make_uint4(0u, 0u, 0u, 0u);
        u32 gt_m = 0u;
        u32 eq_m = 0u;
        if (in8) {
#pragma unroll
            for (u32 j = 0u; j < 8u; j++) {
                u32 kv = u32(qsa_u16_at(v, j));
                u32 h = kv >> 4u;
                if (need_refine ? (h > pref11) : (h >= pref11)) gt_m |= (1u << j);
                if (need_refine && h == pref11) {
                    atomicAdd(&sm.sub_hist[kv & 15u], 1u);
                    if (stash_eq) eq_m |= (1u << j);
                }
            }
        }
        u32 pack = __popc(gt_m) | (__popc(eq_m) << 16u);
        if (__any_sync(0xFFFFFFFFu, pack != 0u)) {
            u32 ps = pack;
#pragma unroll
            for (u32 off = 1u; off < 32u; off <<= 1u) {
                u32 n = __shfl_up_sync(0xFFFFFFFFu, ps, off);
                if (lane >= off) ps += n;
            }
            u32 wb = 0u;
            if (lane == 31u) wb = atomicAdd(&sm.cnt_pack, ps);
            wb = __shfl_sync(0xFFFFFFFFu, wb, 31u);
            u32 my_base = wb + (ps - pack);
            u32 bg = g8 << 3u;
            u32 g_off = my_base & 0xFFFFu;
            while (gt_m != 0u) {
                u32 j = __ffs(gt_m) - 1u;
                gt_m &= gt_m - 1u;
                if (g_off < block_topk) {
                    sm.u.kv.keys[g_off] = qsa_u16_at(v, j);
                    sm.u.kv.idxs[g_off] = bg + j;
                }
                g_off++;
            }
            u32 e_off = my_base >> 16u;
            while (eq_m != 0u) {
                u32 j = __ffs(eq_m) - 1u;
                eq_m &= eq_m - 1u;
                if (e_off < stash_cap) {
                    sm.u.kv.keys[block_topk + e_off] = qsa_u16_at(v, j);
                    sm.u.kv.idxs[block_topk + e_off] = bg + j;
                }
                e_off++;
            }
        }
    }
    if (tail_base < complete) {
        u32 g = tail_base + tid;
        bool in_r = g < complete;
        u32 k = in_r ? u32(sc[g]) : 0u;
        u32 h = k >> 4u;
        bool is_gt = in_r && (need_refine ? (h > pref11) : (h >= pref11));
        bool is_eq = in_r && need_refine && (h == pref11);
        if (is_eq) atomicAdd(&sm.sub_hist[k & 15u], 1u);
        u32 pack = (is_gt ? 1u : 0u) | ((stash_eq && is_eq) ? (1u << 16u) : 0u);
        if (__any_sync(0xFFFFFFFFu, pack != 0u)) {
            u32 ps = pack;
#pragma unroll
            for (u32 off = 1u; off < 32u; off <<= 1u) {
                u32 n = __shfl_up_sync(0xFFFFFFFFu, ps, off);
                if (lane >= off) ps += n;
            }
            u32 wb = 0u;
            if (lane == 31u) wb = atomicAdd(&sm.cnt_pack, ps);
            wb = __shfl_sync(0xFFFFFFFFu, wb, 31u);
            u32 my_base = wb + (ps - pack);
            if (is_gt) {
                u32 si = my_base & 0xFFFFu;
                if (si < block_topk) {
                    sm.u.kv.keys[si] = u16(k);
                    sm.u.kv.idxs[si] = g;
                }
            }
            if (stash_eq && is_eq) {
                u32 si = my_base >> 16u;
                if (si < stash_cap) {
                    sm.u.kv.keys[block_topk + si] = u16(k);
                    sm.u.kv.idxs[block_topk + si] = g;
                }
            }
        }
    }
    prim::block_sync();
    if (tid == 0u) {
        sm.cnt = sm.cnt_pack & 0xFFFFu;
        sm.eq_stash = sm.cnt_pack >> 16u;
    }
    prim::block_sync();

    if (need_refine && sm.cnt < block_topk) {
        if (tid == 0u) {
            u32 rem = block_topk - sm.cnt;
            u32 thr_lo = 0u;
            u32 eq_c = 0u;
            for (int b = 15; b >= 0; b--) {
                u32 c = sm.sub_hist[b];
                if (rem <= c) {
                    thr_lo = u32(b);
                    eq_c = c;
                    break;
                }
                rem -= c;
            }
            sm.thr16 = (pref11 << 4u) | thr_lo;
            sm.eq_thr = (eq_c <= rem) ? 1u : 0u;
            sm.eq16_cnt = eq_c;
        }
        prim::block_sync();
        u32 thr16 = sm.thr16;
        bool take_all_eq = (sm.eq_thr != 0u);
        if (stash_eq) {
            u32 ns = sm.eq_stash;
            u32 eq16_p2 = take_all_eq ? 0u : qsa_next_pow2(sm.eq16_cnt);
            bool compact_eq16 = !take_all_eq && (block_topk + ns + eq16_p2 <= QSA_MAX_TOPK);
            if (tid == 0u) sm.eq16_cnt = 0u;
            prim::block_sync();
            u32 ns_w = (ns + 31u) & ~31u;
            for (u32 i = tid; i < ns_w; i += QSA_BATCH_THREADS) {
                bool in_s = i < ns;
                u16 k = in_s ? sm.u.kv.keys[block_topk + i] : u16(0u);
                u32 idx = in_s ? sm.u.kv.idxs[block_topk + i] : 0u;
                bool hit = in_s && (take_all_eq ? (u32(k) >= thr16) : (u32(k) > thr16));
                qsa_u16_emit_slot(hit, k, idx, lane, 0u, block_topk, sm.cnt, sm);
                if (compact_eq16) {
                    qsa_u16_emit_slot(in_s && u32(k) == thr16, k, idx, lane, block_topk + ns, eq16_p2, sm.eq16_cnt, sm);
                }
            }
            prim::block_sync();
            if (sm.cnt < block_topk) {
                u32 sort_off = compact_eq16 ? (block_topk + ns) : block_topk;
                u32 sort_n = compact_eq16 ? sm.eq16_cnt : ns;
                u32 scap = qsa_next_pow2(sort_n);
                for (u32 i = tid; i < scap; i += QSA_BATCH_THREADS) {
                    if (i >= sort_n || (!compact_eq16 && u32(sm.u.kv.keys[sort_off + i]) != thr16)) {
                        sm.u.kv.idxs[sort_off + i] = QSA_SKIP;
                    }
                }
                prim::block_sync();
                u32 shalf = scap >> 1u;
                for (u32 ks = 2u; ks <= scap; ks <<= 1u) {
                    for (u32 js = ks >> 1u; js > 0u; js >>= 1u) {
                        u32 jmask = js - 1u;
                        for (u32 p = tid; p < shalf; p += QSA_BATCH_THREADS) {
                            u32 i = ((p & ~jmask) << 1u) | (p & jmask);
                            u32 ixj = i + js;
                            u32 ai = sm.u.kv.idxs[sort_off + i];
                            u32 aj = sm.u.kv.idxs[sort_off + ixj];
                            bool asc = (i & ks) == 0u;
                            if (asc ? (aj < ai) : (ai < aj)) {
                                sm.u.kv.idxs[sort_off + i] = aj;
                                sm.u.kv.idxs[sort_off + ixj] = ai;
                            }
                        }
                        prim::block_sync();
                    }
                }
                u32 base_c = sm.cnt;
                u32 need = block_topk - base_c;
                for (u32 i = tid; i < need; i += QSA_BATCH_THREADS) {
                    sm.u.kv.keys[base_c + i] = u16(thr16);
                    sm.u.kv.idxs[base_c + i] = sm.u.kv.idxs[sort_off + i];
                }
                prim::block_sync();
                if (tid == 0u) sm.cnt = block_topk;
                prim::block_sync();
            }
        } else {
            for (u32 g8 = tid; g8 < n8_w; g8 += QSA_BATCH_THREADS) {
                bool in8 = g8 < n8;
                uint4 v = in8 ? __ldg(reinterpret_cast<const uint4*>(sc) + g8) : make_uint4(0u, 0u, 0u, 0u);
                u32 w[4] = {v.x, v.y, v.z, v.w};
                u32 bg = g8 << 3u;
#pragma unroll
                for (u32 j = 0u; j < 4u; j++) {
                    u32 k0 = w[j] & 0xFFFFu;
                    u32 k1 = w[j] >> 16u;
                    bool hit0 = in8 && ((k0 >> 4u) == pref11) && (take_all_eq ? (k0 >= thr16) : (k0 > thr16));
                    bool hit1 = in8 && ((k1 >> 4u) == pref11) && (take_all_eq ? (k1 >= thr16) : (k1 > thr16));
                    qsa_u16_emit_slot(hit0, u16(k0), bg + (j << 1u), lane, 0u, block_topk, sm.cnt, sm);
                    qsa_u16_emit_slot(hit1, u16(k1), bg + (j << 1u) + 1u, lane, 0u, block_topk, sm.cnt, sm);
                }
            }
            {
                u32 g = tail_base + tid;
                bool in_r = g < complete;
                u32 k = in_r ? u32(sc[g]) : 0u;
                bool hit = in_r && ((k >> 4u) == pref11) && (take_all_eq ? (k >= thr16) : (k > thr16));
                qsa_u16_emit_slot(hit, u16(k), g, lane, 0u, block_topk, sm.cnt, sm);
            }
            prim::block_sync();
            u32 cnt = sm.cnt;
            if (cnt < block_topk) {
                for (u32 g0 = 0u; g0 < complete && cnt < block_topk; g0 += QSA_BATCH_THREADS) {
                    u32 g = g0 + tid;
                    u32 k = (g < complete) ? u32(sc[g]) : 0xFFFFu;
                    u32 hit = (g < complete && k == thr16) ? 1u : 0u;
                    u32 bm = __ballot_sync(0xFFFFFFFFu, hit != 0u);
                    u32 wo = __popc(bm & ((1u << lane) - 1u));
                    if (lane == 31u) sm.scan[warp] = __popc(bm);
                    prim::block_sync();
                    u32 wb = 0u;
                    u32 tot = 0u;
                    for (u32 w = 0u; w < 8u; w++) {
                        if (w < warp) wb += sm.scan[w];
                        tot += sm.scan[w];
                    }
                    if (hit != 0u) {
                        u32 si = cnt + wb + wo;
                        if (si < block_topk) {
                            sm.u.kv.keys[si] = u16(k);
                            sm.u.kv.idxs[si] = g;
                        }
                    }
                    cnt += tot;
                    prim::block_sync();
                }
                if (tid == 0u) sm.cnt = cnt;
                prim::block_sync();
            }
        }
    }

    u32 cnt = sm.cnt;
    if (cnt > block_topk) cnt = block_topk;
    u32 cap = qsa_next_pow2(block_topk);
    for (u32 i = tid; i < cap; i += QSA_BATCH_THREADS) {
        if (i >= cnt) {
            sm.u.kv.keys[i] = 0u;
            sm.u.kv.idxs[i] = (i < block_topk) ? max_blocks : QSA_SKIP;
        }
    }
    prim::block_sync();
    u32 half = cap >> 1u;
    for (u32 k_stage = 2u; k_stage <= cap; k_stage <<= 1u) {
        for (u32 j_step = k_stage >> 1u; j_step > 0u; j_step >>= 1u) {
            u32 jmask = j_step - 1u;
            for (u32 p = tid; p < half; p += QSA_BATCH_THREADS) {
                u32 i = ((p & ~jmask) << 1u) | (p & jmask);
                u32 ixj = i + j_step;
                u32 ki = sm.u.kv.keys[i];
                u32 ii = sm.u.kv.idxs[i];
                u32 kj = sm.u.kv.keys[ixj];
                u32 ij = sm.u.kv.idxs[ixj];
                bool asc = (i & k_stage) == 0u;
                bool swap = asc ? qsa_better(kj, ij, ki, ii) : qsa_better(ki, ii, kj, ij);
                if (swap) {
                    sm.u.kv.keys[i] = u16(kj);
                    sm.u.kv.idxs[i] = ij;
                    sm.u.kv.keys[ixj] = u16(ki);
                    sm.u.kv.idxs[ixj] = ii;
                }
            }
            prim::block_sync();
        }
    }
    u32 block_tokens = block_topk * compress;
    u32 tail_len = (pos == 0xFFFFFFFFu) ? 0u : ((pos + 1u) % compress);
    if (compress == 4u) {
        for (u32 i = tid; i < picks; i += QSA_BATCH_THREADS) {
            if (i < block_tokens) {
                dst[i] = (sm.u.kv.idxs[i >> 2u] << 2u) | (i & 3u);
            } else if (i < block_tokens + tail_len) {
                dst[i] = (complete << 2u) + (i - block_tokens);
            } else {
                dst[i] = QSA_SKIP;
            }
        }
    } else {
        for (u32 i = tid; i < picks; i += QSA_BATCH_THREADS) {
            if (i < block_tokens) {
                u32 b = sm.u.kv.idxs[i / compress];
                dst[i] = b * compress + (i % compress);
            } else if (i < block_tokens + tail_len) {
                dst[i] = complete * compress + (i - block_tokens);
            } else {
                dst[i] = QSA_SKIP;
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(QSA_BATCH_THREADS, QSA_FP8_MIN_BLOCKS)
void tessera_qsa_batch_fp8(
    const void* q, const void* bk, float* scores_buf, const u32* slots,
    const u32* positions, u32* out, const u32* page_table, const void* bk_host,
    u32 mode, u32 m0, u32 nm, u32 live_rows, u32 seqs, u32 queries, u32 max_blocks,
    u32 heads, u32 dim, u32 picks, u32 block_topk, u32 compress, u32 ragged,
    u32 q_bf16, u32 bk_bf16, u32 cached, u32 ctx_param, u32 page_shift,
    u64 score_off, u32 dim_pad, u32 sc_stride, u32 btiles, u64 off_q8, u64 off_qs,
    u64 off_k8, u64 off_ks) {
    __shared__ qsa_batch_fp8_smem sm;
    u8* base = reinterpret_cast<u8*>(scores_buf + score_off);
    u16* scores = reinterpret_cast<u16*>(base);
    u8* q_fp8 = base + off_q8;
    u8* q_sc = base + off_qs;
    u8* k_fp8 = base + off_k8;
    u8* k_sc = base + off_ks;
    if (mode == 0u) {
        qsa_score_fp8_body(
            q_fp8, q_sc, k_fp8, k_sc, slots, positions, scores, m0, nm, live_rows,
            seqs, queries, max_blocks, heads, dim_pad, compress, block_topk, ragged,
            sc_stride, btiles, sm.sc);
    } else if (mode == 1u) {
        qsa_topk_u16_body(
            scores, positions, out, m0, nm, live_rows, queries, max_blocks, sc_stride,
            picks, block_topk, compress, ragged, sm.tk);
    } else if (mode == 2u) {
        qsa_quant_q_body(q, q_fp8, q_sc, live_rows, heads, dim, dim_pad, q_bf16);
    } else {
        qsa_quant_k_body(
            bk, bk_host, page_table, k_fp8, k_sc, seqs, max_blocks, dim, dim_pad,
            compress, bk_bf16, cached, ctx_param, page_shift);
    }
}

#else

extern "C" __global__ __launch_bounds__(QSA_BATCH_THREADS) void tessera_qsa_batch_fp8(
    const void*, const void*, float*, const u32*, const u32*, u32*, const u32*, const void*,
    u32, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32,
    u64, u32, u32, u32, u64, u64, u64, u64) {}

#endif

#undef QSA_BATCH_ENTRY

#endif
