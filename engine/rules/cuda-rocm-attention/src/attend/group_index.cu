#include <tessera/1/core>
#include <tessera/1/mma>
#include "mla_common.cuh"

#if defined(TESSERA_CUDA)

static __device__ __forceinline__ float gi_load_f(const void* p, u64 idx, u32 is_bf16) {
    if (is_bf16 != 0u) {
        u16 bits = static_cast<const u16*>(p)[idx];
        return __int_as_float(u32(bits) << 16u);
    }
    return static_cast<const float*>(p)[idx];
}

static __device__ __forceinline__ void gi_store_f(void* p, u64 idx, float v, u32 is_bf16) {
    if (is_bf16 != 0u) {
        u32 bits;
        asm("cvt.rn.bf16x2.f32 %0, %1, %1;" : "=r"(bits) : "f"(v));
        static_cast<u16*>(p)[idx] = u16(bits & 0xFFFFu);
    } else {
        static_cast<float*>(p)[idx] = v;
    }
}

static __device__ __forceinline__ u32 gi_f32_order(float v) {
    u32 b = __float_as_uint(isnan(v) ? attn_neg_inf() : v);
    u32 mask = ((b >> 31u) != 0u) ? 0xFFFFFFFFu : 0x80000000u;
    return b ^ mask;
}

extern "C" __global__ __launch_bounds__(128) void tessera_group_pool(
    const void* kv, const void* kg, const void* ape, const void* kn,
    const u32* slots, const u32* positions, const float* raw_in, float* raw_out, void* grp,
    const u32* page_table, u32 seqs, u32 rows, u32 max_groups,
    u32 ratio, u32 dim, u32 rope, u32 ctx_param, u32 page_shift,
    u32 kv_bf16, u32 kg_bf16, u32 ape_bf16, u32 kn_bf16, u32 g_bf16,
    float eps, float theta) {
    u32 s = blockIdx.x;
    if (s >= seqs) return;
    u32 tid = threadIdx.x;
    u32 row_w = dim / ratio;
    u64 raw_elems = u64(ratio) * 2ull * u64(dim);
    u64 raw_slot = u64(s) * raw_elems;
    if (raw_out != raw_in) {
        for (u64 i = tid; i < raw_elems; i += 128u) {
            raw_out[raw_slot + i] = raw_in[raw_slot + i];
        }
        prim::block_sync();
    }
    u32 start = dim - rope;
    __shared__ float s_sum[4];
    __shared__ float s_pool[128];
    for (u32 r = 0u; r < rows; r++) {
        if (slots[r] != s) continue;
        u32 p = positions[r];
        u32 sub = p % ratio;
        u64 rbase = raw_slot + u64(sub) * 2ull * u64(dim);
        u64 src = u64(r) * u64(dim);
        for (u32 d = tid; d < dim; d += 128u) {
            raw_out[rbase + d] = gi_load_f(kv, src + d, kv_bf16);
            raw_out[rbase + dim + d] = gi_load_f(kg, src + d, kg_bf16);
        }
        prim::block_sync();
        u32 g = p / ratio;
        if (sub + 1u == ratio && g < max_groups) {
            u64 dst = kv_row_at(page_table, s, g * ratio, ctx_param, page_shift) * u64(row_w);
            float local_sq = 0.0f;
            for (u32 d = tid; d < dim; d += 128u) {
                float mg = attn_neg_inf();
                for (u32 k = 0u; k < ratio; k++) {
                    u64 kb = raw_slot + u64(k) * 2ull * u64(dim);
                    float v = raw_out[kb + dim + d] + gi_load_f(ape, u64(k) * dim + d, ape_bf16);
                    if (v > mg) mg = v;
                }
                float sum_e = 0.0f, acc = 0.0f;
                for (u32 k = 0u; k < ratio; k++) {
                    u64 kb = raw_slot + u64(k) * 2ull * u64(dim);
                    float e = __expf(raw_out[kb + dim + d] + gi_load_f(ape, u64(k) * dim + d, ape_bf16) - mg);
                    sum_e += e;
                    acc += e * raw_out[kb + d];
                }
                float pooled = acc / sum_e;
                if (dim <= 128u) s_pool[d] = pooled;
                else gi_store_f(grp, dst + d, pooled, g_bf16);
                local_sq += pooled * pooled;
            }
            for (u32 o = 16u; o > 0u; o >>= 1u) local_sq += __shfl_xor_sync(0xFFFFFFFFu, local_sq, o);
            if ((tid & 31u) == 0u) s_sum[tid >> 5u] = local_sq;
            prim::block_sync();
            float inv = rsqrtf((s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]) / float(dim) + eps);
            for (u32 d = tid; d < start; d += 128u) {
                float base_v = (dim <= 128u) ? s_pool[d] : gi_load_f(grp, dst + d, g_bf16);
                gi_store_f(grp, dst + d, base_v * inv * gi_load_f(kn, d, kn_bf16), g_bf16);
            }
            float gpos = float(g * ratio);
            u32 pairs = rope >> 1u;
            for (u32 pr = tid; pr < pairs; pr += 128u) {
                u32 i0 = start + (pr << 1u);
                u32 i1 = i0 + 1u;
                float b0 = (dim <= 128u) ? s_pool[i0] : gi_load_f(grp, dst + i0, g_bf16);
                float b1 = (dim <= 128u) ? s_pool[i1] : gi_load_f(grp, dst + i1, g_bf16);
                float x0 = b0 * inv * gi_load_f(kn, i0, kn_bf16);
                float x1 = b1 * inv * gi_load_f(kn, i1, kn_bf16);
                float ang = gpos * powf(theta, -float(pr << 1u) / float(rope));
                float sn, cs;
                __sincosf(ang, &sn, &cs);
                gi_store_f(grp, dst + i0, x0 * cs - x1 * sn, g_bf16);
                gi_store_f(grp, dst + i1, x1 * cs + x0 * sn, g_bf16);
            }
            prim::block_sync();
        }
    }
}

static __device__ __forceinline__ void gi_score_tc_body(
    const void* q, const void* hw, const void* grp,
    const u32* slots, const u32* positions, float* scores,
    const u32* page_table, u32 m0, u32 nm, u32 max_groups,
    u32 ratio, u32 group_topk, u32 ctx_param, u32 page_shift,
    u32 q_bf16, u32 hw_bf16) {
    u32 lm = blockIdx.y;
    if (lm >= nm) return;
    u32 m = m0 + lm;
    u32 cur_g = positions[m] / ratio;
    u32 complete = (cur_g < max_groups) ? cur_g : max_groups;
    if (complete < group_topk) return;
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 g0 = blockIdx.x * 32u + warp * 8u;
    if (g0 >= complete) return;
    u32 slot = slots[m];
    u32 rg = lane >> 2u;
    u32 col = (lane & 3u) << 1u;
    u64 qbase = u64(m) * 16ull * 128ull;
    u32 qr[8][4];
    #pragma unroll
    for (u32 ks = 0u; ks < 8u; ks++) {
        u32 k0 = ks * 16u + col;
        u32 k8 = k0 + 8u;
        u64 r0 = qbase + u64(rg) * 128ull;
        u64 r8 = qbase + u64(rg + 8u) * 128ull;
        qr[ks][0] = attn_pack2<true>(gi_load_f(q, r0 + k0, q_bf16), gi_load_f(q, r0 + k0 + 1u, q_bf16));
        qr[ks][1] = attn_pack2<true>(gi_load_f(q, r8 + k0, q_bf16), gi_load_f(q, r8 + k0 + 1u, q_bf16));
        qr[ks][2] = attn_pack2<true>(gi_load_f(q, r0 + k8, q_bf16), gi_load_f(q, r0 + k8 + 1u, q_bf16));
        qr[ks][3] = attn_pack2<true>(gi_load_f(q, r8 + k8, q_bf16), gi_load_f(q, r8 + k8 + 1u, q_bf16));
    }
    u32 gr = g0 + rg;
    const u16* gptr = nullptr;
    if (gr < complete) {
        u64 off = kv_row_at(page_table, slot, gr * ratio, ctx_param, page_shift) * 32ull;
        gptr = static_cast<const u16*>(grp) + off;
    }
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (u32 ks = 0u; ks < 8u; ks++) {
        u32 b[2] = {0u, 0u};
        if (gptr != nullptr) {
            u32 k0 = ks * 16u + col;
            b[0] = *reinterpret_cast<const u32*>(gptr + k0);
            b[1] = *reinterpret_cast<const u32*>(gptr + k0 + 8u);
        }
        attn_mma<true>(d, qr[ks], b);
    }
    float w0 = gi_load_f(hw, u64(m) * 16ull + rg, hw_bf16);
    float w8 = gi_load_f(hw, u64(m) * 16ull + rg + 8u, hw_bf16);
    float p0 = fmaxf(d[0], 0.0f) * w0 + fmaxf(d[2], 0.0f) * w8;
    float p1 = fmaxf(d[1], 0.0f) * w0 + fmaxf(d[3], 0.0f) * w8;
    for (u32 off = 4u; off < 32u; off <<= 1u) {
        p0 += __shfl_xor_sync(0xFFFFFFFFu, p0, off);
        p1 += __shfl_xor_sync(0xFFFFFFFFu, p1, off);
    }
    if (rg == 0u) {
        u32 c0 = col;
        u32 c1 = col + 1u;
        if (g0 + c0 < complete) scores[u64(lm) * max_groups + g0 + c0] = p0;
        if (g0 + c1 < complete) scores[u64(lm) * max_groups + g0 + c1] = p1;
    }
}

static __device__ __forceinline__ void gi_score_gen_body(
    const void* q, const void* hw, const void* grp,
    const u32* slots, const u32* positions, float* scores,
    const u32* page_table, u32 m0, u32 nm, u32 max_groups,
    u32 ratio, u32 heads, u32 dim, u32 group_topk, u32 ctx_param, u32 page_shift,
    u32 q_bf16, u32 hw_bf16, u32 g_bf16) {
    u32 lm = blockIdx.y;
    if (lm >= nm) return;
    u32 m = m0 + lm;
    u32 cur_g = positions[m] / ratio;
    u32 complete = (cur_g < max_groups) ? cur_g : max_groups;
    if (complete < group_topk) return;
    u32 g = blockIdx.x * 128u + threadIdx.x;
    if (g >= complete) return;
    u32 slot = slots[m];
    u32 row_w = dim / ratio;
    u64 goff = kv_row_at(page_table, slot, g * ratio, ctx_param, page_shift) * u64(row_w);
    u64 qbase = u64(m) * u64(heads) * u64(dim);
    u64 hwbase = u64(m) * u64(heads);
    float total = 0.0f;
    for (u32 h = 0u; h < heads; h++) {
        u64 qh = qbase + u64(h) * u64(dim);
        float dot = 0.0f;
        for (u32 d = 0u; d < dim; d++) {
            dot += gi_load_f(q, qh + d, q_bf16) * gi_load_f(grp, goff + d, g_bf16);
        }
        if (dot > 0.0f) total += gi_load_f(hw, hwbase + h, hw_bf16) * dot;
    }
    scores[u64(lm) * max_groups + g] = total;
}

static __device__ __forceinline__ void gi_topk_body(
    const float* scores, const u32* positions, u32* out,
    u32 m0, u32 nm, u32 max_groups, u32 ratio, u32 group_topk, u32 cand_topk) {
    u32 lm = blockIdx.x;
    if (lm >= nm) return;
    u32 m = m0 + lm;
    u32 tid = threadIdx.x;
    u32 cur_g = positions[m] / ratio;
    u32 complete = (cur_g < max_groups) ? cur_g : max_groups;
    u32* dst = out + u64(m) * u64(cand_topk);
    for (u32 i = tid; i < cand_topk; i += 256u) dst[i] = 0xFFFFFFFFu;
    prim::block_sync();
    if (complete < group_topk) {
        u32 total_g = complete + 1u;
        for (u32 i = tid; i < total_g; i += 256u) {
            u32 g = (i < complete) ? i : cur_g;
            u32 base = i * ratio;
            for (u32 sub = 0u; sub < ratio; sub++) {
                if (base + sub < cand_topk) dst[base + sub] = g * ratio + sub;
            }
        }
        return;
    }
    u32 take = (group_topk > 1u) ? (group_topk - 1u) : 0u;
    const float* sc = scores + u64(lm) * u64(max_groups);
    __shared__ u32 hist[256];
    __shared__ u32 s_prefix;
    __shared__ u32 s_rem;
    __shared__ u32 s_scan[8];
    if (tid == 0u) {
        s_prefix = 0u;
        s_rem = take;
    }
    prim::block_sync();
    for (u32 pass = 0u; pass < 4u; pass++) {
        u32 shift = 24u - pass * 8u;
        u32 mask = (pass == 0u) ? 0u : (~0u << (shift + 8u));
        hist[tid] = 0u;
        prim::block_sync();
        u32 pref = s_prefix;
        for (u32 g = tid; g < complete; g += 256u) {
            u32 k = gi_f32_order(sc[g]);
            if ((k & mask) == pref) atomicAdd(&hist[(k >> shift) & 0xFFu], 1u);
        }
        prim::block_sync();
        if (tid == 0u) {
            u32 rem = s_rem;
            for (int b = 255; b >= 0; b--) {
                u32 c = hist[b];
                if (rem <= c) {
                    s_prefix = pref | (u32(b) << shift);
                    s_rem = rem;
                    break;
                }
                rem -= c;
            }
        }
        prim::block_sync();
    }
    u32 thr = s_prefix;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 cnt = 0u;
    for (u32 g0 = 0u; g0 < complete; g0 += 256u) {
        u32 g = g0 + tid;
        u32 hit = (g < complete && gi_f32_order(sc[g]) > thr) ? 1u : 0u;
        u32 bmask = __ballot_sync(0xFFFFFFFFu, hit != 0u);
        u32 w_off = __popc(bmask & ((1u << lane) - 1u));
        if (lane == 31u) s_scan[warp] = __popc(bmask);
        prim::block_sync();
        u32 w_base = 0u;
        for (u32 w = 0u; w < warp; w++) w_base += s_scan[w];
        u32 tile_tot = 0u;
        for (u32 w = 0u; w < 8u; w++) tile_tot += s_scan[w];
        if (hit != 0u) {
            u32 slot_i = cnt + w_base + w_off;
            if (slot_i < take) {
                u32 base = slot_i * ratio;
                for (u32 sub = 0u; sub < ratio; sub++) {
                    if (base + sub < cand_topk) dst[base + sub] = g * ratio + sub;
                }
            }
        }
        cnt += tile_tot;
        prim::block_sync();
    }
    if (tid == 0u) {
        for (u32 g = 0u; g < complete && cnt < take; g++) {
            if (gi_f32_order(sc[g]) == thr) {
                u32 base = cnt * ratio;
                for (u32 sub = 0u; sub < ratio; sub++) {
                    if (base + sub < cand_topk) dst[base + sub] = g * ratio + sub;
                }
                cnt++;
            }
        }
        u32 base = cnt * ratio;
        for (u32 sub = 0u; sub < ratio; sub++) {
            if (base + sub < cand_topk) dst[base + sub] = cur_g * ratio + sub;
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void tessera_group_batch(
    const void* q, const void* hw, const void* grp,
    const u32* slots, const u32* positions, float* scores, u32* out,
    const u32* page_table, u32 mode, u32 m0, u32 nm, u32 max_groups,
    u32 ratio, u32 heads, u32 dim, u32 group_topk, u32 cand_topk,
    u32 ctx_param, u32 page_shift, u32 q_bf16, u32 hw_bf16, u32 g_bf16) {
    if (mode == 0u) {
        gi_score_tc_body(
            q, hw, grp, slots, positions, scores, page_table,
            m0, nm, max_groups, ratio, group_topk, ctx_param, page_shift, q_bf16, hw_bf16);
    } else if (mode == 1u) {
        gi_score_gen_body(
            q, hw, grp, slots, positions, scores, page_table,
            m0, nm, max_groups, ratio, heads, dim, group_topk, ctx_param, page_shift,
            q_bf16, hw_bf16, g_bf16);
    } else {
        gi_topk_body(scores, positions, out, m0, nm, max_groups, ratio, group_topk, cand_topk);
    }
}

#endif
