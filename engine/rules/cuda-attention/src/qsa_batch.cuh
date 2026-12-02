#if defined(TESSERA_CUDA)

#define QSA_BATCH_THREADS 256

constexpr u32 QSA_SKIP = 0xFFFFFFFFu;
constexpr u32 QSA_MAX_TOPK = 2048u;

static __device__ __forceinline__ u32 qsa_f32_order(float v) {
    u32 b = __float_as_uint(v);
    u32 mag = b & 0x7FFFFFFFu;
    bool valid = (mag <= 0x7F800000u) && (b != 0xFF800000u);
    u32 ord = (mag == 0u) ? 0x80000000u : ((b & 0x80000000u) ? ~b : (b ^ 0x80000000u));
    return valid ? ord : 0u;
}

static __device__ __forceinline__ u32 qsa_next_pow2(u32 n) {
    if (n <= 1u) return 1u;
    u32 p = 1u;
    while (p < n) p <<= 1u;
    return p;
}

struct alignas(16) qsa_topk_smem {
    u32 hist[256];
    u32 scan[8];
    u32 keys[QSA_MAX_TOPK];
    u32 idxs[QSA_MAX_TOPK];
    u32 prefix;
    u32 rem;
    u32 total_fin;
};

template <u32 ROWS>
static __device__ __forceinline__ bool qsa_init_rows(
    const u32* slots, const u32* positions, u32 m0, u32 r0, u32 nr, u32 seqs,
    u32 queries, u32 max_blocks, u32 compress, u32 block_topk, u32 ragged,
    u32 b0, u32* s_slot, u32* s_comp, u32& s_max_comp, u32& s_same_slot, u32& s_rem_mask) {
    u32 tid = threadIdx.x;
    if (tid < ROWS) {
        u32 sl = 0u;
        u32 cp = 0u;
        if (tid < nr) {
            u32 m = m0 + r0 + tid;
            sl = (ragged != 0u) ? slots[m] : (m / queries);
            u32 pos = (ragged != 0u) ? positions[m] : (m % queries);
            if (sl < seqs) {
                cp = (pos == 0xFFFFFFFFu) ? max_blocks : ((pos + 1u) / compress);
                if (cp > max_blocks) cp = max_blocks;
            } else {
                sl = 0u;
                cp = 0u;
            }
        }
        s_slot[tid] = sl;
        s_comp[tid] = cp;
        u32 mask = (ROWS == 32u) ? 0xFFFFFFFFu : ((1u << ROWS) - 1u);
        u32 sl0 = __shfl_sync(mask, sl, 0u);
        u32 same = (tid < nr) ? ((sl == sl0) ? 1u : 0u) : 1u;
        u32 mc = cp;
        for (u32 off = ROWS >> 1u; off > 0u; off >>= 1u) {
            u32 oc = __shfl_xor_sync(mask, mc, off);
            if (oc > mc) mc = oc;
            same &= __shfl_xor_sync(mask, same, off);
        }
        if (tid == 0u) {
            s_max_comp = mc;
            s_same_slot = same;
            s_rem_mask = (nr == 32u) ? 0xFFFFFFFFu : ((1u << nr) - 1u);
        }
    }
    prim::block_sync();
    return (s_max_comp > block_topk) && (b0 < s_max_comp);
}

static __device__ __forceinline__ void qsa_fill_kptrs(
    const void* bk, const void* bk_host, const u32* page_table, u32 cur_slot,
    u32 b0, u32 max_comp, u32 max_blocks, u32 dim, u32 compress, u32 bk_bf16,
    u32 cached, u32 ctx_param, u32 page_shift, const void** k_ptr) {
    u32 tid = threadIdx.x;
    if (tid < 64u) {
        u32 b = b0 + tid;
        const void* p = nullptr;
        if (b < max_comp) {
            u64 eb = (bk_bf16 != 0u) ? 2ull : 4ull;
            if (cached != 0u) {
                bool is_host = false;
                u64 r = kv_row_tier(page_table, cur_slot, b * compress, ctx_param, page_shift, is_host);
                const u8* base = static_cast<const u8*>(is_host ? bk_host : bk);
                p = base + r * u64(dim / compress) * eb;
            } else {
                const u8* base = static_cast<const u8*>(bk);
                p = base + (u64(cur_slot) * u64(max_blocks) + u64(b)) * u64(dim) * eb;
            }
        }
        k_ptr[tid] = p;
    }
    prim::block_sync();
}

static __device__ __forceinline__ bool qsa_next_slot(
    const u32* slot, const u32* comp, u32 nr, u32 max_comp, u32 same_slot,
    u32& rem_mask, u32& cur_slot, u32& cur_max) {
    if (threadIdx.x == 0u) {
        u32 rm = rem_mask;
        if (rm == 0u) {
            cur_slot = 0xFFFFFFFFu;
        } else {
            u32 lead = __ffs(rm) - 1u;
            u32 cs = slot[lead];
            cur_slot = cs;
            if (same_slot != 0u) {
                rem_mask = 0u;
                cur_max = max_comp;
            } else {
                u32 cm = 0u;
                for (u32 i = lead; i < nr; i++) {
                    if (slot[i] == cs) {
                        rm &= ~(1u << i);
                        if (comp[i] > cm) cm = comp[i];
                    }
                }
                rem_mask = rm;
                cur_max = cm;
            }
        }
    }
    prim::block_sync();
    return cur_slot != 0xFFFFFFFFu;
}

static __device__ __forceinline__ bool qsa_better(u32 k0, u32 i0, u32 k1, u32 i1) {
    return (k0 > k1) || ((k0 == k1) && (i0 < i1));
}

template <bool EQ>
static __device__ __forceinline__ u32 qsa_gather_pass(
    const float* sc, u32 complete, u32 thr, u32 block_topk, u32 cnt,
    u32 tid, u32 warp, u32 lane, qsa_topk_smem& sm) {
    for (u32 g0 = 0u; g0 < complete && (!EQ || cnt < block_topk); g0 += 256u) {
        u32 g = g0 + tid;
        u32 k = (g < complete) ? qsa_f32_order(sc[g]) : 0u;
        u32 hit = EQ ? ((k != 0u && k == thr) ? 1u : 0u) : ((k > thr) ? 1u : 0u);
        u32 bmask = __ballot_sync(0xFFFFFFFFu, hit != 0u);
        u32 w_off = __popc(bmask & ((1u << lane) - 1u));
        if (lane == 31u) sm.scan[warp] = __popc(bmask);
        prim::block_sync();
        u32 w_base = 0u;
        for (u32 w = 0u; w < warp; w++) w_base += sm.scan[w];
        u32 tile_tot = 0u;
        for (u32 w = 0u; w < 8u; w++) tile_tot += sm.scan[w];
        if (hit != 0u) {
            u32 slot_i = cnt + w_base + w_off;
            if (slot_i < block_topk) {
                sm.keys[slot_i] = k;
                sm.idxs[slot_i] = g;
            }
        }
        cnt += tile_tot;
        prim::block_sync();
    }
    return cnt;
}

static __device__ __forceinline__ void qsa_topk_expand_body(
    const float* scores, const u32* positions, u32* out,
    u32 m0, u32 nm, u32 live_rows, u32 queries, u32 max_blocks, u32 picks,
    u32 block_topk, u32 compress, u32 ragged, qsa_topk_smem& sm) {
    u32 lm = blockIdx.x;
    if (lm >= nm || m0 + lm >= live_rows) return;
    u32 m = m0 + lm;
    u32 tid = threadIdx.x;
    u32 pos = (ragged != 0u) ? positions[m] : (m % queries);
    u32 complete = (pos == 0xFFFFFFFFu) ? max_blocks : ((pos + 1u) / compress);
    if (complete > max_blocks) complete = max_blocks;
    u32* dst = out + u64(m) * u64(picks);
    if (complete <= block_topk) {
        for (u32 i = tid; i < picks; i += 256u) {
            dst[i] = (i <= pos) ? i : QSA_SKIP;
        }
        return;
    }
    const float* sc = scores + u64(lm) * u64(max_blocks);
    if (tid == 0u) {
        sm.prefix = 0u;
        sm.rem = block_topk;
        sm.total_fin = 0u;
    }
    prim::block_sync();
    for (u32 pass = 0u; pass < 4u; pass++) {
        u32 shift = 24u - pass * 8u;
        u32 mask = (pass == 0u) ? 0u : (~0u << (shift + 8u));
        sm.hist[tid] = 0u;
        prim::block_sync();
        u32 pref = sm.prefix;
        for (u32 g = tid; g < complete; g += 256u) {
            u32 k = qsa_f32_order(sc[g]);
            if (k != 0u && (k & mask) == pref) atomicAdd(&sm.hist[(k >> shift) & 0xFFu], 1u);
        }
        prim::block_sync();
        if (tid == 0u) {
            if (pass == 0u) {
                u32 tot = 0u;
                for (u32 b = 0u; b < 256u; b++) tot += sm.hist[b];
                sm.total_fin = tot;
            }
            if (sm.total_fin >= block_topk) {
                u32 rem = sm.rem;
                for (int b = 255; b >= 0; b--) {
                    u32 c = sm.hist[b];
                    if (rem <= c) {
                        sm.prefix = pref | (u32(b) << shift);
                        sm.rem = rem;
                        break;
                    }
                    rem -= c;
                }
            }
        }
        prim::block_sync();
        if (sm.total_fin < block_topk) break;
    }
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 thr = (sm.total_fin >= block_topk) ? sm.prefix : 0u;
    u32 cnt = qsa_gather_pass<false>(sc, complete, thr, block_topk, 0u, tid, warp, lane, sm);
    if (sm.total_fin >= block_topk && cnt < block_topk) {
        cnt = qsa_gather_pass<true>(sc, complete, thr, block_topk, cnt, tid, warp, lane, sm);
    }
    if (cnt > block_topk) cnt = block_topk;
    u32 cap = qsa_next_pow2(block_topk);
    for (u32 i = tid; i < cap; i += 256u) {
        if (i >= cnt) {
            sm.keys[i] = 0u;
            sm.idxs[i] = (i < block_topk) ? max_blocks : QSA_SKIP;
        }
    }
    prim::block_sync();
    u32 half = cap >> 1u;
    for (u32 k_stage = 2u; k_stage <= cap; k_stage <<= 1u) {
        for (u32 j_step = k_stage >> 1u; j_step > 0u; j_step >>= 1u) {
            for (u32 p = tid; p < half; p += 256u) {
                u32 grp = p / j_step;
                u32 rem = p - grp * j_step;
                u32 i = grp * (j_step << 1u) + rem;
                u32 ixj = i + j_step;
                u32 ki = sm.keys[i], ii = sm.idxs[i];
                u32 kj = sm.keys[ixj], ij = sm.idxs[ixj];
                bool asc = (i & k_stage) == 0u;
                bool swap = asc ? qsa_better(kj, ij, ki, ii) : qsa_better(ki, ii, kj, ij);
                if (swap) {
                    sm.keys[i] = kj;
                    sm.idxs[i] = ij;
                    sm.keys[ixj] = ki;
                    sm.idxs[ixj] = ii;
                }
            }
            prim::block_sync();
        }
    }
    u32 block_tokens = block_topk * compress;
    u32 tail_len = (pos == 0xFFFFFFFFu) ? 0u : ((pos + 1u) % compress);
    for (u32 i = tid; i < picks; i += QSA_BATCH_THREADS) {
        if (i < block_tokens) {
            u32 b = sm.idxs[i / compress];
            dst[i] = b * compress + (i % compress);
        } else if (i < block_tokens + tail_len) {
            dst[i] = complete * compress + (i - block_tokens);
        } else {
            dst[i] = QSA_SKIP;
        }
    }
}

#define QSA_BATCH_ENTRY(NAME, BOUNDS, SMEM_T, SCORE_FN)                                           \
extern "C" __global__ __launch_bounds__ BOUNDS void NAME(                                         \
    const void* q, const void* bk, float* scores_buf, const u32* slots,                           \
    const u32* positions, u32* out, const u32* page_table, const void* bk_host,                   \
    u32 mode, u32 m0, u32 nm, u32 live_rows, u32 seqs, u32 queries, u32 max_blocks,               \
    u32 heads, u32 dim, u32 picks, u32 block_topk, u32 compress, u32 ragged,                      \
    u32 q_bf16, u32 bk_bf16, u32 cached, u32 ctx_param, u32 page_shift, u64 score_off) {          \
    __shared__ SMEM_T sm;                                                                         \
    float* scores = scores_buf + score_off;                                                       \
    if (mode == 0u) {                                                                             \
        SCORE_FN(                                                                                 \
            q, bk, slots, positions, scores, page_table, bk_host, m0, nm, live_rows, seqs,        \
            queries, max_blocks, heads, dim, compress, block_topk, ragged, q_bf16, bk_bf16,       \
            cached, ctx_param, page_shift, sm.sc);                                                \
    } else {                                                                                      \
        qsa_topk_expand_body(                                                                     \
            scores, positions, out, m0, nm, live_rows, queries, max_blocks, picks, block_topk,    \
            compress, ragged, sm.tk);                                                             \
    }                                                                                             \
}

#endif
