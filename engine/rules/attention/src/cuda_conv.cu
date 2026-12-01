// Vectorized CUDA ragged causal convolution span kernels.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_CUDA)

#ifndef CC_SPAN_WARPS
#define CC_SPAN_WARPS 2
#endif
#ifndef CC_SPAN_RTILE
#define CC_SPAN_RTILE 16
#endif
#ifndef CC_SPAN_BLK
#define CC_SPAN_BLK 8
#endif
#ifndef CC_ROWS_BLK
#define CC_ROWS_BLK 8
#endif
#ifndef CC_SPAN_CUSTOM
#define CC_SPAN_CUSTOM 0
#endif

#define CC_CAT_INNER(a, b, c) a##_w##b##_r##c
#define CC_CAT(a, b, c) CC_CAT_INNER(a, b, c)
#if CC_SPAN_CUSTOM
#define CC_SPAN_NAME(base) CC_CAT(base, CC_SPAN_WARPS, CC_SPAN_RTILE)
#else
#define CC_SPAN_NAME(base) base
#endif

namespace {

constexpr u32 CC_THREADS = u32(CC_SPAN_WARPS) * 32u;
constexpr u32 CC_ROWS_THREADS = 32u;
constexpr u32 CC_ROWS_MAX = 64u;
constexpr u32 CC_RTILE = u32(CC_SPAN_RTILE);
constexpr u32 CC_MAX_HIST = 16u;
static_assert(CC_THREADS * u32(CC_SPAN_BLK) <= 1024u, "conv_span exceeds SM thread cap");

TESSERA_FN float4 cc_f4_zero() {
    return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
}

TESSERA_FN float4 cc_ld_f4(const float* p) {
    return *reinterpret_cast<const float4*>(p);
}

TESSERA_FN void cc_st_f4(float* p, float4 v) {
    *reinterpret_cast<float4*>(p) = v;
}

template <bool W_BF16>
TESSERA_FN float cc_ld_w(const u8* w, u64 off) {
    if constexpr (W_BF16) {
        return prim::from_bf16(reinterpret_cast<const u16*>(w)[off]);
    }
    return reinterpret_cast<const float*>(w)[off];
}

// Loads 4 channels x 4 taps transposed into tap-major float4s.
template <bool W_BF16>
TESSERA_FN void cc_ld_w4(const u8* w, u64 c_off, float4& w0, float4& w1, float4& w2, float4& w3) {
    if constexpr (W_BF16) {
        const u32* p = reinterpret_cast<const u32*>(w + (c_off << 3u));
        uint4 a = *reinterpret_cast<const uint4*>(p);
        uint4 b = *reinterpret_cast<const uint4*>(p + 4u);
        auto lo = [](u32 u) { return __uint_as_float(u << 16u); };
        auto hi = [](u32 u) { return __uint_as_float(u & 0xffff0000u); };
        w0 = make_float4(lo(a.x), lo(a.z), lo(b.x), lo(b.z));
        w1 = make_float4(hi(a.x), hi(a.z), hi(b.x), hi(b.z));
        w2 = make_float4(lo(a.y), lo(a.w), lo(b.y), lo(b.w));
        w3 = make_float4(hi(a.y), hi(a.w), hi(b.y), hi(b.w));
    } else {
        const float* p = reinterpret_cast<const float*>(w) + (c_off << 2u);
        float4 r0 = cc_ld_f4(p);
        float4 r1 = cc_ld_f4(p + 4u);
        float4 r2 = cc_ld_f4(p + 8u);
        float4 r3 = cc_ld_f4(p + 12u);
        w0 = make_float4(r0.x, r1.x, r2.x, r3.x);
        w1 = make_float4(r0.y, r1.y, r2.y, r3.y);
        w2 = make_float4(r0.z, r1.z, r2.z, r3.z);
        w3 = make_float4(r0.w, r1.w, r2.w, r3.w);
    }
}

TESSERA_FN float4 cc_fma4(float4 a, float4 b, float4 c) {
    return make_float4(
        fmaf(a.x, b.x, c.x), fmaf(a.y, b.y, c.y), fmaf(a.z, b.z, c.z), fmaf(a.w, b.w, c.w));
}

TESSERA_FN float4 cc_post4_cur(
    float4 sum, float4 xv, const float* __restrict__ res, u64 row_off, float scale, u32 post) {
    if (post == 0u) return sum;
    sum = make_float4(
        (xv.x + sum.x) * scale,
        (xv.y + sum.y) * scale,
        (xv.z + sum.z) * scale,
        (xv.w + sum.w) * scale);
    if (post == 2u) {
        float4 rv = cc_ld_f4(res + row_off);
        sum = make_float4(sum.x + rv.x, sum.y + rv.y, sum.z + rv.z, sum.w + rv.w);
    }
    return sum;
}

TESSERA_FN float4 cc_post4(
    float4 sum, const float* __restrict__ x, const float* __restrict__ res, u64 row_off,
    float scale, u32 post) {
    if (post == 0u) return sum;
    return cc_post4_cur(sum, cc_ld_f4(x + row_off), res, row_off, scale, post);
}

// Resolves lag sources for one row into shared memory.
TESSERA_FN void cc_resolve_row(
    const u32* slots,
    const u32* positions,
    u32 r,
    u32 hist_len,
    int lag[CC_MAX_HIST + 1u],
    u32& taps_row,
    u32& out_slot) {
    u32 s = slots[r];
    out_slot = s;
    for (u32 l = 0u; l <= hist_len; l++) {
        lag[l] = -1;
    }
    u32 m = 0u;
    u32 have = 0u;
    u32 cand = 0u;
    u32 cpos = 0u;
    u32 fresh = 0u;
    taps_row = r;
    for (u32 back = 0u; back <= r; back++) {
        u32 i = r - back;
        if (slots[i] == s) {
            u32 p = positions[i];
            if (!have) {
                have = 1u;
                cand = i;
                cpos = p;
            } else if (p == cpos) {
                cand = i;
            } else {
                lag[m] = int(cand);
                if (m == 0u) taps_row = cand;
                if (cpos == 0u || m == hist_len) {
                    fresh = 1u;
                    have = 0u;
                    break;
                }
                m++;
                cand = i;
                cpos = p;
            }
        }
    }
    if (have) {
        lag[m] = int(cand);
        if (m == 0u) taps_row = cand;
        if (cpos == 0u || m == hist_len) fresh = 1u;
    }
    if (!fresh) {
        for (u32 l = m + 1u; l <= hist_len; l++) {
            lag[l] = -2 - int(hist_len + m - l);
        }
    }
}

// Updates per-slot kept history after output phase finishes.
TESSERA_FN void cc_state_body(
    const float* x,
    const u32* slots,
    const u32* positions,
    const float* state,
    float* keep,
    u32 rows,
    u32 seqs,
    u32 width,
    u32 hist_len,
    int sm_st[CC_MAX_HIST + 1u],
    u32 sm_mask[CC_SPAN_WARPS],
    u32& sm_done,
    u32& sm_have) {
    u32 c_blocks = (width + (CC_THREADS << 2u) - 1u) / (CC_THREADS << 2u);
    u32 cb = blockIdx.x % c_blocks;
    u32 s = blockIdx.x / c_blocks;
    if (s >= seqs) return;

    u32 tid = threadIdx.x;
    u32 c = (cb * CC_THREADS + tid) << 2u;
    u64 base = (u64(s) * hist_len) * width + c;

    // Fast path for contiguous tail ending on this slot.
    bool fast_ok = false;
    if (rows > hist_len && slots[rows - 1u] == s) {
        u32 p_last = positions[rows - 1u];
        if (p_last >= hist_len) {
            fast_ok = true;
            if (tid <= hist_len) {
                u32 idx = rows - 1u - tid;
                fast_ok = (slots[idx] == s) && (positions[idx] == p_last - tid);
            }
        }
    }
    if (__syncthreads_and(fast_ok)) {
        if (c < width) {
            for (u32 k = 0u; k < hist_len; k++) {
                cc_st_f4(keep + base + u64(k) * width, cc_ld_f4(x + u64(rows - hist_len + k) * width + c));
            }
        }
        return;
    }

    // Vectorized early exit when slot never appears in batch.
    bool hit = false;
    if ((reinterpret_cast<u64>(slots) & 15ull) == 0ull) {
        u32 vec_n = rows & ~3u;
        for (u32 i = tid << 2u; i < vec_n; i += CC_THREADS << 2u) {
            uint4 sv = *reinterpret_cast<const uint4*>(slots + i);
            if (sv.x == s || sv.y == s || sv.z == s || sv.w == s) hit = true;
        }
        if (vec_n + tid < rows && slots[vec_n + tid] == s) hit = true;
    } else {
        for (u32 i = tid; i < rows; i += CC_THREADS) {
            if (slots[i] == s) hit = true;
        }
    }
    if (!__syncthreads_or(hit)) return;

    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 m = 1u;
    u32 have = 0u;
    u32 cand = 0u;
    u32 cpos = 0u;
    u32 fresh = 0u;
    if (tid == 0u) {
        for (u32 l = 0u; l <= hist_len; l++) {
            sm_st[l] = -1;
        }
        sm_done = 0u;
    }
    prim::block_sync();

    for (u32 rem = rows; rem > 0u;) {
        u32 chunk = (rem >= CC_THREADS) ? CC_THREADS : rem;
        u32 b_row = rem - chunk;
        rem = b_row;
        bool match = (tid < chunk) && (slots[b_row + tid] == s);
        u32 mask = __ballot_sync(0xFFFFFFFFu, match);
        if (lane == 0u) sm_mask[warp] = mask;
        prim::block_sync();
        if (tid == 0u) {
            u32 any = 0u;
            for (u32 w = 0u; w < CC_SPAN_WARPS; w++) any |= sm_mask[w];
            if (any != 0u) {
                for (int w = int(CC_SPAN_WARPS) - 1; w >= 0 && !fresh; w--) {
                    u32 wm = sm_mask[w];
                    while (wm != 0u) {
                        u32 bit = 31u - u32(__clz(wm));
                        wm &= ~(1u << bit);
                        u32 i = b_row + (u32(w) << 5u) + bit;
                        u32 p = positions[i];
                        if (!have) {
                            have = 1u;
                            cand = i;
                            cpos = p;
                        } else if (p == cpos) {
                            cand = i;
                        } else {
                            sm_st[m] = int(cand);
                            if (cpos == 0u || m == hist_len) {
                                fresh = 1u;
                                have = 0u;
                                break;
                            }
                            m++;
                            cand = i;
                            cpos = p;
                        }
                    }
                }
                if (fresh) sm_done = 1u;
            }
        }
        prim::block_sync();
        if (sm_done != 0u) break;
    }

    if (tid == 0u) {
        if (have) {
            sm_st[m] = int(cand);
            if (cpos == 0u || m == hist_len) fresh = 1u;
        }
        u32 touched = (have != 0u || m > 1u || fresh != 0u) ? 1u : 0u;
        if (touched && !fresh) {
            for (u32 l = m + 1u; l <= hist_len; l++) {
                sm_st[l] = -2 - int(hist_len + m - l);
            }
        }
        sm_have = touched;
    }
    prim::block_sync();

    if (!sm_have || c >= width) return;

    for (u32 k = 0u; k < hist_len; k++) {
        int idx = sm_st[hist_len - k];
        float4 v;
        if (idx >= 0) {
            v = cc_ld_f4(x + u64(idx) * width + c);
        } else if (idx <= -2) {
            v = cc_ld_f4(state + base + u64(-2 - idx) * width);
        } else {
            v = cc_f4_zero();
        }
        cc_st_f4(keep + base + u64(k) * width, v);
    }
}

template <bool W_BF16, bool DYNAMIC>
TESSERA_FN void cc_span_body(
    const float* x,
    const u8* w,
    const u32* slots,
    const u32* positions,
    const float* res,
    const float* state,
    float* out,
    float* keep,
    float scale,
    u32 rows,
    u32 seqs,
    u32 width,
    u32 taps,
    u32 dilation,
    u32 post,
    u32 phase) {
    __shared__ int sm_lag[CC_RTILE][CC_MAX_HIST + 1u];
    __shared__ u32 sm_trow[CC_RTILE];
    __shared__ u32 sm_slot[CC_RTILE];
    __shared__ u32 sm_mask[CC_SPAN_WARPS];
    __shared__ u32 sm_flag;

    u32 hist_len = (taps - 1u) * dilation;
    if (phase != 0u) {
        cc_state_body(x, slots, positions, state, keep, rows, seqs, width, hist_len,
                      sm_lag[0], sm_mask, sm_slot[0], sm_flag);
        return;
    }

    u32 c_blocks = (width + (CC_THREADS << 2u) - 1u) / (CC_THREADS << 2u);
    u32 cb = blockIdx.x % c_blocks;
    u32 rb = blockIdx.x / c_blocks;
    u32 r0 = rb * CC_RTILE;
    if (r0 >= rows) return;
    u32 rn = (rows - r0 < CC_RTILE) ? (rows - r0) : CC_RTILE;
    u32 tid = threadIdx.x;
    u32 c = (cb * CC_THREADS + tid) << 2u;

    bool ok = false;
    if (r0 >= hist_len) {
        u32 p0 = positions[r0];
        u32 s0 = slots[r0];
        if (p0 >= hist_len && s0 < seqs) {
            u32 base_r = r0 - hist_len;
            u32 base_p = p0 - hist_len;
            ok = true;
            for (u32 i = tid; i < rn + hist_len; i += CC_THREADS) {
                if (slots[base_r + i] != s0 || positions[base_r + i] != base_p + i) {
                    ok = false;
                }
            }
            if (tid == 0u && base_r > 0u) {
                ok = ok && (slots[base_r - 1u] == s0) && (positions[base_r - 1u] != base_p);
            }
        }
    }
    bool contig = (__syncthreads_and(ok) != 0);
    if (!contig) {
        for (u32 i = tid; i < rn; i += CC_THREADS) {
            cc_resolve_row(
                slots, positions, r0 + i, hist_len, sm_lag[i], sm_trow[i], sm_slot[i]);
        }
        prim::block_sync();
    }

    if (c >= width) return;

    if (contig && taps == 4u && dilation == 1u) {
        float4 w0, w1, w2, w3;
        if constexpr (!DYNAMIC) {
            cc_ld_w4<W_BF16>(w, u64(c), w0, w1, w2, w3);
        }
        float4 h0 = cc_ld_f4(x + u64(r0 - 3u) * width + c);
        float4 h1 = cc_ld_f4(x + u64(r0 - 2u) * width + c);
        float4 h2 = cc_ld_f4(x + u64(r0 - 1u) * width + c);
        for (u32 rt = 0u; rt < rn; rt++) {
            u64 row_off = u64(r0 + rt) * width + c;
            float4 cur = cc_ld_f4(x + row_off);
            if constexpr (DYNAMIC) {
                cc_ld_w4<W_BF16>(w, row_off, w0, w1, w2, w3);
            }
            float4 sum = cc_fma4(h0, w0, cc_f4_zero());
            sum = cc_fma4(h1, w1, sum);
            sum = cc_fma4(h2, w2, sum);
            sum = cc_fma4(cur, w3, sum);
            if (post != 0u) {
                sum = make_float4(
                    (cur.x + sum.x) * scale,
                    (cur.y + sum.y) * scale,
                    (cur.z + sum.z) * scale,
                    (cur.w + sum.w) * scale);
                if (post == 2u) {
                    float4 rv = cc_ld_f4(res + row_off);
                    sum = make_float4(sum.x + rv.x, sum.y + rv.y, sum.z + rv.z, sum.w + rv.w);
                }
            }
            cc_st_f4(out + row_off, sum);
            h0 = h1;
            h1 = h2;
            h2 = cur;
        }
        return;
    }

    for (u32 rt = 0u; rt < rn; rt++) {
        u32 r = r0 + rt;
        u64 row_off = u64(r) * width + c;
        u64 wc_base = DYNAMIC ? (u64(contig ? r : sm_trow[rt]) * width + c) : u64(c);
        u32 s = contig ? 0u : sm_slot[rt];
        float4 sum = cc_f4_zero();
        for (u32 j = 0u; j < taps; j++) {
            u32 l = (taps - 1u - j) * dilation;
            float4 xv;
            if (contig) {
                xv = cc_ld_f4(x + u64(r - l) * width + c);
            } else {
                int idx = sm_lag[rt][l];
                if (idx >= 0) {
                    xv = cc_ld_f4(x + u64(idx) * width + c);
                } else if (idx <= -2 && s < seqs) {
                    u32 st_k = u32(-2 - idx);
                    xv = cc_ld_f4(state + (u64(s) * hist_len + st_k) * width + c);
                } else {
                    xv = cc_f4_zero();
                }
            }
            float4 wv = make_float4(
                cc_ld_w<W_BF16>(w, (wc_base + 0u) * taps + j),
                cc_ld_w<W_BF16>(w, (wc_base + 1u) * taps + j),
                cc_ld_w<W_BF16>(w, (wc_base + 2u) * taps + j),
                cc_ld_w<W_BF16>(w, (wc_base + 3u) * taps + j));
            sum = cc_fma4(xv, wv, sum);
        }
        cc_st_f4(out + row_off, cc_post4(sum, x, res, row_off, scale, post));
    }
}

TESSERA_FN float4 cc_ld_hist(
    int idx, const float* x, const float* state, u64 base, u32 width, u32 c) {
    if (idx >= 0) return cc_ld_f4(x + u64(idx) * width + c);
    if (idx <= -2) return cc_ld_f4(state + base + u64(-2 - idx) * width);
    return cc_f4_zero();
}

// Warp-parallel scan of matching slot rows (rows <= 64) into sm_row/sm_pos.
TESSERA_FN u32 cc_scan_slot_rows(
    const u32* __restrict__ slots,
    const u32* __restrict__ positions,
    u32 rows,
    u32 s,
    u32 tid,
    u32 sm_row[CC_ROWS_MAX],
    u32 sm_pos[CC_ROWS_MAX]) {
    bool h0 = (tid < rows) && (slots[tid] == s);
    u32 m0 = __ballot_sync(0xFFFFFFFFu, h0);
    bool h1 = false;
    u32 m1 = 0u;
    if (rows > 32u) {
        h1 = (tid + 32u < rows) && (slots[tid + 32u] == s);
        m1 = __ballot_sync(0xFFFFFFFFu, h1);
    }
    if ((m0 | m1) == 0u) return 0u;
    u32 p0 = h0 ? positions[tid] : 0u;
    u32 p1 = h1 ? positions[tid + 32u] : 0u;
    u32 c0 = __popc(m0);
    u32 n_hit = c0 + __popc(m1);
    u32 lane_mask = (1u << tid) - 1u;
    if (h0) {
        u32 idx = __popc(m0 & lane_mask);
        sm_row[idx] = tid;
        sm_pos[idx] = p0;
    }
    if (h1) {
        u32 idx = c0 + __popc(m1 & lane_mask);
        sm_row[idx] = tid + 32u;
        sm_pos[idx] = p1;
    }
    __syncwarp();
    return n_hit;
}

// Commit kept state from scanned rows.
TESSERA_FN void cc_commit_core(
    const float* __restrict__ x, const float* state, float* keep, u32 n_hit, u32 tid, u32 s,
    u32 c, u32 width, u32 hist_len, const u32* sm_row, const u32* sm_pos, int* sm_h) {
    if (tid == 0u) {
        for (u32 k = 0u; k < hist_len; k++) sm_h[k] = -1;
        u32 got = 0u;
        u32 cand = sm_row[n_hit - 1u];
        u32 cpos = sm_pos[n_hit - 1u];
        bool fresh = false;
        for (int i = int(n_hit) - 2; i >= 0; i--) {
            u32 p = sm_pos[i];
            if (p == cpos) {
                cand = sm_row[i];
            } else {
                sm_h[hist_len - 1u - got] = int(cand);
                got++;
                if (cpos == 0u || got == hist_len) {
                    fresh = true;
                    break;
                }
                cand = sm_row[i];
                cpos = p;
            }
        }
        if (!fresh) {
            sm_h[hist_len - 1u - got] = int(cand);
            got++;
            if (cpos == 0u || got == hist_len) fresh = true;
        }
        if (!fresh) {
            for (u32 k = 0u; k < hist_len - got; k++) {
                sm_h[k] = -2 - int(k + got);
            }
        }
    }
    __syncwarp();

    if (c >= width) return;
    u64 base = (u64(s) * hist_len) * width + c;
    if (hist_len == 3u) {
        float4 k0 = cc_ld_hist(sm_h[0], x, state, base, width, c);
        float4 k1 = cc_ld_hist(sm_h[1], x, state, base, width, c);
        float4 k2 = cc_ld_hist(sm_h[2], x, state, base, width, c);
        cc_st_f4(keep + base, k0);
        cc_st_f4(keep + base + width, k1);
        cc_st_f4(keep + base + 2ull * width, k2);
        return;
    }
    for (u32 k = 0u; k < hist_len; k++) {
        cc_st_f4(keep + base + u64(k) * width, cc_ld_hist(sm_h[k], x, state, base, width, c));
    }
}

// Single-warp vectorized per-slot commit for short batches (rows <= 64).
TESSERA_FN void cc_commit_body(
    const float* __restrict__ x, const u32* __restrict__ slots, const u32* __restrict__ positions,
    const float* state, float* keep, u32 rows, u32 seqs, u32 width, u32 hist_len) {
    u32 c_blocks = (width + 127u) >> 7u;
    u32 cb = blockIdx.x % c_blocks;
    u32 s = blockIdx.x / c_blocks;
    if (s >= seqs) return;

    __shared__ u32 sm_row[CC_ROWS_MAX];
    __shared__ u32 sm_pos[CC_ROWS_MAX];
    __shared__ int sm_h[CC_MAX_HIST];

    u32 tid = threadIdx.x;
    u32 n_hit = cc_scan_slot_rows(slots, positions, rows, s, tid, sm_row, sm_pos);
    if (n_hit == 0u) return;

    u32 c = (cb * CC_ROWS_THREADS + tid) << 2u;
    cc_commit_core(x, state, keep, n_hit, tid, s, c, width, hist_len, sm_row, sm_pos, sm_h);
}

// Single-warp vectorized per-slot scan for short batches (rows <= 64).
template <bool W_BF16, bool DYNAMIC>
TESSERA_FN void cc_rows_body(
    const float* __restrict__ x, const u8* __restrict__ w, const u32* __restrict__ slots,
    const u32* __restrict__ positions, const float* __restrict__ res, const float* state,
    float* __restrict__ out, float* keep, float scale, u32 rows, u32 seqs, u32 width, u32 taps,
    u32 dilation, u32 post, u32 mode) {
    u32 c_blocks = (width + 127u) >> 7u;
    u32 cb = blockIdx.x % c_blocks;
    u32 s = blockIdx.x / c_blocks;
    if (s >= seqs) return;

    __shared__ u32 sm_row[CC_ROWS_MAX];
    __shared__ u32 sm_pos[CC_ROWS_MAX];
    __shared__ int sm_h[CC_MAX_HIST];

    u32 tid = threadIdx.x;
    u32 n_hit = cc_scan_slot_rows(slots, positions, rows, s, tid, sm_row, sm_pos);
    if (n_hit == 0u) return;

    u32 c = (cb * CC_ROWS_THREADS + tid) << 2u;
    u32 hist_len = (taps - 1u) * dilation;
    if (mode == 2u) {
        cc_commit_core(x, state, keep, n_hit, tid, s, c, width, hist_len, sm_row, sm_pos, sm_h);
        return;
    }
    u64 base = (u64(s) * hist_len) * width + c;

    if (taps == 4u && dilation == 1u) {
        bool fast_mono = false;
        if constexpr (!DYNAMIC) {
            if (n_hit <= 32u) {
                bool mono = (tid < n_hit)
                    ? (tid == 0u || (sm_pos[tid] != 0u && sm_pos[tid] != sm_pos[tid - 1u]))
                    : true;
                fast_mono = __all_sync(0xFFFFFFFFu, mono);
            }
        }
        if (c >= width) return;
        float4 w0, w1, w2, w3;
        if constexpr (!DYNAMIC) cc_ld_w4<W_BF16>(w, u64(c), w0, w1, w2, w3);
        float4 h0 = cc_f4_zero(), h1 = cc_f4_zero(), h2 = cc_f4_zero();
        if (sm_pos[0] != 0u) {
            h0 = cc_ld_f4(state + base);
            h1 = cc_ld_f4(state + base + width);
            h2 = cc_ld_f4(state + base + 2ull * width);
        }
        if constexpr (!DYNAMIC) {
            if (fast_mono) {
                    for (u32 base_i = 0u; base_i < n_hit; base_i += 4u) {
                        u32 rem = n_hit - base_i;
                        u32 n4 = (rem < 4u) ? rem : 4u;
                        u64 off0 = u64(sm_row[base_i]) * width + c;
                        u64 off1 = (n4 > 1u) ? (u64(sm_row[base_i + 1u]) * width + c) : off0;
                        u64 off2 = (n4 > 2u) ? (u64(sm_row[base_i + 2u]) * width + c) : off0;
                        u64 off3 = (n4 > 3u) ? (u64(sm_row[base_i + 3u]) * width + c) : off0;
                        float4 x0 = cc_ld_f4(x + off0);
                        float4 x1 = (n4 > 1u) ? cc_ld_f4(x + off1) : x0;
                        float4 x2 = (n4 > 2u) ? cc_ld_f4(x + off2) : x0;
                        float4 x3 = (n4 > 3u) ? cc_ld_f4(x + off3) : x0;
                        float4 r0 = (post == 2u) ? cc_ld_f4(res + off0) : cc_f4_zero();
                        float4 r1 = (post == 2u && n4 > 1u) ? cc_ld_f4(res + off1) : cc_f4_zero();
                        float4 r2 = (post == 2u && n4 > 2u) ? cc_ld_f4(res + off2) : cc_f4_zero();
                        float4 r3 = (post == 2u && n4 > 3u) ? cc_ld_f4(res + off3) : cc_f4_zero();
                        auto step_out = [&](float4 cur, float4 rv, u64 off) {
                            float4 sum = cc_fma4(
                                h2, w2,
                                cc_fma4(h1, w1, cc_fma4(h0, w0, cc_fma4(cur, w3, cc_f4_zero()))));
                            h0 = h1;
                            h1 = h2;
                            h2 = cur;
                            if (post != 0u) {
                                sum = make_float4(
                                    (cur.x + sum.x) * scale,
                                    (cur.y + sum.y) * scale,
                                    (cur.z + sum.z) * scale,
                                    (cur.w + sum.w) * scale);
                                if (post == 2u) {
                                    sum = make_float4(
                                        sum.x + rv.x, sum.y + rv.y, sum.z + rv.z, sum.w + rv.w);
                                }
                            }
                            cc_st_f4(out + off, sum);
                        };
                        step_out(x0, r0, off0);
                        if (n4 > 1u) step_out(x1, r1, off1);
                        if (n4 > 2u) step_out(x2, r2, off2);
                        if (n4 > 3u) step_out(x3, r3, off3);
                    }
                    if (mode == 0u) {
                        cc_st_f4(keep + base, h0);
                        cc_st_f4(keep + base + width, h1);
                        cc_st_f4(keep + base + 2ull * width, h2);
                    }
                    return;
                }
        }
        u32 prev = 0u;
        float4 last = cc_f4_zero();
        for (u32 i = 0u; i < n_hit; i++) {
            u32 r = sm_row[i], pos = sm_pos[i];
            if (i > 0u && pos == 0u && prev != 0u) h0 = h1 = h2 = cc_f4_zero();
            u64 row_off = u64(r) * width + c;
            if (i == 0u || pos != prev) {
                if constexpr (DYNAMIC) cc_ld_w4<W_BF16>(w, row_off, w0, w1, w2, w3);
                float4 cur = cc_ld_f4(x + row_off);
                float4 sum = cc_fma4(h2, w2, cc_fma4(h1, w1, cc_fma4(h0, w0, cc_fma4(cur, w3, cc_f4_zero()))));
                h0 = h1; h1 = h2; h2 = cur; last = sum; prev = pos;
                cc_st_f4(out + row_off, cc_post4_cur(last, cur, res, row_off, scale, post));
            } else {
                cc_st_f4(out + row_off, cc_post4(last, x, res, row_off, scale, post));
            }
        }
        if (mode == 0u) {
            cc_st_f4(keep + base, h0);
            cc_st_f4(keep + base + width, h1);
            cc_st_f4(keep + base + 2ull * width, h2);
        }
        return;
    }

    u32 prev = 0u;
    float4 last = cc_f4_zero();
    for (u32 i = 0u; i < n_hit; i++) {
        u32 r = sm_row[i], pos = sm_pos[i];
        if (tid == 0u) {
            if (i == 0u) {
                for (u32 k = 0u; k < hist_len; k++) sm_h[k] = (pos == 0u) ? -1 : (-2 - int(k));
            } else if (pos == 0u && prev != 0u) {
                for (u32 k = 0u; k < hist_len; k++) sm_h[k] = -1;
            }
        }
        __syncwarp();
        u64 row_off = u64(r) * width + c;
        if (i == 0u || pos != prev) {
            if (c < width) {
                u64 wc_base = DYNAMIC ? row_off : u64(c);
                float4 cur = cc_ld_f4(x + row_off);
                float4 wt = make_float4(
                    cc_ld_w<W_BF16>(w, (wc_base + 0u) * taps + (taps - 1u)),
                    cc_ld_w<W_BF16>(w, (wc_base + 1u) * taps + (taps - 1u)),
                    cc_ld_w<W_BF16>(w, (wc_base + 2u) * taps + (taps - 1u)),
                    cc_ld_w<W_BF16>(w, (wc_base + 3u) * taps + (taps - 1u)));
                float4 sum = cc_fma4(cur, wt, cc_f4_zero());
                for (u32 j = 0u; j + 1u < taps; j++) {
                    float4 hv = cc_ld_hist(sm_h[j * dilation], x, state, base, width, c);
                    float4 wv = make_float4(
                        cc_ld_w<W_BF16>(w, (wc_base + 0u) * taps + j),
                        cc_ld_w<W_BF16>(w, (wc_base + 1u) * taps + j),
                        cc_ld_w<W_BF16>(w, (wc_base + 2u) * taps + j),
                        cc_ld_w<W_BF16>(w, (wc_base + 3u) * taps + j));
                    sum = cc_fma4(hv, wv, sum);
                }
                last = sum;
            }
            __syncwarp();
            if (tid == 0u) {
                for (u32 k = 0u; k + 1u < hist_len; k++) sm_h[k] = sm_h[k + 1u];
                sm_h[hist_len - 1u] = int(r);
            }
            prev = pos;
        }
        if (c < width) cc_st_f4(out + row_off, cc_post4(last, x, res, row_off, scale, post));
    }
    if (mode == 0u) {
        __syncwarp();
        if (c < width) {
            for (u32 k = 0u; k < hist_len; k++) {
                cc_st_f4(keep + base + u64(k) * width, cc_ld_hist(sm_h[k], x, state, base, width, c));
            }
        }
    }
}

}  // namespace

#define CUDA_CONV_SPAN_ENTRY(NAME, W_BF16, DYNAMIC)                                                \
extern "C" __global__ __launch_bounds__(CC_THREADS, CC_SPAN_BLK) void CC_SPAN_NAME(NAME)(          \
    const float* x, const u8* w, const u32* slots, const u32* positions, const float* res,         \
    const float* state, float* out, float* keep, float scale, u32 rows, u32 seqs, u32 width,       \
    u32 taps, u32 dilation, u32 post, u32 phase) {                                                 \
    cc_span_body<W_BF16, DYNAMIC>(                                                                 \
        x, w, slots, positions, res, state, out, keep, scale, rows, seqs, width, taps, dilation,   \
        post, phase);                                                                              \
}

#define CUDA_CONV_ROWS_ENTRY(NAME, W_BF16, DYNAMIC)                                                \
extern "C" __global__ __launch_bounds__(32, CC_ROWS_BLK) void NAME(                                \
    const float* __restrict__ x, const u8* __restrict__ w, const u32* __restrict__ slots,          \
    const u32* __restrict__ positions, const float* __restrict__ res, const float* state,          \
    float* __restrict__ out, float* keep, float scale, u32 rows, u32 seqs, u32 width, u32 taps,    \
    u32 dilation, u32 post, u32 mode) {                                                            \
    cc_rows_body<W_BF16, DYNAMIC>(                                                                 \
        x, w, slots, positions, res, state, out, keep, scale, rows, seqs, width, taps, dilation,   \
        post, mode);                                                                               \
}

extern "C" __global__ __launch_bounds__(32, CC_ROWS_BLK) void cc_commit32(
    const float* __restrict__ x, const u32* __restrict__ slots, const u32* __restrict__ positions,
    const float* state, float* keep, u32 rows, u32 seqs, u32 width, u32 hist_len) {
    cc_commit_body(x, slots, positions, state, keep, rows, seqs, width, hist_len);
}

CUDA_CONV_SPAN_ENTRY(cc_span64_f32_s, false, false)
CUDA_CONV_SPAN_ENTRY(cc_span64_bf16_s, true, false)
CUDA_CONV_SPAN_ENTRY(cc_span64_f32_d, false, true)
CUDA_CONV_SPAN_ENTRY(cc_span64_bf16_d, true, true)
CUDA_CONV_ROWS_ENTRY(cc_rows32_f32_s, false, false)
CUDA_CONV_ROWS_ENTRY(cc_rows32_bf16_s, true, false)
CUDA_CONV_ROWS_ENTRY(cc_rows32_f32_d, false, true)
CUDA_CONV_ROWS_ENTRY(cc_rows32_bf16_d, true, true)

#endif
