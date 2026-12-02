// Zero-spill BF16/F32 CUDA vector-decay gated delta kernels.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_CUDA)

namespace {

// Scratch words per (chunk, head) for B=32, K=128, V=128.
constexpr u64 CHUNK_WORDS = 8836ull;
constexpr u64 OFF_W       = 0ull;
constexpr u64 OFF_QG      = 2048ull;
constexpr u64 OFF_KUPD    = 4096ull;
constexpr u64 OFF_U       = 6144ull;
constexpr u64 OFF_P       = 8192ull;
constexpr u64 OFF_GLAST   = 8704ull;
constexpr u64 OFF_META    = 8832ull;

TESSERA_FN float delta_load_f(const void* p, u64 idx, u32 is_bf16) {
    if (is_bf16 != 0u) {
        u16 bits = static_cast<const u16*>(p)[idx];
        return __uint_as_float(u32(bits) << 16u);
    }
    return static_cast<const float*>(p)[idx];
}

TESSERA_FN u16 delta_f2bf16(float v) {
    u32 bits;
    asm("cvt.rn.bf16x2.f32 %0, %1, %1;" : "=r"(bits) : "f"(v));
    return u16(bits & 0xFFFFu);
}

TESSERA_FN float delta_bf162f(u16 bits) {
    return __uint_as_float(u32(bits) << 16u);
}

TESSERA_FN void delta_store_f(void* p, u64 idx, float v, u32 is_bf16) {
    if (is_bf16 != 0u) {
        static_cast<u16*>(p)[idx] = delta_f2bf16(v);
    } else {
        static_cast<float*>(p)[idx] = v;
    }
}

TESSERA_FN void delta_mma_bf16(float d[4], const u32 a[4], const u32 b[2]) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

}  // namespace

#define DELTA_COMMON_IO \
    const void* q, const void* k, const void* v, const void* decay, const void* rate, \
    const u32* slots, const u32* positions

extern "C" __global__ __launch_bounds__(512, 1) void tessera_fast_delta_rows(
    DELTA_COMMON_IO,
    const float* state,
    void* out,
    float* keep,
    float scale,
    u32 seqs,
    u32 rows,
    u32 heads,
    u32 kv_heads,
    u32 key_width,
    u32 width,
    u32 decay_stride,
    u32 decay_step,
    u32 bf16_mask) {
    u32 sh = blockIdx.x;
    if (sh >= seqs * heads) return;
    u32 s = sh / heads;
    u32 h = sh % heads;
    u32 kh = h / (heads / kv_heads);

    u32 tid = threadIdx.x;
    u32 kh_q = tid >> 7u;
    u32 j = tid & 127u;
    u32 k_q_w = (key_width + 3u) >> 2u;
    u32 k_off = kh_q * k_q_w;
    u32 k_end = k_off + k_q_w;
    if (k_end > key_width) k_end = key_width;
    u32 k_len = (k_end > k_off) ? (k_end - k_off) : 0u;

    u32 q_bf16 = (bf16_mask >> 0u) & 1u;
    u32 k_bf16 = (bf16_mask >> 1u) & 1u;
    u32 v_bf16 = (bf16_mask >> 2u) & 1u;
    u32 d_bf16 = (bf16_mask >> 3u) & 1u;
    u32 r_bf16 = (bf16_mask >> 4u) & 1u;
    u32 o_bf16 = (bf16_mask >> 5u) & 1u;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_g[128];
    __shared__ float s_v[128];
    __shared__ float s_delta[128];
    __shared__ float s_partial[4][128];
    __shared__ float s_rate;

    float col[32];
    u64 base = u64(sh) * u64(key_width) * u64(width) + u64(j);
    bool active_col = (j < width);

    u32 loaded = 0u;
    u32 prev = 0xFFFFFFFFu;
    float last_out = 0.0f;

    for (u32 r = 0u; r < rows; r++) {
        if (slots[r] != s) continue;
        u32 pos = positions[r];
        if (loaded == 0u) {
            loaded = 1u;
            if (pos == 0u) {
                #pragma unroll
                for (u32 i = 0u; i < 32u; i++) col[i] = 0.0f;
            } else if (active_col) {
                #pragma unroll
                for (u32 i = 0u; i < 32u; i++) {
                    col[i] = (i < k_len) ? state[base + u64(k_off + i) * u64(width)] : 0.0f;
                }
            }
        } else if (pos == 0u && prev != 0u) {
            #pragma unroll
            for (u32 i = 0u; i < 32u; i++) col[i] = 0.0f;
        }

        u32 row_h = r * heads + h;
        u64 o_base = u64(row_h) * u64(width);

        if (pos != prev) {
            u64 qk_base = u64(r * kv_heads + kh) * u64(key_width);
            u64 d_base = u64(row_h) * u64(decay_stride);
            if (tid < key_width) {
                s_q[tid] = delta_load_f(q, qk_base + tid, q_bf16);
                s_k[tid] = delta_load_f(k, qk_base + tid, k_bf16);
                s_g[tid] = __expf(delta_load_f(decay, d_base + u64(tid * decay_step), d_bf16));
            }
            if (tid >= 128u && (tid - 128u) < width) {
                s_v[tid - 128u] = delta_load_f(v, o_base + (tid - 128u), v_bf16);
            }
            if (tid == 256u) {
                s_rate = delta_load_f(rate, u64(row_h), r_bf16);
            }
            prim::block_sync();

            float seen_q = 0.0f;
            if (active_col) {
                #pragma unroll
                for (u32 i = 0u; i < 32u; i++) {
                    if (i < k_len) {
                        float c = col[i] * s_g[k_off + i];
                        col[i] = c;
                        seen_q = fmaf(c, s_k[k_off + i], seen_q);
                    }
                }
                s_partial[kh_q][j] = seen_q;
            }
            prim::block_sync();

            if (kh_q == 0u && active_col) {
                float seen = s_partial[0][j] + s_partial[1][j] + s_partial[2][j] + s_partial[3][j];
                s_delta[j] = (s_v[j] - seen) * s_rate;
            }
            prim::block_sync();

            float out_q = 0.0f;
            if (active_col) {
                float delta = s_delta[j];
                #pragma unroll
                for (u32 i = 0u; i < 32u; i++) {
                    if (i < k_len) {
                        float c = fmaf(s_k[k_off + i], delta, col[i]);
                        col[i] = c;
                        out_q = fmaf(c, s_q[k_off + i], out_q);
                    }
                }
                s_partial[kh_q][j] = out_q;
            }
            prim::block_sync();

            if (kh_q == 0u && active_col) {
                last_out = (s_partial[0][j] + s_partial[1][j] + s_partial[2][j] + s_partial[3][j]) * scale;
            }
            prev = pos;
        }

        if (kh_q == 0u && active_col) {
            delta_store_f(out, o_base + j, last_out, o_bf16);
        }
    }

    if (loaded != 0u && active_col) {
        #pragma unroll
        for (u32 i = 0u; i < 32u; i++) {
            if (i < k_len) {
                keep[base + u64(k_off + i) * u64(width)] = col[i];
            }
        }
    }
}

// Pass 1: Parallel chunk prep (grid = n_chunks x.
extern "C" __global__ __launch_bounds__(128, 2) void tessera_fast_delta_prep(
    const void* q,
    const void* k,
    const void* v,
    const void* decay,
    const void* rate,
    const u32* slots,
    const u32* positions,
    float* scratch,
    u32 rows,
    u32 heads,
    u32 kv_heads,
    u32 key_width,
    u32 width,
    u32 decay_stride,
    u32 decay_step,
    u32 bf16_mask) {
    u32 c = blockIdx.x;
    u32 h = blockIdx.y;
    u32 r0 = c * 32u;
    if (r0 >= rows || h >= heads) return;
    u32 c_len = (rows - r0 < 32u) ? (rows - r0) : 32u;
    u32 kh = h / (heads / kv_heads);

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;

    u32 q_bf16 = (bf16_mask >> 0u) & 1u;
    u32 k_bf16 = (bf16_mask >> 1u) & 1u;
    u32 v_bf16 = (bf16_mask >> 2u) & 1u;
    u32 d_bf16 = (bf16_mask >> 3u) & 1u;
    u32 r_bf16 = (bf16_mask >> 4u) & 1u;

    float* dst = scratch + u64(c * heads + h) * CHUNK_WORDS;
    u32* dst_meta = reinterpret_cast<u32*>(dst + OFF_META);

    // Check contiguity: all c_len rows share slot s0 and.
    __shared__ u32 s_ok;
    if (tid == 0u) {
        u32 s0 = slots[r0];
        u32 p0 = positions[r0];
        u32 ok = 1u;
        for (u32 t = 1u; t < c_len; t++) {
            u32 pr = positions[r0 + t];
            if (slots[r0 + t] != s0 || pr == 0u || pr == positions[r0 + t - 1u]) {
                ok = 0u;
                break;
            }
        }
        s_ok = ok;
        dst_meta[0] = s0;
        dst_meta[1] = p0;
        dst_meta[2] = c_len;
        dst_meta[3] = ok;

    }
    prim::block_sync();
    if (s_ok == 0u) return;

    // 40.1 KB static shared memory (< 48 KB ->.
    __shared__ u16 s_q[32][128];
    __shared__ u16 s_k[32][128];
    __shared__ float s_g[32][128];
    __shared__ float s_A[32][32];
    __shared__ float s_T[32][32];
    __shared__ float s_rate[32];

    // 1. Load Q, K, eg = exp(decay), rate
    for (u32 t = 0u; t < 32u; t++) {
        if (t < c_len && tid < key_width) {
            u32 r = r0 + t;
            u32 row_h = r * heads + h;
            u64 qk_base = u64(r * kv_heads + kh) * u64(key_width);
            u64 d_base = u64(row_h) * u64(decay_stride);
            if (q_bf16 != 0u) s_q[t][tid] = __ldg(static_cast<const u16*>(q) + qk_base + tid);
            else s_q[t][tid] = delta_f2bf16(__ldg(static_cast<const float*>(q) + qk_base + tid));
            if (k_bf16 != 0u) s_k[t][tid] = __ldg(static_cast<const u16*>(k) + qk_base + tid);
            else s_k[t][tid] = delta_f2bf16(__ldg(static_cast<const float*>(k) + qk_base + tid));
            s_g[t][tid] = __expf(delta_load_f(decay, d_base + u64(tid * decay_step), d_bf16));
        } else {
            s_q[t][tid] = 0u;
            s_k[t][tid] = 0u;
            s_g[t][tid] = 1.0f;
        }
    }
    if (tid < c_len) {
        s_rate[tid] = delta_load_f(rate, u64((r0 + tid) * heads + h), r_bf16);
    } else if (tid < 32u) {
        s_rate[tid] = 0.0f;
    }
    prim::block_sync();

    // 2. Compute strict lower A[i][jj] and lower P[i][jj] via.
    u16* dst_P = reinterpret_cast<u16*>(dst + OFF_P);
    for (u32 i = warp; i < 32u; i += 4u) {
        if (i < c_len) {
            float bi = s_rate[i];
            float qi0 = delta_bf162f(s_q[i][lane]);
            float qi1 = delta_bf162f(s_q[i][lane + 32u]);
            float qi2 = delta_bf162f(s_q[i][lane + 64u]);
            float qi3 = delta_bf162f(s_q[i][lane + 96u]);
            float ki0 = delta_bf162f(s_k[i][lane]);
            float ki1 = delta_bf162f(s_k[i][lane + 32u]);
            float ki2 = delta_bf162f(s_k[i][lane + 64u]);
            float ki3 = delta_bf162f(s_k[i][lane + 96u]);
            float dec0 = 1.0f, dec1 = 1.0f, dec2 = 1.0f, dec3 = 1.0f;
            for (int jj = int(i); jj >= 0; jj--) {
                u32 ju = u32(jj);
                float kj0 = delta_bf162f(s_k[ju][lane]);
                float kj1 = delta_bf162f(s_k[ju][lane + 32u]);
                float kj2 = delta_bf162f(s_k[ju][lane + 64u]);
                float kj3 = delta_bf162f(s_k[ju][lane + 96u]);
                float e0 = dec0 * kj0;
                float e1 = dec1 * kj1;
                float e2 = dec2 * kj2;
                float e3 = dec3 * kj3;
                float dp = fmaf(qi0, e0, fmaf(qi1, e1, fmaf(qi2, e2, qi3 * e3)));
                float da = (ju < i) ? fmaf(ki0, e0, fmaf(ki1, e1, fmaf(ki2, e2, ki3 * e3))) : 0.0f;
                for (u32 off = 16u; off > 0u; off >>= 1u) {
                    dp += __shfl_xor_sync(0xFFFFFFFFu, dp, off);
                    da += __shfl_xor_sync(0xFFFFFFFFu, da, off);
                }
                if (lane == 0u) {
                    dst_P[i * 32u + ju] = delta_f2bf16(dp);
                    s_A[i][ju] = (ju < i) ? (bi * da) : 0.0f;
                }
                if (jj > 0) {
                    dec0 *= s_g[ju][lane];
                    dec1 *= s_g[ju][lane + 32u];
                    dec2 *= s_g[ju][lane + 64u];
                    dec3 *= s_g[ju][lane + 96u];
                }
            }
            if (lane > i) {
                dst_P[i * 32u + lane] = 0u;
                s_A[i][lane] = 0.0f;
            }
        } else {
            dst_P[i * 32u + lane] = 0u;
            s_A[i][lane] = 0.0f;
        }
    }
    prim::block_sync();

    // 3. Invert unit lower-triangular M = I + A.
    if (tid < 32u) {
        u32 col = tid;
        for (u32 i = 0u; i < 32u; i++) {
            float val = 0.0f;
            if (i < c_len && col < c_len) {
                if (i == col) val = 1.0f;
                else if (i > col) {
                    for (u32 m = col; m < i; m++) {
                        val = fmaf(-s_A[i][m], s_T[m][col], val);
                    }
                }
            }
            s_T[i][col] = val;
        }
    }
    prim::block_sync();

    // 4. Compute & write K_upd[d][t] (transposed!), Q_g[t][d], g_last[d], and.
    u16* dst_W    = reinterpret_cast<u16*>(dst + OFF_W);
    u16* dst_QG   = reinterpret_cast<u16*>(dst + OFF_QG);
    u16* dst_KUPD = reinterpret_cast<u16*>(dst + OFF_KUPD);
    u16* dst_U    = reinterpret_cast<u16*>(dst + OFF_U);
    float* dst_GL = dst + OFF_GLAST;
    {
        float suf = 1.0f;
        for (int t = int(c_len) - 1; t >= 0; t--) {
            u32 tu = u32(t);
            float kt = (tid < key_width) ? delta_bf162f(s_k[tu][tid]) : 0.0f;
            dst_KUPD[tid * 32u + tu] = delta_f2bf16(kt * suf);
            if (t > 0) suf *= s_g[tu][tid];
        }
        for (u32 t = c_len; t < 32u; t++) dst_KUPD[tid * 32u + t] = 0u;

        float pre = 1.0f;
        for (u32 t = 0u; t < 32u; t++) {
            if (t < c_len && tid < key_width) {
                pre *= s_g[t][tid];
                float kt = delta_bf162f(s_k[t][tid]);
                dst_QG[t * 128u + tid] = delta_f2bf16(delta_bf162f(s_q[t][tid]) * pre);
                s_g[t][tid] = kt * pre * s_rate[t];
            } else {
                dst_QG[t * 128u + tid] = 0u;
                s_g[t][tid] = 0.0f;
            }
        }
        dst_GL[tid] = pre;
    }
    prim::block_sync();

    // 5. Compute W = T @ K_beta_g -> dst_W[32][128].
    for (u32 i = 0u; i < 32u; i++) {
        if (i < c_len && tid < key_width) {
            float acc = 0.0f;
            for (u32 m = 0u; m <= i; m++) acc = fmaf(s_T[i][m], s_g[m][tid], acc);
            dst_W[i * 128u + tid] = delta_f2bf16(acc);
        } else {
            dst_W[i * 128u + tid] = 0u;
        }
    }
    prim::block_sync();

    // 6. Load V * beta into s_g[32][128], compute U.
    for (u32 t = 0u; t < 32u; t++) {
        if (t < c_len && tid < width) {
            u64 o_base = u64((r0 + t) * heads + h) * u64(width);
            s_g[t][tid] = delta_load_f(v, o_base + tid, v_bf16) * s_rate[t];
        } else {
            s_g[t][tid] = 0.0f;
        }
    }
    prim::block_sync();

    for (u32 i = 0u; i < 32u; i++) {
        if (i < c_len && tid < width) {
            float acc = 0.0f;
            for (u32 m = 0u; m <= i; m++) acc = fmaf(s_T[i][m], s_g[m][tid], acc);
            dst_U[i * 128u + tid] = delta_f2bf16(acc);

        } else {
            dst_U[i * 128u + tid] = 0u;
        }
    }

}

// Pass 2: 4-way V-split Blackwell Tensor-Core inter-chunk state recurrence.
extern "C" __global__ __launch_bounds__(128, 2) void tessera_fast_delta_rec(
    DELTA_COMMON_IO,
    const float* state,
    const float* scratch,
    void* out,
    float* keep,
    float scale,
    u32 seqs,
    u32 rows,
    u32 heads,
    u32 kv_heads,
    u32 key_width,
    u32 width,
    u32 decay_stride,
    u32 decay_step,
    u32 bf16_mask) {
    u32 sh = blockIdx.x;
    u32 v_tile = blockIdx.y;
    if (sh >= seqs * heads) return;
    u32 v_off = v_tile * 32u;
    if (v_off >= width) return;

    u32 s = sh / heads;
    u32 h = sh % heads;
    u32 kh = h / (heads / kv_heads);

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 rg = lane >> 2u;         // 0..7
    u32 col = (lane & 3u) << 1u; // 0, 2, 4, 6
    u32 k_base = warp * 32u;     // 0, 32, 64, 96

    u32 q_bf16 = (bf16_mask >> 0u) & 1u;
    u32 k_bf16 = (bf16_mask >> 1u) & 1u;
    u32 v_bf16 = (bf16_mask >> 2u) & 1u;
    u32 d_bf16 = (bf16_mask >> 3u) & 1u;
    u32 r_bf16 = (bf16_mask >> 4u) & 1u;
    u32 o_bf16 = (bf16_mask >> 5u) & 1u;

    // 32.8 KB static shared memory (< 48 KB ->.
    __shared__ alignas(16) u16 s_buf[32][128];       // 8 KB: W, then Q_g, then K_upd (reinterpreted as [128][32])
    __shared__ u16 s_sb[4][32][36];      // 9.2 KB: per-warp transposed BF16 S tile
    __shared__ float s_red[4][16][36];   // 9.2 KB: padded warp reduction (0 bank conflicts!)
    __shared__ alignas(16) u16 s_P[32][32];          // 2 KB: causal intra-chunk P
    __shared__ u16 s_ut_t[32][36];       // 2.3 KB: U_tilde transposed [v][t] (padded +4!)
    __shared__ float s_qs[32][32];       // 4 KB: reduced QS[32][32] (also holds U during WS)
    __shared__ float s_g_last[128];      // 512 B
    __shared__ float s_last_out[32];     // 128 B
    __shared__ float s_seq_q[128];       // fallback only
    __shared__ float s_seq_k[128];
    __shared__ float s_seq_g[128];
    __shared__ float s_seq_v[32];

    float s_reg[2][4][4];
    u64 state_base = u64(sh) * u64(key_width) * u64(width);

    u32 loaded = 0u;
    u32 prev = 0xFFFFFFFFu;
    u32 n_chunks = (rows + 31u) >> 5u;

    for (u32 c = 0u; c < n_chunks; c++) {
        u32 r0 = c * 32u;
        const float* src = scratch + u64(c * heads + h) * CHUNK_WORDS;
        const u32* meta = reinterpret_cast<const u32*>(src + OFF_META);
        u32 c_slot = meta[0];
        u32 c_pos0 = meta[1];
        u32 c_len  = (rows - r0 < 32u) ? (rows - r0) : 32u;
        u32 c_ok   = (meta[3] == 1u) ? 1u : 0u;

        if (c_ok != 0u && c_slot != s) continue;

        if (c_ok == 0u) {
            // Ragged / mixed-slot / mid-chunk-reset exact sequential fallback for.
            for (u32 t = 0u; t < c_len; t++) {
                u32 r = r0 + t;
                if (slots[r] != s) continue;
                u32 pos = positions[r];
                if (loaded == 0u) {
                    loaded = 1u;
                    if (pos == 0u) {
                        #pragma unroll
                        for (u32 mr = 0u; mr < 2u; mr++)
                            #pragma unroll
                            for (u32 nc = 0u; nc < 4u; nc++)
                                s_reg[mr][nc][0] = s_reg[mr][nc][1] = s_reg[mr][nc][2] = s_reg[mr][nc][3] = 0.0f;
                    } else {
                        #pragma unroll
                        for (u32 mr = 0u; mr < 2u; mr++) {
                            u32 kr0 = k_base + mr * 16u + rg, kr8 = kr0 + 8u;
                            #pragma unroll
                            for (u32 nc = 0u; nc < 4u; nc++) {
                                u32 vc0 = v_off + nc * 8u + col, vc1 = vc0 + 1u;
                                s_reg[mr][nc][0] = (kr0 < key_width && vc0 < width) ? state[state_base + u64(kr0) * u64(width) + vc0] : 0.0f;
                                s_reg[mr][nc][1] = (kr0 < key_width && vc1 < width) ? state[state_base + u64(kr0) * u64(width) + vc1] : 0.0f;
                                s_reg[mr][nc][2] = (kr8 < key_width && vc0 < width) ? state[state_base + u64(kr8) * u64(width) + vc0] : 0.0f;
                                s_reg[mr][nc][3] = (kr8 < key_width && vc1 < width) ? state[state_base + u64(kr8) * u64(width) + vc1] : 0.0f;
                            }
                        }
                    }
                } else if (pos == 0u && prev != 0u) {
                    #pragma unroll
                    for (u32 mr = 0u; mr < 2u; mr++)
                        #pragma unroll
                        for (u32 nc = 0u; nc < 4u; nc++)
                            s_reg[mr][nc][0] = s_reg[mr][nc][1] = s_reg[mr][nc][2] = s_reg[mr][nc][3] = 0.0f;
                }
                u32 row_h = r * heads + h;
                u64 o_base = u64(row_h) * u64(width);
                if (pos != prev) {
                    u64 qk_base = u64(r * kv_heads + kh) * u64(key_width);
                    u64 d_base = u64(row_h) * u64(decay_stride);
                    if (tid < key_width) {
                        s_seq_q[tid] = delta_load_f(q, qk_base + tid, q_bf16);
                        s_seq_k[tid] = delta_load_f(k, qk_base + tid, k_bf16);
                        s_seq_g[tid] = __expf(delta_load_f(decay, d_base + u64(tid * decay_step), d_bf16));
                    }
                    if (tid < 32u) {
                        u32 vc = v_off + tid;
                        s_seq_v[tid] = (vc < width) ? delta_load_f(v, o_base + vc, v_bf16) : 0.0f;
                    }
                    float r_val = delta_load_f(rate, u64(row_h), r_bf16);
                    prim::block_sync();
                    // Apply decay & dot with k into s_red[warp][0][v]
                    if (lane < 32u) s_red[warp][0][lane] = 0.0f;
                    __syncwarp();
                    #pragma unroll
                    for (u32 mr = 0u; mr < 2u; mr++) {
                        u32 kr0 = k_base + mr * 16u + rg, kr8 = kr0 + 8u;
                        float g0 = (kr0 < key_width) ? s_seq_g[kr0] : 0.0f;
                        float g8 = (kr8 < key_width) ? s_seq_g[kr8] : 0.0f;
                        float k0 = (kr0 < key_width) ? s_seq_k[kr0] : 0.0f;
                        float k8 = (kr8 < key_width) ? s_seq_k[kr8] : 0.0f;
                        #pragma unroll
                        for (u32 nc = 0u; nc < 4u; nc++) {
                            s_reg[mr][nc][0] *= g0; s_reg[mr][nc][1] *= g0;
                            s_reg[mr][nc][2] *= g8; s_reg[mr][nc][3] *= g8;
                            float d0 = s_reg[mr][nc][0] * k0 + s_reg[mr][nc][2] * k8;
                            float d1 = s_reg[mr][nc][1] * k0 + s_reg[mr][nc][3] * k8;
                            for (u32 off = 4u; off < 32u; off <<= 1u) {
                                d0 += __shfl_xor_sync(0xFFFFFFFFu, d0, off);
                                d1 += __shfl_xor_sync(0xFFFFFFFFu, d1, off);
                            }
                            if (rg == 0u) {
                                s_red[warp][0][nc * 8u + col] += d0;
                                s_red[warp][0][nc * 8u + col + 1u] += d1;
                            }
                        }
                    }
                    prim::block_sync();
                    if (tid < 32u) {
                        float seen = s_red[0][0][tid] + s_red[1][0][tid] + s_red[2][0][tid] + s_red[3][0][tid];
                        s_seq_v[tid] = (s_seq_v[tid] - seen) * r_val;
                    }
                    prim::block_sync();
                    if (lane < 32u) s_red[warp][0][lane] = 0.0f;
                    __syncwarp();
                    #pragma unroll
                    for (u32 mr = 0u; mr < 2u; mr++) {
                        u32 kr0 = k_base + mr * 16u + rg, kr8 = kr0 + 8u;
                        float k0 = (kr0 < key_width) ? s_seq_k[kr0] : 0.0f;
                        float k8 = (kr8 < key_width) ? s_seq_k[kr8] : 0.0f;
                        float q0 = (kr0 < key_width) ? s_seq_q[kr0] : 0.0f;
                        float q8 = (kr8 < key_width) ? s_seq_q[kr8] : 0.0f;
                        #pragma unroll
                        for (u32 nc = 0u; nc < 4u; nc++) {
                            float dv0 = s_seq_v[nc * 8u + col];
                            float dv1 = s_seq_v[nc * 8u + col + 1u];
                            s_reg[mr][nc][0] = fmaf(k0, dv0, s_reg[mr][nc][0]);
                            s_reg[mr][nc][1] = fmaf(k0, dv1, s_reg[mr][nc][1]);
                            s_reg[mr][nc][2] = fmaf(k8, dv0, s_reg[mr][nc][2]);
                            s_reg[mr][nc][3] = fmaf(k8, dv1, s_reg[mr][nc][3]);
                            float o0 = s_reg[mr][nc][0] * q0 + s_reg[mr][nc][2] * q8;
                            float o1 = s_reg[mr][nc][1] * q0 + s_reg[mr][nc][3] * q8;
                            for (u32 off = 4u; off < 32u; off <<= 1u) {
                                o0 += __shfl_xor_sync(0xFFFFFFFFu, o0, off);
                                o1 += __shfl_xor_sync(0xFFFFFFFFu, o1, off);
                            }
                            if (rg == 0u) {
                                s_red[warp][0][nc * 8u + col] += o0;
                                s_red[warp][0][nc * 8u + col + 1u] += o1;
                            }
                        }
                    }
                    prim::block_sync();
                    if (tid < 32u) {
                        s_last_out[tid] = (s_red[0][0][tid] + s_red[1][0][tid] + s_red[2][0][tid] + s_red[3][0][tid]) * scale;
                    }
                    prev = pos;
                    prim::block_sync();
                }
                if (tid < 32u && (v_off + tid) < width) {
                    delta_store_f(out, o_base + v_off + tid, s_last_out[tid], o_bf16);
                }
            }
            continue;
        }

        // Fast Tensor-Core B=32 path!
        if (loaded == 0u) {
            loaded = 1u;
            if (c_pos0 == 0u) {
                #pragma unroll
                for (u32 mr = 0u; mr < 2u; mr++)
                    #pragma unroll
                    for (u32 nc = 0u; nc < 4u; nc++)
                        s_reg[mr][nc][0] = s_reg[mr][nc][1] = s_reg[mr][nc][2] = s_reg[mr][nc][3] = 0.0f;
            } else {
                #pragma unroll
                for (u32 mr = 0u; mr < 2u; mr++) {
                    u32 kr0 = k_base + mr * 16u + rg, kr8 = kr0 + 8u;
                    #pragma unroll
                    for (u32 nc = 0u; nc < 4u; nc++) {
                        u32 vc0 = v_off + nc * 8u + col, vc1 = vc0 + 1u;
                        s_reg[mr][nc][0] = (kr0 < key_width && vc0 < width) ? state[state_base + u64(kr0) * u64(width) + vc0] : 0.0f;
                        s_reg[mr][nc][1] = (kr0 < key_width && vc1 < width) ? state[state_base + u64(kr0) * u64(width) + vc1] : 0.0f;
                        s_reg[mr][nc][2] = (kr8 < key_width && vc0 < width) ? state[state_base + u64(kr8) * u64(width) + vc0] : 0.0f;
                        s_reg[mr][nc][3] = (kr8 < key_width && vc1 < width) ? state[state_base + u64(kr8) * u64(width) + vc1] : 0.0f;
                    }
                }
            }
        } else if (c_pos0 == 0u && prev != 0u) {
            #pragma unroll
            for (u32 mr = 0u; mr < 2u; mr++)
                #pragma unroll
                for (u32 nc = 0u; nc < 4u; nc++)
                    s_reg[mr][nc][0] = s_reg[mr][nc][1] = s_reg[mr][nc][2] = s_reg[mr][nc][3] = 0.0f;
        }

        // A. Vectorized load W[32][128] (8 KB = 512 uint4).
        {
            const u32* w_in = reinterpret_cast<const u32*>(src + OFF_W);
            u32* buf_out = reinterpret_cast<u32*>(s_buf);
            #pragma unroll
            for (u32 i = 0u; i < 16u; i++) buf_out[tid + i * 128u] = __ldg(w_in + tid + i * 128u);

            const u32* u_in = reinterpret_cast<const u32*>(src + OFF_U);
            for (u32 i = tid; i < 512u; i += 128u) {
                u32 t = i >> 4u;
                u32 vp = (i & 15u) << 1u;
                u32 pack = __ldg(u_in + t * 64u + (v_off >> 1u) + (i & 15u));
                s_qs[t][vp] = delta_bf162f(u16(pack & 0xFFFFu));
                s_qs[t][vp + 1u] = delta_bf162f(u16(pack >> 16u));
            }
            const u32* p_in = reinterpret_cast<const u32*>(src + OFF_P);
            u32* p_out = reinterpret_cast<u32*>(s_P);
            #pragma unroll
            for (u32 i = 0u; i < 4u; i++) p_out[tid + i * 128u] = __ldg(p_in + tid + i * 128u);
            s_g_last[tid] = __ldg(src + OFF_GLAST + tid);
        }
        // Pack S_reg into private s_sb[warp][32][36] (overlap with loads above!)
        #pragma unroll
        for (u32 mr = 0u; mr < 2u; mr++) {
            u32 kr0 = mr * 16u + rg, kr8 = kr0 + 8u;
            #pragma unroll
            for (u32 nc = 0u; nc < 4u; nc++) {
                u32 vc0 = nc * 8u + col, vc1 = vc0 + 1u;
                s_sb[warp][vc0][kr0] = delta_f2bf16(s_reg[mr][nc][0]);
                s_sb[warp][vc1][kr0] = delta_f2bf16(s_reg[mr][nc][1]);
                s_sb[warp][vc0][kr8] = delta_f2bf16(s_reg[mr][nc][2]);
                s_sb[warp][vc1][kr8] = delta_f2bf16(s_reg[mr][nc][3]);
            }
        }
        prim::block_sync();

        // B. Tensor-Core WS = W[32][128] @ S[128][32] -> U_tilde.
        delta_tile_32x32(s_buf, s_sb, s_red, s_qs, s_ut_t, tid, warp, rg, col, k_base, c_len, true);

        // C. Load Q_g[32][128] into s_buf, compute Tensor-Core QS =.
        {
            const u32* qg_in = reinterpret_cast<const u32*>(src + OFF_QG);
            u32* buf_out = reinterpret_cast<u32*>(s_buf);
            #pragma unroll
            for (u32 i = 0u; i < 16u; i++) buf_out[tid + i * 128u] = __ldg(qg_in + tid + i * 128u);
        }
        prim::block_sync();

        delta_tile_32x32(s_buf, s_sb, s_red, s_qs, s_ut_t, tid, warp, rg, col, k_base, c_len, false);

        // C2. Tensor-Core Intra-chunk Output: O = scale * (QS.
        {
            u32 t_off = (warp >> 1u) * 16u;
            u32 v_half = (warp & 1u) * 16u;
            float oa[2][4];
            #pragma unroll
            for (u32 nc = 0u; nc < 2u; nc++) {
                u32 vc0 = v_half + nc * 8u + col;
                oa[nc][0] = s_qs[t_off + rg][vc0];
                oa[nc][1] = s_qs[t_off + rg][vc0 + 1u];
                oa[nc][2] = s_qs[t_off + rg + 8u][vc0];
                oa[nc][3] = s_qs[t_off + rg + 8u][vc0 + 1u];
            }
            #pragma unroll
            for (u32 ks = 0u; ks < 2u; ks++) {
                u32 m_sub = ks * 16u;
                u32 a[4];
                a[0] = *reinterpret_cast<const u32*>(&s_P[t_off + rg][m_sub + col]);
                a[1] = *reinterpret_cast<const u32*>(&s_P[t_off + rg + 8u][m_sub + col]);
                a[2] = *reinterpret_cast<const u32*>(&s_P[t_off + rg][m_sub + col + 8u]);
                a[3] = *reinterpret_cast<const u32*>(&s_P[t_off + rg + 8u][m_sub + col + 8u]);
                #pragma unroll
                for (u32 nc = 0u; nc < 2u; nc++) {
                    u32 b[2];
                    b[0] = *reinterpret_cast<const u32*>(&s_ut_t[v_half + nc * 8u + rg][m_sub + col]);
                    b[1] = *reinterpret_cast<const u32*>(&s_ut_t[v_half + nc * 8u + rg][m_sub + col + 8u]);
                    delta_mma_bf16(oa[nc], a, b);
                }
            }
            #pragma unroll
            for (u32 nc = 0u; nc < 2u; nc++) {
                u32 vc0 = v_off + v_half + nc * 8u + col;
                u32 vc1 = vc0 + 1u;
                u32 t0 = t_off + rg;
                u32 t8 = t0 + 8u;
                if (t0 < c_len) {
                    u64 ob0 = u64((r0 + t0) * heads + h) * u64(width);
                    if (vc0 < width) delta_store_f(out, ob0 + vc0, oa[nc][0] * scale, o_bf16);
                    if (vc1 < width) delta_store_f(out, ob0 + vc1, oa[nc][1] * scale, o_bf16);
                    if (t0 + 1u == c_len) {
                        s_last_out[v_half + nc * 8u + col] = oa[nc][0] * scale;
                        s_last_out[v_half + nc * 8u + col + 1u] = oa[nc][1] * scale;
                    }
                }
                if (t8 < c_len) {
                    u64 ob8 = u64((r0 + t8) * heads + h) * u64(width);
                    if (vc0 < width) delta_store_f(out, ob8 + vc0, oa[nc][2] * scale, o_bf16);
                    if (vc1 < width) delta_store_f(out, ob8 + vc1, oa[nc][3] * scale, o_bf16);
                    if (t8 + 1u == c_len) {
                        s_last_out[v_half + nc * 8u + col] = oa[nc][2] * scale;
                        s_last_out[v_half + nc * 8u + col + 1u] = oa[nc][3] * scale;
                    }
                }
            }
        }

        // D. Load K_upd[128][32] into s_buf, decay S_reg, and Tensor-Core.
        {
            const u32* ku_in = reinterpret_cast<const u32*>(src + OFF_KUPD);
            u32* buf_out = reinterpret_cast<u32*>(s_buf);
            #pragma unroll
            for (u32 i = 0u; i < 16u; i++) buf_out[tid + i * 128u] = __ldg(ku_in + tid + i * 128u);
        }
        prim::block_sync();

        const u16 (*s_kt)[32] = reinterpret_cast<const u16 (*)[32]>(s_buf);
        #pragma unroll
        for (u32 mr = 0u; mr < 2u; mr++) {
            u32 km = k_base + mr * 16u;
            float g0 = s_g_last[km + rg];
            float g8 = s_g_last[km + rg + 8u];
            #pragma unroll
            for (u32 nc = 0u; nc < 4u; nc++) {
                s_reg[mr][nc][0] *= g0;
                s_reg[mr][nc][1] *= g0;
                s_reg[mr][nc][2] *= g8;
                s_reg[mr][nc][3] *= g8;
            }
            #pragma unroll
            for (u32 ks = 0u; ks < 2u; ks++) {
                u32 t_sub = ks * 16u;
                u32 a[4];
                a[0] = *reinterpret_cast<const u32*>(&s_kt[km + rg][t_sub + col]);
                a[1] = *reinterpret_cast<const u32*>(&s_kt[km + rg + 8u][t_sub + col]);
                a[2] = *reinterpret_cast<const u32*>(&s_kt[km + rg][t_sub + col + 8u]);
                a[3] = *reinterpret_cast<const u32*>(&s_kt[km + rg + 8u][t_sub + col + 8u]);
                #pragma unroll
                for (u32 nc = 0u; nc < 4u; nc++) {
                    u32 b[2];
                    b[0] = *reinterpret_cast<const u32*>(&s_ut_t[nc * 8u + rg][t_sub + col]);
                    b[1] = *reinterpret_cast<const u32*>(&s_ut_t[nc * 8u + rg][t_sub + col + 8u]);
                    delta_mma_bf16(s_reg[mr][nc], a, b);
                }
            }
        }

        prev = positions[r0 + c_len - 1u];
        prim::block_sync();
    }

    if (loaded != 0u) {
        #pragma unroll
        for (u32 mr = 0u; mr < 2u; mr++) {
            u32 kr0 = k_base + mr * 16u + rg, kr8 = kr0 + 8u;
            #pragma unroll
            for (u32 nc = 0u; nc < 4u; nc++) {
                u32 vc0 = v_off + nc * 8u + col, vc1 = vc0 + 1u;
                if (kr0 < key_width && vc0 < width) keep[state_base + u64(kr0) * u64(width) + vc0] = s_reg[mr][nc][0];
                if (kr0 < key_width && vc1 < width) keep[state_base + u64(kr0) * u64(width) + vc1] = s_reg[mr][nc][1];
                if (kr8 < key_width && vc0 < width) keep[state_base + u64(kr8) * u64(width) + vc0] = s_reg[mr][nc][2];
                if (kr8 < key_width && vc1 < width) keep[state_base + u64(kr8) * u64(width) + vc1] = s_reg[mr][nc][3];
            }
        }
    }
}

#endif
