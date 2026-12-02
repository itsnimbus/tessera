constant uint FS_BQ = 32u;
constant uint FS_BK = 32u;
constant uint FS_D = 128u;
constant uint FS_WIDE = 128u;
constant uint FS_RD = 16u;
constant uint FS_NONE = 0xFFFFFFFFu;
constant float FS_LOG2E = 1.4426950408889634f;
constant float FS_LN2 = 0.6931471805599453f;

static inline float fs_floor() {
    return as_type<float>(0xff800000u);
}

// Bit test: fast math may fold `isfinite`.
static inline bool fs_finite(float v) {
    return (as_type<uint>(v) & 0x7F800000u) != 0x7F800000u;
}

// Hardware bf16 conversion keeping Inf/NaN and clamping overflow.
static inline bfloat4 fs_bf16_hw(float4 v) {
    bool4 nonfin = (as_type<uint4>(v) & uint4(0x7F800000u)) == uint4(0x7F800000u);
    float4 clamped = clamp(v, float4(-3.38953139e38f), float4(3.38953139e38f));
    return bfloat4(select(clamped, v, nonfin));
}

// Rescales one scalar simdgroup_float8x8 accumulator row-wise without spilling.
static inline void fs_rescale_mat(thread simdgroup_float8x8 &mat, float a) {
    mat.thread_elements()[0] *= a;
    mat.thread_elements()[1] *= a;
}

static inline float fs_restore_scalar(float v, int k_exp, int k1, int k2) {
    if (k_exp == 0) return v;
    float r0 = ldexp(ldexp(v, k1), k2);
    return fs_finite(v) ? clamp(r0, -FLT_MAX, FLT_MAX) : r0;
}

// Stages scaled bf16 rows across 256 threads.
static inline void fs_stage_q(
    threadgroup bfloat *dst,
    device const float *src,
    ulong row0,
    uint step,
    uint live,
    uint tid) {
    uint d = (tid & 31u) << 2u;
    uint t0 = tid >> 5u;
    #pragma unroll
    for (uint k = 0u; k < 4u; k++) {
        uint t = t0 + (k << 3u);
        bfloat4 v = bfloat4(0.0bf);
        if (t < live) {
            float4 raw = *(device const float4 *)(src + (row0 + ulong(t) * step) * FS_D + d);
            v = fs_bf16_hw(raw);
        }
        *(threadgroup bfloat4 *)(dst + t * FS_WIDE + d) = v;
    }
}

// Fast K/V staging, optionally scaling V and checking Inf/NaN.
template <bool CHECK_V>
static inline bool fs_stage_kv(
    threadgroup bfloat *dst,
    device const void *src,
    ulong row0,
    uint step,
    uint live,
    uint tid,
    uint kv_fmt) {
    bool odd = false;
    bool full = (live == FS_BK);
    if (kv_fmt != 0u) {
        uint d = (tid & 15u) << 3u;
        uint t0 = tid >> 4u;
        #pragma unroll
        for (uint k = 0u; k < 2u; k++) {
            uint t = t0 + (k << 4u);
            ulong2 out8 = ulong2(0ul);
            if (full || t < live) {
                ulong off = (row0 + ulong(t) * step) * FS_D + d;
                out8 = kv_load8_bf16<CHECK_V>(src, off, kv_fmt, odd);
            }
            *(threadgroup ulong2 *)(dst + t * FS_WIDE + d) = out8;
        }
        return odd;
    }
    uint d = (tid & 31u) << 2u;
    uint t0 = tid >> 5u;
    #pragma unroll
    for (uint k = 0u; k < 4u; k++) {
        uint t = t0 + (k << 3u);
        bfloat4 v = bfloat4(0.0bf);
        if (full || t < live) {
            ulong off = (row0 + ulong(t) * step) * FS_D + d;
            float4 raw = *(device const float4 *)((device const float *)src + off);
            if constexpr (CHECK_V) {
                odd = odd || any((as_type<uint4>(raw) & uint4(0x7F800000u)) == uint4(0x7F800000u));
                v = bfloat4(raw * 0.25f);
            } else {
                v = fs_bf16_hw(raw);
            }
        }
        *(threadgroup bfloat4 *)(dst + t * FS_WIDE + d) = v;
    }
    return odd;
}

static inline void fs_stage_k(
    threadgroup bfloat *dst,
    device const void *src,
    ulong row0,
    uint step,
    uint live,
    uint tid,
    uint kv_fmt) {
    (void)fs_stage_kv<false>(dst, src, row0, step, live, tid, kv_fmt);
}

static inline bool fs_stage_v(
    threadgroup bfloat *dst,
    device const void *src,
    ulong row0,
    uint step,
    uint live,
    uint tid,
    uint kv_fmt) {
    return fs_stage_kv<true>(dst, src, row0, step, live, tid, kv_fmt);
}

// Ragged windowed attention, 8 simdgroups, register O, fused Toeplitz.
kernel void flash_sunk_metal(
    device const float *q [[buffer(0)]],
    device const void *k [[buffer(1)]],
    device const void *values [[buffer(2)]],
    device const uint *slots [[buffer(3)]],
    device const uint *positions [[buffer(4)]],
    device const float *sinks [[buffer(5)]],
    device const float *rel_a [[buffer(6)]],
    device const void *rel_b [[buffer(7)]],
    device float *out [[buffer(8)]],
    constant float &scale [[buffer(9)]],
    constant uint &queries [[buffer(10)]],
    constant uint &keys [[buffer(11)]],
    constant uint &heads [[buffer(12)]],
    constant uint &kv_heads [[buffer(13)]],
    constant uint &before [[buffer(14)]],
    constant uint &after [[buffer(15)]],
    constant uint &sink_mode [[buffer(16)]],
    constant uint &rel_win [[buffer(17)]],
    constant uint &kept [[buffer(18)]],
    constant uint &rel_mode [[buffer(19)]],
    constant uint &kv_fmt [[buffer(20)]],
    device const uint *page_table [[buffer(21)]],
    constant uint &kept_mode [[buffer(22)]],
    constant uint &kept_param [[buffer(23)]],
    constant uint &page_shift [[buffer(24)]],
    constant uint &page_mask [[buffer(25)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat q_s[FS_BQ][FS_WIDE];   // 8192 B
    alignas(16) threadgroup bfloat kv_s[FS_BK][FS_WIDE];  // 8192 B (also float[32][64] scratch for odd/epilogue)
    threadgroup bfloat qr_s[FS_BQ][FS_RD];    // 1024 B
    threadgroup float p_s[1280];              // 5120 B (32x32 QK | 4x8x40 Toeplitz | 32x32 f32 odd w)
    threadgroup bfloat w_kr[1024];            // 2048 B (kr_s[64][16] | w_s[32][32])
    threadgroup float alpha_s[FS_BQ];         // 128 B
    threadgroup uint from_s[FS_BQ];           // 128 B
    threadgroup uint to_s[FS_BQ];             // 128 B
    threadgroup uint pos_s[FS_BQ];            // 128 B
    threadgroup uint slot_s[FS_BQ];           // 128 B
    threadgroup uint odd_s[8];                // 32 B

    uint simd = tid >> 5u;
    uint lane = tid & 31u;
    // Group GQA sibling heads, longest-window q-blocks first.
    uint n_qblk = (queries + FS_BQ - 1u) / FS_BQ;
    uint gqa = heads / kv_heads;
    uint kvh_g = tg.x / (n_qblk * gqa);
    uint rem_g = tg.x % (n_qblk * gqa);
    uint q_blk = (n_qblk - 1u) - (rem_g / gqa);
    uint head = kvh_g * gqa + (rem_g % gqa);
    uint q0 = q_blk * FS_BQ;
    uint kvh = kvh_g;
    uint live_q = min(FS_BQ, queries - q0);

    fs_stage_q(&q_s[0][0], q, ulong(q0) * heads + head, heads, live_q, tid);
    if (rel_mode > 0u && tid < FS_BQ * (FS_RD / 4u)) {
        uint t = tid >> 2u;
        uint d = (tid & 3u) << 2u;
        bfloat4 v = bfloat4(0.0bf);
        if (t < live_q) {
            float4 raw = *(device const float4 *)(rel_a + (ulong(q0 + t) * heads + head) * FS_RD + d);
            v = fs_bf16_hw(raw);
        }
        *(threadgroup bfloat4 *)(&qr_s[t][d]) = v;
    }
    if (tid < FS_BQ) {
        slot_s[tid] = (tid < live_q) ? slots[q0 + tid] : FS_NONE;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint slot0 = slot_s[0];
    bool same_slot = true;
    for (uint j = 1u; j < live_q; j++) {
        if (slot_s[j] != slot0) same_slot = false;
    }
    uint max_passes = same_slot ? 1u : live_q;

    // 2x4 layout for QK (16x8) and PV (16x32).
    uint sg_q2 = simd >> 2u;
    uint sg_d4 = simd & 3u;
    uint qr16 = sg_q2 * 16u;
    uint kc8 = sg_d4 * 8u;
    uint dc32 = sg_d4 * 32u;

    // 4x2 layout for Toeplitz MMA and online softmax.
    uint sg_q = simd >> 1u;
    uint sg_d = simd & 1u;
    uint qr0 = sg_q * 8u;
    uint sm_row0 = simd * 4u;
    uint lr = ((lane >> 2u) & 4u) + ((lane >> 1u) & 3u);

    float m[4];
    float l[4];
    for (uint pass = 0u; pass < max_passes; pass++) {
        uint slot = slot_s[pass];
        if (slot != FS_NONE) {
            for (uint j = 0u; j < pass; j++) {
                if (slot_s[j] == slot) slot = FS_NONE;
            }
        }
        if (slot == FS_NONE) continue;

        if (tid < FS_BQ) {
            uint r = q0 + tid;
            bool mine = tid < live_q && slot_s[tid] == slot;
            uint p = mine ? positions[r] : 0u;
            uint from = p > before ? p - before : 0u;
            uint to = (p < keys && keys - p - 1u > after) ? p + after + 1u : keys;
            pos_s[tid] = p;
            from_s[tid] = mine ? from : 0u;
            to_s[tid] = mine ? to : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint lo = keys;
        uint hi = 0u;
        int p_base = 0;
        bool have_p = false;
        bool contig = (rel_mode > 0u);
        for (uint r = 0u; r < FS_BQ; r++) {
            if (to_s[r] > from_s[r]) {
                lo = min(lo, from_s[r]);
                hi = max(hi, to_s[r]);
                if (!have_p) {
                    p_base = int(pos_s[r]) - int(r);
                    have_p = true;
                } else if (int(pos_s[r]) != p_base + int(r)) {
                    contig = false;
                }
            }
        }

        for (uint i = 0u; i < 4u; i++) {
            m[i] = fs_floor();
            l[i] = 0.0f;
        }
        simdgroup_float8x8 o00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 o01 = o00, o02 = o00, o03 = o00;
        simdgroup_float8x8 o10 = o00, o11 = o00, o12 = o00, o13 = o00;

        for (uint k0 = (lo / FS_BK) * FS_BK; k0 < hi; k0 += FS_BK) {
            // Rings and pages of whole blocks keep blocks contiguous.
            uint kv_row0 = kv_kept_row(slot, k0, kept_mode, kept_param, page_shift, page_mask, page_table);
            ulong row0 = ulong(kv_row0) * kv_heads + kvh;
            uint live = min(FS_BK, hi - k0);
            fs_stage_k(&kv_s[0][0], k, row0, kv_heads, live, tid, kv_fmt);

            int d_start = p_base - int(k0) - 31;
            bool use_toep = contig && (d_start + 63 >= 0) && (d_start < int(rel_win));
            if (use_toep) {
                uint r = tid >> 2u;
                uint d = (tid & 3u) << 2u;
                int dist = d_start + int(r);
                bfloat4 vv = bfloat4(0.0bf);
                if (dist >= 0 && dist < int(rel_win)) {
                    ulong off = ulong(dist) * FS_RD + d;
                    if (rel_mode == 1u) {
                        vv = *(device const bfloat4 *)((device const bfloat *)rel_b + off);
                    } else {
                        float4 raw = *(device const float4 *)((device const float *)rel_b + off);
                        vv = fs_bf16_hw(raw);
                    }
                }
                *(threadgroup bfloat4 *)(w_kr + r * FS_RD + d) = vv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // QK GEMM: each simdgroup scores one 16x8 tile.
            simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 s1 = s0;
            #pragma unroll
            for (uint d = 0u; d < FS_D; d += 8u) {
                simdgroup_bfloat8x8 ta0, ta1, tb;
                simdgroup_load(ta0, &q_s[qr16 + 0u][d], FS_WIDE);
                simdgroup_load(ta1, &q_s[qr16 + 8u][d], FS_WIDE);
                simdgroup_load(tb, &kv_s[kc8][d], FS_WIDE, ulong2(0ul), true);
                simdgroup_multiply_accumulate(s0, ta0, tb, s0);
                simdgroup_multiply_accumulate(s1, ta1, tb, s1);
            }
            simdgroup_store(s0, p_s + (qr16 + 0u) * 32u + kc8, 32ul);
            simdgroup_store(s1, p_s + (qr16 + 8u) * 32u + kc8, 32ul);

            // Compute Toeplitz rel tiles across sg_d 0 and 1.
            simdgroup_float8x8 r0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 r1 = r0, r2 = r0;
            if (use_toep) {
                simdgroup_bfloat8x8 ta0, ta1, tb0, tb1;
                simdgroup_load(ta0, &qr_s[qr0][0], FS_RD);
                simdgroup_load(ta1, &qr_s[qr0][8], FS_RD);
                if (sg_d == 0u) {
                    simdgroup_load(tb0, w_kr + (qr0 + 0u) * FS_RD, FS_RD, ulong2(0ul), true);
                    simdgroup_load(tb1, w_kr + (qr0 + 0u) * FS_RD + 8u, FS_RD, ulong2(0ul), true);
                    simdgroup_multiply_accumulate(r0, ta0, tb0, r0);
                    simdgroup_multiply_accumulate(r0, ta1, tb1, r0);
                    simdgroup_load(tb0, w_kr + (qr0 + 8u) * FS_RD, FS_RD, ulong2(0ul), true);
                    simdgroup_load(tb1, w_kr + (qr0 + 8u) * FS_RD + 8u, FS_RD, ulong2(0ul), true);
                    simdgroup_multiply_accumulate(r1, ta0, tb0, r1);
                    simdgroup_multiply_accumulate(r1, ta1, tb1, r1);
                    simdgroup_load(tb0, w_kr + (qr0 + 16u) * FS_RD, FS_RD, ulong2(0ul), true);
                    simdgroup_load(tb1, w_kr + (qr0 + 16u) * FS_RD + 8u, FS_RD, ulong2(0ul), true);
                    simdgroup_multiply_accumulate(r2, ta0, tb0, r2);
                    simdgroup_multiply_accumulate(r2, ta1, tb1, r2);
                } else {
                    simdgroup_load(tb0, w_kr + (qr0 + 24u) * FS_RD, FS_RD, ulong2(0ul), true);
                    simdgroup_load(tb1, w_kr + (qr0 + 24u) * FS_RD + 8u, FS_RD, ulong2(0ul), true);
                    simdgroup_multiply_accumulate(r0, ta0, tb0, r0);
                    simdgroup_multiply_accumulate(r0, ta1, tb1, r0);
                    simdgroup_load(tb0, w_kr + (qr0 + 32u) * FS_RD, FS_RD, ulong2(0ul), true);
                    simdgroup_load(tb1, w_kr + (qr0 + 32u) * FS_RD + 8u, FS_RD, ulong2(0ul), true);
                    simdgroup_multiply_accumulate(r1, ta0, tb0, r1);
                    simdgroup_multiply_accumulate(r1, ta1, tb1, r1);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float qk_val[4];
            #pragma unroll
            for (uint i = 0u; i < 4u; i++) {
                qk_val[i] = p_s[(sm_row0 + i) * 32u + lane] * scale;
            }

            // Values replace keys while scores soften, scaled down.
            bool odd = fs_stage_v(&kv_s[0][0], values, row0, kv_heads, live, tid, kv_fmt);

            threadgroup float *q_acc = p_s + sg_q * 320u;
            if (use_toep) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg_d == 0u) {
                    simdgroup_store(r0, q_acc + 0u, 40ul);
                    simdgroup_store(r1, q_acc + 8u, 40ul);
                    simdgroup_store(r2, q_acc + 16u, 40ul);
                } else {
                    simdgroup_store(r0, q_acc + 24u, 40ul);
                    simdgroup_store(r1, q_acc + 32u, 40ul);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            // Online softmax: 8 simdgroups process 4 rows each.
            uint row_off = sg_d * 4u;
            uint t = k0 + lane;
            float w_f32[4];
            #pragma unroll
            for (uint i = 0u; i < 4u; i++) {
                uint row = sm_row0 + i;
                bool seen = t >= from_s[row] && t < to_s[row];
                float s = seen ? qk_val[i] : fs_floor();
                if (use_toep) {
                    if (seen) {
                        s += q_acc[(row_off + i) * 40u + (31u - lane + row_off + i)];
                    }
                } else if (rel_win != 0u && seen) {
                    uint p = pos_s[row];
                    if (t <= p && p - t < rel_win) {
                        if (rel_mode == 0u) {
                            ulong list = ulong(q0 + row) * heads + head;
                            s += rel_a[list * rel_win + (p - t)];
                        } else {
                            ulong qr_off = (ulong(q0 + row) * heads + head) * FS_RD;
                            ulong kr_off = ulong(p - t) * FS_RD;
                            float dot = 0.0f;
                            if (rel_mode == 1u) {
                                device const bfloat *kb = (device const bfloat *)rel_b + kr_off;
                                for (uint d = 0u; d < FS_RD; d++) {
                                    dot += rel_a[qr_off + d] * float(kb[d]);
                                }
                            } else {
                                device const float *kf = (device const float *)rel_b + kr_off;
                                for (uint d = 0u; d < FS_RD; d++) {
                                    dot += rel_a[qr_off + d] * kf[d];
                                }
                            }
                            s += dot;
                        }
                    }
                }
                float top = simd_max(s);
                float m_new = max(m[i], top);
                float safe = (m_new == fs_floor()) ? 0.0f : m_new;
                float alpha = exp(m[i] - safe);
                float weight = exp(s - safe);
                float sum = simd_sum(weight);
                float prev = l[i] * alpha;
                float l_new = prev + sum;
                bool live_l = (as_type<uint>(l_new) & 0x7FFFFFFFu) != 0u;
                odd = odd || !fs_finite(l_new);
                float inv_l = live_l ? (1.0f / l_new) : 0.0f;
                float old_scale = prev * inv_l;
                float w_norm = weight * inv_l;
                w_f32[i] = w_norm;
                w_kr[row * 32u + lane] = bfloat(w_norm);
                l[i] = l_new;
                m[i] = m_new;
                if (lane == 0u) alpha_s[row] = old_scale;
            }
            uint flag = simd_or(odd ? 1u : 0u);
            if (lane == 0u) odd_s[simd] = flag;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint any_odd = odd_s[0] | odd_s[1] | odd_s[2] | odd_s[3]
                         | odd_s[4] | odd_s[5] | odd_s[6] | odd_s[7];
            if (any_odd == 0u) {
                float a0 = alpha_s[qr16 + lr];
                float a1 = alpha_s[qr16 + 8u + lr];
                fs_rescale_mat(o00, a0);
                fs_rescale_mat(o01, a0);
                fs_rescale_mat(o02, a0);
                fs_rescale_mat(o03, a0);
                fs_rescale_mat(o10, a1);
                fs_rescale_mat(o11, a1);
                fs_rescale_mat(o12, a1);
                fs_rescale_mat(o13, a1);

                #pragma unroll
                for (uint k8 = 0u; k8 < FS_BK; k8 += 8u) {
                    simdgroup_bfloat8x8 tw0, tw1, tv0, tv1, tv2, tv3;
                    simdgroup_load(tw0, w_kr + (qr16 + 0u) * 32u + k8, 32u);
                    simdgroup_load(tw1, w_kr + (qr16 + 8u) * 32u + k8, 32u);
                    simdgroup_load(tv0, &kv_s[k8][dc32 + 0u], FS_WIDE);
                    simdgroup_load(tv1, &kv_s[k8][dc32 + 8u], FS_WIDE);
                    simdgroup_load(tv2, &kv_s[k8][dc32 + 16u], FS_WIDE);
                    simdgroup_load(tv3, &kv_s[k8][dc32 + 24u], FS_WIDE);
                    simdgroup_multiply_accumulate(o00, tw0, tv0, o00);
                    simdgroup_multiply_accumulate(o01, tw0, tv1, o01);
                    simdgroup_multiply_accumulate(o02, tw0, tv2, o02);
                    simdgroup_multiply_accumulate(o03, tw0, tv3, o03);
                    simdgroup_multiply_accumulate(o10, tw1, tv0, o10);
                    simdgroup_multiply_accumulate(o11, tw1, tv1, o11);
                    simdgroup_multiply_accumulate(o12, tw1, tv2, o12);
                    simdgroup_multiply_accumulate(o13, tw1, tv3, o13);
                }
            } else {
                // Odd block folds seen keys in f32 through kv_s.
                for (uint i = 0u; i < 4u; i++) {
                    p_s[(sm_row0 + i) * 32u + lane] = w_f32[i];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                threadgroup float *o_s = (threadgroup float *)&kv_s[0][0];
                for (uint half_d = 0u; half_d < 2u; half_d++) {
                    if ((sg_d4 >> 1u) == half_d) {
                        uint d_loc = (sg_d4 & 1u) * 32u;
                        threadgroup float *dst0 = o_s + (qr16 + 0u) * 64u + d_loc;
                        threadgroup float *dst1 = o_s + (qr16 + 8u) * 64u + d_loc;
                        simdgroup_store(o00, dst0 + 0u, 64ul);
                        simdgroup_store(o01, dst0 + 8u, 64ul);
                        simdgroup_store(o02, dst0 + 16u, 64ul);
                        simdgroup_store(o03, dst0 + 24u, 64ul);
                        simdgroup_store(o10, dst1 + 0u, 64ul);
                        simdgroup_store(o11, dst1 + 8u, 64ul);
                        simdgroup_store(o12, dst1 + 16u, 64ul);
                        simdgroup_store(o13, dst1 + 24u, 64ul);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint idx = tid; idx < FS_BQ * 64u; idx += 256u) {
                        uint r = idx >> 6u;
                        uint col = half_d * 64u + (idx & 63u);
                        float acc_v = o_s[idx] * alpha_s[r];
                        if (to_s[r] > from_s[r]) {
                            for (uint tt = 0u; tt < live; tt++) {
                                uint key = k0 + tt;
                                if (key >= from_s[r] && key < to_s[r]) {
                                    ulong vb = (row0 + ulong(tt) * kv_heads) * FS_D + col;
                                    float vv;
                                    if (kv_fmt == 2u) {
                                        uchar raw = ((device const uchar *)values)[vb];
                                        vv = kv_fp8_f4(uchar4(raw)).x;
                                    } else if (kv_fmt == 1u) {
                                        vv = float(((device const bfloat *)values)[vb]);
                                    } else {
                                        vv = ((device const float *)values)[vb];
                                    }
                                    acc_v += p_s[r * 32u + tt] * (vv * 0.25f);
                                }
                            }
                        }
                        o_s[idx] = acc_v;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if ((sg_d4 >> 1u) == half_d) {
                        uint d_loc = (sg_d4 & 1u) * 32u;
                        threadgroup float *src0 = o_s + (qr16 + 0u) * 64u + d_loc;
                        threadgroup float *src1 = o_s + (qr16 + 8u) * 64u + d_loc;
                        simdgroup_load(o00, src0 + 0u, 64ul);
                        simdgroup_load(o01, src0 + 8u, 64ul);
                        simdgroup_load(o02, src0 + 16u, 64ul);
                        simdgroup_load(o03, src0 + 24u, 64ul);
                        simdgroup_load(o10, src1 + 0u, 64ul);
                        simdgroup_load(o11, src1 + 8u, 64ul);
                        simdgroup_load(o12, src1 + 16u, 64ul);
                        simdgroup_load(o13, src1 + 24u, 64ul);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Folds any sink and restores value headroom without overflowing.
        for (uint i = 0u; i < 4u; i++) {
            float f = 1.0f;
            int k_exp = 2;
            uint row = sm_row0 + i;
            uint r = q0 + row;
            float sink = fs_floor();
            if (sink_mode > 0u && r < queries) {
                sink = sinks[sink_mode == 1u ? head : r * heads + head];
            }
            uint sb = as_type<uint>(sink);
            bool off = sb == 0xFF800000u;
            bool seen = r < queries && to_s[row] > from_s[row];
            if (seen && !off && (sb & 0x7F800000u) == 0x7F800000u) {
                // A +inf or NaN sink makes each seen row NaN.
                f = exp(sink) - sink;
            } else if (seen && off && (as_type<uint>(l[i]) & 0x7FFFFFFFu) == 0u) {
                // Seen keys of zero weight and no sink: NaN.
                f = m[i] * l[i];
            } else if (seen && !off) {
                if (l[i] > 0.0f) {
                    float d = (m[i] - sink) + precise::log(l[i]);
                    if (d >= 0.0f) {
                        f = 1.0f / (1.0f + exp(-d));
                    } else if (d < -260.0f) {
                        f = 0.0f;
                        k_exp = 0;
                    } else {
                        int kd = int(ceil(d * FS_LOG2E));
                        int kd1 = kd / 2;
                        float mf = exp(d - float(kd) * FS_LN2);
                        float ed = (d < -104.0f) ? 0.0f : ldexp(ldexp(mf, kd1), kd - kd1);
                        f = mf / (1.0f + ed);
                        k_exp = kd + 2;
                    }
                }
            }
            if (lane == 0u) {
                alpha_s[row] = f;
                pos_s[row] = as_type<uint>(k_exp);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup float *o_s = (threadgroup float *)&kv_s[0][0];
        for (uint half_d = 0u; half_d < 2u; half_d++) {
            if ((sg_d4 >> 1u) == half_d) {
                uint d_loc = (sg_d4 & 1u) * 32u;
                threadgroup float *dst0 = o_s + (qr16 + 0u) * 64u + d_loc;
                threadgroup float *dst1 = o_s + (qr16 + 8u) * 64u + d_loc;
                simdgroup_store(o00, dst0 + 0u, 64ul);
                simdgroup_store(o01, dst0 + 8u, 64ul);
                simdgroup_store(o02, dst0 + 16u, 64ul);
                simdgroup_store(o03, dst0 + 24u, 64ul);
                simdgroup_store(o10, dst1 + 0u, 64ul);
                simdgroup_store(o11, dst1 + 8u, 64ul);
                simdgroup_store(o12, dst1 + 16u, 64ul);
                simdgroup_store(o13, dst1 + 24u, 64ul);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tid; idx < FS_BQ * 16u; idx += 256u) {
                uint r = idx >> 4u;
                uint c = (idx & 15u) << 2u;
                if (r < live_q && slot_s[r] == slot) {
                    float f = alpha_s[r];
                    int k_exp = as_type<int>(pos_s[r]);
                    int k1 = k_exp / 2;
                    int k2 = k_exp - k1;
                    float4 v0 = *(threadgroup const float4 *)(o_s + r * 64u + c) * f;
                    v0 = float4(
                        fs_restore_scalar(v0.x, k_exp, k1, k2),
                        fs_restore_scalar(v0.y, k_exp, k1, k2),
                        fs_restore_scalar(v0.z, k_exp, k1, k2),
                        fs_restore_scalar(v0.w, k_exp, k1, k2));
                    *(device float4 *)(out + (ulong(q0 + r) * heads + head) * FS_D + half_d * 64u + c) =
                        v0;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}
