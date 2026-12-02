constant uint SD_BK = 32u;
constant uint SD_D = 128u;
constant uint SD_PART_STRIDE = SD_D + 4u;
constant uint SD_RD = 16u;
constant uint SD_KR_MAX = 48u;
constant uint SD_NONE = 0xFFFFFFFFu;
constant float SD_LOG2E = 1.4426950408889634f;
constant float SD_LN2 = 0.6931471805599453f;

static inline float sd_neg_inf() {
    return as_type<float>(0xFF800000u);
}

static inline bool sd_finite(float v) {
    return (as_type<uint>(v) & 0x7F800000u) != 0x7F800000u;
}

static inline bool sd_nonzero(float v) {
    return (as_type<uint>(v) & 0x7FFFFFFFu) != 0u;
}

static inline bfloat4 sd_to_bf16(float4 v) {
    bool4 nonfin = (as_type<uint4>(v) & uint4(0x7F800000u)) == uint4(0x7F800000u);
    float4 clamped = clamp(v, float4(-3.38953139e38f), float4(3.38953139e38f));
    return bfloat4(select(clamped, v, nonfin));
}

static inline float4 sd_load_kv4(device const void *src, ulong elem_off, uint kv_bf16) {
    if (kv_bf16 != 0u) {
        return float4(*(device const bfloat4 *)((device const bfloat *)src + elem_off));
    }
    return *(device const float4 *)((device const float *)src + elem_off);
}

static inline float sd_rel_dot(
    threadgroup const float *qr,
    device const void *rel_b,
    uint dist,
    uint rel_mode) {
    ulong off = ulong(dist) * SD_RD;
    float4 q0 = *(threadgroup const float4 *)(qr + 0u);
    float4 q1 = *(threadgroup const float4 *)(qr + 4u);
    float4 q2 = *(threadgroup const float4 *)(qr + 8u);
    float4 q3 = *(threadgroup const float4 *)(qr + 12u);
    if (rel_mode == 1u) {
        device const bfloat *kb = (device const bfloat *)rel_b + off;
        float4 k0 = float4(*(device const bfloat4 *)(kb + 0u));
        float4 k1 = float4(*(device const bfloat4 *)(kb + 4u));
        float4 k2 = float4(*(device const bfloat4 *)(kb + 8u));
        float4 k3 = float4(*(device const bfloat4 *)(kb + 12u));
        return dot(q0, k0) + dot(q1, k1) + dot(q2, k2) + dot(q3, k3);
    }
    device const float *kf = (device const float *)rel_b + off;
    float4 k0 = *(device const float4 *)(kf + 0u);
    float4 k1 = *(device const float4 *)(kf + 4u);
    float4 k2 = *(device const float4 *)(kf + 8u);
    float4 k3 = *(device const float4 *)(kf + 12u);
    return dot(q0, k0) + dot(q1, k1) + dot(q2, k2) + dot(q3, k3);
}

static inline float sd_rel_dot_tg(
    threadgroup const float *qr,
    threadgroup const float *kr) {
    float4 q0 = *(threadgroup const float4 *)(qr + 0u);
    float4 q1 = *(threadgroup const float4 *)(qr + 4u);
    float4 q2 = *(threadgroup const float4 *)(qr + 8u);
    float4 q3 = *(threadgroup const float4 *)(qr + 12u);
    float4 k0 = *(threadgroup const float4 *)(kr + 0u);
    float4 k1 = *(threadgroup const float4 *)(kr + 4u);
    float4 k2 = *(threadgroup const float4 *)(kr + 8u);
    float4 k3 = *(threadgroup const float4 *)(kr + 12u);
    return dot(q0, k0) + dot(q1, k1) + dot(q2, k2) + dot(q3, k3);
}

static inline float sd_load_v_scalar(
    device const void *src,
    uint slot,
    uint kvh,
    uint kv_heads,
    uint kept_mode,
    uint kept_param,
    uint page_shift,
    uint page_mask,
    device const uint *page_table,
    uint key,
    uint col,
    uint kv_fmt) {
    uint kv_row = kv_kept_row(slot, key, kept_mode, kept_param, page_shift, page_mask, page_table);
    ulong elem_off = (ulong(kv_row) * kv_heads + kvh) * SD_D + col;
    if (kv_fmt == 2u) {
        uchar raw = ((device const uchar *)src)[elem_off];
        return kv_fp8_f4(uchar4(raw)).x;
    }
    if (kv_fmt == 1u) {
        return float(((device const bfloat *)src)[elem_off]);
    }
    return ((device const float *)src)[elem_off];
}

static inline float sd_restore_scalar(float v, int k_exp, int k1, int k2) {
    if (k_exp == 0) return v;
    float r0 = ldexp(ldexp(v, k1), k2);
    return sd_finite(v) ? clamp(r0, -FLT_MAX, FLT_MAX) : r0;
}

static inline void sd_sink_scale(
    bool seen,
    float m,
    float l,
    bool sink_on,
    float sink,
    thread float &f,
    thread int &k_exp) {
    f = 1.0f;
    k_exp = 2;
    if (!seen) {
        f = 0.0f;
        k_exp = 0;
        return;
    }
    if (sink_on && !sd_finite(sink)) {
        f = exp(sink) - sink;
        return;
    }
    if (!sink_on && !sd_nonzero(l)) {
        f = m * l;
        return;
    }
    if (sink_on) {
        if (!sd_finite(l)) {
            f = l;
        } else if (l > 0.0f) {
            float d = (m - sink) + precise::log(l);
            if (d >= 0.0f) {
                f = 1.0f / (1.0f + exp(-d));
            } else if (d < -260.0f) {
                f = 0.0f;
                k_exp = 0;
            } else {
                int kd = int(ceil(d * SD_LOG2E));
                int kd1 = kd / 2;
                float mf = exp(d - float(kd) * SD_LN2);
                float ed = (d < -104.0f) ? 0.0f : ldexp(ldexp(mf, kd1), kd - kd1);
                f = mf / (1.0f + ed);
                k_exp = kd + 2;
            }
        } else {
            f = 0.0f;
            k_exp = 0;
        }
    }
}

static inline void sd_store_o(
    threadgroup float *dst,
    thread const simdgroup_float8x8 &o0,
    thread const simdgroup_float8x8 &o1,
    thread const simdgroup_float8x8 &o2,
    thread const simdgroup_float8x8 &o3,
    thread const simdgroup_float8x8 &o4,
    thread const simdgroup_float8x8 &o5,
    thread const simdgroup_float8x8 &o6,
    thread const simdgroup_float8x8 &o7) {
    simdgroup_store(o0, dst + 0u, SD_D);
    simdgroup_store(o1, dst + 8u, SD_D);
    simdgroup_store(o2, dst + 16u, SD_D);
    simdgroup_store(o3, dst + 24u, SD_D);
    simdgroup_store(o4, dst + 32u, SD_D);
    simdgroup_store(o5, dst + 40u, SD_D);
    simdgroup_store(o6, dst + 48u, SD_D);
    simdgroup_store(o7, dst + 56u, SD_D);
}

static inline void sd_load_o(
    threadgroup const float *src,
    thread simdgroup_float8x8 &o0,
    thread simdgroup_float8x8 &o1,
    thread simdgroup_float8x8 &o2,
    thread simdgroup_float8x8 &o3,
    thread simdgroup_float8x8 &o4,
    thread simdgroup_float8x8 &o5,
    thread simdgroup_float8x8 &o6,
    thread simdgroup_float8x8 &o7) {
    simdgroup_load(o0, src + 0u, SD_D);
    simdgroup_load(o1, src + 8u, SD_D);
    simdgroup_load(o2, src + 16u, SD_D);
    simdgroup_load(o3, src + 24u, SD_D);
    simdgroup_load(o4, src + 32u, SD_D);
    simdgroup_load(o5, src + 40u, SD_D);
    simdgroup_load(o6, src + 48u, SD_D);
    simdgroup_load(o7, src + 56u, SD_D);
}

template <uint BQ, bool CHECK_V>
static inline bool sd_stage_kv(
    threadgroup bfloat dst[SD_BK][SD_D],
    device const void *src,
    uint slot,
    uint kvh,
    uint kv_heads,
    uint kept_mode,
    uint kept_param,
    uint page_shift,
    uint page_mask,
    device const uint *page_table,
    uint k0,
    uint live,
    uint kv_fmt,
    uint tid) {
    constexpr uint NSG = BQ / 4u;
    bool odd = false;
    if (kv_fmt != 0u) {
        // 16 threads per row x 8 elements = 2 rows/simdgroup.
        constexpr uint STEP = NSG * 2u;
        uint d8 = (tid & 15u) << 3u;
        uint t0 = tid >> 4u;
        #pragma unroll
        for (uint t = t0; t < SD_BK; t += STEP) {
            ulong2 out8 = ulong2(0ul);
            if (t < live) {
                uint kv_row = kv_kept_row(slot, k0 + t, kept_mode, kept_param, page_shift, page_mask, page_table);
                ulong off = (ulong(kv_row) * kv_heads + kvh) * SD_D + d8;
                out8 = kv_load8_bf16<CHECK_V>(src, off, kv_fmt, odd);
            }
            *(threadgroup ulong2 *)(&dst[t][d8]) = out8;
        }
        return odd;
    }
    uint d = (tid & 31u) << 2u;
    uint t0 = tid >> 5u;
    #pragma unroll
    for (uint t = t0; t < SD_BK; t += NSG) {
        bfloat4 v = bfloat4(0.0bf);
        if (t < live) {
            uint kv_row = kv_kept_row(slot, k0 + t, kept_mode, kept_param, page_shift, page_mask, page_table);
            ulong base = ulong(kv_row) * kv_heads + kvh;
            float4 raw = *(device const float4 *)((device const float *)src + base * SD_D + d);
            if constexpr (CHECK_V) {
                odd = odd || any((as_type<uint4>(raw) & uint4(0x7F800000u)) == uint4(0x7F800000u));
                v = sd_to_bf16(raw * 0.25f);
            } else {
                v = sd_to_bf16(raw);
            }
        }
        *(threadgroup bfloat4 *)(&dst[t][d]) = v;
    }
    return odd;
}

// Shared-KV split-K multi-row decode attention with sinks and fused rel_proj.
template <uint BQ>
static inline void sunk_dec_body(
    device const float *q,
    device const void *k,
    device const void *values,
    device const uint *slots,
    device const uint *positions,
    device const float *sinks,
    device const float *rel_a,
    device const void *rel_b,
    device float *out,
    float scale,
    uint rows,
    uint keys,
    uint heads,
    uint kv_heads,
    uint before,
    uint after,
    uint sink_mode,
    uint rel_win,
    uint kept,
    uint rel_mode,
    uint splits,
    uint kv_fmt,
    uint q_step,
    device const uint *page_table,
    uint kept_mode,
    uint kept_param,
    uint page_shift,
    uint page_mask,
    uint tg_x,
    uint tid,
    threadgroup bfloat q_s[BQ][SD_D],
    threadgroup bfloat kv_s[SD_BK][SD_D],
    threadgroup float p_s[BQ][SD_BK],
    threadgroup bfloat w_s[BQ][SD_BK],
    threadgroup float qr_s[BQ][SD_RD],
    threadgroup float kr_s[SD_KR_MAX][SD_RD],
    threadgroup float m_s[BQ],
    threadgroup float l_s[BQ],
    threadgroup float alpha_s[BQ],
    threadgroup uint from_s[BQ],
    threadgroup uint to_s[BQ],
    threadgroup uint pos_s[BQ],
    threadgroup uint slot_s[BQ],
    threadgroup uint list_s[BQ],
    threadgroup uint seen_s[BQ],
    threadgroup uint odd_s[8]) {
    constexpr uint NSG = BQ / 4u;
    constexpr uint THREADS = NSG * 32u;

    uint gqa = heads / kv_heads;
    uint q_tot = rows * gqa;
    uint q_blks = (q_tot + q_step - 1u) / q_step;
    uint sp = tg_x % splits;
    uint blk_id = tg_x / splits;
    uint q_blk = blk_id % q_blks;
    uint kvh = blk_id / q_blks;
    uint q0 = q_blk * q_step;
    uint live_q = (q0 < q_tot) ? min(q_step, q_tot - q0) : 0u;
    if (live_q == 0u) return;

    uint simd = tid >> 5u;
    uint lane = tid & 31u;
    uint sg_q = simd >> 1u;
    uint sg_d = simd & 1u;
    uint qr8 = sg_q * 8u;
    uint kc16 = sg_d * 16u;
    uint dc64 = sg_d * 64u;
    uint sm_row0 = simd * 4u;
    uint lr = ((lane >> 2u) & 4u) + ((lane >> 1u) & 3u);

    if (tid < BQ) {
        if (tid < live_q) {
            uint qi = q0 + tid;
            uint row = qi / gqa;
            uint head = kvh * gqa + (qi % gqa);
            slot_s[tid] = slots[row];
            pos_s[tid] = positions[row];
            list_s[tid] = row * heads + head;
        } else {
            slot_s[tid] = SD_NONE;
            pos_s[tid] = 0u;
            list_s[tid] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage queries into bfloat16 threadgroup memory.
    {
        uint d = (tid & 31u) << 2u;
        uint r0 = tid >> 5u;
        constexpr uint NSG = BQ / 4u;
        #pragma unroll
        for (uint r = r0; r < BQ; r += NSG) {
            bfloat4 v = bfloat4(0.0bf);
            if (r < live_q) {
                float4 raw = *(device const float4 *)(q + ulong(list_s[r]) * SD_D + d);
                v = sd_to_bf16(raw);
            }
            *(threadgroup bfloat4 *)(&q_s[r][d]) = v;
        }
    }
    if (rel_mode > 0u && tid < BQ * (SD_RD / 4u)) {
        uint r = tid >> 2u;
        uint d = (tid & 3u) << 2u;
        float4 v = float4(0.0f);
        if (r < live_q) {
            v = *(device const float4 *)(rel_a + ulong(list_s[r]) * SD_RD + d);
        }
        *(threadgroup float4 *)(&qr_s[r][d]) = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint slot0 = slot_s[0];
    bool same_slot = true;
    for (uint j = 1u; j < live_q; j++) {
        if (slot_s[j] != slot0) same_slot = false;
    }
    uint max_passes = same_slot ? 1u : live_q;

    for (uint pass = 0u; pass < max_passes; pass++) {
        uint slot = slot_s[pass];
        if (slot != SD_NONE) {
            for (uint j = 0u; j < pass; j++) {
                if (slot_s[j] == slot) slot = SD_NONE;
            }
        }
        if (slot == SD_NONE) continue;

        if (tid < BQ) {
            bool mine = (tid < live_q) && (slot_s[tid] == slot);
            uint p = mine ? pos_s[tid] : 0u;
            uint from = (p > before) ? (p - before) : 0u;
            uint to = (p < keys && (keys - p - 1u) > after) ? (p + after + 1u) : keys;
            from_s[tid] = mine ? from : 0u;
            to_s[tid] = mine ? to : 0u;
            m_s[tid] = sd_neg_inf();
            l_s[tid] = 0.0f;
            seen_s[tid] = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint lo = keys;
        uint hi = 0u;
        uint min_pos = 0xFFFFFFFFu;
        uint max_pos = 0u;
        for (uint r = 0u; r < live_q; r++) {
            if (to_s[r] > from_s[r]) {
                lo = min(lo, from_s[r]);
                hi = max(hi, to_s[r]);
                min_pos = min(min_pos, pos_s[r]);
                max_pos = max(max_pos, pos_s[r]);
            }
        }

        uint n_tiles = (hi > lo) ? ((hi - lo + SD_BK - 1u) / SD_BK) : 0u;
        uint tiles_per_sp = (n_tiles + splits - 1u) / splits;
        uint t_start = sp * tiles_per_sp;
        uint t_end = min(t_start + tiles_per_sp, n_tiles);

        simdgroup_float8x8 o0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 o1 = o0, o2 = o0, o3 = o0;
        simdgroup_float8x8 o4 = o0, o5 = o0, o6 = o0, o7 = o0;
        bool q_live_sg = (qr8 < live_q);

        for (uint ti = t_start; ti < t_end; ti++) {
            uint k0 = lo + ti * SD_BK;
            uint live = min(SD_BK, hi - k0);
            sd_stage_kv<BQ, false>(kv_s, k, slot, kvh, kv_heads, kept_mode, kept_param, page_shift, page_mask, page_table, k0, live, kv_fmt, tid);
            bool any_rel = (rel_win > 0u) && (max_pos >= k0) &&
                (min_pos < k0 + SD_BK || (min_pos - (k0 + SD_BK - 1u)) < rel_win);
            int base_d = 0;
            bool staged_kr = false;
            if (rel_mode > 0u && any_rel && (max_pos - min_pos) < 16u) {
                int d_lo = int(min_pos) - int(k0 + live - 1u);
                int d_hi = int(max_pos) - int(k0);
                base_d = max(0, d_lo);
                int end_d = min(int(rel_win) - 1, d_hi);
                uint span = (end_d >= base_d) ? uint(end_d - base_d + 1) : 0u;
                if (span > 0u && span <= SD_KR_MAX) {
                    staged_kr = true;
                    for (uint i = tid; i < span * (SD_RD / 4u); i += THREADS) {
                        uint row_d = i >> 2u;
                        uint c = (i & 3u) << 2u;
                        ulong off = ulong(uint(base_d) + row_d) * SD_RD + c;
                        float4 v = (rel_mode == 1u)
                            ? float4(*(device const bfloat4 *)((device const bfloat *)rel_b + off))
                            : *(device const float4 *)((device const float *)rel_b + off);
                        *(threadgroup float4 *)(&kr_s[row_d][c]) = v;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (q_live_sg) {
                simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_float8x8 s1 = s0;
                #pragma unroll
                for (uint d = 0u; d < SD_D; d += 8u) {
                    simdgroup_bfloat8x8 ta, tb0, tb1;
                    simdgroup_load(ta, &q_s[qr8][d], SD_D);
                    simdgroup_load(tb0, &kv_s[kc16 + 0u][d], SD_D, ulong2(0ul), true);
                    simdgroup_load(tb1, &kv_s[kc16 + 8u][d], SD_D, ulong2(0ul), true);
                    simdgroup_multiply_accumulate(s0, ta, tb0, s0);
                    simdgroup_multiply_accumulate(s1, ta, tb1, s1);
                }
                simdgroup_store(s0, &p_s[qr8][kc16 + 0u], SD_BK);
                simdgroup_store(s1, &p_s[qr8][kc16 + 8u], SD_BK);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float w_f32[4];
            bool odd = false;
            #pragma unroll
            for (uint ri = 0u; ri < 4u; ri++) {
                uint r = sm_row0 + ri;
                uint kp = k0 + lane;
                bool active_row = (r < live_q) && (to_s[r] > from_s[r]);
                bool seen = active_row && (lane < live) && (kp >= from_s[r]) && (kp < to_s[r]);
                float score = sd_neg_inf();
                if (seen) {
                    score = p_s[r][lane] * scale;
                    if (any_rel) {
                        uint p = pos_s[r];
                        if (kp <= p && (p - kp) < rel_win) {
                            uint dist = p - kp;
                            if (rel_mode == 0u) {
                                score += rel_a[ulong(list_s[r]) * rel_win + dist];
                            } else if (staged_kr) {
                                score += sd_rel_dot_tg(&qr_s[r][0], &kr_s[dist - uint(base_d)][0]);
                            } else {
                                score += sd_rel_dot(&qr_s[r][0], rel_b, dist, rel_mode);
                            }
                        }
                    }
                }
                bool any_seen = simd_any(seen);
                if (!any_seen) {
                    w_f32[ri] = 0.0f;
                    w_s[r][lane] = bfloat(0.0bf);
                    if (lane == 0u) alpha_s[r] = 1.0f;
                    continue;
                }
                float top = simd_max(score);
                float m_old = m_s[r];
                float l_old = l_s[r];
                float m_new = max(m_old, top);
                float safe = (as_type<uint>(m_new) == 0xFF800000u) ? 0.0f : m_new;
                float alpha = exp(m_old - safe);
                float weight = seen ? exp(score - safe) : 0.0f;
                float psum = simd_sum(weight);
                float prev = l_old * alpha;
                float l_new = prev + psum;
                bool live_l = sd_nonzero(l_new);
                odd = odd || !sd_finite(l_new);
                float inv_l = live_l ? (1.0f / l_new) : 0.0f;
                float old_scale = prev * inv_l;
                float w_norm = weight * inv_l;
                w_f32[ri] = w_norm;
                w_s[r][lane] = bfloat(w_norm);
                if (lane == 0u) {
                    m_s[r] = m_new;
                    l_s[r] = l_new;
                    alpha_s[r] = old_scale;
                    seen_s[r] = 1u;
                }
            }
            odd = sd_stage_kv<BQ, true>(kv_s, values, slot, kvh, kv_heads, kept_mode, kept_param, page_shift, page_mask, page_table, k0, live, kv_fmt, tid) || odd;
            uint flag = simd_or(odd ? 1u : 0u);
            if (lane == 0u) odd_s[simd] = flag;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint any_odd = 0u;
            #pragma unroll
            for (uint s = 0u; s < NSG; s++) {
                any_odd |= odd_s[s];
            }
            if (any_odd == 0u) {
                if (q_live_sg) {
                    float a = alpha_s[qr8 + lr];
                    o0.thread_elements()[0] *= a; o0.thread_elements()[1] *= a;
                    o1.thread_elements()[0] *= a; o1.thread_elements()[1] *= a;
                    o2.thread_elements()[0] *= a; o2.thread_elements()[1] *= a;
                    o3.thread_elements()[0] *= a; o3.thread_elements()[1] *= a;
                    o4.thread_elements()[0] *= a; o4.thread_elements()[1] *= a;
                    o5.thread_elements()[0] *= a; o5.thread_elements()[1] *= a;
                    o6.thread_elements()[0] *= a; o6.thread_elements()[1] *= a;
                    o7.thread_elements()[0] *= a; o7.thread_elements()[1] *= a;
                    #pragma unroll
                    for (uint k8 = 0u; k8 < SD_BK; k8 += 8u) {
                        simdgroup_bfloat8x8 tw, tv0, tv1, tv2, tv3, tv4, tv5, tv6, tv7;
                        simdgroup_load(tw, &w_s[qr8][k8], SD_BK);
                        simdgroup_load(tv0, &kv_s[k8][dc64 + 0u], SD_D);
                        simdgroup_load(tv1, &kv_s[k8][dc64 + 8u], SD_D);
                        simdgroup_load(tv2, &kv_s[k8][dc64 + 16u], SD_D);
                        simdgroup_load(tv3, &kv_s[k8][dc64 + 24u], SD_D);
                        simdgroup_load(tv4, &kv_s[k8][dc64 + 32u], SD_D);
                        simdgroup_load(tv5, &kv_s[k8][dc64 + 40u], SD_D);
                        simdgroup_load(tv6, &kv_s[k8][dc64 + 48u], SD_D);
                        simdgroup_load(tv7, &kv_s[k8][dc64 + 56u], SD_D);
                        simdgroup_multiply_accumulate(o0, tw, tv0, o0);
                        simdgroup_multiply_accumulate(o1, tw, tv1, o1);
                        simdgroup_multiply_accumulate(o2, tw, tv2, o2);
                        simdgroup_multiply_accumulate(o3, tw, tv3, o3);
                        simdgroup_multiply_accumulate(o4, tw, tv4, o4);
                        simdgroup_multiply_accumulate(o5, tw, tv5, o5);
                        simdgroup_multiply_accumulate(o6, tw, tv6, o6);
                        simdgroup_multiply_accumulate(o7, tw, tv7, o7);
                    }
                }
            } else {
                // Non-finite V or weight: fold seen keys in f32.
                #pragma unroll
                for (uint ri = 0u; ri < 4u; ri++) {
                    p_s[sm_row0 + ri][lane] = w_f32[ri];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                threadgroup float *scratch = (threadgroup float *)&kv_s[0][0];
                for (uint qh = 0u; qh < BQ / 16u; qh++) {
                    if ((sg_q >> 1u) == qh) {
                        sd_store_o(scratch + (sg_q & 1u) * 8u * SD_D + dc64, o0, o1, o2, o3, o4, o5, o6, o7);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint idx = tid; idx < 16u * SD_D; idx += THREADS) {
                        uint r = qh * 16u + (idx >> 7u);
                        uint col = idx & 127u;
                        float acc_v = scratch[idx] * alpha_s[r];
                        if (r < live_q && to_s[r] > from_s[r]) {
                            for (uint tt = 0u; tt < live; tt++) {
                                uint key = k0 + tt;
                                if (key >= from_s[r] && key < to_s[r]) {
                                    float vv = sd_load_v_scalar(
                                        values, slot, kvh, kv_heads, kept_mode, kept_param, page_shift, page_mask, page_table, key, col, kv_fmt);
                                    acc_v += p_s[r][tt] * (vv * 0.25f);
                                }
                            }
                        }
                        scratch[idx] = acc_v;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if ((sg_q >> 1u) == qh) {
                        sd_load_o(scratch + (sg_q & 1u) * 8u * SD_D + dc64, o0, o1, o2, o3, o4, o5, o6, o7);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Write split partials or sink-folded output via kv_s scratch.
        threadgroup float *o_s = (threadgroup float *)&kv_s[0][0];
        for (uint qh = 0u; qh < BQ / 16u; qh++) {
            if ((sg_q >> 1u) == qh) {
                sd_store_o(o_s + (sg_q & 1u) * 8u * SD_D + dc64, o0, o1, o2, o3, o4, o5, o6, o7);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint idx = tid; idx < 16u * (SD_D / 4u); idx += THREADS) {
                uint r_loc = idx >> 5u;
                uint c = (idx & 31u) << 2u;
                uint r = qh * 16u + r_loc;
                if (r >= live_q || slot_s[r] != slot) continue;
                uint list = list_s[r];
                float4 ov = *(threadgroup const float4 *)(o_s + r_loc * SD_D + c);
                if (splits > 1u) {
                    ulong pbase = (ulong(list) * splits + sp) * ulong(SD_PART_STRIDE);
                    if (c == 0u) {
                        bool live_l = sd_nonzero(l_s[r]);
                        float m_out = live_l ? m_s[r] : (seen_s[r] != 0u ? (m_s[r] * l_s[r]) : sd_neg_inf());
                        out[pbase + 0u] = m_out;
                        out[pbase + 1u] = l_s[r];
                    }
                    *(device float4 *)(out + pbase + 4u + c) = ov;
                } else {
                    float m = m_s[r];
                    float l = l_s[r];
                    bool seen = (seen_s[r] != 0u);
                    float sink = sd_neg_inf();
                    if (sink_mode == 1u) {
                        sink = sinks[list % heads];
                    } else if (sink_mode == 2u) {
                        sink = sinks[list];
                    }
                    uint sb = as_type<uint>(sink);
                    bool sink_on = (sink_mode > 0u) && (sb != 0xFF800000u);
                    float f;
                    int k_exp;
                    sd_sink_scale(seen, m, l, sink_on, sink, f, k_exp);
                    int k1 = k_exp / 2;
                    int k2 = k_exp - k1;
                    float4 v0 = ov * f;
                    float4 res = float4(
                        sd_restore_scalar(v0.x, k_exp, k1, k2),
                        sd_restore_scalar(v0.y, k_exp, k1, k2),
                        sd_restore_scalar(v0.z, k_exp, k1, k2),
                        sd_restore_scalar(v0.w, k_exp, k1, k2));
                    *(device float4 *)(out + ulong(list) * SD_D + c) = res;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

#define SUNK_DEC_ENTRY(NAME, BQ)                                             \
    kernel void NAME(                                                        \
        device const float *q [[buffer(0)]],                                 \
        device const void *k [[buffer(1)]],                                  \
        device const void *values [[buffer(2)]],                             \
        device const uint *slots [[buffer(3)]],                              \
        device const uint *positions [[buffer(4)]],                          \
        device const float *sinks [[buffer(5)]],                             \
        device const float *rel_a [[buffer(6)]],                             \
        device const void *rel_b [[buffer(7)]],                              \
        device float *out [[buffer(8)]],                                     \
        constant float &scale [[buffer(9)]],                                 \
        constant uint &rows [[buffer(10)]],                                  \
        constant uint &keys [[buffer(11)]],                                  \
        constant uint &heads [[buffer(12)]],                                 \
        constant uint &kv_heads [[buffer(13)]],                              \
        constant uint &before [[buffer(14)]],                                \
        constant uint &after [[buffer(15)]],                                 \
        constant uint &sink_mode [[buffer(16)]],                             \
        constant uint &rel_win [[buffer(17)]],                               \
        constant uint &kept [[buffer(18)]],                                  \
        constant uint &rel_mode [[buffer(19)]],                              \
        constant uint &splits [[buffer(20)]],                                \
        constant uint &kv_fmt [[buffer(21)]],                                \
        constant uint &q_step [[buffer(22)]],                                \
        device const uint *page_table [[buffer(23)]],                        \
        constant uint &kept_mode [[buffer(24)]],                             \
        constant uint &kept_param [[buffer(25)]],                            \
        constant uint &page_shift [[buffer(26)]],                            \
        constant uint &page_mask [[buffer(27)]],                             \
        uint3 tg [[threadgroup_position_in_grid]],                           \
        uint tid [[thread_index_in_threadgroup]]) {                          \
        alignas(16) threadgroup bfloat q_s[BQ][SD_D];                        \
        alignas(16) threadgroup bfloat kv_s[SD_BK][SD_D];                    \
        alignas(16) threadgroup float p_s[BQ][SD_BK];                        \
        alignas(16) threadgroup bfloat w_s[BQ][SD_BK];                       \
        alignas(16) threadgroup float qr_s[BQ][SD_RD];                       \
        alignas(16) threadgroup float kr_s[SD_KR_MAX][SD_RD];                \
        threadgroup float m_s[BQ];                                           \
        threadgroup float l_s[BQ];                                           \
        threadgroup float alpha_s[BQ];                                       \
        threadgroup uint from_s[BQ];                                         \
        threadgroup uint to_s[BQ];                                           \
        threadgroup uint pos_s[BQ];                                          \
        threadgroup uint slot_s[BQ];                                         \
        threadgroup uint list_s[BQ];                                         \
        threadgroup uint seen_s[BQ];                                         \
        threadgroup uint odd_s[8];                                           \
        sunk_dec_body<BQ>(                                                   \
            q, k, values, slots, positions, sinks, rel_a, rel_b, out,        \
            scale, rows, keys, heads, kv_heads, before, after,               \
            sink_mode, rel_win, kept, rel_mode, splits, kv_fmt, q_step,      \
            page_table, kept_mode, kept_param, page_shift, page_mask,        \
            tg.x, tid,                                                       \
            q_s, kv_s, p_s, w_s, qr_s, kr_s, m_s, l_s, alpha_s,              \
            from_s, to_s, pos_s, slot_s, list_s, seen_s, odd_s);             \
    }

SUNK_DEC_ENTRY(sunk_dec_metal_q16, 16u)
SUNK_DEC_ENTRY(sunk_dec_metal_q32, 32u)

// Merges split-K partials with optional sinks into final output.
kernel void sunk_dec_metal_reduce(
    device const float *parts [[buffer(0)]],
    device const float *sinks [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant uint &lists [[buffer(3)]],
    constant uint &heads [[buffer(4)]],
    constant uint &splits [[buffer(5)]],
    constant uint &sink_mode [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    uint list = tg.x;
    if (list >= lists || tid >= SD_D) return;
    ulong stride = ulong(SD_PART_STRIDE);
    ulong base = ulong(list) * splits * stride;

    float sink = sd_neg_inf();
    if (sink_mode == 1u) {
        sink = sinks[list % heads];
    } else if (sink_mode == 2u) {
        sink = sinks[list];
    }
    uint sb = as_type<uint>(sink);
    bool sink_on = (sink_mode > 0u) && (sb != 0xFF800000u);

    float best_k = sd_neg_inf();
    float hole = 0.0f;
    bool any_live = false;
    bool any_hit = false;
    for (uint s = 0u; s < splits; s++) {
        ulong p = base + ulong(s) * stride;
        float m = parts[p + 0u];
        float l = parts[p + 1u];
        if (sd_nonzero(l)) {
            best_k = max(best_k, m);
            any_live = true;
            any_hit = true;
        } else if (as_type<uint>(m) != 0xFF800000u) {
            any_hit = true;
            hole += m;
        }
    }

    if (!any_hit) {
        out[ulong(list) * SD_D + tid] = 0.0f;
        return;
    }

    float denom_k = 0.0f;
    if (any_live) {
        for (uint s = 0u; s < splits; s++) {
            ulong p = base + ulong(s) * stride;
            float l = parts[p + 1u];
            if (sd_nonzero(l)) {
                denom_k += l * exp(parts[p + 0u] - best_k);
            }
        }
    }
    float inv_k = sd_nonzero(denom_k) ? (1.0f / denom_k) : (sink_on ? 1.0f : hole);
    float sum_k = 0.0f;
    for (uint s = 0u; s < splits; s++) {
        ulong p = base + ulong(s) * stride;
        float l = parts[p + 1u];
        bool live = sd_nonzero(l);
        float share = live ? exp(parts[p + 0u] - best_k) : 1.0f;
        sum_k += parts[p + 4u + tid] * ((l * share) * inv_k);
    }

    float f;
    int k_exp;
    sd_sink_scale(any_hit, best_k, denom_k, sink_on, sink, f, k_exp);
    int k1 = k_exp / 2;
    int k2 = k_exp - k1;
    out[ulong(list) * SD_D + tid] = sd_restore_scalar(sum_k * f, k_exp, k1, k2);
}
