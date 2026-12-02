#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

constant uint BM_THREADS = 128u;

enum BmKind : uint {
    BM_MXFP8 = 0u,
    BM_Q8_0 = 1u,
    BM_INT4_G32 = 2u,
    BM_Q4_0 = 3u,
};

// Packed uint2 E4M3 to half4 decode.
static inline half4 bm_e4m3_4(uchar4 raw) {
    uint2 u = uint2(uint(raw.x) | (uint(raw.y) << 16u), uint(raw.z) | (uint(raw.w) << 16u));
    uint2 s = (u & 0x00800080u) << 8u;
    uint2 m = u & 0x007F007Fu;
    half4 norm = as_type<half4>(s | ((m << 7u) + 0x20002000u));
    half4 sub = as_type<half4>(s | 0x40004000u | m) - as_type<half4>(s | 0x40004000u);
    return select(norm, sub, abs(norm) < half4(0.015625h));
}

template <uint KIND>
static inline void bm_decode8(
    device const uchar *b,
    uint lane_sub,
    thread float &scale,
    thread half4 &wa,
    thread half4 &wb) {
    if constexpr (KIND == BM_MXFP8) {
        scale = as_type<float>(uint(b[0]) << 23u);
        uint sub = lane_sub * 8u;
        uchar4 c0 = uchar4(*(device const packed_uchar4 *)(b + 1u + sub));
        uchar4 c1 = uchar4(*(device const packed_uchar4 *)(b + 5u + sub));
        wa = bm_e4m3_4(c0);
        wb = bm_e4m3_4(c1);
    } else if constexpr (KIND == BM_Q8_0) {
        scale = float(*(device const half *)b);
        uint sub = lane_sub * 8u;
        char4 c0 = char4(*(device const packed_char4 *)(b + 2u + sub));
        char4 c1 = char4(*(device const packed_char4 *)(b + 6u + sub));
        wa = half4(c0);
        wb = half4(c1);
    } else if constexpr (KIND == BM_INT4_G32) {
        scale = float(*(device const half *)b);
        ushort2 raw2 = *(device const packed_ushort2 *)(b + 2u + lane_sub * 4u);
        ushort2 lo0 = ushort2(raw2.x & 0xFu, (raw2.x >> 4u) & 0xFu) | ushort2(0x6400u);
        ushort2 hi0 = ushort2((raw2.x >> 8u) & 0xFu, raw2.x >> 12u) | ushort2(0x6400u);
        ushort2 lo1 = ushort2(raw2.y & 0xFu, (raw2.y >> 4u) & 0xFu) | ushort2(0x6400u);
        ushort2 hi1 = ushort2((raw2.y >> 8u) & 0xFu, raw2.y >> 12u) | ushort2(0x6400u);
        wa = half4(as_type<half2>(lo0), as_type<half2>(hi0)) - half4(1032.0h);
        wb = half4(as_type<half2>(lo1), as_type<half2>(hi1)) - half4(1032.0h);
    } else {
        // Low nibbles hold elements 0..15, high hold 16..31.
        scale = float(*(device const half *)b);
        uint hi = lane_sub >> 1u;
        uint boff = (lane_sub & 1u) * 8u;
        ushort2 r0 = *(device const packed_ushort2 *)(b + 2u + boff);
        ushort2 r1 = *(device const packed_ushort2 *)(b + 6u + boff);
        ushort2 q0 = hi ? (r0 >> 4u) : r0;
        ushort2 q1 = hi ? (r1 >> 4u) : r1;
        ushort2 lo0 = ushort2(q0.x & 0xFu, (q0.x >> 8u) & 0xFu) | ushort2(0x6400u);
        ushort2 hi0 = ushort2(q0.y & 0xFu, (q0.y >> 8u) & 0xFu) | ushort2(0x6400u);
        ushort2 lo1 = ushort2(q1.x & 0xFu, (q1.x >> 8u) & 0xFu) | ushort2(0x6400u);
        ushort2 hi1 = ushort2(q1.y & 0xFu, (q1.y >> 8u) & 0xFu) | ushort2(0x6400u);
        wa = half4(as_type<half2>(lo0), as_type<half2>(hi0)) - half4(1032.0h);
        wb = half4(as_type<half2>(lo1), as_type<half2>(hi1)) - half4(1032.0h);
    }
}

// Unpacks 8 Q4_0 bytes into low and high halves.
static inline void bm_q4_unpack8(
    ushort2 r0,
    ushort2 r1,
    thread half4 &lo_a,
    thread half4 &lo_b,
    thread half4 &hi_a,
    thread half4 &hi_b) {
    ushort2 l0 = ushort2(r0.x & 0xFu, (r0.x >> 8u) & 0xFu) | ushort2(0x6400u);
    ushort2 l1 = ushort2(r0.y & 0xFu, (r0.y >> 8u) & 0xFu) | ushort2(0x6400u);
    ushort2 l2 = ushort2(r1.x & 0xFu, (r1.x >> 8u) & 0xFu) | ushort2(0x6400u);
    ushort2 l3 = ushort2(r1.y & 0xFu, (r1.y >> 8u) & 0xFu) | ushort2(0x6400u);
    lo_a = half4(as_type<half2>(l0), as_type<half2>(l1)) - half4(1032.0h);
    lo_b = half4(as_type<half2>(l2), as_type<half2>(l3)) - half4(1032.0h);

    ushort2 s0 = r0 >> 4u;
    ushort2 s1 = r1 >> 4u;
    ushort2 h0 = ushort2(s0.x & 0xFu, (s0.x >> 8u) & 0xFu) | ushort2(0x6400u);
    ushort2 h1 = ushort2(s0.y & 0xFu, (s0.y >> 8u) & 0xFu) | ushort2(0x6400u);
    ushort2 h2 = ushort2(s1.x & 0xFu, (s1.x >> 8u) & 0xFu) | ushort2(0x6400u);
    ushort2 h3 = ushort2(s1.y & 0xFu, (s1.y >> 8u) & 0xFu) | ushort2(0x6400u);
    hi_a = half4(as_type<half2>(h0), as_type<half2>(h1)) - half4(1032.0h);
    hi_b = half4(as_type<half2>(h2), as_type<half2>(h3)) - half4(1032.0h);
}

template <uint KIND>
static inline constexpr uint bm_block_bytes() {
    if constexpr (KIND == BM_MXFP8) return 33u;
    else if constexpr (KIND == BM_Q8_0) return 34u;
    else return 18u;
}

static inline void bm_q4_half(
    device const uchar *bp,
    uint boff_in,
    thread float &sc,
    thread float4 &fla,
    thread float4 &flb,
    thread float4 &fha,
    thread float4 &fhb) {
    sc = float(*(device const half *)bp);
    ushort2 r0q = *(device const packed_ushort2 *)(bp + boff_in);
    ushort2 r1q = *(device const packed_ushort2 *)(bp + boff_in + 4u);
    half4 la, lb, ha, hb;
    bm_q4_unpack8(r0q, r1q, la, lb, ha, hb);
    fla = float4(la);
    flb = float4(lb);
    fha = float4(ha);
    fhb = float4(hb);
}

// NC output columns per warp, MT rows per tile.
template <uint KIND, uint MT, uint NC>
static inline void bm_dec_body(
    device const float *x,
    device const uchar *w,
    device float *out,
    uint m,
    uint n,
    uint k,
    uint2 tg,
    uint tid) {
    constexpr uint BB = bm_block_bytes<KIND>();
    constexpr uint BLK_STRIDE = (KIND == BM_Q4_0) ? 16u : 8u;
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint col0 = (tg.x * 4u + sg) * NC;
    uint r0 = tg.y * MT;
    if (col0 >= n || r0 >= m) return;

    uint nblk = k >> 5u;
    ulong row_bytes = ulong(nblk) * ulong(BB);
    uint b0 = (KIND == BM_Q4_0) ? (lane >> 1u) : (lane >> 2u);
    uint lane_sub = (KIND == BM_Q4_0) ? (lane & 1u) : (lane & 3u);
    uint elem_sub = lane_sub * 8u;
    uint boff_in = 2u + elem_sub;
    device const uchar *p0 = w + ulong(col0) * row_bytes;

    ulong xrow[MT];
    #pragma unroll
    for (uint r = 0u; r < MT; r++) {
        xrow[r] = ulong(min(r0 + r, m - 1u)) * ulong(k);
    }

    float acc[NC][MT];
    #pragma unroll
    for (uint c = 0u; c < NC; c++) {
        #pragma unroll
        for (uint r = 0u; r < MT; r++) {
            acc[c][r] = 0.0f;
        }
    }

    for (uint blk = b0; blk < nblk; blk += BLK_STRIDE) {
        ulong boff = ulong(blk) * ulong(BB);
        uint xoff = (blk << 5u) + elem_sub;

        if constexpr (KIND == BM_Q4_0) {
            uint xoff_hi = xoff + 16u;
            if constexpr (MT <= 2u) {
                float4 xla[MT], xlb[MT], xha[MT], xhb[MT];
                #pragma unroll
                for (uint r = 0u; r < MT; r++) {
                    device const float *xl = x + xrow[r] + ulong(xoff);
                    device const float *xh = x + xrow[r] + ulong(xoff_hi);
                    xla[r] = *(device const float4 *)(xl);
                    xlb[r] = *(device const float4 *)(xl + 4u);
                    xha[r] = *(device const float4 *)(xh);
                    xhb[r] = *(device const float4 *)(xh + 4u);
                }
                #pragma unroll
                for (uint c = 0u; c < NC; c++) {
                    if (c == 0u || col0 + c < n) {
                        float sc;
                        float4 fla, flb, fha, fhb;
                        bm_q4_half(p0 + ulong(c) * row_bytes + boff, boff_in, sc, fla, flb, fha, fhb);
                        #pragma unroll
                        for (uint r = 0u; r < MT; r++) {
                            float d = dot(xla[r], fla) + dot(xlb[r], flb) + dot(xha[r], fha) + dot(xhb[r], fhb);
                            acc[c][r] = fma(sc, d, acc[c][r]);
                        }
                    }
                }
            } else {
                #pragma unroll
                for (uint c = 0u; c < NC; c++) {
                    if (c == 0u || col0 + c < n) {
                        float sc;
                        float4 fla, flb, fha, fhb;
                        bm_q4_half(p0 + ulong(c) * row_bytes + boff, boff_in, sc, fla, flb, fha, fhb);
                        #pragma unroll
                        for (uint r = 0u; r < MT; r++) {
                            device const float *xl = x + xrow[r] + ulong(xoff);
                            device const float *xh = x + xrow[r] + ulong(xoff_hi);
                            float d = dot(*(device const float4 *)(xl), fla)
                                + dot(*(device const float4 *)(xl + 4u), flb)
                                + dot(*(device const float4 *)(xh), fha)
                                + dot(*(device const float4 *)(xh + 4u), fhb);
                            acc[c][r] = fma(sc, d, acc[c][r]);
                        }
                    }
                }
            }
        } else if constexpr (MT <= 2u) {
            float4 xa[MT], xb[MT];
            #pragma unroll
            for (uint r = 0u; r < MT; r++) {
                device const float *xr = x + xrow[r] + ulong(xoff);
                xa[r] = *(device const float4 *)(xr);
                xb[r] = *(device const float4 *)(xr + 4u);
            }
            #pragma unroll
            for (uint c = 0u; c < NC; c++) {
                if (c == 0u || col0 + c < n) {
                    float sc;
                    half4 wa, wb;
                    bm_decode8<KIND>(p0 + ulong(c) * row_bytes + boff, lane_sub, sc, wa, wb);
                    float4 fa = float4(wa);
                    float4 fb = float4(wb);
                    #pragma unroll
                    for (uint r = 0u; r < MT; r++) {
                        acc[c][r] = fma(sc, dot(xa[r], fa) + dot(xb[r], fb), acc[c][r]);
                    }
                }
            }
        } else {
            // Stream x from L1 cache to keep registers unspilled.
            #pragma unroll
            for (uint c = 0u; c < NC; c++) {
                if (c == 0u || col0 + c < n) {
                    float sc;
                    half4 wa, wb;
                    bm_decode8<KIND>(p0 + ulong(c) * row_bytes + boff, lane_sub, sc, wa, wb);
                    float4 fa = float4(wa);
                    float4 fb = float4(wb);
                    #pragma unroll
                    for (uint r = 0u; r < MT; r++) {
                        device const float *xr = x + xrow[r] + ulong(xoff);
                        float4 xa = *(device const float4 *)(xr);
                        float4 xb = *(device const float4 *)(xr + 4u);
                        acc[c][r] = fma(sc, dot(xa, fa) + dot(xb, fb), acc[c][r]);
                    }
                }
            }
        }
    }

    #pragma unroll
    for (uint r = 0u; r < MT; r++) {
        float sums[NC];
        #pragma unroll
        for (uint c = 0u; c < NC; c++) {
            sums[c] = simd_sum(acc[c][r]);
        }
        if (lane == 0u && r0 + r < m) {
            ulong ob = ulong(r0 + r) * ulong(n) + ulong(col0);
            #pragma unroll
            for (uint c = 0u; c < NC; c++) {
                if (c == 0u || col0 + c < n) out[ob + c] = sums[c];
            }
        }
    }
}

// FP32 64-column MMA decode for 3..=8 rows.
template <uint KIND, uint MT>
static inline void bm_mma64_body(
    device const float *x,
    device const uchar *w,
    device float *out,
    uint n,
    uint k,
    uint ks,
    uint2 tg,
    uint tid,
    threadgroup float xs[8][36],
    threadgroup float ws[64][36]) {
    constexpr uint BB = bm_block_bytes<KIND>();
    uint col0_tg = tg.x * 64u;
    if (col0_tg >= n) return;

    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint wc = tid >> 1u;
    uint hblk = tid & 1u;
    uint xr = tid >> 4u;
    uint xc = (tid & 15u) << 1u;
    uint nblk = k >> 5u;
    uint chunk = (nblk + ks - 1u) / ks;
    uint b0 = tg.y * chunk;
    uint b1 = min(nblk, b0 + chunk);
    ulong row_bytes = ulong(nblk) * ulong(BB);
    uint wcol = col0_tg + wc;
    bool w_ok = (wcol < n);
    device const uchar *wp = w + ulong(w_ok ? wcol : (n - 1u)) * row_bytes;

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint blk = b0; blk < b1; blk++) {
        if (blk > b0) threadgroup_barrier(mem_flags::mem_threadgroup);
        uint k_base = blk << 5u;
        float2 xv = (xr < MT)
            ? *(device const float2 *)(x + ulong(xr) * ulong(k) + ulong(k_base + xc))
            : float2(0.0f);
        *(threadgroup float2 *)(&xs[xr][xc]) = xv;

        if (w_ok) {
            device const uchar *b = wp + ulong(blk) * ulong(BB);
            if constexpr (KIND == BM_Q4_0) {
                float sc = float(*(device const half *)b);
                ushort2 r0 = *(device const packed_ushort2 *)(b + 2u + hblk * 8u);
                ushort2 r1 = *(device const packed_ushort2 *)(b + 6u + hblk * 8u);
                half4 la, lb, ha, hb;
                bm_q4_unpack8(r0, r1, la, lb, ha, hb);
                uint lo_off = hblk * 8u;
                uint hi_off = 16u + hblk * 8u;
                *(threadgroup float4 *)(&ws[wc][lo_off]) = float4(la) * sc;
                *(threadgroup float4 *)(&ws[wc][lo_off + 4u]) = float4(lb) * sc;
                *(threadgroup float4 *)(&ws[wc][hi_off]) = float4(ha) * sc;
                *(threadgroup float4 *)(&ws[wc][hi_off + 4u]) = float4(hb) * sc;
            } else {
                float sc0, sc1;
                half4 wa0, wb0, wa1, wb1;
                uint sub0 = hblk * 2u;
                bm_decode8<KIND>(b, sub0, sc0, wa0, wb0);
                bm_decode8<KIND>(b, sub0 + 1u, sc1, wa1, wb1);
                uint off = hblk * 16u;
                *(threadgroup float4 *)(&ws[wc][off]) = float4(wa0) * sc0;
                *(threadgroup float4 *)(&ws[wc][off + 4u]) = float4(wb0) * sc0;
                *(threadgroup float4 *)(&ws[wc][off + 8u]) = float4(wa1) * sc1;
                *(threadgroup float4 *)(&ws[wc][off + 12u]) = float4(wb1) * sc1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_float8x8 ta, tb0, tb1;
            simdgroup_load(ta, &xs[0][kk], 36u);
            simdgroup_load(tb0, &ws[sg * 16u][kk], 36u, ulong2(0, 0), true);
            simdgroup_load(tb1, &ws[sg * 16u + 8u][kk], 36u, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc0, ta, tb0, acc0);
            simdgroup_multiply_accumulate(acc1, ta, tb1, acc1);
        }
    }

    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(acc0, &ws[sg * 16u][0], 36u);
    simdgroup_store(acc1, &ws[sg * 16u + 8u][0], 36u);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    uint c_lane = lane & 7u;
    uint r_base = lane >> 3u;
    device float *dst = out + ulong(tg.y) * ulong(MT) * ulong(n);
    for (uint t = 0u; t < 2u; t++) {
        uint c_out = col0_tg + sg * 16u + t * 8u + c_lane;
        uint wr = sg * 16u + t * 8u;
        if (c_out < n) {
            if (r_base < MT) dst[ulong(r_base) * ulong(n) + ulong(c_out)] = ws[wr + r_base][c_lane];
            if (r_base + 4u < MT) dst[ulong(r_base + 4u) * ulong(n) + ulong(c_out)] = ws[wr + r_base + 4u][c_lane];
        }
    }
}

// Sums `splits` partial `[m, n]` slices into `out[m, n]`.
kernel void bm_reduce(
    device const float *partials [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant uint &total [[buffer(2)]],
    constant uint &splits [[buffer(3)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    uint idx = tg_x * BM_THREADS + tid;
    if (idx >= total) return;
    float sum = partials[idx];
    for (uint s = 1u; s < splits; s++) {
        sum += partials[ulong(s) * ulong(total) + ulong(idx)];
    }
    out[idx] = sum;
}

#define BM_DEF(NAME, KIND, MT, NC) \
kernel void NAME( \
    device const float *x [[buffer(0)]], \
    device const uchar *w [[buffer(1)]], \
    device float *out [[buffer(2)]], \
    constant uint &m [[buffer(3)]], \
    constant uint &n [[buffer(4)]], \
    constant uint &k [[buffer(5)]], \
    uint2 tg [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    bm_dec_body<KIND, MT, NC>(x, w, out, m, n, k, tg, tid); \
}

#define BM_DEF_MMA(NAME, KIND, MT) \
kernel void NAME( \
    device const float *x [[buffer(0)]], \
    device const uchar *w [[buffer(1)]], \
    device float *out [[buffer(2)]], \
    constant uint &m [[buffer(3)]], \
    constant uint &n [[buffer(4)]], \
    constant uint &k [[buffer(5)]], \
    constant uint &ks [[buffer(6)]], \
    uint2 tg [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    (void)m; \
    threadgroup float xs[8][36]; \
    threadgroup float ws[64][36]; \
    bm_mma64_body<KIND, MT>(x, w, out, n, k, ks, tg, tid, xs, ws); \
}

#define BM_FORM(PRE, KIND, NC1) \
    BM_DEF(PRE##_m1, KIND, 1u, NC1) \
    BM_DEF(PRE##_m2, KIND, 2u, 4u) \
    BM_DEF(PRE##_m3, KIND, 3u, 4u) \
    BM_DEF(PRE##_m4, KIND, 4u, 4u) \
    BM_DEF_MMA(PRE##_mma3, KIND, 3u) \
    BM_DEF_MMA(PRE##_mma4, KIND, 4u) \
    BM_DEF_MMA(PRE##_m5, KIND, 5u) \
    BM_DEF_MMA(PRE##_m6, KIND, 6u) \
    BM_DEF_MMA(PRE##_m7, KIND, 7u) \
    BM_DEF_MMA(PRE##_m8, KIND, 8u)

BM_FORM(bm_mxfp8, BM_MXFP8, 4u)
BM_FORM(bm_q8_0, BM_Q8_0, 4u)
BM_DEF(bm_int4_g32_m1_c2, BM_INT4_G32, 1u, 2u)
BM_FORM(bm_int4_g32, BM_INT4_G32, 8u)
BM_DEF(bm_q4_0_m1_c2, BM_Q4_0, 1u, 2u)
BM_FORM(bm_q4_0, BM_Q4_0, 8u)
