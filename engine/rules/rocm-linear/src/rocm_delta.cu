// RDNA 3/3.5 HIP Gated DeltaNet ragged recurrence kernels.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_HIP)

namespace {

constexpr u32 RDL_THREADS = 128u;
constexpr u32 RDL_CHUNK = 8u;
constexpr u32 RDL_DEC_MAX = 16u;

TESSERA_FN u32 rdl_warp_min(u32 v) {
    u32 o;
    o = __shfl_xor(v, 16); v = (o < v) ? o : v;
    o = __shfl_xor(v, 8);  v = (o < v) ? o : v;
    o = __shfl_xor(v, 4);  v = (o < v) ? o : v;
    o = __shfl_xor(v, 2);  v = (o < v) ? o : v;
    o = __shfl_xor(v, 1);  v = (o < v) ? o : v;
    return v;
}

TESSERA_FN float rdl_group_sum1(float x) {
    x += __shfl_xor(x, 4);
    x += __shfl_xor(x, 8);
    x += __shfl_xor(x, 16);
    return x;
}

TESSERA_FN float2 rdl_group_sum2(float2 v) {
    return make_float2(rdl_group_sum1(v.x), rdl_group_sum1(v.y));
}

TESSERA_FN float4 rdl_group_sum4(float4 v) {
    return make_float4(
        rdl_group_sum1(v.x), rdl_group_sum1(v.y),
        rdl_group_sum1(v.z), rdl_group_sum1(v.w));
}

template <u32 I_PER>
TESSERA_FN float2 rdl_step2(
    float2 S[I_PER], const float* k_row, const float* q_row,
    float2 v_in, float fade, float beta, float scale) {
    float2 p0 = make_float2(0.0f, 0.0f);
    float2 p1 = make_float2(0.0f, 0.0f);
#pragma unroll
    for (u32 g = 0u; g < I_PER / 4u; g++) {
        float4 k4 = *reinterpret_cast<const float4*>(k_row + g * 4u);
        u32 b = g * 4u;
        S[b].x *= fade; S[b].y *= fade;
        S[b + 1u].x *= fade; S[b + 1u].y *= fade;
        S[b + 2u].x *= fade; S[b + 2u].y *= fade;
        S[b + 3u].x *= fade; S[b + 3u].y *= fade;
        p0.x = fmaf(S[b].x, k4.x, fmaf(S[b + 1u].x, k4.y, p0.x));
        p0.y = fmaf(S[b].y, k4.x, fmaf(S[b + 1u].y, k4.y, p0.y));
        p1.x = fmaf(S[b + 2u].x, k4.z, fmaf(S[b + 3u].x, k4.w, p1.x));
        p1.y = fmaf(S[b + 2u].y, k4.z, fmaf(S[b + 3u].y, k4.w, p1.y));
    }
    float2 seen = rdl_group_sum2(make_float2(p0.x + p1.x, p0.y + p1.y));
    float2 chg = make_float2((v_in.x - seen.x) * beta, (v_in.y - seen.y) * beta);
    float2 r0 = make_float2(0.0f, 0.0f);
    float2 r1 = make_float2(0.0f, 0.0f);
#pragma unroll
    for (u32 g = 0u; g < I_PER / 4u; g++) {
        float4 k4 = *reinterpret_cast<const float4*>(k_row + g * 4u);
        float4 q4 = *reinterpret_cast<const float4*>(q_row + g * 4u);
        u32 b = g * 4u;
        S[b].x = fmaf(k4.x, chg.x, S[b].x); S[b].y = fmaf(k4.x, chg.y, S[b].y);
        S[b + 1u].x = fmaf(k4.y, chg.x, S[b + 1u].x); S[b + 1u].y = fmaf(k4.y, chg.y, S[b + 1u].y);
        S[b + 2u].x = fmaf(k4.z, chg.x, S[b + 2u].x); S[b + 2u].y = fmaf(k4.z, chg.y, S[b + 2u].y);
        S[b + 3u].x = fmaf(k4.w, chg.x, S[b + 3u].x); S[b + 3u].y = fmaf(k4.w, chg.y, S[b + 3u].y);
        r0.x = fmaf(S[b].x, q4.x, fmaf(S[b + 1u].x, q4.y, r0.x));
        r0.y = fmaf(S[b].y, q4.x, fmaf(S[b + 1u].y, q4.y, r0.y));
        r1.x = fmaf(S[b + 2u].x, q4.z, fmaf(S[b + 3u].x, q4.w, r1.x));
        r1.y = fmaf(S[b + 2u].y, q4.z, fmaf(S[b + 3u].y, q4.w, r1.y));
    }
    float2 rd = rdl_group_sum2(make_float2(r0.x + r1.x, r0.y + r1.y));
    return make_float2(rd.x * scale, rd.y * scale);
}

TESSERA_FN float4 rdl_step4(
    float4 S[16], const float* k_row, const float* q_row,
    float4 v_in, float fade, float beta, float scale) {
    float4 p0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 p1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (u32 g = 0u; g < 4u; g++) {
        float4 k4 = *reinterpret_cast<const float4*>(k_row + g * 4u);
        u32 b = g * 4u;
        S[b].x *= fade; S[b].y *= fade; S[b].z *= fade; S[b].w *= fade;
        S[b + 1u].x *= fade; S[b + 1u].y *= fade; S[b + 1u].z *= fade; S[b + 1u].w *= fade;
        S[b + 2u].x *= fade; S[b + 2u].y *= fade; S[b + 2u].z *= fade; S[b + 2u].w *= fade;
        S[b + 3u].x *= fade; S[b + 3u].y *= fade; S[b + 3u].z *= fade; S[b + 3u].w *= fade;
        p0.x = fmaf(S[b].x, k4.x, fmaf(S[b + 1u].x, k4.y, p0.x));
        p0.y = fmaf(S[b].y, k4.x, fmaf(S[b + 1u].y, k4.y, p0.y));
        p0.z = fmaf(S[b].z, k4.x, fmaf(S[b + 1u].z, k4.y, p0.z));
        p0.w = fmaf(S[b].w, k4.x, fmaf(S[b + 1u].w, k4.y, p0.w));
        p1.x = fmaf(S[b + 2u].x, k4.z, fmaf(S[b + 3u].x, k4.w, p1.x));
        p1.y = fmaf(S[b + 2u].y, k4.z, fmaf(S[b + 3u].y, k4.w, p1.y));
        p1.z = fmaf(S[b + 2u].z, k4.z, fmaf(S[b + 3u].z, k4.w, p1.z));
        p1.w = fmaf(S[b + 2u].w, k4.z, fmaf(S[b + 3u].w, k4.w, p1.w));
    }
    float4 seen = rdl_group_sum4(make_float4(p0.x + p1.x, p0.y + p1.y, p0.z + p1.z, p0.w + p1.w));
    float4 chg = make_float4(
        (v_in.x - seen.x) * beta, (v_in.y - seen.y) * beta,
        (v_in.z - seen.z) * beta, (v_in.w - seen.w) * beta);
    float4 r0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 r1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (u32 g = 0u; g < 4u; g++) {
        float4 k4 = *reinterpret_cast<const float4*>(k_row + g * 4u);
        float4 q4 = *reinterpret_cast<const float4*>(q_row + g * 4u);
        u32 b = g * 4u;
        S[b].x = fmaf(k4.x, chg.x, S[b].x); S[b].y = fmaf(k4.x, chg.y, S[b].y);
        S[b].z = fmaf(k4.x, chg.z, S[b].z); S[b].w = fmaf(k4.x, chg.w, S[b].w);
        S[b + 1u].x = fmaf(k4.y, chg.x, S[b + 1u].x); S[b + 1u].y = fmaf(k4.y, chg.y, S[b + 1u].y);
        S[b + 1u].z = fmaf(k4.y, chg.z, S[b + 1u].z); S[b + 1u].w = fmaf(k4.y, chg.w, S[b + 1u].w);
        S[b + 2u].x = fmaf(k4.z, chg.x, S[b + 2u].x); S[b + 2u].y = fmaf(k4.z, chg.y, S[b + 2u].y);
        S[b + 2u].z = fmaf(k4.z, chg.z, S[b + 2u].z); S[b + 2u].w = fmaf(k4.z, chg.w, S[b + 2u].w);
        S[b + 3u].x = fmaf(k4.w, chg.x, S[b + 3u].x); S[b + 3u].y = fmaf(k4.w, chg.y, S[b + 3u].y);
        S[b + 3u].z = fmaf(k4.w, chg.z, S[b + 3u].z); S[b + 3u].w = fmaf(k4.w, chg.w, S[b + 3u].w);
        r0.x = fmaf(S[b].x, q4.x, fmaf(S[b + 1u].x, q4.y, r0.x));
        r0.y = fmaf(S[b].y, q4.x, fmaf(S[b + 1u].y, q4.y, r0.y));
        r0.z = fmaf(S[b].z, q4.x, fmaf(S[b + 1u].z, q4.y, r0.z));
        r0.w = fmaf(S[b].w, q4.x, fmaf(S[b + 1u].w, q4.y, r0.w));
        r1.x = fmaf(S[b + 2u].x, q4.z, fmaf(S[b + 3u].x, q4.w, r1.x));
        r1.y = fmaf(S[b + 2u].y, q4.z, fmaf(S[b + 3u].y, q4.w, r1.y));
        r1.z = fmaf(S[b + 2u].z, q4.z, fmaf(S[b + 3u].z, q4.w, r1.z));
        r1.w = fmaf(S[b + 2u].w, q4.z, fmaf(S[b + 3u].w, q4.w, r1.w));
    }
    float4 rd = rdl_group_sum4(make_float4(r0.x + r1.x, r0.y + r1.y, r0.z + r1.z, r0.w + r1.w));
    return make_float4(rd.x * scale, rd.y * scale, rd.z * scale, rd.w * scale);
}

template <u32 DK>
struct RdlSmem {
    u32 first_sg[4];
    u32 r[RDL_CHUNK];
    u32 pos[RDL_CHUNK];
    float fade[RDL_CHUNK];
    float rate[RDL_CHUNK];
    float k[RDL_CHUNK][DK];
    float q[RDL_CHUNK][DK];
    u32 cnt;
    u32 next;
};

template <u32 DK>
TESSERA_FN void rdl_chunk_body(
    const float* q, const float* k, const float* v, const float* decay, const float* rate,
    const u32* slots, const u32* positions, const float* state, float* out, float* keep,
    float scale, u32 seqs, u32 heads, u32 kv_heads, u32 width, u32 rows) {
    constexpr u32 I_PER = DK / 8u;
    constexpr u32 DK4 = DK / 4u;
    __shared__ alignas(16) RdlSmem<DK> sm;

    u32 j_tiles = (width + 31u) >> 5u;
    u32 j_tile = blockIdx.x % j_tiles;
    u32 sh = blockIdx.x / j_tiles;
    u32 s = sh / heads;
    u32 h = sh % heads;
    if (s >= seqs || rows == 0u) return;

    u32 tid = threadIdx.x, sg = tid >> 5u, lane = tid & 31u;
    u32 my_first = rows;
    for (u32 r = tid; r < rows; r += RDL_THREADS) {
        if (slots[r] == s) { my_first = r; break; }
    }
    u32 sg_first = rdl_warp_min(my_first);
    if (lane == 0u) sm.first_sg[sg] = sg_first;
    prim::block_sync();
    u32 f01 = (sm.first_sg[0] < sm.first_sg[1]) ? sm.first_sg[0] : sm.first_sg[1];
    u32 f23 = (sm.first_sg[2] < sm.first_sg[3]) ? sm.first_sg[2] : sm.first_sg[3];
    u32 cursor = (f01 < f23) ? f01 : f23;
    if (cursor >= rows) return;

    u32 kh = h / (heads / kv_heads);
    u32 j_sub = lane & 3u, i_part = lane >> 2u, i_base = i_part * I_PER;
    u32 j_col = j_tile * 32u + sg * 8u + j_sub * 2u;
    bool active_j = (j_col < width);
    u64 state_base = u64(sh) * u64(DK) * u64(width);

    float2 S[I_PER];
    bool loaded = false;
    u32 prev = 0xFFFFFFFFu;
    float2 last2 = make_float2(0.0f, 0.0f);

    while (cursor < rows) {
        if (tid == 0u) {
            u32 cnt = 0u, r = cursor;
            while (r < rows && cnt < RDL_CHUNK) {
                if (slots[r] == s) {
                    sm.r[cnt] = r;
                    sm.pos[cnt] = positions[r];
                    cnt++;
                }
                r++;
            }
            sm.cnt = cnt;
            sm.next = r;
        }
        prim::block_sync();

        u32 cnt = sm.cnt;
        cursor = sm.next;
        if (cnt == 0u) break;

        if (tid < cnt) {
            u64 rh = u64(sm.r[tid]) * u64(heads) + u64(h);
            sm.fade[tid] = expf(decay[rh]);
            sm.rate[tid] = rate[rh];
        }
        if (lane < DK4) {
            for (u32 c = sg; c < cnt; c += 4u) {
                u64 kq_off = u64(sm.r[c] * kv_heads + kh) * u64(DK) + u64(lane * 4u);
                *reinterpret_cast<float4*>(&sm.k[c][lane * 4u]) =
                    *reinterpret_cast<const float4*>(k + kq_off);
                *reinterpret_cast<float4*>(&sm.q[c][lane * 4u]) =
                    *reinterpret_cast<const float4*>(q + kq_off);
            }
        }
        if (!loaded) {
            loaded = true;
            if (active_j) {
                if (sm.pos[0] == 0u) {
#pragma unroll
                    for (u32 u = 0u; u < I_PER; u++) S[u] = make_float2(0.0f, 0.0f);
                } else {
#pragma unroll
                    for (u32 u = 0u; u < I_PER; u++) {
                        S[u] = *reinterpret_cast<const float2*>(
                            state + state_base + u64(i_base + u) * u64(width) + u64(j_col));
                    }
                }
            }
        }
        prim::block_sync();

        if (active_j) {
            for (u32 c = 0u; c < cnt; c++) {
                u32 r = sm.r[c], pos = sm.pos[c];
                if ((c > 0u || prev != 0xFFFFFFFFu) && pos == 0u && prev != 0u) {
#pragma unroll
                    for (u32 u = 0u; u < I_PER; u++) S[u] = make_float2(0.0f, 0.0f);
                }
                u64 vo = u64(r * heads + h) * u64(width) + u64(j_col);
                if (pos == prev) {
                    if (i_part == 0u) *reinterpret_cast<float2*>(out + vo) = last2;
                } else {
                    float2 v2 = *reinterpret_cast<const float2*>(v + vo);
                    last2 = rdl_step2<I_PER>(
                        S, &sm.k[c][i_base], &sm.q[c][i_base], v2, sm.fade[c], sm.rate[c], scale);
                    prev = pos;
                    if (i_part == 0u) *reinterpret_cast<float2*>(out + vo) = last2;
                }
            }
        }
        if (cursor < rows) prim::block_sync();
    }

    if (loaded && active_j) {
#pragma unroll
        for (u32 u = 0u; u < I_PER; u++) {
            *reinterpret_cast<float2*>(
                keep + state_base + u64(i_base + u) * u64(width) + u64(j_col)) = S[u];
        }
    }
}

}  // namespace

// Coalesced float4 decode kernel for 128-wide keys (rows <= 16).
extern "C" __global__ __launch_bounds__(128, 2) void rocm_delta_dec_128(
    const float* q, const float* k, const float* v, const float* decay, const float* rate,
    const u32* slots, const u32* positions, const float* state, float* out, float* keep,
    float scale, u32 seqs, u32 heads, u32 kv_heads, u32 width, u32 rows) {
    __shared__ u32 sm_r[RDL_DEC_MAX];
    __shared__ u32 sm_pos[RDL_DEC_MAX];
    __shared__ float sm_fade[RDL_DEC_MAX];
    __shared__ float sm_rate[RDL_DEC_MAX];
    __shared__ alignas(16) float sm_k[RDL_DEC_MAX][128];
    __shared__ alignas(16) float sm_q[RDL_DEC_MAX][128];
    __shared__ u32 sm_cnt;

    u32 j_tiles = (width + 63u) >> 6u;
    u32 j_tile = blockIdx.x % j_tiles;
    u32 sh = blockIdx.x / j_tiles;
    u32 s = sh / heads;
    u32 h = sh % heads;
    if (s >= seqs || rows == 0u) return;

    u32 tid = threadIdx.x, sg = tid >> 5u, lane = tid & 31u;
    if (tid == 0u) {
        u32 cnt = 0u;
        for (u32 r = 0u; r < rows && cnt < RDL_DEC_MAX; r++) {
            if (slots[r] == s) {
                sm_r[cnt] = r;
                sm_pos[cnt] = positions[r];
                cnt++;
            }
        }
        sm_cnt = cnt;
    }
    prim::block_sync();
    u32 cnt = sm_cnt;
    if (cnt == 0u) return;

    u32 kh = h / (heads / kv_heads);
    if (tid < cnt) {
        u64 rh = u64(sm_r[tid]) * u64(heads) + u64(h);
        sm_fade[tid] = expf(decay[rh]);
        sm_rate[tid] = rate[rh];
    }
    for (u32 c = sg; c < cnt; c += 4u) {
        u64 kq_off = u64(sm_r[c] * kv_heads + kh) * 128ull + u64(lane * 4u);
        *reinterpret_cast<float4*>(&sm_k[c][lane * 4u]) =
            *reinterpret_cast<const float4*>(k + kq_off);
        *reinterpret_cast<float4*>(&sm_q[c][lane * 4u]) =
            *reinterpret_cast<const float4*>(q + kq_off);
    }

    u32 j_sub = lane & 3u, i_part = lane >> 2u, i_base = i_part * 16u;
    u32 j_col = j_tile * 64u + sg * 16u + j_sub * 4u;
    bool active_j = (j_col < width);
    u64 state_base = u64(sh) * 128ull * u64(width);

    float4 S[16];
    if (active_j) {
        if (sm_pos[0] == 0u) {
#pragma unroll
            for (u32 u = 0u; u < 16u; u++) S[u] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        } else {
#pragma unroll
            for (u32 u = 0u; u < 16u; u++) {
                S[u] = *reinterpret_cast<const float4*>(
                    state + state_base + u64(i_base + u) * u64(width) + u64(j_col));
            }
        }
    }
    prim::block_sync();

    if (!active_j) return;

    u32 prev = 0xFFFFFFFFu;
    float4 last4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (u32 c = 0u; c < cnt; c++) {
        u32 r = sm_r[c], pos = sm_pos[c];
        if (c > 0u && pos == 0u && prev != 0u) {
#pragma unroll
            for (u32 u = 0u; u < 16u; u++) S[u] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        u64 vo = u64(r * heads + h) * u64(width) + u64(j_col);
        if (pos == prev) {
            if (i_part == 0u) *reinterpret_cast<float4*>(out + vo) = last4;
        } else {
            float4 v4 = *reinterpret_cast<const float4*>(v + vo);
            last4 = rdl_step4(
                S, &sm_k[c][i_base], &sm_q[c][i_base], v4, sm_fade[c], sm_rate[c], scale);
            prev = pos;
            if (i_part == 0u) *reinterpret_cast<float4*>(out + vo) = last4;
        }
    }

#pragma unroll
    for (u32 u = 0u; u < 16u; u++) {
        *reinterpret_cast<float4*>(
            keep + state_base + u64(i_base + u) * u64(width) + u64(j_col)) = S[u];
    }
}

extern "C" __global__ __launch_bounds__(128, 3) void rocm_delta_128(
    const float* q, const float* k, const float* v, const float* decay, const float* rate,
    const u32* slots, const u32* positions, const float* state, float* out, float* keep,
    float scale, u32 seqs, u32 heads, u32 kv_heads, u32 width, u32 rows) {
    rdl_chunk_body<128u>(
        q, k, v, decay, rate, slots, positions, state, out, keep,
        scale, seqs, heads, kv_heads, width, rows);
}

extern "C" __global__ __launch_bounds__(128) void rocm_delta_64(
    const float* q, const float* k, const float* v, const float* decay, const float* rate,
    const u32* slots, const u32* positions, const float* state, float* out, float* keep,
    float scale, u32 seqs, u32 heads, u32 kv_heads, u32 width, u32 rows) {
    rdl_chunk_body<64u>(
        q, k, v, decay, rate, slots, positions, state, out, keep,
        scale, seqs, heads, kv_heads, width, rows);
}

#endif  // defined(TESSERA_HIP)
