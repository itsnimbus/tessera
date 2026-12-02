// Native CUDA Gated DeltaNet recurrence and WY kernels.

#include <tessera/1/core>

using namespace tessera;

#ifndef CDL_THREADS
#define CDL_THREADS 128
#endif
#ifndef CDL_DEC_GROUPS
#define CDL_DEC_GROUPS 2
#endif
#ifndef CDL_C128_GROUPS
#define CDL_C128_GROUPS 3
#endif
#ifndef CDL_C64_GROUPS
#define CDL_C64_GROUPS 4
#endif
#ifndef DWY_THREADS
#define DWY_THREADS 256
#endif
#ifndef DWY_GROUPS
#define DWY_GROUPS 1
#endif

#if defined(TESSERA_CUDA)

namespace {

TESSERA_FN float cdl_from_bf16(u16 b) { return __uint_as_float(u32(b) << 16u); }
TESSERA_FN u16 cdl_to_bf16(float x) {
    u32 u = __float_as_uint(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return u16((u >> 16u) | 0x0040u);
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return u16(u >> 16u);
}
TESSERA_FN u32 cdl_pack_bf16(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 r; asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b)); return r;
#else
    return u32(cdl_to_bf16(a)) | (u32(cdl_to_bf16(b)) << 16u);
#endif
}
TESSERA_FN float cdl_ld1(const float* p, u64 idx, bool bf16) {
    return bf16 ? cdl_from_bf16(reinterpret_cast<const u16*>(p)[idx]) : p[idx];
}
TESSERA_FN void cdl_st1(float* p, u64 idx, float v, bool bf16) {
    if (bf16) reinterpret_cast<u16*>(p)[idx] = cdl_to_bf16(v); else p[idx] = v;
}
TESSERA_FN float4 cdl_ld4(const float* p, u64 idx, bool bf16) {
    if (bf16) {
        uint2 raw = *reinterpret_cast<const uint2*>(reinterpret_cast<const u16*>(p) + idx);
        return make_float4(
            __uint_as_float(raw.x << 16u), __uint_as_float(raw.x & 0xFFFF0000u),
            __uint_as_float(raw.y << 16u), __uint_as_float(raw.y & 0xFFFF0000u));
    }
    return *reinterpret_cast<const float4*>(p + idx);
}
TESSERA_FN u32 cdl_warp_min(u32 v) {
#pragma unroll
    for (u32 o = 16u; o > 0u; o >>= 1u) v = min(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
    return v;
}
TESSERA_FN u32 cdl_warp_max(u32 v) {
#pragma unroll
    for (u32 o = 16u; o > 0u; o >>= 1u) v = max(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
    return v;
}
TESSERA_FN u32 cdl_warp_sum(u32 v) {
#pragma unroll
    for (u32 o = 16u; o > 0u; o >>= 1u) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    return v;
}
TESSERA_FN float cdl_sum(float x) {
    x += __shfl_xor_sync(0xFFFFFFFFu, x, 4); x += __shfl_xor_sync(0xFFFFFFFFu, x, 8);
    return x + __shfl_xor_sync(0xFFFFFFFFu, x, 16);
}
template <u32 N> struct alignas(4 * N) CdlVec { float v[N]; };
template <u32 N>
TESSERA_FN CdlVec<N> cdl_ldv(const float* p, u64 idx, bool bf16) {
    CdlVec<N> out;
    if (!bf16) return *reinterpret_cast<const CdlVec<N>*>(p + idx);
    const u16* bp = reinterpret_cast<const u16*>(p) + idx;
    if constexpr (N == 4u) {
        uint2 r = *reinterpret_cast<const uint2*>(bp);
        out.v[0] = __uint_as_float(r.x << 16u); out.v[1] = __uint_as_float(r.x & 0xFFFF0000u);
        out.v[2] = __uint_as_float(r.y << 16u); out.v[3] = __uint_as_float(r.y & 0xFFFF0000u);
    } else {
        u32 r = *reinterpret_cast<const u32*>(bp);
        out.v[0] = __uint_as_float(r << 16u); out.v[1] = __uint_as_float(r & 0xFFFF0000u);
    }
    return out;
}
template <u32 N>
TESSERA_FN void cdl_stv(float* p, u64 idx, const CdlVec<N>& val, bool bf16) {
    if (!bf16) { *reinterpret_cast<CdlVec<N>*>(p + idx) = val; return; }
    u16* bp = reinterpret_cast<u16*>(p) + idx;
    if constexpr (N == 4u) *reinterpret_cast<uint2*>(bp) = make_uint2(cdl_pack_bf16(val.v[0], val.v[1]), cdl_pack_bf16(val.v[2], val.v[3]));
    else *reinterpret_cast<u32*>(bp) = cdl_pack_bf16(val.v[0], val.v[1]);
}
template <u32 DK, u32 CHUNK>
struct alignas(16) CdlSmem {
    u32 first_sg[4], r[CHUNK], pos[CHUNK];
    float fade[CHUNK], rate[CHUNK], k[CHUNK][DK], q[CHUNK][DK];
    u32 cnt, next;
};
static_assert(sizeof(CdlSmem<128u, 16u>) == 16672u, "dec128 smem");
static_assert(sizeof(CdlSmem<128u, 8u>) == 8352u, "chunk128 smem");
static_assert(sizeof(CdlSmem<64u, 8u>) == 4256u, "chunk64 smem");
template <u32 I_PER, u32 N>
TESSERA_FN CdlVec<N> cdl_step(
    CdlVec<N> st[I_PER], const float* kr, const float* qr, CdlVec<N> vin, float fade, float beta, float scale) {
    CdlVec<N> a0 = {}, a1 = {}, chg, o0 = {}, o1 = {};
#pragma unroll
    for (u32 g = 0u; g < I_PER; g += 4u) {
        float4 k4 = *reinterpret_cast<const float4*>(kr + g);
#pragma unroll
        for (u32 n = 0u; n < N; n++) {
            st[g].v[n] *= fade; st[g + 1u].v[n] *= fade; st[g + 2u].v[n] *= fade; st[g + 3u].v[n] *= fade;
            a0.v[n] = fmaf(st[g].v[n], k4.x, fmaf(st[g + 1u].v[n], k4.y, a0.v[n]));
            a1.v[n] = fmaf(st[g + 2u].v[n], k4.z, fmaf(st[g + 3u].v[n], k4.w, a1.v[n]));
        }
    }
#pragma unroll
    for (u32 n = 0u; n < N; n++) chg.v[n] = (vin.v[n] - cdl_sum(a0.v[n] + a1.v[n])) * beta;
#pragma unroll
    for (u32 g = 0u; g < I_PER; g += 4u) {
        float4 k4 = *reinterpret_cast<const float4*>(kr + g), q4 = *reinterpret_cast<const float4*>(qr + g);
#pragma unroll
        for (u32 n = 0u; n < N; n++) {
            st[g].v[n] = fmaf(k4.x, chg.v[n], st[g].v[n]); st[g + 1u].v[n] = fmaf(k4.y, chg.v[n], st[g + 1u].v[n]);
            st[g + 2u].v[n] = fmaf(k4.z, chg.v[n], st[g + 2u].v[n]); st[g + 3u].v[n] = fmaf(k4.w, chg.v[n], st[g + 3u].v[n]);
            o0.v[n] = fmaf(st[g].v[n], q4.x, fmaf(st[g + 1u].v[n], q4.y, o0.v[n]));
            o1.v[n] = fmaf(st[g + 2u].v[n], q4.z, fmaf(st[g + 3u].v[n], q4.w, o1.v[n]));
        }
    }
#pragma unroll
    for (u32 n = 0u; n < N; n++) o0.v[n] = cdl_sum(o0.v[n] + o1.v[n]) * scale;
    return o0;
}
template <u32 I_PER, typename V> TESSERA_FN void cdl_zero(V st[I_PER]) {
#pragma unroll
    for (u32 u = 0u; u < I_PER; u++) st[u] = V{};
}
template <u32 I_PER, typename V> TESSERA_FN void cdl_load(V st[I_PER], const float* base, u32 width) {
#pragma unroll
    for (u32 u = 0u; u < I_PER; u++) st[u] = *reinterpret_cast<const V*>(base + u64(u) * u64(width));
}
template <u32 I_PER, typename V> TESSERA_FN void cdl_store(const V st[I_PER], float* base, u32 width) {
#pragma unroll
    for (u32 u = 0u; u < I_PER; u++) *reinterpret_cast<V*>(base + u64(u) * u64(width)) = st[u];
}

template <u32 DK, u32 CHUNK>
TESSERA_FN void cdl_stage(
    CdlSmem<DK, CHUNK>& sm, const float* q, const float* k, const float* decay, const float* rate,
    u32 io_flags, u32 cnt, u32 heads, u32 kv_heads, u32 h, u32 kh, u32 tid) {
    u32 warp = tid >> 5u, lane = tid & 31u;
    if (tid < cnt) {
        u64 idx = u64(sm.r[tid]) * u64(heads) + u64(h);
        sm.fade[tid] = expf(cdl_ld1(decay, idx, (io_flags & 8u) != 0u));
        sm.rate[tid] = cdl_ld1(rate, idx, (io_flags & 16u) != 0u);
    }
    if (lane < DK / 4u) {
        u32 col = lane << 2u;
        for (u32 c = warp; c < cnt; c += 4u) {
            u64 base = u64(sm.r[c] * kv_heads + kh) * u64(DK) + u64(col);
            *reinterpret_cast<float4*>(&sm.k[c][col]) = cdl_ld4(k, base, (io_flags & 2u) != 0u);
            *reinterpret_cast<float4*>(&sm.q[c][col]) = cdl_ld4(q, base, (io_flags & 1u) != 0u);
        }
    }
}

template <u32 DK, u32 CHUNK, u32 VEC, bool SINGLE_PASS, bool PACKED>
TESSERA_FN void cdl_run(
    const float* q, const float* k, const float* v, const float* decay, const float* rate,
    const u32* slots, const u32* positions, const float* state, float* out, float* keep,
    float scale, u32 seqs, u32 heads, u32 kv_heads, u32 width, u32 rows, u32 store_flags) {
    constexpr u32 I_PER = DK / 8u, TILE_W = VEC * 16u;
    __shared__ CdlSmem<DK, CHUNK> sm;
    u32 io_flags = PACKED ? (store_flags >> 8u) : 0u;
    u32 j_tiles = (width + TILE_W - 1u) / TILE_W;
    u32 j_tile = blockIdx.x % j_tiles, sh = blockIdx.x / j_tiles;
    u32 s = sh / heads, h = sh % heads;
    if (s >= seqs || rows == 0u) return;

    u32 tid = threadIdx.x, sg = tid >> 5u, lane = tid & 31u, cursor = 0u;
    if constexpr (!SINGLE_PASS) {
        u32 hit = rows;
        for (u32 r = tid; r < rows; r += CDL_THREADS) { if (slots[r] == s) { hit = r; break; } }
        u32 wmin = cdl_warp_min(hit);
        if (lane == 0u) sm.first_sg[sg] = wmin;
        __syncthreads();
        cursor = min(min(sm.first_sg[0], sm.first_sg[1]), min(sm.first_sg[2], sm.first_sg[3]));
        if (cursor >= rows) return;
    }

    u32 kh = h / (heads / kv_heads), i_part = lane >> 2u, i_base = i_part * I_PER;
    u32 j_col = j_tile * TILE_W + sg * (VEC * 4u) + (lane & 3u) * VEC;
    bool active = (j_col < width), loaded = false;
    u64 tile_off = (u64(sh) * u64(DK) + u64(i_base)) * u64(width) + u64(j_col);
    using V = CdlVec<VEC>;
    V st[I_PER], last = {};
    u32 prev = 0xFFFFFFFFu;

    while (cursor < rows) {
        if (tid == 0u) {
            u32 cnt = 0u, r = cursor;
            while (r < rows && cnt < CHUNK) {
                if (slots[r] == s) { sm.r[cnt] = r; sm.pos[cnt] = positions[r]; cnt++; }
                r++;
            }
            sm.cnt = cnt; sm.next = SINGLE_PASS ? rows : r;
        }
        __syncthreads();
        u32 cnt = sm.cnt; cursor = sm.next;
        if (cnt == 0u) break;
        cdl_stage<DK, CHUNK>(sm, q, k, decay, rate, io_flags, cnt, heads, kv_heads, h, kh, tid);
        if (!loaded) {
            loaded = true;
            if (active) {
                if (sm.pos[0] == 0u) cdl_zero<I_PER>(st);
                else cdl_load<I_PER>(st, state + tile_off, width);
            }
        }
        __syncthreads();
        if (active) {
            for (u32 c = 0u; c < cnt; c++) {
                u32 pos = sm.pos[c];
                if (pos == 0u && prev != 0xFFFFFFFFu && prev != 0u) cdl_zero<I_PER>(st);
                u64 vo = u64(sm.r[c] * heads + h) * u64(width) + u64(j_col);
                if (pos != prev) {
                    V vin = cdl_ldv<VEC>(v, vo, (io_flags & 4u) != 0u);
                    last = cdl_step<I_PER, VEC>(
                        st, &sm.k[c][i_base], &sm.q[c][i_base], vin, sm.fade[c], sm.rate[c], scale);
                    prev = pos;
                }
                if (i_part == 0u) cdl_stv<VEC>(out, vo, last, (io_flags & 32u) != 0u);
            }
        }
        if constexpr (!SINGLE_PASS) { if (cursor < rows) __syncthreads(); }
    }
    if ((PACKED ? ((store_flags & 1u) != 0u) : (store_flags != 0u)) && loaded && active) {
        cdl_store<I_PER>(st, keep + tile_off, width);
    }
}

// Static shared layouts for 32-row WY prefill.
union alignas(16) DwyScratch {
    struct { float m[32][36]; float xcol[32][33]; } inv;
    u16 v[32][136];
    struct { float q[128]; float k[128]; float v[128]; } seq;
};

struct alignas(16) DwySmemFast {
    u32 row_idx[32], meta[8];
    float g[2][32], beta[2][32], exp_g[2][32], exp_dec[2][32];
    u16 k[32][136], q[32][136], kdec[128][40];
    DwyScratch scratch;
    u16 a_hi[32][40], l_hi[32][40];
};

struct alignas(16) DwySmemHilo {
    u32 row_idx[32], meta[8];
    float g[2][32], beta[2][32], exp_g[2][32], exp_dec[2][32];
    u16 k[32][136];
    union {
        struct {
            u16 q[32][136];
            DwyScratch scratch;
            u16 a_hi[32][40], a_lo[32][40], l_hi[32][40], l_lo[32][40];
        } main;
        struct { u16 hi[128][40], lo[128][40]; } kdec;
    } stage;
};

static_assert(sizeof(DwySmemFast) == 42784u, "DwySmemFast size");
static_assert(sizeof(DwySmemHilo) == 37664u, "DwySmemHilo size");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

TESSERA_FN u32 dwy_ld_u32(const u16* ptr) { return *reinterpret_cast<const u32*>(ptr); }
TESSERA_FN bool dwy_k2_bad(u32 k2) { return ((k2 & 0x7FFFu) > 0x4280u) || ((k2 & 0x7FFF0000u) > 0x42800000u); }
TESSERA_FN u32 dwy_pack_lo_from(float a, float b, u32 hi) {
    return cdl_pack_bf16(a - cdl_from_bf16(u16(hi)), b - cdl_from_bf16(u16(hi >> 16u)));
}
TESSERA_FN float dwy_sum4(float x) {
    x += __shfl_xor_sync(0xFFFFFFFFu, x, 1u); return x + __shfl_xor_sync(0xFFFFFFFFu, x, 2u);
}
TESSERA_FN void dwy_ldm_x4(u32 out[4], const void* sm_ptr) {
    u32 addr = static_cast<u32>(__cvta_generic_to_shared(sm_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(out[0]), "=r"(out[1]), "=r"(out[2]), "=r"(out[3]) : "r"(addr));
}
TESSERA_FN void dwy_ldm_x2(u32 out[2], const void* sm_ptr) {
    u32 addr = static_cast<u32>(__cvta_generic_to_shared(sm_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
        : "=r"(out[0]), "=r"(out[1]) : "r"(addr));
}
TESSERA_FN void dwy_mma(float d[4], const u32 a[4], const u32 b[2]) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
TESSERA_FN void dwy_mma4(float out[4][4], const u32 a[4], const u32 b01[4], const u32 b23[4]) {
    dwy_mma(out[0], a, &b01[0]); dwy_mma(out[1], a, &b01[2]);
    dwy_mma(out[2], a, &b23[0]); dwy_mma(out[3], a, &b23[2]);
}
TESSERA_FN void dwy_cp16(void* dst_sm, const void* src_gl) {
    u32 dst = static_cast<u32>(__cvta_generic_to_shared(dst_sm));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src_gl));
}
TESSERA_FN void dwy_cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
TESSERA_FN void dwy_cp_wait0() { asm volatile("cp.async.wait_group 0;\n" ::); }

template <bool HILO>
TESSERA_FN void dwy_pack_tile(u32 hi[4], u32 lo[4], const float r0[4], const float r1[4]) {
    hi[0] = cdl_pack_bf16(r0[0], r0[1]); hi[1] = cdl_pack_bf16(r0[2], r0[3]);
    hi[2] = cdl_pack_bf16(r1[0], r1[1]); hi[3] = cdl_pack_bf16(r1[2], r1[3]);
    if constexpr (HILO) {
        lo[0] = dwy_pack_lo_from(r0[0], r0[1], hi[0]); lo[1] = dwy_pack_lo_from(r0[2], r0[3], hi[1]);
        lo[2] = dwy_pack_lo_from(r1[0], r1[1], hi[2]); lo[3] = dwy_pack_lo_from(r1[2], r1[3], hi[3]);
    }
}

TESSERA_FN void dwy_zero_st(float st[16][4]) {
#pragma unroll
    for (u32 ki = 0u; ki < 16u; ki++) st[ki][0] = st[ki][1] = st[ki][2] = st[ki][3] = 0.0f;
}
TESSERA_FN void dwy_load_st(
    float st[16][4], const float* state, u32 sh, u32 width, u32 v_base, u32 t, u32 vi0, u32 vi1) {
    u64 sb = u64(sh) * 128ull * u64(width) + u64(v_base);
#pragma unroll
    for (u32 ki = 0u; ki < 16u; ki++) {
        u32 k0 = (ki << 3u) + (t << 1u);
        st[ki][0] = state[sb + u64(k0) * u64(width) + u64(vi0)]; st[ki][1] = state[sb + u64(k0 + 1u) * u64(width) + u64(vi0)];
        st[ki][2] = state[sb + u64(k0) * u64(width) + u64(vi1)]; st[ki][3] = state[sb + u64(k0 + 1u) * u64(width) + u64(vi1)];
    }
}
// Transpose one 8x8 k tile into kdec.
TESSERA_FN bool dwy_kdec_tile(DwySmemFast& sm, u32 tile, u32 buf, u32 cnt, u32 lane) {
    u32 ti = ((tile >> 4u) << 3u) + (lane & 7u), kd = ((tile & 15u) << 3u) + ((lane >> 3u) << 1u);
    if (ti < cnt) {
        u32 k2 = dwy_ld_u32(&sm.k[ti][kd]); float ed = sm.exp_dec[buf][ti];
        u32 p2 = cdl_pack_bf16(cdl_from_bf16(u16(k2)) * ed, cdl_from_bf16(u16(k2 >> 16u)) * ed);
        sm.kdec[kd][ti] = u16(p2); sm.kdec[kd + 1u][ti] = u16(p2 >> 16u);
        return dwy_k2_bad(k2);
    }
    sm.kdec[kd][ti] = 0u; sm.kdec[kd + 1u][ti] = 0u;
    return false;
}
// Fused S^T @ K^T and S^T @ Q^T.
template <bool HILO>
TESSERA_FN void dwy_gemm_st_kq(
    float out_k[4][4], float out_q[4][4], const float st[16][4],
    const u16 rhs_k[32][136], const u16 rhs_q[32][136], u32 lane) {
#pragma unroll
    for (u32 nt = 0u; nt < 4u; nt++) {
        out_k[nt][0] = out_k[nt][1] = out_k[nt][2] = out_k[nt][3] = 0.0f;
        out_q[nt][0] = out_q[nt][1] = out_q[nt][2] = out_q[nt][3] = 0.0f;
    }
    u32 b_row = ((lane >> 4u) << 3u) + (lane & 7u), b_col = ((lane >> 3u) & 1u) << 3u;
#pragma unroll
    for (u32 ks = 0u; ks < 8u; ks++) {
        u32 ki0 = ks << 1u, k0 = ks << 4u, ah[4], al[4], bk01[4], bk23[4], bq01[4], bq23[4];
        dwy_pack_tile<HILO>(ah, al, st[ki0], st[ki0 + 1u]);
        dwy_ldm_x4(bk01, &rhs_k[b_row][k0 + b_col]); dwy_ldm_x4(bk23, &rhs_k[16u + b_row][k0 + b_col]);
        dwy_mma4(out_k, ah, bk01, bk23);
        if constexpr (HILO) dwy_mma4(out_k, al, bk01, bk23);
        dwy_ldm_x4(bq01, &rhs_q[b_row][k0 + b_col]); dwy_ldm_x4(bq23, &rhs_q[16u + b_row][k0 + b_col]);
        dwy_mma4(out_q, ah, bq01, bq23);
        if constexpr (HILO) dwy_mma4(out_q, al, bq01, bq23);
    }
}
// Multiply packed 16x32 BF16 registers by lower-triangular RHS^T.
TESSERA_FN void dwy_gemm_pre_lower(
    float out[4][4], const u32 a_pack[2][4], const u16 rhs[32][40], u32 lane) {
    u32 b_row = ((lane >> 4u) << 3u) + (lane & 7u), b_col = ((lane >> 3u) & 1u) << 3u, b01[4], b23[4], b23_hi[4];
    dwy_ldm_x4(b01, &rhs[b_row][b_col]); dwy_ldm_x4(b23, &rhs[16u + b_row][b_col]); dwy_ldm_x4(b23_hi, &rhs[16u + b_row][16u + b_col]);
    dwy_mma4(out, a_pack[0], b01, b23);
    dwy_mma(out[2], a_pack[1], &b23_hi[0]); dwy_mma(out[3], a_pack[1], &b23_hi[2]);
}
// Compute half of U^T into hi/lo registers.
template <u32 NT0>
TESSERA_FN void dwy_gemm_u_half_hilo(
    u32 u_hi[4], u32 u_lo[4], const u32 p_hi[2][4], const u32 p_lo[2][4],
    const u16 a_hi[32][40], const u16 a_lo[32][40], u32 lane) {
    float u2[2][4] = {{0}};
    u32 b_row = (NT0 << 3u) + ((lane >> 4u) << 3u) + (lane & 7u), b_col = ((lane >> 3u) & 1u) << 3u;
    constexpr u32 KS_END = (NT0 == 0u) ? 1u : 2u;
#pragma unroll
    for (u32 ks = 0u; ks < KS_END; ks++) {
        u32 bh[4], bl[4];
        dwy_ldm_x4(bh, &a_hi[b_row][(ks << 4u) + b_col]); dwy_ldm_x4(bl, &a_lo[b_row][(ks << 4u) + b_col]);
        dwy_mma(u2[0], p_hi[ks], &bh[0]); dwy_mma(u2[1], p_hi[ks], &bh[2]);
        dwy_mma(u2[0], p_lo[ks], &bh[0]); dwy_mma(u2[1], p_lo[ks], &bh[2]);
        dwy_mma(u2[0], p_hi[ks], &bl[0]); dwy_mma(u2[1], p_hi[ks], &bl[2]);
    }
    dwy_pack_tile<true>(u_hi, u_lo, u2[0], u2[1]);
}
// Exact F32 sequential fallback when WY inversion is unstable.
TESSERA_FN void dwy_seq_chunk(
    const u32* row_idx, DwyScratch& scratch, float st[16][4],
    const float* q, const float* k, const float* v, const float* decay, const float* rate,
    float* out, float scale, u32 heads, u32 kv_heads, u32 width, u32 h, u32 kh,
    u32 v_base, u32 cnt, u32 io_flags, u32 tid, u32 vi0, u32 vi1, u32 t) {
#pragma unroll 1
    for (u32 step = 0u; step < cnt; step++) {
        u32 row = row_idx[step]; u64 rh = u64(row) * u64(heads) + u64(h);
        float fade = expf(cdl_ld1(decay, rh, (io_flags & 8u) != 0u)), b_val = cdl_ld1(rate, rh, (io_flags & 16u) != 0u);
        if (tid < 128u) {
            u64 kq = (u64(row) * u64(kv_heads) + u64(kh)) * 128ull + u64(tid);
            scratch.seq.q[tid] = cdl_ld1(q, kq, (io_flags & 1u) != 0u);
            scratch.seq.k[tid] = cdl_ld1(k, kq, (io_flags & 2u) != 0u);
            scratch.seq.v[tid] = cdl_ld1(v, rh * u64(width) + u64(v_base + tid), (io_flags & 4u) != 0u);
        }
        __syncthreads();
        float seen0 = 0.0f, seen1 = 0.0f, rd0 = 0.0f, rd1 = 0.0f;
#pragma unroll
        for (u32 ki = 0u; ki < 16u; ki++) {
            u32 k0 = (ki << 3u) + (t << 1u); float kv0 = scratch.seq.k[k0], kv1 = scratch.seq.k[k0 + 1u];
            st[ki][0] *= fade; st[ki][1] *= fade; st[ki][2] *= fade; st[ki][3] *= fade;
            seen0 = fmaf(st[ki][0], kv0, fmaf(st[ki][1], kv1, seen0));
            seen1 = fmaf(st[ki][2], kv0, fmaf(st[ki][3], kv1, seen1));
        }
        float ch0 = (scratch.seq.v[vi0] - dwy_sum4(seen0)) * b_val, ch1 = (scratch.seq.v[vi1] - dwy_sum4(seen1)) * b_val;
#pragma unroll
        for (u32 ki = 0u; ki < 16u; ki++) {
            u32 k0 = (ki << 3u) + (t << 1u);
            float kv0 = scratch.seq.k[k0], kv1 = scratch.seq.k[k0 + 1u], qv0 = scratch.seq.q[k0], qv1 = scratch.seq.q[k0 + 1u];
            st[ki][0] = fmaf(kv0, ch0, st[ki][0]); st[ki][1] = fmaf(kv1, ch0, st[ki][1]);
            st[ki][2] = fmaf(kv0, ch1, st[ki][2]); st[ki][3] = fmaf(kv1, ch1, st[ki][3]);
            rd0 = fmaf(st[ki][0], qv0, fmaf(st[ki][1], qv1, rd0));
            rd1 = fmaf(st[ki][2], qv0, fmaf(st[ki][3], qv1, rd1));
        }
        rd0 = dwy_sum4(rd0); rd1 = dwy_sum4(rd1);
        if (t == 0u) {
            u64 ob = rh * u64(width) + u64(v_base);
            cdl_st1(out, ob + u64(vi0), rd0 * scale, (io_flags & 32u) != 0u);
            cdl_st1(out, ob + u64(vi1), rd1 * scale, (io_flags & 32u) != 0u);
        }
        __syncthreads();
    }
}

template <bool C, typename A, typename B>
struct DwyCond { using type = A; };
template <typename A, typename B>
struct DwyCond<false, A, B> { using type = B; };

// 32-row static-SMEM WY prefill kernel body.
template <bool HILO>
TESSERA_FN void dwy_run(
    const float* q, const float* k, const float* v, const float* decay, const float* rate,
    const u32* slots, const u32* positions, const float* state, float* out, float* keep,
    float scale, u32 seqs, u32 heads, u32 kv_heads, u32 width, u32 rows, u32 store_flags) {
    u32 io_flags = store_flags >> 8u, v_tiles = width >> 7u;
    u32 sh = blockIdx.x / v_tiles, s = sh / heads, h = sh % heads;
    u32 v_base = (blockIdx.x % v_tiles) << 7u;
    if (s >= seqs || rows == 0u) return;

    u32 kh = h / (heads / kv_heads), tid = threadIdx.x;
    u32 warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 vi0 = (warp << 4u) + g, vi1 = vi0 + 8u;

    using SmemT = typename DwyCond<HILO, DwySmemHilo, DwySmemFast>::type;
    __shared__ SmemT sm;
    auto get_q = [&]() -> u16 (&)[32][136] { if constexpr (HILO) return sm.stage.main.q; else return sm.q; };
    auto get_scratch = [&]() -> DwyScratch& { if constexpr (HILO) return sm.stage.main.scratch; else return sm.scratch; };
    auto get_a_hi = [&]() -> u16 (&)[32][40] { if constexpr (HILO) return sm.stage.main.a_hi; else return sm.a_hi; };
    auto get_l_hi = [&]() -> u16 (&)[32][40] { if constexpr (HILO) return sm.stage.main.l_hi; else return sm.l_hi; };

    // One-time per-slot span and monotonic pre-scan.
    u32 lmin = 0xFFFFFFFFu, lmax = 0u, lcnt = 0u;
    for (u32 r = tid; r < rows; r += DWY_THREADS) {
        if (slots[r] == s) { lmin = min(lmin, r); lmax = max(lmax, r); lcnt++; }
    }
    lmin = cdl_warp_min(lmin); lmax = cdl_warp_max(lmax); lcnt = cdl_warp_sum(lcnt);
    if (lane == 0u) { sm.row_idx[warp] = lmin; sm.row_idx[8u + warp] = lmax; sm.row_idx[16u + warp] = lcnt; }
    __syncthreads();
    u32 r_min = 0xFFFFFFFFu, r_max = 0u, span_cnt = 0u;
#pragma unroll
    for (u32 w = 0u; w < 8u; w++) {
        r_min = min(r_min, sm.row_idx[w]); r_max = max(r_max, sm.row_idx[8u + w]); span_cnt += sm.row_idx[16u + w];
    }
    if (span_cnt == 0u) return;

    bool mono = false;
    u32 total = 0u, had_dup = 0u;
    if (r_max - r_min + 1u == span_cnt) {
        u32 p0 = positions[r_min], p_last = positions[r_max];
        bool ok = (p_last >= p0) && ((p_last - p0) < span_cnt);
        if (ok) {
            u32 rc = p_last - p0 + 1u;
            for (u32 i = tid; i < span_cnt; i += DWY_THREADS) {
                if (positions[r_min + i] != ((i < rc) ? (p0 + i) : p_last)) ok = false;
            }
        }
        if (__syncthreads_and(ok ? 1 : 0) != 0) {
            mono = true; total = p_last - p0 + 1u; had_dup = (total < span_cnt) ? 1u : 0u;
        }
    }

    float st[16][4];
    bool q_bf16 = (!HILO) ? true : ((io_flags & 1u) != 0u);
    bool k_bf16 = (!HILO) ? true : ((io_flags & 2u) != 0u);
    bool v_bf16 = (!HILO) ? true : ((io_flags & 4u) != 0u);
    bool g_bf16 = (io_flags & 8u) != 0u, b_bf16 = (io_flags & 16u) != 0u, o_bf16 = (io_flags & 32u) != 0u;
    bool pipe_kq = (!HILO) && mono;
    float pref_g = 0.0f, pref_b = 0.0f;

    auto stage_kq_gb = [&](u32 base_i, u32 len) {
        u16 (&sm_q)[32][136] = get_q();
        u32 d8 = (tid & 15u) << 3u;
#pragma unroll
        for (u32 it = 0u; it < 2u; it++) {
            u32 ti = (it << 4u) + (tid >> 4u);
            if (ti < len) {
                u64 at = (u64(r_min + base_i + ti) * u64(kv_heads) + u64(kh)) * 128ull + u64(d8);
                dwy_cp16(&sm.k[ti][d8], reinterpret_cast<const u16*>(k) + at);
                dwy_cp16(&sm_q[ti][d8], reinterpret_cast<const u16*>(q) + at);
            } else {
                *reinterpret_cast<uint4*>(&sm.k[ti][d8]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sm_q[ti][d8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        dwy_cp_commit();
        if (tid < 32u) {
            u64 rh = (tid < len) ? (u64(r_min + base_i + tid) * u64(heads) + u64(h)) : 0ull;
            pref_g = (tid < len) ? cdl_ld1(decay, rh, g_bf16) : 0.0f;
            pref_b = (tid < len) ? cdl_ld1(rate, rh, b_bf16) : 0.0f;
        }
    };

    if (mono) {
        if (pipe_kq) stage_kq_gb(0u, min(32u, total));
        if (positions[r_min] == 0u) dwy_zero_st(st);
        else dwy_load_st(st, state, sh, width, v_base, t, vi0, vi1);
    } else {
        if (tid == 0u) { sm.meta[4] = 0u; sm.meta[5] = 0xFFFFFFFFu; sm.meta[6] = 0xFFFFFFFFu; sm.meta[7] = r_min; }
        dwy_zero_st(st);
        __syncthreads();
    }

    u32 ch_base = 0u, buf = 0u;
    while (true) {
        u32 cnt = 0u;
        if (mono) {
            if (ch_base >= total) break;
            cnt = min(32u, total - ch_base);
        } else {
            u32 cursor = sm.meta[7], action = 0u;
            if (cursor >= rows) break;
            if (tid == 0u) {
                u32 c = 0u, cur = cursor, act = 0u, l_loaded = sm.meta[4], l_prev = sm.meta[5], l_dup = 0xFFFFFFFFu;
                while (cur < rows && c < 32u) {
                    if (slots[cur] != s) { cur++; continue; }
                    u32 pos = positions[cur];
                    if (l_loaded == 0u) { l_loaded = 1u; act = (pos == 0u) ? 2u : 1u; }
                    else if (pos == 0u && l_prev != 0u) { if (c > 0u) break; act = 2u; }
                    if (pos == l_prev) { if (c > 0u) break; l_dup = cur; cur++; break; }
                    sm.row_idx[c++] = cur; l_prev = pos; cur++;
                }
                sm.meta[0] = c; sm.meta[1] = cur; sm.meta[2] = act; sm.meta[3] = l_dup;
            }
            __syncthreads();
            cnt = sm.meta[0]; action = sm.meta[2];
            u32 dup_r = sm.meta[3];
            if (dup_r != 0xFFFFFFFFu) {
                if (tid < 128u) {
                    u64 dst = (u64(dup_r) * u64(heads) + u64(h)) * u64(width) + u64(v_base + tid);
                    u32 pr = sm.meta[6];
                    float dv = (pr != 0xFFFFFFFFu)
                        ? cdl_ld1(out, (u64(pr) * u64(heads) + u64(h)) * u64(width) + u64(v_base + tid), o_bf16) : 0.0f;
                    cdl_st1(out, dst, dv, o_bf16);
                }
                __syncthreads();
                if (tid == 0u) sm.meta[7] = sm.meta[1];
                __syncthreads();
                continue;
            }
            if (cnt == 0u) break;
            if (tid == 0u) {
                u32 pr = sm.row_idx[cnt - 1u];
                sm.meta[4] = 1u; sm.meta[5] = positions[pr]; sm.meta[6] = pr; sm.meta[7] = sm.meta[1];
            }
            if (action == 2u) dwy_zero_st(st);
            else if (action == 1u) dwy_load_st(st, state, sh, width, v_base, t, vi0, vi1);
            __syncthreads();
        }

        auto row_at = [&](u32 ti) -> u32 { return mono ? (r_min + ch_base + ti) : sm.row_idx[ti]; };

        // Prefix scan log-decay and stage K and Q.
        bool bad = false;
        if (tid < 32u) {
            float raw_g, bv;
            if (pipe_kq) { raw_g = pref_g; bv = pref_b; }
            else {
                u64 rh = (tid < cnt) ? (u64(row_at(tid)) * u64(heads) + u64(h)) : 0ull;
                raw_g = (tid < cnt) ? cdl_ld1(decay, rh, g_bf16) : 0.0f;
                bv = (tid < cnt) ? cdl_ld1(rate, rh, b_bf16) : 0.0f;
            }
            if (!(raw_g <= 0.0f && raw_g >= -88.0f)) bad = true;
            float acc_g = (tid < cnt) ? fmaxf(fminf(raw_g, 0.0f), -88.0f) : 0.0f;
#pragma unroll
            for (u32 off = 1u; off < 32u; off <<= 1u) {
                float p = __shfl_up_sync(0xFFFFFFFFu, acc_g, off);
                if (tid >= off) acc_g += p;
            }
            float g_last = __shfl_sync(0xFFFFFFFFu, acc_g, cnt - 1u);
            float eg = __expf(acc_g), ed = (tid < cnt) ? __expf(g_last - acc_g) : 0.0f;
            sm.g[buf][tid] = acc_g; sm.beta[buf][tid] = bv; sm.exp_g[buf][tid] = eg; sm.exp_dec[buf][tid] = ed;
            if (!(fabsf(eg) <= 64.0f && fabsf(ed) <= 64.0f && fabsf(bv) <= 16.0f)) bad = true;
        }
        if (pipe_kq) {
            dwy_cp_wait0();
        } else if (q_bf16 && k_bf16) {
            u16 (&sm_q)[32][136] = get_q();
            u32 d8 = (tid & 15u) << 3u;
#pragma unroll
            for (u32 it = 0u; it < 2u; it++) {
                u32 ti = (it << 4u) + (tid >> 4u);
                if (ti < cnt) {
                    u64 at = (u64(row_at(ti)) * u64(kv_heads) + u64(kh)) * 128ull + u64(d8);
                    *reinterpret_cast<uint4*>(&sm.k[ti][d8]) = __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const u16*>(k) + at));
                    *reinterpret_cast<uint4*>(&sm_q[ti][d8]) = __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const u16*>(q) + at));
                } else {
                    *reinterpret_cast<uint4*>(&sm.k[ti][d8]) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(&sm_q[ti][d8]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        } else {
            u16 (&sm_q)[32][136] = get_q();
            u32 d4 = (tid & 31u) << 2u;
#pragma unroll
            for (u32 it = 0u; it < 4u; it++) {
                u32 ti = (it << 3u) + (tid >> 5u);
                if (ti < cnt) {
                    u64 at = (u64(row_at(ti)) * u64(kv_heads) + u64(kh)) * 128ull + u64(d4);
                    float4 kf = cdl_ld4(k, at, k_bf16), qf = cdl_ld4(q, at, q_bf16);
                    if (!(fabsf(kf.x) <= 64.0f && fabsf(kf.y) <= 64.0f && fabsf(kf.z) <= 64.0f && fabsf(kf.w) <= 64.0f)) bad = true;
                    *reinterpret_cast<uint2*>(&sm.k[ti][d4]) = make_uint2(cdl_pack_bf16(kf.x, kf.y), cdl_pack_bf16(kf.z, kf.w));
                    *reinterpret_cast<uint2*>(&sm_q[ti][d4]) = make_uint2(cdl_pack_bf16(qf.x, qf.y), cdl_pack_bf16(qf.z, qf.w));
                } else {
                    *reinterpret_cast<uint2*>(&sm.k[ti][d4]) = make_uint2(0u, 0u);
                    *reinterpret_cast<uint2*>(&sm_q[ti][d4]) = make_uint2(0u, 0u);
                }
            }
        }
        // Barrier 1: K, Q, and scalar tables ready.
        __syncthreads();

        // Fused K @ K^T, Q @ K^T, and partial kdec.
        {
            u16 (&sm_q)[32][136] = get_q();
            DwyScratch& sc = get_scratch();
            u16 (&a_hi)[32][40] = get_a_hi(), (&l_hi)[32][40] = get_l_hi();
            if (warp != 2u && warp != 3u) {
                u32 rm = (warp >> 2u) << 4u, cn = (warp & 3u) << 3u;
                u32 a_row = rm + (lane & 15u), a_col = (lane >> 4u) << 3u;
                u32 b_row = cn + (lane & 7u), b_col = ((lane >> 3u) & 1u) << 3u;
                float kk[4] = {0.0f, 0.0f, 0.0f, 0.0f}, qk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (u32 ks = 0u; ks < 8u; ks++) {
                    u32 k0 = ks << 4u, ak[4], aq[4], bk[2];
                    dwy_ldm_x4(ak, &sm.k[a_row][k0 + a_col]);
                    dwy_ldm_x2(bk, &sm.k[b_row][k0 + b_col]);
                    dwy_ldm_x4(aq, &sm_q[a_row][k0 + a_col]);
                    if constexpr (HILO) {
                        if (k_bf16 && (warp == 0u || warp == 4u) &&
                            (dwy_k2_bad(ak[0]) || dwy_k2_bad(ak[1]) || dwy_k2_bad(ak[2]) || dwy_k2_bad(ak[3]))) bad = true;
                    }
                    dwy_mma(kk, ak, bk); dwy_mma(qk, aq, bk);
                }
                u32 r0 = rm + g, r1 = r0 + 8u, c0 = cn + (t << 1u);
                auto write_ml_pair = [&](u32 r, float kv0, float kv1, float qv0, float qv1) {
                    if (r < cnt) {
                        float gr = sm.g[buf][r], br = sm.beta[buf][r], lv0 = 0.0f, lv1 = 0.0f;
                        if (c0 == r) { float d = br * kv0; if (!(d >= -1.0f && d <= 2.0f)) bad = true; }
                        if (c0 + 1u == r) { float d = br * kv1; if (!(d >= -1.0f && d <= 2.0f)) bad = true; }
                        if (c0 <= r) { float dg = __expf(gr - sm.g[buf][c0]); lv0 = dg * qv0; sc.inv.m[r][c0] = (c0 < r) ? (br * dg * kv0) : 0.0f; }
                        else sc.inv.m[r][c0] = 0.0f;
                        if (c0 + 1u <= r) { float dg = __expf(gr - sm.g[buf][c0 + 1u]); lv1 = dg * qv1; sc.inv.m[r][c0 + 1u] = (c0 + 1u < r) ? (br * dg * kv1) : 0.0f; }
                        else sc.inv.m[r][c0 + 1u] = 0.0f;
                        u32 lh = cdl_pack_bf16(lv0, lv1);
                        *reinterpret_cast<u32*>(&l_hi[r][c0]) = lh;
                        if constexpr (HILO) *reinterpret_cast<u32*>(&sm.stage.main.l_lo[r][c0]) = dwy_pack_lo_from(lv0, lv1, lh);
                    } else {
                        *reinterpret_cast<u32*>(&l_hi[r][c0]) = 0u;
                        if constexpr (HILO) *reinterpret_cast<u32*>(&sm.stage.main.l_lo[r][c0]) = 0u;
                        sc.inv.m[r][c0] = 0.0f; sc.inv.m[r][c0 + 1u] = 0.0f;
                    }
                };
                write_ml_pair(r0, kk[0], kk[1], qk[0], qk[1]);
                write_ml_pair(r1, kk[2], kk[3], qk[2], qk[3]);
            } else if constexpr (!HILO) {
                for (u32 tile = warp - 2u; tile < 24u; tile += 2u) { if (dwy_kdec_tile(sm, tile, buf, cnt, lane)) bad = true; }
            }
            // Barrier 2: sc.inv.m and l_hi ready.
            __syncthreads();

            // Diagonal 16x16 inversion and remaining kdec tiles.
            if (warp < 2u) {
                u32 off = warp << 4u, blen = (cnt > off) ? min(16u, cnt - off) : 0u;
                if (lane < 16u) {
                    u32 sub = lane >> 3u, col = lane & 7u, s_off = off + (sub << 3u);
                    u32 slen = (sub == 0u) ? min(8u, blen) : ((blen > 8u) ? (blen - 8u) : 0u);
                    float xc[8]; xc[0] = (col == 0u && 0u < slen) ? 1.0f : 0.0f;
#pragma unroll
                    for (u32 r = 1u; r < 8u; r++) {
                        float acc = 0.0f;
#pragma unroll
                        for (u32 m = 0u; m < r; m++) acc = fmaf(sc.inv.m[s_off + r][s_off + m], xc[m], acc);
                        float xv = (col == r) ? ((r < slen) ? 1.0f : 0.0f) : ((col < r && r < slen) ? -acc : 0.0f);
                        if (!(fabsf(xv) <= 16.0f)) bad = true;
                        xc[r] = xv;
                    }
#pragma unroll
                    for (u32 r = 0u; r < 8u; r++) {
                        sc.inv.xcol[s_off + r][s_off + col] = xc[r];
                        u16 ah = cdl_to_bf16(xc[r]); a_hi[s_off + r][s_off + col] = ah;
                        if constexpr (HILO) sm.stage.main.a_lo[s_off + r][s_off + col] = cdl_to_bf16(xc[r] - cdl_from_bf16(ah));
                    }
                } else {
                    u32 z = lane - 16u, zr = z >> 1u, zc = (z & 1u) << 2u;
#pragma unroll
                    for (u32 j = 0u; j < 4u; j++) {
                        sc.inv.xcol[off + zr][off + 8u + zc + j] = 0.0f; a_hi[off + zr][off + 8u + zc + j] = 0u;
                        if constexpr (HILO) sm.stage.main.a_lo[off + zr][off + 8u + zc + j] = 0u;
                    }
                }
                __syncwarp();
                u32 r = lane & 7u, c0 = (lane >> 3u) << 1u, c1 = c0 + 1u, grp_base = lane & ~7u;
                float t0 = 0.0f, t1 = 0.0f, x0 = 0.0f, x1 = 0.0f;
                if (8u + r < blen) {
#pragma unroll
                    for (u32 km = 0u; km < 8u; km++) {
                        float mv = sc.inv.m[off + 8u + r][off + km];
                        if (km >= c0) t0 = fmaf(mv, sc.inv.xcol[off + km][off + c0], t0);
                        if (km >= c1) t1 = fmaf(mv, sc.inv.xcol[off + km][off + c1], t1);
                    }
                }
#pragma unroll
                for (u32 km = 0u; km < 8u; km++) {
                    float xv = sc.inv.xcol[off + 8u + r][off + 8u + km];
                    x0 = fmaf(xv, __shfl_sync(0xFFFFFFFFu, t0, grp_base | km), x0);
                    x1 = fmaf(xv, __shfl_sync(0xFFFFFFFFu, t1, grp_base | km), x1);
                }
                x0 = (8u + r < blen) ? -x0 : 0.0f; x1 = (8u + r < blen) ? -x1 : 0.0f;
                if (!(fabsf(x0) <= 16.0f && fabsf(x1) <= 16.0f)) bad = true;
                sc.inv.xcol[off + 8u + r][off + c0] = x0; sc.inv.xcol[off + 8u + r][off + c1] = x1;
                u32 ah2 = cdl_pack_bf16(x0, x1);
                *reinterpret_cast<u32*>(&a_hi[off + 8u + r][off + c0]) = ah2;
                if constexpr (HILO) *reinterpret_cast<u32*>(&sm.stage.main.a_lo[off + 8u + r][off + c0]) = dwy_pack_lo_from(x0, x1, ah2);
            } else if constexpr (!HILO) {
                for (u32 tile = 24u + (warp - 2u); tile < 64u; tile += 6u) { if (dwy_kdec_tile(sm, tile, buf, cnt, lane)) bad = true; }
            }
            // Barrier 3: diagonal xcol blocks and kdec ready.
            __syncthreads();

            // Warp-shuffle off-diagonal A_21 block.
            {
                u32 hw = lane >> 4u, br = lane & 15u, bc = (warp << 1u) + hw;
                float t_val = 0.0f, b_rc = 0.0f;
                if (cnt > 16u && 16u + br < cnt) {
                    for (u32 km = bc; km < 16u; km++) t_val = fmaf(sc.inv.m[16u + br][km], sc.inv.xcol[km][bc], t_val);
                }
                u32 hw_base = lane & 16u;
#pragma unroll
                for (u32 km = 0u; km < 16u; km++) {
                    b_rc = fmaf(sc.inv.xcol[16u + br][16u + km], __shfl_sync(0xFFFFFFFFu, t_val, hw_base | km), b_rc);
                }
                float av = (cnt > 16u && 16u + br < cnt) ? -b_rc : 0.0f;
                if (!(fabsf(av) <= 16.0f)) bad = true;
                u16 ah = cdl_to_bf16(av); a_hi[16u + br][bc] = ah;
                if constexpr (HILO) sm.stage.main.a_lo[16u + br][bc] = cdl_to_bf16(av - cdl_from_bf16(ah));
            }
            // Barrier 4: a_hi ready and fallback flag reduced.
            if (__syncthreads_or(bad ? 1 : 0) != 0) {
                if (mono && tid < cnt) sm.row_idx[tid] = r_min + ch_base + tid;
                if (mono) __syncthreads();
                dwy_seq_chunk(
                    sm.row_idx, sc, st, q, k, v, decay, rate, out, scale,
                    heads, kv_heads, width, h, kh, v_base, cnt, io_flags, tid, vi0, vi1, t);
                ch_base += cnt; buf ^= 1u;
                if (pipe_kq && ch_base < total) stage_kq_gb(ch_base, min(32u, total - ch_base));
                continue;
            }

            // Prefetch BF16 V during fused S^T @ [K^T, Q^T].
            if (v_bf16) {
                u32 d8 = (tid & 15u) << 3u;
#pragma unroll
                for (u32 it = 0u; it < 2u; it++) {
                    u32 ti = (it << 4u) + (tid >> 4u);
                    if (ti < cnt) {
                        u64 vr = (u64(row_at(ti)) * u64(heads) + u64(h)) * u64(width) + u64(v_base + d8);
                        dwy_cp16(&sc.v[ti][d8], reinterpret_cast<const u16*>(v) + vr);
                    }
                }
                dwy_cp_commit();
            }
            float p_tile[4][4], q_tile[4][4];
            dwy_gemm_st_kq<HILO>(p_tile, q_tile, st, sm.k, sm_q, lane);
            // Barrier 5: V ready, overlap next K/Q prefetch.
            if (v_bf16) { dwy_cp_wait0(); __syncthreads(); }
            if (pipe_kq && ch_base + cnt < total) stage_kq_gb(ch_base + cnt, min(32u, total - (ch_base + cnt)));

            // Form R^T and U^T = R^T @ A^T in registers.
            auto upd_r = [&](u32 ti, float& p0, float& p1) {
                if (ti < cnt) {
                    float eg = sm.exp_g[buf][ti], bt = sm.beta[buf][ti], v0, v1;
                    if (v_bf16) { v0 = cdl_from_bf16(sc.v[ti][vi0]); v1 = cdl_from_bf16(sc.v[ti][vi1]); }
                    else { u64 vr = (u64(row_at(ti)) * u64(heads) + u64(h)) * u64(width) + u64(v_base); v0 = v[vr + vi0]; v1 = v[vr + vi1]; }
                    p0 = (v0 - eg * p0) * bt; p1 = (v1 - eg * p1) * bt;
                } else { p0 = 0.0f; p1 = 0.0f; }
            };
#pragma unroll
            for (u32 nt = 0u; nt < 4u; nt++) {
                u32 t0 = (nt << 3u) + (t << 1u);
                upd_r(t0, p_tile[nt][0], p_tile[nt][2]); upd_r(t0 + 1u, p_tile[nt][1], p_tile[nt][3]);
            }
            u32 p_hi[2][4], p_lo[2][4], u_hi[2][4], u_lo[2][4];
#pragma unroll
            for (u32 ks = 0u; ks < 2u; ks++) dwy_pack_tile<HILO>(p_hi[ks], p_lo[ks], p_tile[ks << 1u], p_tile[(ks << 1u) + 1u]);
            if constexpr (HILO) {
                dwy_gemm_u_half_hilo<0u>(u_hi[0], u_lo[0], p_hi, p_lo, a_hi, sm.stage.main.a_lo, lane);
                dwy_gemm_u_half_hilo<2u>(u_hi[1], u_lo[1], p_hi, p_lo, a_hi, sm.stage.main.a_lo, lane);
            } else {
                float u_tile[4][4] = {};
                dwy_gemm_pre_lower(u_tile, p_hi, a_hi, lane);
#pragma unroll
                for (u32 ks = 0u; ks < 2u; ks++) dwy_pack_tile<false>(u_hi[ks], u_lo[ks], u_tile[ks << 1u], u_tile[(ks << 1u) + 1u]);
            }

            // Compute O^T and store chunk output.
#pragma unroll
            for (u32 nt = 0u; nt < 4u; nt++) {
                u32 t0 = (nt << 3u) + (t << 1u), t1 = t0 + 1u;
                float eg0 = (t0 < cnt) ? sm.exp_g[buf][t0] : 0.0f, eg1 = (t1 < cnt) ? sm.exp_g[buf][t1] : 0.0f;
                q_tile[nt][0] *= eg0; q_tile[nt][2] *= eg0; q_tile[nt][1] *= eg1; q_tile[nt][3] *= eg1;
            }
            float eg_last = sm.exp_g[buf][cnt - 1u];
            dwy_gemm_pre_lower(q_tile, u_hi, l_hi, lane);
            if constexpr (HILO) {
                dwy_gemm_pre_lower(q_tile, u_lo, l_hi, lane);
                dwy_gemm_pre_lower(q_tile, u_hi, sm.stage.main.l_lo, lane);
            }
            if (o_bf16) {
                // Coalesced 32B BF16 store via warp shuffles.
                u32 odd = g & 1u, p2 = (g >> 1u) & 1u, col_off = (warp << 4u) + (p2 << 3u) + ((g >> 2u) << 2u);
#pragma unroll
                for (u32 nt = 0u; nt < 4u; nt++) {
                    u32 a01 = cdl_pack_bf16(q_tile[nt][0] * scale, q_tile[nt][1] * scale);
                    u32 b01 = cdl_pack_bf16(q_tile[nt][2] * scale, q_tile[nt][3] * scale);
                    u32 ra = __shfl_xor_sync(0xFFFFFFFFu, odd ? (a01 & 0xFFFFu) : (a01 >> 16u), 4u);
                    u32 rb = __shfl_xor_sync(0xFFFFFFFFu, odd ? (b01 & 0xFFFFu) : (b01 >> 16u), 4u);
                    u32 lo = odd ? (ra | (a01 & 0xFFFF0000u)) : ((a01 & 0xFFFFu) | (ra << 16u));
                    u32 hi = odd ? (rb | (b01 & 0xFFFF0000u)) : ((b01 & 0xFFFFu) | (rb << 16u));
                    u32 peer = __shfl_xor_sync(0xFFFFFFFFu, p2 ? lo : hi, 8u);
                    uint2 out4 = p2 ? make_uint2(peer, hi) : make_uint2(lo, peer);
                    u32 ti = (nt << 3u) + (t << 1u) + odd;
                    if (ti < cnt) {
                        u64 ob = (u64(row_at(ti)) * u64(heads) + u64(h)) * u64(width) + u64(v_base + col_off);
                        *reinterpret_cast<uint2*>(reinterpret_cast<u16*>(out) + ob) = out4;
                    }
                }
            } else {
                auto st_o = [&](u32 ti, float v0, float v1) {
                    if (ti < cnt) {
                        u64 ob = (u64(row_at(ti)) * u64(heads) + u64(h)) * u64(width) + u64(v_base);
                        out[ob + vi0] = v0 * scale; out[ob + vi1] = v1 * scale;
                    }
                };
#pragma unroll
                for (u32 nt = 0u; nt < 4u; nt++) {
                    u32 t0 = (nt << 3u) + (t << 1u);
                    st_o(t0, q_tile[nt][0], q_tile[nt][2]); st_o(t0 + 1u, q_tile[nt][1], q_tile[nt][3]);
                }
            }

            // Decay and update register-resident state S^T += U^T @ K_dec^T.
#pragma unroll
            for (u32 ki = 0u; ki < 16u; ki++) {
                st[ki][0] *= eg_last; st[ki][1] *= eg_last; st[ki][2] *= eg_last; st[ki][3] *= eg_last;
            }
            u32 b_row = ((lane >> 4u) << 3u) + (lane & 7u), b_col = ((lane >> 3u) & 1u) << 3u;
            if constexpr (HILO) {
                __syncthreads();
#pragma unroll 1
                for (u32 it = 0u; it < 8u; it++) {
                    u32 lin = tid + (it << 8u), ti = lin >> 6u, kd = (lin & 63u) << 1u;
                    if (ti < cnt) {
                        u32 k2 = dwy_ld_u32(&sm.k[ti][kd]); float ed = sm.exp_dec[buf][ti];
                        float v0 = cdl_from_bf16(u16(k2)) * ed, v1 = cdl_from_bf16(u16(k2 >> 16u)) * ed;
                        u16 h0 = cdl_to_bf16(v0), h1 = cdl_to_bf16(v1);
                        sm.stage.kdec.hi[kd][ti] = h0; sm.stage.kdec.lo[kd][ti] = cdl_to_bf16(v0 - cdl_from_bf16(h0));
                        sm.stage.kdec.hi[kd + 1u][ti] = h1; sm.stage.kdec.lo[kd + 1u][ti] = cdl_to_bf16(v1 - cdl_from_bf16(h1));
                    } else {
                        sm.stage.kdec.hi[kd][ti] = 0u; sm.stage.kdec.lo[kd][ti] = 0u;
                        sm.stage.kdec.hi[kd + 1u][ti] = 0u; sm.stage.kdec.lo[kd + 1u][ti] = 0u;
                    }
                }
                __syncthreads();
#pragma unroll
                for (u32 ks = 0u; ks < 2u; ks++) {
                    u32 c = (ks << 4u) + b_col;
#pragma unroll
                    for (u32 ki = 0u; ki < 16u; ki += 2u) {
                        u32 r = (ki << 3u) + b_row, bh[4], bl[4];
                        dwy_ldm_x4(bh, &sm.stage.kdec.hi[r][c]); dwy_ldm_x4(bl, &sm.stage.kdec.lo[r][c]);
                        dwy_mma(st[ki], u_hi[ks], &bh[0]); dwy_mma(st[ki + 1u], u_hi[ks], &bh[2]);
                        dwy_mma(st[ki], u_lo[ks], &bh[0]); dwy_mma(st[ki + 1u], u_lo[ks], &bh[2]);
                        dwy_mma(st[ki], u_hi[ks], &bl[0]); dwy_mma(st[ki + 1u], u_hi[ks], &bl[2]);
                    }
                }
                __syncthreads();
            } else {
#pragma unroll
                for (u32 ks = 0u; ks < 2u; ks++) {
                    u32 c = (ks << 4u) + b_col;
#pragma unroll
                    for (u32 ki = 0u; ki < 16u; ki += 2u) {
                        u32 b[4]; dwy_ldm_x4(b, &sm.kdec[(ki << 3u) + b_row][c]);
                        dwy_mma(st[ki], u_hi[ks], &b[0]); dwy_mma(st[ki + 1u], u_hi[ks], &b[2]);
                    }
                }
                if (!pipe_kq) __syncthreads();
            }
            ch_base += cnt; buf ^= 1u;
        }
    }

    if (mono && had_dup != 0u) {
        __syncthreads();
        u32 src_r = r_min + total - 1u;
        if (tid < 128u) {
            float v_dup = cdl_ld1(out, (u64(src_r) * u64(heads) + u64(h)) * u64(width) + u64(v_base + tid), o_bf16);
            for (u32 rr = r_min + total; rr < r_min + span_cnt; rr++) {
                cdl_st1(out, (u64(rr) * u64(heads) + u64(h)) * u64(width) + u64(v_base + tid), v_dup, o_bf16);
            }
        }
    }
    if ((store_flags & 1u) != 0u && (mono || sm.meta[4] != 0u)) {
        u64 sb = u64(sh) * 128ull * u64(width) + u64(v_base);
#pragma unroll
        for (u32 ki = 0u; ki < 16u; ki++) {
            u32 k0 = (ki << 3u) + (t << 1u), k1 = k0 + 1u;
            keep[sb + u64(k0) * u64(width) + u64(vi0)] = st[ki][0]; keep[sb + u64(k1) * u64(width) + u64(vi0)] = st[ki][1];
            keep[sb + u64(k0) * u64(width) + u64(vi1)] = st[ki][2]; keep[sb + u64(k1) * u64(width) + u64(vi1)] = st[ki][3];
        }
    }
}
#endif  // defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
}  // namespace

#define CDL_ENTRY(NAME, MG, DK, CH, VL, DEC, PK)                                                \
extern "C" __global__ __launch_bounds__(CDL_THREADS, MG) void NAME(                             \
    const float* q, const float* k, const float* v, const float* decay, const float* rate,      \
    const u32* slots, const u32* positions, const float* state, float* out, float* keep,        \
    float scale, u32 seqs, u32 heads, u32 kv_heads, u32 width, u32 rows, u32 store) {           \
    cdl_run<DK, CH, VL, DEC, PK>(q, k, v, decay, rate, slots, positions, state, out, keep,      \
        scale, seqs, heads, kv_heads, width, rows, store);                                      \
}
CDL_ENTRY(cuda_delta_dec128, CDL_DEC_GROUPS, 128u, 16u, 4u, true, false)
CDL_ENTRY(cuda_delta_128, CDL_C128_GROUPS, 128u, 8u, 2u, false, false)
CDL_ENTRY(cuda_delta_64, CDL_C64_GROUPS, 64u, 8u, 2u, false, false)
CDL_ENTRY(cuda_delta_dec128_bf16, CDL_DEC_GROUPS, 128u, 16u, 4u, true, true)
CDL_ENTRY(cuda_delta_128_bf16, CDL_C128_GROUPS, 128u, 8u, 2u, false, true)
CDL_ENTRY(cuda_delta_64_bf16, CDL_C64_GROUPS, 64u, 8u, 2u, false, true)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define DWY_BODY(HILO) dwy_run<HILO>(q, k, v, decay, rate, slots, positions, state, out, keep, \
    scale, seqs, heads, kv_heads, width, rows, store)
#else
#define DWY_BODY(HILO) ((void)q, (void)k, (void)v, (void)decay, (void)rate, (void)slots,      \
    (void)positions, (void)state, (void)out, (void)keep, (void)scale, (void)seqs, (void)heads, \
    (void)kv_heads, (void)width, (void)rows, (void)store)
#endif
#define DWY_ENTRY(NAME, MG, HILO)                                                               \
extern "C" __global__ __launch_bounds__(DWY_THREADS, MG) void NAME(                             \
    const float* q, const float* k, const float* v, const float* decay, const float* rate,      \
    const u32* slots, const u32* positions, const float* state, float* out, float* keep,        \
    float scale, u32 seqs, u32 heads, u32 kv_heads, u32 width, u32 rows, u32 store) {           \
    DWY_BODY(HILO);                                                                             \
}
DWY_ENTRY(cuda_delta_wy128_reg32, DWY_GROUPS, true)
DWY_ENTRY(cuda_delta_wy128_bf16, DWY_GROUPS, false)
#endif  // defined(TESSERA_CUDA)
