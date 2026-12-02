// Native CUDA Gated DeltaNet ragged recurrence and WY kernels.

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
    u32 r;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
    return r;
#else
    return u32(cdl_to_bf16(a)) | (u32(cdl_to_bf16(b)) << 16u);
#endif
}

TESSERA_FN float cdl_ld1(const float* p, u64 idx, bool bf16) {
    return bf16 ? cdl_from_bf16(reinterpret_cast<const u16*>(p)[idx]) : p[idx];
}

TESSERA_FN void cdl_st1(float* p, u64 idx, float v, bool bf16) {
    if (bf16) reinterpret_cast<u16*>(p)[idx] = cdl_to_bf16(v);
    else p[idx] = v;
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
    for (u32 off = 16u; off > 0u; off >>= 1u) v = min(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}

TESSERA_FN float cdl_sum(float x) {
    x += __shfl_xor_sync(0xFFFFFFFFu, x, 4);
    x += __shfl_xor_sync(0xFFFFFFFFu, x, 8);
    return x + __shfl_xor_sync(0xFFFFFFFFu, x, 16);
}

// Value vector for one key row.
template <u32 N>
struct alignas(4 * N) CdlVec {
    float v[N];
};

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
    if constexpr (N == 4u) {
        *reinterpret_cast<uint2*>(bp) = make_uint2(
            cdl_pack_bf16(val.v[0], val.v[1]), cdl_pack_bf16(val.v[2], val.v[3]));
    } else {
        *reinterpret_cast<u32*>(bp) = cdl_pack_bf16(val.v[0], val.v[1]);
    }
}

// Shared workspace for exact F32-accumulation decode and chunk scans.
template <u32 DK, u32 CHUNK>
struct alignas(16) CdlSmem {
    u32 first_sg[4];
    u32 r[CHUNK];
    u32 pos[CHUNK];
    float fade[CHUNK];
    float rate[CHUNK];
    float k[CHUNK][DK];
    float q[CHUNK][DK];
    u32 cnt;
    u32 next;
};

static_assert(sizeof(CdlSmem<128u, 16u>) == 16672u, "dec128 smem");
static_assert(sizeof(CdlSmem<128u, 8u>) == 8352u, "chunk128 smem");
static_assert(sizeof(CdlSmem<64u, 8u>) == 4256u, "chunk64 smem");

// One delta recurrence step over I_PER key rows.
template <u32 I_PER, u32 N>
TESSERA_FN CdlVec<N> cdl_step(
    CdlVec<N> st[I_PER], const float* kr, const float* qr,
    CdlVec<N> vin, float fade, float beta, float scale) {
    CdlVec<N> a0 = {}, a1 = {};
#pragma unroll
    for (u32 g = 0u; g < I_PER; g += 4u) {
        float4 k4 = *reinterpret_cast<const float4*>(kr + g);
#pragma unroll
        for (u32 n = 0u; n < N; n++) {
            st[g].v[n] *= fade; st[g + 1u].v[n] *= fade;
            st[g + 2u].v[n] *= fade; st[g + 3u].v[n] *= fade;
            a0.v[n] = fmaf(st[g].v[n], k4.x, fmaf(st[g + 1u].v[n], k4.y, a0.v[n]));
            a1.v[n] = fmaf(st[g + 2u].v[n], k4.z, fmaf(st[g + 3u].v[n], k4.w, a1.v[n]));
        }
    }
    CdlVec<N> chg;
#pragma unroll
    for (u32 n = 0u; n < N; n++) chg.v[n] = (vin.v[n] - cdl_sum(a0.v[n] + a1.v[n])) * beta;
    CdlVec<N> o0 = {}, o1 = {};
#pragma unroll
    for (u32 g = 0u; g < I_PER; g += 4u) {
        float4 k4 = *reinterpret_cast<const float4*>(kr + g);
        float4 q4 = *reinterpret_cast<const float4*>(qr + g);
#pragma unroll
        for (u32 n = 0u; n < N; n++) {
            st[g].v[n] = fmaf(k4.x, chg.v[n], st[g].v[n]);
            st[g + 1u].v[n] = fmaf(k4.y, chg.v[n], st[g + 1u].v[n]);
            st[g + 2u].v[n] = fmaf(k4.z, chg.v[n], st[g + 2u].v[n]);
            st[g + 3u].v[n] = fmaf(k4.w, chg.v[n], st[g + 3u].v[n]);
            o0.v[n] = fmaf(st[g].v[n], q4.x, fmaf(st[g + 1u].v[n], q4.y, o0.v[n]));
            o1.v[n] = fmaf(st[g + 2u].v[n], q4.z, fmaf(st[g + 3u].v[n], q4.w, o1.v[n]));
        }
    }
#pragma unroll
    for (u32 n = 0u; n < N; n++) o0.v[n] = cdl_sum(o0.v[n] + o1.v[n]) * scale;
    return o0;
}

template <u32 I_PER, typename V>
TESSERA_FN void cdl_zero(V st[I_PER]) {
#pragma unroll
    for (u32 u = 0u; u < I_PER; u++) st[u] = V{};
}

template <u32 I_PER, typename V>
TESSERA_FN void cdl_load(V st[I_PER], const float* base, u32 width) {
#pragma unroll
    for (u32 u = 0u; u < I_PER; u++) st[u] = *reinterpret_cast<const V*>(base + u64(u) * u64(width));
}

template <u32 I_PER, typename V>
TESSERA_FN void cdl_store(const V st[I_PER], float* base, u32 width) {
#pragma unroll
    for (u32 u = 0u; u < I_PER; u++) *reinterpret_cast<V*>(base + u64(u) * u64(width)) = st[u];
}

// Loads chunk decay, rate, key, and query vectors into shared.
template <u32 DK, u32 CHUNK>
TESSERA_FN void cdl_stage(
    CdlSmem<DK, CHUNK>& sm, const float* q, const float* k,
    const float* decay, const float* rate, u32 io_flags,
    u32 cnt, u32 heads, u32 kv_heads, u32 h, u32 kh, u32 tid) {
    u32 warp = tid >> 5u, lane = tid & 31u;
    if (tid < cnt) {
        u64 idx = u64(sm.r[tid]) * u64(heads) + u64(h);
        sm.fade[tid] = expf(cdl_ld1(decay, idx, (io_flags & 8u) != 0u));
        sm.rate[tid] = cdl_ld1(rate, idx, (io_flags & 16u) != 0u);
    }
    constexpr u32 DK4 = DK / 4u;
    if (lane < DK4) {
        u32 col = lane << 2u;
        for (u32 c = warp; c < cnt; c += 4u) {
            u64 base = u64(sm.r[c] * kv_heads + kh) * u64(DK) + u64(col);
            *reinterpret_cast<float4*>(&sm.k[c][col]) = cdl_ld4(k, base, (io_flags & 2u) != 0u);
            *reinterpret_cast<float4*>(&sm.q[c][col]) = cdl_ld4(q, base, (io_flags & 1u) != 0u);
        }
    }
}

// Unified coalesced decode and multi-chunk recurrence body with F32/BF16 I/O.
template <u32 DK, u32 CHUNK, u32 VEC, bool SINGLE_PASS, bool PACKED>
TESSERA_FN void cdl_run(
    const float* q, const float* k, const float* v, const float* decay, const float* rate,
    const u32* slots, const u32* positions, const float* state, float* out, float* keep,
    float scale, u32 seqs, u32 heads, u32 kv_heads, u32 width, u32 rows, u32 store_flags) {
    constexpr u32 I_PER = DK / 8u;
    constexpr u32 TILE_W = VEC * 16u;
    __shared__ CdlSmem<DK, CHUNK> sm;

    u32 io_flags = PACKED ? (store_flags >> 8u) : 0u;
    u32 j_tiles = (width + TILE_W - 1u) / TILE_W;
    u32 j_tile = blockIdx.x % j_tiles;
    u32 sh = blockIdx.x / j_tiles;
    u32 s = sh / heads, h = sh % heads;
    if (s >= seqs || rows == 0u) return;

    u32 tid = threadIdx.x, sg = tid >> 5u, lane = tid & 31u;
    u32 cursor = 0u;
    if constexpr (!SINGLE_PASS) {
        u32 hit = rows;
        for (u32 r = tid; r < rows; r += CDL_THREADS) {
            if (slots[r] == s) { hit = r; break; }
        }
        u32 wmin = cdl_warp_min(hit);
        if (lane == 0u) sm.first_sg[sg] = wmin;
        __syncthreads();
        cursor = min(min(sm.first_sg[0], sm.first_sg[1]), min(sm.first_sg[2], sm.first_sg[3]));
        if (cursor >= rows) return;
    }

    u32 kh = h / (heads / kv_heads);
    u32 i_part = lane >> 2u, i_base = i_part * I_PER;
    u32 j_col = j_tile * TILE_W + sg * (VEC * 4u) + (lane & 3u) * VEC;
    bool active = (j_col < width);
    u64 tile_off = (u64(sh) * u64(DK) + u64(i_base)) * u64(width) + u64(j_col);

    using V = CdlVec<VEC>;
    V st[I_PER];
    bool loaded = false;
    u32 prev = 0xFFFFFFFFu;
    V last = {};

    while (cursor < rows) {
        if (tid == 0u) {
            u32 cnt = 0u, r = cursor;
            while (r < rows && cnt < CHUNK) {
                if (slots[r] == s) { sm.r[cnt] = r; sm.pos[cnt] = positions[r]; cnt++; }
                r++;
            }
            sm.cnt = cnt;
            sm.next = SINGLE_PASS ? rows : r;
        }
        __syncthreads();
        u32 cnt = sm.cnt;
        cursor = sm.next;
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
        if constexpr (!SINGLE_PASS) {
            if (cursor < rows) __syncthreads();
        }
    }

    if ((PACKED ? ((store_flags & 1u) != 0u) : (store_flags != 0u)) && loaded && active) cdl_store<I_PER>(st, keep + tile_off, width);
}

// Static shared layouts for 32-row chunkwise WY prefill (<=48 KB).
union alignas(16) DwyScratch {
    struct { float m[32][36]; float xcol[32][33]; } inv;
    u16 v[32][136];
    struct { float q[128]; float k[128]; float v[128]; } seq;
};

struct alignas(16) DwySmemFast {
    u32 row_idx[32], meta[8];
    float g[32], beta[32], exp_g[32], exp_dec[32];
    u16 k[32][136], q[32][136], kdec[128][40];
    DwyScratch scratch;
    u16 a_hi[32][40], l_hi[32][40];
};

struct alignas(16) DwySmemHilo {
    u32 row_idx[32], meta[8];
    float g[32], beta[32], exp_g[32], exp_dec[32];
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

static_assert(sizeof(DwySmemFast) == 42272u, "DwySmemFast size");
static_assert(sizeof(DwySmemHilo) == 37152u, "DwySmemHilo size");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

TESSERA_FN u32 dwy_ld_u32(const u16* ptr) { return *reinterpret_cast<const u32*>(ptr); }

TESSERA_FN u32 dwy_pack_lo_from(float a, float b, u32 hi) {
    return cdl_pack_bf16(a - cdl_from_bf16(u16(hi)), b - cdl_from_bf16(u16(hi >> 16u)));
}

TESSERA_FN void dwy_mma(float d[4], const u32 a[4], const u32 b[2]) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

TESSERA_FN void dwy_cp16(void* dst_sm, const void* src_gl) {
    u32 dst = static_cast<u32>(__cvta_generic_to_shared(dst_sm));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src_gl));
}

TESSERA_FN void dwy_cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
TESSERA_FN void dwy_cp_wait0() { asm volatile("cp.async.wait_group 0;\n" ::); }

// Multiply 16x128 FP32 state by 32x128 BF16 RHS.
template <bool HILO>
TESSERA_FN void dwy_gemm_st(
    float out[4][4], const float st[16][4], const u16 rhs[32][136], u32 g, u32 t) {
#pragma unroll
    for (u32 nt = 0u; nt < 4u; nt++) out[nt][0] = out[nt][1] = out[nt][2] = out[nt][3] = 0.0f;
#pragma unroll
    for (u32 ks = 0u; ks < 8u; ks++) {
        u32 ki0 = ks << 1u, ki1 = ki0 + 1u, k0 = ks << 4u;
        u32 ah[4] = {
            cdl_pack_bf16(st[ki0][0], st[ki0][1]), cdl_pack_bf16(st[ki0][2], st[ki0][3]),
            cdl_pack_bf16(st[ki1][0], st[ki1][1]), cdl_pack_bf16(st[ki1][2], st[ki1][3]),
        };
        u32 al[4];
        if constexpr (HILO) {
            al[0] = dwy_pack_lo_from(st[ki0][0], st[ki0][1], ah[0]);
            al[1] = dwy_pack_lo_from(st[ki0][2], st[ki0][3], ah[1]);
            al[2] = dwy_pack_lo_from(st[ki1][0], st[ki1][1], ah[2]);
            al[3] = dwy_pack_lo_from(st[ki1][2], st[ki1][3], ah[3]);
        }
#pragma unroll
        for (u32 nt = 0u; nt < 4u; nt++) {
            u32 nr = (nt << 3u) + g, c = k0 + (t << 1u);
            u32 b[2] = {dwy_ld_u32(&rhs[nr][c]), dwy_ld_u32(&rhs[nr][c + 8u])};
            dwy_mma(out[nt], ah, b);
            if constexpr (HILO) dwy_mma(out[nt], al, b);
        }
    }
}

// Multiply packed 16x32 BF16 registers by 32x32 BF16 matrix RHS^T.
TESSERA_FN void dwy_gemm_pre(
    float out[4][4], const u32 a_pack[2][4], const u16 rhs[32][40], u32 g, u32 t) {
#pragma unroll
    for (u32 ks = 0u; ks < 2u; ks++) {
        u32 k0 = ks << 4u;
#pragma unroll
        for (u32 nt = 0u; nt < 4u; nt++) {
            u32 nr = (nt << 3u) + g, c = k0 + (t << 1u);
            u32 b[2] = {dwy_ld_u32(&rhs[nr][c]), dwy_ld_u32(&rhs[nr][c + 8u])};
            dwy_mma(out[nt], a_pack[ks], b);
        }
    }
}

// Compute half of U^T = R^T @ A^T into BF16 registers.
template <bool HILO>
TESSERA_FN void dwy_gemm_u_half(
    u32 u_hi[4], u32 u_lo[4], const u32 p_hi[2][4], const u32 p_lo[2][4],
    const u16 a_hi[32][40], const u16 a_lo[32][40], u32 nt0, u32 g, u32 t) {
    float u2[2][4] = {{0}};
#pragma unroll
    for (u32 ks = 0u; ks < 2u; ks++) {
        u32 c = (ks << 4u) + (t << 1u);
#pragma unroll
        for (u32 d = 0u; d < 2u; d++) {
            u32 nr = ((nt0 + d) << 3u) + g;
            u32 bh[2] = {dwy_ld_u32(&a_hi[nr][c]), dwy_ld_u32(&a_hi[nr][c + 8u])};
            dwy_mma(u2[d], p_hi[ks], bh);
            if constexpr (HILO) {
                dwy_mma(u2[d], p_lo[ks], bh);
                u32 bl[2] = {dwy_ld_u32(&a_lo[nr][c]), dwy_ld_u32(&a_lo[nr][c + 8u])};
                dwy_mma(u2[d], p_hi[ks], bl);
            }
        }
    }
    u_hi[0] = cdl_pack_bf16(u2[0][0], u2[0][1]);
    u_hi[1] = cdl_pack_bf16(u2[0][2], u2[0][3]);
    u_hi[2] = cdl_pack_bf16(u2[1][0], u2[1][1]);
    u_hi[3] = cdl_pack_bf16(u2[1][2], u2[1][3]);
    if constexpr (HILO) {
        u_lo[0] = dwy_pack_lo_from(u2[0][0], u2[0][1], u_hi[0]);
        u_lo[1] = dwy_pack_lo_from(u2[0][2], u2[0][3], u_hi[1]);
        u_lo[2] = dwy_pack_lo_from(u2[1][0], u2[1][1], u_hi[2]);
        u_lo[3] = dwy_pack_lo_from(u2[1][2], u2[1][3], u_hi[3]);
    }
}

// Exact F32 sequential fallback when WY inversion is unstable.
TESSERA_FN void dwy_seq_chunk(
    const u32* row_idx, DwyScratch& scratch, float st[16][4],
    const float* q, const float* k, const float* v, const float* decay, const float* rate,
    float* out, float scale, u32 heads, u32 kv_heads, u32 width, u32 h, u32 kh,
    u32 v_base, u32 cnt, u32 io_flags, u32 tid, u32 vi0, u32 vi1, u32 t) {
#pragma unroll 1
    for (u32 step = 0u; step < cnt; step++) {
        u32 row = row_idx[step];
        u64 rh = u64(row) * u64(heads) + u64(h);
        float fade = expf(cdl_ld1(decay, rh, (io_flags & 8u) != 0u));
        float b_val = cdl_ld1(rate, rh, (io_flags & 16u) != 0u);
        if (tid < 128u) {
            u64 kq = (u64(row) * u64(kv_heads) + u64(kh)) * 128ull + u64(tid);
            scratch.seq.q[tid] = cdl_ld1(q, kq, (io_flags & 1u) != 0u);
            scratch.seq.k[tid] = cdl_ld1(k, kq, (io_flags & 2u) != 0u);
            scratch.seq.v[tid] = cdl_ld1(v, rh * u64(width) + u64(v_base + tid), (io_flags & 4u) != 0u);
        }
        __syncthreads();
        float seen0 = 0.0f, seen1 = 0.0f;
#pragma unroll
        for (u32 ki = 0u; ki < 16u; ki++) {
            u32 k0 = (ki << 3u) + (t << 1u);
            float kv0 = scratch.seq.k[k0], kv1 = scratch.seq.k[k0 + 1u];
            st[ki][0] *= fade; st[ki][1] *= fade; st[ki][2] *= fade; st[ki][3] *= fade;
            seen0 = fmaf(st[ki][0], kv0, fmaf(st[ki][1], kv1, seen0));
            seen1 = fmaf(st[ki][2], kv0, fmaf(st[ki][3], kv1, seen1));
        }
        seen0 += __shfl_xor_sync(0xFFFFFFFFu, seen0, 1u);
        seen0 += __shfl_xor_sync(0xFFFFFFFFu, seen0, 2u);
        seen1 += __shfl_xor_sync(0xFFFFFFFFu, seen1, 1u);
        seen1 += __shfl_xor_sync(0xFFFFFFFFu, seen1, 2u);
        float ch0 = (scratch.seq.v[vi0] - seen0) * b_val;
        float ch1 = (scratch.seq.v[vi1] - seen1) * b_val;
        float rd0 = 0.0f, rd1 = 0.0f;
#pragma unroll
        for (u32 ki = 0u; ki < 16u; ki++) {
            u32 k0 = (ki << 3u) + (t << 1u);
            float kv0 = scratch.seq.k[k0], kv1 = scratch.seq.k[k0 + 1u];
            float qv0 = scratch.seq.q[k0], qv1 = scratch.seq.q[k0 + 1u];
            st[ki][0] = fmaf(kv0, ch0, st[ki][0]); st[ki][1] = fmaf(kv1, ch0, st[ki][1]);
            st[ki][2] = fmaf(kv0, ch1, st[ki][2]); st[ki][3] = fmaf(kv1, ch1, st[ki][3]);
            rd0 = fmaf(st[ki][0], qv0, fmaf(st[ki][1], qv1, rd0));
            rd1 = fmaf(st[ki][2], qv0, fmaf(st[ki][3], qv1, rd1));
        }
        rd0 += __shfl_xor_sync(0xFFFFFFFFu, rd0, 1u);
        rd0 += __shfl_xor_sync(0xFFFFFFFFu, rd0, 2u);
        rd1 += __shfl_xor_sync(0xFFFFFFFFu, rd1, 1u);
        rd1 += __shfl_xor_sync(0xFFFFFFFFu, rd1, 2u);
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

// Unified 32-row static-SMEM WY prefill body.
template <bool HILO>
TESSERA_FN void dwy_run(
    const float* q, const float* k, const float* v, const float* decay, const float* rate,
    const u32* slots, const u32* positions, const float* state, float* out, float* keep,
    float scale, u32 seqs, u32 heads, u32 kv_heads, u32 width, u32 rows, u32 store_flags) {
    u32 io_flags = store_flags >> 8u;
    u32 v_tiles = width >> 7u;
    u32 sh = blockIdx.x / v_tiles, s = sh / heads, h = sh % heads;
    u32 v_base = (blockIdx.x % v_tiles) << 7u;
    if (s >= seqs || rows == 0u) return;

    u32 kh = h / (heads / kv_heads), tid = threadIdx.x;
    {
        bool hit = false;
        for (u32 r = tid; r < rows; r += DWY_THREADS) if (slots[r] == s) { hit = true; break; }
        if (__syncthreads_or(hit ? 1 : 0) == 0) return;
    }

    u32 warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 vi0 = (warp << 4u) + g, vi1 = vi0 + 8u;

    using SmemT = typename DwyCond<HILO, DwySmemHilo, DwySmemFast>::type;
    __shared__ SmemT sm;

    auto get_q = [&]() -> u16 (&)[32][136] { if constexpr (HILO) return sm.stage.main.q; else return sm.q; };
    auto get_scratch = [&]() -> DwyScratch& { if constexpr (HILO) return sm.stage.main.scratch; else return sm.scratch; };
    auto get_a_hi = [&]() -> u16 (&)[32][40] { if constexpr (HILO) return sm.stage.main.a_hi; else return sm.a_hi; };
    auto get_l_hi = [&]() -> u16 (&)[32][40] { if constexpr (HILO) return sm.stage.main.l_hi; else return sm.l_hi; };

    if (tid == 0u) { sm.meta[4] = 0u; sm.meta[5] = 0xFFFFFFFFu; sm.meta[6] = 0xFFFFFFFFu; sm.meta[7] = 0u; }
    __syncthreads();

    float st[16][4];
#pragma unroll
    for (u32 ki = 0u; ki < 16u; ki++) st[ki][0] = st[ki][1] = st[ki][2] = st[ki][3] = 0.0f;

    while (sm.meta[7] < rows) {
        u32 cursor = sm.meta[7], cnt = 0u, action = 0u;
        bool fast_ok = false;
        if (cursor + 32u <= rows) {
            bool ok = true;
            if (tid < 32u) {
                u32 idx = cursor + tid, po = positions[idx];
                u32 pprev = (tid == 0u) ? sm.meta[5] : positions[idx - 1u];
                ok = (slots[idx] == s) && (po != pprev) && !(po == 0u && (sm.meta[4] != 0u || tid > 0u));
            }
            fast_ok = (__syncthreads_and(ok ? 1 : 0) != 0);
        }
        if (fast_ok) {
            if (tid < 32u) sm.row_idx[tid] = cursor + tid;
            cnt = 32u;
            if (sm.meta[4] == 0u) action = (positions[cursor] == 0u) ? 2u : 1u;
            __syncthreads();
            if (tid == 0u) {
                sm.meta[4] = 1u; sm.meta[5] = positions[cursor + 31u];
                sm.meta[6] = cursor + 31u; sm.meta[7] = cursor + 32u;
            }
        } else {
            if (tid == 0u) {
                u32 c = 0u, cur = cursor, act = 0u, l_loaded = sm.meta[4];
                u32 l_prev = sm.meta[5], l_dup = 0xFFFFFFFFu;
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
                    bool obf = (io_flags & 32u) != 0u;
                    u64 dst = (u64(dup_r) * u64(heads) + u64(h)) * u64(width) + u64(v_base + tid);
                    u32 pr = sm.meta[6];
                    float dv = (pr != 0xFFFFFFFFu)
                        ? cdl_ld1(out, (u64(pr) * u64(heads) + u64(h)) * u64(width) + u64(v_base + tid), obf)
                        : 0.0f;
                    cdl_st1(out, dst, dv, obf);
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
        }

        if (action == 2u) {
#pragma unroll
            for (u32 ki = 0u; ki < 16u; ki++) st[ki][0] = st[ki][1] = st[ki][2] = st[ki][3] = 0.0f;
        } else if (action == 1u) {
            u64 sb = u64(sh) * 128ull * u64(width) + u64(v_base);
#pragma unroll
            for (u32 ki = 0u; ki < 16u; ki++) {
                u32 k0 = (ki << 3u) + (t << 1u);
                st[ki][0] = state[sb + u64(k0) * u64(width) + u64(vi0)];
                st[ki][1] = state[sb + u64(k0 + 1u) * u64(width) + u64(vi0)];
                st[ki][2] = state[sb + u64(k0) * u64(width) + u64(vi1)];
                st[ki][3] = state[sb + u64(k0 + 1u) * u64(width) + u64(vi1)];
            }
        }
        __syncthreads();

        // Prefix scan log-decay and stage K, Q into shared memory.
        bool bad = false;
        if (tid < 32u) {
            u64 rh = (tid < cnt) ? (u64(sm.row_idx[tid]) * u64(heads) + u64(h)) : 0ull;
            float raw_g = (tid < cnt) ? cdl_ld1(decay, rh, (io_flags & 8u) != 0u) : 0.0f;
            if (!(raw_g <= 0.0f && raw_g >= -88.0f)) bad = true;
            float gv = (tid < cnt) ? fmaxf(fminf(raw_g, 0.0f), -88.0f) : 0.0f;
            float bv = (tid < cnt) ? cdl_ld1(rate, rh, (io_flags & 16u) != 0u) : 0.0f;
            float acc_g = gv;
#pragma unroll
            for (u32 off = 1u; off < 32u; off <<= 1u) {
                float p = __shfl_up_sync(0xFFFFFFFFu, acc_g, off);
                if (tid >= off) acc_g += p;
            }
            float g_last = __shfl_sync(0xFFFFFFFFu, acc_g, cnt - 1u);
            float eg = __expf(acc_g), ed = (tid < cnt) ? __expf(g_last - acc_g) : 0.0f;
            sm.g[tid] = acc_g; sm.beta[tid] = bv; sm.exp_g[tid] = eg; sm.exp_dec[tid] = ed;
            if (!(fabsf(eg) <= 64.0f && fabsf(ed) <= 64.0f && fabsf(bv) <= 16.0f)) bad = true;
        }
        {
            u16 (&sm_q)[32][136] = get_q();
            u32 d4 = (tid & 31u) << 2u;
#pragma unroll 1
            for (u32 it = 0u; it < 4u; it++) {
                u32 ti = (it << 3u) + (tid >> 5u);
                if (ti < cnt) {
                    u64 at = (u64(sm.row_idx[ti]) * u64(kv_heads) + u64(kh)) * 128ull + u64(d4);
                    float4 kf = cdl_ld4(k, at, (io_flags & 2u) != 0u);
                    float4 qf = cdl_ld4(q, at, (io_flags & 1u) != 0u);
                    if (!(fabsf(kf.x) <= 64.0f && fabsf(kf.y) <= 64.0f &&
                          fabsf(kf.z) <= 64.0f && fabsf(kf.w) <= 64.0f)) bad = true;
                    *reinterpret_cast<uint2*>(&sm.k[ti][d4]) = make_uint2(
                        cdl_pack_bf16(kf.x, kf.y), cdl_pack_bf16(kf.z, kf.w));
                    *reinterpret_cast<uint2*>(&sm_q[ti][d4]) = make_uint2(
                        cdl_pack_bf16(qf.x, qf.y), cdl_pack_bf16(qf.z, qf.w));
                } else {
                    *reinterpret_cast<uint2*>(&sm.k[ti][d4]) = make_uint2(0u, 0u);
                    *reinterpret_cast<uint2*>(&sm_q[ti][d4]) = make_uint2(0u, 0u);
                }
            }
        }
        __syncthreads();

        // Fused K @ K^T and Q @ K^T into M and L.
        {
            u16 (&sm_q)[32][136] = get_q();
            DwyScratch& sc = get_scratch();
            u16 (&a_hi)[32][40] = get_a_hi();
            u16 (&l_hi)[32][40] = get_l_hi();
            u32 rm = (warp >> 2u) << 4u, cn = (warp & 3u) << 3u;
            float kk[4] = {0.0f, 0.0f, 0.0f, 0.0f}, qk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
            for (u32 ks = 0u; ks < 8u; ks++) {
                u32 k0 = ks << 4u, c = k0 + (t << 1u);
                u32 ak[4] = {
                    dwy_ld_u32(&sm.k[rm + g][c]), dwy_ld_u32(&sm.k[rm + g + 8u][c]),
                    dwy_ld_u32(&sm.k[rm + g][c + 8u]), dwy_ld_u32(&sm.k[rm + g + 8u][c + 8u]),
                };
                u32 bk[2] = {dwy_ld_u32(&sm.k[cn + g][c]), dwy_ld_u32(&sm.k[cn + g][c + 8u])};
                u32 aq[4] = {
                    dwy_ld_u32(&sm_q[rm + g][c]), dwy_ld_u32(&sm_q[rm + g + 8u][c]),
                    dwy_ld_u32(&sm_q[rm + g][c + 8u]), dwy_ld_u32(&sm_q[rm + g + 8u][c + 8u]),
                };
                dwy_mma(kk, ak, bk);
                dwy_mma(qk, aq, bk);
            }
            u32 r0 = rm + g, r1 = r0 + 8u, c0 = cn + (t << 1u), c1 = c0 + 1u;
            auto write_ml = [&](u32 r, u32 c, float kv, float qv) {
                if (r < cnt && c == r) {
                    float d = sm.beta[r] * kv;
                    if (!(d >= -1.0f && d <= 2.0f)) bad = true;
                }
                if (r < cnt && c <= r) {
                    float dg = __expf(sm.g[r] - sm.g[c]), lv = dg * qv;
                    u16 lh = cdl_to_bf16(lv);
                    l_hi[r][c] = lh;
                    if constexpr (HILO) sm.stage.main.l_lo[r][c] = cdl_to_bf16(lv - cdl_from_bf16(lh));
                    sc.inv.m[r][c] = (c < r) ? (sm.beta[r] * dg * kv) : 0.0f;
                } else {
                    l_hi[r][c] = 0u;
                    if constexpr (HILO) sm.stage.main.l_lo[r][c] = 0u;
                    sc.inv.m[r][c] = 0.0f;
                }
            };
            write_ml(r0, c0, kk[0], qk[0]); write_ml(r0, c1, kk[1], qk[1]);
            write_ml(r1, c0, kk[2], qk[2]); write_ml(r1, c1, kk[3], qk[3]);
            __syncthreads();

            // Invert two 16x16 diagonal blocks of A in F32.
            if (warp < 2u) {
                u32 off = warp << 4u, blen = (cnt > off) ? min(16u, cnt - off) : 0u;
                if (lane < 16u) {
                    u32 col = lane;
                    float x0 = (col == 0u && 0u < blen) ? 1.0f : 0.0f;
                    sc.inv.xcol[off][off + col] = x0;
                    u16 ah0 = cdl_to_bf16(x0);
                    a_hi[off][off + col] = ah0;
                    if constexpr (HILO) sm.stage.main.a_lo[off][off + col] = 0u;
#pragma unroll 1
                    for (u32 r = 1u; r < 16u; r++) {
                        float acc = 0.0f;
                        for (u32 m = 0u; m < r; m++) {
                            acc = fmaf(sc.inv.m[off + r][off + m], sc.inv.xcol[off + m][off + col], acc);
                        }
                        float xv = (col == r)
                            ? ((r < blen) ? 1.0f : 0.0f)
                            : ((col < r && r < blen) ? -acc : 0.0f);
                        if (!(fabsf(xv) <= 16.0f)) bad = true;
                        sc.inv.xcol[off + r][off + col] = xv;
                        u16 ah = cdl_to_bf16(xv);
                        a_hi[off + r][off + col] = ah;
                        if constexpr (HILO) {
                            sm.stage.main.a_lo[off + r][off + col] = cdl_to_bf16(xv - cdl_from_bf16(ah));
                        }
                    }
                }
            } else if constexpr (!HILO) {
                u32 r_in = lane & 7u, c_in = lane >> 3u;
                for (u32 tile = warp - 2u; tile < 64u; tile += 6u) {
                    u32 ti = ((tile >> 4u) << 3u) + r_in, kd = ((tile & 15u) << 3u) + (c_in << 1u);
                    if (ti < cnt) {
                        u32 k2 = dwy_ld_u32(&sm.k[ti][kd]);
                        float ed = sm.exp_dec[ti];
                        sm.kdec[kd][ti] = cdl_to_bf16(cdl_from_bf16(u16(k2)) * ed);
                        sm.kdec[kd + 1u][ti] = cdl_to_bf16(cdl_from_bf16(u16(k2 >> 16u)) * ed);
                    } else {
                        sm.kdec[kd][ti] = 0u; sm.kdec[kd + 1u][ti] = 0u;
                    }
                }
            }
            __syncthreads();
            if (cnt > 16u) {
                u32 br = tid >> 4u, bc = tid & 15u;
                float t_rc = 0.0f;
                if (16u + br < cnt) {
                    for (u32 km = bc; km < 16u; km++) t_rc = fmaf(sc.inv.m[16u + br][km], sc.inv.xcol[km][bc], t_rc);
                }
                sc.inv.xcol[16u + br][bc] = t_rc;
            }
            {
                u32 br = tid >> 4u, bc = tid & 15u;
                a_hi[br][16u + bc] = 0u;
                if constexpr (HILO) sm.stage.main.a_lo[br][16u + bc] = 0u;
            }
            __syncthreads();
            {
                u32 br = tid >> 4u, bc = tid & 15u;
                float av = 0.0f;
                if (cnt > 16u && 16u + br < cnt) {
                    float b_rc = 0.0f;
                    for (u32 km = 0u; km <= br; km++) b_rc = fmaf(sc.inv.xcol[16u + br][16u + km], sc.inv.xcol[16u + km][bc], b_rc);
                    av = -b_rc;
                    if (!(fabsf(av) <= 16.0f)) bad = true;
                }
                u16 ah = cdl_to_bf16(av);
                a_hi[16u + br][bc] = ah;
                if constexpr (HILO) sm.stage.main.a_lo[16u + br][bc] = cdl_to_bf16(av - cdl_from_bf16(ah));
            }
            if (__syncthreads_or(bad ? 1 : 0) != 0) {
                dwy_seq_chunk(
                    sm.row_idx, sc, st, q, k, v, decay, rate, out, scale,
                    heads, kv_heads, width, h, kh, v_base, cnt, io_flags, tid, vi0, vi1, t);
                continue;
            }

            // Prefetch BF16 V while computing P^T = S^T @ K^T.
            bool v_bf16 = (io_flags & 4u) != 0u;
            if (v_bf16) {
                u32 d8 = (tid & 15u) << 3u;
#pragma unroll
                for (u32 it = 0u; it < 2u; it++) {
                    u32 ti = (it << 4u) + (tid >> 4u);
                    if (ti < cnt) {
                        u64 vr = (u64(sm.row_idx[ti]) * u64(heads) + u64(h)) * u64(width) + u64(v_base + d8);
                        dwy_cp16(&sc.v[ti][d8], reinterpret_cast<const u16*>(v) + vr);
                    }
                }
                dwy_cp_commit();
            }
            float p_tile[4][4];
            dwy_gemm_st<HILO>(p_tile, st, sm.k, g, t);
            if (v_bf16) { dwy_cp_wait0(); __syncthreads(); }

            // Form R^T and U^T = R^T @ A^T in registers.
            auto upd_r = [&](u32 ti, float& p0, float& p1) {
                if (ti < cnt) {
                    float eg = sm.exp_g[ti], bt = sm.beta[ti], v0, v1;
                    if (v_bf16) { v0 = cdl_from_bf16(sc.v[ti][vi0]); v1 = cdl_from_bf16(sc.v[ti][vi1]); }
                    else {
                        u64 vr = (u64(sm.row_idx[ti]) * u64(heads) + u64(h)) * u64(width) + u64(v_base);
                        v0 = v[vr + vi0]; v1 = v[vr + vi1];
                    }
                    p0 = (v0 - eg * p0) * bt;
                    p1 = (v1 - eg * p1) * bt;
                } else { p0 = 0.0f; p1 = 0.0f; }
            };
#pragma unroll
            for (u32 nt = 0u; nt < 4u; nt++) {
                u32 t0 = (nt << 3u) + (t << 1u);
                upd_r(t0, p_tile[nt][0], p_tile[nt][2]);
                upd_r(t0 + 1u, p_tile[nt][1], p_tile[nt][3]);
            }
            u32 p_hi[2][4], p_lo[2][4];
#pragma unroll
            for (u32 ks = 0u; ks < 2u; ks++) {
                u32 kt0 = ks << 1u, kt1 = kt0 + 1u;
                p_hi[ks][0] = cdl_pack_bf16(p_tile[kt0][0], p_tile[kt0][1]);
                p_hi[ks][1] = cdl_pack_bf16(p_tile[kt0][2], p_tile[kt0][3]);
                p_hi[ks][2] = cdl_pack_bf16(p_tile[kt1][0], p_tile[kt1][1]);
                p_hi[ks][3] = cdl_pack_bf16(p_tile[kt1][2], p_tile[kt1][3]);
                if constexpr (HILO) {
                    p_lo[ks][0] = dwy_pack_lo_from(p_tile[kt0][0], p_tile[kt0][1], p_hi[ks][0]);
                    p_lo[ks][1] = dwy_pack_lo_from(p_tile[kt0][2], p_tile[kt0][3], p_hi[ks][1]);
                    p_lo[ks][2] = dwy_pack_lo_from(p_tile[kt1][0], p_tile[kt1][1], p_hi[ks][2]);
                    p_lo[ks][3] = dwy_pack_lo_from(p_tile[kt1][2], p_tile[kt1][3], p_hi[ks][3]);
                }
            }
            u32 u_hi[2][4], u_lo[2][4];
            if constexpr (HILO) {
                dwy_gemm_u_half<true>(u_hi[0], u_lo[0], p_hi, p_lo, a_hi, sm.stage.main.a_lo, 0u, g, t);
                dwy_gemm_u_half<true>(u_hi[1], u_lo[1], p_hi, p_lo, a_hi, sm.stage.main.a_lo, 2u, g, t);
            } else {
                dwy_gemm_u_half<false>(u_hi[0], u_lo[0], p_hi, p_lo, a_hi, a_hi, 0u, g, t);
                dwy_gemm_u_half<false>(u_hi[1], u_lo[1], p_hi, p_lo, a_hi, a_hi, 2u, g, t);
            }

            // Compute O^T = (exp(G) * (S^T @ Q^T) + U^T @ L^T) * scale reusing p_tile.
            dwy_gemm_st<HILO>(p_tile, st, sm_q, g, t);
#pragma unroll
            for (u32 nt = 0u; nt < 4u; nt++) {
                u32 t0 = (nt << 3u) + (t << 1u), t1 = t0 + 1u;
                float eg0 = (t0 < cnt) ? sm.exp_g[t0] : 0.0f;
                float eg1 = (t1 < cnt) ? sm.exp_g[t1] : 0.0f;
                p_tile[nt][0] *= eg0; p_tile[nt][2] *= eg0;
                p_tile[nt][1] *= eg1; p_tile[nt][3] *= eg1;
            }
            dwy_gemm_pre(p_tile, u_hi, l_hi, g, t);
            if constexpr (HILO) {
                dwy_gemm_pre(p_tile, u_lo, l_hi, g, t);
                dwy_gemm_pre(p_tile, u_hi, sm.stage.main.l_lo, g, t);
            }
            if ((io_flags & 32u) != 0u) {
                if (v_bf16) __syncthreads();
#pragma unroll
                for (u32 nt = 0u; nt < 4u; nt++) {
                    u32 t0 = (nt << 3u) + (t << 1u), t1 = t0 + 1u;
                    sc.v[t0][vi0] = cdl_to_bf16(p_tile[nt][0] * scale);
                    sc.v[t0][vi1] = cdl_to_bf16(p_tile[nt][2] * scale);
                    sc.v[t1][vi0] = cdl_to_bf16(p_tile[nt][1] * scale);
                    sc.v[t1][vi1] = cdl_to_bf16(p_tile[nt][3] * scale);
                }
                __syncthreads();
                u32 d8 = (tid & 15u) << 3u;
#pragma unroll
                for (u32 it = 0u; it < 2u; it++) {
                    u32 ti = (it << 4u) + (tid >> 4u);
                    if (ti < cnt) {
                        u64 ob = (u64(sm.row_idx[ti]) * u64(heads) + u64(h)) * u64(width) + u64(v_base + d8);
                        *reinterpret_cast<uint4*>(reinterpret_cast<u16*>(out) + ob) =
                            *reinterpret_cast<const uint4*>(&sc.v[ti][d8]);
                    }
                }
            } else {
                auto st_o = [&](u32 ti, float v0, float v1) {
                    if (ti < cnt) {
                        u64 ob = (u64(sm.row_idx[ti]) * u64(heads) + u64(h)) * u64(width) + u64(v_base);
                        out[ob + vi0] = v0 * scale; out[ob + vi1] = v1 * scale;
                    }
                };
#pragma unroll
                for (u32 nt = 0u; nt < 4u; nt++) {
                    u32 t0 = (nt << 3u) + (t << 1u);
                    st_o(t0, p_tile[nt][0], p_tile[nt][2]);
                    st_o(t0 + 1u, p_tile[nt][1], p_tile[nt][3]);
                }
            }

            // Decay and update register-resident state S^T += U^T @ K_dec^T.
            float eg_last = sm.exp_g[cnt - 1u];
#pragma unroll
            for (u32 ki = 0u; ki < 16u; ki++) {
                st[ki][0] *= eg_last; st[ki][1] *= eg_last;
                st[ki][2] *= eg_last; st[ki][3] *= eg_last;
            }
            if constexpr (HILO) {
                __syncthreads();
#pragma unroll 1
                for (u32 it = 0u; it < 8u; it++) {
                    u32 lin = tid + (it << 8u), ti = lin >> 6u, kd = (lin & 63u) << 1u;
                    if (ti < cnt) {
                        u32 k2 = dwy_ld_u32(&sm.k[ti][kd]);
                        float ed = sm.exp_dec[ti];
                        float v0 = cdl_from_bf16(u16(k2)) * ed, v1 = cdl_from_bf16(u16(k2 >> 16u)) * ed;
                        u16 h0 = cdl_to_bf16(v0), h1 = cdl_to_bf16(v1);
                        sm.stage.kdec.hi[kd][ti] = h0;
                        sm.stage.kdec.lo[kd][ti] = cdl_to_bf16(v0 - cdl_from_bf16(h0));
                        sm.stage.kdec.hi[kd + 1u][ti] = h1;
                        sm.stage.kdec.lo[kd + 1u][ti] = cdl_to_bf16(v1 - cdl_from_bf16(h1));
                    } else {
                        sm.stage.kdec.hi[kd][ti] = 0u; sm.stage.kdec.lo[kd][ti] = 0u;
                        sm.stage.kdec.hi[kd + 1u][ti] = 0u; sm.stage.kdec.lo[kd + 1u][ti] = 0u;
                    }
                }
                __syncthreads();
#pragma unroll
                for (u32 ks = 0u; ks < 2u; ks++) {
                    u32 c = (ks << 4u) + (t << 1u);
#pragma unroll
                    for (u32 ki = 0u; ki < 16u; ki++) {
                        u32 r = (ki << 3u) + g;
                        u32 bh[2] = {dwy_ld_u32(&sm.stage.kdec.hi[r][c]), dwy_ld_u32(&sm.stage.kdec.hi[r][c + 8u])};
                        u32 bl[2] = {dwy_ld_u32(&sm.stage.kdec.lo[r][c]), dwy_ld_u32(&sm.stage.kdec.lo[r][c + 8u])};
                        dwy_mma(st[ki], u_hi[ks], bh);
                        dwy_mma(st[ki], u_lo[ks], bh);
                        dwy_mma(st[ki], u_hi[ks], bl);
                    }
                }
            } else {
#pragma unroll
                for (u32 ks = 0u; ks < 2u; ks++) {
                    u32 c = (ks << 4u) + (t << 1u);
#pragma unroll
                    for (u32 ki = 0u; ki < 16u; ki++) {
                        u32 r = (ki << 3u) + g;
                        u32 b[2] = {dwy_ld_u32(&sm.kdec[r][c]), dwy_ld_u32(&sm.kdec[r][c + 8u])};
                        dwy_mma(st[ki], u_hi[ks], b);
                    }
                }
            }
            __syncthreads();
        }
    }

    if ((store_flags & 1u) != 0u && sm.meta[4] != 0u) {
        u64 sb = u64(sh) * 128ull * u64(width) + u64(v_base);
#pragma unroll
        for (u32 ki = 0u; ki < 16u; ki++) {
            u32 k0 = (ki << 3u) + (t << 1u), k1 = k0 + 1u;
            keep[sb + u64(k0) * u64(width) + u64(vi0)] = st[ki][0];
            keep[sb + u64(k1) * u64(width) + u64(vi0)] = st[ki][1];
            keep[sb + u64(k0) * u64(width) + u64(vi1)] = st[ki][2];
            keep[sb + u64(k1) * u64(width) + u64(vi1)] = st[ki][3];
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
    cdl_run<DK, CH, VL, DEC, PK>(                                                               \
        q, k, v, decay, rate, slots, positions, state, out, keep,                               \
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
