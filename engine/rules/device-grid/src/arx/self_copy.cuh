// Direct local-rank copies overlapped with RDMA wait.

namespace arx {

using namespace tessera;

enum class Wire { F32, Bf16, Fp8 };

template <bool LOCAL_BF16>
struct Local {
    using type = float;
    static constexpr u64 BYTES = 4ull;
};

template <>
struct Local<true> {
    using type = u16;
    static constexpr u64 BYTES = 2ull;
};

// True when two byte ranges have no overlap.
TESSERA_FN bool ranges_disjoint(u64 a, u64 a_len, u64 b, u64 b_len) {
    return (a <= b && a_len <= b - a) || (b <= a && b_len <= a - b);
}

TESSERA_FN uint4 pack_bf16x8(float4 a, float4 b);
TESSERA_FN void unpack_bf16x8(uint4 pk, float4& a, float4& b);
TESSERA_FN void load_f32x16(const float* src, u64 blk, bool aligned, float4& v0, float4& v1,
                            float4& v2, float4& v3);
TESSERA_FN void store_f32x16(float* dst, u64 blk, bool aligned, float4 v0, float4 v1, float4 v2,
                             float4 v3);
TESSERA_FN void load_bf16x16(const u16* src, u64 blk, bool aligned, float4& v0, float4& v1,
                             float4& v2, float4& v3);
TESSERA_FN void store_bf16x16(u16* dst, u64 blk, bool aligned, float4 v0, float4 v1, float4 v2,
                              float4 v3);
TESSERA_FN prim::Fp8Blk pack_fp8_16(float4 v0, float4 v1, float4 v2, float4 v3);

template <bool LOCAL_BF16>
TESSERA_FN void load_local16(const typename Local<LOCAL_BF16>::type* src, u64 blk, bool aligned,
                             float4& v0, float4& v1, float4& v2, float4& v3) {
    if constexpr (LOCAL_BF16) {
        load_bf16x16(src, blk, aligned, v0, v1, v2, v3);
    } else {
        load_f32x16(src, blk, aligned, v0, v1, v2, v3);
    }
}

template <bool LOCAL_BF16>
TESSERA_FN void store_local16(typename Local<LOCAL_BF16>::type* dst, u64 blk, bool aligned,
                              float4 v0, float4 v1, float4 v2, float4 v3) {
    if constexpr (LOCAL_BF16) {
        store_bf16x16(dst, blk, aligned, v0, v1, v2, v3);
    } else {
        store_f32x16(dst, blk, aligned, v0, v1, v2, v3);
    }
}

// Copies local rank data directly with wire rounding.
template <Wire W, bool LOCAL_BF16 = false>
TESSERA_FN void copy_self_one(const typename Local<LOCAL_BF16>::type* src_r,
                              typename Local<LOCAL_BF16>::type* dst_r, u32 n, bool src_aligned,
                              bool dst_aligned) {
    u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    u32 stride = gridDim.x * blockDim.x;
    if constexpr (W == Wire::Fp8) {
        u32 n_chunks = n >> 10;
        u32 n_blks = n_chunks << 6;
        for (u32 j = tid; j < n_blks; j += stride) {
            float4 v0, v1, v2, v3;
            load_local16<LOCAL_BF16>(src_r, j, src_aligned, v0, v1, v2, v3);
            prim::unpack_fp8_blk(pack_fp8_16(v0, v1, v2, v3), v0, v1, v2, v3);
            store_local16<LOCAL_BF16>(dst_r, j, dst_aligned, v0, v1, v2, v3);
        }
        u32 base = n_chunks << 10;
        for (u32 i = tid; i < n - base; i += stride) dst_r[base + i] = src_r[base + i];
    } else if constexpr (LOCAL_BF16) {
        u32 v8 = (src_aligned && dst_aligned) ? (n >> 3) : 0u;
        for (u32 j = tid; j < v8; j += stride) {
            reinterpret_cast<uint4*>(dst_r)[j] = reinterpret_cast<const uint4*>(src_r)[j];
        }
        for (u32 i = (v8 << 3) + tid; i < n; i += stride) dst_r[i] = src_r[i];
    } else if constexpr (W == Wire::Bf16) {
        u32 v8 = (src_aligned && dst_aligned) ? (n >> 3) : 0u;
        for (u32 j = tid; j < v8; j += stride) {
            float4 a = reinterpret_cast<const float4*>(src_r)[u64(j) * 2ull];
            float4 b = reinterpret_cast<const float4*>(src_r)[u64(j) * 2ull + 1ull];
            unpack_bf16x8(pack_bf16x8(a, b), a, b);
            reinterpret_cast<float4*>(dst_r)[u64(j) * 2ull] = a;
            reinterpret_cast<float4*>(dst_r)[u64(j) * 2ull + 1ull] = b;
        }
        for (u32 i = (v8 << 3) + tid; i < n; i += stride) {
            dst_r[i] = prim::from_bits(u32(prim::to_bf16(src_r[i])) << 16);
        }
    } else {
        u32 v4 = (src_aligned && dst_aligned) ? (n >> 2) : 0u;
        for (u32 j = tid; j < v4; j += stride) {
            reinterpret_cast<float4*>(dst_r)[j] = reinterpret_cast<const float4*>(src_r)[j];
        }
        for (u32 i = (v4 << 2) + tid; i < n; i += stride) dst_r[i] = src_r[i];
    }
}

// Copies local rank columns directly for row-major all-gather.
template <bool LOCAL_BF16 = false>
TESSERA_FN void copy_self_rows(const typename Local<LOCAL_BF16>::type* src,
                               typename Local<LOCAL_BF16>::type* out, u32 rows, u32 width, u32 me,
                               u32 nr) {
    u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    u32 stride = gridDim.x * blockDim.x;
    u32 cols = width * nr;
    u32 mask = LOCAL_BF16 ? 7u : 3u;
    bool aligned = (width & mask) == 0u && (reinterpret_cast<u64>(src) & 15ull) == 0ull &&
                   (reinterpret_cast<u64>(out) & 15ull) == 0ull;
    if (aligned) {
        u32 shift = LOCAL_BF16 ? 3u : 2u;
        u32 wv = width >> shift;
        u32 totv = rows * wv;
        for (u32 q = tid; q < totv; q += stride) {
            u32 row = q / wv;
            u32 cv = q - row * wv;
            u64 s_off = u64(row) * width + (u64(cv) << shift);
            u64 d_off = u64(row) * cols + u64(me) * width + (u64(cv) << shift);
            if constexpr (LOCAL_BF16) {
                *reinterpret_cast<uint4*>(out + d_off) =
                    *reinterpret_cast<const uint4*>(src + s_off);
            } else {
                *reinterpret_cast<float4*>(out + d_off) =
                    *reinterpret_cast<const float4*>(src + s_off);
            }
        }
    } else {
        u32 tot = rows * width;
        for (u32 i = tid; i < tot; i += stride) {
            u32 row = i / width;
            u32 j = i - row * width;
            out[u64(row) * cols + u64(me) * width + j] = src[i];
        }
    }
}

}  // namespace arx
