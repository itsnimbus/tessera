#include <tessera/1/core>

#if defined(TESSERA_CUDA)

using namespace tessera;

static __device__ __forceinline__ u32 stage_hash(u32 x) {
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

static __device__ __forceinline__ u32 stage_claim(
    u32* ht_key, u32* slot_list, u32* count, u32 mask, u32 key) {
    u32 h = stage_hash(key) & mask;
#pragma unroll
    for (u32 probe = 0u; probe < 16u; probe++) {
        u32 cur = __ldcg(ht_key + h);
        if (cur == key) return h;
        if (cur == 0xFFFFFFFFu) {
            u32 prev = atomicCAS(ht_key + h, 0xFFFFFFFFu, key);
            if (prev == 0xFFFFFFFFu) {
                u32 idx = atomicAdd(count, 1u);
                slot_list[idx] = h;
                return h;
            }
            if (prev == key) return h;
        }
        h = (h + 1u) & mask;
    }
    return 0xFFFFFFFFu;
}

static __device__ __forceinline__ void stage_clear(u32* out, u32 cap) {
    u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    u32 stride = gridDim.x * blockDim.x;
    if (tid == 0u) *reinterpret_cast<uint4*>(out) = make_uint4(0u, 0u, 0u, 0u);
    uint4* ht4 = reinterpret_cast<uint4*>(out + 4u);
    uint4 empty = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
    for (u32 i = tid; i < (cap >> 2u); i += stride) ht4[i] = empty;
}

static __device__ __forceinline__ void stage_map(
    const u32* ids, const u32* slots, const u32* positions, const u32* page_table,
    u32* out, u32 rows, u32 keys, u32 context, u32 picks, u32 before, u32 after,
    u32 page_shift, u32 cap, u32 stage_ids_off) {
    u32 row = blockIdx.y;
    if (row >= rows) return;
    u32 slot = slots[row];
    u32 pos = positions[row];
    u32 from = (pos > before) ? (pos - before) : 0u;
    u32 to = (pos + after < keys) ? (pos + after + 1u) : keys;
    u32* ht_key = out + 4u;
    u32* slot_list = out + 4u + cap;
    u32* stage_ids = out + stage_ids_off;
    u64 row_off = u64(row) * picks;
    u64 pt_base = u64(slot) * context;
    u32 mask = cap - 1u;
    u32 row_mask = (1u << page_shift) - 1u;
    u32 stride = gridDim.x * blockDim.x;
    for (u32 p = blockIdx.x * blockDim.x + threadIdx.x; p < picks; p += stride) {
        u32 c = ids[row_off + p];
        if (c < from || c >= to || c >= 0x80000000u) {
            stage_ids[row_off + p] = 0xFFFFFFFFu;
            continue;
        }
        u32 e = page_table[pt_base + (c >> page_shift)];
        if ((e >> 30u) == 0u) {
            stage_ids[row_off + p] = c;
            continue;
        }
        u64 host_row = (u64(e & 0x3FFFFFFFu) << page_shift) | u64(c & row_mask);
        u32 staged = (host_row < 0xFFFFFFFFull)
            ? stage_claim(ht_key, slot_list, out, mask, u32(host_row))
            : 0xFFFFFFFFu;
        stage_ids[row_off + p] = (staged != 0xFFFFFFFFu) ? (0x80000000u | staged) : c;
    }
}

static __device__ __forceinline__ void stage_copy(
    const void* kv_host, u32* out, u32 cap, u32 row_bytes, u32 stage_kv_off) {
    u32 count = out[0];
    if (count == 0u) return;
    const u32* ht_key = out + 4u;
    const u32* slot_list = out + 4u + cap;
    const u8* src_base = static_cast<const u8*>(kv_host);
    u8* dst_base = reinterpret_cast<u8*>(out + stage_kv_off);
    u32 warp = threadIdx.x >> 5u;
    u32 lane = threadIdx.x & 31u;
    u32 row_v16 = row_bytes >> 4u;
    u32 stride = gridDim.x << 3u;
    for (u32 idx = (blockIdx.x << 3u) + warp; idx < count; idx += stride) {
        u32 slot_idx = slot_list[idx];
        u32 host_row = ht_key[slot_idx];
        const uint4* src = reinterpret_cast<const uint4*>(src_base + u64(host_row) * row_bytes);
        uint4* dst = reinterpret_cast<uint4*>(dst_base + u64(slot_idx) * row_bytes);
        if (row_v16 == 36u) {
            uint4 a = __ldcs(src + lane);
            uint4 b = (lane < 4u) ? __ldcs(src + lane + 32u) : make_uint4(0u, 0u, 0u, 0u);
            dst[lane] = a;
            if (lane < 4u) dst[lane + 32u] = b;
        } else {
            for (u32 v = lane; v < row_v16; v += 32u) dst[v] = __ldcs(src + v);
        }
    }
}

// Stages unique host KV rows into transient VRAM.
extern "C" __global__ __launch_bounds__(256, 4) void tessera_mla_stage(
    const void* kv_host, const u32* ids, const u32* slots, const u32* positions,
    const u32* page_table, u32* out, u32 phase, u32 rows, u32 keys, u32 context, u32 picks,
    u32 before, u32 after, u32 page_shift, u32 cap, u32 row_bytes, u32 stage_ids_off,
    u32 stage_kv_off) {
    if (kv_host == nullptr || page_shift == 0u || page_shift >= 31u) return;
    if (phase == 0u) {
        stage_clear(out, cap);
    } else if (phase == 1u) {
        stage_map(ids, slots, positions, page_table, out, rows, keys, context, picks,
                  before, after, page_shift, cap, stage_ids_off);
    } else {
        stage_copy(kv_host, out, cap, row_bytes, stage_kv_off);
    }
}

#endif
