// Shared state and helpers of the split-K decode attention kernels.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_CUDA) || defined(TESSERA_HIP)

namespace {

constexpr u32 DEC_WARPS = 4u;
constexpr u32 DEC_THREADS = 128u;
constexpr u32 DEC_REL_DIM = 16u;
constexpr float DEC_LOG2E = 1.4426950408889634f;

TESSERA_FN float dec_neg_inf() {
    return __uint_as_float(0xff800000u);
}

TESSERA_FN bool dec_live(float v) {
    return (__float_as_uint(v) & 0x7fffffffu) != 0u;
}

TESSERA_FN bool dec_neg_inf_bits(float v) {
    return __float_as_uint(v) == 0xff800000u;
}

TESSERA_FN float dec_exp2(float x) {
#if defined(TESSERA_CUDA)
    return exp2f(x);
#else
    float r;
    asm("v_exp_f32 %0, %1" : "=v"(r) : "v"(x));
    return r;
#endif
}

TESSERA_FN u32 dec_kept_row(u32 slot, u32 pos, u32 mode, u32 param,
                            u32 pshift, u32 pmask, const u32* table) {
    if (mode == 0u) return slot * param + pos;
    if (mode == 1u) return slot * param + (pos % param);
    return (table[u64(slot) * param + (pos >> pshift)] << pshift) | (pos & pmask);
}

TESSERA_FN u32 dec_kept_row_tier(u32 slot, u32 pos, u32 mode, u32 param,
                                 u32 pshift, u32 pmask, const u32* table, bool& is_host) {
    if (mode == 0u) {
        is_host = false;
        return slot * param + pos;
    }
    if (mode == 1u) {
        is_host = false;
        return slot * param + (pos % param);
    }
    u32 entry = table[u64(slot) * param + (pos >> pshift)];
    is_host = (entry >> 30u) == 1u;
    return ((entry & 0x3fffffffu) << pshift) | (pos & pmask);
}

struct DecArgs {
    const float* q;
    const u8* k_buf;
    const u8* v_buf;
    const u32* slots;
    const u32* positions;
    const float* sinks;
    const float* rel_a;
    const u8* rel_b;
    const u32* page_table;
    float* out;
    float scale;
    u32 rows;
    u32 keys;
    u32 heads;
    u32 kv_heads;
    u32 splits;
    u32 before;
    u32 after;
    u32 sink_mode;
    u32 rel_win;
    u32 rel_mode;
    u32 kept_mode;
    u32 kept_param;
    u32 page_shift;
    u32 page_mask;
};

// Writes zero outputs for an empty split.
template <u32 D, u32 NTHREADS = DEC_THREADS>
TESSERA_FN void dec_empty(
    float* out, u32 row, u32 kvh, u32 heads, u32 gqa, u32 splits, u32 sp, u32 tid) {
    for (u32 g = 0u; g < gqa; g++) {
        u64 list = u64(row) * heads + u64(kvh * gqa + g);
        if (splits == 1u) {
            for (u32 d = tid; d < D; d += NTHREADS) {
                out[list * u64(D) + d] = 0.0f;
            }
        } else {
            u64 pbase = (list * splits + sp) * u64(D + 2u);
            if (tid == 0u) {
                out[pbase] = dec_neg_inf();
                out[pbase + 1u] = 0.0f;
            }
            for (u32 d = tid; d < D; d += NTHREADS) {
                out[pbase + 2u + d] = 0.0f;
            }
        }
    }
}

TESSERA_FN void dec_split_span(u32 from, u32 to, u32 splits, u32 sp, u32& k_start, u32& k_end) {
    u32 total_k = (to > from) ? (to - from) : 0u;
    u32 chunk = (total_k + splits - 1u) / splits;
    k_start = from + sp * chunk;
    k_end = (k_start < to) ? ((k_start + chunk < to) ? (k_start + chunk) : to) : k_start;
}

// Key window of one query row.
TESSERA_FN void dec_window(const DecArgs& a, u32 pos, u32& from, u32& to) {
    from = (pos > a.before) ? (pos - a.before) : 0u;
    to = (u64(pos) + u64(a.after) < u64(a.keys)) ? (pos + a.after + 1u) : a.keys;
}

}  // namespace

#endif
