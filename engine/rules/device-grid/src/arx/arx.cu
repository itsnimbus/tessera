#include <tessera/1/core>
#include "self_copy.cuh"
#include "arx_wire.cuh"

using namespace tessera;

namespace arx {

constexpr u64 SEND_BYTES = 64ull << 20;
constexpr u64 FAULT_BIT = 1ull << 63;
constexpr u32 PIECES = 16;
constexpr u64 ONE_PIECE_SLICE = 256ull << 10;
constexpr u64 FLAG_STRIDE = 32;
constexpr u32 RING_CAP = 64;

constexpr u64 MODE_FULL = 0;
constexpr u64 MODE_GATHER = 2;
constexpr u64 MODE_SCATTER_PIECE = 3;
constexpr u64 MODE_GATHER_PIECE = 4;
constexpr u64 MODE_FULL_SINGLE = 5;
constexpr u32 LANES_SINGLE_BIT = 1u << 16;
constexpr u64 TAIL_TAG = 0x7FF5D1A900000000ull;

// State buffer slots: 0=seq_dev, 1=go, 2=pub, 3=work_next, 4..8=Timing.
constexpr u32 ST_SEQ = 0;
constexpr u32 ST_GO = 1;
constexpr u32 ST_PUB = 2;
constexpr u32 ST_WORK = 3;
constexpr u32 ST_TIMING = 4;

TESSERA_FN prim::Timing* timing_of(u64* state) {
    return reinterpret_cast<prim::Timing*>(state + ST_TIMING);
}

// Block counters: RS stage (0..16), AG publish (16..32), one-shot, finish.
constexpr u32 BLK_ONE = 32;
constexpr u32 BLK_DONE = 33;

struct work {
    u64 op;
    u64 seq;
    u64 piece;
    u64 slice;
    u64 lo;
    u64 hi;
    u64 tag;
};

struct ctl {
    u64 seq;
    u64 bytes[2];
    u64 mode[2];
    u64 stop;
    u64 done;
    u64 err;
    u64 gpu_err;
    u64 pad[7];
    work ring[RING_CAP];
};

TESSERA_FN u64 flag_of(u64 seq, u32 piece) {
    return seq * FLAG_STRIDE + u64(piece) + 1ull;
}

TESSERA_FN void piece_bounds(u64 slice, u32 p, u64& lo, u64& hi) {
    u64 step = ((slice / PIECES) + 15ull) & ~15ull;
    lo = min(slice, step * u64(p));
    hi = p == PIECES - 1u ? slice : min(slice, step * u64(p + 1u));
}

TESSERA_FN void piece_bounds_fp8(u64 slice_pkts, u32 p, u64& p_lo, u64& p_hi) {
    u64 step = (slice_pkts + u64(PIECES) - 1ull) / u64(PIECES);
    p_lo = min(slice_pkts, step * u64(p));
    p_hi = p == PIECES - 1u ? slice_pkts : min(slice_pkts, step * u64(p + 1u));
}

TESSERA_FN bool check_abort(ctl* c, u64 deadline, u32 spin) {
    if ((spin & 1023u) != 0u) return false;
    if (prim::load_acquire_sys(&c->err) != 0ull) {
        prim::store_release_sys(&c->gpu_err, 1ull);
        return true;
    }
    if (prim::load_acquire_sys(&c->gpu_err) != 0ull) return true;
    if (deadline != 0ull && prim::clock_ticks() > deadline) {
        prim::store_release_sys(&c->gpu_err, 2ull);
        return true;
    }
    return false;
}

TESSERA_FN bool poll_wait(ctl* c, const u64* flag, const u8* recv, u64 par, u64 tail_off, u64 want,
                          u32 me, u32 nr, u32 lanes, bool single_lane, u64 deadline) {
    if (single_lane) {
        u32 peer = threadIdx.x;
        if (peer >= nr || peer == me) return true;
        const u64* tail = reinterpret_cast<const u64*>(recv + recv_off(par, peer, nr) + tail_off);
        for (u32 spin = 1; prim::load_acquire_sys(tail) != (want ^ TAIL_TAG); spin++) {
            if (check_abort(c, deadline, spin)) return false;
            if (spin >= 4096u) prim::pause();
        }
        return true;
    }
    u32 idx = threadIdx.x;
    if (idx >= nr * lanes || (idx / lanes) == me) return true;
    for (u32 spin = 1; prim::load_acquire_sys(flag + idx) < want; spin++) {
        if (check_abort(c, deadline, spin)) return false;
        if (spin >= 4096u) prim::pause();
    }
    return true;
}

// Block 0 polls flags or tails, then releases peers.
TESSERA_FN bool wait_flags(ctl* c, const u64* flag, u64* state, u64 want, u32 me, u32 nr,
                           u32 lanes, u64 timeout, bool single_lane = false,
                           const u8* recv = nullptr, u64 par = 0ull, u64 tail_off = 0ull) {
    __shared__ int bad;
    if (prim::leader_thread()) bad = 0;
    prim::block_sync();
    u64 deadline = timeout != 0ull ? prim::clock_ticks() + timeout : 0ull;
    if (prim::blocks() == 1u) {
        if (!poll_wait(c, flag, recv, par, tail_off, want, me, nr, lanes, single_lane, deadline))
            atomicExch(&bad, 1);
        prim::block_sync();
        if (prim::leader_thread()) prim::timing_mark(timing_of(state));
        return bad == 0;
    }
    if (prim::leader_block()) {
        if (!poll_wait(c, flag, recv, par, tail_off, want, me, nr, lanes, single_lane, deadline))
            atomicExch(&bad, 1);
        if (prim::leader_thread()) {
            for (u32 spin = 1; prim::load_acquire_gpu64(state + ST_PUB) < want; spin++) {
                if (check_abort(c, deadline, spin)) { atomicExch(&bad, 1); break; }
                if (spin >= 4096u) prim::pause();
            }
        }
        prim::block_sync();
        if (prim::leader_thread()) {
            prim::timing_mark(timing_of(state));
            prim::store_release_gpu64(state + ST_GO, bad != 0 ? (want | FAULT_BIT) : want);
        }
        return bad == 0;
    }
    if (prim::leader_thread()) {
        for (u32 spin = 1;; spin++) {
            u64 g = prim::load_acquire_gpu64(state + ST_GO);
            if ((g & ~FAULT_BIT) >= want) { if ((g & FAULT_BIT) != 0ull) bad = 1; break; }
            if (check_abort(c, deadline, spin)) { bad = 1; break; }
            if (spin >= 4096u) prim::pause();
        }
    }
    prim::block_sync();
    return bad == 0;
}

TESSERA_FN void publish_piece(ctl* c, u32* blocks, u64* state, u32 slot, u64 op, u64 seq, u32 p,
                              u64 slice, u64 lo, u64 hi) {
    prim::block_sync();
    if (!prim::leader_thread()) return;
    prim::fence_sys();
    bool last = prim::blocks() == 1u ||
                prim::fetch_add_gpu(blocks + slot, 1u) == prim::blocks() - 1u;
    if (last) {
        if (prim::blocks() > 1u) prim::store_relaxed_gpu(blocks + slot, 0u);
        unsigned long long idx =
            atomicAdd(reinterpret_cast<unsigned long long*>(state + ST_WORK), 1ull);
        work& w = c->ring[idx % RING_CAP];
        w.op = op;
        w.seq = seq;
        w.piece = p;
        w.slice = slice;
        w.lo = lo;
        w.hi = hi;
        prim::store_release_sys(&w.tag, u64(idx) + 1ull);
        if (prim::blocks() > 1u) prim::store_release_gpu64(state + ST_PUB, flag_of(seq, p));
    }
}

TESSERA_FN void finish_seq(u32* blocks, u64* state, u64 seq) {
    prim::block_sync();
    bool last = prim::leader_thread() &&
                (prim::blocks() == 1u ||
                 prim::fetch_add_gpu(blocks + BLK_DONE, 1u) == prim::blocks() - 1u);
    if (last) {
        if (prim::blocks() > 1u) prim::store_relaxed_gpu(blocks + BLK_DONE, 0u);
        prim::timing_end(timing_of(state));
        state[ST_SEQ] = seq;
    }
}

template <Wire W, bool LOCAL_BF16 = false>
TESSERA_FN void one_body(u64 send_p, u64 recv_p, u64 flag_p, u64 ctl_p, u64* state, u32* blocks,
                         u64 from_p, u64 to_p, u32 n, u32 me, u32 nr, u32 lanes_arg, u64 timeout) {
    using Elem = typename Local<LOCAL_BF16>::type;
    if (prim::leader()) prim::timing_begin(timing_of(state));
    bool single_lane = (lanes_arg & LANES_SINGLE_BIT) != 0u;
    u32 lanes = lanes_arg & 0xFFFFu;
    u64 seq = state[ST_SEQ] + 1ull;
    u64 par = seq & 1ull;
    u8* mine = reinterpret_cast<u8*>(send_p) + par * SEND_BYTES;
    const u8* recv = reinterpret_cast<const u8*>(recv_p);
    ctl* c = reinterpret_cast<ctl*>(ctl_p);
    u64 bytes = stage_in<W, LOCAL_BF16>(reinterpret_cast<const Elem*>(from_p), mine, n);
    u64 tail_off = (bytes + 7ull) & ~7ull;
    u64 op = single_lane ? MODE_FULL_SINGLE : MODE_FULL;
    publish_piece(c, blocks, state, BLK_ONE, op, seq, PIECES - 1u, 0ull, 0ull, bytes);
    if (!wait_flags(c, reinterpret_cast<const u64*>(flag_p), state, flag_of(seq, PIECES - 1u), me,
                    nr, lanes, timeout, single_lane, recv, par, tail_off))
        return;
    reduce_range<W, LOCAL_BF16>(mine, recv, par, reinterpret_cast<Elem*>(to_p), n, me, nr,
                                reinterpret_cast<const Elem*>(from_p));
    finish_seq(blocks, state, seq);
}

// One-shot all-reduce fused with residual add and RMS norm.
template <Wire W, bool LOCAL_BF16 = false>
TESSERA_FN void one_add_norm_body(u64 send_p, u64 recv_p, u64 flag_p, u64 ctl_p, u64* state,
                                  u32* blocks, u64 from_p, u64 resid_p, u64 weight_p, u64 out_p,
                                  u64 save_p, u32 rows, u32 width, u32 eps_bits, u32 w_bf16_u,
                                  u32 me, u32 nr, u32 lanes_arg, u64 timeout) {
    using Elem = typename Local<LOCAL_BF16>::type;
    if (prim::leader()) prim::timing_begin(timing_of(state));
    bool single_lane = (lanes_arg & LANES_SINGLE_BIT) != 0u;
    u32 lanes = lanes_arg & 0xFFFFu;
    u32 n = rows * width;
    u64 seq = state[ST_SEQ] + 1ull;
    u64 par = seq & 1ull;
    u8* mine = reinterpret_cast<u8*>(send_p) + par * SEND_BYTES;
    const u8* recv = reinterpret_cast<const u8*>(recv_p);
    ctl* c = reinterpret_cast<ctl*>(ctl_p);
    u64 bytes = stage_in<W, LOCAL_BF16>(reinterpret_cast<const Elem*>(from_p), mine, n);
    u64 tail_off = (bytes + 7ull) & ~7ull;
    u64 op = single_lane ? MODE_FULL_SINGLE : MODE_FULL;
    publish_piece(c, blocks, state, BLK_ONE, op, seq, PIECES - 1u, 0ull, 0ull, bytes);
    if (!wait_flags(c, reinterpret_cast<const u64*>(flag_p), state, flag_of(seq, PIECES - 1u), me,
                    nr, lanes, timeout, single_lane, recv, par, tail_off))
        return;
    const u8* weight = reinterpret_cast<const u8*>(weight_p);
    bool w_bf16 = w_bf16_u != 0u;
    bool w_al = (reinterpret_cast<u64>(weight) & 15ull) == 0ull;
    float eps = prim::from_bits(eps_bits);
    constexpr u32 STEP = 256u * 16u;
    __shared__ float sm_red[8];
    for (u32 row = blockIdx.x; row < rows; row += gridDim.x) {
        const Elem* resid =
            resid_p != 0ull ? reinterpret_cast<const Elem*>(resid_p) + u64(row) * width : nullptr;
        Elem* out = reinterpret_cast<Elem*>(out_p) + u64(row) * width;
        Elem* save =
            save_p != 0ull ? reinterpret_cast<Elem*>(save_p) + u64(row) * width : nullptr;
        bool r_al = resid != nullptr && (reinterpret_cast<u64>(resid) & 15ull) == 0ull;
        bool o_al = (reinterpret_cast<u64>(out) & 15ull) == 0ull;
        bool s_al = save != nullptr && (reinterpret_cast<u64>(save) & 15ull) == 0ull;
        float sq = 0.0f;
        u32 row_base = row * width;
        if (width <= 2u * STEP) {
            float4 cache[2][4];
#pragma unroll
            for (u32 iter = 0u; iter < 2u; iter++) {
                u32 col = (iter * 256u + threadIdx.x) << 4;
                if (col < width) {
                    add_resid_16<W, LOCAL_BF16>(mine, recv, par, resid, r_al, row_base, col, n, me,
                                                nr, cache[iter]);
                    if (save != nullptr) {
                        store_local16<LOCAL_BF16>(save, col >> 4, s_al, cache[iter][0],
                                                  cache[iter][1], cache[iter][2], cache[iter][3]);
                    }
                    sq += dot4_sq(cache[iter][0]) + dot4_sq(cache[iter][1]) +
                          dot4_sq(cache[iter][2]) + dot4_sq(cache[iter][3]);
                }
            }
            float inv = rsqrtf(block_sum_f32(sq, sm_red) / static_cast<float>(width) + eps);
#pragma unroll
            for (u32 iter = 0u; iter < 2u; iter++) {
                u32 col = (iter * 256u + threadIdx.x) << 4;
                if (col < width) {
                    write_norm_16<LOCAL_BF16>(cache[iter], weight, w_bf16, w_al, inv, out, o_al,
                                              col);
                }
            }
        } else {
            for (u32 col = threadIdx.x << 4; col < width; col += STEP) {
                float4 s[4];
                add_resid_16<W, LOCAL_BF16>(mine, recv, par, resid, r_al, row_base, col, n, me, nr,
                                            s);
                if (save != nullptr)
                    store_local16<LOCAL_BF16>(save, col >> 4, s_al, s[0], s[1], s[2], s[3]);
                sq += dot4_sq(s[0]) + dot4_sq(s[1]) + dot4_sq(s[2]) + dot4_sq(s[3]);
            }
            float inv = rsqrtf(block_sum_f32(sq, sm_red) / static_cast<float>(width) + eps);
            for (u32 col = threadIdx.x << 4; col < width; col += STEP) {
                float4 s[4];
                if (save != nullptr) {
                    load_local16<LOCAL_BF16>(save, col >> 4, s_al, s[0], s[1], s[2], s[3]);
                } else {
                    add_resid_16<W, LOCAL_BF16>(mine, recv, par, resid, r_al, row_base, col, n, me,
                                                nr, s);
                }
                write_norm_16<LOCAL_BF16>(s, weight, w_bf16, w_al, inv, out, o_al, col);
            }
        }
    }
    finish_seq(blocks, state, seq);
}

// Stages scatter pieces to send0 and publishes RS work.
template <Wire W, bool LOCAL_BF16 = false>
TESSERA_FN void stage_scatter(ctl* c, u32* blocks, u64* state, u8* send0,
                              const typename Local<LOCAL_BF16>::type* src, u64 seq0, u64 slice,
                              u64 slice_chunks, u32 part_stride, u32 me, u32 nr, bool single_piece,
                              bool skip_me = false) {
    u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    u32 stride = gridDim.x * blockDim.x;
    u32 n_pieces = single_piece ? 1u : PIECES;
    for (u32 pi = 0u; pi < n_pieces; pi++) {
        u32 p = single_piece ? (PIECES - 1u) : pi;
        u64 lo, hi;
        if constexpr (W == Wire::Fp8) {
            u64 p_lo = 0ull, p_hi = slice_chunks;
            if (!single_piece) piece_bounds_fp8(slice_chunks, p, p_lo, p_hi);
            lo = p_lo * FP8_CHUNK_BYTES;
            hi = p_hi * FP8_CHUNK_BYTES;
            u32 b_lo = u32(p_lo << 6);
            u32 b_hi = u32(p_hi << 6);
            for (u32 r = 0u; r < nr; r++) {
                if (skip_me && r == me) continue;
                const auto* src_r = src + u64(r) * part_stride;
                u8* send_r = send0 + u64(r) * slice;
                for (u32 j = b_lo + tid; j < b_hi; j += stride) {
                    float4 v0, v1, v2, v3;
                    load_local16<LOCAL_BF16>(src_r, j, true, v0, v1, v2, v3);
                    store_fp8_blk(send_r, j, pack_fp8_16(v0, v1, v2, v3));
                }
            }
        } else {
            lo = 0ull;
            hi = slice;
            if (!single_piece) piece_bounds(slice, p, lo, hi);
            u32 v_lo = u32(lo >> 4);
            u32 v_hi = u32(hi >> 4);
            for (u32 r = 0u; r < nr; r++) {
                if (skip_me && r == me) continue;
                const auto* src_r = src + u64(r) * part_stride;
                u8* send_r = send0 + u64(r) * slice;
                if constexpr (W == Wire::Bf16) {
                    for (u32 j = v_lo + tid; j < v_hi; j += stride) {
                        if constexpr (LOCAL_BF16) {
                            *reinterpret_cast<uint4*>(send_r + u64(j) * 16ull) =
                                reinterpret_cast<const uint4*>(src_r)[j];
                        } else {
                            float4 a = reinterpret_cast<const float4*>(src_r)[u64(j) * 2ull];
                            float4 b = reinterpret_cast<const float4*>(src_r)[u64(j) * 2ull + 1ull];
                            *reinterpret_cast<uint4*>(send_r + u64(j) * 16ull) = pack_bf16x8(a, b);
                        }
                    }
                } else {
                    for (u32 j = v_lo + tid; j < v_hi; j += stride) {
                        if constexpr (LOCAL_BF16) {
                            *reinterpret_cast<float4*>(send_r + u64(j) * 16ull) =
                                unpack_bf16x4(reinterpret_cast<const uint2*>(src_r)[j]);
                        } else {
                            *reinterpret_cast<float4*>(send_r + u64(j) * 16ull) =
                                reinterpret_cast<const float4*>(src_r)[j];
                        }
                    }
                }
            }
        }
        publish_piece(c, blocks, state, p, MODE_SCATTER_PIECE, seq0, p, slice, lo, hi);
    }
}

// Unpacks arrived gather slices into rank-strided output rows.
template <Wire W, bool LOCAL_BF16 = false>
TESSERA_FN bool unpack_gather(ctl* c, const u64* flag, u64* state, const u8* send, const u8* recv,
                              typename Local<LOCAL_BF16>::type* dst, u64 seq, u64 par, u64 slice,
                              u64 slice_chunks, u32 part_stride, u32 me, u32 nr, u32 lanes,
                              u64 timeout, bool skip_me = false, bool single_piece = false) {
    u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    u32 stride = gridDim.x * blockDim.x;
    u32 n_pieces = single_piece ? 1u : PIECES;
    for (u32 pi = 0u; pi < n_pieces; pi++) {
        u32 p = single_piece ? (PIECES - 1u) : pi;
        u64 lo, hi;
        if constexpr (W == Wire::Fp8) {
            u64 p_lo = 0ull, p_hi = slice_chunks;
            if (!single_piece) piece_bounds_fp8(slice_chunks, p, p_lo, p_hi);
            if (!wait_flags(c, flag, state, flag_of(seq, p), me, nr, lanes, timeout)) return false;
            u32 b_lo = u32(p_lo << 6);
            u32 b_hi = u32(p_hi << 6);
            for (u32 r = 0u; r < nr; r++) {
                if (skip_me && r == me) continue;
                bool is_me = (r == me);
                const u8* rp = is_me ? send : recv + recv_off(par, r, nr);
                auto* dst_r = dst + u64(r) * part_stride;
                for (u32 j = b_lo + tid; j < b_hi; j += stride) {
                    float4 v0, v1, v2, v3;
                    prim::unpack_fp8_blk(load_fp8_blk(rp, j, is_me), v0, v1, v2, v3);
                    store_local16<LOCAL_BF16>(dst_r, j, true, v0, v1, v2, v3);
                }
            }
        } else {
            lo = 0ull;
            hi = slice;
            if (!single_piece) piece_bounds(slice, p, lo, hi);
            if (!wait_flags(c, flag, state, flag_of(seq, p), me, nr, lanes, timeout)) return false;
            u32 v_lo = u32(lo >> 4);
            u32 v_hi = u32(hi >> 4);
            for (u32 r = 0u; r < nr; r++) {
                if (skip_me && r == me) continue;
                bool is_me = (r == me);
                const u8* rp = is_me ? send : recv + recv_off(par, r, nr);
                auto* dst_r = dst + u64(r) * part_stride;
                if constexpr (W == Wire::Bf16) {
                    for (u32 j = v_lo + tid; j < v_hi; j += stride) {
                        uint4 pk = is_me ? reinterpret_cast<const uint4*>(rp)[j]
                                         : load_cv4(rp + u64(j) * 16ull);
                        if constexpr (LOCAL_BF16) {
                            reinterpret_cast<uint4*>(dst_r)[j] = pk;
                        } else {
                            float4 a, b;
                            unpack_bf16x8(pk, a, b);
                            reinterpret_cast<float4*>(dst_r)[u64(j) * 2ull] = a;
                            reinterpret_cast<float4*>(dst_r)[u64(j) * 2ull + 1ull] = b;
                        }
                    }
                } else {
                    const float* fp = reinterpret_cast<const float*>(rp);
                    for (u32 j = v_lo + tid; j < v_hi; j += stride) {
                        float4 v = is_me ? reinterpret_cast<const float4*>(fp)[j]
                                         : prim::load_fresh4(fp + u64(j) * 4ull);
                        if constexpr (LOCAL_BF16) {
                            reinterpret_cast<uint2*>(dst_r)[j] = pack_bf16x4(v);
                        } else {
                            reinterpret_cast<float4*>(dst_r)[j] = v;
                        }
                    }
                }
            }
        }
    }
    return true;
}

// Executes one pipelined scatter-reduce round.
template <Wire W, bool GATHER, bool LOCAL_BF16 = false>
TESSERA_FN bool scatter_round(ctl* c, const u64* flag, u64* state, u32* blocks, u8* send0,
                              u8* send1, const u8* recv,
                              const typename Local<LOCAL_BF16>::type* src,
                              typename Local<LOCAL_BF16>::type* dst, u64 seq0, u64 seq1,
                              u32 part_stride, u32 chunk, u32 me, u32 nr, u32 lanes, u64 timeout,
                              bool direct_self, bool direct_dst = false) {
    u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    u32 stride = gridDim.x * blockDim.x;
    u64 par0 = seq0 & 1ull;
    u64 slice_chunks = u64(chunk >> 10);
    u64 slice = (W == Wire::Fp8) ? (slice_chunks * FP8_CHUNK_BYTES)
                                 : (u64(chunk) * (W == Wire::Bf16 ? 2ull : 4ull));
    bool single_piece = slice <= ONE_PIECE_SLICE;
    stage_scatter<W, LOCAL_BF16>(c, blocks, state, send0, src, seq0, slice, slice_chunks,
                                 part_stride, me, nr, single_piece, direct_self);

    const u8* own_rs = send0 + u64(me) * slice;
    const void* own_ptr = src + u64(me) * part_stride;
    auto* dst_me = dst + u64(me) * part_stride;
    u32 n_pieces = single_piece ? 1u : PIECES;
    for (u32 pi = 0u; pi < n_pieces; pi++) {
        u32 p = single_piece ? (PIECES - 1u) : pi;
        u64 lo = 0ull, hi = 0ull;
        if constexpr (W == Wire::Fp8) {
            u64 p_lo = 0ull, p_hi = slice_chunks;
            if (!single_piece) piece_bounds_fp8(slice_chunks, p, p_lo, p_hi);
            lo = p_lo * FP8_CHUNK_BYTES;
            hi = p_hi * FP8_CHUNK_BYTES;
            if (!wait_flags(c, flag, state, flag_of(seq0, p), me, nr, lanes, timeout))
                return false;
            u32 b_lo = u32(p_lo << 6);
            u32 b_hi = u32(p_hi << 6);
            for (u32 j = b_lo + tid; j < b_hi; j += stride) {
                float4 a0, a1, a2, a3;
                if (direct_self) {
                    sum_fp8_blk<true, LOCAL_BF16>(own_rs, recv, par0, j, me, nr, a0, a1, a2, a3,
                                                  own_ptr);
                } else {
                    sum_fp8_blk<false, LOCAL_BF16>(own_rs, recv, par0, j, me, nr, a0, a1, a2, a3);
                }
                if constexpr (GATHER) {
                    prim::Fp8Blk blk = pack_fp8_16(a0, a1, a2, a3);
                    store_fp8_blk(send1, j, blk);
                    if (direct_dst) {
                        prim::unpack_fp8_blk(blk, a0, a1, a2, a3);
                        store_local16<LOCAL_BF16>(dst_me, j, true, a0, a1, a2, a3);
                    }
                } else {
                    store_local16<LOCAL_BF16>(dst, j, true, a0, a1, a2, a3);
                }
            }
        } else {
            lo = 0ull;
            hi = slice;
            if (!single_piece) piece_bounds(slice, p, lo, hi);
            if (!wait_flags(c, flag, state, flag_of(seq0, p), me, nr, lanes, timeout))
                return false;
            u32 v_lo = u32(lo >> 4);
            u32 v_hi = u32(hi >> 4);
            for (u32 j = v_lo + tid; j < v_hi; j += stride) {
                if constexpr (W == Wire::Bf16) {
                    float acc[8];
                    if (direct_self) {
                        sum_bf16x8<true, LOCAL_BF16>(own_rs, recv, par0, j, me, nr, acc, own_ptr);
                    } else {
                        sum_bf16x8<false, LOCAL_BF16>(own_rs, recv, par0, j, me, nr, acc);
                    }
                    float4 lo4 = make_float4(acc[0], acc[1], acc[2], acc[3]);
                    float4 hi4 = make_float4(acc[4], acc[5], acc[6], acc[7]);
                    if constexpr (GATHER) {
                        uint4 pk = pack_bf16x8(lo4, hi4);
                        *reinterpret_cast<uint4*>(send1 + u64(j) * 16ull) = pk;
                        if (direct_dst) {
                            if constexpr (LOCAL_BF16) {
                                reinterpret_cast<uint4*>(dst_me)[j] = pk;
                            } else {
                                unpack_bf16x8(pk, lo4, hi4);
                                reinterpret_cast<float4*>(dst_me)[u64(j) * 2ull] = lo4;
                                reinterpret_cast<float4*>(dst_me)[u64(j) * 2ull + 1ull] = hi4;
                            }
                        }
                    } else if constexpr (LOCAL_BF16) {
                        reinterpret_cast<uint4*>(dst)[j] = pack_bf16x8(lo4, hi4);
                    } else {
                        reinterpret_cast<float4*>(dst)[j * 2] = lo4;
                        reinterpret_cast<float4*>(dst)[j * 2 + 1] = hi4;
                    }
                } else {
                    float4 acc =
                        direct_self
                            ? sum_f32x4<true, LOCAL_BF16>(own_rs, recv, par0, j, me, nr, own_ptr)
                            : sum_f32x4<false, LOCAL_BF16>(own_rs, recv, par0, j, me, nr);
                    if constexpr (GATHER) {
                        *reinterpret_cast<float4*>(send1 + u64(j) * 16ull) = acc;
                        if (direct_dst) {
                            if constexpr (LOCAL_BF16) {
                                reinterpret_cast<uint2*>(dst_me)[j] = pack_bf16x4(acc);
                            } else {
                                reinterpret_cast<float4*>(dst_me)[j] = acc;
                            }
                        }
                    } else if constexpr (LOCAL_BF16) {
                        reinterpret_cast<uint2*>(dst)[j] = pack_bf16x4(acc);
                    } else {
                        reinterpret_cast<float4*>(dst)[j] = acc;
                    }
                }
            }
        }
        if constexpr (GATHER) {
            publish_piece(c, blocks, state, PIECES + p, MODE_GATHER_PIECE, seq1, p, slice, lo, hi);
        }
    }
    return true;
}

// Pipelined two-shot reduce-scatter followed by all-gather.
template <Wire W, bool LOCAL_BF16 = false>
TESSERA_FN void two_body(u64 send_p, u64 recv_p, u64 flag_p, u64 ctl_p, u64* state, u32* blocks,
                         u64 from_p, u64 to_p, u32 n, u32 me, u32 nr, u32 lanes, u64 timeout) {
    using Elem = typename Local<LOCAL_BF16>::type;
    if (prim::leader()) prim::timing_begin(timing_of(state));
    u32 chunk = n / nr;
    u64 seq0 = state[ST_SEQ] + 1ull;
    u64 seq1 = seq0 + 1ull;
    u64 par0 = seq0 & 1ull;
    u64 par1 = seq1 & 1ull;
    u8* send0 = reinterpret_cast<u8*>(send_p) + par0 * SEND_BYTES;
    u8* send1 = reinterpret_cast<u8*>(send_p) + par1 * SEND_BYTES;
    const u8* recv = reinterpret_cast<const u8*>(recv_p);
    const u64* flag = reinterpret_cast<const u64*>(flag_p);
    ctl* c = reinterpret_cast<ctl*>(ctl_p);
    const Elem* src = reinterpret_cast<const Elem*>(from_p);
    Elem* dst = reinterpret_cast<Elem*>(to_p);
    u64 slice_chunks = u64(chunk >> 10);
    u64 slice = (W == Wire::Fp8) ? (slice_chunks * FP8_CHUNK_BYTES)
                                 : (u64(chunk) * (W == Wire::Bf16 ? 2ull : 4ull));
    bool single_piece = slice <= ONE_PIECE_SLICE;
    u64 n_bytes = u64(n) * Local<LOCAL_BF16>::BYTES;
    bool direct_dst =
        single_piece && ((to_p == from_p) || ranges_disjoint(to_p, n_bytes, from_p, n_bytes));
    if (!scatter_round<W, true, LOCAL_BF16>(c, flag, state, blocks, send0, send1, recv, src, dst,
                                            seq0, seq1, chunk, chunk, me, nr, lanes, timeout, true,
                                            direct_dst))
        return;
    if (!unpack_gather<W, LOCAL_BF16>(c, flag, state, send1, recv, dst, seq1, par1, slice,
                                      slice_chunks, chunk, me, nr, lanes, timeout, direct_dst,
                                      single_piece))
        return;
    finish_seq(blocks, state, seq1);
}

// Pipelined 8-piece contiguous row gather over any wire dtype.
template <Wire W, bool LOCAL_BF16 = false>
TESSERA_FN void gather_rows_body(u64 send_p, u64 recv_p, u64 flag_p, u64 ctl_p, u64* state,
                                 u32* blocks, u64 from_p, u64 to_p, u32 part_stride, u32 n,
                                 u32 me, u32 nr, u32 lanes, u64 timeout) {
    using Elem = typename Local<LOCAL_BF16>::type;
    if (prim::leader()) prim::timing_begin(timing_of(state));
    u64 seq = state[ST_SEQ] + 1ull;
    u64 par = seq & 1ull;
    u8* send = reinterpret_cast<u8*>(send_p) + par * SEND_BYTES;
    const u8* recv = reinterpret_cast<const u8*>(recv_p);
    const u64* flag = reinterpret_cast<const u64*>(flag_p);
    ctl* c = reinterpret_cast<ctl*>(ctl_p);
    const Elem* src = reinterpret_cast<const Elem*>(from_p);
    Elem* dst = reinterpret_cast<Elem*>(to_p);
    u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    u32 stride = gridDim.x * blockDim.x;
    u64 slice_chunks = u64(n >> 10);
    u64 slice = (W == Wire::Fp8) ? (slice_chunks * FP8_CHUNK_BYTES)
                                 : (u64(n) * (W == Wire::Bf16 ? 2ull : 4ull));

    u64 dst_bytes = u64(nr) * u64(part_stride) * Local<LOCAL_BF16>::BYTES;
    u64 src_bytes = u64(n) * Local<LOCAL_BF16>::BYTES;
    bool direct_self = ranges_disjoint(to_p, dst_bytes, from_p, src_bytes);
    Elem* dst_me = dst + u64(me) * part_stride;

    for (u32 p = 0u; p < PIECES; p++) {
        u64 lo = 0ull, hi = 0ull;
        if constexpr (W == Wire::Fp8) {
            u64 p_lo, p_hi;
            piece_bounds_fp8(slice_chunks, p, p_lo, p_hi);
            lo = p_lo * FP8_CHUNK_BYTES;
            hi = p_hi * FP8_CHUNK_BYTES;
            u32 b_lo = u32(p_lo << 6);
            u32 b_hi = u32(p_hi << 6);
            for (u32 j = b_lo + tid; j < b_hi; j += stride) {
                float4 v0, v1, v2, v3;
                load_local16<LOCAL_BF16>(src, j, true, v0, v1, v2, v3);
                prim::Fp8Blk blk = pack_fp8_16(v0, v1, v2, v3);
                store_fp8_blk(send, j, blk);
                if (direct_self) {
                    prim::unpack_fp8_blk(blk, v0, v1, v2, v3);
                    store_local16<LOCAL_BF16>(dst_me, j, true, v0, v1, v2, v3);
                }
            }
        } else {
            piece_bounds(slice, p, lo, hi);
            u32 v_lo = u32(lo >> 4);
            u32 v_hi = u32(hi >> 4);
            for (u32 j = v_lo + tid; j < v_hi; j += stride) {
                if constexpr (W == Wire::Bf16) {
                    if constexpr (LOCAL_BF16) {
                        uint4 pk = reinterpret_cast<const uint4*>(src)[j];
                        *reinterpret_cast<uint4*>(send + u64(j) * 16ull) = pk;
                        if (direct_self) reinterpret_cast<uint4*>(dst_me)[j] = pk;
                    } else {
                        float4 a = reinterpret_cast<const float4*>(src)[u64(j) * 2ull];
                        float4 b = reinterpret_cast<const float4*>(src)[u64(j) * 2ull + 1ull];
                        uint4 pk = pack_bf16x8(a, b);
                        *reinterpret_cast<uint4*>(send + u64(j) * 16ull) = pk;
                        if (direct_self) {
                            unpack_bf16x8(pk, a, b);
                            reinterpret_cast<float4*>(dst_me)[u64(j) * 2ull] = a;
                            reinterpret_cast<float4*>(dst_me)[u64(j) * 2ull + 1ull] = b;
                        }
                    }
                } else {
                    if constexpr (LOCAL_BF16) {
                        uint2 pk = reinterpret_cast<const uint2*>(src)[j];
                        *reinterpret_cast<float4*>(send + u64(j) * 16ull) = unpack_bf16x4(pk);
                        if (direct_self) reinterpret_cast<uint2*>(dst_me)[j] = pk;
                    } else {
                        float4 v = reinterpret_cast<const float4*>(src)[j];
                        *reinterpret_cast<float4*>(send + u64(j) * 16ull) = v;
                        if (direct_self) reinterpret_cast<float4*>(dst_me)[j] = v;
                    }
                }
            }
        }
        publish_piece(c, blocks, state, p, MODE_GATHER_PIECE, seq, p, slice, lo, hi);
    }

    if (!unpack_gather<W, LOCAL_BF16>(c, flag, state, send, recv, dst, seq, par, slice,
                                      slice_chunks, part_stride, me, nr, lanes, timeout,
                                      direct_self))
        return;
    finish_seq(blocks, state, seq);
}

// Unpacks one rank's wire buffer into a contiguous destination.
template <Wire W, bool LOCAL_BF16 = false>
TESSERA_FN void unpack_one_rank(const u8* rp, typename Local<LOCAL_BF16>::type* dst_r, u32 n,
                                bool is_me, bool aligned) {
    u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    u32 stride = gridDim.x * blockDim.x;
    if constexpr (W == Wire::Fp8) {
        u32 n_chunks = n >> 10;
        u32 n_blks = n_chunks << 6;
        for (u32 j = tid; j < n_blks; j += stride) {
            float4 v0, v1, v2, v3;
            prim::unpack_fp8_blk(load_fp8_blk(rp, j, is_me), v0, v1, v2, v3);
            store_local16<LOCAL_BF16>(dst_r, j, aligned, v0, v1, v2, v3);
        }
        u32 base = n_chunks << 10;
        const float* tail = reinterpret_cast<const float*>(rp + u64(n_chunks) * FP8_CHUNK_BYTES);
        for (u32 i = tid; i < n - base; i += stride) {
            float v = is_me ? tail[i] : prim::load_fresh(tail + i);
            if constexpr (LOCAL_BF16) {
                dst_r[base + i] = prim::to_bf16(v);
            } else {
                dst_r[base + i] = v;
            }
        }
    } else if constexpr (W == Wire::Bf16) {
        u32 v8 = aligned ? (n >> 3) : 0u;
        for (u32 j = tid; j < v8; j += stride) {
            uint4 pk = is_me ? reinterpret_cast<const uint4*>(rp)[j]
                             : load_cv4(rp + u64(j) * 16ull);
            if constexpr (LOCAL_BF16) {
                reinterpret_cast<uint4*>(dst_r)[j] = pk;
            } else {
                float4 a, b;
                unpack_bf16x8(pk, a, b);
                reinterpret_cast<float4*>(dst_r)[u64(j) * 2ull] = a;
                reinterpret_cast<float4*>(dst_r)[u64(j) * 2ull + 1ull] = b;
            }
        }
        const u16* hp = reinterpret_cast<const u16*>(rp);
        for (u32 i = (v8 << 3) + tid; i < n; i += stride) {
            u16 h = is_me ? hp[i] : prim::load_fresh(hp + i);
            if constexpr (LOCAL_BF16) {
                dst_r[i] = h;
            } else {
                dst_r[i] = prim::from_bits(u32(h) << 16);
            }
        }
    } else {
        const float* sp = reinterpret_cast<const float*>(rp);
        u32 v4 = aligned ? (n >> 2) : 0u;
        for (u32 j = tid; j < v4; j += stride) {
            float4 v = is_me ? reinterpret_cast<const float4*>(sp)[j]
                             : prim::load_fresh4(sp + u64(j) * 4ull);
            if constexpr (LOCAL_BF16) {
                reinterpret_cast<uint2*>(dst_r)[j] = pack_bf16x4(v);
            } else {
                reinterpret_cast<float4*>(dst_r)[j] = v;
            }
        }
        for (u32 i = (v4 << 2) + tid; i < n; i += stride) {
            float v = is_me ? sp[i] : prim::load_fresh(sp + i);
            if constexpr (LOCAL_BF16) {
                dst_r[i] = prim::to_bf16(v);
            } else {
                dst_r[i] = v;
            }
        }
    }
}

// One-shot contiguous row gather over any wire dtype.
template <Wire W, bool LOCAL_BF16 = false>
TESSERA_FN void gather_rows_one_body(u64 send_p, u64 recv_p, u64 flag_p, u64 ctl_p, u64* state,
                                     u32* blocks, u64 from_p, u64 to_p, u32 part_stride, u32 n,
                                     u32 me, u32 nr, u32 lanes_arg, u64 timeout) {
    using Elem = typename Local<LOCAL_BF16>::type;
    if (prim::leader()) prim::timing_begin(timing_of(state));
    bool single_lane = (lanes_arg & LANES_SINGLE_BIT) != 0u;
    u32 lanes = lanes_arg & 0xFFFFu;
    u64 seq = state[ST_SEQ] + 1ull;
    u64 par = seq & 1ull;
    u8* mine_b = reinterpret_cast<u8*>(send_p) + par * SEND_BYTES;
    const u8* recv = reinterpret_cast<const u8*>(recv_p);
    ctl* c = reinterpret_cast<ctl*>(ctl_p);
    const Elem* src = reinterpret_cast<const Elem*>(from_p);
    Elem* out = reinterpret_cast<Elem*>(to_p);
    u64 bytes = stage_in<W, LOCAL_BF16>(src, mine_b, n);
    u64 tail_off = (bytes + 7ull) & ~7ull;
    u64 op = single_lane ? MODE_FULL_SINGLE : MODE_GATHER;
    publish_piece(c, blocks, state, BLK_ONE, op, seq, PIECES - 1u, 0ull, 0ull, bytes);
    u32 align_mask = LOCAL_BF16 ? 7u : 3u;
    bool aligned = (part_stride & align_mask) == 0u && (to_p & 15ull) == 0ull;
    u64 dst_bytes = u64(nr) * u64(part_stride) * Local<LOCAL_BF16>::BYTES;
    u64 src_bytes = u64(n) * Local<LOCAL_BF16>::BYTES;
    bool direct_self = ranges_disjoint(to_p, dst_bytes, from_p, src_bytes);
    if (direct_self) {
        copy_self_one<W, LOCAL_BF16>(src, out + u64(me) * part_stride, n, (from_p & 15ull) == 0ull,
                                     aligned);
    }
    if (!wait_flags(c, reinterpret_cast<const u64*>(flag_p), state, flag_of(seq, PIECES - 1u), me,
                    nr, lanes, timeout, single_lane, recv, par, tail_off))
        return;
    for (u32 r = 0u; r < nr; r++) {
        if (r == me && direct_self) continue;
        bool is_me = (r == me);
        const u8* rp = is_me ? mine_b : recv + recv_off(par, r, nr);
        unpack_one_rank<W, LOCAL_BF16>(rp, out + u64(r) * part_stride, n, is_me, aligned);
    }
    finish_seq(blocks, state, seq);
}

// Multi-chunk pipelined reduce-scatter with direct local reduction.
template <Wire W, bool LOCAL_BF16 = false>
TESSERA_FN void rs_body(u64 send_p, u64 recv_p, u64 flag_p, u64 ctl_p, u64* state, u32* blocks,
                        u64 from_p, u64 to_p, u32 len, u32 max_part, u32 me, u32 nr, u32 lanes,
                        u64 timeout) {
    using Elem = typename Local<LOCAL_BF16>::type;
    if (prim::leader()) prim::timing_begin(timing_of(state));
    u64 seq = state[ST_SEQ];
    const u8* recv = reinterpret_cast<const u8*>(recv_p);
    const u64* flag = reinterpret_cast<const u64*>(flag_p);
    ctl* c = reinterpret_cast<ctl*>(ctl_p);
    u64 own_p = from_p + u64(me) * u64(len) * Local<LOCAL_BF16>::BYTES;
    u64 len_bytes = u64(len) * Local<LOCAL_BF16>::BYTES;
    bool direct_self = (to_p == own_p) || ranges_disjoint(to_p, len_bytes, own_p, len_bytes);

    for (u32 off = 0u; off < len; off += max_part) {
        seq += 1ull;
        u64 par = seq & 1ull;
        u32 chunk = min(len - off, max_part);
        u8* send0 = reinterpret_cast<u8*>(send_p) + par * SEND_BYTES;
        const Elem* src = reinterpret_cast<const Elem*>(from_p) + off;
        Elem* dst = reinterpret_cast<Elem*>(to_p) + off;
        if (!scatter_round<W, false, LOCAL_BF16>(c, flag, state, blocks, send0, nullptr, recv, src,
                                                 dst, seq, 0ull, len, chunk, me, nr, lanes,
                                                 timeout, direct_self))
            return;
    }
    finish_seq(blocks, state, seq);
}

}  // namespace arx

#ifdef ARX_MIN_BLOCKS
#define ARX_BOUNDS __launch_bounds__(256, ARX_MIN_BLOCKS)
#else
#define ARX_BOUNDS
#endif

#define ARX_DEF(NAME, BODY, WIRE, LOCAL_BF16)                                                   \
    extern "C" __global__ ARX_BOUNDS void NAME(u64 send_p, u64 recv_p, u64 flag_p, u64 ctl_p,  \
                                               u64* state, u32* blocks, u64 from_p, u64 to_p,  \
                                               u32 n, u32 me, u32 nr, u32 lanes, u64 timeout) { \
        arx::BODY<arx::Wire::WIRE, LOCAL_BF16>(send_p, recv_p, flag_p, ctl_p, state, blocks,   \
                                               from_p, to_p, n, me, nr, lanes, timeout);       \
    }

ARX_DEF(tessera_arx_one_bf16, one_body, Bf16, false)
ARX_DEF(tessera_arx_one_f32, one_body, F32, false)
ARX_DEF(tessera_arx_one_fp8, one_body, Fp8, false)
ARX_DEF(tessera_arx_one_bf16io_bf16, one_body, Bf16, true)
ARX_DEF(tessera_arx_one_bf16io_f32, one_body, F32, true)
ARX_DEF(tessera_arx_one_bf16io_fp8, one_body, Fp8, true)

#define ARX_NORM_DEF(NAME, WIRE, LOCAL_BF16)                                                       \
    extern "C" __global__ ARX_BOUNDS void NAME(                                                    \
        u64 send_p, u64 recv_p, u64 flag_p, u64 ctl_p, u64* state, u32* blocks, u64 from_p,        \
        u64 resid_p, u64 weight_p, u64 out_p, u64 save_p, u32 rows, u32 width, u32 eps_bits,       \
        u32 w_bf16_u, u32 me, u32 nr, u32 lanes, u64 timeout) {                                    \
        arx::one_add_norm_body<arx::Wire::WIRE, LOCAL_BF16>(                                       \
            send_p, recv_p, flag_p, ctl_p, state, blocks, from_p, resid_p, weight_p, out_p,        \
            save_p, rows, width, eps_bits, w_bf16_u, me, nr, lanes, timeout);                      \
    }

ARX_NORM_DEF(tessera_arx_one_norm_bf16, Bf16, false)
ARX_NORM_DEF(tessera_arx_one_norm_f32, F32, false)
ARX_NORM_DEF(tessera_arx_one_norm_fp8, Fp8, false)
ARX_NORM_DEF(tessera_arx_one_norm_bf16io_bf16, Bf16, true)
ARX_NORM_DEF(tessera_arx_one_norm_bf16io_f32, F32, true)
ARX_NORM_DEF(tessera_arx_one_norm_bf16io_fp8, Fp8, true)
ARX_DEF(tessera_arx_two_bf16, two_body, Bf16, false)
ARX_DEF(tessera_arx_two_f32, two_body, F32, false)
ARX_DEF(tessera_arx_two_fp8, two_body, Fp8, false)
ARX_DEF(tessera_arx_two_bf16io_bf16, two_body, Bf16, true)
ARX_DEF(tessera_arx_two_bf16io_f32, two_body, F32, true)
ARX_DEF(tessera_arx_two_bf16io_fp8, two_body, Fp8, true)

#define ARX_GR_DEF(NAME, BODY, WIRE, LOCAL_BF16)                                                \
    extern "C" __global__ ARX_BOUNDS void NAME(                                                 \
        u64 send_p, u64 recv_p, u64 flag_p, u64 ctl_p, u64* state, u32* blocks, u64 from_p,     \
        u64 to_p, u32 part_stride, u32 n, u32 me, u32 nr, u32 lanes, u64 timeout) {             \
        arx::BODY<arx::Wire::WIRE, LOCAL_BF16>(send_p, recv_p, flag_p, ctl_p, state, blocks,    \
                                               from_p, to_p, part_stride, n, me, nr, lanes,     \
                                               timeout);                                        \
    }

ARX_GR_DEF(tessera_arx_rs_bf16, rs_body, Bf16, false)
ARX_GR_DEF(tessera_arx_rs_f32, rs_body, F32, false)
ARX_GR_DEF(tessera_arx_rs_fp8, rs_body, Fp8, false)
ARX_GR_DEF(tessera_arx_rs_bf16io_bf16, rs_body, Bf16, true)
ARX_GR_DEF(tessera_arx_rs_bf16io_f32, rs_body, F32, true)
ARX_GR_DEF(tessera_arx_rs_bf16io_fp8, rs_body, Fp8, true)
ARX_GR_DEF(tessera_arx_gr_bf16, gather_rows_body, Bf16, false)
ARX_GR_DEF(tessera_arx_gr_f32, gather_rows_body, F32, false)
ARX_GR_DEF(tessera_arx_gr_fp8, gather_rows_body, Fp8, false)
ARX_GR_DEF(tessera_arx_gr_bf16io_bf16, gather_rows_body, Bf16, true)
ARX_GR_DEF(tessera_arx_gr_bf16io_f32, gather_rows_body, F32, true)
ARX_GR_DEF(tessera_arx_gr_bf16io_fp8, gather_rows_body, Fp8, true)
ARX_GR_DEF(tessera_arx_gr1_bf16, gather_rows_one_body, Bf16, false)
ARX_GR_DEF(tessera_arx_gr1_f32, gather_rows_one_body, F32, false)
ARX_GR_DEF(tessera_arx_gr1_fp8, gather_rows_one_body, Fp8, false)
ARX_GR_DEF(tessera_arx_gr1_bf16io_bf16, gather_rows_one_body, Bf16, true)
ARX_GR_DEF(tessera_arx_gr1_bf16io_f32, gather_rows_one_body, F32, true)
ARX_GR_DEF(tessera_arx_gr1_bf16io_fp8, gather_rows_one_body, Fp8, true)

// Even-width row-major all-gather over F32 or BF16.
template <bool LOCAL_BF16>
TESSERA_FN void allgather_body(u64 send_p, u64 recv_p, u64 flag_p, u64 ctl_p, u64* state,
                               u32* blocks, u64 from_p, u64 to_p, u32 rows, u32 width, u32 me,
                               u32 nr, u32 lanes_arg, u64 timeout) {
    using Elem = typename arx::Local<LOCAL_BF16>::type;
    constexpr arx::Wire AG_WIRE = LOCAL_BF16 ? arx::Wire::Bf16 : arx::Wire::F32;
    if (prim::leader()) prim::timing_begin(arx::timing_of(state));
    bool single_lane = (lanes_arg & arx::LANES_SINGLE_BIT) != 0u;
    u32 lanes = lanes_arg & 0xFFFFu;
    u64 seq = state[arx::ST_SEQ] + 1ull;
    u64 par = seq & 1ull;
    u8* mine_b = reinterpret_cast<u8*>(send_p) + par * arx::SEND_BYTES;
    const u8* recv = reinterpret_cast<const u8*>(recv_p);
    arx::ctl* c = reinterpret_cast<arx::ctl*>(ctl_p);
    u32 n = rows * width;
    const Elem* src_e = reinterpret_cast<const Elem*>(from_p);
    Elem* out = reinterpret_cast<Elem*>(to_p);
    arx::stage_in<AG_WIRE, LOCAL_BF16>(src_e, mine_b, n);
    u64 src_bytes = u64(n) * arx::Local<LOCAL_BF16>::BYTES;
    u64 tail_off = (src_bytes + 7ull) & ~7ull;
    u64 op = single_lane ? arx::MODE_FULL_SINGLE : arx::MODE_GATHER;
    arx::publish_piece(c, blocks, state, arx::BLK_ONE, op, seq, arx::PIECES - 1u, 0ull, 0ull,
                       src_bytes);
    u64 dst_bytes = u64(rows) * u64(width) * u64(nr) * arx::Local<LOCAL_BF16>::BYTES;
    bool direct_self = arx::ranges_disjoint(to_p, dst_bytes, from_p, src_bytes);
    if (direct_self) arx::copy_self_rows<LOCAL_BF16>(src_e, out, rows, width, me, nr);
    if (!arx::wait_flags(c, reinterpret_cast<const u64*>(flag_p), state,
                         arx::flag_of(seq, arx::PIECES - 1u), me, nr, lanes, timeout, single_lane,
                         recv, par, tail_off))
        return;
    const Elem* mine = reinterpret_cast<const Elem*>(mine_b);
    u32 cols = width * nr;
    u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    u32 stride = gridDim.x * blockDim.x;
    u32 mask = LOCAL_BF16 ? 7u : 3u;
    bool aligned = (width & mask) == 0u && (reinterpret_cast<u64>(out) & 15ull) == 0ull;
    if (aligned) {
        u32 shift = LOCAL_BF16 ? 3u : 2u;
        u32 wv = width >> shift;
        u32 per_rank = rows * wv;
        for (u32 src = 0u; src < nr; src++) {
            if (src == me && direct_self) continue;
            const u8* rp = src == me ? mine_b : recv + arx::recv_off(par, src, nr);
            for (u32 q = tid; q < per_rank; q += stride) {
                u32 row = rows == 1u ? 0u : (q / wv);
                u32 cv = rows == 1u ? q : (q - row * wv);
                u64 off = u64(row) * width + (u64(cv) << shift);
                u64 d_off = u64(row) * cols + u64(src) * width + (u64(cv) << shift);
                if constexpr (LOCAL_BF16) {
                    const u8* sp = rp + off * 2ull;
                    uint4 v = src == me ? *reinterpret_cast<const uint4*>(sp) : arx::load_cv4(sp);
                    *reinterpret_cast<uint4*>(out + d_off) = v;
                } else {
                    const float* sp = reinterpret_cast<const float*>(rp) + off;
                    float4 v = src == me ? *reinterpret_cast<const float4*>(sp)
                                         : prim::load_fresh4(sp);
                    *reinterpret_cast<float4*>(out + d_off) = v;
                }
            }
        }
    } else {
        u32 tot = rows * cols;
        for (u32 i = tid; i < tot; i += stride) {
            u32 row = i / cols;
            u32 col = i - row * cols;
            u32 src = col / width;
            if (src == me && direct_self) continue;
            u32 j = col - src * width;
            const Elem* sp = src == me ? mine
                                       : reinterpret_cast<const Elem*>(
                                             recv + arx::recv_off(par, src, nr));
            u64 off = u64(row) * width + j;
            out[i] = src == me ? sp[off] : prim::load_fresh(sp + off);
        }
    }
    arx::finish_seq(blocks, state, seq);
}

#define ARX_AG_DEF(NAME, LOCAL_BF16)                                                              \
    extern "C" __global__ ARX_BOUNDS void NAME(                                                   \
        u64 send_p, u64 recv_p, u64 flag_p, u64 ctl_p, u64* state, u32* blocks, u64 from_p,       \
        u64 to_p, u32 rows, u32 width, u32 me, u32 nr, u32 lanes, u64 timeout) {                  \
        allgather_body<LOCAL_BF16>(send_p, recv_p, flag_p, ctl_p, state, blocks, from_p, to_p,   \
                                   rows, width, me, nr, lanes, timeout);                          \
    }

ARX_AG_DEF(tessera_arx_allgather, false)
ARX_AG_DEF(tessera_arx_allgather_bf16io, true)
