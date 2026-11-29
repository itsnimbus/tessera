// Wave32 vectorized on-GPU top-k/top-p/min-p/temperature sampler for F32 logits.

#define SAMPLE_THREADS 256u
#define SAMPLE_WARPS 8u
#define SAMPLE_EXACT 256u
#define SAMPLE_BINS 256u

struct SampleParam {
    float temp;
    float top_p;
    float min_p;
    float unit;
    unsigned int top_k;
};

__device__ __forceinline__ float sample_neg_inf() {
    return -__builtin_huge_valf();
}

__device__ __forceinline__ void sample_max_upd(
    float v, unsigned int i, float& best, unsigned int& arg) {
    bool better = (v > best) || (v == best && i < arg);
    if (better) {
        best = v;
        arg = i;
    }
}

__device__ __forceinline__ void sample_wave_max(float& v, unsigned int& i, int lim) {
    for (int off = lim; off > 0; off >>= 1) {
        float ov = __shfl_down(v, off, 32);
        unsigned int oi = __shfl_down(i, off, 32);
        sample_max_upd(ov, oi, v, i);
    }
}

__device__ __forceinline__ void sample_block_max(
    float& v, unsigned int& i, unsigned int tid, unsigned int width,
    float* sm_v, unsigned int* sm_i) {
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5u;
    sample_wave_max(v, i, 16);
    if (lane == 0u) {
        sm_v[warp] = v;
        sm_i[warp] = i;
    }
    __syncthreads();
    if (warp == 0u) {
        v = (lane < SAMPLE_WARPS) ? sm_v[lane] : sample_neg_inf();
        i = (lane < SAMPLE_WARPS) ? sm_i[lane] : width;
        sample_wave_max(v, i, 4);
    }
}

// Vectorized 16-byte aligned f32 max and argmax over [0, vocab).
__device__ __forceinline__ void sample_scan_max(
    const float* row_ptr, unsigned int vocab, unsigned int tid,
    float& best, unsigned int& arg) {
    unsigned long long addr = reinterpret_cast<unsigned long long>(row_ptr);
    unsigned int rem = static_cast<unsigned int>((addr & 15u) >> 2u);
    unsigned int lead = (rem == 0u) ? 0u : (4u - rem);
    if (lead > vocab) lead = vocab;
    if (tid < lead) {
        sample_max_upd(row_ptr[tid], tid, best, arg);
    }
    unsigned int vstart = lead;
    unsigned int vcount = (vocab - vstart) >> 2u;
    const float4* vptr = reinterpret_cast<const float4*>(row_ptr + vstart);
    for (unsigned int v = tid; v < vcount; v += SAMPLE_THREADS) {
        float4 d = vptr[v];
        unsigned int base = vstart + (v << 2u);
        sample_max_upd(d.x, base + 0u, best, arg);
        sample_max_upd(d.y, base + 1u, best, arg);
        sample_max_upd(d.z, base + 2u, best, arg);
        sample_max_upd(d.w, base + 3u, best, arg);
    }
    unsigned int tstart = vstart + (vcount << 2u);
    if (tstart + tid < vocab) {
        unsigned int idx = tstart + tid;
        sample_max_upd(row_ptr[idx], idx, best, arg);
    }
}

__device__ __forceinline__ bool sample_before(
    float va, unsigned int ia, float vb, unsigned int ib) {
    return (va > vb) || (va == vb && ia < ib);
}

// Bitonic sort of 256 pairs descending by value.
__device__ __forceinline__ void sample_sort_256(
    float* sm_val, unsigned int* sm_id, unsigned int tid) {
    for (unsigned int k = 2u; k <= SAMPLE_EXACT; k <<= 1u) {
        for (unsigned int j = k >> 1u; j > 0u; j >>= 1u) {
            unsigned int ixj = tid ^ j;
            if (ixj > tid) {
                float va = sm_val[tid];
                unsigned int ia = sm_id[tid];
                float vb = sm_val[ixj];
                unsigned int ib = sm_id[ixj];
                bool desc = (tid & k) == 0u;
                bool swap = desc ? !sample_before(va, ia, vb, ib)
                                 : sample_before(va, ia, vb, ib);
                if (swap) {
                    sm_val[tid] = vb;
                    sm_id[tid] = ib;
                    sm_val[ixj] = va;
                    sm_id[ixj] = ia;
                }
            }
            __syncthreads();
        }
    }
}

extern "C" __global__ void rocm_sample_f32(
    const float* __restrict__ logits,
    const SampleParam* __restrict__ params,
    unsigned int* __restrict__ out,
    unsigned int vocab) {
    unsigned int row = blockIdx.x;
    unsigned int tid = threadIdx.x;
    const float* row_ptr =
        logits + static_cast<unsigned long long>(row) * static_cast<unsigned long long>(vocab);
    SampleParam p = params[row];

    __shared__ float sm_val[SAMPLE_EXACT];
    __shared__ unsigned int sm_id[SAMPLE_EXACT];
    __shared__ unsigned int sm_hcnt[SAMPLE_BINS];
    __shared__ float sm_hw[SAMPLE_BINS];
    __shared__ float sm_red_v[SAMPLE_WARPS];
    __shared__ unsigned int sm_red_i[SAMPLE_WARPS];
    __shared__ float sm_max;
    __shared__ unsigned int sm_arg;
    __shared__ unsigned int sm_cnt;
    __shared__ float sm_cut;
    __shared__ unsigned int sm_win;
    __shared__ float sm_rem;

    float best = sample_neg_inf();
    unsigned int arg = vocab;
    sample_scan_max(row_ptr, vocab, tid, best, arg);
    sample_block_max(best, arg, tid, vocab, sm_red_v, sm_red_i);
    if (tid == 0u) {
        sm_max = best;
        sm_arg = (arg < vocab) ? arg : 0u;
    }
    __syncthreads();

    float max_val = sm_max;
    unsigned int argmax_id = sm_arg;
    if (p.temp <= 0.0f || !isfinite(max_val)) {
        if (tid == 0u) out[row] = argmax_id;
        return;
    }

    float inv_temp = 1.0f / p.temp;
    float floor_v = max_val - 20.0f * p.temp;
    if (p.min_p > 0.0f) {
        floor_v = fmaxf(floor_v, max_val + p.temp * logf(p.min_p));
    }
    float span = max_val - floor_v;
    float scale = (span > 0.0f) ? (255.0f / span) : 0.0f;

    sm_hcnt[tid] = 0u;
    sm_hw[tid] = 0.0f;
    if (tid == 0u) sm_cnt = 0u;
    __syncthreads();

    for (unsigned int i = tid; i < vocab; i += SAMPLE_THREADS) {
        float v = row_ptr[i];
        if (isfinite(v) && v >= floor_v) {
            unsigned int pos = atomicAdd(&sm_cnt, 1u);
            if (pos < SAMPLE_EXACT) {
                sm_val[pos] = v;
                sm_id[pos] = i;
            }
            float w = expf((v - max_val) * inv_temp);
            unsigned int bin = (span > 0.0f) ? static_cast<unsigned int>((v - floor_v) * scale) : 255u;
            if (bin >= SAMPLE_BINS) bin = SAMPLE_BINS - 1u;
            atomicAdd(&sm_hcnt[bin], 1u);
            atomicAdd(&sm_hw[bin], w);
        }
    }
    __syncthreads();

    unsigned int n = sm_cnt;
    if (n <= 1u) {
        if (tid == 0u) out[row] = argmax_id;
        return;
    }

    // Exact path for <= 256 surviving candidates.
    if (n <= SAMPLE_EXACT) {
        if (tid >= n) {
            sm_val[tid] = sample_neg_inf();
            sm_id[tid] = 0xFFFFFFFFu;
        }
        __syncthreads();
        sample_sort_256(sm_val, sm_id, tid);
        if (tid == 0u) {
            unsigned int keep = n;
            if (p.top_k > 0u && p.top_k < keep) keep = p.top_k;
            float total = 0.0f;
            for (unsigned int i = 0u; i < keep; ++i) {
                float w = expf((sm_val[i] - max_val) * inv_temp);
                sm_hw[i] = w;
                total += w;
            }
            if (p.top_p < 1.0f && keep > 1u) {
                float limit = p.top_p * total;
                float acc = 0.0f;
                for (unsigned int i = 0u; i < keep; ++i) {
                    acc += sm_hw[i];
                    if (acc >= limit) {
                        keep = i + 1u;
                        total = acc;
                        break;
                    }
                }
            }
            float target = p.unit * total;
            float acc = 0.0f;
            unsigned int pick = sm_id[keep - 1u];
            for (unsigned int i = 0u; i < keep; ++i) {
                acc += sm_hw[i];
                if (target < acc) {
                    pick = sm_id[i];
                    break;
                }
            }
            out[row] = pick;
        }
        return;
    }

    // Large-candidate path: histogram threshold then chunk prefix draw.
    if (tid == 0u) {
        float cut = floor_v;
        if (p.top_k > 0u || p.top_p < 1.0f) {
            unsigned int k_bin = 0u;
            float total_k = 0.0f;
            if (p.top_k > 0u) {
                unsigned int c = 0u;
                for (int b = 255; b >= 0; --b) {
                    c += sm_hcnt[b];
                    total_k += sm_hw[b];
                    k_bin = static_cast<unsigned int>(b);
                    if (c >= p.top_k) break;
                }
            } else {
                for (unsigned int b = 0u; b < SAMPLE_BINS; ++b) {
                    total_k += sm_hw[b];
                }
            }
            unsigned int cut_bin = k_bin;
            if (p.top_p < 1.0f) {
                float limit = p.top_p * total_k;
                float acc = 0.0f;
                for (int b = 255; b >= static_cast<int>(k_bin); --b) {
                    acc += sm_hw[b];
                    cut_bin = static_cast<unsigned int>(b);
                    if (acc >= limit) break;
                }
            }
            cut = floor_v + (static_cast<float>(cut_bin) / 255.0f) * span;
        }
        sm_cut = cut;
    }
    __syncthreads();

    float cut = sm_cut;
    unsigned int chunk = (vocab + SAMPLE_THREADS - 1u) / SAMPLE_THREADS;
    unsigned int c0 = tid * chunk;
    unsigned int c1 = c0 + chunk;
    if (c1 > vocab) c1 = vocab;
    float my_w = 0.0f;
    for (unsigned int i = c0; i < c1; ++i) {
        float v = row_ptr[i];
        if (isfinite(v) && v >= cut) {
            my_w += expf((v - max_val) * inv_temp);
        }
    }
    sm_hw[tid] = my_w;
    __syncthreads();

    if (tid == 0u) {
        float total = 0.0f;
        for (unsigned int t = 0u; t < SAMPLE_THREADS; ++t) {
            total += sm_hw[t];
        }
        float target = p.unit * total;
        float acc = 0.0f;
        unsigned int win = SAMPLE_THREADS;
        float rem = 0.0f;
        for (unsigned int t = 0u; t < SAMPLE_THREADS; ++t) {
            float next = acc + sm_hw[t];
            if (sm_hw[t] > 0.0f && target < next) {
                win = t;
                rem = target - acc;
                break;
            }
            acc = next;
        }
        sm_win = win;
        sm_rem = rem;
        if (win == SAMPLE_THREADS) out[row] = argmax_id;
    }
    __syncthreads();

    if (tid == sm_win) {
        float acc = 0.0f;
        unsigned int pick = argmax_id;
        for (unsigned int i = c0; i < c1; ++i) {
            float v = row_ptr[i];
            if (isfinite(v) && v >= cut) {
                pick = i;
                acc += expf((v - max_val) * inv_temp);
                if (sm_rem < acc) break;
            }
        }
        out[row] = pick;
    }
}
