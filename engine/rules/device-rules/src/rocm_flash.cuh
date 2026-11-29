#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_HIP)

namespace {

typedef float flash_f32x8 __attribute__((ext_vector_type(8)));
typedef _Float16 flash_f16x16 __attribute__((ext_vector_type(16)));
typedef u32 flash_u32x8 __attribute__((ext_vector_type(8)));

// Online softmax and P.V WMMA. `Soft` holds per-kernel math.
template <u32 NT_K, u32 DT, class Soft, class Src>
TESSERA_FN void rocm_flash_pv(const flash_f32x8 sc[NT_K], flash_f32x8 o_acc[DT], float& m_max,
                              float& l_sum, u32 sel0, u32 sel1, const Src& src, u32 col16) {
    float rm = Soft::FLOOR;
#pragma unroll
    for (u32 nt = 0u; nt < NT_K; nt++) {
        float a0 = Soft::max2(Soft::max2(sc[nt][0], sc[nt][1]), Soft::max2(sc[nt][2], sc[nt][3]));
        float a1 = Soft::max2(Soft::max2(sc[nt][4], sc[nt][5]), Soft::max2(sc[nt][6], sc[nt][7]));
        rm = Soft::max2(rm, Soft::max2(a0, a1));
    }
    rm = Soft::max2(rm, __shfl_xor(rm, 16));
    float m_new = Soft::max2(m_max, rm);
    float m_safe = (m_new > Soft::CUT) ? m_new : 0.0f;
    float alpha = Soft::alpha(m_max, m_safe);
#pragma unroll
    for (u32 dt = 0u; dt < DT; dt++) {
#pragma unroll
        for (u32 e = 0u; e < 8u; e++) o_acc[dt][e] *= alpha;
    }

    float rsum = 0.0f;
#pragma unroll
    for (u32 nt = 0u; nt < NT_K; nt++) {
        float p0 = Soft::prob(sc[nt][0], m_safe);
        float p1 = Soft::prob(sc[nt][1], m_safe);
        float p2 = Soft::prob(sc[nt][2], m_safe);
        float p3 = Soft::prob(sc[nt][3], m_safe);
        float p4 = Soft::prob(sc[nt][4], m_safe);
        float p5 = Soft::prob(sc[nt][5], m_safe);
        float p6 = Soft::prob(sc[nt][6], m_safe);
        float p7 = Soft::prob(sc[nt][7], m_safe);
        rsum += ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7));
        u32 u0 = __builtin_bit_cast(u32, __builtin_amdgcn_cvt_pkrtz(p0, p1));
        u32 u1 = __builtin_bit_cast(u32, __builtin_amdgcn_cvt_pkrtz(p2, p3));
        u32 u2 = __builtin_bit_cast(u32, __builtin_amdgcn_cvt_pkrtz(p4, p5));
        u32 u3 = __builtin_bit_cast(u32, __builtin_amdgcn_cvt_pkrtz(p6, p7));
        u32 q0p = __shfl_xor(u0, 16);
        u32 q1p = __shfl_xor(u1, 16);
        u32 q2p = __shfl_xor(u2, 16);
        u32 q3p = __shfl_xor(u3, 16);
        flash_u32x8 pw = {
            __builtin_amdgcn_perm(q0p, u0, sel0), __builtin_amdgcn_perm(q0p, u0, sel1),
            __builtin_amdgcn_perm(q1p, u1, sel0), __builtin_amdgcn_perm(q1p, u1, sel1),
            __builtin_amdgcn_perm(q2p, u2, sel0), __builtin_amdgcn_perm(q2p, u2, sel1),
            __builtin_amdgcn_perm(q3p, u3, sel0), __builtin_amdgcn_perm(q3p, u3, sel1),
        };
        flash_f16x16 pf = __builtin_bit_cast(flash_f16x16, pw);
        if constexpr (Soft::V_PREFETCH) {
            flash_f16x16 vf0 = Soft::load_v(src, 0u, nt, col16);
#pragma unroll
            for (u32 dt = 0u; dt < DT; dt++) {
                flash_f16x16 vf_next;
                if (dt + 1u < DT) vf_next = Soft::load_v(src, dt + 1u, nt, col16);
                o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(vf0, pf, o_acc[dt]);
                vf0 = vf_next;
            }
        } else {
            // Compiler barriers stop the scheduler from hoisting all V loads.
            asm volatile("" ::: "memory");
#pragma unroll
            for (u32 dt = 0u; dt < DT; dt++) {
                flash_f16x16 vf = Soft::load_v(src, dt, nt, col16);
                o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(vf, pf, o_acc[dt]);
                if ((dt & 1u) == 1u) asm volatile("" ::: "memory");
            }
        }
    }
    rsum += __shfl_xor(rsum, 16);
    l_sum = Soft::lsum(l_sum, alpha, rsum);
    m_max = m_new;
}

}  // namespace

#endif
