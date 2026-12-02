//! The matrix unit's tile, spelled for each dialect.

/// Metal: 8x8 f32 simdgroup matrices, which multiply in f32.
pub const METAL: &str = "#define TILE_M 8
#define TILE_N 8
#define TILE_K 8
typedef simdgroup_float8x8 tile_acc;
typedef simdgroup_float8x8 tile_a;
typedef simdgroup_float8x8 tile_b;
#define TILE_ZERO(acc) acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f)
#define TILE_LOAD_A(f, p, s) simdgroup_load(f, p, s)
#define TILE_LOAD_B(f, p, s) simdgroup_load(f, p, s, ulong2(0, 0), true)
typedef simdgroup_float8x8 tile_held;
#define TILE_HOLD_A(h, p, s) simdgroup_load(h, p, s)
#define TILE_HELD_A(f, h) f = h
#define TILE_MMA(c, a, b) simdgroup_multiply_accumulate(c, a, b, c)
#define TILE_COUNT 2
#define TILE_ROW(e) (((lane / 4) & 4) + ((lane / 2) % 4))
#define TILE_COL(e) ((((lane / 4) & 2) * 2) + ((lane % 2) * 2) + (e))
#define TILE_VAL(acc, e) ((acc).thread_elements()[e])
#define TILE_DIRECT 1
#define TILE_SCALE(acc, e, by) ((acc).thread_elements()[e] *= (by))

";

/// CUDA: tf32 `mma.sync` in three parts, and bf16 helpers.
const CUDA: &str = "#define TILE_M 16
#define TILE_N 8
#define TILE_K 8
typedef struct { float v[4]; } tile_acc;
typedef struct { u32 hi[4]; u32 lo[4]; } tile_a;
typedef struct { u32 hi[2]; u32 lo[2]; } tile_b;
#define TILE_ZERO(acc) (acc).v[0] = (acc).v[1] = (acc).v[2] = (acc).v[3] = 0.0f
__device__ __forceinline__ void tile_split(float x, u32 &hi, u32 &lo) {
    asm(\"cvt.rna.tf32.f32 %0, %1;\" : \"=r\"(hi) : \"f\"(x));
    float rest = x - __uint_as_float(hi);
    asm(\"cvt.rna.tf32.f32 %0, %1;\" : \"=r\"(lo) : \"f\"(rest));
}
__device__ __forceinline__ void tile_load_a(tile_a &f, const float *p, u32 s, u32 lane) {
    u32 g = lane / 4, t = lane % 4;
    tile_split(p[g * s + t], f.hi[0], f.lo[0]);
    tile_split(p[(g + 8) * s + t], f.hi[1], f.lo[1]);
    tile_split(p[g * s + t + 4], f.hi[2], f.lo[2]);
    tile_split(p[(g + 8) * s + t + 4], f.hi[3], f.lo[3]);
}
__device__ __forceinline__ void tile_load_b(tile_b &f, const float *p, u32 s, u32 lane) {
    u32 g = lane / 4, t = lane % 4;
    tile_split(p[g * s + t], f.hi[0], f.lo[0]);
    tile_split(p[g * s + t + 4], f.hi[1], f.lo[1]);
}
__device__ __forceinline__ void tile_one(tile_acc &c, const u32 *a, const u32 *b) {
    asm volatile(\"mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 \"
                 \"{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\"
                 : \"+f\"(c.v[0]), \"+f\"(c.v[1]), \"+f\"(c.v[2]), \"+f\"(c.v[3])
                 : \"r\"(a[0]), \"r\"(a[1]), \"r\"(a[2]), \"r\"(a[3]), \"r\"(b[0]), \"r\"(b[1]));
}
#define TILE_LOAD_A(f, p, s) tile_load_a(f, p, s, lane)
#define TILE_LOAD_B(f, p, s) tile_load_b(f, p, s, lane)
typedef struct { float v[4]; } tile_held;
__device__ __forceinline__ void tile_hold_a(tile_held &h, const float *p, u32 s, u32 lane) {
    u32 g = lane / 4, t = lane % 4;
    h.v[0] = p[g * s + t];
    h.v[1] = p[(g + 8) * s + t];
    h.v[2] = p[g * s + t + 4];
    h.v[3] = p[(g + 8) * s + t + 4];
}
__device__ __forceinline__ void tile_held_a(tile_a &f, const tile_held &h) {
    for (u32 e = 0; e < 4; e++) tile_split(h.v[e], f.hi[e], f.lo[e]);
}
#define TILE_HOLD_A(h, p, s) tile_hold_a(h, p, s, lane)
#define TILE_HELD_A(f, h) tile_held_a(f, h)
#define TILE_MMA(c, a, b) do { tile_one(c, (a).lo, (b).hi); tile_one(c, (a).hi, (b).lo); tile_one(c, (a).hi, (b).hi); } while (0)
__device__ __forceinline__ void tile_ldm_a(u32 *r, const u32 *p) {
    u32 at = (u32)__cvta_generic_to_shared(p);
    asm volatile(\"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\"
                 : \"=r\"(r[0]), \"=r\"(r[1]), \"=r\"(r[2]), \"=r\"(r[3]) : \"r\"(at));
}
__device__ __forceinline__ void tile_ldm_b(u32 *b0, u32 *b1, const u32 *p) {
    u32 r[4];
    tile_ldm_a(r, p);
    b0[0] = r[0]; b0[1] = r[1]; b1[0] = r[2]; b1[1] = r[3];
}
__device__ __forceinline__ void tile_mma_bf16(tile_acc &c, const u32 *a, const u32 *b) {
    asm volatile(\"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 \"
                 \"{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\"
                 : \"+f\"(c.v[0]), \"+f\"(c.v[1]), \"+f\"(c.v[2]), \"+f\"(c.v[3])
                 : \"r\"(a[0]), \"r\"(a[1]), \"r\"(a[2]), \"r\"(a[3]), \"r\"(b[0]), \"r\"(b[1]));
}
#define TILE_COUNT 4
#define TILE_ROW(e) ((lane / 4) + ((e) / 2) * 8)
#define TILE_COL(e) ((lane % 4) * 2 + ((e) % 2))
#define TILE_VAL(acc, e) ((acc).v[e])
";

/// HIP: f16 wmma for `$wave` lanes, holding `$count` floats each.
macro_rules! hip_tile {
    ($name:ident, $wave:literal, $count:literal, $zero:literal, $rows:literal) => {
        const $name: &str = concat!(
            "#define TILE_M 16
#define TILE_N 16
#define TILE_K 16
typedef float tile_acc __attribute__((ext_vector_type(",
            $count,
            ")));
typedef _Float16 tile_half __attribute__((ext_vector_type(16)));
typedef struct { tile_half hi; tile_half lo; } tile_a;
typedef tile_a tile_b;
#define TILE_ZERO(acc) acc = (tile_acc){",
            $zero,
            "}
__device__ __forceinline__ void tile_load_row(tile_a &f, const float *p, u32 s, u32 lane) {
    const float *row = p + (lane % 16) * s;
    for (u32 i = 0; i < 16; i++) {
        _Float16 hi = (_Float16)row[i];
        f.hi[i] = hi;
        f.lo[i] = (_Float16)(row[i] - (float)hi);
    }
}
#define TILE_LOAD_A(f, p, s) tile_load_row(f, p, s, lane)
#define TILE_LOAD_B(f, p, s) tile_load_row(f, p, s, lane)
typedef tile_a tile_held;
#define TILE_HOLD_A(h, p, s) tile_load_row(h, p, s, lane)
#define TILE_HELD_A(f, h) f = h
#define TILE_MMA(c, a, b) do { \\
    c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w",
            $wave,
            "((a).lo, (b).hi, c); \\
    c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w",
            $wave,
            "((a).hi, (b).lo, c); \\
    c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w",
            $wave,
            "((a).hi, (b).hi, c); } while (0)
#define TILE_COUNT ",
            $count,
            "
#define TILE_ROW(e) (",
            $rows,
            " * (e) + lane / 16)
#define TILE_COL(e) (lane % 16)
#define TILE_VAL(acc, e) ((acc)[e])
"
        );
    };
}

// Three f16 parts keep 22 bits. Lanes past 16 repeat.
hip_tile!(HIP, "32", "8", "0, 0, 0, 0, 0, 0, 0, 0", "2");
hip_tile!(HIP64, "64", "4", "0, 0, 0, 0", "4");

/// Lane counts with a HIP tile layout.
pub(crate) const HIP_LANES: [usize; 2] = [32, 64];

/// HIP's tile text for `lanes`, for compilers other than hiprtc.
pub fn hip(lanes: usize) -> &'static str {
    match lanes {
        64 => HIP64,
        _ => HIP,
    }
}

/// OpenCL: 8x8 f32 subgroup-32 fallback tile.
pub(crate) const OPENCL: &str = "#define TILE_M 8
#define TILE_N 8
#define TILE_K 8
typedef struct { float v[2]; } tile_acc;
typedef struct { float v[8]; } tile_a;
typedef struct { float v[2][8]; } tile_b;
typedef tile_a tile_held;
#define TILE_ZERO(acc) do { (acc).v[0] = 0.0f; (acc).v[1] = 0.0f; } while (0)
#define TILE_LOAD_A(f, p, s) do { \\
    u32 _r = lane >> 2u; \\
    for (u32 _k = 0u; _k < 8u; _k++) (f).v[_k] = (p)[_r * (s) + _k]; \\
} while (0)
#define TILE_LOAD_B(f, p, s) do { \\
    u32 _c = (lane & 3u) << 1u; \\
    for (u32 _k = 0u; _k < 8u; _k++) { \\
        (f).v[0][_k] = (p)[_c * (s) + _k]; \\
        (f).v[1][_k] = (p)[(_c + 1u) * (s) + _k]; \\
    } \\
} while (0)
#define TILE_HOLD_A(h, p, s) TILE_LOAD_A(h, p, s)
#define TILE_HELD_A(f, h) do { (f) = (h); } while (0)
#define TILE_MMA(c, a, b) do { \\
    for (u32 _k = 0u; _k < 8u; _k++) { \\
        (c).v[0] = fma((a).v[_k], (b).v[0][_k], (c).v[0]); \\
        (c).v[1] = fma((a).v[_k], (b).v[1][_k], (c).v[1]); \\
    } \\
} while (0)
#define TILE_COUNT 2
#define TILE_ROW(e) (lane >> 2u)
#define TILE_COL(e) (((lane & 3u) << 1u) + (e))
#define TILE_VAL(acc, e) ((acc).v[e])
#define TILE_DIRECT 1
#define TILE_SCALE(acc, e, by) ((acc).v[e] *= (by))

";

/// The CUDA text, with HIP's tile when hiprtc compiles it.
pub fn cuda(lanes: usize) -> String {
    let hip = hip(lanes);
    format!("#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)\n{hip}#else\n{CUDA}#endif\n\n")
}
