//! RDNA 3/3.5 ROCm WMMA GEMM rule.

use tessera_device::epilogue::{has_bias2, has_other, rocm_o_bf16};
use tessera_device::{f32_only, rocm_rule};
use tessera_device_linear::{
    LOCAL, RocmSource, THREADS, epi_accepts, mm_draft, pick_divisor, push_epi_reads, rocm_needs,
    weight_x_accepts,
};
use tessera_graph::Order;
use tessera_linear::{MatmulBase, MmDims, check_mm_base, match_epi_site};
use tessera_lower::form::Load as Stored;
use tessera_lower::{Arg, Draft, Kernel, Launch, Load, Shape, Source, Step, T, Tree};

const ROCM_MM: &str = include_str!("mm.cu");
const MM_THREADS: usize = 128;

tessera_device::device_module!(pub(crate) rocm_mm_source = Rocm("rocm_mm.kernel", ROCM_MM, LOCAL));

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RocmMmForm {
    Bf16,
    Int4,
    Mxfp8,
}

impl RocmMmForm {
    fn entry(self, bm: usize, split: bool) -> &'static str {
        match (self, bm, split) {
            (RocmMmForm::Bf16, 16, false) => "rocm_mm_bf16_r16",
            (RocmMmForm::Bf16, 16, true) => "rocm_mm_bf16_r16_sk",
            (RocmMmForm::Bf16, 64, false) => "rocm_mm_bf16_r64",
            (RocmMmForm::Bf16, 64, true) => "rocm_mm_bf16_r64_sk",
            (RocmMmForm::Bf16, _, false) => "rocm_mm_bf16_r128",
            (RocmMmForm::Bf16, _, true) => "rocm_mm_bf16_r128_sk",
            (RocmMmForm::Int4, 16, false) => "rocm_mm_int4_r16",
            (RocmMmForm::Int4, 16, true) => "rocm_mm_int4_r16_sk",
            (RocmMmForm::Int4, 64, false) => "rocm_mm_int4_r64",
            (RocmMmForm::Int4, 64, true) => "rocm_mm_int4_r64_sk",
            (RocmMmForm::Int4, _, false) => "rocm_mm_int4_r128",
            (RocmMmForm::Int4, _, true) => "rocm_mm_int4_r128_sk",
            (RocmMmForm::Mxfp8, 16, false) => "rocm_mm_mxfp8_r16",
            (RocmMmForm::Mxfp8, 16, true) => "rocm_mm_mxfp8_r16_sk",
            (RocmMmForm::Mxfp8, 64, false) => "rocm_mm_mxfp8_r64",
            (RocmMmForm::Mxfp8, 64, true) => "rocm_mm_mxfp8_r64_sk",
            (RocmMmForm::Mxfp8, _, false) => "rocm_mm_mxfp8_r128",
            (RocmMmForm::Mxfp8, _, true) => "rocm_mm_mxfp8_r128_sk",
        }
    }

    fn name(self, split: bool) -> &'static str {
        match (self, split) {
            (RocmMmForm::Bf16, false) => "rocm_mm_bf16",
            (RocmMmForm::Bf16, true) => "rocm_mm_bf16_sk",
            (RocmMmForm::Int4, false) => "rocm_mm_int4_g32",
            (RocmMmForm::Int4, true) => "rocm_mm_int4_g32_sk",
            (RocmMmForm::Mxfp8, false) => "rocm_mm_mxfp8",
            (RocmMmForm::Mxfp8, true) => "rocm_mm_mxfp8_sk",
        }
    }

    fn smem(self, bm: usize) -> usize {
        match (self, bm) {
            (RocmMmForm::Bf16, 16) => 10 * 1024,
            (RocmMmForm::Bf16, 64) => 16 * 1024,
            (RocmMmForm::Bf16, _) => 32 * 1024,
            (_, 16) => 10 * 1024,
            (_, 64) => 12 * 1024,
            (_, _) => 22 * 1024,
        }
    }
}

/// RDNA 3/3.5 WMMA GEMM and multi-row BF16 GEMV kernel.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = mm_name(self.kind, self.m, self.ks > 1),
    sizes = [self.m, self.n, self.k],
    work = self.m * self.n * self.k,
    accepts = mm_accepts,
    emits = f32_only,
    needs = rocm_needs(
        mm_smem(self.kind, self.m, self.n),
        mm_threads(self.kind, self.m, self.n),
        !is_bf16_mv(self.kind, self.m),
    ),
    order = Order::PerConfig,
    source = Source::rocm(
        rocm_mm_source(),
        mm_entry(self.kind, self.m, self.n, self.ks > 1),
    ),
    launches = mm_launches,
    shape = Shape::grid(
        mm_grid(self.kind, self.m, self.n, self.ks),
        mm_threads(self.kind, self.m, self.n),
    ),
    load = mm_load,
    unproven,
)]
struct RocmMm {
    m: usize,
    n: usize,
    k: usize,
    ks: usize,
    mode: u32,
    kind: RocmMmForm,
    form: &'static dyn Stored,
}

fn is_bf16_mv(kind: RocmMmForm, m: usize) -> bool {
    matches!(kind, RocmMmForm::Bf16) && m <= 8
}

fn mm_entry(kind: RocmMmForm, m: usize, n: usize, split: bool) -> &'static str {
    if !is_bf16_mv(kind, m) {
        return kind.entry(mm_bm(kind, m, n), split);
    }
    match (m, split) {
        (2, false) => "rocm_mm_bf16_mv2",
        (2, true) => "rocm_mm_bf16_mv2_sk",
        (3, false) => "rocm_mm_bf16_mv3",
        (3, true) => "rocm_mm_bf16_mv3_sk",
        (4, false) => "rocm_mm_bf16_mv4",
        (4, true) => "rocm_mm_bf16_mv4_sk",
        (_, false) => "rocm_mm_bf16_mv8",
        (_, true) => "rocm_mm_bf16_mv8_sk",
    }
}

fn mm_name(kind: RocmMmForm, m: usize, split: bool) -> &'static str {
    match (is_bf16_mv(kind, m), split) {
        (true, false) => "rocm_mm_bf16_mv",
        (true, true) => "rocm_mm_bf16_mv_sk",
        (false, _) => kind.name(split),
    }
}

fn mm_smem(kind: RocmMmForm, m: usize, n: usize) -> usize {
    if is_bf16_mv(kind, m) {
        0
    } else {
        kind.smem(mm_bm(kind, m, n))
    }
}

fn mm_bm(kind: RocmMmForm, m: usize, n: usize) -> usize {
    if m <= 16 {
        16
    } else if !matches!(kind, RocmMmForm::Mxfp8)
        && m >= 128
        && n >= 128
        && m.div_ceil(128) * n.div_ceil(128) >= 32
    {
        128
    } else {
        64
    }
}

fn mm_bn(kind: RocmMmForm, m: usize, n: usize) -> usize {
    if mm_bm(kind, m, n) == 128 { 128 } else { 64 }
}

fn mm_threads(kind: RocmMmForm, m: usize, n: usize) -> usize {
    if is_bf16_mv(kind, m) {
        64
    } else if mm_bm(kind, m, n) == 128 {
        THREADS
    } else {
        MM_THREADS
    }
}

const MV_BN: usize = 4;

fn mv_cols(n: usize) -> usize {
    if n > 8192 { MV_BN * 4 } else { MV_BN }
}

fn mm_grid(kind: RocmMmForm, m: usize, n: usize, ks: usize) -> (usize, usize) {
    if is_bf16_mv(kind, m) {
        return (n.div_ceil(mv_cols(n)) * ks, 1);
    }
    (
        n.div_ceil(mm_bn(kind, m, n)) * ks,
        m.div_ceil(mm_bm(kind, m, n)),
    )
}

fn mm_accepts(k: &RocmMm, input: usize, form: &dyn Stored) -> bool {
    if k.ks == 1 && input >= 2 {
        return epi_accepts(k.mode, input, 2, rocm_o_bf16(k.mode), form);
    }
    weight_x_accepts(input, false, k.form, form)
}

fn mm_load(k: &RocmMm, _: usize) -> Option<Load> {
    let (across, down) = mm_grid(k.kind, k.m, k.n, k.ks);
    let threads = mm_threads(k.kind, k.m, k.n);
    let mut reads = vec![k.form.bytes(k.n * k.k) as f64, (4 * k.m * k.k) as f64];
    if k.ks == 1 {
        push_epi_reads(&mut reads, k.mode, rocm_o_bf16(k.mode), k.m, k.n);
    }
    let step_k = if is_bf16_mv(k.kind, k.m) { 256 } else { 32 };
    let mut load = Load {
        threads: across * down * threads,
        group: threads,
        trips: (k.k.div_ceil(step_k) as f64 / k.ks as f64).max(1.0),
        reads,
        written: (4 * k.ks * k.m * k.n) as f64,
        flight: 1024.0,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    Some(load)
}

fn mm_launches(k: &RocmMm, step: &Step) -> Vec<Launch> {
    let shape = k.shape().expect("a grid");
    let other = if k.ks == 1 && has_other(k.mode) {
        step.read(2)
    } else {
        step.read(0)
    };
    let bias = if k.ks == 1 && has_bias2(k.mode) {
        step.read(3)
    } else {
        step.read(0)
    };
    let args = vec![
        step.read(0),
        step.read(1),
        other,
        bias,
        step.out(),
        Arg::count(k.m),
        Arg::count(k.n),
        Arg::count(k.k),
        Arg::value(&k.mode),
        Arg::count(k.ks),
    ];
    vec![Launch { args, shape }]
}

struct RocmSite {
    x: T,
    w: T,
    m: usize,
    n: usize,
    k: usize,
    ks: usize,
    kind: RocmMmForm,
    form: &'static dyn Stored,
}

impl MmDims for RocmSite {
    fn dims(&self) -> (usize, usize) {
        (self.m, self.n)
    }
}

impl RocmSite {
    fn draft(self, mode: u32, other: Option<T>, bias2: Option<T>) -> Vec<Draft> {
        let mm = RocmMm {
            m: self.m,
            n: self.n,
            k: self.k,
            ks: self.ks,
            mode: if self.ks > 1 { 0 } else { mode },
            kind: self.kind,
            form: self.form,
        };
        mm_draft(
            mm,
            [self.m, self.n],
            [self.x, self.w],
            self.ks,
            mode,
            [other, bias2],
            RocmSource(Some(rocm_mm_source())),
        )
    }
}

fn rocm_mv_ks(n: usize, k: usize) -> usize {
    let k8 = k / 8;
    let base = n.div_ceil(MV_BN);
    if k8 < 128 || base >= 192 {
        return 1;
    }
    let cap = if base >= 64 { 4 } else { 12 }.min(k8 / 32);
    let want = 192usize.div_ceil(base).clamp(1, cap);
    pick_divisor(k8, want, cap)
}

fn rocm_mm_ks(kind: RocmMmForm, m: usize, n: usize, k: usize) -> usize {
    if is_bf16_mv(kind, m) {
        return rocm_mv_ks(n, k);
    }
    let chunks = k.div_ceil(32);
    let base = n.div_ceil(mm_bn(kind, m, n)) * m.div_ceil(mm_bm(kind, m, n));
    if chunks < 32 || base >= 32 {
        return 1;
    }
    let cap = if base >= 16 { 4 } else { 8 }.min(chunks / 4);
    let want = 48usize.div_ceil(base).clamp(1, cap);
    pick_divisor(chunks, want, cap)
}

fn check_mm(tree: &Tree, mat: T) -> Option<Result<RocmSite, String>> {
    let MatmulBase {
        x,
        w,
        m,
        n,
        k,
        form,
        ..
    } = match check_mm_base(tree, mat, false)? {
        Ok(b) => b,
        Err(e) => return Some(Err(e)),
    };
    let kind = match form.name() {
        "bf16" if (m <= 8 && k.is_multiple_of(8)) || k.is_multiple_of(16) => RocmMmForm::Bf16,
        "bf16" if m <= 8 => return Some(Err(format!("k={k} is not a multiple of 8 for bf16"))),
        "bf16" => return Some(Err(format!("k={k} is not a multiple of 16 for bf16"))),
        "int4_g32" if k.is_multiple_of(32) => RocmMmForm::Int4,
        "int4_g32" => return Some(Err(format!("k={k} is not a multiple of 32 for int4_g32"))),
        "mxfp8" if k.is_multiple_of(32) => RocmMmForm::Mxfp8,
        "mxfp8" => return Some(Err(format!("k={k} is not a multiple of 32 for mxfp8"))),
        other => {
            return Some(Err(format!(
                "weight form {other} (supports bf16, int4_g32, mxfp8)"
            )));
        }
    };
    let ks = rocm_mm_ks(kind, m, n, k);
    Some(Ok(RocmSite {
        x,
        w,
        m,
        n,
        k,
        ks,
        kind,
        form,
    }))
}

fn mm_site(tree: &Tree, mat: T) -> Option<RocmSite> {
    check_mm(tree, mat)?.ok()
}

fn propose_rocm_mm(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (site, epi) = match_epi_site(tree, at, mm_site)?;
    Some(site.draft(epi.mode, epi.other, epi.bias2))
}

fn why_mm(tree: &Tree, at: T) -> Option<String> {
    check_mm(tree, at)?.err()
}

rocm_rule!("rocm_mm", propose_rocm_mm, why = why_mm);
