//! RDNA 3/3.5 ROCm WMMA GEMM rule.

use crate::plan_target;
use tessera_device::epilogue::{has_bias2, has_other, rocm_o_bf16};
use tessera_device::{cuda_prefixed, f32_only, rocm_rule};
use tessera_device_linear::{LOCAL, mm_draft};
use tessera_graph::Order;
use tessera_linear::io::{
    RocmSource, THREADS, epi_accepts, pick_divisor, push_epi_reads, rocm_needs, weight_x_accepts,
};
use tessera_linear::{MatmulBase, MmDims, check_mm_base, match_epi_site};
use tessera_lower::form::Load as Stored;
use tessera_lower::{Arg, Draft, Kernel, Launch, Load, Shape, Source, Step, T, Tree};

const ROCM_MM: &str = include_str!("mm.cu");
const MM_THREADS: usize = 128;

tessera_device::device_module!(pub(crate) rocm_mm_source = Rocm("rocm_mm.kernel", ROCM_MM, LOCAL));

tessera_lower::knob_table! {
    kernel "rocm_mm";
    waves_per_eu, knob 1..=16, unset;
    reduce_waves_per_eu, knob 1..=16, unset;
}

fn mm_text(waves: Option<usize>, red_waves: Option<usize>) -> &'static str {
    let defs = [
        waves.map(|v| ("ROCM_MM_WAVES", v)),
        red_waves.map(|v| ("ROCM_MM_RED_WAVES", v)),
    ];
    cuda_prefixed(rocm_mm_source(), defs.into_iter().flatten())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RocmMmForm {
    Bf16,
    F32,
    Int4,
    Q4_0,
    Mxfp8,
}

impl RocmMmForm {
    fn entry(self, bm: usize, bn: usize, split: bool) -> &'static str {
        match (self, bm, bn, split) {
            (RocmMmForm::Bf16, 16, _, false) => "rocm_mm_bf16_r16",
            (RocmMmForm::Bf16, 16, _, true) => "rocm_mm_bf16_r16_sk",
            (RocmMmForm::Bf16, 32, _, false) => "rocm_mm_bf16_r32",
            (RocmMmForm::Bf16, 32, _, true) => "rocm_mm_bf16_r32_sk",
            (RocmMmForm::Bf16, 64, 64, false) => "rocm_mm_bf16_r64",
            (RocmMmForm::Bf16, 64, 64, true) => "rocm_mm_bf16_r64_sk",
            (RocmMmForm::Bf16, 64, _, false) => "rocm_mm_bf16_r64x128",
            (RocmMmForm::Bf16, 64, _, true) => "rocm_mm_bf16_r64x128_sk",
            (RocmMmForm::Bf16, _, _, false) => "rocm_mm_bf16_r128",
            (RocmMmForm::Bf16, _, _, true) => "rocm_mm_bf16_r128_sk",
            (RocmMmForm::F32, _, _, split) => self.name(split),
            (RocmMmForm::Int4, 16, _, false) => "rocm_mm_int4_r16",
            (RocmMmForm::Int4, 16, _, true) => "rocm_mm_int4_r16_sk",
            (RocmMmForm::Int4, 32, _, false) => "rocm_mm_int4_r32",
            (RocmMmForm::Int4, 32, _, true) => "rocm_mm_int4_r32_sk",
            (RocmMmForm::Int4, 64, _, false) => "rocm_mm_int4_r64",
            (RocmMmForm::Int4, 64, _, true) => "rocm_mm_int4_r64_sk",
            (RocmMmForm::Int4, _, _, false) => "rocm_mm_int4_r128",
            (RocmMmForm::Int4, _, _, true) => "rocm_mm_int4_r128_sk",
            (RocmMmForm::Q4_0, 16, _, false) => "rocm_mm_q4_0_r16",
            (RocmMmForm::Q4_0, 16, _, true) => "rocm_mm_q4_0_r16_sk",
            (RocmMmForm::Q4_0, 32, _, false) => "rocm_mm_q4_0_r32",
            (RocmMmForm::Q4_0, 32, _, true) => "rocm_mm_q4_0_r32_sk",
            (RocmMmForm::Q4_0, 64, _, false) => "rocm_mm_q4_0_r64",
            (RocmMmForm::Q4_0, 64, _, true) => "rocm_mm_q4_0_r64_sk",
            (RocmMmForm::Q4_0, _, _, false) => "rocm_mm_q4_0_r128",
            (RocmMmForm::Q4_0, _, _, true) => "rocm_mm_q4_0_r128_sk",
            (RocmMmForm::Mxfp8, 16, _, false) => "rocm_mm_mxfp8_r16",
            (RocmMmForm::Mxfp8, 16, _, true) => "rocm_mm_mxfp8_r16_sk",
            (RocmMmForm::Mxfp8, 64, _, false) => "rocm_mm_mxfp8_r64",
            (RocmMmForm::Mxfp8, 64, _, true) => "rocm_mm_mxfp8_r64_sk",
            (RocmMmForm::Mxfp8, _, _, false) => "rocm_mm_mxfp8_r128",
            (RocmMmForm::Mxfp8, _, _, true) => "rocm_mm_mxfp8_r128_sk",
        }
    }

    fn name(self, split: bool) -> &'static str {
        match (self, split) {
            (RocmMmForm::Bf16, false) => "rocm_mm_bf16",
            (RocmMmForm::Bf16, true) => "rocm_mm_bf16_sk",
            (RocmMmForm::F32, false) => "rocm_mm_f32",
            (RocmMmForm::F32, true) => "rocm_mm_f32_sk",
            (RocmMmForm::Int4, false) => "rocm_mm_int4_g32",
            (RocmMmForm::Int4, true) => "rocm_mm_int4_g32_sk",
            (RocmMmForm::Q4_0, false) => "rocm_mm_q4_0",
            (RocmMmForm::Q4_0, true) => "rocm_mm_q4_0_sk",
            (RocmMmForm::Mxfp8, false) => "rocm_mm_mxfp8",
            (RocmMmForm::Mxfp8, true) => "rocm_mm_mxfp8_sk",
        }
    }

    fn smem(self, bm: usize, bn: usize) -> usize {
        match (self, bm, bn) {
            (RocmMmForm::Bf16, 16, _) => 20 * 1024,
            (RocmMmForm::Bf16, 32, _) => 24 * 1024,
            (RocmMmForm::Bf16, 64, 64) => 16 * 1024,
            (RocmMmForm::Bf16, 64, _) => 24 * 1024,
            (RocmMmForm::Bf16, _, _) => 32 * 1024,
            (RocmMmForm::F32, _, _) => 9 * 1024,
            (RocmMmForm::Int4 | RocmMmForm::Q4_0, 16, _) => 20 * 1024,
            (RocmMmForm::Int4 | RocmMmForm::Q4_0, 32, _) => 24 * 1024,
            (_, 16, _) => 10 * 1024,
            (_, 64, _) => 12 * 1024,
            (_, _, _) => 22 * 1024,
        }
    }
}

/// RDNA 3/3.5 WMMA GEMM and multi-row BF16 GEMV kernel.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = mm_name(self.kind, self.m, self.n, self.k, self.ks > 1),
    sizes = [self.m, self.n, self.k],
    work = self.m * self.n * self.k,
    accepts = mm_accepts,
    emits = f32_only,
    needs = rocm_needs(
        mm_smem(self.kind, self.m, self.n, self.k),
        mm_threads(self.kind, self.m, self.n, self.k),
        !is_bf16_mv(self.kind, self.m, self.n, self.k) && self.kind != RocmMmForm::F32,
    ),
    order = Order::PerConfig,
    source = Source::rocm(
        mm_text(self.min_blocks, None),
        mm_entry(self.kind, self.m, self.n, self.k, self.ks > 1),
    ),
    launches = mm_launches,
    shape = Shape::grid(
        mm_grid(self.kind, self.m, self.n, self.k, self.ks),
        mm_threads(self.kind, self.m, self.n, self.k),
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
    min_blocks: Option<usize>,
}

fn is_bf16_mv(kind: RocmMmForm, m: usize, n: usize, k: usize) -> bool {
    matches!(kind, RocmMmForm::Bf16) && m <= 4 && !(m >= 4 && k >= 4096 && n >= 1024)
}

fn mm_entry(kind: RocmMmForm, m: usize, n: usize, k: usize, split: bool) -> &'static str {
    if !is_bf16_mv(kind, m, n, k) {
        let (bm, bn) = mm_tile(kind, m, n);
        return kind.entry(bm, bn, split);
    }
    match (m, split) {
        (2, false) => "rocm_mm_bf16_mv2",
        (2, true) => "rocm_mm_bf16_mv2_sk",
        (3, false) => "rocm_mm_bf16_mv3",
        (3, true) => "rocm_mm_bf16_mv3_sk",
        (_, false) => "rocm_mm_bf16_mv4",
        (_, true) => "rocm_mm_bf16_mv4_sk",
    }
}

fn mm_name(kind: RocmMmForm, m: usize, n: usize, k: usize, split: bool) -> &'static str {
    match (is_bf16_mv(kind, m, n, k), split) {
        (true, false) => "rocm_mm_bf16_mv",
        (true, true) => "rocm_mm_bf16_mv_sk",
        (false, _) => kind.name(split),
    }
}

fn mm_smem(kind: RocmMmForm, m: usize, n: usize, k: usize) -> usize {
    if is_bf16_mv(kind, m, n, k) {
        0
    } else {
        let (bm, bn) = mm_tile(kind, m, n);
        kind.smem(bm, bn)
    }
}

fn mm_tile(kind: RocmMmForm, m: usize, n: usize) -> (usize, usize) {
    if kind == RocmMmForm::F32 {
        (32, 32)
    } else if m <= 16 {
        (16, 64)
    } else if matches!(kind, RocmMmForm::Bf16 | RocmMmForm::Int4 | RocmMmForm::Q4_0) && m <= 32 {
        (32, 64)
    } else if matches!(kind, RocmMmForm::Bf16) {
        if m >= 1536 && n >= 3072 {
            (128, 128)
        } else if m > 64 && n >= 128 && m.div_ceil(64) * n.div_ceil(128) >= 32 {
            (64, 128)
        } else {
            (64, 64)
        }
    } else if !matches!(kind, RocmMmForm::Mxfp8)
        && m >= 128
        && n >= 128
        && m.div_ceil(128) * n.div_ceil(128) >= 32
    {
        (128, 128)
    } else {
        (64, 64)
    }
}

fn mm_bk(kind: RocmMmForm, bm: usize) -> usize {
    if matches!(kind, RocmMmForm::Bf16 | RocmMmForm::Int4 | RocmMmForm::Q4_0) && bm <= 32 {
        128
    } else if matches!(kind, RocmMmForm::Bf16) {
        64
    } else {
        32
    }
}

fn mm_threads(kind: RocmMmForm, m: usize, n: usize, k: usize) -> usize {
    if is_bf16_mv(kind, m, n, k) {
        64
    } else if mm_tile(kind, m, n).1 == 128 {
        THREADS
    } else {
        MM_THREADS
    }
}

const MV_BN: usize = 4;

fn mv_cols(n: usize) -> usize {
    if n > 8192 { MV_BN * 4 } else { MV_BN }
}

fn mm_grid(kind: RocmMmForm, m: usize, n: usize, k: usize, ks: usize) -> (usize, usize) {
    if is_bf16_mv(kind, m, n, k) {
        return (n.div_ceil(mv_cols(n)) * ks, 1);
    }
    let (bm, bn) = mm_tile(kind, m, n);
    (n.div_ceil(bn) * ks, m.div_ceil(bm))
}

fn mm_accepts(k: &RocmMm, input: usize, form: &dyn Stored) -> bool {
    if k.ks == 1 && input >= 2 {
        return epi_accepts(k.mode, input, 2, rocm_o_bf16(k.mode), form);
    }
    weight_x_accepts(input, false, k.form, form)
}

fn mm_load(k: &RocmMm, _: usize) -> Option<Load> {
    let (across, down) = mm_grid(k.kind, k.m, k.n, k.k, k.ks);
    let threads = mm_threads(k.kind, k.m, k.n, k.k);
    let mut reads = vec![k.form.bytes(k.n * k.k) as f64, (4 * k.m * k.k) as f64];
    if k.ks == 1 {
        push_epi_reads(&mut reads, k.mode, rocm_o_bf16(k.mode), k.m, k.n);
    }
    let step_k = if is_bf16_mv(k.kind, k.m, k.n, k.k) {
        256
    } else {
        mm_bk(k.kind, mm_tile(k.kind, k.m, k.n).0)
    };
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
    min_blocks: Option<usize>,
    red_min_blocks: Option<usize>,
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
            min_blocks: self.min_blocks,
        };
        mm_draft(
            mm,
            [self.m, self.n],
            [self.x, self.w],
            self.ks,
            mode,
            [other, bias2],
            RocmSource(Some(mm_text(None, self.red_min_blocks))),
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
    if is_bf16_mv(kind, m, n, k) {
        return rocm_mv_ks(n, k);
    }
    let (bm, bn) = mm_tile(kind, m, n);
    let bk = mm_bk(kind, bm);
    let chunks = k.div_ceil(bk);
    let base = n.div_ceil(bn) * m.div_ceil(bm);
    if bk == 128 {
        let (cap, want) = if matches!(kind, RocmMmForm::Int4 | RocmMmForm::Q4_0) {
            if chunks < 8 || base >= 128 {
                return 1;
            }
            (4, 160usize)
        } else if base < 16 && chunks >= 8 {
            (8, 48)
        } else if m <= 8 && base < 64 && chunks >= 32 {
            (4, 160)
        } else {
            return 1;
        };
        let cap = cap.min(chunks / 2);
        return pick_divisor(chunks, want.div_ceil(base).clamp(1, cap), cap);
    }
    let min_chunks = if bk == 64 { 16 } else { 32 };
    if chunks < min_chunks || base >= 32 {
        return 1;
    }
    let div = if bk == 64 { 2 } else { 4 };
    let cap = if base >= 16 { 4 } else { 8 }.min(chunks / div);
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
        "bf16" if (m <= 32 && k.is_multiple_of(8)) || k.is_multiple_of(16) => RocmMmForm::Bf16,
        "bf16" if m <= 32 => return Some(Err(format!("k={k} is not a multiple of 8 for bf16"))),
        "bf16" => return Some(Err(format!("k={k} is not a multiple of 16 for bf16"))),
        "f32" if k.is_multiple_of(4) => RocmMmForm::F32,
        "f32" => return Some(Err(format!("k={k} is not a multiple of 4 for f32"))),
        "int4_g32" if k.is_multiple_of(32) => RocmMmForm::Int4,
        "int4_g32" => return Some(Err(format!("k={k} is not a multiple of 32 for int4_g32"))),
        "q4_0" if k.is_multiple_of(32) => RocmMmForm::Q4_0,
        "q4_0" => return Some(Err(format!("k={k} is not a multiple of 32 for q4_0"))),
        "mxfp8" if k.is_multiple_of(32) => RocmMmForm::Mxfp8,
        "mxfp8" => return Some(Err(format!("k={k} is not a multiple of 32 for mxfp8"))),
        other => {
            return Some(Err(format!(
                "weight form {other} (supports f32, bf16, int4_g32, q4_0, mxfp8)"
            )));
        }
    };
    let ks = rocm_mm_ks(kind, m, n, k);
    let tune = Tune::at(&tree.knobs, plan_target(tree, m));
    Some(Ok(RocmSite {
        x,
        w,
        m,
        n,
        k,
        ks,
        kind,
        form,
        min_blocks: tune.waves_per_eu(),
        red_min_blocks: tune.reduce_waves_per_eu(),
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
