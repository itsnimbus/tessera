//! Streaming decode GEMV for BF16, F32, MXFP8 and INT4 weights.

use crate::epi::{gemv_launch, gemv_load_for};
use crate::{Backend, WARPS, cuda_rule, needs, rocm_rule, trip};
use tessera_graph::{Act, Op, Order, Stage};
use tessera_linear::gemv_epilogue;
use tessera_linear::io::{THREADS, weight_x_accepts, x_accepts};
use tessera_lower::form::Load as Stored;
use tessera_lower::{Draft, Kernel, Launch, Load, Needs, Ops, Shape, Source, Step, T, Term, Tree};

tessera_lower::knob_table! {
    kernel "fast_gemv_bf16" as Bf16Tune;
    narrow_max_n = 64, knob 1..=1024;
    narrow_min_k = 1024, knob 256..=131072;
    warps, knob 1..=32, unset;
    min_blocks, knob 1..=16, unset;
}

tessera_lower::knob_table! {
    kernel "fast_gemv_mxfp8" as Mxfp8Tune;
    min_blocks, knob 1..=16, unset;
    warps = WARPS, knob 1..=16;
    narrow_max_n = 0, knob 0..=4096;
    narrow_warps = 4, knob 1..=16;
    prefetch, knob 0..=1, unset;
    load_hint, knob 0..=2, unset;
    unroll, knob 1..=8, unset;
}

tessera_lower::knob_table! {
    kernel "fast_gemv_int4_g32" as Int4Tune;
    min_blocks, knob 1..=16, unset;
    warps = WARPS, knob 1..=16;
}

tessera_lower::knob_table! {
    kernel "fast_gemv_f32" as F32Tune;
    warps, knob 1..=32, dynamic;
    min_blocks, knob 1..=16, unset;
}

const GEMV: &str = include_str!("gemv.cu");
const ROCM_GEMV: &str = include_str!("rocm.cu");

tessera_device::device_module!(pub(crate) gemv_text, gemv_source_with = Cuda("gemv.kernel", GEMV, crate::LOCAL));
tessera_device::device_module!(pub rocm_gemv_source = Rocm("rocm_gemv.kernel", ROCM_GEMV, crate::LOCAL));

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum GemvKind {
    Bf16,
    /// RDNA 3/3.5 only: two rows per 256-thread group.
    Bf16R4,
    /// RDNA 3/3.5 only: two rows per group.
    Bf16R2,
    Bf16Narrow,
    /// RDNA 3/3.5 only: one 128-thread group per row.
    Bf16Narrow4,
    /// RDNA 3/3.5 only: four rows per 128-thread group.
    F32,
    /// RDNA 3/3.5 only: one 256-thread group per row.
    F32Narrow,
    Mxfp8,
    Int4,
    /// RDNA 3/3.5 only: GGUF Q4_0 blocks.
    Q4_0,
}

impl GemvKind {
    fn is_bf16(self) -> bool {
        !matches!(
            self,
            GemvKind::Mxfp8 | GemvKind::Int4 | GemvKind::Q4_0 | GemvKind::F32 | GemvKind::F32Narrow
        )
    }
}

/// One backend's kernel for a GEMV kind.
struct Spec {
    entry: &'static str,
    name: &'static str,
    smem: usize,
    groups: usize,
    /// One lane's trip: 8 bf16 weights, or a staged chunk.
    trip: Ops,
}

fn rocm_trip(float: f64, int: f64, shared: f64, e4m3: f64) -> Ops {
    Ops {
        float,
        int,
        shared,
        e4m3,
        loads: 1.0,
        width: 16.0,
        fresh: 1.0,
        ..Ops::default()
    }
}

macro_rules! warp_entries {
    ($base:literal; $($w:literal),+) => {[
        $([
            concat!($base, "_w", $w, "_f32_f32"),
            concat!($base, "_w", $w, "_f32_bf16"),
            concat!($base, "_w", $w, "_bf16_f32"),
            concat!($base, "_w", $w, "_bf16_bf16"),
        ]),+
    ]};
}

const MXFP8_ENTRIES: [[&str; 4]; 16] = warp_entries!(
    "tessera_gemv_mxfp8";
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16
);

const INT4_ENTRIES: [[&str; 4]; 16] = warp_entries!(
    "tessera_gemv_int4";
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16
);

const INT4_K256_ENTRIES: [[&str; 4]; 16] = warp_entries!(
    "tessera_gemv_int4_k256";
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16
);

fn warped_entry(
    base: &'static str,
    table: &[[&'static str; 4]; 16],
    warps: usize,
    x_bf16: bool,
    y_bf16: bool,
) -> &'static str {
    if warps == WARPS || !(1..=16).contains(&warps) {
        return base;
    }
    let io = usize::from(x_bf16) * 2 + usize::from(y_bf16);
    table[warps - 1][io]
}

fn int4_entry(k: usize, warps: usize, x_bf16: bool, y_bf16: bool) -> &'static str {
    if k.is_multiple_of(1024) {
        return warped_entry("tessera_gemv_int4", &INT4_ENTRIES, warps, x_bf16, y_bf16);
    }
    let io = usize::from(x_bf16) * 2 + usize::from(y_bf16);
    INT4_K256_ENTRIES[warps.clamp(1, 16) - 1][io]
}

fn spec(
    rocm: bool,
    kind: GemvKind,
    n: usize,
    k: usize,
    warps: usize,
    x_bf16: bool,
    y_bf16: bool,
) -> Spec {
    use GemvKind::*;
    let (entry, name, smem, groups, trip) = match (rocm, kind) {
        (false, Bf16 | Bf16R4 | Bf16R2) => (
            "tessera_gemv_bf16",
            "fast_gemv_bf16",
            0,
            n.div_ceil(warps),
            trip(8, 8, 3, 48),
        ),
        (false, Bf16Narrow | Bf16Narrow4) => (
            "tessera_gemv_bf16_narrow",
            "fast_gemv_bf16",
            warps * 4,
            n,
            trip(8, 8, 3, 48),
        ),
        (false, F32 | F32Narrow) => (
            "tessera_gemv_f32_narrow",
            "fast_gemv_f32",
            warps * 4,
            n,
            trip(4, 4, 2, 32),
        ),
        (false, Mxfp8) => (
            warped_entry("tessera_gemv_mxfp8", &MXFP8_ENTRIES, warps, x_bf16, y_bf16),
            "fast_gemv_mxfp8",
            512 * 4 + warps * 268 * 4,
            n.div_ceil(warps),
            Ops {
                shared: 24.0,
                e4m3: 32.0,
                ..trip(40, 48, 3, 48)
            },
        ),
        (false, Int4) => (
            int4_entry(k, warps, x_bf16, y_bf16),
            "fast_gemv_int4_g32",
            1024 * 4 + warps * 296 * 4,
            (n / 2).div_ceil(warps),
            Ops {
                shared: 40.0,
                ..trip(80, 160, 3, 48)
            },
        ),
        (true, Bf16 | Bf16R4 | Bf16R2) => {
            let (entry, rows, smem) = match kind {
                Bf16R4 => ("rocm_gemv_bf16_r4", 2, 8 * 4),
                Bf16R2 => ("rocm_gemv_bf16_r2", 2, 0),
                _ => ("rocm_gemv_bf16", 16, 0),
            };
            let trip = rocm_trip(8.0, 4.0, 0.0, 0.0);
            (entry, "rocm_gemv_bf16", smem, n.div_ceil(rows), trip)
        }
        (true, Bf16Narrow) => (
            "rocm_gemv_bf16_narrow",
            "rocm_gemv_bf16",
            WARPS * 4,
            n,
            rocm_trip(8.0, 4.0, 0.0, 0.0),
        ),
        (true, Bf16Narrow4) => (
            "rocm_gemv_bf16_narrow4",
            "rocm_gemv_bf16",
            4 * 4,
            n,
            rocm_trip(8.0, 4.0, 0.0, 0.0),
        ),
        (true, F32 | F32Narrow) => {
            let (entry, smem, groups) = match kind {
                F32Narrow => ("rocm_gemv_f32_narrow", WARPS * 4, n),
                _ => ("rocm_gemv_f32", 0, n.div_ceil(4)),
            };
            let trip = rocm_trip(4.0, 0.0, 0.0, 0.0);
            (entry, "rocm_gemv_f32", smem, groups, trip)
        }
        (_, Int4 | Q4_0) => (
            if kind == Q4_0 {
                "rocm_gemv_q4_0"
            } else {
                "rocm_gemv_int4"
            },
            if kind == Q4_0 {
                "rocm_gemv_q4_0"
            } else {
                "rocm_gemv_int4_g32"
            },
            2 * 144 * 4,
            n.div_ceil(16),
            rocm_trip(32.0, 32.0, 16.0, 0.0),
        ),
        (true, Mxfp8) => (
            "rocm_gemv_mxfp8",
            "rocm_gemv_mxfp8",
            (2 * 264 + 256) * 4,
            n.div_ceil(16),
            rocm_trip(32.0, 16.0, 16.0, 32.0),
        ),
    };
    Spec {
        entry,
        name,
        smem,
        groups,
        trip,
    }
}

fn blk_def(kind: GemvKind) -> &'static str {
    match kind {
        GemvKind::Mxfp8 => "GEMV_MXFP8_BLK",
        GemvKind::Int4 => "GEMV_INT4_BLK",
        GemvKind::F32 | GemvKind::F32Narrow => "GEMV_F32_BLK",
        _ => "GEMV_BF16_BLK",
    }
}

/// Streaming decode GEMV for BF16, MXFP8, and INT4_G32 weights.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.spec().name,
    sizes = [1, self.n, self.k],
    work = self.n * self.k,
    accepts = gemv_accepts,
    emits = gemv_emits,
    needs = gemv_needs(self),
    order = Order::PerConfig,
    source = gemv_source(self),
    launches = gemv_launches,
    shape = Shape::Grid {
        across: self.spec().groups,
        down: 1,
        threads: self.warps * 32,
    },
    load = gemv_load,
    load_key = tessera_lower::load_key((
        self.n, self.k, self.mode, self.a.to_bits(), self.b.to_bits(),
        self.warps, self.custom_warps, self.min_blocks, self.kind, self.form.name(),
        (self.x_bf16, self.y_bf16, self.rocm, self.prefetch, self.load_hint, self.unroll, self.rms_eps.map(f32::to_bits)),
    )),
    unproven,
)]
struct FastGemv {
    n: usize,
    k: usize,
    mode: u32,
    a: f32,
    b: f32,
    warps: usize,
    custom_warps: bool,
    min_blocks: Option<u32>,
    prefetch: Option<u32>,
    load_hint: Option<u32>,
    unroll: Option<u32>,
    kind: GemvKind,
    rms_eps: Option<f32>,
    x_bf16: bool,
    y_bf16: bool,
    rocm: bool,
    form: &'static dyn Stored,
}

impl FastGemv {
    fn spec(&self) -> Spec {
        spec(
            self.rocm,
            self.kind,
            self.n,
            self.k,
            self.warps,
            self.x_bf16,
            self.y_bf16,
        )
    }
}

/// Whether the GEMV mode reads one value per output.
fn gemv_has_other(k: &FastGemv) -> bool {
    k.mode >= 4
}

fn gemv_accepts(k: &FastGemv, input: usize, form: &dyn Stored) -> bool {
    if gemv_has_other(k) && input == 2 {
        return form.name() == "f32";
    }
    weight_x_accepts(input, k.x_bf16, k.form, form)
}

fn gemv_emits(k: &FastGemv, form: &dyn Stored) -> bool {
    x_accepts(k.y_bf16, form)
}

fn gemv_needs(k: &FastGemv) -> Needs {
    let backend = if k.rocm { Backend::Rocm } else { Backend::Cuda };
    needs(
        backend,
        k.spec().smem + usize::from(k.rms_eps.is_some()) * k.warps * 4,
        k.warps * 32,
    )
}

fn gemv_source(k: &FastGemv) -> Source {
    let entry = k.spec().entry;
    if k.rocm {
        return Source::rocm(rocm_gemv_source(), entry);
    }
    let mut defs = Vec::new();
    if k.custom_warps {
        let def = match k.kind {
            GemvKind::Mxfp8 => "GEMV_MXFP8_WARPS",
            GemvKind::Int4 => "GEMV_INT4_WARPS",
            GemvKind::F32 | GemvKind::F32Narrow => "GEMV_F32_WARPS",
            _ => "GEMV_BF16_WARPS",
        };
        defs.push((def, k.warps));
    }
    if let Some(mb) = k.min_blocks {
        defs.push((blk_def(k.kind), mb as usize));
    }
    if let Some(p) = k.prefetch {
        defs.push(("GEMV_MXFP8_PREFETCH", p as usize));
    }
    if let Some(lh) = k.load_hint {
        defs.push(("GEMV_MXFP8_LOAD", lh as usize));
    }
    if let Some(u) = k.unroll {
        defs.push(("GEMV_MXFP8_UNROLL", u as usize));
    }
    if k.kind == GemvKind::Int4 && !k.k.is_multiple_of(1024) {
        defs.push(("GEMV_INT4_K256", 1));
    }
    if k.x_bf16 {
        defs.push(("X_BF16", 1));
    }
    if k.y_bf16 {
        defs.push(("Y_BF16", 1));
    }
    if let Some(eps) = k.rms_eps {
        defs.push(("RMS_EPS_BITS", eps.to_bits() as usize));
    }
    gemv_source_with(entry, defs)
}

fn gemv_load(k: &FastGemv, _: usize) -> Option<Load> {
    let step = match k.kind {
        GemvKind::Bf16 | GemvKind::Bf16R2 => 256.0,
        GemvKind::Bf16Narrow | GemvKind::Bf16Narrow4 => (k.warps * 256) as f64,
        GemvKind::Bf16R4 => 2048.0,
        GemvKind::F32 => 128.0,
        GemvKind::F32Narrow => (k.warps * 128) as f64,
        GemvKind::Mxfp8 | GemvKind::Int4 | GemvKind::Q4_0 => 1024.0,
    };
    let trips = k.k as f64 / step;
    let spec = k.spec();
    let mut load = gemv_load_for(
        k.form,
        [k.n, k.k],
        [spec.groups, k.warps * 32],
        trips.max(1.0),
        spec.trip,
        [if k.x_bf16 { 2 } else { 4 }, if k.y_bf16 { 2 } else { 4 }],
    )?;
    if gemv_has_other(k) {
        load.reads.push((4 * k.n) as f64);
    }
    Some(load)
}

fn gemv_launches(k: &FastGemv, step: &Step) -> Vec<Launch> {
    let act = (!k.rocm || k.kind != GemvKind::Mxfp8).then_some((k.mode, k.a, k.b));
    let mut launches = gemv_launch(k.shape().expect("a grid"), k.n, k.k, act, step);
    if act.is_some() {
        let other = step.read(if gemv_has_other(k) { 2 } else { 0 });
        launches[0].args.insert(2, other);
    }
    launches
}

/// Peels unshared `Stage::Rms` over last dim `k`.
pub(crate) fn peel_rms(tree: &Tree, raw_x: T, k: usize) -> Option<(T, f32)> {
    let x_node = tree.node(raw_x);
    if tree.root(raw_x) {
        return None;
    }
    let Term::Stage(Stage::Rms { eps }) = &x_node.term else {
        return None;
    };
    if *eps < 0.0 {
        return None;
    }
    let &x_in = x_node.args.first()?;
    let in_node = tree.node(x_in);
    (matches!(in_node.form.name(), "f32" | "bf16") && in_node.shape.last() == Some(&k))
        .then_some((x_in, *eps))
}

type GemvPick = (GemvKind, T, bool, Option<f32>);

/// CUDA kind, peeled input, bf16 flag, and RMS eps.
fn cuda_kind(
    tree: &Tree,
    mat: T,
    n: usize,
    k: usize,
    _mode: u32,
) -> Option<Result<GemvPick, String>> {
    let node = tree.node(mat);
    let (raw_x, w) = (node.args[0], node.args[1]);
    let narrow_max_n = tree
        .knobs
        .get("fast_gemv_bf16", "narrow_max_n")
        .unwrap_or(64);
    let (x, rms_eps) = if tree.node(w).form.name() == "f32"
        && k.is_multiple_of(4)
        && n <= narrow_max_n
        && k >= 256
    {
        peel_rms(tree, raw_x, k).map_or((raw_x, None), |(xi, eps)| (xi, Some(eps)))
    } else {
        (raw_x, None)
    };
    if !matches!(node.form.name(), "f32" | "bf16") {
        return Some(Err(format!(
            "output form {} (requires f32 or bf16)",
            node.form.name()
        )));
    }
    if !tree.leaf(w) {
        return Some(Err("weight is not a direct leaf".into()));
    }
    let x_name = tree.node(x).form.name();
    let x_bf16 = match x_name {
        "f32" => false,
        "bf16" => true,
        _ => return Some(Err(format!("input form {x_name} (requires f32 or bf16)"))),
    };
    let bf16_tune = Bf16Tune::of(&tree.knobs);
    let narrow_max_n = bf16_tune.narrow_max_n();
    let narrow_min_k = bf16_tune.narrow_min_k();
    let kind = match tree.node(w).form.name() {
        "bf16" if k.is_multiple_of(8) && n <= narrow_max_n && k >= narrow_min_k => {
            GemvKind::Bf16Narrow
        }
        "bf16" if k.is_multiple_of(256) => GemvKind::Bf16,
        // A part trip leaves warp lanes idle: lanes is faster.
        "bf16" if k.is_multiple_of(8) => return None,
        "bf16" => return Some(Err(format!("k={k} is not a multiple of 8 for bf16"))),
        "mxfp8" if k.is_multiple_of(256) => GemvKind::Mxfp8,
        "mxfp8" => return Some(Err(format!("k={k} is not a multiple of 256 for mxfp8"))),
        "int4_g32" if k.is_multiple_of(256) && n.is_multiple_of(2) => GemvKind::Int4,
        "int4_g32" if !k.is_multiple_of(256) => {
            return Some(Err(format!("k={k} is not a multiple of 256 for int4_g32")));
        }
        "int4_g32" => return Some(Err(format!("n={n} is not even for int4_g32"))),
        "f32" if k.is_multiple_of(4) && n <= narrow_max_n && k >= 256 => GemvKind::F32Narrow,
        "f32" if n <= 128 => return None,
        other => {
            return Some(Err(format!(
                "weight form {other} (supports bf16, mxfp8, int4_g32)"
            )));
        }
    };
    Some(Ok((kind, x, x_bf16, rms_eps)))
}

/// The RDNA 3/3.5 kind, or why none fits.
fn rocm_kind(
    tree: &Tree,
    mat: T,
    n: usize,
    k: usize,
    mode: u32,
) -> Option<Result<(GemvKind, bool), String>> {
    let node = tree.node(mat);
    let (x, w) = (node.args[0], node.args[1]);
    if node.form.name() != "f32" || tree.node(x).form.name() != "f32" || !tree.leaf(w) {
        return Some(Err("rocm_gemv requires f32 io and leaf weight".into()));
    }
    let kind = match tree.node(w).form.name() {
        "bf16" if k.is_multiple_of(8) && n <= 128 && k >= 1024 => GemvKind::Bf16Narrow,
        "bf16" if k.is_multiple_of(8) && n <= 512 && k >= 1024 => GemvKind::Bf16Narrow4,
        "bf16" if k.is_multiple_of(8) && k >= 1024 && n <= 4096 => GemvKind::Bf16R4,
        "bf16" if k.is_multiple_of(8) && k >= 256 && n <= 2048 => GemvKind::Bf16R2,
        "bf16" if k.is_multiple_of(8) => GemvKind::Bf16,
        "bf16" => return Some(Err(format!("k={k} is not a multiple of 8 for bf16"))),
        "f32" if k.is_multiple_of(4) && n <= 128 && k >= 256 => GemvKind::F32Narrow,
        "f32" if k.is_multiple_of(4) => GemvKind::F32,
        "f32" => return Some(Err(format!("k={k} is not a multiple of 4 for f32"))),
        "int4_g32" if k.is_multiple_of(32) => GemvKind::Int4,
        "int4_g32" => return Some(Err(format!("k={k} is not a multiple of 32 for int4_g32"))),
        "q4_0" if k.is_multiple_of(32) => GemvKind::Q4_0,
        "q4_0" => return Some(Err(format!("k={k} is not a multiple of 32 for q4_0"))),
        "mxfp8" if mode == 0 && k.is_multiple_of(32) => GemvKind::Mxfp8,
        "mxfp8" if mode != 0 => return None,
        "mxfp8" => return Some(Err(format!("k={k} is not a multiple of 32 for mxfp8"))),
        other => {
            return Some(Err(format!(
                "weight form {other} (supports f32, bf16, int4_g32, q4_0, mxfp8)"
            )));
        }
    };
    Some(Ok((kind, false)))
}

/// Matmul, mode, scales, and the optional other operand.
type GemvSite = (T, u32, f32, f32, Option<T>);

fn check_gemv(
    tree: &Tree,
    (mat, mode, a, b, other): GemvSite,
    y_bf16: bool,
    rocm: bool,
) -> Option<Result<Vec<Draft>, String>> {
    let node = tree.node(mat);
    if node.term != Term::Op(Op::Matmul) {
        return None;
    }
    let (x, w) = (node.args[0], node.args[1]);
    let [n, k] = tree.node(w).shape[..] else {
        return None;
    };
    if tree.elements(x) != k || n == 0 {
        return None;
    }
    if let Some(o) = other
        && tree.elements(o) != n
    {
        return None;
    }
    let picked = if rocm {
        rocm_kind(tree, mat, n, k, mode).map(|r| r.map(|(k, b)| (k, x, b, None)))
    } else {
        cuda_kind(tree, mat, n, k, mode)
    };
    let (kind, x, x_bf16, rms_eps) = match picked? {
        Ok(v) => v,
        Err(e) => return Some(Err(e)),
    };
    let bf16 = kind.is_bf16();
    let u = |v: Option<usize>| v.map(|x| x as u32);
    let (mut prefetch, mut load_hint, mut unroll) = (None, None, None);
    let (warps, custom_warps, min_blocks) = if rocm {
        let threads = match kind {
            GemvKind::Bf16Narrow | GemvKind::Bf16R4 | GemvKind::F32Narrow => THREADS,
            GemvKind::Bf16Narrow4 | GemvKind::F32 => 128,
            _ => 64,
        };
        (threads / 32, false, None)
    } else if kind == GemvKind::Mxfp8 {
        let t = Mxfp8Tune::of(&tree.knobs);
        let w = if t.narrow_max_n() > 0 && n <= t.narrow_max_n() {
            t.narrow_warps()
        } else {
            t.warps()
        };
        (prefetch, load_hint, unroll) = (u(t.prefetch()), u(t.load_hint()), u(t.unroll()));
        (w, w != WARPS, u(t.min_blocks()))
    } else if kind == GemvKind::Int4 {
        let t = Int4Tune::of(&tree.knobs);
        let w = t.warps();
        (w, w != WARPS, u(t.min_blocks()))
    } else if matches!(kind, GemvKind::F32 | GemvKind::F32Narrow) {
        let t = F32Tune::of(&tree.knobs);
        let w = t.warps(|| if n <= 16 && k >= 4096 { 16 } else { WARPS });
        (w, w != WARPS, u(t.min_blocks()))
    } else {
        let t = Bf16Tune::of(&tree.knobs);
        let (w, custom) = match t.warps() {
            Some(w) if bf16 => (w, true),
            _ => (WARPS, false),
        };
        (w, custom, u(t.min_blocks()))
    };
    let kernel = FastGemv {
        n,
        k,
        mode,
        a,
        b,
        warps,
        custom_warps,
        min_blocks,
        prefetch,
        load_hint,
        unroll,
        kind,
        rms_eps,
        x_bf16,
        y_bf16,
        rocm,
        form: tree.node(w).form,
    };
    let reads = [x, w].into_iter().chain(other);
    Some(Ok(vec![Draft::new(kernel, reads, n)]))
}

fn propose_with(tree: &Tree, at: T, rocm: bool) -> Option<Vec<Draft>> {
    let y_name = tree.node(at).form.name();
    if !matches!(y_name, "f32" | "bf16") || (rocm && y_name != "f32") {
        return None;
    }
    let site = gemv_epi(tree, at)?;
    check_gemv(tree, site, y_name == "bf16", rocm)?.ok()
}

/// Shared epilogues, `tanh`, and gated `sigmoid` or `tanh`.
fn gemv_epi(tree: &Tree, at: T) -> Option<GemvSite> {
    let node = tree.node(at);
    if node.term == Term::Stage(Stage::Mul)
        && let Some(&b) = node.args.get(1)
    {
        let a = node.args[0];
        for (cand, other) in [(a, b), (b, a)] {
            if cand == other || tree.root(cand) || tree.node(other).form.name() != "f32" {
                continue;
            }
            if tree.node(other).shape != node.shape {
                continue;
            }
            let cnode = tree.node(cand);
            let mode = match cnode.term {
                Term::Stage(Stage::Act(Act::Sigmoid)) => 4,
                Term::Stage(Stage::Act(Act::Tanh)) => 5,
                _ => continue,
            };
            let mat = cnode.args[0];
            if mat != other && !tree.root(mat) && tree.node(mat).term == Term::Op(Op::Matmul) {
                return Some((mat, mode, 1.0, 1.0, Some(other)));
            }
        }
    }
    if node.term == Term::Stage(Stage::Act(Act::Tanh)) {
        let mat = node.args[0];
        if !tree.root(mat) {
            return Some((mat, 3, 1.0, 1.0, None));
        }
    }
    let (mat, mode, a, b) = gemv_epilogue(tree, at)?;
    Some((mat, mode, a, b, None))
}

fn why_with(tree: &Tree, at: T, rocm: bool) -> Option<String> {
    let y_bf16 = !rocm && tree.node(at).form.name() == "bf16";
    check_gemv(tree, (at, 0, 1.0, 1.0, None), y_bf16, rocm)?.err()
}

fn propose_gemv(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose_with(tree, at, false)
}

fn why_gemv(tree: &Tree, at: T) -> Option<String> {
    why_with(tree, at, false)
}

fn propose_rocm(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose_with(tree, at, true)
}

fn why_rocm(tree: &Tree, at: T) -> Option<String> {
    why_with(tree, at, true)
}

cuda_rule!("fast_gemv", propose_gemv, why = why_gemv);
rocm_rule!("rocm_gemv", propose_rocm, why = why_rocm);
