//! Narrow quantized and sub-warp BF16 k64 CUDA decode GEMV.

use tessera_graph::{Act, Op, Order, Stage};
use tessera_lower::form::Load as Stored;
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Draft, Kernel, Launch, Load, Needs, Ops, Shape, Source, Step, T, Term, Tree, load_key,
};

const NARROW_MAX_N: usize = 640;
const NARROW_MIN_K: usize = 1024;

mod base {
    use super::*;

    tessera_lower::kernel_base! {
        abstract {}
        concrete {
            bf16_warps: GN_BF16_WARPS = 4;
            q_warps: GN_Q_WARPS = 8;
            blk: GN_BLK = 2;
        }
    }

    pub fn check(tree: &Tree, at: T, port: &'static Port) -> Option<Result<Vec<Draft>, String>> {
        propose(tree, at, port).map(Ok)
    }

    const fn required(_: &Port) -> &'static [&'static str] {
        &["bf16_warps", "q_warps", "blk"]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum NarrowKind {
    Bf16K64,
    Mxfp8,
    Int4,
}

tessera_lower::kernel_module! {
    file = "gemv_narrow.cu",
    base = base,
    rule = "cuda_gemv_narrow",
}

macro_rules! io_entries {
    ($base:literal; $($w:literal),+) => {[
        $([
            concat!($base, "_w", $w, "_f32_f32"),
            concat!($base, "_w", $w, "_f32_bf16"),
            concat!($base, "_w", $w, "_bf16_f32"),
            concat!($base, "_w", $w, "_bf16_bf16"),
        ]),+
    ]};
}

const BF16_K64_ENTRIES: [[&str; 4]; 16] = io_entries!(
    "cuda_gemv_bf16_k64";
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16
);
const MXFP8_ENTRIES: [[&str; 4]; 16] = io_entries!(
    "cuda_gemv_mxfp8_narrow";
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16
);
const INT4_ENTRIES: [[&str; 4]; 16] = io_entries!(
    "cuda_gemv_int4_narrow";
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16
);

fn pick_entry(kind: NarrowKind, warps: usize, x_bf16: bool, y_bf16: bool) -> &'static str {
    let table = match kind {
        NarrowKind::Bf16K64 => &BF16_K64_ENTRIES,
        NarrowKind::Mxfp8 => &MXFP8_ENTRIES,
        NarrowKind::Int4 => &INT4_ENTRIES,
    };
    let io = usize::from(x_bf16) * 2 + usize::from(y_bf16);
    table[warps.clamp(1, 16) - 1][io]
}

fn rule_name(kind: NarrowKind) -> &'static str {
    match kind {
        NarrowKind::Bf16K64 => "cuda_gemv_bf16_k64",
        NarrowKind::Mxfp8 => "cuda_gemv_mxfp8_narrow",
        NarrowKind::Int4 => "cuda_gemv_int4_narrow",
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = rule_name(self.kind),
    sizes = [1, self.n, self.k],
    work = self.n * self.k,
    accepts = gn_accepts,
    emits = gn_emits,
    needs = gn_needs(self),
    order = Order::PerConfig,
    source = gn_source(self),
    launches = gn_launches,
    shape = Shape::Grid {
        across: gn_groups(self),
        down: 1,
        threads: self.warps * 32,
    },
    load = gn_load,
    load_key = load_key((
        self.n, self.k, self.mode, self.a.to_bits(), self.b.to_bits(),
        self.warps, self.kind, self.form.name(), (self.x_bf16, self.y_bf16), self.tune,
    )),
    unproven,
)]
struct NarrowGemv {
    n: usize,
    k: usize,
    mode: u32,
    a: f32,
    b: f32,
    warps: usize,
    kind: NarrowKind,
    x_bf16: bool,
    y_bf16: bool,
    form: &'static dyn Stored,
    tune: base::Tune,
}

fn gn_groups(k: &NarrowGemv) -> usize {
    match k.kind {
        NarrowKind::Bf16K64 => k.n.div_ceil(k.warps * 4),
        NarrowKind::Mxfp8 | NarrowKind::Int4 => k.n,
    }
}

fn gn_smem(k: &NarrowGemv) -> usize {
    match k.kind {
        NarrowKind::Bf16K64 => 0,
        NarrowKind::Mxfp8 | NarrowKind::Int4 => k.warps * 4,
    }
}

fn io_form_ok(bf16: bool, form: &dyn Stored) -> bool {
    form.name() == if bf16 { "bf16" } else { "f32" }
}

fn gn_accepts(k: &NarrowGemv, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => io_form_ok(k.x_bf16, form),
        1 => form.name() == k.form.name(),
        2 if k.mode >= 4 => form.name() == "f32",
        _ => false,
    }
}

fn gn_emits(k: &NarrowGemv, form: &dyn Stored) -> bool {
    io_form_ok(k.y_bf16, form)
}

fn gn_needs(k: &NarrowGemv) -> Needs {
    PORT.module.needs(gn_smem(k), k.warps * 32)
}

fn gn_source(k: &NarrowGemv) -> Source {
    let entry = pick_entry(k.kind, k.warps, k.x_bf16, k.y_bf16);
    let mut defs = Vec::new();
    match k.kind {
        NarrowKind::Bf16K64 if k.warps != 4 => defs.push(("GN_BF16_WARPS", k.warps)),
        NarrowKind::Mxfp8 | NarrowKind::Int4 if k.warps != 8 => defs.push(("GN_Q_WARPS", k.warps)),
        _ => {}
    }
    if k.x_bf16 {
        defs.push(("X_BF16", 1));
    }
    if k.y_bf16 {
        defs.push(("Y_BF16", 1));
    }
    if defs.is_empty() {
        PORT.source(k.tune, entry)
    } else {
        tessera_device::cuda_source_with(PORT.module.text(), entry, defs)
    }
}

fn gn_load(k: &NarrowGemv, _: usize) -> Option<Load> {
    let x_b = if k.x_bf16 { 16.0 } else { 32.0 };
    let (step, trip) = match k.kind {
        NarrowKind::Bf16K64 => (
            64.0,
            Ops {
                float: 8.0,
                int: 8.0,
                loads: 3.0,
                width: (x_b + 16.0) / 3.0,
                fresh: 1.0,
                ..Ops::default()
            },
        ),
        NarrowKind::Mxfp8 => (
            (k.warps * 256) as f64,
            Ops {
                float: 8.0,
                int: 10.0,
                loads: 1.0,
                width: 8.25,
                e4m3: 8.0,
                fresh: 1.0,
                ..Ops::default()
            },
        ),
        NarrowKind::Int4 => (
            (k.warps * 256) as f64,
            Ops {
                float: 8.0,
                int: 12.0,
                loads: 1.0,
                width: 4.5,
                fresh: 1.0,
                ..Ops::default()
            },
        ),
    };
    let groups = gn_groups(k);
    let group = k.warps * 32;
    let x_elem = if k.x_bf16 { 2 } else { 4 };
    let y_elem = if k.y_bf16 { 2 } else { 4 };
    let mut reads = vec![k.form.bytes(k.n * k.k) as f64, (x_elem * k.k) as f64];
    if k.mode >= 4 {
        reads.push((4 * k.n) as f64);
    }
    Some(Load {
        threads: groups * group,
        group,
        trips: (k.k as f64 / step).max(1.0),
        trip,
        reads,
        written: (y_elem * k.n) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn gn_launches(k: &NarrowGemv, step: &Step) -> Vec<Launch> {
    let other = step.read(if k.mode >= 4 { 2 } else { 0 });
    vec![Launch {
        args: vec![
            step.read(0),
            step.read(1),
            other,
            step.out(),
            Arg::count(k.n),
            Arg::count(k.k),
            Arg::value(&k.mode),
            Arg::value(&k.a),
            Arg::value(&k.b),
        ],
        shape: k.shape().expect("a grid"),
    }]
}

fn unwrap_scale(tree: &Tree, id: T) -> (T, f32) {
    let node = tree.node(id);
    if !tree.root(id)
        && let Term::Stage(Stage::Scale(s)) = node.term
    {
        return (node.args[0], s);
    }
    (id, 1.0)
}

fn match_site(tree: &Tree, at: T) -> Option<(T, u32, f32, f32, Option<T>)> {
    let node = tree.node(at);
    if node.term == Term::Stage(Stage::Mul)
        && let [a, b] = node.args[..]
    {
        for (cand, other) in [(a, b), (b, a)] {
            let ok = cand != other
                && !tree.root(cand)
                && tree.node(cand).form.name() == "f32"
                && tree.node(other).form.name() == "f32"
                && tree.node(other).shape == node.shape;
            if !ok {
                continue;
            }
            let mode = match tree.node(cand).term {
                Term::Stage(Stage::Act(Act::Sigmoid)) => 4,
                Term::Stage(Stage::Act(Act::Tanh)) => 5,
                _ => continue,
            };
            let mat = tree.node(cand).args[0];
            if mat != other
                && !tree.root(mat)
                && tree.node(mat).term == Term::Op(Op::Matmul)
                && tree.node(mat).form.name() == "f32"
            {
                return Some((mat, mode, 1.0, 1.0, Some(other)));
            }
        }
    }
    let (inner, b) = unwrap_scale(tree, at);
    let (mode, src) = match tree.node(inner).term {
        Term::Stage(Stage::Act(Act::Silu)) if b == 1.0 => (1, tree.node(inner).args[0]),
        Term::Stage(Stage::Act(Act::Sigmoid)) => (2, tree.node(inner).args[0]),
        Term::Stage(Stage::Act(Act::Tanh)) if b == 1.0 => (3, tree.node(inner).args[0]),
        Term::Op(Op::Matmul) if inner == at => return Some((inner, 0, 1.0, 1.0, None)),
        _ => return None,
    };
    if inner != at && (tree.root(inner) || tree.node(inner).form.name() != "f32") {
        return None;
    }
    let (mat, a) = unwrap_scale(tree, src);
    if mat != src && tree.node(src).form.name() != "f32" {
        return None;
    }
    if tree.root(mat)
        || tree.node(mat).term != Term::Op(Op::Matmul)
        || tree.node(mat).form.name() != "f32"
    {
        return None;
    }
    Some((mat, mode, a, b, None))
}

fn propose(tree: &Tree, at: T, port: &'static base::Port) -> Option<Vec<Draft>> {
    let y_name = tree.node(at).form.name();
    if !matches!(y_name, "f32" | "bf16") {
        return None;
    }
    let (mat, mode, a, b, other) = match_site(tree, at)?;
    let node = tree.node(mat);
    if !matches!(node.form.name(), "f32" | "bf16") {
        return None;
    }
    let (x, w) = (node.args[0], node.args[1]);
    if !tree.leaf(w) {
        return None;
    }
    let [n, k] = tree.node(w).shape[..] else {
        return None;
    };
    if tree.elements(x) != k || n == 0 || u32::try_from(n).is_err() || u32::try_from(k).is_err() {
        return None;
    }
    if let Some(o) = other
        && tree.elements(o) != n
    {
        return None;
    }
    let x_bf16 = match tree.node(x).form.name() {
        "f32" => false,
        "bf16" => true,
        _ => return None,
    };
    let wide_mx = [
        "warps",
        "narrow_max_n",
        "narrow_warps",
        "prefetch",
        "load_hint",
        "unroll",
    ]
    .iter()
    .any(|s| tree.knobs.get("fast_gemv_mxfp8", s).is_some());
    let (kind, warps) = match tree.node(w).form.name() {
        "bf16" if k.is_multiple_of(64) && !k.is_multiple_of(128) => (NarrowKind::Bf16K64, 4),
        "mxfp8"
            if k.is_multiple_of(32)
                && n <= NARROW_MAX_N
                && k >= NARROW_MIN_K
                && (!k.is_multiple_of(256) || !wide_mx) =>
        {
            (NarrowKind::Mxfp8, if n <= 16 && k >= 4096 { 16 } else { 8 })
        }
        "int4_g32"
            if k.is_multiple_of(32)
                && n <= NARROW_MAX_N
                && k >= NARROW_MIN_K
                && (!n.is_multiple_of(2)
                    || !k.is_multiple_of(256)
                    || tree.knobs.get("fast_gemv_int4_g32", "warps").is_none()) =>
        {
            (NarrowKind::Int4, if n <= 16 && k >= 4096 { 16 } else { 8 })
        }
        _ => return None,
    };
    let target = Target {
        rows: 1,
        chip: &tree.chip,
    };
    let kernel = NarrowGemv {
        n,
        k,
        mode,
        a,
        b,
        warps,
        kind,
        x_bf16,
        y_bf16: y_name == "bf16",
        form: tree.node(w).form,
        tune: port.tune(&tree.knobs, &target),
    };
    let reads = [x, w].into_iter().chain(other);
    Some(vec![Draft::new(kernel, reads, n)])
}
