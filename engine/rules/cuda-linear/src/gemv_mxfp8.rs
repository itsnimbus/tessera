//! Narrow K-split and ReLU^2-fused MXFP8 decode GEMV rules.

use crate::plain_bf16;
use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::{Act, Op, Order, Stage};
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Draft, Kernel, Launch, Load, Ops, Shape, Source, Step, T, Term, Tree, load_key,
};

const MXFP8_GEMV: &str = include_str!("mxfp8_gemv.cu");
const WARPS: usize = 8;
const SMEM_U32_PER_WARP: usize = 136;
const RELU2_SMEM: usize = (WARPS * SMEM_U32_PER_WARP) * 4;
const MODE_RELU2: u32 = 6;

tessera_device::device_module!(
    mxfp8_gemv_source,
    mxfp8_gemv_source_with = Cuda("mxfp8_gemv.kernel", MXFP8_GEMV, &[])
);

tessera_lower::knob_table! {
    kernel "fast_gemv_mxfp8_narrow" as NarrowTune;
    max_n = 512, knob 0..=2048;
    min_k = 2048, knob 256..=131072;
    min_blocks, knob 1..=16, unset;
    load_hint, knob 0..=2, unset;
}

tessera_lower::knob_table! {
    kernel "fast_gemv_mxfp8_relu2" as Relu2Tune;
    min_blocks, knob 1..=16, unset;
    load_hint, knob 0..=2, unset;
    unroll, knob 1..=8, unset;
}

fn gemv_load(
    form: &dyn Stored,
    [n, k]: [usize; 2],
    [groups, group]: [usize; 2],
    trips: f64,
    held: f64,
    group_bytes: f64,
    [x_bf16, y_bf16]: [bool; 2],
) -> Load {
    let x_elem = if x_bf16 { 2 } else { 4 };
    let y_elem = if y_bf16 { 2 } else { 4 };
    Load {
        threads: groups * group,
        group,
        trips,
        trip: Ops {
            float: 20.0,
            int: 20.0,
            loads: 1.5,
            width: 16.0,
            fresh: 1.0,
            shared: 1.0,
            held,
            e4m3: 16.0,
            ..Ops::default()
        },
        reads: vec![form.bytes(n * k) as f64, (x_elem * k) as f64],
        written: (y_elem * n) as f64,
        flight: 256.0,
        group_bytes,
    }
}

/// 1-row/CTA K-split MXFP8 decode GEMV for narrow `n`.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_gemv_mxfp8_narrow",
    sizes = [1, self.n, self.k],
    work = self.n * self.k,
    accepts = narrow_accepts,
    emits = narrow_emits,
    needs = needs(Backend::Cuda, self.smem(), self.threads()),
    order = Order::PerConfig,
    source = narrow_source(self),
    launches = narrow_launches,
    shape = Shape::Grid {
        across: self.n,
        down: 1,
        threads: self.threads(),
    },
    load = narrow_load,
    load_key = load_key((
        self.n, self.k, self.mode, self.a.to_bits(), self.b.to_bits(),
        self.min_blocks, self.load_hint, self.x_bf16, self.y_bf16, self.mid_bf16,
        self.form.name(),
    )),
    unproven,
)]
struct Mxfp8GemvNarrow {
    n: usize,
    k: usize,
    mode: u32,
    a: f32,
    b: f32,
    min_blocks: Option<u32>,
    load_hint: Option<u32>,
    x_bf16: bool,
    y_bf16: bool,
    mid_bf16: bool,
    form: &'static dyn Stored,
}

impl Mxfp8GemvNarrow {
    fn warps(self) -> usize {
        if self.k >= 8192 {
            16
        } else if self.k >= 4096 {
            8
        } else {
            4
        }
    }

    fn threads(self) -> usize {
        self.warps() * 32
    }

    fn smem(self) -> usize {
        (self.warps() * SMEM_U32_PER_WARP + self.warps()) * 4
    }

    fn entry(self) -> &'static str {
        match self.warps() {
            16 => "tessera_gemv_mxfp8_narrow16",
            8 => "tessera_gemv_mxfp8_narrow8",
            _ => "tessera_gemv_mxfp8_narrow",
        }
    }
}

fn narrow_has_other(mode: u32) -> bool {
    matches!(mode, 4 | 5)
}

fn narrow_accepts(k: &Mxfp8GemvNarrow, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => plain_bf16(form) == Some(k.x_bf16),
        1 => form.name() == k.form.name(),
        2 if narrow_has_other(k.mode) => form.name() == "f32",
        _ => false,
    }
}

fn narrow_emits(k: &Mxfp8GemvNarrow, form: &dyn Stored) -> bool {
    plain_bf16(form) == Some(k.y_bf16)
}

fn narrow_source(k: &Mxfp8GemvNarrow) -> Source {
    let mut defs = Vec::new();
    if let Some(mb) = k.min_blocks {
        let max_blk = (1536 / k.threads()).max(1);
        let blk = (mb as usize).min(max_blk);
        let key = match k.warps() {
            16 => "GEMV_MXFP8_NARROW16_BLK",
            8 => "GEMV_MXFP8_NARROW8_BLK",
            _ => "GEMV_MXFP8_NARROW_BLK",
        };
        defs.push((key, blk));
    }
    if let Some(lh) = k.load_hint {
        defs.push(("GEMV_MXFP8_NARROW_LOAD", lh as usize));
    }
    if k.x_bf16 {
        defs.push(("X_BF16", 1));
    }
    if k.y_bf16 {
        defs.push(("Y_BF16", 1));
    }
    if k.mid_bf16 {
        defs.push(("MID_BF16", 1));
    }
    if k.mode == 0 && k.k.is_multiple_of(512) {
        defs.push(("GEMV_MXFP8_PLAIN", 1));
    }
    mxfp8_gemv_source_with(k.entry(), defs)
}

fn narrow_load(k: &Mxfp8GemvNarrow, _: usize) -> Option<Load> {
    let step_k = (k.warps() * 512) as f64;
    let held = match (k.warps(), k.x_bf16) {
        (16, true) => 39.0,
        (16, false) => 48.0,
        (_, true) => 47.0,
        (_, false) => 59.0,
    };
    let mut load = gemv_load(
        k.form,
        [k.n, k.k],
        [k.n, k.threads()],
        (k.k as f64 / step_k).max(1.0),
        held,
        k.smem() as f64,
        [k.x_bf16, k.y_bf16],
    );
    if narrow_has_other(k.mode) {
        load.reads.push((4 * k.n) as f64);
    }
    Some(load)
}

fn narrow_launches(k: &Mxfp8GemvNarrow, step: &Step) -> Vec<Launch> {
    let other = step.read(if narrow_has_other(k.mode) { 2 } else { 0 });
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

/// 8-warp chunk-tiled MXFP8 decode GEMV with fused ReLU^2 epilogue.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_gemv_mxfp8_relu2",
    sizes = [1, self.n, self.k],
    work = self.n * self.k,
    accepts = relu2_accepts,
    emits = relu2_emits,
    needs = needs(Backend::Cuda, RELU2_SMEM, WARPS * 32),
    order = Order::PerConfig,
    source = relu2_source(self),
    launches = relu2_launches,
    shape = Shape::Grid {
        across: self.n.div_ceil(WARPS),
        down: 1,
        threads: WARPS * 32,
    },
    load = relu2_load,
    load_key = load_key((
        self.n, self.k, self.min_blocks, self.load_hint, self.unroll,
        self.x_bf16, self.y_bf16, self.mid_bf16, self.form.name(),
    )),
    unproven,
)]
struct Mxfp8GemvRelu2 {
    n: usize,
    k: usize,
    min_blocks: Option<u32>,
    load_hint: Option<u32>,
    unroll: Option<u32>,
    x_bf16: bool,
    y_bf16: bool,
    mid_bf16: bool,
    form: &'static dyn Stored,
}

fn relu2_accepts(k: &Mxfp8GemvRelu2, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => plain_bf16(form) == Some(k.x_bf16),
        1 => form.name() == k.form.name(),
        _ => false,
    }
}

fn relu2_emits(k: &Mxfp8GemvRelu2, form: &dyn Stored) -> bool {
    plain_bf16(form) == Some(k.y_bf16)
}

fn relu2_source(k: &Mxfp8GemvRelu2) -> Source {
    let mut defs = Vec::new();
    if let Some(mb) = k.min_blocks {
        defs.push(("GEMV_MXFP8_RELU2_BLK", mb as usize));
    }
    if let Some(lh) = k.load_hint {
        defs.push(("GEMV_MXFP8_RELU2_LOAD", lh as usize));
    }
    if let Some(u) = k.unroll {
        defs.push(("GEMV_MXFP8_RELU2_UNROLL", u as usize));
    }
    if k.x_bf16 {
        defs.push(("X_BF16", 1));
    }
    if k.y_bf16 {
        defs.push(("Y_BF16", 1));
    }
    if k.mid_bf16 {
        defs.push(("MID_BF16", 1));
    }
    if k.k.is_multiple_of(512) {
        defs.push(("GEMV_MXFP8_NO_T256", 1));
    }
    mxfp8_gemv_source_with("tessera_gemv_mxfp8_relu2", defs)
}

fn relu2_load(k: &Mxfp8GemvRelu2, _: usize) -> Option<Load> {
    let held = if k.x_bf16 { 42.0 } else { 53.0 };
    Some(gemv_load(
        k.form,
        [k.n, k.k],
        [k.n.div_ceil(WARPS), WARPS * 32],
        (k.k as f64 / 512.0).max(1.0),
        held,
        RELU2_SMEM as f64,
        [k.x_bf16, k.y_bf16],
    ))
}

fn relu2_launches(k: &Mxfp8GemvRelu2, step: &Step) -> Vec<Launch> {
    vec![Launch {
        args: vec![
            step.read(0),
            step.read(1),
            step.out(),
            Arg::count(k.n),
            Arg::count(k.k),
        ],
        shape: k.shape().expect("a grid"),
    }]
}

/// Matches `ReLU^2` over an unshared matmul, returning `(mat, mid_bf16)`.
fn match_relu2(tree: &Tree, at: T) -> Option<(T, bool)> {
    let node = tree.node(at);
    if node.term != Term::Stage(Stage::Mul) || node.args.len() != 2 || node.args[0] != node.args[1]
    {
        return None;
    }
    let relu = node.args[0];
    let rnode = tree.node(relu);
    if rnode.term != Term::Stage(Stage::Act(Act::Relu)) {
        return None;
    }
    let relu_bf16 = plain_bf16(rnode.form)?;
    let &mat = rnode.args.first()?;
    if tree.root(mat) || tree.node(mat).term != Term::Op(Op::Matmul) {
        return None;
    }
    let mat_bf16 = plain_bf16(tree.node(mat).form)?;
    Some((mat, mat_bf16 || relu_bf16))
}

/// Validates a single-row MXFP8 matmul leaf with f32/bf16 IO.
fn mxfp8_vec_site(tree: &Tree, mat: T) -> Option<(T, T, usize, usize, bool, &'static dyn Stored)> {
    let node = tree.node(mat);
    if node.term != Term::Op(Op::Matmul) {
        return None;
    }
    let (x, w) = (node.args[0], node.args[1]);
    let [n, k] = tree.node(w).shape[..] else {
        return None;
    };
    if n == 0 || !k.is_multiple_of(256) || tree.elements(x) != k || !tree.leaf(w) {
        return None;
    }
    let wform = tree.node(w).form;
    if wform.name() != "mxfp8" {
        return None;
    }
    plain_bf16(node.form)?;
    let x_bf16 = plain_bf16(tree.node(x).form)?;
    Some((x, w, n, k, x_bf16, wform))
}

fn has_gemv_knobs(tree: &Tree) -> bool {
    const KEYS: [&str; 7] = [
        "warps",
        "narrow_max_n",
        "narrow_warps",
        "prefetch",
        "load_hint",
        "unroll",
        "min_blocks",
    ];
    KEYS.iter()
        .any(|key| tree.knobs.get("fast_gemv_mxfp8", key).is_some())
}

fn match_unary_act(tree: &Tree, at: T) -> Option<(T, u32, f32, f32)> {
    let (mut cur, mut out_scale) = (at, 1.0f32);
    if let Term::Stage(Stage::Scale(s)) = tree.node(cur).term {
        let inner = tree.node(cur).args[0];
        if !tree.root(inner)
            && tree.node(inner).form.name() == "f32"
            && tree.node(inner).term == Term::Stage(Stage::Act(Act::Sigmoid))
        {
            out_scale = s;
            cur = inner;
        } else {
            return None;
        }
    }
    let (mode, mut src) = match tree.node(cur).term {
        Term::Stage(Stage::Act(Act::Silu)) if out_scale == 1.0 => (1, tree.node(cur).args[0]),
        Term::Stage(Stage::Act(Act::Sigmoid)) => (2, tree.node(cur).args[0]),
        Term::Stage(Stage::Act(Act::Tanh)) if out_scale == 1.0 => (3, tree.node(cur).args[0]),
        _ if out_scale != 1.0 => return None,
        _ => return Some((cur, 0, 1.0, 1.0)),
    };
    let mut in_scale = 1.0f32;
    if !tree.root(src)
        && tree.node(src).form.name() == "f32"
        && let Term::Stage(Stage::Scale(s)) = tree.node(src).term
    {
        in_scale = s;
        src = tree.node(src).args[0];
    }
    (!tree.root(src) && tree.node(src).form.name() == "f32")
        .then_some((src, mode, in_scale, out_scale))
}

fn match_gemv_epi(tree: &Tree, at: T) -> Option<(T, u32, f32, f32, Option<T>, bool)> {
    if let Some((mat, mid_bf16)) = match_relu2(tree, at) {
        return Some((mat, MODE_RELU2, 1.0, 1.0, None, mid_bf16));
    }
    let node = tree.node(at);
    if node.term == Term::Stage(Stage::Mul) && node.args.len() == 2 {
        let [a, b] = [node.args[0], node.args[1]];
        for (gate, side) in [(a, b), (b, a)] {
            if gate == side
                || tree.root(gate)
                || tree.node(gate).form.name() != "f32"
                || tree.node(side).form.name() != "f32"
                || tree.node(side).shape != node.shape
            {
                continue;
            }
            let mode = match &tree.node(gate).term {
                Term::Stage(Stage::Act(Act::Sigmoid)) => Some(4),
                Term::Stage(Stage::Act(Act::Tanh)) => Some(5),
                _ => None,
            };
            if let Some(m) = mode {
                let mat = tree.node(gate).args[0];
                if mat != side
                    && !tree.root(mat)
                    && tree.node(mat).form.name() == "f32"
                    && tree.node(mat).term == Term::Op(Op::Matmul)
                {
                    return Some((mat, m, 1.0, 1.0, Some(side), false));
                }
            }
        }
    }
    let (mat, mode, a, b) = match_unary_act(tree, at)?;
    Some((mat, mode, a, b, None, false))
}

fn propose_mxfp8_gemv_narrow(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let y_bf16 = plain_bf16(tree.node(at).form)?;
    if has_gemv_knobs(tree) {
        return None;
    }
    let (mat, mode, a, b, other, mid_bf16) = match_gemv_epi(tree, at)?;
    let (x, w, n, k, x_bf16, form) = mxfp8_vec_site(tree, mat)?;
    if let Some(o) = other
        && tree.elements(o) != n
    {
        return None;
    }
    let tune = NarrowTune::of(&tree.knobs);
    if tune.max_n() == 0 || n > tune.max_n() || k < tune.min_k() {
        return None;
    }
    let kernel = Mxfp8GemvNarrow {
        n,
        k,
        mode,
        a,
        b,
        min_blocks: tune.min_blocks().map(|v| v as u32),
        load_hint: tune.load_hint().map(|v| v as u32),
        x_bf16,
        y_bf16,
        mid_bf16,
        form,
    };
    let reads = [x, w].into_iter().chain(other);
    Some(vec![Draft::new(kernel, reads, n)])
}

fn propose_mxfp8_gemv_relu2(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let y_bf16 = plain_bf16(tree.node(at).form)?;
    let (mat, mid_bf16) = match_relu2(tree, at)?;
    let (x, w, n, k, x_bf16, form) = mxfp8_vec_site(tree, mat)?;
    let tune = Relu2Tune::of(&tree.knobs);
    let kernel = Mxfp8GemvRelu2 {
        n,
        k,
        min_blocks: tune.min_blocks().map(|v| v as u32),
        load_hint: tune.load_hint().map(|v| v as u32),
        unroll: tune.unroll().map(|v| v as u32),
        x_bf16,
        y_bf16,
        mid_bf16,
        form,
    };
    Some(vec![Draft::new(kernel, [x, w], n)])
}

cuda_rule!("fast_gemv_mxfp8_narrow", propose_mxfp8_gemv_narrow);
cuda_rule!("fast_gemv_mxfp8_relu2", propose_mxfp8_gemv_relu2);
