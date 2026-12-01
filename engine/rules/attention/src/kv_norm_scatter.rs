//! Fused per-head norm into kept KV cache scatter.

use tessera_codegen::kept::{self, Layout};
use tessera_codegen::prelude::*;
use tessera_graph::{DType, Op, Order, Stage, View};
use tessera_lower::form::{Load as Stored, plain, writable};
use tessera_lower::{Arg, Draft, Kernel, Launch, Load, Needs, Shape, Source, Step, T, Term, Tree};

const WIDE: u32 = 4;
tessera_lower::knob!("kv_norm_scatter", "vec", 1, 4);

/// Normalizes each head row and writes into kept cache.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn kv_norm_scatter<const WIDE: u32, const CACHED: bool>(
    #[form(x_form)] x: Buf<Dyn>,
    slots: Buf<U32>,
    positions: Buf<U32>,
    #[form(out_form)] mut out: BufMut<Dyn>,
    head_rows: u32,
    heads: u32,
    head_width: u32,
    total_width: u32,
    threshold: f32,
    eps: f32,
    #[build] lanes: u32,
    #[build] is_clip: bool,
    #[build] x_form: &'static dyn Stored,
    #[build] out_form: &'static dyn Stored,
) {
    let hr = gid() / lanes;
    if hr >= head_rows {
        return;
    }
    let tok = hr / heads;
    let h = hr % heads;
    let in_at = hr as u64 * head_width as u64;
    let out_at = kept_row(slots[tok as u64], positions[tok as u64]) as u64 * total_width as u64
        + h as u64 * head_width as u64;
    let col = lane() * WIDE;

    let mut v = F32x4::new(0.0, 0.0, 0.0, 0.0);
    let mut acc = 0.0f32;
    if WIDE == 1 {
        for i in (col..head_width).by(lanes) {
            let item = x[in_at + i as u64];
            acc += item * item;
        }
    }
    if CACHED {
        if col < head_width {
            let loaded = x.load4(in_at + col as u64);
            v = F32x4::new(loaded.x, loaded.y, loaded.z, loaded.w);
        }
        acc = (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
    }
    if !CACHED && WIDE != 1 {
        for i in (col..head_width).by(lanes * WIDE) {
            let s = x.load4(in_at + i as u64);
            acc += (s.x * s.x + s.y * s.y) + (s.z * s.z + s.w * s.w);
        }
    }
    acc = sum32(acc);
    let mut by = 1.0f32;
    if is_clip {
        if acc > 0.0 {
            let clipped = threshold / (1.0 / rsqrt(acc) + eps);
            if clipped < 1.0 {
                by = clipped;
            }
        }
    } else {
        by = rsqrt(acc / head_width as f32 + eps);
    }
    if WIDE == 1 {
        for i in (col..head_width).by(lanes) {
            out[out_at + i as u64] = x[in_at + i as u64] * by;
        }
    }
    if CACHED {
        if col < head_width {
            out.store4(
                out_at + col as u64,
                F32x4::new(v.x * by, v.y * by, v.z * by, v.w * by),
            );
        }
    }
    if !CACHED && WIDE != 1 {
        for i in (col..head_width).by(lanes * WIDE) {
            let s = x.load4(in_at + i as u64);
            out.store4(
                out_at + i as u64,
                F32x4::new(s.x * by, s.y * by, s.z * by, s.w * by),
            );
        }
    }
}

/// Fused per-head `L2Clip` or `Rms` + kept-cache scatter in one launch.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.is_clip { "l2_clip_scatter" } else { "rms_scatter" },
    order = Order::PerConfig,
    sizes = [self.tok_rows, self.heads, self.head_width],
    work = self.tok_rows * self.total_width,
    needs = Needs::lanes(self.lanes),
    accepts = if input == 0 { form.name() == self.x_form.name() } else { !form.narrow() },
    emits = form.name() == self.out_form.name(),
    source = norm_scatter_source,
    launches = norm_scatter_launches,
    load = Some(norm_scatter_load(self)),
    load_key = self.cost_key(),
    unproven,
)]
pub(crate) struct KvNormScatter {
    pub lanes: usize,
    vec: u32,
    pub tok_rows: usize,
    pub heads: usize,
    pub head_width: usize,
    pub total_width: usize,
    pub slots: usize,
    pub context: usize,
    pub is_clip: bool,
    pub threshold: f32,
    pub eps: f32,
    pub kept: &'static dyn Layout,
    pub sparse: bool,
    pub x_form: &'static dyn Stored,
    pub out_form: &'static dyn Stored,
}

impl KvNormScatter {
    fn cost_key(&self) -> u64 {
        let base = tessera_lower::load_key((
            self.tok_rows,
            self.heads,
            self.head_width,
            self.is_clip,
            self.kept.name(),
            self.x_form.name(),
            self.out_form.name(),
        ));
        if self.vec == WIDE {
            base
        } else {
            tessera_lower::load_key((base, self.vec))
        }
    }

    fn cached(&self) -> bool {
        self.vec == WIDE && self.head_width <= self.lanes * WIDE as usize
    }

    fn head_rows(&self) -> usize {
        self.tok_rows * self.heads
    }
}

fn norm_scatter_body(k: &KvNormScatter) -> tessera_codegen::ir::Body {
    let lanes = k.lanes as u32;
    let raw = match (k.vec, k.cached()) {
        (1, _) => kv_norm_scatter_ir::<1, false>(lanes, k.is_clip, k.x_form, k.out_form),
        (_, true) => kv_norm_scatter_ir::<WIDE, true>(lanes, k.is_clip, k.x_form, k.out_form),
        (_, false) => kv_norm_scatter_ir::<WIDE, false>(lanes, k.is_clip, k.x_form, k.out_form),
    };
    kept::attach(raw, k.kept)
}

fn norm_scatter_source(k: &KvNormScatter) -> Source {
    let body = norm_scatter_body(k);
    let kind = if k.is_clip { "l2_clip" } else { "rms" };
    let c = if k.vec == 1 {
        "_v1"
    } else if k.cached() {
        "_c1"
    } else {
        ""
    };
    let entry = format!(
        "plan_{kind}_scatter_{}{c}_{}_{}",
        k.kept.name(),
        k.x_form.name(),
        k.out_form.name(),
    );
    Source::named(body, entry)
}

fn norm_scatter_launches(k: &KvNormScatter, step: &Step) -> Vec<Launch> {
    let mut args = vec![step.read(0), step.read(1), step.read(2), step.out()];
    args.extend(step.kept_for(k.kept, !k.sparse));
    args.extend([k.head_rows(), k.heads, k.head_width, k.total_width].map(Arg::count));
    args.push(Arg::value(&k.threshold));
    args.push(Arg::value(&k.eps));
    let kept_vals = k.kept.values(k.slots, k.context);
    args.extend(kept_vals.into_iter().map(|v| Arg::count(v as usize)));
    vec![Launch {
        args,
        shape: Shape::Line(k.head_rows() * k.lanes),
    }]
}

fn norm_scatter_load(k: &KvNormScatter) -> Load {
    let body = norm_scatter_body(k);
    let elems = k.tok_rows * k.total_width;
    let x_bytes = k.x_form.bytes(elems) as f64;
    let mut reads = if k.cached() {
        vec![x_bytes]
    } else {
        vec![x_bytes, x_bytes]
    };
    reads.push((8 * k.tok_rows) as f64);
    Load {
        threads: k.head_rows() * k.lanes,
        group: 256,
        trips: k.head_width.div_ceil(k.lanes * k.vec as usize) as f64,
        trip: body.trip(),
        reads,
        written: k.out_form.bytes(elems) as f64,
        flight: 16.0,
        ..Load::default()
    }
}

fn peel_reshapes(tree: &Tree, mut t: T) -> T {
    while !tree.root(t) && matches!(tree.node(t).term, Term::Op(Op::View(View::Reshape(_)))) {
        t = tree.node(t).args[0];
    }
    t
}

fn find_site(tree: &Tree, at: T) -> Option<(KvNormScatter, [T; 3])> {
    let node = tree.node(at);
    let Term::Op(Op::Append(index)) = node.term else {
        return None;
    };
    let (_, kept, context) = tree.kept_layout(index)?;
    let [raw_src, slots, positions] = node.args[..] else {
        return None;
    };
    if tree.node(slots).form.dtype() != DType::U32
        || tree.node(positions).form.dtype() != DType::U32
    {
        return None;
    }
    let norm_id = peel_reshapes(tree, raw_src);
    if tree.root(norm_id) {
        return None;
    }
    let norm = tree.node(norm_id);
    let (is_clip, threshold, eps) = match norm.term {
        Term::Stage(Stage::L2Clip { threshold, eps }) => (true, threshold, eps),
        Term::Stage(Stage::Rms { eps }) => (false, 1.0, eps),
        _ => return None,
    };
    let head_width = *norm.shape.last()?;
    if head_width == 0 || !head_width.is_multiple_of(WIDE as usize) {
        return None;
    }
    let total_width: usize = node.shape[2..].iter().product();
    if total_width == 0 || !total_width.is_multiple_of(head_width) {
        return None;
    }
    let heads = total_width / head_width;
    let tok_rows = tree.elements(slots);
    if tok_rows == 0
        || tree.elements(positions) != tok_rows
        || tree.elements(norm_id) != tok_rows * total_width
    {
        return None;
    }
    let input_id = peel_reshapes(tree, norm.args[0]);
    let in_node = tree.node(input_id);
    if tree.elements(input_id) != tok_rows * total_width {
        return None;
    }
    let float_ok = |d: DType| matches!(d, DType::F32 | DType::Bf16 | DType::F16 | DType::Fp8);
    if !float_ok(in_node.form.dtype()) || !float_ok(node.form.dtype()) {
        return None;
    }
    let target = tessera_lower::module::Target {
        rows: tok_rows as u64,
        chip: &tree.chip,
    };
    let cap = tree
        .knobs
        .at("kv_norm_scatter", "vec", &target)
        .unwrap_or(WIDE as usize);
    let k = KvNormScatter {
        vec: if cap < WIDE as usize { 1 } else { WIDE },
        lanes: tree.lanes,
        tok_rows,
        heads,
        head_width,
        total_width,
        slots: node.shape[0],
        context,
        is_clip,
        threshold,
        eps,
        kept,
        sparse: tree.is_sparse_kept(index),
        x_form: plain(in_node.form),
        out_form: writable(node.form),
    };
    Some((k, [input_id, slots, positions]))
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (k, reads) = find_site(tree, at)?;
    let out = k.tok_rows * k.total_width;
    Some(vec![Draft::new(k, reads, out)])
}

tessera_lower::rule!("kv_norm_scatter", propose);
