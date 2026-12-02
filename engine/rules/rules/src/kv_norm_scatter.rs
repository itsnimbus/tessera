//! Fused per-head norm, optional RoPE, and kept KV cache scatter.

use tessera_codegen::kept::{self, Layout};
use tessera_codegen::prelude::*;
use tessera_graph::{DType, Op, Order, Pairs, Stage, View};
use tessera_lower::form::{F32_FORM, Load as Stored, plain, writable};
use tessera_lower::{
    Arg, Draft, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Term, Tree,
};

const WIDE: u32 = 4;
const ROPE_NONE: u32 = 0;
const ROPE_ADJ: u32 = 1;
const ROPE_HALF: u32 = 2;

tessera_lower::knob_table! {
    kernel "kv_norm_scatter";
    vec = WIDE as usize, knob 1..=4;
}

/// Normalizes each head row, applies optional RoPE, writes cache.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn kv_norm_scatter<const WIDE: u32, const CACHED: bool>(
    #[form(x_form)] x: Buf<Dyn>,
    slots: Buf<U32>,
    positions: Buf<U32>,
    #[form(w_form)] w: Buf<Dyn>,
    #[form(x_form)] q_in: Buf<Dyn>,
    #[form(x_form)] v_in: Buf<Dyn>,
    #[form(w_form)] q_w: Buf<Dyn>,
    #[form(out_form)] mut out: BufMut<Dyn>,
    #[form(out_form)] mut k_out: BufMut<Dyn>,
    #[form(q_form)] mut q_out: BufMut<Dyn>,
    head_rows: u32,
    heads: u32,
    q_heads: u32,
    head_width: u32,
    total_width: u32,
    turned: u32,
    threshold: f32,
    eps: f32,
    step_ln: f32,
    #[build] lanes: u32,
    #[build] is_clip: bool,
    #[build] weighted: bool,
    #[build] qkv: bool,
    #[build] rope_mode: u32,
    #[build] x_form: &'static dyn Stored,
    #[build] w_form: &'static dyn Stored,
    #[build] out_form: &'static dyn Stored,
    #[build] q_form: &'static dyn Stored,
) {
    let hr = gid() / lanes;
    if hr >= head_rows {
        return;
    }
    let mut total_heads = heads;
    if qkv {
        total_heads = q_heads + heads * 2;
    }
    let tok = hr / total_heads;
    let slot_h = hr % total_heads;
    let pos_u = positions[tok as u64];
    let l = lane();
    let col = l * WIDE;
    if qkv {
        if slot_h >= q_heads + heads {
            let vh = slot_h - q_heads - heads;
            let v_in_at = (tok * heads + vh) as u64 * head_width as u64;
            let v_out_at = kept_row(slots[tok as u64], pos_u) as u64 * total_width as u64
                + vh as u64 * head_width as u64;
            if col < head_width {
                let vv = v_in.load4(v_in_at + col as u64);
                out.store4(v_out_at + col as u64, vv);
            }
            return;
        }
    }
    let mut is_q = false;
    let mut h = slot_h;
    let mut in_at = hr as u64 * head_width as u64;
    if qkv {
        if slot_h < q_heads {
            is_q = true;
            h = slot_h;
            in_at = (tok * q_heads + h) as u64 * head_width as u64;
        } else {
            h = slot_h - q_heads;
            in_at = (tok * heads + h) as u64 * head_width as u64;
        }
    }
    let mut out_at = 0u64;
    if !is_q {
        out_at = kept_row(slots[tok as u64], pos_u) as u64 * total_width as u64
            + h as u64 * head_width as u64;
    }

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
            if qkv {
                if is_q {
                    let loaded = q_in.load4(in_at + col as u64);
                    v = F32x4::new(loaded.x, loaded.y, loaded.z, loaded.w);
                } else {
                    let loaded = x.load4(in_at + col as u64);
                    v = F32x4::new(loaded.x, loaded.y, loaded.z, loaded.w);
                }
            } else {
                let loaded = x.load4(in_at + col as u64);
                v = F32x4::new(loaded.x, loaded.y, loaded.z, loaded.w);
            }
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
            let mut val = x[in_at + i as u64] * by;
            if weighted {
                val *= w[i as u64];
            }
            out[out_at + i as u64] = val;
        }
    }
    if CACHED {
        let mut y0 = v.x * by;
        let mut y1 = v.y * by;
        let mut y2 = v.z * by;
        let mut y3 = v.w * by;
        if weighted {
            if col < head_width {
                let mut wt = F32x4::new(1.0, 1.0, 1.0, 1.0);
                if qkv {
                    if is_q {
                        wt = q_w.load4(col as u64);
                    } else {
                        wt = w.load4(col as u64);
                    }
                } else {
                    wt = w.load4(col as u64);
                }
                y0 *= wt.x;
                y1 *= wt.y;
                y2 *= wt.z;
                y3 *= wt.w;
            }
        }
        let mut o0 = y0;
        let mut o1 = y1;
        let mut o2 = y2;
        let mut o3 = y3;
        if rope_mode == ROPE_ADJ {
            if col < head_width {
                let pos = pos_u as f32;
                let p0 = l * 2;
                let a0 = if p0 < turned {
                    pos * exp(step_ln * p0 as f32)
                } else {
                    0.0f32
                };
                let c0 = cos(a0);
                let s0 = sin(a0);
                let p1 = p0 + 1;
                let a1 = if p1 < turned {
                    pos * exp(step_ln * p1 as f32)
                } else {
                    0.0f32
                };
                let c1 = cos(a1);
                let s1 = sin(a1);
                o0 = y0 * c0 - y1 * s0;
                o1 = y0 * s0 + y1 * c0;
                o2 = y2 * c1 - y3 * s1;
                o3 = y2 * s1 + y3 * c1;
            }
        } else {
            if rope_mode == ROPE_HALF {
                let p0 = shfl_xor(y0, 16);
                let p1 = shfl_xor(y1, 16);
                let p2 = shfl_xor(y2, 16);
                let p3 = shfl_xor(y3, 16);
                let pos = pos_u as f32;
                let base_p = (l % 16) * 4;
                let sgn = if l < 16 { -1.0f32 } else { 1.0f32 };
                let a0 = if base_p < turned {
                    pos * exp(step_ln * base_p as f32)
                } else {
                    0.0f32
                };
                let a1 = if base_p + 1 < turned {
                    pos * exp(step_ln * (base_p + 1) as f32)
                } else {
                    0.0f32
                };
                let a2 = if base_p + 2 < turned {
                    pos * exp(step_ln * (base_p + 2) as f32)
                } else {
                    0.0f32
                };
                let a3 = if base_p + 3 < turned {
                    pos * exp(step_ln * (base_p + 3) as f32)
                } else {
                    0.0f32
                };
                o0 = y0 * cos(a0) + sgn * p0 * sin(a0);
                o1 = y1 * cos(a1) + sgn * p1 * sin(a1);
                o2 = y2 * cos(a2) + sgn * p2 * sin(a2);
                o3 = y3 * cos(a3) + sgn * p3 * sin(a3);
            }
        }
        if col < head_width {
            let res = F32x4::new(o0, o1, o2, o3);
            if qkv {
                if is_q {
                    q_out.store4(in_at + col as u64, res);
                } else {
                    k_out.store4(out_at + col as u64, res);
                }
            } else {
                out.store4(out_at + col as u64, res);
            }
        }
    }
    if !CACHED && WIDE != 1 {
        for i in (col..head_width).by(lanes * WIDE) {
            let s = x.load4(in_at + i as u64);
            let mut o = F32x4::new(s.x * by, s.y * by, s.z * by, s.w * by);
            if weighted {
                let wt = w.load4(i as u64);
                o.x *= wt.x;
                o.y *= wt.y;
                o.z *= wt.z;
                o.w *= wt.w;
            }
            out.store4(out_at + i as u64, o);
        }
    }
}

/// Fused per-head norm, optional RoPE, and kept-cache scatter.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.qkv() {
        if self.rope_mode != ROPE_NONE {
            "qkv_rope_scatter"
        } else {
            "qkv_norm_scatter"
        }
    } else if self.is_clip {
        "l2_clip_scatter"
    } else if self.rope_mode != ROPE_NONE {
        "rms_rope_scatter"
    } else {
        "rms_scatter"
    },
    order = Order::PerConfig,
    sizes = [self.tok_rows, self.total_heads(), self.head_width],
    work = self.tok_rows * self.total_heads() * self.head_width,
    needs = Needs::lanes(self.lanes),
    accepts = norm_scatter_accepts,
    emits = form.name() == self.out_form.name(),
    emits_at = norm_scatter_emits_at,
    source = norm_scatter_source,
    source_key = tessera_lower::load_key((
        self.lanes,
        self.vec,
        self.cached(),
        self.is_clip,
        self.weighted,
        self.qkv(),
        self.rope_mode,
        self.kept.name(),
        self.x_form.name(),
        self.w_form.name(),
        self.out_form.name(),
        self.q_form.name(),
    )),
    launches = norm_scatter_launches,
    shape = Shape::Line(self.head_rows() * self.lanes),
    load = Some(norm_scatter_load(self)),
    load_key = self.cost_key(),
    unproven,
)]
pub(crate) struct KvNormScatter {
    pub lanes: usize,
    vec: u32,
    pub tok_rows: usize,
    pub heads: usize,
    pub q_heads: usize,
    pub head_width: usize,
    pub total_width: usize,
    pub slots: usize,
    pub context: usize,
    pub is_clip: bool,
    pub weighted: bool,
    pub rope_mode: u32,
    pub turned: usize,
    pub threshold: f32,
    pub eps: f32,
    pub theta: f32,
    pub kept: &'static dyn Layout,
    pub sparse: bool,
    pub x_form: &'static dyn Stored,
    pub w_form: &'static dyn Stored,
    pub out_form: &'static dyn Stored,
    pub q_form: &'static dyn Stored,
}

impl KvNormScatter {
    fn qkv(&self) -> bool {
        self.q_heads > 0
    }

    fn total_heads(&self) -> usize {
        if self.qkv() {
            self.q_heads + self.heads * 2
        } else {
            self.heads
        }
    }

    fn cost_key(&self) -> u64 {
        let base = tessera_lower::load_key((
            self.tok_rows,
            self.heads,
            self.q_heads,
            self.head_width,
            self.is_clip,
            self.weighted,
            self.rope_mode,
            self.kept.name(),
            self.x_form.name(),
            self.w_form.name(),
            self.out_form.name(),
            self.q_form.name(),
        ));
        if self.vec == WIDE && self.rope_mode == ROPE_NONE {
            base
        } else {
            tessera_lower::load_key((base, self.vec, self.turned, self.theta.to_bits()))
        }
    }

    fn cached(&self) -> bool {
        self.vec == WIDE && self.head_width <= self.lanes * WIDE as usize
    }

    fn head_rows(&self) -> usize {
        self.tok_rows * self.total_heads()
    }
}

fn norm_scatter_accepts(k: &KvNormScatter, input: usize, form: &dyn Stored) -> bool {
    let w_idx = if k.weighted { Some(3) } else { None };
    let q_base = 3 + usize::from(k.weighted);
    match input {
        0 => form.name() == k.x_form.name(),
        1 | 2 => !form.narrow(),
        i if Some(i) == w_idx => form.name() == k.w_form.name(),
        i if k.qkv() && (i == q_base || i == q_base + 1) => form.name() == k.x_form.name(),
        i if k.qkv() && k.weighted && i == q_base + 2 => form.name() == k.w_form.name(),
        _ => false,
    }
}

fn norm_scatter_emits_at(k: &KvNormScatter, output: usize, form: &dyn Stored) -> bool {
    match output {
        0 | 1 => form.name() == k.out_form.name(),
        2 if k.qkv() => form.name() == k.q_form.name(),
        _ => false,
    }
}

fn norm_scatter_body(k: &KvNormScatter) -> tessera_codegen::ir::Body {
    let lanes = k.lanes as u32;
    let qkv = k.qkv();
    let mut raw = match (k.vec, k.cached()) {
        (1, _) => kv_norm_scatter_ir::<1, false>(
            lanes,
            k.is_clip,
            k.weighted,
            qkv,
            k.rope_mode,
            k.x_form,
            k.w_form,
            k.out_form,
            k.q_form,
        ),
        (_, true) => kv_norm_scatter_ir::<WIDE, true>(
            lanes,
            k.is_clip,
            k.weighted,
            qkv,
            k.rope_mode,
            k.x_form,
            k.w_form,
            k.out_form,
            k.q_form,
        ),
        (_, false) => kv_norm_scatter_ir::<WIDE, false>(
            lanes,
            k.is_clip,
            k.weighted,
            qkv,
            k.rope_mode,
            k.x_form,
            k.w_form,
            k.out_form,
            k.q_form,
        ),
    };
    if !k.weighted {
        raw.params.retain(|p| !matches!(p.name(), "w" | "q_w"));
    }
    if !qkv {
        raw.params.retain(|p| {
            !matches!(
                p.name(),
                "q_in" | "v_in" | "q_w" | "k_out" | "q_out" | "q_heads"
            )
        });
    }
    kept::attach(raw, k.kept)
}

fn norm_scatter_source(k: &KvNormScatter) -> Source {
    let body = norm_scatter_body(k);
    let kind = if k.qkv() {
        match k.rope_mode {
            ROPE_ADJ => "qkv_rope_adj",
            ROPE_HALF => "qkv_rope_half",
            _ => "qkv_rms",
        }
    } else if k.is_clip {
        "l2_clip"
    } else if k.rope_mode == ROPE_ADJ {
        "rms_rope_adj"
    } else if k.rope_mode == ROPE_HALF {
        "rms_rope_half"
    } else {
        "rms"
    };
    let c = if k.vec == 1 {
        "_v1"
    } else if k.cached() {
        "_c1"
    } else {
        ""
    };
    let w_tag = if k.weighted {
        format!("_w{}", k.w_form.name())
    } else {
        String::new()
    };
    let q_tag = if k.qkv() {
        format!("_q{}", k.q_form.name())
    } else {
        String::new()
    };
    let entry = format!(
        "plan_{kind}_scatter_{}{c}{w_tag}_{}_{}{q_tag}",
        k.kept.name(),
        k.x_form.name(),
        k.out_form.name(),
    );
    Source::named(body, entry)
}

fn norm_scatter_launches(k: &KvNormScatter, step: &Step) -> Vec<Launch> {
    let mut args = vec![step.read(0), step.read(1), step.read(2)];
    let mut next_r = 3;
    if k.weighted {
        args.push(step.read(next_r));
        next_r += 1;
    }
    if k.qkv() {
        args.push(step.read(next_r));
        args.push(step.read(next_r + 1));
        if k.weighted {
            args.push(step.read(next_r + 2));
        }
    }
    args.push(step.out());
    if k.qkv() {
        args.push(step.out_at(1));
        args.push(step.out_at(2));
    }
    args.extend(step.kept_for(k.kept, !k.sparse));
    args.push(Arg::count(k.head_rows()));
    args.push(Arg::count(k.heads));
    if k.qkv() {
        args.push(Arg::count(k.q_heads));
    }
    args.extend([k.head_width, k.total_width, k.turned].map(Arg::count));
    args.push(Arg::value(&k.threshold));
    args.push(Arg::value(&k.eps));
    let step_ln = -2.0f32 * k.theta.ln() / k.head_width as f32;
    args.push(Arg::value(&step_ln));
    let kept_vals = k.kept.values(k.slots, k.context);
    args.extend(kept_vals.into_iter().map(|v| Arg::count(v as usize)));
    vec![Launch {
        args,
        shape: Shape::Line(k.head_rows() * k.lanes),
    }]
}

fn norm_scatter_load(k: &KvNormScatter) -> Load {
    let body = norm_scatter_body(k);
    let kv_elems = k.tok_rows * k.total_width;
    let q_elems = k.tok_rows * k.q_heads * k.head_width;
    let x_bytes = k.x_form.bytes(kv_elems) as f64;
    let mut reads = if k.qkv() {
        vec![k.x_form.bytes(q_elems) as f64, x_bytes, x_bytes]
    } else if k.cached() {
        vec![x_bytes]
    } else {
        vec![x_bytes, x_bytes]
    };
    if k.weighted {
        let wb = k.w_form.bytes(k.head_width) as f64;
        reads.push(if k.qkv() { 2.0 * wb } else { wb });
    }
    reads.push((8 * k.tok_rows) as f64);
    let written = if k.qkv() {
        (2 * k.out_form.bytes(kv_elems) + k.q_form.bytes(q_elems)) as f64
    } else {
        k.out_form.bytes(kv_elems) as f64
    };
    Load {
        threads: k.head_rows() * k.lanes,
        group: 256,
        trips: k.head_width.div_ceil(k.lanes * k.vec as usize) as f64,
        trip: body.trip(),
        reads,
        written,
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

fn find_site(tree: &Tree, at: T) -> Option<(KvNormScatter, Vec<Read>)> {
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
    let after_rope = peel_reshapes(tree, raw_src);
    let (norm_id, rope) = if !tree.root(after_rope)
        && let Term::Stage(Stage::Rope {
            theta,
            pairs,
            turned,
        }) = tree.node(after_rope).term
        && tree.node(after_rope).args.len() == 2
        && tree.node(after_rope).args[1] == positions
    {
        let prev = peel_reshapes(tree, tree.node(after_rope).args[0]);
        (prev, Some((theta, pairs, turned)))
    } else {
        (after_rope, None)
    };
    if tree.root(norm_id) {
        return None;
    }
    let norm = tree.node(norm_id);
    let (is_clip, threshold, eps, weight) = match norm.term {
        Term::Stage(Stage::L2Clip { threshold, eps }) if rope.is_none() => {
            (true, threshold, eps, None)
        }
        Term::Stage(Stage::Rms { eps }) => (false, 1.0, eps, None),
        Term::Stage(Stage::RmsNorm { eps }) => (false, 1.0, eps, Some(norm.args[1])),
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
    let w_form = match weight {
        Some(w_id) => {
            let wn = tree.node(w_id);
            if tree.elements(w_id) != head_width || !float_ok(wn.form.dtype()) {
                return None;
            }
            plain(wn.form)
        }
        None => F32_FORM,
    };
    let target = tessera_lower::module::Target {
        rows: tok_rows as u64,
        chip: &tree.chip,
    };
    let cap = Tune::at(&tree.knobs, target).vec();
    let vec = if cap < WIDE as usize { 1 } else { WIDE };
    let cached = vec == WIDE && head_width <= tree.lanes * WIDE as usize;
    let (rope_mode, theta, turned) = match rope {
        None => (ROPE_NONE, 10_000.0, head_width / 2),
        Some((theta, Pairs::Adjacent, t)) if cached => {
            (ROPE_ADJ, theta, t.map_or(head_width / 2, |v| v as usize))
        }
        Some((theta, Pairs::Halves, t)) if cached && tree.lanes == 32 && head_width == 128 => {
            (ROPE_HALF, theta, t.map_or(head_width / 2, |v| v as usize))
        }
        Some(_) => return None,
    };
    let k = KvNormScatter {
        vec,
        lanes: tree.lanes,
        tok_rows,
        heads,
        q_heads: 0,
        head_width,
        total_width,
        slots: node.shape[0],
        context,
        is_clip,
        weighted: weight.is_some(),
        rope_mode,
        turned,
        threshold,
        eps,
        theta,
        kept,
        sparse: tree.is_sparse_kept(index),
        x_form: plain(in_node.form),
        w_form,
        out_form: writable(node.form),
        q_form: F32_FORM,
    };
    let mut reads = vec![
        Read::Node(input_id),
        Read::Node(slots),
        Read::Node(positions),
    ];
    if let Some(w_id) = weight {
        reads.push(Read::Node(w_id));
    }
    Some((k, reads))
}

fn find_qkv_site(tree: &Tree, at: T) -> Option<Draft> {
    let v_node = tree.node(at);
    let Term::Op(Op::Append(v_index)) = v_node.term else {
        return None;
    };
    let (_, v_kept, v_ctx) = tree.kept_layout(v_index)?;
    let [v_raw, v_slots, v_pos] = v_node.args[..] else {
        return None;
    };
    let (q_out, k_app) = ((at.0 + 1)..tree.len() as u32).map(T).find_map(|u| {
        let n = tree.node(u);
        matches!(n.term, Term::Op(Op::Attend(_)))
            .then(|| (n.args.len() >= 3 && n.args[2] == at).then_some((n.args[0], n.args[1])))
            .flatten()
    })?;
    if q_out.0 >= at.0 || k_app.0 >= at.0 {
        return None;
    }
    let (mut k, mut reads) = find_site(tree, k_app)?;
    if k.is_clip || !k.cached() {
        return None;
    }
    if reads[1] != Read::Node(v_slots)
        || reads[2] != Read::Node(v_pos)
        || v_kept.name() != k.kept.name()
        || v_ctx != k.context
        || v_node.shape[0] != k.slots
        || tree.is_sparse_kept(v_index) != k.sparse
        || v_node.shape[2..].iter().product::<usize>() != k.total_width
        || writable(v_node.form).name() != k.out_form.name()
    {
        return None;
    }
    let v_in = peel_reshapes(tree, v_raw);
    if tree.elements(v_in) != k.tok_rows * k.total_width
        || plain(tree.node(v_in).form).name() != k.x_form.name()
    {
        return None;
    }
    let q_node = tree.node(q_out);
    let q_norm_id = if k.rope_mode != ROPE_NONE {
        let Term::Stage(Stage::Rope {
            theta,
            pairs,
            turned,
        }) = q_node.term
        else {
            return None;
        };
        let want_pairs = if k.rope_mode == ROPE_ADJ {
            Pairs::Adjacent
        } else {
            Pairs::Halves
        };
        let q_turned = turned.map_or(k.head_width / 2, |v| v as usize);
        if q_node.args.len() != 2
            || q_node.args[1] != v_pos
            || theta.to_bits() != k.theta.to_bits()
            || pairs != want_pairs
            || q_turned != k.turned
        {
            return None;
        }
        let prev = peel_reshapes(tree, q_node.args[0]);
        if tree.root(prev) {
            return None;
        }
        prev
    } else {
        q_out
    };
    let q_norm = tree.node(q_norm_id);
    let q_w = match (k.weighted, &q_norm.term) {
        (true, Term::Stage(Stage::RmsNorm { eps })) if eps.to_bits() == k.eps.to_bits() => {
            let w_id = q_norm.args[1];
            if tree.elements(w_id) != k.head_width
                || plain(tree.node(w_id).form).name() != k.w_form.name()
            {
                return None;
            }
            Some(w_id)
        }
        (false, Term::Stage(Stage::Rms { eps })) if eps.to_bits() == k.eps.to_bits() => None,
        _ => return None,
    };
    if q_norm.shape.last().copied() != Some(k.head_width) {
        return None;
    }
    let q_elems = tree.elements(q_out);
    let unit = k.tok_rows * k.head_width;
    if q_elems == 0 || !q_elems.is_multiple_of(unit) {
        return None;
    }
    let q_in = peel_reshapes(tree, q_norm.args[0]);
    if tree.elements(q_in) != q_elems || plain(tree.node(q_in).form).name() != k.x_form.name() {
        return None;
    }
    if !matches!(q_node.form.dtype(), DType::F32 | DType::Bf16 | DType::F16) {
        return None;
    }
    k.q_heads = q_elems / unit;
    k.q_form = writable(q_node.form);
    reads.push(Read::Node(q_in));
    reads.push(Read::Node(v_in));
    if let Some(w_id) = q_w {
        reads.push(Read::Node(w_id));
    }
    let kv_elems = k.tok_rows * k.total_width;
    Some(
        Draft::new(k, reads, kv_elems)
            .also(k_app, kv_elems)
            .also(q_out, q_elems),
    )
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if let Some((k, reads)) = find_site(tree, at) {
        let out = k.tok_rows * k.total_width;
        return Some(vec![Draft::new(k, reads, out)]);
    }
    Some(vec![find_qkv_site(tree, at)?])
}

tessera_lower::rule!("kv_norm_scatter", propose);
