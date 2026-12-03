//! Fused Ergo residual gate kernel and lowering rule.

use tessera_codegen::prelude::*;
use tessera_graph::{Act, DType, Stage};
use tessera_lower::form::{Load as Stored, plain, writable};
use tessera_lower::{Arg, Draft, Kernel, Launch, Load, Shape, Source, Step, T, Term, Tree};

/// One channel of the gated residual blend.
#[kernel]
pub(crate) fn blend_one(branch: f32, resid: f32, w: f32) -> f32 {
    let b = 1.0 / (1.0 + exp(-w));
    let sp = max(w, 0.0) + log(1.0 + exp(-max(w, -w)));
    let p = b + 1.0;
    let r = p * rsqrt(p) * exp(-0.5 * sp);
    branch * b + resid * r
}

/// Four-wide fused residual gate over rows and gate weights.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn resid_gate_x4(
    #[form(b_form)] branch: Buf<Dyn>,
    #[form(r_form)] resid: Buf<Dyn>,
    #[form(g_form)] gate: Buf<Dyn>,
    #[form(o_form)] mut out: BufMut<Dyn>,
    len: u32,
    width: u32,
    #[build] b_form: &'static dyn Stored,
    #[build] r_form: &'static dyn Stored,
    #[build] g_form: &'static dyn Stored,
    #[build] o_form: &'static dyn Stored,
) {
    if gid() >= len / 4 {
        return;
    }
    let base = (gid() * 4) as u64;
    let col = ((gid() * 4) % width) as u64;
    let bv = branch.load4(base);
    let rv = resid.load4(base);
    let gv = gate.load4(col);
    out.store4(
        base,
        F32x4::new(
            blend_one(bv.x, rv.x, gv.x),
            blend_one(bv.y, rv.y, gv.y),
            blend_one(bv.z, rv.z, gv.z),
            blend_one(bv.w, rv.w, gv.w),
        ),
    );
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "resid_gate",
    sizes = [self.len / self.width, self.width],
    work = self.len * 8,
    accepts = gate_accepts,
    emits = gate_emits,
    source = gate_source(self),
    launches = gate_launches,
    load = gate_load,
    load_key = tessera_lower::load_key((
        self.len,
        self.width,
        self.forms.map(|f| f.name()),
        self.out.name(),
    )),
)]
struct ResidGate {
    len: usize,
    width: usize,
    forms: [&'static dyn Stored; 3],
    out: &'static dyn Stored,
}

fn gate_accepts(k: &ResidGate, input: usize, form: &dyn Stored) -> bool {
    k.forms.get(input).is_some_and(|f| f.name() == form.name())
}

fn gate_emits(k: &ResidGate, form: &dyn Stored) -> bool {
    k.out.name() == form.name()
}

fn gate_source(k: &ResidGate) -> Source {
    let mut body = resid_gate_x4_ir(k.forms[0], k.forms[1], k.forms[2], k.out);
    body.entry = format!("plan_resid_gate_x4_{:x}", body.hash());
    Source::Made(body)
}

fn gate_launches(k: &ResidGate, step: &Step) -> Vec<Launch> {
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.out(),
        Arg::count(k.len),
        Arg::count(k.width),
    ];
    vec![Launch {
        args,
        shape: Shape::Line(k.len / 4),
    }]
}

fn gate_load(k: &ResidGate, _: usize) -> Option<Load> {
    let reads = vec![
        k.forms[0].bytes(k.len) as f64,
        k.forms[1].bytes(k.len) as f64,
        k.forms[2].bytes(k.width) as f64,
    ];
    let flight: f64 = k.forms.iter().map(|f| f.element_bytes() * 4.0).sum();
    Some(Load {
        threads: k.len / 4,
        group: 256,
        trips: 1.0,
        trip: resid_gate_x4_ir(k.forms[0], k.forms[1], k.forms[2], k.out).trip(),
        reads,
        written: k.out.bytes(k.len) as f64,
        flight,
        ..Load::default()
    })
}

pub(crate) fn float_form(f: &dyn Stored) -> bool {
    matches!(
        f.dtype(),
        DType::F32 | DType::Bf16 | DType::F16 | DType::Fp8
    )
}

fn unary(tree: &Tree, t: T, stage: Stage) -> Option<T> {
    let n = tree.node(t);
    (n.term == Term::Stage(stage) && n.args.len() == 1).then(|| n.args[0])
}

fn mul_vec(tree: &Tree, t: T, shape: &[usize], width: usize) -> Option<(T, T)> {
    let n = tree.node(t);
    if n.term != Term::Stage(Stage::Mul) || n.args.len() != 2 {
        return None;
    }
    let [a, b] = [n.args[0], n.args[1]];
    if tree.node(a).shape == shape && tree.node(b).shape == [width] {
        Some((a, b))
    } else if tree.node(b).shape == shape && tree.node(a).shape == [width] {
        Some((b, a))
    } else {
        None
    }
}

fn matches_r(tree: &Tree, r: T, b: T, w: T) -> bool {
    let n = tree.node(r);
    if n.term != Term::Stage(Stage::Mul) || n.args.len() != 2 {
        return false;
    }
    let is_p = |t| {
        unary(tree, t, Stage::Act(Act::SignedSqrt)).and_then(|s| unary(tree, s, Stage::Shift(1.0)))
            == Some(b)
    };
    let is_q = |t| {
        unary(tree, t, Stage::Act(Act::Exp))
            .and_then(|s| unary(tree, s, Stage::Scale(-0.5)))
            .and_then(|s| unary(tree, s, Stage::Act(Act::Softplus)))
            == Some(w)
    };
    let [a, c] = [n.args[0], n.args[1]];
    (is_p(a) && is_q(c)) || (is_p(c) && is_q(a))
}

fn match_pair(tree: &Tree, bmul: T, rmul: T, shape: &[usize], width: usize) -> Option<[T; 3]> {
    let (branch, b) = mul_vec(tree, bmul, shape, width)?;
    let w = unary(tree, b, Stage::Act(Act::Sigmoid))?;
    let (resid, r) = mul_vec(tree, rmul, shape, width)?;
    matches_r(tree, r, b, w).then_some([branch, resid, w])
}

/// Matches an Ergo residual gate, returning `[branch, resid, gate]`.
pub(crate) fn match_resid_gate(tree: &Tree, at: T) -> Option<[T; 3]> {
    let node = tree.node(at);
    if node.term != Term::Stage(Stage::Add) || node.args.len() != 2 {
        return None;
    }
    let width = *node.shape.last()?;
    let [a, b] = [node.args[0], node.args[1]];
    match_pair(tree, a, b, &node.shape, width)
        .or_else(|| match_pair(tree, b, a, &node.shape, width))
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let mut drafts = Vec::new();
    if let Some(fused) = crate::resid_gate_norm::propose_fused(tree, at) {
        drafts.push(fused.choice(1));
    }
    if let Some(reads) = match_resid_gate(tree, at) {
        let node = tree.node(at);
        let width = *node.shape.last()?;
        let len = tree.elements(at);
        let forms = reads.map(|r| plain(tree.node(r).form));
        let out = writable(node.form);
        if len > 0
            && width.is_multiple_of(4)
            && len.is_multiple_of(4)
            && forms.iter().all(|f| float_form(*f))
            && float_form(out)
        {
            drafts.push(
                Draft::new(
                    ResidGate {
                        len,
                        width,
                        forms,
                        out,
                    },
                    reads,
                    len,
                )
                .choice(0),
            );
        }
    }
    (!drafts.is_empty()).then_some(drafts)
}

tessera_lower::rule!("resid_gate", propose);
