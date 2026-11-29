//! Native ROCm fused dual-RMS concat and cross-pass gate rules.

use std::sync::OnceLock;
use tessera_device::{Backend, ROCM_LACKS, f32_only, flatten_for, rocm_rule};
use tessera_graph::{Act, Op, Order, Stage, View};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Needs, Shape, Source, Step, T, Term, Tree, load_key,
};

const KERNEL: &str = include_str!("rocm_gate.cu");
const THREADS: usize = 256;
const SMEM: usize = 32;

pub fn rocm_gate_source() -> &'static str {
    static ROCM: OnceLock<&'static str> = OnceLock::new();
    ROCM.get_or_init(|| flatten_for(Backend::Rocm, "rocm_gate.kernel", KERNEL))
}

fn gate_needs(smem: usize) -> Needs {
    Needs {
        lanes: 32,
        group_bytes: smem,
        group_threads: THREADS,
        compiler: true,
        lacks: ROCM_LACKS,
        ..Needs::default()
    }
}

#[derive(Clone, Copy, Debug)]
struct RmsConcatSpec {
    rows: usize,
    w_a: usize,
    w_b: usize,
    stride_a: usize,
    off_a: usize,
    stride_b: usize,
    off_b: usize,
    eps_a: f32,
    eps_b: f32,
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "rocm_rms_concat",
    sizes = [self.0.rows, self.0.w_a, self.0.w_b],
    work = self.0.rows * (self.0.w_a + self.0.w_b),
    guess = GUESS * 0.25,
    accepts = f32_in,
    emits = f32_only,
    needs = gate_needs(SMEM),
    order = Order::PerConfig,
    source = Source::rocm(rocm_gate_source(), "rocm_rms_concat_k"),
    launches = rms_concat_launches,
    load = rms_concat_load,
    load_key = load_key((self.0.rows, self.0.w_a, self.0.w_b)),
)]
struct RocmRmsConcat(RmsConcatSpec);

fn f32_in(_: &RocmRmsConcat, _: usize, form: &dyn Stored) -> bool {
    form.name() == F32_FORM.name()
}

fn rms_concat_load(k: &RocmRmsConcat, _: usize) -> Option<Load> {
    let s = &k.0;
    let groups = s.rows * 2;
    Some(Load {
        threads: groups * THREADS,
        group: THREADS,
        trips: s.w_a.max(s.w_b).div_ceil(THREADS) as f64,
        reads: vec![(4 * s.rows * s.w_a) as f64, (4 * s.rows * s.w_b) as f64],
        written: (4 * s.rows * (s.w_a + s.w_b)) as f64,
        flight: 256.0,
        group_bytes: SMEM as f64,
        ..Load::default()
    })
}

fn rms_concat_launches(k: &RocmRmsConcat, step: &Step) -> Vec<Launch> {
    let s = &k.0;
    let args = vec![
        step.read(0),
        step.read(1),
        step.out(),
        Arg::value(&s.eps_a),
        Arg::value(&s.eps_b),
        Arg::count(s.rows),
        Arg::count(s.w_a),
        Arg::count(s.w_b),
        Arg::count(s.stride_a),
        Arg::count(s.off_a),
        Arg::count(s.stride_b),
        Arg::count(s.off_b),
    ];
    let shape = Shape::Grid {
        across: s.rows * 2,
        down: 1,
        threads: THREADS,
    };
    vec![Launch { args, shape }]
}

#[derive(Clone, Copy, Debug)]
struct GateSpec {
    rows: usize,
    width: usize,
    stride_h: usize,
    off_h: usize,
    stride_m: usize,
    off_m: usize,
    scale_a: f32,
    eps: f32,
    mode: u32,
    w_bf16: bool,
    with_norm: bool,
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.0.with_norm { "rocm_gate_norm" } else { "rocm_gate_blend" },
    sizes = [self.0.rows, self.0.width, self.0.mode as usize],
    work = self.0.rows * self.0.width,
    guess = GUESS * 0.25,
    accepts = gate_accepts,
    emits = f32_only,
    needs = gate_needs(if self.0.with_norm { SMEM } else { 0 }),
    order = Order::PerConfig,
    source = Source::rocm(
        rocm_gate_source(),
        if self.0.with_norm { "rocm_gate_norm_k" } else { "rocm_gate_blend_k" },
    ),
    launches = gate_launches,
    load = gate_load,
    load_key = load_key((self.0.rows, self.0.width, self.0.mode, self.0.w_bf16, self.0.with_norm)),
)]
struct RocmGate(GateSpec);

fn gate_accepts(k: &RocmGate, input: usize, form: &dyn Stored) -> bool {
    let s = &k.0;
    let w_idx = if s.mode == 0 { 3 } else { 4 };
    if s.with_norm && input == w_idx {
        form.name()
            == if s.w_bf16 {
                BF16_FORM.name()
            } else {
                F32_FORM.name()
            }
    } else {
        form.name() == F32_FORM.name()
    }
}

fn gate_load(k: &RocmGate, _: usize) -> Option<Load> {
    let s = &k.0;
    let n_in = if s.mode == 0 { 3 } else { 4 };
    let buf = (4 * s.rows * s.width) as f64;
    let mut reads = vec![buf; n_in];
    if s.with_norm {
        let bw = if s.w_bf16 { 2 } else { 4 };
        reads.push((bw * s.width) as f64);
    }
    let (groups, trips, smem) = if s.with_norm {
        (s.rows, s.width.div_ceil(THREADS) as f64, SMEM as f64)
    } else {
        ((s.rows * s.width).div_ceil(THREADS), 1.0, 0.0)
    };
    Some(Load {
        threads: groups * THREADS,
        group: THREADS,
        trips,
        reads,
        written: buf,
        flight: 256.0,
        group_bytes: smem,
        ..Load::default()
    })
}

fn gate_launches(k: &RocmGate, step: &Step) -> Vec<Launch> {
    let s = &k.0;
    let (b_arg, fg_arg, mg_arg) = if s.mode == 0 {
        (step.read(2), step.read(0), step.read(0))
    } else {
        (step.read(0), step.read(2), step.read(3))
    };
    let mut args = vec![step.read(0), step.read(1), b_arg, fg_arg, mg_arg];
    if s.with_norm {
        let w_idx = if s.mode == 0 { 3 } else { 4 };
        args.push(step.read(w_idx));
    }
    args.push(step.out());
    args.push(Arg::value(&s.scale_a));
    if s.with_norm {
        args.push(Arg::value(&s.eps));
    }
    args.extend([
        Arg::count(s.rows),
        Arg::count(s.width),
        Arg::count(s.stride_h),
        Arg::count(s.off_h),
        Arg::count(s.stride_m),
        Arg::count(s.off_m),
        Arg::count(s.mode as usize),
    ]);
    if s.with_norm {
        args.push(Arg::count(usize::from(s.w_bf16)));
    }
    let across = if s.with_norm {
        s.rows
    } else {
        (s.rows * s.width).div_ceil(THREADS)
    };
    let shape = Shape::Grid {
        across,
        down: 1,
        threads: THREADS,
    };
    vec![Launch { args, shape }]
}

/// Peels unshared `Reshape(Slice(src, axis, start, 1))` into stride/offset.
fn peel_slice(tree: &Tree, t: T, rows: usize, width: usize) -> (T, usize, usize) {
    let mut cur = t;
    if !tree.root(cur)
        && let Term::Op(Op::View(View::Reshape(_))) = &tree.node(cur).term
    {
        cur = tree.node(cur).args[0];
    }
    if !tree.root(cur)
        && let Term::Op(Op::View(View::Slice { axis, start, len })) = &tree.node(cur).term
    {
        let parent = tree.node(cur).args[0];
        let ps = &tree.node(parent).shape;
        let ax = *axis as usize;
        if tree.node(parent).form.name() == F32_FORM.name()
            && ps.len() >= 2
            && ax + 1 == ps.len() - 1
            && ps[ps.len() - 1] == width
            && tree.eval(len) == Some(1)
            && let Some(q) = tree.eval(start)
        {
            let slots = ps[ax];
            if tree.elements(parent) == rows * slots * width {
                return (parent, slots * width, q as usize * width);
            }
        }
    }
    (t, width, 0)
}

fn match_rms_concat(tree: &Tree, at: T) -> Option<Draft> {
    let node = tree.node(at);
    if node.term != Term::Op(Op::View(View::Concat)) || node.form.name() != F32_FORM.name() {
        return None;
    }
    let &[left, right] = node.args.as_slice() else {
        return None;
    };
    if tree.root(left) || tree.root(right) {
        return None;
    }
    let Term::Stage(Stage::Rms { eps: eps_a }) = tree.node(left).term else {
        return None;
    };
    let Term::Stage(Stage::Rms { eps: eps_b }) = tree.node(right).term else {
        return None;
    };
    let a_in = tree.node(left).args[0];
    let b_in = tree.node(right).args[0];
    if tree.node(a_in).form.name() != F32_FORM.name()
        || tree.node(b_in).form.name() != F32_FORM.name()
    {
        return None;
    }
    let w_a = *tree.node(a_in).shape.last()?;
    let w_b = *tree.node(b_in).shape.last()?;
    if w_a == 0 || w_b == 0 {
        return None;
    }
    let rows = tree.elements(a_in) / w_a;
    if rows == 0 || rows * w_a != tree.elements(a_in) || rows * w_b != tree.elements(b_in) {
        return None;
    }
    let (a, stride_a, off_a) = peel_slice(tree, a_in, rows, w_a);
    let (b, stride_b, off_b) = peel_slice(tree, b_in, rows, w_b);
    let spec = RmsConcatSpec {
        rows,
        w_a,
        w_b,
        stride_a,
        off_a,
        stride_b,
        off_b,
        eps_a,
        eps_b,
    };
    Some(Draft::new(RocmRmsConcat(spec), [a, b], rows * (w_a + w_b)))
}

/// Peels unshared `Scale(s, a)` from either operand of `Add`.
fn peel_add_scaled(tree: &Tree, t: T, len: usize) -> Option<(T, T, f32)> {
    let node = tree.node(t);
    if tree.root(t)
        || node.term != Term::Stage(Stage::Add)
        || node.form.name() != F32_FORM.name()
        || tree.elements(t) != len
    {
        return None;
    }
    let &[x, y] = node.args.as_slice() else {
        return None;
    };
    for (h, sc) in [(x, y), (y, x)] {
        if tree.elements(h) != len || tree.node(h).form.name() != F32_FORM.name() {
            continue;
        }
        if tree.root(sc) || tree.node(sc).form.name() != F32_FORM.name() {
            continue;
        }
        if let Term::Stage(Stage::Scale(scale)) = tree.node(sc).term {
            let a = tree.node(sc).args[0];
            if tree.elements(a) == len && tree.node(a).form.name() == F32_FORM.name() {
                return Some((h, a, scale));
            }
        }
    }
    None
}

#[derive(Clone, Copy)]
struct GateMatch {
    h: T,
    a: T,
    b: T,
    scale_a: f32,
}

/// Matches `Add(Add(h, Scale(s, a)), b)` with equal-length f32 operands.
fn match_gate_expr(tree: &Tree, at: T, len: usize) -> Option<GateMatch> {
    let node = tree.node(at);
    if node.term != Term::Stage(Stage::Add)
        || node.form.name() != F32_FORM.name()
        || tree.elements(at) != len
    {
        return None;
    }
    let &[x, y] = node.args.as_slice() else {
        return None;
    };
    for (sub, b) in [(x, y), (y, x)] {
        if tree.elements(b) != len || tree.node(b).form.name() != F32_FORM.name() {
            continue;
        }
        if let Some((h, a, scale_a)) = peel_add_scaled(tree, sub, len) {
            return Some(GateMatch { h, a, b, scale_a });
        }
    }
    None
}

fn peel_mul_pair(tree: &Tree, node_id: T, len: usize) -> Option<(T, T)> {
    if tree.root(node_id) {
        return None;
    }
    let n = tree.node(node_id);
    if n.term != Term::Stage(Stage::Mul) || n.form.name() != F32_FORM.name() {
        return None;
    }
    let &[x, y] = n.args.as_slice() else {
        return None;
    };
    if tree.elements(x) != len
        || tree.elements(y) != len
        || tree.node(x).form.name() != F32_FORM.name()
        || tree.node(y).form.name() != F32_FORM.name()
    {
        return None;
    }
    Some((x, y))
}

fn is_matmul_tanh(tree: &Tree, t: T) -> bool {
    if tree.root(t) || tree.node(t).term != Term::Stage(Stage::Act(Act::Tanh)) {
        return false;
    }
    let inner = tree.node(t).args[0];
    !tree.root(inner) && tree.node(inner).term == Term::Op(Op::Matmul)
}

fn peel_plain_tanh(tree: &Tree, t: T) -> Option<T> {
    if tree.root(t) || tree.node(t).term != Term::Stage(Stage::Act(Act::Tanh)) {
        return None;
    }
    let inner = tree.node(t).args[0];
    if !tree.root(inner) && tree.node(inner).term == Term::Op(Op::Matmul) {
        return None;
    }
    (tree.node(inner).form.name() == F32_FORM.name()).then_some(inner)
}

fn build_gate_drafts(
    tree: &Tree,
    gm: GateMatch,
    rows: usize,
    width: usize,
    norm: Option<(T, f32, bool)>,
) -> Vec<Draft> {
    let GateMatch { h, a, b, scale_a } = gm;
    let len = rows * width;
    let (with_norm, eps, w_bf16) = match norm {
        Some((_, e, bf)) => (true, e, bf),
        None => (false, 0.0, false),
    };
    let (h_src, stride_h, off_h) = peel_slice(tree, h, rows, width);

    // Fuse 4-input blend unless fg/mg feed matmul tanh epilogues.
    if let Some((ax, ay)) = peel_mul_pair(tree, a, len)
        && let Some((bx, by)) = peel_mul_pair(tree, b, len)
    {
        let fg_opt = if ax == h {
            Some(ay)
        } else if ay == h {
            Some(ax)
        } else {
            None
        };
        if let Some(fg_raw) = fg_opt
            && !is_matmul_tanh(tree, fg_raw)
            && !is_matmul_tanh(tree, by)
            && !is_matmul_tanh(tree, bx)
        {
            let (msg_raw, mg_raw) = (bx, by);
            let (mode, fg, mg) =
                match (peel_plain_tanh(tree, fg_raw), peel_plain_tanh(tree, mg_raw)) {
                    (Some(f), Some(g)) => (2u32, f, g),
                    _ => (1u32, fg_raw, mg_raw),
                };
            let (m_src, stride_m, off_m) = peel_slice(tree, msg_raw, rows, width);
            let mut reads4 = vec![h_src, m_src, fg, mg];
            if let Some((w, _, _)) = norm {
                reads4.push(w);
            }
            let spec4 = GateSpec {
                rows,
                width,
                stride_h,
                off_h,
                stride_m,
                off_m,
                scale_a,
                eps,
                mode,
                w_bf16,
                with_norm,
            };
            return vec![Draft::new(RocmGate(spec4), reads4, len)];
        }
    }

    if !with_norm && stride_h == width {
        return Vec::new();
    }
    let mut reads3 = vec![h_src, a, b];
    if let Some((w, _, _)) = norm {
        reads3.push(w);
    }
    let spec3 = GateSpec {
        rows,
        width,
        stride_h,
        off_h,
        stride_m: width,
        off_m: 0,
        scale_a,
        eps,
        mode: 0,
        w_bf16,
        with_norm,
    };
    vec![Draft::new(RocmGate(spec3), reads3, len)]
}

fn check_gate(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    if let Some(draft) = match_rms_concat(tree, at) {
        return Some(Ok(vec![draft]));
    }
    let node = tree.node(at);
    if node.form.name() != F32_FORM.name() {
        return None;
    }
    let width = *node.shape.last()?;
    let len = tree.elements(at);
    if width == 0 || len == 0 || !len.is_multiple_of(width) {
        return None;
    }
    let rows = len / width;

    if let Term::Stage(Stage::RmsNorm { eps }) = node.term {
        let &[inner, w] = node.args.as_slice() else {
            return None;
        };
        if tree.root(inner) || tree.elements(w) != width {
            return None;
        }
        let w_bf16 = match tree.node(w).form.name() {
            "f32" => false,
            "bf16" => true,
            _ => return None,
        };
        let gm = match_gate_expr(tree, inner, len)?;
        return Some(Ok(build_gate_drafts(
            tree,
            gm,
            rows,
            width,
            Some((w, eps, w_bf16)),
        )));
    }

    let gm = match_gate_expr(tree, at, len)?;
    let drafts = build_gate_drafts(tree, gm, rows, width, None);
    (!drafts.is_empty()).then_some(Ok(drafts))
}

rocm_rule!("rocm_gate", check = check_gate);
