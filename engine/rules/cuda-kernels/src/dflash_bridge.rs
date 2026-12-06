//! Fused CUDA KFly/DFlash bridge and refine rules.

use crate::kit::{flag_bf16, flag_bytes, form_bf16, kernel_file, target};
use tessera_graph::{Act, Op, Order, Select, Stage, View};
use tessera_lower::form::{Load as Stored, plain, writable};
use tessera_lower::{
    Arg, Compute, Draft, Extent, GUESS, Home, Kernel, Launch, Load, Needs, Shape, Step, T, Term,
    Tree, load_key,
};

pub(crate) const DB_THREADS: usize = 128;
const DB_WARPS: usize = DB_THREADS / 32;
pub(crate) const MAX_WIDTH: usize = (u32::MAX as usize) - DB_THREADS * 4;
pub(crate) const MAX_GRID_X: usize = (u32::MAX as usize) / DB_THREADS;
const MAX_DOT_M: usize = 32;
const MAX_DOT_N: usize = 64;

kernel_file! {
    file = "dflash_bridge.cu",
    rule = "cuda_dflash_bridge",
    check = check_dflash_bridge,
    concrete { db_threads: DB_THREADS = 128; }
}

const ENTRIES: [&str; 9] = [
    "cuda_dflash_codes",
    "cuda_dflash_rms",
    "cuda_dflash_gate",
    "cuda_dflash_refine_gate",
    "cuda_dflash_out",
    "cuda_dflash_gather_pred",
    "cuda_dflash_refine_norm",
    "cuda_dflash_dot",
    "cuda_dflash_gather_dot",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Kind {
    Codes,
    Rms,
    Gate,
    RefineGate,
    Out,
    GatherPred,
    RefineNorm,
    Dot,
    GatherDot,
}

impl Kind {
    fn entry(self) -> &'static str {
        ENTRIES[self as usize]
    }

    fn smem_bytes(self) -> usize {
        match self {
            Self::Codes | Self::Rms | Self::RefineNorm => DB_WARPS * 4,
            _ => 0,
        }
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.kind.entry(),
    sizes = [self.dims[0], self.dims[1], self.dims[2], self.dims[3]],
    work = self.work_elems(),
    guess = GUESS * 0.1,
    order = Order::PerConfig,
    accepts = db_accepts,
    emits = db_emits,
    needs = db_needs(self),
    source = PORT.source(self.tune, self.kind.entry()),
    launches = db_launches,
    load = db_load,
    load_key = load_key((
        self.kind,
        self.dims,
        self.vocab,
        self.first,
        self.f[0].to_bits(),
        self.f[1].to_bits(),
        self.flags,
        self.tune,
    )),
)]
struct DFlashBridge {
    kind: Kind,
    dims: [usize; 5],
    vocab: usize,
    first: usize,
    f: [f32; 2],
    flags: u8,
    tune: base::Tune,
}

impl DFlashBridge {
    fn work_elems(&self) -> usize {
        let [d0, d1, d2, d3, _] = self.dims;
        match self.kind {
            Kind::Codes | Kind::Out => d0 * d1 * d2,
            Kind::Rms => d0 * d1,
            Kind::Gate => d0 * (d1 - 1) * d2,
            Kind::RefineGate | Kind::GatherPred | Kind::RefineNorm => d0 * (d1 - 1) * d2 * d3,
            Kind::Dot | Kind::GatherDot => d0 * d1 * d2 * d3,
        }
    }

    fn grid_x(&self) -> usize {
        let [d0, d1, d2, d3, _] = self.dims;
        match self.kind {
            Kind::Codes => d0 * d1,
            Kind::Rms => d0,
            Kind::Gate => (d0 * (d1 - 1) * (d2 / 4)).div_ceil(DB_THREADS),
            Kind::RefineGate | Kind::GatherPred => {
                (d0 * (d1 - 1) * d2 * (d3 / 4)).div_ceil(DB_THREADS)
            }
            Kind::Out => (d0 * d1 * (d2 / 4)).div_ceil(DB_THREADS),
            Kind::RefineNorm => d0 * (d1 - 1) * d2,
            Kind::Dot | Kind::GatherDot => (d0 * d1 * d2).div_ceil(DB_WARPS),
        }
    }
}

fn db_needs(k: &DFlashBridge) -> Needs {
    PORT.module.needs(k.kind.smem_bytes(), DB_THREADS)
}

fn db_accepts(k: &DFlashBridge, i: usize, f: &dyn Stored) -> bool {
    match (k.kind, i) {
        (Kind::Codes | Kind::Rms | Kind::Dot | Kind::GatherDot, 0..=1) => {
            form_bf16(f) == Some(flag_bf16(k.flags, i as u8))
        }
        (Kind::Codes | Kind::GatherDot, 2) | (Kind::GatherPred, 1..=2) => f.name() == "u32",
        (Kind::Gate | Kind::RefineGate | Kind::RefineNorm, 0..=3) | (Kind::Out, 0..=2) => {
            form_bf16(f) == Some(flag_bf16(k.flags, i as u8))
        }
        (Kind::GatherPred, 0) => form_bf16(f) == Some(flag_bf16(k.flags, 0)),
        _ => false,
    }
}

fn db_emits(k: &DFlashBridge, f: &dyn Stored) -> bool {
    let bit = match k.kind {
        Kind::Codes | Kind::Rms | Kind::Dot | Kind::GatherDot => 2,
        Kind::Gate | Kind::RefineGate | Kind::RefineNorm => 4,
        Kind::Out => 3,
        Kind::GatherPred => 1,
    };
    form_bf16(f) == Some(flag_bf16(k.flags, bit))
}

fn db_launches(k: &DFlashBridge, step: &Step) -> Vec<Launch> {
    let n_in = match k.kind {
        Kind::Rms | Kind::Dot => 2,
        Kind::Codes | Kind::Out | Kind::GatherPred | Kind::GatherDot => 3,
        Kind::Gate | Kind::RefineGate | Kind::RefineNorm => 4,
    };
    let n_dims = match k.kind {
        Kind::Rms => 2,
        Kind::Codes | Kind::Gate | Kind::Out => 3,
        Kind::RefineGate | Kind::GatherPred | Kind::RefineNorm => 4,
        Kind::Dot | Kind::GatherDot => 5,
    };
    let mut args: Vec<Arg> = (0..n_in).map(|i| step.read(i)).collect();
    args.push(step.out());
    args.extend(k.dims[..n_dims].iter().map(|&d| Arg::count(d)));
    if matches!(k.kind, Kind::Codes | Kind::GatherPred | Kind::GatherDot) {
        args.extend([Arg::count(k.vocab), Arg::count(k.first)]);
    }
    match k.kind {
        Kind::Codes => args.extend([Arg::value(&k.f[0]), Arg::value(&k.f[1])]),
        Kind::GatherPred | Kind::RefineNorm => args.push(Arg::value(&k.f[0])),
        _ => {}
    }
    args.push(Arg::count(usize::from(k.flags)));
    vec![Launch {
        args,
        shape: Shape::grid((k.grid_x(), 1), DB_THREADS),
    }]
}

fn db_load(k: &DFlashBridge, _: usize) -> Option<Load> {
    let [d0, d1, d2, d3, d4] = k.dims;
    let b = |bit, n| flag_bytes(k.flags, bit, n);
    let step = |w: usize| w.div_ceil(DB_THREADS * 4) as f64;
    let (reads, written, trips) = match k.kind {
        Kind::Codes => {
            let e = d0 * d1 * d2;
            (
                vec![b(0, e), b(1, d0 * d2), (d0 * 4) as f64],
                b(2, e),
                step(d2),
            )
        }
        Kind::Rms => (vec![b(0, d0 * d1), b(1, d0 * d1)], b(2, d0), step(d1)),
        Kind::Gate => {
            let e = d0 * (d1 - 1) * d2;
            (vec![b(0, e), b(1, e), b(2, d2), b(3, e)], b(4, e), 1.0)
        }
        Kind::RefineGate => {
            let (e, r) = (d0 * (d1 - 1) * d2 * d3, d0 * (d1 - 1) * d3);
            (vec![b(0, r), b(1, e), b(2, d3), b(3, e)], b(4, e), 1.0)
        }
        Kind::Out => {
            let (e, tail) = (d0 * d1 * d2, d0 * (d1 - 1) * d2);
            (vec![b(0, e), b(1, d0 * (d1 - 1)), b(2, tail)], b(3, e), 1.0)
        }
        Kind::GatherPred => {
            let (e, pn) = (d0 * (d1 - 1) * d2 * d3, d0 * (d1 - 1) * d2);
            (
                vec![b(0, e), (d0 * 4) as f64, (pn * 4) as f64],
                b(1, e),
                1.0,
            )
        }
        Kind::RefineNorm => {
            let (e, r, p) = (d0 * (d1 - 1) * d2 * d3, d0 * (d1 - 1) * d3, d0 * (d1 - 1));
            (
                vec![b(0, r), b(1, p), b(2, e), b(3, d3)],
                b(4, e),
                2.0 * step(d3),
            )
        }
        Kind::Dot | Kind::GatherDot => {
            let mut r = vec![b(0, (d0 * d1) / d4.max(1) * d3), b(1, d0 * d2 * d3)];
            if k.kind == Kind::GatherDot {
                r.push((d0 * d2 * 4) as f64);
            }
            (r, b(2, d0 * d1 * d2), d3.div_ceil(128) as f64)
        }
    };
    Some(Load {
        threads: k.grid_x() * DB_THREADS,
        group: DB_THREADS,
        group_bytes: k.kind.smem_bytes() as f64,
        trips,
        reads,
        written,
        flight: DB_THREADS as f64,
        ..Load::default()
    })
}

/// Validates loop-wrap and launch-grid bounds for `dflash_bridge` kernels.
pub(crate) fn check_bridge_bounds(grid_x: usize, width: usize, counts: &[usize]) -> bool {
    width > 0
        && width <= MAX_WIDTH
        && width.is_multiple_of(4)
        && (1..=MAX_GRID_X).contains(&grid_x)
        && grid_x
            .checked_mul(DB_THREADS)
            .and_then(|t| u32::try_from(t).ok())
            .is_some()
        && counts.iter().all(|&v| u32::try_from(v).is_ok())
}

fn pack_flags(bits: &[bool]) -> u8 {
    bits.iter()
        .enumerate()
        .fold(0u8, |acc, (i, &b)| acc | (u8::from(b) << i))
}

fn all_fixed(tree: &Tree, t: T) -> bool {
    tree.node(t)
        .extents
        .iter()
        .all(|e| matches!(e, Extent::Fixed(_)))
}

fn peel_reshapes(tree: &Tree, mut t: T) -> T {
    let want = tree.node(t).form.name();
    while !tree.root(t)
        && matches!(tree.node(t).term, Term::Op(Op::View(View::Reshape(_))))
        && tree.node(tree.node(t).args[0]).form.name() == want
    {
        t = tree.node(t).args[0];
    }
    t
}

fn match_slice(tree: &Tree, t: T, want_axis: u32, want_start: usize, want_len: usize) -> Option<T> {
    let n = tree.node(t);
    let Term::Op(Op::View(View::Slice { axis, start, len })) = &n.term else {
        return None;
    };
    (*axis == want_axis
        && tree.eval(start)? as usize == want_start
        && tree.eval(len)? as usize == want_len
        && tree.node(n.args[0]).form.name() == n.form.name())
    .then_some(n.args[0])
}

/// Matches axis-1 `Permute([0,2,1]) -> Concat -> Permute([0,2,1])`.
fn match_join1(tree: &Tree, at: T) -> Option<(T, T, usize, usize, usize)> {
    let n = tree.node(at);
    let Term::Op(Op::View(View::Permute(ord))) = &n.term else {
        return None;
    };
    if ord.as_slice() != [0, 2, 1] || n.shape.len() != 3 || !all_fixed(tree, at) {
        return None;
    }
    let cat = n.args[0];
    if tree.root(cat)
        || tree.node(cat).term != Term::Op(Op::View(View::Concat))
        || tree.node(cat).args.len() != 2
        || tree.node(cat).form.name() != n.form.name()
    {
        return None;
    }
    let [pa, pb] = [tree.node(cat).args[0], tree.node(cat).args[1]];
    let ok = |p: T| {
        !tree.root(p)
            && matches!(&tree.node(p).term, Term::Op(Op::View(View::Permute(o))) if o.as_slice() == [0, 2, 1])
            && tree.node(p).form.name() == n.form.name()
            && tree.node(tree.node(p).args[0]).form.name() == n.form.name()
    };
    let (a, b) = (ok(pa) && ok(pb)).then(|| (tree.node(pa).args[0], tree.node(pb).args[0]))?;
    Some((a, b, n.shape[0], n.shape[1], n.shape[2]))
}

/// Matches `reshape([P,B,W]).slice(1, start, B-1)`.
fn match_slice_b(tree: &Tree, t: T, want_start: usize) -> Option<(T, usize, usize, usize)> {
    let sl_t = peel_reshapes(tree, t);
    if tree.root(sl_t) {
        return None;
    }
    let sl = tree.node(sl_t);
    let Term::Op(Op::View(View::Slice { axis: 1, start, .. })) = &sl.term else {
        return None;
    };
    if tree.eval(start)? as usize != want_start || sl.shape.len() != 3 {
        return None;
    }
    let inner = sl.args[0];
    if tree.node(inner).form.name() != sl.form.name()
        || tree.node(inner).shape.len() != 3
        || !all_fixed(tree, inner)
    {
        return None;
    }
    let [picks, block, width] = tree.node(inner).shape[..] else {
        return None;
    };
    if block < 2 || sl.shape != [picks, block - 1, width] {
        return None;
    }
    let src = peel_reshapes(tree, inner);
    let total = picks.checked_mul(block)?.checked_mul(width)?;
    (tree.elements(src) == total).then_some((src, picks, block, width))
}

/// Matches `slice(1, 1, B-1)` followed by `expand(1, k)`.
fn match_tail_k(tree: &Tree, t: T) -> Option<(T, usize, usize, usize, usize)> {
    let exp_t = peel_reshapes(tree, t);
    if tree.root(exp_t) {
        return None;
    }
    let exp = tree.node(exp_t);
    if !matches!(exp.term, Term::Op(Op::View(View::Expand { axis: 1, .. })))
        || exp.shape.len() != 3
        || !matches!(exp.extents[1], Extent::Fixed(_))
    {
        return None;
    }
    let (k, inner) = (exp.shape[1], exp.args[0]);
    if tree.node(inner).form.name() != exp.form.name() {
        return None;
    }
    let (src, picks, block, width) = match_slice_b(tree, inner, 1)?;
    let pn = picks.checked_mul(block - 1)?;
    (k > 0 && exp.shape == [pn, k, width]).then_some((src, picks, block, k, width))
}

fn match_gather(tree: &Tree, t: T) -> Option<(T, T, usize, usize)> {
    let g_t = peel_reshapes(tree, t);
    let g = tree.node(g_t);
    if g.term != Term::Op(Op::Select(Select::Gather)) || g.args.len() != 2 {
        return None;
    }
    let (tbl, ids) = (g.args[0], g.args[1]);
    if matches!(tree.node(tbl).term, Term::Op(Op::Append(_)))
        || tree.node(ids).form.name() != "u32"
        || tree.node(tbl).shape.len() != 2
        || tree.node(tbl).form.name() != g.form.name()
    {
        return None;
    }
    let first = tree.share(tbl).and_then(|s| s.first_axis0()).unwrap_or(0);
    Some((tbl, ids, tree.node(tbl).shape[0], first))
}

struct Matched {
    kind: Kind,
    reads: Vec<T>,
    out_len: usize,
    dims: [usize; 5],
    vocab: usize,
    first: usize,
    f: [f32; 2],
    flags: u8,
    width: usize,
    rows_hint: usize,
    aux_bound: usize,
}

impl Matched {
    fn new(
        kind: Kind,
        reads: Vec<T>,
        out_len: usize,
        dims: [usize; 5],
        flags: u8,
        width: usize,
        rows_hint: usize,
    ) -> Self {
        Self {
            kind,
            reads,
            out_len,
            dims,
            vocab: 0,
            first: 0,
            f: [0.0, 0.0],
            flags,
            width,
            rows_hint,
            aux_bound: 0,
        }
    }

    fn with_table(mut self, vocab: usize, first: usize) -> Self {
        (self.vocab, self.first) = (vocab, first);
        self
    }

    fn with_floats(mut self, f0: f32, f1: f32) -> Self {
        self.f = [f0, f1];
        self
    }

    fn with_aux(mut self, aux_bound: usize) -> Self {
        self.aux_bound = aux_bound;
        self
    }
}

fn match_codes(tree: &Tree, at: T) -> Option<Matched> {
    let (a, b, picks, block, width) = match_join1(tree, at)?;
    if block < 2 || tree.root(a) || tree.root(b) {
        return None;
    }
    let pb = picks.checked_mul(block)?;
    let out_len = pb.checked_mul(width)?;
    let a_node = tree.node(a);
    let Term::Stage(Stage::Scale(scale)) = a_node.term else {
        return None;
    };
    if !scale.is_finite() || tree.root(a_node.args[0]) {
        return None;
    }
    let a_r = match_slice(tree, a_node.args[0], 1, 0, 1)?;
    let (cb, toks, vocab, first) = match_gather(tree, a_r)?;
    let b_in = match_slice(tree, b, 1, 1, block - 1)?;
    if tree.node(cb).shape[1] != width
        || tree.elements(toks) != pb
        || tree.node(a_r).shape != [picks, block, width]
        || tree.node(b_in).shape != [picks, block, width]
    {
        return None;
    }
    let rms_t = peel_reshapes(tree, b_in);
    if tree.root(rms_t)
        || tree.node(rms_t).form.name() != tree.node(at).form.name()
        || tree.node(rms_t).shape.last() != Some(&width)
    {
        return None;
    }
    let Term::Stage(Stage::Rms { eps }) = tree.node(rms_t).term else {
        return None;
    };
    let proj_in = tree.node(rms_t).args[0];
    if !eps.is_finite() || eps < 0.0 || tree.elements(proj_in) != out_len {
        return None;
    }
    let flags = pack_flags(&[
        form_bf16(tree.node(proj_in).form)?,
        form_bf16(tree.node(cb).form)?,
        form_bf16(writable(tree.node(at).form))?,
    ]);
    let d = [picks, block, width, 0, 0];
    let m = Matched::new(
        Kind::Codes,
        vec![proj_in, cb, toks],
        out_len,
        d,
        flags,
        width,
        pb,
    );
    Some(
        m.with_table(vocab, first)
            .with_floats(eps, scale)
            .with_aux(pb),
    )
}

fn match_rms(tree: &Tree, at: T) -> Option<Matched> {
    let n = tree.node(at);
    if n.term != Term::Op(Op::Mean(1)) {
        return None;
    }
    let mul_t = n.args[0];
    if tree.root(mul_t) || tree.node(mul_t).term != Term::Stage(Stage::Mul) {
        return None;
    }
    let mul = tree.node(mul_t);
    let [rows, width] = mul.shape[..] else {
        return None;
    };
    let [a, b] = mul.args[..] else { return None };
    let is_rms = |r: T, x: T| {
        matches!(tree.node(r).term, Term::Stage(Stage::Rms { .. }))
            && tree.node(r).args.first() == Some(&x)
    };
    if tree.node(a).shape != [rows, width]
        || tree.node(b).shape != [rows, width]
        || !(is_rms(a, b) || is_rms(b, a))
    {
        return None;
    }
    let flags = pack_flags(&[
        form_bf16(tree.node(a).form)?,
        form_bf16(tree.node(b).form)?,
        form_bf16(writable(n.form))?,
        form_bf16(mul.form)?,
    ]);
    let d = [rows, width, 0, 0, 0];
    Some(Matched::new(
        Kind::Rms,
        vec![a, b],
        rows,
        d,
        flags,
        width,
        rows,
    ))
}

fn match_bias_sigmoid(tree: &Tree, sig_t: T) -> Option<(T, T, T, usize, [bool; 3])> {
    let sig = tree.node(sig_t);
    if sig.term != Term::Stage(Stage::Act(Act::Sigmoid)) {
        return None;
    }
    let sig_bf16 = form_bf16(sig.form)?;
    let add2_t = sig.args[0];
    if tree.root(add2_t) || tree.node(add2_t).term != Term::Stage(Stage::Add) {
        return None;
    }
    let add2 = tree.node(add2_t);
    let add2_bf16 = form_bf16(add2.form)?;
    let rank = *sig.shape.last()?;
    let (add1_t, bias) = match (
        tree.node(add2.args[0]).shape.as_slice(),
        tree.node(add2.args[1]).shape.as_slice(),
    ) {
        (_, sb) if sb == [rank] => (add2.args[0], add2.args[1]),
        (sa, _) if sa == [rank] => (add2.args[1], add2.args[0]),
        _ => return None,
    };
    if tree.root(add1_t) || tree.node(add1_t).term != Term::Stage(Stage::Add) {
        return None;
    }
    let add1 = tree.node(add1_t);
    let add1_bf16 = form_bf16(add1.form)?;
    let [x0, x1] = add1.args[..] else {
        return None;
    };
    if tree.node(x0).shape != add2.shape || tree.node(x1).shape != add2.shape {
        return None;
    }
    Some((x0, x1, bias, rank, [add1_bf16, add2_bf16, sig_bf16]))
}

fn match_gate(tree: &Tree, at: T) -> Option<Matched> {
    let n = tree.node(at);
    if n.term != Term::Stage(Stage::Mul) || n.args.len() != 2 {
        return None;
    }
    let [a, b] = n.args[..] else { return None };
    let out_f = form_bf16(writable(n.form))?;
    for (sig_t, v_t) in [(a, b), (b, a)] {
        if tree.root(sig_t) || tree.node(sig_t).shape != tree.node(v_t).shape {
            continue;
        }
        let Some((x0, x1, bias, br, mid)) = match_bias_sigmoid(tree, sig_t) else {
            continue;
        };
        let bias_f = form_bf16(plain(tree.node(bias).form))?;
        if let Some((v, vp, vb, vw)) = match_slice_b(tree, v_t, 0) {
            for (q_sl, s_sl) in [(x0, x1), (x1, x0)] {
                let (Some((q, qp, qb, qw)), Some((s, sp, sb, sw))) =
                    (match_slice_b(tree, q_sl, 1), match_slice_b(tree, s_sl, 0))
                else {
                    continue;
                };
                if br != qw || (qp, qb, qw) != (vp, vb, vw) || (sp, sb, sw) != (vp, vb, vw) {
                    continue;
                }
                let (pb, pn) = (qp.checked_mul(qb)?, qp.checked_mul(qb - 1)?);
                let out_len = pn.checked_mul(qw)?;
                let flags = pack_flags(&[
                    form_bf16(tree.node(q).form)?,
                    form_bf16(tree.node(s).form)?,
                    bias_f,
                    form_bf16(tree.node(v).form)?,
                    out_f,
                    mid[0],
                    mid[1],
                    mid[2],
                ]);
                let m = Matched::new;
                let d = [qp, qb, qw, 0, 0];
                return Some(
                    m(Kind::Gate, vec![q, s, bias, v], out_len, d, flags, qw, pn).with_aux(pb),
                );
            }
        }
        for (q_tk, s) in [(x0, x1), (x1, x0)] {
            let Some((q, picks, block, k, rank)) = match_tail_k(tree, q_tk) else {
                continue;
            };
            let pb = picks.checked_mul(block)?;
            let rows = picks.checked_mul(block - 1)?.checked_mul(k)?;
            let out_len = rows.checked_mul(rank)?;
            if br != rank || tree.elements(s) != out_len || tree.elements(v_t) != out_len {
                continue;
            }
            let flags = pack_flags(&[
                form_bf16(tree.node(q).form)?,
                form_bf16(tree.node(s).form)?,
                bias_f,
                form_bf16(tree.node(v_t).form)?,
                out_f,
                mid[0],
                mid[1],
                mid[2],
            ]);
            let d = [picks, block, k, rank, 0];
            let m = Matched::new;
            return Some(
                m(
                    Kind::RefineGate,
                    vec![q, s, bias, v_t],
                    out_len,
                    d,
                    flags,
                    rank,
                    rows,
                )
                .with_aux(pb),
            );
        }
    }
    None
}

/// Matches `Mul(Expand(rms, axis), delta)` for residual updates.
fn match_rms_mul(
    tree: &Tree,
    prod_t: T,
    exp_axis: u32,
    exp_shape: &[usize],
    delta_len: usize,
) -> Option<(T, T, &'static dyn Stored)> {
    if tree.root(prod_t) || tree.node(prod_t).term != Term::Stage(Stage::Mul) {
        return None;
    }
    let prod = tree.node(prod_t);
    let [m0, m1] = prod.args[..] else {
        return None;
    };
    for (rms_exp, delta) in [(m0, m1), (m1, m0)] {
        if tree.root(rms_exp) || tree.elements(delta) != delta_len {
            continue;
        }
        let re = tree.node(rms_exp);
        if matches!(&re.term, Term::Op(Op::View(View::Expand { axis, .. })) if *axis == exp_axis)
            && re.shape == exp_shape
            && tree.node(re.args[0]).form.name() == re.form.name()
        {
            return Some((re.args[0], delta, prod.form));
        }
    }
    None
}

fn match_bridge_out(tree: &Tree, at: T) -> Option<Matched> {
    let (a, b, picks, block, hidden) = match_join1(tree, at)?;
    if block < 2 || tree.root(a) || tree.root(b) {
        return None;
    }
    let pb = picks.checked_mul(block)?;
    let out_len = pb.checked_mul(hidden)?;
    let tail_rows = picks.checked_mul(block - 1)?;
    let tail_len = tail_rows.checked_mul(hidden)?;
    let raw = peel_reshapes(tree, match_slice(tree, a, 1, 0, 1)?);
    let add_t = peel_reshapes(tree, b);
    if tree.elements(raw) != out_len
        || tree.root(add_t)
        || tree.node(add_t).term != Term::Stage(Stage::Add)
    {
        return None;
    }
    let [x0, x1] = tree.node(add_t).args[..] else {
        return None;
    };
    for (raw_sl, prod_t) in [(x0, x1), (x1, x0)] {
        let Some((raw_b, rp, rb, rh)) = match_slice_b(tree, raw_sl, 1) else {
            continue;
        };
        if raw_b != raw || (rp, rb, rh) != (picks, block, hidden) {
            continue;
        }
        let Some((rms_in, delta, prod_form)) =
            match_rms_mul(tree, prod_t, 1, &[tail_rows, hidden], tail_len)
        else {
            continue;
        };
        let Some((rms, sp, sb, sw)) = match_slice_b(tree, rms_in, 1) else {
            continue;
        };
        if (sp, sb, sw) != (picks, block, 1) {
            continue;
        }
        let flags = pack_flags(&[
            form_bf16(tree.node(raw).form)?,
            form_bf16(tree.node(rms).form)?,
            form_bf16(tree.node(delta).form)?,
            form_bf16(writable(tree.node(at).form))?,
            form_bf16(prod_form)?,
        ]);
        let d = [picks, block, hidden, 0, 0];
        return Some(
            Matched::new(
                Kind::Out,
                vec![raw, rms, delta],
                out_len,
                d,
                flags,
                hidden,
                pb,
            )
            .with_aux(pb),
        );
    }
    None
}

fn match_gather_pred(tree: &Tree, at: T) -> Option<Matched> {
    let n = tree.node(at);
    let (join_t, scale, has_scale) = match n.term {
        Term::Stage(Stage::Scale(s)) if s.is_finite() => (peel_reshapes(tree, n.args[0]), s, true),
        _ => (at, 1.0f32, false),
    };
    if has_scale && tree.root(join_t) {
        return None;
    }
    let (a, b, picks, n_steps, kw) = match_join1(tree, join_t)?;
    if n_steps < 2 || tree.root(a) || tree.root(b) {
        return None;
    }
    let a_exp_t = peel_reshapes(tree, a);
    if tree.root(a_exp_t) {
        return None;
    }
    let a_exp = tree.node(a_exp_t);
    if !matches!(a_exp.term, Term::Op(Op::View(View::Expand { axis: 1, .. })))
        || a_exp.shape.len() != 3
    {
        return None;
    }
    let (k, width) = (a_exp.shape[1], a_exp.shape[2]);
    if k == 0 || width == 0 || k.checked_mul(width) != Some(kw) {
        return None;
    }
    let a_sl = a_exp.args[0];
    if tree.root(a_sl) || tree.node(a_sl).form.name() != a_exp.form.name() {
        return None;
    }
    let a_r = match_slice(tree, a_sl, 1, 0, 1)?;
    let block = *tree.node(a_r).shape.get(1)?;
    if block != n_steps + 1 {
        return None;
    }
    let pb = picks.checked_mul(block)?;
    let rows = picks.checked_mul(n_steps)?.checked_mul(k)?;
    let out_len = picks.checked_mul(n_steps)?.checked_mul(kw)?;
    let (tbl_a, block_tokens, vocab, first) = match_gather(tree, a_r)?;
    if tree.node(tbl_a).shape[1] != width
        || tree.elements(block_tokens) != pb
        || tree.node(join_t).form.name() != tree.node(tbl_a).form.name()
    {
        return None;
    }
    let (tbl_b, cands_flat, _, _) = match_gather(tree, match_slice(tree, b, 1, 0, n_steps - 1)?)?;
    if tbl_b != tbl_a || tree.elements(cands_flat) != rows {
        return None;
    }
    let flags = pack_flags(&[
        form_bf16(tree.node(tbl_a).form)?,
        form_bf16(writable(n.form))?,
        has_scale,
    ]);
    let d = [picks, block, k, width, 0];
    let reads = vec![tbl_a, block_tokens, cands_flat];
    Some(
        Matched::new(Kind::GatherPred, reads, out_len, d, flags, width, rows)
            .with_table(vocab, first)
            .with_floats(scale, 0.0)
            .with_aux(pb),
    )
}

fn match_refine_norm(tree: &Tree, at: T) -> Option<Matched> {
    let n = tree.node(at);
    let Term::Stage(Stage::RmsNorm { eps }) = n.term else {
        return None;
    };
    if !eps.is_finite() || eps < 0.0 || n.args.len() != 2 {
        return None;
    }
    let (add_t, norm_w) = (n.args[0], n.args[1]);
    if tree.root(add_t) || tree.node(add_t).term != Term::Stage(Stage::Add) {
        return None;
    }
    let add = tree.node(add_t);
    let [x0, x1] = add.args[..] else { return None };
    for (raw_tk, prod_t) in [(x0, x1), (x1, x0)] {
        let Some((raw, picks, block, k, hidden)) = match_tail_k(tree, raw_tk) else {
            continue;
        };
        if tree.node(norm_w).shape.as_slice() != [hidden] {
            continue;
        }
        let pb = picks.checked_mul(block)?;
        let tail_rows = picks.checked_mul(block - 1)?;
        let rows = tail_rows.checked_mul(k)?;
        let out_len = rows.checked_mul(hidden)?;
        let Some((rms_in, delta, prod_form)) =
            match_rms_mul(tree, prod_t, 2, &[tail_rows, k, hidden], out_len)
        else {
            continue;
        };
        let Some((rms, sp, sb, sk, sw)) = match_tail_k(tree, rms_in) else {
            continue;
        };
        if (sp, sb, sk, sw) != (picks, block, k, 1) {
            continue;
        }
        let flags = pack_flags(&[
            form_bf16(tree.node(raw).form)?,
            form_bf16(tree.node(rms).form)?,
            form_bf16(tree.node(delta).form)?,
            form_bf16(plain(tree.node(norm_w).form))?,
            form_bf16(writable(n.form))?,
            form_bf16(prod_form)?,
            form_bf16(add.form)?,
        ]);
        let d = [picks, block, k, hidden, 0];
        let reads = vec![raw, rms, delta, norm_w];
        return Some(
            Matched::new(Kind::RefineNorm, reads, out_len, d, flags, hidden, rows)
                .with_floats(eps, 0.0)
                .with_aux(pb),
        );
    }
    None
}

fn match_batched_dot(tree: &Tree, at: T) -> Option<Matched> {
    let node = tree.node(at);
    if node.term != Term::Op(Op::Matmul)
        || node.args.len() != 2
        || tree.compute_at(at) == Compute::Exact
    {
        return None;
    }
    let (x, w) = (node.args[0], node.args[1]);
    let wn = tree.node(w);
    if (matches!(wn.term, Term::Op(Op::Select(_))) && !tree.appends(wn.args[0]))
        || wn.shape.len() != 3
        || tree.node(x).shape.len() != 3
    {
        return None;
    }
    let [batches, n, k] = wn.shape[..] else {
        return None;
    };
    if batches == 0
        || n == 0
        || k == 0
        || tree.node(x).shape[2] != k
        || node.shape.last() != Some(&n)
    {
        return None;
    }
    let nk = n.checked_mul(k)?;
    let (len, x_len, w_len) = (tree.elements(at), tree.elements(x), tree.elements(w));
    if !len.is_multiple_of(n) || !x_len.is_multiple_of(k) || w_len != batches.checked_mul(nk)? {
        return None;
    }
    let (rows, x_rows) = (len / n, x_len / k);
    if !rows.is_multiple_of(batches) || x_rows == 0 || !rows.is_multiple_of(x_rows) {
        return None;
    }
    let (m, x_div) = (rows / batches, rows / x_rows);
    let ok_x = (x_div == 1 && tree.node(x).shape[0] == batches) || (x_rows == 1 && m == 1);
    if m == 0 || m > MAX_DOT_M || n > MAX_DOT_N || !ok_x {
        return None;
    }
    let bn = batches.checked_mul(n)?;
    let (xf, of) = (
        form_bf16(tree.node(x).form)?,
        form_bf16(writable(node.form))?,
    );
    let d = [batches, m, n, k, x_div];
    let w_inner = peel_reshapes(tree, w);
    if !tree.root(w_inner)
        && let Some((table, ids, vocab, first)) = match_gather(tree, w_inner)
        && tree.node(table).shape[1] == k
        && tree.elements(ids) == bn
        && let Some(tf) = form_bf16(tree.node(table).form)
    {
        let flags = pack_flags(&[xf, tf, of]);
        let reads = vec![x, table, ids];
        return Some(
            Matched::new(Kind::GatherDot, reads, len, d, flags, k, rows)
                .with_table(vocab, first)
                .with_aux(bn),
        );
    }
    if matches!(
        wn.term,
        Term::Leaf(Home::Weight(_) | Home::Part(..))
            | Term::Op(Op::View(View::Permute(_) | View::Slice { .. }))
    ) {
        return None;
    }
    let flags = pack_flags(&[xf, form_bf16(wn.form)?, of]);
    Some(Matched::new(Kind::Dot, vec![x, w], len, d, flags, k, rows).with_aux(bn))
}

fn check_dflash_bridge(
    tree: &Tree,
    at: T,
    port: &'static base::Port,
) -> Option<Result<Vec<Draft>, String>> {
    let m = match_codes(tree, at)
        .or_else(|| match_rms(tree, at))
        .or_else(|| match_gate(tree, at))
        .or_else(|| match_bridge_out(tree, at))
        .or_else(|| match_gather_pred(tree, at))
        .or_else(|| match_refine_norm(tree, at))
        .or_else(|| match_batched_dot(tree, at))?;
    let ok = all_fixed(tree, at) && m.reads.iter().all(|&r| all_fixed(tree, r));
    if !ok {
        return None;
    }
    let k = DFlashBridge {
        kind: m.kind,
        dims: m.dims,
        vocab: m.vocab,
        first: m.first,
        f: m.f,
        flags: m.flags,
        tune: port.tune(&tree.knobs, &target(tree, m.rows_hint)),
    };
    let d = m.dims;
    let c = [
        d[0],
        d[1],
        d[2],
        d[3],
        d[4],
        m.vocab,
        m.first,
        m.out_len,
        m.rows_hint,
        m.aux_bound,
    ];
    check_bridge_bounds(k.grid_x(), m.width, &c)
        .then(|| Ok(vec![Draft::new(k, m.reads, m.out_len)]))
}
