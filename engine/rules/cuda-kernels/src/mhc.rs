//! Fused 4-stream mHC Sinkhorn and mix kernels.

use base::Tune;
use tessera_device::{Backend, needs};
use tessera_graph::{Op, Order, Stage, View};
use tessera_lower::form::{Load as Stored, writable};
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Ops, Shape, Step, T, Term, Tree, load_key,
};

fn plain_f32_or_bf16(form: &dyn Stored) -> Option<bool> {
    match form.name() {
        "f32" => Some(false),
        "bf16" => Some(true),
        _ => None,
    }
}

fn form_matches(is_bf16: bool, form: &dyn Stored) -> bool {
    plain_f32_or_bf16(form) == Some(is_bf16)
}

fn strip_reshapes(tree: &Tree, mut t: T) -> T {
    while !tree.root(t) && matches!(tree.node(t).term, Term::Op(Op::View(View::Reshape(_)))) {
        t = tree.node(t).args[0];
    }
    t
}

fn is_swap_last2(order: &[u32], rank: usize) -> bool {
    if order.len() != rank || rank < 2 {
        return false;
    }
    for (i, &ax) in order.iter().enumerate().take(rank - 2) {
        if ax as usize != i {
            return false;
        }
    }
    order[rank - 2] as usize == rank - 1 && order[rank - 1] as usize == rank - 2
}

#[derive(Clone, Copy, Debug)]
enum MhcKind {
    Sinkhorn {
        rows: usize,
        iters: usize,
        eps: f32,
        in_bf16: bool,
        out_bf16: bool,
    },
    PostMix {
        rows: usize,
        dim: usize,
        h_bf16: bool,
        y_bf16: bool,
        p_bf16: bool,
        c_bf16: bool,
        o_bf16: bool,
    },
    ScaleBias {
        rows: usize,
        p_bf16: bool,
        s_bf16: bool,
        b_bf16: bool,
        o_bf16: bool,
    },
}

/// Fused 4-stream mHC Sinkhorn, post-mix, or scale-bias kernel.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = Mhc::NAMES[self.kind_idx()],
    sizes = self.sizes(),
    work = self.work(),
    guess = GUESS * 0.1,
    order = Order::PerConfig,
    accepts = mhc_accepts,
    emits = mhc_emits,
    needs = needs(Backend::Cuda, 0, self.threads()),
    source = self.port.source(self.tune, Mhc::ENTRIES[self.kind_idx()]),
    launches = mhc_launches,
    load = mhc_load,
    load_key = self.key(),
)]
struct Mhc {
    kind: MhcKind,
    port: &'static base::Port,
    tune: Tune,
}

impl Mhc {
    const NAMES: [&'static str; 3] = [
        "cuda_mhc_sinkhorn",
        "cuda_mhc_post_mix",
        "cuda_mhc_scale_bias",
    ];
    const ENTRIES: [&'static str; 3] = [
        "tessera_mhc_sinkhorn",
        "tessera_mhc_post_mix",
        "tessera_mhc_scale_bias",
    ];
    fn kind_idx(&self) -> usize {
        match self.kind {
            MhcKind::Sinkhorn { .. } => 0,
            MhcKind::PostMix { .. } => 1,
            MhcKind::ScaleBias { .. } => 2,
        }
    }

    fn sizes(&self) -> [usize; 2] {
        match self.kind {
            MhcKind::Sinkhorn { rows, iters, .. } => [rows, iters],
            MhcKind::PostMix { rows, dim, .. } => [rows, dim],
            MhcKind::ScaleBias { rows, .. } => [rows, 24],
        }
    }

    fn work(&self) -> usize {
        match self.kind {
            MhcKind::Sinkhorn { rows, iters, .. } => rows * 16 * iters,
            MhcKind::PostMix { rows, dim, .. } => rows * 4 * dim,
            MhcKind::ScaleBias { rows, .. } => rows * 24 * 2,
        }
    }

    fn threads(&self) -> usize {
        match self.kind {
            MhcKind::Sinkhorn { .. } => 128,
            MhcKind::PostMix { .. } | MhcKind::ScaleBias { .. } => 256,
        }
    }

    fn key(&self) -> u64 {
        match self.kind {
            MhcKind::Sinkhorn {
                rows,
                iters,
                in_bf16,
                out_bf16,
                ..
            } => load_key((0u8, rows, iters, in_bf16, out_bf16)),
            MhcKind::PostMix {
                rows,
                dim,
                h_bf16,
                y_bf16,
                p_bf16,
                c_bf16,
                o_bf16,
            } => load_key((1u8, rows, dim, h_bf16, y_bf16, p_bf16, c_bf16, o_bf16)),
            MhcKind::ScaleBias {
                rows,
                p_bf16,
                s_bf16,
                b_bf16,
                o_bf16,
            } => load_key((2u8, rows, p_bf16, s_bf16, b_bf16, o_bf16)),
        }
    }
}

fn mhc_accepts(k: &Mhc, input: usize, form: &dyn Stored) -> bool {
    match (k.kind, input) {
        (MhcKind::Sinkhorn { in_bf16, .. }, 0) => form_matches(in_bf16, form),
        (MhcKind::PostMix { h_bf16, .. }, 0) => form_matches(h_bf16, form),
        (MhcKind::PostMix { y_bf16, .. }, 1) => form_matches(y_bf16, form),
        (MhcKind::PostMix { p_bf16, .. }, 2) => form_matches(p_bf16, form),
        (MhcKind::PostMix { c_bf16, .. }, 3) => form_matches(c_bf16, form),
        (MhcKind::ScaleBias { p_bf16, .. }, 0) => form_matches(p_bf16, form),
        (MhcKind::ScaleBias { s_bf16, .. }, 1) => form_matches(s_bf16, form),
        (MhcKind::ScaleBias { b_bf16, .. }, 2) => form_matches(b_bf16, form),
        _ => false,
    }
}

fn mhc_emits(k: &Mhc, form: &dyn Stored) -> bool {
    let out_bf16 = match k.kind {
        MhcKind::Sinkhorn { out_bf16, .. }
        | MhcKind::PostMix {
            o_bf16: out_bf16, ..
        }
        | MhcKind::ScaleBias {
            o_bf16: out_bf16, ..
        } => out_bf16,
    };
    form_matches(out_bf16, form)
}

fn mhc_load(k: &Mhc, _: usize) -> Option<Load> {
    let b = |bf16: bool| if bf16 { 2.0 } else { 4.0 };
    match k.kind {
        MhcKind::Sinkhorn {
            rows,
            iters,
            in_bf16,
            out_bf16,
            ..
        } => {
            let elems = (rows * 16) as f64;
            Some(Load {
                threads: rows.div_ceil(8) * 128,
                group: 128,
                trips: iters as f64,
                trip: Ops {
                    float: 8.0,
                    special: 2.0,
                    ..Ops::default()
                },
                reads: vec![elems * b(in_bf16)],
                written: elems * b(out_bf16),
                flight: 16.0,
                ..Load::default()
            })
        }
        MhcKind::PostMix {
            rows,
            dim,
            h_bf16,
            y_bf16,
            o_bf16,
            ..
        } => {
            let h_bytes = (rows * 4 * dim) as f64 * b(h_bf16);
            let y_bytes = (rows * dim) as f64 * b(y_bf16);
            let o_bytes = (rows * 4 * dim) as f64 * b(o_bf16);
            let work_threads = rows * (dim / 4);
            Some(Load {
                threads: work_threads.div_ceil(256) * 256,
                group: 256,
                trips: 4.0,
                trip: Ops {
                    loads: 2.0,
                    stores: 1.0,
                    float: 20.0,
                    width: 4.0,
                    ..Ops::default()
                },
                reads: vec![h_bytes + y_bytes],
                written: o_bytes,
                flight: 32.0,
                ..Load::default()
            })
        }
        MhcKind::ScaleBias { rows, .. } => {
            let total = (rows * 24).max(1);
            Some(Load {
                threads: total.div_ceil(256) * 256,
                group: 256,
                trips: 1.0,
                trip: Ops {
                    float: 2.0,
                    ..Ops::default()
                },
                reads: vec![(total * 2) as f64],
                written: (total * 2) as f64,
                flight: 8.0,
                ..Load::default()
            })
        }
    }
}

fn mhc_launches(k: &Mhc, step: &Step) -> Vec<Launch> {
    match k.kind {
        MhcKind::Sinkhorn {
            rows,
            iters,
            eps,
            in_bf16,
            out_bf16,
        } => vec![Launch {
            args: vec![
                step.read(0),
                step.out(),
                Arg::count(rows),
                Arg::count(iters),
                Arg::value(&eps),
                Arg::count(usize::from(in_bf16)),
                Arg::count(usize::from(out_bf16)),
            ],
            shape: Shape::Grid {
                across: rows.div_ceil(8).max(1),
                down: 1,
                threads: 128,
            },
        }],
        MhcKind::PostMix {
            rows,
            dim,
            h_bf16,
            y_bf16,
            p_bf16,
            c_bf16,
            o_bf16,
        } => {
            let total = rows * (dim / 4);
            vec![Launch {
                args: vec![
                    step.read(0),
                    step.read(1),
                    step.read(2),
                    step.read(3),
                    step.out(),
                    Arg::count(rows),
                    Arg::count(dim),
                    Arg::count(usize::from(h_bf16)),
                    Arg::count(usize::from(y_bf16)),
                    Arg::count(usize::from(p_bf16)),
                    Arg::count(usize::from(c_bf16)),
                    Arg::count(usize::from(o_bf16)),
                ],
                shape: Shape::Grid {
                    across: total.div_ceil(256).max(1),
                    down: 1,
                    threads: 256,
                },
            }]
        }
        MhcKind::ScaleBias {
            rows,
            p_bf16,
            s_bf16,
            b_bf16,
            o_bf16,
        } => {
            let total = (rows * 24).max(1);
            vec![Launch {
                args: vec![
                    step.read(0),
                    step.read(1),
                    step.read(2),
                    step.out(),
                    Arg::count(rows),
                    Arg::count(usize::from(p_bf16)),
                    Arg::count(usize::from(s_bf16)),
                    Arg::count(usize::from(b_bf16)),
                    Arg::count(usize::from(o_bf16)),
                ],
                shape: Shape::Grid {
                    across: total.div_ceil(256),
                    down: 1,
                    threads: 256,
                },
            }]
        }
    }
}

fn propose_sinkhorn(
    tree: &Tree,
    at: T,
    port: &'static base::Port,
    tune: Tune,
) -> Option<Vec<Draft>> {
    let end = tree.node(at);
    if end.term != Term::Stage(Stage::UnitSum) {
        return None;
    }
    let rank = end.shape.len();
    if rank < 2 || end.shape[rank - 2] != 4 || end.shape[rank - 1] != 4 {
        return None;
    }
    let out_bf16 = plain_f32_or_bf16(writable(end.form))?;

    // Walk backwards through alternating UnitSum <- Permute(swap last 2).
    let mut cur = at;
    let mut unit_steps = 0usize;
    loop {
        let n = tree.node(cur);
        if n.term != Term::Stage(Stage::UnitSum) {
            break;
        }
        if cur != at && tree.root(cur) {
            return None;
        }
        unit_steps += 1;
        let perm = n.args[0];
        if tree.root(perm) {
            return None;
        }
        let pn = tree.node(perm);
        let Term::Op(Op::View(View::Permute(order))) = &pn.term else {
            return None;
        };
        if !is_swap_last2(order, rank) {
            return None;
        }
        cur = pn.args[0];
    }
    if unit_steps == 0 || unit_steps.is_multiple_of(2) {
        return None;
    }
    let iters = unit_steps.div_ceil(2);

    if tree.root(cur) {
        return None;
    }
    let Term::Stage(Stage::Shift(eps)) = tree.node(cur).term else {
        return None;
    };
    let sm = tree.node(cur).args[0];
    if tree.root(sm) || tree.node(sm).term != Term::Stage(Stage::Softmax) {
        return None;
    }
    let src = strip_reshapes(tree, tree.node(sm).args[0]);
    let in_bf16 = plain_f32_or_bf16(tree.node(src).form)?;
    let rows: usize = end.shape[..rank - 2].iter().product();
    let kernel = Mhc {
        kind: MhcKind::Sinkhorn {
            rows,
            iters,
            eps,
            in_bf16,
            out_bf16,
        },
        port,
        tune,
    };
    Some(vec![Draft::new(kernel, [src], rows * 16)])
}

fn match_mixed(tree: &Tree, t: T, rows: usize, dim: usize, rank: usize) -> Option<(T, T)> {
    if tree.root(t) {
        return None;
    }
    let n = tree.node(t);
    if n.term != Term::Op(Op::Matmul) {
        return None;
    }
    let (comb_t, h_t) = (n.args[0], n.args[1]);
    let cs = &tree.node(comb_t).shape;
    if cs.len() != rank || cs[rank - 2] != 4 || cs[rank - 1] != 4 {
        return None;
    }
    if cs[..rank - 2].iter().product::<usize>() != rows {
        return None;
    }
    if tree.root(h_t) {
        return None;
    }
    let hn = tree.node(h_t);
    let Term::Op(Op::View(View::Permute(order))) = &hn.term else {
        return None;
    };
    if !is_swap_last2(order, rank) {
        return None;
    }
    let hyper = hn.args[0];
    let hs = &tree.node(hyper).shape;
    if hs.len() != rank || hs[rank - 2] != 4 || hs[rank - 1] != dim {
        return None;
    }
    if hs[..rank - 2].iter().product::<usize>() != rows {
        return None;
    }
    Some((hyper, comb_t))
}

fn match_scaled_y(tree: &Tree, t: T, rows: usize, dim: usize, rank: usize) -> Option<(T, T)> {
    if tree.root(t) {
        return None;
    }
    let n = tree.node(t);
    if n.term != Term::Stage(Stage::Mul) {
        return None;
    }
    let peel_exp = |id: T, want_axis: usize| -> Option<T> {
        if tree.root(id) {
            return None;
        }
        let en = tree.node(id);
        let Term::Op(Op::View(View::Expand { axis, .. })) = en.term else {
            return None;
        };
        if axis as usize != want_axis {
            return None;
        }
        Some(strip_reshapes(tree, en.args[0]))
    };
    let (a, b) = (n.args[0], n.args[1]);
    let try_pair = |y_cand: T, p_cand: T| -> Option<(T, T)> {
        let y = peel_exp(y_cand, rank - 2)?;
        let p = peel_exp(p_cand, rank - 1)?;
        if tree.elements(y) != rows * dim || tree.elements(p) != rows * 4 {
            return None;
        }
        Some((y, p))
    };
    try_pair(a, b).or_else(|| try_pair(b, a))
}

fn propose_post_mix(
    tree: &Tree,
    at: T,
    port: &'static base::Port,
    tune: Tune,
) -> Option<Vec<Draft>> {
    let end = tree.node(at);
    if end.term != Term::Stage(Stage::Add) {
        return None;
    }
    let rank = end.shape.len();
    if rank < 2 || end.shape[rank - 2] != 4 {
        return None;
    }
    let dim = end.shape[rank - 1];
    if dim == 0 || !dim.is_multiple_of(4) {
        return None;
    }
    let rows: usize = end.shape[..rank - 2].iter().product();
    let (a, b) = (end.args[0], end.args[1]);
    let ((hyper, comb_t), (y, post)) = match_mixed(tree, a, rows, dim, rank)
        .and_then(|m| match_scaled_y(tree, b, rows, dim, rank).map(|s| (m, s)))
        .or_else(|| {
            match_mixed(tree, b, rows, dim, rank)
                .and_then(|m| match_scaled_y(tree, a, rows, dim, rank).map(|s| (m, s)))
        })?;
    let h_bf16 = plain_f32_or_bf16(tree.node(hyper).form)?;
    let y_bf16 = plain_f32_or_bf16(tree.node(y).form)?;
    let p_bf16 = plain_f32_or_bf16(tree.node(post).form)?;
    let c_bf16 = plain_f32_or_bf16(tree.node(comb_t).form)?;
    let o_bf16 = plain_f32_or_bf16(writable(end.form))?;
    let kernel = Mhc {
        kind: MhcKind::PostMix {
            rows,
            dim,
            h_bf16,
            y_bf16,
            p_bf16,
            c_bf16,
            o_bf16,
        },
        port,
        tune,
    };
    Some(vec![Draft::new(
        kernel,
        [hyper, y, post, comb_t],
        rows * 4 * dim,
    )])
}

fn strip_broadcast_views(tree: &Tree, mut t: T) -> T {
    while !tree.root(t)
        && matches!(
            tree.node(t).term,
            Term::Op(Op::View(View::Reshape(_) | View::Expand { .. }))
        )
    {
        t = tree.node(t).args[0];
    }
    t
}

fn match_scale_slice(tree: &Tree, t: T, want_start: u64, want_len: usize) -> Option<T> {
    let n = tree.node(t);
    let Term::Op(Op::View(View::Expand { axis: 0, .. })) = n.term else {
        return None;
    };
    if n.shape != [want_len] {
        return None;
    }
    let sl = tree.node(n.args[0]);
    let Term::Op(Op::View(View::Slice {
        axis: 0, ref start, ..
    })) = sl.term
    else {
        return None;
    };
    if *start != tessera_graph::DimExpr::Const(want_start) || sl.shape != [1] {
        return None;
    }
    let sc = sl.args[0];
    if tree.node(sc).shape != [3] {
        return None;
    }
    let inner = match tree.node(sc).term {
        Term::Stage(Stage::Scale(v)) if (v - 1.0).abs() < 1e-6 => tree.node(sc).args[0],
        _ => sc,
    };
    (tree.node(inner).shape == [3]).then_some(inner)
}

fn match_hc_scales(tree: &Tree, t: T) -> Option<T> {
    let j2 = strip_broadcast_views(tree, t);
    let n2 = tree.node(j2);
    if !matches!(n2.term, Term::Op(Op::View(View::Concat))) || n2.shape != [24] {
        return None;
    }
    let j1 = n2.args[0];
    let comb_s = n2.args[1];
    let n1 = tree.node(j1);
    if !matches!(n1.term, Term::Op(Op::View(View::Concat))) || n1.shape != [8] {
        return None;
    }
    let s0 = match_scale_slice(tree, n1.args[0], 0, 4)?;
    let s1 = match_scale_slice(tree, n1.args[1], 1, 4)?;
    let s2 = match_scale_slice(tree, comb_s, 2, 16)?;
    (s0 == s1 && s1 == s2).then_some(s0)
}

fn propose_scale_bias(
    tree: &Tree,
    at: T,
    port: &'static base::Port,
    tune: Tune,
) -> Option<Vec<Draft>> {
    let end = tree.node(at);
    if end.term != Term::Stage(Stage::Add) {
        return None;
    }
    let rank = end.shape.len();
    if rank < 2 || end.shape[rank - 1] != 24 {
        return None;
    }
    let rows: usize = end.shape[..rank - 1].iter().product();
    let (a, b) = (end.args[0], end.args[1]);
    let try_pair = |mul_t: T, bias_t: T| -> Option<(T, T, T)> {
        let base = strip_broadcast_views(tree, bias_t);
        if tree.node(base).shape != [24] {
            return None;
        }
        let mn = tree.node(mul_t);
        if mn.term != Term::Stage(Stage::Mul) {
            return None;
        }
        let (ma, mb) = (mn.args[0], mn.args[1]);
        let (proj, scale) = if let Some(s) = match_hc_scales(tree, mb) {
            (ma, s)
        } else {
            let s = match_hc_scales(tree, ma)?;
            (mb, s)
        };
        if tree.elements(proj) != rows * 24 {
            return None;
        }
        Some((proj, scale, base))
    };
    let (proj, scale, base) = try_pair(a, b).or_else(|| try_pair(b, a))?;
    let p_bf16 = plain_f32_or_bf16(tree.node(proj).form)?;
    let s_bf16 = plain_f32_or_bf16(tree.node(scale).form)?;
    let b_bf16 = plain_f32_or_bf16(tree.node(base).form)?;
    let o_bf16 = plain_f32_or_bf16(writable(end.form))?;
    Some(vec![Draft::new(
        Mhc {
            kind: MhcKind::ScaleBias {
                rows,
                p_bf16,
                s_bf16,
                b_bf16,
                o_bf16,
            },
            port,
            tune,
        },
        [proj, scale, base],
        rows * 24,
    )])
}

mod base {
    use super::{Draft, T, Target, Tree, propose_post_mix, propose_scale_bias, propose_sinkhorn};

    tessera_lower::kernel_base! {
        abstract {}
        concrete {
            sinkhorn_threads: MHC_SINKHORN_THREADS = 128;
            mix_threads: MHC_MIX_THREADS = 256;
        }
    }

    const fn required(_: &Port) -> &'static [&'static str] {
        &["sinkhorn_threads", "mix_threads"]
    }

    pub fn check(tree: &Tree, at: T, port: &'static Port) -> Option<Result<Vec<Draft>, String>> {
        let tune = port.tune(
            &tree.knobs,
            &Target {
                rows: 0,
                chip: &tree.chip,
            },
        );
        propose_sinkhorn(tree, at, port, tune)
            .or_else(|| propose_post_mix(tree, at, port, tune))
            .or_else(|| propose_scale_bias(tree, at, port, tune))
            .map(Ok)
    }
}

tessera_lower::kernel_module! {
    file = "mhc.cu",
    base = base,
    rule = "cuda_mhc",
}
