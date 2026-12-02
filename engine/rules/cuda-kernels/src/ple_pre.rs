//! Fused CUDA PleBlock pre-conv kernel (`(grouped_norm(gv, norm_conv), gv)`).

use tessera_graph::{Act, Op, Order, Stage, View};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Compute, Draft, GUESS, Kernel, Launch, Load, Shape, Step, T, Term, Tree, load_key,
};

const THREADS: usize = 256;
pub(crate) const HC: usize = 4;
pub(crate) const HIDDEN: usize = 2560;
const PLE_DIM: usize = 16;
pub(crate) const MAX_ROWS: usize = i32::MAX as usize;
const ENTRIES: [&str; 2] = ["cuda_ple_pre_f32", "cuda_ple_pre_bf16"];

mod base {
    use super::*;

    tessera_lower::kernel_base! {
        abstract {}
        concrete {
            min_groups: PLE_PRE_MIN_GROUPS = 2;
        }
    }

    const fn required(_: &Port) -> &'static [&'static str] {
        &["min_groups"]
    }

    pub fn check(tree: &Tree, at: T, port: &'static Port) -> Option<Result<Vec<Draft>, String>> {
        propose_ple_pre(tree, at, port)
    }
}

tessera_lower::kernel_module! {
    file = "ple_pre.cu",
    base = base,
    rule = "cuda_ple_pre",
}

fn form_bf16(form: &dyn Stored) -> Option<bool> {
    match form.name() {
        n if n == F32_FORM.name() => Some(false),
        n if n == BF16_FORM.name() => Some(true),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug)]
struct PlePreSpec {
    rows: usize,
    eps: f32,
    scale: f32,
    /// Input/output BF16 flags and `ple` matmul rounding bit.
    flags: u8,
    /// Intermediate BF16 rounding flags inside the fused subgraph.
    mid_flags: u32,
}

impl PlePreSpec {
    fn bf16(self, bit: u8) -> bool {
        (self.flags & (1 << bit)) != 0
    }

    fn bytes(self, bit: u8, elems: usize) -> f64 {
        (if self.bf16(bit) { 2 } else { 4 } * elems) as f64
    }

    fn entry(self) -> &'static str {
        ENTRIES[usize::from(self.bf16(1) && self.bf16(5) && self.bf16(6))]
    }
}

/// Fused PleBlock pre-conv kernel emitting `(grouped_norm(gv, norm_conv), gv)`.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_ple_pre",
    sizes = [self.spec.rows, HC, HIDDEN],
    work = self.spec.rows * HC * HIDDEN * PLE_DIM,
    guess = GUESS * 0.2,
    order = Order::PerConfig,
    accepts = ple_pre_accepts,
    emits = ple_pre_emits,
    emits_at = ple_pre_emits_at,
    needs = self.port.module.needs(128, THREADS),
    source = self.port.source(self.tune, self.spec.entry()),
    launches = ple_pre_launches,
    load = ple_pre_load,
    load_key = load_key((
        self.spec.rows,
        self.spec.eps.to_bits(),
        self.spec.scale.to_bits(),
        self.spec.flags,
        self.spec.mid_flags,
        self.tune,
    )),
)]
struct PlePre {
    spec: PlePreSpec,
    port: &'static base::Port,
    tune: base::Tune,
}

fn ple_pre_accepts(k: &PlePre, i: usize, f: &dyn Stored) -> bool {
    match i {
        0 => form_bf16(f) == Some(k.spec.bf16(0)),
        1 | 2 => f.name() == BF16_FORM.name(),
        3 => form_bf16(f) == Some(k.spec.bf16(1)),
        4 => form_bf16(f) == Some(k.spec.bf16(2)),
        5 => form_bf16(f) == Some(k.spec.bf16(3)),
        6 => form_bf16(f) == Some(k.spec.bf16(4)),
        _ => false,
    }
}

fn ple_pre_emits(k: &PlePre, f: &dyn Stored) -> bool {
    form_bf16(f) == Some(k.spec.bf16(5))
}

fn ple_pre_emits_at(k: &PlePre, output: usize, f: &dyn Stored) -> bool {
    match output {
        0 => form_bf16(f) == Some(k.spec.bf16(5)),
        1 => form_bf16(f) == Some(k.spec.bf16(6)),
        _ => false,
    }
}

fn ple_pre_launches(k: &PlePre, step: &Step) -> Vec<Launch> {
    let shape = Shape::Grid {
        across: k.spec.rows,
        down: 1,
        threads: THREADS,
    };
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.read(3),
        step.read(4),
        step.read(5),
        step.read(6),
        step.out_at(0),
        step.out_at(1),
        Arg::count(k.spec.rows),
        Arg::value(&k.spec.eps),
        Arg::value(&k.spec.scale),
        Arg::count(usize::from(k.spec.flags)),
        Arg::count(k.spec.mid_flags as usize),
    ];
    vec![Launch { args, shape }]
}

fn ple_pre_load(k: &PlePre, _: usize) -> Option<Load> {
    let s = k.spec;
    let total = s.rows * HC * HIDDEN;
    Some(Load {
        threads: s.rows * THREADS,
        group: THREADS,
        trips: HC as f64,
        reads: vec![
            s.bytes(0, s.rows * PLE_DIM),
            (2 * HC * HIDDEN * PLE_DIM) as f64,
            (2 * HIDDEN * PLE_DIM) as f64,
            s.bytes(1, total),
            s.bytes(2, HC * HIDDEN),
            s.bytes(3, HC * HIDDEN),
            s.bytes(4, HC * HIDDEN),
        ],
        written: s.bytes(5, total) + s.bytes(6, total),
        flight: THREADS as f64,
        ..Load::default()
    })
}

fn peel_reshape(tree: &Tree, mut t: T) -> T {
    while let Term::Op(Op::View(View::Reshape(_))) = tree.node(t).term {
        if tree.root(t) {
            break;
        }
        t = tree.node(t).args[0];
    }
    t
}

struct GroupedNorm {
    src: T,
    rms_id: T,
    gain: T,
    eps: f32,
    add_bf16: bool,
}

fn gain_matches_shape(gain_shape: &[usize], out_shape: &[usize]) -> bool {
    (gain_shape == [HC * HIDDEN] && out_shape.last() == Some(&(HC * HIDDEN)))
        || (gain_shape == [HC, HIDDEN]
            && out_shape.len() >= 2
            && out_shape[out_shape.len() - 2..] == [HC, HIDDEN])
}

fn only_read_by(tree: &Tree, id: T, allowed: &[T]) -> bool {
    !tree.outputs.iter().any(|(o, _)| *o == id)
        && ((id.0 + 1)..tree.len() as u32)
            .map(T)
            .all(|u| allowed.contains(&u) || !tree.node(u).args.contains(&id))
}

/// Matches `r = reshape(rms(x, eps)); add(r, mul(r, gain))`.
fn match_grouped_norm(tree: &Tree, orig: T, allow_root: bool) -> Option<GroupedNorm> {
    let at = peel_reshape(tree, orig);
    if (!allow_root || at != orig) && tree.root(at) {
        return None;
    }
    let add = tree.node(at);
    if add.term != Term::Stage(Stage::Add) {
        return None;
    }
    let add_bf16 = form_bf16(add.form)?;
    let [a, b] = add.args[..] else {
        return None;
    };
    for (r_id, m_id) in [(a, b), (b, a)] {
        if tree.root(m_id) {
            continue;
        }
        let mn = tree.node(m_id);
        if mn.term != Term::Stage(Stage::Mul) || !only_read_by(tree, m_id, &[at]) {
            continue;
        }
        let [ma, mb] = mn.args[..] else {
            continue;
        };
        let gain = if ma == r_id {
            mb
        } else if mb == r_id {
            ma
        } else {
            continue;
        };
        if !tree.leaf(gain) || !gain_matches_shape(&tree.node(gain).shape, &add.shape) {
            continue;
        }
        if !only_read_by(tree, r_id, &[at, m_id]) {
            continue;
        }
        let rms_id = match tree.node(r_id).term {
            Term::Op(Op::View(View::Reshape(_))) => tree.node(r_id).args[0],
            _ => r_id,
        };
        if rms_id != r_id && (tree.root(rms_id) || !only_read_by(tree, rms_id, &[r_id])) {
            continue;
        }
        let rn = tree.node(rms_id);
        let Term::Stage(Stage::Rms { eps }) = rn.term else {
            continue;
        };
        return Some(GroupedNorm {
            src: rn.args[0],
            rms_id,
            gain,
            eps,
            add_bf16,
        });
    }
    None
}

fn peel_expand(tree: &Tree, t: T, want_axis: u32, hshape: &[usize]) -> Option<T> {
    if tree.root(t) {
        return None;
    }
    let node = tree.node(t);
    let Term::Op(Op::View(View::Expand { axis, .. })) = node.term else {
        return None;
    };
    if axis != want_axis || node.shape != hshape {
        return None;
    }
    let src = node.args[0];
    let s = &tree.node(src).shape;
    if s.len() != hshape.len()
        || s[want_axis as usize] != 1
        || s.iter()
            .zip(hshape)
            .enumerate()
            .any(|(i, (&g, &w))| i != want_axis as usize && g != w)
    {
        return None;
    }
    Some(peel_reshape(tree, src))
}

fn match_bf16_mm(tree: &Tree, t: T, want_n: usize) -> Option<(T, T, bool, Compute)> {
    let t = peel_reshape(tree, t);
    if tree.root(t) {
        return None;
    }
    let n = tree.node(t);
    if n.term != Term::Op(Op::Matmul) {
        return None;
    }
    let out_bf16 = form_bf16(n.form)?;
    let compute = tree.compute_at(t);
    if !matches!(compute, Compute::Exact | Compute::Bf16) {
        return None;
    }
    let (x_id, w_id) = (n.args[0], n.args[1]);
    if !tree.leaf(w_id) || tree.node(w_id).form.name() != BF16_FORM.name() {
        return None;
    }
    let [out_n, k] = tree.node(w_id).shape[..] else {
        return None;
    };
    if out_n != want_n || k != PLE_DIM {
        return None;
    }
    Some((x_id, w_id, out_bf16, compute))
}

pub(crate) fn rows_fit(total: usize) -> Option<usize> {
    if total == 0 || !total.is_multiple_of(HC * HIDDEN) {
        return None;
    }
    let rows = total / (HC * HIDDEN);
    (rows > 0 && rows <= MAX_ROWS).then_some(rows)
}

fn propose_ple_pre(
    tree: &Tree,
    at: T,
    port: &'static base::Port,
) -> Option<Result<Vec<Draft>, String>> {
    let gvn = match_grouped_norm(tree, at, true)?;
    if !gvn.eps.is_finite() || gvn.eps < 0.0 {
        return None;
    }
    let gvn_bf16 = gvn.add_bf16;
    let nc_bf16 = form_bf16(tree.node(gvn.gain).form)?;
    let gv_id = gvn.src;
    if !tree.root(gv_id)
        || tree.outputs.iter().any(|(o, _)| *o == gv_id)
        || ((gv_id.0 + 1)..at.0)
            .map(T)
            .any(|u| u != gvn.rms_id && tree.node(u).args.contains(&gv_id))
    {
        return None;
    }
    let gv = tree.node(gv_id);
    if gv.term != Term::Stage(Stage::Mul) {
        return None;
    }
    let gv_bf16 = form_bf16(gv.form)?;
    let hshape = &gv.shape;
    let rank = hshape.len();
    if rank < 2
        || hshape[rank - 2] != HC
        || hshape[rank - 1] != HIDDEN
        || tree.node(gvn.rms_id).shape != *hshape
    {
        return None;
    }
    let total = tree.elements(at);
    if total != tree.elements(gv_id) {
        return None;
    }
    let rows = rows_fit(total)?;
    let [ga, gb] = gv.args[..] else {
        return None;
    };

    for (v_ex, g_ex) in [(ga, gb), (gb, ga)] {
        let (Some(val_id), Some(gate_id)) = (
            peel_expand(tree, v_ex, (rank - 2) as u32, hshape),
            peel_expand(tree, g_ex, (rank - 1) as u32, hshape),
        ) else {
            continue;
        };
        let Some((ple_id, w_val_id, val_bf16, val_cmp)) = match_bf16_mm(tree, val_id, HIDDEN)
        else {
            continue;
        };
        if tree.elements(ple_id) != rows * PLE_DIM {
            continue;
        }
        let Some(ple_bf16) = form_bf16(tree.node(ple_id).form) else {
            continue;
        };
        if tree.root(gate_id) {
            continue;
        }
        let sig = tree.node(gate_id);
        if sig.term != Term::Stage(Stage::Act(Act::Sigmoid)) {
            continue;
        }
        let ss_id = sig.args[0];
        if tree.root(ss_id)
            || tree.node(ss_id).term != Term::Stage(Stage::Act(Act::SignedSqrt))
            || !only_read_by(tree, ss_id, &[gate_id])
        {
            continue;
        }
        let sc_id = tree.node(ss_id).args[0];
        if tree.root(sc_id) || !only_read_by(tree, sc_id, &[ss_id]) {
            continue;
        }
        let Term::Stage(Stage::Scale(sc)) = tree.node(sc_id).term else {
            continue;
        };
        if !sc.is_finite() {
            continue;
        }
        let mean_id = tree.node(sc_id).args[0];
        if tree.root(mean_id) {
            continue;
        }
        let Term::Op(Op::Mean(maxis)) = tree.node(mean_id).term else {
            continue;
        };
        let prod_id = tree.node(mean_id).args[0];
        if maxis as usize != rank - 1
            || tree.root(prod_id)
            || tree.node(prod_id).term != Term::Stage(Stage::Mul)
            || tree.node(prod_id).shape != *hshape
        {
            continue;
        }
        let (Some(gate_bf16), Some(mean_bf16), Some(prod_bf16)) = (
            form_bf16(sig.form),
            form_bf16(tree.node(mean_id).form),
            form_bf16(tree.node(prod_id).form),
        ) else {
            continue;
        };
        let [pa, pb] = tree.node(prod_id).args[..] else {
            continue;
        };
        if tree.node(pa).shape != *hshape || tree.node(pb).shape != *hshape {
            continue;
        }

        let mut matched_kq = None;
        for (kn_id, qn_id) in [(pa, pb), (pb, pa)] {
            let (Some(kn), Some(qn)) = (
                match_grouped_norm(tree, kn_id, false),
                match_grouped_norm(tree, qn_id, false),
            ) else {
                continue;
            };
            if tree.node(kn.src).shape != *hshape
                || tree.node(qn.src).shape != *hshape
                || tree.node(kn.rms_id).shape != *hshape
                || tree.node(qn.rms_id).shape != *hshape
                || kn.eps.to_bits() != gvn.eps.to_bits()
                || qn.eps.to_bits() != gvn.eps.to_bits()
            {
                continue;
            }
            let Some((kple, w_key_id, key_bf16, key_cmp)) =
                match_bf16_mm(tree, kn.src, HC * HIDDEN)
            else {
                continue;
            };
            if kple != ple_id || key_cmp != val_cmp {
                continue;
            }
            matched_kq = Some((qn.src, w_key_id, key_bf16, kn, qn));
            break;
        }
        let Some((hyper_id, w_key_id, key_bf16, kn, qn)) = matched_kq else {
            continue;
        };
        let (Some(hyp_bf16), Some(nk_bf16), Some(nq_bf16)) = (
            form_bf16(tree.node(hyper_id).form),
            form_bf16(tree.node(kn.gain).form),
            form_bf16(tree.node(qn.gain).form),
        ) else {
            continue;
        };
        let round_ple_mm = val_cmp == Compute::Bf16 && !ple_bf16;
        let flags = u8::from(ple_bf16)
            | (u8::from(hyp_bf16) << 1)
            | (u8::from(nk_bf16) << 2)
            | (u8::from(nq_bf16) << 3)
            | (u8::from(nc_bf16) << 4)
            | (u8::from(gvn_bf16) << 5)
            | (u8::from(gv_bf16) << 6)
            | (u8::from(round_ple_mm) << 7);
        let mid_flags = u32::from(val_bf16)
            | (u32::from(key_bf16) << 1)
            | (u32::from(kn.add_bf16) << 2)
            | (u32::from(qn.add_bf16) << 3)
            | (u32::from(prod_bf16) << 4)
            | (u32::from(mean_bf16) << 5)
            | (u32::from(gate_bf16) << 6);
        let target = Target {
            rows: rows as u64,
            chip: &tree.chip,
        };
        let tune = port.tune(&tree.knobs, &target);
        let spec = PlePreSpec {
            rows,
            eps: gvn.eps,
            scale: sc,
            flags,
            mid_flags,
        };
        let draft = Draft::new(
            PlePre { spec, port, tune },
            [
                ple_id, w_key_id, w_val_id, hyper_id, kn.gain, qn.gain, gvn.gain,
            ],
            total,
        )
        .also(gv_id, total);
        return Some(Ok(vec![draft]));
    }
    None
}
