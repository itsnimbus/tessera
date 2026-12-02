//! Fused CUDA HyperConn residual injection and grouped RMSNorm.

use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::{Act, Op, Order, Stage, View};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Shape, Step, T, Term, Tree, load_key,
};

const THREADS: usize = 256;
const NORM_THREADS: usize = 320;
const NORM_SMEM: usize = 40;
const MAX_HC: usize = 16;

mod base {
    use super::{Draft, T, Tree, check_hc_post};

    tessera_lower::kernel_base! {
        abstract {}
        concrete {
            hcp_threads: HCP_THREADS = 256;
            hcp_norm_threads: HCP_NORM_THREADS = 320;
        }
    }

    const fn required(_: &Port) -> &'static [&'static str] {
        &["hcp_threads", "hcp_norm_threads"]
    }

    pub fn check(tree: &Tree, at: T, port: &'static Port) -> Option<Result<Vec<Draft>, String>> {
        check_hc_post(tree, at, port)
    }
}

tessera_lower::kernel_module! {
    file = "hc_post.cu",
    base = base,
    rule = "cuda_hc_post",
}

fn form_bf16(form: &dyn Stored) -> Option<bool> {
    match form.name() {
        n if n == F32_FORM.name() => Some(false),
        n if n == BF16_FORM.name() => Some(true),
        _ => None,
    }
}

fn flag_bf16(flags: u8, bit: u8) -> bool {
    (flags & (1 << bit)) != 0
}

fn flag_bytes(flags: u8, bit: u8, elems: usize) -> f64 {
    (if flag_bf16(flags, bit) { 2 } else { 4 } * elems) as f64
}

fn post_items(rows: usize, hidden: usize) -> usize {
    if hidden.is_multiple_of(8) {
        rows * (hidden / 8)
    } else {
        rows * hidden
    }
}

/// Fused CUDA HyperConn stream residual injection without materialized expands.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_hc_post",
    sizes = [self.rows, self.hc, self.hidden],
    work = self.rows * self.hc * self.hidden,
    guess = GUESS * 0.25,
    order = Order::PerConfig,
    accepts = hc_post_accepts,
    emits = hc_post_emits,
    needs = needs(Backend::Cuda, 0, THREADS),
    source = PORT.source(self.tune, entry_name(false, self.gated, self.flags)),
    launches = hc_post_launches,
    load = hc_post_load,
    load_key = load_key((self.rows, self.hc, self.hidden, self.flags, self.gated, self.tune)),
)]
struct HcPost {
    rows: usize,
    hc: usize,
    hidden: usize,
    /// Bitmask: bit0=hyper, bit1=y, bit2=inj, bit3=out, bit4=y2, bit5=gate BF16 flags.
    flags: u8,
    gated: bool,
    tune: base::Tune,
}

fn entry_name(norm: bool, gated: bool, flags: u8) -> &'static str {
    match (norm, gated, flags) {
        (false, false, 0) => "cuda_hc_post_f32",
        (false, false, 0b1111) => "cuda_hc_post_bf16",
        (false, false, _) => "cuda_hc_post_mixed",
        (false, true, 0b11_1111) => "cuda_hc_post_gated_bf16",
        (false, true, _) => "cuda_hc_post_gated_mixed",
        (true, false, 0) => "cuda_hc_post_norm_f32",
        (true, false, 0b11_1111) => "cuda_hc_post_norm_bf16",
        (true, false, _) => "cuda_hc_post_norm_mixed",
        (true, true, 0b1111_1111) => "cuda_hc_post_norm_gated_bf16",
        (true, true, _) => "cuda_hc_post_norm_gated_mixed",
    }
}

fn hc_post_accepts(k: &HcPost, i: usize, f: &dyn Stored) -> bool {
    let bit = match i {
        0..=2 => i as u8,
        3 if k.gated => 4,
        4 if k.gated => 5,
        _ => return false,
    };
    form_bf16(f) == Some(flag_bf16(k.flags, bit))
}

fn hc_post_emits(k: &HcPost, f: &dyn Stored) -> bool {
    form_bf16(f) == Some(flag_bf16(k.flags, 3))
}

fn hc_post_launches(k: &HcPost, step: &Step) -> Vec<Launch> {
    let shape = Shape::Grid {
        across: post_items(k.rows, k.hidden).div_ceil(THREADS),
        down: 1,
        threads: THREADS,
    };
    let mut args = vec![step.read(0), step.read(1), step.read(2)];
    if k.gated {
        args.push(step.read(3));
        args.push(step.read(4));
    }
    args.extend([
        step.out(),
        Arg::count(k.rows),
        Arg::count(k.hc),
        Arg::count(k.hidden),
        Arg::count(usize::from(k.flags)),
    ]);
    vec![Launch { args, shape }]
}

fn hc_post_load(k: &HcPost, _: usize) -> Option<Load> {
    let h_elems = k.rows * k.hc * k.hidden;
    let mut reads = vec![
        flag_bytes(k.flags, 0, h_elems),
        flag_bytes(k.flags, 1, k.rows * k.hidden),
        flag_bytes(k.flags, 2, k.rows * k.hc),
    ];
    if k.gated {
        reads.push(flag_bytes(k.flags, 4, k.rows * k.hidden));
        reads.push(flag_bytes(k.flags, 5, k.rows));
    }
    Some(Load {
        threads: post_items(k.rows, k.hidden).div_ceil(THREADS) * THREADS,
        group: THREADS,
        trips: k.hc as f64,
        reads,
        written: flag_bytes(k.flags, 3, h_elems),
        flight: THREADS as f64,
        ..Load::default()
    })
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
    let mut cur = src;
    while !tree.root(cur)
        && let Term::Op(Op::View(View::Reshape(_))) = tree.node(cur).term
    {
        cur = tree.node(cur).args[0];
    }
    Some(cur)
}

struct PostMatch {
    hyper: T,
    y: T,
    inj: T,
    gated: Option<(T, T, bool, bool)>,
    rows: usize,
    hc: usize,
    hidden: usize,
    total: usize,
    flags: u8,
}

fn peel_gated_add(
    tree: &Tree,
    y: T,
    rows: usize,
    hidden: usize,
) -> Option<(T, T, T, bool, bool, bool)> {
    if tree.root(y) {
        return None;
    }
    let yn = tree.node(y);
    if yn.term != Term::Stage(Stage::Add) || yn.args.len() != 2 || yn.shape.is_empty() {
        return None;
    }
    let last = (yn.shape.len() - 1) as u32;
    let [a, b] = [yn.args[0], yn.args[1]];
    for (y_main, mul_t) in [(a, b), (b, a)] {
        if tree.root(mul_t) {
            continue;
        }
        let mn = tree.node(mul_t);
        if mn.term != Term::Stage(Stage::Mul) || mn.args.len() != 2 || mn.shape != yn.shape {
            continue;
        }
        let [ma, mb] = [mn.args[0], mn.args[1]];
        for (y2, exp_t) in [(ma, mb), (mb, ma)] {
            if tree.root(exp_t) {
                continue;
            }
            let en = tree.node(exp_t);
            let Term::Op(Op::View(View::Expand { axis, .. })) = en.term else {
                continue;
            };
            if axis != last || en.shape != yn.shape || en.args.len() != 1 {
                continue;
            }
            let sig_t = en.args[0];
            if tree.root(sig_t) {
                continue;
            }
            let sn = tree.node(sig_t);
            if sn.term != Term::Stage(Stage::Act(Act::Sigmoid))
                || sn.args.len() != 1
                || sn.shape.len() != yn.shape.len()
                || sn.shape[last as usize] != 1
                || sn.shape[..last as usize] != yn.shape[..last as usize]
                || tree.elements(sig_t) != rows
            {
                continue;
            }
            let gate = peel_reshape_local(tree, sn.args[0]);
            if tree.elements(y_main) != rows * hidden
                || tree.elements(y2) != rows * hidden
                || tree.elements(gate) != rows
            {
                continue;
            }
            let (Some(yb), Some(y2b), Some(gb)) = (
                form_bf16(tree.node(y_main).form),
                form_bf16(tree.node(y2).form),
                form_bf16(tree.node(gate).form),
            ) else {
                continue;
            };
            return Some((y_main, y2, gate, yb, y2b, gb));
        }
    }
    None
}

fn match_hc_post(tree: &Tree, at: T) -> Option<PostMatch> {
    let node = tree.node(at);
    if node.term != Term::Stage(Stage::Add) {
        return None;
    }
    let o_bf16 = form_bf16(node.form)?;
    let (a, b) = (node.args[0], *node.args.get(1)?);
    for (hyper, mul) in [(a, b), (b, a)] {
        let (mnode, hnode) = (tree.node(mul), tree.node(hyper));
        let Some(h_bf16) = (!tree.root(mul)).then(|| form_bf16(hnode.form)).flatten() else {
            continue;
        };
        let hshape = &hnode.shape;
        let rank = hshape.len();
        if mnode.term != Term::Stage(Stage::Mul)
            || rank < 2
            || mnode.shape != *hshape
            || node.shape != *hshape
        {
            continue;
        }
        let (hc, hidden, total) = (hshape[rank - 2], hshape[rank - 1], tree.elements(hyper));
        let Some(row_stride) = hc.checked_mul(hidden) else {
            continue;
        };
        if !(2..=MAX_HC).contains(&hc)
            || hidden == 0
            || total == 0
            || total != tree.elements(at)
            || !total.is_multiple_of(row_stride)
        {
            continue;
        }
        let rows = total / row_stride;
        if u32::try_from(rows).is_err() || u32::try_from(hidden).is_err() {
            continue;
        }
        let Some(y_elems) = rows.checked_mul(hidden) else {
            continue;
        };
        let Some(inj_elems) = rows.checked_mul(hc) else {
            continue;
        };
        let (ma, mb) = (mnode.args[0], *mnode.args.get(1)?);
        for (y_ex, i_ex) in [(ma, mb), (mb, ma)] {
            let (Some(y), Some(inj)) = (
                peel_expand(tree, y_ex, (rank - 2) as u32, hshape),
                peel_expand(tree, i_ex, (rank - 1) as u32, hshape),
            ) else {
                continue;
            };
            let (Some(yb), Some(ib)) =
                (form_bf16(tree.node(y).form), form_bf16(tree.node(inj).form))
            else {
                continue;
            };
            if tree.elements(y) != y_elems || tree.elements(inj) != inj_elems {
                continue;
            }
            let (y, yb, gated) =
                if let Some((ym, y2, g, ymb, y2b, gb)) = peel_gated_add(tree, y, rows, hidden) {
                    (ym, ymb, Some((y2, g, y2b, gb)))
                } else {
                    (y, yb, None)
                };
            let flags = u8::from(h_bf16)
                | (u8::from(yb) << 1)
                | (u8::from(ib) << 2)
                | (u8::from(o_bf16) << 3);
            return Some(PostMatch {
                hyper,
                y,
                inj,
                gated,
                rows,
                hc,
                hidden,
                total,
                flags,
            });
        }
    }
    None
}

fn check_hc_post(
    tree: &Tree,
    at: T,
    port: &'static base::Port,
) -> Option<Result<Vec<Draft>, String>> {
    let m = match_hc_post(tree, at)?;
    let per_row = if m.hidden.is_multiple_of(8) {
        m.hidden / 8
    } else {
        m.hidden
    };
    let items = m.rows.checked_mul(per_row)?;
    if i32::try_from(items.div_ceil(THREADS)).is_err() {
        return None;
    }
    let (flags, gated, reads) = match m.gated {
        Some((y2, gate, y2b, gb)) => (
            m.flags | (u8::from(y2b) << 4) | (u8::from(gb) << 5),
            true,
            vec![m.hyper, m.y, m.inj, y2, gate],
        ),
        None => (m.flags, false, vec![m.hyper, m.y, m.inj]),
    };
    let target = Target {
        rows: m.rows as u64,
        chip: &tree.chip,
    };
    let k = HcPost {
        rows: m.rows,
        hc: m.hc,
        hidden: m.hidden,
        flags,
        gated,
        tune: port.tune(&tree.knobs, &target),
    };
    Some(Ok(vec![Draft::new(k, reads, m.total)]))
}

/// Fused CUDA `hyper_next = hyper + expand(y) * expand(inj)` + `grouped_norm(hyper_next, gain, eps)`.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_hc_post_norm",
    sizes = [self.rows, self.hc, self.hidden],
    work = self.rows * self.hc * self.hidden,
    guess = GUESS * 0.15,
    order = Order::PerConfig,
    accepts = hc_pn_accepts,
    emits = hc_pn_emits,
    emits_at = hc_pn_emits_at,
    needs = needs(Backend::Cuda, NORM_SMEM, NORM_THREADS),
    source = PORT.source(self.tune, entry_name(true, self.gated, self.flags)),
    launches = hc_pn_launches,
    load = hc_pn_load,
    load_key = load_key((self.rows, self.hc, self.hidden, self.flags, self.gated, self.tune)),
)]
struct HcPostNorm {
    rows: usize,
    hc: usize,
    hidden: usize,
    eps: f32,
    /// Bitmask: bit0=hyper, bit1=y, bit2=inj, bit3=gain, bit4=hn, bit5=hyper_next, bit6=y2, bit7=gate.
    flags: u8,
    gated: bool,
    tune: base::Tune,
}

fn hc_pn_accepts(k: &HcPostNorm, i: usize, f: &dyn Stored) -> bool {
    let bit = match i {
        0..=3 => i as u8,
        4 if k.gated => 6,
        5 if k.gated => 7,
        _ => return false,
    };
    form_bf16(f) == Some(flag_bf16(k.flags, bit))
}

fn hc_pn_emits(k: &HcPostNorm, f: &dyn Stored) -> bool {
    form_bf16(f) == Some(flag_bf16(k.flags, 4))
}

fn hc_pn_emits_at(k: &HcPostNorm, output: usize, f: &dyn Stored) -> bool {
    match output {
        0 => form_bf16(f) == Some(flag_bf16(k.flags, 4)),
        1 => form_bf16(f) == Some(flag_bf16(k.flags, 5)),
        _ => false,
    }
}

fn hc_pn_launches(k: &HcPostNorm, step: &Step) -> Vec<Launch> {
    let shape = Shape::Grid {
        across: k.rows * k.hc,
        down: 1,
        threads: NORM_THREADS,
    };
    let mut args = vec![step.read(0), step.read(1), step.read(2), step.read(3)];
    if k.gated {
        args.push(step.read(4));
        args.push(step.read(5));
    }
    args.extend([
        step.out_at(0),
        step.out_at(1),
        Arg::count(k.rows),
        Arg::count(k.hc),
        Arg::count(k.hidden),
        Arg::value(&k.eps),
        Arg::count(usize::from(k.flags)),
    ]);
    vec![Launch { args, shape }]
}

fn hc_pn_load(k: &HcPostNorm, _: usize) -> Option<Load> {
    let h_elems = k.rows * k.hc * k.hidden;
    let mut reads = vec![
        flag_bytes(k.flags, 0, h_elems),
        flag_bytes(k.flags, 1, k.rows * k.hidden),
        flag_bytes(k.flags, 2, k.rows * k.hc),
        flag_bytes(k.flags, 3, k.hc * k.hidden),
    ];
    if k.gated {
        reads.push(flag_bytes(k.flags, 6, k.rows * k.hidden));
        reads.push(flag_bytes(k.flags, 7, k.rows));
    }
    Some(Load {
        threads: k.rows * k.hc * NORM_THREADS,
        group: NORM_THREADS,
        trips: k.hidden.div_ceil(NORM_THREADS * 8) as f64,
        reads,
        written: flag_bytes(k.flags, 4, h_elems) + flag_bytes(k.flags, 5, h_elems),
        flight: NORM_THREADS as f64,
        group_bytes: NORM_SMEM as f64,
        ..Load::default()
    })
}

fn peel_reshape_local(tree: &Tree, mut t: T) -> T {
    while let Term::Op(Op::View(View::Reshape(_))) = tree.node(t).term {
        t = tree.node(t).args[0];
    }
    t
}

fn valid_gain_shape(shape: &[usize], hc: usize, hidden: usize) -> bool {
    let trimmed: Vec<usize> = shape.iter().copied().skip_while(|&d| d == 1).collect();
    trimmed == [hc * hidden] || trimmed == [hc, hidden]
}

fn check_hc_post_norm(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let add = tree.node(at);
    if add.term != Term::Stage(Stage::Add) {
        return None;
    }
    let hn_bf16 = form_bf16(add.form)?;
    let [a, b] = add.args[..] else {
        return None;
    };
    for (r_id, m_id) in [(a, b), (b, a)] {
        if tree.root(m_id) {
            continue;
        }
        let mn = tree.node(m_id);
        if mn.term != Term::Stage(Stage::Mul)
            || mn.shape != add.shape
            || tree.node(r_id).shape != add.shape
        {
            continue;
        }
        let [ma, mb] = mn.args[..] else {
            continue;
        };
        let gain_id = if ma == r_id {
            mb
        } else if mb == r_id {
            ma
        } else {
            continue;
        };
        let Some(gain_bf16) = form_bf16(tree.node(gain_id).form) else {
            continue;
        };
        let rms_id = peel_reshape_local(tree, r_id);
        if tree.root(rms_id) {
            continue;
        }
        let Term::Stage(Stage::Rms { eps }) = tree.node(rms_id).term else {
            continue;
        };
        if !eps.is_finite() || eps < 0.0 {
            continue;
        }
        let post_id = tree.node(rms_id).args[0];
        if !tree.root(post_id) || post_id.0 >= at.0 {
            continue;
        }
        let Some(pm) = match_hc_post(tree, post_id) else {
            continue;
        };
        if tree.node(rms_id).shape != tree.node(post_id).shape
            || tree.elements(at) != pm.total
            || !valid_gain_shape(&tree.node(gain_id).shape, pm.hc, pm.hidden)
            || pm.hidden > (u32::MAX as usize) - NORM_THREADS
            || pm
                .rows
                .checked_mul(pm.hc)
                .and_then(|g| i32::try_from(g).ok())
                .is_none()
        {
            continue;
        }
        // Bail when an intermediate node reads `post_id`.
        if ((post_id.0 + 1)..at.0)
            .map(T)
            .any(|u| u != rms_id && tree.node(u).args.contains(&post_id))
        {
            continue;
        }
        let base_flags = (pm.flags & 0b0111)
            | (u8::from(gain_bf16) << 3)
            | (u8::from(hn_bf16) << 4)
            | (((pm.flags >> 3) & 1) << 5);
        let (flags, gated, reads) = match pm.gated {
            Some((y2, gate, y2b, gb)) => (
                base_flags | (u8::from(y2b) << 6) | (u8::from(gb) << 7),
                true,
                vec![pm.hyper, pm.y, pm.inj, gain_id, y2, gate],
            ),
            None => (base_flags, false, vec![pm.hyper, pm.y, pm.inj, gain_id]),
        };
        let target = Target {
            rows: pm.rows as u64,
            chip: &tree.chip,
        };
        let kernel = HcPostNorm {
            rows: pm.rows,
            hc: pm.hc,
            hidden: pm.hidden,
            eps,
            flags,
            gated,
            tune: PORT.tune(&tree.knobs, &target),
        };
        let draft = Draft::new(kernel, reads, pm.total).also(post_id, pm.total);
        return Some(Ok(vec![draft]));
    }
    None
}

cuda_rule!("cuda_hc_post_norm", check = check_hc_post_norm);
