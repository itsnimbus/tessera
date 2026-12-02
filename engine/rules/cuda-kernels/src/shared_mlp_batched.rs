//! Batched fused CUDA SwiGLU and scaled-down SharedMlp rules.

use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::{Act, Op, Order, Stage, View};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::{
    Arg, Compute, Draft, Kernel, Launch, Load, Needs, Ops, Shape, Source, Step, T, Term, Tree,
    load_key,
};

const KERNEL: &str = include_str!("shared_mlp_batched.cu");
const THREADS: usize = 128;
const MIN_M: usize = 2;
pub(crate) const MAX_M: usize = 32;
pub(crate) const MAX_M_DOWN_BF: usize = 16;
pub(crate) const MAX_N: usize = 1 << 20;
pub(crate) const MAX_K: usize = 1 << 20;
const SMEM_MX: usize = 8_964;
const SMEM_BF: usize = 8_708;
const SPLIT_MIN_BASE: usize = 160;
const SPLIT_TARGET: usize = 320;
const SPLIT_CAP: usize = 5;

const ROUND_GATE: u32 = 1;
const ROUND_UP: u32 = 2;
const ROUND_SILU: u32 = 4;
const ROUND_MAT: u32 = 1;
const ROUND_MUL: u32 = 2;

tessera_device::device_module!(
    smlb_source_text,
    smlb_source_with = Cuda("shared_mlp_batched.kernel", KERNEL)
);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum WKind {
    Bf16,
    Mxfp8,
}

impl WKind {
    fn from_form(form: &dyn Stored) -> Option<Self> {
        match form.name() {
            n if n == BF16_FORM.name() => Some(Self::Bf16),
            "mxfp8" => Some(Self::Mxfp8),
            _ => None,
        }
    }

    fn k_align(self) -> usize {
        match self {
            Self::Bf16 => 64,
            Self::Mxfp8 => 128,
        }
    }

    fn row_bytes(self, k: usize) -> Option<usize> {
        match self {
            Self::Bf16 => k.checked_mul(2),
            Self::Mxfp8 => (k / 32).checked_mul(33),
        }
    }

    fn needs(self) -> Needs {
        match self {
            Self::Bf16 => Needs {
                bf16_tile: true,
                ..needs(Backend::Cuda, SMEM_BF, THREADS)
            },
            Self::Mxfp8 => Needs {
                mxfp8_tile: true,
                ..needs(Backend::Cuda, SMEM_MX, THREADS)
            },
        }
    }
}

fn form_bf16(form: &dyn Stored) -> Option<bool> {
    match form.name() {
        n if n == F32_FORM.name() => Some(false),
        n if n == BF16_FORM.name() => Some(true),
        _ => None,
    }
}

fn pick_divisor(n: usize, want: usize, cap: usize) -> usize {
    let hi = cap.min(n);
    let mut best = 1;
    let mut best_diff = want.saturating_sub(1);
    for d in 2..=hi {
        if !n.is_multiple_of(d) {
            continue;
        }
        let diff = d.abs_diff(want);
        if diff < best_diff || (diff == best_diff && d > best) {
            best = d;
            best_diff = diff;
        }
    }
    best
}

fn pick_ks(m: usize, n: usize, k: usize, kind: WKind, dual: bool) -> usize {
    let fast_unit = match kind {
        WKind::Mxfp8 if k.is_multiple_of(512) => 512,
        WKind::Mxfp8 => 128,
        WKind::Bf16 if k.is_multiple_of(128) => 128,
        WKind::Bf16 => 64,
    };
    let chunks = k / fast_unit;
    let bn = if dual { 8 } else { 16 };
    let bm = if m <= 8 { 8 } else { 16 };
    let base = (n / bn) * m.div_ceil(bm);
    if chunks <= 1 || base >= SPLIT_MIN_BASE {
        return 1;
    }
    let cap = SPLIT_CAP.min(chunks);
    let want = SPLIT_TARGET.div_ceil(base).clamp(1, cap);
    pick_divisor(chunks, want, cap)
}

pub(crate) fn check_bounds(
    kind: WKind,
    dual: bool,
    m: usize,
    n: usize,
    k: usize,
    ks: usize,
) -> Option<()> {
    let bn = if dual { 8 } else { 16 };
    let max_m = if !dual && kind == WKind::Bf16 {
        MAX_M_DOWN_BF
    } else {
        MAX_M
    };
    let k_align = kind.k_align();
    if !(MIN_M..=max_m).contains(&m)
        || n == 0
        || n > MAX_N
        || k == 0
        || k > MAX_K
        || ks == 0
        || !n.is_multiple_of(bn)
        || !k.is_multiple_of(k_align)
        || !(k / k_align).is_multiple_of(ks)
    {
        return None;
    }
    let nb = n / bn;
    let bm = if m <= 8 { 8 } else { 16 };
    let down = m.div_ceil(bm);
    u32::try_from(m).ok()?;
    u32::try_from(n).ok()?;
    u32::try_from(k).ok()?;
    u32::try_from(ks).ok()?;
    u32::try_from(nb.checked_mul(ks)?).ok()?;
    u32::try_from(nb.checked_mul(down)?).ok()?;
    m.checked_mul(n)?;
    m.checked_mul(k)?;
    let row_bytes = kind.row_bytes(k)?;
    n.checked_mul(row_bytes)?;
    if ks > 1 {
        let mult = if dual { 2 } else { 1 };
        ks.checked_mul(m)?.checked_mul(n)?.checked_mul(mult)?;
    }
    Some(())
}

fn io_defs(
    x_bf16: bool,
    y_bf16: bool,
    s_bf16: bool,
    r_bf16: bool,
    exact: bool,
) -> Vec<(&'static str, usize)> {
    let mut defs = Vec::new();
    if x_bf16 {
        defs.push(("X_BF16", 1));
    }
    if y_bf16 {
        defs.push(("Y_BF16", 1));
    }
    if s_bf16 {
        defs.push(("S_BF16", 1));
    }
    if r_bf16 {
        defs.push(("R_BF16", 1));
    }
    if exact && !x_bf16 {
        defs.push(("BF16_EXACT", 1));
    }
    defs
}

fn grid_dims(m: usize, n: usize, ks: usize, dual: bool) -> (usize, usize) {
    let nb = n / if dual { 8 } else { 16 };
    let bm = if m <= 8 { 8 } else { 16 };
    (nb * ks, m.div_ceil(bm))
}

fn step_k(kind: WKind, k: usize, ks: usize) -> usize {
    let chunks = k / kind.k_align();
    let ch_per = chunks / ks;
    match kind {
        WKind::Mxfp8 => {
            if ch_per.is_multiple_of(4) {
                512
            } else {
                128
            }
        }
        WKind::Bf16 => {
            if ch_per.is_multiple_of(2) {
                128
            } else {
                64
            }
        }
    }
}

fn tile_ops(kind: WKind, bm: usize, sk: usize, exact: bool, x_bf16: bool) -> Ops {
    let passes = if kind == WKind::Bf16 && exact && !x_bf16 {
        2
    } else {
        1
    };
    let flops = (passes * 2 * bm * 16 * sk / THREADS) as f64;
    let loads = match kind {
        WKind::Mxfp8 => {
            (16 * (sk / 32) * 33 / 16) as f64 / THREADS as f64
                + (bm * sk / 16) as f64 / THREADS as f64
        }
        WKind::Bf16 => {
            (16 * sk * 2 / 16) as f64 / THREADS as f64 + (bm * sk / 8) as f64 / THREADS as f64
        }
    };
    Ops {
        bf16_flops: flops,
        e4m3: if kind == WKind::Mxfp8 {
            (bm * sk / THREADS) as f64
        } else {
            0.0
        },
        loads,
        width: 16.0,
        fresh: 1.0,
        ..Ops::default()
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.form.suffixed("shared_swiglu_batched_cuda"),
    sizes = [self.m, self.n, self.k],
    work = 2 * self.m * self.n * self.k,
    order = Order::PerConfig,
    needs = self.kind.needs(),
    accepts = swiglu_accepts,
    emits = swiglu_emits,
    source = swiglu_source(self),
    launches = swiglu_launches,
    shape = Shape::grid(grid_dims(self.m, self.n, self.ks, true), THREADS),
    load = swiglu_load,
    load_key = load_key((
        self.m,
        self.n,
        self.k,
        self.ks,
        self.kind,
        self.x_bf16,
        self.y_bf16,
        self.exact,
        self.flags,
    )),
    unproven,
)]
struct SharedSwigluBatched {
    m: usize,
    n: usize,
    k: usize,
    ks: usize,
    kind: WKind,
    x_bf16: bool,
    y_bf16: bool,
    exact: bool,
    flags: u32,
    form: &'static dyn Stored,
}

fn swiglu_accepts(k: &SharedSwigluBatched, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form_bf16(form) == Some(k.x_bf16),
        1 | 2 => form.name() == k.form.name(),
        _ => false,
    }
}

fn swiglu_emits(k: &SharedSwigluBatched, form: &dyn Stored) -> bool {
    form_bf16(form) == Some(k.y_bf16)
}

fn swiglu_entry(kind: WKind, m: usize, ks: usize) -> &'static str {
    match (kind, m > 8, ks > 1) {
        (WKind::Mxfp8, false, false) => "smlb_swiglu_mxfp8_r8",
        (WKind::Mxfp8, true, false) => "smlb_swiglu_mxfp8_r16",
        (WKind::Mxfp8, false, true) => "smlb_swiglu_mxfp8_r8_sk",
        (WKind::Mxfp8, true, true) => "smlb_swiglu_mxfp8_r16_sk",
        (WKind::Bf16, false, false) => "smlb_swiglu_bf16_r8",
        (WKind::Bf16, true, false) => "smlb_swiglu_bf16_r16",
        (WKind::Bf16, false, true) => "smlb_swiglu_bf16_r8_sk",
        (WKind::Bf16, true, true) => "smlb_swiglu_bf16_r16_sk",
    }
}

fn swiglu_source(k: &SharedSwigluBatched) -> Source {
    smlb_source_with(
        swiglu_entry(k.kind, k.m, k.ks),
        io_defs(k.x_bf16, k.y_bf16, false, false, k.exact),
    )
}

fn swiglu_load(k: &SharedSwigluBatched, _: usize) -> Option<Load> {
    let (across, down) = grid_dims(k.m, k.n, k.ks, true);
    let sk = step_k(k.kind, k.k, k.ks);
    let bm = if k.m <= 8 { 8 } else { 16 };
    let x_elem = if k.x_bf16 { 2 } else { 4 };
    let y_elem = if k.y_bf16 { 2 } else { 4 };
    let w_bytes = k.form.bytes(k.n * k.k) as f64;
    let part_bytes = if k.ks > 1 {
        (8 * k.ks * k.m * k.n) as f64
    } else {
        0.0
    };
    Some(Load {
        threads: across * down * THREADS,
        group: THREADS,
        trips: (k.k as f64 / (sk * k.ks) as f64).max(1.0),
        trip: tile_ops(k.kind, bm, sk, k.exact, k.x_bf16),
        reads: vec![w_bytes, w_bytes, (x_elem * k.m * k.k) as f64],
        written: (y_elem * k.m * k.n) as f64 + part_bytes,
        flight: 1024.0,
        ..Load::default()
    })
}

fn pack_launch(args: Vec<Arg>, shape: Option<Shape>) -> Vec<Launch> {
    vec![Launch {
        args,
        shape: shape.expect("grid shape"),
    }]
}

fn swiglu_launches(k: &SharedSwigluBatched, step: &Step) -> Vec<Launch> {
    let mut args = vec![step.read(0), step.read(1), step.read(2), step.out()];
    if k.ks > 1 {
        args.extend([step.out_at(1), step.out_at(2)]);
    }
    args.extend([Arg::count(k.m), Arg::count(k.n), Arg::count(k.k)]);
    if k.ks > 1 {
        args.push(Arg::count(k.ks));
    }
    args.push(Arg::value(&k.flags));
    pack_launch(args, k.shape())
}

fn down_name(k: &SharedDownBatched) -> &'static str {
    let base = if k.has_res {
        "shared_down_scaled_add_batched_cuda"
    } else {
        "shared_down_scaled_batched_cuda"
    };
    k.form.suffixed(base)
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = down_name(self),
    sizes = [self.m, self.n, self.k],
    work = self.m * self.n * self.k,
    order = Order::PerConfig,
    needs = self.kind.needs(),
    accepts = down_accepts,
    emits = down_emits,
    source = down_source(self),
    launches = down_launches,
    shape = Shape::grid(grid_dims(self.m, self.n, self.ks, false), THREADS),
    load = down_load,
    load_key = load_key((
        self.m,
        self.n,
        self.k,
        self.ks,
        self.kind,
        self.has_res,
        self.x_bf16,
        self.s_bf16,
        self.r_bf16,
        self.y_bf16,
        self.exact,
        self.flags,
    )),
    unproven,
)]
struct SharedDownBatched {
    m: usize,
    n: usize,
    k: usize,
    ks: usize,
    kind: WKind,
    has_res: bool,
    x_bf16: bool,
    s_bf16: bool,
    r_bf16: bool,
    y_bf16: bool,
    exact: bool,
    flags: u32,
    form: &'static dyn Stored,
}

fn down_accepts(k: &SharedDownBatched, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form_bf16(form) == Some(k.x_bf16),
        1 => form.name() == k.form.name(),
        2 => form_bf16(form) == Some(k.s_bf16),
        3 if k.has_res => form_bf16(form) == Some(k.r_bf16),
        _ => false,
    }
}

fn down_emits(k: &SharedDownBatched, form: &dyn Stored) -> bool {
    form_bf16(form) == Some(k.y_bf16)
}

fn down_entry(kind: WKind, m: usize, ks: usize) -> &'static str {
    match (kind, m > 8, ks > 1) {
        (WKind::Mxfp8, false, false) => "smlb_down_mxfp8_r8",
        (WKind::Mxfp8, true, false) => "smlb_down_mxfp8_r16",
        (WKind::Mxfp8, false, true) => "smlb_down_mxfp8_r8_sk",
        (WKind::Mxfp8, true, true) => "smlb_down_mxfp8_r16_sk",
        (WKind::Bf16, false, false) => "smlb_down_bf16_r8",
        (WKind::Bf16, true, false) => "smlb_down_bf16_r16",
        (WKind::Bf16, false, true) => "smlb_down_bf16_r8_sk",
        (WKind::Bf16, true, true) => "smlb_down_bf16_r16_sk",
    }
}

fn down_source(k: &SharedDownBatched) -> Source {
    smlb_source_with(
        down_entry(k.kind, k.m, k.ks),
        io_defs(k.x_bf16, k.y_bf16, k.s_bf16, k.r_bf16, k.exact),
    )
}

fn down_load(k: &SharedDownBatched, _: usize) -> Option<Load> {
    let (across, down) = grid_dims(k.m, k.n, k.ks, false);
    let sk = step_k(k.kind, k.k, k.ks);
    let bm = if k.m <= 8 { 8 } else { 16 };
    let x_elem = if k.x_bf16 { 2 } else { 4 };
    let s_elem = if k.s_bf16 { 2 } else { 4 };
    let r_elem = if k.r_bf16 { 2 } else { 4 };
    let y_elem = if k.y_bf16 { 2 } else { 4 };
    let mut reads = vec![
        (down * k.form.bytes(k.n * k.k)) as f64,
        (x_elem * k.m * k.k) as f64,
        (s_elem * k.m) as f64,
    ];
    if k.has_res {
        reads.push((r_elem * k.m * k.n) as f64);
    }
    let part_bytes = if k.ks > 1 {
        (4 * k.ks * k.m * k.n) as f64
    } else {
        0.0
    };
    Some(Load {
        threads: across * down * THREADS,
        group: THREADS,
        trips: (k.k as f64 / (sk * k.ks) as f64).max(1.0),
        trip: tile_ops(k.kind, bm, sk, k.exact, k.x_bf16),
        reads,
        written: (y_elem * k.m * k.n) as f64 + part_bytes,
        flight: 1024.0,
        ..Load::default()
    })
}

fn down_launches(k: &SharedDownBatched, step: &Step) -> Vec<Launch> {
    let has_res = u32::from(k.has_res);
    let resid = step.read(if k.has_res { 3 } else { 0 });
    let mut args = vec![step.read(0), step.read(1), step.read(2), resid, step.out()];
    if k.ks > 1 {
        args.extend([step.out_at(1), step.out_at(2)]);
    }
    args.extend([Arg::count(k.m), Arg::count(k.n), Arg::count(k.k)]);
    if k.ks > 1 {
        args.push(Arg::count(k.ks));
    }
    args.extend([Arg::value(&has_res), Arg::value(&k.flags)]);
    pack_launch(args, k.shape())
}

/// Peels unshared last-axis expand to per-row scale tensor.
fn peel_scale(tree: &Tree, mut cur: T, m: usize, n: usize) -> Option<(T, bool)> {
    let start_form = tree.node(cur).form;
    let s_bf16 = form_bf16(start_form)?;
    let form_name = start_form.name();
    let mut saw_expand = false;
    while !tree.root(cur) {
        let node = tree.node(cur);
        if node.form.name() != form_name {
            return None;
        }
        match node.term {
            Term::Op(Op::View(View::Expand { axis, .. })) => {
                if saw_expand
                    || axis as usize + 1 != node.shape.len()
                    || node.shape.last().copied() != Some(n)
                {
                    return None;
                }
                let src = *node.args.first()?;
                if tree.node(src).shape.last().copied() != Some(1) {
                    return None;
                }
                saw_expand = true;
                cur = src;
            }
            Term::Op(Op::View(View::Reshape(_))) => {
                let src = *node.args.first()?;
                if !saw_expand {
                    if tree.node(src).shape.last().copied() != Some(n) {
                        return None;
                    }
                } else if tree.elements(src) != m {
                    return None;
                }
                cur = src;
            }
            _ => break,
        }
    }
    if saw_expand && tree.elements(cur) == m && tree.node(cur).form.name() == form_name {
        Some((cur, s_bf16))
    } else {
        None
    }
}

fn propose_swiglu(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    if node.term != Term::Stage(Stage::Mul) {
        return None;
    }
    let y_bf16 = form_bf16(node.form)?;
    let [a, b] = node.args[..] else {
        return None;
    };
    if a == b {
        return None;
    }
    for (silu_t, up_t) in [(a, b), (b, a)] {
        if tree.root(silu_t) || tree.root(up_t) {
            continue;
        }
        let s_node = tree.node(silu_t);
        let u_node = tree.node(up_t);
        if s_node.term != Term::Stage(Stage::Act(Act::Silu)) || u_node.term != Term::Op(Op::Matmul)
        {
            continue;
        }
        let Some(silu_bf16) = form_bf16(s_node.form) else {
            continue;
        };
        let Some(up_bf16) = form_bf16(u_node.form) else {
            continue;
        };
        let [gate_t] = s_node.args[..] else {
            continue;
        };
        if tree.root(gate_t) {
            continue;
        }
        let g_node = tree.node(gate_t);
        if g_node.term != Term::Op(Op::Matmul) {
            continue;
        }
        let Some(gate_bf16) = form_bf16(g_node.form) else {
            continue;
        };
        let [x_g, w_gate] = g_node.args[..] else {
            continue;
        };
        let [x_u, w_up] = u_node.args[..] else {
            continue;
        };
        if x_g != x_u || !tree.leaf(w_gate) || !tree.leaf(w_up) {
            continue;
        }
        let Some(x_bf16) = form_bf16(tree.node(x_g).form) else {
            continue;
        };
        let wg_node = tree.node(w_gate);
        let wu_node = tree.node(w_up);
        let [n, k] = wg_node.shape[..] else {
            continue;
        };
        if wu_node.shape != wg_node.shape || wg_node.form.name() != wu_node.form.name() {
            continue;
        }
        if k == 0 || n == 0 || tree.node(x_g).shape.last().copied() != Some(k) {
            continue;
        }
        if node.shape.last().copied() != Some(n) {
            continue;
        }
        let x_elems = tree.elements(x_g);
        if !x_elems.is_multiple_of(k) {
            continue;
        }
        let m = x_elems / k;
        if m.checked_mul(n) != Some(tree.elements(at)) {
            continue;
        }
        let Some(kind) = WKind::from_form(wg_node.form) else {
            continue;
        };
        let exact =
            tree.compute_at(gate_t) != Compute::Bf16 || tree.compute_at(up_t) != Compute::Bf16;
        if kind == WKind::Mxfp8 && exact {
            continue;
        }
        let ks = pick_ks(m, n, k, kind, true);
        check_bounds(kind, true, m, n, k, ks)?;
        let mut flags = 0u32;
        if gate_bf16 {
            flags |= ROUND_GATE;
        }
        if up_bf16 {
            flags |= ROUND_UP;
        }
        if silu_bf16 {
            flags |= ROUND_SILU;
        }
        let kernel = SharedSwigluBatched {
            m,
            n,
            k,
            ks,
            kind,
            x_bf16,
            y_bf16,
            exact,
            flags,
            form: wg_node.form,
        };
        let mut draft = Draft::new(kernel, [x_g, w_gate, w_up], m * n);
        if ks > 1 {
            let (_, down) = grid_dims(m, n, ks, true);
            draft = draft.scratch(ks * m * n * 2).counters((n / 8) * down);
        }
        return Some(vec![draft]);
    }
    None
}

struct DownSite {
    x: T,
    w: T,
    scale: T,
    m: usize,
    n: usize,
    k: usize,
    kind: WKind,
    x_bf16: bool,
    s_bf16: bool,
    mat_bf16: bool,
    mul_bf16: bool,
    exact: bool,
    form: &'static dyn Stored,
}

fn match_down(tree: &Tree, mul_t: T) -> Option<DownSite> {
    let m_node = tree.node(mul_t);
    if m_node.term != Term::Stage(Stage::Mul) {
        return None;
    }
    let mul_bf16 = form_bf16(m_node.form)?;
    let [u, v] = m_node.args[..] else {
        return None;
    };
    if u == v {
        return None;
    }
    for (mat_t, scale_t) in [(u, v), (v, u)] {
        if tree.root(mat_t) {
            continue;
        }
        let mat_node = tree.node(mat_t);
        if mat_node.term != Term::Op(Op::Matmul) {
            continue;
        }
        let Some(mat_bf16) = form_bf16(mat_node.form) else {
            continue;
        };
        let [x, w] = mat_node.args[..] else {
            continue;
        };
        if !tree.leaf(w) {
            continue;
        }
        let Some(x_bf16) = form_bf16(tree.node(x).form) else {
            continue;
        };
        let w_node = tree.node(w);
        let [n, k] = w_node.shape[..] else {
            continue;
        };
        if k == 0 || n == 0 || tree.node(x).shape.last().copied() != Some(k) {
            continue;
        }
        if m_node.shape.last().copied() != Some(n) {
            continue;
        }
        let x_elems = tree.elements(x);
        if !x_elems.is_multiple_of(k) {
            continue;
        }
        let m = x_elems / k;
        if !(MIN_M..=MAX_M).contains(&m) || m.checked_mul(n) != Some(tree.elements(mul_t)) {
            continue;
        }
        let Some((scale, s_bf16)) = peel_scale(tree, scale_t, m, n) else {
            continue;
        };
        if scale == mat_t {
            continue;
        }
        let Some(kind) = WKind::from_form(w_node.form) else {
            continue;
        };
        let exact = tree.compute_at(mat_t) != Compute::Bf16;
        if kind == WKind::Mxfp8 && exact {
            continue;
        }
        return Some(DownSite {
            x,
            w,
            scale,
            m,
            n,
            k,
            kind,
            x_bf16,
            s_bf16,
            mat_bf16,
            mul_bf16,
            exact,
            form: w_node.form,
        });
    }
    None
}

fn build_down(site: DownSite, resid: Option<(T, bool)>, y_bf16: bool) -> Option<Vec<Draft>> {
    let ks = pick_ks(site.m, site.n, site.k, site.kind, false);
    check_bounds(site.kind, false, site.m, site.n, site.k, ks)?;
    let has_res = resid.is_some();
    let mut flags = 0u32;
    if site.mat_bf16 {
        flags |= ROUND_MAT;
    }
    if has_res && site.mul_bf16 {
        flags |= ROUND_MUL;
    }
    let kernel = SharedDownBatched {
        m: site.m,
        n: site.n,
        k: site.k,
        ks,
        kind: site.kind,
        has_res,
        x_bf16: site.x_bf16,
        s_bf16: site.s_bf16,
        r_bf16: resid.is_some_and(|(_, bf)| bf),
        y_bf16,
        exact: site.exact,
        flags,
        form: site.form,
    };
    let mut reads = vec![site.x, site.w, site.scale];
    if let Some((r, _)) = resid {
        reads.push(r);
    }
    let mut draft = Draft::new(kernel, reads, site.m * site.n);
    if ks > 1 {
        let (_, down) = grid_dims(site.m, site.n, ks, false);
        draft = draft
            .scratch(ks * site.m * site.n)
            .counters((site.n / 16) * down);
    }
    Some(vec![draft])
}

fn propose_down(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    let y_bf16 = form_bf16(node.form)?;
    if node.term == Term::Stage(Stage::Add) {
        let [a, b] = node.args[..] else {
            return None;
        };
        if a == b {
            return None;
        }
        for (mul_t, resid) in [(a, b), (b, a)] {
            if tree.root(mul_t) {
                continue;
            }
            let r_node = tree.node(resid);
            let Some(r_bf16) = form_bf16(r_node.form) else {
                continue;
            };
            let Some(site) = match_down(tree, mul_t) else {
                continue;
            };
            if r_node.shape.last().copied() != Some(site.n)
                || node.shape.last().copied() != Some(site.n)
                || tree.elements(resid) != site.m * site.n
                || tree.elements(at) != site.m * site.n
            {
                continue;
            }
            return build_down(site, Some((resid, r_bf16)), y_bf16);
        }
        return None;
    }
    if node.term == Term::Stage(Stage::Mul) {
        let site = match_down(tree, at)?;
        return build_down(site, None, y_bf16);
    }
    None
}

cuda_rule!("shared_swiglu_batched_cuda", propose_swiglu);
cuda_rule!("shared_down_scaled_batched_cuda", propose_down);
