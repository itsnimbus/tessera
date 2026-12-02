//! Fused CUDA GDN decay/rate gates and multi-row scalar sigmoid projection.

use tessera_device::cuda_rule;
use tessera_graph::{Act, Op, Order, Stage};
use tessera_lower::form::Load as Stored;
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Ops, Shape, Source, Step, T, Term, Tree, load_key,
};

const DUAL_THREADS: usize = 128;
const EPI_THREADS: usize = 256;
const SCALAR_THREADS: usize = 128;
const MAX_DUAL_ROWS: usize = 64;
pub(crate) const MAX_DUAL_K: usize = (u32::MAX as usize) - 1024;
pub(crate) const MAX_SCALAR_K: usize = (u32::MAX as usize) - 256;
pub(crate) const MAX_ROWS: usize = (u32::MAX as usize) - 4;
pub(crate) const MAX_COLS: usize = (i32::MAX as usize) / 2;
pub(crate) const MAX_EPI_TOTAL: usize = (u32::MAX as usize) - EPI_THREADS;

const F_X_BF16: u32 = 1 << 0;
const F_W_BF16: u32 = 1 << 1;
const F_BIAS_BF16: u32 = 1 << 2;
const F_ALOG_BF16: u32 = 1 << 3;
const F_RATE_BF16: u32 = 1 << 4;
const F_DECAY_BF16: u32 = 1 << 5;
const F_ROUND_A: u32 = 1 << 6;
const F_ROUND_B: u32 = 1 << 7;
const F_ROUND_EXP: u32 = 1 << 8;

fn flag_bit(on: bool, bit: u32) -> u32 {
    if on { bit } else { 0 }
}

mod base {
    use super::*;

    tessera_lower::kernel_base! {
        abstract {}
        concrete {
            dual_threads: GDN_DUAL_THREADS = 128;
            dual_min_groups: GDN_DUAL_MIN_GROUPS = 4;
            epi_threads: GDN_EPI_THREADS = 256;
            epi_min_groups: GDN_EPI_MIN_GROUPS = 4;
        }
    }

    const fn required(_: &Port) -> &'static [&'static str] {
        &[
            "dual_threads",
            "dual_min_groups",
            "epi_threads",
            "epi_min_groups",
        ]
    }

    pub fn check(tree: &Tree, at: T, port: &'static Port) -> Option<Result<Vec<Draft>, String>> {
        propose_gdn_gates(tree, at, port).map(Ok)
    }
}

tessera_lower::kernel_module! {
    file = "gdn_gates.cu",
    base = base,
    rule = "cuda_gdn_gates",
}

fn gdn_tune(port: &'static base::Port, tree: &Tree, rows: usize) -> base::Tune {
    let target = Target {
        rows: rows as u64,
        chip: &tree.chip,
    };
    port.tune(&tree.knobs, &target)
}

fn float_bf16(form: &dyn Stored) -> Option<bool> {
    match form.name() {
        "f32" => Some(false),
        "bf16" => Some(true),
        _ => None,
    }
}

fn form_matches(form: &dyn Stored, bf16: bool) -> bool {
    form.name() == if bf16 { "bf16" } else { "f32" }
}

fn check_dual_bounds(m: usize, n: usize, k: usize, w_bf16: bool, x_bf16: bool) -> Option<()> {
    if m == 0 || m > MAX_DUAL_ROWS || m > MAX_ROWS {
        return None;
    }
    if n == 0 || n > MAX_COLS || k < 8 || !k.is_multiple_of(8) || k > MAX_DUAL_K {
        return None;
    }
    let w_elem = if w_bf16 { 2usize } else { 4usize };
    let x_elem = if x_bf16 { 2usize } else { 4usize };
    n.checked_mul(k)?.checked_mul(w_elem)?;
    m.checked_mul(k)?.checked_mul(x_elem)?;
    m.checked_mul(n)?.checked_mul(4)?;
    Some(())
}

pub(crate) fn check_scalar_bounds(m: usize, k: usize, w_bf16: bool, x_bf16: bool) -> Option<()> {
    if !(2..=MAX_ROWS).contains(&m) || k < 8 || !k.is_multiple_of(8) || k > MAX_SCALAR_K {
        return None;
    }
    let w_elem = if w_bf16 { 2usize } else { 4usize };
    let x_elem = if x_bf16 { 2usize } else { 4usize };
    k.checked_mul(w_elem)?;
    m.checked_mul(k)?.checked_mul(x_elem)?;
    m.checked_mul(4)?;
    Some(())
}

pub(crate) fn check_epi_bounds(total: usize, n: usize) -> Option<()> {
    if total == 0 || n == 0 || total > MAX_EPI_TOTAL || !total.is_multiple_of(n) {
        return None;
    }
    total.checked_mul(4)?;
    Some(())
}

#[cfg(test)]
pub(crate) fn dual_bounds_ok(m: usize, n: usize, k: usize) -> bool {
    check_dual_bounds(m, n, k, true, false).is_some()
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.m == 1 { "cuda_gdn_gates_m1" } else { "cuda_gdn_gates_rm4" },
    sizes = [self.m, self.n, self.k],
    work = 2 * self.m * self.n * self.k,
    guess = GUESS * 0.15,
    order = Order::PerConfig,
    needs = PORT.module.needs(if self.m == 1 { 16 } else { 64 }, DUAL_THREADS),
    accepts = dual_accepts,
    emits = dual_emits,
    emits_at = dual_emits_at,
    source = dual_source(self),
    launches = dual_launches,
    shape = dual_shape(self),
    load = dual_load,
    load_key = load_key((
        self.m,
        self.n,
        self.k,
        self.x_bf16,
        self.w_bf16,
        self.bias_bf16,
        self.alog_bf16,
        self.rate_bf16,
        self.decay_bf16,
        self.decay_scale.to_bits(),
        self.round_mask,
        self.tune,
    )),
)]
struct GdnGatesDual {
    m: usize,
    n: usize,
    k: usize,
    x_bf16: bool,
    w_bf16: bool,
    bias_bf16: bool,
    alog_bf16: bool,
    rate_bf16: bool,
    decay_bf16: bool,
    decay_scale: f32,
    round_mask: u32,
    tune: base::Tune,
}

fn dual_shape(k: &GdnGatesDual) -> Shape {
    Shape::Grid {
        across: 2 * k.n,
        down: if k.m == 1 { 1 } else { k.m.div_ceil(4) },
        threads: DUAL_THREADS,
    }
}

fn dual_accepts(k: &GdnGatesDual, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form_matches(form, k.x_bf16),
        1 | 4 => form_matches(form, k.w_bf16),
        2 => form_matches(form, k.bias_bf16),
        3 => form_matches(form, k.alog_bf16),
        _ => false,
    }
}

fn dual_emits(k: &GdnGatesDual, form: &dyn Stored) -> bool {
    form_matches(form, k.rate_bf16)
}

fn dual_emits_at(k: &GdnGatesDual, output: usize, form: &dyn Stored) -> bool {
    match output {
        0 => form_matches(form, k.rate_bf16),
        1 => form_matches(form, k.decay_bf16),
        _ => false,
    }
}

fn dual_source(k: &GdnGatesDual) -> Source {
    let entry = if k.m == 1 {
        "gdn_gates_dual_m1"
    } else {
        "gdn_gates_dual_rm4"
    };
    PORT.source(k.tune, entry)
}

fn dual_flags(k: &GdnGatesDual) -> u32 {
    flag_bit(k.x_bf16, F_X_BF16)
        | flag_bit(k.w_bf16, F_W_BF16)
        | flag_bit(k.bias_bf16, F_BIAS_BF16)
        | flag_bit(k.alog_bf16, F_ALOG_BF16)
        | flag_bit(k.rate_bf16, F_RATE_BF16)
        | flag_bit(k.decay_bf16, F_DECAY_BF16)
        | k.round_mask
}

fn dual_load(k: &GdnGatesDual, _: usize) -> Option<Load> {
    let down = if k.m == 1 { 1 } else { k.m.div_ceil(4) };
    let groups = 2 * k.n * down;
    let w_bytes = (k.n * k.k * if k.w_bf16 { 2 } else { 4 }) as f64;
    let x_bytes = (k.m * k.k * if k.x_bf16 { 2 } else { 4 }) as f64;
    let out_bytes = (k.m * k.n * if k.rate_bf16 { 2 } else { 4 }
        + k.m * k.n * if k.decay_bf16 { 2 } else { 4 }) as f64;
    let rows_per = if k.m == 1 { 1.0 } else { k.m.min(4) as f64 };
    Some(Load {
        threads: groups * DUAL_THREADS,
        group: DUAL_THREADS,
        trips: (k.k as f64 / 1024.0).max(1.0),
        trip: Ops {
            float: 8.0 * rows_per,
            int: 4.0 * rows_per,
            loads: 1.0 + rows_per,
            width: 16.0,
            fresh: 1.0,
            ..Ops::default()
        },
        reads: vec![w_bytes, w_bytes, x_bytes],
        written: out_bytes,
        flight: 512.0,
        ..Load::default()
    })
}

fn dual_launches(k: &GdnGatesDual, step: &Step) -> Vec<Launch> {
    let mut args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.read(3),
        step.read(4),
        step.out_at(0),
        step.out_at(1),
    ];
    if k.m > 1 {
        args.push(Arg::count(k.m));
    }
    let flags = dual_flags(k);
    args.push(Arg::count(k.n));
    args.push(Arg::count(k.k));
    args.push(Arg::value(&k.decay_scale));
    args.push(Arg::value(&flags));
    vec![Launch {
        args,
        shape: dual_shape(k),
    }]
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_gdn_decay_epi",
    sizes = [self.total, self.n],
    work = self.total * 4,
    guess = GUESS * 0.25,
    order = Order::PerConfig,
    needs = PORT.module.needs(0, EPI_THREADS),
    accepts = epi_accepts,
    emits = epi_emits,
    source = epi_source(self),
    launches = epi_launches,
    shape = epi_shape(self),
    load = epi_load,
    load_key = load_key((
        self.total,
        self.n,
        self.a_bf16,
        self.bias_bf16,
        self.alog_bf16,
        self.decay_bf16,
        self.decay_scale.to_bits(),
        self.exp_bf16,
        self.tune,
    )),
)]
struct GdnDecayEpi {
    total: usize,
    n: usize,
    a_bf16: bool,
    bias_bf16: bool,
    alog_bf16: bool,
    decay_bf16: bool,
    decay_scale: f32,
    exp_bf16: bool,
    tune: base::Tune,
}

fn epi_shape(k: &GdnDecayEpi) -> Shape {
    Shape::Grid {
        across: k.total.div_ceil(EPI_THREADS),
        down: 1,
        threads: EPI_THREADS,
    }
}

fn epi_accepts(k: &GdnDecayEpi, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form_matches(form, k.a_bf16),
        1 => form_matches(form, k.bias_bf16),
        2 => form_matches(form, k.alog_bf16),
        _ => false,
    }
}

fn epi_emits(k: &GdnDecayEpi, form: &dyn Stored) -> bool {
    form_matches(form, k.decay_bf16)
}

fn epi_source(k: &GdnDecayEpi) -> Source {
    PORT.source(k.tune, "gdn_decay_epi")
}

fn epi_flags(k: &GdnDecayEpi) -> u32 {
    flag_bit(k.a_bf16, F_X_BF16)
        | flag_bit(k.bias_bf16, F_BIAS_BF16)
        | flag_bit(k.alog_bf16, F_ALOG_BF16)
        | flag_bit(k.decay_bf16, F_DECAY_BF16)
        | flag_bit(k.exp_bf16, F_ROUND_EXP)
}

fn epi_load(k: &GdnDecayEpi, _: usize) -> Option<Load> {
    let groups = k.total.div_ceil(EPI_THREADS);
    let a_bytes = (k.total * if k.a_bf16 { 2 } else { 4 }) as f64;
    let out_bytes = (k.total * if k.decay_bf16 { 2 } else { 4 }) as f64;
    Some(Load {
        threads: groups * EPI_THREADS,
        group: EPI_THREADS,
        trips: 1.0,
        trip: Ops {
            float: 6.0,
            special: 3.0,
            loads: 3.0,
            width: 4.0,
            ..Ops::default()
        },
        reads: vec![a_bytes],
        written: out_bytes,
        ..Load::default()
    })
}

fn epi_launches(k: &GdnDecayEpi, step: &Step) -> Vec<Launch> {
    let flags = epi_flags(k);
    vec![Launch {
        args: vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.out(),
            Arg::count(k.total),
            Arg::count(k.n),
            Arg::value(&k.decay_scale),
            Arg::value(&flags),
        ],
        shape: epi_shape(k),
    }]
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_scalar_gate",
    sizes = [self.m, 1, self.k],
    work = self.m * self.k,
    guess = GUESS * 0.2,
    order = Order::PerConfig,
    needs = PORT.module.needs(0, SCALAR_THREADS),
    accepts = scalar_accepts,
    emits = scalar_emits,
    source = scalar_source(self),
    launches = scalar_launches,
    shape = scalar_shape(self),
    load = scalar_load,
    load_key = load_key((
        self.m,
        self.k,
        self.x_bf16,
        self.w_bf16,
        self.y_bf16,
        self.mm_bf16,
        self.tune,
    )),
)]
struct ScalarGateCuda {
    m: usize,
    k: usize,
    x_bf16: bool,
    w_bf16: bool,
    y_bf16: bool,
    mm_bf16: bool,
    tune: base::Tune,
}

fn scalar_shape(k: &ScalarGateCuda) -> Shape {
    Shape::Grid {
        across: k.m.div_ceil(4),
        down: 1,
        threads: SCALAR_THREADS,
    }
}

fn scalar_accepts(k: &ScalarGateCuda, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form_matches(form, k.x_bf16),
        1 => form_matches(form, k.w_bf16),
        _ => false,
    }
}

fn scalar_emits(k: &ScalarGateCuda, form: &dyn Stored) -> bool {
    form_matches(form, k.y_bf16)
}

fn scalar_source(k: &ScalarGateCuda) -> Source {
    PORT.source(k.tune, "gdn_scalar_gate_mr")
}

fn scalar_flags(k: &ScalarGateCuda) -> u32 {
    flag_bit(k.x_bf16, F_X_BF16)
        | flag_bit(k.w_bf16, F_W_BF16)
        | flag_bit(k.y_bf16, F_RATE_BF16)
        | flag_bit(k.mm_bf16, F_ROUND_B)
}

fn scalar_load(k: &ScalarGateCuda, _: usize) -> Option<Load> {
    let groups = k.m.div_ceil(4);
    let x_bytes = (k.m * k.k * if k.x_bf16 { 2 } else { 4 }) as f64;
    let w_bytes = (k.k * if k.w_bf16 { 2 } else { 4 }) as f64;
    let out_bytes = (k.m * if k.y_bf16 { 2 } else { 4 }) as f64;
    Some(Load {
        threads: groups * SCALAR_THREADS,
        group: SCALAR_THREADS,
        trips: (k.k as f64 / 256.0).max(1.0),
        trip: Ops {
            float: 8.0,
            int: 4.0,
            loads: 2.0,
            width: 16.0,
            fresh: 1.0,
            ..Ops::default()
        },
        reads: vec![x_bytes, w_bytes],
        written: out_bytes,
        flight: 512.0,
        ..Load::default()
    })
}

fn scalar_launches(k: &ScalarGateCuda, step: &Step) -> Vec<Launch> {
    let flags = scalar_flags(k);
    vec![Launch {
        args: vec![
            step.read(0),
            step.read(1),
            step.out(),
            Arg::count(k.m),
            Arg::count(k.k),
            Arg::value(&flags),
        ],
        shape: scalar_shape(k),
    }]
}

struct DecayParts {
    a_in: T,
    dt_bias: T,
    a_log: T,
    n: usize,
    total: usize,
    decay_scale: f32,
    decay_bf16: bool,
    bias_bf16: bool,
    alog_bf16: bool,
    exp_bf16: bool,
}

fn unshared_bf16_stage(tree: &Tree, t: T, is_bf16: bool) -> bool {
    is_bf16 && matches!(tree.node(t).term, Term::Stage(_)) && !tree.root(t)
}

fn match_decay_parts(tree: &Tree, at: T) -> Option<DecayParts> {
    let node = tree.node(at);
    let Term::Stage(Stage::Scale(decay_scale)) = node.term else {
        return None;
    };
    if !decay_scale.is_finite() {
        return None;
    }
    let decay_bf16 = float_bf16(node.form)?;
    let [mul_t] = node.args[..] else {
        return None;
    };
    let mul_node = tree.node(mul_t);
    if tree.root(mul_t) || mul_node.term != Term::Stage(Stage::Mul) {
        return None;
    }
    float_bf16(mul_node.form)?;
    let [u, v] = mul_node.args[..] else {
        return None;
    };
    if u == v {
        return None;
    }
    let total = tree.elements(at);
    let &n = node.shape.last()?;
    if n == 0 || !total.is_multiple_of(n) {
        return None;
    }
    // Match canonical softplus * exp order only for BF16 parity.
    let (sp_t, exp_t) = (u, v);
    let sp_node = tree.node(sp_t);
    let exp_node = tree.node(exp_t);
    if tree.root(sp_t)
        || tree.root(exp_t)
        || sp_node.term != Term::Stage(Stage::Act(Act::Softplus))
        || exp_node.term != Term::Stage(Stage::Act(Act::Exp))
    {
        return None;
    }
    float_bf16(sp_node.form)?;
    let exp_bf16 = float_bf16(exp_node.form)?;
    let [add_t] = sp_node.args[..] else {
        return None;
    };
    let [a_log] = exp_node.args[..] else {
        return None;
    };
    if tree.elements(a_log) != n || tree.node(a_log).shape.last() != Some(&n) {
        return None;
    }
    let alog_bf16 = float_bf16(tree.node(a_log).form)?;
    if unshared_bf16_stage(tree, a_log, alog_bf16) {
        return None;
    }
    let add_node = tree.node(add_t);
    if tree.root(add_t) || add_node.term != Term::Stage(Stage::Add) {
        return None;
    }
    float_bf16(add_node.form)?;
    let [p, q] = add_node.args[..] else {
        return None;
    };
    if p == q {
        return None;
    }
    let mut best = None;
    for (a_in, dt_bias) in [(p, q), (q, p)] {
        if tree.node(a_in).shape != node.shape
            || tree.elements(a_in) != total
            || tree.elements(dt_bias) != n
            || tree.node(dt_bias).shape.last() != Some(&n)
        {
            continue;
        }
        let Some(bias_bf16) = float_bf16(tree.node(dt_bias).form) else {
            continue;
        };
        if unshared_bf16_stage(tree, dt_bias, bias_bf16) {
            continue;
        }
        let cand = DecayParts {
            a_in,
            dt_bias,
            a_log,
            n,
            total,
            decay_scale,
            decay_bf16,
            bias_bf16,
            alog_bf16,
            exp_bf16,
        };
        if tree.node(dt_bias).shape.len() == 1 || tree.leaf(dt_bias) {
            return Some(cand);
        }
        best = Some(cand);
    }
    best
}

struct MatmulParts {
    x: T,
    w: T,
    m: usize,
    n: usize,
    k: usize,
    x_bf16: bool,
    w_bf16: bool,
    mm_bf16: bool,
}

fn match_matmul(tree: &Tree, mm_t: T) -> Option<MatmulParts> {
    let mm = tree.node(mm_t);
    if tree.root(mm_t) || mm.term != Term::Op(Op::Matmul) {
        return None;
    }
    let mm_bf16 = float_bf16(mm.form)?;
    let [x, w] = mm.args[..] else {
        return None;
    };
    if !tree.leaf(w) {
        return None;
    }
    let w_node = tree.node(w);
    let x_node = tree.node(x);
    let [n, k] = w_node.shape[..] else {
        return None;
    };
    let (&x_k, lead) = x_node.shape.split_last()?;
    if x_k != k {
        return None;
    }
    let m: usize = lead.iter().product();
    if tree.elements(x) != m.checked_mul(k)? || tree.elements(mm_t) != m.checked_mul(n)? {
        return None;
    }
    let x_bf16 = float_bf16(x_node.form)?;
    let w_bf16 = float_bf16(w_node.form)?;
    Some(MatmulParts {
        x,
        w,
        m,
        n,
        k,
        x_bf16,
        w_bf16,
        mm_bf16,
    })
}

fn propose_gdn_gates(tree: &Tree, at: T, port: &'static base::Port) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    if node.term != Term::Stage(Stage::Act(Act::Sigmoid)) {
        return None;
    }
    let rate_bf16 = float_bf16(node.form)?;
    let [b_mm] = node.args[..] else {
        return None;
    };
    let b = match_matmul(tree, b_mm)?;
    check_dual_bounds(b.m, b.n, b.k, b.w_bf16, b.x_bf16)?;
    let want_c = tree.compute_at(at);
    for i in ((b.x.0 + 1)..at.0).rev() {
        let t_decay = T(i);
        if tree.outputs.iter().any(|(o, _)| *o == t_decay) {
            continue;
        }
        if ((t_decay.0 + 1)..=at.0)
            .map(T)
            .any(|u| tree.node(u).args.contains(&t_decay))
        {
            continue;
        }
        let Some(dp) = match_decay_parts(tree, t_decay) else {
            continue;
        };
        if dp.n != b.n || dp.total != b.m * b.n || tree.compute_at(t_decay) != want_c {
            continue;
        }
        let Some(a) = match_matmul(tree, dp.a_in) else {
            continue;
        };
        if a.x != b.x
            || a.m != b.m
            || a.n != b.n
            || a.k != b.k
            || a.x_bf16 != b.x_bf16
            || a.w_bf16 != b.w_bf16
        {
            continue;
        }
        let round_mask = flag_bit(a.mm_bf16, F_ROUND_A)
            | flag_bit(b.mm_bf16, F_ROUND_B)
            | flag_bit(dp.exp_bf16, F_ROUND_EXP);
        let kernel = GdnGatesDual {
            m: b.m,
            n: b.n,
            k: b.k,
            x_bf16: b.x_bf16,
            w_bf16: b.w_bf16,
            bias_bf16: dp.bias_bf16,
            alog_bf16: dp.alog_bf16,
            rate_bf16,
            decay_bf16: dp.decay_bf16,
            decay_scale: dp.decay_scale,
            round_mask,
            tune: gdn_tune(port, tree, b.m),
        };
        let draft = Draft::new(kernel, [b.x, a.w, dp.dt_bias, dp.a_log, b.w], b.m * b.n)
            .also(t_decay, b.m * b.n);
        return Some(vec![draft]);
    }
    None
}

fn propose_decay_epi(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let dp = match_decay_parts(tree, at)?;
    let a_bf16 = float_bf16(tree.node(dp.a_in).form)?;
    if unshared_bf16_stage(tree, dp.a_in, a_bf16) {
        return None;
    }
    check_epi_bounds(dp.total, dp.n)?;
    let kernel = GdnDecayEpi {
        total: dp.total,
        n: dp.n,
        a_bf16,
        bias_bf16: dp.bias_bf16,
        alog_bf16: dp.alog_bf16,
        decay_bf16: dp.decay_bf16,
        decay_scale: dp.decay_scale,
        exp_bf16: dp.exp_bf16,
        tune: gdn_tune(&PORT, tree, dp.total / dp.n),
    };
    Some(vec![Draft::new(
        kernel,
        [dp.a_in, dp.dt_bias, dp.a_log],
        dp.total,
    )])
}

fn propose_scalar_gate(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    if node.term != Term::Stage(Stage::Act(Act::Sigmoid)) {
        return None;
    }
    let y_bf16 = float_bf16(node.form)?;
    let [mm_t] = node.args[..] else {
        return None;
    };
    let s = match_matmul(tree, mm_t)?;
    if s.n != 1 {
        return None;
    }
    check_scalar_bounds(s.m, s.k, s.w_bf16, s.x_bf16)?;
    let kernel = ScalarGateCuda {
        m: s.m,
        k: s.k,
        x_bf16: s.x_bf16,
        w_bf16: s.w_bf16,
        y_bf16,
        mm_bf16: s.mm_bf16,
        tune: gdn_tune(&PORT, tree, s.m),
    };
    Some(vec![Draft::new(kernel, [s.x, s.w], s.m)])
}

cuda_rule!("cuda_gdn_decay_epi", propose_decay_epi);
cuda_rule!("cuda_scalar_gate", propose_scalar_gate);
