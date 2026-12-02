//! Single-row fused CUDA SwiGLU GEMV and scalar-gated down+residual GEMV.

use tessera_device::{cuda_rule, f32_only};
use tessera_graph::{Act, Op, Order, Stage, View};
use tessera_lower::form::Load as Stored;
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Ops, Shape, Source, Step, T, Term, Tree, load_key,
};

const WARPS: usize = 2;
const THREADS: usize = WARPS * 32;
pub(crate) const MAX_ROWS: usize = (u32::MAX as usize) - WARPS;
pub(crate) const MAX_K: usize = (u32::MAX as usize) - 256;

mod base {
    use super::*;

    tessera_lower::kernel_base! {
        abstract {}
        concrete {
            min_groups: SMLP_MIN_GROUPS = 8;
        }
    }

    const fn required(_: &Port) -> &'static [&'static str] {
        &["min_groups"]
    }

    pub fn check(tree: &Tree, at: T, port: &'static Port) -> Option<Result<Vec<Draft>, String>> {
        propose_swiglu(tree, at, port).map(Ok)
    }
}

tessera_lower::kernel_module! {
    file = "shared_mlp.cu",
    base = base,
    rule = "shared_swiglu_cuda",
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum WeightKind {
    Bf16,
    Mxfp8,
    Int4,
}

impl WeightKind {
    fn from_form(form: &dyn Stored) -> Option<Self> {
        match form.name() {
            "bf16" => Some(Self::Bf16),
            "mxfp8" => Some(Self::Mxfp8),
            "int4_g32" => Some(Self::Int4),
            _ => None,
        }
    }

    fn row_bytes(self, k: usize) -> Option<usize> {
        match self {
            Self::Bf16 => k.checked_mul(2),
            Self::Mxfp8 => (k / 32).checked_mul(33),
            Self::Int4 => (k / 32).checked_mul(18),
        }
    }

    fn step_k(self) -> f64 {
        let _ = self;
        256.0
    }

    fn trip_ops(self, dual: bool) -> Ops {
        let m = if dual { 1.5 } else { 1.0 };
        match self {
            Self::Bf16 => Ops {
                float: 8.0 * m,
                int: 8.0 * m,
                loads: if dual { 3.0 } else { 2.0 },
                width: 16.0,
                fresh: 1.0,
                ..Ops::default()
            },
            Self::Mxfp8 => Ops {
                float: 12.0 * m,
                int: 8.0 * m,
                e4m3: 8.0 * m,
                loads: if dual { 3.0 } else { 2.0 },
                width: 16.0,
                fresh: 1.0,
                ..Ops::default()
            },
            Self::Int4 => Ops {
                float: 12.0 * m,
                int: 12.0 * m,
                loads: if dual { 3.0 } else { 2.0 },
                width: 16.0,
                fresh: 1.0,
                ..Ops::default()
            },
        }
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.form.suffixed("shared_swiglu_cuda"),
    sizes = [1, self.n, self.k],
    work = 2 * self.n * self.k,
    guess = GUESS * 0.2,
    order = Order::PerConfig,
    needs = PORT.module.needs(0, THREADS),
    accepts = swiglu_accepts,
    emits = f32_only,
    source = swiglu_source(self),
    launches = swiglu_launches,
    shape = Shape::Grid {
        across: self.n.div_ceil(WARPS),
        down: 1,
        threads: THREADS,
    },
    load = swiglu_load,
    load_key = load_key((self.n, self.k, self.kind, self.tune)),
)]
struct SharedSwigluCuda {
    n: usize,
    k: usize,
    kind: WeightKind,
    form: &'static dyn Stored,
    tune: base::Tune,
}

fn swiglu_accepts(k: &SharedSwigluCuda, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == "f32",
        1 | 2 => form.name() == k.form.name(),
        _ => false,
    }
}

fn swiglu_source(k: &SharedSwigluCuda) -> Source {
    let entry = match k.kind {
        WeightKind::Bf16 => "smlp_swiglu_bf16",
        WeightKind::Mxfp8 => "smlp_swiglu_mxfp8",
        WeightKind::Int4 => "smlp_swiglu_int4",
    };
    PORT.source(k.tune, entry)
}

fn swiglu_load(k: &SharedSwigluCuda, _: usize) -> Option<Load> {
    let groups = k.n.div_ceil(WARPS);
    let w_bytes = k.form.bytes(k.n * k.k) as f64;
    Some(Load {
        threads: groups * THREADS,
        group: THREADS,
        trips: (k.k as f64 / k.kind.step_k()).max(1.0),
        trip: k.kind.trip_ops(true),
        reads: vec![w_bytes, w_bytes, (4 * k.k) as f64],
        written: (4 * k.n) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn swiglu_launches(k: &SharedSwigluCuda, step: &Step) -> Vec<Launch> {
    vec![Launch {
        args: vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.out(),
            Arg::count(k.n),
            Arg::count(k.k),
        ],
        shape: k.shape().expect("a grid"),
    }]
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.form.suffixed(if self.has_residual {
        "shared_down_scaled_add_cuda"
    } else {
        "shared_down_scaled_cuda"
    }),
    sizes = [1, self.n, self.k],
    work = self.n * self.k,
    guess = GUESS * 0.2,
    order = Order::PerConfig,
    needs = PORT.module.needs(0, THREADS),
    accepts = down_accepts,
    emits = f32_only,
    source = down_source(self),
    launches = down_launches,
    shape = Shape::Grid {
        across: self.n.div_ceil(WARPS),
        down: 1,
        threads: THREADS,
    },
    load = down_load,
    load_key = load_key((self.n, self.k, self.kind, self.has_residual, self.tune)),
)]
struct SharedDownScaledCuda {
    n: usize,
    k: usize,
    kind: WeightKind,
    has_residual: bool,
    form: &'static dyn Stored,
    tune: base::Tune,
}

fn down_accepts(k: &SharedDownScaledCuda, input: usize, form: &dyn Stored) -> bool {
    match input {
        1 => form.name() == k.form.name(),
        0 | 2 => form.name() == "f32",
        3 if k.has_residual => form.name() == "f32",
        _ => false,
    }
}

fn down_source(k: &SharedDownScaledCuda) -> Source {
    let entry = match k.kind {
        WeightKind::Bf16 => "smlp_down_bf16",
        WeightKind::Mxfp8 => "smlp_down_mxfp8",
        WeightKind::Int4 => "smlp_down_int4",
    };
    PORT.source(k.tune, entry)
}

fn down_load(k: &SharedDownScaledCuda, _: usize) -> Option<Load> {
    let groups = k.n.div_ceil(WARPS);
    let mut reads = vec![k.form.bytes(k.n * k.k) as f64, (4 * k.k) as f64, 4.0];
    if k.has_residual {
        reads.push((4 * k.n) as f64);
    }
    Some(Load {
        threads: groups * THREADS,
        group: THREADS,
        trips: (k.k as f64 / k.kind.step_k()).max(1.0),
        trip: k.kind.trip_ops(false),
        reads,
        written: (4 * k.n) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn down_launches(k: &SharedDownScaledCuda, step: &Step) -> Vec<Launch> {
    let has_res = u32::from(k.has_residual);
    let residual = step.read(if k.has_residual { 3 } else { 0 });
    vec![Launch {
        args: vec![
            step.read(0),
            step.read(1),
            step.read(2),
            residual,
            step.out(),
            Arg::count(k.n),
            Arg::count(k.k),
            Arg::value(&has_res),
        ],
        shape: k.shape().expect("a grid"),
    }]
}

pub(crate) fn check_single_row_bounds(kind: WeightKind, n: usize, k: usize) -> Option<()> {
    if n == 0 || k == 0 || n > MAX_ROWS || k > MAX_K || !k.is_multiple_of(32) {
        return None;
    }
    let groups = n.div_ceil(WARPS);
    u32::try_from(n).ok()?;
    u32::try_from(k).ok()?;
    u32::try_from(groups).ok()?;
    let row_bytes = kind.row_bytes(k)?;
    n.checked_mul(row_bytes)?;
    Some(())
}

/// Peels unshared views down to a 1-element `f32` scalar.
fn peel_scalar_scale(tree: &Tree, mut t: T) -> Option<T> {
    let mut saw_expand = false;
    while !tree.root(t) {
        let node = tree.node(t);
        if node.form.name() != "f32" {
            return None;
        }
        match node.term {
            Term::Op(Op::View(View::Expand { .. })) => {
                saw_expand = true;
                t = *node.args.first()?;
            }
            Term::Op(Op::View(View::Reshape(_))) => {
                t = *node.args.first()?;
            }
            _ => break,
        }
    }
    if (saw_expand || tree.elements(t) == 1)
        && tree.elements(t) == 1
        && tree.node(t).form.name() == "f32"
    {
        Some(t)
    } else {
        None
    }
}

fn propose_swiglu(tree: &Tree, at: T, port: &'static base::Port) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    if node.term != Term::Stage(Stage::Mul) || node.form.name() != "f32" {
        return None;
    }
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
        if s_node.term != Term::Stage(Stage::Act(Act::Silu))
            || s_node.form.name() != "f32"
            || u_node.term != Term::Op(Op::Matmul)
            || u_node.form.name() != "f32"
        {
            continue;
        }
        let [gate_t] = s_node.args[..] else {
            continue;
        };
        if tree.root(gate_t) {
            continue;
        }
        let g_node = tree.node(gate_t);
        if g_node.term != Term::Op(Op::Matmul) || g_node.form.name() != "f32" {
            continue;
        }
        let [x_g, w_gate] = g_node.args[..] else {
            continue;
        };
        let [x_u, w_up] = u_node.args[..] else {
            continue;
        };
        if x_g != x_u || !tree.leaf(w_gate) || !tree.leaf(w_up) {
            continue;
        }
        if tree.node(x_g).form.name() != "f32" {
            continue;
        }
        let wg_node = tree.node(w_gate);
        let wu_node = tree.node(w_up);
        let [n, k] = wg_node.shape[..] else {
            continue;
        };
        if wu_node.shape != wg_node.shape || wg_node.form.name() != wu_node.form.name() {
            continue;
        }
        if tree.elements(x_g) != k || tree.elements(at) != n {
            continue;
        }
        let Some(kind) = WeightKind::from_form(wg_node.form) else {
            continue;
        };
        check_single_row_bounds(kind, n, k)?;
        let target = Target {
            rows: 1,
            chip: &tree.chip,
        };
        let kernel = SharedSwigluCuda {
            n,
            k,
            kind,
            form: wg_node.form,
            tune: port.tune(&tree.knobs, &target),
        };
        return Some(vec![Draft::new(kernel, [x_g, w_gate, w_up], n)]);
    }
    None
}

struct ScaledDownSite {
    x: T,
    w: T,
    scale: T,
    n: usize,
    k: usize,
    kind: WeightKind,
    form: &'static dyn Stored,
}

fn match_scaled_matmul(tree: &Tree, mul_t: T) -> Option<ScaledDownSite> {
    let m_node = tree.node(mul_t);
    if m_node.term != Term::Stage(Stage::Mul) || m_node.form.name() != "f32" {
        return None;
    }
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
        if mat_node.term != Term::Op(Op::Matmul) || mat_node.form.name() != "f32" {
            continue;
        }
        let Some(scale) = peel_scalar_scale(tree, scale_t) else {
            continue;
        };
        if scale == mat_t {
            continue;
        }
        let [x, w] = mat_node.args[..] else {
            continue;
        };
        if !tree.leaf(w) || tree.node(x).form.name() != "f32" {
            continue;
        }
        let w_node = tree.node(w);
        let [n, k] = w_node.shape[..] else {
            continue;
        };
        if tree.elements(x) != k || tree.elements(mul_t) != n {
            continue;
        }
        let Some(kind) = WeightKind::from_form(w_node.form) else {
            continue;
        };
        check_single_row_bounds(kind, n, k)?;
        return Some(ScaledDownSite {
            x,
            w,
            scale,
            n,
            k,
            kind,
            form: w_node.form,
        });
    }
    None
}

fn propose_down_scaled(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    if node.form.name() != "f32" {
        return None;
    }
    if node.term == Term::Stage(Stage::Add) {
        let [a, b] = node.args[..] else {
            return None;
        };
        if a == b {
            return None;
        }
        for (mul_t, residual) in [(a, b), (b, a)] {
            if tree.root(mul_t) || tree.node(residual).form.name() != "f32" {
                continue;
            }
            let Some(site) = match_scaled_matmul(tree, mul_t) else {
                continue;
            };
            if tree.elements(residual) != site.n || tree.elements(at) != site.n {
                continue;
            }
            let target = Target {
                rows: 1,
                chip: &tree.chip,
            };
            let kernel = SharedDownScaledCuda {
                n: site.n,
                k: site.k,
                kind: site.kind,
                has_residual: true,
                form: site.form,
                tune: PORT.tune(&tree.knobs, &target),
            };
            return Some(vec![Draft::new(
                kernel,
                [site.x, site.w, site.scale, residual],
                site.n,
            )]);
        }
        return None;
    }
    if node.term == Term::Stage(Stage::Mul) {
        let site = match_scaled_matmul(tree, at)?;
        let target = Target {
            rows: 1,
            chip: &tree.chip,
        };
        let kernel = SharedDownScaledCuda {
            n: site.n,
            k: site.k,
            kind: site.kind,
            has_residual: false,
            form: site.form,
            tune: PORT.tune(&tree.knobs, &target),
        };
        return Some(vec![Draft::new(
            kernel,
            [site.x, site.w, site.scale],
            site.n,
        )]);
    }
    None
}

cuda_rule!("shared_down_scaled_cuda", propose_down_scaled);
