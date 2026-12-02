//! Fused CUDA RMSNorm with output activation gate.

use tessera_device::f32_only;
use tessera_graph::{Act, Op, Order, Stage, View};
use tessera_lower::form::{Load as Stored, plain};
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Needs, Ops, Shape, Source, Step, T, Term, Tree,
    load_key,
};

const WARP_LANES: usize = 32;
pub(crate) const SMALL_ROW_LIMIT: usize = 256;
pub(crate) const MAX_ROWS: usize = (u32::MAX as usize) - 4;
pub(crate) const MAX_WIDTH: usize = (u32::MAX as usize) - 128;

fn pick_entry(warps: usize, w_bf16: bool) -> &'static str {
    match (warps, w_bf16) {
        (1, false) => "ng_w1_f32",
        (1, true) => "ng_w1_bf16",
        (_, false) => "ng_w4_f32",
        (_, true) => "ng_w4_bf16",
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.w_form.suffixed("norm_gate_cuda"),
    sizes = [self.rows, self.width, usize::from(self.silu)],
    work = self.rows * self.width,
    guess = GUESS * 0.2,
    order = Order::PerConfig,
    needs = ng_needs(self),
    accepts = ng_accepts,
    emits = f32_only,
    source = ng_source(self),
    launches = ng_launches,
    shape = Shape::Grid {
        across: self.rows.div_ceil(self.warps),
        down: 1,
        threads: self.warps * WARP_LANES,
    },
    load = ng_load,
    load_key = load_key((
        self.rows,
        self.width,
        self.warps,
        self.silu,
        self.w_form.name(),
        self.tune,
    )),
)]
struct NormGateCuda {
    rows: usize,
    width: usize,
    warps: usize,
    eps: f32,
    silu: bool,
    w_form: &'static dyn Stored,
    tune: base::Tune,
}

fn ng_needs(k: &NormGateCuda) -> Needs {
    PORT.module.needs(0, k.warps * WARP_LANES)
}

fn ng_accepts(k: &NormGateCuda, input: usize, form: &dyn Stored) -> bool {
    k.w_form.taken(input, 1, form)
}

fn ng_source(k: &NormGateCuda) -> Source {
    PORT.source(k.tune, pick_entry(k.warps, k.w_form.name() == "bf16"))
}

fn ng_load(k: &NormGateCuda, _: usize) -> Option<Load> {
    let elems = k.rows * k.width;
    let x_bytes = (4 * elems) as f64;
    let w_bytes = k.w_form.bytes(k.width) as f64;
    let trips = (k.width.div_ceil(128)) as f64;
    let reads = if k.width == 128 {
        vec![x_bytes, w_bytes, x_bytes]
    } else {
        vec![x_bytes, x_bytes, w_bytes, x_bytes]
    };
    Some(Load {
        threads: k.rows.div_ceil(k.warps) * k.warps * WARP_LANES,
        group: k.warps * WARP_LANES,
        trips,
        trip: Ops {
            float: 20.0,
            loads: 3.0,
            width: 16.0,
            fresh: 1.0,
            ..Ops::default()
        },
        reads,
        written: x_bytes,
        flight: 512.0,
        ..Load::default()
    })
}

fn ng_launches(k: &NormGateCuda, step: &Step) -> Vec<Launch> {
    let act_silu = u32::from(k.silu);
    vec![Launch {
        args: vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.out(),
            Arg::value(&k.eps),
            Arg::count(k.rows),
            Arg::count(k.width),
            Arg::value(&act_silu),
        ],
        shape: k.shape().expect("a grid"),
    }]
}

/// Peels unshared element-preserving reshapes off `t`.
fn peel_reshapes(tree: &Tree, mut t: T, len: usize) -> T {
    while !tree.root(t) {
        let node = tree.node(t);
        if !matches!(node.term, Term::Op(Op::View(View::Reshape(_)))) || node.form.name() != "f32" {
            break;
        }
        let Some(&inner) = node.args.first() else {
            break;
        };
        if tree.node(inner).form.name() != "f32" || tree.elements(inner) != len {
            break;
        }
        t = inner;
    }
    t
}

pub(crate) fn check_bounds(rows: usize, width: usize) -> Option<usize> {
    if rows == 0 || width == 0 || rows > MAX_ROWS || width > MAX_WIDTH || !width.is_multiple_of(4) {
        return None;
    }
    let warps = if rows <= SMALL_ROW_LIMIT { 1 } else { 4 };
    let groups = rows.div_ceil(warps);
    u32::try_from(rows).ok()?;
    u32::try_from(width).ok()?;
    u32::try_from(groups).ok()?;
    rows.checked_mul(width)?;
    Some(warps)
}

struct NgSite {
    x: T,
    w: T,
    z: T,
    eps: f32,
    silu: bool,
    rows: usize,
    width: usize,
    w_form: &'static dyn Stored,
}

fn match_site(tree: &Tree, at: T) -> Option<NgSite> {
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
    let len = tree.elements(at);
    if len == 0 {
        return None;
    }
    for (norm_t, gate_t) in [(a, b), (b, a)] {
        if tree.root(norm_t) || tree.root(gate_t) {
            continue;
        }
        let n_node = tree.node(norm_t);
        let g_node = tree.node(gate_t);
        if n_node.form.name() != "f32" || g_node.form.name() != "f32" {
            continue;
        }
        let Term::Stage(Stage::RmsNorm { eps }) = n_node.term else {
            continue;
        };
        if !eps.is_finite() || eps < 0.0 {
            continue;
        }
        let [x, w] = n_node.args[..] else {
            continue;
        };
        let silu = match g_node.term {
            Term::Stage(Stage::Act(Act::Sigmoid)) => false,
            Term::Stage(Stage::Act(Act::Silu)) => true,
            _ => continue,
        };
        let [z_raw] = g_node.args[..] else {
            continue;
        };
        let z = peel_reshapes(tree, z_raw, len);
        let x_node = tree.node(x);
        if x_node.form.name() != "f32" || tree.node(z).form.name() != "f32" {
            continue;
        }
        let w_form = plain(tree.node(w).form);
        if !matches!(w_form.name(), "f32" | "bf16") {
            continue;
        }
        let width = *x_node.shape.last()?;
        if width == 0
            || !width.is_multiple_of(4)
            || tree.elements(x) != len
            || tree.elements(z) != len
            || !len.is_multiple_of(width)
            || tree.elements(w) != width
        {
            continue;
        }
        let rows = len / width;
        if check_bounds(rows, width).is_none() {
            continue;
        }
        return Some(NgSite {
            x,
            w,
            z,
            eps,
            silu,
            rows,
            width,
            w_form,
        });
    }
    None
}

fn propose(tree: &Tree, at: T, port: &'static base::Port) -> Option<Vec<Draft>> {
    let site = match_site(tree, at)?;
    let warps = if site.rows <= SMALL_ROW_LIMIT { 1 } else { 4 };
    let target = Target {
        rows: site.rows as u64,
        chip: &tree.chip,
    };
    let kernel = NormGateCuda {
        rows: site.rows,
        width: site.width,
        warps,
        eps: site.eps,
        silu: site.silu,
        w_form: site.w_form,
        tune: port.tune(&tree.knobs, &target),
    };
    Some(vec![Draft::new(
        kernel,
        [site.x, site.w, site.z],
        site.rows * site.width,
    )])
}

mod base {
    use super::{Draft, T, Tree, propose};

    tessera_lower::kernel_base! {
        abstract {}
        concrete {
            w1_threads: NG_W1_THREADS = 32;
            w1_min_groups: NG_W1_MIN_GROUPS = 8;
            w4_threads: NG_W4_THREADS = 128;
            w4_min_groups: NG_W4_MIN_GROUPS = 4;
        }
    }

    const fn required(_: &Port) -> &'static [&'static str] {
        &["w1_threads", "w1_min_groups", "w4_threads", "w4_min_groups"]
    }

    pub fn check(tree: &Tree, at: T, port: &'static Port) -> Option<Result<Vec<Draft>, String>> {
        propose(tree, at, port).map(Ok)
    }
}

tessera_lower::kernel_module! {
    file = "norm_gate.cu",
    base = base,
    rule = "norm_gate_cuda",
}
