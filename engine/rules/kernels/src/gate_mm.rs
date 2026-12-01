//! The fused low-rank gate, blend and norm site and kernel.

use crate::gate::{GateMatch, f32_only, match_normed, peel_mul_pair, peel_slice, row_dims};
use tessera_graph::{Act, Op, Order, Stage};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Compute, Draft, GUESS, Kernel, Launch, Load, Ops, Shape, Step, T, Term, Tree, load_key,
};

const LANES: usize = 32;
/// The text has one entry for each rank.
const RANKS: [usize; 3] = [32, 64, 128];
/// Fewer rows run faster unfused.
const MIN_ROWS: usize = 2048;

tessera_lower::kernel_base! {
    abstract {
        name: &'static str,
        // One entry for each of `RANKS`.
        entries: [&'static str; 3],
    }
    concrete {
        // One lane group for each tile row.
        warps: GATE_MM_WARPS = 8;
        // Each lane holds four columns of a trip.
        cols: GATE_MM_COLS = 128;
        // One shared row of a trip, with padding.
        pitch: GATE_MM_PITCH = 132;
    }
}

/// The launch shape and the load read each value.
const fn required(_: &Port) -> &'static [&'static str] {
    &["warps", "cols", "pitch"]
}

fn threads(tune: Tune) -> usize {
    tune.warps() * LANES
}

/// Two gates, each with two stages of float rows.
fn group_bytes(tune: Tune) -> usize {
    2 * 2 * tune.warps() * tune.pitch() * 4
}

#[derive(Clone, Copy, Debug)]
struct GateMmNormSpec {
    rows: usize,
    width: usize,
    rank: usize,
    stride_h: usize,
    off_h: usize,
    stride_m: usize,
    off_m: usize,
    scale_a: f32,
    eps: f32,
    w_bf16: bool,
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.port.name,
    sizes = [self.spec.rows, self.spec.width, self.spec.rank],
    work = self.spec.rows * self.spec.width * (self.spec.rank * 2 + 4),
    guess = GUESS * 0.5,
    accepts = gate_mm_norm_accepts,
    emits = f32_only,
    needs = self.port.module.needs(group_bytes(self.tune), threads(self.tune)),
    order = Order::PerConfig,
    source = self.port.source(self.tune, self.entry()),
    launches = gate_mm_norm_launches,
    load = gate_mm_norm_load,
    load_key = load_key((
        self.spec.rows,
        self.spec.width,
        self.spec.rank,
        self.spec.w_bf16,
        self.port.name,
        self.tune,
    )),
)]
struct GateMmNorm {
    spec: GateMmNormSpec,
    port: &'static Port,
    tune: Tune,
}

impl GateMmNorm {
    fn entry(&self) -> &'static str {
        let at = RANKS.iter().position(|&r| r == self.spec.rank);
        self.port.entries[at.expect("the site matched a rank")]
    }
}

fn gate_mm_norm_accepts(k: &GateMmNorm, input: usize, form: &dyn Stored) -> bool {
    match input {
        0..=2 => form.name() == F32_FORM.name(),
        3 | 4 => form.name() == BF16_FORM.name(),
        5 => {
            form.name()
                == if k.spec.w_bf16 {
                    BF16_FORM.name()
                } else {
                    F32_FORM.name()
                }
        }
        _ => false,
    }
}

fn gate_mm_norm_load(k: &GateMmNorm, _: usize) -> Option<Load> {
    let s = &k.spec;
    let threads = threads(k.tune);
    let buf = (4 * s.rows * s.width) as f64;
    let g_bytes = (4 * s.rows * s.rank) as f64;
    let w_bytes = (2 * s.width * s.rank) as f64;
    let nw_bytes = ((if s.w_bf16 { 2 } else { 4 }) * s.width) as f64;
    let groups = s.rows.div_ceil(k.tune.warps());
    let ks = s.rank / 16;
    Some(Load {
        threads: groups * threads,
        group: threads,
        trips: s.width.div_ceil(k.tune.cols()) as f64,
        trip: Ops {
            float: 24.0,
            int: (8 * ks + 12) as f64,
            special: 4.0,
            loads: (8 * ks + 4) as f64,
            stores: 2.0,
            shared: 10.0,
            fresh: 1.0,
            width: 16.0,
            bf16_flops: (16 * s.rank) as f64,
            ..Ops::default()
        },
        reads: vec![buf, buf, buf, g_bytes, w_bytes, w_bytes, nw_bytes],
        written: 2.0 * buf,
        flight: 256.0,
        group_bytes: group_bytes(k.tune) as f64,
    })
}

fn gate_mm_norm_launches(k: &GateMmNorm, step: &Step) -> Vec<Launch> {
    let s = &k.spec;
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.read(3),
        step.read(4),
        step.read(5),
        step.out(),
        Arg::value(&s.scale_a),
        Arg::value(&s.eps),
        Arg::count(s.rows),
        Arg::count(s.width),
        Arg::count(s.stride_h),
        Arg::count(s.off_h),
        Arg::count(s.stride_m),
        Arg::count(s.off_m),
        Arg::count(usize::from(s.w_bf16)),
    ];
    let shape = Shape::Grid {
        across: s.rows.div_ceil(k.tune.warps()),
        down: 1,
        threads: threads(k.tune),
    };
    vec![Launch { args, shape }]
}

fn peel_bf16_matmul_tanh(tree: &Tree, t: T, rows: usize, width: usize) -> Option<(T, T, usize)> {
    if tree.root(t) || tree.node(t).term != Term::Stage(Stage::Act(Act::Tanh)) {
        return None;
    }
    let mm = tree.node(t).args[0];
    if tree.root(mm) || tree.node(mm).term != Term::Op(Op::Matmul) {
        return None;
    }
    if tree.compute_at(mm) != Compute::Bf16 {
        return None;
    }
    let &[g, w] = tree.node(mm).args.as_slice() else {
        return None;
    };
    if tree.node(g).form.name() != F32_FORM.name() || tree.node(w).form.name() != BF16_FORM.name() {
        return None;
    }
    let [n, k] = tree.node(w).shape[..] else {
        return None;
    };
    if n != width || !RANKS.contains(&k) || tree.elements(g) != rows * k {
        return None;
    }
    Some((g, w, k))
}

/// Drafts the fused gate with `port`'s file.
pub fn check(tree: &Tree, at: T, port: &'static Port) -> Option<Result<Vec<Draft>, String>> {
    let (rows, width) = row_dims(tree, at)?;
    if !width.is_multiple_of(64) || rows < MIN_ROWS {
        return None;
    }
    let len = rows * width;
    let normed = match_normed(tree, at, rows, width)?;
    let (w_norm, eps, w_bf16) = (normed.w, normed.eps, normed.w_bf16);
    let GateMatch { h, a, b, scale_a } = normed.gate;
    let (ax, ay) = peel_mul_pair(tree, a, len)?;
    let (bx, by) = peel_mul_pair(tree, b, len)?;
    let fg_raw = if ax == h {
        ay
    } else if ay == h {
        ax
    } else {
        return None;
    };
    let (msg_raw, mg_raw) = if is_matmul_tanh(tree, bx) {
        (by, bx)
    } else {
        (bx, by)
    };
    let (h_src, stride_h, off_h) = peel_slice(tree, h, rows, width);
    let (m_src, stride_m, off_m) = peel_slice(tree, msg_raw, rows, width);
    if !stride_h.is_multiple_of(2)
        || !off_h.is_multiple_of(2)
        || !stride_m.is_multiple_of(2)
        || !off_m.is_multiple_of(2)
    {
        return None;
    }
    let (g_f, w_fg, rank) = peel_bf16_matmul_tanh(tree, fg_raw, rows, width)?;
    let (g_m, w_mg, rank_m) = peel_bf16_matmul_tanh(tree, mg_raw, rows, width)?;
    if g_f != g_m || rank != rank_m {
        return None;
    }
    let target = Target {
        rows: rows as u64,
        chip: &tree.chip,
    };
    let tune = port.tune(&tree.knobs, &target);
    let spec = GateMmNormSpec {
        rows,
        width,
        rank,
        stride_h,
        off_h,
        stride_m,
        off_m,
        scale_a,
        eps,
        w_bf16,
    };
    Some(Ok(vec![Draft::new(
        GateMmNorm { spec, port, tune },
        vec![h_src, m_src, g_f, w_fg, w_mg, w_norm],
        len,
    )]))
}

fn is_matmul_tanh(tree: &Tree, t: T) -> bool {
    if tree.root(t) || tree.node(t).term != Term::Stage(Stage::Act(Act::Tanh)) {
        return false;
    }
    let inner = tree.node(t).args[0];
    !tree.root(inner) && tree.node(inner).term == Term::Op(Op::Matmul)
}
