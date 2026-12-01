//! Fused dual-RMS concat and MXFP8 `Gate::down` site and kernel.

use crate::gate::{f32_only, peel_slice};
use crate::norm::RowCfg;
use tessera_graph::{Op, Order, Stage, View};
use tessera_lower::form::{F32_FORM, Load as Stored};
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Compute, Draft, GUESS, Kernel, Launch, Load, Ops, Shape, Step, T, Term, Tree, load_key,
};

const LANES: usize = 32;
const SMEM_B4N16: usize = 4672;
const SMEM_B8N16: usize = 4528;
const SMEM_B16N64: usize = 11_632;
const SMALL_F32_MAX_ROWS: usize = 8;
const LARGE_MIN_ROWS: usize = 128;
const MAX_SK_H: usize = 9;
const TARGET_CTAS: usize = 144;

tessera_lower::kernel_base! {
    abstract {
        name: &'static str,
        // Small F32, mid MX8, and large MX8 entries.
        entries: [&'static str; 3],
    }
    concrete {
        // Four warps per block.
        warps: GD_WARPS = 4;
        // Minimum resident blocks per SM.
        min_groups: GD_MIN_GROUPS = 4;
    }
}

/// The launch shape and load read the warp count.
const fn required(_: &Port) -> &'static [&'static str] {
    &["warps"]
}

const WARPS: usize = tessera_lower::module::at(&DEFINES, "warps");

fn read(tune: Tune, slot: usize) -> usize {
    tune.0[slot].expect("the text reads each define")
}

fn threads(tune: Tune) -> usize {
    read(tune, WARPS) * LANES
}

#[derive(Clone, Copy, Debug)]
struct GateDownSpec {
    rows: usize,
    n: usize,
    w_a: usize,
    w_b: usize,
    stride_a: usize,
    off_a: usize,
    stride_b: usize,
    off_b: usize,
    eps_a: f32,
    eps_b: f32,
    bm: usize,
    bn: usize,
    sk_h: usize,
}

impl GateDownSpec {
    fn smem(&self) -> usize {
        match (self.bm, self.bn) {
            (4, 16) => SMEM_B4N16,
            (8, 16) => SMEM_B8N16,
            _ => SMEM_B16N64,
        }
    }

    fn key(&self, name: &'static str, tune: Tune) -> u64 {
        load_key((
            self.rows, self.n, self.w_a, self.w_b, self.bm, self.bn, self.sk_h, name, tune,
        ))
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.port.name,
    sizes = [self.spec.rows, self.spec.n, self.spec.w_a + self.spec.w_b],
    work = self.spec.rows * self.spec.n * (self.spec.w_a + self.spec.w_b),
    guess = GUESS * 0.25,
    accepts = gate_down_accepts,
    emits = f32_only,
    needs = self.port.module.needs(self.spec.smem(), threads(self.tune)),
    order = Order::PerConfig,
    source = self.port.source(self.tune, self.entry()),
    launches = gate_down_launches,
    load = gate_down_load,
    load_key = self.spec.key(self.port.name, self.tune),
)]
struct GateDown {
    spec: GateDownSpec,
    port: &'static Port,
    tune: Tune,
}

impl GateDown {
    fn entry(&self) -> &'static str {
        match (self.spec.bm, self.spec.bn) {
            (4, 16) => self.port.entries[0],
            (8, 16) => self.port.entries[1],
            _ => self.port.entries[2],
        }
    }
}

fn gate_down_accepts(_: &GateDown, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 | 1 => form.name() == F32_FORM.name(),
        2 => form.name() == "mxfp8",
        _ => false,
    }
}

fn gate_down_load(k: &GateDown, _: usize) -> Option<Load> {
    let s = &k.spec;
    let th = threads(k.tune);
    let n_tiles = s.n / s.bn;
    let m_tiles = s.rows.div_ceil(s.bm);
    let total_z = 2 * s.sk_h;
    let groups = n_tiles * total_z * m_tiles;
    let st_max = (s.w_a / 128).max(s.w_b / 128);
    let trips = st_max.div_ceil(s.sk_h) as f64;
    let w_bytes = (s.n * ((s.w_a + s.w_b) / 32) * 33) as f64;
    let sk_bytes = (4 * total_z * s.rows * (s.n + n_tiles)) as f64;
    let active = s.rows.min(s.bm) as f64;
    let w_loads = (s.bn * 9) as f64 / th as f64;
    let x_loads = 0.25 * active;
    let held = match (s.bm, s.bn) {
        (4, 16) => 100.0,
        (8, 16) => 83.0,
        _ => 116.0,
    };
    Some(Load {
        threads: groups * th,
        group: th,
        trips,
        trip: Ops {
            loads: w_loads + x_loads,
            fresh: 1.0,
            width: 16.0,
            fp8_flops: (2 * s.bm * s.bn) as f64,
            held,
            e4m3: active,
            ..Ops::default()
        },
        reads: vec![
            (4 * s.rows * s.w_a) as f64,
            (4 * s.rows * s.w_b) as f64,
            w_bytes,
            sk_bytes,
        ],
        written: (4 * s.rows * s.n) as f64 + sk_bytes,
        flight: 256.0,
        group_bytes: s.smem() as f64,
    })
}

fn gate_down_launches(k: &GateDown, step: &Step) -> Vec<Launch> {
    let s = &k.spec;
    let n_tiles = s.n / s.bn;
    let m_tiles = s.rows.div_ceil(s.bm);
    let total_z = 2 * s.sk_h;
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.out(),
        step.out_at(1),
        step.out_at(2),
        Arg::value(&s.eps_a),
        Arg::value(&s.eps_b),
        Arg::count(s.rows),
        Arg::count(s.n),
        Arg::count(s.w_a),
        Arg::count(s.w_b),
        Arg::count(s.stride_a),
        Arg::count(s.off_a),
        Arg::count(s.stride_b),
        Arg::count(s.off_b),
        Arg::count(s.sk_h),
    ];
    let shape = Shape::Grid {
        across: n_tiles * total_z,
        down: m_tiles,
        threads: threads(k.tune),
    };
    vec![Launch { args, shape }]
}

fn rms_warps(cfg: RowCfg, rows: usize, width: usize) -> u32 {
    if cfg.use_block(rows, width) {
        cfg.warps(width)
    } else {
        1
    }
}

fn rms_tree_changed(tree: &Tree, rows: usize, w_a: usize, w_b: usize) -> bool {
    let def = RowCfg::default();
    let lane = RowCfg::of(tree, rows, "lane_norm");
    if rms_warps(lane, rows, w_a) != rms_warps(def, rows, w_a)
        || rms_warps(lane, rows, w_b) != rms_warps(def, rows, w_b)
    {
        return true;
    }
    if w_a == w_b {
        let pair = RowCfg::of(tree, rows, "pair_rms_concat");
        if rms_warps(pair, rows * 2, w_a) != rms_warps(def, rows * 2, w_a)
            || rms_warps(def, rows * 2, w_a) != rms_warps(def, rows, w_a)
        {
            return true;
        }
    }
    false
}

/// Drafts the fused `Gate::down` kernel with `port`'s file.
pub fn check(tree: &Tree, at: T, port: &'static Port) -> Option<Result<Vec<Draft>, String>> {
    let node = tree.node(at);
    if node.term != Term::Op(Op::Matmul)
        || node.form.name() != F32_FORM.name()
        || tree.compute_at(at) != Compute::Bf16
    {
        return None;
    }
    let &[x_raw, w] = node.args.as_slice() else {
        return None;
    };
    if tree.node(w).form.name() != "mxfp8" {
        return None;
    }
    let [n, k] = tree.node(w).shape[..] else {
        return None;
    };
    if tree.node(x_raw).form.name() != F32_FORM.name() {
        return None;
    }
    let concat = if !tree.root(x_raw)
        && matches!(tree.node(x_raw).term, Term::Op(Op::View(View::Reshape(_))))
    {
        tree.node(x_raw).args[0]
    } else {
        x_raw
    };
    if tree.root(concat)
        || tree.node(concat).term != Term::Op(Op::View(View::Concat))
        || tree.node(concat).form.name() != F32_FORM.name()
    {
        return None;
    }
    let &[left, right] = tree.node(concat).args.as_slice() else {
        return None;
    };
    if tree.root(left)
        || tree.root(right)
        || tree.node(left).form.name() != F32_FORM.name()
        || tree.node(right).form.name() != F32_FORM.name()
    {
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
    if w_a < 128
        || w_b < 128
        || !w_a.is_multiple_of(128)
        || !w_b.is_multiple_of(128)
        || w_a + w_b != k
    {
        return None;
    }
    let rows = tree.elements(a_in) / w_a;
    if rows == 0
        || rows * w_a != tree.elements(a_in)
        || rows * w_b != tree.elements(b_in)
        || tree.elements(at) != rows * n
    {
        return None;
    }
    let (a, stride_a, off_a) = peel_slice(tree, a_in, rows, w_a);
    let (b, stride_b, off_b) = peel_slice(tree, b_in, rows, w_b);
    if !stride_a.is_multiple_of(4)
        || !off_a.is_multiple_of(4)
        || !stride_b.is_multiple_of(4)
        || !off_b.is_multiple_of(4)
        || rms_tree_changed(tree, rows, w_a, w_b)
    {
        return None;
    }
    let (bm, bn) = if rows >= LARGE_MIN_ROWS && k.is_multiple_of(256) && n.is_multiple_of(64) {
        (16, 64)
    } else if (rows <= SMALL_F32_MAX_ROWS || (rows <= 32 && (!k.is_multiple_of(256) || k < 512)))
        && n.is_multiple_of(16)
    {
        (4, 16)
    } else if k.is_multiple_of(256) && n.is_multiple_of(16) {
        (8, 16)
    } else {
        return None;
    };
    let st_min = (w_a / 128).min(w_b / 128);
    let n_tiles = n / bn;
    let m_tiles = rows.div_ceil(bm);
    let base_ctas = 2 * m_tiles * n_tiles;
    let sk_h = TARGET_CTAS
        .div_ceil(base_ctas)
        .clamp(1, st_min.min(MAX_SK_H));
    let total_z = 2 * sk_h;
    let target = Target {
        rows: rows as u64,
        chip: &tree.chip,
    };
    let tune = port.tune(&tree.knobs, &target);
    let spec = GateDownSpec {
        rows,
        n,
        w_a,
        w_b,
        stride_a,
        off_a,
        stride_b,
        off_b,
        eps_a,
        eps_b,
        bm,
        bn,
        sk_h,
    };
    let draft = Draft::new(GateDown { spec, port, tune }, [a, b, w], rows * n)
        .scratch(total_z * rows * (n + n_tiles))
        .counters(n_tiles * m_tiles);
    Some(Ok(vec![draft]))
}
