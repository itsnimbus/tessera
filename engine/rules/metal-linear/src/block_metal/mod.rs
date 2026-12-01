//! Native Metal block-quantized matmul decode for small batches.

use tessera_graph::{Op, Order};
use tessera_lower::Backend;
use tessera_lower::form::Load as Stored;
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Draft, Kernel, Knobs, Launch, Load, Needs, Read, Shape, Step, T, Term, Tree,
};

const THREADS: usize = 128;
const TILE_ROWS: usize = 4;
const SMALL_N: usize = 2048;
const MMA_SMEM: usize = (8 * 36 + 32 * 36) * 4;
const SPLIT_K_MIN_K: usize = 2048;
const SPLIT_K_MIN_BLOCKS: usize = 8;
const SPLIT_K_MAX_TILES: usize = 96;
const SPLIT_K_GOAL_TGS: usize = 512;
const SPLIT_K_MAX: usize = 8;
const LACKS: &[Backend] = Backend::Metal.others();
const SOURCE: &str = include_str!("block_metal.metal");
const GUESS: f64 = 1.0e-13;

tessera_lower::knob!("block_metal", "small_n", 128, 8192);
tessera_lower::knob!("block_metal", "splits", 1, 32);
tessera_lower::knob!("block_metal", "split_min_k", 256, 16384);
tessera_lower::knob!("block_metal", "min_kblocks", 1, 64);
tessera_lower::knob!("block_metal", "max_ntiles", 1, 512);
tessera_lower::knob!("block_metal", "goal_tgs", 1, 2048);
tessera_lower::knob!("block_metal", "max_splits", 1, 32);

struct BlockKnobs {
    small_n: usize,
    splits: Option<usize>,
    split_min_k: usize,
    min_kblocks: usize,
    max_ntiles: usize,
    goal_tgs: usize,
    max_splits: usize,
}

impl BlockKnobs {
    fn from(knobs: &Knobs, target: &Target) -> Self {
        let get = |name, def| knobs.at("block_metal", name, target).unwrap_or(def);
        Self {
            small_n: get("small_n", SMALL_N),
            splits: knobs.at("block_metal", "splits", target),
            split_min_k: get("split_min_k", SPLIT_K_MIN_K),
            min_kblocks: get("min_kblocks", SPLIT_K_MIN_BLOCKS),
            max_ntiles: get("max_ntiles", SPLIT_K_MAX_TILES),
            goal_tgs: get("goal_tgs", SPLIT_K_GOAL_TGS),
            max_splits: get("max_splits", SPLIT_K_MAX),
        }
    }
}

const ENTRIES: &[(&str, [&str; 8], Option<&str>)] = &[
    (
        "mxfp8",
        [
            "bm_mxfp8_m1",
            "bm_mxfp8_m2",
            "bm_mxfp8_m3",
            "bm_mxfp8_m4",
            "bm_mxfp8_m5",
            "bm_mxfp8_m6",
            "bm_mxfp8_m7",
            "bm_mxfp8_m8",
        ],
        None,
    ),
    (
        "q8_0",
        [
            "bm_q8_0_m1",
            "bm_q8_0_m2",
            "bm_q8_0_m3",
            "bm_q8_0_m4",
            "bm_q8_0_m5",
            "bm_q8_0_m6",
            "bm_q8_0_m7",
            "bm_q8_0_m8",
        ],
        None,
    ),
    (
        "int4_g32",
        [
            "bm_int4_g32_m1",
            "bm_int4_g32_m2",
            "bm_int4_g32_m3",
            "bm_int4_g32_m4",
            "bm_int4_g32_m5",
            "bm_int4_g32_m6",
            "bm_int4_g32_m7",
            "bm_int4_g32_m8",
        ],
        Some("bm_int4_g32_m1_c2"),
    ),
    (
        "q4_0",
        [
            "bm_q4_0_m1",
            "bm_q4_0_m2",
            "bm_q4_0_m3",
            "bm_q4_0_m4",
            "bm_q4_0_m5",
            "bm_q4_0_m6",
            "bm_q4_0_m7",
            "bm_q4_0_m8",
        ],
        Some("bm_q4_0_m1_c2"),
    ),
];

fn uses_mma(m: usize) -> bool {
    (5..=8).contains(&m)
}

fn split_k(m: usize, n: usize, k: usize, cfg: &BlockKnobs) -> usize {
    if !uses_mma(m) {
        return 1;
    }
    let blocks = (k / 32).max(1);
    if let Some(forced) = cfg.splits {
        return forced.min(blocks).max(1);
    }
    let n_tiles = n.div_ceil(32);
    if k < cfg.split_min_k || n_tiles > cfg.max_ntiles {
        return 1;
    }
    let max_by_k = (k / 32) / cfg.min_kblocks;
    cfg.goal_tgs
        .div_ceil(n_tiles)
        .min(cfg.max_splits)
        .min(max_by_k)
        .max(1)
}

fn cols_per_tg(form: &str, m: usize, n: usize, small_n: usize) -> usize {
    if uses_mma(m) {
        return 32;
    }
    match form {
        "int4_g32" | "q4_0" if m == 1 && n <= small_n => 8,
        "int4_g32" | "q4_0" if m == 1 => 32,
        _ => 16,
    }
}

fn row_tiles(m: usize) -> usize {
    if uses_mma(m) {
        1
    } else {
        m.div_ceil(TILE_ROWS)
    }
}

fn entry(form: &str, m: usize, n: usize, small_n: usize) -> Option<&'static str> {
    let (_, names, small_m1) = ENTRIES.iter().find(|(name, _, _)| *name == form)?;
    if m == 1
        && n <= small_n
        && let Some(ent) = small_m1
    {
        return Some(ent);
    }
    let idx = if m <= 8 {
        m.checked_sub(1)?
    } else {
        TILE_ROWS - 1
    };
    Some(names[idx])
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.form.suffixed("block_metal"),
    sizes = [self.m, self.n, self.k],
    work = self.m * self.n * self.k,
    guess = if self.m <= 8 { GUESS } else { tessera_lower::GUESS },
    accepts = accepts,
    emits = crate::f32_only,
    needs = metal_needs(uses_mma(self.m)),
    order = Order::PerConfig,
    source = tessera_lower::Source::metal(SOURCE, self.entry),
    launches = launches,
    load = load,
)]
struct BlockMetal {
    m: usize,
    n: usize,
    k: usize,
    splits: usize,
    cols: usize,
    form: &'static dyn Stored,
    entry: &'static str,
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "block_metal_reduce",
    sizes = [self.m, self.n, self.splits],
    work = self.m * self.n * self.splits,
    guess = GUESS,
    accepts = reduce_accepts,
    emits = crate::f32_only,
    needs = metal_needs(false),
    order = Order::PerConfig,
    source = tessera_lower::Source::metal(SOURCE, "bm_reduce"),
    launches = reduce_launches,
    load = reduce_load,
)]
struct BlockMetalReduce {
    m: usize,
    n: usize,
    splits: usize,
}

fn reduce_accepts(_: &BlockMetalReduce, _: usize, form: &dyn Stored) -> bool {
    form.name() == "f32"
}

fn reduce_load(r: &BlockMetalReduce, _: usize) -> Option<Load> {
    let total = r.m * r.n;
    Some(Load {
        threads: total.div_ceil(THREADS) * THREADS,
        group: THREADS,
        trips: r.splits as f64,
        reads: vec![(4 * r.splits * total) as f64],
        written: (4 * total) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn reduce_launches(r: &BlockMetalReduce, step: &Step) -> Vec<Launch> {
    let total = r.m * r.n;
    vec![Launch {
        args: vec![
            step.read(0),
            step.out(),
            Arg::count(total),
            Arg::count(r.splits),
        ],
        shape: Shape::Grid {
            across: total.div_ceil(THREADS),
            down: 1,
            threads: THREADS,
        },
    }]
}

fn accepts(k: &BlockMetal, input: usize, form: &dyn Stored) -> bool {
    match input {
        1 => form.name() == k.form.name(),
        _ => form.name() == "f32",
    }
}

fn metal_needs(mma: bool) -> Needs {
    Needs {
        lanes: 32,
        group_bytes: if mma { MMA_SMEM } else { 0 },
        group_threads: THREADS,
        tile: mma,
        compiler: true,
        lacks: LACKS,
        ..Needs::default()
    }
}

fn load(b: &BlockMetal, _: usize) -> Option<Load> {
    let rtiles = row_tiles(b.m);
    let down = if uses_mma(b.m) { b.splits } else { rtiles };
    let groups = b.n.div_ceil(b.cols) * down;
    let mut l = Load {
        threads: groups * THREADS,
        group: THREADS,
        trips: b.k.div_ceil(256 * b.splits) as f64,
        // Weights streamed once per row tile plus activation reads.
        reads: vec![
            (b.form.bytes(b.n * b.k) * rtiles) as f64,
            (b.m * b.k * 4) as f64,
        ],
        written: (4 * b.splits * b.m * b.n) as f64,
        flight: 512.0,
        ..Load::default()
    };
    // Thirty-two lanes read contiguous 256-element stretches.
    l.trip.fresh = 1.0;
    Some(l)
}

fn launches(b: &BlockMetal, step: &Step) -> Vec<Launch> {
    let mma = uses_mma(b.m);
    let mut args = vec![
        step.read(0),
        step.read(1),
        step.out(),
        Arg::count(b.m),
        Arg::count(b.n),
        Arg::count(b.k),
    ];
    let down = if mma {
        args.push(Arg::count(b.splits));
        b.splits
    } else {
        row_tiles(b.m)
    };
    vec![Launch {
        args,
        shape: Shape::Grid {
            across: b.n.div_ceil(b.cols),
            down,
            threads: THREADS,
        },
    }]
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    if node.term != Term::Op(Op::Matmul) || node.form.name() != "f32" {
        return None;
    }
    let (x, w) = (node.args[0], node.args[1]);
    if tree.node(x).form.name() != "f32" {
        return None;
    }
    let (w_read, form, n, k) = match &tree.node(w).term {
        Term::Op(Op::View(tessera_graph::View::Slice {
            axis: 0,
            start: tessera_graph::DimExpr::Const(0),
            ..
        })) => {
            let base = tree.node(w).args[0];
            let [n, k] = tree.node(w).shape[..] else {
                return None;
            };
            (base, tree.node(base).form, n, k)
        }
        _ => {
            let [n, k] = tree.node(w).shape[..] else {
                return None;
            };
            (w, tree.node(w).form, n, k)
        }
    };
    if n == 0 || k == 0 || !k.is_multiple_of(32) {
        return None;
    }
    let m = tree.elements(x) / k;
    let target = Target {
        rows: m as u64,
        chip: &tree.chip,
    };
    let cfg = BlockKnobs::from(&tree.knobs, &target);
    let ent = entry(form.name(), m, n, cfg.small_n)?;
    let cols = cols_per_tg(form.name(), m, n, cfg.small_n);
    let splits = split_k(m, n, k, &cfg);
    let d0 = Draft::new(
        BlockMetal {
            m,
            n,
            k,
            splits,
            cols,
            form,
            entry: ent,
        },
        [Read::Node(x), Read::Node(w_read)],
        splits * m * n,
    );
    if splits > 1 {
        Some(vec![
            d0,
            Draft::new(BlockMetalReduce { m, n, splits }, [Read::Draft(0)], m * n),
        ])
    } else {
        Some(vec![d0])
    }
}

fn why(_: &Tree, _: T) -> Option<String> {
    None
}

tessera_lower::rule!("block_metal", propose, why = why, lacks = LACKS);
