//! CUDA Tensor-Core compressed group DSA indexer rule.

use super::stage::{kept_stride, page_shift};
use super::{LOCAL, io_match, plain_io};
use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::kept::Layout;
use tessera_lower::{
    Arg, ByBackend, Draft, Extent, Keeping, Kernel, KernelRef, Launch, Load, Needs, Ops, Read,
    Shape, Source, Step, T, Tree, sites,
};

const KERNEL_GI: &str = include_str!("group_index.cu");
const SCRATCH_FLOATS: usize = 2 * 1024 * 1024;
const THREADS: usize = 128;
const QT_SMEM: usize = 2 * 32 * 136 * 2 + 128;

tessera_lower::knob_table! {
    kernel "fast_group_index";
    score_batch, knob 1..=2048, dynamic;
    tile_groups, knob 32..=8192, dynamic;
}

/// Wide loads each pool thread moves per row.
const POOL_ROW_VECTORS: f64 = 4.0;
/// Exponentials each pool thread owes per row.
const POOL_ROW_EXPONENTS: f64 = 2.0;

tessera_device::device_module!(gi_text = Cuda("group_index.cu", KERNEL_GI, LOCAL));

fn gi_source(entry: &'static str) -> Source {
    Source::Fixed {
        text: ByBackend::from_fn(|_| gi_text()),
        entry,
    }
}

/// CUDA pooling launch updating per-slot raw state and group cache.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_group_pool",
    sizes = [self.seqs, self.rows.most(), self.dim],
    work = self.rows.most() * self.dim,
    accepts = gpool_accepts,
    emits = gpool_emits,
    needs = gpool_needs(),
    order = Order::PerConfig,
    source = gi_source("tessera_group_pool"),
    launches = gpool_launches,
    commit = gpool_commit,
    load = gpool_load,
    load_key = tessera_lower::load_key(((self.seqs, self.rows, self.context, self.max_groups, self.ratio, self.dim, self.rope, self.keeping as u8), (self.kept.name(), self.kv_bf16, self.kg_bf16, self.ape_bf16, self.kn_bf16, self.g_bf16))),
    unproven,
)]
struct FastGroupPool {
    seqs: usize,
    keeping: Keeping,
    rows: Extent,
    context: usize,
    max_groups: usize,
    ratio: usize,
    dim: usize,
    rope: usize,
    eps: f32,
    theta: f32,
    kept: &'static dyn Layout,
    kv_bf16: bool,
    kg_bf16: bool,
    ape_bf16: bool,
    kn_bf16: bool,
    g_bf16: bool,
}

fn gpool_needs() -> Needs {
    needs(Backend::Cuda, 1024, 128)
}

fn gpool_emits(_: &FastGroupPool, form: &dyn Stored) -> bool {
    form.name() == "f32"
}

fn gpool_commit(k: &FastGroupPool) -> Option<KernelRef> {
    k.keeping.twin(|keeping| FastGroupPool { keeping, ..*k })
}

fn gpool_accepts(k: &FastGroupPool, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => io_match(k.kv_bf16, form),
        1 => io_match(k.kg_bf16, form),
        2 => io_match(k.ape_bf16, form),
        3 => io_match(k.kn_bf16, form),
        4 | 5 => form.name() == "u32",
        6 => io_match(k.g_bf16, form),
        7 => form.name() == "f32",
        _ => false,
    }
}

fn gpool_load(k: &FastGroupPool, _: usize) -> Option<Load> {
    let par = k.rows.most() > 1;
    let threads = if par {
        k.rows.most().max(1) * THREADS
    } else {
        k.seqs.max(1) * THREADS
    };
    let trips = if par {
        1.0
    } else {
        k.rows.most().max(1) as f64
    };
    let raw = (k.seqs.max(1) * k.rows.most().max(1) * k.ratio * 2 * k.dim * 4) as f64;
    let g_bytes = if k.g_bf16 { 2.0 } else { 4.0 };
    let group_rows = (k.rows.most().div_ceil(k.ratio.max(1)) * k.dim) as f64 * g_bytes;
    Some(Load {
        threads,
        group: THREADS,
        trips,
        trip: Ops {
            loads: POOL_ROW_VECTORS,
            stores: POOL_ROW_VECTORS,
            special: POOL_ROW_EXPONENTS,
            fresh: 1.0,
            width: 16.0,
            ..Ops::default()
        },
        reads: vec![raw, raw],
        written: group_rows,
        flight: 16.0,
        ..Load::default()
    })
}

fn gpool_launches(k: &FastGroupPool, step: &Step) -> Vec<Launch> {
    let table = step.kept_for(k.kept, true).unwrap_or_else(|| step.read(4));
    let pshift = page_shift(k.kept);
    let mk_args = |mode: usize| {
        vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.read(3),
            step.read(4),
            step.read(5),
            step.read(7),
            k.keeping.keep(step),
            step.read(6),
            table.clone(),
            Arg::count(mode),
            Arg::count(k.seqs),
            Arg::size(k.keeping.rows(k.rows)),
            Arg::count(k.max_groups),
            Arg::count(k.ratio),
            Arg::count(k.dim),
            Arg::count(k.rope),
            Arg::count(k.context),
            Arg::count(pshift),
            Arg::count(usize::from(k.kv_bf16)),
            Arg::count(usize::from(k.kg_bf16)),
            Arg::count(usize::from(k.ape_bf16)),
            Arg::count(usize::from(k.kn_bf16)),
            Arg::count(usize::from(k.g_bf16)),
            Arg::value(&k.eps),
            Arg::value(&k.theta),
        ]
    };
    if k.rows.most() > 1 {
        vec![
            Launch {
                args: mk_args(1),
                shape: Shape::Grid {
                    across: k.rows.most().max(1),
                    down: 1,
                    threads: 128,
                },
            },
            Launch {
                args: mk_args(2),
                shape: Shape::Grid {
                    across: k.seqs.max(1),
                    down: 1,
                    threads: 128,
                },
            },
        ]
    } else {
        vec![Launch {
            args: mk_args(0),
            shape: Shape::Grid {
                across: k.seqs.max(1),
                down: 1,
                threads: 128,
            },
        }]
    }
}

/// CUDA batched group scorer and radix top-k selector.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_group_index",
    sizes = [self.rows, self.max_groups, self.heads, self.dim],
    work = self.rows * self.max_groups * self.heads * self.dim,
    accepts = gbatch_accepts,
    emits = gbatch_emits,
    needs = gbatch_needs(self),
    order = Order::PerConfig,
    source = gi_source("tessera_group_batch"),
    launches = gbatch_launches,
    load = gbatch_load,
    load_key = tessera_lower::load_key(((self.rows, self.max_groups, self.context, self.ratio, self.heads, self.dim, self.tile_groups), (self.group_topk, self.cand_topk, self.kept.name(), self.q_bf16, self.hw_bf16, self.g_bf16, self.tc))),
    unproven,
)]
struct FastGroupBatch {
    batch: usize,
    rows: usize,
    max_groups: usize,
    tile_groups: usize,
    context: usize,
    ratio: usize,
    heads: usize,
    dim: usize,
    group_topk: usize,
    cand_topk: usize,
    kept: &'static dyn Layout,
    q_bf16: bool,
    hw_bf16: bool,
    g_bf16: bool,
    tc: bool,
}

fn gbatch_needs(k: &FastGroupBatch) -> Needs {
    Needs {
        bf16_tile: k.tc,
        ..needs(Backend::Cuda, if k.tc { QT_SMEM } else { 1088 }, 256)
    }
}

fn gbatch_emits(_: &FastGroupBatch, form: &dyn Stored) -> bool {
    form.name() == "u32"
}

fn gbatch_accepts(k: &FastGroupBatch, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => io_match(k.q_bf16, form),
        1 => io_match(k.hw_bf16, form),
        2 => io_match(k.g_bf16, form),
        3 | 4 => form.name() == "u32",
        5 => form.name() == "f32",
        _ => false,
    }
}

fn gbatch_load(k: &FastGroupBatch, _: usize) -> Option<Load> {
    let bx = if k.tc {
        k.max_groups.div_ceil(k.tile_groups)
    } else {
        k.max_groups.div_ceil(128)
    };
    let by = if k.tc { k.rows.div_ceil(8) } else { k.rows };
    let group = if k.tc { 256 } else { 128 };
    let bytes = (by * k.max_groups * k.dim * if k.g_bf16 { 2 } else { 4 }) as f64;
    Some(Load {
        threads: bx.max(1) * by.max(1) * group,
        group,
        trips: if k.tc {
            k.tile_groups.div_ceil(32) as f64
        } else {
            8.0
        },
        reads: vec![bytes],
        written: (k.rows * k.cand_topk * 4) as f64,
        flight: 1024.0,
        ..Load::default()
    })
}

fn gbatch_launches(k: &FastGroupBatch, step: &Step) -> Vec<Launch> {
    let table = step.kept_for(k.kept, true).unwrap_or_else(|| step.read(3));
    let pshift = page_shift(k.kept);
    let score_mode = if k.tc { 0usize } else { 1usize };
    let score_bx = if k.tc {
        k.max_groups.div_ceil(k.tile_groups).max(1)
    } else {
        k.max_groups.div_ceil(128).max(1)
    };
    let batch = k.batch;
    let mut out = Vec::new();
    let mut m0 = 0usize;
    while m0 < k.rows {
        let nm = (k.rows - m0).min(batch);
        let mk_args = |mode: usize| {
            vec![
                step.read(0),
                step.read(1),
                step.read(2),
                step.read(3),
                step.read(4),
                step.read(5),
                step.out(),
                table.clone(),
                Arg::count(mode),
                Arg::count(m0),
                Arg::count(nm),
                Arg::count(k.max_groups),
                Arg::count(k.ratio),
                Arg::count(k.heads),
                Arg::count(k.dim),
                Arg::count(k.group_topk),
                Arg::count(k.cand_topk),
                Arg::count(k.tile_groups),
                Arg::count(k.context),
                Arg::count(pshift),
                Arg::count(usize::from(k.q_bf16)),
                Arg::count(usize::from(k.hw_bf16)),
                Arg::count(usize::from(k.g_bf16)),
            ]
        };
        out.push(Launch {
            args: mk_args(score_mode),
            shape: Shape::Grid {
                across: score_bx,
                down: if k.tc { nm.div_ceil(8) } else { nm },
                threads: if k.tc { 256 } else { 128 },
            },
        });
        out.push(Launch {
            args: mk_args(2),
            shape: Shape::Grid {
                across: nm,
                down: 1,
                threads: 256,
            },
        });
        m0 += nm;
    }
    out
}

/// Lowers ragged `Op::GroupIndex` to Tensor-Core CUDA kernels.
fn check_group_index(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let site: sites::GroupIndex = tree.site(at)?;
    let ([rk, gk], slots) = site.state?;
    if site.rows.runtime() {
        return None;
    }
    let [q, hw, kv, kg, ape, kn] = site.reads;
    for &t in &[q, hw, kv, kg, ape, kn] {
        if !plain_io(tree.node(t).form) {
            return None;
        }
    }
    let (_, raw_ctx) = tree.kept_rows(gk)?;
    let (context, kept) = kept_stride(tree.kept, raw_ctx)?;
    let rows = site.rows.most();
    let ratio = site.cfg.ratio as usize;
    let max_groups = (site.context / ratio).max(1);
    let q_bf16 = tree.node(q).form.name() == "bf16";
    let hw_bf16 = tree.node(hw).form.name() == "bf16";
    let kv_bf16 = tree.node(kv).form.name() == "bf16";
    let kg_bf16 = tree.node(kg).form.name() == "bf16";
    let ape_bf16 = tree.node(ape).form.name() == "bf16";
    let kn_bf16 = tree.node(kn).form.name() == "bf16";
    let g_bf16 = q_bf16;
    let tc = site.heads > 0
        && site.heads.is_multiple_of(16)
        && site.dim == 128
        && (128usize / ratio).is_multiple_of(8);
    let target = tessera_lower::module::Target {
        rows: rows as u64,
        chip: &tree.chip,
    };
    let tune = Tune::at(&tree.knobs, target);
    let auto_batch = {
        let b = (SCRATCH_FLOATS / max_groups).clamp(1, rows);
        if b >= 8 { (b / 8) * 8 } else { b }
    };
    let batch = rows.clamp(1, tune.score_batch(|| auto_batch));
    let down = batch.div_ceil(8).max(1);
    let auto_tg = max_groups
        .div_ceil(192usize.div_ceil(down).max(1))
        .next_multiple_of(32)
        .clamp(32, 2048);
    let tile_groups = tune.tile_groups(|| auto_tg).next_multiple_of(32).max(32);
    let scratch_len = batch * max_groups;
    let pool = FastGroupPool {
        seqs: site.seqs,
        keeping: tree.keeping(),
        rows: site.rows,
        context,
        max_groups,
        ratio,
        dim: site.dim,
        rope: site.cfg.rope as usize,
        eps: site.cfg.eps,
        theta: site.cfg.theta,
        kept,
        kv_bf16,
        kg_bf16,
        ape_bf16,
        kn_bf16,
        g_bf16,
    };
    let d0 = Draft::new(
        pool,
        vec![
            Read::Node(kv),
            Read::Node(kg),
            Read::Node(ape),
            Read::Node(kn),
            Read::Node(slots),
            Read::Node(site.positions),
            Read::Kept(gk),
            Read::Kept(rk),
        ],
        scratch_len,
    );
    let sel = FastGroupBatch {
        batch,
        rows,
        max_groups,
        tile_groups,
        context,
        ratio,
        heads: site.heads,
        dim: site.dim,
        group_topk: site.cfg.group_topk as usize,
        cand_topk: site.cfg.candidate_topk as usize,
        kept,
        q_bf16,
        hw_bf16,
        g_bf16,
        tc,
    };
    let d1 = Draft::new(
        sel,
        vec![
            Read::Node(q),
            Read::Node(hw),
            Read::Kept(gk),
            Read::Node(slots),
            Read::Node(site.positions),
            Read::Draft(0),
        ],
        site.out(),
    );
    Some(Ok(vec![d0, d1]))
}

cuda_rule!("fast_group_index", check = check_group_index);
