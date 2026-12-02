//! CUDA QSA block key, tiled score, and top-k rule.

use super::stage::{page_shift, parse_span};
use super::{io_match, plain_io};
use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::{Op, Order};
use tessera_lower::form::Load as Stored;
use tessera_lower::kept::Layout;
use tessera_lower::{
    Arg, ByBackend, Compute, Draft, Extent, Home, Kernel, Launch, Load, Needs, Ops, Read, Shape,
    Source, Step, T, Term, Tree,
};

const KERNEL_QSA: &str = include_str!("qsa.cu");
const KERNEL_QSA_FP8: &str = include_str!("qsa_fp8.cu");
const QSA_LOCAL: &[(&str, &str)] = &[
    ("mla_common.cuh", include_str!("mla_common.cuh")),
    ("qsa_batch.cuh", include_str!("qsa_batch.cuh")),
];
const SCORE_BATCH: usize = 256;
const QSA_MAX_TOPK: usize = 2048;
const QSA_MAX_ROPE_ANGLE: f64 = 1_048_576.0;
const QSA_KEY_DIM_MAX: usize = 512;
const QSA_KEY_SMEM: usize = QSA_KEY_DIM_MAX * 4 + 16;
const QSA_BATCH_SMEM: usize = 17_600;
const QSA_FP8_SMEM: usize = 22_528;
const QSA_FP8_MAX_K_BLOCKS: usize = 131_072;

#[derive(Clone, Copy, Debug)]
struct Fp8Scratch {
    dim_pad: usize,
    sc_stride: usize,
    btiles: usize,
    off_q8: usize,
    off_qs: usize,
    off_k8: usize,
    off_ks: usize,
    total_f32: usize,
}

fn fp8_scratch(
    batch: usize,
    rows: usize,
    seqs: usize,
    max_blocks: usize,
    heads: usize,
    dim: usize,
) -> Option<Fp8Scratch> {
    let dim_pad = dim.checked_next_multiple_of(64)?;
    let n_sc = dim_pad / 32;
    let sc_stride = max_blocks.checked_next_multiple_of(8)?;
    let btiles = if dim_pad <= 128 && heads <= 4 {
        match max_blocks {
            16_384.. => 8,
            8_192.. => 4,
            4_096.. => 2,
            _ => 1,
        }
    } else {
        1
    };
    let align = |n: usize| n.checked_next_multiple_of(16);
    let off_q8 = align(batch.checked_mul(sc_stride)?.checked_mul(2)?)?;
    let q_rows = rows.checked_mul(heads)?;
    let off_qs = align(off_q8.checked_add(q_rows.checked_mul(dim_pad)?)?)?;
    let off_k8 = align(off_qs.checked_add(q_rows.checked_mul(n_sc)?)?)?;
    let k_rows = seqs.checked_mul(max_blocks)?;
    let off_ks = align(off_k8.checked_add(k_rows.checked_mul(dim_pad)?)?)?;
    let total_bytes = align(off_ks.checked_add(k_rows.checked_mul(n_sc)?)?)?;
    Some(Fp8Scratch {
        dim_pad,
        sc_stride,
        btiles,
        off_q8,
        off_qs,
        off_k8,
        off_ks,
        total_f32: total_bytes / 4,
    })
}

tessera_lower::knob_table! {
    kernel "fast_qsa";
    score_batch = SCORE_BATCH, knob 1..=1024;
    fp8_score = 0, knob 0..=1;
}

tessera_device::device_module!(qsa_text = Cuda("qsa.cu", KERNEL_QSA, QSA_LOCAL));
tessera_device::device_module!(qsa_fp8_text = Cuda("qsa_fp8.cu", KERNEL_QSA_FP8, QSA_LOCAL));

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum QsaScoreMode {
    F32,
    Bf16Tc,
    Fp8Tc,
}

fn qsa_source(entry: &'static str) -> Source {
    Source::Fixed {
        text: ByBackend::from_fn(|_| qsa_text()),
        entry,
    }
}

fn qsa_batch_source(mode: QsaScoreMode) -> Source {
    match mode {
        QsaScoreMode::F32 => qsa_source("tessera_qsa_batch_v2"),
        QsaScoreMode::Bf16Tc => qsa_source("tessera_qsa_batch_tc"),
        QsaScoreMode::Fp8Tc => Source::Fixed {
            text: ByBackend::from_fn(|_| qsa_fp8_text()),
            entry: "tessera_qsa_batch_fp8",
        },
    }
}

fn k_fmt_code(form: &dyn Stored) -> Option<usize> {
    match form.name() {
        "fp8" => Some(0),
        "bf16" => Some(1),
        "f32" => Some(2),
        _ => None,
    }
}

/// Shared QSA block-key configuration for whole and incremental passes.
#[derive(Clone, Copy, Debug)]
struct QsaKeySpec {
    seqs: usize,
    max_blocks: usize,
    context: usize,
    dim: usize,
    compress: usize,
    rotary: usize,
    theta: f32,
    eps: f32,
    kept: &'static dyn Layout,
    k_form: &'static dyn Stored,
    kn_bf16: bool,
}

impl QsaKeySpec {
    fn key_load(&self, blocks: usize, elem_bytes: usize) -> Option<Load> {
        let blocks = blocks.max(1);
        let read_k = self.k_form.bytes(blocks * self.compress * self.dim) as f64;
        let out_b = (blocks * self.dim * elem_bytes) as f64;
        Some(Load {
            threads: blocks * 128,
            group: 128,
            trips: self.compress.max(1) as f64,
            trip: Ops {
                loads: 1.0,
                stores: 1.0,
                fresh: 1.0,
                width: elem_bytes as f64,
                ..Ops::default()
            },
            reads: vec![read_k],
            written: out_b,
            flight: 256.0,
            ..Load::default()
        })
    }

    fn append_tail(&self, args: &mut Vec<Arg>, live: Extent) {
        args.extend([
            Arg::value(&self.theta),
            Arg::value(&self.eps),
            Arg::count(self.seqs),
            Arg::count(self.max_blocks),
            Arg::size(live),
            Arg::count(self.dim),
            Arg::count(self.compress),
            Arg::count(self.rotary),
            Arg::count(self.context),
            Arg::count(page_shift(self.kept)),
            Arg::count(k_fmt_code(self.k_form).expect("checked k_form")),
            Arg::count(usize::from(self.kn_bf16)),
        ]);
    }
}

/// CUDA pooling, RMSNorm, and half-split RoPE for QSA block keys.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_qsa_keys",
    sizes = [self.spec.seqs, self.spec.max_blocks, self.spec.dim],
    work = self.spec.seqs * self.spec.max_blocks * self.spec.dim * self.spec.compress,
    accepts = qkeys_accepts,
    emits = qkeys_emits,
    needs = qkeys_needs(),
    order = Order::PerConfig,
    source = qsa_source("tessera_qsa_keys"),
    launches = qkeys_launches,
    load = qkeys_load,
    load_key = tessera_lower::load_key(((self.spec.seqs, self.spec.max_blocks, self.keys, self.spec.context, self.spec.dim, self.spec.compress, self.spec.rotary), (self.spec.kept.name(), self.spec.k_form.name(), self.spec.kn_bf16, self.spec.theta.to_bits(), self.spec.eps.to_bits()))),
    unproven,
)]
struct FastQsaKeys {
    spec: QsaKeySpec,
    keys: Extent,
}

fn qkeys_needs() -> Needs {
    needs(Backend::Cuda, QSA_KEY_SMEM, 128)
}

fn qkeys_emits(_: &FastQsaKeys, form: &dyn Stored) -> bool {
    form.name() == "f32"
}

fn qkeys_accepts(k: &FastQsaKeys, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == k.spec.k_form.name(),
        1 => io_match(k.spec.kn_bf16, form),
        _ => false,
    }
}

fn qkeys_load(k: &FastQsaKeys, _: usize) -> Option<Load> {
    k.spec.key_load(k.spec.seqs * k.spec.max_blocks, 4)
}

fn qkeys_launches(k: &FastQsaKeys, step: &Step) -> Vec<Launch> {
    let table = step
        .kept_for(k.spec.kept, true)
        .unwrap_or_else(|| step.read(0));
    let k_host = if k.spec.kept.page().is_some() {
        Arg::KeptHost(step.reads[0])
    } else {
        step.read(0)
    };
    let mut args = vec![step.read(0), step.read(1), step.out(), table, k_host];
    k.spec.append_tail(&mut args, k.keys);
    let shape = Shape::Grid {
        across: k.spec.max_blocks.max(1),
        down: k.spec.seqs.max(1),
        threads: 128,
    };
    vec![Launch { args, shape }]
}

/// CUDA incremental block-key update into persistent `block_cache`.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_qsa_keys_inc",
    sizes = [self.rows, self.spec.max_blocks, self.spec.dim],
    work = self.rows * self.spec.dim * self.spec.compress,
    accepts = qkeys_inc_accepts,
    emits = qkeys_inc_emits,
    needs = qkeys_needs(),
    order = Order::PerConfig,
    source = qsa_source("tessera_qsa_keys_inc"),
    launches = qkeys_inc_launches,
    load = qkeys_inc_load,
    load_key = tessera_lower::load_key(((self.spec.seqs, self.rows, self.spec.max_blocks, self.spec.context, self.spec.dim, self.spec.compress, self.spec.rotary), (self.spec.kept.name(), self.spec.k_form.name(), self.spec.kn_bf16, self.bk_bf16, self.spec.theta.to_bits(), self.spec.eps.to_bits()))),
    unproven,
)]
struct FastQsaKeysInc {
    spec: QsaKeySpec,
    rows: usize,
    rows_ext: Extent,
    bk_bf16: bool,
}

fn qkeys_inc_emits(_: &FastQsaKeysInc, form: &dyn Stored) -> bool {
    form.name() == "f32"
}

fn qkeys_inc_accepts(k: &FastQsaKeysInc, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == k.spec.k_form.name(),
        1 => io_match(k.spec.kn_bf16, form),
        2 | 3 => form.name() == "u32",
        4 => io_match(k.bk_bf16, form),
        _ => false,
    }
}

fn qkeys_inc_load(k: &FastQsaKeysInc, _: usize) -> Option<Load> {
    k.spec.key_load(k.rows, if k.bk_bf16 { 2 } else { 4 })
}

fn qkeys_inc_launches(k: &FastQsaKeysInc, step: &Step) -> Vec<Launch> {
    let table = step
        .kept_for(k.spec.kept, true)
        .unwrap_or_else(|| step.read(0));
    let (k_host, bk_host) = if k.spec.kept.page().is_some() {
        (Arg::KeptHost(step.reads[0]), Arg::KeptHost(step.reads[4]))
    } else {
        (step.read(0), step.read(4))
    };
    let mut args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.read(3),
        step.read(4),
        table,
        k_host,
        bk_host,
    ];
    k.spec.append_tail(&mut args, k.rows_ext);
    args.push(Arg::count(usize::from(k.bk_bf16)));
    let shape = Shape::Grid {
        across: k.rows.max(1),
        down: 1,
        threads: 128,
    };
    vec![Launch { args, shape }]
}

/// CUDA tiled QSA scorer, radix top-k, and token expander.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_qsa_batch",
    sizes = [self.rows, self.max_blocks, self.heads, self.dim],
    work = if self.max_blocks <= self.block_topk {
        self.rows * self.picks
    } else {
        self.rows * self.max_blocks * self.heads * self.dim
    },
    accepts = qbatch_accepts,
    emits = qbatch_emits,
    needs = qbatch_needs(self),
    order = Order::PerConfig,
    source = qsa_batch_source(self.mode),
    launches = qbatch_launches,
    load = qbatch_load,
    load_key = tessera_lower::load_key(((self.seqs, self.rows, self.queries, self.max_blocks, self.heads, self.dim, self.context), (self.picks, self.block_topk, self.compress, self.batch, self.ragged, self.q_bf16, self.bk_bf16, self.cached, self.mode, self.kept.name(), self.score_off))),
    unproven,
)]
struct FastQsaBatch {
    batch: usize,
    seqs: usize,
    rows: usize,
    rows_ext: Extent,
    queries: usize,
    max_blocks: usize,
    heads: usize,
    dim: usize,
    picks: usize,
    block_topk: usize,
    compress: usize,
    context: usize,
    kept: &'static dyn Layout,
    ragged: bool,
    q_bf16: bool,
    bk_bf16: bool,
    cached: bool,
    mode: QsaScoreMode,
    score_off: usize,
}

fn qbatch_needs(k: &FastQsaBatch) -> Needs {
    let smem = if k.mode == QsaScoreMode::Fp8Tc {
        QSA_FP8_SMEM
    } else {
        QSA_BATCH_SMEM
    };
    Needs {
        bf16_tile: matches!(k.mode, QsaScoreMode::Bf16Tc | QsaScoreMode::Fp8Tc),
        mxfp8_tile: k.mode == QsaScoreMode::Fp8Tc,
        ..needs(Backend::Cuda, smem, 256)
    }
}

fn qbatch_emits(_: &FastQsaBatch, form: &dyn Stored) -> bool {
    form.name() == "u32"
}

fn qbatch_accepts(k: &FastQsaBatch, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => io_match(k.q_bf16, form),
        1 => io_match(k.bk_bf16, form),
        2 | 3 if !k.ragged => true,
        2 | 3 => form.name() == "u32",
        4 if k.cached => form.name() == "f32",
        _ => false,
    }
}

fn qbatch_load(k: &FastQsaBatch, _: usize) -> Option<Load> {
    if k.max_blocks <= k.block_topk {
        let pos_bytes = if k.ragged { (k.rows * 4) as f64 } else { 0.0 };
        return Some(Load {
            threads: k.rows.max(1) * 256,
            group: 256,
            trips: k.picks.div_ceil(256).max(1) as f64,
            reads: vec![pos_bytes],
            written: (k.rows * k.picks * 4) as f64,
            flight: 256.0,
            ..Load::default()
        });
    }
    let bx = k.max_blocks.div_ceil(64).max(1);
    let row_tile = match k.mode {
        QsaScoreMode::Bf16Tc => 16,
        QsaScoreMode::F32 | QsaScoreMode::Fp8Tc => 32,
    };
    let by = k.rows.div_ceil(row_tile).max(1);
    let (q_elem, bk_elem) = if k.mode == QsaScoreMode::Fp8Tc {
        (1, 1)
    } else {
        (if k.q_bf16 { 2 } else { 4 }, if k.bk_bf16 { 2 } else { 4 })
    };
    let q_bytes = (k.rows * k.heads * k.dim * q_elem) as f64;
    let bk_bytes = (k.max_blocks * k.dim * bk_elem) as f64;
    let k_step = match k.mode {
        QsaScoreMode::F32 => 16,
        QsaScoreMode::Bf16Tc => 32,
        QsaScoreMode::Fp8Tc => 64,
    };
    let threads = bx * by * 256;
    let trips = (k.dim.div_ceil(k_step) * k.heads.div_ceil(4)).max(1) as f64;
    let ops = (k.rows * k.max_blocks * k.heads * k.dim * 2) as f64 / (threads as f64 * trips);
    let mut load = Load {
        threads,
        group: 256,
        trips,
        reads: vec![q_bytes, bk_bytes],
        written: (k.rows * k.picks * 4) as f64,
        flight: 1024.0,
        ..Load::default()
    };
    match k.mode {
        QsaScoreMode::Fp8Tc => load.trip.fp8_flops = ops,
        QsaScoreMode::Bf16Tc => load.trip.bf16_flops = ops,
        QsaScoreMode::F32 => load.trip.float = ops * 0.5,
    }
    Some(load)
}

fn qbatch_launches(k: &FastQsaBatch, step: &Step) -> Vec<Launch> {
    let scores = if k.cached { step.read(4) } else { step.read(1) };
    let table = if k.cached {
        step.kept_for(k.kept, true).unwrap_or_else(|| step.read(1))
    } else {
        step.read(1)
    };
    let bk_host = if k.cached && k.kept.page().is_some() {
        Arg::KeptHost(step.reads[1])
    } else {
        step.read(1)
    };
    let fp8_lay = (k.mode == QsaScoreMode::Fp8Tc).then(|| {
        fp8_scratch(k.batch, k.rows, k.seqs, k.max_blocks, k.heads, k.dim)
            .expect("checked fp8 scratch")
    });
    let score_bx = k
        .max_blocks
        .div_ceil(64 * fp8_lay.map_or(1, |l| l.btiles))
        .max(1);
    let mk_args = |mode: usize, m0: usize, nm: usize| {
        let mut args = vec![
            step.read(0),
            step.read(1),
            scores.clone(),
            step.read(2),
            step.read(3),
            step.out(),
            table.clone(),
            bk_host.clone(),
            Arg::count(mode),
            Arg::count(m0),
            Arg::count(nm),
            Arg::size(k.rows_ext),
        ];
        let counts = [
            k.seqs,
            k.queries,
            k.max_blocks,
            k.heads,
            k.dim,
            k.picks,
            k.block_topk,
            k.compress,
            usize::from(k.ragged),
            usize::from(k.q_bf16),
            usize::from(k.bk_bf16),
            usize::from(k.cached),
            k.context,
            page_shift(k.kept),
        ];
        args.extend(counts.into_iter().map(Arg::count));
        args.push(Arg::value(&(k.score_off as u64)));
        if let Some(l) = fp8_lay {
            args.extend(
                [l.dim_pad, l.sc_stride, l.btiles]
                    .into_iter()
                    .map(Arg::count),
            );
            for off in [l.off_q8, l.off_qs, l.off_k8, l.off_ks] {
                args.push(Arg::value(&(off as u64)));
            }
        }
        args
    };
    if k.max_blocks <= k.block_topk {
        return vec![Launch {
            args: mk_args(1, 0, k.rows),
            shape: Shape::Grid {
                across: k.rows.max(1),
                down: 1,
                threads: 256,
            },
        }];
    }
    let row_tile = match k.mode {
        QsaScoreMode::Bf16Tc => 16,
        QsaScoreMode::F32 | QsaScoreMode::Fp8Tc => 32,
    };
    let mut out = Vec::new();
    if let Some(lay) = fp8_lay {
        let n_sc = lay.dim_pad / 32;
        out.push(Launch {
            args: mk_args(2, 0, k.rows),
            shape: Shape::Grid {
                across: (k.rows * k.heads * n_sc).div_ceil(64).max(1),
                down: 1,
                threads: 256,
            },
        });
        out.push(Launch {
            args: mk_args(3, 0, k.rows),
            shape: Shape::Grid {
                across: (k.max_blocks * n_sc).div_ceil(64).max(1),
                down: k.seqs.max(1),
                threads: 256,
            },
        });
    }
    let mut m0 = 0usize;
    while m0 < k.rows {
        let nm = (k.rows - m0).min(k.batch);
        out.push(Launch {
            args: mk_args(0, m0, nm),
            shape: Shape::Grid {
                across: score_bx,
                down: nm.div_ceil(row_tile).max(1),
                threads: 256,
            },
        });
        out.push(Launch {
            args: mk_args(1, m0, nm),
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

fn fits_u32(v: usize) -> bool {
    u32::try_from(v).is_ok()
}
/// Lowers `Op::Qsa` to CUDA key, score, and top-k kernels.
fn check_qsa_mode(tree: &Tree, at: T, mode: QsaScoreMode) -> Option<Result<Vec<Draft>, String>> {
    if mode != QsaScoreMode::F32 && tree.compute_at(at) != Compute::Bf16 {
        return None;
    }
    let node = tree.node(at);
    let Term::Op(Op::Qsa(op)) = node.term else {
        return None;
    };
    let (q, k, kn) = (node.args[0], node.args[1], node.args[2]);
    let &[seqs, most, dim] = &tree.node(k).shape[..] else {
        return None;
    };
    let span = parse_span(tree, op.ragged, &node.args, seqs, most, None, false)?;
    let target = tessera_lower::module::Target {
        rows: span.rows as u64,
        chip: &tree.chip,
    };
    let tune = Tune::at(&tree.knobs, target);
    if mode == QsaScoreMode::Fp8Tc && tune.fp8_score() == 0 {
        return None;
    }
    let compress = op.compress as usize;
    let budget = op.budget as usize;
    let rotary = op.rotary as usize;
    if compress == 0 || dim == 0 || span.heads == 0 || rotary > dim || !rotary.is_multiple_of(2) {
        return None;
    }
    let block_topk = budget / compress;
    let max_blocks = span.keys.most() / compress;
    if span.rows == 0 || block_topk == 0 {
        return None;
    }
    let all_blocks = max_blocks <= block_topk;
    if mode != QsaScoreMode::F32 && all_blocks {
        return None;
    }
    let direct_k = matches!(&tree.node(k).term, Term::Op(Op::Append(_)))
        && tree.node(k).args[1] == span.slots
        && tree.node(k).args[2] == span.positions
        && matches!(&tree.node(kn).term, Term::Leaf(Home::Weight(_)));
    let raw_context = if op.ragged
        && let Term::Op(Op::Append(ki)) = &tree.node(k).term
    {
        tree.kept_layout(*ki)?.2
    } else {
        most
    };
    let can_cache = op.block_cache.filter(|&bk| {
        direct_k
            && dim.is_multiple_of(compress)
            && tree
                .kept_layout(bk)
                .is_some_and(|(_, l, c)| l == span.kept && c == raw_context)
            && span
                .kept
                .page()
                .is_none_or(|p| p >= compress && p.is_multiple_of(compress))
    });
    let cached_bk = can_cache.filter(|_| {
        dim <= QSA_KEY_DIM_MAX
            && (span.kept.name() != "ring" || raw_context.is_multiple_of(compress))
    });
    if (all_blocks || can_cache.is_some()) && cached_bk.is_none() {
        return None;
    }
    if !all_blocks && block_topk > QSA_MAX_TOPK {
        return Some(Err(format!(
            "block_topk={block_topk} exceeds max {QSA_MAX_TOPK}"
        )));
    }
    if rotary > 0 && max_blocks > 0 {
        if !op.theta.is_finite() || op.theta <= 0.0 {
            return Some(Err(format!(
                "qsa rope theta {} must be positive finite",
                op.theta
            )));
        }
        let max_pos = ((max_blocks - 1) * compress) as f64;
        let max_freq = if op.theta < 1.0 {
            (op.theta as f64).powf(-((rotary - 2) as f64) / (rotary as f64))
        } else {
            1.0
        };
        let max_ang = max_pos * max_freq;
        if !max_ang.is_finite() || max_ang > QSA_MAX_ROPE_ANGLE {
            return Some(Err(format!(
                "qsa rope angle {max_ang:.3e} exceeds max {QSA_MAX_ROPE_ANGLE:.0}"
            )));
        }
    }
    if !plain_io(tree.node(q).form) || !plain_io(tree.node(kn).form) {
        return Some(Err("qsa query and norm require f32 or bf16".into()));
    }
    let k_form = tree.node(k).form;
    if k_fmt_code(k_form).is_none() {
        return Some(Err(format!(
            "qsa key form {} (supports fp8, bf16, f32)",
            k_form.name()
        )));
    }
    let picks = budget.checked_add(compress)?.checked_sub(1)?;
    let batch = span.rows.clamp(1, tune.score_batch());
    let u32_dims = [
        seqs,
        span.rows,
        span.queries,
        max_blocks,
        span.heads,
        dim,
        compress,
        rotary,
        span.context,
        picks,
        block_topk,
        batch,
    ];
    if !u32_dims.into_iter().all(fits_u32)
        || !max_blocks.checked_mul(compress).is_some_and(fits_u32)
    {
        return None;
    }
    let fp8_lay = if mode == QsaScoreMode::Fp8Tc {
        if seqs
            .checked_mul(max_blocks)
            .is_none_or(|n| n > QSA_FP8_MAX_K_BLOCKS)
        {
            return None;
        }
        let lay = fp8_scratch(batch, span.rows, seqs, max_blocks, span.heads, dim)?;
        let n_sc = lay.dim_pad / 32;
        let qg = span
            .rows
            .checked_mul(span.heads)?
            .checked_mul(n_sc)?
            .div_ceil(64);
        let kg = max_blocks.checked_mul(n_sc)?.div_ceil(64);
        let max_g = i32::MAX as usize;
        if !fits_u32(lay.dim_pad)
            || lay.dim_pad > u32::MAX as usize - 64
            || span.heads > u32::MAX as usize - 3
            || !fits_u32(lay.sc_stride)
            || qg > max_g
            || kg > max_g
        {
            return None;
        }
        Some(lay)
    } else {
        None
    };
    let scores_len = if all_blocks {
        1
    } else if let Some(lay) = fp8_lay {
        lay.total_f32
    } else {
        batch.checked_mul(max_blocks)?
    };
    let out_len = span.rows.checked_mul(picks)?;
    let q_bf16 = tree.node(q).form.name() == "bf16";
    let kn_bf16 = tree.node(kn).form.name() == "bf16";
    let rows_ext = if op.ragged {
        tree.node(q).extents[0]
    } else {
        Extent::Fixed(span.rows)
    };
    let mk_batch = |bk_bf16, cached, score_off| FastQsaBatch {
        batch,
        seqs,
        rows: span.rows,
        rows_ext,
        queries: span.queries,
        max_blocks,
        heads: span.heads,
        dim,
        picks,
        block_topk,
        compress,
        context: span.context,
        kept: span.kept,
        ragged: op.ragged,
        q_bf16,
        bk_bf16,
        cached,
        mode,
        score_off,
    };
    let spec = QsaKeySpec {
        seqs,
        max_blocks,
        context: span.context,
        dim,
        compress,
        rotary,
        theta: op.theta,
        eps: op.eps,
        kept: span.kept,
        k_form,
        kn_bf16,
    };
    if let Some(bk) = cached_bk {
        let bk_bf16 = k_form.name() != "f32";
        let d0 = Draft::new(
            FastQsaKeysInc {
                spec,
                rows: span.rows,
                rows_ext,
                bk_bf16,
            },
            [
                Read::Node(k),
                Read::Node(kn),
                Read::Node(span.slots),
                Read::Node(span.positions),
                Read::Kept(bk),
            ],
            scores_len,
        );
        let d1 = Draft::new(
            mk_batch(bk_bf16, true, 0),
            [
                Read::Node(q),
                Read::Kept(bk),
                Read::Node(span.slots),
                Read::Node(span.positions),
                Read::Draft(0),
            ],
            out_len,
        );
        return Some(Ok(vec![d0, d1]));
    }
    let bk_len = seqs.checked_mul(max_blocks)?.checked_mul(dim)?;
    let score_off = if fp8_lay.is_some() {
        bk_len.checked_next_multiple_of(4)?
    } else {
        bk_len
    };
    let scratch_len = score_off.checked_add(scores_len)?;
    let d0 = Draft::new(
        FastQsaKeys {
            spec,
            keys: span.keys,
        },
        [Read::Node(k), Read::Node(kn)],
        scratch_len,
    );
    let d1 = Draft::new(
        mk_batch(false, false, score_off),
        [
            Read::Node(q),
            Read::Draft(0),
            Read::Node(span.slots),
            Read::Node(span.positions),
        ],
        out_len,
    );
    Some(Ok(vec![d0, d1]))
}

fn check_qsa(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    check_qsa_mode(tree, at, QsaScoreMode::F32)
}

fn check_qsa_tc(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    check_qsa_mode(tree, at, QsaScoreMode::Bf16Tc)
}

fn check_qsa_fp8(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    check_qsa_mode(tree, at, QsaScoreMode::Fp8Tc)
}

cuda_rule!("fast_qsa", check = check_qsa);
cuda_rule!("fast_qsa_tc", check = check_qsa_tc);
cuda_rule!("fast_qsa_fp8", check = check_qsa_fp8);
