//! CUDA QSA block key, tiled score, and top-k rule.

use super::stage::{page_shift, parse_span};
use super::{LOCAL, io_match, plain_io};
use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::{Op, Order};
use tessera_lower::form::Load as Stored;
use tessera_lower::kept::Layout;
use tessera_lower::{
    Arg, ByBackend, Draft, Extent, Kernel, Launch, Load, Needs, Ops, Read, Shape, Source, Step, T,
    Term, Tree,
};

const KERNEL_QSA: &str = include_str!("qsa.cu");
const SCORE_BATCH: usize = 256;
const QSA_MAX_TOPK: usize = 2048;
const QSA_MAX_ROPE_ANGLE: f64 = 1_048_576.0;
const QSA_KEY_SMEM: usize = 512 * 4 + 16;
const QSA_BATCH_SMEM: usize = 17_600;

tessera_lower::knob_table! {
    kernel "fast_qsa";
    score_batch = SCORE_BATCH, knob 1..=1024;
}

tessera_device::device_module!(qsa_text = Cuda("qsa.cu", KERNEL_QSA, LOCAL));

fn qsa_source(entry: &'static str) -> Source {
    Source::Fixed {
        text: ByBackend::from_fn(|_| qsa_text()),
        entry,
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

/// CUDA pooling, RMSNorm, and half-split RoPE for QSA block keys.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_qsa_keys",
    sizes = [self.seqs, self.max_blocks, self.dim],
    work = self.seqs * self.max_blocks * self.dim * self.compress,
    accepts = qkeys_accepts,
    emits = qkeys_emits,
    needs = qkeys_needs(),
    order = Order::PerConfig,
    source = qsa_source("tessera_qsa_keys"),
    launches = qkeys_launches,
    load = qkeys_load,
    load_key = tessera_lower::load_key(((self.seqs, self.max_blocks, self.keys, self.context, self.dim, self.compress, self.rotary), (self.kept.name(), self.k_form.name(), self.kn_bf16, self.theta.to_bits(), self.eps.to_bits()))),
    unproven,
)]
struct FastQsaKeys {
    seqs: usize,
    max_blocks: usize,
    keys: Extent,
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

fn qkeys_needs() -> Needs {
    needs(Backend::Cuda, QSA_KEY_SMEM, 128)
}

fn qkeys_emits(_: &FastQsaKeys, form: &dyn Stored) -> bool {
    form.name() == "f32"
}

fn qkeys_accepts(k: &FastQsaKeys, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == k.k_form.name(),
        1 => io_match(k.kn_bf16, form),
        _ => false,
    }
}

fn qkeys_load(k: &FastQsaKeys, _: usize) -> Option<Load> {
    let blocks = (k.seqs * k.max_blocks).max(1);
    let read_k = k.k_form.bytes(blocks * k.compress * k.dim) as f64;
    let out_b = (blocks * k.dim * 4) as f64;
    Some(Load {
        threads: blocks * 128,
        group: 128,
        trips: k.compress.max(1) as f64,
        trip: Ops {
            loads: 1.0,
            stores: 1.0,
            fresh: 1.0,
            width: 4.0,
            ..Ops::default()
        },
        reads: vec![read_k],
        written: out_b,
        flight: 256.0,
        ..Load::default()
    })
}

fn qkeys_launches(k: &FastQsaKeys, step: &Step) -> Vec<Launch> {
    let table = step.kept_for(k.kept, true).unwrap_or_else(|| step.read(0));
    let k_host = if k.kept.page().is_some() {
        Arg::KeptHost(step.reads[0])
    } else {
        step.read(0)
    };
    let args = vec![
        step.read(0),
        step.read(1),
        step.out(),
        table,
        k_host,
        Arg::value(&k.theta),
        Arg::value(&k.eps),
        Arg::count(k.seqs),
        Arg::count(k.max_blocks),
        Arg::size(k.keys),
        Arg::count(k.dim),
        Arg::count(k.compress),
        Arg::count(k.rotary),
        Arg::count(k.context),
        Arg::count(page_shift(k.kept)),
        Arg::count(k_fmt_code(k.k_form).expect("checked k_form")),
        Arg::count(usize::from(k.kn_bf16)),
    ];
    let shape = Shape::Grid {
        across: k.max_blocks.max(1),
        down: k.seqs.max(1),
        threads: 128,
    };
    vec![Launch { args, shape }]
}

/// CUDA tiled QSA scorer, radix top-k, and token expander.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_qsa_batch",
    sizes = [self.rows, self.max_blocks, self.heads, self.dim],
    work = self.rows * self.max_blocks * self.heads * self.dim,
    accepts = qbatch_accepts,
    emits = qbatch_emits,
    needs = qbatch_needs(),
    order = Order::PerConfig,
    source = qsa_source("tessera_qsa_batch"),
    launches = qbatch_launches,
    load = qbatch_load,
    load_key = tessera_lower::load_key(((self.rows, self.queries, self.max_blocks, self.heads, self.dim), (self.picks, self.block_topk, self.compress, self.batch, self.ragged, self.q_bf16, self.score_off))),
    unproven,
)]
struct FastQsaBatch {
    batch: usize,
    rows: usize,
    queries: usize,
    max_blocks: usize,
    heads: usize,
    dim: usize,
    picks: usize,
    block_topk: usize,
    compress: usize,
    ragged: bool,
    q_bf16: bool,
    score_off: usize,
}

fn qbatch_needs() -> Needs {
    needs(Backend::Cuda, QSA_BATCH_SMEM, 256)
}

fn qbatch_emits(_: &FastQsaBatch, form: &dyn Stored) -> bool {
    form.name() == "u32"
}

fn qbatch_accepts(k: &FastQsaBatch, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => io_match(k.q_bf16, form),
        1 => form.name() == "f32",
        2 | 3 if !k.ragged => true,
        2 | 3 => form.name() == "u32",
        _ => false,
    }
}

fn qbatch_load(k: &FastQsaBatch, _: usize) -> Option<Load> {
    let bx = k.max_blocks.div_ceil(64).max(1);
    let by = k.rows.div_ceil(32).max(1);
    let q_elem = if k.q_bf16 { 2 } else { 4 };
    let q_bytes = (k.rows * k.heads * k.dim * q_elem) as f64;
    let bk_bytes = (by * k.max_blocks * k.dim * 4) as f64;
    Some(Load {
        threads: bx * by * 256,
        group: 256,
        trips: (k.dim.div_ceil(16) * k.heads.div_ceil(4)).max(1) as f64,
        reads: vec![q_bytes, bk_bytes],
        written: (k.rows * k.picks * 4) as f64,
        flight: 1024.0,
        ..Load::default()
    })
}

fn qbatch_launches(k: &FastQsaBatch, step: &Step) -> Vec<Launch> {
    let score_bx = k.max_blocks.div_ceil(64).max(1);
    let mut out = Vec::new();
    let mut m0 = 0usize;
    while m0 < k.rows {
        let nm = (k.rows - m0).min(k.batch);
        let mk_args = |mode: usize| {
            let mut args = vec![
                step.read(0),
                step.read(1),
                step.read(2),
                step.read(3),
                step.out(),
            ];
            let counts = [
                mode,
                m0,
                nm,
                k.queries,
                k.max_blocks,
                k.heads,
                k.dim,
                k.picks,
                k.block_topk,
                k.compress,
                usize::from(k.ragged),
                usize::from(k.q_bf16),
            ];
            args.extend(counts.into_iter().map(Arg::count));
            args.push(Arg::value(&(k.score_off as u64)));
            args
        };
        out.push(Launch {
            args: mk_args(0),
            shape: Shape::Grid {
                across: score_bx,
                down: nm.div_ceil(32).max(1),
                threads: 256,
            },
        });
        out.push(Launch {
            args: mk_args(1),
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

/// Lowers `Op::Qsa` to CUDA key, score, and top-k kernels.
fn check_qsa(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let node = tree.node(at);
    let Term::Op(Op::Qsa(op)) = node.term else {
        return None;
    };
    let (q, k, kn) = (node.args[0], node.args[1], node.args[2]);
    let &[seqs, most, dim] = &tree.node(k).shape[..] else {
        return None;
    };
    let span = parse_span(tree, op.ragged, &node.args, seqs, most, None, false)?;
    let compress = op.compress as usize;
    let budget = op.budget as usize;
    let rotary = op.rotary as usize;
    if compress == 0 || dim == 0 || span.heads == 0 || rotary > dim || !rotary.is_multiple_of(2) {
        return None;
    }
    let block_topk = budget / compress;
    let max_blocks = span.keys.most() / compress;
    if max_blocks <= block_topk || span.rows == 0 || block_topk == 0 {
        return None;
    }
    if block_topk > QSA_MAX_TOPK {
        return Some(Err(format!(
            "block_topk={block_topk} exceeds max {QSA_MAX_TOPK}"
        )));
    }
    if rotary > 0 {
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
    let picks = budget + compress - 1;
    let target = tessera_lower::module::Target {
        rows: span.rows as u64,
        chip: &tree.chip,
    };
    let batch = span
        .rows
        .clamp(1, Tune::at(&tree.knobs, target).score_batch());
    let bk_len = seqs.checked_mul(max_blocks)?.checked_mul(dim)?;
    let scratch_len = bk_len.checked_add(batch.checked_mul(max_blocks)?)?;
    let q_bf16 = tree.node(q).form.name() == "bf16";
    let kn_bf16 = tree.node(kn).form.name() == "bf16";
    let d0 = Draft::new(
        FastQsaKeys {
            seqs,
            max_blocks,
            keys: span.keys,
            context: span.context,
            dim,
            compress,
            rotary,
            theta: op.theta,
            eps: op.eps,
            kept: span.kept,
            k_form,
            kn_bf16,
        },
        [Read::Node(k), Read::Node(kn)],
        scratch_len,
    );
    let d1 = Draft::new(
        FastQsaBatch {
            batch,
            rows: span.rows,
            queries: span.queries,
            max_blocks,
            heads: span.heads,
            dim,
            picks,
            block_topk,
            compress,
            ragged: op.ragged,
            q_bf16,
            score_off: bk_len,
        },
        [
            Read::Node(q),
            Read::Draft(0),
            Read::Node(span.slots),
            Read::Node(span.positions),
        ],
        span.rows * picks,
    );
    Some(Ok(vec![d0, d1]))
}

cuda_rule!("fast_qsa", check = check_qsa);
