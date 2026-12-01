//! Vectorized CUDA ragged causal convolution span rule.

use crate::conv::match_site;
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use tessera_device::{Backend, cuda_rule, f32_only, needs};
use tessera_graph::{Op, Order};
use tessera_lower::form::{Load as Stored, plain};
use tessera_lower::{
    Arg, Draft, Extent, GUESS, Keeping, Kernel, KernelRef, Launch, Load, Needs, Read, Shape,
    Source, Step, T, Term, Tree, knob, load_key,
};

const KERNEL: &str = include_str!("cuda_conv.cu");
const SPAN_ROWS: usize = 65;
const MAX_HIST: usize = 16;
const DEFAULT_WARPS: usize = 2;
const DEFAULT_SPAN_BLK: usize = 8;
const MAX_SM_THREADS: usize = 1024;
const ROWS_THREADS: usize = 32;
const RTILE: usize = 16;
const ROWS_SMEM: usize = 576;

knob!("conv_span_cuda", "span_rows", 1, 65);
knob!("conv_span_cuda", "warps", 1, 16);
knob!("conv_span_cuda", "rtile", 4, 64);
knob!("conv_span_cuda", "min_blocks", 1, 16);
knob!("conv_rows_cuda", "min_blocks", 1, 16);

tessera_device::device_module!(
    pub cuda_conv_source,
    cuda_conv_source_with = Cuda("cuda_conv.kernel", KERNEL)
);

fn out_entry(span: bool, commit: bool, bf16: bool, dynamic: bool) -> &'static str {
    if !span && commit {
        return "cc_commit32";
    }
    match (span, bf16, dynamic) {
        (true, false, false) => "cc_span64_f32_s",
        (true, true, false) => "cc_span64_bf16_s",
        (true, false, true) => "cc_span64_f32_d",
        (true, true, true) => "cc_span64_bf16_d",
        (false, false, false) => "cc_rows32_f32_s",
        (false, true, false) => "cc_rows32_bf16_s",
        (false, false, true) => "cc_rows32_f32_d",
        (false, true, true) => "cc_rows32_bf16_d",
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.w_form.suffixed(if self.span { "conv_span_cuda" } else { "conv_rows_cuda" }),
    sizes = [
        self.seqs,
        self.rows.most(),
        self.width,
        self.taps,
        self.dilation,
        usize::from(self.dynamic),
        usize::from(self.post),
    ],
    work = self.rows.most() * self.width * self.taps,
    guess = GUESS * 0.25,
    order = Order::PerConfig,
    needs = conv_needs(self),
    accepts = conv_accepts,
    emits = f32_only,
    source = conv_source(self),
    launches = conv_launches,
    load = conv_load,
    load_key = load_key((
        self.span,
        self.keeping == Keeping::Commits,
        self.seqs,
        self.rows,
        self.width,
        self.taps,
        self.dilation,
        self.dynamic,
        self.post,
        self.w_form.name(),
        (self.warps, self.rtile, self.min_blocks),
    )),
    commit = conv_commit,
)]
struct CudaConv {
    span: bool,
    seqs: usize,
    rows: Extent,
    width: usize,
    taps: usize,
    dilation: usize,
    dynamic: bool,
    post: u8,
    scale: f32,
    keeping: Keeping,
    w_form: &'static dyn Stored,
    warps: usize,
    rtile: usize,
    min_blocks: Option<u32>,
}

impl CudaConv {
    fn threads(&self) -> usize {
        if self.span {
            self.warps * 32
        } else {
            ROWS_THREADS
        }
    }

    fn smem(&self) -> usize {
        if self.span {
            (self.rtile * (MAX_HIST + 3) + self.warps + 1) * 4
        } else {
            ROWS_SMEM
        }
    }
}

type SpanEntryMap = Mutex<HashMap<(&'static str, usize, usize), &'static str>>;

fn custom_span_entry(base: &'static str, warps: usize, rtile: usize) -> &'static str {
    static NAMES: OnceLock<SpanEntryMap> = OnceLock::new();
    let mut map = NAMES.get_or_init(Default::default).lock().unwrap();
    map.entry((base, warps, rtile))
        .or_insert_with(|| Box::leak(format!("{base}_w{warps}_r{rtile}").into_boxed_str()))
}

fn conv_source(k: &CudaConv) -> Source {
    let base = out_entry(
        k.span,
        k.keeping == Keeping::Commits,
        k.w_form.name() == "bf16",
        k.dynamic,
    );
    let custom_geom = k.span && (k.warps != DEFAULT_WARPS || k.rtile != RTILE);
    let entry = if custom_geom {
        custom_span_entry(base, k.warps, k.rtile)
    } else {
        base
    };
    let mut defs = Vec::new();
    if custom_geom {
        defs.push(("CC_SPAN_CUSTOM", 1));
        defs.push(("CC_SPAN_WARPS", k.warps));
        defs.push(("CC_SPAN_RTILE", k.rtile));
    }
    if let Some(mb) = k.min_blocks {
        let name = if k.span { "CC_SPAN_BLK" } else { "CC_ROWS_BLK" };
        defs.push((name, mb as usize));
    }
    cuda_conv_source_with(entry, defs)
}

fn conv_needs(k: &CudaConv) -> Needs {
    needs(Backend::Cuda, k.smem(), k.threads())
}

fn conv_accepts(k: &CudaConv, input: usize, form: &dyn Stored) -> bool {
    k.w_form.taken(input, 1, form)
}

fn conv_commit(k: &CudaConv) -> Option<KernelRef> {
    k.keeping.twin(|keeping| CudaConv { keeping, ..*k })
}

fn conv_load(k: &CudaConv, _: usize) -> Option<Load> {
    let rows = k.rows.most().max(1);
    let threads = k.threads();
    let smem = k.smem();
    let (groups, trips) = if k.span {
        let c_blocks = k.width.div_ceil(threads * 4);
        (rows.div_ceil(k.rtile) * c_blocks, k.rtile as f64)
    } else {
        let c_blocks = k.width.div_ceil(threads * 4);
        (k.seqs * c_blocks, rows.div_ceil(k.seqs.max(1)) as f64)
    };
    let row_bytes = (4 * rows * k.width) as f64;
    let w_elems = if k.dynamic {
        rows * k.width * k.taps
    } else {
        k.width * k.taps
    };
    let mut reads = vec![row_bytes, k.w_form.bytes(w_elems) as f64];
    if k.post == 2 {
        reads.push(row_bytes);
    }
    Some(Load {
        threads: groups * threads,
        group: threads,
        trips,
        reads,
        written: row_bytes,
        flight: 1024.0,
        group_bytes: smem as f64,
        ..Load::default()
    })
}

fn conv_launches(k: &CudaConv, step: &Step) -> Vec<Launch> {
    let rows = k.keeping.rows(k.rows);
    let state = step.read(step.reads.len() - 1);
    if !k.span && k.keeping == Keeping::Commits {
        let c_blocks = k.width.div_ceil(ROWS_THREADS * 4);
        let hist_len = (k.taps - 1) * k.dilation;
        return vec![Launch {
            args: vec![
                step.read(0),
                step.read(2),
                step.read(3),
                state,
                k.keeping.keep(step),
                Arg::size(rows),
                Arg::count(k.seqs),
                Arg::count(k.width),
                Arg::count(hist_len),
            ],
            shape: Shape::Grid {
                across: k.seqs * c_blocks,
                down: 1,
                threads: ROWS_THREADS,
            },
        }];
    }
    let res = if k.post == 2 {
        step.read(4)
    } else {
        step.read(0)
    };
    let mut base = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.read(3),
        res,
        state,
        step.out(),
        k.keeping.keep(step),
        Arg::value(&k.scale),
        Arg::size(rows),
        Arg::count(k.seqs),
        Arg::count(k.width),
        Arg::count(k.taps),
        Arg::count(k.dilation),
        Arg::count(usize::from(k.post)),
    ];
    if !k.span {
        // Stores and Peeks both write outputs and `keep`.
        let c_blocks = k.width.div_ceil(ROWS_THREADS * 4);
        base.push(Arg::count(0usize));
        return vec![Launch {
            args: base,
            shape: Shape::Grid {
                across: k.seqs * c_blocks,
                down: 1,
                threads: ROWS_THREADS,
            },
        }];
    }
    let threads = k.threads();
    let c_blocks = k.width.div_ceil(threads * 4);
    let mut state_args = base.clone();
    base.push(Arg::count(0));
    state_args.push(Arg::count(1));
    let out_launch = Launch {
        args: base,
        shape: Shape::Grid {
            across: rows.most().div_ceil(k.rtile) * c_blocks,
            down: 1,
            threads,
        },
    };
    let state_launch = Launch {
        args: state_args,
        shape: Shape::Grid {
            across: k.seqs * c_blocks,
            down: 1,
            threads,
        },
    };
    if k.keeping == Keeping::Commits {
        return vec![state_launch];
    }
    vec![out_launch, state_launch]
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site = match_site(tree, at)?;
    let node = tree.node(site.conv);
    let Term::Op(Op::Conv(c)) = node.term else {
        return None;
    };
    let idx = c.state?;
    let [x, w, slots, positions] = node.args[..] else {
        return None;
    };
    let rows = tree.node(x).extents[0];
    if rows.most() == 0 {
        return None;
    }
    let span_rows = tree
        .knobs
        .get("conv_span_cuda", "span_rows")
        .unwrap_or(SPAN_ROWS);
    let span = rows.most() >= span_rows;
    if node.form.name() != "f32" || tree.node(x).form.name() != "f32" {
        return None;
    }
    let w_form = plain(tree.node(w).form);
    if !matches!(w_form.name(), "f32" | "bf16") {
        return None;
    }
    let width = *node.shape.last()?;
    if !width.is_multiple_of(4) {
        return None;
    }
    let taps = *tree.node(w).shape.last()?;
    let dilation = c.dilation as usize;
    let hist = taps.checked_sub(1)? * dilation;
    if hist == 0 || hist > MAX_HIST || taps > MAX_HIST {
        return None;
    }
    let seqs = *tree.fixed_kept(idx)?.first()?;
    let dynamic = tree.node(w).shape.len() > 2;
    let mut reads = vec![
        Read::Node(x),
        Read::Node(w),
        Read::Node(slots),
        Read::Node(positions),
    ];
    if let Some(res) = site.res {
        reads.push(Read::Node(res));
    }
    reads.push(Read::Kept(idx));
    let warps = if span {
        tree.knobs
            .get("conv_span_cuda", "warps")
            .unwrap_or(DEFAULT_WARPS)
    } else {
        1
    };
    let rtile = if span {
        tree.knobs.get("conv_span_cuda", "rtile").unwrap_or(RTILE)
    } else {
        RTILE
    };
    let threads = if span { warps * 32 } else { ROWS_THREADS };
    let max_blk = (MAX_SM_THREADS / threads).max(1);
    let req_blk = tree.knobs.get(
        if span {
            "conv_span_cuda"
        } else {
            "conv_rows_cuda"
        },
        "min_blocks",
    );
    if let Some(mb) = req_blk
        && mb > max_blk
    {
        return None;
    }
    let min_blocks = match req_blk {
        Some(mb) => Some(mb as u32),
        None if span && DEFAULT_SPAN_BLK > max_blk => Some(max_blk as u32),
        None => None,
    };
    let k = CudaConv {
        span,
        seqs,
        rows,
        width,
        taps,
        dilation,
        dynamic,
        post: site.post,
        scale: site.scale,
        keeping: tree.keeping(),
        w_form,
        warps,
        rtile,
        min_blocks,
    };
    Some(vec![Draft::new(k, reads, rows.most() * width)])
}

cuda_rule!("conv_span_cuda", propose);
