//! GQA-shared split-K decode attention with sinks and bias.

use tessera_device::{Backend, cuda_rule, f32_only, needs, rocm_rule};
use tessera_graph::{Op, Order};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored, plain};
use tessera_lower::kept::{Dense, Layout};
use tessera_lower::{
    Arg, Compute, Draft, Extent, GUESS, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T,
    Term, Tree, load_key, sites,
};

const KERNEL: &str = include_str!("decode.cu");
const WARPS: usize = 4;
const THREADS: usize = WARPS * 32;
const MAX_ROWS: usize = 16;
const REL_DIM: usize = 16;
const GRP_THREADS: usize = 64;
const GRP_BQ: usize = 32;
const GRP_BR: usize = 8;
const GRP_MAX_ROWS: usize = 33;
const LONG_VERIFY_SEEN: usize = 512;
const TC_BK: usize = 32;
const TC_VERIFY_SMEM: usize = 24_704;
const TC_THREADS_256: usize = 384;
const TC_VERIFY_SMEM_256: usize = 45_312;

fn tc_verify_ok(m: &RaggedMeta) -> bool {
    !m.x_bf16
        && !m.y_bf16
        && matches!(m.width, 128 | 256)
        && m.kv_form.name() == "fp8"
        && m.heads / m.kv_heads <= 32
}

fn tc_row_step(width: usize, gqa: usize) -> usize {
    if width == 256 {
        (96 / gqa.max(1)).clamp(1, 16)
    } else {
        (32 / gqa.next_power_of_two()).clamp(1, 8)
    }
}

/// Key rows per ROCm WMMA tile at head `width`.
pub(crate) fn rocm_bk(width: usize) -> usize {
    if width >= 256 { 16 } else { 32 }
}

/// First row count that leaves decode for ragged prefill.
pub(crate) fn decode_row_cap(m: &RaggedMeta, cuda: bool, bf16: bool) -> usize {
    if cuda && m.keys.most() <= 4096 {
        65
    } else if ((cuda && bf16 && tc_verify_ok(m)) || (!cuda && grp_entry(m).is_some()))
        && m.seen() > LONG_VERIFY_SEEN
    {
        GRP_MAX_ROWS
    } else {
        MAX_ROWS
    }
}

/// WMMA verify entry for f32 or bf16 KV.
fn grp_entry(m: &RaggedMeta) -> Option<&'static str> {
    match (m.width, m.kv_form.name()) {
        (64, "f32") => Some("rocm_dec_grp_64_f32"),
        (64, "bf16") => Some("rocm_dec_grp_64_bf16"),
        (128, "f32") => Some("rocm_dec_grp_128_f32"),
        (128, "bf16") => Some("rocm_dec_grp_128_bf16"),
        (256, "f32") => Some("rocm_dec_grp_256_f32"),
        (256, "bf16") => Some("rocm_dec_grp_256_bf16"),
        _ => None,
    }
}

tessera_lower::knob_table! {
    kernel "cuda_decode_sunk" as CudaTune;
    splits, knob 1..=64, dynamic;
}

tessera_lower::knob_table! {
    kernel "rocm_decode_sunk" as RocmTune;
    splits, knob 1..=32, dynamic;
}

tessera_device::device_module!(pub cuda_decode_source = Cuda("decode.kernel", KERNEL, crate::LOCAL));
tessera_device::device_module!(pub rocm_decode_source = Rocm("decode.kernel", KERNEL, crate::LOCAL));

fn decode_entry(width: usize, kv_form: &str, verify: bool) -> Option<&'static str> {
    match (verify, width, kv_form) {
        (false, 64, "f32") => Some("rocm_dec_sunk_64_f32"),
        (false, 64, "bf16") => Some("rocm_dec_sunk_64_bf16"),
        (false, 64, "fp8") => Some("rocm_dec_sunk_64_fp8"),
        (false, 128, "f32") => Some("rocm_dec_sunk_128_f32"),
        (false, 128, "bf16") => Some("rocm_dec_sunk_128_bf16"),
        (false, 128, "fp8") => Some("rocm_dec_sunk_128_fp8"),
        (false, 256, "f32") => Some("rocm_dec_sunk_256_f32"),
        (false, 256, "bf16") => Some("rocm_dec_sunk_256_bf16"),
        (false, 256, "fp8") => Some("rocm_dec_sunk_256_fp8"),
        (true, 64, "f32") => Some("rocm_dec_verify_64_f32"),
        (true, 64, "bf16") => Some("rocm_dec_verify_64_bf16"),
        (true, 64, "fp8") => Some("rocm_dec_verify_64_fp8"),
        (true, 128, "f32") => Some("rocm_dec_verify_128_f32"),
        (true, 128, "bf16") => Some("rocm_dec_verify_128_bf16"),
        (true, 128, "fp8") => Some("rocm_dec_verify_128_fp8"),
        (true, 256, "f32") => Some("rocm_dec_verify_256_f32"),
        (true, 256, "bf16") => Some("rocm_dec_verify_256_bf16"),
        (true, 256, "fp8") => Some("rocm_dec_verify_256_fp8"),
        _ => None,
    }
}

pub(crate) fn kept_mode(
    layout: &'static dyn Layout,
    context: usize,
) -> Option<(usize, usize, usize, usize)> {
    if let Some(page) = layout.page() {
        if !page.is_power_of_two() {
            return None;
        }
        Some((
            2,
            context.div_ceil(page),
            page.trailing_zeros() as usize,
            page - 1,
        ))
    } else if layout.name() == "dense" {
        Some((0, context, 0, 0))
    } else if layout.name() == "ring" {
        Some((1, context, 0, 0))
    } else {
        None
    }
}

fn pick_splits(rows: usize, kv_heads: usize, seen: usize, cuda: bool, tc256: bool) -> usize {
    if seen < 256 {
        return 1;
    }
    if tc256 {
        let groups = (rows * kv_heads).max(1);
        let goal = if seen >= 4096 { 96usize } else { 48usize };
        let cap = (seen / 128).clamp(1, 48);
        return goal.div_ceil(groups).clamp(1, cap);
    }
    let goal = match (cuda, seen >= 2048) {
        (true, true) => 192usize,
        (true, false) => 128usize,
        (false, true) => 128usize,
        (false, false) => 80usize,
    };
    let cap = (seen / 64).clamp(1, if cuda { 32 } else { 16 });
    goal.div_ceil((rows * kv_heads).max(1)).clamp(1, cap)
}

/// Shared ragged attention metadata for ROCm decode and prefill.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RaggedMeta {
    pub rows: Extent,
    pub keys: Extent,
    pub context: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub width: usize,
    pub scale: f32,
    pub window: (usize, usize),
    pub sink_mode: usize,
    pub rel_win: usize,
    pub rel_mode: u32,
    pub kept: &'static dyn Layout,
    pub sparse: bool,
    pub kv_form: &'static dyn Stored,
    pub x_bf16: bool,
    pub y_bf16: bool,
}

impl RaggedMeta {
    pub(crate) fn seen(&self) -> usize {
        let span = self
            .window
            .0
            .saturating_add(self.window.1)
            .saturating_add(1);
        self.keys.most().min(span).max(1)
    }

    pub(crate) fn accepts(&self, input: usize, form: &dyn Stored) -> bool {
        match input {
            0 => {
                form.name()
                    == if self.x_bf16 {
                        BF16_FORM.name()
                    } else {
                        F32_FORM.name()
                    }
            }
            1 | 2 => form.name() == self.kv_form.name(),
            3 | 4 => form.name() == "u32",
            5 => self.sink_mode == 0 || form.name() == F32_FORM.name(),
            6 => self.rel_win == 0 || form.name() == F32_FORM.name(),
            7 => match self.rel_mode {
                1 => form.name() == BF16_FORM.name(),
                2 => form.name() == F32_FORM.name(),
                _ => true,
            },
            _ => false,
        }
    }

    /// Buffer arguments `0..10` including optional page table and output.
    pub(crate) fn buffer_args(&self, step: &Step) -> Vec<Arg> {
        let page_table = step
            .kept_for(self.kept, !self.sparse)
            .unwrap_or_else(|| step.read(3));
        vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.read(3),
            step.read(4),
            step.read(5),
            step.read(6),
            step.read(7),
            page_table,
            step.out(),
        ]
    }
}

/// Peels unshared `rel = r @ rel_proj` into attention.
fn peel_rel(tree: &Tree, lists: usize, rel_win: usize, rel: T) -> Option<(T, T, u32)> {
    if rel_win == 0 || tree.root(rel) {
        return None;
    }
    let m = tree.site::<sites::Matmul>(rel)?;
    if m.picked.is_some()
        || m.k != REL_DIM
        || m.n != rel_win
        || m.m != lists
        || tree.node(m.x).form.name() != F32_FORM.name()
    {
        return None;
    }
    let mode = match m.form.name() {
        "bf16" => 1,
        "f32" => 2,
        _ => return None,
    };
    Some((m.x, m.w, mode))
}

/// Parses a ragged unpicked `Op::Attend` node (f32 I/O).
pub(crate) fn parse_ragged(tree: &Tree, at: T) -> Option<Result<(RaggedMeta, [T; 8]), String>> {
    parse_ragged_io(tree, at, false)
}

/// Parses a ragged `Op::Attend` node with optional BF16 I/O.
pub(crate) fn parse_ragged_io(
    tree: &Tree,
    at: T,
    allow_bf16: bool,
) -> Option<Result<(RaggedMeta, [T; 8]), String>> {
    let node = tree.node(at);
    let Term::Op(Op::Attend(a)) = &node.term else {
        return None;
    };
    if !a.ragged || a.picked {
        return None;
    }
    let [q, k, v, slots, positions] = node.args[..5] else {
        return None;
    };
    let &[rows_n, heads, width] = &tree.node(q).shape[..] else {
        return None;
    };
    let &[_, most, kv_heads, kw] = &tree.node(k).shape[..] else {
        return None;
    };
    if kw != width || tree.node(v).shape.last() != Some(&width) {
        return Some(Err("mismatched q/k/v head width".into()));
    }
    if kv_heads == 0 || !heads.is_multiple_of(kv_heads) {
        return Some(Err("invalid gqa head counts".into()));
    }
    let qf = tree.node(q).form.name();
    let yf = node.form.name();
    let io_ok = |f: &str| f == "f32" || (allow_bf16 && f == "bf16");
    if !io_ok(qf) || !io_ok(yf) {
        return Some(Err("rocm attention requires f32 q and output".into()));
    }
    let x_bf16 = qf == "bf16";
    let y_bf16 = yf == "bf16";
    let k_form = plain(tree.node(k).form);
    let v_form = plain(tree.node(v).form);
    if k_form.name() != v_form.name() {
        return Some(Err("mismatched k/v forms".into()));
    }
    let (kept, context, sparse): (&'static dyn Layout, usize, bool) =
        match (&tree.node(k).term, &tree.node(v).term) {
            (Term::Op(Op::Append(ki)), Term::Op(Op::Append(vi))) => {
                let Some((_, layout, ctx)) = tree.kept_layout(*ki) else {
                    return Some(Err("missing k kept layout".into()));
                };
                let Some((_, vlayout, vctx)) = tree.kept_layout(*vi) else {
                    return Some(Err("missing v kept layout".into()));
                };
                if vlayout != layout || vctx != ctx {
                    return Some(Err("mismatched k/v kept layout".into()));
                }
                let ks = tree.is_sparse_kept(*ki);
                if ks != tree.is_sparse_kept(*vi) {
                    return Some(Err("mismatched k/v sparse pool".into()));
                }
                (layout, ctx, ks)
            }
            (Term::Op(Op::Append(_)), _) | (_, Term::Op(Op::Append(_))) => {
                return Some(Err("mixed kept and plain k/v".into()));
            }
            _ => (&Dense, most, false),
        };
    if kept_mode(kept, context).is_none() {
        return Some(Err(format!("unsupported kept layout {}", kept.name())));
    }
    let sinks = a.sinks_arg().map_or(q, |i| node.args[i]);
    let sink_mode = match a.sinks {
        false => 0,
        true => 1 + usize::from(tree.node(sinks).shape.len() > 1),
    };
    let rel = a.rel_bias_arg().map_or(q, |i| node.args[i]);
    let rel_win = match a.rel_bias {
        false => 0,
        true => *tree.node(rel).shape.last()?,
    };
    let (rel_a, rel_b, rel_mode) = match peel_rel(tree, rows_n * heads, rel_win, rel) {
        Some((ra, rb, mode)) => (ra, rb, mode),
        None => (rel, rel, 0),
    };
    let meta = RaggedMeta {
        rows: tree.node(q).extents[0],
        keys: tree.node(k).extents[1],
        context,
        heads,
        kv_heads,
        width,
        scale: a.scale,
        window: a.mask.window(most),
        sink_mode,
        rel_win,
        rel_mode,
        kept,
        sparse,
        kv_form: k_form,
        x_bf16,
        y_bf16,
    };
    Some(Ok((meta, [q, k, v, slots, positions, sinks, rel_a, rel_b])))
}

#[derive(Clone, Copy, Debug)]
struct DecodeSpec {
    m: RaggedMeta,
    splits: usize,
    entry: &'static str,
    cuda: bool,
    path: Path,
}

/// Rows per block: one, four, or matrix-unit tiles.
#[derive(Clone, Copy, Debug, Hash, PartialEq)]
enum Path {
    Single,
    Verify,
    Grouped,
    VerifyTc,
}

impl DecodeSpec {
    fn row_groups(&self, rows: usize) -> usize {
        match self.path {
            Path::Single => rows,
            Path::Verify => rows.div_ceil(WARPS),
            Path::Grouped => rows.div_ceil(GRP_BR),
            Path::VerifyTc => {
                rows.div_ceil(tc_row_step(self.m.width, self.m.heads / self.m.kv_heads))
            }
        }
    }

    fn threads(&self) -> usize {
        match self.path {
            Path::Grouped => GRP_THREADS,
            Path::VerifyTc if self.m.width == 256 => TC_THREADS_256,
            _ => THREADS,
        }
    }

    fn smem(&self) -> usize {
        let w = self.m.width;
        match self.path {
            Path::Single => 4 * (WARPS * w + 2 * WARPS),
            Path::Verify => 4 * (2 * WARPS * w + 2 * WARPS),
            Path::Grouped => {
                let bk = rocm_bk(w);
                let stage = (2 * bk * (w + 8)).max(2 * w * bk).max(2 * 16 * bk * 4);
                2 * GRP_BQ * (w + 8) + stage
            }
            Path::VerifyTc if w == 256 => TC_VERIFY_SMEM_256,
            Path::VerifyTc => TC_VERIFY_SMEM,
        }
    }

    fn backend(&self) -> Backend {
        if self.cuda {
            Backend::Cuda
        } else {
            Backend::Rocm
        }
    }

    fn source(&self, entry: &'static str) -> Source {
        if self.cuda {
            Source::cuda(cuda_decode_source(), entry)
        } else {
            Source::rocm(rocm_decode_source(), entry)
        }
    }

    fn decode_name(&self) -> &'static str {
        match (self.cuda, self.splits == 1) {
            (true, true) => "cuda_decode_sunk",
            (true, false) => "cuda_decode_split",
            (false, true) => "rocm_decode_sunk",
            (false, false) => "rocm_decode_split",
        }
    }

    fn merge_name(&self) -> &'static str {
        if self.cuda {
            "cuda_decode_merge"
        } else {
            "rocm_decode_merge"
        }
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.0.decode_name(),
    sizes = [self.0.m.rows.most(), self.0.m.keys.most(), self.0.m.heads, self.0.m.width, self.0.splits],
    work = self.0.m.rows.most() * self.0.m.heads * self.0.m.seen() * self.0.m.width,
    guess = GUESS * 0.5,
    accepts = self.0.m.accepts(input, form),
    emits = f32_only,
    needs = sunk_needs(&self.0),
    order = Order::PerConfig,
    source = self.0.source(self.0.entry),
    launches = sunk_launches,
    load = sunk_load,
    load_key = load_key((
        self.0.m.rows,
        self.0.m.keys,
        self.0.m.heads,
        self.0.m.kv_heads,
        self.0.m.width,
        self.0.m.window,
        self.0.splits,
        self.0.m.kv_form.name(),
        self.0.cuda,
        self.0.path,
    )),
)]
struct DecodeSunk(DecodeSpec);

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.0.merge_name(),
    sizes = [self.0.m.rows.most() * self.0.m.heads, self.0.m.width, self.0.splits],
    work = self.0.m.rows.most() * self.0.m.heads * self.0.m.width * self.0.splits,
    guess = GUESS * 0.5,
    accepts = merge_accepts,
    emits = f32_only,
    needs = merge_needs(&self.0),
    order = Order::PerConfig,
    source = self.0.source("rocm_dec_merge"),
    launches = merge_launches,
    load = merge_load,
    load_key = load_key((self.0.m.rows, self.0.m.heads, self.0.m.width, self.0.splits, self.0.cuda)),
)]
struct DecodeMerge(DecodeSpec);

fn merge_accepts(k: &DecodeMerge, input: usize, form: &dyn Stored) -> bool {
    match input {
        1 if k.0.m.sink_mode == 0 => true,
        _ => form.name() == F32_FORM.name(),
    }
}

fn sunk_needs(s: &DecodeSpec) -> Needs {
    Needs {
        tile: s.path == Path::Grouped,
        bf16_tile: s.path == Path::VerifyTc,
        ..needs(s.backend(), s.smem(), s.threads())
    }
}

fn merge_needs(s: &DecodeSpec) -> Needs {
    needs(s.backend(), 0, s.m.width)
}

fn sunk_load(k: &DecodeSunk, _: usize) -> Option<Load> {
    let s = &k.0;
    let m = &s.m;
    let rows = m.rows.most().max(1);
    let rblocks = s.row_groups(rows);
    let seen = m.seen();
    let groups = rblocks * m.kv_heads * s.splits;
    let span = match s.path {
        Path::Grouped => rocm_bk(m.width),
        Path::VerifyTc => TC_BK,
        Path::Single | Path::Verify => WARPS,
    };
    let q_bytes = (4 * rows * m.heads * m.width) as f64;
    let gqa = m.heads / m.kv_heads;
    let kv_passes = match s.path {
        Path::Single | Path::Verify => gqa.div_ceil(if m.width == 256 { 2 } else { 4 }),
        Path::Grouped | Path::VerifyTc => 1,
    };
    let kv_bytes = (2 * m
        .kv_form
        .bytes(rblocks * kv_passes * seen * m.kv_heads * m.width)) as f64;
    let out_stride = if s.splits == 1 {
        m.width
    } else {
        s.splits * (m.width + 2)
    };
    let per_group_rows = rows.div_ceil(rblocks);
    let qk_pv_ops = (4 * per_group_rows * gqa * m.width * span) as f64 / s.threads() as f64;
    let mut load = Load {
        threads: groups * s.threads(),
        group: s.threads(),
        trips: seen.div_ceil(span * s.splits).max(1) as f64,
        reads: vec![kv_bytes, q_bytes],
        written: (4 * rows * m.heads * out_stride) as f64,
        flight: 1024.0,
        group_bytes: s.smem() as f64,
        ..Load::default()
    };
    match s.path {
        Path::Grouped | Path::VerifyTc => load.trip.bf16_flops = qk_pv_ops,
        Path::Single | Path::Verify => load.trip.float = qk_pv_ops * 0.5,
    }
    Some(load)
}

fn merge_load(k: &DecodeMerge, _: usize) -> Option<Load> {
    let s = &k.0;
    let m = &s.m;
    let lists = m.rows.most().max(1) * m.heads;
    Some(Load {
        threads: lists * m.width,
        group: m.width,
        trips: s.splits as f64,
        reads: vec![(4 * lists * s.splits * (m.width + 2)) as f64],
        written: (4 * lists * m.width) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

/// Launch args of the sunk decode and prefill kernels.
pub(crate) fn sunk_args(
    m: &RaggedMeta,
    step: &Step,
    splits: Option<usize>,
    sink_mode: usize,
) -> Vec<Arg> {
    let (kmode, kparam, pshift, pmask) = kept_mode(m.kept, m.context).expect("checked kept");
    let mut args = m.buffer_args(step);
    args.extend([
        Arg::value(&m.scale),
        Arg::size(m.rows),
        Arg::size(m.keys),
        Arg::count(m.heads),
        Arg::count(m.kv_heads),
    ]);
    args.extend(splits.map(Arg::count));
    args.extend([
        Arg::count(m.window.0.min(u32::MAX as usize)),
        Arg::count(m.window.1.min(u32::MAX as usize)),
        Arg::count(sink_mode),
        Arg::count(m.rel_win),
        Arg::count(m.rel_mode as usize),
        Arg::count(kmode),
        Arg::count(kparam),
        Arg::count(pshift),
        Arg::count(pmask),
    ]);
    args
}

fn sunk_launches(k: &DecodeSunk, step: &Step) -> Vec<Launch> {
    let s = &k.0;
    let m = &s.m;
    let sink = if s.splits > 1 { 0 } else { m.sink_mode };
    let mut args = sunk_args(m, step, Some(s.splits), sink);
    if s.path == Path::VerifyTc {
        args.push(Arg::KeptHost(step.reads[1]));
        args.push(Arg::KeptHost(step.reads[2]));
    }
    let shape = Shape::Grid {
        across: s.row_groups(m.rows.most()) * m.kv_heads * s.splits,
        down: 1,
        threads: s.threads(),
    };
    vec![Launch { args, shape }]
}

fn merge_launches(k: &DecodeMerge, step: &Step) -> Vec<Launch> {
    let m = &k.0.m;
    let lists = m.rows.times(m.heads);
    let args = vec![
        step.read(0),
        step.read(1),
        step.out(),
        Arg::size(lists),
        Arg::count(m.heads),
        Arg::count(m.width),
        Arg::count(k.0.splits),
        Arg::count(m.sink_mode),
    ];
    let shape = Shape::Grid {
        across: lists.most(),
        down: 1,
        threads: m.width,
    };
    vec![Launch { args, shape }]
}

fn build_decode_drafts(
    tree: &Tree,
    m: RaggedMeta,
    reads: [T; 8],
    entry: &'static str,
    cuda: bool,
    path: Path,
) -> Vec<Draft> {
    let rows_n = m.rows.most();
    let mut spec = DecodeSpec {
        m,
        splits: 1,
        entry,
        cuda,
        path,
    };
    let rblocks = spec.row_groups(rows_n);
    let tc256 = cuda && path == Path::VerifyTc && m.width == 256;
    let fallback = || pick_splits(rblocks, m.kv_heads, m.seen(), cuda, tc256);
    spec.splits = if cuda {
        CudaTune::of(&tree.knobs).splits(fallback)
    } else {
        RocmTune::of(&tree.knobs).splits(fallback)
    };
    let splits = spec.splits;
    let lists = rows_n * m.heads;
    let out_len = lists * m.width;
    if splits == 1 {
        vec![Draft::new(DecodeSunk(spec), reads, out_len)]
    } else {
        let parts = lists * splits * (m.width + 2);
        let merge = [Read::Draft(0), Read::Node(reads[5])];
        vec![
            Draft::new(DecodeSunk(spec), reads, parts),
            Draft::new(DecodeMerge(spec), merge, out_len),
        ]
    }
}

fn uses_fast_gqa(m: &RaggedMeta) -> bool {
    let gqa = m.heads / m.kv_heads;
    m.rel_win == 0
        && m.sink_mode <= 1
        && m.width == 128
        && gqa >= 4
        && (gqa <= 16 || gqa.is_multiple_of(16))
}

fn check_decode_for(tree: &Tree, at: T, cuda: bool) -> Option<Result<Vec<Draft>, String>> {
    let (m, reads) = match parse_ragged(tree, at)? {
        Ok(ok) => ok,
        Err(e) => return Some(Err(e)),
    };
    let rows_n = m.rows.most();
    let max_rows = decode_row_cap(&m, cuda, false);
    if rows_n == 0 || rows_n >= max_rows {
        return Some(Err(format!("rows {rows_n} outside 1..{max_rows}")));
    }
    if cuda && uses_fast_gqa(&m) {
        return Some(Err("handled by fast_gqa_attend".into()));
    }
    let grp = grp_entry(&m).filter(|_| !cuda && rows_n > WARPS);
    let path = match (grp, rows_n > WARPS) {
        (Some(_), _) => Path::Grouped,
        (None, true) => Path::Verify,
        (None, false) => Path::Single,
    };
    let Some(entry) = grp.or_else(|| decode_entry(m.width, m.kv_form.name(), path == Path::Verify))
    else {
        return Some(Err(format!(
            "unsupported width {} or kv form {}",
            m.width,
            m.kv_form.name()
        )));
    };
    Some(Ok(build_decode_drafts(tree, m, reads, entry, cuda, path)))
}

fn check_decode_verify_tc(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let (m, reads) = match parse_ragged(tree, at)? {
        Ok(ok) => ok,
        Err(e) => return Some(Err(e)),
    };
    if tree.compute_at(at) != Compute::Bf16 {
        return Some(Err("requires bf16 compute".into()));
    }
    let rows_n = m.rows.most();
    let max_rows = decode_row_cap(&m, true, true);
    let min_rows = if m.width == 256 { 1 } else { 2 };
    if rows_n < min_rows || rows_n >= max_rows {
        return Some(Err(format!("rows {rows_n} outside {min_rows}..{max_rows}")));
    }
    if !tc_verify_ok(&m) {
        return Some(Err("requires D=128 or D=256 fp8 with gqa <= 32".into()));
    }
    if uses_fast_gqa(&m) {
        return Some(Err("handled by fast_gqa_attend".into()));
    }
    let entry = if m.width == 256 {
        "cuda_dec_verify_tc_256_fp8"
    } else {
        "cuda_dec_verify_tc_128_fp8_v2"
    };
    Some(Ok(build_decode_drafts(
        tree,
        m,
        reads,
        entry,
        true,
        Path::VerifyTc,
    )))
}

fn check_decode_cuda(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    check_decode_for(tree, at, true)
}

fn check_decode_rocm(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    check_decode_for(tree, at, false)
}

cuda_rule!("cuda_decode_sunk", check = check_decode_cuda);
cuda_rule!("cuda_decode_verify_tc", check = check_decode_verify_tc);
rocm_rule!("rocm_decode_sunk", check = check_decode_rocm);
