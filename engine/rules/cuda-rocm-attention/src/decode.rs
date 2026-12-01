//! GQA-shared split-K decode attention with sinks and bias.

use tessera_device::{Backend, cuda_rule, f32_only, needs, rocm_rule};
use tessera_graph::{Op, Order};
use tessera_lower::Knobs;
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored, plain};
use tessera_lower::kept::{Dense, Layout};
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Compute, Draft, Extent, GUESS, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T,
    Term, Tree, knob, load_key, sites,
};

const KERNEL: &str = include_str!("decode.cu");
const WARPS: usize = 4;
const THREADS: usize = WARPS * 32;
const DEFAULT_SPLIT_MIN_KV: usize = 256;
const MAX_ROWS: usize = 16;
const REL_DIM: usize = 16;
const GRP_THREADS: usize = 64;
const GRP_BQ: usize = 32;
const GRP_BR: usize = 8;
const GRP_MAX_ROWS: usize = 33;
const LONG_VERIFY_SEEN: usize = 512;
const TC_BK: usize = 32;
const TC_VERIFY_SMEM: usize = 24_704;

fn tc_verify_ok(m: &RaggedMeta) -> bool {
    m.width == 128 && m.kv_form.name() == "fp8" && m.heads / m.kv_heads <= 32
}

fn tc_row_step(gqa: usize) -> usize {
    (32 / gqa.next_power_of_two()).clamp(1, 8)
}

/// Key rows per ROCm WMMA tile at head `width`.
pub(crate) fn rocm_bk(width: usize) -> usize {
    if width >= 256 { 16 } else { 32 }
}

/// First row count that leaves decode for ragged prefill.
pub(crate) fn decode_row_cap(m: &RaggedMeta, cuda: bool, bf16: bool) -> usize {
    match (cuda, bf16 && tc_verify_ok(m)) {
        (true, true) => m.caps.cuda_verify,
        (true, false) => m.caps.cuda,
        (false, _) => m.caps.rocm,
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct RowCaps {
    cuda: usize,
    cuda_verify: usize,
    rocm: usize,
}

fn row_caps(m: &RaggedMeta, knobs: &Knobs, target: &Target) -> RowCaps {
    let read = |rule, name, default| knobs.at(rule, name, target).unwrap_or(default);
    let cap = |rule, verify| {
        if verify && m.seen() > read(rule, "long_verify_seen", LONG_VERIFY_SEEN) {
            read(rule, "verify_row_cap", GRP_MAX_ROWS)
        } else {
            read(rule, "row_cap", MAX_ROWS)
        }
    };
    let cuda = "cuda_decode_sunk";
    let short =
        (m.keys.most() <= read(cuda, "short_keys", 4096)).then(|| read(cuda, "short_row_cap", 65));
    RowCaps {
        cuda: short.unwrap_or_else(|| cap(cuda, false)),
        cuda_verify: short.unwrap_or_else(|| cap(cuda, true)),
        rocm: cap("rocm_decode_sunk", grp_entry(m).is_some()),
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

macro_rules! decode_knobs {
    ($rule:literal) => {
        knob!($rule, "splits", 1, 32);
        knob!($rule, "split_min_kv", 64, 65536);
        knob!($rule, "split_long_seen", 256, 1048576);
        knob!($rule, "split_goal", 1, 1024);
        knob!($rule, "split_goal_long", 1, 1024);
        knob!($rule, "split_keys", 16, 4096);
        knob!($rule, "row_cap", 2, 256);
        knob!($rule, "verify_row_cap", 2, 256);
        knob!($rule, "long_verify_seen", 64, 1048576);
    };
}
decode_knobs!("cuda_decode_sunk");
decode_knobs!("rocm_decode_sunk");
knob!("cuda_decode_sunk", "short_keys", 256, 1048576);
knob!("cuda_decode_sunk", "short_row_cap", 2, 256);
knob!("cuda_decode_sunk", "min_blocks", 1, 16);
knob!("cuda_decode_sunk", "warps", 1, 16);
knob!("cuda_decode_sunk", "merge_min_blocks", 1, 16);

tessera_device::device_module!(
    pub cuda_decode_source,
    pub(crate) cuda_decode_source_with = Cuda("decode.kernel", KERNEL, crate::LOCAL)
);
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

fn pick_splits(
    rows: usize,
    kv_heads: usize,
    seen: usize,
    cuda: bool,
    get: impl Fn(&str) -> Option<usize>,
) -> usize {
    if seen < get("split_min_kv").unwrap_or(DEFAULT_SPLIT_MIN_KV) {
        return 1;
    }
    let goal = if seen >= get("split_long_seen").unwrap_or(2048) {
        get("split_goal_long").unwrap_or(if cuda { 192 } else { 128 })
    } else {
        get("split_goal").unwrap_or(if cuda { 128 } else { 80 })
    };
    let cap = (seen / get("split_keys").unwrap_or(64)).clamp(1, if cuda { 32 } else { 16 });
    goal.div_ceil((rows * kv_heads).max(1)).clamp(1, cap)
}

/// Shared ragged attention metadata for ROCm decode and prefill.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RaggedMeta {
    caps: RowCaps,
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
    pub kv_form: &'static dyn Stored,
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
            0 => form.name() == F32_FORM.name(),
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
            .kept(self.kept)
            .into_iter()
            .next()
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

/// Parses a ragged unpicked `Op::Attend` node for ROCm rules.
pub(crate) fn parse_ragged(tree: &Tree, at: T) -> Option<Result<(RaggedMeta, [T; 8]), String>> {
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
    if tree.node(q).form.name() != "f32" || node.form.name() != "f32" {
        return Some(Err("rocm attention requires f32 q and output".into()));
    }
    let k_form = plain(tree.node(k).form);
    let v_form = plain(tree.node(v).form);
    if k_form.name() != v_form.name() {
        return Some(Err("mismatched k/v forms".into()));
    }
    let (kept, context): (&'static dyn Layout, usize) =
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
                (layout, ctx)
            }
            (Term::Op(Op::Append(_)), _) | (_, Term::Op(Op::Append(_))) => {
                return Some(Err("mixed kept and plain k/v".into()));
            }
            _ => (&Dense, most),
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
    let mut meta = RaggedMeta {
        caps: RowCaps::default(),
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
        kv_form: k_form,
    };
    meta.caps = row_caps(
        &meta,
        &tree.knobs,
        &Target {
            rows: rows_n as u64,
            chip: &tree.chip,
        },
    );
    Some(Ok((meta, [q, k, v, slots, positions, sinks, rel_a, rel_b])))
}

#[derive(Clone, Copy, Debug)]
struct DecodeSpec {
    m: RaggedMeta,
    splits: usize,
    warps: usize,
    min_blocks: Option<u8>,
    merge_min_blocks: Option<u8>,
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
            Path::VerifyTc => rows.div_ceil(tc_row_step(self.m.heads / self.m.kv_heads)),
        }
    }

    fn threads(&self) -> usize {
        match self.path {
            Path::Single => self.warps * 32,
            Path::Grouped => GRP_THREADS,
            Path::Verify | Path::VerifyTc => THREADS,
        }
    }

    fn smem(&self) -> usize {
        let w = self.m.width;
        match self.path {
            Path::Single => 4 * (self.warps * w + 2 * self.warps),
            Path::Verify => 4 * (2 * WARPS * w + 2 * WARPS),
            Path::Grouped => {
                let bk = rocm_bk(w);
                let stage = (2 * bk * (w + 8)).max(2 * w * bk).max(2 * 16 * bk * 4);
                2 * GRP_BQ * (w + 8) + stage
            }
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

    fn sunk_key(&self) -> u64 {
        let base = load_key((
            self.m.rows,
            self.m.keys,
            self.m.heads,
            self.m.kv_heads,
            self.m.width,
            self.m.window,
            self.splits,
            self.m.kv_form.name(),
            self.cuda,
            self.path,
        ));
        if self.warps == WARPS {
            base
        } else {
            load_key((base, self.warps))
        }
    }

    fn sunk_source(&self) -> Source {
        if !self.cuda {
            return Source::rocm(rocm_decode_source(), self.entry);
        }
        let mut defs = Vec::new();
        if self.warps != WARPS {
            defs.push(("DEC_SUNK_WARPS", self.warps));
        }
        if let Some(mb) = self.min_blocks {
            let def = if self.path == Path::Verify {
                "DEC_VERIFY_MIN_BLOCKS"
            } else {
                "DEC_MIN_BLOCKS"
            };
            defs.push((def, mb as usize));
        }
        cuda_decode_source_with(self.entry, defs)
    }

    fn merge_source(&self) -> Source {
        if !self.cuda {
            return Source::rocm(rocm_decode_source(), "rocm_dec_merge");
        }
        let mut defs = Vec::new();
        if let Some(mmb) = self.merge_min_blocks {
            defs.push(("DEC_MERGE_MIN_BLOCKS", mmb as usize));
        }
        cuda_decode_source_with("rocm_dec_merge", defs)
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
    source = self.0.sunk_source(),
    launches = sunk_launches,
    load = sunk_load,
    load_key = self.0.sunk_key(),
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
    source = self.0.merge_source(),
    launches = merge_launches,
    load = merge_load,
    load_key = load_key((
        self.0.m.rows,
        self.0.m.heads,
        self.0.m.width,
        self.0.splits,
        self.0.cuda,
    )),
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
        Path::Single => s.warps,
        Path::Verify => WARPS,
    };
    let q_bytes = (4 * rows * m.heads * m.width) as f64;
    let kv_bytes = (2 * m.kv_form.bytes(rblocks * seen * m.kv_heads * m.width)) as f64;
    let out_stride = if s.splits == 1 {
        m.width
    } else {
        s.splits * (m.width + 2)
    };
    let gqa = m.heads / m.kv_heads;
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
    let args = sunk_args(m, step, Some(s.splits), sink);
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
    rule: &str,
    m: RaggedMeta,
    reads: [T; 8],
    entry: &'static str,
    cuda: bool,
    path: Path,
) -> Vec<Draft> {
    let rows_n = m.rows.most();
    let target = Target {
        rows: rows_n as u64,
        chip: &tree.chip,
    };
    let get = |name: &str| tree.knobs.at(rule, name, &target);
    let warps = if cuda && path == Path::Single {
        get("warps").unwrap_or(WARPS)
    } else {
        WARPS
    };
    let min_blocks = match (cuda, path) {
        (true, Path::Single) => {
            // Reserve the stock register budget: at most 16 resident warps.
            let cap = 16 / warps;
            get("min_blocks")
                .map(|blocks| blocks.min(cap))
                .or_else(|| (warps != WARPS).then_some(cap))
        }
        (true, Path::Verify) => get("min_blocks").map(|mb| mb.min(4)),
        _ => None,
    }
    .map(|n| n as u8);
    let merge_min_blocks = get("merge_min_blocks").map(|n| n as u8);
    let entry = if warps == WARPS {
        entry
    } else {
        tessera_lower::prefixed(&format!("w{warps}_"), entry)
    };
    let mut spec = DecodeSpec {
        m,
        splits: 1,
        warps,
        min_blocks,
        merge_min_blocks,
        entry,
        cuda,
        path,
    };
    let rblocks = spec.row_groups(rows_n);
    spec.splits =
        get("splits").unwrap_or_else(|| pick_splits(rblocks, m.kv_heads, m.seen(), cuda, get));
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

fn handled_by_fast_gqa(m: &RaggedMeta) -> bool {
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
    if cuda && handled_by_fast_gqa(&m) {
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
    let rule = if cuda {
        "cuda_decode_sunk"
    } else {
        "rocm_decode_sunk"
    };
    Some(Ok(build_decode_drafts(
        tree, rule, m, reads, entry, cuda, path,
    )))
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
    if rows_n <= 1 || rows_n >= max_rows {
        return Some(Err(format!("rows {rows_n} outside 2..{max_rows}")));
    }
    if !tc_verify_ok(&m) {
        return Some(Err("requires D=128 fp8 with gqa <= 32".into()));
    }
    if handled_by_fast_gqa(&m) {
        return Some(Err("handled by fast_gqa_attend".into()));
    }
    Some(Ok(build_decode_drafts(
        tree,
        "cuda_decode_sunk",
        m,
        reads,
        "cuda_dec_verify_tc_128_fp8",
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
