//! Native ROCm GQA-shared split-K decode attention with sinks and bias.

use std::sync::OnceLock;
use tessera_device::{Backend, ROCM_LACKS, f32_only, flatten_for, rocm_rule};
use tessera_graph::{Op, Order};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored, plain};
use tessera_lower::kept::{Dense, Layout};
use tessera_lower::{
    Arg, Draft, Extent, GUESS, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Term,
    Tree, knob, load_key, sites,
};

const KERNEL: &str = include_str!("rocm_decode.cu");
const WARPS: usize = 4;
const THREADS: usize = WARPS * 32;
const GRP_WARPS: usize = 2;
const GRP_THREADS: usize = GRP_WARPS * 32;
const GRP_BQ: usize = GRP_WARPS * 16;
const GRP_BK: usize = 32;
const GRP_BR: usize = 8;
const GRP_MIN_ROWS: usize = 5;
const MAX_ROWS: usize = 33;
const LONG_VERIFY_SEEN: usize = 512;
const REL_DIM: usize = 16;

knob!("rocm_decode_sunk", "splits", 1, 32);

pub fn rocm_decode_source() -> &'static str {
    static ROCM: OnceLock<&'static str> = OnceLock::new();
    ROCM.get_or_init(|| flatten_for(Backend::Rocm, "rocm_decode.kernel", KERNEL))
}

fn decode_entry(width: usize, kv_form: &str, grouped: bool) -> Option<&'static str> {
    match (grouped, width, kv_form) {
        (false, 64, "f32") => Some("rocm_dec_sunk_64_f32"),
        (false, 64, "bf16") => Some("rocm_dec_sunk_64_bf16"),
        (false, 64, "fp8") => Some("rocm_dec_sunk_64_fp8"),
        (false, 128, "f32") => Some("rocm_dec_sunk_128_f32"),
        (false, 128, "bf16") => Some("rocm_dec_sunk_128_bf16"),
        (false, 128, "fp8") => Some("rocm_dec_sunk_128_fp8"),
        (false, 256, "f32") => Some("rocm_dec_sunk_256_f32"),
        (false, 256, "bf16") => Some("rocm_dec_sunk_256_bf16"),
        (false, 256, "fp8") => Some("rocm_dec_sunk_256_fp8"),
        (true, 64, "f32") => Some("rocm_dec_grp_64_f32"),
        (true, 64, "bf16") => Some("rocm_dec_grp_64_bf16"),
        (true, 64, "fp8") => Some("rocm_dec_grp_64_fp8"),
        (true, 128, "f32") => Some("rocm_dec_grp_128_f32"),
        (true, 128, "bf16") => Some("rocm_dec_grp_128_bf16"),
        (true, 128, "fp8") => Some("rocm_dec_grp_128_fp8"),
        (true, 256, "f32") => Some("rocm_dec_grp_256_f32"),
        (true, 256, "bf16") => Some("rocm_dec_grp_256_bf16"),
        (true, 256, "fp8") => Some("rocm_dec_grp_256_fp8"),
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

fn pick_splits(rows: usize, kv_heads: usize, seen: usize) -> usize {
    if seen < 256 {
        return 1;
    }
    let goal = if seen >= 2048 { 128usize } else { 80usize };
    let cap = (seen / 64).clamp(1, 16);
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
        kv_form: k_form,
    };
    Some(Ok((meta, [q, k, v, slots, positions, sinks, rel_a, rel_b])))
}

#[derive(Clone, Copy, Debug)]
struct DecodeSpec {
    m: RaggedMeta,
    splits: usize,
    grouped: bool,
    entry: &'static str,
}

impl DecodeSpec {
    fn threads(&self) -> usize {
        if self.grouped { GRP_THREADS } else { THREADS }
    }

    fn smem(&self) -> usize {
        if self.grouped {
            let bk = if self.m.width >= 256 { 16 } else { GRP_BK };
            let q = GRP_BQ * (self.m.width + 8) * 2;
            let k_stage = bk * (self.m.width + 8) * 2;
            let v_stage = self.m.width * bk * 2;
            let rb_stage = GRP_WARPS * 16 * bk * 4;
            q + k_stage.max(v_stage).max(rb_stage)
        } else {
            4 * (WARPS * self.m.width + 2 * WARPS)
        }
    }

    fn row_units(&self) -> usize {
        let rows = self.m.rows.most().max(1);
        if self.grouped {
            rows.div_ceil(GRP_BR)
        } else {
            rows
        }
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.0.splits == 1 { "rocm_decode_sunk" } else { "rocm_decode_split" },
    sizes = [self.0.m.rows.most(), self.0.m.keys.most(), self.0.m.heads, self.0.m.width, self.0.splits],
    work = self.0.m.rows.most() * self.0.m.heads * self.0.m.seen() * self.0.m.width,
    guess = GUESS * 0.5,
    accepts = self.0.m.accepts(input, form),
    emits = f32_only,
    needs = sunk_needs(&self.0),
    order = Order::PerConfig,
    source = Source::rocm(rocm_decode_source(), self.0.entry),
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
    )),
)]
struct RocmDecodeSunk(DecodeSpec);

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "rocm_decode_merge",
    sizes = [self.0.m.rows.most() * self.0.m.heads, self.0.m.width, self.0.splits],
    work = self.0.m.rows.most() * self.0.m.heads * self.0.m.width * self.0.splits,
    guess = GUESS * 0.5,
    accepts = merge_accepts,
    emits = f32_only,
    needs = merge_needs(&self.0),
    order = Order::PerConfig,
    source = Source::rocm(rocm_decode_source(), "rocm_dec_merge"),
    launches = merge_launches,
    load = merge_load,
    load_key = load_key((self.0.m.rows, self.0.m.heads, self.0.m.width, self.0.splits)),
)]
struct RocmDecodeMerge(DecodeSpec);

fn merge_accepts(k: &RocmDecodeMerge, input: usize, form: &dyn Stored) -> bool {
    match input {
        1 if k.0.m.sink_mode == 0 => true,
        _ => form.name() == F32_FORM.name(),
    }
}

fn sunk_needs(s: &DecodeSpec) -> Needs {
    Needs {
        lanes: 32,
        group_bytes: s.smem(),
        group_threads: s.threads(),
        tile: s.grouped,
        compiler: true,
        lacks: ROCM_LACKS,
        ..Needs::default()
    }
}

fn merge_needs(s: &DecodeSpec) -> Needs {
    Needs {
        lanes: 32,
        group_bytes: 0,
        group_threads: s.m.width,
        compiler: true,
        lacks: ROCM_LACKS,
        ..Needs::default()
    }
}

fn sunk_load(k: &RocmDecodeSunk, _: usize) -> Option<Load> {
    let s = &k.0;
    let m = &s.m;
    let rows = m.rows.most().max(1);
    let units = s.row_units();
    let seen = m.seen();
    let groups = units * m.kv_heads * s.splits;
    let group_threads = s.threads();
    let trip_div = if s.grouped { GRP_BK } else { WARPS };
    let q_bytes = (4 * rows * m.heads * m.width) as f64;
    let kv_bytes = (2 * m.kv_form.bytes(units * seen * m.kv_heads * m.width)) as f64;
    let out_stride = if s.splits == 1 {
        m.width
    } else {
        s.splits * (m.width + 2)
    };
    Some(Load {
        threads: groups * group_threads,
        group: group_threads,
        trips: seen.div_ceil(trip_div * s.splits).max(1) as f64,
        reads: vec![kv_bytes, q_bytes],
        written: (4 * rows * m.heads * out_stride) as f64,
        flight: 1024.0,
        group_bytes: s.smem() as f64,
        ..Load::default()
    })
}

fn merge_load(k: &RocmDecodeMerge, _: usize) -> Option<Load> {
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

fn sunk_launches(k: &RocmDecodeSunk, step: &Step) -> Vec<Launch> {
    let s = &k.0;
    let m = &s.m;
    let (kmode, kparam, pshift, pmask) = kept_mode(m.kept, m.context).expect("checked kept");
    let mut args = m.buffer_args(step);
    args.extend([
        Arg::value(&m.scale),
        Arg::size(m.rows),
        Arg::size(m.keys),
        Arg::count(m.heads),
        Arg::count(m.kv_heads),
        Arg::count(s.splits),
        Arg::count(m.window.0.min(u32::MAX as usize)),
        Arg::count(m.window.1.min(u32::MAX as usize)),
        Arg::count(if s.splits > 1 { 0 } else { m.sink_mode }),
        Arg::count(m.rel_win),
        Arg::count(m.rel_mode as usize),
        Arg::count(kmode),
        Arg::count(kparam),
        Arg::count(pshift),
        Arg::count(pmask),
    ]);
    let shape = Shape::Grid {
        across: s.row_units() * m.kv_heads * s.splits,
        down: 1,
        threads: s.threads(),
    };
    vec![Launch { args, shape }]
}

fn merge_launches(k: &RocmDecodeMerge, step: &Step) -> Vec<Launch> {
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

fn check_decode(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let (m, reads) = match parse_ragged(tree, at)? {
        Ok(ok) => ok,
        Err(e) => return Some(Err(e)),
    };
    let rows_n = m.rows.most();
    if rows_n == 0
        || rows_n >= MAX_ROWS
        || (rows_n >= 16 && (m.width > 256 || m.seen() <= LONG_VERIFY_SEEN))
    {
        return Some(Err(format!("rows {rows_n} outside decode range")));
    }
    let grouped = rows_n >= GRP_MIN_ROWS && m.width <= 256;
    let Some(entry) = decode_entry(m.width, m.kv_form.name(), grouped) else {
        return Some(Err(format!(
            "unsupported width {} or kv form {}",
            m.width,
            m.kv_form.name()
        )));
    };
    let units = if grouped {
        rows_n.div_ceil(GRP_BR)
    } else {
        rows_n
    };
    let splits = tree
        .knobs
        .get("rocm_decode_sunk", "splits")
        .unwrap_or_else(|| pick_splits(units, m.kv_heads, m.seen()));
    let spec = DecodeSpec {
        m,
        splits,
        grouped,
        entry,
    };
    let lists = rows_n * m.heads;
    let out_len = lists * m.width;
    if splits == 1 {
        Some(Ok(vec![Draft::new(RocmDecodeSunk(spec), reads, out_len)]))
    } else {
        let parts = lists * splits * (m.width + 2);
        let merge = [Read::Draft(0), Read::Node(reads[5])];
        Some(Ok(vec![
            Draft::new(RocmDecodeSunk(spec), reads, parts),
            Draft::new(RocmDecodeMerge(spec), merge, out_len),
        ]))
    }
}

rocm_rule!("rocm_decode_sunk", check = check_decode);
