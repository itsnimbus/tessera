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
const MAX_ROWS: usize = 16;
const REL_DIM: usize = 16;

knob!("rocm_decode_sunk", "splits", 1, 32);

pub fn rocm_decode_source() -> &'static str {
    static ROCM: OnceLock<&'static str> = OnceLock::new();
    ROCM.get_or_init(|| flatten_for(Backend::Rocm, "rocm_decode.kernel", KERNEL))
}

fn decode_entry(width: usize, kv_form: &str) -> Option<&'static str> {
    match (width, kv_form) {
        (64, "f32") => Some("rocm_dec_sunk_64_f32"),
        (64, "bf16") => Some("rocm_dec_sunk_64_bf16"),
        (128, "f32") => Some("rocm_dec_sunk_128_f32"),
        (128, "bf16") => Some("rocm_dec_sunk_128_bf16"),
        (256, "f32") => Some("rocm_dec_sunk_256_f32"),
        (256, "bf16") => Some("rocm_dec_sunk_256_bf16"),
        _ => None,
    }
}

fn kept_mode(layout: &'static dyn Layout, context: usize) -> Option<(usize, usize, usize, usize)> {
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

#[derive(Clone, Copy, Debug)]
struct DecodeSpec {
    rows: Extent,
    keys: Extent,
    context: usize,
    heads: usize,
    kv_heads: usize,
    width: usize,
    scale: f32,
    window: (usize, usize),
    sink_mode: usize,
    rel_win: usize,
    rel_mode: u32,
    splits: usize,
    kept: &'static dyn Layout,
    kv_form: &'static dyn Stored,
    entry: &'static str,
}

impl DecodeSpec {
    fn seen(&self) -> usize {
        let span = self
            .window
            .0
            .saturating_add(self.window.1)
            .saturating_add(1);
        self.keys.most().min(span).max(1)
    }

    fn smem(&self) -> usize {
        4 * (WARPS * self.width + 2 * WARPS)
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.0.splits == 1 { "rocm_decode_sunk" } else { "rocm_decode_split" },
    sizes = [self.0.rows.most(), self.0.keys.most(), self.0.heads, self.0.width, self.0.splits],
    work = self.0.rows.most() * self.0.heads * self.0.seen() * self.0.width,
    guess = GUESS * 0.5,
    accepts = sunk_accepts,
    emits = f32_only,
    needs = sunk_needs(&self.0),
    order = Order::PerConfig,
    source = Source::rocm(rocm_decode_source(), self.0.entry),
    launches = sunk_launches,
    load = sunk_load,
    load_key = load_key((
        self.0.rows,
        self.0.keys,
        self.0.heads,
        self.0.kv_heads,
        self.0.width,
        self.0.window,
        self.0.splits,
        self.0.kv_form.name(),
    )),
)]
struct RocmDecodeSunk(DecodeSpec);

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "rocm_decode_merge",
    sizes = [self.0.rows.most() * self.0.heads, self.0.width, self.0.splits],
    work = self.0.rows.most() * self.0.heads * self.0.width * self.0.splits,
    guess = GUESS * 0.5,
    accepts = merge_accepts,
    emits = f32_only,
    needs = merge_needs(&self.0),
    order = Order::PerConfig,
    source = Source::rocm(rocm_decode_source(), "rocm_dec_merge"),
    launches = merge_launches,
    load = merge_load,
    load_key = load_key((self.0.rows, self.0.heads, self.0.width, self.0.splits)),
)]
struct RocmDecodeMerge(DecodeSpec);

fn sunk_accepts(k: &RocmDecodeSunk, input: usize, form: &dyn Stored) -> bool {
    let s = &k.0;
    match input {
        0 => form.name() == F32_FORM.name(),
        1 | 2 => form.name() == s.kv_form.name(),
        3 | 4 => form.name() == "u32",
        5 => s.sink_mode == 0 || form.name() == F32_FORM.name(),
        6 => s.rel_win == 0 || form.name() == F32_FORM.name(),
        7 => match s.rel_mode {
            1 => form.name() == BF16_FORM.name(),
            2 => form.name() == F32_FORM.name(),
            _ => true,
        },
        _ => false,
    }
}

fn merge_accepts(k: &RocmDecodeMerge, input: usize, form: &dyn Stored) -> bool {
    match input {
        1 if k.0.sink_mode == 0 => true,
        _ => form.name() == F32_FORM.name(),
    }
}

fn sunk_needs(s: &DecodeSpec) -> Needs {
    Needs {
        lanes: 32,
        group_bytes: s.smem(),
        group_threads: THREADS,
        compiler: true,
        lacks: ROCM_LACKS,
        ..Needs::default()
    }
}

fn merge_needs(s: &DecodeSpec) -> Needs {
    Needs {
        lanes: 32,
        group_bytes: 0,
        group_threads: s.width,
        compiler: true,
        lacks: ROCM_LACKS,
        ..Needs::default()
    }
}

fn sunk_load(k: &RocmDecodeSunk, _: usize) -> Option<Load> {
    let s = &k.0;
    let rows = s.rows.most().max(1);
    let seen = s.seen();
    let groups = rows * s.kv_heads * s.splits;
    let q_bytes = (4 * rows * s.heads * s.width) as f64;
    let kv_bytes = (2 * s.kv_form.bytes(rows * seen * s.kv_heads * s.width)) as f64;
    let out_stride = if s.splits == 1 {
        s.width
    } else {
        s.splits * (s.width + 2)
    };
    Some(Load {
        threads: groups * THREADS,
        group: THREADS,
        trips: seen.div_ceil(WARPS * s.splits).max(1) as f64,
        reads: vec![kv_bytes, q_bytes],
        written: (4 * rows * s.heads * out_stride) as f64,
        flight: 1024.0,
        group_bytes: s.smem() as f64,
        ..Load::default()
    })
}

fn merge_load(k: &RocmDecodeMerge, _: usize) -> Option<Load> {
    let s = &k.0;
    let lists = s.rows.most().max(1) * s.heads;
    Some(Load {
        threads: lists * s.width,
        group: s.width,
        trips: s.splits as f64,
        reads: vec![(4 * lists * s.splits * (s.width + 2)) as f64],
        written: (4 * lists * s.width) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn sunk_launches(k: &RocmDecodeSunk, step: &Step) -> Vec<Launch> {
    let s = &k.0;
    let (kmode, kparam, pshift, pmask) = kept_mode(s.kept, s.context).expect("checked kept");
    let page_table = step
        .kept(s.kept)
        .into_iter()
        .next()
        .unwrap_or_else(|| step.read(3));
    let args = vec![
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
        Arg::value(&s.scale),
        Arg::size(s.rows),
        Arg::size(s.keys),
        Arg::count(s.heads),
        Arg::count(s.kv_heads),
        Arg::count(s.splits),
        Arg::count(s.window.0.min(u32::MAX as usize)),
        Arg::count(s.window.1.min(u32::MAX as usize)),
        Arg::count(if s.splits > 1 { 0 } else { s.sink_mode }),
        Arg::count(s.rel_win),
        Arg::count(s.rel_mode as usize),
        Arg::count(kmode),
        Arg::count(kparam),
        Arg::count(pshift),
        Arg::count(pmask),
    ];
    let shape = Shape::Grid {
        across: s.rows.most() * s.kv_heads * s.splits,
        down: 1,
        threads: THREADS,
    };
    vec![Launch { args, shape }]
}

fn merge_launches(k: &RocmDecodeMerge, step: &Step) -> Vec<Launch> {
    let s = &k.0;
    let lists = s.rows.times(s.heads);
    let args = vec![
        step.read(0),
        step.read(1),
        step.out(),
        Arg::size(lists),
        Arg::count(s.heads),
        Arg::count(s.width),
        Arg::count(s.splits),
        Arg::count(s.sink_mode),
    ];
    let shape = Shape::Grid {
        across: lists.most(),
        down: 1,
        threads: s.width,
    };
    vec![Launch { args, shape }]
}

/// Peels unshared `rel = r @ rel_proj` into decode attention.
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

fn check_decode(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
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
    if rows_n == 0 || rows_n >= MAX_ROWS {
        return Some(Err(format!("rows {rows_n} outside 1..{MAX_ROWS}")));
    }
    if kw != width || tree.node(v).shape.last() != Some(&width) {
        return Some(Err("mismatched q/k/v head width".into()));
    }
    if kv_heads == 0 || !heads.is_multiple_of(kv_heads) {
        return Some(Err("invalid gqa head counts".into()));
    }
    if tree.node(q).form.name() != "f32" || node.form.name() != "f32" {
        return Some(Err("rocm decode requires f32 q and output".into()));
    }
    let k_form = plain(tree.node(k).form);
    let v_form = plain(tree.node(v).form);
    if k_form.name() != v_form.name() {
        return Some(Err("mismatched k/v forms".into()));
    }
    let Some(entry) = decode_entry(width, k_form.name()) else {
        return Some(Err(format!(
            "unsupported width {width} or kv form {}",
            k_form.name()
        )));
    };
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
    let lists = rows_n * heads;
    let (rel_a, rel_b, rel_mode) = match peel_rel(tree, lists, rel_win, rel) {
        Some((ra, rb, mode)) => (ra, rb, mode),
        None => (rel, rel, 0),
    };

    let keys = tree.node(k).extents[1];
    let window = a.mask.window(most);
    let span = window.0.saturating_add(window.1).saturating_add(1);
    let seen = keys.most().min(span).max(1);
    let splits = tree
        .knobs
        .get("rocm_decode_sunk", "splits")
        .unwrap_or_else(|| pick_splits(rows_n, kv_heads, seen));

    let spec = DecodeSpec {
        rows: tree.node(q).extents[0],
        keys,
        context,
        heads,
        kv_heads,
        width,
        scale: a.scale,
        window,
        sink_mode,
        rel_win,
        rel_mode,
        splits,
        kept,
        kv_form: k_form,
        entry,
    };
    let reads = [q, k, v, slots, positions, sinks, rel_a, rel_b];
    let out_len = lists * width;
    if splits == 1 {
        Some(Ok(vec![Draft::new(RocmDecodeSunk(spec), reads, out_len)]))
    } else {
        let parts = lists * splits * (width + 2);
        let merge = [Read::Draft(0), Read::Node(sinks)];
        Some(Ok(vec![
            Draft::new(RocmDecodeSunk(spec), reads, parts),
            Draft::new(RocmDecodeMerge(spec), merge, out_len),
        ]))
    }
}

rocm_rule!("rocm_decode_sunk", check = check_decode);
