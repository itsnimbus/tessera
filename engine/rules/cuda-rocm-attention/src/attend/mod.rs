//! Tensor-Core MLA, GQA, and Lightning Indexer rules for CUDA.

#[cfg(test)]
mod attend_test;
mod group_index;
mod stage;
#[cfg(test)]
mod stage_test;
mod tune;

use stage::{StageHost, kept_context, kept_stride, page_shift};

use tessera_device::{Backend, cuda_rule, io_defs, needs};
use tessera_graph::{Act, DType, Op, Order, Select, Stage, View};
use tessera_lower::form::Load as Stored;
use tessera_lower::kept::Layout;
use tessera_lower::{
    Arg, ByBackend, Draft, Extent, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Term,
    Tree,
};

const COMMON: &str = include_str!("mla_common.cuh");
const KERNEL: &str = concat!(include_str!("mla.cu"), "\n", include_str!("indexer.cu"));
const KERNEL64: &str = include_str!("mla64.cu");
const MLA_WIDTH: usize = 576;
const MLA_LATENT: usize = 512;
const MLA64_SMEM: usize = 79_120;
const GQA_WIDTH: usize = 128;
const RING_SHIFT: usize = 32;
const MLA_FP8_V512_ENTRY: &str = "tessera_mla_attend_fp8_v512";
const MLA_I4_V512_ENTRY: &str = "tessera_mla_attend_int4_v512";
const MLA_I4_32_ENTRY: &str = "tessera_mla_attend_int4_32_v512";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum AttendKind {
    Mla,
    Mla64,
    Gqa,
}

impl AttendKind {
    fn is_mla(self) -> bool {
        matches!(self, Self::Mla | Self::Mla64)
    }

    fn width(self) -> usize {
        if self.is_mla() { MLA_WIDTH } else { GQA_WIDTH }
    }

    fn smem(self) -> usize {
        match self {
            Self::Mla => 47_104,
            Self::Mla64 => 0,
            Self::Gqa => 18_432,
        }
    }

    fn dynamic_smem(self) -> usize {
        if self == Self::Mla64 { MLA64_SMEM } else { 0 }
    }

    fn threads(self) -> usize {
        match self {
            Self::Mla => 256,
            Self::Mla64 => 512,
            Self::Gqa => 128,
        }
    }

    fn tile_keys(self) -> usize {
        if self.is_mla() { 32 } else { 16 }
    }

    fn names(self) -> (&'static str, &'static str, &'static str) {
        match self {
            Self::Mla => ("fast_mla_attend", "fast_mla_reduce", "tessera_mla_reduce"),
            Self::Mla64 => (
                "fast_mla_attend_64",
                "fast_mla_reduce",
                "tessera_mla_reduce",
            ),
            Self::Gqa => ("fast_gqa_attend", "fast_gqa_reduce", "tessera_gqa_reduce"),
        }
    }

    fn kv_entry(self, kv: &str, w: usize, sink: bool, fp8: bool) -> Option<&'static str> {
        match (self, kv, w, sink, fp8) {
            (Self::Mla, "fp8", MLA_LATENT, false, true) => Some(MLA_FP8_V512_ENTRY),
            (Self::Mla, "fp8", MLA_LATENT, _, _) => Some("tessera_mla_attend_512_fp8"),
            (Self::Mla, "bf16", MLA_LATENT, _, _) => Some("tessera_mla_attend_512_bf16"),
            (Self::Mla, "f32", MLA_LATENT, _, _) => Some("tessera_mla_attend_512_f32"),
            (Self::Mla, "int4", MLA_LATENT, _, _) => Some("tessera_mla_attend_512_int4"),
            (Self::Mla, "fp8", _, _, _) => Some("tessera_mla_attend_fp8"),
            (Self::Mla, "bf16", _, _, _) => Some("tessera_mla_attend_bf16"),
            (Self::Mla, "f32", _, _, _) => Some("tessera_mla_attend_f32"),
            (Self::Mla, "int4", _, _, _) => Some("tessera_mla_attend_int4"),
            (Self::Mla64, "fp8", MLA_LATENT, _, _) => Some("tessera_mla_attend_64_512_fp8"),
            (Self::Mla64, "bf16", MLA_LATENT, _, _) => Some("tessera_mla_attend_64_512_bf16"),
            (Self::Mla64, "f32", MLA_LATENT, _, _) => Some("tessera_mla_attend_64_512_f32"),
            (Self::Mla64, "int4", MLA_LATENT, _, _) => Some("tessera_mla_attend_64_512_int4"),
            (Self::Mla64, "fp8", _, _, _) => Some("tessera_mla_attend_64_fp8"),
            (Self::Mla64, "bf16", _, _, _) => Some("tessera_mla_attend_64_bf16"),
            (Self::Mla64, "f32", _, _, _) => Some("tessera_mla_attend_64_f32"),
            (Self::Mla64, "int4", _, _, _) => Some("tessera_mla_attend_64_int4"),
            (Self::Gqa, "fp8", _, _, _) => Some("tessera_gqa_attend_fp8"),
            (Self::Gqa, "bf16", _, _, _) => Some("tessera_gqa_attend_bf16"),
            (Self::Gqa, "f32", _, _, _) => Some("tessera_gqa_attend_f32"),
            _ => None,
        }
    }
}

pub(super) const LOCAL: &[(&str, &str)] = &[("mla_common.cuh", COMMON)];

tessera_device::device_module!(mla_source = Cuda("mla.cu", KERNEL, LOCAL));
tessera_device::device_module!(mla64_source = Cuda("mla64.cu", KERNEL64, LOCAL));

fn attend_entry(
    entry: &'static str,
    wide: bool,
    defs: impl IntoIterator<Item = (&'static str, usize)>,
) -> Source {
    let base = if wide { mla64_source() } else { mla_source() };
    let text = tessera_device::cuda_prefixed(base, defs);
    Source::Fixed {
        text: ByBackend::from_fn(|_| text),
        entry,
    }
}

pub(super) fn plain_io(form: &dyn Stored) -> bool {
    matches!(form.name(), "f32" | "bf16")
}

pub(super) fn io_match(bf16: bool, form: &dyn Stored) -> bool {
    form.name() == if bf16 { "bf16" } else { "f32" }
}

macro_rules! attend_knobs {
    ($rule:literal) => {
        tessera_lower::knob!($rule, "splits", 1, 32);
        tessera_lower::knob!($rule, "split_goal", 1, 2048);
        tessera_lower::knob!($rule, "split_cap", 1, 32);
        tessera_lower::knob!($rule, "min_blocks", 1, 16);
        tessera_lower::knob!($rule, "reduce_min_blocks", 1, 16);
    };
}
attend_knobs!("fast_mla_attend");
attend_knobs!("fast_mla_attend_64");
attend_knobs!("fast_gqa_attend");
tessera_lower::knob!("fast_gqa_attend", "reduce_threads", 32, 256);
tessera_lower::knob!("fast_mla_attend", "i4_v512_min_rows", 1, 128);
tessera_lower::knob!("fast_mla_attend", "i4_wide_min_heads", 32, 128);
tessera_lower::knob!("fast_indexer", "qt_small_rows", 1, 4096);
tessera_lower::knob!("fast_indexer", "qt_long_keys", 1024, 1048576);
tessera_lower::knob!("fast_indexer", "qt_short_tile", 32, 4096);
tessera_lower::knob!("fast_indexer", "qt_mid_tile", 32, 4096);
tessera_lower::knob!("fast_indexer", "qt_long_tile", 32, 4096);
tessera_lower::knob!("fast_mla_attend", "reduce_threads", 32, 1024);
tessera_lower::knob!("fast_mla_attend", "fp8_q", 0, 1);
tessera_lower::knob!("fast_mla_attend_64", "reduce_threads", 32, 1024);
tessera_lower::knob!("fast_indexer", "min_blocks", 1, 16);
tessera_lower::knob!("fast_indexer", "qt_min_rows", 1, 65536);
tessera_lower::knob!("fast_indexer", "qt_min_blocks", 1, 16);
tessera_lower::knob!("fast_indexer", "tile_keys", 16, 4096);
tessera_lower::knob!("fast_indexer", "small_rows", 1, 4096);
tessera_lower::knob!("fast_indexer", "small_tile_keys", 16, 4096);
tessera_lower::knob!("fast_indexer", "large_tile_keys", 16, 4096);
tessera_lower::knob!("fast_indexer", "qt_tile_keys", 32, 4096);
tessera_lower::knob!("fast_indexer", "fp8_q", 0, 1);

fn split_count(kind: AttendKind, groups: usize, get: impl Fn(&str) -> Option<usize>) -> usize {
    if let Some(n) = get("splits") {
        return n;
    }
    let cap = get("split_cap").unwrap_or(32);
    if let Some(goal) = get("split_goal") {
        return goal.div_ceil(groups.max(1)).next_power_of_two().min(cap);
    }
    let ends: &[usize] = match kind {
        AttendKind::Mla => &[8, 16, 64, 128],
        AttendKind::Mla64 => &[1, 2, 4, 8, 16],
        AttendKind::Gqa => &[16, 32, 64, 128],
    };
    (1usize << ends.iter().filter(|&&end| groups <= end).count()).min(cap)
}

fn attend_source(k: &SplitAttend) -> Source {
    let def = k.min_blocks.map(|v| {
        let name = match k.kind {
            AttendKind::Mla => "MLA_MIN_BLOCKS",
            AttendKind::Mla64 => "MLA64_MIN_BLOCKS",
            AttendKind::Gqa => "GQA_MIN_BLOCKS",
        };
        (name, v as usize)
    });
    attend_entry(
        k.entry,
        k.kind == AttendKind::Mla64,
        io_defs(def, k.x_bf16, k.y_bf16, false),
    )
}

/// Grouped-Q split-K MLA or GQA over KV.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.kind.names().0,
    sizes = [self.rows, self.heads, self.kv_heads, self.keys.most(), self.picks, self.splits],
    work = self.rows * self.heads * self.picks * self.kind.width(),
    accepts = attend_accepts,
    emits = attend_emits,
    needs = attend_needs(self),
    order = Order::PerConfig,
    source = attend_source(self),
    launches = attend_launches,
    load = attend_load, load_key = tessera_lower::load_key(((self.kind, self.rows, self.heads, self.kv_heads, self.out_width, self.keys), (self.context, self.kept.name(), self.picks, self.from_list, self.has_sinks), (self.scale.to_bits(), self.window, self.splits, self.min_blocks, self.kv_form.name(), self.entry, self.stage.is_some()))),
    unproven,
)]
struct SplitAttend {
    kind: AttendKind,
    rows: usize,
    heads: usize,
    kv_heads: usize,
    out_width: usize,
    keys: Extent,
    context: usize,
    kept: &'static dyn Layout,
    picks: usize,
    from_list: bool,
    has_sinks: bool,
    scale: f32,
    window: (usize, usize),
    splits: usize,
    min_blocks: Option<u32>,
    x_bf16: bool,
    y_bf16: bool,
    kv_form: &'static dyn Stored,
    entry: &'static str,
    stage: Option<(usize, usize)>,
}

impl SplitAttend {
    fn threads(&self) -> usize {
        if self.entry == MLA_I4_32_ENTRY {
            512
        } else {
            self.kind.threads()
        }
    }

    fn hgroups(&self) -> usize {
        match self.kind {
            AttendKind::Mla if self.entry == MLA_I4_32_ENTRY => self.heads / 32,
            AttendKind::Mla => self.heads / 16,
            AttendKind::Mla64 => self.heads / 64,
            AttendKind::Gqa => self.kv_heads * (self.heads / self.kv_heads).div_ceil(16),
        }
    }

    fn stride(&self) -> usize {
        self.out_width + 4
    }
}

fn attend_accepts(k: &SplitAttend, input: usize, form: &dyn Stored) -> bool {
    match (k.kind, input) {
        (_, 0) => io_match(k.x_bf16, form),
        (_, 5) => io_match(!k.has_sinks && k.x_bf16, form),
        (AttendKind::Mla | AttendKind::Mla64, 1) | (AttendKind::Gqa, 1 | 2) => {
            form.name() == k.kv_form.name()
        }
        (AttendKind::Mla | AttendKind::Mla64, 6) => matches!(form.name(), "f32" | "u32"),
        _ => form.name() == "u32",
    }
}

fn attend_emits(k: &SplitAttend, form: &dyn Stored) -> bool {
    io_match(k.y_bf16, form)
}

fn attend_needs(k: &SplitAttend) -> Needs {
    Needs {
        dynamic_shared: k.kind.dynamic_smem(),
        bf16_tile: true,
        mxfp8_tile: k.entry == MLA_I4_32_ENTRY,
        ..needs(Backend::Cuda, k.kind.smem(), k.threads())
    }
}

fn attend_load(k: &SplitAttend, _: usize) -> Option<Load> {
    let w = k.kind.width();
    let threads = k.threads();
    let groups = k.rows * k.hgroups() * k.splits;
    let seen = k.picks.min(k.keys.most()).max(1);
    let q_elem = if k.x_bf16 { 2 } else { 4 };
    let y_elem = if k.y_bf16 { 2 } else { 4 };
    let q_bytes = (q_elem * k.rows * k.heads * w) as f64;
    let kv_mul = match k.kind {
        AttendKind::Mla | AttendKind::Mla64 => k.hgroups(),
        AttendKind::Gqa => 2 * (k.heads / k.kv_heads).div_ceil(16),
    };
    let kv_bytes = (kv_mul * k.kv_form.bytes(k.rows * seen * k.kv_heads * w)) as f64;
    let out_stride = match k.splits {
        1 => k.out_width,
        s => s * k.stride(),
    };
    let out_bytes = (y_elem * k.rows * k.heads * out_stride) as f64;
    Some(Load {
        threads: groups * threads,
        group: threads,
        trips: seen.div_ceil(k.kind.tile_keys() * k.splits) as f64,
        reads: vec![kv_bytes, q_bytes],
        written: out_bytes,
        flight: 1024.0,
        ..Load::default()
    })
}

fn attend_launches(k: &SplitAttend, step: &Step) -> Vec<Launch> {
    let shape = Shape::Grid {
        across: k.splits,
        down: k.rows * k.hgroups(),
        threads: k.threads(),
    };
    let mut args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.read(3),
        step.read(4),
        step.read(5),
        step.out(),
        Arg::value(&k.scale),
        Arg::count(k.rows),
        Arg::size(k.keys),
        Arg::count(k.context),
        Arg::count(k.heads),
    ];
    if k.kind.is_mla() {
        args.push(Arg::count(k.picks));
        args.push(Arg::count(usize::from(k.from_list)));
    } else {
        args.push(Arg::count(k.kv_heads));
    }
    let page_shift = page_shift(k.kept);
    let table = step
        .kept_for(k.kept, k.kind == AttendKind::Gqa)
        .unwrap_or_else(|| step.read(3));
    args.extend([
        Arg::count(k.window.0),
        Arg::count(k.window.1),
        Arg::count(k.splits),
        table,
        Arg::count(page_shift),
        Arg::count(usize::from(k.has_sinks)),
    ]);
    if k.kind.is_mla() {
        args.push(Arg::KeptHost(step.reads[1]));
        let (buf, ids_off, kv_off) = match k.stage {
            Some((io, ko)) => (step.read(6), io, ko),
            None => (step.read(3), 0, 0),
        };
        args.extend([buf, Arg::count(ids_off), Arg::count(kv_off)]);
    } else {
        args.push(Arg::KeptHost(step.reads[1]));
        args.push(Arg::KeptHost(step.reads[2]));
    }
    vec![Launch { args, shape }]
}

/// Combines split-K MLA or GQA partials into final outputs.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.kind.names().1,
    sizes = [self.lists, self.splits, self.out_width],
    work = self.lists * self.splits * self.out_width,
    accepts = red_accepts,
    emits = red_emits,
    needs = red_needs(self),
    order = Order::PerConfig,
    source = reduce_source(self),
    launches = red_launches,
    load = red_load, load_key = tessera_lower::load_key((self.kind, self.lists, self.splits, self.out_width, self.threads, self.min_blocks)),
    unproven,
)]
struct SplitReduce {
    kind: AttendKind,
    lists: usize,
    splits: usize,
    out_width: usize,
    threads: usize,
    min_blocks: Option<u32>,
    y_bf16: bool,
}

fn reduce_source(r: &SplitReduce) -> Source {
    let mut defs = Vec::new();
    if let Some(mb) = r.min_blocks {
        let def = if r.kind.is_mla() {
            "MLA_REDUCE_MIN_BLOCKS"
        } else {
            "GQA_REDUCE_MIN_BLOCKS"
        };
        defs.push((def, mb as usize));
    }
    let mut entry = r.kind.names().2;
    let (width, key) = if r.kind.is_mla() {
        (160, "MLA_REDUCE_THREADS")
    } else {
        (128, "GQA_REDUCE_THREADS")
    };
    if r.threads != width {
        defs.push((key, r.threads));
        entry = tessera_lower::prefixed(&format!("t{}_", r.threads), entry);
    }
    if r.y_bf16 {
        entry = tessera_lower::prefixed("bf16_", entry);
    }
    attend_entry(entry, false, io_defs(defs, false, r.y_bf16, false))
}

fn red_accepts(_: &SplitReduce, _: usize, form: &dyn Stored) -> bool {
    form.name() == "f32"
}

fn red_emits(r: &SplitReduce, form: &dyn Stored) -> bool {
    io_match(r.y_bf16, form)
}

fn red_needs(r: &SplitReduce) -> Needs {
    let group_bytes = if r.kind.is_mla() { 4 * 32 * 3 + 4 } else { 0 };
    needs(Backend::Cuda, group_bytes, r.threads)
}

fn red_load(r: &SplitReduce, _: usize) -> Option<Load> {
    let blocks = if r.kind.is_mla() {
        r.lists
    } else {
        r.lists.div_ceil(r.threads / 32)
    };
    let y_elem = if r.y_bf16 { 2 } else { 4 };
    Some(Load {
        threads: blocks * r.threads,
        group: r.threads,
        trips: r.splits as f64,
        reads: vec![(4 * r.lists * r.splits * (r.out_width + 4)) as f64],
        written: (y_elem * r.lists * r.out_width) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn red_launches(r: &SplitReduce, step: &Step) -> Vec<Launch> {
    let across = if r.kind.is_mla() {
        r.lists
    } else {
        r.lists.div_ceil(r.threads / 32)
    };
    let shape = Shape::Grid {
        across,
        down: 1,
        threads: r.threads,
    };
    let mut args = vec![
        step.read(0),
        step.out(),
        Arg::count(r.lists),
        Arg::count(r.splits),
    ];
    if r.kind.is_mla() {
        args.push(Arg::count(r.out_width));
    }
    vec![Launch { args, shape }]
}

/// Declines the site with a reason when `cond` is false.
macro_rules! require {
    (f32 $tree:expr, $($what:literal $t:expr),+) => {
        $(
            let form = $tree.node($t).form.name();
            require!(form == "f32", "{} form {} (requires f32)", $what, form);
        )+
    };
    (io $tree:expr, $($what:literal $t:expr),+) => {
        $(
            let form = $tree.node($t).form;
            require!(plain_io(form), "{} form {} (requires f32 or bf16)", $what, form.name());
        )+
    };
    ($cond:expr, $($why:tt)+) => {
        if !$cond {
            return Some(Err(format!($($why)+)));
        }
    };
}

fn check(tree: &Tree, at: T, kind: AttendKind, fb: bool) -> Option<Result<Vec<Draft>, String>> {
    let outer = tree.node(at);
    let (attend_t, out_width) = if kind.is_mla()
        && let Term::Op(Op::View(View::Slice { axis: 2, start, .. })) = &outer.term
        && outer.shape.last() == Some(&MLA_LATENT)
        && start.value(&tree.g.dims, &|d| tree.size(d)) == Some(0)
        && !tree.root(outer.args[0])
        && matches!(tree.node(outer.args[0]).term, Term::Op(Op::Attend(_)))
    {
        (outer.args[0], MLA_LATENT)
    } else {
        (at, kind.width())
    };
    let node = tree.node(attend_t);
    let Term::Op(Op::Attend(a)) = &node.term else {
        return None;
    };
    let (q, k, v) = (node.args[0], node.args[1], node.args[2]);
    // MLA reads one latent cache as keys and values.
    let own = if kind.is_mla() { k == v } else { !a.picked };
    let (&[rows, heads, width], &[_, most, kv_heads, kw]) =
        (&tree.node(q).shape[..], &tree.node(k).shape[..])
    else {
        return None;
    };
    if !a.ragged || !own {
        return None;
    }
    require!(io tree, "output" at, "attend" attend_t, "query" q);
    let x_bf16 = tree.node(q).form.name() == "bf16";
    let y_bf16 = tree.node(at).form.name() == "bf16";
    let (kv_form, vf) = (tree.node(k).form, tree.node(v).form.name());
    let kv = kv_form.name();
    require!(vf == kv, "key form {kv} and value form {vf} differ");
    let rule = kind.names().0;
    let get = tune::reader(tree, rule, rows);
    let fp8_q = kind == AttendKind::Mla && get("fp8_q").unwrap_or(0) != 0;
    let i4_v512 = fp8_q
        && kv == "int4"
        && out_width == MLA_LATENT
        && !a.sinks
        && rows >= get("i4_v512_min_rows").unwrap_or(16);
    let i4_32 =
        i4_v512 && heads >= get("i4_wide_min_heads").unwrap_or(32) && heads.is_multiple_of(32);
    if fb && !i4_32 {
        return None;
    }
    let entry = if i4_32 && !fb {
        Some(MLA_I4_32_ENTRY)
    } else if i4_v512 {
        Some(MLA_I4_V512_ENTRY)
    } else {
        kind.kv_entry(kv, out_width, a.sinks, fp8_q)
    };
    require!(
        entry.is_some(),
        "kv form {kv} (supports fp8, bf16, f32, int4)"
    );
    let want = kind.width();
    let v_width = tree.node(v).shape.last() == Some(&want);
    require!(
        width == want && kw == want && v_width,
        "head width {width} (requires {want})"
    );
    require!(rows > 0, "rows={rows} (requires at least 1)");
    let groups = kv_heads > 0 && heads.is_multiple_of(kv_heads);
    require!(
        groups,
        "heads={heads} not a multiple of kv_heads={kv_heads}"
    );
    let [slots, positions] = [node.args[3], node.args[4]];
    if a.rel_bias {
        return None;
    }
    let sinks = match a.sinks_arg() {
        Some(si) => {
            let s = node.args[si];
            if tree.node(s).shape.len() > 1 {
                return None;
            }
            require!(f32 tree, "sinks" s);
            s
        }
        None => q,
    };
    let (reads, picks, hgroups) = if kind.is_mla() {
        require!(kv_heads == 1, "kv_heads={kv_heads} (requires 1)");
        let group_heads = match (kind, entry) {
            (AttendKind::Mla64, _) => 64,
            (_, Some(MLA_I4_32_ENTRY)) => 32,
            _ => 16,
        };
        let fits = heads >= group_heads && heads.is_multiple_of(group_heads);
        require!(fits, "heads={heads} (requires a multiple of {group_heads})");
        let (ids, picks) = match a.ids_arg() {
            Some(i) => {
                let ids = node.args[i];
                (ids, *tree.node(ids).shape.last()?)
            }
            None => (positions, most),
        };
        (
            [q, k, ids, slots, positions, sinks],
            picks,
            heads / group_heads,
        )
    } else {
        let gqa = heads / kv_heads;
        let fits = gqa >= 4 && (gqa <= 16 || gqa.is_multiple_of(16));
        require!(fits, "{gqa} heads per kv head (requires 4..=16 or n*16)");
        let hgroups = kv_heads * gqa.div_ceil(16);
        ([q, k, v, slots, positions, sinks], most, hgroups)
    };
    let cache = kept_context(tree, k, v, most);
    require!(
        cache.is_some(),
        "keys and values share no dense, ring, or paged cache"
    );
    let (context, kept) = cache?;
    let entry = entry?;
    let eff = hgroups << usize::from(entry == MLA_I4_32_ENTRY);
    let splits = split_count(kind, rows * eff, &get);
    let min_blocks = get("min_blocks").map(|v| v as u32);
    let reduce_min_blocks = get("reduce_min_blocks").map(|v| v as u32);
    let red_threads = match get("reduce_threads") {
        Some(t) => {
            require!(
                t.is_multiple_of(32),
                "reduce_threads={t} (requires a multiple of 32)"
            );
            t
        }
        None if kind.is_mla() => 160,
        None => 128,
    };
    let keys = tree.node(k).extents[1];
    let window = a.mask.window(most);
    let stage = (kind.is_mla() && a.picked)
        .then(|| {
            StageHost::plan(
                tree, rule, rows, keys, context, kept, picks, window, kv_form,
            )
        })
        .flatten();
    let attend = SplitAttend {
        kind,
        rows,
        heads,
        kv_heads,
        out_width,
        keys,
        context,
        kept,
        picks,
        from_list: a.picked,
        has_sinks: a.sinks,
        scale: a.scale,
        window,
        splits,
        min_blocks,
        x_bf16,
        y_bf16: splits == 1 && y_bf16,
        kv_form,
        entry,
        stage: stage.map(|(s, _)| (s.ids_off, s.kv_off)),
    };
    let mut drafts = Vec::with_capacity(3);
    let mut attend_reads: Vec<Read> = reads.into_iter().map(Read::Node).collect();
    if let Some((st, len)) = stage {
        drafts.push(Draft::new(
            st,
            [reads[1], reads[2], reads[3], reads[4]],
            len,
        ));
        attend_reads.push(Read::Draft(0));
    }
    let (lists, at_idx) = (rows * heads, drafts.len());
    if splits == 1 {
        drafts.push(Draft::new(attend, attend_reads, lists * out_width));
        return Some(Ok(drafts));
    }
    let reduce = SplitReduce {
        kind,
        lists,
        splits,
        out_width,
        threads: red_threads,
        min_blocks: reduce_min_blocks,
        y_bf16,
    };
    drafts.push(Draft::new(
        attend,
        attend_reads,
        lists * splits * attend.stride(),
    ));
    drafts.push(Draft::new(reduce, [Read::Draft(at_idx)], lists * out_width));
    Some(Ok(drafts))
}

fn check_mla(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    check(tree, at, AttendKind::Mla, false)
}
fn check_mla_fallback(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    check(tree, at, AttendKind::Mla, true)
}
fn check_mla64(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    check(tree, at, AttendKind::Mla64, false)
}
fn check_gqa(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    check(tree, at, AttendKind::Gqa, false)
}

cuda_rule!("fast_mla_attend", check = check_mla);
cuda_rule!("fast_mla_attend_fallback", check = check_mla_fallback);
cuda_rule!("fast_mla_attend_64", check = check_mla64);
cuda_rule!("fast_gqa_attend", check = check_gqa);

const IDX_SM_WORDS: usize = 4608;
const IDX_SMEM: usize = IDX_SM_WORDS * 8 + 128 * 4;
const IDX_QT_SMEM: usize = 3 * 64 * 128 + 32;
const IDX_MAX_HEADS: usize = 128;

fn idx_kv_entry(kv: &str, qt: bool, fp8_q: bool, heads: usize, dim: usize) -> Option<&'static str> {
    match (kv, qt, fp8_q) {
        ("fp8", false, true) if dim == 128 && heads <= 64 => Some("tessera_indexer_mx8"),
        ("fp8", false, _) => Some("tessera_indexer_fp8"),
        ("bf16", false, _) => Some("tessera_indexer_bf16"),
        ("f32", false, _) => Some("tessera_indexer_f32"),
        ("fp8", true, true) => Some("tessera_indexer_qt_mx8"),
        ("fp8", true, false) => Some("tessera_indexer_qt_fp8"),
        ("bf16", true, _) => Some("tessera_indexer_qt_bf16"),
        ("f32", true, _) => Some("tessera_indexer_qt_f32"),
        _ => None,
    }
}

/// Tensor-Core Lightning Indexer over dense, ring, or paged keys.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_indexer",
    sizes = [self.rows, self.out_keys, self.heads, self.dim],
    work = self.rows * self.out_keys * self.heads * self.dim,
    accepts = idx_accepts,
    emits = idx_emits,
    needs = idx_needs(self),
    order = Order::PerConfig,
    source = attend_entry(
        self.entry,
        false,
        io_defs(
            match self.qt {
                true => self.qt_min_blocks.map(|v| ("IDX_QT_MIN_BLOCKS", v as usize)),
                false => self.min_blocks.map(|v| ("IDX_MIN_BLOCKS", v as usize)),
            },
            self.x_bf16,
            self.y_bf16,
            self.o_bf16,
        ),
    ),
    launches = idx_launches,
    load = idx_load, load_key = tessera_lower::load_key(((self.rows, self.out_keys, self.keys, self.context, self.kept.name(), self.heads), (self.dim, self.masked, self.qt, self.tile_keys, self.min_blocks, self.qt_min_blocks), (self.k_form.name(), self.entry))),
    unproven,
)]
struct FastIndexer {
    rows: usize,
    out_keys: usize,
    keys: Extent,
    context: usize,
    kept: &'static dyn Layout,
    heads: usize,
    dim: usize,
    masked: bool,
    qt: bool,
    tile_keys: usize,
    min_blocks: Option<u32>,
    qt_min_blocks: Option<u32>,
    x_bf16: bool,
    y_bf16: bool,
    o_bf16: bool,
    k_form: &'static dyn Stored,
    entry: &'static str,
}

fn idx_accepts(k: &FastIndexer, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => io_match(k.x_bf16, form),
        1 => form.name() == k.k_form.name(),
        2 => io_match(k.o_bf16, form),
        _ => form.name() == "u32",
    }
}

fn idx_emits(k: &FastIndexer, form: &dyn Stored) -> bool {
    io_match(k.y_bf16, form)
}

fn idx_needs(k: &FastIndexer) -> Needs {
    Needs {
        bf16_tile: true,
        ..needs(
            Backend::Cuda,
            if k.qt { IDX_QT_SMEM } else { IDX_SMEM },
            if k.qt { 256 } else { 128 },
        )
    }
}

fn idx_load(k: &FastIndexer, _: usize) -> Option<Load> {
    let tk = k.tile_keys;
    let blocks_x = k.out_keys.div_ceil(tk);
    let blocks_y = if k.qt { k.rows.div_ceil(8) } else { k.rows };
    let group = if k.qt { 256 } else { 128 };
    let q_elem = if k.x_bf16 { 2 } else { 4 };
    let y_elem = if k.y_bf16 { 2 } else { 4 };
    let q_bytes = (q_elem * k.rows * k.heads * k.dim) as f64;
    let k_bytes = k.k_form.bytes(blocks_y * k.out_keys * k.dim) as f64;
    let out_bytes = (y_elem * k.rows * k.out_keys) as f64;
    Some(Load {
        threads: blocks_x * blocks_y * group,
        group,
        trips: tk.div_ceil(if k.qt { 32 } else { 64 }) as f64 * (k.heads / 16) as f64,
        reads: vec![k_bytes, q_bytes],
        written: out_bytes,
        flight: 1024.0,
        ..Load::default()
    })
}

fn idx_launches(k: &FastIndexer, step: &Step) -> Vec<Launch> {
    let tk = k.tile_keys;
    let shape = Shape::Grid {
        across: k.out_keys.div_ceil(tk),
        down: if k.qt { k.rows.div_ceil(8) } else { k.rows },
        threads: if k.qt { 256 } else { 128 },
    };
    let page_shift = page_shift(k.kept);
    let table = step.kept_for(k.kept, true).unwrap_or_else(|| step.read(3));
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.read(3),
        step.read(4),
        step.out(),
        Arg::count(k.rows),
        Arg::count(k.out_keys),
        Arg::size(k.keys),
        Arg::count(k.context),
        Arg::count(k.heads),
        Arg::count(k.dim),
        Arg::count(usize::from(k.masked)),
        Arg::count(tk),
        table,
        Arg::count(page_shift),
    ];
    vec![Launch { args, shape }]
}

/// Matches stepped ragged Lightning Indexer over keys.
fn check_indexer(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let node = tree.node(at);
    let (masked_pos, mut cur) = match &node.term {
        Term::Stage(Stage::Causal) => (Some(node.args[1]), node.args[0]),
        Term::Op(Op::Matmul) => (None, at),
        _ => return None,
    };
    if matches!(tree.node(cur).term, Term::Op(Op::View(View::Reshape(_)))) {
        cur = tree.node(cur).args[0];
    }
    let mm_node = tree.node(cur);
    if mm_node.term != Term::Op(Op::Matmul) {
        return None;
    }
    let (hits_perm, by_head) = (mm_node.args[0], mm_node.args[1]);
    let perm_node = tree.node(hits_perm);
    let Term::Op(Op::View(View::Permute(order))) = &perm_node.term else {
        return None;
    };
    if perm_node.shape.len() != 3 || order.as_slice() != [0, 2, 1] {
        return None;
    }
    let (rows, out_keys, heads) = (perm_node.shape[0], perm_node.shape[1], perm_node.shape[2]);
    let w_node = tree.node(by_head);
    if w_node.shape != [rows, 1, heads] || rows == 0 {
        return None;
    }
    let hits_relu = perm_node.args[0];
    if tree.node(hits_relu).term != Term::Stage(Stage::Act(Act::Relu)) {
        return None;
    }
    let hits_node = tree.node(tree.node(hits_relu).args[0]);
    if hits_node.term != Term::Op(Op::Matmul) {
        return None;
    }
    let (q, k_src) = (hits_node.args[0], hits_node.args[1]);
    let q_node = tree.node(q);
    let &[q_rows, q_heads, dim] = &q_node.shape[..] else {
        return None;
    };
    if q_rows != rows || q_heads != heads || tree.elements(at) != rows * out_keys {
        return None;
    }
    let gather = tree.node(k_src);
    if gather.term != Term::Op(Op::Select(Select::Gather)) {
        return None;
    }
    let (k_append, slots) = (gather.args[0], gather.args[1]);
    let k_node = tree.node(k_append);
    let Term::Op(Op::Append(ki)) = k_node.term else {
        return None;
    };
    let &[_, k_keys, k_dim] = &k_node.shape[..] else {
        return None;
    };
    let per_row = |t: T| tree.elements(t) == rows && tree.node(t).form.dtype() == DType::U32;
    if k_keys != out_keys || k_dim != dim || !per_row(slots) || !masked_pos.is_none_or(per_row) {
        return None;
    }
    let (_, raw_ctx) = tree.kept_rows(ki)?;
    require!(io tree, "output" at, "query" q, "head weight" by_head);
    let x_bf16 = tree.node(q).form.name() == "bf16";
    let y_bf16 = tree.node(at).form.name() == "bf16";
    let o_bf16 = tree.node(by_head).form.name() == "bf16";
    require!(!q_node.extents[0].runtime(), "query rows are runtime-sized");
    let fits = (16..=IDX_MAX_HEADS).contains(&heads) && heads.is_multiple_of(16);
    require!(fits, "heads={heads} (requires n*16, max {IDX_MAX_HEADS})");
    let fits = dim >= 16 && dim.is_multiple_of(16);
    require!(fits, "dim={dim} (requires a multiple of 16)");
    let fits = heads.max(64) * (dim / 2 + 2) <= IDX_SM_WORDS;
    require!(fits, "heads={heads}, dim={dim} exceed shared memory");
    let kf = k_node.form.name();
    let get = tune::reader(tree, "fast_indexer", rows);
    let qt_min_rows = get("qt_min_rows").unwrap_or(2);
    let qt = rows >= qt_min_rows && heads == 32 && dim == 128;
    let tile_keys = if let Some(v) = get("tile_keys") {
        v
    } else if qt {
        let default_qt = if rows <= get("qt_small_rows").unwrap_or(8) {
            get("qt_short_tile").unwrap_or(256)
        } else if out_keys > get("qt_long_keys").unwrap_or(32_768) {
            get("qt_long_tile").unwrap_or(2048)
        } else {
            get("qt_mid_tile").unwrap_or(1024)
        };
        get("qt_tile_keys").unwrap_or(default_qt)
    } else {
        let small = get("small_rows").unwrap_or(4);
        if rows <= small {
            get("small_tile_keys").unwrap_or(64)
        } else {
            get("large_tile_keys").unwrap_or(256)
        }
    };
    let align = if qt { 32 } else { 16 };
    require!(
        tile_keys >= align && tile_keys.is_multiple_of(align),
        "tile_keys={tile_keys} (requires a multiple of {align})"
    );
    let fp8_q = get("fp8_q").unwrap_or(1) != 0;
    let entry = idx_kv_entry(kf, qt, fp8_q, heads, dim);
    require!(entry.is_some(), "key form {kf} (supports fp8, bf16, f32)");
    let paged = kept_stride(tree.kept, raw_ctx);
    let layout = tree.kept.name();
    require!(
        paged.is_some(),
        "kv layout {layout} is neither dense, ring, nor paged"
    );
    let ((context, kept), entry) = (paged?, entry?);
    let keys = k_node.extents[1];
    let (masked, positions) = match masked_pos {
        Some(pos) => (true, pos),
        None => {
            require!(!keys.runtime(), "runtime key count needs a causal mask");
            (false, slots)
        }
    };
    let kernel = FastIndexer {
        rows,
        out_keys,
        keys,
        context,
        kept,
        heads,
        dim,
        masked,
        qt,
        tile_keys,
        min_blocks: get("min_blocks").map(|v| v as u32),
        qt_min_blocks: get("qt_min_blocks").map(|v| v as u32),
        x_bf16,
        y_bf16,
        o_bf16,
        k_form: k_node.form,
        entry,
    };
    let reads = [q, k_append, by_head, slots, positions];
    Some(Ok(vec![Draft::new(kernel, reads, rows * out_keys)]))
}

cuda_rule!("fast_indexer", check = check_indexer);
