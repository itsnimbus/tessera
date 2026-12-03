//! Fused CUDA decode 2-projection ReLU^2 rotated trellis MoE.

mod prefill;

use crate::moe::{BLOCK, THREADS, prefill_min_rows};
use crate::moe_decode::MoeGroup;
use crate::{cuda_rule, dtr_needs, f32_only, find_matmul, is_k2_form, max_tiles, meta_len};
use tessera_graph::{Act, Order, Stage};
use tessera_linear::io::x_accepts;
use tessera_lower::form::Load as Stored;
use tessera_lower::sites::Coded;
use tessera_lower::{
    Arg, Compute, Draft, Kernel, Launch, Load, Read, Shape, Source, Step, T, Term, Tree,
};
use tessera_mem::trellis::{parse_form_half, parse_mix_form};

const MOE_RELU2: &str = include_str!("decode.cu");
const DEC_BM: usize = 8;

const DEC_UP_K2_SMEM_12K: usize = (1024 + 2 * 1024) * 4;
const DEC_UP_K2_SMEM: usize = (2048 + 2 * 1024) * 4;
const DEC_UP_K3_SMEM: usize = (1024 + 2 * 1536) * 4 + 48;
const DEC_UP_GEN_SMEM: usize = (1024 + 2 * 2048) * 4 + 48;
const DEC_DN_K2_SMEM: usize = (2 * 1024 + 1024) * 4;
const DEC_DN2_K2_SMEM: usize = (2 * 1024 + 2048) * 4;
const DEC_DN_K3_SMEM: usize = (2 * 1536 + 2 * 512) * 4 + 32;
const DEC_DN_GEN_SMEM: usize = (2 * 2048 + 2 * 512) * 4 + 32;

pub(crate) const R2_GROUPED: u32 = 1 << 0;
pub(crate) const R2_X_BF16: u32 = 1 << 1;
pub(crate) const R2_HAS_SIGNS_IN: u32 = 1 << 2;
pub(crate) const R2_SIGNS_IN_BF16: u32 = 1 << 3;
pub(crate) const R2_X_ROUND_BF16: u32 = 1 << 4;
pub(crate) const R2_UP_Y_BF16: u32 = 1 << 5;
pub(crate) const R2_RELU_BF16: u32 = 1 << 6;
pub(crate) const R2_INNER_BF16: u32 = 1 << 7;
pub(crate) const R2_BM4: u32 = 1 << 8;

pub(crate) const R2_HAS_SIGNS_OUT: u32 = 1 << 1;
pub(crate) const R2_SIGNS_OUT_BF16: u32 = 1 << 2;
pub(crate) const R2_OUT_BF16: u32 = 1 << 3;

tessera_device::device_module!(
    pub(crate) moe_relu2_source,
    pub(crate) moe_relu2_source_with = Cuda("moe_relu2.kernel", MOE_RELU2)
);

tessera_lower::knob_table! {
    kernel "picked_trellis_relu2_decode" as DecodeRelu2Tune;
    max_rows = 8, knob 1..=32;
    group_min_rows = 2, knob 2..=33;
    dual_ob_min_rows = 4, knob 1..=33;
    up_split_k = 0, knob 0..=8;
    dual_up, knob 0..=1, unset;
}

pub(crate) fn decode_max_rows(tree: &Tree) -> usize {
    DecodeRelu2Tune::of(&tree.knobs).max_rows()
}

fn parse_trellis(site: &Coded) -> Option<(u32, u32)> {
    let name = site.form.name();
    parse_form_half(name)
        .or_else(|| parse_mix_form(name).map(|b| (0, b)))
        .or_else(|| (name == "trellis_mix_pmul1x_f16").then_some((0, 3)))
}

fn coded_compute(tree: &Tree, at: T, skip: Option<T>) -> Option<Compute> {
    find_matmul(tree, at, skip, 12).map(|mm| tree.compute_at(mm))
}

fn active_slot_count(tree: &Tree, weight: T, count: usize, max_slots: usize) -> usize {
    tree.share(weight)
        .map(|share| {
            let whole = if share.axis == 0 {
                share.whole
            } else {
                share.outer_axis.map_or(count, |[_, _, w]| w)
            };
            if whole > count {
                (max_slots * count).div_ceil(whole)
            } else {
                max_slots
            }
        })
        .unwrap_or(max_slots)
}

fn split_k_choices(
    hidden: usize,
    chunks: usize,
    active_slots: usize,
    grouped: bool,
    knob_sk: usize,
) -> Vec<usize> {
    let blk_per = hidden / BLOCK;
    if blk_per <= 1 {
        return vec![1];
    }
    if knob_sk > 0 {
        return vec![knob_sk.min(blk_per)];
    }
    if grouped {
        return vec![1];
    }
    let active_base = chunks * active_slots;
    let mut ways = vec![1usize];
    for sk in [2usize, 3, 4, 6, 8] {
        if sk <= blk_per && active_base * sk <= 1024 {
            ways.push(sk);
        }
    }
    ways
}

fn btab_words(grouped: bool, bm: usize) -> usize {
    if !grouped {
        64
    } else if bm == 4 {
        256
    } else {
        512
    }
}

fn dec_source(entry: &'static str, kind: usize, k2_gen: bool) -> Source {
    let mut defs = vec![("R2_ONLY_KIND", kind)];
    if k2_gen {
        defs.push(("R2_ONLY_K2_GEN", 1));
    }
    moe_relu2_source_with(entry, defs)
}

fn apply_r2_trip(factor: f64, load: &mut Load) {
    load.trip.fresh = 1.0;
    load.trip.shared = factor * 2.0;
    load.trip.held = 64.0;
}

fn resolve_signs_in(
    tree: &Tree,
    x_t: T,
    hidden: usize,
    fallback_bf16: bool,
) -> (T, bool, Option<(T, bool)>) {
    let node = tree.node(x_t);
    if !tree.root(x_t)
        && node.term == Term::Stage(Stage::Mul)
        && let &[a, b] = node.args.as_slice()
    {
        let elems = tree.elements(x_t);
        for (src, vec) in [(a, b), (b, a)] {
            let (vn, sn) = (tree.node(vec), tree.node(src));
            let ok = tree.leaf(vec)
                && vn.shape == [hidden]
                && tree.elements(src) == elems
                && matches!(vn.form.name(), "f32" | "bf16")
                && matches!(sn.form.name(), "f32" | "bf16");
            if ok {
                return (
                    src,
                    sn.form.name() == "bf16",
                    Some((vec, vn.form.name() == "bf16")),
                );
            }
        }
    }
    (x_t, fallback_bf16, None)
}

pub(crate) struct Relu2Chain {
    pub(crate) x_rows: usize,
    pub(crate) total_rows: usize,
    pub(crate) down: Coded,
    pub(crate) down_reads: Vec<T>,
    pub(crate) dk2: u32,
    pub(crate) dbook: u32,
    pub(crate) up: Coded,
    pub(crate) up_reads: Vec<T>,
    pub(crate) uk2: u32,
    pub(crate) ubook: u32,
    pub(crate) x_in: T,
    pub(crate) x_bf16: bool,
    pub(crate) signs_in: Option<(T, bool)>,
    pub(crate) relu_bf16: bool,
    pub(crate) mx8_ok: bool,
    pub(crate) pre_min: usize,
}

pub(crate) fn match_relu2_chain(tree: &Tree, at: T) -> Option<Relu2Chain> {
    let (down, down_reads) = Coded::find_capped(tree, at, BLOCK)?;
    let (dk2, dbook) = parse_trellis(&down)?;
    if !down.turned || !matches!(down.post, 0 | 1) || down.repeat != 1 {
        return None;
    }
    let inner_t = down_reads[0];
    if tree.root(inner_t) {
        return None;
    }
    let inner_n = tree.node(inner_t);
    if inner_n.term != Term::Stage(Stage::Mul) {
        return None;
    }
    let &[r0, r1] = inner_n.args.as_slice() else {
        return None;
    };
    if r0 != r1 {
        return None;
    }
    // `tree.absorbs` verifies no outside reader references `r0`.
    let r_node = tree.node(r0);
    if r_node.term != Term::Stage(Stage::Act(Act::Relu)) {
        return None;
    }
    let &[up_t] = r_node.args.as_slice() else {
        return None;
    };
    if tree.root(up_t) {
        return None;
    }
    let (up, up_reads) = Coded::find_capped(tree, up_t, BLOCK)?;
    let (uk2, ubook) = parse_trellis(&up)?;
    let up_ok = up.turned
        && up.post == 0
        && (up.rows, up.n, up.count, up.first, up_reads[2])
            == (down.rows, down.k, down.count, down.first, down_reads[2]);
    if !up_ok {
        return None;
    }
    let down_c = coded_compute(tree, at, down_reads.get(5).copied())?;
    let up_c = coded_compute(tree, up_t, None)?;
    let k2_any = is_k2_form(uk2, ubook) || is_k2_form(dk2, dbook);
    if k2_any && (down_c == Compute::Exact || up_c == Compute::Exact) {
        return None;
    }
    let mx8_ok = !k2_any && down_c == Compute::Bf16 && up_c == Compute::Bf16;
    let (x_in, x_bf16, signs_in) = resolve_signs_in(tree, up_reads[0], up.k, up.x_bf16);
    let relu_bf16 = r_node.form.name() == "bf16" && !up.y_bf16;
    let pre_min = prefill_min_rows(tree, down.count);
    let total_rows = down.rows;
    let x_rows = total_rows / up.repeat;
    Some(Relu2Chain {
        x_rows,
        total_rows,
        down,
        down_reads,
        dk2,
        dbook,
        up,
        up_reads,
        uk2,
        ubook,
        x_in,
        x_bf16,
        signs_in,
        relu_bf16,
        mx8_ok,
        pre_min,
    })
}

const UP1_NAMES: [&str; 7] = [
    "r2_dec_up_k2_mul1",
    "r2_dec_up_k3_mul1",
    "r2_dec_up_k4_mul1",
    "r2_dec_up_k3_pmcgx",
    "r2_dec_up_k4_pmcgx",
    "r2_dec_up_gen",
    "r2_dec_up_k2_gen",
];
const UP2_NAMES: [&str; 7] = [
    "r2_dec_up2_k2_mul1",
    "r2_dec_up2_k3_mul1",
    "r2_dec_up2_k4_mul1",
    "r2_dec_up2_k3_pmcgx",
    "r2_dec_up2_k4_pmcgx",
    "r2_dec_up2_gen",
    "r2_dec_up2_k2_gen",
];
const DN1_NAMES: [&str; 7] = [
    "r2_dec_dn1_k2_mul1",
    "r2_dec_dn1_k3_mul1",
    "r2_dec_dn1_k4_mul1",
    "r2_dec_dn1_k3_pmcgx",
    "r2_dec_dn1_k4_pmcgx",
    "r2_dec_dn1_gen",
    "r2_dec_dn1_k2_gen",
];
const DN2_NAMES: [&str; 7] = [
    "r2_dec_dn2_k2_mul1",
    "r2_dec_dn2_k3_mul1",
    "r2_dec_dn2_k4_mul1",
    "r2_dec_dn2_k3_pmcgx",
    "r2_dec_dn2_k4_pmcgx",
    "r2_dec_dn2_gen",
    "r2_dec_dn2_k2_gen",
];

fn dec_entry(
    book: u32,
    k2: u32,
    names: &[&'static str; 7],
    smems: [usize; 3],
) -> (&'static str, bool, usize) {
    if is_k2_form(k2, book) {
        return (names[6], true, smems[2]);
    }
    let (idx, smem) = match (book, k2) {
        (1, 4) => (0, smems[0]),
        (1, 6) => (1, smems[1]),
        (1, 8) => (2, smems[2]),
        (2, 6) => (3, smems[1]),
        (2, 8) => (4, smems[2]),
        _ => (5, smems[2]),
    };
    (names[idx], false, smem)
}

fn dec_up_entry(k: &Relu2DecUp) -> (&'static str, bool, usize) {
    let names = if k.dual_up { &UP2_NAMES } else { &UP1_NAMES };
    let k2_smem = if !k.dual_up && (k.flags & R2_GROUPED) == 0 {
        DEC_UP_K2_SMEM_12K
    } else {
        DEC_UP_K2_SMEM
    };
    dec_entry(
        k.ubook,
        k.uk2,
        names,
        [k2_smem, DEC_UP_K3_SMEM, DEC_UP_GEN_SMEM],
    )
}

fn dec_up_source(k: &Relu2DecUp) -> Source {
    let (entry, k2_gen, _) = dec_up_entry(k);
    let mut defs = vec![("R2_ONLY_KIND", if k.dual_up { 4 } else { 1 })];
    if k2_gen {
        defs.push(("R2_ONLY_K2_GEN", 1));
    } else if !k.dual_up && (k.flags & R2_GROUPED) == 0 && k.ubook == 1 && k.uk2 == 4 {
        defs.push(("R2_UP_BTAB", 1024));
    }
    moe_relu2_source_with(entry, defs)
}

/// Fused decode rotated trellis up projection, ReLU^2, and down prep.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "picked_trellis_r2_dec_up",
    order = Order::PerConfig,
    source = dec_up_source(self),
    launches = dec_up_launches,
    load = dec_up_load,
    load_key = tessera_lower::load_key((
        (self.rows, self.total_rows, self.hidden, self.ffn, self.count, self.repeat),
        (self.max_slots, self.active_slots, self.split_k, self.dual_up, self.flags, self.up_form.name()),
    )),
    sizes = [self.rows, self.hidden, self.ffn, self.split_k],
    work = self.max_slots * self.hidden * self.ffn,
    accepts = dec_up_accepts,
    emits = f32_only,
    needs = dtr_needs(dec_up_entry(self).2),
    unproven,
)]
struct Relu2DecUp {
    rows: usize,
    total_rows: usize,
    hidden: usize,
    ffn: usize,
    count: usize,
    repeat: usize,
    first: usize,
    max_slots: usize,
    active_slots: usize,
    split_k: usize,
    dual_up: bool,
    uk2: u32,
    ubook: u32,
    flags: u32,
    up_form: &'static dyn Stored,
}

fn dec_up_accepts(k: &Relu2DecUp, input: usize, form: &dyn Stored) -> bool {
    let has_sg = (k.flags & R2_HAS_SIGNS_IN) != 0;
    match input {
        0 => x_accepts((k.flags & R2_X_BF16) != 0, form),
        1 => form.name() == "u32",
        2 => form.name() == k.up_form.name(),
        3..=5 => form.name() == "f32",
        6 if has_sg => x_accepts((k.flags & R2_SIGNS_IN_BF16) != 0, form),
        _ => false,
    }
}

fn dec_up_launches(k: &Relu2DecUp, step: &Step) -> Vec<Launch> {
    let has_sg = (k.flags & R2_HAS_SIGNS_IN) != 0;
    let chunks = k.ffn / BLOCK;
    let across = if k.dual_up {
        chunks.div_ceil(2)
    } else {
        chunks * k.split_k
    };
    let part = if k.split_k > 1 {
        step.out_at(1)
    } else {
        step.out()
    };
    let cnt = if k.split_k > 1 {
        step.out_at(2)
    } else {
        step.out()
    };
    vec![Launch {
        args: vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.read(3),
            step.read(4),
            step.read(5),
            step.read(if has_sg { 6 } else { 0 }),
            step.out(),
            part,
            cnt,
            Arg::count(k.total_rows),
            Arg::count(k.hidden),
            Arg::count(k.ffn),
            Arg::count(k.count),
            Arg::count(k.repeat),
            Arg::count(k.first),
            Arg::count(k.split_k),
            Arg::value(&k.uk2),
            Arg::value(&k.ubook),
            Arg::value(&k.flags),
        ],
        shape: Shape::Grid {
            across,
            down: k.max_slots,
            threads: THREADS,
        },
    }]
}

fn dec_up_load(k: &Relu2DecUp, _: usize) -> Option<Load> {
    let x_elem = if (k.flags & R2_X_BF16) != 0 { 2 } else { 4 };
    let x_rows = k.total_rows / k.repeat;
    let grouped = (k.flags & R2_GROUPED) != 0;
    let bm = if (k.flags & R2_BM4) != 0 { 4 } else { DEC_BM };
    let chunks = k.ffn / BLOCK;
    let across = if k.dual_up {
        chunks.div_ceil(2)
    } else {
        chunks * k.split_k
    };
    let slots = k.active_slots;
    let ids_bytes = if grouped {
        4 * meta_len(k.total_rows, k.count, bm)
    } else {
        4 * k.total_rows
    };
    let btab_bytes = (4 * slots * chunks * btab_words(grouped, bm)) as f64;
    let mid_bytes = if k.split_k > 1 {
        (4 * k.split_k * slots * k.ffn) as f64
    } else {
        0.0
    };
    let mut reads = vec![
        k.up_form.bytes(slots * k.hidden * k.ffn) as f64,
        (x_elem * x_rows * k.hidden) as f64,
        ids_bytes as f64,
        (4 * slots * k.hidden) as f64,
        (8 * slots * k.ffn) as f64,
    ];
    if mid_bytes > 0.0 {
        reads.push(mid_bytes);
    }
    if (k.flags & R2_HAS_SIGNS_IN) != 0 {
        let sg_elem = if (k.flags & R2_SIGNS_IN_BF16) != 0 {
            2
        } else {
            4
        };
        reads.push((sg_elem * k.hidden) as f64);
    }
    let threads = across * slots * THREADS;
    let trips = (k.hidden / BLOCK).div_ceil(k.split_k) as f64;
    let mut load = Load {
        threads,
        group: THREADS,
        trips,
        reads,
        written: btab_bytes + mid_bytes,
        flight: 1024.0,
        group_bytes: dec_up_entry(k).2 as f64,
        ..Load::default()
    };
    let factor = if k.dual_up { 1.5 } else { 1.0 };
    apply_r2_trip(factor, &mut load);
    Some(load)
}

fn dec_dn_entry(k: &Relu2DecDown) -> (&'static str, bool, usize) {
    let names = if k.dual_ob { &DN2_NAMES } else { &DN1_NAMES };
    let k2_smem = if k.dual_ob {
        DEC_DN2_K2_SMEM
    } else {
        DEC_DN_K2_SMEM
    };
    dec_entry(
        k.dbook,
        k.dk2,
        names,
        [k2_smem, DEC_DN_K3_SMEM, DEC_DN_GEN_SMEM],
    )
}

fn dec_dn_source(k: &Relu2DecDown) -> Source {
    let (entry, k2_gen, _) = dec_dn_entry(k);
    dec_source(entry, if k.dual_ob { 3 } else { 2 }, k2_gen)
}

/// Fused decode rotated trellis down projection with direct output store.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "picked_trellis_r2_dec_down",
    order = Order::PerConfig,
    source = dec_dn_source(self),
    launches = dec_dn_launches,
    load = dec_dn_load,
    load_key = tessera_lower::load_key((
        (self.rows, self.total_rows, self.out_dim, self.ffn, self.count, self.max_slots),
        (self.active_slots, self.dual_ob, self.flags, self.down_form.name()),
    )),
    sizes = [self.rows, self.out_dim, self.ffn],
    work = self.max_slots * self.out_dim * self.ffn,
    accepts = dec_dn_accepts,
    emits = dec_dn_emits,
    needs = dtr_needs(dec_dn_entry(self).2),
    unproven,
)]
struct Relu2DecDown {
    rows: usize,
    total_rows: usize,
    out_dim: usize,
    ffn: usize,
    count: usize,
    first: usize,
    max_slots: usize,
    active_slots: usize,
    dk2: u32,
    dbook: u32,
    dual_ob: bool,
    flags: u32,
    down_form: &'static dyn Stored,
}

fn dec_dn_accepts(k: &Relu2DecDown, input: usize, form: &dyn Stored) -> bool {
    let has_sg = (k.flags & R2_HAS_SIGNS_OUT) != 0;
    match input {
        0 | 3 => form.name() == "f32",
        1 => form.name() == "u32",
        2 => form.name() == k.down_form.name(),
        4 if has_sg => x_accepts((k.flags & R2_SIGNS_OUT_BF16) != 0, form),
        _ => false,
    }
}

fn dec_dn_emits(k: &Relu2DecDown, form: &dyn Stored) -> bool {
    x_accepts((k.flags & R2_OUT_BF16) != 0, form)
}

fn dec_dn_launches(k: &Relu2DecDown, step: &Step) -> Vec<Launch> {
    let has_sg = (k.flags & R2_HAS_SIGNS_OUT) != 0;
    let n_ob = k.out_dim / BLOCK;
    let across = if k.dual_ob { n_ob.div_ceil(2) } else { n_ob };
    vec![Launch {
        args: vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.read(3),
            step.read(if has_sg { 4 } else { 0 }),
            step.out(),
            Arg::count(k.total_rows),
            Arg::count(k.out_dim),
            Arg::count(k.ffn),
            Arg::count(k.count),
            Arg::count(k.first),
            Arg::value(&k.dk2),
            Arg::value(&k.dbook),
            Arg::value(&k.flags),
        ],
        shape: Shape::Grid {
            across,
            down: k.max_slots,
            threads: THREADS,
        },
    }]
}

fn dec_dn_load(k: &Relu2DecDown, _: usize) -> Option<Load> {
    let n_ob = k.out_dim / BLOCK;
    let across = if k.dual_ob { n_ob.div_ceil(2) } else { n_ob };
    let grouped = (k.flags & R2_GROUPED) != 0;
    let bm = if (k.flags & R2_BM4) != 0 { 4 } else { DEC_BM };
    let chunks = k.ffn / BLOCK;
    let slots = k.active_slots;
    let ids_bytes = if grouped {
        4 * meta_len(k.total_rows, k.count, bm)
    } else {
        4 * k.total_rows
    };
    let y_elem = if (k.flags & R2_OUT_BF16) != 0 { 2 } else { 4 };
    let mut reads = vec![
        k.down_form.bytes(slots * k.out_dim * k.ffn) as f64,
        (4 * slots * chunks * btab_words(grouped, bm)) as f64,
        ids_bytes as f64,
        (4 * slots * k.out_dim) as f64,
    ];
    if (k.flags & R2_HAS_SIGNS_OUT) != 0 {
        let sg_elem = if (k.flags & R2_SIGNS_OUT_BF16) != 0 {
            2
        } else {
            4
        };
        reads.push((sg_elem * k.out_dim) as f64);
    }
    let mut load = Load {
        threads: across * slots * THREADS,
        group: THREADS,
        trips: chunks as f64,
        reads,
        written: (y_elem * k.total_rows * k.out_dim) as f64,
        flight: 1024.0,
        group_bytes: dec_dn_entry(k).2 as f64,
        ..Load::default()
    };
    let factor = if k.dual_ob { 1.5 } else { 1.0 };
    apply_r2_trip(factor, &mut load);
    Some(load)
}

/// Fuses decode rotated trellis 2-projection ReLU^2 MoE stages.
fn propose_relu2_decode(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let tune = DecodeRelu2Tune::of(&tree.knobs);
    let m = match_relu2_chain(tree, at)?;
    if m.x_rows > tune.max_rows() || m.total_rows >= m.pre_min {
        return None;
    }
    let grouped = m.x_rows >= tune.group_min_rows() && m.total_rows >= 4;
    let bm = if grouped
        && m.x_rows <= 4
        && max_tiles(m.total_rows, m.down.count, 4) <= max_tiles(m.total_rows, m.down.count, DEC_BM)
    {
        4
    } else {
        DEC_BM
    };

    let mut base_up_flags = 0u32;
    if m.x_bf16 {
        base_up_flags |= R2_X_BF16;
    }
    if let Some((_, sg_bf16)) = m.signs_in {
        base_up_flags |= R2_HAS_SIGNS_IN;
        if sg_bf16 {
            base_up_flags |= R2_SIGNS_IN_BF16;
        }
        if m.up.x_bf16 {
            base_up_flags |= R2_X_ROUND_BF16;
        }
    }
    if m.up.y_bf16 {
        base_up_flags |= R2_UP_Y_BF16;
    }
    if m.relu_bf16 {
        base_up_flags |= R2_RELU_BF16;
    }
    if m.down.x_bf16 {
        base_up_flags |= R2_INNER_BF16;
    }

    let mut base_down_flags = 0u32;
    if m.down.post == 1 {
        base_down_flags |= R2_HAS_SIGNS_OUT;
        if m.down.o_bf16 {
            base_down_flags |= R2_SIGNS_OUT_BF16;
        }
    }
    if m.down.y_bf16 {
        base_down_flags |= R2_OUT_BF16;
    }

    let chunks = m.up.n / BLOCK;
    let out_len = m.total_rows * m.down.n;
    let max_slots = if grouped {
        max_tiles(m.total_rows, m.down.count, bm)
    } else {
        m.total_rows
    };
    let active_slots = active_slot_count(tree, m.up_reads[1], m.down.count, max_slots);
    let grp_flags = if grouped {
        R2_GROUPED | if bm == 4 { R2_BM4 } else { 0 }
    } else {
        0
    };
    let up_flags = base_up_flags | grp_flags;
    let down_flags = base_down_flags | grp_flags;
    let btab_len = max_slots * chunks * btab_words(grouped, bm);

    let sk_ways = split_k_choices(m.up.k, chunks, active_slots, grouped, tune.up_split_k());
    let dual_up = match tune.dual_up() {
        Some(v) => v != 0 && grouped && chunks >= 2,
        None => grouped && chunks >= 16,
    };
    let ways: Vec<(usize, bool)> = sk_ways
        .into_iter()
        .map(|sk| (sk, sk == 1 && dual_up))
        .collect();
    let multi = ways.len() > 1;
    let mut drafts = Vec::with_capacity(3 * ways.len());
    for (way, (sk, dual_up)) in ways.into_iter().enumerate() {
        let mut local = 0usize;
        let ids_read = if grouped {
            let mut g = Draft::new(
                MoeGroup {
                    total_rows: m.total_rows,
                    count: m.down.count,
                    first: m.down.first,
                    bm,
                },
                [Read::Node(m.down_reads[2])],
                meta_len(m.total_rows, m.down.count, bm),
            );
            if multi {
                g = g.choice(way);
            }
            drafts.push(g);
            local += 1;
            Read::Draft(0)
        } else {
            Read::Node(m.down_reads[2])
        };

        let up_idx = local;
        let mut up_reads = vec![
            Read::Node(m.x_in),
            ids_read,
            Read::Node(m.up_reads[1]),
            Read::Node(m.up_reads[3]),
            Read::Node(m.up_reads[4]),
            Read::Node(m.down_reads[3]),
        ];
        if let Some((sg_t, _)) = m.signs_in {
            up_reads.push(Read::Node(sg_t));
        }
        let mut up_draft = Draft::new(
            Relu2DecUp {
                rows: m.x_rows,
                total_rows: m.total_rows,
                hidden: m.up.k,
                ffn: m.up.n,
                count: m.down.count,
                repeat: m.up.repeat,
                first: m.down.first,
                max_slots,
                active_slots,
                split_k: sk,
                dual_up,
                uk2: m.uk2,
                ubook: m.ubook,
                flags: up_flags,
                up_form: m.up.form,
            },
            up_reads,
            btab_len,
        );
        if sk > 1 {
            up_draft = up_draft
                .scratch(sk * m.total_rows * m.up.n)
                .counters(max_slots * chunks);
        }
        if multi {
            up_draft = up_draft.choice(way);
        }
        drafts.push(up_draft);

        let mut down_reads = vec![
            Read::Draft(up_idx),
            ids_read,
            Read::Node(m.down_reads[1]),
            Read::Node(m.down_reads[4]),
        ];
        if m.down.post == 1 {
            down_reads.push(Read::Node(m.down_reads[5]));
        }
        let mut dn_draft = Draft::new(
            Relu2DecDown {
                rows: m.x_rows,
                total_rows: m.total_rows,
                out_dim: m.down.n,
                ffn: m.down.k,
                count: m.down.count,
                first: m.down.first,
                max_slots,
                active_slots,
                dk2: m.dk2,
                dbook: m.dbook,
                dual_ob: m.x_rows >= tune.dual_ob_min_rows(),
                flags: down_flags,
                down_form: m.down.form,
            },
            down_reads,
            out_len,
        );
        if multi {
            dn_draft = dn_draft.choice(way);
        }
        drafts.push(dn_draft);
    }
    Some(drafts)
}

cuda_rule!("picked_trellis_relu2_decode", propose_relu2_decode);
