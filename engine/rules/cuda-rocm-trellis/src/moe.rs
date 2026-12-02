//! CUDA picked trellis matmul for MoE experts.

use super::moe_split::{DecodeKnobs, propose_split};
use super::{
    PtrCastBf16, arg_bits, dtr_needs, find_matmul, is_k2_form, max_tiles, meta_len, pre_bf16_entry,
    pre_len, pre_name, pre_smem, prefill_source_with, prep_entry, ptr_pre_defs,
    trellis_source_with,
};
use crate::{Backend, cuda_rule, f32_only, io_defs, needs};
use tessera_graph::{Op, Order};
use tessera_linear::io::x_accepts;
use tessera_lower::form::Load as Stored;
use tessera_lower::sites::Coded;
use tessera_lower::{
    Arg, Compute, Draft, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Term, Tree,
};
use tessera_mem::trellis::{parse_form_half, parse_mix_form};

pub(crate) const BLOCK: usize = 128;
pub(crate) const THREADS: usize = 256;
const SMEM: usize = 4096 * 4;
const PF_SMEM: usize = SMEM + 128;
const PREP_SMEM: usize = SMEM + 512;
const PREP2_SMEM: usize = 2 * SMEM + 512;
const PREP_MX8_SMEM: usize = 1024;
const PREP2_MX8_SMEM: usize = 1536;
const GROUP_SMEM: usize = 2064 * 4;

fn prep_smem(dual: bool, mx8: bool) -> usize {
    match (dual, mx8) {
        (true, true) => PREP2_MX8_SMEM,
        (false, true) => PREP_MX8_SMEM,
        (true, false) => PREP2_SMEM,
        (false, false) => PREP_SMEM,
    }
}

const PTR_XSLOT1: u32 = 8;
const PTR_TILE_OUT: u32 = 16;
const PTR_TILE_EXTRA: u32 = 32;
const PTR_ROT_OUT: u32 = 64;
const PTR_MIX_OUT: u32 = 128;
const PTR_ZERO_PHASE: u32 = 1 << 24;
const PTR_MIX_W_BF16: u32 = 1 << 25;
const PTR_MIX_IN_BF16: u32 = 1 << 26;

use super::tune::PickedTune;

fn pre_needs(bytes: usize) -> Needs {
    Needs {
        mxfp8_tile: true,
        ..dtr_needs(bytes)
    }
}

fn picked_name(turned: bool, grouped: bool) -> &'static str {
    match (grouped, turned) {
        (true, true) => "picked_pf_t",
        (true, false) => "picked_pf",
        (false, true) => "picked_trellis_t",
        (false, false) => "picked_trellis",
    }
}

fn entry_name(k: &PickedTrellis) -> &'static str {
    if is_k2_form(k.bits, k.book) {
        return match k.bm {
            Some(8) => "ptr_pf1_k2_gen",
            Some(16) => "ptr_pf2_k2_gen",
            Some(_) => "ptr_pf4_k2_gen",
            None => "ptr_k2_gen",
        };
    }
    let pmcgx = k.site.turned && k.book == 2;
    match (k.bm, pmcgx, k.bits) {
        (Some(8), true, 6) => "ptr_pf1_t",
        (Some(8), true, 8) => "ptr_pf1_k4_t",
        (Some(8), true, _) => "ptr_pf1_pmcgx_t",
        (Some(8), false, _) => "ptr_pf1_gen",
        (Some(16), true, 6) => "ptr_pf2_t",
        (Some(16), true, 8) => "ptr_pf2_k4_t",
        (Some(16), true, _) => "ptr_pf2_pmcgx_t",
        (Some(16), false, _) => "ptr_pf2_gen",
        (Some(_), true, 6) => "ptr_pf4_t",
        (Some(_), true, 8) => "ptr_pf4_k4_t",
        (Some(_), true, _) => "ptr_pf4_pmcgx_t",
        (Some(_), false, _) => "ptr_pf4_gen",
        (None, true, 6) => "ptr_k3_pmcgx_t",
        (None, true, 8) => "ptr_k4_pmcgx_t",
        (None, true, _) => "ptr_pmcgx_t",
        (None, false, _) => "ptr_gen",
    }
}

fn picked_source(k: &PickedTrellis) -> Source {
    let entry = entry_name(k);
    let mut defs = k.dk.defs(entry, k.bm);
    defs.push(("MMA_ONLY_KIND", if k.bm.is_some() { 3 } else { 2 }));
    if is_k2_form(k.bits, k.book) {
        defs.push(("MMA_ONLY_K2_GEN", 1));
    }
    let s = &k.site;
    trellis_source_with(entry, io_defs(defs, s.x_bf16, s.y_bf16, s.o_bf16))
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.site.form.suffixed(picked_name(self.site.turned, self.bm.is_some())),
    sizes = [self.site.rows, self.site.n, self.site.k],
    work = self.site.rows * self.site.n * self.site.k,
    accepts = self.site.accepts(input, form),
    emits = self.site.emits(form),
    needs = picked_needs(self.bm.is_some()),
    order = Order::PerConfig,
    source = picked_source(self),
    launches = launches,
    load = load,
    load_key = tessera_lower::load_key((
        self.site.rows,
        self.site.n,
        self.site.k,
        self.site.count,
        self.site.repeat,
        self.site.turned,
        self.site.post,
        self.site.form.name(),
        (
            self.site.x_bf16,
            self.site.y_bf16,
            self.site.o_bf16,
            self.bm,
            self.dk.evict,
            self.dk.pf_min_blocks,
        ),
    )),
    unproven,
)]
/// Picked trellis matmul over the experts each row selects.
struct PickedTrellis {
    site: Coded,
    bits: u32,
    book: u32,
    bm: Option<usize>,
    dk: DecodeKnobs,
}

pub(crate) fn picked_needs(grouped: bool) -> Needs {
    Needs {
        bf16_tile: true,
        ..needs(Backend::Cuda, if grouped { PF_SMEM } else { SMEM }, THREADS)
    }
}

fn load(k: &PickedTrellis, _: usize) -> Option<Load> {
    let Some(bm) = k.bm else {
        return Some(k.site.load(BLOCK, THREADS));
    };
    let s = k.site;
    let tiles = max_tiles(s.rows, s.count, bm);
    let mut load = s.load(BLOCK, THREADS);
    load.threads = (s.n / BLOCK) * tiles * THREADS;
    load.reads[0] = s.form.bytes(tiles * s.n * s.k) as f64;
    load.reads[2] = (4 * meta_len(s.rows, s.count, bm)) as f64;
    if s.turned {
        load.reads[3] = (4 * tiles * s.k) as f64;
        load.reads[4] = (4 * tiles * s.n) as f64;
    }
    load.group_bytes = PF_SMEM as f64;
    load.trip.bf16_flops = (2 * bm * BLOCK * BLOCK / THREADS) as f64;
    if s.turned {
        load.trip.float = (bm * BLOCK * 8 / THREADS) as f64;
    }
    Some(load)
}

fn launches(k: &PickedTrellis, step: &Step) -> Vec<Launch> {
    let down = match k.bm {
        Some(bm) => max_tiles(k.site.rows, k.site.count, bm),
        None => k.site.rows,
    };
    let shape = Shape::Grid {
        across: k.site.n / BLOCK,
        down,
        threads: THREADS,
    };
    let mut args = k.site.args(step, arg_bits(k.bits, k.book), k.book);
    args.push(Arg::value(&k.site.cap));
    vec![Launch { args, shape }]
}

fn u32_form(_: &PickGroup, form: &dyn Stored) -> bool {
    form.name() == "u32"
}

fn u32_in(g: &PickGroup, _: usize, form: &dyn Stored) -> bool {
    u32_form(g, form)
}

/// Groups routed rows by expert into fixed tiles.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "picked_trellis_group",
    sizes = [self.rows, self.count, self.bm],
    work = self.rows + self.count,
    accepts = u32_in,
    emits = u32_form,
    needs = needs(Backend::Cuda, GROUP_SMEM, THREADS),
    order = Order::PerConfig,
    source = trellis_source_with("ptr_group", [("MMA_ONLY_KIND", 4)]),
    launches = group_launches,
    load = group_load,
    load_key = tessera_lower::load_key((self.rows, self.count, self.first, self.bm)),
    shared,
    unproven,
)]
struct PickGroup {
    rows: usize,
    count: usize,
    first: usize,
    bm: usize,
}

fn group_load(g: &PickGroup, _: usize) -> Option<Load> {
    Some(Load {
        threads: THREADS,
        group: THREADS,
        trips: g.rows.div_ceil(THREADS) as f64,
        reads: vec![(4 * g.rows) as f64],
        written: (4 * meta_len(g.rows, g.count, g.bm)) as f64,
        flight: 64.0,
        ..Load::default()
    })
}

fn group_launches(g: &PickGroup, step: &Step) -> Vec<Launch> {
    let shape = Shape::Grid {
        across: 1,
        down: 1,
        threads: THREADS,
    };
    let args = vec![
        step.read(0),
        step.out(),
        Arg::count(g.rows),
        Arg::count(g.count),
        Arg::count(g.first),
        Arg::count(g.bm),
    ];
    vec![Launch { args, shape }]
}

/// Rotates and quantizes routed inputs per tile block.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = match (self.dual, self.mx8) {
        (true, true) => "picked_trellis_prep2",
        (true, false) => "picked_trellis_prep2_f16",
        (false, true) => "picked_trellis_prep",
        (false, false) => "picked_trellis_prep_f16",
    },
    sizes = [self.rows, self.k, self.bm],
    work = if self.dual { 2 } else { 1 } * self.rows * self.k,
    accepts = prep_accepts,
    emits = f32_only,
    needs = pre_needs(prep_smem(self.dual, self.mx8)),
    order = Order::PerConfig,
    source = prefill_source_with(
        prep_entry(self.dual, self.mx8, self.x_bf16),
        ptr_pre_defs(
            self.mx8,
            true,
            self.min_blocks.map(|v| ("DTR_PREP_BLK", v)),
            self.x_bf16,
            false,
            false,
        ),
    ),
    launches = prep_launches,
    load = prep_load,
    load_key = tessera_lower::load_key((
        self.rows, self.k, self.count, self.repeat, self.first, self.bm, self.turned, self.dual,
        self.mx8, self.x_bf16, self.min_blocks,
    )),
    shared,
    unproven,
)]
struct PickedPrep {
    rows: usize,
    k: usize,
    count: usize,
    repeat: usize,
    first: usize,
    bm: usize,
    turned: bool,
    dual: bool,
    mx8: bool,
    x_bf16: bool,
    min_blocks: Option<u32>,
}

fn prep_accepts(p: &PickedPrep, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => x_accepts(p.x_bf16, form),
        1 => form.name() == "u32",
        _ => form.name() == "f32",
    }
}

fn prep_launches(p: &PickedPrep, step: &Step) -> Vec<Launch> {
    let mut args = if p.dual {
        vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.read(3),
            step.out(),
        ]
    } else {
        vec![
            step.read(0),
            step.read(1),
            step.read(if p.turned { 2 } else { 0 }),
            step.out(),
        ]
    };
    for c in [p.rows, p.k, p.count, p.repeat, p.first, p.bm] {
        args.push(Arg::count(c));
    }
    if !p.dual {
        args.push(Arg::count(usize::from(p.turned)));
    }
    vec![Launch {
        args,
        shape: Shape::Grid {
            across: p.k / BLOCK,
            down: max_tiles(p.rows, p.count, p.bm),
            threads: THREADS,
        },
    }]
}

fn prep_load(p: &PickedPrep, _: usize) -> Option<Load> {
    let x_bytes = (if p.x_bf16 { 2 } else { 4 } * (p.rows / p.repeat) * p.k) as f64;
    let meta_bytes = (4 * meta_len(p.rows, p.count, p.bm)) as f64;
    let su_bytes = (4 * p.count * p.k) as f64;
    let reads = if p.dual {
        vec![x_bytes, meta_bytes, su_bytes, su_bytes]
    } else if p.turned {
        vec![x_bytes, meta_bytes, su_bytes]
    } else {
        vec![x_bytes, meta_bytes]
    };
    let slots = if p.dual { 2 } else { 1 };
    Some(Load {
        reads,
        written: (slots * if p.mx8 { 1 } else { 2 } * p.rows * p.k) as f64,
        threads: (p.k / BLOCK) * max_tiles(p.rows, p.count, p.bm) * THREADS,
        group: THREADS,
        trips: 1.0,
        flight: 512.0,
        group_bytes: prep_smem(p.dual, p.mx8) as f64,
        ..Load::default()
    })
}

fn pre_uses_k2(k: &PickedPrefill) -> bool {
    !k.mx8 || is_k2_form(k.bits, k.book)
}

fn pre_entry(k: &PickedPrefill) -> &'static str {
    if pre_uses_k2(k) {
        return match (k.bm, k.book) {
            (128, 3) => "ptr_pre16_pmul_k2",
            (128, 2) => "ptr_pre16_pmcgx_k2",
            (128, 1) => "ptr_pre16_mul1_f16",
            (128, _) => "ptr_pre16_mcg_f16",
            (_, 3) => "ptr_pre8_pmul_k2",
            (_, 2) => "ptr_pre8_pmcgx_k2",
            (_, 1) => "ptr_pre8_mul1_f16",
            (_, _) => "ptr_pre8_mcg_f16",
        };
    }
    match (k.bm, k.site.turned && k.book == 2, k.bits) {
        (128, true, 6) => "ptr_pre16_t",
        (128, true, 8) => "ptr_pre16_k4_t",
        (128, true, _) => "ptr_pre16_pmcgx_t",
        (128, false, _) => "ptr_pre16_gen",
        (_, true, 6) => "ptr_pre8_t",
        (_, true, 8) => "ptr_pre8_k4_t",
        (_, true, _) => "ptr_pre8_pmcgx_t",
        (_, false, _) => "ptr_pre8_gen",
    }
}

fn pre_source(k: &PickedPrefill) -> Source {
    let mix_bf16 = (k.post_flags & (PTR_MIX_W_BF16 | PTR_MIX_IN_BF16)) != 0;
    let (k2, s) = (pre_uses_k2(k), &k.site);
    let entry = pre_bf16_entry(pre_entry(k), s.y_bf16, s.o_bf16, mix_bf16);
    let only_pmcgx = !k2 && s.turned && k.book == 2;
    let blk_def = match (k.bm, only_pmcgx) {
        (128, true) => "DTR_T16_BLK",
        (128, false) => "PTR_GEN16_BLK",
        (_, true) => "DTR_T8_BLK",
        (_, false) => "DTR_GEN8_BLK",
    };
    let mut defs = ptr_pre_defs(
        k.mx8,
        only_pmcgx,
        k.min_blocks.map(|v| (blk_def, v)),
        false,
        s.y_bf16,
        s.o_bf16,
    );
    if mix_bf16 {
        defs.push(("PTR_MIX_W_BF16_KEY", 1));
    }
    if !only_pmcgx {
        defs.push(("PTR_PRE_ONLY_GEN", 1));
        defs.push(("PRE_ONLY_NT", if k.bm == 128 { 16 } else { 8 }));
        if k2 {
            defs.push(("PRE_ONLY_K2_GEN", 1));
            defs.push(("PRE_ONLY_BOOK", k.book as usize));
        }
    }
    prefill_source_with(entry, defs)
}

/// Large-tile picked trellis prefill with pre-packed B-fragments.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.site.form.suffixed(pre_name(self.site.turned, self.mx8, self.bm)),
    sizes = [self.site.rows, self.site.n, self.site.k],
    work = self.site.rows * self.site.n * self.site.k,
    accepts = pre_accepts,
    emits = self.site.emits(form),
    needs = pre_needs(pre_smem(self.bm, self.mx8)),
    order = if self.mix_k > 0 { Order::Any } else { Order::PerConfig },
    load_key = tessera_lower::load_key((
        (self.bm, self.mx8, self.min_blocks, self.site.y_bf16, self.site.o_bf16),
        (
            self.site.rows,
            self.site.n,
            self.site.k,
            self.site.count,
            self.site.turned,
            self.site.post,
            self.post_flags,
            self.mix_k,
        ),
        self.site.form.name(),
    )),
    source = pre_source(self),
    launches = pre_launches,
    load = pre_load,
    unproven,
)]
struct PickedPrefill {
    site: Coded,
    bits: u32,
    book: u32,
    bm: usize,
    mx8: bool,
    min_blocks: Option<u32>,
    post_flags: u32,
    mix_k: u32,
}

fn pre_accepts(k: &PickedPrefill, input: usize, form: &dyn Stored) -> bool {
    let extra_idx = 3 + usize::from(k.site.turned);
    let has_extra = matches!(k.site.post, 1 | 2 | 4);
    let aux_idx = extra_idx + usize::from(has_extra);
    let mix_w_bf16 = (k.post_flags & PTR_MIX_W_BF16) != 0;
    match input {
        0 => form.name() == "f32",
        1 => form.name() == k.site.form.name(),
        2 => form.name() == "u32",
        i if has_extra && i == extra_idx => x_accepts(k.site.o_bf16, form),
        i if k.mix_k > 0 && i == aux_idx => x_accepts(mix_w_bf16, form),
        _ => form.name() == "f32",
    }
}

fn pre_launches(k: &PickedPrefill, step: &Step) -> Vec<Launch> {
    let s = k.site;
    let extra_idx = 3 + usize::from(s.turned);
    let has_extra = matches!(s.post, 1 | 2 | 4);
    let aux_idx = extra_idx + usize::from(has_extra);
    let has_aux = (k.post_flags & (PTR_ROT_OUT | PTR_MIX_OUT)) != 0;
    let post_val = s.post | k.post_flags | (k.mix_k << 8);
    let make_args = |post_arg: u32| {
        let mut args = vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.read(if s.turned { 3 } else { 0 }),
            step.read(if has_extra { extra_idx } else { 0 }),
            step.read(if has_aux { aux_idx } else { 0 }),
            step.out(),
        ];
        for c in [s.rows, s.n, s.k, s.count, s.first] {
            args.push(Arg::count(c));
        }
        let bits = if pre_uses_k2(k) { k.bits } else { k.bits / 2 };
        args.extend([
            Arg::value(&bits),
            Arg::value(&k.book),
            Arg::count(usize::from(s.turned)),
            Arg::value(&post_arg),
            Arg::value(&s.cap),
        ]);
        args
    };
    let main = Launch {
        args: make_args(post_val),
        shape: Shape::Grid {
            across: s.n / BLOCK,
            down: max_tiles(s.rows, s.count, k.bm),
            threads: THREADS,
        },
    };
    if k.mix_k > 0 {
        let out_rows = s.rows / k.mix_k as usize;
        let zero = Launch {
            args: make_args(post_val | PTR_ZERO_PHASE),
            shape: Shape::Grid {
                across: (out_rows * s.n / 4).div_ceil(THREADS),
                down: 1,
                threads: THREADS,
            },
        };
        return vec![zero, main];
    }
    vec![main]
}

fn pre_load(k: &PickedPrefill, _: usize) -> Option<Load> {
    let s = k.site;
    let tiles = max_tiles(s.rows, s.count, k.bm);
    let mut reads = vec![
        (if k.mx8 { 1 } else { 2 } * s.rows * s.k) as f64,
        s.form.bytes(tiles * s.n * s.k) as f64,
        (4 * meta_len(s.rows, s.count, k.bm)) as f64,
    ];
    if s.turned {
        reads.push((4 * tiles * s.n) as f64);
    }
    let o_elem = if s.o_bf16 { 2 } else { 4 };
    match s.post {
        1 => reads.push((o_elem * s.n) as f64),
        2 | 4 => reads.push((o_elem * s.rows * s.n) as f64),
        _ => {}
    }
    if (k.post_flags & PTR_ROT_OUT) != 0 {
        reads.push((4 * tiles * s.n) as f64);
    } else if k.mix_k > 0 {
        let w_elem = 4 - 2 * usize::from((k.post_flags & PTR_MIX_W_BF16) != 0);
        reads.push((w_elem * s.rows) as f64);
    }
    let y_elem = if s.y_bf16 { 2 } else { 4 };
    let written = if (k.post_flags & PTR_ROT_OUT) != 0 {
        (if k.mx8 { 1 } else { 2 } * s.rows * s.n) as f64
    } else {
        let out_rows = if k.mix_k > 0 {
            s.rows / k.mix_k as usize
        } else {
            s.rows
        };
        (y_elem * out_rows * s.n) as f64
    };
    let mut load = Load {
        reads,
        written,
        threads: (s.n / BLOCK) * max_tiles(s.rows, s.count, k.bm) * THREADS,
        group: THREADS,
        trips: (s.k / BLOCK) as f64,
        flight: 1024.0,
        group_bytes: pre_smem(k.bm, k.mx8) as f64,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    load.trip.fp8_flops = (2 * k.bm * BLOCK * BLOCK / THREADS) as f64;
    Some(load)
}

fn parse_trellis(site: &Coded) -> Option<(u32, u32)> {
    let name = site.form.name();
    parse_form_half(name)
        .or_else(|| parse_mix_form(name).map(|b| (0, b)))
        .or_else(|| (name == "trellis_mix_pmul1x_f16").then_some((0, 3)))
}

fn coded_matmul_compute(tree: &Tree, at: T, skip: Option<T>) -> Option<Compute> {
    find_matmul(tree, at, skip, 12).map(|mm| tree.compute_at(mm))
}

pub(crate) fn prefill_min_rows(tree: &Tree, count: usize) -> usize {
    let tune = PickedTune::of(&tree.knobs);
    tune.pre_min_rows(|| count.saturating_mul(tune.pre_min_rows_per_expert()))
}

pub(crate) fn prefill_bm(tree: &Tree, rows: usize, count: usize, mx8: bool) -> usize {
    let tune = PickedTune::of(&tree.knobs);
    let per = tune.pre_bm_rows_per_expert();
    match tune.pre_bm() {
        Some(v) if v >= 128 => 128,
        Some(_) => 64,
        None if mx8 && rows >= count.saturating_mul(per) => 128,
        None => 64,
    }
}

pub(crate) fn group_bm(tree: &Tree, rows: usize, count: usize) -> usize {
    let tune = PickedTune::of(&tree.knobs);
    if rows >= count.saturating_mul(tune.group_bm32_per_expert()) {
        32
    } else if rows >= count.saturating_mul(tune.group_bm16_per_expert()) {
        16
    } else {
        8
    }
}

/// Fuses picked MoE prefill: PickGroup + ptr_prep2 + up + gate(ROT_OUT) + down(+Mix).
fn try_fuse_moe_prefill(
    tree: &Tree,
    down_at: T,
    mix: Option<(T, usize, usize, bool, bool)>,
) -> Option<Vec<Draft>> {
    let (mut down, down_reads) = Coded::find_capped(tree, down_at, BLOCK)?;
    let (d_bits, d_book) = parse_trellis(&down)?;
    let pre_min = prefill_min_rows(tree, down.count);
    if !down.turned || !matches!(down.post, 0 | 1) || down.repeat != 1 || down.rows < pre_min {
        return None;
    }
    let gate_t = down_reads[0];
    if tree.root(gate_t) {
        return None;
    }
    let (mut gate, gate_reads) = Coded::find_capped(tree, gate_t, BLOCK)?;
    let (g_bits, g_book) = parse_trellis(&gate)?;
    if !gate.turned
        || !matches!(gate.post, 2 | 4)
        || gate.rows != down.rows
        || gate.n != down.k
        || gate.count != down.count
        || gate.first != down.first
        || gate_reads[2] != down_reads[2]
    {
        return None;
    }
    let up_t = *gate_reads.get(5)?;
    if tree.root(up_t) {
        return None;
    }
    let (mut up, up_reads) = Coded::find_capped(tree, up_t, BLOCK)?;
    let (u_bits, u_book) = parse_trellis(&up)?;
    if !up.turned
        || !matches!(up.post, 0 | 3)
        || up.rows != gate.rows
        || up.n != gate.n
        || up.k != gate.k
        || up.count != gate.count
        || up.first != gate.first
        || up.repeat != gate.repeat
        || up_reads[0] != gate_reads[0]
        || up_reads[2] != gate_reads[2]
        || gate.rows <= gate.repeat
    {
        return None;
    }
    let down_c = coded_matmul_compute(tree, down_at, down_reads.get(5).copied())?;
    let gate_c = coded_matmul_compute(tree, gate_t, Some(up_t))?;
    let up_c = coded_matmul_compute(tree, up_t, None)?;
    if down_c != Compute::Bf16 || gate_c != Compute::Bf16 || up_c != Compute::Bf16 {
        return None;
    }
    let mx8 = [g_book, u_book, d_book].iter().all(|&b| b != 3)
        && [g_bits, u_bits, d_bits]
            .iter()
            .all(|&k| k.is_multiple_of(2));
    let bm = prefill_bm(tree, down.rows, down.count, mx8);
    let tune = PickedTune::of(&tree.knobs);
    let prep_blk = tune.prep_min_blocks().map(|v| v as u32);
    let pre_blk = tune.pre_min_blocks().map(|v| v as u32);

    // Gate emits packed xpre for down.
    up.y_bf16 = gate.o_bf16;
    gate.y_bf16 = false;

    let (mix_flags, mix_k, out_len, cast_bf16) = match mix {
        Some((w_t, k_top, inner, w_bf16, out_bf16)) => {
            if inner != down.n
                || tree.elements(w_t) != down.rows
                || !down.rows.is_multiple_of(k_top)
                || u16::try_from(k_top).is_err()
            {
                return None;
            }
            let in_bf16 = down.y_bf16;
            down.y_bf16 = false;
            let flags = PTR_MIX_OUT
                | if w_bf16 { PTR_MIX_W_BF16 } else { 0 }
                | if in_bf16 { PTR_MIX_IN_BF16 } else { 0 };
            (flags, k_top as u32, (down.rows / k_top) * down.n, out_bf16)
        }
        None => (0, 0, down.rows * down.n, false),
    };

    let group = PickGroup {
        rows: down.rows,
        count: down.count,
        first: down.first,
        bm,
    };
    let prep2 = PickedPrep {
        rows: gate.rows,
        k: gate.k,
        count: gate.count,
        repeat: gate.repeat,
        first: gate.first,
        bm,
        turned: true,
        dual: true,
        mx8,
        x_bf16: gate.x_bf16,
        min_blocks: prep_blk,
    };
    let up_k = PickedPrefill {
        site: up,
        bits: u_bits,
        book: u_book,
        bm,
        mx8,
        min_blocks: pre_blk,
        post_flags: PTR_TILE_OUT,
        mix_k: 0,
    };
    let gate_k = PickedPrefill {
        site: gate,
        bits: g_bits,
        book: g_book,
        bm,
        mx8,
        min_blocks: pre_blk,
        post_flags: PTR_XSLOT1 | PTR_TILE_EXTRA | PTR_ROT_OUT,
        mix_k: 0,
    };
    let down_k = PickedPrefill {
        site: down,
        bits: d_bits,
        book: d_book,
        bm,
        mx8,
        min_blocks: pre_blk,
        post_flags: mix_flags,
        mix_k,
    };

    let mut down_pre_reads = vec![
        Read::Draft(3),
        Read::Node(down_reads[1]),
        Read::Draft(0),
        Read::Node(down_reads[4]),
    ];
    if down.post == 1 {
        down_pre_reads.push(Read::Node(down_reads[5]));
    }
    if let Some((weights_t, _, _, _, _)) = mix {
        down_pre_reads.push(Read::Node(weights_t));
    }

    let mut drafts = vec![
        Draft::new(
            group,
            [Read::Node(down_reads[2])],
            meta_len(down.rows, down.count, bm),
        ),
        Draft::new(
            prep2,
            [
                Read::Node(gate_reads[0]),
                Read::Draft(0),
                Read::Node(up_reads[3]),
                Read::Node(gate_reads[3]),
            ],
            2 * pre_len(gate.rows, gate.count, gate.k, bm),
        ),
        Draft::new(
            up_k,
            [
                Read::Draft(1),
                Read::Node(up_reads[1]),
                Read::Draft(0),
                Read::Node(up_reads[4]),
            ],
            up.rows * up.n,
        ),
        Draft::new(
            gate_k,
            [
                Read::Draft(1),
                Read::Node(gate_reads[1]),
                Read::Draft(0),
                Read::Node(gate_reads[4]),
                Read::Draft(2),
                Read::Node(down_reads[3]),
            ],
            pre_len(down.rows, down.count, down.k, bm),
        ),
        Draft::new(down_k, down_pre_reads, out_len),
    ];
    if cast_bf16 {
        drafts.push(Draft::new(
            PtrCastBf16 { len: out_len },
            [Read::Draft(4)],
            out_len,
        ));
    }
    Some(drafts)
}

/// Matches MXFP8 large-tile picked trellis prefill and fused MoE + Mix.
fn propose_prefill(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    if let Term::Op(Op::Mix(axis)) = node.term
        && matches!(node.form.name(), "f32" | "bf16")
        && let &[x_t, w_t] = node.args.as_slice()
        && !tree.root(x_t)
        && matches!(tree.node(w_t).form.name(), "f32" | "bf16")
    {
        let out_bf16 = node.form.name() == "bf16";
        let w_bf16 = tree.node(w_t).form.name() == "bf16";
        let ax = axis as usize;
        let xs = &tree.node(x_t).shape;
        if xs.len() >= 2 && ax + 2 == xs.len() {
            let k_top = xs[ax];
            let outer: usize = xs[..ax].iter().product();
            let inner = xs[ax + 1];
            if k_top > 1
                && u16::try_from(k_top).is_ok()
                && tree.elements(w_t) == outer * k_top
                && tree.elements(at) == outer * inner
                && let Some(fused) =
                    try_fuse_moe_prefill(tree, x_t, Some((w_t, k_top, inner, w_bf16, out_bf16)))
            {
                return Some(fused);
            }
        }
    }
    if let Some(fused) = try_fuse_moe_prefill(tree, at, None) {
        return Some(fused);
    }
    let (site, reads) = Coded::find_capped(tree, at, BLOCK)?;
    let (bits, book) = parse_trellis(&site)?;
    let pre_min = prefill_min_rows(tree, site.count);
    if site.rows <= site.repeat || site.rows < pre_min {
        return None;
    }
    let skip = matches!(site.post, 1 | 2 | 4)
        .then(|| reads.get(5).copied())
        .flatten();
    if coded_matmul_compute(tree, at, skip)? != Compute::Bf16 {
        return None;
    }
    let mx8 = book != 3 && bits.is_multiple_of(2);
    let bm = prefill_bm(tree, site.rows, site.count, mx8);
    let tune = PickedTune::of(&tree.knobs);
    let group = PickGroup {
        rows: site.rows,
        count: site.count,
        first: site.first,
        bm,
    };
    let prep = PickedPrep {
        rows: site.rows,
        k: site.k,
        count: site.count,
        repeat: site.repeat,
        first: site.first,
        bm,
        turned: site.turned,
        dual: false,
        mx8,
        x_bf16: site.x_bf16,
        min_blocks: tune.prep_min_blocks().map(|v| v as u32),
    };
    let pre = PickedPrefill {
        site,
        bits,
        book,
        bm,
        mx8,
        min_blocks: tune.pre_min_blocks().map(|v| v as u32),
        post_flags: 0,
        mix_k: 0,
    };
    let mut prep_reads = vec![Read::Node(reads[0]), Read::Draft(0)];
    if site.turned {
        prep_reads.push(Read::Node(reads[3]));
    }
    let mut pre_reads = vec![Read::Draft(1), Read::Node(reads[1]), Read::Draft(0)];
    if site.turned {
        pre_reads.push(Read::Node(reads[4]));
    }
    if matches!(site.post, 1 | 2 | 4) {
        pre_reads.push(Read::Node(reads[5]));
    }
    Some(vec![
        Draft::new(
            group,
            [Read::Node(reads[2])],
            meta_len(site.rows, site.count, bm),
        ),
        Draft::new(prep, prep_reads, pre_len(site.rows, site.count, site.k, bm)),
        Draft::new(pre, pre_reads, site.rows * site.n),
    ])
}

/// Matches picked trellis MoE matmuls (decode and non-MXFP8 fallback).
fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (site, reads) = Coded::find_capped(tree, at, BLOCK)?;
    let (bits, book) = parse_trellis(&site)?;
    if is_k2_form(bits, book) {
        let skip = matches!(site.post, 1 | 2 | 4)
            .then(|| reads.get(5).copied())
            .flatten();
        if coded_matmul_compute(tree, at, skip)? == Compute::Exact {
            return None;
        }
    }
    let min_rows = PickedTune::of(&tree.knobs).group_min_rows();
    let grouped = site.rows > site.repeat && site.rows >= min_rows;
    let bm = grouped.then(|| group_bm(tree, site.rows, site.count));
    let dk = DecodeKnobs::read(&tree.knobs);
    if let Some(bm) = bm {
        let kernel = PickedTrellis {
            site,
            bits,
            book,
            bm: Some(bm),
            dk,
        };
        let group = PickGroup {
            rows: site.rows,
            count: site.count,
            first: site.first,
            bm,
        };
        let mut pf_reads: Vec<Read> = reads.iter().copied().map(Read::Node).collect();
        pf_reads[2] = Read::Draft(0);
        return Some(vec![
            Draft::new(
                group,
                [Read::Node(reads[2])],
                meta_len(site.rows, site.count, bm),
            ),
            Draft::new(kernel, pf_reads, site.rows * site.n),
        ]);
    }
    if let Some(split_drafts) = propose_split(&tree.knobs, site, bits, book, dk, &reads) {
        return Some(split_drafts);
    }
    let kernel = PickedTrellis {
        site,
        bits,
        book,
        bm: None,
        dk,
    };
    Some(vec![Draft::new(kernel, reads, site.rows * site.n)])
}

cuda_rule!("picked_trellis_prefill", propose_prefill);
cuda_rule!("picked_trellis", propose);
