//! Split-K decode kernels and knob helpers for `picked_trellis`.

use super::moe::{BLOCK, THREADS, picked_needs};
use super::{arg_bits, is_k2_form, trellis_source_with};
use crate::{Backend, f32_only, io_defs, needs};
use tessera_graph::Order;
use tessera_linear::io::x_accepts;
use tessera_lower::form::Load as Stored;
use tessera_lower::sites::Coded;
use tessera_lower::{Arg, Draft, Kernel, Knobs, Launch, Load, Read, Shape, Source, Step, T};

use super::tune::PickedTune;

#[derive(Clone, Copy, Debug)]
pub(crate) struct DecodeKnobs {
    pub chunk: Option<u32>,
    pub min_blocks: Option<u32>,
    pub gen_min_blocks: Option<u32>,
    pub evict: Option<u32>,
    pub pf_min_blocks: Option<u32>,
}

impl DecodeKnobs {
    pub(crate) fn read(knobs: &Knobs) -> Self {
        let tune = PickedTune::of(knobs);
        Self {
            chunk: tune.chunk().map(|v| v as u32),
            min_blocks: tune.min_blocks().map(|v| v as u32),
            gen_min_blocks: tune.gen_min_blocks().map(|v| v as u32),
            evict: tune.evict().map(|v| v as u32),
            pf_min_blocks: tune.pf_min_blocks().map(|v| v as u32),
        }
    }
    pub(crate) fn defs(self, entry: &str, bm: Option<usize>) -> Vec<(&'static str, usize)> {
        let mut out = Vec::new();
        if let Some(bm) = bm {
            if let Some(mb) = self.pf_min_blocks {
                let (def, cap) = pf_blk(entry, bm);
                out.push((def, mb.min(cap) as usize));
            }
            return out;
        }
        if let Some(c) = self.chunk {
            out.push(("PTR_CHUNK", c as usize));
        }
        if let Some(ev) = self.evict {
            out.push(("PTR_EVICT", ev as usize));
        }
        if entry != "ptr_gen" && entry != "ptr_k2_gen" {
            if let Some(mb) = self.min_blocks {
                out.push(("PTR_K3_MIN_BLOCKS", mb as usize));
            }
        } else if let Some(mb) = self.gen_min_blocks {
            out.push(("PTR_GEN_MIN_BLOCKS", mb as usize));
        }
        out
    }
}

pub(crate) fn pf_blk(entry: &str, bm: usize) -> (&'static str, u32) {
    if entry.ends_with("_gen") {
        ("DTR_GEN_BLK", 2)
    } else if bm == 8 {
        ("DTR_T1_BLK", 4)
    } else if bm == 16 {
        ("DTR_T2_BLK", 3)
    } else {
        ("DTR_T4_BLK", 2)
    }
}

const MAX_SPLIT_MIN_BLOCKS: u32 = 4;

fn split_entry_name(k: &PickedTrellisSplit) -> &'static str {
    let pmcgx = k.site.turned && k.book == 2;
    match (pmcgx, k.bits) {
        (true, 6) => "ptr_k3_pmcgx_sk_t",
        (true, 8) => "ptr_k4_pmcgx_sk_t",
        (true, _) => "ptr_pmcgx_sk_t",
        (false, _) => "ptr_gen_sk",
    }
}

fn split_source(k: &PickedTrellisSplit) -> Source {
    let entry = split_entry_name(k);
    let mut defs = vec![("PTR_ONLY_SPLIT", 1)];
    if let Some(c) = k.chunk {
        defs.push(("PTR_CHUNK", c as usize));
    }
    if let Some(ev) = k.evict {
        defs.push(("PTR_EVICT", ev as usize));
    }
    if entry != "ptr_gen_sk" {
        if let Some(mb) = k.min_blocks {
            defs.push(("PTR_K3_MIN_BLOCKS", mb.min(MAX_SPLIT_MIN_BLOCKS) as usize));
        }
    } else if let Some(mb) = k.gen_min_blocks {
        defs.push(("PTR_GEN_MIN_BLOCKS", mb.min(MAX_SPLIT_MIN_BLOCKS) as usize));
    }
    trellis_source_with(entry, io_defs(defs, k.site.x_bf16, false, false))
}

fn split_accepts(k: &PickedTrellisSplit, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => x_accepts(k.site.x_bf16, form),
        1 => form.name() == k.site.form.name(),
        2 => form.name() == "u32",
        3 => k.site.turned && form.name() == "f32",
        _ => false,
    }
}

pub(super) fn split_load(k: &PickedTrellisSplit, _: usize) -> Option<Load> {
    let s = k.site;
    let out = s.rows * s.n;
    let x_bytes = if s.x_bf16 { 2 } else { 4 } * (s.rows / s.repeat) * s.k;
    let mut reads = vec![
        s.form.bytes(out * s.k) as f64,
        x_bytes as f64,
        (4 * s.rows) as f64,
    ];
    if s.turned {
        reads.push((4 * s.rows * s.k) as f64);
    }
    let mut load = Load {
        threads: (s.n / BLOCK) * k.ks * s.rows * THREADS,
        group: THREADS,
        trips: (s.k / BLOCK).div_ceil(k.ks) as f64,
        reads,
        written: (4 * out * k.ks) as f64,
        flight: 1024.0,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    Some(load)
}

fn split_launches(k: &PickedTrellisSplit, step: &Step) -> Vec<Launch> {
    let s = &k.site;
    let shape = Shape::Grid {
        across: (s.n / BLOCK) * k.ks,
        down: s.rows,
        threads: THREADS,
    };
    let su = step.read(if s.turned { 3 } else { 0 });
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        su,
        step.out(),
        Arg::count(s.rows),
        Arg::count(s.n),
        Arg::count(s.k),
        Arg::count(s.count),
        Arg::count(s.repeat),
        Arg::count(s.first),
        Arg::value(&arg_bits(k.bits, k.book)),
        Arg::value(&k.book),
        Arg::count(usize::from(s.turned)),
        Arg::count(k.ks),
    ];
    vec![Launch { args, shape }]
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.site.form.suffixed(if self.site.turned { "picked_trellis_sk_t" } else { "picked_trellis_sk" }),
    sizes = [self.site.rows, self.site.n, self.site.k, self.ks],
    work = self.site.rows * self.site.n * self.site.k,
    accepts = split_accepts,
    emits = f32_only,
    needs = picked_needs(false),
    order = Order::PerConfig,
    source = split_source(self),
    launches = split_launches,
    load = split_load,
    load_key = tessera_lower::load_key((
        self.site.rows,
        self.site.n,
        self.site.k,
        self.site.count,
        self.site.repeat,
        self.site.turned,
        self.site.form.name(),
        (self.site.x_bf16, self.ks, self.evict),
    )),
    unproven,
)]
/// Split-K partial producer for ungrouped picked trellis decode.
pub(super) struct PickedTrellisSplit {
    pub(super) site: Coded,
    pub(super) bits: u32,
    pub(super) book: u32,
    pub(super) ks: usize,
    pub(super) chunk: Option<u32>,
    pub(super) min_blocks: Option<u32>,
    pub(super) gen_min_blocks: Option<u32>,
    pub(super) evict: Option<u32>,
}

fn reduce_source(k: &PickedTrellisReduce) -> Source {
    let mut defs = vec![("PTR_ONLY_REDUCE", 1)];
    if let Some(mb) = k.min_blocks {
        defs.push(("PTR_RED_MIN_BLOCKS", mb as usize));
    }
    let s = &k.site;
    trellis_source_with("ptr_split_reduce", io_defs(defs, false, s.y_bf16, s.o_bf16))
}

fn reduce_accepts(k: &PickedTrellisReduce, input: usize, form: &dyn Stored) -> bool {
    let s = &k.site;
    let ex_idx = 2 + usize::from(s.turned);
    match input {
        0 => form.name() == "f32",
        1 => form.name() == "u32",
        2 if s.turned => form.name() == "f32",
        i if i == ex_idx && matches!(s.post, 1 | 2 | 4) => x_accepts(s.o_bf16, form),
        _ => false,
    }
}

pub(super) fn reduce_load(k: &PickedTrellisReduce, _: usize) -> Option<Load> {
    let s = k.site;
    let out = s.rows * s.n;
    let y_bytes = if s.y_bf16 { 2 } else { 4 } * out;
    let o_bytes = if s.o_bf16 { 2 } else { 4 };
    let extra = match s.post {
        1 => Some(o_bytes * s.n),
        2 | 4 => Some(o_bytes * out),
        _ => None,
    };
    let sv = s.turned.then_some(4 * out);
    let reads = [Some(4 * out * k.ks), Some(4 * s.rows), sv, extra]
        .into_iter()
        .flatten()
        .map(|b| b as f64)
        .collect();
    Some(Load {
        threads: (s.n / BLOCK) * s.rows * 32,
        group: 32,
        trips: k.ks as f64,
        reads,
        written: y_bytes as f64,
        flight: 64.0,
        ..Load::default()
    })
}

fn reduce_launches(k: &PickedTrellisReduce, step: &Step) -> Vec<Launch> {
    let s = &k.site;
    let shape = Shape::Grid {
        across: s.n / BLOCK,
        down: s.rows,
        threads: 32,
    };
    let sv = step.read(if s.turned { 2 } else { 0 });
    let ex_idx = 2 + usize::from(s.turned);
    let extra = step.read(if matches!(s.post, 1 | 2 | 4) {
        ex_idx
    } else {
        0
    });
    let args = vec![
        step.read(0),
        step.read(1),
        sv,
        extra,
        step.out(),
        Arg::count(s.rows),
        Arg::count(s.n),
        Arg::count(s.count),
        Arg::count(s.first),
        Arg::count(k.ks),
        Arg::count(usize::from(s.turned)),
        Arg::value(&s.post),
        Arg::value(&s.cap),
    ];
    vec![Launch { args, shape }]
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "picked_trellis_reduce",
    sizes = [self.site.rows, self.site.n, self.ks],
    work = self.site.rows * self.site.n * self.ks,
    accepts = reduce_accepts,
    emits = self.site.emits(form),
    needs = needs(Backend::Cuda, 0, 32),
    order = Order::PerConfig,
    source = reduce_source(self),
    launches = reduce_launches,
    load = reduce_load,
    load_key = tessera_lower::load_key((
        self.site.rows,
        self.site.n,
        self.site.turned,
        self.site.post,
        self.site.y_bf16,
        self.site.o_bf16,
        self.ks,
    )),
    unproven,
)]
/// Sums split-K picked trellis partials and applies the picked epilogue.
pub(super) struct PickedTrellisReduce {
    pub(super) site: Coded,
    pub(super) ks: usize,
    pub(super) min_blocks: Option<u32>,
}

pub(crate) fn propose_split(
    knobs: &Knobs,
    site: Coded,
    bits: u32,
    book: u32,
    dk: DecodeKnobs,
    reads: &[T],
) -> Option<Vec<Draft>> {
    if is_k2_form(bits, book) {
        return None;
    }
    let tune = PickedTune::of(knobs);
    let want_ks = tune.split_k();
    let max_blks = tune.split_k_max_blocks();
    let base_blks = (site.n / BLOCK) * site.rows;
    if want_ks <= 1 || (max_blks > 0 && base_blks > max_blks) {
        return None;
    }
    let ks = want_ks.min(site.k / BLOCK);
    if ks <= 1 {
        return None;
    }
    let split = PickedTrellisSplit {
        site,
        bits,
        book,
        ks,
        chunk: dk.chunk,
        min_blocks: dk.min_blocks.map(|mb| mb.min(MAX_SPLIT_MIN_BLOCKS)),
        gen_min_blocks: dk.gen_min_blocks.map(|mb| mb.min(MAX_SPLIT_MIN_BLOCKS)),
        evict: dk.evict,
    };
    let reduce = PickedTrellisReduce {
        site,
        ks,
        min_blocks: tune.reduce_min_blocks().map(|v| v as u32),
    };
    let mut split_reads = vec![
        Read::Node(reads[0]),
        Read::Node(reads[1]),
        Read::Node(reads[2]),
    ];
    if site.turned {
        split_reads.push(Read::Node(reads[3]));
    }
    let mut red_reads = vec![Read::Draft(0), Read::Node(reads[2])];
    if site.turned {
        red_reads.push(Read::Node(reads[4]));
    }
    if matches!(site.post, 1 | 2 | 4) {
        red_reads.push(Read::Node(reads[5]));
    }
    Some(vec![
        Draft::new(split, split_reads, site.rows * site.n * ks),
        Draft::new(reduce, red_reads, site.rows * site.n),
    ])
}
