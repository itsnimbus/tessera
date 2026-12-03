//! Split-width fused Ergo RMSNorm + residual gate for decode.

use crate::resid_gate_norm::{Chain, chain_forms, chain_name, chain_reads, match_chain};
use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::Order;
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::{
    Arg, Draft, Kernel, Launch, Load, Ops, Shape, Source, Step, T, Tree, load_key,
};

const SRC: &str = include_str!("resid_gate_small.cu");
const THREADS: usize = 128;
const BLOCK_ELEMS: usize = THREADS * 4;
const SMEM_BYTES: usize = 20;
const MAX_TOTAL_CTAS: usize = 128;

pub(crate) const MAX_ROWS: usize = 8;
const MIN_WIDTH: usize = 2048;
pub(crate) const MAX_WIDTH: usize = 65_536;
const MAX_TRIPS: usize = 4;

const F_HAS_INNER: u32 = 1 << 0;
const F_INNER_W: u32 = 1 << 1;
const F_HAS_ADD: u32 = 1 << 2;
const F_HAS_POST: u32 = 1 << 3;
const F_POST_W: u32 = 1 << 4;
const F_HAS_NEXT: u32 = 1 << 5;
const F_NEXT_W: u32 = 1 << 6;
const F_SAVE_X: u32 = 1 << 7;

tessera_device::device_module!(
    rgn_small_source,
    rgn_small_source_with = Cuda("resid_gate_small.kernel", SRC, &[])
);

/// Picks `(splits, trips)` for split-width execution, or `None` if ineligible.
pub(crate) fn check_bounds(rows: usize, width: usize) -> Option<(usize, usize)> {
    if rows == 0
        || rows > MAX_ROWS
        || !(MIN_WIDTH..=MAX_WIDTH).contains(&width)
        || !width.is_multiple_of(BLOCK_ELEMS)
    {
        return None;
    }
    rows.checked_mul(width)?.checked_mul(4)?;
    let blocks = width / BLOCK_ELEMS;
    let cap = (MAX_TOTAL_CTAS / rows).clamp(2, 16).min(blocks);
    let mut splits = cap;
    while splits >= 2 && !blocks.is_multiple_of(splits) {
        splits -= 1;
    }
    if splits < 2 {
        return None;
    }
    let trips = blocks / splits;
    (1..=MAX_TRIPS).contains(&trips).then_some((splits, trips))
}

fn plain_bf16(form: &dyn Stored) -> Option<bool> {
    match form.name() {
        n if n == F32_FORM.name() => Some(false),
        n if n == BF16_FORM.name() => Some(true),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = rgn_name(self),
    sizes = [self.rows, self.width],
    work = self.rows * self.width * (8 + 2 * self.norm_count()),
    needs = needs(Backend::Cuda, SMEM_BYTES, THREADS),
    order = Order::PerConfig,
    accepts = rgn_accepts,
    emits = rgn_emits,
    emits_at = rgn_emits_at,
    source = rgn_source(self),
    launches = rgn_launches,
    shape = Shape::grid((self.splits, self.rows), THREADS),
    load = rgn_load,
    load_key = load_key((
        self.rows,
        self.width,
        self.splits,
        self.trips,
        self.flags,
        self.eps.map(f32::to_bits),
        self.forms.map(|f| f.name()),
    )),
    unproven,
)]
struct CudaResidGateSmall {
    rows: usize,
    width: usize,
    splits: usize,
    trips: usize,
    flags: u32,
    eps: [f32; 3],
    forms: [&'static dyn Stored; 9],
}

impl CudaResidGateSmall {
    fn has(&self, bit: u32) -> bool {
        (self.flags & bit) != 0
    }

    fn norm_count(&self) -> usize {
        usize::from(self.has(F_HAS_INNER))
            + usize::from(self.has(F_HAS_POST))
            + usize::from(self.has(F_HAS_NEXT))
    }

    fn any_bf16(&self) -> bool {
        (self.flags >> 8) != 0
    }

    fn input_slots(&self) -> Vec<(&'static dyn Stored, bool)> {
        let mut out = vec![(self.forms[0], true)];
        if self.has(F_HAS_ADD) {
            out.push((self.forms[1], true));
        }
        out.push((self.forms[2], true));
        if self.has(F_HAS_INNER) && self.has(F_INNER_W) {
            out.push((self.forms[3], false));
        }
        if self.has(F_HAS_POST) && self.has(F_POST_W) {
            out.push((self.forms[4], false));
        }
        out.push((self.forms[5], false));
        if self.has(F_HAS_NEXT) && self.has(F_NEXT_W) {
            out.push((self.forms[6], false));
        }
        out
    }
}

fn rgn_name(k: &CudaResidGateSmall) -> &'static str {
    chain_name(
        k.has(F_HAS_INNER),
        k.has(F_HAS_ADD),
        k.has(F_HAS_POST),
        k.has(F_HAS_NEXT),
        k.has(F_SAVE_X),
        true,
    )
}

fn rgn_accepts(k: &CudaResidGateSmall, input: usize, form: &dyn Stored) -> bool {
    k.input_slots()
        .get(input)
        .is_some_and(|(f, _)| f.name() == form.name())
}

fn rgn_emits(k: &CudaResidGateSmall, form: &dyn Stored) -> bool {
    form.name() == k.forms[7].name()
}

fn rgn_emits_at(k: &CudaResidGateSmall, output: usize, form: &dyn Stored) -> bool {
    match output {
        0 => form.name() == k.forms[7].name(),
        1 if k.has(F_HAS_NEXT) && k.has(F_SAVE_X) => form.name() == k.forms[8].name(),
        _ => true,
    }
}

fn rgn_source(k: &CudaResidGateSmall) -> Source {
    let entry = match (k.trips, k.any_bf16()) {
        (1, false) => "cuda_rgn_small_t1_f32",
        (1, true) => "cuda_rgn_small_t1_mix",
        (2, false) => "cuda_rgn_small_t2_f32",
        (2, true) => "cuda_rgn_small_t2_mix",
        (3, false) => "cuda_rgn_small_t3_f32",
        (3, true) => "cuda_rgn_small_t3_mix",
        (_, false) => "cuda_rgn_small_t4_f32",
        (_, true) => "cuda_rgn_small_t4_mix",
    };
    rgn_small_source_with(entry, Vec::new())
}

fn rgn_launches(k: &CudaResidGateSmall, step: &Step) -> Vec<Launch> {
    let dummy = step.read(0);
    let mut idx = 0usize;
    let mut next_read = |present: bool| {
        if present {
            let r = step.read(idx);
            idx += 1;
            r
        } else {
            dummy.clone()
        }
    };
    let a = next_read(true);
    let b = next_read(k.has(F_HAS_ADD));
    let resid = next_read(true);
    let w_inner = next_read(k.has(F_HAS_INNER) && k.has(F_INNER_W));
    let w_post = next_read(k.has(F_HAS_POST) && k.has(F_POST_W));
    let gate = next_read(true);
    let w_next = next_read(k.has(F_HAS_NEXT) && k.has(F_NEXT_W));
    let save_x = k.has(F_HAS_NEXT) && k.has(F_SAVE_X);
    let out = step.out_at(0);
    let out_x = if save_x { step.out_at(1) } else { out.clone() };
    let sc_idx = if save_x { 2 } else { 1 };
    vec![Launch {
        args: vec![
            a,
            b,
            resid,
            w_inner,
            w_post,
            gate,
            w_next,
            out,
            out_x,
            step.out_at(sc_idx),
            step.out_at(sc_idx + 1),
            Arg::count(k.width),
            Arg::count(k.splits),
            Arg::value(&k.flags),
            Arg::value(&k.eps[0]),
            Arg::value(&k.eps[1]),
            Arg::value(&k.eps[2]),
        ],
        shape: k.shape().expect("a grid"),
    }]
}

fn rgn_load(k: &CudaResidGateSmall, _: usize) -> Option<Load> {
    let elems = k.rows * k.width;
    let slots = k.input_slots();
    let reads: Vec<f64> = slots
        .iter()
        .map(|(f, is_row)| f.bytes(if *is_row { elems } else { k.width }) as f64)
        .collect();
    let save_x = k.has(F_HAS_NEXT) && k.has(F_SAVE_X);
    let written = k.forms[7].bytes(elems) as f64
        + if save_x {
            k.forms[8].bytes(elems) as f64
        } else {
            0.0
        };
    Some(Load {
        threads: k.rows * k.splits * THREADS,
        group: THREADS,
        group_bytes: SMEM_BYTES as f64,
        trips: k.trips as f64,
        trip: Ops {
            float: (16 + 8 * k.norm_count()) as f64,
            int: 8.0,
            special: 16.0,
            loads: reads.len() as f64,
            stores: if save_x { 2.0 } else { 1.0 },
            width: 16.0,
            fresh: 1.0,
            held: if k.trips >= 4 { 94.0 } else { 72.0 },
            ..Ops::default()
        },
        flight: reads.len() as f64 * 16.0,
        reads,
        written,
    })
}

fn pack_flags(c: &Chain, forms: [&'static dyn Stored; 9]) -> Option<u32> {
    let bits = [
        (c.has_inner, F_HAS_INNER),
        (c.has_inner && c.w_inner.is_some(), F_INNER_W),
        (c.b.is_some(), F_HAS_ADD),
        (c.has_post, F_HAS_POST),
        (c.has_post && c.w_post.is_some(), F_POST_W),
        (c.has_next, F_HAS_NEXT),
        (c.has_next && c.w_next.is_some(), F_NEXT_W),
        (c.has_next && c.save_x.is_some(), F_SAVE_X),
    ];
    let mut flags = bits
        .into_iter()
        .fold(0u32, |acc, (on, bit)| if on { acc | bit } else { acc });
    for (i, fm) in forms.into_iter().enumerate() {
        if plain_bf16(fm)? {
            flags |= 1u32 << (8 + i);
        }
    }
    Some(flags)
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (len, width, c) = match_chain(tree, at)?;
    let rows = len / width;
    if len == 0 || !len.is_multiple_of(width) || (!c.has_inner && !c.has_post && !c.has_next) {
        return None;
    }
    let (splits, trips) = check_bounds(rows, width)?;
    let forms = chain_forms(tree, at, &c);
    let flags = pack_flags(&c, forms)?;
    let reads = chain_reads(&c);
    let kernel = CudaResidGateSmall {
        rows,
        width,
        splits,
        trips,
        flags,
        eps: [c.eps_inner, c.eps_post, c.eps_next],
        forms,
    };
    let mut draft = Draft::new(kernel, reads, len);
    if let Some(x) = c.save_x {
        draft = draft.also(x, len);
    }
    draft = draft.scratch(rows * 3 * splits).counters(rows * 4);
    Some(vec![draft])
}

cuda_rule!("cuda_resid_gate_small", propose);
