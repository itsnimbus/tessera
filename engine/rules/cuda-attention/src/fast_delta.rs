//! Zero-spill BF16 and F32 CUDA vector-decay gated delta rule.

use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::Order;
use tessera_lower::form::{Load as Stored, writable};
use tessera_lower::{
    Arg, ByBackend, Draft, GUESS, Keeping, Kernel, KernelRef, Launch, Load, Needs, Ops, Read,
    Shape, Source, Step, T, Tree, load_key, module::Target, sites,
};

const KERNEL_DELTA: &str = include_str!("fast_delta.cu");
const LOCAL: &[(&str, &str)] = &[];
const CHUNK_WORDS: usize = 8836;

tessera_lower::knob_table! {
    kernel "fast_delta_rows";
    wy_min_rows = 64, knob 32..=512;
}

tessera_device::device_module!(delta_text = Cuda("fast_delta.cu", KERNEL_DELTA, LOCAL));

fn delta_source(entry: &'static str) -> Source {
    Source::Fixed {
        text: ByBackend::from_fn(|_| delta_text()),
        entry,
    }
}

fn plain_bf16(form: &dyn Stored) -> Option<bool> {
    match form.name() {
        "f32" => Some(false),
        "bf16" => Some(true),
        _ => None,
    }
}

fn matches_io(bf16: bool, form: &dyn Stored) -> bool {
    match bf16 {
        true => form.name() == "bf16",
        false => form.name() == "f32",
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_delta_rows",
    sizes = [self.site.seqs, self.site.rows.most(), self.site.heads, self.site.width],
    work = self.site.out() * self.site.key_width * 4,
    guess = GUESS * 0.25,
    order = Order::PerConfig,
    accepts = delta_accepts,
    emits = delta_emits,
    needs = needs(Backend::Cuda, 4608, 512),
    source = delta_source("tessera_fast_delta_rows"),
    launches = delta_launches,
    commit = delta_commit,
    load = delta_load,
    load_key = rec_load_key(&self.site, self.keeping, self.bf16_mask),
)]
struct FastDeltaRows {
    site: sites::Delta,
    keeping: Keeping,
    bf16_mask: u32,
}

fn delta_accepts(k: &FastDeltaRows, input: usize, form: &dyn Stored) -> bool {
    match input {
        0..=4 => matches_io_slot(k.bf16_mask, input, form),
        5 | 6 => form.name() == "u32",
        7 => form.name() == "f32",
        _ => false,
    }
}

fn delta_emits(k: &FastDeltaRows, form: &dyn Stored) -> bool {
    matches_io(((k.bf16_mask >> 5) & 1) != 0, form)
}

fn delta_commit(k: &FastDeltaRows) -> Option<KernelRef> {
    k.keeping.twin(|keeping| FastDeltaRows { keeping, ..*k })
}

fn delta_load(k: &FastDeltaRows, _: usize) -> Option<Load> {
    let d = &k.site;
    let state_bytes = (d.seqs * d.heads * d.key_width * d.width * 4) as f64;
    let rows = d.rows.most().max(1) as f64;
    let qkv_bytes = rows * (d.heads * d.width * 2) as f64;
    Some(Load {
        threads: d.seqs * d.heads * 512,
        group: 512,
        trips: rows,
        trip: Ops {
            float: (d.key_width * 4) as f64,
            special: 1.0,
            ..Ops::default()
        },
        reads: vec![state_bytes + qkv_bytes],
        written: state_bytes + qkv_bytes,
        flight: 32.0,
        ..Load::default()
    })
}

fn rec_load_key(d: &sites::Delta, keeping: Keeping, mask: u32) -> u64 {
    load_key((
        d.seqs,
        d.rows,
        d.heads,
        d.kv_heads,
        d.key_width,
        d.width,
        d.vector_decay,
        keeping as u8,
        mask,
    ))
}

fn common_reads(step: &Step) -> Vec<Arg> {
    (0..7).map(|i| step.read(i)).collect()
}

fn common_dims(d: &sites::Delta, keeping: Keeping) -> Vec<Arg> {
    let (decay_stride, decay_step) = if d.vector_decay {
        (d.key_width, 1usize)
    } else {
        (1usize, 0usize)
    };
    vec![
        Arg::count(d.seqs),
        Arg::size(keeping.rows(d.rows)),
        Arg::count(d.heads),
        Arg::count(d.kv_heads),
        Arg::count(d.key_width),
        Arg::count(d.width),
        Arg::count(decay_stride),
        Arg::count(decay_step),
    ]
}

fn matches_io_slot(mask: u32, slot: usize, form: &dyn Stored) -> bool {
    matches_io(((mask >> slot) & 1) != 0, form)
}

fn rec_args(
    d: &sites::Delta,
    keeping: Keeping,
    step: &Step,
    scratch: Option<Arg>,
    kept_idx: usize,
    bf16_mask: u32,
) -> Vec<Arg> {
    let mut args = common_reads(step);
    if let Some(s) = scratch {
        args.push(s);
    }
    args.extend([
        step.read(kept_idx),
        step.out(),
        keeping.keep(step),
        Arg::value(&d.scale),
    ]);
    args.extend(common_dims(d, keeping));
    args.push(Arg::count(bf16_mask as usize));
    args
}

fn delta_launches(k: &FastDeltaRows, step: &Step) -> Vec<Launch> {
    let d = &k.site;
    vec![Launch {
        args: rec_args(d, k.keeping, step, None, 7, k.bf16_mask),
        shape: Shape::Grid {
            across: (d.seqs * d.heads).max(1),
            down: 1,
            threads: 512,
        },
    }]
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_delta_prep",
    sizes = [self.site.rows.most(), self.site.heads, self.site.width],
    work = self.site.out() * self.site.key_width * 2,
    guess = GUESS * 0.1,
    order = Order::PerConfig,
    accepts = prep_accepts,
    emits = prep_emits,
    needs = needs(Backend::Cuda, 0, 128),
    source = delta_source("tessera_fast_delta_prep"),
    launches = prep_launches,
    load = prep_load,
    load_key = load_key((
        self.site.rows,
        self.site.heads,
        self.site.kv_heads,
        self.site.key_width,
        self.site.width,
        self.site.vector_decay,
        self.keeping as u8,
        self.bf16_mask,
    )),
)]
struct FastDeltaPrep {
    site: sites::Delta,
    keeping: Keeping,
    bf16_mask: u32,
}

fn prep_accepts(k: &FastDeltaPrep, input: usize, form: &dyn Stored) -> bool {
    match input {
        0..=4 => matches_io(((k.bf16_mask >> input) & 1) != 0, form),
        5 | 6 => form.name() == "u32",
        _ => false,
    }
}

fn prep_emits(_: &FastDeltaPrep, form: &dyn Stored) -> bool {
    form.name() == "f32"
}

fn prep_load(k: &FastDeltaPrep, _: usize) -> Option<Load> {
    let d = &k.site;
    let n_chunks = d.rows.most().div_ceil(32).max(1);
    let bytes = (n_chunks * d.heads * CHUNK_WORDS * 4) as f64;
    Some(Load {
        threads: n_chunks * d.heads * 128,
        group: 128,
        trips: 32.0,
        reads: vec![bytes * 0.5],
        written: bytes,
        flight: 64.0,
        ..Load::default()
    })
}

fn prep_launches(k: &FastDeltaPrep, step: &Step) -> Vec<Launch> {
    let d = &k.site;
    let n_chunks = d.rows.most().div_ceil(32).max(1);
    let mut args = common_reads(step);
    args.push(step.out());
    args.extend(common_dims(d, k.keeping).into_iter().skip(1));
    args.push(Arg::count(k.bf16_mask as usize));
    vec![Launch {
        args,
        shape: Shape::Grid {
            across: n_chunks,
            down: d.heads.max(1),
            threads: 128,
        },
    }]
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_delta_rec",
    sizes = [self.site.seqs, self.site.rows.most(), self.site.heads, self.site.width],
    work = self.site.out() * self.site.key_width * 4,
    guess = GUESS * 0.1,
    order = Order::PerConfig,
    accepts = rec_accepts,
    emits = rec_emits,
    needs = Needs { bf16_tile: true, ..needs(Backend::Cuda, 0, 128) },
    source = delta_source("tessera_fast_delta_rec"),
    launches = rec_launches,
    load = rec_load,
    load_key = rec_load_key(&self.site, self.keeping, self.bf16_mask),
)]
struct FastDeltaRec {
    site: sites::Delta,
    keeping: Keeping,
    bf16_mask: u32,
}

fn rec_accepts(k: &FastDeltaRec, input: usize, form: &dyn Stored) -> bool {
    match input {
        0..=4 => matches_io(((k.bf16_mask >> input) & 1) != 0, form),
        5 | 6 => form.name() == "u32",
        7 | 8 => form.name() == "f32",
        _ => false,
    }
}

fn rec_emits(k: &FastDeltaRec, form: &dyn Stored) -> bool {
    matches_io(((k.bf16_mask >> 5) & 1) != 0, form)
}

fn rec_load(k: &FastDeltaRec, _: usize) -> Option<Load> {
    let d = &k.site;
    let n_chunks = d.rows.most().div_ceil(32).max(1) as f64;
    let scratch_bytes = (n_chunks as usize * d.heads * CHUNK_WORDS * 4) as f64;
    let state_bytes = (d.seqs * d.heads * d.key_width * d.width * 4) as f64;
    Some(Load {
        threads: d.seqs * d.heads * d.width.div_ceil(32).max(1) * 128,
        group: 128,
        trips: n_chunks,
        reads: vec![state_bytes + scratch_bytes],
        written: state_bytes,
        flight: 64.0,
        ..Load::default()
    })
}

fn rec_launches(k: &FastDeltaRec, step: &Step) -> Vec<Launch> {
    let d = &k.site;
    vec![Launch {
        args: rec_args(d, k.keeping, step, Some(step.read(8)), 7, k.bf16_mask),
        shape: Shape::Grid {
            across: (d.seqs * d.heads).max(1),
            down: d.width.div_ceil(32).max(1),
            threads: 128,
        },
    }]
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site: sites::Delta = tree.site(at)?;
    if !site.vector_decay {
        return None;
    }
    let (idx, [slots, positions]) = site.state?;
    if site.key_width == 0 || site.key_width > 128 || site.width == 0 || site.width > 128 {
        return None;
    }
    let mut bf16_mask = 0u32;
    for (i, &r) in site.reads.iter().enumerate() {
        if plain_bf16(tree.node(r).form)? {
            bf16_mask |= 1u32 << i;
        }
    }
    if plain_bf16(writable(tree.node(at).form))? {
        bf16_mask |= 1u32 << 5;
    }
    let target = Target {
        rows: site.rows.most() as u64,
        chip: &tree.chip,
    };
    let wy_min_rows = Tune::at(&tree.knobs, target).wy_min_rows();
    if site.rows.most() >= wy_min_rows && matches!(tree.keeping(), Keeping::Stores) {
        let n_chunks = site.rows.most().div_ceil(32).max(1);
        let scratch_len = n_chunks * site.heads * CHUNK_WORDS;
        let mut prep_reads: Vec<Read> = site.reads.into_iter().map(Read::Node).collect();
        prep_reads.extend([Read::Node(slots), Read::Node(positions)]);
        let d0 = Draft::new(
            FastDeltaPrep {
                site,
                keeping: tree.keeping(),
                bf16_mask,
            },
            prep_reads.clone(),
            scratch_len,
        );
        let mut rec_reads = prep_reads;
        rec_reads.extend([Read::Draft(0), Read::Kept(idx)]);
        let d1 = Draft::new(
            FastDeltaRec {
                site,
                keeping: tree.keeping(),
                bf16_mask,
            },
            rec_reads,
            site.out(),
        );
        return Some(vec![d0, d1]);
    }
    let mut reads: Vec<Read> = site.reads.into_iter().map(Read::Node).collect();
    reads.extend([Read::Node(slots), Read::Node(positions), Read::Kept(idx)]);
    let kernel = FastDeltaRows {
        site,
        keeping: tree.keeping(),
        bf16_mask,
    };
    Some(vec![Draft::new(kernel, reads, site.out())])
}

cuda_rule!("fast_delta_rows", propose);
