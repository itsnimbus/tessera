//! RDNA 3/3.5 ROCm picked trellis matmul for MoE experts.

use crate::trellis::DOT_CUH;
use crate::{plan_target, reduce_accepts, rocm_source};
use tessera_device::{f32_only, rocm_rule};
use tessera_graph::Order;
use tessera_linear::io::{BLOCK, THREADS, rocm_needs};
use tessera_lower::form::Load as Stored;
use tessera_lower::sites::{Coded, group_launch, group_load};
use tessera_lower::{Arg, Draft, Kernel, Knobs, Launch, Load, Read, Shape, Source, Step, T, Tree};
use tessera_mem::trellis::{parse_form, parse_mix_form};

pub(crate) const MAX_GROUP_EXPERTS: usize = 2047;
pub(crate) const GROUPED_BM: usize = 8;
const GROUP_SMEM: usize = (MAX_GROUP_EXPERTS + 1) * 2 * 4;
pub(crate) const DECODE_SMEM: usize = 16 * 1024 + 512;
const ROCM_MOE: &str = include_str!("moe.cu");

/// Helpers that the picked trellis kernels share.
pub(crate) const MOE_LOCAL: &[(&str, &str)] = &[("moe.cuh", include_str!("moe.cuh")), DOT_CUH];

tessera_device::device_module!(pub(crate) rocm_moe_source = Rocm("rocm_moe.kernel", ROCM_MOE, MOE_LOCAL));

tessera_lower::knob_table! {
    kernel "rocm_picked_trellis";
    split_goal = 400, knob 1..=4096;
    split_max_groups = 256, knob 1..=4096;
    waves_per_eu, knob 1..=16, unset;
    prep_waves_per_eu, knob 1..=16, unset;
    reduce_waves_per_eu, knob 1..=16, unset;
}

pub(crate) fn max_pick_tiles(rows: usize, count: usize, bm: usize) -> usize {
    rows.min(rows / bm + count + 1)
}

pub(crate) fn max_pick_subtiles(rows: usize, count: usize) -> usize {
    rows.min(rows / 16 + count)
}

/// Group meta words: two counts, tiles of four, row order.
pub(crate) fn meta_len(rows: usize, count: usize, bm: usize) -> usize {
    2 + 4 * max_pick_tiles(rows, count, bm) + rows
}

/// K splits so that low-row decode fills the device.
pub(crate) fn pick_ks(knobs: &Knobs, s: &Coded) -> usize {
    let tune = Tune::of(knobs);
    let blocks = s.k / BLOCK;
    let groups = s.rows * (s.n / BLOCK);
    let most = tune.split_max_groups();
    if blocks <= 1 || groups >= most {
        return 1;
    }
    let goal = tune.split_goal();
    let want = goal.div_ceil(groups.max(1)).min(blocks);
    let mut best = 1;
    for d in 2..=want {
        if blocks.is_multiple_of(d) {
            best = d;
        }
    }
    best
}

fn decode_entry(s: &Coded, book: u32, grouped: bool) -> &'static str {
    match (grouped, s.turned && book == 2) {
        (false, true) => "rocm_pick_pmcgx_t",
        (false, false) => "rocm_pick_gen",
        (true, true) => "rocm_pick_grp_pmcgxt",
        (true, false) => "rocm_pick_grp_gen",
    }
}

fn decode_name(s: &Coded, grouped: bool, ks: usize) -> &'static str {
    match (grouped, ks > 1, s.turned) {
        (false, false, true) => "rocm_picked_trellis_t",
        (false, false, false) => "rocm_picked_trellis",
        (false, true, true) => "rocm_picked_trellis_sk_t",
        (false, true, false) => "rocm_picked_trellis_sk",
        (true, false, true) => "rocm_picked_trellis_grp_t",
        (true, false, false) => "rocm_picked_trellis_grp",
        (true, true, true) => "rocm_picked_trellis_grp_sk_t",
        (true, true, false) => "rocm_picked_trellis_grp_sk",
    }
}

fn prefill_entry(k: &RocmPickedPrefill) -> &'static str {
    match (k.site.turned && k.book == 2, k.bm) {
        (true, 16) => "rocm_pick_pf16_pmcgx",
        (true, 32) => "rocm_pick_pf32_pmcgx",
        (true, 64) => "rocm_pick_pf64_pmcgx",
        (true, _) => "rocm_pick_pf128_pmcgx",
        (false, 16) => "rocm_pick_pf16_gen",
        (false, 32) => "rocm_pick_pf32_gen",
        (false, 64) => "rocm_pick_pf64_gen",
        (false, _) => "rocm_pick_pf128_gen",
    }
}

pub(crate) fn tile_smem(bm: usize) -> usize {
    20 * 1024 + 4 * bm
}

fn tile_key(s: &Coded, bm: usize, ks: usize) -> u64 {
    tessera_lower::load_key((
        s.rows,
        s.n,
        s.k,
        s.count,
        s.repeat,
        s.turned,
        s.post,
        s.form.name(),
        (bm, ks),
    ))
}

/// Appends the reads of the post-op operand.
fn post_reads(s: &Coded, reads: &mut Vec<f64>) {
    if s.post == 1 {
        reads.push((4 * s.n) as f64);
    } else if s.post == 2 || s.post == 4 {
        reads.push((4 * s.rows * s.n) as f64);
    }
}

/// Spreads a load over `ks` K splits of partial outputs.
pub(crate) fn split_load(mut load: Load, s: &Coded, ks: usize) -> Load {
    load.threads *= ks;
    load.trips = ((s.k / BLOCK) / ks).max(1) as f64;
    load.written *= ks as f64;
    load
}

/// Load of one grouped tile. Split tiles skip post-ops.
fn tile_load(s: &Coded, bm: usize, ks: usize, mut reads: Vec<f64>) -> Load {
    if ks == 1 {
        post_reads(s, &mut reads);
    }
    let load = Load {
        threads: (s.n / BLOCK) * max_pick_tiles(s.rows, s.count, bm) * THREADS,
        group: THREADS,
        reads,
        written: (4 * s.rows * s.n) as f64,
        flight: 1024.0,
        group_bytes: tile_smem(bm) as f64,
        ..Load::default()
    };
    split_load(load, s, ks)
}

pub(crate) fn tile_shape(s: &Coded, down: usize, ks: usize) -> Shape {
    Shape::Grid {
        across: (s.n / BLOCK) * ks,
        down,
        threads: THREADS,
    }
}

/// Decode launch: site arguments, cap and split count.
fn decode_launches(
    s: &Coded,
    step: &Step,
    bits: u32,
    book: u32,
    ks: usize,
    down: usize,
) -> Vec<Launch> {
    let mut args = s.args(step, bits, book);
    args.extend([Arg::value(&s.cap), Arg::count(ks)]);
    vec![Launch {
        args,
        shape: tile_shape(s, down, ks),
    }]
}

/// Picked trellis decode, one row per tile, split over K.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.site.form.suffixed(decode_name(&self.site, false, self.ks)),
    sizes = [self.site.rows, self.site.n, self.site.k],
    work = self.site.rows * self.site.n * self.site.k,
    accepts = self.site.accepts(input, form),
    emits = self.site.emits(form),
    needs = rocm_needs(DECODE_SMEM, THREADS, false),
    order = Order::PerConfig,
    source = rocm_source(
        rocm_moe_source(),
        "ROCM_MOE_WAVES",
        self.min_blocks,
        decode_entry(&self.site, self.book, false),
    ),
    launches = decode_launches(&self.site, step, self.bits, self.book, self.ks, self.site.rows),
    load = decode_load,
    load_key = tile_key(&self.site, 0, self.ks),
    unproven,
)]
struct RocmPickedDecode {
    site: Coded,
    bits: u32,
    book: u32,
    ks: usize,
    min_blocks: Option<usize>,
}

fn decode_load(k: &RocmPickedDecode, _: usize) -> Option<Load> {
    let mut load = k.site.load(BLOCK, THREADS);
    load.group_bytes = DECODE_SMEM as f64;
    Some(split_load(load, &k.site, k.ks))
}

/// Expert-grouped picked trellis decode, eight rows per tile.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.site.form.suffixed(decode_name(&self.site, true, self.ks)),
    sizes = [self.site.rows, self.site.n, self.site.k],
    work = self.site.rows * self.site.n * self.site.k,
    accepts = grouped_accepts,
    emits = self.site.emits(form),
    needs = rocm_needs(tile_smem(GROUPED_BM), THREADS, false),
    order = Order::PerConfig,
    source = rocm_source(
        rocm_moe_source(),
        "ROCM_MOE_WAVES",
        self.min_blocks,
        decode_entry(&self.site, self.book, true),
    ),
    launches = decode_launches(&self.site, step, self.bits, self.book, self.ks, max_pick_tiles(self.site.rows, self.site.count, GROUPED_BM)),
    load = grouped_load,
    load_key = tile_key(&self.site, GROUPED_BM, self.ks),
    unproven,
)]
struct RocmPickedGrouped {
    site: Coded,
    bits: u32,
    book: u32,
    ks: usize,
    min_blocks: Option<usize>,
}

fn grouped_accepts(k: &RocmPickedGrouped, input: usize, form: &dyn Stored) -> bool {
    match input {
        2 => form.name() == "f32",
        _ => k.site.accepts(input, form),
    }
}

fn grouped_load(k: &RocmPickedGrouped, _: usize) -> Option<Load> {
    let s = k.site;
    let spread = s.rows * s.count / (s.count + s.rows / 2).max(1);
    let active = spread.max(s.rows.div_ceil(GROUPED_BM));
    let mut reads = vec![
        s.form.bytes(active * s.n * s.k) as f64,
        (4 * (s.rows / s.repeat) * s.k) as f64,
        (4 * meta_len(s.rows, s.count, GROUPED_BM)) as f64,
    ];
    if s.turned {
        reads.push((4 * active * s.k) as f64);
        if k.ks == 1 {
            reads.push((4 * active * s.n) as f64);
        }
    }
    Some(tile_load(&s, GROUPED_BM, k.ks, reads))
}

const PREP_SMEM: usize = 4 * 1024;

/// Grouped-expert WMMA picked trellis matmul for prefill.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.site.form.suffixed(if self.site.turned { "rocm_picked_pf_t" } else { "rocm_picked_pf" }),
    sizes = [self.site.rows, self.site.n, self.site.k],
    work = self.site.rows * self.site.n * self.site.k,
    accepts = prefill_accepts,
    emits = self.site.emits(form),
    needs = rocm_needs(tile_smem(self.bm), THREADS, true),
    order = Order::PerConfig,
    source = rocm_source(
        rocm_moe_source(),
        "ROCM_MOE_WAVES",
        self.min_blocks,
        prefill_entry(self),
    ),
    launches = prefill_launches,
    load = prefill_load,
    load_key = tile_key(&self.site, self.bm, 1),
    unproven,
)]
struct RocmPickedPrefill {
    site: Coded,
    bits: u32,
    book: u32,
    bm: usize,
    min_blocks: Option<usize>,
}

fn prefill_accepts(k: &RocmPickedPrefill, input: usize, form: &dyn Stored) -> bool {
    match input {
        1 => form.name() == k.site.form.name(),
        _ => form.name() == "f32",
    }
}

fn prefill_load(k: &RocmPickedPrefill, _: usize) -> Option<Load> {
    let s = k.site;
    let passes = s.rows.div_ceil(s.count.max(1)).div_ceil(k.bm);
    let mut reads = vec![
        s.form.bytes(s.count * passes * s.n * s.k) as f64,
        (2 * s.rows * s.k) as f64,
        (4 * meta_len(s.rows, s.count, k.bm)) as f64,
    ];
    if s.turned {
        reads.push((4 * s.count * s.n) as f64);
    }
    Some(tile_load(&s, k.bm, 1, reads))
}

fn prefill_launches(k: &RocmPickedPrefill, step: &Step) -> Vec<Launch> {
    let s = k.site;
    let read = |on: bool, i: usize| step.read(if on { i } else { 0 });
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        read(s.turned, 3),
        read(matches!(s.post, 1 | 2 | 4), 4),
        step.out(),
        Arg::count(s.rows),
        Arg::count(s.n),
        Arg::count(s.k),
        Arg::count(s.count),
        Arg::value(&k.bits),
        Arg::value(&k.book),
        Arg::count(usize::from(s.turned)),
        Arg::value(&s.post),
        Arg::value(&s.cap),
    ];
    vec![Launch {
        args,
        shape: tile_shape(&s, max_pick_tiles(s.rows, s.count, k.bm), 1),
    }]
}

/// Pre-rotates active 16-row subtiles into packed WMMA f16 layout.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "rocm_picked_prep",
    sizes = [self.rows, self.k, self.count, self.bm],
    work = self.rows * self.k,
    accepts = prep_accepts,
    emits = f32_only,
    needs = rocm_needs(PREP_SMEM, THREADS, false),
    order = Order::PerConfig,
    source = rocm_source(
        rocm_moe_source(),
        "ROCM_MOE_PREP_WAVES",
        self.min_blocks,
        "rocm_pick_prep",
    ),
    launches = prep_launches,
    load = prep_load,
    load_key = tessera_lower::load_key((
        self.rows,
        self.k,
        self.count,
        self.repeat,
        self.bm,
        self.turned,
    )),
    shared,
    unproven,
)]
pub(crate) struct RocmPickPrep {
    pub(crate) rows: usize,
    pub(crate) k: usize,
    pub(crate) count: usize,
    pub(crate) repeat: usize,
    pub(crate) bm: usize,
    pub(crate) turned: bool,
    pub(crate) min_blocks: Option<usize>,
}

fn prep_accepts(_: &RocmPickPrep, _: usize, form: &dyn Stored) -> bool {
    form.name() == "f32"
}

fn prep_load(p: &RocmPickPrep, _: usize) -> Option<Load> {
    let tiles = max_pick_tiles(p.rows, p.count, p.bm);
    let mut reads = vec![
        (4 * (p.rows / p.repeat) * p.k) as f64,
        (4 * meta_len(p.rows, p.count, p.bm)) as f64,
    ];
    if p.turned {
        reads.push((4 * p.count * p.k) as f64);
    }
    Some(Load {
        threads: (p.k / BLOCK) * tiles * THREADS,
        group: THREADS,
        trips: (p.bm / 16) as f64,
        reads,
        written: (2 * p.rows * p.k) as f64,
        flight: 512.0,
        group_bytes: PREP_SMEM as f64,
        ..Load::default()
    })
}

fn prep_launches(p: &RocmPickPrep, step: &Step) -> Vec<Launch> {
    let shape = Shape::Grid {
        across: p.k / BLOCK,
        down: max_pick_tiles(p.rows, p.count, p.bm),
        threads: THREADS,
    };
    let su = step.read(if p.turned { 2 } else { 0 });
    let args = vec![
        step.read(0),
        step.read(1),
        su,
        step.out(),
        Arg::count(p.rows),
        Arg::count(p.k),
        Arg::count(p.count),
        Arg::count(p.repeat),
        Arg::count(p.bm),
        Arg::count(usize::from(p.turned)),
    ];
    vec![Launch { args, shape }]
}

/// Sums split-K picked partials and applies the rotated epilogue.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "rocm_picked_reduce",
    sizes = [self.site.rows, self.site.n, self.ks],
    work = self.site.rows * self.site.n * self.ks,
    accepts = reduce_accepts,
    emits = self.site.emits(form),
    needs = rocm_needs(0, 32, false),
    order = Order::PerConfig,
    source = rocm_source(
        rocm_moe_source(),
        "ROCM_MOE_RED_WAVES",
        self.min_blocks,
        "rocm_pick_reduce",
    ),
    launches = reduce_launches,
    load = reduce_load,
    load_key = tile_key(&self.site, 0, self.ks),
    unproven,
)]
struct RocmPickReduce {
    site: Coded,
    ks: usize,
    min_blocks: Option<usize>,
}

fn reduce_load(r: &RocmPickReduce, _: usize) -> Option<Load> {
    let s = r.site;
    let out = s.rows * s.n;
    let mut reads = vec![(4 * r.ks * out) as f64, (4 * s.rows) as f64];
    if s.turned {
        reads.push((4 * out) as f64);
    }
    post_reads(&s, &mut reads);
    Some(Load {
        threads: (s.n / BLOCK) * s.rows * 32,
        group: 32,
        trips: r.ks as f64,
        reads,
        written: (4 * out) as f64,
        flight: 256.0,
        ..Load::default()
    })
}

fn reduce_launches(r: &RocmPickReduce, step: &Step) -> Vec<Launch> {
    let s = r.site;
    let shape = Shape::Grid {
        across: s.n / BLOCK,
        down: s.rows,
        threads: 32,
    };
    let sv = step.read(if s.turned { 2 } else { 0 });
    let post = matches!(s.post, 1 | 2 | 4);
    let extra = step.read(if post { 2 + usize::from(s.turned) } else { 0 });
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
        Arg::count(r.ks),
        Arg::count(usize::from(s.turned)),
        Arg::value(&s.post),
        Arg::value(&s.cap),
    ];
    vec![Launch { args, shape }]
}

/// Adds a reduce of the `ks` partials of draft `part`.
fn split_drafts(
    mut drafts: Vec<Draft>,
    site: &Coded,
    reads: &[T],
    part: usize,
    ks: usize,
    red_min_blocks: Option<usize>,
) -> Vec<Draft> {
    if ks == 1 {
        return drafts;
    }
    let mut red_reads = vec![Read::Draft(part), Read::Node(reads[2])];
    if site.turned {
        red_reads.push(Read::Node(reads[4]));
    }
    if matches!(site.post, 1 | 2 | 4) {
        red_reads.push(Read::Node(reads[5]));
    }
    let reduce = RocmPickReduce {
        site: *site,
        ks,
        min_blocks: red_min_blocks,
    };
    drafts.push(Draft::new(reduce, red_reads, site.rows * site.n));
    drafts
}

/// Groups routed row indices by expert into WMMA work tiles.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "rocm_picked_group",
    sizes = [self.rows, self.count, self.bm],
    work = self.rows + self.count,
    accepts = group_accepts,
    emits = f32_only,
    needs = rocm_needs(GROUP_SMEM, THREADS, false),
    order = Order::PerConfig,
    source = Source::rocm(rocm_moe_source(), "rocm_pick_group"),
    launches = pick_group_launches,
    load = pick_group_load,
    shared,
    unproven,
)]
struct RocmPickGroup {
    rows: usize,
    count: usize,
    first: usize,
    bm: usize,
}

fn group_accepts(_: &RocmPickGroup, _: usize, form: &dyn Stored) -> bool {
    form.name() == "u32"
}

fn pick_group_load(g: &RocmPickGroup, _: usize) -> Option<Load> {
    let tiles = max_pick_tiles(g.rows, g.count, g.bm);
    let mut load = group_load(g.rows, tiles, THREADS, GROUP_SMEM);
    load.written = (4 * meta_len(g.rows, g.count, g.bm)) as f64;
    Some(load)
}

fn pick_group_launches(g: &RocmPickGroup, step: &Step) -> Vec<Launch> {
    group_launch(step, [g.rows, g.count, g.first, g.bm], THREADS)
}

/// Groups routed rows into tiles of `bm` rows.
pub(crate) fn group_draft(site: &Coded, ids: T, bm: usize) -> Draft {
    let group = RocmPickGroup {
        rows: site.rows,
        count: site.count,
        first: site.first,
        bm,
    };
    Draft::new(
        group,
        [Read::Node(ids)],
        meta_len(site.rows, site.count, bm),
    )
}

/// Grouped prefill tile height, if the grouped path fits.
pub(crate) fn prefill_bm(site: &Coded) -> Option<usize> {
    if site.count > MAX_GROUP_EXPERTS || site.rows < 64 || site.rows < site.count * 6 {
        return None;
    }
    let over = |times: usize| site.rows > site.count * times;
    Some(if over(48) {
        128
    } else if over(24) {
        64
    } else if over(10) {
        32
    } else {
        16
    })
}

/// Matches rotated or plain picked trellis matmuls on ROCm.
fn propose_rocm(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (site, reads) = Coded::find_capped(tree, at, BLOCK)?;
    if site.any_bf16() {
        return None;
    }
    let name = site.form.name();
    let (bits, book) = parse_form(name).or_else(|| parse_mix_form(name).map(|b| (0, b)))?;
    if let Some(glu) = crate::moe_glu::propose_glu(tree, &site, &reads, bits, book) {
        return Some(glu);
    }
    let tune = Tune::at(&tree.knobs, plan_target(tree, site.rows));
    let min_blocks = tune.waves_per_eu();
    let prep_blk = tune.prep_waves_per_eu();
    let red_blk = tune.reduce_waves_per_eu();
    if let Some(bm) = prefill_bm(&site) {
        let kernel = RocmPickedPrefill {
            site,
            bits,
            book,
            bm,
            min_blocks,
        };
        let prep = RocmPickPrep {
            rows: site.rows,
            k: site.k,
            count: site.count,
            repeat: site.repeat,
            bm,
            turned: site.turned,
            min_blocks: prep_blk,
        };
        let mut prep_reads = vec![Read::Node(reads[0]), Read::Draft(0)];
        if site.turned {
            prep_reads.push(Read::Node(reads[3]));
        }
        let mut pf_reads = vec![Read::Draft(1), Read::Node(reads[1]), Read::Draft(0)];
        if site.turned {
            pf_reads.push(Read::Node(reads[4]));
        }
        if matches!(site.post, 1 | 2 | 4) {
            pf_reads.push(Read::Node(reads[5]));
        }
        return Some(vec![
            group_draft(&site, reads[2], bm),
            Draft::new(
                prep,
                prep_reads,
                max_pick_subtiles(site.rows, site.count) * 8 * site.k,
            ),
            Draft::new(kernel, pf_reads, site.rows * site.n),
        ]);
    }
    let ks = pick_ks(&tree.knobs, &site);
    let len = ks * site.rows * site.n;
    if site.count <= MAX_GROUP_EXPERTS && site.rows >= 16 {
        let kernel = RocmPickedGrouped {
            site,
            bits,
            book,
            ks,
            min_blocks,
        };
        let mut grp_reads: Vec<Read> = reads.iter().copied().map(Read::Node).collect();
        grp_reads[2] = Read::Draft(0);
        let drafts = vec![
            group_draft(&site, reads[2], GROUPED_BM),
            Draft::new(kernel, grp_reads, len),
        ];
        return Some(split_drafts(drafts, &site, &reads, 1, ks, red_blk));
    }
    let kernel = RocmPickedDecode {
        site,
        bits,
        book,
        ks,
        min_blocks,
    };
    let drafts = vec![Draft::new(kernel, reads.iter().copied(), len)];
    Some(split_drafts(drafts, &site, &reads, 0, ks, red_blk))
}

rocm_rule!("rocm_picked_trellis", propose_rocm);
