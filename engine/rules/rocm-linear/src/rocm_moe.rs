//! RDNA 3/3.5 ROCm picked trellis matmul for MoE experts.

use std::sync::OnceLock;
use tessera_device::{Backend, f32_only, flatten_for, rocm_rule};
use tessera_device_linear::{BLOCK, THREADS, rocm_needs};
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::sites::Coded;
use tessera_lower::{Arg, Draft, Kernel, Launch, Load, Read, Shape, Source, Step, T, Tree};
use tessera_mem::trellis::{parse_form, parse_mix_form};

pub(crate) const ROCM_SMEM: usize = 17 * 1024;
pub(crate) const MAX_GROUP_EXPERTS: usize = 2047;
const GROUP_SMEM: usize = (MAX_GROUP_EXPERTS + 1) * 2 * 4;
const ROCM_MOE: &str = include_str!("rocm_moe.cu");

pub(crate) fn rocm_moe_source() -> &'static str {
    static ROCM: OnceLock<&'static str> = OnceLock::new();
    ROCM.get_or_init(|| flatten_for(Backend::Rocm, "rocm_moe.kernel", ROCM_MOE))
}

pub(crate) fn max_pick_tiles(rows: usize, count: usize, bm: usize) -> usize {
    rows.min(rows / bm + count + 1)
}

pub(crate) fn max_pick_subtiles(rows: usize, count: usize) -> usize {
    rows.min(rows / 16 + count)
}

pub(crate) fn meta_len(rows: usize, count: usize, bm: usize) -> usize {
    2 + 4 * max_pick_tiles(rows, count, bm) + rows
}

pub(crate) fn pick_ks(rows: usize, n: usize, k: usize, bm: usize) -> usize {
    let ibs = k / BLOCK;
    let groups = rows * (n / BLOCK);
    if bm >= 16 || ibs <= 1 || groups >= 256 {
        return 1;
    }
    let want = 400usize.div_ceil(groups.max(1)).min(ibs).min(8);
    let mut best = 1;
    for d in 2..=want {
        if ibs.is_multiple_of(d) {
            best = d;
        }
    }
    best
}

fn picked_name(bm: usize, ks: usize, turned: bool) -> &'static str {
    match (bm, ks > 1, turned) {
        (0, false, true) => "rocm_picked_trellis_t",
        (0, false, false) => "rocm_picked_trellis",
        (0, true, true) => "rocm_picked_trellis_sk_t",
        (0, true, false) => "rocm_picked_trellis_sk",
        (8, false, true) => "rocm_picked_trellis_grp_t",
        (8, false, false) => "rocm_picked_trellis_grp",
        (8, true, true) => "rocm_picked_trellis_grp_sk_t",
        (8, true, false) => "rocm_picked_trellis_grp_sk",
        (_, _, true) => "rocm_picked_pf_t",
        (_, _, false) => "rocm_picked_pf",
    }
}

fn rocm_entry(k: &RocmPickedTrellis) -> &'static str {
    match (k.site.turned && k.book == 2, k.bm) {
        (true, 0) => "rocm_pick_pmcgx_t",
        (false, 0) => "rocm_pick_gen",
        (true, 8) => "rocm_pick_grp_pmcgx_t",
        (false, 8) => "rocm_pick_grp_gen",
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

fn rocm_smem(bm: usize) -> usize {
    if bm == 0 {
        ROCM_SMEM
    } else {
        20 * 1024 + 4 * bm
    }
}

const PREP_SMEM: usize = 4 * 1024;

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.site.form.suffixed(picked_name(self.bm, self.ks, self.site.turned)),
    sizes = [self.site.rows, self.site.n, self.site.k],
    work = self.site.rows * self.site.n * self.site.k,
    accepts = picked_accepts,
    emits = self.site.emits(form),
    needs = rocm_needs(rocm_smem(self.bm), THREADS, self.bm >= 16),
    order = Order::PerConfig,
    source = Source::rocm(rocm_moe_source(), rocm_entry(self)),
    launches = launches,
    load = load,
    load_key = tessera_lower::load_key((
        self.site.rows,
        self.site.n,
        self.site.k,
        self.site.repeat,
        self.site.turned,
        self.site.post,
        self.site.form.name(),
        self.bm,
        self.ks,
    )),
    unproven,
)]
struct RocmPickedTrellis {
    site: Coded,
    bits: u32,
    book: u32,
    bm: usize,
    ks: usize,
}

fn picked_accepts(k: &RocmPickedTrellis, input: usize, form: &dyn Stored) -> bool {
    if k.bm >= 16 {
        return match input {
            1 => form.name() == k.site.form.name(),
            _ => form.name() == "f32",
        };
    }
    if k.bm == 8 && input == 2 {
        return form.name() == "f32";
    }
    k.site.accepts(input, form)
}

fn load(k: &RocmPickedTrellis, _: usize) -> Option<Load> {
    let s = k.site;
    if k.bm == 0 {
        let mut l = s.load(BLOCK, THREADS);
        l.group_bytes = ROCM_SMEM as f64;
        if k.ks > 1 {
            l.threads *= k.ks;
            l.trips = ((s.k / BLOCK) / k.ks).max(1) as f64;
            l.written *= k.ks as f64;
        }
        return Some(l);
    }
    let tiles = max_pick_tiles(s.rows, s.count, k.bm);
    let out = s.rows * s.n;
    let mut reads = if k.bm == 8 {
        let active = (s.rows * s.count / (s.count + s.rows / 2).max(1)).max(s.rows.div_ceil(8));
        let mut r = vec![
            s.form.bytes(active * s.n * s.k) as f64,
            (4 * (s.rows / s.repeat) * s.k) as f64,
            (4 * meta_len(s.rows, s.count, k.bm)) as f64,
        ];
        if s.turned {
            r.push((4 * active * s.k) as f64);
            if k.ks == 1 {
                r.push((4 * active * s.n) as f64);
            }
        }
        r
    } else {
        let passes = s.rows.div_ceil(s.count.max(1)).div_ceil(k.bm);
        let mut r = vec![
            s.form.bytes(s.count * passes * s.n * s.k) as f64,
            (2 * s.rows * s.k) as f64,
            (4 * meta_len(s.rows, s.count, k.bm)) as f64,
        ];
        if s.turned {
            r.push((4 * s.count * s.n) as f64);
        }
        r
    };
    if k.ks == 1 {
        if s.post == 1 {
            reads.push((4 * s.n) as f64);
        } else if s.post == 2 || s.post == 4 {
            reads.push((4 * out) as f64);
        }
    }
    Some(Load {
        threads: (s.n / BLOCK) * k.ks * tiles * THREADS,
        group: THREADS,
        trips: ((s.k / BLOCK) / k.ks).max(1) as f64,
        reads,
        written: (4 * k.ks * out) as f64,
        flight: 1024.0,
        group_bytes: rocm_smem(k.bm) as f64,
        ..Load::default()
    })
}

fn launches(k: &RocmPickedTrellis, step: &Step) -> Vec<Launch> {
    let down = if k.bm > 0 {
        max_pick_tiles(k.site.rows, k.site.count, k.bm)
    } else {
        k.site.rows
    };
    let shape = Shape::Grid {
        across: (k.site.n / BLOCK) * k.ks,
        down,
        threads: THREADS,
    };
    let mut args = if k.bm >= 16 {
        let s = k.site;
        let read = |on: bool, i: usize| step.read(if on { i } else { 0 });
        vec![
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
        ]
    } else {
        k.site.args(step, k.bits, k.book)
    };
    args.push(Arg::value(&k.site.cap));
    if k.bm < 16 {
        args.push(Arg::count(k.ks));
    }
    vec![Launch { args, shape }]
}

/// Reduces split-K picked partials and applies rotated epilogue.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "rocm_picked_reduce",
    sizes = [self.site.rows, self.site.n, self.ks],
    work = self.site.rows * self.site.n * self.ks,
    accepts = reduce_accepts,
    emits = self.site.emits(form),
    needs = rocm_needs(0, 32, false),
    order = Order::PerConfig,
    source = Source::rocm(rocm_moe_source(), "rocm_pick_reduce"),
    launches = reduce_launches,
    load = reduce_load,
    load_key = tessera_lower::load_key((
        self.site.rows,
        self.site.n,
        self.site.count,
        self.site.turned,
        self.site.post,
        self.ks,
    )),
    unproven,
)]
struct RocmPickReduce {
    site: Coded,
    ks: usize,
}

fn reduce_accepts(_: &RocmPickReduce, input: usize, form: &dyn Stored) -> bool {
    if input == 1 {
        return form.name() == "u32";
    }
    form.name() == "f32"
}

fn reduce_load(r: &RocmPickReduce, _: usize) -> Option<Load> {
    let s = r.site;
    let out = s.rows * s.n;
    let mut reads = vec![(4 * r.ks * out) as f64, (4 * s.rows) as f64];
    if s.turned {
        reads.push((4 * out) as f64);
    }
    if s.post == 1 {
        reads.push((4 * s.n) as f64);
    } else if s.post == 2 || s.post == 4 {
        reads.push((4 * out) as f64);
    }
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
    let extra = step.read(if matches!(s.post, 1 | 2 | 4) { 3 } else { 0 });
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
    source = Source::rocm(rocm_moe_source(), "rocm_pick_prep"),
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
struct RocmPickPrep {
    rows: usize,
    k: usize,
    count: usize,
    repeat: usize,
    bm: usize,
    turned: bool,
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
    launches = group_launches,
    load = group_load,
    shared,
    unproven,
)]
pub(crate) struct RocmPickGroup {
    pub(crate) rows: usize,
    pub(crate) count: usize,
    pub(crate) first: usize,
    pub(crate) bm: usize,
}

fn group_accepts(_: &RocmPickGroup, _: usize, form: &dyn Stored) -> bool {
    form.name() == "u32"
}

fn group_load(g: &RocmPickGroup, _: usize) -> Option<Load> {
    Some(Load {
        threads: THREADS,
        group: THREADS,
        trips: g.rows.div_ceil(THREADS) as f64,
        reads: vec![(4 * g.rows) as f64],
        written: (4 * meta_len(g.rows, g.count, g.bm)) as f64,
        flight: 64.0,
        group_bytes: GROUP_SMEM as f64,
        ..Load::default()
    })
}

fn group_launches(g: &RocmPickGroup, step: &Step) -> Vec<Launch> {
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

/// Matches rotated or plain picked trellis matmuls on ROCm.
fn propose_rocm(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (site, reads) = Coded::find_capped(tree, at, BLOCK)?;
    if site.any_bf16() {
        return None;
    }
    let name = site.form.name();
    let (bits, book) = parse_form(name).or_else(|| parse_mix_form(name).map(|b| (0, b)))?;
    if let Some(glu) = crate::rocm_moe_glu::try_propose_glu(tree, site, &reads, bits, book) {
        return Some(glu);
    }
    let mut kernel = RocmPickedTrellis {
        site,
        bits,
        book,
        bm: 0,
        ks: 1,
    };
    if site.count <= MAX_GROUP_EXPERTS && site.rows >= 64 && site.rows >= site.count * 6 {
        let bm = if site.rows > site.count * 48 {
            128
        } else if site.rows > site.count * 24 {
            64
        } else if site.rows > site.count * 10 {
            32
        } else {
            16
        };
        kernel.bm = bm;
        let mlen = meta_len(site.rows, site.count, bm);
        let pre_len = max_pick_subtiles(site.rows, site.count) * 8 * site.k;
        let group = RocmPickGroup {
            rows: site.rows,
            count: site.count,
            first: site.first,
            bm,
        };
        let prep = RocmPickPrep {
            rows: site.rows,
            k: site.k,
            count: site.count,
            repeat: site.repeat,
            bm,
            turned: site.turned,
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
            Draft::new(group, [Read::Node(reads[2])], mlen),
            Draft::new(prep, prep_reads, pre_len),
            Draft::new(kernel, pf_reads, site.rows * site.n),
        ]);
    }
    let reduce_draft = |part: usize, ks: usize| {
        let mut red_reads = vec![Read::Draft(part), Read::Node(reads[2])];
        if site.turned {
            red_reads.push(Read::Node(reads[4]));
        }
        if matches!(site.post, 1 | 2 | 4) {
            red_reads.push(Read::Node(reads[5]));
        }
        Draft::new(RocmPickReduce { site, ks }, red_reads, site.rows * site.n)
    };
    if site.count <= MAX_GROUP_EXPERTS && site.rows >= 16 {
        let bm = 8;
        let ks = pick_ks(site.rows, site.n, site.k, bm);
        kernel.bm = bm;
        kernel.ks = ks;
        let mlen = meta_len(site.rows, site.count, bm);
        let group = RocmPickGroup {
            rows: site.rows,
            count: site.count,
            first: site.first,
            bm,
        };
        let mut grp_reads: Vec<Read> = reads.iter().copied().map(Read::Node).collect();
        grp_reads[2] = Read::Draft(0);
        let mut drafts = vec![
            Draft::new(group, [Read::Node(reads[2])], mlen),
            Draft::new(kernel, grp_reads, ks * site.rows * site.n),
        ];
        if ks > 1 {
            drafts.push(reduce_draft(1, ks));
        }
        return Some(drafts);
    }
    let ks = pick_ks(site.rows, site.n, site.k, 0);
    kernel.ks = ks;
    let red = (ks > 1).then(|| reduce_draft(0, ks));
    let mut drafts = vec![Draft::new(kernel, reads, ks * site.rows * site.n)];
    if let Some(d) = red {
        drafts.push(d);
    }
    Some(drafts)
}

rocm_rule!("rocm_picked_trellis", propose_rocm);
