//! CUDA picked trellis matmul for MoE experts.

use super::trellis_source_with;
use crate::{Backend, cuda_rule, io_defs, needs};
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::sites::Coded;
use tessera_lower::{Arg, Draft, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Tree};
use tessera_mem::trellis::{parse_form, parse_mix_form};

const BLOCK: usize = 128;
const THREADS: usize = 256;
const SMEM: usize = 4096 * 4;
const PF_SMEM: usize = SMEM + 128;

tessera_lower::knob!("picked_trellis", "chunk", 1, 4);
tessera_lower::knob!("picked_trellis", "min_blocks", 1, 16);
tessera_lower::knob!("picked_trellis", "gen_min_blocks", 1, 16);

fn max_tiles(rows: usize, count: usize, bm: usize) -> usize {
    rows / bm + count + 1
}

fn meta_len(rows: usize, count: usize, bm: usize) -> usize {
    1 + 3 * max_tiles(rows, count, bm) + rows + 2 * (count + 1)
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
    let pmcgx = k.site.turned && k.book == 2;
    match (k.bm, pmcgx, k.bits) {
        (Some(16), true, 3) => "ptr_pf2_t",
        (Some(16), true, 4) => "ptr_pf2_k4_t",
        (Some(16), true, _) => "ptr_pf2_pmcgx_t",
        (Some(16), false, _) => "ptr_pf2_gen",
        (Some(_), true, 3) => "ptr_pf4_t",
        (Some(_), true, 4) => "ptr_pf4_k4_t",
        (Some(_), true, _) => "ptr_pf4_pmcgx_t",
        (Some(_), false, _) => "ptr_pf4_gen",
        (None, true, 3) => "ptr_k3_pmcgx_t",
        (None, true, 4) => "ptr_k4_pmcgx_t",
        (None, true, _) => "ptr_pmcgx_t",
        (None, false, _) => "ptr_gen",
    }
}

fn picked_source(k: &PickedTrellis) -> Source {
    let entry = entry_name(k);
    let mut defs = Vec::new();
    if k.bm.is_none() {
        if let Some(c) = k.chunk {
            defs.push(("PTR_CHUNK", c as usize));
        }
        if entry != "ptr_gen" {
            if let Some(mb) = k.min_blocks {
                defs.push(("PTR_K3_MIN_BLOCKS", mb as usize));
            }
        } else if let Some(mb) = k.gen_min_blocks {
            defs.push(("PTR_GEN_MIN_BLOCKS", mb as usize));
        }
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
        (self.site.x_bf16, self.site.y_bf16, self.site.o_bf16, self.bm),
    )),
    unproven,
)]
/// Picked trellis matmul over the experts each row selects.
struct PickedTrellis {
    site: Coded,
    bits: u32,
    book: u32,
    bm: Option<usize>,
    chunk: Option<u32>,
    min_blocks: Option<u32>,
    gen_min_blocks: Option<u32>,
}

fn picked_needs(grouped: bool) -> Needs {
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
    let passes = s.rows.div_ceil(s.count.max(1)).div_ceil(bm);
    let mut load = s.load(BLOCK, THREADS);
    load.threads = (s.n / BLOCK) * tiles * THREADS;
    load.reads[0] = s.form.bytes(s.count * passes * s.n * s.k) as f64;
    load.reads[2] = (4 * meta_len(s.rows, s.count, bm)) as f64;
    if s.turned {
        load.reads[3] = (4 * s.count * passes * s.k) as f64;
        load.reads[4] = (4 * s.count * passes * s.n) as f64;
    }
    load.group_bytes = PF_SMEM as f64;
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
    vec![Launch {
        args: k.site.args(step, k.bits, k.book),
        shape,
    }]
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
    needs = needs(Backend::Cuda, 0, THREADS),
    order = Order::PerConfig,
    source = trellis_source_with("ptr_group", []),
    launches = group_launches,
    load = group_load,
    load_key = tessera_lower::load_key((self.rows, self.count, self.first, self.bm)),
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

/// Matches rotated or plain picked trellis MoE matmuls.
fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (site, reads) = Coded::find(tree, at, BLOCK)?;
    let name = site.form.name();
    let (bits, book) = parse_form(name).or_else(|| parse_mix_form(name).map(|b| (0, b)))?;
    let grouped = site.rows >= 64 && site.rows >= site.count * 2;
    let bm = grouped.then(|| if site.rows > site.count * 16 { 32 } else { 16 });
    let kernel = PickedTrellis {
        site,
        bits,
        book,
        bm,
        chunk: tree.knobs.get("picked_trellis", "chunk").map(|v| v as u32),
        min_blocks: tree
            .knobs
            .get("picked_trellis", "min_blocks")
            .map(|v| v as u32),
        gen_min_blocks: tree
            .knobs
            .get("picked_trellis", "gen_min_blocks")
            .map(|v| v as u32),
    };
    if let Some(bm) = bm {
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
    Some(vec![Draft::new(kernel, reads, site.rows * site.n)])
}

cuda_rule!("picked_trellis", propose);
