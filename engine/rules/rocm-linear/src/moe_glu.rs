//! Rotated PMCGX picked trellis gate, up and SwiGLU fusion.

use crate::moe::{
    DECODE_SMEM, GROUPED_BM, MAX_GROUP_EXPERTS, MOE_LOCAL, RocmPickPrep, group_draft,
    max_pick_subtiles, max_pick_tiles, meta_len, pick_ks, prefill_bm, split_load, tile_shape,
    tile_smem,
};
use crate::{plan_target, reduce_accepts, rocm_source};
use tessera_graph::Order;
use tessera_linear::io::{BLOCK, THREADS, rocm_needs};
use tessera_lower::form::Load as Stored;
use tessera_lower::sites::Coded;
use tessera_lower::{Arg, Draft, Kernel, Launch, Load, Read, Shape, Step, T, Tree};
use tessera_mem::trellis::{parse_form, parse_mix_form};

const ROCM_GLU: &str = include_str!("moe_glu.cu");

tessera_device::device_module!(pub(crate) rocm_glu_source = Rocm("rocm_glu.kernel", ROCM_GLU, MOE_LOCAL));

tessera_lower::knob_table! {
    kernel "rocm_picked_glu";
    waves_per_eu, knob 1..=16, unset;
    reduce_waves_per_eu, knob 1..=16, unset;
}

fn glu_name(bm: usize, ks: usize) -> &'static str {
    match (bm, ks > 1) {
        (0, false) => "rocm_picked_glu_t",
        (0, true) => "rocm_picked_glu_sk_t",
        (GROUPED_BM, false) => "rocm_picked_glu_grp_t",
        (GROUPED_BM, true) => "rocm_picked_glu_grp_sk_t",
        _ => "rocm_picked_glu_pf_t",
    }
}

fn glu_entry(bm: usize) -> &'static str {
    match bm {
        0 => "rocm_pick_glu_pmcgxt",
        GROUPED_BM => "rocm_pick_glu_grpt",
        16 => "rocm_pick_glu_pf16_pmcgx",
        _ => "rocm_pick_glu_pf32_pmcgx",
    }
}

fn glu_smem(bm: usize) -> usize {
    if bm == 0 { DECODE_SMEM } else { tile_smem(bm) }
}

/// Gate with SiLU, up, and their product per expert.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.gate.form.suffixed(glu_name(self.bm, self.ks)),
    sizes = [self.gate.rows, self.gate.n, self.gate.k],
    work = 2 * self.gate.rows * self.gate.n * self.gate.k,
    accepts = glu_accepts,
    emits = self.gate.emits(form),
    needs = rocm_needs(glu_smem(self.bm), THREADS, self.bm > GROUPED_BM),
    order = Order::PerConfig,
    source = rocm_source(
        rocm_glu_source(),
        "ROCM_GLU_WAVES",
        self.min_blocks,
        glu_entry(self.bm),
    ),
    launches = glu_launches,
    load = glu_load,
    load_key = tessera_lower::load_key((
        self.gate.rows,
        self.gate.n,
        self.gate.k,
        self.gate.count,
        self.gate.repeat,
        (self.gate.post, self.up.post),
        (self.gate.form.name(), self.up.form.name()),
        (self.bm, self.ks),
    )),
    unproven,
)]
struct RocmPickGlu {
    gate: Coded,
    up: Coded,
    gbits: u32,
    ubits: u32,
    bm: usize,
    ks: usize,
    min_blocks: Option<usize>,
}

/// Input slot of the gate weight, before the up weight.
fn weight_at(bm: usize) -> usize {
    if bm > GROUPED_BM { 2 } else { 1 }
}

fn glu_accepts(k: &RocmPickGlu, input: usize, form: &dyn Stored) -> bool {
    let at = weight_at(k.bm);
    let want = match input {
        i if i == at => k.gate.form.name(),
        i if i == at + 1 => k.up.form.name(),
        3 if k.bm == 0 => "u32",
        _ => "f32",
    };
    form.name() == want
}

fn glu_load(k: &RocmPickGlu, _: usize) -> Option<Load> {
    let s = k.gate;
    let (w_elems, x_bytes) = if k.bm == 0 {
        (s.rows * s.n * s.k, 4 * (s.rows / s.repeat) * s.k)
    } else if k.bm == GROUPED_BM {
        let spread = s.rows * s.count / (s.count + s.rows / 2).max(1);
        let active = spread.max(s.rows.div_ceil(GROUPED_BM));
        (active * s.n * s.k, 4 * (s.rows / s.repeat) * s.k)
    } else {
        let passes = s.rows.div_ceil(s.count.max(1)).div_ceil(k.bm);
        (s.count * passes * s.n * s.k, 4 * s.rows * s.k)
    };
    let w_bytes = s.form.bytes(w_elems) + k.up.form.bytes(w_elems);
    let (tiles, meta) = if k.bm == 0 {
        (s.rows, s.rows)
    } else {
        let meta = meta_len(s.rows, s.count, k.bm);
        (max_pick_tiles(s.rows, s.count, k.bm), meta)
    };
    let load = Load {
        threads: (s.n / BLOCK) * tiles * THREADS,
        group: THREADS,
        reads: vec![w_bytes as f64, x_bytes as f64, (4 * meta) as f64],
        written: (8 * s.rows * s.n) as f64,
        flight: 1024.0,
        group_bytes: glu_smem(k.bm) as f64,
        ..Load::default()
    };
    let mut load = split_load(load, &s, k.ks);
    load.trips *= 2.0;
    load.trip.fresh = 1.0;
    Some(load)
}

fn glu_launches(k: &RocmPickGlu, step: &Step) -> Vec<Launch> {
    let (g, u) = (k.gate, k.up);
    let reads = if k.bm > GROUPED_BM { 7 } else { 8 };
    let mut args: Vec<Arg> = (0..reads).map(|i| step.read(i)).collect();
    args.extend([
        step.out(),
        Arg::count(g.rows),
        Arg::count(g.n),
        Arg::count(g.k),
    ]);
    args.push(Arg::count(g.count));
    if k.bm <= GROUPED_BM {
        args.extend([Arg::count(g.repeat), Arg::count(g.first)]);
    }
    args.extend([Arg::value(&k.gbits), Arg::value(&k.ubits)]);
    args.extend([Arg::value(&g.post), Arg::value(&g.cap)]);
    args.extend([Arg::value(&u.post), Arg::value(&u.cap)]);
    if k.bm <= GROUPED_BM {
        args.push(Arg::count(k.ks));
    }
    let down = if k.bm == 0 {
        g.rows
    } else {
        max_pick_tiles(g.rows, g.count, k.bm)
    };
    vec![Launch {
        args,
        shape: tile_shape(&g, down, k.ks),
    }]
}

/// Sums split-K gate and up partials and applies SwiGLU.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "rocm_picked_glu_reduce",
    sizes = [self.gate.rows, self.gate.n, self.ks],
    work = 2 * self.ks * self.gate.rows * self.gate.n,
    accepts = reduce_accepts,
    emits = self.gate.emits(form),
    needs = rocm_needs(0, 32, false),
    order = Order::PerConfig,
    source = rocm_source(
        rocm_glu_source(),
        "ROCM_GLU_RED_WAVES",
        self.min_blocks,
        "rocm_pick_glu_reduce",
    ),
    launches = glu_red_launches,
    load = glu_red_load,
    unproven,
)]
struct RocmPickGluReduce {
    gate: Coded,
    up: Coded,
    ks: usize,
    min_blocks: Option<usize>,
}

fn glu_red_load(r: &RocmPickGluReduce, _: usize) -> Option<Load> {
    let s = r.gate;
    let out = s.rows * s.n;
    Some(Load {
        threads: (s.n / BLOCK) * s.rows * 32,
        group: 32,
        trips: r.ks as f64,
        reads: vec![(8 * r.ks * out) as f64, (4 * s.rows) as f64],
        written: (4 * out) as f64,
        flight: 256.0,
        ..Load::default()
    })
}

fn glu_red_launches(r: &RocmPickGluReduce, step: &Step) -> Vec<Launch> {
    let (g, u) = (r.gate, r.up);
    let mut args: Vec<Arg> = (0..4).map(|i| step.read(i)).collect();
    args.extend([step.out(), Arg::count(g.rows), Arg::count(g.n)]);
    args.extend([Arg::count(g.count), Arg::count(g.first), Arg::count(r.ks)]);
    args.extend([Arg::value(&g.post), Arg::value(&g.cap)]);
    args.extend([Arg::value(&u.post), Arg::value(&u.cap)]);
    let shape = Shape::Grid {
        across: g.n / BLOCK,
        down: g.rows,
        threads: 32,
    };
    vec![Launch { args, shape }]
}

/// The up site of `gate` with shared inputs and routing.
fn up_site(tree: &Tree, gate: &Coded, greads: &[T]) -> Option<(Coded, Vec<T>, u32)> {
    let other = *greads.get(5)?;
    if tree.root(other) {
        return None;
    }
    let (up, ureads) = Coded::find_capped(tree, other, BLOCK)?;
    if !up.turned || up.any_bf16() || !matches!(up.post, 0 | 3) {
        return None;
    }
    let name = up.form.name();
    let (ubits, ubook) = parse_form(name).or_else(|| parse_mix_form(name).map(|b| (0, b)))?;
    let same = ubook == 2
        && greads[0] == ureads[0]
        && greads[2] == ureads[2]
        && (gate.rows, gate.n, gate.k) == (up.rows, up.n, up.k)
        && (gate.count, gate.repeat, gate.first) == (up.count, up.repeat, up.first);
    same.then_some((up, ureads, ubits))
}

/// Fuses a rotated PMCGX gate, SwiGLU and up matmul.
pub(crate) fn propose_glu(
    tree: &Tree,
    gate: &Coded,
    greads: &[T],
    gbits: u32,
    gbook: u32,
) -> Option<Vec<Draft>> {
    if !gate.turned || gbook != 2 || !matches!(gate.post, 2 | 4) {
        return None;
    }
    let (up, ureads, ubits) = up_site(tree, gate, greads)?;
    let target = plan_target(tree, gate.rows);
    let tune = Tune::at(&tree.knobs, target);
    let min_blocks = tune.waves_per_eu();
    let red_blk = tune.reduce_waves_per_eu();
    let prep_blk = crate::moe::Tune::at(&tree.knobs, target).prep_waves_per_eu();
    let node = |i: &[T], at: usize| Read::Node(i[at]);
    let glu = |bm, ks| RocmPickGlu {
        gate: *gate,
        up,
        gbits,
        ubits,
        bm,
        ks,
        min_blocks,
    };
    let len = gate.rows * gate.n;
    if let Some(bm) = prefill_bm(gate) {
        // Taller tiles keep the cached E4M3 prefill.
        if bm > 32 {
            return None;
        }
        let prep = |su: Read| {
            let prep = RocmPickPrep {
                rows: gate.rows,
                k: gate.k,
                count: gate.count,
                repeat: gate.repeat,
                bm,
                turned: true,
                min_blocks: prep_blk,
            };
            let reads = [node(greads, 0), Read::Draft(0), su];
            Draft::new(
                prep,
                reads,
                max_pick_subtiles(gate.rows, gate.count) * 8 * gate.k,
            )
        };
        let reads = [
            Read::Draft(1),
            Read::Draft(2),
            node(greads, 1),
            node(&ureads, 1),
            Read::Draft(0),
            node(greads, 4),
            node(&ureads, 4),
        ];
        return Some(vec![
            group_draft(gate, greads[2], bm),
            prep(node(greads, 3)),
            prep(node(&ureads, 3)),
            Draft::new(glu(bm, 1), reads, len),
        ]);
    }
    let grouped = gate.count <= MAX_GROUP_EXPERTS && gate.rows >= 16;
    let bm = if grouped { GROUPED_BM } else { 0 };
    let ks = pick_ks(&tree.knobs, gate);
    let ids = if grouped {
        Read::Draft(0)
    } else {
        node(greads, 2)
    };
    let reads = [
        node(greads, 0),
        node(greads, 1),
        node(&ureads, 1),
        ids,
        node(greads, 3),
        node(greads, 4),
        node(&ureads, 3),
        node(&ureads, 4),
    ];
    let mut drafts = Vec::new();
    if grouped {
        drafts.push(group_draft(gate, greads[2], GROUPED_BM));
    }
    let part = drafts.len();
    drafts.push(Draft::new(
        glu(bm, ks),
        reads,
        if ks > 1 { 2 * ks } else { 1 } * len,
    ));
    if ks > 1 {
        let reduce = RocmPickGluReduce {
            gate: *gate,
            up,
            ks,
            min_blocks: red_blk,
        };
        let reads = [
            Read::Draft(part),
            node(greads, 2),
            node(greads, 4),
            node(&ureads, 4),
        ];
        drafts.push(Draft::new(reduce, reads, len));
    }
    Some(drafts)
}
