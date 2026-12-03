//! Fused CUDA prefill 2-projection ReLU^2 rotated trellis MoE.

use super::{
    R2_HAS_SIGNS_IN, R2_HAS_SIGNS_OUT, R2_INNER_BF16, R2_OUT_BF16, R2_RELU_BF16, R2_SIGNS_IN_BF16,
    R2_SIGNS_OUT_BF16, R2_UP_Y_BF16, R2_X_BF16, R2_X_ROUND_BF16, decode_max_rows,
    match_relu2_chain,
};
use crate::moe::{BLOCK, THREADS};
use crate::moe_decode::MoeGroup;
use crate::{cuda_rule, dtr_needs, f32_only, is_k2_form, max_tiles, meta_len, pre_len};
use tessera_graph::{Op, Order, Select, Stage};
use tessera_linear::io::x_accepts;
use tessera_lower::form::Load as Stored;
use tessera_lower::{Arg, Draft, Kernel, Launch, Load, Read, Shape, Source, Step, T, Term, Tree};

const MOE_RELU2_PF: &str = include_str!("prefill.cu");
const R2_SKIP_ZERO: u32 = 1 << 4;
const R2_DN_SPLIT_HALF: u32 = 1 << 5;

const PF_PREP_MX8_SMEM: usize = 8 * 272 * 4 + 512;
const PF_PREP_F16_SMEM: usize = 4 * 512 * 4 + 512;
const PF_UP_K2_MX8_SMEM: usize = 21_248;
const PF_DN_K2_MX8_SMEM: usize = 17_472;
const PF_K2_F16_SMEM: usize = 36_992;
const PF_K3_SMEM: usize = 39_040;
const PF_K4_SMEM: usize = 42_560;
const PF16_UP_K2_SMEM: usize = 34_816;
const PF16_DN_K2_SMEM: usize = 34_880;
const PF16_K3_SMEM: usize = 41_088;
const PF16_K4_SMEM: usize = 43_136;

tessera_device::device_module!(
    pub(crate) moe_relu2_pf_source,
    pub(crate) moe_relu2_pf_source_with = Cuda("moe_relu2_pf.kernel", MOE_RELU2_PF)
);

tessera_lower::knob_table! {
    kernel "picked_trellis_relu2_prefill" as PrefillRelu2Tune;
    dual_ob = 1, knob 0..=1;
    bm, knob 64..=128, unset;
    bm128_rows_per_expert = 32, knob 1..=4096;
    down_swizzle = 0, knob 0..=64;
    pre_cs = 0, knob 0..=1;
    skip_zero, knob 0..=1, unset;
    prep_min_blocks, knob 1..=16, unset;
    up_min_blocks, knob 1..=8, unset;
    down_min_blocks, knob 1..=8, unset;
}

struct PfSrc {
    kind: usize,
    mx8: bool,
    k2_gen: bool,
    blk_def: &'static str,
    min_blocks: Option<u32>,
    down_swizzle: u32,
    pre_cs: bool,
}

fn pf_source(entry: &'static str, cfg: PfSrc) -> Source {
    let mut defs = vec![("R2_PF_KIND", cfg.kind)];
    if !cfg.mx8 {
        defs.push(("R2_FORCE_FP16", 1));
    }
    if cfg.k2_gen {
        defs.push(("R2_ONLY_K2_GEN", 1));
    }
    if let Some(blk) = cfg.min_blocks {
        defs.push((cfg.blk_def, blk as usize));
    }
    if cfg.down_swizzle > 0 {
        defs.push(("R2_PF_DN_SWIZZLE", cfg.down_swizzle as usize));
    }
    if cfg.pre_cs {
        defs.push(("R2_PF_PRE_CS", 1));
    }
    moe_relu2_pf_source_with(entry, defs)
}

fn pf_prep_source(p: &Relu2PfPrep) -> Source {
    let entry = if p.mx8 {
        "r2_pf_prep"
    } else {
        "r2_pf_prep_f16"
    };
    pf_source(
        entry,
        PfSrc {
            kind: 1,
            mx8: p.mx8,
            k2_gen: false,
            blk_def: "R2_PF_PREP_BLK",
            min_blocks: p.min_blocks,
            down_swizzle: 0,
            pre_cs: p.pre_cs,
        },
    )
}

/// Rotates routed prefill inputs into a single up-projection slot.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.mx8 { "picked_trellis_r2_pf_prep" } else { "picked_trellis_r2_pf_prep_f16" },
    order = Order::PerConfig,
    source = pf_prep_source(self),
    launches = pf_prep_launches,
    load = pf_prep_load,
    load_key = tessera_lower::load_key((
        self.rows,
        self.hidden,
        self.count,
        self.repeat,
        self.first,
        self.bm,
        self.mx8,
        self.flags,
        self.min_blocks,
        self.pre_cs,
    )),
    needs = dtr_needs(if self.mx8 { PF_PREP_MX8_SMEM } else { PF_PREP_F16_SMEM }),
    accepts = pf_prep_accepts,
    emits = f32_only,
    sizes = [self.rows, self.hidden, self.bm],
    work = self.rows * self.hidden,
    shared,
    unproven,
)]
struct Relu2PfPrep {
    rows: usize,
    hidden: usize,
    count: usize,
    repeat: usize,
    first: usize,
    bm: usize,
    mx8: bool,
    flags: u32,
    min_blocks: Option<u32>,
    pre_cs: bool,
}

fn pf_prep_accepts(p: &Relu2PfPrep, input: usize, form: &dyn Stored) -> bool {
    let has_sg = (p.flags & R2_HAS_SIGNS_IN) != 0;
    match input {
        0 => x_accepts((p.flags & R2_X_BF16) != 0, form),
        1 => form.name() == "u32",
        2 => form.name() == "f32",
        3 if has_sg => x_accepts((p.flags & R2_SIGNS_IN_BF16) != 0, form),
        _ => false,
    }
}

fn pf_prep_launches(p: &Relu2PfPrep, step: &Step) -> Vec<Launch> {
    let has_sg = (p.flags & R2_HAS_SIGNS_IN) != 0;
    vec![Launch {
        args: vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.read(if has_sg { 3 } else { 0 }),
            step.out(),
            Arg::count(p.rows),
            Arg::count(p.hidden),
            Arg::count(p.count),
            Arg::count(p.repeat),
            Arg::count(p.first),
            Arg::count(p.bm),
            Arg::value(&p.flags),
        ],
        shape: Shape::Grid {
            across: max_tiles(p.rows, p.count, p.bm),
            down: p.hidden / BLOCK,
            threads: THREADS,
        },
    }]
}

fn pf_prep_load(p: &Relu2PfPrep, _: usize) -> Option<Load> {
    let tiles = max_tiles(p.rows, p.count, p.bm);
    let x_elem = if (p.flags & R2_X_BF16) != 0 { 2 } else { 4 };
    let mut reads = vec![
        (x_elem * (p.rows / p.repeat) * p.hidden) as f64,
        (4 * meta_len(p.rows, p.count, p.bm)) as f64,
        (4 * tiles.min(p.count) * p.hidden) as f64,
    ];
    if (p.flags & R2_HAS_SIGNS_IN) != 0 {
        let sg_elem = if (p.flags & R2_SIGNS_IN_BF16) != 0 {
            2
        } else {
            4
        };
        reads.push((sg_elem * p.hidden) as f64);
    }
    Some(Load {
        reads,
        written: (if p.mx8 { 1 } else { 2 } * p.rows * p.hidden) as f64,
        threads: (p.hidden / BLOCK) * tiles * THREADS,
        group: THREADS,
        trips: 1.0,
        flight: 512.0,
        group_bytes: if p.mx8 {
            PF_PREP_MX8_SMEM
        } else {
            PF_PREP_F16_SMEM
        } as f64,
        ..Load::default()
    })
}

fn pf_up_entry(k: &Relu2PfUp) -> (&'static str, bool, usize) {
    if k.bm == 128 {
        let (name, smem) = match (k.ubook, k.uk2) {
            (1, 4) => ("r2_pf16_up_k2_mul1", PF16_UP_K2_SMEM),
            (1, 6) => ("r2_pf16_up_k3_mul1", PF16_K3_SMEM),
            (1, 8) => ("r2_pf16_up_k4_mul1", PF16_K4_SMEM),
            (2, 6) => ("r2_pf16_up_k3_pmcgx", PF16_K3_SMEM),
            (2, 8) => ("r2_pf16_up_k4_pmcgx", PF16_K4_SMEM),
            _ => ("r2_pf16_up_gen", PF16_K4_SMEM),
        };
        return (name, false, smem);
    }
    let k2_smem = if k.mx8 {
        PF_UP_K2_MX8_SMEM
    } else {
        PF_K2_F16_SMEM
    };
    if is_k2_form(k.uk2, k.ubook) {
        return ("r2_pf_up_k2", true, PF_K4_SMEM);
    }
    match (k.ubook, k.uk2) {
        (1, 4) => ("r2_pf_up_k2_mul1", false, k2_smem),
        (1, 6) => ("r2_pf_up_k3_mul1", false, PF_K3_SMEM),
        (1, 8) => ("r2_pf_up_k4_mul1", false, PF_K4_SMEM),
        (2, 6) => ("r2_pf_up_k3_pmcgx", false, PF_K3_SMEM),
        (2, 8) => ("r2_pf_up_k4_pmcgx", false, PF_K4_SMEM),
        _ => ("r2_pf_up_gen", false, PF_K4_SMEM),
    }
}

fn pf_up_source(k: &Relu2PfUp) -> Source {
    let (entry, k2_gen, _) = pf_up_entry(k);
    let kind = if k.bm == 128 { 5 } else { 2 };
    pf_source(
        entry,
        PfSrc {
            kind,
            mx8: k.mx8,
            k2_gen,
            blk_def: "R2_PF_UP_BLK",
            min_blocks: k.min_blocks,
            down_swizzle: 0,
            pre_cs: k.pre_cs,
        },
    )
}

/// Fused prefill up projection, ReLU^2, and down input rotation.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "picked_trellis_r2_pf_up",
    order = Order::PerConfig,
    source = pf_up_source(self),
    launches = pf_up_launches,
    load = pf_up_load,
    load_key = tessera_lower::load_key((
        (self.rows, self.hidden, self.ffn, self.count, self.bm, self.mx8),
        (self.flags, self.min_blocks, self.pre_cs, self.up_form.name()),
    )),
    needs = dtr_needs(pf_up_entry(self).2),
    accepts = pf_up_accepts,
    emits = f32_only,
    sizes = [self.rows, self.ffn, self.hidden, self.bm],
    work = self.rows * self.ffn * self.hidden,
    unproven,
)]
struct Relu2PfUp {
    up_form: &'static dyn Stored,
    uk2: u32,
    ubook: u32,
    bm: usize,
    mx8: bool,
    flags: u32,
    min_blocks: Option<u32>,
    pre_cs: bool,
    rows: usize,
    hidden: usize,
    ffn: usize,
    count: usize,
    first: usize,
}

fn pf_up_accepts(k: &Relu2PfUp, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 | 3 | 4 => form.name() == "f32",
        1 => form.name() == "u32",
        2 => form.name() == k.up_form.name(),
        _ => false,
    }
}

fn pf_up_launches(k: &Relu2PfUp, step: &Step) -> Vec<Launch> {
    vec![Launch {
        args: vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.read(3),
            step.read(4),
            step.out(),
            Arg::count(k.rows),
            Arg::count(k.hidden),
            Arg::count(k.ffn),
            Arg::count(k.count),
            Arg::count(k.first),
            Arg::value(&k.uk2),
            Arg::value(&k.ubook),
            Arg::value(&k.flags),
        ],
        shape: Shape::Grid {
            across: k.ffn / BLOCK,
            down: max_tiles(k.rows, k.count, k.bm),
            threads: THREADS,
        },
    }]
}

fn pf_up_load(k: &Relu2PfUp, _: usize) -> Option<Load> {
    let tiles = max_tiles(k.rows, k.count, k.bm);
    let elem = if k.mx8 { 1 } else { 2 };
    let mut load = Load {
        reads: vec![
            (elem * k.rows * k.hidden) as f64,
            (4 * meta_len(k.rows, k.count, k.bm)) as f64,
            k.up_form.bytes(tiles * k.ffn * k.hidden) as f64,
            (4 * tiles * k.ffn) as f64,
            (4 * tiles * k.ffn) as f64,
        ],
        written: (elem * k.rows * k.ffn) as f64,
        threads: (k.ffn / BLOCK) * tiles * THREADS,
        group: THREADS,
        trips: (k.hidden / BLOCK) as f64,
        flight: 1024.0,
        group_bytes: pf_up_entry(k).2 as f64,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    let active_m = if k.mx8 {
        k.rows.div_ceil(tiles).next_multiple_of(8).min(k.bm)
    } else {
        k.bm
    };
    let flops = (2 * active_m * BLOCK * BLOCK / THREADS) as f64;
    if k.mx8 {
        load.trip.fp8_flops = flops;
    } else {
        load.trip.bf16_flops = flops;
    }
    Some(load)
}

fn pf_dn_entry(k: &Relu2PfDown) -> (&'static str, bool, usize) {
    if k.bm == 128 && !k.dual_ob {
        let (name, smem) = match (k.dbook, k.dk2) {
            (1, 4) => ("r2_pf16_dn1_k2_mul1", PF16_DN_K2_SMEM),
            (1, 6) => ("r2_pf16_dn1_k3_mul1", PF16_K3_SMEM),
            (1, 8) => ("r2_pf16_dn1_k4_mul1", PF16_K4_SMEM),
            (2, 6) => ("r2_pf16_dn1_k3_pmcgx", PF16_K3_SMEM),
            (2, 8) => ("r2_pf16_dn1_k4_pmcgx", PF16_K4_SMEM),
            _ => ("r2_pf16_dn1_gen", PF16_K4_SMEM),
        };
        return (name, false, smem);
    }
    let k2_smem = if k.mx8 {
        PF_DN_K2_MX8_SMEM
    } else {
        PF_K2_F16_SMEM
    };
    if is_k2_form(k.dk2, k.dbook) {
        let name = if k.dual_ob {
            "r2_pf_dn2_k2"
        } else {
            "r2_pf_dn1_k2"
        };
        return (name, true, PF_K4_SMEM);
    }
    let (name, smem) = match (k.dual_ob, k.dbook, k.dk2) {
        (false, 1, 4) => ("r2_pf_dn1_k2_mul1", k2_smem),
        (false, 1, 6) => ("r2_pf_dn1_k3_mul1", PF_K3_SMEM),
        (false, 1, 8) => ("r2_pf_dn1_k4_mul1", PF_K4_SMEM),
        (false, 2, 6) => ("r2_pf_dn1_k3_pmcgx", PF_K3_SMEM),
        (false, 2, 8) => ("r2_pf_dn1_k4_pmcgx", PF_K4_SMEM),
        (false, _, _) => ("r2_pf_dn1_gen", PF_K4_SMEM),
        (true, 1, 4) => ("r2_pf_dn2_k2_mul1", k2_smem),
        (true, 1, 6) => ("r2_pf_dn2_k3_mul1", PF_K3_SMEM),
        (true, 1, 8) => ("r2_pf_dn2_k4_mul1", PF_K4_SMEM),
        (true, 2, 6) => ("r2_pf_dn2_k3_pmcgx", PF_K3_SMEM),
        (true, 2, 8) => ("r2_pf_dn2_k4_pmcgx", PF_K4_SMEM),
        (true, _, _) => ("r2_pf_dn2_gen", PF_K4_SMEM),
    };
    (name, false, smem)
}

fn pf_dn_source(k: &Relu2PfDown) -> Source {
    let (entry, k2_gen, _) = pf_dn_entry(k);
    let kind = if k.bm == 128 && !k.dual_ob {
        6
    } else if k.dual_ob {
        4
    } else {
        3
    };
    pf_source(
        entry,
        PfSrc {
            kind,
            mx8: k.mx8,
            k2_gen,
            blk_def: "R2_PF_DN_BLK",
            min_blocks: k.min_blocks,
            down_swizzle: k.down_swizzle,
            pre_cs: false,
        },
    )
}

/// Fused prefill down projection with direct output store.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "picked_trellis_r2_pf_down",
    order = Order::PerConfig,
    source = pf_dn_source(self),
    launches = pf_dn_launches,
    load = pf_dn_load,
    load_key = tessera_lower::load_key((
        (self.rows, self.out_dim, self.ffn, self.count, self.bm, self.mx8, self.dual_ob),
        (self.flags, self.min_blocks, self.down_swizzle, self.down_form.name()),
    )),
    needs = dtr_needs(pf_dn_entry(self).2),
    accepts = pf_dn_accepts,
    emits = pf_dn_emits,
    sizes = [self.rows, self.out_dim, self.ffn, self.bm],
    work = self.rows * self.out_dim * self.ffn,
    unproven,
)]
struct Relu2PfDown {
    down_form: &'static dyn Stored,
    bm: usize,
    mx8: bool,
    dual_ob: bool,
    min_blocks: Option<u32>,
    down_swizzle: u32,
    flags: u32,
    dk2: u32,
    dbook: u32,
    rows: usize,
    out_dim: usize,
    ffn: usize,
    count: usize,
    first: usize,
}

fn pf_dn_accepts(k: &Relu2PfDown, input: usize, form: &dyn Stored) -> bool {
    let f = form.name();
    match input {
        0 | 3 => f == "f32",
        1 => f == "u32",
        2 => f == k.down_form.name(),
        4 if (k.flags & R2_HAS_SIGNS_OUT) != 0 => {
            x_accepts((k.flags & R2_SIGNS_OUT_BF16) != 0, form)
        }
        _ => false,
    }
}

fn pf_dn_emits(k: &Relu2PfDown, form: &dyn Stored) -> bool {
    x_accepts((k.flags & R2_OUT_BF16) != 0, form)
}

fn pf_dn_launches(k: &Relu2PfDown, step: &Step) -> Vec<Launch> {
    let sg_slot = if (k.flags & R2_HAS_SIGNS_OUT) != 0 {
        4
    } else {
        0
    };
    let n_ob = k.out_dim / BLOCK;
    let across = if k.dual_ob { n_ob.div_ceil(2) } else { n_ob };
    let tiles = max_tiles(k.rows, k.count, k.bm);
    let down = if (k.flags & R2_DN_SPLIT_HALF) != 0 {
        tiles * 2
    } else {
        tiles
    };
    vec![Launch {
        args: vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.read(3),
            step.read(sg_slot),
            step.out(),
            Arg::count(k.rows),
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
            down,
            threads: THREADS,
        },
    }]
}

fn pf_dn_load(k: &Relu2PfDown, _: usize) -> Option<Load> {
    let tiles = max_tiles(k.rows, k.count, k.bm);
    let split = (k.flags & R2_DN_SPLIT_HALF) != 0;
    let grid_y = if split { tiles * 2 } else { tiles };
    let n_ob = k.out_dim / BLOCK;
    let across = if k.dual_ob { n_ob.div_ceil(2) } else { n_ob };
    let y_elem = if (k.flags & R2_OUT_BF16) != 0 { 2 } else { 4 };
    let mut reads = vec![
        (if k.mx8 { 1 } else { 2 } * k.rows * k.ffn) as f64,
        (4 * meta_len(k.rows, k.count, k.bm)) as f64,
        k.down_form.bytes(tiles * k.out_dim * k.ffn) as f64,
        (4 * tiles * k.out_dim) as f64,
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
        reads,
        written: (y_elem * k.rows * k.out_dim) as f64,
        threads: across * grid_y * THREADS,
        group: THREADS,
        trips: (k.ffn / BLOCK) as f64,
        flight: 1024.0,
        group_bytes: pf_dn_entry(k).2 as f64,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    let eff_bm = if split { 64 } else { k.bm };
    let active_m = if k.mx8 {
        k.rows.div_ceil(grid_y).next_multiple_of(8).min(eff_bm)
    } else {
        eff_bm
    };
    let flops = (if k.dual_ob { 4 } else { 2 } * active_m * BLOCK * BLOCK / THREADS) as f64;
    if k.mx8 {
        load.trip.fp8_flops = flops;
    } else {
        load.trip.bf16_flops = flops;
    }
    Some(load)
}

fn sole_reader(tree: &Tree, target: T) -> Option<T> {
    if tree.outputs.iter().any(|&(o, _)| o == target) {
        return None;
    }
    let mut found = None;
    for i in (target.0 as usize + 1)..tree.len() {
        let t = T(i as u32);
        if tree.node(t).args.contains(&target) {
            if found.is_some() {
                return None;
            }
            found = Some(t);
        }
    }
    found
}

/// True when `at` feeds only a sharded `rms_gather_mix`.
fn sharded_rgm_consumer(
    tree: &Tree,
    at: T,
    ids: T,
    first: usize,
    count: usize,
    x_rows: usize,
    repeat: usize,
) -> bool {
    if x_rows < repeat {
        return false;
    }
    let Some(rms_t) = sole_reader(tree, at) else {
        return false;
    };
    let rms = tree.node(rms_t);
    if tree.root(rms_t)
        || !matches!(rms.term, Term::Stage(Stage::Rms { .. }))
        || rms.args.first() != Some(&at)
    {
        return false;
    }
    let Some(mul_t) = sole_reader(tree, rms_t) else {
        return false;
    };
    let mul = tree.node(mul_t);
    if tree.root(mul_t) || mul.term != Term::Stage(Stage::Mul) {
        return false;
    }
    let &[a, b] = mul.args.as_slice() else {
        return false;
    };
    let gather_t = if a == rms_t { b } else { a };
    let gather = tree.node(gather_t);
    if tree.root(gather_t) || gather.term != Term::Op(Op::Select(Select::Gather)) {
        return false;
    }
    let &[table, g_ids] = gather.args.as_slice() else {
        return false;
    };
    if g_ids != ids || tree.node(table).shape.first() != Some(&count) {
        return false;
    }
    let Some(share) = tree.share(table) else {
        return false;
    };
    let whole = if share.axis == 0 {
        share.whole
    } else {
        share.outer_axis.map_or(count, |[_, _, w]| w)
    };
    if share.first_axis0() != Some(first) || whole <= count {
        return false;
    }
    let Some(mix_t) = sole_reader(tree, mul_t) else {
        return false;
    };
    let mix = tree.node(mix_t);
    matches!(mix.term, Term::Op(Op::Mix(_))) && mix.args.first() == Some(&mul_t)
}

/// Fuses prefill rotated trellis 2-projection ReLU^2 MoE stages.
fn propose_relu2_prefill(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let m = match_relu2_chain(tree, at)?;
    let dec_max = decode_max_rows(tree);
    if m.total_rows <= m.up.repeat || (m.total_rows < m.pre_min && m.x_rows <= dec_max) {
        return None;
    }
    let tune = PrefillRelu2Tune::of(&tree.knobs);
    let mx8 = m.mx8_ok;
    let bm = if mx8 {
        match tune.bm() {
            Some(v) if v >= 128 => 128,
            Some(_) => 64,
            None if m.total_rows >= m.down.count.saturating_mul(tune.bm128_rows_per_expert()) => {
                128
            }
            None => 64,
        }
    } else {
        64
    };

    let mut prep_flags = if m.x_bf16 { R2_X_BF16 } else { 0 };
    let mut prep_reads = vec![
        Read::Node(m.x_in),
        Read::Draft(0),
        Read::Node(m.up_reads[3]),
    ];
    if let Some((vec, sg_bf16)) = m.signs_in {
        prep_flags |= R2_HAS_SIGNS_IN;
        if sg_bf16 {
            prep_flags |= R2_SIGNS_IN_BF16;
        }
        if m.up.x_bf16 {
            prep_flags |= R2_X_ROUND_BF16;
        }
        prep_reads.push(Read::Node(vec));
    }

    let up_flags = (if m.up.y_bf16 { R2_UP_Y_BF16 } else { 0 })
        | (if m.relu_bf16 { R2_RELU_BF16 } else { 0 })
        | (if m.down.x_bf16 { R2_INNER_BF16 } else { 0 });

    let dual_ob = tune.dual_ob() != 0;
    let split_half = bm == 128 && dual_ob;
    let skip_zero = match tune.skip_zero() {
        Some(v) => v != 0,
        None => sharded_rgm_consumer(
            tree,
            at,
            m.down_reads[2],
            m.down.first,
            m.down.count,
            m.x_rows,
            m.up.repeat,
        ),
    };
    let mut down_flags = (if m.down.y_bf16 { R2_OUT_BF16 } else { 0 })
        | (if split_half { R2_DN_SPLIT_HALF } else { 0 })
        | (if skip_zero { R2_SKIP_ZERO } else { 0 });
    let mut down_reads = vec![
        Read::Draft(2),
        Read::Draft(0),
        Read::Node(m.down_reads[1]),
        Read::Node(m.down_reads[4]),
    ];
    if m.down.post == 1 {
        down_flags |= R2_HAS_SIGNS_OUT | if m.down.o_bf16 { R2_SIGNS_OUT_BF16 } else { 0 };
        down_reads.push(Read::Node(m.down_reads[5]));
    }

    let pre_cs = tune.pre_cs() != 0;
    let out_len = m.total_rows * m.down.n;
    Some(vec![
        Draft::new(
            MoeGroup {
                total_rows: m.total_rows,
                count: m.down.count,
                first: m.down.first,
                bm,
            },
            [Read::Node(m.down_reads[2])],
            meta_len(m.total_rows, m.down.count, bm),
        ),
        Draft::new(
            Relu2PfPrep {
                rows: m.total_rows,
                hidden: m.up.k,
                count: m.down.count,
                repeat: m.up.repeat,
                first: m.down.first,
                bm,
                mx8,
                flags: prep_flags,
                min_blocks: tune.prep_min_blocks().map(|v| v as u32),
                pre_cs,
            },
            prep_reads,
            pre_len(m.total_rows, m.down.count, m.up.k, bm),
        ),
        Draft::new(
            Relu2PfUp {
                up_form: m.up.form,
                uk2: m.uk2,
                ubook: m.ubook,
                bm,
                mx8,
                flags: up_flags,
                min_blocks: tune.up_min_blocks().map(|v| v as u32),
                pre_cs,
                rows: m.total_rows,
                hidden: m.up.k,
                ffn: m.up.n,
                count: m.down.count,
                first: m.down.first,
            },
            [
                Read::Draft(1),
                Read::Draft(0),
                Read::Node(m.up_reads[1]),
                Read::Node(m.up_reads[4]),
                Read::Node(m.down_reads[3]),
            ],
            pre_len(m.total_rows, m.down.count, m.down.k, bm),
        ),
        Draft::new(
            Relu2PfDown {
                down_form: m.down.form,
                bm,
                mx8,
                dual_ob,
                min_blocks: tune.down_min_blocks().map(|v| v as u32),
                down_swizzle: tune.down_swizzle() as u32,
                flags: down_flags,
                dk2: m.dk2,
                dbook: m.dbook,
                rows: m.total_rows,
                out_dim: m.down.n,
                ffn: m.down.k,
                count: m.down.count,
                first: m.down.first,
            },
            down_reads,
            out_len,
        ),
    ])
}

cuda_rule!("picked_trellis_relu2_prefill", propose_relu2_prefill);
