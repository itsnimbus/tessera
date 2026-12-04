//! Fused CUDA prefill rotated trellis MoE.

use super::moe::{BLOCK, THREADS, group_draft};
use super::{
    PtrCastBf16, dtr_needs, elem, is_k2_form, max_tiles, meta_len, mx8_codes, pre_len, pre_needs,
};
use crate::{cuda_rule, f32_only};
use tessera_graph::Order;
use tessera_linear::io::x_accepts;
use tessera_lower::form::Load as Stored;
use tessera_lower::{Arg, Draft, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Tree};

const MOE_PREFILL: &str = include_str!("moe_prefill.cu");
const PF_BM: usize = 64;
const PREP_MX8_SMEM: usize = 1_792;
const PREP_F16_SMEM: usize = 2 * 4 * 512 * 4 + 256;
const FC1_K3_SMEM: usize = 38_976;
const FC1_K4_SMEM: usize = 42_560;

const PF_X_BF16: u32 = 1 << 0;
const PF_HAS_SIGNS_IN: u32 = 1 << 1;
const PF_SIGNS_IN_BF16: u32 = 1 << 2;
const PF_X_ROUND_BF16: u32 = 1 << 3;

const PF_UP_SOFTCAP: u32 = 1 << 0;
const PF_UP_Y_BF16: u32 = 1 << 1;
const PF_GATE_SOFTCAP: u32 = 1 << 2;
const PF_INNER_BF16: u32 = 1 << 3;
const PF_UP_CLAMP: u32 = 1 << 4;
const PF_GATE_CLAMP: u32 = 1 << 5;

const PF_HAS_SIGNS_OUT: u32 = 1 << 0;
const PF_SIGNS_OUT_BF16: u32 = 1 << 1;
const PF_DOWN_Y_BF16: u32 = 1 << 2;
const PF_W_BF16: u32 = 1 << 3;
const PF_ZERO_PHASE: u32 = 1 << 24;

tessera_device::device_module!(
    moe_prefill_source,
    moe_prefill_source_with = Cuda("moe_prefill.kernel", MOE_PREFILL)
);

tessera_lower::knob_table! {
    kernel "picked_trellis_moe_prefill" as PrefillMoeTune;
    dual_ob = 1, knob 0..=1;
    f16 = 0, knob 0..=1;
    prep_min_blocks, knob 1..=16, unset;
    fc1_min_blocks, knob 1..=8, unset;
    down_min_blocks, knob 1..=8, unset;
}

fn sm120(chip: &str) -> bool {
    let s = chip.strip_prefix("sm_").unwrap_or("");
    s.trim_end_matches(|c: char| !c.is_ascii_digit())
        .parse::<u32>()
        .is_ok_and(|v| v >= 120)
}

fn pf_needs(mx8: bool, bytes: usize) -> Needs {
    if mx8 {
        pre_needs(bytes)
    } else {
        dtr_needs(bytes)
    }
}

fn prep2_source(p: &PfPrep2) -> Source {
    let mut defs = vec![("PF_ONLY_KIND", 1usize)];
    if !p.mx8 {
        defs.push(("PF_FORCE_FP16", 1));
    }
    if let Some(blk) = p.min_blocks {
        defs.push(("PF_PREP_BLK", blk as usize));
    }
    moe_prefill_source_with(if p.mx8 { "pf_prep2" } else { "pf_prep2_f16" }, defs)
}

/// Rotates routed prefill inputs into interleaved gate/up slots.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.mx8 { "picked_trellis_pf_prep2" } else { "picked_trellis_pf_prep2_f16" },
    order = Order::PerConfig,
    source = prep2_source(self),
    launches = prep2_launches,
    load = prep2_load,
    load_key = tessera_lower::load_key((
        self.rows,
        self.hidden,
        self.count,
        self.repeat,
        self.first,
        self.mx8,
        self.flags,
        self.min_blocks,
    )),
    needs = pf_needs(self.mx8, if self.mx8 { PREP_MX8_SMEM } else { PREP_F16_SMEM }),
    accepts = prep2_accepts,
    emits = f32_only,
    sizes = [self.rows, self.hidden, PF_BM],
    work = 2 * self.rows * self.hidden,
    shared,
    unproven,
)]
struct PfPrep2 {
    rows: usize,
    hidden: usize,
    count: usize,
    repeat: usize,
    first: usize,
    mx8: bool,
    flags: u32,
    min_blocks: Option<u32>,
}

fn prep2_accepts(p: &PfPrep2, input: usize, form: &dyn Stored) -> bool {
    let has_sg = (p.flags & PF_HAS_SIGNS_IN) != 0;
    match input {
        0 => x_accepts((p.flags & PF_X_BF16) != 0, form),
        1 => form.name() == "u32",
        2 | 3 => form.name() == "f32",
        4 if has_sg => x_accepts((p.flags & PF_SIGNS_IN_BF16) != 0, form),
        _ => false,
    }
}

fn prep2_launches(p: &PfPrep2, step: &Step) -> Vec<Launch> {
    let has_sg = (p.flags & PF_HAS_SIGNS_IN) != 0;
    vec![Launch {
        args: vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.read(3),
            step.read(if has_sg { 4 } else { 0 }),
            step.out(),
            Arg::count(p.rows),
            Arg::count(p.hidden),
            Arg::count(p.count),
            Arg::count(p.repeat),
            Arg::count(p.first),
            Arg::value(&p.flags),
        ],
        shape: Shape::Grid {
            across: p.hidden / BLOCK,
            down: max_tiles(p.rows, p.count, PF_BM),
            threads: THREADS,
        },
    }]
}

fn prep2_load(p: &PfPrep2, _: usize) -> Option<Load> {
    let x_elem = elem((p.flags & PF_X_BF16) != 0);
    let mut reads = vec![
        (x_elem * (p.rows / p.repeat) * p.hidden) as f64,
        (4 * meta_len(p.rows, p.count, PF_BM)) as f64,
        (4 * p.count * p.hidden) as f64,
        (4 * p.count * p.hidden) as f64,
    ];
    if (p.flags & PF_HAS_SIGNS_IN) != 0 {
        let sg_elem = elem((p.flags & PF_SIGNS_IN_BF16) != 0);
        reads.push((sg_elem * p.hidden) as f64);
    }
    Some(Load {
        reads,
        written: (2 * if p.mx8 { 1 } else { 2 } * p.rows * p.hidden) as f64,
        threads: (p.hidden / BLOCK) * max_tiles(p.rows, p.count, PF_BM) * THREADS,
        group: THREADS,
        trips: 1.0,
        flight: 512.0,
        group_bytes: if p.mx8 { PREP_MX8_SMEM } else { PREP_F16_SMEM } as f64,
        ..Load::default()
    })
}

fn fc1_entry(k: &PfFc1) -> (&'static str, bool, usize) {
    let ((gk2, gbook), (uk2, ubook)) = (k.gate_code, k.up_code);
    if is_k2_form(gk2, gbook) || is_k2_form(uk2, ubook) {
        return ("pf_fc1_k2", true, FC1_K4_SMEM);
    }
    let pick = |mx, f16| if k.mx8 { mx } else { f16 };
    if gbook == 1 && ubook == 1 {
        match (gk2, uk2) {
            (4, 4) => {
                return (
                    pick("pf_fc1_k2_mul1", "pf_fc1_k2_mul1_f16"),
                    false,
                    FC1_K3_SMEM,
                );
            }
            (6, 6) => {
                return (
                    pick("pf_fc1_k3_mul1", "pf_fc1_k3_mul1_f16"),
                    false,
                    FC1_K3_SMEM,
                );
            }
            (8, 8) => {
                return (
                    pick("pf_fc1_k4_mul1", "pf_fc1_k4_mul1_f16"),
                    false,
                    FC1_K4_SMEM,
                );
            }
            _ => {}
        }
    }
    if gbook == 2 && ubook == 2 {
        return match (gk2, uk2) {
            (6, 6) => (pick("pf_fc1_k3", "pf_fc1_k3_f16"), false, FC1_K3_SMEM),
            (8, 8) => (pick("pf_fc1_k4", "pf_fc1_k4_f16"), false, FC1_K4_SMEM),
            _ => (pick("pf_fc1_pmcgx", "pf_fc1_pmcgx_f16"), false, FC1_K4_SMEM),
        };
    }
    (pick("pf_fc1_gen", "pf_fc1_gen_f16"), false, FC1_K4_SMEM)
}

fn push_pf_prune(defs: &mut Vec<(&'static str, usize)>, entry: &str) {
    let base = entry.strip_suffix("_f16").unwrap_or(entry);
    let (book, k2) = match base {
        "pf_fc1_k3" | "pf_dn1_k3" | "pf_dn2_k3" => (2, Some(6)),
        "pf_fc1_k4" | "pf_dn1_k4" | "pf_dn2_k4" => (2, Some(8)),
        "pf_fc1_k2_mul1" | "pf_dn1_k2_mul1" | "pf_dn2_k2_mul1" => (1, Some(4)),
        "pf_fc1_k3_mul1" | "pf_dn1_k3_mul1" | "pf_dn2_k3_mul1" => (1, Some(6)),
        "pf_fc1_k4_mul1" | "pf_dn1_k4_mul1" | "pf_dn2_k4_mul1" => (1, Some(8)),
        "pf_fc1_pmcgx" | "pf_dn1_pmcgx" | "pf_dn2_pmcgx" => (2, None),
        _ => (0, None),
    };
    defs.push(("PF_ONLY_BOOK", book));
    if let Some(k2) = k2 {
        defs.push(("PF_ONLY_K2", k2));
    }
}

fn fc1_source(k: &PfFc1) -> Source {
    let (entry, k2_gen, _) = fc1_entry(k);
    let mut defs = vec![("PF_ONLY_KIND", 2usize)];
    if !k.mx8 {
        defs.push(("PF_FORCE_FP16", 1));
    }
    if k2_gen {
        defs.push(("PF_ONLY_K2_GEN", 1));
    } else {
        push_pf_prune(&mut defs, entry);
    }
    if let Some(blk) = k.min_blocks {
        defs.push(("PF_FC1_BLK", blk as usize));
    }
    moe_prefill_source_with(entry, defs)
}

/// Fused prefill gate+up matmuls, SwiGLU, and down rotation.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "picked_trellis_pf_fc1",
    order = Order::PerConfig,
    source = fc1_source(self),
    launches = fc1_launches,
    load = fc1_load,
    load_key = tessera_lower::load_key((
        (
            self.rows,
            self.hidden,
            self.ffn,
            self.count,
            self.mx8,
            self.fp8_cost,
            self.flags,
            self.min_blocks,
        ),
        (self.forms.0.name(), self.forms.1.name()),
    )),
    needs = pf_needs(self.mx8, fc1_entry(self).2),
    accepts = fc1_accepts,
    emits = f32_only,
    sizes = [self.rows, self.ffn, self.hidden],
    work = 2 * self.rows * self.ffn * self.hidden,
    unproven,
)]
struct PfFc1 {
    forms: (&'static dyn Stored, &'static dyn Stored),
    gate_code: (u32, u32),
    up_code: (u32, u32),
    caps: (f32, f32),
    mx8: bool,
    fp8_cost: bool,
    flags: u32,
    min_blocks: Option<u32>,
    rows: usize,
    hidden: usize,
    ffn: usize,
    count: usize,
    first: usize,
}

fn fc1_accepts(k: &PfFc1, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 | 3 | 5 | 6 => form.name() == "f32",
        1 => form.name() == "u32",
        2 => form.name() == k.forms.0.name(),
        4 => form.name() == k.forms.1.name(),
        _ => false,
    }
}

fn fc1_launches(k: &PfFc1, step: &Step) -> Vec<Launch> {
    vec![Launch {
        args: vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.read(3),
            step.read(4),
            step.read(5),
            step.read(6),
            step.out(),
            Arg::count(k.rows),
            Arg::count(k.hidden),
            Arg::count(k.ffn),
            Arg::count(k.count),
            Arg::count(k.first),
            Arg::value(&k.gate_code.0),
            Arg::value(&k.gate_code.1),
            Arg::value(&k.up_code.0),
            Arg::value(&k.up_code.1),
            Arg::value(&k.flags),
            Arg::value(&k.caps.0),
            Arg::value(&k.caps.1),
        ],
        shape: Shape::Grid {
            across: k.ffn / BLOCK,
            down: max_tiles(k.rows, k.count, PF_BM),
            threads: THREADS,
        },
    }]
}

fn fc1_load(k: &PfFc1, _: usize) -> Option<Load> {
    let tiles = max_tiles(k.rows, k.count, PF_BM);
    let elem = if k.mx8 { 1 } else { 2 };
    let mut load = Load {
        reads: vec![
            (2 * elem * k.rows * k.hidden) as f64,
            (4 * meta_len(k.rows, k.count, PF_BM)) as f64,
            k.forms.0.bytes(tiles * k.ffn * k.hidden) as f64,
            (4 * tiles * k.ffn) as f64,
            k.forms.1.bytes(tiles * k.ffn * k.hidden) as f64,
            (4 * tiles * k.ffn) as f64,
            (4 * tiles * k.ffn) as f64,
        ],
        written: (elem * k.rows * k.ffn) as f64,
        threads: (k.ffn / BLOCK) * tiles * THREADS,
        group: THREADS,
        trips: (k.hidden / BLOCK) as f64,
        flight: 1024.0,
        group_bytes: fc1_entry(k).2 as f64,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    let flops = (4 * PF_BM * BLOCK * BLOCK / THREADS) as f64;
    if k.fp8_cost {
        load.trip.fp8_flops = flops;
    } else {
        load.trip.bf16_flops = flops;
    }
    Some(load)
}

fn down_entry(k: &PfDown) -> (&'static str, bool, usize) {
    if is_k2_form(k.dk2, k.dbook) {
        let name = if k.dual_ob { "pf_dn2_k2" } else { "pf_dn1_k2" };
        return (name, true, FC1_K4_SMEM);
    }
    let pick = |mx, f16| if k.mx8 { mx } else { f16 };
    match (k.dual_ob, k.dbook, k.dk2) {
        (false, 1, 4) => (
            pick("pf_dn1_k2_mul1", "pf_dn1_k2_mul1_f16"),
            false,
            FC1_K3_SMEM,
        ),
        (false, 1, 6) => (
            pick("pf_dn1_k3_mul1", "pf_dn1_k3_mul1_f16"),
            false,
            FC1_K3_SMEM,
        ),
        (false, 1, 8) => (
            pick("pf_dn1_k4_mul1", "pf_dn1_k4_mul1_f16"),
            false,
            FC1_K4_SMEM,
        ),
        (false, 2, 6) => (pick("pf_dn1_k3", "pf_dn1_k3_f16"), false, FC1_K3_SMEM),
        (false, 2, 8) => (pick("pf_dn1_k4", "pf_dn1_k4_f16"), false, FC1_K4_SMEM),
        (false, 2, _) => (pick("pf_dn1_pmcgx", "pf_dn1_pmcgx_f16"), false, FC1_K4_SMEM),
        (false, _, _) => (pick("pf_dn1_gen", "pf_dn1_gen_f16"), false, FC1_K4_SMEM),
        (true, 1, 4) => (
            pick("pf_dn2_k2_mul1", "pf_dn2_k2_mul1_f16"),
            false,
            FC1_K3_SMEM,
        ),
        (true, 1, 6) => (
            pick("pf_dn2_k3_mul1", "pf_dn2_k3_mul1_f16"),
            false,
            FC1_K3_SMEM,
        ),
        (true, 1, 8) => (
            pick("pf_dn2_k4_mul1", "pf_dn2_k4_mul1_f16"),
            false,
            FC1_K4_SMEM,
        ),
        (true, 2, 6) => (pick("pf_dn2_k3", "pf_dn2_k3_f16"), false, FC1_K3_SMEM),
        (true, 2, 8) => (pick("pf_dn2_k4", "pf_dn2_k4_f16"), false, FC1_K4_SMEM),
        (true, 2, _) => (pick("pf_dn2_pmcgx", "pf_dn2_pmcgx_f16"), false, FC1_K4_SMEM),
        (true, _, _) => (pick("pf_dn2_gen", "pf_dn2_gen_f16"), false, FC1_K4_SMEM),
    }
}

fn down_source(k: &PfDown) -> Source {
    let (entry, k2_gen, _) = down_entry(k);
    let mut defs = vec![("PF_ONLY_KIND", if k.dual_ob { 4usize } else { 3usize })];
    if !k.mx8 {
        defs.push(("PF_FORCE_FP16", 1));
    }
    if k2_gen {
        defs.push(("PF_ONLY_K2_GEN", 1));
    } else {
        push_pf_prune(&mut defs, entry);
    }
    if let Some(blk) = k.min_blocks {
        defs.push(("PF_DOWN_BLK", blk as usize));
    }
    moe_prefill_source_with(entry, defs)
}

/// Fused prefill down projection and Mix scatter-add.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "picked_trellis_pf_down",
    order = Order::Any,
    source = down_source(self),
    launches = down_launches,
    load = down_load,
    load_key = tessera_lower::load_key((
        (
            self.rows,
            self.out_dim,
            self.ffn,
            self.count,
            self.k_top,
            self.mx8,
            self.fp8_cost,
            self.dual_ob,
        ),
        (self.flags, self.min_blocks, self.down_form.name()),
    )),
    needs = pf_needs(self.mx8, down_entry(self).2),
    accepts = down_accepts,
    emits = f32_only,
    sizes = [self.rows, self.out_dim, self.ffn],
    work = self.rows * self.out_dim * self.ffn,
    unproven,
)]
struct PfDown {
    down_form: &'static dyn Stored,
    mx8: bool,
    fp8_cost: bool,
    dual_ob: bool,
    min_blocks: Option<u32>,
    flags: u32,
    dk2: u32,
    dbook: u32,
    rows: usize,
    out_dim: usize,
    ffn: usize,
    count: usize,
    k_top: usize,
    first: usize,
}

fn down_accepts(k: &PfDown, input: usize, form: &dyn Stored) -> bool {
    let f = form.name();
    match input {
        0 | 3 => f == "f32",
        1 => f == "u32",
        2 => f == k.down_form.name(),
        4 => x_accepts((k.flags & PF_W_BF16) != 0, form),
        5 if (k.flags & PF_HAS_SIGNS_OUT) != 0 => {
            x_accepts((k.flags & PF_SIGNS_OUT_BF16) != 0, form)
        }
        _ => false,
    }
}

fn down_launches(k: &PfDown, step: &Step) -> Vec<Launch> {
    let sg_slot = if (k.flags & PF_HAS_SIGNS_OUT) != 0 {
        5
    } else {
        0
    };
    let args_with = |flags: u32| {
        vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.read(3),
            step.read(4),
            step.read(sg_slot),
            step.out(),
            Arg::count(k.rows),
            Arg::count(k.out_dim),
            Arg::count(k.ffn),
            Arg::count(k.count),
            Arg::count(k.k_top),
            Arg::count(k.first),
            Arg::value(&k.dk2),
            Arg::value(&k.dbook),
            Arg::value(&flags),
        ]
    };
    crate::moe_decode::down_two_phase(
        k.rows / k.k_top,
        k.out_dim,
        max_tiles(k.rows, k.count, PF_BM),
        k.dual_ob,
        args_with(k.flags | PF_ZERO_PHASE),
        args_with(k.flags),
    )
}

fn down_load(k: &PfDown, _: usize) -> Option<Load> {
    let tiles = max_tiles(k.rows, k.count, PF_BM);
    let n_ob = k.out_dim / BLOCK;
    let across = if k.dual_ob { n_ob.div_ceil(2) } else { n_ob };
    let bpe = |mask: u32| elem((k.flags & mask) != 0);
    let mut reads = vec![
        (if k.mx8 { 1 } else { 2 } * k.rows * k.ffn) as f64,
        (4 * meta_len(k.rows, k.count, PF_BM)) as f64,
        k.down_form.bytes(tiles * k.out_dim * k.ffn) as f64,
        (4 * tiles * k.out_dim) as f64,
        (bpe(PF_W_BF16) * k.rows) as f64,
    ];
    if (k.flags & PF_HAS_SIGNS_OUT) != 0 {
        reads.push((bpe(PF_SIGNS_OUT_BF16) * k.out_dim) as f64);
    }
    let out_rows = k.rows / k.k_top;
    let mut load = Load {
        reads,
        written: (4 * out_rows * k.out_dim) as f64,
        threads: across * tiles * THREADS,
        group: THREADS,
        trips: (k.ffn / BLOCK) as f64,
        flight: 1024.0,
        group_bytes: down_entry(k).2 as f64,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    let flops = (if k.dual_ob { 4 } else { 2 } * PF_BM * BLOCK * BLOCK / THREADS) as f64;
    if k.fp8_cost {
        load.trip.fp8_flops = flops;
    } else {
        load.trip.bf16_flops = flops;
    }
    Some(load)
}

/// Fuses prefill rotated trellis MoE with Mix.
fn propose_moe_prefill(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let m = crate::moe_decode::match_moe_chain(tree, at)?;
    if m.total_rows < m.pre_min || m.gate.rows <= m.gate.repeat {
        return None;
    }
    let fp8_cost = sm120(&tree.chip);
    let mx8 = fp8_cost && mx8_codes(&[(m.gk2, m.gbook), (m.uk2, m.ubook), (m.dk2, m.dbook)]);
    let tune = PrefillMoeTune::of(&tree.knobs);
    // Fused f16 loses to picked_trellis_prefill on sm_120.
    if fp8_cost && !mx8 && tune.f16() == 0 {
        return None;
    }

    let mut prep_flags = if m.x_bf16 { PF_X_BF16 } else { 0 };
    let mut prep_reads = vec![
        Read::Node(m.x_in),
        Read::Draft(0),
        Read::Node(m.gate_reads[3]),
        Read::Node(m.up_reads[3]),
    ];
    if let Some((vec, sg_bf16)) = m.signs_in {
        prep_flags |= PF_HAS_SIGNS_IN;
        if sg_bf16 {
            prep_flags |= PF_SIGNS_IN_BF16;
        }
        if m.gate.x_bf16 {
            prep_flags |= PF_X_ROUND_BF16;
        }
        prep_reads.push(Read::Node(vec));
    }

    let fc1_flags = match m.up.post {
        3 => PF_UP_SOFTCAP,
        6 => PF_UP_CLAMP,
        _ => 0,
    } | match m.gate.post {
        4 => PF_GATE_SOFTCAP,
        7 => PF_GATE_CLAMP,
        _ => 0,
    } | (if m.gate.o_bf16 { PF_UP_Y_BF16 } else { 0 })
        | (if m.down.x_bf16 { PF_INNER_BF16 } else { 0 });

    let mut down_flags = (if m.down.y_bf16 { PF_DOWN_Y_BF16 } else { 0 })
        | (if tree.node(m.w_t).form.name() == "bf16" {
            PF_W_BF16
        } else {
            0
        });
    let mut down_step_reads = vec![
        Read::Draft(2),
        Read::Draft(0),
        Read::Node(m.down_reads[1]),
        Read::Node(m.down_reads[4]),
        Read::Node(m.w_t),
    ];
    if m.down.post == 1 {
        down_flags |= PF_HAS_SIGNS_OUT | if m.down.o_bf16 { PF_SIGNS_OUT_BF16 } else { 0 };
        down_step_reads.push(Read::Node(m.down_reads[5]));
    }

    let out_len = m.rows * m.out_dim;
    let out_bf16 = tree.node(at).form.name() == "bf16";
    let mut drafts = vec![
        group_draft(&m.down, m.down_reads[2], PF_BM),
        Draft::new(
            PfPrep2 {
                rows: m.total_rows,
                hidden: m.gate.k,
                count: m.down.count,
                repeat: m.gate.repeat,
                first: m.down.first,
                mx8,
                flags: prep_flags,
                min_blocks: tune.prep_min_blocks().map(|v| v as u32),
            },
            prep_reads,
            2 * pre_len(m.total_rows, m.down.count, m.gate.k, PF_BM),
        ),
        Draft::new(
            PfFc1 {
                forms: (m.gate.form, m.up.form),
                gate_code: (m.gk2, m.gbook),
                up_code: (m.uk2, m.ubook),
                caps: (m.up.cap, m.gate.cap),
                mx8,
                fp8_cost,
                flags: fc1_flags,
                min_blocks: tune.fc1_min_blocks().map(|v| v as u32),
                rows: m.total_rows,
                hidden: m.gate.k,
                ffn: m.gate.n,
                count: m.down.count,
                first: m.down.first,
            },
            [
                Read::Draft(1),
                Read::Draft(0),
                Read::Node(m.gate_reads[1]),
                Read::Node(m.gate_reads[4]),
                Read::Node(m.up_reads[1]),
                Read::Node(m.up_reads[4]),
                Read::Node(m.down_reads[3]),
            ],
            pre_len(m.total_rows, m.down.count, m.down.k, PF_BM),
        ),
        Draft::new(
            PfDown {
                rows: m.total_rows,
                out_dim: m.out_dim,
                ffn: m.down.k,
                count: m.down.count,
                k_top: m.k_top,
                first: m.down.first,
                dk2: m.dk2,
                dbook: m.dbook,
                mx8,
                fp8_cost,
                dual_ob: tune.dual_ob() != 0,
                flags: down_flags,
                min_blocks: tune.down_min_blocks().map(|v| v as u32),
                down_form: m.down.form,
            },
            down_step_reads,
            out_len,
        ),
    ];
    if out_bf16 {
        drafts.push(Draft::new(
            PtrCastBf16 { len: out_len },
            [Read::Draft(3)],
            out_len,
        ));
    }
    Some(drafts)
}

cuda_rule!("picked_trellis_moe_prefill", propose_moe_prefill);
