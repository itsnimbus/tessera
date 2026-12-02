//! Fused CUDA decode rotated trellis MoE (`rows=1..8`).

use super::moe::{BLOCK, THREADS, prefill_min_rows};
use super::{
    PtrCastBf16, dtr_needs, find_matmul, is_k2_form, max_tiles, meta_len, trellis_source_with,
};
use crate::{Backend, cuda_rule, f32_only, needs};
use tessera_graph::{Op, Order, Stage};
use tessera_linear::io::x_accepts;
use tessera_lower::form::Load as Stored;
use tessera_lower::sites::Coded;
use tessera_lower::{
    Arg, Compute, Draft, Kernel, Launch, Load, Read, Shape, Source, Step, T, Term, Tree,
};
use tessera_mem::trellis::{parse_form_half, parse_mix_form};

const MOE_DECODE: &str = include_str!("moe_decode.cu");
const DEC_SMEM: usize = 4096 * 4 + 32;
const GROUP_SMEM: usize = 2064 * 4;
const DEC_BM: usize = 8;

const DEC_GROUPED: u32 = 1 << 0;
const DEC_X_BF16: u32 = 1 << 1;
const DEC_HAS_SIGNS_IN: u32 = 1 << 2;
const DEC_SIGNS_IN_BF16: u32 = 1 << 3;
const DEC_X_ROUND_BF16: u32 = 1 << 4;
const DEC_UP_SOFTCAP: u32 = 1 << 5;
const DEC_UP_Y_BF16: u32 = 1 << 6;

const DEC_GATE_SOFTCAP: u32 = 1 << 1;
const DEC_INNER_BF16: u32 = 1 << 2;
const DEC_HAS_SIGNS_OUT: u32 = 1 << 3;
const DEC_SIGNS_OUT_BF16: u32 = 1 << 4;
const DEC_DOWN_Y_BF16: u32 = 1 << 5;
const DEC_W_BF16: u32 = 1 << 6;
const DEC_ZERO_PHASE: u32 = 1 << 24;

tessera_device::device_module!(
    pub(crate) moe_decode_source,
    pub(crate) moe_decode_source_with = Cuda("moe_decode.kernel", MOE_DECODE)
);

tessera_lower::knob_table! {
    kernel "picked_trellis_decode" as DecodeMoeTune;
    max_rows = 8, knob 1..=32;
    group_min_rows = 4, knob 2..=33;
    dual_ob_min_rows = 33, knob 1..=33;
}

fn parse_trellis(site: &Coded) -> Option<(u32, u32)> {
    let name = site.form.name();
    parse_form_half(name)
        .or_else(|| parse_mix_form(name).map(|b| (0, b)))
        .or_else(|| (name == "trellis_mix_pmul1x_f16").then_some((0, 3)))
}

fn coded_compute(tree: &Tree, at: T, skip: Option<T>) -> Option<Compute> {
    find_matmul(tree, at, skip, 12).map(|mm| tree.compute_at(mm))
}

/// Groups routed MoE picks by expert into fixed-height tiles.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "picked_trellis_moe_group",
    order = Order::PerConfig,
    source = trellis_source_with("ptr_group", [("MMA_ONLY_KIND", 4)]),
    launches = moe_group_launches,
    load = moe_group_load,
    load_key = tessera_lower::load_key((self.total_rows, self.count, self.first, self.bm)),
    needs = needs(Backend::Cuda, GROUP_SMEM, THREADS),
    accepts = moe_group_accepts,
    emits = moe_group_emits,
    sizes = [self.total_rows, self.count, self.bm],
    work = self.total_rows + self.count,
    shared,
    unproven,
)]
pub(crate) struct MoeGroup {
    pub(crate) total_rows: usize,
    pub(crate) count: usize,
    pub(crate) first: usize,
    pub(crate) bm: usize,
}

fn moe_group_accepts(_: &MoeGroup, input: usize, form: &dyn Stored) -> bool {
    input == 0 && form.name() == "u32"
}

fn moe_group_emits(_: &MoeGroup, form: &dyn Stored) -> bool {
    form.name() == "u32"
}

fn moe_group_launches(g: &MoeGroup, step: &Step) -> Vec<Launch> {
    vec![Launch {
        args: vec![
            step.read(0),
            step.out(),
            Arg::count(g.total_rows),
            Arg::count(g.count),
            Arg::count(g.first),
            Arg::count(g.bm),
        ],
        shape: Shape::Grid {
            across: 1,
            down: 1,
            threads: THREADS,
        },
    }]
}

fn moe_group_load(g: &MoeGroup, _: usize) -> Option<Load> {
    Some(Load {
        threads: THREADS,
        group: THREADS,
        trips: g.total_rows.div_ceil(THREADS) as f64,
        reads: vec![(4 * g.total_rows) as f64],
        written: (4 * meta_len(g.total_rows, g.count, g.bm)) as f64,
        flight: 64.0,
        ..Load::default()
    })
}

fn fc1_entry(k: &DecFc1) -> (&'static str, bool) {
    if is_k2_form(k.gk2, k.gbook) || is_k2_form(k.uk2, k.ubook) {
        return ("dec_fc1_k2_gen", true);
    }
    if k.gbook == 2 && k.ubook == 2 {
        return match (k.gk2, k.uk2) {
            (6, 6) => ("dec_fc1_k3_pmcgx", false),
            (8, 8) => ("dec_fc1_k4_pmcgx", false),
            _ => ("dec_fc1_pmcgx", false),
        };
    }
    ("dec_fc1_gen", false)
}

fn fc1_source(k: &DecFc1) -> Source {
    let (entry, k2_gen) = fc1_entry(k);
    let mut defs = vec![("DEC_ONLY_KIND", 1usize)];
    if k2_gen {
        defs.push(("DEC_ONLY_K2_GEN", 1));
    }
    moe_decode_source_with(entry, defs)
}

/// Fused decode rotated trellis gate and up projections.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "picked_trellis_dec_fc1",
    order = Order::PerConfig,
    source = fc1_source(self),
    launches = fc1_launches,
    load = fc1_load,
    load_key = tessera_lower::load_key((
        self.rows,
        self.total_rows,
        self.hidden,
        self.ffn,
        self.count,
        self.repeat,
        self.max_slots,
        self.flags,
        self.gate_form.name(),
        self.up_form.name(),
    )),
    sizes = [self.rows, self.hidden, self.ffn],
    work = self.max_slots * 2 * self.hidden * self.ffn,
    accepts = fc1_accepts,
    emits = f32_only,
    needs = dtr_needs(DEC_SMEM),
    unproven,
)]
struct DecFc1 {
    rows: usize,
    total_rows: usize,
    hidden: usize,
    ffn: usize,
    count: usize,
    repeat: usize,
    first: usize,
    max_slots: usize,
    gk2: u32,
    gbook: u32,
    uk2: u32,
    ubook: u32,
    flags: u32,
    up_cap: f32,
    gate_form: &'static dyn Stored,
    up_form: &'static dyn Stored,
}

fn fc1_accepts(k: &DecFc1, input: usize, form: &dyn Stored) -> bool {
    let has_sg = (k.flags & DEC_HAS_SIGNS_IN) != 0;
    match input {
        0 => x_accepts((k.flags & DEC_X_BF16) != 0, form),
        1 => form.name() == "u32",
        2 => form.name() == k.gate_form.name(),
        5 => form.name() == k.up_form.name(),
        3 | 4 | 6 | 7 => form.name() == "f32",
        8 if has_sg => x_accepts((k.flags & DEC_SIGNS_IN_BF16) != 0, form),
        _ => false,
    }
}

fn fc1_launches(k: &DecFc1, step: &Step) -> Vec<Launch> {
    let has_sg = (k.flags & DEC_HAS_SIGNS_IN) != 0;
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.read(3),
        step.read(4),
        step.read(5),
        step.read(6),
        step.read(7),
        step.read(if has_sg { 8 } else { 0 }),
        step.out(),
        Arg::count(k.total_rows),
        Arg::count(k.hidden),
        Arg::count(k.ffn),
        Arg::count(k.count),
        Arg::count(k.repeat),
        Arg::count(k.first),
        Arg::value(&k.gk2),
        Arg::value(&k.gbook),
        Arg::value(&k.uk2),
        Arg::value(&k.ubook),
        Arg::value(&k.flags),
        Arg::value(&k.up_cap),
    ];
    vec![Launch {
        args,
        shape: Shape::Grid {
            across: (k.ffn / BLOCK) * 2,
            down: k.max_slots,
            threads: THREADS,
        },
    }]
}

fn fc1_load(k: &DecFc1, _: usize) -> Option<Load> {
    let x_elem = if (k.flags & DEC_X_BF16) != 0 { 2 } else { 4 };
    let x_rows = k.total_rows / k.repeat;
    let w_bytes = k.gate_form.bytes(k.max_slots * k.hidden * k.ffn)
        + k.up_form.bytes(k.max_slots * k.hidden * k.ffn);
    let ids_bytes = if (k.flags & DEC_GROUPED) != 0 {
        4 * meta_len(k.total_rows, k.count, DEC_BM)
    } else {
        4 * k.total_rows
    };
    let mut reads = vec![
        w_bytes as f64,
        (x_elem * x_rows * k.hidden) as f64,
        ids_bytes as f64,
        (8 * k.max_slots * k.hidden) as f64,
        (8 * k.max_slots * k.ffn) as f64,
    ];
    if (k.flags & DEC_HAS_SIGNS_IN) != 0 {
        let sg_elem = if (k.flags & DEC_SIGNS_IN_BF16) != 0 {
            2
        } else {
            4
        };
        reads.push((sg_elem * k.hidden) as f64);
    }
    let mut load = Load {
        threads: (k.ffn / BLOCK) * 2 * k.max_slots * THREADS,
        group: THREADS,
        trips: (k.hidden / BLOCK) as f64,
        reads,
        written: (4 * 2 * k.total_rows * k.ffn) as f64,
        flight: 1024.0,
        group_bytes: DEC_SMEM as f64,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    Some(load)
}

fn down_entry(k: &DecDown) -> (&'static str, bool) {
    if is_k2_form(k.dk2, k.dbook) {
        return (
            if k.dual_ob {
                "dec_down_d_k2_gen"
            } else {
                "dec_down_s_k2_gen"
            },
            true,
        );
    }
    let entry = match (k.dual_ob, k.dbook, k.dk2) {
        (false, 2, 6) => "dec_down_s_k3_pmcgx",
        (false, 2, 8) => "dec_down_s_k4_pmcgx",
        (false, 2, _) => "dec_down_s_pmcgx",
        (false, _, _) => "dec_down_s_gen",
        (true, 2, 6) => "dec_down_d_k3_pmcgx",
        (true, 2, 8) => "dec_down_d_k4_pmcgx",
        (true, 2, _) => "dec_down_d_pmcgx",
        (true, _, _) => "dec_down_d_gen",
    };
    (entry, false)
}

fn down_source(k: &DecDown) -> Source {
    let (entry, k2_gen) = down_entry(k);
    let mut defs = vec![("DEC_ONLY_KIND", if k.dual_ob { 3usize } else { 2usize })];
    if k2_gen {
        defs.push(("DEC_ONLY_K2_GEN", 1));
    }
    moe_decode_source_with(entry, defs)
}

/// Fused decode SwiGLU, rotated trellis down projection, and Mix scatter-add.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "picked_trellis_dec_down",
    source = down_source(self),
    order = Order::Any,
    launches = down_launches,
    load = down_load,
    needs = dtr_needs(DEC_SMEM),
    accepts = down_accepts,
    emits = f32_only,
    sizes = [self.rows, self.out_dim, self.ffn],
    work = self.max_slots * self.out_dim * self.ffn,
    load_key = tessera_lower::load_key((
        self.rows,
        self.total_rows,
        self.out_dim,
        self.ffn,
        self.count,
        self.k_top,
        self.max_slots,
        self.dual_ob,
        self.flags,
        self.down_form.name(),
    )),
    unproven,
)]
struct DecDown {
    rows: usize,
    total_rows: usize,
    out_dim: usize,
    ffn: usize,
    count: usize,
    k_top: usize,
    first: usize,
    max_slots: usize,
    dk2: u32,
    dbook: u32,
    dual_ob: bool,
    flags: u32,
    gate_cap: f32,
    down_form: &'static dyn Stored,
}

fn down_accepts(k: &DecDown, input: usize, form: &dyn Stored) -> bool {
    let has_sg = (k.flags & DEC_HAS_SIGNS_OUT) != 0;
    match input {
        0 | 3 | 4 => form.name() == "f32",
        1 => form.name() == "u32",
        2 => form.name() == k.down_form.name(),
        5 => x_accepts((k.flags & DEC_W_BF16) != 0, form),
        6 if has_sg => x_accepts((k.flags & DEC_SIGNS_OUT_BF16) != 0, form),
        _ => false,
    }
}

pub(crate) fn down_two_phase(
    out_rows: usize,
    out_dim: usize,
    down_grid: usize,
    dual_ob: bool,
    zero_args: Vec<Arg>,
    main_args: Vec<Arg>,
) -> Vec<Launch> {
    let n_ob = out_dim / BLOCK;
    let across = if dual_ob { n_ob.div_ceil(2) } else { n_ob };
    vec![
        Launch {
            args: zero_args,
            shape: Shape::Grid {
                across: (out_rows * out_dim / 4).div_ceil(THREADS),
                down: 1,
                threads: THREADS,
            },
        },
        Launch {
            args: main_args,
            shape: Shape::Grid {
                across,
                down: down_grid,
                threads: THREADS,
            },
        },
    ]
}

fn down_launches(k: &DecDown, step: &Step) -> Vec<Launch> {
    let has_sg = (k.flags & DEC_HAS_SIGNS_OUT) != 0;
    let make_args = |flags: u32| {
        vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.read(3),
            step.read(4),
            step.read(5),
            step.read(if has_sg { 6 } else { 0 }),
            step.out(),
            Arg::count(k.total_rows),
            Arg::count(k.out_dim),
            Arg::count(k.ffn),
            Arg::count(k.count),
            Arg::count(k.k_top),
            Arg::count(k.first),
            Arg::value(&k.dk2),
            Arg::value(&k.dbook),
            Arg::value(&flags),
            Arg::value(&k.gate_cap),
        ]
    };
    down_two_phase(
        k.rows,
        k.out_dim,
        k.max_slots,
        k.dual_ob,
        make_args(k.flags | DEC_ZERO_PHASE),
        make_args(k.flags),
    )
}

fn down_load(k: &DecDown, _: usize) -> Option<Load> {
    let n_ob = k.out_dim / BLOCK;
    let across = if k.dual_ob { n_ob.div_ceil(2) } else { n_ob };
    let ids_bytes = if (k.flags & DEC_GROUPED) != 0 {
        4 * meta_len(k.total_rows, k.count, DEC_BM)
    } else {
        4 * k.total_rows
    };
    let w_elem = if (k.flags & DEC_W_BF16) != 0 { 2 } else { 4 };
    let mut reads = vec![
        k.down_form.bytes(k.max_slots * k.out_dim * k.ffn) as f64,
        (4 * 2 * k.total_rows * k.ffn) as f64,
        ids_bytes as f64,
        (4 * k.max_slots * k.ffn) as f64,
        (4 * k.max_slots * k.out_dim) as f64,
        (w_elem * k.total_rows) as f64,
    ];
    if (k.flags & DEC_HAS_SIGNS_OUT) != 0 {
        let sg_elem = if (k.flags & DEC_SIGNS_OUT_BF16) != 0 {
            2
        } else {
            4
        };
        reads.push((sg_elem * k.out_dim) as f64);
    }
    let mut load = Load {
        threads: across * k.max_slots * THREADS,
        group: THREADS,
        trips: (k.ffn / BLOCK) as f64,
        reads,
        written: (4 * k.rows * k.out_dim) as f64,
        flight: 1024.0,
        group_bytes: DEC_SMEM as f64,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    Some(load)
}

fn match_signs_in(tree: &Tree, x_t: T, hidden: usize) -> Option<(T, bool, T, bool)> {
    if tree.root(x_t) {
        return None;
    }
    let node = tree.node(x_t);
    if node.term != Term::Stage(Stage::Mul) {
        return None;
    }
    let &[a, b] = node.args.as_slice() else {
        return None;
    };
    for (src, vec) in [(a, b), (b, a)] {
        let vn = tree.node(vec);
        let sn = tree.node(src);
        if tree.leaf(vec)
            && vn.shape == [hidden]
            && matches!(vn.form.name(), "f32" | "bf16")
            && matches!(sn.form.name(), "f32" | "bf16")
            && tree.elements(src) == tree.elements(x_t)
        {
            return Some((src, sn.form.name() == "bf16", vec, vn.form.name() == "bf16"));
        }
    }
    None
}

pub(crate) struct MoeChain {
    pub(crate) w_t: T,
    pub(crate) rows: usize,
    pub(crate) k_top: usize,
    pub(crate) out_dim: usize,
    pub(crate) total_rows: usize,
    pub(crate) down: Coded,
    pub(crate) down_reads: Vec<T>,
    pub(crate) dk2: u32,
    pub(crate) dbook: u32,
    pub(crate) gate: Coded,
    pub(crate) gate_reads: Vec<T>,
    pub(crate) gk2: u32,
    pub(crate) gbook: u32,
    pub(crate) up: Coded,
    pub(crate) up_reads: Vec<T>,
    pub(crate) uk2: u32,
    pub(crate) ubook: u32,
    pub(crate) x_in: T,
    pub(crate) x_bf16: bool,
    pub(crate) signs_in: Option<(T, bool)>,
    pub(crate) pre_min: usize,
}

pub(crate) fn match_moe_chain(tree: &Tree, at: T) -> Option<MoeChain> {
    let node = tree.node(at);
    let Term::Op(Op::Mix(axis)) = node.term else {
        return None;
    };
    if !matches!(node.form.name(), "f32" | "bf16") {
        return None;
    }
    let &[down_at, w_t] = node.args.as_slice() else {
        return None;
    };
    if tree.root(down_at) || !matches!(tree.node(w_t).form.name(), "f32" | "bf16") {
        return None;
    }
    let ax = axis as usize;
    let xs = &tree.node(down_at).shape;
    if xs.len() < 2 || ax + 2 != xs.len() {
        return None;
    }
    let k_top = xs[ax];
    let rows: usize = xs[..ax].iter().product();
    let out_dim = xs[ax + 1];
    let total_rows = rows * k_top;
    if rows == 0
        || k_top <= 1
        || u16::try_from(k_top).is_err()
        || tree.elements(w_t) != total_rows
        || tree.elements(at) != rows * out_dim
    {
        return None;
    }

    let (down, down_reads) = Coded::find_capped(tree, down_at, BLOCK)?;
    let (dk2, dbook) = parse_trellis(&down)?;
    let pre_min = prefill_min_rows(tree, down.count);
    let down_ok = down.turned
        && matches!(down.post, 0 | 1)
        && (down.repeat, down.n, down.rows) == (1, out_dim, total_rows);
    if !down_ok {
        return None;
    }

    let gate_t = down_reads[0];
    let (gate, gate_reads) = (!tree.root(gate_t))
        .then(|| Coded::find_capped(tree, gate_t, BLOCK))
        .flatten()?;
    let (gk2, gbook) = parse_trellis(&gate)?;
    let gate_ok = gate.turned
        && matches!(gate.post, 2 | 4)
        && (gate.rows, gate.n, gate.count, gate.first, gate_reads[2])
            == (total_rows, down.k, down.count, down.first, down_reads[2]);
    if !gate_ok {
        return None;
    }

    let up_t = *gate_reads.get(5)?;
    let (up, up_reads) = (!tree.root(up_t))
        .then(|| Coded::find_capped(tree, up_t, BLOCK))
        .flatten()?;
    let (uk2, ubook) = parse_trellis(&up)?;
    let up_ok = up.turned
        && matches!(up.post, 0 | 3)
        && (
            up.rows,
            up.n,
            up.k,
            up.count,
            up.first,
            up.repeat,
            up_reads[0],
            up_reads[2],
        ) == (
            total_rows,
            gate.n,
            gate.k,
            gate.count,
            gate.first,
            gate.repeat,
            gate_reads[0],
            gate_reads[2],
        );
    if !up_ok {
        return None;
    }

    // Require Compute::Bf16 on every projection.
    let bf16_all = [
        (down_at, down_reads.get(5).copied()),
        (gate_t, Some(up_t)),
        (up_t, None),
    ]
    .into_iter()
    .all(|(node_t, skip)| coded_compute(tree, node_t, skip) == Some(Compute::Bf16));
    if !bf16_all {
        return None;
    }

    let (x_in, x_bf16, signs_in) = match match_signs_in(tree, gate_reads[0], gate.k) {
        Some((src, src_bf16, vec, vec_bf16)) => (src, src_bf16, Some((vec, vec_bf16))),
        None => (gate_reads[0], gate.x_bf16, None),
    };
    Some(MoeChain {
        w_t,
        rows,
        k_top,
        out_dim,
        total_rows,
        down,
        down_reads,
        dk2,
        dbook,
        gate,
        gate_reads,
        gk2,
        gbook,
        up,
        up_reads,
        uk2,
        ubook,
        x_in,
        x_bf16,
        signs_in,
        pre_min,
    })
}

/// Fuses decode rotated trellis MoE stages through Mix.
fn propose_decode(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let tune = DecodeMoeTune::of(&tree.knobs);
    let m = match_moe_chain(tree, at)?;
    if m.rows > tune.max_rows() || m.total_rows >= m.pre_min {
        return None;
    }
    let node = tree.node(at);
    let MoeChain {
        w_t,
        rows,
        k_top,
        out_dim,
        total_rows,
        down,
        down_reads,
        dk2,
        dbook,
        gate,
        gate_reads,
        gk2,
        gbook,
        up,
        up_reads,
        uk2,
        ubook,
        x_in,
        x_bf16,
        signs_in,
        ..
    } = m;

    let grouped = rows >= tune.group_min_rows();
    let max_slots = if grouped {
        max_tiles(total_rows, down.count, DEC_BM)
    } else {
        total_rows
    };

    let mut fc1_flags = 0u32;
    if grouped {
        fc1_flags |= DEC_GROUPED;
    }
    if x_bf16 {
        fc1_flags |= DEC_X_BF16;
    }
    if let Some((_, sg_bf16)) = signs_in {
        fc1_flags |= DEC_HAS_SIGNS_IN;
        if sg_bf16 {
            fc1_flags |= DEC_SIGNS_IN_BF16;
        }
        if gate.x_bf16 {
            fc1_flags |= DEC_X_ROUND_BF16;
        }
    }
    if up.post == 3 {
        fc1_flags |= DEC_UP_SOFTCAP;
    }
    if gate.o_bf16 {
        fc1_flags |= DEC_UP_Y_BF16;
    }

    let mut down_flags = 0u32;
    if grouped {
        down_flags |= DEC_GROUPED;
    }
    if gate.post == 4 {
        down_flags |= DEC_GATE_SOFTCAP;
    }
    if down.x_bf16 {
        down_flags |= DEC_INNER_BF16;
    }
    if down.post == 1 {
        down_flags |= DEC_HAS_SIGNS_OUT;
        if down.o_bf16 {
            down_flags |= DEC_SIGNS_OUT_BF16;
        }
    }
    if down.y_bf16 {
        down_flags |= DEC_DOWN_Y_BF16;
    }
    if tree.node(w_t).form.name() == "bf16" {
        down_flags |= DEC_W_BF16;
    }

    let out_bf16 = node.form.name() == "bf16";
    let mut drafts = Vec::with_capacity(4);
    let ids_read = if grouped {
        drafts.push(Draft::new(
            MoeGroup {
                total_rows,
                count: down.count,
                first: down.first,
                bm: DEC_BM,
            },
            [Read::Node(down_reads[2])],
            meta_len(total_rows, down.count, DEC_BM),
        ));
        Read::Draft(0)
    } else {
        Read::Node(down_reads[2])
    };

    let fc1_idx = drafts.len();
    let mut fc1_reads = vec![
        Read::Node(x_in),
        ids_read,
        Read::Node(gate_reads[1]),
        Read::Node(gate_reads[3]),
        Read::Node(gate_reads[4]),
        Read::Node(up_reads[1]),
        Read::Node(up_reads[3]),
        Read::Node(up_reads[4]),
    ];
    if let Some((sg_t, _)) = signs_in {
        fc1_reads.push(Read::Node(sg_t));
    }
    drafts.push(Draft::new(
        DecFc1 {
            rows,
            total_rows,
            hidden: gate.k,
            ffn: gate.n,
            count: down.count,
            repeat: gate.repeat,
            first: down.first,
            max_slots,
            gk2,
            gbook,
            uk2,
            ubook,
            flags: fc1_flags,
            up_cap: up.cap,
            gate_form: gate.form,
            up_form: up.form,
        },
        fc1_reads,
        2 * total_rows * gate.n,
    ));

    let down_idx = drafts.len();
    let mut down_step_reads = vec![
        Read::Draft(fc1_idx),
        ids_read,
        Read::Node(down_reads[1]),
        Read::Node(down_reads[3]),
        Read::Node(down_reads[4]),
        Read::Node(w_t),
    ];
    if down.post == 1 {
        down_step_reads.push(Read::Node(down_reads[5]));
    }
    let out_len = rows * out_dim;
    drafts.push(Draft::new(
        DecDown {
            rows,
            total_rows,
            out_dim,
            ffn: down.k,
            count: down.count,
            k_top,
            first: down.first,
            max_slots,
            dk2,
            dbook,
            dual_ob: rows >= tune.dual_ob_min_rows(),
            flags: down_flags,
            gate_cap: gate.cap,
            down_form: down.form,
        },
        down_step_reads,
        out_len,
    ));

    if out_bf16 {
        drafts.push(Draft::new(
            PtrCastBf16 { len: out_len },
            [Read::Draft(down_idx)],
            out_len,
        ));
    }
    Some(drafts)
}

cuda_rule!("picked_trellis_decode", propose_decode);
