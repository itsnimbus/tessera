//! Metal tile-streaming trellis matmul for decode and prefill.

use tessera_graph::Order;
use tessera_linear::Dense;
use tessera_lower::Backend;
use tessera_lower::form::Load as Stored;
use tessera_lower::module::Target;
use tessera_lower::sites::{Coded, Unscaled, group_launch, group_load};
use tessera_lower::{
    Arg, Draft, Kernel, Knobs, Launch, Load, Needs, Read, Shape, Source, Step, T, Tree, knob,
};
use tessera_mem::trellis::{parse_form, parse_mix_form};

const BLOCK: usize = 128;
const THREADS: usize = 256;
const LACKS: &[Backend] = Backend::Metal.others();
const SOURCE: &str = concat!(
    include_str!("trellis_metal.metal"),
    "\n",
    include_str!("trellis_metal_picked.metal")
);
const DEC_SMEM: usize = 4 * 128 * 4;
const PF16_SMEM: usize = (16 * 132 + 8 * 16 * 18) * 2;
const PF32_SMEM: usize = (32 * 132 + 8 * 16 * 18) * 2;
const PF64_SMEM: usize = (64 * 132 + 8 * 16 * 18) * 2;
const MAX_GROUP_EXPERTS: usize = 1024;
const GROUP_SMEM: usize = 2 * (MAX_GROUP_EXPERTS + 1) * 4;
const GRP_BM: usize = 4;
const GRP_SMEM: usize = 8 * BLOCK * 4 + GRP_BM * 4;
const GUESS: f64 = 2.0e-11;

knob!("trellis_metal", "splits", 1, 16);
knob!("trellis_metal", "split_max_rows", 1, 8);
knob!("trellis_metal", "split_goal", 1, 1024);
knob!("trellis_metal", "split_cap", 1, 16);
knob!("trellis_metal", "mid_rows", 8, 64);
knob!("trellis_metal", "pf32_max_rows", 16, 2048);

knob!("picked_trellis_metal", "group_min_rows", 1, 512);
knob!("picked_trellis_metal", "pf_min_rows", 1, 2048);
knob!("picked_trellis_metal", "pf_density", 1, 32);
knob!("picked_trellis_metal", "pf_bm32_per_expert", 1, 1024);

fn split_k(knobs: &Knobs, target: &Target<'_>, m: usize, n: usize, k: usize) -> usize {
    let ibs = k / BLOCK;
    let max_rows = knobs
        .at("trellis_metal", "split_max_rows", target)
        .unwrap_or(8);
    if m > max_rows || ibs <= 1 {
        return 1;
    }
    if let Some(s) = knobs.at("trellis_metal", "splits", target) {
        let s = s.min(ibs);
        if ibs.is_multiple_of(s) {
            return s;
        }
    }
    let goal = knobs
        .at("trellis_metal", "split_goal", target)
        .unwrap_or(80);
    let cap = knobs.at("trellis_metal", "split_cap", target).unwrap_or(8);
    let want = goal.div_ceil(n / BLOCK).clamp(1, cap).min(ibs);
    (1..=ibs.min(cap))
        .filter(|d| ibs.is_multiple_of(*d))
        .min_by_key(|d| (d.abs_diff(want), *d < want))
        .unwrap_or(1)
}

fn fixed(entry: &'static str) -> Source {
    tessera_lower::Source::metal(SOURCE, entry)
}

fn tile_rows(m: usize, mid_rows: usize, pf32_max_rows: usize) -> usize {
    if m <= 8 {
        m
    } else if m <= mid_rows {
        16
    } else if m <= pf32_max_rows {
        32
    } else {
        64
    }
}

fn entry(t: &TrellisMetal) -> &'static str {
    let m = t.shape[0];
    if m <= 8 {
        return match (m, t.book, t.bits) {
            (1, 0, 2) => "tm_k2_d1",
            (1, 0, 3) => "tm_k3_d1",
            (1, 0, 4) => "tm_k4_d1",
            (1, 2, 2) => "tm_pmcgx_k2_d1",
            (1, 2, 3) => "tm_pmcgx_k3_d1",
            (1, 2, 4) => "tm_pmcgx_k4_d1",
            (1, _, _) => "tm_gen_d1",
            (2, 2, 2) => "tm_pmcgx_k2_d2",
            (2, 2, 3) => "tm_pmcgx_k3_d2",
            (2, 2, 4) => "tm_pmcgx_k4_d2",
            (2, _, _) => "tm_gen_d2",
            (3, 2, 2) => "tm_pmcgx_k2_d3",
            (3, 2, 3) => "tm_pmcgx_k3_d3",
            (3, 2, 4) => "tm_pmcgx_k4_d3",
            (3, _, _) => "tm_gen_d3",
            (4, 2, 2) => "tm_pmcgx_k2_d4",
            (4, 2, 3) => "tm_pmcgx_k3_d4",
            (4, 2, 4) => "tm_pmcgx_k4_d4",
            (4, _, _) => "tm_gen_d4",
            (5, 2, 2) => "tm_pmcgx_k2_d5",
            (5, 2, 3) => "tm_pmcgx_k3_d5",
            (5, 2, 4) => "tm_pmcgx_k4_d5",
            (5, _, _) => "tm_gen_d5",
            (6, 2, 2) => "tm_pmcgx_k2_d6",
            (6, 2, 3) => "tm_pmcgx_k3_d6",
            (6, 2, 4) => "tm_pmcgx_k4_d6",
            (6, _, _) => "tm_gen_d6",
            (7, 2, 2) => "tm_pmcgx_k2_d7",
            (7, 2, 3) => "tm_pmcgx_k3_d7",
            (7, 2, 4) => "tm_pmcgx_k4_d7",
            (7, _, _) => "tm_gen_d7",
            (8, 2, 2) => "tm_pmcgx_k2_d8",
            (8, 2, 3) => "tm_pmcgx_k3_d8",
            (8, 2, 4) => "tm_pmcgx_k4_d8",
            _ => "tm_gen_d8",
        };
    }
    if m <= t.mid_rows {
        return match (t.book, t.bits) {
            (0, 2) => "tm_k2_pf16",
            (0, 3) => "tm_k3_pf16",
            (0, 4) => "tm_k4_pf16",
            (2, 2) => "tm_pmcgx_k2_pf16",
            (2, 3) => "tm_pmcgx_k3_pf16",
            (2, 4) => "tm_pmcgx_k4_pf16",
            _ => "tm_gen_pf16",
        };
    }
    if m <= t.pf32_max_rows {
        return match (t.book, t.bits) {
            (0, 2) => "tm_k2_pf32",
            (0, 3) => "tm_k3_pf32",
            (0, 4) => "tm_k4_pf32",
            (2, 2) => "tm_pmcgx_k2_pf32",
            (2, 3) => "tm_pmcgx_k3_pf32",
            (2, 4) => "tm_pmcgx_k4_pf32",
            _ => "tm_gen_pf32",
        };
    }
    match (t.book, t.bits) {
        (0, 2) => "tm_k2_pf64",
        (0, 3) => "tm_k3_pf64",
        (0, 4) => "tm_k4_pf64",
        (2, 2) => "tm_pmcgx_k2_pf64",
        (2, 3) => "tm_pmcgx_k3_pf64",
        (2, 4) => "tm_pmcgx_k4_pf64",
        _ => "tm_gen_pf64",
    }
}

fn smem_bytes(m: usize, mid_rows: usize, pf32_max_rows: usize) -> usize {
    if m <= 8 {
        m.min(4) * 128 * 4
    } else if m <= mid_rows {
        PF16_SMEM
    } else if m <= pf32_max_rows {
        PF32_SMEM
    } else {
        PF64_SMEM
    }
}

fn metal_needs(t: &TrellisMetal) -> Needs {
    let m = t.shape[0];
    Needs {
        lanes: 32,
        group_bytes: smem_bytes(m, t.mid_rows, t.pf32_max_rows),
        group_threads: THREADS,
        tile: m > 8,
        compiler: true,
        lacks: LACKS,
        ..Needs::default()
    }
}

/// Dense Metal trellis matmul with tile streaming and MMA prefill.
#[derive(Clone, Debug, Kernel)]
#[launch(
    name = self.form.suffixed(if self.turned_in || self.turned_out { "trellis_turned" } else { "trellis_metal" }),
    sizes = [self.shape[0], self.shape[1], self.shape[2]],
    work = self.shape[0] * self.shape[1] * self.shape[2],
    guess = GUESS,
    accepts = accepts,
    emits = crate::f32_only,
    needs = metal_needs(self),
    order = Order::PerConfig,
    source = fixed(entry(self)),
    launches = launches,
    load = load,
    load_key = tessera_lower::load_key((
        self.shape,
        self.splits,
        self.mid_rows,
        self.pf32_max_rows,
        self.bits,
        self.book,
        self.turned_in,
        self.turned_out,
        self.scale_out,
        self.half_in,
        self.form.name(),
    )),
)]
struct TrellisMetal {
    shape: [usize; 3],
    splits: usize,
    mid_rows: usize,
    pf32_max_rows: usize,
    bits: u32,
    book: u32,
    turned_in: bool,
    turned_out: bool,
    scale_out: bool,
    half_in: bool,
    form: &'static dyn Stored,
}

fn accepts(k: &TrellisMetal, input: usize, form: &dyn Stored) -> bool {
    match input {
        1 => form.name() == k.form.name(),
        _ => form.name() == "f32",
    }
}

fn load(t: &TrellisMetal, _: usize) -> Option<Load> {
    let [m, n, k] = t.shape;
    let down = m.div_ceil(tile_rows(m, t.mid_rows, t.pf32_max_rows));
    let groups = (n / BLOCK) * t.splits * down;
    let x_bytes = if m <= 8 || t.half_in {
        2 * m * k
    } else {
        4 * m * k
    };
    let mut reads = vec![t.form.bytes(n * k) as f64, x_bytes as f64];
    if t.turned_in {
        reads.push((4 * k) as f64);
    }
    if t.scale_out && t.splits == 1 {
        reads.push((4 * n) as f64);
    }
    Some(Load {
        threads: groups * THREADS,
        group: THREADS,
        trips: (k / BLOCK / t.splits) as f64,
        reads,
        written: (4 * t.splits * m * n) as f64,
        flight: 1024.0,
        group_bytes: smem_bytes(m, t.mid_rows, t.pf32_max_rows) as f64,
        ..Load::default()
    })
}

fn launches(t: &TrellisMetal, step: &Step) -> Vec<Launch> {
    let [m, n, k] = t.shape;
    let shape = Shape::Grid {
        across: (n / BLOCK) * t.splits,
        down: m.div_ceil(tile_rows(m, t.mid_rows, t.pf32_max_rows)),
        threads: THREADS,
    };
    let suh = if t.turned_in {
        step.read(2)
    } else {
        step.read(0)
    };
    let svh = if t.scale_out && t.splits == 1 {
        step.read(if t.turned_in { 3 } else { 2 })
    } else {
        step.read(0)
    };
    let turned_mask = usize::from(t.turned_in)
        | (usize::from(t.turned_out && t.splits == 1) << 1)
        | (usize::from(t.scale_out && t.splits == 1) << 2)
        | (usize::from(t.half_in) << 3);
    let args = vec![
        step.read(0),
        step.read(1),
        suh,
        svh,
        step.out(),
        Arg::count(m),
        Arg::count(n),
        Arg::count(k),
        Arg::count(t.splits),
        Arg::value(&t.bits),
        Arg::value(&t.book),
        Arg::count(turned_mask),
    ];
    vec![Launch { args, shape }]
}

/// Pre-swizzled half4 input transform for M <= 8 decode.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "trellis_turn_in_swiz",
    sizes = [self.shape[0], self.shape[1]],
    work = self.shape[0] * self.shape[1],
    guess = GUESS,
    accepts = turn_in_accepts,
    emits = crate::f32_only,
    needs = turn_in_needs(self.shape[0], true),
    order = Order::PerConfig,
    source = fixed("tm_turn_in_swiz"),
    launches = turn_in_swiz_launches,
    load = turn_in_swiz_load,
    load_key = tessera_lower::load_key((self.shape, self.turned)),
)]
struct MetalTurnInSwiz {
    shape: [usize; 2],
    turned: bool,
}

/// Hoisted half4 input transform for prefill.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "trellis_turn_in",
    sizes = [self.shape[0], self.shape[1]],
    work = self.shape[0] * self.shape[1],
    guess = GUESS,
    accepts = turn_in_accepts,
    emits = crate::f32_only,
    needs = turn_in_needs(self.shape[0], false),
    order = Order::PerConfig,
    source = fixed("tm_turn_in_pf"),
    launches = turn_in_pf_launches,
    load = turn_in_pf_load,
    load_key = tessera_lower::load_key((self.shape, self.turned)),
)]
struct MetalTurnIn {
    shape: [usize; 2],
    turned: bool,
}

fn turn_in_accepts<K>(_: &K, _: usize, form: &dyn Stored) -> bool {
    form.name() == "f32"
}

fn turn_in_threads(m: usize, swiz: bool) -> usize {
    if swiz {
        (m * 32).clamp(32, THREADS)
    } else {
        THREADS
    }
}

fn turn_in_needs(m: usize, swiz: bool) -> Needs {
    Needs {
        lanes: 32,
        group_threads: turn_in_threads(m, swiz),
        compiler: true,
        lacks: LACKS,
        ..Needs::default()
    }
}

fn turn_in_load(shape: [usize; 2], turned: bool, swiz: bool) -> Option<Load> {
    let [m, k] = shape;
    let th = turn_in_threads(m, swiz);
    let groups = (k / BLOCK) * m.div_ceil(8);
    let mut reads = vec![(4 * m * k) as f64];
    if turned {
        reads.push((4 * k) as f64);
    }
    Some(Load {
        threads: groups * th,
        group: th,
        trips: 1.0,
        reads,
        written: (2 * m * k) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn turn_in_launches(shape: [usize; 2], turned: bool, swiz: bool, step: &Step) -> Vec<Launch> {
    let [m, k] = shape;
    let suh = if turned { step.read(1) } else { step.read(0) };
    vec![Launch {
        args: vec![
            step.read(0),
            suh,
            step.out(),
            Arg::count(m),
            Arg::count(k),
            Arg::count(usize::from(turned)),
        ],
        shape: Shape::Grid {
            across: k / BLOCK,
            down: m.div_ceil(8),
            threads: turn_in_threads(m, swiz),
        },
    }]
}

fn turn_in_swiz_load(t: &MetalTurnInSwiz, _: usize) -> Option<Load> {
    turn_in_load(t.shape, t.turned, true)
}

fn turn_in_swiz_launches(t: &MetalTurnInSwiz, step: &Step) -> Vec<Launch> {
    turn_in_launches(t.shape, t.turned, true, step)
}

fn turn_in_pf_load(t: &MetalTurnIn, _: usize) -> Option<Load> {
    turn_in_load(t.shape, t.turned, false)
}

fn turn_in_pf_launches(t: &MetalTurnIn, step: &Step) -> Vec<Launch> {
    turn_in_launches(t.shape, t.turned, false, step)
}

/// Deterministic split-K reduction and optional output rotation on Metal.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "trellis_reduce",
    sizes = [self.shape[0], self.shape[1], self.splits],
    work = self.shape[0] * self.shape[1] * self.splits,
    guess = GUESS,
    accepts = reduce_accepts,
    emits = crate::f32_only,
    needs = reduce_needs(),
    order = Order::PerConfig,
    source = fixed("tm_reduce"),
    launches = reduce_launches,
    load = reduce_load,
    load_key = tessera_lower::load_key((self.shape, self.splits, self.turned, self.scaled)),
)]
struct MetalReduce {
    shape: [usize; 2],
    splits: usize,
    turned: bool,
    scaled: bool,
}

fn reduce_accepts(_: &MetalReduce, _: usize, form: &dyn Stored) -> bool {
    form.name() == "f32"
}

fn reduce_needs() -> Needs {
    Needs {
        lanes: 32,
        group_threads: THREADS,
        compiler: true,
        lacks: LACKS,
        ..Needs::default()
    }
}

fn reduce_load(r: &MetalReduce, _: usize) -> Option<Load> {
    let [m, n] = r.shape;
    let mut reads = vec![(4 * r.splits * m * n) as f64];
    if r.scaled {
        reads.push((4 * n) as f64);
    }
    Some(Load {
        threads: (n / BLOCK) * THREADS,
        group: THREADS,
        trips: r.splits as f64,
        reads,
        written: (4 * m * n) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn reduce_launches(r: &MetalReduce, step: &Step) -> Vec<Launch> {
    let [m, n] = r.shape;
    let shape = Shape::Grid {
        across: n / BLOCK,
        down: 1,
        threads: THREADS,
    };
    let svh = if r.scaled { step.read(1) } else { step.read(0) };
    let mask = usize::from(r.turned) | (usize::from(r.scaled) << 1);
    let args = vec![
        step.read(0),
        svh,
        step.out(),
        Arg::count(m),
        Arg::count(n),
        Arg::count(r.splits),
        Arg::count(mask),
    ];
    vec![Launch { args, shape }]
}

fn build_drafts(t: TrellisMetal, x: T, w: T, suh: Option<T>, svh: Option<T>) -> Vec<Draft> {
    let [m, n, k] = t.shape;
    let splits = t.splits;
    if m <= 8 {
        // Hoist pre-swizzled half4 input transform for decode.
        let swiz = MetalTurnInSwiz {
            shape: [m, k],
            turned: suh.is_some(),
        };
        let swiz_reads = [Some(x), suh].into_iter().flatten().map(Read::Node);
        let d0 = Draft::new(swiz, swiz_reads, (m * k) / 2);
        if splits == 1 {
            let matmul = TrellisMetal {
                turned_in: false,
                turned_out: t.turned_out,
                scale_out: svh.is_some(),
                half_in: false,
                ..t
            };
            let m_reads = [Read::Draft(0), Read::Node(w)]
                .into_iter()
                .chain(svh.map(Read::Node));
            return vec![d0, Draft::new(matmul, m_reads, m * n)];
        }
        let matmul = TrellisMetal {
            turned_in: false,
            turned_out: false,
            scale_out: false,
            half_in: false,
            ..t
        };
        let r_reads = [Read::Draft(1)].into_iter().chain(svh.map(Read::Node));
        let red = MetalReduce {
            shape: [m, n],
            splits,
            turned: t.turned_out,
            scaled: svh.is_some(),
        };
        return vec![
            d0,
            Draft::new(matmul, [Read::Draft(0), Read::Node(w)], splits * m * n),
            Draft::new(red, r_reads, m * n),
        ];
    }
    if splits == 1 && m > t.mid_rows {
        // Hoist half4 input conversion and rotation for prefill.
        let turn_in = MetalTurnIn {
            shape: [m, k],
            turned: suh.is_some(),
        };
        let in_reads = [Some(x), suh].into_iter().flatten().map(Read::Node);
        let matmul = TrellisMetal {
            turned_in: false,
            turned_out: t.turned_out,
            scale_out: svh.is_some(),
            half_in: true,
            ..t
        };
        let m_reads = [Read::Draft(0), Read::Node(w)]
            .into_iter()
            .chain(svh.map(Read::Node));
        return vec![
            Draft::new(turn_in, in_reads, (m * k) / 2),
            Draft::new(matmul, m_reads, m * n),
        ];
    }
    let reads = [Some(x), Some(w), suh, svh]
        .into_iter()
        .flatten()
        .map(Read::Node);
    vec![Draft::new(t, reads, m * n)]
}

fn drafts(d: &Dense, knobs: &Knobs, chip: &str) -> Vec<Draft> {
    let [m, n, k] = [d.m, d.n, d.k];
    let target = Target {
        rows: m as u64,
        chip,
    };
    let splits = split_k(knobs, &target, m, n, k);
    let mid_rows = knobs.at("trellis_metal", "mid_rows", &target).unwrap_or(16);
    let pf32_max_rows = knobs
        .at("trellis_metal", "pf32_max_rows", &target)
        .unwrap_or(32);
    let (suh, svh) = match d.turn {
        Some([u, v]) => (Some(u), Some(v)),
        None => (None, None),
    };
    let kernel = TrellisMetal {
        shape: [m, n, k],
        splits,
        mid_rows,
        pf32_max_rows,
        bits: d.bits,
        book: d.book,
        turned_in: suh.is_some(),
        turned_out: suh.is_some(),
        scale_out: svh.is_some(),
        half_in: false,
        form: d.form,
    };
    build_drafts(kernel, d.x, d.w, suh, svh)
}

/// Matches `Hadamard(Matmul(Hadamard(Mul(x, suh)), w))` without trailing `svh`.
fn eval_unscaled_rotated(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let Unscaled { x, w, suh, block } = tree.site::<Unscaled>(at)?;
    if block != BLOCK as u32 {
        return None;
    }
    let node = tree.node(at);
    let form = tree.node(w).form;
    if !form.name().starts_with("trellis") {
        return None;
    }
    if node.form.name() != "f32" {
        return Some(Err(format!("output form {}", node.form.name())));
    }
    let Some((bits, book)) = parse_form(form.name()) else {
        return Some(Err(format!("unsupported trellis form {}", form.name())));
    };
    let [n, k] = tree.node(w).shape[..] else {
        return Some(Err("trellis weight is not 2D".into()));
    };
    if !tree.leaf(w) {
        return Some(Err("trellis weight is not a direct leaf".into()));
    }
    if !n.is_multiple_of(BLOCK) || !k.is_multiple_of(BLOCK) {
        return Some(Err(format!("shape {n}x{k} must divide by {BLOCK}")));
    }
    if tree.node(x).form.name() != "f32" {
        return Some(Err(format!("input form {}", tree.node(x).form.name())));
    }
    let m = tree.elements(x) / k;
    if m == 0 {
        return Some(Err("m=0".into()));
    }
    if tree.elements(suh) != k || tree.node(suh).form.name() != "f32" {
        return Some(Err("rotation scale mismatch".into()));
    }
    let target = Target {
        rows: m as u64,
        chip: &tree.chip,
    };
    let splits = split_k(&tree.knobs, &target, m, n, k);
    let mid_rows = tree
        .knobs
        .at("trellis_metal", "mid_rows", &target)
        .unwrap_or(16);
    let pf32_max_rows = tree
        .knobs
        .at("trellis_metal", "pf32_max_rows", &target)
        .unwrap_or(32);
    let kernel = TrellisMetal {
        shape: [m, n, k],
        splits,
        mid_rows,
        pf32_max_rows,
        bits,
        book,
        turned_in: true,
        turned_out: true,
        scale_out: false,
        half_in: false,
        form,
    };
    Some(Ok(build_drafts(kernel, x, w, Some(suh), None)))
}

fn eval_metal(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    if let Some(res) = Dense::find(tree, at, BLOCK) {
        return Some(res.map(|d| drafts(&d, &tree.knobs, &tree.chip)));
    }
    eval_unscaled_rotated(tree, at)
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    eval_metal(tree, at)?.ok()
}

fn why(tree: &Tree, at: T) -> Option<String> {
    eval_metal(tree, at)?.err()
}

tessera_lower::rule!("trellis_metal", propose, why = why, lacks = LACKS);

/// Picked expert matmuls on Metal. Zero `bits` means mixed.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.site.form.suffixed(if self.site.turned { "picked_metal_t" } else { "picked_metal" }),
    sizes = [self.site.rows, self.site.n, self.site.k],
    work = self.site.rows * self.site.n * self.site.k,
    guess = GUESS,
    accepts = self.site.accepts(input, form),
    emits = crate::f32_only,
    needs = picked_needs(),
    order = Order::PerConfig,
    source = fixed(picked_entry(self)),
    launches = picked_launches,
    load = Some(self.site.load(BLOCK, THREADS)),
    load_key = tessera_lower::load_key((
        self.site.rows,
        self.site.n,
        self.site.k,
        self.site.repeat,
        self.site.turned,
        self.site.post,
        self.site.form.name(),
    )),
)]
struct PickedTrellisMetal {
    site: Coded,
    bits: u32,
    book: u32,
}

fn picked_entry(p: &PickedTrellisMetal) -> &'static str {
    if p.book == 2 && p.site.turned {
        "tm_pickmix_pmcgx_t"
    } else {
        "tm_picked_gen"
    }
}

fn picked_needs() -> Needs {
    Needs {
        lanes: 32,
        group_bytes: DEC_SMEM,
        group_threads: THREADS,
        compiler: true,
        lacks: LACKS,
        ..Needs::default()
    }
}

fn picked_launches(p: &PickedTrellisMetal, step: &Step) -> Vec<Launch> {
    let shape = Shape::Grid {
        across: p.site.n / BLOCK,
        down: p.site.rows,
        threads: THREADS,
    };
    let args = p.site.args(step, p.bits, p.book);
    vec![Launch { args, shape }]
}

/// Groups routed row indices by expert into work tiles.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "picked_metal_group",
    sizes = [self.rows, self.count, self.bm],
    work = self.rows + self.count,
    guess = GUESS,
    accepts = pick_group_accepts,
    emits = crate::f32_only,
    needs = pick_group_needs(),
    order = Order::PerConfig,
    source = fixed("tm_pick_group"),
    launches = pick_group_launches,
    load = pick_group_load,
)]
struct MetalPickGroup {
    rows: usize,
    count: usize,
    first: usize,
    bm: usize,
}

fn pick_group_accepts(_: &MetalPickGroup, _: usize, form: &dyn Stored) -> bool {
    form.name() == "u32"
}

fn pick_group_needs() -> Needs {
    Needs {
        lanes: 32,
        group_bytes: GROUP_SMEM,
        group_threads: THREADS,
        compiler: true,
        lacks: LACKS,
        ..Needs::default()
    }
}

fn max_pick_tiles(rows: usize, count: usize, bm: usize) -> usize {
    rows.min(rows / bm + count + 1)
}

fn pick_group_load(g: &MetalPickGroup, _: usize) -> Option<Load> {
    let tiles = max_pick_tiles(g.rows, g.count, g.bm);
    Some(group_load(g.rows, tiles, THREADS, GROUP_SMEM))
}

fn pick_group_launches(g: &MetalPickGroup, step: &Step) -> Vec<Launch> {
    group_launch(step, [g.rows, g.count, g.first, g.bm], THREADS)
}

/// Grouped decode (`bm = 4`) and MMA prefill on Metal.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.site.form.suffixed(picked_grouped_name(self)),
    sizes = [self.site.rows, self.site.n, self.site.k],
    work = self.site.rows * self.site.n * self.site.k,
    guess = GUESS,
    accepts = picked_pf_accepts,
    emits = crate::f32_only,
    needs = picked_pf_needs(self),
    order = Order::PerConfig,
    source = fixed(picked_pf_entry(self)),
    launches = picked_pf_launches,
    load = picked_pf_load,
)]
struct PickedTrellisPfMetal {
    site: Coded,
    bits: u32,
    book: u32,
    bm: usize,
}

fn picked_grouped_name(p: &PickedTrellisPfMetal) -> &'static str {
    match (p.bm == GRP_BM, p.site.turned) {
        (true, true) => "picked_metal_grp_t",
        (true, false) => "picked_metal_grp",
        (false, true) => "picked_metal_pf_t",
        (false, false) => "picked_metal_pf",
    }
}

fn picked_pf_accepts(p: &PickedTrellisPfMetal, input: usize, form: &dyn Stored) -> bool {
    match input {
        2 => form.name() == "f32",
        _ => p.site.accepts(input, form),
    }
}

fn picked_pf_fast(p: &PickedTrellisPfMetal) -> bool {
    p.book == 2 && p.site.turned
}

fn picked_pf_entry(p: &PickedTrellisPfMetal) -> &'static str {
    match (picked_pf_fast(p), p.bm) {
        (true, GRP_BM) => "tm_pickgrp_pmcgx_t",
        (false, GRP_BM) => "tm_pickgrp_gen",
        (true, 16) => "tm_pickmix_pf16_pmcgx_t",
        (true, _) => "tm_pickmix_pf32_pmcgx_t",
        (false, 16) => "tm_pick_pf16_gen",
        (false, _) => "tm_pick_pf32_gen",
    }
}

fn picked_pf_smem(p: &PickedTrellisPfMetal) -> usize {
    if p.bm == GRP_BM {
        GRP_SMEM
    } else if picked_pf_fast(p) {
        (p.bm * 128 + 4 * 32 * 20) * 2 + p.bm * 4
    } else {
        (p.bm * 132 + 8 * 16 * 20) * 4 + p.bm * 4
    }
}

fn picked_pf_threads(p: &PickedTrellisPfMetal) -> usize {
    if p.bm != GRP_BM && picked_pf_fast(p) {
        128
    } else {
        THREADS
    }
}

fn picked_pf_needs(p: &PickedTrellisPfMetal) -> Needs {
    Needs {
        lanes: 32,
        group_bytes: picked_pf_smem(p),
        group_threads: picked_pf_threads(p),
        tile: p.bm != GRP_BM,
        compiler: true,
        lacks: LACKS,
        ..Needs::default()
    }
}

fn picked_pf_load(p: &PickedTrellisPfMetal, _: usize) -> Option<Load> {
    let s = p.site;
    let tiles = max_pick_tiles(s.rows, s.count, p.bm);
    let active = if p.bm == GRP_BM {
        let c = s.count.max(1) as f64;
        (c * (1.0 - (1.0 - 1.0 / c).powi(s.rows as i32)))
            .ceil()
            .max(1.0) as usize
    } else {
        s.count * s.rows.div_ceil(s.count.max(1)).div_ceil(p.bm)
    };
    let groups = (s.n / BLOCK) * tiles;
    let out = s.rows * s.n;
    let mut reads = vec![
        s.form.bytes(active * s.n * s.k) as f64,
        (4 * (s.rows / s.repeat) * s.k) as f64,
        (4 * (1 + 3 * tiles + s.rows)) as f64,
    ];
    if s.turned {
        reads.extend([(4 * active * s.k) as f64, (4 * active * s.n) as f64]);
    }
    match s.post {
        1 => reads.push((4 * s.n) as f64),
        2 => reads.push((4 * out) as f64),
        _ => {}
    }
    Some(Load {
        threads: groups * picked_pf_threads(p),
        group: picked_pf_threads(p),
        trips: (s.k / BLOCK) as f64,
        reads,
        written: (4 * out) as f64,
        flight: if p.bm == GRP_BM { 512.0 } else { 1024.0 },
        group_bytes: picked_pf_smem(p) as f64,
        ..Load::default()
    })
}

fn picked_pf_launches(p: &PickedTrellisPfMetal, step: &Step) -> Vec<Launch> {
    let tiles = max_pick_tiles(p.site.rows, p.site.count, p.bm);
    let nblk = p.site.n / BLOCK;
    let (across, down) = if p.bm == GRP_BM {
        (tiles, nblk)
    } else {
        (nblk, tiles)
    };
    let shape = Shape::Grid {
        across,
        down,
        threads: picked_pf_threads(p),
    };
    let args = p.site.args(step, p.bits, p.book);
    vec![Launch { args, shape }]
}

/// Matches rotated or plain picked trellis matmuls of either kind.
fn propose_picked(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (site, reads) = Coded::find(tree, at, BLOCK)?;
    if site.any_bf16() {
        return None;
    }
    let name = site.form.name();
    let mixed = parse_mix_form(name).map(|book| (0, book));
    let (bits, book) = parse_form(name).or(mixed)?;
    let target = Target {
        rows: site.rows as u64,
        chip: &tree.chip,
    };
    let group_min = tree
        .knobs
        .at("picked_trellis_metal", "group_min_rows", &target)
        .unwrap_or(16);
    if site.count <= MAX_GROUP_EXPERTS && site.rows >= group_min {
        let pf_min = tree
            .knobs
            .at("picked_trellis_metal", "pf_min_rows", &target)
            .unwrap_or(64);
        let pf_density = tree
            .knobs
            .at("picked_trellis_metal", "pf_density", &target)
            .unwrap_or(2);
        let bm32_per = tree
            .knobs
            .at("picked_trellis_metal", "pf_bm32_per_expert", &target)
            .unwrap_or(16);
        let prefill = site.rows >= pf_min && site.rows >= site.count.saturating_mul(pf_density);
        let bm = if !prefill {
            GRP_BM
        } else if site.rows > site.count.saturating_mul(bm32_per) {
            32
        } else {
            16
        };
        let tiles = max_pick_tiles(site.rows, site.count, bm);
        let meta_len = 1 + 3 * tiles + site.rows;
        let group = MetalPickGroup {
            rows: site.rows,
            count: site.count,
            first: site.first,
            bm,
        };
        let grouped = PickedTrellisPfMetal {
            site,
            bits,
            book,
            bm,
        };
        let mut grouped_reads: Vec<Read> = reads.iter().copied().map(Read::Node).collect();
        grouped_reads[2] = Read::Draft(0);
        return Some(vec![
            Draft::new(group, [Read::Node(reads[2])], meta_len),
            Draft::new(grouped, grouped_reads, site.rows * site.n),
        ]);
    }
    let kernel = PickedTrellisMetal { site, bits, book };
    Some(vec![Draft::new(kernel, reads, site.rows * site.n)])
}

fn picked_why(_: &Tree, _: T) -> Option<String> {
    None
}

tessera_lower::rule!(
    "picked_trellis_metal",
    propose_picked,
    why = picked_why,
    lacks = LACKS
);
