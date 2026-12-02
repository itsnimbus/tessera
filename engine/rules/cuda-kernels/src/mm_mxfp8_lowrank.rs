//! Blackwell MXFP8 low-rank matmul rules (128x64 prepped, 32xN direct).

use tessera_device::cuda_rule;
use tessera_graph::{Act, Op, Order, Stage};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Compute, Draft, Kernel, Launch, Load, Needs, Ops, Read, Shape, Source, Step, T, Term,
    Tree, load_key,
};

const THREADS: usize = 256;
const MIN_M: usize = 64;
const MAX_M: usize = 65_535;
const MIN_N: usize = 16;
const MAX_N: usize = 512;
const MAX_N_DIRECT: usize = 320;
const MIN_K: usize = 256;
const MAX_K: usize = 1 << 20;
const LR_SMEM: usize = 2 * (64 * 36 + 128 * 32 + 128) * 4;
const LR_DIR_SMEM: usize = (2 * 128 * 36 + 32 * 32 + 32) * 4;

mod base {
    use super::{Draft, T, Tree, propose_for};

    tessera_lower::kernel_base! {
        abstract {}
        concrete {
            threads: LR_THREADS = 256;
            prep_groups: LR_PREP_GROUPS = 4;
            mm_groups: LR_MM_GROUPS = 1;
            dir_groups: LR_DIR_GROUPS = 2;
            red_groups: LR_RED_GROUPS = 4;
        }
    }

    const fn required(_: &Port) -> &'static [&'static str] {
        &[
            "threads",
            "prep_groups",
            "mm_groups",
            "dir_groups",
            "red_groups",
        ]
    }

    pub fn check(tree: &Tree, at: T, port: &'static Port) -> Option<Result<Vec<Draft>, String>> {
        propose_for(tree, at, false, port).map(Ok)
    }
}

tessera_lower::kernel_module! {
    file = "mm_mxfp8_lowrank.cu",
    base = base,
    rule = "cuda_mm_mxfp8_lowrank",
    needs = [mxfp8_tile],
}

fn form_bf16(form: &dyn Stored) -> Option<bool> {
    match form.name() {
        n if n == F32_FORM.name() => Some(false),
        n if n == BF16_FORM.name() => Some(true),
        _ => None,
    }
}

fn prep_len(m: usize, k: usize) -> Option<usize> {
    m.checked_mul(k)?.checked_div(128)?.checked_mul(33)
}

fn pick_divisor(n: usize, want: usize, cap: usize) -> usize {
    let hi = cap.min(n);
    let mut best = 1;
    let mut best_diff = want.saturating_sub(1);
    for d in 2..=hi {
        if !n.is_multiple_of(d) {
            continue;
        }
        let diff = d.abs_diff(want);
        if diff < best_diff || (diff == best_diff && d > best) {
            best = d;
            best_diff = diff;
        }
    }
    best
}

fn pick_ks(m: usize, n: usize, k: usize, min_groups: usize, target: usize, cap: usize) -> usize {
    if !k.is_multiple_of(512) {
        return 1;
    }
    let q_chunks = k / 512;
    let base = n.div_ceil(64) * m.div_ceil(128);
    if q_chunks <= 1 || base >= min_groups {
        return 1;
    }
    let hi = cap.min(q_chunks);
    let want = target.div_ceil(base).clamp(1, hi);
    pick_divisor(q_chunks, want, hi)
}

fn pick_ks_direct(m: usize, k: usize, min_groups: usize, target: usize, cap: usize) -> usize {
    let chunks = k / 128;
    let base = m.div_ceil(32);
    if chunks <= 1 || base >= min_groups {
        return 1;
    }
    let hi = cap.min(chunks);
    let want = target.div_ceil(base).clamp(1, hi);
    pick_divisor(chunks, want, hi)
}

/// Quantizes activations into planar E4M3 data and UE8M0 scales.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_mm_mxfp8_lowrank_prep",
    sizes = [self.m, self.k],
    work = self.m * self.k,
    accepts = lr_prep_accepts,
    emits = f32_only,
    needs = lr_prep_needs(),
    order = Order::PerConfig,
    source = lr_prep_source(self),
    launches = lr_prep_launches,
    shape = Shape::grid(((self.k / 32).div_ceil(32), self.m), THREADS),
    load = lr_prep_load,
    load_key = load_key((self.m, self.k, self.x_bf16, self.tune)),
    shared,
    unproven,
)]
struct LowrankPrep {
    m: usize,
    k: usize,
    x_bf16: bool,
    tune: base::Tune,
}

fn f32_only(_: &LowrankPrep, form: &dyn Stored) -> bool {
    form.name() == F32_FORM.name()
}

fn lr_prep_accepts(p: &LowrankPrep, _: usize, form: &dyn Stored) -> bool {
    form_bf16(form) == Some(p.x_bf16)
}

fn lr_prep_needs() -> Needs {
    PORT.module.needs(0, THREADS)
}

fn lr_prep_source(p: &LowrankPrep) -> Source {
    let entry = if p.x_bf16 {
        "cuda_mm_mxfp8_lr_prep_bf16"
    } else {
        "cuda_mm_mxfp8_lr_prep_f32"
    };
    PORT.source(p.tune, entry)
}

fn lr_prep_load(p: &LowrankPrep, _: usize) -> Option<Load> {
    let across = (p.k / 32).div_ceil(32);
    let x_elem = if p.x_bf16 { 2 } else { 4 };
    let out_bytes = (4 * prep_len(p.m, p.k)?) as f64;
    let mut load = Load {
        threads: across * p.m * THREADS,
        group: THREADS,
        trips: 1.0,
        reads: vec![(x_elem * p.m * p.k) as f64],
        written: out_bytes,
        flight: 512.0,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    Some(load)
}

fn lr_prep_launches(p: &LowrankPrep, step: &Step) -> Vec<Launch> {
    vec![Launch {
        args: vec![step.read(0), step.out(), Arg::count(p.m), Arg::count(p.k)],
        shape: p.shape().expect("a grid"),
    }]
}

/// Blackwell 128x64 MXFP8 matmul with fused epilogue or split-K.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.ks > 1 { "cuda_mm_mxfp8_lowrank_sk" } else { "cuda_mm_mxfp8_lowrank" },
    sizes = [self.m, self.n, self.k],
    work = self.m * self.n * self.k,
    accepts = lr_mm_accepts,
    emits = lr_mm_emits,
    needs = lr_mm_needs(),
    order = Order::PerConfig,
    source = lr_mm_source(self),
    launches = lr_mm_launches,
    shape = Shape::grid((self.n.div_ceil(64) * self.ks, self.m.div_ceil(128)), THREADS),
    load = lr_mm_load,
    load_key = load_key((
        self.m,
        self.n,
        self.k,
        self.ks,
        self.mode,
        self.a.to_bits(),
        self.b.to_bits(),
        self.y_bf16,
        self.flags,
        self.tune,
    )),
    unproven,
)]
struct LowrankMm {
    m: usize,
    n: usize,
    k: usize,
    ks: usize,
    mode: u32,
    a: f32,
    b: f32,
    y_bf16: bool,
    flags: u32,
    w_form: &'static dyn Stored,
    tune: base::Tune,
}

fn lr_mm_accepts(k: &LowrankMm, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == F32_FORM.name(),
        1 => form.name() == k.w_form.name(),
        _ => false,
    }
}

fn lr_mm_emits(k: &LowrankMm, form: &dyn Stored) -> bool {
    if k.ks > 1 {
        form.name() == F32_FORM.name()
    } else {
        form_bf16(form) == Some(k.y_bf16)
    }
}

fn lr_mm_needs() -> Needs {
    Needs {
        dynamic_shared: LR_SMEM,
        ..PORT.module.needs(0, THREADS)
    }
}

fn lr_mm_source(k: &LowrankMm) -> Source {
    let entry = if k.ks > 1 {
        "cuda_mm_mxfp8_lr_128x64_sk"
    } else if k.y_bf16 {
        "cuda_mm_mxfp8_lr_128x64_bf16"
    } else {
        "cuda_mm_mxfp8_lr_128x64_f32"
    };
    PORT.source(k.tune, entry)
}

fn lr_mm_load(k: &LowrankMm, _: usize) -> Option<Load> {
    let groups = k.n.div_ceil(64) * k.ks * k.m.div_ceil(128);
    let y_elem = if k.ks > 1 || !k.y_bf16 { 4 } else { 2 };
    let reads = vec![
        k.w_form.bytes(k.n * k.k) as f64,
        (4 * prep_len(k.m, k.k)?) as f64,
    ];
    let trip = Ops {
        fp8_flops: (2 * 128 * 64 * 128 / THREADS) as f64,
        loads: 6.25,
        width: 16.0,
        fresh: 1.0,
        ..Ops::default()
    };
    Some(Load {
        threads: groups * THREADS,
        group: THREADS,
        trips: k.k as f64 / (128.0 * k.ks as f64),
        trip,
        reads,
        written: (y_elem * k.ks * k.m * k.n) as f64,
        flight: 1024.0,
        ..Load::default()
    })
}

#[allow(clippy::too_many_arguments)]
fn lr_kernel_launches(
    step: &Step,
    m: usize,
    n: usize,
    k: usize,
    ks: usize,
    mode: u32,
    a: f32,
    b: f32,
    flags: u32,
    shape: Shape,
) -> Vec<Launch> {
    let mut args = vec![
        step.read(0),
        step.read(1),
        step.out(),
        Arg::count(m),
        Arg::count(n),
        Arg::count(k),
    ];
    if ks > 1 {
        args.push(Arg::count(ks));
    } else {
        args.push(Arg::value(&mode));
        args.push(Arg::value(&a));
        args.push(Arg::value(&b));
        args.push(Arg::value(&flags));
    }
    vec![Launch { args, shape }]
}

fn lr_mm_launches(k: &LowrankMm, step: &Step) -> Vec<Launch> {
    lr_kernel_launches(
        step,
        k.m,
        k.n,
        k.k,
        k.ks,
        k.mode,
        k.a,
        k.b,
        k.flags,
        k.shape().expect("a grid"),
    )
}

/// Single-pass Blackwell MXFP8 32xN matmul with inline X quantization.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.ks > 1 { "cuda_mm_mxfp8_lowrank_direct_sk" } else { "cuda_mm_mxfp8_lowrank_direct" },
    sizes = [self.m, self.n, self.k],
    work = self.m * self.n * self.k,
    accepts = lr_dir_accepts,
    emits = lr_dir_emits,
    needs = lr_dir_needs(),
    order = Order::PerConfig,
    source = lr_dir_source(self),
    launches = lr_dir_launches,
    shape = Shape::grid((self.ks, self.m.div_ceil(32)), THREADS),
    load = lr_dir_load,
    load_key = load_key((
        self.m,
        self.n,
        self.k,
        self.ks,
        self.mode,
        self.a.to_bits(),
        self.b.to_bits(),
        self.x_bf16,
        self.y_bf16,
        self.flags,
        self.tune,
    )),
    unproven,
)]
struct LowrankDirect {
    m: usize,
    n: usize,
    k: usize,
    ks: usize,
    mode: u32,
    a: f32,
    b: f32,
    x_bf16: bool,
    y_bf16: bool,
    flags: u32,
    w_form: &'static dyn Stored,
    tune: base::Tune,
}

fn lr_dir_accepts(k: &LowrankDirect, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form_bf16(form) == Some(k.x_bf16),
        1 => form.name() == k.w_form.name(),
        _ => false,
    }
}

fn lr_dir_emits(k: &LowrankDirect, form: &dyn Stored) -> bool {
    if k.ks > 1 {
        form.name() == F32_FORM.name()
    } else {
        form_bf16(form) == Some(k.y_bf16)
    }
}

fn lr_dir_needs() -> Needs {
    Needs {
        dynamic_shared: LR_DIR_SMEM,
        ..PORT.module.needs(0, THREADS)
    }
}

fn lr_dir_source(k: &LowrankDirect) -> Source {
    let entry = match (k.ks > 1, k.x_bf16, k.y_bf16) {
        (true, false, _) => "cuda_mm_mxfp8_lr_dir_f32_sk",
        (false, false, false) => "cuda_mm_mxfp8_lr_dir_f32_f32",
        (false, false, true) => "cuda_mm_mxfp8_lr_dir_f32_bf16",
        (false, true, false) => "cuda_mm_mxfp8_lr_dir_bf16_f32",
        (false, true, true) => "cuda_mm_mxfp8_lr_dir_bf16_bf16",
        (true, true, _) => unreachable!("LowrankDirect split-K is gated to f32 inputs"),
    };
    PORT.source(k.tune, entry)
}

fn lr_dir_load(k: &LowrankDirect, _: usize) -> Option<Load> {
    let groups = k.ks * k.m.div_ceil(32);
    let x_elem = if k.x_bf16 { 2 } else { 4 };
    let y_elem = if k.ks > 1 || !k.y_bf16 { 4 } else { 2 };
    let reads = vec![
        k.w_form.bytes(k.n * k.k) as f64,
        (x_elem * k.m * k.k) as f64,
    ];
    let n_tiles = k.n.div_ceil(64) as f64;
    let stages = if k.n > 256 {
        3.0
    } else if k.n > 128 {
        2.0
    } else {
        1.0
    };
    let w_rows = if k.n > 256 {
        320.0
    } else if k.n > 128 {
        256.0
    } else {
        128.0
    };
    let trip = Ops {
        held: 128.0,
        float: 60.0,
        int: 48.0 + 16.0 * n_tiles,
        shared: 4.0 * stages + 8.0 * n_tiles,
        stores: 4.5,
        fp8_flops: (2 * 32 * k.n * 128 / THREADS) as f64,
        loads: 4.0 + (w_rows / 32.0) * 1.125,
        width: 16.0,
        fresh: 1.0,
        ..Ops::default()
    };
    Some(Load {
        threads: groups * THREADS,
        group: THREADS,
        trips: k.k as f64 / (128.0 * k.ks as f64),
        trip,
        reads,
        written: (y_elem * k.ks * k.m * k.n) as f64,
        flight: 1024.0,
        ..Load::default()
    })
}

fn lr_dir_launches(k: &LowrankDirect, step: &Step) -> Vec<Launch> {
    lr_kernel_launches(
        step,
        k.m,
        k.n,
        k.k,
        k.ks,
        k.mode,
        k.a,
        k.b,
        k.flags,
        k.shape().expect("a grid"),
    )
}

/// Split-K reduction with fused scale and activation epilogue.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_mm_mxfp8_lowrank_reduce",
    sizes = [self.m, self.n, self.ks],
    work = self.m * self.n * self.ks,
    accepts = lr_red_accepts,
    emits = lr_red_emits,
    needs = lr_prep_needs(),
    order = Order::PerConfig,
    source = lr_red_source(self),
    launches = lr_red_launches,
    shape = Shape::grid((((self.m * self.n) / 4).div_ceil(THREADS), 1), THREADS),
    load = lr_red_load,
    load_key = load_key((
        self.m,
        self.n,
        self.ks,
        self.mode,
        self.a.to_bits(),
        self.b.to_bits(),
        self.y_bf16,
        self.flags,
        self.tune,
    )),
    unproven,
)]
struct LowrankReduce {
    m: usize,
    n: usize,
    ks: usize,
    mode: u32,
    a: f32,
    b: f32,
    y_bf16: bool,
    flags: u32,
    tune: base::Tune,
}

fn lr_red_accepts(_: &LowrankReduce, input: usize, form: &dyn Stored) -> bool {
    input == 0 && form.name() == F32_FORM.name()
}

fn lr_red_emits(r: &LowrankReduce, form: &dyn Stored) -> bool {
    form_bf16(form) == Some(r.y_bf16)
}

fn lr_red_source(r: &LowrankReduce) -> Source {
    let entry = if r.y_bf16 {
        "cuda_mm_mxfp8_lr_reduce_bf16"
    } else {
        "cuda_mm_mxfp8_lr_reduce_f32"
    };
    PORT.source(r.tune, entry)
}

fn lr_red_load(r: &LowrankReduce, _: usize) -> Option<Load> {
    let groups = ((r.m * r.n) / 4).div_ceil(THREADS);
    let y_elem = if r.y_bf16 { 2 } else { 4 };
    Some(Load {
        threads: groups * THREADS,
        group: THREADS,
        trips: r.ks as f64,
        reads: vec![(4 * r.ks * r.m * r.n) as f64],
        written: (y_elem * r.m * r.n) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn lr_red_launches(r: &LowrankReduce, step: &Step) -> Vec<Launch> {
    vec![Launch {
        args: vec![
            step.read(0),
            step.out(),
            Arg::count(r.m),
            Arg::count(r.n),
            Arg::count(r.ks),
            Arg::value(&r.mode),
            Arg::value(&r.a),
            Arg::value(&r.b),
            Arg::value(&r.flags),
        ],
        shape: r.shape().expect("a grid"),
    }]
}

struct Site {
    mat: T,
    mode: u32,
    a: f32,
    b: f32,
    flags: u32,
}

fn unwrap_scale(tree: &Tree, id: T) -> (T, f32) {
    let node = tree.node(id);
    if let Term::Stage(Stage::Scale(s)) = node.term {
        return (node.args[0], s);
    }
    (id, 1.0)
}

fn match_site(tree: &Tree, at: T) -> Option<Site> {
    let (inner, b) = unwrap_scale(tree, at);
    if !b.is_finite() {
        return None;
    }
    let inner_bf16 = form_bf16(tree.node(inner).form)?;
    if inner != at && tree.root(inner) {
        return None;
    }
    let (mode, src) = match tree.node(inner).term {
        Term::Op(Op::Matmul) => {
            let round_mat = inner != at && inner_bf16;
            return Some(Site {
                mat: inner,
                mode: 0,
                a: b,
                b: 1.0,
                flags: u32::from(round_mat),
            });
        }
        Term::Stage(Stage::Act(Act::Silu)) => (1, tree.node(inner).args[0]),
        Term::Stage(Stage::Act(Act::Sigmoid)) => (2, tree.node(inner).args[0]),
        Term::Stage(Stage::Act(Act::Tanh)) => (3, tree.node(inner).args[0]),
        Term::Stage(Stage::Act(Act::Relu)) => (4, tree.node(inner).args[0]),
        _ => return None,
    };
    let src_bf16 = form_bf16(tree.node(src).form)?;
    if tree.root(src) {
        return None;
    }
    let (mat, a) = unwrap_scale(tree, src);
    if !a.is_finite() {
        return None;
    }
    let mat_bf16 = form_bf16(tree.node(mat).form)?;
    if mat != src && tree.root(mat) {
        return None;
    }
    if tree.node(mat).term != Term::Op(Op::Matmul) {
        return None;
    }
    let round_sc1 = mat != src && src_bf16;
    let round_act = inner != at && inner_bf16;
    let flags = u32::from(mat_bf16) | (u32::from(round_sc1) << 1) | (u32::from(round_act) << 2);
    Some(Site {
        mat,
        mode,
        a,
        b,
        flags,
    })
}

struct Matched {
    site: Site,
    x: T,
    w: T,
    w_form: &'static dyn Stored,
    x_bf16: bool,
    y_bf16: bool,
    m: usize,
    n: usize,
    k: usize,
}

fn match_lowrank(tree: &Tree, at: T, max_n: usize) -> Option<Matched> {
    let y_bf16 = form_bf16(tree.node(at).form)?;
    let site = match_site(tree, at)?;
    if tree.compute_at(site.mat) != Compute::Bf16 {
        return None;
    }
    let mat = tree.node(site.mat);
    let (x, w) = (mat.args[0], mat.args[1]);
    let w_form = tree.node(w).form;
    if !tree.leaf(w) || w_form.name() != "mxfp8" {
        return None;
    }
    let x_bf16 = form_bf16(tree.node(x).form)?;
    let [n, k] = tree.node(w).shape[..] else {
        return None;
    };
    if !(MIN_N..=max_n).contains(&n)
        || !n.is_multiple_of(16)
        || !(MIN_K..=MAX_K).contains(&k)
        || !k.is_multiple_of(256)
    {
        return None;
    }
    if tree.node(x).shape.last() != Some(&k) || tree.node(at).shape.last() != Some(&n) {
        return None;
    }
    let total_x = tree.elements(x);
    if total_x == 0 || !total_x.is_multiple_of(k) {
        return None;
    }
    let m = total_x / k;
    if !(MIN_M..=MAX_M).contains(&m) || tree.elements(at) != m.checked_mul(n)? {
        return None;
    }
    Some(Matched {
        site,
        x,
        w,
        w_form,
        x_bf16,
        y_bf16,
        m,
        n,
        k,
    })
}

fn choose_ks(base_ks: usize, wide_ks: usize, wide: bool) -> Option<usize> {
    if !wide {
        return Some(base_ks);
    }
    (wide_ks > base_ks).then_some(wide_ks)
}

fn lr_reduce(matched: &Matched, ks: usize, tune: base::Tune, src: Read) -> Draft {
    let red = LowrankReduce {
        m: matched.m,
        n: matched.n,
        ks,
        mode: matched.site.mode,
        a: matched.site.a,
        b: matched.site.b,
        y_bf16: matched.y_bf16,
        flags: matched.site.flags,
        tune,
    };
    Draft::new(red, [src], matched.m * matched.n)
}

fn mm_epi(matched: &Matched, ks: usize, part_n: usize) -> (u32, f32, f32, bool, u32, usize) {
    if ks > 1 {
        (0, 1.0, 1.0, false, 0, part_n)
    } else {
        let s = &matched.site;
        (
            s.mode,
            s.a,
            s.b,
            matched.y_bf16,
            s.flags,
            matched.m * matched.n,
        )
    }
}

fn fits_u32(m: usize, n: usize, k: usize, ks: usize) -> Option<usize> {
    let part_n = ks.checked_mul(m)?.checked_mul(n)?;
    u32::try_from(m).ok()?;
    u32::try_from(n).ok()?;
    u32::try_from(k).ok()?;
    u32::try_from(ks).ok()?;
    u32::try_from((m * n / 4).div_ceil(THREADS)).ok()?;
    Some(part_n)
}

fn propose_plan(
    tree: &Tree,
    at: T,
    direct: bool,
    wide: bool,
    port: &'static base::Port,
) -> Option<Vec<Draft>> {
    let matched = match_lowrank(tree, at, if direct { MAX_N_DIRECT } else { MAX_N })?;
    let (m, n, k) = (matched.m, matched.n, matched.k);
    if direct && wide && matched.x_bf16 {
        return None;
    }
    let ks = if direct {
        let base_ks = if matched.x_bf16 {
            1
        } else {
            pick_ks_direct(m, k, 48, 48, 4)
        };
        choose_ks(base_ks, pick_ks_direct(m, k, 170, 300, 8), wide)?
    } else {
        let base_ks = pick_ks(m, n, k, 48, 48, 4);
        choose_ks(base_ks, pick_ks(m, n, k, 128, 160, 8), wide)?
    };
    let part_n = fits_u32(m, n, k, ks)?;
    let tune = port.tune(
        &tree.knobs,
        &Target {
            rows: m as u64,
            chip: &tree.chip,
        },
    );
    let (mode, a, b, y_bf16, flags, mm_len) = mm_epi(&matched, ks, part_n);
    let mut drafts = if direct {
        let mm = LowrankDirect {
            m,
            n,
            k,
            ks,
            mode,
            a,
            b,
            x_bf16: matched.x_bf16,
            y_bf16,
            flags,
            w_form: matched.w_form,
            tune,
        };
        vec![Draft::new(
            mm,
            [Read::Node(matched.x), Read::Node(matched.w)],
            mm_len,
        )]
    } else {
        let prep_n = prep_len(m, k)?;
        u32::try_from(n.div_ceil(64).checked_mul(ks)?).ok()?;
        let prep = LowrankPrep {
            m,
            k,
            x_bf16: matched.x_bf16,
            tune,
        };
        let mm = LowrankMm {
            m,
            n,
            k,
            ks,
            mode,
            a,
            b,
            y_bf16,
            flags,
            w_form: matched.w_form,
            tune,
        };
        vec![
            Draft::new(prep, [Read::Node(matched.x)], prep_n),
            Draft::new(mm, [Read::Draft(0), Read::Node(matched.w)], mm_len),
        ]
    };
    if ks > 1 {
        let src = Read::Draft(drafts.len() - 1);
        drafts.push(lr_reduce(&matched, ks, tune, src));
    }
    Some(drafts)
}

fn propose_for(tree: &Tree, at: T, wide: bool, port: &'static base::Port) -> Option<Vec<Draft>> {
    propose_plan(tree, at, false, wide, port)
}

fn propose_wide(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose_plan(tree, at, false, true, &PORT)
}

fn propose_direct(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose_plan(tree, at, true, false, &PORT)
}

fn propose_direct_wide(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose_plan(tree, at, true, true, &PORT)
}

cuda_rule!("cuda_mm_mxfp8_lowrank_wide", propose_wide);
cuda_rule!("cuda_mm_mxfp8_lowrank_direct", propose_direct);
cuda_rule!("cuda_mm_mxfp8_lowrank_direct_wide", propose_direct_wide);
