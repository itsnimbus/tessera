//! Metal bf16 matrix-unit matmul with adaptive tiles and fused post-ops.

use tessera_graph::{Act, Op, Order, Stage, View};
use tessera_linear::Product;
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::kernels::MapStage;
use tessera_lower::{
    Arg, Backend, Compute, Draft, GUESS, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T,
    Term, Tree, sites,
};

use crate::tiled_metal_knobs::{
    BLOCK_8X64, BLOCK_32X32, BLOCK_32X64, BLOCK_64X64, TileKind, TiledPolicy,
};

const THREADS: usize = 128;
/// Staged bf16 elements a row holds, padding included.
const STRIDE: usize = 40;
/// Staged bf16 row stride for `BK = 64` tiles.
const STRIDE_64: usize = 72;
/// Shared bytes for `TiledMetalGate2` (`a`, `wf`, `wg`).
const GATE2_SMEM: usize = 2 * (BLOCK_32X64.0 + 2 * BLOCK_32X64.1) * STRIDE;
/// Shared bytes for `TiledMetalCatRms` (`a`, `b`, `inv_rms`).
const CAT_RMS_SMEM: usize = 2 * (BLOCK_32X64.0 + BLOCK_32X64.1) * STRIDE + 64 * 4;
/// Row blocks in one band when `x` outweighs `w`.
const BAND: usize = 8;
const SMALL_GATE_MAX_M: usize = 8;
const SMALL_GATE_SUB: usize = 4;
const SMALL_GATE_COLS: usize = THREADS / SMALL_GATE_SUB;
const SMALL_GATE_K_TILE: usize = 128;
const THIN_MIN_ROWS: usize = 16;
const THIN_MAX_W_BYTES: usize = 64;
pub(crate) const LACKS: &[Backend] = Backend::Metal.others();
const SOURCE: &str = include_str!("tiled_metal.metal");
const GATE2_SMALL_SOURCE: &str = include_str!("gate2_small.metal");

/// Elementwise post-op fused into `TiledMetal`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub(crate) enum PostOp {
    None = 0,
    Tanh = 1,
    Sigmoid = 2,
    SigmoidMul = 3,
    TanhMul = 4,
}

impl PostOp {
    pub(crate) fn from_product(product: &Product) -> Option<Self> {
        match (
            product.other_forms.as_slice(),
            product.after.stages.as_slice(),
        ) {
            ([], []) => Some(Self::None),
            ([], [MapStage::Act(Act::Tanh)]) => Some(Self::Tanh),
            ([], [MapStage::Act(Act::Sigmoid)]) => Some(Self::Sigmoid),
            ([other], [MapStage::Act(Act::Sigmoid), MapStage::Mul])
                if other.name() == "f32" && product.after.sum == 0 =>
            {
                Some(Self::SigmoidMul)
            }
            ([other], [MapStage::Act(Act::Tanh), MapStage::Mul])
                if other.name() == "f32" && product.after.sum == 0 =>
            {
                Some(Self::TanhMul)
            }
            _ => None,
        }
    }

    pub(crate) fn has_other(self) -> bool {
        matches!(self, Self::SigmoidMul | Self::TanhMul)
    }
}

/// `x[m, k]` times bf16 `w[n, k]^T`, optional post-op.
#[derive(Clone, Debug, Kernel)]
#[launch(
    name = self.product.form.suffixed("tiled_metal"),
    sizes = self.product.sizes(),
    work = self.product.work(),
    guess = GUESS,
    accepts = self.product.accepts(input, form),
    emits = self.product.emits(form),
    needs = needs(self.smem(), true),
    order = Order::PerConfig,
    source = source(self),
    launches = launches,
    load = load,
    load_key = self.product.key_with((self.post, self.tile)),
)]
struct TiledMetal {
    product: Product,
    post: PostOp,
    tile: TileKind,
}

impl TiledMetal {
    fn block(&self) -> (usize, usize, usize) {
        self.tile.block()
    }

    fn smem(&self) -> usize {
        let (bm, bn, bk) = self.block();
        let stride = if bk == BLOCK_8X64.2 {
            STRIDE_64
        } else {
            STRIDE
        };
        2 * (bm + bn) * stride
    }
}

fn source(t: &TiledMetal) -> Source {
    let entry = match (t.tile, t.post.has_other()) {
        (TileKind::T8x64, true) => "tiled_bf16_8x64_gate",
        (TileKind::T8x64, false) => "tiled_bf16_8x64",
        (TileKind::T64x64, true) => "tiled_metal_bf16_64x64_gate",
        (TileKind::T64x64, false) => "tiled_metal_bf16_64x64",
        (TileKind::T32x64, true) => "tiled_metal_bf16_gate",
        (TileKind::T32x64, false) => "tiled_metal_bf16",
        (TileKind::T64x32, true) => "tiled_metal_bf16_64x32_gate",
        (TileKind::T64x32, false) => "tiled_metal_bf16_64x32",
        (TileKind::T32x32, true) => "tiled_metal_bf16_32x32_gate",
        (TileKind::T32x32, false) => "tiled_metal_bf16_32x32",
    };
    Source::metal(SOURCE, entry)
}

fn needs(group_bytes: usize, tile: bool) -> Needs {
    Needs {
        lanes: 32,
        group_bytes,
        group_threads: THREADS,
        tile,
        compiler: true,
        msl_bfloat: true,
        lacks: LACKS,
        ..Needs::default()
    }
}

fn groups(t: &TiledMetal) -> (usize, usize) {
    let (bm, bn, _) = t.block();
    (t.product.m.div_ceil(bm), t.product.n.div_ceil(bn))
}

fn tiled_load(
    m: usize,
    n: usize,
    k: usize,
    (bm, bn, bk): (usize, usize, usize),
    smem: usize,
    reads: Vec<f64>,
    w_mult: usize,
) -> Load {
    let (gm, gn) = (m.div_ceil(bm), n.div_ceil(bn));
    let x_loads = (bm * bk) as f64 / (4 * THREADS) as f64;
    let w_loads = (w_mult * bn * bk) as f64 / (8 * THREADS) as f64;
    let mut load = Load {
        threads: gm * gn * THREADS,
        group: THREADS,
        trips: k.div_ceil(bk) as f64,
        reads,
        written: (4 * m * n) as f64,
        flight: ((x_loads + w_loads) * 16.0).max(16.0),
        group_bytes: smem as f64,
        ..Load::default()
    };
    load.trip.bf16_flops = (2 * w_mult * bm * bn * bk / THREADS) as f64;
    // Staged bf16 pairs fill one float each.
    load.trip.shared = ((bm + w_mult * bn) * bk / 2 / THREADS) as f64;
    load.trip.loads = x_loads + w_loads;
    load.trip.width = 16.0;
    load.trip.fresh = 1.0;
    load.trip.stores = x_loads + w_loads;
    load.trip.held = (w_mult * bm * bn / THREADS) as f64;
    load
}

fn load(t: &TiledMetal, _: usize) -> Option<Load> {
    let Product { m, n, k, .. } = t.product;
    let (gm, _) = groups(t);
    // `x` stays cached. `w` streams once per band.
    let band = if n >= 2 * m { gm } else { BAND.min(gm) };
    let mut reads = vec![(4 * m * k) as f64];
    reads.extend((0..gm.div_ceil(band)).map(|_| (2 * n * k) as f64));
    if t.post.has_other() {
        reads.push((4 * m * n) as f64);
    }
    Some(tiled_load(m, n, k, t.block(), t.smem(), reads, 1))
}

fn launches(t: &TiledMetal, step: &Step) -> Vec<Launch> {
    let Product { m, n, k, .. } = t.product;
    let (gm, gn) = groups(t);
    let shape = Shape::Grid {
        across: gm * gn,
        down: 1,
        threads: THREADS,
    };
    t.product.launch(step, &[m, n, k, t.post as usize], shape)
}

pub(crate) fn cat_accepts(input: usize, form: &dyn Stored) -> bool {
    match input {
        2 => form.name() == BF16_FORM.name(),
        _ => form.name() == F32_FORM.name(),
    }
}

fn cat_common_load(
    m: usize,
    n: usize,
    k: usize,
    ka: usize,
    block: (usize, usize, usize),
    smem: usize,
) -> Option<Load> {
    let gm = m.div_ceil(block.0);
    let band = if n >= 2 * m { gm } else { BAND.min(gm) };
    let mut reads = vec![(4 * m * ka) as f64, (4 * m * (k - ka)) as f64];
    reads.extend((0..gm.div_ceil(band)).map(|_| (2 * n * k) as f64));
    Some(tiled_load(m, n, k, block, smem, reads, 1))
}

/// Fused K-concat matmul: `concat(a, b) @ w^T`.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "tiled_metal_cat_bf16",
    sizes = [self.m, self.n, self.k, self.ka],
    work = self.m * self.n * self.k,
    guess = GUESS,
    accepts = cat_accepts(input, form),
    emits = form.name() == F32_FORM.name(),
    needs = needs(self.smem(), true),
    order = Order::PerConfig,
    source = cat_source(self),
    launches = cat_launches,
    load = cat_load,
    load_key = tessera_lower::load_key((self.m, self.n, self.k, self.ka, self.post, self.wide)),
)]
struct TiledMetalCat {
    m: usize,
    n: usize,
    k: usize,
    ka: usize,
    post: PostOp,
    wide: bool,
}

impl TiledMetalCat {
    fn block(&self) -> (usize, usize, usize) {
        if self.wide { BLOCK_64X64 } else { BLOCK_32X64 }
    }

    fn smem(&self) -> usize {
        let (bm, bn, _) = self.block();
        2 * (bm + bn) * STRIDE
    }
}

fn cat_source(t: &TiledMetalCat) -> Source {
    let entry = if t.wide {
        "tiled_metal_cat_64x64"
    } else {
        "tiled_metal_cat_32x64"
    };
    Source::metal(SOURCE, entry)
}

fn cat_load(t: &TiledMetalCat, _: usize) -> Option<Load> {
    cat_common_load(t.m, t.n, t.k, t.ka, t.block(), t.smem())
}

fn cat_launches(t: &TiledMetalCat, step: &Step) -> Vec<Launch> {
    let (bm, bn, _) = t.block();
    let shape = Shape::Grid {
        across: t.m.div_ceil(bm) * t.n.div_ceil(bn),
        down: 1,
        threads: THREADS,
    };
    vec![Launch::plain(
        step,
        &[t.m, t.n, t.k, t.ka, t.post as usize],
        shape,
    )]
}

/// Fused K-concat RMS-norm matmul via linearity.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "tiled_metal_cat_rms_bf16",
    sizes = [self.m, self.n, self.k, self.ka],
    work = self.m * self.n * self.k,
    guess = GUESS,
    accepts = cat_accepts(input, form),
    emits = form.name() == F32_FORM.name(),
    needs = needs(CAT_RMS_SMEM, true),
    order = Order::PerConfig,
    source = Source::metal(SOURCE, "tiled_metal_cat_rms"),
    launches = cat_rms_launches,
    load = cat_rms_load,
    load_key = tessera_lower::load_key((
        self.m,
        self.n,
        self.k,
        self.ka,
        self.post,
        self.eps.to_bits(),
        self.a_off != 0 || self.a_stride != self.ka,
        self.b_off != 0 || self.b_stride != (self.k - self.ka),
    )),
)]
struct TiledMetalCatRms {
    m: usize,
    n: usize,
    k: usize,
    ka: usize,
    post: PostOp,
    eps: f32,
    a_off: usize,
    a_stride: usize,
    b_off: usize,
    b_stride: usize,
}

fn cat_rms_load(t: &TiledMetalCatRms, _: usize) -> Option<Load> {
    cat_common_load(t.m, t.n, t.k, t.ka, BLOCK_32X64, CAT_RMS_SMEM)
}

pub(crate) fn cat_rms_args(
    step: &Step,
    dims: [usize; 4],
    post: PostOp,
    eps: f32,
    strides: [usize; 4],
) -> Vec<Arg> {
    vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.out(),
        Arg::count(dims[0]),
        Arg::count(dims[1]),
        Arg::count(dims[2]),
        Arg::count(dims[3]),
        Arg::count(post as usize),
        Arg::value(&eps),
        Arg::count(strides[0]),
        Arg::count(strides[1]),
        Arg::count(strides[2]),
        Arg::count(strides[3]),
    ]
}

fn cat_rms_launches(t: &TiledMetalCatRms, step: &Step) -> Vec<Launch> {
    let shape = Shape::Grid {
        across: t.m.div_ceil(BLOCK_32X64.0) * t.n.div_ceil(BLOCK_32X64.1),
        down: 1,
        threads: THREADS,
    };
    let args = cat_rms_args(
        step,
        [t.m, t.n, t.k, t.ka],
        t.post,
        t.eps,
        [t.a_off, t.a_stride, t.b_off, t.b_stride],
    );
    vec![Launch { args, shape }]
}

/// Fused dual-projection residual gate kernel.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "tiled_metal_gate2_bf16",
    sizes = [self.m, self.n, self.k],
    work = 4 * self.m * self.n * self.k,
    guess = GUESS,
    accepts = gate2_accepts(input, form),
    emits = form.name() == F32_FORM.name(),
    needs = gate2_needs(self),
    order = Order::PerConfig,
    source = gate2_source(self),
    launches = gate2_launches,
    load = gate2_load,
    load_key = tessera_lower::load_key((
        self.m,
        self.n,
        self.k,
        self.h_off != 0 || self.h_stride != self.n,
        self.m_off != 0 || self.m_stride != self.n,
        self.small,
    )),
)]
struct TiledMetalGate2 {
    m: usize,
    n: usize,
    k: usize,
    h_off: usize,
    h_stride: usize,
    m_off: usize,
    m_stride: usize,
    small: bool,
}

fn small_gate_smem(m: usize) -> usize {
    let rows = match m {
        1 => 1,
        2..=4 => 4,
        _ => SMALL_GATE_MAX_M,
    };
    rows * SMALL_GATE_K_TILE * 4
}

fn gate2_needs(t: &TiledMetalGate2) -> Needs {
    if t.small {
        needs(small_gate_smem(t.m), false)
    } else {
        needs(GATE2_SMEM, true)
    }
}

fn gate2_source(t: &TiledMetalGate2) -> Source {
    match (t.small, t.m) {
        (false, _) => Source::metal(SOURCE, "tiled_metal_gate2_32x64"),
        (true, 1) => Source::metal(GATE2_SMALL_SOURCE, "tiled_metal_gate2_small_m1"),
        (true, 2..=4) => Source::metal(GATE2_SMALL_SOURCE, "tiled_metal_gate2_small_m4"),
        (true, _) => Source::metal(GATE2_SMALL_SOURCE, "tiled_metal_gate2_small_m8"),
    }
}

fn gate2_accepts(input: usize, form: &dyn Stored) -> bool {
    match input {
        1 | 2 => form.name() == BF16_FORM.name(),
        _ => form.name() == F32_FORM.name(),
    }
}

fn gate2_load(t: &TiledMetalGate2, _: usize) -> Option<Load> {
    if t.small {
        let groups = t.n.div_ceil(SMALL_GATE_COLS);
        let mut load = Load {
            threads: groups * THREADS,
            group: THREADS,
            trips: t.k.div_ceil(SMALL_GATE_SUB * 8) as f64,
            reads: vec![
                (4 * t.m * t.k) as f64,
                (2 * t.n * t.k) as f64,
                (2 * t.n * t.k) as f64,
                (4 * t.m * t.n) as f64,
                (4 * t.m * t.n) as f64,
            ],
            written: (4 * t.m * t.n) as f64,
            flight: 32.0,
            group_bytes: small_gate_smem(t.m) as f64,
            ..Load::default()
        };
        load.trip.loads = 4.0;
        load.trip.width = 8.0;
        load.trip.fresh = 1.0;
        return Some(load);
    }
    let gm = t.m.div_ceil(BLOCK_32X64.0);
    let band = if t.n >= 2 * t.m { gm } else { BAND.min(gm) };
    let bands = gm.div_ceil(band);
    let mut reads = vec![(4 * t.m * t.k) as f64];
    reads.extend((0..bands).map(|_| (2 * t.n * t.k) as f64));
    reads.extend((0..bands).map(|_| (2 * t.n * t.k) as f64));
    reads.push((4 * t.m * t.n) as f64);
    reads.push((4 * t.m * t.n) as f64);
    Some(tiled_load(t.m, t.n, t.k, BLOCK_32X64, GATE2_SMEM, reads, 2))
}

fn gate2_launches(t: &TiledMetalGate2, step: &Step) -> Vec<Launch> {
    let across = if t.small {
        t.n.div_ceil(SMALL_GATE_COLS)
    } else {
        t.m.div_ceil(BLOCK_32X64.0) * t.n.div_ceil(BLOCK_32X64.1)
    };
    let shape = Shape::Grid {
        across,
        down: 1,
        threads: THREADS,
    };
    vec![Launch::plain(
        step,
        &[t.m, t.n, t.k, t.h_off, t.h_stride, t.m_off, t.m_stride],
        shape,
    )]
}

/// Tall-skinny Metal matmul for small output columns.
#[derive(Clone, Debug, Kernel)]
#[launch(
    name = self.product.form.suffixed("thin_metal"),
    sizes = self.product.sizes(),
    work = self.product.work(),
    guess = GUESS,
    accepts = self.product.accepts(input, form),
    emits = self.product.emits(form),
    needs = needs(0, false),
    order = Order::PerConfig,
    source = thin_source(self),
    launches = thin_launches,
    load = thin_load,
    load_key = self.product.load_key(),
)]
struct ThinMetal {
    product: Product,
}

const THIN_F32: [&str; 4] = [
    "thin_metal_f32_n1",
    "thin_metal_f32_n2",
    "thin_metal_f32_n3",
    "thin_metal_f32_n4",
];
const THIN_BF16: [&str; 8] = [
    "thin_metal_bf16_n1",
    "thin_metal_bf16_n2",
    "thin_metal_bf16_n3",
    "thin_metal_bf16_n4",
    "thin_metal_bf16_n5",
    "thin_metal_bf16_n6",
    "thin_metal_bf16_n7",
    "thin_metal_bf16_n8",
];

fn thin_source(t: &ThinMetal) -> Source {
    let table: &[&str] = if t.product.form.name() == BF16_FORM.name() {
        &THIN_BF16
    } else {
        &THIN_F32
    };
    Source::metal(SOURCE, table[t.product.n - 1])
}

fn thin_rows_per_sg(m: usize) -> usize {
    if m >= 1024 { 16 } else { 4 }
}

fn thin_load(t: &ThinMetal, _: usize) -> Option<Load> {
    let Product { m, n, k, form, .. } = t.product;
    let rpsg = thin_rows_per_sg(m);
    let groups = m.div_ceil(4 * rpsg);
    let load_count = 4 + n;
    let load_bytes = 64 + n * form.bytes(4);
    let mut load = Load {
        threads: groups * THREADS,
        group: THREADS,
        trips: ((rpsg / 4) * k.div_ceil(128)) as f64,
        reads: vec![(4 * m * k) as f64, form.bytes(n * k) as f64],
        written: (4 * m * n) as f64,
        flight: load_bytes as f64,
        ..Load::default()
    };
    load.trip.loads = load_count as f64;
    load.trip.width = load_bytes as f64 / load_count as f64;
    load.trip.fresh = 1.0;
    Some(load)
}

fn thin_launches(t: &ThinMetal, step: &Step) -> Vec<Launch> {
    let Product { m, k, .. } = t.product;
    let rpsg = thin_rows_per_sg(m);
    let shape = Shape::Grid {
        across: m.div_ceil(4 * rpsg),
        down: 1,
        threads: THREADS,
    };
    t.product.launch(step, &[m, k, rpsg], shape)
}

/// The underlying matmul node for `at`, matching `sites::Finished`.
fn matmul_node(tree: &Tree, at: T) -> Option<T> {
    if tree.site::<sites::Matmul>(at).is_some() {
        return Some(at);
    }
    let chain: sites::Chain = tree.site(at)?;
    if chain.spans.iter().any(Option::is_some) {
        return None;
    }
    chain
        .reads
        .into_iter()
        .find(|&r| !tree.root(r) && tree.site::<sites::Matmul>(r).is_some())
}

/// Peels `Reshape -> Slice(axis, start, len = 1)` row slice.
fn peel_row_slice(
    tree: &Tree,
    mut t: T,
    rows: usize,
    width: usize,
    allow_top_root: bool,
) -> Option<(T, usize, usize)> {
    let mut first = true;
    while (allow_top_root && first || !tree.root(t))
        && matches!(tree.node(t).term, Term::Op(Op::View(View::Reshape(_))))
    {
        t = tree.node(t).args[0];
        first = false;
    }
    if !(allow_top_root && first) && tree.root(t) {
        return None;
    }
    let Term::Op(Op::View(View::Slice { axis, start, .. })) = &tree.node(t).term else {
        return None;
    };
    let a = *axis as usize;
    if tree.node(t).shape.get(a).copied() != Some(1) {
        return None;
    }
    let q = usize::try_from(tree.eval(start)?).ok()?;
    let src_id = tree.node(t).args[0];
    let src = tree.node(src_id);
    if src.form.name() != F32_FORM.name() {
        return None;
    }
    let q_cnt = *src.shape.get(a)?;
    let outer: usize = src.shape[..a].iter().product();
    let inner: usize = src.shape[a + 1..].iter().product();
    let stride = q_cnt.checked_mul(width)?;
    if outer != rows || inner != width || q_cnt <= 1 || q >= q_cnt || stride > u32::MAX as usize {
        return None;
    }
    Some((src_id, q * width, stride))
}

/// Peels optional row slices from both K-concat RMS branches.
pub(crate) fn peel_cat_slices(
    tree: &Tree,
    xa: T,
    xb: T,
    m: usize,
    ka: usize,
    kb: usize,
) -> Option<(T, T, [usize; 4])> {
    let (xa_base, a_off, a_stride, a_peeled) = match peel_row_slice(tree, xa, m, ka, false) {
        Some((base, off, stride)) => (base, off, stride, true),
        None => (xa, 0, ka, false),
    };
    let (xb_base, b_off, b_stride, b_peeled) = match peel_row_slice(tree, xb, m, kb, false) {
        Some((base, off, stride)) => (base, off, stride, true),
        None => (xb, 0, kb, false),
    };
    (a_peeled || b_peeled).then_some((xa_base, xb_base, [a_off, a_stride, b_off, b_stride]))
}

/// Peels an unshared `Stage::Rms` over an f32 tensor.
pub(crate) fn peel_rms(tree: &Tree, t: T) -> Option<(T, f32)> {
    if tree.root(t) {
        return None;
    }
    let node = tree.node(t);
    let Term::Stage(Stage::Rms { eps }) = node.term else {
        return None;
    };
    let &[x] = node.args.as_slice() else {
        return None;
    };
    if !eps.is_finite() || eps < 0.0 || tree.node(x).form.name() != F32_FORM.name() {
        return None;
    }
    Some((x, eps))
}

/// Peels an unshared K-axis `Concat(a, b)` from `x`.
pub(crate) fn peel_concat_k(tree: &Tree, x: T, m: usize, k: usize) -> Option<(T, T, usize)> {
    let mut cur = x;
    while !tree.root(cur) {
        if let Term::Op(Op::View(View::Reshape(_))) = tree.node(cur).term {
            cur = tree.node(cur).args[0];
        } else {
            break;
        }
    }
    if tree.root(cur) || tree.node(cur).term != Term::Op(Op::View(View::Concat)) {
        return None;
    }
    let &[a, b] = tree.node(cur).args.as_slice() else {
        return None;
    };
    let (na, nb) = (tree.node(a), tree.node(b));
    if na.form.name() != F32_FORM.name() || nb.form.name() != F32_FORM.name() {
        return None;
    }
    let ka = *na.shape.last()?;
    let kb = *nb.shape.last()?;
    if ka == 0
        || kb == 0
        || ka + kb != k
        || !ka.is_multiple_of(32)
        || tree.elements(a) != m * ka
        || tree.elements(b) != m * kb
    {
        return None;
    }
    Some((a, b, ka))
}

/// Appends K-concat and K-concat RMS drafts when matched.
fn push_cat_drafts(
    tree: &Tree,
    product: &Product,
    reads: &[Read],
    post: PostOp,
    tile: TileKind,
    cat_rms_min_rows: usize,
    drafts: &mut Vec<Draft>,
) {
    if post.has_other() || product.n <= BLOCK_32X32.1 {
        return;
    }
    let Read::Node(x_node) = reads[0] else {
        return;
    };
    let Some((a, b, ka)) = peel_concat_k(tree, x_node, product.m, product.k) else {
        return;
    };
    let outputs = product.outputs();
    let cat = TiledMetalCat {
        m: product.m,
        n: product.n,
        k: product.k,
        ka,
        post,
        wide: tile == TileKind::T64x64,
    };
    drafts.push(Draft::new(cat, vec![Read::Node(a), Read::Node(b), reads[1]], outputs).choice(1));
    if product.n > BLOCK_32X64.1 || product.m < cat_rms_min_rows {
        return;
    }
    let Some((xa, eps_a)) = peel_rms(tree, a) else {
        return;
    };
    let Some((xb, eps_b)) = peel_rms(tree, b) else {
        return;
    };
    if eps_a.to_bits() != eps_b.to_bits() {
        return;
    }
    let kb = product.k - ka;
    let cat_rms = TiledMetalCatRms {
        m: product.m,
        n: product.n,
        k: product.k,
        ka,
        post,
        eps: eps_a,
        a_off: 0,
        a_stride: ka,
        b_off: 0,
        b_stride: kb,
    };
    drafts.push(
        Draft::new(
            cat_rms,
            vec![Read::Node(xa), Read::Node(xb), reads[1]],
            outputs,
        )
        .choice(2),
    );
    if let Some((xa_base, xb_base, [a_off, a_stride, b_off, b_stride])) =
        peel_cat_slices(tree, xa, xb, product.m, ka, kb)
    {
        let strided = TiledMetalCatRms {
            a_off,
            a_stride,
            b_off,
            b_stride,
            ..cat_rms
        };
        drafts.push(
            Draft::new(
                strided,
                vec![Read::Node(xa_base), Read::Node(xb_base), reads[1]],
                outputs,
            )
            .choice(3),
        );
    }
}

/// Matches dual-projection residual gate when gain term is unshared.
fn match_gate2(tree: &Tree, product: &Product, reads: &[Read], small: bool) -> Option<Vec<Draft>> {
    if product.after.sum != 0
        || product.other_forms.len() != 3
        || !product
            .other_forms
            .iter()
            .all(|f| f.name() == F32_FORM.name())
    {
        return None;
    }
    let [
        MapStage::Act(Act::Tanh),
        MapStage::Mul,
        MapStage::Scale(scale),
        MapStage::Add,
        MapStage::Add,
    ] = product.after.stages.as_slice()
    else {
        return None;
    };
    if (*scale - (-1.0)).abs() > 0.0 || reads.len() != 5 || reads[2] != reads[3] {
        return None;
    }
    let Read::Node(gain_node) = reads[4] else {
        return None;
    };
    if tree.root(gain_node) {
        return None;
    }
    let gain_mm = matmul_node(tree, gain_node)?;
    if tree.compute_at(gain_mm) != Compute::Bf16 {
        return None;
    }
    let (gain, gain_reads) = Product::find(tree, gain_node)?;
    if gain.picked.is_some()
        || gain.near.is_some()
        || gain.x_form.name() != F32_FORM.name()
        || gain.out_form.name() != F32_FORM.name()
        || gain.form.name() != BF16_FORM.name()
        || gain.m != product.m
        || gain.n != product.n
        || gain.k != product.k
        || gain.after.sum != 0
        || gain_reads.len() != 3
        || gain_reads[0] != reads[0]
        || PostOp::from_product(&gain) != Some(PostOp::TanhMul)
    {
        return None;
    }
    let fused_reads = vec![reads[0], reads[1], gain_reads[1], reads[2], gain_reads[2]];
    let plain_kernel = TiledMetalGate2 {
        m: product.m,
        n: product.n,
        k: product.k,
        h_off: 0,
        h_stride: product.n,
        m_off: 0,
        m_stride: product.n,
        small,
    };
    let mut drafts = vec![Draft::new(plain_kernel, fused_reads, product.outputs()).choice(0)];
    let (h_read, h_off, h_stride, h_peeled) = match reads[2] {
        Read::Node(h_node) => match peel_row_slice(tree, h_node, product.m, product.n, true) {
            Some((base, off, stride)) => (Read::Node(base), off, stride, true),
            None => (reads[2], 0, product.n, false),
        },
        r => (r, 0, product.n, false),
    };
    let (m_read, m_off, m_stride, m_peeled) = match gain_reads[2] {
        Read::Node(m_node) => match peel_row_slice(tree, m_node, product.m, product.n, false) {
            Some((base, off, stride)) => (Read::Node(base), off, stride, true),
            None => (gain_reads[2], 0, product.n, false),
        },
        r => (r, 0, product.n, false),
    };
    if h_peeled || m_peeled {
        let strided_reads = vec![reads[0], reads[1], gain_reads[1], h_read, m_read];
        let strided_kernel = TiledMetalGate2 {
            m: product.m,
            n: product.n,
            k: product.k,
            h_off,
            h_stride,
            m_off,
            m_stride,
            small,
        };
        drafts.push(Draft::new(strided_kernel, strided_reads, product.outputs()).choice(1));
    }
    Some(drafts)
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (product, reads) = Product::find(tree, at)?;
    let plain = product.picked.is_none() && product.near.is_none();
    if !plain || product.x_form.name() != "f32" || product.out_form.name() != "f32" {
        return None;
    }
    let w_form = product.form.name();
    let thin_ok = (w_form == F32_FORM.name() || w_form == BF16_FORM.name())
        && product.m >= THIN_MIN_ROWS
        && product.n >= 1
        && product.n * product.form.bytes(4) <= THIN_MAX_W_BYTES
        && product.k.is_multiple_of(4)
        && product.other_forms.is_empty()
        && product.after.stages.is_empty();
    if thin_ok {
        let outputs = product.outputs();
        return Some(vec![Draft::new(ThinMetal { product }, reads, outputs)]);
    }
    let mm = matmul_node(tree, at)?;
    if tree.compute_at(mm) != Compute::Bf16 {
        return None;
    }
    if w_form == BF16_FORM.name()
        && product.m >= 1
        && product.m <= SMALL_GATE_MAX_M
        && product.k > 0
        && product.k.is_multiple_of(8)
        && let Some(drafts) = match_gate2(tree, &product, &reads, true)
    {
        return Some(drafts);
    }
    if w_form == BF16_FORM.name()
        && let Some(drafts) = crate::catrms_small::match_small(tree, &product, &reads)
    {
        return Some(drafts);
    }
    let policy = TiledPolicy::resolve(&tree.knobs, product.m, &tree.chip);
    let fits = w_form == BF16_FORM.name()
        && policy.accepts_rows(product.m, product.n, product.k)
        && product.k.is_multiple_of(8);
    if !fits {
        return None;
    }
    if product.m >= policy.min_rows
        && let Some(drafts) = match_gate2(tree, &product, &reads, false)
    {
        return Some(drafts);
    }
    let post = PostOp::from_product(&product)?;
    let tile = policy.pick_tile(product.m, product.n);
    let outputs = product.outputs();
    let mut drafts = vec![
        Draft::new(
            TiledMetal {
                product: product.clone(),
                post,
                tile,
            },
            reads.clone(),
            outputs,
        )
        .choice(0),
    ];
    if product.m >= policy.min_rows {
        push_cat_drafts(
            tree,
            &product,
            &reads,
            post,
            tile,
            policy.cat_rms_min_rows,
            &mut drafts,
        );
    }
    Some(drafts)
}

tessera_lower::rule!("tiled_metal", propose, lacks = LACKS);
