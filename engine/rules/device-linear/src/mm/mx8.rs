//! Blackwell native block-scaled MXFP8 prep and matmul kernels.

use super::tune::{Mxfp8SkTune, Mxfp8Tune, fit_splits, sk_knobs};
use super::*;

tessera_lower::knob_table! {
    kernel "fast_mm_mxfp8_mx8" as Mx8Tune;
    min_rows = 64, knob 16..=512;
    min_groups = 40, knob 1..=2048;
    target_groups = 64, knob 1..=2048;
    prep_min_blocks, knob 1..=16, unset;
    min_blocks, knob 1..=16, unset;
}

sk_knobs!("fast_mm_mxfp8_mx8_sk" as Mx8SkTune);

const MX8_SMEM: usize = 2 * (128 * 36 + 128 * 32 + 128) * 4;
const MX8_SMEM_IX: usize = 2 * (128 * 36 + 128 * 36) * 4;
pub(super) const MX8_R64_SMEM: usize = (64 * 132 + 2 * 64 * 32 + 2 * 64) * 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum MxIo {
    F32,
    Bf16,
    Mxfp8,
}

impl MxIo {
    pub(super) fn from_flags(bf16: bool, mx8: bool) -> Self {
        if mx8 {
            Self::Mxfp8
        } else if bf16 {
            Self::Bf16
        } else {
            Self::F32
        }
    }

    pub(super) fn matches(self, form: &dyn Stored) -> bool {
        match self {
            Self::F32 => form.name() == "f32",
            Self::Bf16 => form.name() == "bf16",
            Self::Mxfp8 => form.name() == "mxfp8",
        }
    }

    pub(super) fn elem_bytes(self) -> f64 {
        match self {
            Self::F32 => 4.0,
            Self::Bf16 => 2.0,
            Self::Mxfp8 => 33.0 / 32.0,
        }
    }
}

pub(super) fn mxfp8_pre_len(m: usize, k: usize) -> usize {
    (m * k / 128) * 33
}

fn mx8_prep_blocks(m: usize, k: usize, x_bf16: bool) -> usize {
    let per_group = if x_bf16 { 128 } else { 64 };
    (m * (k / 32)).div_ceil(per_group)
}

pub(super) fn r64_is_k512(k: usize, ks: usize) -> bool {
    k.is_multiple_of(512) && ((k / 256) / ks).is_multiple_of(2)
}

pub(super) fn mx8_defs(
    blk: Option<(&'static str, u32)>,
    x_io: MxIo,
    y_io: MxIo,
    o_io: MxIo,
) -> Vec<(&'static str, usize)> {
    let mut defs = io_defs(
        blk.map(|(name, val)| (name, val as usize)),
        x_io == MxIo::Bf16,
        y_io == MxIo::Bf16,
        o_io == MxIo::Bf16,
    );
    if x_io == MxIo::Mxfp8 {
        defs.push(("X_MXFP8", 1));
    }
    if y_io == MxIo::Mxfp8 {
        defs.push(("Y_MXFP8", 1));
    }
    if o_io == MxIo::Mxfp8 {
        defs.push(("O_MXFP8", 1));
    }
    defs
}

/// Quantizes activations once into packed E4M3 and UE8M0 scales.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_mm_mxfp8_prep",
    sizes = [self.m, self.k],
    work = self.m * self.k,
    accepts = mx8_prep_accepts,
    emits = f32_only,
    needs = mx8_prep_needs(),
    order = Order::PerConfig,
    source = mx8_source_with(
        "tessera_mm_mxfp8_prep",
        mx8_defs(
            self.min_blocks.map(|v| ("MM_PREP_BLK", v)),
            MxIo::from_flags(self.x_bf16, false),
            MxIo::F32,
            MxIo::F32,
        ),
    ),
    launches = mx8_prep_launches,
    shape = Shape::grid((mx8_prep_blocks(self.m, self.k, self.x_bf16), 1), 256),
    load = mx8_prep_load,
    load_key = tessera_lower::load_key((self.m, self.k, self.min_blocks, self.x_bf16)),
    shared,
    unproven,
)]
pub(super) struct Mxfp8Prep {
    pub(super) m: usize,
    pub(super) k: usize,
    pub(super) min_blocks: Option<u32>,
    pub(super) x_bf16: bool,
}

fn mx8_prep_accepts(p: &Mxfp8Prep, _: usize, form: &dyn Stored) -> bool {
    x_accepts(p.x_bf16, form)
}

fn mx8_prep_needs() -> Needs {
    Needs {
        mxfp8_tile: true,
        ..needs(Backend::Cuda, 0, 256)
    }
}

fn mx8_prep_load(p: &Mxfp8Prep, _: usize) -> Option<Load> {
    let groups = mx8_prep_blocks(p.m, p.k, p.x_bf16);
    let x_elem = if p.x_bf16 { 2 } else { 4 };
    let mut load = Load {
        threads: groups * 256,
        group: 256,
        trips: 1.0,
        reads: vec![(x_elem * p.m * p.k) as f64],
        written: (4 * mxfp8_pre_len(p.m, p.k)) as f64,
        flight: 512.0,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    Some(load)
}

fn mx8_prep_launches(p: &Mxfp8Prep, step: &Step) -> Vec<Launch> {
    let shape = p.shape().expect("a grid");
    let args = vec![step.read(0), step.out(), Arg::count(p.m), Arg::count(p.k)];
    vec![Launch { args, shape }]
}

/// Blackwell native block-scaled MXFP8 Tensor-Core matmul (128x128 or 64x64).
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.ks > 1 { "fast_mm_mxfp8_mx8_sk" } else { "fast_mm_mxfp8_mx8" },
    sizes = [self.m, self.n, self.k],
    work = self.m * self.n * self.k,
    accepts = mx8_mm_accepts,
    emits = mx8_mm_emits,
    needs = mx8_mm_needs(self),
    order = Order::PerConfig,
    source = mx8_source_with(
        match (self.r64, self.ks > 1, r64_is_k512(self.k, self.ks)) {
            (true, true, true) => "tessera_mm_mxfp8_r64_mx8_sk",
            (true, false, true) => "tessera_mm_mxfp8_r64_mx8",
            (true, true, false) => "tessera_mm_mxfp8_r64_mx8_k256_sk",
            (true, false, false) => "tessera_mm_mxfp8_r64_mx8_k256",
            (false, true, _) => "tessera_mm_mxfp8_mx8_sk",
            (false, false, _) => "tessera_mm_mxfp8_mx8",
        },
        mx8_defs(
            self.min_blocks.map(|v| {
                let def = if self.r64 {
                    "MM_MX8_R64_BLK"
                } else if self.ks > 1 {
                    "MM_MX8_SK_BLK"
                } else {
                    "MM_MX8_BLK"
                };
                (def, v)
            }),
            MxIo::from_flags(false, self.x_mx8),
            self.y_io,
            self.o_io,
        ),
    ),
    launches = mx8_mm_launches,
    shape = Shape::grid(
        (
            self.n.div_ceil(if self.r64 { 64 } else { 128 }) * self.ks,
            self.m.div_ceil(if self.r64 { 64 } else { 128 }),
        ),
        256,
    ),
    load = mx8_mm_load,
    load_key = tessera_lower::load_key((
        self.m, self.n, self.k, self.ks, self.mode, self.min_blocks, self.form.name(),
        self.x_mx8, self.r64, self.y_io, self.o_io,
    )),
    unproven,
)]
struct Mxfp8Mx8 {
    m: usize,
    n: usize,
    k: usize,
    ks: usize,
    mode: u32,
    min_blocks: Option<u32>,
    x_mx8: bool,
    r64: bool,
    y_io: MxIo,
    o_io: MxIo,
    form: &'static dyn Stored,
}

fn mx8_mm_accepts(k: &Mxfp8Mx8, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => {
            if k.x_mx8 {
                form.name() == "mxfp8"
            } else {
                form.name() == "f32"
            }
        }
        1 => form.name() == k.form.name(),
        2 => k.o_io.matches(form),
        _ => form.name() == "f32",
    }
}

fn mx8_mm_emits(k: &Mxfp8Mx8, form: &dyn Stored) -> bool {
    k.y_io.matches(form)
}

fn mx8_mm_needs(k: &Mxfp8Mx8) -> Needs {
    Needs {
        dynamic_shared: if k.r64 {
            MX8_R64_SMEM
        } else if k.x_mx8 {
            MX8_SMEM_IX
        } else {
            MX8_SMEM
        },
        mxfp8_tile: true,
        ..needs(Backend::Cuda, 0, 256)
    }
}

fn mx8_mm_load(k: &Mxfp8Mx8, _: usize) -> Option<Load> {
    let tile = if k.r64 { 64 } else { 128 };
    let groups = k.n.div_ceil(tile) * k.ks * k.m.div_ceil(tile);
    let o_elem = k.o_io.elem_bytes();
    let y_elem = k.y_io.elem_bytes();
    let mut reads = vec![
        k.form.bytes(k.n * k.k) as f64,
        (4 * mxfp8_pre_len(k.m, k.k)) as f64,
    ];
    if matches!(k.mode, 1 | 3 | 4) {
        reads.push(o_elem * (k.m * k.n) as f64);
    } else if k.mode == 2 {
        reads.push(o_elem * k.n as f64);
    }
    let k512 = k.r64 && r64_is_k512(k.k, k.ks);
    let step = if k512 { 512.0 } else { 128.0 };
    let mut load = Load {
        threads: groups * 256,
        group: 256,
        trips: k.k as f64 / (step * k.ks as f64),
        reads,
        written: y_elem * (k.ks * k.m * k.n) as f64,
        flight: if k.r64 { 16.0 } else { 1024.0 },
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    if !k.r64 {
        load.trip.held = 203.0;
        load.trip.shared = 24.0;
    }
    load.trip.loads = if k.r64 {
        if k512 { 10.25 } else { 3.0 }
    } else {
        8.5
    };
    load.trip.width = 16.0;
    load.trip.fp8_flops = if k.r64 && !k512 {
        (2 * 64 * 64 * 128 / 256) as f64
    } else {
        (2 * 128 * 128 * 128 / 256) as f64
    };
    Some(load)
}

fn mx8_mm_launches(k: &Mxfp8Mx8, step: &Step) -> Vec<Launch> {
    let shape = k.shape().expect("a grid");
    let other = if has_other(k.mode) {
        step.read(2)
    } else {
        step.read(0)
    };
    let mut args = vec![
        step.read(0),
        step.read(1),
        other,
        step.out(),
        Arg::count(k.m),
        Arg::count(k.n),
        Arg::count(k.k),
        Arg::value(&k.mode),
    ];
    if k.ks > 1 {
        args.push(Arg::count(k.ks));
    }
    vec![Launch { args, shape }]
}

/// Split-K reduction with optional MXFP8 epilogue and output quantization.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_mm_reduce_mx8",
    sizes = [self.m, self.n, self.ks],
    work = self.m * self.n * self.ks,
    accepts = mx8_red_accepts,
    emits = mx8_red_emits,
    needs = mx8_prep_needs(),
    order = Order::PerConfig,
    source = mx8_source_with(
        "tessera_mm_reduce_mx8",
        mx8_defs(
            self.min_blocks.map(|v| ("MM_PREP_BLK", v)),
            MxIo::F32,
            self.y_io,
            self.o_io,
        ),
    ),
    launches = mx8_red_launches,
    shape = Shape::grid(((self.n / 4).div_ceil(256), self.m), 256),
    load = mx8_red_load,
    load_key = tessera_lower::load_key((
        self.m, self.n, self.ks, self.mode, self.min_blocks, self.y_io, self.o_io,
    )),
    unproven,
)]
pub(super) struct Mxfp8Reduce {
    pub(super) m: usize,
    pub(super) n: usize,
    pub(super) ks: usize,
    pub(super) mode: u32,
    pub(super) min_blocks: Option<u32>,
    pub(super) y_io: MxIo,
    pub(super) o_io: MxIo,
}

fn mx8_red_accepts(r: &Mxfp8Reduce, input: usize, form: &dyn Stored) -> bool {
    match input {
        1 => r.o_io.matches(form),
        _ => form.name() == "f32",
    }
}

fn mx8_red_emits(r: &Mxfp8Reduce, form: &dyn Stored) -> bool {
    r.y_io.matches(form)
}

fn mx8_red_load(r: &Mxfp8Reduce, _: usize) -> Option<Load> {
    let o_elem = r.o_io.elem_bytes();
    let y_elem = r.y_io.elem_bytes();
    let mut reads = vec![(4 * r.ks * r.m * r.n) as f64];
    if matches!(r.mode, 1 | 3 | 4) {
        reads.push(o_elem * (r.m * r.n) as f64);
    } else if r.mode == 2 {
        reads.push(o_elem * r.n as f64);
    }
    Some(Load {
        threads: (r.n / 4).div_ceil(256) * r.m * 256,
        group: 256,
        trips: r.ks as f64,
        reads,
        written: y_elem * (r.m * r.n) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn mx8_red_launches(r: &Mxfp8Reduce, step: &Step) -> Vec<Launch> {
    let shape = r.shape().expect("a grid");
    let other = if has_other(r.mode) {
        step.read(1)
    } else {
        step.read(0)
    };
    let args = vec![
        step.read(0),
        other,
        step.out(),
        Arg::count(r.m),
        Arg::count(r.n),
        Arg::count(r.ks),
        Arg::value(&r.mode),
    ];
    vec![Launch { args, shape }]
}

fn draft_mx8(site: MmSite, epi: Epi, r64: bool) -> Vec<Draft> {
    let mut drafts = Vec::with_capacity(3);
    let x_read = if site.x_mx8 {
        Read::Node(site.x)
    } else {
        let prep = Mxfp8Prep {
            m: site.m,
            k: site.k,
            min_blocks: site.prep_min_blocks,
            x_bf16: site.x_bf16,
        };
        drafts.push(Draft::new(
            prep,
            [Read::Node(site.x)],
            mxfp8_pre_len(site.m, site.k),
        ));
        Read::Draft(0)
    };
    let mm_idx = drafts.len();
    if site.ks > 1 {
        let mm = Mxfp8Mx8 {
            m: site.m,
            n: site.n,
            k: site.k,
            ks: site.ks,
            mode: 0,
            min_blocks: site.min_blocks,
            x_mx8: site.x_mx8,
            r64,
            y_io: MxIo::F32,
            o_io: MxIo::F32,
            form: site.form,
        };
        drafts.push(Draft::new(
            mm,
            [x_read, Read::Node(site.w)],
            site.ks * site.m * site.n,
        ));
        drafts.push(site.reduce_draft(mm_idx, epi));
        return drafts;
    }
    let mm = Mxfp8Mx8 {
        m: site.m,
        n: site.n,
        k: site.k,
        ks: 1,
        mode: epi.mode,
        min_blocks: site.min_blocks,
        x_mx8: site.x_mx8,
        r64,
        y_io: MxIo::from_flags(epi.y_bf16, epi.y_mx8),
        o_io: MxIo::from_flags(epi.o_bf16, epi.o_mx8),
        form: site.form,
    };
    let reads = [x_read, Read::Node(site.w)]
        .into_iter()
        .chain(epi.other.map(Read::Node));
    drafts.push(Draft::new(mm, reads, site.m * site.n));
    drafts
}

fn mx8_site(tree: &Tree, mat: T) -> Option<MmSite> {
    let mut site = mm_site_mx8(tree, mat)?;
    let mx_tune = Mx8Tune::of(&tree.knobs);
    let sk_tune = Mx8SkTune::of(&tree.knobs);
    if site.form.name() != "mxfp8" || site.m < mx_tune.min_rows() {
        return None;
    }
    let chunks = site.k / 256;
    let set = fit_splits(sk_tune.splits(), chunks)
        .or_else(|| fit_splits(Mxfp8SkTune::of(&tree.knobs).splits(), chunks));
    let min_g = mx_tune.min_groups();
    let target = mx_tune.target_groups();
    site.ks = set.unwrap_or_else(|| mxfp8_tile_ks(site.m, site.n, site.k, 128, min_g, 24, target));
    site.min_blocks = if site.ks > 1 {
        sk_tune.min_blocks()
    } else {
        mx_tune.min_blocks()
    }
    .map(|v| v as u32);
    site.prep_min_blocks = mx_tune.prep_min_blocks().map(|v| v as u32);
    site.reduce_min_blocks = sk_tune.reduce_min_blocks().map(|v| v as u32);
    Some(site)
}

fn draft_mx8_128(tree: &Tree, at: T, wide: bool) -> Option<Vec<Draft>> {
    let f = if wide { mx8_wide_site } else { mx8_site };
    let (site, epi) = match_mm_site(tree, at, f)?;
    Some(draft_mx8(site, epi, false))
}

pub(crate) fn propose_mm_mx8(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    draft_mx8_128(tree, at, false)
}

fn mx8_wide_site(tree: &Tree, mat: T) -> Option<MmSite> {
    let mut site = mx8_site(tree, mat)?;
    if !site.x_mx8 && tree.compute_at(mat) != Compute::Bf16 {
        return None;
    }
    let sk_tune = Mx8SkTune::of(&tree.knobs);
    if fit_splits(sk_tune.splits(), site.k / 256).is_some()
        || fit_splits(Mxfp8SkTune::of(&tree.knobs).splits(), site.k / 256).is_some()
    {
        return None;
    }
    let ks = mxfp8_tile_ks(site.m, site.n, site.k, 128, 96, 48, 160);
    if ks <= site.ks {
        return None;
    }
    site.ks = ks;
    site.min_blocks = sk_tune.min_blocks().map(|v| v as u32);
    Some(site)
}

pub(crate) fn propose_mm_mx8_wide(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    draft_mx8_128(tree, at, true)
}

fn mx8_r64_site(tree: &Tree, mat: T) -> Option<MmSite> {
    let mut site = mm_site(tree, mat)?;
    if site.form.name() != "mxfp8"
        || site.x_mx8
        || tree.compute_at(mat) != Compute::Bf16
        || site.m <= 16
        || site.m > 64
        || site.n < 256
        || !site.k.is_multiple_of(256)
    {
        return None;
    }
    let chunks = site.k / 256;
    let base = site.n.div_ceil(64) * site.m.div_ceil(64);
    site.ks = if chunks <= 1 || base >= 32 {
        1
    } else {
        let cap = 4usize.min(chunks);
        pick_divisor(chunks, 48usize.div_ceil(base).clamp(1, cap), cap)
    };
    site.min_blocks = None;
    site.prep_min_blocks = Mx8Tune::of(&tree.knobs).prep_min_blocks().map(|v| v as u32);
    site.reduce_min_blocks = Mx8SkTune::of(&tree.knobs)
        .reduce_min_blocks()
        .map(|v| v as u32);
    Some(site)
}

fn draft_r64_mx8(tree: &Tree, at: T, wide: bool) -> Option<Vec<Draft>> {
    let f = if wide {
        mx8_r64_wide_site
    } else {
        mx8_r64_site
    };
    let (site, epi) = match_cuda_site(tree, at, f)?;
    if epi.y_mx8 || epi.o_mx8 || has_bias2(epi.mode) || epilogue::code(epi.mode) == EPI_BIAS_ADD {
        return None;
    }
    Some(draft_mx8(site, epi, true))
}

pub(crate) fn propose_r64_mx8(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    draft_r64_mx8(tree, at, false)
}

fn mx8_r64_wide_site(tree: &Tree, mat: T) -> Option<MmSite> {
    let mut site = mx8_r64_site(tree, mat)?;
    let chunks = site.k / 256;
    let base = site.n.div_ceil(64) * site.m.div_ceil(64);
    if chunks <= 1 || base >= 128 {
        return None;
    }
    let cap = if base >= 32 { 6 } else { 9 }.min(chunks);
    let ks = pick_divisor(chunks, 160usize.div_ceil(base).clamp(1, cap), cap);
    if ks <= site.ks {
        return None;
    }
    site.ks = ks;
    Some(site)
}

pub(crate) fn propose_r64_mx8_wide(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    draft_r64_mx8(tree, at, true)
}

pub(super) fn mxfp8_ks(n: usize, k: usize, wide: bool, target: usize) -> usize {
    let chunks = k / 256;
    let nb = n / 16;
    let max_nb = if wide { 112 } else { 128 };
    if chunks <= 1 || nb >= max_nb {
        return 1;
    }
    let cap = if nb >= 32 { 6 } else { 12 }.min(chunks);
    let want = target.div_ceil(nb).clamp(1, cap);
    pick_divisor(chunks, want, cap)
}

pub(super) fn mxfp8_tile_ks(
    m: usize,
    n: usize,
    k: usize,
    tile: usize,
    min_groups: usize,
    mid_groups: usize,
    target: usize,
) -> usize {
    let chunks = k / 256;
    let base = n.div_ceil(tile) * m.div_ceil(tile);
    if chunks <= 1 || base >= min_groups {
        return 1;
    }
    let cap = if base >= mid_groups { 4 } else { 12 }.min(chunks);
    let want = target.div_ceil(base).clamp(1, cap);
    pick_divisor(chunks, want, cap)
}

pub(super) fn mxfp8_tile_ops(load: &mut Load, rows: usize, m: usize, x_bf16: bool) {
    let active = m.min(rows) as f64;
    let x_elem = if x_bf16 { 2.0 } else { 4.0 };
    let x_loads = 0.5 * active;
    let loads = 2.0625 + x_loads;
    let bytes = 33.0 + 2.0 * active * x_elem;
    load.trip.e4m3 = 32.0;
    load.trip.held = match rows {
        32 => 112.0,
        16 => 96.0,
        _ => 80.0,
    };
    load.trip.bf16_flops = (2 * 2 * 16 * rows * 256 / 128) as f64;
    load.trip.loads = loads;
    load.trip.width = bytes / loads;
}

pub(super) fn mxfp8_small_load(
    load: &mut Load,
    kind: MmKind,
    ks: usize,
    m: usize,
    n: usize,
    x_bf16: bool,
) {
    if kind.is_fused_split() {
        let sk_bytes = (4 * ks * m * n) as f64;
        load.reads.push(sk_bytes);
        load.written += sk_bytes;
    }
    load.flight = 16.0;
    let rows = match kind {
        MmKind::Mxfp8Mid | MmKind::Mxfp8MidSplit => 32,
        MmKind::Mxfp8Wide | MmKind::Mxfp8WideSplit => 16,
        _ => 8,
    };
    mxfp8_tile_ops(load, rows, m, x_bf16);
}

fn mxfp8_wide_site(tree: &Tree, mat: T) -> Option<MmSite> {
    let mut site = mm_site(tree, mat)?;
    let mx_tune = Mxfp8Tune::of(&tree.knobs);
    let tall_rows = mx_tune.tall_rows().min(32);
    if site.form.name() != "mxfp8"
        || site.m > 64
        || fit_splits(Mxfp8SkTune::of(&tree.knobs).splits(), site.k / 256).is_some()
    {
        return None;
    }
    let chunks = site.k / 256;
    let nb = site.n / 16;
    let wide_rows = mx_tune.wide_rows();
    let narrow = site.m > 16 && nb < 16;
    let (kind, ks) = if site.m > 16 && site.m <= tall_rows && !narrow {
        let min_g = mx_tune.tall_min_groups();
        let target = mx_tune.tall_target_groups();
        let ks = mxfp8_tile_ks(site.m, site.n, site.k, 64, min_g, 64, target);
        let kind = if ks > 1 {
            MmKind::Mxfp8TallDbufSplit
        } else {
            MmKind::Mxfp8TallDbuf
        };
        if site.kind == kind && ks <= site.ks {
            return None;
        }
        (kind, ks)
    } else {
        let (kind, down) = if site.m <= wide_rows {
            (MmKind::Mxfp8Split, 1)
        } else if site.m <= 16 || narrow {
            (MmKind::Mxfp8WideSplit, site.m.div_ceil(16))
        } else {
            return None;
        };
        let base = nb * down;
        if chunks <= 1 || base >= 384 || (site.m > tall_rows && base >= 96) {
            return None;
        }
        let cap = if base >= 128 { 4 } else { 12 }.min(chunks);
        let target: usize = if site.m > tall_rows { 192 } else { 576 };
        let ks = pick_divisor(chunks, target.div_ceil(base).clamp(1, cap), cap);
        if ks <= 1 || (site.kind == kind && ks <= site.ks) {
            return None;
        }
        (kind, ks)
    };
    site.kind = kind;
    site.ks = ks;
    site.min_blocks = kind.min_blocks(&tree.knobs);
    site.reduce_min_blocks = kind.reduce_min_blocks(&tree.knobs);
    Some(site)
}

pub(crate) fn propose_mm_mxfp8_wide(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (site, epi) = match_cuda_site(tree, at, mxfp8_wide_site)?;
    let code = epilogue::code(epi.mode);
    if matches!(
        site.kind,
        MmKind::Mxfp8Split | MmKind::Mxfp8WideSplit | MmKind::Mxfp8MidSplit
    ) && (matches!(code, EPI_GELU_TANH | EPI_GELU | EPI_BIAS_ADD) || has_bias2(epi.mode))
    {
        return None;
    }
    if !site.kind.is_split()
        && !site.kind.takes_bias2()
        && (code == EPI_BIAS_ADD || has_bias2(epi.mode))
    {
        return None;
    }
    Some(site.draft(epi))
}

pub(crate) fn propose_mxfp8_wide_fallback(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (mut site, epi) = match_cuda_site(tree, at, mxfp8_wide_site)?;
    site.kind = site.kind.fallback_r64()?;
    let code = epilogue::code(epi.mode);
    if !site.kind.is_split()
        && !site.kind.takes_bias2()
        && (code == EPI_BIAS_ADD || has_bias2(epi.mode))
    {
        return None;
    }
    Some(site.draft(epi))
}

crate::cuda_rule!("fast_mm_mxfp8_wide", propose_mm_mxfp8_wide);
crate::cuda_rule!("fast_mm_mxfp8_wide_fallback", propose_mxfp8_wide_fallback);
