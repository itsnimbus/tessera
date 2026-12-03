//! High-occupancy direct-FMA MXFP8 thin-decode (M = 1..4) CUDA rules.

use crate::plain_bf16;
use tessera_device::epilogue::{
    self, EPI_BIAS_ADD, EPI_GELU, EPI_GELU_TANH, EPI_ROW_SCALE_ADD, has_bias2, has_other,
};
use tessera_device::{Backend, cuda_rule, io_defs, needs};
use tessera_graph::{Op, Order};
use tessera_linear::io::{epi_accepts, push_epi_reads, weight_x_accepts, x_accepts};
use tessera_linear::{Epi, MatmulBase, MmDims, check_mm_base, match_cuda_site};
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Draft, Kernel, Launch, Load, Needs, Ops, Shape, Step, T, Term, Tree, load_key,
};

const SRC: &str = include_str!("mxfp8_decode.cu");
const WIDE_WARPS: usize = 4;
const SMEM_U32_PER_WARP: usize = 136;
const WIDE_SMEM: usize = WIDE_WARPS * SMEM_U32_PER_WARP * 4;
const NARROW_MAX_N: usize = 512;
const NARROW_MIN_K: usize = 2048;
const NARROW8_MAX_N: usize = 512;
const NARROW8_MIN_K: usize = 4096;

pub(crate) const MAX_M: usize = 4;
pub(crate) const MAX_N: usize = (u32::MAX as usize) - 16;
pub(crate) const MAX_K: usize = (u32::MAX as usize) - 1024;

tessera_device::device_module!(
    mxfp8_decode_source,
    mxfp8_decode_source_with = Cuda("mxfp8_decode.kernel", SRC, &[])
);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum DecKind {
    Wide,
    Nar4,
    Nar8,
}

impl DecKind {
    fn name(self) -> &'static str {
        match self {
            Self::Wide => "cuda_mxfp8_decode",
            Self::Nar4 | Self::Nar8 => "cuda_mxfp8_decode_narrow",
        }
    }

    fn warps(self) -> usize {
        match self {
            Self::Wide | Self::Nar4 => 4,
            Self::Nar8 => 8,
        }
    }

    fn threads(self) -> usize {
        self.warps() * 32
    }

    fn smem(self, m: usize) -> usize {
        match self {
            Self::Wide => WIDE_SMEM,
            Self::Nar4 | Self::Nar8 => (self.warps() * SMEM_U32_PER_WARP + m * self.warps()) * 4,
        }
    }

    fn entry(self, m: usize) -> &'static str {
        match (self, m) {
            (Self::Wide, 1) => "cuda_mxfp8_dec_wide_m1",
            (Self::Wide, 2) => "cuda_mxfp8_dec_wide_m2",
            (Self::Wide, 3) => "cuda_mxfp8_dec_wide_m3",
            (Self::Wide, 4) => "cuda_mxfp8_dec_wide_m4",
            (Self::Nar4, 2) => "cuda_mxfp8_dec_nar4_m2",
            (Self::Nar4, 3) => "cuda_mxfp8_dec_nar4_m3",
            (Self::Nar4, 4) => "cuda_mxfp8_dec_nar4_m4",
            (Self::Nar8, 2) => "cuda_mxfp8_dec_nar8_m2",
            (Self::Nar8, 3) => "cuda_mxfp8_dec_nar8_m3",
            (Self::Nar8, 4) => "cuda_mxfp8_dec_nar8_m4",
            _ => unreachable!("mxfp8_decode invalid (kind, m)"),
        }
    }

    fn groups(self, n: usize) -> usize {
        match self {
            Self::Wide => n.div_ceil(WIDE_WARPS),
            Self::Nar4 | Self::Nar8 => n,
        }
    }
}

pub(crate) fn check_bounds(m: usize, n: usize, k: usize) -> Option<()> {
    if m == 0
        || m > MAX_M
        || n == 0
        || n > MAX_N
        || !(1024..=MAX_K).contains(&k)
        || !k.is_multiple_of(256)
    {
        return None;
    }
    u32::try_from(m).ok()?;
    u32::try_from(n).ok()?;
    u32::try_from(k).ok()?;
    let nblk = k / 32;
    let row_bytes = nblk.checked_mul(33)?;
    n.checked_mul(row_bytes)?;
    m.checked_mul(k)?.checked_mul(4)?;
    m.checked_mul(n)?.checked_mul(4)?;
    Some(())
}

/// Direct-FMA MXFP8 thin-decode kernel for `M = 1..4`.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.kind.name(),
    sizes = self.dims,
    work = self.dims[0] * self.dims[1] * self.dims[2],
    accepts = dec_accepts,
    emits = dec_emits,
    needs = dec_needs(self),
    order = Order::PerConfig,
    source = mxfp8_decode_source_with(
        self.kind.entry(self.dims[0]),
        io_defs(
            (self.mode == 0 && self.dims[2].is_multiple_of(512)).then_some(("MXD_PLAIN", 1)),
            self.bf16[0],
            self.bf16[1],
            self.bf16[2],
        ),
    ),
    launches = dec_launches,
    shape = Shape::grid((self.kind.groups(self.dims[1]), 1), self.kind.threads()),
    load = dec_load,
    load_key = load_key((self.kind, self.dims, self.mode, self.bf16, self.form.name())),
    unproven,
)]
struct CudaMxfp8Decode {
    kind: DecKind,
    dims: [usize; 3],
    mode: u32,
    bf16: [bool; 3],
    form: &'static dyn Stored,
}

fn dec_needs(k: &CudaMxfp8Decode) -> Needs {
    needs(Backend::Cuda, k.kind.smem(k.dims[0]), k.kind.threads())
}

fn dec_accepts(k: &CudaMxfp8Decode, input: usize, form: &dyn Stored) -> bool {
    if input >= 2 {
        return epi_accepts(k.mode, input, 2, k.bf16[2], form);
    }
    weight_x_accepts(input, k.bf16[0], k.form, form)
}

fn dec_emits(k: &CudaMxfp8Decode, form: &dyn Stored) -> bool {
    x_accepts(k.bf16[1], form)
}

fn dec_launches(k: &CudaMxfp8Decode, step: &Step) -> Vec<Launch> {
    let [_, n, kk] = k.dims;
    let other = step.read(if has_other(k.mode) { 2 } else { 0 });
    vec![Launch {
        args: vec![
            step.read(0),
            step.read(1),
            other,
            step.out(),
            Arg::count(n),
            Arg::count(kk),
            Arg::value(&k.mode),
        ],
        shape: k.shape().expect("a grid"),
    }]
}

fn dec_load(k: &CudaMxfp8Decode, _: usize) -> Option<Load> {
    let [m, n, kk] = k.dims;
    let [x_bf16, y_bf16, o_bf16] = k.bf16;
    let groups = k.kind.groups(n);
    let threads = k.kind.threads();
    let x_elem = if x_bf16 { 2 } else { 4 };
    let y_elem = if y_bf16 { 2 } else { 4 };
    let mut reads = vec![k.form.bytes(n * kk) as f64, (x_elem * m * kk) as f64];
    push_epi_reads(&mut reads, k.mode, o_bf16, m, n);
    let step_k = match k.kind {
        DecKind::Wide => 512.0,
        DecKind::Nar4 => 2048.0,
        DecKind::Nar8 => 4096.0,
    };
    let held = match (k.kind, m, x_bf16) {
        (DecKind::Wide, 1, true) => 42.0,
        (DecKind::Wide, 1, false) => 53.0,
        (DecKind::Wide, 2, true) => 56.0,
        (DecKind::Wide, 2, false) => 72.0,
        (DecKind::Wide, 3, true) => 68.0,
        (DecKind::Wide, 3, false) => 80.0,
        (DecKind::Wide, _, true) => 72.0,
        (DecKind::Wide, _, false) => 80.0,
        (DecKind::Nar4, 2, true) => 60.0,
        (DecKind::Nar4, 2, false) => 72.0,
        (DecKind::Nar4, 3, true) => 71.0,
        (DecKind::Nar4, 3, false) => 80.0,
        (DecKind::Nar4, _, true) => 77.0,
        (DecKind::Nar4, _, false) => 80.0,
        (DecKind::Nar8, 2, true) => 54.0,
        (DecKind::Nar8, 2, false) => 55.0,
        (DecKind::Nar8, 3, true) => 63.0,
        (DecKind::Nar8, 3, false) => 64.0,
        (DecKind::Nar8, _, true) => 71.0,
        (DecKind::Nar8, _, false) => 76.0,
    };
    let w_loads = 1.03125 + 0.03125 * (m as f64);
    Some(Load {
        threads: groups * threads,
        group: threads,
        trips: (kk as f64 / step_k).max(1.0),
        trip: Ops {
            float: (20 * m) as f64,
            int: 16.0,
            loads: w_loads,
            width: 16.0,
            fresh: 1.0,
            shared: 1.0,
            held,
            e4m3: 16.0,
            ..Ops::default()
        },
        reads,
        written: (y_elem * m * n) as f64,
        flight: 256.0,
        group_bytes: k.kind.smem(m) as f64,
    })
}

fn has_blocking_knobs(tree: &Tree, m: usize) -> bool {
    if m == 1 {
        const KEYS: [&str; 7] = [
            "warps",
            "narrow_max_n",
            "narrow_warps",
            "prefetch",
            "load_hint",
            "unroll",
            "min_blocks",
        ];
        return KEYS
            .iter()
            .any(|key| tree.knobs.get("fast_gemv_mxfp8", key).is_some());
    }
    const MM_KEYS: [&str; 4] = ["splits", "min_blocks", "wide_rows", "target_groups"];
    MM_KEYS.iter().any(|key| {
        tree.knobs.get("fast_mm_mxfp8", key).is_some()
            || tree.knobs.get("fast_mm_mxfp8_sk", key).is_some()
    })
}

struct DecSite(MatmulBase);

impl MmDims for DecSite {
    fn dims(&self) -> (usize, usize) {
        (self.0.m, self.0.n)
    }
}

fn pick_mm_site(tree: &Tree, mat: T) -> Option<DecSite> {
    let base = check_mm_base(tree, mat, true)?.ok()?;
    if base.x_mx8 || base.form.name() != "mxfp8" || has_blocking_knobs(tree, base.m) {
        return None;
    }
    check_bounds(base.m, base.n, base.k)?;
    Some(DecSite(base))
}

fn propose_m1_wide(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if has_blocking_knobs(tree, 1) {
        return None;
    }
    let node = tree.node(at);
    if node.term != Term::Op(Op::Matmul) {
        return None;
    }
    let [x, w] = node.args[..] else {
        return None;
    };
    if !tree.leaf(w) {
        return None;
    }
    let w_node = tree.node(w);
    if w_node.form.name() != "mxfp8" {
        return None;
    }
    let [n, k] = w_node.shape[..] else {
        return None;
    };
    if n <= NARROW_MAX_N || k < 2048 || !k.is_multiple_of(1024) || tree.elements(x) != k {
        return None;
    }
    check_bounds(1, n, k)?;
    let x_bf16 = plain_bf16(tree.node(x).form)?;
    let y_bf16 = plain_bf16(node.form)?;
    let kernel = CudaMxfp8Decode {
        kind: DecKind::Wide,
        dims: [1, n, k],
        mode: 0,
        bf16: [x_bf16, y_bf16, false],
        form: w_node.form,
    };
    Some(vec![Draft::new(kernel, [x, w], n)])
}

fn draft_mm(site: DecSite, epi: Epi, kind: DecKind) -> Option<Vec<Draft>> {
    let base = site.0;
    let code = epilogue::code(epi.mode);
    if epi.y_mx8
        || epi.o_mx8
        || has_bias2(epi.mode)
        || matches!(
            code,
            EPI_BIAS_ADD | EPI_GELU | EPI_GELU_TANH | EPI_ROW_SCALE_ADD
        )
    {
        return None;
    }
    let kernel = CudaMxfp8Decode {
        kind,
        dims: [base.m, base.n, base.k],
        mode: epi.mode,
        bf16: [base.x_bf16, epi.y_bf16, epi.o_bf16],
        form: base.form,
    };
    let reads = [base.x, base.w].into_iter().chain(epi.other);
    Some(vec![Draft::new(kernel, reads, base.m * base.n)])
}

fn propose_wide(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if let Some(m1) = propose_m1_wide(tree, at) {
        return Some(m1);
    }
    let (site, epi) = match_cuda_site(tree, at, pick_mm_site)?;
    if site.0.n <= NARROW_MAX_N && site.0.k >= NARROW_MIN_K {
        return None;
    }
    draft_mm(site, epi, DecKind::Wide)
}

fn propose_narrow(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (site, epi) = match_cuda_site(tree, at, pick_mm_site)?;
    if site.0.n > NARROW_MAX_N || site.0.k < NARROW_MIN_K {
        return None;
    }
    let kind = if site.0.n <= NARROW8_MAX_N && site.0.k >= NARROW8_MIN_K {
        DecKind::Nar8
    } else {
        DecKind::Nar4
    };
    draft_mm(site, epi, kind)
}

cuda_rule!("cuda_mxfp8_decode", propose_wide);
cuda_rule!("cuda_mxfp8_decode_narrow", propose_narrow);
