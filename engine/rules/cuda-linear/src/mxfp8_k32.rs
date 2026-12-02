//! Fused MXFP8 HyperConn up-mix and K%32 linear CUDA rules.

use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::{Act, Op, Order, Stage, View};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored, writable};
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Compute, Draft, GUESS, Kernel, Launch, Load, Needs, Ops, Shape, Step, T, Term, Tree,
    load_key,
};

const STR_WARPS: usize = 4;
const STR_THREADS: usize = STR_WARPS * 32;
const M16_THREADS: usize = 64;
const TC_THREADS: usize = 128;
const MM_TC_THREADS: usize = 256;
const MAX_HC: usize = 8;
const TC_MIN_M: usize = 17;

pub(crate) const MAX_M: usize = (u32::MAX as usize) - 128;
pub(crate) const MAX_N: usize = (u32::MAX as usize) - 64;
pub(crate) const MAX_K: usize = (u32::MAX as usize) - 256;

const FLAG_X_BF16: u32 = 1 << 0;
const FLAG_HN_BF16: u32 = 1 << 1;
const FLAG_Y_BF16: u32 = 1 << 2;
const FLAG_R_MM: u32 = 1 << 3;
const FLAG_R_SIG: u32 = 1 << 4;
const FLAG_R_MUL: u32 = 1 << 5;

mod base {
    use super::*;

    tessera_lower::kernel_base! {
        abstract {}
        concrete {
            str_min: MK_STR_MIN = 8;
            m16_min: MK_M16_MIN = 2;
            tc_min: MK_TC_MIN = 2;
        }
    }

    const fn required(_: &Port) -> &'static [&'static str] {
        &["str_min", "m16_min", "tc_min"]
    }

    pub fn check(tree: &Tree, at: T, port: &'static Port) -> Option<Result<Vec<Draft>, String>> {
        let drafts = propose_hc_up(tree, at, port)?;
        Some(Ok(drafts))
    }
}

tessera_lower::kernel_module! {
    file = "mxfp8_k32.cu",
    base = base,
    rule = "cuda_hc_up_mix_mxfp8",
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum ExecMode {
    M1,
    M4,
    M8,
    M16,
    Tc,
    Hc4Tc,
    Hc4128Tc,
    Mm128Tc,
}

impl ExecMode {
    fn pick(m: usize, hc: usize, allow_tc: bool, hc_mix: bool) -> Self {
        if m == 1 {
            Self::M1
        } else if m <= 4 {
            Self::M4
        } else if !hc_mix && m <= 16 {
            Self::M8
        } else if allow_tc && hc_mix && hc == 4 && m > 64 {
            Self::Hc4128Tc
        } else if allow_tc && hc_mix && hc == 4 {
            Self::Hc4Tc
        } else if allow_tc && m < if hc_mix { TC_MIN_M } else { 33 } {
            Self::M16
        } else if allow_tc && !hc_mix && m > 64 {
            Self::Mm128Tc
        } else if allow_tc {
            Self::Tc
        } else {
            Self::M8
        }
    }

    fn threads(self, hc_mix: bool) -> usize {
        match self {
            Self::Hc4Tc | Self::Hc4128Tc | Self::Mm128Tc => MM_TC_THREADS,
            Self::Tc if !hc_mix => MM_TC_THREADS,
            Self::Tc => TC_THREADS,
            Self::M16 => M16_THREADS,
            Self::M1 | Self::M4 | Self::M8 => STR_THREADS,
        }
    }

    fn smem(self, hc_mix: bool) -> usize {
        match (self, hc_mix) {
            (Self::M1 | Self::M4 | Self::M8, _) => 0,
            (Self::M16, true) => 11_232,
            (Self::M16, false) => 8_032,
            (Self::Hc4Tc, _) | (Self::Tc, false) => 38_144,
            (Self::Hc4128Tc | Self::Mm128Tc, _) => 47_360,
            (Self::Tc, true) => 44_928,
        }
    }

    fn entry(self, hc_mix: bool) -> &'static str {
        match (self, hc_mix) {
            (Self::M1, true) => "mk_hc_m1",
            (Self::M4, true) => "mk_hc_m4",
            (Self::M8, true) => "mk_hc_m8",
            (Self::M16, true) => "mk_hc_m16",
            (Self::Hc4Tc, _) => "mk_hc4_tc",
            (Self::Hc4128Tc, _) => "mk_hc4_128_tc",
            (Self::Tc, true) => "mk_hc_tc",
            (Self::M1, false) => "mk_mm_m1",
            (Self::M4, false) => "mk_mm_m4",
            (Self::M8, false) => "mk_mm_m8",
            (Self::M16, false) => "mk_mm_m16",
            (Self::Tc, false) => "mk_mm_tc",
            (Self::Mm128Tc, _) => "mk_mm128_tc",
        }
    }

    fn grid(self, m: usize, out_cols: usize, hc_mix: bool) -> Shape {
        match self {
            Self::M1 => Shape::Grid {
                across: out_cols.div_ceil(STR_WARPS),
                down: m,
                threads: STR_THREADS,
            },
            Self::M4 => Shape::Grid {
                across: out_cols.div_ceil(STR_WARPS),
                down: m.div_ceil(4),
                threads: STR_THREADS,
            },
            Self::M8 => Shape::Grid {
                across: out_cols.div_ceil(STR_WARPS),
                down: m.div_ceil(8),
                threads: STR_THREADS,
            },
            Self::M16 => Shape::Grid {
                across: out_cols.div_ceil(16),
                down: m.div_ceil(16),
                threads: M16_THREADS,
            },
            Self::Hc4Tc => Shape::Grid {
                across: out_cols.div_ceil(32),
                down: m.div_ceil(64),
                threads: MM_TC_THREADS,
            },
            Self::Hc4128Tc => Shape::Grid {
                across: out_cols.div_ceil(32),
                down: m.div_ceil(128),
                threads: MM_TC_THREADS,
            },
            Self::Mm128Tc => Shape::Grid {
                across: out_cols.div_ceil(128),
                down: m.div_ceil(128),
                threads: MM_TC_THREADS,
            },
            Self::Tc if hc_mix => Shape::Grid {
                across: out_cols.div_ceil(64),
                down: m.div_ceil(64),
                threads: TC_THREADS,
            },
            Self::Tc => Shape::Grid {
                across: out_cols.div_ceil(128),
                down: m.div_ceil(64),
                threads: MM_TC_THREADS,
            },
        }
    }
}

fn plain_bf16(form: &dyn Stored) -> Option<bool> {
    match form.name() {
        n if n == F32_FORM.name() => Some(false),
        n if n == BF16_FORM.name() => Some(true),
        _ => None,
    }
}

fn elem_bytes(bf16: bool, elems: usize) -> f64 {
    (if bf16 { 2 } else { 4 } * elems) as f64
}

pub(crate) fn check_bounds(m: usize, out_cols: usize, k: usize, hc: usize) -> Option<()> {
    if m == 0
        || out_cols == 0
        || k == 0
        || hc == 0
        || hc > MAX_HC
        || m > MAX_M
        || out_cols > MAX_N
        || k > MAX_K
        || !k.is_multiple_of(32)
        || !out_cols.is_multiple_of(16)
    {
        return None;
    }
    let total_w = out_cols.checked_mul(hc)?;
    if total_w > MAX_N {
        return None;
    }
    u32::try_from(m).ok()?;
    u32::try_from(out_cols).ok()?;
    u32::try_from(k).ok()?;
    u32::try_from(total_w).ok()?;
    u32::try_from(out_cols.div_ceil(STR_WARPS)).ok()?;
    let row_bytes = (k / 32).checked_mul(33)?;
    total_w.checked_mul(row_bytes)?;
    m.checked_mul(k)?.checked_mul(4)?;
    m.checked_mul(total_w)?.checked_mul(4)?;
    Some(())
}

/// Fused MXFP8 HyperConn up-projection, sigmoid gate, and stream mean.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_hc_up_mix_mxfp8",
    sizes = [self.m, self.hc, self.h, self.k],
    work = self.m * self.hc * self.h * self.k,
    guess = GUESS * 0.15,
    order = Order::PerConfig,
    needs = Needs {
        bf16_tile: true,
        ..needs(Backend::Cuda, self.mode.smem(true), self.mode.threads(true))
    },
    accepts = hc_accepts,
    emits = hc_emits,
    source = PORT.source(self.tune, self.mode.entry(true)),
    launches = hc_launches,
    shape = self.mode.grid(self.m, self.h, true),
    load = hc_load,
    load_key = load_key((self.m, self.hc, self.h, self.k, self.flags, self.mode, self.tune)),
)]
struct HcUpMixMx8 {
    m: usize,
    hc: usize,
    h: usize,
    k: usize,
    flags: u32,
    mode: ExecMode,
    form: &'static dyn Stored,
    tune: base::Tune,
}

fn hc_accepts(k: &HcUpMixMx8, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => plain_bf16(form) == Some((k.flags & FLAG_X_BF16) != 0),
        1 => form.name() == k.form.name(),
        2 => plain_bf16(form) == Some((k.flags & FLAG_HN_BF16) != 0),
        _ => false,
    }
}

fn hc_emits(k: &HcUpMixMx8, form: &dyn Stored) -> bool {
    plain_bf16(form) == Some((k.flags & FLAG_Y_BF16) != 0)
}

fn hc_launches(k: &HcUpMixMx8, step: &Step) -> Vec<Launch> {
    vec![Launch {
        args: vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.out(),
            Arg::count(k.m),
            Arg::count(k.h),
            Arg::count(k.k),
            Arg::count(k.hc),
            Arg::value(&k.flags),
        ],
        shape: k.shape().expect("a grid"),
    }]
}

fn shared_load(
    mode: ExecMode,
    grid: Shape,
    k: usize,
    hc: usize,
    hc_mix: bool,
    reads: Vec<f64>,
    written: f64,
) -> Option<Load> {
    let Shape::Grid {
        across,
        down,
        threads,
    } = grid
    else {
        return None;
    };
    let (trips, trip) = match mode {
        ExecMode::Hc4128Tc | ExecMode::Mm128Tc => (
            k.div_ceil(64) as f64,
            Ops {
                fp8_flops: (2 * 128 * 128 * 64 / threads) as f64,
                loads: 1.0,
                width: 16.0,
                fresh: 1.0,
                ..Ops::default()
            },
        ),
        ExecMode::Hc4Tc | ExecMode::Tc if !hc_mix || mode == ExecMode::Hc4Tc => (
            k.div_ceil(64) as f64,
            Ops {
                fp8_flops: (2 * 64 * 128 * 64 / threads) as f64,
                loads: 1.0,
                width: 16.0,
                fresh: 1.0,
                ..Ops::default()
            },
        ),
        ExecMode::Tc => (
            (hc * k.div_ceil(128)) as f64,
            Ops {
                fp8_flops: (2 * 64 * 64 * 128 / threads) as f64,
                loads: 1.0,
                width: 16.0,
                fresh: 1.0,
                ..Ops::default()
            },
        ),
        ExecMode::M16 => (
            (hc * k.div_ceil(128)) as f64,
            Ops {
                fp8_flops: (2 * 16 * 16 * 128 / threads) as f64,
                loads: 1.0,
                width: 16.0,
                fresh: 1.0,
                ..Ops::default()
            },
        ),
        _ => (
            (hc as f64) * (k as f64 / 512.0).max(1.0),
            Ops {
                float: 8.0,
                int: 4.0,
                loads: 1.0,
                width: 16.0,
                fresh: 1.0,
                ..Ops::default()
            },
        ),
    };
    Some(Load {
        threads: across * down * threads,
        group: threads,
        trips,
        trip,
        reads,
        written,
        flight: 512.0,
        ..Load::default()
    })
}

fn hc_load(k: &HcUpMixMx8, _: usize) -> Option<Load> {
    let w_bytes = k.form.bytes(k.hc * k.h * k.k) as f64;
    let x_bytes = elem_bytes((k.flags & FLAG_X_BF16) != 0, k.m * k.k);
    let hn_bytes = elem_bytes((k.flags & FLAG_HN_BF16) != 0, k.m * k.hc * k.h);
    let y_bytes = elem_bytes((k.flags & FLAG_Y_BF16) != 0, k.m * k.h);
    shared_load(
        k.mode,
        k.mode.grid(k.m, k.h, true),
        k.k,
        k.hc,
        true,
        vec![w_bytes, x_bytes, hn_bytes],
        y_bytes,
    )
}

/// Non-256-aligned `K % 32 == 0` MXFP8 matmul kernel.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_mm_mxfp8_k32",
    sizes = [self.m, self.n, self.k],
    work = self.m * self.n * self.k,
    guess = GUESS * 0.15,
    order = Order::PerConfig,
    needs = Needs {
        bf16_tile: true,
        ..needs(Backend::Cuda, self.mode.smem(false), self.mode.threads(false))
    },
    accepts = mm_accepts,
    emits = mm_emits,
    source = PORT.source(self.tune, self.mode.entry(false)),
    launches = mm_launches,
    shape = self.mode.grid(self.m, self.n, false),
    load = mm_load,
    load_key = load_key((self.m, self.n, self.k, self.flags, self.mode, self.tune)),
)]
struct MmMx8K32 {
    m: usize,
    n: usize,
    k: usize,
    flags: u32,
    mode: ExecMode,
    form: &'static dyn Stored,
    tune: base::Tune,
}

fn mm_accepts(k: &MmMx8K32, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => plain_bf16(form) == Some((k.flags & FLAG_X_BF16) != 0),
        1 => form.name() == k.form.name(),
        _ => false,
    }
}

fn mm_emits(k: &MmMx8K32, form: &dyn Stored) -> bool {
    plain_bf16(form) == Some((k.flags & FLAG_Y_BF16) != 0)
}

fn mm_launches(k: &MmMx8K32, step: &Step) -> Vec<Launch> {
    vec![Launch {
        args: vec![
            step.read(0),
            step.read(1),
            step.out(),
            Arg::count(k.m),
            Arg::count(k.n),
            Arg::count(k.k),
            Arg::value(&k.flags),
        ],
        shape: k.shape().expect("a grid"),
    }]
}

fn mm_load(k: &MmMx8K32, _: usize) -> Option<Load> {
    let w_bytes = k.form.bytes(k.n * k.k) as f64;
    let x_bytes = elem_bytes((k.flags & FLAG_X_BF16) != 0, k.m * k.k);
    let y_bytes = elem_bytes((k.flags & FLAG_Y_BF16) != 0, k.m * k.n);
    shared_load(
        k.mode,
        k.mode.grid(k.m, k.n, false),
        k.k,
        1,
        false,
        vec![w_bytes, x_bytes],
        y_bytes,
    )
}

fn propose_hc_up(tree: &Tree, at: T, port: &'static base::Port) -> Option<Vec<Draft>> {
    let mean_node = tree.node(at);
    let Term::Op(Op::Mean(axis)) = mean_node.term else {
        return None;
    };
    let [reshaped_t] = mean_node.args[..] else {
        return None;
    };
    if tree.root(reshaped_t) {
        return None;
    }
    let r_node = tree.node(reshaped_t);
    let Term::Op(Op::View(View::Reshape(_))) = r_node.term else {
        return None;
    };
    let rank = r_node.shape.len();
    let ax = axis as usize;
    if rank < 2 || ax + 2 != rank {
        return None;
    }
    let m: usize = r_node.shape[..ax].iter().product();
    let hc = r_node.shape[ax];
    let h = r_node.shape[ax + 1];
    if !(2..=MAX_HC).contains(&hc) {
        return None;
    }
    let [mul_t] = r_node.args[..] else {
        return None;
    };
    if tree.root(mul_t) {
        return None;
    }
    let mul_node = tree.node(mul_t);
    if mul_node.term != Term::Stage(Stage::Mul) {
        return None;
    }
    let [a, b] = mul_node.args[..] else {
        return None;
    };
    if a == b {
        return None;
    }
    let y_bf16 = plain_bf16(writable(mean_node.form))?;
    let mul_bf16 = plain_bf16(mul_node.form)?;
    let r_bf16 = plain_bf16(r_node.form)?;
    for (sig_t, hn_t) in [(a, b), (b, a)] {
        if tree.root(sig_t) {
            continue;
        }
        let sig_node = tree.node(sig_t);
        if sig_node.term != Term::Stage(Stage::Act(Act::Sigmoid)) {
            continue;
        }
        let [mm_t] = sig_node.args[..] else {
            continue;
        };
        if tree.root(mm_t) {
            continue;
        }
        let mm_node = tree.node(mm_t);
        if mm_node.term != Term::Op(Op::Matmul) {
            continue;
        }
        let [down_t, up_t] = mm_node.args[..] else {
            continue;
        };
        if !tree.leaf(up_t) {
            continue;
        }
        let up_node = tree.node(up_t);
        if up_node.form.name() != "mxfp8" {
            continue;
        }
        let [n, k] = up_node.shape[..] else {
            continue;
        };
        if !k.is_multiple_of(32) || k.is_multiple_of(256) {
            continue;
        }
        if n != hc * h
            || tree.elements(down_t) != m * k
            || tree.elements(hn_t) != m * n
            || tree.elements(at) != m * h
        {
            continue;
        }
        let Some(x_bf16) = plain_bf16(tree.node(down_t).form) else {
            continue;
        };
        let Some(hn_bf16) = plain_bf16(tree.node(hn_t).form) else {
            continue;
        };
        let Some(mm_bf16) = plain_bf16(mm_node.form) else {
            continue;
        };
        let Some(sig_bf16) = plain_bf16(sig_node.form) else {
            continue;
        };
        check_bounds(m, h, k, hc)?;
        let mut flags = 0u32;
        if x_bf16 {
            flags |= FLAG_X_BF16;
        }
        if hn_bf16 {
            flags |= FLAG_HN_BF16;
        }
        if y_bf16 {
            flags |= FLAG_Y_BF16;
        }
        if mm_bf16 {
            flags |= FLAG_R_MM;
        }
        if sig_bf16 {
            flags |= FLAG_R_SIG;
        }
        if mul_bf16 || r_bf16 {
            flags |= FLAG_R_MUL;
        }
        let allow_tc = tree.compute_at(mm_t) == Compute::Bf16;
        let mode = ExecMode::pick(m, hc, allow_tc, true);
        let target = Target {
            rows: m as u64,
            chip: &tree.chip,
        };
        let kernel = HcUpMixMx8 {
            m,
            hc,
            h,
            k,
            flags,
            mode,
            form: up_node.form,
            tune: port.tune(&tree.knobs, &target),
        };
        return Some(vec![Draft::new(kernel, [down_t, up_t, hn_t], m * h)]);
    }
    None
}

fn propose_mm_k32(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    if node.term != Term::Op(Op::Matmul) {
        return None;
    }
    let [x_t, w_t] = node.args[..] else {
        return None;
    };
    if !tree.leaf(w_t) {
        return None;
    }
    let w_node = tree.node(w_t);
    if w_node.form.name() != "mxfp8" {
        return None;
    }
    let [n, k] = w_node.shape[..] else {
        return None;
    };
    if !k.is_multiple_of(32) || k.is_multiple_of(256) {
        return None;
    }
    let x_bf16 = plain_bf16(tree.node(x_t).form)?;
    let y_bf16 = plain_bf16(writable(node.form))?;
    let x_elems = tree.elements(x_t);
    if k == 0 || !x_elems.is_multiple_of(k) {
        return None;
    }
    let m = x_elems / k;
    if tree.elements(at) != m.checked_mul(n)? {
        return None;
    }
    check_bounds(m, n, k, 1)?;
    let mut flags = 0u32;
    if x_bf16 {
        flags |= FLAG_X_BF16;
    }
    if y_bf16 {
        flags |= FLAG_Y_BF16;
    }
    let allow_tc = tree.compute_at(at) == Compute::Bf16;
    let mode = ExecMode::pick(m, 1, allow_tc, false);
    let target = Target {
        rows: m as u64,
        chip: &tree.chip,
    };
    let kernel = MmMx8K32 {
        m,
        n,
        k,
        flags,
        mode,
        form: w_node.form,
        tune: PORT.tune(&tree.knobs, &target),
    };
    Some(vec![Draft::new(kernel, [x_t, w_t], m * n)])
}

cuda_rule!("cuda_mm_mxfp8_k32", propose_mm_k32);
