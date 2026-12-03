//! Narrow-N 128x256x32 streaming-X BF16 prefill matmul rule.

use crate::{PrefillSite, mm_prefill_launches, pick_split_k, split_red_draft};
use tessera_device::epilogue::{self, EPI_ROW_SCALE_ADD, EPI_SIGMOID};
use tessera_device::{Backend, cuda_rule, io_defs, needs};
use tessera_graph::Order;
use tessera_linear::io::{epi_accepts, push_epi_reads, weight_x_accepts, x_accepts};
use tessera_linear::{MatmulBase, check_mm_base, match_cuda_site};
use tessera_lower::form::Load as Stored;
use tessera_lower::{Draft, Kernel, Launch, Load, Needs, Read, Shape, Step, T, Tree, load_key};

const SRC: &str = include_str!("bf16_n256.cu");
const SMEM_BYTES: usize = 73_728;
const MIN_ROWS: usize = 256;
const MIN_N: usize = 144;
const MAX_N_TILE: usize = 256;
const TARGET_GROUPS: usize = 48;

pub(crate) const MAX_M: usize = (u32::MAX as usize) - 128;
pub(crate) const MAX_K: usize = (u32::MAX as usize) - 32;

tessera_device::device_module!(
    pub(crate) bf16_n256_source,
    pub(crate) bf16_n256_source_with = Cuda(
        "bf16_n256.kernel",
        SRC,
        &[("prefill_util.cuh", include_str!("prefill_util.cuh"))]
    )
);

pub(crate) fn pick_sk(m: usize, n: usize, k: usize) -> usize {
    pick_split_k(
        m.div_ceil(128),
        TARGET_GROUPS,
        TARGET_GROUPS,
        k / 32,
        2,
        12,
        m,
        n,
    )
}

pub(crate) fn check_bounds(m: usize, n: usize, k: usize, ks: usize) -> Option<()> {
    if m < MIN_ROWS
        || !(MIN_N..=MAX_N_TILE).contains(&n)
        || k == 0
        || ks == 0
        || m > MAX_M
        || k > MAX_K
        || !n.is_multiple_of(16)
        || !k.is_multiple_of(32)
    {
        return None;
    }
    u32::try_from(m).ok()?;
    u32::try_from(n).ok()?;
    u32::try_from(k).ok()?;
    u32::try_from(ks).ok()?;
    m.checked_mul(k)?.checked_mul(4)?;
    n.checked_mul(k)?.checked_mul(2)?;
    let out_elems = m.checked_mul(n)?;
    out_elems.checked_mul(ks)?.checked_mul(4)?;
    u32::try_from((out_elems / 4).div_ceil(256)).ok()?;
    Some(())
}

/// 128x256x32 3-stage streaming-X BF16 matmul (direct or uneven split-K).
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.ks > 1 { "cuda_mm_bf16_n256_sk" } else { "cuda_mm_bf16_n256" },
    sizes = [self.m, self.n, self.k],
    work = self.m * self.n * self.k,
    accepts = bf_accepts,
    emits = bf_emits,
    needs = Needs {
        bf16_tile: true,
        dynamic_shared: SMEM_BYTES,
        ..needs(Backend::Cuda, 0, 512)
    },
    order = Order::PerConfig,
    source = bf16_n256_source_with(
        if self.ks > 1 {
            "cuda_bf16_n256_sk"
        } else {
            match self.mode {
                0 => "cuda_bf16_n256_plain",
                EPI_SIGMOID => "cuda_bf16_n256_sig",
                _ => "cuda_bf16_n256_epi",
            }
        },
        io_defs(None, self.x_bf16, self.y_bf16, self.o_bf16),
    ),
    launches = bf_launches,
    shape = Shape::grid((self.ks, self.m.div_ceil(128)), 512),
    load = bf_load,
    load_key = load_key((self.m, self.n, self.k, self.ks, self.mode, [self.x_bf16, self.y_bf16, self.o_bf16], self.form.name())),
    unproven,
)]
struct CudaBf16N256 {
    m: usize,
    n: usize,
    k: usize,
    ks: usize,
    mode: u32,
    x_bf16: bool,
    y_bf16: bool,
    o_bf16: bool,
    form: &'static dyn Stored,
}

fn bf_accepts(k: &CudaBf16N256, input: usize, form: &dyn Stored) -> bool {
    if input >= 2 {
        return epi_accepts(k.mode, input, 2, k.o_bf16, form);
    }
    weight_x_accepts(input, k.x_bf16, k.form, form)
}

fn bf_emits(k: &CudaBf16N256, form: &dyn Stored) -> bool {
    x_accepts(k.y_bf16, form)
}

fn bf_launches(k: &CudaBf16N256, step: &Step) -> Vec<Launch> {
    let shape = k.shape().expect("a grid");
    mm_prefill_launches(step, shape, k.m, k.n, k.k, k.ks, k.mode, true)
}

fn bf_load(k: &CudaBf16N256, _: usize) -> Option<Load> {
    let groups = k.ks * k.m.div_ceil(128);
    let x_elem = if k.x_bf16 { 2 } else { 4 };
    let y_elem = if k.ks > 1 {
        4 * k.ks
    } else if k.y_bf16 {
        2
    } else {
        4
    };
    let mut reads = vec![k.form.bytes(k.n * k.k) as f64, (x_elem * k.m * k.k) as f64];
    if k.ks == 1 {
        push_epi_reads(&mut reads, k.mode, k.o_bf16, k.m, k.n);
    }
    let mut load = Load {
        threads: groups * 512,
        group: 512,
        trips: (k.k / 32) as f64 / k.ks as f64,
        reads,
        written: (y_elem * k.m * k.n) as f64,
        flight: 1024.0,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    load.trip.held = 104.0;
    load.trip.bf16_flops = (2 * 128 * 256 * 32 / 512) as f64;
    load.trip.loads = if k.x_bf16 { 3.0 } else { 4.0 };
    load.trip.width = 16.0;
    Some(load)
}

fn pick_site(tree: &Tree, mat: T) -> Option<PrefillSite> {
    let MatmulBase {
        x,
        w,
        m,
        n,
        k,
        x_bf16,
        form,
        ..
    } = check_mm_base(tree, mat, true)?.ok()?;
    if form.name() != "bf16" {
        return None;
    }
    let ks = pick_sk(m, n, k);
    check_bounds(m, n, k, ks)?;
    Some(PrefillSite {
        x,
        w,
        m,
        n,
        k,
        ks,
        x_bf16,
        form,
    })
}

fn propose_bf16_n256(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (site, epi) = match_cuda_site(tree, at, pick_site)?;
    if epilogue::code(epi.mode) == EPI_ROW_SCALE_ADD {
        return None;
    }
    if site.ks > 1 {
        let mm = CudaBf16N256 {
            m: site.m,
            n: site.n,
            k: site.k,
            ks: site.ks,
            mode: 0,
            x_bf16: site.x_bf16,
            y_bf16: false,
            o_bf16: false,
            form: site.form,
        };
        return Some(vec![
            Draft::new(
                mm,
                [Read::Node(site.x), Read::Node(site.w)],
                site.ks * site.m * site.n,
            ),
            split_red_draft(false, site.m, site.n, site.ks, &epi, 0),
        ]);
    }
    let kernel = CudaBf16N256 {
        m: site.m,
        n: site.n,
        k: site.k,
        ks: 1,
        mode: epi.mode,
        x_bf16: site.x_bf16,
        y_bf16: epi.y_bf16,
        o_bf16: epi.o_bf16,
        form: site.form,
    };
    let reads = [site.x, site.w]
        .into_iter()
        .chain(epi.other)
        .chain(epi.bias2);
    Some(vec![Draft::new(kernel, reads, site.m * site.n)])
}

cuda_rule!("cuda_mm_bf16_n256", propose_bf16_n256);
