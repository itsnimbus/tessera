//! Blackwell high-occupancy MXFP8 prefill prep and matmul rules.

use crate::{PrefillSite, mm_prefill_launches, pick_split_k, split_red_draft};
use tessera_device::epilogue::{self, EPI_ROW_SCALE_ADD};
use tessera_device::{Backend, cuda_rule, io_defs, needs};
use tessera_graph::Order;
use tessera_linear::io::{epi_accepts, push_epi_reads, x_accepts};
use tessera_linear::{Epi, MatmulBase, check_mm_base_with, match_mm_site};
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Draft, Kernel, Launch, Load, Needs, Read, Shape, Step, T, Tree, load_key,
};

const SRC: &str = include_str!("mxfp8_prefill.cu");
const SMEM_256: usize = 81_920;
const SMEM_128: usize = 37_376;
const MIN_ROWS_256: usize = 256;
const MIN_ROWS_128: usize = 128;
const MIN_GROUPS_256: usize = 48;
const MIN_GROUPS_128: usize = 48;
const TARGET_SK_GROUPS: usize = 96;

pub(crate) const MAX_M: usize = (u32::MAX as usize) - 256;
pub(crate) const MAX_N: usize = (u32::MAX as usize) - 128;
pub(crate) const MAX_K: usize = (u32::MAX as usize) - 256;

tessera_device::device_module!(
    pub(crate) mxfp8_prefill_source,
    pub(crate) mxfp8_prefill_source_with = Cuda(
        "mxfp8_prefill.kernel",
        SRC,
        &[("prefill_util.cuh", include_str!("prefill_util.cuh"))]
    )
);

fn pre_len(m: usize, k: usize) -> usize {
    (m * k / 128) * 33
}

fn prep_blocks(m: usize, k: usize) -> usize {
    (m * (k / 32)).div_ceil(128)
}

pub(crate) fn pick_sk(m: usize, n: usize, k: usize) -> usize {
    let base = m.div_ceil(128) * n.div_ceil(128);
    pick_split_k(base, MIN_GROUPS_128, TARGET_SK_GROUPS, k / 128, 4, 8, m, n)
}

pub(crate) fn check_bounds(m: usize, n: usize, k: usize, ks: usize) -> Option<()> {
    if m < MIN_ROWS_128
        || n < 128
        || k == 0
        || ks == 0
        || m > MAX_M
        || n > MAX_N
        || k > MAX_K
        || !n.is_multiple_of(16)
        || !k.is_multiple_of(256)
    {
        return None;
    }
    u32::try_from(m).ok()?;
    u32::try_from(n).ok()?;
    u32::try_from(k).ok()?;
    u32::try_from(ks).ok()?;
    let nblk = k / 32;
    let row_bytes = nblk.checked_mul(33)?;
    n.checked_mul(row_bytes)?;
    let x_elems = m.checked_mul(k)?;
    x_elems.checked_mul(4)?;
    (x_elems / 128).checked_mul(33)?.checked_mul(4)?;
    let out_elems = m.checked_mul(n)?;
    out_elems.checked_mul(ks)?.checked_mul(4)?;
    u32::try_from(m.checked_mul(nblk)?.div_ceil(128)).ok()?;
    u32::try_from(n.div_ceil(128).checked_mul(ks)?).ok()?;
    u32::try_from((out_elems / 4).div_ceil(256)).ok()?;
    Some(())
}

/// Streaming MXFP8 activation quantizer (evict-first X loads, L2-cached xq/xs).
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_mm_mxfp8_prep",
    sizes = [self.m, self.k],
    work = self.m * self.k,
    accepts = prep_accepts,
    emits = f32_only,
    needs = Needs {
        mxfp8_tile: true,
        ..needs(Backend::Cuda, 0, 256)
    },
    order = Order::PerConfig,
    source = mxfp8_prefill_source_with(
        "cuda_mxfp8_prep",
        io_defs(None, self.x_bf16, false, false),
    ),
    launches = prep_launches,
    shape = Shape::grid((prep_blocks(self.m, self.k), 1), 256),
    load = prep_load,
    load_key = load_key((self.m, self.k, self.x_bf16)),
    shared,
    unproven,
)]
struct CudaMxfp8Prep {
    m: usize,
    k: usize,
    x_bf16: bool,
}

fn prep_accepts(p: &CudaMxfp8Prep, _: usize, form: &dyn Stored) -> bool {
    x_accepts(p.x_bf16, form)
}

fn f32_only<K>(_: &K, form: &dyn Stored) -> bool {
    form.name() == "f32"
}

fn prep_launches(p: &CudaMxfp8Prep, step: &Step) -> Vec<Launch> {
    vec![Launch {
        args: vec![step.read(0), step.out(), Arg::count(p.m), Arg::count(p.k)],
        shape: p.shape().expect("a grid"),
    }]
}

fn prep_load(p: &CudaMxfp8Prep, _: usize) -> Option<Load> {
    let groups = prep_blocks(p.m, p.k);
    let x_elem = if p.x_bf16 { 2 } else { 4 };
    let mut load = Load {
        threads: groups * 256,
        group: 256,
        trips: 1.0,
        reads: vec![(x_elem * p.m * p.k) as f64],
        written: (4 * pre_len(p.m, p.k)) as f64,
        flight: 512.0,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    Some(load)
}

/// Blackwell MXFP8 prefill matmul (256x128 3-stage or 128x128 occ=2).
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.big { "cuda_mm_mxfp8_256x128" } else if self.ks > 1 { "cuda_mm_mxfp8_128_sk" } else { "cuda_mm_mxfp8_128" },
    sizes = [self.m, self.n, self.k],
    work = self.m * self.n * self.k,
    accepts = mm_accepts,
    emits = mm_emits,
    needs = mm_needs(self),
    order = Order::PerConfig,
    source = mxfp8_prefill_source_with(mm_entry(self), io_defs(None, false, self.y_bf16, self.o_bf16)),
    launches = mm_launches,
    shape = mm_shape(self),
    load = mm_load,
    load_key = load_key((self.big, self.m, self.n, self.k, self.ks, self.mode, [self.y_bf16, self.o_bf16], self.form.name())),
    unproven,
)]
struct CudaMxfp8Mm {
    big: bool,
    m: usize,
    n: usize,
    k: usize,
    ks: usize,
    mode: u32,
    y_bf16: bool,
    o_bf16: bool,
    form: &'static dyn Stored,
}

fn mm_entry(k: &CudaMxfp8Mm) -> &'static str {
    if k.big {
        if k.mode == 0 {
            "cuda_mxfp8_256x128_plain"
        } else {
            "cuda_mxfp8_256x128_epi"
        }
    } else if k.ks > 1 {
        "cuda_mxfp8_128_sk"
    } else if k.mode == 0 {
        "cuda_mxfp8_128_plain"
    } else {
        "cuda_mxfp8_128_epi"
    }
}

fn mm_needs(k: &CudaMxfp8Mm) -> Needs {
    if k.big {
        Needs {
            mxfp8_tile: true,
            dynamic_shared: SMEM_256,
            ..needs(Backend::Cuda, 0, 512)
        }
    } else {
        Needs {
            mxfp8_tile: true,
            ..needs(Backend::Cuda, SMEM_128, 256)
        }
    }
}

fn mm_shape(k: &CudaMxfp8Mm) -> Shape {
    if k.big {
        Shape::grid((k.n.div_ceil(128), k.m.div_ceil(256)), 512)
    } else {
        Shape::grid((k.n.div_ceil(128) * k.ks, k.m.div_ceil(128)), 256)
    }
}

fn mm_accepts(k: &CudaMxfp8Mm, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == "f32",
        1 => form.name() == k.form.name(),
        _ => epi_accepts(k.mode, input, 2, k.o_bf16, form),
    }
}

fn mm_emits(k: &CudaMxfp8Mm, form: &dyn Stored) -> bool {
    x_accepts(k.y_bf16, form)
}

fn mm_launches(k: &CudaMxfp8Mm, step: &Step) -> Vec<Launch> {
    let shape = k.shape().expect("a grid");
    mm_prefill_launches(step, shape, k.m, k.n, k.k, k.ks, k.mode, false)
}

fn mm_load(k: &CudaMxfp8Mm, _: usize) -> Option<Load> {
    let (bm, group, shared, tile_bytes) = if k.big {
        (256, 512, 0.0, 25_344.0)
    } else {
        (128, 256, 12.0, 16_896.0)
    };
    let groups = k.n.div_ceil(128) * k.ks * k.m.div_ceil(bm);
    let y_elem = if k.ks > 1 {
        4 * k.ks
    } else if k.y_bf16 {
        2
    } else {
        4
    };
    let w_mult = if !k.big && k.ks == 1 && k.m >= MIN_ROWS_256 && k.n >= 256 {
        2
    } else {
        1
    };
    let mut reads = vec![
        (w_mult * k.form.bytes(k.n * k.k)) as f64,
        (4 * pre_len(k.m, k.k)) as f64,
    ];
    if k.ks == 1 {
        push_epi_reads(&mut reads, k.mode, k.o_bf16, k.m, k.n);
    }
    let mut load = Load {
        threads: groups * group,
        group,
        trips: (k.k / 64) as f64 / k.ks as f64,
        reads,
        written: (y_elem * k.m * k.n) as f64,
        flight: 1024.0,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    load.trip.held = 112.0;
    load.trip.shared = shared;
    load.trip.fp8_flops = (2 * bm * 128 * 64 / group) as f64;
    load.trip.loads = tile_bytes / (group as f64 * 16.0);
    load.trip.width = 16.0;
    Some(load)
}

fn pick_site(tree: &Tree, mat: T, min_rows: usize, min_n: usize, ks: usize) -> Option<PrefillSite> {
    let MatmulBase {
        x,
        w,
        m,
        n,
        k,
        x_bf16,
        x_mx8,
        form,
    } = check_mm_base_with(tree, mat, true, false)?.ok()?;
    if x_mx8 || form.name() != "mxfp8" || m < min_rows || n < min_n {
        return None;
    }
    let ks = if ks == 0 { pick_sk(m, n, k) } else { ks };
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

fn epi_supported(epi: &Epi) -> bool {
    !epi.y_mx8 && !epi.o_mx8 && epilogue::code(epi.mode) != EPI_ROW_SCALE_ADD
}

fn prep_draft(site: &PrefillSite) -> Draft {
    let prep = CudaMxfp8Prep {
        m: site.m,
        k: site.k,
        x_bf16: site.x_bf16,
    };
    Draft::new(prep, [Read::Node(site.x)], pre_len(site.m, site.k))
}

fn direct_draft(site: &PrefillSite, epi: &Epi, big: bool) -> Vec<Draft> {
    let mm = CudaMxfp8Mm {
        big,
        m: site.m,
        n: site.n,
        k: site.k,
        ks: 1,
        mode: epi.mode,
        y_bf16: epi.y_bf16,
        o_bf16: epi.o_bf16,
        form: site.form,
    };
    let reads = [Read::Draft(0), Read::Node(site.w)]
        .into_iter()
        .chain(epi.other.map(Read::Node))
        .chain(epi.bias2.map(Read::Node));
    vec![prep_draft(site), Draft::new(mm, reads, site.m * site.n)]
}

fn propose_256(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (site, epi) = match_mm_site(tree, at, |tr, m| {
        let s = pick_site(tr, m, MIN_ROWS_256, 256, 1)?;
        if s.m.div_ceil(256) * s.n.div_ceil(128) < MIN_GROUPS_256 {
            return None;
        }
        check_bounds(s.m, s.n, s.k, 1)?;
        Some(s)
    })?;
    epi_supported(&epi).then(|| direct_draft(&site, &epi, true))
}

fn propose_128(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (site, epi) = match_mm_site(tree, at, |tr, m| {
        let s = pick_site(tr, m, MIN_ROWS_128, 128, 0)?;
        check_bounds(s.m, s.n, s.k, s.ks)?;
        Some(s)
    })?;
    if !epi_supported(&epi) {
        return None;
    }
    if site.ks > 1 {
        let mm = CudaMxfp8Mm {
            big: false,
            m: site.m,
            n: site.n,
            k: site.k,
            ks: site.ks,
            mode: 0,
            y_bf16: false,
            o_bf16: false,
            form: site.form,
        };
        return Some(vec![
            prep_draft(&site),
            Draft::new(
                mm,
                [Read::Draft(0), Read::Node(site.w)],
                site.ks * site.m * site.n,
            ),
            split_red_draft(true, site.m, site.n, site.ks, &epi, 1),
        ]);
    }
    Some(direct_draft(&site, &epi, false))
}

cuda_rule!("cuda_mm_mxfp8_256x128", propose_256);
cuda_rule!("cuda_mm_mxfp8_128", propose_128);
