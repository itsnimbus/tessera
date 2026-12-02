//! Native packed varlen FlashAttention-2 rules for CUDA and ROCm.

use tessera_device::{Backend, cuda_prefixed, cuda_rule, f32_only, needs, rocm_rule};
use tessera_graph::{DimName, Order};
use tessera_lower::form::Load as Stored;
use tessera_lower::module::Target;
use tessera_lower::sites;
use tessera_lower::{Arg, Attn, Draft, Kernel, Launch, Load, Needs, Shape, Source, Step, T, Tree};

tessera_lower::knob_table! {
    kernel "flash_packed_cuda" as CudaTune;
    min_blocks, knob 1..=5, unset;
}

tessera_lower::knob_table! {
    kernel "flash_packed_rocm" as RocmTune;
    waves_per_eu, knob 1..=16, unset;
}

const PACKED_KERNEL: &str = include_str!("packed_gpu.cu");
const FA2_BQ: usize = 64;
const FA2_BK: usize = 64;
const FA2_THREADS: usize = 128;
const FA2_MAX_DIM: usize = 128;

fn packed_hpad(width: usize) -> usize {
    if width <= 16 {
        16
    } else if width <= 64 {
        64
    } else if width <= 80 {
        80
    } else {
        128
    }
}

fn packed_entry(width: usize) -> &'static str {
    match packed_hpad(width) {
        16 => "fa2_packed_d16",
        64 => "fa2_packed_d64",
        80 => "fa2_packed_d80",
        _ => "fa2_packed_d128",
    }
}

tessera_device::device_module!(
    pub packed_cuda_source,
    packed_cuda_source_with = Cuda("packed.kernel", PACKED_KERNEL, crate::LOCAL)
);
tessera_device::device_module!(pub packed_rocm_source = Rocm("packed.kernel", PACKED_KERNEL, crate::LOCAL));

fn packed_source(rocm: bool, entry: &'static str, bound: Option<usize>) -> Source {
    if rocm {
        let defs = bound.map(|v| ("FA2_PACKED_WAVES", v));
        Source::rocm(cuda_prefixed(packed_rocm_source(), defs), entry)
    } else {
        let defs = bound.map(|v| ("FA2_PACKED_MIN_BLOCKS", v));
        packed_cuda_source_with(entry, defs)
    }
}

fn packed_cuda_cap(width: usize, arch: &str) -> usize {
    if width <= 16 {
        let max_threads = if matches!(arch, "sm_80" | "sm_90" | "sm_100") {
            2048
        } else {
            1536
        };
        5.min(max_threads / FA2_THREADS)
    } else {
        1
    }
}

fn packed_bq(width: usize) -> usize {
    match packed_hpad(width) {
        64 | 80 => 256,
        128 => 128,
        _ => FA2_BQ,
    }
}

fn packed_bk(rocm: bool, width: usize) -> usize {
    if rocm && packed_hpad(width) >= 80 {
        32
    } else {
        FA2_BK
    }
}

fn packed_threads(rocm: bool, width: usize) -> usize {
    if rocm {
        match packed_hpad(width) {
            64 | 80 => 512,
            128 => 256,
            _ => FA2_THREADS,
        }
    } else if packed_bq(width) > FA2_BQ {
        256
    } else {
        FA2_THREADS
    }
}

fn packed_smem(rocm: bool, width: usize) -> usize {
    let hpad = packed_hpad(width);
    let bq = packed_bq(width);
    let warps = packed_threads(rocm, width) / 32;
    let bounds = (bq * 2 + warps * 2) * 4;
    if rocm {
        let bk = packed_bk(true, width);
        let bufs = if hpad >= 80 { 2 } else { 1 };
        let kv = bufs * (bk * (hpad + 8) + hpad * bk) * 2;
        kv.max(bounds)
    } else {
        2 * 64 * (hpad + 8) * 2 + bounds
    }
}

/// Native packed varlen FlashAttention-2 kernel.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.rocm { "flash_packed_rocm" } else { "flash_packed_cuda" },
    sizes = self.attn.sizes(),
    work = self.attn.heads * self.attn.queries * self.attn.seen() * self.attn.width,
    accepts = packed_accepts,
    emits = f32_only,
    needs = packed_needs(self),
    order = Order::PerConfig,
    source = packed_source(self.rocm, packed_entry(self.attn.width), self.min_blocks),
    launches = packed_launches,
    load = packed_load,
    unproven,
)]
struct PackedAttend {
    attn: Attn,
    scale: f32,
    rocm: bool,
    min_blocks: Option<usize>,
}

fn packed_accepts(_: &PackedAttend, input: usize, form: &dyn Stored) -> bool {
    if input == 3 {
        form.name() == "u32"
    } else {
        form.name() == "f32"
    }
}

fn packed_needs(k: &PackedAttend) -> Needs {
    Needs {
        tile: k.rocm,
        fp16_tile: !k.rocm,
        ..needs(
            if k.rocm { Backend::Rocm } else { Backend::Cuda },
            packed_smem(k.rocm, k.attn.width),
            packed_threads(k.rocm, k.attn.width),
        )
    }
}

fn packed_load(k: &PackedAttend, len: usize) -> Option<Load> {
    let a = &k.attn;
    let bq = packed_bq(a.width);
    let threads = packed_threads(k.rocm, a.width);
    let blocks = a.queries.div_ceil(bq);
    let groups = blocks * a.heads;
    let seen = a.seen().max(1);
    let q_bytes = (4 * len) as f64;
    let kv_bytes = (4 * seen * a.kv_heads * a.width * blocks) as f64;
    let mut load = Load {
        threads: groups * threads,
        group: threads,
        trips: seen.div_ceil(packed_bk(k.rocm, a.width)) as f64,
        reads: vec![q_bytes, kv_bytes, kv_bytes],
        written: (4 * len) as f64,
        flight: 1024.0,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    Some(load)
}

fn packed_launches(k: &PackedAttend, step: &Step) -> Vec<Launch> {
    let a = &k.attn;
    let bq = packed_bq(a.width);
    let shape = Shape::Grid {
        across: a.heads,
        down: a.queries.div_ceil(bq),
        threads: packed_threads(k.rocm, a.width),
    };
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.read(3),
        step.out(),
        Arg::value(&k.scale),
        Arg::count(a.queries),
        Arg::count(a.heads),
        Arg::count(a.kv_heads),
        Arg::count(a.width),
        Arg::count(usize::from(a.mask.causal())),
    ];
    vec![Launch { args, shape }]
}

fn check_packed(tree: &Tree, at: T, rocm: bool) -> Option<Result<Vec<Draft>, String>> {
    let site: sites::Attend = tree.site(at)?;
    let bounds = site.packed?;
    let a = site.sizes;
    if site.q_form.name() != "f32"
        || a.k_form.name() != "f32"
        || a.v_form.name() != "f32"
        || a.out_form.name() != "f32"
    {
        return Some(Err("packed fa2 requires f32 io".into()));
    }
    if a.width == 0 || a.width > FA2_MAX_DIM || !a.width.is_multiple_of(8) {
        return Some(Err(format!(
            "head width {} (requires 8..={FA2_MAX_DIM}, multiple of 8)",
            a.width
        )));
    }
    if a.queries == 0 || a.kv_heads == 0 || !a.heads.is_multiple_of(a.kv_heads) {
        return Some(Err("packed fa2 requires positive rows and valid gqa".into()));
    }
    let target = Target {
        rows: tree.size(DimName::Rows).unwrap_or(a.queries as u64),
        chip: &tree.chip,
    };
    let min_blocks = if rocm {
        RocmTune::at(&tree.knobs, target).waves_per_eu()
    } else {
        let cap = packed_cuda_cap(a.width, &tree.chip);
        CudaTune::at(&tree.knobs, target)
            .min_blocks()
            .map(|v| v.min(cap))
    };
    let kernel = PackedAttend {
        attn: a,
        scale: site.scale,
        rocm,
        min_blocks,
    };
    Some(Ok(vec![Draft::new(
        kernel,
        [site.q, site.k, site.v, bounds],
        site.out(),
    )]))
}

fn check_cuda(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    check_packed(tree, at, false)
}

fn check_rocm(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    check_packed(tree, at, true)
}

cuda_rule!("flash_packed_cuda", check = check_cuda);
rocm_rule!("flash_packed_rocm", check = check_rocm);
