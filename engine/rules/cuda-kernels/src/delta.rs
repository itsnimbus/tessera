//! Native CUDA Gated DeltaNet ragged recurrence and WY rule.

use tessera_device::{Backend, cuda_rule, f32_only, needs};
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Compute, Draft, GUESS, Keeping, Kernel, KernelRef, Launch, Needs, Read, Shape, Step, T,
    Tree, sites,
};

const DEC_MAX_ROWS: usize = 16;
const WY_MIN_ROWS: usize = 17;
const DEC128_SMEM: usize = 16_672;
const CHUNK128_SMEM: usize = 8_352;
const CHUNK64_SMEM: usize = 4_256;
const WY128_SMEM: usize = 99_872;

tessera_lower::knob_table! {
    kernel "cuda_delta_rows";
    dec_max_rows = DEC_MAX_ROWS, knob 0..=16;
    wy_min_rows = WY_MIN_ROWS, knob 17..=65536;
}

mod base {
    use super::{Draft, T, Tree, propose_f32};

    tessera_lower::kernel_base! {
        abstract {}
        concrete {
            cdl_threads: CDL_THREADS = 128;
            cdl_dec_groups: CDL_DEC_GROUPS = 2;
            cdl_c128_groups: CDL_C128_GROUPS = 3;
            cdl_c64_groups: CDL_C64_GROUPS = 4;
            dwy_threads: DWY_THREADS = 512;
            dwy_groups: DWY_GROUPS = 1;
        }
    }

    const fn required(_: &Port) -> &'static [&'static str] {
        &[
            "cdl_threads",
            "cdl_dec_groups",
            "cdl_c128_groups",
            "cdl_c64_groups",
            "dwy_threads",
            "dwy_groups",
        ]
    }

    pub fn check(tree: &Tree, at: T, port: &'static Port) -> Option<Result<Vec<Draft>, String>> {
        propose_f32(tree, at, port).map(Ok)
    }
}

tessera_lower::kernel_module! {
    file = "delta.cu",
    base = base,
    rule = "cuda_delta",
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DeltaMode {
    Dec128,
    Chunk128,
    Chunk64,
    Wy128,
}

impl DeltaMode {
    fn entry(self) -> &'static str {
        match self {
            Self::Dec128 => "cuda_delta_dec128",
            Self::Chunk128 => "cuda_delta_128",
            Self::Chunk64 => "cuda_delta_64",
            Self::Wy128 => "cuda_delta_wy128",
        }
    }

    fn guess(self) -> f64 {
        match self {
            Self::Wy128 => GUESS * 0.125,
            _ => GUESS * 0.25,
        }
    }

    fn group(self) -> [usize; 2] {
        match self {
            Self::Dec128 => [128, 64],
            Self::Chunk128 | Self::Chunk64 => [128, 32],
            Self::Wy128 => [512, 128],
        }
    }

    fn needs(self) -> Needs {
        match self {
            Self::Dec128 => needs(Backend::Cuda, DEC128_SMEM, 128),
            Self::Chunk128 => needs(Backend::Cuda, CHUNK128_SMEM, 128),
            Self::Chunk64 => needs(Backend::Cuda, CHUNK64_SMEM, 128),
            Self::Wy128 => Needs {
                dynamic_shared: WY128_SMEM,
                bf16_tile: true,
                ..needs(Backend::Cuda, 0, 512)
            },
        }
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_delta_rows",
    sizes = [self.site.seqs, self.site.rows.most(), self.site.heads, self.site.width],
    work = self.site.out() * self.site.key_width * 4,
    guess = self.mode.guess(),
    accepts = delta_accepts,
    emits = f32_only,
    needs = self.mode.needs(),
    order = Order::PerConfig,
    source = PORT.source(self.tune, self.mode.entry()),
    launches = delta_launches,
    commit = delta_commit,
    no_spare,
)]
struct CudaDelta {
    site: sites::Delta,
    keeping: Keeping,
    mode: DeltaMode,
    tune: base::Tune,
}

fn delta_accepts(_: &CudaDelta, input: usize, form: &dyn Stored) -> bool {
    match input {
        5 | 6 => !form.narrow(),
        _ => form.name() == "f32",
    }
}

fn delta_launches(k: &CudaDelta, step: &Step) -> Vec<Launch> {
    let site = &k.site;
    let [threads, cols] = k.mode.group();
    let rows = k.keeping.rows(site.rows);
    let store = usize::from(k.keeping != Keeping::Peeks);
    let blocks = site.seqs * site.heads * site.width.div_ceil(cols);
    let mut args = Vec::with_capacity(17);
    for idx in 0..8 {
        args.push(step.read(idx));
    }
    args.push(step.out());
    args.push(k.keeping.keep(step));
    args.push(Arg::value(&site.scale));
    for count in [site.seqs, site.heads, site.kv_heads, site.width] {
        args.push(Arg::count(count));
    }
    args.push(Arg::size(rows));
    args.push(Arg::count(store));
    vec![Launch {
        args,
        shape: Shape::Grid {
            across: blocks,
            down: 1,
            threads,
        },
    }]
}

fn delta_commit(k: &CudaDelta) -> Option<KernelRef> {
    k.keeping.twin(|keeping| CudaDelta { keeping, ..*k })
}

fn match_delta(tree: &Tree, at: T) -> Option<(sites::Delta, Vec<Read>)> {
    let site: sites::Delta = tree.site(at)?;
    if site.vector_decay || site.width == 0 || !site.width.is_multiple_of(8) || site.kv_heads == 0 {
        return None;
    }
    let (idx, [slots, positions]) = site.state?;
    if tree.node(at).form.name() != "f32" {
        return None;
    }
    for r in site.reads {
        if tree.node(r).form.name() != "f32" {
            return None;
        }
    }
    let mut reads: Vec<Read> = site.reads.into_iter().map(Read::Node).collect();
    reads.extend([Read::Node(slots), Read::Node(positions), Read::Kept(idx)]);
    Some((site, reads))
}

fn propose_f32(tree: &Tree, at: T, port: &'static base::Port) -> Option<Vec<Draft>> {
    let (site, reads) = match_delta(tree, at)?;
    let target = Target {
        rows: site.rows.most() as u64,
        chip: &tree.chip,
    };
    let dec_max = Tune::at(&tree.knobs, target).dec_max_rows();
    if dec_max > DEC_MAX_ROWS {
        return None;
    }
    let mode = match site.key_width {
        128 if site.rows.most() <= dec_max && site.width.is_multiple_of(16) => DeltaMode::Dec128,
        128 => DeltaMode::Chunk128,
        64 => DeltaMode::Chunk64,
        _ => return None,
    };
    let kernel = CudaDelta {
        site,
        keeping: tree.keeping(),
        mode,
        tune: port.tune(&tree.knobs, &target),
    };
    Some(vec![Draft::new(kernel, reads, site.out())])
}

fn propose_wy(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if tree.compute_at(at) != Compute::Bf16 {
        return None;
    }
    let (site, reads) = match_delta(tree, at)?;
    let target = Target {
        rows: site.rows.most() as u64,
        chip: &tree.chip,
    };
    let wy_min = Tune::at(&tree.knobs, target).wy_min_rows();
    if site.key_width != 128 || !site.width.is_multiple_of(128) || site.rows.most() < wy_min {
        return None;
    }
    let kernel = CudaDelta {
        site,
        keeping: tree.keeping(),
        mode: DeltaMode::Wy128,
        tune: PORT.tune(&tree.knobs, &target),
    };
    Some(vec![Draft::new(kernel, reads, site.out())])
}

cuda_rule!("cuda_delta_wy", propose_wy);
