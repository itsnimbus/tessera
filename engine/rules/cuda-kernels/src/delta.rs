//! Native CUDA Gated DeltaNet ragged recurrence and WY rule.

use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::Order;
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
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
const WY128_SMEM: usize = 37_664;
const WY128_BF16_SMEM: usize = 42_784;

tessera_lower::knob_table! {
    kernel "cuda_delta_rows";
    dec_max_rows = DEC_MAX_ROWS, knob 0..=16;
    wy_min_rows = WY_MIN_ROWS, knob 17..=65536;
}

mod base {
    use super::{Draft, T, Tree, propose_exact};

    tessera_lower::kernel_base! {
        abstract {}
        concrete {
            cdl_threads: CDL_THREADS = 128;
            cdl_dec_groups: CDL_DEC_GROUPS = 2;
            cdl_c128_groups: CDL_C128_GROUPS = 3;
            cdl_c64_groups: CDL_C64_GROUPS = 4;
            dwy_threads: DWY_THREADS = 256;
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
        propose_exact(tree, at, port).map(Ok)
    }
}

tessera_lower::kernel_module! {
    file = "delta.cu",
    base = base,
    rule = "cuda_delta",
}

fn form_bf16(form: &dyn Stored) -> Option<bool> {
    match form.name() {
        n if n == F32_FORM.name() => Some(false),
        n if n == BF16_FORM.name() => Some(true),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DeltaMode {
    Dec128,
    Chunk128,
    Chunk64,
    Wy128,
    Wy128Bf16,
}

impl DeltaMode {
    fn entry(self, flags: u8) -> &'static str {
        match (self, flags != 0) {
            (Self::Dec128, false) => "cuda_delta_dec128",
            (Self::Dec128, true) => "cuda_delta_dec128_bf16",
            (Self::Chunk128, false) => "cuda_delta_128",
            (Self::Chunk128, true) => "cuda_delta_128_bf16",
            (Self::Chunk64, false) => "cuda_delta_64",
            (Self::Chunk64, true) => "cuda_delta_64_bf16",
            (Self::Wy128, _) => "cuda_delta_wy128_reg32",
            (Self::Wy128Bf16, _) => "cuda_delta_wy128_bf16",
        }
    }

    fn guess(self) -> f64 {
        match self {
            Self::Wy128 | Self::Wy128Bf16 => GUESS * 0.125,
            _ => GUESS * 0.25,
        }
    }

    fn group(self) -> [usize; 2] {
        match self {
            Self::Dec128 => [128, 64],
            Self::Chunk128 | Self::Chunk64 => [128, 32],
            Self::Wy128 | Self::Wy128Bf16 => [256, 128],
        }
    }

    fn needs(self) -> Needs {
        match self {
            Self::Dec128 => needs(Backend::Cuda, DEC128_SMEM, 128),
            Self::Chunk128 => needs(Backend::Cuda, CHUNK128_SMEM, 128),
            Self::Chunk64 => needs(Backend::Cuda, CHUNK64_SMEM, 128),
            Self::Wy128 => Needs {
                bf16_tile: true,
                ..needs(Backend::Cuda, WY128_SMEM, 256)
            },
            Self::Wy128Bf16 => Needs {
                bf16_tile: true,
                ..needs(Backend::Cuda, WY128_BF16_SMEM, 256)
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
    emits = delta_emits,
    needs = self.mode.needs(),
    order = Order::PerConfig,
    source = PORT.source(self.tune, self.mode.entry(self.flags)),
    launches = delta_launches,
    commit = delta_commit,
    no_spare,
)]
struct CudaDelta {
    site: sites::Delta,
    keeping: Keeping,
    mode: DeltaMode,
    /// Per-tensor BF16 bitmask: bit0=q, bit1=k, bit2=v, bit3=decay, bit4=rate, bit5=out.
    flags: u8,
    tune: base::Tune,
}

impl CudaDelta {
    fn bf16(&self, bit: u8) -> bool {
        (self.flags & (1u8 << bit)) != 0
    }
}

fn delta_accepts(k: &CudaDelta, input: usize, form: &dyn Stored) -> bool {
    match input {
        0..=4 => form_bf16(form) == Some(k.bf16(input as u8)),
        5 | 6 => !form.narrow(),
        7 => form.name() == F32_FORM.name(),
        _ => false,
    }
}

fn delta_emits(k: &CudaDelta, form: &dyn Stored) -> bool {
    form_bf16(form) == Some(k.bf16(5))
}

fn delta_launches(k: &CudaDelta, step: &Step) -> Vec<Launch> {
    let site = &k.site;
    let [threads, cols] = k.mode.group();
    let rows = k.keeping.rows(site.rows);
    let store = usize::from(k.keeping != Keeping::Peeks) | (usize::from(k.flags) << 8);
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

fn match_delta(tree: &Tree, at: T) -> Option<(sites::Delta, Vec<Read>, u8)> {
    let site: sites::Delta = tree.site(at)?;
    if site.vector_decay || site.width == 0 || !site.width.is_multiple_of(8) || site.kv_heads == 0 {
        return None;
    }
    let (idx, [slots, positions]) = site.state?;
    let out_bf16 = form_bf16(tree.node(at).form)?;
    let mut flags = u8::from(out_bf16) << 5;
    for (i, r) in site.reads.into_iter().enumerate() {
        let bf16 = form_bf16(tree.node(r).form)?;
        flags |= u8::from(bf16) << i;
    }
    let mut reads: Vec<Read> = site.reads.into_iter().map(Read::Node).collect();
    reads.extend([Read::Node(slots), Read::Node(positions), Read::Kept(idx)]);
    Some((site, reads, flags))
}

fn propose_exact(tree: &Tree, at: T, port: &'static base::Port) -> Option<Vec<Draft>> {
    let (site, reads, flags) = match_delta(tree, at)?;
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
        flags,
        tune: port.tune(&tree.knobs, &target),
    };
    Some(vec![Draft::new(kernel, reads, site.out())])
}

fn propose_wy(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if tree.compute_at(at) != Compute::Bf16 {
        return None;
    }
    let (site, reads, flags) = match_delta(tree, at)?;
    let target = Target {
        rows: site.rows.most() as u64,
        chip: &tree.chip,
    };
    let wy_min = Tune::at(&tree.knobs, target).wy_min_rows();
    if site.key_width != 128 || !site.width.is_multiple_of(128) || site.rows.most() < wy_min {
        return None;
    }
    let mode = if (flags & 0b00_0111) == 0b00_0111 {
        DeltaMode::Wy128Bf16
    } else {
        DeltaMode::Wy128
    };
    let kernel = CudaDelta {
        site,
        keeping: tree.keeping(),
        mode,
        flags,
        tune: PORT.tune(&tree.knobs, &target),
    };
    Some(vec![Draft::new(kernel, reads, site.out())])
}

cuda_rule!("cuda_delta_wy", propose_wy);
