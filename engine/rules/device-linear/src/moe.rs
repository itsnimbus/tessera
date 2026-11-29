//! CUDA and ROCm picked trellis matmul for MoE experts.

use crate::{CUDA_LACKS, cuda_rule, io_defs, rocm_needs, rocm_rule, trellis_source_with};
use std::sync::OnceLock;
use tessera_device::{Backend, flatten_for};
use tessera_graph::Order;
use tessera_lower::sites::Coded;
use tessera_lower::{Draft, Kernel, Launch, Load, Needs, Shape, Source, Step, T, Tree};
use tessera_mem::trellis::{parse_form, parse_mix_form};

const BLOCK: usize = 128;
const THREADS: usize = 256;
const SMEM: usize = 4096 * 4;
const ROCM_SMEM: usize = 10 * 1024;
const ROCM_MOE: &str = include_str!("rocm_moe.cu");

pub(crate) fn rocm_moe_source() -> &'static str {
    static ROCM: OnceLock<&'static str> = OnceLock::new();
    ROCM.get_or_init(|| flatten_for(Backend::Rocm, "rocm_moe.kernel", ROCM_MOE))
}

tessera_lower::knob!("picked_trellis", "chunk", 1, 4);
tessera_lower::knob!("picked_trellis", "min_blocks", 1, 16);
tessera_lower::knob!("picked_trellis", "gen_min_blocks", 1, 16);

fn picked_name(rocm: bool, turned: bool) -> &'static str {
    match (rocm, turned) {
        (true, true) => "rocm_picked_trellis_t",
        (true, false) => "rocm_picked_trellis",
        (false, true) => "picked_trellis_t",
        (false, false) => "picked_trellis",
    }
}

fn rocm_entry(k: &PickedTrellis) -> &'static str {
    if k.site.turned && k.book == 2 {
        "rocm_pick_pmcgx_t"
    } else {
        "rocm_pick_gen"
    }
}

fn entry_name(k: &PickedTrellis) -> &'static str {
    if k.site.turned && k.bits == 3 && k.book == 2 {
        "ptr_k3_pmcgx_t"
    } else {
        "ptr_gen"
    }
}

fn picked_source(k: &PickedTrellis) -> Source {
    let entry = entry_name(k);
    let mut defs = Vec::new();
    if let Some(c) = k.chunk {
        defs.push(("PTR_CHUNK", c as usize));
    }
    if entry == "ptr_k3_pmcgx_t" {
        if let Some(mb) = k.min_blocks {
            defs.push(("PTR_K3_MIN_BLOCKS", mb as usize));
        }
    } else if let Some(mb) = k.gen_min_blocks {
        defs.push(("PTR_GEN_MIN_BLOCKS", mb as usize));
    }
    let s = &k.site;
    trellis_source_with(entry, io_defs(defs, s.x_bf16, s.y_bf16, s.o_bf16))
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.site.form.suffixed(picked_name(self.rocm, self.site.turned)),
    sizes = [self.site.rows, self.site.n, self.site.k],
    work = self.site.rows * self.site.n * self.site.k,
    accepts = self.site.accepts(input, form),
    emits = self.site.emits(form),
    needs = if self.rocm { rocm_needs(ROCM_SMEM, THREADS, false) } else { needs() },
    order = Order::PerConfig,
    source = if self.rocm {
        Source::rocm(rocm_moe_source(), rocm_entry(self))
    } else {
        picked_source(self)
    },
    launches = launches,
    load = load,
    load_key = tessera_lower::load_key((
        self.site.rows,
        self.site.n,
        self.site.k,
        self.site.repeat,
        self.site.turned,
        self.site.post,
        self.site.form.name(),
        (self.site.x_bf16, self.site.y_bf16, self.site.o_bf16, self.rocm),
    )),
    unproven,
)]
struct PickedTrellis {
    site: Coded,
    bits: u32,
    book: u32,
    rocm: bool,
    chunk: Option<u32>,
    min_blocks: Option<u32>,
    gen_min_blocks: Option<u32>,
}

fn needs() -> Needs {
    Needs {
        lanes: 32,
        group_bytes: SMEM,
        group_threads: THREADS,
        compiler: true,
        bf16_tile: true,
        lacks: CUDA_LACKS,
        ..Needs::default()
    }
}

fn load(k: &PickedTrellis, _: usize) -> Option<Load> {
    Some(k.site.load(BLOCK, THREADS))
}

fn launches(k: &PickedTrellis, step: &Step) -> Vec<Launch> {
    let shape = Shape::Grid {
        across: k.site.n / BLOCK,
        down: k.site.rows,
        threads: THREADS,
    };
    let args = k.site.args(step, k.bits, k.book);
    vec![Launch { args, shape }]
}

/// Matches rotated or plain picked trellis MoE matmuls.
fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (site, reads) = Coded::find(tree, at, BLOCK)?;
    let (bits, book) = parse_form(site.form.name())?;
    let kernel = PickedTrellis {
        site,
        bits,
        book,
        rocm: false,
        chunk: tree.knobs.get("picked_trellis", "chunk").map(|v| v as u32),
        min_blocks: tree
            .knobs
            .get("picked_trellis", "min_blocks")
            .map(|v| v as u32),
        gen_min_blocks: tree
            .knobs
            .get("picked_trellis", "gen_min_blocks")
            .map(|v| v as u32),
    };
    Some(vec![Draft::new(kernel, reads, site.rows * site.n)])
}

/// Matches rotated or plain picked trellis matmuls on ROCm.
fn propose_rocm(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (site, reads) = Coded::find(tree, at, BLOCK)?;
    if site.any_bf16() {
        return None;
    }
    let name = site.form.name();
    let (bits, book) = parse_form(name).or_else(|| parse_mix_form(name).map(|b| (0, b)))?;
    let kernel = PickedTrellis {
        site,
        bits,
        book,
        rocm: true,
        chunk: None,
        min_blocks: None,
        gen_min_blocks: None,
    };
    Some(vec![Draft::new(kernel, reads, site.rows * site.n)])
}

cuda_rule!("picked_trellis", propose);
rocm_rule!("rocm_picked_trellis", propose_rocm);
