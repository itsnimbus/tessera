//! RDNA 3/3.5 ROCm picked trellis matmul for MoE experts.

use std::sync::OnceLock;
use tessera_device::{Backend, flatten_for, rocm_rule};
use tessera_device_linear::{BLOCK, THREADS, rocm_needs};
use tessera_graph::Order;
use tessera_lower::sites::Coded;
use tessera_lower::{Draft, Kernel, Launch, Load, Shape, Source, Step, T, Tree};
use tessera_mem::trellis::{parse_form, parse_mix_form};

const ROCM_SMEM: usize = 10 * 1024;
const ROCM_MOE: &str = include_str!("rocm_moe.cu");

pub(crate) fn rocm_moe_source() -> &'static str {
    static ROCM: OnceLock<&'static str> = OnceLock::new();
    ROCM.get_or_init(|| flatten_for(Backend::Rocm, "rocm_moe.kernel", ROCM_MOE))
}

fn rocm_entry(k: &RocmPickedTrellis) -> &'static str {
    if k.site.turned && k.book == 2 {
        "rocm_pick_pmcgx_t"
    } else {
        "rocm_pick_gen"
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.site.form.suffixed(if self.site.turned { "rocm_picked_trellis_t" } else { "rocm_picked_trellis" }),
    sizes = [self.site.rows, self.site.n, self.site.k],
    work = self.site.rows * self.site.n * self.site.k,
    accepts = self.site.accepts(input, form),
    emits = self.site.emits(form),
    needs = rocm_needs(ROCM_SMEM, THREADS, false),
    order = Order::PerConfig,
    source = Source::rocm(rocm_moe_source(), rocm_entry(self)),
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
    )),
    unproven,
)]
struct RocmPickedTrellis {
    site: Coded,
    bits: u32,
    book: u32,
}

fn load(k: &RocmPickedTrellis, _: usize) -> Option<Load> {
    Some(k.site.load(BLOCK, THREADS))
}

fn launches(k: &RocmPickedTrellis, step: &Step) -> Vec<Launch> {
    let shape = Shape::Grid {
        across: k.site.n / BLOCK,
        down: k.site.rows,
        threads: THREADS,
    };
    let args = k.site.args(step, k.bits, k.book);
    vec![Launch { args, shape }]
}

/// Matches rotated or plain picked trellis matmuls on ROCm.
fn propose_rocm(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (site, reads) = Coded::find(tree, at, BLOCK)?;
    if site.any_bf16() {
        return None;
    }
    let name = site.form.name();
    let (bits, book) = parse_form(name).or_else(|| parse_mix_form(name).map(|b| (0, b)))?;
    let kernel = RocmPickedTrellis { site, bits, book };
    Some(vec![Draft::new(kernel, reads, site.rows * site.n)])
}

rocm_rule!("rocm_picked_trellis", propose_rocm);
