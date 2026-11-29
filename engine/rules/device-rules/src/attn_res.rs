//! Fused intra-workgroup depth attention residual kernels on ROCm.

use std::sync::OnceLock;
use tessera_device::{Backend, ROCM_LACKS, f32_only, flatten_for, rocm_rule};
use tessera_graph::Order;
use tessera_kernels::mean::{AttnResSpec, match_attn_res};
use tessera_lower::form::Load as Stored;
use tessera_lower::{Draft, GUESS, Kernel, Launch, Load, Needs, Source, Step, T, Tree};

const MAX_PREV: usize = 31;
const WIDE: usize = 4;
const THREADS: usize = 288;
const ROCM_ATTN_RES: &str = include_str!("attn_res.cu");

/// Flattened HIP source for the fused ROCm `attn_res` kernels.
pub fn attn_res_rocm_source() -> &'static str {
    static SRC: OnceLock<&'static str> = OnceLock::new();
    SRC.get_or_init(|| flatten_for(Backend::Rocm, "attn_res.kernel", ROCM_ATTN_RES))
}

fn smem_bytes(queries: usize) -> usize {
    if queries == 3 { 3876 } else { 1316 }
}

/// Fused depth attention residual on ROCm wave32.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.spec.queries == 3 { "attn_res_rocm_n3" } else { "attn_res_rocm" },
    sizes = [self.spec.outer.most(), self.spec.queries, self.spec.prev, self.spec.width],
    work = self.spec.work(),
    guess = GUESS * 0.5,
    order = Order::PerConfig,
    accepts = rocm_accepts,
    emits = f32_only,
    needs = rocm_needs(self),
    source = rocm_source(self),
    launches = rocm_launches,
    load = rocm_load,
    load_key = self.spec.load_key(),
)]
struct AttnResRocm {
    spec: AttnResSpec,
}

fn rocm_accepts(k: &AttnResRocm, input: usize, form: &dyn Stored) -> bool {
    k.spec.accepts(input, form)
}

fn rocm_needs(k: &AttnResRocm) -> Needs {
    Needs {
        lanes: 32,
        group_bytes: smem_bytes(k.spec.queries),
        group_threads: THREADS,
        compiler: true,
        lacks: ROCM_LACKS,
        ..Needs::default()
    }
}

fn rocm_source(k: &AttnResRocm) -> Source {
    Source::rocm(
        attn_res_rocm_source(),
        if k.spec.queries == 3 {
            "attn_res_rocm_n3"
        } else {
            "attn_res_rocm_n1"
        },
    )
}

fn rocm_launches(k: &AttnResRocm, step: &Step) -> Vec<Launch> {
    k.spec.launches(step, THREADS)
}

fn rocm_load(k: &AttnResRocm, _: usize) -> Option<Load> {
    k.spec.load(THREADS, smem_bytes(k.spec.queries) as f64)
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    Some(match_attn_res(tree, at, MAX_PREV, WIDE)?.drafts(|spec| AttnResRocm { spec }))
}

rocm_rule!("attn_res_rocm", propose);
