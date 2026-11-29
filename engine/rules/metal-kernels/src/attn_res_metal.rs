//! Fused intra-threadgroup depth attention residual kernels on Metal.

use tessera_graph::Order;
use tessera_kernels::mean::{AttnResSpec, match_attn_res};
use tessera_lower::form::{F32_FORM, Load as Stored};
use tessera_lower::{Backend, Draft, GUESS, Kernel, Launch, Load, Needs, Source, Step, T, Tree};

const METAL_LACKS: &[Backend] = &[Backend::Cuda, Backend::Rocm];
const ATTN_RES_MAX_PREV: usize = 31;
const WIDE: usize = 4;
const THREADS: usize = 288;
const METAL_ATTN_RES: &str = include_str!("attn_res_metal.metal");

/// Fused depth attention residual on Metal.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.0.queries == 3 { "attn_res_metal_n3" } else { "attn_res_metal" },
    sizes = [self.0.outer.most(), self.0.queries, self.0.prev, self.0.width],
    work = self.0.work(),
    guess = GUESS * 0.5,
    order = Order::PerConfig,
    accepts = attn_res_accepts,
    emits = attn_res_emits,
    needs = attn_res_needs(self),
    source = attn_res_source(self),
    launches = attn_res_launches,
    load = attn_res_load,
    load_key = self.0.load_key(),
)]
struct AttnResMetal(AttnResSpec);

fn attn_res_accepts(k: &AttnResMetal, input: usize, form: &dyn Stored) -> bool {
    k.0.accepts(input, form)
}

fn attn_res_emits(_: &AttnResMetal, form: &dyn Stored) -> bool {
    form.name() == F32_FORM.name()
}

fn attn_res_needs(k: &AttnResMetal) -> Needs {
    Needs {
        lanes: 32,
        group_bytes: if k.0.queries == 3 { 3492 } else { 1188 },
        group_threads: THREADS,
        compiler: true,
        msl_bfloat: true,
        lacks: METAL_LACKS,
        ..Needs::default()
    }
}

fn attn_res_source(k: &AttnResMetal) -> Source {
    Source::metal(
        METAL_ATTN_RES,
        if k.0.queries == 3 {
            "attn_res_metal_n3"
        } else {
            "attn_res_metal_n1"
        },
    )
}

fn attn_res_launches(k: &AttnResMetal, step: &Step) -> Vec<Launch> {
    k.0.launches(step, THREADS)
}

fn attn_res_load(k: &AttnResMetal, _: usize) -> Option<Load> {
    k.0.load(THREADS, if k.0.queries == 3 { 3492.0 } else { 1188.0 })
}

/// Proposes fused depth attention residual drafts on Metal.
fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    Some(match_attn_res(tree, at, ATTN_RES_MAX_PREV, WIDE)?.drafts(AttnResMetal))
}

tessera_lower::rule!("attn_res_metal", propose);
