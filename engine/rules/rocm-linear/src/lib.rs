//! RDNA 3/3.5 ROCm linear matmul, trellis MMA, and MoE rules.

mod conv;
mod delta;
#[cfg(test)]
mod epi_test;
mod gemv;
mod listed;
mod mm;
mod moe;
mod moe_glu;
#[cfg(test)]
mod moe_test;
#[cfg(test)]
mod rocm_test;
#[cfg(test)]
mod scan_test;
#[cfg(test)]
mod softcap_test;
mod trellis;

use tessera_device::cuda_prefixed;
use tessera_graph::DimName;
use tessera_lower::form::Load as Stored;
use tessera_lower::module::Target;
use tessera_lower::{Source, Tree};

pub(crate) fn plan_target<'a>(tree: &'a Tree<'_>, fallback_rows: usize) -> Target<'a> {
    Target {
        rows: tree.size(DimName::Rows).unwrap_or(fallback_rows as u64),
        chip: &tree.chip,
    }
}

pub(crate) fn rocm_source(
    base: &'static str,
    define: &str,
    min_blocks: Option<usize>,
    entry: &'static str,
) -> Source {
    Source::rocm(cuda_prefixed(base, min_blocks.map(|v| (define, v))), entry)
}

pub(crate) fn reduce_accepts<K>(_: &K, input: usize, form: &dyn Stored) -> bool {
    form.name() == if input == 1 { "u32" } else { "f32" }
}
