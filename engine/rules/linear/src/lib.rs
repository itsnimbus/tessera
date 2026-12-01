//! Generated matmul kernels, registered as lowering rules.

mod dense;
pub mod io;
mod lanes;
mod picked;
mod product;
#[cfg(test)]
mod product_test;
mod site;
mod stacked;
mod thin;
mod tiled;
mod turned;

pub use dense::{Dense, launch_args};
pub use product::{Product, Variant};
pub use site::{
    Epi, MatmulBase, MmDims, check_mm_base, check_mm_base_with, gemv_epilogue, is_io,
    match_cuda_site, match_epi_site, match_mm_site,
};
pub use stacked::blocks;
pub use tiled::{BF16, PARTS, SCHEDULES, Schedule, Tiled};
pub use turned::Turned;

fn shape_knob(tree: &tessera_lower::Tree, rows: usize, rule: &str, key: &str) -> Option<usize> {
    tree.knobs.at(
        rule,
        key,
        &tessera_lower::module::Target {
            rows: rows as u64,
            chip: &tree.chip,
        },
    )
}
