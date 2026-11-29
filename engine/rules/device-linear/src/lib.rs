//! Device-accelerated trellis MMA, streaming decode GEMV, and small-batch matmul rules.

#[cfg(test)]
mod device_test;
mod epi;
mod gemv;
pub(crate) mod mm;
mod stacked;
mod trellis;

pub(crate) use epi::{cuda_needs, io_defs, trip, x_accepts};
pub use epi::{epi_accepts, pick_divisor, push_epi_reads, rocm_needs, weight_x_accepts};
pub use gemv::rocm_gemv_source;
pub use mm::mm_draft;
pub(crate) use tessera_device::{Backend, cuda_rule, f32_only, needs, rocm_rule};
pub use trellis::{PrepCfg, TrellisMma, TrellisReduce, plan_trellis_pre, rocm_dense_pick};

/// Files that kernels here and in ROCm crates include.
pub const LOCAL: &[(&str, &str)] = &[("common.cuh", include_str!("common.cuh"))];
pub const BLOCK: usize = 128;
const WIDE_COLS: usize = 32;
const WIDE_THREADS: usize = 128;
pub const THREADS: usize = 256;
const WARPS: usize = 8;

/// ROCm source of a shared kernel. Prints as a flag.
#[derive(Clone, Copy)]
pub struct RocmSource(pub Option<&'static str>);

impl RocmSource {
    pub fn is_some(self) -> bool {
        self.0.is_some()
    }
}

impl std::fmt::Debug for RocmSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.is_some().fmt(f)
    }
}
