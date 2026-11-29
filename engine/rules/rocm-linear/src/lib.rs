//! RDNA 3/3.5 ROCm linear matmul, trellis MMA, and MoE rules.

mod rocm_conv;
mod rocm_delta;
mod rocm_mm;
mod rocm_moe;
mod rocm_moe_glu;
#[cfg(test)]
mod rocm_test;
mod rocm_trellis;

pub use rocm_conv::rocm_conv_source;
pub use rocm_delta::rocm_delta_source;
