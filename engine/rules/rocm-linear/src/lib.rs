//! RDNA 3/3.5 ROCm linear matmul, trellis MMA, and MoE rules.

mod rocm_mm;
mod rocm_moe;
#[cfg(test)]
mod rocm_test;
mod rocm_trellis;
