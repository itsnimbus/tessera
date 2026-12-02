//! CUDA kernel files and their rules.

mod attn_res;
#[cfg(test)]
mod bounds_test;
mod gate_down;
mod gate_mm;
mod norm_gate;
mod ple_pre;
#[cfg(test)]
mod ple_pre_bounds_test;
mod route;
mod shared_mlp;
mod topk;

use tessera_device::module_text as kernel_text;
