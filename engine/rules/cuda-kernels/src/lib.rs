//! CUDA kernel files and their rules.

mod attn_res;
#[cfg(test)]
mod bounds_test;
mod gate_down;
mod gate_mm;
mod norm_gate;
mod route;
mod shared_mlp;
mod shared_mlp_batched;
#[cfg(test)]
mod smlb_bounds_test;
mod topk;

use tessera_device::module_text as kernel_text;
