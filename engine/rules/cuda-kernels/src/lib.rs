//! CUDA kernel files and their rules.

mod attn_res;
#[cfg(test)]
mod bounds_test;
mod gate_down;
mod gate_mm;
#[cfg(test)]
mod gdn_bounds_test;
mod gdn_gates;
mod norm_gate;
mod route;
mod shared_mlp;
mod topk;

use tessera_device::module_text as kernel_text;
