//! CUDA kernel files and their rules.

mod attn_res;
#[cfg(test)]
mod bounds_test;
mod delta;
mod dflash_bridge;
mod gate_down;
mod gate_mm;
mod hc_mix;
mod hc_post;
mod kfly_meld;
mod kit;
mod mhc;
mod mm_bf16_narrow;
mod norm_gate;
mod route;
mod shared_mlp;
mod topk;

use tessera_device::module_text as kernel_text;
