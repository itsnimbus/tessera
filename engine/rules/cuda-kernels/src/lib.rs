//! CUDA kernel files and their rules.

mod attn_prep;
mod attn_res;
mod gate_down;
mod gate_mm;
mod route;
mod topk;

use tessera_device::module_text as kernel_text;
