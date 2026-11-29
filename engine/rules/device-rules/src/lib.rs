//! Device CUDA rules for attention and calibration.

mod attend;
mod attn_res;
pub mod calib;
#[cfg(test)]
mod calib_test;
mod packed;
mod rocm_argmax;
mod rocm_decode;
mod rocm_gate;
mod rocm_lmhead;
mod rocm_route;
mod rocm_sunk;
mod topk;
#[cfg(test)]
mod topk_test;

pub use attn_res::attn_res_rocm_source;
pub use packed::{packed_cuda_source, packed_rocm_source};
pub use rocm_argmax::rocm_argmax_source;
pub use rocm_decode::rocm_decode_source;
pub use rocm_gate::rocm_gate_source;
pub use rocm_lmhead::rocm_lmhead_argmax_source;
pub use rocm_route::rocm_route_source;
pub use rocm_sunk::rocm_sunk_source;

use tessera_device::{Backend, flatten_for};

fn flatten_cuda(name: &str, kernel: &str) -> &'static str {
    flatten_for(Backend::Cuda, name, kernel)
}
