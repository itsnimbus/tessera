//! CUDA and ROCm attention kernels. Linking this crate registers them.

mod conv;
mod decode;
mod fast_delta;
mod packed;
mod qsa_dense;
mod sunk;

pub use decode::{
    RaggedMeta, cuda_decode_source, decode_target, parse_ragged_with, rocm_decode_source, sunk_args,
};
pub use packed::{packed_cuda_source, packed_rocm_source};
pub use qsa_dense::cuda_qsa_dense_source;
pub use sunk::{cuda_sunk_source, qsa_dense_ok, qsa_unique_ids, rocm_sunk_source};

pub const ROCM_FLASH_CUH: &str = include_str!("rocm_flash.cuh");

const LOCAL: &[(&str, &str)] = &[
    ("rocm_flash.cuh", ROCM_FLASH_CUH),
    ("decode.cuh", include_str!("decode.cuh")),
    ("decode_grp.cuh", include_str!("decode_grp.cuh")),
    ("decode_tc.cuh", include_str!("decode_tc.cuh")),
];
