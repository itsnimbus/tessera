//! Links every rule crate. Use `use rules as _;`.

use tessera_attention as _;
use tessera_cpu as _;
use tessera_cuda_attention as _;
use tessera_cuda_kernels as _;
use tessera_cuda_linear as _;
use tessera_cuda_rocm_attention as _;
use tessera_cuda_rocm_trellis as _;
use tessera_device_linear as _;
use tessera_kernels as _;
use tessera_linear as _;
use tessera_metal_attention as _;
use tessera_metal_kernels as _;
use tessera_metal_linear as _;
use tessera_rocm_kernels as _;
use tessera_rocm_linear as _;

mod hc;
mod resid_gate;
mod resid_gate_norm;
mod resid_gate_small;
mod rms_gather_mix;

#[cfg(test)]
mod bounds_test;
