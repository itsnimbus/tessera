//! CUDA MXFP8 and linear lowering rules.

#[cfg(test)]
mod bounds_test;
mod gemv_narrow;
mod mxfp8_k32;

use tessera_device::module_text as kernel_text;

tessera_lower::kernel_header!("mxfp8_k32_tc.cuh");
