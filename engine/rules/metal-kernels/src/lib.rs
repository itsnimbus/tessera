//! Metal argmax, attention residual, batched matmul, convolution and rope kernels.

mod argmax;
mod attn_res;
mod batched;
mod neighbours;
mod rope;

use tessera_lower::module::included_text as kernel_text;
