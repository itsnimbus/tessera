//! Fused MoE router and small-width top-k on CUDA.

tessera_lower::kernel_module! {
    file = "route.cu",
    base = tessera_kernels::route,
    rule = "cuda_route",
    names = ["cuda_moe_route", "cuda_topk_small"],
    entries = [
        "rocm_route_wave",
        "rocm_route_wave_bf16",
        "rocm_route_wave512",
        "rocm_route_wide",
        "rocm_route_wide_bf16",
    ],
}
