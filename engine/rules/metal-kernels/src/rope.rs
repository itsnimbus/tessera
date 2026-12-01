//! In-place rotary positions on Metal, angles per position.

tessera_lower::kernel_module! {
    file = "rope.metal",
    base = tessera_kernels::rope,
    rule = "rope_metal",
    names = ["rope_metal", "rope_metal_adj"],
    code = tessera_lower::form::metal_code,
    entries = [
        ["rope_mtl_f32_half", "rope_mtl_f32_adj"],
        ["rope_mtl_bf16_half", "rope_mtl_bf16_adj"],
        ["rope_mtl_f16_half", "rope_mtl_f16_adj"],
    ],
}
