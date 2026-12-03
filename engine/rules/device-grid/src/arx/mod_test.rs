use super::{KERNEL, SELF_COPY, WIRE, pipe_align, send_fit};
use tessera_mem::DType;

#[test]
fn arx_kernel_flattens() {
    let options = tessera_device::Options::plain(tessera_device::Backend::Cuda);
    let text = tessera_device::flatten(
        "arx.cu",
        KERNEL,
        &|name| match name {
            "self_copy.cuh" => Some(SELF_COPY.to_string()),
            "arx_wire.cuh" => Some(WIRE.to_string()),
            _ => None,
        },
        &options,
    )
    .unwrap()
    .text;
    assert!(
        text.contains("copy_self_one")
            && text.contains("copy_self_rows")
            && text.contains("ranges_disjoint")
            && text.contains("tessera_arx_one_norm_fp8")
            && text.contains("tessera_arx_one_bf16io_fp8")
            && text.contains("tessera_arx_one_norm_bf16io_fp8")
            && text.contains("tessera_arx_two_bf16io_fp8")
            && text.contains("tessera_arx_allgather_bf16io")
            && text.contains("ARX_GR_DEF(tessera_arx_rs_fp8")
            && text.contains("ARX_GR_DEF(tessera_arx_rs_bf16io_fp8")
            && text.contains("ARX_GR_DEF(tessera_arx_gr_bf16io_fp8")
            && text.contains("ARX_GR_DEF(tessera_arx_gr1_bf16io_fp8")
            && text.contains("scatter_round")
            && text.contains("SEND_BYTES = 64ull << 20")
            && text.contains("PIECES = 16")
            && text.contains("direct_dst")
    );
    for wire in [DType::F32, DType::Bf16, DType::Fp8] {
        let align = pipe_align(wire);
        let max_part = ((send_fit(wire, 4) / 4) / align) * align;
        assert!(max_part > 0 && max_part.is_multiple_of(align));
        assert!(max_part * 4 <= send_fit(wire, 4));
    }
    let disjoint =
        |a: u64, al: u64, b: u64, bl: u64| (a <= b && al <= b - a) || (b <= a && bl <= a - b);
    // Adjacent ranges and disjoint buffers.
    assert!(disjoint(0x1000, 0x400, 0x1400, 0x400));
    assert!(disjoint(0x1400, 0x400, 0x1000, 0x400));
    // Peer-only overlap: src aliases rank 1 slice inside dst.
    assert!(!disjoint(0x1000, 0x800, 0x1400, 0x400));
    // Partial boundary overlap and near-u64::MAX safety.
    assert!(!disjoint(0x1000, 0x401, 0x1400, 0x400));
    assert!(disjoint(u64::MAX - 0x400, 0x400, 0x1000, 0x400));
    assert!(!disjoint(u64::MAX - 0x400, 0x400, u64::MAX - 0x200, 0x200));
}
