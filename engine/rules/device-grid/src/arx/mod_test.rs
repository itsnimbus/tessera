use super::{KERNEL, SELF_COPY, WIRE};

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
    );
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

#[test]
fn gather_protocol_geometry() {
    use super::{DType, pipe_gather};
    // Eight floats per rank, regardless of pointer alignment.
    assert!(pipe_gather(true, DType::F32, 8, 2, 0));
    assert!(pipe_gather(true, DType::F32, 8, 2, 63));
    assert!(!pipe_gather(true, DType::F32, 8, 2, 64));
    assert!(!pipe_gather(true, DType::F32, 7, 2, 0));
}
