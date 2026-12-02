use super::context::{compute_arch, sm_arch, with_pack_args};
use super::{compile_ptx_with, nvrtc_version};
use crate::cache::portable_key;

#[test]
fn normalizes_cuda_targets() {
    assert_eq!(compute_arch("sm_80").unwrap(), "compute_80");
    assert_eq!(compute_arch("sm_89").unwrap(), "compute_89");
    assert_eq!(compute_arch("sm_90a").unwrap(), "compute_90a");
    assert_eq!(compute_arch("sm_120").unwrap(), "compute_120a");
    assert_eq!(compute_arch("sm_121").unwrap(), "compute_121a");
    assert_eq!(compute_arch("compute_121a").unwrap(), "compute_121a");
    assert_eq!(compute_arch("12.1").unwrap(), "compute_121a");
    assert_eq!(sm_arch("sm_80").unwrap(), "sm_80");
    assert_eq!(sm_arch("sm_121").unwrap(), "sm_121a");
    assert_eq!(sm_arch("compute_121a").unwrap(), "sm_121a");
    assert!(compute_arch("").is_err());
    assert!(compute_arch("sm_bad").is_err());
    assert!(compute_arch("0.1").is_err());
    assert!(compute_arch("sm_12é").is_err());
    assert!(compute_arch("12é").is_err());
    assert!(compute_arch("sm_🚀").is_err());
}

#[test]
fn compiles_ptx_offline() {
    if nvrtc_version().is_none() {
        return;
    }
    let good = "extern \"C\" __global__ void ok_kernel(float* y) { y[0] = 1.0f; }\n";
    let ptx = compile_ptx_with("sm_121", "ok_kernel", good, &[]).unwrap();
    let text = String::from_utf8_lossy(&ptx);
    assert!(text.contains(".entry ok_kernel"), "{text}");

    let bad = "extern \"C\" __global__ void bad_kernel(float* y) {\n    y[0] = missing_sym;\n}\n";
    let err = compile_ptx_with("sm_121", "bad_kernel", bad, &[])
        .unwrap_err()
        .to_string();
    assert!(err.contains("bad_kernel.cu"), "{err}");
    assert!(err.contains("(2)"), "{err}");
}

#[test]
fn portable_key_normalizes() {
    let src = "extern \"C\" __global__ void k() {}\n";
    let key = |t| with_pack_args(t, |arch, base| portable_key("cuda", arch, base, src));
    let a = key("sm_121").unwrap();
    let b = key("12.1").unwrap();
    let c = key("compute_121a").unwrap();
    assert_eq!(a, b);
    assert_eq!(a, c);
    assert_ne!(a, key("sm_89").unwrap());
    assert!(key("sm_bad").is_err());
}
