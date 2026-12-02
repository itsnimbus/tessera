use crate::Limits;
use crate::platform::{Asked, LowerPlatform, Platform, TABLE, row_for, rows};

#[test]
fn files_are_rows() {
    let files = TABLE
        .files()
        .filter(|f| f.path().extension().is_some_and(|e| e == "json"))
        .count();
    assert!(files > 0);
    assert_eq!(rows().len(), files);
}

#[test]
fn table_resolves() {
    let tile = |id: &str| row_for(id).and_then(|r| r.tile);
    assert_eq!(tile("cuda sm_121"), Some([16, 8, 8]));
    assert_eq!(tile("cuda sm_90"), Some([16, 8, 8]));
    assert_eq!(tile("cuda sm_75"), None, "a row with no usable tile");
    assert!(row_for("cuda sm_75").is_some());
    assert!(row_for("cuda sm_61").is_none(), "no row at all");
    assert_eq!(tile("rocm gfx11_5"), Some([16, 16, 16]));
    assert_eq!(tile("metal applegpu_g15p"), Some([8, 8, 8]));
    assert_eq!(tile("metal apple9"), Some([8, 8, 8]));
    assert!(row_for("cuda sm_90").is_some_and(|r| r.pdl));
    let bf16 = |id: &str| row_for(id).and_then(|r| r.bf16_tile);
    assert_eq!(bf16("cuda sm_121"), Some([16, 8, 16]));
    assert_eq!(bf16("cuda sm_75"), None);
    assert_eq!(bf16("rocm gfx11_5"), None);
    let fp16 = |id: &str| row_for(id).and_then(|r| r.fp16_tile);
    assert_eq!(fp16("cuda sm_75"), Some([16, 8, 8]));
    assert_eq!(fp16("cuda sm_70"), None);
    assert_eq!(fp16("cuda sm_121"), Some([16, 8, 16]));
    let mxfp8 = |id: &str| row_for(id).and_then(|r| r.mxfp8_tile);
    assert_eq!(mxfp8("cuda sm_121"), Some([16, 8, 32]));
    assert_eq!(mxfp8("cuda sm_100"), None);
    assert_eq!(mxfp8("cuda sm_90"), None);
    assert!(row_for("cuda sm_89").is_some_and(|r| !r.pdl));
    assert!(row_for("cuda sm_121").is_some_and(|r| !r.pinned));
    assert!(row_for("rocm gfx11_5").is_some_and(|r| !r.pinned));
    for row in rows() {
        assert!(!row.matches.is_empty(), "{row:?}");
    }
}

#[test]
fn lower_drops_runtime() {
    let gpu = |driver: &str, integrated: bool, memory: u64| {
        Platform::new(Asked {
            backend: "cuda",
            arch: "sm_121".into(),
            name: "NVIDIA GB10".into(),
            driver: driver.into(),
            limits: Limits::assumed(),
            units: 48,
            bandwidth: 273e9,
            integrated,
            memory,
        })
    };
    let a = gpu("12.8", false, 24 << 30).lower();
    let b = gpu("13.0", true, 128 << 30).lower();
    assert_eq!(a, b);
    assert_eq!(a.host_memory, 0);

    let mut host = Platform::host(Limits::host(8));
    host.memory = 64 << 30;
    assert_eq!(host.lower().host_memory, 64 << 30);

    let raw = serde_json::to_string(&host).unwrap();
    let decoded: LowerPlatform = serde_json::from_str(&raw).unwrap();
    assert_eq!(decoded, host.lower());
}
