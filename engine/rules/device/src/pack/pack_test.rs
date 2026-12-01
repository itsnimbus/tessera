use super::{arch_matches, load_pack};
use tessera_graph::{Dim, DimName, Size};
use tessera_lower::{Device, Limits, LowerPlatform, Settings, Shape, Source, lower};

fn cuda_platform(arch: &str, compiler: bool) -> LowerPlatform {
    LowerPlatform {
        backend: "cuda".into(),
        arch: arch.into(),
        name: "NVIDIA GB10".into(),
        row: None,
        limits: Limits {
            lanes: 32,
            group_bytes: 48 * 1024,
            dynamic_group_bytes: 99 * 1024,
            group_threads: 1024,
            compiler,
            pdl: false,
            msl_bfloat: false,
        },
        units: 48,
        bandwidth: 273e9,
        host_memory: 128 << 30,
    }
}

#[test]
fn lowers_prebuilt_matmul() {
    assert!(arch_matches("sm_121a", "sm_121") && !arch_matches("sm_89", "sm_121"));
    let dir = tessera_testkit::scratch(&format!("abi-pack-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let arch_dir = dir.join("sm_121");
    std::fs::create_dir_all(&arch_dir).unwrap();
    let bin = arch_dir.join("mm_fast.cubin");
    std::fs::write(&bin, b"CUBIN_V1").unwrap();
    let manifest = r#"{"version":1,"kernels":[
        {"abi":"matmul.v1","backend":"cuda","arch":"sm_121a","file":"mm_fast.cubin",
         "entry":"tessera_mm_decode","x_form":"f32","w_form":"f32","y_form":"f32",
         "tile":[16,64],"threads":128,"tensor_core":true,
         "m":{"max":8},"n":{"mult":64},"k":{"mult":64}},
        {"abi":"matmul.v1","backend":"cuda","arch":"sm_89","file":"missing.cubin",
         "entry":"wrong_arch","w_form":"f32","tile":[16,64],"threads":128}
    ]}"#;
    std::fs::write(arch_dir.join("pack.json"), manifest).unwrap();

    let platform = cuda_platform("sm_121", false);
    assert_eq!(load_pack(&dir, &platform).len(), 1);
    assert!(load_pack(&dir, &cuda_platform("sm_89", false)).is_empty());

    let settings = Settings {
        kernel_pack: Some(dir.clone()),
        ..Settings::default()
    };
    let device = Device::stored(platform, &settings).unwrap();
    let dims = [Dim {
        name: DimName::Rows,
        size: Size::Bounded(64),
    }];
    let g = tessera_testkit::graphs::linear(&dims, 64, 128);

    let plan = lower(&g, 0, &[(DimName::Rows, 4)], &device).unwrap();
    assert_eq!(plan.steps.len(), 1);
    let step = &plan.steps[0];
    assert_eq!(step.rule, "abi_matmul");
    let Source::Prebuilt {
        path,
        entry,
        abi,
        digest,
    } = step.kernel.source()
    else {
        panic!("expected Prebuilt source");
    };
    assert_eq!(
        (path, entry.as_str(), abi.as_str()),
        (bin, "tessera_mm_decode", "matmul.v1")
    );
    assert_ne!(digest, 0);
    let launch = &step.launches()[0];
    assert_eq!(
        launch.shape,
        Shape::Grid {
            across: 2,
            down: 1,
            threads: 128
        }
    );
    let counts: Vec<u32> = launch.args[3..].iter().filter_map(|a| a.u32()).collect();
    assert_eq!(counts, vec![4, 128, 64]);
    assert!(lower(&g, 0, &[(DimName::Rows, 16)], &device).is_err());

    let _ = std::fs::remove_dir_all(&dir);
}
