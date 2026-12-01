use tessera_engine::Settings;
use tessera_graph::DimName::{Context, Rows, Seqs};
use tessera_lower::form::{BF16_FORM, named};
use tessera_lower::kept::PAGED16;
use tessera_lower::{Device, Limits, LowerPlatform, Pins, Source, lower};
use tessera_models::{Rotated, Stack, gemma4, mla};
use tessera_rules as _;

#[test]
fn glm53_and_gemma_pack() {
    let dir = tessera_testkit::scratch(&format!("glm-gemma-pack-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let arch_dir = dir.join("sm_121");
    std::fs::create_dir_all(&arch_dir).unwrap();
    for file in [
        "mm.cubin",
        "pmm.cubin",
        "dc.cubin",
        "coded.cubin",
        "attn.cubin",
    ] {
        std::fs::write(arch_dir.join(file), b"CUBIN").unwrap();
    }
    let manifest = r#"{"version":1,"kernels":[
        {"abi":"matmul.v1","backend":"cuda","arch":"sm_121a","file":"mm.cubin",
         "entry":"pack_mm","w_forms":["f32","bf16","mxfp8"],"tile":[16,64],"threads":128,"tensor_core":true},
        {"abi":"picked_matmul.v1","backend":"cuda","arch":"sm_121a","file":"pmm.cubin",
         "entry":"pack_pmm","w_forms":["f32","bf16"],"tile":[16,64],"threads":128,"tensor_core":true},
        {"abi":"dense_coded.v1","backend":"cuda","arch":"sm_121a","file":"dc.cubin",
         "entry":"pack_dense_coded","w_forms":["trellis_*"],"tile":[16,64],"threads":128,"tensor_core":true},
        {"abi":"coded.v1","backend":"cuda","arch":"sm_121a","file":"coded.cubin",
         "entry":"pack_coded","w_forms":["trellis_*"],"tile":[16,64],"threads":128,"tensor_core":true},
        {"abi":"attend.v1","backend":"cuda","arch":"sm_121a","file":"attn.cubin",
         "entry":"pack_attend","w_forms":["f32","bf16","fp8"],"tile":[1,1],"threads":128,"tensor_core":true}
    ]}"#;
    std::fs::write(arch_dir.join("pack.json"), manifest).unwrap();

    let platform = LowerPlatform {
        backend: "cuda".into(),
        arch: "sm_121".into(),
        name: "NVIDIA GB10".into(),
        row: None,
        limits: Limits {
            lanes: 32,
            group_bytes: 48 * 1024,
            dynamic_group_bytes: 99 * 1024,
            group_threads: 1024,
            compiler: false,
            pdl: false,
            msl_bfloat: false,
        },
        units: 48,
        bandwidth: 273e9,
        host_memory: 128 << 30,
    };
    let settings = Settings {
        kernel_pack: Some(dir.clone()),
        ..Settings::default()
    };
    let base = Device::stored(platform, &settings).unwrap();

    let rot4 = named("trellis_k4_pmcgx_rot").unwrap();
    let k4 = named("trellis_k4_pmcgx").unwrap();
    let k2p5 = named("trellis_k2p5_pmul1x_f16").unwrap();
    let mix = named("trellis_mix_pmcgx").unwrap();
    let fp8 = named("fp8").unwrap();
    let glm_pins = Pins::default()
        .pin("embed", BF16_FORM)
        .pin("head", BF16_FORM)
        .pin("*.router", BF16_FORM)
        .pin("*.q_a", rot4)
        .pin("*.q_b", rot4)
        .pin("*.o", rot4)
        .pin("*.shared.gate", rot4)
        .pin("*.shared.up", rot4)
        .pin("*.shared.down", rot4)
        .pin("*.gate", mix)
        .pin("*.up", mix)
        .pin("*.down", mix)
        .kept(fp8);
    let mut glm_cfg = mla::Config::glm53(2, 2048);
    glm_cfg.stack.layers = 6;
    let glm = mla::stepper::<mla::RotatedMoe>(&glm_cfg);
    let mut glm_dev = base.clone().pinned(glm_pins);
    glm_dev.kept = &PAGED16;
    glm_dev.kept_rows = Some(256);
    for rows in [1, 16] {
        let plan = lower(
            &glm,
            0,
            &[(Seqs, 1), (Rows, rows), (Context, 256)],
            &glm_dev,
        )
        .unwrap();
        assert!(
            !plan
                .steps
                .iter()
                .any(|s| matches!(s.kernel.source(), Source::Fixed { .. }))
        );
        for step in &plan.steps {
            if step.rule.starts_with("abi_") {
                assert!(!step.launches().is_empty());
            }
        }
        assert!(plan.steps.iter().any(|s| s.rule == "abi_dense_coded"));
        assert!(plan.steps.iter().any(|s| s.rule == "abi_coded"));
        assert!(plan.steps.iter().any(|s| s.rule == "abi_matmul"));
        assert!(plan.steps.iter().any(|s| s.rule == "abi_attend"));
    }

    let gemma_cfg = gemma4::Config {
        stack: Stack::sized([256, 256, 4, 4, 128, 512], 2, 256),
        kv_heads: 2,
        full_kv_heads: 1,
        full_every: 2,
        full_head_dim: 256,
        full_turned: 64,
        per_layer: 128,
        window: 128,
        theta: 1e4,
        full_theta: 1e6,
        first_shared: 4,
        k_eq_v: true,
        double_wide_mlp: false,
        eps: 1e-6,
        cap: Some(30.0),
    };
    let gemma = gemma4::stepper::<Rotated>(&gemma_cfg);
    let gemma_pins = Pins::default()
        .pin("embed", BF16_FORM)
        .pin("*.w", k4)
        .pin("*.up.w", k2p5)
        .kept(BF16_FORM);
    let gemma_dev = base.clone().pinned(gemma_pins);
    for rows in [1, 16] {
        let plan = lower(
            &gemma,
            0,
            &[(Seqs, 1), (Rows, rows), (Context, 128)],
            &gemma_dev,
        )
        .unwrap();
        assert!(
            !plan
                .steps
                .iter()
                .any(|s| matches!(s.kernel.source(), Source::Fixed { .. }))
        );
        assert!(plan.steps.iter().any(|s| s.rule == "abi_dense_coded"));
        assert!(plan.steps.iter().any(|s| s.rule == "abi_attend"));
    }
    let gemma_bf16 = gemma4::stepper::<tessera_trace::Linear>(&gemma_cfg);
    let bf16_dev = base.pinned(Pins::all(BF16_FORM).kept(BF16_FORM));
    let bf16_plan = lower(
        &gemma_bf16,
        0,
        &[(Seqs, 1), (Rows, 16), (Context, 128)],
        &bf16_dev,
    )
    .unwrap();
    assert!(
        !bf16_plan
            .steps
            .iter()
            .any(|s| matches!(s.kernel.source(), Source::Fixed { .. }))
    );
    assert!(bf16_plan.steps.iter().any(|s| s.rule == "abi_matmul"));
    assert!(bf16_plan.steps.iter().any(|s| s.rule == "abi_attend"));

    let _ = std::fs::remove_dir_all(&dir);
}
