//! Admission, occupancy, and override ABI tests for MXFP8 r64.

mod common;

use common::multi_linear_graph;
use tessera_device_linear as _;
use tessera_gpukit::backend::Backend;
use tessera_graph::DimName::Rows;
use tessera_graph::{DType, Dim, Node, NodeId, Op, Port, Role, Row, Stage};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::named;
use tessera_lower::{Compute, Device, Limits, Pins, Platform, Shape, lower};
use tessera_run::overrides::{Overrides, Pending, apply_launch, entry as override_entry};
use tessera_testkit::graphs::linear;

fn cuda_plat(arch: &str, units: usize, bw: f64, dyn_bytes: usize) -> Platform {
    let mut p = Platform {
        backend: "cuda".into(),
        arch: arch.into(),
        units,
        bandwidth: bw,
        ..Platform::host(Limits {
            group_bytes: 48 * 1024,
            dynamic_group_bytes: dyn_bytes,
            ..Limits::assumed()
        })
    };
    if arch.starts_with("sm_12") {
        p.row.as_mut().unwrap().mxfp8_tile = Some([16, 8, 32]);
    }
    p
}

#[test]
fn r64_smem_override_contract() {
    const MX64_SMEM: usize = (64 * 140 + 64 * 36 + 64) * 4;
    const MX64_DBUF_SMEM: usize = (2 * 64 * 68 + 2 * 64 * 36 + 2 * 64) * 4;
    let rows = [Dim::bounded(Rows, 64)];
    let form = named("mxfp8").expect("mxfp8 form");
    let make_plat = |arch: &str, dyn_bytes: usize| cuda_plat(arch, 48, 273e9, dyn_bytes);

    // 48 KB-only sm_121 rejects dbuf and uses static fallback.
    let small_dev = Device::default()
        .on(make_plat("sm_121", 0))
        .pinned(Pins::all(form));
    for (k, n, m, want, want_smem) in [
        (768u64, 10240u64, 48u64, "tessera_mm_mxfp8_r64", MX64_SMEM),
        (4608, 64, 48, "tessera_mm_mxfp8_r64_sk", MX64_SMEM + 16),
    ] {
        let plan = lower(
            &linear(&rows, k, n),
            0,
            &[(Rows, m)],
            &small_dev.clone().favoring("fast_mm_r64_fallback"),
        )
        .expect("48 KB device lowers via static fallback");
        let step = &plan.steps[0];
        let src = step.kernel.source();
        assert_eq!(override_entry(&src), want);
        assert_eq!(step.kernel.needs().group_bytes, want_smem);
        assert_eq!(step.kernel.needs().dynamic_shared, 0);
    }

    // sm_100 uses static layout without dynamic smem.
    let sm100 = Device::default()
        .on(make_plat("sm_100", 228 * 1024))
        .pinned(Pins::all(form));
    for (k, n, m, want, want_smem) in [
        (768u64, 10240u64, 48u64, "tessera_mm_mxfp8_r64", MX64_SMEM),
        (4608, 64, 48, "tessera_mm_mxfp8_r64_sk", MX64_SMEM + 16),
    ] {
        let plan = lower(
            &linear(&rows, k, n),
            0,
            &[(Rows, m)],
            &sm100.clone().favoring("fast_mm_r64_fallback"),
        )
        .expect("sm_100 lowers");
        let step = &plan.steps[0];
        let src = step.kernel.source();
        assert_eq!(override_entry(&src), want);
        assert_eq!(step.kernel.needs().group_bytes, want_smem);
        assert_eq!(step.kernel.needs().dynamic_shared, 0);
        let (_, smem) = apply_launch(
            step.kernel.shape().unwrap(),
            step.kernel.needs().dynamic_shared as u32,
            None,
        );
        assert_eq!(smem, 0);
    }

    // Natural unfavored sm_100 lowering never reserves 53,760 B.
    let p100_nat = lower(&linear(&rows, 768, 10240), 0, &[(Rows, 48)], &sm100)
        .expect("unfavored sm_100 lowers");
    assert_eq!(
        override_entry(&p100_nat.steps[0].kernel.source()),
        "tessera_mm_mxfp8_r64"
    );
    assert_eq!(p100_nat.steps[0].kernel.needs().dynamic_shared, 0);
    assert_eq!(p100_nat.steps[0].kernel.needs().group_bytes, MX64_SMEM);

    // sm_121 99 KB admits k%256 r64_mx8 under Bf16.
    let sm121 = Device::default()
        .on(make_plat("sm_121", 99 * 1024))
        .pinned(Pins::all(form));
    let sm121_bf16 = sm121.clone().with_compute(Compute::Bf16);
    let p121_nat_k256 = lower(&linear(&rows, 768, 10240), 0, &[(Rows, 48)], &sm121_bf16)
        .expect("unfavored sm_121 k%256 lowers");
    assert_eq!(
        override_entry(&p121_nat_k256.steps[0].kernel.source()),
        "tessera_mm_mxfp8_prep"
    );
    assert_eq!(
        p121_nat_k256.steps[0].kernel.shape(),
        Some(Shape::grid((18, 1), 256))
    );
    let mut g_bf16 = linear(&rows, 768, 10240);
    g_bf16.entries[0].inputs[0].ty.dtype = DType::Bf16;
    for n in &mut g_bf16.nodes {
        if matches!(n.op, Op::Input { port: 0, .. }) {
            n.ty.dtype = DType::Bf16;
        }
    }
    let p_bf16 = lower(&g_bf16, 0, &[(Rows, 49)], &sm121_bf16).expect("bf16 prep lowers");
    assert_eq!(
        p_bf16.steps[0].kernel.shape(),
        Some(Shape::grid((10, 1), 256))
    );
    assert_eq!(
        override_entry(&p121_nat_k256.steps[1].kernel.source()),
        "tessera_mm_mxfp8_r64_mx8_k256"
    );
    assert_eq!(p121_nat_k256.steps[1].kernel.needs().group_bytes, 0);
    assert_eq!(p121_nat_k256.steps[1].kernel.needs().dynamic_shared, 50_688);

    // Exact compute rejects lossy prep r64_mx8 lowering.
    for favor in [None, Some("fast_mm_mx8_r64"), Some("fast_mm_mx8_r64_wide")] {
        let dev_ex = match favor {
            Some(r) => sm121.clone().favoring(r),
            None => sm121.clone(),
        };
        let p_ex = lower(&linear(&rows, 768, 10240), 0, &[(Rows, 48)], &dev_ex)
            .expect("Exact sm_121 lowers");
        assert!(
            p_ex.steps
                .iter()
                .all(|s| s.kernel.name() != "fast_mm_mxfp8_prep"),
            "Exact must not pick prep with favor={favor:?}"
        );
        assert_eq!(
            override_entry(&p_ex.steps[0].kernel.source()),
            "tessera_mm_mxfp8_r64_dbuf"
        );
    }

    // Narrow n<256 retains natural unfavored r64_dbuf lowering.
    let p121_nat = lower(&linear(&rows, 256, 192), 0, &[(Rows, 48)], &sm121_bf16)
        .expect("unfavored sm_121 narrow-n lowers");
    assert_eq!(
        override_entry(&p121_nat.steps[0].kernel.source()),
        "tessera_mm_mxfp8_r64_dbuf"
    );
    assert_eq!(
        p121_nat.steps[0].kernel.needs().dynamic_shared,
        MX64_DBUF_SMEM
    );
    let mut dbuf_keys = Vec::new();
    for (k, n, m, want) in [
        (768u64, 10240u64, 48u64, "tessera_mm_mxfp8_r64_dbuf"),
        (4608, 64, 48, "tessera_mm_mxfp8_r64_dbuf_sk"),
    ] {
        let plan = lower(
            &linear(&rows, k, n),
            0,
            &[(Rows, m)],
            &sm121.clone().favoring("fast_mm"),
        )
        .expect("sm_121 direct lowers");
        let step = &plan.steps[0];
        let src = step.kernel.source();
        let key = override_entry(&src).to_string();
        assert_eq!(key, want);
        assert_eq!(step.kernel.needs().group_bytes, 0);
        assert_eq!(step.kernel.needs().dynamic_shared, MX64_DBUF_SMEM);
        assert!(step.kernel.needs().mxfp8_tile);
        let (_, smem) = apply_launch(
            step.kernel.shape().unwrap(),
            step.kernel.needs().dynamic_shared as u32,
            None,
        );
        assert_eq!(smem as usize, MX64_DBUF_SMEM);
        dbuf_keys.push(key);
    }

    for (count, n, split_pad, want_dbuf, want_legacy) in [
        (
            2u32,
            2048u64,
            0usize,
            "tessera_mm_mxfp8_r64_dbuf_m2",
            "tessera_mm_mxfp8_r64_m2",
        ),
        (
            3,
            2048,
            0,
            "tessera_mm_mxfp8_r64_dbuf_m3",
            "tessera_mm_mxfp8_r64_m3",
        ),
        (
            2,
            1024,
            16,
            "tessera_mm_mxfp8_r64_dbuf_m2_sk",
            "tessera_mm_mxfp8_r64_m2_sk",
        ),
        (
            3,
            512,
            16,
            "tessera_mm_mxfp8_r64_dbuf_m3_sk",
            "tessera_mm_mxfp8_r64_m3_sk",
        ),
    ] {
        let g = multi_linear_graph(&rows, 2304, n, count);
        let p121 = lower(
            &g,
            0,
            &[(Rows, 48)],
            &sm121.clone().favoring("fast_mm_multi"),
        )
        .expect("sm_121 multi lowers");
        let s121 = p121
            .steps
            .iter()
            .find(|s| s.kernel.name() == "fast_mm_mxfp8_multi")
            .expect("expected sm_121 multi");
        let src121 = s121.kernel.source();
        let key = override_entry(&src121).to_string();
        assert_eq!(key, want_dbuf);
        assert_eq!(s121.kernel.needs().group_bytes, split_pad);
        assert_eq!(s121.kernel.needs().dynamic_shared, MX64_DBUF_SMEM);
        dbuf_keys.push(key);

        for dev in [&sm100, &small_dev] {
            let p_fb = lower(
                &g,
                0,
                &[(Rows, 48)],
                &dev.clone().favoring("fast_mm_multi_fallback"),
            )
            .expect("fallback multi lowers");
            let s_fb = p_fb
                .steps
                .iter()
                .find(|s| s.kernel.name() == "fast_mm_mxfp8_multi")
                .expect("expected fallback multi");
            let src_fb = s_fb.kernel.source();
            assert_eq!(override_entry(&src_fb), want_legacy);
            assert_eq!(s_fb.kernel.needs().group_bytes, MX64_SMEM + split_pad);
            assert_eq!(s_fb.kernel.needs().dynamic_shared, 0);
        }
    }

    // Small split multi reserves 16-byte padded static smem.
    for (k, mult) in [(2304u64, 1usize), (2560u64, 2usize)] {
        let g_sm = multi_linear_graph(&rows, k, 512, 3);
        let p_sm = lower(
            &g_sm,
            0,
            &[(Rows, 8)],
            &sm121.clone().favoring("fast_mm_multi"),
        )
        .expect("small split multi lowers");
        let s_sm = p_sm
            .steps
            .iter()
            .find(|s| s.kernel.name() == "fast_mm_mxfp8_multi")
            .expect("expected small split multi");
        assert_eq!(
            override_entry(&s_sm.kernel.source()),
            "tessera_mm_mxfp8_r8_m3_sk"
        );
        assert_eq!(s_sm.kernel.needs().group_bytes, mult * 16 * 140 * 4 + 16);
        assert_eq!(s_sm.kernel.needs().dynamic_shared, 0);
    }

    // Legacy override file does not match dynamic dbuf key.
    let dir = tessera_testkit::scratch(&format!("r64-dbuf-abi-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let files: Overrides<String> = Overrides::new(dir.clone(), Backend::Cuda);
    let legacy_key = "tessera_mm_mxfp8_r64";
    std::fs::write(files.path(legacy_key), "// legacy static override").unwrap();
    for key in &dbuf_keys {
        assert_ne!(files.path(key), files.path(legacy_key));
        assert!(
            files.scan(key, false, || "planned".to_string()).is_none(),
            "legacy file must not match {key}"
        );
    }
    let dbuf_key = "tessera_mm_mxfp8_r64_dbuf";
    std::fs::write(files.path(dbuf_key), "// dynamic override").unwrap();
    assert!(matches!(
        files.scan(dbuf_key, false, || "planned".to_string()),
        Some(Pending::Compile { .. })
    ));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn mxfp8_exact_rejects_prep() {
    let rows = [Dim::bounded(Rows, 64)];
    let prefill_rows = [Dim::bounded(Rows, 2048)];
    let form = named("mxfp8").expect("mxfp8 form");
    let rtx5090 = cuda_plat("sm_120", 170, 1792e9, 99 * 1024);
    let dev_exact = Device::default().on(rtx5090).pinned(Pins::all(form));

    // Build Matmul + Add epilogue graph.
    let mut g_epi = linear(&rows, 2304, 2048);
    let mat = g_epi.entries[0].outputs[0].node;
    let ty = g_epi.nodes[mat.0 as usize].ty.clone();
    let rhs_port = g_epi.entries[0].inputs.len() as u32;
    g_epi.entries[0].inputs.push(Port {
        role: Role::Logits,
        ty: ty.clone(),
    });
    let rhs = NodeId(g_epi.nodes.len() as u32);
    g_epi.nodes.push(Node {
        op: Op::Input {
            entry: 0,
            port: rhs_port,
        },
        args: vec![],
        ty: ty.clone(),
        numerics: None,
    });
    let add = NodeId(g_epi.nodes.len() as u32);
    g_epi.nodes.push(Node {
        op: Op::Row(Row(vec![Stage::Add])),
        args: vec![mat, rhs],
        ty,
        numerics: None,
    });
    g_epi.entries[0].outputs[0].node = add;

    // Exact rejects lossy prep r64_mx8 on matmul and epilogue.
    for rule in ["fast_mm_mx8_r64", "fast_mm_mx8_r64_wide"] {
        for g in [linear(&rows, 2304, 3072), g_epi.clone()] {
            let p = lower(&g, 0, &[(Rows, 32)], &dev_exact.clone().favoring(rule))
                .expect("Exact lowers");
            assert!(
                p.steps
                    .iter()
                    .all(|s| s.kernel.name() != "fast_mm_mxfp8_prep"),
                "Exact must not pick prep via {rule}"
            );
        }
    }

    // Exact rejects lossy prep prefill mx8_wide split.
    let p_pf = lower(
        &linear(&prefill_rows, 2304, 384),
        0,
        &[(Rows, 2048)],
        &dev_exact.clone().favoring("fast_mm_mx8_wide"),
    )
    .expect("Exact prefill lowers");
    assert!(
        p_pf.steps
            .iter()
            .all(|s| override_entry(&s.kernel.source()) != "tessera_mm_mxfp8_mx8_sk"),
        "Exact must not pick fast_mm_mx8_wide split"
    );

    // Exact rejects lossy prep multi_mx8 rules.
    let g_multi = multi_linear_graph(&rows, 2304, 1024, 3);
    for rule in ["fast_mm_multi_mx8", "fast_mm_multi_mx8_wide"] {
        let pm = lower(
            &g_multi,
            0,
            &[(Rows, 16)],
            &dev_exact.clone().favoring(rule),
        )
        .expect("Exact multi lowers");
        assert!(
            pm.steps
                .iter()
                .all(|s| s.kernel.name() != "fast_mm_mxfp8_prep"),
            "Exact multi must not pick prep via {rule}"
        );
    }
}
