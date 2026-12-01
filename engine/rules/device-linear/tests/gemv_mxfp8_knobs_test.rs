//! Lowering and CUDA parity tests for fast_gemv_mxfp8 tunable decode knobs.

use tessera_device_linear as _;
use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::DimName::Rows;
use tessera_graph::{DType, Dim, Graph, Op};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{BF16_FORM, named};
use tessera_lower::{Device, Limits, Pins, Platform, Shape, Source, Weight, lower};
use tessera_run::open;
use tessera_run::overrides::{Overrides, Pending, entry as override_entry};
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::linear;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

fn mxfp8_dev(platform: Platform) -> Device {
    let mxfp8 = named("mxfp8").expect("mxfp8 form registered");
    Device::default()
        .on(platform)
        .pinned(Pins::default().pin("w", mxfp8))
}

fn bf16_io_graph(k: u64, n: u64) -> Graph {
    let mut g = linear(&[Dim::bounded(Rows, 64)], k, n);
    g.entries[0].inputs[0].ty.dtype = DType::Bf16;
    for node in &mut g.nodes {
        if matches!(node.op, Op::Input { port: 0, .. }) {
            node.ty.dtype = DType::Bf16;
        }
    }
    g
}

fn cuda_platform() -> Platform {
    let limits = Limits {
        group_bytes: 48 * 1024,
        dynamic_group_bytes: 99 * 1024,
        ..Limits::assumed()
    };
    Platform {
        backend: "cuda".into(),
        arch: "sm_121a".into(),
        name: "NVIDIA GB10".into(),
        units: 48,
        bandwidth: 273e9,
        ..Platform::host(limits)
    }
}

fn with_cuda(f: impl FnOnce(Platform, &dyn Fn(tessera_lower::Plan, &Weight, &Tensor) -> Tensor)) {
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let g = linear(&[Dim::bounded(Rows, 64)], 64, 64);
    let probe = lower(&g, 0, &[(Rows, 1)], &Device::guess(&settings)).unwrap();
    let plat = open(probe, &settings).unwrap().platform();
    let eval = |plan: tessera_lower::Plan, weight: &Weight, x: &Tensor| -> Tensor {
        let mut exe = open(plan, &settings).unwrap();
        exe.load_weight(0, weight).unwrap();
        exe.run(&[x.view()]).unwrap().into_iter().next().unwrap()
    };
    f(plat, &eval);
}

#[test]
fn mxfp8_knobs_lower() {
    let mut dev = mxfp8_dev(cuda_platform());
    // Default (unset): 8 warps = 256 threads, no custom GEMV_MXFP8_* defines.
    let g_wide = linear(&[Dim::bounded(Rows, 64)], 2304, 3072);
    let plan_def = lower(&g_wide, 0, &[(Rows, 1)], &dev).unwrap();
    let step = &plan_def.steps[0];
    assert_eq!(step.kernel.name(), "fast_gemv_mxfp8");
    assert_eq!(
        step.kernel.shape(),
        Some(Shape::Grid {
            across: 3072 / 8,
            down: 1,
            threads: 256,
        })
    );
    let preamble = |step: &tessera_lower::Step| -> String {
        let Source::Fixed { text, .. } = step.kernel.source() else {
            panic!("expected fixed source");
        };
        text.0
            .iter()
            .find(|src| src.contains("TESSERA_CUDA"))
            .unwrap()
            .split("#line 1 ")
            .next()
            .unwrap_or("")
            .to_string()
    };
    let entry_of = |step: &tessera_lower::Step| -> String {
        let Source::Fixed { entry, .. } = step.kernel.source() else {
            panic!("expected fixed source");
        };
        entry.to_string()
    };
    assert_eq!(entry_of(step), "tessera_gemv_mxfp8");
    let p_def = preamble(step);
    assert!(!p_def.contains("GEMV_MXFP8_WARPS"), "got: {p_def}");
    assert!(!p_def.contains("GEMV_MXFP8_PREFETCH"), "got: {p_def}");
    assert!(!p_def.contains("GEMV_MXFP8_LOAD"), "got: {p_def}");
    assert!(!p_def.contains("GEMV_MXFP8_UNROLL"), "got: {p_def}");

    // Custom knobs including narrow_max_n / narrow_warps split.
    for spec in [
        "fast_gemv_mxfp8:warps=4",
        "fast_gemv_mxfp8:narrow_max_n=1024",
        "fast_gemv_mxfp8:narrow_warps=2",
        "fast_gemv_mxfp8:prefetch=0",
        "fast_gemv_mxfp8:load_hint=1",
        "fast_gemv_mxfp8:unroll=4",
        "fast_gemv_mxfp8:min_blocks=4",
    ] {
        dev.knobs.parse(spec).unwrap();
    }

    // Wide N=3072 > narrow_max_n=1024 -> uses warps=4 (128 threads, 768 blocks).
    let plan_wide = lower(&g_wide, 0, &[(Rows, 1)], &dev).unwrap();
    let sw = &plan_wide.steps[0];
    assert_eq!(sw.kernel.name(), "fast_gemv_mxfp8");
    assert_eq!(entry_of(sw), "tessera_gemv_mxfp8_w4_f32_f32");
    assert_eq!(
        sw.kernel.shape(),
        Some(Shape::Grid {
            across: 3072 / 4,
            down: 1,
            threads: 128,
        })
    );
    let pw = preamble(sw);
    assert!(pw.contains("#define GEMV_MXFP8_WARPS 4"), "got: {pw}");
    assert!(pw.contains("#define GEMV_MXFP8_PREFETCH 0"), "got: {pw}");
    assert!(pw.contains("#define GEMV_MXFP8_LOAD 1"), "got: {pw}");
    assert!(pw.contains("#define GEMV_MXFP8_UNROLL 4"), "got: {pw}");
    assert!(pw.contains("#define GEMV_MXFP8_BLK 4"), "got: {pw}");

    // Narrow N=384 <= narrow_max_n=1024 -> uses narrow_warps=2 (64 threads, 192 blocks).
    let g_narrow = linear(&[Dim::bounded(Rows, 64)], 2304, 384);
    let plan_narrow = lower(&g_narrow, 0, &[(Rows, 1)], &dev).unwrap();
    let sn = &plan_narrow.steps[0];
    assert_eq!(sn.kernel.name(), "fast_gemv_mxfp8");
    assert_eq!(entry_of(sn), "tessera_gemv_mxfp8_w2_f32_f32");
    assert_eq!(
        sn.kernel.shape(),
        Some(Shape::Grid {
            across: 384 / 2,
            down: 1,
            threads: 64,
        })
    );
    assert!(preamble(sn).contains("#define GEMV_MXFP8_WARPS 2"));

    // Explicit warps=8 keeps the default entry ABI.
    let mut dev8 = mxfp8_dev(cuda_platform());
    dev8.knobs.parse("fast_gemv_mxfp8:warps=8").unwrap();
    let p8 = lower(&g_wide, 0, &[(Rows, 1)], &dev8).unwrap();
    assert_eq!(entry_of(&p8.steps[0]), "tessera_gemv_mxfp8");
    assert!(!preamble(&p8.steps[0]).contains("GEMV_MXFP8_WARPS"));

    // Prefill rows=2048 never selects fast_gemv_mxfp8.
    let g_pre = linear(&[Dim::bounded(Rows, 2048)], 2304, 3072);
    let p_pre = lower(&g_pre, 0, &[(Rows, 2048)], &dev).unwrap();
    assert!(
        p_pre
            .steps
            .iter()
            .all(|s| s.kernel.name() != "fast_gemv_mxfp8")
    );
}

#[test]
fn gemv_override_abi_isolation() {
    let plat = cuda_platform();
    let root = tessera_testkit::scratch(&format!("gemv-abi-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let ov: Overrides<String> = Overrides::new(root.clone(), Backend::Cuda);

    for (form_name, knob_rule, legacy, prefix) in [
        (
            "mxfp8",
            "fast_gemv_mxfp8",
            "tessera_gemv_mxfp8",
            "tessera_gemv_mxfp8_w4",
        ),
        (
            "int4_g32",
            "fast_gemv_int4_g32",
            "tessera_gemv_int4",
            "tessera_gemv_int4_w4",
        ),
    ] {
        let form = named(form_name).unwrap();
        let f32_w4_key = format!("{prefix}_f32_f32");
        std::fs::write(ov.path(legacy), "// legacy w8 override").unwrap();
        std::fs::write(ov.path(&f32_w4_key), "// f32/f32 w4 override").unwrap();

        // Default W=8 still resolves to the legacy override key.
        let mut dev8 = Device::default()
            .on(plat.clone())
            .pinned(Pins::default().pin("w", form))
            .favoring("fast_gemv");
        dev8.knobs.parse(&format!("{knob_rule}:warps=8")).unwrap();
        let p8 = lower(
            &linear(&[Dim::bounded(Rows, 64)], 1024, 256),
            0,
            &[(Rows, 1)],
            &dev8,
        )
        .unwrap();
        let src8 = p8.steps[0].kernel.source();
        let k8 = override_entry(&src8);
        assert_eq!(k8, legacy);
        assert!(matches!(
            ov.scan(k8, false, || String::from("stock")),
            Some(Pending::Compile { .. })
        ));

        // Same W=4 across (X, Y) ABIs stays isolated.
        for (x_bf16, y_bf16, tag) in [
            (false, false, "f32_f32"),
            (false, true, "f32_bf16"),
            (true, false, "bf16_f32"),
            (true, true, "bf16_bf16"),
        ] {
            let mut pins = Pins::default().pin("w", form);
            if y_bf16 {
                pins = pins.outputs(BF16_FORM);
            }
            let mut dev4 = Device::default()
                .on(plat.clone())
                .pinned(pins)
                .favoring("fast_gemv");
            dev4.knobs.parse(&format!("{knob_rule}:warps=4")).unwrap();
            let g = if x_bf16 {
                bf16_io_graph(1024, 256)
            } else {
                linear(&[Dim::bounded(Rows, 64)], 1024, 256)
            };
            let plan = lower(&g, 0, &[(Rows, 1)], &dev4).unwrap();
            let src = plan.steps[0].kernel.source();
            let key = override_entry(&src);
            let want = format!("{prefix}_{tag}");
            assert_eq!(key, want);
            assert_ne!(ov.path(key), ov.path(legacy));

            let hit = ov.scan(key, false, || String::from("stock"));
            if !x_bf16 && !y_bf16 {
                assert!(
                    matches!(hit, Some(Pending::Compile { .. })),
                    "f32/f32 saved override must match {key}"
                );
            } else {
                assert!(
                    hit.is_none(),
                    "f32/f32 w4 saved override must not match BF16 plan {key}"
                );
            }
        }
    }
    let _ = std::fs::remove_dir_all(&root);
}

fn unpack_output(got: &Tensor, want: &Tensor, y_bf16: bool) -> (Vec<f32>, Vec<f32>) {
    let want_f = if y_bf16 {
        BF16_FORM.roundtrip(want.floats().unwrap())
    } else {
        want.floats().unwrap().to_vec()
    };
    (got.floats().unwrap().to_vec(), want_f)
}

#[test]
fn mxfp8_knobs_parity() {
    with_cuda(|plat, eval| {
        let mxfp8 = named("mxfp8").expect("mxfp8 form registered");
        let mut rng = Noise(0x5EED_F808);

        // Exercise knob combinations across K tails and (x_bf16, y_bf16) ABIs.
        let cases = [
            (2304u64, 384u64, false, false, 1u64, 0u64, 1u64, 2u64),
            (2304, 384, true, false, 2, 0, 2, 4),
            (2304, 1024, true, true, 4, 0, 1, 1),
            (3072, 1024, false, false, 8, 1, 2, 8),
            (1792, 512, true, false, 16, 0, 0, 4),
            (768, 256, false, true, 1, 1, 1, 8),
            (256, 128, true, true, 4, 0, 2, 2),
            (1024, 256, false, true, 4, 0, 1, 4),
        ];

        for (k, n, x_bf16, y_bf16, warps, prefetch, load_hint, unroll) in cases {
            let mut pins = Pins::default().pin("w", mxfp8);
            if y_bf16 {
                pins = pins.outputs(BF16_FORM);
            }
            let mut dev = Device::default()
                .on(plat.clone())
                .pinned(pins)
                .favoring("fast_gemv");
            for (name, val) in [
                ("warps", warps),
                ("prefetch", prefetch),
                ("load_hint", load_hint),
                ("unroll", unroll),
            ] {
                dev.knobs
                    .parse(&format!("fast_gemv_mxfp8:{name}={val}"))
                    .unwrap();
            }
            let g = if x_bf16 {
                bf16_io_graph(k, n)
            } else {
                linear(&[Dim::bounded(Rows, 64)], k, n)
            };
            let plan = lower(&g, 0, &[(Rows, 1)], &dev).unwrap();
            assert_eq!(plan.steps[0].kernel.name(), "fast_gemv_mxfp8");

            let w_f32: Vec<f32> = (0..(n * k) as usize).map(|_| rng.draw() * 0.25).collect();
            let w_raw = mxfp8.pack(&w_f32);
            let w_dec = mxfp8.unpack_all(&w_raw);
            let x_f32: Vec<f32> = (0..k as usize).map(|_| rng.draw() * 0.5).collect();
            let x_in = if x_bf16 {
                Tensor::from_bytes(vec![1, k as usize], DType::Bf16, &BF16_FORM.pack(&x_f32))
            } else {
                Tensor::f32(vec![1, k as usize], x_f32.clone())
            };
            let ref_x = if x_bf16 {
                Tensor::f32(
                    vec![1, k as usize],
                    BF16_FORM.unpack_all(&BF16_FORM.pack(&x_f32)),
                )
            } else {
                Tensor::f32(vec![1, k as usize], x_f32)
            };
            let ref_w = vec![Tensor::f32(vec![n as usize, k as usize], w_dec)];
            let want = run(
                &linear(&[Dim::bounded(Rows, 64)], k, n),
                &ref_w,
                0,
                &[ref_x],
            )
            .unwrap();

            let got = eval(plan, &Weight::Packed(mxfp8, w_raw), &x_in);
            let (got_f, want_f) = unpack_output(&got, &want[0], y_bf16);
            let cos = cosine_f32(&got_f, &want_f);
            let diff = max_abs_diff(&got_f, &want_f);
            assert!(
                cos > 0.9999 && diff < 0.05,
                "k={k} n={n} x_bf16={x_bf16} y_bf16={y_bf16} w={warps} pf={prefetch} lh={load_hint} u={unroll}: cos={cos} max_abs={diff}"
            );
        }
    });
}

#[test]
fn int4_warps_parity() {
    let int4 = named("int4_g32").unwrap();
    let plat = cuda_platform();
    let mut dev = Device::default()
        .on(plat.clone())
        .pinned(Pins::default().pin("w", int4))
        .favoring("fast_gemv");
    dev.knobs.parse("fast_gemv_int4_g32:warps=4").unwrap();
    let g = linear(&[Dim::bounded(Rows, 64)], 1024, 256);
    let plan = lower(&g, 0, &[(Rows, 1)], &dev).unwrap();
    assert_eq!(plan.steps[0].kernel.name(), "fast_gemv_int4_g32");
    let Source::Fixed { entry, text, .. } = plan.steps[0].kernel.source() else {
        panic!("expected fixed source");
    };
    assert_eq!(entry, "tessera_gemv_int4_w4_f32_f32");
    let preamble = text
        .0
        .iter()
        .find(|src| src.contains("TESSERA_CUDA"))
        .unwrap()
        .split("#line 1 ")
        .next()
        .unwrap_or("");
    assert!(
        preamble.contains("#define GEMV_INT4_WARPS 4"),
        "got: {preamble}"
    );

    with_cuda(|gpu_plat, eval| {
        let mut rng = Noise(0x1474_0A19);
        for (warps, y_bf16) in [
            (1u64, false),
            (4, false),
            (4, true),
            (8, false),
            (16, false),
        ] {
            let mut pins = Pins::default().pin("w", int4);
            if y_bf16 {
                pins = pins.outputs(BF16_FORM);
            }
            let mut dev = Device::default()
                .on(gpu_plat.clone())
                .pinned(pins)
                .favoring("fast_gemv");
            dev.knobs
                .parse(&format!("fast_gemv_int4_g32:warps={warps}"))
                .unwrap();
            let g = linear(&[Dim::bounded(Rows, 64)], 1024, 256);
            let plan = lower(&g, 0, &[(Rows, 1)], &dev).unwrap();
            assert_eq!(plan.steps[0].kernel.name(), "fast_gemv_int4_g32");
            let Source::Fixed { entry, .. } = plan.steps[0].kernel.source() else {
                panic!("expected fixed source");
            };
            let want_entry = if warps == 8 {
                "tessera_gemv_int4".to_string()
            } else if y_bf16 {
                format!("tessera_gemv_int4_w{warps}_f32_bf16")
            } else {
                format!("tessera_gemv_int4_w{warps}_f32_f32")
            };
            assert_eq!(entry, &want_entry);

            let w_f32: Vec<f32> = (0..(256 * 1024)).map(|_| rng.draw() * 0.25).collect();
            let w_raw = int4.pack(&w_f32);
            let w_dec = int4.unpack_all(&w_raw);
            let x_f32: Vec<f32> = (0..1024).map(|_| rng.draw() * 0.5).collect();
            let x_in = Tensor::f32(vec![1, 1024], x_f32);
            let want = run(
                &g,
                &[Tensor::f32(vec![256, 1024], w_dec)],
                0,
                std::slice::from_ref(&x_in),
            )
            .unwrap();

            let got = eval(plan, &Weight::Packed(int4, w_raw), &x_in);
            let (got_f, want_f) = unpack_output(&got, &want[0], y_bf16);
            let cos = cosine_f32(&got_f, &want_f);
            let diff = max_abs_diff(&got_f, &want_f);
            assert!(
                cos > 0.9999 && diff < 0.05,
                "int4 warps={warps} y_bf16={y_bf16}: cos={cos} max_abs={diff}"
            );
        }
    });
}
