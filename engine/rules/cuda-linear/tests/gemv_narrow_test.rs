//! CUDA tests for BF16 k64/k128 and narrow quantized GEMV.

use tessera_cuda_linear as _;
use tessera_device_linear as _;
use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::Asked;
use tessera_graph::DimName::Rows;
use tessera_graph::{Act, DType, Dim, E8M0, Graph, Op, Stage};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{BF16_FORM, Load as Stored, Site, named};
use tessera_lower::{Device, Limits, Pins, Plan, Platform, Shape, Source, Weight, lower};
use tessera_run::open;
use tessera_run::overrides::{Overrides, Pending, entry as override_entry};
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::{linear, with_stage};
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

fn gb10_plat() -> Platform {
    Platform {
        backend: "cuda".into(),
        arch: "sm_121a".into(),
        name: "NVIDIA GB10".into(),
        units: 48,
        bandwidth: 273e9,
        ..Platform::host(Limits {
            group_bytes: 48 * 1024,
            dynamic_group_bytes: 99 * 1024,
            ..Limits::assumed()
        })
    }
}

fn entry_of(step: &tessera_lower::Step) -> &str {
    match step.kernel.source() {
        Source::Fixed { entry, .. } => entry,
        _ => panic!("expected fixed source, got {}", step.kernel.name()),
    }
}

fn io_tag(x_bf16: bool, y_bf16: bool) -> &'static str {
    match (x_bf16, y_bf16) {
        (false, false) => "f32_f32",
        (false, true) => "f32_bf16",
        (true, false) => "bf16_f32",
        (true, true) => "bf16_bf16",
    }
}

fn build_graph(k: u64, n: u64, x_bf16: bool, act: Option<Act>, gated: bool) -> Graph {
    let mut g = linear(&[Dim::bounded(Rows, 64)], k, n);
    if x_bf16 {
        g.entries[0].inputs[0].ty.dtype = DType::Bf16;
        g.nodes
            .iter_mut()
            .filter(|nd| matches!(nd.op, Op::Input { port: 0, .. }))
            .for_each(|nd| nd.ty.dtype = DType::Bf16);
    }
    if let Some(a) = act {
        g = with_stage(g, Stage::Act(a), None);
        if gated {
            let ty = g.nodes[g.entries[0].outputs[0].node.0 as usize].ty.clone();
            g = with_stage(g, Stage::Mul, Some(ty));
        }
    }
    g
}

fn pack_x(x: Vec<f32>, bf16: bool) -> (Tensor, Tensor) {
    let shape = vec![1, x.len()];
    if !bf16 {
        return (Tensor::f32(shape.clone(), x.clone()), Tensor::f32(shape, x));
    }
    let raw = BF16_FORM.pack(&x);
    (
        Tensor::from_bytes(shape.clone(), DType::Bf16, &raw),
        Tensor::f32(shape, BF16_FORM.unpack_all(&raw)),
    )
}

type EvalFn = Box<dyn Fn(Plan, &Weight, &[Tensor]) -> Tensor>;

fn cuda_runner() -> Option<(Platform, EvalFn)> {
    if picked() != Some(Backend::Cuda) {
        return None;
    }
    let settings = runs()
        .into_iter()
        .find(|s| s.gpu() == Some(Backend::Cuda))?;
    let probe = lower(
        &linear(&[Dim::bounded(Rows, 64)], 64, 64),
        0,
        &[(Rows, 1)],
        &Device::guess(&settings),
    )
    .ok()?;
    let plat = open(probe, &settings).ok()?.platform();
    let eval = move |plan: Plan, w: &Weight, ins: &[Tensor]| -> Tensor {
        let mut exe = open(plan, &settings).unwrap();
        exe.load_weight(0, w).unwrap();
        let views: Vec<_> = ins.iter().map(Tensor::view).collect();
        exe.run(&views).unwrap().into_iter().next().unwrap()
    };
    Some((plat, Box::new(eval)))
}

type Case<'a> = (
    &'static dyn Stored,
    u64,
    u64,
    bool,
    bool,
    Option<Act>,
    bool,
    Option<&'a str>,
    &'a str,
);

fn check_case(
    eval: &dyn Fn(Plan, &Weight, &[Tensor]) -> Tensor,
    plat: &Platform,
    (form, n, k, x_bf16, y_bf16, act, gated, favor, want_entry): Case<'_>,
    rng: &mut Noise,
) {
    let pins = Pins::default().pin("w", form);
    let pins = if y_bf16 {
        pins.outputs(BF16_FORM)
    } else {
        pins
    };
    let mut dev = Device::default().on(plat.clone()).pinned(pins);
    if let Some(rule) = favor {
        dev = dev.favoring(rule);
    }
    let g = build_graph(k, n, x_bf16, act, gated);
    let plan = lower(&g, 0, &[(Rows, 1)], &dev).unwrap();
    assert_eq!(
        (plan.steps.len(), entry_of(&plan.steps[0])),
        (1, want_entry)
    );
    let (nu, ku) = (n as usize, k as usize);
    let w_raw = form.pack(&(0..nu * ku).map(|_| rng.draw() * 0.25).collect::<Vec<_>>());
    let ref_w = [Tensor::f32(vec![nu, ku], form.unpack_all(&w_raw))];
    let (x_gpu, x_ref) = pack_x((0..ku).map(|_| rng.draw() * 0.5).collect(), x_bf16);
    let (mut gpu_ins, mut ref_ins) = (vec![x_gpu], vec![x_ref]);
    if gated {
        let o = Tensor::f32(vec![1, nu], (0..nu).map(|_| rng.draw() * 0.5).collect());
        gpu_ins.push(o.clone());
        ref_ins.push(o);
    }
    let want = run(&build_graph(k, n, false, act, gated), &ref_w, 0, &ref_ins).unwrap();
    let got = eval(plan, &Weight::Packed(form, w_raw), &gpu_ins);
    let got_f = got.floats().unwrap();
    let want_f = if y_bf16 {
        BF16_FORM.roundtrip(want[0].floats().unwrap())
    } else {
        want[0].floats().unwrap().to_vec()
    };
    assert!(max_abs_diff(got_f, &want_f) < if y_bf16 { 0.05 } else { 1e-3 });
    if nu > 1 {
        assert!(cosine_f32(got_f, &want_f) > 0.9999);
    }
}

fn run_selection(plat: &Platform) {
    let (mxfp8, int4) = (named("mxfp8").unwrap(), named("int4_g32").unwrap());
    let grid = |across, threads| {
        Some(Shape::Grid {
            across,
            down: 1,
            threads,
        })
    };
    for x_bf16 in [false, true] {
        let io = io_tag(x_bf16, false);
        let k64 = format!("cuda_gemv_bf16_k64_w4_{io}");
        for (n, k, act, gated, want, shp) in [
            (10240u64, 320u64, None, false, k64.as_str(), grid(640, 128)),
            (
                10240,
                320,
                Some(Act::Sigmoid),
                true,
                k64.as_str(),
                grid(640, 128),
            ),
            (2560, 640, None, false, "tessera_gemv_bf16", grid(320, 256)),
            (320, 10240, None, false, "tessera_gemv_bf16", grid(40, 256)),
        ] {
            let dev = Device::default()
                .on(plat.clone())
                .pinned(Pins::default().pin("w", BF16_FORM));
            let plan = lower(
                &build_graph(k, n, x_bf16, act, gated),
                0,
                &[(Rows, 1)],
                &dev,
            )
            .unwrap();
            assert_eq!(plan.steps.len(), 1);
            assert_eq!(entry_of(&plan.steps[0]), want);
            assert_eq!(plan.steps[0].kernel.shape(), shp);
        }
        for (form, pfx) in [
            (mxfp8, "cuda_gemv_mxfp8_narrow"),
            (int4, "cuda_gemv_int4_narrow"),
        ] {
            for (n, k, w) in [
                (320u64, 10240u64, 8usize),
                (4, 10240, 16),
                (48, 2560, 8),
                (512, 2560, 8),
                (640, 2560, 8),
                (3, 1056, 8),
            ] {
                let dev = Device::default()
                    .on(plat.clone())
                    .pinned(Pins::default().pin("w", form));
                let plan = lower(
                    &build_graph(k, n, x_bf16, None, false),
                    0,
                    &[(Rows, 1)],
                    &dev,
                )
                .unwrap();
                assert_eq!(entry_of(&plan.steps[0]), format!("{pfx}_w{w}_{io}"));
                assert_eq!(plan.steps[0].kernel.shape(), grid(n as usize, w * 32));
            }
        }
    }
}

fn run_abi_isolation(plat: &Platform) {
    let root = tessera_testkit::scratch(&format!("gn-abi-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let ov: Overrides<String> = Overrides::new(root.clone(), Backend::Cuda);

    for (form_name, legacy, pfx) in [
        ("mxfp8", "tessera_gemv_mxfp8", "cuda_gemv_mxfp8_narrow"),
        ("int4_g32", "tessera_gemv_int4", "cuda_gemv_int4_narrow"),
    ] {
        let form = named(form_name).unwrap();
        std::fs::write(ov.path(legacy), "// wide").unwrap();
        std::fs::write(ov.path(&format!("{pfx}_w8_f32_f32")), "// narrow").unwrap();
        for (n, k, w, xb, yb) in [
            (320u64, 2560u64, 8usize, false, false),
            (320, 2560, 8, false, true),
            (320, 2560, 8, true, false),
            (320, 2560, 8, true, true),
            (4, 10240, 16, false, false),
            (4, 10240, 16, true, true),
        ] {
            let mut pins = Pins::default().pin("w", form);
            if yb {
                pins = pins.outputs(BF16_FORM);
            }
            let dev = Device::default().on(plat.clone()).pinned(pins);
            let plan = lower(&build_graph(k, n, xb, None, false), 0, &[(Rows, 1)], &dev).unwrap();
            let src = plan.steps[0].kernel.source();
            let key = override_entry(&src);
            assert_eq!(key, format!("{pfx}_w{w}_{}", io_tag(xb, yb)));
            assert_ne!(ov.path(key), ov.path(legacy));
            let hit = matches!(
                ov.scan(key, false, || String::from("stock")),
                Some(Pending::Compile { .. })
            );
            assert_eq!(hit, w == 8 && !xb && !yb);
        }
    }
    let _ = std::fs::remove_dir_all(&root);
}

fn run_cuda_parity(plat: &Platform, eval: &dyn Fn(Plan, &Weight, &[Tensor]) -> Tensor) {
    let mut rng = Noise(0xBF16_6480);

    // BF16 k64 sub-warp and k128 tail across IO and epilogues.
    for (n, k, xb, yb, act, gated, k64) in [
        (1u64, 64u64, false, false, None, false, true),
        (3, 192, true, false, None, false, true),
        (7, 320, false, true, None, false, true),
        (13, 448, true, true, None, false, true),
        (10240, 320, false, false, Some(Act::Sigmoid), true, true),
        (10240, 320, true, false, Some(Act::Sigmoid), true, true),
        (19, 320, false, false, Some(Act::Silu), false, true),
        (19, 320, true, true, Some(Act::Sigmoid), false, true),
        (19, 320, false, false, Some(Act::Tanh), false, true),
        (19, 320, false, true, Some(Act::Tanh), true, true),
        (1, 128, false, false, None, false, false),
        (7, 384, true, false, None, false, false),
        (17, 640, false, true, None, false, false),
        (2560, 640, false, false, None, false, false),
        (2560, 640, true, true, None, false, false),
        (65, 640, false, false, Some(Act::Silu), false, false),
        (65, 640, true, false, Some(Act::Sigmoid), true, false),
        (65, 640, false, true, Some(Act::Tanh), true, false),
    ] {
        let want = if k64 {
            format!("cuda_gemv_bf16_k64_w4_{}", io_tag(xb, yb))
        } else {
            "tessera_gemv_bf16".to_string()
        };
        let favor = (n < 1024).then_some(if k64 { "cuda_gemv_narrow" } else { "fast_gemv" });
        let case = (BF16_FORM, n, k, xb, yb, act, gated, favor, want.as_str());
        check_case(eval, plat, case, &mut rng);
    }

    // Narrow MXFP8 and INT4_G32 parity, byte-tail, w8/w16, and epilogues.
    let (mxfp8, int4) = (named("mxfp8").unwrap(), named("int4_g32").unwrap());
    for (form, pfx) in [
        (mxfp8, "cuda_gemv_mxfp8_narrow"),
        (int4, "cuda_gemv_int4_narrow"),
    ] {
        for (n, k, xb, yb, act, gated, w) in [
            (1u64, 1024u64, false, false, None, false, 8usize),
            (1, 1056, false, false, None, false, 8),
            (3, 1056, true, false, None, false, 8),
            (5, 1024, false, true, None, false, 8),
            (4, 10240, false, false, None, false, 16),
            (4, 10240, true, true, None, false, 16),
            (48, 2560, true, false, Some(Act::Sigmoid), false, 8),
            (320, 10240, false, false, None, false, 8),
            (320, 10240, true, true, None, false, 8),
            (640, 2560, true, false, Some(Act::Silu), false, 8),
            (37, 1056, false, false, Some(Act::Tanh), false, 8),
            (37, 1056, false, false, Some(Act::Sigmoid), true, 8),
            (37, 1056, true, true, Some(Act::Tanh), true, 8),
        ] {
            let want = format!("{pfx}_w{w}_{}", io_tag(xb, yb));
            let case = (form, n, k, xb, yb, act, gated, None, want.as_str());
            check_case(eval, plat, case, &mut rng);
        }
    }

    // Extreme F32/BF16 range checks without overflow or flush-to-zero.
    let sub_f16 = f32::from_bits(0x3300_0000);
    for form in [mxfp8, int4] {
        for (n, k, xb) in [
            (4usize, 4096usize, false),
            (3, 1056, true),
            (48, 2560, false),
        ] {
            let mut w_f32 = vec![0.0f32; n * k];
            for r in 0..n {
                (w_f32[r * k], w_f32[r * k + k - 1]) = (0.5, 0.25);
            }
            let w_raw = form.pack(&w_f32);
            let ref_w = [Tensor::f32(vec![n, k], form.unpack_all(&w_raw))];
            let ref_g = build_graph(k as u64, n as u64, false, None, false);
            let dev = Device::default()
                .on(plat.clone())
                .pinned(Pins::default().pin("w", form));
            let g = build_graph(k as u64, n as u64, xb, None, false);
            let plan = lower(&g, 0, &[(Rows, 1)], &dev).unwrap();
            assert!(entry_of(&plan.steps[0]).contains("_narrow_"));
            for val in [131072.0f32, sub_f16, 1.0e38] {
                let mut x_f32 = vec![0.0f32; k];
                (x_f32[0], x_f32[k - 1]) = (val, val);
                let (x_in, ref_x) = pack_x(x_f32, xb);
                let want = run(&ref_g, &ref_w, 0, &[ref_x]).unwrap();
                let got = eval(plan.clone(), &Weight::Packed(form, w_raw.clone()), &[x_in]);
                let (got_f, want_f) = (got.floats().unwrap(), want[0].floats().unwrap());
                assert!(got_f.iter().all(|v| v.is_finite() && *v != 0.0));
                assert!(max_abs_diff(got_f, want_f) / want_f[0].abs() < 1e-5);
            }
        }
    }
}

fn check_bf16_pin(plat: &Platform) {
    let (mxfp8, int4) = (named("mxfp8").unwrap(), named("int4_g32").unwrap());
    let cases: [(&'static dyn Stored, u64, u64, Act, bool, &str); 6] = [
        (BF16_FORM, 32, 64, Act::Silu, false, "cuda_gemv_narrow"),
        (BF16_FORM, 32, 64, Act::Sigmoid, true, "cuda_gemv_narrow"),
        (mxfp8, 32, 1056, Act::Silu, false, "cuda_gemv_narrow"),
        (int4, 32, 1056, Act::Sigmoid, true, "cuda_gemv_narrow"),
        (BF16_FORM, 2560, 640, Act::Silu, false, "fast_gemv"),
        (BF16_FORM, 2560, 640, Act::Sigmoid, true, "fast_gemv"),
    ];
    for (form, n, k, act, gated, rule) in cases {
        let g = build_graph(k, n, false, Some(act), gated);
        let pins = Pins::default().pin("w", form).site(Site::Matmul, BF16_FORM);
        let dev = Device::default().on(plat.clone()).pinned(pins);
        for d in [dev.clone(), dev.favoring(rule)] {
            let plan = lower(&g, 0, &[(Rows, 1)], &d).unwrap();
            assert!(plan.steps.len() > 1 || plan.steps.iter().all(|s| s.rule != rule));
        }
    }
    // Scale(1.0) on BF16 matmul keeps BF16 rounding.
    let g_sc = with_stage(
        with_stage(
            linear(&[Dim::bounded(Rows, 64)], 64, 32),
            Stage::Scale(1.0),
            None,
        ),
        Stage::Softmax,
        None,
    );
    let pins_sc = Pins::all(BF16_FORM).site(Site::Matmul, BF16_FORM);
    let dev_sc = Device::default().on(plat.clone()).pinned(pins_sc.clone());
    for d in [
        dev_sc.clone(),
        dev_sc.clone().favoring("cuda_gemv_narrow"),
        dev_sc.clone().without("lanes").favoring("cuda_gemv_narrow"),
    ] {
        let plan = lower(&g_sc, 0, &[(Rows, 1)], &d).unwrap();
        assert_eq!(plan.steps[0].write.form.name(), "bf16");
    }
    if let Some((cuda_plat, eval)) = cuda_runner() {
        let g = build_graph(64, 32, false, Some(Act::Silu), false);
        let dev = Device::default()
            .on(cuda_plat.clone())
            .pinned(pins_sc.clone())
            .favoring("cuda_gemv_narrow");
        let plan = lower(&g, 0, &[(Rows, 1)], &dev).unwrap();
        assert!(plan.steps.len() > 1 || plan.steps.iter().all(|s| s.rule != "cuda_gemv_narrow"));
        let (mut w_f32, mut x_f32) = (vec![0.0f32; 32 * 64], vec![0.0f32; 64]);
        (w_f32[0], w_f32[1], w_f32[64], x_f32[0], x_f32[1]) = (1.0, 1.0 / 512.0, 1.0, 1.0, 1.0);
        let w = Weight::Packed(BF16_FORM, BF16_FORM.pack(&w_f32));
        let got = eval(plan, &w, &[Tensor::f32(vec![1, 64], x_f32.clone())]);
        assert!((got.floats().unwrap()[0] - 1.0 / (1.0 + (-1.0f32).exp())).abs() < 1e-5);
        // Default plan keeps BF16 rounding before Scale/Softmax.
        let dev_live = Device::default().on(cuda_plat).pinned(pins_sc);
        for d in [dev_live.clone(), dev_live.favoring("cuda_gemv_narrow")] {
            let plan_sc = lower(&g_sc, 0, &[(Rows, 1)], &d).unwrap();
            assert_eq!(plan_sc.steps[0].write.form.name(), "bf16");
            let out = eval(plan_sc, &w, &[Tensor::f32(vec![1, 64], x_f32.clone())]);
            let ys = out.floats().unwrap();
            assert!((ys[0] - ys[1]).abs() < 1e-6);
        }
    }
}

#[test]
fn gb10_gemv_selection() {
    run_selection(&gb10_plat());
}

#[test]
fn narrow_abi_isolation() {
    run_abi_isolation(&gb10_plat());
}

#[test]
fn gemv_cuda_parity() {
    if let Some((plat, eval)) = cuda_runner() {
        run_cuda_parity(&plat, &*eval);
    }
}

#[test]
fn pinned_bf16_intermediate() {
    check_bf16_pin(&gb10_plat());
}

#[test]
fn turing_k640_fallback() {
    let limits = Limits {
        group_bytes: 48 * 1024,
        ..Limits::assumed()
    };
    let sm75 = Platform::new(Asked {
        limits,
        units: 40,
        bandwidth: 320e9,
        integrated: false,
        memory: 16 << 30,
        backend: "cuda",
        arch: "sm_75".into(),
        name: "NVIDIA T4".into(),
        driver: String::new(),
    });
    assert!(sm75.tabled() && sm75.bf16_tile().is_none());
    for (xb, yb) in [(false, false), (false, true), (true, false), (true, true)] {
        let mut pins = Pins::default().pin("w", BF16_FORM);
        if yb {
            pins = pins.outputs(BF16_FORM);
        }
        let dev = Device::default().on(sm75.clone()).pinned(pins);
        let g = build_graph(640, 2560, xb, None, false);
        for d in [dev.clone(), dev.favoring("fast_gemv")] {
            let plan = lower(&g, 0, &[(Rows, 1)], &d).unwrap();
            for step in &plan.steps {
                assert_ne!(step.rule, "fast_gemv");
                assert_ne!(step.kernel.name(), "fast_gemv_bf16");
                if let Source::Fixed { entry, text, .. } = step.kernel.source() {
                    assert_ne!(entry, "tessera_gemv_bf16");
                    assert!(!text[Backend::Cuda].contains("f32x2_to_f16x2"));
                }
            }
        }
    }
    // Sub-warp BF16 k64 stays eligible on sm_75.
    let dev = Device::default()
        .on(sm75)
        .pinned(Pins::default().pin("w", BF16_FORM).outputs(BF16_FORM));
    let plan = lower(
        &build_graph(320, 10240, false, None, false),
        0,
        &[(Rows, 1)],
        &dev,
    )
    .unwrap();
    assert_eq!(entry_of(&plan.steps[0]), "cuda_gemv_bf16_k64_w4_f32_bf16");
    if let Source::Fixed { text, .. } = plan.steps[0].kernel.source() {
        assert!(text[Backend::Cuda].contains("gn_store_y"));
    }
}

#[test]
fn mxfp8_scale_edges() {
    let mxfp8 = named("mxfp8").unwrap();
    let Some((plat, eval)) = cuda_runner() else {
        return;
    };
    let (want_zero, want_max) = (f32::from(E8M0(0)), f32::from(E8M0(254)));
    assert_eq!(want_zero.to_bits(), 0x0040_0000);
    assert!(want_max.is_finite());
    assert!(f32::from(E8M0(255)).is_nan());
    for k in [1024usize, 1056] {
        let (n, nb) = (6usize, k / 32);
        let mut raw = vec![0u8; n * nb * 33];
        for r in 0..n {
            for b in 0..nb {
                raw[(r * nb + b) * 33] = 127;
            }
        }
        // Test E8M0 scale bytes 0, 254, and 255.
        for (idx, (scale, all_ones)) in [(0u8, false), (254, false), (255, true)]
            .into_iter()
            .enumerate()
        {
            for (row, blk) in [(idx, 0usize), (idx + 3, nb - 1)] {
                let off = (row * nb + blk) * 33;
                raw[off] = scale;
                let fill = if all_ones { 32 } else { 1 };
                for j in 0..fill {
                    raw[off + 1 + j] = 0x38;
                }
            }
        }
        let x = Tensor::f32(vec![1, k], vec![1.0f32; k]);
        for yb in [false, true] {
            let mut pins = Pins::default().pin("w", mxfp8);
            if yb {
                pins = pins.outputs(BF16_FORM);
            }
            let dev = Device::default().on(plat.clone()).pinned(pins);
            let g = build_graph(k as u64, n as u64, false, None, false);
            let plan = lower(&g, 0, &[(Rows, 1)], &dev).unwrap();
            assert!(entry_of(&plan.steps[0]).starts_with("cuda_gemv_mxfp8_narrow_"));
            let got = eval(
                plan,
                &Weight::Packed(mxfp8, raw.clone()),
                std::slice::from_ref(&x),
            );
            let ys = got.floats().unwrap();
            for off in [0usize, 3] {
                assert_eq!(ys[off].to_bits(), want_zero.to_bits());
                assert_eq!(ys[off + 1].to_bits(), want_max.to_bits());
                assert!(ys[off + 1].is_finite());
                assert!(ys[off + 2].is_nan());
            }
        }
    }
}
