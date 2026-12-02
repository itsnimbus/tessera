//! Lowering, parity, edge-case, and benchmark tests for `mxfp8_k32`.

use tessera_cuda_linear as _;
use tessera_kernels as _;
use tessera_linear as _;

use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::{Asked, Platform};
use tessera_graph::DimName::Rows;
use tessera_graph::{Act, DType, Dim, DimExpr, Graph, PathSeg, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored, named};
use tessera_lower::{Compute, Device, Limits, Pins, Settings, explain, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::{EntryKind, Linear, Model, Port, Role};

fn cuda_platform(arch: &str, name: &str) -> Platform {
    Platform::new(Asked {
        backend: "cuda",
        arch: arch.into(),
        name: name.into(),
        driver: String::new(),
        limits: Limits {
            lanes: 32,
            group_bytes: 48 * 1024,
            ..Limits::assumed()
        },
        units: 48,
        bandwidth: 273e9,
        integrated: false,
        memory: 128 << 30,
    })
}

fn hc_up_graph(hc: u64, h: u64, k: u64, swap_mul: bool, expose_mix_w: bool) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 2048)]);
    let rows: DimExpr = Rows.into();
    let up = Linear::of(m.weight(
        &[PathSeg::Field("up".into())],
        TensorType::new(vec![(hc * h).into(), k.into()], DType::F32),
    ));
    let [down, hn] = m.entry(
        EntryKind::Forward,
        [
            Port {
                role: Role::Logits,
                ty: TensorType::new(vec![rows.clone(), k.into()], DType::F32),
            },
            Port {
                role: Role::Logits,
                ty: TensorType::new(vec![rows.clone(), (hc * h).into()], DType::F32),
            },
        ],
    );
    let mix_w = down.matmul(&up).act(Act::Sigmoid);
    let prod = if swap_mul {
        mix_w.mul(&hn)
    } else {
        hn.mul(&mix_w)
    };
    let out = prod.reshape(vec![rows, hc.into(), h.into()]).mean(1);
    if expose_mix_w {
        m.finish([(Role::Logits, &out), (Role::Logits, &mix_w)])
    } else {
        m.finish([(Role::Logits, &out)])
    }
}

fn mm_graph(n: u64, k: u64) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 4096)]);
    let rows: DimExpr = Rows.into();
    let w = Linear::of(m.weight(
        &[PathSeg::Field("w".into())],
        TensorType::new(vec![n.into(), k.into()], DType::F32),
    ));
    let [x] = m.entry(
        EntryKind::Forward,
        [Port {
            role: Role::Logits,
            ty: TensorType::new(vec![rows, k.into()], DType::F32),
        }],
    );
    let out = x.matmul(&w);
    m.finish([(Role::Logits, &out)])
}

fn cuda_live() -> Option<Settings> {
    if picked() != Some(Backend::Cuda) {
        return None;
    }
    let settings = runs()
        .into_iter()
        .find(|s| s.gpu() == Some(Backend::Cuda))?;
    let probe = lower(
        &mm_graph(16, 32),
        0,
        &[(Rows, 1)],
        &Device::guess(&settings),
    )
    .ok()?;
    let platform = open(probe, &settings).ok()?.platform();
    platform.bf16_tile()?;
    Some(settings)
}

#[allow(clippy::too_many_arguments)]
fn check_hc_up(
    settings: &Settings,
    m: usize,
    hc: u64,
    h: u64,
    k: u64,
    compute: Compute,
    act_bf16: bool,
    swap_mul: bool,
) {
    let seed = 100 + m as u64 + k;
    let mx8 = named("mxfp8").expect("mxfp8 form");
    let act_form: &'static dyn Stored = if act_bf16 { BF16_FORM } else { F32_FORM };
    let g = hc_up_graph(hc, h, k, swap_mul, false);
    let pins = Pins::all(act_form).pin("up", mx8);
    let dev = Device::guess(settings).pinned(pins).with_compute(compute);
    let plan = lower(&g, 0, &[(Rows, m as u64)], &dev).expect("lower hc_up");
    assert_eq!(
        plan.steps.len(),
        1,
        "expected single fused step for m={m} hc={hc} h={h} k={k}, got {:?}\n{:#?}",
        plan.steps
            .iter()
            .map(|s| (s.rule, s.kernel.name()))
            .collect::<Vec<_>>(),
        explain(&g, 0, &[(Rows, m as u64)], &dev).unwrap()
    );
    assert_eq!(plan.steps[0].rule, "cuda_hc_up_mix_mxfp8");

    let mut rng = Noise(seed);
    let down_raw: Vec<f32> = (0..m * k as usize).map(|_| rng.draw() * 0.5).collect();
    let hn_raw: Vec<f32> = (0..m * (hc * h) as usize)
        .map(|_| rng.draw() * 0.5)
        .collect();
    let up_raw: Vec<f32> = (0..(hc * h * k) as usize)
        .map(|_| rng.draw() * 0.25)
        .collect();
    let down_t = Tensor::f32(vec![m, k as usize], act_form.roundtrip(&down_raw));
    let hn_t = Tensor::f32(vec![m, (hc * h) as usize], act_form.roundtrip(&hn_raw));
    let up_t = Tensor::f32(vec![(hc * h) as usize, k as usize], mx8.roundtrip(&up_raw));

    let ref_out = run(
        &g,
        std::slice::from_ref(&up_t),
        0,
        &[down_t.clone(), hn_t.clone()],
    )
    .expect("interp hc_up")
    .remove(0);

    let mut runner = open(plan, settings).expect("open hc_up");
    runner.load(0, up_t.view()).expect("load up");
    let gpu_out = runner
        .run(&[down_t.view(), hn_t.view()])
        .expect("run hc_up")
        .remove(0);

    let r = ref_out.floats().unwrap();
    let got = gpu_out.floats().unwrap();
    let max_abs = max_abs_diff(r, got);
    let cos = cosine_f32(r, got);
    let (tol_abs, tol_cos) = if m >= 2 && compute == Compute::Bf16 {
        (0.05, 0.995)
    } else if act_bf16 {
        (0.02, 0.999)
    } else {
        (1e-4, 0.999999)
    };
    assert!(
        max_abs <= tol_abs && cos >= tol_cos,
        "hc_up mismatch m={m} hc={hc} h={h} k={k} compute={compute:?} bf16={act_bf16}: max_abs={max_abs:e} cos={cos:.6}"
    );
}

fn check_mm_k32(
    settings: &Settings,
    m: usize,
    n: u64,
    k: u64,
    compute: Compute,
    act_bf16: bool,
    seed: u64,
) {
    let mx8 = named("mxfp8").expect("mxfp8 form");
    let act_form: &'static dyn Stored = if act_bf16 { BF16_FORM } else { F32_FORM };
    let g = mm_graph(n, k);
    let pins = Pins::all(act_form).pin("w", mx8);
    let dev = Device::guess(settings).pinned(pins).with_compute(compute);
    let plan = lower(&g, 0, &[(Rows, m as u64)], &dev).expect("lower mm");
    assert_eq!(
        plan.steps.len(),
        1,
        "expected single step for m={m} n={n} k={k}, got {:?}",
        plan.steps
            .iter()
            .map(|s| (s.rule, s.kernel.name()))
            .collect::<Vec<_>>()
    );
    assert_eq!(
        plan.steps[0].rule, "cuda_mm_mxfp8_k32",
        "expected cuda_mm_mxfp8_k32 for m={m} n={n} k={k}, got {}",
        plan.steps[0].rule
    );

    let mut rng = Noise(seed);
    let x_raw: Vec<f32> = (0..m * k as usize).map(|_| rng.draw() * 0.5).collect();
    let w_raw: Vec<f32> = (0..(n * k) as usize).map(|_| rng.draw() * 0.25).collect();
    let x_t = Tensor::f32(vec![m, k as usize], act_form.roundtrip(&x_raw));
    let w_t = Tensor::f32(vec![n as usize, k as usize], mx8.roundtrip(&w_raw));

    let ref_out = run(
        &g,
        std::slice::from_ref(&w_t),
        0,
        std::slice::from_ref(&x_t),
    )
    .expect("interp mm")
    .remove(0);

    let mut runner = open(plan, settings).expect("open mm");
    runner.load(0, w_t.view()).expect("load w");
    let gpu_out = runner.run(&[x_t.view()]).expect("run mm").remove(0);

    let r = ref_out.floats().unwrap();
    let got = gpu_out.floats().unwrap();
    let max_abs = max_abs_diff(r, got);
    let cos = cosine_f32(r, got);
    let (tol_abs, tol_cos) = if m >= 2 && compute == Compute::Bf16 {
        (0.25, 0.995)
    } else if act_bf16 {
        (0.05, 0.999)
    } else {
        (1e-4, 0.999999)
    };
    assert!(
        max_abs <= tol_abs && cos >= tol_cos,
        "mm_k32 mismatch m={m} n={n} k={k} compute={compute:?} bf16={act_bf16}: max_abs={max_abs:e} cos={cos:.6}"
    );
}

fn check_select_guards() {
    let settings = Settings::default();
    let mx8 = named("mxfp8").expect("mxfp8 form");
    let gb10 = cuda_platform("sm_121", "NVIDIA GB10");
    let sm75 = cuda_platform("sm_75", "NVIDIA T4");
    let g_hc = hc_up_graph(4, 64, 320, false, false);
    let g_mm = mm_graph(256, 320);

    for act in [F32_FORM, BF16_FORM] {
        let pins = Pins::all(act).pin("up", mx8).pin("w", mx8);
        for compute in [Compute::Exact, Compute::Bf16] {
            let dev_gb10 = Device::guess(&settings)
                .on(gb10.clone())
                .pinned(pins.clone())
                .with_compute(compute);
            let dev_sm75 = Device::guess(&settings)
                .on(sm75.clone())
                .pinned(pins.clone())
                .with_compute(compute);
            for m in [1u64, 3, 64] {
                let p_hc = lower(&g_hc, 0, &[(Rows, m)], &dev_gb10).expect("gb10 hc");
                assert_eq!(p_hc.steps.len(), 1);
                assert_eq!(p_hc.steps[0].rule, "cuda_hc_up_mix_mxfp8");
                let p_mm = lower(&g_mm, 0, &[(Rows, m)], &dev_gb10).expect("gb10 mm");
                assert_eq!(p_mm.steps.len(), 1);
                assert_eq!(p_mm.steps[0].rule, "cuda_mm_mxfp8_k32");

                if let Ok(p) = lower(&g_hc, 0, &[(Rows, m)], &dev_sm75) {
                    assert!(p.steps.iter().all(|s| s.rule != "cuda_hc_up_mix_mxfp8"));
                }
                if let Ok(p) = lower(&g_mm, 0, &[(Rows, m)], &dev_sm75) {
                    assert!(p.steps.iter().all(|s| s.rule != "cuda_mm_mxfp8_k32"));
                }
            }
        }
    }

    let dev = Device::guess(&settings)
        .on(gb10)
        .pinned(Pins::all(F32_FORM).pin("up", mx8).pin("w", mx8))
        .with_compute(Compute::Bf16);

    // Multi-consumer mix_w must not fuse.
    let g_exposed = hc_up_graph(4, 64, 320, false, true);
    let p_exp = lower(&g_exposed, 0, &[(Rows, 3)], &dev).expect("lower exposed");
    assert!(p_exp.steps.iter().all(|s| s.rule != "cuda_hc_up_mix_mxfp8"));

    // K % 256 == 0 must skip both K32 rules.
    let g_mm256 = mm_graph(2560, 256);
    let g_hc512 = hc_up_graph(4, 64, 512, false, false);
    for m in [1u64, 3, 64] {
        let p_mm = lower(&g_mm256, 0, &[(Rows, m)], &dev).expect("lower mm256");
        assert!(p_mm.steps.iter().all(|s| s.rule != "cuda_mm_mxfp8_k32"));
        let p_hc = lower(&g_hc512, 0, &[(Rows, m)], &dev).expect("lower hc512");
        assert!(p_hc.steps.iter().all(|s| s.rule != "cuda_hc_up_mix_mxfp8"));
    }
}

fn check_edges(settings: &Settings) {
    let mx8 = named("mxfp8").expect("mxfp8 form");
    let g = mm_graph(32, 96);
    let pins = Pins::all(F32_FORM).pin("w", mx8);
    for &(m, compute) in &[
        (1usize, Compute::Exact),
        (32, Compute::Bf16),
        (129, Compute::Bf16),
    ] {
        let dev = Device::guess(settings)
            .pinned(pins.clone())
            .with_compute(compute);
        let plan = lower(&g, 0, &[(Rows, m as u64)], &dev).expect("lower edge");
        assert_eq!(plan.steps[0].rule, "cuda_mm_mxfp8_k32");

        // Large finite values must not overflow or produce NaN.
        let x_big = Tensor::f32(vec![m, 96], vec![131072.0f32; m * 96]);
        let w_unit = Tensor::f32(vec![32, 96], mx8.roundtrip(&vec![0.5f32; 32 * 96]));
        let mut runner = open(plan, settings).expect("open edge");
        runner.load(0, w_unit.view()).expect("load w");
        let out_big = runner.run(&[x_big.view()]).expect("run big").remove(0);
        let vals = out_big.floats().unwrap();
        assert!(
            vals.iter().all(|v| v.is_finite()),
            "m={m} non-finite output"
        );
        let want = 96.0 * 131072.0 * 0.5;
        let rel = (vals[0] - want).abs() / want;
        assert!(rel < 0.05, "m={m} got={} want={want}", vals[0]);

        // Row 0 NaN must not poison row 1.
        let mut x_nan_v = vec![1.0f32; m * 96];
        x_nan_v[7] = f32::NAN;
        let x_nan = Tensor::f32(vec![m, 96], x_nan_v);
        let out_nan = runner.run(&[x_nan.view()]).expect("run nan").remove(0);
        let nv = out_nan.floats().unwrap();
        assert!(nv[0].is_nan(), "m={m} expected NaN in row 0, got {}", nv[0]);
        if m > 1 {
            assert!(nv[32].is_finite(), "m={m} row 1 poisoned by row 0 NaN");
        }
    }
}

#[test]
fn hc_up_mxfp8_parity() {
    let Some(settings) = cuda_live() else {
        return;
    };
    for &(m, hc, h, k, compute, bf16, swap) in &[
        (1, 4, 256, 320, Compute::Exact, false, false),
        (1, 4, 256, 320, Compute::Bf16, true, true),
        (3, 4, 256, 320, Compute::Bf16, true, false),
        (4, 4, 48, 96, Compute::Exact, false, true),
        (8, 4, 64, 160, Compute::Bf16, false, false),
        (12, 4, 48, 320, Compute::Bf16, true, false),
        (17, 4, 48, 320, Compute::Bf16, true, false),
        (64, 4, 64, 320, Compute::Bf16, true, false),
        (65, 4, 64, 320, Compute::Bf16, true, false),
        (129, 4, 64, 320, Compute::Bf16, true, false),
        (129, 4, 16, 384, Compute::Bf16, false, true),
        (256, 4, 128, 320, Compute::Bf16, true, false),
        (33, 2, 64, 640, Compute::Bf16, true, false),
        (19, 4, 32, 32, Compute::Exact, false, false),
    ] {
        check_hc_up(&settings, m, hc, h, k, compute, bf16, swap);
    }
    check_hc4_tc_rounding(&settings);
}

fn check_hc4_tc_rounding(settings: &Settings) {
    let mx8 = named("mxfp8").expect("mxfp8 form");
    let (hc, h, k) = (4u64, 64u64, 32u64);
    let g = hc_up_graph(hc, h, k, false, false);
    let pins = Pins::all(BF16_FORM).pin("up", mx8);
    let dev = Device::guess(settings)
        .pinned(pins)
        .with_compute(Compute::Bf16);

    // Exact MXFP8 inputs isolate BF16 rounding flags.
    let down_row: Vec<f32> = (0..k as usize)
        .map(|i| match i % 4 {
            0 => 1.0,
            1 => -0.5,
            2 => 0.0078125,
            _ => 0.25,
        })
        .collect();
    let up_raw: Vec<f32> = (0..(hc * h * k) as usize)
        .map(|i| match (i * 7 + 3) % 5 {
            0 => 1.0,
            1 => -0.5,
            2 => 0.25,
            3 => 0.5,
            _ => -1.0,
        })
        .collect();
    let hn_row: Vec<f32> = (0..(hc * h) as usize)
        .map(|i| 8.0 + ((i % 7) as f32) * 1.25)
        .collect();
    let up_t = Tensor::f32(vec![(hc * h) as usize, k as usize], up_raw);

    let run_rows = |m: usize| -> Vec<f32> {
        let down = down_row.repeat(m);
        let hn = hn_row.repeat(m);
        let down_t = Tensor::f32(vec![m, k as usize], BF16_FORM.roundtrip(&down));
        let hn_t = Tensor::f32(vec![m, (hc * h) as usize], BF16_FORM.roundtrip(&hn));
        let plan = lower(&g, 0, &[(Rows, m as u64)], &dev).expect("lower hc4 round");
        assert_eq!(plan.steps[0].rule, "cuda_hc_up_mix_mxfp8");
        let mut runner = open(plan, settings).expect("open hc4 round");
        runner.load(0, up_t.view()).expect("load up");
        runner
            .run(&[down_t.view(), hn_t.view()])
            .expect("run hc4 round")
            .remove(0)
            .floats()
            .unwrap()
            .to_vec()
    };

    let ref_m1 = run_rows(1);
    for m in [17usize, 65] {
        let got = run_rows(m);
        for row in 0..m {
            let slice = &got[row * h as usize..(row + 1) * h as usize];
            let diff = max_abs_diff(&ref_m1, slice);
            assert!(
                diff <= 1e-4,
                "hc4 rounding drift m={m} row={row}: max_abs={diff:e}"
            );
        }
    }
}

#[test]
fn mm_mxfp8_k32_parity() {
    let Some(settings) = cuda_live() else {
        return;
    };
    for &(m, n, k, compute, bf16) in &[
        (1, 256, 320, Compute::Exact, false),
        (1, 256, 320, Compute::Bf16, true),
        (3, 256, 320, Compute::Bf16, true),
        (4, 48, 96, Compute::Exact, false),
        (8, 64, 160, Compute::Bf16, false),
        (12, 48, 320, Compute::Bf16, true),
        (17, 48, 320, Compute::Bf16, true),
        (64, 128, 320, Compute::Bf16, true),
        (129, 128, 320, Compute::Bf16, true),
        (129, 64, 640, Compute::Bf16, false),
        (256, 256, 320, Compute::Bf16, true),
        (19, 16, 32, Compute::Exact, false),
    ] {
        check_mm_k32(&settings, m, n, k, compute, bf16, 200 + m as u64 + k);
    }
}

#[test]
fn mxfp8_k32_guards() {
    check_select_guards();
}

#[test]
fn mxfp8_k32_edges() {
    let Some(settings) = cuda_live() else {
        return;
    };
    check_edges(&settings);
}

#[test]
#[ignore]
fn bench_qwen38_mxfp8_k32() {
    let Some(settings) = cuda_live() else {
        return;
    };
    let mx8 = named("mxfp8").expect("mxfp8 form");
    let mut rng = Noise(42);

    let time_pair = |tag: &str,
                     g: &Graph,
                     pin_key: &str,
                     w_mx: &Tensor,
                     w_bf: &Tensor,
                     m: usize,
                     ins: &[Tensor]| {
        let dev_mx = Device::guess(&settings)
            .pinned(Pins::all(BF16_FORM).pin(pin_key, mx8))
            .with_compute(Compute::Bf16);
        let dev_bf = Device::guess(&settings)
            .pinned(Pins::all(BF16_FORM))
            .with_compute(Compute::Bf16);
        let plan_mx = lower(g, 0, &[(Rows, m as u64)], &dev_mx).unwrap();
        let plan_bf = lower(g, 0, &[(Rows, m as u64)], &dev_bf).unwrap();
        let names_mx: Vec<_> = plan_mx.steps.iter().map(|s| s.kernel.name()).collect();
        let names_bf: Vec<_> = plan_bf.steps.iter().map(|s| s.kernel.name()).collect();
        let (n_mx, n_bf) = (plan_mx.steps.len(), plan_bf.steps.len());
        let mut r_mx = open(plan_mx, &settings).unwrap();
        let mut r_bf = open(plan_bf, &settings).unwrap();
        r_mx.load(0, w_mx.view()).unwrap();
        r_bf.load(0, w_bf.view()).unwrap();
        let views: Vec<_> = ins.iter().map(Tensor::view).collect();
        r_mx.run(&views).unwrap();
        r_bf.run(&views).unwrap();
        let iters = if m >= 1024 { 50 } else { 300 };
        let us_mx: f64 = (0..n_mx)
            .map(|s| r_mx.repeat(s, iters).unwrap() * 1e6)
            .sum();
        let us_bf: f64 = (0..n_bf)
            .map(|s| r_bf.repeat(s, iters).unwrap() * 1e6)
            .sum();
        println!(
            "{tag} M={m:4}: MXFP8={us_mx:7.2} us {names_mx:?} | BF16={us_bf:7.2} us {names_bf:?} | speedup={:.2}x",
            us_bf / us_mx
        );
    };

    let g_hc = hc_up_graph(4, 2560, 320, false, false);
    let up_raw: Vec<f32> = (0..10240 * 320).map(|_| rng.draw() * 0.25).collect();
    let up_mx = Tensor::f32(vec![10240, 320], mx8.roundtrip(&up_raw));
    let up_bf = Tensor::f32(vec![10240, 320], BF16_FORM.roundtrip(&up_raw));
    for m in [1usize, 3, 4, 8, 16, 1024] {
        let down = Tensor::f32(
            vec![m, 320],
            BF16_FORM.roundtrip(&(0..m * 320).map(|_| rng.draw() * 0.5).collect::<Vec<_>>()),
        );
        let hn = Tensor::f32(
            vec![m, 10240],
            BF16_FORM.roundtrip(&(0..m * 10240).map(|_| rng.draw() * 0.5).collect::<Vec<_>>()),
        );
        time_pair("hc_up", &g_hc, "up", &up_mx, &up_bf, m, &[down, hn]);
    }

    let g_mm = mm_graph(2560, 320);
    let w_raw: Vec<f32> = (0..2560 * 320).map(|_| rng.draw() * 0.25).collect();
    let w_mx = Tensor::f32(vec![2560, 320], mx8.roundtrip(&w_raw));
    let w_bf = Tensor::f32(vec![2560, 320], BF16_FORM.roundtrip(&w_raw));
    for m in [1usize, 3, 4, 8, 16, 1280, 2048] {
        let x = Tensor::f32(
            vec![m, 320],
            BF16_FORM.roundtrip(&(0..m * 320).map(|_| rng.draw() * 0.5).collect::<Vec<_>>()),
        );
        time_pair("shared_down", &g_mm, "w", &w_mx, &w_bf, m, &[x]);
    }
}
