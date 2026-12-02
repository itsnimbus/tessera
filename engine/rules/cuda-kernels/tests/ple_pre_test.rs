//! Selection and CUDA parity tests for fused `cuda_ple_pre`.

use tessera_cuda_kernels as _;
use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::{Asked, Platform};
use tessera_graph::DimName::Rows;
use tessera_graph::{Act, DType, Dim, DimExpr, Graph, PathSeg, TensorType};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Compute, Device, Limits, Pins, Settings, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::{EntryKind, Linear, Model, Port, Role, Tensor as Tr, Weights};

const HC: u64 = 4;
const HIDDEN: u64 = 2560;
const PLE_DIM: u64 = 16;
const EPS: f32 = 1e-6;

fn grouped_norm(x: &Tr, gain: &Tr, d: u64, eps: f32) -> Tr {
    let rows: DimExpr = Rows.into();
    let flat = vec![rows, (HC * d).into()];
    let r = x.rms(eps).reshape(flat);
    r.add(&r.mul(gain))
}

fn ple_graph_eps(d: u64, eps_k: f32, eps_q: f32, eps_c: f32, strided: bool) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 64)]);
    let rows: DimExpr = Rows.into();
    let hc_shape = vec![rows.clone(), HC.into(), d.into()];
    let p = |sh: Vec<DimExpr>| Port {
        role: Role::Tokens,
        ty: TensorType::new(sh, DType::F32),
    };
    let [ple, hyper_in] = m.entry(
        EntryKind::Step,
        [p(vec![rows.clone(), PLE_DIM.into()]), p(hc_shape.clone())],
    );
    // Preceding op gives `hyper` activation form under `activations(BF16_FORM)`.
    let hyper = hyper_in.scale(1.0);
    let mut p_key = vec![PathSeg::Field("w_key".into())];
    let w_key = Linear::declare(&m, &mut p_key, &[PLE_DIM.into(), (HC * d).into()]);
    let mut p_val = vec![PathSeg::Field("w_val".into())];
    let w_val = Linear::declare(&m, &mut p_val, &[PLE_DIM.into(), d.into()]);
    let nk = m.weight(
        &[PathSeg::Field("nk".into())],
        TensorType::new(vec![(HC * d).into()], DType::F32),
    );
    let nq = m.weight(
        &[PathSeg::Field("nq".into())],
        TensorType::new(vec![(HC * d).into()], DType::F32),
    );
    let nc = m.weight(
        &[PathSeg::Field("nc".into())],
        TensorType::new(vec![(HC * d).into()], DType::F32),
    );

    let key_raw = ple.matmul(&w_key).reshape(hc_shape.clone());
    let prod_shape = if strided {
        vec![rows.clone(), 2u64.into(), d.into(), 2u64.into()]
    } else {
        hc_shape
    };
    let key_n = grouped_norm(&key_raw, &nk, d, eps_k).reshape(prod_shape.clone());
    let q_n = grouped_norm(&hyper, &nq, d, eps_q).reshape(prod_shape);
    let val = ple.matmul(&w_val);
    let dot = key_n.mul(&q_n).mean(2).scale((d as f32).sqrt());
    let gate = dot.act(Act::SignedSqrt).act(Act::Sigmoid);
    let val_exp = val
        .reshape(vec![rows.clone(), 1u64.into(), d.into()])
        .expand(1, HC);
    let gate_exp = gate
        .reshape(vec![rows, HC.into(), 1u64.into()])
        .expand(2, d);
    let gv = val_exp.mul(&gate_exp);
    let gv_n = grouped_norm(&gv, &nc, d, eps_c);
    // Keep `gv_n` internal so BF16 activation form applies.
    let gvn_copy = gv_n.scale(1.0);
    let gvn_rms = gv_n.rms(eps_c);
    let gv_copy = gv.scale(1.0);
    m.finish([
        (Role::Logits, &gvn_copy),
        (Role::Taps, &gv_copy),
        (Role::Taps, &gvn_rms),
    ])
}

fn ple_pre_graph(d: u64) -> Graph {
    ple_graph_eps(d, EPS, EPS, EPS, false)
}

fn cuda_plat() -> Platform {
    let limits = Limits {
        group_bytes: 96 * 1024,
        ..Limits::assumed()
    };
    Platform::new(Asked {
        backend: "cuda",
        arch: "sm_121".into(),
        name: "NVIDIA GB10".into(),
        driver: String::new(),
        limits,
        units: 48,
        bandwidth: 273e9,
        integrated: true,
        memory: 128 << 30,
    })
}

fn cuda_settings() -> Option<Settings> {
    (picked() == Some(Backend::Cuda))
        .then(|| runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)))
        .flatten()
}

fn run_plan(
    g: &Graph,
    rows: u64,
    dev: &Device,
    settings: &Settings,
    rw: &[Tensor],
    ri: &[Tensor],
) -> (Vec<f32>, Vec<f32>) {
    let plan = lower(g, 0, &[(Rows, rows)], dev).unwrap();
    let mut exe = open(plan, settings).unwrap();
    for (i, w) in rw.iter().enumerate() {
        exe.load(i as u32, w.view()).unwrap();
    }
    let views: Vec<_> = ri.iter().map(Tensor::view).collect();
    let outs = exe.run(&views).unwrap();
    (
        outs[0].floats().unwrap().to_vec(),
        outs[1].floats().unwrap().to_vec(),
    )
}

#[test]
fn cuda_ple_pre_selection() {
    let plat = cuda_plat();
    let pins_f32 = Pins::default()
        .pin("w_key", BF16_FORM)
        .pin("w_val", BF16_FORM);
    let pins_bf16 = pins_f32.clone().activations(BF16_FORM);
    let g = ple_pre_graph(HIDDEN);
    for (pins, want) in [
        (&pins_f32, "cuda_ple_pre_f32"),
        (&pins_bf16, "cuda_ple_pre_bf16"),
    ] {
        let dev = Device::guess(&Settings::default())
            .on(plat.clone())
            .pinned(pins.clone());
        let plan = lower(&g, 0, &[(Rows, 8)], &dev).unwrap();
        let st = plan
            .steps
            .iter()
            .find(|s| s.kernel.name() == "cuda_ple_pre")
            .unwrap_or_else(|| {
                eprintln!(
                    "{:#?}",
                    tessera_lower::explain(&g, 0, &[(Rows, 8)], &dev).unwrap()
                );
                panic!("ple_pre not found");
            });
        assert_eq!(st.kernel.source().entry(), want);
    }

    // Wrong width, mismatched eps, strided reshape, and F32 weights decline.
    for (bad, pins) in [
        (ple_pre_graph(128), pins_f32.clone()),
        (
            ple_graph_eps(HIDDEN, EPS, 1e-5, EPS, false),
            pins_f32.clone(),
        ),
        (ple_graph_eps(HIDDEN, EPS, EPS, EPS, true), pins_f32.clone()),
        (ple_graph_eps(HIDDEN, EPS, EPS, EPS, true), pins_bf16),
        (ple_pre_graph(HIDDEN), Pins::default()),
    ] {
        let dev = Device::guess(&Settings::default())
            .on(plat.clone())
            .pinned(pins);
        let plan = lower(&bad, 0, &[(Rows, 8)], &dev).unwrap();
        assert!(!plan.steps.iter().any(|s| s.kernel.name() == "cuda_ple_pre"));
    }
}

#[test]
fn ple_pre_gpu_parity() {
    let Some(settings) = cuda_settings() else {
        return;
    };
    let g = ple_pre_graph(HIDDEN);
    let (rows, hc, d, pdim) = (6usize, HC as usize, HIDDEN as usize, PLE_DIM as usize);
    let mut rng = Noise(0x51E0_2560);
    let mut draw = |n: usize, s: f32| (0..n).map(|_| rng.draw() * s).collect::<Vec<f32>>();
    let wk = Tensor::f32(
        vec![hc * d, pdim],
        BF16_FORM.roundtrip(&draw(hc * d * pdim, 0.25)),
    );
    let wv = Tensor::f32(vec![d, pdim], BF16_FORM.roundtrip(&draw(d * pdim, 0.25)));
    let nk = Tensor::f32(vec![hc * d], draw(hc * d, 0.2));
    let nq = Tensor::f32(vec![hc * d], draw(hc * d, 0.2));
    let nc = Tensor::f32(vec![hc * d], draw(hc * d, 0.2));
    let ple = Tensor::f32(vec![rows, pdim], draw(rows * pdim, 0.4));
    let hyp = Tensor::f32(vec![rows, hc, d], draw(rows * hc * d, 0.3));

    let rw = vec![wk, wv, nk, nq, nc];
    let ri = vec![ple, hyp];
    let want = run(&g, &rw, 0, &ri).unwrap();
    let want_gvn = want[0].floats().unwrap();
    let want_gv = want[1].floats().unwrap();

    for (bf_act, cmp, entry, cpu_tol, gpu_tol) in [
        (false, Compute::Exact, "cuda_ple_pre_f32", 1e-4f32, 1e-4f32),
        (false, Compute::Bf16, "cuda_ple_pre_f32", 5e-2, 1e-4),
        (true, Compute::Bf16, "cuda_ple_pre_bf16", 1e-1, 2e-2),
    ] {
        let mut pins = Pins::default()
            .pin("w_key", BF16_FORM)
            .pin("w_val", BF16_FORM);
        if bf_act {
            pins = pins.activations(BF16_FORM);
        }
        let dev = Device::guess(&settings).with_compute(cmp).pinned(pins);
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        let st = plan
            .steps
            .iter()
            .find(|s| s.kernel.name() == "cuda_ple_pre")
            .expect("ple_pre");
        assert_eq!(st.kernel.source().entry(), entry);

        let (gvn, gv) = run_plan(&g, rows as u64, &dev, &settings, &rw, &ri);
        let (st_gvn, st_gv) = run_plan(
            &g,
            rows as u64,
            &dev.clone().without("cuda_ple_pre"),
            &settings,
            &rw,
            &ri,
        );
        for (tag, got, st_v, ref_v) in [
            ("gvn", &gvn, &st_gvn, want_gvn),
            ("gv", &gv, &st_gv, want_gv),
        ] {
            let diff_cpu = max_abs_diff(got, ref_v);
            let cos_cpu = cosine_f32(got, ref_v);
            let diff_gpu = max_abs_diff(got, st_v);
            let cos_gpu = cosine_f32(got, st_v);
            assert!(
                diff_cpu < cpu_tol && cos_cpu > 0.9999 && diff_gpu < gpu_tol && cos_gpu > 0.9999,
                "{tag} bf={bf_act} cmp={cmp:?} cpu=({diff_cpu:e},{cos_cpu}) gpu=({diff_gpu:e},{cos_gpu})"
            );
        }
    }
}

#[test]
fn ple_gate_bf16_round() {
    let Some(settings) = cuda_settings() else {
        return;
    };
    // Forces BF16 mean = -0.0625 to catch extra gate rounding.
    let g = ple_pre_graph(HIDDEN);
    let (rows, hc, d, pdim) = (1usize, HC as usize, HIDDEN as usize, PLE_DIM as usize);
    let mut wk_v = vec![0.0f32; hc * d * pdim];
    let mut wv_v = vec![0.0f32; d * pdim];
    for row in 0..(hc * d) {
        wk_v[row * pdim] = 1.0;
    }
    for row in 0..d {
        wv_v[row * pdim] = 1.0;
    }
    let mut hyp_v = vec![0.0f32; hc * d];
    for s in 0..hc {
        for i in 0..d {
            // 1360 negative, 1200 positive => mean = -160 / 2560 = -0.0625.
            hyp_v[s * d + i] = if i < 1360 { -1.0 } else { 1.0 };
        }
    }
    let rw = vec![
        Tensor::f32(vec![hc * d, pdim], wk_v),
        Tensor::f32(vec![d, pdim], wv_v),
        Tensor::f32(vec![hc * d], vec![0.0; hc * d]),
        Tensor::f32(vec![hc * d], vec![0.0; hc * d]),
        Tensor::f32(vec![hc * d], vec![0.0; hc * d]),
    ];
    let mut ple_v = vec![0.0f32; rows * pdim];
    ple_v[0] = 1.0;
    let ri = vec![
        Tensor::f32(vec![rows, pdim], ple_v),
        Tensor::f32(vec![rows, hc, d], hyp_v),
    ];
    let pins = Pins::default()
        .pin("w_key", BF16_FORM)
        .pin("w_val", BF16_FORM)
        .activations(BF16_FORM);
    let dev = Device::guess(&settings)
        .with_compute(Compute::Bf16)
        .pinned(pins);
    let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
    let st = plan
        .steps
        .iter()
        .find(|s| s.kernel.name() == "cuda_ple_pre")
        .expect("ple_pre");
    assert_eq!(st.kernel.source().entry(), "cuda_ple_pre_bf16");
    let (gvn, gv) = run_plan(&g, rows as u64, &dev, &settings, &rw, &ri);
    let (st_gvn, st_gv) = run_plan(
        &g,
        rows as u64,
        &dev.clone().without("cuda_ple_pre"),
        &settings,
        &rw,
        &ri,
    );
    assert_eq!(gv[0], 0.14453125, "expected stock bf16 gate 0.14453125");
    assert_eq!(gv, st_gv, "bf16 gate gv must match stock exactly");
    assert_eq!(gvn, st_gvn, "bf16 gate gvn must match stock exactly");
}

#[test]
fn ple_pre_prescale() {
    let Some(settings) = cuda_settings() else {
        return;
    };
    let g = ple_pre_graph(HIDDEN);
    let (rows, hc, d, pdim) = (2usize, HC as usize, HIDDEN as usize, PLE_DIM as usize);
    let mut rng = Noise(0x91E0_1E20);
    let mut draw = |n: usize, s: f32| (0..n).map(|_| rng.draw() * s).collect::<Vec<f32>>();
    let wk = Tensor::f32(
        vec![hc * d, pdim],
        BF16_FORM.roundtrip(&draw(hc * d * pdim, 0.25)),
    );
    let wv = Tensor::f32(vec![d, pdim], BF16_FORM.roundtrip(&draw(d * pdim, 0.25)));
    let nk = Tensor::f32(vec![hc * d], vec![0.0; hc * d]);
    let nq = Tensor::f32(vec![hc * d], vec![0.0; hc * d]);
    let nc = Tensor::f32(vec![hc * d], vec![0.0; hc * d]);

    // Row 0 ordinary, row 1 large (~1e20) exercising prescale RMS.
    let mut ple_v = draw(rows * pdim, 0.4);
    for x in &mut ple_v[pdim..] {
        *x = 1e20f32;
    }
    let mut hyp_v = draw(rows * hc * d, 0.3);
    for x in &mut hyp_v[hc * d..] {
        *x *= 1e20f32;
    }
    let ple_big = Tensor::f32(vec![rows, pdim], ple_v);
    let hyp_big = Tensor::f32(vec![rows, hc, d], hyp_v);
    let rw = vec![wk, wv, nk, nq, nc];
    let ri = vec![ple_big, hyp_big];
    let pins = Pins::default()
        .pin("w_key", BF16_FORM)
        .pin("w_val", BF16_FORM);
    let dev = Device::guess(&settings)
        .with_compute(Compute::Exact)
        .pinned(pins);
    let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
    assert!(plan.steps.iter().any(|s| s.kernel.name() == "cuda_ple_pre"));
    let (gvn, gv) = run_plan(&g, rows as u64, &dev, &settings, &rw, &ri);
    assert!(
        gvn.iter().all(|v| v.is_finite()) && gv.iter().all(|v| v.is_finite()),
        "large finite inputs must stay finite"
    );
    let non_trivial = gvn.iter().any(|&v| v.abs() > 0.0) && gv.iter().any(|&v| v.abs() > 0.0);
    assert!(non_trivial, "large finite inputs must not collapse to zero");
}
