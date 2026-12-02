//! CUDA lowering and parity tests for GDN gates.

use tessera_cuda_kernels as _;
use tessera_kernels as _;
use tessera_linear as _;

use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::DimName::Rows;
use tessera_graph::{Act, DType, Dim, DimExpr, Graph, Op, PathSeg, Role, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, Load as Stored, Site};
use tessera_lower::{Device, Limits, Pins, Platform, Weight, lower};
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::{EntryKind, Linear, Model, Port, Vector, Weights};

fn cuda_plat() -> Platform {
    let lim = Limits {
        group_bytes: 48 << 10,
        dynamic_group_bytes: 99 << 10,
        ..Limits::assumed()
    };
    Platform {
        backend: "cuda".into(),
        arch: "sm_121a".into(),
        name: "NVIDIA GB10".into(),
        units: 48,
        bandwidth: 273e9,
        ..Platform::host(lim)
    }
}

fn field(name: &str) -> Vec<PathSeg> {
    vec![PathSeg::Field(name.into())]
}

fn dual_gdn_graph(max_rows: u64, n: u64, k: u64, decay_scale: f32, x_bf16: bool) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, max_rows)]);
    let [x] = m.entry(
        EntryKind::Forward,
        [Port {
            role: Role::Tokens,
            ty: TensorType::new(vec![DimExpr::from(Rows), k.into()], DType::F32),
        }],
    );
    let w_a = Linear::declare(&m, &mut field("w_a"), &[k.into(), n.into()]);
    let dt_bias = Vector::declare(&m, &mut field("dt_bias"), &[n.into()]);
    let a_log = Vector::declare(&m, &mut field("a_log"), &[n.into()]);
    let w_b = Linear::declare(&m, &mut field("w_b"), &[k.into(), n.into()]);
    let decay = x
        .matmul(&w_a)
        .add_vector(&dt_bias)
        .act(Act::Softplus)
        .mul(&a_log.stored().act(Act::Exp))
        .scale(decay_scale);
    let rate = x.matmul(&w_b).act(Act::Sigmoid);
    let mut g = m.finish([(Role::Logits, &decay.concat(&rate))]);
    if x_bf16 {
        g.entries[0].inputs[0].ty.dtype = DType::Bf16;
        g.nodes
            .iter_mut()
            .filter(|nd| matches!(nd.op, Op::Input { port: 0, .. }))
            .for_each(|nd| nd.ty.dtype = DType::Bf16);
    }
    g
}

fn decay_epi_graph(max_rows: u64, n: u64, decay_scale: f32) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, max_rows)]);
    let [a_in] = m.entry(
        EntryKind::Forward,
        [Port {
            role: Role::Tokens,
            ty: TensorType::new(vec![DimExpr::from(Rows), n.into()], DType::F32),
        }],
    );
    let dt_bias = Vector::declare(&m, &mut field("dt_bias"), &[n.into()]);
    let a_log = Vector::declare(&m, &mut field("a_log"), &[n.into()]);
    let decay = a_in
        .add_vector(&dt_bias)
        .act(Act::Softplus)
        .mul(&a_log.stored().act(Act::Exp))
        .scale(decay_scale);
    m.finish([(Role::Logits, &decay)])
}

fn decay_epi_rev_graph(n: u64, decay_scale: f32) -> Graph {
    let m = Model::new(vec![]);
    let [a_in] = m.entry(
        EntryKind::Forward,
        [Port {
            role: Role::Tokens,
            ty: TensorType::new(vec![n.into()], DType::F32),
        }],
    );
    let dt_bias = Vector::declare(&m, &mut field("dt_bias"), &[n.into()]);
    let a_log = Vector::declare(&m, &mut field("a_log"), &[n.into()]);
    let sp = a_in.add_vector(&dt_bias).act(Act::Softplus);
    let decay = a_log.stored().act(Act::Exp).mul(&sp).scale(decay_scale);
    m.finish([(Role::Logits, &decay)])
}

fn scaled_alog_dual_graph(max_rows: u64, n: u64, k: u64) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, max_rows)]);
    let [x] = m.entry(
        EntryKind::Forward,
        [Port {
            role: Role::Tokens,
            ty: TensorType::new(vec![DimExpr::from(Rows), k.into()], DType::F32),
        }],
    );
    let w_a = Linear::declare(&m, &mut field("w_a"), &[k.into(), n.into()]);
    let dt_bias = Vector::declare(&m, &mut field("dt_bias"), &[n.into()]);
    let a_log = Vector::declare(&m, &mut field("a_log"), &[n.into()]);
    let w_b = Linear::declare(&m, &mut field("w_b"), &[k.into(), n.into()]);
    let decay = x
        .matmul(&w_a)
        .add_vector(&dt_bias)
        .act(Act::Softplus)
        .mul(&a_log.stored().scale(0.333).act(Act::Exp))
        .scale(-1.0);
    let rate = x.matmul(&w_b).act(Act::Sigmoid);
    m.finish([(Role::Logits, &decay.concat(&rate))])
}

fn scaled_alog_epi_graph(max_rows: u64, n: u64) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, max_rows)]);
    let [a_in] = m.entry(
        EntryKind::Forward,
        [Port {
            role: Role::Tokens,
            ty: TensorType::new(vec![DimExpr::from(Rows), n.into()], DType::F32),
        }],
    );
    let dt_bias = Vector::declare(&m, &mut field("dt_bias"), &[n.into()]);
    let a_log = Vector::declare(&m, &mut field("a_log"), &[n.into()]);
    let decay = a_in
        .add_vector(&dt_bias)
        .act(Act::Softplus)
        .mul(&a_log.stored().scale(0.333).act(Act::Exp))
        .scale(-1.0);
    m.finish([(Role::Logits, &decay)])
}

fn scalar_gate_graph(max_rows: u64, k: u64) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, max_rows)]);
    let [x] = m.entry(
        EntryKind::Forward,
        [Port {
            role: Role::Tokens,
            ty: TensorType::new(vec![DimExpr::from(Rows), k.into()], DType::F32),
        }],
    );
    let w = Linear::declare(&m, &mut field("w"), &[k.into(), 1u64.into()]);
    m.finish([(Role::Logits, &x.matmul(&w).act(Act::Sigmoid))])
}

fn pack_w(form: &'static dyn Stored, data: &[f32]) -> (Weight, Vec<f32>) {
    let raw = form.pack(data);
    let unpacked = form.unpack_all(&raw);
    (Weight::Packed(form, raw), unpacked)
}

fn draw(rng: &mut Noise, len: usize, scale: f32, shift: f32) -> Vec<f32> {
    (0..len).map(|_| rng.draw() * scale + shift).collect()
}

fn check_close(label: &str, got: &[f32], want: &[f32], tol: f32, min_cos: f32) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    let (diff, cos) = (max_abs_diff(got, want), cosine_f32(got, want));
    assert!(
        diff <= tol && cos >= min_cos,
        "{label}: max_abs={diff:.3e} (tol={tol:.3e}) cos={cos:.8} (min={min_cos:.6})"
    );
}

fn has_k(g: &Graph, rows: u64, dev: &Device, name: &str) -> bool {
    lower(g, 0, &[(Rows, rows)], dev)
        .unwrap()
        .steps
        .iter()
        .any(|s| s.kernel.name() == name)
}

fn no_rule(g: &Graph, rows: u64, dev: &Device, rule: &str) -> bool {
    lower(g, 0, &[(Rows, rows)], dev)
        .unwrap()
        .steps
        .iter()
        .all(|s| s.rule != rule)
}

#[test]
fn gdn_gates_selection() {
    let plat = cuda_plat();
    let g_dual = dual_gdn_graph(256, 48, 2560, -1.0, false);
    let pins = Pins::default()
        .pin("w_a", BF16_FORM)
        .pin("w_b", BF16_FORM)
        .pin("dt_bias", BF16_FORM)
        .pin("a_log", BF16_FORM);
    let dev = Device::default().on(plat.clone()).pinned(pins.clone());
    let dev_bf = Device::default()
        .on(plat.clone())
        .pinned(Pins::all(BF16_FORM).activations(BF16_FORM));

    // Dual rule selects m1/rm4 for F32 and BF16, declines >64.
    for d in [&dev, &dev_bf] {
        assert!(has_k(&g_dual, 1, d, "cuda_gdn_gates_m1"));
        for rows in [4u64, 8, 16, 64] {
            assert!(has_k(&g_dual, rows, d, "cuda_gdn_gates_rm4"));
        }
        assert!(no_rule(&g_dual, 128, d, "cuda_gdn_gates"));
    }

    // Pinned BF16 matmul fuses while FP8 and bad k decline.
    let dev_mm = Device::default()
        .on(plat.clone())
        .pinned(pins.clone().site(Site::Matmul, BF16_FORM));
    assert!(has_k(&g_dual, 1, &dev_mm, "cuda_gdn_gates_m1"));
    let dev_fp8 = Device::default()
        .on(plat.clone())
        .pinned(pins.site(Site::Matmul, FP8_FORM));
    assert!(no_rule(&g_dual, 1, &dev_fp8, "cuda_gdn_gates"));
    assert!(no_rule(
        &dual_gdn_graph(16, 48, 60, -1.0, false),
        1,
        &dev,
        "cuda_gdn_gates"
    ));

    // Decay epilogue accepts F32/BF16 and rejects FP8.
    let g_epi = decay_epi_graph(256, 48, -1.0);
    for d in [&dev, &dev_bf] {
        assert!(has_k(&g_epi, 64, d, "cuda_gdn_decay_epi"));
    }
    let dev_epi_fp8 = Device::default()
        .on(plat.clone())
        .pinned(Pins::all(FP8_FORM).activations(FP8_FORM));
    assert!(no_rule(&g_epi, 64, &dev_epi_fp8, "cuda_gdn_decay_epi"));

    // Scalar gate activates for rows >= 2 only.
    let g_sc = scalar_gate_graph(2048, 2560);
    let pins_sc = Pins::default().pin("w", BF16_FORM);
    let dev_sc = Device::default().on(plat.clone()).pinned(pins_sc.clone());
    assert!(no_rule(&g_sc, 1, &dev_sc, "cuda_scalar_gate"));
    for rows in [2u64, 8, 64, 2048] {
        for d in [&dev_sc, &dev_bf] {
            assert!(has_k(&g_sc, rows, d, "cuda_scalar_gate"));
        }
    }
    let dev_sc_fp8 = Device::default()
        .on(plat)
        .pinned(pins_sc.site(Site::Matmul, FP8_FORM));
    assert!(no_rule(&g_sc, 8, &dev_sc_fp8, "cuda_scalar_gate"));
    assert!(no_rule(
        &scalar_gate_graph(16, 60),
        4,
        &dev_sc,
        "cuda_scalar_gate"
    ));

    // Reversed Mul order exp(a_log) * softplus(a + dt_bias) must be declined.
    let g_rev = decay_epi_rev_graph(48, -1.0);
    for d in [&dev, &dev_bf] {
        let p = lower(&g_rev, 0, &[], d).unwrap();
        assert!(p.steps.iter().all(|s| s.rule != "cuda_gdn_decay_epi"));
        assert!(p.steps.iter().all(|s| s.rule != "cuda_gdn_gates"));
    }

    // Computed BF16 a_log declines in both rules.
    let g_sd = scaled_alog_dual_graph(16, 48, 2560);
    let g_se = scaled_alog_epi_graph(16, 48);
    assert!(no_rule(&g_sd, 4, &dev_bf, "cuda_gdn_gates"));
    assert!(no_rule(&g_se, 4, &dev_bf, "cuda_gdn_decay_epi"));

    // All mixed-dtype layouts share one runtime-typed source per entry point.
    let dev_f32 = Device::default().on(cuda_plat());
    let src_of = |g: &Graph, rows: u64, d: &Device, kname: &str| {
        let p = lower(g, 0, &[(Rows, rows)], d).unwrap();
        let st = p.steps.iter().find(|s| s.kernel.name() == kname).unwrap();
        match st.kernel.source() {
            tessera_lower::Source::Fixed { text, entry } => (entry, text.0),
            _ => panic!("expected fixed CUDA source for {kname}"),
        }
    };
    let sc_a = src_of(&g_sc, 8, &dev_sc, "cuda_scalar_gate");
    let sc_b = src_of(&g_sc, 8, &dev_f32, "cuda_scalar_gate");
    let sc_c = src_of(&g_sc, 8, &dev_bf, "cuda_scalar_gate");
    assert_eq!(sc_a, sc_b);
    assert_eq!(sc_a, sc_c);
    assert_eq!(
        src_of(&g_dual, 1, &dev, "cuda_gdn_gates_m1"),
        src_of(&g_dual, 1, &dev_bf, "cuda_gdn_gates_m1")
    );
    assert_eq!(
        src_of(&g_epi, 64, &dev, "cuda_gdn_decay_epi"),
        src_of(&g_epi, 64, &dev_bf, "cuda_gdn_decay_epi")
    );
}

#[test]
fn gdn_gates_cuda_parity() {
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let Some(settings) = tessera_run_device::testing::runs()
        .into_iter()
        .find(|s| s.gpu() == Some(Backend::Cuda))
    else {
        return;
    };
    let mut rng = Noise(0x5a1c_e505);

    // Dual GDN gates parity across single-row, DFlash, and BF16/F32 forms.
    for (rows, n, k, w_form, x_bf16) in [
        (
            1usize,
            48usize,
            2560usize,
            BF16_FORM as &'static dyn Stored,
            false,
        ),
        (1, 48, 2560, F32_FORM, false),
        (4, 48, 2560, BF16_FORM, false),
        (7, 48, 2560, BF16_FORM, false),
        (16, 48, 2560, BF16_FORM, true),
        (64, 32, 1024, BF16_FORM, false),
    ] {
        let g = dual_gdn_graph(64, n as u64, k as u64, -1.0, x_bf16);
        let pins = Pins::default()
            .pin("w_a", w_form)
            .pin("w_b", w_form)
            .pin("dt_bias", w_form)
            .pin("a_log", w_form);
        let plan = lower(
            &g,
            0,
            &[(Rows, rows as u64)],
            &Device::guess(&settings).pinned(pins),
        )
        .unwrap();
        let want_k = if rows == 1 {
            "cuda_gdn_gates_m1"
        } else {
            "cuda_gdn_gates_rm4"
        };
        assert!(plan.steps.iter().any(|s| s.kernel.name() == want_k));

        let scale = (k as f32).sqrt().recip();
        let x_raw = draw(&mut rng, rows * k, 0.5, 0.0);
        let (x_in, x_ref) = if x_bf16 {
            let raw = BF16_FORM.pack(&x_raw);
            (
                Tensor::from_bytes(vec![rows, k], DType::Bf16, &raw),
                Tensor::f32(vec![rows, k], BF16_FORM.unpack_all(&raw)),
            )
        } else {
            (
                Tensor::f32(vec![rows, k], x_raw.clone()),
                Tensor::f32(vec![rows, k], x_raw),
            )
        };
        let (wa_w, wa_u) = pack_w(w_form, &draw(&mut rng, n * k, scale, 0.0));
        let (wb_w, wb_u) = pack_w(w_form, &draw(&mut rng, n * k, scale, 0.0));
        let (bi_w, bi_u) = pack_w(w_form, &draw(&mut rng, n, 2.0, 0.0));
        let (al_w, al_u) = pack_w(w_form, &draw(&mut rng, n, 1.5, -1.0));
        let ref_ws = [
            Tensor::f32(vec![n, k], wa_u),
            Tensor::f32(vec![n], bi_u),
            Tensor::f32(vec![n], al_u),
            Tensor::f32(vec![n, k], wb_u),
        ];
        let want = run(
            &dual_gdn_graph(64, n as u64, k as u64, -1.0, false),
            &ref_ws,
            0,
            &[x_ref],
        )
        .unwrap();
        let mut exe = tessera_run::open(plan, &settings).unwrap();
        for (i, w) in [&wa_w, &bi_w, &al_w, &wb_w].iter().enumerate() {
            exe.load_weight(i as u32, w).unwrap();
        }
        let got = exe.run(&[x_in.view()]).unwrap().remove(0);
        check_close(
            &format!("dual_r{rows}_n{n}_{}", w_form.name()),
            got.floats().unwrap(),
            want[0].floats().unwrap(),
            2e-4,
            0.999999,
        );
    }

    // Decay epilogue parity including extreme softplus range.
    let g_epi = decay_epi_graph(2048, 48, -1.0);
    let dev_epi = Device::guess(&settings).pinned(
        Pins::default()
            .pin("dt_bias", BF16_FORM)
            .pin("a_log", BF16_FORM),
    );
    let plan_epi = lower(&g_epi, 0, &[(Rows, 128)], &dev_epi).unwrap();
    assert!(
        plan_epi
            .steps
            .iter()
            .any(|s| s.kernel.name() == "cuda_gdn_decay_epi")
    );
    let mut a_vals = draw(&mut rng, 128 * 48, 4.0, 0.0);
    (a_vals[0], a_vals[1], a_vals[2]) = (120.0, -120.0, 0.0);
    let (bi_w, bi_u) = pack_w(BF16_FORM, &draw(&mut rng, 48, 1.0, 0.0));
    let (al_w, al_u) = pack_w(BF16_FORM, &draw(&mut rng, 48, 1.0, -1.0));
    let a_t = Tensor::f32(vec![128, 48], a_vals);
    let want_epi = run(
        &g_epi,
        &[Tensor::f32(vec![48], bi_u), Tensor::f32(vec![48], al_u)],
        0,
        std::slice::from_ref(&a_t),
    )
    .unwrap();
    let mut exe_epi = tessera_run::open(plan_epi, &settings).unwrap();
    exe_epi.load_weight(0, &bi_w).unwrap();
    exe_epi.load_weight(1, &al_w).unwrap();
    let got_epi = exe_epi.run(&[a_t.view()]).unwrap().remove(0);
    check_close(
        "decay_epi_128",
        got_epi.floats().unwrap(),
        want_epi[0].floats().unwrap(),
        1e-4,
        0.999999,
    );

    // Scalar gate parity across DFlash and prefill sizes.
    for (rows, k, w_form) in [
        (2usize, 2560usize, BF16_FORM as &'static dyn Stored),
        (7, 2560, BF16_FORM),
        (16, 2560, F32_FORM),
        (2048, 2560, BF16_FORM),
    ] {
        let g_sc = scalar_gate_graph(2048, k as u64);
        let dev_sc = Device::guess(&settings).pinned(Pins::default().pin("w", w_form));
        let plan_sc = lower(&g_sc, 0, &[(Rows, rows as u64)], &dev_sc).unwrap();
        assert!(
            plan_sc
                .steps
                .iter()
                .any(|s| s.kernel.name() == "cuda_scalar_gate")
        );
        let x_t = Tensor::f32(vec![rows, k], draw(&mut rng, rows * k, 0.5, 0.0));
        let (w_w, w_u) = pack_w(w_form, &draw(&mut rng, k, (k as f32).sqrt().recip(), 0.0));
        let want_sc = run(
            &g_sc,
            &[Tensor::f32(vec![1, k], w_u)],
            0,
            std::slice::from_ref(&x_t),
        )
        .unwrap();
        let mut exe_sc = tessera_run::open(plan_sc, &settings).unwrap();
        exe_sc.load_weight(0, &w_w).unwrap();
        let got_sc = exe_sc.run(&[x_t.view()]).unwrap().remove(0);
        check_close(
            &format!("scalar_r{rows}_{}", w_form.name()),
            got_sc.floats().unwrap(),
            want_sc[0].floats().unwrap(),
            1e-4,
            0.999999,
        );
    }

    // Pinned BF16 matmul materializes BF16 rounding before F32 activations.
    let (n_pin, k_pin) = (8usize, 64usize);
    let target_dot: f32 = 1.0 + 3.0 / 1024.0;
    let x_pin = Tensor::f32(vec![1, k_pin], vec![1.0f32; k_pin]);
    let mut w_pin_data = vec![0.0f32; n_pin * k_pin];
    for c in 0..n_pin {
        w_pin_data[c * k_pin] = 1.0;
        w_pin_data[c * k_pin + 1] = 3.0 / 1024.0;
    }
    let (wa_p, _) = pack_w(F32_FORM, &w_pin_data);
    let (z_p, _) = pack_w(F32_FORM, &vec![0.0f32; n_pin]);
    let head_pin = Device::guess(&settings).pinned(Pins::default().site(Site::Matmul, BF16_FORM));
    let ph_pin = lower(
        &dual_gdn_graph(4, n_pin as u64, k_pin as u64, -1.0, false),
        0,
        &[(Rows, 1)],
        &head_pin,
    )
    .unwrap();
    assert!(
        ph_pin
            .steps
            .iter()
            .any(|s| s.kernel.name() == "cuda_gdn_gates_m1")
    );
    let mut rh_pin = tessera_run::open(ph_pin, &settings).unwrap();
    for (i, w) in [&wa_p, &z_p, &z_p, &wa_p].iter().enumerate() {
        rh_pin.load_weight(i as u32, w).unwrap();
    }
    let out_h = rh_pin.run(&[x_pin.view()]).unwrap().remove(0);
    let exp_decay = -(1.0f32 + (-1.0f32).exp().ln_1p());
    let exp_rate = 1.0 / (1.0 + (-1.0f32).exp());
    let unrounded_decay = -(target_dot + (-target_dot).exp().ln_1p());
    let unrounded_rate = 1.0 / (1.0 + (-target_dot).exp());
    let mut want_pin = vec![exp_decay; n_pin];
    want_pin.extend(std::iter::repeat_n(exp_rate, n_pin));
    check_close(
        "pinned_bf16_mm_dual",
        out_h.floats().unwrap(),
        &want_pin,
        1e-5,
        0.9999999,
    );
    assert!((out_h.floats().unwrap()[0] - unrounded_decay).abs() > 1e-3);
    assert!((out_h.floats().unwrap()[n_pin] - unrounded_rate).abs() > 4e-4);

    let ph_sc = lower(
        &scalar_gate_graph(8, k_pin as u64),
        0,
        &[(Rows, 4)],
        &head_pin,
    )
    .unwrap();
    assert!(
        ph_sc
            .steps
            .iter()
            .any(|s| s.kernel.name() == "cuda_scalar_gate")
    );
    let (w_sc_p, _) = pack_w(F32_FORM, &w_pin_data[..k_pin]);
    let mut rh_sc = tessera_run::open(ph_sc, &settings).unwrap();
    rh_sc.load_weight(0, &w_sc_p).unwrap();
    let out_sc = rh_sc
        .run(&[Tensor::f32(vec![4, k_pin], vec![1.0f32; 4 * k_pin]).view()])
        .unwrap()
        .remove(0);
    check_close(
        "pinned_bf16_mm_scalar",
        out_sc.floats().unwrap(),
        &[exp_rate; 4],
        1e-5,
        0.9999999,
    );
    assert!((out_sc.floats().unwrap()[0] - unrounded_rate).abs() > 4e-4);

    // Full op=bf16 BASE-vs-HEAD parity and pre-scale edge cases.
    let mut pins_bf = Pins::all(BF16_FORM);
    pins_bf.activations = BF16_FORM;
    pins_bf.outputs = F32_FORM;
    let base_bf = Device::guess(&settings)
        .pinned(pins_bf.clone())
        .without("cuda_gdn_gates_m1")
        .without("cuda_gdn_gates_rm4")
        .without("cuda_gdn_decay_epi")
        .without("cuda_scalar_gate");
    let head_bf = Device::guess(&settings).pinned(pins_bf);
    for (rows, scale_v, want_k) in [
        (1usize, -1.0f32, "cuda_gdn_gates_m1"),
        (8, -1.0, "cuda_gdn_gates_rm4"),
        (4, 0.0, "cuda_gdn_gates_rm4"),
        (4, 0.25, "cuda_gdn_gates_rm4"),
    ] {
        let g = dual_gdn_graph(16, 48, 2560, scale_v, false);
        let pb = lower(&g, 0, &[(Rows, rows as u64)], &base_bf).unwrap();
        let ph = lower(&g, 0, &[(Rows, rows as u64)], &head_bf).unwrap();
        assert!(pb.steps.iter().all(|s| s.rule != "cuda_gdn_gates"));
        assert!(ph.steps.iter().any(|s| s.kernel.name() == want_k));
        let sc = (2560.0f32).sqrt().recip();
        let (wa, _) = pack_w(BF16_FORM, &draw(&mut rng, 48 * 2560, sc, 0.0));
        let (wb, _) = pack_w(BF16_FORM, &draw(&mut rng, 48 * 2560, sc, 0.0));
        let (bi, _) = pack_w(BF16_FORM, &draw(&mut rng, 48, 1.0, 0.0));
        let (al, _) = pack_w(BF16_FORM, &draw(&mut rng, 48, 1.0, -1.0));
        let x = Tensor::f32(vec![rows, 2560], draw(&mut rng, rows * 2560, 0.5, 0.0));
        let (mut rb, mut rh) = (
            tessera_run::open(pb, &settings).unwrap(),
            tessera_run::open(ph, &settings).unwrap(),
        );
        for (i, w) in [&wa, &bi, &al, &wb].iter().enumerate() {
            rb.load_weight(i as u32, w).unwrap();
            rh.load_weight(i as u32, w).unwrap();
        }
        let ob = rb.run(&[x.view()]).unwrap().remove(0);
        let oh = rh.run(&[x.view()]).unwrap().remove(0);
        let tol = if scale_v == 0.0 { 5e-3 } else { 2e-2 };
        check_close(
            &format!("bf16_dual_r{rows}_s{scale_v}"),
            oh.floats().unwrap(),
            ob.floats().unwrap(),
            tol,
            0.9999,
        );
    }

    // Decay epilogue op=bf16 BASE-vs-HEAD parity with extreme a_log.
    let g_eb = decay_epi_graph(256, 48, -1.0);
    let pb_eb = lower(&g_eb, 0, &[(Rows, 128)], &base_bf).unwrap();
    let ph_eb = lower(&g_eb, 0, &[(Rows, 128)], &head_bf).unwrap();
    assert!(pb_eb.steps.iter().all(|s| s.rule != "cuda_gdn_decay_epi"));
    assert!(
        ph_eb
            .steps
            .iter()
            .any(|s| s.kernel.name() == "cuda_gdn_decay_epi")
    );
    let run_pair = |pb, ph, ws: &[&Weight], x: &Tensor| -> (Tensor, Tensor) {
        let (mut rb, mut rh) = (
            tessera_run::open(pb, &settings).unwrap(),
            tessera_run::open(ph, &settings).unwrap(),
        );
        for (i, w) in ws.iter().enumerate() {
            rb.load_weight(i as u32, w).unwrap();
            rh.load_weight(i as u32, w).unwrap();
        }
        (
            rb.run(&[x.view()]).unwrap().remove(0),
            rh.run(&[x.view()]).unwrap().remove(0),
        )
    };
    let mut alog_ext = draw(&mut rng, 48, 1.0, -1.0);
    (alog_ext[0], alog_ext[1]) = (-20.0, 5.0);
    let (bi_eb, _) = pack_w(BF16_FORM, &draw(&mut rng, 48, 1.0, 0.0));
    let (al_eb, _) = pack_w(BF16_FORM, &alog_ext);
    let a_eb = Tensor::f32(vec![128, 48], draw(&mut rng, 128 * 48, 3.0, 0.0));
    let (ob_eb, oh_eb) = run_pair(pb_eb, ph_eb, &[&bi_eb, &al_eb], &a_eb);
    check_close(
        "bf16_decay_epi_128",
        oh_eb.floats().unwrap(),
        ob_eb.floats().unwrap(),
        1e-4,
        0.999999,
    );

    // Negative-tail softplus parity at (-20, 20, -1).
    let g_tail_epi = decay_epi_graph(8, 8, -1.0);
    let dev_tail_base = Device::guess(&settings)
        .without("cuda_gdn_gates_m1")
        .without("cuda_gdn_gates_rm4")
        .without("cuda_gdn_decay_epi");
    let dev_tail_head = Device::guess(&settings);
    let pb_te = lower(&g_tail_epi, 0, &[(Rows, 1)], &dev_tail_base).unwrap();
    let ph_te = lower(&g_tail_epi, 0, &[(Rows, 1)], &dev_tail_head).unwrap();
    assert!(pb_te.steps.iter().all(|s| s.rule != "cuda_gdn_decay_epi"));
    assert!(
        ph_te
            .steps
            .iter()
            .any(|s| s.kernel.name() == "cuda_gdn_decay_epi")
    );
    let (bi_t, _) = pack_w(F32_FORM, &[-10.0f32; 8]);
    let (al_t, _) = pack_w(F32_FORM, &[20.0f32; 8]);
    let a_t = Tensor::f32(vec![1, 8], vec![-10.0f32; 8]);
    let (ob_te, oh_te) = run_pair(pb_te, ph_te, &[&bi_t, &al_t], &a_t);
    assert!(max_abs_diff(oh_te.floats().unwrap(), ob_te.floats().unwrap()) <= 1e-6);
    assert_eq!(oh_te.floats().unwrap()[0], 0.0);

    // Negative-tail regression on dual m1 and rm4.
    let g_tail_dual = dual_gdn_graph(8, 8, 64, -1.0, false);
    let mut w_neg = vec![0.0f32; 8 * 64];
    for c in 0..8 {
        w_neg[c * 64] = -10.0;
    }
    let (wa_t, _) = pack_w(F32_FORM, &w_neg);
    for (rows, want_k) in [(1usize, "cuda_gdn_gates_m1"), (4, "cuda_gdn_gates_rm4")] {
        let pb_td = lower(&g_tail_dual, 0, &[(Rows, rows as u64)], &dev_tail_base).unwrap();
        let ph_td = lower(&g_tail_dual, 0, &[(Rows, rows as u64)], &dev_tail_head).unwrap();
        assert!(pb_td.steps.iter().all(|s| s.rule != "cuda_gdn_gates"));
        assert!(ph_td.steps.iter().any(|s| s.kernel.name() == want_k));
        let x_td = Tensor::f32(vec![rows, 64], vec![1.0f32; rows * 64]);
        let (ob_td, oh_td) = run_pair(pb_td, ph_td, &[&wa_t, &bi_t, &al_t, &wa_t], &x_td);
        assert!(max_abs_diff(oh_td.floats().unwrap(), ob_td.floats().unwrap()) <= 1e-6);
        assert_eq!(oh_td.floats().unwrap()[0], 0.0);
    }

    // Reversed exp * softplus declines under op=bf16.
    let g_rev = decay_epi_rev_graph(8, -1.0);
    let pb_rev = lower(&g_rev, 0, &[], &base_bf).unwrap();
    let ph_rev = lower(&g_rev, 0, &[], &head_bf).unwrap();
    assert!(ph_rev.steps.iter().all(|s| s.rule != "cuda_gdn_decay_epi"));
    let (bi_r, _) = pack_w(BF16_FORM, &[0.3f32; 8]);
    let (al_r, _) = pack_w(BF16_FORM, &[1.2f32; 8]);
    let a_r = Tensor::f32(vec![8], vec![0.4f32; 8]);
    let (ob_r, oh_r) = run_pair(pb_rev, ph_rev, &[&bi_r, &al_r], &a_r);
    assert_eq!(oh_r.floats().unwrap(), ob_r.floats().unwrap());

    // Computed BF16 a_log declines in dual and epi.
    let g_sd = scaled_alog_dual_graph(16, 48, 2560);
    let pb_sd = lower(&g_sd, 0, &[(Rows, 4)], &base_bf).unwrap();
    let ph_sd = lower(&g_sd, 0, &[(Rows, 4)], &head_bf).unwrap();
    assert!(ph_sd.steps.iter().all(|s| s.rule != "cuda_gdn_gates"));
    let (z_w, _) = pack_w(BF16_FORM, &vec![0.0f32; 48 * 2560]);
    let (z_bi, _) = pack_w(BF16_FORM, &[0.0f32; 48]);
    let (o_al, _) = pack_w(BF16_FORM, &[1.0f32; 48]);
    let x_sd = Tensor::f32(vec![4, 2560], vec![0.0f32; 4 * 2560]);
    let (ob_sd, oh_sd) = run_pair(pb_sd, ph_sd, &[&z_w, &z_bi, &o_al, &z_w], &x_sd);
    assert_eq!(oh_sd.floats().unwrap(), ob_sd.floats().unwrap());
    assert_eq!(oh_sd.floats().unwrap()[0], -0.96875);

    let g_se = scaled_alog_epi_graph(16, 48);
    let pb_se = lower(&g_se, 0, &[(Rows, 4)], &base_bf).unwrap();
    let ph_se = lower(&g_se, 0, &[(Rows, 4)], &head_bf).unwrap();
    assert!(ph_se.steps.iter().all(|s| s.rule != "cuda_gdn_decay_epi"));
    let a_se = Tensor::f32(vec![4, 48], vec![0.0f32; 4 * 48]);
    let (ob_se, oh_se) = run_pair(pb_se, ph_se, &[&z_bi, &o_al], &a_se);
    let want_se = -1.3984375f32 * 2.0f32.ln();
    assert_eq!(oh_se.floats().unwrap(), ob_se.floats().unwrap());
    assert!((oh_se.floats().unwrap()[0] - want_se).abs() < 1e-5);
}
