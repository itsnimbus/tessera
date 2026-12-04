//! Lowering and CUDA parity tests for fused GDN decay/rate GEMV.

use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::DimName::Rows;
use tessera_graph::{Act, DType, Dim, DimExpr, EntryKind, Graph, Port, Role, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored, named};
use tessera_lower::{Device, Limits, Pins, Platform, Recipe, Source, Weight, lower};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32};
use tessera_trace::{Linear, Model, PathSeg, Vector, Weights};

fn build_graph(n: u64, k: u64) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 16)]);
    let ports = [Port {
        role: Role::Tokens,
        ty: TensorType::new(vec![DimExpr::from(Rows), DimExpr::from(k)], DType::F32),
    }];
    let ins = m.entry_many(EntryKind::Forward, &ports);
    let x = ins[0].scale(1.0);
    let wa = Linear::declare(
        &m,
        &mut vec![PathSeg::Field("a".into())],
        &[k.into(), n.into()],
    );
    let wb = Linear::declare(
        &m,
        &mut vec![PathSeg::Field("b".into())],
        &[k.into(), n.into()],
    );
    let dt_bias = Vector::declare(&m, &mut vec![PathSeg::Field("dt_bias".into())], &[n.into()]);
    let a_log = Vector::declare(&m, &mut vec![PathSeg::Field("a_log".into())], &[n.into()]);
    let decay = x
        .matmul(&wa)
        .add_vector(&dt_bias)
        .act(Act::Softplus)
        .mul(&a_log.stored().act(Act::Exp))
        .scale(-1.0);
    let rate = x.matmul(&wb).act(Act::Sigmoid);
    let out_d = decay.add(&decay);
    let out_r = rate.add(&rate);
    m.finish([(Role::Logits, &out_d), (Role::Logits, &out_r)])
}

fn gab_pins(
    w_form: &'static dyn Stored,
    act_form: &'static dyn Stored,
    out_form: &'static dyn Stored,
) -> Pins {
    let mut pins = Pins::all(BF16_FORM).activations(act_form).outputs(out_form);
    if w_form.name() != BF16_FORM.name() {
        pins.named.push(("a".into(), w_form));
        pins.named.push(("b".into(), w_form));
    }
    pins
}

fn lower_gab(
    g: &Graph,
    platform: &Platform,
    rows: u64,
    w_form: &'static dyn Stored,
    act_form: &'static dyn Stored,
    out_form: &'static dyn Stored,
    specs: &[&str],
) -> tessera_lower::Plan {
    let mut recipe = Recipe::default();
    for spec in specs {
        recipe
            .shape
            .parse(spec)
            .unwrap_or_else(|e| panic!("{spec}: {e}"));
    }
    let dev = Device::default()
        .on(platform.clone())
        .with(&recipe)
        .pinned(gab_pins(w_form, act_form, out_form));
    lower(g, 0, &[(Rows, rows)], &dev).unwrap()
}

fn gab_entry(plan: &tessera_lower::Plan) -> Option<&'static str> {
    plan.steps.iter().find_map(|s| match s.kernel.source() {
        Source::Fixed { entry, .. } if s.rule == "cuda_gdn_ab" => Some(entry),
        _ => None,
    })
}

fn check_selection(w_form: &'static dyn Stored, f32_entry: &str, bf16_entry: &str) {
    let cuda = Platform {
        backend: "cuda".into(),
        arch: "sm_121".into(),
        name: "NVIDIA GB10".into(),
        units: 48,
        bandwidth: 273e9,
        ..Platform::host(Limits::assumed())
    };
    let g = build_graph(32, 2048);
    for rows in [1u64, 2, 4] {
        for (act, want) in [(F32_FORM, f32_entry), (BF16_FORM, bf16_entry)] {
            let p = lower_gab(&g, &cuda, rows, w_form, act, F32_FORM, &[]);
            assert_eq!(
                gab_entry(&p),
                Some(want),
                "w={} rows={rows} act={}",
                w_form.name(),
                act.name()
            );
        }
    }
}

fn check_parity(w_form: &'static dyn Stored, f32_entry: &str, bf16_entry: &str, seed: u64) {
    let Some(settings) = (picked() == Some(Backend::Cuda))
        .then(|| runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)))
        .flatten()
    else {
        return;
    };
    let (n, k) = (32usize, 2048usize);
    let g = build_graph(n as u64, k as u64);
    let probe = lower(&g, 0, &[(Rows, 1)], &Device::guess(&settings)).unwrap();
    let plat = open(probe, &settings).unwrap().platform();

    let mut rng = Noise(seed);
    let pack = |form: &'static dyn Stored, vals: &[f32], shape: Vec<usize>| {
        let raw = form.pack(vals);
        let t = Tensor::f32(shape, form.unpack_all(&raw));
        (raw, t)
    };
    let (wa_raw, wa_ref) = pack(
        w_form,
        &(0..n * k).map(|_| rng.draw() * 0.25).collect::<Vec<_>>(),
        vec![n, k],
    );
    let (wb_raw, wb_ref) = pack(
        w_form,
        &(0..n * k).map(|_| rng.draw() * 0.25).collect::<Vec<_>>(),
        vec![n, k],
    );
    let (dt_raw, dt_ref) = pack(
        BF16_FORM,
        &(0..n).map(|_| rng.draw() * 0.5).collect::<Vec<_>>(),
        vec![n],
    );
    let (al_raw, al_ref) = pack(
        BF16_FORM,
        &(0..n).map(|_| rng.draw() * 0.5 - 1.0).collect::<Vec<_>>(),
        vec![n],
    );
    let ref_w = [wa_ref, wb_ref, dt_ref, al_ref];

    for rows in [1usize, 4] {
        let x_f32: Vec<f32> = (0..rows * k).map(|_| rng.draw() * 0.5).collect();
        let x_bf16 = Tensor::f32(vec![rows, k], BF16_FORM.unpack_all(&BF16_FORM.pack(&x_f32)));
        let x_f32_t = Tensor::f32(vec![rows, k], x_f32);
        for (act_form, want_entry) in [(F32_FORM, f32_entry), (BF16_FORM, bf16_entry)] {
            let x_in = if act_form.name() == "bf16" {
                x_bf16.clone()
            } else {
                x_f32_t.clone()
            };
            let want = run(&g, &ref_w, 0, std::slice::from_ref(&x_in)).unwrap();
            let views = [x_in.view()];
            for out_form in [F32_FORM, BF16_FORM] {
                for specs in [&[][..], &["cuda_gdn_ab:warps=2"][..]] {
                    let plan = lower_gab(&g, &plat, rows as u64, w_form, act_form, out_form, specs);
                    assert_eq!(gab_entry(&plan), Some(want_entry));
                    let mut rt = open(plan, &settings).unwrap();
                    rt.load_weight(0, &Weight::Packed(w_form, wa_raw.clone()))
                        .unwrap();
                    rt.load_weight(1, &Weight::Packed(w_form, wb_raw.clone()))
                        .unwrap();
                    rt.load_weight(2, &Weight::Packed(BF16_FORM, dt_raw.clone()))
                        .unwrap();
                    rt.load_weight(3, &Weight::Packed(BF16_FORM, al_raw.clone()))
                        .unwrap();
                    let got_all = rt.run(&views).unwrap();
                    for (oi, (gt, wt)) in got_all.iter().zip(want.iter()).enumerate() {
                        let (got, fref) = (gt.floats().unwrap(), wt.floats().unwrap());
                        let diff = fref
                            .iter()
                            .zip(got.iter())
                            .map(|(a, b)| (a - b).abs())
                            .fold(0.0f32, f32::max);
                        let tol = if act_form.name() == "bf16" || out_form.name() == "bf16" {
                            4e-2
                        } else {
                            1e-4
                        };
                        let cos = cosine_f32(fref, got);
                        assert!(
                            diff < tol && cos > 0.9999,
                            "w={} rows={rows} oi={oi} act={} out={} specs={specs:?}: diff={diff:.3e} cos={cos:.7}",
                            w_form.name(),
                            act_form.name(),
                            out_form.name()
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn gdn_ab_selection() {
    check_selection(BF16_FORM, "cuda_gdn_ab_f32", "cuda_gdn_ab_bf16");
}

#[test]
fn gdn_ab_mxfp8_selection() {
    let mxfp8 = named("mxfp8").expect("mxfp8 form registered");
    check_selection(mxfp8, "cuda_gdn_ab_mxfp8_f32", "cuda_gdn_ab_mxfp8_bf16");
    let cuda = Platform {
        backend: "cuda".into(),
        arch: "sm_121".into(),
        name: "NVIDIA GB10".into(),
        units: 48,
        bandwidth: 273e9,
        ..Platform::host(Limits::assumed())
    };
    let g_odd = build_graph(32, 48);
    let dev_odd = Device::default()
        .on(cuda)
        .pinned(gab_pins(mxfp8, F32_FORM, F32_FORM));
    assert!(lower(&g_odd, 0, &[(Rows, 1)], &dev_odd).is_err());
}

#[test]
fn gdn_ab_parity() {
    check_parity(
        BF16_FORM,
        "cuda_gdn_ab_f32",
        "cuda_gdn_ab_bf16",
        0x6D4A_B001,
    );
}

#[test]
fn gdn_ab_mxfp8_parity() {
    let mxfp8 = named("mxfp8").expect("mxfp8 form registered");
    check_parity(
        mxfp8,
        "cuda_gdn_ab_mxfp8_f32",
        "cuda_gdn_ab_mxfp8_bf16",
        0x6D4A_B888,
    );
}
