//! Parity and form tests for warp- and block-parallel softmax.

use tessera_kernels as _;

use tessera_graph::DimName::{Hidden, Rows};
use tessera_graph::{DType, Dim, Graph, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, Load as Stored};
use tessera_lower::{Device, Pins, lower};
use tessera_run::open;
use tessera_run_device::testing::{host, runs};
use tessera_testkit::{Noise, fill, max_abs_diff};
use tessera_trace::{Act, EntryKind, Model, Port, Role};

fn softmax_graph(width: usize) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, 64),
        Dim::fixed(Hidden, width as u64),
    ]);
    let port = Port {
        role: Role::Logits,
        ty: TensorType::new([Rows, Hidden], DType::F32),
    };
    let [x] = m.entry(EntryKind::Forward, [port]);
    let y = x.act(Act::Silu).softmax();
    m.finish([(Role::Logits, &y)])
}

fn plain_softmax_graph(width: usize) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, 64),
        Dim::fixed(Hidden, width as u64),
    ]);
    let port = Port {
        role: Role::Logits,
        ty: TensorType::new([Rows, Hidden], DType::F32),
    };
    let [x] = m.entry(EntryKind::Forward, [port]);
    let y = x.softmax();
    m.finish([(Role::Logits, &y)])
}

#[test]
fn lane_softmax_parity() {
    let cases = [
        (3usize, 2usize, "lane_softmax"),
        (3, 17, "lane_softmax"),
        (4, 32, "lane_softmax"),
        (4, 128, "lane_softmax"),
        (4, 600, "block_softmax"),
        (2, 1024, "block_softmax"),
        (1, 10000, "block_softmax"),
    ];
    for (rows, width, want_kernel) in cases {
        let g = plain_softmax_graph(width);
        let sizes = [(Rows, rows as u64)];
        let mut noise = Noise(19);
        let inp = fill(&g, &g.entries[0].inputs[0].ty, &sizes, &mut noise).unwrap();
        let want = run(&g, &[], 0, std::slice::from_ref(&inp)).unwrap();
        let dev = Device::guess(&host()).favoring("lane_softmax");
        let plan = lower(&g, 0, &sizes, &dev).unwrap();
        assert!(
            plan.steps.iter().any(|s| s.kernel.name() == want_kernel),
            "rows={rows} width={width}: expected {want_kernel}, got {:?}",
            plan.steps
                .iter()
                .map(|s| s.kernel.name())
                .collect::<Vec<_>>()
        );
        for settings in runs() {
            let mut runner = open(plan.clone(), &settings).unwrap();
            let got = runner.run(&[inp.view()]).unwrap();
            let diff = max_abs_diff(got[0].floats().unwrap(), want[0].floats().unwrap());
            assert!(diff < 1e-5, "rows={rows} width={width} diff={diff:e}");
        }
    }

    // Narrow forms run directly without widen or narrow steps.
    let narrow_cases: [(&'static dyn Stored, &'static dyn Stored, f32); 3] = [
        (BF16_FORM, BF16_FORM, 2e-2),
        (BF16_FORM, F32_FORM, 2e-2),
        (FP8_FORM, F32_FORM, 1e-1),
    ];
    for (act, out_form, tol) in narrow_cases {
        for width in [64usize, 600, 9216] {
            let g = softmax_graph(width);
            let sizes = [(Rows, 2u64)];
            let mut noise = Noise(23);
            let inp = fill(&g, &g.entries[0].inputs[0].ty, &sizes, &mut noise).unwrap();
            let want = run(&g, &[], 0, std::slice::from_ref(&inp)).unwrap();
            let dev = Device::guess(&host())
                .favoring("lane_softmax")
                .pinned(Pins::all(act).activations(act).outputs(out_form));
            let plan = lower(&g, 0, &sizes, &dev).unwrap();
            assert!(
                plan.steps.iter().any(|s| s.rule == "lane_softmax"),
                "expected lane_softmax for {}->{} width={width}",
                act.name(),
                out_form.name()
            );
            assert!(
                !plan.steps.iter().any(|s| s.kernel.name() == "widen"),
                "unexpected widen for {}->{} width={width}",
                act.name(),
                out_form.name()
            );
            for settings in runs() {
                let mut runner = open(plan.clone(), &settings).unwrap();
                let got = runner.run(&[inp.view()]).unwrap();
                let diff = max_abs_diff(got[0].floats().unwrap(), want[0].floats().unwrap());
                assert!(
                    diff < tol,
                    "form {}->{} width={width} diff={diff:e}",
                    act.name(),
                    out_form.name()
                );
            }
        }
    }
}

#[test]
fn lane_softmax_neg_inf() {
    for width in [8usize, 64, 600, 9216] {
        let g = plain_softmax_graph(width);
        let sizes = [(Rows, 2u64)];
        let mut data = vec![f32::NEG_INFINITY; 2 * width];
        data[1] = 2.0;
        data[width - 1] = 3.0;
        data[width + 3] = -5.0;
        data[width + width / 2] = -2.0;
        let inp = Tensor::f32(vec![2, width], data);
        let want = run(&g, &[], 0, std::slice::from_ref(&inp)).unwrap();
        let dev = Device::guess(&host()).favoring("lane_softmax");
        let plan = lower(&g, 0, &sizes, &dev).unwrap();
        for settings in runs() {
            let mut runner = open(plan.clone(), &settings).unwrap();
            let got = runner.run(&[inp.view()]).unwrap();
            let diff = max_abs_diff(got[0].floats().unwrap(), want[0].floats().unwrap());
            assert!(diff < 1e-6, "neg_inf width={width} diff={diff:e}");
        }
    }
}

#[test]
fn load_keys_distinct() {
    use tessera_graph::DimName::{HeadDim, Heads};
    use tessera_graph::Pairs;
    use tessera_lower::{Limits, Platform};

    let dev_for = |backend: &str, name: &str| {
        Device::default().on(Platform {
            name: name.into(),
            backend: backend.into(),
            units: 48,
            bandwidth: 273e9,
            limits: Limits::assumed(),
            ..Platform::default()
        })
    };
    let cuda = dev_for("cuda", "NVIDIA GB10");
    let metal = dev_for("metal", "Apple M4 Pro");

    let key_of = |g: &Graph, sizes: &[(tessera_graph::DimName, u64)], dev: &Device, want: &str| {
        let plan = lower(g, 0, sizes, dev).unwrap();
        let step = plan
            .steps
            .iter()
            .find(|s| s.kernel.name() == want)
            .unwrap_or_else(|| {
                let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
                panic!("expected {want} in {names:?}");
            });
        let key = step
            .kernel
            .load_key()
            .unwrap_or_else(|| panic!("{want} missing load_key"));
        assert_eq!(
            cuda.step_seconds(&plan, step),
            cuda.step_seconds(&plan, step)
        );
        key
    };

    // LaneSoftmax
    let sm = softmax_graph(128);
    let sm_a = key_of(
        &sm,
        &[(Rows, 4)],
        &cuda.clone().favoring("lane_softmax"),
        "lane_softmax",
    );
    let sm_b = key_of(
        &sm,
        &[(Rows, 8)],
        &cuda.clone().favoring("lane_softmax"),
        "lane_softmax",
    );
    assert_ne!(sm_a, sm_b);

    let p = |role, ty| Port { role, ty };
    fn t_f32<const N: usize>(d: [tessera_graph::DimName; N]) -> TensorType {
        TensorType::new(d, DType::F32)
    }

    // L2Clip
    let clip_g = {
        let m = Model::new(vec![Dim::bounded(Rows, 64), Dim::fixed(Hidden, 8)]);
        let [x] = m.entry(EntryKind::Forward, [p(Role::Logits, t_f32([Rows, Hidden]))]);
        m.finish([(Role::Logits, &x.l2_clip(1.0, 1e-3))])
    };
    let clip_a = key_of(
        &clip_g,
        &[(Rows, 4)],
        &cuda.clone().favoring("l2_clip"),
        "l2_clip",
    );
    let clip_b = key_of(
        &clip_g,
        &[(Rows, 8)],
        &cuda.clone().favoring("l2_clip"),
        "l2_clip",
    );
    assert_ne!(clip_a, clip_b);

    // LayerNorm
    let ln_g = {
        let m = Model::new(vec![Dim::bounded(Rows, 64), Dim::fixed(Hidden, 128)]);
        let [x] = m.entry(EntryKind::Forward, [p(Role::Logits, t_f32([Rows, Hidden]))]);
        m.finish([(Role::Logits, &x.center().rms(1e-5))])
    };
    let ln_a = key_of(
        &ln_g,
        &[(Rows, 4)],
        &cuda.clone().favoring("layer_norm"),
        "lane_layer_norm",
    );
    let ln_b = key_of(
        &ln_g,
        &[(Rows, 8)],
        &cuda.clone().favoring("layer_norm"),
        "lane_layer_norm",
    );
    assert_ne!(ln_a, ln_b);

    // NormRope (width=64) and NormRope4 (width=128)
    let rope_norm_g = |w: u64| {
        use tessera_graph::Shape;
        let m = Model::new(vec![
            Dim::bounded(Rows, 64),
            Dim::fixed(Heads, 4),
            Dim::fixed(HeadDim, w),
        ]);
        let pos_ty = TensorType::new(Shape(vec![Rows.into(), 3.into()]), DType::U32);
        let [x, coords] = m.entry(
            EntryKind::Forward,
            [
                p(Role::Tokens, t_f32([Rows, Heads, HeadDim])),
                p(Role::Positions, pos_ty),
            ],
        );
        let s = (w / 2) as u32;
        let y = x.act(Act::Silu).rms(1e-6).mrope(
            &coords,
            10_000.0,
            [s / 2, s / 4, s - s / 2 - s / 4],
            false,
        );
        m.finish([(Role::Logits, &y)])
    };
    let nr_g = rope_norm_g(64);
    assert_ne!(
        key_of(&nr_g, &[(Rows, 4)], &cuda, "rms_rope"),
        key_of(&nr_g, &[(Rows, 8)], &cuda, "rms_rope"),
    );
    let nr4_g = rope_norm_g(128);
    assert_ne!(
        key_of(&nr4_g, &[(Rows, 4)], &cuda, "rms_rope4"),
        key_of(&nr4_g, &[(Rows, 8)], &cuda, "rms_rope4"),
    );

    // SliceRope
    let sr_g = {
        let m = Model::new(vec![Dim::bounded(Rows, 64), Dim::fixed(Hidden, 256)]);
        let pos_ty = TensorType::new([Rows], DType::U32);
        let [x, pos] = m.entry(
            EntryKind::Forward,
            [
                p(Role::Tokens, t_f32([Rows, Hidden])),
                p(Role::Positions, pos_ty),
            ],
        );
        let q = x
            .slice(1, 0, 128)
            .reshape(vec![Rows.into(), 2.into(), 64.into()]);
        m.finish([(Role::Logits, &q.rope(&pos, 10_000.0, Pairs::Halves))])
    };
    let no_slice = cuda.clone().without("strided_x4").without("strided");
    assert_ne!(
        key_of(&sr_g, &[(Rows, 4)], &no_slice, "slice_rope_x4"),
        key_of(&sr_g, &[(Rows, 8)], &no_slice, "slice_rope_x4"),
    );

    // RopeMetal
    let rm_g = {
        let m = Model::new(vec![
            Dim::bounded(Rows, 64),
            Dim::fixed(Heads, 4),
            Dim::fixed(HeadDim, 64),
        ]);
        let pos_ty = TensorType::new([Rows], DType::U32);
        let [x, pos] = m.entry(
            EntryKind::Forward,
            [
                p(Role::Tokens, t_f32([Rows, Heads, HeadDim])),
                p(Role::Positions, pos_ty),
            ],
        );
        m.finish([(Role::Logits, &x.rope(&pos, 10_000.0, Pairs::Halves))])
    };
    assert_ne!(
        key_of(&rm_g, &[(Rows, 4)], &metal, "rope_metal"),
        key_of(&rm_g, &[(Rows, 8)], &metal, "rope_metal"),
    );
}

#[test]
fn lane_softmax_knobs() {
    use tessera_lower::{Knobs, Shape};

    let mut knobs = Knobs::default();
    for spec in [
        "lane_softmax:warps=4",
        "lane_softmax:block_min=1024",
        "lane_softmax:wide_block_min=2048",
        "lane_softmax:block_rows=8",
        "lane_softmax:wide_block_rows=1024",
        "lane_softmax:huge_width=8192",
        "lane_softmax:cache_trips=0",
        "lane_softmax:ahead=2",
    ] {
        knobs.parse(spec).unwrap();
    }
    for bad in [
        "lane_softmax:warps=0",
        "lane_softmax:warps=64",
        "lane_softmax:cache_trips=64",
        "lane_softmax:ahead=0",
    ] {
        assert!(knobs.parse(bad).is_err(), "expected {bad} to fail");
    }

    let g512 = plain_softmax_graph(512);
    let base_dev = Device::guess(&host()).favoring("lane_softmax");
    let base_plan = lower(&g512, 0, &[(Rows, 4)], &base_dev).unwrap();
    assert!(
        base_plan
            .steps
            .iter()
            .any(|s| s.kernel.name() == "block_softmax")
    );

    let mut lane_dev = base_dev.clone();
    lane_dev.knobs.parse("lane_softmax:block_min=1024").unwrap();
    let lane_plan = lower(&g512, 0, &[(Rows, 4)], &lane_dev).unwrap();
    assert!(
        lane_plan
            .steps
            .iter()
            .any(|s| s.kernel.name() == "lane_softmax")
    );

    let g1024 = plain_softmax_graph(1024);
    let sizes = [(Rows, 2u64)];
    let mut noise = Noise(23);
    let inp = fill(&g1024, &g1024.entries[0].inputs[0].ty, &sizes, &mut noise).unwrap();
    let want = run(&g1024, &[], 0, std::slice::from_ref(&inp)).unwrap();
    let base_step = lower(&g1024, 0, &sizes, &base_dev)
        .unwrap()
        .steps
        .into_iter()
        .find(|s| s.rule == "lane_softmax")
        .unwrap();
    let default_key = base_step.kernel.load_key();
    let Shape::Grid {
        threads: base_threads,
        ..
    } = base_step.launches()[0].shape
    else {
        panic!("expected default block grid launch");
    };

    for specs in [
        &["lane_softmax:warps=4", "lane_softmax:cache_trips=16"][..],
        &[
            "lane_softmax:warps=4",
            "lane_softmax:cache_trips=0",
            "lane_softmax:ahead=2",
        ][..],
    ] {
        let mut dev = base_dev.clone();
        for s in specs {
            dev.knobs.parse(s).unwrap();
        }
        let plan = lower(&g1024, 0, &sizes, &dev).unwrap();
        let step = plan
            .steps
            .iter()
            .find(|s| s.rule == "lane_softmax")
            .unwrap();
        assert_ne!(step.kernel.load_key(), default_key);
        let Shape::Grid { threads, .. } = step.launches()[0].shape else {
            panic!("expected block grid launch");
        };
        assert_eq!(threads * 2, base_threads);
        for settings in runs() {
            let mut runner = open(plan.clone(), &settings).unwrap();
            let got = runner.run(&[inp.view()]).unwrap();
            let diff = max_abs_diff(got[0].floats().unwrap(), want[0].floats().unwrap());
            assert!(diff < 1e-5, "specs={specs:?} diff={diff:e}");
        }
    }
}
