//! Single-row fused CUDA conv SiLU and per-head RMS tests.

use tessera_attention as _;
use tessera_cuda_rocm_attention as _;

use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::DimName::{Hidden, Rows, Seqs};
use tessera_graph::{Act, DType, Dim, DimExpr, Graph, PathSeg, TensorType};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::BF16_FORM;
use tessera_lower::{COMMIT, Device, Limits, PEEK, Pins, Platform, Shape, Source, lower};
use tessera_run::{Run, open};
use tessera_run_device::testing::{host, runs};
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{EntryKind, Model, Port, Role};

struct Case {
    width: u64,
    taps: u64,
    dil: u32,
    rms: u64,
    scale: Option<f32>,
    bf16_w: bool,
}

impl Case {
    fn new(width: u64, taps: u64, dil: u32, rms: u64, scale: Option<f32>, bf16_w: bool) -> Self {
        Self {
            width,
            taps,
            dil,
            rms,
            scale,
            bf16_w,
        }
    }
}

fn build_graph(c: &Case) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Seqs, 6),
        Dim::bounded(Rows, 64),
        Dim::fixed(Hidden, c.width),
    ]);
    let rows_dim: DimExpr = Rows.into();
    let hidden_dim: DimExpr = Hidden.into();
    let tap_shape = vec![hidden_dim.clone(), c.taps.into()];
    let row_port = Port {
        role: Role::Tokens,
        ty: TensorType::new(vec![rows_dim.clone(), hidden_dim.clone()], DType::F32),
    };
    let slot_port = Port {
        role: Role::Slots,
        ty: TensorType::new(vec![rows_dim.clone()], DType::U32),
    };
    let pos_port = Port {
        role: Role::Positions,
        ty: TensorType::new(vec![rows_dim.clone()], DType::U32),
    };

    let (x, w, slots, positions) = if c.bf16_w {
        let w = m.weight(
            &[PathSeg::Field("conv_w".into())],
            TensorType::new(tap_shape, DType::F32),
        );
        let [x, s, p] = m.entry(EntryKind::Step, [row_port, slot_port, pos_port]);
        (x, w, s, p)
    } else {
        let w_port = Port {
            role: Role::Tokens,
            ty: TensorType::new(tap_shape, DType::F32),
        };
        let [x, w, s, p] = m.entry(EntryKind::Step, [row_port, w_port, slot_port, pos_port]);
        (x, w, s, p)
    };

    let hist = (c.taps - 1) * u64::from(c.dil);
    let kept = m.kept(TensorType::new(
        vec![Seqs.into(), hist.into(), hidden_dim],
        DType::F32,
    ));
    let activated = x
        .conv_rows_dynamic(&w, c.dil, &kept, [&slots, &positions])
        .act(Act::Silu);
    let final_out = if let Some(heads) = c.width.checked_div(c.rms) {
        let normed = activated
            .reshape(vec![rows_dim, heads.into(), c.rms.into()])
            .rms(1e-6 / c.rms as f32);
        match c.scale {
            Some(s) => normed.scale(s),
            None => normed,
        }
    } else {
        activated
    };
    m.finish([(Role::Logits, &final_out)])
}

fn make_inputs(at: &[(u32, u32)], c: &Case, rng: &mut Noise) -> Vec<Tensor> {
    let n = at.len();
    let x = Tensor::f32(
        vec![n, c.width as usize],
        (0..n * c.width as usize).map(|_| rng.draw()).collect(),
    );
    let slots = Tensor::u32(vec![n], at.iter().map(|&(s, _)| s).collect());
    let pos = Tensor::u32(vec![n], at.iter().map(|&(_, p)| p).collect());
    if c.bf16_w {
        vec![x, slots, pos]
    } else {
        let w = Tensor::f32(
            vec![c.width as usize, c.taps as usize],
            (0..(c.width * c.taps) as usize)
                .map(|_| rng.draw())
                .collect(),
        );
        vec![x, w, slots, pos]
    }
}

fn cuda_entry(src: Source) -> &'static str {
    match src {
        Source::Fixed { entry, .. } => entry,
        Source::Made(_) => panic!("expected fixed cuda entry"),
    }
}

fn synthetic_cuda_device() -> Device {
    let mut plat = Platform::assumed(Limits::assumed());
    plat.backend = "cuda".into();
    plat.arch = "sm_121".into();
    plat.units = 48;
    plat.bandwidth = 273e9;
    Device::guess(&host()).on(plat).pinned(Pins::all(BF16_FORM))
}

#[test]
fn row1_lowering_and_guards() {
    let dev = synthetic_cuda_device();
    let sc = Some(128f32.sqrt().recip());

    let qwen_cases = [
        (
            Case::new(2048, 4, 1, 128, None, true),
            "cf_row1_rms_bf16",
            16usize,
        ),
        (Case::new(2048, 4, 1, 128, sc, true), "cf_row1_rms_bf16", 16),
        (
            Case::new(6144, 4, 1, 0, None, true),
            "cf_row1_silu_bf16",
            48,
        ),
        (
            Case::new(10240, 4, 3, 0, None, true),
            "cf_row1_silu_bf16",
            80,
        ),
        (
            Case::new(2048, 4, 1, 0, None, false),
            "cf_row1_silu_f32",
            16,
        ),
    ];

    for (case, want_entry, want_across) in qwen_cases {
        let g = build_graph(&case);
        let plan = lower(&g, 0, &[(Seqs, 6), (Rows, 1)], &dev).unwrap();
        assert_eq!(plan.steps.len(), 1, "expected single fused step");
        let step = &plan.steps[0];
        assert_eq!(cuda_entry(step.kernel.source()), want_entry);
        let Shape::Grid { across, .. } = step.kernel.launches(step)[0].shape else {
            panic!("expected grid launch");
        };
        assert_eq!(across, want_across);

        // Peek plan exposes cf_row1_commit on commit twin with identical grid.
        let peek = lower(&g, 0, &[(Seqs, 6), (Rows, 1), (PEEK, 1)], &dev).unwrap();
        let cmt_range = peek.commit();
        assert_eq!(cmt_range.len(), 1, "expected single commit step");
        let cmt_step = &peek.steps[cmt_range.start];
        assert_eq!(cuda_entry(cmt_step.kernel.source()), "cf_row1_commit");
        let Shape::Grid {
            across: cmt_across, ..
        } = cmt_step.kernel.launches(cmt_step)[0].shape
        else {
            panic!("expected grid launch on commit");
        };
        assert_eq!(cmt_across, want_across);
    }

    // Multi-row batches decline row1 and lower via conv_rows_cuda.
    let g_v = build_graph(&Case::new(2048, 4, 1, 0, None, true));
    let plan2 = lower(&g_v, 0, &[(Seqs, 6), (Rows, 2)], &dev).unwrap();
    assert_eq!(plan2.steps.len(), 1);
    assert!(
        plan2
            .steps
            .iter()
            .all(|s| !s.kernel.name().starts_with("conv_silu")),
        "rows=2 must not pick row1 rule"
    );
    assert_eq!(
        cuda_entry(plan2.steps[0].kernel.source()),
        "cc_rows32_bf16_s_io"
    );

    // BF16 activations at rows=1 still lower via conv_rows_cuda (_io).
    let bf16_act = dev
        .clone()
        .pinned(Pins::all(BF16_FORM).activations(BF16_FORM));
    let plan_bf16 = lower(&g_v, 0, &[(Seqs, 6), (Rows, 1)], &bf16_act).unwrap();
    assert_eq!(plan_bf16.steps.len(), 1);
    assert_eq!(
        cuda_entry(plan_bf16.steps[0].kernel.source()),
        "cc_rows32_bf16_s_io"
    );

    // Non-128-aligned width declines fused RMS cleanly.
    let g_bad = build_graph(&Case::new(192, 4, 1, 64, None, true));
    assert!(lower(&g_bad, 0, &[(Seqs, 6), (Rows, 1)], &dev).is_err());
}

#[test]
fn row1_live_parity() {
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let sc = Some(128f32.sqrt().recip());
    let cases = [
        Case::new(256, 4, 1, 0, None, false),
        Case::new(256, 4, 1, 0, None, true),
        Case::new(256, 4, 3, 0, None, true),
        Case::new(256, 3, 2, 0, None, true),
        Case::new(256, 4, 1, 128, None, false),
        Case::new(256, 4, 1, 128, sc, true),
        Case::new(256, 4, 1, 64, sc, false),
        Case::new(260, 4, 1, 0, None, true),
    ];

    let steps: &[(u32, u32)] = &[
        (0, 0),
        (0, 1),
        (2, 0),
        (0, 2),
        (0, 3),
        (0, 4),
        (2, 1),
        (5, 0),
        (0, 5),
        (0, 0),
    ];

    for c in cases {
        let g = build_graph(&c);
        let base_dev = Device::guess(&settings);
        let dev = if c.bf16_w {
            base_dev.pinned(Pins::all(BF16_FORM))
        } else {
            base_dev
        };
        let mut rng = Noise(0xC04F_0001 ^ (c.width << 8) ^ (c.rms << 2) ^ u64::from(c.dil));
        let static_w = c.bf16_w.then(|| {
            let vals: Vec<f32> = (0..(c.width * c.taps) as usize)
                .map(|_| rng.draw())
                .collect();
            Tensor::f32(
                vec![c.width as usize, c.taps as usize],
                BF16_FORM.roundtrip(&vals),
            )
        });
        let plan = lower(&g, 0, &[(Seqs, 6), (Rows, 1)], &dev).unwrap();
        assert_eq!(plan.steps.len(), 1);
        let mut runner = open(plan, &settings).unwrap();
        if let Some(w) = &static_w {
            runner.load(0, w.view()).unwrap();
        }
        let mut store = Store::default();
        let tol = if c.bf16_w { 1e-3 } else { 1e-4 };
        for (si, &pair) in steps.iter().enumerate() {
            let inp = make_inputs(&[pair], &c, &mut rng);
            let expected = run_kept(&g, static_w.as_slice(), &mut store, 0, &inp).unwrap();
            let views: Vec<_> = inp.iter().map(Tensor::view).collect();
            let actual = runner.run(&views).unwrap().remove(0);
            let diff = max_abs_diff(actual.floats().unwrap(), expected[0].floats().unwrap());
            assert!(
                diff < tol,
                "w={} taps={} dil={} rms={} bf16={} step={si} diff={diff:e}",
                c.width,
                c.taps,
                c.dil,
                c.rms,
                c.bf16_w
            );
        }
    }
}

#[test]
fn row1_peek_commit() {
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let c = Case {
        width: 256,
        taps: 4,
        dil: 1,
        rms: 128,
        scale: Some(128f32.sqrt().recip()),
        bf16_w: false,
    };
    let g = build_graph(&c);
    let dev = Device::guess(&settings);
    let mut rng = Noise(0x9EED_4242);
    let mut store = Store::default();

    let store_plan = lower(&g, 0, &[(Seqs, 6), (Rows, 1)], &dev).unwrap();
    let peek_plan = lower(&g, 0, &[(Seqs, 6), (Rows, 1), (PEEK, 1)], &dev).unwrap();
    let mut runner: Box<dyn Run> = open(store_plan.clone(), &settings).unwrap();

    // Advance 3 normal decode steps.
    for pos in 0..3u32 {
        let inp = make_inputs(&[(0, pos)], &c, &mut rng);
        let want = run_kept(&g, &[], &mut store, 0, &inp).unwrap();
        let vs: Vec<_> = inp.iter().map(Tensor::view).collect();
        let got = runner.run(&vs).unwrap().remove(0);
        assert!(max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap()) < 1e-4);
    }

    // Peek at pos 3 then commit zero rows.
    runner.replan(&peek_plan).unwrap();
    let reject_inp = make_inputs(&[(0, 3)], &c, &mut rng);
    let rv: Vec<_> = reject_inp.iter().map(Tensor::view).collect();
    runner.feed(&rv).unwrap();
    let fwd = runner.plan().forward();
    runner.submit(fwd).unwrap();
    let cmt = runner.plan().commit();
    runner.bind(COMMIT, 0);
    runner.submit(cmt).unwrap();

    // Peek again at pos 3 then commit one row.
    let accept_inp = make_inputs(&[(0, 3)], &c, &mut rng);
    let av: Vec<_> = accept_inp.iter().map(Tensor::view).collect();
    runner.feed(&av).unwrap();
    let fwd = runner.plan().forward();
    runner.submit(fwd).unwrap();
    let cmt = runner.plan().commit();
    runner.bind(COMMIT, 1);
    runner.submit(cmt).unwrap();
    let _ = run_kept(&g, &[], &mut store, 0, &accept_inp).unwrap();

    // Decode pos 4 and compare against accepted pos 3.
    runner.replan(&store_plan).unwrap();
    let next_inp = make_inputs(&[(0, 4)], &c, &mut rng);
    let want_next = run_kept(&g, &[], &mut store, 0, &next_inp).unwrap();
    let nv: Vec<_> = next_inp.iter().map(Tensor::view).collect();
    let got_next = runner.run(&nv).unwrap().remove(0);
    let diff = max_abs_diff(got_next.floats().unwrap(), want_next[0].floats().unwrap());
    assert!(diff < 1e-4, "post-commit row1 diff={diff:e}");
}

#[test]
fn row1_large_scale_finite() {
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let Some(s) = runs().into_iter().find(|r| r.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let c = Case::new(256, 4, 1, 128, Some(3e38), false);
    let g = build_graph(&c);
    let dev = Device::guess(&s);
    let plan = lower(&g, 0, &[(Seqs, 6), (Rows, 1)], &dev).unwrap();
    assert_eq!(plan.steps.len(), 1);
    assert_eq!(plan.steps[0].kernel.name(), "conv_silu_rms_cuda");

    // Keep large scale finite without inv * scale overflow.
    let mut w_vals = vec![0.0f32; (c.width * c.taps) as usize];
    for ch in 0..c.width as usize {
        w_vals[ch * c.taps as usize + (c.taps as usize - 1)] = 1.0;
    }
    let x_t = Tensor::f32(vec![1, c.width as usize], vec![1.0; c.width as usize]);
    let w_t = Tensor::f32(vec![c.width as usize, c.taps as usize], w_vals);
    let sl_t = Tensor::u32(vec![1], vec![0]);
    let ps_t = Tensor::u32(vec![1], vec![0]);
    let inp = vec![x_t, w_t, sl_t, ps_t];

    let mut store = Store::default();
    let want = run_kept(&g, &[], &mut store, 0, &inp).unwrap();
    let mut runner = open(plan, &s).unwrap();
    let vs: Vec<_> = inp.iter().map(Tensor::view).collect();
    let got = runner.run(&vs).unwrap().remove(0);

    let g_vals = got.floats().unwrap();
    let w_ref = want[0].floats().unwrap();
    assert!(
        g_vals.iter().all(|v| v.is_finite()),
        "expected finite output for large scale, got {:?}",
        &g_vals[..4]
    );
    let max_rel = g_vals
        .iter()
        .zip(w_ref.iter())
        .map(|(a, b)| (a - b).abs() / b.abs().max(1.0))
        .fold(0.0f32, f32::max);
    assert!(
        max_rel < 1e-5,
        "large-scale row1 rms mismatch: max_rel={max_rel:e} got={} want={}",
        g_vals[0],
        w_ref[0]
    );
}
