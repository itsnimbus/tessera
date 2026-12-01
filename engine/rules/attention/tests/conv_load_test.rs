//! Analytical load model and Spark selection checks for ragged conv.

use tessera_attention as _;
use tessera_kernels as _;

use tessera_gpukit::backend::{Backend as GpuBackend, picked};
use tessera_graph::DimName::{self, Hidden, Rows, Seqs};
use tessera_graph::{DType, Dim, DimExpr, Graph, TensorType};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::{Backend, Device, Limits, PEEK, Platform, Shape, Source, lower};
use tessera_run::open;
use tessera_run_device::testing::{host, runs};
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{EntryKind, Model, Port, Role};

const RULE: &str = "conv_span";

fn dynamic_conv_graph(width: u64, max_rows: u64, taps: u64) -> Graph {
    let dims = vec![
        Dim::bounded(Seqs, 4),
        Dim::bounded(Rows, max_rows),
        Dim::fixed(Hidden, width),
    ];
    let m = Model::new(dims);
    let port = |role, shape: Vec<DimExpr>, dtype| Port {
        role,
        ty: TensorType::new(shape, dtype),
    };
    let rows: DimExpr = Rows.into();
    let w_shape = vec![rows.clone(), Hidden.into(), taps.into()];
    let [x, w, s, p, res] = m.entry(
        EntryKind::Step,
        [
            port(Role::Tokens, vec![rows.clone(), Hidden.into()], DType::F32),
            port(Role::Tokens, w_shape, DType::F32),
            port(Role::Slots, vec![rows.clone()], DType::U32),
            port(Role::Positions, vec![rows.clone()], DType::U32),
            port(Role::Tokens, vec![rows, Hidden.into()], DType::F32),
        ],
    );
    let state = TensorType::new(
        vec![Seqs.into(), (taps - 1).into(), Hidden.into()],
        DType::F32,
    );
    let y = x.conv_rows_dynamic(&w, 1, &m.kept(state), [&s, &p]);
    let out = res.add(&x.add(&y).scale(5f32.sqrt().recip()));
    m.finish([(Role::Logits, &out)])
}

#[test]
fn spark_conv_selection() {
    let dev = Device::guess(&host()).on(Platform {
        backend: "cuda".into(),
        arch: "sm_121".into(),
        units: 48,
        bandwidth: 273e9,
        ..Platform::assumed(Limits::assumed())
    });
    let plan = lower(
        &dynamic_conv_graph(1024, 2048, 4),
        0,
        &[(Seqs, 4), (Rows, 2048)],
        &dev,
    )
    .unwrap();
    let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
    assert!(names.contains(&"conv_span_cuda"), "got {names:?}");
}

#[test]
fn conv_commit_load_distinct() {
    let g = dynamic_conv_graph(1024, 2048, 4);
    let dev = Device::guess(&host()).favoring(RULE);
    let plan = lower(&g, 0, &[(Seqs, 4), (Rows, 2048), (PEEK, 1)], &dev).unwrap();
    let peek = &plan
        .steps
        .iter()
        .find(|s| s.kernel.name() == RULE)
        .expect("conv_span peek step")
        .kernel;
    let commit = peek.commit().expect("conv_span commit twin");
    assert_ne!(peek.load_key(), commit.load_key());
    let peek_load = peek.load(0).expect("peek load");
    let commit_load = commit.load(0).expect("commit load");
    let state_bytes = (4 * 4 * 3 * 1024) as f64;
    let meta_bytes = (8 * 2048) as f64;
    assert_eq!(peek_load.threads, 2048 * 1024);
    assert_eq!(peek_load.reads.len(), 3);
    assert!(peek_load.written > state_bytes);
    assert!(peek_load.trip.float > 0.0);
    assert_eq!(commit_load.threads, 4 * 1024);
    assert_eq!(commit_load.reads, vec![state_bytes, meta_bytes]);
    assert_eq!(commit_load.written, state_bytes);
    assert_eq!(commit_load.trip.float, 0.0);
}

fn cuda_text(src: Source) -> &'static str {
    match src {
        Source::Fixed { text, .. } => text[Backend::Cuda],
        Source::Made(_) | Source::Prebuilt { .. } => panic!("expected fixed cuda source"),
    }
}

fn cuda_entry(src: Source) -> &'static str {
    match src {
        Source::Fixed { entry, .. } => entry,
        Source::Made(_) | Source::Prebuilt { .. } => panic!("expected fixed cuda source"),
    }
}

#[test]
fn conv_knobs_lower() {
    let base_dev = Device::guess(&host()).on(Platform {
        backend: "cuda".into(),
        arch: "sm_121".into(),
        units: 48,
        bandwidth: 273e9,
        ..Platform::assumed(Limits::assumed())
    });
    let g_span = dynamic_conv_graph(1024, 2048, 4);
    let base_plan = lower(&g_span, 0, &[(Seqs, 4), (Rows, 2048)], &base_dev).unwrap();
    let base_step = base_plan
        .steps
        .iter()
        .find(|s| s.kernel.name() == "conv_span_cuda")
        .expect("default conv_span_cuda step");
    assert_eq!(cuda_entry(base_step.kernel.source()), "cc_span64_f32_d");
    let base_src = cuda_text(base_step.kernel.source());
    assert!(
        !base_src
            .lines()
            .take(5)
            .any(|l| l.starts_with("#define CC_"))
    );

    let mut tuned_dev = base_dev.clone();
    for spec in [
        "conv_span_cuda:warps=4",
        "conv_span_cuda:rtile=32",
        "conv_span_cuda:min_blocks=4",
    ] {
        tuned_dev.knobs.parse(spec).unwrap();
    }
    let tuned_plan = lower(&g_span, 0, &[(Seqs, 4), (Rows, 2048)], &tuned_dev).unwrap();
    let tuned_step = tuned_plan
        .steps
        .iter()
        .find(|s| s.kernel.name() == "conv_span_cuda")
        .expect("tuned conv_span_cuda step");
    assert_ne!(base_step.kernel.load_key(), tuned_step.kernel.load_key());
    assert_eq!(
        cuda_entry(tuned_step.kernel.source()),
        "cc_span64_f32_d_w4_r32"
    );
    let src = cuda_text(tuned_step.kernel.source());
    assert!(src.contains("#define CC_SPAN_CUSTOM 1"), "{src}");
    assert!(src.contains("#define CC_SPAN_WARPS 4"), "{src}");
    assert!(src.contains("#define CC_SPAN_RTILE 32"), "{src}");
    assert!(src.contains("#define CC_SPAN_BLK 4"), "{src}");
    let launches = tuned_step.kernel.launches(tuned_step);
    assert_eq!(launches.len(), 2);
    assert!(matches!(
        launches[0].shape,
        Shape::Grid { threads: 128, .. }
    ));

    // Custom rtile alone still isolates entry from default override.
    let mut rtile_dev = base_dev.clone();
    rtile_dev.knobs.parse("conv_span_cuda:rtile=32").unwrap();
    let rtile_plan = lower(&g_span, 0, &[(Seqs, 4), (Rows, 2048)], &rtile_dev).unwrap();
    let rtile_step = rtile_plan
        .steps
        .iter()
        .find(|s| s.kernel.name() == "conv_span_cuda")
        .expect("rtile conv_span_cuda step");
    assert_eq!(
        cuda_entry(rtile_step.kernel.source()),
        "cc_span64_f32_d_w2_r32"
    );

    // High warps auto-cap default CC_SPAN_BLK within 1024 threads/SM.
    let mut wide_dev = base_dev.clone();
    wide_dev.knobs.parse("conv_span_cuda:warps=16").unwrap();
    let wide_plan = lower(&g_span, 0, &[(Seqs, 4), (Rows, 2048)], &wide_dev).unwrap();
    let wide_step = wide_plan
        .steps
        .iter()
        .find(|s| s.kernel.name() == "conv_span_cuda")
        .expect("wide conv_span_cuda step");
    assert_eq!(
        cuda_entry(wide_step.kernel.source()),
        "cc_span64_f32_d_w16_r16"
    );
    assert!(cuda_text(wide_step.kernel.source()).contains("#define CC_SPAN_BLK 2"));

    // Impossible warps * 32 * min_blocks > 1024 declines conv_span_cuda.
    let mut bad_dev = base_dev.clone();
    bad_dev.knobs.parse("conv_span_cuda:warps=16").unwrap();
    bad_dev.knobs.parse("conv_span_cuda:min_blocks=16").unwrap();
    let bad_plan = lower(&g_span, 0, &[(Seqs, 4), (Rows, 2048)], &bad_dev).unwrap();
    assert!(
        bad_plan
            .steps
            .iter()
            .all(|s| s.kernel.name() != "conv_span_cuda"),
        "impossible 16 warps x 16 min_blocks must decline conv_span_cuda"
    );

    // Lowering short batches respects span_rows and conv_rows_cuda:min_blocks.
    let g_short = dynamic_conv_graph(1024, 32, 4);
    let mut rows_dev = base_dev.clone();
    rows_dev.knobs.parse("conv_rows_cuda:min_blocks=4").unwrap();
    let rows_plan = lower(&g_short, 0, &[(Seqs, 4), (Rows, 32)], &rows_dev).unwrap();
    let rows_step = rows_plan
        .steps
        .iter()
        .find(|s| s.kernel.name() == "conv_rows_cuda")
        .expect("conv_rows_cuda step");
    assert!(cuda_text(rows_step.kernel.source()).contains("#define CC_ROWS_BLK 4"));

    let mut flip_dev = base_dev;
    flip_dev.knobs.parse("conv_span_cuda:span_rows=16").unwrap();
    let flip_plan = lower(&g_short, 0, &[(Seqs, 4), (Rows, 32)], &flip_dev).unwrap();
    assert!(
        flip_plan
            .steps
            .iter()
            .any(|s| s.kernel.name() == "conv_span_cuda"),
        "span_rows=16 should route rows=32 to conv_span_cuda"
    );
}

fn plain_conv_graph(width: u64, taps: u64) -> Graph {
    let dims = vec![
        Dim::bounded(Seqs, 4),
        Dim::bounded(Rows, 512),
        Dim::fixed(Hidden, width),
    ];
    let m = Model::new(dims);
    let port = |role, shape: Vec<DimExpr>, dtype| Port {
        role,
        ty: TensorType::new(shape, dtype),
    };
    let rows: DimExpr = Rows.into();
    let [x, w, slots, positions] = m.entry(
        EntryKind::Step,
        [
            port(Role::Tokens, vec![rows.clone(), Hidden.into()], DType::F32),
            port(Role::Tokens, vec![Hidden.into(), taps.into()], DType::F32),
            port(Role::Slots, vec![rows.clone()], DType::U32),
            port(Role::Positions, vec![rows], DType::U32),
        ],
    );
    let state = TensorType::new(
        vec![Seqs.into(), (taps - 1).into(), Hidden.into()],
        DType::F32,
    );
    let y = x.conv_rows_dynamic(&w, 1, &m.kept(state), [&slots, &positions]);
    m.finish([(Role::Logits, &y)])
}

fn feeds(at: &[(u32, u32)], width: usize, taps: usize, draws: &mut Noise) -> Vec<Tensor> {
    let rows = at.len();
    let x = Tensor::f32(
        vec![rows, width],
        (0..rows * width).map(|_| draws.draw()).collect(),
    );
    let w = Tensor::f32(
        vec![width, taps],
        (0..width * taps).map(|_| draws.draw()).collect(),
    );
    let slots = Tensor::u32(vec![rows], at.iter().map(|&(s, _)| s).collect());
    let pos = Tensor::u32(vec![rows], at.iter().map(|&(_, p)| p).collect());
    vec![x, w, slots, pos]
}

fn sizes(rows: usize) -> [(DimName, u64); 2] {
    [(Seqs, 4), (Rows, rows as u64)]
}

fn run_of(slot: u32, start: u32, count: usize) -> Vec<(u32, u32)> {
    (0..count).map(|i| (slot, start + i as u32)).collect()
}

fn interleaved(rows: usize) -> Vec<(u32, u32)> {
    (0..rows)
        .map(|i| ((i % 2) as u32, (i / 2) as u32))
        .collect()
}

#[test]
fn conv_knobs_parity() {
    if picked() != Some(GpuBackend::Cuda) {
        return;
    }
    let Some(settings) = runs()
        .into_iter()
        .find(|s| s.gpu() == Some(GpuBackend::Cuda))
    else {
        return;
    };
    let g = plain_conv_graph(256, 4);
    for (specs, step1, step2) in [
        (
            &[
                "conv_span_cuda:warps=1",
                "conv_span_cuda:rtile=64",
                "conv_span_cuda:min_blocks=4",
            ][..],
            interleaved(80),
            run_of(0, 40, 80),
        ),
        (
            &[
                "conv_span_cuda:warps=4",
                "conv_span_cuda:rtile=32",
                "conv_span_cuda:min_blocks=4",
            ][..],
            interleaved(96),
            run_of(1, 48, 80),
        ),
        (
            &["conv_span_cuda:span_rows=16", "conv_rows_cuda:min_blocks=4"][..],
            run_of(0, 0, 24),
            run_of(0, 24, 12),
        ),
    ] {
        let mut live_dev = Device::guess(&settings);
        for spec in specs {
            live_dev.knobs.parse(spec).unwrap();
        }
        let mut draws = Noise(0xC047_A00B);
        let mut store = Store::default();
        let in1 = feeds(&step1, 256, 4, &mut draws);
        let want1 = run_kept(&g, &[], &mut store, 0, &in1).unwrap();
        let plan1 = lower(&g, 0, &sizes(step1.len()), &live_dev).unwrap();
        let mut runner = open(plan1, &settings).unwrap();
        let v1: Vec<_> = in1.iter().map(Tensor::view).collect();
        let got1 = runner.run(&v1).unwrap().remove(0);
        let off1 = max_abs_diff(got1.floats().unwrap(), want1[0].floats().unwrap());
        assert!(off1 < 1e-4, "specs={specs:?} step1 off={off1:e}");

        let in2 = feeds(&step2, 256, 4, &mut draws);
        let want2 = run_kept(&g, &[], &mut store, 0, &in2).unwrap();
        let plan2 = lower(&g, 0, &sizes(step2.len()), &live_dev).unwrap();
        runner.replan(&plan2).unwrap();
        let v2: Vec<_> = in2.iter().map(Tensor::view).collect();
        let got2 = runner.run(&v2).unwrap().remove(0);
        let off2 = max_abs_diff(got2.floats().unwrap(), want2[0].floats().unwrap());
        assert!(off2 < 1e-4, "specs={specs:?} step2 off={off2:e}");
    }
}
