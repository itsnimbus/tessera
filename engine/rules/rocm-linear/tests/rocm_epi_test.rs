//! Selection and parity tests for ROCm fused epilogues.

use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::{Asked, Platform};
use tessera_graph::DimName::Rows;
use tessera_graph::{Act, Dim, Graph, Node, NodeId, Op, Port, Role, Row, Stage, TensorType};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Device, Limits, Pins, Settings, Shape, Source, Weight, lower};
use tessera_rocm_linear as _;
use tessera_run::open;
use tessera_run::testing::runs;
use tessera_testkit::graphs::linear;
use tessera_testkit::{Noise, cosine_f32};

fn rdna3_dev() -> Device {
    let platform = Platform::new(Asked {
        backend: "rocm",
        arch: "gfx1151".into(),
        name: "AMD Strix Halo".into(),
        driver: String::new(),
        limits: Limits {
            group_bytes: 64 * 1024,
            ..Limits::assumed()
        },
        units: 40,
        bandwidth: 256e9,
        integrated: true,
        memory: 112 << 30,
    });
    Device::guess(&Settings::default())
        .on(platform)
        .pinned(Pins::default().pin("w", BF16_FORM))
}

fn push_node(g: &mut Graph, op: Op, args: Vec<NodeId>, ty: TensorType) -> NodeId {
    let id = NodeId(g.nodes.len() as u32);
    g.nodes.push(Node {
        op,
        args,
        ty,
        numerics: None,
    });
    id
}

fn epi_graph(k: u64, n: u64, act: Act, mul_other: bool) -> Graph {
    let rows = [Dim::bounded(Rows, 2048)];
    let mut g = linear(&rows, k, n);
    let mm = g.entries[0].outputs[0].node;
    let ty = g.nodes[mm.0 as usize].ty.clone();
    let activated = push_node(
        &mut g,
        Op::Row(Row(vec![Stage::Act(act)])),
        vec![mm],
        ty.clone(),
    );
    let out = if mul_other {
        let port = g.entries[0].inputs.len() as u32;
        g.entries[0].inputs.push(Port {
            role: Role::Logits,
            ty: ty.clone(),
        });
        let other = push_node(&mut g, Op::Input { entry: 0, port }, Vec::new(), ty.clone());
        push_node(
            &mut g,
            Op::Row(Row(vec![Stage::Mul])),
            vec![other, activated],
            ty,
        )
    } else {
        activated
    };
    g.entries[0].outputs[0].node = out;
    g
}

fn check_select(dev: &Device, k: u64, n: u64, m: u64, act: Act, mul_other: bool, want: &str) {
    let g = epi_graph(k, n, act, mul_other);
    let plan = lower(&g, 0, &[(Rows, m)], dev).unwrap();
    let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
    assert!(
        names[0].starts_with(want),
        "k={k} n={n} m={m} act={act:?} mul={mul_other}: want {want}, got {names:?}"
    );
    assert!(
        !names
            .iter()
            .any(|nm| nm.starts_with("tiled") || nm.starts_with("map")),
        "k={k} n={n} m={m} act={act:?} mul={mul_other}: unfused {names:?}"
    );
}

#[test]
fn rocm_epi_selection() {
    let dev = rdna3_dev();
    // Attention gate: Mul(other, Sigmoid(Matmul)).
    check_select(&dev, 2304, 3072, 1, Act::Sigmoid, true, "rocm_gemv_bf16");
    check_select(&dev, 2304, 3072, 4, Act::Sigmoid, true, "rocm_mm_bf16_mv");
    check_select(&dev, 2304, 3072, 64, Act::Sigmoid, true, "rocm_mm_bf16");
    check_select(&dev, 1024, 128, 1, Act::Sigmoid, true, "rocm_gemv_bf16");
    check_select(&dev, 1024, 64, 1, Act::Sigmoid, true, "rocm_gemv_bf16");

    // Router: Sigmoid(Matmul) at m=1, m=4 split-K, and prefill.
    check_select(&dev, 2304, 128, 1, Act::Sigmoid, false, "rocm_gemv_bf16");
    check_select(
        &dev,
        2304,
        128,
        4,
        Act::Sigmoid,
        false,
        "rocm_mm_bf16_mv_sk",
    );
    check_select(&dev, 2304, 128, 64, Act::Sigmoid, false, "rocm_mm_bf16");

    // Cross-pass gates: Tanh and Mul(other, Tanh(Matmul)).
    check_select(&dev, 64, 2304, 1, Act::Tanh, true, "rocm_gemv_bf16");
    check_select(&dev, 64, 2304, 4, Act::Tanh, true, "rocm_mm_bf16_mv");
    check_select(&dev, 64, 2304, 64, Act::Tanh, true, "rocm_mm_bf16");
    check_select(&dev, 64, 2304, 1, Act::Tanh, false, "rocm_gemv_bf16");
    check_select(&dev, 64, 2304, 4, Act::Tanh, false, "rocm_mm_bf16_mv");
    check_select(&dev, 64, 2304, 64, Act::Tanh, false, "rocm_mm_bf16");

    // Verify high-occupancy grid sizing on Inkling-2 decode shapes.
    let rows = [Dim::bounded(Rows, 2048)];
    for (k, n, m, want_entry, want_across) in [
        (2304u64, 1024u64, 1u64, "rocm_gemv_bf16_r4", 512usize),
        (3072, 2304, 1, "rocm_gemv_bf16_r4", 1152),
        (2304, 3072, 1, "rocm_gemv_bf16_r4", 1536),
        (2304, 201024, 1, "rocm_gemv_bf16", 12564),
        (2304, 128, 1, "rocm_gemv_bf16_narrow", 128),
        (3072, 2304, 4, "rocm_mm_bf16_mv4", 576),
        (2304, 3072, 4, "rocm_mm_bf16_mv4", 768),
        (2304, 1024, 4, "rocm_mm_bf16_mv4", 256),
        (2304, 201024, 4, "rocm_mm_bf16_mv4", 12564),
        (3072, 2304, 8, "rocm_mm_bf16_r16", 36),
        (2304, 201024, 8, "rocm_mm_bf16_r16", 3141),
        (3072, 2304, 32, "rocm_mm_bf16_r32", 36),
        (2304, 201024, 32, "rocm_mm_bf16_r32", 3141),
        (2304, 3072, 64, "rocm_mm_bf16_r64", 48),
        (2304, 3072, 256, "rocm_mm_bf16_r64x128", 24),
        (3072, 2304, 916, "rocm_mm_bf16_r64x128", 18),
        (2304, 3072, 2048, "rocm_mm_bf16_r128", 24),
    ] {
        let g = linear(&rows, k, n);
        let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
        let step = &plan.steps[0];
        let Source::Fixed { entry, .. } = step.kernel.source() else {
            panic!("expected fixed source for {k}x{n} m={m}");
        };
        assert_eq!(entry, want_entry, "k={k} n={n} m={m}");
        let Shape::Grid { across, .. } = step.kernel.shape().unwrap() else {
            panic!("expected grid for {k}x{n} m={m}");
        };
        assert_eq!(across, want_across, "k={k} n={n} m={m}");
    }
}

fn rocm_gpu_dev() -> Option<(Settings, Device)> {
    if picked() != Some(Backend::Rocm) {
        return None;
    }
    let settings = runs()
        .into_iter()
        .find(|s| s.gpu() == Some(Backend::Rocm))?;
    let rows = [Dim::bounded(Rows, 2048)];
    let probe = lower(
        &linear(&rows, 64, 64),
        0,
        &[(Rows, 1)],
        &Device::guess(&settings),
    )
    .unwrap();
    let platform = open(probe, &settings).unwrap().platform();
    let dev = Device::default()
        .on(platform)
        .pinned(Pins::default().pin("w", BF16_FORM));
    Some((settings, dev))
}

fn check_bf16_parity(
    gpu: &(Settings, Device),
    g: &Graph,
    dims: [usize; 3],
    opts: (f32, bool, &str, f32),
    rng: &mut Noise,
) {
    let (settings, dev) = gpu;
    let [k, n, ms] = dims;
    let (scale, mul_other, want, min_cos) = opts;
    let plan = lower(g, 0, &[(Rows, ms as u64)], dev).unwrap();
    let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
    assert!(names[0].starts_with(want), "got {names:?}");
    let raw_w: Vec<f32> = (0..n * k).map(|_| rng.draw() * 0.25).collect();
    let rt_w = BF16_FORM.roundtrip(&raw_w);
    let w_t = Tensor::f32(vec![n, k], rt_w.clone());
    let x_v: Vec<f32> = (0..ms * k).map(|_| rng.draw() * 0.5 * scale).collect();
    let mut inputs = vec![Tensor::f32(vec![ms, k], x_v)];
    if mul_other {
        let o_v: Vec<f32> = (0..ms * n).map(|_| rng.draw() * 0.5).collect();
        inputs.push(Tensor::f32(vec![ms, n], o_v));
    }
    let want_y = run(g, &[w_t], 0, &inputs).unwrap();
    let mut runner = open(plan, settings).unwrap();
    runner
        .load_weight(0, &Weight::Packed(BF16_FORM, BF16_FORM.pack(&rt_w)))
        .unwrap();
    let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
    let got_y = runner.run(&views).unwrap().remove(0);
    let cos = cosine_f32(got_y.floats().unwrap(), want_y[0].floats().unwrap());
    assert!(cos >= min_cos, "dims={dims:?} scale={scale}: cos={cos}");
}

#[test]
fn rocm_epi_gpu_parity() {
    let Some(gpu) = rocm_gpu_dev() else {
        return;
    };
    let mut rng = Noise(0xE110_516A);
    for (k, n, m, act, mul_other, want) in [
        (
            2304usize,
            3072usize,
            1usize,
            Act::Sigmoid,
            true,
            "rocm_gemv_bf16",
        ),
        (1024, 128, 1, Act::Sigmoid, true, "rocm_gemv_bf16"),
        (1024, 64, 1, Act::Sigmoid, true, "rocm_gemv_bf16"),
        (264, 1025, 1, Act::Sigmoid, true, "rocm_gemv_bf16"),
        (512, 2305, 1, Act::Sigmoid, true, "rocm_gemv_bf16"),
        (2304, 3072, 4, Act::Sigmoid, true, "rocm_mm_bf16_mv"),
        (2304, 128, 4, Act::Sigmoid, true, "rocm_mm_bf16_mv_sk"),
        (256, 512, 64, Act::Sigmoid, true, "rocm_mm_bf16"),
        (2304, 128, 4, Act::Sigmoid, false, "rocm_mm_bf16_mv_sk"),
        (2304, 128, 64, Act::Sigmoid, false, "rocm_mm_bf16"),
        (64, 2304, 1, Act::Tanh, true, "rocm_gemv_bf16"),
        (64, 2304, 4, Act::Tanh, true, "rocm_mm_bf16_mv"),
        (64, 256, 64, Act::Tanh, true, "rocm_mm_bf16"),
        (64, 2304, 1, Act::Tanh, false, "rocm_gemv_bf16"),
        (64, 2304, 4, Act::Tanh, false, "rocm_mm_bf16_mv"),
        (64, 256, 64, Act::Tanh, false, "rocm_mm_bf16"),
    ] {
        let g = epi_graph(k as u64, n as u64, act, mul_other);
        check_bf16_parity(
            &gpu,
            &g,
            [k, n, m],
            (1.0, mul_other, want, 0.99999),
            &mut rng,
        );
    }
}

#[test]
fn rocm_bf16_wmma_selection() {
    let dev = rdna3_dev();
    let rows = [Dim::bounded(Rows, 2048)];
    for (k, n, m, want) in [
        (48u64, 128u64, 16u64, "rocm_mm_bf16"),
        (2304, 128, 16, "rocm_mm_bf16_sk"),
        (2304, 3072, 16, "rocm_mm_bf16"),
        (2304, 3072, 64, "rocm_mm_bf16"),
        (2304, 3072, 256, "rocm_mm_bf16"),
        (2304, 201024, 128, "rocm_mm_bf16"),
    ] {
        let g = linear(&rows, k, n);
        let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
        let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        assert_eq!(names[0], want, "k={k} n={n} m={m} got {names:?}");
    }
    let int4 = tessera_lower::form::named("int4_g32").unwrap();
    let int4_dev = dev.pinned(Pins::default().pin("w", int4));
    for (k, n, m, want_entry) in [
        (2304u64, 2304u64, 1u64, "rocm_gemv_int4"),
        (2304, 2304, 8, "rocm_mm_int4_r16_sk"),
        (2304, 3072, 32, "rocm_mm_int4_r32_sk"),
        (2304, 200058, 32, "rocm_mm_int4_r32"),
    ] {
        let g = if m == 1 {
            epi_graph(k, n, Act::Sigmoid, true)
        } else {
            linear(&rows, k, n)
        };
        let plan = lower(&g, 0, &[(Rows, m)], &int4_dev).unwrap();
        let Source::Fixed { entry, .. } = plan.steps[0].kernel.source() else {
            panic!("expected fixed source for int4 {k}x{n} m={m}");
        };
        assert_eq!(entry, want_entry, "int4 k={k} n={n} m={m}");
    }
}

#[test]
fn rocm_bf16_wmma_parity() {
    let Some(gpu) = rocm_gpu_dev() else {
        return;
    };
    let rows = [Dim::bounded(Rows, 2048)];
    let mut rng = Noise(0xBF16_77AA);
    for (k, n, m, scale, gated) in [
        (40usize, 100usize, 8usize, 1.0f32, false),
        (2304, 128, 8, 1.0, false),
        (3072, 2304, 8, 1.0, true),
        (48, 100, 16, 1.0, false),
        (2304, 128, 16, 1.0, false),
        (3072, 2304, 32, 1.0, false),
        (256, 300, 47, 1.0, false),
        (2304, 128, 64, 1.0, false),
        (512, 512, 192, 1.0, false),
        (256, 512, 128, 1.0e5, false),
        (256, 512, 64, 1.0, true),
        (256, 512, 192, 1.0, true),
        (144, 1024, 300, 1.0, false),
        (144, 3072, 1536, 1.0, true),
    ] {
        let g = if gated {
            epi_graph(k as u64, n as u64, Act::Sigmoid, true)
        } else {
            linear(&rows, k as u64, n as u64)
        };
        check_bf16_parity(
            &gpu,
            &g,
            [k, n, m],
            (scale, gated, "rocm_mm_bf16", 0.99995),
            &mut rng,
        );
    }
}
