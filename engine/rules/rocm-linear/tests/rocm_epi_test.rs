//! Selection and parity tests for ROCm fused epilogues.

use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::{Asked, Platform};
use tessera_graph::DimName::Rows;
use tessera_graph::{Act, Dim, Graph, Node, NodeId, Op, Port, Role, Row, Stage, TensorType};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Device, Limits, Pins, Settings, Weight, lower};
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
}

#[test]
fn rocm_epi_gpu_parity() {
    if picked() != Some(Backend::Rocm) {
        return;
    }
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Rocm)) else {
        return;
    };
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
    let mut rng = Noise(0xE110_516A);

    for (k, n, m, act, mul_other, want) in [
        (
            2304usize,
            3072usize,
            1u64,
            Act::Sigmoid,
            true,
            "rocm_gemv_bf16",
        ),
        (1024, 128, 1, Act::Sigmoid, true, "rocm_gemv_bf16"),
        (1024, 64, 1, Act::Sigmoid, true, "rocm_gemv_bf16"),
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
        let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
        let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        assert!(names[0].starts_with(want), "got {names:?}");
        let raw_w: Vec<f32> = (0..n * k).map(|_| rng.draw() * 0.25).collect();
        let rt_w = BF16_FORM.roundtrip(&raw_w);
        let w_t = Tensor::f32(vec![n, k], rt_w.clone());
        let ms = m as usize;
        let x_v: Vec<f32> = (0..ms * k).map(|_| rng.draw() * 0.5).collect();
        let x_t = Tensor::f32(vec![ms, k], x_v);
        let mut inputs = vec![x_t];
        if mul_other {
            let o_v: Vec<f32> = (0..ms * n).map(|_| rng.draw() * 0.5).collect();
            inputs.push(Tensor::f32(vec![ms, n], o_v));
        }
        let want_y = run(&g, &[w_t], 0, &inputs).unwrap();
        let mut runner = open(plan, &settings).unwrap();
        runner
            .load_weight(0, &Weight::Packed(BF16_FORM, BF16_FORM.pack(&rt_w)))
            .unwrap();
        let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
        let got_y = runner.run(&views).unwrap().remove(0);
        let cos = cosine_f32(got_y.floats().unwrap(), want_y[0].floats().unwrap());
        assert!(
            cos >= 0.99999,
            "k={k} n={n} m={m} act={act:?} mul={mul_other}: cos={cos}"
        );
    }
}
