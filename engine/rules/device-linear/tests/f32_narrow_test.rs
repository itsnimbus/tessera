//! Selection and parity tests for narrow F32 GEMV/MM.

mod common;

use tessera_device_linear as _;
use tessera_kernels as _;
use tessera_linear as _;

use common::cuda_plat;
use common::cuda_platform;
use tessera_graph::DimName::Rows;
use tessera_graph::{DType, Dim, Graph, Node, NodeId, Op, Row, Stage};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, Pins};
use tessera_lower::{Device, lower};
use tessera_run::open;
use tessera_testkit::graphs::linear;
use tessera_testkit::{Noise, max_abs_diff};

fn f32_mm_graph(n: u64, k: u64, rms: Option<f32>) -> Graph {
    let mut g = linear(&[Dim::bounded(Rows, 2048)], k, n);
    for node in &mut g.nodes {
        node.ty.dtype = DType::F32;
    }
    g.weights[0].ty.dtype = DType::F32;
    g.entries[0].inputs[0].ty.dtype = DType::F32;
    if let Some(eps) = rms {
        let mm = g.nodes.pop().unwrap();
        let x = mm.args[0];
        let xty = g.nodes[x.0 as usize].ty.clone();
        let w = mm.args[1];
        let rms_id = NodeId(g.nodes.len() as u32);
        g.nodes.push(Node {
            op: Op::Row(Row(vec![Stage::Rms { eps }])),
            args: vec![x],
            ty: xty,
            numerics: None,
        });
        g.nodes.push(Node {
            args: vec![rms_id, w],
            ..mm
        });
        g.entries[0].outputs[0].node = NodeId(g.nodes.len() as u32 - 1);
    }
    g
}

fn cuda_sm120() -> Device {
    Device::default()
        .on(cuda_plat("sm_120", 188, 1792e9, 0))
        .pinned(Pins::all(F32_FORM))
}

#[test]
fn f32_narrow_selection() {
    let dev = cuda_sm120();
    for rms in [None, Some(1e-5)] {
        let g = f32_mm_graph(8, 12288, rms);
        for (rows, want) in [
            (1u64, "fast_gemv_f32"),
            (64, "fast_mm_f32"),
            (2048, "fast_mm_f32"),
        ] {
            let plan = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
            assert_eq!(plan.steps.len(), 1);
            assert_eq!(plan.steps[0].kernel.name(), want);
        }
    }
}

fn run_cuda_cases(rms: Option<f32>, seed: u64, cases: &[(usize, usize, usize, &str)]) {
    let Some((cfg, plat)) = cuda_platform() else {
        return;
    };
    let mut rng = Noise(seed);
    for &(rows, n, k, want) in cases {
        let g = f32_mm_graph(n as u64, k as u64, rms);
        let dev = Device::guess(&cfg)
            .on(plat.clone())
            .pinned(Pins::all(F32_FORM));
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        assert_eq!(plan.steps[0].kernel.name(), want);
        let w = Tensor::f32(vec![n, k], (0..n * k).map(|_| rng.draw() * 0.1).collect());
        let scale = if rms.is_some() { 0.2 } else { 0.1 };
        let x = Tensor::f32(
            vec![rows, k],
            (0..rows * k).map(|_| rng.draw() * scale).collect(),
        );
        let expected = run(&g, std::slice::from_ref(&w), 0, std::slice::from_ref(&x)).unwrap();
        let mut runner = open(plan, &cfg).unwrap();
        runner.load(0, w.view()).unwrap();
        let got = runner.run(&[x.view()]).unwrap().remove(0);
        let diff = max_abs_diff(got.floats().unwrap(), expected[0].floats().unwrap());
        assert!(
            diff < 1e-4,
            "{want} rms={rms:?} {rows}x{n}x{k}: diff={diff:.3e}"
        );
        if rms.is_none() {
            let mut pins_bf = Pins::all(F32_FORM);
            pins_bf.activations = BF16_FORM;
            let dev_bf = Device::guess(&cfg).on(plat.clone()).pinned(pins_bf);
            let plan_bf = lower(&g, 0, &[(Rows, rows as u64)], &dev_bf).unwrap();
            assert!(plan_bf.steps.iter().any(|s| s.kernel.name() == want));
        }
    }
}

#[test]
fn f32_narrow_cuda_parity() {
    run_cuda_cases(
        None,
        2026,
        &[
            (1, 8, 12288, "fast_gemv_f32"),
            (64, 8, 12288, "fast_mm_f32"),
            (16, 12, 1024, "fast_mm_f32"),
        ],
    );
}

#[test]
fn f32_narrow_rms_parity() {
    run_cuda_cases(
        Some(1e-5),
        3031,
        &[
            (1, 8, 12288, "fast_gemv_f32"),
            (64, 8, 12288, "fast_mm_f32"),
        ],
    );
}
