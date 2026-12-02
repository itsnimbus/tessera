//! Lowering selection and CUDA GPU parity tests for fused `norm_gate_cuda`.

use tessera_cuda_kernels as _;
use tessera_kernels as _;

use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::DimName::Rows;
use tessera_graph::{Act, DType, Dim, DimExpr, Graph, PathSeg, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::{Device, Pins, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::{EntryKind, Model, Norm, Port, Role};

fn port(ty: TensorType) -> Port {
    Port {
        role: Role::Logits,
        ty,
    }
}

fn norm_gate_graph(
    heads: u64,
    width: u64,
    act: Act,
    swap_mul: bool,
    reshape_z: bool,
    expose_norm: bool,
) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 2048)]);
    let rows: DimExpr = Rows.into();
    let x_ty = TensorType::new(vec![rows.clone(), heads.into(), width.into()], DType::F32);
    let z_ty = if reshape_z {
        TensorType::new(vec![rows.clone(), (heads * width).into()], DType::F32)
    } else {
        x_ty.clone()
    };
    let w = Norm::of(m.weight(
        &[PathSeg::Field("norm".into())],
        TensorType::new(vec![width.into()], DType::F32),
    ));
    let [x, z_in] = m.entry(EntryKind::Forward, [port(x_ty), port(z_ty)]);
    let normed = x.rms_norm(&w, 1e-6);
    let z = if reshape_z {
        z_in.reshape(vec![rows, heads.into(), width.into()])
    } else {
        z_in
    };
    let gate = z.act(act);
    let out = if swap_mul {
        gate.mul(&normed)
    } else {
        normed.mul(&gate)
    };
    if expose_norm {
        m.finish([(Role::Logits, &out), (Role::Logits, &normed)])
    } else {
        m.finish([(Role::Logits, &out)])
    }
}

#[allow(clippy::too_many_arguments)]
fn check_case(
    rows: u64,
    heads: u64,
    width: u64,
    act: Act,
    w_form: &'static dyn Stored,
    swap_mul: bool,
    reshape_z: bool,
    seed: u64,
) {
    let settings = runs()
        .into_iter()
        .find(|s| s.gpu() == Some(Backend::Cuda))
        .expect("CUDA device required");
    let g = norm_gate_graph(heads, width, act, swap_mul, reshape_z, false);
    let dev = Device::guess(&settings).pinned(Pins::default().pin("norm", w_form));
    let plan = lower(&g, 0, &[(Rows, rows)], &dev).expect("lower norm_gate");
    assert!(
        plan.steps.iter().any(|s| s.rule == "norm_gate_cuda"),
        "expected norm_gate_cuda for rows={rows} heads={heads} width={width} act={act:?} form={}, got {:?}",
        w_form.name(),
        plan.steps
            .iter()
            .map(|s| (s.rule, s.kernel.name()))
            .collect::<Vec<_>>()
    );
    assert_eq!(plan.steps.len(), 1, "expected single fused step");

    let mut rng = Noise(seed);
    let len = (rows * heads * width) as usize;
    let x_vals: Vec<f32> = (0..len).map(|_| rng.draw() * 1.5).collect();
    let z_vals: Vec<f32> = (0..len).map(|_| rng.draw() * 2.5).collect();
    let w_raw: Vec<f32> = (0..width as usize).map(|_| rng.draw()).collect();
    let w_t = Tensor::f32(vec![width as usize], w_form.roundtrip(&w_raw));

    let x_shape = vec![rows as usize, heads as usize, width as usize];
    let z_shape = if reshape_z {
        vec![rows as usize, (heads * width) as usize]
    } else {
        x_shape.clone()
    };
    let x_in = Tensor::f32(x_shape, x_vals);
    let z_in = Tensor::f32(z_shape, z_vals);
    let ref_out = run(
        &g,
        std::slice::from_ref(&w_t),
        0,
        &[x_in.clone(), z_in.clone()],
    )
    .expect("interp norm_gate")
    .remove(0);

    let mut runner = open(plan, &settings).expect("open norm_gate");
    runner.load(0, w_t.view()).expect("load norm weight");
    let gpu_out = runner
        .run(&[x_in.view(), z_in.view()])
        .expect("run norm_gate")
        .remove(0);

    let max_abs = max_abs_diff(ref_out.floats().unwrap(), gpu_out.floats().unwrap());
    let cos = cosine_f32(ref_out.floats().unwrap(), gpu_out.floats().unwrap());
    assert!(
        max_abs <= 1e-5 && cos >= 0.999999,
        "norm_gate mismatch rows={rows} heads={heads} width={width} act={act:?} form={}: max_abs={max_abs:e} cos={cos:.10}",
        w_form.name()
    );
}

#[test]
fn norm_gate_cuda_parity() {
    if picked() != Some(Backend::Cuda) {
        return;
    }
    // Single-row 48x128 Sigmoid gate with reshaped z.
    check_case(1, 48, 128, Act::Sigmoid, F32_FORM, false, true, 101);
    check_case(1, 48, 128, Act::Sigmoid, BF16_FORM, false, true, 102);
    // SiLU gate with swapped Mul operands.
    check_case(1, 48, 128, Act::Silu, F32_FORM, true, false, 103);
    check_case(1, 48, 128, Act::Silu, BF16_FORM, true, true, 104);
    // Four-warp path above 256 rows.
    check_case(8, 48, 128, Act::Sigmoid, BF16_FORM, false, true, 105);
    // General multi-trip widths besides 128.
    check_case(2, 6, 256, Act::Sigmoid, F32_FORM, false, false, 106);
    check_case(2, 6, 64, Act::Silu, BF16_FORM, true, false, 107);
}

#[test]
fn norm_gate_root_guard() {
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let g = norm_gate_graph(48, 128, Act::Sigmoid, false, false, true);
    let dev = Device::guess(&settings).pinned(Pins::default().pin("norm", BF16_FORM));
    let plan = lower(&g, 0, &[(Rows, 1)], &dev).expect("lower shared norm");
    assert!(
        plan.steps.iter().all(|s| s.rule != "norm_gate_cuda"),
        "norm_gate_cuda must not fuse when RmsNorm output is a root"
    );
}

#[test]
fn norm_gate_large_weight() {
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let g = norm_gate_graph(2, 128, Act::Sigmoid, false, false, false);
    let dev = Device::guess(&settings).pinned(Pins::default().pin("norm", F32_FORM));
    let plan = lower(&g, 0, &[(Rows, 1)], &dev).expect("lower large weight");
    assert_eq!(plan.steps.len(), 1);
    assert_eq!(plan.steps[0].rule, "norm_gate_cuda");

    // Large weight stays finite without inv * w overflow.
    let x_in = Tensor::f32(vec![1, 2, 128], vec![0.5; 256]);
    let z_in = Tensor::f32(vec![1, 2, 128], vec![0.0; 256]);
    let w_t = Tensor::f32(vec![128], vec![3e38; 128]);
    let want = run(
        &g,
        std::slice::from_ref(&w_t),
        0,
        &[x_in.clone(), z_in.clone()],
    )
    .expect("interp large weight")
    .remove(0);
    let mut runner = open(plan, &settings).expect("open large weight");
    runner.load(0, w_t.view()).expect("load large weight");
    let got = runner
        .run(&[x_in.view(), z_in.view()])
        .expect("run large weight")
        .remove(0);
    let gv = got.floats().unwrap();
    let wv = want.floats().unwrap();
    assert!(
        gv.iter().all(|v| v.is_finite()),
        "non-finite output: {:?}",
        &gv[..4]
    );
    let max_rel = gv
        .iter()
        .zip(wv.iter())
        .map(|(a, b)| (a - b).abs() / b.abs().max(1.0))
        .fold(0.0f32, f32::max);
    assert!(max_rel < 1e-5, "large-weight mismatch max_rel={max_rel:e}");
}
