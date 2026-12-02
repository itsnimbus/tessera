//! Lowering and CUDA parity tests for fused `shared_mlp` rules.

use tessera_cuda_kernels as _;
use tessera_kernels as _;
use tessera_linear as _;

use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::DimName::Rows;
use tessera_graph::{Act, DType, Dim, DimExpr, Graph, PathSeg, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, Load as Stored, named};
use tessera_lower::{Device, Pins, explain, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::{EntryKind, Linear, Model, Port, Role};

fn swiglu_graph(n: u64, k: u64, swap_mul: bool, expose_up: bool) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 64)]);
    let rows: DimExpr = Rows.into();
    let w_ty = TensorType::new(vec![n.into(), k.into()], DType::F32);
    let wg = Linear::of(m.weight(&[PathSeg::Field("w_gate".into())], w_ty.clone()));
    let wu = Linear::of(m.weight(&[PathSeg::Field("w_up".into())], w_ty));
    let [x] = m.entry(
        EntryKind::Forward,
        [Port {
            role: Role::Logits,
            ty: TensorType::new(vec![rows, k.into()], DType::F32),
        }],
    );
    let silu = x.matmul(&wg).act(Act::Silu);
    let up = x.matmul(&wu);
    let out = if swap_mul {
        up.mul(&silu)
    } else {
        silu.mul(&up)
    };
    if expose_up {
        m.finish([(Role::Logits, &out), (Role::Logits, &up)])
    } else {
        m.finish([(Role::Logits, &out)])
    }
}

fn down_scaled_graph(
    n: u64,
    k: u64,
    with_residual: bool,
    swap_mul: bool,
    swap_add: bool,
    expose_mul: bool,
) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 64)]);
    let rows: DimExpr = Rows.into();
    let w = Linear::of(m.weight(
        &[PathSeg::Field("w_down".into())],
        TensorType::new(vec![n.into(), k.into()], DType::F32),
    ));
    let mut ports = vec![
        Port {
            role: Role::Logits,
            ty: TensorType::new(vec![rows.clone(), k.into()], DType::F32),
        },
        Port {
            role: Role::Logits,
            ty: TensorType::new(vec![rows.clone(), 1u64.into()], DType::F32),
        },
    ];
    if with_residual {
        ports.push(Port {
            role: Role::Logits,
            ty: TensorType::new(vec![rows, n.into()], DType::F32),
        });
    }
    let ins = m.entry_many(EntryKind::Forward, &ports);
    let mat = ins[0].matmul(&w);
    let g_exp = ins[1].expand(1, n);
    let scaled = if swap_mul {
        g_exp.mul(&mat)
    } else {
        mat.mul(&g_exp)
    };
    let out = if with_residual {
        if swap_add {
            scaled.add(&ins[2])
        } else {
            ins[2].add(&scaled)
        }
    } else {
        scaled.clone()
    };
    if expose_mul {
        m.finish([(Role::Logits, &out), (Role::Logits, &scaled)])
    } else {
        m.finish([(Role::Logits, &out)])
    }
}

fn check_swiglu(n: u64, k: u64, form: &'static dyn Stored, swap_mul: bool, seed: u64) {
    let settings = runs()
        .into_iter()
        .find(|s| s.gpu() == Some(Backend::Cuda))
        .expect("CUDA device required");
    let g = swiglu_graph(n, k, swap_mul, false);
    let dev = Device::guess(&settings).pinned(Pins::all(form));
    let plan = lower(&g, 0, &[(Rows, 1)], &dev).expect("lower swiglu");
    assert!(
        plan.steps.iter().any(|s| s.rule == "shared_swiglu_cuda"),
        "expected shared_swiglu_cuda for n={n} k={k} form={}, got {:?}\nEXPLAIN:\n{:#?}",
        form.name(),
        plan.steps
            .iter()
            .map(|s| (s.rule, s.kernel.name()))
            .collect::<Vec<_>>(),
        explain(&g, 0, &[(Rows, 1)], &dev).unwrap()
    );
    assert_eq!(plan.steps.len(), 1, "expected single fused SwiGLU step");

    let mut rng = Noise(seed);
    let x_vals: Vec<f32> = (0..k as usize).map(|_| rng.draw() * 0.5).collect();
    let wg_raw: Vec<f32> = (0..(n * k) as usize).map(|_| rng.draw() * 0.25).collect();
    let wu_raw: Vec<f32> = (0..(n * k) as usize).map(|_| rng.draw() * 0.25).collect();
    let wg_t = Tensor::f32(vec![n as usize, k as usize], form.roundtrip(&wg_raw));
    let wu_t = Tensor::f32(vec![n as usize, k as usize], form.roundtrip(&wu_raw));

    let x_in = Tensor::f32(vec![1, k as usize], x_vals);
    let weights = vec![wg_t.clone(), wu_t.clone()];
    let ref_out = run(&g, &weights, 0, std::slice::from_ref(&x_in))
        .expect("interp swiglu")
        .remove(0);

    let mut runner = open(plan, &settings).expect("open swiglu");
    runner.load(0, wg_t.view()).expect("load w_gate");
    runner.load(1, wu_t.view()).expect("load w_up");
    let gpu_out = runner.run(&[x_in.view()]).expect("run swiglu").remove(0);

    let max_abs = max_abs_diff(ref_out.floats().unwrap(), gpu_out.floats().unwrap());
    let cos = cosine_f32(ref_out.floats().unwrap(), gpu_out.floats().unwrap());
    assert!(
        max_abs <= 1e-4 && cos >= 0.999999,
        "swiglu mismatch n={n} k={k} form={}: max_abs={max_abs:e} cos={cos:.10}",
        form.name()
    );
}

fn check_down(
    n: u64,
    k: u64,
    form: &'static dyn Stored,
    with_residual: bool,
    swap_mul: bool,
    swap_add: bool,
    seed: u64,
) {
    let settings = runs()
        .into_iter()
        .find(|s| s.gpu() == Some(Backend::Cuda))
        .expect("CUDA device required");
    let g = down_scaled_graph(n, k, with_residual, swap_mul, swap_add, false);
    let dev = Device::guess(&settings).pinned(Pins::all(form));
    let plan = lower(&g, 0, &[(Rows, 1)], &dev).expect("lower down_scaled");
    assert!(
        plan.steps
            .iter()
            .any(|s| s.rule == "shared_down_scaled_cuda"),
        "expected shared_down_scaled_cuda for n={n} k={k} form={} res={with_residual}, got {:?}",
        form.name(),
        plan.steps
            .iter()
            .map(|s| (s.rule, s.kernel.name()))
            .collect::<Vec<_>>()
    );
    assert_eq!(plan.steps.len(), 1, "expected single fused down step");

    let mut rng = Noise(seed);
    let x_vals: Vec<f32> = (0..k as usize).map(|_| rng.draw() * 0.5).collect();
    let s_vals = vec![0.63125f32];
    let w_raw: Vec<f32> = (0..(n * k) as usize).map(|_| rng.draw() * 0.25).collect();
    let w_t = Tensor::f32(vec![n as usize, k as usize], form.roundtrip(&w_raw));

    let mut ins = vec![
        Tensor::f32(vec![1, k as usize], x_vals),
        Tensor::f32(vec![1, 1], s_vals),
    ];
    if with_residual {
        let r_vals: Vec<f32> = (0..n as usize).map(|_| rng.draw()).collect();
        ins.push(Tensor::f32(vec![1, n as usize], r_vals));
    }
    let ref_out = run(&g, std::slice::from_ref(&w_t), 0, &ins)
        .expect("interp down_scaled")
        .remove(0);

    let mut runner = open(plan, &settings).expect("open down_scaled");
    runner.load(0, w_t.view()).expect("load w_down");
    let views: Vec<_> = ins.iter().map(Tensor::view).collect();
    let gpu_out = runner.run(&views).expect("run down_scaled").remove(0);

    let max_abs = max_abs_diff(ref_out.floats().unwrap(), gpu_out.floats().unwrap());
    let cos = cosine_f32(ref_out.floats().unwrap(), gpu_out.floats().unwrap());
    assert!(
        max_abs <= 1e-4 && cos >= 0.999999,
        "down_scaled mismatch n={n} k={k} form={} res={with_residual}: max_abs={max_abs:e} cos={cos:.10}",
        form.name()
    );
}

#[test]
fn shared_mlp_cuda_parity() {
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let forms = [
        BF16_FORM,
        named("mxfp8").expect("mxfp8 form"),
        named("int4_g32").expect("int4_g32 form"),
    ];
    for (idx, form) in forms.into_iter().enumerate() {
        let base = 200 + (idx as u64) * 20;
        // Exact Qwen 3.8 SharedMlp shapes.
        check_swiglu(640, 2560, form, false, base);
        check_down(2560, 640, form, true, false, false, base + 1);
        check_down(2560, 640, form, false, true, false, base + 2);
        // Unaligned and minimal edge shapes across rows and groups.
        check_swiglu(1, 32, form, false, base + 9);
        check_down(1, 32, form, true, false, false, base + 10);
        check_swiglu(19, 32, form, true, base + 3);
        check_swiglu(17, 96, form, false, base + 4);
        check_swiglu(33, 160, form, true, base + 5);
        check_down(19, 32, form, true, true, true, base + 6);
        check_down(17, 96, form, true, false, true, base + 7);
        check_down(33, 160, form, false, false, false, base + 8);
    }
}

#[test]
fn shared_mlp_cuda_guards() {
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let dev = Device::guess(&settings).pinned(Pins::all(BF16_FORM));

    // Shared `up` root must not be fused.
    let g_root = swiglu_graph(640, 2560, false, true);
    let plan = lower(&g_root, 0, &[(Rows, 1)], &dev).expect("lower swiglu root");
    assert!(plan.steps.iter().all(|s| s.rule != "shared_swiglu_cuda"));

    // Multi-row must not fire single-row rules.
    let g_swi = swiglu_graph(640, 2560, false, false);
    let plan = lower(&g_swi, 0, &[(Rows, 2)], &dev).expect("lower swiglu rows=2");
    assert!(plan.steps.iter().all(|s| s.rule != "shared_swiglu_cuda"));

    let g_down = down_scaled_graph(2560, 640, true, false, false, false);
    let plan = lower(&g_down, 0, &[(Rows, 2)], &dev).expect("lower down rows=2");
    assert!(
        plan.steps
            .iter()
            .all(|s| s.rule != "shared_down_scaled_cuda")
    );

    // Shared mul root prevents Add fusion.
    let g_exp = down_scaled_graph(2560, 640, true, false, false, true);
    let plan = lower(&g_exp, 0, &[(Rows, 1)], &dev).expect("lower down root");
    assert!(
        plan.steps
            .iter()
            .all(|s| s.kernel.name() != "shared_down_scaled_add_cuda_bf16")
    );
}

fn assert_finite_close(got: &[f32], want: &[f32], label: &str) {
    assert!(
        got.iter().all(|v| v.is_finite()),
        "{label}: non-finite GPU output: {got:?} (want {want:?})"
    );
    let max_rel = got
        .iter()
        .zip(want.iter())
        .map(|(a, b)| (a - b).abs() / b.abs().max(1.0))
        .fold(0.0f32, f32::max);
    assert!(
        max_rel <= 1e-5,
        "{label}: finite-range mismatch max_rel={max_rel:e} got={got:?} want={want:?}"
    );
}

fn check_swiglu_finite_range(form: &'static dyn Stored, x_big: f32, w_val: f32) {
    let settings = runs()
        .into_iter()
        .find(|s| s.gpu() == Some(Backend::Cuda))
        .expect("CUDA device required");
    let g = swiglu_graph(2, 32, false, false);
    let dev = Device::guess(&settings).pinned(Pins::all(form));
    let plan = lower(&g, 0, &[(Rows, 1)], &dev).expect("lower swiglu range");
    assert_eq!(plan.steps.len(), 1);
    assert_eq!(plan.steps[0].rule, "shared_swiglu_cuda");

    let mut x_vals = vec![0.0f32; 32];
    x_vals[0] = x_big;
    x_vals[1] = 1.0;
    let mut wg_raw = vec![0.0f32; 64];
    let mut wu_raw = vec![0.0f32; 64];
    wg_raw[0] = w_val;
    wu_raw[1] = 1.0;
    wg_raw[33] = 1.0;
    wu_raw[32] = w_val;

    let wg_t = Tensor::f32(vec![2, 32], form.roundtrip(&wg_raw));
    let wu_t = Tensor::f32(vec![2, 32], form.roundtrip(&wu_raw));
    let x_in = Tensor::f32(vec![1, 32], x_vals);
    let want = run(
        &g,
        &[wg_t.clone(), wu_t.clone()],
        0,
        std::slice::from_ref(&x_in),
    )
    .expect("interp swiglu range")
    .remove(0);

    let mut runner = open(plan, &settings).expect("open swiglu range");
    runner.load(0, wg_t.view()).expect("load w_gate");
    runner.load(1, wu_t.view()).expect("load w_up");
    let got = runner
        .run(&[x_in.view()])
        .expect("run swiglu range")
        .remove(0);
    assert_finite_close(
        got.floats().unwrap(),
        want.floats().unwrap(),
        &format!("swiglu_range_{}", form.name()),
    );
}

fn check_down_finite_range(form: &'static dyn Stored, with_residual: bool, x_big: f32, w_val: f32) {
    let settings = runs()
        .into_iter()
        .find(|s| s.gpu() == Some(Backend::Cuda))
        .expect("CUDA device required");
    let g = down_scaled_graph(2, 32, with_residual, false, false, false);
    let dev = Device::guess(&settings).pinned(Pins::all(form));
    let plan = lower(&g, 0, &[(Rows, 1)], &dev).expect("lower down range");
    assert_eq!(plan.steps.len(), 1);
    assert_eq!(plan.steps[0].rule, "shared_down_scaled_cuda");

    let mut x_vals = vec![0.0f32; 32];
    x_vals[0] = x_big;
    let mut w_raw = vec![0.0f32; 64];
    w_raw[0] = w_val;
    w_raw[32] = -w_val;

    let w_t = Tensor::f32(vec![2, 32], form.roundtrip(&w_raw));
    let mut ins = vec![
        Tensor::f32(vec![1, 32], x_vals),
        Tensor::f32(vec![1, 1], vec![1.0]),
    ];
    if with_residual {
        ins.push(Tensor::f32(vec![1, 2], vec![0.0, 0.0]));
    }
    let want = run(&g, std::slice::from_ref(&w_t), 0, &ins)
        .expect("interp down range")
        .remove(0);

    let mut runner = open(plan, &settings).expect("open down range");
    runner.load(0, w_t.view()).expect("load w_down");
    let views: Vec<_> = ins.iter().map(Tensor::view).collect();
    let got = runner.run(&views).expect("run down range").remove(0);
    assert_finite_close(
        got.floats().unwrap(),
        want.floats().unwrap(),
        &format!("down_range_{}_res={with_residual}", form.name()),
    );
}

#[test]
fn shared_mlp_range_test() {
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let mxfp8 = named("mxfp8").expect("mxfp8 form");
    let int4 = named("int4_g32").expect("int4_g32 form");

    // MXFP8: `2^121` overflows unscaled `256 * x` without pre-scaling.
    let x_mxfp8 = f32::from_bits(0x7c00_0000);
    check_swiglu_finite_range(mxfp8, x_mxfp8, 1.0);
    check_down_finite_range(mxfp8, false, x_mxfp8, 1.0);
    check_down_finite_range(mxfp8, true, x_mxfp8, 1.0);

    // INT4_G32: `2^126` overflows unscaled `code * x` without pre-scaling.
    let x_int4 = f32::from_bits(0x7e80_0000);
    check_swiglu_finite_range(int4, x_int4, 0.5);
    check_down_finite_range(int4, false, x_int4, 0.5);
    check_down_finite_range(int4, true, x_int4, 0.5);
}
