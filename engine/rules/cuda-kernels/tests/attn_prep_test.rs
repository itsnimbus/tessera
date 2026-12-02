//! Lowering and CUDA parity tests for fused attention prep.

use tessera_cuda_kernels as _;
use tessera_kernels as _;

use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::{Asked, Platform};
use tessera_graph::DimName::{Context, Rows, Seqs};
use tessera_graph::{Act, DType, Dim, DimExpr, Graph, Pairs, PathSeg, Role, Size, TensorType};
use tessera_interp::{Store, Tensor, run, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, Load as Stored};
use tessera_lower::kept::{self, Layout};
use tessera_lower::{Device, Limits, Pins, Settings, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::{EntryKind, Model, Port};

fn draw_f32(shape: Vec<usize>, noise: &mut Noise, scale: f32) -> Tensor {
    let n: usize = shape.iter().product();
    Tensor::f32(shape, (0..n).map(|_| noise.draw() * scale).collect())
}

fn cuda_platform() -> Platform {
    Platform::new(Asked {
        backend: "cuda",
        arch: "sm_121a".into(),
        name: "NVIDIA GB10".into(),
        driver: String::new(),
        limits: Limits {
            lanes: 32,
            group_bytes: 48 * 1024,
            ..Limits::assumed()
        },
        units: 48,
        bandwidth: 273e9,
        integrated: true,
        memory: 128 << 30,
    })
}

fn check_close(label: &str, got: &[f32], want: &[f32], tol: f32, min_cos: f32) {
    assert_eq!(got.len(), want.len(), "{label}: len mismatch");
    for &g in got {
        assert!(g.is_finite(), "{label}: non-finite output {g}");
    }
    let diff = max_abs_diff(got, want);
    let cos = cosine_f32(got, want);
    assert!(
        diff <= tol && cos >= min_cos,
        "{label}: max_abs={diff:.6e} (tol={tol:.6e}) cos={cos:.8} (min={min_cos:.6})"
    );
}

#[allow(clippy::too_many_arguments)]
fn q_prep_graph(
    rows: u64,
    heads: u64,
    head_dim: u64,
    rope_w: u64,
    plus_one: bool,
    pairs: Pairs,
    rope_first: bool,
    strided_mode: u8,
) -> Graph {
    let m = Model::new(vec![Dim {
        name: Rows,
        size: Size::Fixed(rows),
    }]);
    let in_ty = match strided_mode {
        1 => TensorType::new(
            vec![DimExpr::from(Rows), heads.into(), (head_dim * 2).into()],
            DType::F32,
        ),
        2 => TensorType::new(
            vec![DimExpr::from(Rows), (heads * head_dim + 128).into()],
            DType::F32,
        ),
        _ => TensorType::new(
            vec![DimExpr::from(Rows), heads.into(), head_dim.into()],
            DType::F32,
        ),
    };
    let [x, pos] = m.entry(
        EntryKind::Forward,
        [
            Port {
                role: Role::Tokens,
                ty: in_ty,
            },
            Port {
                role: Role::Positions,
                ty: TensorType::new([Rows], DType::U32),
            },
        ],
    );
    let w = m.weight(
        &[PathSeg::Field("norm_w".into())],
        TensorType::new(vec![DimExpr::from(head_dim)], DType::F32),
    );
    let q_raw = match strided_mode {
        1 => x.slice(2, 0u64, head_dim),
        2 => x.slice(1, 0u64, heads * head_dim).reshape(vec![
            DimExpr::from(Rows),
            heads.into(),
            head_dim.into(),
        ]),
        _ => x,
    };
    let r = q_raw.rms(1e-6);
    let normed = if plus_one {
        r.add(&r.mul(&w))
    } else {
        r.mul(&w)
    };
    let out = if rope_w == head_dim {
        normed.rope(&pos, 1e7, pairs)
    } else if rope_first {
        let front = normed.slice(2, 0u64, rope_w).rope(&pos, 1e7, pairs);
        let back = normed.slice(2, rope_w, head_dim - rope_w);
        front.concat(&back)
    } else {
        let front = normed.slice(2, 0u64, head_dim - rope_w);
        let back = normed
            .slice(2, head_dim - rope_w, rope_w)
            .rope(&pos, 1e7, pairs);
        front.concat(&back)
    };
    m.finish([(Role::Logits, &out)])
}

fn kept_step_model(
    rows: u64,
    slots: u64,
    ctx: u64,
    x_shape: Vec<DimExpr>,
    kept_w: u64,
) -> (Model, [tessera_trace::Tensor; 3], tessera_trace::Kept) {
    let m = Model::new(vec![
        Dim::bounded(Rows, rows),
        Dim::bounded(Seqs, slots),
        Dim::bounded(Context, ctx),
    ]);
    let [x, slots_t, pos] = m.entry(
        EntryKind::Step,
        [
            Port {
                role: Role::Tokens,
                ty: TensorType::new(x_shape, DType::F32),
            },
            Port {
                role: Role::Slots,
                ty: TensorType::new([Rows], DType::U32),
            },
            Port {
                role: Role::Positions,
                ty: TensorType::new([Rows], DType::U32),
            },
        ],
    );
    let kept = m.kept(TensorType::new(
        vec![DimExpr::from(Seqs), DimExpr::from(Context), kept_w.into()],
        DType::F32,
    ));
    (m, [x, slots_t, pos], kept)
}

fn k_scatter_graph(
    rows: u64,
    slots: u64,
    ctx: u64,
    heads: u64,
    head_dim: u64,
    rope_w: u64,
    plus_one: bool,
) -> Graph {
    let (m, [x, slots_t, pos], kept_k) = kept_step_model(
        rows,
        slots,
        ctx,
        vec![DimExpr::from(Rows), heads.into(), head_dim.into()],
        heads * head_dim,
    );
    let w = m.weight(
        &[PathSeg::Field("k_norm".into())],
        TensorType::new(vec![DimExpr::from(head_dim)], DType::F32),
    );
    let r = x.rms(1e-6);
    let normed = if plus_one {
        r.add(&r.mul(&w))
    } else {
        r.mul(&w)
    };
    let rotated = if rope_w == head_dim {
        normed.rope(&pos, 1e7, Pairs::Halves)
    } else {
        let front = normed.slice(2, 0u64, rope_w).rope(&pos, 1e7, Pairs::Halves);
        let back = normed.slice(2, rope_w, head_dim - rope_w);
        front.concat(&back)
    };
    let flat = rotated.reshape(vec![DimExpr::from(Rows), (heads * head_dim).into()]);
    let out = flat.append(&kept_k, [&slots_t, &pos]).gather(&slots_t);
    m.finish([(Role::Logits, &out)])
}

fn slice_scatter_graph(
    rows: u64,
    slots: u64,
    ctx: u64,
    in_stride: u64,
    off: u64,
    width: u64,
) -> Graph {
    let (m, [x, slots_t, pos], kept_idx) = kept_step_model(
        rows,
        slots,
        ctx,
        vec![DimExpr::from(Rows), in_stride.into()],
        width,
    );
    let sliced = x.slice(1, off, width);
    let out = sliced.append(&kept_idx, [&slots_t, &pos]).gather(&slots_t);
    m.finish([(Role::Logits, &out)])
}

fn strided_gate_mul_graph(rows: u64, heads: u64, head_dim: u64, act: Act) -> Graph {
    let m = Model::new(vec![Dim {
        name: Rows,
        size: Size::Fixed(rows),
    }]);
    let [out_t, both] = m.entry(
        EntryKind::Forward,
        [
            Port {
                role: Role::Tokens,
                ty: TensorType::new(
                    vec![DimExpr::from(Rows), heads.into(), head_dim.into()],
                    DType::F32,
                ),
            },
            Port {
                role: Role::Tokens,
                ty: TensorType::new(
                    vec![DimExpr::from(Rows), heads.into(), (head_dim * 2).into()],
                    DType::F32,
                ),
            },
        ],
    );
    let gate = both.slice(2, head_dim, head_dim).act(act);
    let y = out_t.mul(&gate);
    m.finish([(Role::Logits, &y)])
}

#[test]
fn norm_rope_parity() {
    let mut noise = Noise(211);
    #[rustfmt::skip]
    let cases = [
        ("qwen38_q_f32", 1u64, 24u64, 256u64, 64u64, true, Pairs::Halves, true, 1u8, F32_FORM, 1e-4f32, 0.999999f32),
        ("qwen38_q_bf16", 4, 24, 256, 64, true, Pairs::Halves, true, 1, BF16_FORM, 2.5e-2, 0.9999),
        ("qwen38_qidx_f32", 1, 4, 128, 64, true, Pairs::Halves, true, 2, F32_FORM, 1e-4, 0.999999),
        ("qwen38_qidx_bf16", 8, 4, 128, 64, true, Pairs::Halves, true, 2, BF16_FORM, 2.5e-2, 0.9999),
        ("full_rope_d256_std", 2, 4, 256, 256, false, Pairs::Halves, true, 0, F32_FORM, 1e-4, 0.999999),
        ("plain_first_d128", 2, 4, 128, 64, true, Pairs::Halves, false, 0, F32_FORM, 1e-4, 0.999999),
        ("adjacent_d64", 2, 4, 64, 32, false, Pairs::Adjacent, true, 0, F32_FORM, 1e-4, 0.999999),
    ];
    let cuda_settings = if picked() == Some(Backend::Cuda) {
        runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda))
    } else {
        None
    };

    for (label, rows, heads, d, rw, p1, pairs, rfirst, smode, op_form, tol, min_cos) in cases {
        let g = q_prep_graph(rows, heads, d, rw, p1, pairs, rfirst, smode);
        let pins = Pins::all(BF16_FORM).activations(op_form).outputs(op_form);
        let offline_dev = Device::guess(&Settings::default())
            .on(cuda_platform())
            .pinned(pins.clone());
        let plan = lower(&g, 0, &[(Rows, rows)], &offline_dev).expect("lower");
        assert!(
            plan.steps
                .iter()
                .any(|s| s.kernel.name() == "cuda_norm_rope"),
            "{label}: expected cuda_norm_rope, got {:?}",
            plan.steps
                .iter()
                .map(|s| s.kernel.name())
                .collect::<Vec<_>>()
        );

        let Some(settings) = cuda_settings.as_ref() else {
            continue;
        };
        let in_shape = match smode {
            1 => vec![rows as usize, heads as usize, (d * 2) as usize],
            2 => vec![rows as usize, (heads * d + 128) as usize],
            _ => vec![rows as usize, heads as usize, d as usize],
        };
        let x_raw = draw_f32(in_shape.clone(), &mut noise, 1.0);
        let x_t = Tensor::f32(in_shape, op_form.roundtrip(x_raw.floats().unwrap()));
        let w_raw = draw_f32(vec![d as usize], &mut noise, 0.5);
        let w_t = Tensor::f32(
            vec![d as usize],
            BF16_FORM.roundtrip(w_raw.floats().unwrap()),
        );
        let pos_t = Tensor::u32(
            vec![rows as usize],
            (0..rows as u32).map(|i| 17 + i * 13).collect(),
        );
        let want = run(
            &g,
            std::slice::from_ref(&w_t),
            0,
            &[x_t.clone(), pos_t.clone()],
        )
        .unwrap();

        let dev = Device::guess(settings).pinned(pins);
        let plan = lower(&g, 0, &[(Rows, rows)], &dev).expect("lower cuda");
        assert!(
            plan.steps
                .iter()
                .any(|s| s.kernel.name() == "cuda_norm_rope"),
            "{label}: expected cuda_norm_rope on live device"
        );
        let mut runner = open(plan, settings).expect("open");
        runner.load(0, w_t.view()).expect("load weight");
        let got = runner
            .run(&[x_t.view(), pos_t.view()])
            .expect("run")
            .remove(0);
        check_close(
            label,
            got.floats().unwrap(),
            want[0].floats().unwrap(),
            tol,
            min_cos,
        );

        // Also test long-context positions (32760+) to verify Cody-Waite 2*pi reduction.
        if op_form.name() == "f32" {
            let long_pos = Tensor::u32(
                vec![rows as usize],
                (0..rows as u32).map(|i| 32760 + i * 7).collect(),
            );
            let long_want = run(
                &g,
                std::slice::from_ref(&w_t),
                0,
                &[x_t.clone(), long_pos.clone()],
            )
            .unwrap();
            let long_got = runner
                .run(&[x_t.view(), long_pos.view()])
                .expect("run long")
                .remove(0);
            check_close(
                &format!("{label}_long_pos"),
                long_got.floats().unwrap(),
                long_want[0].floats().unwrap(),
                5e-3,
                0.999999,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_scatter_case(
    label: &str,
    g: &Graph,
    expect_kernel: &str,
    layout: &'static dyn Layout,
    pins: Pins,
    rows: u64,
    slots: u64,
    ctx: u64,
    x_t: Tensor,
    weight: Option<Tensor>,
    cuda_settings: Option<&Settings>,
    tol: f32,
    min_cos: f32,
) {
    let mut offline_dev = Device::guess(&Settings::default())
        .on(cuda_platform())
        .pinned(pins.clone());
    offline_dev.kept = layout;
    let sizes = [(Seqs, slots), (Rows, rows), (Context, ctx)];
    let plan = lower(g, 0, &sizes, &offline_dev).expect("lower");
    assert!(
        plan.steps.iter().any(|s| s.kernel.name() == expect_kernel),
        "{label}: expected {expect_kernel}, got {:?}",
        plan.steps
            .iter()
            .map(|s| s.kernel.name())
            .collect::<Vec<_>>()
    );

    let Some(settings) = cuda_settings else {
        return;
    };
    let slots_v: Vec<u32> = (0..ctx as u32)
        .map(|_| 0)
        .chain((0..ctx as u32).map(|_| 1))
        .collect();
    let pos_v: Vec<u32> = (0..ctx as u32).chain(0..ctx as u32).collect();
    let slots_t = Tensor::u32(vec![rows as usize], slots_v);
    let pos_t = Tensor::u32(vec![rows as usize], pos_v);
    let inputs = [x_t, slots_t, pos_t];
    let weights: Vec<Tensor> = weight.into_iter().collect();
    let mut store = Store::default();
    let want = run_kept(g, &weights, &mut store, 0, &inputs).unwrap();

    let mut dev = Device::guess(settings).pinned(pins);
    dev.kept = layout;
    let plan = lower(g, 0, &sizes, &dev).expect("lower cuda");
    assert!(plan.steps.iter().any(|s| s.kernel.name() == expect_kernel));
    let table = plan.table;
    let mut runner = open(plan, settings).expect("open");
    if let Some(w_t) = weights.first() {
        runner.load(0, w_t.view()).expect("load weight");
    }
    if let Some(slot) = table {
        let raw: Vec<u8> = (0..slot.len as u32)
            .rev()
            .flat_map(u32::to_le_bytes)
            .collect();
        runner.held_mut().upload(slot, &raw).expect("upload table");
    }
    let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
    let got = runner.run(&views).expect("run").remove(0);
    check_close(
        label,
        got.floats().unwrap(),
        want[0].floats().unwrap(),
        tol,
        min_cos,
    );
}

#[test]
fn scatter_prep_parity() {
    let mut noise = Noise(313);
    let layouts: [&'static dyn Layout; 3] = [kept::DENSE, kept::RING, &kept::PAGED16];
    let kv_forms: [(&str, &'static dyn Stored, f32, f32); 3] = [
        ("f32", F32_FORM, 1e-4, 0.999999),
        ("bf16", BF16_FORM, 3e-2, 0.9998),
        ("fp8", FP8_FORM, 0.25, 0.995),
    ];
    let cuda_settings = if picked() == Some(Backend::Cuda) {
        runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda))
    } else {
        None
    };

    for &layout in &layouts {
        for &(fname, kv_form, tol, min_cos) in &kv_forms {
            let (rows, slots, ctx, heads, d, rw) = (36u64, 2u64, 18u64, 2u64, 256u64, 64u64);
            let g = k_scatter_graph(rows, slots, 32, heads, d, rw, true);
            let x_t = draw_f32(
                vec![rows as usize, heads as usize, d as usize],
                &mut noise,
                0.8,
            );
            let w_raw = draw_f32(vec![d as usize], &mut noise, 0.5);
            let w_t = Tensor::f32(
                vec![d as usize],
                BF16_FORM.roundtrip(w_raw.floats().unwrap()),
            );
            run_scatter_case(
                &format!("nrs_{}_{fname}", layout.name()),
                &g,
                "cuda_norm_rope_scatter",
                layout,
                Pins::all(BF16_FORM).kept(kv_form),
                rows,
                slots,
                ctx,
                x_t,
                Some(w_t),
                cuda_settings.as_ref(),
                tol,
                min_cos,
            );
        }
    }

    for &layout in &[kept::DENSE, &kept::PAGED16] {
        for &(fname, kv_form, tol, min_cos) in &kv_forms {
            let (rows, slots, ctx, stride, off, w) = (36u64, 2u64, 18u64, 640u64, 512u64, 128u64);
            let g = slice_scatter_graph(rows, slots, 32, stride, off, w);
            let x_t = draw_f32(vec![rows as usize, stride as usize], &mut noise, 0.8);
            run_scatter_case(
                &format!("ss_{}_{fname}", layout.name()),
                &g,
                "cuda_slice_scatter",
                layout,
                Pins::default().kept(kv_form),
                rows,
                slots,
                ctx,
                x_t,
                None,
                cuda_settings.as_ref(),
                tol,
                min_cos,
            );
        }
    }
}

#[test]
fn gate_mul_parity() {
    let mut noise = Noise(419);
    let cuda_settings = if picked() == Some(Backend::Cuda) {
        runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda))
    } else {
        None
    };

    for (label, act, op_form, tol, min_cos) in [
        ("sigmoid_f32", Act::Sigmoid, F32_FORM, 1e-5f32, 0.999999f32),
        ("sigmoid_bf16", Act::Sigmoid, BF16_FORM, 2.5e-2, 0.9999),
        ("silu_f32", Act::Silu, F32_FORM, 1e-5, 0.999999),
        ("silu_bf16", Act::Silu, BF16_FORM, 2.5e-2, 0.9999),
    ] {
        let (rows, heads, d) = (4u64, 24u64, 256u64);
        let g = strided_gate_mul_graph(rows, heads, d, act);
        let pins = Pins::default().activations(op_form).outputs(op_form);
        let offline_dev = Device::guess(&Settings::default())
            .on(cuda_platform())
            .pinned(pins.clone());
        let plan = lower(&g, 0, &[(Rows, rows)], &offline_dev).expect("lower");
        assert!(
            plan.steps
                .iter()
                .any(|s| s.kernel.name() == "cuda_strided_gate_mul"),
            "{label}: expected cuda_strided_gate_mul, got {:?}",
            plan.steps
                .iter()
                .map(|s| s.kernel.name())
                .collect::<Vec<_>>()
        );

        let Some(settings) = cuda_settings.as_ref() else {
            continue;
        };
        let a_raw = draw_f32(
            vec![rows as usize, heads as usize, d as usize],
            &mut noise,
            1.0,
        );
        let b_raw = draw_f32(
            vec![rows as usize, heads as usize, (d * 2) as usize],
            &mut noise,
            1.0,
        );
        let a_t = Tensor::f32(
            a_raw.shape.clone(),
            op_form.roundtrip(a_raw.floats().unwrap()),
        );
        let b_t = Tensor::f32(
            b_raw.shape.clone(),
            op_form.roundtrip(b_raw.floats().unwrap()),
        );
        let want = run(&g, &[], 0, &[a_t.clone(), b_t.clone()]).unwrap();

        let dev = Device::guess(settings).pinned(pins);
        let plan = lower(&g, 0, &[(Rows, rows)], &dev).expect("lower cuda");
        assert!(
            plan.steps
                .iter()
                .any(|s| s.kernel.name() == "cuda_strided_gate_mul")
        );
        let mut runner = open(plan, settings).expect("open");
        let got = runner
            .run(&[a_t.view(), b_t.view()])
            .expect("run")
            .remove(0);
        check_close(
            label,
            got.floats().unwrap(),
            want[0].floats().unwrap(),
            tol,
            min_cos,
        );
    }
}

#[test]
fn attn_prep_guards() {
    let dev = Device::guess(&Settings::default()).on(cuda_platform());
    // head_dim = 512 (> 256 max) must fall back cleanly.
    let g_wide = q_prep_graph(1, 2, 512, 64, true, Pairs::Halves, true, 0);
    let plan = lower(&g_wide, 0, &[(Rows, 1)], &dev).expect("lower");
    assert!(
        !plan
            .steps
            .iter()
            .any(|s| s.kernel.name() == "cuda_norm_rope"),
        "head_dim=512 must not select cuda_norm_rope"
    );
    // Non-power-of-two half width must fall back.
    let g_odd = q_prep_graph(1, 2, 128, 48, true, Pairs::Halves, true, 0);
    let plan = lower(&g_odd, 0, &[(Rows, 1)], &dev).expect("lower");
    assert!(
        !plan
            .steps
            .iter()
            .any(|s| s.kernel.name() == "cuda_norm_rope"),
        "non-power-of-two half rope_w=48 must not select cuda_norm_rope"
    );
    // Small theta (< 1.0) must decline fusion to avoid Cody-Waite overflow.
    let m = Model::new(vec![Dim::bounded(Rows, 1)]);
    let [x, pos] = m.entry(
        EntryKind::Forward,
        [
            Port {
                role: Role::Tokens,
                ty: TensorType::new(
                    vec![DimExpr::from(Rows), 1u64.into(), 32u64.into()],
                    DType::F32,
                ),
            },
            Port {
                role: Role::Positions,
                ty: TensorType::new([Rows], DType::U32),
            },
        ],
    );
    let w = m.weight(
        &[PathSeg::Field("norm_w".into())],
        TensorType::new(vec![32u64.into()], DType::F32),
    );
    let out = x.rms(1e-6).mul(&w).rope(&pos, 1e-20, Pairs::Adjacent);
    let g_small = m.finish([(Role::Logits, &out)]);
    let plan = lower(&g_small, 0, &[(Rows, 1)], &dev).expect("lower small theta");
    assert!(
        !plan
            .steps
            .iter()
            .any(|s| s.kernel.name() == "cuda_norm_rope"),
        "theta=1e-20 must not select cuda_norm_rope"
    );
}

#[test]
fn bf16_fp8_scatter_round() {
    let g = k_scatter_graph(1, 1, 4, 1, 32, 32, false);
    let pins = Pins::all(BF16_FORM).activations(BF16_FORM).kept(FP8_FORM);
    let mut offline_dev = Device::guess(&Settings::default())
        .on(cuda_platform())
        .pinned(pins.clone());
    offline_dev.kept = kept::DENSE;
    let sizes = [(Seqs, 1), (Rows, 1), (Context, 4)];
    let plan = lower(&g, 0, &sizes, &offline_dev).expect("lower");
    assert!(
        plan.steps
            .iter()
            .any(|s| s.kernel.name() == "cuda_norm_rope_scatter"),
        "expected cuda_norm_rope_scatter for bf16->fp8 scatter"
    );
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let x_t = Tensor::f32(vec![1, 1, 32], vec![1.0f32; 32]);
    let w_t = Tensor::f32(vec![32], vec![1.1875f32; 32]);
    let slots_t = Tensor::u32(vec![1], vec![0]);
    let pos_t = Tensor::u32(vec![1], vec![0]);
    let mut dev = Device::guess(&settings).pinned(pins);
    dev.kept = kept::DENSE;
    let plan = lower(&g, 0, &sizes, &dev).expect("lower cuda");
    let mut runner = open(plan, &settings).expect("open");
    runner.load(0, w_t.view()).expect("load weight");
    let got = runner
        .run(&[x_t.view(), slots_t.view(), pos_t.view()])
        .expect("run")
        .remove(0);
    // BF16(1.1875 / sqrt(1 + 1e-6)) = 1.1875 -> FP8 E4M3 rounds ties-to-even to 1.25.
    for (i, &v) in got.floats().unwrap().iter().take(32).enumerate() {
        assert_eq!(v, 1.25, "elem {i}: expected FP8(BF16)=1.25, got {v}");
    }
    // Large-position BASE-vs-HEAD parity for full RoPE.
    let base_dev = Device::guess(&settings)
        .pinned(Pins::all(F32_FORM))
        .without("cuda_norm_rope")
        .without("cuda_norm_rope_scatter");
    let head_dev = Device::guess(&settings).pinned(Pins::all(F32_FORM));
    for (tag, hd, pos_val) in [
        ("full_64_500k", 64usize, 500_000u32),
        ("full_128_4m", 128, 4_194_304),
        ("full_256_4m", 256, 4_194_304),
    ] {
        let g = q_prep_graph(1, 2, hd as u64, hd as u64, false, Pairs::Halves, true, 0);
        let xv: Vec<f32> = (0..2 * hd).map(|i| ((i % 11) as f32 - 5.0) * 0.2).collect();
        let x = Tensor::f32(vec![1, 2, hd], xv);
        let w = Tensor::f32(vec![hd], vec![0.75f32; hd]);
        let p = Tensor::u32(vec![1], vec![pos_val]);
        let pb = lower(&g, 0, &[(Rows, 1)], &base_dev).unwrap();
        let ph = lower(&g, 0, &[(Rows, 1)], &head_dev).unwrap();
        assert!(pb.steps.iter().all(|s| s.kernel.name() != "cuda_norm_rope"));
        assert!(ph.steps.iter().any(|s| s.kernel.name() == "cuda_norm_rope"));
        let mut rb = open(pb, &settings).unwrap();
        rb.load(0, w.view()).unwrap();
        let bout = rb.run(&[x.view(), p.view()]).unwrap().remove(0);
        let mut rh = open(ph, &settings).unwrap();
        rh.load(0, w.view()).unwrap();
        let hout = rh.run(&[x.view(), p.view()]).unwrap().remove(0);
        check_close(
            tag,
            hout.floats().unwrap(),
            bout.floats().unwrap(),
            1e-4,
            0.999999,
        );
    }
    // Partial RoPE at large positions matches BASE join_rope arithmetic.
    for (tag, hd, rw, pairs, pos_val) in [
        (
            "part_adj_500k",
            64usize,
            32usize,
            Pairs::Adjacent,
            500_000u32,
        ),
        ("part_halves_500k", 256, 64, Pairs::Halves, 500_000),
        ("part_halves_4m", 256, 64, Pairs::Halves, 4_194_304),
    ] {
        let g = q_prep_graph(1, 2, hd as u64, rw as u64, false, pairs, true, 0);
        let xv: Vec<f32> = (0..2 * hd).map(|i| ((i % 11) as f32 - 5.0) * 0.2).collect();
        let wv = vec![0.75f32; hd];
        let x = Tensor::f32(vec![1, 2, hd], xv.clone());
        let w = Tensor::f32(vec![hd], wv.clone());
        let p = Tensor::u32(vec![1], vec![pos_val]);
        let ph = lower(&g, 0, &[(Rows, 1)], &head_dev).unwrap();
        assert!(ph.steps.iter().any(|s| s.kernel.name() == "cuda_norm_rope"));
        let mut rh = open(ph, &settings).unwrap();
        rh.load(0, w.view()).unwrap();
        let hout = rh.run(&[x.view(), p.view()]).unwrap().remove(0);
        let log_step = (-2.0 * (1e7f64).ln() / rw as f64) as f32;
        let mut want = vec![0.0f32; 2 * hd];
        for h in 0..2 {
            let b = h * hd;
            let ss: f32 = xv[b..b + hd].iter().map(|v| v * v).sum();
            let inv = (ss / hd as f32 + 1e-6).sqrt().recip();
            let mut nrm: Vec<f32> = (0..hd).map(|c| xv[b + c] * inv * wv[c]).collect();
            for pair in 0..rw / 2 {
                let ang = (pos_val as f32) * (pair as f32 * log_step).exp();
                let (sn, cs) = (ang.sin(), ang.cos());
                let (i0, i1) = if pairs == Pairs::Adjacent {
                    (2 * pair, 2 * pair + 1)
                } else {
                    (pair, pair + rw / 2)
                };
                (nrm[i0], nrm[i1]) = (nrm[i0] * cs - nrm[i1] * sn, nrm[i0] * sn + nrm[i1] * cs);
            }
            want[b..b + hd].copy_from_slice(&nrm);
        }
        let tol = if pos_val > 1_000_000 { 5e-3 } else { 5e-4 };
        check_close(tag, hout.floats().unwrap(), &want, tol, 0.999999);
    }
}
