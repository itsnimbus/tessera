//! Lowering selection and ROCm GPU parity tests for fused `attn_res`.

use tessera_device_rules as _;
use tessera_kernels as _;

use tessera_device_rules::attn_res_rocm_source;
use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::{Asked, Platform};
use tessera_graph::DimName::Rows;
use tessera_graph::{
    DType, Dim, DimExpr, Entry, EntryKind, Graph, Node, NodeId, Op, Output, PathSeg, Port, Role,
    Row, Shape, Stage, TensorType, View, Weight,
};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Device, Limits, Pins, Settings, explain, lower};
use tessera_run::open;
use tessera_run::testing::runs;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

fn push(g: &mut Graph, op: Op, args: Vec<NodeId>, ty: TensorType) -> NodeId {
    let id = NodeId(g.nodes.len() as u32);
    g.nodes.push(Node {
        op,
        args,
        ty,
        numerics: None,
    });
    id
}

fn attn_res_graph(prev: u64, width: u64, queries: u64, rms_last: bool) -> Graph {
    let depth = prev + 1;
    let rows = DimExpr::from(Rows);
    let mut g = Graph::new(vec![Dim::bounded(Rows, 2048)]);
    let j_ty = TensorType::new(vec![rows.clone(), (prev * width).into()], DType::F32);
    let p_ty = TensorType::new(vec![rows.clone(), width.into()], DType::F32);
    let q_ty = TensorType::new(vec![queries.into(), width.into()], DType::F32);
    g.weights.push(Weight {
        path: vec![PathSeg::Field("q".into())],
        ty: q_ty.clone(),
    });
    let joined = push(
        &mut g,
        Op::Input { entry: 0, port: 0 },
        Vec::new(),
        j_ty.clone(),
    );
    let partial = push(
        &mut g,
        Op::Input { entry: 0, port: 1 },
        Vec::new(),
        p_ty.clone(),
    );
    let q = push(&mut g, Op::Weight(0), Vec::new(), q_ty);
    let last = if rms_last {
        push(
            &mut g,
            Op::Row(Row(vec![Stage::Rms { eps: 1e-6 }])),
            vec![partial],
            p_ty.clone(),
        )
    } else {
        partial
    };
    let u_prev = push(
        &mut g,
        Op::View(View::Reshape(Shape(vec![
            rows.clone(),
            prev.into(),
            width.into(),
        ]))),
        vec![joined],
        TensorType::new(vec![rows.clone(), prev.into(), width.into()], DType::F32),
    );
    let u_flat = push(
        &mut g,
        Op::View(View::Concat),
        vec![joined, last],
        TensorType::new(vec![rows.clone(), (depth * width).into()], DType::F32),
    );
    let u = push(
        &mut g,
        Op::View(View::Reshape(Shape(vec![
            rows.clone(),
            depth.into(),
            width.into(),
        ]))),
        vec![u_flat],
        TensorType::new(vec![rows.clone(), depth.into(), width.into()], DType::F32),
    );
    let s_prev = push(
        &mut g,
        Op::Matmul,
        vec![u_prev, q],
        TensorType::new(vec![rows.clone(), prev.into(), queries.into()], DType::F32),
    );
    let s_prev_f = push(
        &mut g,
        Op::View(View::Reshape(Shape(vec![
            rows.clone(),
            (prev * queries).into(),
        ]))),
        vec![s_prev],
        TensorType::new(vec![rows.clone(), (prev * queries).into()], DType::F32),
    );
    let s_last = push(
        &mut g,
        Op::Matmul,
        vec![last, q],
        TensorType::new(vec![rows.clone(), queries.into()], DType::F32),
    );
    let s_cat = push(
        &mut g,
        Op::View(View::Concat),
        vec![s_prev_f, s_last],
        TensorType::new(vec![rows.clone(), (depth * queries).into()], DType::F32),
    );
    let s_3d = push(
        &mut g,
        Op::View(View::Reshape(Shape(vec![
            rows.clone(),
            depth.into(),
            queries.into(),
        ]))),
        vec![s_cat],
        TensorType::new(vec![rows.clone(), depth.into(), queries.into()], DType::F32),
    );
    let s_t = push(
        &mut g,
        Op::View(View::Permute(vec![0, 2, 1])),
        vec![s_3d],
        TensorType::new(vec![rows.clone(), queries.into(), depth.into()], DType::F32),
    );
    let scale = (width as f32).sqrt().recip();
    let s_sc = push(
        &mut g,
        Op::Row(Row(vec![Stage::Scale(scale)])),
        vec![s_t],
        TensorType::new(vec![rows.clone(), queries.into(), depth.into()], DType::F32),
    );
    let wt = push(
        &mut g,
        Op::Row(Row(vec![Stage::Softmax])),
        vec![s_sc],
        TensorType::new(vec![rows.clone(), queries.into(), depth.into()], DType::F32),
    );
    let out = if queries == 3 {
        let u4 = push(
            &mut g,
            Op::View(View::Reshape(Shape(vec![
                rows.clone(),
                1u64.into(),
                depth.into(),
                width.into(),
            ]))),
            vec![u],
            TensorType::new(
                vec![rows.clone(), 1u64.into(), depth.into(), width.into()],
                DType::F32,
            ),
        );
        let ue = push(
            &mut g,
            Op::View(View::Expand {
                axis: 1,
                to: queries.into(),
            }),
            vec![u4],
            TensorType::new(
                vec![rows.clone(), queries.into(), depth.into(), width.into()],
                DType::F32,
            ),
        );
        push(
            &mut g,
            Op::Mix(2),
            vec![ue, wt],
            TensorType::new(vec![rows.clone(), queries.into(), width.into()], DType::F32),
        )
    } else {
        let w1 = push(
            &mut g,
            Op::View(View::Reshape(Shape(vec![rows.clone(), depth.into()]))),
            vec![wt],
            TensorType::new(vec![rows.clone(), depth.into()], DType::F32),
        );
        push(&mut g, Op::Mix(1), vec![u, w1], p_ty.clone())
    };
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs: vec![
            Port {
                role: Role::Logits,
                ty: j_ty,
            },
            Port {
                role: Role::Logits,
                ty: p_ty,
            },
        ],
        outputs: vec![Output {
            node: out,
            role: Role::Logits,
        }],
    });
    g
}

fn rocm_platform(lanes: usize) -> Platform {
    Platform::new(Asked {
        backend: "rocm",
        arch: if lanes == 32 { "gfx1151" } else { "gfx942" }.into(),
        name: "AMD Test".into(),
        driver: String::new(),
        limits: Limits {
            lanes,
            group_bytes: 64 * 1024,
            ..Limits::assumed()
        },
        units: 40,
        bandwidth: 256e9,
        integrated: true,
        memory: 112 << 30,
    })
}

#[test]
fn rocm_attn_res_selection() {
    let src = attn_res_rocm_source();
    assert!(src.contains("attn_res_rocm_n1"));
    assert!(src.contains("attn_res_rocm_n3"));
    let rdna = rocm_platform(32);
    for (q_form, rms_last, queries, prev, width, m) in [
        (BF16_FORM, true, 1u64, 4u64, 2304u64, 1u64),
        (BF16_FORM, true, 3, 6, 2304, 4),
        (F32_FORM, false, 1, 1, 2304, 1),
        (F32_FORM, true, 3, 3, 3072, 16),
    ] {
        let g = attn_res_graph(prev, width, queries, rms_last);
        let dev = Device::guess(&Settings::default())
            .on(rdna.clone())
            .pinned(Pins::default().pin("q", q_form));
        let p = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
        let want = if queries == 3 {
            "attn_res_rocm_n3"
        } else {
            "attn_res_rocm"
        };
        assert_eq!(
            p.steps.len(),
            1,
            "expected 1 fused step, got {:?}",
            p.steps.len()
        );
        assert_eq!(p.steps[0].kernel.name(), want);
        assert!(!explain(&g, 0, &[(Rows, m)], &dev).unwrap().has_fallbacks());
    }
    // Wave64 CDNA skips wave32 ROCm rule.
    let cdna_dev = Device::default()
        .on(rocm_platform(64))
        .pinned(Pins::default().pin("q", BF16_FORM));
    let cdna = lower(
        &attn_res_graph(4, 2304, 1, true),
        0,
        &[(Rows, 1)],
        &cdna_dev,
    );
    assert!(!matches!(
        cdna,
        Ok(p) if p.steps.iter().any(|s| s.kernel.name().starts_with("attn_res_rocm"))
    ));
}

#[test]
fn rocm_attn_res_parity() {
    if picked() != Some(Backend::Rocm) {
        return;
    }
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Rocm)) else {
        return;
    };
    let probe_g = attn_res_graph(1, 256, 1, true);
    let probe = lower(&probe_g, 0, &[(Rows, 1)], &Device::guess(&settings)).unwrap();
    let platform = open(probe, &settings).unwrap().platform();
    if platform.limits.lanes != 32 {
        return;
    }
    let mut rng = Noise(1337);
    for (q_form, rms_last, queries, prev, width, m) in [
        (BF16_FORM, true, 1u64, 4u64, 2304u64, 1u64),
        (BF16_FORM, true, 3, 6, 2304, 1),
        (BF16_FORM, true, 1, 5, 2304, 4),
        (BF16_FORM, true, 3, 6, 2304, 4),
        (F32_FORM, false, 1, 2, 2304, 4),
        (F32_FORM, true, 1, 3, 3072, 16),
        (BF16_FORM, true, 3, 4, 3072, 8),
    ] {
        let g = attn_res_graph(prev, width, queries, rms_last);
        let dev = Device::guess(&settings)
            .on(platform.clone())
            .pinned(Pins::default().pin("q", q_form));
        let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
        assert_eq!(plan.steps.len(), 1);
        assert!(plan.steps[0].kernel.name().starts_with("attn_res_rocm"));
        let j = Tensor::f32(
            vec![m as usize, (prev * width) as usize],
            (0..(m * prev * width) as usize)
                .map(|_| rng.draw() * 0.5)
                .collect(),
        );
        let p = Tensor::f32(
            vec![m as usize, width as usize],
            (0..(m * width) as usize)
                .map(|_| rng.draw() * 0.5)
                .collect(),
        );
        let q_raw: Vec<f32> = (0..(queries * width) as usize)
            .map(|_| rng.draw() * 0.5)
            .collect();
        let q = Tensor::f32(
            vec![queries as usize, width as usize],
            q_form.roundtrip(&q_raw),
        );
        let want = run(&g, std::slice::from_ref(&q), 0, &[j.clone(), p.clone()]).unwrap();
        let mut runner = open(plan, &settings).unwrap();
        runner.load(0, q.view()).unwrap();
        let got = runner.run(&[j.view(), p.view()]).unwrap().remove(0);
        let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
        let diff = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
        assert!(
            cos >= 0.999999 && diff < 1e-4,
            "q={queries} prev={prev} w={width} m={m} rms={rms_last}: cos={cos} diff={diff}"
        );
    }
}
