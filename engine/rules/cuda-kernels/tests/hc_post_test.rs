//! Selection and CUDA parity tests for `cuda_hc_post` kernels.

use tessera_cuda_kernels as _;
use tessera_gpukit::{
    backend::{Backend, picked},
    platform::Platform,
};
use tessera_graph::{
    Act, DType, Dim, DimExpr, DimName::Rows, Entry, EntryKind, Graph, Node, NodeId, Op, Output,
    Port, Role, Row, Shape, Stage, TensorType, View,
};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_lower::{Device, Limits, Pins, Settings, explain, form::BF16_FORM, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

fn push(g: &mut Graph, op: Op, args: Vec<NodeId>, dims: Vec<DimExpr>, dt: DType) -> NodeId {
    let id = NodeId(g.nodes.len() as u32);
    g.nodes.push(Node {
        op,
        args,
        ty: TensorType::new(dims, dt),
        numerics: None,
    });
    id
}

#[derive(Clone, Copy)]
struct HcSpec {
    hc: u64,
    hidden: u64,
    dt: DType,
    swap: (bool, bool),
    export_mul: bool,
    export_rms: bool,
    gated: bool,
    with_norm: bool,
}

fn hc_graph(spec: HcSpec) -> Graph {
    let r = DimExpr::from(Rows);
    let mut g = Graph::new(vec![Dim::bounded(Rows, u64::MAX)]);
    let (hd, yd, id) = (
        vec![r.clone(), spec.hc.into(), spec.hidden.into()],
        vec![r.clone(), spec.hidden.into()],
        vec![r.clone(), spec.hc.into()],
    );
    let mut port_dims = vec![hd.clone(), yd.clone(), id.clone()];
    let hyper = push(
        &mut g,
        Op::Input { entry: 0, port: 0 },
        vec![],
        hd.clone(),
        spec.dt,
    );
    let y0 = push(
        &mut g,
        Op::Input { entry: 0, port: 1 },
        vec![],
        yd.clone(),
        spec.dt,
    );
    let inj = push(
        &mut g,
        Op::Input { entry: 0, port: 2 },
        vec![],
        id.clone(),
        spec.dt,
    );
    let y = if spec.gated {
        let gd = vec![r.clone(), 1u64.into()];
        let p_y2 = port_dims.len() as u32;
        port_dims.push(yd.clone());
        let p_g = port_dims.len() as u32;
        port_dims.push(gd.clone());
        let y2 = push(
            &mut g,
            Op::Input {
                entry: 0,
                port: p_y2,
            },
            vec![],
            yd.clone(),
            spec.dt,
        );
        let gate = push(
            &mut g,
            Op::Input {
                entry: 0,
                port: p_g,
            },
            vec![],
            gd.clone(),
            spec.dt,
        );
        let sig = push(
            &mut g,
            Op::Row(Row(vec![Stage::Act(Act::Sigmoid)])),
            vec![gate],
            gd,
            spec.dt,
        );
        let exp = push(
            &mut g,
            Op::View(View::Expand {
                axis: 1,
                to: spec.hidden.into(),
            }),
            vec![sig],
            yd.clone(),
            spec.dt,
        );
        let scaled = push(
            &mut g,
            Op::Row(Row(vec![Stage::Mul])),
            vec![y2, exp],
            yd.clone(),
            spec.dt,
        );
        push(
            &mut g,
            Op::Row(Row(vec![Stage::Add])),
            vec![y0, scaled],
            yd.clone(),
            spec.dt,
        )
    } else {
        y0
    };
    let y_r = push(
        &mut g,
        Op::View(View::Reshape(Shape(vec![
            r.clone(),
            1u64.into(),
            spec.hidden.into(),
        ]))),
        vec![y],
        vec![r.clone(), 1u64.into(), spec.hidden.into()],
        spec.dt,
    );
    let y_ex = push(
        &mut g,
        Op::View(View::Expand {
            axis: 1,
            to: spec.hc.into(),
        }),
        vec![y_r],
        hd.clone(),
        spec.dt,
    );
    let i_r = push(
        &mut g,
        Op::View(View::Reshape(Shape(vec![
            r.clone(),
            spec.hc.into(),
            1u64.into(),
        ]))),
        vec![inj],
        vec![r.clone(), spec.hc.into(), 1u64.into()],
        spec.dt,
    );
    let i_ex = push(
        &mut g,
        Op::View(View::Expand {
            axis: 2,
            to: spec.hidden.into(),
        }),
        vec![i_r],
        hd.clone(),
        spec.dt,
    );
    let mul_args = if spec.swap.1 {
        vec![i_ex, y_ex]
    } else {
        vec![y_ex, i_ex]
    };
    let mul = push(
        &mut g,
        Op::Row(Row(vec![Stage::Mul])),
        mul_args,
        hd.clone(),
        spec.dt,
    );
    let add_args = if spec.swap.0 {
        vec![mul, hyper]
    } else {
        vec![hyper, mul]
    };
    let post = push(
        &mut g,
        Op::Row(Row(vec![Stage::Add])),
        add_args,
        hd.clone(),
        spec.dt,
    );

    let mut outputs = Vec::new();
    if spec.with_norm {
        let flat = vec![r.clone(), (spec.hc * spec.hidden).into()];
        let p_gain = port_dims.len() as u32;
        port_dims.push(vec![(spec.hc * spec.hidden).into()]);
        let gain = push(
            &mut g,
            Op::Input {
                entry: 0,
                port: p_gain,
            },
            vec![],
            vec![(spec.hc * spec.hidden).into()],
            spec.dt,
        );
        let rms = push(
            &mut g,
            Op::Row(Row(vec![Stage::Rms { eps: 1e-6 }])),
            vec![post],
            hd,
            spec.dt,
        );
        let r_flat = push(
            &mut g,
            Op::View(View::Reshape(Shape(flat.clone()))),
            vec![rms],
            flat.clone(),
            spec.dt,
        );
        let scaled = push(
            &mut g,
            Op::Row(Row(vec![Stage::Mul])),
            vec![r_flat, gain],
            flat.clone(),
            spec.dt,
        );
        let hn = push(
            &mut g,
            Op::Row(Row(vec![Stage::Add])),
            vec![r_flat, scaled],
            flat,
            spec.dt,
        );
        outputs.push(Output {
            role: Role::Logits,
            node: hn,
        });
        outputs.push(Output {
            role: Role::Logits,
            node: post,
        });
        if spec.export_rms {
            outputs.push(Output {
                role: Role::Logits,
                node: rms,
            });
        }
    } else {
        outputs.push(Output {
            role: Role::Logits,
            node: post,
        });
    }
    if spec.export_mul {
        outputs.push(Output {
            role: Role::Logits,
            node: mul,
        });
    }
    let inputs = port_dims
        .into_iter()
        .map(|d| Port {
            role: Role::Tokens,
            ty: TensorType::new(d, spec.dt),
        })
        .collect();
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs,
        outputs,
    });
    g
}

fn to_f32(t: &Tensor) -> Vec<f32> {
    if t.dtype() == DType::Bf16 {
        t.bytes()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| f32::from_bits(u32::from(u16::from_le_bytes(b)) << 16))
            .collect()
    } else {
        t.floats().unwrap().to_vec()
    }
}

fn make_tensor(shape: Vec<usize>, dt: DType, rng: &mut Noise) -> Tensor {
    let vals: Vec<f32> = (0..shape.iter().product())
        .map(|_| rng.draw() * 0.5)
        .collect();
    if dt == DType::Bf16 {
        let bytes: Vec<u8> = vals
            .into_iter()
            .flat_map(|v| {
                let b = v.to_bits();
                (((b.wrapping_add(0x7fff + ((b >> 16) & 1))) >> 16) as u16).to_le_bytes()
            })
            .collect();
        Tensor::from_bytes(shape, DType::Bf16, &bytes)
    } else {
        Tensor::f32(shape, vals)
    }
}

fn device_for(settings: &Settings, platform: Platform, bf16_out: bool) -> Device {
    let base = Device::guess(settings);
    let pinned = if bf16_out {
        base.pinned(Pins::default().activations(BF16_FORM).outputs(BF16_FORM))
    } else {
        base
    };
    pinned.on(platform)
}

#[test]
fn hc_post_select() {
    let src = tessera_lower::module::MODULES
        .iter()
        .find(|m| m.file == "hc_post.cu")
        .expect("hc_post.cu registered")
        .text();
    for entry in [
        "cuda_hc_post_f32",
        "cuda_hc_post_bf16",
        "cuda_hc_post_mixed",
        "cuda_hc_post_gated_bf16",
        "cuda_hc_post_gated_mixed",
        "cuda_hc_post_norm_f32",
        "cuda_hc_post_norm_bf16",
        "cuda_hc_post_norm_mixed",
        "cuda_hc_post_norm_gated_bf16",
        "cuda_hc_post_norm_gated_mixed",
    ] {
        assert!(src.contains(entry), "missing {entry}");
    }
    let gb10 = Platform {
        backend: "cuda".into(),
        arch: "sm_121".into(),
        name: "NVIDIA GB10".into(),
        units: 48,
        bandwidth: 273e9,
        integrated: true,
        ..Platform::host(Limits {
            lanes: 32,
            group_bytes: 48 * 1024,
            ..Limits::assumed()
        })
    };
    let s = Settings::default();
    let mut keys = Vec::new();
    for &(rows, hc, hidden, dt, bf16_out, swap, gated, with_norm) in &[
        (
            1u64,
            4u64,
            2560u64,
            DType::F32,
            false,
            (false, false),
            false,
            false,
        ),
        (2048, 4, 2560, DType::F32, false, (true, true), false, false),
        (8, 4, 2560, DType::Bf16, true, (false, false), false, false),
        (8, 4, 2560, DType::Bf16, true, (false, false), true, false),
        (8, 4, 2560, DType::F32, false, (false, false), false, true),
        (8, 4, 2560, DType::Bf16, true, (false, false), true, true),
        (8, 3, 12, DType::F32, false, (false, false), false, false),
        (8, 4, 13, DType::F32, false, (false, false), false, true),
    ] {
        let dev = device_for(&s, gb10.clone(), bf16_out);
        let g = hc_graph(HcSpec {
            hc,
            hidden,
            dt,
            swap,
            export_mul: false,
            export_rms: false,
            gated,
            with_norm,
        });
        let plan = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
        let want_rule = if with_norm {
            "cuda_hc_post_norm"
        } else {
            "cuda_hc_post"
        };
        assert_eq!((plan.steps.len(), plan.steps[0].rule), (1, want_rule));
        let load = plan.steps[0].kernel.load(1).unwrap();
        let want_reads = 3 + usize::from(with_norm) + 2 * usize::from(gated);
        assert_eq!(load.reads.len(), want_reads);
        keys.push(plan.steps[0].kernel.load_key().unwrap());
        assert!(
            !explain(&g, 0, &[(Rows, rows)], &dev)
                .unwrap()
                .has_fallbacks()
        );
    }
    keys.sort();
    keys.dedup();
    assert_eq!(keys.len(), 8, "load_key must distinguish configs");
    let shared = hc_graph(HcSpec {
        hc: 4,
        hidden: 2560,
        dt: DType::F32,
        swap: (false, false),
        export_mul: true,
        export_rms: false,
        gated: false,
        with_norm: false,
    });
    let plan = lower(
        &shared,
        0,
        &[(Rows, 8)],
        &device_for(&s, gb10.clone(), false),
    )
    .unwrap();
    assert!(!plan.steps.iter().any(|s| s.rule == "cuda_hc_post"));

    // Non-allocating u32 truncation and CUDA grid-bound rejection tests.
    let dev_f32 = device_for(&s, gb10, false);
    const U32_OVER: u64 = (1u64 << 32) + 8;
    const ROWS_OVER: u64 = (1u64 << 32) + 1;
    for &(rows, hc, hidden, with_norm, banned) in &[
        (1u64, 4u64, U32_OVER, false, "cuda_hc_post"),
        (1, 4, U32_OVER, true, "cuda_hc_post_norm"),
        (1, 4, U32_OVER, true, "cuda_hc_post"),
        (1, 4, (u32::MAX as u64) - 16, true, "cuda_hc_post_norm"),
        (ROWS_OVER, 4, 8, false, "cuda_hc_post"),
        (ROWS_OVER, 4, 8, true, "cuda_hc_post_norm"),
        (ROWS_OVER, 4, 8, true, "cuda_hc_post"),
        ((1u64 << 29) + 1, 4, 8, true, "cuda_hc_post_norm"),
        (1u64 << 31, 4, 2048, false, "cuda_hc_post"),
    ] {
        let g = hc_graph(HcSpec {
            hc,
            hidden,
            dt: DType::F32,
            swap: (false, false),
            export_mul: false,
            export_rms: false,
            gated: false,
            with_norm,
        });
        let p = lower(&g, 0, &[(Rows, rows)], &dev_f32).unwrap();
        assert!(
            !p.steps.iter().any(|st| st.rule == banned),
            "rows={rows} hidden={hidden} norm={with_norm}: must reject {banned}"
        );
    }
}

#[test]
fn hc_post_parity() {
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let probe = lower(
        &hc_graph(HcSpec {
            hc: 4,
            hidden: 64,
            dt: DType::F32,
            swap: (false, false),
            export_mul: false,
            export_rms: false,
            gated: false,
            with_norm: false,
        }),
        0,
        &[(Rows, 1)],
        &Device::guess(&settings),
    )
    .unwrap();
    let platform = open(probe, &settings).unwrap().platform();
    let mut rng = Noise(4242);
    for &(rows, hc, hidden, dt, bf16_out, gated, with_norm) in &[
        (1usize, 4usize, 2560usize, DType::F32, false, false, false),
        (8, 4, 2560, DType::Bf16, true, false, false),
        (8, 4, 2560, DType::Bf16, false, false, false),
        (8, 4, 2560, DType::F32, true, true, false),
        (8, 4, 2560, DType::Bf16, true, true, false),
        (8, 3, 12, DType::F32, false, false, false),
        (8, 4, 13, DType::F32, false, true, false),
        (4, 4, 2560, DType::F32, false, false, true),
        (8, 4, 2560, DType::Bf16, true, false, true),
        (8, 4, 2560, DType::Bf16, true, true, true),
        (4, 4, 2560, DType::F32, true, true, true),
        (4, 4, 3072, DType::Bf16, true, true, true),
        (8, 4, 13, DType::F32, false, true, true),
    ] {
        let spec = HcSpec {
            hc: hc as u64,
            hidden: hidden as u64,
            dt,
            swap: (false, false),
            export_mul: false,
            export_rms: false,
            gated,
            with_norm,
        };
        let g = hc_graph(spec);
        let g_parent = hc_graph(HcSpec {
            export_mul: true,
            export_rms: with_norm,
            ..spec
        });
        let g_ref = hc_graph(HcSpec {
            dt: DType::F32,
            ..spec
        });
        let dev = device_for(&settings, platform.clone(), bf16_out);
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        let want_rule = if with_norm {
            "cuda_hc_post_norm"
        } else {
            "cuda_hc_post"
        };
        assert_eq!((plan.steps.len(), plan.steps[0].rule), (1, want_rule));
        let parent_plan = lower(&g_parent, 0, &[(Rows, rows as u64)], &dev).unwrap();
        assert!(
            !parent_plan
                .steps
                .iter()
                .any(|st| st.rule == "cuda_hc_post" || st.rule == "cuda_hc_post_norm"),
            "unfused parent plan must not select hc_post rules"
        );
        let mut inputs = vec![
            make_tensor(vec![rows, hc, hidden], dt, &mut rng),
            make_tensor(vec![rows, hidden], dt, &mut rng),
            make_tensor(vec![rows, hc], dt, &mut rng),
        ];
        if gated {
            inputs.push(make_tensor(vec![rows, hidden], dt, &mut rng));
            inputs.push(make_tensor(vec![rows, 1], dt, &mut rng));
        }
        if with_norm {
            inputs.push(make_tensor(vec![hc * hidden], dt, &mut rng));
        }
        let ref_inputs: Vec<Tensor> = inputs
            .iter()
            .map(|t| Tensor::f32(t.shape.to_vec(), to_f32(t)))
            .collect();
        let want = run(&g_ref, &[], 0, &ref_inputs).unwrap();
        let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
        let got = open(plan, &settings).unwrap().run(&views).unwrap();
        let got_parent = open(parent_plan, &settings).unwrap().run(&views).unwrap();
        let (tol, tol_par, min_cos) = if dt == DType::Bf16 || bf16_out {
            (3e-2, 5e-2, 0.9999)
        } else {
            (1e-4, 1e-4, 0.999999)
        };
        for (i, ((g_out, p_out), w_out)) in got
            .iter()
            .zip(got_parent.iter())
            .zip(want.iter())
            .enumerate()
        {
            let gv = to_f32(g_out);
            let pv = to_f32(p_out);
            let wv = w_out.floats().unwrap();
            let diff_fp32 = max_abs_diff(&gv, wv);
            let cos_fp32 = cosine_f32(&gv, wv);
            let diff_par = max_abs_diff(&gv, &pv);
            let cos_par = cosine_f32(&gv, &pv);
            eprintln!(
                "hc_post_parity out[{i}] rows={rows} hc={hc} hidden={hidden} dt={dt:?} bf16_out={bf16_out} gated={gated} norm={with_norm}: vs_parent(max_abs={diff_par:.6e}, cos={cos_par:.7}) vs_fp32(max_abs={diff_fp32:.6e}, cos={cos_fp32:.7})"
            );
            assert!(
                diff_fp32 <= tol
                    && cos_fp32 >= min_cos
                    && diff_par <= tol_par
                    && cos_par >= min_cos,
                "out[{i}] rows={rows} hc={hc} hidden={hidden} dt={dt:?} bf16_out={bf16_out} gated={gated} norm={with_norm}: diff_fp32={diff_fp32} cos_fp32={cos_fp32} diff_par={diff_par} cos_par={cos_par}"
            );
        }
    }
}
