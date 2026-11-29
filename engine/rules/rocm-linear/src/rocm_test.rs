use crate::rocm_mm::rocm_linear_source;
use crate::rocm_moe::rocm_moe_source;
use crate::rocm_trellis::rocm_trellis_source;
use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::{Asked, Platform};
use tessera_graph::DimName::Rows;
use tessera_graph::{
    Act, DType, Dim, DimExpr, Entry, EntryKind, F16, Graph, Node, NodeId, Op, Output, PathSeg,
    Port, Role, Row, Select, Shape, Stage, TensorType, View,
};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{BF16_FORM, named};
use tessera_lower::{Device, Limits, Pins, Settings, Weight, explain, lower};
use tessera_mem::trellis;
use tessera_run::open;
use tessera_run::testing::runs;
use tessera_testkit::graphs::{linear, turned};
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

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

fn chain_stage(base: &Graph, stages: &[(Stage, Option<TensorType>)]) -> Graph {
    let mut g = base.clone();
    let mut cur = g.entries[0].outputs[0].node;
    let ty = g.nodes[cur.0 as usize].ty.clone();
    for (stage, extra_ty) in stages {
        let mut args = vec![cur];
        if let Some(ety) = extra_ty {
            let port = g.entries[0].inputs.len() as u32;
            args.push(push_node(
                &mut g,
                Op::Input { entry: 0, port },
                Vec::new(),
                ety.clone(),
            ));
            g.entries[0].inputs.push(Port {
                role: Role::Logits,
                ty: ety.clone(),
            });
        }
        cur = push_node(&mut g, Op::Row(Row(vec![stage.clone()])), args, ty.clone());
    }
    g.entries[0].outputs[0].node = cur;
    g
}

fn rdna3_platform() -> Platform {
    Platform::new(Asked {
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
    })
}

fn with_bias_weight(mut g: Graph, name: &str) -> Graph {
    let mat = g.entries[0].outputs[0].node;
    let ty = g.nodes[mat.0 as usize].ty.clone();
    let b_ty = TensorType::new(vec![ty.shape.0[1].clone()], DType::F32);
    let w_id = g.weights.len() as u32;
    g.weights.push(tessera_graph::Weight {
        path: vec![PathSeg::Field(name.into())],
        ty: b_ty.clone(),
    });
    let b_node = push_node(&mut g, Op::Weight(w_id), Vec::new(), b_ty);
    let out = push_node(
        &mut g,
        Op::Row(Row(vec![Stage::Add])),
        vec![mat, b_node],
        ty,
    );
    g.entries[0].outputs[0].node = out;
    g
}

fn epi_graphs(base: &Graph, with_bias: bool, with_swiglu: bool) -> Vec<(Graph, bool)> {
    let out_ty = base.nodes[base.entries[0].outputs[0].node.0 as usize]
        .ty
        .clone();
    let mut out = Vec::new();
    let biased = with_bias_weight(base.clone(), "b");
    if with_bias {
        out.push((biased.clone(), false));
    }
    out.push((
        chain_stage(&biased, &[(Stage::Act(Act::GeluTanh), None)]),
        false,
    ));
    out.push((
        chain_stage(&biased, &[(Stage::Act(Act::Gelu), None)]),
        false,
    ));
    out.push((
        chain_stage(&biased, &[(Stage::Add, Some(out_ty.clone()))]),
        true,
    ));
    if with_swiglu {
        out.push((
            chain_stage(
                base,
                &[(Stage::Act(Act::Silu), None), (Stage::Mul, Some(out_ty))],
            ),
            true,
        ));
    }
    out
}

#[test]
fn rocm_sources_list_entries() {
    let tr = rocm_trellis_source();
    for entry in [
        "rocm_dtr_k4_t1",
        "rocm_dtr_k4_t1s",
        "rocm_dtr_k4_p1",
        "rocm_dtr_k4_t2",
        "rocm_dtr_gen1",
        "rocm_dtr_gen2",
        "rocm_dtr_reduce",
        "rocm_dtr_reduce_epi",
        "rocm_dtr_prep",
        "rocm_dtr_pre_k4_t4",
        "rocm_dtr_pre_k4_t4s",
        "rocm_dtr_pre_k4_t4r",
        "rocm_dtr_pre_k4_t8",
        "rocm_dtr_pre_k4_t8s",
        "rocm_dtr_pre_k4_t8r",
        "rocm_dtr_pre_k4_t16",
        "rocm_dtr_pre_k4_t16r",
        "rocm_dtr_pre_gen4",
        "rocm_dtr_pre_gen8",
        "rocm_dtr_pre_gen16",
    ] {
        assert!(tr.contains(entry), "missing {entry}");
    }
    let lin = rocm_linear_source();
    for s in ["", "_r4", "_r2", "_narrow", "_narrow4"] {
        assert!(lin.contains(&format!("rocm_gemv_bf16{s}")));
    }
    for entry in ["rocm_gemv_int4", "rocm_gemv_mxfp8", "rocm_mm_reduce"] {
        assert!(lin.contains(entry), "missing {entry}");
    }
    for m in [2, 3, 4] {
        for s in ["", "_sk"] {
            assert!(lin.contains(&format!("rocm_mm_bf16_mv{m}{s}")));
        }
    }
    for r in [16, 32, 64, 128] {
        assert!(lin.contains(&format!("rocm_mm_bf16_r{r}")));
        assert!(lin.contains(&format!("rocm_mm_int4_r{r}")));
    }
    for r in [16, 64, 128] {
        assert!(lin.contains(&format!("rocm_mm_mxfp8_r{r}")));
    }
    let moe = rocm_moe_source();
    for k in "pmcgx_t gen grp_pmcgx_t grp_gen group prep reduce".split(' ') {
        assert!(moe.contains(&format!("rocm_pick_{k}")));
    }
    for bm in [16, 32, 64, 128] {
        for kind in ["pmcgx", "gen"] {
            assert!(moe.contains(&format!("rocm_pick_pf{bm}_{kind}")));
        }
    }
}

fn picked_trellis_graph(dims: [u64; 4], turned: bool, repeat: bool, post: u32) -> Graph {
    let [experts, top_k, inp, out] = dims;
    let mut g = Graph::new(vec![Dim::bounded(Rows, 2048)]);
    let [row, tk, k_d, n_d, ex] = [
        DimExpr::from(Rows),
        DimExpr::Const(top_k),
        DimExpr::Const(inp),
        DimExpr::Const(out),
        DimExpr::Const(experts),
    ];
    let f32_ty = |sh| TensorType::new(sh, DType::F32);
    let x_ty = f32_ty(if repeat {
        vec![row.clone(), k_d.clone()]
    } else {
        vec![row.clone(), tk.clone(), k_d.clone()]
    });
    let ids_ty = TensorType::new(vec![row.clone(), tk.clone()], DType::U32);
    let mut inputs = vec![
        Port {
            role: Role::Logits,
            ty: x_ty.clone(),
        },
        Port {
            role: Role::Tokens,
            ty: ids_ty.clone(),
        },
    ];
    let x_in = push_node(&mut g, Op::Input { entry: 0, port: 0 }, Vec::new(), x_ty);
    let ids_in = push_node(&mut g, Op::Input { entry: 0, port: 1 }, Vec::new(), ids_ty);
    let su_ty = f32_ty(vec![row.clone(), tk.clone(), k_d.clone()]);
    let out_ty = f32_ty(vec![row.clone(), tk.clone(), n_d.clone()]);
    let x_exp = if repeat && turned {
        let one = vec![row.clone(), DimExpr::Const(1), k_d.clone()];
        let rsh = push_node(
            &mut g,
            Op::View(View::Reshape(Shape(one.clone()))),
            vec![x_in],
            f32_ty(one),
        );
        push_node(
            &mut g,
            Op::View(View::Expand {
                axis: 1,
                to: tk.clone(),
            }),
            vec![rsh],
            su_ty.clone(),
        )
    } else {
        x_in
    };
    let add_w = |g: &mut Graph, name: &str, shape: Vec<DimExpr>| {
        let id = g.weights.len() as u32;
        let ty = f32_ty(shape);
        g.weights.push(tessera_graph::Weight {
            path: vec![PathSeg::Field(name.into())],
            ty: ty.clone(),
        });
        push_node(g, Op::Weight(id), Vec::new(), ty)
    };
    let row_op = |g: &mut Graph, s: Stage, args: Vec<_>, ty: TensorType| {
        push_node(g, Op::Row(Row(vec![s])), args, ty)
    };
    let w = add_w(&mut g, "w", vec![ex.clone(), n_d.clone(), k_d.clone()]);
    let w_pick = push_node(
        &mut g,
        Op::Select(Select::Gather),
        vec![w, ids_in],
        f32_ty(vec![row, tk, n_d.clone(), k_d.clone()]),
    );
    let mut cur = if turned {
        let su = add_w(&mut g, "su", vec![ex.clone(), k_d]);
        let sv = add_w(&mut g, "sv", vec![ex, n_d.clone()]);
        let su_p = push_node(
            &mut g,
            Op::Select(Select::Gather),
            vec![su, ids_in],
            su_ty.clone(),
        );
        let xs = row_op(&mut g, Stage::Mul, vec![x_exp, su_p], su_ty.clone());
        let xr = row_op(&mut g, Stage::Hadamard { block: 128 }, vec![xs], su_ty);
        let mm = push_node(&mut g, Op::Matmul, vec![xr, w_pick], out_ty.clone());
        let yr = row_op(
            &mut g,
            Stage::Hadamard { block: 128 },
            vec![mm],
            out_ty.clone(),
        );
        let sv_p = push_node(
            &mut g,
            Op::Select(Select::Gather),
            vec![sv, ids_in],
            out_ty.clone(),
        );
        row_op(&mut g, Stage::Mul, vec![yr, sv_p], out_ty.clone())
    } else {
        push_node(&mut g, Op::Matmul, vec![x_exp, w_pick], out_ty.clone())
    };
    if post == 1 {
        let s_out = add_w(&mut g, "signs_out", vec![n_d]);
        cur = row_op(&mut g, Stage::Mul, vec![cur, s_out], out_ty);
    } else if post == 2 {
        inputs.push(Port {
            role: Role::Logits,
            ty: out_ty.clone(),
        });
        let extra = push_node(
            &mut g,
            Op::Input { entry: 0, port: 2 },
            Vec::new(),
            out_ty.clone(),
        );
        let act = row_op(&mut g, Stage::Act(Act::Silu), vec![cur], out_ty.clone());
        cur = row_op(&mut g, Stage::Mul, vec![act, extra], out_ty);
    }
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs,
        outputs: vec![Output {
            role: Role::Logits,
            node: cur,
        }],
    });
    g
}

#[test]
fn rocm_rdna3_selection() {
    let rows = [Dim::bounded(Rows, 2048)];
    let rdna = rdna3_platform();

    // Trellis K4 rotated: small-M and prefill.
    let tr_form = named("trellis_k4").unwrap();
    let dev_tr = Device::default()
        .on(rdna.clone())
        .pinned(Pins::default().pin("w", tr_form));
    let g_tr = turned(&rows);
    for (m, want) in [
        (1u64, "rocm_trellis_turned"),
        (16, "rocm_trellis_turned"),
        (64, "rocm_trellis_prep"),
        (256, "rocm_trellis_prep"),
    ] {
        let plan = lower(&g_tr, 0, &[(Rows, m)], &dev_tr).unwrap();
        let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        assert!(
            names.iter().any(|n| n.contains(want)),
            "m={m} got {names:?}"
        );
        let r = explain(&g_tr, 0, &[(Rows, m)], &dev_tr).unwrap();
        assert!(!r.has_fallbacks(), "m={m}: {}", r.format(10));
    }

    // BF16 shapes under discrete and Strix Halo APU sim specs.
    let mut rdna_apu = rdna.clone();
    rdna_apu.arch = "gfx11_5".into();
    rdna_apu.name = "Radeon 8060S Graphics".into();
    rdna_apu.units = 20;
    rdna_apu.bandwidth = 64e9;
    let dev_bf = Device::guess(&Settings::default())
        .on(rdna.clone())
        .pinned(Pins::all(BF16_FORM));
    let dev_bf_apu = Device::guess(&Settings::default())
        .on(rdna_apu)
        .pinned(Pins::all(BF16_FORM));
    for (k, n) in [(1152u64, 4304u64), (4304, 1152), (2048, 2048)] {
        let g = linear(&rows, k, n);
        let p1 = lower(&g, 0, &[(Rows, 1)], &dev_bf).unwrap();
        assert_eq!(p1.steps[0].kernel.name(), "rocm_gemv_bf16");
        for m in [16u64, 64, 256] {
            let pm = lower(&g, 0, &[(Rows, m)], &dev_bf).unwrap();
            assert!(
                pm.steps[0].kernel.name().starts_with("rocm_mm_bf16"),
                "{k}x{n} m={m} got {:?}",
                pm.steps[0].kernel.name()
            );
            let r = explain(&g, 0, &[(Rows, m)], &dev_bf).unwrap();
            assert!(!r.has_fallbacks(), "{k}x{n} m={m}: {}", r.format(10));
        }
    }

    for (k, n, m, want) in [
        (3072u64, 2304u64, 1u64, "rocm_gemv_bf16"),
        (2304, 3072, 1, "rocm_gemv_bf16"),
        (2304, 1024, 1, "rocm_gemv_bf16"),
        (2304, 201024, 1, "rocm_gemv_bf16"),
        (64, 2304, 1, "rocm_gemv_bf16"),
        (4608, 64, 1, "rocm_gemv_bf16"),
        (2304, 128, 1, "rocm_gemv_bf16"),
        (2304, 384, 1, "rocm_gemv_bf16"),
        (2304, 37, 1, "rocm_gemv_bf16"),
        (2304, 201024, 4, "rocm_mm_bf16_mv"),
        (2304, 3072, 4, "rocm_mm_bf16_mv"),
        (3072, 2304, 4, "rocm_mm_bf16_mv"),
        (2304, 3072, 8, "rocm_mm_bf16"),
        (3072, 2304, 2, "rocm_mm_bf16_mv"),
        (2304, 1024, 2, "rocm_mm_bf16_mv"),
        (64, 2304, 4, "rocm_mm_bf16_mv"),
        (40, 19, 3, "rocm_mm_bf16_mv"),
        (2304, 1024, 8, "rocm_mm_bf16"),
        (4608, 64, 4, "rocm_mm_bf16_mv_sk"),
        (2304, 128, 4, "rocm_mm_bf16_mv_sk"),
        (2304, 384, 4, "rocm_mm_bf16_mv_sk"),
        (2304, 128, 8, "rocm_mm_bf16_sk"),
    ] {
        let g = linear(&rows, k, n);
        for dev in [&dev_bf, &dev_bf_apu] {
            let p = lower(&g, 0, &[(Rows, m)], dev).unwrap();
            assert_eq!(p.steps[0].kernel.name(), want, "{k}x{n} m={m}");
            assert!(!explain(&g, 0, &[(Rows, m)], dev).unwrap().has_fallbacks());
        }
    }

    // Fused epilogues on BF16 (f32/bf16 bias, gelu, residual, SwiGLU).
    let base = linear(&rows, 1152, 4304);
    let out_ty = base.nodes[base.entries[0].outputs[0].node.0 as usize]
        .ty
        .clone();
    let bias_ty = TensorType::new(vec![out_ty.shape.0[1].clone()], DType::F32);
    let dev_bf_all = Device::default()
        .on(rdna.clone())
        .pinned(Pins::all(BF16_FORM));
    let mut bf_sel = vec![
        chain_stage(&base, &[(Stage::Add, Some(bias_ty))]),
        chain_stage(&base, &[(Stage::Add, Some(out_ty))]),
    ];
    bf_sel.extend(epi_graphs(&base, true, true).into_iter().map(|(g, _)| g));
    for g in bf_sel {
        for m in [4u64, 64] {
            let pm = lower(&g, 0, &[(Rows, m)], &dev_bf_all).unwrap();
            assert!(pm.steps[0].kernel.name().starts_with("rocm_mm_bf16"));
            assert!(!pm.steps.iter().any(|s| s.kernel.name() == "map"));
        }
    }

    // Fused epilogues on Trellis K4 prefill (ks=1 and split-K).
    let dev_tr_bf = Device::default()
        .on(rdna.clone())
        .pinned(Pins::default().pin("w", tr_form).pin("b", BF16_FORM));
    for (g, _) in epi_graphs(&g_tr, true, true) {
        for m in [64u64, 256] {
            let pm = lower(&g, 0, &[(Rows, m)], &dev_tr_bf).unwrap();
            assert!(
                pm.steps
                    .iter()
                    .any(|s| s.kernel.name().contains("rocm_trellis"))
            );
            assert!(
                !pm.steps.iter().any(|s| s.kernel.name() == "map"),
                "m={m} unfused map in {:?}",
                pm.steps.iter().map(|s| s.kernel.name()).collect::<Vec<_>>()
            );
        }
    }

    // INT4_G32 and MXFP8 selection for GEMV and GEMM.
    for (fname, gemv_name, mm_prefix, k, n) in [
        (
            "int4_g32",
            "rocm_gemv_int4_g32",
            "rocm_mm_int4_g32",
            6144,
            2048,
        ),
        (
            "int4_g32",
            "rocm_gemv_int4_g32",
            "rocm_mm_int4_g32",
            4096,
            12288,
        ),
        ("mxfp8", "rocm_gemv_mxfp8", "rocm_mm_mxfp8", 2048, 2048),
    ] {
        let dev = Device::default()
            .on(rdna.clone())
            .pinned(Pins::all(named(fname).unwrap()));
        let g = linear(&rows, k, n);
        let p1 = lower(&g, 0, &[(Rows, 1)], &dev).unwrap();
        assert_eq!(p1.steps[0].kernel.name(), gemv_name);
        let p64 = lower(&g, 0, &[(Rows, 64)], &dev).unwrap();
        assert!(p64.steps[0].kernel.name().starts_with(mm_prefix));
    }

    // Picked trellis MoE decode and grouped WMMA prefill selection.
    for (fname, dims, turned, repeat, post) in [
        (
            "trellis_mix_pmcgx",
            [128u64, 8, 2304, 1152],
            true,
            true,
            0u32,
        ),
        ("trellis_mix_pmcgx", [128, 8, 1152, 2304], true, false, 1),
        ("trellis_k3_pmcgx", [16, 4, 256, 256], true, true, 0),
        ("trellis_k4_pmcgx", [16, 4, 256, 256], true, false, 2),
        ("trellis_k3_pmcgx", [16, 4, 256, 256], false, true, 0),
    ] {
        let g = picked_trellis_graph(dims, turned, repeat, post);
        let dev = Device::default()
            .on(rdna.clone())
            .pinned(Pins::default().pin("w", named(fname).unwrap()));
        for (m, want) in [
            (1u64, "rocm_picked_trellis"),
            (4, "rocm_picked_trellis"),
            (128, "rocm_picked_pf"),
            (256, "rocm_picked_pf"),
            (600, "rocm_picked_pf"),
        ] {
            let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
            let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
            assert!(
                names.iter().any(|n| n.starts_with(want)),
                "{fname} m={m} want {want}, got {names:?}"
            );
            assert!(
                !names.iter().any(|n| n.starts_with("picked")),
                "{fname} m={m} fell back: {names:?}"
            );
            let r = explain(&g, 0, &[(Rows, m)], &dev).unwrap();
            assert!(!r.has_fallbacks(), "{fname} m={m}: {}", r.format(10));
        }
    }

    // CDNA wave64 skips wave32 ROCm rules cleanly.
    let cdna = Platform::new(Asked {
        backend: "rocm",
        arch: "gfx942".into(),
        name: "AMD MI300X".into(),
        driver: String::new(),
        limits: Limits {
            lanes: 64,
            ..Limits::assumed()
        },
        units: 304,
        bandwidth: 5300e9,
        integrated: false,
        memory: 192 << 30,
    });
    let dev_cdna = Device::default().on(cdna).pinned(Pins::all(BF16_FORM));
    let p_cdna = lower(&linear(&rows, 1152, 4304), 0, &[(Rows, 1)], &dev_cdna).unwrap();
    assert!(!p_cdna.steps[0].kernel.name().starts_with("rocm_"));
    let dev_cdna_mix = Device::default()
        .on(dev_cdna.platform.clone())
        .pinned(Pins::default().pin("w", named("trellis_mix_pmcgx").unwrap()));
    let g_mix = picked_trellis_graph([8, 2, 256, 256], false, false, 0);
    let p_cmix = lower(&g_mix, 0, &[(Rows, 1)], &dev_cdna_mix).unwrap();
    assert!(
        !p_cmix
            .steps
            .iter()
            .any(|s| s.kernel.name().starts_with("rocm_"))
    );
}

struct GpuEnv<'a> {
    settings: &'a Settings,
    platform: &'a Platform,
    draws: Noise,
}

fn check_gpu_case(
    g: &Graph,
    form_name: &str,
    m: u64,
    x_shape: Vec<usize>,
    min_cos: f32,
    env: &mut GpuEnv<'_>,
) {
    let form = named(form_name).unwrap();
    let pins = if g.weights.len() > 1 {
        Pins::default().pin("w", form)
    } else {
        Pins::all(form)
    };
    let dev = Device::default().on(env.platform.clone()).pinned(pins);
    let plan = lower(g, 0, &[(Rows, m)], &dev).unwrap();
    let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
    if !names.iter().any(|n| n.contains("rocm_")) {
        let sel = tessera_lower::select(g, 0, &[(Rows, m)], &dev).unwrap();
        println!("picked={names:?} ways={:?}", sel.ways);
    }
    assert!(
        names.iter().any(|n| n.contains("rocm_")),
        "{form_name} m={m} did not pick rocm kernel: {names:?}"
    );
    let x_len: usize = x_shape.iter().product();
    let x = Tensor::f32(x_shape, (0..x_len).map(|_| env.draws.draw()).collect());
    let mut weights = Vec::new();
    for w in &g.weights {
        let sh: Vec<usize> =
            w.ty.shape
                .0
                .iter()
                .map(|d| d.value(&g.dims, &|_| None).unwrap() as usize)
                .collect();
        let n_el: usize = sh.iter().product();
        let raw: Vec<f32> = (0..n_el).map(|_| env.draws.draw() * 0.5).collect();
        let data = if sh.len() == 2 {
            form.roundtrip(&raw)
        } else {
            raw
        };
        weights.push(Tensor::f32(sh, data));
    }
    let want = run(g, &weights, 0, std::slice::from_ref(&x)).unwrap();
    let mut runner = open(plan, env.settings).unwrap();
    for (i, w) in weights.iter().enumerate() {
        runner.load(i as u32, w.view()).unwrap();
    }
    let got = runner.run(&[x.view()]).unwrap().remove(0);
    let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
    let diff = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
    println!("{form_name:14} m={m:4} {names:?} cos={cos:.6} max_abs={diff:.3e}");
    assert!(
        cos >= min_cos,
        "{form_name} m={m}: cos={cos} < {min_cos} (max_abs={diff})"
    );
}

fn check_trellis_case(
    spec: (u32, &str, bool, u32),
    [inp, out]: [usize; 2],
    m: u64,
    env: &mut GpuEnv<'_>,
) {
    let (k_bits, book, rot, side) = spec;
    let rows = [Dim::bounded(Rows, 2048)];
    let g = linear(&rows, inp as u64, out as u64);
    let base_name = format!("trellis_k{k_bits}{book}");
    let form_name = if rot {
        format!("{base_name}_rot")
    } else {
        base_name
    };
    let form = named(&form_name).unwrap();
    let entries: Vec<u8> = (0..out * inp * k_bits as usize / 8)
        .map(|_| (env.draws.word() & 0xFF) as u8)
        .collect();
    let mut bytes = trellis::packed(inp, out, side, &entries);
    if rot {
        let scales =
            (0..inp + out).flat_map(|i| F16::from(1.0 + (i % 7) as f32 / 8.0).0.to_le_bytes());
        bytes.extend(scales);
    }
    let w = Tensor::f32(vec![out, inp], form.unpack_all(&bytes));
    let x = Tensor::f32(
        vec![m as usize, inp],
        (0..m as usize * inp).map(|_| env.draws.draw()).collect(),
    );
    let want = run(&g, &[w], 0, std::slice::from_ref(&x)).unwrap();
    let dev = Device::default()
        .on(env.platform.clone())
        .pinned(Pins::all(form));
    let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
    let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
    assert!(
        names.iter().any(|n| n.contains("rocm_trellis")),
        "{form_name} side={side} m={m} picked {names:?}"
    );
    let mut runner = open(plan, env.settings).unwrap();
    runner.load_weight(0, &Weight::Packed(form, bytes)).unwrap();
    let got = runner.run(&[x.view()]).unwrap().remove(0);
    let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
    let diff = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
    println!("{form_name:18} s={side} m={m:4} {names:?} cos={cos:.6} max_abs={diff:.3e}");
    assert!(
        cos >= 0.9999,
        "{form_name} side={side} m={m}: cos={cos} (max_abs={diff})"
    );
}

fn check_epi_gpu(
    g: &Graph,
    pins: Pins,
    m: u64,
    in_shapes: &[Vec<usize>],
    min_cos: f32,
    env: &mut GpuEnv<'_>,
) {
    let dev = Device::default().on(env.platform.clone()).pinned(pins);
    let plan = lower(g, 0, &[(Rows, m)], &dev).unwrap();
    let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
    assert!(
        names.iter().any(|n| n.contains("rocm_")) && !names.contains(&"map"),
        "epi m={m} picked {names:?}"
    );
    let inputs: Vec<Tensor> = in_shapes
        .iter()
        .map(|sh| {
            let len: usize = sh.iter().product();
            Tensor::f32(
                sh.clone(),
                (0..len).map(|_| env.draws.draw() * 0.5).collect(),
            )
        })
        .collect();
    let mut weights = Vec::new();
    let mut packed: Vec<(u32, Weight)> = Vec::new();
    for (i, w) in g.weights.iter().enumerate() {
        let sh: Vec<usize> =
            w.ty.shape
                .0
                .iter()
                .map(|d| d.value(&g.dims, &|_| None).unwrap() as usize)
                .collect();
        let n_el: usize = sh.iter().product();
        let form = dev.pins.form(&w.path);
        if form.name().starts_with("trellis_") {
            let (out, inp) = (sh[0], sh[1]);
            let entries: Vec<u8> = (0..out * inp / 2)
                .map(|_| (env.draws.word() & 0xFF) as u8)
                .collect();
            let mut bytes = trellis::packed(inp, out, 1, &entries);
            let scales =
                (0..inp + out).flat_map(|j| F16::from(1.0 + (j % 7) as f32 / 8.0).0.to_le_bytes());
            bytes.extend(scales);
            weights.push(Tensor::f32(sh, form.unpack_all(&bytes)));
            packed.push((i as u32, Weight::Packed(form, bytes)));
            continue;
        }
        let raw: Vec<f32> = (0..n_el).map(|_| env.draws.draw() * 0.5).collect();
        let data = form.roundtrip(&raw);
        weights.push(Tensor::f32(sh, data));
    }
    let want = run(g, &weights, 0, &inputs).unwrap();
    let mut runner = open(plan, env.settings).unwrap();
    for (i, w) in weights.iter().enumerate() {
        if let Some((_, pw)) = packed.iter().find(|(idx, _)| *idx == i as u32) {
            runner.load_weight(i as u32, pw).unwrap();
        } else {
            runner.load(i as u32, w.view()).unwrap();
        }
    }
    let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
    let got = runner.run(&views).unwrap().remove(0);
    let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
    let diff = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
    println!("epi m={m:4} {names:?} cos={cos:.6} max_abs={diff:.3e}");
    assert!(cos >= min_cos, "epi m={m} {names:?}: cos={cos} < {min_cos}");
}

fn rocm_gpu_setup() -> Option<(Settings, Platform)> {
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
    Some((settings, platform))
}

#[test]
fn rocm_mv_parity() {
    let Some((settings, platform)) = rocm_gpu_setup() else {
        return;
    };
    let rows = [Dim::bounded(Rows, 2048)];
    let mut env = GpuEnv {
        settings: &settings,
        platform: &platform,
        draws: Noise(77),
    };
    for (k, n, m) in [
        (1152u64, 4304u64, 2u64),
        (1152, 4304, 4),
        (1152, 4304, 8),
        (4304, 1152, 2),
        (4304, 1152, 4),
        (4304, 1152, 8),
        (3072, 2304, 1),
        (4608, 64, 1),
        (2304, 128, 1),
        (2304, 384, 1),
        (2304, 37, 1),
        (4608, 64, 4),
        (2304, 128, 4),
        (2304, 384, 4),
        (2304, 128, 8),
        (2304, 1024, 3),
        (2304, 1024, 5),
        (64, 2304, 4),
        (40, 19, 3),
    ] {
        let g = linear(&rows, k, n);
        check_gpu_case(
            &g,
            "bf16",
            m,
            vec![m as usize, k as usize],
            0.99995,
            &mut env,
        );
    }
    let bf_base = linear(&rows, 1024, 512);
    for (g, has_res) in epi_graphs(&bf_base, true, false) {
        let mut sh = vec![vec![4usize, 1024]];
        if has_res {
            sh.push(vec![4, 512]);
        }
        check_epi_gpu(&g, Pins::all(BF16_FORM), 4, &sh, 0.9999, &mut env);
    }
}

#[test]
fn rocm_gpu_parity() {
    let Some((settings, platform)) = rocm_gpu_setup() else {
        return;
    };
    let rows = [Dim::bounded(Rows, 2048)];
    let mut env = GpuEnv {
        settings: &settings,
        platform: &platform,
        draws: Noise(42),
    };

    // BF16 ViT MLP shapes (GEMV + WMMA).
    for (k, n) in [(1152u64, 4304u64), (4304, 1152)] {
        let g = linear(&rows, k, n);
        for m in [1u64, 16, 64, 256] {
            check_gpu_case(
                &g,
                "bf16",
                m,
                vec![m as usize, k as usize],
                0.99995,
                &mut env,
            );
        }
    }

    // INT4_G32 and MXFP8 (GEMV, WMMA r16/r64/r128, split-K).
    for (fname, k, n) in [
        ("int4_g32", 1024u64, 512u64),
        ("int4_g32", 512, 2048),
        ("mxfp8", 1024, 512),
    ] {
        let g = linear(&rows, k, n);
        for m in [1u64, 16, 64, 256] {
            check_gpu_case(&g, fname, m, vec![m as usize, k as usize], 0.9995, &mut env);
        }
    }

    // Trellis K4 rotated (side=OUT and side=IN), small-M and prefill.
    for side in [1u32, 2] {
        for m in [1u64, 16, 24, 64] {
            check_trellis_case((4, "", true, side), [512, 512], m, &mut env);
        }
    }
    // Prefill split-K at M=64 and M=65.
    check_trellis_case((4, "", true, 1), [1024, 512], 64, &mut env);
    check_trellis_case((4, "", true, 2), [1024, 512], 64, &mut env);
    check_trellis_case((4, "", true, 1), [1024, 512], 65, &mut env);
    // Prefill NT=8 and NT=16 (128x128 and 256x128 tiles).
    check_trellis_case((4, "", true, 1), [256, 1280], 130, &mut env);
    check_trellis_case((4, "", true, 1), [256, 2560], 512, &mut env);
    // Plain Trellis K4, PMCGX, and MUL1 codebooks.
    for (k_bits, book, rot, m) in [
        (4u32, "", false, 16u64),
        (4, "", false, 64),
        (4, "_pmcgx", true, 16),
        (4, "_pmcgx", true, 64),
        (3, "_mul1", true, 16),
        (3, "_mul1", true, 64),
    ] {
        check_trellis_case((k_bits, book, rot, 1), [512, 512], m, &mut env);
    }

    // Fused ViT epilogues on BF16 (direct and split-K).
    let bf_base = linear(&rows, 1024, 512);
    for (g, has_res) in epi_graphs(&bf_base, true, false) {
        for m in [16u64, 64] {
            let mut sh = vec![vec![m as usize, 1024]];
            if has_res {
                sh.push(vec![m as usize, 512]);
            }
            check_epi_gpu(&g, Pins::all(BF16_FORM), m, &sh, 0.9999, &mut env);
        }
    }

    // Fused ViT and SwiGLU epilogues on Trellis K4.
    let tr_form = named("trellis_k4_rot").unwrap();
    let tr_pins = || Pins::default().pin("w", tr_form).pin("b", BF16_FORM);
    for (k, n, m) in [(1024u64, 512u64, 65u64), (256, 2560, 256)] {
        let base = linear(&rows, k, n);
        for (g, has_res) in epi_graphs(&base, false, true) {
            let mut sh = vec![vec![m as usize, k as usize]];
            if has_res {
                sh.push(vec![m as usize, n as usize]);
            }
            check_epi_gpu(&g, tr_pins(), m, &sh, 0.9999, &mut env);
        }
    }

    // Picked trellis decode and grouped WMMA prefill (BM=16, 32, 64).
    let mix_w = [2u32, 3, 4, 3, 2, 4, 3, 4];
    let mix = Some(&mix_w[..]);
    for (fname, widths, opts, m) in [
        ("trellis_k2_pmcgx", None, (true, true, 0u32, 1u32), 1u64),
        ("trellis_k3_pmcgx", None, (true, false, 1, 2), 4),
        ("trellis_k4_pmcgx", None, (true, true, 2, 1), 1),
        ("trellis_k3_pmcgx", None, (false, true, 0, 1), 4),
        ("trellis_k3_mul1", None, (true, true, 0, 1), 1),
        ("trellis_mix_pmcgx", mix, (true, true, 0, 1), 1),
        ("trellis_mix_pmcgx", mix, (true, false, 1, 2), 4),
        ("trellis_mix_pmcgx", mix, (true, true, 2, 1), 4),
        ("trellis_k3_pmcgx", None, (true, true, 0, 1), 16),
        ("trellis_k4_pmcgx", None, (true, false, 1, 2), 32),
        ("trellis_k2_pmcgx", None, (false, true, 0, 1), 32),
        ("trellis_mix_pmcgx", mix, (true, true, 0, 1), 16),
        ("trellis_mix_pmcgx", mix, (true, false, 1, 2), 32),
        ("trellis_mix_pmcgx", mix, (true, true, 2, 1), 65),
    ] {
        check_picked_trellis(fname, widths, [8, 4, 256, 256], opts, m, &mut env);
    }
}

fn check_picked_trellis(
    fname: &str,
    widths: Option<&[u32]>,
    dims: [usize; 4],
    opts: (bool, bool, u32, u32),
    m: u64,
    env: &mut GpuEnv<'_>,
) {
    let [experts, top_k, inp, out] = dims;
    let (turned, repeat, post, side) = opts;
    let g = picked_trellis_graph(dims.map(|d| d as u64), turned, repeat, post);
    let form = named(fname).unwrap();
    let bytes = if let Some(ws) = widths {
        let (mut buf, offsets) = trellis::alloc_mixed(inp, out, side, ws);
        for (&off, &k) in offsets.iter().zip(ws) {
            for b in &mut buf[off..off + inp * out * k as usize / 8] {
                *b = (env.draws.word() & 0xFF) as u8;
            }
        }
        buf
    } else {
        let (k, _) = trellis::parse_form(fname).unwrap();
        let entries: Vec<u8> = (0..experts * out * inp * k as usize / 8)
            .map(|_| (env.draws.word() & 0xFF) as u8)
            .collect();
        trellis::packed(inp, out, side, &entries)
    };
    let mut weights = vec![Tensor::f32(
        vec![experts, out, inp],
        form.unpack_all(&bytes),
    )];
    let mut draw_vec = |n: usize| -> Vec<f32> { (0..n).map(|_| env.draws.draw() * 0.5).collect() };
    if turned {
        weights.push(Tensor::f32(vec![experts, inp], draw_vec(experts * inp)));
        weights.push(Tensor::f32(vec![experts, out], draw_vec(experts * out)));
    }
    if post == 1 {
        weights.push(Tensor::f32(vec![out], draw_vec(out)));
    }
    let ms = m as usize;
    let x_sh = if repeat {
        vec![ms, inp]
    } else {
        vec![ms, top_k, inp]
    };
    let x_len: usize = x_sh.iter().product();
    let mut inputs = vec![
        Tensor::f32(x_sh, draw_vec(x_len)),
        Tensor::u32(
            vec![ms, top_k],
            (0..ms * top_k).map(|i| (i % experts) as u32).collect(),
        ),
    ];
    if post == 2 {
        inputs.push(Tensor::f32(
            vec![ms, top_k, out],
            draw_vec(ms * top_k * out),
        ));
    }
    let want = run(&g, &weights, 0, &inputs).unwrap();
    let dev = Device::default()
        .on(env.platform.clone())
        .pinned(Pins::default().pin("w", form));
    let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
    let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
    let want_prefix = if ms * top_k >= 64 && ms * top_k >= experts * 4 {
        "rocm_picked_pf"
    } else {
        "rocm_picked_trellis"
    };
    assert!(
        names.iter().any(|n| n.starts_with(want_prefix)),
        "{fname} m={m} picked {names:?}"
    );
    let mut runner = open(plan, env.settings).unwrap();
    runner.load_weight(0, &Weight::Packed(form, bytes)).unwrap();
    for (i, w) in weights.iter().enumerate().skip(1) {
        runner.load(i as u32, w.view()).unwrap();
    }
    let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
    let got = runner.run(&views).unwrap().remove(0);
    let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
    let diff = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
    println!("{fname:18} p={post} s={side} m={m:2} {names:?} cos={cos:.6} max_abs={diff:.3e}");
    assert!(cos >= 0.9999, "{fname} m={m}: cos={cos} (max_abs={diff})");
}
