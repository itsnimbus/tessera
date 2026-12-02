use crate::{
    mm::rocm_mm_source, moe::rocm_moe_source, moe_glu::rocm_glu_source,
    softcap_test::inkling_moe_graph, trellis::rocm_trellis_source,
};
use tessera_device_linear::rocm_gemv_source;
use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::{Asked, Platform};
use tessera_graph::DimName::Rows;
use tessera_graph::{
    Act, DType, Dim, DimExpr, F16, Graph, NodeId, Op, PathSeg, Row, Select, Stage, TensorType,
};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{BF16_FORM, named};
use tessera_lower::module::bare_bounds;
use tessera_lower::{Device, Knobs, Limits, Pins, Settings, Source, Weight, explain, lower};
use tessera_mem::trellis;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::{linear, push_node, turned, with_stage};
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

pub(crate) fn rdna3_platform() -> Platform {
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
    if with_bias {
        out.push((with_bias_weight(base.clone(), "b"), false));
    }
    out.push((
        with_stage(
            with_bias_weight(base.clone(), "b"),
            Stage::Act(Act::GeluTanh),
            None,
        ),
        false,
    ));
    out.push((
        with_stage(
            with_bias_weight(base.clone(), "b"),
            Stage::Act(Act::Gelu),
            None,
        ),
        false,
    ));
    out.push((
        with_stage(
            with_bias_weight(base.clone(), "b"),
            Stage::Add,
            Some(out_ty.clone()),
        ),
        true,
    ));
    if with_swiglu {
        out.push((
            with_stage(
                with_stage(base.clone(), Stage::Act(Act::Silu), None),
                Stage::Mul,
                Some(out_ty),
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
    let gemv = rocm_gemv_source();
    for s in ["", "_r4", "_r2", "_narrow", "_narrow4"] {
        assert!(gemv.contains(&format!("rocm_gemv_bf16{s}")));
    }
    for entry in ["rocm_gemv_int4", "rocm_gemv_q4_0", "rocm_gemv_mxfp8"] {
        assert!(gemv.contains(entry), "missing {entry}");
    }
    let lin = rocm_mm_source();
    assert!(lin.contains("rocm_mm_reduce"), "missing rocm_mm_reduce");
    for m in [2, 3, 4] {
        for s in ["", "_sk"] {
            assert!(lin.contains(&format!("rocm_mm_bf16_mv{m}{s}")));
        }
    }
    for r in [16, 32, 64, 128] {
        assert!(lin.contains(&format!("rocm_mm_bf16_r{r}")));
    }
    for form in ["rocm_mm_int4, false", "rocm_mm_q4_0, true"] {
        assert!(lin.contains(&format!("ROCM_MM_INT4_FORM({form})")));
    }
    for r in [16, 64, 128] {
        assert!(lin.contains(&format!("rocm_mm_mxfp8_r{r}")));
    }
    let moe = rocm_moe_source();
    for k in "pmcgx_t gen grp_pmcgxt grp_gen group prep reduce".split(' ') {
        assert!(moe.contains(&format!("rocm_pick_{k}")));
    }
    for bm in [16, 32, 64, 128] {
        for kind in ["pmcgx", "gen"] {
            assert!(moe.contains(&format!("rocm_pick_pf{bm}_{kind}")));
        }
    }
}

pub(crate) fn add_weight(g: &mut Graph, name: &str, shape: Vec<DimExpr>) -> NodeId {
    let id = g.weights.len() as u32;
    let ty = TensorType::new(shape, DType::F32);
    g.weights.push(tessera_graph::Weight {
        path: vec![PathSeg::Field(name.into())],
        ty: ty.clone(),
    });
    push_node(g, Op::Weight(id), Vec::new(), ty)
}

pub(crate) fn row_stage(g: &mut Graph, stage: Stage, args: Vec<NodeId>, ty: TensorType) -> NodeId {
    push_node(g, Op::Row(Row(vec![stage])), args, ty)
}

/// Picked-expert matmul between two Hadamard rotations.
pub(crate) fn rotated_matmul(
    g: &mut Graph,
    x: NodeId,
    ids: NodeId,
    prefix: &str,
    dims: [u64; 4],
) -> NodeId {
    let [experts, top_k, inp, out] = dims.map(DimExpr::Const);
    let row = DimExpr::from(Rows);
    let in_ty = TensorType::new(vec![row.clone(), top_k.clone(), inp.clone()], DType::F32);
    let out_ty = TensorType::new(vec![row.clone(), top_k.clone(), out.clone()], DType::F32);
    let w_shape = vec![experts.clone(), out.clone(), inp.clone()];
    let w = add_weight(g, &format!("{prefix}w"), w_shape);
    let su = add_weight(
        g,
        &format!("{prefix}su"),
        vec![experts.clone(), inp.clone()],
    );
    let sv = add_weight(g, &format!("{prefix}sv"), vec![experts, out.clone()]);
    let picked_ty = TensorType::new(vec![row, top_k, out, inp], DType::F32);
    let w_p = push_node(g, Op::Select(Select::Gather), vec![w, ids], picked_ty);
    let su_p = push_node(g, Op::Select(Select::Gather), vec![su, ids], in_ty.clone());
    let sv_p = push_node(g, Op::Select(Select::Gather), vec![sv, ids], out_ty.clone());
    let xs = row_stage(g, Stage::Mul, vec![x, su_p], in_ty.clone());
    let xr = row_stage(g, Stage::Hadamard { block: 128 }, vec![xs], in_ty);
    let mm = push_node(g, Op::Matmul, vec![xr, w_p], out_ty.clone());
    let yr = row_stage(g, Stage::Hadamard { block: 128 }, vec![mm], out_ty.clone());
    row_stage(g, Stage::Mul, vec![yr, sv_p], out_ty)
}

pub(crate) use tessera_testkit::graphs::picked_trellis as picked_trellis_graph;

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

    let dev_f32 = Device::guess(&Settings::default()).on(rdna.clone());
    for (m, n, want) in [
        (1u64, 32u64, "rocm_gemv_f32"),
        (2, 24, "rocm_mm_f32_sk"),
        (2048, 32, "rocm_mm_f32"),
    ] {
        let g = linear(&rows, 2304, n);
        let p = lower(&g, 0, &[(Rows, m)], &dev_f32).unwrap();
        assert_eq!(p.steps[0].kernel.name(), want, "f32 n={n} m={m}");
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
        with_stage(base.clone(), Stage::Add, Some(bias_ty)),
        with_stage(base.clone(), Stage::Add, Some(out_ty)),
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

    // INT4_G32, Q4_0 and MXFP8 selection for GEMV and GEMM.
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
        ("q4_0", "rocm_gemv_q4_0", "rocm_mm_q4_0", 2560, 2560),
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

pub(crate) struct GpuEnv<'a> {
    pub(crate) settings: &'a Settings,
    pub(crate) platform: &'a Platform,
    pub(crate) draws: Noise,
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

pub(crate) fn check_epi_gpu(
    g: &Graph,
    pins: Pins,
    m: u64,
    in_shapes: &[Vec<usize>],
    min_cos: f32,
    env: &mut GpuEnv<'_>,
) {
    check_epi_scaled(g, pins, m, in_shapes, 1.0, min_cos, env);
}

/// Like `check_epi_gpu`, with the first input scaled by `x_scale`.
pub(crate) fn check_epi_scaled(
    g: &Graph,
    pins: Pins,
    m: u64,
    in_shapes: &[Vec<usize>],
    x_scale: f32,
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
    let mut inputs = Vec::new();
    for (i, sh) in in_shapes.iter().enumerate() {
        let len: usize = sh.iter().product();
        let scale = if i == 0 { 0.5 * x_scale } else { 0.5 };
        let data = (0..len).map(|_| env.draws.draw() * scale).collect();
        inputs.push(Tensor::f32(sh.clone(), data));
    }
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

pub(crate) fn rocm_gpu_setup() -> Option<(Settings, Platform)> {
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
        check_gpu_case(
            &linear(&rows, k, n),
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

    // F32, INT4_G32, Q4_0 and MXFP8: GEMV, tiles and split-K.
    for (fname, k, n) in [
        ("f32", 2304u64, 32u64),
        ("f32", 128, 160),
        ("int4_g32", 1024, 512),
        ("int4_g32", 512, 2048),
        ("q4_0", 512, 256),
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
    // Rotated K2 and K3 PMCGX small-M, split-K and direct.
    for k_bits in [3u32, 2] {
        for inp in [512usize, 128] {
            for m in [1u64, 8, 16] {
                check_trellis_case((k_bits, "_pmcgx", true, 1), [inp, 512], m, &mut env);
            }
        }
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
}

fn fixed_text(src: Source) -> Option<&'static str> {
    match src {
        Source::Fixed { text, .. } => Some(text[Backend::Rocm]),
        Source::Made(_) => None,
    }
}

fn with_knobs(mut dev: Device, knobs: Knobs) -> Device {
    dev.knobs = knobs;
    dev
}

#[test]
fn rocm_launch_bounds_knobs() {
    for src in [
        rocm_mm_source(),
        rocm_trellis_source(),
        rocm_moe_source(),
        rocm_glu_source(),
    ] {
        assert_eq!(bare_bounds(src, Backend::Rocm), 0);
    }

    let mut bad = Knobs::default();
    for spec in [
        "rocm_mm:waves_per_eu",
        "rocm_mm:reduce_waves_per_eu",
        "rocm_trellis_mma:waves_per_eu",
        "rocm_trellis_mma:prep_waves_per_eu",
        "rocm_trellis_mma:reduce_waves_per_eu",
        "rocm_picked_trellis:waves_per_eu",
        "rocm_picked_trellis:prep_waves_per_eu",
        "rocm_picked_trellis:reduce_waves_per_eu",
        "rocm_picked_glu:waves_per_eu",
        "rocm_picked_glu:reduce_waves_per_eu",
    ] {
        assert!(bad.parse(&format!("{spec}=0")).is_err(), "{spec}=0");
        assert!(bad.parse(&format!("{spec}=17")).is_err(), "{spec}=17");
    }

    let rdna = rdna3_platform();
    let rows = [Dim::bounded(Rows, 2048)];

    // rocm_mm split-K compute and reduce defines.
    let g_mm = linear(&rows, 4096, 128);
    let dev_mm_base = Device::default()
        .on(rdna.clone())
        .pinned(Pins::all(BF16_FORM));
    let plan_mm_base = lower(&g_mm, 0, &[(Rows, 4)], &dev_mm_base).unwrap();
    assert!(plan_mm_base.steps.len() >= 2);
    for s in &plan_mm_base.steps {
        if let Some(txt) = fixed_text(s.kernel.source()) {
            assert!(!txt.starts_with("#define ROCM_MM_"));
        }
    }
    let mut k_mm = Knobs::default();
    k_mm.parse("rocm_mm:waves_per_eu=8,rows=1..8,chip=gfx1151")
        .unwrap();
    k_mm.parse("rocm_mm:reduce_waves_per_eu=4,rows=1..8,chip=gfx1151")
        .unwrap();
    let dev_mm = with_knobs(dev_mm_base, k_mm);
    let plan_mm = lower(&g_mm, 0, &[(Rows, 4)], &dev_mm).unwrap();
    assert!(plan_mm.steps.iter().any(|s| {
        fixed_text(s.kernel.source()).is_some_and(|t| t.starts_with("#define ROCM_MM_WAVES 8\n"))
    }));
    assert!(plan_mm.steps.iter().any(|s| {
        fixed_text(s.kernel.source())
            .is_some_and(|t| t.starts_with("#define ROCM_MM_RED_WAVES 4\n"))
    }));
    let plan_mm_miss = lower(&g_mm, 0, &[(Rows, 64)], &dev_mm).unwrap();
    assert!(plan_mm_miss.steps.iter().all(|s| {
        fixed_text(s.kernel.source()).is_none_or(|t| !t.starts_with("#define ROCM_MM_"))
    }));

    // rocm_trellis_mma compute, prep, and reduce defines.
    let g_tr = turned(&rows);
    let dev_tr_base = Device::default()
        .on(rdna.clone())
        .pinned(Pins::default().pin("w", named("trellis_k4_rot").unwrap()));
    let plan_tr_base = lower(&g_tr, 0, &[(Rows, 64)], &dev_tr_base).unwrap();
    assert!(plan_tr_base.steps.iter().all(|s| {
        fixed_text(s.kernel.source()).is_none_or(|t| !t.starts_with("#define ROCM_DTR_"))
    }));
    let mut k_tr = Knobs::default();
    k_tr.parse("rocm_trellis_mma:waves_per_eu=8,rows=33..128,chip=gfx1151")
        .unwrap();
    k_tr.parse("rocm_trellis_mma:prep_waves_per_eu=4,rows=33..128")
        .unwrap();
    k_tr.parse("rocm_trellis_mma:reduce_waves_per_eu=4")
        .unwrap();
    let plan_tr = lower(&g_tr, 0, &[(Rows, 64)], &with_knobs(dev_tr_base, k_tr)).unwrap();
    assert!(plan_tr.steps.iter().any(|s| {
        fixed_text(s.kernel.source()).is_some_and(|t| {
            t.contains("#define ROCM_DTR_WAVES 8\n")
                && t.contains("#define ROCM_DTR_PREP_WAVES 4\n")
                && t.contains("#define ROCM_DTR_RED_WAVES 4\n")
        })
    }));

    // rocm_picked_trellis decode split-K and prefill prep defines.
    let g_moe = picked_trellis_graph([8, 4, 256, 256], true, true, 0);
    let dev_moe_base = Device::default()
        .on(rdna.clone())
        .pinned(Pins::default().pin("w", named("trellis_k3_pmcgx").unwrap()));
    let mut k_moe = Knobs::default();
    k_moe.parse("rocm_picked_trellis:waves_per_eu=8").unwrap();
    k_moe
        .parse("rocm_picked_trellis:prep_waves_per_eu=4")
        .unwrap();
    k_moe
        .parse("rocm_picked_trellis:reduce_waves_per_eu=4")
        .unwrap();
    let dev_moe = with_knobs(dev_moe_base, k_moe);
    let plan_moe_dec = lower(&g_moe, 0, &[(Rows, 1)], &dev_moe).unwrap();
    assert!(plan_moe_dec.steps.iter().any(|s| {
        fixed_text(s.kernel.source()).is_some_and(|t| t.starts_with("#define ROCM_MOE_WAVES 8\n"))
    }));
    assert!(plan_moe_dec.steps.iter().any(|s| {
        fixed_text(s.kernel.source())
            .is_some_and(|t| t.starts_with("#define ROCM_MOE_RED_WAVES 4\n"))
    }));
    let plan_moe_pf = lower(&g_moe, 0, &[(Rows, 64)], &dev_moe).unwrap();
    assert!(plan_moe_pf.steps.iter().any(|s| {
        fixed_text(s.kernel.source())
            .is_some_and(|t| t.starts_with("#define ROCM_MOE_PREP_WAVES 4\n"))
    }));

    // rocm_picked_glu compute and split-K reduce defines.
    let g_glu = inkling_moe_graph([8, 4, 256, 256], 4.0, 25.0);
    let glu_form = named("trellis_k3_pmcgx").unwrap();
    let dev_glu_base = Device::default().on(rdna).pinned(
        Pins::default()
            .pin("gate_w", glu_form)
            .pin("up_w", glu_form)
            .pin("down_w", glu_form),
    );
    let mut k_glu = Knobs::default();
    k_glu.parse("rocm_picked_glu:waves_per_eu=8").unwrap();
    k_glu
        .parse("rocm_picked_glu:reduce_waves_per_eu=4")
        .unwrap();
    let plan_glu = lower(&g_glu, 0, &[(Rows, 1)], &with_knobs(dev_glu_base, k_glu)).unwrap();
    assert!(plan_glu.steps.iter().any(|s| {
        fixed_text(s.kernel.source()).is_some_and(|t| t.starts_with("#define ROCM_GLU_WAVES 8\n"))
    }));
    assert!(plan_glu.steps.iter().any(|s| {
        fixed_text(s.kernel.source())
            .is_some_and(|t| t.starts_with("#define ROCM_GLU_RED_WAVES 4\n"))
    }));
}
