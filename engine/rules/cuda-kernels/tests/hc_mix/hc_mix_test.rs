//! Selection and live CUDA parity tests for `cuda_hc_down_inject` and `cuda_hc_up_mix`.

use tessera_cuda_kernels as _;
use tessera_gpukit::{
    backend::{Backend, picked},
    platform::{Asked, Platform},
};
use tessera_graph::{
    Act, Composite, DType, Dim, DimExpr, DimName::Rows, Entry, EntryKind, Graph, Node, NodeId, Op,
    Output, Port, Region, Role, Row, Shape, Stage, TensorType, View, Weight,
};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::{
    Compute, Device, Limits, Pins, Recipe, Scoped, Settings, Weight as LowerWeight,
    form::{BF16_FORM, named},
    lower,
};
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

fn push_weight(g: &mut Graph, dims: Vec<DimExpr>, dt: DType) -> NodeId {
    let wi = g.weights.len() as u32;
    g.weights.push(Weight {
        path: vec![],
        ty: TensorType::new(dims.clone(), dt),
    });
    push(g, Op::Weight(wi), vec![], dims, dt)
}

fn push_up_mix(
    g: &mut Graph,
    down: NodeId,
    hn: NodeId,
    w_up: NodeId,
    r: DimExpr,
    hidden: u64,
) -> NodeId {
    let hc = 4u64;
    let hd = vec![r.clone(), (hc * hidden).into()];
    let mat = push(g, Op::Matmul, vec![down, w_up], hd.clone(), DType::F32);
    let sig = push(
        g,
        Op::Row(Row(vec![Stage::Act(Act::Sigmoid)])),
        vec![mat],
        hd.clone(),
        DType::F32,
    );
    let mul = push(
        g,
        Op::Row(Row(vec![Stage::Mul])),
        vec![hn, sig],
        hd,
        DType::F32,
    );
    let rsh_dims = vec![r.clone(), hc.into(), hidden.into()];
    let rsh = push(
        g,
        Op::View(View::Reshape(Shape(rsh_dims.clone()))),
        vec![mul],
        rsh_dims,
        DType::F32,
    );
    push(
        g,
        Op::Mean(1),
        vec![rsh],
        vec![r, hidden.into()],
        DType::F32,
    )
}

fn finish(mut g: Graph, ins: Vec<(Vec<DimExpr>, DType)>, outs: &[NodeId]) -> Graph {
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs: ins
            .into_iter()
            .map(|(d, dt)| Port {
                role: Role::Tokens,
                ty: TensorType::new(d, dt),
            })
            .collect(),
        outputs: outs
            .iter()
            .map(|&node| Output {
                role: Role::Logits,
                node,
            })
            .collect(),
    });
    g
}

fn push_input(g: &mut Graph, port: u32, dims: &[DimExpr], dt: DType) -> NodeId {
    push(g, Op::Input { entry: 0, port }, vec![], dims.to_vec(), dt)
}

fn hc_up_mix_graph(hidden: u64, rank: u64, dt_down: DType, dt_hn: DType, dt_w: DType) -> Graph {
    let r = DimExpr::from(Rows);
    let mut g = Graph::new(vec![Dim::bounded(Rows, 2048)]);
    let dd = vec![r.clone(), rank.into()];
    let hd = vec![r.clone(), (4 * hidden).into()];
    let down = push_input(&mut g, 0, &dd, dt_down);
    let hn = push_input(&mut g, 1, &hd, dt_hn);
    let w_up = push_weight(&mut g, vec![(4 * hidden).into(), rank.into()], dt_w);
    let out = push_up_mix(&mut g, down, hn, w_up, r, hidden);
    finish(g, vec![(dd, dt_down), (hd, dt_hn)], &[out])
}

fn push_down_inj(
    g: &mut Graph,
    hn: NodeId,
    w_dn: NodeId,
    w_inj: NodeId,
    dd: Vec<DimExpr>,
    id: Vec<DimExpr>,
) -> (NodeId, NodeId) {
    let row = |g: &mut Graph, st: Stage, arg: NodeId, d: &Vec<DimExpr>| {
        push(g, Op::Row(Row(vec![st])), vec![arg], d.clone(), DType::F32)
    };
    let dn_mm = push(g, Op::Matmul, vec![hn, w_dn], dd.clone(), DType::F32);
    let dn_sc = row(g, Stage::Scale(0.25), dn_mm, &dd);
    let down = row(g, Stage::Act(Act::Silu), dn_sc, &dd);
    let inj_mm = push(g, Op::Matmul, vec![hn, w_inj], id.clone(), DType::F32);
    let inj_sc = row(g, Stage::Scale(0.25), inj_mm, &id);
    let inj_sig = row(g, Stage::Act(Act::Sigmoid), inj_sc, &id);
    let inj = row(g, Stage::Scale(2.0), inj_sig, &id);
    (down, inj)
}

fn hc_pre_graph(hidden: u64, rank: u64, dt_hn: DType, dt_w: DType) -> Graph {
    let w_cols: DimExpr = (4 * hidden).into();
    let r = DimExpr::from(Rows);
    let mut g = Graph::new(vec![Dim::bounded(Rows, 2048)]);
    let hd = vec![r.clone(), w_cols.clone()];
    let hn = push_input(&mut g, 0, &hd, dt_hn);
    let w_dn = push_weight(&mut g, vec![rank.into(), w_cols.clone()], dt_w);
    let w_inj = push_weight(&mut g, vec![4u64.into(), w_cols.clone()], dt_w);
    let w_up = push_weight(&mut g, vec![w_cols, rank.into()], dt_w);
    let (down, inj) = push_down_inj(
        &mut g,
        hn,
        w_dn,
        w_inj,
        vec![r.clone(), rank.into()],
        vec![r.clone(), 4u64.into()],
    );
    let mixed = push_up_mix(&mut g, down, hn, w_up, r, hidden);
    finish(g, vec![(hd, dt_hn)], &[mixed, inj])
}

fn to_f32(t: &Tensor) -> Vec<f32> {
    t.view().to_f32().unwrap()
}

fn make_tensor(shape: Vec<usize>, dt: DType, rng: &mut Noise, scale: f32) -> Tensor {
    let vals: Vec<f32> = (0..shape.iter().product())
        .map(|_| rng.draw() * scale)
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

fn gb10_platform() -> Platform {
    Platform {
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
    }
}

fn with_matmul_exact(mut g: Graph, which: usize) -> Graph {
    let mm_idx = g
        .nodes
        .iter()
        .enumerate()
        .filter(|(_, n)| n.op == Op::Matmul)
        .nth(which)
        .expect("missing Matmul")
        .0;
    let id = NodeId(mm_idx as u32);
    g.regions.push(Region {
        kind: Composite::Layer,
        start: id,
        end: NodeId(id.0 + 1),
        inputs: g.nodes[mm_idx].args.clone(),
        outputs: vec![id],
    });
    g
}

fn export_matmuls(mut g: Graph) -> Graph {
    let mats: Vec<NodeId> = g
        .nodes
        .iter()
        .enumerate()
        .filter_map(|(i, n)| (n.op == Op::Matmul).then_some(NodeId(i as u32)))
        .collect();
    for node in mats {
        g.entries[0].outputs.push(Output {
            role: Role::Logits,
            node,
        });
    }
    g
}

fn hc_down_inject_graph(k: u64, n_dn: u64, n_inj: u64, dt_hn: DType, dt_w: DType) -> Graph {
    let r = DimExpr::from(Rows);
    let mut g = Graph::new(vec![Dim::bounded(Rows, 2048)]);
    let (hd, dd, id) = (
        vec![r.clone(), k.into()],
        vec![r.clone(), n_dn.into()],
        vec![r.clone(), n_inj.into()],
    );
    let hn = push(
        &mut g,
        Op::Input { entry: 0, port: 0 },
        vec![],
        hd.clone(),
        dt_hn,
    );
    let w_dn = push_weight(&mut g, vec![n_dn.into(), k.into()], dt_w);
    let w_inj = push_weight(&mut g, vec![n_inj.into(), k.into()], dt_w);
    let (down, inj) = push_down_inj(&mut g, hn, w_dn, w_inj, dd.clone(), id);
    let down_out = push(
        &mut g,
        Op::Row(Row(vec![Stage::Scale(1.0)])),
        vec![down],
        dd,
        DType::F32,
    );
    finish(g, vec![(hd, dt_hn)], &[down_out, inj])
}

#[test]
fn hc_mix_select() {
    let src = tessera_lower::module::MODULES
        .iter()
        .find(|m| m.file == "hc_mix.cu")
        .expect("hc_mix.cu registered")
        .text();
    for sym in [
        "cuda_hc_down_inject_f32",
        "cuda_hc_down_inject_bf16",
        "cuda_hc_up_mix_f32",
        "cuda_hc_up_mix_bf16",
        "cuda_hc_up_mix_dec_f32_m1",
        "cuda_hc_up_mix_dec_f32_m8",
        "cuda_hc_up_mix_dec_bf16_m1",
        "cuda_hc_up_mix_dec_bf16_m8",
        "cuda_hc_up_mix_dec_bf16_m16",
        "cuda_hc_up_mix_mx8_f32",
        "cuda_hc_up_mix_mx8_bf16",
        "cuda_hc_up_mix_mx8_dec_f32_m1",
        "cuda_hc_up_mix_mx8_dec_f32_m8",
        "cuda_hc_up_mix_mx8_dec_bf16_m1",
        "cuda_hc_up_mix_mx8_dec_bf16_m8",
        "cuda_hc_up_mix_mx8_dec_bf16_m16",
    ] {
        assert!(src.contains(sym), "missing {sym}");
    }
    let s = Settings::default();
    let dev_exact = Device::guess(&s)
        .on(gb10_platform())
        .pinned(Pins::all(BF16_FORM));
    let dev_bf16 = dev_exact.clone().with_compute(Compute::Bf16);

    let g_up_f32 = hc_up_mix_graph(2560, 320, DType::F32, DType::F32, DType::Bf16);
    let g_pre_f32 = hc_pre_graph(2560, 320, DType::F32, DType::Bf16);

    // Compute::Exact rejects F32 activations with BF16 weights.
    let p_up_ex = lower(&g_up_f32, 0, &[(Rows, 2048)], &dev_exact).unwrap();
    assert!(!p_up_ex.steps.iter().any(|st| st.rule == "cuda_hc_up_mix"));
    let p_pre_ex = lower(&g_pre_f32, 0, &[(Rows, 2048)], &dev_exact).unwrap();
    assert!(
        !p_pre_ex
            .steps
            .iter()
            .any(|st| st.rule == "cuda_hc_down_inject" || st.rule == "cuda_hc_up_mix")
    );

    // Compute::Exact allows BF16 activations with BF16 weights.
    let g_up_bf = hc_up_mix_graph(2560, 320, DType::Bf16, DType::Bf16, DType::Bf16);
    let p_up_bf = lower(&g_up_bf, 0, &[(Rows, 2048)], &dev_exact).unwrap();
    assert_eq!(
        p_up_bf.steps.iter().map(|st| st.rule).collect::<Vec<_>>(),
        vec!["cuda_hc_up_mix"]
    );
    let mut bf_pins = Pins::all(BF16_FORM);
    bf_pins.activations = BF16_FORM;
    let dev_exact_bf = Device::guess(&s).on(gb10_platform()).pinned(bf_pins);
    let g_pre_bf = hc_pre_graph(2560, 320, DType::Bf16, DType::Bf16);
    let p_pre_bf = lower(&g_pre_bf, 0, &[(Rows, 2048)], &dev_exact_bf).unwrap();
    assert_eq!(
        p_pre_bf.steps.iter().map(|st| st.rule).collect::<Vec<_>>(),
        vec!["cuda_hc_down_inject", "cuda_hc_up_mix"]
    );

    // Compute::Bf16 selects both rules on F32 activations.
    let plan_up = lower(&g_up_f32, 0, &[(Rows, 2048)], &dev_bf16).unwrap();
    assert_eq!(
        plan_up.steps.iter().map(|st| st.rule).collect::<Vec<_>>(),
        vec!["cuda_hc_up_mix"]
    );
    let plan_pre = lower(&g_pre_f32, 0, &[(Rows, 2048)], &dev_bf16).unwrap();
    assert_eq!(
        plan_pre.steps.iter().map(|st| st.rule).collect::<Vec<_>>(),
        vec!["cuda_hc_down_inject", "cuda_hc_up_mix"]
    );

    // Decode rows 1..=31 select exact or TC path.
    for rows in [1u64, 2, 4, 6, 8, 12, 16, 24, 31] {
        for (tag, graph, dev) in [
            ("f32/bf16", &g_up_f32, &dev_bf16),
            ("bf16/exact", &g_up_bf, &dev_exact_bf),
            ("bf16/bf16", &g_up_bf, &dev_bf16),
        ] {
            let plan = lower(graph, 0, &[(Rows, rows)], dev).unwrap();
            assert_eq!(
                plan.steps.iter().map(|st| st.rule).collect::<Vec<_>>(),
                vec!["cuda_hc_up_mix"],
                "rows={rows} {tag}"
            );
        }
        let p_ex = lower(&g_up_f32, 0, &[(Rows, rows)], &dev_exact).unwrap();
        let picked_hc = p_ex.steps.iter().any(|st| st.rule == "cuda_hc_up_mix");
        assert_eq!(picked_hc, rows <= 8, "rows={rows} f32/exact");
    }

    // Pre-Ampere sm_75 declines cuda_hc_up_mix across decode and prefill.
    let sm75 = Platform::new(Asked {
        backend: "cuda",
        arch: "sm_75".into(),
        name: "NVIDIA T4".into(),
        driver: String::new(),
        limits: Limits {
            lanes: 32,
            group_bytes: 48 * 1024,
            ..Limits::assumed()
        },
        units: 40,
        bandwidth: 320e9,
        integrated: false,
        memory: 16 << 30,
    });
    assert!(sm75.bf16_tile().is_none());
    let dev_sm75 = Device::guess(&s)
        .on(sm75)
        .pinned(Pins::all(BF16_FORM))
        .with_compute(Compute::Bf16);
    for rows in [1u64, 2, 4, 8, 12, 16, 24, 31, 32] {
        for (tag, graph) in [("f32", &g_up_f32), ("bf16", &g_up_bf)] {
            let plan = lower(graph, 0, &[(Rows, rows)], &dev_sm75).unwrap();
            assert!(
                !plan.steps.iter().any(|st| st.rule == "cuda_hc_up_mix"),
                "sm_75 must decline cuda_hc_up_mix for rows={rows} {tag}"
            );
        }
    }

    // Per-node Compute::Exact override rejects each matmul.
    let scoped_recipe = Recipe {
        pins: Pins::all(BF16_FORM),
        compute: Compute::Bf16,
        scoped: vec![Scoped {
            at: "layer.0".into(),
            compute: Some(Compute::Exact),
            ..Scoped::default()
        }],
        ..Recipe::default()
    };
    let dev_scoped = Device::guess(&s).on(gb10_platform()).with(&scoped_recipe);
    for (which, banned) in [
        (0usize, "cuda_hc_down_inject"),
        (1, "cuda_hc_down_inject"),
        (2, "cuda_hc_up_mix"),
    ] {
        let gs = with_matmul_exact(g_pre_f32.clone(), which);
        let ps = lower(&gs, 0, &[(Rows, 2048)], &dev_scoped).unwrap();
        assert!(
            !ps.steps.iter().any(|st| st.rule == banned),
            "per-node Exact on matmul[{which}] must reject {banned}"
        );
    }
}

fn cuda_dev(
    settings: &Settings,
    platform: &Platform,
    bf16_act: bool,
    bf16_out: bool,
    compute: Compute,
) -> Device {
    let mut pins = Pins::all(BF16_FORM);
    if bf16_act {
        pins.activations = BF16_FORM;
    }
    if bf16_out {
        pins.outputs = BF16_FORM;
    }
    Device::guess(settings)
        .with_compute(compute)
        .pinned(pins)
        .on(platform.clone())
}

#[test]
fn hc_mix_parity() {
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let probe = lower(
        &hc_up_mix_graph(64, 64, DType::F32, DType::F32, DType::Bf16),
        0,
        &[(Rows, 64)],
        &Device::guess(&settings)
            .with_compute(Compute::Bf16)
            .pinned(Pins::all(BF16_FORM)),
    )
    .unwrap();
    let no_dev = |s: String| s.contains("NO_DEVICE") || s.contains("unavailable");
    let platform = match open(probe, &settings) {
        Ok(exe) if exe.platform().bf16_tile().is_some() => exe.platform(),
        Ok(_) => return,
        Err(e) if no_dev(e.to_string()) => return,
        Err(e) => panic!("cuda probe failed: {e}"),
    };
    let mut rng = Noise(9191);

    for &(rows, hidden, rank, dt_down, dt_hn, bf16_out, compute) in &[
        (
            1usize,
            96usize,
            48usize,
            DType::F32,
            DType::F32,
            false,
            Compute::Exact,
        ),
        (1, 2560, 320, DType::Bf16, DType::Bf16, true, Compute::Exact),
        (1, 128, 640, DType::Bf16, DType::Bf16, true, Compute::Exact),
        (1, 128, 640, DType::F32, DType::F32, false, Compute::Exact),
        (6, 2560, 320, DType::Bf16, DType::Bf16, true, Compute::Exact),
        (8, 2560, 320, DType::F32, DType::F32, false, Compute::Exact),
        (8, 2560, 320, DType::Bf16, DType::F32, false, Compute::Exact),
        (16, 128, 320, DType::F32, DType::F32, true, Compute::Bf16),
        (
            16,
            2560,
            320,
            DType::Bf16,
            DType::Bf16,
            true,
            Compute::Exact,
        ),
        (31, 96, 48, DType::F32, DType::Bf16, false, Compute::Bf16),
        (31, 128, 320, DType::Bf16, DType::Bf16, true, Compute::Exact),
        (
            33usize,
            96usize,
            48usize,
            DType::F32,
            DType::F32,
            false,
            Compute::Bf16,
        ),
        (130, 128, 320, DType::F32, DType::F32, false, Compute::Bf16),
        (
            130,
            128,
            320,
            DType::Bf16,
            DType::F32,
            false,
            Compute::Exact,
        ),
        (
            130,
            128,
            320,
            DType::Bf16,
            DType::Bf16,
            true,
            Compute::Exact,
        ),
    ] {
        let g = hc_up_mix_graph(hidden as u64, rank as u64, dt_down, dt_hn, DType::Bf16);
        let g_par = export_matmuls(g.clone());
        let g_ref = hc_up_mix_graph(
            hidden as u64,
            rank as u64,
            DType::F32,
            DType::F32,
            DType::F32,
        );
        let dev = cuda_dev(&settings, &platform, false, bf16_out, compute);
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        assert_eq!(
            (plan.steps.len(), plan.steps[0].rule),
            (1, "cuda_hc_up_mix")
        );
        let par_plan = lower(&g_par, 0, &[(Rows, rows as u64)], &dev).unwrap();
        assert!(!par_plan.steps.iter().any(|st| st.rule == "cuda_hc_up_mix"));

        let down_in = make_tensor(vec![rows, rank], dt_down, &mut rng, 0.25);
        let hn_in = make_tensor(vec![rows, 4 * hidden], dt_hn, &mut rng, 0.5);
        let w_up = make_tensor(vec![4 * hidden, rank], DType::Bf16, &mut rng, 0.2);

        let want = run(
            &g_ref,
            &[Tensor::f32(vec![4 * hidden, rank], to_f32(&w_up))],
            0,
            &[
                Tensor::f32(vec![rows, rank], to_f32(&down_in)),
                Tensor::f32(vec![rows, 4 * hidden], to_f32(&hn_in)),
            ],
        )
        .unwrap();

        let mut runner = open(plan, &settings).unwrap();
        runner.load(0, w_up.view()).unwrap();
        let got = runner
            .run(&[down_in.view(), hn_in.view()])
            .unwrap()
            .remove(0);

        let mut par_runner = open(par_plan, &settings).unwrap();
        par_runner.load(0, w_up.view()).unwrap();
        let got_par = par_runner
            .run(&[down_in.view(), hn_in.view()])
            .unwrap()
            .remove(0);

        let (gv, pv, wv) = (to_f32(&got), to_f32(&got_par), want[0].floats().unwrap());
        let (d_fp, c_fp) = (max_abs_diff(&gv, wv), cosine_f32(&gv, wv));
        let (d_par, c_par) = (max_abs_diff(&gv, &pv), cosine_f32(&gv, &pv));
        eprintln!(
            "hc_up_mix_parity rows={rows} hidden={hidden} rank={rank} dt_down={dt_down:?} dt_hn={dt_hn:?} bf16_out={bf16_out}: vs_parent(max_abs={d_par:.6e}, cos={c_par:.7}) vs_fp32(max_abs={d_fp:.6e}, cos={c_fp:.7})"
        );
        assert!(d_fp <= 2e-2 && c_fp >= 0.9999 && d_par <= 2e-2 && c_par >= 0.9999);
    }

    for &(rows, hidden, rank, dt_hn, bf16_store, compute) in &[
        (33usize, 96usize, 48usize, DType::F32, false, Compute::Bf16),
        (130, 128, 320, DType::F32, false, Compute::Bf16),
        (130, 128, 320, DType::Bf16, false, Compute::Bf16),
        (130, 128, 320, DType::Bf16, true, Compute::Exact),
    ] {
        let g = hc_pre_graph(hidden as u64, rank as u64, dt_hn, DType::Bf16);
        let g_par = export_matmuls(g.clone());
        let g_ref = hc_pre_graph(hidden as u64, rank as u64, DType::F32, DType::F32);
        let dev = cuda_dev(&settings, &platform, bf16_store, bf16_store, compute);
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        assert_eq!(
            plan.steps.iter().map(|st| st.rule).collect::<Vec<_>>(),
            vec!["cuda_hc_down_inject", "cuda_hc_up_mix"]
        );
        let par_plan = lower(&g_par, 0, &[(Rows, rows as u64)], &dev).unwrap();
        assert!(
            !par_plan
                .steps
                .iter()
                .any(|st| st.rule == "cuda_hc_down_inject" || st.rule == "cuda_hc_up_mix")
        );

        let k = 4 * hidden;
        let hn_in = make_tensor(vec![rows, k], dt_hn, &mut rng, 0.4);
        let w_dn = make_tensor(vec![rank, k], DType::Bf16, &mut rng, 0.15);
        let w_inj = make_tensor(vec![4, k], DType::Bf16, &mut rng, 0.15);
        let w_up = make_tensor(vec![k, rank], DType::Bf16, &mut rng, 0.15);

        let want = run(
            &g_ref,
            &[
                Tensor::f32(vec![rank, k], to_f32(&w_dn)),
                Tensor::f32(vec![4, k], to_f32(&w_inj)),
                Tensor::f32(vec![k, rank], to_f32(&w_up)),
            ],
            0,
            &[Tensor::f32(vec![rows, k], to_f32(&hn_in))],
        )
        .unwrap();

        let mut runner = open(plan, &settings).unwrap();
        for (i, w) in [&w_dn, &w_inj, &w_up].into_iter().enumerate() {
            runner.load(i as u32, w.view()).unwrap();
        }
        let got = runner.run(&[hn_in.view()]).unwrap();

        let mut par_runner = open(par_plan, &settings).unwrap();
        for (i, w) in [&w_dn, &w_inj, &w_up].into_iter().enumerate() {
            par_runner.load(i as u32, w.view()).unwrap();
        }
        let got_par = par_runner.run(&[hn_in.view()]).unwrap();

        for (oi, name) in [(0usize, "mixed"), (1, "inj")] {
            let (gv, pv, wv) = (
                to_f32(&got[oi]),
                to_f32(&got_par[oi]),
                want[oi].floats().unwrap(),
            );
            let (d_fp, c_fp) = (max_abs_diff(&gv, wv), cosine_f32(&gv, wv));
            let (d_par, c_par) = (max_abs_diff(&gv, &pv), cosine_f32(&gv, &pv));
            eprintln!(
                "hc_pre_parity {name} rows={rows} hidden={hidden} rank={rank} dt_hn={dt_hn:?} bf16_store={bf16_store}: vs_parent(max_abs={d_par:.6e}, cos={c_par:.7}) vs_fp32(max_abs={d_fp:.6e}, cos={c_fp:.7})"
            );
            assert!(d_fp <= 2.5e-2 && c_fp >= 0.9995 && d_par <= 2.5e-2 && c_par >= 0.9995);
        }
    }

    // Odd/tail column dimensions for cuda_hc_down_inject (rows=33, k=384, n_dn=37, n_inj=3).
    for &(dt_hn, bf16_store, compute) in &[
        (DType::F32, false, Compute::Bf16),
        (DType::Bf16, true, Compute::Exact),
    ] {
        let (rows, k, n_dn, n_inj) = (33usize, 384usize, 37usize, 3usize);
        let g = hc_down_inject_graph(k as u64, n_dn as u64, n_inj as u64, dt_hn, DType::Bf16);
        let g_par = export_matmuls(g.clone());
        let g_ref =
            hc_down_inject_graph(k as u64, n_dn as u64, n_inj as u64, DType::F32, DType::F32);
        let dev = cuda_dev(&settings, &platform, bf16_store, bf16_store, compute);
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        assert!(plan.steps.iter().any(|st| st.rule == "cuda_hc_down_inject"));
        let par_plan = lower(&g_par, 0, &[(Rows, rows as u64)], &dev).unwrap();
        assert!(
            !par_plan
                .steps
                .iter()
                .any(|st| st.rule == "cuda_hc_down_inject")
        );

        let hn_in = make_tensor(vec![rows, k], dt_hn, &mut rng, 0.4);
        let w_dn = make_tensor(vec![n_dn, k], DType::Bf16, &mut rng, 0.15);
        let w_inj = make_tensor(vec![n_inj, k], DType::Bf16, &mut rng, 0.15);
        let want = run(
            &g_ref,
            &[
                Tensor::f32(vec![n_dn, k], to_f32(&w_dn)),
                Tensor::f32(vec![n_inj, k], to_f32(&w_inj)),
            ],
            0,
            &[Tensor::f32(vec![rows, k], to_f32(&hn_in))],
        )
        .unwrap();

        let mut runner = open(plan, &settings).unwrap();
        runner.load(0, w_dn.view()).unwrap();
        runner.load(1, w_inj.view()).unwrap();
        let got = runner.run(&[hn_in.view()]).unwrap();

        let mut par_runner = open(par_plan, &settings).unwrap();
        par_runner.load(0, w_dn.view()).unwrap();
        par_runner.load(1, w_inj.view()).unwrap();
        let got_par = par_runner.run(&[hn_in.view()]).unwrap();

        for (oi, name) in [(0usize, "down"), (1, "inj")] {
            let (gv, pv, wv) = (
                to_f32(&got[oi]),
                to_f32(&got_par[oi]),
                want[oi].floats().unwrap(),
            );
            let (d_fp, c_fp) = (max_abs_diff(&gv, wv), cosine_f32(&gv, wv));
            let (d_par, c_par) = (max_abs_diff(&gv, &pv), cosine_f32(&gv, &pv));
            eprintln!(
                "hc_di_tail_parity {name} rows={rows} k={k} n_dn={n_dn} n_inj={n_inj} dt_hn={dt_hn:?} bf16_store={bf16_store}: vs_parent(max_abs={d_par:.6e}, cos={c_par:.7}) vs_fp32(max_abs={d_fp:.6e}, cos={c_fp:.7})"
            );
            assert!(d_fp <= 2.5e-2 && c_fp >= 0.9995 && d_par <= 2.5e-2 && c_par >= 0.9995);
        }
    }
}

#[test]
fn hc_up_mx8_select() {
    let mxfp8 = named("mxfp8").expect("mxfp8 form registered");
    let s = Settings::default();
    let dev_exact = Device::guess(&s)
        .on(gb10_platform())
        .pinned(Pins::all(mxfp8));
    let dev_bf16 = dev_exact.clone().with_compute(Compute::Bf16);
    let mut pins_bf = Pins::all(mxfp8);
    pins_bf.activations = BF16_FORM;
    pins_bf.outputs = BF16_FORM;
    let dev_exact_bf = Device::guess(&s).on(gb10_platform()).pinned(pins_bf);

    let g_f32 = hc_up_mix_graph(2048, 256, DType::F32, DType::F32, DType::F32);
    let g_bf = hc_up_mix_graph(2048, 256, DType::Bf16, DType::Bf16, DType::F32);
    for rows in [1u64, 4, 8, 16, 31, 32, 130, 2048] {
        for (graph, dev) in [
            (&g_f32, &dev_exact),
            (&g_f32, &dev_bf16),
            (&g_bf, &dev_exact_bf),
        ] {
            let plan = lower(graph, 0, &[(Rows, rows)], dev).unwrap();
            assert_eq!(plan.steps.len(), 1);
            assert_eq!(plan.steps[0].rule, "cuda_hc_up_mix");
            assert!(
                plan.steps[0]
                    .kernel
                    .entry()
                    .starts_with("cuda_hc_up_mix_mx8_")
            );
        }
    }
    let g_odd = hc_up_mix_graph(96, 48, DType::Bf16, DType::Bf16, DType::F32);
    for rows in [1u64, 8, 64] {
        assert!(lower(&g_odd, 0, &[(Rows, rows)], &dev_exact_bf).is_err());
    }
}

#[test]
fn hc_up_mx8_parity() {
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let mxfp8 = named("mxfp8").expect("mxfp8 form registered");
    let probe = lower(
        &hc_up_mix_graph(64, 64, DType::F32, DType::F32, DType::Bf16),
        0,
        &[(Rows, 64)],
        &Device::guess(&settings)
            .with_compute(Compute::Bf16)
            .pinned(Pins::all(BF16_FORM)),
    )
    .unwrap();
    let Ok(exe) = open(probe, &settings) else {
        return;
    };
    if exe.platform().bf16_tile().is_none() {
        return;
    }
    let platform = exe.platform();
    let mut rng = Noise(9198);
    struct Mx8Case {
        rows: usize,
        hidden: usize,
        rank: usize,
        dt_down: DType,
        dt_hn: DType,
        bf16_out: bool,
        compute: Compute,
    }
    let mk = |rows, hidden, rank, dt_down, dt_hn, bf16_out, compute| Mx8Case {
        rows,
        hidden,
        rank,
        dt_down,
        dt_hn,
        bf16_out,
        compute,
    };
    let cases = [
        mk(1, 2048, 256, DType::F32, DType::F32, false, Compute::Exact),
        mk(1, 2048, 256, DType::Bf16, DType::Bf16, true, Compute::Exact),
        mk(4, 2048, 256, DType::F32, DType::F32, false, Compute::Exact),
        mk(8, 2048, 256, DType::F32, DType::F32, false, Compute::Exact),
        mk(8, 2048, 256, DType::Bf16, DType::Bf16, true, Compute::Exact),
        mk(16, 128, 256, DType::F32, DType::F32, true, Compute::Bf16),
        mk(
            16,
            2048,
            256,
            DType::Bf16,
            DType::Bf16,
            true,
            Compute::Exact,
        ),
        mk(31, 96, 64, DType::F32, DType::Bf16, false, Compute::Bf16),
        mk(31, 128, 256, DType::Bf16, DType::Bf16, true, Compute::Exact),
        mk(33, 96, 64, DType::F32, DType::F32, false, Compute::Bf16),
        mk(130, 128, 256, DType::F32, DType::F32, false, Compute::Bf16),
        mk(
            130,
            128,
            256,
            DType::Bf16,
            DType::F32,
            false,
            Compute::Exact,
        ),
        mk(
            130,
            2048,
            256,
            DType::Bf16,
            DType::Bf16,
            true,
            Compute::Exact,
        ),
    ];
    for c in cases {
        let (rows, hidden, rank, dt_down, dt_hn, bf16_out, compute) = (
            c.rows, c.hidden, c.rank, c.dt_down, c.dt_hn, c.bf16_out, c.compute,
        );
        let g = hc_up_mix_graph(hidden as u64, rank as u64, dt_down, dt_hn, DType::F32);
        let mut pins = Pins::all(mxfp8);
        if bf16_out {
            pins.outputs = BF16_FORM;
        }
        let dev = Device::guess(&settings)
            .with_compute(compute)
            .pinned(pins)
            .on(platform.clone());
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        assert!(
            plan.steps[0]
                .kernel
                .entry()
                .starts_with("cuda_hc_up_mix_mx8_")
        );

        let down_in = make_tensor(vec![rows, rank], dt_down, &mut rng, 0.25);
        let hn_in = make_tensor(vec![rows, 4 * hidden], dt_hn, &mut rng, 0.5);
        let w_vals: Vec<f32> = (0..4 * hidden * rank).map(|_| rng.draw() * 0.2).collect();
        let w_raw = mxfp8.pack(&w_vals);
        let w_ref = Tensor::f32(vec![4 * hidden, rank], mxfp8.unpack_all(&w_raw));

        let g_ref = hc_up_mix_graph(
            hidden as u64,
            rank as u64,
            DType::F32,
            DType::F32,
            DType::F32,
        );
        let want = run(
            &g_ref,
            &[w_ref],
            0,
            &[
                Tensor::f32(vec![rows, rank], to_f32(&down_in)),
                Tensor::f32(vec![rows, 4 * hidden], to_f32(&hn_in)),
            ],
        )
        .unwrap();
        let mut rt = open(plan, &settings).unwrap();
        rt.load_weight(0, &LowerWeight::Packed(mxfp8, w_raw))
            .unwrap();
        let got = rt
            .run(&[down_in.view(), hn_in.view()])
            .unwrap()
            .pop()
            .unwrap();
        let (d_fp, c_fp) = (
            max_abs_diff(&to_f32(&got), want[0].floats().unwrap()),
            cosine_f32(&to_f32(&got), want[0].floats().unwrap()),
        );
        assert!(
            d_fp <= 2.5e-2 && c_fp >= 0.9995,
            "rows={rows} max_abs={d_fp:.6e} cos={c_fp:.7}"
        );
    }
}
