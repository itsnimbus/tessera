//! Planner selection, graph elimination, and source tests for ReLU^2 MoE.

use tessera_cuda_rocm_trellis as _;
use tessera_device::{Backend, flatten_for};
use tessera_device_linear as _;
use tessera_graph::DimName::Rows;
use tessera_graph::{
    Act, DType, Dim, DimExpr, Entry, EntryKind, Graph, MoeShard, NodeId, Numerics, Op, Output,
    Parts, PathSeg, Port, Role, Row, Select, Shape as GShape, Stage, TensorType, View, shard_mode,
};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{BF16_FORM, named};
use tessera_lower::{
    Cluster, Compute, Device, Knobs, Limits, Pins, Plan, Platform, Source, ZoneKind, lower,
};
use tessera_testkit::Noise;
use tessera_testkit::graphs::push_node;

#[derive(Clone, Copy)]
struct R2Cfg {
    experts: u64,
    top_k: u64,
    hidden: u64,
    ffn: u64,
    signs_in: bool,
    signs_out: bool,
    with_tail: bool,
    extra_relu_reader: bool,
}

impl R2Cfg {
    const fn ergo() -> Self {
        Self {
            experts: 256,
            top_k: 8,
            hidden: 8192,
            ffn: 4096,
            signs_in: true,
            signs_out: true,
            with_tail: true,
            extra_relu_reader: false,
        }
    }

    const fn small() -> Self {
        Self {
            experts: 8,
            top_k: 2,
            hidden: 256,
            ffn: 256,
            signs_in: true,
            signs_out: true,
            with_tail: true,
            extra_relu_reader: false,
        }
    }
}

fn cuda_platform(arch: &str, name: &str, units: usize, bw: f64, mx8: bool) -> Platform {
    let mut lim = Limits::assumed();
    (lim.group_bytes, lim.dynamic_group_bytes) = (48 * 1024, 99 * 1024);
    let mut plat = Platform::host(lim);
    plat.backend = "cuda".into();
    plat.arch = arch.into();
    plat.name = name.into();
    (plat.units, plat.bandwidth) = (units, bw);
    plat.row.as_mut().unwrap().mxfp8_tile = mx8.then_some([16, 8, 32]);
    plat
}

fn gb10_platform() -> Platform {
    cuda_platform("sm_121", "NVIDIA GB10", 48, 273e9, true)
}

fn sm120_platform() -> Platform {
    cuda_platform("sm_120", "NVIDIA RTX 5090", 170, 1792e9, true)
}

fn sm89_platform() -> Platform {
    cuda_platform("sm_89", "NVIDIA sm_89", 128, 1008e9, false)
}

fn r2_device(
    plat: &Platform,
    up_form: &str,
    dn_form: &str,
    bf16_io: bool,
    compute: Compute,
    ranks: usize,
    rank: u32,
) -> Device {
    let mut pins = Pins::default()
        .pin("w", named(up_form).unwrap())
        .pin("w.down", named(dn_form).unwrap());
    if bf16_io {
        pins.activations = BF16_FORM;
        pins.outputs = BF16_FORM;
    }
    let mut dev = Device::default()
        .on(plat.clone())
        .with_compute(compute)
        .pinned(pins);
    if ranks > 1 {
        dev = dev
            .zoned(Cluster::mesh(ranks, ZoneKind::Gpu))
            .ranked((0..ranks as u32).collect())
            .as_rank(rank);
    }
    dev
}

fn add_weight(g: &mut Graph, path: &[&str], shape: Vec<DimExpr>) -> NodeId {
    let idx = g.weights.len() as u32;
    let ty = TensorType::new(shape, DType::F32);
    g.weights.push(tessera_graph::Weight {
        path: path.iter().map(|s| PathSeg::Field((*s).into())).collect(),
        ty: ty.clone(),
    });
    push_node(g, Op::Weight(idx), vec![], ty)
}

fn add_row(g: &mut Graph, stage: Stage, args: Vec<NodeId>, ty: TensorType) -> NodeId {
    push_node(g, Op::Row(Row(vec![stage])), args, ty)
}

fn ergo_moe_graph(c: R2Cfg) -> Graph {
    let (r, tk, h, f, ex) = (
        DimExpr::from(Rows),
        DimExpr::Const(c.top_k),
        DimExpr::Const(c.hidden),
        DimExpr::Const(c.ffn),
        DimExpr::Const(c.experts),
    );
    let x_ty = TensorType::new(vec![r.clone(), h.clone()], DType::F32);
    let ids_ty = TensorType::new(vec![r.clone(), tk.clone()], DType::U32);
    let ffn_ty = TensorType::new(vec![r.clone(), tk.clone(), f.clone()], DType::F32);
    let hid_ty = TensorType::new(vec![r.clone(), tk.clone(), h.clone()], DType::F32);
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
    let mut g = Graph::new(vec![Dim::bounded(Rows, 4096)]);
    let x_in = push_node(
        &mut g,
        Op::Input { entry: 0, port: 0 },
        vec![],
        x_ty.clone(),
    );
    let ids = push_node(&mut g, Op::Input { entry: 0, port: 1 }, vec![], ids_ty);
    let mut x = x_in;
    if c.signs_in {
        let sg = add_weight(&mut g, &["signs_in"], vec![h.clone()]);
        x = add_row(&mut g, Stage::Mul, vec![x, sg], x_ty);
    }
    let x_rsh = push_node(
        &mut g,
        Op::View(View::Reshape(GShape(vec![
            r.clone(),
            DimExpr::Const(1),
            h.clone(),
        ]))),
        vec![x],
        TensorType::new(vec![r.clone(), DimExpr::Const(1), h.clone()], DType::F32),
    );
    let x_exp = push_node(
        &mut g,
        Op::View(View::Expand {
            axis: 1,
            to: tk.clone(),
        }),
        vec![x_rsh],
        hid_ty.clone(),
    );

    let turn =
        |g: &mut Graph, src: NodeId, names: [&[&str]; 3], out_d: &DimExpr, in_d: &DimExpr| {
            let w = add_weight(g, names[0], vec![ex.clone(), out_d.clone(), in_d.clone()]);
            let su = add_weight(g, names[1], vec![ex.clone(), in_d.clone()]);
            let sv = add_weight(g, names[2], vec![ex.clone(), out_d.clone()]);
            let in_ty = TensorType::new(vec![r.clone(), tk.clone(), in_d.clone()], DType::F32);
            let out_ty = TensorType::new(vec![r.clone(), tk.clone(), out_d.clone()], DType::F32);
            let wp = push_node(
                g,
                Op::Select(Select::Gather),
                vec![w, ids],
                TensorType::new(
                    vec![r.clone(), tk.clone(), out_d.clone(), in_d.clone()],
                    DType::F32,
                ),
            );
            let sup = push_node(g, Op::Select(Select::Gather), vec![su, ids], in_ty.clone());
            let svp = push_node(g, Op::Select(Select::Gather), vec![sv, ids], out_ty.clone());
            let sc = add_row(g, Stage::Mul, vec![src, sup], in_ty.clone());
            let ht = add_row(g, Stage::Hadamard { block: 128 }, vec![sc], in_ty);
            let mm = push_node(g, Op::Matmul, vec![ht, wp], out_ty.clone());
            g.nodes[mm.0 as usize].numerics = Some(Numerics::default());
            let yh = add_row(g, Stage::Hadamard { block: 128 }, vec![mm], out_ty.clone());
            add_row(g, Stage::Mul, vec![yh, svp], out_ty)
        };

    let up_out = turn(&mut g, x_exp, [&["w"], &["su"], &["sv"]], &f, &h);
    let relu = add_row(&mut g, Stage::Act(Act::Relu), vec![up_out], ffn_ty.clone());
    let inner = add_row(&mut g, Stage::Mul, vec![relu, relu], ffn_ty);
    let mut cur = turn(
        &mut g,
        inner,
        [&["w", "down"], &["su", "down"], &["sv", "down"]],
        &h,
        &f,
    );

    if c.signs_out {
        let sg_out = add_weight(&mut g, &["signs_out"], vec![h.clone()]);
        cur = add_row(&mut g, Stage::Mul, vec![cur, sg_out], hid_ty.clone());
    }

    if c.with_tail {
        let en_w = add_weight(&mut g, &["expert_norm"], vec![ex, h.clone()]);
        let en = push_node(
            &mut g,
            Op::Select(Select::Gather),
            vec![en_w, ids],
            hid_ty.clone(),
        );
        let rms = add_row(&mut g, Stage::Rms { eps: 1e-6 }, vec![cur], hid_ty.clone());
        g.nodes[rms.0 as usize].numerics = Some(Numerics::default());
        let normed = add_row(&mut g, Stage::Mul, vec![rms, en], hid_ty);
        let gates_ty = TensorType::new(vec![r.clone(), tk], DType::F32);
        inputs.push(Port {
            role: Role::Logits,
            ty: gates_ty.clone(),
        });
        let gates = push_node(&mut g, Op::Input { entry: 0, port: 2 }, vec![], gates_ty);
        let out_ty = TensorType::new(vec![r, h], DType::F32);
        cur = push_node(&mut g, Op::Mix(1), vec![normed, gates], out_ty);
        g.nodes[cur.0 as usize].numerics = Some(Numerics::default());
    }

    let mut outputs = vec![Output {
        node: cur,
        role: Role::Logits,
    }];
    if c.extra_relu_reader {
        outputs.push(Output {
            node: relu,
            role: Role::Logits,
        });
    }
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs,
        outputs,
    });
    g
}

fn step_names(plan: &Plan) -> Vec<&'static str> {
    plan.steps.iter().map(|s| s.kernel.name()).collect()
}

fn assert_decode_selected(plan: &Plan, grouped: Option<bool>, label: &str) {
    let names = step_names(plan);
    assert!(
        names.contains(&"picked_trellis_r2_dec_up"),
        "{label}: missing r2_dec_up in {names:?}"
    );
    assert!(
        names.contains(&"picked_trellis_r2_dec_down"),
        "{label}: missing r2_dec_down in {names:?}"
    );
    if let Some(want) = grouped {
        assert_eq!(
            names.contains(&"picked_trellis_moe_group"),
            want,
            "{label}: grouped={want} mismatch in {names:?}"
        );
    }
    assert!(
        !names.iter().any(|n| n.starts_with("picked_trellis_mma")
            || n.starts_with("picked_trellis_pre")
            || *n == "picked_trellis_prep"),
        "{label}: unfused trellis step remained in {names:?}"
    );
}

fn assert_prefill_selected(plan: &Plan, mx8: bool, label: &str) {
    let names = step_names(plan);
    let prep = if mx8 {
        "picked_trellis_r2_pf_prep"
    } else {
        "picked_trellis_r2_pf_prep_f16"
    };
    assert!(
        names.contains(&"picked_trellis_moe_group"),
        "{label}: missing moe_group in {names:?}"
    );
    assert!(
        names.contains(&prep),
        "{label}: missing {prep} in {names:?}"
    );
    assert!(
        names.contains(&"picked_trellis_r2_pf_up"),
        "{label}: missing r2_pf_up in {names:?}"
    );
    assert!(
        names.contains(&"picked_trellis_r2_pf_down"),
        "{label}: missing r2_pf_down in {names:?}"
    );
    assert!(
        !names.iter().any(|n| n.starts_with("picked_trellis_mma")
            || n.starts_with("picked_trellis_pre")
            || *n == "picked_trellis_prep"),
        "{label}: unfused trellis step remained in {names:?}"
    );
}

fn strip_all_reduce(mut g: Graph) -> Graph {
    let ar_nodes: Vec<(NodeId, NodeId)> = g
        .nodes
        .iter()
        .enumerate()
        .filter_map(|(i, n)| match &n.op {
            Op::Row(r) if r.0 == [Stage::AllReduce] => Some((NodeId(i as u32), n.args[0])),
            _ => None,
        })
        .collect();
    assert!(!ar_nodes.is_empty(), "shard_mode should insert AllReduce");
    for (ar, src) in &ar_nodes {
        for n in &mut g.nodes {
            for a in &mut n.args {
                if *a == *ar {
                    *a = *src;
                }
            }
        }
        for o in &mut g.entries[0].outputs {
            if o.node == *ar {
                o.node = *src;
            }
        }
    }
    let mut keep = vec![true; g.nodes.len()];
    for (ar, _) in &ar_nodes {
        keep[ar.0 as usize] = false;
    }
    let mut remap = vec![NodeId(0); g.nodes.len()];
    let mut nodes = Vec::with_capacity(g.nodes.len());
    for (i, mut n) in g.nodes.into_iter().enumerate() {
        if !keep[i] {
            continue;
        }
        for a in &mut n.args {
            *a = remap[a.0 as usize];
        }
        remap[i] = NodeId(nodes.len() as u32);
        nodes.push(n);
    }
    for o in &mut g.entries[0].outputs {
        o.node = remap[o.node.0 as usize];
    }
    g.nodes = nodes;
    g
}

fn step_entry<'a>(plan: &'a Plan, name: &str) -> &'a str {
    let step = plan
        .steps
        .iter()
        .find(|s| s.kernel.name() == name)
        .unwrap_or_else(|| panic!("missing step {name}"));
    match step.kernel.source() {
        Source::Fixed { entry, .. } => entry,
        _ => panic!("unexpected non-Fixed source for {name}"),
    }
}

#[test]
fn r2_ergo_shards() {
    let base = ergo_moe_graph(R2Cfg::ergo());
    let tp = strip_all_reduce(
        shard_mode(&base, &Parts::even(4), &|_, _, _, _| true, MoeShard::Tp)
            .unwrap()
            .graph,
    );
    let ep = strip_all_reduce(
        shard_mode(&base, &Parts::even(4), &|_, _, _, _| true, MoeShard::Ep)
            .unwrap()
            .graph,
    );

    for (pname, plat) in [("gb10", gb10_platform()), ("sm120", sm120_platform())] {
        for (sname, g, rank) in [("tp-r0", &tp, 0u32), ("ep-r0", &ep, 0), ("ep-r1", &ep, 1)] {
            let dev = r2_device(
                &plat,
                "trellis_k2_mul1",
                "trellis_k2_mul1",
                true,
                Compute::Bf16,
                4,
                rank,
            );
            for (rows, grouped, want_dn) in [
                (1, false, "r2_dec_dn1_k2_mul1"),
                (4, true, "r2_dec_dn2_k2_mul1"),
                (8, true, "r2_dec_dn2_k2_mul1"),
            ] {
                let lbl = format!("{pname}/{sname}/rows={rows}");
                let plan = lower(g, 0, &[(Rows, rows)], &dev).unwrap();
                assert_decode_selected(&plan, Some(grouped), &lbl);
                assert_eq!(
                    step_entry(&plan, "picked_trellis_r2_dec_down"),
                    want_dn,
                    "{lbl}: wrong decode down entry"
                );
                let up_step = plan
                    .steps
                    .iter()
                    .find(|s| s.kernel.name() == "picked_trellis_r2_dec_up")
                    .unwrap();
                let want_sk = if rows == 1 {
                    if pname == "gb10" { 3 } else { 8 }
                } else {
                    1
                };
                assert_eq!(
                    up_step.kernel.sizes()[3],
                    want_sk,
                    "{lbl}: unexpected decode split_k"
                );
                let want_up = if rows >= 4 && sname != "tp-r0" {
                    "r2_dec_up2_k2_mul1"
                } else {
                    "r2_dec_up_k2_mul1"
                };
                assert_eq!(
                    step_entry(&plan, "picked_trellis_r2_dec_up"),
                    want_up,
                    "{lbl}: wrong decode up entry"
                );
                if rows == 4 {
                    let grp = plan
                        .steps
                        .iter()
                        .find(|s| s.kernel.name() == "picked_trellis_moe_group")
                        .unwrap();
                    assert_eq!(grp.kernel.sizes()[2], 4, "{lbl}: expected compact bm=4");
                }
            }
            for &rows in &[16u64, 64, 256, 512, 1024, 2048] {
                let lbl = format!("{pname}/{sname}/rows={rows}");
                let plan = lower(g, 0, &[(Rows, rows)], &dev).unwrap();
                assert_prefill_selected(&plan, true, &lbl);
                let expect_bm128 =
                    (sname == "tp-r0" && rows >= 1024) || (sname != "tp-r0" && rows >= 256);
                let (want_up, want_dn) = if expect_bm128 {
                    ("r2_pf16_up_k2_mul1", "r2_pf_dn2_k2_mul1")
                } else {
                    ("r2_pf_up_k2_mul1", "r2_pf_dn2_k2_mul1")
                };
                assert_eq!(
                    step_entry(&plan, "picked_trellis_r2_pf_up"),
                    want_up,
                    "{lbl}: wrong prefill up entry"
                );
                assert_eq!(
                    step_entry(&plan, "picked_trellis_r2_pf_down"),
                    want_dn,
                    "{lbl}: wrong prefill down entry"
                );
            }
            if pname == "gb10" {
                let exact = r2_device(
                    &plat,
                    "trellis_k2_mul1",
                    "trellis_k2_mul1",
                    true,
                    Compute::Exact,
                    4,
                    rank,
                );
                let plan = lower(g, 0, &[(Rows, 2048)], &exact).unwrap();
                assert_prefill_selected(&plan, false, &format!("{pname}/{sname}/exact/2048"));
                assert_eq!(
                    step_entry(&plan, "picked_trellis_r2_pf_up"),
                    "r2_pf_up_k2_mul1",
                    "{pname}/{sname}/exact/2048 should stay on BM=64"
                );
            }
        }
    }
}

#[test]
fn r2_step_fusion() {
    let g = ergo_moe_graph(R2Cfg {
        with_tail: false,
        ..R2Cfg::small()
    });
    let plat = gb10_platform();
    let dev = r2_device(
        &plat,
        "trellis_k2_mul1",
        "trellis_k2_mul1",
        true,
        Compute::Bf16,
        1,
        0,
    );

    let dec1 = lower(&g, 0, &[(Rows, 1)], &dev).unwrap();
    assert_eq!(
        step_names(&dec1),
        vec!["picked_trellis_r2_dec_up", "picked_trellis_r2_dec_down"],
        "C=1 decode should collapse entire graph to 2 steps"
    );

    let dec4 = lower(&g, 0, &[(Rows, 4)], &dev).unwrap();
    assert_eq!(
        step_names(&dec4),
        vec![
            "picked_trellis_moe_group",
            "picked_trellis_r2_dec_up",
            "picked_trellis_r2_dec_down",
        ],
        "C=4 grouped decode should collapse entire graph to 3 steps"
    );

    let pf = lower(&g, 0, &[(Rows, 64)], &dev).unwrap();
    assert_eq!(
        step_names(&pf),
        vec![
            "picked_trellis_moe_group",
            "picked_trellis_r2_pf_prep",
            "picked_trellis_r2_pf_up",
            "picked_trellis_r2_pf_down",
        ],
        "prefill should collapse entire graph to 4 steps"
    );
}

#[test]
fn r2_format_matrix() {
    let plats = [("gb10", gb10_platform()), ("sm89", sm89_platform())];
    let forms = [
        ("trellis_k2_mul1", "trellis_k2_mul1", true),
        ("trellis_k3_mul1", "trellis_k3_mul1", true),
        ("trellis_k4_mul1", "trellis_k4_mul1", true),
        ("trellis_k3_pmcgx", "trellis_k3_pmcgx", true),
        ("trellis_k4_pmcgx", "trellis_k4_pmcgx", true),
        ("trellis_k2_mul1", "trellis_k3_pmcgx", true),
        ("trellis_k1p5_pmcgx", "trellis_k1p5_pmcgx", false),
    ];
    for (signs_in, signs_out) in [(true, true), (true, false), (false, true), (false, false)] {
        let g = ergo_moe_graph(R2Cfg {
            signs_in,
            signs_out,
            ..R2Cfg::small()
        });
        for &(up_f, dn_f, mx8) in &forms {
            for bf16_io in [false, true] {
                for &(pname, ref plat) in &plats {
                    let dev = r2_device(plat, up_f, dn_f, bf16_io, Compute::Bf16, 1, 0);
                    let d1 = lower(&g, 0, &[(Rows, 1)], &dev).unwrap();
                    assert_decode_selected(
                        &d1,
                        Some(false),
                        &format!(
                            "{pname}/{up_f}/{dn_f}/bf16={bf16_io}/si={signs_in}/so={signs_out}/r1"
                        ),
                    );
                    let pf = lower(&g, 0, &[(Rows, 64)], &dev).unwrap();
                    assert_prefill_selected(
                        &pf,
                        mx8,
                        &format!(
                            "{pname}/{up_f}/{dn_f}/bf16={bf16_io}/si={signs_in}/so={signs_out}/r64"
                        ),
                    );
                }
            }
        }
    }
}

#[test]
fn r2_extra_reader() {
    let g = ergo_moe_graph(R2Cfg {
        extra_relu_reader: true,
        ..R2Cfg::small()
    });
    let dev = r2_device(
        &gb10_platform(),
        "trellis_k2_mul1",
        "trellis_k2_mul1",
        true,
        Compute::Bf16,
        1,
        0,
    );
    for rows in [1u64, 4, 64] {
        let plan = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
        let names = step_names(&plan);
        assert!(
            !names.iter().any(|n| n.starts_with("picked_trellis_r2_")),
            "extra reader on Relu(up) must block fusion at rows={rows}: {names:?}"
        );
    }
}

#[test]
fn knob_overrides_apply() {
    let g = ergo_moe_graph(R2Cfg::small());
    let plat = gb10_platform();
    let lower_knobs = |rows: u64, pairs: &[(&str, u64)]| {
        let mut knobs = Knobs::default();
        for &(k, v) in pairs {
            knobs.set(k, v).unwrap();
        }
        let mut dev = r2_device(
            &plat,
            "trellis_k2_mul1",
            "trellis_k2_mul1",
            true,
            Compute::Bf16,
            1,
            0,
        );
        dev.knobs = knobs;
        lower(&g, 0, &[(Rows, rows)], &dev).unwrap()
    };

    let dec = lower_knobs(
        2,
        &[
            ("picked_trellis_relu2_decode:group_min_rows", 2),
            ("picked_trellis_relu2_decode:dual_ob_min_rows", 2),
            ("picked_trellis_relu2_decode:up_split_k", 2),
        ],
    );
    assert_decode_selected(&dec, Some(true), "knob-decode");
    assert_eq!(
        step_entry(&dec, "picked_trellis_r2_dec_down"),
        "r2_dec_dn2_k2_mul1"
    );

    let dec_u2 = lower_knobs(
        2,
        &[
            ("picked_trellis_relu2_decode:group_min_rows", 2),
            ("picked_trellis_relu2_decode:dual_up", 1),
        ],
    );
    assert_decode_selected(&dec_u2, Some(true), "knob-decode-dual-up");
    assert_eq!(
        step_entry(&dec_u2, "picked_trellis_r2_dec_up"),
        "r2_dec_up2_k2_mul1"
    );

    let pf = lower_knobs(
        64,
        &[
            ("picked_trellis_relu2_prefill:dual_ob", 0),
            ("picked_trellis_relu2_prefill:up_min_blocks", 2),
        ],
    );
    assert_prefill_selected(&pf, true, "knob-prefill");
    assert_eq!(
        step_entry(&pf, "picked_trellis_r2_pf_down"),
        "r2_pf_dn1_k2_mul1"
    );

    let pf16 = lower_knobs(64, &[("picked_trellis_relu2_prefill:bm", 128)]);
    assert_prefill_selected(&pf16, true, "knob-prefill-bm128");
    assert_eq!(
        step_entry(&pf16, "picked_trellis_r2_pf_up"),
        "r2_pf16_up_k2_mul1"
    );
    assert_eq!(
        step_entry(&pf16, "picked_trellis_r2_pf_down"),
        "r2_pf_dn2_k2_mul1"
    );
    let pf16_dn = pf16
        .steps
        .iter()
        .find(|s| s.kernel.name() == "picked_trellis_r2_pf_down")
        .unwrap();
    let Source::Fixed { text: def_src, .. } = pf16_dn.kernel.source() else {
        panic!("expected fixed source");
    };
    assert!(
        !def_src
            .0
            .iter()
            .any(|s| s.contains("#define R2_PF_DN_SWIZZLE 8"))
    );

    let pf16_dn1 = lower_knobs(
        64,
        &[
            ("picked_trellis_relu2_prefill:bm", 128),
            ("picked_trellis_relu2_prefill:dual_ob", 0),
            ("picked_trellis_relu2_prefill:skip_zero", 1),
        ],
    );
    assert_eq!(
        step_entry(&pf16_dn1, "picked_trellis_r2_pf_down"),
        "r2_pf16_dn1_k2_mul1"
    );
    let dn1_step = pf16_dn1
        .steps
        .iter()
        .find(|s| s.kernel.name() == "picked_trellis_r2_pf_down")
        .unwrap();
    assert_ne!(pf16_dn.kernel.load_key(), dn1_step.kernel.load_key());

    let pf16_sw = lower_knobs(
        64,
        &[
            ("picked_trellis_relu2_prefill:bm", 128),
            ("picked_trellis_relu2_prefill:down_swizzle", 8),
        ],
    );
    let sw_dn = pf16_sw
        .steps
        .iter()
        .find(|s| s.kernel.name() == "picked_trellis_r2_pf_down")
        .unwrap();
    let Source::Fixed { text: sw_src, .. } = sw_dn.kernel.source() else {
        panic!("expected fixed source");
    };
    assert!(
        sw_src
            .0
            .iter()
            .any(|s| s.contains("#define R2_PF_DN_SWIZZLE 8"))
    );
    assert_ne!(pf16_dn.kernel.load_key(), sw_dn.kernel.load_key());

    let pf16_cs = lower_knobs(
        64,
        &[
            ("picked_trellis_relu2_prefill:bm", 128),
            ("picked_trellis_relu2_prefill:pre_cs", 1),
        ],
    );
    for step_name in ["picked_trellis_r2_pf_prep", "picked_trellis_r2_pf_up"] {
        let base_st = pf16
            .steps
            .iter()
            .find(|s| s.kernel.name() == step_name)
            .unwrap();
        let cs_st = pf16_cs
            .steps
            .iter()
            .find(|s| s.kernel.name() == step_name)
            .unwrap();
        let Source::Fixed { text: base_src, .. } = base_st.kernel.source() else {
            panic!("expected fixed source");
        };
        let Source::Fixed { text: cs_src, .. } = cs_st.kernel.source() else {
            panic!("expected fixed source");
        };
        assert!(
            !base_src
                .0
                .iter()
                .any(|s| s.contains("#define R2_PF_PRE_CS 1"))
        );
        assert!(
            cs_src
                .0
                .iter()
                .any(|s| s.contains("#define R2_PF_PRE_CS 1"))
        );
        assert_ne!(base_st.kernel.load_key(), cs_st.kernel.load_key());
    }
}

#[test]
fn r2_source_symbols() {
    let dec_raw = include_str!("../src/relu2/decode.cu");
    let pf_raw = include_str!("../src/relu2/prefill.cu");
    let dec_flat = flatten_for(Backend::Cuda, "moe_relu2.kernel", dec_raw);
    let pf_flat = flatten_for(Backend::Cuda, "moe_relu2_pf.kernel", pf_raw);
    for sym in [
        "r2_dec_up_k2_mul1",
        "r2_dec_up_k3_mul1",
        "r2_dec_up_k4_mul1",
        "r2_dec_up_k3_pmcgx",
        "r2_dec_up_k4_pmcgx",
        "r2_dec_up_gen",
        "r2_dec_up_k2_gen",
        "r2_dec_up2_k2_mul1",
        "r2_dec_up2_k3_mul1",
        "r2_dec_up2_k4_mul1",
        "r2_dec_up2_k3_pmcgx",
        "r2_dec_up2_k4_pmcgx",
        "r2_dec_up2_gen",
        "r2_dec_up2_k2_gen",
        "r2_dec_dn1_k2_mul1",
        "r2_dec_dn2_k2_mul1",
        "r2_dec_dn1_k2_gen",
        "r2_dec_dn2_k2_gen",
    ] {
        assert!(dec_flat.contains(sym), "missing decode symbol {sym}");
    }
    for sym in [
        "r2_pf_prep",
        "r2_pf_prep_f16",
        "r2_pf_up_k2_mul1",
        "r2_pf_up_k3_mul1",
        "r2_pf_up_k4_mul1",
        "r2_pf_up_k3_pmcgx",
        "r2_pf_up_k4_pmcgx",
        "r2_pf_up_gen",
        "r2_pf_up_k2",
        "r2_pf16_up_k2_mul1",
        "r2_pf16_up_k3_mul1",
        "r2_pf16_up_k4_mul1",
        "r2_pf16_up_k3_pmcgx",
        "r2_pf16_up_k4_pmcgx",
        "r2_pf16_up_gen",
        "r2_pf_dn1_k2_mul1",
        "r2_pf_dn2_k2_mul1",
        "r2_pf_dn1_k2",
        "r2_pf_dn2_k2",
        "r2_pf16_dn1_k2_mul1",
        "r2_pf16_dn1_k3_mul1",
        "r2_pf16_dn1_k4_mul1",
        "r2_pf16_dn1_k3_pmcgx",
        "r2_pf16_dn1_k4_pmcgx",
        "r2_pf16_dn1_gen",
    ] {
        assert!(pf_flat.contains(sym), "missing prefill symbol {sym}");
    }

    let g = ergo_moe_graph(R2Cfg {
        experts: 4,
        top_k: 2,
        hidden: 128,
        ffn: 128,
        signs_in: true,
        signs_out: true,
        with_tail: true,
        extra_relu_reader: false,
    });
    let mut rng = Noise(19);
    let weights: Vec<Tensor> = g
        .weights
        .iter()
        .map(|w| {
            let sh: Vec<usize> =
                w.ty.shape
                    .0
                    .iter()
                    .map(|d| match d {
                        DimExpr::Const(v) => *v as usize,
                        _ => panic!("unexpected symbolic weight dim"),
                    })
                    .collect();
            let n: usize = sh.iter().product();
            Tensor::f32(sh, (0..n).map(|_| rng.draw() * 0.2).collect())
        })
        .collect();
    let x = Tensor::f32(vec![2, 128], (0..256).map(|_| rng.draw() * 0.5).collect());
    let ids = Tensor::u32(vec![2, 2], vec![0, 2, 1, 3]);
    let gates = Tensor::f32(vec![2, 2], vec![0.6, 0.4, 0.3, 0.7]);
    let out = run(&g, &weights, 0, &[x, ids, gates]).unwrap();
    assert_eq!(out[0].shape, vec![2, 128]);
    assert!(out[0].floats().unwrap().iter().all(|v| v.is_finite()));
}
