//! Selection, knob, and CUDA parity tests for fused prefill MoE.

use tessera_cuda_rocm_trellis as _;
use tessera_device_linear as _;
use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::DimName::Rows;
use tessera_graph::{
    Act, Composite, DType, Dim, DimExpr, Graph, NodeId, Op, Order, PathSeg, Port, Region, Role,
    Row, Select, Stage, TensorType,
};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{BF16_FORM, named};
use tessera_lower::{
    Compute, Device, Knobs, Limits, Pins, Platform, Scoped, Settings, Source, Weight, lower,
};
use tessera_mem::trellis;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::{linear, picked_trellis, push_node};
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

#[derive(Clone, Copy)]
struct PfSpec {
    experts: usize,
    top_k: usize,
    hidden: usize,
    ffn: usize,
    out_dim: usize,
    signs_in: bool,
    signs_out: bool,
    softcap: Option<f32>,
    bf16_io: bool,
    bf16_w: bool,
    mix_axis: u32,
}

impl Default for PfSpec {
    fn default() -> Self {
        Self {
            experts: 8,
            top_k: 4,
            hidden: 256,
            ffn: 256,
            out_dim: 256,
            signs_in: true,
            signs_out: true,
            softcap: None,
            bf16_io: true,
            bf16_w: true,
            mix_axis: 1,
        }
    }
}

struct GpuCtx {
    settings: Settings,
    plat: Platform,
}

fn synth_device(fname: &str, bf16: bool, compute: Compute) -> (Platform, Device) {
    let mut lim = Limits::assumed();
    (lim.group_bytes, lim.dynamic_group_bytes) = (48 * 1024, 99 * 1024);
    let mut plat = Platform::host(lim);
    plat.backend = "cuda".into();
    plat.arch = "sm_120".into();
    plat.name = "NVIDIA RTX 5090".into();
    (plat.units, plat.bandwidth) = (170, 1792e9);
    plat.row.as_mut().unwrap().mxfp8_tile = Some([16, 8, 32]);
    let dev = pf_device(&plat, fname, bf16, compute);
    (plat, dev)
}

fn pf_device(plat: &Platform, fname: &str, bf16: bool, compute: Compute) -> Device {
    let form = named(fname).unwrap();
    let mut pins = Pins::default();
    for key in ["w", "w.gate", "w.down"] {
        pins = pins.pin(key, form);
    }
    if bf16 {
        pins.activations = BF16_FORM;
        pins.outputs = BF16_FORM;
    }
    Device::default()
        .on(plat.clone())
        .with_compute(compute)
        .pinned(pins)
}

fn live_gpu() -> Option<GpuCtx> {
    let settings = (picked() == Some(Backend::Cuda))
        .then(|| runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)))??;
    let probe = linear(&[Dim::bounded(Rows, 64)], 64, 64);
    let plan = lower(&probe, 0, &[(Rows, 1)], &Device::guess(&settings)).unwrap();
    let plat = open(plan, &settings).unwrap().platform();
    Some(GpuCtx { settings, plat })
}

fn add_row(g: &mut Graph, stages: Vec<Stage>, args: Vec<NodeId>, ty: TensorType) -> NodeId {
    push_node(g, Op::Row(Row(stages)), args, ty)
}

fn build_moe(spec: PfSpec, scope_proj: Option<&str>) -> Graph {
    let (e, k, h, f, o) = (
        spec.experts as u64,
        spec.top_k as u64,
        spec.hidden as u64,
        spec.ffn as u64,
        spec.out_dim as u64,
    );
    let mut g = picked_trellis([e, k, h, f], true, true, 0);
    let up_node = g.entries[0].outputs[0].node;
    let r_dim = DimExpr::from(Rows);
    let (k_dim, h_dim, f_dim, o_dim) = (
        DimExpr::Const(k),
        DimExpr::Const(h),
        DimExpr::Const(f),
        DimExpr::Const(o),
    );
    let ffn_ty = TensorType::new(
        vec![r_dim.clone(), k_dim.clone(), f_dim.clone()],
        DType::F32,
    );
    let out3_ty = TensorType::new(
        vec![r_dim.clone(), k_dim.clone(), o_dim.clone()],
        DType::F32,
    );

    if scope_proj == Some("up") {
        let mm_i = g
            .nodes
            .iter()
            .position(|n| matches!(n.op, Op::Matmul))
            .unwrap();
        let mm_id = NodeId(mm_i as u32);
        g.regions.push(Region {
            kind: Composite::Layer,
            start: mm_id,
            end: NodeId(mm_id.0 + 1),
            inputs: g.nodes[mm_i].args.clone(),
            outputs: vec![mm_id],
        });
    }

    let gate_base = g.weights.len() as u32;
    for i in 0..3 {
        let mut wt = g.weights[i].clone();
        wt.path.push(PathSeg::Field("gate".into()));
        g.weights.push(wt);
    }
    let dn_base = g.weights.len() as u32;
    let dn_shapes = [
        vec![DimExpr::Const(e), o_dim.clone(), f_dim.clone()],
        vec![DimExpr::Const(e), f_dim.clone()],
        vec![DimExpr::Const(e), o_dim.clone()],
    ];
    for (idx, sh) in dn_shapes.into_iter().enumerate() {
        let mut wt = g.weights[idx].clone();
        wt.path.push(PathSeg::Field("down".into()));
        wt.ty = TensorType::new(sh, DType::F32);
        g.weights.push(wt);
    }

    let add_proj = |g: &mut Graph,
                    tag: &str,
                    src: NodeId,
                    w_off: u32,
                    in_d: &DimExpr,
                    out_d: &DimExpr|
     -> NodeId {
        let mut gather = |slot: u32, dims: Vec<DimExpr>| {
            let wt_ty = g.weights[(w_off + slot) as usize].ty.clone();
            let wn = push_node(g, Op::Weight(w_off + slot), vec![], wt_ty);
            push_node(
                g,
                Op::Select(Select::Gather),
                vec![wn, NodeId(1)],
                TensorType::new(dims, DType::F32),
            )
        };
        let gw = gather(
            0,
            vec![r_dim.clone(), k_dim.clone(), out_d.clone(), in_d.clone()],
        );
        let gsu = gather(1, vec![r_dim.clone(), k_dim.clone(), in_d.clone()]);
        let gsv = gather(2, vec![r_dim.clone(), k_dim.clone(), out_d.clone()]);
        let in_ty = TensorType::new(vec![r_dim.clone(), k_dim.clone(), in_d.clone()], DType::F32);
        let y_ty = TensorType::new(
            vec![r_dim.clone(), k_dim.clone(), out_d.clone()],
            DType::F32,
        );
        let sc = add_row(g, vec![Stage::Mul], vec![src, gsu], in_ty.clone());
        let rot = add_row(g, vec![Stage::Hadamard { block: 128 }], vec![sc], in_ty);
        let mm = push_node(g, Op::Matmul, vec![rot, gw], y_ty.clone());
        if scope_proj == Some(tag) {
            g.regions.push(Region {
                kind: Composite::Layer,
                start: mm,
                end: NodeId(mm.0 + 1),
                inputs: vec![rot, gw],
                outputs: vec![mm],
            });
        }
        let yt = add_row(
            g,
            vec![Stage::Hadamard { block: 128 }],
            vec![mm],
            y_ty.clone(),
        );
        add_row(g, vec![Stage::Mul], vec![yt, gsv], y_ty)
    };

    let x_bcast = g
        .nodes
        .iter()
        .find(|n| matches!(&n.op, Op::Row(rw) if rw.0 == [Stage::Mul]))
        .unwrap()
        .args[0];
    let gate_node = add_proj(&mut g, "gate", x_bcast, gate_base, &h_dim, &f_dim);

    let (up_act, gate_act) = if let Some(cap) = spec.softcap {
        let cap_it = |g: &mut Graph, x: NodeId| {
            let a = add_row(g, vec![Stage::Scale(cap.recip())], vec![x], ffn_ty.clone());
            let b = add_row(g, vec![Stage::Act(Act::Tanh)], vec![a], ffn_ty.clone());
            add_row(g, vec![Stage::Scale(cap)], vec![b], ffn_ty.clone())
        };
        let u_c = cap_it(&mut g, up_node);
        let g_c = cap_it(&mut g, gate_node);
        let half = add_row(&mut g, vec![Stage::Scale(0.5)], vec![g_c], ffn_ty.clone());
        let gh = add_row(
            &mut g,
            vec![Stage::Scale(0.5)],
            vec![gate_node],
            ffn_ty.clone(),
        );
        let th = add_row(
            &mut g,
            vec![Stage::Act(Act::Tanh)],
            vec![gh],
            ffn_ty.clone(),
        );
        let mul = add_row(&mut g, vec![Stage::Mul], vec![half, th], ffn_ty.clone());
        (
            u_c,
            add_row(&mut g, vec![Stage::Add], vec![half, mul], ffn_ty.clone()),
        )
    } else {
        let si = add_row(
            &mut g,
            vec![Stage::Act(Act::Silu)],
            vec![gate_node],
            ffn_ty.clone(),
        );
        (up_node, si)
    };
    let mid = add_row(&mut g, vec![Stage::Mul], vec![gate_act, up_act], ffn_ty);
    let mut dn_node = add_proj(&mut g, "down", mid, dn_base, &f_dim, &o_dim);

    if spec.signs_out {
        let idx = g.weights.len() as u32;
        let mut wt = g.weights[2].clone();
        wt.path = vec![PathSeg::Field("signs_out".into())];
        wt.ty = TensorType::new(vec![o_dim.clone()], DType::F32);
        g.weights.push(wt);
        let sg = push_node(
            &mut g,
            Op::Weight(idx),
            vec![],
            TensorType::new(vec![o_dim.clone()], DType::F32),
        );
        dn_node = add_row(&mut g, vec![Stage::Mul], vec![dn_node, sg], out3_ty);
    }

    let wt_ty = TensorType::new(vec![r_dim.clone(), k_dim], DType::F32);
    let port_id = g.entries[0].inputs.len() as u32;
    g.entries[0].inputs.push(Port {
        role: Role::Logits,
        ty: wt_ty.clone(),
    });
    let w_in = push_node(
        &mut g,
        Op::Input {
            entry: 0,
            port: port_id,
        },
        vec![],
        wt_ty.clone(),
    );
    let mix_w = if spec.bf16_w {
        add_row(&mut g, vec![Stage::Scale(1.0)], vec![w_in], wt_ty)
    } else {
        w_in
    };
    let mix = push_node(
        &mut g,
        Op::Mix(spec.mix_axis),
        vec![dn_node, mix_w],
        TensorType::new(vec![r_dim, o_dim], DType::F32),
    );
    g.entries[0].outputs[0].node = mix;

    let mut extra = Vec::new();
    if spec.signs_in {
        let idx = g.weights.len() as u32;
        let mut wt = g.weights[1].clone();
        wt.path = vec![PathSeg::Field("signs_in".into())];
        wt.ty = TensorType::new(vec![h_dim.clone()], DType::F32);
        g.weights.push(wt);
        extra.push(tessera_graph::Node {
            op: Op::Weight(idx),
            args: vec![],
            ty: TensorType::new(vec![h_dim], DType::F32),
            numerics: None,
        });
        extra.push(tessera_graph::Node {
            op: Op::Row(Row(vec![Stage::Mul])),
            args: vec![NodeId(0), NodeId(2)],
            ty: g.nodes[0].ty.clone(),
            numerics: None,
        });
    } else if spec.bf16_io {
        extra.push(tessera_graph::Node {
            op: Op::Row(Row(vec![Stage::Scale(1.0)])),
            args: vec![NodeId(0)],
            ty: g.nodes[0].ty.clone(),
            numerics: None,
        });
    }
    if !extra.is_empty() {
        let delta = extra.len() as u32;
        let repl = 1 + delta;
        for (off, nd) in extra.into_iter().enumerate() {
            g.nodes.insert(2 + off, nd);
        }
        for nd in &mut g.nodes[(2 + delta as usize)..] {
            for arg in &mut nd.args {
                arg.0 = match arg.0 {
                    0 => repl,
                    v if v >= 2 => v + delta,
                    v => v,
                };
            }
        }
        for reg in &mut g.regions {
            reg.start.0 += delta;
            reg.end.0 += delta;
            for a in reg.inputs.iter_mut().chain(reg.outputs.iter_mut()) {
                if a.0 >= 2 {
                    a.0 += delta;
                }
            }
        }
        g.entries[0].outputs[0].node = NodeId(mix.0 + delta);
    }
    g
}

fn assert_entries(tag: &str, plan: &tessera_lower::Plan, wants: &[&str]) {
    let mut got = Vec::new();
    for step in &plan.steps {
        if let Source::Fixed { entry, .. } = step.kernel.source() {
            got.push(entry);
        }
    }
    for &want in wants {
        assert!(got.contains(&want), "{tag}: missing {want} in {got:?}");
    }
}

fn pack_mat(
    experts: usize,
    in_d: usize,
    out_d: usize,
    fname: &str,
    side: u32,
    rng: &mut Noise,
) -> Vec<u8> {
    if let Some((k2, _)) = trellis::parse_form_half(fname) {
        let len = experts * out_d * in_d * k2 as usize / 16;
        let bytes: Vec<u8> = (0..len).map(|_| rng.word() as u8).collect();
        return trellis::packed(in_d, out_d, side, &bytes);
    }
    let bits: Vec<u32> = (0..experts).map(|i| [2u32, 3, 4][i % 3]).collect();
    let (mut buf, offs) = trellis::alloc_mixed(in_d, out_d, side, &bits);
    for (&off, &b) in offs.iter().zip(&bits) {
        buf[off..off + in_d * out_d * b as usize / 8].fill_with(|| rng.word() as u8);
    }
    buf
}

fn fill_f32(shape: Vec<usize>, amp: f32, rng: &mut Noise) -> Tensor {
    let n: usize = shape.iter().product();
    Tensor::f32(shape, (0..n).map(|_| rng.draw() * amp).collect())
}

struct PfCase<'a> {
    spec: PfSpec,
    fname: &'a str,
    rows: usize,
    knobs: &'a [&'a str],
    picks: Vec<u32>,
    wts: Vec<f32>,
    x_in: Option<Tensor>,
    seed: u64,
}

fn run_case(ctx: &GpuCtx, c: PfCase<'_>) -> (Vec<f32>, Vec<f32>) {
    let PfCase {
        spec,
        fname,
        rows,
        knobs: knob_specs,
        picks,
        wts,
        x_in,
        seed,
    } = c;
    let mut rng = Noise(seed);
    let g = build_moe(spec, None);
    let form = named(fname).unwrap();
    let mut knobs = Knobs::default();
    for ks in knob_specs {
        knobs
            .parse(&format!("picked_trellis_moe_prefill:{ks}"))
            .unwrap();
    }
    let mut dev = pf_device(&ctx.plat, fname, spec.bf16_io, Compute::Bf16);
    dev.knobs = knobs;
    let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
    assert!(
        plan.steps
            .iter()
            .any(|s| s.rule == "picked_trellis_moe_prefill"),
        "{fname}: {:?}",
        plan.steps.iter().map(|s| s.rule).collect::<Vec<_>>()
    );
    if spec.signs_in && !spec.bf16_w {
        assert!(!plan.steps.iter().any(|s| s.rule == "map"));
    }

    let mut runner = open(plan, &ctx.settings).unwrap();
    let mut ref_w = Vec::new();
    let side = 1u32;
    let dims = [
        (spec.hidden, spec.ffn),
        (spec.hidden, spec.ffn),
        (spec.ffn, spec.out_dim),
    ];
    for (idx, (in_d, out_d)) in dims.into_iter().enumerate() {
        let packed = pack_mat(spec.experts, in_d, out_d, fname, side, &mut rng);
        let su = fill_f32(vec![spec.experts, in_d], 1.0, &mut rng);
        let sv = fill_f32(vec![spec.experts, out_d], 0.25, &mut rng);
        let base = (idx * 3) as u32;
        runner
            .load_weight(base, &Weight::Packed(form, packed.clone()))
            .unwrap();
        runner.load(base + 1, su.view()).unwrap();
        runner.load(base + 2, sv.view()).unwrap();
        ref_w.push(Tensor::f32(
            vec![spec.experts, out_d, in_d],
            form.unpack_all(&packed),
        ));
        ref_w.push(su);
        ref_w.push(sv);
    }
    let mut wi = 9u32;
    if spec.signs_out {
        let sg = fill_f32(vec![spec.out_dim], 1.0, &mut rng);
        runner.load(wi, sg.view()).unwrap();
        ref_w.push(sg);
        wi += 1;
    }
    if spec.signs_in {
        let sg = fill_f32(vec![spec.hidden], 1.0, &mut rng);
        runner.load(wi, sg.view()).unwrap();
        ref_w.push(sg);
    }

    let x_t = x_in.unwrap_or_else(|| fill_f32(vec![rows, spec.hidden], 0.5, &mut rng));
    let p_t = Tensor::u32(vec![rows, spec.top_k], picks);
    let w_t = Tensor::f32(vec![rows, spec.top_k], wts);
    let got = runner
        .run(&[x_t.view(), p_t.view(), w_t.view()])
        .unwrap()
        .remove(0)
        .floats()
        .unwrap()
        .to_vec();
    let want = run(&g, &ref_w, 0, &[x_t, p_t, w_t])
        .unwrap()
        .remove(0)
        .floats()
        .unwrap()
        .to_vec();
    (got, want)
}

fn assert_parity(tag: &str, got: &[f32], want: &[f32], min_cos: f32) {
    assert_eq!(got.len(), want.len(), "{tag}: length");
    assert!(got.iter().all(|v| v.is_finite()), "{tag}: non-finite");
    let peak = want.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    if peak == 0.0 {
        assert!(got.iter().all(|&v| v == 0.0), "{tag}: non-zero");
        return;
    }
    let cos = cosine_f32(got, want);
    let diff = max_abs_diff(got, want);
    assert!(
        cos >= min_cos && diff < 0.08 * peak + 1e-3,
        "{tag}: cos={cos:.6} diff={diff:.6} peak={peak:.6}"
    );
}

fn check_selection() {
    let (plat, dev) = synth_device("trellis_k3_pmcgx", true, Compute::Bf16);
    let spec = PfSpec::default();
    let g = build_moe(spec, None);
    let plan = lower(&g, 0, &[(Rows, 128)], &dev).unwrap();
    assert_entries(
        "k3_default",
        &plan,
        &["pf_prep2", "pf_fc1_k3", "pf_dn2_k3", "ptr_cast_bf16"],
    );
    let g_now = build_moe(
        PfSpec {
            bf16_w: false,
            ..spec
        },
        None,
    );
    let plan_now = lower(&g_now, 0, &[(Rows, 128)], &dev).unwrap();
    assert!(!plan_now.steps.iter().any(|s| s.rule == "map"));
    assert!(
        plan.steps
            .iter()
            .any(|s| s.kernel.name() == "picked_trellis_pf_down" && s.kernel.order() == Order::Any)
    );

    let dev_ex = pf_device(&plat, "trellis_k3_pmcgx", true, Compute::Exact);
    let p_ex = lower(&g, 0, &[(Rows, 128)], &dev_ex).unwrap();
    assert!(
        !p_ex
            .steps
            .iter()
            .any(|s| s.rule == "picked_trellis_moe_prefill")
    );

    for proj in ["up", "gate", "down"] {
        let gs = build_moe(spec, Some(proj));
        let mut rec = dev.recipe();
        rec.scoped.push(Scoped {
            at: "layer.0".into(),
            compute: Some(Compute::Exact),
            ..Scoped::default()
        });
        let ps = lower(
            &gs,
            0,
            &[(Rows, 128)],
            &Device::default().on(plat.clone()).with(&rec),
        )
        .unwrap();
        assert!(
            !ps.steps
                .iter()
                .any(|s| s.rule == "picked_trellis_moe_prefill"),
            "{proj} Exact"
        );
    }

    let g_ax0 = build_moe(
        PfSpec {
            mix_axis: 0,
            ..spec
        },
        None,
    );
    assert!(
        !lower(&g_ax0, 0, &[(Rows, 128)], &dev)
            .unwrap()
            .steps
            .iter()
            .any(|s| s.rule == "picked_trellis_moe_prefill")
    );
    assert!(
        !lower(&g, 0, &[(Rows, 1)], &dev)
            .unwrap()
            .steps
            .iter()
            .any(|s| s.rule == "picked_trellis_moe_prefill")
    );

    for (fname, prep, fc1, dn) in [
        ("trellis_k4_pmcgx", "pf_prep2", "pf_fc1_k4", "pf_dn2_k4"),
        (
            "trellis_mix_pmcgx",
            "pf_prep2",
            "pf_fc1_pmcgx",
            "pf_dn2_pmcgx",
        ),
        ("trellis_k3_mul1", "pf_prep2", "pf_fc1_gen", "pf_dn2_gen"),
        (
            "trellis_k2p5_pmcgx",
            "pf_prep2_f16",
            "pf_fc1_k2",
            "pf_dn2_k2",
        ),
        (
            "trellis_k3_pmul1x_f16",
            "pf_prep2_f16",
            "pf_fc1_k2",
            "pf_dn2_k2",
        ),
    ] {
        let d = pf_device(&plat, fname, true, Compute::Bf16);
        assert_entries(
            fname,
            &lower(&g, 0, &[(Rows, 128)], &d).unwrap(),
            &[prep, fc1, dn],
        );
    }
}

fn check_knobs() {
    let (_, mut dev) = synth_device("trellis_k3_pmcgx", true, Compute::Bf16);
    let g = build_moe(PfSpec::default(), None);
    for ks in [
        "dual_ob=0",
        "prep_min_blocks=4",
        "fc1_min_blocks=1",
        "down_min_blocks=1",
    ] {
        dev.knobs
            .parse(&format!("picked_trellis_moe_prefill:{ks}"))
            .unwrap();
    }
    let plan = lower(&g, 0, &[(Rows, 128)], &dev).unwrap();
    assert_entries("knobs_dn1", &plan, &["pf_dn1_k3"]);
    let has_def = |want_entry: &str, needle: &str| {
        plan.steps.iter().any(|s| match s.kernel.source() {
            Source::Fixed { entry, text, .. } if entry == want_entry => {
                text.0.iter().any(|t| t.contains(needle))
            }
            _ => false,
        })
    };
    assert!(has_def("pf_prep2", "#define PF_PREP_BLK 4"));
    assert!(has_def("pf_fc1_k3", "#define PF_FC1_BLK 1"));
    assert!(has_def("pf_dn1_k3", "#define PF_DOWN_BLK 1"));
}

fn check_gpu_codebooks() {
    let Some(ctx) = live_gpu() else {
        return;
    };
    let rows = 73usize;
    let spec = PfSpec {
        experts: 6,
        top_k: 3,
        hidden: 256,
        ffn: 256,
        out_dim: 384,
        signs_in: true,
        signs_out: true,
        softcap: None,
        bf16_io: true,
        bf16_w: true,
        mix_axis: 1,
    };
    // Skewed routing: expert 0 exceeds 64 rows, expert 4 empty.
    let picks: Vec<u32> = (0..rows)
        .flat_map(|r| [0u32, (1 + (r % 3)) as u32, if r % 11 == 0 { 5 } else { 2 }])
        .collect();
    let wts: Vec<f32> = (0..rows * spec.top_k)
        .map(|i| 0.2 + 0.1 * (i % 5) as f32)
        .collect();
    for (idx, fname) in [
        "trellis_k3_pmcgx",
        "trellis_k4_pmcgx",
        "trellis_mix_pmcgx",
        "trellis_k3_mul1",
        "trellis_k2p5_pmcgx",
        "trellis_k3_pmul1x_f16",
    ]
    .into_iter()
    .enumerate()
    {
        let (got, want) = run_case(
            &ctx,
            PfCase {
                spec,
                fname,
                rows,
                knobs: &[],
                picks: picks.clone(),
                wts: wts.clone(),
                x_in: None,
                seed: 0xA11C_0001 + idx as u64,
            },
        );
        assert_parity(fname, &got, &want, 0.998);
    }

    let cap_spec = PfSpec {
        softcap: Some(8.0),
        bf16_io: false,
        bf16_w: false,
        ..spec
    };
    let (got_d, want_d) = run_case(
        &ctx,
        PfCase {
            spec: cap_spec,
            fname: "trellis_k3_pmcgx",
            rows,
            knobs: &[],
            picks: picks.clone(),
            wts: wts.clone(),
            x_in: None,
            seed: 0xCA95_0002,
        },
    );
    assert_parity("softcap_dual", &got_d, &want_d, 0.998);
    let (got_s, _) = run_case(
        &ctx,
        PfCase {
            spec: cap_spec,
            fname: "trellis_k3_pmcgx",
            rows,
            knobs: &["dual_ob=0"],
            picks,
            wts,
            x_in: None,
            seed: 0xCA95_0002,
        },
    );
    assert_parity("dual_vs_single", &got_d, &got_s, 0.99999);
}

fn check_gpu_edges() {
    let Some(ctx) = live_gpu() else {
        return;
    };
    let spec = PfSpec {
        experts: 4,
        top_k: 2,
        hidden: 128,
        ffn: 128,
        out_dim: 384,
        signs_in: false,
        signs_out: false,
        softcap: None,
        bf16_io: true,
        bf16_w: false,
        mix_axis: 1,
    };
    let rows = 68usize;
    let (got_off, want_off) = run_case(
        &ctx,
        PfCase {
            spec,
            fname: "trellis_k3_pmcgx",
            rows,
            knobs: &[],
            picks: vec![99u32; rows * 2],
            wts: vec![0.5f32; rows * 2],
            x_in: None,
            seed: 0x0FF0_0001,
        },
    );
    assert_parity("all_off_rank", &got_off, &want_off, 1.0);

    let picks_mix: Vec<u32> = (0..rows)
        .flat_map(|r| {
            if r % 3 == 0 {
                [99u32, 99u32]
            } else {
                [0u32, 99u32]
            }
        })
        .collect();
    let x_sz = Tensor::f32(
        vec![rows, spec.hidden],
        (0..rows * spec.hidden)
            .map(|i| {
                if i % 7 == 0 {
                    -0.0f32
                } else {
                    0.25 * ((i % 5) as f32 - 2.0)
                }
            })
            .collect(),
    );
    let (got_m, want_m) = run_case(
        &ctx,
        PfCase {
            spec,
            fname: "trellis_k3_pmcgx",
            rows,
            knobs: &[],
            picks: picks_mix,
            wts: vec![0.5f32; rows * 2],
            x_in: Some(x_sz),
            seed: 0x0FF0_0002,
        },
    );
    assert_parity("mixed_off_rank_neg_zero", &got_m, &want_m, 0.998);
}

#[test]
fn pf_select_rules() {
    check_selection();
}

#[test]
fn pf_knobs_route() {
    check_knobs();
}

#[test]
fn pf_cuda_parity() {
    check_gpu_codebooks();
}

#[test]
fn pf_cuda_edges() {
    check_gpu_edges();
}
