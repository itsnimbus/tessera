//! Selection and CUDA parity tests for decode trellis MoE.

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
    Compute, Device, Knobs, Limits, Pins, Platform, Recipe, Scoped, Settings, Shape, Source,
    Weight, explain, lower,
};
use tessera_mem::trellis;
use tessera_run::open;
use tessera_run::overrides::{Overrides, Pending};
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::{linear, picked_trellis, push_node};
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

fn sm120_platform() -> Platform {
    let limits = Limits {
        group_bytes: 48 * 1024,
        dynamic_group_bytes: 99 * 1024,
        ..Limits::assumed()
    };
    let mut plat = Platform::host(limits);
    (plat.backend, plat.arch, plat.name) = ("cuda".into(), "sm_120".into(), "NVIDIA sm_120".into());
    (plat.units, plat.bandwidth) = (170, 1792e9);
    plat.row.as_mut().unwrap().mxfp8_tile = Some([16, 8, 32]);
    plat
}

fn live_cuda() -> Option<(Settings, Platform)> {
    if picked() != Some(Backend::Cuda) {
        return None;
    }
    let settings = runs()
        .into_iter()
        .find(|s| s.gpu() == Some(Backend::Cuda))?;
    let probe_g = linear(&[Dim::bounded(Rows, 64)], 64, 64);
    let plan = lower(&probe_g, 0, &[(Rows, 1)], &Device::guess(&settings)).unwrap();
    let platform = open(plan, &settings).unwrap().platform();
    Some((settings, platform))
}

fn rand_f32(shape: Vec<usize>, rng: &mut Noise) -> Tensor {
    let n: usize = shape.iter().product();
    Tensor::f32(shape, (0..n).map(|_| rng.draw() * 0.5).collect())
}

#[derive(Clone, Copy)]
struct MoeCfg {
    experts: u64,
    top_k: u64,
    hidden: u64,
    ffn: u64,
    signs_in: bool,
    signs_out: bool,
    softcap: Option<f32>,
    bf16_acts: bool,
}

impl MoeCfg {
    const fn new(dims: [u64; 4], signs: [bool; 2], softcap: Option<f32>, bf16_acts: bool) -> Self {
        Self {
            experts: dims[0],
            top_k: dims[1],
            hidden: dims[2],
            ffn: dims[3],
            signs_in: signs[0],
            signs_out: signs[1],
            softcap,
            bf16_acts,
        }
    }
}

fn decode_moe_graph(c: MoeCfg) -> Graph {
    let mut g = picked_trellis([c.experts, c.top_k, c.hidden, c.ffn], true, true, 0);
    let up_raw = g.entries[0].outputs[0].node;
    let ffn_ty = g.nodes[up_raw.0 as usize].ty.clone();
    let (r, tk, h, f) = (
        DimExpr::from(Rows),
        DimExpr::Const(c.top_k),
        DimExpr::Const(c.hidden),
        DimExpr::Const(c.ffn),
    );
    let hid_ty = TensorType::new(vec![r.clone(), tk.clone(), h.clone()], DType::F32);
    let row = |g: &mut Graph, st: Stage, args: Vec<NodeId>, t: TensorType| {
        push_node(g, Op::Row(Row(vec![st])), args, t)
    };
    let w_gate = g.weights.len() as u32;
    for i in 0..3 {
        let mut w = g.weights[i].clone();
        w.path.push(PathSeg::Field("gate".into()));
        g.weights.push(w);
    }
    let w_down = g.weights.len() as u32;
    for (idx, sh) in [
        (
            0usize,
            vec![DimExpr::Const(c.experts), h.clone(), f.clone()],
        ),
        (1, vec![DimExpr::Const(c.experts), f.clone()]),
        (2, vec![DimExpr::Const(c.experts), h.clone()]),
    ] {
        let mut w = g.weights[idx].clone();
        w.path.push(PathSeg::Field("down".into()));
        w.ty = TensorType::new(sh, DType::F32);
        g.weights.push(w);
    }

    let proj = |g: &mut Graph, src: NodeId, off: u32, out_d: &DimExpr, in_d: &DimExpr| {
        let mut pick = |k: u32, sh: Vec<DimExpr>| {
            let wty = g.weights[(off + k) as usize].ty.clone();
            let wn = push_node(g, Op::Weight(off + k), vec![], wty);
            push_node(
                g,
                Op::Select(Select::Gather),
                vec![wn, NodeId(1)],
                TensorType::new(sh, DType::F32),
            )
        };
        let wp = pick(0, vec![r.clone(), tk.clone(), out_d.clone(), in_d.clone()]);
        let sup = pick(1, vec![r.clone(), tk.clone(), in_d.clone()]);
        let svp = pick(2, vec![r.clone(), tk.clone(), out_d.clone()]);
        let in_ty = TensorType::new(vec![r.clone(), tk.clone(), in_d.clone()], DType::F32);
        let out_ty = TensorType::new(vec![r.clone(), tk.clone(), out_d.clone()], DType::F32);
        let sc = row(g, Stage::Mul, vec![src, sup], in_ty.clone());
        let ht = row(g, Stage::Hadamard { block: 128 }, vec![sc], in_ty);
        let mm = push_node(g, Op::Matmul, vec![ht, wp], out_ty.clone());
        let yh = row(g, Stage::Hadamard { block: 128 }, vec![mm], out_ty.clone());
        row(g, Stage::Mul, vec![yh, svp], out_ty)
    };

    let x_bc = g
        .nodes
        .iter()
        .find(|n| matches!(&n.op, Op::Row(rw) if rw.0 == [Stage::Mul]))
        .unwrap()
        .args[0];
    let gate_raw = proj(&mut g, x_bc, w_gate, &f, &h);
    let (up_out, gate_act) = if let Some(cap) = c.softcap {
        let soft = |g: &mut Graph, x: NodeId| {
            let s1 = row(g, Stage::Scale(cap.recip()), vec![x], ffn_ty.clone());
            let th = row(g, Stage::Act(Act::Tanh), vec![s1], ffn_ty.clone());
            row(g, Stage::Scale(cap), vec![th], ffn_ty.clone())
        };
        let (u_cap, g_cap) = (soft(&mut g, up_raw), soft(&mut g, gate_raw));
        let half = row(&mut g, Stage::Scale(0.5), vec![g_cap], ffn_ty.clone());
        let g_half = row(&mut g, Stage::Scale(0.5), vec![gate_raw], ffn_ty.clone());
        let g_th = row(&mut g, Stage::Act(Act::Tanh), vec![g_half], ffn_ty.clone());
        let sw = row(&mut g, Stage::Mul, vec![half, g_th], ffn_ty.clone());
        (
            u_cap,
            row(&mut g, Stage::Add, vec![half, sw], ffn_ty.clone()),
        )
    } else {
        let act = row(
            &mut g,
            Stage::Act(Act::Silu),
            vec![gate_raw],
            ffn_ty.clone(),
        );
        (up_raw, act)
    };
    let inner = row(&mut g, Stage::Mul, vec![gate_act, up_out], ffn_ty);
    let mut down_out = proj(&mut g, inner, w_down, &h, &f);

    if c.signs_out {
        let so_idx = g.weights.len() as u32;
        let mut w = g.weights[2].clone();
        w.path = vec![PathSeg::Field("signs_out".into())];
        w.ty = TensorType::new(vec![h.clone()], DType::F32);
        g.weights.push(w);
        let so_n = push_node(
            &mut g,
            Op::Weight(so_idx),
            vec![],
            TensorType::new(vec![h.clone()], DType::F32),
        );
        down_out = row(&mut g, Stage::Mul, vec![down_out, so_n], hid_ty);
    }

    let w_ty = TensorType::new(vec![r.clone(), tk], DType::F32);
    g.entries[0].inputs.push(Port {
        role: Role::Logits,
        ty: w_ty.clone(),
    });
    let mut wm = push_node(
        &mut g,
        Op::Input { entry: 0, port: 2 },
        vec![],
        w_ty.clone(),
    );
    if c.bf16_acts {
        wm = row(&mut g, Stage::Scale(1.0), vec![wm], w_ty);
    }
    let mix = push_node(
        &mut g,
        Op::Mix(1),
        vec![down_out, wm],
        TensorType::new(vec![r, h.clone()], DType::F32),
    );
    g.entries[0].outputs[0].node = mix;

    if c.signs_in {
        let si_idx = g.weights.len() as u32;
        let mut w = g.weights[1].clone();
        w.path = vec![PathSeg::Field("signs_in".into())];
        w.ty = TensorType::new(vec![h.clone()], DType::F32);
        g.weights.push(w);
        let x_ty = g.nodes[0].ty.clone();
        g.nodes.insert(
            2,
            tessera_graph::Node {
                op: Op::Weight(si_idx),
                args: vec![],
                ty: TensorType::new(vec![h], DType::F32),
                numerics: None,
            },
        );
        g.nodes.insert(
            3,
            tessera_graph::Node {
                op: Op::Row(Row(vec![Stage::Mul])),
                args: vec![NodeId(0), NodeId(2)],
                ty: x_ty,
                numerics: None,
            },
        );
        for n in &mut g.nodes[4..] {
            for a in &mut n.args {
                a.0 = match a.0 {
                    0 => 3,
                    k if k >= 2 => k + 2,
                    k => k,
                };
            }
        }
        g.entries[0].outputs[0].node = NodeId(mix.0 + 2);
    } else if c.bf16_acts {
        let mut xa = g.nodes[0].clone();
        (xa.op, xa.args) = (Op::Row(Row(vec![Stage::Scale(1.0)])), vec![NodeId(0)]);
        g.nodes.insert(2, xa);
        for n in &mut g.nodes[3..] {
            for a in &mut n.args {
                a.0 = match a.0 {
                    0 => 2,
                    k if k >= 2 => k + 1,
                    k => k,
                };
            }
        }
        g.entries[0].outputs[0].node = NodeId(mix.0 + 1);
    }
    g
}

fn pins_for(fname: &str, bf16: bool) -> Pins {
    let form = named(fname).unwrap();
    let mut p = Pins::default()
        .pin("w", form)
        .pin("w.gate", form)
        .pin("w.down", form);
    if bf16 {
        (p.activations, p.outputs) = (BF16_FORM, BF16_FORM);
    }
    p
}

fn plan_entries(plan: &tessera_lower::Plan) -> Vec<&'static str> {
    plan.steps
        .iter()
        .filter(|s| s.rule == "picked_trellis_decode")
        .filter_map(|s| match s.kernel.source() {
            Source::Fixed { entry, .. } => Some(entry),
            _ => None,
        })
        .collect()
}

fn pack_form(
    experts: usize,
    in_dim: usize,
    out_dim: usize,
    fname: &str,
    side: u32,
    rng: &mut Noise,
) -> Vec<u8> {
    if let Some((k2, _)) = trellis::parse_form_half(fname) {
        let nbytes = experts * out_dim * in_dim * k2 as usize / 16;
        let raw: Vec<u8> = (0..nbytes).map(|_| (rng.word() & 0xFF) as u8).collect();
        return trellis::packed(in_dim, out_dim, side, &raw);
    }
    let widths: Vec<u32> = (0..experts).map(|e| [2u32, 3, 4][e % 3]).collect();
    let (mut buf, offs) = trellis::alloc_mixed(in_dim, out_dim, side, &widths);
    for (&off, &k) in offs.iter().zip(&widths) {
        buf[off..off + in_dim * out_dim * k as usize / 8].fill_with(|| (rng.word() & 0xFF) as u8);
    }
    buf
}

struct MoeWeights {
    form: &'static dyn tessera_lower::form::Load,
    packed: [Vec<u8>; 3],
    scales: [Tensor; 6],
    signs_out: Option<Tensor>,
    signs_in: Option<Tensor>,
}

impl MoeWeights {
    fn make(cfg: MoeCfg, fname: &str, side: u32, rng: &mut Noise) -> Self {
        let (e, h, f) = (cfg.experts as usize, cfg.hidden as usize, cfg.ffn as usize);
        Self {
            form: named(fname).unwrap(),
            packed: [
                pack_form(e, h, f, fname, side, rng),
                pack_form(e, h, f, fname, side, rng),
                pack_form(e, f, h, fname, side, rng),
            ],
            scales: [
                rand_f32(vec![e, h], rng),
                rand_f32(vec![e, f], rng),
                rand_f32(vec![e, h], rng),
                rand_f32(vec![e, f], rng),
                rand_f32(vec![e, f], rng),
                rand_f32(vec![e, h], rng),
            ],
            signs_out: cfg.signs_out.then(|| rand_f32(vec![h], rng)),
            signs_in: cfg.signs_in.then(|| rand_f32(vec![h], rng)),
        }
    }

    fn ref_tensors(&self, cfg: MoeCfg) -> Vec<Tensor> {
        let (e, h, f) = (cfg.experts as usize, cfg.hidden as usize, cfg.ffn as usize);
        let mut out = vec![
            Tensor::f32(vec![e, f, h], self.form.unpack_all(&self.packed[0])),
            self.scales[0].clone(),
            self.scales[1].clone(),
            Tensor::f32(vec![e, f, h], self.form.unpack_all(&self.packed[1])),
            self.scales[2].clone(),
            self.scales[3].clone(),
            Tensor::f32(vec![e, h, f], self.form.unpack_all(&self.packed[2])),
            self.scales[4].clone(),
            self.scales[5].clone(),
        ];
        if let Some(t) = &self.signs_out {
            out.push(t.clone());
        }
        if let Some(t) = &self.signs_in {
            out.push(t.clone());
        }
        out
    }

    fn load_into(&self, runner: &mut dyn tessera_run::Run) {
        for i in 0..3 {
            let w = Weight::Packed(self.form, self.packed[i].clone());
            runner.load_weight((i * 3) as u32, &w).unwrap();
            runner
                .load((i * 3 + 1) as u32, self.scales[i * 2].view())
                .unwrap();
            runner
                .load((i * 3 + 2) as u32, self.scales[i * 2 + 1].view())
                .unwrap();
        }
        let mut wi = 9u32;
        if let Some(t) = &self.signs_out {
            runner.load(wi, t.view()).unwrap();
            wi += 1;
        }
        if let Some(t) = &self.signs_in {
            runner.load(wi, t.view()).unwrap();
        }
    }
}

#[test]
fn decode_moe_selection() {
    let cuda = sm120_platform();
    let g = decode_moe_graph(MoeCfg::new([512, 10, 2560, 512], [true, true], None, false));
    let mk_dev = |c, f, bf| {
        Device::default()
            .on(cuda.clone())
            .with_compute(c)
            .pinned(pins_for(f, bf))
    };
    let dev = mk_dev(Compute::Bf16, "trellis_k3_pmcgx", false);
    let k3_u = ["dec_fc1_k3_pmcgx_v2", "dec_down_s_k3_pmcgx_v2"];
    let k3_g = ["ptr_group", "dec_fc1_k3_pmcgx_v2", "dec_down_s_k3_pmcgx_v2"];

    // Ungrouped rows=1 with fused signs_in and Order::Any on down.
    let p1 = lower(&g, 0, &[(Rows, 1)], &dev).unwrap();
    assert_eq!(plan_entries(&p1), k3_u);
    assert_eq!(p1.steps.len(), 2);
    assert_eq!(p1.steps[0].kernel.order(), Order::PerConfig);
    assert_eq!(p1.steps[1].kernel.order(), Order::Any);
    assert!(!explain(&g, 0, &[(Rows, 1)], &dev).unwrap().has_fallbacks());

    // Ungrouped for rows=2..3, grouped for rows=4..8.
    for (m, want) in [
        (2u64, &k3_u[..]),
        (3, &k3_u[..]),
        (4, &k3_g[..]),
        (5, &k3_g[..]),
        (8, &k3_g[..]),
    ] {
        let p = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
        assert_eq!(plan_entries(&p), want, "m={m}");
        assert_eq!(p.steps.len(), want.len(), "m={m}");
    }
    assert!(plan_entries(&lower(&g, 0, &[(Rows, 9)], &dev).unwrap()).is_empty());

    // BF16 outputs append ptr_cast_bf16.
    let dev_bf = mk_dev(Compute::Bf16, "trellis_k3_pmcgx", true);
    assert_eq!(
        plan_entries(&lower(&g, 0, &[(Rows, 1)], &dev_bf).unwrap()),
        vec![
            "dec_fc1_k3_pmcgx_v2",
            "dec_down_s_k3_pmcgx_v2",
            "ptr_cast_bf16"
        ]
    );

    // Exact compute declines fusion for all forms.
    for fname in ["trellis_k3_pmcgx", "trellis_k2p5_pmul1x_f16"] {
        let dev_ex = mk_dev(Compute::Exact, fname, false);
        assert!(plan_entries(&lower(&g, 0, &[(Rows, 1)], &dev_ex).unwrap()).is_empty());
    }

    // Scoped Exact on any single matmul declines fusion.
    let scoped_dev = |c| {
        let recipe = Recipe {
            pins: pins_for("trellis_k3_pmcgx", false),
            compute: Compute::Bf16,
            scoped: vec![Scoped {
                at: "layer.0".into(),
                compute: Some(c),
                ..Scoped::default()
            }],
            ..Recipe::default()
        };
        Device::default().on(cuda.clone()).with(&recipe)
    };
    let (dev_sc_bf, dev_sc_ex) = (scoped_dev(Compute::Bf16), scoped_dev(Compute::Exact));
    let matmuls: Vec<usize> = g
        .nodes
        .iter()
        .enumerate()
        .filter_map(|(i, n)| (n.op == Op::Matmul).then_some(i))
        .collect();
    assert_eq!(matmuls.len(), 3);
    for (proj, &mm_idx) in ["up", "gate", "down"].iter().zip(&matmuls) {
        let mut g_sc = g.clone();
        let mm_id = NodeId(mm_idx as u32);
        g_sc.regions.push(Region {
            kind: Composite::Layer,
            start: mm_id,
            end: NodeId(mm_id.0 + 1),
            inputs: g_sc.nodes[mm_idx].args.clone(),
            outputs: vec![mm_id],
        });
        assert_eq!(
            plan_entries(&lower(&g_sc, 0, &[(Rows, 1)], &dev_sc_bf).unwrap()),
            k3_u,
            "scoped bf16 {proj}"
        );
        assert!(
            plan_entries(&lower(&g_sc, 0, &[(Rows, 1)], &dev_sc_ex).unwrap()).is_empty(),
            "scoped exact {proj}"
        );
    }

    // Codebook dispatch variants.
    for (fname, fc1, down) in [
        (
            "trellis_k4_pmcgx",
            "dec_fc1_k4_pmcgx_v2",
            "dec_down_s_k4_pmcgx_v2",
        ),
        (
            "trellis_mix_pmcgx",
            "dec_fc1_pmcgx_v2",
            "dec_down_s_pmcgx_v2",
        ),
        ("trellis_k3_mul1", "dec_fc1_gen_v2", "dec_down_s_gen_v2"),
        (
            "trellis_k2p5_pmcgx",
            "dec_fc1_k2_gen_v2",
            "dec_down_s_k2_gen_v2",
        ),
        (
            "trellis_k2p5_pmul1x_f16",
            "dec_fc1_k2_gen_v2",
            "dec_down_s_k2_gen_v2",
        ),
    ] {
        let d = mk_dev(Compute::Bf16, fname, false);
        assert_eq!(
            plan_entries(&lower(&g, 0, &[(Rows, 1)], &d).unwrap()),
            [fc1, down]
        );
    }
}

#[test]
fn decode_moe_knobs() {
    let cuda = sm120_platform();
    let g = decode_moe_graph(MoeCfg::new([512, 10, 2560, 512], [true, true], None, false));
    let dev_knobs = |specs: &[(&str, u64)]| {
        let mut knobs = Knobs::default();
        for &(k, v) in specs {
            knobs.set(k, v).unwrap();
        }
        let mut dev = Device::default()
            .on(cuda.clone())
            .with_compute(Compute::Bf16)
            .pinned(pins_for("trellis_k3_pmcgx", false));
        dev.knobs = knobs;
        dev
    };

    let s_u = &["dec_fc1_k3_pmcgx_v2", "dec_down_s_k3_pmcgx_v2"][..];
    let s_g = &["ptr_group", "dec_fc1_k3_pmcgx_v2", "dec_down_s_k3_pmcgx_v2"][..];
    let d_u = &["dec_fc1_k3_pmcgx_v2", "dec_down_d_k3_pmcgx_v2"][..];
    let d_g = &["ptr_group", "dec_fc1_k3_pmcgx_v2", "dec_down_d_k3_pmcgx_v2"][..];
    for (spec, m, want) in [
        (("picked_trellis_decode:max_rows", 4), 4u64, s_g),
        (("picked_trellis_decode:max_rows", 4), 5, &[][..]),
        (("picked_trellis_decode:max_rows", 12), 12, s_g),
        (("picked_trellis_decode:group_min_rows", 2), 2, s_g),
        (("picked_trellis_decode:group_min_rows", 9), 8, s_u),
        (("picked_trellis_decode:dual_ob_min_rows", 1), 1, d_u),
        (("picked_trellis_decode:dual_ob_min_rows", 2), 2, d_u),
        (("picked_trellis_decode:dual_ob_min_rows", 2), 4, d_g),
    ] {
        let dev = dev_knobs(&[spec]);
        assert_eq!(
            plan_entries(&lower(&g, 0, &[(Rows, m)], &dev).unwrap()),
            want
        );
    }
}

#[test]
fn decode_moe_cuda_parity() {
    let Some((settings, platform)) = live_cuda() else {
        return;
    };
    let mut rng = Noise(0xDEC0_DE42);
    let cases = [
        (
            "k3_f32",
            "trellis_k3_pmcgx",
            MoeCfg::new([16, 4, 256, 512], [true, true], None, false),
            &[1usize, 2, 4, 8][..],
            1u32,
            false,
        ),
        (
            "k3_bf16",
            "trellis_k3_pmcgx",
            MoeCfg::new([16, 4, 256, 512], [true, true], None, true),
            &[1, 4, 8],
            1,
            true,
        ),
        (
            "k4_soft",
            "trellis_k4_pmcgx",
            MoeCfg::new([16, 4, 256, 256], [false, false], Some(7.0), false),
            &[1, 5],
            1,
            false,
        ),
        (
            "mix_in",
            "trellis_mix_pmcgx",
            MoeCfg::new([16, 4, 256, 256], [true, true], None, false),
            &[1, 6],
            2,
            false,
        ),
        (
            "k3_gen",
            "trellis_k3_mul1",
            MoeCfg::new([16, 4, 256, 256], [true, false], None, false),
            &[1, 4],
            1,
            false,
        ),
        (
            "k2p5",
            "trellis_k2p5_pmul1x_f16",
            MoeCfg::new([16, 4, 256, 256], [true, true], None, false),
            &[1, 6],
            1,
            false,
        ),
    ];

    for (label, fname, cfg, row_list, side, bf16) in cases {
        let g = decode_moe_graph(cfg);
        let (e, tk, h) = (
            cfg.experts as usize,
            cfg.top_k as usize,
            cfg.hidden as usize,
        );
        let weights = MoeWeights::make(cfg, fname, side, &mut rng);
        let ref_w = weights.ref_tensors(cfg);
        let dev = Device::default()
            .on(platform.clone())
            .with_compute(Compute::Bf16)
            .pinned(pins_for(fname, bf16));

        for &m in row_list {
            let x = rand_f32(vec![m, h], &mut rng);
            let ids: Vec<u32> = (0..m * tk)
                .map(|i| (((i / tk) * 2 + (i % tk) * 3) % e) as u32)
                .collect();
            let wts: Vec<f32> = (0..m * tk)
                .map(|i| 0.1 + 0.2 * ((i % tk) as f32 + 1.0) / tk as f32)
                .collect();
            let inputs = vec![
                x,
                Tensor::u32(vec![m, tk], ids),
                Tensor::f32(vec![m, tk], wts),
            ];
            let want = run(&g, &ref_w, 0, &inputs).unwrap();

            let plan = lower(&g, 0, &[(Rows, m as u64)], &dev).unwrap();
            assert!(!plan_entries(&plan).is_empty(), "{label} m={m}");
            let mut runner = open(plan, &settings).unwrap();
            weights.load_into(&mut *runner);
            let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
            let got = runner.run(&views).unwrap().remove(0);

            let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
            let diff = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
            let min_cos = if bf16 { 0.999 } else { 0.9999 };
            assert!(cos >= min_cos, "{label} m={m}: cos={cos} diff={diff}");
        }
    }
}

#[test]
fn decode_bf16_cancel_cuda() {
    // Round BF16 down outputs before Mix weighting.
    let Some((settings, platform)) = live_cuda() else {
        return;
    };
    let form = named("trellis_k3_pmcgx").unwrap();
    let mut rng = Noise(0xBF16_DEC0);
    let ws: Vec<Vec<u8>> = (0..3)
        .map(|_| {
            let e0: Vec<u8> = (0..128 * 128 * 3 / 8).map(|_| rng.word() as u8).collect();
            trellis::packed(128, 128, 1, &[&e0[..], &e0[..]].concat())
        })
        .collect();
    let ones = Tensor::f32(vec![2, 128], vec![1.0; 256]);
    let x_row: Vec<f32> = (0..128).map(|i| 0.5 + 0.005 * i as f32).collect();

    let run_gpu = |m: usize,
                   bf_w: bool,
                   with_mix: bool,
                   out_bf16: bool,
                   sv_down: &Tensor,
                   wts_vals: &[f32]|
     -> Vec<f32> {
        let mut g = decode_moe_graph(MoeCfg::new([2, 2, 128, 128], [false, false], None, bf_w));
        if !with_mix {
            let mix_id = g.entries[0].outputs[0].node;
            g.entries[0].outputs[0].node = g.nodes[mix_id.0 as usize].args[0];
            g.entries[0].inputs.pop();
        }
        let mut pins = pins_for("trellis_k3_pmcgx", false);
        pins.activations = BF16_FORM;
        if out_bf16 {
            pins.outputs = BF16_FORM;
        }
        let dev = Device::default()
            .on(platform.clone())
            .with_compute(Compute::Bf16)
            .pinned(pins);
        let plan = lower(&g, 0, &[(Rows, m as u64)], &dev).unwrap();
        if with_mix {
            assert!(!plan_entries(&plan).is_empty(), "bf_w={bf_w} m={m}");
        }
        let mut runner = open(plan, &settings).unwrap();
        for (i, w) in ws.iter().enumerate() {
            runner
                .load_weight((i * 3) as u32, &Weight::Packed(form, w.clone()))
                .unwrap();
            runner.load((i * 3 + 1) as u32, ones.view()).unwrap();
            runner
                .load(
                    (i * 3 + 2) as u32,
                    if i == 2 { sv_down } else { &ones }.view(),
                )
                .unwrap();
        }
        let x_in = Tensor::f32(vec![m, 128], x_row.repeat(m));
        let ids = Tensor::u32(vec![m, 2], [0u32, 1].repeat(m));
        let wts = Tensor::f32(vec![m, 2], wts_vals.to_vec());
        let views = if with_mix {
            vec![x_in.view(), ids.view(), wts.view()]
        } else {
            vec![x_in.view(), ids.view()]
        };
        runner
            .run(&views)
            .unwrap()
            .remove(0)
            .floats()
            .unwrap()
            .to_vec()
    };

    // Probe unrounded expert 0 output on GPU.
    let raw = run_gpu(1, false, false, false, &ones, &[]);
    let (mut sv_vals, mut active) = (vec![0.0f32; 256], Vec::new());
    for (j, &r) in raw[..128].iter().enumerate() {
        if r.abs() > 1e-3 {
            (sv_vals[j], sv_vals[128 + j]) = ((1.0 + 1.0 / 512.0) / r, -1.0 / r);
            active.push(j);
        }
    }
    assert!(active.len() >= 64);
    let sv_cancel = Tensor::f32(vec![2, 128], sv_vals);
    let down_bf16 = run_gpu(1, false, false, true, &sv_cancel, &[]);
    for &j in &active {
        assert_eq!((down_bf16[j], down_bf16[128 + j]), (1.0, -1.0), "ch={j}");
    }

    for bf_w in [false, true] {
        for m in [1usize, 2, 4] {
            let out = run_gpu(m, bf_w, true, true, &sv_cancel, &vec![0.5; m * 2]);
            for tok in 0..m {
                let err = active
                    .iter()
                    .map(|&j| out[tok * 128 + j].abs())
                    .fold(0.0f32, f32::max);
                assert!(err < 1e-6, "bf_w={bf_w} m={m} tok={tok}: err={err}");
            }
        }
    }
}

#[test]
fn decode_moe_edges_cuda() {
    // Odd n_ob dual-ob tail, duplicates, and off-rank expert ids.
    let Some((settings, platform)) = live_cuda() else {
        return;
    };
    let mut rng = Noise(0xED6E_CA5E);
    let cfg = MoeCfg::new([8, 4, 384, 256], [true, true], None, false);
    let (e, tk, h) = (8usize, 4usize, 384usize);
    let g = decode_moe_graph(cfg);
    let weights = MoeWeights::make(cfg, "trellis_k3_pmcgx", 1, &mut rng);
    let ref_w = weights.ref_tensors(cfg);

    let run_cuda = |m: usize, dual_min: u64, x: &Tensor, ids: &[u32], wts: &[f32]| -> Vec<f32> {
        let mut knobs = Knobs::default();
        knobs
            .set("picked_trellis_decode:dual_ob_min_rows", dual_min)
            .unwrap();
        let mut dev = Device::default()
            .on(platform.clone())
            .with_compute(Compute::Bf16)
            .pinned(pins_for("trellis_k3_pmcgx", false));
        dev.knobs = knobs;
        let plan = lower(&g, 0, &[(Rows, m as u64)], &dev).unwrap();
        assert!(!plan_entries(&plan).is_empty(), "m={m} dual_min={dual_min}");
        let mut runner = open(plan, &settings).unwrap();
        weights.load_into(&mut *runner);
        let ids_t = Tensor::u32(vec![m, tk], ids.to_vec());
        let wts_t = Tensor::f32(vec![m, tk], wts.to_vec());
        runner
            .run(&[x.view(), ids_t.view(), wts_t.view()])
            .unwrap()
            .remove(0)
            .floats()
            .unwrap()
            .to_vec()
    };

    let run_ref = |m: usize, x: &Tensor, ids: &[u32], wts: &[f32]| -> Vec<f32> {
        let safe: Vec<u32> = ids
            .iter()
            .map(|&id| if id < e as u32 { id } else { 0 })
            .collect();
        let mask: Vec<f32> = ids
            .iter()
            .zip(wts)
            .map(|(&id, &w)| if id < e as u32 { w } else { 0.0 })
            .collect();
        let ins = [
            x.clone(),
            Tensor::u32(vec![m, tk], safe),
            Tensor::f32(vec![m, tk], mask),
        ];
        run(&g, &ref_w, 0, &ins).unwrap()[0]
            .floats()
            .unwrap()
            .to_vec()
    };

    // Single-row duplicates with odd n_ob single-ob and dual-ob.
    let x1 = rand_f32(vec![1, h], &mut rng);
    let (ids_dup1, wts1) = ([3u32, 3, 3, 5], [0.25f32, 0.15, 0.35, 0.25]);
    let want_dup1 = run_ref(1, &x1, &ids_dup1, &wts1);
    for dual_min in [1u64, 33] {
        let got = run_cuda(1, dual_min, &x1, &ids_dup1, &wts1);
        assert!(
            cosine_f32(&got, &want_dup1) >= 0.9999,
            "dup1 dual_min={dual_min}"
        );
    }

    // Single-row all off-rank and mixed off-rank experts.
    assert!(
        run_cuda(1, 33, &x1, &[99, 100, 101, 102], &wts1)
            .iter()
            .all(|&v| v == 0.0)
    );
    let ids_mix1 = [2u32, 99, 2, 100];
    let want_mix1 = run_ref(1, &x1, &ids_mix1, &wts1);
    assert!(cosine_f32(&run_cuda(1, 33, &x1, &ids_mix1, &wts1), &want_mix1) >= 0.9999);

    // Grouped odd n_ob with duplicates and off-rank tokens.
    let x5 = rand_f32(vec![5, h], &mut rng);
    let ids5 = [
        99u32, 99, 99, 99, 1, 99, 1, 5, 2, 2, 2, 2, 8, 9, 10, 11, 0, 3, 7, 3,
    ];
    let wts5: Vec<f32> = (0..5 * tk).map(|i| 0.1 + 0.05 * (i % 5) as f32).collect();
    let want5 = run_ref(5, &x5, &ids5, &wts5);
    for dual_min in [5u64, 33] {
        let got5 = run_cuda(5, dual_min, &x5, &ids5, &wts5);
        for tok in [0usize, 3] {
            assert!(got5[tok * h..(tok + 1) * h].iter().all(|&v| v == 0.0));
        }
        for tok in [1usize, 2, 4] {
            let cos = cosine_f32(
                &got5[tok * h..(tok + 1) * h],
                &want5[tok * h..(tok + 1) * h],
            );
            assert!(
                cos >= 0.9999,
                "rows=5 dual_min={dual_min} tok={tok}: cos={cos}"
            );
        }
    }

    // Grouped all off-rank tokens produce exact zeros.
    let x4 = rand_f32(vec![4, h], &mut rng);
    assert!(
        run_cuda(4, 2, &x4, &vec![42u32; 4 * tk], &vec![0.25f32; 4 * tk])
            .iter()
            .all(|&v| v == 0.0)
    );
}

#[test]
fn decode_splitk_cuda() {
    // Verify split-K parity across dividing and non-dividing hidden sizes.
    let Some((settings, platform)) = live_cuda() else {
        return;
    };
    let mut rng = Noise(0x5B17_C0DE);
    let cfg = MoeCfg::new([8, 4, 640, 256], [true, true], None, false);
    let g = decode_moe_graph(cfg);
    let weights = MoeWeights::make(cfg, "trellis_k3_pmcgx", 1, &mut rng);
    let ref_w = weights.ref_tensors(cfg);

    for m in [1usize, 4] {
        let x = rand_f32(vec![m, 640], &mut rng);
        let ids: Vec<u32> = (0..m * 4).map(|i| ((i * 3 + m) % 8) as u32).collect();
        let wts: Vec<f32> = (0..m * 4).map(|i| 0.1 + 0.05 * (i % 5) as f32).collect();
        let inputs = [
            x,
            Tensor::u32(vec![m, 4], ids),
            Tensor::f32(vec![m, 4], wts),
        ];
        let want = run(&g, &ref_w, 0, &inputs).unwrap()[0]
            .floats()
            .unwrap()
            .to_vec();
        let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
        let base = Device::default()
            .on(platform.clone())
            .with_compute(Compute::Bf16)
            .pinned(pins_for("trellis_k3_pmcgx", false));
        for sk in [1u64, 2, 4, 5] {
            let mut dev = base.clone();
            dev.knobs
                .set("picked_trellis_decode:fc1_split_k", sk)
                .unwrap();
            let plan = lower(&g, 0, &[(Rows, m as u64)], &dev).unwrap();
            assert!(!plan_entries(&plan).is_empty(), "m={m} sk={sk}");
            let mut runner = open(plan, &settings).unwrap();
            weights.load_into(&mut *runner);
            let got = runner.run(&views).unwrap().remove(0);
            assert!(cosine_f32(got.floats().unwrap(), &want) >= 0.9999);
        }
    }
}

#[test]
fn decode_splitk_sm_units() {
    // Low-SM chips avoid over-splitting while high-SM chips split K.
    let g = decode_moe_graph(MoeCfg::new([256, 10, 2560, 640], [true, true], None, false));
    let fc1_across = |name: &str, units: usize, bw: f64, rows: u64, knob: u64| -> usize {
        let mut plat = sm120_platform();
        (plat.name, plat.units, plat.bandwidth) = (name.into(), units, bw);
        let mut dev = Device::default()
            .on(plat)
            .with_compute(Compute::Bf16)
            .pinned(pins_for("trellis_k3_pmcgx", false));
        if knob > 0 {
            dev.knobs
                .set("picked_trellis_decode:fc1_split_k", knob)
                .unwrap();
        }
        let plan = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
        let step = plan
            .steps
            .iter()
            .find(|s| s.kernel.name() == "picked_trellis_dec_fc1")
            .unwrap();
        let launches = step.kernel.launches(step);
        assert_eq!(launches.len(), 1);
        match launches[0].shape {
            Shape::Grid { across, .. } => across,
            _ => panic!("expected grid launch"),
        }
    };
    let base = (640 / 128) * 2;
    for r in [1u64, 3, 4, 6, 8] {
        assert_eq!(fc1_across("NVIDIA GB10", 48, 273e9, r, 0), base);
    }
    assert_eq!(fc1_across("NVIDIA sm_120", 48, 273e9, 1, 0), base);
    assert_eq!(fc1_across("NVIDIA sm_120", 170, 1792e9, 1, 0), base * 5);
    assert_eq!(fc1_across("NVIDIA sm_120", 170, 1792e9, 3, 0), base * 4);
    assert_eq!(fc1_across("NVIDIA GB10", 48, 273e9, 1, 4), base * 4);
    assert_eq!(fc1_across("NVIDIA sm_120", 170, 1792e9, 1, 1), base);
}

#[test]
fn decode_abi_override_isolation() {
    // Versioned v2 entry keys ignore stale pre-v2 override files.
    let dir = tessera_testkit::scratch(&format!("moe-dec-abi-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    for pfx in ["dec_fc1", "dec_down_s", "dec_down_d"] {
        for suf in ["k3_pmcgx", "k4_pmcgx", "pmcgx", "gen", "k2_gen"] {
            let p = dir.join(format!("{pfx}_{suf}"));
            std::fs::write(p.with_extension("cu"), "INVALID;").unwrap();
            std::fs::write(p.with_extension("launch.toml"), "threads = 999999\n").unwrap();
        }
    }
    let ov = Overrides::<()>::new(dir.clone(), Backend::Cuda);
    let g = decode_moe_graph(MoeCfg::new([512, 10, 2560, 512], [true, true], None, false));
    let base = Device::default()
        .on(sm120_platform())
        .with_compute(Compute::Bf16);
    let mut seen = std::collections::HashSet::new();
    for suf in ["k3_pmcgx", "k4_pmcgx", "mix_pmcgx", "k3_mul1", "k2p5_pmcgx"] {
        let mut dev = base
            .clone()
            .pinned(pins_for(&format!("trellis_{suf}"), false));
        for dual_min in [33u64, 1] {
            dev.knobs
                .set("picked_trellis_decode:dual_ob_min_rows", dual_min)
                .unwrap();
            for e in plan_entries(&lower(&g, 0, &[(Rows, 1)], &dev).unwrap()) {
                assert!(e.ends_with("_v2") && ov.scan(e, false, String::new).is_none());
                seen.insert(e);
            }
        }
    }
    assert_eq!(seen.len(), 15);
    for e in ["dec_fc1_k3_pmcgx_v2", "dec_down_s_k3_pmcgx_v2"] {
        std::fs::write(dir.join(format!("{e}.launch.toml")), "threads = 256\n").unwrap();
        assert!(matches!(
            ov.scan(e, false, String::new),
            Some(Pending::Compile { .. })
        ));
    }
    let _ = std::fs::remove_dir_all(&dir);
}
