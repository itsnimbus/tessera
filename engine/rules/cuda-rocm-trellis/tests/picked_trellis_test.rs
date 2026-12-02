//! CUDA picked trellis selection and parity tests.

use tessera_cuda_rocm_trellis as _;
use tessera_device_linear as _;
use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::DimName::Rows;
use tessera_graph::{
    Act, Composite, DType, Dim, DimExpr, Graph, NodeId, Op, PathSeg, Port, Region, Role, Row,
    Stage, TensorType,
};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{BF16_FORM, named};
use tessera_lower::{
    Compute, Device, Limits, Pins, Platform, Recipe, Scoped, Settings, Source, Weight, explain,
    lower,
};
use tessera_mem::trellis;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::{linear, picked_trellis, push_node};
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

const EXPERTS: usize = 8;
const TOP_K: usize = 4;
const INP: usize = 256;
const OUT: usize = 256;

fn cuda_arch(arch: &str, mxfp8: bool) -> Platform {
    let mut plat = Platform {
        backend: "cuda".into(),
        arch: arch.into(),
        name: format!("NVIDIA {arch}"),
        units: 188,
        bandwidth: 1792e9,
        ..Platform::host(Limits {
            group_bytes: 48 * 1024,
            dynamic_group_bytes: 99 * 1024,
            ..Limits::assumed()
        })
    };
    plat.row.as_mut().unwrap().mxfp8_tile = mxfp8.then_some([16, 8, 32]);
    plat
}
fn cuda_platform() -> Platform {
    cuda_arch("sm_120", true)
}
fn rand_tensor(shape: Vec<usize>, rng: &mut Noise) -> Tensor {
    Tensor::f32(
        shape.clone(),
        (0..shape.iter().product())
            .map(|_| rng.draw() * 0.5)
            .collect(),
    )
}
fn pack_weights_n(
    experts: usize,
    fname: &str,
    widths: Option<&[u32]>,
    side: u32,
    rng: &mut Noise,
) -> Vec<u8> {
    if let Some(ws) = widths {
        let (mut buf, offsets) = trellis::alloc_mixed(INP, OUT, side, ws);
        for (&off, &k) in offsets.iter().zip(ws) {
            buf[off..off + INP * OUT * k as usize / 8].fill_with(|| (rng.word() & 0xFF) as u8);
        }
        return buf;
    }
    let (k, _) = trellis::parse_form(fname).unwrap();
    let entries: Vec<u8> = (0..experts * OUT * INP * k as usize / 8)
        .map(|_| (rng.word() & 0xFF) as u8)
        .collect();
    trellis::packed(INP, OUT, side, &entries)
}
fn pack_weights(fname: &str, widths: Option<&[u32]>, side: u32, rng: &mut Noise) -> Vec<u8> {
    pack_weights_n(EXPERTS, fname, widths, side, rng)
}

struct GpuEnv<'a> {
    platform: &'a Platform,
    settings: &'a Settings,
    compute: Compute,
}

fn run_gpu_expect(
    env: &GpuEnv<'_>,
    g: &tessera_graph::Graph,
    shape: (u64, bool, Option<&str>),
    packed: &Weight,
    extra_weights: &[Tensor],
    inputs: &[Tensor],
) -> Tensor {
    let (m, bf16_out, want_entry) = shape;
    let Weight::Packed(form, _) = packed else {
        panic!("expected packed weight");
    };
    let mut pins = Pins::default().pin("w", *form);
    if bf16_out {
        pins = pins.outputs(BF16_FORM);
    }
    let dev = Device::default()
        .on(env.platform.clone())
        .with_compute(env.compute)
        .pinned(pins);
    let plan = lower(g, 0, &[(Rows, m)], &dev).unwrap();
    let step = plan
        .steps
        .iter()
        .rfind(|s| s.rule.starts_with("picked_trellis"))
        .unwrap();
    if let Some(want) = want_entry {
        let Source::Fixed { entry, .. } = step.kernel.source() else {
            panic!("expected fixed source");
        };
        assert_eq!(entry, want, "{} m={m} bf16={bf16_out}", form.name());
    }
    let mut runner = open(plan, env.settings).unwrap();
    runner.load_weight(0, packed).unwrap();
    for (idx, w) in extra_weights.iter().enumerate() {
        runner.load((idx + 1) as u32, w.view()).unwrap();
    }
    let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
    runner.run(&views).unwrap().remove(0)
}

fn cuda_gpu() -> Option<(Settings, Platform)> {
    let settings = (picked() == Some(Backend::Cuda))
        .then(|| runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)))
        .flatten()?;
    let g = linear(&[Dim::bounded(Rows, 64)], 64, 64);
    let probe = lower(&g, 0, &[(Rows, 1)], &Device::guess(&settings)).unwrap();
    let plat = open(probe, &settings).unwrap().platform();
    Some((settings, plat))
}

fn run_gpu(
    env: &GpuEnv<'_>,
    g: &tessera_graph::Graph,
    m: u64,
    packed: &Weight,
    extra_weights: &[Tensor],
    inputs: &[Tensor],
    bf16_out: bool,
) -> Tensor {
    run_gpu_expect(env, g, (m, bf16_out, None), packed, extra_weights, inputs)
}

#[test]
fn cuda_picked_trellis_selection() {
    let cuda = cuda_platform();
    let cases = [
        ("trellis_mix_pmcgx", true, true, 0u32, "ptr_pmcgx_t"),
        ("trellis_mix_pmcgx", true, false, 1, "ptr_pmcgx_t"),
        ("trellis_mix_pmcgx", true, true, 2, "ptr_pmcgx_t"),
        ("trellis_k2_pmcgx", true, true, 0, "ptr_pmcgx_t"),
        ("trellis_k3_pmcgx", true, true, 0, "ptr_k3_pmcgx_t"),
        ("trellis_k4_pmcgx", true, true, 0, "ptr_k4_pmcgx_t"),
        ("trellis_mix_pmcgx", false, true, 0, "ptr_gen"),
        ("trellis_mix", true, true, 0, "ptr_gen"),
        ("trellis_mix_mul1", true, true, 0, "ptr_gen"),
    ];
    for (fname, turned, repeat, post, want_entry) in cases {
        let g = picked_trellis([128, 8, 2304, 1152], turned, repeat, post);
        let form = named(fname).unwrap();
        let dev = Device::default()
            .on(cuda.clone())
            .pinned(Pins::default().pin("w", form));
        let plan = lower(&g, 0, &[(Rows, 1)], &dev).unwrap();
        let step = plan
            .steps
            .iter()
            .find(|s| s.rule == "picked_trellis")
            .unwrap();
        let Source::Fixed { entry, .. } = step.kernel.source() else {
            panic!("expected fixed source");
        };
        assert_eq!(entry, want_entry, "{fname} turned={turned} post={post}");
        let r = explain(&g, 0, &[(Rows, 1)], &dev).unwrap();
        assert!(!r.has_fallbacks(), "{fname}: {}", r.format(10));
    }
}

fn picked_softcap_graph(dims: [u64; 4], repeat: bool, post: u32, cap: f32) -> Graph {
    let mut g = picked_trellis(dims, true, repeat, 0);
    let cur = g.entries[0].outputs[0].node;
    let ty = g.nodes[cur.0 as usize].ty.clone();
    let row = |g: &mut Graph, st: Stage, args: Vec<NodeId>| {
        push_node(g, Op::Row(Row(vec![st])), args, ty.clone())
    };
    let s1 = row(&mut g, Stage::Scale(cap.recip()), vec![cur]);
    let th = row(&mut g, Stage::Act(Act::Tanh), vec![s1]);
    let capped = row(&mut g, Stage::Scale(cap), vec![th]);
    let out = if post == 3 {
        capped
    } else {
        g.entries[0].inputs.push(Port {
            role: Role::Logits,
            ty: ty.clone(),
        });
        let extra = push_node(
            &mut g,
            Op::Input { entry: 0, port: 2 },
            Vec::new(),
            ty.clone(),
        );
        let (half, g_half) = (
            row(&mut g, Stage::Scale(0.5), vec![capped]),
            row(&mut g, Stage::Scale(0.5), vec![cur]),
        );
        let g_th = row(&mut g, Stage::Act(Act::Tanh), vec![g_half]);
        let swung = row(&mut g, Stage::Mul, vec![half, g_th]);
        let lhs = row(&mut g, Stage::Add, vec![half, swung]);
        row(&mut g, Stage::Mul, vec![lhs, extra])
    };
    g.entries[0].outputs[0].node = out;
    g
}

#[test]
fn cuda_picked_softcap_selection() {
    let cuda = cuda_platform();
    let form = named("trellis_mix_pmcgx").unwrap();
    let dev = Device::default()
        .on(cuda)
        .with_compute(Compute::Bf16)
        .pinned(Pins::default().pin("w", form));
    for (post, cap) in [(3u32, 25.0f32), (4u32, 4.0f32)] {
        let g = picked_softcap_graph([128, 8, 2304, 1152], true, post, cap);
        for (m, want_entry) in [
            (1u64, "ptr_pmcgx_t"),
            (8, "ptr_pf1_pmcgx_t"),
            (64, "ptr_pf2_pmcgx_t"),
            (256, "ptr_pf4_pmcgx_t"),
            (512, "ptr_pre8_pmcgx_t"),
            (2048, "ptr_pre16_pmcgx_t"),
        ] {
            let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
            let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
            assert!(!names.iter().any(|nm| nm.starts_with("map")), "unfused map");
            let step = plan
                .steps
                .iter()
                .rfind(|s| s.rule.starts_with("picked_trellis"))
                .unwrap();
            let Source::Fixed { entry, .. } = step.kernel.source() else {
                panic!("expected fixed source");
            };
            assert_eq!(entry, want_entry, "post={post} m={m}");
            assert!(!explain(&g, 0, &[(Rows, m)], &dev).unwrap().has_fallbacks());
        }
    }
}

#[test]
fn cuda_picked_prefill_selection() {
    let cuda = cuda_platform();
    let cases: [(&str, bool, u64, Compute, &[&str]); 7] = [
        (
            "trellis_mix_pmcgx",
            true,
            512,
            Compute::Bf16,
            &["ptr_group", "ptr_prep", "ptr_pre8_pmcgx_t"],
        ),
        (
            "trellis_mix_pmcgx",
            true,
            2048,
            Compute::Bf16,
            &["ptr_group", "ptr_prep", "ptr_pre16_pmcgx_t"],
        ),
        (
            "trellis_mix_pmcgx",
            true,
            2048,
            Compute::Exact,
            &["ptr_group", "ptr_pf4_pmcgx_t"],
        ),
        (
            "trellis_k3_pmcgx",
            true,
            512,
            Compute::Bf16,
            &["ptr_group", "ptr_prep", "ptr_pre8_t"],
        ),
        (
            "trellis_k4_pmcgx",
            true,
            2048,
            Compute::Bf16,
            &["ptr_group", "ptr_prep", "ptr_pre16_k4_t"],
        ),
        (
            "trellis_mix_pmcgx",
            false,
            512,
            Compute::Bf16,
            &["ptr_group", "ptr_prep", "ptr_pre8_gen"],
        ),
        (
            "trellis_mix",
            true,
            2048,
            Compute::Bf16,
            &["ptr_group", "ptr_prep", "ptr_pre16_gen"],
        ),
    ];
    for (fname, turned, m, compute, want_entries) in cases {
        let g = picked_trellis([128, 8, 2304, 1152], turned, true, 0);
        let form = named(fname).unwrap();
        let dev = Device::default()
            .on(cuda.clone())
            .with_compute(compute)
            .pinned(Pins::default().pin("w", form));
        let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
        let entries: Vec<&str> = plan
            .steps
            .iter()
            .filter(|s| s.rule.starts_with("picked_trellis"))
            .filter_map(|s| match s.kernel.source() {
                Source::Fixed { entry, .. } => Some(entry),
                _ => None,
            })
            .collect();
        assert_eq!(
            entries, want_entries,
            "{fname} turned={turned} m={m} compute={compute:?}"
        );
        let r = explain(&g, 0, &[(Rows, m)], &dev).unwrap();
        assert!(!r.has_fallbacks(), "{fname} m={m}: {}", r.format(10));
    }
}

#[test]
fn cuda_prefill_sm_fallback() {
    let form = named("trellis_mix_pmcgx").unwrap();
    let g = picked_trellis([128, 8, 2304, 1152], true, true, 0);
    for arch in ["sm_80", "sm_89"] {
        let dev = Device::default()
            .on(cuda_arch(arch, false))
            .with_compute(Compute::Bf16)
            .pinned(Pins::default().pin("w", form));
        let plan = lower(&g, 0, &[(Rows, 2048)], &dev).unwrap();
        let entries: Vec<&str> = plan
            .steps
            .iter()
            .filter(|s| s.rule.starts_with("picked_trellis"))
            .filter_map(|s| match s.kernel.source() {
                Source::Fixed { entry, .. } => Some(entry),
                _ => None,
            })
            .collect();
        assert_eq!(entries, vec!["ptr_group", "ptr_pf4_pmcgx_t"], "arch={arch}");
    }
}

#[test]
fn cuda_prefill_exact_override() {
    let cuda = cuda_platform();
    let form = named("trellis_mix_pmcgx").unwrap();
    let mut g = picked_softcap_graph([128, 8, 2304, 1152], true, 3, 25.0);
    let mm_idx = g
        .nodes
        .iter()
        .position(|n| n.op == Op::Matmul)
        .expect("missing Matmul");
    let mm_id = NodeId(mm_idx as u32);
    g.regions.push(Region {
        kind: Composite::Layer,
        start: mm_id,
        end: NodeId(mm_id.0 + 1),
        inputs: g.nodes[mm_idx].args.clone(),
        outputs: vec![mm_id],
    });
    let recipe = Recipe {
        pins: Pins::default().pin("w", form),
        compute: Compute::Bf16,
        scoped: vec![Scoped {
            at: "layer.0".into(),
            compute: Some(Compute::Exact),
            ..Scoped::default()
        }],
        ..Recipe::default()
    };
    let dev = Device::default().on(cuda).with(&recipe);
    let plan = lower(&g, 0, &[(Rows, 2048)], &dev).unwrap();
    assert!(
        !plan
            .steps
            .iter()
            .any(|s| s.rule == "picked_trellis_prefill"),
        "per-Matmul Exact override inside Bf16 graph must skip picked_trellis_prefill"
    );
}

fn moe_mix_graph(experts: u64, top_k: u64, mix_axis: u32, bf16_x: bool, bf16_w: bool) -> Graph {
    let mut g = picked_trellis([experts, top_k, 128, 128], true, true, 0);
    let up_out = g.entries[0].outputs[0].node;
    let ty = g.nodes[up_out.0 as usize].ty.clone();
    let w_base = g.weights.len() as u32;
    let template = g.weights[..3].to_vec();
    for seg in ["gate", "down"] {
        g.weights.extend(template.iter().cloned().map(|mut w| {
            w.path.push(PathSeg::Field(seg.into()));
            w
        }));
    }
    let (r, tk, d) = (
        DimExpr::from(Rows),
        DimExpr::Const(top_k),
        DimExpr::Const(128),
    );
    let row = |g: &mut Graph, st: Stage, args: Vec<NodeId>, t: TensorType| {
        push_node(g, Op::Row(Row(vec![st])), args, t)
    };
    let proj = |g: &mut Graph, src: NodeId, off: u32| {
        let mut pick = |k: u32, sh: Vec<DimExpr>| {
            let wty = g.weights[(off + k) as usize].ty.clone();
            let wn = push_node(g, Op::Weight(off + k), vec![], wty);
            push_node(
                g,
                Op::Select(tessera_graph::Select::Gather),
                vec![wn, NodeId(1)],
                TensorType::new(sh, DType::F32),
            )
        };
        let wp = pick(0, vec![r.clone(), tk.clone(), d.clone(), d.clone()]);
        let sup = pick(1, vec![r.clone(), tk.clone(), d.clone()]);
        let svp = pick(2, vec![r.clone(), tk.clone(), d.clone()]);
        let sc = row(g, Stage::Mul, vec![src, sup], ty.clone());
        let ht = row(g, Stage::Hadamard { block: 128 }, vec![sc], ty.clone());
        let mm = push_node(g, Op::Matmul, vec![ht, wp], ty.clone());
        let yh = row(g, Stage::Hadamard { block: 128 }, vec![mm], ty.clone());
        row(g, Stage::Mul, vec![yh, svp], ty.clone())
    };
    let x_bc = g
        .nodes
        .iter()
        .find(|n| matches!(&n.op, Op::Row(r) if r.0 == [Stage::Mul]))
        .unwrap()
        .args[0];
    let gate = proj(&mut g, x_bc, w_base);
    let gate_s = row(&mut g, Stage::Act(Act::Silu), vec![gate], ty.clone());
    let gated = row(&mut g, Stage::Mul, vec![gate_s, up_out], ty.clone());
    let down = proj(&mut g, gated, w_base + 3);
    let w_shape = if mix_axis == 0 {
        vec![r.clone()]
    } else {
        vec![r.clone(), tk.clone()]
    };
    let out_shape = if mix_axis == 0 {
        vec![tk, d]
    } else {
        vec![r, d]
    };
    let w_ty = TensorType::new(w_shape, DType::F32);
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
    if bf16_w {
        wm = row(&mut g, Stage::Scale(1.0), vec![wm], w_ty);
    }
    let mix = push_node(
        &mut g,
        Op::Mix(mix_axis),
        vec![down, wm],
        TensorType::new(out_shape, DType::F32),
    );
    if bf16_x {
        // Insert activation op so BF16 pin narrows x.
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
    } else {
        g.entries[0].outputs[0].node = mix;
    }
    g
}

#[test]
fn cuda_prefill_mix_axis0() {
    let cuda = cuda_platform();
    let form = named("trellis_mix_pmcgx").unwrap();
    let pins = Pins::default()
        .pin("w", form)
        .pin("w.gate", form)
        .pin("w.down", form);
    let dev = Device::default()
        .on(cuda.clone())
        .with_compute(Compute::Bf16)
        .pinned(pins.clone());
    let plan = lower(
        &moe_mix_graph(8, 4, 0, false, false),
        0,
        &[(Rows, 512)],
        &dev,
    )
    .unwrap();
    let last_rule = plan.steps.last().unwrap().rule;
    assert_ne!(last_rule, "picked_trellis_prefill");
    assert_ne!(last_rule, "picked_trellis_moe_prefill");

    let dev_pf = Device::default().on(cuda).with(&Recipe {
        pins,
        compute: Compute::Bf16,
        favor: Some("picked_trellis_prefill".into()),
        ..Recipe::default()
    });
    // Positive Mix(1) fuses down+Mix and reports Order::Any.
    let plan1 = lower(
        &moe_mix_graph(8, 4, 1, false, false),
        0,
        &[(Rows, 512)],
        &dev_pf,
    )
    .unwrap();
    assert_eq!(plan1.steps.last().unwrap().rule, "picked_trellis_prefill");
    assert_eq!(
        plan1.steps.last().unwrap().kernel.order(),
        tessera_graph::Order::Any
    );
    use tessera_graph::Order::{Any, PerConfig};
    let orders: Vec<_> = plan1
        .steps
        .iter()
        .filter(|s| s.rule == "picked_trellis_prefill" && s.kernel.name().contains("picked_pre"))
        .map(|s| s.kernel.order())
        .collect();
    assert_eq!(orders, vec![PerConfig, PerConfig, Any]);

    let bf_pins = |f| {
        let mut p = Pins::default()
            .pin("w", f)
            .pin("w.gate", f)
            .pin("w.down", f);
        (p.activations, p.outputs) = (BF16_FORM, BF16_FORM);
        p
    };
    let dev_bf = Device::default().on(cuda_platform()).with(&Recipe {
        pins: bf_pins(form),
        compute: Compute::Bf16,
        favor: Some("picked_trellis_prefill".into()),
        ..Recipe::default()
    });
    for bf_w in [false, true] {
        let p = lower(
            &moe_mix_graph(8, 4, 1, true, bf_w),
            0,
            &[(Rows, 512)],
            &dev_bf,
        )
        .unwrap();
        assert_eq!(p.steps.last().unwrap().rule, "picked_trellis_prefill");
        assert!(
            p.steps
                .iter()
                .any(|s| s.rule == "picked_trellis_prefill" && s.kernel.order() == Any)
        );
        assert!(p.steps.iter().any(|s| matches!(
            s.kernel.source(),
            Source::Fixed { entry, .. } if entry.ends_with("_mwb")
        )));
    }

    // GPU 512-term F32 accum and parent-override isolation check.
    let Some((base_settings, platform)) = cuda_gpu() else {
        return;
    };
    if platform.row.as_ref().is_none_or(|r| r.mxfp8_tile.is_none()) {
        return;
    }
    let dir = tessera_testkit::scratch(&format!("trellis-r2-iso-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    for p in [
        "ptr_prep",
        "ptr_prep2",
        "ptr_prep_f16",
        "ptr_prep2_f16",
        "ptr_pre8_t",
        "ptr_pre16_t",
        "ptr_pre8_pmcgx_t",
        "ptr_pre16_pmcgx_t",
        "ptr_pre8_k4_t",
        "ptr_pre16_k4_t",
        "ptr_pre8_gen",
        "ptr_pre16_gen",
    ] {
        std::fs::write(dir.join(format!("{p}.cu")), "INVALID;").unwrap();
        std::fs::write(dir.join(format!("{p}.launch.toml")), "threads = 999999\n").unwrap();
    }
    let mut settings = base_settings;
    settings.kernels = Some(dir.clone());
    let (experts, m, form_k3) = (4usize, 2usize, named("trellis_k3_pmcgx").unwrap());
    let mut rng = Noise(0xF32A_CC51);
    let ws: Vec<Vec<u8>> = (0..3)
        .map(|_| {
            let e: Vec<u8> = (0..experts * 128 * 128 * 3 / 8)
                .map(|_| (rng.word() & 0xFF) as u8)
                .collect();
            trellis::packed(128, 128, 1, &e)
        })
        .collect();
    let ones = Tensor::f32(vec![experts, 128], vec![1.0; experts * 128]);
    let ref_w: Vec<Tensor> = ws
        .iter()
        .flat_map(|w| {
            [
                Tensor::f32(vec![experts, 128, 128], form_k3.unpack_all(w)),
                ones.clone(),
                ones.clone(),
            ]
        })
        .collect();
    let x_in = Tensor::f32(
        vec![m, 128],
        (0..m * 128)
            .map(|i| 0.5 + 0.005 * (i % 128) as f32)
            .collect(),
    );
    let dev_gpu = Device::default().on(platform).with(&Recipe {
        pins: bf_pins(form_k3),
        compute: Compute::Bf16,
        favor: Some("picked_trellis_prefill".into()),
        ..Recipe::default()
    });
    let run_mix = |top_k: usize| -> Vec<f32> {
        let plan = lower(
            &moe_mix_graph(experts as u64, top_k as u64, 1, true, true),
            0,
            &[(Rows, m as u64)],
            &dev_gpu,
        )
        .unwrap();
        let entries: Vec<&str> = plan
            .steps
            .iter()
            .filter_map(|s| match s.kernel.source() {
                Source::Fixed { entry, .. } => Some(entry),
                _ => None,
            })
            .collect();
        for pat in ["ptr_prep2_bf16", "_yb", "_ob", "_mwb", "ptr_cast_bf16"] {
            assert!(
                entries.iter().any(|e| e.ends_with(pat)),
                "{pat} in {entries:?}"
            );
        }
        assert!(!plan.steps.iter().any(|s| s.rule == "mean"), "{entries:?}");
        let mut runner = open(plan, &settings).unwrap();
        for (i, w) in ws.iter().enumerate() {
            runner
                .load_weight((i * 3) as u32, &Weight::Packed(form_k3, w.clone()))
                .unwrap();
            runner.load((i * 3 + 1) as u32, ones.view()).unwrap();
            runner.load((i * 3 + 2) as u32, ones.view()).unwrap();
        }
        let inputs = [
            x_in.clone(),
            Tensor::u32(vec![m, top_k], vec![0u32; m * top_k]),
            Tensor::f32(vec![m, top_k], vec![1.0 / top_k as f32; m * top_k]),
        ];
        let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
        runner
            .run(&views)
            .unwrap()
            .remove(0)
            .floats()
            .unwrap()
            .to_vec()
    };
    let (got_64, got_512) = (run_mix(64), run_mix(512));
    let peak = got_64.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    assert!(
        peak > 0.25
            && cosine_f32(&got_512, &got_64) >= 0.9999
            && max_abs_diff(&got_512, &got_64) < 0.015 * peak
    );
    let want = run(
        &moe_mix_graph(experts as u64, 2, 1, true, true),
        &ref_w,
        0,
        &[
            x_in,
            Tensor::u32(vec![m, 2], vec![0u32; m * 2]),
            Tensor::f32(vec![m, 2], vec![0.5; m * 2]),
        ],
    )
    .unwrap();
    let want_v = want[0].floats().unwrap();
    let ratio = (got_512.iter().map(|v| v * v).sum::<f32>()
        / want_v.iter().map(|v| v * v).sum::<f32>())
    .sqrt();
    assert!(cosine_f32(&got_512, want_v) >= 0.999 && (0.92..=1.08).contains(&ratio));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cuda_picked_trellis_parity() {
    let Some((settings, platform)) = cuda_gpu() else {
        return;
    };
    let mut rng = Noise(0xC0DA_91C3);
    let mix_w = [2u32, 3, 4, 3, 2, 4, 3, 4];
    let cases = [
        ("trellis_k2_pmcgx", None, true, true, 0u32, 1u32, 1u64),
        ("trellis_k3_pmcgx", None, true, false, 1, 2, 4),
        ("trellis_k4_pmcgx", None, true, true, 2, 1, 1),
        ("trellis_mix_pmcgx", Some(&mix_w[..]), true, true, 0, 1, 1),
        ("trellis_mix_pmcgx", Some(&mix_w[..]), true, false, 1, 2, 4),
        ("trellis_mix_pmcgx", Some(&mix_w[..]), true, true, 2, 1, 4),
        ("trellis_mix_pmcgx", Some(&mix_w[..]), false, true, 0, 1, 2),
        ("trellis_mix", Some(&mix_w[..]), true, true, 0, 1, 1),
        ("trellis_mix_mul1", Some(&mix_w[..]), true, true, 0, 2, 2),
        ("trellis_mix_pmcgx", Some(&mix_w[..]), true, true, 0, 1, 64),
        ("trellis_mix_pmcgx", Some(&mix_w[..]), true, false, 2, 2, 72),
    ];
    for (fname, widths, turned, repeat, post, side, m) in cases {
        let g = picked_trellis(
            [EXPERTS, TOP_K, INP, OUT].map(|d| d as u64),
            turned,
            repeat,
            post,
        );
        let form = named(fname).unwrap();
        let bytes = pack_weights(fname, widths, side, &mut rng);
        let mut ref_w = vec![Tensor::f32(
            vec![EXPERTS, OUT, INP],
            form.unpack_all(&bytes),
        )];
        let mut extra_w = Vec::new();
        if turned {
            extra_w.push(rand_tensor(vec![EXPERTS, INP], &mut rng));
            extra_w.push(rand_tensor(vec![EXPERTS, OUT], &mut rng));
        }
        if post == 1 {
            extra_w.push(rand_tensor(vec![OUT], &mut rng));
        }
        ref_w.extend(extra_w.iter().cloned());

        let (ms, x_shape) = (
            m as usize,
            if repeat {
                vec![m as usize, INP]
            } else {
                vec![m as usize, TOP_K, INP]
            },
        );
        let ids: Vec<u32> = (0..ms * TOP_K).map(|i| (i % EXPERTS) as u32).collect();
        let mut inputs = vec![
            rand_tensor(x_shape, &mut rng),
            Tensor::u32(vec![ms, TOP_K], ids),
        ];
        if post == 2 {
            inputs.push(rand_tensor(vec![ms, TOP_K, OUT], &mut rng));
        }
        let want = run(&g, &ref_w, 0, &inputs).unwrap();
        let packed = Weight::Packed(form, bytes);
        let env = GpuEnv {
            platform: &platform,
            settings: &settings,
            compute: Compute::Exact,
        };
        let got = run_gpu(&env, &g, m, &packed, &extra_w, &inputs, false);
        let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
        let diff = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
        assert!(
            cos >= 0.9999,
            "{fname} turned={turned} post={post} side={side} m={m}: cos={cos} max_abs={diff}"
        );
        if fname == "trellis_mix_pmcgx" && post == 0 {
            let got_bf = run_gpu(&env, &g, m, &packed, &extra_w, &inputs, true);
            let want_bf = BF16_FORM.roundtrip(want[0].floats().unwrap());
            assert!(
                cosine_f32(got_bf.floats().unwrap(), &want_bf) >= 0.9999,
                "{fname} bf16"
            );
        }
    }
    let form = named("trellis_mix_pmcgx").unwrap();
    let bytes = pack_weights("trellis_mix_pmcgx", Some(&mix_w[..]), 1, &mut rng);
    let packed = Weight::Packed(form, bytes.clone());
    let extra_w = vec![
        rand_tensor(vec![EXPERTS, INP], &mut rng),
        rand_tensor(vec![EXPERTS, OUT], &mut rng),
    ];
    let mut ref_w = vec![Tensor::f32(
        vec![EXPERTS, OUT, INP],
        form.unpack_all(&bytes),
    )];
    ref_w.extend(extra_w.iter().cloned());
    for (post, cap, m, compute, min_cos) in [
        (3u32, 25.0f32, 1u64, Compute::Exact, 0.9999f32),
        (3, 15.0, 64, Compute::Exact, 0.9999),
        (3, 15.0, 64, Compute::Bf16, 0.995),
        (3, 15.0, 200, Compute::Bf16, 0.995),
        (4, 4.0, 1, Compute::Exact, 0.9999),
        (4, 6.5, 4, Compute::Exact, 0.9999),
        (4, 5.0, 8, Compute::Exact, 0.9999),
        (4, 4.0, 65, Compute::Exact, 0.9999),
        (4, 4.0, 65, Compute::Bf16, 0.995),
        (4, 4.0, 205, Compute::Bf16, 0.995),
    ] {
        let g = picked_softcap_graph(
            [EXPERTS, TOP_K, INP, OUT].map(|d| d as u64),
            true,
            post,
            cap,
        );
        let ms = m as usize;
        let ids: Vec<u32> = (0..ms * TOP_K).map(|i| (i % EXPERTS) as u32).collect();
        let mut inputs = vec![
            rand_tensor(vec![ms, INP], &mut rng),
            Tensor::u32(vec![ms, TOP_K], ids),
        ];
        if post == 4 {
            inputs.push(rand_tensor(vec![ms, TOP_K, OUT], &mut rng));
        }
        let want = run(&g, &ref_w, 0, &inputs).unwrap();
        let env = GpuEnv {
            platform: &platform,
            settings: &settings,
            compute,
        };
        let got = run_gpu(&env, &g, m, &packed, &extra_w, &inputs, false);
        let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
        let diff = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
        assert!(
            cos >= min_cos,
            "softcap post={post} cap={cap} m={m} compute={compute:?}: cos={cos} max_abs={diff}"
        );
    }

    // Cover bm=8 (ptr_pf1_*): count=16, m=8 -> rows=32.
    let f32_env = GpuEnv {
        platform: &platform,
        settings: &settings,
        compute: Compute::Exact,
    };
    const PF1_EXPERTS: usize = 16;
    let mix16 = [2u32, 3, 4, 3, 2, 4, 3, 4, 3, 2, 4, 2, 3, 4, 2, 3];
    let pf1_cases = [
        (
            "trellis_mix_pmcgx",
            Some(&mix16[..]),
            true,
            0u32,
            "ptr_pf1_pmcgx_t",
        ),
        (
            "trellis_mix_pmcgx",
            Some(&mix16[..]),
            false,
            2,
            "ptr_pf1_pmcgx_t",
        ),
        (
            "trellis_mix_pmcgx",
            Some(&mix16[..]),
            true,
            4,
            "ptr_pf1_pmcgx_t",
        ),
        ("trellis_k3_pmcgx", None, true, 0, "ptr_pf1_t"),
        ("trellis_k4_pmcgx", None, true, 0, "ptr_pf1_k4_t"),
        ("trellis_mix", Some(&mix16[..]), true, 0, "ptr_pf1_gen"),
    ];
    for (fname, widths, repeat, post, want_entry) in pf1_cases {
        let dims = [PF1_EXPERTS, TOP_K, INP, OUT].map(|d| d as u64);
        let g = if post == 4 {
            picked_softcap_graph(dims, repeat, 4, 5.0)
        } else {
            picked_trellis(dims, true, repeat, post)
        };
        let form = named(fname).unwrap();
        let bytes = pack_weights_n(PF1_EXPERTS, fname, widths, 1, &mut rng);
        let mut ref_w = vec![Tensor::f32(
            vec![PF1_EXPERTS, OUT, INP],
            form.unpack_all(&bytes),
        )];
        let extra_w = vec![
            rand_tensor(vec![PF1_EXPERTS, INP], &mut rng),
            rand_tensor(vec![PF1_EXPERTS, OUT], &mut rng),
        ];
        ref_w.extend(extra_w.iter().cloned());
        let ms = 8usize;
        let x_shape = if repeat {
            vec![ms, INP]
        } else {
            vec![ms, TOP_K, INP]
        };
        let ids: Vec<u32> = (0..ms * TOP_K).map(|i| (i % PF1_EXPERTS) as u32).collect();
        let mut inputs = vec![
            rand_tensor(x_shape, &mut rng),
            Tensor::u32(vec![ms, TOP_K], ids),
        ];
        if matches!(post, 2 | 4) {
            inputs.push(rand_tensor(vec![ms, TOP_K, OUT], &mut rng));
        }
        let want = run(&g, &ref_w, 0, &inputs).unwrap();
        let packed = Weight::Packed(form, bytes);
        let got = run_gpu_expect(
            &f32_env,
            &g,
            (ms as u64, false, Some(want_entry)),
            &packed,
            &extra_w,
            &inputs,
        );
        let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
        let diff = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
        assert!(
            cos >= 0.9999,
            "pf1 {fname} post={post}: cos={cos} max_abs={diff}"
        );
        if fname == "trellis_mix_pmcgx" && post == 0 {
            let got_bf = run_gpu_expect(
                &f32_env,
                &g,
                (ms as u64, true, Some(want_entry)),
                &packed,
                &extra_w,
                &inputs,
            );
            let want_bf = BF16_FORM.roundtrip(want[0].floats().unwrap());
            let cos_bf = cosine_f32(got_bf.floats().unwrap(), &want_bf);
            assert!(cos_bf >= 0.9999, "pf1 {fname} bf16: cos={cos_bf}");
        }
    }
}

#[test]
fn cuda_picked_group_shared() {
    let cuda = cuda_platform();
    let form = named("trellis_mix_pmcgx").unwrap();
    let mut g = picked_trellis([128, 8, 2304, 1152], true, true, 0);
    let first_out = g.entries[0].outputs[0].node;
    let ty = g.nodes[first_out.0 as usize].ty.clone();
    // Duplicate picked_trellis sharing x and ids inputs.
    let w_idx = g.weights.len() as u32;
    for i in 0..3 {
        let mut w = g.weights[i].clone();
        w.path.push(PathSeg::Field("2".into()));
        g.weights.push(w);
    }
    let orig_len = g.nodes.len();
    let mut remap = vec![NodeId(0); orig_len];
    for i in 0..orig_len {
        let n = g.nodes[i].clone();
        if matches!(n.op, Op::Input { .. }) {
            remap[i] = NodeId(i as u32);
        } else {
            let op = match n.op {
                Op::Weight(k) => Op::Weight(k + w_idx),
                other => other,
            };
            let args = n.args.iter().map(|a| remap[a.0 as usize]).collect();
            remap[i] = push_node(&mut g, op, args, n.ty);
        }
    }
    let second_out = remap[first_out.0 as usize];
    g.entries[0].outputs[0].node = push_node(
        &mut g,
        Op::Row(Row(vec![Stage::Add])),
        vec![first_out, second_out],
        ty,
    );
    let dev = Device::default()
        .on(cuda)
        .pinned(Pins::default().pin("w", form).pin("w.2", form));
    let plan = lower(&g, 0, &[(Rows, 8)], &dev).unwrap();
    let is_grp = |s: &tessera_lower::Step| s.kernel.name() == "picked_trellis_group";
    assert_eq!(plan.steps.iter().filter(|s| is_grp(s)).count(), 1);
    assert_eq!(
        plan.steps
            .iter()
            .filter(|s| s.rule == "picked_trellis" && !is_grp(s))
            .count(),
        2
    );
}
