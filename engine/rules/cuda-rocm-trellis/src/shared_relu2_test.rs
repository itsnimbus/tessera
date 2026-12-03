use super::shared_relu2::shared_relu2_source;
use tessera_gpukit::Limits;
use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::{Asked, Platform};
use tessera_graph::DimName::Rows;
use tessera_graph::{
    Act, DType, Dim, DimExpr, F16, Graph, MoeShard, NodeId, Numerics, Op, Parts, PathSeg, Row,
    Stage, TensorType, Weight as GraphWeight, shard_mode,
};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{BF16_FORM, F32_FORM, named};
use tessera_lower::{Cluster, Compute, Device, Pins, Plan, Site, Source, Weight, ZoneKind, lower};
use tessera_mem::trellis;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::{linear, moe_routed, push_node, with_bf16_x};
use tessera_testkit::{Noise, cosine_f32, x_pair};

fn plat(arch: &str, gb: usize) -> Platform {
    let mut limits = Limits::assumed();
    limits.group_bytes = gb;
    Platform::new(Asked {
        backend: "cuda",
        arch: arch.into(),
        name: arch.into(),
        driver: String::new(),
        limits,
        units: 48,
        bandwidth: 251e9,
        integrated: arch.starts_with("sm_121"),
        memory: 32 << 30,
    })
}

fn push_r2(g: &mut Graph, x: NodeId, ty: TensorType) -> NodeId {
    let relu = Op::Row(Row(vec![Stage::Act(Act::Relu)]));
    let r = push_node(g, relu, vec![x], ty.clone());
    push_node(g, Op::Row(Row(vec![Stage::Mul])), vec![r, r], ty)
}

fn add_w(g: &mut Graph, name: &str, dims: Vec<DimExpr>) -> NodeId {
    let (ty, idx) = (TensorType::new(dims, DType::F32), g.weights.len() as u32);
    g.weights.push(GraphWeight {
        path: vec![PathSeg::Field(name.into())],
        ty: ty.clone(),
    });
    push_node(g, Op::Weight(idx), Vec::new(), ty)
}

fn r2_graph(k: u64, h: u64, dn: bool) -> Graph {
    let mut g = linear(&[Dim::bounded(Rows, 4096)], k, h);
    let up = g.entries[0].outputs[0].node;
    let h_ty = g.nodes[up.0 as usize].ty.clone();
    let sq = push_r2(&mut g, up, h_ty.clone());
    if dn {
        let x_ty = g.entries[0].inputs[0].ty.clone();
        let w = add_w(
            &mut g,
            "down",
            vec![x_ty.shape.0[1].clone(), h_ty.shape.0[1].clone()],
        );
        g.entries[0].outputs[0].node = push_node(&mut g, Op::Matmul, vec![sq, w], x_ty);
    } else {
        g.entries[0].outputs[0].node = sq;
    }
    g
}

fn ergo_graph(hid: u64, sffn: u64, ffn: u64) -> Graph {
    let mut g = moe_routed(&[Dim::bounded(Rows, 4096)], [8, 2, hid, ffn], true);
    let (h, routed, h_ty) = (
        NodeId(0),
        g.entries[0].outputs[0].node,
        g.nodes[0].ty.clone(),
    );
    let (r, hd, sd) = (
        h_ty.shape.0[0].clone(),
        h_ty.shape.0[1].clone(),
        DimExpr::Const(sffn),
    );
    let s_ty = TensorType::new(vec![r, sd.clone()], DType::F32);
    let w_su = add_w(&mut g, "shared_up", vec![sd.clone(), hd.clone()]);
    let w_sd = add_w(&mut g, "shared_down", vec![hd.clone(), sd]);
    let w_sn = add_w(&mut g, "shared_norm", vec![hd]);
    let sh_up = push_node(&mut g, Op::Matmul, vec![h, w_su], s_ty.clone());
    let sh_mid = push_r2(&mut g, sh_up, s_ty);
    let sh_dn = push_node(&mut g, Op::Matmul, vec![sh_mid, w_sd], h_ty.clone());
    let norm = Op::Row(Row(vec![Stage::RmsNorm { eps: 1e-6 }]));
    let sh_n = push_node(&mut g, norm, vec![sh_dn, w_sn], h_ty.clone());
    for id in [sh_up, sh_dn, sh_n] {
        g.nodes[id.0 as usize].numerics = Some(Numerics::default());
    }
    let add = Op::Row(Row(vec![Stage::Add]));
    g.entries[0].outputs[0].node = push_node(&mut g, add, vec![routed, sh_n], h_ty);
    g
}

fn opt_bf(g: Graph, bf: bool) -> Graph {
    if bf { with_bf16_x(g) } else { g }
}

fn check_ergo(hid: u64, sffn: u64, ffn: u64, ms: &[u64], bfs: &[bool]) {
    let mul1 = named("trellis_k4_mul1_rot").unwrap();
    let (base, parts) = (ergo_graph(hid, sffn, ffn), Parts::even(4));
    let mesh = Device::default().on(plat("sm_121a", 96 * 1024));
    let mesh = mesh.zoned(Cluster::mesh(4, ZoneKind::Gpu));
    let mesh = mesh.ranked(vec![0, 1, 2, 3]).as_rank(0);
    for moe in [MoeShard::Tp, MoeShard::Ep] {
        let sh = shard_mode(&base, &parts, &|_, _, _, _| true, moe).unwrap();
        let sh = sh.graph.wired(DType::F32);
        for &bf in bfs {
            let g = opt_bf(sh.clone(), bf);
            let mut pins = Pins::all(BF16_FORM)
                .pin("shared_up", mul1)
                .pin("shared_down", mul1);
            if bf {
                pins = pins.site(Site::Matmul, BF16_FORM).outputs(BF16_FORM);
            }
            for comp in [Compute::Exact, Compute::Bf16] {
                let dev = mesh.clone().pinned(pins.clone()).with_compute(comp);
                for &m in ms {
                    let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
                    assert!(plan.steps.iter().any(|s| s.rule == "trellis_shared_relu2"));
                    assert!(plan.steps.iter().all(|s| s.rule != "trellis_mma"));
                    let ks: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
                    let (a, b) = if m < 32 {
                        ("trellis_sr2_up_rot", "trellis_sr2_dn_prerot")
                    } else {
                        ("trellis_sr2_pre_up_rot", "trellis_sr2_pre_dn")
                    };
                    assert!(ks.iter().any(|k| k.starts_with(a)));
                    assert!(ks.iter().any(|k| k.starts_with(b)));
                }
            }
        }
    }
}

fn sr2_steps(g: &Graph, m: u64, dev: &Device) -> Vec<(String, String, usize, bool)> {
    let plan = lower(g, 0, &[(Rows, m)], dev).unwrap();
    let mut out = Vec::new();
    for s in &plan.steps {
        if let Source::Fixed { text, entry } = s.kernel.source()
            && s.rule == "trellis_shared_relu2"
            && entry.starts_with("dtr_sr2_")
        {
            let (n, t) = (s.kernel.needs(), text[Backend::Cuda].into());
            out.push((entry.into(), t, n.group_bytes, n.mxfp8_tile));
        }
    }
    out
}

fn check_defs_and_needs() {
    let (mul1, sm121) = (
        named("trellis_k4_mul1_rot").unwrap(),
        plat("sm_121a", 96 * 1024),
    );
    for dn in [false, true] {
        let (g, p0) = (r2_graph(1024, 256, dn), Pins::all(mul1));
        let p1 = p0.clone().site(Site::Matmul, BF16_FORM);
        let p2 = p0.clone().activations(BF16_FORM);
        let p3 = p2.clone().outputs(BF16_FORM);
        for (pins, flags) in [
            (p0, [false; 3]),
            (p1, [true, false, false]),
            (p2.site(Site::Matmul, F32_FORM), [true, dn, false]),
            (p3, [true, dn, !dn]),
        ] {
            let d = Device::default().on(sm121.clone()).pinned(pins);
            let dev = d.favoring("trellis_shared_relu2");
            for m in [1u64, 64] {
                let s = &sr2_steps(&g, m, &dev)[0].1;
                let got = ["SR2_RELU_BF16 1", "SR2_SQ_BF16 1", "Y_BF16 1"].map(|k| s.contains(k));
                assert_eq!(got, flags, "dn={dn} m={m}");
            }
        }
    }
    let (g1, g2) = (r2_graph(128, 128, true), r2_graph(1024, 256, true));
    let d121 = Device::default().on(sm121.clone()).pinned(Pins::all(mul1));
    let g_gb10 = r2_graph(8192, 2048, true);
    for m in [1u64, 4, 5, 8] {
        let p_gb10 = lower(&g_gb10, 0, &[(Rows, m)], &d121).unwrap();
        let ks: Vec<_> = p_gb10
            .steps
            .iter()
            .filter(|s| s.rule == "trellis_shared_relu2")
            .collect();
        assert_eq!(ks.len(), 2, "expected fused up+dn for m={m}");
        assert_eq!(ks[0].launches()[0].args[9], tessera_lower::Arg::count(15));
        assert_eq!(ks[1].launches()[0].args[9], tessera_lower::Arg::count(4));
    }
    for (gpu, comp, mx8) in [
        (sm121.clone(), Compute::Bf16, true),
        (sm121, Compute::Exact, false),
        (plat("sm_89", 48 * 1024), Compute::Bf16, false),
    ] {
        let dev = Device::default().on(gpu).pinned(Pins::all(mul1));
        let dev = dev.with_compute(comp);
        for (g, m) in [
            (&g1, 1u64),
            (&g2, 1),
            (&g2, 32),
            (&g2, 64),
            (&g2, 200),
            (&g2, 256),
        ] {
            for (e, src, smem, nmx) in sr2_steps(g, m, &dev) {
                let (pre, rot) = (e.starts_with("dtr_sr2_pre_"), e.ends_with('r'));
                let pre_s = match (e.contains("_t4"), e.contains("_t16"), mx8, rot) {
                    (true, _, true, true) => 21_248,
                    (true, _, false, true) => 25_088,
                    (true, _, _, false) => 16_896,
                    (false, false, true, true) => 21_248,
                    (false, false, true, false) => 17_408,
                    (false, false, false, _) => 32_768,
                    (false, true, true, true) => 42_496,
                    (false, true, true, false) => 34_816,
                    (false, true, false, true) => 32_768,
                    (false, true, false, false) => 33_792,
                };
                let want = if pre { pre_s } else { 16_384 };
                assert_eq!((smem, nmx), (want, pre && mx8), "{comp:?} m={m} {e}");
                assert!(!pre || src.contains("DTR_FORCE_FP16 1") == !mx8);
            }
        }
    }
    for gpu in [plat("sm_120a", 96 * 1024), plat("sm_121a", 96 * 1024)] {
        for dn in [false, true] {
            for (m, bf) in [(1, false), (4, true), (32, false), (64, true), (192, true)] {
                parity_plans(&gpu, dn, m, bf);
            }
        }
    }
}

fn parity_plans(gpu: &Platform, dn: bool, m: u64, bf: bool) -> (Graph, Plan, Plan) {
    let mul1 = named("trellis_k4_mul1_rot").unwrap();
    let (base, mut pins) = (r2_graph(512, 256, dn), Pins::all(mul1));
    let g = opt_bf(base.clone(), bf);
    if bf {
        pins = pins.activations(BF16_FORM).site(Site::Matmul, BF16_FORM);
        pins = pins.outputs(BF16_FORM);
    }
    let mut dev = Device::default().on(gpu.clone()).pinned(pins);
    let fav = dev.clone().favoring("trellis_shared_relu2");
    let plan = lower(&g, 0, &[(Rows, m)], &fav).unwrap();
    assert!(plan.steps.iter().any(|s| s.rule == "trellis_shared_relu2"));
    let uplan = loop {
        let p = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
        let mut hit = p
            .steps
            .iter()
            .filter(|s| s.rule == "trellis_shared_relu2")
            .peekable();
        if hit.peek().is_none() {
            break p;
        }
        for s in hit {
            dev = dev.clone().without(s.kernel.name());
        }
    };
    assert!(uplan.steps.iter().all(|s| s.rule != "trellis_shared_relu2"));
    (base, plan, uplan)
}

fn make_mul1(k: usize, n: usize, side: u32, rng: &mut Noise) -> (Vec<u8>, Tensor) {
    let form = named("trellis_k4_mul1_rot").unwrap();
    let codes: Vec<_> = (0..n * k / 2).map(|_| rng.word() as u8).collect();
    let mut b = trellis::packed(k, n, side, &codes);
    b.extend((0..k + n).flat_map(|i| F16::from(0.75 + (i % 7) as f32 / 8.0).0.to_le_bytes()));
    (b.clone(), Tensor::f32(vec![n, k], form.unpack_all(&b)))
}

fn check_cuda_parity() {
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let Some(set) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let probe = linear(&[Dim::bounded(Rows, 256)], 64, 64);
    let p0 = lower(&probe, 0, &[(Rows, 1)], &Device::guess(&set)).unwrap();
    let gpu = open(p0, &set).unwrap().platform();
    let (mul1, mut rng) = (named("trellis_k4_mul1_rot").unwrap(), Noise(0x5A2E_1024));
    for dn in [false, true] {
        let ms = if dn {
            [(1, false), (4, true), (32, false), (64, true)]
        } else {
            [(1, false), (4, true), (64, false), (192, true)]
        };
        for (m, bf) in ms {
            let (base, plan, uplan) = parity_plans(&gpu, dn, m, bf);
            let (b0, w0) = make_mul1(512, 256, 0, &mut rng);
            let (mut ws, mut pk) = (vec![w0], vec![(0u32, Weight::Packed(mul1, b0))]);
            if dn {
                let (b1, w1) = make_mul1(256, 512, 2, &mut rng);
                ws.push(w1);
                pk.push((1, Weight::Packed(mul1, b1)));
            }
            let (xr, xg) = x_pair(m as usize, 512, bf, &mut rng);
            let ry = run(&base, &ws, 0, &[xr]).unwrap().remove(0);
            let eval = |p| {
                let mut r = open(p, &set).unwrap();
                for (i, w) in &pk {
                    r.load_weight(*i, w).unwrap();
                }
                r.run(&[xg.view()]).unwrap().remove(0)
            };
            let (got, unf) = (eval(plan), eval(uplan));
            let (gf, uf) = (got.floats().unwrap(), unf.floats().unwrap());
            let (cu, cr) = (cosine_f32(gf, uf), cosine_f32(gf, ry.floats().unwrap()));
            assert!(cu >= 0.9999 && cr >= 0.999, "{dn} {m} {bf}: {cu} {cr}");
        }
    }
}

#[test]
fn source_entries() {
    let src = shared_relu2_source();
    let want = "SR2_DEC_PAIR(dtr_sr2_up_mul1_t1, SR2_DEC_PAIR(dtr_sr2_r2_mul1_t1, \
                SR2_DEC_PAIR(dtr_sr2_dn_mul1_t1, SR2_PRE_SET(dtr_sr2_pre_mul1_t4, \
                SR2_PRE_SET(dtr_sr2_pre_mul1_t8, SR2_PRE_SET(dtr_sr2_pre_mul1_t16,";
    for sym in want.split_whitespace() {
        assert!(src.contains(sym), "missing {sym}");
    }
}

#[test]
fn ergo_shared_matches() {
    check_ergo(512, 512, 512, &[1, 4, 56, 256], &[false, true]);
    check_ergo(8192, 8192, 2048, &[1, 4, 56, 64, 192, 2048], &[true]);
}

#[test]
fn defs_and_needs() {
    check_defs_and_needs();
}

#[test]
fn cuda_fuse_parity() {
    check_cuda_parity();
}
