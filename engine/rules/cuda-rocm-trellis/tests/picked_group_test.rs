//! Lowering selection and large-bucket parity tests for CUDA `picked_trellis` grouping.

use tessera_cuda_rocm_trellis as _;
use tessera_device_linear as _;
use tessera_gpukit::backend::Backend;
use tessera_graph::DimName::Rows;
use tessera_graph::{
    Act, DType, DimExpr, Graph, NodeId, Op, PathSeg, Port, Role, Row, Stage, TensorType,
};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{BF16_FORM, named};
use tessera_lower::{Compute, Device, Limits, Pins, Platform, Source, Weight, lower};
use tessera_mem::trellis;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::{linear, picked_trellis, push_node};
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

fn cuda_platform() -> Platform {
    let mut plat = Platform {
        backend: "cuda".into(),
        arch: "sm_120".into(),
        name: "NVIDIA sm_120".into(),
        units: 188,
        bandwidth: 1792e9,
        ..Platform::host(Limits {
            group_bytes: 48 * 1024,
            dynamic_group_bytes: 99 * 1024,
            ..Limits::assumed()
        })
    };
    plat.row.as_mut().unwrap().mxfp8_tile = Some([16, 8, 32]);
    plat
}

fn rand_tensor(shape: Vec<usize>, rng: &mut Noise) -> Tensor {
    let len: usize = shape.iter().product();
    let vals = (0..len).map(|_| rng.draw() * 0.5).collect();
    Tensor::f32(shape, vals)
}

#[test]
fn picked_group_default() {
    let form = named("trellis_k3_pmcgx").unwrap();
    let g = picked_trellis([512, 10, 256, 256], true, true, 0);
    let dev = Device::default()
        .on(cuda_platform())
        .with_compute(Compute::Bf16)
        .pinned(Pins::default().pin("w", form));

    for (m, want) in [
        (1u64, vec!["ptr_k3_pmcgx_t"]),
        (3, vec!["ptr_k3_pmcgx_t"]),
        (4, vec!["ptr_group", "ptr_pf1_t"]),
        (8, vec!["ptr_group", "ptr_pf1_t"]),
        (24, vec!["ptr_group", "ptr_pf1_t"]),
    ] {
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
        assert_eq!(entries, want, "512-expert m={m}");
    }
}

#[test]
fn ptr_group_large_buckets() {
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let probe = lower(
        &linear(&[tessera_graph::Dim::bounded(Rows, 64)], 64, 64),
        0,
        &[(Rows, 1)],
        &Device::guess(&settings),
    )
    .unwrap();
    let platform = open(probe, &settings).unwrap().platform();
    let form = named("trellis_k3_pmcgx").unwrap();
    let (k_bits, _) = trellis::parse_form(form.name()).unwrap();
    let mut rng = Noise(0x512E_A771);
    const INP: usize = 128;
    const OUT: usize = 128;
    const TOP_K: usize = 4;
    const M: usize = 16;

    // Cover multi-chunk SMEM and global scratch bucket counts.
    for count in [256usize, 512, 1023, 1024] {
        let g = picked_trellis([count, TOP_K, INP, OUT].map(|d| d as u64), true, true, 0);
        let raw_entries: Vec<u8> = (0..count * OUT * INP * k_bits as usize / 8)
            .map(|_| (rng.word() & 0xFF) as u8)
            .collect();
        let bytes = trellis::packed(INP, OUT, 1, &raw_entries);
        let su = rand_tensor(vec![count, INP], &mut rng);
        let sv = rand_tensor(vec![count, OUT], &mut rng);
        let x = rand_tensor(vec![M, INP], &mut rng);
        // Spread ids across chunks, clustered experts, and boundary buckets.
        let mut ids = Vec::with_capacity(M * TOP_K);
        for i in 0..(M * TOP_K) {
            let e = match i % 5 {
                0 => 0u32,
                1 => 255.min(count - 1) as u32,
                2 => 256.min(count - 1) as u32,
                3 => (count - 1) as u32,
                _ => ((i * 73 + 17) % count) as u32,
            };
            ids.push(e);
        }
        let ids_t = Tensor::u32(vec![M, TOP_K], ids);
        let ref_w = vec![
            Tensor::f32(vec![count, OUT, INP], form.unpack_all(&bytes)),
            su.clone(),
            sv.clone(),
        ];
        let inputs = vec![x, ids_t];
        let want = run(&g, &ref_w, 0, &inputs).unwrap();

        let dev = Device::default()
            .on(platform.clone())
            .with_compute(Compute::Exact)
            .pinned(Pins::default().pin("w", form));
        let plan = lower(&g, 0, &[(Rows, M as u64)], &dev).unwrap();
        assert!(
            plan.steps.iter().any(|s| matches!(
                s.kernel.source(),
                Source::Fixed {
                    entry: "ptr_group",
                    ..
                }
            )),
            "count={count} expected ptr_group"
        );
        let mut runner = open(plan, &settings).unwrap();
        runner.load_weight(0, &Weight::Packed(form, bytes)).unwrap();
        runner.load(1, su.view()).unwrap();
        runner.load(2, sv.view()).unwrap();
        let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
        let got = runner.run(&views).unwrap().remove(0);

        let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
        let diff = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
        assert!(cos >= 0.9999, "count={count}: cos={cos} max_abs={diff}");
    }
}

#[test]
fn cuda_trellis_sw_parity() {
    use tessera_lower::{Kernel, KernelRef, Launch, Shape, Step};
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    const SRC: &str = r#"#include <tessera/1/trellis>
extern "C" __global__ void check_sw(float* out) {
    unsigned int st = blockIdx.x * blockDim.x + threadIdx.x;
    if (st >= 65536u) return;
    using namespace tessera::trellis;
    unsigned int m_pair = decode_pair_f16x2<BOOK_MUL1>(st, st);
    unsigned int g_pair = decode_pair_f16x2<BOOK_MCG>(st, st);
    unsigned int z = st * MUL1;
    unsigned int s = (z & 255u) + ((z >> 8u) & 255u) + ((z >> 16u) & 255u) + (z >> 24u);
    float m_raw = float(1024u + s) * MUL1_SCALE + MUL1_OFFSET;
    unsigned int gx = ((st * MCG) & 0x8FFF8FFFu) ^ 0x3B603B60u;
    float g_raw = half_to_f32(gx & 0xFFFFu) + half_to_f32(gx >> 16u);
    unsigned int pm = st * 16u + (st & 15u);
    unsigned int px = ((pm * MCG) & 0x8FFF8FFFu) ^ 0x3B603B60u;
    unsigned int py = ((pm * PMCG2) & 0x8FFF8FFFu) ^ 0x3B603B60u;
    unsigned int p_pair = decode_pmcgx_f16x2(pm);
    float p_raw = half_to_f32(px & 0xFFFFu) + half_to_f32(py >> 16u);
    float* dst = out + st * 6u;
    dst[0] = f16_to_f32(narrow_f16x2_e4m3_sw(m_pair) & 0xFFFFu);
    dst[1] = narrow_f32_sw(m_raw);
    dst[2] = f16_to_f32(narrow_f16x2_e4m3_sw(g_pair) & 0xFFFFu);
    dst[3] = narrow_f32_sw(g_raw);
    dst[4] = f16_to_f32(narrow_f16x2_e4m3_sw(p_pair) & 0xFFFFu);
    dst[5] = narrow_f32_sw(p_raw);
}
"#;
    #[derive(Debug)]
    struct CheckSw;
    impl Kernel for CheckSw {
        fn name(&self) -> &'static str {
            "check_trellis_e4m3_sw"
        }
        fn source(&self) -> Source {
            Source::cuda(
                tessera_device::flatten_for(tessera_device::Backend::Cuda, "check_sw.cu", SRC),
                "check_sw",
            )
        }
        fn launches(&self, step: &Step) -> Vec<Launch> {
            vec![Launch::plain(step, &[], Shape::Line(65536))]
        }
    }
    let n = 65536usize;
    let g = linear(&[tessera_graph::Dim::bounded(Rows, n as u64)], 1, 6);
    let mut plan = lower(&g, 0, &[(Rows, n as u64)], &Device::guess(&settings)).unwrap();
    let mut step = plan.steps.pop().unwrap();
    step.kernel = KernelRef::new(CheckSw);
    step.reads.clear();
    plan.steps = vec![step];
    let mut runner = open(plan, &settings).unwrap();
    runner
        .load(0, Tensor::f32(vec![6, 1], vec![0.0; 6]).view())
        .unwrap();
    let out = runner
        .run(&[Tensor::f32(vec![n, 1], vec![0.0; n]).view()])
        .unwrap()
        .remove(0);
    let got = out.floats().unwrap();
    assert_eq!(trellis::Codebook::Mul1.weight(167, false), -2.0);
    for st in 0..n as u32 {
        let (base, pm) = (st as usize * 6, st * 16 + (st & 15));
        let refs = [
            trellis::Codebook::Mul1.weight(st, false),
            trellis::Codebook::Mcg.weight(st, false),
            trellis::Codebook::Pmcgx.weight(pm, false),
        ];
        for (k, &want) in refs.iter().enumerate() {
            let (packed, scalar) = (got[base + k * 2], got[base + k * 2 + 1]);
            assert_eq!((packed, scalar), (want, want), "sw book={k} st={st}");
        }
    }
}

fn moe_cancel_graph(bf16_w: bool, with_mix: bool) -> Graph {
    let mut g = picked_trellis([2, 2, 128, 128], true, true, 0);
    let up = g.entries[0].outputs[0].node;
    let ty = g.nodes[up.0 as usize].ty.clone();
    let (wb, tmpl) = (g.weights.len() as u32, g.weights[..3].to_vec());
    for seg in ["gate", "down"] {
        g.weights.extend(tmpl.iter().cloned().map(|mut w| {
            w.path.push(PathSeg::Field(seg.into()));
            w
        }));
    }
    let (r, tk, d) = (DimExpr::from(Rows), DimExpr::Const(2), DimExpr::Const(128));
    let row = |g: &mut Graph, st, args, t| push_node(g, Op::Row(Row(vec![st])), args, t);
    let proj = |g: &mut Graph, src, off: u32| {
        let mut pick = |k: u32, sh| {
            let ty = g.weights[(off + k) as usize].ty.clone();
            let wn = push_node(g, Op::Weight(off + k), vec![], ty);
            let sel = Op::Select(tessera_graph::Select::Gather);
            push_node(g, sel, vec![wn, NodeId(1)], TensorType::new(sh, DType::F32))
        };
        let (wp, sup, svp) = (
            pick(0, vec![r.clone(), tk.clone(), d.clone(), d.clone()]),
            pick(1, vec![r.clone(), tk.clone(), d.clone()]),
            pick(2, vec![r.clone(), tk.clone(), d.clone()]),
        );
        let sc = row(g, Stage::Mul, vec![src, sup], ty.clone());
        let ht = row(g, Stage::Hadamard { block: 128 }, vec![sc], ty.clone());
        let mm = push_node(g, Op::Matmul, vec![ht, wp], ty.clone());
        let yh = row(g, Stage::Hadamard { block: 128 }, vec![mm], ty.clone());
        row(g, Stage::Mul, vec![yh, svp], ty.clone())
    };
    let is_mul = |n: &&tessera_graph::Node| matches!(&n.op, Op::Row(r) if r.0 == [Stage::Mul]);
    let x_bc = g.nodes.iter().find(is_mul).unwrap().args[0];
    let gate = proj(&mut g, x_bc, wb);
    let gs = row(&mut g, Stage::Act(Act::Silu), vec![gate], ty.clone());
    let gu = row(&mut g, Stage::Mul, vec![gs, up], ty.clone());
    let down = proj(&mut g, gu, wb + 3);
    let out = if with_mix {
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
        if bf16_w {
            wm = row(&mut g, Stage::Scale(1.0), vec![wm], w_ty);
        }
        let oty = TensorType::new(vec![r, d], DType::F32);
        push_node(&mut g, Op::Mix(1), vec![down, wm], oty)
    } else {
        down
    };
    let mut xa = g.nodes[0].clone();
    (xa.op, xa.args) = (Op::Row(Row(vec![Stage::Scale(1.0)])), vec![NodeId(0)]);
    g.nodes.insert(2, xa);
    for n in &mut g.nodes[3..] {
        for a in &mut n.args {
            a.0 = if a.0 == 0 {
                2
            } else if a.0 >= 2 {
                a.0 + 1
            } else {
                a.0
            };
        }
    }
    g.entries[0].outputs[0].node = NodeId(out.0 + 1);
    g
}

#[test]
fn cuda_mix_bf16_cancel() {
    // Round BF16 expert outputs before Mix weighting.
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let base_dev = Device::guess(&settings);
    if base_dev
        .platform
        .row
        .as_ref()
        .is_none_or(|r| r.mxfp8_tile.is_none())
    {
        return;
    }
    let (m, form) = (24usize, named("trellis_k3_pmcgx").unwrap());
    let mut rng = Noise(0xBF16_CA4C);
    let ws: Vec<Vec<u8>> = (0..3)
        .map(|_| {
            let e0: Vec<u8> = (0..128 * 128 * 3 / 8).map(|_| rng.word() as u8).collect();
            trellis::packed(128, 128, 1, &[&e0[..], &e0[..]].concat())
        })
        .collect();
    let ones = Tensor::f32(vec![2, 128], vec![1.0; 256]);
    let x_row: Vec<f32> = (0..128).map(|i| 0.5 + 0.005 * i as f32).collect();
    let x_in = Tensor::f32(vec![m, 128], x_row.repeat(m));
    let ids = Tensor::u32(vec![m, 2], [0u32, 1].repeat(m));
    let wts = Tensor::f32(vec![m, 2], vec![0.5; m * 2]);
    let run_graph = |g: &Graph, out_bf16: bool, sv_down: &Tensor, with_wts: bool| -> Vec<f32> {
        let mut pins = Pins::default()
            .pin("w", form)
            .pin("w.gate", form)
            .pin("w.down", form);
        pins.activations = BF16_FORM;
        if out_bf16 {
            pins.outputs = BF16_FORM;
        }
        let recipe = tessera_lower::Recipe {
            pins,
            compute: Compute::Bf16,
            favor: with_wts.then(|| "picked_trellis_prefill".into()),
            ..tessera_lower::Recipe::default()
        };
        let dev = base_dev.clone().with(&recipe);
        let plan = lower(g, 0, &[(Rows, m as u64)], &dev).unwrap();
        if with_wts {
            assert!(plan.steps.iter().any(|s| matches!(
                s.kernel.source(),
                Source::Fixed { entry, .. } if entry.ends_with("_mwb")
            )));
        }
        let mut runner = open(plan, &settings).unwrap();
        for (i, w) in ws.iter().enumerate() {
            runner
                .load_weight((i * 3) as u32, &Weight::Packed(form, w.clone()))
                .unwrap();
            runner.load((i * 3 + 1) as u32, ones.view()).unwrap();
            let sv = if i == 2 { sv_down } else { &ones };
            runner.load((i * 3 + 2) as u32, sv.view()).unwrap();
        }
        let views = if with_wts {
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
    let g_down = moe_cancel_graph(false, false);
    let raw = run_graph(&g_down, false, &ones, false);
    let (mut sv_vals, mut active) = (vec![0.0f32; 256], Vec::new());
    for (j, &r) in raw[..128].iter().enumerate() {
        if r.abs() > 1e-3 {
            (sv_vals[j], sv_vals[128 + j]) = ((1.0 + 1.0 / 512.0) / r, -1.0 / r);
            active.push(j);
        }
    }
    assert!(active.len() >= 64);
    let sv_cancel = Tensor::f32(vec![2, 128], sv_vals);
    let down_bf16 = run_graph(&g_down, true, &sv_cancel, false);
    for &j in &active {
        assert_eq!((down_bf16[j], down_bf16[128 + j]), (1.0, -1.0), "ch={j}");
    }
    for bf_w in [false, true] {
        let got = run_graph(&moe_cancel_graph(bf_w, true), true, &sv_cancel, true);
        let max_err = active.iter().map(|&j| got[j].abs()).fold(0.0f32, f32::max);
        assert!(max_err < 1e-6, "bf_w={bf_w}: max_err={max_err}");
    }
}
