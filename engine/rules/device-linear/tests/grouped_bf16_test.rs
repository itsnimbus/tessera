//! CUDA parity for grouped BF16 BM64 and BM128 kernels.

use tessera_device_linear as _;
use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::DimName::{Experts, Ffn, Hidden, Rows, TopK};
use tessera_graph::{
    Act, DType, Dim, Entry, EntryKind, Graph, Node, NodeId, Op, Output, PathSeg, Port, Role, Row,
    Select, Stage, TensorType, Weight as GraphWeight,
};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::{Device, Knobs, Limits, Pins, Plan, Platform, Recipe, Source, Weight, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32};

const EXPS: usize = 8;
const TOPK: usize = 4;
const HID: usize = 256;
const OUT: usize = 256;

fn node(op: Op, args: &[u32], ty: TensorType) -> Node {
    Node {
        op,
        args: args.iter().map(|&i| NodeId(i)).collect(),
        ty,
        numerics: None,
    }
}

fn moe_graph(fused: bool, max_rows: u64) -> Graph {
    let w_ty = TensorType::new([Experts, Ffn, Hidden], DType::F32);
    let x_ty = TensorType::new([Rows, Hidden], DType::F32);
    let ids_ty = TensorType::new([Rows, TopK], DType::U32);
    let pick_ty = TensorType::new([Rows, TopK, Ffn, Hidden], DType::F32);
    let out_ty = TensorType::new([Rows, TopK, Ffn], DType::F32);
    let names: &[&str] = if fused { &["gate", "up"] } else { &["gate"] };
    let weights = names
        .iter()
        .map(|&s| GraphWeight {
            path: vec![PathSeg::Field(s.into())],
            ty: w_ty.clone(),
        })
        .collect();
    let mut nodes = vec![
        node(Op::Input { entry: 0, port: 0 }, &[], x_ty.clone()),
        node(Op::Row(Row(vec![Stage::Scale(1.0)])), &[0], x_ty.clone()),
        node(Op::Input { entry: 0, port: 1 }, &[], ids_ty.clone()),
        node(Op::Weight(0), &[], w_ty.clone()),
        node(Op::Select(Select::Gather), &[3, 2], pick_ty.clone()),
        node(Op::Matmul, &[1, 4], out_ty.clone()),
    ];
    if fused {
        nodes.extend([
            node(Op::Weight(1), &[], w_ty),
            node(Op::Select(Select::Gather), &[6, 2], pick_ty),
            node(Op::Matmul, &[1, 7], out_ty.clone()),
            node(
                Op::Row(Row(vec![Stage::Act(Act::Silu)])),
                &[5],
                out_ty.clone(),
            ),
            node(Op::Row(Row(vec![Stage::Mul])), &[9, 8], out_ty),
        ]);
    }
    let out = NodeId((nodes.len() - 1) as u32);
    let mut g = Graph::new(vec![
        Dim::bounded(Rows, max_rows),
        Dim::fixed(Experts, EXPS as u64),
        Dim::fixed(TopK, TOPK as u64),
        Dim::fixed(Hidden, HID as u64),
        Dim::fixed(Ffn, OUT as u64),
    ]);
    g.weights = weights;
    g.nodes = nodes;
    let ports = [(Role::Tokens, x_ty), (Role::Picks, ids_ty)];
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs: ports
            .into_iter()
            .map(|(role, ty)| Port { role, ty })
            .collect(),
        outputs: vec![Output {
            role: Role::Logits,
            node: out,
        }],
    });
    g
}

fn bf16_dev(platform: Platform, out_form: &'static dyn Stored, specs: &[&str]) -> Device {
    let mut knobs = Knobs::default();
    for spec in specs {
        knobs.parse(spec).unwrap_or_else(|e| panic!("{spec}: {e}"));
    }
    let recipe = Recipe {
        shape: knobs,
        ..Recipe::default()
    };
    let pins = Pins::all(BF16_FORM)
        .activations(BF16_FORM)
        .outputs(out_form);
    Device::default()
        .on(platform)
        .with(&recipe)
        .pinned(pins)
        .favoring("picked_bf16")
}

fn plan_entry(plan: &Plan) -> Option<&'static str> {
    plan.steps
        .iter()
        .rev()
        .find_map(|s| match s.kernel.source() {
            Source::Fixed { entry, .. } if s.rule == "picked_bf16" => Some(entry),
            _ => None,
        })
}

/// Builds 300 picks with uneven counts across 64-row boundaries.
fn uneven_picks() -> Vec<u32> {
    // Uneven expert counts crossing 64-row boundaries.
    let counts = [0usize, 1, 63, 64, 65, 107, 0, 0];
    let mut ids = Vec::with_capacity(300);
    for (e, &n) in counts.iter().enumerate() {
        ids.extend(std::iter::repeat_n(e as u32, n));
    }
    // Interleave picks so experts are unordered across token rows.
    let mut mixed = vec![0u32; ids.len()];
    for (i, &id) in ids.iter().enumerate() {
        mixed[(i * 73) % ids.len()] = id;
    }
    mixed
}

#[test]
fn rows_bounds_lowering() {
    let limits = Limits {
        group_bytes: 48 * 1024,
        dynamic_group_bytes: 99 * 1024,
        ..Limits::assumed()
    };
    let cuda = Platform {
        backend: "cuda".into(),
        arch: "sm_120".into(),
        name: "NVIDIA RTX 5090".into(),
        units: 170,
        bandwidth: 1792e9,
        ..Platform::host(limits)
    };
    let g = moe_graph(false, 2048);
    let dev = bf16_dev(cuda.clone(), BF16_FORM, &[]);

    // Rows=1 -> 4 picks (< min_rows=16) falls back cleanly.
    let p1 = lower(&g, 0, &[(Rows, 1)], &dev).unwrap();
    assert_eq!(plan_entry(&p1), None);

    // Rows=2048 -> 8192 picks lowers to picked_bf16 BM128.
    let p2048 = lower(&g, 0, &[(Rows, 2048)], &dev).unwrap();
    assert_eq!(plan_entry(&p2048), Some("pbf16_gemm_bf16_bf16"));

    let bm64_dev = bf16_dev(cuda, BF16_FORM, &["picked_bf16:bm=64"]);
    let p2048_64 = lower(&g, 0, &[(Rows, 2048)], &bm64_dev).unwrap();
    assert_eq!(plan_entry(&p2048_64), Some("pbf16_gemm_bm64_bf16_bf16"));
}

#[test]
fn bm64_gpu_parity() {
    let Some(settings) = (picked() == Some(Backend::Cuda))
        .then(|| runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)))
        .flatten()
    else {
        return;
    };
    let probe = lower(
        &moe_graph(false, 80),
        0,
        &[(Rows, 1)],
        &Device::guess(&settings),
    )
    .unwrap();
    let plat = open(probe, &settings).unwrap().platform();

    let rows = 75usize;
    let mut rng = Noise(0xB640_1478);
    let x_f32: Vec<f32> = (0..rows * HID).map(|_| rng.draw() * 0.5).collect();
    let x_raw = BF16_FORM.pack(&x_f32);
    let x_ref = Tensor::f32(vec![rows, HID], BF16_FORM.unpack_all(&x_raw));
    let ids = Tensor::u32(vec![rows, TOPK], uneven_picks());

    let wg_f32: Vec<f32> = (0..EXPS * OUT * HID).map(|_| rng.draw() * 0.25).collect();
    let wg_raw = BF16_FORM.pack(&wg_f32);
    let wg_ref = Tensor::f32(vec![EXPS, OUT, HID], BF16_FORM.unpack_all(&wg_raw));

    let wu_f32: Vec<f32> = (0..EXPS * OUT * HID).map(|_| rng.draw() * 0.25).collect();
    let wu_raw = BF16_FORM.pack(&wu_f32);
    let wu_ref = Tensor::f32(vec![EXPS, OUT, HID], BF16_FORM.unpack_all(&wu_raw));

    let cases: &[(bool, &'static dyn Stored, &str, &str)] = &[
        (
            false,
            BF16_FORM,
            "pbf16_gemm_bf16_bf16",
            "pbf16_gemm_bm64_bf16_bf16",
        ),
        (
            false,
            F32_FORM,
            "pbf16_gemm_bf16_f32",
            "pbf16_gemm_bm64_bf16_f32",
        ),
        (
            true,
            BF16_FORM,
            "pbf16_gu_bf16_bf16",
            "pbf16_gu_bm64_bf16_bf16",
        ),
        (
            true,
            F32_FORM,
            "pbf16_gu_bf16_f32",
            "pbf16_gu_bm64_bf16_f32",
        ),
    ];

    for &(fused, out_form, e128, e64) in cases {
        let g = moe_graph(fused, 80);
        let ref_w = if fused {
            vec![wg_ref.clone(), wu_ref.clone()]
        } else {
            vec![wg_ref.clone()]
        };
        let ins = [x_ref.clone(), ids.clone()];
        let want = run(&g, &ref_w, 0, &ins).unwrap();
        let views: Vec<_> = ins.iter().map(Tensor::view).collect();

        let dev128 = bf16_dev(plat.clone(), out_form, &[]);
        let p128 = lower(&g, 0, &[(Rows, rows as u64)], &dev128).unwrap();
        assert_eq!(plan_entry(&p128), Some(e128));
        let mut r128 = open(p128, &settings).unwrap();
        r128.load_weight(0, &Weight::Packed(BF16_FORM, wg_raw.clone()))
            .unwrap();
        if fused {
            r128.load_weight(1, &Weight::Packed(BF16_FORM, wu_raw.clone()))
                .unwrap();
        }
        let y128 = r128.run(&views).unwrap().remove(0);

        let dev64 = bf16_dev(plat.clone(), out_form, &["picked_bf16:bm=64"]);
        let p64 = lower(&g, 0, &[(Rows, rows as u64)], &dev64).unwrap();
        assert_eq!(plan_entry(&p64), Some(e64));
        let mut r64 = open(p64, &settings).unwrap();
        r64.load_weight(0, &Weight::Packed(BF16_FORM, wg_raw.clone()))
            .unwrap();
        if fused {
            r64.load_weight(1, &Weight::Packed(BF16_FORM, wu_raw.clone()))
                .unwrap();
        }
        let y64 = r64.run(&views).unwrap().remove(0);

        let f128 = y128.floats().unwrap();
        let f64 = y64.floats().unwrap();
        let fref = want[0].floats().unwrap();
        let max_diff = f128
            .iter()
            .zip(f64.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let cos_pair = cosine_f32(f128, f64);
        let cos_ref = cosine_f32(f64, fref);
        assert!(
            max_diff < 1e-4 && cos_pair > 0.99999 && cos_ref > 0.9999,
            "{e64} vs {e128}: max_diff={max_diff} cos_pair={cos_pair} cos_ref={cos_ref}"
        );
    }
}
