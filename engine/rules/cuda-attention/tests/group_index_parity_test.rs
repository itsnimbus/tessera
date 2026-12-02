//! Lowering and CUDA parity tests for `fast_group_index`.

use tessera_attention as _;
use tessera_cuda_attention as _;

use std::collections::BTreeSet;
use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::{Asked, Platform};
use tessera_graph::DimName::{Context, HeadDim, Heads, Rows, Seqs};
use tessera_graph::{
    DType, Dim, DimExpr, Entry, EntryKind, Graph, GroupIndex, Node, NodeId, Op, Output, Port, Role,
    TensorType,
};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, Pins};
use tessera_lower::{Device, Limits, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::Noise;

const HEADS: u64 = 16;
const DIM: u64 = 128;
const RATIO: u64 = 4;
const ROPE: u64 = 64;

fn index_graph(seqs: u64, capacity: u64, group_topk: u64, cand_topk: u64) -> Graph {
    index_graph_heads(HEADS, seqs, capacity, group_topk, cand_topk)
}

fn index_graph_heads(
    heads: u64,
    seqs: u64,
    capacity: u64,
    group_topk: u64,
    cand_topk: u64,
) -> Graph {
    let mut g = Graph::new(vec![
        Dim::bounded(Seqs, seqs),
        Dim::bounded(Rows, 4096),
        Dim::bounded(Context, capacity),
        Dim::fixed(Heads, heads),
        Dim::fixed(HeadDim, DIM),
    ]);
    let rows_dim = TensorType::new(vec![Rows.into(), DimExpr::Const(DIM)], DType::F32);
    let ids = TensorType::new([Rows], DType::U32);
    let spec_tys = [
        TensorType::new([Rows, Heads, HeadDim], DType::F32),
        TensorType::new(vec![Rows.into(), DimExpr::Const(heads)], DType::F32),
        rows_dim.clone(),
        rows_dim,
        TensorType::new(vec![DimExpr::Const(RATIO), DimExpr::Const(DIM)], DType::F32),
        TensorType::new([HeadDim], DType::F32),
        ids.clone(),
        ids,
    ];
    let mut inputs = Vec::with_capacity(spec_tys.len());
    let mut args = Vec::with_capacity(spec_tys.len());
    for (port_idx, ty) in spec_tys.into_iter().enumerate() {
        args.push(NodeId(g.nodes.len() as u32));
        g.nodes.push(Node {
            op: Op::Input {
                entry: 0,
                port: port_idx as u32,
            },
            args: Vec::new(),
            ty: ty.clone(),
            numerics: None,
        });
        inputs.push(Port {
            role: Role::Tokens,
            ty,
        });
    }
    g.kept = vec![
        TensorType::new(
            vec![Seqs.into(), DimExpr::Const(RATIO), DimExpr::Const(2 * DIM)],
            DType::F32,
        ),
        TensorType::new(
            vec![Seqs.into(), Context.into(), DimExpr::Const(DIM / RATIO)],
            DType::F32,
        ),
    ];
    let out = NodeId(g.nodes.len() as u32);
    g.nodes.push(Node {
        op: Op::GroupIndex(GroupIndex {
            ratio: RATIO as u32,
            rope: ROPE as u32,
            theta: 1e4,
            eps: 1e-5,
            group_topk: group_topk as u32,
            candidate_topk: cand_topk as u32,
            raw_state: Some(0),
            group_cache: Some(1),
        }),
        args,
        ty: TensorType::new(vec![Rows.into(), DimExpr::Const(cand_topk)], DType::U32),
        numerics: None,
    });
    g.entries.push(Entry {
        kind: EntryKind::Step,
        inputs,
        outputs: vec![Output {
            role: Role::Candidates,
            node: out,
        }],
    });
    g
}

fn cuda_sm120() -> Device {
    let p = Platform::new(Asked {
        backend: "cuda",
        arch: "sm_120".into(),
        name: "RTX PRO 6000".into(),
        driver: String::new(),
        limits: Limits {
            group_bytes: 48 * 1024,
            ..Limits::assumed()
        },
        units: 188,
        bandwidth: 1792e9,
        integrated: false,
        memory: 96 << 30,
    });
    let mut pins = Pins::default().kept(BF16_FORM);
    pins.activations = BF16_FORM;
    Device::default().on(p).pinned(pins)
}

#[test]
fn group_index_launch_context() {
    let g = index_graph(1, 1_048_576, 512, 2048);
    let dev = cuda_sm120();
    let plan = lower(&g, 0, &[(Rows, 2048), (Seqs, 1), (Context, 8192)], &dev).unwrap();
    let pool = plan
        .steps
        .iter()
        .find(|s| s.kernel.name() == "fast_group_pool")
        .expect("fast_group_pool");
    let batch = plan
        .steps
        .iter()
        .find(|s| s.kernel.name() == "fast_group_index")
        .expect("fast_group_index");
    assert_eq!(batch.kernel.sizes(), &[2048, 2048, 16, 128]);
    assert_eq!(pool.kernel.launches(pool).len(), 2);

    let dec = lower(&g, 0, &[(Rows, 1), (Seqs, 1), (Context, 8192)], &dev).unwrap();
    let dec_pool = dec
        .steps
        .iter()
        .find(|s| s.kernel.name() == "fast_group_pool")
        .expect("decode fast_group_pool");
    assert_eq!(dec_pool.kernel.launches(dec_pool).len(), 1);
}

#[test]
fn group_index_knobs_apply() {
    let g = index_graph(1, 131_072, 512, 2048);
    let mut dev = cuda_sm120();
    dev.knobs.parse("fast_group_index:score_batch=32").unwrap();
    dev.knobs.parse("fast_group_index:tile_groups=256").unwrap();
    let plan = lower(&g, 0, &[(Rows, 128), (Seqs, 1), (Context, 32768)], &dev).unwrap();
    let batch = plan
        .steps
        .iter()
        .find(|s| s.kernel.name() == "fast_group_index")
        .expect("fast_group_index");
    assert_eq!(batch.kernel.launches(batch).len(), 8);
}

fn bf16_round(v: f32) -> f32 {
    let bits = v.to_bits();
    let rounded = bits.wrapping_add(0x7FFF + ((bits >> 16) & 1));
    f32::from_bits(rounded & 0xFFFF_0000)
}

fn fill_bf16_exact(shape: Vec<usize>, rng: &mut Noise, scale: f32) -> Tensor {
    let n: usize = shape.iter().product();
    Tensor::f32(
        shape,
        (0..n).map(|_| bf16_round(rng.draw() * scale)).collect(),
    )
}

#[test]
fn tc_heads32_launch() {
    let g = index_graph_heads(32, 1, 1_048_576, 512, 2048);
    let dev = cuda_sm120();
    let plan = lower(&g, 0, &[(Rows, 128), (Seqs, 1), (Context, 8192)], &dev).unwrap();
    let batch = plan
        .steps
        .iter()
        .find(|s| s.kernel.name() == "fast_group_index")
        .expect("fast_group_index");
    assert_eq!(batch.kernel.sizes(), &[128, 2048, 32, 128]);
    assert!(batch.kernel.needs().bf16_tile);
}

#[test]
fn group_index_cuda_parity() {
    check_group_index_parity(HEADS);
}

#[test]
fn tc_heads32_parity() {
    check_group_index_parity(32);
}

fn check_group_index_parity(heads: u64) {
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let seqs = 2usize;
    let ctx = 256usize;
    let group_topk = 6usize;
    let cand_topk = 24usize;
    let g = index_graph_heads(
        heads,
        seqs as u64,
        ctx as u64,
        group_topk as u64,
        cand_topk as u64,
    );

    let probe = lower(
        &g,
        0,
        &[(Rows, 1), (Seqs, seqs as u64), (Context, ctx as u64)],
        &Device::guess(&settings),
    )
    .unwrap();
    let platform = open(probe, &settings).unwrap().platform();
    if platform.bf16_tile().is_none() {
        return;
    }
    let mut pins = Pins::default().kept(BF16_FORM);
    pins.activations = BF16_FORM;
    let dev = Device::guess(&settings).on(platform).pinned(pins);

    let mut rng = Noise(9001);
    let ape = fill_bf16_exact(vec![RATIO as usize, DIM as usize], &mut rng, 0.25);
    let kn = fill_bf16_exact(vec![DIM as usize], &mut rng, 0.5);

    // Single-slot and mixed-slot prefill parity.
    let cases: Vec<(&str, Vec<u32>, Vec<u32>)> = vec![
        ("single_slot_48", vec![0u32; 48], (0u32..48).collect()),
        (
            "mixed_2slot_64",
            (0..64).map(|i| (i % 2) as u32).collect(),
            (0..64).map(|i| (i / 2) as u32).collect(),
        ),
    ];

    for (tag, slots_v, pos_v) in cases {
        let rows = slots_v.len();
        let q = fill_bf16_exact(vec![rows, heads as usize, DIM as usize], &mut rng, 0.4);
        let hw = fill_bf16_exact(vec![rows, heads as usize], &mut rng, 0.5);
        let kv = fill_bf16_exact(vec![rows, DIM as usize], &mut rng, 0.4);
        let kg = fill_bf16_exact(vec![rows, DIM as usize], &mut rng, 0.4);
        let slots = Tensor::u32(vec![rows], slots_v);
        let pos = Tensor::u32(vec![rows], pos_v);
        let inputs = vec![q, hw, kv, kg, ape.clone(), kn.clone(), slots, pos];

        let mut ref_store = Store::default();
        let ref_out = run_kept(&g, &[], &mut ref_store, 0, &inputs).unwrap();
        let ref_ids = ref_out[0].indices().unwrap();

        let plan = lower(
            &g,
            0,
            &[
                (Rows, rows as u64),
                (Seqs, seqs as u64),
                (Context, ctx as u64),
            ],
            &dev,
        )
        .unwrap();
        assert!(
            plan.steps
                .iter()
                .any(|s| s.kernel.name() == "fast_group_index")
        );
        assert!(
            plan.steps
                .iter()
                .any(|s| s.kernel.name() == "fast_group_pool")
        );

        let mut r = open(plan, &settings).unwrap();
        let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
        let got = r.run(&views).unwrap();
        let got_ids = got[0].indices().unwrap();
        check_candidates(&ref_ids, &got_ids, rows, cand_topk, tag);
    }

    // Case 3: multi-step boundary prefill + decode.
    {
        let rows = 22usize; // Non-multiple of 4 spans raw_state boundary.
        let plan = lower(
            &g,
            0,
            &[
                (Rows, rows as u64),
                (Seqs, seqs as u64),
                (Context, ctx as u64),
            ],
            &dev,
        )
        .unwrap();
        let mut r = open(plan, &settings).unwrap();
        let mut ref_store = Store::default();
        for step_i in 0..3usize {
            let base = (step_i * rows) as u32;
            let q = fill_bf16_exact(vec![rows, heads as usize, DIM as usize], &mut rng, 0.4);
            let hw = fill_bf16_exact(vec![rows, heads as usize], &mut rng, 0.5);
            let kv = fill_bf16_exact(vec![rows, DIM as usize], &mut rng, 0.4);
            let kg = fill_bf16_exact(vec![rows, DIM as usize], &mut rng, 0.4);
            let slots = Tensor::u32(vec![rows], vec![0u32; rows]);
            let pos = Tensor::u32(vec![rows], (base..base + rows as u32).collect());
            let inputs = vec![q, hw, kv, kg, ape.clone(), kn.clone(), slots, pos];
            let ref_out = run_kept(&g, &[], &mut ref_store, 0, &inputs).unwrap();
            let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
            let got = r.run(&views).unwrap();
            check_candidates(
                &ref_out[0].indices().unwrap(),
                &got[0].indices().unwrap(),
                rows,
                cand_topk,
                &format!("boundary_step_{step_i}"),
            );
        }
    }
}

fn check_candidates(
    ref_ids: &[usize],
    got_ids: &[usize],
    rows: usize,
    cand_topk: usize,
    tag: &str,
) {
    assert_eq!(ref_ids.len(), got_ids.len());
    let sentinel = u32::MAX as usize;
    let mut total_valid = 0usize;
    let mut matched = 0usize;
    for r in 0..rows {
        let rs: BTreeSet<usize> = ref_ids[r * cand_topk..(r + 1) * cand_topk]
            .iter()
            .copied()
            .filter(|&x| x != sentinel)
            .collect();
        let gs: BTreeSet<usize> = got_ids[r * cand_topk..(r + 1) * cand_topk]
            .iter()
            .copied()
            .filter(|&x| x != sentinel)
            .collect();
        assert_eq!(
            rs.len(),
            gs.len(),
            "{tag} row {r}: valid count mismatch {} vs {}",
            rs.len(),
            gs.len()
        );
        total_valid += rs.len();
        matched += rs.intersection(&gs).count();
    }
    let overlap = matched as f64 / total_valid.max(1) as f64;
    assert!(
        overlap >= 0.99,
        "{tag}: candidate overlap {overlap:.4} ({matched}/{total_valid}) below 0.99"
    );
}
