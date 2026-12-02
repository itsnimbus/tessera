//! Shared listed GQA-256 graph and parity helpers.

#![allow(dead_code)]

use tessera_device::Backend;
use tessera_gpukit::platform::{Asked, Platform};
use tessera_graph::DimName::{Context, HeadDim, Heads, KvHeads, Picks, Rows, Seqs};
use tessera_graph::{DType, Dim, EntryKind, Graph, Mask, PathSeg, Port, Role, TensorType};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::Load;
use tessera_lower::{Arg, Compute, Device, Limits, Pins, Plan, kept, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, fill};

pub const SKIP: u32 = u32::MAX;
pub const SCALE: f32 = 1.0 / 16.0;

pub fn gqa_model(
    seqs: u64,
    ctx: u64,
    rows: Option<u64>,
    heads: u64,
    kv_heads: u64,
    picks: u64,
) -> tessera_trace::Model {
    let mut dims = vec![
        Dim::fixed(HeadDim, 256),
        Dim::fixed(Heads, heads),
        Dim::fixed(KvHeads, kv_heads),
        Dim::fixed(Picks, picks),
        Dim::bounded(Seqs, seqs),
        Dim::bounded(Context, ctx),
    ];
    if let Some(r) = rows {
        dims.push(Dim::bounded(Rows, r));
    }
    tessera_trace::Model::new(dims)
}

pub fn ragged_gqa256_graph(
    seqs: u64,
    ctx: u64,
    rows: u64,
    heads: u64,
    kv_heads: u64,
    picks: u64,
    with_sinks: bool,
) -> Graph {
    let m = gqa_model(seqs, ctx, Some(rows), heads, kv_heads, picks);
    let kk = m.kept(TensorType::new(
        [Seqs, Context, KvHeads, HeadDim],
        DType::F32,
    ));
    let vk = m.kept(TensorType::new(
        [Seqs, Context, KvHeads, HeadDim],
        DType::F32,
    ));
    let [q, k, v, ids, slots, pos] = m.entry(
        EntryKind::Step,
        [
            Port {
                role: Role::Tokens,
                ty: TensorType::new([Rows, Heads, HeadDim], DType::F32),
            },
            Port {
                role: Role::Tokens,
                ty: TensorType::new([Rows, KvHeads, HeadDim], DType::F32),
            },
            Port {
                role: Role::Tokens,
                ty: TensorType::new([Rows, KvHeads, HeadDim], DType::F32),
            },
            Port {
                role: Role::Keys,
                ty: TensorType::new([Rows, Picks], DType::U32),
            },
            Port {
                role: Role::Slots,
                ty: TensorType::new([Rows], DType::U32),
            },
            Port {
                role: Role::Positions,
                ty: TensorType::new([Rows], DType::U32),
            },
        ],
    );
    let ka = k.append(&kk, [&slots, &pos]);
    let va = v.append(&vk, [&slots, &pos]);
    let out = if with_sinks {
        let sinks = m.weight(
            &[PathSeg::Field("sinks".into())],
            TensorType::new([Heads], DType::F32),
        );
        m.attend_rows_sinks(
            Mask::Causal,
            SCALE,
            [&q, &ka, &va],
            [&slots, &pos],
            Some(&ids),
            &sinks,
        )
    } else {
        m.attend_rows(
            Mask::Causal,
            SCALE,
            [&q, &ka, &va],
            [&slots, &pos],
            Some(&ids),
        )
    };
    m.finish([(Role::Tokens, &out)])
}

pub fn forward_gqa256_graph(
    mask: Mask,
    seqs: u64,
    queries: Option<u64>,
    keys: u64,
    heads: u64,
    kv_heads: u64,
    picks: u64,
) -> Graph {
    let q_dim = if queries.is_some() { Rows } else { Context };
    let m = gqa_model(seqs, keys, queries, heads, kv_heads, picks);
    let [q, k, v, ids] = m.entry(
        EntryKind::Forward,
        [
            Port {
                role: Role::Tokens,
                ty: TensorType::new([Seqs, q_dim, Heads, HeadDim], DType::F32),
            },
            Port {
                role: Role::Tokens,
                ty: TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32),
            },
            Port {
                role: Role::Tokens,
                ty: TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32),
            },
            Port {
                role: Role::Keys,
                ty: TensorType::new([Seqs, q_dim, Picks], DType::U32),
            },
        ],
    );
    let out = m.attend(mask, SCALE, [&q, &k, &v], Some(&ids));
    m.finish([(Role::Tokens, &out)])
}

pub fn whole_gqa256_graph(seqs: u64, ctx: u64, heads: u64, kv_heads: u64, picks: u64) -> Graph {
    forward_gqa256_graph(Mask::Causal, seqs, None, ctx, heads, kv_heads, picks)
}

pub fn make_ids(positions: &[u32], picks: usize, ctx: usize, scatter: bool) -> Vec<u32> {
    let mut ids = vec![SKIP; positions.len() * picks];
    for (r, &pos) in positions.iter().enumerate() {
        let row = &mut ids[r * picks..(r + 1) * picks];
        if scatter && r == positions.len() - 1 {
            continue;
        }
        let avail = (pos as usize + 1).min(ctx);
        let take = if scatter && r % 3 == 1 {
            avail.min(picks / 2)
        } else {
            avail.min(picks)
        };
        for (i, dst) in row.iter_mut().take(take).enumerate() {
            let k = if avail <= take {
                i
            } else {
                (i * 13 + r * 7) % avail
            };
            *dst = k as u32;
        }
        if scatter && r == 0 && picks >= 4 && pos + 2 < ctx as u32 {
            row[1] = pos + 2;
        }
    }
    ids
}

pub fn max_abs_diff(a: &[f32], b: &[f32]) -> (f32, usize) {
    assert_eq!(a.len(), b.len());
    let mut best = 0.0f32;
    let mut at = 0usize;
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        assert!(
            x.is_finite() && y.is_finite(),
            "non-finite at {i}: {x} vs {y}"
        );
        let d = (x - y).abs();
        if d > best {
            best = d;
            at = i;
        }
    }
    (best, at)
}

pub fn upload_reversed_tables(runner: &mut dyn tessera_run::Run, plan: &Plan) {
    for slot in [plan.table, plan.index_table].into_iter().flatten() {
        let pages: Vec<u8> = (0..slot.len as u32)
            .rev()
            .flat_map(u32::to_le_bytes)
            .collect();
        runner.held_mut().upload(slot, &pages).unwrap();
    }
}

pub struct RaggedCase {
    pub label: &'static str,
    pub seqs: usize,
    pub ctx: usize,
    pub rows: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub picks: usize,
    pub io_form: &'static dyn Load,
    pub kv_form: &'static dyn Load,
    pub layout: &'static dyn kept::Layout,
    pub with_sinks: bool,
    pub compute: Compute,
    pub kernel: &'static str,
    pub tol: f32,
}

pub fn run_ragged_case(c: RaggedCase) {
    let g = ragged_gqa256_graph(
        c.seqs as u64,
        c.ctx as u64,
        c.rows as u64,
        c.heads as u64,
        c.kv_heads as u64,
        c.picks as u64,
        c.with_sinks,
    );
    let sizes = [
        (Seqs, c.seqs as u64),
        (Context, c.ctx as u64),
        (Rows, c.rows as u64),
    ];
    let mut noise =
        Noise(41 + c.rows as u64 + c.heads as u64 + u64::from(c.layout.page().is_some()) * 19);
    let weights: Vec<Tensor> = g
        .weights
        .iter()
        .map(|w| fill(&g, &w.ty, &sizes, &mut noise).unwrap())
        .collect();
    let q_t = fill(&g, &g.entries[0].inputs[0].ty, &sizes, &mut noise).unwrap();
    let k_t = fill(&g, &g.entries[0].inputs[1].ty, &sizes, &mut noise).unwrap();
    let v_t = fill(&g, &g.entries[0].inputs[2].ty, &sizes, &mut noise).unwrap();
    let slots: Vec<u32> = (0..c.rows).map(|r| (r % c.seqs) as u32).collect();
    let positions: Vec<u32> = (0..c.rows).map(|r| (r / c.seqs) as u32).collect();
    let ids = make_ids(&positions, c.picks, c.ctx, c.rows >= 4);
    let feeds = vec![
        q_t,
        k_t,
        v_t,
        Tensor::u32(vec![c.rows, c.picks], ids),
        Tensor::u32(vec![c.rows], slots),
        Tensor::u32(vec![c.rows], positions),
    ];
    let mut store = Store::default();
    let want = run_kept(&g, &weights, &mut store, 0, &feeds).unwrap();
    let expected = want[0].floats().unwrap();
    let views: Vec<_> = feeds.iter().map(Tensor::view).collect();

    for settings in runs() {
        if settings.gpu() != Some(Backend::Cuda) {
            continue;
        }
        let pins = Pins::all(c.io_form).kept(c.kv_form);
        let mut dev = Device::guess(&settings)
            .pinned(pins)
            .with_compute(c.compute);
        dev.kept = c.layout;
        let plan = lower(&g, 0, &sizes, &dev).unwrap();
        let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        assert!(
            names.contains(&c.kernel),
            "{}: {} not selected, got {names:?}",
            c.label,
            c.kernel
        );
        if c.layout.page().is_some() {
            let step = plan
                .steps
                .iter()
                .find(|s| s.kernel.name() == c.kernel)
                .unwrap();
            let args = &step.launches()[0].args;
            assert!(matches!(args[args.len() - 2], Arg::KeptHost(_)));
            assert!(matches!(args[args.len() - 1], Arg::KeptHost(_)));
        }
        let mut runner = open(plan.clone(), &settings).unwrap();
        if c.layout.page().is_some() {
            upload_reversed_tables(runner.as_mut(), &plan);
        }
        for (i, w) in weights.iter().enumerate() {
            runner.load(i as u32, w.view()).unwrap();
        }
        let got_t = runner.run(&views).unwrap();
        let got = got_t[0].floats().unwrap();
        let (diff, at) = max_abs_diff(got, expected);
        assert!(
            diff <= c.tol,
            "{}: max_abs={diff:.6} > tol={} at {at} (got={} exp={})",
            c.label,
            c.tol,
            got[at],
            expected[at]
        );
    }
}

pub struct EmptySinkCase {
    pub graph: Graph,
    pub weight: Tensor,
    pub f0: [Tensor; 6],
    pub f1: [Tensor; 6],
    pub w0: Vec<Tensor>,
    pub w1: Vec<Tensor>,
}

pub fn empty_sink_case() -> EmptySinkCase {
    let graph = ragged_gqa256_graph(1, 64, 1, 24, 2, 32, true);
    let z1 = |h, val| Tensor::f32(vec![1, h, 256], vec![val; h * 256]);
    let weight = Tensor::f32(vec![24], vec![0.0f32; 24]);
    let mut ids0 = vec![SKIP; 32];
    ids0[0] = 0;
    let mut ids1 = vec![SKIP; 32];
    ids1[23] = 0;
    let f0 = [
        z1(24, 0.0),
        z1(2, 0.0),
        z1(2, 2.0),
        Tensor::u32(vec![1, 32], ids0),
        Tensor::u32(vec![1], vec![0]),
        Tensor::u32(vec![1], vec![0]),
    ];
    let f1 = [
        z1(24, 0.0),
        z1(2, 0.0),
        z1(2, 2.0),
        Tensor::u32(vec![1, 32], ids1),
        Tensor::u32(vec![1], vec![0]),
        Tensor::u32(vec![1], vec![1]),
    ];
    let mut store = Store::default();
    let w0 = run_kept(&graph, std::slice::from_ref(&weight), &mut store, 0, &f0).unwrap();
    let w1 = run_kept(&graph, std::slice::from_ref(&weight), &mut store, 0, &f1).unwrap();
    EmptySinkCase {
        graph,
        weight,
        f0,
        f1,
        w0,
        w1,
    }
}

pub fn cuda_dev(arch: &str, compute: Compute) -> Device {
    let mut lim = Limits::assumed();
    lim.group_bytes = 96 * 1024;
    Device::default()
        .on(Platform::new(Asked {
            backend: "cuda",
            arch: arch.into(),
            name: arch.into(),
            driver: String::new(),
            limits: lim,
            units: 48,
            bandwidth: 273e9,
            integrated: true,
            memory: 128 << 30,
        }))
        .with_compute(compute)
}
