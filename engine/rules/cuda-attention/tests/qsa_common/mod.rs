//! Shared helpers for CUDA QSA Tensor-Core tests.

use tessera_gpukit::platform::{Asked, Platform};
use tessera_graph::{
    DType, Dim,
    DimName::{self, Context, Rows, Seqs},
    EntryKind, Graph, PathSeg, Port, Qsa, Role, TensorType,
};
use tessera_interp::Tensor;
use tessera_lower::{Device, Limits, Settings};
use tessera_run::{open, overrides::entry};
use tessera_testkit::{Noise, fill};
use tessera_trace::Model;

pub const INDEX_HEADS: DimName = DimName::named("IndexHeads");
pub const INDEX_DIM: DimName = DimName::named("IndexDim");
pub const INDEX_BLOCK_DIM: DimName = DimName::named("IndexBlockDim");

pub fn fill_weights(g: &Graph, sizes: &[(DimName, u64)], noise: &mut Noise) -> Vec<Tensor> {
    g.weights
        .iter()
        .map(|w| fill(g, &w.ty, sizes, noise).unwrap())
        .collect()
}

pub fn mk_ragged_chunk(g: &Graph, pairs: &[(usize, usize)], noise: &mut Noise) -> Vec<Tensor> {
    let n = pairs.len();
    let qi = fill(
        g,
        &TensorType::new([Rows, INDEX_HEADS, INDEX_DIM], DType::F32),
        &[(Rows, n as u64)],
        noise,
    )
    .unwrap();
    let kr = fill(
        g,
        &TensorType::new([Rows, INDEX_DIM], DType::F32),
        &[(Rows, n as u64)],
        noise,
    )
    .unwrap();
    let sl = Tensor::u32(vec![n], pairs.iter().map(|p| p.0 as u32).collect());
    let ps = Tensor::u32(vec![n], pairs.iter().map(|p| p.1 as u32).collect());
    vec![qi, kr, sl, ps]
}

pub fn fill_ragged_feeds(g: &Graph, seqs: u64, ctx: u64, seed: u64) -> (Vec<Tensor>, [Tensor; 4]) {
    let rows = seqs * ctx;
    let sizes = [(Seqs, seqs), (Context, ctx), (Rows, rows)];
    let mut noise = Noise(seed);
    let weights = fill_weights(g, &sizes, &mut noise);
    let pairs: Vec<(usize, usize)> = (0..seqs as usize)
        .flat_map(|s| (0..ctx as usize).map(move |p| (s, p)))
        .collect();
    let feeds: [Tensor; 4] = mk_ragged_chunk(g, &pairs, &mut noise)
        .try_into()
        .ok()
        .unwrap();
    (weights, feeds)
}

pub fn cuda_dev(arch: &str) -> Device {
    let plat = Platform::new(Asked {
        backend: "cuda",
        arch: arch.into(),
        name: format!("NVIDIA {arch}"),
        driver: String::new(),
        limits: Limits {
            group_bytes: 48 * 1024,
            dynamic_group_bytes: 99 * 1024,
            ..Limits::assumed()
        },
        units: 48,
        bandwidth: 273e9,
        integrated: arch == "sm_121",
        memory: 32 << 30,
    });
    Device::guess(&Settings::default()).on(plat)
}

pub fn qsa_cfg(compress: u32, budget: u32, rotary: u32) -> Qsa {
    Qsa {
        compress,
        budget,
        rotary,
        theta: 1e4,
        eps: 1e-6,
        ragged: false,
        block_cache: None,
    }
}

pub fn build_ragged_qsa(
    [seqs, ctx, rows, heads, dim]: [u64; 5],
    cfg: Qsa,
    cached: bool,
    scale_q: bool,
) -> Graph {
    let mut dims = vec![
        Dim::fixed(INDEX_HEADS, heads),
        Dim::fixed(INDEX_DIM, dim),
        Dim::bounded(Seqs, seqs),
        Dim::bounded(Context, ctx),
        Dim::bounded(Rows, rows),
    ];
    if cached {
        dims.push(Dim::fixed(INDEX_BLOCK_DIM, dim / u64::from(cfg.compress)));
    }
    let m = Model::new(dims);
    let kn = m.weight(
        &[PathSeg::Field("k_norm".into())],
        TensorType::new([INDEX_DIM], DType::F32),
    );
    let pt = |role, ty| Port { role, ty };
    let [qi, kr, slots, pos] = m.entry(
        EntryKind::Step,
        [
            pt(
                Role::Tokens,
                TensorType::new([Rows, INDEX_HEADS, INDEX_DIM], DType::F32),
            ),
            pt(Role::Tokens, TensorType::new([Rows, INDEX_DIM], DType::F32)),
            pt(Role::Slots, TensorType::new([Rows], DType::U32)),
            pt(Role::Positions, TensorType::new([Rows], DType::U32)),
        ],
    );
    let q_in = if scale_q { qi.scale(1.0) } else { qi };
    let kr_kept = m.kept(TensorType::new([Seqs, Context, INDEX_DIM], DType::F32));
    let by = [&slots, &pos];
    let kr_all = kr.append(&kr_kept, by);
    let picked = if cached {
        let bk = m.kept(TensorType::new(
            [Seqs, Context, INDEX_BLOCK_DIM],
            DType::F32,
        ));
        m.qsa_rows_cached(cfg, [&q_in, &kr_all, &kn], by, &bk)
    } else {
        m.qsa_rows(cfg, [&q_in, &kr_all, &kn], by)
    };
    m.finish([(Role::Keys, &picked)])
}

pub fn batch_entry(plan: &tessera_lower::Plan) -> String {
    let step = plan
        .steps
        .iter()
        .find(|s| s.kernel.name() == "fast_qsa_batch")
        .expect("missing fast_qsa_batch step");
    entry(&step.kernel.source()).to_string()
}

pub fn open_loaded(
    plan: tessera_lower::Plan,
    settings: &Settings,
    weights: &[Tensor],
    reverse_pages: bool,
) -> Box<dyn tessera_run::Run> {
    let tables = [plan.table, plan.index_table];
    let mut runner = open(plan, settings).unwrap();
    if reverse_pages {
        for slot in tables.into_iter().flatten() {
            let pages: Vec<u8> = (0..slot.len as u32)
                .rev()
                .flat_map(u32::to_le_bytes)
                .collect();
            runner.held_mut().upload(slot, &pages).unwrap();
        }
    }
    for (i, w) in weights.iter().enumerate() {
        runner.load(i as u32, w.view()).unwrap();
    }
    runner
}

pub fn edge_parity_fixture(extreme: bool) -> (Graph, [Tensor; 1], [Tensor; 4]) {
    let cfg = qsa_cfg(4, 8, 0);
    let (n, heads, dim) = (32usize, 5usize, 32usize);
    let g = build_ragged_qsa(
        [1, n as u64, n as u64, heads as u64, dim as u64],
        cfg,
        false,
        false,
    );
    let norm = [Tensor::f32(vec![dim], vec![0.0f32; dim])];
    let mut kr = vec![0.0f32; n * dim];
    for b in 0..(n / 4) {
        for o in 0..4 {
            kr[(b * 4 + o) * dim + b] = 1.0;
        }
    }
    let mut qi = vec![0.0f32; n * heads * dim];
    for r in 0..n {
        qi[(r * heads) * dim + 3] = 4.0;
        qi[(r * heads) * dim + 1] = 2.0;
        qi[(r * heads + 4) * dim + 2] = 1.0;
    }
    // Row 20: NaN and -Inf clamp to zero.
    qi[(20 * heads + 1) * dim] = f32::NAN;
    qi[(20 * heads + 2) * dim] = f32::NEG_INFINITY;
    // Row 21: all-negative scores tie-break to lowest blocks.
    for h in 0..heads {
        for d in 0..dim {
            qi[(21 * heads + h) * dim + d] = -1.0;
        }
    }
    // Row 22: +Inf on block 5 beats finite blocks.
    qi[(22 * heads) * dim + 5] = f32::INFINITY;
    if extreme {
        // Row 23: huge finite scale (1e18) without clipping.
        for d in 0..dim {
            qi[(23 * heads) * dim + d] = 0.0;
            qi[(23 * heads + 4) * dim + d] = 0.0;
        }
        qi[(23 * heads) * dim + 6] = 1e18;
        qi[(23 * heads) * dim + 2] = 5e17;
        // Row 24: tiny finite scale (1e-12) without underflow.
        for d in 0..dim {
            qi[(24 * heads) * dim + d] = 0.0;
            qi[(24 * heads + 4) * dim + d] = 0.0;
        }
        qi[(24 * heads) * dim + 4] = 4e-12;
        qi[(24 * heads) * dim + 7] = 2e-12;
    }
    let feeds = [
        Tensor::f32(vec![n, heads, dim], qi),
        Tensor::f32(vec![n, dim], kr),
        Tensor::u32(vec![n], vec![0u32; n]),
        Tensor::u32(vec![n], (0..n as u32).collect()),
    ];
    (g, norm, feeds)
}
