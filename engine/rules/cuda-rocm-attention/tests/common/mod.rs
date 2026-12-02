//! Graph builders shared by the ROCm attention tests.

use tessera_gpukit::platform::{Asked, Platform};
use tessera_graph::DimName::{Context, HeadDim, Heads, KvHeads, Picks, Rows, Seqs};
use tessera_graph::{DType, Dim, EntryKind, Graph, Mask, Port, Role, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::{Limits, Plan, Settings};
use tessera_run::open;
use tessera_testkit::{cosine_f32, max_abs_diff};
use tessera_trace::Model;

/// Synthetic CUDA or ROCm platform for selection tests.
#[allow(dead_code)]
pub fn test_platform(backend: &'static str, arch: &str, group_bytes: usize) -> Platform {
    Platform::new(Asked {
        backend,
        arch: arch.into(),
        name: arch.into(),
        driver: String::new(),
        limits: Limits {
            group_bytes,
            ..Limits::assumed()
        },
        units: if backend == "cuda" { 188 } else { 40 },
        bandwidth: if backend == "cuda" { 1792e9 } else { 256e9 },
        integrated: backend != "cuda",
        memory: 64 << 30,
    })
}

/// Kept-KV attention: append K/V by slot, then attend.
#[allow(dead_code)]
pub fn kept_graph(mask: Mask, context: u64, rows: u64) -> Graph {
    kept_graph_sunk(mask, context, rows, false)
}

/// Kept-KV attention with optional per-row sinks.
#[allow(dead_code)]
pub fn kept_graph_sunk(mask: Mask, context: u64, rows: u64, sunk: bool) -> Graph {
    kept_graph_sunk_dim(mask, context, rows, 128, sunk)
}

/// Kept-KV attention with configurable head dimension and optional sinks.
#[allow(dead_code)]
pub fn kept_graph_sunk_dim(mask: Mask, context: u64, rows: u64, dim: u64, sunk: bool) -> Graph {
    kept_sunk_q(mask, context, rows, dim, sunk, false)
}

fn base_ports() -> [Port; 5] {
    let port = |role, ty| Port { role, ty };
    let kv = TensorType::new([Rows, KvHeads, HeadDim], DType::F32);
    [
        port(
            Role::Tokens,
            TensorType::new([Rows, Heads, HeadDim], DType::F32),
        ),
        port(Role::Tokens, kv.clone()),
        port(Role::Tokens, kv),
        port(Role::Slots, TensorType::new([Rows], DType::U32)),
        port(Role::Positions, TensorType::new([Rows], DType::U32)),
    ]
}

fn kept_dims(context: u64, rows: u64, dim: u64, picks: Option<u64>) -> Vec<Dim> {
    let mut dims = vec![
        Dim::fixed(Seqs, 2),
        Dim::bounded(Context, context),
        Dim::bounded(Rows, rows),
        Dim::fixed(Heads, 24),
        Dim::fixed(KvHeads, 8),
        Dim::fixed(HeadDim, dim),
    ];
    if let Some(p) = picks {
        dims.push(Dim::fixed(Picks, p));
    }
    dims
}

/// Kept-KV attention with optional computed query activation.
#[allow(dead_code)]
pub fn kept_sunk_q(
    mask: Mask,
    context: u64,
    rows: u64,
    dim: u64,
    sunk: bool,
    computed_q: bool,
) -> Graph {
    let m = Model::new(kept_dims(context, rows, dim, None));
    let [q_p, k_p, v_p, sl_p, po_p] = base_ports();
    let kept = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
    let (kk, vk) = (m.kept(kept.clone()), m.kept(kept));
    let scale = (dim as f32).sqrt().recip();
    let out = if sunk {
        let si_p = Port {
            role: Role::Tokens,
            ty: TensorType::new([Rows, Heads], DType::F32),
        };
        let [q, k, v, sl, po, si] = m.entry(EntryKind::Step, [q_p, k_p, v_p, sl_p, po_p, si_p]);
        let q = if computed_q { q.scale(1.00001) } else { q };
        let by = [&sl, &po];
        let (ka, va) = (k.append(&kk, by), v.append(&vk, by));
        m.attend_rows_biased(mask, scale, [&q, &ka, &va], by, None, [Some(&si), None])
    } else {
        let [q, k, v, sl, po] = m.entry(EntryKind::Step, [q_p, k_p, v_p, sl_p, po_p]);
        let q = if computed_q { q.scale(1.00001) } else { q };
        let by = [&sl, &po];
        let (ka, va) = (k.append(&kk, by), v.append(&vk, by));
        m.attend_rows(mask, scale, [&q, &ka, &va], by, None)
    };
    m.finish([(Role::Logits, &out)])
}

/// Graph with dense sunk attention plus picked sparse attention.
#[allow(dead_code)]
pub fn mixed_kept_graph(context: u64, rows: u64, dim: u64) -> Graph {
    let m = Model::new(kept_dims(context, rows, dim, Some(8)));
    let [q_p, k_p, v_p, sl_p, po_p] = base_ports();
    let si_p = Port {
        role: Role::Tokens,
        ty: TensorType::new([Rows, Heads], DType::F32),
    };
    let pick_p = Port {
        role: Role::Keys,
        ty: TensorType::new([Rows, Picks], DType::U32),
    };
    let kept = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
    let (kk, vk) = (m.kept(kept.clone()), m.kept(kept.clone()));
    let (sk, sv) = (m.kept(kept.clone()), m.kept(kept));
    let scale = (dim as f32).sqrt().recip();
    let [q, k, v, sl, po, si, ids] =
        m.entry(EntryKind::Step, [q_p, k_p, v_p, sl_p, po_p, si_p, pick_p]);
    let by = [&sl, &po];
    let (ka, va) = (k.append(&kk, by), v.append(&vk, by));
    let (ska, sva) = (k.append(&sk, by), v.append(&sv, by));
    let sparse = m.attend_rows(Mask::Causal, scale, [&q, &ska, &sva], by, Some(&ids));
    let dense = m.attend_rows_biased(
        Mask::Causal,
        scale,
        [&q, &ka, &va],
        by,
        None,
        [Some(&si), None],
    );
    let out = dense.add(&sparse);
    m.finish([(Role::Logits, &out)])
}

/// Runs `plan` and the interpreter on `g`: (cosine, max diff).
#[allow(dead_code)]
pub fn compare(
    g: &Graph,
    plan: Plan,
    settings: &Settings,
    weights: &[Tensor],
    inputs: &[Tensor],
) -> (f32, f32) {
    let want = run(g, weights, 0, inputs).unwrap();
    let mut runner = open(plan, settings).unwrap();
    for (i, w) in weights.iter().enumerate() {
        runner.load(i as u32, w.view()).unwrap();
    }
    let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
    let got = runner.run(&views).unwrap().remove(0);
    let (got, want) = (got.floats().unwrap(), want[0].floats().unwrap());
    (cosine_f32(got, want), max_abs_diff(got, want))
}
