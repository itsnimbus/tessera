//! Graph builders shared by the ROCm attention tests.

use tessera_graph::DimName::{Context, HeadDim, Heads, KvHeads, Rows, Seqs};
use tessera_graph::{DType, Dim, EntryKind, Graph, Mask, Port, Role, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::{Plan, Settings};
use tessera_run::open;
use tessera_testkit::{cosine_f32, max_abs_diff};
use tessera_trace::Model;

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
    kept_graph_cfg(mask, context, rows, 24, 8, dim, sunk)
}

/// Kept-KV attention with configurable head counts, dimension, and sinks.
#[allow(dead_code)]
pub fn kept_graph_cfg(
    mask: Mask,
    context: u64,
    rows: u64,
    heads: u64,
    kv_heads: u64,
    dim: u64,
    sunk: bool,
) -> Graph {
    let m = Model::new(vec![
        Dim::fixed(Seqs, 2),
        Dim::bounded(Context, context),
        Dim::bounded(Rows, rows),
        Dim::fixed(Heads, heads),
        Dim::fixed(KvHeads, kv_heads),
        Dim::fixed(HeadDim, dim),
    ]);
    let q_p = Port {
        role: Role::Tokens,
        ty: TensorType::new([Rows, Heads, HeadDim], DType::F32),
    };
    let kv_p = Port {
        role: Role::Tokens,
        ty: TensorType::new([Rows, KvHeads, HeadDim], DType::F32),
    };
    let id_p = |role| Port {
        role,
        ty: TensorType::new([Rows], DType::U32),
    };
    let kept = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
    let (kk, vk) = (m.kept(kept.clone()), m.kept(kept));
    let scale = (dim as f32).sqrt().recip();
    let out = if sunk {
        let si_p = Port {
            role: Role::Tokens,
            ty: TensorType::new([Rows, Heads], DType::F32),
        };
        let [q, k, v, sl, po, si] = m.entry(
            EntryKind::Step,
            [
                q_p,
                kv_p.clone(),
                kv_p,
                id_p(Role::Slots),
                id_p(Role::Positions),
                si_p,
            ],
        );
        let by = [&sl, &po];
        let (ka, va) = (k.append(&kk, by), v.append(&vk, by));
        m.attend_rows_biased(mask, scale, [&q, &ka, &va], by, None, [Some(&si), None])
    } else {
        let [q, k, v, sl, po] = m.entry(
            EntryKind::Step,
            [
                q_p,
                kv_p.clone(),
                kv_p,
                id_p(Role::Slots),
                id_p(Role::Positions),
            ],
        );
        let by = [&sl, &po];
        let (ka, va) = (k.append(&kk, by), v.append(&vk, by));
        m.attend_rows(mask, scale, [&q, &ka, &va], by, None)
    };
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
