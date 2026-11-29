//! MoE routing, weight-traffic profile, and batch draft-length selection.

use crate::row_bucket;
use tessera_graph::{DimExpr, DimName, Graph, NodeId, Op, Select};
use tessera_lower::Plan;

/// Single-row verify share driven by weight memory traffic.
const WEIGHT_SHARE: f64 = 0.55;
/// Per-row non-weight verify slope relative to one row.
const ACT_SLOPE: f64 = 0.02;

/// MoE expert count, top-k, and full-pool to dense ratio.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MoeProfile {
    pub experts: usize,
    pub top_k: usize,
    pub moe_to_dense: f64,
}

/// Per-slot marginal acceptance gains for batched draft selection.
#[derive(Clone, Debug)]
pub struct BatchSlot {
    pub limit: usize,
    pub marginals: Vec<f64>,
    pub allow_zero: bool,
}

impl MoeProfile {
    /// Derives a sparse MoE profile from `graph` and `plan`.
    pub fn from_plan(graph: &Graph, plan: &Plan) -> Option<Self> {
        let experts = dim_max(graph, DimName::Experts)?;
        let top_k = dim_max(graph, DimName::TopK)?;
        if top_k == 0 || experts <= top_k {
            return None;
        }
        let mut slot_bytes = vec![0u64; graph.weights.len()];
        for loaded in &plan.weights {
            if let Some(cell) = slot_bytes.get_mut(loaded.weight as usize) {
                *cell = loaded.slot.bytes() as u64;
            }
        }
        let mut is_expert = Vec::with_capacity(graph.weights.len());
        for w in &graph.weights {
            let has =
                w.ty.shape
                    .0
                    .iter()
                    .any(|d| matches!(d, DimExpr::Dim(DimName::Experts)));
            is_expert.push(has);
        }
        let (mut moe_bytes, mut dense_bytes) = (0u64, 0u64);
        for node in &graph.nodes {
            if node.op != Op::Matmul {
                continue;
            }
            let Some(&rhs) = node.args.get(1) else {
                continue;
            };
            let Some(w) = weight_of(graph, rhs) else {
                continue;
            };
            let bytes = slot_bytes[w];
            if is_expert[w] {
                moe_bytes = moe_bytes.saturating_add(bytes);
            } else {
                dense_bytes = dense_bytes.saturating_add(bytes);
            }
        }
        if moe_bytes == 0 || dense_bytes == 0 {
            return None;
        }
        Some(Self {
            experts,
            top_k,
            moe_to_dense: moe_bytes as f64 / dense_bytes as f64,
        })
    }

    /// Expected unique experts activated by `rows` routed tokens.
    pub fn active_experts(&self, rows: usize) -> f64 {
        let e = self.experts as f64;
        let p = (self.top_k as f64 / e).clamp(0.0, 1.0);
        e * (1.0 - (1.0 - p).powi(rows.max(1) as i32))
    }

    /// Verify latency multiplier for `rows` relative to one row.
    pub fn verify_scale(&self, rows: usize) -> f64 {
        let b = row_bucket(rows);
        let e = self.experts as f64;
        let t1 = 1.0 + self.moe_to_dense * (self.top_k as f64 / e);
        let tb = 1.0 + self.moe_to_dense * (self.active_experts(b) / e);
        (1.0 - WEIGHT_SHARE) + WEIGHT_SHARE * (tb / t1) + ACT_SLOPE * b.saturating_sub(1) as f64
    }
}

/// Verify latency for `rows` rows, with optional MoE scaling.
fn batch_verify_ms(rows: usize, base_ms: f64, per_row_ms: f64, moe: Option<MoeProfile>) -> f64 {
    match moe {
        Some(m) => base_ms * m.verify_scale(rows),
        None => base_ms + per_row_ms * row_bucket(rows).saturating_sub(1) as f64,
    }
}

/// Picks per-slot draft counts maximizing expected tokens per ms.
pub fn choose_batch(
    slots: &[BatchSlot],
    levels: &[usize],
    base_rows: usize,
    (base_ms, per_row_ms, draft_ms): (f64, f64, f64),
    moe: Option<MoeProfile>,
) -> Vec<usize> {
    let c = slots.len();
    if c == 0 {
        return Vec::new();
    }
    let batch_draft_ms = draft_ms * (1.0 + 0.1 * c.saturating_sub(1) as f64);
    let step_ms = |k_sum: usize| {
        batch_verify_ms(base_rows + c + k_sum, base_ms, per_row_ms, moe) + batch_draft_ms
    };
    let mut ks = vec![0usize; c];
    let mut e_cur = c as f64;
    let mut cur_k = 0usize;
    let mut best_ks = ks.clone();
    let mut best_r = -1.0f64;
    if slots.iter().all(|s| s.allow_zero) {
        best_r = e_cur / step_ms(0);
    }
    for (i, slot) in slots.iter().enumerate() {
        if slot.limit > 0 {
            ks[i] = 1;
            e_cur += slot.marginals[0];
            cur_k += 1;
        }
    }
    let budgets = batch_budgets(slots, levels, cur_k);
    let r0 = e_cur / step_ms(cur_k);
    if r0 > best_r * (1.0 + 1e-9) {
        best_r = r0;
        best_ks = ks.clone();
    }
    for target_k in budgets {
        while cur_k < target_k {
            let mut best_i = None;
            let mut best_g = -1.0f64;
            for (i, slot) in slots.iter().enumerate() {
                if ks[i] < slot.limit {
                    let g = slot.marginals[ks[i]];
                    if g > best_g {
                        best_g = g;
                        best_i = Some(i);
                    }
                }
            }
            let Some(idx) = best_i else {
                break;
            };
            ks[idx] += 1;
            e_cur += best_g;
            cur_k += 1;
        }
        let r = e_cur / step_ms(cur_k);
        if r > best_r * (1.0 + 1e-9) {
            best_r = r;
            best_ks = ks.clone();
        }
    }
    best_ks
}

fn batch_budgets(slots: &[BatchSlot], levels: &[usize], min_k: usize) -> Vec<usize> {
    let cap = slots.iter().map(|s| s.limit).max().unwrap_or(0);
    let mut out = Vec::new();
    for &lv in levels {
        if lv > cap {
            break;
        }
        let sum: usize = slots.iter().map(|s| lv.min(s.limit)).sum();
        if sum >= min_k {
            out.push(sum);
        }
    }
    let total: usize = slots.iter().map(|s| s.limit).sum();
    if total >= min_k {
        out.push(total);
    }
    out.sort_unstable();
    out.dedup();
    out
}

fn dim_max(graph: &Graph, name: DimName) -> Option<usize> {
    graph
        .dims
        .iter()
        .find(|d| d.name == name)
        .map(|d| d.size.max() as usize)
}

fn weight_of(graph: &Graph, mut id: NodeId) -> Option<usize> {
    for _ in 0..8 {
        let node = graph.node(id);
        match &node.op {
            Op::Weight(w) => return Some(*w as usize),
            Op::Cast(_) | Op::View(_) | Op::Select(Select::Gather) => {
                id = *node.args.first()?;
            }
            _ => return None,
        }
    }
    None
}
