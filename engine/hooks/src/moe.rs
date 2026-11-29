//! MoE routing, weight-traffic profile, and batch draft-length selection.

use crate::row_bucket;
use std::collections::BTreeMap;
use tessera_graph::{DimExpr, DimName, Graph, NodeId, Op, Select};
use tessera_lower::Plan;

/// Single-row verify share driven by weight memory traffic.
const WEIGHT_SHARE: f64 = 0.55;
/// Per-row non-weight verify slope relative to one row.
const ACT_SLOPE: f64 = 0.02;
/// EMA smoothing factor for warm latency observations.
const EMA_ALPHA: f64 = 0.25;
/// Consecutive zero-draft rounds before forcing a recovery probe.
const ZERO_PROBE_EVERY: u8 = 8;

/// Online EMA latency calibrator for verify buckets and draft batches.
#[derive(Clone, Debug, Default)]
pub struct LatencyCal {
    verify: BTreeMap<usize, (f64, u32)>,
    draft: BTreeMap<usize, (f64, u32)>,
    zero_streak: u8,
}

impl LatencyCal {
    fn record(map: &mut BTreeMap<usize, (f64, u32)>, key: usize, ms: f64) {
        if !ms.is_finite() || ms <= 0.0 {
            return;
        }
        match map.get_mut(&key) {
            None => {
                // Skip first sample per key to avoid cold compile spikes.
                map.insert(key, (ms, 0));
            }
            Some((ema, n)) if *n == 0 => {
                *ema = ms;
                *n = 1;
            }
            Some((ema, n)) => {
                let clamped = ms.clamp(*ema * 0.5, *ema * 2.0);
                *ema += EMA_ALPHA * (clamped - *ema);
                *n = n.saturating_add(1);
            }
        }
    }

    /// Records an observed target verify duration for `rows` rows.
    pub fn record_verify(&mut self, rows: usize, ms: f64) {
        Self::record(&mut self.verify, row_bucket(rows), ms);
    }

    /// Records an observed drafter batch duration for `slots` slots.
    pub fn record_draft(&mut self, slots: usize, ms: f64) {
        if slots > 0 {
            Self::record(&mut self.draft, slots, ms);
        }
    }

    fn estimate(
        map: &BTreeMap<usize, (f64, u32)>,
        key: usize,
        fallback: impl Fn(usize) -> f64,
    ) -> f64 {
        if let Some(&(ema, n)) = map.get(&key)
            && n > 0
        {
            return ema;
        }
        let mut nearest: Option<(usize, f64)> = None;
        for (&k, &(ema, n)) in map {
            if n == 0 {
                continue;
            }
            let dist = k.abs_diff(key);
            if nearest.is_none_or(|(bk, _)| dist < bk.abs_diff(key)) {
                nearest = Some((k, ema));
            }
        }
        let base = fallback(key);
        let Some((ref_k, ref_ema)) = nearest else {
            return base;
        };
        let ref_base = fallback(ref_k);
        if ref_base > 0.0 {
            base * (ref_ema / ref_base)
        } else {
            base
        }
    }

    /// Calibrated verify latency in milliseconds for `rows` rows.
    pub fn verify_ms(&self, rows: usize, fallback: impl Fn(usize) -> f64) -> f64 {
        Self::estimate(&self.verify, row_bucket(rows), fallback)
    }

    /// Calibrated drafter latency in milliseconds for `slots` slots.
    pub fn draft_ms(&self, slots: usize, fallback: impl Fn(usize) -> f64) -> f64 {
        Self::estimate(&self.draft, slots.max(1), fallback)
    }

    fn allow_zero_now(&self, allow: bool) -> bool {
        allow && self.zero_streak < ZERO_PROBE_EVERY
    }

    fn note_choice(&mut self, ks: &[usize]) {
        if !ks.is_empty() && ks.iter().all(|&k| k == 0) {
            self.zero_streak = self.zero_streak.saturating_add(1);
        } else {
            self.zero_streak = 0;
        }
    }
}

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
    cal: Option<&mut LatencyCal>,
) -> Vec<usize> {
    let c = slots.len();
    if c == 0 {
        return Vec::new();
    }
    let fb_draft = |n: usize| draft_ms * (1.0 + 0.1 * n.saturating_sub(1) as f64);
    let fb_verify = |rows: usize| batch_verify_ms(rows, base_ms, per_row_ms, moe);
    let d_ms = match cal.as_deref() {
        Some(lc) => lc.draft_ms(c, fb_draft),
        None => fb_draft(c),
    };
    let step_ms = |k_sum: usize| {
        let rows = base_rows + c + k_sum;
        let v_ms = match cal.as_deref() {
            Some(lc) => lc.verify_ms(rows, fb_verify),
            None => fb_verify(rows),
        };
        v_ms + d_ms
    };
    let mut ks = vec![0usize; c];
    let mut e_cur = c as f64;
    let mut cur_k = 0usize;
    let mut best_ks = ks.clone();
    let mut best_r = -1.0f64;
    let allow_zero = slots.iter().all(|s| s.allow_zero)
        && cal.as_deref().is_none_or(|lc| lc.allow_zero_now(true));
    if allow_zero {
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
    if let Some(lc) = cal {
        lc.note_choice(&best_ks);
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
