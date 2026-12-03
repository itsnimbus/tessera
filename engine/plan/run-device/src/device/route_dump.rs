//! Diagnostic dumper for per-layer MoE routing counts and bias.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::PathBuf;
use tessera_graph::Bf16;
use tessera_lower::{Arg, Extent, Launch as Call, Plan, Slot};
use tessera_run::{Error, Held};

/// Accumulates per-layer expert routing frequencies across launches.
pub(super) struct RouteDump {
    path: PathBuf,
    plan_id: u64,
    step_to_moe: HashMap<usize, usize>,
    moe_layers: usize,
    experts: usize,
    top_k: usize,
    prefill_tokens: u64,
    decode_tokens: u64,
    prefill_counts: Vec<Vec<u64>>,
    decode_counts: Vec<Vec<u64>>,
    router_bias: Vec<Option<Vec<f32>>>,
}

fn is_route_kernel(name: &str) -> bool {
    matches!(
        name,
        "cuda_moe_route" | "rocm_moe_route" | "cuda_topk_small" | "rocm_topk_small"
    )
}

fn arg_u32(args: &[Arg], idx: usize) -> Option<u32> {
    let Arg::Value(bytes) = args.get(idx)? else {
        return None;
    };
    let raw: [u8; 4] = bytes.as_slice().try_into().ok()?;
    Some(u32::from_le_bytes(raw))
}

fn arg_buf(args: &[Arg], idx: usize) -> Option<(Slot, usize)> {
    match args.get(idx)? {
        Arg::Buffer(slot, Extent::Fixed(skip)) => Some((*slot, *skip)),
        _ => None,
    }
}

fn decode_bias(raw: &[u8], width: usize, bf16: bool) -> Option<Vec<f32>> {
    if bf16 {
        let need = width * 2;
        if raw.len() < need {
            return None;
        }
        Some(
            raw[..need]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f32::from(Bf16(u16::from_le_bytes(*c))))
                .collect(),
        )
    } else {
        let need = width * 4;
        if raw.len() < need {
            return None;
        }
        Some(
            raw[..need]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect(),
        )
    }
}

impl RouteDump {
    pub(super) fn new(path: PathBuf) -> Self {
        Self {
            path,
            plan_id: 0,
            step_to_moe: HashMap::new(),
            moe_layers: 0,
            experts: 0,
            top_k: 0,
            prefill_tokens: 0,
            decode_tokens: 0,
            prefill_counts: Vec::new(),
            decode_counts: Vec::new(),
            router_bias: Vec::new(),
        }
    }

    fn sync_plan(&mut self, plan: &Plan) {
        if self.plan_id == plan.id && !self.step_to_moe.is_empty() {
            return;
        }
        self.plan_id = plan.id;
        self.step_to_moe.clear();
        let mut ord = 0usize;
        for (i, step) in plan.steps.iter().enumerate() {
            if is_route_kernel(step.kernel.name()) {
                self.step_to_moe.insert(i, ord);
                ord += 1;
            }
        }
        if ord > self.moe_layers {
            self.moe_layers = ord;
        }
    }

    /// True when `step` is a tracked routing kernel.
    pub(super) fn tracks(&mut self, plan: &Plan, step: usize) -> bool {
        self.sync_plan(plan);
        self.step_to_moe.contains_key(&step)
    }

    #[cfg(test)]
    pub(super) fn set_moe_layers(&mut self, n: usize) {
        self.moe_layers = n;
    }

    /// Reads routed IDs and router bias after a route launch.
    pub(super) fn record(
        &mut self,
        plan: &Plan,
        step: usize,
        launch: &Call,
        held: &Held,
    ) -> Result<(), Error> {
        self.sync_plan(plan);
        let Some(&moe_idx) = self.step_to_moe.get(&step) else {
            return Ok(());
        };
        let args = &launch.args;
        let (Some(rows), Some(width), Some(k), Some(has_bias), Some(bias_bf16), Some(write_ids)) = (
            arg_u32(args, 5),
            arg_u32(args, 6),
            arg_u32(args, 7),
            arg_u32(args, 10),
            arg_u32(args, 11),
            arg_u32(args, 13),
        ) else {
            return Ok(());
        };
        if write_ids == 0 || rows == 0 || width < 8 || k == 0 {
            return Ok(());
        }
        let Some((ids_slot, ids_skip)) = arg_buf(args, 3) else {
            return Ok(());
        };
        let n_ids = (rows as usize) * (k as usize);
        let raw_ids = held.read_u32s(ids_slot, ids_skip + n_ids)?;
        let ids = &raw_ids[ids_skip..ids_skip + n_ids];
        let bias = if has_bias != 0
            && self.router_bias.get(moe_idx).is_none_or(Option::is_none)
            && let Some((bias_slot, _)) = arg_buf(args, 1)
            && let Ok(bytes) = held.bytes(bias_slot)
        {
            decode_bias(&bytes, width as usize, bias_bf16 != 0)
        } else {
            None
        };
        self.accumulate(moe_idx, rows as u64, width as usize, k as usize, ids, bias);
        if moe_idx + 1 == self.moe_layers {
            self.flush();
        }
        Ok(())
    }

    pub(super) fn accumulate(
        &mut self,
        moe_idx: usize,
        rows: u64,
        experts: usize,
        top_k: usize,
        ids: &[u32],
        bias: Option<Vec<f32>>,
    ) {
        if self.experts == 0 {
            self.experts = experts;
            self.top_k = top_k;
        }
        if experts != self.experts {
            return;
        }
        let need = (moe_idx + 1).max(self.moe_layers);
        if self.prefill_counts.len() < need {
            self.prefill_counts
                .resize_with(need, || vec![0u64; experts]);
            self.decode_counts.resize_with(need, || vec![0u64; experts]);
            self.router_bias.resize_with(need, || None);
        }
        if let Some(b) = bias
            && b.len() == experts
        {
            self.router_bias[moe_idx] = Some(b);
        }
        if moe_idx == 0 {
            if rows > 1 {
                self.prefill_tokens += rows;
            } else {
                self.decode_tokens += rows;
            }
        }
        let dst = if rows > 1 {
            &mut self.prefill_counts[moe_idx]
        } else {
            &mut self.decode_counts[moe_idx]
        };
        for &id in ids {
            if let Some(cell) = dst.get_mut(id as usize) {
                *cell += 1;
            }
        }
    }

    /// Formats accumulated routing counts and biases as compact JSON.
    pub(super) fn to_json(&self) -> String {
        let mut s = String::with_capacity(self.prefill_counts.len() * self.experts * 8 + 256);
        let _ = write!(
            s,
            "{{\"moe_layers\":{},\"experts\":{},\"top_k\":{},\"prefill_tokens\":{},\"decode_tokens\":{},\"prefill_counts\":[",
            self.prefill_counts.len(),
            self.experts,
            self.top_k,
            self.prefill_tokens,
            self.decode_tokens
        );
        for (l, row) in self.prefill_counts.iter().enumerate() {
            if l > 0 {
                s.push(',');
            }
            s.push('[');
            for (e, &v) in row.iter().enumerate() {
                if e > 0 {
                    s.push(',');
                }
                let _ = write!(s, "{v}");
            }
            s.push(']');
        }
        s.push_str("],\"decode_counts\":[");
        for (l, row) in self.decode_counts.iter().enumerate() {
            if l > 0 {
                s.push(',');
            }
            s.push('[');
            for (e, &v) in row.iter().enumerate() {
                if e > 0 {
                    s.push(',');
                }
                let _ = write!(s, "{v}");
            }
            s.push(']');
        }
        s.push_str("],\"router_bias\":[");
        for (l, opt) in self.router_bias.iter().enumerate() {
            if l > 0 {
                s.push(',');
            }
            match opt {
                Some(row) => {
                    s.push('[');
                    for (e, &v) in row.iter().enumerate() {
                        if e > 0 {
                            s.push(',');
                        }
                        if v.is_finite() {
                            let _ = write!(s, "{v:.6}");
                        } else {
                            s.push_str("0.0");
                        }
                    }
                    s.push(']');
                }
                None => s.push_str("null"),
            }
        }
        s.push_str("]}\n");
        s
    }

    pub(super) fn flush(&self) {
        let json = self.to_json();
        let tmp = self
            .path
            .with_extension(format!("tmp.{}", std::process::id()));
        if std::fs::write(&tmp, json.as_bytes()).is_ok() {
            let _ = std::fs::rename(&tmp, &self.path);
        }
    }
}
