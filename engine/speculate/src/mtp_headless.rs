//! Headless MTP drafting via target's shared unembed entry.

use crate::mtp_draft::{MtpDrafter, MtpJob, MtpSpan};
use crate::spec_len::SpecLen;
use tessera_engine_hooks::{Error, Hooks, TapsBuf, TapsIn, row_bucket};
use tessera_interp::Tensor;
use tessera_lower::{Slot, Wants};

/// Pads `v` to `filled` by repeating its last item.
pub(crate) fn pad_tail<T: Copy>(v: &mut Vec<T>, filled: usize) {
    if let Some(&last) = v.last() {
        v.resize(filled, last);
    }
}

/// Extracts `width` floats at `col_off` from each strided row.
pub(crate) fn take_cols(
    src: &[f32],
    rows: usize,
    stride: usize,
    col_off: usize,
    width: usize,
) -> Vec<f32> {
    let mut out = Vec::with_capacity(rows * width);
    for r in 0..rows {
        let lo = r * stride + col_off;
        out.extend_from_slice(&src[lo..lo + width]);
    }
    out
}

/// Coarse row buckets for 1-layer MTP launches.
pub(crate) fn mtp_row_bucket(m: usize) -> usize {
    if m <= 4 {
        m.max(1)
    } else {
        m.next_power_of_two()
    }
}

/// All `mtp_row_bucket` values up to `cap`.
pub(crate) fn mtp_buckets(cap: usize) -> Vec<usize> {
    let mut out = Vec::new();
    for n in 1..=4usize {
        if n <= cap {
            out.push(n);
        }
    }
    let mut p = 8usize;
    while p <= cap {
        out.push(p);
        p <<= 1;
    }
    out
}

/// Top-1 softmax log-probability over `k` descending logits for `row`.
pub(crate) fn row_lp(vals: &[f32], row: usize, k: usize) -> f32 {
    let slice = &vals[row * k..(row + 1) * k];
    let best = slice[0];
    if !best.is_finite() {
        return f32::NAN;
    }
    let mut sum = 0.0f32;
    for &v in slice {
        sum += (v - best).exp();
    }
    if sum > 0.0 { -sum.ln() } else { f32::NAN }
}

pub(crate) fn push_picks(
    has_head: bool,
    wants: Wants,
    feeds: &mut Vec<Option<Tensor>>,
    build: impl FnOnce() -> Vec<u32>,
) -> usize {
    if !has_head {
        return 1;
    }
    let mut picks = if wants == Wants::NONE {
        vec![0u32]
    } else {
        build()
    };
    let n = mtp_row_bucket(picks.len());
    pad_tail(&mut picks, n);
    feeds.push(Some(Tensor::u32(vec![n], picks)));
    n
}

pub(crate) enum ChainHid {
    Dev(Vec<u64>),
    Host(Vec<Vec<f32>>),
}

impl ChainHid {
    pub(crate) fn read(
        drafter: &MtpDrafter,
        slot: Slot,
        rows: &[usize],
        hidden: usize,
    ) -> Result<Self, Error> {
        if slot.form.name() == "f32"
            && let Some(base) = drafter.address(slot)
        {
            return Ok(Self::Dev(
                rows.iter()
                    .map(|&r| base + (r * hidden * 4) as u64)
                    .collect(),
            ));
        }
        let floats = drafter.read_floats(slot)?;
        Ok(Self::Host(
            rows.iter()
                .map(|&r| floats[r * hidden..(r + 1) * hidden].to_vec())
                .collect(),
        ))
    }

    pub(crate) fn at(&self, i: usize) -> TapsIn<'_> {
        match self {
            Self::Dev(addrs) => TapsIn::Device {
                addr: addrs[i],
                rows: 1,
                stride: 0,
            },
            Self::Host(rows) => TapsIn::Host(&rows[i]),
        }
    }
}

/// Runs the first batched MTP pass across `jobs`.
pub(crate) fn run_first_batch(
    target: &mut dyn Hooks,
    drafter: &mut MtpDrafter,
    jobs: &[MtpJob<'_>],
    taps: &TapsBuf,
    dual_stride: Option<(usize, usize)>,
    wants: Wants,
    wait: bool,
) -> Result<(Vec<Slot>, Vec<usize>), Error> {
    let hidden = drafter.hidden();
    let (col_off, stride) = dual_stride.unwrap_or((0, hidden));
    let mut end_rows = Vec::with_capacity(jobs.len());
    let mut total_rows = 0usize;
    for j in jobs {
        total_rows += j.tokens.len();
        end_rows.push(total_rows - 1);
    }
    let host_slices: Vec<Vec<f32>> = match taps {
        TapsBuf::Host(v) if col_off > 0 => jobs
            .iter()
            .map(|j| {
                take_cols(
                    &v[j.tap_row_off * stride..],
                    j.tokens.len(),
                    stride,
                    col_off,
                    hidden,
                )
            })
            .collect(),
        _ => Vec::new(),
    };
    let spans: Vec<MtpSpan<'_>> = jobs
        .iter()
        .enumerate()
        .map(|(i, j)| {
            let h = match taps {
                TapsBuf::Device { addr, .. } => TapsIn::Device {
                    addr: *addr + ((j.tap_row_off * stride + col_off) * 4) as u64,
                    rows: j.tokens.len(),
                    stride: if col_off > 0 { stride } else { 0 },
                },
                TapsBuf::Host(_) if col_off > 0 => TapsIn::Host(&host_slices[i]),
                TapsBuf::Host(v) => {
                    let lo = j.tap_row_off * hidden;
                    let hi = lo + j.tokens.len() * hidden;
                    TapsIn::Host(&v[lo..hi])
                }
            };
            MtpSpan {
                slot: j.slot,
                start_pos: j.old_start,
                tokens: j.tokens,
                hidden: h,
            }
        })
        .collect();
    let outs = drafter.run_batch(target, &spans, wants, wait)?;
    Ok((outs, end_rows))
}

/// Flushes prompt prefix rows before drafting from the anchor.
pub(crate) fn split_tail_prefill(
    target: &mut dyn Hooks,
    drafter: &mut MtpDrafter,
    slot: u32,
    pos: usize,
    pending: Vec<u32>,
    taps: TapsBuf,
    hidden: usize,
) -> Result<(u32, Vec<u32>, TapsBuf), Error> {
    if pending.len() <= 1 {
        return Ok((pos as u32, pending, taps));
    }
    let prefix = pending.len() - 1;
    let prefix_in = match &taps {
        TapsBuf::Device { addr, .. } => TapsIn::Device {
            addr: *addr,
            rows: prefix,
            stride: 0,
        },
        TapsBuf::Host(v) => TapsIn::Host(&v[..prefix * hidden]),
    };
    drafter.run_taps(
        target,
        slot,
        pos as u32,
        &pending[..prefix],
        prefix_in,
        Wants::NONE,
        true,
    )?;
    let last_taps = match taps {
        TapsBuf::Device { slot, addr, .. } => TapsBuf::Device {
            slot,
            addr: addr + (prefix * hidden * 4) as u64,
            rows: 1,
        },
        TapsBuf::Host(v) => TapsBuf::Host(v[prefix * hidden..].to_vec()),
    };
    let anchor = *pending.last().expect("anchor");
    Ok(((pos + prefix) as u32, vec![anchor], last_taps))
}

/// Unembeds the last headless MTP row on target.
pub(crate) fn read_last_ext(
    target: &mut dyn Hooks,
    drafter: &MtpDrafter,
    outputs: &[Slot],
    rows: usize,
    keep_hidden: bool,
    vocab: Option<usize>,
    want_lp: bool,
) -> Result<(u32, Option<f32>, TapsBuf), Error> {
    let hidden = drafter.hidden();
    let slot = outputs[0];
    if slot.form.name() == "f32"
        && let Some(base) = drafter.address(slot)
    {
        let addr = base + ((rows - 1) * hidden * 4) as u64;
        let (ids, lps) = target.pick_hidden_ext(Some(addr), None, 1, vocab, want_lp)?;
        let lp = lps.and_then(|v| v.first().copied());
        let taps = if keep_hidden {
            TapsBuf::Device {
                slot,
                addr,
                rows: 1,
            }
        } else {
            TapsBuf::Host(Vec::new())
        };
        return Ok((ids[0], lp, taps));
    }
    let floats = drafter.read_floats(slot)?;
    let from = (rows - 1) * hidden;
    let row = &floats[from..from + hidden];
    let (ids, lps) = target.pick_hidden_ext(None, Some(row), 1, vocab, want_lp)?;
    let lp = lps.and_then(|v| v.first().copied());
    let taps = if keep_hidden {
        TapsBuf::Host(row.to_vec())
    } else {
        TapsBuf::Host(Vec::new())
    };
    Ok((ids[0], lp, taps))
}

/// Runs solo headless MTP drafting with optional confidence-gated early stop.
#[allow(clippy::too_many_arguments)]
pub(crate) fn draft_mtp_headless(
    target: &mut dyn Hooks,
    drafter: &mut MtpDrafter,
    spec: &SpecLen,
    (slot, start_pos, start, avail): (u32, u32, usize, usize),
    tokens: &[u32],
    taps: &TapsBuf,
    dual_stride: Option<(usize, usize)>,
    vocab: Option<usize>,
) -> Result<(Vec<u32>, Option<Vec<f32>>), Error> {
    let hidden = drafter.hidden();
    let wants = drafter.wants();
    let (col_off, stride) = dual_stride.unwrap_or((0, hidden));
    let host_slice = match taps {
        TapsBuf::Host(v) if col_off > 0 => {
            Some(take_cols(v, tokens.len(), stride, col_off, hidden))
        }
        _ => None,
    };
    let h = match taps {
        TapsBuf::Device { addr, .. } => TapsIn::Device {
            addr: *addr + (col_off * 4) as u64,
            rows: tokens.len(),
            stride: if col_off > 0 { stride } else { 0 },
        },
        TapsBuf::Host(_) if col_off > 0 => TapsIn::Host(host_slice.as_deref().unwrap()),
        TapsBuf::Host(v) => TapsIn::Host(&v[..tokens.len() * hidden]),
    };
    let gpu = matches!(taps, TapsBuf::Device { .. });
    let adaptive = spec.is_adaptive();
    let chain_n = if adaptive { avail } else { spec.chain(avail) };
    if chain_n == 0 {
        return Ok((Vec::new(), None));
    }
    let outs = drafter.run_taps(target, slot, start_pos, tokens, h, wants, !gpu)?;
    let (tok0, lp0, mut hid) = read_last_ext(
        target,
        drafter,
        &outs,
        tokens.len(),
        chain_n > 1,
        vocab,
        adaptive,
    )?;
    let mut drafts = Vec::with_capacity(chain_n);
    let mut lps = Vec::with_capacity(chain_n);
    drafts.push(tok0);
    if let Some(lp) = lp0 {
        lps.push(lp);
    }
    while drafts.len() < chain_n {
        if adaptive && !spec.more((!lps.is_empty()).then_some(&lps), drafts.len()) {
            break;
        }
        let tok = [*drafts.last().unwrap()];
        let pos = (start - 1 + drafts.len()) as u32;
        let step_out = drafter.run_taps(target, slot, pos, &tok, hid.as_in(), wants, !gpu)?;
        let keep = drafts.len() + 1 < chain_n;
        let (next_tok, next_lp, next_hid) =
            read_last_ext(target, drafter, &step_out, 1, keep, vocab, adaptive)?;
        drafts.push(next_tok);
        if let Some(lp) = next_lp {
            lps.push(lp);
        }
        hid = next_hid;
    }
    let lp_slice = (!lps.is_empty()).then_some(lps.as_slice());
    let keep = spec.choose(lp_slice, drafts.len(), drafts.len());
    drafts.truncate(keep);
    lps.truncate(keep);
    Ok((drafts, (!lps.is_empty()).then_some(lps)))
}

/// Per-stream drafted token lists paired with optional softmax log-probs.
pub(crate) type BatchDrafts = (Vec<Vec<u32>>, Vec<Vec<f32>>, usize);

/// Runs batched headless MTP drafting with optional multi-slot adaptive pruning.
#[allow(clippy::too_many_arguments)]
pub(crate) fn draft_batch_headless(
    target: &mut dyn Hooks,
    drafter: &mut MtpDrafter,
    jobs: &[MtpJob<'_>],
    taps: &TapsBuf,
    dual_stride: Option<(usize, usize)>,
    chain_n: usize,
    specs: &[SpecLen],
    vocab: Option<usize>,
) -> Result<BatchDrafts, Error> {
    let n = jobs.len();
    if n == 0 || chain_n == 0 {
        return Ok((vec![Vec::new(); n], vec![Vec::new(); n], 0));
    }
    let hidden = drafter.hidden();
    let wants = drafter.wants();
    let gpu = matches!(taps, TapsBuf::Device { .. });
    let adaptive = specs.len() == n && specs.iter().all(SpecLen::is_adaptive);
    let (first_out, end_rows) =
        run_first_batch(target, drafter, jobs, taps, dual_stride, wants, !gpu)?;
    let tap_slot = first_out[0];
    let mut out: Vec<Vec<u32>> = vec![Vec::with_capacity(chain_n); n];
    let mut lps: Vec<Vec<f32>> = vec![Vec::with_capacity(chain_n); n];
    let mut cur_dev: Option<Vec<u64>> = None;
    let mut cur_rows: Vec<Vec<f32>> = Vec::new();
    if tap_slot.form.name() == "f32"
        && let Some(base) = drafter.address(tap_slot)
    {
        let addrs: Vec<u64> = end_rows
            .iter()
            .map(|&r| base + (r * hidden * 4) as u64)
            .collect();
        let (ids, lp_opt) = target.pick_hidden_rows(&addrs, vocab, adaptive)?;
        for i in 0..n {
            out[i].push(ids[i]);
            if let Some(ref lp_vec) = lp_opt {
                lps[i].push(lp_vec[i]);
            }
        }
        cur_dev = Some(addrs);
    } else {
        let prev_hid = drafter.read_floats(tap_slot)?;
        for (i, &r) in end_rows.iter().enumerate() {
            let row = &prev_hid[r * hidden..(r + 1) * hidden];
            let (ids, lp_opt) = target.pick_hidden_ext(None, Some(row), 1, vocab, adaptive)?;
            out[i].push(ids[0]);
            if let Some(lp_vec) = lp_opt {
                lps[i].push(lp_vec[0]);
            }
            cur_rows.push(row.to_vec());
        }
    }
    for step in 1..chain_n {
        if adaptive && !batch_should_chain(specs, &lps, step, target.stateful()) {
            break;
        }
        let toks: Vec<[u32; 1]> = out.iter().map(|v| [*v.last().unwrap()]).collect();
        let step_spans: Vec<MtpSpan<'_>> = jobs
            .iter()
            .enumerate()
            .map(|(i, j)| MtpSpan {
                slot: j.slot,
                start_pos: (j.new_start - 1 + step) as u32,
                tokens: &toks[i],
                hidden: match &cur_dev {
                    Some(addrs) => TapsIn::Device {
                        addr: addrs[i],
                        rows: 1,
                        stride: 0,
                    },
                    None => TapsIn::Host(&cur_rows[i]),
                },
            })
            .collect();
        let outs = drafter.run_batch(target, &step_spans, wants, !gpu)?;
        let tap_slot = outs[0];
        if tap_slot.form.name() == "f32"
            && let Some(base) = drafter.address(tap_slot)
        {
            let mut addrs = Vec::with_capacity(n);
            let (ids, lp_opt) = target.pick_hidden_ext(Some(base), None, n, vocab, adaptive)?;
            for i in 0..n {
                out[i].push(ids[i]);
                if let Some(ref lp_vec) = lp_opt {
                    lps[i].push(lp_vec[i]);
                }
                addrs.push(base + (i * hidden * 4) as u64);
            }
            cur_dev = Some(addrs);
        } else {
            let prev_hid = drafter.read_floats(tap_slot)?;
            let (ids, lp_opt) =
                target.pick_hidden_ext(None, Some(&prev_hid[..n * hidden]), n, vocab, adaptive)?;
            cur_rows.clear();
            for i in 0..n {
                out[i].push(ids[i]);
                if let Some(ref lp_vec) = lp_opt {
                    lps[i].push(lp_vec[i]);
                }
                cur_rows.push(prev_hid[i * hidden..(i + 1) * hidden].to_vec());
            }
            cur_dev = None;
        }
    }
    let steps = out[0].len();
    if adaptive {
        prune_batch_drafts(&mut out, &mut lps, specs, target.stateful());
    }
    Ok((out, lps, steps))
}

/// Effective verify rows across decode and tiled kernels.
pub(crate) fn verify_tile_rows(rows: usize) -> usize {
    let bucket = row_bucket(rows);
    if bucket <= 8 {
        bucket
    } else {
        bucket.next_power_of_two()
    }
}

/// Best `(keep_m, rate)` for sorted survival candidates.
fn pick_batch_prefix(
    cands: &[(f64, usize, usize)],
    n: usize,
    drafted: usize,
    cost: crate::spec_len::CostModel,
    stateful: bool,
) -> (usize, f64) {
    let commit_ms = if stateful {
        cost.commit_ms * n as f64
    } else {
        0.0
    };
    let base_draft_ms = cost.draft_ms(drafted);
    let mut best_m = 0usize;
    let mut best_rate = (n as f64) / (cost.verify_ms(verify_tile_rows(n)) + base_draft_ms);
    let mut sum_e = n as f64;
    for (idx, &(s_val, _, _)) in cands.iter().enumerate() {
        sum_e += s_val;
        let m = idx + 1;
        let step_ms = cost.verify_ms(verify_tile_rows(n + m)) + commit_ms + base_draft_ms;
        let rate = sum_e / step_ms;
        if rate > best_rate * (1.0 + 1e-9) {
            best_rate = rate;
            best_m = m;
        }
    }
    (best_m, best_rate)
}

/// Sorted `(survival, stream, depth)` candidates for `specs` and `lps`.
fn batch_cands(
    specs: &[SpecLen],
    lps: &[Vec<f32>],
    depth: usize,
    extra: bool,
) -> Vec<(f64, usize, usize)> {
    let n = specs.len();
    let mut cands = Vec::with_capacity(n * (depth + usize::from(extra)));
    for i in 0..n {
        let mut s_prod = 1.0f64;
        for j in 1..=depth {
            s_prod *= specs[i].cond(j, lps[i].get(j - 1).copied());
            cands.push((s_prod, i, j));
        }
        if extra {
            s_prod *= specs[i].cond(depth + 1, None);
            cands.push((s_prod, i, depth + 1));
        }
    }
    cands.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    cands
}

/// Whether another batched MTP step beats its marginal cost.
pub(crate) fn batch_should_chain(
    specs: &[SpecLen],
    lps: &[Vec<f32>],
    step: usize,
    stateful: bool,
) -> bool {
    let n = specs.len();
    if n == 1 {
        let slice = (!lps[0].is_empty()).then_some(lps[0].as_slice());
        return specs[0].more(slice, step);
    }
    let cost = specs[0].cost;
    let cur = batch_cands(specs, lps, step, false);
    let (_, cur_rate) = pick_batch_prefix(&cur, n, step, cost, stateful);
    let next = batch_cands(specs, lps, step, true);
    let (_, next_rate) = pick_batch_prefix(&next, n, step + 1, cost, stateful);
    next_rate > cur_rate * (1.0 + 1e-9)
}

/// Prunes per-stream drafts to maximize aggregate tokens per millisecond.
pub(crate) fn prune_batch_drafts(
    out: &mut [Vec<u32>],
    lps: &mut [Vec<f32>],
    specs: &[SpecLen],
    stateful: bool,
) {
    let n = out.len();
    if n == 0 || out[0].is_empty() {
        return;
    }
    if n == 1 {
        let drafted = out[0].len();
        let lp_slice = (!lps[0].is_empty()).then_some(lps[0].as_slice());
        let keep = specs[0].choose(lp_slice, drafted, drafted);
        out[0].truncate(keep);
        lps[0].truncate(keep);
        return;
    }
    let drafted = out[0].len();
    let cands = batch_cands(specs, lps, drafted, false);
    let (best_m, _) = pick_batch_prefix(&cands, n, drafted, specs[0].cost, stateful);
    let mut keep_k = vec![0usize; n];
    for &(_, i, j) in &cands[..best_m] {
        keep_k[i] = keep_k[i].max(j);
    }
    for i in 0..n {
        out[i].truncate(keep_k[i]);
        lps[i].truncate(keep_k[i]);
    }
}
