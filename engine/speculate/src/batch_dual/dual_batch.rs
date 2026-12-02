//! Batched multi-slot DFlash drafting inside dual-drafter `BatchMtp`.

use super::{
    DualPeer, alloc_batch_drafts, initial_dflash_base, pack_prefill, run_dflash_chunks,
    run_dflash_chunks_with, run_prefill_taps,
};
use crate::batch_spec::{BatchMtp, PrefillSeq, retire_finished, verify_rows};
use crate::dual::{DualSelector, read_dev_cols};
use crate::mtp_draft::{MtpJob, flush_mtp, take_cols};
use crate::spec_loop::span;
use crate::speculate::TapJob;
use std::collections::VecDeque;
use std::time::Instant;
use tessera_engine_hooks::adaptive::{Mode, SlotRates};
use tessera_engine_hooks::sample::Sampler;
use tessera_engine_hooks::{Error, TapsBuf, TapsIn, TokenLogprob};

/// Per-sequence DFlash + MTP state during multi-slot dual decoding.
pub(crate) struct BatchDfSeq {
    pub(crate) selector: DualSelector,
    pub(crate) rates: SlotRates,
    pub(crate) last_lp: Option<Vec<f32>>,
    pub(crate) d_base: usize,
    pub(crate) d_ctx_pos: usize,
    pub(crate) m_start: u32,
    pub(crate) m_tokens: Vec<u32>,
    pub(crate) m_taps: Vec<f32>,
}

struct DualDfJob {
    active_idx: usize,
    slot: u32,
    old_start: usize,
    new_start: usize,
    d_old: usize,
    d_new: usize,
    anchor: u32,
    tap_row_off: usize,
    commit: usize,
    avail: usize,
    committed: Vec<u32>,
}

fn batch_want_mtp(
    peer: &DualPeer<'_>,
    df: &BatchDfSeq,
    can_df: bool,
    any_dflash: bool,
    other_rows: usize,
    depth: usize,
) -> bool {
    if !can_df {
        return true;
    }
    if df.rates.mode() != Mode::Prose {
        return false;
    }
    let use_mtp = df.selector.use_mtp();
    let dwell = if use_mtp {
        df.selector.dwell()
    } else {
        (df.selector.dwell() / 2).max(1)
    };
    if df.selector.since() < dwell {
        return use_mtp;
    }
    let dcost = df.selector.dflash.cost;
    let mcost = df.selector.mtp.cost;
    let use_ekf = peer.adaptive.cost_observations() > 0;
    let max_k = df.selector.dflash.max_k();
    let mut df_rate = 0.0f64;
    for &lvl in df.selector.dflash.levels() {
        let k = lvl.min(max_k);
        let e = peer.adaptive.expected_slot(&df.rates, k);
        let rows = other_rows + k + 1;
        let ms = if use_ekf {
            peer.adaptive.step_cost(rows)
        } else {
            dcost.verify_ms(rows) + dcost.draft_ms(k)
        };
        df_rate = df_rate.max(e / ms);
    }
    let mk = depth.min(df.selector.mtp.max_k());
    let extra_ms = if any_dflash {
        mcost.draft_ms(mk)
    } else {
        mcost.draft_ms(mk) - dcost.draft_round_ms
    };
    let mut mtp_rate = 0.0f64;
    for k in 1..=mk {
        let e = df.selector.mtp.ratio(k, None, mk).0;
        let rows = other_rows + k + 1;
        let base = if use_ekf {
            peer.adaptive.step_cost(rows)
        } else {
            dcost.verify_ms(rows) + dcost.draft_round_ms
        };
        mtp_rate = mtp_rate.max(e / (base + extra_ms).max(1.0));
    }
    let gain = 1.0 + df.selector.margin();
    match use_mtp {
        true => mtp_rate * gain >= df_rate,
        false => mtp_rate > df_rate * gain,
    }
}

fn is_sampled_final(seq: &PrefillSeq) -> bool {
    !seq.request.fast_greedy() && seq.request.tokens.len() - seq.pos == 1
}

fn read_cols_at(
    runner: &dyn tessera_run::Run,
    buf: &TapsBuf,
    row_off: usize,
    rows: usize,
    stride: usize,
    col_off: usize,
    width: usize,
) -> Result<Vec<f32>, Error> {
    if rows == 0 {
        return Ok(Vec::new());
    }
    match buf {
        TapsBuf::Device { slot, .. } => {
            let shifted = tessera_lower::Slot {
                offset: slot.offset + (row_off * stride) * 4,
                ..*slot
            };
            read_dev_cols(runner, shifted, rows, stride, col_off, width)
        }
        TapsBuf::Host(v) => {
            let lo = row_off * stride;
            let hi = lo + rows * stride;
            Ok(take_cols(&v[lo..hi], rows, stride, col_off, width))
        }
    }
}

fn host_d_taps(buf: &TapsBuf, rows: usize, d_w: usize, total: usize) -> Option<Vec<f32>> {
    match buf {
        TapsBuf::Host(v) => Some(take_cols(v, rows, total, 0, d_w)),
        TapsBuf::Device { .. } => None,
    }
}

fn dual_d_taps<'a>(
    buf: &'a TapsBuf,
    host_buf: Option<&'a [f32]>,
    row_off: usize,
    rows: usize,
    d_w: usize,
    total: usize,
) -> TapsIn<'a> {
    match buf {
        TapsBuf::Device { addr, .. } => TapsIn::Device {
            addr: *addr + (row_off * total * 4) as u64,
            rows,
            stride: total,
        },
        TapsBuf::Host(_) => {
            let h = host_buf.expect("host d_taps");
            TapsIn::Host(&h[row_off * d_w..(row_off + rows) * d_w])
        }
    }
}

impl BatchMtp<'_> {
    pub(crate) fn initial_df_base(&self, rem: usize) -> usize {
        let Some(peer) = &self.dual else {
            return 0;
        };
        initial_dflash_base(
            rem,
            peer.block,
            peer.draft_ctx,
            self.core.prefill_chunk,
            peer.dflash.sliding_window(),
        )
    }

    /// Packed multi-slot prefill when `dflash.slots() > 1`.
    pub(crate) fn dual_prefill_step(&mut self) -> Result<(), Error> {
        if self.prefilling.iter().any(is_sampled_final) {
            return self.dual_prefill_sampled_finals();
        }
        let (rows, packed) = loop {
            let (rows, mut packed) = pack_prefill(
                &mut self.prefilling,
                self.core.prefill_chunk,
                0,
                |s| {
                    (
                        s.slot,
                        s.pos,
                        s.request.tokens.len(),
                        s.request.fast_greedy(),
                    )
                },
                |s| &s.request.tokens,
            );
            match self.ensure_pages(&rows) {
                Ok(()) => break (rows, packed),
                Err(Error::Kept(tessera_kv::Error::NoRoom(_))) => {
                    let paused_packed = packed
                        .iter()
                        .rposition(|s| !self.core.target.has_slot_visual(s.seq.slot))
                        .or_else(|| (!packed.is_empty()).then(|| packed.len() - 1));
                    if let Some(idx) = paused_packed
                        && (packed.len() > 1 || !self.active.is_empty())
                    {
                        let victim = packed.remove(idx).seq;
                        for s in packed.into_iter().rev() {
                            self.prefilling.push_front(s.seq);
                        }
                        self.pause_prefill_seq(victim);
                        if self.prefilling.is_empty() {
                            return Ok(());
                        }
                        continue;
                    }
                    for s in packed.into_iter().rev() {
                        self.prefilling.push_front(s.seq);
                    }
                    if self.preempt_other(false) {
                        if self.prefilling.is_empty() {
                            return Ok(());
                        }
                        continue;
                    }
                    return Err(Error::Kept(tessera_kv::Error::NoRoom(1)));
                }
                Err(e) => return Err(e),
            }
        };
        let (ids, raw_taps) =
            run_prefill_taps(self.core.target, &rows, &packed, |s| s.request.tokens.len())?;
        let (d_w, m_w, block, draft_ctx) = {
            let p = self.dual.as_ref().expect("dual peer");
            (p.d_width, p.m_width, p.block, p.draft_ctx)
        };
        let total = d_w + m_w;
        let host_d = host_d_taps(&raw_taps, rows.len(), d_w, total);
        let mut pick_i = 0usize;
        let mut jobs = Vec::new();
        for mut s in packed {
            let n = s.seq.request.tokens.len();
            let end = s.pos0 + s.len;
            if end < n {
                let shifted = &s.seq.request.tokens[s.pos0 + 1..end + 1];
                self.run_mtp_prefill_chunk(
                    s.seq.slot,
                    s.pos0 as u32,
                    shifted,
                    &raw_taps,
                    s.off,
                    (d_w, m_w),
                )?;
                s.seq.mtp_valid = end;
                if end > s.seq.drop_before && end - s.seq.drop_before + block <= draft_ctx {
                    let start = s.pos0.max(s.seq.drop_before);
                    let skip = start - s.pos0;
                    let taps_in = dual_d_taps(
                        &raw_taps,
                        host_d.as_deref(),
                        s.off + skip,
                        end - start,
                        d_w,
                        total,
                    );
                    let peer = self.dual.as_mut().expect("dual peer");
                    let wants = peer.dflash.draft_wants();
                    peer.dflash.run_taps(
                        s.seq.slot,
                        s.seq.request.tokens[end],
                        end - s.seq.drop_before,
                        start - s.seq.drop_before,
                        taps_in,
                        wants,
                    )?;
                    s.seq.d_ctx_pos = end - s.seq.drop_before;
                }
                s.seq.pos = end;
                self.prefilling.push_back(s.seq);
            } else {
                let anchor = ids[pick_i];
                pick_i += 1;
                if s.len > 1 {
                    let shifted = &s.seq.request.tokens[s.pos0 + 1..n];
                    self.run_mtp_prefill_chunk(
                        s.seq.slot,
                        s.pos0 as u32,
                        shifted,
                        &raw_taps,
                        s.off,
                        (d_w, m_w),
                    )?;
                    s.seq.mtp_valid = n - 1;
                }
                let last_m = read_cols_at(
                    self.core.target.runner(),
                    &raw_taps,
                    s.off + s.len - 1,
                    1,
                    total,
                    d_w,
                    m_w,
                )?;
                let sampler = Sampler::new(s.seq.request.sampling);
                if let Some(job) = self.accept_dual_prefill(
                    s.seq,
                    s.pos0,
                    sampler,
                    (anchor, None),
                    s.off,
                    s.len,
                    last_m,
                ) {
                    jobs.push(job);
                }
            }
        }
        self.run_dual_df_jobs(&jobs, &raw_taps, host_d.as_deref(), None)?;
        if !self.prefilling.is_empty() && self.prefilling.iter().all(is_sampled_final) {
            self.dual_prefill_sampled_finals()?;
        }
        Ok(())
    }

    fn dual_prefill_sampled_finals(&mut self) -> Result<(), Error> {
        let mut ready = Vec::new();
        let mut rest = VecDeque::with_capacity(self.prefilling.len());
        while let Some(seq) = self.prefilling.pop_front() {
            if is_sampled_final(&seq) {
                ready.push(seq);
            } else {
                rest.push_back(seq);
            }
        }
        self.prefilling = rest;
        ready.sort_by_key(|s| s.slot);
        let mut rows = Vec::with_capacity(ready.len());
        for seq in &ready {
            span(&mut rows, seq.slot, seq.pos, [seq.request.tokens[seq.pos]]);
        }
        let picks: Vec<u32> = (0..rows.len() as u32).collect();
        self.ensure_pages(&rows)?;
        let (mut logits, vocab, raw_taps) =
            self.core.target.logits_local(&rows, &picks, true, false)?;
        let raw_taps = raw_taps.expect("taps were asked for");
        let (d_w, m_w) = {
            let p = self.dual.as_ref().expect("dual peer");
            (p.d_width, p.m_width)
        };
        let total = d_w + m_w;
        let host_d = host_d_taps(&raw_taps, rows.len(), d_w, total);
        let mut jobs = Vec::with_capacity(ready.len());
        for (i, seq) in ready.into_iter().enumerate() {
            let pos0 = seq.pos;
            let mut sampler = Sampler::new(seq.request.sampling);
            let top_n = seq.request.logprobs;
            let anchor = sampler.draw_lp(&mut logits[i * vocab..(i + 1) * vocab], None, &[], top_n);
            let last_m = read_cols_at(self.core.target.runner(), &raw_taps, i, 1, total, d_w, m_w)?;
            if let Some(job) = self.accept_dual_prefill(seq, pos0, sampler, anchor, i, 1, last_m) {
                jobs.push(job);
            }
        }
        self.run_dual_df_jobs(&jobs, &raw_taps, host_d.as_deref(), None)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn accept_dual_prefill(
        &mut self,
        seq: PrefillSeq,
        pos0: usize,
        sampler: Sampler,
        anchor: (u32, Option<TokenLogprob>),
        off: usize,
        len: usize,
        last_m: Vec<f32>,
    ) -> Option<DualDfJob> {
        let mtp_valid = seq.mtp_valid;
        let drop_before = seq.drop_before;
        let (mut act, ended) =
            self.core
                .accept_prefill(seq.slot, seq.request, seq.sink, sampler, anchor);
        act.mtp_valid = mtp_valid;
        act.history.push(act.anchor);
        if ended {
            self.retire_slot(act.slot, act.history, act.mtp_valid);
            return None;
        }
        let n = act.start;
        let avail = act.room(self.core.max_ctx);
        let (block, draft_ctx, mut selector, mut rates) = {
            let peer = self.dual.as_ref().expect("dual peer");
            (
                peer.block,
                peer.draft_ctx,
                peer.selector.fresh(),
                peer.adaptive.new_slot(),
            )
        };
        let mut d_base = drop_before;
        if n.saturating_sub(d_base) + block > draft_ctx {
            d_base = pos0;
        }
        let start = pos0.max(d_base);
        let skip = start - pos0;
        let can_df = n.saturating_sub(d_base) + block <= draft_ctx && avail > 0 && n > start;
        let d_ctx_pos = if can_df { n - d_base } else { 0 };
        if !can_df {
            d_base = n;
        }
        let tokens_ref = self.dual.as_ref().expect("dual peer").adaptive.tokens();
        selector.scan_tokens(&[act.anchor]);
        rates.scan(tokens_ref, &[act.anchor]);
        let (slot, anchor) = (act.slot, act.anchor);
        act.batch_df = Some(BatchDfSeq {
            selector,
            rates,
            last_lp: None,
            d_base,
            d_ctx_pos,
            m_start: (n - 1) as u32,
            m_tokens: vec![anchor],
            m_taps: last_m,
        });
        let active_idx = self.active.len();
        self.active.push(act);
        can_df.then(|| DualDfJob {
            active_idx,
            slot,
            old_start: start,
            new_start: n,
            d_old: start - d_base,
            d_new: n - d_base,
            anchor,
            tap_row_off: off + skip,
            commit: len - skip,
            avail,
            committed: Vec::new(),
        })
    }

    /// Multi-slot verify and batched DFlash drafting with adaptive allocation.
    pub(crate) fn dual_verify_and_draft(&mut self) -> Result<(), Error> {
        let (rows, spans, sampling) = loop {
            let (rows, spans, sampling) = verify_rows(&self.active, self.core.max_ctx, |s| s);
            match self.ensure_pages(&rows) {
                Ok(()) => break (rows, spans, sampling),
                Err(Error::Kept(tessera_kv::Error::NoRoom(_))) if self.preempt_other(false) => {
                    continue;
                }
                Err(e) => return Err(e),
            }
        };
        let s_count = self.active.len();
        let t0 = Instant::now();
        let (mut out, raw_taps) = self.core.target.step_verify_local(&rows, sampling)?;
        let (d_w, m_w, block, draft_ctx) = {
            let p = self.dual.as_ref().expect("dual peer");
            (p.d_width, p.m_width, p.block, p.draft_ctx)
        };
        let total = d_w + m_w;
        let ranked = self.core.target.rank().is_some();
        let mut jobs: Vec<DualDfJob> = Vec::with_capacity(s_count);
        let mut finished = vec![false; s_count];
        for (i, &(off, k)) in spans.iter().enumerate() {
            let old_start = self.active[i].start;
            let (accepted, committed, done) = self.active[i].apply_verify(
                k,
                off,
                &mut out,
                self.core.max_ctx,
                &mut self.core.hash,
            );
            let seq = &mut self.active[i];
            seq.history.extend_from_slice(&committed);
            {
                let df = seq.batch_df.as_mut().expect("batch_df state");
                let peer = self.dual.as_mut().expect("dual peer");
                if k > 0 {
                    if df.selector.use_mtp() {
                        df.selector
                            .observe_mtp(k, accepted, df.last_lp.as_deref(), &committed);
                    } else {
                        peer.adaptive.observe(&mut df.rates, k, accepted);
                        df.selector.observe_dflash(
                            k,
                            accepted,
                            df.last_lp.as_deref(),
                            None,
                            committed[0],
                        );
                    }
                }
                df.selector.scan_tokens(&committed);
                df.rates.scan(peer.adaptive.tokens(), &committed);
            }
            if done.is_some() || (!ranked && seq.cancelled) {
                finished[i] = true;
                continue;
            }
            let avail = seq.room(self.core.max_ctx);
            let df = seq.batch_df.as_mut().expect("batch_df state");
            if seq.start - df.d_base + block > draft_ctx {
                df.d_base = old_start;
                df.d_ctx_pos = 0;
            }
            let d_old = old_start - df.d_base;
            let d_new = seq.start - df.d_base;
            if avail > 0 {
                jobs.push(DualDfJob {
                    active_idx: i,
                    slot: seq.slot,
                    old_start,
                    new_start: seq.start,
                    d_old,
                    d_new,
                    anchor: seq.anchor,
                    tap_row_off: off,
                    commit: 1 + accepted,
                    avail,
                    committed,
                });
            }
        }
        let mut df_jobs = Vec::with_capacity(jobs.len());
        let mut mtp_jobs = Vec::new();
        let mut flush_to_mtp = Vec::new();
        let mut any_switched = false;
        let active_rows: usize = jobs.iter().map(|j| 1 + spans[j.active_idx].1).sum();
        let any_dflash = jobs.iter().any(|job| {
            let df = self.active[job.active_idx]
                .batch_df
                .as_ref()
                .expect("batch_df");
            let can_df = if df.selector.use_mtp() {
                job.commit + block <= draft_ctx
            } else {
                job.d_new + block <= draft_ctx
            };
            can_df && df.rates.mode() != Mode::Prose
        });
        for mut job in jobs {
            let (want_mtp, switched) = {
                let peer = self.dual.as_ref().expect("dual peer");
                let df = self.active[job.active_idx]
                    .batch_df
                    .as_mut()
                    .expect("batch_df");
                let can_df = if df.selector.use_mtp() {
                    job.commit + block <= draft_ctx
                } else {
                    job.d_new + block <= draft_ctx
                };
                let other_rows = active_rows.saturating_sub(1 + spans[job.active_idx].1);
                let want = batch_want_mtp(peer, df, can_df, any_dflash, other_rows, self.depth);
                let sw = df.selector.set_use_mtp(want);
                (want, sw)
            };
            any_switched |= switched;
            if want_mtp {
                if switched {
                    flush_to_mtp.push(job.active_idx);
                }
                mtp_jobs.push(job);
            } else {
                if switched {
                    let df = self.active[job.active_idx]
                        .batch_df
                        .as_mut()
                        .expect("batch_df");
                    df.d_base = job.old_start;
                    df.d_ctx_pos = 0;
                    job.d_old = 0;
                    job.d_new = job.commit;
                    df.m_start = job.old_start as u32;
                    df.m_tokens.clear();
                    df.m_taps.clear();
                }
                if job.d_new + block <= draft_ctx {
                    df_jobs.push(job);
                }
            }
        }
        // Consume raw_taps for DFlash before MTP unembed replans target.
        let mut staged_m: Vec<(usize, Vec<f32>)> = Vec::with_capacity(df_jobs.len());
        let df_raw = if !df_jobs.is_empty() {
            let host_d = host_d_taps(&raw_taps, rows.len(), d_w, total);
            let runner = self.core.target.runner();
            let p = self.dual.as_mut().expect("dual peer");
            Some(run_dflash_chunks_with(
                p.dflash,
                p.draft_ctx,
                p.block,
                &df_jobs,
                |job| TapJob {
                    slot: job.slot,
                    anchor: job.anchor,
                    start: job.d_new,
                    ctx_pos: job.d_old,
                    taps: dual_d_taps(
                        &raw_taps,
                        host_d.as_deref(),
                        job.tap_row_off,
                        job.commit,
                        d_w,
                        total,
                    ),
                },
                |chunk| {
                    for job in chunk {
                        let mt = read_cols_at(
                            runner,
                            &raw_taps,
                            job.tap_row_off,
                            job.commit,
                            total,
                            d_w,
                            m_w,
                        )?;
                        staged_m.push((job.active_idx, mt));
                    }
                    Ok(())
                },
            )?)
        } else {
            None
        };
        for idx in flush_to_mtp {
            self.flush_df_mtp(idx)?;
        }
        if !mtp_jobs.is_empty() {
            self.run_dual_mtp_jobs(&mtp_jobs, &raw_taps)?;
        }
        if let Some(raw) = df_raw {
            self.assign_dual_df_drafts(&df_jobs, raw, Some(&finished));
        }
        let adaptive_on = self
            .dual
            .as_ref()
            .expect("dual peer")
            .selector
            .dflash
            .is_adaptive();
        let steady = adaptive_on
            && !any_switched
            && !df_jobs.is_empty()
            && df_jobs.len() + mtp_jobs.len() == s_count
            && !finished.iter().any(|&f| f);
        if steady && self.core.target.rank().is_none_or(|r| r == 0) {
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            self.dual.as_mut().expect("dual peer").pending_timing = Some((rows.len() as u32, ms));
        }
        for (job, (_, m_taps)) in df_jobs.iter().zip(staged_m) {
            let need_flush = {
                let df = self.active[job.active_idx]
                    .batch_df
                    .as_mut()
                    .expect("batch_df");
                df.d_ctx_pos = job.d_new;
                df.m_tokens.extend_from_slice(&job.committed);
                df.m_taps.extend_from_slice(&m_taps);
                let cap = (self.core.prefill_chunk * 16).max(1024);
                df.m_tokens.len() >= cap
            };
            if need_flush {
                self.flush_df_mtp(job.active_idx)?;
            }
        }
        for seq in retire_finished(&mut self.active, &finished) {
            self.retire_slot(seq.slot, seq.history, seq.mtp_valid);
        }
        Ok(())
    }

    fn flush_df_mtp(&mut self, idx: usize) -> Result<(), Error> {
        let (slot, start) = (self.active[idx].slot, self.active[idx].start);
        let (ms, toks, taps) = {
            let df = self.active[idx].batch_df.as_mut().expect("batch_df");
            let ms = df.m_start;
            df.m_start = start as u32;
            (
                ms,
                std::mem::take(&mut df.m_tokens),
                std::mem::take(&mut df.m_taps),
            )
        };
        if toks.is_empty() {
            return Ok(());
        }
        if self.drafter.lanes().is_some() {
            self.ensure_slot_pages(slot, ms as usize + toks.len())?;
        }
        flush_mtp(
            self.core.target,
            self.drafter,
            slot,
            ms,
            &toks,
            &taps,
            self.core.prefill_chunk,
            false,
        )?;
        self.active[idx].mtp_valid = ms as usize + toks.len();
        Ok(())
    }

    fn run_dual_mtp_jobs(&mut self, jobs: &[DualDfJob], raw_taps: &TapsBuf) -> Result<(), Error> {
        let chain_n = jobs
            .iter()
            .map(|j| self.depth.min(j.avail))
            .min()
            .unwrap_or(0);
        if chain_n == 0 {
            return Ok(());
        }
        self.apply_batch_mtp(jobs, raw_taps, chain_n, true, |j| {
            (
                j.active_idx,
                MtpJob {
                    slot: j.slot,
                    old_start: j.old_start as u32,
                    new_start: j.new_start,
                    tokens: &j.committed,
                    tap_row_off: j.tap_row_off,
                },
            )
        })
    }

    fn run_dual_df_jobs(
        &mut self,
        jobs: &[DualDfJob],
        raw_taps: &TapsBuf,
        host_d: Option<&[f32]>,
        finished: Option<&[bool]>,
    ) -> Result<(), Error> {
        if jobs.is_empty() {
            return Ok(());
        }
        let raw = {
            let p = self.dual.as_mut().expect("dual peer");
            let (d_w, total) = (p.d_width, p.d_width + p.m_width);
            run_dflash_chunks(p.dflash, p.draft_ctx, p.block, jobs, |job| TapJob {
                slot: job.slot,
                anchor: job.anchor,
                start: job.d_new,
                ctx_pos: job.d_old,
                taps: dual_d_taps(raw_taps, host_d, job.tap_row_off, job.commit, d_w, total),
            })?
        };
        self.assign_dual_df_drafts(jobs, raw, finished);
        Ok(())
    }

    fn assign_dual_df_drafts(
        &mut self,
        jobs: &[DualDfJob],
        raw: Vec<(Vec<u32>, Option<Vec<f32>>)>,
        finished: Option<&[bool]>,
    ) {
        let adaptive_on = self
            .dual
            .as_ref()
            .expect("dual peer")
            .selector
            .dflash
            .is_adaptive();
        if !adaptive_on {
            for (job, (mut drafts, lp)) in jobs.iter().zip(raw) {
                let avail = drafts.len().min(job.avail);
                let seq = &mut self.active[job.active_idx];
                let df = seq.batch_df.as_mut().expect("batch_df");
                let k = df
                    .selector
                    .dflash
                    .choose(lp.as_deref(), avail, drafts.len());
                drafts.truncate(k);
                seq.drafts = drafts;
                df.last_lp = lp;
            }
            return;
        }
        let mut in_jobs = vec![false; self.active.len()];
        for job in jobs {
            in_jobs[job.active_idx] = true;
        }
        let (mut fixed_rows, mut fixed_slots, mut fixed_inv) = (0usize, 0usize, 0.0f64);
        {
            let peer = self.dual.as_ref().expect("dual peer");
            for (idx, seq) in self.active.iter().enumerate() {
                if in_jobs[idx] || finished.is_some_and(|f| f[idx]) {
                    continue;
                }
                let k = seq.drafts.len().min(seq.room(self.core.max_ctx));
                fixed_rows += 1 + k;
                fixed_slots += 1;
                let e = if let Some(df) = &seq.batch_df {
                    if df.selector.use_mtp() {
                        df.selector.mtp.ratio(k, None, k).0
                    } else {
                        peer.adaptive.expected_slot(&df.rates, k)
                    }
                } else {
                    1.0
                };
                fixed_inv += 1.0 / e.max(1.0);
            }
        }
        let items: Vec<_> = jobs
            .iter()
            .zip(&raw)
            .map(|(job, (drafts, lp))| {
                let df = self.active[job.active_idx]
                    .batch_df
                    .as_ref()
                    .expect("batch_df");
                (
                    &df.rates,
                    &df.selector.dflash,
                    drafts.len().min(job.avail),
                    lp.as_deref(),
                )
            })
            .collect();
        let ks = alloc_batch_drafts(
            &mut self.dual.as_mut().expect("dual peer").adaptive,
            (fixed_rows, fixed_slots, fixed_inv),
            &items,
        );
        for ((job, (mut drafts, lp)), k) in jobs.iter().zip(raw).zip(ks) {
            drafts.truncate(k);
            let seq = &mut self.active[job.active_idx];
            seq.drafts = drafts;
            seq.batch_df.as_mut().expect("batch_df").last_lp = lp;
        }
    }
}
