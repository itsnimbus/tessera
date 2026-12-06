//! Multi-slot continuous-batching DFlash decoder.

use super::interleave::{Cooldown, Interleave, Work};
use super::{
    admit_dual_queue, alloc_batch_drafts, dual_round_basics, initial_dflash_base, open_dual_core,
    pack_prefill, run_dflash_chunks, run_prefill_taps, set_spec_len, step_verified_seq, taps_slice,
};
use crate::batch_spec::{
    ActiveSeq, Admitted, BatchCore, RoundHost, batch_methods, notify_kept, retire_finished,
    retire_from, verify_rows,
};
use crate::spec_len::{
    CostModel, DraftAction, SkipCooldown, SpecLen, StepTiming, append_taps_slice,
};
use crate::spec_loop::span;
use crate::speculate::{Drafter, TapJob};
use std::collections::VecDeque;
use std::time::Instant;
use tessera_engine_hooks::Sink;
use tessera_engine_hooks::adaptive::{BatchAdaptive, ModeTokens, SlotRates};
use tessera_engine_hooks::sample::Sampler;
use tessera_engine_hooks::{
    EXACT_TAIL_SPLIT, Error, ExactAdopt, Hooks, Request, Row, SlotSnaps, TapsBuf, TapsIn,
    TokenLogprob,
};

struct DFlashPrefill {
    slot: u32,
    request: Request,
    sink: Option<Sink>,
    pos: usize,
    d_base: usize,
}

impl DFlashPrefill {
    fn rem(&self) -> usize {
        self.request.tokens.len() - self.pos
    }

    fn is_sampled_final(&self) -> bool {
        !self.request.fast_greedy() && self.rem() == 1
    }
}

struct DFlashSeq {
    seq: ActiveSeq,
    spec: SpecLen,
    rates: SlotRates,
    last_lp: Option<Vec<f32>>,
    d_base: usize,
    d_ctx_pos: usize,
    pending_taps: Vec<f32>,
    cooldown: SkipCooldown,
    last_action: DraftAction,
    peak_rows: usize,
}

struct DFlashJob {
    active_idx: usize,
    slot: u32,
    d_old: usize,
    d_new: usize,
    anchor: u32,
    tap_row_off: usize,
    commit: usize,
    avail: usize,
    use_pending: bool,
}

/// Multi-slot continuous-batching DFlash decoder.
pub struct BatchDFlash<'a> {
    core: BatchCore<'a>,
    drafter: &'a mut Drafter,
    spec_len: SpecLen,
    adaptive: BatchAdaptive,
    moe: Option<(usize, usize)>,
    pending_timing: Option<(u32, f64)>,
    timing: StepTiming,
    draft_ctx: usize,
    block: usize,
    tap_width: usize,
    reuse: bool,
    snaps: SlotSnaps,
    admitted_skips: VecDeque<ExactAdopt>,
    prefilling: VecDeque<DFlashPrefill>,
    interleave: Box<dyn Interleave>,
    active: Vec<DFlashSeq>,
}

impl<'a> BatchDFlash<'a> {
    /// Pairs a multi-slot tapped target engine with its DFlash drafter.
    pub fn new(target: &'a mut dyn Hooks, drafter: &'a mut Drafter) -> Result<Self, Error> {
        let (draft_ctx, block, slots) = (drafter.context(), drafter.block(), drafter.slots());
        let (core, spec_len, adaptive, moe, tap_width) = open_dual_core(
            target,
            drafter.tap_width(),
            slots,
            None,
            drafter.draft_k(),
            CostModel::dflash(),
        )?;
        Ok(Self {
            core,
            drafter,
            spec_len: spec_len.with_block_draft(),
            adaptive,
            moe,
            pending_timing: None,
            timing: StepTiming::default(),
            draft_ctx,
            block,
            tap_width,
            reuse: false,
            snaps: SlotSnaps::new(slots),
            admitted_skips: VecDeque::new(),
            prefilling: VecDeque::new(),
            interleave: Box::new(Cooldown::default()),
            active: Vec::new(),
        })
    }

    /// Takes runtime knobs. `--max-batch-rows` goes after.
    pub fn with_knobs(mut self, knob: impl Fn(&str, &str) -> Option<usize>) -> Self {
        self.core.tune(&knob);
        self
    }

    /// Configures adaptive or truncated draft length selection.
    pub fn with_spec_len(mut self, spec_len: SpecLen) -> Self {
        self.timing = *spec_len.timing();
        set_spec_len(&mut self.adaptive, &mut self.spec_len, spec_len, self.moe);
        self
    }

    fn sync_spec_timing(&mut self) {
        self.spec_len.sync_timing(&self.timing);
        for item in &mut self.active {
            item.spec.sync_timing(&self.timing);
        }
    }

    /// Configures tokenizer markers for code and tool mode tracking.
    pub fn with_mode_tokens(mut self, tokens: ModeTokens) -> Self {
        self.adaptive.set_tokens(tokens);
        self
    }

    fn exact_reuse(&self) -> bool {
        self.reuse && self.core.target.exact_tail_reusable()
    }

    fn admit_kept(&mut self, tokens: &[u32], limit: usize) -> Option<ExactAdopt> {
        let exact = self.exact_reuse();
        self.core
            .kept
            .as_mut()?
            .admit_any(tokens, limit, (exact, 0))
    }

    fn save_prefill_snap(&mut self, slot: u32, end: usize, n: usize) -> Result<(), Error> {
        self.snaps
            .save(self.exact_reuse(), self.core.target, slot, (end, n))
    }

    fn initial_d_base(&self, prompt_len: usize) -> usize {
        initial_dflash_base(
            prompt_len,
            self.block,
            self.draft_ctx,
            self.core.prefill_chunk,
            self.drafter.sliding_window(),
        )
    }

    fn free_slot(&mut self, slot: u32, history: Vec<u32>, peak: usize) {
        let snaps = self.snaps.take(slot);
        let exact = self.exact_reuse().then_some((snaps, 0, peak));
        self.core
            .retire(slot, if self.reuse { history } else { Vec::new() }, exact);
    }

    fn ensure_pages(&mut self, rows: &[Row]) -> Result<(), Error> {
        let Some(kept) = &mut self.core.kept else {
            return Ok(());
        };
        self.core.target.grow_kept(kept, rows)
    }

    fn exec_round(&mut self, admitted: Vec<Admitted>, follower: bool) -> Result<(), Error> {
        for Admitted {
            slot,
            request,
            mut sink,
            ..
        } in admitted
        {
            let limit = if self.core.target.has_slot_visual(slot) {
                0
            } else {
                usize::from(self.reuse) * request.tokens.len().saturating_sub(1)
            };
            let adopt = if follower && self.core.kept.is_some() {
                let adopt = self
                    .admit_kept(&request.tokens, limit)
                    .ok_or(Error::RowPlace)?;
                debug_assert_eq!(adopt.slot, slot);
                adopt
            } else if follower {
                ExactAdopt::plain(slot, 0)
            } else {
                self.admitted_skips
                    .pop_front()
                    .unwrap_or_else(|| ExactAdopt::plain(slot, 0))
            };
            let tokens = &request.tokens;
            let skip = self
                .core
                .restore_store(slot, &tokens[..limit], adopt.skip)?;
            let target = &mut *self.core.target;
            self.snaps.adopt(target, slot, adopt, &tokens[..skip])?;
            notify_kept(&mut sink, skip);
            self.prefilling.push_back(DFlashPrefill {
                d_base: skip + self.initial_d_base(request.tokens.len() - skip),
                pos: skip,
                slot,
                sink,
                request,
            });
        }
        if self.interleave.prefill(self.work()) {
            let rows = self.prefill_step()?;
            self.interleave.fed(rows, self.work());
        }
        self.active.sort_by_key(|s| s.seq.slot);
        if !self.active.is_empty() {
            self.verify_and_draft()?;
        }
        if let Some(kept) = &self.core.kept {
            kept.publish();
        }
        Ok(())
    }

    fn has_paused(&self) -> bool {
        false
    }

    fn work(&self) -> Work {
        let least = self.prefilling.iter().map(|s| s.rem()).min();
        Work {
            prefilling: self.prefilling.len(),
            active: self.active.len(),
            least: least.unwrap_or(usize::MAX),
        }
    }

    fn accept_dflash_prefill(
        &mut self,
        seq: DFlashPrefill,
        tap_start: usize,
        sampler: Sampler,
        anchor: (u32, Option<TokenLogprob>),
        tap_row_off: usize,
        commit: usize,
    ) -> Result<Option<DFlashJob>, Error> {
        let (act, ended) =
            self.core
                .accept_prefill(seq.slot, seq.request, seq.sink, sampler, anchor);
        if ended {
            let len = act.history.len();
            self.free_slot(act.slot, act.history, len);
            return Ok(None);
        }
        let n = act.start;
        self.save_prefill_snap(act.slot, n, n)?;
        let avail = act.room(self.core.max_ctx);
        let mut d_base = seq.d_base.min(tap_start);
        if n - d_base + self.block > self.draft_ctx {
            d_base = tap_start;
        }
        let active_idx = self.active.len();
        let (slot, anchor) = (act.slot, act.anchor);
        let mut rates = self.adaptive.new_slot();
        rates.scan(self.adaptive.tokens(), &[anchor]);
        self.active.push(DFlashSeq {
            seq: act,
            spec: self.spec_len.fresh(),
            rates,
            last_lp: None,
            d_base,
            d_ctx_pos: tap_start - d_base,
            pending_taps: Vec::new(),
            cooldown: SkipCooldown::default(),
            last_action: DraftAction::Run,
            peak_rows: n,
        });
        let fits = tap_start < n && n - d_base + self.block <= self.draft_ctx && avail > 0;
        Ok(fits.then_some(DFlashJob {
            active_idx,
            slot,
            d_old: tap_start - d_base,
            d_new: n - d_base,
            anchor,
            tap_row_off,
            commit,
            avail,
            use_pending: false,
        }))
    }

    fn run_draft_jobs(
        &mut self,
        jobs: Vec<DFlashJob>,
        raw_taps: &TapsBuf,
        cached_host: Option<Vec<f32>>,
        finished: Option<&[bool]>,
    ) -> Result<(), Error> {
        if jobs.is_empty() {
            return Ok(());
        }
        let tap_w = self.tap_width;
        let need_host = jobs.iter().any(|j| j.use_pending) && jobs.iter().any(|j| !j.use_pending);
        let host_raw = if need_host && matches!(raw_taps, TapsBuf::Device { .. }) {
            match cached_host {
                Some(buf) => Some(buf),
                None => {
                    let TapsBuf::Device { slot, .. } = raw_taps else {
                        unreachable!();
                    };
                    let data = self.core.target.runner().read(*slot)?;
                    Some(data.floats().map_err(tessera_run::Error::from)?.to_vec())
                }
            }
        } else {
            None
        };
        let active = &self.active;
        let raw = run_dflash_chunks(self.drafter, self.draft_ctx, self.block, &jobs, |job| {
            let taps = if job.use_pending {
                TapsIn::Host(&active[job.active_idx].pending_taps)
            } else if let Some(buf) = host_raw.as_deref() {
                let lo = job.tap_row_off * tap_w;
                TapsIn::Host(&buf[lo..lo + job.commit * tap_w])
            } else {
                taps_slice(raw_taps, job.tap_row_off, job.commit, tap_w)
            };
            TapJob {
                slot: job.slot,
                anchor: job.anchor,
                start: job.d_new,
                ctx_pos: job.d_old,
                taps,
            }
        })?;
        for job in &jobs {
            let item = &mut self.active[job.active_idx];
            item.d_ctx_pos = job.d_new;
            item.pending_taps.clear();
        }
        self.assign_drafts(&jobs, raw, finished);
        Ok(())
    }

    fn assign_drafts(
        &mut self,
        jobs: &[DFlashJob],
        raw: Vec<(Vec<u32>, Option<Vec<f32>>)>,
        finished: Option<&[bool]>,
    ) {
        if !self.spec_len.is_adaptive() {
            for (job, (mut drafts, lp)) in jobs.iter().zip(raw) {
                let avail = drafts.len().min(job.avail);
                let item = &mut self.active[job.active_idx];
                let k = item.spec.choose(lp.as_deref(), avail, drafts.len());
                drafts.truncate(k);
                item.seq.drafts = drafts;
                item.last_lp = lp;
            }
            return;
        }
        let mut in_jobs = vec![false; self.active.len()];
        for job in jobs {
            in_jobs[job.active_idx] = true;
        }
        let (mut fixed_rows, mut fixed_slots, mut fixed_inv) = (0usize, 0usize, 0.0f64);
        for (idx, item) in self.active.iter().enumerate() {
            if in_jobs[idx] || finished.is_some_and(|f| f[idx]) {
                continue;
            }
            let k = item.seq.drafts.len().min(item.seq.room(self.core.max_ctx));
            fixed_rows += 1 + k;
            fixed_slots += 1;
            let e = self.adaptive.expected_slot(&item.rates, k);
            fixed_inv += 1.0 / e.max(1.0);
        }
        if jobs.len() == 1 && fixed_slots == 0 {
            let (job, (mut drafts, lp)) = jobs.iter().zip(raw).next().unwrap();
            let avail = drafts.len().min(job.avail);
            let item = &mut self.active[job.active_idx];
            let k = item
                .spec
                .choose_for(item.last_action, lp.as_deref(), avail, drafts.len());
            drafts.truncate(k);
            item.seq.drafts = drafts;
            item.last_lp = lp;
            return;
        }
        let items: Vec<_> = jobs
            .iter()
            .zip(&raw)
            .map(|(job, (drafts, lp))| {
                let item = &self.active[job.active_idx];
                (
                    &item.rates,
                    &item.spec,
                    drafts.len().min(job.avail),
                    lp.as_deref(),
                )
            })
            .collect();
        let ks = alloc_batch_drafts(
            &mut self.adaptive,
            (fixed_rows, fixed_slots, fixed_inv),
            &items,
        );
        for ((job, (mut drafts, lp)), mut k) in jobs.iter().zip(raw).zip(ks) {
            let avail = drafts.len().min(job.avail);
            let item = &mut self.active[job.active_idx];
            if item.last_action == DraftAction::Probe && k == 0 {
                k = item.spec.probe_floor(avail);
            }
            drafts.truncate(k);
            item.seq.drafts = drafts;
            item.last_lp = lp;
        }
    }

    fn prefill_sampled_finals(&mut self) -> Result<usize, Error> {
        let mut ready = Vec::new();
        let mut rest = VecDeque::with_capacity(self.prefilling.len());
        while let Some(seq) = self.prefilling.pop_front() {
            if seq.is_sampled_final() {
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
        let mut jobs = Vec::with_capacity(ready.len());
        for (i, seq) in ready.into_iter().enumerate() {
            let pos0 = seq.pos;
            let tap_start = pos0.max(seq.d_base);
            let commit = usize::from(tap_start == pos0);
            let mut sampler = Sampler::of(&seq.request);
            let top_n = seq.request.logprobs;
            let anchor = sampler.draw_lp(&mut logits[i * vocab..(i + 1) * vocab], None, &[], top_n);
            if let Some(job) =
                self.accept_dflash_prefill(seq, tap_start, sampler, anchor, i, commit)?
            {
                jobs.push(job);
            }
        }
        self.run_draft_jobs(jobs, &raw_taps, None, None)?;
        Ok(rows.len())
    }

    fn prefill_step(&mut self) -> Result<usize, Error> {
        if self.prefilling.iter().any(DFlashPrefill::is_sampled_final) {
            return self.prefill_sampled_finals();
        }
        let tail_split = if self.exact_reuse() {
            EXACT_TAIL_SPLIT
        } else {
            0
        };
        let (rows, packed) = pack_prefill(
            &mut self.prefilling,
            self.core.prefill_chunk,
            tail_split,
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
        self.ensure_pages(&rows)?;
        if self.core.target.has_ple() && packed.len() == 1 && self.prefilling.is_empty() {
            let s = &packed[0];
            let end = s.pos0 + s.len;
            let rem = s.seq.request.tokens.len().saturating_sub(end);
            if rem > 0 {
                let take = rem.min(self.core.prefill_chunk);
                let next_rows: Vec<Row> = (end..end + take)
                    .map(|pos| Row {
                        slot: s.seq.slot,
                        position: pos as u32,
                        token: s.seq.request.tokens[pos],
                    })
                    .collect();
                self.core.target.hint_next_ple(next_rows);
            }
        }
        let need_taps = packed.iter().any(|s| {
            let end = s.pos0 + s.len;
            end == s.seq.request.tokens.len()
                || (end > s.seq.d_base && end - s.seq.d_base + self.block <= self.draft_ctx)
        });
        if !need_taps {
            self.core.target.fill_local(&rows)?;
            for mut s in packed {
                let n = s.seq.request.tokens.len();
                let end = s.pos0 + s.len;
                self.save_prefill_snap(s.seq.slot, end, n)?;
                s.seq.pos = end;
                self.prefilling.push_back(s.seq);
            }
            return Ok(rows.len());
        }
        let (ids, raw_taps) =
            run_prefill_taps(self.core.target, &rows, &packed, |s| s.request.tokens.len())?;
        let wants = self.drafter.draft_wants();
        let mut pick_i = 0usize;
        let mut jobs = Vec::new();
        for mut s in packed {
            let n = s.seq.request.tokens.len();
            let end = s.pos0 + s.len;
            if end < n {
                self.save_prefill_snap(s.seq.slot, end, n)?;
                if end > s.seq.d_base && end - s.seq.d_base + self.block <= self.draft_ctx {
                    let start = s.pos0.max(s.seq.d_base);
                    let skip = start - s.pos0;
                    let taps_in = taps_slice(&raw_taps, s.off + skip, end - start, self.tap_width);
                    self.drafter.run_taps(
                        s.seq.slot,
                        s.seq.request.tokens[end],
                        end - s.seq.d_base,
                        start - s.seq.d_base,
                        taps_in,
                        wants,
                    )?;
                }
                s.seq.pos = end;
                self.prefilling.push_back(s.seq);
            } else {
                let anchor = ids[pick_i];
                pick_i += 1;
                let sampler = Sampler::of(&s.seq.request);
                let tap_start = s.pos0.max(s.seq.d_base);
                let skip = tap_start - s.pos0;
                if let Some(job) = self.accept_dflash_prefill(
                    s.seq,
                    tap_start,
                    sampler,
                    (anchor, None),
                    s.off + skip,
                    end.saturating_sub(tap_start),
                )? {
                    jobs.push(job);
                }
            }
        }
        self.run_draft_jobs(jobs, &raw_taps, None, None)?;
        Ok(rows.len())
    }

    fn verify_and_draft(&mut self) -> Result<(), Error> {
        let s_count = self.active.len();
        let (rows, spans, picks) = verify_rows(&self.active, self.core.max_ctx, |s| &s.seq);
        self.ensure_pages(&rows)?;
        let t0 = Instant::now();
        let (mut out, raw_taps) = self.core.target.step_verify_rows(&rows, &picks)?;
        let ranked = self.core.target.rank().is_some();
        let mut jobs: Vec<DFlashJob> = Vec::with_capacity(s_count);
        let mut finished: Vec<bool> = vec![false; s_count];
        let mut keep = vec![false; rows.len()];
        let mut cached_host: Option<Vec<f32>> = None;
        for (i, &(off, k)) in spans.iter().enumerate() {
            let item = &mut self.active[i];
            let lp = item.last_lp.as_deref();
            let observe_spec = lp.is_some() || item.spec.allow_zero();
            let (old_start, accepted, fin) = step_verified_seq(
                &mut self.core,
                &mut self.adaptive,
                (&mut item.seq, &mut item.rates, &mut item.spec),
                (off, k),
                &mut out,
                &mut keep,
                (ranked, observe_spec, lp),
            );
            item.peak_rows = item.peak_rows.max(old_start + 1 + k);
            if fin {
                finished[i] = true;
                continue;
            }
            let avail = item.seq.room(self.core.max_ctx);
            item.cooldown
                .on_step_result(&item.spec, avail, item.last_action, k, accepted);
            if item.seq.start - item.d_base + self.block > self.draft_ctx {
                item.d_base = old_start;
                item.d_ctx_pos = 0;
                item.pending_taps.clear();
            }
            let d_new = item.seq.start - item.d_base;
            let commit = 1 + accepted;
            if d_new + self.block <= self.draft_ctx && avail > 0 {
                let action = item.cooldown.decide(&item.spec, avail);
                item.last_action = action;
                if action == DraftAction::Skip {
                    append_taps_slice(
                        &mut item.pending_taps,
                        &raw_taps,
                        &mut cached_host,
                        self.core.target.runner(),
                        off,
                        commit,
                        self.tap_width,
                    )?;
                    item.seq.drafts.clear();
                    item.last_lp = None;
                    continue;
                }
                let use_pending = !item.pending_taps.is_empty();
                if use_pending {
                    append_taps_slice(
                        &mut item.pending_taps,
                        &raw_taps,
                        &mut cached_host,
                        self.core.target.runner(),
                        off,
                        commit,
                        self.tap_width,
                    )?;
                }
                let d_old = if use_pending {
                    item.d_ctx_pos
                } else {
                    old_start - item.d_base
                };
                jobs.push(DFlashJob {
                    active_idx: i,
                    slot: item.seq.slot,
                    d_old,
                    d_new,
                    anchor: item.seq.anchor,
                    tap_row_off: off,
                    commit,
                    avail,
                    use_pending,
                });
            } else {
                item.seq.drafts.clear();
                item.last_lp = None;
                item.pending_taps.clear();
            }
        }
        self.core.target.commit_rows(&keep)?;
        let verify_ms = t0.elapsed().as_secs_f64() * 1e3;
        let adaptive = self.spec_len.is_adaptive();
        let any_fin = finished.iter().any(|&f| f);
        let steady_all = jobs.len() == s_count && !any_fin;
        let any_draft = !jobs.is_empty();
        let max_flushed = jobs.iter().map(|j| j.d_new - j.d_old).max().unwrap_or(0);
        let draft_t0 = Instant::now();
        self.run_draft_jobs(jobs, &raw_taps, cached_host, Some(&finished))?;
        let draft_ms = draft_t0.elapsed().as_secs_f64() * 1e3;
        if adaptive && !any_fin && self.core.target.rank().is_none_or(|r| r == 0) {
            if s_count == 1 {
                self.pending_timing = Some(StepTiming::pack_single(
                    any_draft,
                    rows.len(),
                    max_flushed,
                    self.block,
                    verify_ms,
                    draft_ms,
                ));
            } else if steady_all {
                self.pending_timing = Some((rows.len() as u32, verify_ms + draft_ms));
            }
        }
        for item in retire_finished(&mut self.active, &finished) {
            self.free_slot(item.seq.slot, item.seq.history, item.peak_rows);
        }
        Ok(())
    }
}

batch_methods!(BatchDFlash, reuse);

impl<'a> RoundHost<'a> for BatchDFlash<'a> {
    dual_round_basics!();
    fn admit_local(&mut self) -> Vec<Admitted> {
        if self.active.iter().any(|s| s.seq.cancelled) {
            return Vec::new();
        }
        let busy = !self.active.is_empty() || !self.prefilling.is_empty();
        let (reuse, exact) = (self.reuse, self.exact_reuse());
        let rows = admit_dual_queue(&mut self.core, busy, reuse, |kept, tokens, limit| {
            kept.admit_any(tokens, limit, (exact, 0))
                .map(|a| (a.slot, a))
        });
        let mut out = Vec::with_capacity(rows.len());
        for (item, skip) in rows {
            self.admitted_skips.push_back(skip);
            out.push(item);
        }
        out
    }
    fn retire_slots(&mut self, slots: &[u32]) {
        for s in retire_from(&mut self.active, slots, |s| s.seq.slot) {
            self.free_slot(s.seq.slot, s.seq.history, s.peak_rows);
        }
    }
    fn take_timing(&mut self) -> Option<(u32, f64)> {
        self.pending_timing.take()
    }
    fn apply_timing(&mut self, timing: Option<(u32, f64)>) {
        if let Some((tag, ms)) = timing {
            let (changed, step) = self.timing.apply_tagged(tag, ms);
            if changed {
                self.sync_spec_timing();
            }
            if let Some((rows, step_ms)) = step {
                self.adaptive.observe_step(rows, step_ms);
            }
        }
    }
    fn run_round(&mut self, admitted: Vec<Admitted>, follower: bool) -> Result<(), Error> {
        self.exec_round(admitted, follower)
    }
}
