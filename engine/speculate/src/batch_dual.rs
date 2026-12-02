//! Solo DFlash/MTP promotion and paged KV growth for `BatchMtp`.

use crate::batch_spec::mode::Mode;
use crate::batch_spec::{ActiveSeq, BatchMtp, DraftJob, prefill_len};
use crate::dual::{DualSelector, DualState, DualStep, split_taps};
use crate::mtp_draft::{MtpDrafter, MtpJob, draft_mtp_batch, flush_mtp, take_cols};
use crate::mtp_headless::{BatchDrafts, draft_batch_headless, split_tail_prefill};
use crate::spec_len::SpecLen;
use crate::spec_loop::span;
use crate::speculate::{Drafter, TapJob};
use std::collections::VecDeque;
use tessera_engine_hooks::Kept;
use tessera_engine_hooks::adaptive::{BatchAdaptive, SlotAsk, SlotRates};
use tessera_engine_hooks::{
    EXACT_SPLIT_MIN_PROMPT, Error, Head, Hooks, Row, TapsBuf, TapsIn, VerifyOut,
};
use tessera_lower::Wants;

mod dflash;
mod dual_batch;
mod interleave;
#[cfg(test)]
mod interleave_test;

pub use dflash::BatchDFlash;
pub(crate) use dual_batch::BatchDfSeq;

/// Context rows retained per slot for DFlash tail promotion.
pub(crate) const DFLASH_TAIL_WIN: usize = 128;

/// Optional DFlash peer for solo and tail acceleration.
pub(crate) struct DualPeer<'a> {
    pub(crate) dflash: &'a mut Drafter,
    pub(crate) selector: DualSelector,
    pub(crate) adaptive: BatchAdaptive,
    pub(crate) pending_timing: Option<(u32, f64)>,
    pub(crate) d_width: usize,
    pub(crate) m_width: usize,
    pub(crate) block: usize,
    pub(crate) draft_ctx: usize,
}

impl DualPeer<'_> {
    /// Appends `count` rows of `d_all` from `first`.
    pub(crate) fn push_rows(&self, buf: &mut Vec<f32>, d_all: &[f32], first: usize, count: usize) {
        let w = self.d_width;
        push_tail(buf, &d_all[first * w..(first + count) * w], w);
    }
}

/// Appends `src` rows to `buf`, keeping at most `DFLASH_TAIL_WIN` rows.
pub(crate) fn push_tail(buf: &mut Vec<f32>, src: &[f32], width: usize) {
    if src.is_empty() || width == 0 {
        return;
    }
    let cap = DFLASH_TAIL_WIN * width;
    if src.len() >= cap {
        buf.clear();
        buf.extend_from_slice(&src[src.len() - cap..]);
        return;
    }
    buf.extend_from_slice(src);
    if buf.len() > cap {
        let drop_n = buf.len() - cap;
        buf.drain(..drop_n);
    }
}

impl<'a> BatchMtp<'a> {
    pub(crate) fn max_pool_pages(&self) -> usize {
        if self.drafter.lanes().is_some() {
            self.core
                .target
                .max_pool_pages()
                .min(self.drafter.max_pool_pages())
        } else {
            self.core.target.max_pool_pages()
        }
    }

    pub(crate) fn grow_kv_pool(&mut self, min_pages: usize) -> Result<bool, Error> {
        let max = self.max_pool_pages();
        let percent = self.core.pool[0];
        let grow = |k: &Kept| k.grow_target(min_pages, max, percent);
        let Some((cur, target)) = self.core.kept.as_ref().and_then(grow) else {
            return Ok(false);
        };
        let got = self.core.target.resize_kv_pool(target)?;
        if self.drafter.lanes().is_some()
            && let Err(e) = self.drafter.resize_kv_pool(got)
        {
            let _ = self.core.target.resize_kv_pool(cur);
            return Err(e);
        }
        if let Some(kept) = &mut self.core.kept {
            kept.expand(got);
        }
        Ok(got > cur)
    }

    pub(crate) fn maybe_shrink_kv_pool(&mut self) {
        if !self.active.is_empty()
            || !self.prefilling.is_empty()
            || !self.paused_active.is_empty()
            || !self.paused_prefill.is_empty()
            || !self.core.waiting.is_empty()
        {
            return;
        }
        let min = self.core.target.min_pool_pages();
        let keep = self.core.pool[1];
        if !self
            .core
            .kept
            .as_ref()
            .is_some_and(|k| k.oversized(min, keep))
        {
            return;
        }
        if self.core.target.resize_kv_pool(min).is_ok() {
            if self.drafter.lanes().is_some() {
                let _ = self.drafter.resize_kv_pool(min);
            }
            if let Some(kept) = &mut self.core.kept {
                kept.shrink(min);
            }
        }
    }

    fn with_page_growth(
        &mut self,
        mut grow: impl FnMut(&mut Self) -> Result<(), Error>,
    ) -> Result<(), Error> {
        loop {
            match grow(self) {
                Ok(()) => return Ok(()),
                Err(Error::Kept(tessera_kv::Error::NoRoom(extra))) => {
                    let cur = self.core.kept.as_ref().map_or(0, Kept::pool_pages);
                    let max = self.max_pool_pages();
                    if cur >= max {
                        return Err(Error::Kept(tessera_kv::Error::NoRoom(extra)));
                    }
                    let target = self.core.grown(cur).max(cur + extra).min(max);
                    if !self.grow_kv_pool(target)? {
                        return Err(Error::Kept(tessera_kv::Error::NoRoom(extra)));
                    }
                }
                Err(e) => return Err(e),
            }
        }
    }

    pub(crate) fn ensure_pages(&mut self, rows: &[Row]) -> Result<(), Error> {
        self.with_page_growth(|this| {
            let Some(kept) = &mut this.core.kept else {
                return Ok(());
            };
            let Some(page) = this.core.target.lanes().map(|l| l.page) else {
                return Ok(());
            };
            let copies = {
                let t_lanes = this.core.target.lanes_mut().expect("target lanes");
                let mut d_lanes = this.drafter.lanes_mut();
                kept.grow_rows_with(rows, |slot, pages| {
                    t_lanes.set(slot, pages);
                    if let Some(dl) = d_lanes.as_deref_mut() {
                        dl.set(slot, pages);
                    }
                })?
            };
            if !copies.is_empty() {
                this.core.target.copy_kept_pages(page, &copies, None)?;
                this.drafter.copy_kept_pages(page, &copies)?;
            }
            Ok(())
        })
    }

    pub(crate) fn ensure_slot_pages(&mut self, slot: u32, need: usize) -> Result<(), Error> {
        self.with_page_growth(|this| {
            let Some(kept) = &mut this.core.kept else {
                return Ok(());
            };
            let Some(page) = this.core.target.lanes().map(|l| l.page) else {
                return Ok(());
            };
            let copies = {
                let (changed, copies) = kept.grow(slot, need)?;
                if let Some(pages) = changed {
                    let t_lanes = this.core.target.lanes_mut().expect("target lanes");
                    t_lanes.set(slot, pages);
                    if let Some(dl) = this.drafter.lanes_mut() {
                        dl.set(slot, pages);
                    }
                }
                copies
            };
            if !copies.is_empty() {
                this.core.target.copy_kept_pages(page, &copies, None)?;
                this.drafter.copy_kept_pages(page, &copies)?;
            }
            Ok(())
        })
    }

    /// Pairs a dual-tapped target with DFlash and MTP drafters.
    pub fn new_dual(
        target: &'a mut dyn Hooks,
        dflash: &'a mut Drafter,
        drafter: &'a mut MtpDrafter,
        depth: usize,
        selector: DualSelector,
    ) -> Result<Self, Error> {
        if depth == 0 {
            return Err(Error::Rows);
        }
        let width = target.draft_taps()?;
        if depth.max(dflash.draft_k()) > target.exact_tail_slack() {
            return Err(Error::Stateful);
        }
        let d_width = dflash.tap_width();
        let m_width = drafter.hidden();
        if width != d_width + m_width {
            return Err(Error::Rows);
        }
        let max_ctx = target.context().min(drafter.context());
        let block = dflash.block();
        let draft_ctx = dflash.context();
        let d_sl = &selector.dflash;
        let seed = (
            d_sl.cost.base_ms,
            d_sl.cost.per_row_ms,
            d_sl.cost.draft_round_ms,
        );
        let mut adaptive = BatchAdaptive::new(d_sl.max_k(), seed, target.moe_shape());
        adaptive.set_tokens(selector.mode_tokens());
        let peer = DualPeer {
            dflash,
            selector,
            adaptive,
            pending_timing: None,
            d_width,
            m_width,
            block,
            draft_ctx,
        };
        Self::init(target, drafter, Some(peer), depth, max_ctx)
    }

    pub(crate) fn can_batch_dflash(&self) -> bool {
        !self.core.target.stateful() && self.dual.as_ref().is_some_and(|p| p.dflash.slots() > 1)
    }

    /// Switches solo sequence to shared MTP.
    pub(crate) fn demote_solo(&mut self) -> Result<(), Error> {
        let Some(solo) = self.active[0].solo.take() else {
            return Ok(());
        };
        let slot = self.active[0].slot;
        if self.drafter.lanes().is_some() && !solo.m_tokens.is_empty() {
            self.ensure_slot_pages(slot, solo.m_start as usize + solo.m_tokens.len())?;
        }
        flush_mtp(
            self.core.target,
            self.drafter,
            slot,
            solo.m_start,
            &solo.m_tokens,
            &solo.m_taps,
            self.core.prefill_chunk,
            false,
        )?;
        self.active[0].mtp_valid = solo.m_start as usize + solo.m_tokens.len();
        self.active[0].drafts.truncate(self.depth);
        if let Some(peer) = &self.dual {
            push_tail(&mut self.active[0].d_tail, &solo.d_pending, peer.d_width);
        }
        Ok(())
    }

    /// Clears solo prefill mode when another request joins.
    pub(crate) fn demote_prefill(&mut self) {
        if let Some(p) = self.prefilling.front_mut() {
            p.solo_mode = false;
        }
    }

    /// Splits target taps into `(d_taps, m_taps)` for dual mode.
    pub(crate) fn split_dual_taps(
        &self,
        taps: TapsBuf,
        rows: usize,
    ) -> Result<(Vec<f32>, Vec<f32>), Error> {
        let peer = self.dual.as_ref().expect("dual peer");
        let total = peer.d_width + peer.m_width;
        let raw = taps.into_host(self.core.target.runner(), total)?;
        Ok(split_taps(&raw, rows, peer.d_width, peer.m_width))
    }

    /// Reads DFlash taps for `rows` without consuming device `taps`.
    pub(crate) fn read_dual_d_taps(&self, taps: &TapsBuf, rows: usize) -> Result<Vec<f32>, Error> {
        let peer = self.dual.as_ref().expect("dual peer");
        let total = peer.d_width + peer.m_width;
        match taps {
            TapsBuf::Host(v) => Ok(take_cols(v, rows, total, 0, peer.d_width)),
            TapsBuf::Device { slot, .. } => {
                let raw = self.core.target.runner().read(*slot)?;
                let floats = raw.floats().map_err(tessera_run::Error::from)?;
                Ok(take_cols(floats, rows, total, 0, peer.d_width))
            }
        }
    }

    /// Promotes a lone surviving stream into solo DFlash mode.
    pub(crate) fn promote_solo(&mut self, job: DraftJob, m_all: &[f32]) -> Result<(), Error> {
        let m_width = self.drafter.hidden();
        let (d_w, selector) = {
            let peer = self.dual.as_ref().expect("dual peer");
            (peer.d_width, peer.selector.fresh())
        };
        let commit = job.committed.len();
        let m_lo = job.tap_row_off * m_width;
        let m_taps = m_all[m_lo..m_lo + commit * m_width].to_vec();
        let seq = &mut self.active[job.active_idx];
        let d_pending = std::mem::take(&mut seq.d_tail);
        let w_rows = d_pending.len() / d_w;
        seq.solo = Some(DualState::new(
            selector,
            (seq.start - w_rows, 0, d_pending),
            (job.old_start, job.committed, m_taps),
        ));
        self.solo_draft(job.active_idx)
    }

    /// Verifies and re-drafts one solo sequence using DFlash or MTP.
    pub(crate) fn verify_solo(&mut self) -> Result<(), Error> {
        let seq = &self.active[0];
        let k = seq.drafts.len().min(seq.room(self.core.max_ctx));
        let mut rows = Vec::with_capacity(1 + k);
        seq.verify(&mut rows, k);
        self.ensure_pages(&rows)?;
        let sampling = !self.active[0].request.fast_greedy();
        let (mut out, taps) = self.core.target.step_verify_local(&rows, sampling)?;
        let ranked = self.core.target.rank().is_some();
        let prev_emitted = self.active[0].emitted;
        let (accepted, committed, done) =
            self.active[0].apply_verify(k, 0, &mut out, self.core.max_ctx, &mut self.core.hash);
        let fin = done.is_some() || (!ranked && self.active[0].cancelled);
        let keep_n = if fin {
            1 + (self.active[0].emitted - prev_emitted).min(accepted)
        } else {
            1 + accepted
        };
        self.core.target.commit(keep_n)?;
        self.active[0].history.extend_from_slice(&committed);
        let commit = committed.len();
        if fin {
            let mut seq = self.active.remove(0);
            if self.core.kept.is_some()
                && let Some(solo) = seq.solo.take()
            {
                flush_mtp(
                    self.core.target,
                    self.drafter,
                    seq.slot,
                    solo.m_start,
                    &solo.m_tokens,
                    &solo.m_taps,
                    self.core.prefill_chunk,
                    false,
                )?;
                seq.mtp_valid = solo.m_start as usize + solo.m_tokens.len();
            }
            self.retire_slot(seq.slot, seq.history, seq.mtp_valid);
            return Ok(());
        }
        let seq = &mut self.active[0];
        if seq.room(self.core.max_ctx) == 0 {
            seq.drafts.clear();
            return Ok(());
        }
        let solo = seq.solo.as_mut().expect("solo state");
        solo.observe_tokens(k, accepted, &committed, None);
        self.solo_draft_live(0, Some((taps, commit)))
    }

    /// Proposes next drafts for solo sequence `idx` via `DualSelector`.
    pub(crate) fn solo_draft(&mut self, idx: usize) -> Result<(), Error> {
        self.solo_draft_live(idx, None)
    }

    fn solo_draft_live(&mut self, idx: usize, live: Option<(TapsBuf, usize)>) -> Result<(), Error> {
        let room = self.active[idx].room(self.core.max_ctx);
        if room == 0 {
            self.active[idx].drafts.clear();
            return Ok(());
        }
        if self.drafter.lanes().is_some() {
            let (slot, need) = (self.active[idx].slot, self.active[idx].start + self.depth);
            self.ensure_slot_pages(slot, need)?;
        }
        let seq = &mut self.active[idx];
        let solo = seq.solo.as_mut().expect("solo");
        let peer = self.dual.as_mut().expect("dual peer");
        let step = DualStep {
            slot: seq.slot,
            start: seq.start,
            anchor: seq.anchor,
            room,
            depth: self.depth,
            max_ctx: self.core.max_ctx,
            chunk: self.core.prefill_chunk,
        };
        let (drafts, mtp_valid) =
            solo.draft_live(self.core.target, peer.dflash, self.drafter, step, live)?;
        seq.drafts = drafts;
        if let Some(valid) = mtp_valid {
            seq.mtp_valid = valid;
        }
        Ok(())
    }

    /// Runs the batched MTP draft for `jobs` over `taps`.
    pub(crate) fn draft_jobs(
        &mut self,
        jobs: &[MtpJob<'_>],
        taps: &TapsBuf,
        depth: usize,
        specs: &[SpecLen],
        vocab: Option<usize>,
    ) -> Result<BatchDrafts, Error> {
        let stride = self
            .dual
            .as_ref()
            .map(|p| (p.d_width, p.d_width + p.m_width));
        if !self.drafter.has_head() {
            return draft_batch_headless(
                self.core.target,
                self.drafter,
                jobs,
                taps,
                stride,
                depth,
                specs,
                vocab,
            );
        }
        let drafts = draft_mtp_batch(self.core.target, self.drafter, jobs, taps, stride, depth)?;
        Ok((drafts, vec![Vec::new(); jobs.len()]))
    }

    /// Runs batched MTP drafting and writes results to active slots.
    pub(crate) fn apply_batch_mtp<'b, T>(
        &mut self,
        items: &'b [T],
        taps: &TapsBuf,
        chain_n: usize,
        dual_spec: bool,
        project: impl Fn(&'b T) -> (usize, MtpJob<'b>),
    ) -> Result<(), Error> {
        let mut jobs = Vec::with_capacity(items.len());
        let mut active_idxs = Vec::with_capacity(items.len());
        for item in items {
            let (idx, job) = project(item);
            active_idxs.push(idx);
            jobs.push(job);
        }
        let mut chain_n = chain_n;
        if chain_n >= 2 && self.drafter.lanes().is_some() {
            for j in &jobs {
                match self.ensure_slot_pages(j.slot, j.new_start + chain_n - 1) {
                    Ok(()) => {}
                    Err(Error::Kept(tessera_kv::Error::NoRoom(_))) => {
                        chain_n = 1;
                        break;
                    }
                    Err(e) => return Err(e),
                }
            }
        }
        let mut batch_specs = Vec::new();
        if self.spec_len.is_adaptive() {
            for &idx in &active_idxs {
                let seq = &self.active[idx];
                let spec = if dual_spec {
                    &seq.batch_df.as_ref().expect("batch_df").selector.mtp
                } else {
                    &seq.spec
                };
                batch_specs.push(spec.clone());
            }
        }
        let vocab = active_idxs
            .iter()
            .filter_map(|&idx| self.active[idx].draft_vocab.limit())
            .max();
        let (drafts_all, lps_all) = self.draft_jobs(&jobs, taps, chain_n, &batch_specs, vocab)?;
        for (((&idx, job), drafts), lps) in
            active_idxs.iter().zip(&jobs).zip(drafts_all).zip(lps_all)
        {
            let seq = &mut self.active[idx];
            seq.drafts = drafts;
            seq.mtp_valid = job.new_start;
            if dual_spec {
                let df = seq.batch_df.as_mut().expect("batch_df");
                df.last_lp = (!lps.is_empty()).then_some(lps);
                df.m_start = job.new_start as u32;
            } else {
                seq.draft_lps = lps;
            }
        }
        Ok(())
    }

    /// Drafts initial MTP tokens after a prompt's final prefill chunk.
    pub(crate) fn draft_prefill_final(
        &mut self,
        act: &mut ActiveSeq,
        pos0: usize,
        n: usize,
        shifted: Vec<u32>,
        taps: TapsBuf,
    ) -> Result<(), Error> {
        let mut avail = self.depth.min(act.room(self.core.max_ctx));
        if avail >= 2 && self.drafter.lanes().is_some() {
            match self.ensure_slot_pages(act.slot, n + avail - 1) {
                Ok(()) => {}
                Err(Error::Kept(tessera_kv::Error::NoRoom(_))) => avail = 1,
                Err(e) => return Err(e),
            }
        }
        if avail == 0 {
            act.drafts = Vec::new();
            return Ok(());
        }
        let hidden = self.drafter.hidden();
        let (old_start, tokens, taps) = if self.dual.is_none() && shifted.len() > 1 {
            split_tail_prefill(
                self.core.target,
                self.drafter,
                act.slot,
                pos0,
                shifted,
                taps,
                hidden,
            )?
        } else {
            (pos0 as u32, shifted, taps)
        };
        let job = MtpJob {
            slot: act.slot,
            old_start,
            new_start: n,
            tokens: &tokens,
            tap_row_off: 0,
        };
        let specs = if act.spec.is_adaptive() {
            std::slice::from_ref(&act.spec)
        } else {
            &[]
        };
        let (mut got, mut lps) =
            self.draft_jobs(&[job], &taps, avail, specs, act.draft_vocab.limit())?;
        act.draft_lps = lps.pop().unwrap_or_default();
        act.mtp_valid = n;
        act.drafts = got.pop().unwrap_or_default();
        Ok(())
    }

    /// Runs target verify, peeking stateful slots when `peek` is set.
    pub(crate) fn step_verify_batch(
        &mut self,
        rows: &[Row],
        sampling: bool,
        peek: bool,
    ) -> Result<(VerifyOut, TapsBuf), Error> {
        if peek || !self.core.target.stateful() {
            return self.core.target.step_verify_local(rows, sampling);
        }
        let all: Vec<u32> = (0..rows.len() as u32).collect();
        if !sampling {
            let (ids, taps) =
                self.core
                    .target
                    .launch_local(rows, &all, Head::Full(None), true, false)?;
            Ok((VerifyOut::Ids(ids), taps.expect("taps were asked for")))
        } else {
            let (logits, vocab, taps) = self.core.target.logits_local(rows, &all, true, false)?;
            Ok((
                VerifyOut::Logits(logits, vocab),
                taps.expect("taps were asked for"),
            ))
        }
    }

    /// Keeps the DFlash tail of a prefill chunk.
    pub(crate) fn prefill_tail(
        &self,
        buf: &mut Vec<f32>,
        taps: &TapsBuf,
        rows: usize,
    ) -> Result<(), Error> {
        let Some(peer) = &self.dual else {
            return Ok(());
        };
        if self
            .mode
            .tail(self.active.len() + self.prefilling.len() + 1)
        {
            let dt = self.read_dual_d_taps(taps, rows)?;
            peer.push_rows(buf, &dt, 0, rows);
        }
        Ok(())
    }
    /// Feeds one dual prefill slice at `row_off` directly into `MtpDrafter`.
    pub(crate) fn run_mtp_prefill_chunk(
        &mut self,
        slot: u32,
        pos0: u32,
        tokens: &[u32],
        taps: &TapsBuf,
        row_off: usize,
        (d_w, m_w): (usize, usize),
    ) -> Result<(), Error> {
        let stride = d_w + m_w;
        match taps {
            TapsBuf::Device { addr, .. } => {
                let h = TapsIn::Device {
                    addr: *addr + ((row_off * stride + d_w) * 4) as u64,
                    rows: tokens.len(),
                    stride,
                };
                self.drafter.run_taps(
                    self.core.target,
                    slot,
                    pos0,
                    tokens,
                    h,
                    Wants::NONE,
                    true,
                )?;
            }
            TapsBuf::Host(v) => {
                let lo = row_off * stride;
                let hi = lo + tokens.len() * stride;
                let mt = take_cols(&v[lo..hi], tokens.len(), stride, d_w, m_w);
                self.drafter.run_taps(
                    self.core.target,
                    slot,
                    pos0,
                    tokens,
                    TapsIn::Host(&mt),
                    Wants::NONE,
                    true,
                )?;
            }
        }
        Ok(())
    }
}

pub(crate) struct PackedSlice<P> {
    pub(crate) seq: P,
    pub(crate) pos0: usize,
    pub(crate) off: usize,
    pub(crate) len: usize,
}

/// Packs shortest-remaining prefill sequences into one target batch within `budget`.
pub(crate) fn pack_prefill<P>(
    prefilling: &mut VecDeque<P>,
    mut budget: usize,
    tail_split: usize,
    info: impl Fn(&P) -> (u32, usize, usize, bool),
    tokens: impl Fn(&P) -> &[u32],
) -> (Vec<Row>, Vec<PackedSlice<P>>) {
    let mut ordered: Vec<P> = prefilling.drain(..).collect();
    ordered.sort_by_key(|s| {
        let (slot, pos, len, _) = info(s);
        (len - pos, slot)
    });
    let mut queue: VecDeque<P> = ordered.into();
    let mut rows = Vec::new();
    let mut packed = Vec::new();
    while budget > 0 {
        let Some(seq) = queue.pop_front() else {
            break;
        };
        let (slot, pos0, n, greedy) = info(&seq);
        let mut len = prefill_len(n, pos0, budget, greedy);
        let off = if n >= EXACT_SPLIT_MIN_PROMPT {
            tail_split
        } else {
            usize::from(n >= 2)
        };
        let target = n.saturating_sub(off);
        if tail_split > 0 && n >= 2 && pos0 < target && pos0 + len > target {
            len = target - pos0;
        }
        let off = rows.len();
        span(
            &mut rows,
            slot,
            pos0,
            tokens(&seq)[pos0..pos0 + len].iter().copied(),
        );
        budget -= len;
        packed.push(PackedSlice {
            seq,
            pos0,
            off,
            len,
        });
    }
    *prefilling = queue;
    (rows, packed)
}

/// Runs target prefill with taps, sampling finals when present.
pub(crate) fn run_prefill_taps<P>(
    target: &mut dyn Hooks,
    rows: &[Row],
    packed: &[PackedSlice<P>],
    tok_len: impl Fn(&P) -> usize,
) -> Result<(Vec<u32>, TapsBuf), Error> {
    let picks: Vec<u32> = packed
        .iter()
        .filter(|s| s.pos0 + s.len == tok_len(&s.seq))
        .map(|s| (s.off + s.len - 1) as u32)
        .collect();
    if picks.is_empty() {
        Ok((Vec::new(), target.step_taps_only(rows)?))
    } else {
        let (ids, taps) = target.launch_local(rows, &picks, Head::Full(None), true, false)?;
        Ok((ids, taps.expect("taps were asked for")))
    }
}

/// Admits `tokens` into `kept`, shifting when `can_reuse` is set.
pub(crate) fn admit_one(kept: &mut Kept, tokens: &[u32], can_reuse: bool) -> Option<(u32, usize)> {
    if can_reuse {
        let limit = tokens.len().saturating_sub(1);
        kept.admit_shifted(tokens, limit)
    } else {
        kept.admit(tokens, 0)
    }
}

pub(crate) fn initial_dflash_base(
    rem: usize,
    block: usize,
    draft_ctx: usize,
    chunk: usize,
    sliding_window: Option<usize>,
) -> usize {
    if let Some(w) = sliding_window {
        let keep = w.min(draft_ctx.saturating_sub(block));
        return rem.saturating_sub(keep);
    }
    if rem + block <= draft_ctx {
        return 0;
    }
    let keep = draft_ctx.saturating_sub(block + chunk).min(draft_ctx / 2);
    (rem.saturating_sub(keep) / chunk) * chunk
}

pub(crate) type DraftBatch = Vec<(Vec<u32>, Option<Vec<f32>>)>;

pub(crate) fn run_dflash_chunks<'a, T>(
    drafter: &mut Drafter,
    draft_ctx: usize,
    block: usize,
    jobs: &[T],
    make_job: impl Fn(&T) -> TapJob<'a>,
) -> Result<DraftBatch, Error> {
    run_dflash_chunks_with(drafter, draft_ctx, block, jobs, make_job, |_| Ok(()))
}

pub(crate) fn run_dflash_chunks_with<'a, T>(
    drafter: &mut Drafter,
    draft_ctx: usize,
    block: usize,
    jobs: &[T],
    make_job: impl Fn(&T) -> TapJob<'a>,
    mut after_launch: impl FnMut(&[T]) -> Result<(), Error>,
) -> Result<DraftBatch, Error> {
    let wants = drafter.draft_wants();
    let max_rows = draft_ctx.max(drafter.slots() * block);
    let mut raw = Vec::with_capacity(jobs.len());
    let mut i = 0;
    while i < jobs.len() {
        let mut end = i;
        let mut rows = 0usize;
        while end < jobs.len() {
            let j = make_job(&jobs[end]);
            let n = j.start - j.ctx_pos;
            if end > i && rows + n > max_rows {
                break;
            }
            rows += n;
            end += 1;
        }
        let tap_jobs: Vec<TapJob<'_>> = jobs[i..end].iter().map(&make_job).collect();
        let outs = drafter.run_taps_batch(&tap_jobs, wants)?;
        after_launch(&jobs[i..end])?;
        raw.extend(drafter.read_draft_batch(&outs, end - i)?);
        i = end;
    }
    Ok(raw)
}

pub(crate) fn alloc_batch_drafts(
    adaptive: &mut BatchAdaptive,
    fixed: (usize, usize, f64),
    items: &[(&SlotRates, &SpecLen, usize, Option<&[f32]>)],
) -> Vec<usize> {
    let conds: Vec<Option<Vec<f64>>> = items
        .iter()
        .map(|&(_, spec, avail, lp)| {
            let lps = lp?;
            Some(
                (1..=avail)
                    .map(|j| spec.cond(j, lps.get(j - 1).copied()))
                    .collect(),
            )
        })
        .collect();
    let asks: Vec<SlotAsk<'_>> = items
        .iter()
        .zip(&conds)
        .map(|(&(rates, _, avail, _), cond)| SlotAsk {
            rates,
            avail,
            cond: cond.as_deref(),
        })
        .collect();
    adaptive.alloc_drafts(fixed, &asks)
}
