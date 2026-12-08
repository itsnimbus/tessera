//! Preemption, resume, and tiered KV restore for `BatchMtp`.

use super::{ActiveSeq, BatchCore, BatchMtp, PrefillSeq, Snap, admit};
use crate::batch_dual::{BatchDfSeq, taps_slice};
use crate::draft_vocab::DraftVocabState;
use crate::spec_loop::span;
use crate::suffix::SuffixState;
use tessera_engine_hooks::sample::Sampler;
use tessera_engine_hooks::{
    Error, ExactAdopt, Request, Row, Sink, SlicedPrefill, TapsBuf, TapsSlice, VisualPrompt,
    match_key, release_snaps,
};
use tessera_lower::Wants;
use tessera_speculate_core::guided::GuidedSeq;

/// Decoding state preserved while a preempted `ActiveSeq` re-prefills its history.
pub(crate) struct ResumeState {
    pub(crate) request: Request,
    pub(crate) history: Vec<u32>,
    pub(crate) start: usize,
    pub(crate) anchor: u32,
    pub(crate) emitted: usize,
    pub(crate) sampler: Sampler,
    pub(crate) suffix: SuffixState,
    pub(crate) guided: Option<GuidedSeq>,
}

/// Preempted prefill waiting for KV pool room to resume.
pub(crate) struct PausedPrefill {
    pub(crate) request: Request,
    pub(crate) sink: Option<Sink>,
    pub(crate) visual: Option<VisualPrompt>,
    pub(crate) guided: Option<GuidedSeq>,
    pub(crate) sampler: Option<Sampler>,
    pub(crate) emitted: usize,
    pub(crate) cancelled: bool,
}

/// Preempted active decode waiting for KV pool room to resume.
pub(crate) struct PausedActive {
    pub(crate) resume: ResumeState,
    pub(crate) sink: Option<Sink>,
    pub(crate) visual: Option<VisualPrompt>,
}

impl ActiveSeq {
    pub(crate) fn fresh(
        slot: u32,
        request: Request,
        sink: Option<Sink>,
        history: Vec<u32>,
        (start, anchor, mtp_valid): (usize, u32, usize),
        sampler: Sampler,
    ) -> Self {
        Self {
            slot,
            request,
            sink,
            start,
            anchor,
            drafts: Vec::new(),
            spec: crate::spec_len::SpecLen::fixed(1),
            draft_lps: Vec::new(),
            draft_vocab: DraftVocabState::default(),
            suffix: crate::suffix::SuffixState::default(),
            emitted: 0,
            cancelled: false,
            solo: None,
            batch_df: None,
            d_tail: Vec::new(),
            history,
            mtp_valid,
            sampler,
            guided: None,
        }
    }
}
impl PrefillSeq {
    pub(crate) fn fresh(
        slot: u32,
        request: Request,
        sink: Option<Sink>,
        (skip, drop_before, solo_mode): (usize, usize, bool),
        resumed: Option<ResumeState>,
    ) -> Self {
        Self {
            slot,
            request,
            sink,
            pos: skip,
            mtp_valid: skip,
            solo_mode,
            drop_before,
            d_ctx_pos: 0,
            d_buf: Vec::new(),
            resumed,
            guided: None,
            sampler: None,
            emitted: 0,
            cancelled: false,
            sliced: None,
        }
    }
}

impl BatchCore<'_> {
    /// Expands the target paged KV pool when `front_len` needs headroom.
    pub(crate) fn grow_target_kv(&mut self, front_len: usize) {
        let Some((cur, need)) = self
            .kept
            .as_ref()
            .and_then(|k| Some((k.pool_pages(), k.grow_needed_for_admit(front_len)?)))
        else {
            return;
        };
        let max = self.target.max_pool_pages();
        if cur >= max || need <= cur {
            return;
        }
        let target = self.grown(cur).max(need).min(max);
        if let Ok(got) = self.target.resize_kv_pool(target)
            && let Some(kept) = &mut self.kept
        {
            kept.expand(got);
        }
    }

    /// Retains visual keys when admission uses them.
    pub fn retire(
        &mut self,
        slot: u32,
        mut history: Vec<u32>,
        exact: Option<Snap>,
    ) -> Option<VisualPrompt> {
        let cut = self.target.slot_visual_cut(slot, history.len());
        if !self.visual_reuse {
            history.truncate(usize::from(exact.is_none() || cut >= history.len()) * cut);
        }
        let visual = self.target.take_slot_visual_local(slot);
        if exact.is_none() && !self.target.stateful() {
            let spill = &history[..cut.min(history.len())];
            self.target.spill_kv(self.kept.as_ref(), slot, spill, false);
        }
        let vis = visual.as_ref().filter(|_| self.visual_reuse);
        let key = || match_key(&history, vis).unwrap_or_default();
        match (&mut self.kept, exact) {
            (Some(k), Some((s, d, p))) => k.finish_exact_key(slot, key(), s, (d, p)),
            (Some(k), None) => k.finish_key(slot, key()),
            (None, _) => self.free.push(slot),
        }
        release_snaps(self.target, self.kept.as_mut(), slot);
        visual
    }
}

impl BatchMtp<'_> {
    pub(crate) fn has_paused(&self) -> bool {
        !self.paused_active.is_empty() || !self.paused_prefill.is_empty()
    }
    pub(crate) fn has_sliced(&self) -> bool {
        self.prefilling.iter().any(|s| s.sliced.is_some())
    }

    /// Starts a sliced prefill chunk when active decode waits.
    pub(super) fn start_slice(
        &mut self,
        seq: &mut PrefillSeq,
        rows: &[Row],
        pos0: usize,
        len: usize,
    ) -> Result<bool, Error> {
        let base = self.core.prefill_slices.clamp(1, 64);
        let slices = match len {
            384.. => base,
            128.. if base > 1 => base.div_ceil(2).max(2),
            _ => 1,
        };
        if self.active.is_empty() || slices <= 1 || self.core.target.rank().is_some() {
            return Ok(false);
        }
        let need = self
            .active
            .len()
            .saturating_mul(self.depth + 1)
            .saturating_mul(slices)
            + 64;
        if self.core.kept.as_ref().is_some_and(|k| {
            let p = k.totals().pool;
            p.size.saturating_sub(p.active) < need
        }) {
            return Ok(false);
        }
        match self.core.target.start_slice(rows, slices)? {
            TapsSlice::Pending(state) => {
                let rows_len = rows.len();
                seq.sliced = Some(SlicedPrefill {
                    state,
                    pos0,
                    len,
                    rows_len,
                });
            }
            TapsSlice::Done(taps) => self.finish_chunk(seq, pos0, len, taps)?,
        }
        Ok(true)
    }

    /// Advances a suspended sliced prefill chunk by one slice.
    pub(super) fn resume_slice(&mut self, mut seq: PrefillSeq) -> Result<(), Error> {
        let mut sp = seq.sliced.take().expect("sliced prefill");
        let done = self.active.is_empty();
        match self
            .core
            .target
            .resume_slice(&mut sp.state, sp.rows_len, done)
        {
            Ok(Some(taps)) => self.finish_chunk(&mut seq, sp.pos0, sp.len, taps)?,
            Ok(None) => seq.sliced = Some(sp),
            Err(Error::Run(tessera_run::Error::Sizing)) => {
                seq.sliced = Some(sp);
                self.pause_prefill_seq(seq);
                return Ok(());
            }
            Err(e) => {
                self.core.target.clear_slice();
                return Err(e);
            }
        }
        self.prefilling.push_front(seq);
        Ok(())
    }

    pub(super) fn finish_chunk(
        &mut self,
        seq: &mut PrefillSeq,
        pos0: usize,
        len: usize,
        taps: TapsBuf,
    ) -> Result<(), Error> {
        let (n, end, slot) = (seq.request.tokens.len(), pos0 + len, seq.slot);
        let shifted = &seq.request.tokens[pos0 + 1..end + 1];
        let tgt = &mut *self.core.target;
        self.drafter.run_taps(
            tgt,
            (slot, pos0 as u32),
            shifted,
            taps.as_in(),
            Wants::NONE,
            true,
        )?;
        (seq.mtp_valid, seq.pos) = (end, end);
        let (exact, wait) = (self.exact(), !self.core.waiting.is_empty());
        let cuts = &mut self.coalesce_cuts[slot as usize];
        self.snaps
            .save_cut(exact, self.core.target, slot, (end, n), cuts, wait)
    }

    pub(crate) fn retire_slot(
        &mut self,
        slot: u32,
        mut history: Vec<u32>,
        mtp_valid: usize,
    ) -> Option<VisualPrompt> {
        self.coalesce_cuts[slot as usize].clear();
        if let Some(p) = &mut self.dual {
            if p.dflash.slots() > 1 {
                p.dflash.ttt.reset_slot(slot);
            } else if !self.active.iter().any(|s| s.solo.is_some()) {
                p.dflash.ttt.reset_slot(0);
            }
        }
        let snaps = self.snaps.take(slot);
        let written = std::mem::take(&mut self.peak[slot as usize]);
        let visual = if self.exact() {
            // Tail ends one token past the MTP KV rows.
            let rows = history.len().saturating_sub(1);
            let peak = written.max(rows + self.depth);
            history.truncate(usize::from(mtp_valid >= rows) * history.len());
            self.core.retire(slot, history, Some((snaps, 1, peak)))
        } else if self.can_reuse() {
            let valid = mtp_valid.min(self.core.max_ctx);
            let cut = self.core.target.slot_visual_cut(slot, history.len());
            self.drafter
                .spill_kv(self.core.kept.as_ref(), slot, &history[..cut], valid);
            history.truncate(valid);
            self.core.retire(slot, history, None)
        } else {
            self.core.retire(slot, Vec::new(), None)
        };
        self.maybe_shrink_kv_pool();
        visual
    }

    /// Writes final prefill MTP rows that drafting skips.
    pub(crate) fn write_final(
        &mut self,
        act: &mut ActiveSeq,
        pos0: usize,
        shifted: &[u32],
        taps: &TapsBuf,
    ) -> Result<(), Error> {
        if self.exact() && act.mtp_valid >= pos0 {
            self.drafter.run_taps(
                self.core.target,
                (act.slot, pos0 as u32),
                shifted,
                taps.as_in(),
                Wants::NONE,
                true,
            )?;
            act.mtp_valid = pos0 + shifted.len();
        }
        Ok(())
    }

    /// Writes undrafted MTP KV rows for exact tails.
    pub(super) fn write_ends(
        &mut self,
        ends: Vec<(usize, usize, u32, Vec<u32>)>,
        taps: &TapsBuf,
    ) -> Result<(), Error> {
        if !self.exact() {
            return Ok(());
        }
        let width = self.drafter.hidden();
        for (i, off, old, toks) in ends {
            if toks.is_empty() {
                continue;
            }
            let (seq, hidden) = (
                &mut self.active[i],
                taps_slice(taps, off, toks.len(), width),
            );
            if seq.mtp_valid >= old as usize {
                seq.mtp_valid = old as usize + toks.len();
            }
            self.drafter.run_taps(
                self.core.target,
                (seq.slot, old),
                &toks,
                hidden,
                Wants::NONE,
                true,
            )?;
        }
        Ok(())
    }

    /// Runs COW copies and SSD loads after all ranks grow.
    fn load_restored_mtp(
        &mut self,
        slot: u32,
        tokens: &[u32],
        (page, vram, hit, skip): (usize, usize, usize, usize),
        pages: &[u32],
        copies: &[tessera_kv::PageCopy],
    ) -> Result<usize, Error> {
        let limit = tokens.len().saturating_sub(1);
        let copy_res = if copies.is_empty() {
            Ok(())
        } else {
            self.core
                .target
                .copy_kept_pages(page, copies, None)
                .and_then(|()| {
                    if self.drafter.lanes().is_some() {
                        self.drafter.copy_kept_pages(page, copies)
                    } else {
                        Ok(())
                    }
                })
        };
        if self.core.target.sync_min(usize::from(copy_res.is_ok()))? == 0 {
            return Err(copy_res.err().unwrap_or(Error::RowPlace));
        }
        let load_res: Result<usize, Error> = (|| {
            let t_loaded = self
                .core
                .target
                .load_kv_pages(pages, &tokens[..limit], vram, hit)?;
            if self.drafter.lanes().is_some() {
                let d_loaded = self.drafter.load_kv_pages(pages, tokens, vram, t_loaded)?;
                Ok(t_loaded.min(d_loaded))
            } else {
                Ok(t_loaded)
            }
        })();
        let vote = load_res.as_ref().map_or(0, |n| n + 1);
        let agreed = self.core.target.sync_min(vote)?;
        if agreed == 0 {
            return Err(load_res.err().unwrap_or(Error::RowPlace));
        }
        let (tl, dl) = (self.core.target.lanes_mut(), self.drafter.lanes_mut());
        if let Some(l) = tl {
            l.set(slot, pages);
        }
        if let Some(l) = dl {
            l.set(slot, pages);
        }
        Ok(if agreed > 1 {
            (vram + agreed - 1) * page
        } else {
            skip
        })
    }

    /// Restores target and MTP KV pages past `skip`.
    pub(super) fn restore_store_mtp(
        &mut self,
        slot: u32,
        tokens: &[u32],
        skip: usize,
        can_reuse: bool,
    ) -> Result<usize, Error> {
        if !can_reuse || self.core.target.stateful() || self.core.kept.is_none() {
            return Ok(skip);
        }
        let limit = tokens.len().saturating_sub(1);
        let Some(page) = (limit > skip)
            .then(|| self.core.target.lanes().map(|l| l.page))
            .flatten()
        else {
            return Ok(skip);
        };
        let vram = skip / page;
        let local_hit = match self.core.target.kv_prefix_local(&tokens[..limit], skip) {
            Some((tv, t_hit)) if tv == vram && self.drafter.lanes().is_some() => {
                match self.drafter.kv_prefix_local(tokens, skip) {
                    Some((dv, d_hit)) if dv == vram => t_hit.min(d_hit),
                    _ => 0,
                }
            }
            _ => 0,
        };
        let hit = self.core.target.sync_min(local_hit)?;
        if hit == 0 {
            return Ok(skip);
        }
        let need = (vram + hit) * page;
        let local_fit = usize::from(
            self.core
                .kept
                .as_ref()
                .is_some_and(|k| k.can_grow(slot, need)),
        );
        if self.core.target.sync_min(local_fit)? == 0 {
            return Ok(skip);
        }
        let grow_res = {
            let kept = self.core.kept.as_mut().expect("kept");
            match kept.grow(slot, need) {
                Ok((_, copies)) => kept
                    .pages(slot)
                    .map(|p| (p.to_vec(), copies))
                    .ok_or(Error::RowPlace),
                Err(e) => Err(e),
            }
        };
        if self.core.target.sync_min(usize::from(grow_res.is_ok()))? == 0 {
            return Err(grow_res.err().unwrap_or(Error::RowPlace));
        }
        let (pages, copies) = grow_res.expect("grow ok");
        self.load_restored_mtp(slot, tokens, (page, vram, hit, skip), &pages, &copies)
    }

    pub(crate) fn pause_prefill_seq(&mut self, seq: PrefillSeq) {
        if seq.sliced.is_some() {
            self.core.target.clear_slice();
        }
        if let Some(resume) = seq.resumed {
            let visual = self.retire_slot(seq.slot, resume.history.clone(), seq.mtp_valid);
            self.paused_active.push_front(PausedActive {
                resume,
                sink: seq.sink,
                visual,
            });
        } else {
            let (valid, hist) = if seq.sliced.is_some() {
                (0, Vec::new())
            } else {
                let n = seq.request.tokens.len();
                let v = seq.mtp_valid.min(n);
                (v, seq.request.tokens[..v.saturating_add(1).min(n)].to_vec())
            };
            let visual = self.retire_slot(seq.slot, hist, valid);
            self.paused_prefill.push_front(PausedPrefill {
                request: seq.request,
                sink: seq.sink,
                visual,
                guided: seq.guided,
                sampler: seq.sampler,
                emitted: seq.emitted,
                cancelled: seq.cancelled,
            });
        }
    }

    pub(super) fn pause_active_seq(&mut self, mut seq: ActiveSeq) {
        let hist = seq.history.clone();
        let visual = self.retire_slot(seq.slot, hist, seq.mtp_valid);
        seq.suffix.reset_round();
        self.paused_active.push_front(PausedActive {
            resume: ResumeState {
                request: seq.request,
                history: seq.history,
                start: seq.start,
                anchor: seq.anchor,
                emitted: seq.emitted,
                sampler: seq.sampler,
                suffix: seq.suffix,
                guided: seq.guided,
            },
            sink: seq.sink,
            visual,
        });
    }

    pub(crate) fn preempt_other(&mut self, allow_active_last: bool) -> bool {
        if !self.prefilling.is_empty() {
            let idx = self
                .prefilling
                .iter()
                .rposition(|s| !self.core.target.has_slot_visual(s.slot))
                .unwrap_or(self.prefilling.len() - 1);
            let victim = self.prefilling.remove(idx).expect("prefill victim");
            self.pause_prefill_seq(victim);
            return true;
        }
        let min_keep = usize::from(!allow_active_last);
        if self.active.len() > min_keep {
            let idx = self
                .active
                .iter()
                .rposition(|s| !self.core.target.has_slot_visual(s.slot))
                .unwrap_or(self.active.len() - 1);
            let victim = self.active.remove(idx);
            self.pause_active_seq(victim);
            return true;
        }
        false
    }

    fn try_admit_paused(&mut self, tokens: &[u32], reuse_ok: bool) -> Option<ExactAdopt> {
        let (paged, exact) = (self.core.target.lanes().is_some(), self.exact());
        let busy = !self.active.is_empty() || !self.prefilling.is_empty();
        if let Some(need) = self
            .core
            .kept
            .as_ref()
            .and_then(|k| k.grow_needed_for_admit(tokens.len()))
        {
            let _ = self.grow_kv_pool(need);
        }
        let Some(kept) = &mut self.core.kept else {
            return self.core.free.pop().map(|slot| ExactAdopt::plain(slot, 0));
        };
        let limit = usize::from(reuse_ok) * tokens.len().saturating_sub(1);
        let extra = kept.admit_need(tokens, limit, usize::from(reuse_ok));
        if paged
            && !self
                .core
                .admit
                .admit(admit::Ask::of(kept.totals().pool, busy, extra))
        {
            return None;
        }
        kept.admit_mtp(tokens, reuse_ok, exact)
    }

    pub(super) fn finish_resumed(
        &mut self,
        slot: u32,
        resume: ResumeState,
        sink: Option<Sink>,
        d_tail: Vec<f32>,
    ) {
        let draft_vocab = DraftVocabState::new(&resume.history, self.core.target.draft_vocab_cap());
        let suffix = resume.suffix;
        let batch_df = self.can_batch_dflash().then(|| {
            let peer = self.dual.as_ref().expect("dual peer");
            BatchDfSeq {
                selector: peer.selector.fresh(),
                rates: peer.adaptive.new_slot(),
                last_lp: None,
                d_base: resume.start,
                d_ctx_pos: 0,
                m_start: resume.start as u32,
                m_tokens: Vec::new(),
                m_taps: Vec::new(),
            }
        });
        let mut act = ActiveSeq::fresh(
            slot,
            resume.request,
            sink,
            resume.history,
            (resume.start, resume.anchor, resume.start),
            resume.sampler,
        );
        act.spec = self.spec_len.fresh();
        (act.draft_vocab, act.suffix) = (draft_vocab, suffix);
        (act.emitted, act.batch_df, act.d_tail, act.guided) =
            (resume.emitted, batch_df, d_tail, resume.guided);
        self.active.push(act);
    }

    fn adopt_paused(
        &mut self,
        slot: u32,
        visual: Option<VisualPrompt>,
        tokens: &[u32],
        adopt: ExactAdopt,
        (reuse, cap): (bool, usize),
    ) -> Result<usize, Error> {
        self.core.target.set_slot_visual_local(slot, visual);
        let res = self
            .restore_store_mtp(slot, tokens, adopt.skip, reuse)
            .and_then(|s| {
                let s = s.min(cap);
                self.snaps
                    .adopt(self.core.target, slot, adopt, &tokens[..s])
                    .map(|()| s)
            });
        if res.is_err() {
            self.core.retire(slot, Vec::new(), None);
        }
        res
    }

    pub(super) fn resume_paused(&mut self) -> Result<(), Error> {
        if self.has_sliced() {
            return Ok(());
        }
        let can_reuse = self.can_reuse();
        while let Some(front) = self.paused_active.front() {
            let (tokens, reuse_req) = (
                front.resume.history.clone(),
                can_reuse && front.visual.is_none(),
            );
            let Some(adopt) = self.try_admit_paused(&tokens, reuse_req) else {
                return Ok(());
            };
            let (slot, p) = (adopt.slot, self.paused_active.pop_front().expect("paused"));
            let skip =
                self.adopt_paused(slot, p.visual, &tokens, adopt, (reuse_req, p.resume.start))?;
            if skip >= p.resume.start {
                self.finish_resumed(slot, p.resume, p.sink, Vec::new());
            } else {
                let s = PrefillSeq::fresh(
                    slot,
                    Request::default(),
                    p.sink,
                    (skip, skip, false),
                    Some(p.resume),
                );
                self.prefilling.push_back(s);
            }
        }
        while let Some(front) = self.paused_prefill.front() {
            let (tokens, reuse_req) = (
                front.request.tokens.clone(),
                can_reuse && front.visual.is_none(),
            );
            let Some(adopt) = self.try_admit_paused(&tokens, reuse_req) else {
                return Ok(());
            };
            let (slot, p) = (adopt.slot, self.paused_prefill.pop_front().expect("paused"));
            let skip =
                self.adopt_paused(slot, p.visual, &tokens, adopt, (reuse_req, usize::MAX))?;
            let drop_before = if self.can_batch_dflash() {
                skip + self.initial_df_base(p.request.tokens.len().saturating_sub(skip))
            } else {
                skip
            };
            let mut s =
                PrefillSeq::fresh(slot, p.request, p.sink, (skip, drop_before, false), None);
            (s.guided, s.sampler, s.emitted, s.cancelled) =
                (p.guided, p.sampler, p.emitted, p.cancelled);
            self.prefilling.push_back(s);
        }
        Ok(())
    }

    pub(super) fn prefill_resumed_step(&mut self, mut seq: PrefillSeq) -> Result<(), Error> {
        let n = seq.resumed.as_ref().expect("resumed").start;
        let pos0 = seq.pos;
        if pos0 >= n {
            let resume = seq.resumed.take().expect("resumed");
            self.finish_resumed(seq.slot, resume, seq.sink, seq.d_buf);
            return Ok(());
        }
        let len = (n - pos0).min(self.core.prefill_chunk);
        let mut rows = Vec::with_capacity(len);
        let hist = &seq.resumed.as_ref().expect("resumed").history;
        span(
            &mut rows,
            seq.slot,
            pos0,
            hist[pos0..pos0 + len].iter().copied(),
        );
        loop {
            match self.ensure_pages(&rows) {
                Ok(()) => break,
                Err(Error::Kept(tessera_kv::Error::NoRoom(_))) if self.preempt_other(false) => {}
                Err(Error::Kept(tessera_kv::Error::NoRoom(_))) if !self.active.is_empty() => {
                    self.pause_prefill_seq(seq);
                    return Ok(());
                }
                Err(e) => return Err(e),
            }
        }
        let dual_widths = self.dual.as_ref().map(|p| (p.d_width, p.m_width));
        let taps = self.core.target.step_taps_only(&rows)?;
        let shifted =
            seq.resumed.as_ref().expect("resumed").history[pos0 + 1..pos0 + len + 1].to_vec();
        if let Some(widths) = dual_widths {
            self.prefill_tail(&mut seq.d_buf, &taps, len)?;
            self.run_mtp_prefill_chunk(seq.slot, pos0 as u32, &shifted, &taps, 0, widths)?;
        } else {
            let tgt = &mut *self.core.target;
            self.drafter.run_taps(
                tgt,
                (seq.slot, pos0 as u32),
                &shifted,
                taps.as_in(),
                Wants::NONE,
                true,
            )?;
        }
        (seq.pos, seq.mtp_valid) = (pos0 + len, pos0 + len);
        if seq.pos >= n {
            let resume = seq.resumed.take().expect("resumed");
            self.finish_resumed(seq.slot, resume, seq.sink, seq.d_buf);
        } else {
            self.prefilling.push_front(seq);
        }
        Ok(())
    }
}
