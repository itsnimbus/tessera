//! Preemption, resume, and tiered KV restore for `BatchMtp`.

use super::{ActiveSeq, BatchMtp, PrefillSeq, admit};
use crate::batch_dual::BatchDfSeq;
use crate::draft_vocab::DraftVocabState;
use crate::spec_loop::span;
use std::collections::VecDeque;
use tessera_engine_hooks::sample::Sampler;
use tessera_engine_hooks::{Error, Event, Reason, Request, Sink, VisualPrompt};
use tessera_lower::Wants;

/// Emits a prefix-reuse event when `skip` rows were kept.
pub(crate) fn notify_kept(sink: &mut Option<Sink>, skip: usize) {
    if skip > 0
        && let Some(cb) = sink
    {
        let _ = cb(Event::Kept(skip));
    }
}

/// Validates and appends `request` to `waiting`, or finishes at once.
pub(crate) fn queue_request(
    waiting: &mut VecDeque<(Request, Sink)>,
    max_ctx: usize,
    request: Request,
    mut sink: Sink,
) {
    if request.tokens.is_empty() || request.tokens.len() > max_ctx {
        sink(Event::Done(Reason::Context));
        return;
    }
    if request.max_tokens == 0 {
        sink(Event::Done(Reason::Length));
        return;
    }
    waiting.push_back((request, sink));
}

/// Decoding state preserved while a preempted `ActiveSeq` re-prefills its history.
pub(crate) struct ResumeState {
    pub(crate) request: Request,
    pub(crate) history: Vec<u32>,
    pub(crate) start: usize,
    pub(crate) anchor: u32,
    pub(crate) emitted: usize,
    pub(crate) sampler: Sampler,
}

/// Preempted prefill waiting for KV pool room to resume.
pub(crate) struct PausedPrefill {
    pub(crate) request: Request,
    pub(crate) sink: Option<Sink>,
    pub(crate) visual: Option<VisualPrompt>,
}

/// Preempted active decode waiting for KV pool room to resume.
pub(crate) struct PausedActive {
    pub(crate) resume: ResumeState,
    pub(crate) sink: Option<Sink>,
    pub(crate) visual: Option<VisualPrompt>,
}

impl BatchMtp<'_> {
    pub(crate) fn has_paused(&self) -> bool {
        !self.paused_active.is_empty() || !self.paused_prefill.is_empty()
    }

    pub(crate) fn retire_slot(
        &mut self,
        slot: u32,
        mut history: Vec<u32>,
        mtp_valid: usize,
    ) -> Option<VisualPrompt> {
        let visual = if self.can_reuse() {
            let valid = mtp_valid.min(self.core.max_ctx);
            let cut = self.core.target.slot_visual_cut(slot, history.len());
            history.truncate(cut);
            self.drafter
                .spill_kv(self.core.kept.as_ref(), slot, &history, valid);
            history.truncate(valid);
            self.core.retire(slot, history, None)
        } else {
            self.core.retire(slot, Vec::new(), None)
        };
        self.maybe_shrink_kv_pool();
        visual
    }

    /// Runs COW copies and SSD loads after all ranks grow.
    #[allow(clippy::too_many_arguments)]
    fn load_restored_mtp(
        &mut self,
        slot: u32,
        tokens: &[u32],
        (page, vram, hit, skip): (usize, usize, usize, usize),
        pages: &[u32],
        copies: &[tessera_kv::PageCopy],
    ) -> Result<usize, Error> {
        let limit = tokens.len().saturating_sub(1);
        let copy_res: Result<(), Error> = if copies.is_empty() {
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
        let vote = match &load_res {
            Ok(n) => n + 1,
            Err(_) => 0,
        };
        let agreed = self.core.target.sync_min(vote)?;
        if agreed == 0 {
            return Err(load_res.err().unwrap_or(Error::RowPlace));
        }
        if let Some(tl) = self.core.target.lanes_mut() {
            tl.set(slot, pages);
        }
        if let Some(dl) = self.drafter.lanes_mut() {
            dl.set(slot, pages);
        }
        let loaded = agreed - 1;
        Ok(if loaded > 0 {
            (vram + loaded) * page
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
        if limit <= skip {
            return Ok(skip);
        }
        let Some(page) = self.core.target.lanes().map(|l| l.page) else {
            return Ok(skip);
        };
        let vram = skip / page;
        let local_hit = match self.core.target.kv_prefix_local(&tokens[..limit], skip) {
            Some((tv, t_hit)) if tv == vram => {
                if self.drafter.lanes().is_some() {
                    match self.drafter.kv_prefix_local(tokens, skip) {
                        Some((dv, d_hit)) if dv == vram => t_hit.min(d_hit),
                        _ => 0,
                    }
                } else {
                    t_hit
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
        if let Some(resume) = seq.resumed {
            let hist = resume.history.clone();
            let visual = self.retire_slot(seq.slot, hist, seq.mtp_valid);
            self.paused_active.push_front(PausedActive {
                resume,
                sink: seq.sink,
                visual,
            });
        } else {
            let valid = seq.mtp_valid.min(seq.request.tokens.len());
            let hist = seq.request.tokens[..valid.saturating_add(1).min(seq.request.tokens.len())]
                .to_vec();
            let visual = self.retire_slot(seq.slot, hist, valid);
            self.paused_prefill.push_front(PausedPrefill {
                request: seq.request,
                sink: seq.sink,
                visual,
            });
        }
    }

    pub(super) fn pause_active_seq(&mut self, seq: ActiveSeq) {
        let hist = seq.history.clone();
        let visual = self.retire_slot(seq.slot, hist, seq.mtp_valid);
        self.paused_active.push_front(PausedActive {
            resume: ResumeState {
                request: seq.request,
                history: seq.history,
                start: seq.start,
                anchor: seq.anchor,
                emitted: seq.emitted,
                sampler: seq.sampler,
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

    fn try_admit_paused(&mut self, tokens: &[u32], reuse_ok: bool) -> Option<(u32, usize)> {
        let paged = self.core.target.lanes().is_some();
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
            return self.core.free.pop().map(|slot| (slot, 0));
        };
        let limit = if reuse_ok {
            tokens.len().saturating_sub(1)
        } else {
            0
        };
        let extra = kept.admit_need(tokens, limit, usize::from(reuse_ok));
        if paged
            && !self
                .core
                .admit
                .admit(admit::Ask::of(kept.totals().pool, busy, extra))
        {
            return None;
        }
        crate::batch_dual::admit_one(kept, tokens, reuse_ok)
    }

    pub(super) fn finish_resumed(
        &mut self,
        slot: u32,
        resume: ResumeState,
        sink: Option<Sink>,
        d_tail: Vec<f32>,
    ) {
        let draft_vocab = DraftVocabState::new(&resume.history, self.core.target.draft_vocab_cap());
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
        self.active.push(ActiveSeq {
            slot,
            request: resume.request,
            sink,
            start: resume.start,
            anchor: resume.anchor,
            drafts: Vec::new(),
            spec: self.spec_len.fresh(),
            draft_lps: Vec::new(),
            draft_vocab,
            emitted: resume.emitted,
            cancelled: false,
            solo: None,
            batch_df,
            d_tail,
            history: resume.history,
            mtp_valid: resume.start,
            sampler: resume.sampler,
        });
    }

    pub(super) fn resume_paused(&mut self) -> Result<(), Error> {
        let can_reuse = self.can_reuse();
        while let Some(front) = self.paused_active.front() {
            let tokens = front.resume.history.clone();
            let reuse_req = can_reuse && front.visual.is_none();
            let Some((slot, skip)) = self.try_admit_paused(&tokens, reuse_req) else {
                return Ok(());
            };
            let paused = self.paused_active.pop_front().expect("paused active");
            self.core.target.set_slot_visual_local(slot, paused.visual);
            let skip = self
                .restore_store_mtp(slot, &paused.resume.history, skip, reuse_req)?
                .min(paused.resume.start);
            if skip >= paused.resume.start {
                self.finish_resumed(slot, paused.resume, paused.sink, Vec::new());
            } else {
                self.prefilling.push_back(PrefillSeq {
                    slot,
                    request: Request::default(),
                    sink: paused.sink,
                    pos: skip,
                    mtp_valid: skip,
                    solo_mode: false,
                    drop_before: skip,
                    d_ctx_pos: 0,
                    d_buf: Vec::new(),
                    resumed: Some(paused.resume),
                });
            }
        }
        while let Some(front) = self.paused_prefill.front() {
            let tokens = front.request.tokens.clone();
            let reuse_req = can_reuse && front.visual.is_none();
            let Some((slot, skip)) = self.try_admit_paused(&tokens, reuse_req) else {
                return Ok(());
            };
            let paused = self.paused_prefill.pop_front().expect("paused prefill");
            self.core.target.set_slot_visual_local(slot, paused.visual);
            let skip = self.restore_store_mtp(slot, &paused.request.tokens, skip, reuse_req)?;
            let n = paused.request.tokens.len();
            let drop_before = if self.can_batch_dflash() {
                skip + self.initial_df_base(n.saturating_sub(skip))
            } else {
                skip
            };
            self.prefilling.push_back(PrefillSeq {
                slot,
                request: paused.request,
                sink: paused.sink,
                pos: skip,
                mtp_valid: skip,
                solo_mode: false,
                drop_before,
                d_ctx_pos: 0,
                d_buf: Vec::new(),
                resumed: None,
            });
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
        {
            let hist = &seq.resumed.as_ref().expect("resumed").history;
            span(
                &mut rows,
                seq.slot,
                pos0,
                hist[pos0..pos0 + len].iter().copied(),
            );
        }
        loop {
            match self.ensure_pages(&rows) {
                Ok(()) => break,
                Err(Error::Kept(tessera_kv::Error::NoRoom(_))) if self.preempt_other(false) => {
                    continue;
                }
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
        if let Some((d_w, m_w)) = dual_widths {
            self.prefill_tail(&mut seq.d_buf, &taps, len)?;
            self.run_mtp_prefill_chunk(seq.slot, pos0 as u32, &shifted, &taps, 0, (d_w, m_w))?;
        } else {
            self.drafter.run_taps(
                self.core.target,
                seq.slot,
                pos0 as u32,
                &shifted,
                taps.as_in(),
                Wants::NONE,
                true,
            )?;
        }
        seq.pos = pos0 + len;
        seq.mtp_valid = pos0 + len;
        if seq.pos >= n {
            let resume = seq.resumed.take().expect("resumed");
            self.finish_resumed(seq.slot, resume, seq.sink, seq.d_buf);
        } else {
            self.prefilling.push_front(seq);
        }
        Ok(())
    }
}
