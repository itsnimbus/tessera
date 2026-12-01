//! Generic continuous-batching MTP and dual speculative decoding.

use crate::batch_dual::{BatchDfSeq, DualPeer};
use crate::draft_vocab::DraftVocabState;
use crate::dual::DualState;
use crate::mtp_draft::{MtpDrafter, MtpJob};
use crate::spec_len::{Calibration, CostModel, SpecLen};
use crate::spec_loop::{FNV_SEED, fnv_u32, span};
use std::collections::VecDeque;
use std::time::Instant;
use tessera_engine_hooks::Kept;
use tessera_engine_hooks::Sink;
use tessera_engine_hooks::sample::{Sampler, Target, accept, take};
use tessera_engine_hooks::{Error, Event, Hooks, Reason, Request, Row, TapsBuf, TapsIn, VerifyOut};
use tessera_lower::Wants;

pub(crate) mod admit;
#[cfg(test)]
mod admit_test;

/// Default maximum rows per prefill chunk.
pub(crate) const DEFAULT_CHUNK: usize = tessera_engine_settings::FAST_MAX_ROWS;

pub(crate) mod mode;
#[cfg(test)]
mod mode_test;
mod wire;
pub(crate) use wire::{RoundHost, Timing, drive_follow, drive_step};

/// Prompt snapshot length and peak rows of a kept tail.
pub(crate) type Snap = (Option<usize>, usize);

/// Shared target, slot pool, and prefix state for batched decoders.
pub(crate) struct BatchCore<'a> {
    pub(crate) target: &'a mut dyn Hooks,
    pub(crate) prefill_chunk: usize,
    pub(crate) max_ctx: usize,
    pub(crate) waiting: VecDeque<(Request, Sink)>,
    pub(crate) free: Vec<u32>,
    pub(crate) kept: Option<Kept>,
    pub(crate) admit: Box<dyn admit::Admit>,
    pub(crate) hash: u32,
}

impl<'a> BatchCore<'a> {
    pub(crate) fn new(
        target: &'a mut dyn Hooks,
        slots: usize,
        max_ctx: usize,
        paged: bool,
    ) -> Self {
        if paged && let Some(lanes) = target.lanes_mut() {
            lanes.reset();
        }
        let slack = target.exact_tail_slack();
        let kept = paged
            .then(|| {
                target
                    .lanes()
                    .map(|l| Kept::paged(slots, max_ctx, l.pages(), l.page).with_slack(slack))
            })
            .flatten();
        let free = if kept.is_some() {
            Vec::new()
        } else {
            (0..slots as u32).rev().collect()
        };
        Self {
            target,
            prefill_chunk: DEFAULT_CHUNK,
            max_ctx,
            waiting: VecDeque::new(),
            free,
            kept,
            admit: Box::new(admit::Headroom::default()),
            hash: FNV_SEED,
        }
    }

    pub(crate) fn reuse(&mut self, slots: usize) -> bool {
        if self.target.stateful() && !self.target.exact_tail_reusable() {
            return false;
        }
        if self.kept.is_none() {
            let slack = self.target.exact_tail_slack();
            self.kept = Some(Kept::new(slots, self.max_ctx).with_slack(slack));
            self.free.clear();
        }
        true
    }

    /// Restores extra prefix pages from the KV store past `skip`.
    pub(crate) fn restore_store(
        &mut self,
        slot: u32,
        tokens: &[u32],
        skip: usize,
    ) -> Result<usize, Error> {
        if self.target.stateful() {
            return Ok(skip);
        }
        self.target
            .restore_kv(self.kept.as_mut(), slot, tokens, skip, false)
    }

    /// Frees `slot`, or keeps its tail when `exact` is set.
    pub(crate) fn retire(&mut self, slot: u32, mut history: Vec<u32>, exact: Option<Snap>) {
        let cut = self.target.slot_visual_cut(slot, history.len());
        if exact.is_some() && cut < history.len() {
            history.clear();
        } else {
            history.truncate(cut);
        }
        self.target.clear_slot_visual_local(slot);
        if exact.is_none() && !self.target.stateful() {
            self.target
                .spill_kv(self.kept.as_ref(), slot, &history, false);
        }
        match (&mut self.kept, exact) {
            (Some(kept), Some((snap, peak))) => kept.finish_exact_prompt(slot, history, snap, peak),
            (Some(kept), None) => kept.finish(slot, history),
            (None, _) => self.free.push(slot),
        }
    }

    /// Expands the target paged KV pool when `front_len` needs headroom.
    pub(crate) fn grow_target_kv(&mut self, front_len: usize) {
        let Some(kept) = &self.kept else {
            return;
        };
        let Some(need) = kept.grow_needed_for_admit(front_len) else {
            return;
        };
        let cur = kept.pool_pages();
        let max = self.target.max_pool_pages();
        if cur >= max || need <= cur {
            return;
        }
        let target = (cur * 2).max(need).min(max);
        if let Ok(got) = self.target.resize_kv_pool(target)
            && let Some(kept) = &mut self.kept
        {
            kept.expand(got);
        }
    }

    /// Picks a slot for the front waiting request.
    pub(crate) fn admit_front<T: Default>(
        &mut self,
        (gated, busy, charge): (bool, bool, bool),
        pick: impl FnOnce(&mut Kept, &Request) -> Option<(u32, T)>,
    ) -> Option<(u32, T)> {
        let Some(kept) = &mut self.kept else {
            return self.free.pop().map(|slot| (slot, T::default()));
        };
        let (front, _) = self.waiting.front()?;
        let extra = if charge { front.tokens.len() } else { 0 };
        if gated
            && !self
                .admit
                .admit(admit::Ask::of(kept.totals().pool, busy, extra))
        {
            return None;
        }
        pick(kept, front)
    }

    pub(crate) fn pop_admitted(&mut self, slot: u32, skip: usize) -> Admitted {
        let (mut request, sink) = self.waiting.pop_front().expect("waiting request");
        request.sampling = request.sampling.seeded();
        Admitted {
            slot,
            skip,
            request,
            sink: Some(sink),
        }
    }

    /// Builds `ActiveSeq` after picking `anchor` for a finished prompt.
    pub(crate) fn accept_prefill(
        &mut self,
        slot: u32,
        request: Request,
        sink: Option<Sink>,
        sampler: Sampler,
        anchor: u32,
    ) -> (ActiveSeq, bool) {
        let n = request.tokens.len();
        fnv_u32(&mut self.hash, anchor);
        let history = request.tokens.clone();
        let mut act = ActiveSeq {
            slot,
            request,
            sink,
            start: n,
            anchor,
            drafts: Vec::new(),
            spec: SpecLen::fixed(1),
            draft_lps: Vec::new(),
            draft_vocab: DraftVocabState::default(),
            emitted: 0,
            cancelled: false,
            solo: None,
            batch_df: None,
            d_tail: Vec::new(),
            history,
            mtp_valid: 0,
            sampler,
        };
        let done = act.commit(&[anchor], self.max_ctx);
        let ended = done.is_some() || (self.target.rank().is_none() && act.cancelled);
        (act, ended)
    }

    /// Runs the final prefill chunk and builds `ActiveSeq`.
    pub(crate) fn finish_prefill(
        &mut self,
        slot: u32,
        request: Request,
        sink: Option<Sink>,
        rows: &[Row],
        mtp_valid: usize,
        push_anchor: bool,
    ) -> Result<(ActiveSeq, TapsBuf, bool), Error> {
        let mut sampler = Sampler::new(request.sampling);
        let (anchor, taps) = self.target.prefill_pick(rows, &mut sampler)?;
        let (mut act, ended) = self.accept_prefill(slot, request, sink, sampler, anchor);
        act.mtp_valid = mtp_valid;
        if push_anchor {
            act.history.push(anchor);
        }
        Ok((act, taps, ended))
    }
}

/// Builds verify rows, spans, and sampling flag.
pub(crate) fn verify_rows<T>(
    active: &[T],
    max_ctx: usize,
    seq_of: impl Fn(&T) -> &ActiveSeq,
) -> (Vec<Row>, Vec<(usize, usize)>, bool) {
    let mut rows = Vec::new();
    let mut spans = Vec::with_capacity(active.len());
    let mut sampling = false;
    for item in active {
        let seq = seq_of(item);
        let k = seq.drafts.len().min(seq.room(max_ctx));
        spans.push((rows.len(), k));
        seq.verify(&mut rows, k);
        sampling |= !seq.sampler.greedy();
    }
    (rows, spans, sampling)
}

/// Removes finished `slots` from `active` and returns them.
pub(crate) fn retire_from<T>(
    active: &mut Vec<T>,
    slots: &[u32],
    slot_of: impl Fn(&T) -> u32,
) -> Vec<T> {
    active
        .extract_if(.., |t| slots.contains(&slot_of(t)))
        .collect()
}

/// Removes `active` entries marked true in `finished` and returns them.
pub(crate) fn retire_finished<T>(active: &mut Vec<T>, finished: &[bool]) -> Vec<T> {
    let mut orig = 0;
    active
        .extract_if(.., |_| {
            orig += 1;
            finished[orig - 1]
        })
        .collect()
}

/// Prefill chunk length, keeping sampled final chunks one row.
pub(crate) fn prefill_len(n: usize, pos: usize, chunk: usize, greedy: bool) -> usize {
    let mut len = (n - pos).min(chunk);
    if !greedy && pos + len == n && len > 1 {
        len = n - 1 - pos;
    }
    len
}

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

/// One active request decoded inside a shared speculative batch.
pub(crate) struct ActiveSeq {
    pub(crate) slot: u32,
    pub(crate) request: Request,
    pub(crate) sink: Option<Sink>,
    /// Next target position (prompt length plus emitted tokens).
    pub(crate) start: usize,
    /// Last committed token, verified at row 0 next round.
    pub(crate) anchor: u32,
    /// Current round's proposed draft tokens.
    pub(crate) drafts: Vec<u32>,
    /// Per-sequence adaptive draft length estimator.
    pub(crate) spec: SpecLen,
    /// Draft softmax log-probabilities for the current round.
    pub(crate) draft_lps: Vec<f32>,
    /// Adaptive draft vocab prefix tracker.
    pub(crate) draft_vocab: DraftVocabState,
    pub(crate) emitted: usize,
    /// Set on rank 0 when client drops the stream.
    pub(crate) cancelled: bool,
    /// Active solo DFlash/MTP state when decoding alone.
    pub(crate) solo: Option<DualState>,
    /// Multi-slot DFlash + deferred MTP state when `dflash.slots() > 1`.
    pub(crate) batch_df: Option<BatchDfSeq>,
    /// Rolling recent DFlash taps for tail promotion.
    pub(crate) d_tail: Vec<f32>,
    /// Prompt plus emitted tokens for prefix reuse.
    pub(crate) history: Vec<u32>,
    /// Rows written into the MTP drafter KV cache.
    pub(crate) mtp_valid: usize,
    pub(crate) sampler: Sampler,
}

impl ActiveSeq {
    /// Applies target verify outputs, emitting tokens and returning finish status.
    pub(crate) fn apply_verify(
        &mut self,
        k: usize,
        off: usize,
        out: &mut VerifyOut,
        max_ctx: usize,
        hash: &mut u32,
    ) -> (usize, Vec<u32>, Option<Reason>) {
        let (accepted, bonus) = match out {
            VerifyOut::Ids(ids) => accept(&self.drafts[..k], Target::Ids(&ids[off..off + 1 + k])),
            VerifyOut::Logits(logits, vocab) => {
                let lo = off * *vocab;
                let hi = (off + 1 + k) * *vocab;
                self.sampler
                    .verify(&self.drafts[..k], &mut logits[lo..hi], *vocab, &[], 0)
            }
        };
        fnv_u32(hash, accepted as u32);
        fnv_u32(hash, bonus);
        let commit = 1 + accepted;
        let mut committed = Vec::with_capacity(commit);
        committed.extend_from_slice(&self.drafts[..accepted]);
        committed.push(bonus);
        self.start += commit;
        self.anchor = bonus;
        self.drafts.clear();
        let done = self.commit(&committed, max_ctx);
        (accepted, committed, done)
    }

    /// Takes `tokens` and sends them. Returns the end, if any.
    pub(crate) fn commit(&mut self, tokens: &[u32], max_ctx: usize) -> Option<Reason> {
        let mut done = None;
        for &tok in tokens {
            done = take(&self.request, &mut self.emitted, tok, || {
                if !self.cancelled
                    && let Some(cb) = &mut self.sink
                    && !cb(Event::Token(tok))
                {
                    self.cancelled = true;
                    let _ = cb(Event::Done(Reason::Stop));
                }
                true
            });
            if done.is_some() {
                break;
            }
        }
        if done.is_none() && self.start >= max_ctx {
            done = Some(Reason::Context);
        }
        if let Some(reason) = done
            && !self.cancelled
            && let Some(cb) = &mut self.sink
        {
            let _ = cb(Event::Done(reason));
        }
        done
    }

    /// The room for drafts in the next verify.
    pub(crate) fn room(&self, max_ctx: usize) -> usize {
        let rem = self.request.max_tokens.saturating_sub(self.emitted);
        let ctx_rem = max_ctx.saturating_sub(self.start);
        rem.saturating_sub(1).min(ctx_rem.saturating_sub(1))
    }

    /// Appends the anchor's row and `k` draft rows.
    pub(crate) fn verify(&self, rows: &mut Vec<Row>, k: usize) {
        let block = self.drafts[..k].iter().copied();
        span(
            rows,
            self.slot,
            self.start,
            [self.anchor].into_iter().chain(block),
        );
    }
}

/// Surviving session state handed from verify to batched MTP draft.
pub(crate) struct DraftJob {
    pub(crate) active_idx: usize,
    pub(crate) slot: u32,
    pub(crate) old_start: u32,
    pub(crate) new_start: usize,
    pub(crate) committed: Vec<u32>,
    pub(crate) tap_row_off: usize,
    pub(crate) avail: usize,
}

/// Newly admitted session synchronized across ranks.
pub(crate) struct Admitted {
    pub(crate) slot: u32,
    pub(crate) skip: usize,
    pub(crate) request: Request,
    pub(crate) sink: Option<Sink>,
}

/// Admitted sequence advancing through chunked prompt prefill.
pub(crate) struct PrefillSeq {
    pub(crate) slot: u32,
    pub(crate) request: Request,
    pub(crate) sink: Option<Sink>,
    pub(crate) pos: usize,
    pub(crate) mtp_valid: usize,
    pub(crate) solo_mode: bool,
    pub(crate) drop_before: usize,
    pub(crate) d_ctx_pos: usize,
    pub(crate) d_buf: Vec<f32>,
}

/// Multi-slot continuous-batching MTP and optional DFlash decoder.
pub struct BatchMtp<'a> {
    pub(crate) core: BatchCore<'a>,
    pub(crate) drafter: &'a mut MtpDrafter,
    pub(crate) dual: Option<DualPeer<'a>>,
    pub(crate) depth: usize,
    pub(crate) spec_len: SpecLen,
    /// Draft costs fit to this device's measured rounds.
    pub(crate) calibration: Calibration,
    /// Latencies measured this round, sent with the next.
    pub(crate) timing: Timing,
    pub(crate) prefilling: VecDeque<PrefillSeq>,
    pub(crate) active: Vec<ActiveSeq>,
    pub(crate) reuse: bool,
    pub(crate) mode: Box<dyn mode::Mode>,
}

impl<'a> BatchMtp<'a> {
    pub(crate) fn init(
        target: &'a mut dyn Hooks,
        drafter: &'a mut MtpDrafter,
        dual: Option<DualPeer<'a>>,
        depth: usize,
        max_ctx: usize,
    ) -> Result<Self, Error> {
        if let Some(lanes) = drafter.lanes_mut() {
            lanes.reset();
        }
        if let (Some(tl), Some(dl)) = (target.lanes(), drafter.lanes())
            && (tl.page != dl.page || tl.pages() != dl.pages())
        {
            return Err(Error::Rows);
        }
        let slots = target.slots().min(drafter.slots());
        let spec_len = SpecLen::fixed(depth)
            .with_cost(CostModel::mtp())
            .with_mtp_seeds();
        Ok(Self {
            core: BatchCore::new(target, slots, max_ctx, true),
            drafter,
            dual,
            depth,
            calibration: Calibration::new(spec_len.cost),
            timing: Timing::default(),
            spec_len,
            prefilling: VecDeque::new(),
            active: Vec::new(),
            reuse: false,
            mode: Box::new(mode::Lone::default()),
        })
    }

    /// Configures adaptive or fixed draft length selection.
    pub fn with_spec_len(mut self, spec_len: SpecLen) -> Self {
        self.calibration = Calibration::new(spec_len.cost);
        self.spec_len = spec_len;
        self
    }

    /// Pairs a multi-slot tapped target engine with its MTP drafter.
    pub fn new(
        target: &'a mut dyn Hooks,
        drafter: &'a mut MtpDrafter,
        depth: usize,
    ) -> Result<Self, Error> {
        if depth == 0 {
            return Err(Error::Rows);
        }
        let width = target.tap_width().ok_or(Error::Taps)?;
        if width != drafter.hidden() {
            return Err(Error::Rows);
        }
        let max_ctx = target.context().min(drafter.context());
        Self::init(target, drafter, None, depth, max_ctx)
    }
}

/// Public driver methods shared by the batched speculative decoders.
macro_rules! batch_methods {
    ($ty:ident $(, $flag:ident)?) => {
        impl $ty<'_> {
            /// Retains finished slots for prefix reuse.
            pub fn reuse(&mut self) {
                let slots = self.core.target.slots().min(self.drafter.slots());
                let _on = self.core.reuse(slots);
                $(self.$flag = _on;)?
            }

            /// Sets the maximum prompt rows per prefill step.
            pub fn with_prefill_chunk(mut self, rows: usize) -> Self {
                self.core.prefill_chunk = rows.max(1);
                self
            }

            /// Queues an answer. Unfit requests finish at once.
            pub fn submit(&mut self, request: Request, sink: Sink) {
                queue_request(&mut self.core.waiting, self.core.max_ctx, request, sink);
            }

            /// Whether any answer is waiting, prefilling, or decoding.
            pub fn busy(&self) -> bool {
                !self.core.waiting.is_empty() || !self.prefilling.is_empty() || !self.active.is_empty()
            }

            /// Runs one round: admit, prefill, verify, and draft.
            pub fn step(&mut self) -> Result<bool, Error> {
                drive_step(self)
            }

            /// Follower rank loop executing rank 0's batched rounds.
            pub fn follow(&mut self) -> Result<(), Error> {
                drive_follow(self)
            }
        }
    };
}
pub(crate) use batch_methods;

batch_methods!(BatchMtp, reuse);

impl<'a> RoundHost<'a> for BatchMtp<'a> {
    fn core(&mut self) -> &mut BatchCore<'a> {
        &mut self.core
    }
    fn is_busy(&self) -> bool {
        self.busy()
    }
    fn collect_cancelled(&self) -> Vec<u32> {
        self.active
            .iter()
            .filter(|s| s.cancelled)
            .map(|s| s.slot)
            .collect()
    }
    fn admit_local(&mut self) -> Vec<Admitted> {
        if self.active.iter().any(|s| s.cancelled) {
            return Vec::new();
        }
        let mut out = Vec::new();
        let can_reuse = self.can_reuse();
        let paged = self.core.target.lanes().is_some();
        while let Some((front_len, front_vis)) = self
            .core
            .waiting
            .front()
            .map(|(r, _)| (r.tokens.len(), r.visual.is_some()))
        {
            if let Some(need) = self
                .core
                .kept
                .as_ref()
                .and_then(|k| k.grow_needed_for_admit(front_len))
            {
                let _ = self.grow_kv_pool(need);
            }
            let busy = !self.active.is_empty() || !self.prefilling.is_empty() || !out.is_empty();
            let Some((slot, skip)) =
                self.core
                    .admit_front((paged, busy, !can_reuse || front_vis), |kept, req| {
                        crate::batch_dual::admit_one(
                            kept,
                            &req.tokens,
                            can_reuse && req.visual.is_none(),
                        )
                    })
            else {
                break;
            };
            out.push(self.core.pop_admitted(slot, skip));
        }
        out
    }
    fn retire_slots(&mut self, slots: &[u32]) {
        for s in retire_from(&mut self.active, slots, |s| s.slot) {
            self.retire_slot(s.slot, s.history, s.mtp_valid);
        }
    }
    fn take_timing(&mut self) -> Timing {
        Timing {
            step: self.dual.as_mut().and_then(|p| p.pending_timing.take()),
            ..std::mem::take(&mut self.timing)
        }
    }
    fn apply_timing(&mut self, timing: Timing) {
        if let (Some(peer), Some((rows, ms))) = (self.dual.as_mut(), timing.step) {
            peer.adaptive.observe_step(rows as usize, ms);
        }
        self.calibrate(timing);
    }
    fn run_round(&mut self, admitted: Vec<Admitted>, follower: bool) -> Result<(), Error> {
        self.exec_round(admitted, follower)
    }
}

/// Milliseconds since `clock`.
fn since(clock: Instant) -> f64 {
    clock.elapsed().as_secs_f64() * 1e3
}

impl BatchMtp<'_> {
    /// Fits costs to `timing` and gives every stream the fit.
    fn calibrate(&mut self, timing: Timing) {
        let fit = &mut self.calibration;
        if let Some((rows, ms)) = timing.verify {
            let (peeked, commit) = timing.commit.unwrap_or_default();
            fit.verify(rows as usize, peeked as usize, ms + commit);
        }
        if let Some((steps, ms)) = timing.draft {
            fit.draft(steps as usize, ms);
        }
        let cost = fit.model();
        self.spec_len.cost = cost;
        for seq in &mut self.active {
            seq.spec.cost = cost;
        }
    }

    pub(crate) fn can_reuse(&self) -> bool {
        self.reuse && (self.core.target.lanes().is_none() || self.drafter.lanes().is_some())
    }

    pub(crate) fn retire_slot(&mut self, slot: u32, mut history: Vec<u32>, mtp_valid: usize) {
        if self.can_reuse() {
            history.truncate(mtp_valid.min(self.core.max_ctx));
            self.core.retire(slot, history, None);
        } else {
            self.core.retire(slot, Vec::new(), None);
        }
        self.maybe_shrink_kv_pool();
    }

    fn exec_round(&mut self, admitted: Vec<Admitted>, follower: bool) -> Result<(), Error> {
        if !admitted.is_empty() {
            if self.active.len() == 1 && self.active[0].solo.is_some() {
                self.demote_solo()?;
            }
            if self.prefilling.len() == 1 && self.prefilling[0].solo_mode {
                self.demote_prefill();
            }
            let solo_admit = self.dual.is_some()
                && !self.can_batch_dflash()
                && self.mode.solo(self.flight(), admitted.len());
            let can_reuse = self.can_reuse();
            for mut item in admitted {
                if follower && let Some(kept) = &mut self.core.kept {
                    let item_reuse = can_reuse && !self.core.target.has_slot_visual(item.slot);
                    let Some((slot, _)) =
                        crate::batch_dual::admit_one(kept, &item.request.tokens, item_reuse)
                    else {
                        return Err(Error::RowPlace);
                    };
                    debug_assert_eq!(slot, item.slot);
                }
                notify_kept(&mut item.sink, item.skip);
                let n = item.request.tokens.len();
                let win = solo_admit
                    .then(|| self.dual.as_ref()?.dflash.sliding_window())
                    .flatten();
                let drop_before = if solo_admit {
                    win.map_or(item.skip, |w| n.saturating_sub(w).max(item.skip))
                } else if self.can_batch_dflash() {
                    item.skip + self.initial_df_base(n.saturating_sub(item.skip))
                } else {
                    item.skip
                };
                self.prefilling.push_back(PrefillSeq {
                    slot: item.slot,
                    request: item.request,
                    sink: item.sink,
                    pos: item.skip,
                    mtp_valid: item.skip,
                    solo_mode: solo_admit,
                    drop_before,
                    d_ctx_pos: 0,
                    d_buf: Vec::new(),
                });
            }
        }
        if !self.prefilling.is_empty() {
            if !self.prefilling[0].solo_mode && self.can_batch_dflash() {
                self.dual_prefill_step()?;
            } else {
                self.prefill_step()?;
            }
        }
        self.active.sort_by_key(|s| s.slot);
        if self.active.is_empty() {
            return Ok(());
        }
        if self.active.len() == 1 && self.active[0].solo.is_some() {
            return self.verify_solo();
        }
        if self.can_batch_dflash() {
            return self.dual_verify_and_draft();
        }
        self.verify_and_draft()
    }

    /// Advances the head prefilling sequence by one chunk.
    fn prefill_step(&mut self) -> Result<(), Error> {
        let mut seq = self.prefilling.pop_front().expect("prefill seq");
        let n = seq.request.tokens.len();
        let pos0 = seq.pos;
        let len = prefill_len(
            n,
            pos0,
            self.core.prefill_chunk,
            seq.request.sampling.greedy(),
        );
        let dual_widths = self.dual.as_ref().map(|p| (p.d_width, p.m_width));
        let mut rows = Vec::with_capacity(len);
        let chunk = &seq.request.tokens[pos0..pos0 + len];
        span(&mut rows, seq.slot, pos0, chunk.iter().copied());
        self.ensure_pages(&rows)?;
        if pos0 + len < n {
            let taps = self.core.target.step_taps_only(&rows)?;
            let shifted = &seq.request.tokens[pos0 + 1..pos0 + len + 1];
            if let Some((d_w, m_w)) = dual_widths {
                let end = pos0 + len;
                if seq.solo_mode && end > seq.drop_before {
                    let (dt, mt) = self.split_dual_taps(taps, len)?;
                    if let Some(peer) = self.dual.as_mut() {
                        if (n - seq.drop_before) + peer.block <= peer.dflash.context() {
                            let skip = seq.drop_before.saturating_sub(pos0);
                            let (d_end, d_pos) =
                                (end - seq.drop_before, pos0 + skip - seq.drop_before);
                            let wants = peer.dflash.draft_wants();
                            let d_slot = if peer.dflash.slots() > 1 { seq.slot } else { 0 };
                            peer.dflash.run_taps(
                                d_slot,
                                seq.request.tokens[end],
                                d_end,
                                d_pos,
                                TapsIn::Host(&dt[skip * d_w..]),
                                wants,
                            )?;
                            seq.d_ctx_pos = d_end;
                        }
                        peer.push_rows(&mut seq.d_buf, &dt, 0, len);
                    }
                    self.drafter.run_taps(
                        self.core.target,
                        seq.slot,
                        pos0 as u32,
                        shifted,
                        TapsIn::Host(&mt),
                        Wants::NONE,
                        true,
                    )?;
                } else {
                    self.prefill_tail(&mut seq.d_buf, &taps, len)?;
                    self.run_mtp_prefill_chunk(
                        seq.slot,
                        pos0 as u32,
                        shifted,
                        &taps,
                        0,
                        (d_w, m_w),
                    )?;
                }
                seq.mtp_valid = end;
            } else {
                self.drafter.run_taps(
                    self.core.target,
                    seq.slot,
                    pos0 as u32,
                    shifted,
                    taps.as_in(),
                    Wants::NONE,
                    true,
                )?;
                seq.mtp_valid = pos0 + len;
            }
            seq.pos = pos0 + len;
            self.prefilling.push_front(seq);
            return Ok(());
        }
        let (mut act, taps, ended) = self.core.finish_prefill(
            seq.slot,
            seq.request,
            seq.sink,
            &rows,
            seq.mtp_valid,
            true,
        )?;
        if ended {
            self.retire_slot(act.slot, act.history, act.mtp_valid);
            return Ok(());
        }
        act.spec = self.spec_len.fresh();
        act.draft_vocab = DraftVocabState::new(&act.history, self.core.target.draft_vocab_cap());
        let mut shifted = Vec::with_capacity(len);
        shifted.extend_from_slice(&act.request.tokens[pos0 + 1..]);
        shifted.push(act.anchor);
        if seq.solo_mode {
            let (dt, mt) = self.split_dual_taps(taps, len)?;
            let skip = seq.drop_before.saturating_sub(pos0);
            let d_pending = dt[skip * dual_widths.expect("dual widths").0..].to_vec();
            let selector = self.dual.as_ref().expect("dual peer").selector.fresh();
            act.solo = Some(DualState::new(
                selector,
                (seq.drop_before, seq.d_ctx_pos, d_pending),
                (pos0 as u32, shifted, mt),
            ));
            self.active.push(act);
            let idx = self.active.len() - 1;
            self.solo_draft(idx)?;
            return Ok(());
        }
        self.prefill_tail(&mut seq.d_buf, &taps, len)?;
        self.draft_prefill_final(&mut act, pos0, n, shifted, taps)?;
        act.d_tail = seq.d_buf;
        self.active.push(act);
        Ok(())
    }

    fn verify_and_draft(&mut self) -> Result<(), Error> {
        let s_count = self.active.len();
        let (rows, spans, sampling) = verify_rows(&self.active, self.core.max_ctx, |s| s);
        self.ensure_pages(&rows)?;
        let peek = self.core.target.stateful() && spans.iter().any(|&(_, k)| k > 0);
        let clock = Instant::now();
        let (mut out, raw_taps) = self.step_verify_batch(&rows, sampling, peek)?;
        self.timing.verify = Some((rows.len() as u32, since(clock)));
        let dual_info = self.dual.as_ref().map(|p| (p.d_width, p.block));
        let ranked = self.core.target.rank().is_some();
        let mut jobs: Vec<DraftJob> = Vec::with_capacity(s_count);
        let mut finished: Vec<bool> = vec![false; s_count];
        let mut keep = vec![false; rows.len()];
        for (i, &(off, k)) in spans.iter().enumerate() {
            let (old_start, prev_emitted) = (self.active[i].start as u32, self.active[i].emitted);
            let (accepted, committed, done) = self.active[i].apply_verify(
                k,
                off,
                &mut out,
                self.core.max_ctx,
                &mut self.core.hash,
            );
            let seq = &mut self.active[i];
            if k > 0 {
                let lp = (!seq.draft_lps.is_empty()).then_some(seq.draft_lps.as_slice());
                seq.spec.observe(k, accepted, lp);
                seq.draft_lps.clear();
            }
            seq.draft_vocab.observe(&committed);
            let fin = done.is_some() || (!ranked && seq.cancelled);
            let keep_n = if fin {
                1 + (seq.emitted - prev_emitted).min(accepted)
            } else {
                1 + accepted
            };
            keep[off..off + keep_n].fill(true);
            seq.history.extend_from_slice(&committed);
            if fin {
                finished[i] = true;
                continue;
            }
            let avail = self.depth.min(seq.room(self.core.max_ctx));
            if avail > 0 {
                jobs.push(DraftJob {
                    active_idx: i,
                    slot: seq.slot,
                    old_start,
                    new_start: seq.start,
                    committed,
                    tap_row_off: off,
                    avail,
                });
            }
        }
        if peek {
            let clock = Instant::now();
            self.core.target.commit_rows(&keep)?;
            self.timing.commit = Some((s_count as u32, since(clock)));
        }
        let survivors = finished.iter().filter(|&&f| !f).count();
        let flight = mode::Flight {
            active: survivors,
            prefilling: self.prefilling.len(),
        };
        let promote = jobs.len() == 1
            && dual_info.is_some_and(|(_, block)| {
                let seq = &self.active[jobs[0].active_idx];
                let left = seq.request.max_tokens.saturating_sub(seq.emitted);
                seq.start + block <= self.core.max_ctx && self.mode.promote(flight, left)
            });
        if promote {
            let job = jobs.remove(0);
            let (d_all, m_all) = self.split_dual_taps(raw_taps, rows.len())?;
            let peer = self.dual.as_ref().expect("dual peer");
            let seq = &mut self.active[job.active_idx];
            peer.push_rows(
                &mut seq.d_tail,
                &d_all,
                job.tap_row_off,
                job.committed.len(),
            );
            self.promote_solo(job, &m_all)?;
        } else if !jobs.is_empty() {
            if let Some(peer) = &self.dual
                && self.mode.tail(survivors + self.prefilling.len())
            {
                let d_all = self.read_dual_d_taps(&raw_taps, rows.len())?;
                for job in &jobs {
                    let seq = &mut self.active[job.active_idx];
                    peer.push_rows(
                        &mut seq.d_tail,
                        &d_all,
                        job.tap_row_off,
                        job.committed.len(),
                    );
                }
            }
            let chain_n = jobs.iter().map(|j| j.avail).min().unwrap_or(0);
            let clock = Instant::now();
            let steps = self.apply_batch_mtp(&jobs, &raw_taps, chain_n, false, |j| {
                (
                    j.active_idx,
                    MtpJob {
                        slot: j.slot,
                        old_start: j.old_start,
                        new_start: j.new_start,
                        tokens: &j.committed,
                        tap_row_off: j.tap_row_off,
                    },
                )
            })?;
            self.timing.draft = Some((steps as u32, since(clock)));
        }
        for seq in retire_finished(&mut self.active, &finished) {
            self.retire_slot(seq.slot, seq.history, seq.mtp_valid);
        }
        Ok(())
    }
}
