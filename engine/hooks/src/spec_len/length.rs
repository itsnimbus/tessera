//! Draft-length selection, runtime step timing, skip cooldown, and tap buffering.

use super::depth::{DRAFT_TAG, SplitTag, VERIFY_TAG, split_tag};
use super::{CostModel, DEFAULT_LEVELS, MAX_K, SpecLen};
use crate::{Error, TapsBuf};
use std::cell::Cell;
use tessera_engine_comm::{Reader, Writer};
use tessera_run::{Error as RunError, Run};

/// Warmed power-of-2 draft lengths (`M = k + 1`).
const POW2_LEVELS: [usize; 4] = [1, 3, 7, 15];

/// Initial consecutive skip rounds when `k = 0` wins.
pub(super) const SKIP_MIN: usize = 4;

/// Maximum consecutive skip rounds before probing again.
pub(super) const SKIP_MAX: usize = 16;

const EWMA_ALPHA: f64 = 0.2;
const MAX_VALID_MS: f64 = 10_000.0;
const OUTLIER_RESEED: u8 = 3;
const MAX_PACKED_DRAFT_US: u32 = (1 << 22) - 1;

/// Chooses draft lengths. Ranks name a choice by its index.
pub(super) trait Length: Sync {
    /// The lengths the choice may give, up to `cap`.
    fn levels(&self, cap: usize) -> Vec<usize>;
    /// The length to verify and its tokens per ms.
    fn pick(
        &self,
        spec: &SpecLen,
        lp: Option<&[f32]>,
        limit: usize,
        drafted: usize,
    ) -> (usize, f64);
    /// Whether one more MTP draft past `n` pays.
    fn more(&self, spec: &SpecLen, lp: Option<&[f32]>, n: usize) -> bool;
    /// MTP drafts to chain from `avail`.
    fn chain(&self, spec: &SpecLen, avail: usize) -> usize;
}

/// Every choice, in wire order.
pub(super) static LENGTHS: [&dyn Length; 2] = [&Fixed, &Adaptive];
pub(super) const FIXED: usize = 0;
pub(super) const ADAPTIVE: usize = 1;

/// Always the longest length allowed.
struct Fixed;

impl Length for Fixed {
    fn levels(&self, cap: usize) -> Vec<usize> {
        vec![cap]
    }

    fn pick(
        &self,
        spec: &SpecLen,
        lp: Option<&[f32]>,
        limit: usize,
        drafted: usize,
    ) -> (usize, f64) {
        (limit, spec.ratio(limit, lp, drafted.max(limit)).1)
    }

    fn more(&self, spec: &SpecLen, _lp: Option<&[f32]>, n: usize) -> bool {
        n < spec.max_k
    }

    fn chain(&self, _spec: &SpecLen, avail: usize) -> usize {
        avail
    }
}

/// The level with the most expected tokens per ms.
struct Adaptive;

impl Length for Adaptive {
    fn levels(&self, cap: usize) -> Vec<usize> {
        let mut levels: Vec<usize> = DEFAULT_LEVELS
            .iter()
            .copied()
            .filter(|&k| k <= cap)
            .collect();
        if levels.last().copied() != Some(cap) {
            levels.push(cap);
        }
        levels
    }

    fn pick(
        &self,
        spec: &SpecLen,
        lp: Option<&[f32]>,
        limit: usize,
        drafted: usize,
    ) -> (usize, f64) {
        let mut best_k = 0usize;
        let mut best_r = -1.0f64;
        if spec.allow_zero {
            let ms0 = spec.verify_ms(1) + spec.draft_ms(drafted);
            best_r = 1.0 / ms0;
        }
        for &k in &spec.levels {
            if k > limit {
                break;
            }
            let r = spec.ratio(k, lp, drafted).1;
            if r > best_r * (1.0 + 1e-9) {
                best_r = r;
                best_k = k;
            }
        }
        match best_k {
            0 if !spec.allow_zero => (limit, spec.ratio(limit, lp, drafted).1),
            _ => (best_k, best_r),
        }
    }

    fn more(&self, spec: &SpecLen, lp: Option<&[f32]>, n: usize) -> bool {
        let Some(&next) = spec.levels.iter().find(|&&k| k > n) else {
            return false;
        };
        let now = match spec.levels.iter().any(|&k| k <= n) {
            true => spec.best_rate(lp, n, n),
            false => 0.0,
        };
        let known = lp.map(|arr| &arr[..arr.len().min(n)]);
        spec.ratio(next, known, next).1 > now
    }

    fn chain(&self, spec: &SpecLen, avail: usize) -> usize {
        let mut n = 1;
        while n < avail && self.more(spec, None, n) {
            n += 1;
        }
        n
    }
}

/// Warmed power-of-2 draft levels up to `cap`.
pub(super) fn bucket_levels(cap: usize) -> Vec<usize> {
    let cap = cap.clamp(1, MAX_K);
    if cap <= 2 {
        return (1..=cap).collect();
    }
    POW2_LEVELS.iter().copied().filter(|&k| k <= cap).collect()
}

/// Per-bucket EWMA latency tracker with warmup and outlier filter.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct TimedSample {
    ewma: f64,
    prev_ms: f64,
    count: u32,
    outliers: u8,
}

impl TimedSample {
    fn observe(&mut self, ms: f64) -> bool {
        if !ms.is_finite() || ms <= 0.0 || ms > MAX_VALID_MS {
            return false;
        }
        if self.count == 0 {
            self.prev_ms = ms;
            self.count = 1;
            self.outliers = 0;
            return false;
        }
        if self.count == 1 {
            if ms >= 0.25 * self.prev_ms && ms <= 4.0 * self.prev_ms {
                self.ewma = ms;
                self.prev_ms = ms;
                self.count = 2;
                self.outliers = 0;
                return true;
            }
            self.prev_ms = ms;
            return false;
        }
        if ms > 3.0 * self.ewma + 5.0 || ms < 0.25 * self.ewma {
            if self.outliers > 0 && ms >= 0.25 * self.prev_ms && ms <= 4.0 * self.prev_ms {
                self.outliers = self.outliers.saturating_add(1);
            } else {
                self.outliers = 1;
            }
            self.prev_ms = ms;
            if self.outliers >= OUTLIER_RESEED {
                self.ewma = ms;
                self.outliers = 0;
                self.count = self.count.saturating_add(1);
                return true;
            }
            return false;
        }
        self.outliers = 0;
        self.ewma += EWMA_ALPHA * (ms - self.ewma);
        self.prev_ms = ms;
        self.count = self.count.saturating_add(1);
        true
    }

    fn value(&self) -> Option<f64> {
        (self.count >= 2 && self.ewma.is_finite() && self.ewma > 0.0).then_some(self.ewma)
    }

    fn from_wire(ms: f64) -> Self {
        if ms.is_finite() && ms > 0.0 {
            Self {
                ewma: ms,
                prev_ms: ms,
                count: 2,
                outliers: 0,
            }
        } else {
            Self::default()
        }
    }

    fn absorb(&mut self, other: Self) {
        if other.count < 2 {
            if self.count == 0 && other.count == 1 {
                *self = other;
            }
            return;
        }
        if self.count < 2 || other.count > self.count {
            *self = other;
        } else {
            self.ewma += EWMA_ALPHA * (other.ewma - self.ewma);
        }
    }
}

/// Runtime-measured split verify and draft latency EWMA table.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StepTiming {
    verify: [TimedSample; MAX_K + 2],
    draft: TimedSample,
}

impl StepTiming {
    /// Records one measured target verify step for `rows`.
    pub fn observe_verify(&mut self, rows: usize, ms: f64) -> bool {
        if rows == 0 || rows > MAX_K + 1 {
            return false;
        }
        self.verify[rows].observe(ms)
    }

    /// Records one measured drafter launch duration in ms.
    pub fn observe_draft(&mut self, ms: f64) -> bool {
        self.draft.observe(ms)
    }

    /// Monotonic measured verify latency EWMA for `rows`, if warmed.
    pub fn verify_ms(&self, rows: usize) -> Option<f64> {
        if !(1..=MAX_K + 1).contains(&rows) {
            return None;
        }
        let mut out = self.verify[rows].value()?;
        for r in 1..rows {
            if let Some(prev) = self.verify[r].value() {
                out = out.max(prev);
            }
        }
        Some(out)
    }

    /// Measured lower and upper monotonic bounds around `rows`.
    pub(super) fn verify_bounds(&self, rows: usize) -> (Option<f64>, Option<f64>) {
        let mut lo: Option<f64> = None;
        for r in 1..rows.min(MAX_K + 2) {
            if let Some(v) = self.verify_ms(r) {
                lo = Some(lo.map_or(v, |cur| cur.max(v)));
            }
        }
        let mut hi: Option<f64> = None;
        for r in (rows + 1)..=MAX_K + 1 {
            if let Some(v) = self.verify_ms(r) {
                hi = Some(v);
                break;
            }
        }
        (lo, hi)
    }

    /// Measured draft latency EWMA, if warmed.
    pub fn draft_ms(&self) -> Option<f64> {
        self.draft.value()
    }

    /// Whether at least one warmed bucket exists.
    pub fn has_measurements(&self) -> bool {
        self.draft.value().is_some() || (1..=MAX_K + 1).any(|r| self.verify[r].value().is_some())
    }

    /// Merges measurements from `other` into `self`.
    pub fn absorb(&mut self, other: &Self) {
        self.draft.absorb(other.draft);
        for r in 1..=MAX_K + 1 {
            self.verify[r].absorb(other.verify[r]);
        }
    }

    /// Encodes warmed timing buckets for rank broadcast.
    pub(super) fn encode(&self, w: &mut Writer) {
        let mut vals = [0.0f64; MAX_K + 2];
        vals[0] = self.draft.value().unwrap_or(0.0);
        for (dst, src) in vals[1..].iter_mut().zip(&self.verify[1..]) {
            *dst = src.value().unwrap_or(0.0);
        }
        w.f64s(&vals);
    }

    /// Decodes warmed timing buckets sent by rank 0.
    pub(super) fn decode(r: &mut Reader) -> Option<Self> {
        let vals = r.f64s()?;
        if vals.len() != MAX_K + 2 {
            return None;
        }
        let mut verify = [TimedSample::default(); MAX_K + 2];
        for (dst, &ms) in verify[1..].iter_mut().zip(&vals[1..]) {
            *dst = TimedSample::from_wire(ms);
        }
        Some(Self {
            verify,
            draft: TimedSample::from_wire(vals[0]),
        })
    }

    /// Packs a single-slot split timing sample for rank broadcast.
    pub fn pack_single(
        any_draft: bool,
        rows: usize,
        flushed: usize,
        block: usize,
        verify_ms: f64,
        draft_ms: f64,
    ) -> (u32, f64) {
        if !any_draft || flushed > block {
            return (VERIFY_TAG | rows as u32, verify_ms);
        }
        let draft_us = (draft_ms * 1000.0).round();
        if rows <= 0xFF
            && draft_us.is_finite()
            && draft_us >= 1.0
            && draft_us <= MAX_PACKED_DRAFT_US as f64
        {
            let tag = VERIFY_TAG | DRAFT_TAG | ((draft_us as u32) << 8) | (rows as u32);
            return (tag, verify_ms);
        }
        (rows as u32, verify_ms + draft_ms)
    }

    /// Applies one broadcast timing sample, returning `(changed, batch_step)`.
    pub fn apply_tagged(&mut self, tag: u32, ms: f64) -> (bool, Option<(usize, f64)>) {
        match split_tag(tag) {
            SplitTag::Both(raw) => {
                let rows = (raw & 0xFF) as usize;
                let draft_ms = ((raw >> 8) as f64) / 1000.0;
                let cv = self.observe_verify(rows, ms);
                let cd = self.observe_draft(draft_ms);
                (cv || cd, Some((rows, ms + draft_ms)))
            }
            SplitTag::Draft(_) => (self.observe_draft(ms), None),
            SplitTag::Verify(rows) => (self.observe_verify(rows as usize, ms), None),
            SplitTag::Raw(rows) => (false, Some((rows as usize, ms))),
        }
    }

    /// Fits a calibrated `CostModel` from measured buckets and `seed`.
    pub fn fit_cost(&self, seed: CostModel, block_draft: bool) -> CostModel {
        let mut out = seed;
        let mut pts: [(usize, f64); MAX_K + 1] = [(0, 0.0); MAX_K + 1];
        let mut n = 0usize;
        for r in 1..=MAX_K + 1 {
            if let Some(v) = self.verify[r].value() {
                pts[n] = (r, v);
                n += 1;
            }
        }
        if n == 1 {
            let (m0, v0) = pts[0];
            let scale = (v0 / seed.verify_ms(m0).max(1e-6)).clamp(0.02, 50.0);
            out.base_ms = (seed.base_ms * scale).max(0.05);
            out.per_row_ms = (seed.per_row_ms * scale).max(0.0);
        } else if n >= 2 {
            if let Some(v1) = self.verify_ms(1) {
                let base = v1.max(0.05);
                let (mut num, mut den) = (0.0, 0.0);
                for &(r, v) in &pts[..n] {
                    if r > 1 {
                        let dx = (r - 1) as f64;
                        num += dx * (v - base);
                        den += dx * dx;
                    }
                }
                out.base_ms = base;
                out.per_row_ms = if den > 0.0 { (num / den).max(0.0) } else { 0.0 };
            } else {
                let (mut sx, mut sy, mut min_v) = (0.0, 0.0, f64::INFINITY);
                for &(r, v) in &pts[..n] {
                    sx += (r - 1) as f64;
                    sy += v;
                    min_v = min_v.min(v);
                }
                let (mx, my) = (sx / n as f64, sy / n as f64);
                let (mut sxx, mut sxy) = (0.0, 0.0);
                for &(r, v) in &pts[..n] {
                    let dx = (r - 1) as f64 - mx;
                    sxx += dx * dx;
                    sxy += dx * (v - my);
                }
                let slope = if sxx > 1e-12 {
                    (sxy / sxx).max(0.0)
                } else {
                    0.0
                };
                out.base_ms = (my - slope * mx).max(0.1 * min_v).max(0.05);
                out.per_row_ms = slope;
            }
        }
        if let Some(d) = self.draft.value() {
            if block_draft {
                out.draft_round_ms = d.max(0.01);
            } else {
                let scale = (d / seed.draft_round_ms.max(1e-6)).clamp(0.02, 50.0);
                out.draft_round_ms = (seed.draft_round_ms * scale).max(0.01);
                out.draft_each_ms = (seed.draft_each_ms * scale).max(0.0);
            }
        }
        out
    }
}

/// Pre-draft decision for one speculative step.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DraftAction {
    /// Normal speculative draft step.
    #[default]
    Run,
    /// Skip launching the drafter and buffer target taps.
    Skip,
    /// Probe acceptance after cooldown with at least one draft.
    Probe,
}

/// Deterministic exponential-backoff cooldown controller for `k = 0` skipping.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SkipCooldown {
    cooldown: usize,
    remaining: usize,
    in_cooldown: bool,
}

impl SkipCooldown {
    /// Resets cooldown state back to active drafting.
    pub fn reset(&mut self) {
        self.cooldown = 0;
        self.remaining = 0;
        self.in_cooldown = false;
    }

    /// Chooses whether to run, skip, or probe before drafting.
    pub fn decide(&mut self, spec: &SpecLen, avail: usize) -> DraftAction {
        if !spec.is_adaptive() || !spec.allow_zero() || avail == 0 {
            self.reset();
            return DraftAction::Run;
        }
        if self.in_cooldown {
            if self.remaining > 0 {
                self.remaining -= 1;
                return DraftAction::Skip;
            }
            return DraftAction::Probe;
        }
        if spec.choose(None, avail, 0) == 0 {
            self.cooldown = SKIP_MIN;
            self.remaining = SKIP_MIN - 1;
            self.in_cooldown = true;
            return DraftAction::Skip;
        }
        DraftAction::Run
    }

    /// Updates cooldown backoff after observing a verify outcome.
    pub fn on_step_result(
        &mut self,
        spec: &SpecLen,
        avail: usize,
        action: DraftAction,
        verified_k: usize,
        accepted: usize,
    ) {
        if !spec.is_adaptive() || !spec.allow_zero() || avail == 0 {
            self.reset();
            return;
        }
        if action != DraftAction::Probe {
            return;
        }
        if verified_k == 0 {
            self.remaining = self.cooldown.max(SKIP_MIN);
            self.in_cooldown = true;
            return;
        }
        if spec.choose(None, avail, 0) > 0 {
            self.reset();
        } else if accepted > 0 {
            self.cooldown = SKIP_MIN;
            self.remaining = 0;
            self.in_cooldown = true;
        } else {
            self.cooldown = (self.cooldown.max(SKIP_MIN) * 2).min(SKIP_MAX);
            self.remaining = self.cooldown;
            self.in_cooldown = true;
        }
    }
}

/// Preserves target hidden-state taps across skipped drafting rounds.
pub struct TapAccum {
    ctx_pos: usize,
    skip: usize,
    live: Option<TapsBuf>,
    pending: Vec<f32>,
}

impl TapAccum {
    /// Starts tap tracking from final prefill chunk taps.
    pub fn new(ctx_pos: usize, skip: usize, live: TapsBuf) -> Self {
        Self {
            ctx_pos,
            skip,
            live: Some(live),
            pending: Vec::new(),
        }
    }

    pub fn ctx_pos(&self) -> usize {
        self.ctx_pos
    }

    /// Whether no host-buffered taps await a flush.
    pub fn is_live_only(&self) -> bool {
        self.pending.is_empty() && self.live.is_some()
    }

    /// Pending host-buffered floats across skipped steps.
    pub fn pending(&self) -> &[f32] {
        &self.pending
    }

    /// Copies transient live taps to host before skipping.
    pub fn materialize(&mut self, runner: &dyn Run, width: usize) -> Result<(), Error> {
        let Some(taps) = self.live.take() else {
            return Ok(());
        };
        let raw = taps.into_host(runner, width)?;
        let start = (self.skip * width).min(raw.len());
        self.pending.extend_from_slice(&raw[start..]);
        self.skip = 0;
        Ok(())
    }

    /// Takes the live zero-copy buffer and leading skip.
    pub fn take_live(&mut self) -> Option<(TapsBuf, usize)> {
        let skip = self.skip;
        self.skip = 0;
        self.live.take().map(|t| (t, skip))
    }

    /// Clears pending host taps and advances `ctx_pos`.
    pub fn finish_flush(&mut self, new_ctx_pos: usize) {
        self.pending.clear();
        self.live = None;
        self.skip = 0;
        self.ctx_pos = new_ctx_pos;
    }

    /// Drops buffered taps when no future drafts fit.
    pub fn clear(&mut self) {
        self.live = None;
        self.pending.clear();
        self.skip = 0;
    }

    /// Stores `commit` newly verified tap rows.
    pub fn push_commit(
        &mut self,
        runner: &dyn Run,
        mut taps: TapsBuf,
        commit: usize,
        width: usize,
    ) -> Result<(), Error> {
        taps.keep_rows(commit, width);
        if self.pending.is_empty() && self.live.is_none() {
            self.live = Some(taps);
            self.skip = 0;
            return Ok(());
        }
        let host = taps.into_host(runner, width)?;
        self.pending.extend_from_slice(&host);
        Ok(())
    }
}

/// Copies rows `[row_off .. row_off + rows)` into `dst`.
pub fn append_taps_slice(
    dst: &mut Vec<f32>,
    raw: &TapsBuf,
    cached_host: &mut Option<Vec<f32>>,
    runner: &dyn Run,
    row_off: usize,
    rows: usize,
    width: usize,
) -> Result<(), Error> {
    if rows == 0 {
        return Ok(());
    }
    let (lo, hi) = (row_off * width, (row_off + rows) * width);
    match raw {
        TapsBuf::Host(v) => {
            if hi > v.len() {
                return Err(Error::Rows);
            }
            dst.extend_from_slice(&v[lo..hi]);
        }
        TapsBuf::Device { slot, .. } => {
            if cached_host.is_none() {
                let data = runner.read(*slot)?;
                let floats = data.floats().map_err(RunError::from)?;
                *cached_host = Some(floats.to_vec());
            }
            let buf = cached_host.as_deref().expect("cached host taps");
            if hi > buf.len() {
                return Err(Error::Rows);
            }
            dst.extend_from_slice(&buf[lo..hi]);
        }
    }
    Ok(())
}

/// Request-scoped timing accumulator for single-stream DFlash.
pub struct DFlashTiming {
    ranked: bool,
    lead: bool,
    is_guided: bool,
    learned: Cell<StepTiming>,
}

impl DFlashTiming {
    /// Creates timing state seeded from `policy`.
    pub fn new(rank: Option<u32>, is_guided: bool, policy: &SpecLen) -> Self {
        Self {
            ranked: rank.is_some(),
            lead: rank.is_none_or(|r| r == 0),
            is_guided,
            learned: Cell::new(*policy.timing()),
        }
    }

    /// Records a drafter step duration on the active policy.
    pub fn observe_draft(&self, spec: &mut SpecLen, ms: f64) {
        if !spec.is_adaptive() {
            return;
        }
        if !self.ranked {
            spec.observe_draft(ms);
            self.learned.set(*spec.timing());
        } else if self.lead {
            let mut t = self.learned.get();
            t.observe_draft(ms);
            self.learned.set(t);
        }
    }

    /// Records a target verify duration on the active policy.
    pub fn observe_verify(&self, spec: &mut SpecLen, rows: usize, ms: f64) {
        if self.is_guided || !spec.is_adaptive() {
            return;
        }
        if !self.ranked {
            spec.observe_verify(rows, ms);
            self.learned.set(*spec.timing());
        } else if self.lead {
            let mut t = self.learned.get();
            t.observe_verify(rows, ms);
            self.learned.set(t);
        }
    }

    /// Merges learned timing back into `policy` after the request.
    pub fn finish(&self, policy: &mut SpecLen) {
        if self.lead && policy.is_adaptive() {
            policy.absorb_timing(&self.learned.get());
        }
    }
}

/// Per-request DFlash skip-drafting and tap state.
pub struct DFlashState {
    pub taps: TapAccum,
    pub spec: SpecLen,
    pub last_lp: Option<Vec<f32>>,
    pub cooldown: SkipCooldown,
    pub last_action: DraftAction,
}

impl DFlashState {
    /// Starts state from final prefill chunk taps.
    pub fn new(ctx_pos: usize, skip: usize, taps: TapsBuf, spec: SpecLen) -> Self {
        Self {
            taps: TapAccum::new(ctx_pos, skip, taps),
            spec,
            last_lp: None,
            cooldown: SkipCooldown::default(),
            last_action: DraftAction::Run,
        }
    }

    /// Applies adaptive length selection to proposed drafts.
    pub fn pick_draft(
        &mut self,
        mut drafts: Vec<u32>,
        lp: Option<Vec<f32>>,
        avail: usize,
    ) -> Option<Vec<u32>> {
        let avail = drafts.len().min(avail);
        if avail == 0 {
            self.last_lp = None;
            return None;
        }
        let k = self
            .spec
            .choose_for(self.last_action, lp.as_deref(), avail, drafts.len());
        self.last_lp = lp;
        drafts.truncate(k);
        Some(drafts)
    }

    /// Updates acceptance, timing, cooldown, and buffered taps after verify.
    #[allow(clippy::too_many_arguments)]
    pub fn advance(
        &mut self,
        runner: &dyn Run,
        timing: &DFlashTiming,
        width: usize,
        (spec_n, spec_acc): (usize, usize),
        commit: usize,
        verify_ms: f64,
        next_avail: usize,
        fits: bool,
        block_taps: TapsBuf,
        stats: &mut super::SpecStats,
    ) -> Result<(), Error> {
        if spec_n > 0 {
            self.spec.observe(spec_n, spec_acc, self.last_lp.as_deref());
            stats.dflash_steps += 1;
        }
        timing.observe_verify(&mut self.spec, 1 + spec_n, verify_ms);
        self.cooldown
            .on_step_result(&self.spec, next_avail, self.last_action, spec_n, spec_acc);
        if fits {
            self.taps.push_commit(runner, block_taps, commit, width)?;
        } else {
            self.taps.clear();
        }
        Ok(())
    }
}
