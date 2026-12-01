//! Online dual-drafter selection combining DFlash and native MTP.

use crate::mtp_draft::{MtpDrafter, draft_mtp, flush_mtp};
use crate::spec_len::{CostModel, SpecLen};
use crate::spec_loop::{SpecReq, run_speculate, spec_entry};
use crate::speculate::{Drafter, SpecStats};
use std::sync::Arc;
use switch::{DWELL, SWITCHES};
use tessera_engine_comm::{Reader, Writer};
use tessera_engine_hooks::adaptive::{Mode, ModeState, ModeTokens};
use tessera_engine_hooks::{Error, Event, Hooks, TapsBuf, TapsIn};

mod switch;

#[derive(Clone, Debug, PartialEq)]
struct PendingProbe {
    drafts: Vec<u32>,
    lp: Option<Vec<f32>>,
    matched: usize,
}

/// Deterministic per-round selector between DFlash and MTP drafters.
#[derive(Clone, Debug, PartialEq)]
pub struct DualSelector {
    pub dflash: SpecLen,
    pub mtp: SpecLen,
    pub dwell: usize,
    pub margin: f64,
    pub probe_every: usize,
    /// The drafter choice, by wire index.
    switch: usize,
    use_mtp: bool,
    since: usize,
    mtp_streak: usize,
    dflash_streak: usize,
    probe_gap: usize,
    probe: Option<PendingProbe>,
    tokens: Arc<ModeTokens>,
    mode: ModeState,
}

impl DualSelector {
    /// Creates a selector with default dwell, margin and probe cadence.
    pub fn new(dflash: SpecLen, mtp: SpecLen) -> Self {
        Self {
            dflash,
            mtp,
            dwell: 8,
            margin: 0.08,
            probe_every: 8,
            switch: DWELL,
            use_mtp: false,
            since: 0,
            mtp_streak: 0,
            dflash_streak: 0,
            probe_gap: 8,
            probe: None,
            tokens: Arc::new(ModeTokens::default()),
            mode: ModeState::default(),
        }
    }

    /// Configures tokenizer markers for code and tool mode tracking.
    pub fn with_mode_tokens(mut self, tokens: ModeTokens) -> Self {
        self.tokens = Arc::new(tokens);
        self
    }

    pub(crate) fn with_shared_tokens(mut self, tokens: Arc<ModeTokens>) -> Self {
        self.tokens = tokens;
        self
    }

    pub(crate) fn mode_tokens(&self) -> ModeTokens {
        (*self.tokens).clone()
    }

    pub(crate) fn dwell(&self) -> usize {
        self.dwell
    }

    pub(crate) fn since(&self) -> usize {
        self.since
    }

    pub(crate) fn margin(&self) -> f64 {
        self.margin
    }

    /// Applies an external drafter choice and returns whether it changed.
    pub(crate) fn set_use_mtp(&mut self, want_mtp: bool) -> bool {
        let switched = want_mtp != self.use_mtp;
        if switched {
            self.use_mtp = want_mtp;
            self.since = 0;
            if want_mtp {
                self.mtp_streak = 0;
                self.probe_gap = self.probe_every;
            } else {
                self.probe = None;
            }
        }
        self.since += 1;
        switched
    }

    /// Sets minimum rounds on one drafter before switching.
    pub fn with_dwell(mut self, dwell: usize) -> Self {
        self.dwell = dwell;
        self
    }

    /// Sets relative throughput gain required to switch drafters.
    pub fn with_margin(mut self, margin: f64) -> Self {
        self.margin = margin;
        self
    }

    /// Sets rounds between cross-drafter probe launches.
    pub fn with_probe(mut self, probe_every: usize) -> Self {
        self.probe_every = probe_every;
        self.probe_gap = probe_every;
        self
    }

    /// Returns a fresh selector for a new request.
    pub fn fresh(&self) -> Self {
        let mut fresh = Self::new(self.dflash.fresh(), self.mtp.fresh())
            .with_dwell(self.dwell)
            .with_margin(self.margin)
            .with_probe(self.probe_every)
            .with_shared_tokens(Arc::clone(&self.tokens));
        fresh.switch = self.switch;
        fresh
    }

    /// Advances output mode state across committed tokens.
    pub fn scan_tokens(&mut self, committed: &[u32]) {
        let prev = self.mode.mode();
        self.mode.scan(&self.tokens, committed);
        if prev == Mode::Prose && self.mode.mode() != Mode::Prose {
            self.probe_gap = self.probe_every;
        }
    }

    pub(super) fn active_margin(&self) -> f64 {
        if !self.use_mtp && self.mode.mode() != Mode::Prose {
            self.margin.max(0.15)
        } else {
            self.margin
        }
    }

    /// Whether the selector currently favors MTP over DFlash.
    pub fn use_mtp(&self) -> bool {
        self.use_mtp
    }

    /// Expected tokens per ms for `(mtp, dflash)`.
    pub fn rates(&self) -> (f64, f64) {
        let rm = self.mtp.best_rate(None, self.mtp.max_k(), self.mtp.max_k());
        let rd = self
            .dflash
            .best_rate(None, self.dflash.max_k(), self.dflash.max_k());
        (rm, rd)
    }

    /// Picks `(use_mtp, switched)` for the next speculative round.
    pub fn decide_next(&mut self, can_dflash: bool) -> (bool, bool) {
        if !can_dflash {
            let switched = !self.use_mtp;
            if switched {
                self.use_mtp = true;
                self.since = 0;
                self.mtp_streak = 0;
                self.probe_gap = self.probe_every;
                self.probe = None;
            }
            self.since += 1;
            return (true, switched);
        }
        let want_mtp = SWITCHES[self.switch].want_mtp(self);
        let switched = want_mtp != self.use_mtp;
        if switched {
            self.use_mtp = want_mtp;
            self.since = 0;
            if want_mtp {
                self.mtp_streak = 0;
                self.probe_gap = self.probe_every;
            } else {
                self.probe = None;
            }
        }
        self.since += 1;
        (self.use_mtp, switched)
    }

    /// Whether this MTP round should run a DFlash probe.
    pub fn should_probe(&mut self, can_dflash: bool) -> bool {
        if !can_dflash || self.probe_every == 0 || self.probe.is_some() {
            return false;
        }
        let gap = self.probe_gap.max(self.probe_every);
        self.mtp_streak += 1;
        if self.mtp_streak >= gap {
            self.mtp_streak = 0;
            return true;
        }
        false
    }

    /// Whether this DFlash round should catch up and score MTP.
    pub fn should_probe_mtp(&mut self) -> bool {
        if self.probe_every == 0 || self.mode.mode() != Mode::Prose {
            return false;
        }
        let mk = self.mtp.max_k();
        let mtp_ceil =
            (1.0 + mk as f64) / (self.mtp.cost.verify_ms(1 + mk) + self.mtp.cost.draft_ms(mk));
        let (_, rd) = self.rates();
        if rd * (1.0 + self.active_margin()) >= mtp_ceil {
            return false;
        }
        self.dflash_streak += 1;
        let cadence = if self.since <= self.dwell {
            self.probe_every.min(2)
        } else {
            self.probe_every.min(4)
        };
        self.dflash_streak.is_multiple_of(cadence)
    }

    /// Records DFlash probe drafts and log-probs for upcoming commits.
    pub fn start_probe(&mut self, drafts: Vec<u32>, lp: Option<Vec<f32>>) {
        self.probe = Some(PendingProbe {
            drafts,
            lp,
            matched: 0,
        });
    }

    /// Updates estimates after a DFlash round with optional log-probs.
    pub fn observe_dflash(
        &mut self,
        drafted: usize,
        accepted: usize,
        lp: Option<&[f32]>,
        mtp_d1: Option<u32>,
        first_post: u32,
    ) {
        self.dflash.observe(drafted, accepted, lp);
        if let Some(d1) = mtp_d1 {
            self.mtp.observe(1, usize::from(d1 == first_post), None);
        }
    }

    /// Updates MTP estimates and scores any active DFlash probe.
    pub fn observe_mtp(
        &mut self,
        drafted: usize,
        accepted: usize,
        lp: Option<&[f32]>,
        committed: &[u32],
    ) {
        self.mtp.observe(drafted, accepted, lp);
        self.feed_probe(committed);
    }

    /// Encodes static selector settings for rank broadcast.
    pub(crate) fn encode(&self, w: &mut Writer) {
        self.dflash.encode(w);
        self.mtp.encode(w);
        w.u32(self.dwell as u32)
            .f64(self.margin)
            .u32(self.probe_every as u32)
            .u32(self.switch as u32);
    }

    /// Decodes static selector settings sent by rank 0.
    pub(crate) fn decode(r: &mut Reader) -> Option<Self> {
        let dflash = SpecLen::decode(r)?;
        let mtp = SpecLen::decode(r)?;
        let dwell = r.u32()? as usize;
        let margin = r.f64()?;
        let probe_every = r.u32()? as usize;
        let switch = r.u32()? as usize;
        SWITCHES.get(switch)?;
        let mut selector = Self::new(dflash, mtp)
            .with_dwell(dwell)
            .with_margin(margin)
            .with_probe(probe_every);
        selector.switch = switch;
        Some(selector)
    }

    fn feed_probe(&mut self, committed: &[u32]) {
        let Some(mut p) = self.probe.take() else {
            return;
        };
        for &tok in committed {
            if p.matched < p.drafts.len() && p.drafts[p.matched] == tok {
                p.matched += 1;
            } else {
                let k_obs = (p.matched + 1).min(p.drafts.len());
                self.dflash.observe(k_obs, p.matched, p.lp.as_deref());
                self.update_probe_gap();
                return;
            }
        }
        if p.matched >= p.drafts.len() {
            self.dflash
                .observe(p.drafts.len(), p.matched, p.lp.as_deref());
            self.update_probe_gap();
        } else {
            self.probe = Some(p);
        }
    }

    fn update_probe_gap(&mut self) {
        let (rm, rd) = self.rates();
        if rd > rm * (1.0 + self.margin) {
            self.probe_gap = self.probe_every;
        } else {
            self.probe_gap = (self.probe_gap * 2).min(self.probe_every * 16);
        }
    }
}

pub(crate) fn split_taps(
    taps: &[f32],
    rows: usize,
    d_width: usize,
    m_width: usize,
) -> (Vec<f32>, Vec<f32>) {
    let total = d_width + m_width;
    let mut d_out = Vec::with_capacity(rows * d_width);
    let mut m_out = Vec::with_capacity(rows * m_width);
    for r in 0..rows {
        let base = r * total;
        d_out.extend_from_slice(&taps[base..base + d_width]);
        m_out.extend_from_slice(&taps[base + d_width..base + total]);
    }
    (d_out, m_out)
}

pub(crate) fn read_dev_cols(
    runner: &dyn tessera_run::Run,
    slot: tessera_lower::Slot,
    rows: usize,
    stride: usize,
    col_off: usize,
    width: usize,
) -> Result<Vec<f32>, Error> {
    if rows == 0 {
        return Ok(Vec::new());
    }
    if rows == 1 || width * 2 >= stride {
        let len = (rows - 1) * stride + width;
        let sub = tessera_lower::Slot {
            offset: slot.offset + col_off * 4,
            len,
            dims: 1,
            shape: [len as u32, 0, 0, 0],
            ..slot
        };
        let t = runner.read(sub)?;
        let raw = t.floats().map_err(tessera_run::Error::from)?;
        if rows == 1 {
            return Ok(raw[..width].to_vec());
        }
        let mut out = Vec::with_capacity(rows * width);
        for r in 0..rows {
            out.extend_from_slice(&raw[r * stride..r * stride + width]);
        }
        return Ok(out);
    }
    let mut out = Vec::with_capacity(rows * width);
    for r in 0..rows {
        let sub = tessera_lower::Slot {
            offset: slot.offset + (r * stride + col_off) * 4,
            len: width,
            dims: 1,
            shape: [width as u32, 0, 0, 0],
            ..slot
        };
        let t = runner.read(sub)?;
        out.extend_from_slice(t.floats().map_err(tessera_run::Error::from)?);
    }
    Ok(out)
}

pub(crate) fn run_dflash(
    dflash: &mut Drafter,
    slot: u32,
    anchor: u32,
    start: usize,
    ctx_pos: usize,
    pending: &[f32],
) -> Result<(Vec<u32>, Option<Vec<f32>>), Error> {
    let d_slot = if dflash.slots() > 1 { slot } else { 0 };
    let wants = dflash.draft_wants();
    let outputs = dflash.run_taps(d_slot, anchor, start, ctx_pos, TapsIn::Host(pending), wants)?;
    dflash.read_draft(&outputs)
}

/// Step limits and position for one dual-drafter round.
pub(crate) struct DualStep {
    pub slot: u32,
    pub start: usize,
    pub anchor: u32,
    pub room: usize,
    pub depth: usize,
    pub max_ctx: usize,
    pub chunk: usize,
}

/// Shared per-sequence state for dual DFlash and MTP decoding.
pub(crate) struct DualState {
    pub(crate) selector: DualSelector,
    /// Target position mapped to DFlash KV position zero.
    pub(crate) d_base: usize,
    pub(crate) d_ctx_pos: usize,
    pub(crate) d_pending: Vec<f32>,
    /// Next target position not yet written into MTP KV.
    pub(crate) m_start: u32,
    pub(crate) m_tokens: Vec<u32>,
    pub(crate) m_taps: Vec<f32>,
    pub(crate) round_mtp: bool,
    pub(crate) last_lp: Option<Vec<f32>>,
    pub(crate) last_mtp_d1: Option<u32>,
    pub(crate) switched: bool,
}

impl DualState {
    pub(crate) fn new(
        mut selector: DualSelector,
        (d_base, d_ctx_pos, d_pending): (usize, usize, Vec<f32>),
        (m_start, m_tokens, m_taps): (u32, Vec<u32>, Vec<f32>),
    ) -> Self {
        if let Some(&anchor) = m_tokens.last() {
            selector.scan_tokens(&[anchor]);
        }
        Self {
            selector,
            d_base,
            d_ctx_pos,
            d_pending,
            m_start,
            m_tokens,
            m_taps,
            round_mtp: false,
            last_lp: None,
            last_mtp_d1: None,
            switched: false,
        }
    }

    fn take_mtp(&mut self, start: usize) -> (u32, Vec<u32>, Vec<f32>) {
        let ms = self.m_start;
        self.m_start = start as u32;
        (
            ms,
            std::mem::take(&mut self.m_tokens),
            std::mem::take(&mut self.m_taps),
        )
    }

    fn step_dflash(
        &mut self,
        dflash: &mut Drafter,
        slot: u32,
        anchor: u32,
        d_start: usize,
    ) -> Result<(Vec<u32>, Option<Vec<f32>>), Error> {
        let out = run_dflash(
            dflash,
            slot,
            anchor,
            d_start,
            self.d_ctx_pos,
            &self.d_pending,
        )?;
        self.d_ctx_pos = d_start;
        self.d_pending.clear();
        Ok(out)
    }

    /// Proposes next drafts and returns any updated MTP cache watermark.
    pub(crate) fn draft(
        &mut self,
        target: &mut dyn Hooks,
        dflash: &mut Drafter,
        mtp: &mut MtpDrafter,
        step: DualStep,
    ) -> Result<(Vec<u32>, Option<usize>), Error> {
        self.draft_live(target, dflash, mtp, step, None)
    }

    /// Proposes drafts, keeping `live` device taps on GPU when possible.
    pub(crate) fn draft_live(
        &mut self,
        target: &mut dyn Hooks,
        dflash: &mut Drafter,
        mtp: &mut MtpDrafter,
        step: DualStep,
        live: Option<(TapsBuf, usize)>,
    ) -> Result<(Vec<u32>, Option<usize>), Error> {
        let block = dflash.block();
        let d_start = step.start - self.d_base;
        let can_dflash = step.start + block <= step.max_ctx && d_start + block <= dflash.context();
        let (use_mtp, switched) = self.selector.decide_next(can_dflash);
        self.round_mtp = use_mtp;
        self.switched = switched;
        self.last_mtp_d1 = None;
        let (d_w, m_w) = (dflash.tap_width(), mtp.hidden());
        let total = d_w + m_w;
        if !use_mtp {
            let mut mtp_valid = None;
            let probe_mtp = self.selector.should_probe_mtp();
            let live_dev = match live {
                Some((TapsBuf::Device { slot, addr, .. }, commit)) if self.d_pending.is_empty() => {
                    if probe_mtp {
                        let mt = read_dev_cols(target.runner(), slot, commit, total, d_w, m_w)?;
                        self.m_taps.extend_from_slice(&mt);
                    }
                    Some((slot, addr, commit))
                }
                Some((taps, commit)) => {
                    let raw = taps.into_host(target.runner(), total)?;
                    let (dt, mt) = split_taps(&raw, commit, d_w, m_w);
                    self.d_pending.extend_from_slice(&dt);
                    self.m_taps.extend_from_slice(&mt);
                    None
                }
                None => None,
            };
            if probe_mtp {
                let (ms, toks, taps) = self.take_mtp(step.start);
                self.last_mtp_d1 = flush_mtp(target, mtp, step.slot, ms, &toks, &taps, step.chunk)?;
                mtp_valid = Some(ms as usize + toks.len());
            }
            let (mut drafts, lp) = match live_dev {
                Some((slot, addr, commit)) => {
                    let wants = dflash.draft_wants();
                    let inp = TapsIn::Device {
                        addr,
                        rows: commit,
                        stride: total,
                    };
                    let d_slot = if dflash.slots() > 1 { step.slot } else { 0 };
                    let out = dflash.run_taps(
                        d_slot,
                        step.anchor,
                        d_start,
                        self.d_ctx_pos,
                        inp,
                        wants,
                    )?;
                    self.d_ctx_pos = d_start;
                    if !probe_mtp {
                        let mt = read_dev_cols(target.runner(), slot, commit, total, d_w, m_w)?;
                        self.m_taps.extend_from_slice(&mt);
                    }
                    dflash.read_draft(&out)?
                }
                None => self.step_dflash(dflash, step.slot, step.anchor, d_start)?,
            };
            let k = self.selector.dflash.choose(
                lp.as_deref(),
                drafts.len().min(step.room),
                drafts.len(),
            );
            self.last_lp = lp;
            drafts.truncate(k);
            return Ok((drafts, mtp_valid));
        }
        let live_mtp = match live {
            Some((taps @ TapsBuf::Device { slot, .. }, commit))
                if self.m_taps.is_empty()
                    && self.m_tokens.len() == commit
                    && commit <= step.chunk =>
            {
                let dt = read_dev_cols(target.runner(), slot, commit, total, 0, d_w)?;
                self.d_pending.extend_from_slice(&dt);
                Some(taps)
            }
            Some((taps, commit)) => {
                let raw = taps.into_host(target.runner(), total)?;
                let (dt, mt) = split_taps(&raw, commit, d_w, m_w);
                self.d_pending.extend_from_slice(&dt);
                self.m_taps.extend_from_slice(&mt);
                None
            }
            None => None,
        };
        if self.selector.should_probe(can_dflash) {
            let (probe, lp) = self.step_dflash(dflash, step.slot, step.anchor, d_start)?;
            self.selector.start_probe(probe, lp);
        }
        let (ms, toks, taps) = self.take_mtp(step.start);
        let avail = step.depth.min(self.selector.mtp.max_k()).min(step.room);
        if let Some(dev_taps) = live_mtp {
            let (drafts, lp) = draft_mtp(
                target,
                mtp,
                &self.selector.mtp,
                step.slot,
                ms,
                &toks,
                &dev_taps,
                Some((d_w, total)),
                step.start,
                avail,
                None,
            )?;
            self.last_lp = lp;
            return Ok((drafts, Some(step.start)));
        }
        let split = toks.len().saturating_sub(step.chunk);
        if split > 0 {
            flush_mtp(
                target,
                mtp,
                step.slot,
                ms,
                &toks[..split],
                &taps[..split * m_w],
                step.chunk,
            )?;
        }
        let tail_taps = TapsBuf::Host(taps[split * m_w..].to_vec());
        let (drafts, lp) = draft_mtp(
            target,
            mtp,
            &self.selector.mtp,
            step.slot,
            ms + split as u32,
            &toks[split..],
            &tail_taps,
            None,
            step.start,
            avail,
            None,
        )?;
        self.last_lp = lp;
        Ok((drafts, Some(step.start)))
    }

    /// Records verified tokens without copying taps to host yet.
    pub(crate) fn observe_tokens(
        &mut self,
        drafted: usize,
        accepted: usize,
        committed: &[u32],
        stats: Option<&mut SpecStats>,
    ) {
        if let Some(stats) = stats {
            if self.switched {
                stats.switches += 1;
            }
            if self.round_mtp {
                stats.mtp_steps += 1;
            } else {
                stats.dflash_steps += 1;
            }
        }
        if drafted > 0 {
            if self.round_mtp {
                self.selector
                    .observe_mtp(drafted, accepted, self.last_lp.as_deref(), committed);
            } else {
                self.selector.observe_dflash(
                    drafted,
                    accepted,
                    self.last_lp.as_deref(),
                    self.last_mtp_d1,
                    committed[0],
                );
            }
        }
        self.selector.scan_tokens(committed);
        self.m_tokens.extend_from_slice(committed);
    }

    /// Records verified tokens and queues committed taps for next round.
    pub(crate) fn observe(
        &mut self,
        drafted: usize,
        accepted: usize,
        committed: &[u32],
        d_taps: &[f32],
        m_taps: &[f32],
        stats: Option<&mut SpecStats>,
    ) {
        self.observe_tokens(drafted, accepted, committed, stats);
        self.d_pending.extend_from_slice(d_taps);
        self.m_taps.extend_from_slice(m_taps);
    }
}

/// Dual-drafter speculative decoding combining DFlash and native MTP.
pub struct DualSpeculate<'a> {
    target: &'a mut dyn Hooks,
    dflash: &'a mut Drafter,
    mtp: &'a mut MtpDrafter,
    depth: usize,
    selector: DualSelector,
    prefill_chunk: Option<usize>,
}

impl<'a> DualSpeculate<'a> {
    /// Pairs a dual-tapped target engine with DFlash and MTP drafters.
    pub fn new(
        target: &'a mut dyn Hooks,
        dflash: &'a mut Drafter,
        mtp: &'a mut MtpDrafter,
        depth: usize,
    ) -> Result<Self, Error> {
        if depth == 0 {
            return Err(Error::Rows);
        }
        let width = target.draft_taps()?;
        if depth.max(dflash.block().saturating_sub(1)) > target.exact_tail_slack() {
            return Err(Error::Stateful);
        }
        if width != dflash.tap_width() + mtp.hidden() {
            return Err(Error::Rows);
        }
        let d_len = SpecLen::fixed(dflash.block() - 1).with_cost(CostModel::dual_dflash());
        let m_len = SpecLen::fixed(depth)
            .with_cost(CostModel::dual_mtp())
            .with_mtp_seeds();
        Ok(Self {
            target,
            dflash,
            mtp,
            depth,
            selector: DualSelector::new(d_len, m_len),
            prefill_chunk: None,
        })
    }

    /// Replaces the online drafter selector configuration.
    pub fn with_selector(mut self, selector: DualSelector) -> Self {
        self.selector = selector;
        self
    }
}

spec_entry!(
    DualSpeculate<'a>,
    DualSelector,
    selector,
    |s, target, req, sel, emit| {
        let sel = sel.with_shared_tokens(Arc::clone(&s.selector.tokens));
        run_dual_req(target, s.dflash, s.mtp, s.depth, req, sel, emit)
    }
);

fn run_dual_req(
    target: &mut dyn Hooks,
    dflash: &mut Drafter,
    mtp: &mut MtpDrafter,
    depth: usize,
    req: SpecReq,
    selector: DualSelector,
    emit: &mut dyn FnMut(Event) -> bool,
) -> Result<SpecStats, Error> {
    let block = dflash.block();
    let (d_width, m_width) = (dflash.tap_width(), mtp.hidden());
    let (total, max_ctx, d_ctx) = (
        d_width + m_width,
        target.context().min(mtp.context()),
        dflash.context(),
    );
    let win = dflash.sliding_window();
    let drop_before = win.map_or(0, |w| req.request.tokens.len().saturating_sub(w));
    let mut pair = (dflash, mtp);
    run_speculate(
        target,
        &mut pair,
        req,
        emit,
        |target, (dflash, mtp), pos, prompt, len, taps| {
            let raw = taps.into_host(target.runner(), total)?;
            let (d_taps, m_taps) = split_taps(&raw, len, d_width, m_width);
            let end = pos + len;
            if end > drop_before && (prompt.len() - drop_before) + block <= d_ctx {
                let skip = drop_before.saturating_sub(pos);
                let (d_end, d_pos) = (end - drop_before, pos + skip - drop_before);
                let (in_t, w) = (
                    TapsIn::Host(&d_taps[skip * d_width..]),
                    dflash.draft_wants(),
                );
                dflash.run_taps(0, prompt[end], d_end, d_pos, in_t, w)?;
            }
            if prompt.len() <= max_ctx {
                let shifted = &prompt[pos + 1..end + 1];
                let wants = mtp.wants();
                mtp.run_taps(
                    target,
                    0,
                    pos as u32,
                    shifted,
                    TapsIn::Host(&m_taps),
                    wants,
                    true,
                )?;
            }
            Ok(())
        },
        |target, _, pos, prompt, anchor, taps| {
            let len = prompt.len() - pos;
            let raw = taps.into_host(target.runner(), total)?;
            let (d_all, m_taps) = split_taps(&raw, len, d_width, m_width);
            let skip = drop_before.saturating_sub(pos);
            let (d_pending, d_ctx_pos) =
                (d_all[skip * d_width..].to_vec(), pos + skip - drop_before);
            let m_tokens: Vec<u32> = prompt[pos + 1..].iter().copied().chain([anchor]).collect();
            Ok(DualState::new(
                selector,
                (drop_before, d_ctx_pos, d_pending),
                (pos as u32, m_tokens, m_taps),
            ))
        },
        |target, (dflash, mtp), st, start, anchor, remaining| {
            let room = remaining
                .saturating_sub(1)
                .min(max_ctx.saturating_sub(start + 1));
            if room == 0 {
                return Ok(None);
            }
            let step = DualStep {
                slot: 0,
                start,
                anchor,
                room,
                depth,
                max_ctx,
                chunk: usize::MAX,
            };
            let (drafts, _) = st.draft(target, dflash, mtp, step)?;
            Ok(Some(drafts))
        },
        |target, _, st, _start, drafted, accepted, posterior, block_taps, stats| {
            let commit = 1 + accepted;
            let raw = block_taps.into_host(target.runner(), total)?;
            let (d_taps, m_taps) = split_taps(&raw, commit, d_width, m_width);
            st.observe(
                drafted,
                accepted,
                &posterior[..commit],
                &d_taps,
                &m_taps,
                Some(stats),
            );
            Ok(())
        },
    )
}
