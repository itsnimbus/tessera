//! Many answers in flight, one step feeding them all.

use crate::guide::{Edit, settle};
use crate::kept::{ExactAdopt, Kept, SnapTrack, Totals};
use crate::lanes::Lanes;
use crate::ranks::ParkedProfile;
use crate::sample::{Sampler, Target, Weights, accept, take};
use crate::{
    Allowed, Engine, Error, Event, Hooks, Launch, Reason, Request, Row, Sink, TokenLogprob,
    VisualPrompt, ends, launch_of,
};
use std::collections::VecDeque;
use tessera_engine_settings::progress::Progress;
use tessera_graph::DimName::{Context, Segments};
use tessera_graph::Role;
use tessera_lower::{PEEK, Report, Wants};

mod runtime;
mod warm;

use warm::Visit;

crate::metric_registry!(REQUESTS = "requests");
crate::metric!(WAITING in REQUESTS = Gauge "tessera:requests_waiting", "Answers waiting for a slot.");
crate::metric!(RUNNING in REQUESTS = Gauge "tessera:requests_running", "Answers that hold a slot.");
crate::metric!(PROMPT in REQUESTS = Counter "tessera:prompt_tokens_total", "Prompt tokens of admitted answers.");
crate::metric!(MADE in REQUESTS = Counter "tessera:generation_tokens_total", "Tokens the answers made.");

/// An answer in flight, in its slot.
pub struct Seq {
    pub slot: u32,
    request: Request,
    sink: Sink,
    /// Tokens fed: the prompt, then each answer token.
    fed: usize,
    /// Prompt length in tokens, before any generated tokens.
    prompt_len: usize,
    /// Saved recurrent state checkpoints for this slot.
    snaps: SnapTrack,
    /// The tokens of the fed rows.
    history: Vec<u32>,
    /// Tokens to feed: the prompt, then picked and forced tokens.
    pending: VecDeque<u32>,
    made: usize,
    /// Choices for the next pick.
    next: Allowed,
    /// Changes to the next pick's logits.
    edits: Vec<Edit>,
    /// Per-sequence token sampler.
    sampler: Sampler,
}

impl Seq {
    /// The row feeding pending token `i`.
    pub fn row(&self, i: usize) -> Option<Row> {
        Some(Row {
            slot: self.slot,
            token: *self.pending.get(i)?,
            position: (self.fed + i) as u32,
        })
    }

    /// Tokens still to feed.
    pub fn pending(&self) -> usize {
        self.pending.len()
    }

    /// Whether more than one token waits, as with a prompt.
    pub fn prefilling(&self) -> bool {
        self.pending.len() > 1
    }

    /// Counts `n` tokens fed. `target` gives the token after them.
    fn advance(&mut self, n: usize, target: Target, lp: Option<TokenLogprob>) -> Option<Reason> {
        self.history.extend(self.pending.drain(..n));
        self.fed += n;
        if !self.pending.is_empty() {
            return None;
        }
        let (_, id) = accept(&[], target);
        if let Some(guide) = &mut self.request.guide
            && guide.accept(id).is_err()
        {
            return Some(Reason::Guide);
        }
        if let Some(reason) = self.take(id, lp) {
            return Some(reason);
        }
        self.pending.push_back(id);
        self.settle()
    }

    /// Takes an answer token and sends it.
    fn take(&mut self, id: u32, lp: Option<TokenLogprob>) -> Option<Reason> {
        let mut lp = lp;
        take(&self.request, &mut self.made, id, || {
            MADE.add(1);
            if let Some(entry) = lp.take()
                && !(self.sink)(Event::Logprob(entry))
            {
                return false;
            }
            (self.sink)(Event::Token(id))
        })
    }

    /// Adds forced and single-choice tokens, then reads the next set.
    fn settle(&mut self) -> Option<Reason> {
        let mut guide = self.request.guide.take()?;
        let logprobs = self.request.logprobs;
        let out = settle(&mut *guide, |id| {
            let lp = logprobs.map(|top_n| TokenLogprob::forced(id, top_n));
            let reason = self.take(id, lp);
            if reason.is_none() {
                self.pending.push_back(id);
            }
            reason
        });
        self.request.guide = Some(guide);
        match out {
            Ok((next, edits)) => {
                (self.next, self.edits) = (next, edits);
                None
            }
            Err(reason) => Some(reason),
        }
    }
}

/// One launch's result for each pick.
enum Picked {
    Ids(Vec<u32>),
    Drawn(Vec<Weights>, Vec<f32>, Vec<Option<TokenLogprob>>),
}

impl Picked {
    /// The target of pick `k`.
    fn target(&self, k: usize) -> Target<'_> {
        match self {
            Picked::Ids(ids) => Target::Ids(&ids[k..=k]),
            Picked::Drawn(rows, units, _) => Target::Drawn(&rows[k..=k], &units[k..=k]),
        }
    }

    /// Takes the logprob of pick `k`, if sampled with logprobs.
    fn take_lp(&mut self, k: usize) -> Option<TokenLogprob> {
        match self {
            Picked::Ids(_) => None,
            Picked::Drawn(_, _, lps) => lps.get_mut(k).and_then(Option::take),
        }
    }
}

/// Which rows the next step feeds, within a row budget.
pub trait Policy {
    fn pick(&mut self, seqs: &[Seq], budget: usize) -> Vec<Row>;

    /// The answer to pause when the shared pool fills.
    fn victim(&mut self, seqs: &[Seq]) -> Option<usize> {
        seqs.len().checked_sub(1)
    }
}

/// Decodes first, then prompts contiguously within the budget.
pub struct Fair;

impl Policy for Fair {
    fn pick(&mut self, seqs: &[Seq], budget: usize) -> Vec<Row> {
        let mut rows: Vec<Row> = seqs
            .iter()
            .filter(|s| !s.prefilling())
            .filter_map(|s| s.row(0))
            .collect();
        for s in seqs.iter().filter(|s| s.prefilling()) {
            let room = budget.saturating_sub(rows.len());
            if room == 0 {
                break;
            }
            for i in 0..room.min(s.pending()) {
                if let Some(row) = s.row(i) {
                    rows.push(row);
                }
            }
        }
        rows
    }
}

/// Prefix length before the first visual span.
fn visual_cut(visual: Option<&VisualPrompt>, len: usize) -> usize {
    match visual {
        None => len,
        Some(v) => v.first_span_pos().min(len),
    }
}

/// Launch row limit when `graph` uses sliding KV rings.
pub(crate) fn ring_chunk(graph: &tessera_graph::Graph) -> usize {
    let any = (0..graph.kept.len() as u32).any(|i| tessera_lower::sliding_ring(graph, i).is_some());
    if !any {
        return 0;
    }
    graph
        .dims
        .iter()
        .find(|d| d.name == tessera_graph::DimName::Rows)
        .map_or(tessera_lower::RING_CHUNK, |d| {
            (d.size.max() as usize).min(tessera_lower::RING_CHUNK)
        })
}

impl Engine {
    /// Device bytes the runner holds now.
    pub fn bytes(&self) -> u64 {
        self.runner.held().total()
    }

    /// Bytes the device reports. Zero when it reports none.
    pub fn memory(&self) -> u64 {
        self.runner.platform().memory
    }

    /// Whether finished slots can adopt an exact tail in place.
    pub fn exact_tail_reusable(&self) -> bool {
        self.stateful
    }

    /// Seeds `slot`'s PLE token history with an adopted `prefix`.
    pub fn seed_ple(&mut self, slot: u32, prefix: &[u32]) {
        if let Some(p) = &mut self.ple {
            p.seed(slot, prefix);
        }
    }
}

/// Answers a batch gave up when its engine closed.
#[derive(Default)]
pub struct Parked {
    waiting: VecDeque<(Request, Sink)>,
    paused: VecDeque<Seq>,
    profile: Option<ParkedProfile>,
}

impl Drop for Parked {
    fn drop(&mut self) {
        if let Some(mut profile) = self.profile.take() {
            profile.flush();
        }
    }
}

/// Many answers over one engine, a step at a time.
pub struct Batch<'a> {
    engine: &'a mut Engine,
    policy: Box<dyn Policy>,
    waiting: VecDeque<(Request, Sink)>,
    /// Active answers paused when the shared pool filled.
    paused: VecDeque<Seq>,
    active: Vec<Seq>,
    /// Admitted reads, run before the next step.
    reading: Vec<Seq>,
    free: Vec<u32>,
    /// Set when finished answers keep their rows.
    kept: Option<Kept>,
    /// Set when `reuse()` explicitly enabled prefix caching.
    reuse_exact: bool,
    /// The most rows one step feeds, when asked.
    budget: Option<usize>,
    /// Waiting answers stay waiting.
    closed: bool,
}

impl Engine {
    /// Rows one prefill step feeds: `asked`, else the default.
    pub fn chunk(&self, asked: Option<usize>) -> usize {
        self.chunk_at(asked, 0)
    }

    pub(crate) fn wants_full(&self) -> Wants {
        match self.taps.is_some() {
            true => Wants::roles(&self.graph, self.full, &[Role::Tokens, Role::Taps]),
            false => Wants::role(&self.graph, self.full, Role::Tokens),
        }
    }

    /// Fast-path diagnostic report for a `rows`-row decode launch.
    pub fn lowering_report(&mut self, rows: usize) -> Result<Report, Error> {
        self.explained(Launch::Decode(rows))
    }

    /// The report for one prompt's prefill step of `rows`.
    pub fn prefill_report(&mut self, rows: usize) -> Result<Report, Error> {
        self.explained(Launch::Prefill(rows))
    }

    fn explained(&mut self, launch: Launch) -> Result<Report, Error> {
        let view = crate::probe::Lowering {
            graphs: (&self.graph, &self.owned, &self.split, &self.split_owned),
            full: self.full,
            taps: self.taps.is_some(),
            slots: self.slots,
            context: self.context,
            device: &self.device,
        };
        Ok(view.explain(&mut self.plans, launch)?.report)
    }

    /// Where kernel compiles report while plans build.
    pub fn building(&mut self, progress: Progress) {
        self.runner.base_mut().building = progress;
    }

    /// Lowers the plans a warm takes up for `visit`.
    pub(super) fn warm_with(
        &mut self,
        rows: usize,
        prefill: bool,
        context: usize,
        visit: &mut Visit<'_>,
    ) -> Result<(), Error> {
        let (sample, picks) =
            crate::probe::sample_at(rows, prefill, self.slots, self.context, context);
        let wants = self.wants_full();
        self.replan_for(&sample, &picks, wants, false, visit)?;
        if !prefill {
            let logits_wants = match self.taps.is_some() {
                true => Wants::roles(&self.graph, self.full, &[Role::Logits, Role::Taps]),
                false => Wants::role(&self.graph, self.full, Role::Logits),
            };
            self.replan_for(&sample, &picks, logits_wants, false, visit)?;
            if self.slots > 1 && rows > 1 && rows <= 8 {
                let (solo, solo_picks) =
                    crate::probe::sample_at(rows, false, 1, self.context, context);
                self.replan_for(&solo, &solo_picks, wants, false, visit)?;
                self.replan_for(&solo, &solo_picks, logits_wants, false, visit)?;
            }
            if self.taps.is_some() && rows > 1 {
                let peek = self.stateful;
                if peek {
                    self.replan_for(&sample, &picks, wants, true, visit)?;
                    self.replan_for(&sample, &picks, logits_wants, true, visit)?;
                    if self.slots > 1 && rows <= 8 {
                        let (solo, solo_picks) =
                            crate::probe::sample_at(rows, false, 1, self.context, context);
                        self.replan_for(&solo, &solo_picks, wants, true, visit)?;
                        self.replan_for(&solo, &solo_picks, logits_wants, true, visit)?;
                    }
                }
                if self.slots > 4 && rows >= 4 && rows.is_multiple_of(4) {
                    let (quad, quad_picks) =
                        crate::probe::sample_at(rows, false, 4, self.context, context);
                    self.replan_for(&quad, &quad_picks, wants, peek, visit)?;
                    self.replan_for(&quad, &quad_picks, logits_wants, peek, visit)?;
                }
            }
        }
        if prefill && sample.len() > 1 {
            let headless = self.fill_wants();
            let pref = self.steps(&sample, &[], headless)? > self.steps(&sample, &picks, wants)?;
            let key = self.head_pref_key(&sample, &picks, headless, wants);
            self.head_pref.insert(key, pref);
            if !pref {
                self.replan_for(&sample, &[], headless, false, visit)?;
            }
        }
        Ok(())
    }

    fn replan_for(
        &mut self,
        sample: &[Row],
        picks: &[u32],
        wants: Wants,
        peek: bool,
        visit: &mut Visit<'_>,
    ) -> Result<(), Error> {
        let (mut sizes, [filled, _]) = launch_of(sample, picks, self.slots, self.context);
        let peek = self.stateful && peek;
        if peek {
            sizes.push((PEEK, 1));
        }
        let upto = &[Context, Segments];
        let graph = crate::ranks::pick_graph(
            (&self.graph, &self.owned, &self.split, &self.split_owned),
            &self.device,
            !peek,
            filled,
            &mut sizes,
        );
        let (plan, _) = self
            .plans
            .wanting(graph, self.full, wants, &sizes, upto, &self.device)?;
        visit(&mut *self.runner, plan)
    }
}

impl<'a> Batch<'a> {
    pub fn new(engine: &'a mut Engine, policy: Box<dyn Policy>) -> Self {
        let free = (0..engine.slots as u32).rev().collect();
        let shared = engine.lanes.as_ref().is_some_and(Lanes::shared)
            || engine.min_pool_pages() < engine.max_pool_pages();
        if let Some(lanes) = &mut engine.lanes {
            lanes.reset();
        }
        let mut batch = Self {
            engine,
            policy,
            waiting: VecDeque::new(),
            paused: VecDeque::new(),
            active: Vec::new(),
            reading: Vec::new(),
            free,
            kept: None,
            reuse_exact: false,
            budget: None,
            closed: false,
        };
        if shared {
            batch.init_kept();
        }
        batch
    }

    /// As `new`, with the answers another batch parked.
    pub fn resumed(engine: &'a mut Engine, policy: Box<dyn Policy>, mut parked: Parked) -> Self {
        if let Some(profile) = parked.profile.take() {
            engine.resume_profile(profile);
        }
        let mut batch = Self::new(engine, policy);
        batch.waiting = std::mem::take(&mut parked.waiting);
        batch.paused = std::mem::take(&mut parked.paused);
        batch
    }

    /// Pauses every answer. Gives them up with the queue.
    pub fn park(mut self) -> Result<Parked, Error> {
        let profile = self.engine.park_profile()?;
        while let Some(seq) = self.active.pop() {
            self.pause(seq);
        }
        Ok(Parked {
            waiting: self.waiting,
            paused: self.paused,
            profile,
        })
    }

    /// Whether waiting answers may start.
    pub fn admitting(&mut self, on: bool) {
        self.closed = !on;
    }

    /// Answers that hold a slot or lost one.
    pub fn running(&self) -> usize {
        self.active.len() + self.paused.len()
    }

    /// Device bytes the engine holds now.
    pub fn bytes(&self) -> u64 {
        self.engine.bytes()
    }

    fn init_kept(&mut self) {
        let (slots, context) = (self.engine.slots, self.engine.context);
        let kept = match &self.engine.lanes {
            Some(lanes) => Kept::paged(slots, context, lanes.pages(), lanes.page),
            None => Kept::new(slots, context),
        };
        self.kept = Some(kept.with_slack(self.engine.ring_slack));
    }

    fn exact_reuse(&self) -> bool {
        self.reuse_exact && self.engine.exact_tail_reusable()
    }

    /// Finished answers keep rows. Set it before any step.
    pub fn reuse(&mut self) {
        self.reuse_exact = true;
        if self.kept.is_none() {
            self.init_kept();
        }
    }

    /// The kept rows' totals. None without `reuse`.
    pub fn totals(&self) -> Option<Totals> {
        self.kept.as_ref().map(Kept::totals)
    }

    /// Queues an answer. An unfit prompt ends at once.
    pub fn submit(&mut self, request: Request, mut sink: Sink) {
        let long = request.tokens.len() > self.engine.context;
        let rows = request.reads.iter().map(|r| r.row);
        let past = rows.clone().any(|r| r as usize >= request.tokens.len());
        let sorted = rows.clone().zip(rows.skip(1)).all(|(a, b)| a < b);
        if request.tokens.is_empty() || long || past || !sorted {
            sink(Event::Done(Reason::Context));
            return;
        }
        if request.max_tokens == 0 && request.reads.is_empty() {
            sink(Event::Done(Reason::Length));
            return;
        }
        self.waiting.push_back((request, sink));
    }

    /// Whether any answer is queued or in flight.
    pub fn busy(&self) -> bool {
        !self.waiting.is_empty() || !self.paused.is_empty() || !self.active.is_empty()
    }

    fn grow_kv_pool(&mut self, min_pages: usize) -> Result<bool, Error> {
        let (max, percent) = (self.engine.max_pool_pages(), self.grow_percent());
        let grow = |k: &Kept| k.grow_target(min_pages, max, percent);
        let Some((cur, target)) = self.kept.as_ref().and_then(grow) else {
            return Ok(false);
        };
        let got = self.engine.resize_kv_pool(target)?;
        if let Some(kept) = &mut self.kept {
            kept.expand(got);
        }
        Ok(got > cur)
    }

    fn maybe_shrink_kv_pool(&mut self) {
        if !self.active.is_empty()
            || !self.paused.is_empty()
            || !self.reading.is_empty()
            || !self.waiting.is_empty()
        {
            return;
        }
        let keep = self.engine.keep_percent();
        let min = self.engine.min_pool_pages();
        if !self.kept.as_ref().is_some_and(|k| k.oversized(min, keep)) {
            return;
        }
        if self.engine.resize_kv_pool(min).is_ok()
            && let Some(kept) = &mut self.kept
        {
            kept.shrink(min);
        }
    }

    /// Slot, kept rows, limit and snapshot restore for next answer.
    fn place(&mut self) -> Option<(ExactAdopt, usize)> {
        let front_len = self.waiting.front()?.0.tokens.len();
        if let Some(need) = self
            .kept
            .as_ref()
            .and_then(|k| k.grow_needed_for_admit(front_len))
        {
            let _ = self.grow_kv_pool(need);
        }
        let exact = self.exact_reuse();
        let request = &self.waiting.front()?.0;
        // A read feeds its first read row at least.
        let fed = request.reads.first().map(|r| r.row as usize);
        let limit = if (self.engine.stateful() && !exact) || request.visual.is_some() {
            0
        } else {
            fed.unwrap_or(request.tokens.len() - 1)
        };
        let adopt = match &mut self.kept {
            Some(kept) if exact => kept.admit_exact_snap(&request.tokens, limit)?,
            Some(kept) => kept
                .admit(&request.tokens, limit)
                .map(|(s, k)| ExactAdopt::plain(s, k))?,
            None => ExactAdopt::plain(self.free.pop()?, 0),
        };
        Some((adopt, limit))
    }

    /// Restores adopted slot state and pages, then seeds PLE history.
    fn adopt(&mut self, ad: &ExactAdopt, tokens: &[u32]) -> Result<usize, Error> {
        if ad.skip == 0 || ad.source_slot != ad.slot {
            self.engine.clear_state_snaps(ad.slot);
        }
        if let Some(id) = ad.restored
            && !self.engine.restore_state(ad.slot, ad.source_slot, id)?
        {
            return Err(Error::RowPlace);
        }
        let skip = self.restore_disk(ad.slot, tokens, ad.skip)?;
        if skip > 0 {
            self.engine.seed_ple(ad.slot, &tokens[..skip]);
        }
        Ok(skip)
    }

    /// Restores extra prefix pages from the KV store past `skip`.
    fn restore_disk(&mut self, slot: u32, tokens: &[u32], skip: usize) -> Result<usize, Error> {
        if self.engine.stateful() {
            return Ok(skip);
        }
        self.engine
            .restore_kv(self.kept.as_mut(), slot, tokens, skip, true)
    }

    /// Resumes paused answers, then admits waiting ones.
    fn admit(&mut self) -> Result<(), Error> {
        while let Some(front) = self.paused.front() {
            let tokens: Vec<u32> = front.pending.iter().copied().collect();
            let has_vis = front.request.visual.is_some();
            if let Some(need) = self
                .kept
                .as_ref()
                .and_then(|k| k.grow_needed_for_admit(tokens.len()))
            {
                let _ = self.grow_kv_pool(need);
            }
            let exact = self.exact_reuse();
            let limit = match (self.engine.stateful() && !exact) || has_vis {
                true => 0,
                false => tokens.len().saturating_sub(1),
            };
            let placed = match &mut self.kept {
                Some(kept) if exact => kept.admit_exact_snap(&tokens, limit),
                Some(kept) => kept
                    .admit(&tokens, limit)
                    .map(|(s, k)| ExactAdopt::plain(s, k)),
                None => self.free.pop().map(|s| ExactAdopt::plain(s, 0)),
            };
            let Some(ad) = placed else {
                return Ok(());
            };
            let skip = self.adopt(&ad, &tokens[..limit])?;
            let mut seq = self.paused.pop_front().expect("a paused answer");
            seq.slot = ad.slot;
            seq.snaps = SnapTrack::adopted(ad.snaps, ad.restored);
            seq.history = tokens[..skip].to_vec();
            seq.pending = tokens[skip..].iter().copied().collect();
            seq.fed = skip;
            self.engine
                .set_slot_visual(ad.slot, seq.request.visual.clone());
            self.active.push(seq);
        }
        if self.closed {
            return Ok(());
        }
        while let Some((ad, limit)) = self.place() {
            let (request, sink) = self.waiting.pop_front().expect("a waiting answer");
            let skip = self.adopt(&ad, &request.tokens[..limit])?;
            PROMPT.add(request.tokens.len() as u64);
            let sampler = Sampler::new(request.sampling);
            let mut seq = Seq {
                slot: ad.slot,
                pending: request.tokens[skip..].iter().copied().collect(),
                history: request.tokens[..skip].to_vec(),
                prompt_len: request.tokens.len(),
                snaps: SnapTrack::adopted(ad.snaps, ad.restored),
                request,
                sink,
                fed: skip,
                made: 0,
                next: Allowed::Any,
                edits: Vec::new(),
                sampler,
            };
            self.engine
                .set_slot_visual(ad.slot, seq.request.visual.clone());
            if skip > 0 {
                (seq.sink)(Event::Kept(skip));
            }
            if !seq.request.reads.is_empty() {
                self.reading.push(seq);
                continue;
            }
            match seq.settle() {
                Some(reason) => {
                    (seq.sink)(Event::Done(reason));
                    self.retire(seq);
                }
                None => {
                    seq.prompt_len = seq.fed + seq.pending.len();
                    self.active.push(seq);
                }
            }
        }
        Ok(())
    }

    /// The most rows one step feeds.
    pub fn budget(&mut self, rows: usize) {
        self.budget = Some(rows);
    }

    /// Ends each answer whose next row lies past the context.
    fn fit(&mut self) {
        let context = self.engine.context;
        let mut i = 0;
        while i < self.active.len() {
            let seq = &self.active[i];
            if seq.fed + seq.pending() <= context {
                i += 1;
                continue;
            }
            (self.active[i].sink)(Event::Done(Reason::Context));
            self.finish(i);
        }
    }

    /// Each pick's answer, and whether that answer keeps the pick.
    fn owners(&self, rows: &[Row], ends: &[u32]) -> Vec<(usize, bool)> {
        let mut out = Vec::with_capacity(ends.len());
        for &end in ends {
            let slot = rows[end as usize].slot;
            let at = self.active.iter().position(|s| s.slot == slot);
            let at = at.expect("an active slot");
            let mine = rows.iter().filter(|r| r.slot == slot).count();
            out.push((at, mine == self.active[at].pending.len()));
        }
        out
    }

    /// Each pick's allowed set, if any kept pick is limited.
    fn allowed(&self, owners: &[(usize, bool)]) -> Option<Vec<Allowed>> {
        let mut out = vec![Allowed::Any; owners.len()];
        let mut limited = false;
        for (k, &(at, keep)) in owners.iter().enumerate() {
            let seq = &self.active[at];
            let hold = seq.made < seq.request.min_tokens && !seq.request.stop.is_empty();
            if keep && (hold || seq.next != Allowed::Any) {
                out[k] = if hold {
                    seq.next.ban(&seq.request.stop, self.engine.words())
                } else {
                    seq.next.clone()
                };
                limited = true;
            }
        }
        limited.then_some(out)
    }

    /// Gives each fed slot the pages its rows need.
    fn page(&mut self, rows: &[Row]) -> Result<(), Error> {
        loop {
            let res = {
                let Some(kept) = &mut self.kept else {
                    return Ok(());
                };
                self.engine.grow_kept(kept, rows)
            };
            match res {
                Ok(()) => return Ok(()),
                Err(Error::Kept(tessera_kv::Error::NoRoom(extra))) => {
                    let cur = self.kept.as_ref().map_or(0, Kept::pool_pages);
                    let max = self.engine.max_pool_pages();
                    if cur >= max {
                        return Err(Error::Kept(tessera_kv::Error::NoRoom(extra)));
                    }
                    let target = (cur * self.grow_percent() / 100).max(cur + extra).min(max);
                    if !self.grow_kv_pool(target)? {
                        return Err(Error::Kept(tessera_kv::Error::NoRoom(extra)));
                    }
                }
                Err(e) => return Err(e),
            }
        }
    }

    fn finish(&mut self, i: usize) {
        let seq = self.active.swap_remove(i);
        self.retire(seq);
    }

    /// Pauses the policy's victim to free shared pages.
    fn preempt(&mut self) -> bool {
        if self.active.len() <= 1 {
            return false;
        }
        let victim = self.policy.victim(&self.active);
        let Some(at) = victim.filter(|at| *at < self.active.len()) else {
            return false;
        };
        let seq = self.active.remove(at);
        self.pause(seq);
        true
    }

    /// Queues an answer to feed again from its first token.
    fn pause(&mut self, mut seq: Seq) {
        let mut all = std::mem::take(&mut seq.history);
        let written = all.len();
        let cut = visual_cut(seq.request.visual.as_ref(), written);
        let kept_tokens = all[..cut].to_vec();
        all.extend(seq.pending.drain(..));
        let snaps = std::mem::take(&mut seq.snaps).into_snaps();
        self.release_slot(seq.slot, kept_tokens, snaps, written);
        seq.pending = all.into();
        seq.fed = 0;
        self.paused.push_front(seq);
    }

    /// Frees an answer's slot, or keeps its rows.
    fn retire(&mut self, mut seq: Seq) {
        let written = seq.history.len();
        let cut = visual_cut(seq.request.visual.as_ref(), written);
        seq.history.truncate(cut);
        self.release_slot(seq.slot, seq.history, seq.snaps.into_snaps(), written);
        self.maybe_shrink_kv_pool();
    }

    /// One step of the policy's rows. False when nothing ran.
    pub fn step(&mut self) -> Result<bool, Error> {
        self.engine.settle()?;
        let ran = self.turn();
        WAITING.set(self.waiting.len() as u64);
        RUNNING.set(self.active.len() as u64);
        if let Some(kept) = &self.kept {
            kept.publish();
        }
        self.engine.settle()?;
        ran
    }

    /// Feeds each admitted read's rows, then sends its scores.
    fn read(&mut self) -> Result<bool, Error> {
        let ran = !self.reading.is_empty();
        let (budget, _) = self.rows();
        while let Some(mut seq) = self.reading.pop() {
            let mut scores = Vec::with_capacity(seq.request.reads.len());
            while seq.pending() > 0 {
                let n = seq.pending().min(budget);
                let rows: Vec<Row> = (0..n).filter_map(|i| seq.row(i)).collect();
                self.page(&rows)?;
                let (mut picks, mut ids) = (Vec::new(), Vec::new());
                for r in &seq.request.reads[scores.len()..] {
                    let at = r.row as usize - seq.fed;
                    if at >= n {
                        break;
                    }
                    picks.push(at as u32);
                    ids.push(r.ids.clone());
                }
                match picks.is_empty() {
                    true => self.engine.fill(&rows)?,
                    false => scores.extend(self.engine.scores(&rows, &picks, &ids)?),
                }
                seq.history.extend(seq.pending.drain(..n));
                seq.fed += n;
            }
            (seq.sink)(Event::Scores(scores));
            (seq.sink)(Event::Done(Reason::Stop));
            self.retire(seq);
        }
        Ok(ran)
    }

    fn turn(&mut self) -> Result<bool, Error> {
        self.admit()?;
        let read = self.read()?;
        self.fit();
        let (budget, mixed) = self.rows();
        let rows = loop {
            let mut rows = self.policy.pick(&self.active, mixed);
            self.split_exact_tail(&mut rows);
            if rows.is_empty() {
                return Ok(read);
            }
            match self.page(&rows) {
                Ok(()) => break rows,
                Err(Error::Kept(tessera_kv::Error::NoRoom(_))) if self.preempt() => continue,
                Err(e) => return Err(e),
            }
        };
        let ends = ends(&rows);
        let owners = self.owners(&rows, &ends);
        let sampling = self.active.iter().any(|s| !s.request.sampling.greedy());
        let edited = owners
            .iter()
            .any(|&(at, keep)| keep && !self.active[at].edits.is_empty());
        // Edits the device head cannot hold go to the host.
        let fits = owners
            .iter()
            .all(|&(at, keep)| !keep || self.engine.edits_fit(self.active[at].edits.len()));
        // Every pick is dropped, so skip the head.
        if owners.iter().all(|&(_, keep)| !keep) {
            if self.engine.has_ple() && owners.len() == 1 && self.active.len() == 1 {
                let seq = &self.active[owners[0].0];
                let fed_now = rows.len();
                let rem = seq.pending().saturating_sub(fed_now);
                if rem > 0 {
                    let take = rem.min(budget);
                    let next_rows: Vec<Row> = (fed_now..fed_now + take)
                        .filter_map(|i| seq.row(i))
                        .collect();
                    if !next_rows.is_empty() {
                        self.engine.hint_next_ple(next_rows);
                    }
                }
            }
            self.engine.fill(&rows)?;
            for &(at, _) in &owners {
                let seq = &mut self.active[at];
                if sampling {
                    // Draws stay in step with launches that pick.
                    seq.sampler.unit();
                }
                let n = rows.iter().filter(|r| r.slot == seq.slot).count();
                seq.advance(n, Target::Ids(&[]), None);
                self.save_seq_snap(at)?;
            }
            return Ok(true);
        }
        let need_lp = owners
            .iter()
            .any(|&(at, keep)| keep && self.active[at].request.logprobs.is_some());
        let mut picked = match (
            sampling || need_lp || (edited && !fits),
            edited,
            self.allowed(&owners),
        ) {
            (true, false, None) if !need_lp && self.engine.can_sample_rows() => {
                let mut params = Vec::with_capacity(owners.len());
                for &(at, _) in &owners {
                    params.push(crate::target::sample_row(&mut self.active[at].sampler));
                }
                Picked::Ids(self.engine.last_sampled(&rows, &params)?)
            }
            (true, _, allowed) => {
                let (mut logits, vocab) = self.engine.last_logits(&rows)?;
                let mut weights = Vec::with_capacity(ends.len());
                let mut units = Vec::with_capacity(ends.len());
                let mut lps = Vec::with_capacity(ends.len());
                for (k, &(at, keep)) in owners.iter().enumerate() {
                    let seq = &mut self.active[at];
                    let row = &mut logits[k * vocab..(k + 1) * vocab];
                    let edits: &[Edit] = if keep { &seq.edits } else { &[] };
                    let mask = allowed.as_ref().map(|a| &a[k]);
                    let w = seq.sampler.weights(row, mask, edits);
                    let u = seq.sampler.unit();
                    let lp = (seq.request.logprobs)
                        .filter(|_| keep)
                        .map(|top_n| TokenLogprob::drawn(&w, u, row, top_n));
                    weights.push(w);
                    units.push(u);
                    lps.push(lp);
                }
                Picked::Drawn(weights, units, lps)
            }
            (false, true, allowed) => {
                let allowed = allowed.unwrap_or_else(|| vec![Allowed::Any; ends.len()]);
                let mut edits: Vec<&[Edit]> = Vec::with_capacity(ends.len());
                for &(at, keep) in &owners {
                    edits.push(if keep { &self.active[at].edits } else { &[] });
                }
                Picked::Ids(self.engine.last_edited(&rows, &allowed, &edits)?)
            }
            (false, false, Some(allowed)) => Picked::Ids(self.engine.last_guided(&rows, &allowed)?),
            (false, false, None) => Picked::Ids(self.engine.last(&rows)?),
        };
        // Each answer takes its rows and its last pick.
        let mut i = 0;
        while i < self.active.len() {
            let slot = self.active[i].slot;
            let n = rows.iter().filter(|r| r.slot == slot).count();
            let mine = ends.iter().position(|e| rows[*e as usize].slot == slot);
            match mine {
                None => i += 1,
                Some(k) => {
                    let at_prefill = self.active[i].fed + n <= self.active[i].prompt_len;
                    let lp = picked.take_lp(k);
                    match self.active[i].advance(n, picked.target(k), lp) {
                        Some(reason) => {
                            (self.active[i].sink)(Event::Done(reason));
                            self.finish(i);
                        }
                        None => {
                            if at_prefill {
                                self.save_seq_snap(i)?;
                            }
                            i += 1;
                        }
                    }
                }
            }
        }
        Ok(true)
    }
}
