//! Shared SPMD speculative decode loop and device tap helpers.

use crate::spec_len::SpecStats;
use std::cell::RefCell;
use std::rc::Rc;
use tessera_engine_comm::{Error as CommError, Reader, Transport, Writer};
use tessera_engine_hooks::guide::{MinTokens, Rules, Stacked, settle, walk};
use tessera_engine_hooks::lanes::{Lanes, decode_patches, encode_patches};
use tessera_engine_hooks::sample::{Sampler, Sampling, Target, accept, take_lp};
use tessera_engine_hooks::{
    Allowed, Error, Event, Guide, Head, Hooks, Reason, Request, Row, TapsBuf, TokenLogprob,
};
use tessera_graph::DType;
use tessera_lower::Slot;
use tessera_run::{AddNorm, Error as RunError, Run, Sum};

/// Wire tag identifying an SPMD speculative request header.
const SPEC_REQ_TAG: u32 = 1;

/// Rounds between cross-rank FNV-1a determinism and stop checks.
const SYNC_EVERY: usize = 64;

pub(crate) use tessera_engine_hooks::dfly::DflyCopy as D2dCopy;

/// Copies `rows` at `dst_row` and pads tail to `pad_to`.
pub(crate) fn fill_d2d(runner: &mut dyn Run, dst: Slot, copy: D2dCopy) -> Result<(), Error> {
    let row_bytes = copy.width * 4;
    runner.copy_from(
        dst,
        copy.dst_row * row_bytes,
        copy.src,
        copy.rows * row_bytes,
    )?;
    let end = copy.dst_row + copy.rows;
    if copy.pad_to > end {
        let base = runner.address(dst).ok_or(RunError::Unaddressed(0))?;
        let tail = end - 1;
        let tail_addr = base + (tail * row_bytes) as u64;
        let mut have = 1usize;
        while tail + have < copy.pad_to {
            let chunk = have.min(copy.pad_to - (tail + have));
            runner.copy_from(dst, (tail + have) * row_bytes, tail_addr, chunk * row_bytes)?;
            have += chunk;
        }
    }
    Ok(())
}

pub(crate) const FNV_SEED: u32 = 2166136261;

pub(crate) fn fnv_u32(h: &mut u32, v: u32) {
    for b in v.to_le_bytes() {
        *h = (*h ^ b as u32).wrapping_mul(16777619);
    }
}

/// Speculative request paired with an optional prefill chunk limit.
pub(crate) struct SpecReq {
    pub request: Request,
    pub chunk: Option<usize>,
}

/// Maps slot zero for a shared paged pool.
pub(crate) fn solo_cap(target: &mut dyn Hooks) -> usize {
    let ctx = target.context();
    match target.lanes_mut() {
        Some(lanes) if lanes.shared() => ctx.min(lanes.map_solo()),
        Some(lanes) => ctx.min(lanes.pages() * lanes.page),
        None => ctx,
    }
}

/// Validates a request and broadcasts its header once to followers.
pub(crate) fn start_req(
    target: &mut dyn Hooks,
    spec_req: &mut SpecReq,
    emit: &mut dyn FnMut(Event) -> bool,
    extra: impl FnOnce(&mut Writer),
) -> Result<bool, Error> {
    spec_req.request.sampling = spec_req.request.sampling.seeded();
    let request = &spec_req.request;
    if (request.guide.is_some() || request.min_tokens > 0) && target.rank().is_some() {
        return Err(Error::Guided);
    }
    let cap = solo_cap(target);
    if request.tokens.is_empty() || request.tokens.len() > cap {
        let _ = emit(Event::Done(Reason::Context));
        return Ok(false);
    }
    if request.max_tokens == 0 {
        let _ = emit(Event::Done(Reason::Length));
        return Ok(false);
    }
    target.set_slot_visual(0, request.visual.clone());
    if target.rank() == Some(0) {
        let patches = target.lanes().map(Lanes::pending).unwrap_or_default();
        let mut w = Writer(Vec::new());
        w.u32(SPEC_REQ_TAG)
            .u32(request.max_tokens as u32)
            .u32(spec_req.chunk.unwrap_or(0) as u32)
            .u32s(&request.tokens)
            .u32s(&request.stop);
        encode_patches(&mut w, &patches);
        request.sampling.encode(&mut w);
        extra(&mut w);
        target.told(&w.0)?;
    }
    Ok(true)
}

type DecodedReq<T> = (SpecReq, Vec<(u32, Vec<u32>)>, T);

fn decode_req<T>(
    bytes: &[u8],
    extra: impl FnOnce(&mut Reader) -> Option<T>,
) -> Option<DecodedReq<T>> {
    let mut r = Reader(bytes);
    if r.u32()? != SPEC_REQ_TAG {
        return None;
    }
    let max_tokens = r.u32()? as usize;
    let chunk = r.u32()? as usize;
    let tokens = r.u32s()?;
    let stop = r.u32s()?;
    let patches = decode_patches(&mut r)?;
    let sampling = Sampling::decode(&mut r)?;
    let policy = extra(&mut r)?;
    let req = SpecReq {
        request: Request {
            tokens,
            max_tokens,
            stop,
            sampling,
            ..Request::default()
        },
        chunk: (chunk > 0).then_some(chunk),
    };
    Some((req, patches, policy))
}

/// Shared follower outer loop receiving SPMD speculative requests.
pub(crate) fn follow_loop<T>(
    target: &mut dyn Hooks,
    mut decode: impl FnMut(&mut Reader) -> Option<T>,
    mut run: impl FnMut(&mut dyn Hooks, SpecReq, T) -> Result<(), Error>,
) -> Result<(), Error> {
    loop {
        let mine = target.take_held().map_or_else(Vec::new, |p| p.to_bytes());
        let Some(told) = target.told(&mine)? else {
            return Ok(());
        };
        let Some((req, patches, policy)) = decode_req(&told, &mut decode) else {
            return Ok(());
        };
        if let Some(lanes) = target.lanes_mut()
            && !patches.is_empty()
        {
            lanes.apply(&patches);
        }
        let res = run(target, req, policy);
        target.clear_slot_visual_local(0);
        res?;
    }
}

macro_rules! spec_entry {
    (
        $ty:ty,
        $policy:ty,
        $field:ident $(=> $setter:ident)?,
        |$this:ident, $target:ident, $req:ident, $p:ident, $emit:ident| $body:expr
    ) => {
        impl<'a> $ty {
            $(
                /// Configures adaptive or truncated draft length selection.
                pub fn $setter(mut self, $field: $policy) -> Self {
                    self.$field = $field;
                    self
                }
            )?

            /// Sets the maximum prompt rows per prefill step.
            pub fn with_prefill_chunk(mut self, rows: usize) -> Self {
                self.prefill_chunk = Some(rows.max(1));
                self
            }

            /// Starts or flushes dynamic profiling on the target engine.
            pub fn settle(&mut self) -> Result<(), tessera_engine_hooks::Error> {
                self.target.settle()
            }

            /// Follows rank 0's speculative requests until dismissed.
            pub fn follow(&mut self) -> Result<(), tessera_engine_hooks::Error> {
                let $this = self;
                $crate::spec_loop::follow_loop(
                    $this.target,
                    <$policy>::decode,
                    |$target, $req, $p| {
                        let $emit: &mut dyn FnMut(tessera_engine_hooks::Event) -> bool =
                            &mut |_| true;
                        $body?;
                        Ok(())
                    },
                )
            }

            /// Greedy speculative decoding matching target output token-for-token.
            pub fn generate(
                &mut self,
                request: tessera_engine_hooks::Request,
                emit: &mut dyn FnMut(tessera_engine_hooks::Event) -> bool,
            ) -> Result<$crate::SpecStats, tessera_engine_hooks::Error> {
                let $this = self;
                let $p = $this.$field.fresh();
                let mut $req = $crate::spec_loop::SpecReq {
                    request,
                    chunk: $this.prefill_chunk,
                };
                $this.target.settle()?;
                if !$crate::spec_loop::start_req($this.target, &mut $req, emit, |w| $p.encode(w))? {
                    $this.target.settle()?;
                    return Ok($crate::SpecStats::default());
                }
                let ($target, $emit) = (&mut *$this.target, emit);
                let stats = $body;
                $target.clear_slot_visual_local(0);
                $target.settle()?;
                stats
            }
        }
    };
}
pub(crate) use spec_entry;

struct LoopState {
    stats: SpecStats,
    sim_emitted: usize,
    stopped: bool,
    hash: u32,
}

/// Appends rows for `tokens` at positions from `start`.
pub(crate) fn span(
    rows: &mut Vec<Row>,
    slot: u32,
    start: usize,
    tokens: impl IntoIterator<Item = u32>,
) {
    for (i, token) in tokens.into_iter().enumerate() {
        rows.push(Row {
            slot,
            token,
            position: (start + i) as u32,
        });
    }
}

/// Shared SPMD greedy speculative decode loop for all drafters.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_speculate<D, S>(
    target: &mut dyn Hooks,
    drafter: &mut D,
    spec_req: SpecReq,
    emit: &mut dyn FnMut(Event) -> bool,
    mut on_chunk: impl FnMut(&mut dyn Hooks, &mut D, usize, &[u32], usize, TapsBuf) -> Result<(), Error>,
    init: impl FnOnce(&mut dyn Hooks, &mut D, usize, &[u32], u32, TapsBuf) -> Result<S, Error>,
    mut draft: impl FnMut(
        &mut dyn Hooks,
        &mut D,
        &mut S,
        usize,
        u32,
        usize,
    ) -> Result<Option<Vec<u32>>, Error>,
    mut advance: impl FnMut(
        &mut dyn Hooks,
        &mut D,
        &mut S,
        usize,
        usize,
        usize,
        &[u32],
        TapsBuf,
        &mut SpecStats,
    ) -> Result<(), Error>,
) -> Result<SpecStats, Error> {
    let ranked = target.rank().is_some();
    let lead = target.rank().is_none_or(|r| r == 0);
    let mut st = LoopState {
        stats: SpecStats::default(),
        sim_emitted: 0,
        stopped: false,
        hash: FNV_SEED,
    };
    let mut request = spec_req.request;
    let mut sampler = Sampler::new(request.sampling);
    let sampling = !request.fast_greedy();
    let mut prompt = std::mem::take(&mut request.tokens);
    let mut guide = request.guide.take();
    if request.min_tokens > 0 && !request.stop.is_empty() {
        let hold: Box<dyn Guide> = Box::new(MinTokens {
            stop: request.stop.clone(),
            left: request.min_tokens,
        });
        guide = Stacked::of(guide.into_iter().chain([hold]).collect());
    }
    let mut guided = guide.map(|guide| Guided {
        forks: guide.fork().is_some(),
        guide,
        queue: Vec::new(),
        next: (Allowed::Any, Vec::new()),
    });
    let done = 'run: {
        if let Some(g) = &mut guided {
            // Tokens forced before the first pick join the prompt.
            if let Some(reason) = g.settle(&request, &mut st, lead, emit) {
                break 'run Some(reason);
            }
            prompt.append(&mut g.queue);
        }
        let cap = target.lanes().map_or(target.context(), |l| {
            target.context().min(l.pages() * l.page)
        });
        if prompt.len() > cap {
            break 'run Some(Reason::Context);
        }
        let n = prompt.len();
        let step = spec_req
            .chunk
            .unwrap_or(tessera_engine_settings::FAST_MAX_ROWS)
            .min(n)
            .max(1);
        let need_taps = request.max_tokens - st.sim_emitted > 1;
        // Guided or sampled last chunks hold one row.
        let end = match guided.is_some() || sampling {
            true => n - 1,
            false => (n - 1) / step * step,
        };
        let mut pos = 0usize;
        while pos < end {
            let len = step.min(end - pos);
            let mut rows = Vec::with_capacity(len);
            span(&mut rows, 0, pos, prompt[pos..pos + len].iter().copied());
            if need_taps {
                let taps = target.step_taps_only(&rows)?;
                on_chunk(target, drafter, pos, &prompt, len, taps)?;
            } else {
                target.fill_local(&rows)?;
            }
            pos += len;
        }
        let mut last_rows = Vec::with_capacity(n - pos);
        span(&mut last_rows, 0, pos, prompt[pos..].iter().copied());
        let (mut anchor, anchor_lp, taps) = if sampling {
            let (mut logits, _, taps) = target.logits_local(&last_rows, &[0], need_taps, false)?;
            let (allowed, edits) = guided
                .as_ref()
                .map_or((None, &[][..]), |g| (Some(&g.next.0), &g.next.1[..]));
            let (id, lp) = sampler.draw_lp(&mut logits, allowed, edits, request.logprobs);
            (id, lp, taps)
        } else {
            let (id, taps) = match &guided {
                Some(g) => target.pick_last(&last_rows, &g.next, need_taps)?,
                None => {
                    let last = [last_rows.len() as u32 - 1];
                    let (ids, taps) = target.launch_local(
                        &last_rows,
                        &last,
                        Head::Full(None),
                        need_taps,
                        false,
                    )?;
                    (ids[0], taps)
                }
            };
            (id, None, taps)
        };
        fnv_u32(&mut st.hash, anchor);
        if let Some(reason) = take_one(
            &mut guided,
            &request,
            &mut st,
            (anchor, anchor_lp),
            lead,
            emit,
        ) {
            break 'run Some(reason);
        }
        if !ranked && st.stopped {
            return Ok(st.stats);
        }
        let taps = taps.expect("taps when more tokens follow");
        let mut state = init(target, drafter, pos, &prompt, anchor, taps)?;
        let mut start = n;
        let mut round = 0usize;
        while st.sim_emitted < request.max_tokens {
            let fixed = guided.as_ref().map_or(0, |g| g.queue.len());
            if start + fixed >= target.context() {
                break 'run Some(Reason::Context);
            }
            let remaining = request.max_tokens - st.sim_emitted;
            let speculate = guided
                .as_ref()
                .is_none_or(|g| g.forks && target.on_device(&g.next));
            let drafts = match speculate {
                true => draft(target, drafter, &mut state, start, anchor, remaining)?,
                false => None,
            };
            let (drafted, block, rules) = match &guided {
                Some(g) => g.block(&*target, drafts),
                None => (drafts.is_some(), drafts.unwrap_or_default(), Vec::new()),
            };
            let mut verify = Vec::with_capacity(block.len() + 1);
            span(
                &mut verify,
                0,
                start,
                [anchor].into_iter().chain(block.iter().copied()),
            );
            // A drafted round also reads taps.
            let (accepted, bonus, posterior, block_taps, mut step_lps) = if sampling {
                match &guided {
                    Some(g) if !drafted => {
                        let last = [verify.len() as u32 - 1];
                        let (mut logits, _, _) =
                            target.logits_local(&verify, &last, false, false)?;
                        let (id, lp) = sampler.draw_lp(
                            &mut logits,
                            Some(&g.next.0),
                            &g.next.1,
                            request.logprobs,
                        );
                        let post = block.iter().copied().chain([id]).collect();
                        (block.len(), id, post, None, vec![lp])
                    }
                    _ => {
                        let all: Vec<u32> = (0..verify.len() as u32).collect();
                        let (mut logits, vocab, taps) =
                            target.logits_local(&verify, &all, drafted, drafted)?;
                        let (acc, bonus, lps) = sampler.verify_lps(
                            &block,
                            &mut logits,
                            vocab,
                            &rules,
                            fixed,
                            request.logprobs,
                        );
                        let post = block[..acc].iter().copied().chain([bonus]).collect();
                        (acc, bonus, post, taps, lps)
                    }
                }
            } else {
                let (mut post, taps) = match &guided {
                    Some(g) if !drafted => {
                        let (id, _) = target.pick_last(&verify, &g.next, false)?;
                        (block.iter().copied().chain([id]).collect(), None)
                    }
                    _ => {
                        let all: Vec<u32> = (0..verify.len() as u32).collect();
                        let head = target.head_of(&rules)?;
                        target.launch_local(&verify, &all, head, drafted, drafted)?
                    }
                };
                post[..fixed].copy_from_slice(&block[..fixed]);
                let (acc, bonus) = accept(&block, Target::Ids(&post));
                (acc, bonus, post, taps, Vec::new())
            };
            if drafted {
                target.commit(accepted + 1)?;
            }
            if drafted && lead && !st.stopped {
                st.stats.steps += 1;
                st.stats.drafted += block.len() - fixed;
                st.stats.accepted += accepted - fixed;
            }
            fnv_u32(&mut st.hash, start as u32);
            fnv_u32(&mut st.hash, block.len() as u32);
            for &d in &block {
                fnv_u32(&mut st.hash, d);
            }
            fnv_u32(&mut st.hash, accepted as u32);
            fnv_u32(&mut st.hash, bonus);
            if let Some(g) = &mut guided {
                g.queue.clear();
            }
            let mut ended = None;
            for (idx, id) in block[fixed..accepted]
                .iter()
                .copied()
                .chain([bonus])
                .enumerate()
            {
                let lp = step_lps.get_mut(idx).and_then(Option::take);
                ended = take_one(&mut guided, &request, &mut st, (id, lp), lead, emit);
                if ended.is_some() {
                    break;
                }
            }
            fnv_u32(&mut st.hash, st.sim_emitted as u32);
            round += 1;
            if ended.is_some() {
                break 'run ended;
            }
            if !ranked && st.stopped {
                return Ok(st.stats);
            }
            if ranked && round.is_multiple_of(SYNC_EVERY) && target.sync(st.stopped, st.hash)? {
                return Ok(st.stats);
            }
            if let Some(block_taps) = block_taps {
                let mut discard = SpecStats::default();
                let stat_ref = if lead && !st.stopped {
                    &mut st.stats
                } else {
                    &mut discard
                };
                advance(
                    target,
                    drafter,
                    &mut state,
                    start,
                    block.len(),
                    accepted,
                    &posterior,
                    block_taps,
                    stat_ref,
                )?;
            }
            start += 1 + accepted;
            anchor = bonus;
        }
        None
    };
    if lead && !st.stopped {
        let _ = emit(Event::Done(done.unwrap_or(Reason::Length)));
    }
    target.sync(st.stopped, st.hash)?;
    Ok(st.stats)
}

/// A guided answer between verify rounds.
struct Guided {
    guide: Box<dyn Guide>,
    /// Whether the guide forks, so drafts can be walked.
    forks: bool,
    /// Taken tokens to feed after the anchor.
    queue: Vec<u32>,
    /// The rules of the pick after the queue.
    next: Rules,
}

impl Guided {
    /// Queues forced tokens and reads the next rules.
    fn settle(
        &mut self,
        request: &Request,
        st: &mut LoopState,
        lead: bool,
        emit: &mut dyn FnMut(Event) -> bool,
    ) -> Option<Reason> {
        let queue = &mut self.queue;
        let out = settle(&mut *self.guide, |id| {
            let lp = request.logprobs.map(|n| TokenLogprob::forced(id, n));
            let reason = take_lp(
                request,
                &mut st.sim_emitted,
                (&mut st.stats.emitted, &mut st.stopped),
                id,
                lp,
                lead,
                emit,
            );
            if reason.is_none() {
                queue.push(id);
            }
            reason
        });
        match out {
            Ok(next) => {
                self.next = next;
                None
            }
            Err(reason) => Some(reason),
        }
    }

    /// Whether the round drafts, its block, and each row's rules.
    fn block(&self, target: &dyn Hooks, drafts: Option<Vec<u32>>) -> (bool, Vec<u32>, Vec<Rules>) {
        let fixed = self.queue.len();
        // A queue replaces the drafts when it fits in them.
        if fixed > 0 {
            let fits = drafts.is_some_and(|d| fixed <= d.len());
            let mut rules = vec![(Allowed::Any, Vec::new()); fixed];
            rules.push(self.next.clone());
            return (fits, self.queue.clone(), rules);
        }
        let Some(mut drafts) = drafts else {
            return (false, Vec::new(), vec![self.next.clone()]);
        };
        let rules = walk(&*self.guide, self.next.clone(), &drafts, |r| {
            target.on_device(r)
        });
        drafts.truncate(rules.len() - 1);
        (true, drafts, rules)
    }
}

/// Takes answer token `id`, and moves the guide past it.
fn take_one(
    guided: &mut Option<Guided>,
    request: &Request,
    st: &mut LoopState,
    (id, lp): (u32, Option<TokenLogprob>),
    lead: bool,
    emit: &mut dyn FnMut(Event) -> bool,
) -> Option<Reason> {
    let Some(g) = guided else {
        return take_lp(
            request,
            &mut st.sim_emitted,
            (&mut st.stats.emitted, &mut st.stopped),
            id,
            lp,
            lead,
            emit,
        );
    };
    if g.guide.accept(id).is_err() {
        return Some(Reason::Guide);
    }
    take_lp(
        request,
        &mut st.sim_emitted,
        (&mut st.stats.emitted, &mut st.stopped),
        id,
        lp,
        lead,
        emit,
    )
    .or_else(|| g.settle(request, st, lead, emit))
}

/// One transport shared by target and drafter in alternation.
pub(crate) struct SharedTransport(pub(crate) Rc<RefCell<Box<dyn Transport>>>);

impl Transport for SharedTransport {
    fn rank(&self) -> u32 {
        self.0.borrow().rank()
    }

    fn ranks(&self) -> u32 {
        self.0.borrow().ranks()
    }

    fn exchange(&mut self, mine: &[u8]) -> Result<Vec<Vec<u8>>, CommError> {
        self.0.borrow_mut().exchange(mine)
    }
}

/// One persistent sum grid shared by target and drafter.
pub(crate) struct SharedSum(pub(crate) Rc<RefCell<Box<dyn Sum>>>);

impl Sum for SharedSum {
    fn sum(&mut self, from: u64, to: u64, len: usize, wire: DType) -> Result<(), RunError> {
        self.0.borrow_mut().sum(from, to, len, wire)
    }

    fn sum_add_norm(&mut self, args: AddNorm) -> Result<bool, RunError> {
        self.0.borrow_mut().sum_add_norm(args)
    }

    fn wire(&self) -> DType {
        self.0.borrow().wire()
    }

    fn carries(&self, wire: DType) -> bool {
        self.0.borrow().carries(wire)
    }

    fn shares_bus(&self) -> bool {
        self.0.borrow().shares_bus()
    }

    fn gather(
        &mut self,
        from: u64,
        to: u64,
        part: usize,
        total: usize,
        rows: usize,
    ) -> Result<bool, RunError> {
        self.0.borrow_mut().gather(from, to, part, total, rows)
    }

    fn reduce_scatter(
        &mut self,
        from: u64,
        to: u64,
        start: usize,
        len: usize,
        total: usize,
        wire: DType,
    ) -> Result<bool, RunError> {
        self.0
            .borrow_mut()
            .reduce_scatter(from, to, start, len, total, wire)
    }

    fn gather_rows(
        &mut self,
        from: u64,
        to: u64,
        start: usize,
        part: usize,
        total: usize,
        wire: DType,
    ) -> Result<bool, RunError> {
        self.0
            .borrow_mut()
            .gather_rows(from, to, start, part, total, wire)
    }

    fn capturable(&self) -> bool {
        self.0.borrow().capturable()
    }

    fn pause(&mut self) -> Result<(), RunError> {
        self.0.borrow_mut().pause()
    }

    fn check(&mut self) -> Result<(), RunError> {
        self.0.borrow_mut().check()
    }

    fn timing(&mut self, on: bool) {
        self.0.borrow_mut().timing(on);
    }

    fn spent(&mut self) -> Result<Option<[f64; 2]>, RunError> {
        self.0.borrow_mut().spent()
    }
}
