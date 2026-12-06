//! Shared SPMD speculative entry macro and re-exports.

use crate::spec_len::{DFlashState, DFlashTiming, DraftAction, SpecLen, TapAccum};
use crate::speculate::{Drafter, SpecStats};
use std::cell::RefCell;
use std::rc::Rc;
use std::time::Instant;
use tessera_engine_comm::{Error as CommError, Transport};
pub(crate) use tessera_engine_hooks::dfly::DflyCopy as D2dCopy;
pub(crate) use tessera_engine_hooks::spec_wire::{
    FNV_SEED, SpecReq, fnv_u32, follow_loop, run_speculate, run_speculate_timed, span, start_req,
};
use tessera_engine_hooks::{Error, Hooks, Request, TapsBuf, TapsIn};
use tessera_graph::DType;
use tessera_lower::Slot;
use tessera_run::{AddNorm, Error as RunError, Run, SliceOp, Sum};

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

    fn sum_bf16(&mut self, from: u64, to: u64, len: usize, wire: DType) -> Result<bool, RunError> {
        self.0.borrow_mut().sum_bf16(from, to, len, wire)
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

    fn gather(&mut self, f: u64, t: u64, p: usize, n: usize, r: usize) -> Result<bool, RunError> {
        self.0.borrow_mut().gather(f, t, p, n, r)
    }

    fn gather_bf16(
        &mut self,
        f: u64,
        t: u64,
        p: usize,
        n: usize,
        r: usize,
    ) -> Result<bool, RunError> {
        self.0.borrow_mut().gather_bf16(f, t, p, n, r)
    }

    fn reduce_scatter(&mut self, op: SliceOp) -> Result<bool, RunError> {
        self.0.borrow_mut().reduce_scatter(op)
    }

    fn gather_rows(&mut self, op: SliceOp) -> Result<bool, RunError> {
        self.0.borrow_mut().gather_rows(op)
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

/// Request context for DFlash skip-drafting and split timing.
pub(crate) struct DFlashCtx {
    block: usize,
    tap_width: usize,
    max_ctx: usize,
    d_ctx: usize,
    drop_before: usize,
    timing: DFlashTiming,
}

impl DFlashCtx {
    pub(crate) fn new(
        target: &dyn Hooks,
        drafter: &Drafter,
        policy: &SpecLen,
        request: &Request,
    ) -> Self {
        let win = drafter.sliding_window();
        Self {
            block: drafter.block(),
            tap_width: drafter.tap_width(),
            max_ctx: target.context(),
            d_ctx: drafter.context(),
            drop_before: win.map_or(0, |w| request.tokens.len().saturating_sub(w)),
            timing: DFlashTiming::new(target.rank(), request.guide.is_some(), policy),
        }
    }

    pub(crate) fn on_chunk(
        &self,
        drafter: &mut Drafter,
        pos: usize,
        prompt: &[u32],
        len: usize,
        taps: TapsBuf,
    ) -> Result<(), Error> {
        let end = pos + len;
        if end > self.drop_before && (prompt.len() - self.drop_before) + self.block <= self.d_ctx {
            let skip = self.drop_before.saturating_sub(pos);
            let (d_end, d_pos) = (end - self.drop_before, pos + skip - self.drop_before);
            let (in_t, w) = (taps.as_in_from(skip, self.tap_width), drafter.draft_wants());
            drafter.run_taps(0, prompt[end], d_end, d_pos, in_t, w)?;
        }
        Ok(())
    }

    pub(crate) fn init(&self, pos: usize, taps: TapsBuf, spec: SpecLen) -> DFlashState {
        let skip = self.drop_before.saturating_sub(pos);
        DFlashState::new(pos + skip - self.drop_before, skip, taps, spec)
    }

    pub(crate) fn draft(
        &self,
        target: &dyn Hooks,
        drafter: &mut Drafter,
        st: &mut DFlashState,
        start: usize,
        anchor: u32,
        remaining: usize,
    ) -> Result<Option<Vec<u32>>, Error> {
        let d_start = start - self.drop_before;
        let fits = start + self.block <= self.max_ctx && d_start + self.block <= self.d_ctx;
        if remaining == 0 {
            if d_start > st.taps.ctx_pos() && fits {
                let _ = flush_dflash_taps(target, drafter, &mut st.taps, anchor, d_start)?;
            } else if !fits {
                st.taps.clear();
            }
            st.last_lp = None;
            st.last_action = DraftAction::Skip;
            return Ok(None);
        }
        let avail = drafter
            .draft_k()
            .min(remaining.saturating_sub(1))
            .min(self.max_ctx.saturating_sub(start + 1));
        if remaining == 1 || !fits || avail == 0 {
            st.last_lp = None;
            st.last_action = DraftAction::Skip;
            st.taps.clear();
            return Ok(None);
        }
        let action = st.cooldown.decide(&st.spec, avail);
        st.last_action = action;
        if action == DraftAction::Skip {
            st.taps.materialize(target.runner(), self.tap_width)?;
            st.last_lp = None;
            return Ok(None);
        }
        let draft_t0 = Instant::now();
        let (out, flushed) = flush_dflash_taps(target, drafter, &mut st.taps, anchor, d_start)?;
        let (drafts, lp) = drafter.read_draft(&out)?;
        if flushed <= self.block {
            let draft_ms = draft_t0.elapsed().as_secs_f64() * 1e3;
            self.timing.observe_draft(&mut st.spec, draft_ms);
        }
        Ok(st.pick_draft(drafts, lp, avail))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn advance(
        &self,
        target: &dyn Hooks,
        drafter: &Drafter,
        st: &mut DFlashState,
        start: usize,
        spec_acc: (usize, usize),
        commit: usize,
        block_taps: TapsBuf,
        stats: &mut SpecStats,
        verify_ms: f64,
    ) -> Result<(), Error> {
        let next_start = start + commit;
        let next_avail = drafter
            .draft_k()
            .min(self.max_ctx.saturating_sub(next_start + 1));
        let next_d = next_start.saturating_sub(self.drop_before);
        let fits = next_start + self.block <= self.max_ctx && next_d + self.block <= self.d_ctx;
        st.advance(
            target.runner(),
            &self.timing,
            self.tap_width,
            spec_acc,
            commit,
            verify_ms,
            next_avail,
            fits,
            block_taps,
            stats,
        )
    }

    pub(crate) fn finish(&self, policy: &mut SpecLen) {
        self.timing.finish(policy);
    }
}

fn flush_dflash_taps(
    target: &dyn Hooks,
    drafter: &mut Drafter,
    taps: &mut TapAccum,
    anchor: u32,
    d_start: usize,
) -> Result<(Vec<Slot>, usize), Error> {
    let (w, tap_width, ctx_pos) = (drafter.draft_wants(), drafter.tap_width(), taps.ctx_pos());
    let n_new = d_start.checked_sub(ctx_pos).ok_or(Error::RowPlace)?;
    if taps.is_live_only() {
        let (live, skip) = taps.take_live().expect("live taps");
        let in_t = live.as_in_from(skip, tap_width);
        let out = drafter.run_taps(0, anchor, d_start, ctx_pos, in_t, w)?;
        taps.finish_flush(d_start);
        return Ok((out, n_new));
    }
    taps.materialize(target.runner(), tap_width)?;
    let buf = taps.pending();
    if buf.len() != n_new * tap_width {
        return Err(Error::Rows);
    }
    let out = drafter.run_taps(0, anchor, d_start, ctx_pos, TapsIn::Host(buf), w)?;
    taps.finish_flush(d_start);
    Ok((out, n_new))
}
