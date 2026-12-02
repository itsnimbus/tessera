//! Hy4-flash built-in 0.85B DFly2 speculative drafter and loop.

use crate::SpecStats;
use crate::spec_len::{CostModel, SpecLen};
use crate::spec_loop::{D2dCopy, SpecReq, run_speculate, spec_entry};
use crate::speculate::DraftCore;
use tessera_engine_comm::Transport;
use tessera_engine_hooks::dfly::{DflyArgs, pack_step, prepare_graph};
use tessera_engine_hooks::{Error, Event, Hooks, Place, TapsBuf, TapsIn, open_rank};
use tessera_graph::{Graph, Role};
use tessera_lower::{Recipe, Settings, Wants, Weight, WeightShare};
use tessera_run::{Run, open};

/// Runs Hy4-flash's 5-layer DFly2 drafter with kept KV.
pub struct DflyDrafter {
    core: DraftCore,
    draft_k: usize,
    mask_token: u32,
    kv_width: usize,
    hidden: usize,
}

impl DflyDrafter {
    /// Opens a single-rank Hy4 DFly2 stepper graph.
    pub fn open(
        graph: Graph,
        context: usize,
        mask_token: u32,
        recipe: &Recipe,
        settings: &Settings,
    ) -> Result<Self, Error> {
        Self::build(graph, context, mask_token, (recipe, settings), None, |p| {
            Ok(open(p, settings)?)
        })
    }

    /// Opens one rank of a TP-sharded Hy4 DFly2 drafter.
    pub fn open_ranked<T: Transport + 'static>(
        graph: Graph,
        context: usize,
        mask_token: u32,
        opts: (&Recipe, &Settings),
        mut place: Place,
        sums: T,
    ) -> Result<Self, Error> {
        place.rank = sums.rank();
        let grid = place.grid.take();
        place.settle(grid.as_deref());
        Self::build(graph, context, mask_token, opts, Some(&place), |p| {
            open_rank(p, opts.1, sums, grid)
        })
    }

    fn build(
        graph: Graph,
        context: usize,
        mask_token: u32,
        (recipe, settings): (&Recipe, &Settings),
        place: Option<&Place>,
        make: impl FnOnce(tessera_lower::Plan) -> Result<Box<dyn Run>, Error>,
    ) -> Result<Self, Error> {
        tessera_run::configure(settings);
        let (graph, dims) = prepare_graph(graph, context, recipe, place)?;
        let wants = Wants::roles(&graph, 0, &[Role::Tokens]);
        let core = DraftCore::open(
            graph, context, 1, wants, recipe, settings, place, "dfly", make,
        )?;
        let (draft_k, kv_width, hidden) = (dims.draft_k, dims.kv_width, dims.hidden);
        Ok(Self {
            core,
            draft_k,
            mask_token,
            kv_width,
            hidden,
        })
    }

    pub fn share(&self, at: u32) -> Option<WeightShare> {
        (!self.core.runner.base().has_extra_weight(at))
            .then(|| self.core.runner.plan().share(at))
            .flatten()
    }

    pub fn weight_count(&self) -> u32 {
        self.core.graph.weights.len() as u32
    }

    pub fn load_weight(&mut self, at: u32, w: &Weight) -> Result<(), Error> {
        Ok(self.core.runner.load_weight(at, w)?)
    }

    pub fn context(&self) -> usize {
        self.core.context
    }

    /// Draft tokens produced per DFly2 launch (`Block - 1`).
    pub fn draft_k(&self) -> usize {
        self.draft_k
    }

    /// Expected target tap width (`kv_width + hidden`).
    pub fn tap_width(&self) -> usize {
        self.kv_width + self.hidden
    }

    #[allow(clippy::too_many_arguments)]
    fn step(
        &mut self,
        slot: u32,
        ctx_start: u32,
        ctx_len: usize,
        taps: TapsIn<'_>,
        anchor_row: usize,
        anchor_pos: u32,
        mrope_delta: i32,
        bonus_tok: u32,
        wants: Wants,
        wait: bool,
    ) -> Result<Vec<u32>, Error> {
        let packed = pack_step(DflyArgs {
            slot,
            slots: self.core.slots,
            context: self.core.context,
            draft_k: self.draft_k,
            mask_token: self.mask_token,
            kv_width: self.kv_width,
            hidden: self.hidden,
            ctx_start,
            ctx_len,
            taps,
            anchor_row,
            anchor_pos,
            mrope_delta,
            bonus_tok,
        })?;
        let d2d: Vec<D2dCopy> = packed
            .copies
            .into_iter()
            .map(|c| D2dCopy {
                input: c.input,
                src: c.src,
                dst_row: c.dst_row,
                rows: c.rows,
                pad_to: c.pad_to,
                width: c.width,
            })
            .collect();
        let outs = self
            .core
            .exec_tap(&packed.feeds, &d2d, &packed.sizes, wants, wait)?;
        outs.iter()
            .map(|&s| Ok(self.core.runner.ids(s)?[0]))
            .collect()
    }
}

/// Built-in Hy4-flash DFly2 speculative decoding over a tapped target.
pub struct DflySpeculate<'a> {
    target: &'a mut dyn Hooks,
    drafter: &'a mut DflyDrafter,
    spec_len: SpecLen,
    prefill_chunk: Option<usize>,
}

impl<'a> DflySpeculate<'a> {
    /// Pairs a tapped Hy4-flash target with its built-in DFly2 drafter.
    pub fn new(target: &'a mut dyn Hooks, drafter: &'a mut DflyDrafter) -> Result<Self, Error> {
        let width = target.tap_width().ok_or(Error::Taps)?;
        if drafter.draft_k() > target.exact_tail_slack() {
            return Err(Error::Stateful);
        }
        if width != drafter.tap_width() {
            return Err(Error::Rows);
        }
        let spec_len = SpecLen::fixed(drafter.draft_k()).with_cost(CostModel::mtp());
        Ok(Self {
            target,
            drafter,
            spec_len,
            prefill_chunk: None,
        })
    }
}

spec_entry!(DflySpeculate<'a>, SpecLen, spec_len => with_spec_len, |s, target, req, spec, emit| run_dfly(target, s.drafter, req, spec, emit));

struct DflyState {
    pending_start: u32,
    pending_len: usize,
    pending_taps: TapsBuf,
    mrope_delta: i32,
    spec: SpecLen,
}

fn run_dfly(
    target: &mut dyn Hooks,
    drafter: &mut DflyDrafter,
    mut req: SpecReq,
    spec: SpecLen,
    emit: &mut dyn FnMut(Event) -> bool,
) -> Result<SpecStats, Error> {
    let max_ctx = target.context().min(drafter.context());
    let visual = req.request.visual.take();
    let p_len = req.request.tokens.len() as u32;
    let mrope_delta = visual
        .as_ref()
        .map_or(0, |v| v.mrope_at(p_len)[0] as i32 - p_len as i32);
    target.set_visual(0, visual);
    let wants = Wants::roles(&drafter.core.graph, 0, &[Role::Tokens]);
    let res = run_speculate(
        target,
        drafter,
        req,
        emit,
        |_, d, pos, prompt, len, taps| {
            if prompt.len() <= max_ctx && len > 0 {
                let p = (pos + len - 1) as u32;
                d.step(
                    0,
                    pos as u32,
                    len,
                    taps.as_in(),
                    len - 1,
                    p,
                    mrope_delta,
                    d.mask_token,
                    Wants::NONE,
                    true,
                )?;
            }
            Ok(())
        },
        |_, _, pos, prompt, _, taps| {
            Ok(DflyState {
                pending_start: pos as u32,
                pending_len: prompt.len() - pos,
                pending_taps: taps,
                mrope_delta,
                spec,
            })
        },
        |_, d, st, start, bonus_tok, rem| {
            let avail = d
                .draft_k()
                .min(st.spec.max_k())
                .min(rem.saturating_sub(1))
                .min(max_ctx.saturating_sub(start + 1));
            if avail == 0 || start + d.draft_k() + 1 > max_ctx {
                return Ok(None);
            }
            let mut ids = d.step(
                0,
                st.pending_start,
                st.pending_len,
                st.pending_taps.as_in(),
                st.pending_len - 1,
                start as u32,
                st.mrope_delta,
                bonus_tok,
                wants,
                true,
            )?;
            ids.truncate(avail);
            Ok(Some(ids))
        },
        |_, _, st, start, _, accepted, _, taps, _| {
            st.pending_start = start as u32;
            st.pending_len = accepted + 1;
            st.pending_taps = taps;
            Ok(())
        },
    );
    target.set_visual(0, None);
    res
}
