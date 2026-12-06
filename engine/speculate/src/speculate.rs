//! DFlash speculative decoding: cached drafter and verify loop.

pub use crate::spec_len::SpecStats;
use crate::spec_len::{CostModel, SpecLen};
pub(crate) use crate::spec_loop::SharedSum;
use crate::spec_loop::{D2dCopy, SharedTransport, SpecReq, fill_d2d, run_speculate, spec_entry};
use std::cell::RefCell;
use std::rc::Rc;
use tessera_engine_comm::Transport;
use tessera_engine_hooks::{
    Error, Event, Hooks, Lanes, Place, TapsIn, context_bucket, open_rank, resolve_engine,
    stored_device,
};
use tessera_graph::DimName::{Context, Embedding, Picks, Rows, Segments, Seqs};
use tessera_graph::{Graph, Role};
use tessera_interp::Tensor;
use tessera_lower::{Cache, Device, Recipe, Settings, Slot, Wants, Weight};
use tessera_run::{Error as RunError, Run, Sum, open};

/// Greedy walk returning tokens and softmax log-probs.
fn walk_lattice(cands: &[u32], scores: &[f32], n: usize, k: usize) -> (Vec<u32>, Vec<f32>) {
    let mut out = Vec::with_capacity(n);
    let mut lp = Vec::with_capacity(n);
    let mut pred = 0usize;
    for slot in 0..n {
        let base = (slot * k + pred) * k;
        let mut best = 0usize;
        let mut val = f32::NEG_INFINITY;
        for c in 0..k {
            let v = scores[base + c];
            if v > val {
                val = v;
                best = c;
            }
        }
        let mut sum = 0.0f32;
        if val.is_finite() {
            for c in 0..k {
                sum += (scores[base + c] - val).exp();
            }
        }
        lp.push(if sum > 0.0 { -sum.ln() } else { f32::NAN });
        out.push(cands[slot * k + best]);
        pred = best;
    }
    (out, lp)
}

/// Shared runner, plan cache and profile state for drafters.
pub(crate) struct DraftCore {
    pub graph: Graph,
    pub runner: Box<dyn Run>,
    pub device: Device,
    pub plans: Cache,
    pub context: usize,
    pub slots: usize,
    pub lanes: Option<Lanes>,
    pub min_pool_pages: usize,
    pub max_pool_pages: usize,
    pub first_rows: u64,
    pub init_wants: Wants,
    pub profile: Option<u64>,
    pub launches: u64,
    pub label: &'static str,
    pub disk: Option<tessera_kv::DiskKv>,
}

impl DraftCore {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open(
        graph: Graph,
        context: usize,
        first_rows: u64,
        wants: Wants,
        recipe: &Recipe,
        settings: &Settings,
        place: Option<&Place>,
        label: &'static str,
        run: impl FnOnce(tessera_lower::Plan) -> Result<Box<dyn Run>, Error>,
    ) -> Result<Self, Error> {
        let slots = graph
            .dims
            .iter()
            .find(|d| d.name == Seqs)
            .map_or(1, |d| d.size.max() as usize);
        let mut device = Device::guess(settings).with(recipe);
        if let Some(place) = place {
            device = place.device(device);
        }
        let (alloc_rows, min_pool_pages, max_pool_pages) =
            tessera_engine_hooks::lanes::dynamic_kv_bounds(recipe, slots, context, &device);
        let device = match alloc_rows {
            Some(rows) => device.with_kept_alloc(Some(rows)),
            None => device,
        };
        let mut plans = Cache::default();
        let mut first = vec![
            (Seqs, slots as u64),
            (Rows, first_rows),
            (Context, first_rows),
            (Segments, 1),
        ];
        if graph.dims.iter().any(|d| d.name == Picks) {
            first.push((Picks, 1));
        }
        let mut probe = first.clone();
        for (d, n) in &mut probe {
            if *d == Context {
                *n = context_bucket(first_rows as usize, context);
            }
        }
        let device = resolve_engine(&device, &graph, 0, &probe)?;
        let (plan, _) = plans.wanting(&graph, 0, wants, &first, &[Context, Segments], &device)?;
        let lanes = plan.table.zip(recipe.kept.page());
        let pool = plan.pool_pages;
        let lanes = lanes.map(|(table, page)| {
            let pages = if pool > 0 { pool } else { table.len };
            Lanes::new(page, table.len, slots, pages)
        });
        let mut runner = run(plan.clone())?;
        let device = stored_device(runner.as_mut(), recipe, settings, place, true)?
            .with_kept_alloc(alloc_rows);
        let device = resolve_engine(&device, &graph, 0, &probe)?;
        Ok(Self {
            graph,
            runner,
            device,
            plans,
            context,
            slots,
            lanes,
            min_pool_pages,
            max_pool_pages,
            first_rows,
            init_wants: wants,
            profile: settings.profile,
            launches: 0,
            label,
            disk: None,
        })
    }

    /// Resizes drafter physical paged KV pool, preserving live pages.
    pub(crate) fn resize_kv_pool(&mut self, target_pages: usize) -> Result<usize, Error> {
        let Some(lanes) = &self.lanes else {
            return Ok(0);
        };
        let cur = lanes.pages();
        let page = lanes.page;
        let new_pages = target_pages.clamp(self.min_pool_pages, self.max_pool_pages);
        if new_pages == cur {
            return Ok(cur);
        }
        let new_rows = new_pages * page;
        let old_device = self.device.clone();
        self.device = self.device.clone().with_kept_alloc(Some(new_rows));
        self.plans.clear();
        let mut first = vec![
            (Seqs, self.slots as u64),
            (Rows, self.first_rows),
            (Context, self.first_rows),
            (Segments, 1),
        ];
        if self.graph.dims.iter().any(|d| d.name == Picks) {
            first.push((Picks, 1));
        }
        let res = self
            .plans
            .wanting(
                &self.graph,
                0,
                self.init_wants,
                &first,
                &[Context, Segments],
                &self.device,
            )
            .map(|(p, _)| p.clone())
            .map_err(Error::from)
            .and_then(|plan| {
                self.runner.replan(&plan)?;
                Ok(())
            });
        if let Err(e) = res {
            self.device = old_device;
            self.plans.clear();
            return Err(e);
        }
        if let Some(lanes) = &mut self.lanes {
            lanes.set_pool(new_pages);
        }
        Ok(new_pages)
    }

    pub(crate) fn exec_tap(
        &mut self,
        feeds: &[Option<Tensor>],
        d2d: &[D2dCopy],
        sizes: &[(tessera_graph::DimName, u64)],
        wants: Wants,
        wait: bool,
    ) -> Result<Vec<Slot>, Error> {
        if self.slots == 1
            && let Some(lanes) = &self.lanes
            && lanes.pages() < self.max_pool_pages
            && let Some(&(_, ctx)) = sizes.iter().find(|(n, _)| *n == Context)
        {
            let need = (ctx as usize).div_ceil(lanes.page);
            if need > lanes.pages() {
                let target = (lanes.pages() * 2).max(need).min(self.max_pool_pages);
                self.resize_kv_pool(target)?;
            }
        }
        let (plan, bound) = self.plans.wanting(
            &self.graph,
            0,
            wants,
            sizes,
            &[Context, Segments],
            &self.device,
        )?;
        let outputs = plan.outputs.iter().map(|o| o.slot).collect();
        let inputs = plan.inputs.clone();
        let table = plan.table;
        self.runner.replan(plan)?;
        if let (Some(table), Some(lanes)) = (table, self.lanes.as_mut()) {
            for (offset, bytes) in lanes.take_dirty() {
                self.runner.held_mut().upload_at(table, offset, &bytes)?;
            }
        }
        self.runner.bind_all(&bound);
        if feeds.len() != inputs.len() {
            return Err(RunError::InputCount.into());
        }
        // Host writes run before queued D2D copies.
        for (at, (slot, feed)) in inputs.iter().copied().zip(feeds).enumerate() {
            match feed {
                Some(tensor) => {
                    if tensor.len() != slot.len || tensor.dtype() != slot.form.dtype() {
                        return Err(RunError::InputShape(at).into());
                    }
                    self.runner.write(slot, tensor.view())?;
                }
                None if d2d.iter().any(|c| c.input == at) => {}
                None => return Err(RunError::InputShape(at).into()),
            }
        }
        for &copy in d2d {
            let slot = *inputs
                .get(copy.input)
                .ok_or(RunError::InputShape(copy.input))?;
            let plain4 = slot.form.block() == 1 && slot.form.bytes(1) == 4;
            let need = copy.pad_to.max(copy.dst_row + copy.rows) * copy.width;
            if !plain4 || need > slot.len {
                return Err(RunError::InputShape(copy.input).into());
            }
            fill_d2d(&mut *self.runner, slot, copy)?;
        }
        let range = 0..self.runner.plan().steps.len();
        if wait {
            self.runner.submit(range)?;
        } else {
            self.runner.queue(range)?;
        }
        self.launches += 1;
        if let Some(every) = self.profile
            && every > 0
            && self.launches.is_multiple_of(every)
            && let Some(p) = self.runner.take_profile()
            && self.runner.plan().rank == 0
        {
            eprintln!(
                "{} profile of {every} launches:\n{}",
                self.label,
                p.report(every)
            );
        }
        Ok(outputs)
    }
}

macro_rules! draft_methods {
    ($ty:ty) => {
        impl $ty {
            /// This rank's slice of `at`, if split.
            pub fn share(&self, at: u32) -> Option<tessera_lower::WeightShare> {
                if self.core.runner.base().has_extra_weight(at) {
                    return None;
                }
                self.core.runner.plan().share(at)
            }

            /// Number of weights in the drafter graph.
            pub fn weight_count(&self) -> u32 {
                self.core.graph.weights.len() as u32
            }

            /// Whether the active plan launches kernel `name`.
            pub fn has_kernel(&self, name: &str) -> bool {
                self.core
                    .runner
                    .plan()
                    .steps
                    .iter()
                    .any(|s| s.kernel.name() == name)
            }

            /// Uploads the drafter's weights, in graph order.
            pub fn load(&mut self, weights: &[Weight]) -> Result<(), Error> {
                for (at, w) in weights.iter().enumerate() {
                    self.load_weight(at as u32, w)?;
                }
                Ok(())
            }

            /// Uploads weight `at` of the drafter graph.
            pub fn load_weight(&mut self, at: u32, w: &Weight) -> Result<(), Error> {
                Ok(self.core.runner.load_weight(at, w)?)
            }

            pub fn context(&self) -> usize {
                self.core.context
            }

            pub fn slots(&self) -> usize {
                self.core.slots
            }
        }
    };
}
pub(crate) use draft_methods;

/// Runs a DFlash drafter graph with kept context KV.
pub struct Drafter {
    core: DraftCore,
    block: usize,
    draft_k: usize,
    tap_width: usize,
    mask_token: u32,
    causal: bool,
    selector_k: Option<usize>,
    has_conf: bool,
    sliding_window: Option<usize>,
    tap_rows: u64,
    max_tap_end: usize,
}

draft_methods!(Drafter);

fn draft_outputs(graph: &Graph, block: usize) -> (usize, Option<usize>, bool) {
    let Some(entry) = graph.entries.first() else {
        return (block.saturating_sub(1), None, false);
    };
    let len_of = |node: tessera_graph::NodeId| {
        graph.nodes[node.0 as usize]
            .ty
            .shape
            .0
            .first()
            .and_then(|d| d.value(&graph.dims, &|name| (name == Picks).then_some(1)))
            .map(|v| v as usize)
    };
    if let Some(out) = entry.outputs.iter().find(|o| o.role == Role::Candidates) {
        let n = block.saturating_sub(1);
        let k = len_of(out.node).and_then(|t| (n > 0 && t.is_multiple_of(n)).then_some(t / n));
        return (n, k, false);
    }
    let n = entry
        .outputs
        .iter()
        .find(|o| o.role == Role::Tokens)
        .and_then(|o| len_of(o.node))
        .unwrap_or_else(|| block.saturating_sub(1));
    let has_conf = entry.outputs.iter().any(|o| o.role == Role::Taps);
    (n, None, has_conf)
}

/// Drafted token ids and optional selector log-probabilities for one slot.
pub(crate) type DraftOut = (Vec<u32>, Option<Vec<f32>>);

/// One slot's inputs to a batched DFlash draft launch.
pub(crate) struct TapJob<'a> {
    pub(crate) slot: u32,
    pub(crate) anchor: u32,
    pub(crate) start: usize,
    pub(crate) ctx_pos: usize,
    pub(crate) taps: TapsIn<'a>,
}

impl Drafter {
    /// Splits one transport into `N` alternating handles.
    pub fn share_transports<const N: usize>(
        transport: Box<dyn Transport>,
    ) -> [Box<dyn Transport>; N] {
        let shared = Rc::new(RefCell::new(transport));
        std::array::from_fn(|_| Box::new(SharedTransport(shared.clone())) as Box<dyn Transport>)
    }

    /// Splits one transport into two alternating handles.
    pub fn share_transport(transport: Box<dyn Transport>) -> [Box<dyn Transport>; 2] {
        Self::share_transports(transport)
    }

    /// Splits one persistent sum grid into `N` alternating handles.
    pub fn share_sums<const N: usize>(grid: Box<dyn Sum>) -> [Box<dyn Sum>; N] {
        let shared = Rc::new(RefCell::new(grid));
        std::array::from_fn(|_| Box::new(SharedSum(shared.clone())) as Box<dyn Sum>)
    }

    /// Splits one persistent sum grid into two alternating handles.
    pub fn share_sum(grid: Box<dyn Sum>) -> [Box<dyn Sum>; 2] {
        Self::share_sums(grid)
    }

    /// Opens a compiled runner for a DFlash stepper graph.
    pub fn open(
        graph: Graph,
        context: usize,
        block: usize,
        mask_token: u32,
        recipe: &Recipe,
        settings: &Settings,
    ) -> Result<Self, Error> {
        let run = |plan| Ok(open(plan, settings)?);
        Self::placed(
            graph, context, block, mask_token, recipe, settings, None, run,
        )
    }

    /// Opens one rank of a TP-sharded DFlash drafter.
    #[allow(clippy::too_many_arguments)]
    pub fn open_ranked<T: Transport + 'static>(
        graph: Graph,
        context: usize,
        block: usize,
        mask_token: u32,
        (recipe, settings): (&Recipe, &Settings),
        mut place: Place,
        sums: T,
        grid: Option<Box<dyn Sum>>,
    ) -> Result<Self, Error> {
        place.rank = sums.rank();
        place.settle(grid.as_deref(), &recipe.pins);
        let run = |plan| open_rank(plan, settings, sums, grid);
        Self::placed(
            graph,
            context,
            block,
            mask_token,
            recipe,
            settings,
            Some(&place),
            run,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn placed(
        graph: Graph,
        context: usize,
        block: usize,
        mask_token: u32,
        recipe: &Recipe,
        settings: &Settings,
        place: Option<&Place>,
        run: impl FnOnce(tessera_lower::Plan) -> Result<Box<dyn Run>, Error>,
    ) -> Result<Self, Error> {
        if block == 0 || block > context {
            return Err(Error::Rows);
        }
        tessera_run::configure(settings);
        let graph = match place {
            Some(place) => {
                let sharded = tessera_models::dflash_shard::shard(
                    &graph,
                    &place.parts,
                    &recipe.pins.shares(&graph),
                )?;
                place.log_whole(&graph, "drafter ", &sharded.whole);
                place.resolve(sharded.graph, &recipe.sums)
            }
            None => graph,
        };
        let tap_width = graph
            .dims
            .iter()
            .find(|d| d.name == Embedding)
            .map(|d| d.size.max() as usize)
            .ok_or(Error::Taps)?;
        let (draft_k, selector_k, has_conf) = draft_outputs(&graph, block);
        if draft_k == 0 {
            return Err(Error::Rows);
        }
        let sliding_window = graph.nodes.iter().find_map(|n| {
            let tessera_graph::Op::Attend(a) = &n.op else {
                return None;
            };
            let tessera_graph::Mask::Back(w) = a.mask else {
                return None;
            };
            Some(w as usize + 1)
        });
        let wants = if selector_k.is_some() {
            Wants::roles(&graph, 0, &[Role::Candidates, Role::Taps])
        } else if has_conf {
            Wants::roles(&graph, 0, &[Role::Tokens, Role::Taps])
        } else {
            Wants::role(&graph, 0, Role::Tokens)
        };
        let core = DraftCore::open(
            graph,
            context,
            block as u64,
            wants,
            recipe,
            settings,
            place,
            "drafter",
            run,
        )?;
        Ok(Self {
            core,
            block,
            draft_k,
            tap_width,
            mask_token,
            causal: false,
            selector_k,
            has_conf,
            sliding_window,
            tap_rows: 0,
            max_tap_end: 0,
        })
    }

    /// Sets whether draft block queries attend causally within the block.
    pub fn set_causal(&mut self, causal: bool) {
        self.causal = causal;
    }

    pub fn block(&self) -> usize {
        self.block
    }

    /// Draft tokens predicted per block (`block` or `block - 1`).
    pub fn draft_k(&self) -> usize {
        self.draft_k
    }

    pub fn tap_width(&self) -> usize {
        self.tap_width
    }

    /// Sliding attention window in tokens, if configured.
    pub fn sliding_window(&self) -> Option<usize> {
        self.sliding_window
    }

    /// Number of drafter launches executed so far.
    pub fn launches(&self) -> u64 {
        self.core.launches
    }

    /// Total ingested tap rows and peak drafter context end position.
    pub fn tap_stats(&self) -> (u64, usize) {
        (self.tap_rows, self.max_tap_end)
    }

    fn tap_bucket(block: usize, total_new: usize, max_rows: usize) -> usize {
        if total_new <= block {
            block
        } else {
            total_new.next_power_of_two().min(max_rows)
        }
    }

    /// Warms drafter plans across solo and batched row buckets.
    pub fn warm(&mut self, max_prefill: usize) -> Result<(), Error> {
        let wants = self.draft_wants();
        let max_rows = self.core.context.max(self.core.slots * self.block);
        let block = self.block;
        // Warm largest bucket first to allocate scratch once.
        let buckets_desc = |hi: usize| -> Vec<usize> {
            let cap = Self::tap_bucket(block, hi, max_rows);
            let mut rows = vec![block];
            let mut r = block.saturating_add(1).next_power_of_two();
            while r < cap {
                rows.push(r);
                r = r.saturating_mul(2);
            }
            if rows.last() != Some(&cap) {
                rows.push(cap);
            }
            rows.reverse();
            rows
        };
        let mut replan = |filled: usize, jobs: usize, end: usize| -> Result<(), Error> {
            let sizes = [
                (Seqs, self.core.slots as u64),
                (Rows, filled as u64),
                (Context, context_bucket(end, self.core.context)),
                (Segments, jobs as u64),
                (Picks, jobs as u64),
            ];
            let (plan, _) = self.core.plans.wanting(
                &self.core.graph,
                0,
                wants,
                &sizes,
                &[Context, Segments],
                &self.core.device,
            )?;
            self.core.runner.replan(plan)?;
            Ok(())
        };
        let top = max_prefill.clamp(block, max_rows);
        for filled in buckets_desc(top) {
            replan(filled, 1, filled.saturating_add(block))?;
        }
        for jobs in 2..=self.core.slots {
            for filled in buckets_desc(jobs * block) {
                replan(filled, jobs, block * 2)?;
            }
        }
        Ok(())
    }

    /// Total compiled drafter plans cached so far.
    #[cfg(test)]
    pub(crate) fn cached_plans(&self) -> usize {
        self.core.plans.len()
    }

    pub(crate) fn draft_wants(&self) -> Wants {
        if self.selector_k.is_some() {
            Wants::roles(&self.core.graph, 0, &[Role::Candidates, Role::Taps])
        } else if self.has_conf {
            Wants::roles(&self.core.graph, 0, &[Role::Tokens, Role::Taps])
        } else {
            Wants::role(&self.core.graph, 0, Role::Tokens)
        }
    }

    pub(crate) fn read_draft(&mut self, outputs: &[Slot]) -> Result<DraftOut, Error> {
        Ok(self.read_draft_batch(outputs, 1)?.pop().expect("one draft"))
    }

    pub(crate) fn read_draft_batch(
        &mut self,
        outputs: &[Slot],
        count: usize,
    ) -> Result<Vec<DraftOut>, Error> {
        let n = self.draft_k;
        if let Some(k) = self.selector_k {
            let cands = self.core.runner.ids(outputs[0])?;
            let raw = self.core.runner.read(outputs[1])?;
            let scores = raw.floats().map_err(tessera_run::Error::from)?;
            let mut out = Vec::with_capacity(count);
            for i in 0..count {
                let c = &cands[i * n * k..(i + 1) * n * k];
                let s = &scores[i * n * k * k..(i + 1) * n * k * k];
                let (ids, lp) = walk_lattice(c, s, n, k);
                out.push((ids, Some(lp)));
            }
            return Ok(out);
        }
        let ids = self.core.runner.ids(outputs[0])?;
        let probs = if self.has_conf {
            let raw = self.core.runner.read(outputs[1])?;
            Some(raw.floats().map_err(tessera_run::Error::from)?.to_vec())
        } else {
            None
        };
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let lp = probs.as_ref().map(|p| {
                p[i * n..(i + 1) * n]
                    .iter()
                    .map(|&v| v.clamp(1e-6, 1.0).ln())
                    .collect()
            });
            out.push((ids[i * n..(i + 1) * n].to_vec(), lp));
        }
        Ok(out)
    }

    pub(crate) fn run_taps(
        &mut self,
        slot: u32,
        anchor: u32,
        start: usize,
        ctx_pos: usize,
        taps: TapsIn<'_>,
        wants: Wants,
    ) -> Result<Vec<Slot>, Error> {
        let job = TapJob {
            slot,
            anchor,
            start,
            ctx_pos,
            taps,
        };
        self.run_taps_batch(&[job], wants)
    }

    pub(crate) fn run_taps_batch(
        &mut self,
        jobs: &[TapJob<'_>],
        wants: Wants,
    ) -> Result<Vec<Slot>, Error> {
        if jobs.is_empty() || jobs.len() > self.core.slots {
            return Err(Error::Rows);
        }
        let mut total_new = 0usize;
        let mut max_end = 0usize;
        let mut max_start = 0usize;
        for job in jobs {
            let n_new = job.start.checked_sub(job.ctx_pos).ok_or(Error::RowPlace)?;
            if n_new == 0 {
                return Err(Error::Rows);
            }
            if job.slot as usize >= self.core.slots || job.start + self.block > self.core.context {
                return Err(Error::RowPlace);
            }
            total_new += n_new;
            max_start = max_start.max(job.start);
            max_end = max_end.max(job.start + self.block);
        }
        let max_rows = self.core.context.max(self.core.slots * self.block);
        if total_new > max_rows {
            return Err(Error::RowPlace);
        }
        let filled = Self::tap_bucket(self.block, total_new, max_rows);
        let (tap_tensor, d2d) = self.pack_taps(jobs, filled)?;
        let total_blk = jobs.len() * self.block;
        let kv_len = filled + total_blk;
        let mut kv_pos = Vec::with_capacity(kv_len);
        let mut kv_slots = Vec::with_capacity(kv_len);
        for job in jobs {
            for p in job.ctx_pos..job.start {
                kv_pos.push(p as u32);
                kv_slots.push(job.slot);
            }
        }
        let last = jobs.last().expect("non-empty jobs");
        for _ in total_new..filled {
            kv_pos.push((last.start - 1) as u32);
            kv_slots.push(last.slot);
        }
        let mut block_tokens = Vec::with_capacity(total_blk);
        let mut block_pos = Vec::with_capacity(total_blk);
        let mut block_slots = Vec::with_capacity(total_blk);
        let mut attend_pos = Vec::with_capacity(total_blk);
        for job in jobs {
            block_tokens.push(job.anchor);
            for _ in 1..self.block {
                block_tokens.push(self.mask_token);
            }
            for p in job.start..job.start + self.block {
                let pu = p as u32;
                block_pos.push(pu);
                block_slots.push(job.slot);
                kv_pos.push(pu);
                kv_slots.push(job.slot);
                attend_pos.push(if self.causal {
                    pu
                } else {
                    (job.start + self.block - 1) as u32
                });
            }
        }
        let feeds = [
            Some(Tensor::u32(vec![total_blk], block_tokens)),
            Some(Tensor::u32(vec![total_blk], block_pos)),
            Some(Tensor::u32(vec![total_blk], block_slots)),
            Some(Tensor::u32(vec![total_blk], attend_pos)),
            tap_tensor,
            Some(Tensor::u32(vec![kv_len], kv_pos)),
            Some(Tensor::u32(vec![kv_len], kv_slots)),
        ];
        let sizes = [
            (Seqs, self.core.slots as u64),
            (Rows, filled as u64),
            (Context, context_bucket(max_end, self.core.context)),
            (Segments, jobs.len() as u64),
            (Picks, jobs.len() as u64),
        ];
        let slots = self.core.exec_tap(&feeds, &d2d, &sizes, wants, true)?;
        self.tap_rows += total_new as u64;
        self.max_tap_end = self.max_tap_end.max(max_start);
        Ok(slots)
    }

    fn pack_taps(
        &self,
        jobs: &[TapJob<'_>],
        filled: usize,
    ) -> Result<(Option<Tensor>, Vec<D2dCopy>), Error> {
        let mut host = Vec::new();
        let mut d2d = Vec::new();
        let mut dst_row = 0usize;
        let is_device = matches!(jobs[0].taps, TapsIn::Device { .. });
        if !is_device {
            host.reserve(filled * self.tap_width);
        }
        for (idx, job) in jobs.iter().enumerate() {
            let n_new = job.start - job.ctx_pos;
            match job.taps {
                TapsIn::Host(h) if !is_device => {
                    if h.len() != n_new * self.tap_width {
                        return Err(Error::Rows);
                    }
                    host.extend_from_slice(h);
                }
                TapsIn::Device { addr, rows, stride } if is_device => {
                    if rows != n_new {
                        return Err(Error::Rows);
                    }
                    let is_last = idx + 1 == jobs.len();
                    if stride > self.tap_width {
                        for r in 0..rows {
                            let pad_to = if is_last && r + 1 == rows { filled } else { 0 };
                            d2d.push(D2dCopy {
                                input: 4,
                                src: addr + (r * stride * 4) as u64,
                                dst_row: dst_row + r,
                                rows: 1,
                                pad_to,
                                width: self.tap_width,
                            });
                        }
                    } else {
                        d2d.push(D2dCopy {
                            input: 4,
                            src: addr,
                            dst_row,
                            rows,
                            pad_to: if is_last { filled } else { 0 },
                            width: self.tap_width,
                        });
                    }
                }
                _ => return Err(Error::Rows),
            }
            dst_row += n_new;
        }
        if is_device {
            return Ok((None, d2d));
        }
        let last = host[host.len() - self.tap_width..].to_vec();
        for _ in dst_row..filled {
            host.extend_from_slice(&last);
        }
        Ok((Some(Tensor::f32(vec![filled, self.tap_width], host)), d2d))
    }
}

/// DFlash speculative decoding over a target and drafter pair.
pub struct Speculate<'a> {
    target: &'a mut dyn Hooks,
    drafter: &'a mut Drafter,
    spec_len: SpecLen,
    prefill_chunk: Option<usize>,
}

impl<'a> Speculate<'a> {
    /// Pairs a tapped target engine with its DFlash drafter.
    pub fn new(target: &'a mut dyn Hooks, drafter: &'a mut Drafter) -> Result<Self, Error> {
        let width = target.tap_width().ok_or(Error::Taps)?;
        if width != drafter.tap_width() {
            return Err(Error::Rows);
        }
        let spec_len = SpecLen::fixed(drafter.draft_k()).with_cost(CostModel::dflash());
        Ok(Self {
            target,
            drafter,
            spec_len,
            prefill_chunk: None,
        })
    }
}

spec_entry!(
    Speculate<'a>,
    SpecLen,
    spec_len => with_spec_len,
    |s, target, req, spec, emit| run_dflash_req(target, s.drafter, req, spec, emit)
);

fn run_dflash_req(
    target: &mut dyn Hooks,
    drafter: &mut Drafter,
    req: SpecReq,
    spec: SpecLen,
    emit: &mut dyn FnMut(Event) -> bool,
) -> Result<SpecStats, Error> {
    let (block, tap_width) = (drafter.block(), drafter.tap_width());
    let (max_ctx, d_ctx) = (target.context(), drafter.context());
    let win = drafter.sliding_window();
    let drop_before = win.map_or(0, |w| req.request.tokens.len().saturating_sub(w));
    run_speculate(
        target,
        drafter,
        req,
        emit,
        |_, drafter, pos, prompt, len, taps| {
            let end = pos + len;
            if end > drop_before && (prompt.len() - drop_before) + block <= d_ctx {
                let skip = drop_before.saturating_sub(pos);
                let (d_end, d_pos) = (end - drop_before, pos + skip - drop_before);
                let (in_t, w) = (taps.as_in_from(skip, tap_width), drafter.draft_wants());
                drafter.run_taps(0, prompt[end], d_end, d_pos, in_t, w)?;
            }
            Ok(())
        },
        |_, _, pos, _, _, taps| {
            let skip = drop_before.saturating_sub(pos);
            Ok((pos + skip - drop_before, skip, taps, spec, None::<Vec<f32>>))
        },
        |_, drafter, (ctx_pos, skip, pending, spec, last_lp), start, anchor, remaining| {
            let d_start = start - drop_before;
            if remaining == 0 {
                if d_start > *ctx_pos && start + block <= max_ctx && d_start + block <= d_ctx {
                    let (in_t, w) = (pending.as_in_from(*skip, tap_width), drafter.draft_wants());
                    drafter.run_taps(0, anchor, d_start, *ctx_pos, in_t, w)?;
                }
                *last_lp = None;
                return Ok(None);
            }
            if remaining == 1 || start + block > max_ctx || d_start + block > d_ctx {
                return Ok(None);
            }
            let (in_t, w) = (pending.as_in_from(*skip, tap_width), drafter.draft_wants());
            let out = drafter.run_taps(0, anchor, d_start, *ctx_pos, in_t, w)?;
            let (mut drafts, lp) = drafter.read_draft(&out)?;
            let avail = drafts.len().min(remaining - 1).min(max_ctx - start - 1);
            if avail == 0 {
                return Ok(None);
            }
            let k = spec.choose(lp.as_deref(), avail, drafts.len());
            *last_lp = lp;
            drafts.truncate(k);
            Ok(Some(drafts))
        },
        |_,
         _,
         (ctx_pos, skip, pending, spec, last_lp),
         start,
         (spec_n, spec_acc),
         commit,
         _,
         mut block_taps,
         stats| {
            if spec_n > 0 {
                spec.observe(spec_n, spec_acc, last_lp.as_deref());
                stats.dflash_steps += 1;
            }
            *ctx_pos = start - drop_before;
            *skip = 0;
            block_taps.keep_rows(commit, tap_width);
            *pending = block_taps;
            Ok(())
        },
    )
}
