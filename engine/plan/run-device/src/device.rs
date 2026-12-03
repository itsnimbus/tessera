//! Replays a plan on any GPU over the device traits.

use crate::cache::{GraphKey, GraphSet, Lru, MAX_GRAPHS, MAX_PLANS, Prepared, store_graph};
use crate::lanes::LaneSync;
use crate::marks;
use crate::paged::{KvMem, Pager};
use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::path::PathBuf;
use std::time::Instant;
use tessera_codegen::Dialect;
use tessera_engine_settings::{Memory, Settings};
use tessera_gpukit::backend::{Backend, OnGpu};
use tessera_gpukit::device::{Device, DeviceBuffer, KernelAttrs, cached_context};
use tessera_gpukit::launch::{KernelArgs, Launch, launch_1d, launch_grid};
use tessera_graph::DimName;
use tessera_lower::module::Target;
use tessera_lower::{Arg, Extent, Knobs, Launch as Call, Launching, Plan, Shape, Slot, Step};
use tessera_mem::{Buffer, DType};
use tessera_profile::Marks;
use tessera_run::grid::{self, Grid};
use tessera_run::kernels::{self, Kernels};
use tessera_run::overrides::{self, Overrides};
use tessera_run::rank::{Capture, Sum, grid_cross};
use tessera_run::run::{Base, Reload, Run};
use tessera_run::{Backed, Error, HostPool};
use tessera_steps::hazard::Waves;

mod build;
#[cfg(test)]
mod build_test;
mod fuse_ar;
#[cfg(test)]
mod fuse_ar_test;
mod replan;
#[cfg(test)]
mod replay_test;
mod route_dump;
#[cfg(test)]
mod route_dump_test;
mod tally;
mod timing;

const METAL_FIRST_CHUNK: usize = 64;
const METAL_NEXT_CHUNK: usize = 512;

tessera_lower::knob_table! {
    kernel "metal_replay" as ReplayKnobs;
    first_chunk = METAL_FIRST_CHUNK, knob 8..=256;
    next_chunk = METAL_NEXT_CHUNK, knob 32..=2048;
}

/// Resolves per-runner Metal replay chunk limits for `(rows, chip)`.
pub(crate) fn replay_chunks_for(knobs: &Knobs, chip: &str, rows: u64) -> (usize, usize) {
    let tune = ReplayKnobs::at(knobs, Target { rows, chip });
    (tune.first_chunk(), tune.next_chunk())
}

pub(crate) struct Runner<D: Device> {
    ctx: &'static D,
    base: Base,
    /// Each step's running kernel: a file's, else the plan's.
    kernels: Vec<D::Kernel>,
    /// Each step's kernel as planned.
    planned: Vec<D::Kernel>,
    /// Kernel files in place of planned kernels, when set.
    overrides: Option<Overrides<D::Kernel>>,
    /// Each distinct entry, with its first step.
    entries: Vec<(String, usize)>,
    /// Each step's place in `entries`.
    uses: Vec<usize>,
    /// Kernels compiled with marks, by their marked text.
    marked: HashMap<String, Option<D::Kernel>>,
    /// Where marked kernels write, made on first use.
    ledger: Option<DeviceBuffer<D>>,
    /// In-graph GPU clock accumulators, made on first profiled graph.
    stamps: Option<marks::Stamps<D>>,
    /// Reloads that launches applied, for the next `refresh`.
    missed: Vec<Reload>,
    compiled: Kernels<D::Kernel>,
    /// Inactive plans' compiled tables, for fast switching.
    plans: Lru<u64, Prepared<D::Kernel>>,
    /// Active plan's bound device addresses, in buffer order.
    ptrs: Vec<u64>,
    /// Recorded step ranges per `(plan, bound)`, bounded by LRU.
    graphs: Lru<GraphKey, GraphSet<D::Graph>>,
    /// Drained graphs waiting on stream sync before drop.
    evicted: Vec<D::Graph>,
    /// Replaced buffers waiting on graph eviction and sync.
    retired: Vec<Buffer>,
    /// Set when a failure left bindings or retirement incomplete.
    dirty: bool,
    launching: Launching,
    /// Whether the device overlaps dependent launches at all.
    overlaps: bool,
    /// Which steps' kernels wait on the one before them.
    waits: Vec<bool>,
    /// Launches left before a closed gate opens. Zero when open.
    gated: Cell<usize>,
    /// Runs resident steps, once given.
    grid: RefCell<Option<Box<dyn Grid>>>,
    /// Which steps a persistent grid runs.
    resident: Vec<bool>,
    /// Which planned steps carry `TS_MARK()` on this backend.
    planned_marked: Vec<bool>,
    /// Which active steps carry `TS_MARK()` after overrides.
    step_marked: Vec<bool>,
    /// Compiled resource counts and occupancy for each step.
    attrs: Vec<Option<KernelAttrs>>,
    /// Runtime dims read by each cached step range.
    range_dims: HashMap<(usize, usize), Vec<DimName>>,
    /// Whether load-time spill notices print without active profiling.
    log_attrs: bool,
    /// Spilling kernel entries already reported on load.
    spills: HashSet<String>,
    /// Hot-cold expert weight pager, opened on VRAM overflow.
    pager: Option<Pager<D>>,
    /// Pinned host staging and `TIER_HOST` KV pool.
    kv: KvMem<D>,
    /// Per-slot device and host-landmark snapshots of recurrent kept state.
    snaps: crate::kv::StateSnaps<D>,
    /// The ROCm token sampler, opened on the first sampled step.
    sampler: Option<tessera_gpukit::sample::RocmSampler<D>>,
    /// Per-runner recipe knobs for runtime execution policies.
    knobs: Knobs,
    /// Per-runner chip arch for scoped knob resolution.
    chip: String,
    /// Kernel file reloads that changed kernels, so far.
    swaps: u64,
    /// Optional 1-shot per-layer MoE routing count dumper.
    route_dump: Option<RefCell<route_dump::RouteDump>>,
}

/// Launches a closed gate holds, under any driver queue.
const HELD: usize = 256;

fn device_buf<D: Device>(buf: &Buffer) -> &DeviceBuffer<D> {
    buf.backing()
        .as_any()
        .downcast_ref::<DeviceBuffer<D>>()
        .expect("this runner allocates device buffers")
}

/// Launches `kernel` with a fixed shape.
fn fire_shape<D: Device + Launch<Kernel = <D as Device>::Kernel>>(
    ctx: &D,
    kernel: &<D as Device>::Kernel,
    shape: Shape,
    shared: u32,
    args: &mut KernelArgs,
) -> Result<(), Error> {
    match shape {
        Shape::Line(count) => launch_1d(ctx, kernel, count, args)?,
        Shape::Grid {
            across,
            down,
            threads,
        } => launch_grid(ctx, kernel, across, down, threads as u32, shared, args)?,
        Shape::Runtime(_) => return Err(tessera_lower::Error::Unbound.into()),
    }
    Ok(())
}

impl<D: Device + Launch<Kernel = <D as Device>::Kernel>> Runner<D> {
    pub fn new(plan: Plan, settings: &Settings) -> Result<Self, Error> {
        let ctx = cached_context::<D>()?;
        ctx.bind_numa();
        let files = |dir: &PathBuf| Overrides::new(dir.clone(), D::BACKEND);
        let mut base = Base::new(settings.memory, &ctx.platform());
        base.streams = settings.weight_streaming;
        base.stages = settings.weight_staging;
        if settings.memory == Memory::Device {
            base.extend_budget(tessera_gpukit::attic::available(settings));
        }
        let mut runner = Self {
            ctx,
            base,
            kernels: Vec::new(),
            planned: Vec::new(),
            overrides: settings.kernels.as_ref().map(files),
            entries: Vec::new(),
            uses: Vec::new(),
            marked: HashMap::new(),
            ledger: None,
            stamps: None,
            missed: Vec::new(),
            compiled: Kernels::default(),
            plans: Lru::new(MAX_PLANS),
            ptrs: Vec::new(),
            graphs: Lru::new(MAX_GRAPHS),
            evicted: Vec::new(),
            retired: Vec::new(),
            dirty: false,
            launching: Launching::default(),
            // Asked once: asking may launch, and captures come later.
            overlaps: ctx.platform().limits.pdl,
            waits: Vec::new(),
            gated: Cell::new(0),
            grid: RefCell::new(None),
            resident: Vec::new(),
            planned_marked: Vec::new(),
            step_marked: Vec::new(),
            attrs: Vec::new(),
            range_dims: HashMap::new(),
            log_attrs: settings.profile.is_some() || settings.kernels.is_some(),
            spills: HashSet::new(),
            pager: None,
            kv: KvMem::default(),
            snaps: crate::kv::StateSnaps::default(),
            sampler: None,
            knobs: Knobs::default(),
            chip: String::new(),
            swaps: 0,
            route_dump: settings
                .dump_route_counts
                .clone()
                .map(|p| RefCell::new(route_dump::RouteDump::new(p))),
        };
        runner.replan(&plan)?;
        Ok(runner)
    }

    fn buffer(&self, slot: Slot) -> &DeviceBuffer<D> {
        device_buf::<D>(self.base.held.get(slot))
    }

    fn bound_ptrs(&self) -> Vec<u64> {
        self.base
            .held
            .bound()
            .map(|b| device_buf::<D>(b).device_ptr())
            .collect()
    }

    /// Each argument by position, in the device's form.
    fn bound(&self, args: &[Arg]) -> Result<KernelArgs, Error> {
        let mut bound = KernelArgs::new();
        for arg in args {
            match arg {
                Arg::Buffer(slot, Extent::Fixed(skip)) => {
                    let at = slot.at(*skip) as u64;
                    bound.device_ptr(self.buffer(*slot).device_ptr() + at)
                }
                Arg::KeptHost(slot) => bound.device_ptr(self.kv.host_ptr(*slot)),
                Arg::Value(bytes) => bound.bytes(bytes),
                Arg::Size(_) | Arg::Buffer(..) => return Err(tessera_lower::Error::Unbound.into()),
            };
        }
        Ok(bound)
    }

    fn fire(
        &self,
        kernel: &<D as Device>::Kernel,
        shape: Shape,
        shared: u32,
        args: &mut KernelArgs,
    ) -> Result<(), Error> {
        fire_shape(self.ctx, kernel, shape, shared, args)
    }

    /// Passes each argument by position, then enqueues.
    fn launch(&self, step: usize, launch: &Call) -> Result<(), Error> {
        let left = self.gated.get();
        if left == 1 {
            self.ctx.release();
        }
        self.gated.set(left.saturating_sub(1));
        let overlap = self.launching.pdl && self.overlaps && self.waits[step];
        self.ctx.programmatic(overlap && !self.resident[step]);
        let fired = match self.resident[step] {
            true => {
                if self.override_launch(step).is_some_and(|o| !o.is_empty()) {
                    Err(Error::Grid(
                        "launch.toml overrides are unsupported on resident kernels".into(),
                    ))
                } else {
                    self.persistent(step, launch)
                }
            }
            false => {
                let base_shared = self.base.plan.steps[step].kernel.needs().dynamic_shared as u32;
                let (shape, shared) =
                    overrides::apply_launch(launch.shape, base_shared, self.override_launch(step));
                let mut args = self.bound(&launch.args)?;
                self.fire(&self.kernels[step], shape, shared, &mut args)
            }
        };
        fired.map_err(|e| {
            let name = self.base.plan.steps[step].kernel.name().to_string();
            Error::Launch(step, name, Box::new(e))
        })?;
        if let Some(dump) = &self.route_dump {
            let mut dump = dump.borrow_mut();
            if dump.tracks(&self.base.plan, step) {
                self.ctx.finish()?;
                dump.record(&self.base.plan, step, launch, &self.base.held)?;
            }
        }
        Ok(())
    }

    /// One grid launch. It waits, so held launches go first.
    fn persistent(&self, step: usize, launch: &Call) -> Result<(), Error> {
        self.open();
        let plan = &self.base.plan;
        let base = |slot| self.buffer(slot).device_ptr();
        let (items, values) = grid::table(plan, &plan.steps[step], launch, &base)?;
        let kept = grid::kept_tables(plan, &base);
        let mut grid = self.grid.borrow_mut();
        let grid = grid.as_mut().ok_or(Error::Gridless(step))?;
        grid.launch(&plan.steps[step].kernel, &items, &kept, &values)
    }

    /// Opens the grid for each resident step of `plan`.
    fn ready(&mut self, plan: &Plan) -> Result<(), Error> {
        let Some(grid) = self.grid.get_mut().as_mut() else {
            return Ok(());
        };
        for (i, step) in plan.steps.iter().enumerate() {
            if self.resident[i] {
                grid.open(&step.kernel, grid::step_layout(plan, step))?;
            }
        }
        Ok(())
    }

    /// Holds the device queue for the next launches, if able.
    fn close(&self) -> Result<(), Error> {
        let held = self.ctx.gate()?;
        self.gated.set(if held { HELD } else { 0 });
        Ok(())
    }

    /// Lets held launches run.
    fn open(&self) {
        if self.gated.replace(0) > 0 {
            self.ctx.release();
        }
    }

    /// Drains the device stream.
    pub(crate) fn finish_ctx(&self) -> Result<(), Error> {
        self.ctx.finish().map(|_| ()).map_err(Into::into)
    }

    /// Whether any step in `steps` has active `TS_MARK()` calls.
    pub(super) fn has_marked_step(&self, steps: &Range<usize>) -> bool {
        self.step_marked
            .get(steps.clone())
            .is_some_and(|s| s.contains(&true))
    }

    /// Entry name, active source text, and launch override for `step`.
    pub(super) fn step_source(
        &self,
        step: usize,
    ) -> (String, String, Option<overrides::LaunchOverride>) {
        let source = self.base.plan.steps[step].kernel.source();
        let entry = overrides::entry(&source).to_string();
        let over = self
            .overrides
            .as_ref()
            .and_then(|f| f.launch(&entry))
            .cloned();
        let loaded = self.overrides.as_ref().and_then(|f| f.text(&entry));
        let planned = || overrides::text(&self.base.plan.steps[step], D::BACKEND);
        let text = loaded.map_or_else(planned, str::to_string);
        (entry, text, over)
    }

    /// Whether `steps` can record into one device graph.
    pub(crate) fn can_record(&self, steps: &Range<usize>) -> bool {
        // Non-CUDA dialects time steps with stamps, not in-graph marks.
        let profile_skip = Dialect::of(D::BACKEND) != Dialect::Cuda && self.base.profile.is_some();
        let metal_skip = D::BACKEND == Backend::Metal && self.pager.is_some();
        let marked_skip = self.base.profile.is_some() && self.has_marked_step(steps);
        self.launching.graphs
            && self.ctx.graphs()
            && !profile_skip
            && !metal_skip
            && !marked_skip
            && !self.resident[steps.clone()].contains(&true)
            && self.route_dump.is_none()
            && self.base.plan.id != 0
    }

    /// Promotes hot experts after a completed full-plan step.
    fn maintain_pager(&mut self, wait: bool, end: usize) -> Result<(), Error> {
        if wait
            && end == self.base.plan.steps.len()
            && let Some(pager) = &mut self.pager
            // Recorded graphs hold the old choice to copy.
            && pager.maintain(self.ctx, self.base.plan.id)?
        {
            self.drop_graphs();
        }
        Ok(())
    }

    /// Launches every step, as a recorded graph when eligible.
    pub(crate) fn run(
        &mut self,
        steps: Range<usize>,
        timed: bool,
        wait: bool,
        cross: bool,
        mut sums: Option<&mut (dyn Sum + 'static)>,
    ) -> Result<(Option<f64>, Option<usize>), Error> {
        self.check_ready()?;
        self.reread_with(sums.as_deref_mut())?;
        let (end, profiled) = (steps.end, self.base.profile.is_some());
        if let Some(pager) = &mut self.pager {
            let ends = end >= self.base.plan.forward().end;
            pager.enter(self.ctx, steps.start, ends)?;
        }
        if steps.is_empty() {
            self.maintain_pager(wait, end)?;
            return Ok((None, None));
        }
        if !self.can_record(&steps) {
            if profiled {
                self.flush_stamps()?;
                self.profiled(steps, sums)?;
                self.maintain_pager(wait, end)?;
                return Ok((None, None));
            }
            let plain = |r: &Self| {
                r.launch_all(steps, None, false)
                    .map_err(Capture::into_error)
            };
            let secs = self.waited(wait, timed, plain)?;
            self.maintain_pager(wait, end)?;
            return Ok((secs, None));
        }
        if profiled {
            self.ensure_stamps(&steps, &mut sums)?;
            if self
                .stamps
                .as_ref()
                .is_some_and(|s| s.differs(self.base.plan.id, steps.start, steps.end))
            {
                self.flush_stamps()?;
            }
        }
        let dims = self
            .range_dims
            .entry((steps.start, steps.end))
            .or_insert_with(|| self.base.step_dims(steps.clone()));
        let bound: Vec<_> = dims
            .iter()
            .filter_map(|&name| self.base.bound.get(&name).map(|&v| (name, v)))
            .collect();
        let (key, range) = (
            (self.base.plan.id, bound),
            (steps.start, steps.end, profiled),
        );
        let hit = self
            .graphs
            .get_mut(&key)
            .is_some_and(|s| s.ptrs == self.ptrs && s.ranges.contains_key(&range));
        if !hit {
            let cap_start = profiled.then(Instant::now);
            if let Some(grid) = sums.as_deref_mut() {
                grid.pause()?;
            }
            let graph = match self.ctx.capture(|| {
                let cap = if cross { sums.as_deref_mut() } else { None };
                self.launch_all(steps.clone(), cap, profiled)
            }) {
                Ok(graph) => graph,
                Err(Capture::Split(at)) => return Ok((None, Some(at))),
                Err(Capture::Err(e)) => return Err(e),
            };
            if let Some(evicted) =
                store_graph(&mut self.graphs, key.clone(), range, &self.ptrs, graph)
            {
                self.evicted.extend(evicted.into_values());
                if let Err(e) = self.finish_evicted() {
                    self.dirty = true;
                    return Err(e);
                }
            }
            if let Some(t0) = cap_start {
                self.note_cold(
                    "plan: capture",
                    t0,
                    format_args!(
                        "plan={} steps={}..{} bound={:?}",
                        key.0, steps.start, steps.end, key.1
                    ),
                );
            }
        }
        if cross && let Some(grid) = sums {
            grid.sum(0, 0, 0, DType::F32)?;
        }
        let rows =
            self.base.plan.batch_rows.unwrap_or_else(|| {
                self.base.bound.get(&DimName::Rows).copied().unwrap_or(0) as u64
            });
        let chunks = replay_chunks_for(&self.knobs, &self.chip, rows);
        let replay = |r: &Self| {
            let graph = &r.graphs.get(&key).expect("captured above").ranges[&range];
            Ok(r.ctx.replay_chunks(graph, chunks)?)
        };
        let secs = self.waited(wait, timed, replay)?;
        if profiled && let Some(stamps) = &mut self.stamps {
            stamps.record(self.base.plan.id, steps.start, steps.end);
        }
        self.maintain_pager(wait, end)?;
        Ok((secs, None))
    }

    /// Writes `plan`'s kernel text as files, keeping existing ones.
    fn write_files(&self, plan: &Plan) -> Result<Vec<PathBuf>, Error> {
        let Some(files) = &self.overrides else {
            return Ok(Vec::new());
        };
        let mut written = Vec::new();
        for (entry, step) in &self.entries {
            let text = overrides::text(&plan.steps[*step], D::BACKEND);
            written.extend(files.write(entry, &text)?);
        }
        Ok(written)
    }

    /// Gives each step its file's kernel, else the plan's.
    fn apply(&mut self) {
        self.step_marked.clone_from(&self.planned_marked);
        let Some(files) = &self.overrides else {
            return;
        };
        let can_mark = Dialect::of(D::BACKEND) == Dialect::Cuda;
        for (i, kernel) in self.kernels.iter_mut().enumerate() {
            let entry = &self.entries[self.uses[i]].0;
            *kernel = files.kernel(entry).unwrap_or(&self.planned[i]).clone();
            if can_mark
                && !self.resident[i]
                && let Some(text) = files.text(entry)
            {
                self.step_marked[i] = text.contains("TS_MARK");
            }
        }
    }

    /// Rereads changed files before a launch, pausing `sum` if needed.
    pub(crate) fn reread_with(
        &mut self,
        sum: Option<&mut (dyn Sum + 'static)>,
    ) -> Result<(), Error> {
        let found = self.reload_with(sum)?;
        for reload in &found {
            kernels::log_reload(reload, &self.entries, &self.attrs);
        }
        self.missed.extend(found);
        Ok(())
    }

    /// Collects mark regions from a resident step launch.
    fn resident_marks(&mut self, step: usize) -> Result<Option<Marks>, Error> {
        if self.grid.get_mut().is_none() {
            return Ok(None);
        }
        let was_profiling = self.base.profile.is_some();
        if !was_profiling && let Some(grid) = self.grid.get_mut().as_mut() {
            grid.profiling(true);
        }
        let launches = self.base.launches(step)?;
        let mut ran = Ok(());
        for launch in &launches {
            if let Err(e) = self.persistent(step, launch) {
                ran = Err(e);
                break;
            }
        }
        let taken = self.grid_marks();
        if !was_profiling && let Some(grid) = self.grid.get_mut().as_mut() {
            grid.profiling(false);
        }
        ran?;
        Ok(Some(marks::merge(taken.into_iter().map(|(_, m)| m))))
    }

    /// Every launch of `steps`, in order.
    fn launch_all(
        &self,
        steps: Range<usize>,
        mut sums: Option<&mut (dyn Sum + 'static)>,
        stamped: bool,
    ) -> Result<(), Capture> {
        let mut order = marks::slots(&self.base.plan, steps.clone());
        // An unstaged plan runs without its copy steps.
        let stages = |p: &Pager<D>| p.stages(self.base.plan.id);
        if !self.pager.as_ref().is_some_and(stages) {
            order.retain(|(_, i, _)| i.is_some());
        }
        let ordered: Vec<&Step> = order.iter().map(|(.., s)| *s).collect();
        let turns = self.pager.as_ref().is_some_and(Pager::turns);
        let sync = match self.ctx.has_lanes() {
            true => LaneSync::plan(ordered.iter().copied(), turns),
            false => LaneSync::default(),
        };
        let mut waves = Waves::new(&self.base.plan, self.ctx.has_barriers() && !sync.active);
        let stamps = stamped.then_some(self.stamps.as_ref()).flatten();
        let len = steps.len();
        if let Some(st) = stamps {
            st.emit(self.ctx, len, marks::BEGIN)?;
        }
        sync.begin(self.ctx)?;
        if waves.active() {
            self.ctx.set_concurrent(true);
        }
        let bar = |ok: bool| if ok { self.ctx.barrier() } else { Ok(()) };
        let run = (|| -> Result<(), Capture> {
            let mut at = 0usize;
            while at < order.len() {
                let (rel, i, step) = order[at];
                sync.before(self.ctx, at, step.lane)?;
                let Some(i) = i else {
                    bar(waves.before(&ordered, at, true))?;
                    self.stage(step, stamps.map(|st| (st, rel)))?;
                    bar(waves.reset(at + 1))?;
                    sync.after(self.ctx, at, step.lane)?;
                    at += 1;
                    continue;
                };
                if let Some(st) = stamps.filter(|_| sync.active) {
                    st.emit(self.ctx, rel, marks::LANE_BEGIN)?;
                }
                let sp =
                    step.kernel.crosses() || step.kernel.staged().is_some() || self.resident[i];
                bar(waves.before(&ordered, at, sp))?;
                let mut fused_next: Option<usize> = None;
                if step.kernel.crosses()
                    && let Some(grid) = sums.as_deref_mut()
                {
                    if !sync.has_wait(at + 1)
                        && let Some((next_rel, args)) = fuse_ar::match_add_norm(self, &order, at)?
                        && grid.sum_add_norm(args)?
                    {
                        fused_next = Some(next_rel);
                    }
                    if fused_next.is_none() {
                        let addr = |s: Slot| self.buffer(s).device_ptr() + s.at(0) as u64;
                        if !grid_cross(step, addr(step.reads[0]), addr(step.write), grid)? {
                            return Err(Capture::Split(i));
                        }
                    }
                } else {
                    for (k, launch) in self.base.launches(i)?.iter().enumerate() {
                        bar(k > 0 && waves.reset(at))?;
                        self.launch(i, launch)?;
                    }
                }
                let advance = if fused_next.is_some() { 2 } else { 1 };
                bar(sp && waves.reset(at + advance))?;
                if let Some(st) = stamps {
                    let mode = match (sync.active, rel + 1 == len) {
                        (true, _) => marks::LANE_END,
                        (false, true) => marks::LAST_STEP,
                        (false, false) => marks::STEP,
                    };
                    st.emit(self.ctx, rel, mode)?;
                    if !sync.active && fused_next.is_some_and(|n| n + 1 == len) {
                        st.emit(self.ctx, len, marks::END)?;
                    }
                }
                sync.after(self.ctx, at, step.lane)?;
                if fused_next.is_some() {
                    sync.after(self.ctx, at + 1, step.lane)?;
                }
                at += advance;
            }
            sync.finish(self.ctx)?;
            if let Some(st) = stamps.filter(|_| sync.active) {
                st.emit(self.ctx, len, marks::END)?;
            }
            Ok(())
        })();
        let end = waves.active().then(|| {
            let b = self.ctx.barrier();
            self.ctx.set_concurrent(false);
            b
        });
        if sync.active {
            self.ctx.set_lane(0);
        }
        run.and_then(|()| end.transpose().map(|_| ()).map_err(Capture::from))
    }
}

/// Opens a runner on the context type `on` names.
pub(crate) struct Open<'a>(pub(crate) Plan, pub(crate) &'a Settings);

impl OnGpu for Open<'_> {
    type Out = Result<Box<dyn Run>, Error>;

    fn on<D: Device + Launch<Kernel = <D as Device>::Kernel>>(self) -> Self::Out {
        Ok(Box::new(Runner::<D>::new(self.0, self.1)?))
    }
}

impl<D: Device + Launch<Kernel = <D as Device>::Kernel>> Run for Runner<D> {
    fn base(&self) -> &Base {
        &self.base
    }

    fn base_mut(&mut self) -> &mut Base {
        &mut self.base
    }

    fn replan(&mut self, plan: &Plan) -> Result<(), Error> {
        self.replan_with(plan, None)
    }

    fn gather(&mut self, plan: &Plan, jobs: &mut Vec<kernels::Pending>) {
        let ctx = self.ctx;
        jobs.extend((self.compiled).pending(&plan.steps, D::BACKEND, |j| build::ready(ctx, j)));
    }

    fn build(&mut self, mut jobs: Vec<kernels::Pending>) -> Result<(), Error> {
        kernels::merge(&mut jobs);
        self.build_jobs(&jobs, 0)
    }

    fn stage_weights(&mut self, plan: &Plan) -> Result<(), Error> {
        let (ctx, uni) = (self.ctx, self.ctx.unified());
        self.base.held.stage_weights(plan, |zone, bytes, h| {
            Ok(Buffer::new(zone, crate::kv::alloc_buf(ctx, uni, bytes, h)?))
        })?;
        self.base.record_extra_weights(plan);
        let mut base = self.base.plan.clone();
        base.id = Plan::fresh();
        self.replan(&base)
    }

    fn refresh(&mut self) -> Result<Vec<Reload>, Error> {
        self.check_ready()?;
        let mut all = std::mem::take(&mut self.missed);
        all.extend(self.reload_with(None)?);
        Ok(all)
    }

    fn marks(&mut self, step: usize) -> Result<Option<Marks>, Error> {
        self.check_ready()?;
        if Dialect::of(D::BACKEND) != Dialect::Cuda {
            return Ok(None);
        }
        if self.resident[step] {
            return self.resident_marks(step);
        }
        let (entry, text, over) = self.step_source(step);
        let flags = over
            .as_ref()
            .map_or_else(Vec::new, overrides::LaunchOverride::flags);
        let launches = self.base.launches(step)?;
        let args: Result<Vec<_>, _> = launches.iter().map(|l| self.bound(&l.args)).collect();
        let mut args = args?;
        let ctx = self.ctx;
        let mut found = Marks::default();
        let shared = self.base.plan.steps[step].kernel.needs().dynamic_shared as u32;
        let mut ran = false;
        for (launch, a) in launches.iter().zip(&mut args) {
            let (shape, sh) = overrides::apply_launch(launch.shape, shared, over.as_ref());
            let one = marks::step_marks(
                ctx,
                &mut self.marked,
                &mut self.ledger,
                (&entry, &text, &flags),
                |k| {
                    ctx.programmatic(false);
                    fire_shape(ctx, k, shape, sh, a)
                },
            )?;
            let Some(one) = one else {
                return Ok(None);
            };
            ran = true;
            found.lost += one.lost;
            found.regions.extend(one.regions);
        }
        Ok(ran.then_some(found).or_else(|| Some(Marks::default())))
    }

    fn step_attrs(&self, step: usize) -> Option<KernelAttrs> {
        self.attrs.get(step).copied().flatten()
    }

    fn dump(&self) -> Result<Vec<PathBuf>, Error> {
        self.write_files(&self.base.plan)
    }

    fn launching(&mut self, launching: Launching) {
        self.launching = launching;
        self.drop_graphs();
    }

    fn knobs(&mut self, knobs: &Knobs, chip: &str) {
        self.knobs = knobs.clone();
        self.chip = chip.to_owned();
    }

    fn persist(&mut self, grid: Box<dyn Grid>) -> Result<(), Error> {
        self.check_ready()?;
        *self.grid.get_mut() = Some(grid);
        self.sync_grid();
        let plan = self.base.plan.clone();
        self.ready(&plan)
    }

    fn profiling(&mut self, on: bool) {
        if !on && let Some(stamps) = &mut self.stamps {
            stamps.discard();
        }
        self.base.profile = on.then(tessera_run::Profile::default);
        if let Some(grid) = self.grid.get_mut().as_mut() {
            grid.profiling(on);
        }
    }

    fn take_profile(&mut self) -> Option<tessera_run::Profile> {
        let _ = self.flush_stamps();
        self.base.profile.as_mut().map(std::mem::take)
    }

    fn check_ready(&self) -> Result<(), Error> {
        Runner::check_ready(self)
    }

    fn address(&self, slot: Slot) -> Option<u64> {
        Runner::check_ready(self).ok()?;
        Some(self.buffer(slot).device_ptr() + slot.at(0) as u64)
    }

    fn copy_from(
        &mut self,
        dst: Slot,
        dst_byte_off: usize,
        src_addr: u64,
        bytes: usize,
    ) -> Result<(), Error> {
        self.check_ready()?;
        let span = self.base.held.span(dst);
        assert!(
            dst_byte_off.checked_add(bytes).is_some_and(|e| e <= span),
            "copy_from past slot"
        );
        let at = self.buffer(dst).device_ptr() + (dst.at(0) + dst_byte_off) as u64;
        Ok(self.ctx.copy_d2d(at, src_addr, bytes)?)
    }

    fn repeat(&mut self, step: usize, times: usize) -> Result<f64, Error> {
        self.check_ready()?;
        self.reread_with(None)?;
        self.ctx.finish()?;
        let start = Instant::now();
        let launches = self.base.launches(step)?;
        let clocked = self.waited(true, true, |r| {
            for _ in 0..times {
                for launch in &launches {
                    r.launch(step, launch)?;
                }
            }
            Ok(())
        })?;
        let seconds = clocked.unwrap_or_else(|| start.elapsed().as_secs_f64());
        Ok(seconds / times as f64)
    }

    fn device(&self) -> String {
        format!("{} {}", D::BACKEND, self.ctx.name())
    }

    fn platform(&self) -> tessera_gpukit::Platform {
        self.ctx.platform()
    }

    fn precision(&self) -> tessera_codegen::Precision {
        tessera_codegen::Precision::of(D::BACKEND)
    }

    fn can_sample_rows(&self) -> bool {
        D::BACKEND == Backend::Rocm
    }

    fn sample_rows(
        &mut self,
        slot: Slot,
        vocab: usize,
        rows: &[tessera_run::SampleRow],
    ) -> Result<Option<Vec<u32>>, Error> {
        self.check_ready()?;
        if D::BACKEND != Backend::Rocm || slot.form.dtype() != DType::F32 {
            return Ok(None);
        }
        let ptr = self.buffer(slot).device_ptr() + slot.at(0) as u64;
        let sampler = match &mut self.sampler {
            Some(s) => s,
            None => self
                .sampler
                .insert(tessera_gpukit::sample::RocmSampler::open()?),
        };
        Ok(Some(sampler.draw(self.ctx, ptr, vocab, rows)?))
    }

    fn upload_weight(&mut self, weight: u32, slot: Slot, bytes: &[u8]) -> Result<(), Error> {
        self.check_ready()?;
        let desc_ptr = self.buffer(slot).device_ptr() + slot.at(0) as u64;
        if let Some(pager) = &mut self.pager
            && pager.upload(self.ctx, weight, slot, desc_ptr, bytes, &mut self.base.held)?
        {
            return Ok(());
        }
        self.held_mut().upload(slot, bytes)
    }

    fn download_kept_pages(&mut self, p: &[u32], g: usize, dst: &mut [u8]) -> Result<bool, Error> {
        self.check_ready()?;
        let (ctx, st, b) = (self.ctx, &mut self.kv.stage, &self.base);
        crate::kv::download_pages(&b.held, ctx, st, &b.plan, p, g, dst)
    }

    fn upload_kept_pages(&mut self, p: &[u32], g: usize, src: &[u8]) -> Result<bool, Error> {
        self.check_ready()?;
        let (ctx, st, b) = (self.ctx, &mut self.kv.stage, &mut self.base);
        crate::kv::upload_pages(&mut b.held, ctx, st, &b.plan, p, g, src)
    }

    fn open_host_kv(&mut self, pages: usize, page: usize, by: Backed) -> Result<HostPool, Error> {
        self.check_ready()?;
        self.kv.host = crate::paged::HostKv::open(self.ctx, &self.base.plan, pages, page, by);
        let ok = self.kv.pool();
        self.clear_graphs()?;
        Ok(ok)
    }

    fn move_kv_pages(&mut self, kind: tessera_kv::Move, p: &[(u32, u32)]) -> Result<bool, Error> {
        self.check_ready()?;
        let (held, plan) = (&self.base.held, &self.base.plan);
        self.kv
            .host
            .as_mut()
            .map_or(Ok(false), |h| h.copy(held, plan, kind, p))
    }

    fn copy_state(&mut self, slot: u32, snap: u32, save: bool) -> Result<bool, Error> {
        self.check_ready()?;
        if !save {
            return self.restore_state(slot, slot, snap);
        }
        let held = &self.base.held;
        crate::kv::save_dev_state(
            self.ctx,
            &self.base.plan,
            slot,
            snap,
            &mut self.snaps,
            |s| device_buf::<D>(held.get(s)).device_ptr(),
        )
    }

    fn restore_state(&mut self, dst: u32, src: u32, snap: u32) -> Result<bool, Error> {
        self.check_ready()?;
        let held = &self.base.held;
        crate::kv::restore_dev_state(
            self.ctx,
            &self.base.plan,
            dst,
            src,
            snap,
            &self.snaps,
            |s| device_buf::<D>(held.get(s)).device_ptr(),
        )
    }

    fn clear_state_snaps(&mut self, slot: u32) {
        self.snaps.host.retain(|&(s, _), _| s != slot);
    }

    fn submit(&mut self, steps: Range<usize>) -> Result<(), Error> {
        self.run(steps, false, true, false, None).map(|_| ())
    }

    fn queue(&mut self, steps: Range<usize>) -> Result<(), Error> {
        self.run(steps, false, false, false, None).map(|_| ())
    }

    fn clocked(&mut self, steps: Range<usize>) -> Result<Option<f64>, Error> {
        self.run(steps, true, true, false, None)
            .map(|(secs, _)| secs)
    }
}
