//! One process's rank of a plan, over a transport.

use crate::{Backed, Base, Error, HostPool, Run};
use std::ops::Range;
use std::time::Instant;
use tessera_codegen::Precision;
use tessera_engine_comm::{Transport, gathered, gathered_rows, summed, summed_slice};
use tessera_engine_settings::Settings;
use tessera_gpukit::Platform;
use tessera_kv::Move;
use tessera_lower::kernels::{AllGather, AllReduce, GatherRows, ReduceScatter};
use tessera_lower::{Launching, Plan, Step};
use tessera_mem::{DType, Tensor};

/// Parameters for a fused all-reduce, residual add, and RMS norm.
#[derive(Clone, Copy, Debug)]
pub struct AddNorm {
    pub from: u64,
    pub resid: u64,
    pub weight: u64,
    pub out: u64,
    pub save: Option<u64>,
    pub rows: usize,
    pub width: usize,
    pub eps: f32,
    pub wire: DType,
    pub w_bf16: bool,
    pub io_bf16: bool,
}

/// Parameters for a reduce-scatter or contiguous row gather.
#[derive(Clone, Copy, Debug)]
pub struct SliceOp {
    pub from: u64,
    pub to: u64,
    pub start: usize,
    pub len: usize,
    pub total: usize,
    pub wire: DType,
    pub bf16: bool,
}

/// A sum or gather across ranks between two device addresses.
pub trait Sum {
    /// Queues `len` floats as `wire` parts. Zero starts the grid.
    fn sum(&mut self, from: u64, to: u64, len: usize, wire: DType) -> Result<(), Error>;
    /// Queues `len` BF16 values as `wire` parts.
    fn sum_bf16(&mut self, _from: u64, _to: u64, _len: usize, _wire: DType) -> Result<bool, Error> {
        Ok(false)
    }
    /// Queues a fused all-reduce, residual add, and RMS norm.
    fn sum_add_norm(&mut self, _args: AddNorm) -> Result<bool, Error> {
        Ok(false)
    }
    /// The wire dtype for sums the model leaves unpinned.
    fn wire(&self) -> DType {
        DType::F32
    }
    /// Whether `sum` takes parts as `wire`.
    fn carries(&self, wire: DType) -> bool {
        matches!(wire, DType::F32 | DType::Bf16)
    }
    /// Queues a gather of `part` floats over `rows` rows.
    fn gather(
        &mut self,
        _from: u64,
        _to: u64,
        _part: usize,
        _total: usize,
        _rows: usize,
    ) -> Result<bool, Error> {
        Ok(false)
    }
    /// Queues a gather of `part` BF16 values over `rows` rows.
    fn gather_bf16(
        &mut self,
        _from: u64,
        _to: u64,
        _part: usize,
        _total: usize,
        _rows: usize,
    ) -> Result<bool, Error> {
        Ok(false)
    }
    /// Queues a reduce-scatter writing `op.len` values at `op.start`.
    fn reduce_scatter(&mut self, _op: SliceOp) -> Result<bool, Error> {
        Ok(false)
    }
    /// Queues a contiguous row gather landing at `op.start`.
    fn gather_rows(&mut self, _op: SliceOp) -> Result<bool, Error> {
        Ok(false)
    }
    /// Whether launches capture into a device graph.
    fn capturable(&self) -> bool {
        false
    }
    /// Whether its traffic shares the host bus with host copies.
    fn shares_bus(&self) -> bool {
        false
    }
    /// Stops a running grid before context-syncing device calls.
    fn pause(&mut self) -> Result<(), Error> {
        Ok(())
    }
    /// Fails if a queued sum failed. May wait.
    fn check(&mut self) -> Result<(), Error> {
        Ok(())
    }
    /// Gives later sums a barrier round, and times them.
    fn timing(&mut self, _on: bool) {}
    /// Seconds waiting and moving since the last call, if timed.
    fn spent(&mut self) -> Result<Option<[f64; 2]>, Error> {
        Ok(None)
    }
}

/// Aborts a capture cleanly on error or host-fallback gather.
pub enum Capture {
    Err(Error),
    Split(usize),
}

impl Capture {
    pub fn into_error(self) -> Error {
        match self {
            Self::Err(e) => e,
            Self::Split(_) => unreachable!("plain launch never splits"),
        }
    }
}

impl From<tessera_gpukit::Error> for Capture {
    fn from(e: tessera_gpukit::Error) -> Self {
        Self::Err(e.into())
    }
}

impl From<Error> for Capture {
    fn from(e: Error) -> Self {
        Self::Err(e)
    }
}

/// A device runner that captures crossing steps in one graph.
pub trait RankRun: Run {
    fn can_graph(&self, steps: Range<usize>) -> bool;
    fn refresh_with(&mut self, sum: Option<&mut (dyn Sum + 'static)>) -> Result<(), Error>;
    fn replan_with(
        &mut self,
        plan: &Plan,
        sum: Option<&mut (dyn Sum + 'static)>,
    ) -> Result<(), Error>;
    fn run_with(
        &mut self,
        steps: Range<usize>,
        wait: bool,
        cross: bool,
        sum: &mut (dyn Sum + 'static),
    ) -> Result<Option<usize>, Error>;
    fn finish_device(&self) -> Result<(), Error>;
    fn retain(&mut self);
}

/// Unpinned sums' wire: `setting`, else `grid`'s, else F32 for host.
pub fn sum_wire(setting: Option<DType>, grid: Option<&dyn Sum>) -> DType {
    setting.unwrap_or_else(|| grid.map_or(DType::F32, |g| g.wire()))
}

/// The wire dtype of all-reduce `step`.
pub fn wire(step: &Step) -> DType {
    step.kernel
        .wire()
        .expect("an all-reduce step has a wire dtype")
}

/// Fails if `grid` cannot carry a wire of `plan`.
fn carried(plan: &Plan, grid: Option<&dyn Sum>) -> Result<(), Error> {
    let Some(grid) = grid else {
        return Ok(());
    };
    for step in &plan.steps {
        if let Some(wire) = step.kernel.wire()
            && !grid.carries(wire)
        {
            return Err(Error::Wire(wire));
        }
    }
    Ok(())
}

/// Queues one crossing step on `grid`. False means host fallback.
pub fn grid_cross(step: &Step, from: u64, to: u64, grid: &mut dyn Sum) -> Result<bool, Error> {
    let (src, dst) = (step.reads[0], step.write);
    match step.kernel.name() {
        AllReduce::NAME => match (src.form.name(), dst.form.name()) {
            ("f32", "f32") => {
                grid.sum(from, to, dst.len, wire(step))?;
                Ok(true)
            }
            ("bf16", "bf16") => grid.sum_bf16(from, to, dst.len, wire(step)),
            _ => Ok(false),
        },
        AllGather::NAME => {
            let rows = step.kernel.sizes()[0];
            match (src.form.name(), dst.form.name()) {
                ("f32", "f32") => grid.gather(from, to, src.len, dst.len, rows),
                ("bf16", "bf16") => grid.gather_bf16(from, to, src.len, dst.len, rows),
                _ => Ok(false),
            }
        }
        ReduceScatter::NAME | GatherRows::NAME => {
            let bf16 = match (src.form.name(), dst.form.name()) {
                ("f32", "f32") => false,
                ("bf16", "bf16") => true,
                _ => return Ok(false),
            };
            let sizes = step.kernel.sizes();
            let is_rs = step.kernel.name() == ReduceScatter::NAME;
            let op = SliceOp {
                from,
                to,
                start: sizes[0],
                len: if is_rs { dst.len } else { src.len },
                total: if is_rs { sizes[1] } else { dst.len },
                wire: wire(step),
                bf16,
            };
            if is_rs {
                grid.reduce_scatter(op)
            } else {
                grid.gather_rows(op)
            }
        }
        _ => Ok(false),
    }
}

enum Inner {
    Plain(Box<dyn Run>),
    Device(Box<dyn RankRun>),
}

impl Inner {
    fn run(&self) -> &dyn Run {
        match self {
            Self::Plain(r) => r.as_ref(),
            Self::Device(r) => r.as_ref(),
        }
    }

    fn run_mut(&mut self) -> &mut dyn Run {
        match self {
            Self::Plain(r) => r.as_mut(),
            Self::Device(r) => r.as_mut(),
        }
    }
}

fn check_rank<T: Transport>(plan: &Plan, transport: &T) -> Result<(), Error> {
    let fits = plan.ranks.max(1) == transport.ranks() && plan.rank == transport.rank();
    if !fits {
        return Err(Error::RankMismatch {
            plan: plan.rank,
            plans: plan.ranks,
            rank: transport.rank(),
            ranks: transport.ranks(),
        });
    }
    Ok(())
}

/// One rank: its runner and its way to the others.
pub struct Rank<T: Transport> {
    runner: Inner,
    transport: T,
    /// A persistent grid that runs the sums, if given.
    grid: Option<Box<dyn Sum>>,
    /// Host-fallback gather steps cached for one `plan.id`.
    host_gathers: (u64, Vec<usize>),
    /// Whether an async `queue` launched grid sums not yet checked.
    queued_sums: bool,
}

impl<T: Transport> Drop for Rank<T> {
    fn drop(&mut self) {
        // Stop any live persistent grid before dropping device buffers.
        if let Some(grid) = &mut self.grid
            && grid.pause().is_err()
        {
            if let Inner::Device(dev) = &mut self.runner {
                dev.retain();
            }
            std::mem::forget(self.grid.take());
        }
    }
}

impl<T: Transport> Rank<T> {
    /// A runner for the transport's rank of `plan`.
    pub fn open(plan: Plan, settings: &Settings, transport: T) -> Result<Self, Error> {
        check_rank(&plan, &transport)?;
        crate::configure(settings);
        let mut plan = plan;
        let mut runner = None;
        for opener in crate::open::sorted() {
            crate::open::admit(opener, settings)?;
            if let Some(ranked) = opener.ranked {
                match ranked(plan, settings) {
                    Ok(run) => {
                        runner = Some(Inner::Device(run?));
                        break;
                    }
                    Err(back) => plan = *back,
                }
                continue;
            }
            match (opener.plain)(plan, settings) {
                Ok(run) => {
                    let mut run = run?;
                    if opener.reads {
                        run.base_mut().reads = settings.reads;
                    }
                    runner = Some(Inner::Plain(run));
                    break;
                }
                Err(back) => plan = *back,
            }
        }
        let runner = runner.expect("the host opener takes every plan");
        Ok(Self {
            runner,
            transport,
            grid: None,
            host_gathers: (0, Vec::new()),
            queued_sums: false,
        })
    }

    /// A ranked runner that sums on the device of `runner`.
    pub fn with_runner(runner: Box<dyn RankRun>, transport: T) -> Result<Self, Error> {
        check_rank(runner.plan(), &transport)?;
        let runner = Inner::Device(runner);
        Ok(Self {
            runner,
            transport,
            grid: None,
            host_gathers: (0, Vec::new()),
            queued_sums: false,
        })
    }

    /// Runs the sums through `grid` from now on.
    pub fn with_grid(mut self, grid: Option<Box<dyn Sum>>) -> Result<Self, Error> {
        carried(self.runner.run().plan(), grid.as_deref())?;
        self.grid = grid;
        Ok(self)
    }

    /// Whether sums run on the device.
    pub fn on_device(&self) -> bool {
        self.grid.is_some()
    }

    /// One crossing step through the persistent grid.
    fn grid_step(&mut self, i: usize, step: &Step) -> Result<bool, Error> {
        let at = |slot| self.runner.run().address(slot).ok_or(Error::Unaddressed(i));
        let (from, to) = (at(step.reads[0])?, at(step.write)?);
        let grid = self.grid.as_mut().expect("a grid");
        grid_cross(step, from, to, grid.as_mut())
    }

    /// Runs `steps` with crossing steps inside device graphs.
    fn submit_graphed(&mut self, steps: Range<usize>, wait: bool) -> Result<bool, Error> {
        let Inner::Device(dev) = &mut self.runner else {
            return Ok(false);
        };
        dev.refresh_with(self.grid.as_deref_mut())?;
        if !dev.can_graph(steps.clone()) {
            return Ok(false);
        }
        let plan_id = dev.plan().id;
        if self.host_gathers.0 != plan_id {
            self.host_gathers = (plan_id, Vec::new());
        }
        let mut from = steps.start;
        let mut used_grid = false;
        while from < steps.end {
            let next_host = self
                .host_gathers
                .1
                .iter()
                .copied()
                .find(|&at| at >= from && at < steps.end);
            let end = next_host.unwrap_or(steps.end);
            if from < end {
                let span = from..end;
                let has_cross = span
                    .clone()
                    .any(|i| self.runner.run().plan().steps[i].kernel.crosses());
                let Inner::Device(dev) = &mut self.runner else {
                    unreachable!()
                };
                let grid = self.grid.as_mut().expect("a grid");
                let sync = wait || next_host.is_some();
                let split = match dev.run_with(span, sync, has_cross, grid.as_mut()) {
                    Ok(s) => s,
                    Err(e) => {
                        if used_grid || has_cross || std::mem::take(&mut self.queued_sums) {
                            let _ = grid.check();
                        }
                        return Err(e);
                    }
                };
                if let Some(at) = split {
                    self.host_gathers.1.push(at);
                    self.host_gathers.1.sort_unstable();
                    self.host_gathers.1.dedup();
                    continue;
                }
                used_grid |= has_cross;
            }
            if let Some(at) = next_host {
                let step = self.runner.run().plan().steps[at].clone();
                if let Err(e) = self.host_cross(&step) {
                    if used_grid || std::mem::take(&mut self.queued_sums) {
                        let _ = self.grid.as_mut().expect("a grid").check();
                    }
                    return Err(e);
                }
                from = at + 1;
            } else {
                from = end;
            }
        }
        if !wait {
            self.queued_sums |= used_grid;
        } else if used_grid || std::mem::take(&mut self.queued_sums) {
            self.grid.as_mut().expect("a grid").check()?;
        }
        Ok(true)
    }

    /// Runs a plain span, pausing the grid on cold capture.
    fn run_span(&mut self, span: Range<usize>, wait: bool) -> Result<(), Error> {
        if let (Inner::Device(dev), Some(grid)) = (&mut self.runner, self.grid.as_deref_mut()) {
            return dev.run_with(span, wait, false, grid).map(|_| ());
        }
        match wait {
            true => self.runner.run_mut().submit(span),
            false => self.runner.run_mut().queue(span),
        }
    }

    /// Runs one crossing step over host transport.
    fn host_cross(&mut self, step: &Step) -> Result<(), Error> {
        match step.kernel.name() {
            AllGather::NAME => self.gather(step),
            GatherRows::NAME => self.gather_rows(step),
            ReduceScatter::NAME => {
                let start = step.kernel.sizes()[0];
                self.exchange_sum(step, "reduce_scatter", Some(start..start + step.write.len))
            }
            _ => self.exchange_sum(step, "all_reduce", None),
        }
    }

    /// A host sum or reduce-scatter. Profiling waits first.
    fn exchange_sum(
        &mut self,
        step: &Step,
        tag: &str,
        slice: Option<Range<usize>>,
    ) -> Result<(), Error> {
        let start = Instant::now();
        let part = self.runner.run().read(step.reads[0])?;
        let dtype = part.dtype();
        let mut at = self.lap(&format!("{tag}: read"), start);
        if self.base().profile.is_some() {
            self.transport.exchange(&[])?;
            at = self.lap(&format!("{tag}: wait"), at);
        }
        let parts = self.transport.exchange(part.bytes())?;
        at = self.lap(&format!("{tag}: transfer"), at);
        let elem = dtype.bytes();
        let parts: Vec<Vec<f32>> = parts
            .iter()
            .map(|p| {
                Tensor::from_bytes(vec![p.len() / elem], dtype, p)
                    .view()
                    .to_f32()
                    .expect("floats")
            })
            .collect();
        let wire = wire(step);
        let iter = parts.iter().map(Vec::as_slice);
        let sum = match slice {
            Some(range) => summed_slice(iter, range, |x| wire.round(x)),
            None => summed(iter, |x| wire.round(x)),
        };
        let sum = match step.write.form.name() {
            "bf16" => {
                let raw: Vec<u8> = sum
                    .into_iter()
                    .flat_map(|x| tessera_graph::Bf16::from(x).0.to_le_bytes())
                    .collect();
                Tensor::from_bytes(vec![step.write.len], DType::Bf16, &raw)
            }
            _ => Tensor::f32(vec![step.write.len], sum),
        };
        self.runner.run_mut().write(step.write, sum.view())?;
        self.lap(&format!("{tag}: sum"), at);
        self.lap(tag, start);
        Ok(())
    }

    /// A host gather of each rank's rows.
    fn gather(&mut self, step: &Step) -> Result<(), Error> {
        let start = Instant::now();
        let part = self.runner.run().read(step.reads[0])?;
        let parts = self.transport.exchange(part.bytes())?;
        let rows = step.kernel.sizes()[0];
        let whole = Tensor::from_bytes(vec![step.write.len], part.dtype(), &gathered(&parts, rows));
        self.runner.run_mut().write(step.write, whole.view())?;
        self.lap("all_gather", start);
        Ok(())
    }

    /// A host gather joining contiguous owned rows.
    fn gather_rows(&mut self, step: &Step) -> Result<(), Error> {
        let start = Instant::now();
        let part = self.runner.run().read(step.reads[0])?;
        let parts = self.transport.exchange(part.bytes())?;
        let whole = Tensor::from_bytes(vec![step.write.len], part.dtype(), &gathered_rows(&parts));
        self.runner.run_mut().write(step.write, whole.view())?;
        self.lap("gather_rows", start);
        Ok(())
    }

    /// Notes the seconds since `from` as `name`. Returns now.
    fn lap(&mut self, name: &str, from: Instant) -> Instant {
        let now = Instant::now();
        self.note(name, (now - from).as_secs_f64());
        now
    }
    /// Runs `steps`, omitting the trailing sync when `wait` is false.
    fn run_steps(&mut self, steps: Range<usize>, wait: bool) -> Result<(), Error> {
        let timed = self.base().profile.is_some();
        if let Some(grid) = &mut self.grid {
            grid.timing(timed);
        }
        if self.grid.as_ref().is_some_and(|g| g.capturable())
            && self.submit_graphed(steps.clone(), wait)?
        {
            if timed
                && wait
                && let Some(grid) = self.grid.as_mut()
                && let Some([waited, moved]) = grid.spent()?
            {
                self.note("all_reduce: wait", waited);
                self.note("all_reduce: transfer", moved);
            }
            return Ok(());
        }
        let mut from = steps.start;
        let mut sum_secs = 0.0f64;
        for i in steps.clone() {
            let step = &self.runner.run().plan().steps[i];
            if !step.kernel.crosses() {
                continue;
            }
            let step = step.clone();
            self.run_span(from..i, !(self.grid.is_some() && !timed))?;
            from = i + 1;
            let ran = if self.grid.is_some() {
                let start = timed.then(Instant::now);
                let ok = self.grid_step(i, &step)?;
                if ok
                    && let Some(t0) = start
                    && self.grid.as_ref().is_some_and(|g| g.capturable())
                    && let Inner::Device(dev) = &self.runner
                {
                    dev.finish_device()?;
                    sum_secs += t0.elapsed().as_secs_f64();
                }
                ok
            } else {
                false
            };
            if !ran {
                self.host_cross(&step)?;
            }
        }
        let crossed = from > steps.start;
        if !wait && self.grid.is_some() && !timed {
            self.queued_sums |= crossed;
            return self.run_span(from..steps.end, false);
        }
        self.run_span(from..steps.end, true)?;
        let need_check = crossed || std::mem::take(&mut self.queued_sums);
        let Some(grid) = self.grid.as_mut().filter(|_| need_check) else {
            return Ok(());
        };
        grid.check()?;
        if let Some([wait, moved]) = grid.spent()? {
            self.note("all_reduce: wait", wait);
            self.note("all_reduce: transfer", moved);
            self.note("all_reduce", wait + moved);
        } else if timed && sum_secs > 0.0 {
            self.note("all_reduce", sum_secs);
        }
        Ok(())
    }
}

impl<T: Transport> Run for Rank<T> {
    fn base(&self) -> &Base {
        self.runner.run().base()
    }

    fn base_mut(&mut self) -> &mut Base {
        self.runner.run_mut().base_mut()
    }

    fn replan(&mut self, plan: &Plan) -> Result<(), Error> {
        carried(plan, self.grid.as_deref())?;
        match &mut self.runner {
            Inner::Device(dev) => dev.replan_with(plan, self.grid.as_deref_mut()),
            Inner::Plain(r) => r.replan(plan),
        }
    }

    fn gather(&mut self, plan: &Plan, jobs: &mut Vec<crate::kernels::Pending>) {
        self.runner.run_mut().gather(plan, jobs)
    }

    fn build(&mut self, jobs: Vec<crate::kernels::Pending>) -> Result<(), Error> {
        if let Some(grid) = &mut self.grid {
            grid.pause()?;
        }
        self.runner.run_mut().build(jobs)
    }

    fn stage_weights(&mut self, plan: &Plan) -> Result<(), Error> {
        if let Some(grid) = &mut self.grid {
            let _ = grid.pause();
        }
        self.runner.run_mut().stage_weights(plan)
    }

    fn upload_weight(
        &mut self,
        weight: u32,
        slot: tessera_lower::Slot,
        bytes: &[u8],
    ) -> Result<(), Error> {
        self.runner.run_mut().upload_weight(weight, slot, bytes)
    }

    fn download_kept_pages(&mut self, p: &[u32], g: usize, dst: &mut [u8]) -> Result<bool, Error> {
        self.runner.run_mut().download_kept_pages(p, g, dst)
    }

    fn upload_kept_pages(&mut self, p: &[u32], g: usize, src: &[u8]) -> Result<bool, Error> {
        self.runner.run_mut().upload_kept_pages(p, g, src)
    }

    fn open_host_kv(&mut self, pages: usize, page: usize, by: Backed) -> Result<HostPool, Error> {
        if let Some(grid) = &mut self.grid {
            let _ = grid.pause();
        }
        self.runner.run_mut().open_host_kv(pages, page, by)
    }

    fn move_kv_pages(&mut self, kind: Move, pairs: &[(u32, u32)]) -> Result<bool, Error> {
        self.runner.run_mut().move_kv_pages(kind, pairs)
    }

    fn copy_state(&mut self, slot: u32, snap: u32, save: bool) -> Result<bool, Error> {
        self.runner.run_mut().copy_state(slot, snap, save)
    }

    fn restore_state(&mut self, dst_slot: u32, src_slot: u32, snap: u32) -> Result<bool, Error> {
        self.runner
            .run_mut()
            .restore_state(dst_slot, src_slot, snap)
    }

    fn clear_state_snaps(&mut self, slot: u32) {
        self.runner.run_mut().clear_state_snaps(slot)
    }

    /// Runs these steps. Sums wait for every rank.
    fn submit(&mut self, steps: Range<usize>) -> Result<(), Error> {
        self.run_steps(steps, true)
    }

    /// Queues steps without trailing sync when using a device grid.
    fn queue(&mut self, steps: Range<usize>) -> Result<(), Error> {
        self.run_steps(steps, false)
    }

    fn check_ready(&self) -> Result<(), Error> {
        self.runner.run().check_ready()
    }

    fn address(&self, slot: tessera_lower::Slot) -> Option<u64> {
        self.runner.run().address(slot)
    }

    fn copy_from(
        &mut self,
        dst: tessera_lower::Slot,
        dst_byte_off: usize,
        src_addr: u64,
        bytes: usize,
    ) -> Result<(), Error> {
        self.runner
            .run_mut()
            .copy_from(dst, dst_byte_off, src_addr, bytes)
    }

    fn launching(&mut self, how: Launching) {
        if let Some(grid) = &mut self.grid {
            let _ = grid.pause();
        }
        self.runner.run_mut().launching(how)
    }

    fn knobs(&mut self, knobs: &tessera_lower::Knobs, chip: &str) {
        self.runner.run_mut().knobs(knobs, chip)
    }

    fn persist(&mut self, grid: Box<dyn crate::Grid>) -> Result<(), Error> {
        self.runner.run_mut().persist(grid)
    }

    fn profiling(&mut self, on: bool) {
        self.runner.run_mut().profiling(on)
    }

    fn take_profile(&mut self) -> Option<crate::Profile> {
        self.runner.run_mut().take_profile()
    }

    fn repeat(&mut self, step: usize, times: usize) -> Result<f64, Error> {
        if self.runner.run().plan().steps[step].kernel.crosses() {
            let start = Instant::now();
            for _ in 0..times {
                self.submit(step..step + 1)?;
            }
            return Ok(start.elapsed().as_secs_f64() / times.max(1) as f64);
        }
        self.runner.run_mut().repeat(step, times)
    }

    fn refresh(&mut self) -> Result<Vec<crate::Reload>, Error> {
        self.runner.run_mut().refresh()
    }

    fn dump(&self) -> Result<Vec<std::path::PathBuf>, Error> {
        self.runner.run().dump()
    }

    fn marks(&mut self, step: usize) -> Result<Option<crate::Marks>, Error> {
        self.runner.run_mut().marks(step)
    }

    fn step_attrs(&self, step: usize) -> Option<tessera_gpukit::device::KernelAttrs> {
        self.runner.run().step_attrs(step)
    }

    fn clocked(&mut self, steps: Range<usize>) -> Result<Option<f64>, Error> {
        let has_cross = steps
            .clone()
            .any(|i| self.runner.run().plan().steps[i].kernel.crosses());
        if !has_cross {
            return self.runner.run_mut().clocked(steps);
        }
        self.submit(steps).map(|_| None)
    }

    fn device(&self) -> String {
        self.runner.run().device()
    }

    fn compiled(&self) -> (usize, usize) {
        self.runner.run().compiled()
    }

    fn platform(&self) -> Platform {
        self.runner.run().platform()
    }

    fn precision(&self) -> Precision {
        self.runner.run().precision()
    }
}
