//! Work every backend's plan runner does.

use crate::held::Held;
use crate::profile::Profile;
use crate::{Backed, Error, HostPool};
use std::collections::HashMap;
use std::fmt;
use std::ops::Range;
use std::path::PathBuf;
use std::sync::OnceLock;
use tessera_codegen::Precision;
use tessera_engine_settings::{Memory, Reads};
use tessera_gpukit::Platform;
use tessera_graph::DimName;
use tessera_kv::{Move, PageCopy};
use tessera_lower::form::{F32_FORM, Load};
use tessera_lower::{
    Arg, Extent, Filed, Launch, Launching, Loaded, Plan, Shape, Share, Slot, Weight,
};
use tessera_mem::{Tensor, View, copy};

/// State every runner keeps: a plan, its buffers and sizes.
#[derive(Default)]
pub struct Base {
    pub(crate) plan: Plan,
    pub(crate) held: Held,
    /// Runtime dimensions, as last bound.
    pub(crate) bound: HashMap<DimName, u32>,
    /// Each step's launches before binding, built once.
    launches: Vec<OnceLock<Vec<Launch>>>,
    /// The most bytes a plan may use. `None` checks nothing.
    pub(crate) budget: Option<u64>,
    /// Bytes the runner holds beside the plan's buffers.
    pub(crate) beside: u64,
    /// Whether weights past the budget may page from the host.
    pub(crate) streams: bool,
    /// Cold experts copy to VRAM ahead of their reader.
    pub(crate) stages: bool,
    /// Set once a sum transport shares the host bus.
    pub(crate) shared_bus: bool,
    /// Seconds per step kernel, while profiling.
    pub(crate) profile: Option<Profile>,
    pub(crate) reads: Reads,
    /// Alternate-plan whole weight slots filled alongside the base plan.
    pub(crate) extra_weights: Vec<Loaded>,
    /// Per-slot host snapshots of recurrent kept state.
    pub(crate) state_snaps: Vec<Vec<u8>>,
}

/// Byte slices of `slot`'s recurrent kept buffers and total bytes.
pub(crate) fn recurrent_slices(plan: &Plan, slot: u32) -> (Vec<(Slot, usize, usize)>, usize) {
    let mut slices = Vec::new();
    let mut total = 0usize;
    for (&(_, s), info) in plan.kept.iter().zip(&plan.kept_info) {
        if info.context == 1 && slot < info.slots {
            let (w, off) = (
                info.width as usize,
                s.form.offset(slot as usize * info.width as usize),
            );
            let len = s.form.bytes(w);
            if len > 0 {
                slices.push((s, off, len));
                total += len;
            }
        }
    }
    (slices, total)
}

impl Base {
    /// Empty, with the plan budget `memory` gives on `platform`.
    pub(crate) fn new(memory: Memory, platform: &Platform) -> Self {
        // Discrete GPUs keep a tenth spare.
        let budget = match memory {
            Memory::Off => None,
            Memory::Bytes(bytes) => Some(bytes),
            Memory::Device if platform.memory == 0 => None,
            Memory::Device if platform.integrated => Some(platform.memory),
            Memory::Device => Some(platform.memory - platform.memory / 10),
        };
        Self {
            budget,
            ..Self::default()
        }
    }

    /// Extends a device-derived budget with external carveout bytes.
    pub(crate) fn extend_budget(&mut self, extra: u64) {
        if let Some(budget) = &mut self.budget {
            *budget = budget.saturating_add(extra);
        }
    }

    /// Memory budget in bytes, if bounded.
    pub fn budget(&self) -> Option<u64> {
        self.budget
    }

    /// Budget bytes in use: the plan and the expert cache.
    pub fn planned(&self) -> u64 {
        let buffers: u64 = self.plan.buffers.iter().map(|b| *b as u64).sum();
        buffers + self.beside
    }

    /// Whether `weight` has a staged whole slot.
    pub fn has_extra_weight(&self, weight: u32) -> bool {
        self.extra_weights.iter().any(|l| l.weight == weight)
    }

    /// Records weight slots of `plan` absent from `self.plan`.
    pub(crate) fn record_extra_weights(&mut self, plan: &Plan) {
        for &l in &plan.weights {
            let present = self.plan.weights.iter().any(|b| {
                b.weight == l.weight && b.part == l.part && b.slot.bytes() == l.slot.bytes()
            });
            let dup = self.extra_weights.iter().any(|e| {
                e.weight == l.weight && e.part == l.part && e.slot.bytes() == l.slot.bytes()
            });
            if !present && !dup {
                self.extra_weights.push(l);
            }
        }
    }

    /// Takes `plan` as the one to run.
    pub(crate) fn adopt(&mut self, plan: &Plan) {
        self.plan = plan.clone();
        self.launches = (0..plan.steps.len()).map(|_| OnceLock::new()).collect();
    }

    /// Swaps in a saved plan and its cached launches.
    pub(crate) fn swap(&mut self, plan: &mut Plan, launches: &mut Vec<OnceLock<Vec<Launch>>>) {
        std::mem::swap(&mut self.plan, plan);
        std::mem::swap(&mut self.launches, launches);
    }

    /// Whether `plan` is new here. Plans over several zones fail.
    pub(crate) fn fresh(&self, plan: &Plan) -> Result<bool, Error> {
        self.fresh_with(plan, 0)
    }

    /// Checks `plan`'s zone and memory budget with `extra` bytes.
    pub(crate) fn validate(&self, plan: &Plan, extra: u64) -> Result<(), Error> {
        if plan.zoned() {
            return Err(Error::Zones);
        }
        let planned: u64 = plan.buffers.iter().map(|b| *b as u64).sum::<u64>() + extra;
        if let Some(budget) = self.budget
            && planned > budget
        {
            return Err(Error::OverBudget { planned, budget });
        }
        Ok(())
    }

    /// As `fresh`, counting `extra` bytes held beside `plan`'s buffers.
    pub(crate) fn fresh_with(&self, plan: &Plan, extra: u64) -> Result<bool, Error> {
        if plan.id != 0 && plan.id == self.plan.id {
            return Ok(false);
        }
        self.validate(plan, extra)?;
        Ok(true)
    }

    /// Each launch of a step, its runtime sizes filled in.
    pub(crate) fn launches(&self, step: usize) -> Result<Vec<Launch>, Error> {
        let size = |name| self.bound.get(&name).copied();
        let bound = |l: &Launch| {
            l.clone()
                .bound(&size)
                .ok_or(Error::from(tessera_lower::Error::Unbound))
        };
        let unbound = self.launches[step].get_or_init(|| self.plan.steps[step].launches());
        unbound.iter().map(bound).collect()
    }

    /// Runtime dimensions referenced by `steps`, sorted and unique.
    pub(crate) fn step_dims(&self, steps: Range<usize>) -> Vec<DimName> {
        let mut dims = Vec::new();
        for step in steps {
            let unbound = self.launches[step].get_or_init(|| self.plan.steps[step].launches());
            for launch in unbound {
                for arg in &launch.args {
                    if let Arg::Size(Extent::Dim { name, .. })
                    | Arg::Buffer(_, Extent::Dim { name, .. }) = *arg
                    {
                        dims.push(name);
                    }
                }
                if let Shape::Runtime(Extent::Dim { name, .. }) = launch.shape {
                    dims.push(name);
                }
            }
        }
        dims.sort_unstable();
        dims.dedup();
        dims
    }
}

/// Groups and threads for a line of `count` threads.
pub(crate) fn line(count: usize) -> (usize, usize) {
    let threads = count.clamp(1, 256);
    (count.div_ceil(threads), threads)
}

/// The effect of a kernel file's last change.
#[derive(Clone, Debug, PartialEq)]
pub enum Outcome {
    /// Its kernel runs in place of the planned one.
    Loaded,
    /// The planned kernel runs again.
    Planned,
    /// It did not compile. The kernel before it still runs.
    Failed(String),
}

/// A kernel file whose change altered what runs.
#[derive(Clone, Debug, PartialEq)]
pub struct Reload {
    pub path: PathBuf,
    pub outcome: Outcome,
}

impl fmt::Display for Reload {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let path = self.path.display();
        match &self.outcome {
            Outcome::Loaded => write!(f, "{path}: loaded"),
            Outcome::Planned => write!(f, "{path}: planned kernel"),
            Outcome::Failed(why) => write!(f, "{path}: {why}"),
        }
    }
}

/// Per-page byte stride when `bytes` divides evenly across `count`.
fn page_stride(bytes: usize, count: usize) -> Result<Option<usize>, ()> {
    let Some(stride) = bytes.checked_div(count) else {
        return Ok(None);
    };
    (stride * count == bytes).then_some(Some(stride)).ok_or(())
}

/// Declares one-line default trait methods on `Run`.
macro_rules! run_defaults {
    ($(fn $name:ident(&$s:ident $(, $a:ident: $t:ty)*) $(-> $ret:ty)? { $($body:tt)* })*) => {
        $(fn $name(&$s $(, $a: $t)*) $(-> $ret)? { $($body)* })*
    };
    (mut $(fn $name:ident(&mut $s:ident $(, $a:ident: $t:ty)*) $(-> $ret:ty)? { $($body:tt)* })*) => {
        $(fn $name(&mut $s $(, $a: $t)*) $(-> $ret)? { $($body)* })*
    };
}

/// A plan with its buffers allocated and kernels compiled.
pub trait Run {
    fn base(&self) -> &Base;
    fn base_mut(&mut self) -> &mut Base;
    run_defaults! {
        fn plan(&self) -> &Plan { &self.base().plan }
        fn held(&self) -> &Held { &self.base().held }
        fn kept_page_meta(&self, page: usize) -> Option<Vec<(u32, u32, usize, &'static str)>> { Held::kept_page_meta(self.plan(), page) }
        fn dump(&self) -> Result<Vec<PathBuf>, Error> { Ok(Vec::new()) }
        fn step_attrs(&self, _step: usize) -> Option<tessera_gpukit::device::KernelAttrs> { None }
        fn address(&self, _slot: Slot) -> Option<u64> { None }
        fn compiled(&self) -> (usize, usize) { (0, 0) }
        fn check_ready(&self) -> Result<(), Error> { Ok(()) }
        fn can_sample_rows(&self) -> bool { false }
    }
    run_defaults! {
        mut
        fn held_mut(&mut self) -> &mut Held { &mut self.base_mut().held }
        fn open_host_kv(&mut self, _n: usize, _page: usize, _by: Backed) -> Result<HostPool, Error> { Ok(HostPool::None) }
        fn move_kv_pages(&mut self, _kind: Move, _pairs: &[(u32, u32)]) -> Result<bool, Error> { Ok(false) }
        fn stage_weights(&mut self, _plan: &Plan) -> Result<(), Error> { Ok(()) }
        fn bind(&mut self, name: DimName, value: u32) { self.base_mut().bound.insert(name, value); }
        fn queue(&mut self, steps: Range<usize>) -> Result<(), Error> { self.submit(steps) }
        fn refresh(&mut self) -> Result<Vec<Reload>, Error> { Ok(Vec::new()) }
        fn marks(&mut self, _step: usize) -> Result<Option<crate::Marks>, Error> { Ok(None) }
        fn clocked(&mut self, steps: Range<usize>) -> Result<Option<f64>, Error> { self.submit(steps).map(|_| None) }
        fn copy_from(&mut self, _d: Slot, _o: usize, _s: u64, _b: usize) -> Result<(), Error> { Err(Error::Unaddressed(0)) }
        fn launching(&mut self, _l: Launching) {}
        fn persist(&mut self, _grid: Box<dyn crate::Grid>) -> Result<(), Error> { Err(Error::NoGrids) }
        fn profiling(&mut self, on: bool) { self.base_mut().profile = on.then(Profile::default); }
        fn take_profile(&mut self) -> Option<Profile> { self.base_mut().profile.as_mut().map(std::mem::take) }
        fn note(&mut self, name: &str, s: f64) { if let Some(p) = self.base_mut().profile.as_mut() { p.add(name, s); } }
        fn note_step(&mut self, i: usize, s: f64) { let b = self.base_mut(); if let Some(p) = b.profile.as_mut() { p.step(&b.plan.steps[i], s); } }
        fn sample_rows(&mut self, _s: Slot, _v: usize, _p: &[crate::SampleRow]) -> Result<Option<Vec<u32>>, Error> { Ok(None) }
    }

    /// Downloads `p` physical KV pages packed into `dst`.
    fn download_kept_pages(&mut self, p: &[u32], g: usize, dst: &mut [u8]) -> Result<bool, Error> {
        self.check_ready()?;
        let Ok(Some(stride)) = page_stride(dst.len(), p.len()) else {
            return Ok(p.is_empty() && dst.is_empty());
        };
        let plan = self.plan().clone();
        for (&id, chunk) in p.iter().zip(dst.chunks_exact_mut(stride)) {
            if !self.held().download_page(&plan, id, g, chunk)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Uploads `p` physical KV pages packed in `src`.
    fn upload_kept_pages(&mut self, p: &[u32], g: usize, src: &[u8]) -> Result<bool, Error> {
        self.check_ready()?;
        let Ok(Some(stride)) = page_stride(src.len(), p.len()) else {
            return Ok(p.is_empty() && src.is_empty());
        };
        let plan = self.plan().clone();
        for (&id, chunk) in p.iter().zip(src.chunks_exact(stride)) {
            if !self.held_mut().upload_page(&plan, id, g, chunk)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Copies leading rows of shared KV pages.
    fn copy_kept_pages(
        &mut self,
        g: usize,
        cs: &[PageCopy],
        sp: Option<bool>,
    ) -> Result<bool, Error> {
        self.check_ready()?;
        let (plan, mut tmp) = (self.plan().clone(), Vec::new());
        for &c in cs {
            if c.rows == 0 || c.rows > g || c.from == c.to {
                continue;
            }
            for (&(_, s), info) in plan.kept.iter().zip(&plan.kept_info) {
                if info.context <= 1
                    || info.page_rows as usize != g
                    || sp.is_some_and(|w| info.sparse != w)
                {
                    continue;
                }
                let (pe, ce) = (g * info.width as usize, c.rows * info.width as usize);
                let (sb, db) = (c.from as usize * pe, c.to as usize * pe);
                let (so, do_, cl) = (s.form.offset(sb), s.form.offset(db), s.form.bytes(ce));
                let ok = cl > 0
                    && s.form.offset(sb + ce) == so + cl
                    && s.form.offset(db + ce) == do_ + cl;
                let len = if ok { cl } else { s.form.bytes(pe) };
                if so + len > self.held().span(s) || do_ + len > self.held().span(s) {
                    return Ok(false);
                }
                if let Some(base) = self.address(s) {
                    self.copy_from(s, do_, base + so as u64, len)?;
                } else if let Some(buf) = self.held_mut().mapped_slot(s) {
                    buf.copy_within(so..so + len, do_);
                } else {
                    tmp.resize(len, 0);
                    self.held().download(s, so, &mut tmp)?;
                    self.held_mut().upload_at(s, do_, &tmp)?;
                }
            }
        }
        Ok(true)
    }

    /// Saves (`save`) or restores `slot`'s recurrent kept state.
    fn copy_state(&mut self, slot: u32, save: bool) -> Result<bool, Error> {
        self.check_ready()?;
        let (slices, total) = recurrent_slices(self.plan(), slot);
        if total == 0 {
            return Ok(true);
        }
        let idx = slot as usize;
        if save {
            let (mut buf, mut at) = (vec![0u8; total], 0);
            for (s, off, len) in slices {
                self.held().download(s, off, &mut buf[at..at + len])?;
                at += len;
            }
            let snaps = &mut self.base_mut().state_snaps;
            if snaps.len() <= idx {
                snaps.resize_with(idx + 1, Vec::new);
            }
            snaps[idx] = buf;
            return Ok(true);
        }
        let Some(buf) = self
            .base()
            .state_snaps
            .get(idx)
            .filter(|b| b.len() == total)
            .cloned()
        else {
            return Ok(false);
        };
        let mut at = 0;
        for (s, off, len) in slices {
            self.held_mut().upload_at(s, off, &buf[at..at + len])?;
            at += len;
        }
        Ok(true)
    }

    fn replan(&mut self, plan: &Plan) -> Result<(), Error>;
    fn submit(&mut self, steps: Range<usize>) -> Result<(), Error>;
    fn repeat(&mut self, step: usize, times: usize) -> Result<f64, Error>;
    fn device(&self) -> String;
    fn platform(&self) -> Platform;
    fn precision(&self) -> Precision;

    /// This rank's part of weight `weight`, if it is split.
    fn share<'a>(&self, weight: u32, data: View<'a>) -> Result<View<'a>, Error> {
        let loaded = self.plan().weights.iter().find(|l| l.weight == weight);
        let Some(share) = loaded.and_then(|l| l.share) else {
            return Ok(data);
        };
        Ok(data.slice(share.axis as usize, share.first, share.count))
    }

    /// Uploads packed bytes for `weight` into `slot`.
    fn upload_weight(&mut self, _weight: u32, slot: Slot, bytes: &[u8]) -> Result<(), Error> {
        self.check_ready()?;
        self.held_mut().upload(slot, bytes)
    }

    /// Uploads a weight as stored, widened where a slot differs.
    fn load_weight(&mut self, weight: u32, w: &Weight) -> Result<(), Error> {
        self.check_ready()?;
        let has_extra = self.base().has_extra_weight(weight);
        let (form, bytes) = match w {
            Weight::Floats(t) => return self.load(weight, t.view()),
            Weight::Packed(form, bytes) => (form, bytes),
            Weight::Filed(form, file) => {
                if !has_extra && filed(self, weight, *form, file.as_ref())? {
                    return Ok(());
                }
                let reads = self.base().reads;
                let read = w.held(reads).map_err(|e| Error::WeightRead(weight, e))?;
                return self.load_weight(weight, &read.expect("a filed weight"));
            }
        };
        let loaded: Vec<Loaded> = (self.plan().weights.iter())
            .filter(|l| l.weight == weight)
            .copied()
            .collect();
        if loaded.iter().any(|l| l.part.is_some()) {
            parts(self, weight, *form, bytes, &loaded)?;
        } else {
            // A file stored whole loads into other forms decoded.
            let whole = form.split(bytes).is_some();
            // Bytes a reader already cut fill the slot.
            let cut = loaded
                .first()
                .is_some_and(|l| fits_slot(*form, l.slot, bytes));
            let shared = loaded
                .first()
                .filter(|_| !cut)
                .and_then(|l| l.share.map(|s| (l.slot, s)));
            let part = match shared {
                None => None,
                Some((slot, share)) => {
                    if !whole && !fits_whole(*form, slot, share, bytes) {
                        let form = form.name();
                        return Err(Error::WeightSize { weight, form });
                    }
                    match share.slice(*form, bytes, slot.len) {
                        Some(part) => Some(part),
                        // Decoding into the same form would round it twice.
                        None if loaded.iter().any(|l| l.slot.form.name() == form.name()) => {
                            let (form, why) = (form.name(), "a share cuts its blocks");
                            return Err(Error::WeightParts { weight, form, why });
                        }
                        None => {
                            unpacked(self, weight, *form, bytes, share)?;
                            if has_extra {
                                load_extra_packed(self, weight, *form, bytes)?;
                            }
                            return Ok(());
                        }
                    }
                }
            };
            let slice_bytes = part.as_deref().unwrap_or(bytes);
            for l in &loaded {
                let slot = l.slot;
                let same = slot.form.name() == form.name();
                if !same && !slot.form.packs() {
                    let (form, into) = (form.name(), slot.form.name());
                    return Err(Error::WeightInto { weight, form, into });
                }
                if !whole && !fits_slot(*form, slot, slice_bytes) {
                    let form = form.name();
                    return Err(Error::WeightSize { weight, form });
                }
            }
            for l in loaded {
                let slot = l.slot;
                if slot.form.name() == form.name() {
                    self.upload_weight(weight, slot, slice_bytes)?;
                    continue;
                }
                let floats = form.unpack_all(slice_bytes);
                self.write(slot, Tensor::f32(vec![slot.len], floats).view())?;
            }
        }
        if has_extra {
            load_extra_packed(self, weight, *form, bytes)?;
        }
        Ok(())
    }

    /// Uploads one weight already in its form's bytes.
    fn load_packed(&mut self, weight: u32, bytes: &[u8]) -> Result<(), Error> {
        self.check_ready()?;
        let slots: Vec<Slot> = (self.plan().weights.iter())
            .filter(|l| l.weight == weight)
            .map(|l| l.slot)
            .collect();
        for slot in &slots {
            if !fits_slot(slot.form, *slot, bytes) {
                return Err(Error::WeightSize {
                    weight,
                    form: slot.form.name(),
                });
            }
        }
        for slot in slots {
            self.upload_weight(weight, slot, bytes)?;
        }
        Ok(())
    }

    /// A plain slot copies. Any other packs through its form.
    fn write(&mut self, slot: Slot, src: View) -> Result<(), Error> {
        self.check_ready()?;
        let plain = slot.form.block() == 1
            && src.dtype() == slot.form.dtype()
            && slot.form.bytes(1) == src.dtype().bytes();
        if plain {
            return Ok(copy(src, &mut self.held_mut().view_mut(slot))?);
        }
        let packed = slot.form.pack(&src.to_f32()?);
        self.held_mut().upload(slot, &packed)
    }

    /// The slot's values on the host, as one row.
    fn read(&self, slot: Slot) -> Result<Tensor, Error> {
        self.check_ready()?;
        if !slot.form.narrow() {
            return Ok(self.held().view(slot).to_tensor()?);
        }
        let bytes = self.held().bytes(slot)?;
        Ok(Tensor::f32(vec![slot.len], slot.form.unpack_all(&bytes)))
    }

    fn ids(&self, slot: Slot) -> Result<Vec<u32>, Error> {
        self.check_ready()?;
        Ok(self.held().view(slot).to_u32()?)
    }

    fn bind_all(&mut self, sizes: &[(DimName, u32)]) {
        for (name, value) in sizes {
            self.bind(*name, *value);
        }
    }

    /// Uploads one graph weight, or this rank's slice.
    fn load(&mut self, weight: u32, data: View) -> Result<(), Error> {
        self.check_ready()?;
        let split = |l: &Loaded| l.weight == weight && l.part.is_some();
        if self.plan().weights.iter().any(split) {
            let (form, why) = ("floats", "a split weight takes its file");
            return Err(Error::WeightParts { weight, form, why });
        }
        let cut = self.share(weight, data.clone())?;
        let slots: Vec<Slot> = (self.plan().weights.iter())
            .filter(|l| l.weight == weight)
            .map(|l| l.slot)
            .collect();
        for slot in slots {
            if slot.len != cut.len() {
                return Err(Error::WeightLen(weight));
            }
            self.write(slot, cut.clone())?;
        }
        let extra: Vec<Loaded> = (self.base().extra_weights.iter())
            .filter(|l| l.weight == weight)
            .copied()
            .collect();
        for l in extra {
            if l.part.is_some() {
                let (form, why) = ("floats", "a split weight takes its file");
                return Err(Error::WeightParts { weight, form, why });
            }
            if l.slot.len != data.len() {
                return Err(Error::WeightLen(weight));
            }
            let packed = l.slot.form.pack(&data.to_f32()?);
            self.held_mut().upload_held(weight, None, &packed)?;
        }
        Ok(())
    }

    fn feed(&mut self, inputs: &[View]) -> Result<(), Error> {
        self.check_ready()?;
        let slots = self.plan().inputs.clone();
        if inputs.len() != slots.len() {
            return Err(Error::InputCount);
        }
        for (at, (slot, input)) in slots.into_iter().zip(inputs).enumerate() {
            if input.len() != slot.len || input.dtype() != slot.form.dtype() {
                return Err(Error::InputShape(at));
            }
            self.write(slot, input.clone())?;
        }
        Ok(())
    }

    /// Runs every step as one submission. Outputs come back shaped.
    fn run(&mut self, inputs: &[View]) -> Result<Vec<Tensor>, Error> {
        self.feed(inputs)?;
        self.submit(0..self.plan().steps.len())?;
        let outputs = self.plan().outputs.iter();
        let shaped = |o: &tessera_lower::Output| Ok(self.read(o.slot)?.reshaped(o.shape.clone()));
        outputs.map(shaped).collect()
    }

    /// Runs step by step. Returns each step's seconds.
    fn run_timed(&mut self, inputs: &[View]) -> Result<Vec<f64>, Error> {
        self.feed(inputs)?;
        let steps = 0..self.plan().steps.len();
        steps.map(|i| self.repeat(i, 1)).collect()
    }
}

/// Whether `bytes` match `slot`'s form and packed shape.
fn fits_slot(form: &dyn Load, slot: Slot, bytes: &[u8]) -> bool {
    let (axes, dims) = slot.axes();
    form.fits_shape(&axes[..dims], bytes)
}

/// Whether `bytes` match the whole unsliced weight for `slot`.
fn fits_whole(form: &dyn Load, slot: Slot, share: Share, bytes: &[u8]) -> bool {
    share
        .whole_axes(slot)
        .is_some_and(|(axes, dims)| form.fits_shape(&axes[..dims], bytes))
}

/// Reads a file's bytes into slots of its form.
fn filed<R: Run + ?Sized>(
    r: &mut R,
    weight: u32,
    form: &dyn Load,
    file: &dyn Filed,
) -> Result<bool, Error> {
    if form.checks_bytes() {
        return Ok(false);
    }
    let loaded: Vec<Loaded> = (r.plan().weights.iter())
        .filter(|l| l.weight == weight)
        .copied()
        .collect();
    let plain = |l: &Loaded| {
        let slot = l.slot;
        let whole = l.part.is_none() && l.share.is_none();
        whole && slot.form.name() == form.name() && form.fits_size(slot.len, file.bytes())
    };
    let Some((first, rest)) = loaded.split_first() else {
        return Ok(true);
    };
    if !loaded.iter().all(plain) {
        return Ok(false);
    }
    let reads = r.base().reads;
    let Some(into) = r.held_mut().mapped_slot(first.slot) else {
        return Ok(false);
    };
    let len = file.bytes();
    file.read(&mut into[..len], reads)
        .map_err(|e| Error::WeightRead(weight, e))?;
    if rest.is_empty() {
        return Ok(true);
    }
    let bytes = r.held().bytes(first.slot)?;
    for l in rest {
        r.held_mut().upload(l.slot, &bytes[..len])?;
    }
    Ok(true)
}

/// A split the form cannot cut, decoded before the cut.
fn unpacked<R: Run + ?Sized>(
    r: &mut R,
    weight: u32,
    form: &dyn Load,
    bytes: &[u8],
    share: Share,
) -> Result<(), Error> {
    let all = form.unpack_all(bytes);
    let outer = all.len() / (share.whole * share.inner).max(1);
    let floats = Tensor::f32(vec![outer, share.whole, share.inner], all);
    let part = floats.view().slice(1, share.first, share.count);
    let slots: Vec<Slot> = (r.plan().weights.iter())
        .filter(|l| l.weight == weight)
        .map(|l| l.slot)
        .collect();
    for slot in slots {
        if !slot.form.packs() {
            let (form, axis) = (form.name(), share.axis);
            return Err(Error::WeightSplit { weight, form, axis });
        }
        r.write(slot, part.clone())?;
    }
    Ok(())
}

/// Uploads whole bytes into staged alternate-plan slots for `weight`.
fn load_extra_packed<R: Run + ?Sized>(
    r: &mut R,
    weight: u32,
    form: &'static dyn Load,
    bytes: &[u8],
) -> Result<(), Error> {
    let extra: Vec<Loaded> = r
        .base()
        .extra_weights
        .iter()
        .filter(|l| l.weight == weight)
        .copied()
        .collect();
    if extra.is_empty() {
        return Ok(());
    }
    if extra.iter().any(|l| l.part.is_some()) {
        return upload_parts(r, weight, form, bytes, &extra, true);
    }
    for l in extra {
        let slot = l.slot;
        if slot.form.name() == form.name() {
            if form.bytes(slot.len) != bytes.len() {
                return Err(Error::WeightSize {
                    weight,
                    form: form.name(),
                });
            }
            r.held_mut().upload_held(weight, None, bytes)?;
        } else if !slot.form.packs() {
            return Err(Error::WeightInto {
                weight,
                form: form.name(),
                into: slot.form.name(),
            });
        } else {
            let floats = form.unpack_all(bytes);
            if floats.len() != slot.len {
                return Err(Error::WeightSize {
                    weight,
                    form: form.name(),
                });
            }
            r.held_mut()
                .upload_held(weight, None, &slot.form.pack(&floats))?;
        }
    }
    Ok(())
}

/// A file stored whole, split into its parts' slots.
fn parts<R: Run + ?Sized>(
    r: &mut R,
    weight: u32,
    form: &'static dyn Load,
    bytes: &[u8],
    loaded: &[Loaded],
) -> Result<(), Error> {
    upload_parts(r, weight, form, bytes, loaded, false)
}

fn upload_parts<R: Run + ?Sized>(
    r: &mut R,
    weight: u32,
    form: &'static dyn Load,
    bytes: &[u8],
    loaded: &[Loaded],
    held: bool,
) -> Result<(), Error> {
    let what = |why: &'static str| Error::WeightParts {
        weight,
        form: form.name(),
        why,
    };
    let split = form.split(bytes).ok_or_else(|| what("no parts"))?;
    let codes = form.codes().ok_or_else(|| what("no codes"))?;
    for l in loaded {
        let at = l.part.ok_or_else(|| what("a whole slot beside parts"))? as usize;
        let into: &dyn Load = if at == 0 { codes } else { F32_FORM };
        let data = match (!held).then_some(l.share).flatten() {
            Some(share) => share
                .slice(into, &split[at], l.slot.len)
                .ok_or_else(|| what("an uneven cut"))?,
            None => split[at].clone(),
        };
        let ok = if held {
            into.bytes(l.slot.len) == data.len()
        } else {
            fits_slot(into, l.slot, &data)
        };
        if !ok || l.slot.form.name() != into.name() {
            return Err(Error::WeightSize {
                weight,
                form: into.name(),
            });
        }
        match held {
            true => r.held_mut().upload_held(weight, l.part, &data)?,
            false => r.held_mut().upload(l.slot, &data)?,
        }
    }
    Ok(())
}
