//! The kernel trait: what a plan step launches.

use crate::abi::{Arg, Launch, Shape, Source};
use crate::extent::Extent;
use crate::plan::Step;
use std::collections::HashMap;
use std::collections::hash_map::DefaultHasher;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::ops::Deref;
use std::sync::{Arc, Mutex, OnceLock};
use tessera_engine_settings::Backend;
use tessera_graph::{DType, DimName, Order};
use tessera_platform::LowerPlatform;
use tessera_sim::ZoneKind;
use tessera_work::Load;

/// Hashes explicit `load()` inputs into a cache key.
pub fn load_key(inputs: impl Hash) -> u64 {
    let mut h = DefaultHasher::new();
    inputs.hash(&mut h);
    h.finish()
}

/// One kernel with its sizes. Any crate may add one.
pub trait Kernel: fmt::Debug + Send + Sync {
    /// Names its cost curve, so it must be unique.
    fn name(&self) -> &'static str;
    fn source(&self) -> Source;
    /// The launches that run `step`, usually one.
    fn launches(&self, step: &Step) -> Vec<Launch>;
    /// Its one launch shape, when known without a step.
    fn shape(&self) -> Option<Shape> {
        None
    }
    /// Multiply-adds, or elements touched, writing `len` elements.
    fn work(&self, len: usize) -> f64 {
        len as f64
    }
    /// Sizes its time depends on. Near sizes cost alike.
    fn sizes(&self) -> Vec<usize> {
        Vec::new()
    }
    /// Seconds per unit of work, until it is measured.
    fn guess(&self) -> f64 {
        1e-10
    }
    /// How firmly it orders its sums.
    fn order(&self) -> Order {
        Order::Fixed
    }
    /// Whether a step of this kernel crosses ranks.
    fn crosses(&self) -> bool {
        false
    }
    /// A cross-rank sum's part dtype on the wire.
    fn wire(&self) -> Option<DType> {
        None
    }
    /// Its work and traffic when writing `len` elements.
    fn load(&self, _: usize) -> Option<Load> {
        None
    }
    /// Key over `load()` inputs, allowing unmeasured estimate caching.
    fn load_key(&self) -> Option<u64> {
        None
    }
    /// Key over `source()` inputs, allowing cross-step identity caching.
    fn source_key(&self) -> Option<u64> {
        None
    }
    /// Whether it writes over its first input.
    fn overwrites(&self) -> bool {
        false
    }
    /// Whether equal launches on equal inputs may share a result.
    fn shared(&self) -> bool {
        false
    }
    /// The hardware it runs on.
    fn runs_on(&self) -> ZoneKind {
        ZoneKind::Gpu
    }
    /// Whether it reads input `input` stored as `form`.
    fn accepts(&self, input: usize, form: &dyn tessera_codegen::form::Load) -> bool {
        let _ = input;
        !form.narrow()
    }
    /// Whether it writes its output stored as `form`.
    fn emits(&self, form: &dyn tessera_codegen::form::Load) -> bool {
        !form.narrow()
    }
    /// Whether it writes output `output` as `form`.
    fn emits_at(&self, output: usize, form: &dyn tessera_codegen::form::Load) -> bool {
        match output {
            0 => self.emits(form),
            _ => !form.narrow(),
        }
    }
    /// Its needs from a thread group. Zero needs nothing.
    fn needs(&self) -> Needs {
        Needs::default()
    }
    /// Set when one persistent grid runs the step.
    fn resident(&self) -> Option<Resident> {
        None
    }
    /// The runner's copy list, when the step copies host bytes.
    fn staged(&self) -> Option<u32> {
        None
    }
    /// The twin that stores state this kernel leaves unchanged.
    fn commit(&self) -> Option<KernelRef> {
        None
    }
    /// Whether peeking leaves kept state untouched.
    fn no_spare(&self) -> bool {
        false
    }
}

/// A ragged kernel's treatment of its kept state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Keeping {
    /// Stores the state after its last row.
    Stores,
    /// Leaves the state unchanged and stores to a spare.
    Peeks,
    /// Replays the first `COMMIT` rows, then stores.
    Commits,
}

/// Sized when a launch leaves recurrent state unchanged.
pub const PEEK: DimName = DimName::named("Peek");

/// Rows a commit replays, bound at launch.
pub const COMMIT: DimName = DimName::named("Commit");

impl Keeping {
    /// The rows to scan, out of a launch's `rows`.
    pub fn rows(self, rows: Extent) -> Extent {
        match self {
            Keeping::Commits => Extent::Dim {
                name: COMMIT,
                mul: 1,
                add: 0,
                most: rows.most(),
            },
            _ => rows,
        }
    }

    /// Where a scan stores: its state, or the spare.
    pub fn keep(self, step: &Step) -> Arg {
        match self {
            Keeping::Peeks => step.out_at(1),
            _ => step.read(step.reads.len() - 1),
        }
    }

    /// The committing twin `make` builds, for a peeking kernel.
    pub fn twin<K: Kernel + 'static>(self, make: impl FnOnce(Keeping) -> K) -> Option<KernelRef> {
        (self == Keeping::Peeks).then(|| KernelRef::new(make(Keeping::Commits)))
    }
}

/// A persistent grid. Buffers become table items, u32s values.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Resident {
    pub threads: u32,
    /// Bytes of dynamic shared memory per block.
    pub shared: u32,
    /// Bytes of scratch the grid adds as its last item.
    pub scratch: usize,
    pub lanes: Vec<Collective>,
}

/// One collective lane's operation and element type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Collective {
    Sum,
    SumBf16,
}

/// A kernel's needs from the device to run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Needs {
    /// Exactly this many lanes together, or zero for any.
    pub lanes: usize,
    pub group_bytes: usize,
    /// Dynamic shared memory opted in per block.
    pub dynamic_shared: usize,
    pub group_threads: usize,
    /// Hand-written text, for a backend with a compiler.
    pub compiler: bool,
    /// Platform backends the hand-written text leaves out.
    pub lacks: &'static [Backend],
    /// Tiles on a matrix unit.
    pub tile: bool,
    /// fp16 tiles with f32 sums.
    pub fp16_tile: bool,
    /// bf16 tiles with f32 sums.
    pub bf16_tile: bool,
    /// Block-scaled mxfp8 tiles with f32 sums.
    pub mxfp8_tile: bool,
    /// Metal MSL 3.1 bfloat matrix tiles.
    pub msl_bfloat: bool,
}

impl Default for Needs {
    fn default() -> Self {
        Self::NONE
    }
}

impl Needs {
    /// Nothing asked of the device.
    pub const NONE: Self = Needs {
        lanes: 0,
        group_bytes: 0,
        dynamic_shared: 0,
        group_threads: 0,
        compiler: false,
        lacks: &[],
        tile: false,
        fp16_tile: false,
        bf16_tile: false,
        mxfp8_tile: false,
        msl_bfloat: false,
    };

    /// Hand-written Metal text in 32-lane SIMD groups.
    pub fn metal(group_threads: usize, group_bytes: usize) -> Self {
        Needs {
            lanes: 32,
            group_bytes,
            group_threads,
            compiler: true,
            lacks: Backend::Metal.others(),
            ..Needs::default()
        }
    }

    /// SIMD groups of `lanes`, in groups of 256 threads.
    pub fn lanes(lanes: usize) -> Self {
        Needs {
            lanes,
            group_threads: 256,
            ..Needs::default()
        }
    }

    /// Hand-written kernels ask for a compiler, nothing else.
    pub fn text() -> Self {
        Needs {
            compiler: true,
            ..Needs::default()
        }
    }

    pub fn fits(&self, platform: &LowerPlatform) -> bool {
        let limits = &platform.limits;
        let max_dyn = limits.dynamic_group_bytes.max(limits.group_bytes);
        (self.lanes == 0 || self.lanes == limits.lanes)
            && self.group_bytes <= limits.group_bytes
            && (self.dynamic_shared == 0 || self.dynamic_shared <= max_dyn)
            && self.group_threads <= limits.group_threads
            && (!self.compiler || limits.compiler)
            && !Backend::named(&platform.backend).is_some_and(|b| self.lacks.contains(&b))
            && (!self.tile || platform.tile().is_some())
            && (!self.fp16_tile || platform.fp16_tile().is_some())
            && (!self.bf16_tile || platform.bf16_tile().is_some())
            && (!self.mxfp8_tile || platform.mxfp8_tile().is_some())
            && (!self.msl_bfloat || limits.msl_bfloat)
    }

    /// First unmet hardware requirement for `platform`, if any.
    pub fn mismatch(&self, platform: &LowerPlatform) -> Option<String> {
        let limits = &platform.limits;
        if let Some(b) = Backend::named(&platform.backend)
            && self.lacks.contains(&b)
        {
            return Some(format!("backend {} not supported", platform.backend));
        }
        if self.compiler && !limits.compiler {
            return Some("requires kernel compiler".into());
        }
        if self.msl_bfloat && !limits.msl_bfloat {
            return Some("requires MSL 3.1 bfloat tiles".into());
        }
        if self.mxfp8_tile && platform.mxfp8_tile().is_none() {
            return Some("requires mxfp8 tensor tiles".into());
        }
        if self.bf16_tile && platform.bf16_tile().is_none() {
            return Some("requires bf16 tensor tiles".into());
        }
        if self.fp16_tile && platform.fp16_tile().is_none() {
            return Some("requires fp16 tensor tiles".into());
        }
        if self.tile && platform.tile().is_none() {
            return Some("requires matrix tiles".into());
        }
        if self.lanes != 0 && self.lanes != limits.lanes {
            return Some(format!(
                "requires {} lanes, device has {}",
                self.lanes, limits.lanes
            ));
        }
        if self.group_bytes > limits.group_bytes {
            return Some(format!(
                "shared memory {} B exceeds {} B limit",
                self.group_bytes, limits.group_bytes
            ));
        }
        let max_dyn = limits.dynamic_group_bytes.max(limits.group_bytes);
        if self.dynamic_shared > max_dyn {
            return Some(format!(
                "dynamic shared {} B exceeds {} B limit",
                self.dynamic_shared, max_dyn
            ));
        }
        if self.group_threads > limits.group_threads {
            return Some(format!(
                "group threads {} exceeds {} limit",
                self.group_threads, limits.group_threads
            ));
        }
        None
    }
}

struct CachedKernel {
    kernel: Box<dyn Kernel>,
    entry: OnceLock<Arc<str>>,
    identity: OnceLock<(Arc<str>, u64, bool)>,
}

/// A kernel a plan can hold, share and compare.
#[derive(Clone)]
pub struct KernelRef(Arc<CachedKernel>);

impl KernelRef {
    pub fn new(kernel: impl Kernel + 'static) -> Self {
        Self(Arc::new(CachedKernel {
            kernel: Box::new(kernel),
            entry: OnceLock::new(),
            identity: OnceLock::new(),
        }))
    }

    /// Cached entry and source hash for this kernel.
    pub fn identity(&self) -> (Arc<str>, u64) {
        let (entry, hash, _) = self.identity_kind();
        (entry, hash)
    }

    /// Cached `(entry, source_hash, generated)` where `generated` marks `Source::Made`.
    pub fn identity_kind(&self) -> (Arc<str>, u64, bool) {
        self.0
            .identity
            .get_or_init(|| kernel_identity_kind(&*self.0.kernel))
            .clone()
    }

    /// Cached entry symbol name without hashing generated source.
    pub fn entry(&self) -> Arc<str> {
        if let Some((entry, _, _)) = self.0.identity.get() {
            return Arc::clone(entry);
        }
        self.0
            .entry
            .get_or_init(|| kernel_entry(&*self.0.kernel))
            .clone()
    }
}

impl Deref for KernelRef {
    type Target = dyn Kernel;

    fn deref(&self) -> &Self::Target {
        &*self.0.kernel
    }
}

impl fmt::Debug for KernelRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&*self.0.kernel, f)
    }
}

/// Equal when they print the same: name and every size.
impl PartialEq for KernelRef {
    fn eq(&self, other: &Self) -> bool {
        format!("{self:?}") == format!("{other:?}")
    }
}

type FixedKey = (usize, usize, [(usize, usize); Backend::ALL.len()]);
type FixedIds = HashMap<FixedKey, (Arc<str>, u64, bool)>;
type MadeKey = (&'static str, u64);
type MadeIds = HashMap<MadeKey, (Arc<str>, u64, bool)>;

static MADE_IDS: OnceLock<Mutex<MadeIds>> = OnceLock::new();

/// Cached `(entry, source_hash)` for `k`, distinguishing variants and sources.
pub fn kernel_identity(k: &dyn Kernel) -> (Arc<str>, u64) {
    let (entry, hash, _) = kernel_identity_kind(k);
    (entry, hash)
}

/// Cached `(entry, source_hash, generated)` for `k`, distinguishing variants and sources.
fn kernel_identity_kind(k: &dyn Kernel) -> (Arc<str>, u64, bool) {
    static FIXED_IDS: OnceLock<Mutex<FixedIds>> = OnceLock::new();
    if let Some(sk) = k.source_key() {
        let mk = (k.name(), sk);
        let cache = MADE_IDS.get_or_init(Mutex::default);
        if let Some(id) = cache.lock().expect("kernel made ids").get(&mk) {
            return id.clone();
        }
        let source = k.source();
        let id = match &source {
            Source::Fixed { entry, .. } => (Arc::from(*entry), source.hash(), false),
            Source::Made(body) => (Arc::from(body.entry.as_str()), source.hash(), true),
        };
        cache
            .lock()
            .expect("kernel made ids")
            .insert(mk, id.clone());
        return id;
    }
    let source = k.source();
    match &source {
        Source::Fixed { text, entry } => {
            let fk = (
                entry.as_ptr() as usize,
                entry.len(),
                text.0.map(|s| (s.as_ptr() as usize, s.len())),
            );
            let cache = FIXED_IDS.get_or_init(Mutex::default);
            if let Some(id) = cache.lock().expect("kernel ids").get(&fk) {
                return id.clone();
            }
            let id = (Arc::from(*entry), source.hash(), false);
            cache.lock().expect("kernel ids").insert(fk, id.clone());
            id
        }
        Source::Made(body) => (Arc::from(body.entry.as_str()), source.hash(), true),
    }
}

/// Entry symbol name for `k` without hashing generated source.
fn kernel_entry(k: &dyn Kernel) -> Arc<str> {
    if let Some(sk) = k.source_key()
        && let Some(cache) = MADE_IDS.get()
        && let Some((entry, _, _)) = cache.lock().expect("kernel made ids").get(&(k.name(), sk))
    {
        return Arc::clone(entry);
    }
    match k.source() {
        Source::Fixed { entry, .. } => Arc::from(entry),
        Source::Made(body) => Arc::from(body.entry),
    }
}
