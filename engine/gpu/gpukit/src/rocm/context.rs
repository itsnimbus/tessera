//! The HIP runtime behind the shared context.

use std::collections::HashMap;
use std::ffi::{CStr, c_int};
use std::sync::{Mutex, OnceLock};

use super::hip::{self, Runtime};
use crate::api::{self, Api, Call, Handle, Kernel, Kind, LaunchSpec};
use crate::backend::Backend;
use crate::cache;
use crate::launch::KernelArgs;
use crate::platform::{Asked, Platform};
use crate::{Error, Limits};

pub use crate::api::ContextConfig;

/// A HIP device plus a cache of loaded modules.
pub type Context = api::Context<Runtime>;

/// The architecture, and the platform once the device is open.
pub struct Own {
    arch: String,
    platform: OnceLock<Platform>,
    e4m3: E4m3Cache,
}

/// One `hipDeviceGetAttribute`.
fn device_attr(r: &Runtime, device: c_int, which: c_int) -> Result<i32, Error> {
    r.int("hipDeviceGetAttribute", |v| unsafe {
        (r.hip_device_get_attribute)(v, which, device)
    })
}

impl Context {
    /// Initialize the runtime and select one device.
    pub fn new(config: ContextConfig) -> Result<Self, Error> {
        let runtime = hip::runtime()?;
        runtime.check(unsafe { (runtime.hip_init)(0) }, "hipInit")?;
        let (count, ordinal) = (runtime.hip_get_device_count, config.device_ordinal);
        runtime.visible(count, "hipGetDeviceCount", ordinal, "HIP")?;
        let device = ordinal as c_int;
        let get_name = runtime.hip_device_get_name;
        let mut name = runtime.device_name(get_name, "hipDeviceGetName", device)?;
        // APU GPU agents often report an empty marketing name.
        if name.is_empty() {
            name = format!("HIP device {device}");
        }

        let major = device_attr(runtime, device, hip::ATTR_COMPUTE_CAPABILITY_MAJOR)?;
        let minor = device_attr(runtime, device, hip::ATTR_COMPUTE_CAPABILITY_MINOR)?;
        let own = Own {
            arch: format!("gfx{major}_{minor}"),
            platform: OnceLock::new(),
            e4m3: E4m3Cache::default(),
        };
        let pci = runtime
            .device_name(
                runtime.hip_device_get_pci_bus_id,
                "hipDeviceGetPCIBusId",
                device,
            )
            .ok();
        let numa = pci.as_deref().and_then(crate::numa::device_node);
        let ctx = Self::made(runtime, own, device, name, numa);
        ctx.set_current()?;
        let platform = ctx.ask_platform()?;
        let _ = ctx.own().platform.set(platform);
        Ok(ctx)
    }

    /// One `hipDeviceGetAttribute`.
    fn attr(&self, which: c_int) -> Result<i32, Error> {
        device_attr(self.runtime(), self.device(), which)
    }

    /// Target architecture string, read from device attributes at open.
    fn arch(&self) -> String {
        self.own().arch.clone()
    }

    /// The device as asked, with its row.
    pub fn platform(&self) -> Platform {
        self.own().platform.get().expect("set when opened").clone()
    }

    /// Reads every platform field. A failed read stops the open.
    fn ask_platform(&self) -> Result<Platform, Error> {
        let mut v: c_int = 0;
        let rc = unsafe { (self.runtime().hip_runtime_get_version)(&mut v) };
        self.runtime().check(rc, "hipRuntimeGetVersion")?;
        let mut total: usize = 0;
        let rc = unsafe { (self.runtime().hip_device_total_mem)(&mut total, self.device()) };
        self.runtime().check(rc, "hipDeviceTotalMem")?;
        let integrated = self.attr(hip::ATTR_INTEGRATED)? != 0;
        let units = self.attr(hip::ATTR_MULTIPROCESSOR_COUNT)? as usize;
        let lanes = lanes_checked(self.attr(hip::ATTR_WARP_SIZE))?;
        // Some runtimes lack clock or bus width.
        let bandwidth = match (
            self.attr(hip::ATTR_MEMORY_CLOCK_RATE),
            self.attr(hip::ATTR_MEMORY_BUS_WIDTH),
        ) {
            (Ok(clock), Ok(bus)) => api::bandwidth(clock, bus),
            (clock, bus) => {
                let why = clock.err().or(bus.err()).map(|e| e.to_string());
                eprintln!(
                    "tessera: rocm: memory bandwidth unknown: {}",
                    why.unwrap_or_default()
                );
                0.0
            }
        };
        Ok(Platform::new(Asked {
            backend: crate::backend::Backend::Rocm.name(),
            arch: self.arch(),
            name: self.name().to_string(),
            driver: format!("{}.{}", v / 10_000_000, (v / 100_000) % 100),
            limits: limits_for(lanes),
            units,
            bandwidth,
            integrated,
            memory: api::device_memory(total as u64, integrated),
        }))
    }

    pub fn runtime(&self) -> &'static Runtime {
        self.api()
    }
}

/// Lanes come from the device. The rest are AMD constants.
fn limits_for(lanes: usize) -> Limits {
    Limits {
        lanes,
        group_bytes: 64 * 1024,
        dynamic_group_bytes: 0,
        group_threads: 1024,
        compiler: true,
        pdl: false,
        msl_bfloat: false,
    }
}

/// A failed or zero read is an error.
pub fn lanes_checked(read: Result<i32, Error>) -> Result<usize, Error> {
    match read {
        Ok(0) => Err(Error::Rocm("warpSize read zero lanes".into())),
        Ok(lanes) if lanes < 0 => Err(Error::Rocm(format!("warpSize read {lanes} lanes"))),
        Ok(lanes) => Ok(lanes as usize),
        Err(e) => Err(Error::Rocm(format!("warpSize read failed: {e}"))),
    }
}

impl Api for Runtime {
    type Own = Own;

    const BACKEND: Backend = Backend::Rocm;

    api::shared_api! {
        context: Context,
        error: Error::Rocm,
        check: Runtime::check,
        synchronize: (hip_stream_synchronize, "hipStreamSynchronize"),
        begin_capture: (
            hip_stream_begin_capture, "hipStreamBeginCapture", hip::HIP_STREAM_CAPTURE_MODE_RELAXED
        ),
        end_capture: (hip_stream_end_capture, "hipStreamEndCapture"),
        replay: (hip_graph_launch, "hipGraphLaunch"),
        unload: (hip_module_unload, hip_graph_exec_destroy, hip_graph_destroy, hip_stream_destroy),
        events: (
            hip_event_create,
            hip_event_record,
            hip_stream_wait_event,
            hip_event_elapsed_time,
            hip_event_destroy
        ),
        global: hip_module_get_global,
        load: (hip_module_load_data, "hipModuleLoadData"),
        function: (hip_module_get_function, "hipModuleGetFunction"),
        alloc: (hip_malloc, "hipMalloc"),
        free: hip_free,
        free_memory: (hip_mem_get_info, "hipMemGetInfo"),
        host_alloc: (
            hip_host_malloc, "hipHostMalloc", hip::HOST_MALLOC_MAPPED,
            hip_host_get_device_pointer, "hipHostGetDevicePointer"
        ),
        host_free: hip_host_free,
        register: (
            hip_host_register, "hipHostRegister", hip::HOST_REGISTER_MAPPED, hip_host_unregister
        ),
        ipc: (
            hip_ipc_get_mem_handle, "hipIpcGetMemHandle",
            hip_ipc_open_mem_handle, "hipIpcOpenMemHandle",
            hip::IPC_LAZY_ENABLE_PEER,
            hip_ipc_close_mem_handle
        ),
        occupancy: (hip_occupancy, "hipModuleOccupancyMaxActiveBlocksPerMultiprocessor"),
        func_attr: (hip_func_get_attribute, "hipFuncGetAttribute"),
        zero: (hip_memset, "hipMemset"),
    }

    fn ticks(ctx: &Context) -> f64 {
        // `wall_clock64` counts at this rate, in kHz.
        ctx.attr(hip::ATTR_WALL_CLOCK_RATE)
            .map_or(1e8, |khz| khz as f64 * 1e3)
    }

    fn set_current(&self, _: &Own, device: c_int) -> Result<(), Error> {
        self.check(unsafe { (self.hip_set_device)(device) }, "hipSetDevice")
    }

    fn stream(&self) -> Result<Handle, Error> {
        let flags = hip::HIP_STREAM_NON_BLOCKING;
        self.out("hipStreamCreateWithFlags", |s| unsafe {
            (self.hip_stream_create)(s, flags)
        })
    }

    fn stream_high(&self) -> Result<Handle, Error> {
        let (mut least, mut greatest) = (0, 0);
        let rc = unsafe { (self.hip_stream_priority_range)(&mut least, &mut greatest) };
        if rc != 0 {
            return self.stream();
        }
        self.out("hipStreamCreateWithPriority", |s| unsafe {
            (self.hip_stream_create_priority)(s, hip::HIP_STREAM_NON_BLOCKING, greatest)
        })
    }

    fn instantiate(&self, graph: Handle) -> Result<Handle, Error> {
        let (none, nothing) = (std::ptr::null_mut(), std::ptr::null_mut());
        self.out("hipGraphInstantiate", |e| unsafe {
            (self.hip_graph_instantiate)(e, graph, none, nothing, 0)
        })
    }

    fn launch(&self, call: &Call) -> Result<(), Error> {
        let code = unsafe { api::plain(self.hip_module_launch_kernel, call) };
        self.check(code, "hipModuleLaunchKernel")
    }

    fn before_replay(&self, own: &Own) -> Result<(), Error> {
        own.e4m3.sync_prep(self)
    }

    fn launch_with(
        &self,
        own: &Own,
        kernel: &Kernel<Self>,
        spec: LaunchSpec,
        args: &mut KernelArgs,
    ) -> Result<(), Error> {
        if own.e4m3.try_launch(self, kernel, spec, args)? {
            return Ok(());
        }
        let mut params = args.pointers();
        self.launch(&Call {
            kernel: kernel.raw,
            grid: spec.grid,
            block: spec.block,
            shared_bytes: spec.shared_bytes,
            stream: spec.stream,
            params: params.as_mut_ptr(),
        })
    }

    fn on_alloc(&self, own: &Own, ptr: u64, size: usize) {
        own.e4m3.on_alloc(ptr, size);
    }

    fn free_ptr(&self, own: &Own, _device: c_int, ptr: u64) {
        own.e4m3.on_free(self, ptr);
        self.free(ptr);
    }

    fn on_pin(&self, own: &Own, host: u64, dev: u64, size: usize) {
        own.e4m3.on_pin(host, dev, size);
    }

    fn on_unpin(&self, own: &Own, host: u64) {
        own.e4m3.on_unpin(self, host);
    }

    fn on_write(&self, own: &Own, ptr: u64, size: usize) {
        own.e4m3.on_write(self, ptr, size);
    }

    fn close(&self, own: &Own) {
        own.e4m3.close(self);
    }

    fn upload(&self, ptr: u64, bytes: &[u8]) -> Result<(), Error> {
        let (dst, src) = (ptr as *mut _, bytes.as_ptr().cast());
        let to = hip::MEMCPY_HOST_TO_DEVICE;
        let code = unsafe { (self.hip_memcpy)(dst, src, bytes.len(), to) };
        self.check(code, "hipMemcpy to device")
    }

    fn download(&self, ptr: u64, bytes: &mut [u8]) -> Result<(), Error> {
        let (dst, src) = (bytes.as_mut_ptr().cast(), ptr as *const _);
        let to = hip::MEMCPY_DEVICE_TO_HOST;
        let code = unsafe { (self.hip_memcpy)(dst, src, bytes.len(), to) };
        self.check(code, "hipMemcpy to host")
    }

    fn upload_async(&self, ptr: u64, bytes: &[u8], stream: Handle) -> Result<(), Error> {
        let (dst, src) = (ptr as *mut _, bytes.as_ptr().cast());
        let to = hip::MEMCPY_HOST_TO_DEVICE;
        let code = unsafe { (self.hip_memcpy_async)(dst, src, bytes.len(), to, stream) };
        self.check(code, "hipMemcpyAsync to device")
    }

    fn download_async(&self, ptr: u64, bytes: &mut [u8], stream: Handle) -> Result<(), Error> {
        let (dst, src) = (bytes.as_mut_ptr().cast(), ptr as *const _);
        let to = hip::MEMCPY_DEVICE_TO_HOST;
        let code = unsafe { (self.hip_memcpy_async)(dst, src, bytes.len(), to, stream) };
        self.check(code, "hipMemcpyAsync to host")
    }

    fn copy_d2d(&self, dst: u64, src: u64, size: usize) -> Result<(), Error> {
        let (d, s) = (dst as *mut _, src as *const _);
        let kind = hip::MEMCPY_DEVICE_TO_DEVICE;
        let stream = std::ptr::null_mut();
        let code = unsafe { (self.hip_memcpy_async)(d, s, size, kind, stream) };
        self.check(code, "hipMemcpyAsync")
    }

    fn compile_image(
        ctx: &Context,
        name: &str,
        source: &str,
        flags: &[&str],
        allow_pack: bool,
    ) -> Result<(Vec<u8>, bool), Error> {
        let local = with_key(ctx, name, source, flags, |key, _| {
            cache::current().load_local(key, "hsaco")
        });
        if let Some(bytes) = local {
            return Ok((bytes, false));
        }
        let arch = ctx.arch();
        if allow_pack
            && flags.is_empty()
            && let Some(bytes) =
                cache::current().load_pack("rocm", &arch, &ROCM_FLAGS, source, "hsaco")
        {
            return Ok((bytes, true));
        }
        ctx.set_current()?;
        let image = with_key(ctx, name, source, flags, |key, unit| {
            cache::current().load_or(key, "hsaco", |opts| hip::HIPRTC.compile(unit, source, opts))
        })?;
        Ok((image, false))
    }

    fn cached(ctx: &Context, name: &str, source: &str) -> bool {
        let local = with_key(ctx, name, source, &[], |key, _| {
            cache::current().has(key, "hsaco")
        });
        if local {
            return true;
        }
        let arch = ctx.arch();
        cache::current().has_pack("rocm", &arch, &ROCM_FLAGS, source, "hsaco")
    }
}

const ROCM_FLAGS: [&str; 1] = ["-std=c++17"];

fn with_key<T>(
    ctx: &Context,
    name: &str,
    source: &str,
    flags: &[&str],
    then: impl FnOnce(cache::CacheKey<'_>, &str) -> T,
) -> T {
    let arch = ctx.arch();
    let compiler = hip::HIPRTC.version_tag();
    let unit = match name.is_empty() {
        true => "kernel.hip".into(),
        false if name.contains('.') => name.to_string(),
        false => format!("{name}.hip"),
    };
    let mut opts = Vec::with_capacity(ROCM_FLAGS.len() + flags.len());
    opts.extend_from_slice(&ROCM_FLAGS);
    opts.extend_from_slice(flags);
    // Without --offload-arch, hiprtc targets the current device.
    let key = cache::CacheKey {
        backend: "rocm",
        compiler: &compiler,
        arch: &arch,
        unit: &unit,
        base: &opts,
        source,
    };
    then(key, &unit)
}

const TRELLIS_PAGED: u32 = 0x8000_0000;
const RESERVE_DIV: u64 = 8;

/// Maps compute-bound `rocm_pick_pf{64,128}_pmcgx` entries to cache slots.
fn pf_slot(name: &str) -> Option<usize> {
    match name {
        "rocm_pick_pf64_pmcgx" => Some(0),
        "rocm_pick_pf128_pmcgx" => Some(1),
        _ => None,
    }
}

#[derive(Clone, Copy, Hash, PartialEq, Eq)]
struct CacheKey {
    w_ptr: u64,
    n: u32,
    k: u32,
    count: u32,
    bits: u32,
}

#[derive(Clone, Copy)]
struct CachedBuf {
    ptr: u64,
    w_end: u64,
    bytes: u64,
    last_used: u64,
    pinned: bool,
}

#[derive(Clone, Copy)]
struct ModuleFns {
    decode: Handle,
    pf: [Handle; 2],
}

// Handles run only under the cache mutex and context.
unsafe impl Send for ModuleFns {}

/// Per-context cache of tile-packed E4M3 prefill expert weights.
pub(crate) struct E4m3Cache {
    inner: Mutex<State>,
}

struct State {
    prep_stream: usize,
    prep_dirty: bool,
    clock: u64,
    used_bytes: u64,
    allocs: HashMap<u64, usize>,
    pinned: HashMap<u64, (u64, usize)>,
    modules: HashMap<usize, Option<ModuleFns>>,
    entries: HashMap<CacheKey, Option<CachedBuf>>,
}

impl Default for E4m3Cache {
    fn default() -> Self {
        Self {
            inner: Mutex::new(State {
                prep_stream: 0,
                prep_dirty: false,
                clock: 0,
                used_bytes: 0,
                allocs: HashMap::new(),
                pinned: HashMap::new(),
                modules: HashMap::new(),
                entries: HashMap::new(),
            }),
        }
    }
}

fn trellis_max_bytes(key: CacheKey) -> u64 {
    let bits = if key.bits == 0 { 4u64 } else { key.bits as u64 };
    let head = if key.bits == 0 {
        24u64.saturating_add((key.count as u64).saturating_mul(16))
    } else {
        16u64
    };
    let weights = (key.count as u64)
        .saturating_mul(key.n as u64)
        .saturating_mul(key.k as u64);
    head.saturating_add(weights.saturating_mul(bits) / 8).max(1)
}

impl State {
    /// Upper bound of the allocation holding `ptr`, if tracked.
    fn owner_end(&self, ptr: u64) -> Option<u64> {
        for (&base, &size) in &self.allocs {
            let end = base.saturating_add(size as u64);
            if ptr >= base && ptr < end {
                return Some(end);
            }
        }
        for &(base, size) in self.pinned.values() {
            let end = base.saturating_add(size as u64);
            if ptr >= base && ptr < end {
                return Some(end);
            }
        }
        None
    }

    fn evict_range(&mut self, api: &Runtime, start: u64, size: usize, is_free: bool) {
        if self.entries.is_empty() || size == 0 {
            return;
        }
        let end = start.saturating_add(size as u64);
        let mut drop_keys = Vec::new();
        for (&key, val) in &self.entries {
            let hit = match (is_free, val) {
                (true, _) => key.w_ptr >= start && key.w_ptr < end,
                (false, Some(buf)) => key.w_ptr < end && start < buf.w_end,
                (false, None) => key.w_ptr >= start && key.w_ptr < end,
            };
            if hit {
                drop_keys.push(key);
            }
        }
        if !drop_keys.is_empty() && self.prep_dirty && self.prep_stream != 0 {
            let _ = api.wait(self.prep_stream as Handle);
            self.prep_dirty = false;
        }
        for key in drop_keys {
            if let Some(Some(buf)) = self.entries.remove(&key) {
                self.used_bytes = self.used_bytes.saturating_sub(buf.bytes);
                api.free(buf.ptr);
            }
        }
    }

    fn prep_stream(&mut self, api: &Runtime) -> Result<Handle, Error> {
        if self.prep_stream == 0 {
            self.prep_stream = api.stream()? as usize;
        }
        Ok(self.prep_stream as Handle)
    }

    /// Reads header flags directly from pinned host memory when mapped.
    fn pinned_flags(&self, ptr: u64) -> Option<u32> {
        for (&host, &(dev, size)) in &self.pinned {
            let end = dev.saturating_add(size as u64);
            if ptr >= dev && ptr.saturating_add(12) <= end {
                let addr = (host + (ptr - dev) + 8) as *const u32;
                return Some(unsafe { std::ptr::read_unaligned(addr) });
            }
        }
        None
    }

    fn resolve_fns(&mut self, api: &Runtime, module: Handle) -> Option<ModuleFns> {
        let key = module as usize;
        if let Some(&cached) = self.modules.get(&key) {
            return cached;
        }
        const NAMES: [&CStr; 3] = [
            c"rocm_decode_e4m3",
            c"rocm_pick_pf64_e4m3",
            c"rocm_pick_pf128_e4m3",
        ];
        let mut handles = [std::ptr::null_mut(); 3];
        for (i, name) in NAMES.iter().enumerate() {
            let Ok(h) = api.function(module, name) else {
                self.modules.insert(key, None);
                return None;
            };
            handles[i] = h;
        }
        let fns = ModuleFns {
            decode: handles[0],
            pf: [handles[1], handles[2]],
        };
        self.modules.insert(key, Some(fns));
        Some(fns)
    }
}

fn mem_info(api: &Runtime) -> Option<(u64, u64)> {
    let (mut free, mut total) = (0usize, 0usize);
    let code = unsafe { (api.hip_mem_get_info)(&mut free, &mut total) };
    (code == 0).then_some((free as u64, total as u64))
}

fn reserve_bytes(total: u64) -> u64 {
    total / RESERVE_DIV
}

fn fits_budget(need: u64, free: u64, total: u64) -> bool {
    free >= need.saturating_add(reserve_bytes(total))
}

/// Picks oldest non-pinned entries totaling at least `deficit` bytes.
fn lru_victims(
    entries: &HashMap<CacheKey, Option<CachedBuf>>,
    deficit: u64,
) -> Option<Vec<CacheKey>> {
    if deficit == 0 {
        return Some(Vec::new());
    }
    let mut cands: Vec<(u64, CacheKey, u64)> = Vec::new();
    for (&key, val) in entries {
        if let Some(buf) = val
            && !buf.pinned
        {
            cands.push((buf.last_used, key, buf.bytes));
        }
    }
    cands.sort_unstable_by_key(|&(stamp, _, _)| stamp);
    let mut victims = Vec::new();
    let mut freed = 0u64;
    for (_, key, bytes) in cands {
        victims.push(key);
        freed = freed.saturating_add(bytes);
        if freed >= deficit {
            return Some(victims);
        }
    }
    None
}

impl E4m3Cache {
    pub(crate) fn on_alloc(&self, ptr: u64, size: usize) {
        if let Ok(mut s) = self.inner.lock() {
            s.allocs.insert(ptr, size);
        }
    }

    pub(crate) fn on_free(&self, api: &Runtime, ptr: u64) {
        if let Ok(mut s) = self.inner.lock() {
            let size = s.allocs.remove(&ptr).unwrap_or(1);
            s.evict_range(api, ptr, size, true);
        }
    }

    pub(crate) fn on_pin(&self, host: u64, dev: u64, size: usize) {
        if let Ok(mut s) = self.inner.lock() {
            s.pinned.insert(host, (dev, size));
        }
    }

    pub(crate) fn on_unpin(&self, api: &Runtime, host: u64) {
        if let Ok(mut s) = self.inner.lock()
            && let Some((dev, size)) = s.pinned.remove(&host)
        {
            s.evict_range(api, dev, size, true);
        }
    }

    pub(crate) fn on_write(&self, api: &Runtime, ptr: u64, size: usize) {
        if let Ok(mut s) = self.inner.lock() {
            s.evict_range(api, ptr, size, false);
        }
    }

    pub(crate) fn close(&self, api: &Runtime) {
        if let Ok(mut s) = self.inner.lock() {
            if s.prep_dirty && s.prep_stream != 0 {
                let _ = api.wait(s.prep_stream as Handle);
                s.prep_dirty = false;
            }
            for (_, val) in s.entries.drain() {
                if let Some(buf) = val {
                    api.free(buf.ptr);
                }
            }
            s.used_bytes = 0;
            if s.prep_stream != 0 {
                api.destroy(Kind::Stream, s.prep_stream as Handle);
                s.prep_stream = 0;
            }
        }
    }

    /// Drains async decode kernels before graph replay or use.
    pub(crate) fn sync_prep(&self, api: &Runtime) -> Result<(), Error> {
        let stream = {
            let mut s = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if !s.prep_dirty || s.prep_stream == 0 {
                return Ok(());
            }
            s.prep_dirty = false;
            s.prep_stream as Handle
        };
        api.wait(stream)
    }

    /// Launches the cached E4M3 prefill kernel when available.
    pub(crate) fn try_launch(
        &self,
        api: &Runtime,
        kernel: &Kernel<Runtime>,
        spec: LaunchSpec,
        args: &mut KernelArgs,
    ) -> Result<bool, Error> {
        let Some(slot) = pf_slot(kernel.name()) else {
            return Ok(false);
        };
        let (Some(w_ptr), Some(n), Some(k), Some(count), Some(bits)) = (
            args.ptr_at(1),
            args.u32_at(7),
            args.u32_at(8),
            args.u32_at(9),
            args.u32_at(10),
        ) else {
            return Ok(false);
        };
        if n == 0 || k == 0 || count == 0 || !n.is_multiple_of(128) || !k.is_multiple_of(128) {
            return Ok(false);
        }
        let key = CacheKey {
            w_ptr,
            n,
            k,
            count,
            bits,
        };
        let capturing = !Runtime::capturing().with(std::cell::Cell::get).is_null();
        let (pf_fn, e4m3_ptr) = {
            let mut s = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let Some(fns) = s.resolve_fns(api, kernel.module_raw()) else {
                return Ok(false);
            };
            let stamp = s.clock.wrapping_add(1);
            if let Some(entry) = s.entries.get_mut(&key) {
                match entry {
                    Some(buf) => {
                        buf.last_used = stamp;
                        buf.pinned |= capturing;
                        let ptr = buf.ptr;
                        s.clock = stamp;
                        (fns.pf[slot], ptr)
                    }
                    None => return Ok(false),
                }
            } else {
                let stream = s.prep_stream(api)?;
                let flags = match s.pinned_flags(w_ptr) {
                    Some(f) => f,
                    None => {
                        let mut hdr = [0u8; 12];
                        api.download_async(w_ptr, &mut hdr, stream)?;
                        api.wait(stream)?;
                        u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]])
                    }
                };
                if (flags & TRELLIS_PAGED) != 0 {
                    s.entries.insert(key, None);
                    return Ok(false);
                }
                let need = (count as u64)
                    .saturating_mul(n as u64)
                    .saturating_mul(k as u64);
                let Some((free, total)) = mem_info(api) else {
                    return Ok(false);
                };
                let res = reserve_bytes(total);
                if need.saturating_add(res) > total {
                    return Ok(false);
                }
                if !fits_budget(need, free, total) {
                    let deficit = need.saturating_add(res).saturating_sub(free);
                    let Some(victims) = lru_victims(&s.entries, deficit) else {
                        return Ok(false);
                    };
                    if s.prep_dirty && s.prep_stream != 0 {
                        api.wait(s.prep_stream as Handle)?;
                        s.prep_dirty = false;
                    }
                    if !capturing {
                        api.wait(spec.stream)?;
                    }
                    for vk in victims {
                        if let Some(Some(buf)) = s.entries.remove(&vk) {
                            s.used_bytes = s.used_bytes.saturating_sub(buf.bytes);
                            api.free(buf.ptr);
                        }
                    }
                }
                let Ok(need_usize) = usize::try_from(need) else {
                    return Ok(false);
                };
                let Ok(ptr) = api.alloc(need_usize) else {
                    return Ok(false);
                };
                let mut dec_args = KernelArgs::new();
                dec_args
                    .device_ptr(w_ptr)
                    .device_ptr(ptr)
                    .u32(n)
                    .u32(k)
                    .u32(count)
                    .u32(bits);
                let mut params = dec_args.pointers();
                let res = api.launch(&Call {
                    kernel: fns.decode,
                    grid: [n / 128, count, 1],
                    block: [256, 1, 1],
                    shared_bytes: 0,
                    stream,
                    params: params.as_mut_ptr(),
                });
                if let Err(e) = res {
                    api.free(ptr);
                    return Err(e);
                }
                s.prep_dirty = true;
                s.clock = stamp;
                s.used_bytes = s.used_bytes.saturating_add(need);
                let raw_end = key.w_ptr.saturating_add(trellis_max_bytes(key));
                let w_end = s.owner_end(key.w_ptr).map_or(raw_end, |e| raw_end.min(e));
                s.entries.insert(
                    key,
                    Some(CachedBuf {
                        ptr,
                        w_end,
                        bytes: need,
                        last_used: stamp,
                        pinned: capturing,
                    }),
                );
                (fns.pf[slot], ptr)
            }
        };
        // Non-captured launches run immediately and must wait on prep.
        if !capturing {
            self.sync_prep(api)?;
        }
        let prev = args.set_ptr_at(1, e4m3_ptr).expect("weight arg");
        let mut params = args.pointers();
        let res = api.launch(&Call {
            kernel: pf_fn,
            grid: spec.grid,
            block: spec.block,
            shared_bytes: spec.shared_bytes,
            stream: spec.stream,
            params: params.as_mut_ptr(),
        });
        args.set_ptr_at(1, prev);
        res?;
        Ok(true)
    }
}
