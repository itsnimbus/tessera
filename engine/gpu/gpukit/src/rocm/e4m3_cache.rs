//! Lazy on-device E4M3 weight cache for ROCm PMCGX MoE prefill.

use std::collections::HashMap;
use std::ffi::CStr;
use std::sync::Mutex;

use super::hip::Runtime;
use crate::Error;
use crate::api::{Api, Call, Handle, Kernel, Kind, LaunchSpec};
use crate::launch::KernelArgs;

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

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(super) struct CacheKey {
    pub(super) w_ptr: u64,
    pub(super) n: u32,
    pub(super) k: u32,
    pub(super) count: u32,
    pub(super) bits: u32,
}

#[derive(Clone, Copy)]
pub(super) struct CachedBuf {
    pub(super) ptr: u64,
    pub(super) w_end: u64,
    pub(super) bytes: u64,
    pub(super) last_used: u64,
    pub(super) pinned: bool,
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

pub(super) fn reserve_bytes(total: u64) -> u64 {
    total / RESERVE_DIV
}

pub(super) fn fits_budget(need: u64, free: u64, total: u64) -> bool {
    free >= need.saturating_add(reserve_bytes(total))
}

/// Picks oldest non-pinned entries totaling at least `deficit` bytes.
pub(super) fn lru_victims(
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
