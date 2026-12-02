//! Best-effort Linux CPU pinning for the RDMA proxy.

#[cfg(target_os = "linux")]
mod linux {
    use std::ffi::{c_int, c_ulong};
    use std::fs;
    use std::path::Path;
    use std::sync::Mutex;

    const BITS: usize = c_ulong::BITS as usize;

    static ACTIVE: Mutex<Vec<(c_int, usize)>> = Mutex::new(Vec::new());

    unsafe extern "C" {
        fn sched_getaffinity(pid: c_int, size: usize, mask: *mut c_ulong) -> c_int;
        fn sched_setaffinity(pid: c_int, size: usize, mask: *const c_ulong) -> c_int;
    }

    struct CpuSet(Vec<c_ulong>);

    impl CpuSet {
        fn for_tid(tid: c_int) -> Option<Self> {
            for words in [16usize, 32, 64] {
                let mut mask = vec![0 as c_ulong; words];
                let bytes = words * size_of::<c_ulong>();
                if unsafe { sched_getaffinity(tid, bytes, mask.as_mut_ptr()) } == 0 {
                    return Some(Self(mask));
                }
            }
            None
        }

        fn only(words: usize, cpu: usize) -> Option<Self> {
            let mut set = Self(vec![0 as c_ulong; words]);
            set.set(cpu).then_some(set)
        }

        fn apply(&self, tid: c_int) -> bool {
            let bytes = std::mem::size_of_val(self.0.as_slice());
            unsafe { sched_setaffinity(tid, bytes, self.0.as_ptr()) == 0 }
        }

        fn contains(&self, cpu: usize) -> bool {
            self.0
                .get(cpu / BITS)
                .is_some_and(|&w| (w & ((1 as c_ulong) << (cpu % BITS))) != 0)
        }

        fn set(&mut self, cpu: usize) -> bool {
            let Some(slot) = self.0.get_mut(cpu / BITS) else {
                return false;
            };
            *slot |= (1 as c_ulong) << (cpu % BITS);
            true
        }

        fn clear(&mut self, cpu: usize) {
            if let Some(slot) = self.0.get_mut(cpu / BITS) {
                *slot &= !((1 as c_ulong) << (cpu % BITS));
            }
        }

        fn is_empty(&self) -> bool {
            self.0.iter().all(|&w| w == 0)
        }

        fn overlaps(&self, other: &Self) -> bool {
            self.0.iter().zip(&other.0).any(|(&a, &b)| (a & b) != 0)
        }

        fn cpus(&self) -> Vec<usize> {
            let mut out = Vec::new();
            for (idx, &word) in self.0.iter().enumerate() {
                let mut bits = word;
                while bits != 0 {
                    out.push(idx * BITS + bits.trailing_zeros() as usize);
                    bits &= bits - 1;
                }
            }
            out
        }
    }

    fn max_freq_khz(cpu: usize) -> u64 {
        let path = format!("/sys/devices/system/cpu/cpu{cpu}/cpufreq/cpuinfo_max_freq");
        fs::read_to_string(path)
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(0)
    }

    fn current_tid() -> Option<c_int> {
        let target = fs::read_link("/proc/thread-self").ok()?;
        let name = target.file_name()?.to_str()?;
        name.parse::<c_int>().ok()
    }

    fn each_task(mut visit: impl FnMut(c_int)) {
        let Ok(entries) = fs::read_dir(Path::new("/proc/self/task")) else {
            return;
        };
        for entry in entries.flatten() {
            if let Some(tid) = entry
                .file_name()
                .to_str()
                .and_then(|s| s.parse::<c_int>().ok())
            {
                visit(tid);
            }
        }
    }

    /// Restores the isolated CPU bit to peer threads on drop.
    pub(super) struct Guard {
        cpu: usize,
        tid: Option<c_int>,
        prev: CpuSet,
    }

    impl Guard {
        pub(super) fn cpu(&self) -> usize {
            self.cpu
        }
    }

    impl Drop for Guard {
        fn drop(&mut self) {
            let mut active = ACTIVE.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(tid) = self.tid
                && let Some(pos) = active.iter().position(|&(t, c)| t == tid && c == self.cpu)
            {
                active.swap_remove(pos);
            }
            if active.iter().any(|&(_, c)| c == self.cpu) {
                return;
            }
            if self.tid.is_some() && current_tid() == self.tid {
                let mut back = CpuSet(self.prev.0.clone());
                for &(_, c) in active.iter() {
                    back.clear(c);
                }
                if !back.is_empty() {
                    let _ = back.apply(0);
                }
            }
            each_task(|tid| {
                if self.tid == Some(tid) || active.iter().any(|&(t, _)| t == tid) {
                    return;
                }
                let Some(mut cur) = CpuSet::for_tid(tid) else {
                    return;
                };
                if cur.contains(self.cpu) || !cur.overlaps(&self.prev) {
                    return;
                }
                if cur.set(self.cpu) {
                    let _ = cur.apply(tid);
                }
            });
        }
    }

    /// Pins this thread to one fast core until drop.
    pub(super) fn isolate_current_thread() -> Option<Guard> {
        let mut active = ACTIVE.lock().unwrap_or_else(|e| e.into_inner());
        let prev = CpuSet::for_tid(0)?;
        let allowed = prev.cpus();
        let cpu = super::pick_proxy_cpu(&allowed, max_freq_khz)?;
        let only = CpuSet::only(prev.0.len(), cpu)?;
        if !only.apply(0) {
            return None;
        }
        let self_tid = current_tid();
        if let Some(tid) = self_tid {
            active.push((tid, cpu));
        }
        each_task(|tid| {
            if self_tid == Some(tid) || active.iter().any(|&(t, _)| t == tid) {
                return;
            }
            let Some(mut cur) = CpuSet::for_tid(tid) else {
                return;
            };
            if cur.contains(cpu) {
                cur.clear(cpu);
                if !cur.is_empty() {
                    let _ = cur.apply(tid);
                }
            }
        });
        Some(Guard {
            cpu,
            tid: self_tid,
            prev,
        })
    }
}

/// Keeps an isolated proxy CPU reserved until dropped.
#[must_use]
pub(crate) struct IsolatedCpu {
    #[cfg(target_os = "linux")]
    inner: linux::Guard,
}

impl IsolatedCpu {
    /// Returns the pinned CPU index, when isolated on Linux.
    #[allow(dead_code)]
    pub(crate) fn cpu(&self) -> Option<usize> {
        #[cfg(target_os = "linux")]
        {
            Some(self.inner.cpu())
        }
        #[cfg(not(target_os = "linux"))]
        {
            None
        }
    }
}

/// Picks the highest-frequency CPU, preferring higher IDs on ties.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) fn pick_proxy_cpu(allowed: &[usize], freq: impl Fn(usize) -> u64) -> Option<usize> {
    if allowed.len() < 2 {
        return None;
    }
    let mut best = allowed[0];
    let mut best_freq = freq(best);
    for &cpu in &allowed[1..] {
        let f = freq(cpu);
        if f >= best_freq {
            best = cpu;
            best_freq = f;
        }
    }
    Some(best)
}

/// Pins this thread to one isolated core until drop.
pub(crate) fn isolate_current_thread() -> Option<IsolatedCpu> {
    #[cfg(target_os = "linux")]
    {
        linux::isolate_current_thread().map(|inner| IsolatedCpu { inner })
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}
