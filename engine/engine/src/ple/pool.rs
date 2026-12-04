//! Persistent work-stealing thread pool for parallel PLE span reads.

use std::fs::File;
use std::io;
use std::os::unix::fs::FileExt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

/// Persistent reader workers (plus caller) saturating NVMe queue depth.
const READ_WORKERS: usize = 31;

/// Below this span count Linux `WILLNEED` beats waking worker threads.
const WILLNEED_MAX_SPANS: usize = 256;

#[cfg(all(
    target_os = "linux",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
fn fadvise(file: &File, offset: i64, len: i64, advice: std::ffi::c_int) {
    use std::ffi::c_int;
    use std::os::fd::AsRawFd;

    unsafe extern "C" {
        fn posix_fadvise(fd: c_int, offset: i64, len: i64, advice: c_int) -> c_int;
    }

    // SAFETY: `file` owns the descriptor during the call.
    unsafe {
        let _ = posix_fadvise(file.as_raw_fd(), offset, len, advice);
    }
}

/// Hints random-access I/O so Linux skips sequential readahead.
#[cfg(all(
    target_os = "linux",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
pub(super) fn advise_random(file: &File) {
    fadvise(file, 0, 0, 1);
}

#[cfg(not(all(
    target_os = "linux",
    any(target_arch = "aarch64", target_arch = "x86_64")
)))]
pub(super) fn advise_random(_file: &File) {}

/// Queues async page-cache readahead for a small span batch.
#[cfg(all(
    target_os = "linux",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
fn advise_willneed(file: &File, at: u64, bytes: usize) {
    if let (Ok(off), Ok(len)) = (i64::try_from(at), i64::try_from(bytes)) {
        fadvise(file, off, len, 3);
    }
}

pub(crate) struct Span {
    pub(crate) at: u64,
    pub(crate) bytes: usize,
    pub(crate) buf_off: usize,
    pub(crate) start: usize,
    pub(crate) end: usize,
}

#[derive(Clone, Copy)]
pub(crate) struct MultiSpan {
    pub(crate) file: *const File,
    pub(crate) at: u64,
    pub(crate) bytes: usize,
    pub(crate) dst: *mut u8,
}

// SAFETY: Shared across workers while buffers stay disjoint.
unsafe impl Send for MultiSpan {}
// SAFETY: Each span writes a disjoint slice of its buffer.
unsafe impl Sync for MultiSpan {}

#[derive(Clone, Copy)]
pub(crate) struct ReadTask {
    file: *const File,
    spans: *const Span,
    buf: *mut u8,
    multi: *const MultiSpan,
    len: usize,
}

// SAFETY: Shared only while `read_spans` waits for workers.
unsafe impl Send for ReadTask {}
// SAFETY: Each span writes a disjoint slice of `buf`.
unsafe impl Sync for ReadTask {}

struct PoolShared {
    epoch: u64,
    active: usize,
    closed: bool,
    poisoned: bool,
    task: Option<ReadTask>,
    err: Option<io::Error>,
}

struct PoolState {
    shared: Mutex<PoolShared>,
    wake: Condvar,
    done: Condvar,
    cursor: AtomicUsize,
}

pub(crate) struct ReadPool {
    state: Arc<PoolState>,
    workers: Vec<std::thread::JoinHandle<()>>,
}

struct WorkerGuard<'a> {
    state: &'a PoolState,
    err: Option<io::Error>,
    finished: bool,
}

impl Drop for WorkerGuard<'_> {
    fn drop(&mut self) {
        let mut s = self.state.shared.lock().unwrap_or_else(|e| e.into_inner());
        if !self.finished {
            s.poisoned = true;
            s.closed = true;
            if let Some(t) = s.task {
                self.state.cursor.store(t.len, Ordering::Relaxed);
            }
            if s.err.is_none() {
                s.err = Some(io::Error::other("ple read worker panicked"));
            }
            self.state.wake.notify_all();
        } else if s.err.is_none() {
            s.err = self.err.take();
        }
        s.active = s.active.saturating_sub(1);
        if s.active == 0 {
            self.state.done.notify_one();
        }
    }
}

struct WaitGuard<'a> {
    state: &'a PoolState,
}

impl Drop for WaitGuard<'_> {
    fn drop(&mut self) {
        let mut s = self.state.shared.lock().unwrap_or_else(|e| e.into_inner());
        while s.active > 0 {
            s = self.state.done.wait(s).unwrap_or_else(|e| e.into_inner());
        }
        s.task = None;
    }
}

pub(crate) fn drain_spans(task: ReadTask, cursor: &AtomicUsize) -> io::Result<()> {
    loop {
        let i = cursor.fetch_add(1, Ordering::Relaxed);
        if i >= task.len {
            return Ok(());
        }
        let res = if task.multi.is_null() {
            // SAFETY: Caller keeps borrowed inputs alive until `active == 0`.
            let file = unsafe { &*task.file };
            // SAFETY: `spans` points to `task.len` valid `Span` entries.
            let spans = unsafe { std::slice::from_raw_parts(task.spans, task.len) };
            let s = &spans[i];
            // SAFETY: Spans partition `buf` into non-overlapping slices.
            let dst = unsafe { std::slice::from_raw_parts_mut(task.buf.add(s.buf_off), s.bytes) };
            file.read_exact_at(dst, s.at)
        } else {
            // SAFETY: `multi` points to `task.len` valid entries.
            let multi = unsafe { std::slice::from_raw_parts(task.multi, task.len) };
            let m = &multi[i];
            // SAFETY: Each entry owns a disjoint buffer slice.
            let dst = unsafe { std::slice::from_raw_parts_mut(m.dst, m.bytes) };
            // SAFETY: Caller keeps table files alive during `read_multi`.
            unsafe { &*m.file }.read_exact_at(dst, m.at)
        };
        if let Err(e) = res {
            cursor.store(task.len, Ordering::Relaxed);
            return Err(e);
        }
    }
}

fn worker_loop(st: Arc<PoolState>, run_task: fn(ReadTask, &AtomicUsize) -> io::Result<()>) {
    let mut seen = 0u64;
    loop {
        let (task, poisoned) = {
            let mut s = st.shared.lock().unwrap_or_else(|e| e.into_inner());
            while s.epoch == seen && !s.closed {
                s = st.wake.wait(s).unwrap_or_else(|e| e.into_inner());
            }
            if s.epoch == seen {
                break;
            }
            seen = s.epoch;
            (s.task.expect("ple task present"), s.poisoned)
        };
        let mut guard = WorkerGuard {
            state: &st,
            err: None,
            finished: false,
        };
        if !poisoned && let Err(e) = run_task(task, &st.cursor) {
            guard.err = Some(e);
        }
        guard.finished = true;
    }
}

impl ReadPool {
    pub(crate) fn new(threads: usize) -> Self {
        Self::new_with(
            threads,
            |f| std::thread::Builder::new().name("ple-read".into()).spawn(f),
            drain_spans,
        )
    }

    pub(crate) fn new_with<F>(
        threads: usize,
        mut spawn: F,
        run_task: fn(ReadTask, &AtomicUsize) -> io::Result<()>,
    ) -> Self
    where
        F: FnMut(Box<dyn FnOnce() + Send + 'static>) -> io::Result<std::thread::JoinHandle<()>>,
    {
        let state = Arc::new(PoolState {
            shared: Mutex::new(PoolShared {
                epoch: 0,
                active: 0,
                closed: false,
                poisoned: false,
                task: None,
                err: None,
            }),
            wake: Condvar::new(),
            done: Condvar::new(),
            cursor: AtomicUsize::new(0),
        });
        let mut workers = Vec::with_capacity(threads);
        for _ in 0..threads {
            let st = Arc::clone(&state);
            let body: Box<dyn FnOnce() + Send + 'static> = Box::new(move || {
                worker_loop(st, run_task);
            });
            match spawn(body) {
                Ok(handle) => workers.push(handle),
                Err(_) => break,
            }
        }
        Self { state, workers }
    }

    #[cfg(test)]
    pub(crate) fn worker_count(&self) -> usize {
        self.workers.len()
    }

    fn run_task(&self, task: ReadTask) -> io::Result<()> {
        {
            let mut s = self.state.shared.lock().unwrap_or_else(|e| e.into_inner());
            if s.poisoned {
                return Err(io::Error::other("ple read pool poisoned"));
            }
            self.state.cursor.store(0, Ordering::Release);
            s.task = Some(task);
            s.err = None;
            s.active = self.workers.len();
            s.epoch += 1;
            self.state.wake.notify_all();
        }
        let guard = WaitGuard { state: &self.state };
        let caller_err = drain_spans(task, &self.state.cursor).err();
        drop(guard);
        let mut s = self.state.shared.lock().unwrap_or_else(|e| e.into_inner());
        let worker_err = s.err.take().or_else(|| {
            s.poisoned
                .then(|| io::Error::other("ple read pool poisoned"))
        });
        match caller_err.or(worker_err) {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    #[cfg(test)]
    pub(crate) fn read_spans(&self, file: &File, spans: &[Span], buf: &mut [u8]) -> io::Result<()> {
        self.run_task(ReadTask {
            file,
            spans: spans.as_ptr(),
            buf: buf.as_mut_ptr(),
            multi: std::ptr::null(),
            len: spans.len(),
        })
    }

    pub(crate) fn read_multi(&self, multi: &[MultiSpan]) -> io::Result<()> {
        self.run_task(ReadTask {
            file: std::ptr::null(),
            spans: std::ptr::null(),
            buf: std::ptr::null_mut(),
            multi: multi.as_ptr(),
            len: multi.len(),
        })
    }
}

impl Drop for ReadPool {
    fn drop(&mut self) {
        {
            let mut s = self.state.shared.lock().unwrap_or_else(|e| e.into_inner());
            s.closed = true;
            self.state.wake.notify_all();
        }
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

pub(super) fn read_multi(pool: &mut Option<ReadPool>, spans: &[MultiSpan]) -> io::Result<()> {
    if spans.len() <= 1 {
        for m in spans {
            // SAFETY: Single-span fallback reads directly into owned slice.
            let dst = unsafe { std::slice::from_raw_parts_mut(m.dst, m.bytes) };
            // SAFETY: Caller keeps all files alive across `read_multi`.
            unsafe { &*m.file }.read_exact_at(dst, m.at)?;
        }
        return Ok(());
    }
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "aarch64", target_arch = "x86_64")
    ))]
    if spans.len() <= WILLNEED_MAX_SPANS {
        for m in spans {
            // SAFETY: Caller keeps all files alive across `read_multi`.
            advise_willneed(unsafe { &*m.file }, m.at, m.bytes);
        }
        for m in spans {
            // SAFETY: Each entry owns a disjoint buffer slice.
            let dst = unsafe { std::slice::from_raw_parts_mut(m.dst, m.bytes) };
            // SAFETY: Caller keeps all files alive across `read_multi`.
            unsafe { &*m.file }.read_exact_at(dst, m.at)?;
        }
        return Ok(());
    }
    pool.get_or_insert_with(|| ReadPool::new(READ_WORKERS))
        .read_multi(spans)
}

pub(super) enum BgTask {
    Prefetch(std::thread::JoinHandle<super::PrefetchDone>),
    Warm(std::thread::JoinHandle<super::PleInner>),
}

impl super::TableReader {
    pub(super) fn prepare_warm(&mut self, jobs: &[(u64, usize)]) -> bool {
        self.misses.clear();
        self.spans.clear();
        for &(row_id, _) in jobs {
            let idx = self.slot_index(row_id);
            if self.tags[idx] != row_id {
                self.misses.push((row_id, 0));
            }
        }
        self.build_spans();
        !self.spans.is_empty()
    }

    pub(super) fn finish_warm(&mut self) {
        if self.spans.is_empty() {
            return;
        }
        let rb = self.disk_bytes as u64;
        for s in &self.spans {
            let sp = &s.span;
            let r0 = self.misses[sp.start].0;
            let mut prev_cached = u64::MAX;
            for k in sp.start..sp.end {
                let row_id = self.misses[k].0;
                if row_id != prev_cached {
                    let rel = sp.buf_off + ((row_id - r0) * rb) as usize;
                    let src = &self.read_buf[rel..rel + self.cache_bytes];
                    let idx = self.slot_index(row_id);
                    let at = idx * self.cache_bytes;
                    self.data[at..at + self.cache_bytes].copy_from_slice(src);
                    self.tags[idx] = row_id;
                    prev_cached = row_id;
                }
            }
        }
    }
}

impl super::PleInner {
    /// Computes n-gram row IDs and miss spans without mutating `tokens`.
    pub(super) fn prepare_warm_rows(&mut self, rows: &[crate::Row]) -> bool {
        if rows.is_empty() {
            return false;
        }
        let max_ctx = self
            .tables
            .iter()
            .map(|t| t.cfg.multipliers.len())
            .max()
            .unwrap_or(1)
            .max(1);
        let total_heads: usize = self.tables.iter().map(|t| t.cfg.heads()).sum();
        let mut ids = vec![0u64; total_heads];
        let mut hist = Vec::with_capacity(max_ctx);
        let mut scratch: std::collections::HashMap<
            usize,
            (bool, std::collections::HashMap<usize, i32>),
        > = std::collections::HashMap::new();
        for q in &mut self.jobs {
            q.clear();
        }
        for row in rows {
            let s = row.slot as usize;
            let pos = row.position as usize;
            let tok = row.token as i32;
            let (reset, written) = scratch
                .entry(s)
                .or_insert_with(|| (false, std::collections::HashMap::new()));
            if pos == 0 {
                *reset = true;
                written.clear();
            }
            written.insert(pos, tok);
            let win = (pos + 1).min(max_ctx);
            let start = pos + 1 - win;
            hist.clear();
            let base = self.tokens.get(s);
            for p in start..=pos {
                let t = if let Some(&v) = written.get(&p) {
                    v
                } else if !*reset {
                    base.and_then(|v| v.get(p))
                        .copied()
                        .unwrap_or(self.pad_token)
                } else {
                    self.pad_token
                };
                hist.push(t);
            }
            let mut h_off = 0;
            for (ti, table) in self.tables.iter().enumerate() {
                let heads = table.cfg.heads();
                table.hash_token(
                    &hist,
                    self.pad_token,
                    self.stop_at_eos,
                    &mut ids[h_off..h_off + heads],
                );
                for &id in &ids[h_off..h_off + heads] {
                    self.jobs[ti].push((id, 0));
                }
                h_off += heads;
            }
        }
        let mut any = false;
        for (table, jobs) in self.tables.iter_mut().zip(&self.jobs) {
            any |= table.prepare_warm(jobs);
        }
        any
    }

    /// Reads prepared warm spans from disk into the cache.
    pub(super) fn execute_warm(&mut self) -> io::Result<()> {
        self.multi.clear();
        for table in &mut self.tables {
            for s in &table.spans {
                self.multi.push(MultiSpan {
                    file: &*table.files[s.file_idx],
                    at: s.span.at,
                    bytes: s.span.bytes,
                    // SAFETY: Each span covers a disjoint slice of `table.read_buf`.
                    dst: unsafe { table.read_buf.as_mut_ptr().add(s.span.buf_off) },
                });
            }
        }
        if !self.multi.is_empty() {
            read_multi(&mut self.pool, &self.multi)?;
            for table in &mut self.tables {
                table.finish_warm();
            }
        }
        Ok(())
    }
}

impl super::PleStore {
    pub(super) fn reclaim(&mut self) -> &mut super::PleInner {
        match self.bg.take() {
            Some(BgTask::Prefetch(h)) => {
                let mut done = h.join().expect("ple prefetch");
                done.inner.tokens.truncate(done.saved_lens.len());
                for (toks, len) in done.inner.tokens.iter_mut().zip(done.saved_lens) {
                    toks.truncate(len);
                }
                done.inner.prev_pos.fill(u32::MAX);
                self.inner = Some(done.inner);
            }
            Some(BgTask::Warm(h)) => {
                self.inner = Some(h.join().expect("ple warm"));
            }
            None => {}
        }
        self.inner.as_mut().expect("ple inner present")
    }

    /// Whether a background prefetch or warm task is in flight.
    pub fn is_busy(&self) -> bool {
        self.bg.is_some()
    }

    /// Warms cache entries for `rows` without mutating token history.
    pub fn warm_cache(&mut self, rows: Vec<crate::Row>) {
        if rows.is_empty() {
            return;
        }
        if !self.reclaim().prepare_warm_rows(&rows) {
            return;
        }
        let mut inner = self.inner.take().expect("ple inner present");
        self.bg = Some(BgTask::Warm(std::thread::spawn(move || {
            let _ = inner.execute_warm();
            inner
        })));
    }
}

impl crate::Engine {
    /// Warms the attached PLE cache for upcoming rows in background.
    pub fn warm_ple(&mut self, rows: Vec<crate::Row>) {
        if let Some(ple) = &mut self.ple {
            ple.warm_cache(rows);
        }
    }

    /// Completes deferred `Role::Ple` feed tensors and records elapsed time.
    pub(crate) fn fill_ple_feeds(
        &mut self,
        ple_feeds: &[usize],
        rows: &[crate::Row],
        filled: usize,
        feeds: &mut [tessera_mem::Tensor],
    ) -> Result<std::time::Duration, crate::Error> {
        if ple_feeds.is_empty() {
            return Ok(std::time::Duration::ZERO);
        }
        let t0 = std::time::Instant::now();
        let ple = self.ple.as_mut().expect("ple store checked");
        let out = ple.fill(rows, filled)?;
        let dt = t0.elapsed();
        self.runner.note("engine: ple", dt.as_secs_f64());
        for &idx in &ple_feeds[1..] {
            feeds[idx] = out.clone();
        }
        feeds[ple_feeds[0]] = out;
        Ok(dt)
    }
}
