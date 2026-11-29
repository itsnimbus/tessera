//! Compiled kernels, shared by the GPU runners.

use crate::Error;
use crate::overrides::{self, Overrides};
use crate::profile::format_attrs;
use crate::run::{Outcome, Reload};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use tessera_codegen::Dialect;
use tessera_gpukit::backend::Backend;
use tessera_gpukit::device::{Device, KernelAttrs};
use tessera_gpukit::launch::THREADS_PER_BLOCK;
use tessera_lower::{Launch, Plan, Shape, Source, Step};

/// A fixed kernel's text for `backend`, and its entry.
pub(crate) fn fixed_text(
    source: &Source,
    backend: Backend,
) -> Option<(&'static str, &'static str)> {
    let Source::Fixed { text, entry } = *source else {
        return None;
    };
    Some((text[backend], entry))
}

/// The largest group among the launches of `step`.
pub(crate) fn group(step: &Step) -> usize {
    let threads = |l: Launch| match l.shape {
        Shape::Grid { threads, .. } => threads,
        Shape::Line(_) | Shape::Runtime(_) => THREADS_PER_BLOCK as usize,
    };
    step.launches().into_iter().map(threads).max().unwrap_or(1)
}

/// Block width used when launching `step`.
fn launch_threads(step: &Step) -> u32 {
    let threads = |l: Launch| match l.shape {
        Shape::Grid { threads, .. } => threads as u32,
        Shape::Line(n) => THREADS_PER_BLOCK.min(n.max(1) as u32),
        Shape::Runtime(_) => THREADS_PER_BLOCK,
    };
    step.launches().into_iter().map(threads).max().unwrap_or(1)
}

/// Resource counts and active CTAs/SM for each step.
pub(crate) fn step_attrs<D: Device>(
    ctx: &D,
    plan: &Plan,
    kernels: &[D::Kernel],
    resident: &[bool],
    files: Option<&Overrides<D::Kernel>>,
    ids: Option<&[usize]>,
) -> Vec<Option<KernelAttrs>> {
    let mut out = Vec::with_capacity(plan.steps.len());
    let mut seen: HashMap<(usize, u32, u32), Option<KernelAttrs>> = HashMap::new();
    for i in 0..plan.steps.len() {
        let step = &plan.steps[i];
        let (threads, shared) = match step.kernel.resident().filter(|_| resident[i]) {
            Some(r) => (r.threads, r.shared),
            None => {
                let over = files.and_then(|f| f.launch(overrides::entry(&step.kernel.source())));
                let threads = over
                    .and_then(|l| l.threads)
                    .unwrap_or_else(|| launch_threads(step));
                let shared = over.and_then(|l| l.dynamic_shared).unwrap_or(
                    u32::try_from(step.kernel.needs().dynamic_shared).unwrap_or(u32::MAX),
                );
                (threads, shared)
            }
        };
        let attr = match ids.filter(|_| files.is_none()) {
            Some(ids) => *seen
                .entry((ids[i], threads, shared))
                .or_insert_with(|| ctx.attrs(&kernels[i], threads, shared)),
            None => ctx.attrs(&kernels[i], threads, shared),
        };
        out.push(attr);
    }
    out
}

/// Logs one notice per spilling kernel entry.
pub(crate) fn log_spills(plan: &Plan, attrs: &[Option<KernelAttrs>], seen: &mut HashSet<String>) {
    for (step, attr) in plan.steps.iter().zip(attrs) {
        let Some(a) = attr.filter(|a| a.local_bytes > 0) else {
            continue;
        };
        let source = step.kernel.source();
        let entry = overrides::entry(&source);
        if seen.insert(entry.to_string()) {
            eprintln!("tessera: spill in {entry}: {}", format_attrs(a));
        }
    }
}

/// Logs a kernel reload, appending compiled attributes when available.
pub(crate) fn log_reload(
    reload: &Reload,
    entries: &[(String, usize)],
    attrs: &[Option<KernelAttrs>],
) {
    let active = matches!(reload.outcome, Outcome::Loaded | Outcome::Planned);
    let stem = reload.path.file_stem().and_then(|s| s.to_str());
    let attr = active
        .then(|| {
            entries
                .iter()
                .find(|(e, _)| Some(e.as_str()) == stem)
                .and_then(|(_, step)| attrs.get(*step).copied().flatten())
        })
        .flatten();
    match attr {
        Some(a) => eprintln!("tessera: {reload} ({})", format_attrs(a)),
        None => eprintln!("tessera: {reload}"),
    }
}

enum Cached<T> {
    Fixed(T, usize, bool),
    Made(HashMap<usize, (T, usize)>),
}

/// Compiled kernels, keyed by `(entry, source_hash)`.
pub(crate) struct Kernels<T> {
    known: HashMap<(Arc<str>, u64), Cached<T>>,
    next_id: usize,
}

impl<T> Default for Kernels<T> {
    fn default() -> Self {
        Self {
            known: HashMap::new(),
            next_id: 0,
        }
    }
}

impl<T> Kernels<T> {
    pub(crate) fn is_empty(&self) -> bool {
        self.known.is_empty()
    }
}

impl<T: Clone> Kernels<T> {
    /// Returns `(kernel, generated, unique_id, has_marks)` for `step`.
    pub(crate) fn get(
        &mut self,
        step: &Step,
        backend: Backend,
        fixed: impl FnOnce(&'static str, &'static str, bool) -> Result<T, Error>,
        made: impl FnOnce(&str, &str) -> Result<T, Error>,
    ) -> Result<(T, bool, usize, bool), Error> {
        let key = step.kernel.identity();
        if let Some(cached) = self.known.get(&key) {
            match cached {
                Cached::Fixed(k, id, marked) => return Ok((k.clone(), false, *id, *marked)),
                Cached::Made(by_g) => {
                    if let Some((k, id)) = by_g.get(&group(step)) {
                        return Ok((k.clone(), true, *id, false));
                    }
                }
            }
        }
        let (source, id) = (step.kernel.source(), self.next_id);
        self.next_id += 1;
        match source {
            Source::Fixed { .. } => {
                let (text, entry) = fixed_text(&source, backend).unwrap_or_default();
                let marked = text.contains("TS_MARK");
                let kernel = fixed(text, entry, marked)?;
                self.known
                    .insert(key, Cached::Fixed(kernel.clone(), id, marked));
                Ok((kernel, false, id, marked))
            }
            Source::Made(body) => {
                let g = group(step);
                let text = body.text().bounded(Dialect::of(backend), Some(g));
                let kernel = made(&text, &body.entry)?;
                if let Cached::Made(by_g) = self
                    .known
                    .entry(key)
                    .or_insert_with(|| Cached::Made(HashMap::new()))
                {
                    by_g.insert(g, (kernel.clone(), id));
                }
                Ok((kernel, true, id, false))
            }
        }
    }
}
