//! Compiled kernels, shared by the GPU runners.

use crate::Error;
use crate::overrides::{self, Overrides};
use crate::run::{Outcome, Reload};
use std::collections::{HashMap, HashSet};
use std::path::Path;
use tessera_codegen::Dialect;
use tessera_gpukit::backend::Backend;
use tessera_gpukit::device::{Device, KernelAttrs};
use tessera_gpukit::launch::THREADS_PER_BLOCK;
use tessera_lower::{Launch, Plan, Shape, Source, Step};
use tessera_profile::format_attrs;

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
pub fn group(step: &Step) -> usize {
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
pub fn step_attrs<D: Device>(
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
        let attr = match ids {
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
pub fn log_spills(plan: &Plan, attrs: &[Option<KernelAttrs>], seen: &mut HashSet<String>) {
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
pub fn log_reload(reload: &Reload, entries: &[(String, usize)], attrs: &[Option<KernelAttrs>]) {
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

/// Compiled kernels, by group size and entry.
pub struct Kernels<T> {
    /// With the id of each build.
    made: HashMap<String, (T, usize)>,
    known: HashMap<String, Got<T>>,
    /// Generated texts that `pending` made, by the key of `made`.
    texts: HashMap<String, String>,
    next_id: usize,
}

/// A step's compiled kernel.
#[derive(Clone)]
pub struct Got<T> {
    pub kernel: T,
    pub generated: bool,
    /// Equal for steps that share one build.
    pub id: usize,
    /// Whether the fixed text holds `TS_MARK`.
    pub marked: bool,
}

/// A kernel that needs a build, with its text.
pub enum Pending {
    Fixed {
        text: &'static str,
        entry: &'static str,
    },
    Made {
        /// The keys that `adopt` reads. Equal texts share one build.
        at: Vec<String>,
        text: String,
        entry: String,
    },
}

impl Pending {
    pub fn entry(&self) -> &str {
        match self {
            Self::Fixed { entry, .. } => entry,
            Self::Made { entry, .. } => entry,
        }
    }
}

/// Folds equal jobs. Generated ones join the first one's keys.
pub fn merge(jobs: &mut Vec<Pending>) {
    let mut first: HashMap<&str, usize> = HashMap::new();
    let mut fixed = HashSet::new();
    let mut folded = Vec::new();
    for (i, job) in jobs.iter().enumerate() {
        match job {
            Pending::Fixed { text, entry } => {
                if !fixed.insert((text.as_ptr() as usize, *entry)) {
                    folded.push((i, None));
                }
            }
            Pending::Made { text, .. } => match first.get(text.as_str()) {
                Some(&j) => folded.push((i, Some(j))),
                None => drop(first.insert(text, i)),
            },
        }
    }
    for (i, into) in folded.into_iter().rev() {
        let (Pending::Made { at, .. }, Some(j)) = (jobs.remove(i), into) else {
            continue;
        };
        if let Pending::Made { at: keys, .. } = &mut jobs[j] {
            keys.extend(at);
        }
    }
}

/// One kernel the device builds.
#[derive(Clone, Copy)]
pub enum Job<'a> {
    Fixed {
        text: &'static str,
        entry: &'static str,
    },
    Made {
        text: &'a str,
        entry: &'a str,
    },
}

impl<T> Default for Kernels<T> {
    fn default() -> Self {
        Self {
            made: HashMap::new(),
            known: HashMap::new(),
            texts: HashMap::new(),
            next_id: 0,
        }
    }
}

impl<T> Kernels<T> {
    pub fn is_empty(&self) -> bool {
        self.made.is_empty() && self.known.is_empty()
    }
}

impl<T> Kernels<T> {
    /// Distinct kernels of `steps` that need a build.
    pub fn pending(
        &mut self,
        steps: &[Step],
        backend: Backend,
        ready: impl Fn(Job<'_>) -> bool,
    ) -> Vec<Pending> {
        let mut seen = HashSet::new();
        let mut seen_made = HashSet::new();
        let mut out = Vec::new();
        for step in steps {
            let (_, hash) = step.kernel.identity();
            let key = format!("{:?}@{hash:016x}", step.kernel);
            if self.known.contains_key(&key) {
                continue;
            }
            let source = step.kernel.source();
            match source {
                Source::Fixed { .. } => {
                    let (text, entry) = fixed_text(&source, backend).unwrap_or_default();
                    let job = Job::Fixed { text, entry };
                    if seen.insert((text.as_ptr() as usize, entry)) && !ready(job) {
                        out.push(Pending::Fixed { text, entry });
                    }
                }
                Source::Made(body) => {
                    let at = format!("{}/{}/{hash:016x}", body.entry, group(step));
                    if self.made.contains_key(&at) || !seen_made.insert(at.clone()) {
                        continue;
                    }
                    let text = body.text().bounded(Dialect::of(backend), Some(group(step)));
                    let job = Job::Made {
                        text: &text,
                        entry: &body.entry,
                    };
                    if ready(job) {
                        self.texts.insert(at, text);
                    } else {
                        let entry = body.entry.to_string();
                        out.push(Pending::Made {
                            at: vec![at],
                            text,
                            entry,
                        });
                    }
                }
                Source::Prebuilt { .. } => {}
            }
        }
        merge(&mut out);
        out
    }

    /// Records the kernel built for a `Pending::Made` key.
    pub fn adopt(&mut self, at: &str, kernel: T) {
        let id = self.fresh_id();
        self.made.insert(at.to_string(), (kernel, id));
    }

    fn fresh_id(&mut self) -> usize {
        self.next_id += 1;
        self.next_id
    }
}

impl<T: Clone> Kernels<T> {
    /// `step`'s kernel, compiled or loaded once.
    pub fn get(
        &mut self,
        step: &Step,
        backend: Backend,
        fixed: impl FnOnce(&'static str, &'static str, bool) -> Result<T, Error>,
        made: impl FnOnce(&str, &str) -> Result<T, Error>,
        prebuilt: impl FnOnce(&Path, &str) -> Result<T, Error>,
    ) -> Result<Got<T>, Error> {
        // Key compiled and generated entries on source hash.
        let (_, hash) = step.kernel.identity();
        let key = format!("{:?}@{hash:016x}", step.kernel);
        if let Some(found) = self.known.get(&key) {
            return Ok(found.clone());
        }
        let source = step.kernel.source();
        let found = match source {
            Source::Fixed { .. } => {
                let (text, entry) = fixed_text(&source, backend).unwrap_or_default();
                let marked = text.contains("TS_MARK");
                let kernel = fixed(text, entry, marked)?;
                let id = self.fresh_id();
                Got {
                    kernel,
                    generated: false,
                    id,
                    marked,
                }
            }
            Source::Made(body) => {
                let group = group(step);
                let at = format!("{}/{group}/{hash:016x}", body.entry);
                let (kernel, id) = match self.made.get(&at) {
                    Some(compiled) => compiled.clone(),
                    None => {
                        let text = self.texts.remove(&at).unwrap_or_else(|| {
                            body.text().bounded(Dialect::of(backend), Some(group))
                        });
                        let compiled = (made(&text, &body.entry)?, self.fresh_id());
                        self.made.insert(at, compiled.clone());
                        compiled
                    }
                };
                Got {
                    kernel,
                    generated: true,
                    id,
                    marked: false,
                }
            }
            Source::Prebuilt { path, entry, .. } => {
                let kernel = prebuilt(&path, &entry)?;
                let id = self.fresh_id();
                Got {
                    kernel,
                    generated: false,
                    id,
                    marked: false,
                }
            }
        };
        self.known.insert(key, found.clone());
        Ok(found)
    }
}
