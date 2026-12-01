//! Plain knob registration, scoped lookup, and explain tracing.

use crate::module::table::{acts, tabled, value};
use crate::module::{Entry, Target};
use crate::rule::gather;
use serde::{Deserialize, Serialize};
use std::sync::{Arc, Mutex, OnceLock};
use tessera_graph::same_text;

/// One shape number a kernel reads, with its legal range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Knob {
    pub kernel: &'static str,
    pub name: &'static str,
    pub least: u64,
    pub most: u64,
    pub default: Option<u64>,
}

gather! {
    #[gather]
    pub static KNOBS: scattered_collect::ScatteredSlice<Knob>;
}

/// Built-in plan override entries declared by one `knob_table!` block.
#[derive(Clone, Copy, Debug)]
pub struct KnobTable {
    pub kernel: &'static str,
    pub file: &'static str,
    pub entries: &'static [Entry<'static>],
}

gather! {
    #[gather]
    pub static KNOB_TABLES: scattered_collect::ScatteredSlice<KnobTable>;
}

static GUEST_KNOBS: OnceLock<Mutex<Vec<Knob>>> = OnceLock::new();

/// Registers a runtime knob for validation and lookup.
pub fn register_knob(knob: Knob) {
    let mut guard = GUEST_KNOBS
        .get_or_init(Mutex::default)
        .lock()
        .expect("knobs");
    let same = |k: &Knob| k.kernel == knob.kernel && k.name == knob.name;
    if KNOBS.iter().any(same) {
        return;
    }
    if let Some(slot) = guard
        .iter_mut()
        .find(|k| k.kernel == knob.kernel && k.name == knob.name)
    {
        *slot = knob;
    } else {
        guard.push(knob);
    }
}

/// Every registered knob, static and guest, by kernel and name.
pub fn knobs() -> Vec<Knob> {
    let mut all: Vec<Knob> = KNOBS.iter().copied().collect();
    let guard = GUEST_KNOBS
        .get_or_init(Mutex::default)
        .lock()
        .expect("knobs");
    all.extend(guard.iter().copied());
    all.sort_by_key(|k| (k.kernel, k.name));
    all
}

/// Finds a registered static or guest knob.
pub fn find_knob(kernel: &str, name: &str) -> Option<Knob> {
    if let Some(k) = KNOBS.iter().find(|k| k.kernel == kernel && k.name == name) {
        return Some(*k);
    }
    let guard = GUEST_KNOBS
        .get_or_init(Mutex::default)
        .lock()
        .expect("knobs");
    guard
        .iter()
        .find(|k| k.kernel == kernel && k.name == name)
        .copied()
}

/// Each empty range, bad default or entry, and duplicate name.
pub fn knob_faults() -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = Vec::new();
    for k in KNOBS.iter() {
        let spot = (k.kernel, k.name);
        if k.least > k.most {
            out.push(format!("{}:{} has an empty range", k.kernel, k.name));
        }
        if let Some(val) = k.default
            && !(k.least..=k.most).contains(&val)
        {
            out.push(format!(
                "{}:{} default {val} is outside {}..={}",
                k.kernel, k.name, k.least, k.most
            ));
        }
        if seen.contains(&spot) {
            out.push(format!("{}:{} is declared twice", k.kernel, k.name));
        }
        seen.push(spot);
    }
    for table in KNOB_TABLES.iter() {
        for e in table.entries {
            let at = format!("{} ({}:{})", table.file, table.kernel, e.name);
            if let Some(chip) = e.chip
                && !tabled(chip, None)
            {
                out.push(format!("{at} chip `{chip}` is outside the platform tables"));
            }
            match find_knob(table.kernel, e.name) {
                Some(k) if !(k.least..=k.most).contains(&(e.value as u64)) => {
                    out.push(format!(
                        "{at} entry {} is outside {}..={}",
                        e.value, k.least, k.most
                    ));
                }
                None => out.push(format!("{at} entry has no knob")),
                _ => {}
            }
        }
    }
    out
}

/// The fault of the first entry that changes nothing.
pub const fn idle_knobs(knobs: &[Knob], entries: &[Entry<'static>]) -> Option<&'static str> {
    let mut i = 0;
    while i < entries.len() {
        let mut found = None;
        let mut j = 0;
        while j < knobs.len() {
            if same_text(knobs[j].name, entries[i].name) {
                found = Some(knobs[j].default);
                break;
            }
            j += 1;
        }
        let Some(default) = found else {
            panic!("no such knob");
        };
        let base = if let Some(v) = default {
            Some(v as usize)
        } else {
            None
        };
        if !acts(base, [&[], entries], i) {
            return Some(entries[i].fault);
        }
        i += 1;
    }
    None
}

/// Declares a typed knob table with optional plan overrides.
#[macro_export]
macro_rules! knob_table {
    (kernel $kernel:literal; $($lines:tt)*) => {
        $crate::knob_table!(@split [$kernel, Tune] [] [] $($lines)*);
    };
    (kernel $kernel:literal as $ty:ident; $($lines:tt)*) => {
        $crate::knob_table!(@split [$kernel, $ty] [] [] $($lines)*);
    };
    (@split $head:tt [$($decl:tt)*] $entries:tt $name:ident = $default:expr, knob $range:expr; $($rest:tt)*) => {
        $crate::knob_table!(@split $head [$($decl)* { fixed $name = $default, $range }] $entries $($rest)*);
    };
    (@split $head:tt [$($decl:tt)*] $entries:tt $name:ident, knob $range:expr, unset; $($rest:tt)*) => {
        $crate::knob_table!(@split $head [$($decl)* { unset $name, $range }] $entries $($rest)*);
    };
    (@split $head:tt [$($decl:tt)*] $entries:tt $name:ident, knob $range:expr, dynamic; $($rest:tt)*) => {
        $crate::knob_table!(@split $head [$($decl)* { dynamic $name, $range }] $entries $($rest)*);
    };
    (@split $head:tt $decl:tt [$($entry:tt)*] $name:ident = $value:expr $(, rows $rows:expr)? $(, chip $chip:expr)?; $($rest:tt)*) => {
        $crate::knob_table!(@split $head $decl [$($entry)* { $name = $value, [$($rows)?], [$($chip)?] }] $($rest)*);
    };
    (@split [$kernel:literal, $ty:ident] [$($decl:tt)*] [$($entry:tt)*]) => {
        $crate::knob_table!(@emit $kernel, $ty, [$($decl)*], [$($entry)*]);
    };
    (@knob_val $kernel:literal, { fixed $name:ident = $default:expr, $range:expr }) => {
        $crate::Knob { kernel: $kernel, name: stringify!($name), least: *$range.start(), most: *$range.end(), default: Some($default as u64) }
    };
    (@knob_val $kernel:literal, { $kind:ident $name:ident, $range:expr }) => {
        $crate::Knob { kernel: $kernel, name: stringify!($name), least: *$range.start(), most: *$range.end(), default: None }
    };
    (@getter { fixed $name:ident = $default:expr, $range:expr }) => {
        pub(crate) fn $name(&self) -> usize {
            self.knobs.read_default(Self::KERNEL, stringify!($name), self.target.as_ref(), Self::ENTRIES, $default)
        }
    };
    (@getter { unset $name:ident, $range:expr }) => {
        pub(crate) fn $name(&self) -> Option<usize> {
            self.knobs.read_opt(Self::KERNEL, stringify!($name), self.target.as_ref(), Self::ENTRIES)
        }
    };
    (@getter { dynamic $name:ident, $range:expr }) => {
        pub(crate) fn $name(&self, fallback: impl FnOnce() -> usize) -> usize {
            self.knobs.read_or(Self::KERNEL, stringify!($name), self.target.as_ref(), Self::ENTRIES, fallback)
        }
    };
    (@emit $kernel:literal, $ty:ident, [$($decl:tt)*], [$({ $($entry:tt)* })*]) => {
        /// Typed knob reader for this kernel.
        #[derive(Clone, Copy)]
        pub(crate) struct $ty<'a> {
            knobs: &'a $crate::Knobs,
            target: Option<$crate::module::Target<'a>>,
        }

        #[allow(dead_code)]
        impl<'a> $ty<'a> {
            const KERNEL: &'static str = $kernel;
            const ENTRIES: &'static [$crate::module::Entry<'static>] =
                &[$($crate::kernel_base!(@entry $($entry)*)),*];

            pub(crate) fn of(knobs: &'a $crate::Knobs) -> Self {
                Self { knobs, target: None }
            }

            pub(crate) fn at(knobs: &'a $crate::Knobs, target: $crate::module::Target<'a>) -> Self {
                Self { knobs, target: Some(target) }
            }

            $($crate::knob_table!(@getter $decl);)*
        }

        const _: () = {
            const DECLS: &[$crate::Knob] = &[$($crate::knob_table!(@knob_val $kernel, $decl)),*];
            if let Some(fault) = $crate::idle_knobs(DECLS, $ty::ENTRIES) {
                panic!("{}", fault);
            }
            $crate::rule::scatter! {
                #[scatter($crate::KNOB_TABLES)]
                static TABLE: $crate::KnobTable = $crate::KnobTable {
                    kernel: $kernel,
                    file: file!(),
                    entries: $ty::ENTRIES,
                };
            }
        };
        $(
            const _: () = {
                $crate::rule::scatter! {
                    #[scatter($crate::KNOBS)]
                    static KNOB: $crate::Knob = $crate::knob_table!(@knob_val $kernel, $decl);
                }
            };
        )*
    };
}

/// Declares a knob that shape rules may set.
#[macro_export]
macro_rules! knob {
    ($kernel:literal, $name:literal, $least:expr, $most:expr) => {
        $crate::knob!(@emit $kernel, $name, $least, $most, None);
    };
    ($kernel:literal, $name:literal, $least:expr, $most:expr, unset) => {
        $crate::knob!(@emit $kernel, $name, $least, $most, None);
    };
    ($kernel:literal, $name:literal, $least:expr, $most:expr, $default:expr) => {
        $crate::knob!(@emit $kernel, $name, $least, $most, Some($default as u64));
    };
    (@emit $kernel:literal, $name:literal, $least:expr, $most:expr, $default:expr) => {
        const _: () = {
            $crate::rule::scatter! {
                #[scatter($crate::KNOBS)]
                static KNOB: $crate::Knob = $crate::Knob {
                    kernel: $kernel,
                    name: $name,
                    least: $least,
                    most: $most,
                    default: $default,
                };
            }
        };
    };
}

fn default_of(kernel: &str, knob: &str) -> usize {
    find_knob(kernel, knob)
        .and_then(|k| k.default)
        .unwrap_or_else(|| panic!("knob `{kernel}:{knob}` has no registered default")) as usize
}

/// One plain knob read observed while explaining a plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KnobRead {
    pub rule: &'static str,
    pub kernel: String,
    pub name: String,
    pub value: Option<usize>,
    pub default: Option<u64>,
    pub from: &'static str,
    pub chosen: bool,
}

#[derive(Debug)]
struct KnobTrace {
    active: bool,
    rule: &'static str,
    reads: Vec<KnobRead>,
}

/// The plan scope a bound `Knobs` resolves against.
#[derive(Clone, Debug)]
struct Scope {
    rows: Option<u64>,
    chip: String,
}

/// Kernel shape values by `kernel:knob`. The last match wins.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(try_from = "Vec<(String, u64)>", into = "Vec<(String, u64)>")]
pub struct Knobs {
    entries: Vec<(String, u64)>,
    scope: Option<Scope>,
    trace: Option<Arc<Mutex<KnobTrace>>>,
}

impl PartialEq for Knobs {
    fn eq(&self, other: &Self) -> bool {
        self.entries == other.entries
    }
}

impl Knobs {
    /// Splits `kernel:knob=value[,tests]` without checking known knobs.
    pub fn split_flag(text: &str) -> Result<(&str, &str, u64), String> {
        let (head, tests) = match text.split_once(',') {
            Some((head, tests)) => (head, Some(tests)),
            None => (text, None),
        };
        let Some((spot, raw)) = head.rsplit_once('=') else {
            return Err(format!("`{text}` is not kernel:knob=value"));
        };
        let Some((kernel, name)) = spot.split_once(':') else {
            return Err(format!("`{text}` is not kernel:knob=value"));
        };
        let value = raw
            .parse::<u64>()
            .map_err(|_| format!("`{text}` is not kernel:knob=value"))?;
        if let Some(tests) = tests {
            Self::entry(&format!("{spot},{tests}"), value)?;
        }
        Ok((kernel, name, value))
    }

    /// The entry a `kernel:knob[,rows=4..8][,chip=name]` spot names.
    fn entry(spot: &str, value: u64) -> Result<(&str, Entry<'_>), String> {
        let bad = || format!("`{spot}` is not kernel:knob[,rows=first..last][,chip=name]");
        let mut parts = spot.split(',');
        let (kernel, name) = parts
            .next()
            .and_then(|p| p.split_once(':'))
            .ok_or_else(bad)?;
        let mut entry = Entry {
            name,
            value: value as usize,
            rows: None,
            chip: None,
            fault: "",
        };
        for part in parts {
            match part.split_once('=') {
                Some(("chip", chip)) if !chip.is_empty() => entry.chip = Some(chip),
                Some(("rows", span)) => {
                    let (from, to) = span.split_once("..").unwrap_or((span, span));
                    let ends = from.parse::<u64>().ok().zip(to.parse::<u64>().ok());
                    entry.rows = Some(ends.filter(|(from, to)| from <= to).ok_or_else(bad)?);
                }
                _ => return Err(bad()),
            }
        }
        Ok((kernel, entry))
    }

    /// Each entry set for `kernel`, in order.
    fn set_for<'a>(&'a self, kernel: &str) -> Vec<Entry<'a>> {
        let mut out = Vec::new();
        for (spot, value) in &self.entries {
            if let Ok((k, entry)) = Self::entry(spot, *value)
                && k == kernel
            {
                out.push(entry);
            }
        }
        out
    }

    /// Sets `kernel:knob[,rows=4..8][,chip=name]`. Both rows ends count.
    pub fn set(&mut self, spot: &str, value: u64) -> Result<(), String> {
        let (kernel, entry) = Self::entry(spot, value)?;
        let mut set = self.set_for(kernel);
        set.push(entry);
        // The flag as typed: the value, then the tests.
        let (head, tests) = spot.split_at(spot.find(',').unwrap_or(spot.len()));
        if !acts(None, [&[], &set], set.len() - 1) {
            return Err(format!("`{head}={value}{tests}` changes nothing"));
        }
        if let Some(chip) = entry.chip.filter(|chip| !tabled(chip, None)) {
            return Err(format!(
                "`{head}={value}{tests}`: chip `{chip}` is outside the platform tables"
            ));
        }
        match find_knob(kernel, entry.name) {
            Some(k) if (k.least..=k.most).contains(&value) => {
                self.entries.push((spot.into(), value));
                Ok(())
            }
            Some(k) => Err(format!("`{spot}` takes {} to {}", k.least, k.most)),
            None => Err(format!("no kernel knob called `{spot}`")),
        }
    }

    /// Parses `kernel:knob=value[,rows=first..last][,chip=name]`.
    pub fn parse(&mut self, text: &str) -> Result<(), String> {
        let (head, tests) = match text.split_once(',') {
            Some((head, tests)) => (head, format!(",{tests}")),
            None => (text, String::new()),
        };
        let pair = head.rsplit_once('=');
        match pair.and_then(|(spot, v)| Some((spot, v.parse().ok()?))) {
            Some((spot, value)) => self.set(&format!("{spot}{tests}"), value),
            None => Err(format!("`{text}` is not kernel:knob=value")),
        }
    }

    /// Binds `rows` and `chip` for `get` lookups.
    pub fn for_plan(&self, rows: Option<u64>, chip: &str) -> Self {
        Self {
            entries: self.entries.clone(),
            scope: Some(Scope {
                rows,
                chip: chip.into(),
            }),
            trace: None,
        }
    }

    /// As `for_plan`, recording plain knob reads during explain.
    pub(crate) fn for_plan_traced(&self, rows: Option<u64>, chip: &str) -> Self {
        Self {
            entries: self.entries.clone(),
            scope: Some(Scope {
                rows,
                chip: chip.into(),
            }),
            trace: Some(Arc::new(Mutex::new(KnobTrace {
                active: true,
                rule: "",
                reads: Vec::new(),
            }))),
        }
    }

    /// Names the rule currently proposing under a traced scope.
    pub(crate) fn set_rule(&self, rule: &'static str) {
        if let Some(trace) = &self.trace
            && let Ok(mut guard) = trace.lock()
        {
            guard.rule = rule;
        }
    }

    /// Stops tracing and returns every recorded plain knob read.
    pub(crate) fn take_reads(&self) -> Vec<KnobRead> {
        let Some(trace) = &self.trace else {
            return Vec::new();
        };
        let Ok(mut guard) = trace.lock() else {
            return Vec::new();
        };
        guard.active = false;
        guard.rule = "";
        std::mem::take(&mut guard.reads)
    }

    /// Untraced lookup at `target`, used by kernel base modules.
    pub(crate) fn lookup_at(&self, kernel: &str, knob: &str, target: &Target) -> Option<usize> {
        value(knob, None, [&[], &self.set_for(kernel)], None, target)
    }

    fn scan(&self, knob: &str, target: Option<&Target>, entries: &[Entry]) -> Option<usize> {
        if entries.is_empty() {
            return None;
        }
        if let Some(t) = target {
            return value(knob, None, [&[], entries], None, t);
        }
        let chip = match &self.scope {
            Some(Scope {
                rows: Some(rows),
                chip,
            }) => {
                return value(
                    knob,
                    None,
                    [&[], entries],
                    None,
                    &Target { rows: *rows, chip },
                );
            }
            Some(Scope { rows: None, chip }) => Some(chip.as_str()),
            None => None,
        };
        let mut out = None;
        for entry in entries {
            if entry.name == knob
                && entry.rows.is_none()
                && entry.chip.is_none_or(|want| chip == Some(want))
            {
                out = Some(entry.value);
            }
        }
        out
    }

    fn record(&self, kernel: &str, knob: &str, value: Option<usize>, from: &'static str) {
        let Some(trace) = &self.trace else {
            return;
        };
        let Ok(mut guard) = trace.lock() else {
            return;
        };
        if !guard.active || guard.rule.is_empty() {
            return;
        }
        let rule = guard.rule;
        let dup = guard.reads.iter().any(|r| {
            r.rule == rule
                && r.kernel == kernel
                && r.name == knob
                && r.value == value
                && r.from == from
        });
        if dup {
            return;
        }
        let default = find_knob(kernel, knob).and_then(|k| k.default);
        guard.reads.push(KnobRead {
            rule,
            kernel: kernel.into(),
            name: knob.into(),
            value,
            default,
            from,
            chosen: false,
        });
    }

    fn hit(
        &self,
        kernel: &str,
        knob: &str,
        target: Option<&Target>,
        entries: &[Entry],
    ) -> (Option<usize>, &'static str) {
        if let Some(v) = self.scan(knob, target, &self.set_for(kernel)) {
            return (Some(v), "recipe");
        }
        if let Some(v) = self.scan(knob, target, entries) {
            return (Some(v), "entry");
        }
        (None, "unset")
    }

    /// Resolves `kernel:knob` through recipe, `entries`, then `default`.
    pub fn read_default(
        &self,
        kernel: &str,
        knob: &str,
        target: Option<&Target>,
        entries: &[Entry],
        default: usize,
    ) -> usize {
        let (val, from) = match self.hit(kernel, knob, target, entries) {
            (Some(v), from) => (v, from),
            (None, _) => (default, "default"),
        };
        if self.trace.is_some() {
            self.record(kernel, knob, Some(val), from);
        }
        val
    }

    /// Resolves an optional `kernel:knob` through recipe, then `entries`.
    pub fn read_opt(
        &self,
        kernel: &str,
        knob: &str,
        target: Option<&Target>,
        entries: &[Entry],
    ) -> Option<usize> {
        let (val, from) = self.hit(kernel, knob, target, entries);
        if self.trace.is_some() {
            self.record(kernel, knob, val, from);
        }
        val
    }

    /// Resolves `kernel:knob` through recipe, `entries`, then `fallback()`.
    pub fn read_or(
        &self,
        kernel: &str,
        knob: &str,
        target: Option<&Target>,
        entries: &[Entry],
        fallback: impl FnOnce() -> usize,
    ) -> usize {
        let (val, from) = match self.hit(kernel, knob, target, entries) {
            (Some(v), from) => (v, from),
            (None, _) => (fallback(), "dynamic"),
        };
        if self.trace.is_some() {
            self.record(kernel, knob, Some(val), from);
        }
        val
    }

    /// The last entry for `knob` that holds at `target`.
    pub fn at(&self, kernel: &str, knob: &str, target: &Target) -> Option<usize> {
        self.read_opt(kernel, knob, Some(target), &[])
    }

    /// The value of `kernel:knob` at this scope.
    pub fn get(&self, kernel: &str, knob: &str) -> Option<usize> {
        self.read_opt(kernel, knob, None, &[])
    }

    /// The value of `kernel:knob`, else its registered default.
    pub fn value(&self, kernel: &str, knob: &str) -> usize {
        self.read_default(kernel, knob, None, &[], default_of(kernel, knob))
    }

    /// The value at `target`, else its registered default.
    pub fn value_at(&self, kernel: &str, knob: &str, target: &Target) -> usize {
        self.read_default(kernel, knob, Some(target), &[], default_of(kernel, knob))
    }

    /// The value of `kernel:knob`, else `fallback()`.
    pub fn get_or(&self, kernel: &str, knob: &str, fallback: impl FnOnce() -> usize) -> usize {
        self.read_or(kernel, knob, None, &[], fallback)
    }

    /// The value at `target`, else `fallback()`.
    pub fn at_or(
        &self,
        kernel: &str,
        knob: &str,
        target: &Target,
        fallback: impl FnOnce() -> usize,
    ) -> usize {
        self.read_or(kernel, knob, Some(target), &[], fallback)
    }

    /// Active `(kernel:knob, value)` pairs for this scope.
    pub fn resolved(&self) -> Vec<(String, u64)> {
        let mut seen = Vec::new();
        let mut out = Vec::new();
        for (spot, value) in &self.entries {
            let Ok((kernel, entry)) = Self::entry(spot, *value) else {
                continue;
            };
            let key = (kernel, entry.name);
            if seen.contains(&key) {
                continue;
            }
            seen.push(key);
            if let Some(got) = self.scan(entry.name, None, &self.set_for(kernel)) {
                out.push((format!("{kernel}:{}", entry.name), got as u64));
            }
        }
        out
    }

    /// These values, then `later`'s.
    pub fn then(&self, later: &Knobs) -> Knobs {
        Knobs {
            entries: self.entries.iter().chain(&later.entries).cloned().collect(),
            scope: later.scope.clone().or_else(|| self.scope.clone()),
            trace: later.trace.clone().or_else(|| self.trace.clone()),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

impl TryFrom<Vec<(String, u64)>> for Knobs {
    type Error = String;

    fn try_from(pairs: Vec<(String, u64)>) -> Result<Self, String> {
        let mut knobs = Knobs::default();
        for (spot, value) in pairs {
            knobs.set(&spot, value)?;
        }
        Ok(knobs)
    }
}

impl From<Knobs> for Vec<(String, u64)> {
    fn from(k: Knobs) -> Self {
        k.entries
    }
}
