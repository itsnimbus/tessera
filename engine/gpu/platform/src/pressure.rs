//! Host memory pressure and other users of a GPU.

use std::fmt::Write;

/// How hard the OS works to find free memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Level {
    Normal,
    High,
    Critical,
}

impl Level {
    fn word(self) -> &'static str {
        match self {
            Level::Normal => "normal",
            Level::High => "high",
            Level::Critical => "critical",
        }
    }
}

/// Physical page fragmentation from Linux `/proc/buddyinfo`.
#[derive(Clone, Debug, PartialEq)]
pub struct Fragmentation {
    pub level: Level,
    /// Share of free buddy memory below `block_bytes`.
    pub unusable: f64,
    /// Target contiguous block size in bytes.
    pub block_bytes: u64,
    /// Largest free contiguous block in bytes.
    pub largest_bytes: u64,
}

/// Host memory pressure, with the numbers behind its level.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Memory {
    pub level: Option<Level>,
    /// PSI `some` and `full` avg10, in percent.
    pub stall: Option<[f64; 2]>,
    /// Bytes free without swapping.
    pub available: Option<u64>,
    /// Physical page fragmentation of free host memory.
    pub fragmentation: Option<Fragmentation>,
}

/// One other process on the same device.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Process {
    pub pid: u32,
    pub name: Option<String>,
}

/// One look at the machine. `None` is unknown.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Snapshot {
    pub memory: Memory,
    pub others: Option<Vec<Process>>,
}

/// A device that may share the machine with other work.
pub trait Pressure {
    /// Other processes on this device, without this one.
    fn others(&self) -> Option<Vec<Process>> {
        None
    }

    fn snapshot(&self) -> Snapshot {
        Snapshot {
            memory: memory(),
            others: self.others(),
        }
    }
}

/// A device whose backend cannot list other users.
pub struct Unshared;
impl Pressure for Unshared {}

impl Snapshot {
    /// One line per problem, none when normal or unknown.
    pub fn warnings(&self) -> Vec<String> {
        let mut out = Vec::new();
        let level = self.memory.level.unwrap_or(Level::Normal);
        if level > Level::Normal {
            let word = level.word();
            let why = self.memory.reason();
            out.push(format!(
                "warning: memory pressure is {word}{why}; load may be slow"
            ));
        }
        if let Some(frag) = &self.memory.fragmentation
            && frag.level > Level::Normal
        {
            let word = frag.level.word();
            let pct = (frag.unusable * 100.0).round() as u64;
            let block = size_label(frag.block_bytes);
            let largest = size_label(frag.largest_bytes);
            out.push(format!(
                "warning: memory fragmentation is {word} \
                 ({pct}% below {block}, largest block {largest}); \
                 drop caches and compact memory or reboot"
            ));
        }
        if let Some(others) = self.others.as_deref().filter(|o| !o.is_empty()) {
            let (noun, verb) = match others.len() {
                1 => ("process", "is"),
                _ => ("processes", "are"),
            };
            let mut list = String::new();
            for (at, p) in others.iter().enumerate() {
                let sep = if at == 0 { "" } else { ", " };
                let _ = write!(list, "{sep}{}", p.pid);
                if let Some(name) = &p.name {
                    let _ = write!(list, " {name}");
                }
            }
            let n = others.len();
            out.push(format!(
                "warning: {n} other {noun} {verb} using this GPU (pids {list}); \
                 load and first compile may be slow"
            ));
        }
        out
    }
}

impl Memory {
    /// The numbers behind the level, in parentheses.
    fn reason(&self) -> String {
        let mut parts = Vec::new();
        if let Some([some, full]) = self.stall {
            parts.push(format!("PSI some {some:.0}%, full {full:.0}%"));
        }
        if let Some(bytes) = self.available {
            parts.push(format!("{:.1} GB available", bytes as f64 / 1e9));
        }
        match parts.is_empty() {
            true => String::new(),
            false => format!(" ({})", parts.join(", ")),
        }
    }
}

/// `some` and `full` avg10 from `/proc/pressure/memory` text.
pub(crate) fn psi_stall(text: &str) -> Option<[f64; 2]> {
    let avg10 = |kind: &str| {
        let line = text.lines().find_map(|l| l.strip_prefix(kind))?;
        let field = line
            .split_whitespace()
            .find_map(|f| f.strip_prefix("avg10="))?;
        field.parse::<f64>().ok()
    };
    Some([avg10("some ")?, avg10("full ")?])
}

/// The level PSI stall shows, after Android's lmkd defaults.
pub(crate) fn psi_level([some, full]: [f64; 2]) -> Level {
    // lmkd: 700 ms per 1 s fully stalled is critical.
    if full >= 70.0 {
        return Level::Critical;
    }
    // lmkd: 70 ms per 1 s stalled is pressure.
    if full >= 7.0 || some >= 7.0 {
        return Level::High;
    }
    Level::Normal
}

/// The level `kern.memorystatus_vm_pressure_level` names.
pub(crate) fn darwin_level(raw: u64) -> Option<Level> {
    match raw {
        1 => Some(Level::Normal),
        2 => Some(Level::High),
        4 => Some(Level::Critical),
        _ => None,
    }
}

/// Byte size in MiB or KiB.
fn size_label(bytes: u64) -> String {
    const MIB: u64 = 1 << 20;
    const KIB: u64 = 1 << 10;
    if bytes >= MIB && bytes.is_multiple_of(MIB) {
        format!("{} MiB", bytes / MIB)
    } else if bytes >= KIB {
        format!("{} KiB", bytes / KIB)
    } else {
        format!("{bytes} B")
    }
}

/// Fragmentation severity from the unusable free-memory share.
pub(crate) fn frag_level(unusable: f64) -> Level {
    if unusable >= 0.95 {
        return Level::Critical;
    }
    if unusable >= 0.75 {
        return Level::High;
    }
    Level::Normal
}

/// Fragmentation across `Normal` and `Movable` zones in `/proc/buddyinfo`.
pub(crate) fn buddy_frag(
    text: &str,
    page_bytes: u64,
    block_bytes: u64,
    available: Option<u64>,
) -> Option<Fragmentation> {
    if page_bytes == 0
        || !page_bytes.is_power_of_two()
        || block_bytes < page_bytes
        || !block_bytes.is_power_of_two()
    {
        return None;
    }
    let want = (block_bytes / page_bytes).trailing_zeros() as usize;
    let mut zones = Vec::new();
    let mut max_order = 0usize;
    for line in text.lines() {
        let Some((_, rest)) = line.split_once("zone ") else {
            continue;
        };
        let mut fields = rest.split_whitespace();
        let Some(name) = fields.next() else {
            continue;
        };
        if !matches!(name, "Normal" | "Movable") {
            continue;
        }
        let mut counts = Vec::new();
        for field in fields {
            counts.push(field.parse::<u64>().ok()?);
        }
        if !counts.is_empty() {
            max_order = max_order.max(counts.len() - 1);
            zones.push(counts);
        }
    }
    if zones.is_empty() || max_order >= 64 {
        return None;
    }
    let target = want.min(max_order);
    let target_bytes = page_bytes.checked_shl(target as u32)?;
    let mut total_pages = 0u128;
    let mut below_pages = 0u128;
    let mut largest_order = None;
    for counts in &zones {
        for (order, &count) in counts.iter().enumerate() {
            if count == 0 {
                continue;
            }
            let pages = (count as u128) << order;
            total_pages += pages;
            if order < target {
                below_pages += pages;
            }
            largest_order = Some(largest_order.map_or(order, |cur: usize| cur.max(order)));
        }
    }
    if total_pages == 0 {
        return None;
    }
    let free_bytes = total_pages.saturating_mul(page_bytes as u128);
    // Skip when free buddy RAM is mostly warm cache.
    if free_bytes < (target_bytes as u128) * 4 {
        return None;
    }
    if let Some(avail) = available
        && avail > 0
        && free_bytes < (avail as u128) / 2
    {
        return None;
    }
    let unusable = below_pages as f64 / total_pages as f64;
    let largest_bytes = largest_order
        .and_then(|o| page_bytes.checked_shl(o as u32))
        .unwrap_or(0);
    Some(Fragmentation {
        level: frag_level(unusable),
        unusable,
        block_bytes: target_bytes,
        largest_bytes,
    })
}

/// Linux base page size in bytes, or zero elsewhere.
fn linux_page_bytes() -> u64 {
    #[cfg(target_os = "linux")]
    {
        unsafe extern "C" {
            fn getpagesize() -> std::ffi::c_int;
        }
        // SAFETY: `getpagesize` reads the process page size.
        u64::try_from(unsafe { getpagesize() }).unwrap_or(0)
    }
    #[cfg(not(target_os = "linux"))]
    0
}

/// Linux PMD hugepage size in bytes, or 2 MiB.
fn linux_block_bytes() -> u64 {
    #[cfg(target_os = "linux")]
    {
        let huge = crate::platform::meminfo("Hugepagesize:");
        if huge > 0 {
            return huge;
        }
    }
    2 * 1024 * 1024
}

/// Linux physical memory fragmentation, or `None` elsewhere.
fn fragmentation(available: Option<u64>) -> Option<Fragmentation> {
    let page = linux_page_bytes();
    if page == 0 {
        return None;
    }
    let text = std::fs::read_to_string("/proc/buddyinfo").ok()?;
    buddy_frag(&text, page, linux_block_bytes(), available)
}

/// Host memory pressure now.
pub fn memory() -> Memory {
    let available = Some(crate::platform::host_available()).filter(|&b| b > 0);
    if let Some(level) = darwin_level(darwin_raw()) {
        let level = Some(level);
        return Memory {
            level,
            available,
            ..Memory::default()
        };
    }
    let psi = std::fs::read_to_string("/proc/pressure/memory").ok();
    let stall = psi.as_deref().and_then(psi_stall);
    Memory {
        level: stall.map(psi_level),
        stall,
        available,
        fragmentation: fragmentation(available),
    }
}

/// `kern.memorystatus_vm_pressure_level`, or zero off macOS.
fn darwin_raw() -> u64 {
    #[cfg(target_os = "macos")]
    return crate::platform::sysctl(c"kern.memorystatus_vm_pressure_level");
    #[cfg(not(target_os = "macos"))]
    0
}
