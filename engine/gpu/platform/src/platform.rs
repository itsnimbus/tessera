//! The hardware as asked, plus a table for the rest.

use crate::Limits;
use include_dir::{Dir, include_dir};
use serde::{Deserialize, Serialize};

/// One JSON file per architecture, matched by platform id.
pub(crate) static TABLE: Dir = include_dir!("$CARGO_MANIFEST_DIR/platforms");

/// Architecture facts a driver cannot report.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Row {
    /// Ids this row covers. A trailing star takes any rest.
    pub matches: Vec<String>,
    /// The matrix unit's tile: rows, columns, depth. None: no unit.
    #[serde(default)]
    pub tile: Option<[usize; 3]>,
    /// The unit's fp16 tile with f32 sums, if any.
    #[serde(default)]
    pub fp16_tile: Option<[usize; 3]>,
    /// The unit's bf16 tile with f32 sums, if any.
    #[serde(default)]
    pub bf16_tile: Option<[usize; 3]>,
    /// The unit's block-scaled mxfp8 tile with f32 sums, if any.
    #[serde(default)]
    pub mxfp8_tile: Option<[usize; 3]>,
    /// Whether a launch may overlap the one before it.
    #[serde(default)]
    pub pdl: bool,
    /// Whether kernels read pinned host memory at full speed.
    #[serde(default)]
    pub pinned: bool,
    /// Compiler targets a toolkit check compiles the tile text for.
    #[serde(default)]
    pub check: Vec<String>,
    #[serde(default)]
    pub note: String,
}

/// Every row, in file order. Panics on a bad file.
pub fn rows() -> Vec<Row> {
    let mut files: Vec<_> = TABLE.files().collect();
    files.sort_by_key(|f| f.path().to_path_buf());
    let mut rows = Vec::new();
    for file in files {
        match serde_json::from_slice::<Row>(file.contents()) {
            Ok(row) => rows.push(row),
            Err(e) => panic!("platforms/{}: {e}", file.path().display()),
        }
    }
    rows
}

/// The backend a row's patterns name.
pub fn backend_of(row: &Row) -> &str {
    let first = row.matches.first().map_or("", String::as_str);
    first.split(' ').next().unwrap_or("")
}

/// Platform facts that can change what lowering emits.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LowerPlatform {
    pub backend: String,
    /// The driver's architecture name: sm_121, gfx11_5, apple9.
    pub arch: String,
    pub name: String,
    pub limits: Limits,
    /// Streaming multiprocessors, or compute units.
    pub units: usize,
    /// Bytes a second from clock and bus, or zero.
    pub bandwidth: f64,
    /// Host RAM for CPU weight widening, zero on GPUs.
    #[serde(default, alias = "memory")]
    pub host_memory: u64,
    pub row: Option<Row>,
}

impl LowerPlatform {
    /// The host's backend name.
    pub const HOST: &str = Platform::HOST;

    /// The host, whose executor plays a small matrix unit.
    pub fn host(limits: Limits) -> Self {
        Platform::host(limits).into()
    }

    /// A device not asked yet, with `limits` and a unit.
    pub fn assumed(limits: Limits) -> Self {
        Platform::assumed(limits).into()
    }

    /// The backend and architecture, which rows and samples key on.
    pub fn id(&self) -> String {
        format!("{} {}", self.backend, self.arch)
    }

    /// The matrix unit's tile, if the table lists one.
    pub fn tile(&self) -> Option<[usize; 3]> {
        self.row.as_ref()?.tile
    }

    /// The fp16 tile, if the table lists one.
    pub fn fp16_tile(&self) -> Option<[usize; 3]> {
        self.row.as_ref()?.fp16_tile
    }

    /// The bf16 tile, if the table lists one.
    pub fn bf16_tile(&self) -> Option<[usize; 3]> {
        self.row.as_ref()?.bf16_tile
    }

    /// The block-scaled mxfp8 tile, if the table lists one.
    pub fn mxfp8_tile(&self) -> Option<[usize; 3]> {
        self.row.as_ref()?.mxfp8_tile
    }
}

impl From<Platform> for LowerPlatform {
    fn from(p: Platform) -> Self {
        let host_memory = match p.backend == Platform::HOST {
            true => p.memory,
            false => 0,
        };
        Self {
            backend: p.backend,
            arch: p.arch,
            name: p.name,
            limits: p.limits,
            units: p.units,
            bandwidth: p.bandwidth,
            host_memory,
            row: p.row,
        }
    }
}

impl From<&Platform> for LowerPlatform {
    fn from(p: &Platform) -> Self {
        p.clone().into()
    }
}

/// A device as asked, plus its table row.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Platform {
    pub backend: String,
    /// The driver's architecture name: sm_121, gfx11_5, apple9.
    pub arch: String,
    pub name: String,
    pub driver: String,
    pub limits: Limits,
    /// Streaming multiprocessors, or compute units.
    pub units: usize,
    /// Bytes a second from clock and bus, or zero.
    pub bandwidth: f64,
    pub integrated: bool,
    /// Bytes plans may hold here, or zero when unknown.
    #[serde(default)]
    pub memory: u64,
    pub row: Option<Row>,
}

/// Facts a backend asks its device, before the table.
pub struct Asked {
    pub backend: &'static str,
    pub arch: String,
    pub name: String,
    pub driver: String,
    pub limits: Limits,
    pub units: usize,
    pub bandwidth: f64,
    pub integrated: bool,
    pub memory: u64,
}

impl Platform {
    /// `asked`, with its row found and the row's facts applied.
    pub fn new(asked: Asked) -> Self {
        let id = format!("{} {}", asked.backend, asked.arch);
        let row = row_for(&id);
        let mut limits = asked.limits;
        limits.pdl = row.as_ref().is_some_and(|r| r.pdl);
        Self {
            backend: asked.backend.into(),
            arch: asked.arch,
            name: asked.name,
            driver: asked.driver,
            limits,
            units: asked.units,
            bandwidth: asked.bandwidth,
            integrated: asked.integrated,
            memory: asked.memory,
            row,
        }
    }

    /// The host's backend name.
    pub const HOST: &str = "host";

    /// The host, whose executor plays a small matrix unit.
    pub fn host(limits: Limits) -> Self {
        let mut host = Self {
            backend: Self::HOST.into(),
            arch: "cpu".into(),
            memory: host_memory(),
            ..Self::assumed(limits)
        };
        // The executor also reads fp16 and bf16 parts.
        if let Some(row) = host.row.as_mut() {
            row.fp16_tile = Some([16, 8, 16]);
            row.bf16_tile = Some([16, 8, 16]);
        }
        host
    }

    /// A device not asked yet, with `limits` and a unit.
    pub fn assumed(limits: Limits) -> Self {
        let row = Row {
            tile: Some([8, 8, 8]),
            note: "assumed, not asked".into(),
            ..Row::default()
        };
        Self {
            limits,
            row: Some(row),
            ..Self::default()
        }
    }

    /// Whether the table knows this architecture.
    pub fn tabled(&self) -> bool {
        self.row.is_some()
    }

    /// The bf16 tile, if the table lists one.
    pub fn bf16_tile(&self) -> Option<[usize; 3]> {
        self.row.as_ref()?.bf16_tile
    }

    /// The block-scaled mxfp8 tile, if the table lists one.
    pub fn mxfp8_tile(&self) -> Option<[usize; 3]> {
        self.row.as_ref()?.mxfp8_tile
    }

    /// The subset of fields that can affect lowering.
    pub fn lower(&self) -> LowerPlatform {
        LowerPlatform::from(self)
    }
}

/// The row whose pattern fits `id`, from the embedded table.
pub(crate) fn row_for(id: &str) -> Option<Row> {
    let fits = |pattern: &str| match pattern.strip_suffix('*') {
        Some(head) => id.starts_with(head),
        None => id == pattern,
    };
    rows()
        .into_iter()
        .find(|row| row.matches.iter().any(|p| fits(p)))
}

/// One numeric sysctl, or zero when unknown.
#[cfg(target_os = "macos")]
pub(crate) fn sysctl(name: &std::ffi::CStr) -> u64 {
    unsafe extern "C" {
        fn sysctlbyname(
            name: *const std::ffi::c_char,
            old: *mut std::ffi::c_void,
            len: *mut usize,
            new: *const std::ffi::c_void,
            new_len: usize,
        ) -> std::ffi::c_int;
    }
    let mut value: u64 = 0;
    let mut len = size_of::<u64>();
    let out = (&raw mut value).cast();
    // SAFETY: writes at most `len` bytes, low bytes first.
    let failed = unsafe { sysctlbyname(name.as_ptr(), out, &mut len, std::ptr::null(), 0) };
    if failed != 0 { 0 } else { value }
}

/// Physical memory on this machine, or zero when unknown.
#[cfg(target_os = "macos")]
pub fn host_memory() -> u64 {
    sysctl(c"hw.memsize")
}

/// Host memory free without swapping, or zero when unknown.
#[cfg(target_os = "macos")]
pub fn host_available() -> u64 {
    let pages = [
        c"vm.page_free_count",
        c"vm.page_speculative_count",
        c"vm.page_purgeable_count",
        c"vm.page_pageable_external_count",
    ];
    pages.iter().map(|n| sysctl(n)).sum::<u64>() * sysctl(c"hw.pagesize")
}

/// One `/proc/meminfo` field in bytes, or zero when unknown.
#[cfg(not(target_os = "macos"))]
pub(crate) fn meminfo(field: &str) -> u64 {
    let info = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    let line = info.lines().find_map(|l| l.strip_prefix(field));
    let kib = line.and_then(|l| l.trim().trim_end_matches("kB").trim().parse::<u64>().ok());
    kib.unwrap_or(0) * 1024
}

/// Physical memory on this machine, or zero when unknown.
#[cfg(not(target_os = "macos"))]
pub fn host_memory() -> u64 {
    meminfo("MemTotal:")
}

/// Host memory free without swapping, or zero when unknown.
#[cfg(not(target_os = "macos"))]
pub fn host_available() -> u64 {
    meminfo("MemAvailable:")
}

/// Free host memory, under any cgroup v2 limit.
#[cfg(not(target_os = "macos"))]
pub fn host_headroom() -> u64 {
    let free = host_available();
    let own = std::fs::read_to_string("/proc/self/cgroup").unwrap_or_default();
    let Some(group) = own.lines().find_map(|l| l.strip_prefix("0::")) else {
        return free;
    };
    let dir = std::path::Path::new("/sys/fs/cgroup").join(group.trim_start_matches('/'));
    let read = |name: &str| std::fs::read_to_string(dir.join(name)).ok();
    let num = |name: &str| read(name)?.trim().parse::<u64>().ok();
    let (Some(max), Some(used)) = (num("memory.max"), num("memory.current")) else {
        return free;
    };
    // Inactive page cache is reclaimable, as in `MemAvailable`.
    let stat = read("memory.stat").unwrap_or_default();
    let cache = stat.lines().find_map(|l| l.strip_prefix("inactive_file "));
    let cache = cache
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(0);
    let left = max.saturating_sub(used.saturating_sub(cache));
    if free == 0 { left } else { free.min(left) }
}

/// Free host memory.
#[cfg(target_os = "macos")]
pub fn host_headroom() -> u64 {
    host_available()
}
