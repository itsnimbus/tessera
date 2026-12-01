//! Kernel ABI pack manifests and runtime lowering rules.

mod kernel;
#[cfg(test)]
mod pack_test;

use kernel::{AbiEntry, AbiKind, Bound, PackRule};
use serde::Deserialize;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::UNIX_EPOCH;
use tessera_lower::{Backend, LowerPlatform, Rule, Settings};

const MANIFEST_VERSION: u32 = 1;
const MANIFEST_FILE: &str = "pack.json";
const DEFAULT_BLOCK: usize = 128;
const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0100_0000_01b3;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    version: u32,
    #[serde(default)]
    kernels: Vec<EntrySpec>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct EntrySpec {
    abi: String,
    backend: String,
    arch: String,
    file: String,
    entry: String,
    #[serde(default = "default_f32")]
    x_form: String,
    #[serde(default)]
    w_form: Option<String>,
    #[serde(default)]
    w_forms: Vec<String>,
    #[serde(default = "default_f32")]
    y_form: String,
    #[serde(default)]
    o_form: Option<String>,
    tile: [usize; 2],
    threads: usize,
    #[serde(default)]
    dynamic_shared: usize,
    #[serde(default)]
    tensor_core: bool,
    #[serde(default)]
    m: Bound,
    #[serde(default)]
    n: Bound,
    #[serde(default)]
    k: Bound,
    #[serde(default)]
    q_width: Bound,
    #[serde(default)]
    v_width: Bound,
    #[serde(default)]
    turned: Option<bool>,
    #[serde(default)]
    post: Option<u32>,
    #[serde(default)]
    picked: Option<bool>,
    #[serde(default)]
    paged: Option<bool>,
    #[serde(default)]
    block: Option<usize>,
    #[serde(default)]
    k2: Option<u32>,
    #[serde(default)]
    book: Option<u32>,
    #[serde(default)]
    guess: Option<f64>,
}

fn default_f32() -> String {
    "f32".into()
}

type CacheKey = (PathBuf, String, String, u64, u64);

static CACHE: OnceLock<Mutex<HashMap<CacheKey, Vec<&'static Rule>>>> = OnceLock::new();

tessera_lower::rule::scatter! {
    #[scatter(tessera_lower::PACKERS)]
    static PACK_LOADER: tessera_lower::PackRules = load_for_settings;
}

fn load_for_settings(settings: &Settings, platform: &LowerPlatform) -> Vec<&'static Rule> {
    let Some(dir) = settings.kernel_pack.as_deref() else {
        return Vec::new();
    };
    load_pack(dir, platform)
}

/// Loads matching ABI pack rules for `platform` from `dir`.
pub(crate) fn load_pack(dir: &Path, platform: &LowerPlatform) -> Vec<&'static Rule> {
    if platform.backend.is_empty() || platform.arch.is_empty() {
        return Vec::new();
    }
    let Some((manifest_path, root)) = find_manifest(dir, &platform.arch) else {
        return Vec::new();
    };
    let Some((mtime, len)) = file_stamp(&manifest_path) else {
        return Vec::new();
    };
    let key = (
        manifest_path.clone(),
        platform.backend.clone(),
        platform.arch.clone(),
        mtime,
        len,
    );
    let cache = CACHE.get_or_init(Mutex::default);
    if let Some(hit) = cache.lock().expect("pack cache").get(&key) {
        return hit.clone();
    }
    let rules = parse_rules(&manifest_path, &root, platform).unwrap_or_default();
    cache.lock().expect("pack cache").insert(key, rules.clone());
    rules
}

fn find_manifest(dir: &Path, arch: &str) -> Option<(PathBuf, PathBuf)> {
    let nested_dir = dir.join(arch);
    let nested = nested_dir.join(MANIFEST_FILE);
    if nested.is_file() {
        return Some((nested, nested_dir));
    }
    let flat = dir.join(MANIFEST_FILE);
    if flat.is_file() {
        return Some((flat, dir.to_path_buf()));
    }
    None
}

fn file_stamp(path: &Path) -> Option<(u64, u64)> {
    let meta = std::fs::metadata(path).ok()?;
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos() as u64);
    Some((mtime, meta.len()))
}

fn hash_bytes(bytes: &[u8]) -> u64 {
    let mut h = FNV_OFFSET;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

fn strip_arch(s: &str) -> &str {
    s.strip_suffix('a')
        .or_else(|| s.strip_suffix('f'))
        .unwrap_or(s)
}

fn arch_matches(spec: &str, platform: &str) -> bool {
    spec == platform || (spec.starts_with("sm_") && strip_arch(spec) == strip_arch(platform))
}

fn leak_str(s: String) -> &'static str {
    Box::leak(s.into_boxed_str())
}

fn parse_rules(
    manifest_path: &Path,
    root: &Path,
    platform: &LowerPlatform,
) -> Option<Vec<&'static Rule>> {
    let raw = std::fs::read_to_string(manifest_path).ok()?;
    let manifest: Manifest = serde_json::from_str(&raw).ok()?;
    if manifest.version != MANIFEST_VERSION {
        return None;
    }
    let mut grouped: [Vec<Arc<AbiEntry>>; 5] = Default::default();
    for mut spec in manifest.kernels {
        let Some(kind) = AbiKind::parse(&spec.abi) else {
            continue;
        };
        if spec.backend != platform.backend || !arch_matches(&spec.arch, &platform.arch) {
            continue;
        }
        let Some(backend) = Backend::named(&spec.backend) else {
            continue;
        };
        if let Some(single) = spec.w_form.take() {
            spec.w_forms.push(single);
        }
        if spec.w_forms.is_empty()
            || spec.tile[0] == 0
            || spec.tile[1] == 0
            || spec.threads == 0
            || spec.entry.is_empty()
        {
            continue;
        }
        let path = root.join(&spec.file);
        let Ok(bytes) = std::fs::read(&path) else {
            continue;
        };
        if bytes.is_empty() {
            continue;
        }
        let digest = hash_bytes(&bytes);
        let name = leak_str(format!("abi:{}:{}", spec.abi, spec.entry));
        let entry = Arc::new(AbiEntry {
            name,
            abi: spec.abi,
            backend,
            path,
            entry: spec.entry,
            digest,
            x_form: spec.x_form,
            w_forms: spec.w_forms,
            y_form: spec.y_form,
            o_form: spec.o_form,
            tile: spec.tile,
            threads: spec.threads,
            dynamic_shared: spec.dynamic_shared,
            tensor_core: spec.tensor_core,
            m: spec.m,
            n: spec.n,
            k: spec.k,
            q_width: spec.q_width,
            v_width: spec.v_width,
            turned: spec.turned,
            post: spec.post,
            picked: spec.picked,
            paged: spec.paged,
            block: spec.block.unwrap_or(DEFAULT_BLOCK),
            k2: spec.k2,
            book: spec.book,
            guess: spec.guess,
        });
        grouped[kind.slot()].push(entry);
    }
    Some(build_rules(grouped))
}

fn build_rules(grouped: [Vec<Arc<AbiEntry>>; 5]) -> Vec<&'static Rule> {
    let mut out = Vec::new();
    let specs = [
        ("abi_matmul", AbiKind::Matmul),
        ("abi_picked_matmul", AbiKind::PickedMatmul),
        ("abi_dense_coded", AbiKind::DenseCoded),
        ("abi_coded", AbiKind::Coded),
        ("abi_attend", AbiKind::Attend),
    ];
    for ((name, kind), entries) in specs.into_iter().zip(grouped) {
        if entries.is_empty() {
            continue;
        }
        let lacks = entries[0].backend.others();
        out.push(Rule::made(
            name,
            module_path!(),
            PackRule::new(kind, lacks, entries),
        ));
    }
    out
}
