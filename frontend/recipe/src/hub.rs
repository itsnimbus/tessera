//! Model files from Hugging Face, kept by repository and commit.

use crate::dense::{self, SHARD};
pub(crate) use crate::manifest::read_range;
use crate::manifest::{self, Pick};
use crate::{Error, io, pinned};
use serde::Deserialize;
use serde::de::{self, DeserializeSeed, Deserializer, IgnoredAny, MapAccess, SeqAccess, Visitor};
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::LazyLock;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};
use tessera_engine::progress::{Progress, Step, Unit};
use tessera_frontend_settings::{HUB, resolve};

/// File endings a model directory needs. Other files stay remote.
const KEEP: [&str; 5] = [".json", ".safetensors", ".jinja", ".txt", ".model"];

/// PyTorch weights, kept only when a repository has no safetensors.
const PICKLED: [&str; 2] = [".pt", ".bin"];

#[derive(Deserialize)]
struct Info {
    sha: String,
    siblings: Vec<Sibling>,
}

#[derive(Deserialize)]
struct Sibling {
    rfilename: String,
    size: Option<u64>,
}

/// The token and progress each request uses.
#[derive(Clone, Copy)]
pub(crate) struct Get<'a> {
    pub token: Option<&'a str>,
    progress: &'a Progress,
    /// The repository step that file bytes add to.
    pub whole: Option<&'a Step>,
}

/// The file that marks an exlr8 release.
const EXLR8: &str = "dense/exlr8-vocab.safetensors";

/// Dense files of the towers the engine does not run.
const TOWERS: [&str; 2] = ["exlr8-extra-audio.", "exlr8-extra-vision."];

/// The expert width fetched when a recipe names none.
const WIDTH: u32 = 3;

/// Tries without progress before a download fails.
pub(crate) const TRIES: u32 = 8;

/// How long a read waits before the download resumes.
const STALL: Duration = Duration::from_secs(60);

/// How often a download checks its speed.
const WINDOW: Duration = Duration::from_secs(20);

/// Bytes a connection must bring in each `WINDOW`.
const FLOOR: u64 = 8 << 20;

/// Files fetched at once.
const LANES: usize = 4;

/// `owner/name[@revision]`. A loose revision is pinned and printed.
pub fn fetch(
    spec: &str,
    cache: &Path,
    token: Option<&str>,
    progress: &Progress,
    (files, manifest): (Files, Option<&str>),
) -> Result<PathBuf, Error> {
    let (repo, revision) = spec.split_once('@').unwrap_or((spec, "main"));
    let pinned = match pinned(revision) {
        true => format!("{repo}@{revision}"),
        false => {
            let pinned = format!("{repo}@{}", lookup(repo, revision, token)?.sha);
            eprintln!("tesserax: model {pinned}");
            pinned
        }
    };
    snapshot(&pinned, cache, token, progress, None, manifest, files)
}

/// Whether `owner/name[@revision]` exists with safetensors files.
pub fn check_hf(spec: &str, token: Option<&str>) -> Result<(), Error> {
    let (repo, revision) = spec.split_once('@').unwrap_or((spec, "main"));
    lookup(repo, revision, token).map(|_| ())
}

#[derive(Deserialize)]
struct Found {
    id: String,
}

/// The top owner's shortest repository that matches `words`.
pub fn search_hf(words: &str, token: Option<&str>) -> Result<Option<String>, Error> {
    let api = format!("https://{HUB}/api/models");
    let mut request = AGENT.get(&api).query("search", words);
    for (key, value) in [("sort", "downloads"), ("direction", "-1"), ("limit", "20")] {
        request = request.query(key, value);
    }
    request = request.query("filter", "safetensors");
    if let Some(t) = token {
        request = request.set("Authorization", &format!("Bearer {t}"));
    }
    let response = request.call().map_err(http(&api))?;
    let found: Vec<Found> = response
        .into_json()
        .map_err(|e| Error::Http(api.clone(), e.to_string()))?;
    fn owner(id: &str) -> &str {
        id.split('/').next().unwrap_or_default()
    }
    let Some(lead) = found.first().map(|f| owner(&f.id)) else {
        return Ok(None);
    };
    let mut best: Option<&str> = None;
    for f in &found {
        if owner(&f.id) == lead && best.is_none_or(|b| f.id.len() < b.len()) {
            best = Some(&f.id);
        }
    }
    Ok(best.map(String::from))
}

/// Whether `names` holds a safetensors or PyTorch weight file.
pub(crate) fn has_weights(names: &[&str]) -> bool {
    names
        .iter()
        .any(|n| n.ends_with(".safetensors") || PICKLED.iter().any(|ext| n.ends_with(ext)))
}

/// The repository's files at `revision`.
fn lookup(repo: &str, revision: &str, token: Option<&str>) -> Result<Info, Error> {
    let api = format!("https://{HUB}/api/models/{repo}/revision/{revision}?blobs=true");
    let response = get(&api, token).map_err(|e| match *e {
        ureq::Error::Status(401 | 404, _) => {
            let why = "not found, or gated: set HF_TOKEN";
            Error::Http(repo.into(), why.into())
        }
        ureq::Error::Transport(_) => Error::Http(repo.into(), "no network".into()),
        other => http(&api)(other),
    })?;
    let info: Info = response
        .into_json()
        .map_err(|e| Error::Http(repo.into(), e.to_string()))?;
    let names: Vec<&str> = info.siblings.iter().map(|s| s.rfilename.as_str()).collect();
    if !has_weights(&names) {
        return Err(Error::Source(repo.into(), "no weight files"));
    }
    Ok(info)
}

fn get(url: &str, token: Option<&str>) -> Result<ureq::Response, Box<ureq::Error>> {
    get_from(url, token, 0)
}

/// `url` from byte `from` on. A stalled read times out.
fn get_from(url: &str, token: Option<&str>, from: u64) -> Result<ureq::Response, Box<ureq::Error>> {
    let range = (from > 0).then(|| format!("bytes={from}-"));
    get_range(url, token, range.as_deref())
}

/// Shared HTTP client reusing TLS roots and keep-alive pools.
static AGENT: LazyLock<ureq::Agent> =
    LazyLock::new(|| ureq::AgentBuilder::new().timeout_read(STALL).build());

/// `url`, or a `range` of its bytes, timing out stalls.
pub(crate) fn get_range(
    url: &str,
    token: Option<&str>,
    range: Option<&str>,
) -> Result<ureq::Response, Box<ureq::Error>> {
    let mut request = AGENT.get(url);
    if let Some(t) = token {
        request = request.set("Authorization", &format!("Bearer {t}"));
    }
    if let Some(range) = range {
        request = request.set("Range", range);
    }
    request.call().map_err(Box::new)
}

/// The bytes of repository files in a snapshot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Files {
    #[default]
    Whole,
    /// Large safetensors files hold only headers, then zeros.
    Headers,
}

/// Safetensors files at least this large keep only their header.
const LARGE: u64 = 16 << 20;

/// Whether `files` skips bulk bytes for `name`.
pub(crate) fn header_only(files: Files, name: &str, size: u64) -> bool {
    files == Files::Headers
        && (name.ends_with(".safetensors") || name.ends_with(".bin") || name.ends_with(".pack"))
        && size >= LARGE
}

/// Sparse zero-filled placeholder of `size` bytes at `path`.
fn make_sparse(path: &Path, size: u64) -> Result<(), Error> {
    make_parent(path)?;
    let part = part_of(path);
    let file = std::fs::File::create(&part).map_err(io(&part))?;
    file.set_len(size).map_err(io(&part))?;
    std::fs::rename(&part, path).map_err(io(path))
}

/// Header-only files keep tensors up to this size.
const SMALL: u64 = 1 << 16;

/// Small tensors' spans in `header`, joined over short gaps.
pub(crate) fn small_spans(header: &[u8]) -> Vec<(u64, u64)> {
    #[derive(Clone, Copy)]
    enum Kind {
        U64,
        Pair,
        Entry,
    }
    enum Value {
        Skip,
        U64(u64),
        Pair(u64, u64),
    }
    struct Scan(Kind);
    impl<'de> DeserializeSeed<'de> for Scan {
        type Value = Value;
        fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Value, D::Error> {
            d.deserialize_any(self)
        }
    }
    impl<'de> Visitor<'de> for Scan {
        type Value = Value;
        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("a safetensors header value")
        }
        fn visit_u64<E>(self, v: u64) -> Result<Value, E> {
            Ok(match self.0 {
                Kind::U64 => Value::U64(v),
                _ => Value::Skip,
            })
        }
        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Value, A::Error> {
            if !matches!(self.0, Kind::Pair) {
                while seq.next_element::<IgnoredAny>()?.is_some() {}
                return Ok(Value::Skip);
            }
            let mut pair = [0u64; 2];
            let mut n = 0usize;
            while let Some(v) = seq.next_element_seed(Scan(Kind::U64))? {
                if let Value::U64(x) = v {
                    if n < 2 {
                        pair[n] = x;
                    }
                    n += 1;
                }
            }
            Ok(match n {
                2 => Value::Pair(pair[0], pair[1]),
                _ => Value::Skip,
            })
        }
        fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Value, A::Error> {
            if !matches!(self.0, Kind::Entry) {
                while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
                return Ok(Value::Skip);
            }
            let mut span = Value::Skip;
            while let Some(k) = map.next_key::<Cow<'de, str>>()? {
                if k == "data_offsets" {
                    span = map.next_value_seed(Scan(Kind::Pair))?;
                } else {
                    let _: IgnoredAny = map.next_value()?;
                }
            }
            Ok(span)
        }
        fn visit_unit<E>(self) -> Result<Value, E> {
            Ok(Value::Skip)
        }
        fn visit_none<E>(self) -> Result<Value, E> {
            Ok(Value::Skip)
        }
        fn visit_str<E>(self, _: &str) -> Result<Value, E> {
            Ok(Value::Skip)
        }
        fn visit_bool<E>(self, _: bool) -> Result<Value, E> {
            Ok(Value::Skip)
        }
        fn visit_i64<E>(self, _: i64) -> Result<Value, E> {
            Ok(Value::Skip)
        }
        fn visit_f64<E>(self, _: f64) -> Result<Value, E> {
            Ok(Value::Skip)
        }
    }

    struct Table(Vec<(u64, u64)>);
    impl<'de> Deserialize<'de> for Table {
        fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
            struct V;
            impl<'de> Visitor<'de> for V {
                type Value = Table;
                fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                    f.write_str("a safetensors header map")
                }
                fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                    let mut spans = Vec::new();
                    while map.next_key::<IgnoredAny>()?.is_some() {
                        if let Value::Pair(from, to) = map.next_value_seed(Scan(Kind::Entry))?
                            && to >= from
                            && to - from <= SMALL
                        {
                            spans.push((from, to));
                        }
                    }
                    Ok(Table(spans))
                }
            }
            d.deserialize_map(V)
        }
    }

    let spans = serde_json::from_slice::<Table>(header)
        .map(|t| t.0)
        .unwrap_or_default();
    dense::join(spans, SMALL)
}

/// `owner/name@commit`, downloaded into `cache` per width or manifest.
pub(crate) fn snapshot(
    spec: &str,
    cache: &Path,
    token: Option<&str>,
    progress: &Progress,
    width: Option<u32>,
    manifest: Option<&str>,
    files: Files,
) -> Result<PathBuf, Error> {
    let refuse = || Error::Source(spec.into(), "hf weights are owner/name@<commit>");
    let (repo, commit) = spec.split_once('@').ok_or_else(refuse)?;
    if !pinned(commit) {
        return Err(refuse());
    }
    if let Some(name) = manifest
        && (name.is_empty() || name.contains('/') || !safe_path(name))
    {
        return Err(Error::Source(spec.into(), "unsafe manifest name"));
    }
    let marker = match (manifest, width) {
        (Some(name), _) => format!(".complete.{name}"),
        (None, Some(k)) => format!(".complete.k{k}"),
        (None, None) => ".complete".into(),
    };
    let dir = cache.join("hf").join(repo).join(commit);
    if dir.join(&marker).is_file() {
        return Ok(dir);
    }
    // Apart, so header files never pass as whole.
    let dir = match files {
        Files::Whole => dir,
        Files::Headers => cache.join("hf-headers").join(repo).join(commit),
    };
    let done = dir.join(&marker);
    if done.is_file() {
        return Ok(dir);
    }
    let info = lookup(repo, commit, token)?;
    std::fs::create_dir_all(&dir).map_err(io(&dir))?;
    let mut sizes = BTreeMap::new();
    let mut names = Vec::new();
    for sibling in info.siblings {
        sizes.insert(sibling.rfilename.clone(), sibling.size);
        names.push(sibling.rfilename);
    }
    let get = Get {
        token,
        progress,
        whole: None,
    };
    let index = dir.join("model_index.json");
    let folders = if names.iter().any(|n| n == "model_index.json") {
        fetch_file(repo, commit, "model_index.json", &dir, get, None)?;
        Some(components(&index)?)
    } else {
        None
    };
    let (layers, widths) = match manifest.filter(|_| names.iter().any(|n| n == EXLR8)) {
        Some(name) => {
            let (layers, widths) =
                read_manifest((repo, commit, name), (&names, &sizes), (&dir, files), get)?;
            (Some(layers), widths)
        }
        None => Default::default(),
    };
    let mut want = match names.iter().any(|n| n == EXLR8) {
        true => exlr8_files(&names, width.unwrap_or(WIDTH), manifest, layers.as_ref()),
        false => wanted(&names, folders.as_deref()),
    };
    if !want.iter().all(|name| safe_path(name)) {
        return Err(Error::Source(spec.into(), "unsafe file path in repository"));
    }
    // A manifest's shards, or partial ones, take only tensor spans.
    let mut shards = Vec::new();
    for name in &want {
        let ranged = !widths.is_empty() || dense::partial(&dir.join(name));
        if let (true, Some(size)) = (name.starts_with(SHARD) && ranged, sizes[*name]) {
            shards.push((*name, size));
        }
    }
    let shards = match files {
        Files::Whole => shards,
        Files::Headers => Vec::new(),
    };
    let plans = dense::plan((repo, commit), &shards, &dir, &widths, token)?;
    want.retain(|name| !shards.iter().any(|(n, _)| n == name));
    let mut left = 0;
    for plan in &plans {
        left += plan.missing.iter().map(|(a, b)| b - a).sum::<u64>();
    }
    for name in &want {
        let size = sizes.get(*name).copied().flatten().unwrap_or(0);
        if !dir.join(name).is_file() && !header_only(files, name, size) {
            left += size.saturating_sub(held(&part_of(&dir.join(name))));
        }
    }
    let whole = progress.step(format!("download {repo}"), Unit::Bytes, Some(left));
    let inner = whole.progress();
    let get = Get {
        token,
        progress: &inner,
        whole: Some(&whole),
    };
    let sized: Vec<_> = want.iter().map(|n| (*n, sizes[*n])).collect();
    fetch_all((repo, commit), &sized, (&dir, files), get)?;
    dense::fill((repo, commit), &plans, &dir, get)?;
    whole.finish();
    std::fs::write(&done, b"").map_err(io(&done))?;
    Ok(dir)
}

/// Each of `names` into `dir`, `LANES` at a time.
fn fetch_all(
    (repo, commit): (&str, &str),
    names: &[(&str, Option<u64>)],
    (dir, files): (&Path, Files),
    get: Get,
) -> Result<(), Error> {
    let one = |name: &str, size: Option<u64>| match size {
        Some(size) if header_only(files, name, size) && !dir.join(name).is_file() => {
            let path = dir.join(name);
            if name.ends_with(".bin") || name.ends_with(".pack") {
                make_sparse(&path, size)
            } else {
                let url = resolve(repo, commit, name);
                manifest::fetch_header(&url, &path, get.token, size)
            }
        }
        _ => fetch_file(repo, commit, name, dir, get, size),
    };
    in_lanes(names, |&(name, size)| one(name, size))
}

/// `each` over `items`, `LANES` at a time, stopping on errors.
pub(crate) fn in_lanes<T: Sync>(
    items: &[T],
    each: impl Fn(&T) -> Result<(), Error> + Sync,
) -> Result<(), Error> {
    let next = AtomicUsize::new(0);
    let lane = || {
        while let Some(item) = items.get(next.fetch_add(1, Ordering::Relaxed)) {
            if let Err(e) = each(item) {
                next.store(items.len(), Ordering::Relaxed);
                return Err(e);
            }
        }
        Ok(())
    };
    std::thread::scope(|s| {
        let lanes: Vec<_> = (0..LANES).map(|_| s.spawn(lane)).collect();
        let mut result = Ok(());
        for handle in lanes {
            let done = handle.join().expect("a fetch lane panicked");
            result = result.and(done);
        }
        result
    })
}

/// Diffusers component folders that `model_index.json` names.
fn components(index: &Path) -> Result<Vec<String>, Error> {
    let text = std::fs::read_to_string(index).map_err(io(index))?;
    let map: BTreeMap<String, serde_json::Value> = serde_json::from_str(&text)
        .map_err(|e| Error::Http(index.display().to_string(), e.to_string()))?;
    let mut folders = Vec::new();
    for (key, value) in map {
        if value.as_array().is_some_and(|pair| pair.len() == 2) {
            folders.push(key);
        }
    }
    Ok(folders)
}

/// Files to fetch. With `folders`, root weights stay remote.
pub(crate) fn wanted<'a>(names: &'a [String], folders: Option<&[String]>) -> Vec<&'a str> {
    let ends = |name: &str, kinds: &[&str]| kinds.iter().any(|k| name.ends_with(k));
    let safe = names.iter().any(|n| n.ends_with(".safetensors"));
    let mut out = Vec::new();
    for name in names {
        if !(ends(name, &KEEP) || (!safe && ends(name, &PICKLED))) {
            continue;
        }
        let keep = match (name.split_once('/'), folders) {
            (None, None) => true,
            (None, Some(_)) => ends(name, &[".json"]),
            (Some((top, _)), Some(folders)) => folders.iter().any(|f| f == top),
            (Some(_), None) => false,
        };
        if keep {
            out.push(name.as_str());
        }
    }
    out
}

/// Fetches one exlr8 manifest and reads its widths.
fn read_manifest(
    (repo, commit, name): (&str, &str, &str),
    (names, sizes): (&[String], &BTreeMap<String, Option<u64>>),
    (dir, files): (&Path, Files),
    get: Get,
) -> Result<(BTreeMap<usize, BTreeSet<u32>>, dense::Widths), Error> {
    let (label, text) = match manifest::pick_manifest(repo, name, names)? {
        Pick::Json(file) => {
            let size = sizes.get(&file).copied().flatten();
            fetch_file(repo, commit, &file, dir, get, size)?;
            let path = dir.join(&file);
            let text = std::fs::read_to_string(&path).map_err(io(&path))?;
            (path.display().to_string(), text)
        }
        Pick::Safe(file) => {
            let path = dir.join(&file);
            let size = sizes.get(&file).copied().flatten();
            let header = if path.is_file() {
                manifest::read_header(&path)?
            } else if let Some(sz) = size.filter(|&sz| header_only(files, &file, sz)) {
                let url = resolve(repo, commit, &file);
                manifest::fetch_header(&url, &path, get.token, sz)?;
                manifest::read_header(&path)?
            } else {
                let url = resolve(repo, commit, &file);
                manifest::remote_header(&url, get.token, size)?.1
            };
            let label = path.display().to_string();
            let text =
                manifest::safe_manifest(&header).map_err(|e| Error::Http(label.clone(), e))?;
            (label, text)
        }
    };
    let experts = manifest_widths(&text).map_err(|e| Error::Http(label, e))?;
    Ok((experts, dense::manifest_dense(&text)))
}

/// Accumulates positive widths in a bitmask with a `BTreeSet` fallback.
#[derive(Default)]
struct Widths {
    small: u64,
    large: BTreeSet<u32>,
}

impl Widths {
    fn insert(&mut self, k: u32) {
        if k < 64 {
            self.small |= 1u64 << k;
        } else {
            self.large.insert(k);
        }
    }

    fn into_set(mut self, has_shared: bool) -> BTreeSet<u32> {
        if !has_shared && (self.small & 0b110) != 0 {
            self.small |= 1u64 << 3;
        }
        let mut bits = self.small;
        while bits != 0 {
            self.large.insert(bits.trailing_zeros());
            bits &= bits - 1;
        }
        self.large
    }
}

/// Collects positive integer widths directly from JSON scalars or arrays.
struct WidthSeed<'a>(&'a mut Widths);

impl<'de> DeserializeSeed<'de> for WidthSeed<'_> {
    type Value = ();

    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<(), D::Error> {
        struct V<'a>(&'a mut Widths);
        impl<'de> Visitor<'de> for V<'_> {
            type Value = ();
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("expected integer or array width")
            }
            fn visit_u64<E: de::Error>(self, n: u64) -> Result<(), E> {
                let k = u32::try_from(n)
                    .ok()
                    .filter(|&k| k > 0)
                    .ok_or_else(|| E::custom(format!("invalid width {n}")))?;
                self.0.insert(k);
                Ok(())
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
                while seq.next_element_seed(WidthSeed(self.0))?.is_some() {}
                Ok(())
            }
        }
        d.deserialize_any(V(self.0))
    }
}

/// Decodes one `shared` object (or null) into `widths`.
struct SharedSeed<'a> {
    layer: usize,
    widths: &'a mut Widths,
}

impl<'de> DeserializeSeed<'de> for SharedSeed<'_> {
    type Value = bool;

    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<bool, D::Error> {
        struct V<'a>(usize, &'a mut Widths);
        impl<'de> Visitor<'de> for V<'_> {
            type Value = bool;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "layer {}.shared must be an object", self.0)
            }
            fn visit_unit<E>(self) -> Result<bool, E> {
                Ok(false)
            }
            fn visit_none<E>(self) -> Result<bool, E> {
                Ok(false)
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<bool, A::Error> {
                while let Some(k) = map.next_key::<Cow<'de, str>>()? {
                    if matches!(k.as_ref(), "gate" | "up" | "down") {
                        map.next_value_seed(WidthSeed(self.1))?;
                    } else {
                        let _: IgnoredAny = map.next_value()?;
                    }
                }
                Ok(true)
            }
        }
        d.deserialize_any(V(self.layer, self.widths))
    }
}

/// Decodes one layer entry in `"layers"` into its width set.
struct LayerSeed(usize);

impl<'de> DeserializeSeed<'de> for LayerSeed {
    type Value = BTreeSet<u32>;

    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<BTreeSet<u32>, D::Error> {
        struct V(usize);
        impl<'de> Visitor<'de> for V {
            type Value = BTreeSet<u32>;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "layer {} must be an object", self.0)
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<BTreeSet<u32>, A::Error> {
                let mut widths = Widths::default();
                let mut has_shared = false;
                while let Some(k) = map.next_key::<Cow<'de, str>>()? {
                    match k.as_ref() {
                        "gate" | "up" | "down" => map.next_value_seed(WidthSeed(&mut widths))?,
                        "shared" => {
                            has_shared = map.next_value_seed(SharedSeed {
                                layer: self.0,
                                widths: &mut widths,
                            })?;
                        }
                        _ => {
                            let _: IgnoredAny = map.next_value()?;
                        }
                    }
                }
                Ok(widths.into_set(has_shared))
            }
        }
        d.deserialize_map(V(self.0))
    }
}

/// Expert widths per layer from an exlr8 manifest JSON.
pub(crate) fn manifest_widths(text: &str) -> Result<BTreeMap<usize, BTreeSet<u32>>, String> {
    struct Layers(BTreeMap<usize, BTreeSet<u32>>);
    impl<'de> Deserialize<'de> for Layers {
        fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
            struct V;
            impl<'de> Visitor<'de> for V {
                type Value = Layers;
                fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                    f.write_str("layers must be an object")
                }
                fn visit_unit<E>(self) -> Result<Self::Value, E> {
                    Ok(Layers(BTreeMap::new()))
                }
                fn visit_none<E>(self) -> Result<Self::Value, E> {
                    Ok(Layers(BTreeMap::new()))
                }
                fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                    let mut out = BTreeMap::new();
                    while let Some(key) = map.next_key::<Cow<'de, str>>()? {
                        let layer: usize = key
                            .parse()
                            .map_err(|_| de::Error::custom(format!("layer {key}")))?;
                        let widths = map.next_value_seed(LayerSeed(layer))?;
                        out.insert(layer, widths);
                    }
                    Ok(Layers(out))
                }
            }
            d.deserialize_any(V)
        }
    }

    struct Manifest(BTreeMap<usize, BTreeSet<u32>>);
    impl<'de> Deserialize<'de> for Manifest {
        fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
            struct V;
            impl<'de> Visitor<'de> for V {
                type Value = Manifest;
                fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                    f.write_str("a manifest object")
                }
                fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                    let mut out = BTreeMap::new();
                    while let Some(k) = map.next_key::<Cow<'de, str>>()? {
                        if k == "layers" {
                            out = map.next_value::<Layers>()?.0;
                        } else {
                            let _: IgnoredAny = map.next_value()?;
                        }
                    }
                    Ok(Manifest(out))
                }
            }
            d.deserialize_map(V)
        }
    }

    serde_json::from_str::<Manifest>(text)
        .map(|m| m.0)
        .map_err(|e| e.to_string())
}

/// Parses `(layer, width)` from `exlr8-layer-<NNN>.k<K>.safetensors`.
fn parse_expert(file: &str) -> Option<(usize, u32)> {
    let body = file
        .strip_prefix("exlr8-layer-")?
        .strip_suffix(".safetensors")?;
    let (layer, width) = body.split_once(".k")?;
    Some((layer.parse().ok()?, width.parse().ok()?))
}

/// An exlr8 release's files, filtered by width or manifest.
pub(crate) fn exlr8_files<'a>(
    names: &'a [String],
    width: u32,
    manifest: Option<&str>,
    layers: Option<&BTreeMap<usize, BTreeSet<u32>>>,
) -> Vec<&'a str> {
    // The shared expert has no K2 codes.
    let fallback = [width, width.max(3)];
    let picked = manifest.map(|m| format!("exlr8-manifest-{m}.safetensors"));
    let mut out = Vec::new();
    for name in names {
        let keep = match name.split_once('/') {
            None => KEEP.iter().any(|k| name.ends_with(k)),
            Some(("dense", file)) => {
                file.ends_with(".safetensors") && !TOWERS.iter().any(|t| file.starts_with(t))
            }
            Some(("manifests", file)) => match &picked {
                Some(want) => file.ends_with(".json") || file == want,
                None => file.ends_with(".json") || file.ends_with(".safetensors"),
            },
            Some(("engram" | "ple", file)) => file.ends_with(".bin") || file.ends_with(".json"),
            Some(("drafter", file)) => {
                file.ends_with(".pack") || file.ends_with(".json") || file.ends_with(".safetensors")
            }
            Some(("experts", file)) => {
                file.ends_with(".index.safetensors")
                    || parse_expert(file).is_some_and(|(layer, k)| {
                        layers
                            .and_then(|m| m.get(&layer))
                            .map_or_else(|| fallback.contains(&k), |ks| ks.contains(&k))
                    })
            }
            Some(_) => false,
        };
        if keep {
            out.push(name.as_str());
        }
    }
    out
}

/// A relative path that stays inside its directory.
pub fn safe_path(name: &str) -> bool {
    !name.starts_with('/') && !name.contains('\\') && !name.split('/').any(|p| p == "..")
}

/// One repository file into `dir`, unless it is there.
fn fetch_file(
    repo: &str,
    commit: &str,
    name: &str,
    dir: &Path,
    get: Get,
    size: Option<u64>,
) -> Result<(), Error> {
    let path = dir.join(name);
    if path.is_file() {
        return Ok(());
    }
    make_parent(&path)?;
    download(repo, commit, name, &path, get, size)
}

pub(crate) fn make_parent(path: &Path) -> Result<(), Error> {
    match path.parent() {
        Some(parent) => std::fs::create_dir_all(parent).map_err(io(parent)),
        None => Ok(()),
    }
}

/// `name` from `repo` at `revision`, saved as `path`.
pub fn fetch_as(
    repo: &str,
    revision: &str,
    name: &str,
    path: &Path,
    token: Option<&str>,
    progress: &Progress,
) -> Result<(), Error> {
    make_parent(path)?;
    let get = Get {
        token,
        progress,
        whole: None,
    };
    download(repo, revision, name, path, get, None)
}

pub(crate) fn part_of(path: &Path) -> PathBuf {
    let mut part = path.as_os_str().to_owned();
    part.push(".part");
    PathBuf::from(part)
}

/// Streams `name` to `path` through a `.part` file.
fn download(
    repo: &str,
    revision: &str,
    name: &str,
    path: &Path,
    get: Get,
    size: Option<u64>,
) -> Result<(), Error> {
    let url = resolve(repo, revision, name);
    let part = part_of(path);
    let file = get
        .progress
        .step(format!("{repo}/{name}"), Unit::Bytes, size);
    file.set(held(&part));
    // Tries since the file last grew.
    let mut tries = 1;
    loop {
        let before = held(&part);
        let Err(e) = resume(&url, &part, get, &file) else {
            break;
        };
        if held(&part) > before {
            tries = 0;
        } else if tries == TRIES {
            return Err(e);
        }
        eprintln!("tesserax: {e}: resuming");
        std::thread::sleep(Duration::from_secs(tries.into()));
        tries += 1;
    }
    std::fs::rename(&part, path).map_err(io(path))?;
    file.finish();
    Ok(())
}

fn held(part: &Path) -> u64 {
    std::fs::metadata(part).map_or(0, |m| m.len())
}

/// Adds the rest of `url` to `part`, counting into `file`.
fn resume(url: &str, part: &Path, get: Get, file: &Step) -> Result<(), Error> {
    let have = held(part);
    let response = match get_from(url, get.token, have) {
        Err(e) if matches!(*e, ureq::Error::Status(416, _)) => return Ok(()),
        other => other.map_err(|e| http(url)(*e))?,
    };
    let mut out = match response.status() {
        206 => std::fs::OpenOptions::new().append(true).open(part),
        _ => std::fs::File::create(part),
    }
    .map_err(io(part))?;
    if response.status() != 206 {
        file.set(0);
    }
    let mut reader = response.into_reader();
    let mut buf = vec![0; 1 << 16];
    let (mut since, mut brought) = (Instant::now(), 0);
    loop {
        let n = reader.read(&mut buf).map_err(io(part))?;
        if n == 0 {
            return Ok(());
        }
        out.write_all(&buf[..n]).map_err(io(part))?;
        file.add(n as u64);
        if let Some(whole) = get.whole {
            whole.add(n as u64);
        }
        brought += n as u64;
        if since.elapsed() >= WINDOW {
            if brought < FLOOR {
                return Err(Error::Http(url.into(), "slow connection".into()));
            }
            (since, brought) = (Instant::now(), 0);
        }
    }
}

pub(crate) fn http(url: &str) -> impl FnOnce(ureq::Error) -> Error + '_ {
    move |e| Error::Http(url.into(), e.to_string())
}
