//! Single-file safetensors manifests with qheal tensor overrides.

use super::experts;
use super::format;
use super::shard::Dense;
use crate::file::{Error, File};
use crate::offer::Offer;
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::{Arc, Mutex};
use tessera_engine::trellis::{self, Codebook};

const FORMAT: &str = "exlr8-v4-manifest";
const VOCAB: &str = "dense/exlr8-vocab";

const BANNED_ENDS: [&str; 11] = [
    "trellis", "rows", "q4", "q8", "q2", "fp8", "bf16", "fp32", "record", "index", "checksum",
];

/// How a validated shard relates to manifest dense widths.
#[derive(Clone, Copy)]
pub(crate) enum Kind {
    Dense(usize),
    Single,
    Vocab,
    Extra,
    Expert,
}

/// Validated qheal overrides from a safetensors manifest.
pub(crate) struct QHeal {
    file: Arc<File>,
    /// Per-shard map from stored tensor name to manifest key.
    shards: HashMap<String, HashMap<String, String>>,
    /// Dense, vocab and extra matrix stems touched by overrides.
    stems: HashSet<String>,
    /// Manifest keys already verified finite on remote reads.
    checked: Mutex<HashSet<String>>,
    /// Base matrices and expert projections already checksum-verified.
    verified: Mutex<HashSet<String>>,
    /// True after eager finiteness checks on local files.
    all_finite: bool,
}

/// One shard with optional qheal tensor overrides applied.
#[derive(Clone, Copy)]
pub(crate) struct View<'a> {
    base: &'a File,
    qheal: Option<&'a QHeal>,
    shard: &'a str,
    map: Option<&'a HashMap<String, String>>,
}

impl<'a> View<'a> {
    pub(crate) fn plain(base: &'a File) -> Self {
        Self {
            base,
            qheal: None,
            shard: "",
            map: None,
        }
    }

    pub(crate) fn with(base: &'a File, qheal: Option<&'a QHeal>, shard: &'a str) -> Self {
        let map = qheal.and_then(|q| q.shards.get(shard));
        Self {
            base,
            qheal,
            shard,
            map,
        }
    }

    fn target<'b>(&'b self, name: &'b str) -> Result<(&'a File, &'b str), Error> {
        if let (Some(q), Some(map)) = (self.qheal, self.map)
            && let Some(full) = map.get(name)
        {
            q.ensure_base(self.shard, self.base, name, full)?;
            q.ensure_finite(full)?;
            return Ok((&q.file, full.as_str()));
        }
        Ok((self.base, name))
    }

    pub(crate) fn verify_matrix(&self, stem: &str) -> Result<(), Error> {
        match self.qheal {
            Some(q) => q.ensure_dense(self.shard, self.base, stem),
            None => Ok(()),
        }
    }

    pub(crate) fn shape(&self, name: &str) -> Option<&'a [usize]> {
        self.base.shape(name)
    }

    pub(crate) fn dtype(&self, name: &str) -> Option<&'a str> {
        self.base.dtype(name)
    }

    pub(crate) fn is_half(&self, name: &str) -> bool {
        self.base.is_half(name)
    }

    pub(crate) fn location(&self, name: &str) -> Result<Option<(&'a Path, u64, u64)>, Error> {
        let (f, key) = self.target(name)?;
        Ok(f.location(key))
    }

    pub(crate) fn byte_len(&self, name: &str) -> Result<u64, Error> {
        let (f, key) = self.target(name)?;
        f.byte_len(key)
    }

    pub(crate) fn bytes(&self, name: &str) -> Result<Vec<u8>, Error> {
        let (f, key) = self.target(name)?;
        f.bytes(key)
    }

    pub(crate) fn bytes_at(
        &self,
        name: &str,
        from: u64,
        len: Option<u64>,
    ) -> Result<Vec<u8>, Error> {
        let (f, key) = self.target(name)?;
        f.bytes_at(key, from, len)
    }

    pub(crate) fn read_into(&self, name: &str, from: u64, dst: &mut [u8]) -> Result<(), Error> {
        let (f, key) = self.target(name)?;
        f.read_into(key, from, dst)
    }

    pub(crate) fn floats(&self, name: &str) -> Result<Vec<f32>, Error> {
        let (f, key) = self.target(name)?;
        f.floats(key)
    }

    pub(crate) fn packed_rows(&self, name: &str, rows: (usize, usize)) -> Result<Vec<u8>, Error> {
        let (f, key) = self.target(name)?;
        Offer::packed_rows(f, key, rows)
    }

    pub(crate) fn i64s(&self, name: &str) -> Result<Vec<i64>, Error> {
        let (f, key) = self.target(name)?;
        f.i64s(key)
    }
}

/// Parsed namespace for one manifest safetensors tensor.
enum Entry<'a> {
    Dense(usize, &'a str),
    Vocab(&'a str),
    Extra(&'a str, &'a str),
    Expert(usize, &'a str),
    Slice,
}

/// Manifest source opened from disk or HTTP.
pub(crate) enum Opened {
    Json(String, String),
    Safe(String, File),
}

/// Lists manifest names in a local release directory.
pub(crate) fn list_manifests(dir: &Path) -> Vec<String> {
    let mut out = Vec::new();
    for entry in std::fs::read_dir(dir.join("manifests"))
        .into_iter()
        .flatten()
        .flatten()
    {
        let name = entry.file_name().to_string_lossy().into_owned();
        let stem = name
            .strip_prefix("exlr8-manifest-")
            .and_then(|n| {
                n.strip_suffix(".json")
                    .or_else(|| n.strip_suffix(".safetensors"))
            })
            .filter(|n| !n.is_empty());
        if let Some(n) = stem {
            out.push(n.to_string());
        }
    }
    out.sort();
    out.dedup();
    out
}

/// Opens a local manifest, refusing ambiguous `.json` and `.safetensors`.
pub(crate) fn open_dir(
    dir: &Path,
    name: &str,
    reads: tessera_engine::Reads,
) -> Result<Opened, Error> {
    let json_rel = format!("manifests/exlr8-manifest-{name}.json");
    let safe_rel = format!("manifests/exlr8-manifest-{name}.safetensors");
    let (json_path, safe_path) = (dir.join(&json_rel), dir.join(&safe_rel));
    let (has_json, has_safe) = (json_path.is_file(), safe_path.is_file());
    if has_json && has_safe {
        return Err(Error::Format(format!(
            "ambiguous manifest {name}: found both {json_rel} and {safe_rel}"
        )));
    }
    if has_safe {
        return Ok(Opened::Safe(
            safe_path.display().to_string(),
            File::open_with(&safe_path, reads)?,
        ));
    }
    Ok(Opened::Json(
        json_path.display().to_string(),
        std::fs::read_to_string(&json_path)?,
    ))
}

/// Opens a remote manifest, refusing ambiguous `.json` and `.safetensors`.
pub(crate) fn open_url(base: &str, name: &str) -> Result<Opened, Error> {
    let json_rel = format!("manifests/exlr8-manifest-{name}.json");
    let safe_rel = format!("manifests/exlr8-manifest-{name}.safetensors");
    let (json_url, safe_url) = (format!("{base}{json_rel}"), format!("{base}{safe_rel}"));
    let safe = File::remote_opt(&safe_url)?;
    let json = fetch_text(&json_url)?;
    match (json, safe) {
        (Some(_), Some(_)) => Err(Error::Format(format!(
            "ambiguous manifest {name}: found both {json_rel} and {safe_rel}"
        ))),
        (None, Some(file)) => Ok(Opened::Safe(safe_url, file)),
        (Some(text), None) => Ok(Opened::Json(json_url, text)),
        (None, None) => Err(Error::Net(format!("{json_url}: status 404"))),
    }
}

/// Decodes an opened manifest into `(source, json, optional safetensors)`.
pub(crate) fn decode_opened(
    opened: Opened,
) -> Result<(String, serde_json::Value, Option<File>), Error> {
    match opened {
        Opened::Json(source, text) => {
            let m: serde_json::Value =
                serde_json::from_str(&text).map_err(|e| Error::DType(format!("{source}: {e}")))?;
            Ok((source, m, None))
        }
        Opened::Safe(source, file) => {
            let m = read_meta(&file, &source)?;
            Ok((source, m, Some(file)))
        }
    }
}

/// Reads a remote UTF-8 text file, or `None` on 404.
fn fetch_text(url: &str) -> Result<Option<String>, Error> {
    let resp = match ureq::get(url).call() {
        Ok(resp) => resp,
        Err(ureq::Error::Status(404, _)) => return Ok(None),
        Err(e) => return Err(Error::Net(format!("{url}: {e}"))),
    };
    let text = resp
        .into_string()
        .map_err(|e| Error::Net(format!("{url}: {e}")))?;
    Ok(Some(text))
}

/// Parses manifest `requires`, dense widths, and expert widths.
pub(crate) fn apply_meta(
    m: &serde_json::Value,
    source: &str,
    dense: &mut Dense,
) -> Result<(), Error> {
    let bad = |why: String| Error::DType(format!("{source}: {why}"));
    let needs = m["requires"]["trellis"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    for need in needs {
        let need = need.as_str().unwrap_or_default();
        let known = need.split_once(' ').is_some_and(|(width, book)| {
            let found = experts::parse_tag(width).zip(Codebook::named(book));
            found.is_some_and(|(k2, book)| trellis::form_for_half(k2, book).is_some())
        });
        if !known {
            return Err(bad(format!("needs trellis {need}: this engine lacks it")));
        }
    }
    dense.widths.clear();
    dense.experts.clear();
    let layers = m["dense"].as_object().cloned().unwrap_or_default();
    for (layer, matrices) in layers {
        let layer: usize = layer.parse().map_err(|_| bad(format!("layer {layer}")))?;
        for (matrix, k) in matrices.as_object().cloned().unwrap_or_default() {
            let k = k
                .as_u64()
                .ok_or_else(|| bad(format!("{layer}.{matrix} width")))?;
            dense.widths.insert((layer, matrix), k as u32);
        }
    }
    dense.experts.parse(&m["layers"]).map_err(bad)
}

/// Validates safetensors manifest metadata and returns the JSON object.
pub(crate) fn read_meta(file: &File, source: &str) -> Result<serde_json::Value, Error> {
    let bad = |why: String| Error::Format(format!("{source}: {why}"));
    let fmt = file.meta("format");
    if fmt != Some(FORMAT) {
        return Err(bad(format!("format {fmt:?} is not {FORMAT:?}")));
    }
    let Some(raw) = file.meta("manifest").filter(|s| !s.is_empty()) else {
        return Err(bad(
            "safetensors manifest missing 'manifest' metadata".into()
        ));
    };
    let m: serde_json::Value = serde_json::from_str(raw).map_err(|e| bad(e.to_string()))?;
    if !m.is_object() {
        return Err(bad("manifest metadata must decode to a JSON object".into()));
    }
    for key in ["name", "set_id"] {
        if let Some(meta_val) = file.meta(key)
            && let Some(json_val) = m.get(key)
            && json_val.as_str() != Some(meta_val)
        {
            return Err(bad(format!("manifest {key} {meta_val:?} != {json_val}")));
        }
    }
    if let Some(raw_slices) = file.meta("slices") {
        let slices: serde_json::Value =
            serde_json::from_str(raw_slices).map_err(|e| bad(format!("slices metadata: {e}")))?;
        if !slices.is_object() {
            return Err(bad("slices metadata must decode to a JSON object".into()));
        }
    }
    Ok(m)
}

/// Output of indexing one safetensors manifest.
pub(crate) struct Built {
    pub(crate) qheal: QHeal,
    pub(crate) targets: Vec<(String, Kind)>,
    pub(crate) extras: Vec<String>,
}

impl QHeal {
    /// Indexes and validates manifest tensor namespaces and optional finiteness.
    pub(crate) fn build(
        file: File,
        source: &str,
        dense: &Dense,
        eager_finite: bool,
    ) -> Result<Built, Error> {
        let mut shards: HashMap<String, HashMap<String, String>> = HashMap::new();
        let mut stems: HashSet<String> = HashSet::new();
        let mut kinds: HashMap<String, Kind> = HashMap::new();
        let mut extras = Vec::new();
        for full in file.names() {
            let entry = parse_key(full).ok_or_else(|| {
                Error::Format(format!(
                    "{source}: invalid manifest tensor namespace {full}"
                ))
            })?;
            let (shard, stored, kind) = match entry {
                Entry::Slice => {
                    if eager_finite {
                        check_finite(&file, full)?;
                    }
                    continue;
                }
                Entry::Dense(layer, local) => {
                    if is_banned(local) {
                        return Err(Error::Format(format!(
                            "{source}: qheal {full}: not an eligible dense scale or vector"
                        )));
                    }
                    match &dense.single {
                        Some(single) => (
                            single.clone(),
                            format!("{}{layer}.{local}", dense.prefix),
                            Kind::Single,
                        ),
                        None => (
                            format!("dense/exlr8-dense-{layer:03}"),
                            local.to_string(),
                            Kind::Dense(layer),
                        ),
                    }
                }
                Entry::Vocab(local) => {
                    if is_banned(local) {
                        return Err(Error::Format(format!(
                            "{source}: qheal {full}: not an eligible dense scale or vector"
                        )));
                    }
                    (VOCAB.to_string(), local.to_string(), Kind::Vocab)
                }
                Entry::Extra(extra, local) => {
                    if is_banned(local) {
                        return Err(Error::Format(format!(
                            "{source}: qheal {full}: not an eligible dense scale or vector"
                        )));
                    }
                    let shard = format!("dense/exlr8-extra-{extra}");
                    if !extras.contains(&shard) {
                        extras.push(shard.clone());
                    }
                    (shard, local.to_string(), Kind::Extra)
                }
                Entry::Expert(layer, local) => {
                    if !is_expert(local) {
                        return Err(Error::Format(format!(
                            "{source}: qheal {full}: not an eligible expert side vector"
                        )));
                    }
                    (experts::index_file(layer), local.to_string(), Kind::Expert)
                }
            };
            if eager_finite {
                check_finite(&file, full)?;
            }
            if !matches!(kind, Kind::Expert)
                && let Some((stem, _)) = stored.rsplit_once('.')
            {
                stems.insert(format!("dense:{shard}:{stem}"));
            }
            kinds.entry(shard.clone()).or_insert(kind);
            shards
                .entry(shard)
                .or_default()
                .insert(stored, full.to_string());
        }
        let mut ordered: Vec<(String, Kind)> = kinds.into_iter().collect();
        ordered.sort_by(|a, b| a.0.cmp(&b.0));
        let qheal = Self {
            file: Arc::new(file),
            shards,
            stems,
            checked: Mutex::new(HashSet::new()),
            verified: Mutex::new(HashSet::new()),
            all_finite: eager_finite,
        };
        Ok(Built {
            qheal,
            targets: ordered,
            extras,
        })
    }

    /// Validates all overrides targeting `shard` against `base`.
    pub(crate) fn check_shard(
        &self,
        shard: &str,
        base: &File,
        kind: Kind,
        dense: &Dense,
    ) -> Result<(), Error> {
        let Some(map) = self.shards.get(shard) else {
            return Ok(());
        };
        for (stored, full) in map {
            let (Some(b_dt), Some(b_sh)) = (base.dtype(stored), base.shape(stored)) else {
                return Err(Error::Format(format!(
                    "qheal {full}: absent from {shard}.safetensors"
                )));
            };
            let (Some(o_dt), Some(o_sh)) = (self.file.dtype(full), self.file.shape(full)) else {
                return Err(Error::Missing(full.clone()));
            };
            if o_dt != b_dt || o_sh != b_sh {
                return Err(Error::Format(format!(
                    "qheal {full}: expected {b_dt} {b_sh:?}, got {o_dt} {o_sh:?}"
                )));
            }
            if !matches!(kind, Kind::Expert) {
                check_dense(base, stored, full, kind, dense)?;
            }
        }
        Ok(())
    }

    fn ensure_finite(&self, full: &str) -> Result<(), Error> {
        if self.all_finite {
            return Ok(());
        }
        if self.checked.lock().expect("qheal checked").contains(full) {
            return Ok(());
        }
        check_finite(&self.file, full)?;
        self.checked
            .lock()
            .expect("qheal checked")
            .insert(full.to_string());
        Ok(())
    }

    fn ensure_dense(&self, shard: &str, base: &File, stem: &str) -> Result<(), Error> {
        let key = format!("dense:{shard}:{stem}");
        if !self.stems.contains(&key) {
            return Ok(());
        }
        if base.shape(&format!("{stem}.record")).is_none() {
            return Ok(());
        }
        if self.verified.lock().expect("qheal verified").contains(&key) {
            return Ok(());
        }
        format::verify_dense(base, shard, stem)?;
        self.verified.lock().expect("qheal verified").insert(key);
        Ok(())
    }

    fn ensure_base(&self, shard: &str, base: &File, stored: &str, full: &str) -> Result<(), Error> {
        if let Some(layer) = expert_layer(shard) {
            let Some((shared, k, proj)) = parse_expert(stored) else {
                return Err(Error::Format(format!(
                    "qheal {full}: invalid expert target"
                )));
            };
            let key = expert_key(layer, shared, k, proj);
            if self.verified.lock().expect("qheal verified").contains(&key) {
                return Ok(());
            }
            return Err(Error::Format(format!(
                "qheal {full}: unverified base expert checksum"
            )));
        }
        let Some((stem, _)) = stored.rsplit_once('.') else {
            return Ok(());
        };
        self.ensure_dense(shard, base, stem)
    }

    /// Whether `spec` needs base checksum verification.
    pub(crate) fn needs_expert(&self, spec: experts::Spec) -> bool {
        let shard = experts::index_file(spec.layer);
        let Some(map) = self.shards.get(&shard) else {
            return false;
        };
        let (chan, block) = experts::side_vectors(spec.shared, spec.k, spec.proj);
        if !map.contains_key(&chan) && !map.contains_key(&block) {
            return false;
        }
        let key = expert_key(spec.layer, spec.shared, spec.k, spec.proj);
        !self.verified.lock().expect("qheal verified").contains(&key)
    }

    /// Verifies unmodified base expert checksums before substituting overrides.
    pub(crate) fn check_expert(
        &self,
        spec: experts::Spec,
        mix: Option<&[u32]>,
        idx: &File,
        codes: &File,
    ) -> Result<(), Error> {
        let key = expert_key(spec.layer, spec.shared, spec.k, spec.proj);
        if self.verified.lock().expect("qheal verified").contains(&key) {
            return Ok(());
        }
        experts::verify_base(spec, mix, idx, codes)?;
        self.verified.lock().expect("qheal verified").insert(key);
        Ok(())
    }
}

/// Validates one dense, vocab or extra override against `base`.
fn check_dense(
    base: &File,
    stored: &str,
    full: &str,
    kind: Kind,
    dense: &Dense,
) -> Result<(), Error> {
    let Some((stem, suffix)) = stored.rsplit_once('.') else {
        return Ok(());
    };
    if base.shape(&format!("{stem}.record")).is_none() {
        return Ok(());
    }
    let (layer, rel_stem) = match kind {
        Kind::Dense(l) => (Some(l), stem),
        Kind::Single => stem
            .strip_prefix(&dense.prefix)
            .and_then(|r| r.split_once('.'))
            .map_or((None, stem), |(l, rest)| (l.parse().ok(), rest)),
        _ => (None, stem),
    };
    if let Some((matrix, w)) = rel_stem.rsplit_once(".k")
        && is_width(w)
        && let Some((base_stem, _)) = stem.rsplit_once(".k")
        && base.shape(&format!("{base_stem}.record")).is_none()
    {
        let picked = layer
            .and_then(|l| dense.widths.get(&(l, matrix.to_string())))
            .copied();
        if picked.is_none() || w.parse::<u32>().ok() != picked {
            return Err(Error::Format(format!(
                "qheal {full}: unpicked dense width {stem}"
            )));
        }
    }
    let rec = format::record(View::plain(base), stem)?;
    let ok = match rec.format {
        format::TRELLIS | format::ROWS => matches!(suffix, "suh" | "svh"),
        format::INT4 => suffix == "s4",
        format::MXFP8 | 8 => suffix == "e8m0",
        format::FP8_BLOCK | format::FP8_ROW => suffix == "scale",
        format::BF16 | format::FP32 | format::INT2 => false,
        _ => matches!(suffix, "suh" | "svh" | "s4" | "s8" | "scale" | "e8m0"),
    };
    if !ok {
        return Err(Error::Format(format!(
            "qheal {full}: not an eligible dense scale or vector"
        )));
    }
    Ok(())
}

/// Parses a `Lnnn.<local>` tail into `(layer, local)`.
fn parse_layer(rest: &str) -> Option<(usize, &str)> {
    let (tag, local) = rest.split_once('.')?;
    let num = tag.strip_prefix('L')?;
    if num.len() != 3 || !num.bytes().all(|b| b.is_ascii_digit()) || local.is_empty() {
        return None;
    }
    Some((num.parse().ok()?, local))
}

/// Whether `full` names a bundled TP index slice tensor.
fn is_slice(full: &str) -> bool {
    let Some(rest) = full.strip_prefix("slices.tp") else {
        return false;
    };
    let Some((tp, rest)) = rest.split_once('.') else {
        return false;
    };
    let Some((store, rest)) = rest.split_once('.') else {
        return false;
    };
    let Some((rank, tensor)) = rest.split_once('.') else {
        return false;
    };
    let Some(rank_num) = rank.strip_prefix("rank") else {
        return false;
    };
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    digits(tp) && !store.is_empty() && digits(rank_num) && !tensor.is_empty()
}

/// Splits one manifest safetensors tensor key into its namespace.
fn parse_key(full: &str) -> Option<Entry<'_>> {
    if is_slice(full) {
        return Some(Entry::Slice);
    }
    if let Some(rest) = full.strip_prefix("dense.") {
        let (layer, local) = parse_layer(rest)?;
        return Some(Entry::Dense(layer, local));
    }
    if let Some(rest) = full.strip_prefix("experts.") {
        let (layer, local) = parse_layer(rest)?;
        return Some(Entry::Expert(layer, local));
    }
    if let Some(local) = full.strip_prefix("vocab.") {
        return (!local.is_empty()).then_some(Entry::Vocab(local));
    }
    if let Some(rest) = full.strip_prefix("extra.") {
        let (extra, local) = rest.split_once('.')?;
        return (!extra.is_empty() && !local.is_empty()).then_some(Entry::Extra(extra, local));
    }
    None
}

/// Whether `w` is an integer or half-integer width tag.
fn is_width(w: &str) -> bool {
    let digits = w.strip_suffix("p5").unwrap_or(w);
    !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())
}

/// Whether `local` names an eligible expert side vector.
fn is_expert(local: &str) -> bool {
    let rest = local.strip_prefix("shared.").unwrap_or(local);
    let Some((width, tail)) = rest.split_once('.') else {
        return false;
    };
    let Some(k) = width.strip_prefix('k') else {
        return false;
    };
    if !is_width(k) {
        return false;
    }
    matches!(
        tail,
        "gate.su_block" | "gate.svh" | "up.su_block" | "up.svh" | "down.sv_block" | "down.suh"
    )
}

/// Whether `local` names a banned dense code or metadata tensor.
fn is_banned(local: &str) -> bool {
    if local == "heldout_tokens"
        || local.starts_with("err_")
        || local.starts_with("__pad")
        || local == "signs.in"
        || local == "signs.out"
        || local.ends_with(".signs.in")
        || local.ends_with(".signs.out")
        || local.contains(".trellis.")
        || local.contains(".rows.")
    {
        return true;
    }
    let end = local.rsplit_once('.').map_or(local, |(_, e)| e);
    BANNED_ENDS.contains(&end)
}

/// Refuses NaN or Inf values in a floating-point tensor.
fn check_finite(file: &File, name: &str) -> Result<(), Error> {
    let Some(dtype) = file.dtype(name) else {
        return Err(Error::Missing(name.into()));
    };
    let elem = match dtype {
        "F32" => 4usize,
        "F64" => 8,
        "F16" | "BF16" => 2,
        "F8_E4M3" | "F8_E5M2" => 1,
        _ => return Ok(()),
    };
    let bytes = file.bytes(name)?;
    if !bytes.len().is_multiple_of(elem) {
        return Err(Error::Format(format!("{name} has the wrong byte count")));
    }
    let finite = match dtype {
        "F32" => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .all(|b| f32::from_le_bytes(*b).is_finite()),
        "F64" => bytes
            .as_chunks::<8>()
            .0
            .iter()
            .all(|b| f64::from_le_bytes(*b).is_finite()),
        "F16" => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .all(|b| (u16::from_le_bytes(*b) & 0x7C00) != 0x7C00),
        "BF16" => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .all(|b| (u16::from_le_bytes(*b) & 0x7F80) != 0x7F80),
        "F8_E4M3" => bytes.iter().all(|&b| (b & 0x7F) != 0x7F),
        "F8_E5M2" => bytes.iter().all(|&b| (b & 0x7C) != 0x7C),
        _ => true,
    };
    if !finite {
        return Err(Error::Format(format!("qheal {name}: non-finite values")));
    }
    Ok(())
}

fn expert_layer(shard: &str) -> Option<usize> {
    shard
        .strip_prefix("experts/exlr8-layer-")?
        .strip_suffix(".index")?
        .parse()
        .ok()
}

fn parse_expert(local: &str) -> Option<(bool, u32, experts::Proj)> {
    let (shared, rest) = match local.strip_prefix("shared.") {
        Some(r) => (true, r),
        None => (false, local),
    };
    let (width, tail) = rest.split_once('.')?;
    let k2 = experts::parse_tag(width)?;
    let (proj, _) = tail.split_once('.')?;
    Some((shared, k2, experts::Proj::named(proj)?))
}

fn expert_key(layer: usize, shared: bool, k: u32, proj: experts::Proj) -> String {
    format!("expert:{layer}:{shared}:{k}:{}", proj.name())
}
