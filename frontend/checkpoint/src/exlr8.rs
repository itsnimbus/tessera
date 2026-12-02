//! exlr8 v2 to v4 releases: trellis, block and fp8 matrices.

mod experts;
mod format;
mod pack;
mod qheal;
#[cfg(test)]
mod qheal_test;
mod shard;

use crate::file::{Error, File};
use crate::offer::{Offer, Slice, Stored};
#[cfg(test)]
pub(crate) use format::Xxh64;
use format::{BF16, FP32, ROWS, block_form, coded, codes, halves, matrix, packed_dense, record};
use pack::open_local;
use qheal::{QHeal, View};
use shard::{Dense, Groups, Shard, layer_prefix, past};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use tessera_engine::trellis::Codebook;
pub use tessera_engine::trellis::rotated;
use tessera_engine::{F16, Reads, trellis};

/// How a release lays out its dense shards.
enum Layout {
    Dense(Dense),
    Groups(Groups),
}

/// On-disk location and shape for a plain tensor.
#[derive(Clone, Debug)]
pub struct RawSpan {
    pub path: PathBuf,
    pub offset: u64,
    pub dtype: String,
    pub shape: Vec<usize>,
}

/// An exlr8 release, read by HF tensor name.
pub struct Release {
    /// A directory, or a URL prefix ending in `/`.
    at: Where,
    files: Mutex<HashMap<String, Arc<File>>>,
    /// Cached slice inventory and scan notes across all shards.
    slices: Mutex<Option<(Vec<Slice>, Vec<String>)>>,
    /// Release layout: `dense/` single-group or multi-group.
    layout: Layout,
    /// Fallback trellis width for routed experts without a manifest.
    width: u32,
    /// Disk read mode for local shard files.
    reads: Reads,
    /// Optional qheal tensor overrides from a safetensors manifest.
    qheal: Option<QHeal>,
}

/// The `dense/` layout's vocabulary file. Its presence marks the layout.
const VOCAB: &str = "dense/exlr8-vocab";

/// Every tensor outside the routed experts, by HF name.
const WHOLE: &str = "model-nonexperts";
enum Where {
    Dir(PathBuf),
    Url(String),
}

/// Whether `dir` holds an exlr8 release directory.
pub fn is_release(dir: &Path) -> bool {
    let file = |stem: &str| dir.join(format!("{stem}.safetensors")).is_file();
    file(VOCAB) || file("exlr8-vocab") || (file(WHOLE) && file(&experts::index_file(0)))
}

/// Opens an exlr8 release, picking `name` or its sole manifest.
pub fn open_manifest(dir: &Path, name: Option<&str>) -> Result<Release, Error> {
    open_with(dir, name, tessera_frontend_settings::current_reads())
}

/// As `open_manifest`, using `reads` for local shard reads.
pub fn open_with(dir: &Path, name: Option<&str>, reads: Reads) -> Result<Release, Error> {
    let release = Release::open_with(dir, reads);
    let all = release.manifests();
    let picked = match (name, all.as_slice()) {
        (Some(name), _) => name.to_string(),
        (None, []) => return Ok(release),
        (None, [one]) => one.clone(),
        (None, many) => {
            return Err(Error::Format(format!(
                "the release has manifests {}: pick one",
                many.join(", ")
            )));
        }
    };
    release.manifest(&picked)
}

impl Release {
    pub fn open(dir: &Path) -> Self {
        Self::open_with(dir, tessera_frontend_settings::current_reads())
    }

    /// Opens `dir` using `reads` for local shard reads.
    pub fn open_with(dir: &Path, reads: Reads) -> Self {
        Self::new(Where::Dir(dir.to_path_buf()), reads)
    }

    /// Streams `owner/name` on Hugging Face at `revision`.
    pub fn remote(repo: &str, revision: &str) -> Self {
        let url = tessera_frontend_settings::resolve(repo, revision, "");
        Self::from_url(url)
    }

    /// Streams an exlr8 release from an HTTP base URL.
    pub fn from_url(base: impl Into<String>) -> Self {
        let mut url = base.into();
        if !url.ends_with('/') {
            url.push('/');
        }
        Self::new(Where::Url(url), Reads::Cached)
    }

    fn new(at: Where, reads: Reads) -> Self {
        let mut release = Self {
            at,
            files: Mutex::new(HashMap::new()),
            slices: Mutex::new(None),
            layout: Layout::Groups(Groups::fallback()),
            width: 3,
            reads,
            qheal: None,
        };
        release.layout = release.detect_layout();
        release
    }

    /// The names of a release with one whole-tensor file.
    fn read_whole(&self) -> Result<Dense, Error> {
        let index = experts::index_file(0);
        let named = self.with(&index, |f| Ok(f.meta("tensor_prefix").map(String::from)))?;
        let found = self.with(WHOLE, |f| Ok(layer_prefix(f)))?;
        Ok(Dense {
            prefix: named.or(found).unwrap_or_else(|| "model.layers.".into()),
            vocab_prefix: String::new(),
            vocab: Vec::new(),
            single: Some(WHOLE.into()),
            extras: vec![WHOLE.into()],
            plain: true,
            widths: HashMap::new(),
            experts: experts::Widths::default(),
        })
    }

    fn detect_layout(&self) -> Layout {
        if let Ok(Some(g)) = self.with(VOCAB, |f| Groups::read(f, "dense/")) {
            return Layout::Groups(g);
        }
        if let Ok(d) = self.read_dense() {
            return Layout::Dense(d);
        }
        if let Ok(Some(g)) = self.with("exlr8-vocab", |f| Groups::read(f, "")) {
            return Layout::Groups(g);
        }
        Layout::Groups(Groups::fallback())
    }

    fn dense(&self) -> Option<&Dense> {
        match &self.layout {
            Layout::Dense(d) => Some(d),
            Layout::Groups(_) => None,
        }
    }

    fn dense_mut(&mut self) -> Option<&mut Dense> {
        match &mut self.layout {
            Layout::Dense(d) => Some(d),
            Layout::Groups(_) => None,
        }
    }

    /// The `dense/` layout's names, if the release has that layout.
    fn read_dense(&self) -> Result<Dense, Error> {
        if !self.has(VOCAB)
            && let Ok(whole) = self.read_whole()
        {
            return Ok(whole);
        }
        let glm = [
            ("embed_tokens", "model.embed_tokens"),
            ("norm", "model.norm"),
            ("lm_head", "lm_head"),
        ];
        let (hf, full_names) = self.with(VOCAB, |f| {
            let hf = f.meta("hf_names").map(String::from);
            let full = f.slices().iter().any(|s| {
                s.name.starts_with("model.")
                    || matches!(s.name.as_str(), "lm_head.weight" | "tok_embeddings.weight")
            });
            Ok((hf, full))
        })?;
        let vocab = match hf {
            Some(json) => serde_json::from_str::<HashMap<String, String>>(&json)
                .map_err(|e| Error::DType(format!("{VOCAB} hf_names: {e}")))?
                .into_iter()
                .collect(),
            None if full_names => Vec::new(),
            None => glm
                .iter()
                .map(|(a, b)| (a.to_string(), b.to_string()))
                .collect(),
        };
        let single_file = "dense/exlr8-dense";
        let found = self.with(single_file, |f| Ok(layer_prefix(f))).ok();
        let single = found.is_some().then(|| single_file.to_string());
        let first = "dense/exlr8-dense-000";
        let prefix = found
            .flatten()
            .or_else(|| self.with(first, |f| Ok(layer_prefix(f))).ok().flatten())
            .unwrap_or_else(|| "model.layers.".into());
        let mut extras = Vec::new();
        if let Some(s) = &single {
            extras.push(s.clone());
        }
        if let Where::Dir(dir) = &self.at
            && let Ok(listed) = std::fs::read_dir(dir.join("dense"))
        {
            for entry in listed.flatten() {
                let name = entry.file_name().to_string_lossy().into_owned();
                if let Some(stem) = name.strip_suffix(".safetensors")
                    && stem.starts_with("exlr8-extra-")
                {
                    extras.push(format!("dense/{stem}"));
                }
            }
        }
        extras.sort();
        Ok(Dense {
            prefix,
            vocab_prefix: if full_names {
                String::new()
            } else {
                "model.".into()
            },
            vocab,
            single,
            extras,
            plain: false,
            widths: HashMap::new(),
            experts: experts::Widths::default(),
        })
    }

    /// The manifests a local release holds, by name.
    pub fn manifests(&self) -> Vec<String> {
        match &self.at {
            Where::Dir(dir) => qheal::list_manifests(dir),
            Where::Url(_) => Vec::new(),
        }
    }

    /// Matrices and experts at the widths manifest `name` picks.
    pub fn manifest(mut self, name: &str) -> Result<Self, Error> {
        let opened = match &self.at {
            Where::Dir(dir) => qheal::open_dir(dir, name, self.reads)?,
            Where::Url(base) => qheal::open_url(base, name)?,
        };
        let (source, m, safe) = qheal::decode_opened(opened)?;
        let dense = self
            .dense_mut()
            .ok_or_else(|| Error::DType(format!("{source}: no dense/ files")))?;
        qheal::apply_meta(&m, &source, dense)?;
        self.qheal = None;
        if let Some(file) = safe {
            let local = matches!(self.at, Where::Dir(_));
            let built = {
                let dense = self.dense_mut().expect("dense layout");
                let built = QHeal::build(file, &source, dense, local)?;
                for extra in &built.extras {
                    if !dense.extras.contains(extra) {
                        dense.extras.push(extra.clone());
                    }
                }
                dense.extras.sort();
                built
            };
            let names: Vec<&str> = built.targets.iter().map(|(s, _)| s.as_str()).collect();
            self.open_names(&names);
            let dense = self.dense().expect("dense layout");
            for (shard, kind) in built.targets {
                self.with(&shard, |base| {
                    built.qheal.check_shard(&shard, base, kind, dense)
                })?;
            }
            self.qheal = Some(built.qheal);
        }
        *self.slices.lock().expect("exlr8 slices") = None;
        Ok(self)
    }

    /// Fallback trellis width for routed experts without a manifest.
    pub fn width(mut self, k: u32) -> Self {
        self.width = k;
        *self.slices.lock().expect("exlr8 slices") = None;
        self
    }

    /// Half-bit trellis width (`2*k`) for one layer's expert projection.
    fn expert_width(&self, layer: usize, shared: bool, proj: experts::Proj) -> u32 {
        let fallback = self.width * 2;
        match self.dense() {
            Some(d) => d.experts.get(layer, shared, proj, fallback),
            None if shared => experts::shared_width(fallback),
            None => fallback,
        }
    }

    /// Each routed expert's half-bit width, where a projection mixes them.
    fn expert_mix(&self, layer: usize, proj: experts::Proj) -> Option<&[u32]> {
        self.dense()?.experts.mixed(layer, proj)
    }

    /// Which projection probes layer shapes: `gate` or `up`.
    fn probe_proj(&self, layer: usize) -> experts::Proj {
        let index = experts::index_file(layer);
        match self.with(&index, |f| Ok(experts::has_gate(f))) {
            Ok(false) => experts::Proj::Up,
            _ => experts::Proj::Gate,
        }
    }

    /// Trellis forms for one routed layer's projections.
    fn expert_forms(&self, layer: usize) -> Result<experts::Forms, String> {
        let index = experts::index_file(layer);
        let projs: &[experts::Proj] = match self.probe_proj(layer) {
            experts::Proj::Gate => &experts::Proj::ALL,
            _ => &experts::Proj::NO_GATE,
        };
        let (mut routed, mut shared, mut shared_n) = ([None; 3], [None; 3], 0usize);
        for &p in projs {
            let kr = self.expert_width(layer, false, p);
            let ks = self.expert_width(layer, true, p);
            let book = |k2: u32| -> Result<Codebook, String> {
                let file = experts::codes_file(layer, k2);
                if !self.exists(&file) {
                    return Err(format!(
                        "layer {layer}: {index}.safetensors has no {file}.safetensors"
                    ));
                }
                let book = self
                    .with(&file, |f| experts::codebook(f, false, p))
                    .map_err(|e| format!("layer {layer}: {file}.safetensors: {e}"))?;
                let tag = experts::width_tag(k2);
                trellis::form_for_half(k2, book)
                    .map(|_| book)
                    .ok_or_else(|| {
                        format!("layer {layer}: {file}.safetensors lacks {tag} {book:?}")
                    })
            };
            let rbook = book(kr)?;
            routed[p as usize] = Some(match self.expert_mix(layer, p) {
                // Every width's file must use one codebook.
                Some(each) => {
                    for k2 in experts::distinct(each) {
                        if !k2.is_multiple_of(2) {
                            let tag = experts::width_tag(k2);
                            return Err(format!(
                                "layer {layer}: mixed {} {tag} unsupported",
                                p.name()
                            ));
                        }
                        if book(k2)? != rbook {
                            return Err(format!("layer {layer}: mixed {} codebooks", p.name()));
                        }
                    }
                    trellis::mixed_for(rbook)
                        .ok_or_else(|| format!("layer {layer}: mixed {rbook:?} unsupported"))?
                }
                None => trellis::form_for_half(kr, rbook).ok_or_else(|| {
                    let tag = experts::width_tag(kr);
                    format!("layer {layer}: {tag} {rbook:?} unsupported")
                })?,
            });
            let sform = self
                .with(&experts::codes_file(layer, ks), |f| {
                    experts::codebook(f, true, p)
                })
                .ok()
                .and_then(|book| trellis::turned_for_half(ks, book));
            if let Some(f) = sform {
                shared[p as usize] = Some(f);
                shared_n += 1;
            }
        }
        Ok(experts::Forms {
            routed,
            shared: (shared_n == projs.len()).then_some(shared),
        })
    }

    /// Verifies unmodified base expert checksums when qheal targets them.
    fn check_expert(
        &self,
        layer: usize,
        shared: bool,
        proj: experts::Proj,
        width: u32,
        mix: Option<&[u32]>,
    ) -> Result<(), Error> {
        let Some(qheal) = &self.qheal else {
            return Ok(());
        };
        let widths = match mix {
            Some(each) => experts::distinct(each),
            None => vec![width],
        };
        let index = experts::index_file(layer);
        for k in widths {
            let spec = experts::Spec {
                layer,
                shared,
                k,
                proj,
            };
            if !qheal.needs_expert(spec) {
                continue;
            }
            let codes = experts::codes_file(layer, k);
            self.with(&index, |idx| {
                self.with(&codes, |c| qheal.check_expert(spec, mix, idx, c))
            })?;
        }
        Ok(())
    }

    /// Packed expert codes, optionally sliced along axes.
    fn expert_codes(&self, layer: usize, local: &str, cut: experts::Cut) -> Result<Vec<u8>, Error> {
        let (shared, proj) = experts::target(local).ok_or_else(|| Error::Missing(local.into()))?;
        let width = self.expert_width(layer, shared, proj);
        let probe = self.probe_proj(layer);
        let probe_k = self.expert_width(layer, false, probe);
        let shared_k = self.expert_width(layer, true, probe);
        let sizes = self.with(&experts::index_file(layer), |f| {
            experts::sizes(f, probe_k, shared_k).ok_or_else(|| Error::Missing(local.into()))
        })?;
        let mix = self.expert_mix(layer, proj).filter(|_| !shared);
        self.check_expert(layer, shared, proj, width, mix)?;
        if let Some(each) = mix {
            let mut set = experts::Mixed::new(local, sizes, each, cut)?;
            for k in experts::distinct(each) {
                self.with(&experts::codes_file(layer, k), |f| set.fill(f, k))?;
            }
            return Ok(set.bytes);
        }
        let file = experts::codes_file(layer, width);
        let cut = if shared { experts::Cut::default() } else { cut };
        let read = |f: &File| experts::packed(f, local, sizes, width, cut);
        let mut bytes = self.with(&file, read)?;
        // The shared expert is a rotated file: its rotations follow.
        if let Some(stem) = local.strip_suffix(".weight").filter(|_| shared) {
            let index = experts::index_file(layer);
            for end in ["suh", "svh"] {
                let name = format!("{stem}.{end}");
                let v = self.view(&index, |f| experts::floats(f, &name, width))?;
                bytes.extend(v.iter().flat_map(|x| F16::from(*x).0.to_le_bytes()));
            }
        }
        Ok(bytes)
    }

    /// Whether `file` holds tensor or matrix `local`.
    fn has_tensor(&self, file: &str, local: &str) -> bool {
        let stem = match local.rsplit_once('.') {
            Some((m, part)) if ["weight", "codes", "suh", "svh"].contains(&part) => m,
            _ => local,
        };
        let record = format!("{stem}.record");
        self.with(file, |f| {
            Ok(f.shape(local).is_some() || f.shape(&record).is_some())
        })
        .unwrap_or(false)
    }

    /// The file holding `name`, and the name inside it.
    fn place(&self, name: &str) -> (String, String) {
        match &self.layout {
            Layout::Dense(d) => self.dense_place(d, name),
            Layout::Groups(g) => {
                let vocab = g.vocab_file();
                g.place(name, |local| self.has_tensor(&vocab, local))
            }
        }
    }

    fn with<T>(
        &self,
        file: &str,
        read: impl FnOnce(&File) -> Result<T, Error>,
    ) -> Result<T, Error> {
        let found = self.files.lock().expect("exlr8 files").get(file).cloned();
        let f = match found {
            Some(f) => f,
            None => {
                let name = format!("{file}.safetensors");
                let fresh = Arc::new(match &self.at {
                    Where::Dir(dir) => File::open_with(&dir.join(name), self.reads)?,
                    Where::Url(base) => File::remote(&format!("{base}{name}"))?,
                });
                let mut files = self.files.lock().expect("exlr8 files");
                files.entry(file.into()).or_insert(fresh).clone()
            }
        };
        read(&f)
    }

    fn view<T>(
        &self,
        file: &str,
        read: impl FnOnce(View<'_>) -> Result<T, Error>,
    ) -> Result<T, Error> {
        self.with(file, |f| read(View::with(f, self.qheal.as_ref(), file)))
    }

    /// Whether release file `file` opens.
    fn has(&self, file: &str) -> bool {
        self.with(file, |_| Ok(())).is_ok()
    }

    /// Byte offset, dtype and shape for a plain tensor.
    pub fn raw_location(&self, name: &str) -> Result<Option<RawSpan>, Error> {
        let (file, local) = self.place(name);
        let matrix = local.strip_suffix(".weight").unwrap_or(&local).to_string();
        let opened = self.view(&file, |f| {
            let find = |tensor: &str| -> Result<Option<RawSpan>, Error> {
                let Some((path, offset, _)) = f.location(tensor)? else {
                    return Ok(None);
                };
                let (Some(dtype), Some(shape)) = (f.dtype(tensor), f.shape(tensor)) else {
                    return Ok(None);
                };
                Ok(Some(RawSpan {
                    path: path.to_path_buf(),
                    offset,
                    dtype: dtype.to_string(),
                    shape: shape.to_vec(),
                }))
            };
            if let Some(found) = find(&local)? {
                return Ok(Some(found));
            }
            if let Ok(r) = record(f, &matrix) {
                let suffix = match r.format {
                    BF16 => Some("bf16"),
                    FP32 => Some("fp32"),
                    _ => None,
                };
                if let Some(ext) = suffix
                    && let Some(found) = find(&format!("{matrix}.{ext}"))?
                {
                    return Ok(Some(found));
                }
            }
            Ok(None)
        });
        match opened {
            Ok(found) => Ok(found),
            Err(Error::Missing(_)) => Ok(None),
            Err(e) => Err(e),
        }
    }

    /// Packed bytes of `name`, or `range` rows `(first, count)`.
    pub fn packed(&self, name: &str, range: Option<(usize, usize)>) -> Result<Vec<u8>, Error> {
        if let Some((layer, local)) = self.expert(name) {
            let cut = experts::Cut {
                experts: range,
                inner: None,
            };
            return self.expert_codes(layer, local, cut);
        }
        let (file, local) = self.place(name);
        self.view(&file, |f| packed_dense(f, &local, range))
    }

    /// Tensor `name` as f32. `M.codes`, `M.suh`, `M.svh`: unrotated parts.
    pub fn read(&self, name: &str) -> Result<Vec<f32>, Error> {
        if let Some((layer, local)) = self.expert(name) {
            let target = experts::target(local);
            let k = target
                .map(|(shared, proj)| self.expert_width(layer, shared, proj))
                .unwrap_or(self.width * 2);
            let mix = target.and_then(|(shared, proj)| match shared {
                true => None,
                false => self.expert_mix(layer, proj),
            });
            if let Some((shared, proj)) = target {
                self.check_expert(layer, shared, proj, k, mix)?;
            }
            return self.view(&experts::index_file(layer), |f| match mix {
                Some(each) => experts::mixed_floats(f, local, each),
                None => experts::floats(f, local, k),
            });
        }
        let (file, local) = self.place(name);
        self.view(&file, |f| {
            let (matrix_name, part) = match local.rsplit_once('.') {
                Some((m, part)) if ["weight", "codes", "suh", "svh"].contains(&part) => (m, part),
                _ => (local.as_str(), "weight"),
            };
            if f.shape(&format!("{matrix_name}.record")).is_none() {
                return f.floats(&local);
            }
            f.verify_matrix(matrix_name)?;
            match part {
                "codes" => codes(f, matrix_name),
                "suh" | "svh" => halves(f, &format!("{matrix_name}.{part}")),
                _ => matrix(f, matrix_name),
            }
        })
    }
}

impl Release {
    /// A routed layer and expert name in the `dense/` layout.
    fn expert<'a>(&self, name: &'a str) -> Option<(usize, &'a str)> {
        experts::split(name, &self.dense()?.prefix)
    }

    /// The `dense/` file holding `name`, and its stored name.
    fn dense_place(&self, d: &Dense, name: &str) -> (String, String) {
        if d.single.is_none()
            && let Some(rest) = name.strip_prefix(&d.prefix)
            && let Some((layer, local)) = rest.split_once('.')
            && let Ok(layer) = layer.parse::<usize>()
        {
            return (
                format!("dense/exlr8-dense-{layer:03}"),
                d.stored(layer, local),
            );
        }
        for (stem, hf) in &d.vocab {
            if let Some(end) = past(name, hf) {
                return (VOCAB.into(), format!("{stem}{end}"));
            }
        }
        for extra in &d.extras {
            if self.has_tensor(extra, name) {
                return (extra.clone(), name.into());
            }
        }
        (VOCAB.into(), name.into())
    }

    /// Whether shard `file` exists without parsing its header.
    fn exists(&self, file: &str) -> bool {
        match &self.at {
            Where::Dir(dir) => dir.join(format!("{file}.safetensors")).is_file(),
            Where::Url(_) => self.has(file),
        }
    }

    /// Opens unopened local shards in parallel.
    fn open_names(&self, names: &[&str]) {
        let Where::Dir(dir) = &self.at else {
            return;
        };
        let missing: Vec<&str> = {
            let files = self.files.lock().expect("exlr8 files");
            names
                .iter()
                .copied()
                .filter(|f| !files.contains_key(*f))
                .collect()
        };
        if missing.len() <= 1 {
            return;
        }
        let opened = open_local(dir, &missing, self.reads);
        let mut files = self.files.lock().expect("exlr8 files");
        for (name, f) in opened {
            files.entry(name).or_insert(f);
        }
    }

    fn open_shards(&self, shards: &[Shard]) {
        let names: Vec<&str> = shards.iter().map(|s| s.file.as_str()).collect();
        self.open_names(&names);
    }

    /// Every shard, and how its names become HF names.
    fn shards(&self) -> Vec<Shard> {
        let d = match &self.layout {
            Layout::Groups(g) => {
                return g.shards(|file| self.exists(file));
            }
            Layout::Dense(d) => d,
        };
        let vocab = Shard {
            renames: d.vocab.clone(),
            ..Shard::new(VOCAB.into(), d.vocab_prefix.clone())
        };
        let mut out = vec![vocab];
        for extra in &d.extras {
            out.push(Shard {
                plain: d.plain,
                ..Shard::new(extra.clone(), String::new())
            });
        }
        for layer in 0.. {
            let file = format!("dense/exlr8-dense-{layer:03}");
            if !self.exists(&file) {
                break;
            }
            let mut shard = Shard::new(file, format!("{}{layer}.", d.prefix));
            for ((at, matrix), k) in &d.widths {
                if *at == layer {
                    shard.picked.push((matrix.clone(), *k));
                }
            }
            out.push(shard);
        }
        out
    }

    /// A shard's slices, keeping each matrix in its compact form.
    fn offered(f: &File, shard: &Shard) -> Vec<Slice> {
        let raw = f.slices();
        let mut out = Vec::new();
        for s in &raw {
            let Some(stem) = s.name.strip_suffix(".record") else {
                continue;
            };
            let Some(matrix) = shard.matrix(stem) else {
                continue;
            };
            let name = |part: &str| shard.name(&format!("{matrix}.{part}"));
            let plain = View::plain(f);
            let r = record(plain, stem);
            let rows = r.as_ref().is_ok_and(|r| r.format == ROWS);
            let side = |s: &str| f.shape(&format!("{stem}.{s}")).filter(|_| !rows);
            let (Some(suh), Some(svh)) = (side("suh"), side("svh")) else {
                // Other formats decode to the HF weight.
                if let Ok(r) = r {
                    let stored = match r.format {
                        FP32 => Stored::F32,
                        format => block_form(format).map_or(Stored::BF16, Stored::Form),
                    };
                    out.push(Slice {
                        name: name("weight"),
                        shape: vec![r.out, r.inp],
                        stored,
                    });
                }
                continue;
            };
            let (inp, outp) = (suh[0], svh[0]);
            let Ok((tensor, book)) = coded(plain, &format!("{stem}.trellis")) else {
                continue;
            };
            let Some(entries) = f.shape(&tensor) else {
                continue;
            };
            let k = (entries[0] * entries[1] * 8 / (inp * outp)) as u32;
            let Some(form) = trellis::form_for(k, book) else {
                continue;
            };
            // Keep the matrix packed, its rotations beside the codes.
            let whole = trellis::turned_for(k, book).map_or(Stored::F32, Stored::Form);
            let parts = [
                ("weight", vec![outp, inp], whole),
                ("codes", vec![outp, inp], Stored::Form(form)),
                ("suh", vec![inp], Stored::F16),
                ("svh", vec![outp], Stored::F16),
            ];
            for (part, shape, stored) in parts {
                out.push(Slice {
                    name: name(part),
                    shape,
                    stored,
                });
            }
        }
        // Each matrix's stored parts, then codebook-named codes.
        let parts = [
            "record", "checksum", "trellis", "rows", "suh", "svh", "fp8", "scale", "q4", "s4",
            "q2", "s2", "e8m0", "bf16", "fp32",
        ];
        let part = |n: &str| {
            n.rsplit_once('.')
                .is_some_and(|(_, end)| parts.contains(&end))
                || n.contains(".trellis.")
                || n.contains(".rows.")
                || n.starts_with("__pad")
        };
        for s in raw {
            let kept = shard.plain && !s.name.starts_with("__pad");
            if kept || !part(&s.name) {
                out.push(Slice {
                    name: shard.name(&s.name),
                    ..s
                });
            }
        }
        out
    }
    /// Scans shards once, returning offered slices and gap notes.
    fn scan(&self) -> (Vec<Slice>, Vec<String>) {
        if let Some(cached) = self.slices.lock().expect("exlr8 slices").as_ref() {
            return cached.clone();
        }
        let shards = self.shards();
        self.open_shards(&shards);
        let mut out = Vec::new();
        let mut notes = Vec::new();
        for shard in shards {
            let slices = self.with(&shard.file, |f| Ok(Self::offered(f, &shard)));
            out.extend(slices.unwrap_or_default());
        }
        let Some(dense) = self.dense() else {
            let pair = (out, notes);
            *self.slices.lock().expect("exlr8 slices") = Some(pair.clone());
            return pair;
        };
        // Routed layers keep their experts apart.
        let listed = dense.experts.layers();
        let mut layers = listed.clone();
        for s in &out {
            if let Some(n) = s
                .name
                .strip_prefix(&dense.prefix)
                .and_then(|r| r.split('.').next())
                .and_then(|d| d.parse::<usize>().ok())
            {
                layers.push(n);
            }
        }
        if let Where::Dir(dir) = &self.at
            && let Ok(entries) = std::fs::read_dir(dir.join("experts"))
        {
            for entry in entries.flatten() {
                let name = entry.file_name().to_string_lossy().into_owned();
                if let Some(n) = name
                    .strip_prefix("exlr8-layer-")
                    .and_then(|s| s.strip_suffix(".index.safetensors"))
                    .and_then(|s| s.parse::<usize>().ok())
                {
                    layers.push(n);
                }
            }
        }
        for layer in 0.. {
            let has_idx = self.has(&experts::index_file(layer));
            let has_dense =
                dense.single.is_none() && self.has(&format!("dense/exlr8-dense-{layer:03}"));
            if !has_idx && !has_dense {
                break;
            }
            if has_idx {
                layers.push(layer);
            }
        }
        layers.sort_unstable();
        layers.dedup();
        for layer in layers {
            let index = experts::index_file(layer);
            if !self.has(&index) {
                if listed.contains(&layer) {
                    notes.push(format!("layer {layer}: missing {index}.safetensors"));
                }
                continue;
            }
            let forms = match self.expert_forms(layer) {
                Ok(forms) => forms,
                Err(why) => {
                    notes.push(why);
                    continue;
                }
            };
            let probe = self.probe_proj(layer);
            let (probe_k, shared_k) = (
                self.expert_width(layer, false, probe),
                self.expert_width(layer, true, probe),
            );
            let found = self
                .with(&index, |f| {
                    Ok(experts::offered(
                        f,
                        &dense.prefix,
                        layer,
                        probe_k,
                        shared_k,
                        forms,
                    ))
                })
                .unwrap_or_default();
            if found.is_empty() {
                let tag = experts::width_tag(probe_k);
                notes.push(format!(
                    "layer {layer}: {index}.safetensors lacks {tag} metadata"
                ));
            }
            out.extend(found);
        }
        let pair = (out, notes);
        *self.slices.lock().expect("exlr8 slices") = Some(pair.clone());
        pair
    }
}

impl Offer for Release {
    fn mixed_widths(&self, name: &str) -> Option<Vec<u32>> {
        let prefix = self.dense()?.prefix.as_str();
        let (layer, local) = experts::split(name, prefix)?;
        let (shared, proj) = experts::target(local)?;
        (!shared && local.ends_with(".weight")).then(|| {
            self.expert_mix(layer, proj)
                .map(|w| w.iter().map(|k2| k2 / 2).collect())
        })?
    }

    fn slices(&self) -> Vec<Slice> {
        self.scan().0
    }

    fn floats(&self, name: &str) -> Result<Vec<f32>, Error> {
        self.read(name)
    }

    fn packed(&self, name: &str) -> Result<Vec<u8>, Error> {
        Release::packed(self, name, None)
    }

    fn i64s(&self, name: &str) -> Result<Vec<i64>, Error> {
        let (file, local) = self.place(name);
        self.view(&file, |f| f.i64s(&local))
    }

    fn packed_rows(&self, name: &str, rows: (usize, usize)) -> Result<Vec<u8>, Error> {
        Release::packed(self, name, Some(rows))
    }

    /// Routed experts are cut. Other matrices are read whole.
    fn packed_share(&self, name: &str, rows: (usize, usize)) -> Result<Vec<u8>, Error> {
        let routed = self
            .expert(name)
            .is_some_and(|(_, l)| l.starts_with("experts."));
        Release::packed(self, name, routed.then_some(rows))
    }

    /// Routed experts cut along expert or inner axis.
    fn packed_axis(&self, name: &str, axis: u32, range: (usize, usize)) -> Result<Vec<u8>, Error> {
        let Some((layer, local)) = self.expert(name) else {
            return Release::packed(self, name, None);
        };
        let cut = if !local.starts_with("experts.") {
            experts::Cut::default()
        } else if axis == 0 {
            experts::Cut {
                experts: Some(range),
                inner: None,
            }
        } else {
            experts::Cut {
                experts: None,
                inner: Some((axis, range.0, range.1)),
            }
        };
        self.expert_codes(layer, local, cut)
    }

    /// Routed experts cut along both expert and inner axes.
    fn packed_axes(
        &self,
        name: &str,
        axis0: (usize, usize),
        inner: (u32, usize, usize),
    ) -> Result<Vec<u8>, Error> {
        let Some((layer, local)) = self.expert(name) else {
            return Release::packed(self, name, None);
        };
        let cut = if local.starts_with("experts.") {
            experts::Cut {
                experts: Some(axis0),
                inner: Some(inner),
            }
        } else {
            experts::Cut::default()
        };
        self.expert_codes(layer, local, cut)
    }

    fn origin(&self) -> Option<String> {
        Some(match &self.at {
            Where::Dir(dir) => dir.display().to_string(),
            Where::Url(url) => url.clone(),
        })
    }

    fn notes(&self) -> Vec<String> {
        self.scan().1
    }
}
