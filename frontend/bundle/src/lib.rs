//! A Hugging Face model directory: graph, weights, tokenizer, chat config.

mod arch;
mod df2p;
pub mod dflash;
#[cfg(test)]
mod dflash_test;
#[cfg(test)]
mod exlr8_test;
pub mod family;
mod gguf;
#[cfg(test)]
mod gguf_test;
pub mod hy4_dfly;
pub mod mtp;
#[cfg(test)]
mod mtp_test;
pub mod names;
#[cfg(test)]
mod names_test;
#[cfg(test)]
mod overrides_test;
pub mod parts;
pub(crate) mod permute;
#[cfg(test)]
mod permute_test;
pub(crate) mod repack;
#[cfg(test)]
mod repack_test;
pub mod sprite;
pub mod taps;

pub use arch::architectures;
pub use repack::{repack_head, repack_weights};

use names::Rule;
use serde::Deserialize;
use std::error::Error;
use std::path::{Path, PathBuf};
use tessera_checkpoint::{Offer, Stored};
use tessera_engine::decoder::Config;
use tessera_engine::form::{F32_FORM, Load, named};
use tessera_engine::hf::MODEL_TYPE;
use tessera_engine::keys::{At, Keys, Offered};
use tessera_engine::progress::{Progress, Unit};
use tessera_engine::wasm::Module;
use tessera_engine::{DimName, Graph, Pins, PleConfig, Steps, Tensor, Weight, WeightShare};
use tessera_tokenize::hf::Hf;

/// One id or a list, the `generation_config.json` shape.
#[derive(Deserialize)]
#[serde(untagged)]
enum Ids {
    One(u32),
    Many(Vec<u32>),
}

#[derive(Deserialize)]
struct Generation {
    eos_token_id: Option<Ids>,
}

type Failure = Box<dyn Error + Send + Sync>;

/// Weights read one at a time as they load.
pub trait Stream {
    /// Each weight in graph order, cut to `shares` where possible.
    fn stream(
        &self,
        shares: &dyn Fn(u32) -> Option<WeightShare>,
        take: &mut dyn FnMut(u32, Weight) -> Result<(), Failure>,
    ) -> Result<(), Failure>;

    /// The integer tensor `name`, read whole.
    fn i64s(&self, name: &str) -> Result<Vec<i64>, Failure> {
        Err(format!("{name}: integer tensors need an open release").into())
    }
}

/// A model's weights: held, or read as they load.
pub enum Weights {
    Held(Vec<Weight>),
    Streamed(Box<dyn Stream>),
}

impl Weights {
    /// Each weight in graph order, one held at a time.
    pub fn each<E: Into<Box<dyn Error + Send + Sync>>>(
        &self,
        take: impl FnMut(u32, &Weight) -> Result<(), E>,
    ) -> Result<(), Box<dyn Error + Send + Sync>> {
        self.each_rows(|_| None, take)
    }

    /// As `each`. Streams read only the kept `rows`.
    pub fn each_rows<E: Into<Box<dyn Error + Send + Sync>>>(
        &self,
        rows: impl Fn(u32) -> Option<(usize, usize)>,
        take: impl FnMut(u32, &Weight) -> Result<(), E>,
    ) -> Result<(), Box<dyn Error + Send + Sync>> {
        self.each_share(|at| rows(at).map(|(f, c)| WeightShare::axis(0, f, c)), take)
    }

    /// As `each`. Streams read only the kept share slice.
    pub fn each_share<E: Into<Box<dyn Error + Send + Sync>>>(
        &self,
        shares: impl Fn(u32) -> Option<WeightShare>,
        mut take: impl FnMut(u32, &Weight) -> Result<(), E>,
    ) -> Result<(), Box<dyn Error + Send + Sync>> {
        match self {
            Weights::Held(all) => {
                for (at, w) in all.iter().enumerate() {
                    take(at as u32, w).map_err(Into::into)?;
                }
                Ok(())
            }
            Weights::Streamed(stream) => {
                stream.stream(&shares, &mut |at, w| take(at, &w).map_err(Into::into))
            }
        }
    }

    /// As `each_share`, as a step that counts `count` weights.
    pub fn each_counted<E: Into<Box<dyn Error + Send + Sync>>>(
        &self,
        progress: &Progress,
        count: u32,
        shares: impl Fn(u32) -> Option<WeightShare>,
        mut take: impl FnMut(u32, &Weight) -> Result<(), E>,
    ) -> Result<(), Box<dyn Error + Send + Sync>> {
        let step = progress.step("weights", Unit::Items, Some(count.into()));
        // Sizing runners only count bytes, so skip the reads.
        if tessera_engine::sizer::counting() {
            step.finish();
            return Ok(());
        }
        self.each_share(shares, |at, w| {
            take(at, w)?;
            step.add(1);
            Ok::<_, E>(())
        })?;
        step.finish();
        Ok(())
    }
}

/// Vision tower descriptor paired with a multimodal decoder bundle.
#[derive(Clone, Debug)]
pub struct DecoderVision {
    pub kind: &'static str,
    pub dir: std::path::PathBuf,
    pub vision_path: Option<std::path::PathBuf>,
    pub manifest: Option<String>,
    pub json: String,
    pub pos_grid: usize,
    pub min_pixels: usize,
    pub max_pixels: usize,
    pub image_token: u32,
    pub max_merged: usize,
}

/// Vision tower graph, weights, pins, and optional newline.
pub struct LoadedVision {
    pub graph: Graph,
    pub weights: Vec<Weight>,
    pub pins: Pins,
    pub newline: Option<Vec<f32>>,
}

/// One registered multimodal vision tower weight loader.
pub(crate) struct VisionLoader {
    pub kind: &'static str,
    pub load: fn(&DecoderVision) -> Result<LoadedVision, Failure>,
}

arch::gather! {
    /// Every vision tower loader registered in this crate.
    #[gather]
    pub(crate) static VISION_LOADERS: scattered_collect::ScatteredSlice<VisionLoader>;
}

/// Registers a vision tower weight loader by kind name.
macro_rules! vision {
    ($kind:literal, $load:expr $(,)?) => {
        const _: () = {
            $crate::arch::scatter! {
                #[scatter($crate::VISION_LOADERS)]
                static LOADER: $crate::VisionLoader = $crate::VisionLoader {
                    kind: $kind,
                    load: $load,
                };
            }
        };
    };
}
pub(crate) use vision;

/// Loads vision tower weights from a `DecoderVision` descriptor.
pub fn load_vision(vis: &DecoderVision) -> Result<LoadedVision, Failure> {
    let loader = VISION_LOADERS
        .iter()
        .find(|l| l.kind == vis.kind)
        .ok_or_else(|| format!("unknown vision kind `{}`", vis.kind))?;
    (loader.load)(vis)
}

pub struct Bundle {
    pub graph: Graph,
    pub weights: Weights,
    /// Forms packed in the file, when any are.
    pub pins: Option<Pins>,
    pub tokenizer: Hf,
    pub chat: Option<ChatConfig>,
    /// Ids that end an answer.
    pub stop: Vec<u32>,
    /// Model `config.json` with recipe overrides applied.
    pub config: Option<String>,
    /// Host PLE table config, when needed.
    pub ple: Option<PleConfig>,
    /// Loaded vision tower for multimodal chat models.
    pub vision: Option<DecoderVision>,
}

/// `tokenizer_config.json` text and its folder.
pub struct ChatConfig {
    pub dir: PathBuf,
    pub text: String,
}

impl ChatConfig {
    /// The end token, when a chat template is also given.
    fn eos_token(&self) -> Result<Option<String>, Failure> {
        let config: serde_json::Value = serde_json::from_str(&self.text)?;
        let templated = config.get("chat_template").is_some_and(|t| !t.is_null())
            || self.dir.join("chat_template.jinja").is_file();
        let eos = &config["eos_token"];
        let eos = eos.as_str().or_else(|| eos["content"].as_str());
        Ok(eos.filter(|_| templated).map(str::to_owned))
    }
}

/// Config values a recipe sets, by the file they override.
#[derive(Clone, Debug, Default)]
pub struct Overrides {
    files: serde_json::Map<String, serde_json::Value>,
    trust_template: bool,
    vision_path: Option<PathBuf>,
}

impl Overrides {
    pub fn new(files: serde_json::Map<String, serde_json::Value>) -> Self {
        Self {
            files,
            trust_template: false,
            vision_path: None,
        }
    }

    /// Allows an unverified GGUF chat template to load.
    pub fn trust_template(&mut self) {
        self.trust_template = true;
    }

    /// Sets an explicit sidecar vision checkpoint path override.
    pub fn set_vision_path(&mut self, path: PathBuf) {
        self.vision_path = Some(path);
    }

    /// Explicit sidecar vision checkpoint path, when set.
    pub fn vision_path(&self) -> Option<&Path> {
        self.vision_path.as_deref()
    }

    pub(crate) fn trusts_template(&self) -> bool {
        self.trust_template
    }

    /// Overridden chat template from `tokenizer_config.json`, if set.
    pub(crate) fn chat_template(&self) -> Option<&str> {
        self.files
            .get("tokenizer_config.json")?
            .get("chat_template")?
            .as_str()
    }

    /// Sets `key` in `file`'s table, over any value there.
    pub fn set(&mut self, file: &str, key: &str, value: serde_json::Value) {
        let table = self
            .files
            .entry(file)
            .or_insert_with(|| serde_json::json!({}));
        if let Some(table) = table.as_object_mut() {
            table.insert(key.into(), value);
        }
    }

    /// The tables for files in `folder`, keyed from inside it.
    pub fn under(&self, folder: &str) -> Self {
        let prefix = format!("{folder}/");
        let mut files = serde_json::Map::new();
        for (key, table) in &self.files {
            if let Some(inner) = key.strip_prefix(&prefix) {
                files.insert(inner.into(), table.clone());
            }
        }
        Self {
            files,
            trust_template: self.trust_template,
            vision_path: self.vision_path.clone(),
        }
    }

    /// The config `build` reads: the recipe's `key` table, then `path`.
    pub fn read<T>(
        &self,
        key: &str,
        path: Option<&Path>,
        build: impl FnOnce(&mut Keys) -> T,
    ) -> Result<T, Box<dyn Error + Send + Sync>> {
        let mut offers = Vec::new();
        if let Some(table) = self.files.get(key) {
            let (name, root) = (format!("recipe [config.\"{key}\"]"), table.clone());
            offers.push(Offered { name, root });
        }
        if let Some(path) = path {
            match std::fs::read_to_string(path) {
                Ok(text) => offers.push(Offered::parse(&path.display().to_string(), &text)?),
                // The recipe table alone can carry the config.
                Err(e) if e.kind() == std::io::ErrorKind::NotFound && !offers.is_empty() => {}
                Err(e) => return Err(read_error(key, path, &e).into()),
            }
        }
        let mut keys = Keys::new(&offers);
        let config = build(&mut keys);
        keys.finish()?;
        Ok(config)
    }

    /// The config `build` reads from `dir/config.json`, as `read`.
    pub fn config<T>(
        &self,
        dir: &Path,
        build: impl FnOnce(&mut Keys) -> T,
    ) -> Result<T, Box<dyn Error + Send + Sync>> {
        self.read("config.json", Some(&dir.join("config.json")), build)
    }

    /// `path`'s JSON with the recipe's `key` table overlaid on top.
    pub fn merged(&self, key: &str, path: &Path) -> Result<String, Box<dyn Error + Send + Sync>> {
        let text = std::fs::read_to_string(path)?;
        let Some(over) = self.files.get(key) else {
            return Ok(text);
        };
        let mut base: serde_json::Value = serde_json::from_str(&text)?;
        overlay(&mut base, over);
        Ok(serde_json::to_string(&base)?)
    }
}

/// Why `path` could not be read, with the fix.
fn read_error(key: &str, path: &Path, error: &std::io::Error) -> String {
    if error.kind() == std::io::ErrorKind::NotFound {
        return format!(
            "{} is missing: write it or set the recipe [config.\"{key}\"] table",
            path.display()
        );
    }
    format!("{}: {error}", path.display())
}

/// Overlays JSON object keys from `over` onto `base`.
fn overlay(base: &mut serde_json::Value, over: &serde_json::Value) {
    if let (serde_json::Value::Object(dst), serde_json::Value::Object(src)) = (&mut *base, over) {
        for (k, v) in src {
            match dst.get_mut(k) {
                Some(existing) => overlay(existing, v),
                None => {
                    dst.insert(k.clone(), v.clone());
                }
            }
        }
    } else {
        *base = over.clone();
    }
}

/// The weights and their forms, in `offer`'s layout.
pub fn pull(
    graph: &Graph,
    offer: &dyn Offer,
    layers: u64,
    rules: &[&[Rule]],
) -> Result<(Vec<Weight>, Pins), Box<dyn Error + Send + Sync>> {
    pull_shared(graph, offer, layers, rules, &|_| None)
}

/// Send-safe loaded weight before wrapping in a `Tensor`.
pub(crate) struct Loaded {
    form: &'static dyn Load,
    data: RawData,
}

enum RawData {
    Floats(Vec<usize>, Vec<f32>),
    Packed(Vec<u8>),
    Filed(std::sync::Arc<dyn tessera_engine::Filed>),
}

type Slot = std::sync::Mutex<Option<Result<Loaded, Failure>>>;

impl Loaded {
    pub(crate) fn into_weight(self) -> Weight {
        match self.data {
            RawData::Floats(shape, v) => Weight::Floats(Tensor::f32(shape, v)),
            RawData::Packed(b) => Weight::Packed(self.form, b),
            RawData::Filed(file) => Weight::Filed(self.form, file),
        }
    }
}

/// Reads one claimed weight from `offer`.
fn load_claim(
    graph: &Graph,
    offer: &dyn Offer,
    slice: &tessera_checkpoint::Slice,
    c: &names::Claim,
    at: usize,
    share: Option<WeightShare>,
) -> Result<Loaded, Failure> {
    let w = &graph.weights[at];
    let axis = |e: &tessera_engine::DimExpr| e.value(&graph.dims, &|_| None).map(|n| n as usize);
    let shape: Option<Vec<usize>> = w.ty.shape.0.iter().map(axis).collect();
    let form = form(slice.stored, !c.parts.is_empty())?;
    let packed = matches!(slice.stored, Stored::Form(src) if src.name() != "f32");
    let data = match (packed, c.rows) {
        _ if !c.parts.is_empty() => stacked_raw(offer, slice.stored, &c.parts, shape)?,
        (true, Some((base, len))) => {
            let rows = match share {
                Some(s) if s.axis == 0 && s.outer.is_none() => (base + s.first, s.count),
                _ => (base, len),
            };
            RawData::Packed(offer.packed_rows(&c.name, rows)?)
        }
        (true, None) => match (share, offer.filed(&c.name)) {
            (Some(s), None) => RawData::Packed(match s.outer {
                Some(outer) => offer.packed_axes(&c.name, outer, (s.axis, s.first, s.count))?,
                None => offer.packed_axis(&c.name, s.axis, (s.first, s.count))?,
            }),
            (_, Some(file)) => RawData::Filed(file),
            (None, None) => RawData::Packed(offer.packed(&c.name)?),
        },
        (false, _) => floats_raw(offer, slice, c.rows, shape)?,
    };
    Ok(Loaded { form, data })
}

/// Send-safe variant of `pull` for concurrent multi-graph loading.
pub(crate) fn pull_raw(
    graph: &Graph,
    offer: &dyn Offer,
    layers: u64,
    rules: &[&[Rule]],
    shares: &dyn Fn(u32) -> Option<WeightShare>,
) -> Result<(Vec<Loaded>, Pins), Failure> {
    let slices = offer.slices();
    let claims = names::resolve_offer(graph, offer, &slices, rules)?;
    let by_name: std::collections::HashMap<&str, &tessera_checkpoint::Slice> =
        slices.iter().map(|s| (s.name.as_str(), s)).collect();
    let count = claims.len();
    let wanted: Vec<_> = (0..count).map(|i| shares(i as u32)).collect();
    let threads = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .clamp(1, 8)
        .min(count);
    let mut loaded = Vec::with_capacity(count);
    let mut forms: Vec<&'static dyn Load> = Vec::with_capacity(count);
    if threads <= 1 || count < 8 {
        for (at, c) in claims.iter().enumerate() {
            let item = load_claim(graph, offer, by_name[c.name.as_str()], c, at, wanted[at])?;
            forms.push(item.form);
            loaded.push(item);
        }
        return Ok((
            loaded,
            attach_mixed(gguf::pins(graph, &forms, layers), graph, offer, &claims),
        ));
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let results: Vec<Slot> = (0..count).map(|_| std::sync::Mutex::new(None)).collect();
    std::thread::scope(|scope| {
        for _ in 0..threads {
            let (claims, by_name, wanted, next, results) =
                (&claims, &by_name, &wanted, &next, &results);
            scope.spawn(move || {
                loop {
                    let at = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if at >= count {
                        break;
                    }
                    let c = &claims[at];
                    let res = load_claim(graph, offer, by_name[c.name.as_str()], c, at, wanted[at]);
                    *results[at].lock().expect("weight slot") = Some(res);
                }
            });
        }
    });
    for slot in results {
        let item = slot.into_inner().expect("weight slot").expect("loaded")?;
        forms.push(item.form);
        loaded.push(item);
    }
    Ok((
        loaded,
        attach_mixed(gguf::pins(graph, &forms, layers), graph, offer, &claims),
    ))
}

/// As `pull`, reading only each rank's slice when `shares` says.
pub(crate) fn pull_shared(
    graph: &Graph,
    offer: &dyn Offer,
    layers: u64,
    rules: &[&[Rule]],
    shares: &dyn Fn(u32) -> Option<WeightShare>,
) -> Result<(Vec<Weight>, Pins), Box<dyn Error + Send + Sync>> {
    let (loaded, pins) = pull_raw(graph, offer, layers, rules, shares)?;
    let weights = loaded.into_iter().map(Loaded::into_weight).collect();
    Ok((weights, pins))
}

/// The forms `offer` stores. No weight bytes are read.
pub fn pins(
    graph: &Graph,
    offer: &dyn Offer,
    layers: u64,
    rules: &[&[Rule]],
) -> Result<Pins, Box<dyn Error + Send + Sync>> {
    let slices = offer.slices();
    let claims = names::resolve_offer(graph, offer, &slices, rules)?;
    let by_name: std::collections::HashMap<&str, &tessera_checkpoint::Slice> =
        slices.iter().map(|s| (s.name.as_str(), s)).collect();
    let mut forms: Vec<&'static dyn Load> = Vec::with_capacity(claims.len());
    for c in &claims {
        let slice = by_name[c.name.as_str()];
        forms.push(form(slice.stored, !c.parts.is_empty())?);
    }
    Ok(attach_mixed(
        gguf::pins(graph, &forms, layers),
        graph,
        offer,
        &claims,
    ))
}

fn attach_mixed(mut pins: Pins, graph: &Graph, offer: &dyn Offer, claims: &[names::Claim]) -> Pins {
    for (at, c) in claims.iter().enumerate() {
        if let Some(widths) = offer.mixed_widths(&c.name) {
            pins.mixed.insert(
                tessera_engine::PathSeg::dotted(&graph.weights[at].path),
                widths,
            );
        }
    }
    pins
}

/// A slice's form. A `set` joins many slices.
pub(crate) fn form(
    stored: Stored,
    set: bool,
) -> Result<&'static dyn Load, Box<dyn Error + Send + Sync>> {
    match stored {
        Stored::Form(f) if f.name() == "f32" => Ok(F32_FORM),
        // Headerless forms and nvfp4 join a set.
        Stored::Form(f) if set && f.bytes(0) != 0 && f.name() != "nvfp4" => {
            Err(format!("a set of {} matrices, each with a header", f.name()).into())
        }
        Stored::Form(f) => {
            named(f.name()).ok_or_else(|| format!("no loads for {}", f.name()).into())
        }
        _ => Ok(F32_FORM),
    }
}

/// As `each`, with each weight's place in graph order.
pub(crate) fn numbered(
    graph: &Graph,
    offer: &dyn Offer,
    rules: &[&[Rule]],
    shares: &dyn Fn(u32) -> Option<WeightShare>,
    take: &mut dyn FnMut(u32, Weight) -> Result<(), Failure>,
) -> Result<(), Failure> {
    let mut at = 0;
    each(graph, offer, rules, shares, |weight, _| {
        at += 1;
        take(at - 1, weight)
    })
}

/// Each weight in graph order, cut to `shares` where possible.
pub fn each(
    graph: &Graph,
    offer: &dyn Offer,
    rules: &[&[Rule]],
    shares: &dyn Fn(u32) -> Option<WeightShare>,
    mut take: impl FnMut(Weight, &'static dyn Load) -> Result<(), Box<dyn Error + Send + Sync>>,
) -> Result<(), Box<dyn Error + Send + Sync>> {
    let slices = offer.slices();
    let claims = names::resolve_offer(graph, offer, &slices, rules)?;
    let by_name: std::collections::HashMap<&str, &tessera_checkpoint::Slice> =
        slices.iter().map(|s| (s.name.as_str(), s)).collect();
    for (at, c) in claims.iter().enumerate() {
        let slice = by_name[c.name.as_str()];
        let item = load_claim(graph, offer, slice, c, at, shares(at as u32))?;
        let f = item.form;
        take(item.into_weight(), f)?;
    }
    Ok(())
}

/// A set's matrices, one slice each, joined in order.
fn stacked_raw(
    offer: &dyn Offer,
    stored: Stored,
    parts: &[String],
    shape: Option<Vec<usize>>,
) -> Result<RawData, Box<dyn Error + Send + Sync>> {
    match stored {
        Stored::Form(src) if src.name() == "nvfp4" => {
            let mut each = Vec::with_capacity(parts.len());
            for p in parts {
                each.push(offer.packed(p)?);
            }
            Ok(RawData::Packed(tessera_engine::block::join_nvfp4(&each)))
        }
        Stored::Form(src) if src.name() != "f32" => {
            let mut all = Vec::new();
            for p in parts {
                all.extend(offer.packed(p)?);
            }
            Ok(RawData::Packed(all))
        }
        _ => {
            let mut floats = Vec::new();
            for p in parts {
                floats.extend(offer.floats(p)?);
            }
            let shape = shape.unwrap_or_else(|| vec![floats.len()]);
            Ok(RawData::Floats(shape, floats))
        }
    }
}

/// A slice's floats, or its `rows`, in the graph's shape.
fn floats_raw(
    offer: &dyn Offer,
    slice: &tessera_checkpoint::Slice,
    rows: Option<(usize, usize)>,
    shape: Option<Vec<usize>>,
) -> Result<RawData, tessera_checkpoint::Error> {
    let mut v = offer.floats(&slice.name)?;
    if let Some((first, count)) = rows {
        let stride = slice.elements() / slice.shape[0];
        v = v[first * stride..(first + count) * stride].to_vec();
    }
    let shape = shape.unwrap_or_else(|| vec![v.len()]);
    Ok(RawData::Floats(shape, v))
}

/// The architecture and graph sizes `dir/config.json` gives.
pub(crate) fn config(
    dir: &Path,
    [slots, context]: [u64; 2],
    overrides: &Overrides,
) -> Result<(String, Config), Box<dyn Error + Send + Sync>> {
    overrides.config(dir, |k| {
        (
            k.read(&At::top(), MODEL_TYPE),
            Config::read(k, slots, context),
        )
    })
}

/// Opens `dir`'s weights through the checkpoint format registry.
pub(crate) fn offer(
    dir: &Path,
    manifest: Option<&str>,
) -> Result<Box<dyn Offer>, Box<dyn Error + Send + Sync>> {
    Ok(tessera_checkpoint::open(dir, manifest)?)
}

/// Reads a model directory: `slots` sequences of `context` rows.
pub fn load(dir: &Path, slots: u64, context: u64) -> Result<Bundle, Box<dyn Error + Send + Sync>> {
    load_named(
        dir,
        [slots, context],
        &[],
        Steps::Plain,
        &Overrides::default(),
        None,
    )
}

/// User rules go last. `manifest` picks exlr8 widths.
pub fn load_named(
    dir: &Path,
    sizes: [u64; 2],
    user: &[Rule],
    steps: Steps,
    overrides: &Overrides,
    manifest: Option<&str>,
) -> Result<Bundle, Box<dyn Error + Send + Sync>> {
    load_tapped(dir, sizes, user, steps, overrides, manifest, &[])
}

/// As `load_named`, with 1-based layer `taps` on stepping.
pub fn load_tapped(
    dir: &Path,
    sizes: [u64; 2],
    user: &[Rule],
    steps: Steps,
    overrides: &Overrides,
    manifest: Option<&str>,
    taps: &[u64],
) -> Result<Bundle, Box<dyn Error + Send + Sync>> {
    if dir.is_file() {
        if !taps.is_empty() {
            return Err("gguf checkpoints do not support step taps yet".into());
        }
        return gguf::load(dir, sizes[0], sizes[1], user, steps, overrides);
    }
    let (json, arch) = arch::read(dir, overrides)?;
    let step = arch
        .step
        .ok_or_else(|| format!("{} has no step graph yet", arch.name))?;
    let ask = arch::Ask {
        dir,
        sizes,
        user,
        steps,
        overrides,
        manifest,
        taps,
        json: &json,
    };
    let built = step(arch, &ask).map_err(|e| names::context(e, arch.name, None))?;
    let ple = match arch.ple {
        Some(ple) => ple(&ask, &built.1)?,
        None => None,
    };
    let vision = match arch.vision {
        Some(vis) => vis(&ask)?,
        None => None,
    };
    dressed(dir, built, Some(json), ple, vision, overrides)
}

/// Weights streamed one tensor at a time from an `Offer`.
struct Staged {
    graph: Graph,
    offer: Box<dyn Offer>,
    rules: Vec<Rule>,
}

impl Stream for Staged {
    fn stream(
        &self,
        shares: &dyn Fn(u32) -> Option<WeightShare>,
        take: &mut dyn FnMut(u32, Weight) -> Result<(), Failure>,
    ) -> Result<(), Failure> {
        numbered(
            &self.graph,
            self.offer.as_ref(),
            &[&self.rules],
            shares,
            take,
        )
    }
}

/// Streams `graph`'s weights from `offer` with `rules`.
pub(crate) fn streamed(
    graph: Graph,
    offer: Box<dyn Offer>,
    layers: u64,
    rules: Vec<Rule>,
) -> Result<arch::Built, Box<dyn Error + Send + Sync>> {
    let pins = pins(&graph, offer.as_ref(), layers, &[&rules])?;
    let stream = Staged {
        graph: graph.clone(),
        offer,
        rules,
    };
    Ok((graph, Weights::Streamed(Box::new(stream)), pins))
}

/// `graph`'s weights streamed from `ask`'s folder, `rules` first.
pub(crate) fn held(
    ask: &arch::Ask,
    graph: Graph,
    layers: u64,
    rules: &[Rule],
) -> Result<arch::Built, Box<dyn Error + Send + Sync>> {
    let offer = offer(ask.dir, ask.manifest)?;
    let mut combined = rules.to_vec();
    combined.extend_from_slice(ask.user);
    streamed(graph, offer, layers, combined)
}

/// Builds the weight request used by `load_module`.
pub(crate) fn module_ask<'a>(
    dir: &'a Path,
    sizes: [u64; 2],
    user: &'a [Rule],
    overrides: &'a Overrides,
    json: &'a str,
    manifest: Option<&'a str>,
) -> arch::Ask<'a> {
    arch::Ask {
        user,
        manifest,
        ..arch::Ask::plain(dir, sizes, overrides, json)
    }
}

/// A module's step graph over `dir`'s weights, if built.
pub fn load_module(
    dir: &Path,
    sizes: [u64; 2],
    user: &[Rule],
    overrides: &Overrides,
    manifest: Option<&str>,
    module: &Module,
) -> Result<Option<Bundle>, Box<dyn Error + Send + Sync>> {
    if !module.builds() || dir.is_file() {
        return Ok(None);
    }
    let json = overrides.merged("config.json", &dir.join("config.json"))?;
    let Some(graph) = module.graph(&json, sizes[0], Some(sizes[1]))? else {
        return Ok(None);
    };
    let layers = graph.dims.iter().find(|d| d.name == DimName::Layers);
    let layers = layers.map_or(0, |d| d.size.max());
    let ask = module_ask(dir, sizes, user, overrides, &json, manifest);
    let built = held(&ask, graph, layers, &[])?;
    dressed(dir, built, Some(json), None, None, overrides).map(Some)
}

/// `dir`'s whole-prompt graph, its weights and their forms.
pub fn forward(
    dir: &Path,
    sizes: [u64; 2],
    overrides: &Overrides,
) -> Result<(Graph, Weights, Pins), Failure> {
    let (json, arch) = arch::read(dir, overrides)?;
    let forward = arch
        .forward
        .ok_or_else(|| format!("{} has no forward graph yet", arch.name))?;
    forward(arch, &arch::Ask::plain(dir, sizes, overrides, &json))
}

/// The graph and weights with `dir`'s tokenizer, template, stops.
fn dressed(
    dir: &Path,
    (graph, weights, pins): arch::Built,
    config: Option<String>,
    ple: Option<PleConfig>,
    vision: Option<DecoderVision>,
    overrides: &Overrides,
) -> Result<Bundle, Box<dyn Error + Send + Sync>> {
    let tokenizer = Hf::open(&dir.join("tokenizer.json"))?;
    let tok_cfg = overrides.merged("tokenizer_config.json", &dir.join("tokenizer_config.json"))?;
    let chat = ChatConfig {
        dir: dir.to_owned(),
        text: tok_cfg,
    };
    let mut stop = match std::fs::read_to_string(dir.join("generation_config.json")) {
        Ok(text) => match serde_json::from_str::<Generation>(&text)?.eos_token_id {
            Some(Ids::One(id)) => vec![id],
            Some(Ids::Many(ids)) => ids,
            None => Vec::new(),
        },
        Err(_) => Vec::new(),
    };
    // Without `generation_config.json`, stop on the config's end token.
    if stop.is_empty()
        && let Some(id) = chat.eos_token()?.and_then(|t| tokenizer.id(&t))
    {
        stop.push(id);
    }
    Ok(Bundle {
        graph,
        weights,
        pins: Some(pins),
        tokenizer,
        chat: Some(chat),
        stop,
        config,
        ple,
        vision,
    })
}
