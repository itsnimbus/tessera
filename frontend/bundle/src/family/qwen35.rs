//! A Qwen3.5 Hugging Face directory: its text model and weights.

use crate::arch::{Arch, Ask, Built, Spot, arch, parse_keys};
use crate::family::qwen3_vl::{image_token_id_from, pixel_bounds};
use crate::names::{Rule, repo};
use crate::parts::{Cut, Part, from_offer};
use crate::{
    DecoderVision, Loaded, LoadedVision, Overrides, Stream, Weights, numbered, pins, pull_raw,
};
use std::error::Error;
use std::path::Path;
use tessera_checkpoint::{Offer, Shards, exlr8};
use tessera_engine::qwen3_vl::{VisionConfig, vision_program};
use tessera_engine::qwen35::{Config, program, stepper, stepper_host_embed};
use tessera_engine::{Graph, Linear, Pins, PleConfig, PleRowFormat, Weight};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

/// The Hugging Face class of a Qwen3.5 directory.
const CLASS: &str = "Qwen3_5ForConditionalGeneration";

const DEFAULT_IMAGE_TOKEN: u32 = 248_056;
const DEFAULT_MIN_PIXELS: usize = 65_536;
const DEFAULT_MAX_PIXELS: usize = 16_777_216;
const VISION_PATCH: &str = "model.visual.patch_embed.proj.weight";
const VISION_SIDECARS: [&str; 2] = [
    "dense/exlr8-extra-vision.safetensors",
    "exlr8-extra-vision.safetensors",
];

fn vision_offer(
    dir: &Path,
    manifest: Option<&str>,
    overrides: &Overrides,
) -> Result<Option<crate::family::VisionOffer>> {
    crate::family::vision_offer(dir, manifest, overrides, &VISION_SIDECARS, VISION_PATCH)
}

/// Checkpoint stems for host-backed token embeddings.
const EMBED_STEMS: &[&str] = &[
    "model.language_model.embed_tokens",
    "model.embed_tokens",
    "embed_tokens",
];

/// Host cache capacity in rows for token embeddings.
const EMBED_CACHE_ROWS: usize = 8192;

fn rules() -> Vec<Rule> {
    repo("qwen35").expect("the repository has Qwen3.5 rules")
}

fn direct_format(dtype: &str) -> Option<PleRowFormat> {
    match dtype {
        "BF16" => Some(PleRowFormat::Bf16),
        "F32" => Some(PleRowFormat::F32),
        _ => None,
    }
}

pub(crate) fn host_embed_named(
    dir: &Path,
    manifest: Option<&str>,
    user: &[Rule],
    stems: &[&str],
    want: Option<[usize; 2]>,
) -> Result<Option<PleConfig>> {
    if !user.is_empty() || dir.is_file() {
        return Ok(None);
    }
    let shape_ok = |s: &[usize]| s.len() == 2 && want.is_none_or(|w| s == w);
    if exlr8::is_release(dir) {
        let release = exlr8::open_manifest(dir, manifest)?;
        for stem in stems {
            let name = format!("{stem}.weight");
            if let Some(span) = release.raw_location(&name)?
                && shape_ok(&span.shape)
                && let Some(fmt) = direct_format(&span.dtype)
            {
                return Ok(Some(PleConfig::direct(
                    span.path,
                    span.offset,
                    fmt,
                    span.shape[0],
                    span.shape[1],
                    EMBED_CACHE_ROWS,
                )));
            }
        }
        return Ok(None);
    }
    let shards = Shards::open(dir)?;
    for stem in stems {
        let name = format!("{stem}.weight");
        if let Some((path, offset, _)) = shards.location(&name)
            && let Some(dtype) = shards.dtype(&name)
            && let Some(fmt) = direct_format(dtype)
            && let Some(shape) = shards.shape(&name)
            && shape_ok(shape)
        {
            return Ok(Some(PleConfig::direct(
                path.to_path_buf(),
                offset,
                fmt,
                shape[0],
                shape[1],
                EMBED_CACHE_ROWS,
            )));
        }
    }
    Ok(None)
}

pub(crate) fn host_embed_dir(
    dir: &Path,
    manifest: Option<&str>,
    user: &[Rule],
    tied: bool,
) -> Result<Option<PleConfig>> {
    if tied {
        return Ok(None);
    }
    host_embed_named(dir, manifest, user, EMBED_STEMS, None)
}

fn step(_: &Arch, ask: &Ask) -> Result<Built> {
    let mut c = config(ask.dir, ask.sizes, ask.overrides)?;
    c.stack.steps = ask.steps;
    c.stack.taps = ask.taps.to_vec();
    if vision(ask)?.is_some() {
        c.multimodal = true;
    }
    let graph = match host_embed_dir(ask.dir, ask.manifest, ask.user, c.tied)? {
        Some(_) => stepper_host_embed(&c),
        None => stepper(&c),
    };
    let (offer, rules) = (crate::offer(ask.dir, ask.manifest)?, rules());
    let pins = pins(&graph, &*offer, c.stack.layers, &[&rules])?;
    let text = Text {
        graph: graph.clone(),
        pins: pins.clone(),
        offer,
        rules,
    };
    Ok((graph, Weights::Streamed(Box::new(text)), pins))
}

fn ple(ask: &Ask, _: &Weights) -> Result<Option<PleConfig>> {
    let c = config(ask.dir, ask.sizes, ask.overrides)?;
    host_embed_dir(ask.dir, ask.manifest, ask.user, c.tied)
}

/// Describes the Qwen3.5 vision tower when present for `ask`.
pub(crate) fn vision(ask: &Ask) -> Result<Option<DecoderVision>> {
    let (min_pixels, max_pixels) = pixel_bounds(ask.dir, (DEFAULT_MIN_PIXELS, DEFAULT_MAX_PIXELS));
    let Some(vcfg) = parse_keys(ask.json, |k| VisionConfig::read(k, 1))? else {
        return Ok(None);
    };
    let Some((vision_path, _)) = vision_offer(ask.dir, ask.manifest, ask.overrides)? else {
        return Ok(None);
    };
    let factor = (vcfg.patch_size * vcfg.merge_size) as usize;
    let max_merged = (max_pixels / (factor * factor).max(1)).max(1);
    let image_token = image_token_id_from(ask.json, DEFAULT_IMAGE_TOKEN);
    Ok(Some(DecoderVision {
        kind: "qwen35",
        dir: ask.dir.to_path_buf(),
        vision_path,
        manifest: ask.manifest.map(str::to_string),
        json: ask.json.to_string(),
        pos_grid: vcfg.pos_grid() as usize,
        min_pixels,
        max_pixels,
        image_token,
        max_merged,
    }))
}

crate::vision!("qwen35", load_vision);

/// Loads Qwen3.5 vision weights on the vision worker thread.
pub(crate) fn load_vision(vis: &DecoderVision) -> Result<LoadedVision> {
    let vcfg = parse_keys(&vis.json, |k| VisionConfig::read(k, vis.max_merged as u64))?
        .ok_or("missing vision_config in config.json")?;
    let mut overrides = Overrides::default();
    if let Some(path) = &vis.vision_path {
        overrides.set_vision_path(path.clone());
    }
    let (_, offer) = vision_offer(&vis.dir, vis.manifest.as_deref(), &overrides)?
        .ok_or("missing Qwen3.5 vision weights in checkpoint")?;
    let graph = vision_program::<Linear>(&vcfg);
    let rules = repo("qwen3_vl").expect("the repository has Qwen3-VL vision rules");
    let (raw, pins) = pull_raw(&graph, offer.as_ref(), vcfg.depth, &[&rules], &|_| None)?;
    let weights = raw.into_iter().map(Loaded::into_weight).collect();
    Ok(LoadedVision {
        graph,
        weights,
        pins,
        newline: None,
    })
}

fn forward(_: &Arch, ask: &Ask) -> Result<Built> {
    let text = open(ask.dir, ask.sizes, ask.overrides)?;
    let (graph, pins) = (text.graph.clone(), text.pins.clone());
    Ok((graph, Weights::Streamed(Box::new(text)), pins))
}

fn part(_: &Arch, cut: &Cut) -> Result<Part> {
    let mut c = config(&cut.dir, cut.sized(256), cut.overrides)?;
    if parse_keys(cut.json, |k| VisionConfig::read(k, 1))?.is_some()
        && vision_offer(&cut.dir, cut.manifest, cut.overrides)?.is_some()
    {
        c.multimodal = true;
    }
    from_offer(
        stepper(&c),
        cut.dir.clone(),
        cut.manifest,
        c.stack.layers,
        rules(),
        cut.user.to_vec(),
        cut.json.to_string(),
    )
}

arch!(
    "qwen35",
    [Spot::Class(CLASS), Spot::Type("qwen3_5"), Spot::Type("qwen3_5_text")],
    rules: include_str!("../../names/qwen35.json"),
    step: step,
    forward: forward,
    part: part,
    ple: ple,
    vision: vision,
);

/// The text model's logits graph, its forms and its files.
pub struct Text {
    pub graph: Graph,
    pub pins: Pins,
    offer: Box<dyn Offer>,
    rules: Vec<Rule>,
}

impl Text {
    /// Each weight in graph order, one read at a time.
    pub fn each(&self, mut take: impl FnMut(u32, Weight) -> Result<()>) -> Result<()> {
        self.stream(&|_| None, &mut take)
    }
}

impl Stream for Text {
    fn stream(
        &self,
        shares: &dyn Fn(u32) -> Option<tessera_engine::WeightShare>,
        take: &mut dyn FnMut(u32, Weight) -> Result<()>,
    ) -> Result<()> {
        numbered(&self.graph, &*self.offer, &[&self.rules], shares, take)
    }
}

/// The text model in `dir`: `seqs` sequences of `context` rows.
pub fn open(dir: &Path, sizes: [u64; 2], overrides: &Overrides) -> Result<Text> {
    let c = config(dir, sizes, overrides)?;
    let graph = program(&c);
    let (offer, rules) = (crate::offer(dir, None)?, rules());
    let pins = pins(&graph, &*offer, c.stack.layers, &[&rules])?;
    Ok(Text {
        graph,
        pins,
        offer,
        rules,
    })
}

/// The text model `dir/config.json` describes.
pub fn config(dir: &Path, [seqs, context]: [u64; 2], overrides: &Overrides) -> Result<Config> {
    overrides.config(dir, |k| Config::read(k, seqs, context))
}
