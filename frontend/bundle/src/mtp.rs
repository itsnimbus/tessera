//! Native MTP bundle: tapped target plus MTP layer.

use crate::arch::{push_rules, spot};
use crate::family::mla::{self, attn_rules, moe_rules};
use crate::family::{qwen4_exp, qwen35};
use crate::names::Rule;
use crate::repack::{self, Repack, Streamed};
use crate::{Bundle, Overrides, Weights, load_tapped, offer};
use std::collections::HashSet;
use std::error::Error;
use std::path::Path;
use std::sync::Arc;
use tessera_checkpoint::{Error as CkptError, Offer, Slice};
use tessera_engine::Filed;
use tessera_engine::mla::{Moe, RotatedMoe};
use tessera_engine::{Graph, PathSeg, Pins, Steps, mtp_model};
use tessera_engine::{qwen4_exp as qwen4_model, qwen35 as qwen35_model};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

/// MTP weight forms, quantizing eligible float head to INT4/MXFP8.
pub(crate) fn mtp_pins(graph: &Graph, offer: &dyn Offer, rules: &[&[Rule]]) -> Result<Pins> {
    let head = [Repack::int4_g32(), Repack::mxfp8()];
    repack::pins(graph, offer, 1, rules, |path, dims| {
        matches!(path, [PathSeg::Field(f)] if f == "head")
            .then(|| Repack::first_fit(&head, dims))
            .flatten()
    })
}

/// Loaded target bundle paired with its native MTP drafter.
pub struct Mtp {
    pub target: Bundle,
    pub graph: Graph,
    pub weights: Weights,
    pub pins: Pins,
    pub layer: u64,
}

/// Weight-name rules for headless MLA MTP layer `layer`.
fn headless_rules(layer: u64, indexed: bool, rotated: bool, has_embed: bool) -> Vec<Rule> {
    let at = format!("model.layers.{layer}");
    let mut out = Vec::new();
    push_rules(
        &mut out,
        "",
        &at,
        "enorm hnorm eh_proj norm=shared_head.norm",
    );
    if has_embed {
        out.push(("embed".into(), "model.embed_tokens".into()));
    }
    attn_rules(
        layer,
        "attn",
        "mlp_norm",
        indexed.then_some("indexers.0"),
        &mut out,
    );
    moe_rules(layer, "moe", rotated, &mut out);
    out
}

/// Weight-name rules for MLA MTP layer `layer`.
pub fn rules(layer: u64, indexed: bool, rotated: bool) -> Vec<Rule> {
    let mut out = headless_rules(layer, indexed, rotated, true);
    out.push(("head".into(), "lm_head".into()));
    out
}

/// Weight-name rules for Qwen3.5 native MTP layer (`mtp.*`).
fn qwen35_rules(has_embed: bool, slices: &[Slice]) -> Vec<Rule> {
    let mut out = Vec::new();
    push_rules(
        &mut out,
        "",
        "mtp",
        "enorm=pre_fc_norm_embedding hnorm=pre_fc_norm_hidden fc norm",
    );
    push_rules(
        &mut out,
        "common",
        "mtp.layers.0",
        "ln1=input_layernorm ln2=post_attention_layernorm",
    );
    push_rules(
        &mut out,
        "common.mlp",
        "mtp.layers.0.mlp",
        "gate=gate_proj up=up_proj down=down_proj",
    );
    push_rules(
        &mut out,
        "attn",
        "mtp.layers.0.self_attn",
        "q=q_proj k=k_proj v=v_proj q_norm k_norm o=o_proj",
    );
    if has_embed {
        out.push((
            "embed".into(),
            format!("{}.embed_tokens", qwen4_exp::prefix_of(slices)),
        ));
    }
    out
}

fn missing_mtp(label: &str, dir: &Path, weight: &str) -> Box<dyn Error + Send + Sync> {
    format!(
        "{label} (in {}): missing {weight}\n\
         hint: checkpoint has no MTP weights. Drop --mtp to serve the target model alone.",
        dir.display()
    )
    .into()
}

struct LoadArgs<'a> {
    dir: &'a Path,
    shape: [u64; 2],
    steps: Steps,
    user: &'a [Rule],
    overrides: &'a Overrides,
    manifest: Option<&'a str>,
}

impl LoadArgs<'_> {
    fn finish(
        &self,
        (tap, layer): (u64, u64),
        (graph, offer, rules, pins): (Graph, Box<dyn Offer>, Vec<Rule>, Pins),
    ) -> Result<Mtp> {
        let a = self;
        let target = load_tapped(
            a.dir,
            a.shape,
            a.user,
            a.steps,
            a.overrides,
            a.manifest,
            &[tap],
        )
        .map_err(|e| crate::names::context(e, "target", None))?;
        let s = Streamed {
            graph: graph.clone(),
            offer,
            rules,
            pins: pins.clone(),
        };
        Ok(Mtp {
            target,
            graph,
            weights: Weights::Streamed(Box::new(s)),
            pins,
            layer,
        })
    }
}

/// Loads a tapped target and its MTP layer.
pub fn load(
    dir: &Path,
    (shape, steps): ([u64; 2], Steps),
    user: &[Rule],
    overrides: &Overrides,
    manifest: Option<&str>,
) -> Result<Mtp> {
    let args = LoadArgs {
        dir,
        shape,
        steps,
        user,
        overrides,
        manifest,
    };
    let json = overrides.merged("config.json", &dir.join("config.json"))?;
    match spot(&json).map(|a| a.name) {
        Ok("qwen35") => return load_qwen35(&args),
        Ok("qwen4_exp") => return load_qwen4(&args, &json),
        _ => {}
    }
    let cfg = mla::config(&json, shape[0], shape[1])
        .map_err(|e| format!("--mtp requires an MLA, Qwen3.5, or Qwen4 checkpoint: {e}"))?;
    let layer = cfg.stack.layers;
    let off = offer(dir, manifest)?;
    let slices = off.slices();
    let eh = format!("model.layers.{layer}.eh_proj.weight");
    let label = format!("MTP layer {layer}");
    if !slices.iter().any(|s| s.name == eh) {
        return Err(missing_mtp(&label, dir, &eh));
    }
    let idx_pre = format!("model.layers.{layer}.self_attn.indexer.");
    let indexed = cfg.index.is_some() && slices.iter().any(|s| s.name.starts_with(&idx_pre));
    let signs = format!("model.layers.{layer}.mlp.experts.signs_in");
    let rotated = slices.iter().any(|s| s.name == signs);
    let host_emb =
        !overrides.uses_device_embed() && mla::host_embed(dir, manifest, user, &cfg)?.is_some();
    let mc = mtp_model::config(&cfg, indexed);
    let g = match (rotated, host_emb) {
        (true, true) => mtp_model::headless_host_embed::<RotatedMoe>(&mc),
        (true, false) => mtp_model::headless_stepper::<RotatedMoe>(&mc),
        (false, true) => mtp_model::headless_host_embed::<Moe>(&mc),
        (false, false) => mtp_model::headless_stepper::<Moe>(&mc),
    };
    let mut rules = headless_rules(layer, indexed, rotated, !host_emb);
    rules.extend_from_slice(user);
    let hint = format!(
        "checkpoint lacks complete MTP layer {layer} weights. Drop --mtp to serve the target model alone."
    );
    let pins = mtp_pins(&g, off.as_ref(), &[&rules])
        .map_err(|e| crate::names::context(e, &label, Some(&hint)))?;
    args.finish((mtp_model::tap_layer(&cfg), layer), (g, off, rules, pins))
}

fn load_qwen35(args: &LoadArgs<'_>) -> Result<Mtp> {
    let cfg = qwen35::config(args.dir, args.shape, args.overrides)?;
    let layer = cfg.stack.layers;
    let off = offer(args.dir, args.manifest)?;
    let slices = off.slices();
    if !slices.iter().any(|s| s.name == "mtp.fc.weight") {
        return Err("checkpoint lacks Qwen3.5 MTP layer (missing mtp.fc.weight)".into());
    }
    let host_emb = !args.overrides.uses_device_embed()
        && qwen35::host_embed_dir(args.dir, args.manifest, args.user, cfg.tied)?.is_some();
    let mc = qwen35_model::mtp_config(&cfg);
    let g = match host_emb {
        true => qwen35_model::mtp_stepper_host_embed(&mc),
        false => qwen35_model::mtp_stepper(&mc),
    };
    let mut rules = qwen35_rules(!host_emb, &slices);
    rules.extend_from_slice(args.user);
    let quant = [Repack::int4_g32(), Repack::mxfp8()];
    let pins = repack::pins(&g, off.as_ref(), 1, &[&rules], |path, dims| {
        (!matches!(path, [PathSeg::Field(f)] if f == "embed"))
            .then(|| Repack::first_fit(&quant, dims))
            .flatten()
    })?;
    args.finish(
        (qwen35_model::mtp_tap_layer(&cfg), layer),
        (g, off, rules, pins),
    )
}

pub(crate) fn qwen4_mtp_pins(graph: &Graph, offer: &dyn Offer, rules: &[&[Rule]]) -> Result<Pins> {
    let quant = [Repack::mxfp8_body()];
    repack::pins(graph, offer, 1, rules, |path, dims| {
        let keep = matches!(path, [PathSeg::Field(f)] if f == "embed")
            || matches!(path.last(), Some(PathSeg::Field(f)) if f == "router");
        (!keep).then(|| Repack::first_fit(&quant, dims)).flatten()
    })
}

/// Overlays a Quant-wrapped standalone MTP safetensors file (which splits fused
/// 3D gate_up_proj and aliases bare 3D down_proj) over a base Offer.
struct MtpOverlay {
    mtp: Box<dyn Offer>,
    mtp_names: HashSet<String>,
    base: Box<dyn Offer>,
}

impl MtpOverlay {
    fn pick(&self, name: &str) -> &dyn Offer {
        if self.mtp_names.contains(name) {
            self.mtp.as_ref()
        } else {
            self.base.as_ref()
        }
    }
}

impl Offer for MtpOverlay {
    fn slices(&self) -> Vec<Slice> {
        let mut out = self.mtp.slices();
        for s in self.base.slices() {
            if self.mtp_names.contains(&s.name) {
                continue;
            }
            if s.name.starts_with("mtp.")
                && (s.name.ends_with(".gate_up_proj") || s.name.ends_with(".gate_up_proj.weight"))
            {
                continue;
            }
            out.push(s);
        }
        out
    }

    fn mixed_widths(&self, name: &str) -> Option<Vec<u32>> {
        self.pick(name).mixed_widths(name)
    }

    fn floats(&self, name: &str) -> std::result::Result<Vec<f32>, CkptError> {
        self.pick(name).floats(name)
    }

    fn packed(&self, name: &str) -> std::result::Result<Vec<u8>, CkptError> {
        self.pick(name).packed(name)
    }

    fn i64s(&self, name: &str) -> std::result::Result<Vec<i64>, CkptError> {
        self.pick(name).i64s(name)
    }

    fn filed(&self, name: &str) -> Option<Arc<dyn Filed>> {
        self.pick(name).filed(name)
    }

    fn packed_rows(
        &self,
        name: &str,
        rows: (usize, usize),
    ) -> std::result::Result<Vec<u8>, CkptError> {
        self.pick(name).packed_rows(name, rows)
    }

    fn packed_share(
        &self,
        name: &str,
        rows: (usize, usize),
    ) -> std::result::Result<Vec<u8>, CkptError> {
        self.pick(name).packed_share(name, rows)
    }

    fn packed_axis(
        &self,
        name: &str,
        axis: u32,
        range: (usize, usize),
    ) -> std::result::Result<Vec<u8>, CkptError> {
        self.pick(name).packed_axis(name, axis, range)
    }

    fn packed_axes(
        &self,
        name: &str,
        axis0: (usize, usize),
        inner: (u32, usize, usize),
    ) -> std::result::Result<Vec<u8>, CkptError> {
        self.pick(name).packed_axes(name, axis0, inner)
    }

    fn origin(&self) -> Option<String> {
        self.base.origin()
    }

    fn notes(&self) -> Vec<String> {
        let mut out = self.base.notes();
        out.extend(self.mtp.notes());
        out
    }
}

/// Opens MTP weights, wrapping standalone exlr8-mtp.safetensors through Quant
/// when base exposes unsplit fused mtp.*.gate_up_proj or bare 3D expert tensors.
pub(crate) fn mtp_offer(dir: &Path, manifest: Option<&str>) -> Result<Box<dyn Offer>> {
    let base = offer(dir, manifest)?;
    let needs_quant_split = base.slices().iter().any(|s| {
        s.name.starts_with("mtp.")
            && (s.name.ends_with(".gate_up_proj")
                || s.name.ends_with(".gate_up_proj.weight")
                || (s.shape.len() == 3
                    && !s.name.ends_with(".weight")
                    && s.name.ends_with("_proj")))
    });
    if !needs_quant_split {
        return Ok(base);
    }
    let mtp_path = ["dense/exlr8-mtp.safetensors", "exlr8-mtp.safetensors"]
        .into_iter()
        .map(|rel| dir.join(rel))
        .find(|p| p.is_file());
    let Some(mtp_path) = mtp_path else {
        return Ok(base);
    };
    let mtp = tessera_checkpoint::open(&mtp_path, None)?;
    let mtp_names = mtp.slices().into_iter().map(|s| s.name).collect();
    Ok(Box::new(MtpOverlay {
        mtp,
        mtp_names,
        base,
    }))
}

fn load_qwen4(args: &LoadArgs<'_>, json: &str) -> Result<Mtp> {
    let cfg = qwen4_exp::parse_config(json, args.shape)?;
    let layer = cfg.stack.layers;
    let off = mtp_offer(args.dir, args.manifest)?;
    let slices = off.slices();
    let has = |n: &str| slices.iter().any(|s| s.name == n);
    if !has("mtp.fc_hidden.weight") {
        return Err(missing_mtp("Qwen4 MTP", args.dir, "mtp.fc_hidden.weight"));
    }
    let rot = has("mtp.layers.0.mlp.experts.signs_in");
    let plural = slices
        .iter()
        .any(|s| s.name.starts_with("mtp.layers.0.mlp.shared_experts."));
    let mc = qwen4_model::mtp_config(&cfg);
    let g = match (cfg.is_dense(), rot) {
        (true, _) => qwen4_model::mtp_stepper::<qwen4_model::DenseMlp>(&mc),
        (false, true) => qwen4_model::mtp_stepper::<qwen4_model::RotatedMoe>(&mc),
        (false, false) => qwen4_model::mtp_stepper::<qwen4_model::Moe>(&mc),
    };
    let mut rules = qwen4_exp::mtp_rules(&mc, rot, qwen4_exp::prefix_of(&slices), plural);
    rules.extend_from_slice(args.user);
    let pins = qwen4_mtp_pins(&g, off.as_ref(), &[&rules])
        .map_err(|e| crate::names::context(e, "Qwen4 MTP", None))?;
    args.finish(
        (qwen4_model::mtp_tap_layer(&cfg), layer),
        (g, off, rules, pins),
    )
}
