//! Kimi-K3.1-Pro (`kimi_k31` / `kimi_linear`) config and weight rules.

use crate::arch::{Arch, Ask, Built, Spot, arch, streamed};
use crate::names::Rule;
use crate::parts::{Cut, Part, from_opened};
use serde::Deserialize;
use std::collections::HashSet;
use std::error::Error;
use std::path::Path;
use std::sync::Arc;
use tessera_checkpoint::{Offer, Slice, Stored};
use tessera_engine::kimi_k31::{Config, Index, Mixing, Moe, RotatedMoe, program, stepper};
use tessera_engine::{Filed, Stack};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;
type Read<T> = std::result::Result<T, tessera_checkpoint::Error>;

const VLM: &str = "language_model.model";
const PLAIN: &str = "model";

/// Picks `language_model.model` for multimodal checkpoints, else `model`.
pub(crate) fn prefix_of(slices: &[Slice]) -> &'static str {
    if slices
        .iter()
        .any(|s| s.name.starts_with("language_model.model."))
    {
        VLM
    } else {
        PLAIN
    }
}

/// Layers whose shared experts live under `mlp.shared_experts` (EXLR8 layout).
pub(crate) fn mlp_shared_layers(slices: &[Slice], lm: &str) -> HashSet<usize> {
    let prefix = format!("{lm}.layers.");
    slices
        .iter()
        .filter_map(|s| {
            let rest = s.name.strip_prefix(&prefix)?;
            let (layer, tail) = rest.split_once('.')?;
            tail.starts_with("mlp.shared_experts.")
                .then(|| layer.parse().ok())?
        })
        .collect()
}

fn is_padded_a_log(s: &Slice, heads: usize) -> bool {
    s.name.ends_with(".self_attn.A_log") && s.shape.len() == 1 && s.shape[0] > heads
}

/// Normalizes padded KDA `A_log` vectors (`[128]` -> `[heads]`).
pub(crate) struct KimiOffer {
    inner: Box<dyn Offer>,
    heads: usize,
    padded: HashSet<String>,
}

impl KimiOffer {
    pub(crate) fn new(inner: Box<dyn Offer>, heads: usize) -> Self {
        let padded = inner
            .slices()
            .into_iter()
            .filter(|s| is_padded_a_log(s, heads))
            .map(|s| s.name)
            .collect();
        Self {
            inner,
            heads,
            padded,
        }
    }
    fn trim_packed(&self, name: &str) -> Read<Vec<u8>> {
        let slice = self.inner.slices().into_iter().find(|s| s.name == name);
        let bytes = self.inner.packed(name)?;
        let elem = match slice.map(|s| s.stored) {
            Some(Stored::Form(f)) if f.name() == "f32" => 4,
            Some(Stored::Form(f)) if matches!(f.name(), "bf16" | "f16") => 2,
            _ => {
                return Err(tessera_checkpoint::Error::DType(format!(
                    "{name}: cannot trim packed padded A_log"
                )));
            }
        };
        let need = self.heads * elem;
        Ok(bytes[..need.min(bytes.len())].to_vec())
    }
}

impl Offer for KimiOffer {
    fn slices(&self) -> Vec<Slice> {
        self.inner
            .slices()
            .into_iter()
            .map(|mut s| {
                if is_padded_a_log(&s, self.heads) {
                    s.shape = vec![self.heads];
                }
                s
            })
            .collect()
    }

    fn mixed_widths(&self, name: &str) -> Option<Vec<u32>> {
        self.inner.mixed_widths(name)
    }

    fn origin(&self) -> Option<String> {
        self.inner.origin()
    }

    fn notes(&self) -> Vec<String> {
        self.inner.notes()
    }

    fn floats(&self, name: &str) -> Read<Vec<f32>> {
        let mut v = self.inner.floats(name)?;
        if self.padded.contains(name) && v.len() > self.heads {
            v.truncate(self.heads);
        }
        Ok(v)
    }

    fn packed(&self, name: &str) -> Read<Vec<u8>> {
        match self.padded.contains(name) {
            true => self.trim_packed(name),
            false => self.inner.packed(name),
        }
    }

    fn filed(&self, name: &str) -> Option<Arc<dyn Filed>> {
        (!self.padded.contains(name))
            .then(|| self.inner.filed(name))
            .flatten()
    }

    fn i64s(&self, name: &str) -> Read<Vec<i64>> {
        self.inner.i64s(name)
    }

    fn packed_rows(&self, name: &str, rows: (usize, usize)) -> Read<Vec<u8>> {
        self.inner.packed_rows(name, rows)
    }

    fn packed_share(&self, name: &str, rows: (usize, usize)) -> Read<Vec<u8>> {
        self.inner.packed_share(name, rows)
    }

    fn packed_axis(&self, name: &str, axis: u32, range: (usize, usize)) -> Read<Vec<u8>> {
        self.inner.packed_axis(name, axis, range)
    }

    fn packed_axes(
        &self,
        name: &str,
        axis0: (usize, usize),
        inner: (u32, usize, usize),
    ) -> Read<Vec<u8>> {
        self.inner.packed_axes(name, axis0, inner)
    }
}

fn open_kimi(dir: &Path, manifest: Option<&str>, heads: usize) -> Result<Box<dyn Offer>> {
    Ok(Box::new(KimiOffer::new(
        crate::offer(dir, manifest)?,
        heads,
    )))
}

fn build(ask: &Ask, is_step: bool) -> Result<Built> {
    let cfg = parse_config(ask.json, ask.sizes)?;
    let offer = open_kimi(ask.dir, ask.manifest, cfg.stack.heads as usize)?;
    let slices = offer.slices();
    let prefix = prefix_of(&slices);
    let mlp_shared = mlp_shared_layers(&slices, prefix);
    let make = |c: &Config, rotated: bool| rules_with(c, rotated, prefix, &mlp_shared);
    let traces = [
        program::<Moe>,
        stepper::<Moe>,
        program::<RotatedMoe>,
        stepper::<RotatedMoe>,
    ];
    streamed(offer, ask, is_step, cfg, |c| &mut c.stack, make, traces)
}

fn part(_: &Arch, cut: &Cut) -> Result<Part> {
    let cfg = parse_config(cut.json, cut.sized(256))?;
    let layers = cfg.stack.layers;
    let heads = cfg.stack.heads as usize;
    let probe = open_kimi(&cut.dir, cut.manifest, heads)?;
    let slices = probe.slices();
    let prefix = prefix_of(&slices);
    let mlp_shared = mlp_shared_layers(&slices, prefix);
    let make = move |c: &Config, rotated: bool| rules_with(c, rotated, prefix, &mlp_shared);
    from_opened(
        cut,
        cfg,
        layers,
        make,
        [stepper::<Moe>, stepper::<RotatedMoe>],
        move |dir, manifest| open_kimi(dir, manifest, heads),
    )
}

arch!(
    "kimi_k31",
    [
        Spot::Type("kimi_k31"),
        Spot::Type("kimi_linear"),
        Spot::Class("KimiK31ForConditionalGeneration"),
        Spot::Class("KimiLinearForCausalLM"),
    ],
    step: |_, ask| build(ask, true),
    forward: |_, ask| build(ask, false),
    part: part,
);

#[derive(Deserialize)]
struct HfRoot {
    text_config: Option<HfText>,
    #[serde(flatten)]
    flat: Option<HfText>,
}

#[derive(Deserialize)]
struct HfDsa {
    index_num_heads: u64,
    index_head_dim: u64,
    index_topk: u64,
}

#[derive(Deserialize)]
struct HfLinear {
    #[serde(default)]
    full_attn_layers: Vec<u64>,
    #[serde(default = "default_window")]
    short_conv_kernel_size: u64,
    #[serde(default = "default_gate_lower")]
    gate_lower_bound: f32,
}

fn default_window() -> u64 {
    4
}
fn default_gate_lower() -> f32 {
    -5.0
}
fn default_one_u64() -> u64 {
    1
}
fn default_one_f32() -> f32 {
    1.0
}
fn default_eps() -> f32 {
    1e-5
}
fn default_situ_beta() -> f32 {
    4.0
}
fn default_situ_linear_beta() -> f32 {
    25.0
}

#[derive(Deserialize)]
struct HfText {
    vocab_size: u64,
    hidden_size: u64,
    num_hidden_layers: u64,
    num_attention_heads: u64,
    v_head_dim: u64,
    intermediate_size: u64,
    moe_intermediate_size: u64,
    #[serde(default = "default_one_u64")]
    first_k_dense_replace: u64,
    #[serde(default = "default_one_u64")]
    num_shared_experts: u64,
    routed_expert_hidden_size: u64,
    num_experts: u64,
    num_experts_per_token: u64,
    #[serde(default = "default_one_f32")]
    routed_scaling_factor: f32,
    q_lora_rank: u64,
    kv_lora_rank: u64,
    qk_nope_head_dim: u64,
    qk_rope_head_dim: u64,
    dsa_config: Option<HfDsa>,
    linear_attn_config: HfLinear,
    #[serde(default)]
    attn_res_block_size: u64,
    #[serde(default = "default_situ_beta")]
    activation_situ_beta: f32,
    #[serde(default = "default_situ_linear_beta")]
    activation_situ_linear_beta: f32,
    #[serde(default = "default_eps")]
    rms_norm_eps: f32,
}

/// Parses a Kimi-K3.1-Pro `config.json` (VLM or text-only).
pub(crate) fn parse_config(json: &str, [seqs, context]: [u64; 2]) -> Result<Config> {
    let root: HfRoot = serde_json::from_str(json)?;
    let h = root
        .text_config
        .or(root.flat)
        .ok_or("missing Kimi-K3.1-Pro text_config")?;
    let sizes = [
        h.vocab_size,
        h.hidden_size,
        h.num_hidden_layers,
        h.num_attention_heads,
        h.v_head_dim,
        h.moe_intermediate_size,
    ];
    let full: HashSet<u64> = h.linear_attn_config.full_attn_layers.into_iter().collect();
    let layers = (0..h.num_hidden_layers)
        .map(|l| {
            // `full_attn_layers` uses 1-based layer indices.
            if full.contains(&(l + 1)) {
                Mixing::Mla
            } else {
                Mixing::Kda
            }
        })
        .collect();
    let index = h.dsa_config.map(|d| Index {
        heads: d.index_num_heads,
        dim: d.index_head_dim,
        keep: d.index_topk,
    });
    Ok(Config {
        stack: Stack::sized(sizes, seqs, context),
        dense_layers: h.first_k_dense_replace,
        dense_ffn: h.intermediate_size,
        shared_ffn: h.num_shared_experts * h.moe_intermediate_size,
        routed_hidden: h.routed_expert_hidden_size,
        experts: h.num_experts,
        top_k: h.num_experts_per_token,
        route_scale: h.routed_scaling_factor,
        q_latent: h.q_lora_rank,
        latent: h.kv_lora_rank,
        nope: h.qk_nope_head_dim,
        rope: h.qk_rope_head_dim,
        index,
        conv_window: h.linear_attn_config.short_conv_kernel_size,
        gate_lower_bound: h.linear_attn_config.gate_lower_bound,
        attn_res_block: h.attn_res_block_size,
        situ_beta: h.activation_situ_beta,
        situ_linear_beta: h.activation_situ_linear_beta,
        layers,
        eps: h.rms_norm_eps,
    })
}

const KDA: [(&str, &str); 14] = [
    ("q", "q_proj"),
    ("k", "k_proj"),
    ("v", "v_proj"),
    ("conv_q", "q_conv1d"),
    ("conv_k", "k_conv1d"),
    ("conv_v", "v_conv1d"),
    ("f_a", "f_a_proj"),
    ("f_b", "f_b_proj"),
    ("dt_bias", "dt_bias"),
    ("a_log", "A_log"),
    ("b", "b_proj"),
    ("g", "g_proj"),
    ("o_norm", "o_norm"),
    ("o", "o_proj"),
];

const MLA: [(&str, &str); 8] = [
    ("q_a", "q_a_proj"),
    ("q_norm", "q_a_layernorm"),
    ("q_b", "q_b_proj"),
    ("kv_a", "kv_a_proj_with_mqa"),
    ("kv_norm", "kv_a_layernorm"),
    ("kv_b", "kv_b_proj"),
    ("g", "g_proj"),
    ("o", "o_proj"),
];

const INDEXER: [(&str, &str); 5] = [
    ("wq", "wq_b"),
    ("wk", "wk"),
    ("k_norm", "k_norm"),
    ("k_bias", "k_norm.bias"),
    ("weights", "weights_proj"),
];

const MLP: [(&str, &str); 3] = [
    ("gate", "gate_proj"),
    ("up", "up_proj"),
    ("down", "down_proj"),
];

/// Maps Kimi-K3.1-Pro weights under `lm` and per-layer shared roots.
pub(crate) fn rules_with(
    c: &Config,
    rotated: bool,
    lm: &str,
    mlp_shared: &HashSet<usize>,
) -> Vec<Rule> {
    let mut r = Vec::new();
    let head = if lm == VLM {
        "language_model.lm_head"
    } else {
        "lm_head"
    };
    r.push(("embed".into(), format!("{lm}.embed_tokens")));
    r.push(("norm".into(), format!("{lm}.norm")));
    r.push(("head".into(), head.into()));
    if c.attn_res_block > 0 {
        r.push(("out_res.norm".into(), format!("{lm}.output_attn_res_norm")));
        r.push(("out_res.proj".into(), format!("{lm}.output_attn_res_proj")));
    }
    for (l, kind) in c.layers.iter().enumerate() {
        let p = format!("layers.{l}");
        let at = format!("{lm}.layers.{l}");
        if c.attn_res_block > 0 {
            r.push((
                format!("{p}.attn_res.norm"),
                format!("{at}.self_attention_res_norm"),
            ));
            r.push((
                format!("{p}.attn_res.proj"),
                format!("{at}.self_attention_res_proj"),
            ));
            r.push((format!("{p}.mlp_res.norm"), format!("{at}.mlp_res_norm")));
            r.push((format!("{p}.mlp_res.proj"), format!("{at}.mlp_res_proj")));
        }
        r.push((format!("{p}.attn_norm"), format!("{at}.input_layernorm")));
        r.push((
            format!("{p}.mlp_norm"),
            format!("{at}.post_attention_layernorm"),
        ));
        match kind {
            Mixing::Kda => {
                for (f, s) in KDA {
                    r.push((format!("{p}.kda.{f}"), format!("{at}.self_attn.{s}")));
                }
            }
            Mixing::Mla => {
                for (f, s) in MLA {
                    r.push((format!("{p}.mla.{f}"), format!("{at}.self_attn.{s}")));
                }
                if c.index.is_some() {
                    for (f, s) in INDEXER {
                        r.push((
                            format!("{p}.indexer.{f}"),
                            format!("{at}.self_attn.indexer.{s}"),
                        ));
                    }
                }
            }
        }
        if (l as u64) < c.dense_layers {
            for (f, s) in MLP {
                r.push((format!("{p}.dense.{f}"), format!("{at}.mlp.{s}")));
            }
            continue;
        }
        r.push((
            format!("{p}.moe.router"),
            format!("{at}.block_sparse_moe.gate"),
        ));
        r.push((
            format!("{p}.moe.router_bias"),
            format!("{at}.block_sparse_moe.gate.e_score_correction_bias"),
        ));
        r.push((
            format!("{p}.moe.down_proj"),
            format!("{at}.block_sparse_moe.routed_expert_down_proj"),
        ));
        r.push((
            format!("{p}.moe.routed_norm"),
            format!("{at}.block_sparse_moe.routed_expert_norm"),
        ));
        r.push((
            format!("{p}.moe.up_proj"),
            format!("{at}.block_sparse_moe.routed_expert_up_proj"),
        ));
        let shared_root = if mlp_shared.contains(&l) {
            "mlp"
        } else {
            "block_sparse_moe"
        };
        for (f, s) in MLP {
            r.push((
                format!("{p}.moe.shared.{f}"),
                format!("{at}.{shared_root}.shared_experts.{s}"),
            ));
        }
        if !rotated {
            for (f, w) in [("gate", "w1"), ("up", "w3"), ("down", "w2")] {
                r.push((
                    format!("{p}.moe.{f}"),
                    format!("{at}.block_sparse_moe.experts.{{}}.{w}"),
                ));
            }
        } else {
            for side in ["signs_in", "signs_out"] {
                r.push((
                    format!("{p}.moe.{side}"),
                    format!("{at}.mlp.experts.{side}"),
                ));
            }
            for f in ["gate", "up", "down"] {
                r.push((format!("{p}.moe.{f}"), format!("{at}.mlp.experts.{f}")));
                for end in ["su", "sv"] {
                    r.push((
                        format!("{p}.moe.{f}_{end}"),
                        format!("{at}.mlp.experts.{f}.{end}"),
                    ));
                }
            }
        }
    }
    r
}
