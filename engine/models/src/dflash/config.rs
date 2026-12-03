//! Configuration parsing and dimensions for DFlash drafters.

use crate::decoder::rope_theta;
use crate::keys::{At, Keys, Offered};
use crate::shared::Stack;
use serde_json::json;
use tessera_trace::DimName::*;
use tessera_trace::hf::*;
use tessera_trace::{Dim, DimName};

pub(super) const VALID_VOCAB: DimName = DimName::named("ValidVocab");

/// Dynamic grouped causal convolution dimensions for DFlash2 layers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConvConfig {
    pub taps: u64,
    pub group_size: u64,
}

/// Bilinear candidate path selector dimensions for DFlash2 outputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SelectorConfig {
    pub rank: u64,
    pub top_k: u64,
    /// Optional SVD rank for compressed INT4 codebooks.
    pub svd_rank: Option<u64>,
}

/// Tiered Act-PCA vocab shortlist head dimensions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TieredHeadConfig {
    pub hi_dim: u64,
    pub lo_dim: u64,
}

/// Adjacent causal injection bridge dimensions for DSpine drafters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BridgeConfig {
    pub code_size: u64,
    pub rank: u64,
    pub top_k: u64,
    pub eps: f32,
}

/// Sequential low-rank Markov head dimensions for DSpark drafters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MarkovConfig {
    pub rank: u64,
    /// Acceptance confidence head, flagging whether Markov embeds concatenate.
    pub confidence: Option<bool>,
}

const DF: &str = "dflash_config";
const BRIDGE: &str = "dflash_config.selected_prefix_code_bridge";

impl ConvConfig {
    fn read(k: &mut Keys, hidden: u64) -> Option<Self> {
        let [taps, group_size] = k.group(DF, ["conv_kernel_size", "conv_group_size"])?;
        if taps == 0 || group_size == 0 || !hidden.is_multiple_of(group_size) {
            k.misfit("conv_group_size", "conv_group_size must divide hidden_size");
        }
        Some(Self { taps, group_size })
    }
}

impl SelectorConfig {
    fn read(k: &mut Keys) -> Option<Self> {
        let svd_rank = k.or(&["dflash_config.selector_svd_rank"], None);
        let [rank, top_k] = k.group(DF, ["selector_rank", "selector_top_k"])?;
        if rank == 0 || top_k == 0 {
            k.misfit("selector_top_k", "selector rank and top_k must be positive");
        }
        Some(Self {
            rank,
            top_k,
            svd_rank,
        })
    }
}

impl TieredHeadConfig {
    fn read(k: &mut Keys) -> Option<Self> {
        let [hi_dim, lo_dim] = k.group("dflash_config.tiered_head", ["hi_dim", "lo_dim"])?;
        (hi_dim > 0 && lo_dim > 0).then_some(Self { hi_dim, lo_dim })
    }
}

impl BridgeConfig {
    fn read(k: &mut Keys, eps: f32) -> Option<Self> {
        let [code_size, rank] = (k.group(BRIDGE, ["code_size", "rank"]))
            .or_else(|| k.group("dspine_config", ["transfer_rank", "message_size"]))?;
        let top_k = k.or(
            &[
                "dflash_config.selected_prefix_last_write_refine.head_topk",
                "dspine_config.top_k",
            ],
            16u64,
        );
        let eps = k.or(&[format!("{BRIDGE}.eps")], eps);
        if code_size == 0 || rank == 0 || top_k == 0 {
            k.misfit(BRIDGE, "bridge sizes must be positive");
        }
        Some(Self {
            code_size,
            rank,
            top_k,
            eps,
        })
    }
}

impl MarkovConfig {
    fn read(k: &mut Keys) -> Option<Self> {
        let rank: u64 = k.or(
            &[
                "dflash_config.markov_rank",
                "dspark_config.markov_rank",
                "markov_rank",
            ],
            0,
        );
        if rank == 0 {
            return None;
        }
        let kind = k.or::<Option<String>>(
            &[
                "dflash_config.markov_head_type",
                "dspark_config.markov_head_type",
                "markov_head_type",
            ],
            None,
        );
        if let Some(kind) = kind.as_deref()
            && !kind.eq_ignore_ascii_case("vanilla")
        {
            k.misfit(
                "markov_head_type",
                format!("unsupported markov_head_type `{kind}`"),
            );
        }
        let enable_conf: bool = k.or(
            &[
                "dflash_config.enable_confidence_head",
                "dspark_config.enable_confidence_head",
                "enable_confidence_head",
            ],
            false,
        );
        let with_markov: bool = k.or(
            &[
                "dflash_config.confidence_head_with_markov",
                "dspark_config.confidence_head_with_markov",
                "confidence_head_with_markov",
            ],
            true,
        );
        Some(Self {
            rank,
            confidence: enable_conf.then_some(with_markov),
        })
    }
}

/// Target model dimensions a drafter inherits when omitted.
#[derive(Clone, Copy, Debug)]
pub struct TargetSpec {
    pub vocab: u64,
    pub hidden: u64,
    pub layers: u64,
    pub tied: bool,
}

/// On-load quantization mode for BF16 drafter linears.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DraftQuant {
    /// Keep all BF16 weights in BF16.
    Bf16,
    /// Quantize layers and head, keep fc and selector BF16.
    #[default]
    MxFp8,
    /// Quantize all eligible 2D BF16 linears.
    MxFp8All,
}

/// DFlash drafter sizes and conditioning settings.
#[derive(Clone, Debug)]
pub struct Config {
    pub stack: Stack,
    pub kv_heads: u64,
    pub rope_theta: f32,
    pub eps: f32,
    /// The embedding table is also the output head.
    pub tied: bool,
    /// Anchor plus drafted tokens per parallel block.
    pub block_size: u64,
    pub mask_token: u32,
    pub target_hidden: u64,
    /// 0-based target layer indices whose states condition drafting.
    pub target_layers: Vec<u64>,
    /// Sliding attention window, when enabled by the checkpoint.
    pub sliding_window: Option<u64>,
    /// Whether draft queries attend causally within the block.
    pub causal: bool,
    /// Optional per-layer grouped dynamic causal convolutions (DFlash2).
    pub conv: Option<ConvConfig>,
    /// Optional candidate path selector over top-k logits (DFlash2).
    pub selector: Option<SelectorConfig>,
    /// Optional adjacent causal injection bridge (DSpine).
    pub bridge: Option<BridgeConfig>,
    /// Optional sequential Markov and confidence heads (DSpark).
    pub markov: Option<MarkovConfig>,
    /// Whether the anchor query position also predicts a draft token.
    pub sample_from_anchor: bool,
    /// Optional tiered Act-PCA vocab head (4b+2b).
    pub tiered_head: Option<TieredHeadConfig>,
    /// True when target emits pre-rotated `x_had` taps.
    pub shared_tap_gauge: bool,
    pub output_multiplier: f32,
    pub logit_softcap: Option<f32>,
    pub softcap_after_correction: bool,
    pub valid_vocab: Option<u64>,
    pub embed_norm: bool,
    /// On-load quantization mode for eligible BF16 linear weights.
    pub quant: DraftQuant,
}

/// Evenly spaced 0-based target layer indices for `draft_layers`.
pub fn default_layers(target_layers: u64, draft_layers: u64) -> Vec<u64> {
    if draft_layers == 0 || target_layers == 0 {
        return Vec::new();
    }
    if draft_layers == 1 {
        return vec![target_layers / 2];
    }
    let start = 1u64.min(target_layers - 1);
    let end = target_layers.saturating_sub(3).max(start);
    let span = (end - start) as f64;
    let denom = (draft_layers - 1) as f64;
    let mut out = Vec::with_capacity(draft_layers as usize);
    for i in 0..draft_layers {
        let pos = start + ((i as f64 * span) / denom).round() as u64;
        out.push(pos);
    }
    out
}

impl Config {
    /// Reads a DFlash `config.json` against its `target`.
    pub fn read(k: &mut Keys, target: &TargetSpec, max_seqs: u64, max_context: u64) -> Self {
        let top = At::top();
        k.fix(&top, HIDDEN_ACT.name, json!("silu"));
        k.fix(&top, ATTENTION_BIAS.name, json!(false));
        k.fix(&top, MLP_BIAS.name, json!(false));
        let vocab = k.read_or(&top, VOCAB, target.vocab);
        let hidden = k.read_or(&top, HIDDEN, target.hidden);
        let layers = k.read(&top, LAYERS);
        let heads = k.read(&top, HEADS);
        let head_dim = k.read_or(&top, HEAD_DIM, hidden.checked_div(heads).unwrap_or(0));
        let ffn = k.read(&top, FFN);
        let kv_heads = k.read(&top, KV_HEADS);
        let rope_theta = rope_theta(k);
        let eps = k.read(&top, EPS);
        let tied = k.read_or(&top, TIED, target.tied);
        if let Some(dv) = k.or::<Option<u64>>(&["draft_vocab_size"], None)
            && dv != vocab
        {
            k.misfit(
                "draft_vocab_size",
                format!("draft_vocab_size {dv} does not match vocab_size {vocab}"),
            );
        }
        let block_size = k.or(&["block_size", "dflash_config.block_size"], 16u64);
        let mask_token: u32 = k.need(&["dflash_config.mask_token_id", "mask_token_id"]);
        let total_target = k.or(&["num_target_layers"], target.layers);
        let explicit: Option<Vec<u64>> = k.or(
            &["dflash_config.target_layer_ids", "target_layer_ids"],
            None,
        );
        let target_layers = explicit.unwrap_or_else(|| default_layers(total_target, layers));
        if target_layers.is_empty() {
            k.misfit("target_layer_ids", "need at least one target layer");
        }
        let max_layer = total_target.max(target.layers);
        if target_layers.iter().any(|&l| l > max_layer) {
            k.misfit(
                "target_layer_ids",
                format!("layer id past target's {max_layer} layers"),
            );
        }
        let use_window = k.read_or(&top, USE_SLIDING_WINDOW, false);
        let sliding_window: Option<u64> = use_window
            .then(|| k.or(&top.paths(SLIDING_WINDOW.name), None))
            .flatten()
            .filter(|&w| w > 1);
        let explicit_causal = k
            .or::<Option<bool>>(&["dflash_config.causal"], None)
            .or_else(|| k.or::<Option<bool>>(&["dflash_config.draft_block_causal"], None))
            .or_else(|| k.or::<Option<bool>>(&["is_causal"], None));
        let layer_types: Option<Vec<String>> = k.or(&top.paths("layer_types"), None);
        let mut sliding_causal = false;
        if let Some(lt) = layer_types.as_deref() {
            if lt.len() != layers as usize {
                k.misfit(
                    "layer_types",
                    format!("expected {layers} layer_types entries, got {}", lt.len()),
                );
            }
            let mut has_sliding = false;
            let mut has_full = false;
            for t in lt {
                match t.as_str() {
                    "sliding_attention" => has_sliding = true,
                    "full_attention" => has_full = true,
                    other => k.misfit(
                        "layer_types",
                        format!("unsupported draft layer_type `{other}`"),
                    ),
                }
            }
            if has_sliding && has_full && explicit_causal.is_none() {
                k.misfit(
                    "layer_types",
                    "mixed sliding_attention and full_attention draft layers require explicit causal setting",
                );
            }
            sliding_causal = has_sliding && !has_full;
        }
        let conv = ConvConfig::read(k, hidden);
        let selector = SelectorConfig::read(k);
        let tiered_head = TieredHeadConfig::read(k);
        let shared_tap_gauge: bool = k.or(&["dflash_config.shared_tap_gauge"], false);
        let bridge = BridgeConfig::read(k, eps);
        let markov = MarkovConfig::read(k);
        let sample_from_anchor: bool = k.or(
            &[
                "dflash_config.sample_from_anchor",
                "dspark_config.sample_from_anchor",
                "sample_from_anchor",
            ],
            markov.is_some(),
        );
        let min_block = if sample_from_anchor { 1 } else { 2 };
        if block_size < min_block {
            k.misfit(
                "block_size",
                format!("block_size must be at least {min_block}"),
            );
        }
        if markov.is_some() && (selector.is_some() || bridge.is_some()) {
            k.misfit(
                "markov_rank",
                "markov head cannot combine with selector or bridge",
            );
        }
        if let Some(proj) = k
            .or::<Option<String>>(&["dflash_config.projector_type", "projector_type"], None)
            .as_deref()
            && proj.eq_ignore_ascii_case("domino")
        {
            k.misfit("projector_type", "domino projector is unsupported");
        }
        let causal = explicit_causal.unwrap_or(bridge.is_some() || sliding_causal);
        let output_multiplier = k.or(&["dflash_config.output_multiplier"], 1.0f32);
        let logit_softcap = k
            .or::<Option<f32>>(&["dflash_config.final_logit_softcapping"], None)
            .filter(|&v| v > 0.0);
        let softcap_after_correction = match k
            .or::<Option<String>>(&["dflash_config.selector_softcap_mode"], None)
            .as_deref()
        {
            None | Some("before_correction") => false,
            Some("after_correction") => true,
            Some(other) => {
                k.misfit("selector_softcap_mode", format!("unknown mode `{other}`"));
                false
            }
        };
        let valid_vocab = k
            .or::<Option<u64>>(&["dflash_config.valid_vocab", "valid_vocab"], None)
            .and_then(|v| {
                if v == 0 || v > vocab {
                    k.misfit(
                        "valid_vocab",
                        format!("valid_vocab {v} outside 1..={vocab}"),
                    );
                    None
                } else {
                    (v < vocab).then_some(v)
                }
            });
        let embed_norm: bool = k.or(&["dflash_config.embed_norm"], false);
        let default_quant = if markov.is_some() {
            DraftQuant::Bf16
        } else {
            DraftQuant::MxFp8
        };
        let quant = match k
            .or::<Option<String>>(&["dflash_config.quant"], None)
            .as_deref()
        {
            None => default_quant,
            Some("mxfp8") => DraftQuant::MxFp8,
            Some("bf16") => DraftQuant::Bf16,
            Some("mxfp8_all") => DraftQuant::MxFp8All,
            Some(other) => {
                k.misfit("quant", format!("unknown draft quant `{other}`"));
                default_quant
            }
        };
        let sizes = [vocab, hidden, layers, heads, head_dim, ffn];
        Self {
            stack: Stack::sized(sizes, max_seqs, max_context),
            kv_heads,
            rope_theta,
            eps,
            tied,
            block_size,
            mask_token,
            target_hidden: target.hidden,
            target_layers,
            sliding_window,
            causal,
            conv,
            selector,
            bridge,
            markov,
            sample_from_anchor,
            tiered_head,
            shared_tap_gauge,
            output_multiplier,
            logit_softcap,
            softcap_after_correction,
            valid_vocab,
            embed_norm,
            quant,
        }
    }

    /// A small layout for tests against `target`.
    pub fn toy(
        target: &TargetSpec,
        block_size: u64,
        mask_token: u32,
        max_seqs: u64,
        max_context: u64,
    ) -> Self {
        let target_layers: Vec<u64> = (0..target.layers).collect();
        let root = json!({
            (LAYERS.name): 1,
            (HEADS.name): 4,
            (HEAD_DIM.name): 8,
            (FFN.name): 32,
            (KV_HEADS.name): 2,
            (ROPE_THETA.name): 1e4,
            (EPS.name): 1e-6,
            "block_size": block_size,
            "mask_token_id": mask_token,
            "target_layer_ids": target_layers,
        });
        let offers = [Offered::value("toy", root)];
        let mut k = Keys::new(&offers);
        let c = Self::read(&mut k, target, max_seqs, max_context);
        k.finish().expect("toy dflash config");
        c
    }

    /// Draft tokens predicted per block.
    pub fn draft_len(&self) -> u64 {
        if self.sample_from_anchor {
            self.block_size
        } else {
            self.block_size - 1
        }
    }

    /// 1-based layer positions for `Stack::taps` (offset +1000 for gauge taps).
    pub fn tap_layers(&self) -> Vec<u64> {
        let base = if self.shared_tap_gauge { 1001 } else { 1 };
        self.target_layers.iter().map(|&l| l + base).collect()
    }

    /// Concatenated target tap width fed to `fc`.
    pub fn tap_width(&self) -> u64 {
        self.target_hidden * self.target_layers.len() as u64
    }

    pub fn dims(&self) -> Vec<Dim> {
        let mut dims = self
            .stack
            .dims(&[(KvHeads, self.kv_heads), (Embedding, self.tap_width())]);
        let rows = self
            .stack
            .max_context
            .max(self.stack.max_seqs * self.block_size);
        dims.extend([
            Dim::bounded(Rows, rows),
            Dim::bounded(Picks, self.stack.max_seqs),
        ]);
        if let Some(vv) = self.valid_vocab {
            dims.push(Dim::fixed(VALID_VOCAB, vv));
        }
        dims
    }
}
