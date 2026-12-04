//! Qwen4 configuration parsing and model presets.

use crate::qwen35::{
    KEY_DIM, KEY_HEADS, Mixing, Recurrent, VALUE_DIM, VALUE_HEADS, WINDOW, mrope_params, rope_or,
    rotary,
};
use serde_json::{Value, json};
use tessera_models_core::keys::{At, Keys};
use tessera_models_core::shared::{NOPE, ROPE, Stack, Steps};
use tessera_trace::DimName::*;
use tessera_trace::hf::*;
use tessera_trace::{Act, Dim, DimName};

pub(super) const GDN_HIST: DimName = DimName::named("GdnHist");
pub(super) const HC: DimName = DimName::named("Hc");
pub(super) const HC_RANK: DimName = DimName::named("HcRank");
pub(super) const SHARED_FFN: DimName = DimName::named("SharedFfn");
pub(super) const PLE_LAYERS: DimName = DimName::named("PleLayers");
pub(super) const PLE_DIM: DimName = DimName::named("PleDim");
pub(super) const PLE_WINDOW: DimName = DimName::named("PleWindow");
pub(super) const PLE_HIST: DimName = DimName::named("PleHist");
pub(super) const INDEX_HEADS: DimName = DimName::named("IndexHeads");
pub(super) const INDEX_DIM: DimName = DimName::named("IndexDim");
pub(super) const INDEX_BLOCK_DIM: DimName = DimName::named("IndexBlockDim");
pub(super) const INDEX_NOPE: DimName = DimName::named("IndexNope");

/// Layer PLE configuration.
#[derive(Clone, Debug)]
pub struct Ple {
    /// Sorted 0-based layer indices receiving PLE.
    pub layers: Vec<u64>,
    pub dim: u64,
    pub window: u64,
    /// The n-gram size, which is also the conv dilation.
    pub dilation: u32,
    /// Hash heads per layer: one group per n-gram order.
    pub heads: u64,
    pub ngram_vocab_size_base: u64,
    pub seed: u64,
}

/// Qwen Sparse Attention indexer configuration.
#[derive(Clone, Copy, Debug)]
pub struct Index {
    pub heads: u64,
    pub head_dim: u64,
    pub budget: u64,
    pub compress: u64,
}

#[derive(Clone, Debug)]
pub struct Config {
    pub stack: Stack,
    pub kv_heads: u64,
    pub rotary: u64,
    pub rope_theta: f32,
    pub eps: f32,
    pub hc_count: u64,
    pub hc_rank: u64,
    pub experts: u64,
    pub top_k: u64,
    pub norm_topk_prob: bool,
    pub shared_ffn: u64,
    pub linear: Recurrent,
    pub gate_act: Act,
    pub layers: Vec<Mixing>,
    pub qsa: Option<Index>,
    pub ple: Option<Ple>,
    pub eos_token: i32,
    pub tied: bool,
    pub mrope_section: [u32; 3],
    pub mrope_interleaved: bool,
    pub multimodal: bool,
}

/// Layer types, accepting `indexed_attention` alongside full and linear.
fn read_mixing(k: &mut Keys, at: &At, layers: u64) -> Vec<Mixing> {
    let types = k
        .read_or::<Option<Vec<String>>>(at, LAYER_TYPES.name, None)
        .unwrap_or_default();
    if types.is_empty() {
        let every = k
            .read_or::<Option<u64>>(at, "full_attention_interval", None)
            .unwrap_or(4);
        return (0..layers)
            .map(|l| match (l + 1).is_multiple_of(every.max(1)) {
                true => Mixing::Full,
                false => Mixing::Linear,
            })
            .collect();
    }
    let mut out = Vec::with_capacity(types.len());
    for t in &types {
        match t.as_str() {
            "linear_attention" => out.push(Mixing::Linear),
            "full_attention" | "indexed_attention" => out.push(Mixing::Full),
            _ => k.misfit(LAYER_TYPES.name, format!("no layer type {t}")),
        }
    }
    if out.len() as u64 != layers {
        k.misfit(LAYER_TYPES.name, "one type per layer");
    }
    out
}

/// Optional QSA indexer fields from config.
fn read_qsa(k: &mut Keys, at: &At, rotary: u64, model_type: Option<&str>) -> Option<Index> {
    let defs = match model_type {
        Some("qwen4" | "qwen4_text") => Some([16, 1, 256, 2048, 4]),
        Some("qwen4_moe" | "qwen4_moe_text") => Some([4, 1, 256, 2048, 4]),
        _ => None,
    };
    let names = [
        "indexer_n_heads",
        "indexer_kv_heads",
        "indexer_head_dim",
        "indexer_budget",
        "indexer_compress_ratio",
    ];
    let vals: [Option<u64>; 5] = names.map(|n| k.read_or(at, n, None));
    let [heads, kv, head_dim, budget, compress] = match defs {
        Some(d) => std::array::from_fn(|i| vals[i].unwrap_or(d[i])),
        None if vals.iter().all(Option::is_none) => return None,
        None => {
            let [Some(h), Some(kv), Some(hd), Some(b), Some(c)] = vals else {
                k.misfit(&at.path(names[0]), "QSA needs all five indexer fields");
                return None;
            };
            [h, kv, hd, b, c]
        }
    };
    if kv != 1 {
        k.misfit(
            &at.path(names[1]),
            format!("QSA needs 1 key head, not {kv}"),
        );
    }
    if heads == 0 || head_dim == 0 || compress == 0 || budget < compress || budget % compress != 0 {
        k.misfit(&at.path(names[3]), "invalid QSA budget or compress ratio");
    }
    if rotary > head_dim {
        k.misfit(
            &at.path(names[2]),
            format!("rotary {rotary} exceeds indexer head dim {head_dim}"),
        );
    }
    Some(Index {
        heads,
        head_dim,
        budget,
        compress,
    })
}

fn opt_min(k: &mut Keys, at: &At, key: &str, default: u64, min: u64) -> u64 {
    let val = k.read_or::<Option<u64>>(at, key, None).unwrap_or(default);
    if val < min {
        k.misfit(&at.path(key), format!("{key} must be at least {min}"));
    }
    val
}

/// Optional multi-layer PLE configuration.
fn read_ple(k: &mut Keys, at: &At, num_layers: u64, hidden: u64) -> Option<Ple> {
    let ids = at.paths("ple_layer_ids");
    let raw = k.or::<Option<Vec<u64>>>(&ids, None).unwrap_or_default();
    if raw.is_empty() {
        return None;
    }
    let mut layers = Vec::with_capacity(raw.len());
    for id in raw {
        if id == 0 || id > num_layers {
            k.misfit(&ids[0], format!("PLE layer {id} outside 1..={num_layers}"));
        } else {
            layers.push(id - 1);
        }
    }
    layers.sort_unstable();
    layers.dedup();
    let ngram = opt_min(k, at, "ngram_size", 3, 2) as u32;
    let per = opt_min(k, at, "heads_per_ngram", 8, 1);
    let window = opt_min(k, at, "ple_conv_kernel_size", 4, 1);
    let base = opt_min(k, at, "ngram_vocab_size_base", 20_000_000, 1);
    let seed = k.read_or::<Option<u64>>(at, "seed", None).unwrap_or(1234);
    let dim = opt_min(k, at, "ple_embed_dim", hidden, 1);
    Some(Ple {
        layers,
        dim,
        window,
        dilation: ngram,
        heads: per * u64::from(ngram.saturating_sub(1)),
        ngram_vocab_size_base: base,
        seed,
    })
}

/// Reads an optional integer or integer-list EOS token id.
fn read_eos(k: &mut Keys, at: &At, required: bool) -> i32 {
    let parsed = match k.read_or::<Option<Value>>(at, "eos_token_id", None) {
        Some(Value::Number(n)) => n.as_i64().map(|v| v as i32),
        Some(Value::Array(a)) => a.first().and_then(Value::as_i64).map(|v| v as i32),
        Some(Value::Null) | None => None,
        Some(other) => {
            k.misfit(&at.path("eos_token_id"), format!("invalid eos {other}"));
            None
        }
    };
    if required && parsed.is_none() {
        k.misfit(&at.path("eos_token_id"), "PLE requires eos_token_id");
    }
    parsed.unwrap_or(0)
}

impl Config {
    pub fn read(k: &mut Keys, max_seqs: u64, max_context: u64) -> Self {
        let at = At::text_or_top();
        for (key, want) in [
            (HIDDEN_ACT.name, json!("silu")),
            (ATTENTION_BIAS.name, json!(false)),
            (MLP_BIAS.name, json!(false)),
        ] {
            k.fix(&at, key, want);
        }
        let gate_name = k.read_or::<Option<String>>(&at, OUTPUT_GATE_TYPE.name, None);
        let gate_act = match gate_name.as_deref().unwrap_or("silu") {
            "sigmoid" => Act::Sigmoid,
            "silu" | "swish" => Act::Silu,
            other => {
                k.misfit(
                    &at.path(OUTPUT_GATE_TYPE.name),
                    format!("unsupported gate {other}"),
                );
                Act::Silu
            }
        };
        let [vocab, hidden, num_layers, heads, head_dim] =
            [VOCAB, HIDDEN, LAYERS, HEADS, HEAD_DIM].map(|key| k.read(&at, key));
        let experts = k
            .read_or::<Option<u64>>(&at, "num_experts", None)
            .unwrap_or(0);
        let (ffn, top_k, shared_ffn, norm_topk_prob) = if experts > 0 {
            let norm = k
                .read_or::<Option<bool>>(&at, "norm_topk_prob", None)
                .unwrap_or(true);
            let moe_ffn = k.read(&at, "moe_intermediate_size");
            let shared = k
                .read_or::<Option<u64>>(&at, "shared_expert_intermediate_size", None)
                .unwrap_or(moe_ffn);
            (moe_ffn, k.read(&at, TOP_K), shared, norm)
        } else {
            (k.read(&at, FFN), 0, 0, true)
        };
        let rotary = rotary(k, head_dim);
        let text_type = k.or::<Option<String>>(&["text_config.model_type"], None);
        let top_type = k.or::<Option<String>>(&["model_type"], None);
        let model_type = text_type.as_deref().or(top_type.as_deref());
        let ple = read_ple(k, &at, num_layers, hidden);
        let (mrope_section, mrope_interleaved) = mrope_params(k, &at, rotary);
        Self {
            stack: Stack::sized(
                [vocab, hidden, num_layers, heads, head_dim, ffn],
                max_seqs,
                max_context,
            ),
            kv_heads: k.read(&at, KV_HEADS),
            rotary,
            rope_theta: rope_or(k, ROPE_THETA, 1e7),
            eps: k.read(&at, EPS),
            hc_count: opt_min(k, &at, "hc_count", 4, 1),
            hc_rank: opt_min(k, &at, "hc_lowrank", 320, 1),
            experts,
            top_k,
            norm_topk_prob,
            shared_ffn,
            linear: Recurrent::read(k, &at),
            gate_act,
            layers: read_mixing(k, &at, num_layers),
            qsa: read_qsa(k, &at, rotary, model_type),
            eos_token: read_eos(k, &at, ple.is_some()),
            ple,
            tied: k.read_or(&at, TIED, false),
            mrope_section,
            mrope_interleaved,
            multimodal: false,
        }
    }

    /// Whether layers use a dense MLP rather than MoE.
    pub fn is_dense(&self) -> bool {
        self.experts == 0
    }

    /// PLE table slot for 0-based `layer`, if configured.
    pub fn ple_slot(&self, layer: usize) -> Option<usize> {
        self.ple
            .as_ref()?
            .layers
            .iter()
            .position(|&l| l as usize == layer)
    }

    /// Small two-layer MoE configuration with PLE for tests.
    pub fn tiny() -> Self {
        Self {
            stack: Stack::sized([16, 16, 2, 2, 8, 8], 2, 16),
            kv_heads: 1,
            rotary: 4,
            rope_theta: 1e4,
            hc_rank: 8,
            experts: 4,
            top_k: 2,
            shared_ffn: 8,
            linear: tiny_linear(4),
            layers: vec![Mixing::Linear, Mixing::Full],
            qsa: None,
            ple: Some(Ple {
                layers: vec![1],
                dim: 16,
                window: 4,
                dilation: 3,
                heads: 16,
                ngram_vocab_size_base: 20_000_000,
                seed: 1234,
            }),
            eos_token: 15,
            mrope_section: [1, 1, 0],
            ..Self::qwen4_27b(2, 16)
        }
    }

    /// Small two-layer dense Qwen4 configuration with QSA for tests.
    pub fn dense_tiny() -> Self {
        Self {
            stack: Stack::sized([64, 32, 2, 4, 16, 64], 2, 16),
            kv_heads: 2,
            rotary: 8,
            rope_theta: 1e4,
            hc_rank: 8,
            linear: tiny_linear(8),
            layers: vec![Mixing::Linear, Mixing::Full],
            qsa: Some(Index {
                heads: 2,
                head_dim: 16,
                budget: 4,
                compress: 2,
            }),
            mrope_section: [2, 1, 1],
            ..Self::qwen4_27b(2, 16)
        }
    }

    /// Small two-layer MoE Qwen4 configuration with QSA for tests.
    pub fn moe_tiny() -> Self {
        Self {
            stack: Stack::sized([64, 32, 2, 4, 16, 32], 2, 16),
            experts: 4,
            top_k: 2,
            shared_ffn: 32,
            ..Self::dense_tiny()
        }
    }

    /// Qwen4-35B-A3B MoE geometry with HC, QSA, and PLE.
    pub fn qwen4_35b_a3b(max_seqs: u64, max_context: u64) -> Self {
        let base = Self::qwen4_27b(max_seqs, max_context);
        Self {
            stack: Stack::sized([248_320, 2048, 40, 16, 256, 512], max_seqs, max_context),
            kv_heads: 2,
            hc_rank: 256,
            experts: 256,
            top_k: 8,
            shared_ffn: 512,
            linear: Recurrent {
                value_heads: 32,
                ..base.linear
            },
            layers: base.layers[..40].to_vec(),
            qsa: Some(Index {
                heads: 4,
                head_dim: 128,
                budget: 2048,
                compress: 4,
            }),
            ple: Some(Ple {
                layers: vec![1],
                dim: 2048,
                window: 4,
                dilation: 3,
                heads: 16,
                ngram_vocab_size_base: 10_000_000,
                seed: 1234,
            }),
            eos_token: 248_044,
            ..base
        }
    }

    /// Qwen4-27B dense geometry with 4-stream HC and QSA.
    pub fn qwen4_27b(max_seqs: u64, max_context: u64) -> Self {
        let mut layers = vec![Mixing::Linear; 64];
        for i in (3..64).step_by(4) {
            layers[i] = Mixing::Full;
        }
        Self {
            stack: Stack::sized([248_320, 5120, 64, 24, 256, 17_408], max_seqs, max_context),
            kv_heads: 4,
            rotary: 64,
            rope_theta: 1e7,
            eps: 1e-6,
            hc_count: 4,
            hc_rank: 640,
            experts: 0,
            top_k: 0,
            norm_topk_prob: true,
            shared_ffn: 0,
            linear: Recurrent {
                key_heads: 16,
                value_heads: 48,
                key_dim: 128,
                value_dim: 128,
                window: 4,
            },
            gate_act: Act::Sigmoid,
            layers,
            qsa: Some(Index {
                heads: 4,
                head_dim: 128,
                budget: 2048,
                compress: 4,
            }),
            ple: None,
            eos_token: 0,
            tied: false,
            mrope_section: [11, 11, 10],
            mrope_interleaved: true,
            multimodal: false,
        }
    }

    pub fn dims(&self) -> Vec<Dim> {
        let (width, l) = (self.stack.head_dim, &self.linear);
        let mut own = vec![
            (KvHeads, self.kv_heads),
            (KEY_HEADS, l.key_heads),
            (VALUE_HEADS, l.value_heads),
            (KEY_DIM, l.key_dim),
            (VALUE_DIM, l.value_dim),
            (WINDOW, l.window),
            (GDN_HIST, l.window.saturating_sub(1)),
            (HC, self.hc_count),
            (HC_RANK, self.hc_rank),
        ];
        if !self.is_dense() {
            own.extend([
                (Experts, self.experts),
                (TopK, self.top_k),
                (SHARED_FFN, self.shared_ffn),
            ]);
        }
        if self.rotary < width {
            own.extend([(ROPE, self.rotary), (NOPE, width - self.rotary)]);
        }
        if let Some(q) = self.qsa {
            own.extend([
                (INDEX_HEADS, q.heads),
                (INDEX_DIM, q.head_dim),
                (INDEX_BLOCK_DIM, q.head_dim / q.compress),
            ]);
            if self.rotary > 0 && self.rotary < q.head_dim {
                own.push((INDEX_NOPE, q.head_dim - self.rotary));
            }
        }
        if let Some(p) = &self.ple {
            let hist = p.window.saturating_sub(1) * u64::from(p.dilation);
            own.extend([
                (PLE_LAYERS, p.layers.len() as u64),
                (PLE_DIM, p.dim),
                (PLE_WINDOW, p.window),
                (PLE_HIST, hist),
            ]);
        }
        self.stack.dims(&own)
    }

    pub(super) fn partial(&self) -> bool {
        self.rotary < self.stack.head_dim
    }
}

fn tiny_linear(dim: u64) -> Recurrent {
    Recurrent {
        key_heads: 2,
        value_heads: 4,
        key_dim: dim,
        value_dim: dim,
        window: 4,
    }
}

/// Single-layer MTP config derived from target `Config`.
pub fn mtp_config(target: &Config) -> Config {
    let mut c = target.clone();
    c.stack.layers = 1;
    c.stack.steps = Steps::Plain;
    c.stack.taps.clear();
    c.layers = vec![Mixing::Full];
    c.ple = None;
    c.multimodal = false;
    c
}

/// Tap index capturing pre-final-mixer multi-stream hyper state.
pub fn mtp_tap_layer(target: &Config) -> u64 {
    target.stack.layers + 1
}
