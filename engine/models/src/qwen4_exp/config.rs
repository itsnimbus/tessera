//! Qwen4 configuration parsing and model presets.

use crate::keys::{At, Keys};
use crate::qwen35::{
    KEY_DIM, KEY_HEADS, Mixing, Recurrent, VALUE_DIM, VALUE_HEADS, WINDOW, rope_or, rotary,
};
use crate::shared::{NOPE, ROPE, Stack};
use serde_json::{Value, json};
use tessera_trace::DimName::*;
use tessera_trace::hf::*;
use tessera_trace::{Act, Dim, DimName};

pub(super) const GDN_HIST: DimName = DimName::named("GdnHist");
pub(super) const HC: DimName = DimName::named("Hc");
pub(super) const HC_RANK: DimName = DimName::named("HcRank");
pub(super) const SHARED_FFN: DimName = DimName::named("SharedFfn");
pub(super) const PLE_DIM: DimName = DimName::named("PleDim");
pub(super) const PLE_WINDOW: DimName = DimName::named("PleWindow");
pub(super) const PLE_HIST: DimName = DimName::named("PleHist");
pub(super) const INDEX_HEADS: DimName = DimName::named("IndexHeads");
pub(super) const INDEX_DIM: DimName = DimName::named("IndexDim");
pub(super) const INDEX_BLOCK_DIM: DimName = DimName::named("IndexBlockDim");
pub(super) const INDEX_NOPE: DimName = DimName::named("IndexNope");

/// Layer PLE configuration.
#[derive(Clone, Copy, Debug)]
pub struct Ple {
    /// 0-based layer index receiving PLE.
    pub layer: u64,
    pub dim: u64,
    pub window: u64,
    /// The n-gram size, which is also the conv dilation.
    pub dilation: u32,
    /// Hash heads: one group per n-gram order past unigrams.
    pub heads: u64,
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
    pub shared_ffn: u64,
    pub linear: Recurrent,
    pub gate_act: Act,
    pub layers: Vec<Mixing>,
    pub qsa: Option<Index>,
    pub ple: Option<Ple>,
    pub eos_token: i32,
    pub tied: bool,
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
fn read_qsa(k: &mut Keys, at: &At, rotary: u64) -> Option<Index> {
    let names = [
        "indexer_n_heads",
        "indexer_kv_heads",
        "indexer_head_dim",
        "indexer_budget",
        "indexer_compress_ratio",
    ];
    let vals: [Option<u64>; 5] = names.map(|n| k.read_or(at, n, None));
    if vals.iter().all(Option::is_none) {
        return None;
    }
    let Some(
        [
            Some(heads),
            Some(kv),
            Some(head_dim),
            Some(budget),
            Some(compress),
        ],
    ) = Some(vals)
    else {
        k.misfit(&at.path(names[0]), "QSA needs all five indexer fields");
        return None;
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

/// Reads an optional integer or integer-list EOS token id.
fn read_eos(k: &mut Keys, at: &At, required: bool) -> i32 {
    let raw: Option<Value> = k.read_or(at, "eos_token_id", None);
    let parsed = match raw {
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
        let fixed = [
            (HIDDEN_ACT.name, json!("silu")),
            (ATTENTION_BIAS.name, json!(false)),
            (MLP_BIAS.name, json!(false)),
        ];
        for (key, want) in fixed {
            k.fix(&at, key, want);
        }
        let gate_name = k
            .read_or::<Option<String>>(&at, OUTPUT_GATE_TYPE.name, None)
            .unwrap_or_else(|| "silu".into());
        let gate_act = match gate_name.as_str() {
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
        let [vocab, hidden, layers, heads, head_dim] =
            [VOCAB, HIDDEN, LAYERS, HEADS, HEAD_DIM].map(|key| k.read(&at, key));
        let experts = k
            .read_or::<Option<u64>>(&at, "num_experts", None)
            .unwrap_or(0);
        let (ffn, top_k, shared_ffn) = if experts > 0 {
            k.fix(&at, "norm_topk_prob", json!(true));
            let moe_ffn = k.read(&at, "moe_intermediate_size");
            let top = k.read(&at, TOP_K);
            let shared = k
                .read_or::<Option<u64>>(&at, "shared_expert_intermediate_size", None)
                .unwrap_or(moe_ffn);
            (moe_ffn, top, shared)
        } else {
            (k.read(&at, FFN), 0, 0)
        };
        let sizes = [vocab, hidden, layers, heads, head_dim, ffn];
        let layers = read_mixing(k, &at, layers);
        let rotary = rotary(k, head_dim);
        let linear = Recurrent::read(k, &at);
        let qsa = read_qsa(k, &at, rotary);
        let ids = at.paths("ple_layer_ids");
        let ple_ids = k.or::<Option<Vec<u64>>>(&ids, None).unwrap_or_default();
        if ple_ids.len() > 1 {
            k.misfit(
                &ids[0],
                format!("one PLE layer is supported, not {ple_ids:?}"),
            );
        }
        let ple = ple_ids.first().map(|&id| {
            let ngram: u32 = k.read(&at, "ngram_size");
            let per: u64 = k.read(&at, "heads_per_ngram");
            Ple {
                layer: id.saturating_sub(1),
                dim: k
                    .read_or::<Option<u64>>(&at, "ple_embed_dim", None)
                    .unwrap_or(hidden),
                window: k.read(&at, "ple_conv_kernel_size"),
                dilation: ngram,
                heads: per * u64::from(ngram.saturating_sub(1)),
            }
        });
        let hc_count = k.read_or::<Option<u64>>(&at, "hc_count", None).unwrap_or(4);
        if hc_count == 0 {
            k.misfit(&at.path("hc_count"), "hc_count must be positive");
        }
        let eos_token = read_eos(k, &at, ple.is_some());
        Self {
            stack: Stack::sized(sizes, max_seqs, max_context),
            kv_heads: k.read(&at, KV_HEADS),
            rotary,
            rope_theta: rope_or(k, ROPE_THETA, 1e7),
            eps: k.read(&at, EPS),
            hc_count,
            hc_rank: k.read(&at, "hc_lowrank"),
            experts,
            top_k,
            shared_ffn,
            linear,
            gate_act,
            layers,
            qsa,
            ple,
            eos_token,
            tied: k.read_or(&at, TIED, false),
        }
    }

    /// Whether layers use a dense MLP rather than MoE.
    pub fn is_dense(&self) -> bool {
        self.experts == 0
    }

    /// Builds a Qwen4 config with shared defaults.
    #[allow(clippy::too_many_arguments)]
    fn base(
        stack: Stack,
        kv_heads: u64,
        rotary: u64,
        rope_theta: f32,
        hc_rank: u64,
        linear: Recurrent,
        layers: Vec<Mixing>,
        qsa: Option<Index>,
    ) -> Self {
        Self {
            stack,
            kv_heads,
            rotary,
            rope_theta,
            eps: 1e-6,
            hc_count: 4,
            hc_rank,
            experts: 0,
            top_k: 0,
            shared_ffn: 0,
            linear,
            gate_act: Act::Sigmoid,
            layers,
            qsa,
            ple: None,
            eos_token: 0,
            tied: false,
        }
    }

    /// Small two-layer MoE configuration with PLE for tests.
    pub fn tiny() -> Self {
        let lin = Recurrent {
            key_heads: 2,
            value_heads: 4,
            key_dim: 4,
            value_dim: 4,
            window: 4,
        };
        let ple = Ple {
            layer: 1,
            dim: 16,
            window: 4,
            dilation: 3,
            heads: 16,
        };
        Self {
            experts: 4,
            top_k: 2,
            shared_ffn: 8,
            ple: Some(ple),
            eos_token: 15,
            ..Self::base(
                Stack::sized([16, 16, 2, 2, 8, 8], 2, 16),
                1,
                4,
                1e4,
                8,
                lin,
                vec![Mixing::Linear, Mixing::Full],
                None,
            )
        }
    }

    /// Small two-layer dense Qwen4 configuration with QSA for tests.
    pub fn dense_tiny() -> Self {
        let lin = Recurrent {
            key_heads: 2,
            value_heads: 4,
            key_dim: 8,
            value_dim: 8,
            window: 4,
        };
        let qsa = Index {
            heads: 2,
            head_dim: 16,
            budget: 4,
            compress: 2,
        };
        Self::base(
            Stack::sized([64, 32, 2, 4, 16, 64], 2, 16),
            2,
            8,
            1e4,
            8,
            lin,
            vec![Mixing::Linear, Mixing::Full],
            Some(qsa),
        )
    }

    /// Qwen4-27B dense geometry with 4-stream HC and QSA.
    pub fn qwen4_27b(max_seqs: u64, max_context: u64) -> Self {
        let layers = (0..64)
            .map(|l| match (l + 1) % 4 {
                0 => Mixing::Full,
                _ => Mixing::Linear,
            })
            .collect();
        let lin = Recurrent {
            key_heads: 16,
            value_heads: 48,
            key_dim: 128,
            value_dim: 128,
            window: 4,
        };
        let qsa = Index {
            heads: 4,
            head_dim: 128,
            budget: 2048,
            compress: 4,
        };
        Self::base(
            Stack::sized([248_320, 5120, 64, 24, 256, 17_408], max_seqs, max_context),
            4,
            64,
            1e7,
            640,
            lin,
            layers,
            Some(qsa),
        )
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
            own.extend([(INDEX_HEADS, q.heads), (INDEX_DIM, q.head_dim)]);
            if q.head_dim.is_multiple_of(q.compress) {
                own.push((INDEX_BLOCK_DIM, q.head_dim / q.compress));
            }
            if self.rotary > 0 && self.rotary < q.head_dim {
                own.push((INDEX_NOPE, q.head_dim - self.rotary));
            }
        }
        if let Some(p) = self.ple {
            let hist = p.window.saturating_sub(1) * u64::from(p.dilation);
            own.extend([(PLE_DIM, p.dim), (PLE_WINDOW, p.window), (PLE_HIST, hist)]);
        }
        self.stack.dims(&own)
    }

    pub(super) fn partial(&self) -> bool {
        self.rotary < self.stack.head_dim
    }
}
