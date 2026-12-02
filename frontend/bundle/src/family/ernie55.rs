//! ERNIE 5.5 Flash (`ernie5_5_moe`) config and weight rules.

use crate::arch::{Arch, Ask, Built, Spot, arch, streamed};
use crate::names::Rule;
use crate::parts::{Cut, Part, from_opened};
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::path::Path;
use std::sync::Arc;
use tessera_checkpoint::{Offer, Slice, Stored};
use tessera_engine::ernie55::{
    Config, Index, Mixing, Moe, RotatedMoe, Yarn, hca_rope_tables, program, stepper,
};
use tessera_engine::{Filed, Stack};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;
type Read<T> = std::result::Result<T, tessera_checkpoint::Error>;

const HCA_COS: &str = "__ernie55.hca_cos";
const HCA_SIN: &str = "__ernie55.hca_sin";

fn needs_transpose(s: &Slice) -> bool {
    let is_hc = s.name.ends_with(".mapping_proj.weight")
        || s.name.ends_with(".hc_head_fn")
        || s.name.ends_with(".vha_postmix_U");
    is_hc && s.shape.len() == 2 && s.shape[0] > s.shape[1]
}

fn is_route_scale(s: &Slice) -> bool {
    s.name.ends_with(".routed_scaling_factor_param") && s.shape.len() == 1
}

fn elem_bytes(name: &str, stored: Stored) -> Read<usize> {
    match stored {
        Stored::Form(f) if f.name() == "f32" => Ok(4),
        Stored::Form(f) if matches!(f.name(), "bf16" | "f16") => Ok(2),
        _ => Err(tessera_checkpoint::Error::DType(format!(
            "{name}: cannot transpose packed mHC tensor"
        ))),
    }
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn transpose_bytes(src: &[u8], rows: usize, cols: usize, elem: usize) -> Vec<u8> {
    let mut dst = vec![0u8; rows * cols * elem];
    for r in 0..rows {
        for c in 0..cols {
            let s = (r * cols + c) * elem;
            let d = (c * rows + r) * elem;
            dst[d..d + elem].copy_from_slice(&src[s..s + elem]);
        }
    }
    dst
}

/// Transposes mHC projections and provides HCA RoPE tables.
pub(crate) struct ErnieOffer {
    inner: Box<dyn Offer>,
    transposed: HashMap<String, (usize, usize, Stored)>,
    synthetic: HashMap<String, (Vec<usize>, Vec<f32>)>,
}

impl ErnieOffer {
    pub(crate) fn new(inner: Box<dyn Offer>) -> Self {
        let transposed = inner
            .slices()
            .into_iter()
            .filter(needs_transpose)
            .map(|s| (s.name, (s.shape[0], s.shape[1], s.stored)))
            .collect();
        Self {
            inner,
            transposed,
            synthetic: HashMap::new(),
        }
    }

    pub(crate) fn with_rope(inner: Box<dyn Offer>, cfg: &Config) -> Self {
        let mut offer = Self::new(inner);
        let [cos, sin] = hca_rope_tables(cfg);
        let shape = vec![cfg.stack.max_context as usize, (cfg.rope / 2) as usize];
        offer.synthetic.insert(HCA_COS.into(), (shape.clone(), cos));
        offer.synthetic.insert(HCA_SIN.into(), (shape, sin));
        offer
    }

    fn is_virtual(&self, name: &str) -> bool {
        self.transposed.contains_key(name) || self.synthetic.contains_key(name)
    }

    fn no_slice(name: &str) -> tessera_checkpoint::Error {
        tessera_checkpoint::Error::DType(format!(
            "{name}: sliced read of virtual or transposed tensor unsupported"
        ))
    }
}

impl Offer for ErnieOffer {
    fn floats(&self, name: &str) -> Read<Vec<f32>> {
        if let Some((_, v)) = self.synthetic.get(name) {
            return Ok(v.clone());
        }
        let v = self.inner.floats(name)?;
        let Some(&(rows, cols, _)) = self.transposed.get(name) else {
            return Ok(v);
        };
        let mut out = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                out[c * rows + r] = v[r * cols + c];
            }
        }
        Ok(out)
    }

    fn packed_axes(
        &self,
        name: &str,
        axis0: (usize, usize),
        inner: (u32, usize, usize),
    ) -> Read<Vec<u8>> {
        if self.is_virtual(name) {
            return Err(Self::no_slice(name));
        }
        self.inner.packed_axes(name, axis0, inner)
    }

    fn slices(&self) -> Vec<Slice> {
        let mut out: Vec<Slice> = self
            .inner
            .slices()
            .into_iter()
            .map(|mut s| {
                if let Some(&(r, c, _)) = self.transposed.get(&s.name) {
                    s.shape = vec![c, r];
                } else if is_route_scale(&s) {
                    s.shape = vec![s.shape[0], 1];
                }
                s
            })
            .collect();
        for (name, (shape, _)) in &self.synthetic {
            out.push(Slice {
                name: name.clone(),
                shape: shape.clone(),
                stored: Stored::F32,
            });
        }
        out
    }

    fn packed_axis(&self, name: &str, axis: u32, range: (usize, usize)) -> Read<Vec<u8>> {
        if self.is_virtual(name) {
            return Err(Self::no_slice(name));
        }
        self.inner.packed_axis(name, axis, range)
    }

    fn packed(&self, name: &str) -> Read<Vec<u8>> {
        if let Some((_, v)) = self.synthetic.get(name) {
            return Ok(f32_bytes(v));
        }
        let bytes = self.inner.packed(name)?;
        let Some(&(rows, cols, stored)) = self.transposed.get(name) else {
            return Ok(bytes);
        };
        let elem = elem_bytes(name, stored)?;
        Ok(transpose_bytes(&bytes, rows, cols, elem))
    }

    fn packed_share(&self, name: &str, rows: (usize, usize)) -> Read<Vec<u8>> {
        if self.is_virtual(name) {
            return Err(Self::no_slice(name));
        }
        self.inner.packed_share(name, rows)
    }

    fn filed(&self, name: &str) -> Option<Arc<dyn Filed>> {
        (!self.is_virtual(name))
            .then(|| self.inner.filed(name))
            .flatten()
    }

    fn packed_rows(&self, name: &str, (first, count): (usize, usize)) -> Read<Vec<u8>> {
        let Some(end) = first.checked_add(count) else {
            return Err(Self::no_slice(name));
        };
        if let Some((shape, v)) = self.synthetic.get(name) {
            let cols = shape[1];
            let (Some(lo), Some(hi)) = (first.checked_mul(cols), end.checked_mul(cols)) else {
                return Err(Self::no_slice(name));
            };
            if hi > v.len() {
                return Err(Self::no_slice(name));
            }
            return Ok(f32_bytes(&v[lo..hi]));
        }
        if let Some(&(orig_rows, _, stored)) = self.transposed.get(name) {
            let full = self.packed(name)?;
            let stride = orig_rows * elem_bytes(name, stored)?;
            let (Some(lo), Some(hi)) = (first.checked_mul(stride), end.checked_mul(stride)) else {
                return Err(Self::no_slice(name));
            };
            if hi > full.len() {
                return Err(Self::no_slice(name));
            }
            return Ok(full[lo..hi].to_vec());
        }
        self.inner.packed_rows(name, (first, count))
    }

    fn notes(&self) -> Vec<String> {
        self.inner.notes()
    }

    fn origin(&self) -> Option<String> {
        self.inner.origin()
    }

    fn mixed_widths(&self, name: &str) -> Option<Vec<u32>> {
        self.inner.mixed_widths(name)
    }

    fn i64s(&self, name: &str) -> Read<Vec<i64>> {
        self.inner.i64s(name)
    }
}

/// Layers whose shared experts live under `mlp.shared_experts` (EXLR8 layout).
pub(crate) fn mlp_shared_layers(slices: &[Slice]) -> HashSet<usize> {
    slices
        .iter()
        .filter_map(|s| {
            let rest = s.name.strip_prefix("model.layers.")?;
            let (layer, tail) = rest.split_once('.')?;
            tail.starts_with("mlp.shared_experts.")
                .then(|| layer.parse().ok())?
        })
        .collect()
}

fn build(ask: &Ask, is_step: bool) -> Result<Built> {
    let cfg = parse_config(ask.json, ask.sizes)?;
    let offer: Box<dyn Offer> = Box::new(ErnieOffer::with_rope(
        crate::offer(ask.dir, ask.manifest)?,
        &cfg,
    ));
    let mlp_shared = mlp_shared_layers(&offer.slices());
    let make = |c: &Config, rotated: bool| rules_with(c, rotated, &mlp_shared);
    let traces = [
        program::<Moe>,
        stepper::<Moe>,
        program::<RotatedMoe>,
        stepper::<RotatedMoe>,
    ];
    streamed(offer, ask, is_step, cfg, |c| &mut c.stack, make, traces)
}

fn part(_: &Arch, cut: &Cut) -> Result<Part> {
    let cfg = parse_config(cut.json, cut.sized(127))?;
    let layers = cfg.stack.layers;
    let probe = ErnieOffer::with_rope(crate::offer(&cut.dir, cut.manifest)?, &cfg);
    let mlp_shared = mlp_shared_layers(&probe.slices());
    let make = move |c: &Config, rotated: bool| rules_with(c, rotated, &mlp_shared);
    let open_cfg = cfg.clone();
    let open = move |dir: &Path, manifest: Option<&str>| -> Result<Box<dyn Offer>> {
        Ok(Box::new(ErnieOffer::with_rope(
            crate::offer(dir, manifest)?,
            &open_cfg,
        )))
    };
    from_opened(
        cut,
        cfg,
        layers,
        make,
        [stepper::<Moe>, stepper::<RotatedMoe>],
        open,
    )
}

arch!(
    "ernie55",
    [
        Spot::Type("ernie5_5_moe"),
        Spot::Class("Ernie5_5_MoeForCausalLM"),
    ],
    step: |_, ask| build(ask, true),
    forward: |_, ask| build(ask, false),
    part: part,
);

#[derive(Deserialize)]
struct HfRopeScaling {
    #[serde(rename = "type")]
    kind: Option<String>,
    rope_type: Option<String>,
    factor: Option<f32>,
    original_max_position_embeddings: Option<u64>,
    beta_fast: Option<f32>,
    beta_slow: Option<f32>,
}

#[derive(Deserialize)]
struct HfErnie {
    vocab_size: u64,
    hidden_size: u64,
    num_hidden_layers: u64,
    num_nextn_predict_layers: Option<u64>,
    num_attention_heads: u64,
    head_dim: u64,
    intermediate_size: u64,
    moe_intermediate_size: u64,
    first_k_dense_replace: Option<u64>,
    n_shared_experts: Option<u64>,
    moe_latent_size: u64,
    n_routed_experts: u64,
    num_experts_per_tok: u64,
    qk_nope_head_dim: u64,
    qk_rope_head_dim: u64,
    q_lora_rank: u64,
    o_groups: u64,
    o_lora_rank: u64,
    vha_rank: Option<u64>,
    sliding_window: Option<u64>,
    compress_rope_theta: Option<f32>,
    hca_rope_type: Option<String>,
    rope_scaling: Option<HfRopeScaling>,
    hybrid_mla_num_attention_heads: u64,
    hybrid_mla_q_lora_rank: u64,
    hybrid_mla_kv_lora_rank: u64,
    hybrid_mla_qk_nope_head_dim: u64,
    hybrid_mla_v_head_dim: u64,
    rope_theta: Option<f32>,
    index_n_heads: Option<u64>,
    index_head_dim: Option<u64>,
    index_topk: Option<u64>,
    hc_mult: Option<u64>,
    hc_eps: Option<f32>,
    hc_sinkhorn_iters: Option<u64>,
    activation_situ_beta: Option<f32>,
    activation_situ_linear_beta: Option<f32>,
    multimax: Option<String>,
    compress_ratios: Vec<i64>,
    rms_norm_eps: Option<f32>,
}

/// Parses an ERNIE 5.5 Flash `config.json`.
pub(crate) fn parse_config(json: &str, [seqs, context]: [u64; 2]) -> Result<Config> {
    let h: HfErnie = serde_json::from_str(json)?;
    let n_layers = h.num_hidden_layers as usize;
    let n_mtp = h.num_nextn_predict_layers.unwrap_or(0) as usize;
    if n_layers == 0
        || (h.compress_ratios.len() != n_layers && h.compress_ratios.len() != n_layers + n_mtp)
    {
        return Err(format!(
            "compress_ratios len {} != num_hidden_layers {} (+ {} mtp)",
            h.compress_ratios.len(),
            n_layers,
            n_mtp
        )
        .into());
    }
    let layers: Vec<Mixing> = h.compress_ratios[..n_layers]
        .iter()
        .map(|&r| if r <= 0 { Mixing::Mla } else { Mixing::Hca })
        .collect();
    let sliding_window = h.sliding_window.unwrap_or(128);
    let min_compress = h.compress_ratios[..n_layers]
        .iter()
        .copied()
        .filter(|&r| r > 0)
        .min()
        .map(|r| r as u64);
    if let Some(ratio) = min_compress
        && context >= ratio
    {
        return Err(
            format!("HCA context {context} >= compress_ratio {ratio} without compressor").into(),
        );
    }
    let hca_yarn = h.rope_scaling.as_ref().and_then(|rs| {
        let is_yarn = h.hca_rope_type.as_deref() == Some("yarn")
            || rs.kind.as_deref() == Some("yarn")
            || rs.rope_type.as_deref() == Some("yarn");
        let factor = rs.factor.unwrap_or(1.0);
        (is_yarn && factor > 1.0).then_some(Yarn {
            factor,
            original_max_position: rs.original_max_position_embeddings.unwrap_or(65_536),
            beta_fast: rs.beta_fast.unwrap_or(32.0),
            beta_slow: rs.beta_slow.unwrap_or(1.0),
        })
    });
    let index = h
        .index_n_heads
        .zip(h.index_head_dim)
        .zip(h.index_topk)
        .map(|((heads, dim), keep)| Index { heads, dim, keep });
    let sizes = [
        h.vocab_size,
        h.hidden_size,
        h.num_hidden_layers,
        h.num_attention_heads,
        h.head_dim,
        h.moe_intermediate_size,
    ];
    Ok(Config {
        stack: Stack::sized(sizes, seqs, context),
        dense_layers: h.first_k_dense_replace.unwrap_or(1),
        dense_ffn: h.intermediate_size,
        shared_ffn: h.n_shared_experts.unwrap_or(1) * h.moe_intermediate_size,
        routed_hidden: h.moe_latent_size,
        experts: h.n_routed_experts,
        top_k: h.num_experts_per_tok,
        hca_nope: h.qk_nope_head_dim,
        rope: h.qk_rope_head_dim,
        q_latent: h.q_lora_rank,
        o_groups: h.o_groups,
        o_rank: h.o_lora_rank,
        vha_rank: h.vha_rank.unwrap_or(16),
        sliding_window,
        hca_rope_theta: h.compress_rope_theta.unwrap_or(160_000.0),
        hca_yarn,
        mla_heads: h.hybrid_mla_num_attention_heads,
        mla_q_latent: h.hybrid_mla_q_lora_rank,
        mla_latent: h.hybrid_mla_kv_lora_rank,
        mla_nope: h.hybrid_mla_qk_nope_head_dim,
        mla_v_dim: h.hybrid_mla_v_head_dim,
        mla_rope_theta: h.rope_theta.unwrap_or(8_000_000.0),
        index,
        hc_mult: h.hc_mult.unwrap_or(4),
        hc_eps: h.hc_eps.unwrap_or(1e-6),
        hc_sinkhorn_iters: h.hc_sinkhorn_iters.unwrap_or(20),
        situ_beta: h.activation_situ_beta.unwrap_or(4.0),
        situ_linear_beta: h.activation_situ_linear_beta.unwrap_or(25.0),
        multimax: h.multimax.as_deref() == Some("lm_head"),
        layers,
        eps: h.rms_norm_eps.unwrap_or(1e-6),
    })
}

const HCA: &[[&str; 2]] = &[
    ["kv_proj", "linear_kv_proj"],
    ["kv_norm", "kv_layernorm"],
    ["sinks", "core_attention.attn_sink"],
    ["q_down", "linear_q_down_proj"],
    ["q_norm", "q_layernorm"],
    ["q_up", "linear_q_up_proj"],
    ["gate", "gate_proj"],
    ["vha_u", "vha_postmix_U"],
    ["vha_v", "vha_postmix_V"],
    ["o_group", "linear_o_group_proj"],
    ["o", "o_proj"],
];

const MHC: &[[&str; 2]] = &[
    ["mapping_proj", "mapping_proj"],
    ["alpha_pre", "alpha_pre"],
    ["alpha_post", "alpha_post"],
    ["alpha_res", "alpha_res"],
    ["bias", "bias"],
];

const MLA: &[[&str; 2]] = &[
    ["sinks", "core_attention.softmax_offset"],
    ["vha_u", "vha_postmix_U"],
    ["vha_v", "vha_postmix_V"],
    ["gate", "gate_proj"],
    ["o", "o_proj"],
    ["q_a", "q_a_proj"],
    ["q_norm", "q_a_layernorm"],
    ["q_b", "q_b_proj"],
    ["kv_a", "kv_a_proj_with_mqa"],
    ["kv_norm", "kv_a_layernorm"],
    ["kv_b", "kv_b_proj"],
];

const MOE_FIELDS: &[[&str; 2]] = &[
    ["router", "gate"],
    ["router_1", "gate.weight_1"],
    ["router_bias", "e_score_correction_bias"],
    ["route_scale", "gate.routed_scaling_factor_param"],
    ["down_proj", "fc1_latent_proj"],
    ["routed_norm", "latent_norm"],
    ["up_proj", "fc2_latent_proj"],
];

const INDEXER: &[[&str; 2]] = &[
    ["weights", "weights_proj"],
    ["k_bias", "k_norm.bias"],
    ["k_norm", "k_norm"],
    ["wk", "wk"],
    ["wq", "wq_b"],
];

const MLP: &[[&str; 2]] = &[
    ["down", "down_proj"],
    ["up", "up_proj"],
    ["gate", "gate_proj"],
];

fn push_table(r: &mut Vec<Rule>, dst: &str, src: &str, pairs: &[[&str; 2]]) {
    for [f, s] in pairs {
        r.push((format!("{dst}.{f}"), format!("{src}.{s}")));
    }
}

fn push_moe_rules(r: &mut Vec<Rule>, p: &str, at: &str, rotated: bool, shared_root: &str) {
    let dst = format!("{p}.moe");
    let src = format!("{at}.block_sparse_moe");
    push_table(r, &dst, &src, MOE_FIELDS);
    push_table(
        r,
        &format!("{dst}.shared"),
        &format!("{at}.{shared_root}.shared_experts"),
        MLP,
    );
    if !rotated {
        push_table(r, &dst, &format!("{src}.experts.{{}}"), MLP);
        return;
    }
    for side in ["signs_in", "signs_out"] {
        r.push((format!("{dst}.{side}"), format!("{at}.mlp.experts.{side}")));
    }
    for f in ["gate", "up", "down"] {
        r.push((format!("{dst}.{f}"), format!("{at}.mlp.experts.{f}")));
        for end in ["su", "sv"] {
            r.push((
                format!("{dst}.{f}_{end}"),
                format!("{at}.mlp.experts.{f}.{end}"),
            ));
        }
    }
}

/// Maps ERNIE 5.5 Flash weights to checkpoint tensor names.
pub(crate) fn rules_with(c: &Config, rotated: bool, mlp_shared: &HashSet<usize>) -> Vec<Rule> {
    let mut r = vec![
        ("embed".into(), "model.embed_tokens".into()),
        ("hca_cos".into(), HCA_COS.into()),
        ("hca_sin".into(), HCA_SIN.into()),
        (
            "hc_head.fn_w".into(),
            "model.mhc_contract.hc_head_fn".into(),
        ),
        (
            "hc_head.base".into(),
            "model.mhc_contract.hc_head_base".into(),
        ),
        (
            "hc_head.scale".into(),
            "model.mhc_contract.hc_head_scale".into(),
        ),
        ("norm".into(), "model.norm".into()),
        ("head".into(), "lm_head".into()),
    ];
    if c.multimax {
        push_table(
            &mut r,
            "multimax",
            "model.lm_head",
            &[["ranges", "multimax_ranges"], ["ts", "multimax_ts"]],
        );
    }
    for (l, kind) in c.layers.iter().enumerate() {
        let p = format!("layers.{l}");
        let at = format!("model.layers.{l}");
        push_table(
            &mut r,
            &format!("{p}.attn_hc"),
            &format!("{at}.self_attention_hyper_connection"),
            MHC,
        );
        push_table(
            &mut r,
            &format!("{p}.mlp_hc"),
            &format!("{at}.mlp_hyper_connection"),
            MHC,
        );
        r.push((format!("{p}.attn_norm"), format!("{at}.input_layernorm")));
        r.push((
            format!("{p}.mlp_norm"),
            format!("{at}.post_attention_layernorm"),
        ));
        let attn = format!("{at}.self_attn");
        match kind {
            Mixing::Hca => push_table(&mut r, &format!("{p}.hca"), &attn, HCA),
            Mixing::Mla => {
                push_table(&mut r, &format!("{p}.mla"), &attn, MLA);
                if c.index.is_some() {
                    push_table(
                        &mut r,
                        &format!("{p}.indexer"),
                        &format!("{attn}.core_attention.indexer"),
                        INDEXER,
                    );
                }
            }
        }
        if (l as u64) < c.dense_layers {
            push_table(&mut r, &format!("{p}.dense"), &format!("{at}.mlp"), MLP);
        } else {
            let shared_root = if mlp_shared.contains(&l) {
                "mlp"
            } else {
                "block_sparse_moe"
            };
            push_moe_rules(&mut r, &p, &at, rotated, shared_root);
        }
    }
    r
}
