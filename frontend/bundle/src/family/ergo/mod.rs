//! Amazon Ergo (`ergo`) directory loading, QKV split, and transposes.

#[cfg(test)]
mod ergo_test;

use crate::arch::{Arch, Ask, Built, Spot, arch, parse_keys, streamed};
use crate::family::mla::has_rotated_experts;
use crate::names::Rule;
use crate::parts::{Cut, Part, from_opened};
use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::path::Path;
use std::sync::Arc;
use tessera_checkpoint::{Error as CpError, Offer, Slice, Stored};
use tessera_engine::ergo::{
    Config, program, program_rotated, stepper, stepper_host_embed, stepper_rotated,
    stepper_rotated_host_embed,
};
use tessera_engine::{Filed, PleConfig};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;
type Read<T> = std::result::Result<T, CpError>;

arch!(
    "ergo",
    [Spot::Type("ergo"), Spot::Class("ErgoForCausalLM")],
    step: step,
    forward: forward,
    part: part,
    ple: ple,
);

fn parse_config(json: &str, [seqs, context]: [u64; 2]) -> Result<Config> {
    parse_keys(json, |keys| Config::read(keys, seqs, context))
}

fn open(dir: &Path, manifest: Option<&str>, c: &Config) -> Result<Box<dyn Offer>> {
    let inner = crate::offer(dir, manifest)?;
    let offer: Box<dyn Offer> = Box::new(ErgoOffer::new(inner, c));
    crate::permute::wrap_from_env(offer, c.experts as usize, c.dense_layers as usize)
}

const EMBED_STEMS: [&str; 2] = ["tok_embeddings", "model.embed_tokens"];

pub(crate) fn host_embed(
    dir: &Path,
    manifest: Option<&str>,
    user: &[Rule],
    cfg: &Config,
) -> Result<Option<PleConfig>> {
    if cfg.tied {
        return Ok(None);
    }
    let want = [cfg.stack.vocab as usize, cfg.stack.hidden as usize];
    crate::family::qwen35::host_embed_named(dir, manifest, user, &EMBED_STEMS, Some(want))
}

fn ple(ask: &Ask, _: &crate::Weights) -> Result<Option<PleConfig>> {
    let cfg = parse_config(ask.json, ask.sizes)?;
    host_embed(ask.dir, ask.manifest, ask.user, &cfg)
}

fn build(ask: &Ask, is_step: bool) -> Result<Built> {
    let cfg = parse_config(ask.json, ask.sizes)?;
    let offer = open(ask.dir, ask.manifest, &cfg)?;
    let slices = offer.slices();
    let hf = uses_hf_names(&slices);
    let mlp_shared = mlp_shared_layers(&slices, hf);
    let make = |c: &Config, rotated: bool| rules_with(c, rotated, hf, &mlp_shared);
    let hosted = is_step && host_embed(ask.dir, ask.manifest, ask.user, &cfg)?.is_some();
    let traces = match hosted {
        true => [
            program,
            stepper_host_embed,
            program_rotated,
            stepper_rotated_host_embed,
        ],
        false => [program, stepper, program_rotated, stepper_rotated],
    };
    streamed(offer, ask, is_step, cfg, |c| &mut c.stack, make, traces)
}

fn step(_: &Arch, ask: &Ask) -> Result<Built> {
    build(ask, true)
}

fn forward(_: &Arch, ask: &Ask) -> Result<Built> {
    build(ask, false)
}

fn part(_: &Arch, cut: &Cut) -> Result<Part> {
    let cfg = parse_config(cut.json, cut.sized(256))?;
    let layers = cfg.stack.layers;
    let slices = open(&cut.dir, cut.manifest, &cfg)?.slices();
    let hf = uses_hf_names(&slices);
    let mlp_shared = mlp_shared_layers(&slices, hf);
    let make = move |c: &Config, rotated: bool| rules_with(c, rotated, hf, &mlp_shared);
    let open_cfg = cfg.clone();
    from_opened(
        cut,
        cfg,
        layers,
        make,
        [stepper, stepper_rotated],
        move |dir, manifest| open(dir, manifest, &open_cfg),
    )
}

/// True when checkpoint uses Hugging Face Transformers `model.*` names.
fn uses_hf_names(slices: &[Slice]) -> bool {
    slices
        .iter()
        .any(|s| s.name.starts_with("model.layers.") || s.name == "model.embed_tokens.weight")
}

/// Layers whose shared experts live under `mlp.shared_experts`.
fn mlp_shared_layers(slices: &[Slice], hf: bool) -> HashSet<usize> {
    let prefix = if hf { "model.layers." } else { "layers." };
    slices
        .iter()
        .filter_map(|s| {
            let (layer, tail) = s.name.strip_prefix(prefix)?.split_once('.')?;
            tail.starts_with("mlp.shared_experts.")
                .then(|| layer.parse().ok())?
        })
        .collect()
}

/// Maps traced Ergo weights to checkpoint tensor stems.
pub fn rules(c: &Config, slices: &[Slice]) -> Vec<Rule> {
    let hf = uses_hf_names(slices);
    let mlp_shared = mlp_shared_layers(slices, hf);
    rules_with(c, has_rotated_experts(slices), hf, &mlp_shared)
}

fn rules_with(c: &Config, rotated: bool, hf: bool, mlp_shared: &HashSet<usize>) -> Vec<Rule> {
    let mut out = if hf {
        vec![
            ("embed".into(), "model.embed_tokens".into()),
            ("norm".into(), "model.norm".into()),
        ]
    } else {
        vec![
            ("embed".into(), "tok_embeddings".into()),
            ("norm".into(), "norm".into()),
        ]
    };
    if !c.tied {
        out.push(("head".into(), if hf { "lm_head" } else { "output" }.into()));
    }
    for l in 0..c.stack.layers as usize {
        let src = if hf {
            format!("model.layers.{l}")
        } else {
            format!("layers.{l}")
        };
        let attn = format!("attn.{l}");
        let fn_ = format!("ffn_norm.{l}");
        let pairs: &[(&str, &str)] = if hf {
            &[
                ("norm", "input_layernorm"),
                ("q", "self_attn.q_proj"),
                ("k", "self_attn.k_proj"),
                ("v", "self_attn.v_proj"),
                ("q_norm", "self_attn.q_norm"),
                ("k_norm", "self_attn.k_norm"),
                ("o", "self_attn.o_proj"),
                ("post_norm", "post_attention_layernorm"),
                ("resid", "attention_residual_gate"),
            ]
        } else {
            &[
                ("norm", "attention_norm"),
                ("q", "attention.wq"),
                ("k", "attention.wk"),
                ("v", "attention.wv"),
                ("q_norm", "attention.q_norm"),
                ("k_norm", "attention.k_norm"),
                ("o", "attention.wo"),
                ("post_norm", "post_attention_norm"),
                ("resid", "post_attention_residual.scale"),
            ]
        };
        for &(d, s) in pairs {
            out.push((format!("{attn}.{d}"), format!("{src}.{s}")));
        }
        let ffn_norms: &[(&str, &str)] = if hf {
            &[
                ("pre", "pre_feedforward_layernorm"),
                ("post", "post_feedforward_layernorm"),
                ("resid", "feedforward_residual_gate"),
            ]
        } else {
            &[
                ("pre", "ffn_norm"),
                ("post", "post_ffn_norm"),
                ("resid", "post_ffn_residual.scale"),
            ]
        };
        for &(d, s) in ffn_norms {
            out.push((format!("{fn_}.{d}"), format!("{src}.{s}")));
        }
        if (l as u64) < c.dense_layers {
            let dst = format!("dense.{l}");
            let (up, down) = if hf {
                ("mlp.up_proj", "mlp.down_proj")
            } else {
                ("feed_forward.up", "feed_forward.down")
            };
            out.push((format!("{dst}.up"), format!("{src}.{up}")));
            out.push((format!("{dst}.down"), format!("{src}.{down}")));
        } else {
            let dst = format!("moe.{}", l - c.dense_layers as usize);
            let common: &[(&str, &str)] = if hf {
                &[
                    ("router", "mlp.gate.linear"),
                    ("router_bias", "mlp.gate.e_score_correction_bias"),
                    ("expert_norm", "mlp.experts.post_expert_norm"),
                    ("shared_norm", "mlp.shared_experts.norm"),
                ]
            } else {
                &[
                    ("router", "feed_forward.gate_kernel"),
                    ("router_bias", "feed_forward.router_bias"),
                    ("expert_norm", "feed_forward.expert_output_norm.scale"),
                    (
                        "shared_norm",
                        "feed_forward.shared_expert_output_norm.scale",
                    ),
                ]
            };
            for &(d, s) in common {
                out.push((format!("{dst}.{d}"), format!("{src}.{s}")));
            }
            let (s_up, s_down) = if hf || mlp_shared.contains(&l) {
                ("mlp.shared_experts.up_proj", "mlp.shared_experts.down_proj")
            } else {
                (
                    "feed_forward.shared_up_proj",
                    "feed_forward.shared_down_proj",
                )
            };
            out.push((format!("{dst}.shared_up"), format!("{src}.{s_up}")));
            out.push((format!("{dst}.shared_down"), format!("{src}.{s_down}")));
            if rotated {
                for side in ["signs_in", "signs_out"] {
                    out.push((format!("{dst}.{side}"), format!("{src}.mlp.experts.{side}")));
                }
                for f in ["up", "down"] {
                    out.push((format!("{dst}.{f}"), format!("{src}.mlp.experts.{f}")));
                    for end in ["su", "sv"] {
                        out.push((
                            format!("{dst}.{f}_{end}"),
                            format!("{src}.mlp.experts.{f}.{end}"),
                        ));
                    }
                }
            } else {
                let (up, down) = if hf {
                    ("mlp.experts.up_proj", "mlp.experts.down_proj")
                } else {
                    ("feed_forward.up_proj", "feed_forward.down_proj")
                };
                out.push((format!("{dst}.up"), format!("{src}.{up}")));
                out.push((format!("{dst}.down"), format!("{src}.{down}")));
            }
        }
    }
    out
}

/// Virtual row slice from a fused QKV projection matrix.
struct QkvPart {
    src: String,
    off: usize,
    len: usize,
    total: usize,
    cols: usize,
    stored: Stored,
}

/// Matrix stored as `[.., in, out]` that needs last-two-axis transpose.
#[derive(Clone, Copy)]
struct Swap {
    /// Leading count: `1` for 2D, `experts` for 3D.
    outer: usize,
    /// Original rows (`in`) and cols (`out`).
    rows: usize,
    cols: usize,
    /// Bytes per element (`2` for bf16/f16, `4` for f32).
    elem: usize,
}

fn plain_elem(stored: Stored) -> Option<usize> {
    match stored {
        Stored::Form(f) if matches!(f.name(), "bf16" | "f16") => Some(2),
        Stored::Form(f) if f.name() == "f32" => Some(4),
        _ => None,
    }
}

fn needs_swap(s: &Slice) -> Option<Swap> {
    let elem = plain_elem(s.stored)?;
    let n = s.name.as_str();
    let bare = n.strip_suffix(".weight").unwrap_or(n);
    match s.shape.as_slice() {
        [r, c]
            if n.ends_with(".feed_forward.gate_kernel")
                || n.ends_with(".feed_forward.shared_up_proj")
                || n.ends_with(".feed_forward.shared_down_proj") =>
        {
            Some(Swap {
                outer: 1,
                rows: *r,
                cols: *c,
                elem,
            })
        }
        [e, r, c]
            if bare.ends_with(".feed_forward.up_proj")
                || bare.ends_with(".feed_forward.down_proj")
                || bare.ends_with(".mlp.experts.up_proj")
                || bare.ends_with(".mlp.experts.down_proj") =>
        {
            Some(Swap {
                outer: *e,
                rows: *r,
                cols: *c,
                elem,
            })
        }
        _ => None,
    }
}

fn swap_bytes(raw: &[u8], outer: usize, rows: usize, cols: usize, elem: usize) -> Vec<u8> {
    let mat = rows * cols * elem;
    let mut out = vec![0u8; outer * mat];
    for e in 0..outer {
        let src = &raw[e * mat..(e + 1) * mat];
        let dst = &mut out[e * mat..(e + 1) * mat];
        for r in 0..rows {
            for c in 0..cols {
                let from = (r * cols + c) * elem;
                let to = (c * rows + r) * elem;
                dst[to..to + elem].copy_from_slice(&src[from..from + elem]);
            }
        }
    }
    out
}

fn swap_floats(raw: &[f32], outer: usize, rows: usize, cols: usize) -> Vec<f32> {
    let mat = rows * cols;
    let mut out = vec![0.0f32; outer * mat];
    for e in 0..outer {
        let src = &raw[e * mat..(e + 1) * mat];
        let dst = &mut out[e * mat..(e + 1) * mat];
        for r in 0..rows {
            for c in 0..cols {
                dst[c * rows + r] = src[r * cols + c];
            }
        }
    }
    out
}

use crate::permute::check_range;

/// Adapts Ergo checkpoints: splits `wqkv`, transposes `(in, out)` weights.
pub(crate) struct ErgoOffer {
    inner: Box<dyn Offer>,
    slices: Vec<Slice>,
    qkv: HashMap<String, QkvPart>,
    swaps: HashMap<String, Swap>,
}

impl ErgoOffer {
    pub(crate) fn new(inner: Box<dyn Offer>, c: &Config) -> Self {
        let q = (c.stack.heads * c.stack.head_dim) as usize;
        let kv = (c.kv_heads * c.stack.head_dim) as usize;
        let total = q + 2 * kv;
        let mut slices = Vec::new();
        let mut qkv = HashMap::new();
        let mut swaps = HashMap::new();
        for mut s in inner.slices() {
            let split_kind = if s.name.ends_with(".attention.wqkv.weight") {
                Some((".wqkv.weight", [".wq.weight", ".wk.weight", ".wv.weight"]))
            } else if s.name.ends_with(".self_attn.qkv_proj.weight") {
                Some((
                    ".qkv_proj.weight",
                    [".q_proj.weight", ".k_proj.weight", ".v_proj.weight"],
                ))
            } else {
                None
            };
            if let Some((suffix, outs)) = split_kind
                && s.shape.len() == 2
                && s.shape[0] == total
            {
                let stem = &s.name[..s.name.len() - suffix.len()];
                let cols = s.shape[1];
                let ranges = [(0, q), (q, kv), (q + kv, kv)];
                for (suf, (off, len)) in outs.into_iter().zip(ranges) {
                    let vname = format!("{stem}{suf}");
                    qkv.insert(
                        vname.clone(),
                        QkvPart {
                            src: s.name.clone(),
                            off,
                            len,
                            total,
                            cols,
                            stored: s.stored,
                        },
                    );
                    slices.push(Slice {
                        name: vname,
                        shape: vec![len, cols],
                        stored: s.stored,
                    });
                }
                continue;
            }
            if let Some(sw) = needs_swap(&s) {
                s.shape = if sw.outer > 1 {
                    vec![sw.outer, sw.cols, sw.rows]
                } else {
                    vec![sw.cols, sw.rows]
                };
                swaps.insert(s.name.clone(), sw);
            }
            slices.push(s);
        }
        Self {
            inner,
            slices,
            qkv,
            swaps,
        }
    }

    fn slice_qkv(&self, p: &QkvPart, first: usize, count: usize) -> Read<Vec<u8>> {
        match self.inner.packed_rows(&p.src, (first, count)) {
            Ok(rows) => return Ok(rows),
            Err(CpError::DType(_)) => {}
            Err(e) => return Err(e),
        }
        let raw = self.inner.packed(&p.src)?;
        let Stored::Form(form) = p.stored else {
            return Err(CpError::DType(format!("{} has non-form storage", p.src)));
        };
        form.share(&raw, [1, p.total, p.cols], [first, count])
            .ok_or_else(|| CpError::Format(format!("{} rows {first}..+{count} cut blocks", p.src)))
    }

    fn swap_packed(&self, name: &str, sw: Swap, rows: Option<(usize, usize)>) -> Read<Vec<u8>> {
        if sw.outer > 1 {
            let (first, count) = match rows {
                Some(r) => check_range(name, r, sw.outer)?,
                None => (0, sw.outer),
            };
            let raw = match rows {
                Some(_) => match self.inner.packed_rows(name, (first, count)) {
                    Ok(bytes) => bytes,
                    Err(CpError::DType(_)) => {
                        let all = self.inner.packed(name)?;
                        let mat = sw.rows * sw.cols * sw.elem;
                        all[first * mat..(first + count) * mat].to_vec()
                    }
                    Err(e) => return Err(e),
                },
                None => self.inner.packed(name)?,
            };
            return Ok(swap_bytes(&raw, count, sw.rows, sw.cols, sw.elem));
        }
        let raw = self.inner.packed(name)?;
        let full = swap_bytes(&raw, 1, sw.rows, sw.cols, sw.elem);
        let Some(r) = rows else {
            return Ok(full);
        };
        let (first, count) = check_range(name, r, sw.cols)?;
        let row_bytes = sw.rows * sw.elem;
        Ok(full[first * row_bytes..(first + count) * row_bytes].to_vec())
    }
}

impl Offer for ErgoOffer {
    fn slices(&self) -> Vec<Slice> {
        self.slices.clone()
    }

    fn floats(&self, name: &str) -> Read<Vec<f32>> {
        if let Some(p) = self.qkv.get(name) {
            let all = self.inner.floats(&p.src)?;
            let start = p.off * p.cols;
            let end = (p.off + p.len) * p.cols;
            return Ok(all[start..end].to_vec());
        }
        let v = self.inner.floats(name)?;
        Ok(match self.swaps.get(name) {
            Some(&sw) => swap_floats(&v, sw.outer, sw.rows, sw.cols),
            None => v,
        })
    }

    fn packed(&self, name: &str) -> Read<Vec<u8>> {
        if let Some(p) = self.qkv.get(name) {
            return self.slice_qkv(p, p.off, p.len);
        }
        if let Some(&sw) = self.swaps.get(name) {
            return self.swap_packed(name, sw, None);
        }
        self.inner.packed(name)
    }

    fn i64s(&self, name: &str) -> Read<Vec<i64>> {
        self.inner.i64s(name)
    }

    fn filed(&self, name: &str) -> Option<Arc<dyn Filed>> {
        if self.qkv.contains_key(name) || self.swaps.contains_key(name) {
            return None;
        }
        self.inner.filed(name)
    }

    fn packed_rows(&self, name: &str, rows: (usize, usize)) -> Read<Vec<u8>> {
        if let Some(p) = self.qkv.get(name) {
            let (first, count) = check_range(name, rows, p.len)?;
            return self.slice_qkv(p, p.off + first, count);
        }
        if let Some(&sw) = self.swaps.get(name) {
            return self.swap_packed(name, sw, Some(rows));
        }
        self.inner.packed_rows(name, rows)
    }

    fn packed_share(&self, name: &str, rows: (usize, usize)) -> Read<Vec<u8>> {
        if let Some(p) = self.qkv.get(name) {
            let (first, count) = check_range(name, rows, p.len)?;
            return self.slice_qkv(p, p.off + first, count);
        }
        if let Some(&sw) = self.swaps.get(name) {
            return self.swap_packed(name, sw, Some(rows));
        }
        self.inner.packed_share(name, rows)
    }

    fn packed_axis(&self, name: &str, axis: u32, range: (usize, usize)) -> Read<Vec<u8>> {
        if axis == 0 {
            return self.packed_share(name, range);
        }
        if self.qkv.contains_key(name) || self.swaps.contains_key(name) {
            return self.packed(name);
        }
        self.inner.packed_axis(name, axis, range)
    }

    fn packed_axes(
        &self,
        name: &str,
        axis0: (usize, usize),
        inner: (u32, usize, usize),
    ) -> Read<Vec<u8>> {
        if self.qkv.contains_key(name) || self.swaps.contains_key(name) {
            return self.packed(name);
        }
        self.inner.packed_axes(name, axis0, inner)
    }

    fn origin(&self) -> Option<String> {
        self.inner.origin()
    }

    fn notes(&self) -> Vec<String> {
        self.inner.notes()
    }

    fn mixed_widths(&self, name: &str) -> Option<Vec<u32>> {
        self.inner.mixed_widths(name)
    }
}
