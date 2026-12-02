//! Kimi-K3.1-Pro: hybrid KDA, gated NoPE MLA-DSA, Block AttnRes, Latent MoE.

use crate::shared::{Attend, Dense, NOPE, ROPE, ROTATION, Stack, Steps, cat, part, rows};
use tessera_trace::DimName::*;
use tessera_trace::{
    Act, Composite, DType, Dim, DimExpr, DimName, Embed, Graph, Kept, Linear, Linears, Mask, Model,
    Norm, PathSeg, Role, Size, Taps, Tensor, TensorType, Vector, Weights, pick, step_ports, tokens,
};

const Q_LATENT: DimName = DimName::named("QLatent");
const LATENT: DimName = DimName::named("Latent");
const DENSE_FFN: DimName = DimName::named("DenseFfn");
const SHARED_FFN: DimName = DimName::named("SharedFfn");
const ROUTED_HIDDEN: DimName = DimName::named("RoutedHidden");
const INDEX_HEADS: DimName = DimName::named("IndexHeads");
const INDEX_DIM: DimName = DimName::named("IndexDim");
const INDEX_KEEP: DimName = DimName::named("IndexKeep");
const WINDOW: DimName = DimName::named("Window");
const KDA_HIST: DimName = DimName::named("KdaHist");
const L2_EPS: f32 = 1e-6;

/// Token mixer kind per layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mixing {
    Kda,
    Mla,
}

/// DSA indexer shape for MLA layers.
#[derive(Clone, Copy, Debug)]
pub struct Index {
    pub heads: u64,
    pub dim: u64,
    pub keep: u64,
}

#[derive(Clone, Debug)]
pub struct Config {
    /// `ffn` is routed expert intermediate width.
    pub stack: Stack,
    pub dense_layers: u64,
    pub dense_ffn: u64,
    pub shared_ffn: u64,
    pub routed_hidden: u64,
    pub experts: u64,
    pub top_k: u64,
    pub route_scale: f32,
    pub q_latent: u64,
    pub latent: u64,
    pub nope: u64,
    pub rope: u64,
    pub index: Option<Index>,
    pub conv_window: u64,
    pub gate_lower_bound: f32,
    pub attn_res_block: u64,
    pub situ_beta: f32,
    pub situ_linear_beta: f32,
    pub layers: Vec<Mixing>,
    pub eps: f32,
}

impl Config {
    /// Kimi-K3.1-Pro at released sizes.
    pub fn kimi_k31(max_seqs: u64, max_context: u64) -> Self {
        let layers = (1..=93usize)
            .map(|n| {
                if n.is_multiple_of(4) || n == 93 {
                    Mixing::Mla
                } else {
                    Mixing::Kda
                }
            })
            .collect();
        Self {
            stack: Stack::sized([163_840, 7168, 93, 96, 128, 3072], max_seqs, max_context),
            dense_layers: 1,
            dense_ffn: 33_792,
            shared_ffn: 6144,
            routed_hidden: 3584,
            experts: 896,
            top_k: 16,
            route_scale: 1.0,
            q_latent: 1536,
            latent: 512,
            nope: 128,
            rope: 64,
            index: Some(Index {
                heads: 32,
                dim: 128,
                keep: 2048,
            }),
            conv_window: 4,
            gate_lower_bound: -5.0,
            attn_res_block: 12,
            situ_beta: 4.0,
            situ_linear_beta: 25.0,
            layers,
            eps: 1e-5,
        }
    }

    /// Four-layer test config covering KDA, MLA-DSA, AttnRes, Latent MoE.
    pub fn kimi_k31_small() -> Self {
        Self {
            // Unequal `head_dim < nope + rope` mirrors release MLA (`128 < 128 + 64`).
            stack: Stack::sized([64, 128, 4, 2, 16, 128], 4, 16),
            dense_ffn: 64,
            shared_ffn: 64,
            routed_hidden: 128,
            experts: 8,
            top_k: 2,
            q_latent: 32,
            latent: 32,
            nope: 16,
            rope: 16,
            index: Some(Index {
                heads: 2,
                dim: 32,
                keep: 4,
            }),
            attn_res_block: 2,
            layers: vec![Mixing::Kda, Mixing::Kda, Mixing::Kda, Mixing::Mla],
            ..Self::kimi_k31(4, 16)
        }
    }

    pub fn dims(&self) -> Vec<Dim> {
        let mut own = vec![
            (NOPE, self.nope),
            (ROPE, self.rope),
            (Q_LATENT, self.q_latent),
            (LATENT, self.latent),
            (DENSE_FFN, self.dense_ffn),
            (SHARED_FFN, self.shared_ffn),
            (ROUTED_HIDDEN, self.routed_hidden),
            (Experts, self.experts),
            (TopK, self.top_k),
            (WINDOW, self.conv_window),
            (KDA_HIST, self.conv_window.saturating_sub(1)),
        ];
        if let Some(i) = &self.index {
            own.extend([
                (INDEX_HEADS, i.heads),
                (INDEX_DIM, i.dim),
                (INDEX_KEEP, i.keep),
            ]);
        }
        self.stack.dims(&own)
    }
}

/// Block AttnRes scoring weights.
#[derive(Weights)]
pub struct AttnRes {
    #[shape(Hidden)]
    pub norm: Norm,
    #[shape(Hidden, 1)]
    pub proj: Linear,
}

/// Kimi Delta Attention with per-channel vector decay.
#[derive(Weights)]
pub struct Kda {
    #[shape(Hidden, Heads * HeadDim)]
    pub q: Linear,
    #[shape(Hidden, Heads * HeadDim)]
    pub k: Linear,
    #[shape(Hidden, Heads * HeadDim)]
    pub v: Linear,
    #[shape(Heads * HeadDim, WINDOW)]
    pub conv_q: Taps,
    #[shape(Heads * HeadDim, WINDOW)]
    pub conv_k: Taps,
    #[shape(Heads * HeadDim, WINDOW)]
    pub conv_v: Taps,
    #[shape(Hidden, HeadDim)]
    pub f_a: Linear,
    #[shape(HeadDim, Heads * HeadDim)]
    pub f_b: Linear,
    #[shape(Heads * HeadDim)]
    pub dt_bias: Vector,
    #[shape(Heads)]
    pub a_log: Vector,
    #[shape(Hidden, Heads)]
    pub b: Linear,
    #[shape(Hidden, Heads * HeadDim)]
    pub g: Linear,
    #[shape(HeadDim)]
    pub o_norm: Norm,
    #[shape(Heads * HeadDim, Hidden)]
    pub o: Linear,
}

/// Gated NoPE MLA attention.
#[derive(Weights)]
pub struct GatedMla {
    #[shape(Hidden, Q_LATENT)]
    pub q_a: Linear,
    #[shape(Q_LATENT)]
    pub q_norm: Norm,
    #[shape(Q_LATENT, Heads * (NOPE + ROPE))]
    pub q_b: Linear,
    #[shape(Hidden, LATENT + ROPE)]
    pub kv_a: Linear,
    #[shape(LATENT)]
    pub kv_norm: Norm,
    #[shape(LATENT, Heads * (NOPE + HeadDim))]
    pub kv_b: Linear,
    #[shape(Hidden, Heads * HeadDim)]
    pub g: Linear,
    #[shape(Heads * HeadDim, Hidden)]
    pub o: Linear,
}

/// NoPE DSA indexer for MLA layers.
#[derive(Weights)]
pub struct Indexer {
    #[shape(Q_LATENT, INDEX_HEADS * INDEX_DIM)]
    pub wq: Linear,
    #[shape(Hidden, INDEX_DIM)]
    pub wk: Linear,
    #[shape(INDEX_DIM)]
    pub k_norm: Norm,
    #[shape(INDEX_DIM)]
    pub k_bias: Vector,
    #[shape(Hidden, INDEX_HEADS)]
    pub weights: Linear,
}

/// Situ-gated MLP with gate, up, and down projections.
pub struct SituMlp<D: Dense = Linear> {
    pub gate: D,
    pub up: D,
    pub down: D,
}

impl<D: Dense> Weights for SituMlp<D> {
    fn declare(m: &Model, path: &mut Vec<PathSeg>, shape: &[DimExpr]) -> Self {
        let [inp, inner]: [DimExpr; 2] = match shape {
            [] => [Hidden.into(), DENSE_FFN.into()],
            [inp, inner] => [inp.clone(), inner.clone()],
            _ => panic!("{path:?}: SituMlp expects empty shape or [in, inner]"),
        };
        let wide = [inp.clone(), inner.clone()];
        let narrow = [inner, inp];
        Self {
            gate: part(m, path, "gate", &wide),
            up: part(m, path, "up", &wide),
            down: part(m, path, "down", &narrow),
        }
    }
}

pub(crate) fn situ_join(gate: Tensor, up: Tensor, beta: f32, linear_beta: f32) -> Tensor {
    // Rewrite sigmoid via tanh so zero maps to zero.
    let half = gate.scale(1.0 / beta).act(Act::Tanh).scale(0.5 * beta);
    let g = half.add(&half.mul(&gate.scale(0.5).act(Act::Tanh)));
    let u = if linear_beta > 0.0 {
        up.scale(1.0 / linear_beta)
            .act(Act::Tanh)
            .scale(linear_beta)
    } else {
        up
    };
    g.mul(&u)
}

impl<D: Dense> SituMlp<D> {
    fn eval(&self, c: &Config, h: &Tensor) -> Tensor {
        let inner = situ_join(
            self.gate.apply(h),
            self.up.apply(h),
            c.situ_beta,
            c.situ_linear_beta,
        );
        self.down.apply(&inner)
    }
}

/// Routed experts operating on `ROUTED_HIDDEN`.
pub trait LatentExperts: Weights {
    fn apply(&self, m: &Model, c: &Config, h: &Tensor, picks: [&Tensor; 2]) -> Tensor;
}

/// Plain matrices for latent routed experts.
#[derive(Weights)]
pub struct PlainExperts {
    #[shape(Experts, ROUTED_HIDDEN, Ffn)]
    pub gate: Linears,
    #[shape(Experts, ROUTED_HIDDEN, Ffn)]
    pub up: Linears,
    #[shape(Experts, Ffn, ROUTED_HIDDEN)]
    pub down: Linears,
}

impl LatentExperts for PlainExperts {
    fn apply(&self, m: &Model, c: &Config, h: &Tensor, [ids, gates]: [&Tensor; 2]) -> Tensor {
        let on = |set: &Linears, x: &Tensor| x.matmul_rows(&m.pick(set, ids));
        let inner = situ_join(
            on(&self.gate, h),
            on(&self.up, h),
            c.situ_beta,
            c.situ_linear_beta,
        );
        let picks = h.ty().rank() as u32 - 1;
        on(&self.down, &inner).mix(picks, gates)
    }
}

/// Coded experts between 128-channel Hadamard rotations.
#[derive(Weights)]
pub struct CodedExperts {
    #[shape(ROUTED_HIDDEN)]
    pub signs_in: Vector,
    #[shape(ROUTED_HIDDEN)]
    pub signs_out: Vector,
    #[shape(Experts, ROUTED_HIDDEN, Ffn)]
    pub gate: Linears,
    #[shape(Experts, ROUTED_HIDDEN)]
    pub gate_su: Embed,
    #[shape(Experts, Ffn)]
    pub gate_sv: Embed,
    #[shape(Experts, ROUTED_HIDDEN, Ffn)]
    pub up: Linears,
    #[shape(Experts, ROUTED_HIDDEN)]
    pub up_su: Embed,
    #[shape(Experts, Ffn)]
    pub up_sv: Embed,
    #[shape(Experts, Ffn, ROUTED_HIDDEN)]
    pub down: Linears,
    #[shape(Experts, Ffn)]
    pub down_su: Embed,
    #[shape(Experts, ROUTED_HIDDEN)]
    pub down_sv: Embed,
}

impl LatentExperts for CodedExperts {
    fn apply(&self, m: &Model, c: &Config, h: &Tensor, [ids, gates]: [&Tensor; 2]) -> Tensor {
        let picks = h.ty().rank() as u32 - 1;
        let lead = h.ty().shape.0[..picks as usize].to_vec();
        let one = lead
            .into_iter()
            .chain([DimExpr::Const(1), ROUTED_HIDDEN.into()]);
        let slots = h
            .mul_vector(&self.signs_in)
            .reshape(one.collect::<Vec<_>>())
            .expand(picks, TopK);
        let on = |x: &Tensor, codes: &Linears, [su, sv]: [&Embed; 2]| {
            let turned = x.mul(&m.embed(ids, su)).hadamard(ROTATION);
            let product = turned.matmul_rows(&m.pick(codes, ids));
            product.hadamard(ROTATION).mul(&m.embed(ids, sv))
        };
        let gate = on(&slots, &self.gate, [&self.gate_su, &self.gate_sv]);
        let up = on(&slots, &self.up, [&self.up_su, &self.up_sv]);
        let inner = situ_join(gate, up, c.situ_beta, c.situ_linear_beta);
        let out = on(&inner, &self.down, [&self.down_su, &self.down_sv]);
        out.mul_vector(&self.signs_out).mix(picks, gates)
    }
}

/// Latent MoE with down/up projections, routed norm, shared experts.
#[derive(Weights)]
pub struct MoeOf<E: LatentExperts> {
    #[shape(Hidden, Experts)]
    pub router: Linear,
    #[shape(Experts)]
    pub router_bias: Vector,
    #[shape(Hidden, ROUTED_HIDDEN)]
    pub down_proj: Linear,
    #[flatten]
    pub experts: E,
    #[shape(ROUTED_HIDDEN)]
    pub routed_norm: Norm,
    #[shape(ROUTED_HIDDEN, Hidden)]
    pub up_proj: Linear,
    #[shape(Hidden, SHARED_FFN)]
    pub shared: SituMlp,
}

pub type Moe = MoeOf<PlainExperts>;
pub type RotatedMoe = MoeOf<CodedExperts>;

/// Routed MoE block interface.
pub trait Routed: Weights {
    fn apply(&self, m: &Model, c: &Config, h: &Tensor) -> Tensor;
}

impl<E: LatentExperts> Routed for MoeOf<E> {
    fn apply(&self, m: &Model, c: &Config, h: &Tensor) -> Tensor {
        let scores = h.matmul(&self.router).act(Act::Sigmoid);
        let ids = scores.add_vector(&self.router_bias).top_k(TopK);
        let gates = scores.take(&ids).unit_sum().scale(c.route_scale);
        let latent = h.matmul(&self.down_proj);
        let routed = self
            .experts
            .apply(m, c, &latent, [&ids, &gates])
            .rms_norm(&self.routed_norm, c.eps)
            .matmul(&self.up_proj);
        routed.add(&self.shared.eval(c, h))
    }
}

/// Layer token mixer.
pub enum Mixer {
    Kda(Box<Kda>),
    Mla {
        attn: Box<GatedMla>,
        indexer: Option<Box<Indexer>>,
    },
}

/// Layer feed-forward block.
pub enum FfnBlock<R: Routed> {
    Dense(Box<SituMlp>),
    Moe(Box<R>),
}

/// One decoder layer's weights.
pub struct Layer<R: Routed> {
    pub attn_res: Option<AttnRes>,
    pub attn_norm: Norm,
    pub mixer: Mixer,
    pub mlp_res: Option<AttnRes>,
    pub mlp_norm: Norm,
    pub ffn: FfnBlock<R>,
}

/// Full Kimi-K3.1-Pro weights.
pub struct KimiK31<R: Routed> {
    pub embed: Embed,
    pub layers: Vec<Layer<R>>,
    pub out_res: Option<AttnRes>,
    pub norm: Norm,
    pub head: Linear,
}

impl<R: Routed> KimiK31<R> {
    pub fn declare(m: &Model, c: &Config) -> Self {
        let mut root = Vec::new();
        let embed = part(m, &mut root, "embed", &[Vocab.into(), Hidden.into()]);
        let use_res = c.attn_res_block > 0;
        let mut layers = Vec::with_capacity(c.layers.len());
        for (i, kind) in c.layers.iter().enumerate() {
            let mut path = vec![PathSeg::Field("layers".into()), PathSeg::Index(i as u32)];
            let attn_res = use_res.then(|| part(m, &mut path, "attn_res", &[]));
            let attn_norm = part(m, &mut path, "attn_norm", &[Hidden.into()]);
            let mixer = match kind {
                Mixing::Kda => Mixer::Kda(Box::new(part(m, &mut path, "kda", &[]))),
                Mixing::Mla => Mixer::Mla {
                    attn: Box::new(part(m, &mut path, "mla", &[])),
                    indexer: c
                        .index
                        .is_some()
                        .then(|| Box::new(part(m, &mut path, "indexer", &[]))),
                },
            };
            let mlp_res = use_res.then(|| part(m, &mut path, "mlp_res", &[]));
            let mlp_norm = part(m, &mut path, "mlp_norm", &[Hidden.into()]);
            let ffn = if (i as u64) < c.dense_layers {
                let shape = [Hidden.into(), DENSE_FFN.into()];
                FfnBlock::Dense(Box::new(part(m, &mut path, "dense", &shape)))
            } else {
                FfnBlock::Moe(Box::new(part(m, &mut path, "moe", &[])))
            };
            layers.push(Layer {
                attn_res,
                attn_norm,
                mixer,
                mlp_res,
                mlp_norm,
                ffn,
            });
        }
        let out_res = use_res.then(|| part(m, &mut root, "out_res", &[]));
        let norm = part(m, &mut root, "norm", &[Hidden.into()]);
        let head = part(m, &mut root, "head", &[Hidden.into(), Vocab.into()]);
        Self {
            embed,
            layers,
            out_res,
            norm,
            head,
        }
    }
}

/// Per-layer kept state for stepping.
enum LayerCache {
    Kda { conv: [Kept; 3], state: Kept },
    Mla { kv: Kept, index: Option<Kept> },
}

struct Pass<'a> {
    m: &'a Model,
    c: &'a Config,
    positions: &'a Tensor,
    step: Option<(&'a Tensor, Vec<LayerCache>)>,
}

impl Pass<'_> {
    fn lead(&self, rest: impl IntoIterator<Item = DimExpr>) -> Vec<DimExpr> {
        let lead = match self.step {
            Some(_) => vec![Rows.into()],
            None => rows([]),
        };
        lead.into_iter().chain(rest).collect()
    }

    fn attn_res_mix(
        &self,
        prefix: &Tensor,
        bank: &[Tensor],
        res: Option<&AttnRes>,
        out_norm: &Norm,
    ) -> Tensor {
        let Some(res) = res.filter(|_| !bank.is_empty()) else {
            return prefix.rms_norm(out_norm, self.c.eps);
        };
        let lead = self.lead([]);
        let cand_axis = lead.len() as u32;
        let col = cat(&lead, [Hidden.into(), 1u64.into()]);
        let mut iter = bank.iter().chain(std::iter::once(prefix));
        let first = iter
            .next()
            .expect("non-empty candidates")
            .reshape(col.clone());
        let stacked_t = iter.fold(first, |acc, t| acc.concat(&t.reshape(col.clone())));
        let mut swap: Vec<u32> = (0..cand_axis).collect();
        swap.extend([cand_axis + 1, cand_axis]);
        let v = stacked_t.permute(&swap);
        let n = (bank.len() + 1) as u64;
        let scores = v
            .rms_norm(&res.norm, self.c.eps)
            .matmul(&res.proj)
            .reshape(cat(&lead, [n.into()]));
        let probs = scores.softmax();
        v.mix(cand_axis, &probs).rms_norm(out_norm, self.c.eps)
    }

    fn kda(&self, l: usize, w: &Kda, h: &Tensor) -> Tensor {
        let (m, c) = (self.m, self.c);
        let step_cache = self.step.as_ref().map(|(slots, caches)| match &caches[l] {
            LayerCache::Kda { conv, state } => (conv, state, [*slots, self.positions]),
            LayerCache::Mla { .. } => panic!("expected KDA cache at layer {l}"),
        });
        let filter = |proj: &Linear, taps: &Taps, idx: usize| {
            let raw = h.matmul(proj);
            match step_cache {
                Some((conv, _, ids)) => raw.conv_rows(taps, 1, &conv[idx], ids),
                None => raw.conv(taps),
            }
            .act(Act::Silu)
            .reshape(self.lead([Heads.into(), HeadDim.into()]))
        };
        let q = filter(&w.q, &w.conv_q, 0);
        let k = filter(&w.k, &w.conv_k, 1);
        let v = filter(&w.v, &w.conv_v, 2);
        let width = c.stack.head_dim as f32;
        let q = q.rms(L2_EPS / width);
        let k = k.rms(L2_EPS / width).scale(width.sqrt().recip());
        let fb = h.matmul(&w.f_a).matmul(&w.f_b).add_vector(&w.dt_bias);
        let a_exp = w
            .a_log
            .stored()
            .act(Act::Exp)
            .reshape(vec![Heads.into(), 1u64.into()])
            .expand(1, HeadDim)
            .reshape(vec![Heads * HeadDim]);
        let decay = fb
            .mul(&a_exp)
            .act(Act::Sigmoid)
            .scale(c.gate_lower_bound)
            .reshape(self.lead([Heads.into(), HeadDim.into()]));
        let rate = h.matmul(&w.b).act(Act::Sigmoid);
        let out = match step_cache {
            Some((_, state, ids)) => {
                m.delta_rows(width.recip(), state, [&q, &k, &v], [&decay, &rate], ids)
            }
            None => m.delta(width.recip(), [&q, &k, &v], [&decay, &rate]),
        };
        let gate = h
            .matmul(&w.g)
            .reshape(self.lead([Heads.into(), HeadDim.into()]))
            .act(Act::Sigmoid);
        out.rms_norm(&w.o_norm, c.eps)
            .mul(&gate)
            .reshape(self.lead([Heads * HeadDim]))
            .matmul(&w.o)
    }

    fn pick_keys(&self, l: usize, w: &Indexer, qr: &Tensor, h: &Tensor, k_proj: Tensor) -> Tensor {
        let q = qr
            .matmul(&w.wq)
            .reshape(self.lead([INDEX_HEADS.into(), INDEX_DIM.into()]));
        let k = k_proj
            .center()
            .rms_norm(&w.k_norm, self.c.eps)
            .add_vector(&w.k_bias);
        let k = match &self.step {
            None => k,
            Some((slots, caches)) => match &caches[l] {
                LayerCache::Mla { index, .. } => {
                    let kept = index.as_ref().expect("an index cache");
                    k.append(kept, [*slots, self.positions]).gather(slots)
                }
                LayerCache::Kda { .. } => panic!("expected MLA cache at layer {l}"),
            },
        };
        let by_head = h
            .matmul(&w.weights)
            .reshape(self.lead([DimExpr::Const(1), INDEX_HEADS.into()]));
        score_index_keys(
            &q,
            &k,
            &by_head,
            &self.lead([]),
            self.positions,
            self.step.is_some(),
        )
    }

    fn mla(&self, l: usize, w: &GatedMla, ix: Option<&Indexer>, h: &Tensor) -> Tensor {
        let (m, c) = (self.m, self.c);
        let feature = self.lead([]).len() as u32;
        let shape = [Heads.into(), Heads.into(), HeadDim.into()];
        let heads = Attend::new(&w.o, self.lead([]), shape);
        let qa = h.matmul(&w.q_a);
        let kv = h.matmul(&w.kv_a);
        let idx_k = ix.map(|ix| h.matmul(&ix.wk));
        let qr = qa.rms_norm(&w.q_norm, c.eps);
        let keys = ix.map(|ix| self.pick_keys(l, ix, &qr, h, idx_k.expect("index k")));
        let q = heads.split(qr.matmul(&w.q_b), Heads, NOPE + ROPE);
        let head = feature + 1;
        let nope = q.slice(head, 0u64, NOPE);
        let q_pe = q.slice(head, NOPE, ROPE);
        let latent = kv.slice(feature, 0u64, LATENT).rms_norm(&w.kv_norm, c.eps);
        let shared = kv.slice(feature, LATENT, ROPE);
        let scale = 1.0 / ((c.nope + c.rope) as f32).sqrt();
        let out = match &self.step {
            None => {
                let q_all = nope.concat(&q_pe);
                let [k, v] = keys_values(c, w, &latent, &shared);
                let out = m.attend(Mask::Causal, scale, [&q_all, &k, &v], keys.as_ref());
                if c.nope + c.rope > c.stack.head_dim {
                    out.slice(3, 0u64, HeadDim)
                } else {
                    out
                }
            }
            Some((slots, caches)) => {
                let kv_kept = match &caches[l] {
                    LayerCache::Mla { kv, .. } => kv,
                    LayerCache::Kda { .. } => panic!("expected MLA cache at layer {l}"),
                };
                let by = [*slots, self.positions];
                let kv_row = latent
                    .concat(&shared)
                    .reshape(self.lead([DimExpr::Const(1), LATENT + ROPE]));
                let k = kv_row.append(kv_kept, by);
                absorbed(m, w, [&nope, &q_pe], &k, (scale, by), keys.as_ref())
            }
        };
        let gate = h
            .matmul(&w.g)
            .reshape(self.lead([Heads.into(), HeadDim.into()]))
            .act(Act::Sigmoid);
        heads.merge_in(out.mul(&gate)).matmul(&w.o)
    }

    fn logits<R: Routed>(&self, w: &KimiK31<R>, tokens: &Tensor) -> Tensor {
        let (m, c) = (self.m, self.c);
        let [logits] = m.composite(Composite::Model, || {
            let mut prefix = m.embed(tokens, &w.embed);
            let mut bank: Vec<Tensor> = Vec::new();
            for (l, layer) in w.layers.iter().enumerate() {
                let writes = c.attn_res_block > 0 && (l as u64).is_multiple_of(c.attn_res_block);
                let [next] = m.composite(Composite::Layer, || {
                    let x_attn = self.attn_res_mix(
                        &prefix,
                        &bank,
                        layer.attn_res.as_ref(),
                        &layer.attn_norm,
                    );
                    let mut p_mid: Option<Tensor> = if writes {
                        bank.push(prefix.clone());
                        None
                    } else {
                        Some(prefix.clone())
                    };
                    let [y_attn] = m.composite(Composite::Attention, || match &layer.mixer {
                        Mixer::Kda(kda) => [self.kda(l, kda, &x_attn)],
                        Mixer::Mla { attn, indexer } => {
                            [self.mla(l, attn, indexer.as_deref(), &x_attn)]
                        }
                    });
                    let p_mid = match p_mid.take() {
                        Some(p) => p.add(&y_attn),
                        None => y_attn,
                    };
                    let x_ffn =
                        self.attn_res_mix(&p_mid, &bank, layer.mlp_res.as_ref(), &layer.mlp_norm);
                    let [y_ffn] = match &layer.ffn {
                        FfnBlock::Dense(mlp) => {
                            m.composite(Composite::Mlp, || [mlp.eval(c, &x_ffn)])
                        }
                        FfnBlock::Moe(moe) => {
                            m.composite(Composite::Moe, || [moe.apply(m, c, &x_ffn)])
                        }
                    };
                    [p_mid.add(&y_ffn)]
                });
                prefix = next;
            }
            let final_h = self.attn_res_mix(&prefix, &bank, w.out_res.as_ref(), &w.norm);
            [final_h.matmul(&w.head)]
        });
        logits
    }
}

fn keys_values(c: &Config, w: &GatedMla, latent: &Tensor, shared: &Tensor) -> [Tensor; 2] {
    let per_head = latent
        .matmul(&w.kv_b)
        .reshape(rows([Heads.into(), NOPE + HeadDim]));
    let one = rows([DimExpr::Const(1), ROPE.into()]);
    let shared = shared.reshape(one).expand(2, Heads);
    let k = per_head.slice(3, 0u64, NOPE).concat(&shared);
    let v = per_head.slice(3, NOPE, HeadDim);
    let v = if c.nope + c.rope > c.stack.head_dim {
        let pad = c.nope + c.rope - c.stack.head_dim;
        v.concat(&k.slice(3, 0u64, pad).scale(0.0))
    } else {
        v
    };
    [k, v]
}

fn absorbed(
    m: &Model,
    w: &GatedMla,
    [nope, pe]: [&Tensor; 2],
    keys: &Tensor,
    (scale, by): (f32, [&Tensor; 2]),
    picked: Option<&Tensor>,
) -> Tensor {
    let set = || {
        w.kv_b
            .stored()
            .reshape(vec![Heads.into(), NOPE + HeadDim, LATENT.into()])
    };
    let swap = [1, 0, 2];
    let to_latent = set().slice(1, 0u64, NOPE).permute(&[0, 2, 1]);
    let q = nope.permute(&swap).matmul_rows(&to_latent).permute(&swap);
    let q = q.concat(pe);
    let out = m.attend_rows(Mask::Causal, scale, [&q, keys, keys], by, picked);
    let out = out.slice(2, 0u64, LATENT).permute(&swap);
    out.matmul_rows(&set().slice(1, NOPE, HeadDim))
        .permute(&swap)
}

pub(crate) fn score_index_keys(
    q: &Tensor,
    k: &Tensor,
    by_head: &Tensor,
    lead: &[DimExpr],
    positions: &Tensor,
    is_step: bool,
) -> Tensor {
    let hits = q.matmul_rows(k).act(Act::Relu);
    let rank = lead.len() as u32 + 2;
    let swap: Vec<u32> = (0..rank - 2).chain([rank - 1, rank - 2]).collect();
    let mut ctx_shape = lead.to_vec();
    ctx_shape.push(Context.into());
    let scores = hits.permute(&swap).matmul_rows(by_head).reshape(ctx_shape);
    let seen = if is_step {
        scores.causal(positions)
    } else {
        scores.mask(Mask::Causal)
    };
    seen.top_k(INDEX_KEEP)
}

/// Forward pass: tokens and positions `[Seqs, Context]` to logits.
pub fn forward<R: Routed>(
    m: &Model,
    c: &Config,
    w: &KimiK31<R>,
    tokens: &Tensor,
    positions: &Tensor,
) -> Tensor {
    let pass = Pass {
        m,
        c,
        positions,
        step: None,
    };
    pass.logits(w, tokens)
}

/// One forward entry: tokens and positions in, logits out.
pub fn program<R: Routed>(c: &Config) -> Graph {
    let m = Model::new(c.dims());
    let w: KimiK31<R> = KimiK31::declare(&m, c);
    let [tokens, positions] = tokens(&m);
    let logits = forward(&m, c, &w, &tokens, &positions);
    m.finish([(Role::Logits, &logits)])
}

/// One step entry: ragged rows in, tokens and logits out.
pub fn stepper<R: Routed>(c: &Config) -> Graph {
    let mut dims = c.dims();
    dims.push(Dim {
        name: Rows,
        size: Size::Bounded(c.stack.max_context),
    });
    let m = Model::new(dims);
    let w: KimiK31<R> = KimiK31::declare(&m, c);
    let ([tok, pos, slots], allowed) = step_ports(&m, c.stack.steps == Steps::Masked);
    let kv_ty = TensorType::new(rows([DimExpr::Const(1), LATENT + ROPE]), DType::F32);
    let idx_ty = TensorType::new(rows([INDEX_DIM.into()]), DType::F32);
    let conv_ty = TensorType::new(
        vec![Seqs.into(), KDA_HIST.into(), Heads * HeadDim],
        DType::F32,
    );
    let state_ty = TensorType::new([Seqs, Heads, HeadDim, HeadDim], DType::F32);
    let caches = c
        .layers
        .iter()
        .map(|kind| match kind {
            Mixing::Kda => LayerCache::Kda {
                conv: std::array::from_fn(|_| m.kept(conv_ty.clone())),
                state: m.kept(state_ty.clone()),
            },
            Mixing::Mla => LayerCache::Mla {
                kv: m.kept(kv_ty.clone()),
                index: c.index.is_some().then(|| m.kept(idx_ty.clone())),
            },
        })
        .collect();
    let pass = Pass {
        m: &m,
        c,
        positions: &pos,
        step: Some((&slots, caches)),
    };
    let logits = pass.logits(&w, &tok);
    pick(&m, &logits, allowed.as_ref(), None)
}

crate::preset::traced!(
    "kimi_k31",
    Config::kimi_k31_small,
    Config::kimi_k31,
    [RotatedMoe]
);
