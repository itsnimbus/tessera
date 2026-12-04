//! Qwen4 (`qwen4` / `qwen4_exp`): HC, PLE, GDN, QSA, dense or MoE.

mod config;

pub use config::{Config, Index, Ple, mtp_config, mtp_tap_layer};

use crate::qwen35::{
    DeltaNet, Full, KEY_DIM, KEY_HEADS, L2_EPS, Mixing, VALUE_DIM, VALUE_HEADS, norm, rotate_head,
};
use config::{
    GDN_HIST, HC, HC_RANK, INDEX_BLOCK_DIM, INDEX_DIM, INDEX_HEADS, INDEX_NOPE, PLE_DIM, PLE_HIST,
    PLE_LAYERS, PLE_WINDOW, SHARED_FFN,
};
use tessera_models_core::shared::{
    Attend, CalibTaps, CodedExperts, ExpertSet, NOPE, PlainExperts, Steps, Swiglu, TapSink,
    base_step_ports, cat, hc_post, part, port, push_visual, routed_calib, rows, step_ports_vis,
    swiglu_tapped,
};
use tessera_trace::DimName::*;
use tessera_trace::{
    Act, CalibTap, Composite, DType, Dim, DimExpr, Embed, EntryKind, Graph, Kept, Linear, Mask,
    Model, PathSeg, Qsa, QsaMrope, Role, Size, Taps, Tensor, TensorType, Vector, Weights, pick,
};

/// Grouped zero-centered RMSNorm over `[..lead, HC, Hidden]`, flattened.
fn grouped_norm(x: &Tensor, gain: &Vector, lead: &[DimExpr], eps: f32) -> Tensor {
    let r = x.rms(eps).reshape(cat(lead, [HC * Hidden]));
    r.add(&r.mul_vector(gain))
}

/// Final hyper-connection mixer collapsing streams to one residual.
#[derive(Weights)]
struct FinalMixer {
    #[shape(HC * Hidden)]
    norm: Vector,
    #[shape(HC * Hidden, HC_RANK)]
    down: Linear,
    #[shape(HC_RANK, HC * Hidden)]
    up: Linear,
}

impl FinalMixer {
    fn mix(&self, hn: &Tensor, lead: &[DimExpr], inv_hc: f32) -> Tensor {
        let mix_w = hn
            .matmul(&self.down)
            .scale(inv_hc)
            .act(Act::Silu)
            .matmul(&self.up)
            .act(Act::Sigmoid);
        hn.mul(&mix_w)
            .reshape(cat(lead, [HC.into(), Hidden.into()]))
            .mean(lead.len() as u32)
    }

    fn apply(&self, hyper: &Tensor, lead: &[DimExpr], hc_count: u64, eps: f32) -> Tensor {
        let hn = grouped_norm(hyper, &self.norm, lead, eps);
        self.mix(&hn, lead, (hc_count as f32).recip())
    }
}

/// Low-rank multi-stream hyper-connection with residual injection.
#[derive(Weights)]
struct HyperConn {
    #[flatten]
    mix: FinalMixer,
    #[shape(HC * Hidden, HC)]
    inject: Linear,
}

impl HyperConn {
    fn pre(&self, hyper: &Tensor, lead: &[DimExpr], hc_count: u64, eps: f32) -> [Tensor; 2] {
        let inv_hc = (hc_count as f32).recip();
        let hn = grouped_norm(hyper, &self.mix.norm, lead, eps);
        let inj = hn
            .matmul(&self.inject)
            .scale(inv_hc)
            .act(Act::Sigmoid)
            .scale(2.0);
        [self.mix.mix(&hn, lead, inv_hc), inj]
    }
}

/// Per-layer n-gram embedding block injected before layer attention.
#[derive(Weights)]
struct PleBlock {
    #[shape(PLE_DIM, HC * Hidden)]
    key_proj: Linear,
    #[shape(PLE_DIM, Hidden)]
    value_proj: Linear,
    #[shape(HC * Hidden, PLE_WINDOW)]
    conv: Taps,
    #[shape(HC * Hidden)]
    norm_key: Vector,
    #[shape(HC * Hidden)]
    norm_query: Vector,
    #[shape(HC * Hidden)]
    norm_conv: Vector,
}

impl PleBlock {
    fn apply(
        &self,
        c: &Config,
        hyper: &Tensor,
        ple: &Tensor,
        lead: &[DimExpr],
        step: Option<(&Kept, [&Tensor; 2])>,
    ) -> Tensor {
        let axis = lead.len() as u32;
        let p = c.ple.as_ref().expect("ple configured");
        let hc_shape = cat(lead, [HC.into(), Hidden.into()]);
        let key_raw = ple.matmul(&self.key_proj).reshape(hc_shape.clone());
        let key_n = grouped_norm(&key_raw, &self.norm_key, lead, c.eps).reshape(hc_shape.clone());
        let q_n = grouped_norm(hyper, &self.norm_query, lead, c.eps).reshape(hc_shape.clone());
        let val = ple.matmul(&self.value_proj);
        let dot = key_n
            .mul(&q_n)
            .mean(axis + 1)
            .scale((c.stack.hidden as f32).sqrt());
        let gate = dot.act(Act::SignedSqrt).act(Act::Sigmoid);
        let val_exp = val
            .reshape(cat(lead, [1u64.into(), Hidden.into()]))
            .expand(axis, HC);
        let gate_exp = gate
            .reshape(cat(lead, [HC.into(), 1u64.into()]))
            .expand(axis + 1, Hidden);
        let gv = val_exp.mul(&gate_exp);
        let gv_n = grouped_norm(&gv, &self.norm_conv, lead, c.eps);
        let conv = match step {
            Some((state, ids)) => gv_n.conv_rows(&self.conv, p.dilation, state, ids),
            None => gv_n.conv_dilated(&self.conv, p.dilation),
        };
        let conv = conv.act(Act::Silu).reshape(hc_shape);
        hyper.add(&gv).add(&conv)
    }
}

/// QSA indexer weights for one full-attention layer.
#[derive(Weights)]
struct QsaIndexer {
    #[shape(Hidden, (INDEX_HEADS + 1) * INDEX_DIM)]
    qk: Linear,
    #[shape(INDEX_DIM)]
    q_norm: Vector,
    #[shape(INDEX_DIM)]
    k_norm: Vector,
}

/// Gated GQA attention with optional QSA block indexer.
struct FullAttn {
    full: Full,
    indexer: Option<QsaIndexer>,
}

struct Pass<'a> {
    m: &'a Model,
    c: &'a Config,
    pos: &'a Tensor,
    mrope: Option<(&'a Tensor, Option<&'a Tensor>)>,
    lead: &'a [DimExpr],
}

impl Pass<'_> {
    fn rot(&self, t: Tensor, nope: Option<tessera_trace::DimName>) -> Tensor {
        let mr = self
            .mrope
            .map(|(r, _)| (r, self.c.mrope_section, self.c.mrope_interleaved));
        rotate_head(t, self.pos, mr, self.c.rope_theta, nope)
    }
    fn pick_qsa(
        &self,
        ix: &QsaIndexer,
        h: &Tensor,
        step: Option<(&Kept, Option<&Kept>, &Tensor)>,
    ) -> Tensor {
        let (c, cfg) = (self.c, self.c.qsa.expect("qsa configured"));
        let axis = self.lead.len() as u32;
        let q_width = INDEX_HEADS * INDEX_DIM;
        let qk = h.matmul(&ix.qk);
        let q_raw = qk
            .slice(axis, 0u64, q_width.clone())
            .reshape(cat(self.lead, [INDEX_HEADS.into(), INDEX_DIM.into()]));
        let qn = norm(&q_raw, &ix.q_norm, c.eps);
        let q_idx = match c.rotary {
            0 => qn,
            _ => self.rot(qn, (c.rotary < cfg.head_dim).then_some(INDEX_NOPE)),
        };
        let k_raw = qk.slice(axis, q_width, INDEX_DIM);
        let mr_keys = self.mrope.and_then(|(_, k)| k).filter(|_| c.rotary > 0);
        let op = Qsa {
            compress: cfg.compress as u32,
            budget: cfg.budget as u32,
            rotary: c.rotary as u32,
            theta: c.rope_theta,
            eps: c.eps,
            ragged: false,
            mrope: mr_keys.map(|_| QsaMrope {
                sections: c.mrope_section,
                interleaved: c.mrope_interleaved,
            }),
            block_cache: None,
        };
        let kn = ix.k_norm.stored();
        let Some((idx_kept, blk_kept, slots)) = step else {
            return self.m.qsa_mrope(op, [&q_idx, &k_raw, kn], mr_keys);
        };
        let by = [slots, self.pos];
        let k_app = k_raw.append(idx_kept, by);
        match blk_kept {
            Some(bk) => self
                .m
                .qsa_rows_mrope_cached(op, [&q_idx, &k_app, kn], by, mr_keys, bk),
            None => self.m.qsa_rows_mrope(op, [&q_idx, &k_app, kn], by, mr_keys),
        }
    }

    #[allow(clippy::type_complexity)]
    fn full(
        &self,
        a: &FullAttn,
        h: &Tensor,
        step: Option<(&Kept, &Kept, Option<&Kept>, Option<&Kept>, &Tensor)>,
    ) -> Tensor {
        let (f, c) = (&a.full, self.c);
        let picked = a.indexer.as_ref().map(|ix| {
            self.pick_qsa(
                ix,
                h,
                step.map(|(_, _, ik, bk, sl)| (ik.expect("qsa index"), bk, sl)),
            )
        });
        let heads = Attend::new(
            &f.o,
            self.lead.to_vec(),
            [Heads.into(), KvHeads.into(), HeadDim.into()],
        );
        let both = heads.split(h.matmul(&f.q), Heads, HeadDim * 2u64);
        let last = both.ty().rank() as u32 - 1;
        let q = norm(&both.slice(last, 0u64, HeadDim), &f.q_norm, c.eps);
        let gate = both.slice(last, HeadDim, HeadDim).act(Act::Sigmoid);
        let k = norm(
            &heads.split(h.matmul(&f.k), KvHeads, HeadDim),
            &f.k_norm,
            c.eps,
        );
        let v = heads.split(h.matmul(&f.v), KvHeads, HeadDim);
        let nope = c.partial().then_some(NOPE);
        let (q, k) = (self.rot(q, nope), self.rot(k, nope));
        let scale = 1.0 / (c.stack.head_dim as f32).sqrt();
        let out = match step {
            Some((k_kept, v_kept, _, _, slots)) => {
                let by = [slots, self.pos];
                let (k, v) = (k.append(k_kept, by), v.append(v_kept, by));
                self.m
                    .attend_rows(Mask::Causal, scale, [&q, &k, &v], by, picked.as_ref())
            }
            None => self
                .m
                .attend(Mask::Causal, scale, [&q, &k, &v], picked.as_ref()),
        };
        heads.merge(out.mul(&gate))
    }

    fn gdn(&self, d: &DeltaNet, h: &Tensor, step: Option<(&[Kept; 4], &Tensor)>) -> Tensor {
        let (c, lead) = (self.c, self.lead);
        let (q_raw, k_raw, v_raw) = (h.matmul(&d.q), h.matmul(&d.k), h.matmul(&d.v));
        let (q_m, k_m, v_m) = match step {
            Some(([cq, ck, cv, _], sl)) => {
                let ids = [sl, self.pos];
                (
                    q_raw.conv_rows(&d.conv_q, 1, cq, ids).act(Act::Silu),
                    k_raw.conv_rows(&d.conv_k, 1, ck, ids).act(Act::Silu),
                    v_raw.conv_rows(&d.conv_v, 1, cv, ids).act(Act::Silu),
                )
            }
            None => (
                q_raw.conv(&d.conv_q).act(Act::Silu),
                k_raw.conv(&d.conv_k).act(Act::Silu),
                v_raw.conv(&d.conv_v).act(Act::Silu),
            ),
        };
        let key = [KEY_HEADS.into(), KEY_DIM.into()];
        let val = [VALUE_HEADS.into(), VALUE_DIM.into()];
        let width = c.linear.key_dim as f32;
        let q = q_m.reshape(cat(lead, key.clone())).rms(L2_EPS / width);
        let k = k_m
            .reshape(cat(lead, key))
            .rms(L2_EPS / width)
            .scale(width.sqrt().recip());
        let v = v_m.reshape(cat(lead, val.clone()));
        let decay = h
            .matmul(&d.a)
            .add_vector(&d.dt_bias)
            .act(Act::Softplus)
            .mul(&d.a_log.stored().act(Act::Exp))
            .scale(-1.0);
        let rate = h.matmul(&d.b).act(Act::Sigmoid);
        let out = match step {
            Some(([_, _, _, st], sl)) => self.m.delta_rows(
                width.recip(),
                st,
                [&q, &k, &v],
                [&decay, &rate],
                [sl, self.pos],
            ),
            None => self.m.delta(width.recip(), [&q, &k, &v], [&decay, &rate]),
        };
        let z = h.matmul(&d.z).reshape(cat(lead, val));
        let gated = out.rms_norm(&d.norm, c.eps).mul(&z.act(c.gate_act));
        gated
            .reshape(cat(lead, [VALUE_HEADS * VALUE_DIM]))
            .matmul(&d.out)
    }
}

/// Shared expert MLP with scalar sigmoid output gate.
#[derive(Weights)]
struct SharedMlp {
    #[shape(Hidden, SHARED_FFN)]
    gate: Linear,
    #[shape(Hidden, SHARED_FFN)]
    up: Linear,
    #[shape(SHARED_FFN, Hidden)]
    down: Linear,
    #[shape(Hidden, 1)]
    scale: Linear,
}

impl SharedMlp {
    fn apply_tapped(&self, h: &Tensor) -> [Tensor; 2] {
        let last = h.ty().rank() as u32 - 1;
        let g = h.matmul(&self.scale).act(Act::Sigmoid).expand(last, Hidden);
        let [out, inner] = swiglu_tapped(h, [&self.gate, &self.up, &self.down]);
        [out.mul(&g), inner]
    }
}

/// Softmax top-k router, optionally normalized over selected experts.
fn route(router: &Linear, h: &Tensor, norm_topk_prob: bool) -> [Tensor; 2] {
    let probs = h.matmul(router).softmax();
    let ids = probs.top_k(TopK);
    let mut gates = probs.take(&ids);
    if norm_topk_prob {
        gates = gates.unit_sum();
    }
    [ids, gates]
}

/// A layer's feed-forward block (dense MLP or routed MoE).
pub trait Routed: Weights {
    /// Weight path segment under each layer.
    const FIELD: &'static str;
    /// Composite region kind for this block.
    const KIND: Composite;

    /// The block's output, recording calibration taps in `taps`.
    fn apply_calib(&self, m: &Model, c: &Config, h: &Tensor, taps: &CalibTaps) -> Tensor;

    /// Rotates a tap into this layer's input gauge, when present.
    fn tap_gauge(&self, h: &Tensor) -> Tensor {
        h.clone()
    }
}

/// Dense SwiGLU feed-forward block.
#[derive(Weights)]
pub struct DenseMlp {
    #[flatten]
    pub mlp: Swiglu,
}

impl Routed for DenseMlp {
    const FIELD: &'static str = "mlp";
    const KIND: Composite = Composite::Mlp;

    fn apply_calib(&self, _: &Model, _: &Config, h: &Tensor, taps: &CalibTaps) -> Tensor {
        let [out, inner] = self.mlp.eval_tapped(h);
        taps.note(CalibTap::DenseDownIn, &inner);
        out
    }
}

/// Routed experts stored as `E`, plus gated shared expert.
#[derive(Weights)]
pub struct MoeOf<E: ExpertSet> {
    #[shape(Hidden, Experts)]
    router: Linear,
    #[flatten]
    experts: E,
    shared: SharedMlp,
}

pub type Moe = MoeOf<PlainExperts>;
pub type RotatedMoe = MoeOf<CodedExperts>;

impl<E: ExpertSet> Routed for MoeOf<E> {
    const FIELD: &'static str = "moe";
    const KIND: Composite = Composite::Moe;

    fn apply_calib(&self, m: &Model, c: &Config, h: &Tensor, taps: &CalibTaps) -> Tensor {
        let picks = route(&self.router, h, c.norm_topk_prob);
        let shared = || self.shared.apply_tapped(h);
        routed_calib(m, &self.experts, h, picks, shared, taps)
    }

    fn tap_gauge(&self, h: &Tensor) -> Tensor {
        self.experts.tap_gauge(h)
    }
}

enum Mixer {
    Linear(Box<DeltaNet>),
    Full(Box<FullAttn>),
}

struct Layer<R: Routed> {
    ple: Option<PleBlock>,
    attn_hc: HyperConn,
    mixer: Mixer,
    mlp_hc: HyperConn,
    ffn: R,
}

struct Qwen4Exp<R: Routed> {
    embed: Embed,
    layers: Vec<Layer<R>>,
    final_hc: FinalMixer,
    head: Option<Embed>,
}

impl<R: Routed> Qwen4Exp<R> {
    fn declare(m: &Model, c: &Config) -> Self {
        let shape = [Vocab.into(), Hidden.into()];
        let embed = part(m, &mut Vec::new(), "embed", &shape);
        let mut layers = Vec::with_capacity(c.layers.len());
        for (i, kind) in c.layers.iter().enumerate() {
            let mut path = vec![PathSeg::Field("layers".into()), PathSeg::Index(i as u32)];
            let ple = c.ple_slot(i).map(|_| part(m, &mut path, "ple", &[]));
            let attn_hc = part(m, &mut path, "attn_hc", &[]);
            let mixer = match kind {
                Mixing::Linear => Mixer::Linear(Box::new(part(m, &mut path, "linear", &[]))),
                Mixing::Full => {
                    path.push(PathSeg::Field("attn".into()));
                    let full = Full::declare(m, &mut path, &[]);
                    let indexer = c.qsa.map(|_| part(m, &mut path, "indexer", &[]));
                    path.pop();
                    Mixer::Full(Box::new(FullAttn { full, indexer }))
                }
            };
            let mlp_hc = part(m, &mut path, "mlp_hc", &[]);
            let ffn = part(m, &mut path, R::FIELD, &[]);
            layers.push(Layer {
                ple,
                attn_hc,
                mixer,
                mlp_hc,
                ffn,
            });
        }
        let final_hc = part(m, &mut Vec::new(), "final_hc", &[]);
        let head = (!c.tied).then(|| part(m, &mut Vec::new(), "head", &shape));
        Self {
            embed,
            layers,
            final_hc,
            head,
        }
    }
}

enum LayerCache {
    Linear([Kept; 4]),
    Full {
        k: Kept,
        v: Kept,
        index: Option<Kept>,
        blocks: Option<Kept>,
    },
}

struct StepState<'a> {
    slots: &'a Tensor,
    /// Layers whose mean hidden row the step also returns.
    taps: &'a [u64],
    ple: Vec<Kept>,
    mrope: Option<Kept>,
    layers: Vec<LayerCache>,
}

/// Runs all layers and returns logits, with optional taps.
#[allow(clippy::too_many_arguments)]
fn run<R: Routed>(
    m: &Model,
    c: &Config,
    w: &Qwen4Exp<R>,
    [tokens, positions]: [&Tensor; 2],
    ple_in: Option<&Tensor>,
    vis: Option<&[Tensor; 3]>,
    step: Option<&StepState>,
    calib: &CalibTaps,
) -> (Tensor, Option<Tensor>) {
    let taps = step.map_or(&[][..], |s| s.taps);
    let lead: Vec<DimExpr> = match step {
        Some(_) => vec![Rows.into()],
        None => vec![Seqs.into(), Context.into()],
    };
    let axis = lead.len() as u32;
    let body = || {
        let mut sink = TapSink::new(taps);
        let base_x = m.embed(tokens, &w.embed);
        let base_x = match vis {
            Some([_, embeds, mask]) => base_x.mul(&mask.expand(axis, Hidden)).add(embeds),
            None => base_x,
        };
        let mut hyper = base_x
            .reshape(cat(&lead, [1u64.into(), Hidden.into()]))
            .expand(axis, HC);
        let mrope_keys = match (vis.map(|v| &v[0]), step) {
            (Some(mr), Some(s)) => s.mrope.as_ref().map(|k| mr.append(k, [s.slots, positions])),
            (Some(mr), None) if c.qsa.is_some() && c.rotary > 0 => Some(mr.clone()),
            _ => None,
        };
        let pass = Pass {
            m,
            c,
            pos: positions,
            mrope: vis.map(|v| (&v[0], mrope_keys.as_ref())),
            lead: &lead,
        };
        for (i, l) in w.layers.iter().enumerate() {
            let [next] = m.composite(Composite::Layer, || {
                let mut h_in = hyper.clone();
                if let (Some(ple), Some(slot)) = (&l.ple, c.ple_slot(i)) {
                    let p = c.ple.as_ref().expect("ple configured");
                    let off = slot as u64 * p.dim;
                    let ple_emb = ple_in.expect("ple port present").slice(axis, off, PLE_DIM);
                    let ple_step = step.map(|s| (&s.ple[slot], [s.slots, positions]));
                    h_in = ple.apply(c, &h_in, &ple_emb, &lead, ple_step);
                }
                let [mixed, inj] = l.attn_hc.pre(&h_in, &lead, c.hc_count, c.eps);
                let [attn_out] = m.composite(Composite::Attention, || {
                    let out = match (&l.mixer, step.map(|s| (&s.layers[i], s.slots))) {
                        (Mixer::Linear(net), Some((LayerCache::Linear(st), sl))) => {
                            pass.gdn(net, &mixed, Some((st, sl)))
                        }
                        (Mixer::Linear(net), None) => pass.gdn(net, &mixed, None),
                        (
                            Mixer::Full(attn),
                            Some((
                                LayerCache::Full {
                                    k,
                                    v,
                                    index,
                                    blocks,
                                },
                                sl,
                            )),
                        ) => pass.full(
                            attn,
                            &mixed,
                            Some((k, v, index.as_ref(), blocks.as_ref(), sl)),
                        ),
                        (Mixer::Full(attn), None) => pass.full(attn, &mixed, None),
                        _ => unreachable!("layer cache matches mixer"),
                    };
                    [out]
                });
                let mid = hc_post(&h_in, &attn_out, &inj, &lead, HC);
                let [mlp_in, mlp_inj] = l.mlp_hc.pre(&mid, &lead, c.hc_count, c.eps);
                calib.note(CalibTap::MlpIn, &mlp_in);
                let [mlp_out] = m.composite(R::KIND, || [l.ffn.apply_calib(m, c, &mlp_in, calib)]);
                [hc_post(&mid, &mlp_out, &mlp_inj, &lead, HC)]
            });
            hyper = next;
            if !taps.is_empty() {
                let plain_id = i as u64 + 1;
                let gauge_id = 1000 + plain_id;
                if taps.contains(&plain_id) {
                    sink.record(plain_id, &hyper.mean(axis));
                }
                if taps.contains(&gauge_id) {
                    sink.record(gauge_id, &l.ffn.tap_gauge(&hyper.mean(axis)));
                }
            }
        }
        if !taps.is_empty() {
            let mtp_id = w.layers.len() as u64 + 1;
            if taps.contains(&mtp_id) {
                sink.record(mtp_id, &hyper.reshape(cat(&lead, [HC * Hidden])));
            }
        }
        let h = w.final_hc.apply(&hyper, &lead, c.hc_count, c.eps);
        let logits = h.unembed(w.head.as_ref().unwrap_or(&w.embed));
        (logits, sink.join())
    };
    if taps.is_empty() {
        let [logits] = m.composite(Composite::Model, || [body().0]);
        return (logits, None);
    }
    let [logits, tapped] = m.composite(Composite::Model, || {
        let (l, t) = body();
        [l, t.expect("taps requested")]
    });
    (logits, Some(tapped))
}

fn traced<R: Routed>(c: &Config, calib: CalibTaps) -> Graph {
    let m = Model::new(c.dims());
    let w = Qwen4Exp::<R>::declare(&m, c);
    let mut ports = vec![
        port(Role::Tokens, [Seqs, Context], DType::U32),
        port(Role::Positions, [Seqs, Context], DType::U32),
    ];
    if c.ple.is_some() {
        let shape = vec![Seqs.into(), Context.into(), PLE_LAYERS * PLE_DIM];
        ports.push(port(Role::Ple, shape, DType::F32));
    }
    if c.multimodal {
        push_visual(&mut ports, &rows([]), true);
    }
    let mut ins = m.entry_many(EntryKind::Forward, &ports).into_iter();
    let mut next = || ins.next().unwrap();
    let [tokens, positions] = [next(), next()];
    let ple = c.ple.as_ref().map(|_| next());
    let vis = c.multimodal.then(|| [next(), next(), next()]);
    let inputs = [&tokens, &positions];
    let (logits, _) = run(&m, c, &w, inputs, ple.as_ref(), vis.as_ref(), None, &calib);
    calib.finish(&m, &logits)
}

/// Whole-sequence forward graph.
pub fn program<R: Routed>(c: &Config) -> Graph {
    traced::<R>(c, CalibTaps::default())
}

/// Whole-sequence forward graph with per-layer calibration taps.
pub fn calib_program<R: Routed>(c: &Config) -> Graph {
    traced::<R>(c, CalibTaps::on())
}

/// Ragged step graph with kept KV and recurrent states.
pub fn stepper<R: Routed>(c: &Config) -> Graph {
    let mut dims = c.dims();
    dims.push(Dim {
        name: Rows,
        size: Size::Bounded(c.stack.max_context),
    });
    let m = Model::new(dims);
    let w = Qwen4Exp::<R>::declare(&m, c);
    let ple = c.ple.as_ref().map(|_| {
        port(
            Role::Ple,
            vec![Rows.into(), PLE_LAYERS * PLE_DIM],
            DType::F32,
        )
    });
    let masked = c.stack.steps == Steps::Masked;
    let ([tokens, positions, slots], ple_in, vis, allowed) =
        step_ports_vis(&m, masked, ple, c.multimodal, true);
    let vis = vis.map(|(mr, e, mk)| [mr.expect("mrope"), e, mk]);
    let kept = |shape: Vec<DimExpr>| m.kept(TensorType::new(shape, DType::F32));
    let ple_n = c.ple.as_ref().map_or(0, |p| p.layers.len());
    let ple_state = (0..ple_n)
        .map(|_| kept(vec![Seqs.into(), PLE_HIST.into(), HC * Hidden]))
        .collect();
    let has_qsa = c.qsa.is_some() && c.rotary > 0 && c.layers.contains(&Mixing::Full);
    let mrope_state =
        (c.multimodal && has_qsa).then(|| m.kept(TensorType::new(rows([3u64.into()]), DType::U32)));
    let (kw, vw) = (KEY_HEADS * KEY_DIM, VALUE_HEADS * VALUE_DIM);
    let kv_shape = rows([KvHeads.into(), HeadDim.into()]);
    let mut layers = Vec::with_capacity(c.layers.len());
    for kind in &c.layers {
        layers.push(match kind {
            Mixing::Linear => LayerCache::Linear([
                kept(vec![Seqs.into(), GDN_HIST.into(), kw.clone()]),
                kept(vec![Seqs.into(), GDN_HIST.into(), kw.clone()]),
                kept(vec![Seqs.into(), GDN_HIST.into(), vw.clone()]),
                kept(vec![
                    Seqs.into(),
                    VALUE_HEADS.into(),
                    KEY_DIM.into(),
                    VALUE_DIM.into(),
                ]),
            ]),
            Mixing::Full => LayerCache::Full {
                k: kept(kv_shape.clone()),
                v: kept(kv_shape.clone()),
                index: c.qsa.map(|_| kept(rows([INDEX_DIM.into()]))),
                blocks: c
                    .qsa
                    .filter(|q| q.head_dim.is_multiple_of(q.compress))
                    .map(|_| kept(rows([INDEX_BLOCK_DIM.into()]))),
            },
        });
    }
    let state = StepState {
        slots: &slots,
        taps: &c.stack.taps,
        ple: ple_state,
        mrope: mrope_state,
        layers,
    };
    let ins = [&tokens, &positions];
    let (logits, taps) = run(
        &m,
        c,
        &w,
        ins,
        ple_in.as_ref(),
        vis.as_ref(),
        Some(&state),
        &CalibTaps::default(),
    );
    if c.stack.taps.is_empty() {
        return pick(&m, &logits, allowed.as_ref(), taps.as_ref());
    }
    let _ = pick(&m, &logits, allowed.as_ref(), taps.as_ref());
    // Shared unembed entry for headless MTP drafting.
    let [h_in] = m.entry(
        EntryKind::Forward,
        [port(Role::Taps, [Rows, Hidden], DType::F32)],
    );
    let head_logits = h_in.unembed(w.head.as_ref().unwrap_or(&w.embed));
    let head_ids = head_logits.top_k(1u64).reshape([Rows]);
    m.finish([(Role::Tokens, &head_ids), (Role::Logits, &head_logits)])
}

#[derive(Weights)]
struct MtpEmbed {
    #[shape(Vocab, Hidden)]
    embed: Embed,
}

struct MtpBody<R: Routed> {
    enorm: Vector,
    hnorm: Vector,
    fc_embedding: Linear,
    fc_hidden: Linear,
    attn_hc: HyperConn,
    attn: FullAttn,
    mlp_hc: HyperConn,
    ffn: R,
    final_hc: FinalMixer,
}

impl<R: Routed> MtpBody<R> {
    fn declare(m: &Model, c: &Config) -> Self {
        let mut root = Vec::new();
        let enorm = part(m, &mut root, "enorm", &[Hidden.into()]);
        let hnorm = part(m, &mut root, "hnorm", &[HC * Hidden]);
        let sq = [Hidden.into(), Hidden.into()];
        let fc_embedding = part(m, &mut root, "fc_embedding", &sq);
        let fc_hidden = part(m, &mut root, "fc_hidden", &sq);
        let attn_hc = part(m, &mut root, "attn_hc", &[]);
        root.push(PathSeg::Field("attn".into()));
        let full = Full::declare(m, &mut root, &[]);
        let indexer = c.qsa.map(|_| part(m, &mut root, "indexer", &[]));
        root.pop();
        let attn = FullAttn { full, indexer };
        let mlp_hc = part(m, &mut root, "mlp_hc", &[]);
        let ffn = part(m, &mut root, R::FIELD, &[]);
        let final_hc = part(m, &mut root, "final_hc", &[]);
        Self {
            enorm,
            hnorm,
            fc_embedding,
            fc_hidden,
            attn_hc,
            attn,
            mlp_hc,
            ffn,
            final_hc,
        }
    }
}

/// Native Qwen4 headless MTP drafter step graph.
pub fn mtp_stepper<R: Routed>(c: &Config) -> Graph {
    mtp_stepper_of::<R>(c, false)
}

/// Native Qwen4 headless MTP drafter with host `Role::Ple`.
pub fn mtp_stepper_host_embed<R: Routed>(c: &Config) -> Graph {
    mtp_stepper_of::<R>(c, true)
}

fn mtp_stepper_of<R: Routed>(c: &Config, host_embed: bool) -> Graph {
    assert_eq!(c.stack.layers, 1, "qwen4 mtp graph expects one layer");
    let mut dims = c.dims();
    dims.push(Dim::bounded(Rows, c.stack.max_context));
    let m = Model::new(dims);
    let embed_w = (!host_embed).then(|| tessera_trace::declare::<MtpEmbed>(&m).embed);
    let w = MtpBody::<R>::declare(&m, c);
    let mut ports = base_step_ports();
    ports.push(port(Role::Taps, vec![Rows.into(), HC * Hidden], DType::F32));
    ports.push(port(Role::Taps, vec![Rows.into(), 1u64.into()], DType::F32));
    if host_embed {
        ports.push(port(Role::Ple, [Rows, Hidden], DType::F32));
    }
    let mut ins = m.entry_many(EntryKind::Step, &ports).into_iter();
    let mut next = || ins.next().unwrap();
    let ([tokens, positions, slots, hidden, scale], ple_in) =
        ([next(), next(), next(), next(), next()], ins.next());
    let kept = |shape: Vec<DimExpr>| m.kept(TensorType::new(shape, DType::F32));
    let kv_shape = rows([KvHeads.into(), HeadDim.into()]);
    let (k_kept, v_kept) = (kept(kv_shape.clone()), kept(kv_shape));
    let idx_kept = c.qsa.map(|_| kept(rows([INDEX_DIM.into()])));
    let blk_kept = c
        .qsa
        .filter(|q| q.head_dim.is_multiple_of(q.compress))
        .map(|_| kept(rows([INDEX_BLOCK_DIM.into()])));
    let lead = [Rows.into()];
    let pass = Pass {
        m: &m,
        c,
        pos: &positions,
        mrope: None,
        lead: &lead,
    };
    let [sample_hidden, multi_hidden] = m.composite(Composite::Model, || {
        let emb_raw = ple_in.unwrap_or_else(|| m.embed(&tokens, embed_w.as_ref().expect("embed")));
        let e_n = norm(&emb_raw, &w.enorm, c.eps).mul(&scale.expand(1, Hidden));
        let h_n = norm(&hidden, &w.hnorm, c.eps);
        let e_proj = e_n
            .matmul(&w.fc_embedding)
            .reshape(vec![Rows.into(), 1u64.into(), Hidden.into()])
            .expand(1, HC);
        let h_proj = h_n
            .reshape(vec![Rows.into(), HC.into(), Hidden.into()])
            .matmul(&w.fc_hidden);
        let hyper = h_proj.add(&e_proj);
        let [out] = m.composite(Composite::Layer, || {
            let [mixed, inj] = w.attn_hc.pre(&hyper, &lead, c.hc_count, c.eps);
            let [attn_out] = m.composite(Composite::Attention, || {
                let step = (
                    &k_kept,
                    &v_kept,
                    idx_kept.as_ref(),
                    blk_kept.as_ref(),
                    &slots,
                );
                [pass.full(&w.attn, &mixed, Some(step))]
            });
            let mid = hc_post(&hyper, &attn_out, &inj, &lead, HC);
            let [mlp_in, mlp_inj] = w.mlp_hc.pre(&mid, &lead, c.hc_count, c.eps);
            let calib = CalibTaps::default();
            let [mlp_out] = m.composite(R::KIND, || [w.ffn.apply_calib(&m, c, &mlp_in, &calib)]);
            [hc_post(&mid, &mlp_out, &mlp_inj, &lead, HC)]
        });
        let sample = w.final_hc.apply(&out, &lead, c.hc_count, c.eps);
        let multi = out.reshape(vec![Rows.into(), HC * Hidden]);
        [sample, multi]
    });
    m.finish([(Role::Taps, &sample_hidden), (Role::Taps, &multi_hidden)])
}

tessera_models_core::traced!(
    "qwen4_dense",
    Config::dense_tiny,
    Config::qwen4_27b,
    [DenseMlp]
);
tessera_models_core::traced!("qwen4_moe", Config::moe_tiny, Config::qwen4_35b_a3b, [Moe]);
