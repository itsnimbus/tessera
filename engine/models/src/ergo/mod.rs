//! Amazon Ergo: hybrid sliding-RoPE/global-NoPE GQA, ReLU^2 MoE, residual gates.

#[cfg(test)]
mod ergo_test;

use crate::keys::{At, Keys};
use crate::shared::{Attend, ROTATION, Side, Stack, Steps, TapSink, cat, sparse_pick, with_head};
use serde_json::json;
use tessera_trace::DimName::*;
use tessera_trace::hf::*;
use tessera_trace::{
    Act, Composite, DType, Dim, DimExpr, DimName, Embed, Graph, Kept, Linear, Linears, Mask, Model,
    Norm, Pairs, Role, Size, Tensor, TensorType, Vector, Weights, pick, sparse_ports, step_ports,
    tokens,
};

const DENSE_FFN: DimName = DimName::named("DenseFfn");
const SHARED_FFN: DimName = DimName::named("SharedFfn");
const DENSE_LAYERS: DimName = DimName::named("DenseLayers");
const MOE_LAYERS: DimName = DimName::named("MoeLayers");

/// Amazon Ergo model configuration.
#[derive(Clone, Debug)]
pub struct Config {
    /// Its `ffn` is the routed expert intermediate width.
    pub stack: Stack,
    pub kv_heads: u64,
    /// Leading layers using a dense ReLU^2 MLP.
    pub dense_layers: u64,
    pub dense_ffn: u64,
    pub shared_ffn: u64,
    pub experts: u64,
    pub top_k: u64,
    pub route_scale: f32,
    /// Keys a sliding layer attends to, itself included.
    pub window: u64,
    /// True for global NoPE layers, false for sliding RoPE.
    pub full_layers: Vec<bool>,
    /// Optional logit scale multiplier on global layers.
    pub global_scale: Option<f32>,
    pub rope_theta: f32,
    pub eps: f32,
    pub tied: bool,
}

fn read_theta(k: &mut Keys) -> f32 {
    let top = At::top();
    let rope = top.under(ROPE_PARAMETERS);
    let sliding = rope.under(SLIDING_ATTENTION);
    let where_ = top.clone().or(rope).or(sliding);
    k.read_or(&where_, ROPE_THETA, 1_000_000.0)
}

fn read_full_layers(k: &mut Keys, layers: u64) -> Vec<bool> {
    let top = At::top();
    let types: Vec<String> = k.read_or(&top, LAYER_TYPES, Vec::new());
    if !types.is_empty() {
        if types.len() != layers as usize {
            k.misfit(LAYER_TYPES.name, "length must match num_hidden_layers");
            return vec![false; layers as usize];
        }
        let mut out = Vec::with_capacity(types.len());
        for t in &types {
            match t.as_str() {
                "full_attention" => out.push(true),
                "sliding_attention" => out.push(false),
                _ => {
                    k.misfit(
                        LAYER_TYPES.name,
                        "expected full_attention or sliding_attention",
                    );
                    out.push(false);
                }
            }
        }
        return out;
    }
    let every: u64 = k.read_or(&top, "global_attention_every_n_layers", 4);
    if every == 0 {
        k.misfit("global_attention_every_n_layers", "must be positive");
        return vec![false; layers as usize];
    }
    (0..layers).map(|l| (l + 1).is_multiple_of(every)).collect()
}

fn read_dense_layers(k: &mut Keys, layers: u64) -> u64 {
    let top = At::top();
    let types: Vec<String> = k.read_or(&top, "mlp_layer_types", Vec::new());
    if types.is_empty() {
        let n: u64 = k.read_or(&top, "num_dense_blocks", 1);
        if n > layers {
            k.misfit("num_dense_blocks", "exceeds num_hidden_layers");
        }
        return n.min(layers);
    }
    if types.len() != layers as usize {
        k.misfit("mlp_layer_types", "length must match num_hidden_layers");
        return 0;
    }
    let mut dense = 0u64;
    let mut seen_sparse = false;
    for t in &types {
        match t.as_str() {
            "dense" if !seen_sparse => dense += 1,
            "sparse" => seen_sparse = true,
            "dense" => k.misfit("mlp_layer_types", "dense layers must come first"),
            _ => k.misfit("mlp_layer_types", "expected dense or sparse"),
        }
    }
    dense
}

impl Config {
    /// Reads Ergo configuration from Hugging Face `config.json`.
    pub fn read(k: &mut Keys, max_seqs: u64, max_context: u64) -> Self {
        let top = At::top();
        k.fix(&top, MODEL_TYPE.name, json!("ergo"));
        k.fix(&top, "moe_routing_method", json!("sigmoid_topk"));
        k.fix(&top, "moe_load_balance_strategy", json!("deepseek"));
        k.fix(&top, "moe_latent_size", json!(0));
        k.fix(&top, "moe_expert_output_rms_norm", json!(true));
        let [vocab, hidden, layers, heads] =
            [VOCAB, HIDDEN, LAYERS, HEADS].map(|key| k.read(&top, key));
        let kv_heads = k.read(&top, KV_HEADS);
        let head_dim = k.read_or(&top, HEAD_DIM, hidden.checked_div(heads).unwrap_or(0));
        let ffn: u64 = k.or(&["moe_intermediate_size", "intermediate_size"], 4096);
        let dense_ffn: u64 = k.read_or(&top, "first_dense_intermediate_size", 32_768);
        let shared_ffn: u64 = k.read_or(&top, "shared_intermediate_size", 8192);
        let dense_layers = read_dense_layers(k, layers);
        let full_layers = read_full_layers(k, layers);
        let experts: u64 = k.or(&["num_experts", "num_local_experts"], 256);
        let top_k: u64 = k.read_or(&top, TOP_K, 8);
        let window: u64 = k.or(&["local_attention_window", "sliding_window"], 512);
        if window == 0 {
            k.misfit("local_attention_window", "must be positive");
        }
        let default_scale = (top_k as f32).sqrt();
        let route_scale: f32 = k.read_or(&top, "moe_routed_scaling_factor", default_scale);
        let global_scale: Option<f32> = k.read_or(&top, "global_attention_scale", None);
        let rope_theta = read_theta(k);
        let eps: f32 = k.read_or(&top, EPS, 1e-12);
        let tied = k.read_or(&top, TIED, false);
        let sizes = [vocab, hidden, layers, heads, head_dim, ffn];
        Self {
            stack: Stack::sized(sizes, max_seqs, max_context),
            kv_heads,
            dense_layers,
            dense_ffn,
            shared_ffn,
            experts,
            top_k,
            route_scale,
            window: window.max(1),
            full_layers,
            global_scale,
            rope_theta,
            eps,
            tied,
        }
    }

    /// Released Amazon Ergo 1.1T (55B active) sizes.
    pub fn ergo(max_seqs: u64, max_context: u64) -> Self {
        let layers = 64u64;
        let full_layers = (0..layers).map(|l| (l + 1).is_multiple_of(4)).collect();
        Self {
            stack: Stack::sized(
                [262_144, 8192, layers, 64, 128, 4096],
                max_seqs,
                max_context,
            ),
            kv_heads: 8,
            dense_layers: 1,
            dense_ffn: 32_768,
            shared_ffn: 8192,
            experts: 256,
            top_k: 8,
            route_scale: 8.0_f32.sqrt(),
            window: 512,
            full_layers,
            global_scale: None,
            rope_theta: 1_000_000.0,
            eps: 1e-12,
            tied: false,
        }
    }

    /// Four-layer small config covering sliding, global, dense, and MoE.
    pub fn ergo_small() -> Self {
        Self {
            stack: Stack::sized([64, 64, 4, 4, 16, 64], 4, 16),
            kv_heads: 2,
            dense_layers: 1,
            dense_ffn: 128,
            shared_ffn: 64,
            experts: 8,
            top_k: 2,
            route_scale: 2.0_f32.sqrt(),
            window: 4,
            full_layers: vec![false, false, false, true],
            global_scale: None,
            rope_theta: 1e4,
            eps: 1e-6,
            tied: false,
        }
    }

    pub fn dims(&self) -> Vec<Dim> {
        let moe_layers = self.stack.layers - self.dense_layers;
        let own = [
            (KvHeads, self.kv_heads),
            (DENSE_FFN, self.dense_ffn),
            (SHARED_FFN, self.shared_ffn),
            (Experts, self.experts),
            (TopK, self.top_k),
            (DENSE_LAYERS, self.dense_layers),
            (MOE_LAYERS, moe_layers),
        ];
        self.stack.dims(&own)
    }
}

/// One layer's attention, post-norm, and residual gate weights.
#[derive(Weights)]
pub struct Attention {
    #[shape(Hidden)]
    pub norm: Norm,
    #[shape(Hidden, Heads * HeadDim)]
    pub q: Linear,
    #[shape(Hidden, KvHeads * HeadDim)]
    pub k: Linear,
    #[shape(Hidden, KvHeads * HeadDim)]
    pub v: Linear,
    #[shape(HeadDim)]
    pub q_norm: Norm,
    #[shape(HeadDim)]
    pub k_norm: Norm,
    #[shape(Heads * HeadDim, Hidden)]
    pub o: Linear,
    #[shape(Hidden)]
    pub post_norm: Norm,
    #[shape(Hidden)]
    pub resid: Vector,
}

/// One layer's pre/post FFN norms and residual gate.
#[derive(Weights)]
pub struct FfnNorms {
    #[shape(Hidden)]
    pub pre: Norm,
    #[shape(Hidden)]
    pub post: Norm,
    #[shape(Hidden)]
    pub resid: Vector,
}

/// Non-gated ReLU^2 MLP for leading dense layers.
#[derive(Weights)]
pub struct DenseMlp {
    #[shape(Hidden, DENSE_FFN)]
    pub up: Linear,
    #[shape(DENSE_FFN, Hidden)]
    pub down: Linear,
}

/// Routed 2-projection ReLU^2 expert set interface.
pub trait ErgoExperts: Weights {
    fn apply(&self, m: &Model, h: &Tensor, ids: &Tensor) -> Tensor;
}

/// Unrotated 2-projection Ergo routed experts.
#[derive(Weights)]
pub struct PlainExperts {
    #[shape(Experts, Hidden, Ffn)]
    pub up: Linears,
    #[shape(Experts, Ffn, Hidden)]
    pub down: Linears,
}

impl ErgoExperts for PlainExperts {
    fn apply(&self, m: &Model, h: &Tensor, ids: &Tensor) -> Tensor {
        let on = |set: &Linears, x: &Tensor| x.matmul_rows(&m.pick(set, ids));
        let inner = relu2(on(&self.up, h));
        on(&self.down, &inner)
    }
}

/// Coded 2-projection Ergo experts between 128-channel Hadamard rotations.
#[derive(Weights)]
pub struct CodedExperts {
    #[shape(Hidden)]
    pub signs_in: Vector,
    #[shape(Hidden)]
    pub signs_out: Vector,
    #[shape(Experts, Hidden, Ffn)]
    pub up: Linears,
    #[shape(Experts, Hidden)]
    pub up_su: Embed,
    #[shape(Experts, Ffn)]
    pub up_sv: Embed,
    #[shape(Experts, Ffn, Hidden)]
    pub down: Linears,
    #[shape(Experts, Ffn)]
    pub down_su: Embed,
    #[shape(Experts, Hidden)]
    pub down_sv: Embed,
}

impl ErgoExperts for CodedExperts {
    fn apply(&self, m: &Model, h: &Tensor, ids: &Tensor) -> Tensor {
        let picks = h.ty().rank() as u32 - 1;
        let lead = &h.ty().shape.0[..picks as usize];
        let slots = h
            .mul_vector(&self.signs_in)
            .reshape(cat(lead, [DimExpr::Const(1), Hidden.into()]))
            .expand(picks, TopK);
        let turn = |x: &Tensor, codes: &Linears, su: &Embed, sv: &Embed| {
            let turned = x
                .mul(&m.embed(ids, su))
                .hadamard(ROTATION)
                .matmul_rows(&m.pick(codes, ids));
            turned.hadamard(ROTATION).mul(&m.embed(ids, sv))
        };
        let inner = relu2(turn(&slots, &self.up, &self.up_su, &self.up_sv));
        turn(&inner, &self.down, &self.down_su, &self.down_sv).mul_vector(&self.signs_out)
    }
}

/// Non-gated ReLU^2 MoE with per-expert RMSNorm and shared expert.
#[derive(Weights)]
pub struct MoeOf<E: ErgoExperts> {
    #[shape(Hidden, Experts)]
    pub router: Linear,
    #[shape(Experts)]
    pub router_bias: Vector,
    #[flatten]
    pub experts: E,
    #[shape(Experts, Hidden)]
    pub expert_norm: Embed,
    #[shape(Hidden, SHARED_FFN)]
    pub shared_up: Linear,
    #[shape(SHARED_FFN, Hidden)]
    pub shared_down: Linear,
    #[shape(Hidden)]
    pub shared_norm: Norm,
}

/// Ergo trunk weights. Untied output head sits beside them.
#[derive(Weights)]
pub struct ErgoOf<E: ErgoExperts> {
    #[shape(Vocab, Hidden)]
    pub embed: Embed,
    #[shape(Layers)]
    pub attn: Vec<Attention>,
    #[shape(Layers)]
    pub ffn_norm: Vec<FfnNorms>,
    #[shape(DENSE_LAYERS)]
    pub dense: Vec<DenseMlp>,
    #[shape(MOE_LAYERS)]
    pub moe: Vec<MoeOf<E>>,
    #[shape(Hidden)]
    pub norm: Norm,
}

type Cache = [Kept; 2];

struct Pass<'a> {
    m: &'a Model,
    c: &'a Config,
    head: &'a Embed,
    positions: &'a Tensor,
    rows: DimName,
    slots: Option<&'a Tensor>,
}

/// Learned per-channel residual gate from `ErgoResidualGate`.
fn residual_gate(branch: &Tensor, resid: &Tensor, gate: &Vector) -> Tensor {
    let w = gate.stored();
    let b = w.act(Act::Sigmoid);
    let r = b
        .shift(1.0)
        .act(Act::SignedSqrt)
        .mul(&w.act(Act::Softplus).scale(-0.5).act(Act::Exp));
    branch
        .mul_vector(&Vector::of(b))
        .add(&resid.mul_vector(&Vector::of(r)))
}

fn relu2(x: Tensor) -> Tensor {
    let r = x.act(Act::Relu);
    r.mul(&r)
}

impl<E: ErgoExperts> MoeOf<E> {
    fn apply(&self, m: &Model, c: &Config, h: &Tensor) -> Tensor {
        let scores = h.matmul(&self.router).act(Act::Sigmoid);
        let ids = scores.add_vector(&self.router_bias).top_k(TopK);
        let gates = scores.take(&ids).unit_sum().scale(c.route_scale);
        let out = self
            .experts
            .apply(m, h, &ids)
            .rms(c.eps)
            .mul(&m.embed(&ids, &self.expert_norm));
        let picks = h.ty().rank() as u32 - 1;
        let routed = out.mix(picks, &gates);
        let shared = relu2(h.matmul(&self.shared_up))
            .matmul(&self.shared_down)
            .rms_norm(&self.shared_norm, c.eps);
        routed.add(&shared)
    }
}

impl Pass<'_> {
    fn logits_taps<E: ErgoExperts>(
        &self,
        w: &ErgoOf<E>,
        tokens: &Tensor,
        kept: Option<&[Cache]>,
        layers: &[u64],
    ) -> (Tensor, Option<Tensor>) {
        if layers.is_empty() {
            let [logits] = self.m.composite(Composite::Model, || {
                let h = self.hidden(w, tokens, kept);
                [h.unembed(self.head)]
            });
            return (logits, None);
        }
        let [logits, tapped] = self.m.composite(Composite::Model, || {
            let mut sink = TapSink::new(layers);
            let x = self.trunk(w, tokens, kept, |at, row| sink.record(at, row));
            let h = x.rms_norm(&w.norm, self.c.eps);
            [h.unembed(self.head), sink.join().expect("tap layers")]
        });
        (logits, Some(tapped))
    }

    fn hidden<E: ErgoExperts>(
        &self,
        w: &ErgoOf<E>,
        tokens: &Tensor,
        kept: Option<&[Cache]>,
    ) -> Tensor {
        let x = self.trunk(w, tokens, kept, |_, _| {});
        x.rms_norm(&w.norm, self.c.eps)
    }

    fn trunk<E: ErgoExperts>(
        &self,
        w: &ErgoOf<E>,
        tokens: &Tensor,
        kept: Option<&[Cache]>,
        mut tap: impl FnMut(u64, &Tensor),
    ) -> Tensor {
        let (m, c) = (self.m, self.c);
        let mut x = m.embed(tokens, &w.embed);
        for l in 0..w.attn.len() {
            let [out] = m.composite(Composite::Layer, || {
                let a = &w.attn[l];
                let h = x.rms_norm(&a.norm, c.eps);
                let [attn] = m.composite(Composite::Attention, || [self.attend(l, a, &h, kept)]);
                let attn = attn.rms_norm(&a.post_norm, c.eps);
                let x = residual_gate(&attn, &x, &a.resid);
                let fn_ = &w.ffn_norm[l];
                let h = x.rms_norm(&fn_.pre, c.eps);
                let [mlp] = match l.checked_sub(w.dense.len()) {
                    None => m.composite(Composite::Mlp, || {
                        let d = &w.dense[l];
                        [relu2(h.matmul(&d.up)).matmul(&d.down)]
                    }),
                    Some(i) => m.composite(Composite::Moe, || [w.moe[i].apply(m, c, &h)]),
                };
                let mlp = mlp.rms_norm(&fn_.post, c.eps);
                [residual_gate(&mlp, &x, &fn_.resid)]
            });
            x = out;
            tap(l as u64 + 1, &x);
        }
        x
    }

    fn attend(&self, l: usize, a: &Attention, h: &Tensor, kept: Option<&[Cache]>) -> Tensor {
        let c = self.c;
        let full = c.full_layers[l];
        let lead: Vec<DimExpr> = match self.slots {
            Some(_) => vec![self.rows.into()],
            None => vec![Seqs.into(), self.rows.into()],
        };
        let shape = [Heads.into(), KvHeads.into(), HeadDim.into()];
        let base = Attend::new(&a.o, lead, shape);
        let heads = match full {
            true => base,
            false => base.rotary(self.positions, c.rope_theta, Pairs::Adjacent),
        };
        let turn = |t: Tensor, side: Side| match side.of([&a.q_norm, &a.k_norm]) {
            Some(norm) => t.rms_norm(norm, c.eps),
            None => t,
        };
        let [q, k, v] = heads.heads([&a.q, &a.k, &a.v], h, turn);
        let root = 1.0 / (c.stack.head_dim as f32).sqrt();
        let (mask, scale) = match full {
            true => (Mask::Causal, root * c.global_scale.unwrap_or(1.0)),
            false => (Mask::Back(c.window - 1), root),
        };
        let out = match (kept.map(|k| &k[l]), self.slots) {
            (Some([keys, values]), Some(slots)) => {
                let by = [slots, self.positions];
                let (k, v) = (k.append(keys, by), v.append(values, by));
                (self.m).attend_rows(mask, scale, [&q, &k, &v], by, None)
            }
            _ => self.m.attend(mask, scale, [&q, &k, &v], None),
        };
        heads.merge(out)
    }
}

/// Forward pass: tokens and positions in, logits out.
pub fn forward<E: ErgoExperts>(
    m: &Model,
    c: &Config,
    (w, head): (&ErgoOf<E>, Option<&Embed>),
    tokens: &Tensor,
    positions: &Tensor,
) -> Tensor {
    let pass = Pass {
        m,
        c,
        head: head.unwrap_or(&w.embed),
        positions,
        rows: Context,
        slots: None,
    };
    pass.logits_taps(w, tokens, None, &[]).0
}

fn program_of<E: ErgoExperts>(c: &Config) -> Graph {
    let m = Model::new(c.dims());
    let (w, head) = with_head::<ErgoOf<E>>(&m, c.tied);
    let [tokens, positions] = tokens(&m);
    let logits = forward(&m, c, (&w, head.as_ref()), &tokens, &positions);
    m.finish([(Role::Logits, &logits)])
}

/// One forward entry: tokens and positions in, logits out.
pub fn program(c: &Config) -> Graph {
    program_of::<PlainExperts>(c)
}

/// One forward entry with EXLR8 Hadamard-rotated experts.
pub fn program_rotated(c: &Config) -> Graph {
    program_of::<CodedExperts>(c)
}

fn stepper_of<E: ErgoExperts>(c: &Config) -> Graph {
    let mut dims = c.dims();
    dims.push(Dim {
        name: Rows,
        size: Size::Bounded(c.stack.max_context),
    });
    let m = Model::new(dims);
    let (w, head) = with_head::<ErgoOf<E>>(&m, c.tied);
    let kv = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
    let kept: Vec<Cache> = (0..c.stack.layers)
        .map(|_| [m.kept(kv.clone()), m.kept(kv.clone())])
        .collect();
    let ([tokens, positions, slots], allowed) = step_ports(&m, c.stack.steps == Steps::Masked);
    let pass = Pass {
        m: &m,
        c,
        head: head.as_ref().unwrap_or(&w.embed),
        positions: &positions,
        rows: Rows,
        slots: Some(&slots),
    };
    let (logits, taps) = pass.logits_taps(&w, &tokens, Some(&kept), &c.stack.taps);
    let full = pick(&m, &logits, allowed.as_ref(), taps.as_ref());
    if c.stack.steps == Steps::Plain {
        return full;
    }
    let [tokens, positions, slots, ids] = sparse_ports(&m);
    let pass = Pass {
        positions: &positions,
        slots: Some(&slots),
        ..pass
    };
    let h = pass.hidden(&w, &tokens, Some(&kept));
    sparse_pick(&m, &h, &ids, pass.head, 1.0)
}

/// One step entry: rows in, each row's likeliest token out.
pub fn stepper(c: &Config) -> Graph {
    stepper_of::<PlainExperts>(c)
}

/// One step entry with EXLR8 Hadamard-rotated experts.
pub fn stepper_rotated(c: &Config) -> Graph {
    stepper_of::<CodedExperts>(c)
}

crate::preset::preset!(
    "ergo",
    small: || stepper(&Config::ergo_small()),
    step: |n| stepper(&Config::ergo(1, n)),
    forward: |n| program(&Config::ergo(1, n)),
);
