//! SiTU MLP and Latent MoE blocks for ERNIE 5.5 Flash.

use super::{Config, ROUTED_HIDDEN, SHARED_FFN};
use crate::kimi_k31::situ_join;
pub use crate::kimi_k31::{CodedExperts, PlainExperts, SituMlp};
use crate::shared::{Dense, ROTATION, cat};
use tessera_trace::DimName::*;
use tessera_trace::{Act, DimExpr, Embed, Linear, Linears, Model, Norm, Tensor, Vector, Weights};

pub(super) fn eval_situ<D: Dense>(mlp: &SituMlp<D>, c: &Config, h: &Tensor) -> Tensor {
    let inner = situ_join(
        mlp.gate.apply(h),
        mlp.up.apply(h),
        c.situ_beta,
        c.situ_linear_beta,
    );
    mlp.down.apply(&inner)
}

/// Routed experts operating on `ROUTED_HIDDEN`.
pub trait LatentExperts: Weights {
    fn apply(&self, m: &Model, c: &Config, h: &Tensor, picks: [&Tensor; 2]) -> Tensor;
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

impl LatentExperts for CodedExperts {
    fn apply(&self, m: &Model, c: &Config, h: &Tensor, [ids, gates]: [&Tensor; 2]) -> Tensor {
        let picks = h.ty().rank() as u32 - 1;
        let lead = &h.ty().shape.0[..picks as usize];
        let slots = h
            .mul_vector(&self.signs_in)
            .reshape(cat(lead, [DimExpr::Const(1), ROUTED_HIDDEN.into()]))
            .expand(picks, TopK);
        let on = |x: &Tensor, codes: &Linears, [su, sv]: [&Embed; 2]| {
            let turned = x
                .mul(&m.embed(ids, su))
                .hadamard(ROTATION)
                .matmul_rows(&m.pick(codes, ids));
            turned.hadamard(ROTATION).mul(&m.embed(ids, sv))
        };
        let gate = on(&slots, &self.gate, [&self.gate_su, &self.gate_sv]);
        let up = on(&slots, &self.up, [&self.up_su, &self.up_sv]);
        let inner = situ_join(gate, up, c.situ_beta, c.situ_linear_beta);
        let out = on(&inner, &self.down, [&self.down_su, &self.down_sv]);
        out.mix(picks, gates).mul_vector(&self.signs_out)
    }
}

/// Split-feature sigmoid router with bias and per-expert scale.
#[derive(Weights)]
pub struct SplitRouter {
    #[shape(Hidden, Experts)]
    pub router: Linear,
    #[shape(Hidden, Experts)]
    pub router_1: Linear,
    #[shape(Experts)]
    pub router_bias: Vector,
    #[shape(Experts, 1)]
    pub route_scale: Embed,
}

/// Latent MoE with split-feature router and per-expert scale.
#[derive(Weights)]
pub struct MoeOf<E: LatentExperts> {
    #[flatten]
    pub route: SplitRouter,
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

/// Layer feed-forward block.
pub enum FfnBlock<R: Routed> {
    Dense(Box<SituMlp>),
    Moe(Box<R>),
}

impl<R: Routed> FfnBlock<R> {
    pub(super) fn apply(&self, m: &Model, c: &Config, h: &Tensor) -> Tensor {
        match self {
            Self::Dense(mlp) => eval_situ(mlp, c, h),
            Self::Moe(moe) => moe.apply(m, c, h),
        }
    }
}

/// Routed MoE block interface.
pub trait Routed: Weights {
    fn apply(&self, m: &Model, c: &Config, h: &Tensor) -> Tensor;
}

impl<E: LatentExperts> Routed for MoeOf<E> {
    fn apply(&self, m: &Model, c: &Config, h: &Tensor) -> Tensor {
        let lead_len = h.ty().rank() - 1;
        let lead = &h.ty().shape.0[..lead_len];
        let scores = h
            .matmul(&self.route.router)
            .act(Act::Sigmoid)
            .add(&h.matmul(&self.route.router_1).act(Act::Sigmoid));
        let ids = scores.add_vector(&self.route.router_bias).top_k(TopK);
        let per_exp = m
            .embed(&ids, &self.route.route_scale)
            .reshape(cat(lead, [TopK.into()]));
        let gates = scores.take(&ids).unit_sum().mul(&per_exp);
        let latent = h.matmul(&self.down_proj);
        let routed = self
            .experts
            .apply(m, c, &latent, [&ids, &gates])
            .rms_norm(&self.routed_norm, c.eps)
            .matmul(&self.up_proj);
        routed.add(&eval_situ(&self.shared, c, h))
    }
}
