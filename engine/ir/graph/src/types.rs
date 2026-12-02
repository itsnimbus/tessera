//! Element types, placements and tensor types.

use crate::dims::Shape;
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    F32,
    Bf16,
    F16,
    Fp8,
    I32,
    U32,
    U8,
    Bool,
}

impl DType {
    /// The size of one element, in bytes.
    pub fn bytes(self) -> usize {
        match self {
            DType::F32 | DType::I32 | DType::U32 => 4,
            DType::Bf16 | DType::F16 => 2,
            DType::Fp8 | DType::U8 | DType::Bool => 1,
        }
    }

    pub fn is_float(self) -> bool {
        matches!(self, DType::F32 | DType::Bf16 | DType::F16 | DType::Fp8)
    }

    pub fn is_int(self) -> bool {
        matches!(self, DType::I32 | DType::U32)
    }

    /// `x` as this float dtype: ties to even, narrow saturate.
    pub fn round(self, x: f32) -> f32 {
        const TOP: f32 = 65504.0;
        match self {
            DType::Bf16 => f32::from(crate::scalar::Bf16::from(x)),
            DType::F16 => f32::from(crate::scalar::F16::from(x.clamp(-TOP, TOP))),
            DType::Fp8 => f32::from(crate::scalar::E4M3::from(x)),
            _ => x,
        }
    }
}

/// How a subgroup-split tensor lies across groups.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outer {
    /// Whole across every group.
    Replicated,
    /// Split on axis 0 across groups.
    Split,
    /// Each row lives in one group. Others hold zeros.
    Routed,
}

fn is_zero(n: &u32) -> bool {
    *n == 0
}

/// How a tensor lies across ranks after sharding.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub enum Placement {
    Replicated,
    /// Each rank holds a slice of this axis.
    Split {
        axis: u32,
        #[serde(default, skip_serializing_if = "is_zero")]
        groups: u32,
    },
    /// Per-rank partial sums. An all-reduce makes it whole.
    Partial,
    /// Each row lives on one rank. The others hold zeros.
    Routed,
    /// Each rank holds only its share of this axis.
    Owned {
        axis: u32,
    },
    /// Split along `axis` across `tp`-rank groups.
    Group {
        axis: u32,
        tp: u32,
        outer: Outer,
        #[serde(default, skip_serializing_if = "is_zero")]
        groups: u32,
    },
}

impl Placement {
    /// Even proportional split along `axis`.
    pub const fn split(axis: u32) -> Self {
        Self::Split { axis, groups: 0 }
    }
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct TensorType {
    pub shape: Shape,
    pub dtype: DType,
    pub placement: Placement,
}

impl TensorType {
    /// A replicated tensor.
    pub fn new(shape: impl Into<Shape>, dtype: DType) -> Self {
        Self {
            shape: shape.into(),
            dtype,
            placement: Placement::Replicated,
        }
    }

    pub fn placed(mut self, placement: Placement) -> Self {
        self.placement = placement;
        self
    }

    pub fn rank(&self) -> usize {
        self.shape.rank()
    }
}
