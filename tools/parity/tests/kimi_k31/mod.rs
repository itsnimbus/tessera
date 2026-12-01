//! Kimi-K3.1-Pro parity suite.

mod extra_test;

use tessera_models::kimi_k31::{Config, RotatedMoe, program, stepper};
use tessera_parity::{Spec, Stepper, suite};
use tessera_trace::Composite::{Attention, Layer, Mlp, Model, Moe};
use tessera_trace::Graph;

fn small() -> Graph {
    program::<RotatedMoe>(&Config::kimi_k31_small())
}

pub fn release() -> Graph {
    program::<RotatedMoe>(&Config::kimi_k31(4, 1024))
}

const STEPPER: Stepper = Stepper {
    small: || stepper::<RotatedMoe>(&Config::kimi_k31_small()),
    release: || stepper::<RotatedMoe>(&Config::kimi_k31(1, 1024)),
    drift: tessera_parity::MLA_DRIFT,
};

const SPEC: Spec = Spec {
    name: "kimi_k31",
    release,
    parameters: 2_781_309_663_840,
    regions: &[
        (Attention, 93),
        (Mlp, 1),
        (Moe, 92),
        (Layer, 93),
        (Model, 1),
    ],
    stepper: Some(STEPPER),
    small: Some(small),
    files: &[],
    golden: None,
};

suite!(SPEC);
