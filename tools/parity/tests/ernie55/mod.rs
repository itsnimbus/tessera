//! ERNIE 5.5 Flash parity suite.

mod golden_test;

use tessera_interp::Tensor as HostTensor;
use tessera_models::Stack;
use tessera_models::ernie55::{
    Config, Index, Mixing, Moe, RotatedMoe, hca_rope_tables, program, stepper,
};
use tessera_parity::{Spec, Stepper, interpreted, suite};
use tessera_testkit::{cosine_f32, max_abs_diff};
use tessera_trace::Composite::{Attention, Layer, Mlp, Model, Moe as MoeRegion};
use tessera_trace::{Graph, PathSeg};

fn small() -> Graph {
    program::<RotatedMoe>(&Config::ernie55_small())
}

pub fn release() -> Graph {
    program::<RotatedMoe>(&Config::ernie55_flash(2, 127))
}

const STEPPER: Stepper = Stepper {
    small: || stepper::<RotatedMoe>(&Config::ernie55_small()),
    release: || stepper::<RotatedMoe>(&Config::ernie55_flash(1, 127)),
    drift: tessera_parity::MLA_DRIFT,
};

const SPEC: Spec = Spec {
    name: "ernie55",
    release,
    parameters: 279_698_316_191,
    regions: &[
        (Attention, 43),
        (Mlp, 1),
        (MoeRegion, 42),
        (Layer, 43),
        (Model, 1),
    ],
    stepper: Some(STEPPER),
    small: Some(small),
    files: &[],
    golden: None,
};

suite!(SPEC);

/// Reference logits from Baidu vLLM-ERNIE math on `tiny_cfg`.
const BAIDU_GOLDEN: [f32; 64] = [
    0.083956, -0.139179, 0.179041, -0.175045, 0.159377, -0.107186, 0.032891, 0.048961, -0.117791,
    0.166669, -0.176288, 0.174318, -0.130237, 0.068827, 0.012196, -0.091083, -0.047597, -0.044962,
    0.126682, -0.173216, 0.207800, -0.187770, 0.156744, -0.087625, -0.003154, 0.093380, -0.153788,
    0.200463, -0.195218, 0.179487, -0.119588, 0.038768, -0.003172, 0.112186, -0.183073, 0.242309,
    -0.233873, 0.217288, -0.142199, 0.048068, 0.065032, -0.153380, 0.224929, -0.235173, 0.237362,
    -0.173690, 0.097569, 0.014172, 0.026563, -0.136137, 0.224130, -0.250862, 0.270456, -0.211843,
    0.143244, -0.029859, -0.093561, 0.190408, -0.237251, 0.275941, -0.234424, 0.184547, -0.085201,
    -0.038567,
];

fn tiny_cfg() -> Config {
    let mut c = Config::ernie55_small();
    c.stack = Stack::sized([16, 16, 2, 2, 16, 16], 1, 4);
    (c.dense_ffn, c.shared_ffn, c.routed_hidden, c.experts) = (16, 16, 16, 4);
    (c.top_k, c.hca_nope, c.rope, c.q_latent) = (2, 8, 8, 8);
    (c.o_groups, c.o_rank, c.vha_rank, c.sliding_window) = (2, 8, 2, 4);
    (c.mla_heads, c.mla_q_latent, c.mla_latent) = (2, 8, 8);
    (c.mla_nope, c.mla_v_dim, c.hc_mult, c.hc_eps, c.eps) = (8, 8, 2, 0.01, 0.1);
    c.index = Some(Index {
        heads: 2,
        dim: 16,
        keep: 2,
    });
    c.layers = vec![Mixing::Hca, Mixing::Mla];
    c
}

fn check_baidu_golden() -> (f32, f32) {
    let cfg = tiny_cfg();
    let g = program::<Moe>(&cfg);
    let [cos, sin] = hca_rope_tables(&cfg);
    let weights: Vec<HostTensor> = g
        .weights
        .iter()
        .enumerate()
        .map(|(idx, w)| {
            let shape: Vec<usize> =
                w.ty.shape
                    .0
                    .iter()
                    .map(|d| d.poly(&g.dims).unwrap().eval(&|_| None).unwrap() as usize)
                    .collect();
            let key: String = w
                .path
                .iter()
                .map(|s| match s {
                    PathSeg::Field(f) => f.to_string(),
                    PathSeg::Index(i) => i.to_string(),
                })
                .collect::<Vec<_>>()
                .join(".");
            let data = match key.as_str() {
                "hca_cos" => cos.clone(),
                "hca_sin" => sin.clone(),
                "multimax.ranges" => vec![-0.1, 0.1, -0.15, 0.15],
                "multimax.ts" => vec![0.2, -0.1, 0.05, -0.05],
                _ => (0..shape.iter().product())
                    .map(|i| (0.25 * ((idx + 1) as f64 * 1.37 + i as f64 * 0.17).sin()) as f32)
                    .collect(),
            };
            HostTensor::f32(shape, data)
        })
        .collect();
    let got = interpreted(&g, &weights, 1, &[1, 5, 11, 3]);
    (
        cosine_f32(&got, &BAIDU_GOLDEN),
        max_abs_diff(&got, &BAIDU_GOLDEN),
    )
}
