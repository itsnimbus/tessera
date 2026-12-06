use crate::dense::TILED_RULE;
use tessera_graph::{Act, Dim, DimName::Rows};
use tessera_interp::Tensor;
use tessera_lower::{Device, Pick, Settings};
use tessera_testkit::{Noise, max_abs_diff, weights};

/// CPU row stages after a product match the interpreter.
#[test]
fn cpu_row_stages() {
    let settings = Settings {
        backend: Pick::Cpu,
        ..tessera_run_device::testing::host()
    };
    let sizes = [(Rows, 3)];
    let acts = [
        Act::GeluTanh,
        Act::Silu,
        Act::Sigmoid,
        Act::Relu,
        Act::Softplus,
        Act::Exp,
        Act::Tanh,
        Act::SignedSqrt,
    ];
    for act in acts {
        let g = tessera_testkit::graphs::finished(&[Dim::bounded(Rows, 4)], [32, 32], act);
        let mut noise = Noise(9);
        let stored = weights(&g, &mut noise);
        let ports = g.entries[0].inputs.iter();
        let inputs: Vec<Tensor> = ports
            .map(|p| tessera_testkit::fill(&g, &p.ty, &sizes, &mut noise).unwrap())
            .collect();
        let want = tessera_interp::run(&g, &stored, 0, &inputs).unwrap();
        let device = Device::guess(&settings).favoring(TILED_RULE);
        let plan = tessera_lower::lower(&g, 0, &sizes, &device).unwrap();
        assert!(plan.steps.iter().any(|s| s.rule == TILED_RULE));
        let mut runner = tessera_run::open(plan, &settings).unwrap();
        for (at, w) in stored.iter().enumerate() {
            runner.load(at as u32, w.view()).unwrap();
        }
        let feeds: Vec<_> = inputs.iter().map(Tensor::view).collect();
        let got = runner.run(&feeds).unwrap().remove(0);
        let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
        assert!(off < 1e-4, "{act:?}: off by {off:e}");
    }
}

/// CPU RMS norm (weighted and plain) matches the interpreter.
#[test]
fn cpu_rms_parity() {
    let settings = Settings {
        backend: Pick::Cpu,
        ..tessera_run_device::testing::host()
    };
    for width in [17u64, 64] {
        let g = tessera_testkit::graphs::residual_norm(&[Dim::bounded(Rows, 8)], width);
        let sizes = [(Rows, 7)];
        let mut noise = Noise(19);
        let stored = weights(&g, &mut noise);
        let inputs: Vec<Tensor> = g.entries[0]
            .inputs
            .iter()
            .map(|p| tessera_testkit::fill(&g, &p.ty, &sizes, &mut noise).unwrap())
            .collect();
        let want = tessera_interp::run(&g, &stored, 0, &inputs).unwrap();
        let device = Device::guess(&settings).favoring("cpu_rms_norm");
        let plan = tessera_lower::lower(&g, 0, &sizes, &device).unwrap();
        assert_eq!(
            plan.steps
                .iter()
                .filter(|s| s.rule == "cpu_rms_norm")
                .count(),
            2
        );
        let feeds: Vec<_> = inputs.iter().map(Tensor::view).collect();
        let runners = [
            tessera_run::open(plan.clone(), &settings).unwrap(),
            tessera_run_device::testing::lockstep(plan, &settings).unwrap(),
        ];
        for mut runner in runners {
            for (at, w) in stored.iter().enumerate() {
                runner.load(at as u32, w.view()).unwrap();
            }
            let got = runner.run(&feeds).unwrap().remove(0);
            let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
            assert!(off < 1e-4, "width={width}: off by {off:e}");
        }
    }
}
