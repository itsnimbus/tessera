//! Vector-decay KDA delta rule parity and shape checks.

use tessera_attention as _;
use tessera_kernels as _;

use tessera_graph::DimName::{Context, Rows, Seqs};
use tessera_interp::{Store, Tensor, run, run_kept};
use tessera_lower::{Device, Pick, Settings, lower};
use tessera_run::{Run, open};
use tessera_run_device::testing::{host, runs};
use tessera_testkit::{Noise, cosine_f32, graphs, max_abs_diff};

fn check_parity(got: &[f32], want: &[f32], label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    assert!(
        got.iter().all(|x| x.is_finite()),
        "{label}: non-finite output"
    );
    assert!(
        want.iter().all(|x| x.is_finite()),
        "{label}: non-finite ref"
    );
    let off = max_abs_diff(got, want);
    let cos = cosine_f32(got, want);
    eprintln!(
        "PARITY {label}: n={} max_abs={off:.3e} cos={cos:.9}",
        got.len()
    );
    assert!(off < 1e-4, "{label}: off by {off:e}");
    assert!(cos > 0.999999, "{label}: cos {cos}");
}

fn noise(shape: Vec<usize>, draws: &mut Noise) -> Tensor {
    let data = (0..shape.iter().product()).map(|_| draws.draw()).collect();
    Tensor::f32(shape, data)
}

fn unit(shape: Vec<usize>, draws: &mut Noise) -> Tensor {
    let dk = *shape.last().unwrap();
    let t = noise(shape, draws);
    let mut x = t.floats().unwrap().to_vec();
    for row in x.chunks_mut(dk) {
        let norm = row.iter().map(|a| a * a).sum::<f32>().sqrt();
        row.iter_mut().for_each(|a| *a /= norm);
    }
    Tensor::f32(t.shape.clone(), x)
}

fn batch_ids(spans: &[(u32, u32, u32)]) -> (Vec<u32>, Vec<u32>) {
    let mut slots = Vec::new();
    let mut positions = Vec::new();
    for &(slot, start, count) in spans {
        for offset in 0..count {
            slots.push(slot);
            positions.push(start + offset);
        }
    }
    (slots, positions)
}

/// Whole and ragged KDA vector decay match the interpreter.
#[test]
fn delta_kda_matches_interp() {
    let g = graphs::delta_rule(&graphs::DeltaRule {
        seqs: 2,
        context: 32,
        max_rows: None,
        heads: 4,
        kv_heads: 2,
        dk: 16,
        dv: 8,
        decay: graphs::Decay::Vector,
        taps: 0,
    });
    let mut draws = Noise(17);
    let inputs = [
        unit(vec![2, 24, 2, 16], &mut draws),
        unit(vec![2, 24, 2, 16], &mut draws),
        noise(vec![2, 24, 4, 8], &mut draws),
        Tensor::f32(
            vec![2, 24, 4, 16],
            (0..2 * 24 * 4 * 16).map(|_| -draws.draw().abs()).collect(),
        ),
        Tensor::f32(
            vec![2, 24, 4],
            (0..2 * 24 * 4)
                .map(|_| (draws.draw() + 1.0) / 2.0)
                .collect(),
        ),
    ];
    let want = run(&g, &[], 0, &inputs).unwrap();
    let native = Settings {
        backend: Pick::Cpu,
        ..host()
    };
    for settings in runs().into_iter().chain([native.clone()]) {
        let device = Device::guess(&settings);
        let plan = lower(&g, 0, &[(Seqs, 2), (Context, 24)], &device).unwrap();
        let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        assert!(names.iter().all(|n| n.ends_with("delta")), "{names:?}");
        let mut runner = open(plan, &settings).unwrap();
        let views: Vec<_> = inputs.iter().map(|t| t.view()).collect();
        let got = runner.run(&views).unwrap().remove(0);
        check_parity(
            got.floats().unwrap(),
            want[0].floats().unwrap(),
            &format!("whole {:?}", settings.backend),
        );
    }

    // Ragged kept state across prefill and decode batches.
    let rg = graphs::delta_rule(&graphs::DeltaRule {
        seqs: 2,
        context: 32,
        max_rows: Some(32),
        heads: 4,
        kv_heads: 2,
        dk: 16,
        dv: 8,
        decay: graphs::Decay::Vector,
        taps: 0,
    });
    let launches: [&[(u32, u32, u32)]; 2] = [&[(0, 0, 12), (1, 0, 7)], &[(0, 12, 1), (1, 7, 2)]];
    for settings in runs().into_iter().chain([native]) {
        let (mut store, mut runner): (Store, Option<Box<dyn Run>>) = (Store::default(), None);
        for batch in launches {
            let (slots, positions) = batch_ids(batch);
            let n = slots.len();
            let step_inputs = [
                unit(vec![n, 2, 16], &mut draws),
                unit(vec![n, 2, 16], &mut draws),
                noise(vec![n, 4, 8], &mut draws),
                Tensor::f32(
                    vec![n, 4, 16],
                    (0..n * 4 * 16).map(|_| -draws.draw().abs()).collect(),
                ),
                Tensor::f32(
                    vec![n, 4],
                    (0..n * 4).map(|_| (draws.draw() + 1.0) / 2.0).collect(),
                ),
                Tensor::u32(vec![n], slots),
                Tensor::u32(vec![n], positions),
            ];
            let want = run_kept(&rg, &[], &mut store, 0, &step_inputs).unwrap();
            let device = Device::guess(&settings);
            let plan = lower(&rg, 0, &[(Seqs, 2), (Rows, n as u64)], &device).unwrap();
            let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
            assert!(names.iter().any(|n| n.ends_with("delta_rows")), "{names:?}");
            let views: Vec<_> = step_inputs.iter().map(|t| t.view()).collect();
            let active = match &mut runner {
                Some(r) => {
                    r.replan(&plan).unwrap();
                    r
                }
                None => runner.insert(open(plan, &settings).unwrap()),
            };
            let got = active.run(&views).unwrap().remove(0);
            check_parity(
                got.floats().unwrap(),
                want[0].floats().unwrap(),
                &format!("ragged {batch:?} {:?}", settings.backend),
            );
        }
    }
}

/// Scalar ragged delta lowers without fallback at decode and prefill.
#[test]
fn delta_scalar_lowering() {
    let g = tessera_testkit::graphs::ragged_delta(8, [48, 16, 128, 128], 2048);
    let dev = Device::guess(&Settings {
        backend: Pick::Gpu(tessera_lower::Backend::Cuda),
        ..host()
    });
    for rows in [1u64, 2048] {
        let plan = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
        let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        let fallbacks = names
            .iter()
            .filter(|n| n.starts_with("cpu_") || n.contains("fallback"))
            .count();
        eprintln!("FALLBACK rows={rows}: steps={names:?} fallbacks={fallbacks}");
        assert_eq!(names, ["delta_rows"]);
        assert_eq!(fallbacks, 0);
    }
}
