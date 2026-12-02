//! Verifies native Metal block-quantized decode against CPU reference.

use tessera_kernels as _;
use tessera_linear as _;
use tessera_metal_linear as _;

use tessera_gpukit::platform::{Asked, Platform};
use tessera_graph::Dim;
use tessera_graph::DimName::Rows;
use tessera_interp::{Tensor, run};
use tessera_lower::form::named;
use tessera_lower::{Backend, Device, Knobs, Pick, Pins, Shape, Source, lower};
use tessera_run::open;
use tessera_run_device::testing::{host, runs};
use tessera_testkit::{Noise, cosine_f32, graphs, max_abs_diff};

fn check_cases(seed: u64, cases: &[(u64, u64)], rows: &[usize], split: bool) {
    let Some(settings) = runs()
        .into_iter()
        .find(|s| matches!(s.backend, Pick::Gpu(Backend::Metal)))
    else {
        return;
    };
    let mut draws = Noise(seed);
    let fill = |shape: Vec<usize>, d: &mut Noise| {
        let len: usize = shape.iter().product();
        Tensor::f32(shape, (0..len).map(|_| d.draw()).collect())
    };
    for &(k, n) in cases {
        let g = graphs::linear(&[Dim::bounded(Rows, 16)], k, n);
        let w = fill(vec![n as usize, k as usize], &mut draws);
        for name in ["mxfp8", "q8_0", "int4_g32", "q4_0"] {
            let form = named(name).unwrap();
            let rounded = form.roundtrip(w.floats().unwrap());
            let weights = [Tensor::f32(w.shape.clone(), rounded)];
            for &m in rows {
                let x = fill(vec![m, k as usize], &mut draws);
                let want = run(&g, &weights, 0, std::slice::from_ref(&x)).unwrap();
                let device = Device::guess(&settings)
                    .favoring("block_metal")
                    .pinned(Pins::all(form));
                let plan = lower(&g, 0, &[(Rows, m as u64)], &device).unwrap();
                let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
                let expected: Vec<&str> = if split {
                    vec![form.suffixed("block_metal"), "block_metal_reduce"]
                } else {
                    vec![form.suffixed("block_metal")]
                };
                assert_eq!(names, expected, "m={m} {name} {k}x{n}");
                let mut runner = open(plan, &settings).unwrap();
                runner.load(0, weights[0].view()).unwrap();
                let got = runner.run(&[x.view()]).unwrap().remove(0);
                let (got, want) = (got.floats().unwrap(), want[0].floats().unwrap());
                let off = max_abs_diff(got, want);
                let cos = cosine_f32(got, want);
                assert!(
                    off < 2e-3 && cos > 0.99999,
                    "{name} {m}x{k}->{n}: off={off:e} cos={cos}"
                );
            }
        }
    }
}

#[test]
fn block_metal_matches() {
    check_cases(
        77,
        &[(32, 7), (96, 17), (512, 96), (64, 2112), (128, 3200)],
        &[1, 2, 4, 5, 7, 8, 9],
        false,
    );
}

#[test]
fn split_k_matches() {
    // Odd nblk, non-multiple-of-32 N, and drafter split-K geometry.
    check_cases(131, &[(2080, 577), (2304, 576)], &[5, 6, 7, 8], true);
}

#[test]
fn split_k_select() {
    let apple = Platform::new(Asked {
        backend: "metal",
        arch: "apple9".into(),
        name: "apple9".into(),
        driver: String::new(),
        limits: tessera_gpukit::Limits::assumed(),
        units: 0,
        bandwidth: 0.0,
        integrated: true,
        memory: 0,
    });
    let form = named("int4_g32").unwrap();
    let cases = [
        (1u64, 576u64, 2304u64, 1usize),
        (4, 576, 2304, 1),
        (9, 576, 2304, 1),
        (8, 576, 2016, 1),
        (5, 576, 2048, 8),
        (8, 576, 2304, 8),
        (8, 2304, 4096, 8),
        (8, 2304, 6912, 8),
        (8, 3072, 2304, 6),
        (8, 4096, 2304, 1),
        (8, 6912, 2304, 1),
    ];
    for (m, n, k, want_splits) in cases {
        let g = graphs::linear(&[Dim::bounded(Rows, 16)], k, n);
        let dev = Device::guess(&host())
            .on(apple.clone())
            .favoring("block_metal")
            .pinned(Pins::all(form));
        let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
        let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        if want_splits > 1 {
            assert_eq!(
                names,
                ["block_metal_int4_g32", "block_metal_reduce"],
                "{m}x{n}x{k}"
            );
            let launch = plan.steps[0].kernel.launches(&plan.steps[0]).remove(0);
            assert!(
                matches!(launch.shape, Shape::Grid { down, .. } if down == want_splits),
                "{m}x{n}x{k}: {:?}",
                launch.shape
            );
        } else {
            assert_eq!(names, ["block_metal_int4_g32"], "{m}x{n}x{k}");
        }
    }
}

fn metal_dev(arch: &str, specs: &[&str]) -> Device {
    let apple = Platform::new(Asked {
        backend: "metal",
        arch: arch.into(),
        name: arch.into(),
        driver: String::new(),
        limits: tessera_gpukit::Limits::assumed(),
        units: 0,
        bandwidth: 0.0,
        integrated: true,
        memory: 0,
    });
    let mut knobs = Knobs::default();
    for spec in specs {
        knobs.parse(spec).unwrap();
    }
    let mut dev = Device::guess(&host())
        .on(apple)
        .favoring("block_metal")
        .pinned(Pins::all(named("int4_g32").unwrap()));
    dev.knobs = knobs;
    dev
}

fn first_launch(
    m: u64,
    n: u64,
    k: u64,
    arch: &str,
    specs: &[&str],
) -> (&'static str, usize, usize) {
    let g = graphs::linear(&[Dim::bounded(Rows, 16)], k, n);
    let plan = lower(&g, 0, &[(Rows, m)], &metal_dev(arch, specs)).unwrap();
    let step = &plan.steps[0];
    let entry = match step.kernel.source() {
        Source::Fixed { entry, .. } => entry,
        _ => panic!("expected fixed metal source"),
    };
    let launch = step.kernel.launches(step).remove(0);
    let Shape::Grid { across, down, .. } = launch.shape else {
        panic!("expected grid launch");
    };
    (entry, across, down)
}

#[test]
fn knobs_override_schedule() {
    // small_n toggles m=1 int4_g32 entry and cols per threadgroup.
    assert_eq!(
        first_launch(1, 1024, 256, "apple9", &[]),
        ("bm_int4_g32_m1_c2", 128, 1)
    );
    assert_eq!(
        first_launch(1, 1024, 256, "apple9", &["block_metal:small_n=512"]),
        ("bm_int4_g32_m1", 32, 1)
    );

    // Direct splits overrides auto split-K on MMA rows.
    assert_eq!(
        first_launch(8, 576, 2304, "apple9", &["block_metal:splits=4"]).2,
        4
    );
    assert_eq!(
        first_launch(8, 576, 2304, "apple9", &["block_metal:splits=1"]).2,
        1
    );

    // Threshold knobs control auto split-K eligibility and ceiling.
    assert_eq!(
        first_launch(8, 576, 1024, "apple9", &["block_metal:split_min_k=1024"]).2,
        4
    );
    assert_eq!(
        first_launch(8, 576, 2304, "apple9", &["block_metal:max_splits=3"]).2,
        3
    );
    assert_eq!(
        first_launch(8, 576, 2304, "apple9", &["block_metal:goal_tgs=36"]).2,
        2
    );
    assert_eq!(
        first_launch(8, 576, 2304, "apple9", &["block_metal:min_kblocks=24"]).2,
        3
    );
    assert_eq!(
        first_launch(8, 4096, 2304, "apple9", &["block_metal:max_ntiles=128"]).2,
        4
    );
}

#[test]
fn knobs_scoped_rows_chip() {
    let specs = &[
        "block_metal:splits=3,rows=8,chip=apple9",
        "block_metal:small_n=512,rows=1,chip=apple9",
    ];
    assert_eq!(first_launch(8, 576, 2304, "apple9", specs).2, 3);
    assert_eq!(first_launch(8, 576, 2304, "apple8", specs).2, 8);
    assert_eq!(first_launch(6, 576, 2304, "apple9", specs).2, 8);
    assert_eq!(
        first_launch(1, 1024, 256, "apple9", specs).0,
        "bm_int4_g32_m1"
    );
    assert_eq!(
        first_launch(1, 1024, 256, "apple8", specs).0,
        "bm_int4_g32_m1_c2"
    );
}

#[test]
fn knobs_tuned_parity() {
    let Some(settings) = runs()
        .into_iter()
        .find(|s| matches!(s.backend, Pick::Gpu(Backend::Metal)))
    else {
        return;
    };
    let form = named("int4_g32").unwrap();
    let mut draws = Noise(271);
    let cases: &[(usize, u64, u64, &str)] = &[
        (1, 256, 1025, "block_metal:small_n=512"),
        (5, 2080, 577, "block_metal:splits=1"),
        (5, 2080, 577, "block_metal:splits=4"),
    ];
    for &(m, k, n, spec) in cases {
        let g = graphs::linear(&[Dim::bounded(Rows, 16)], k, n);
        let w_raw: Vec<f32> = (0..(n * k) as usize).map(|_| draws.draw()).collect();
        let w = [Tensor::f32(
            vec![n as usize, k as usize],
            form.roundtrip(&w_raw),
        )];
        let x = Tensor::f32(
            vec![m, k as usize],
            (0..m * k as usize).map(|_| draws.draw()).collect(),
        );
        let want = run(&g, &w, 0, std::slice::from_ref(&x)).unwrap();
        let mut dev = Device::guess(&settings)
            .favoring("block_metal")
            .pinned(Pins::all(form));
        dev.knobs.parse(spec).unwrap();
        let plan = lower(&g, 0, &[(Rows, m as u64)], &dev).unwrap();
        let mut runner = open(plan, &settings).unwrap();
        runner.load(0, w[0].view()).unwrap();
        let got = runner.run(&[x.view()]).unwrap().remove(0);
        let (got_f, want_f) = (got.floats().unwrap(), want[0].floats().unwrap());
        assert!(got_f.iter().all(|v| v.is_finite()), "non-finite {spec}");
        assert!(want_f.iter().all(|v| v.is_finite()));
        let off = max_abs_diff(got_f, want_f);
        let cos = cosine_f32(got_f, want_f);
        assert!(off < 2e-3 && cos > 0.99999, "{spec}: off={off:e} cos={cos}");
    }
}
