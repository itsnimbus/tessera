//! Tunable schedule knob tests for `tiled_metal`.

use tessera_kernels as _;
use tessera_linear as _;
use tessera_metal_linear as _;

use tessera_graph::DimName::Rows;
use tessera_graph::{Dim, Graph};
use tessera_interp::{Tensor, run};
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Compute, Device, Knobs, Limits, Pins, Plan, Platform, Source, lower};
use tessera_run::open;
use tessera_run_device::testing::{host, runs};
use tessera_testkit::graphs::linear_then;
use tessera_testkit::{Noise, cosine_f32};

const RULE: &str = "tiled_metal";

fn matmul_graph(k: u64, n: u64) -> Graph {
    linear_then(&[Dim::bounded(Rows, 4096)], [k, n], |_, p| p)
}

fn entries(plan: &Plan) -> Vec<&'static str> {
    plan.steps
        .iter()
        .filter_map(|s| match s.kernel.source() {
            Source::Fixed { entry, .. } if s.rule == RULE => Some(entry),
            _ => None,
        })
        .collect()
}

fn metal_dev(arch: &str, knobs: Knobs) -> Device {
    let mut dev = Device::guess(&host())
        .on(Platform {
            backend: "metal".into(),
            arch: arch.into(),
            name: format!("Apple {arch}"),
            units: 20,
            bandwidth: 273e9,
            ..Platform::assumed(Limits {
                msl_bfloat: true,
                ..Limits::assumed()
            })
        })
        .favoring(RULE)
        .pinned(Pins::all(BF16_FORM))
        .with_compute(Compute::Bf16);
    dev.knobs = knobs;
    dev
}

fn lowered_entries(g: &Graph, arch: &str, rows: u64, specs: &[&str]) -> Vec<&'static str> {
    let mut knobs = Knobs::default();
    for spec in specs {
        knobs.parse(spec).unwrap();
    }
    let dev = metal_dev(arch, knobs);
    entries(&lower(g, 0, &[(Rows, rows)], &dev).unwrap())
}

#[test]
fn knobs_override_schedule() {
    let g = matmul_graph(256, 256);

    // tile=1..5 forces each compiled tile shape.
    assert_eq!(
        lowered_entries(&g, "apple9", 64, &["tiled_metal:tile=1"]),
        ["tiled_bf16_8x64"]
    );
    assert_eq!(
        lowered_entries(&g, "apple9", 64, &["tiled_metal:tile=2"]),
        ["tiled_metal_bf16_32x32"]
    );
    assert_eq!(
        lowered_entries(&g, "apple9", 64, &["tiled_metal:tile=3"]),
        ["tiled_metal_bf16_64x32"]
    );
    assert_eq!(
        lowered_entries(&g, "apple9", 64, &["tiled_metal:tile=4"]),
        ["tiled_metal_bf16"]
    );
    assert_eq!(
        lowered_entries(&g, "apple9", 64, &["tiled_metal:tile=5"]),
        ["tiled_metal_bf16_64x64"]
    );

    // min_rows=16 enables tiled_metal at m=16 for n=256.
    assert!(lowered_entries(&g, "apple9", 16, &[]).is_empty());
    assert_eq!(
        lowered_entries(&g, "apple9", 16, &["tiled_metal:min_rows=16"]),
        ["tiled_metal_bf16"]
    );

    // small_tile_max=32 keeps 8x64 tile up to m=24.
    assert_eq!(
        lowered_entries(
            &g,
            "apple9",
            24,
            &["tiled_metal:min_rows=16", "tiled_metal:small_tile_max=32"]
        ),
        ["tiled_bf16_8x64"]
    );

    // big_groups=4 promotes 64x256 from 32x64 to 64x64.
    assert_eq!(lowered_entries(&g, "apple9", 64, &[]), ["tiled_metal_bf16"]);
    assert_eq!(
        lowered_entries(&g, "apple9", 64, &["tiled_metal:big_groups=4"]),
        ["tiled_metal_bf16_64x64"]
    );

    // small_m_min=4 admits m=4 on n=1024 without raising wide_m_min.
    let g_mid = matmul_graph(256, 1024);
    assert!(lowered_entries(&g_mid, "apple9", 4, &[]).is_empty());
    assert_eq!(
        lowered_entries(&g_mid, "apple9", 4, &["tiled_metal:small_m_min=4"]),
        ["tiled_bf16_8x64"]
    );
}

#[test]
fn knobs_scoped_rows_chip() {
    let g = matmul_graph(256, 256);
    let specs = &[
        "tiled_metal:tile=5,rows=64,chip=apple9",
        "tiled_metal:min_rows=16,rows=16,chip=apple9",
    ];

    // Matching (rows, chip) applies scoped overrides.
    assert_eq!(
        lowered_entries(&g, "apple9", 64, specs),
        ["tiled_metal_bf16_64x64"]
    );
    assert_eq!(
        lowered_entries(&g, "apple9", 16, specs),
        ["tiled_metal_bf16"]
    );

    // Non-matching chip falls back to defaults.
    assert_eq!(
        lowered_entries(&g, "apple8", 64, specs),
        ["tiled_metal_bf16"]
    );
    assert!(lowered_entries(&g, "apple8", 16, specs).is_empty());

    // Non-matching rows falls back to defaults.
    assert_eq!(
        lowered_entries(&g, "apple9", 96, specs),
        ["tiled_metal_bf16"]
    );
}

#[test]
fn knobs_tuned_parity() {
    let Some(settings) = runs().into_iter().find(|s| s.gpu().is_some()) else {
        return;
    };
    let plat = Device::guess(&settings).platform;
    if plat.backend != "metal" || !plat.limits.msl_bfloat {
        return;
    }
    let mut draws = Noise(223);
    let (m_rows, k, n) = (37usize, 256u64, 131u64);
    let g = matmul_graph(k, n);
    let w_raw: Vec<f32> = (0..(n * k) as usize).map(|_| draws.draw()).collect();
    let w = Tensor::f32(vec![n as usize, k as usize], BF16_FORM.roundtrip(&w_raw));
    let x = Tensor::f32(
        vec![m_rows, k as usize],
        (0..m_rows * k as usize).map(|_| draws.draw()).collect(),
    );
    let want = run(&g, std::slice::from_ref(&w), 0, std::slice::from_ref(&x)).unwrap();
    let want_f = want[0].floats().unwrap();
    assert!(want_f.iter().all(|v| v.is_finite()));

    let tiles = [
        ("tiled_metal:tile=1", "tiled_bf16_8x64"),
        ("tiled_metal:tile=2", "tiled_metal_bf16_32x32"),
        ("tiled_metal:tile=3", "tiled_metal_bf16_64x32"),
        ("tiled_metal:tile=4", "tiled_metal_bf16"),
        ("tiled_metal:tile=5", "tiled_metal_bf16_64x64"),
    ];
    for (spec, expect_entry) in tiles {
        let mut dev = Device::guess(&settings)
            .favoring(RULE)
            .pinned(Pins::all(BF16_FORM))
            .with_compute(Compute::Bf16);
        dev.knobs.parse(spec).unwrap();
        let plan = lower(&g, 0, &[(Rows, m_rows as u64)], &dev).unwrap();
        assert_eq!(entries(&plan), [expect_entry], "{spec}");
        let mut runner = open(plan, &settings).unwrap();
        runner.load(0, w.view()).unwrap();
        let got = runner.run(&[x.view()]).unwrap().remove(0);
        let got_f = got.floats().unwrap();
        assert_eq!(got_f.len(), want_f.len());
        assert!(got_f.iter().all(|v| v.is_finite()), "non-finite {spec}");
        let cos = cosine_f32(got_f, want_f);
        assert!(cos > 0.999, "{spec}: cos {cos}");
    }
}
