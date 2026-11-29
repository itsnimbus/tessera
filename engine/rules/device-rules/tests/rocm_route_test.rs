//! Selection and ROCm GPU parity tests for `rocm_route`.

use tessera_device_rules::rocm_route_source;
use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::Platform;
use tessera_graph::DimName::{self, Rows, TopK};
use tessera_graph::{DType, Dim, EntryKind, Graph, PathSeg, Port, Role, TensorType};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Device, Limits, Pins, Settings, lower};
use tessera_run::open;
use tessera_run::testing::runs;
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{Model, Vector, Weights};

const WIDTH: DimName = DimName::named("Width");

fn route_graph(width: u64, k: u64, with_bias: bool, scale: f32) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, 128),
        Dim::fixed(WIDTH, width),
        Dim::fixed(TopK, k),
    ]);
    let [scores] = m.entry(
        EntryKind::Step,
        [Port {
            role: Role::Tokens,
            ty: TensorType::new([Rows, WIDTH], DType::F32),
        }],
    );
    let picked = if with_bias {
        let mut path = vec![PathSeg::Field("router_bias".into())];
        let bias = Vector::declare(&m, &mut path, &[WIDTH.into()]);
        scores.add_vector(&bias)
    } else {
        scores.clone()
    };
    let ids = picked.top_k(TopK);
    let norm = scores.take(&ids).unit_sum();
    let gates = if (scale - 1.0).abs() > 0.0 {
        norm.scale(scale)
    } else {
        norm
    };
    m.finish([(Role::Logits, &gates), (Role::Positions, &ids)])
}

fn topk_graph(width: u64, k: u64) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, 64),
        Dim::fixed(WIDTH, width),
        Dim::fixed(TopK, k),
    ]);
    let [scores] = m.entry(
        EntryKind::Step,
        [Port {
            role: Role::Tokens,
            ty: TensorType::new([Rows, WIDTH], DType::F32),
        }],
    );
    let ids = scores.top_k(TopK);
    m.finish([(Role::Positions, &ids)])
}

#[test]
fn rocm_route_entries() {
    let src = rocm_route_source();
    for entry in ["rocm_route_wave", "rocm_route_wide"] {
        assert!(src.contains(entry), "missing {entry}");
    }
}

#[test]
fn rocm_route_selection() {
    let mut plat = Platform::assumed(Limits {
        group_bytes: 64 * 1024,
        ..Limits::assumed()
    });
    plat.backend = "rocm".into();
    plat.arch = "gfx1151".into();
    plat.name = "gfx1151".into();
    plat.units = 40;
    let dev = Device::guess(&Settings::default()).on(plat);
    let dev_bf16 = dev.clone().pinned(Pins::all(BF16_FORM));

    // Fused biased and unbiased routers collapse to one step.
    for (width, k, bias, scale, rows, use_bf16) in [
        (128u64, 8u64, true, 8.0f32, 1u64, false),
        (128, 8, true, 8.0, 4, true),
        (128, 8, true, 8.0, 64, false),
        (64, 4, false, 1.0, 4, false),
        (512, 16, true, 2.5, 4, false),
    ] {
        let g = route_graph(width, k, bias, scale);
        let d = if use_bf16 { &dev_bf16 } else { &dev };
        let plan = lower(&g, 0, &[(Rows, rows)], d).unwrap();
        assert_eq!(plan.steps.len(), 1, "w={width} k={k} rows={rows}");
        assert_eq!(plan.steps[0].kernel.name(), "rocm_moe_route");
    }

    // Standalone small-width top_k picks rocm_topk_small, wide declines.
    for (width, k) in [(128u64, 8u64), (512, 16)] {
        let plan = lower(&topk_graph(width, k), 0, &[(Rows, 4)], &dev).unwrap();
        assert_eq!(plan.steps.len(), 1);
        assert_eq!(plan.steps[0].kernel.name(), "rocm_topk_small");
    }
    let big = lower(&topk_graph(4096, 8), 0, &[(Rows, 2)], &dev).unwrap();
    assert!(
        big.steps
            .iter()
            .all(|s| s.kernel.name() != "rocm_topk_small"),
        "width=4096 must not pick rocm_topk_small"
    );
}

#[test]
fn rocm_route_parity() {
    if picked() != Some(Backend::Rocm) {
        return;
    }
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Rocm)) else {
        return;
    };
    let probe = lower(
        &topk_graph(32, 4),
        0,
        &[(Rows, 1)],
        &Device::guess(&settings),
    )
    .unwrap();
    let platform = open(probe, &settings).unwrap().platform();
    let dev = Device::guess(&settings).on(platform);
    let dev_bf16 = dev.clone().pinned(Pins::all(BF16_FORM));
    let mut rng = Noise(7331);

    for (rows, width, k, bias, scale, use_bf16) in [
        (1usize, 128usize, 8usize, true, 8.0f32, false),
        (4, 128, 8, true, 8.0, true),
        (64, 128, 8, true, 8.0, false),
        (4, 64, 4, false, 1.0, false),
        (3, 512, 16, true, 2.5, false),
    ] {
        let g = route_graph(width as u64, k as u64, bias, scale);
        let d = if use_bf16 { &dev_bf16 } else { &dev };
        let plan = lower(&g, 0, &[(Rows, rows as u64)], d).unwrap();
        assert_eq!(plan.steps.len(), 1);
        assert_eq!(plan.steps[0].kernel.name(), "rocm_moe_route");

        let mut sc: Vec<f32> = (0..rows * width)
            .map(|_| 0.1 + 0.8 * rng.draw().abs())
            .collect();
        // Force exact ties and -inf to test tie-breaking.
        sc[0] = 0.75;
        sc[3] = 0.75;
        sc[width - 1] = f32::NEG_INFINITY;
        let inputs = vec![Tensor::f32(vec![rows, width], sc)];
        let weights = if bias {
            let mut bv: Vec<f32> = (0..width)
                .map(|i| ((i % 7) as f32 - 3.0) * 0.0625)
                .collect();
            bv[0] = 0.125;
            bv[3] = 0.125;
            vec![Tensor::f32(vec![width], bv)]
        } else {
            vec![]
        };
        let want = run(&g, &weights, 0, &inputs).unwrap();
        let mut runner = open(plan, &settings).unwrap();
        for (i, w) in weights.iter().enumerate() {
            runner.load(i as u32, w.view()).unwrap();
        }
        let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
        let got = runner.run(&views).unwrap();

        let g_diff = max_abs_diff(got[0].floats().unwrap(), want[0].floats().unwrap());
        assert!(g_diff < 1e-5, "w={width} k={k} gates diff={g_diff}");
        assert_eq!(
            got[1].indices().unwrap(),
            want[1].indices().unwrap(),
            "w={width} k={k} ids mismatch"
        );
    }

    for (rows, width, k) in [
        (2usize, 8usize, 2usize),
        (4, 256, 8),
        (3, 512, 16),
        (2, 4, 6),
    ] {
        let g = topk_graph(width as u64, k as u64);
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        assert_eq!(plan.steps.len(), 1);
        assert_eq!(plan.steps[0].kernel.name(), "rocm_topk_small");

        let mut sc: Vec<f32> = (0..rows * width).map(|_| rng.draw()).collect();
        sc[0] = 1.0;
        if width > 2 {
            sc[2] = 1.0;
            sc[width - 1] = f32::NEG_INFINITY;
        }
        let inputs = vec![Tensor::f32(vec![rows, width], sc)];
        let want = run(&g, &[], 0, &inputs).unwrap();
        let mut runner = open(plan, &settings).unwrap();
        let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
        let got = runner.run(&views).unwrap();
        assert_eq!(
            got[0].indices().unwrap(),
            want[0].indices().unwrap(),
            "topk w={width} k={k} mismatch"
        );
    }
}
