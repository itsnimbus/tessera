//! ROCm epilogue and BF16 WMMA selection and parity tests.

use crate::rocm_test::{GpuEnv, check_epi_gpu, check_epi_scaled, rdna3_platform, rocm_gpu_setup};
use tessera_graph::DimName::Rows;
use tessera_graph::{Act, Dim, Graph, Stage};
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Device, Pins, Settings, Shape, Source, lower};
use tessera_testkit::Noise;
use tessera_testkit::graphs::{linear, with_stage};

/// `k`, `n`, `m`, activation, gated, and first kernel.
type Case = (u64, u64, u64, Act, bool, &'static str);

/// `act(x w^T)`, times another input when `mul`.
fn epi_graph(k: u64, n: u64, act: Act, mul: bool) -> Graph {
    let rows = [Dim::bounded(Rows, 2048)];
    let g = with_stage(linear(&rows, k, n), Stage::Act(act), None);
    if !mul {
        return g;
    }
    let ty = g.nodes[g.entries[0].outputs[0].node.0 as usize].ty.clone();
    with_stage(g, Stage::Mul, Some(ty))
}

fn bf16_pins() -> Pins {
    Pins::default().pin("w", BF16_FORM)
}

fn rdna3_dev() -> Device {
    Device::guess(&Settings::default())
        .on(rdna3_platform())
        .pinned(bf16_pins())
}

fn first_kernel(g: &Graph, m: u64, dev: &Device) -> String {
    let plan = lower(g, 0, &[(Rows, m)], dev).unwrap();
    plan.steps[0].kernel.name().to_string()
}

/// Checks that a fused ROCm kernel comes first.
fn check_select(dev: &Device, (k, n, m, act, mul, want): Case) -> Graph {
    let g = epi_graph(k, n, act, mul);
    let plan = lower(&g, 0, &[(Rows, m)], dev).unwrap();
    let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
    let case = format!("k={k} n={n} m={m} act={act:?} mul={mul}");
    assert!(
        names[0].starts_with(want),
        "{case}: want {want}, got {names:?}"
    );
    assert!(
        !names
            .iter()
            .any(|nm| nm.starts_with("tiled") || nm.starts_with("map")),
        "{case}: unfused {names:?}"
    );
    g
}

#[test]
fn rocm_epi_selection() {
    let dev = rdna3_dev();
    for case in [
        // Attention gate: sigmoid(x w^T) * other.
        (2304, 3072, 1, Act::Sigmoid, true, "rocm_gemv_bf16"),
        (2304, 3072, 4, Act::Sigmoid, true, "rocm_mm_bf16_mv"),
        (2304, 3072, 64, Act::Sigmoid, true, "rocm_mm_bf16"),
        (1024, 128, 1, Act::Sigmoid, true, "rocm_gemv_bf16"),
        (1024, 64, 1, Act::Sigmoid, true, "rocm_gemv_bf16"),
        // Router: sigmoid(x w^T) at m=1, m=4 split-K, and prefill.
        (2304, 128, 1, Act::Sigmoid, false, "rocm_gemv_bf16"),
        (2304, 128, 4, Act::Sigmoid, false, "rocm_mm_bf16_mv_sk"),
        (2304, 128, 64, Act::Sigmoid, false, "rocm_mm_bf16"),
        // Cross-pass gates: tanh and tanh(x w^T) * other.
        (64, 2304, 1, Act::Tanh, true, "rocm_gemv_bf16"),
        (64, 2304, 4, Act::Tanh, true, "rocm_mm_bf16_mv"),
        (64, 2304, 64, Act::Tanh, true, "rocm_mm_bf16"),
        (64, 2304, 1, Act::Tanh, false, "rocm_gemv_bf16"),
        (64, 2304, 4, Act::Tanh, false, "rocm_mm_bf16_mv"),
        (64, 2304, 64, Act::Tanh, false, "rocm_mm_bf16"),
    ] {
        check_select(&dev, case);
    }
}

#[test]
fn rocm_bf16_decode_grid() {
    let dev = rdna3_dev();
    let rows = [Dim::bounded(Rows, 2048)];
    for (k, n, m, want_entry, want_across) in [
        (2304u64, 1024u64, 1u64, "rocm_gemv_bf16_r2", 512usize),
        (3072, 2304, 1, "rocm_gemv_bf16_r4", 576),
        (2304, 3072, 1, "rocm_gemv_bf16_r4", 768),
        (2304, 201024, 1, "rocm_gemv_bf16", 12564),
        (2304, 128, 1, "rocm_gemv_bf16_narrow", 128),
        (3072, 2304, 4, "rocm_mm_bf16_mv4", 576),
        (2304, 3072, 4, "rocm_mm_bf16_mv4", 768),
        (2304, 1024, 4, "rocm_mm_bf16_mv4", 256),
        (2304, 201024, 4, "rocm_mm_bf16_mv4", 12564),
    ] {
        let plan = lower(&linear(&rows, k, n), 0, &[(Rows, m)], &dev).unwrap();
        let kernel = &plan.steps[0].kernel;
        let Source::Fixed { entry, .. } = kernel.source() else {
            panic!("k={k} n={n} m={m}: not a fixed source");
        };
        let Some(Shape::Grid { across, .. }) = kernel.shape() else {
            panic!("k={k} n={n} m={m}: not a grid");
        };
        assert_eq!(
            (entry, across),
            (want_entry, want_across),
            "k={k} n={n} m={m}"
        );
    }
}

#[test]
fn rocm_epi_gpu_parity() {
    let Some((settings, platform)) = rocm_gpu_setup() else {
        return;
    };
    let dev = Device::default().on(platform.clone()).pinned(bf16_pins());
    let mut env = GpuEnv {
        settings: &settings,
        platform: &platform,
        draws: Noise(0xE110_516A),
    };
    for case in [
        (2304, 3072, 1, Act::Sigmoid, true, "rocm_gemv_bf16"),
        (1024, 128, 1, Act::Sigmoid, true, "rocm_gemv_bf16"),
        (1024, 64, 1, Act::Sigmoid, true, "rocm_gemv_bf16"),
        (264, 1025, 1, Act::Sigmoid, true, "rocm_gemv_bf16"),
        (512, 2305, 1, Act::Sigmoid, true, "rocm_gemv_bf16"),
        (2304, 3072, 4, Act::Sigmoid, true, "rocm_mm_bf16_mv"),
        (2304, 128, 4, Act::Sigmoid, true, "rocm_mm_bf16_mv_sk"),
        (256, 512, 64, Act::Sigmoid, true, "rocm_mm_bf16"),
        (2304, 128, 4, Act::Sigmoid, false, "rocm_mm_bf16_mv_sk"),
        (2304, 128, 64, Act::Sigmoid, false, "rocm_mm_bf16"),
        (64, 2304, 1, Act::Tanh, true, "rocm_gemv_bf16"),
        (64, 2304, 4, Act::Tanh, true, "rocm_mm_bf16_mv"),
        (64, 256, 64, Act::Tanh, true, "rocm_mm_bf16"),
        (64, 2304, 1, Act::Tanh, false, "rocm_gemv_bf16"),
        (64, 2304, 4, Act::Tanh, false, "rocm_mm_bf16_mv"),
        (64, 256, 64, Act::Tanh, false, "rocm_mm_bf16"),
    ] {
        let g = check_select(&dev, case);
        let (k, n, m, _, mul, _) = case;
        let mut shapes = vec![vec![m as usize, k as usize]];
        if mul {
            shapes.push(vec![m as usize, n as usize]);
        }
        check_epi_gpu(&g, bf16_pins(), m, &shapes, 0.99999, &mut env);
    }
}

#[test]
fn rocm_bf16_wmma_selection() {
    let dev = rdna3_dev();
    let rows = [Dim::bounded(Rows, 2048)];
    for (k, n, m, want) in [
        (48u64, 128u64, 16u64, "rocm_mm_bf16"),
        (2304, 128, 16, "rocm_mm_bf16_sk"),
        (2304, 3072, 16, "rocm_mm_bf16"),
        (2304, 3072, 64, "rocm_mm_bf16"),
        (2304, 3072, 256, "rocm_mm_bf16"),
        (2304, 201024, 128, "rocm_mm_bf16"),
    ] {
        let got = first_kernel(&linear(&rows, k, n), m, &dev);
        assert_eq!(got, want, "k={k} n={n} m={m}");
    }
}

#[test]
fn rocm_bf16_wmma_parity() {
    let Some((settings, platform)) = rocm_gpu_setup() else {
        return;
    };
    let dev = Device::default().on(platform.clone()).pinned(bf16_pins());
    let mut env = GpuEnv {
        settings: &settings,
        platform: &platform,
        draws: Noise(0xBF16_77AA),
    };
    let rows = [Dim::bounded(Rows, 2048)];
    for (k, n, m, scale, gated) in [
        (48u64, 100u64, 16u64, 1.0f32, false),
        (2304, 128, 16, 1.0, false),
        (256, 300, 47, 1.0, false),
        (2304, 128, 64, 1.0, false),
        (512, 512, 192, 1.0, false),
        (256, 512, 128, 1.0e5, false),
        (256, 512, 64, 1.0, true),
        (256, 512, 192, 1.0, true),
    ] {
        let g = if gated {
            epi_graph(k, n, Act::Sigmoid, true)
        } else {
            linear(&rows, k, n)
        };
        let got = first_kernel(&g, m, &dev);
        assert!(got.starts_with("rocm_mm_bf16"), "k={k} n={n} m={m}: {got}");
        let mut shapes = vec![vec![m as usize, k as usize]];
        if gated {
            shapes.push(vec![m as usize, n as usize]);
        }
        check_epi_scaled(&g, bf16_pins(), m, &shapes, scale, 0.99995, &mut env);
    }
}
