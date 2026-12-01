//! Tests for CUDA attention split-K and dispatch knobs.

mod common;

use tessera_attention as _;
use tessera_cuda_rocm_attention as _;

use common::kept_graph_cfg;
use tessera_graph::DimName::{Context, Rows};
use tessera_graph::Mask;
use tessera_lower::form::FP8_FORM;
use tessera_lower::{Device, Knobs, Limits, Pins, Platform, Shape, lower};

fn cuda_device(specs: &[&str]) -> Device {
    let mut knobs = Knobs::default();
    for spec in specs {
        knobs.parse(spec).unwrap();
    }
    let plat = Platform {
        backend: "cuda".into(),
        arch: "sm_120".into(),
        name: "NVIDIA GB10".into(),
        units: 48,
        bandwidth: 273e9,
        ..Platform::host(Limits::assumed())
    };
    let mut dev = Device::default()
        .on(plat)
        .pinned(Pins::default().kept(FP8_FORM))
        .favoring("fast_gqa_attend");
    dev.knobs = knobs;
    dev
}

fn gqa_splits(specs: &[&str], rows: u64) -> usize {
    let g = kept_graph_cfg(Mask::Causal, 4096, rows, 32, 8, 128, false);
    let dev = cuda_device(specs);
    let plan = lower(&g, 0, &[(Rows, rows), (Context, 4096)], &dev).unwrap();
    let step = plan
        .steps
        .iter()
        .find(|s| s.kernel.name() == "fast_gqa_attend")
        .expect("expected fast_gqa_attend in plan");
    match step.launches()[0].shape {
        Shape::Grid { across, .. } => across,
        other => panic!("unexpected launch shape: {other:?}"),
    }
}

#[test]
fn attend_knob_bounds() {
    let mut knobs = Knobs::default();
    for spec in [
        "fast_mla_attend:split_goal=64",
        "fast_mla_attend:split_cap=4",
        "fast_mla_attend:i4_v512_min_rows=8",
        "fast_mla_attend:i4_wide_min_heads=64",
        "fast_mla_attend_64:split_goal=128",
        "fast_mla_attend_64:split_cap=8",
        "fast_gqa_attend:split_goal=32",
        "fast_gqa_attend:split_cap=2",
        "fast_indexer:qt_small_rows=16",
        "fast_indexer:qt_small_tile_keys=512",
        "fast_indexer:qt_long_keys=16384",
        "fast_indexer:qt_long_tile_keys=4096",
        "fast_group_index:score_batch=32",
    ] {
        knobs.parse(spec).unwrap();
    }
    for bad in [
        "fast_mla_attend:split_goal=0",
        "fast_mla_attend:split_cap=64",
        "fast_gqa_attend:split_cap=0",
        "fast_indexer:qt_small_tile_keys=16",
        "fast_group_index:score_batch=256",
    ] {
        assert!(knobs.parse(bad).is_err(), "expected {bad} to fail");
    }
}

#[test]
fn gqa_split_knobs_lower() {
    assert_eq!(gqa_splits(&[], 2), 16);
    assert_eq!(gqa_splits(&["fast_gqa_attend:split_cap=2"], 2), 2);
    assert_eq!(gqa_splits(&["fast_gqa_attend:split_goal=64"], 2), 4);
    assert_eq!(
        gqa_splits(
            &[
                "fast_gqa_attend:split_goal=64",
                "fast_gqa_attend:split_cap=2"
            ],
            2
        ),
        2
    );
    assert_eq!(
        gqa_splits(
            &["fast_gqa_attend:splits=1", "fast_gqa_attend:split_goal=64"],
            2
        ),
        1
    );
}
