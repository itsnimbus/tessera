//! Selection and CUDA parity tests for the wide-row top-k.

mod common;

use tessera_cuda_kernels as _;
use tessera_kernels as _;
use tessera_rocm_kernels as _;

use common::tuned;
use tessera_device::module_text;
use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::{
    DType, Dim, DimName, Entry, EntryKind, Graph, Node, NodeId, Op, Output, Port, Role, Select,
    TensorType,
};
use tessera_interp::{Tensor, run};
use tessera_lower::module::module;
use tessera_lower::{Device, Limits, Platform, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::Noise;

const SPLIT: [&str; 3] = ["fast_top_k_hist", "fast_top_k_filter", "fast_top_k"];
const ROW: [&str; 1] = ["fast_top_k_row"];

/// Kernel names of the plan for one size.
fn picks(dev: &Device, rows: u64, width: u64, k: u64) -> Vec<&'static str> {
    let g = topk_graph(rows, width, k);
    let sizes = [(DimName::Rows, rows), (DimName::Context, width)];
    let plan = lower(&g, 0, &sizes, dev).unwrap();
    plan.steps.iter().map(|s| s.kernel.name()).collect()
}

fn topk_graph(rows: u64, width: u64, k: u64) -> Graph {
    let mut g = Graph::new(vec![
        Dim::bounded(DimName::Rows, rows),
        Dim::bounded(DimName::Context, width),
        Dim::fixed(DimName::TopK, k),
    ]);
    let x_ty = TensorType::new([DimName::Rows, DimName::Context], DType::F32);
    let out_ty = TensorType::new([DimName::Rows, DimName::TopK], DType::U32);
    let x = NodeId(0);
    g.nodes.push(Node {
        op: Op::Input { entry: 0, port: 0 },
        args: vec![],
        ty: x_ty.clone(),
        numerics: None,
    });
    let top = NodeId(1);
    g.nodes.push(Node {
        op: Op::Select(Select::TopK {
            k: DimName::TopK.into(),
        }),
        args: vec![x],
        ty: out_ty,
        numerics: None,
    });
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs: vec![Port {
            role: Role::Tokens,
            ty: x_ty,
        }],
        outputs: vec![Output {
            role: Role::Logits,
            node: top,
        }],
    });
    g
}

#[test]
fn topk_flattens_and_selects() {
    let src = module_text(module("kernels/topk", tessera_lower::Backend::Cuda).unwrap());
    for entry in [
        "tessera_topk_hist(",
        "tessera_topk_filter(",
        "tessera_topk_finish(",
        "tessera_topk_row(",
    ] {
        assert!(src.contains(entry), "missing {entry}");
    }
    let cuda = Platform {
        backend: "cuda".into(),
        arch: "sm_120".into(),
        name: "NVIDIA RTX PRO 6000".into(),
        units: 188,
        bandwidth: 1800e9,
        ..Platform::host(Limits::assumed())
    };
    let dev = Device::default().on(cuda);
    for (rows, width) in [(1u64, 65_536u64), (8, 65_536), (8, 262_144)] {
        assert_eq!(picks(&dev, rows, width, 2048), SPLIT);
    }

    // Prefill rows with wide context select single-launch fast_top_k_row.
    for (rows, width) in [(256u64, 65_536u64), (256, 262_144), (2048, 16_384)] {
        assert_eq!(picks(&dev, rows, width, 2048), ROW);
    }

    // Single-split rows below row-kernel width threshold decline.
    let narrow = picks(&dev, 256, 8_192, 2048);
    assert!(narrow.iter().all(|n| !n.starts_with("fast_top_k")));

    // The knobs set the split count and the least width.
    let split = tuned(&dev, &["fast_top_k:splits=4"]);
    assert_eq!(picks(&split, 256, 65_536, 2048), SPLIT);
    let few = tuned(&dev, &["fast_top_k:target_ctas=1"]);
    assert_eq!(picks(&dev, 64, 65_536, 2048), SPLIT);
    assert_eq!(picks(&few, 64, 65_536, 2048), ROW);
    let wide = tuned(&dev, &["fast_top_k:min_width=131072"]);
    let declined = picks(&wide, 8, 65_536, 2048);
    assert!(declined.iter().all(|n| !n.starts_with("fast_top_k")));

    // Dispatch threshold knobs steer k, row-kernel, and split boundaries.
    let small_k = tuned(&dev, &["fast_top_k:min_k=16"]);
    assert_eq!(picks(&small_k, 1, 65_536, 16), SPLIT);
    let low_row = tuned(
        &dev,
        &[
            "fast_top_k:target_ctas=1",
            "fast_top_k:row_min_rows=8",
            "fast_top_k:row_min_width=8192",
        ],
    );
    assert_eq!(picks(&low_row, 8, 8_192, 2048), ROW);
    let one_split = tuned(&dev, &["fast_top_k:split_width=65536"]);
    assert_eq!(picks(&one_split, 64, 65_536, 2048), ROW);
    let capped = tuned(&dev, &["fast_top_k:target_splits=1"]);
    assert_eq!(picks(&capped, 64, 65_536, 2048), ROW);

    // Occupancy define knobs specialize the generated CUDA defines.
    let occ = tuned(
        &dev,
        &[
            "topk:hist_groups=6",
            "topk:filter_groups=5",
            "topk:finish_groups=4",
            "topk:row_groups=2",
        ],
    );
    let g = topk_graph(1, 65_536, 2048);
    let sizes = [(DimName::Rows, 1), (DimName::Context, 65_536)];
    let base_plan = lower(&g, 0, &sizes, &dev).unwrap();
    let occ_plan = lower(&g, 0, &sizes, &occ).unwrap();
    assert_ne!(
        base_plan.steps[0].kernel.load_key(),
        occ_plan.steps[0].kernel.load_key()
    );
    let tessera_lower::Source::Fixed { text, .. } = occ_plan.steps[0].kernel.source() else {
        panic!("expected fixed cuda source");
    };
    let cuda_src = text[tessera_lower::Backend::Cuda];
    assert!(
        cuda_src.contains("#define TOPK_HIST_GROUPS 6"),
        "{cuda_src}"
    );
    assert!(
        cuda_src.contains("#define TOPK_FILTER_GROUPS 5"),
        "{cuda_src}"
    );
    assert!(
        cuda_src.contains("#define TOPK_FINISH_GROUPS 4"),
        "{cuda_src}"
    );
    assert!(cuda_src.contains("#define TOPK_ROW_GROUPS 2"), "{cuda_src}");
}

/// Knobs to run, and whether they force the split kernels.
const TUNES: [(&[&str], bool); 4] = [
    (&[], false),
    (&["fast_top_k:splits=4"], true),
    (&["fast_top_k:target_ctas=16"], false),
    (
        &[
            "topk:hist_groups=6",
            "topk:filter_groups=5",
            "topk:finish_groups=4",
            "topk:row_groups=2",
        ],
        false,
    ),
];

#[test]
fn cuda_topk_parity() {
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let probe_sizes = [(DimName::Rows, 1), (DimName::Context, 65_536)];
    let probe = lower(
        &topk_graph(1, 65_536, 64),
        0,
        &probe_sizes,
        &Device::guess(&settings),
    )
    .unwrap();
    let platform = open(probe, &settings).unwrap().platform();
    let dev = Device::guess(&settings).on(platform);
    let mut rng = Noise(4099);

    for (rows, width, k) in [
        (1usize, 65_536usize, 2048usize),
        (8, 16_384, 64),
        (256, 16_384, 256),
    ] {
        let g = topk_graph(rows as u64, width as u64, k as u64);
        let sizes = [
            (DimName::Rows, rows as u64),
            (DimName::Context, width as u64),
        ];
        // Steps of 1/8 put many equal entries at the threshold.
        for step in [0.0f32, 0.125] {
            let mut x: Vec<f32> = (0..rows * width).map(|_| rng.draw()).collect();
            if step > 0.0 {
                for v in &mut x {
                    *v = (*v / step).round() * step;
                }
            }
            x[0] = 4.0;
            x[2] = 4.0;
            x[width - 1] = f32::NEG_INFINITY;
            let inputs = vec![Tensor::f32(vec![rows, width], x)];
            let want = run(&g, &[], 0, &inputs).unwrap();
            for (knobs, split) in TUNES {
                let plan = lower(&g, 0, &sizes, &tuned(&dev, knobs)).unwrap();
                let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
                if rows >= 64 && !split {
                    assert_eq!(names, ROW, "{knobs:?} rows={rows}");
                } else {
                    assert_eq!(names, SPLIT, "{knobs:?} rows={rows}");
                }
                let mut runner = open(plan, &settings).unwrap();
                let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
                let got = runner.run(&views).unwrap();
                assert_eq!(
                    got[0].indices().unwrap(),
                    want[0].indices().unwrap(),
                    "{knobs:?} rows={rows} w={width} k={k} step={step}"
                );
            }
        }
    }
}
