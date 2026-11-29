//! Selection and ROCm GPU parity tests for `rocm_argmax`.

use tessera_device_rules::rocm_argmax_source;
use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::Platform;
use tessera_graph::DimName::{self, Rows, TopK};
use tessera_graph::{DType, Dim, EntryKind, Graph, Port, Role, TensorType};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_lower::{Device, Limits, Settings, lower};
use tessera_run::open;
use tessera_run::testing::runs;
use tessera_trace::Model;

const WIDTH: DimName = DimName::named("Width");

fn rocm_device() -> Device {
    Device::guess(&Settings::default()).on(Platform {
        backend: "rocm".into(),
        name: "gfx1151".into(),
        memory: 96 << 30,
        integrated: true,
        limits: Limits {
            lanes: 32,
            ..Limits::default()
        },
        ..Platform::default()
    })
}

fn argmax_graph(rows: usize, width: usize, dtype: DType) -> Graph {
    let m = Model::new(vec![
        Dim::fixed(Rows, rows as u64),
        Dim::fixed(WIDTH, width as u64),
        Dim::fixed(TopK, 1),
    ]);
    let [x] = m.entry(
        EntryKind::Step,
        [Port {
            role: Role::Logits,
            ty: TensorType::new([Rows, WIDTH], dtype),
        }],
    );
    let out = x.top_k(TopK);
    m.finish([(Role::Tokens, &out)])
}

#[test]
fn rocm_argmax_lowers() {
    let src = rocm_argmax_source();
    assert!(src.contains("rocm_argmax_row"));
    assert!(src.contains("rocm_argmax_part"));
    assert!(src.contains("rocm_argmax_fin"));

    let steps = |rows, width, dtype| -> Vec<&'static str> {
        let g = argmax_graph(rows, width, dtype);
        let plan = lower(&g, 0, &[], &rocm_device()).unwrap();
        plan.steps.iter().map(|s| s.kernel.name()).collect()
    };
    // Split-width path for few rows and large unaligned vocab.
    assert_eq!(
        steps(1, 200_058, DType::F32),
        vec!["rocm_argmax_part", "rocm_argmax_fin"]
    );
    assert_eq!(
        steps(8, 200_058, DType::Bf16),
        vec!["rocm_argmax_part", "rocm_argmax_fin"]
    );
    // Single-launch path for >=32 rows or small widths.
    assert_eq!(steps(64, 200_058, DType::F32), vec!["rocm_argmax_row"]);
    assert_eq!(steps(32, 200_058, DType::Bf16), vec!["rocm_argmax_row"]);
    assert_eq!(steps(4, 513, DType::F32), vec!["rocm_argmax_row"]);
}

#[test]
fn rocm_argmax_parity() {
    if picked() != Some(Backend::Rocm) {
        return;
    }
    let Some(settings) = runs()
        .into_iter()
        .find(|s| s.backend != tessera_lower::Pick::Host)
    else {
        return;
    };
    let device = Device::guess(&settings);
    for (rows, width) in [(1, 200_058), (8, 16_387), (32, 200_058), (64, 1_027)] {
        let g = argmax_graph(rows, width, DType::F32);
        let mut data: Vec<f32> = (0..rows * width)
            .map(|i| (((i as u32).wrapping_mul(2_654_435_761)) as i32 as f32) * 1e-8)
            .collect();
        // Inject tie-break and NaN edge cases on row 0.
        data[3] = 42.0;
        data[width - 2] = 42.0;
        data[0] = f32::NAN;
        let x = Tensor::f32(vec![rows, width], data);
        let want = run(&g, &[], 0, std::slice::from_ref(&x)).unwrap()[0]
            .view()
            .to_u32()
            .unwrap();
        let plan = lower(&g, 0, &[], &device).unwrap();
        let mut runner = open(plan, &settings).unwrap();
        let got = runner.run(&[x.view()]).unwrap()[0].view().to_u32().unwrap();
        assert_eq!(got, want, "mismatch on {rows}x{width}");
    }
}
