//! Lowering and ROCm GPU parity tests for fused `rocm_lmhead_argmax`.

use tessera_device_rules::rocm_lmhead_argmax_source;
use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::Platform;
use tessera_graph::DimName::{self, Hidden, Rows, TopK, Vocab};
use tessera_graph::{Act, DType, Dim, EntryKind, Graph, Port, Role, Shape, TensorType};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_lower::form::{BF16_FORM, Pins};
use tessera_lower::{Device, Limits, Settings, lower};
use tessera_run::open;
use tessera_run::testing::runs;
use tessera_trace::{Embed, Model, Weights};

const UNPAD: DimName = DimName::named("Unpad");

fn rocm_device() -> Device {
    Device::guess(&Settings::default())
        .on(Platform {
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
        .pinned(Pins::all(BF16_FORM))
}

fn lmhead_graph(rows: u64, k: u64, vocab: u64, unpadded: u64, cap: Option<f32>) -> Graph {
    let m = Model::new(vec![
        Dim::fixed(Rows, rows),
        Dim::fixed(Hidden, k),
        Dim::fixed(Vocab, vocab),
        Dim::fixed(UNPAD, unpadded),
        Dim::fixed(TopK, 1),
    ]);
    let mut path = Vec::new();
    let head = Embed::declare(&m, &mut path, &[Vocab.into(), Hidden.into()]);
    let [x] = m.entry(
        EntryKind::Step,
        [Port {
            role: Role::Logits,
            ty: TensorType::new(Shape(vec![Rows.into(), Hidden.into()]), DType::F32),
        }],
    );
    let mut logits = x.unembed(&head);
    if unpadded < vocab {
        logits = logits.slice(1, 0u64, UNPAD);
    }
    if let Some(c) = cap {
        logits = logits.scale(c.recip()).act(Act::Tanh).scale(c);
    }
    let out = logits.top_k(TopK);
    m.finish([(Role::Tokens, &out)])
}

#[test]
fn lmhead_argmax_lowers() {
    let src = rocm_lmhead_argmax_source();
    assert!(src.contains("rocm_lmhead_part"));
    assert!(src.contains("rocm_lmhead_fin"));
    let dev = rocm_device();
    for (rows, vocab, unpadded, cap) in [
        (1, 201_024, 200_058, Some(30.0)),
        (8, 201_024, 200_058, Some(30.0)),
        (4, 16_384, 16_384, None),
    ] {
        let g = lmhead_graph(rows, 2304, vocab, unpadded, cap);
        let plan = lower(&g, 0, &[], &dev).expect("lowers");
        let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        assert!(
            names.contains(&"rocm_lmhead_part") && names.contains(&"rocm_lmhead_fin"),
            "rows={rows} unpadded={unpadded} cap={cap:?} got {names:?}"
        );
    }
}

#[test]
fn lmhead_argmax_parity() {
    if picked() != Some(Backend::Rocm) {
        return;
    }
    let Some(settings) = runs()
        .into_iter()
        .find(|s| s.backend != tessera_lower::Pick::Host)
    else {
        return;
    };
    let (rows, k, vocab, unpadded) = (8usize, 256usize, 20_104usize, 20_058usize);
    let g = lmhead_graph(
        rows as u64,
        k as u64,
        vocab as u64,
        unpadded as u64,
        Some(30.0),
    );
    let mut x = vec![0.0f32; rows * k];
    for (i, v) in x.iter_mut().enumerate() {
        *v = (((i * 37) % 101) as f32 - 50.0) * 0.02;
    }
    let mut w = vec![0.0f32; vocab * k];
    for (i, v) in w.iter_mut().enumerate() {
        *v = (((i * 19 + 7) % 89) as f32 - 44.0) * 0.015;
    }
    let winners = [0usize, 63, 64, 127, 10_001, 19_999, 20_056, 20_057];
    for (r, &col) in winners.iter().enumerate() {
        for j in 0..k {
            w[col * k + j] = if x[r * k + j] >= 0.0 { 0.5 } else { -0.5 };
        }
    }
    let w_bf16 = BF16_FORM.unpack_all(&BF16_FORM.pack(&w));
    let xt = Tensor::f32(vec![rows, k], x);
    let wt = Tensor::f32(vec![vocab, k], w_bf16);
    let want = run(&g, std::slice::from_ref(&wt), 0, std::slice::from_ref(&xt)).unwrap()[0]
        .view()
        .to_u32()
        .unwrap();
    let device = Device::guess(&settings).pinned(Pins::all(BF16_FORM));
    let plan = lower(&g, 0, &[], &device).unwrap();
    let mut runner = open(plan, &settings).unwrap();
    runner.load(0, wt.view()).unwrap();
    let got = runner.run(&[xt.view()]).unwrap()[0]
        .view()
        .to_u32()
        .unwrap();
    assert_eq!(got, want);
}
