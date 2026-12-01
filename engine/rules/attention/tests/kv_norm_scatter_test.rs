//! Verifies fused per-head norm and kept-cache scatter.

use tessera_attention as _;
use tessera_kernels as _;

use tessera_graph::DimName::{Context, HeadDim, KvHeads, Rows, Seqs};
use tessera_graph::{DType, Dim, Graph, Role, Size, TensorType};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::{Device, View, lower};
use tessera_run::{Run, open};
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{EntryKind, Mask, Model, Port};

fn norm_scatter_graph(window: Option<u64>, is_clip: bool) -> Graph {
    let dims = vec![
        Dim {
            name: Seqs,
            size: Size::Fixed(2),
        },
        Dim {
            name: Context,
            size: Size::Bounded(32),
        },
        Dim {
            name: KvHeads,
            size: Size::Fixed(4),
        },
        Dim {
            name: HeadDim,
            size: Size::Fixed(64),
        },
        Dim {
            name: Rows,
            size: Size::Bounded(32),
        },
    ];
    let m = Model::new(dims);
    let tok = Port {
        role: Role::Tokens,
        ty: TensorType::new([Rows, KvHeads, HeadDim], DType::F32),
    };
    let id = |role| Port {
        role,
        ty: TensorType::new([Rows], DType::U32),
    };
    let [q, k, v, slots, pos] = m.entry(
        EntryKind::Step,
        [
            tok.clone(),
            tok.clone(),
            tok,
            id(Role::Slots),
            id(Role::Positions),
        ],
    );
    let kept = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
    let (keys, vals) = (m.kept(kept.clone()), m.kept(kept));
    let by = [&slots, &pos];
    let k_norm = if is_clip {
        k.l2_clip(4.0, 1e-6)
    } else {
        k.rms(1e-6)
    };
    let v_norm = v.rms(1e-6);
    let (k_app, v_app) = (k_norm.append(&keys, by), v_norm.append(&vals, by));
    let mask = window.map_or(Mask::Causal, Mask::Back);
    let out = m.attend_rows(mask, 0.125, [&q, &k_app, &v_app], by, None);
    m.finish([(Role::Logits, &out)])
}

#[test]
fn kv_norm_scatter_matches() {
    let mut draws = Noise(73);
    for (window, is_clip, expect) in [
        (None, true, "l2_clip_scatter"),
        (Some(12), true, "l2_clip_scatter"),
        (Some(12), false, "rms_scatter"),
    ] {
        let g = norm_scatter_graph(window, is_clip);
        let batches: [(Vec<u32>, Vec<u32>); 2] = [
            (vec![0; 10], (0..10).collect()),
            (vec![0, 0, 0, 1, 1, 1, 1], vec![10, 11, 12, 0, 1, 2, 3]),
        ];
        for settings in runs() {
            let mut store = Store::default();
            let mut runner: Option<Box<dyn Run>> = None;
            for (slots, pos) in &batches {
                let n = slots.len();
                let inputs = [
                    Tensor::f32(vec![n, 4, 64], (0..n * 256).map(|_| draws.draw()).collect()),
                    Tensor::f32(vec![n, 4, 64], (0..n * 256).map(|_| draws.draw()).collect()),
                    Tensor::f32(vec![n, 4, 64], (0..n * 256).map(|_| draws.draw()).collect()),
                    Tensor::u32(vec![n], slots.clone()),
                    Tensor::u32(vec![n], pos.clone()),
                ];
                let want = run_kept(&g, &[], &mut store, 0, &inputs).unwrap();
                let mut dev = Device::guess(&settings).favoring("kv_norm_scatter");
                if window.is_some() {
                    dev.knobs.parse("kv_norm_scatter:vec=1").unwrap();
                }
                let plan = lower(&g, 0, &[(Context, 32), (Rows, n as u64)], &dev).unwrap();
                if settings.gpu().is_some() {
                    assert!(
                        plan.steps.iter().any(|s| s.kernel.name() == expect),
                        "expected {expect} in {:?}",
                        plan.steps
                            .iter()
                            .map(|s| s.kernel.name())
                            .collect::<Vec<_>>()
                    );
                }
                if let Some(r) = runner.as_mut() {
                    r.replan(&plan).unwrap();
                } else {
                    runner = Some(open(plan, &settings).unwrap());
                }
                let views: Vec<View> = inputs.iter().map(Tensor::view).collect();
                let got = runner.as_mut().unwrap().run(&views).unwrap().remove(0);
                let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
                assert!(
                    off < 1e-4,
                    "win={window:?} clip={is_clip} n={n}: off {off:e}"
                );
            }
        }
    }
}
