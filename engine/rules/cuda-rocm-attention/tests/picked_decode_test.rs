//! Selection and GPU parity tests for picked QSA decode attention.

use tessera_attention as _;
use tessera_cuda_rocm_attention as _;

mod common;
use common::test_platform;
use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::DimName::{Context, HeadDim, Heads, KvHeads, Picks, Rows, Seqs};
use tessera_graph::{DType, Dim, EntryKind, Graph, Mask, Port, Role, TensorType};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, Load as Stored};
use tessera_lower::{Device, Knobs, Pins, Recipe, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::Model;

fn picked_kept_graph(
    seqs: u64,
    ctx: u64,
    heads: u64,
    kv_heads: u64,
    dim: u64,
    picks: u64,
) -> Graph {
    let m = Model::new(vec![
        Dim::fixed(Seqs, seqs),
        Dim::bounded(Context, ctx),
        Dim::bounded(Rows, 64),
        Dim::fixed(Heads, heads),
        Dim::fixed(KvHeads, kv_heads),
        Dim::fixed(HeadDim, dim),
        Dim::fixed(Picks, picks),
    ]);
    let port = |role, ty| Port { role, ty };
    let kv_ty = TensorType::new([Rows, KvHeads, HeadDim], DType::F32);
    let kept = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
    let (kk, vk) = (m.kept(kept.clone()), m.kept(kept));
    let [q, k, v, sl, po, ids] = m.entry(
        EntryKind::Step,
        [
            port(
                Role::Tokens,
                TensorType::new([Rows, Heads, HeadDim], DType::F32),
            ),
            port(Role::Tokens, kv_ty.clone()),
            port(Role::Tokens, kv_ty),
            port(Role::Slots, TensorType::new([Rows], DType::U32)),
            port(Role::Positions, TensorType::new([Rows], DType::U32)),
            port(Role::Picks, TensorType::new([Rows, Picks], DType::U32)),
        ],
    );
    let by = [&sl, &po];
    let (ka, va) = (k.append(&kk, by), v.append(&vk, by));
    let out = m.attend_rows(
        Mask::Causal,
        (dim as f32).sqrt().recip(),
        [&q, &ka, &va],
        by,
        Some(&ids),
    );
    m.finish([(Role::Logits, &out)])
}

#[test]
fn picked_decode_selects() {
    let plat = test_platform("cuda", "sm_120", 48 << 10);
    let g = picked_kept_graph(2, 8192, 16, 2, 256, 2048);
    for (rows, kv_form) in [
        (1u64, F32_FORM),
        (4, F32_FORM),
        (1, BF16_FORM),
        (1, FP8_FORM),
    ] {
        let dev = Device::default()
            .on(plat.clone())
            .pinned(Pins::default().kept(kv_form));
        let plan = lower(&g, 0, &[(Context, 4096), (Rows, rows)], &dev).unwrap();
        let rules: Vec<_> = plan.steps.iter().map(|s| s.rule).collect();
        assert!(
            rules.contains(&"cuda_decode_sunk") && !rules.contains(&"listed_attend"),
            "rows={rows} kv={} got {rules:?}",
            kv_form.name()
        );
    }
    let mut dev = Device::default().on(plat);
    assert!(
        lower(&g, 0, &[(Context, 1024), (Rows, 8)], &dev)
            .unwrap()
            .steps
            .iter()
            .any(|s| s.rule == "cuda_decode_sunk")
    );
    dev.knobs.parse("cuda_decode_sunk:max_rows=4").unwrap();
    assert!(
        lower(&g, 0, &[(Context, 1024), (Rows, 8)], &dev)
            .unwrap()
            .steps
            .iter()
            .all(|s| s.rule != "cuda_decode_sunk")
    );
}

fn draw_quant(shape: Vec<usize>, rng: &mut Noise, form: &'static dyn Stored) -> Tensor {
    let raw: Vec<f32> = (0..shape.iter().product())
        .map(|_| rng.draw() * 0.4)
        .collect();
    let vals = if form.name() == "f32" {
        raw
    } else {
        form.unpack_all(&form.pack(&raw))
    };
    Tensor::f32(shape, vals)
}

fn check_step(
    g: &Graph,
    store: &mut Store,
    runner: &mut dyn tessera_run::Run,
    inputs: &[Tensor; 6],
    tol: f32,
    tag: &str,
) {
    let want = run_kept(g, &[], store, 0, inputs).unwrap();
    let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
    let got = runner.run(&views).unwrap().remove(0);
    let (gv, wv) = (got.floats().unwrap(), want[0].floats().unwrap());
    let (diff, cos) = (max_abs_diff(gv, wv), cosine_f32(gv, wv));
    assert!(
        diff < tol && cos > 0.999,
        "{tag}: diff={diff:.3e} cos={cos:.6}"
    );
}

#[test]
fn picked_decode_cuda_parity() {
    let Some(settings) = (picked() == Some(Backend::Cuda))
        .then(|| runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)))
        .flatten()
    else {
        return;
    };
    let g = picked_kept_graph(2, 256, 16, 2, 256, 32);
    let probe = lower(
        &g,
        0,
        &[(Context, 128), (Rows, 1)],
        &Device::guess(&settings),
    )
    .unwrap();
    let plat = open(probe, &settings).unwrap().platform();

    let mut rng = Noise(0x95A0_D256);
    for (kv_form, tol) in [(F32_FORM, 1e-4f32), (BF16_FORM, 2e-2), (FP8_FORM, 6e-2)] {
        for (rows, splits) in [(1usize, 1usize), (1, 4), (4, 1), (4, 4)] {
            let mut knobs = Knobs::default();
            knobs
                .parse(&format!("cuda_decode_sunk:splits={splits}"))
                .unwrap();
            let dev = Device::default()
                .on(plat.clone())
                .with(&Recipe {
                    shape: knobs,
                    ..Recipe::default()
                })
                .pinned(Pins::default().kept(kv_form));
            let plan = lower(&g, 0, &[(Context, 128), (Rows, rows as u64)], &dev).unwrap();
            assert!(plan.steps.iter().any(|s| s.rule == "cuda_decode_sunk"));
            let (mut runner, mut store) = (open(plan, &settings).unwrap(), Store::default());
            let steps = if rows == 1 { 36usize } else { 18usize };
            for step in 0..steps {
                let (slots, pos): (Vec<u32>, Vec<u32>) = if rows == 1 {
                    (vec![0], vec![step as u32])
                } else {
                    let b = (step * 2) as u32;
                    (vec![0, 1, 0, 1], vec![b, b, b + 1, b + 1])
                };
                let mut ids = vec![u32::MAX; rows * 32];
                for r in 0..rows {
                    let cur = pos[r] as usize;
                    let (count, stride) = if cur >= 31 && step + 1 == steps {
                        (32, 1)
                    } else {
                        ((cur / 2 + 1).min(32), 2)
                    };
                    for p in 0..count {
                        ids[r * 32 + p] = (p * stride) as u32;
                    }
                }
                let inputs = [
                    draw_quant(vec![rows, 16, 256], &mut rng, F32_FORM),
                    draw_quant(vec![rows, 2, 256], &mut rng, kv_form),
                    draw_quant(vec![rows, 2, 256], &mut rng, kv_form),
                    Tensor::u32(vec![rows], slots),
                    Tensor::u32(vec![rows], pos),
                    Tensor::u32(vec![rows, 32], ids),
                ];
                let tag = format!(
                    "kv={} rows={rows} splits={splits} step={step}",
                    kv_form.name()
                );
                check_step(&g, &mut store, &mut *runner, &inputs, tol, &tag);
            }
        }
    }
}
