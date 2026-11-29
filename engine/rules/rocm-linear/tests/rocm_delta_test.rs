//! Selection and ROCm GPU parity tests for `rocm_delta_rows`.

use tessera_attention as _;
use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::Platform;
use tessera_graph::DimName::{HeadDim, Heads, Hidden, KvHeads, Rows, Seqs};
use tessera_graph::{DType, Dim, Graph, Role};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::{Device, Limits, PEEK, Settings, Source, lower};
use tessera_rocm_linear::rocm_delta_source;
use tessera_run::open;
use tessera_run::testing::runs;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::{EntryKind, Model, Port, TensorType};

fn delta_graph(seqs: u64, heads: u64, kv_heads: u64, dk: u64, dv: u64, max_rows: u64) -> Graph {
    let m = Model::new(vec![
        Dim::fixed(Seqs, seqs),
        Dim::fixed(Heads, heads),
        Dim::fixed(KvHeads, kv_heads),
        Dim::fixed(HeadDim, dk),
        Dim::fixed(Hidden, dv),
        Dim::bounded(Rows, max_rows),
    ]);
    let port = |role, ty| Port { role, ty };
    let q_ty = TensorType::new([Rows, KvHeads, HeadDim], DType::F32);
    let v_ty = TensorType::new([Rows, Heads, Hidden], DType::F32);
    let g_ty = TensorType::new([Rows, Heads], DType::F32);
    let id_ty = TensorType::new([Rows], DType::U32);
    let [q, k, v, decay, rate, slots, pos] = m.entry(
        EntryKind::Step,
        [
            port(Role::Tokens, q_ty.clone()),
            port(Role::Tokens, q_ty),
            port(Role::Tokens, v_ty),
            port(Role::Tokens, g_ty.clone()),
            port(Role::Tokens, g_ty),
            port(Role::Slots, id_ty.clone()),
            port(Role::Positions, id_ty),
        ],
    );
    let state = m.kept(TensorType::new([Seqs, Heads, HeadDim, Hidden], DType::F32));
    let out = m.delta_rows(
        1.0 / (dk as f32).sqrt(),
        &state,
        [&q, &k, &v],
        [&decay, &rate],
        [&slots, &pos],
    );
    m.finish([(Role::Logits, &out)])
}

fn norm_keys(shape: Vec<usize>, width: usize, rng: &mut Noise) -> Tensor {
    let n: usize = shape.iter().product();
    let mut data = vec![0.0f32; n];
    for row in data.chunks_mut(width) {
        let mut sq = 0.0f32;
        for v in row.iter_mut() {
            *v = rng.draw();
            sq += *v * *v;
        }
        let inv = sq.sqrt().max(1e-6).recip();
        for v in row.iter_mut() {
            *v *= inv;
        }
    }
    Tensor::f32(shape, data)
}

fn draw_f32(shape: Vec<usize>, scale: f32, bias: f32, rng: &mut Noise) -> Tensor {
    let n: usize = shape.iter().product();
    Tensor::f32(shape, (0..n).map(|_| rng.draw() * scale + bias).collect())
}

#[test]
fn rocm_delta_entries() {
    let src = rocm_delta_source();
    for entry in ["rocm_delta_dec_128", "rocm_delta_128", "rocm_delta_64"] {
        assert!(src.contains(entry), "missing {entry}");
    }
}

#[test]
fn rocm_delta_selection() {
    let mut plat = Platform::assumed(Limits {
        group_bytes: 64 * 1024,
        ..Limits::assumed()
    });
    plat.backend = "rocm".into();
    plat.arch = "gfx1151".into();
    plat.units = 40;
    plat.bandwidth = 256e9;
    let dev = Device::guess(&Settings::default()).on(plat);
    for (dk, rows, want) in [
        (128u64, 1u64, "rocm_delta_dec_128"),
        (128, 4, "rocm_delta_dec_128"),
        (128, 8, "rocm_delta_dec_128"),
        (128, 64, "rocm_delta_128"),
        (128, 2048, "rocm_delta_128"),
        (64, 1, "rocm_delta_64"),
        (64, 64, "rocm_delta_64"),
    ] {
        let g = delta_graph(8, 48, 16, dk, 128, 2048);
        let plan = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
        assert_eq!(plan.steps.len(), 1, "dk={dk} rows={rows}");
        let step = &plan.steps[0];
        assert_eq!(step.kernel.name(), "rocm_delta_rows");
        let Source::Fixed { entry, .. } = step.kernel.source() else {
            panic!("expected fixed source for dk={dk} rows={rows}");
        };
        assert_eq!(entry, want, "dk={dk} rows={rows}");
        let peek_plan = lower(&g, 0, &[(Rows, rows), (PEEK, 1)], &dev).unwrap();
        assert!(
            peek_plan.steps[0].kernel.commit().is_some(),
            "missing commit twin for dk={dk} rows={rows}"
        );
    }
}

#[test]
fn rocm_delta_parity() {
    if picked() != Some(Backend::Rocm) {
        return;
    }
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Rocm)) else {
        return;
    };
    let dev = Device::guess(&settings);
    let mut rng = Noise(0xDE17_A128);

    // Multi-step decode, verify, reset, filler, and prefill parity.
    for (dk, rows_list) in [(64usize, vec![1usize, 8, 64]), (128, vec![1, 8, 256])] {
        let (seqs, heads, kv_heads, dv) = (2usize, 8usize, 4usize, 128usize);
        let g = delta_graph(
            seqs as u64,
            heads as u64,
            kv_heads as u64,
            dk as u64,
            dv as u64,
            512,
        );
        for rows in rows_list {
            let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
            assert_eq!(plan.steps[0].kernel.name(), "rocm_delta_rows");
            let mut store = Store::default();
            let mut runner = open(plan, &settings).unwrap();
            for step in 0..3u32 {
                let mut slots = Vec::with_capacity(rows);
                let mut pos = Vec::with_capacity(rows);
                for r in 0..rows {
                    let s = (r % seqs) as u32;
                    let p = if step == 0 && r < seqs {
                        0
                    } else if rows == 8 && r == 4 {
                        // Filler row repeating previous position.
                        step * 4 + (r / seqs) as u32 - 1
                    } else {
                        step * (rows / seqs).max(1) as u32 + (r / seqs) as u32
                    };
                    slots.push(s);
                    pos.push(p);
                }
                let inputs = [
                    norm_keys(vec![rows, kv_heads, dk], dk, &mut rng),
                    norm_keys(vec![rows, kv_heads, dk], dk, &mut rng),
                    draw_f32(vec![rows, heads, dv], 0.3, 0.0, &mut rng),
                    draw_f32(vec![rows, heads], 0.2, -0.3, &mut rng),
                    draw_f32(vec![rows, heads], 0.2, 0.3, &mut rng),
                    Tensor::u32(vec![rows], slots),
                    Tensor::u32(vec![rows], pos),
                ];
                let want = run_kept(&g, &[], &mut store, 0, &inputs).unwrap();
                let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
                let got = runner.run(&views).unwrap().remove(0);
                let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
                let diff = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
                assert!(
                    cos >= 0.99999 && diff < 2e-4,
                    "dk={dk} rows={rows} step={step}: cos={cos:.6} diff={diff:.3e}"
                );
            }
        }
    }

    // Peek forward range leaves kept state intact across repeated runs.
    let g = delta_graph(1, 8, 4, 128, 128, 16);
    let plan = lower(&g, 0, &[(Rows, 4), (PEEK, 1)], &dev).unwrap();
    let fwd = plan.forward();
    let out = plan.outputs[0].clone();
    let mut runner = open(plan, &settings).unwrap();
    let inputs = [
        norm_keys(vec![4, 4, 128], 128, &mut rng),
        norm_keys(vec![4, 4, 128], 128, &mut rng),
        draw_f32(vec![4, 8, 128], 0.3, 0.0, &mut rng),
        draw_f32(vec![4, 8], 0.2, -0.3, &mut rng),
        draw_f32(vec![4, 8], 0.2, 0.3, &mut rng),
        Tensor::u32(vec![4], vec![0; 4]),
        Tensor::u32(vec![4], vec![1, 2, 3, 4]),
    ];
    let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
    runner.feed(&views).unwrap();
    runner.submit(fwd.clone()).unwrap();
    let p1 = runner.read(out.slot).unwrap().reshaped(out.shape.clone());
    runner.feed(&views).unwrap();
    runner.submit(fwd).unwrap();
    let p2 = runner.read(out.slot).unwrap().reshaped(out.shape);
    assert!(
        max_abs_diff(p1.floats().unwrap(), p2.floats().unwrap()) < 1e-6,
        "peek mutated kept state"
    );
}
