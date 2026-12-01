//! Selection and parity tests for the ROCm ragged recurrence kernels.

use crate::rocm_test::{rdna3_platform, rocm_gpu_setup};
use tessera_graph::DimName::{Hidden, Rows, Seqs};
use tessera_graph::{Act, DType, Dim, DimExpr, Graph, Role};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::{Device, PEEK, Settings, Source, lower};
use tessera_run::open;
use tessera_testkit::graphs::ragged_delta;
use tessera_testkit::{Noise, cosine_f32, delta_step, max_abs_diff, noise_f32};
use tessera_trace::{EntryKind, Model, Port, TensorType};

#[test]
fn rocm_delta_selection() {
    let dev = Device::guess(&Settings::default()).on(rdna3_platform());
    for (dk, rows, want) in [
        (128u64, 8u64, "rocm_delta_dec_128"),
        (128, 64, "rocm_delta_128"),
        (64, 1, "rocm_delta_64"),
    ] {
        let g = ragged_delta(8, [48, 16, dk, 128], 2048);
        let plan = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
        let step = &plan.steps[0];
        assert_eq!(step.kernel.name(), "rocm_delta_rows");
        let Source::Fixed { entry, .. } = step.kernel.source() else {
            panic!("dk={dk} rows={rows}: not a fixed source");
        };
        assert_eq!(entry, want, "dk={dk} rows={rows}");
        let peek = lower(&g, 0, &[(Rows, rows), (PEEK, 1)], &dev).unwrap();
        assert!(
            peek.steps[0].kernel.commit().is_some(),
            "dk={dk} rows={rows}"
        );
    }
}

/// Scalar hand rule declines KDA vector decay.
#[test]
fn rocm_delta_declines_kda() {
    let dev = Device::guess(&Settings::default()).on(rdna3_platform());
    for (dk, rows) in [(128u64, 8u64), (128, 64), (64, 1)] {
        let scalar = ragged_delta(8, [48, 16, dk, 128], 2048);
        let sp = lower(&scalar, 0, &[(Rows, rows)], &dev).unwrap();
        assert_eq!(sp.steps[0].kernel.name(), "rocm_delta_rows");

        let m = Model::new(vec![Dim::fixed(Seqs, 8), Dim::bounded(Rows, 2048)]);
        let f = |s: &[u64]| {
            let mut dims: Vec<DimExpr> = vec![Rows.into()];
            dims.extend(s.iter().copied().map(DimExpr::Const));
            Port {
                role: Role::Tokens,
                ty: TensorType::new(dims, DType::F32),
            }
        };
        let ids = TensorType::new([Rows], DType::U32);
        let [q, k, v, g, b, slots, pos] = m.entry(
            EntryKind::Step,
            [
                f(&[16, dk]),
                f(&[16, dk]),
                f(&[48, 128]),
                f(&[48, dk]),
                f(&[48]),
                Port {
                    role: Role::Slots,
                    ty: ids.clone(),
                },
                Port {
                    role: Role::Positions,
                    ty: ids,
                },
            ],
        );
        let kept = m.kept(TensorType::new(
            vec![
                DimExpr::from(Seqs),
                DimExpr::Const(48),
                DimExpr::Const(dk),
                DimExpr::Const(128),
            ],
            DType::F32,
        ));
        let out = m.delta_rows(0.125, &kept, [&q, &k, &v], [&g, &b], [&slots, &pos]);
        let vec_g = m.finish([(Role::Logits, &out)]);
        let vp = lower(&vec_g, 0, &[(Rows, rows)], &dev).unwrap();
        assert_eq!(vp.steps[0].kernel.name(), "delta_rows");
    }
}

#[test]
fn rocm_delta_parity() {
    let Some((settings, _)) = rocm_gpu_setup() else {
        return;
    };
    let dev = Device::guess(&settings);
    let mut rng = Noise(0xDE17_A128);
    // Decode, verify with a filler row, then prefill.
    for (dk, rows_list) in [(64usize, [1usize, 8, 64]), (128, [1, 8, 256])] {
        let (seqs, heads, kv, dv) = (2usize, 8usize, 4usize, 128usize);
        let g = ragged_delta(seqs as u64, [heads, kv, dk, dv].map(|d| d as u64), 512);
        for rows in rows_list {
            let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
            assert_eq!(plan.steps[0].kernel.name(), "rocm_delta_rows");
            let mut store = Store::default();
            let mut runner = open(plan, &settings).unwrap();
            for step in 0..3u32 {
                let inputs = delta_step(rows, seqs, [heads, kv, dk, dv], step, &mut rng);
                let want = run_kept(&g, &[], &mut store, 0, &inputs).unwrap();
                let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
                let got = runner.run(&views).unwrap().remove(0);
                let (got, want) = (got.floats().unwrap(), want[0].floats().unwrap());
                let cos = cosine_f32(got, want);
                let diff = max_abs_diff(got, want);
                assert!(
                    cos >= 0.99999 && diff < 2e-4,
                    "dk={dk} rows={rows} step={step}: cos={cos:.6} diff={diff:.3e}"
                );
            }
        }
    }
}

/// A 4-tap ragged conv, weights as input, then `post`.
fn conv_graph(seqs: u64, width: u64, dilation: u32, post: &str) -> Graph {
    let m = Model::new(vec![
        Dim::fixed(Seqs, seqs),
        Dim::fixed(Hidden, width),
        Dim::bounded(Rows, 2048),
    ]);
    let port = |role, ty| Port { role, ty };
    let x_ty = TensorType::new([Rows, Hidden], DType::F32);
    let w_ty = TensorType::new(vec![DimExpr::from(Hidden), DimExpr::Const(4)], DType::F32);
    let id_ty = TensorType::new([Rows], DType::U32);
    let hist = DimExpr::Const(3 * u64::from(dilation));
    let state = m.kept(TensorType::new(
        vec![DimExpr::from(Seqs), hist, DimExpr::from(Hidden)],
        DType::F32,
    ));
    let ports = [
        port(Role::Tokens, x_ty.clone()),
        port(Role::Tokens, w_ty),
        port(Role::Slots, id_ty.clone()),
        port(Role::Positions, id_ty),
    ];
    let out = if post == "sconv_res" {
        let [x, w, slots, pos, res] = m.entry(EntryKind::Step, {
            let [a, b, c, d] = ports;
            [a, b, c, d, port(Role::Tokens, x_ty)]
        });
        let conv = x.conv_rows_dynamic(&w, dilation, &state, [&slots, &pos]);
        res.add(&x.add(&conv).scale(0.5))
    } else {
        let [x, w, slots, pos] = m.entry(EntryKind::Step, ports);
        let conv = x.conv_rows_dynamic(&w, dilation, &state, [&slots, &pos]);
        if post == "silu" {
            conv.act(Act::Silu)
        } else {
            conv
        }
    };
    m.finish([(Role::Logits, &out)])
}

#[test]
fn rocm_conv_selection() {
    let dev = Device::guess(&Settings::default()).on(rdna3_platform());
    for (dil, rows, post, want) in [
        (1u32, 1u64, "silu", "rocm_conv_t4_d1"),
        (1, 2048, "silu", "rocm_conv_t4_d1"),
        (3, 8, "plain", "rocm_conv_t4_d3"),
        (1, 8, "sconv_res", "rocm_conv_t4_d1"),
    ] {
        let g = conv_graph(8, 8192, dil, post);
        let plan = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
        assert_eq!(plan.steps.len(), 1, "d={dil} rows={rows} {post}");
        assert_eq!(plan.steps[0].kernel.name(), "rocm_conv_rows");
        let Source::Fixed { entry, .. } = plan.steps[0].kernel.source() else {
            panic!("d={dil} rows={rows}: not a fixed source");
        };
        assert_eq!(entry, want, "d={dil} rows={rows} {post}");
    }
}

#[test]
fn rocm_conv_parity() {
    let Some((settings, _)) = rocm_gpu_setup() else {
        return;
    };
    let dev = Device::guess(&settings);
    let mut rng = Noise(0xC047_1D35);
    let (seqs, width) = (2usize, 64usize);
    for (dil, rows, post) in [
        (1u32, 8usize, "silu"),
        (3, 64, "plain"),
        (1, 8, "sconv_res"),
    ] {
        let g = conv_graph(seqs as u64, width as u64, dil, post);
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        assert_eq!(plan.steps[0].kernel.name(), "rocm_conv_rows");
        let mut store = Store::default();
        let mut runner = open(plan, &settings).unwrap();
        let w = noise_f32(vec![width, 4], 0.4, 0.0, &mut rng);
        for step in 0..3u32 {
            let per = (rows / seqs).max(1) as u32;
            let slots = (0..rows).map(|r| (r % seqs) as u32).collect();
            let pos = (0..rows)
                .map(|r| match (step, r < seqs) {
                    (0, true) => 0,
                    _ => step * per + (r / seqs) as u32,
                })
                .collect();
            let mut inputs = vec![
                noise_f32(vec![rows, width], 0.4, 0.0, &mut rng),
                w.clone(),
                Tensor::u32(vec![rows], slots),
                Tensor::u32(vec![rows], pos),
            ];
            if post == "sconv_res" {
                inputs.push(noise_f32(vec![rows, width], 0.4, 0.0, &mut rng));
            }
            let want = run_kept(&g, &[], &mut store, 0, &inputs).unwrap();
            let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
            let got = runner.run(&views).unwrap().remove(0);
            let (got, want) = (got.floats().unwrap(), want[0].floats().unwrap());
            let (cos, diff) = (cosine_f32(got, want), max_abs_diff(got, want));
            assert!(
                cos >= 0.99999 && diff < 2e-4,
                "d={dil} rows={rows} {post} step={step}: cos={cos:.6} diff={diff:.3e}"
            );
        }
    }
}
