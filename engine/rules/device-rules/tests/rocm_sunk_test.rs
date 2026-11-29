//! Selection and ROCm GPU parity tests for `flash_sunk_rocm`.

use tessera_attention as _;
use tessera_device_rules::rocm_sunk_source;
use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::Platform;
use tessera_graph::DimName::{self, Context, HeadDim, Heads, KvHeads, Rows, Seqs};
use tessera_graph::{DType, Dim, EntryKind, Graph, Mask, PathSeg, Port, Role, TensorType};
use tessera_interp::{Store, Tensor, run, run_kept};
use tessera_lower::{Device, Limits, Settings, lower};
use tessera_run::open;
use tessera_run::testing::runs;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::{Linear, Model, Weights};

const REL_DIM: DimName = DimName::named("RelDim");
const REL_WIN: DimName = DimName::named("RelWin");

fn rocm_rdna3() -> Platform {
    let mut p = Platform::assumed(Limits {
        group_bytes: 64 * 1024,
        ..Limits::assumed()
    });
    p.backend = "rocm".into();
    p.arch = "gfx1151".into();
    p.name = "gfx1151".into();
    p.units = 40;
    p
}

fn fill_f32(shape: Vec<usize>, rng: &mut Noise) -> Tensor {
    let n: usize = shape.iter().product();
    Tensor::f32(shape, (0..n).map(|_| rng.draw() * 0.35).collect())
}

/// Ragged prefill attention with sinks and relative bias.
fn sunk_graph(
    ctx: u64,
    heads: u64,
    kv_heads: u64,
    width: u64,
    mask: Mask,
    rel_win: u64,
    fused_rel: bool,
) -> Graph {
    let mut dims = vec![
        Dim::fixed(Seqs, 2),
        Dim::bounded(Context, ctx),
        Dim::bounded(Rows, 512),
        Dim::fixed(Heads, heads),
        Dim::fixed(KvHeads, kv_heads),
        Dim::fixed(HeadDim, width),
    ];
    if rel_win > 0 {
        dims.push(Dim::fixed(REL_WIN, rel_win));
        if fused_rel {
            dims.push(Dim::fixed(REL_DIM, 16));
        }
    }
    let m = Model::new(dims);
    let tok = |shape: Vec<tessera_graph::DimExpr>| Port {
        role: Role::Tokens,
        ty: TensorType::new(shape, DType::F32),
    };
    let u32_row = |role| Port {
        role,
        ty: TensorType::new([Rows], DType::U32),
    };
    let q_p = tok(vec![Rows.into(), Heads.into(), HeadDim.into()]);
    let kv_p = tok(vec![
        Seqs.into(),
        Context.into(),
        KvHeads.into(),
        HeadDim.into(),
    ]);
    let si_p = tok(vec![Rows.into(), Heads.into()]);
    let scale = (width as f32).sqrt().recip();

    let out = if rel_win == 0 {
        let [q, k, v, sl, po, si] = m.entry(
            EntryKind::Step,
            [
                q_p,
                kv_p.clone(),
                kv_p,
                u32_row(Role::Slots),
                u32_row(Role::Positions),
                si_p,
            ],
        );
        m.attend_rows_biased(
            mask,
            scale,
            [&q, &k, &v],
            [&sl, &po],
            None,
            [Some(&si), None],
        )
    } else {
        let r_dim = if fused_rel { REL_DIM } else { REL_WIN };
        let r_p = tok(vec![Rows.into(), Heads.into(), r_dim.into()]);
        let [q, k, v, sl, po, si, r_in] = m.entry(
            EntryKind::Step,
            [
                q_p,
                kv_p.clone(),
                kv_p,
                u32_row(Role::Slots),
                u32_row(Role::Positions),
                si_p,
                r_p,
            ],
        );
        let rb = if fused_rel {
            let mut path = vec![PathSeg::Field("rel_proj".into())];
            let proj = Linear::declare(&m, &mut path, &[REL_DIM.into(), REL_WIN.into()]);
            r_in.matmul(&proj)
        } else {
            r_in
        };
        m.attend_rows_biased(
            mask,
            scale,
            [&q, &k, &v],
            [&sl, &po],
            None,
            [Some(&si), Some(&rb)],
        )
    };
    m.finish([(Role::Logits, &out)])
}

#[test]
fn rocm_sunk_entries() {
    let src = rocm_sunk_source();
    for entry in [
        "rocm_flash_sunk_64_f32",
        "rocm_flash_sunk_64_bf16",
        "rocm_flash_sunk_64_fp8",
        "rocm_flash_sunk_128_f32",
        "rocm_flash_sunk_128_bf16",
        "rocm_flash_sunk_128_fp8",
        "rocm_flash_sunk_256_f32",
        "rocm_flash_sunk_256_bf16",
        "rocm_flash_sunk_256_fp8",
        "rocm_flash_sunk_64_fp8_rel",
        "rocm_flash_sunk_128_fp8_rel",
        "rocm_flash_sunk_256_fp8_rel",
    ] {
        assert!(src.contains(entry), "missing {entry}");
    }
}

#[test]
fn rocm_sunk_selection() {
    let dev = Device::guess(&Settings::default()).on(rocm_rdna3());
    let g_fused = sunk_graph(512, 24, 8, 128, Mask::Back(1023), 1024, true);
    for rows in [16u64, 64, 384] {
        let plan = lower(&g_fused, 0, &[(Context, 512), (Rows, rows)], &dev).unwrap();
        assert_eq!(
            plan.steps.len(),
            1,
            "rows={rows}: fused rel_proj single step"
        );
        assert_eq!(plan.steps[0].kernel.name(), "flash_sunk_rocm");
    }

    // Unfused rel_bias and width=64 win under Device::guess.
    for (rows, ctx, heads, kv_heads, dim, mask, rel_win) in [
        (36u64, 128u64, 12u64, 4u64, 64u64, Mask::Back(31), 64u64),
        (20, 64, 8, 2, 128, Mask::Causal, 0),
        (64, 256, 24, 2, 256, Mask::Causal, 0),
    ] {
        let g = sunk_graph(ctx, heads, kv_heads, dim, mask, rel_win, false);
        let plan = lower(&g, 0, &[(Context, ctx), (Rows, rows)], &dev).unwrap();
        assert_eq!(plan.steps.len(), 1);
        assert_eq!(plan.steps[0].kernel.name(), "flash_sunk_rocm");
    }
    let fp8 = tessera_lower::form::named("fp8").unwrap();
    let fp8_dev = dev.clone().pinned(tessera_lower::Pins::default().kept(fp8));
    let m = Model::new(vec![
        Dim::fixed(Seqs, 2),
        Dim::bounded(Context, 128),
        Dim::bounded(Rows, 64),
        Dim::fixed(Heads, 24),
        Dim::fixed(KvHeads, 8),
        Dim::fixed(HeadDim, 128),
    ]);
    let tok = |shape: Vec<tessera_graph::DimExpr>| Port {
        role: Role::Tokens,
        ty: TensorType::new(shape, DType::F32),
    };
    let u32_row = |role| Port {
        role,
        ty: TensorType::new([Rows], DType::U32),
    };
    let [q, k, v, sl, po] = m.entry(
        EntryKind::Step,
        [
            tok(vec![Rows.into(), Heads.into(), HeadDim.into()]),
            tok(vec![Rows.into(), KvHeads.into(), HeadDim.into()]),
            tok(vec![Rows.into(), KvHeads.into(), HeadDim.into()]),
            u32_row(Role::Slots),
            u32_row(Role::Positions),
        ],
    );
    let kept = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
    let (kk, vk) = (m.kept(kept.clone()), m.kept(kept));
    let (ka, va) = (k.append(&kk, [&sl, &po]), v.append(&vk, [&sl, &po]));
    let out = m.attend_rows(
        Mask::Causal,
        128f32.sqrt().recip(),
        [&q, &ka, &va],
        [&sl, &po],
        None,
    );
    let gk = m.finish([(Role::Logits, &out)]);
    let plan = lower(&gk, 0, &[(Context, 128), (Rows, 64)], &fp8_dev).unwrap();
    assert!(plan.steps.iter().any(|s| matches!(
        s.kernel.source(),
        tessera_lower::Source::Fixed { entry, .. } if entry == "rocm_flash_sunk_128_fp8"
    )));

    // Decode rows < 16 must pick rocm_decode, not flash_sunk_rocm.
    let plan_dec = lower(&g_fused, 0, &[(Context, 512), (Rows, 4)], &dev).unwrap();
    assert!(
        plan_dec
            .steps
            .iter()
            .all(|s| s.kernel.name() != "flash_sunk_rocm"),
        "decode must not pick flash_sunk_rocm"
    );
}

#[test]
fn rocm_sunk_parity() {
    if picked() != Some(Backend::Rocm) {
        return;
    }
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Rocm)) else {
        return;
    };
    let probe = lower(
        &sunk_graph(64, 4, 2, 64, Mask::Causal, 0, false),
        0,
        &[(Context, 64), (Rows, 16)],
        &Device::guess(&settings),
    )
    .unwrap();
    let platform = open(probe, &settings).unwrap().platform();
    let dev = Device::guess(&settings).on(platform);
    let mut rng = Noise(4242);

    // (rows, ctx, heads, kv_heads, dim, mask, rel_win, fused_rel, mixed_slots)
    let cases = [
        (
            80usize,
            128usize,
            24usize,
            8usize,
            128usize,
            Mask::Causal,
            1024usize,
            true,
            false,
        ),
        (130, 256, 24, 8, 128, Mask::Back(63), 1024, true, false),
        (48, 128, 24, 8, 128, Mask::Causal, 128, true, true),
        (36, 128, 12, 4, 64, Mask::Back(31), 64, false, true),
        (20, 64, 8, 2, 128, Mask::Causal, 0, false, false),
        (48, 128, 24, 2, 256, Mask::Causal, 0, false, false),
    ];
    for (rows, ctx, heads, kv_heads, dim, mask, rel_win, fused_rel, mixed) in cases {
        let g = sunk_graph(
            ctx as u64,
            heads as u64,
            kv_heads as u64,
            dim as u64,
            mask,
            rel_win as u64,
            fused_rel,
        );
        let plan = lower(&g, 0, &[(Context, ctx as u64), (Rows, rows as u64)], &dev).unwrap();
        assert_eq!(plan.steps.len(), 1);
        assert_eq!(plan.steps[0].kernel.name(), "flash_sunk_rocm");

        let (slots, positions): (Vec<u32>, Vec<u32>) = if mixed {
            let s: Vec<u32> = (0..rows).map(|r| (r & 1) as u32).collect();
            let p: Vec<u32> = (0..rows).map(|r| (r / 2) as u32).collect();
            (s, p)
        } else {
            (vec![0u32; rows], (0..rows as u32).collect())
        };
        let mut sv: Vec<f32> = (0..rows * heads).map(|_| rng.draw() * 2.0).collect();
        sv[rows * heads - 1] = f32::NEG_INFINITY;
        let mut inputs = vec![
            fill_f32(vec![rows, heads, dim], &mut rng),
            fill_f32(vec![2, ctx, kv_heads, dim], &mut rng),
            fill_f32(vec![2, ctx, kv_heads, dim], &mut rng),
            Tensor::u32(vec![rows], slots),
            Tensor::u32(vec![rows], positions),
            Tensor::f32(vec![rows, heads], sv),
        ];
        if rel_win > 0 {
            let r_shape = if fused_rel {
                vec![rows, heads, 16]
            } else {
                vec![rows, heads, rel_win]
            };
            inputs.push(fill_f32(r_shape, &mut rng));
        }
        let weights = if fused_rel {
            vec![fill_f32(vec![rel_win, 16], &mut rng)]
        } else {
            vec![]
        };
        let want = run(&g, &weights, 0, &inputs).unwrap();
        let mut runner = open(plan, &settings).unwrap();
        for (i, w) in weights.iter().enumerate() {
            runner.load(i as u32, w.view()).unwrap();
        }
        let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
        let got = runner.run(&views).unwrap().remove(0);
        let got_f = got.floats().unwrap();
        let want_f = want[0].floats().unwrap();
        let cos = cosine_f32(got_f, want_f);
        let diff = max_abs_diff(got_f, want_f);
        assert!(
            cos >= 0.9999 && diff < 2e-3,
            "rows={rows} d={dim} rw={rel_win} fr={fused_rel} mix={mixed}: cos={cos:.6} diff={diff:.3e}"
        );
    }

    // Kept KV prefill parity on Ring (SWA) and Causal layouts.
    for mask in [Mask::Back(31), Mask::Causal] {
        let m = Model::new(vec![
            Dim::fixed(Seqs, 2),
            Dim::bounded(Context, 128),
            Dim::bounded(Rows, 64),
            Dim::fixed(Heads, 24),
            Dim::fixed(KvHeads, 8),
            Dim::fixed(HeadDim, 128),
        ]);
        let tok = |shape: Vec<tessera_graph::DimExpr>| Port {
            role: Role::Tokens,
            ty: TensorType::new(shape, DType::F32),
        };
        let u32_row = |role| Port {
            role,
            ty: TensorType::new([Rows], DType::U32),
        };
        let [q, k, v, sl, po] = m.entry(
            EntryKind::Step,
            [
                tok(vec![Rows.into(), Heads.into(), HeadDim.into()]),
                tok(vec![Rows.into(), KvHeads.into(), HeadDim.into()]),
                tok(vec![Rows.into(), KvHeads.into(), HeadDim.into()]),
                u32_row(Role::Slots),
                u32_row(Role::Positions),
            ],
        );
        let kept = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
        let (kk, vk) = (m.kept(kept.clone()), m.kept(kept));
        let by = [&sl, &po];
        let (ka, va) = (k.append(&kk, by), v.append(&vk, by));
        let out = m.attend_rows(mask, 128f32.sqrt().recip(), [&q, &ka, &va], by, None);
        let gk = m.finish([(Role::Logits, &out)]);

        let plan = lower(&gk, 0, &[(Context, 128), (Rows, 40)], &dev).unwrap();
        assert!(
            plan.steps
                .iter()
                .any(|s| s.kernel.name() == "flash_sunk_rocm")
        );
        let mut store = Store::default();
        let mut runner = open(plan, &settings).unwrap();
        for chunk in 0..2u32 {
            let pos: Vec<u32> = (0..40u32).map(|i| chunk * 40 + i).collect();
            let inputs = [
                fill_f32(vec![40, 24, 128], &mut rng),
                fill_f32(vec![40, 8, 128], &mut rng),
                fill_f32(vec![40, 8, 128], &mut rng),
                Tensor::u32(vec![40], vec![0u32; 40]),
                Tensor::u32(vec![40], pos),
            ];
            let want = run_kept(&gk, &[], &mut store, 0, &inputs).unwrap();
            let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
            let got = runner.run(&views).unwrap().remove(0);
            let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
            let diff = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
            assert!(
                cos >= 0.9999 && diff < 2e-3,
                "kept {mask:?} chunk={chunk}: cos={cos:.6} diff={diff:.3e}"
            );
        }
    }
}
