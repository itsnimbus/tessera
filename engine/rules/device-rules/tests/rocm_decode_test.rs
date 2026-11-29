//! Selection and ROCm GPU parity tests for `rocm_decode_sunk`.

use tessera_attention as _;
use tessera_device_rules::rocm_decode_source;
use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::{Asked, Platform};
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

#[derive(Clone, Copy)]
struct Case {
    seqs: u64,
    ctx: u64,
    heads: u64,
    kv_heads: u64,
    width: u64,
    mask: Mask,
    sink_mode: u8,
    rel_win: u64,
    fused_rel: bool,
}

fn rocm_platform(arch: &str) -> Platform {
    Platform::new(Asked {
        backend: "rocm",
        arch: arch.into(),
        name: arch.into(),
        driver: String::new(),
        limits: Limits {
            group_bytes: 64 * 1024,
            ..Limits::assumed()
        },
        units: 40,
        bandwidth: 256e9,
        integrated: true,
        memory: 64 << 30,
    })
}

fn draw_f32(shape: Vec<usize>, rng: &mut Noise) -> Tensor {
    let n: usize = shape.iter().product();
    let data = (0..n).map(|_| rng.draw() * 0.4).collect();
    Tensor::f32(shape, data)
}

/// Ragged decode attention with optional sinks and relative bias.
fn decode_graph(c: Case) -> Graph {
    let mut dims = vec![
        Dim::fixed(Seqs, c.seqs),
        Dim::bounded(Context, c.ctx),
        Dim::bounded(Rows, 32),
        Dim::fixed(Heads, c.heads),
        Dim::fixed(KvHeads, c.kv_heads),
        Dim::fixed(HeadDim, c.width),
    ];
    if c.rel_win > 0 {
        dims.push(Dim::fixed(REL_WIN, c.rel_win));
        if c.fused_rel {
            dims.push(Dim::fixed(REL_DIM, 16));
        }
    }
    let m = Model::new(dims);
    let q_p = Port {
        role: Role::Tokens,
        ty: TensorType::new([Rows, Heads, HeadDim], DType::F32),
    };
    let kv_p = Port {
        role: Role::Tokens,
        ty: TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32),
    };
    let id_p = |role| Port {
        role,
        ty: TensorType::new([Rows], DType::U32),
    };
    let scale = (c.width as f32).sqrt().recip();
    let mut path = vec![PathSeg::Field("rel_proj".into())];
    let proj = c
        .fused_rel
        .then(|| Linear::declare(&m, &mut path, &[REL_DIM.into(), REL_WIN.into()]));

    let s_p = Port {
        role: Role::Tokens,
        ty: if c.sink_mode == 1 {
            TensorType::new([Heads], DType::F32)
        } else {
            TensorType::new([Rows, Heads], DType::F32)
        },
    };
    let base = [
        q_p,
        kv_p.clone(),
        kv_p,
        id_p(Role::Slots),
        id_p(Role::Positions),
    ];
    let out = if c.rel_win > 0 {
        let r_dim = if c.fused_rel { REL_DIM } else { REL_WIN };
        let r_p = Port {
            role: Role::Tokens,
            ty: TensorType::new([Rows, Heads, r_dim], DType::F32),
        };
        let [a, b, d, e, f] = base;
        let [q, k, v, sl, po, si, r_in] = m.entry(EntryKind::Step, [a, b, d, e, f, s_p, r_p]);
        let rb = match &proj {
            Some(p) => r_in.matmul(p),
            None => r_in,
        };
        let sink = (c.sink_mode > 0).then_some(&si);
        m.attend_rows_biased(
            c.mask,
            scale,
            [&q, &k, &v],
            [&sl, &po],
            None,
            [sink, Some(&rb)],
        )
    } else if c.sink_mode > 0 {
        let [a, b, d, e, f] = base;
        let [q, k, v, sl, po, si] = m.entry(EntryKind::Step, [a, b, d, e, f, s_p]);
        m.attend_rows_biased(
            c.mask,
            scale,
            [&q, &k, &v],
            [&sl, &po],
            None,
            [Some(&si), None],
        )
    } else {
        let [q, k, v, sl, po] = m.entry(EntryKind::Step, base);
        m.attend_rows(c.mask, scale, [&q, &k, &v], [&sl, &po], None)
    };
    m.finish([(Role::Logits, &out)])
}

fn kept_graph(mask: Mask) -> Graph {
    let m = Model::new(vec![
        Dim::fixed(Seqs, 2),
        Dim::bounded(Context, 512),
        Dim::bounded(Rows, 16),
        Dim::fixed(Heads, 24),
        Dim::fixed(KvHeads, 8),
        Dim::fixed(HeadDim, 128),
    ]);
    let q_p = Port {
        role: Role::Tokens,
        ty: TensorType::new([Rows, Heads, HeadDim], DType::F32),
    };
    let kv_p = Port {
        role: Role::Tokens,
        ty: TensorType::new([Rows, KvHeads, HeadDim], DType::F32),
    };
    let id_p = |role| Port {
        role,
        ty: TensorType::new([Rows], DType::U32),
    };
    let [q, k, v, sl, po] = m.entry(
        EntryKind::Step,
        [
            q_p,
            kv_p.clone(),
            kv_p,
            id_p(Role::Slots),
            id_p(Role::Positions),
        ],
    );
    let kept = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
    let (kk, vk) = (m.kept(kept.clone()), m.kept(kept));
    let by = [&sl, &po];
    let (ka, va) = (k.append(&kk, by), v.append(&vk, by));
    let out = m.attend_rows(mask, 128f32.sqrt().recip(), [&q, &ka, &va], by, None);
    m.finish([(Role::Logits, &out)])
}

#[test]
fn rocm_decode_entries() {
    let src = rocm_decode_source();
    for entry in [
        "rocm_dec_sunk_64_f32",
        "rocm_dec_sunk_64_bf16",
        "rocm_dec_sunk_64_fp8",
        "rocm_dec_sunk_128_f32",
        "rocm_dec_sunk_128_bf16",
        "rocm_dec_sunk_128_fp8",
        "rocm_dec_sunk_256_f32",
        "rocm_dec_sunk_256_bf16",
        "rocm_dec_sunk_256_fp8",
        "rocm_dec_grp_64_f32",
        "rocm_dec_grp_64_bf16",
        "rocm_dec_grp_64_fp8",
        "rocm_dec_grp_128_f32",
        "rocm_dec_grp_128_bf16",
        "rocm_dec_grp_128_fp8",
        "rocm_dec_grp_256_f32",
        "rocm_dec_grp_256_bf16",
        "rocm_dec_grp_256_fp8",
        "rocm_dec_merge",
    ] {
        assert!(src.contains(entry), "missing {entry}");
    }
}

#[test]
fn rocm_decode_selection() {
    let dev = Device::guess(&Settings::default()).on(rocm_platform("gfx1151"));
    let base = Case {
        seqs: 4,
        ctx: 128,
        heads: 24,
        kv_heads: 8,
        width: 128,
        mask: Mask::Causal,
        sink_mode: 2,
        rel_win: 1024,
        fused_rel: true,
    };
    // Short context -> single-launch rocm_decode_sunk + fused rel_proj.
    for rows in [1u64, 8] {
        let plan = lower(&decode_graph(base), 0, &[(Context, 64), (Rows, rows)], &dev).unwrap();
        assert_eq!(
            plan.steps.len(),
            1,
            "rows={rows}: expected fused single step"
        );
        assert_eq!(plan.steps[0].kernel.name(), "rocm_decode_sunk");
    }
    // FP8 kept KV selects fp8 decode kernels.
    let fp8 = tessera_lower::form::named("fp8").unwrap();
    let fp8_dev = dev.clone().pinned(tessera_lower::Pins::default().kept(fp8));
    for (rows, want) in [(1u64, "rocm_dec_sunk_128_fp8"), (8, "rocm_dec_grp_128_fp8")] {
        let plan = lower(
            &kept_graph(Mask::Causal),
            0,
            &[(Context, 512), (Rows, rows)],
            &fp8_dev,
        )
        .unwrap();
        assert!(
            plan.steps.iter().any(|s| matches!(
                s.kernel.source(),
                tessera_lower::Source::Fixed { entry, .. } if entry == want
            )),
            "rows={rows}: expected {want}"
        );
    }

    // Long context -> split-K + merge, including batched verify m=8/16/32.
    let g_long = decode_graph(Case {
        ctx: 2048,
        mask: Mask::Back(1023),
        ..base
    });
    for rows in [1u64, 2, 4, 8, 16, 32] {
        let p = lower(&g_long, 0, &[(Context, 1024), (Rows, rows)], &dev).unwrap();
        assert_eq!(p.steps.len(), 2, "rows={rows}: expected split + merge");
        assert_eq!(p.steps[0].kernel.name(), "rocm_decode_split");
        assert_eq!(p.steps[1].kernel.name(), "rocm_decode_merge");
    }
    let g_swa = decode_graph(Case {
        ctx: 1024,
        mask: Mask::Back(767),
        ..base
    });
    let p_swa = lower(&g_swa, 0, &[(Context, 1024), (Rows, 32)], &dev).unwrap();
    assert_eq!(p_swa.steps[0].kernel.name(), "rocm_decode_split");

    // Short prefill (rows>=16, seen<=512) and large prefill stay off decode.
    let g_pf = decode_graph(Case {
        ctx: 2048,
        mask: Mask::Back(1023),
        fused_rel: false,
        ..base
    });
    for (ctx, rows) in [(512u64, 16u64), (1024, 64)] {
        let p_pf = lower(&g_pf, 0, &[(Context, ctx), (Rows, rows)], &dev).unwrap();
        assert!(
            p_pf.steps
                .iter()
                .all(|s| !s.kernel.name().starts_with("rocm_decode_")),
            "ctx={ctx} rows={rows}: prefill should not pick rocm_decode"
        );
    }

    // Unfused rel_bias and width=64/256 cases must also beat listed_attend.
    for (rows, ctx, heads, kv_heads, width, mask, sink_mode, rel_win) in [
        (2u64, 512u64, 24u64, 8u64, 128u64, Mask::Causal, 2u8, 128u64),
        (2, 300, 12, 2, 64, Mask::Causal, 1, 0),
        (1, 300, 8, 2, 256, Mask::Back(127), 0, 0),
        (8, 512, 24, 2, 256, Mask::Causal, 0, 0),
    ] {
        let g = decode_graph(Case {
            seqs: 2,
            ctx,
            heads,
            kv_heads,
            width,
            mask,
            sink_mode,
            rel_win,
            fused_rel: false,
        });
        let p = lower(&g, 0, &[(Context, ctx), (Rows, rows)], &dev).unwrap();
        assert!(
            p.steps[0].kernel.name().starts_with("rocm_decode_"),
            "w={width} ctx={ctx}: got {}",
            p.steps[0].kernel.name()
        );
    }

    // Kept KV cache: sliding window ring and causal layouts.
    for mask in [Mask::Back(63), Mask::Causal] {
        let gk = kept_graph(mask);
        let pk = lower(&gk, 0, &[(Context, 512), (Rows, 1)], &dev).unwrap();
        assert!(
            pk.steps
                .iter()
                .any(|s| s.kernel.name().starts_with("rocm_decode_")),
            "mask={mask:?}: expected rocm_decode on kept KV"
        );
    }
}

#[test]
fn rocm_decode_parity() {
    if picked() != Some(Backend::Rocm) {
        return;
    }
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Rocm)) else {
        return;
    };
    let probe_case = Case {
        seqs: 1,
        ctx: 64,
        heads: 4,
        kv_heads: 2,
        width: 64,
        mask: Mask::Causal,
        sink_mode: 0,
        rel_win: 0,
        fused_rel: false,
    };
    let probe = lower(
        &decode_graph(probe_case),
        0,
        &[(Context, 64), (Rows, 1)],
        &Device::guess(&settings),
    )
    .unwrap();
    let platform = open(probe, &settings).unwrap().platform();
    let dev = Device::guess(&settings).on(platform);
    let mut rng = Noise(9012);

    let cases = [
        (
            1usize,
            64u64,
            24u64,
            8u64,
            128u64,
            Mask::Causal,
            2u8,
            1024u64,
            true,
            false,
        ),
        (4, 512, 24, 8, 128, Mask::Back(255), 2, 1024, true, false),
        (2, 512, 24, 8, 128, Mask::Causal, 2, 128, false, false),
        (2, 300, 12, 2, 64, Mask::Causal, 1, 0, false, false),
        (1, 300, 8, 2, 256, Mask::Back(127), 0, 0, false, false),
        (8, 128, 24, 8, 128, Mask::Causal, 2, 1024, true, true),
        (8, 512, 24, 8, 128, Mask::Causal, 2, 1024, true, false),
        (8, 512, 12, 2, 64, Mask::Causal, 1, 128, false, false),
        (16, 1024, 24, 8, 128, Mask::Causal, 2, 1024, true, false),
        (32, 1024, 24, 8, 128, Mask::Back(767), 2, 1024, true, false),
        (8, 512, 24, 2, 256, Mask::Causal, 0, 0, false, false),
    ];
    for (rows, ctx_u, h_u, kh_u, w_u, mask, sink_mode, rw_u, fused_rel, mixed) in cases {
        let seqs_u = rows.div_ceil(8).max(2) as u64;
        let c = Case {
            seqs: seqs_u,
            ctx: ctx_u,
            heads: h_u,
            kv_heads: kh_u,
            width: w_u,
            mask,
            sink_mode,
            rel_win: rw_u,
            fused_rel,
        };
        let (seqs, ctx) = (c.seqs as usize, c.ctx as usize);
        let (heads, kv_heads, dim) = (c.heads as usize, c.kv_heads as usize, c.width as usize);
        let rel_win = c.rel_win as usize;
        let g = decode_graph(c);
        let plan = lower(&g, 0, &[(Context, c.ctx), (Rows, rows as u64)], &dev).unwrap();
        assert!(
            plan.steps[0].kernel.name().starts_with("rocm_decode_"),
            "unexpected kernel {}",
            plan.steps[0].kernel.name()
        );
        let (slots, positions): (Vec<u32>, Vec<u32>) = if rows >= 5 && !mixed {
            let s = (0..rows).map(|r| ((r / 8) % seqs) as u32).collect();
            let p = (0..rows)
                .map(|r| {
                    let base_p = ctx.saturating_sub(8 + (r / 8) * 19);
                    (base_p + (r % 8)).min(ctx - 1) as u32
                })
                .collect();
            (s, p)
        } else {
            let s = (0..rows).map(|r| (r % seqs) as u32).collect();
            let p = (0..rows)
                .map(|r| ((ctx - 1).saturating_sub(r * 17)) as u32)
                .collect();
            (s, p)
        };
        let mut inputs = vec![
            draw_f32(vec![rows, heads, dim], &mut rng),
            draw_f32(vec![seqs, ctx, kv_heads, dim], &mut rng),
            draw_f32(vec![seqs, ctx, kv_heads, dim], &mut rng),
            Tensor::u32(vec![rows], slots),
            Tensor::u32(vec![rows], positions),
        ];
        if c.sink_mode > 0 || rel_win > 0 {
            let s_shape = if c.sink_mode == 1 {
                vec![heads]
            } else {
                vec![rows, heads]
            };
            let n: usize = s_shape.iter().product();
            let mut sv: Vec<f32> = (0..n).map(|_| rng.draw() * 2.0).collect();
            sv[n - 1] = f32::NEG_INFINITY;
            inputs.push(Tensor::f32(s_shape, sv));
        }
        if rel_win > 0 {
            let r_shape = if c.fused_rel {
                vec![rows, heads, 16]
            } else {
                vec![rows, heads, rel_win]
            };
            inputs.push(draw_f32(r_shape, &mut rng));
        }
        let weights = if c.fused_rel {
            vec![draw_f32(vec![rel_win, 16], &mut rng)]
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
        let (min_cos, max_diff) = if rows >= 5 && dim <= 128 {
            (0.9999, 2e-3)
        } else {
            (0.99999, 1e-4)
        };
        assert!(
            cos >= min_cos && diff < max_diff,
            "rows={rows} ctx={ctx} h={heads}/{kv_heads} d={dim}: cos={cos:.6} diff={diff:.3e}"
        );
    }

    // Multi-step kept KV parity on Ring (SWA) and Paged/Dense (Causal).
    for (mask, rows) in [
        (Mask::Back(63), 2usize),
        (Mask::Causal, 2),
        (Mask::Back(63), 8),
        (Mask::Causal, 8),
    ] {
        let gk = kept_graph(mask);
        let mut store = Store::default();
        let plan = lower(&gk, 0, &[(Context, 512), (Rows, rows as u64)], &dev).unwrap();
        let mut runner = open(plan, &settings).unwrap();
        let max_diff = if rows >= 5 { 2e-3 } else { 1e-4 };
        for step in 0..4u32 {
            let (slots, positions) = if rows == 2 {
                (vec![0, 1], vec![step, step])
            } else {
                (
                    vec![0; rows],
                    (0..rows as u32).map(|r| step * rows as u32 + r).collect(),
                )
            };
            let inputs = [
                draw_f32(vec![rows, 24, 128], &mut rng),
                draw_f32(vec![rows, 8, 128], &mut rng),
                draw_f32(vec![rows, 8, 128], &mut rng),
                Tensor::u32(vec![rows], slots),
                Tensor::u32(vec![rows], positions),
            ];
            let want = run_kept(&gk, &[], &mut store, 0, &inputs).unwrap();
            let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
            let got = runner.run(&views).unwrap().remove(0);
            let diff = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
            assert!(
                diff < max_diff,
                "kept {mask:?} rows={rows} step={step}: diff={diff:.3e}"
            );
        }
    }
}
