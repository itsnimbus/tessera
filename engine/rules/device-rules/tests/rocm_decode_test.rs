//! Selection and GPU parity tests for split-K sunk decode attention.

use tessera_attention as _;

mod common;
use tessera_device_rules::{cuda_decode_source, rocm_decode_source};
use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::{Asked, Platform};
use tessera_graph::DimName::{self, Context, HeadDim, Heads, KvHeads, Rows, Seqs};
use tessera_graph::{DType, Dim, EntryKind, Graph, Mask, PathSeg, Port, Role, TensorType};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::FP8_FORM;
use tessera_lower::{Device, Limits, Pins, Settings, Source, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, max_abs_diff};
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

fn test_platform(backend: &'static str, arch: &str, group_bytes: usize) -> Platform {
    Platform::new(Asked {
        backend,
        arch: arch.into(),
        name: arch.into(),
        driver: String::new(),
        limits: Limits {
            group_bytes,
            ..Limits::assumed()
        },
        units: if backend == "cuda" { 188 } else { 40 },
        bandwidth: if backend == "cuda" { 1792e9 } else { 256e9 },
        integrated: backend != "cuda",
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
        Dim::bounded(Rows, 128),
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

const DEC_ENTRIES: &[&str] = &[
    "rocm_dec_sunk_64_f32",
    "rocm_dec_sunk_64_bf16",
    "rocm_dec_sunk_64_fp8",
    "rocm_dec_sunk_128_f32",
    "rocm_dec_sunk_128_bf16",
    "rocm_dec_sunk_128_fp8",
    "rocm_dec_sunk_256_f32",
    "rocm_dec_sunk_256_bf16",
    "rocm_dec_sunk_256_fp8",
    "rocm_dec_verify_64_f32",
    "rocm_dec_verify_64_bf16",
    "rocm_dec_verify_64_fp8",
    "rocm_dec_verify_128_f32",
    "rocm_dec_verify_128_bf16",
    "rocm_dec_verify_128_fp8",
    "rocm_dec_verify_256_f32",
    "rocm_dec_verify_256_bf16",
    "rocm_dec_verify_256_fp8",
    "rocm_dec_merge",
];

#[test]
fn decode_entries() {
    for src in [rocm_decode_source(), cuda_decode_source()] {
        for entry in DEC_ENTRIES {
            assert!(src.contains(entry), "missing {entry}");
        }
    }
}

fn check_selection(platform: Platform, prefix: &str) {
    let dev = Device::guess(&Settings::default()).on(platform);
    let base = Case {
        seqs: 2,
        ctx: 128,
        heads: 24,
        kv_heads: 8,
        width: 128,
        mask: Mask::Causal,
        sink_mode: 2,
        rel_win: 1024,
        fused_rel: true,
    };
    // Short context -> single-launch decode_sunk + fused rel_proj.
    let plan = lower(&decode_graph(base), 0, &[(Context, 64), (Rows, 1)], &dev).unwrap();
    assert_eq!(plan.steps.len(), 1, "expected fused single step");
    assert_eq!(plan.steps[0].kernel.name(), format!("{prefix}_sunk"));

    // Long context -> split-K + merge, still absorbing rel_proj.
    let g_long = decode_graph(Case {
        ctx: 2048,
        mask: Mask::Back(1023),
        ..base
    });
    for rows in [1u64, 2, 4] {
        let p = lower(&g_long, 0, &[(Context, 1024), (Rows, rows)], &dev).unwrap();
        assert_eq!(p.steps.len(), 2, "rows={rows}: expected split + merge");
        assert_eq!(p.steps[0].kernel.name(), format!("{prefix}_split"));
        assert_eq!(p.steps[1].kernel.name(), format!("{prefix}_merge"));
    }

    // Prefill rows above the decode limit skip decode.
    let g_pf = decode_graph(Case {
        ctx: 2048,
        mask: Mask::Back(1023),
        fused_rel: false,
        ..base
    });
    let pf_rows = if prefix == "cuda_decode" { 65 } else { 16 };
    let p_pf = lower(&g_pf, 0, &[(Context, 1024), (Rows, pf_rows)], &dev).unwrap();
    assert!(
        p_pf.steps
            .iter()
            .all(|s| !s.kernel.name().starts_with(prefix)),
        "prefill should not pick {prefix}"
    );
    if prefix == "cuda_decode" {
        for rows in [16u64, 32, 48, 64] {
            let pv = lower(&g_pf, 0, &[(Context, 1024), (Rows, rows)], &dev).unwrap();
            assert!(pv.steps[0].kernel.name().starts_with(prefix), "rows={rows}");
        }
        let g_ctx = decode_graph(Case {
            ctx: 8192,
            mask: Mask::Causal,
            fused_rel: false,
            ..base
        });
        let p_tail = lower(&g_ctx, 0, &[(Context, 8192), (Rows, 64)], &dev).unwrap();
        assert_eq!(p_tail.steps[0].kernel.name(), "flash_sunk_cuda");
        let p_dec = lower(&g_ctx, 0, &[(Context, 8192), (Rows, 8)], &dev).unwrap();
        assert!(p_dec.steps[0].kernel.name().starts_with(prefix));
    }

    // Unfused rel_bias and width=64/256 cases must also beat listed_attend.
    for (rows, ctx, heads, kv_heads, width, mask, sink_mode, rel_win) in [
        (2u64, 512u64, 24u64, 8u64, 128u64, Mask::Causal, 2u8, 128u64),
        (2, 300, 12, 2, 64, Mask::Causal, 1, 0),
        (1, 300, 8, 2, 256, Mask::Back(127), 0, 0),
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
            p.steps[0].kernel.name().starts_with(prefix),
            "w={width} ctx={ctx}: got {}",
            p.steps[0].kernel.name()
        );
    }

    // Kept KV cache: ring and causal, f32/fp8 and verify.
    let dev_fp8 = dev.clone().pinned(Pins::default().kept(FP8_FORM));
    for mask in [Mask::Back(63), Mask::Causal] {
        let gk = common::kept_graph(mask, 512, 16);
        for (d, rows, want_entry) in [
            (&dev, 1u64, "rocm_dec_sunk_128_f32"),
            (&dev_fp8, 1, "rocm_dec_sunk_128_fp8"),
            (&dev_fp8, 8, "rocm_dec_verify_128_fp8"),
        ] {
            let pk = lower(&gk, 0, &[(Context, 512), (Rows, rows)], d).unwrap();
            let hit = pk
                .steps
                .iter()
                .find(|s| s.kernel.name().starts_with(prefix));
            let step = hit.unwrap_or_else(|| panic!("mask={mask:?} rows={rows}: missing {prefix}"));
            let Source::Fixed { entry, .. } = step.kernel.source() else {
                panic!("expected fixed source");
            };
            assert_eq!(entry, want_entry);
        }
    }
}

#[test]
fn decode_selection() {
    check_selection(test_platform("cuda", "sm_120", 48 * 1024), "cuda_decode");
    check_selection(test_platform("rocm", "gfx1151", 64 * 1024), "rocm_decode");
}

fn check_gpu_parity(backend: Backend, prefix: &str) {
    if picked() != Some(backend) {
        return;
    }
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(backend)) else {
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

    let mut cases = vec![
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
        ),
        (4, 512, 24, 8, 128, Mask::Back(255), 2, 1024, true),
        (2, 512, 24, 8, 128, Mask::Causal, 2, 128, false),
        (2, 300, 12, 2, 64, Mask::Causal, 1, 0, false),
        (1, 300, 8, 2, 256, Mask::Back(127), 0, 0, false),
        (8, 512, 24, 8, 128, Mask::Back(255), 2, 1024, true),
        (6, 512, 24, 8, 128, Mask::Causal, 2, 128, false),
    ];
    if backend == Backend::Cuda {
        cases.push((48, 512, 24, 8, 128, Mask::Back(255), 2, 1024, true));
    }
    for (rows, ctx_u, h_u, kh_u, w_u, mask, sink_mode, rw_u, fused_rel) in cases {
        let c = Case {
            seqs: if rows >= 32 { 6 } else { 2 },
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
            plan.steps[0].kernel.name().starts_with(prefix),
            "unexpected kernel {}",
            plan.steps[0].kernel.name()
        );
        // `rows=8` / `rows=48` test shared-slot verify, `rows=6` tests mixed-slot.
        let (slots, positions): (Vec<u32>, Vec<u32>) = if rows == 8 || rows == 48 {
            (
                (0..rows).map(|r| ((r / 8) % seqs) as u32).collect(),
                (0..rows).map(|r| (ctx - 10 + (r % 8)) as u32).collect(),
            )
        } else {
            (
                (0..rows).map(|r| (r % seqs) as u32).collect(),
                (0..rows)
                    .map(|r| ((ctx - 1).saturating_sub(r * 17)) as u32)
                    .collect(),
            )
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
        let (cos, diff) = common::compare(&g, plan, &settings, &weights, &inputs);
        assert!(
            cos >= 0.99999 && diff < 1e-4,
            "rows={rows} ctx={ctx} h={heads}/{kv_heads} d={dim}: cos={cos:.6} diff={diff:.3e}"
        );
    }

    // Multi-step kept KV parity on ring and causal layouts.
    let dev_fp8 = dev.clone().pinned(Pins::default().kept(FP8_FORM));
    for (use_fp8, rows, tol) in [(false, 2usize, 1e-4f32), (true, 8usize, 6e-2f32)] {
        let d = if use_fp8 { &dev_fp8 } else { &dev };
        for mask in [Mask::Back(63), Mask::Causal] {
            let gk = common::kept_graph(mask, 512, 16);
            let mut store = Store::default();
            let plan = lower(&gk, 0, &[(Context, 512), (Rows, rows as u64)], d).unwrap();
            let mut runner = open(plan, &settings).unwrap();
            let steps = if rows == 8 { 4u32 } else { 8u32 };
            for step in 0..steps {
                let (slots, positions) = if rows == 8 {
                    (
                        vec![0u32; rows],
                        (0..rows as u32).map(|r| step * 8 + r).collect(),
                    )
                } else {
                    (vec![0, 1], vec![step, step])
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
                    diff < tol,
                    "kept fp8={use_fp8} rows={rows} {mask:?} step={step}: diff={diff:.3e}"
                );
            }
        }
    }
}

#[test]
fn decode_parity() {
    check_gpu_parity(Backend::Cuda, "cuda_decode_");
    check_gpu_parity(Backend::Rocm, "rocm_decode_");
}
