//! Selection and GPU parity tests for split-K sunk decode attention.

use tessera_attention as _;

mod common;
use tessera_cuda_rocm_attention::{cuda_decode_source, rocm_decode_source};
use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::{Asked, Platform};
use tessera_graph::DimName::{self, Context, HeadDim, Heads, KvHeads, Rows, Seqs};
use tessera_graph::{DType, Dim, EntryKind, Graph, Mask, PathSeg, Port, Role, TensorType};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::FP8_FORM;
use tessera_lower::{Compute, Device, Limits, Pins, Settings, Source, lower};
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

fn check_entries(src: &str) {
    for path in ["sunk", "verify"] {
        for width in [64, 128, 256] {
            for form in ["f32", "bf16", "fp8"] {
                let name = format!("rocm_dec_{path}_{width}_{form}");
                assert!(src.contains(&name), "missing {name}");
            }
        }
    }
    assert!(src.contains("rocm_dec_merge"));
}

#[test]
fn rocm_decode_entries() {
    let src = rocm_decode_source();
    let grp = [
        "rocm_dec_grp_64_f32",
        "rocm_dec_grp_128_bf16",
        "rocm_dec_grp_256_bf16",
    ];
    check_entries(src);
    for entry in grp {
        assert!(src.contains(entry), "missing {entry}");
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

    if prefix == "cuda_decode" {
        let mut tuned = dev.clone();
        for flag in ["warps=8", "split_goal=1", "short_row_cap=8"] {
            let flag = format!("cuda_decode_sunk:{flag},rows=1..8,chip=sm_120");
            tuned.knobs.parse(&flag).unwrap();
        }
        tuned
            .knobs
            .set("cuda_decode_sunk:splits,chip=sm_80", 4)
            .unwrap();
        for (rows, name) in [
            (1, "w8_rocm_dec_sunk_128_f32"),
            (5, "rocm_dec_verify_128_f32"),
        ] {
            let plan = lower(&g_long, 0, &[(Rows, rows), (Context, 1024)], &tuned).unwrap();
            assert_eq!(plan.steps.len(), 1);
            assert_eq!(plan.steps[0].kernel.source().entry(), name);
        }
        let mut wide = tuned.clone();
        for flag in ["warps=16,rows=1", "min_blocks=4"] {
            wide.knobs
                .parse(&format!("cuda_decode_sunk:{flag}"))
                .unwrap();
        }
        let plan = lower(&g_long, 0, &[(Rows, 1), (Context, 1024)], &wide).unwrap();
        let Source::Fixed { entry, text } = plan.steps[0].kernel.source() else {
            unreachable!()
        };
        assert_eq!(entry, "w16_rocm_dec_sunk_128_f32");
        assert!(text[Backend::Cuda].contains("#define DEC_MIN_BLOCKS 1\n"));
        let names = |rows| {
            let p = lower(&g_long, 0, &[(Rows, rows), (Context, 1024)], &tuned).unwrap();
            p.steps.iter().map(|s| s.kernel.name()).collect::<Vec<_>>()
        };
        assert!(!names(8).iter().any(|n| n.starts_with(prefix)));
        assert!(names(9).contains(&"cuda_decode_split"));
    }

    // Prefill rows above the decode limit skip decode.
    let g_pf = decode_graph(Case {
        ctx: 2048,
        mask: Mask::Back(1023),
        fused_rel: false,
        ..base
    });
    let cuda = prefix == "cuda_decode";
    let pf: &[(u64, u64)] = if cuda {
        &[(1024, 65)]
    } else {
        &[(1024, 33), (512, 16)]
    };
    for &(ctx, rows) in pf {
        let p_pf = lower(&g_pf, 0, &[(Context, ctx), (Rows, rows)], &dev).unwrap();
        assert!(
            p_pf.steps
                .iter()
                .all(|s| !s.kernel.name().starts_with(prefix)),
            "ctx={ctx} rows={rows}: prefill should not pick {prefix}"
        );
    }
    let long_rows: &[u64] = if cuda { &[16, 32, 48, 64] } else { &[16, 32] };
    for &rows in long_rows {
        let pv = lower(&g_pf, 0, &[(Context, 1024), (Rows, rows)], &dev).unwrap();
        assert!(pv.steps[0].kernel.name().starts_with(prefix), "rows={rows}");
    }
    if cuda {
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
            p.steps[0].kernel.name().starts_with(prefix),
            "w={width} ctx={ctx}: got {}",
            p.steps[0].kernel.name()
        );
    }

    // Kept KV cache: ring and causal, f32/fp8 and verify.
    let dev_fp8 = dev.clone().pinned(Pins::default().kept(FP8_FORM));
    let dev_fp8_bf16 = dev_fp8.clone().with_compute(Compute::Bf16);
    for mask in [Mask::Back(63), Mask::Causal] {
        let gk = common::kept_graph(mask, 512, 16);
        for (d, rows, want_entry) in [
            (&dev, 1u64, "rocm_dec_sunk_128_f32"),
            (&dev_fp8, 1, "rocm_dec_sunk_128_fp8"),
            (&dev_fp8, 8, "rocm_dec_verify_128_fp8"),
            (
                &dev_fp8_bf16,
                8,
                if cuda {
                    "cuda_dec_verify_tc_128_fp8"
                } else {
                    "rocm_dec_verify_128_fp8"
                },
            ),
            (
                &dev,
                8,
                if cuda {
                    "rocm_dec_verify_128_f32"
                } else {
                    "rocm_dec_grp_128_f32"
                },
            ),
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
fn cuda_decode_entries() {
    let src = cuda_decode_source();
    check_entries(src);
    assert!(
        src.contains("cuda_dec_verify_tc_128_fp8"),
        "missing cuda_dec_verify_tc_128_fp8"
    );
}

#[test]
fn cuda_decode_selection() {
    check_selection(test_platform("cuda", "sm_120", 48 * 1024), "cuda_decode");
}

#[test]
fn cuda_decode_sm75_fallback() {
    let sm75 = test_platform("cuda", "sm_75", 48 * 1024);
    let dev = Device::default()
        .on(sm75)
        .with_compute(Compute::Bf16)
        .pinned(Pins::default().kept(FP8_FORM));
    let gk = common::kept_graph(Mask::Causal, 512, 16);
    let pk = lower(&gk, 0, &[(Context, 512), (Rows, 8)], &dev).unwrap();
    let step = pk
        .steps
        .iter()
        .find(|s| s.kernel.name().starts_with("cuda_decode"))
        .expect("missing cuda_decode on sm_75");
    let Source::Fixed { entry, .. } = step.kernel.source() else {
        panic!("expected fixed source");
    };
    assert_eq!(entry, "rocm_dec_verify_128_fp8");
}

#[test]
fn rocm_decode_selection() {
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
        (8, 512, 24, 2, 256, Mask::Causal, 0, 0, false),
    ];
    if backend == Backend::Cuda {
        cases.push((48, 512, 24, 8, 128, Mask::Back(255), 2, 1024, true));
    } else {
        cases.push((32, 1024, 24, 8, 128, Mask::Back(767), 2, 1024, true));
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
        // ROCm verify rows run f16 WMMA tiles.
        let f16 = backend == Backend::Rocm && rows > 4 && dim <= 128;
        let (min_cos, max_diff) = if f16 { (0.9999, 2e-3) } else { (0.99999, 1e-4) };
        assert!(
            cos >= min_cos && diff < max_diff,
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
fn cuda_decode_parity() {
    check_gpu_parity(Backend::Cuda, "cuda_decode_");
}

fn cuda_live() -> Option<(tessera_lower::Settings, Platform)> {
    if picked() != Some(Backend::Cuda) {
        return None;
    }
    let settings = runs()
        .into_iter()
        .find(|s| s.gpu() == Some(Backend::Cuda))?;
    let probe = lower(
        &decode_graph(Case {
            seqs: 1,
            ctx: 64,
            heads: 4,
            kv_heads: 2,
            width: 64,
            mask: Mask::Causal,
            sink_mode: 0,
            rel_win: 0,
            fused_rel: false,
        }),
        0,
        &[(Context, 64), (Rows, 1)],
        &Device::guess(&settings),
    )
    .unwrap();
    let platform = open(probe, &settings).unwrap().platform();
    Some((settings, platform))
}

fn cuda_bf16_live() -> Option<(Settings, Platform)> {
    cuda_live().filter(|(_, p)| p.bf16_tile().is_some())
}

#[test]
fn cuda_verify_tc_parity() {
    let Some((settings, platform)) = cuda_bf16_live() else {
        return;
    };
    let dev_fp8 = Device::guess(&settings)
        .on(platform.clone())
        .with_compute(Compute::Bf16)
        .pinned(Pins::default().kept(FP8_FORM));
    let dev_fp8_bf16 = Device::guess(&settings)
        .on(platform)
        .with_compute(Compute::Bf16)
        .pinned(Pins::all(tessera_lower::form::BF16_FORM).kept(FP8_FORM));
    let mut rng = Noise(12345);
    let draw_fp8 = |shape: Vec<usize>, scale: f32, rng: &mut Noise| {
        let n: usize = shape.iter().product();
        let raw: Vec<f32> = (0..n).map(|_| rng.draw() * scale).collect();
        let packed = FP8_FORM.pack(&raw);
        Tensor::f32(shape, FP8_FORM.unpack_all(&packed))
    };
    let draw_scaled = |shape: Vec<usize>, scale: f32, rng: &mut Noise| {
        let n: usize = shape.iter().product();
        Tensor::f32(shape, (0..n).map(|_| rng.draw() * scale).collect())
    };

    for (bf16_w, mixed, rows, ctx, heads, kv_heads, mask, sink_mode, rel_win, fused_rel) in [
        (
            true,
            false,
            8usize,
            128u64,
            24u64,
            8u64,
            Mask::Causal,
            2u8,
            1024u64,
            true,
        ),
        (true, false, 8, 512, 24, 8, Mask::Causal, 2, 1024, true),
        (true, false, 8, 2048, 24, 8, Mask::Back(1023), 2, 1024, true),
        (true, false, 5, 512, 24, 8, Mask::Causal, 2, 1024, true),
        (true, false, 2, 512, 24, 8, Mask::Causal, 2, 1024, true),
        (true, false, 8, 2048, 24, 8, Mask::Causal, 2, 1024, false),
        (true, true, 8, 512, 24, 8, Mask::Causal, 2, 1024, true),
        (false, false, 6, 512, 16, 2, Mask::Causal, 2, 0, false),
    ] {
        let dev_use = if bf16_w { &dev_fp8_bf16 } else { &dev_fp8 };
        let mut dims = vec![
            Dim::fixed(Seqs, 2),
            Dim::bounded(Context, ctx),
            Dim::bounded(Rows, 16),
            Dim::fixed(Heads, heads),
            Dim::fixed(KvHeads, kv_heads),
            Dim::fixed(HeadDim, 128),
        ];
        if rel_win > 0 {
            dims.push(Dim::fixed(REL_WIN, rel_win));
            if fused_rel {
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
            ty: TensorType::new([Rows, KvHeads, HeadDim], DType::F32),
        };
        let id_p = |role| Port {
            role,
            ty: TensorType::new([Rows], DType::U32),
        };
        let kept = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
        let (kk, vk) = (m.kept(kept.clone()), m.kept(kept));
        let scale = 128f32.sqrt().recip();
        let mut path = vec![PathSeg::Field("rel_proj".into())];
        let proj = (rel_win > 0 && fused_rel)
            .then(|| Linear::declare(&m, &mut path, &[REL_DIM.into(), REL_WIN.into()]));
        let s_p = Port {
            role: Role::Tokens,
            ty: if sink_mode == 1 {
                TensorType::new([Heads], DType::F32)
            } else {
                TensorType::new([Rows, Heads], DType::F32)
            },
        };
        let [a, b, d, e, f] = [
            q_p,
            kv_p.clone(),
            kv_p,
            id_p(Role::Slots),
            id_p(Role::Positions),
        ];
        let out = if rel_win > 0 {
            let r_dim = if fused_rel { REL_DIM } else { REL_WIN };
            let r_p = Port {
                role: Role::Tokens,
                ty: TensorType::new([Rows, Heads, r_dim], DType::F32),
            };
            let [q, k, v, sl, po, si, r_in] = m.entry(EntryKind::Step, [a, b, d, e, f, s_p, r_p]);
            let by = [&sl, &po];
            let (ka, va) = (k.append(&kk, by), v.append(&vk, by));
            let rb = match &proj {
                Some(p) => r_in.matmul(p),
                None => r_in,
            };
            m.attend_rows_biased(
                mask,
                scale,
                [&q, &ka, &va],
                by,
                None,
                [(sink_mode > 0).then_some(&si), Some(&rb)],
            )
        } else {
            let [q, k, v, sl, po, si] = m.entry(EntryKind::Step, [a, b, d, e, f, s_p]);
            let by = [&sl, &po];
            let (ka, va) = (k.append(&kk, by), v.append(&vk, by));
            m.attend_rows_biased(mask, scale, [&q, &ka, &va], by, None, [Some(&si), None])
        };
        let g = m.finish([(Role::Logits, &out)]);
        let plan = lower(&g, 0, &[(Context, ctx), (Rows, rows as u64)], dev_use).unwrap();
        let entry = plan
            .steps
            .iter()
            .find_map(|s| {
                if let Source::Fixed { entry, .. } = s.kernel.source()
                    && entry.contains("dec")
                {
                    return Some(entry);
                }
                None
            })
            .unwrap();
        assert_eq!(entry, "cuda_dec_verify_tc_128_fp8");
        let weights = if rel_win > 0 && fused_rel {
            vec![draw_f32(vec![rel_win as usize, 16], &mut rng)]
        } else {
            vec![]
        };
        let mut store = Store::default();
        let mut runner = open(plan, &settings).unwrap();
        for (i, w) in weights.iter().enumerate() {
            runner.load(i as u32, w.view()).unwrap();
        }
        let steps = if ctx >= 512 { 16u32 } else { 12u32 };
        for step in 0..steps {
            let slots: Vec<u32> = if mixed {
                (0..rows).map(|r| (r % 2) as u32).collect()
            } else {
                vec![0u32; rows]
            };
            let positions: Vec<u32> = if mixed {
                (0..rows as u32)
                    .map(|r| (step * (rows as u32 / 2) + r / 2) % (ctx as u32))
                    .collect()
            } else {
                (0..rows as u32)
                    .map(|r| (step * rows as u32 + r) % (ctx as u32))
                    .collect()
            };
            let mut inputs = vec![
                draw_scaled(vec![rows, heads as usize, 128], 1.5, &mut rng),
                draw_fp8(vec![rows, kv_heads as usize, 128], 1.5, &mut rng),
                draw_fp8(vec![rows, kv_heads as usize, 128], 1.5, &mut rng),
                Tensor::u32(vec![rows], slots),
                Tensor::u32(vec![rows], positions),
                draw_scaled(
                    if sink_mode == 1 {
                        vec![heads as usize]
                    } else {
                        vec![rows, heads as usize]
                    },
                    4.0,
                    &mut rng,
                ),
            ];
            if rel_win > 0 {
                let r_shape = if fused_rel {
                    vec![rows, heads as usize, 16]
                } else {
                    vec![rows, heads as usize, rel_win as usize]
                };
                inputs.push(draw_scaled(r_shape, 1.5, &mut rng));
            }
            let want = run_kept(&g, &weights, &mut store, 0, &inputs).unwrap();
            let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
            let got = runner.run(&views).unwrap().remove(0);
            let diff = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
            let cos = tessera_testkit::cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
            assert!(
                diff < 2e-2 && cos > 0.999,
                "mixed={mixed} rows={rows} ctx={ctx} h={heads}/{kv_heads} {mask:?} step={step}: cos={cos:.6} diff={diff:.3e}"
            );
        }
    }
}

fn fixed_entries(steps: &[tessera_lower::Step]) -> Vec<&str> {
    steps
        .iter()
        .filter_map(|s| match s.kernel.source() {
            Source::Fixed { entry, .. } => Some(entry),
            _ => None,
        })
        .collect()
}

#[test]
fn cuda_decode_cancel_exact() {
    let g = common::kept_graph(Mask::Causal, 64, 16);
    let dev_exact = Device::default()
        .on(test_platform("cuda", "sm_120", 48 * 1024))
        .with_compute(Compute::Exact)
        .pinned(Pins::default().kept(FP8_FORM));
    let plan = lower(&g, 0, &[(Context, 64), (Rows, 2)], &dev_exact).unwrap();
    assert!(fixed_entries(&plan.steps).contains(&"rocm_dec_sunk_128_fp8"));
    let plan8 = lower(&g, 0, &[(Context, 64), (Rows, 8)], &dev_exact).unwrap();
    assert!(fixed_entries(&plan8.steps).contains(&"rocm_dec_verify_128_fp8"));

    let Some((settings, platform)) = cuda_live() else {
        return;
    };
    let dev = Device::guess(&settings)
        .on(platform)
        .with_compute(Compute::Exact)
        .pinned(Pins::default().kept(FP8_FORM));
    let plan = lower(&g, 0, &[(Context, 64), (Rows, 2)], &dev).unwrap();
    let mut runner = open(plan, &settings).unwrap();
    let mut store = Store::default();

    let (rows, heads, kv_heads, dim) = (2usize, 24usize, 8usize, 128usize);
    let mut q_vals = vec![0.0f32; rows * heads * dim];
    for i in 0..(rows * heads) {
        for p in 0..(dim / 2) {
            q_vals[i * dim + 2 * p] = 1.0 + 2.0f32.powi(-12);
            q_vals[i * dim + 2 * p + 1] = 1.0;
        }
    }
    let mut k_vals = vec![0.0f32; rows * kv_heads * dim];
    for h in 0..kv_heads {
        for p in 0..(dim / 2) {
            k_vals[h * dim + 2 * p] = 448.0;
            k_vals[h * dim + 2 * p + 1] = -448.0;
        }
    }
    let mut v_vals = vec![0.0f32; rows * kv_heads * dim];
    v_vals[..kv_heads * dim].fill(1.0);
    let inputs = vec![
        Tensor::f32(vec![rows, heads, dim], q_vals),
        Tensor::f32(vec![rows, kv_heads, dim], k_vals),
        Tensor::f32(vec![rows, kv_heads, dim], v_vals),
        Tensor::u32(vec![rows], vec![0u32, 0]),
        Tensor::u32(vec![rows], vec![0u32, 1]),
    ];
    let want = run_kept(&g, &[], &mut store, 0, &inputs).unwrap();
    let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
    let got = runner.run(&views).unwrap().remove(0);
    let (g1, w1) = (
        got.floats().unwrap()[heads * dim],
        want[0].floats().unwrap()[heads * dim],
    );
    assert!(
        (w1 - 0.649_927).abs() < 1e-3 && (g1 - w1).abs() < 1e-4,
        "cancellation mismatch: got={g1} want={w1}"
    );
}

#[test]
fn cuda_decode_bf16_range() {
    let g = common::kept_graph(Mask::Causal, 64, 16);
    let Some((settings, platform)) = cuda_bf16_live() else {
        return;
    };
    let dev = Device::guess(&settings)
        .on(platform)
        .with_compute(Compute::Bf16)
        .pinned(Pins::default().kept(FP8_FORM));
    let plan = lower(&g, 0, &[(Context, 64), (Rows, 8)], &dev).unwrap();
    assert!(fixed_entries(&plan.steps).contains(&"cuda_dec_verify_tc_128_fp8"));
    let mut runner = open(plan, &settings).unwrap();

    let (rows, heads, kv_heads, dim) = (8usize, 24usize, 8usize, 128usize);
    let slots = vec![0u32, 0, 1, 1, 1, 1, 1, 1];
    let pos = vec![0u32, 1, 0, 1, 2, 3, 4, 5];
    let mut q_vals = vec![0.0f32; rows * heads * dim];
    for i in 0..(rows * heads) {
        q_vals[i * dim] = 65_536.0;
    }
    let mut k_vals = vec![0.0f32; rows * kv_heads * dim];
    for i in 0..(rows * kv_heads) {
        k_vals[i * dim] = 1.0;
    }
    let mut v_vals = vec![0.0f32; rows * kv_heads * dim];
    v_vals[kv_heads * dim..2 * kv_heads * dim].fill(1.0);
    let inputs = [
        Tensor::f32(vec![rows, heads, dim], q_vals),
        Tensor::f32(vec![rows, kv_heads, dim], k_vals),
        Tensor::f32(vec![rows, kv_heads, dim], v_vals),
        Tensor::u32(vec![rows], slots.clone()),
        Tensor::u32(vec![rows], pos.clone()),
    ];
    let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
    let got = runner.run(&views).unwrap().remove(0);
    let g1 = got.floats().unwrap()[heads * dim];
    assert!(
        g1.is_finite() && (g1 - 0.5).abs() < 1e-3,
        "BF16 large-Q overflow: got={g1}"
    );

    // Mixed magnitudes in one half-row: Q=(2^26, 1), K0=(0, 16).
    let mut q_mix = vec![0.0f32; rows * heads * dim];
    for i in 0..(rows * heads) {
        q_mix[i * dim] = 67_108_864.0;
        q_mix[i * dim + 1] = 1.0;
    }
    let mut k_mix = vec![0.0f32; rows * kv_heads * dim];
    for h in 0..kv_heads {
        k_mix[h * dim + 1] = 16.0;
    }
    let mut v_mix = vec![0.0f32; rows * kv_heads * dim];
    v_mix[..kv_heads * dim].fill(1.0);
    let mix_inputs = [
        Tensor::f32(vec![rows, heads, dim], q_mix),
        Tensor::f32(vec![rows, kv_heads, dim], k_mix),
        Tensor::f32(vec![rows, kv_heads, dim], v_mix),
        Tensor::u32(vec![rows], slots),
        Tensor::u32(vec![rows], pos),
    ];
    let mix_views: Vec<_> = mix_inputs.iter().map(Tensor::view).collect();
    let got_mix = runner.run(&mix_views).unwrap().remove(0);
    let m1 = got_mix.floats().unwrap()[heads * dim];
    assert!(
        m1.is_finite() && (m1 - 0.804_43).abs() < 1e-3,
        "BF16 mixed mismatch: got={m1}"
    );
}

#[test]
fn cuda_decode_bf16_tail() {
    let Some((settings, platform)) = cuda_bf16_live() else {
        return;
    };
    let (ctx, rows, heads, kv_heads, dim) = (32_768usize, 8usize, 24usize, 8usize, 128usize);
    let g = common::kept_graph(Mask::Causal, ctx as u64, rows as u64);
    let mut dev = Device::guess(&settings)
        .on(platform)
        .with_compute(Compute::Bf16)
        .pinned(Pins::default().kept(FP8_FORM));
    dev.knobs.parse("cuda_decode_sunk:splits=1").unwrap();
    let plan = lower(&g, 0, &[(Context, ctx as u64), (Rows, rows as u64)], &dev).unwrap();
    let entries = fixed_entries(&plan.steps);
    assert!(entries.contains(&"cuda_dec_verify_tc_128_fp8"));
    assert!(!entries.contains(&"rocm_dec_merge"));
    let (k_slot, v_slot) = (plan.kept[0].1, plan.kept[1].1);
    let mut runner = open(plan, &settings).unwrap();

    // Preload 32,768 FP8 KV rows: K0=V0=0, tail K=(-160,0..), V=448.
    let (k_neg160, v_448) = (FP8_FORM.pack(&[-160.0])[0], FP8_FORM.pack(&[448.0])[0]);
    let mut k_bytes = vec![0u8; 2 * ctx * kv_heads * dim];
    let mut v_bytes = vec![0u8; 2 * ctx * kv_heads * dim];
    for t in 1..ctx {
        for h in 0..kv_heads {
            let off = (t * kv_heads + h) * dim;
            k_bytes[off] = k_neg160;
            v_bytes[off..off + dim].fill(v_448);
        }
    }
    runner.held_mut().upload(k_slot, &k_bytes).unwrap();
    runner.held_mut().upload(v_slot, &v_bytes).unwrap();

    let mut q_vals = vec![0.0f32; rows * heads * dim];
    for i in 0..(rows * heads) {
        q_vals[i * dim] = 1.25;
    }
    let mut k_step = vec![0.0f32; rows * kv_heads * dim];
    for i in 0..(rows * kv_heads) {
        k_step[i * dim] = -160.0;
    }
    let v_step = vec![448.0f32; rows * kv_heads * dim];
    let pos: Vec<u32> = ((ctx - rows)..ctx).map(|p| p as u32).collect();
    let inputs = [
        Tensor::f32(vec![rows, heads, dim], q_vals),
        Tensor::f32(vec![rows, kv_heads, dim], k_step),
        Tensor::f32(vec![rows, kv_heads, dim], v_step),
        Tensor::u32(vec![rows], vec![0u32; rows]),
        Tensor::u32(vec![rows], pos),
    ];
    let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
    let got = runner.run(&views).unwrap().remove(0);
    let g_last = got.floats().unwrap()[(rows - 1) * heads * dim];
    assert!(
        g_last.is_finite() && (g_last - 0.308_39).abs() < 2e-3,
        "BF16 tail underflow mismatch: got={g_last}, want~0.30839"
    );
}

#[test]
fn rocm_decode_parity() {
    check_gpu_parity(Backend::Rocm, "rocm_decode_");
}
