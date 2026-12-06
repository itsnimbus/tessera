//! Selection and ROCm GPU parity tests for `flash_sunk_rocm`.

use tessera_attention as _;

mod common;
use std::collections::HashSet;
use tessera_cuda_rocm_attention::{cuda_sunk_source, rocm_sunk_source};
use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::Platform;
use tessera_graph::{
    DType, Dim, DimName,
    DimName::{Context, HeadDim, Heads, KvHeads, Rows, Segments, Seqs},
    EntryKind, Graph, Mask, Op, PathSeg, Port, Role, TensorType,
};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, Load, Pins, Site};
use tessera_lower::{Arg, Compute, Device, Settings, Shape, Source, lower};
use tessera_run::{open, overrides};
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::{Linear, Model, Weights};

const REL_DIM: DimName = DimName::named("RelDim");
const REL_WIN: DimName = DimName::named("RelWin");

fn rocm_rdna3() -> Platform {
    common::test_platform("rocm", "gfx1151", 64 << 10)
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
    let tok = |sh: &[DimName]| Port {
        role: Role::Tokens,
        ty: TensorType::new(sh.iter().map(|&d| d.into()).collect::<Vec<_>>(), DType::F32),
    };
    let u32_row = |role| Port {
        role,
        ty: TensorType::new([Rows], DType::U32),
    };
    let kv_p = tok(&[Seqs, Context, KvHeads, HeadDim]);
    let mut ports = vec![
        tok(&[Rows, Heads, HeadDim]),
        kv_p.clone(),
        kv_p,
        u32_row(Role::Slots),
        u32_row(Role::Positions),
        tok(&[Rows, Heads]),
    ];
    if rel_win > 0 {
        ports.push(tok(&[
            Rows,
            Heads,
            if fused_rel { REL_DIM } else { REL_WIN },
        ]));
    }
    let e = m.entry_many(EntryKind::Step, &ports);
    let rb = (rel_win > 0).then(|| {
        if fused_rel {
            let mut path = vec![PathSeg::Field("rel_proj".into())];
            e[6].matmul(&Linear::declare(
                &m,
                &mut path,
                &[REL_DIM.into(), REL_WIN.into()],
            ))
        } else {
            e[6].clone()
        }
    });
    let out = m.attend_rows_biased(
        mask,
        (width as f32).sqrt().recip(),
        [&e[0], &e[1], &e[2]],
        [&e[3], &e[4]],
        None,
        [Some(&e[5]), rb.as_ref()],
    );
    m.finish([(Role::Logits, &out)])
}

#[test]
fn rocm_sunk_selection() {
    assert!(!rocm_sunk_source().is_empty() && !cuda_sunk_source().is_empty());
    let dev = Device::guess(&Settings::default()).on(rocm_rdna3());
    let g_fused = sunk_graph(512, 24, 8, 128, Mask::Back(1023), 1024, true);
    let r = "flash_sunk_rocm";
    for rows in [16u64, 64, 384] {
        let p = lower(&g_fused, 0, &[(Context, 512), (Rows, rows)], &dev).unwrap();
        assert_eq!((p.steps.len(), p.steps[0].kernel.name()), (1, r));
        assert_eq!(&*p.steps[0].kernel.entry(), "rocm_flash_sunk_128_f32_rel");
    }
    for (rows, ctx, heads, kv_heads, dim, mask, rel_win) in [
        (36u64, 128u64, 12u64, 4u64, 64u64, Mask::Back(31), 64u64),
        (20, 64, 8, 2, 128, Mask::Causal, 0),
        (64, 256, 24, 2, 256, Mask::Causal, 0),
    ] {
        let g = sunk_graph(ctx, heads, kv_heads, dim, mask, rel_win, false);
        let p = lower(&g, 0, &[(Context, ctx), (Rows, rows)], &dev).unwrap();
        assert_eq!((p.steps.len(), p.steps[0].kernel.name()), (1, r));
    }
    let g_kept = common::kept_graph_sunk(Mask::Back(127), 256, 256, true);
    let dev_fp8 = dev.clone().pinned(Pins::default().kept(FP8_FORM));
    let p = lower(&g_kept, 0, &[(Context, 256), (Rows, 128)], &dev_fp8).unwrap();
    let hit = p.steps.iter().find(|s| s.rule == r).unwrap();
    assert_eq!(&*hit.kernel.entry(), "rocm_flash_sunk_128_fp8");
    let p_dec = lower(&g_fused, 0, &[(Context, 512), (Rows, 4)], &dev).unwrap();
    assert!(p_dec.steps.iter().all(|s| s.kernel.name() != r));
}

fn run_sunk_parity(
    backend: Backend,
    want_name: &str,
    min_cos: f32,
    max_diff: f32,
    kept_forms: &[(&'static dyn Load, f32, f32)],
) {
    if picked() != Some(backend) {
        return;
    }
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(backend)) else {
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
    if backend == Backend::Cuda && platform.bf16_tile().is_none() {
        return;
    }
    let dev = Device::guess(&settings).on(platform);
    let mut rng = Noise(4242);

    let off = if backend == Backend::Cuda { 48 } else { 0 };
    let mut cases = vec![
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
        (48 + off, 128, 24, 8, 128, Mask::Causal, 128, true, true),
        (36 + off, 128, 12, 4, 64, Mask::Back(31), 64, false, true),
        (20 + off, 128, 8, 2, 128, Mask::Causal, 0, false, false),
        (48 + off, 128, 24, 2, 256, Mask::Causal, 0, false, false),
    ];
    if backend == Backend::Cuda {
        cases.push((80, 128, 8, 2, 256, Mask::Back(63), 128, true, false));
        cases.push((72, 128, 8, 2, 256, Mask::Causal, 64, false, true));
    }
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
        let cdev = if backend == Backend::Cuda && dim == 256 {
            dev.clone().with_compute(Compute::Bf16)
        } else {
            dev.clone()
        };
        let plan = lower(&g, 0, &[(Context, ctx as u64), (Rows, rows as u64)], &cdev).unwrap();
        assert_eq!(
            (plan.steps.len(), plan.steps[0].kernel.name()),
            (1, want_name)
        );
        let (slots, positions): (Vec<u32>, Vec<u32>) = if mixed {
            (
                (0..rows).map(|r| (r & 1) as u32).collect(),
                (0..rows).map(|r| (r / 2) as u32).collect(),
            )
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
            inputs.push(fill_f32(
                vec![rows, heads, if fused_rel { 16 } else { rel_win }],
                &mut rng,
            ));
        }
        let weights = if fused_rel {
            vec![fill_f32(vec![rel_win, 16], &mut rng)]
        } else {
            vec![]
        };
        let (cos, diff) = common::compare(&g, plan, &settings, &weights, &inputs);
        assert!(
            cos >= min_cos && diff < max_diff,
            "{want_name} rows={rows} d={dim} rw={rel_win} fr={fused_rel} mix={mixed}: cos={cos:.6} diff={diff:.3e}"
        );
    }

    // Kept KV prefill parity on Ring (SWA) and Causal layouts.
    let kept_sunk = backend == Backend::Cuda;
    let krows = if kept_sunk { 72usize } else { 40usize };
    let kctx = if kept_sunk { 160u64 } else { 128u64 };
    let dims: &[usize] = if backend == Backend::Cuda {
        &[128, 256]
    } else {
        &[128]
    };
    for &dim in dims {
        for &(kv_form, k_cos, k_diff) in kept_forms {
            let kdev = if backend == Backend::Cuda && dim == 256 {
                dev.clone()
                    .with_compute(Compute::Bf16)
                    .pinned(Pins::default().kept(kv_form))
            } else {
                dev.clone().pinned(Pins::default().kept(kv_form))
            };
            for mask in [Mask::Back(31), Mask::Causal] {
                let gk =
                    common::kept_graph_sunk_dim(mask, kctx, krows as u64, dim as u64, kept_sunk);
                let plan = lower(&gk, 0, &[(Context, kctx), (Rows, krows as u64)], &kdev).unwrap();
                assert!(plan.steps.iter().any(|s| s.kernel.name() == want_name));
                let mut store = Store::default();
                let mut runner = open(plan, &settings).unwrap();
                for chunk in 0..2u32 {
                    let pos: Vec<u32> = (0..krows as u32)
                        .map(|i| chunk * krows as u32 + i)
                        .collect();
                    let mut inputs = vec![
                        fill_f32(vec![krows, 24, dim], &mut rng),
                        fill_f32(vec![krows, 8, dim], &mut rng),
                        fill_f32(vec![krows, 8, dim], &mut rng),
                        Tensor::u32(vec![krows], vec![0u32; krows]),
                        Tensor::u32(vec![krows], pos),
                    ];
                    if kept_sunk {
                        inputs.push(fill_f32(vec![krows, 24], &mut rng));
                    }
                    let want = run_kept(&gk, &[], &mut store, 0, &inputs).unwrap();
                    let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
                    let got = runner.run(&views).unwrap().remove(0);
                    let (gv, wv) = (got.floats().unwrap(), want[0].floats().unwrap());
                    let (cos, diff) = (cosine_f32(gv, wv), max_abs_diff(gv, wv));
                    assert!(
                        cos >= k_cos && diff < k_diff,
                        "{want_name} kept d={dim} {} {mask:?} chunk={chunk}: cos={cos:.6} diff={diff:.3e}",
                        kv_form.name()
                    );
                }
            }
        }
    }
}

#[test]
fn rocm_sunk_parity() {
    run_sunk_parity(
        Backend::Rocm,
        "flash_sunk_rocm",
        0.9999,
        2e-3,
        &[(F32_FORM, 0.9999, 2e-3)],
    );
}

fn cuda_gpu_named(arch: &str, name: &str) -> Platform {
    let mut p = common::test_platform("cuda", arch, 96 << 10);
    p.name = name.into();
    p
}

fn cuda_gpu(arch: &str) -> Platform {
    common::test_platform("cuda", arch, 96 << 10)
}

fn cuda_dev(plat: Platform, c: Compute, kv: &'static dyn Load) -> Device {
    Device::guess(&Settings::default())
        .on(plat)
        .with_compute(c)
        .pinned(Pins::default().kept(kv))
}

fn with_q_bf16(mut g: Graph) -> Graph {
    g.entries[0].inputs[0].ty.dtype = DType::Bf16;
    for node in &mut g.nodes {
        if matches!(node.op, Op::Input { port: 0, .. }) {
            node.ty.dtype = DType::Bf16;
        }
    }
    g
}

#[test]
fn cuda_sunk_selection() {
    let g128 = common::kept_graph_sunk(Mask::Back(127), 256, 256, true);
    let g256 = common::kept_graph_sunk_dim(Mask::Causal, 256, 256, 256, true);
    let sizes = [(Context, 256), (Rows, 128)];
    let (ex, bf) = (Compute::Exact, Compute::Bf16);
    let (r_cu, r_fb) = ("flash_sunk_cuda", "flash_sunk_cuda_fallback");
    for (g, arch, c, kv, rule, suf) in [
        (&g128, "sm_120", ex, F32_FORM, r_cu, "128_f32"),
        (&g128, "sm_120", ex, BF16_FORM, r_cu, "128_bf16"),
        (&g128, "sm_120", ex, FP8_FORM, r_cu, "128_fp8"),
        (&g128, "sm_80", ex, BF16_FORM, r_cu, "128_bf16"),
        (&g256, "sm_120", bf, F32_FORM, r_cu, "256_f32"),
        (&g256, "sm_120", bf, BF16_FORM, r_cu, "256_bf16"),
        (&g256, "sm_120", bf, FP8_FORM, r_cu, "256_fp8"),
        (&g256, "sm_80", bf, FP8_FORM, r_fb, "256_fp8_bf16"),
        (&g256, "sm_89", bf, FP8_FORM, r_fb, "256_fp8_bf16"),
        (&g256, "sm_90", bf, FP8_FORM, r_fb, "256_fp8_bf16"),
    ] {
        let plan = lower(g, 0, &sizes, &cuda_dev(cuda_gpu(arch), c, kv)).unwrap();
        let hit = plan
            .steps
            .iter()
            .find(|s| s.rule == rule)
            .unwrap_or_else(|| panic!("expected {rule} on {arch} kv={}", kv.name()));
        assert_eq!(&*hit.kernel.entry(), format!("cuda_flash_sunk_{suf}"));
    }

    // D=256 CUDA falls back under Compute::Exact.
    for kv in [F32_FORM, BF16_FORM, FP8_FORM] {
        let plan = lower(&g256, 0, &sizes, &cuda_dev(cuda_gpu("sm_120"), ex, kv)).unwrap();
        assert!(plan.steps.iter().all(|s| s.kernel.name() != r_cu));
    }

    // Modeled BK and load_key match native FP8 vs fallback arch.
    let sizes128 = [(Context, 128), (Rows, 128)];
    let pick_step = |plat: Platform, rule: &str| {
        let dev = cuda_dev(plat, bf, FP8_FORM);
        lower(&g256, 0, &sizes128, &dev)
            .unwrap()
            .steps
            .into_iter()
            .find(|s| s.rule == rule)
            .unwrap()
    };
    let (s_fp8, s_fb, s_ada) = (
        pick_step(cuda_gpu_named("sm_121", "NVIDIA GB10"), r_cu),
        pick_step(cuda_gpu("sm_80"), r_fb),
        pick_step(cuda_gpu("sm_89"), r_fb),
    );
    assert_eq!(&*s_fp8.kernel.entry(), "cuda_flash_sunk_256_fp8");
    assert_eq!(&*s_fb.kernel.entry(), "cuda_flash_sunk_256_fp8_bf16");
    assert_eq!(&*s_ada.kernel.entry(), "cuda_flash_sunk_256_fp8_bf16");
    assert_eq!(s_fp8.kernel.load(128 * 24 * 256).unwrap().trips, 2.0);
    assert_eq!(s_fb.kernel.load(128 * 24 * 256).unwrap().trips, 8.0);
    assert_eq!(s_ada.kernel.load(128 * 24 * 256).unwrap().trips, 8.0);
    assert_ne!(s_fp8.kernel.load_key(), s_fb.kernel.load_key());
    assert_eq!(s_fb.kernel.load_key(), s_ada.kernel.load_key());

    // sm_75 lacks BF16 MMA tiles.
    let plan75 = lower(
        &g128,
        0,
        &sizes,
        &cuda_dev(cuda_gpu("sm_75"), ex, BF16_FORM),
    )
    .unwrap();
    assert!(plan75.steps.iter().all(|s| s.rule != r_cu));

    // Distinct keys across all 4 I/O ABIs for d=128/256 FP8.
    let gb10 = cuda_gpu_named("sm_121", "NVIDIA GB10");
    for (dim, prefix) in [
        (128u64, "cuda_flash_sunk_128_fp8"),
        (256u64, "cuda_flash_sunk_256_fp8"),
    ] {
        let g_base = common::kept_graph_sunk_dim(Mask::Causal, 256, 256, dim, true);
        let g_xbf16 = with_q_bf16(g_base.clone());
        let (mut seen_ovr, mut seen_keys) = (HashSet::new(), HashSet::new());
        for (x_bf16, y_bf16, suffix) in [
            (false, false, ""),
            (true, false, "_xbf16"),
            (false, true, "_ybf16"),
            (true, true, "_xbf16_ybf16"),
        ] {
            let want_entry = format!("{prefix}{suffix}");
            let mut pins = Pins::default().kept(FP8_FORM);
            if y_bf16 {
                pins = pins.site(Site::Attention, BF16_FORM).outputs(BF16_FORM);
            }
            let dev_io = Device::guess(&Settings::default())
                .on(gb10.clone())
                .with_compute(bf)
                .pinned(pins);
            let plan_io = lower(
                if x_bf16 { &g_xbf16 } else { &g_base },
                0,
                &sizes128,
                &dev_io,
            )
            .unwrap();
            let step_io = plan_io
                .steps
                .iter()
                .find(|s| s.rule == r_cu)
                .unwrap_or_else(|| panic!("expected {r_cu} d={dim} x={x_bf16} y={y_bf16}"));
            let src = step_io.kernel.source();
            let ovr = overrides::entry(&src);
            assert_eq!(
                (&*step_io.kernel.entry(), ovr),
                (&*want_entry, &*want_entry)
            );
            assert!(seen_ovr.insert(ovr.to_string()));
            assert!(seen_keys.insert(step_io.kernel.load_key()));
            let (wq, oq) = if x_bf16 {
                (BF16_FORM, F32_FORM)
            } else {
                (F32_FORM, BF16_FORM)
            };
            let (wy, oy) = if y_bf16 {
                (BF16_FORM, F32_FORM)
            } else {
                (F32_FORM, BF16_FORM)
            };
            assert!(step_io.kernel.accepts(0, wq) && !step_io.kernel.accepts(0, oq));
            assert!(step_io.kernel.emits(wy) && !step_io.kernel.emits(oy));
        }
        assert_eq!((seen_ovr.len(), seen_keys.len()), (4, 4));
    }

    // BF16 I/O stays confined to cuda_flash_sunk_{128,256}_fp8.
    for (dim, arch, kv_forms) in [
        (64u64, "sm_121", &[F32_FORM, BF16_FORM, FP8_FORM][..]),
        (128u64, "sm_121", &[F32_FORM, BF16_FORM][..]),
        (256u64, "sm_121", &[F32_FORM, BF16_FORM][..]),
        (256u64, "sm_80", &[FP8_FORM][..]),
        (256u64, "sm_89", &[FP8_FORM][..]),
        (256u64, "sm_90", &[FP8_FORM][..]),
    ] {
        let g_other = with_q_bf16(common::kept_graph_sunk_dim(
            Mask::Causal,
            256,
            256,
            dim,
            true,
        ));
        for &kv in kv_forms {
            let pins = Pins::default()
                .kept(kv)
                .site(Site::Attention, BF16_FORM)
                .outputs(BF16_FORM);
            let dev = Device::guess(&Settings::default())
                .on(cuda_gpu(arch))
                .with_compute(bf)
                .pinned(pins);
            for step in &lower(&g_other, 0, &sizes128, &dev).unwrap().steps {
                if step.rule == r_cu || step.rule == r_fb {
                    assert!(
                        !step.kernel.accepts(0, BF16_FORM) && !step.kernel.emits(BF16_FORM),
                        "unexpected BF16 I/O on {arch} d={dim} kv={}",
                        kv.name(),
                    );
                }
            }
        }
    }

    // Decode rows=1 must stay off flash_sunk_cuda.
    let plan_dec = lower(
        &g256,
        0,
        &[(Context, 128), (Rows, 1)],
        &cuda_dev(gb10, bf, FP8_FORM),
    )
    .unwrap();
    assert!(plan_dec.steps.iter().all(|s| s.rule != r_cu));
}

#[test]
fn rocm_rdna4_bk_smem() {
    let r3 = rocm_rdna3();
    let r4 = common::test_platform("rocm", "gfx1201", 64 << 10);
    let g256 = sunk_graph(1024, 16, 4, 256, Mask::Causal, 0, false);
    for (plat, want) in [
        (r3.clone(), (49_152.0, 64.0)),
        (r4.clone(), (65_536.0, 32.0)),
    ] {
        let p = lower(
            &g256,
            0,
            &[(Context, 1024), (Rows, 64)],
            &Device::default().on(plat),
        )
        .unwrap();
        let load = p.steps[0].kernel.load(0).unwrap();
        assert_eq!((load.group_bytes, load.trips), want);
        assert_eq!(p.steps[0].kernel.needs().group_bytes, want.0 as usize);
    }
    let gk256 = common::kept_graph_sunk_dim(Mask::Causal, 1024, 64, 256, false);
    for (plat, want_smem) in [(r3, 42_240), (r4, 50_688)] {
        let p = lower(
            &gk256,
            0,
            &[(Context, 1024), (Rows, 8)],
            &Device::default().on(plat),
        )
        .unwrap();
        let step = p
            .steps
            .iter()
            .find(|s| s.kernel.name().starts_with("rocm_decode"))
            .unwrap();
        assert_eq!(step.kernel.needs().group_bytes, want_smem);
    }
}

#[test]
fn cuda_sunk_parity() {
    let f = [(BF16_FORM, 0.9995, 2e-2), (FP8_FORM, 0.995, 8e-2)];
    run_sunk_parity(Backend::Cuda, "flash_sunk_cuda", 0.9995, 2e-2, &f);
}

fn cuda_src(src: Source) -> &'static str {
    if let Source::Fixed { text, .. } = src {
        text[Backend::Cuda]
    } else {
        ""
    }
}

#[test]
fn cuda_sunk_fp8_knobs() {
    assert!(tessera_lower::knob_faults().is_empty());
    let g128 = common::kept_graph_sunk_dim(Mask::Causal, 256, 256, 128, false);
    let g64 = common::kept_graph_sunk_dim(Mask::Causal, 256, 256, 64, false);
    let g256 = common::kept_graph_sunk_dim(Mask::Causal, 256, 256, 256, false);
    let sizes = [(Context, 128), (Rows, 128)];
    let lower_flash = |g: &Graph, sz: &[(DimName, u64)], d: &Device| {
        lower(g, 0, sz, d)
            .unwrap()
            .steps
            .into_iter()
            .find(|s| s.rule == "flash_sunk_cuda")
            .expect("missing flash_sunk_cuda")
    };
    let mb_def = "#define CS_FP8_MIN_BLOCKS";

    // D=64 and D=128 FP8 emit CS_FP8_MIN_BLOCKS only on override.
    let base121 = cuda_dev(cuda_gpu("sm_121"), Compute::Bf16, FP8_FORM);
    for g in [&g64, &g128] {
        let s_def = lower_flash(g, &sizes, &base121);
        assert!(!cuda_src(s_def.kernel.source()).starts_with(mb_def));
        let mut keys = HashSet::from([s_def.kernel.load_key().unwrap()]);
        for mb in 1..=3 {
            let mut d = base121.clone();
            d.knobs
                .parse(&format!("flash_sunk_cuda:fp8_min_blocks={mb}"))
                .unwrap();
            let s = lower_flash(g, &sizes, &d);
            assert!(cuda_src(s.kernel.source()).starts_with(&format!("{mb_def} {mb}\n")));
            assert!(keys.insert(s.kernel.load_key().unwrap()));
        }
        assert_eq!(keys.len(), 4);
    }

    // sm_80 and sm_90 cap fp8_min_blocks=3 to 2 to avoid spills.
    for arch in ["sm_80", "sm_90"] {
        let mut d2 = cuda_dev(cuda_gpu(arch), Compute::Bf16, FP8_FORM);
        let mut d3 = d2.clone();
        d2.knobs.parse("flash_sunk_cuda:fp8_min_blocks=2").unwrap();
        d3.knobs.parse("flash_sunk_cuda:fp8_min_blocks=3").unwrap();
        let (s2, s3) = (
            lower_flash(&g128, &sizes, &d2),
            lower_flash(&g128, &sizes, &d3),
        );
        assert!(cuda_src(s3.kernel.source()).starts_with("#define CS_FP8_MIN_BLOCKS 2\n"));
        assert_eq!(s2.kernel.load_key(), s3.kernel.load_key());
    }

    // D=256 FP8 and D=128 BF16 ignore fp8_min_blocks.
    for (g, kv) in [(&g256, FP8_FORM), (&g128, BF16_FORM)] {
        let base = cuda_dev(cuda_gpu("sm_121"), Compute::Bf16, kv);
        let mut ovr = base.clone();
        ovr.knobs.parse("flash_sunk_cuda:fp8_min_blocks=2").unwrap();
        let (s0, s1) = (lower_flash(g, &sizes, &base), lower_flash(g, &sizes, &ovr));
        assert!(!cuda_src(s1.kernel.source()).starts_with(mb_def));
        assert_eq!(s0.kernel.load_key(), s1.kernel.load_key());
    }

    // Plan Rows=64 drives rows=/chip= scoping on a 2*Rows (128-row) graph.
    let g2 = common::doubled_kept_graph(16, 256, 128, 128);
    let sz2 = [(Context, 128), (Rows, 64), (Segments, 8)];
    for (spec, hit_mb, want_extra) in [
        (
            "flash_sunk_cuda:fp8_min_blocks=2,rows=64..64,chip=sm_121",
            true,
            7,
        ),
        (
            "flash_sunk_cuda:fp8_min_blocks=2,rows=128..128,chip=sm_121",
            false,
            7,
        ),
        (
            "flash_sunk_cuda:fp8_min_blocks=2,rows=64..64,chip=sm_89",
            false,
            7,
        ),
        ("flash_sunk_cuda:spread=0,rows=64..64", false, 0),
        ("flash_sunk_cuda:spread=0,rows=128..128", false, 7),
    ] {
        let mut d = base121.clone();
        d.knobs.parse(spec).unwrap();
        let s = lower_flash(&g2, &sz2, &d);
        assert_eq!(
            cuda_src(s.kernel.source()).starts_with("#define CS_FP8_MIN_BLOCKS 2\n"),
            hit_mb,
            "{spec}"
        );
        let launch = s.launches().remove(0);
        assert!(matches!(launch.shape, Shape::Grid { .. }));
        assert_eq!(launch.args.last(), Some(&Arg::count(want_extra)), "{spec}");
    }
}
