//! Selection and ROCm GPU parity tests for `flash_sunk_rocm`.

use tessera_attention as _;

mod common;
use std::collections::HashSet;
use tessera_cuda_rocm_attention::{cuda_sunk_source, rocm_sunk_source};
use tessera_gpukit::{
    backend::{Backend, picked},
    platform::{Asked, Platform},
};
use tessera_graph::{
    DType, Dim, DimName,
    DimName::{Context, HeadDim, Heads, KvHeads, Rows, Seqs},
    EntryKind, Graph, Mask, Op, PathSeg, Port, Role, TensorType,
};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, Load, Pins, Site};
use tessera_lower::{Compute, Device, Limits, Settings, lower};
use tessera_run::{open, overrides};
use tessera_run_device::testing::runs;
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
        "rocm_flash_sunk_64_f32_rel",
        "rocm_flash_sunk_64_bf16_rel",
        "rocm_flash_sunk_64_fp8_rel",
        "rocm_flash_sunk_128_f32_rel",
        "rocm_flash_sunk_128_bf16_rel",
        "rocm_flash_sunk_128_fp8_rel",
        "rocm_flash_sunk_256_f32_rel",
        "rocm_flash_sunk_256_bf16_rel",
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
        assert_eq!(
            &*plan.steps[0].kernel.entry(),
            "rocm_flash_sunk_128_f32_rel"
        );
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

    // FP8 kept KV picks the fp8 entry.
    let g_kept = common::kept_graph_sunk(Mask::Back(127), 256, 256, true);
    let dev_fp8 = dev.clone().pinned(Pins::default().kept(FP8_FORM));
    let plan = lower(&g_kept, 0, &[(Context, 256), (Rows, 128)], &dev_fp8).unwrap();
    let hit = plan.steps.iter().find(|s| s.rule == "flash_sunk_rocm");
    assert_eq!(
        &*hit.expect("flash_sunk_rocm").kernel.entry(),
        "rocm_flash_sunk_128_fp8"
    );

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

    // (rows, ctx, heads, kv_heads, dim, mask, rel_win, fused_rel, mixed_slots)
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
        let case_dev = if backend == Backend::Cuda && dim == 256 {
            dev.clone().with_compute(Compute::Bf16)
        } else {
            dev.clone()
        };
        let plan = lower(
            &g,
            0,
            &[(Context, ctx as u64), (Rows, rows as u64)],
            &case_dev,
        )
        .unwrap();
        assert_eq!(plan.steps.len(), 1);
        assert_eq!(plan.steps[0].kernel.name(), want_name);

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
                    let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
                    let diff = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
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
    Platform::new(Asked {
        backend: "cuda",
        arch: arch.into(),
        name: name.into(),
        driver: String::new(),
        limits: Limits {
            group_bytes: 96 * 1024,
            ..Limits::assumed()
        },
        units: 128,
        bandwidth: 1500e9,
        integrated: false,
        memory: 32 << 30,
    })
}

fn cuda_gpu(arch: &str) -> Platform {
    cuda_gpu_named(arch, arch)
}

#[test]
fn cuda_sunk_entries() {
    let src = cuda_sunk_source();
    for entry in [
        "cuda_flash_sunk_64_f32",
        "cuda_flash_sunk_64_bf16",
        "cuda_flash_sunk_64_fp8",
        "cuda_flash_sunk_128_f32",
        "cuda_flash_sunk_128_bf16",
        "cuda_flash_sunk_128_fp8",
        "cuda_flash_sunk_256_f32",
        "cuda_flash_sunk_256_bf16",
        "cuda_flash_sunk_256_bf16_xbf16",
        "cuda_flash_sunk_256_bf16_ybf16",
        "cuda_flash_sunk_256_bf16_xbf16_ybf16",
        "cuda_flash_sunk_256_fp8",
        "cuda_flash_sunk_256_fp8_xbf16",
        "cuda_flash_sunk_256_fp8_ybf16",
        "cuda_flash_sunk_256_fp8_xbf16_ybf16",
        "cuda_flash_sunk_256_fp8_bf16",
        "cuda_flash_sunk_256_fp8_bf16_xbf16",
        "cuda_flash_sunk_256_fp8_bf16_ybf16",
        "cuda_flash_sunk_256_fp8_bf16_xbf16_ybf16",
    ] {
        assert!(src.contains(entry), "missing {entry}");
    }
}

#[test]
fn cuda_sunk_selection() {
    let g128 = common::kept_graph_sunk(Mask::Back(127), 256, 256, true);
    let g256 = common::kept_graph_sunk_dim(Mask::Causal, 256, 256, 256, true);
    let sizes = [(Context, 256), (Rows, 128)];
    let (ex, bf) = (Compute::Exact, Compute::Bf16);
    let (r_cu, r_fb) = ("flash_sunk_cuda", "flash_sunk_cuda_fallback");
    let check_sel = |g: &Graph, arch: &str, c: Compute, kv: &'static dyn Load, rule, suf| {
        let dev = Device::guess(&Settings::default())
            .on(cuda_gpu(arch))
            .with_compute(c)
            .pinned(Pins::default().kept(kv));
        let plan = lower(g, 0, &sizes, &dev).unwrap();
        let hit = plan
            .steps
            .iter()
            .find(|s| s.rule == rule)
            .unwrap_or_else(|| panic!("expected {rule} on {arch} kv={}", kv.name()));
        assert_eq!(&*hit.kernel.entry(), format!("cuda_flash_sunk_{suf}"));
    };
    check_sel(&g128, "sm_120", ex, F32_FORM, r_cu, "128_f32");
    check_sel(&g128, "sm_120", ex, BF16_FORM, r_cu, "128_bf16");
    check_sel(&g128, "sm_120", ex, FP8_FORM, r_cu, "128_fp8");
    check_sel(&g128, "sm_80", ex, BF16_FORM, r_cu, "128_bf16");
    check_sel(&g256, "sm_120", bf, F32_FORM, r_cu, "256_f32");
    check_sel(&g256, "sm_120", bf, BF16_FORM, r_cu, "256_bf16");
    check_sel(&g256, "sm_120", bf, FP8_FORM, r_cu, "256_fp8");
    check_sel(&g256, "sm_80", bf, FP8_FORM, r_fb, "256_fp8_bf16");
    check_sel(&g256, "sm_89", bf, FP8_FORM, r_fb, "256_fp8_bf16");
    check_sel(&g256, "sm_90", bf, FP8_FORM, r_fb, "256_fp8_bf16");

    // D=256 CUDA falls back under Compute::Exact.
    for kv_form in [F32_FORM, BF16_FORM, FP8_FORM] {
        let dev = Device::guess(&Settings::default())
            .on(cuda_gpu("sm_120"))
            .with_compute(Compute::Exact)
            .pinned(Pins::default().kept(kv_form));
        let plan = lower(&g256, 0, &sizes, &dev).unwrap();
        assert!(plan.steps.iter().all(|s| s.kernel.name() != r_cu));
    }

    // Modeled BK and load_key match native FP8 vs fallback arch.
    let sizes128 = [(Context, 128), (Rows, 128)];
    let pick_step = |plat: Platform, rule: &str| {
        let dev = Device::guess(&Settings::default())
            .on(plat)
            .with_compute(Compute::Bf16)
            .pinned(Pins::default().kept(FP8_FORM));
        lower(&g256, 0, &sizes128, &dev)
            .unwrap()
            .steps
            .into_iter()
            .find(|s| s.rule == rule)
            .unwrap()
    };
    let step_fp8 = pick_step(cuda_gpu_named("sm_121", "NVIDIA GB10"), r_cu);
    let step_fb = pick_step(cuda_gpu("sm_80"), r_fb);
    let step_ada = pick_step(cuda_gpu("sm_89"), r_fb);
    assert_eq!(&*step_fp8.kernel.entry(), "cuda_flash_sunk_256_fp8");
    assert_eq!(&*step_fb.kernel.entry(), "cuda_flash_sunk_256_fp8_bf16");
    assert_eq!(&*step_ada.kernel.entry(), "cuda_flash_sunk_256_fp8_bf16");
    assert_eq!(step_fp8.kernel.load(128 * 24 * 256).unwrap().trips, 2.0);
    assert_eq!(step_fb.kernel.load(128 * 24 * 256).unwrap().trips, 8.0);
    assert_eq!(step_ada.kernel.load(128 * 24 * 256).unwrap().trips, 8.0);
    assert_ne!(step_fp8.kernel.load_key(), step_fb.kernel.load_key());
    assert_eq!(step_fb.kernel.load_key(), step_ada.kernel.load_key());

    // sm_75 lacks BF16 MMA tiles.
    let dev75 = Device::guess(&Settings::default())
        .on(cuda_gpu("sm_75"))
        .pinned(Pins::default().kept(BF16_FORM));
    let plan75 = lower(&g128, 0, &sizes, &dev75).unwrap();
    assert!(plan75.steps.iter().all(|s| s.rule != r_cu));

    // Distinct override and load keys across D=256 BF16/FP8 I/O.
    let make_xbf16 = |base: &Graph| {
        let mut g = base.clone();
        g.entries[0].inputs[0].ty.dtype = DType::Bf16;
        for node in &mut g.nodes {
            if matches!(node.op, Op::Input { port: 0, .. }) {
                node.ty.dtype = DType::Bf16;
            }
        }
        g
    };
    let g256_unsunk = common::kept_graph_sunk_dim(Mask::Causal, 256, 256, 256, false);
    let g256_xbf16 = make_xbf16(&g256);
    let g256_unsunk_xbf16 = make_xbf16(&g256_unsunk);
    let gb10 = cuda_gpu_named("sm_121", "NVIDIA GB10");
    for (plat, kv, rule, base_entry, sunk) in [
        (
            gb10.clone(),
            FP8_FORM,
            r_cu,
            "cuda_flash_sunk_256_fp8",
            true,
        ),
        (
            gb10.clone(),
            BF16_FORM,
            r_cu,
            "cuda_flash_sunk_256_bf16",
            true,
        ),
        (
            gb10.clone(),
            BF16_FORM,
            r_cu,
            "cuda_flash_sunk_256_bf16",
            false,
        ),
        (
            cuda_gpu("sm_80"),
            BF16_FORM,
            r_cu,
            "cuda_flash_sunk_256_bf16",
            true,
        ),
        (
            cuda_gpu("sm_80"),
            FP8_FORM,
            r_fb,
            "cuda_flash_sunk_256_fp8_bf16",
            true,
        ),
        (
            cuda_gpu("sm_89"),
            FP8_FORM,
            r_fb,
            "cuda_flash_sunk_256_fp8_bf16",
            true,
        ),
        (
            cuda_gpu("sm_90"),
            FP8_FORM,
            r_fb,
            "cuda_flash_sunk_256_fp8_bf16",
            true,
        ),
    ] {
        let mut seen_override_keys = HashSet::new();
        let mut seen_load_keys = HashSet::new();
        for (x_bf16, y_bf16, suffix) in [
            (false, false, ""),
            (true, false, "_xbf16"),
            (false, true, "_ybf16"),
            (true, true, "_xbf16_ybf16"),
        ] {
            let want_entry = format!("{base_entry}{suffix}");
            let g_io = match (sunk, x_bf16) {
                (true, false) => &g256,
                (true, true) => &g256_xbf16,
                (false, false) => &g256_unsunk,
                (false, true) => &g256_unsunk_xbf16,
            };
            let mut pins = Pins::default().kept(kv);
            if y_bf16 {
                pins = pins.site(Site::Attention, BF16_FORM).outputs(BF16_FORM);
            }
            let dev_io = Device::guess(&Settings::default())
                .on(plat.clone())
                .with_compute(Compute::Bf16)
                .pinned(pins);
            let plan_io = lower(g_io, 0, &sizes128, &dev_io).unwrap();
            let step_io = plan_io
                .steps
                .iter()
                .find(|s| s.rule == rule)
                .unwrap_or_else(|| {
                    panic!(
                        "expected {rule} ({want_entry}) for sunk={sunk} x_bf16={x_bf16} y_bf16={y_bf16}"
                    )
                });
            let src = step_io.kernel.source();
            let override_key = overrides::entry(&src);
            assert_eq!(&*step_io.kernel.entry(), want_entry);
            assert_eq!(override_key, want_entry);
            assert!(seen_override_keys.insert(override_key.to_string()));
            assert!(seen_load_keys.insert(step_io.kernel.load_key()));
            let want_q: &'static dyn Load = if x_bf16 { BF16_FORM } else { F32_FORM };
            let other_q: &'static dyn Load = if x_bf16 { F32_FORM } else { BF16_FORM };
            let want_y: &'static dyn Load = if y_bf16 { BF16_FORM } else { F32_FORM };
            let other_y: &'static dyn Load = if y_bf16 { F32_FORM } else { BF16_FORM };
            assert!(step_io.kernel.accepts(0, want_q));
            assert!(!step_io.kernel.accepts(0, other_q));
            assert!(step_io.kernel.emits(want_y));
            assert!(!step_io.kernel.emits(other_y));
        }
        assert_eq!(seen_override_keys.len(), 4);
        assert_eq!(seen_load_keys.len(), 4);
    }

    // BF16 I/O stays confined to D=256 bf16/fp8 KV on CUDA.
    for (dim, arch, kv_forms) in [
        (64u64, "sm_121", &[F32_FORM, BF16_FORM, FP8_FORM][..]),
        (128u64, "sm_121", &[F32_FORM, BF16_FORM, FP8_FORM][..]),
        (256u64, "sm_121", &[F32_FORM][..]),
        (256u64, "sm_80", &[F32_FORM][..]),
    ] {
        let mut g_other = common::kept_graph_sunk_dim(Mask::Causal, 256, 256, dim, true);
        g_other.entries[0].inputs[0].ty.dtype = DType::Bf16;
        for node in &mut g_other.nodes {
            if matches!(node.op, Op::Input { port: 0, .. }) {
                node.ty.dtype = DType::Bf16;
            }
        }
        for &kv in kv_forms {
            let dev_other = Device::guess(&Settings::default())
                .on(cuda_gpu(arch))
                .with_compute(Compute::Bf16)
                .pinned(
                    Pins::default()
                        .kept(kv)
                        .site(Site::Attention, BF16_FORM)
                        .outputs(BF16_FORM),
                );
            let plan_other = lower(&g_other, 0, &sizes128, &dev_other).unwrap();
            for step in &plan_other.steps {
                if step.rule == r_cu || step.rule == r_fb {
                    assert!(
                        !step.kernel.accepts(0, BF16_FORM) && !step.kernel.emits(BF16_FORM),
                        "unexpected BF16 I/O on {arch} d={dim} kv={} entry={}",
                        kv.name(),
                        step.kernel.entry(),
                    );
                }
            }
        }
    }

    // Decode rows=1 must stay off flash_sunk_cuda.
    let dev_dec = Device::guess(&Settings::default())
        .on(gb10)
        .with_compute(Compute::Bf16)
        .pinned(Pins::default().kept(FP8_FORM));
    let plan_dec = lower(&g256, 0, &[(Context, 128), (Rows, 1)], &dev_dec).unwrap();
    assert!(plan_dec.steps.iter().all(|s| s.rule != r_cu));
}

fn fill_bf16(shape: Vec<usize>, rng: &mut Noise) -> Tensor {
    let n: usize = shape.iter().product();
    let mut bytes = Vec::with_capacity(n * 2);
    for _ in 0..n {
        let bits = (rng.draw() * 0.35).to_bits();
        let rounded = ((bits.wrapping_add(0x7fff + ((bits >> 16) & 1))) >> 16) as u16;
        bytes.extend_from_slice(&rounded.to_le_bytes());
    }
    Tensor::from_bytes(shape, DType::Bf16, &bytes)
}

fn run_cuda_io(
    use_fallback: bool,
    kv_form: &'static dyn Load,
    rule: &str,
    base_entry: &str,
    min_cos: f32,
    max_diff: f32,
) {
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let probe = lower(
        &sunk_graph(64, 4, 2, 64, Mask::Causal, 0, false),
        0,
        &[(Context, 64), (Rows, 16)],
        &Device::guess(&settings),
    )
    .unwrap();
    let live_plat = open(probe, &settings).unwrap().platform();
    if live_plat.bf16_tile().is_none() {
        return;
    }
    let plat = if use_fallback {
        cuda_gpu("sm_89")
    } else {
        live_plat
    };
    let mut rng = Noise(9191);
    let krows = 72usize;
    let kctx = 160u64;
    for (x_bf16, y_bf16, suffix) in [
        (true, false, "_xbf16"),
        (false, true, "_ybf16"),
        (true, true, "_xbf16_ybf16"),
    ] {
        let want_entry = format!("{base_entry}{suffix}");
        for (mask, sunk) in [(Mask::Causal, false), (Mask::Back(31), true)] {
            let gk_ref = common::kept_graph_sunk_dim(mask, kctx, krows as u64, 256, sunk);
            let mut gk = gk_ref.clone();
            if x_bf16 {
                gk.entries[0].inputs[0].ty.dtype = DType::Bf16;
                for node in &mut gk.nodes {
                    if matches!(node.op, Op::Input { port: 0, .. }) {
                        node.ty.dtype = DType::Bf16;
                    }
                }
            }
            let mut pins = Pins::default().kept(kv_form);
            if y_bf16 {
                pins = pins.site(Site::Attention, BF16_FORM).outputs(BF16_FORM);
            }
            let dev = Device::guess(&settings)
                .on(plat.clone())
                .with_compute(Compute::Bf16)
                .pinned(pins);
            let plan = lower(&gk, 0, &[(Context, kctx), (Rows, krows as u64)], &dev).unwrap();
            let hit = plan
                .steps
                .iter()
                .find(|s| s.rule == rule)
                .unwrap_or_else(|| panic!("expected {rule} ({want_entry})"));
            assert_eq!(&*hit.kernel.entry(), want_entry);
            let want_q: &'static dyn Load = if x_bf16 { BF16_FORM } else { F32_FORM };
            let want_y: &'static dyn Load = if y_bf16 { BF16_FORM } else { F32_FORM };
            assert!(hit.kernel.accepts(0, want_q));
            assert!(hit.kernel.emits(want_y));
            let mut store = Store::default();
            let mut runner = open(plan, &settings).unwrap();
            for chunk in 0..2u32 {
                let pos: Vec<u32> = (0..krows as u32)
                    .map(|i| chunk * krows as u32 + i)
                    .collect();
                let q_in = if x_bf16 {
                    fill_bf16(vec![krows, 24, 256], &mut rng)
                } else {
                    fill_f32(vec![krows, 24, 256], &mut rng)
                };
                let q_ref = Tensor::f32(vec![krows, 24, 256], q_in.view().to_f32().unwrap());
                let k_in = fill_f32(vec![krows, 8, 256], &mut rng);
                let v_in = fill_f32(vec![krows, 8, 256], &mut rng);
                let sl_in = Tensor::u32(vec![krows], vec![0u32; krows]);
                let po_in = Tensor::u32(vec![krows], pos);
                let si_in = sunk.then(|| fill_f32(vec![krows, 24], &mut rng));
                let mut ref_in = vec![
                    q_ref,
                    Tensor::from_bytes(k_in.shape.clone(), k_in.dtype(), k_in.bytes()),
                    Tensor::from_bytes(v_in.shape.clone(), v_in.dtype(), v_in.bytes()),
                    Tensor::from_bytes(sl_in.shape.clone(), sl_in.dtype(), sl_in.bytes()),
                    Tensor::from_bytes(po_in.shape.clone(), po_in.dtype(), po_in.bytes()),
                ];
                let mut gpu_in = vec![q_in, k_in, v_in, sl_in, po_in];
                if let Some(si) = si_in {
                    ref_in.push(Tensor::from_bytes(si.shape.clone(), si.dtype(), si.bytes()));
                    gpu_in.push(si);
                }
                let want = run_kept(&gk_ref, &[], &mut store, 0, &ref_in).unwrap();
                let views: Vec<_> = gpu_in.iter().map(Tensor::view).collect();
                let got = runner.run(&views).unwrap().remove(0);
                let got_f32 = got.view().to_f32().unwrap();
                let want_f32 = want[0].view().to_f32().unwrap();
                assert!(
                    got_f32.iter().all(|v| v.is_finite()),
                    "{want_entry} {mask:?} sunk={sunk} chunk={chunk}: non-finite"
                );
                let cos = cosine_f32(&got_f32, &want_f32);
                let diff = max_abs_diff(&got_f32, &want_f32);
                assert!(
                    cos >= min_cos && diff < max_diff,
                    "{want_entry} {mask:?} sunk={sunk} chunk={chunk}: cos={cos:.6} diff={diff:.3e}"
                );
            }
        }
    }
}

#[test]
fn cuda_sunk_bf16() {
    run_cuda_io(
        false,
        BF16_FORM,
        "flash_sunk_cuda",
        "cuda_flash_sunk_256_bf16",
        0.999,
        2e-2,
    );
}

#[test]
fn cuda_sunk_fallback() {
    run_cuda_io(
        true,
        FP8_FORM,
        "flash_sunk_cuda_fallback",
        "cuda_flash_sunk_256_fp8_bf16",
        0.995,
        8e-2,
    );
}

#[test]
fn cuda_sunk_parity() {
    run_sunk_parity(
        Backend::Cuda,
        "flash_sunk_cuda",
        0.9995,
        2e-2,
        &[(BF16_FORM, 0.9995, 2e-2), (FP8_FORM, 0.995, 8e-2)],
    );
}
