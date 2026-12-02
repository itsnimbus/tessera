//! Selection and CUDA parity tests for `cuda_mm_mxfp8_lowrank`.

use tessera_cuda_kernels as _;
use tessera_kernels as _;
use tessera_linear as _;

use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::{Asked, Platform};
use tessera_graph::DimName::{self, Hidden, Rows};
use tessera_graph::{Act, DType, Dim, EntryKind, Graph, Op, PathSeg, Port, Role, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored, named};
use tessera_lower::{Compute, Device, Limits, Pins, Settings, Site, Source, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::{Linear, Model, Weights};

const OUT: DimName = DimName::named("Out");

#[derive(Clone, Copy)]
enum Epi {
    Plain,
    Scale(f32),
    HcDown,
    SiluPost,
    SigmoidPost,
    Tanh,
    Relu,
}

#[derive(Clone, Copy)]
enum Family {
    Prepped,
    PreppedWide,
    Direct,
    DirectWide,
}

fn cuda_plat(arch: &str, name: &str, units: usize, bw_gbs: f64) -> Platform {
    Platform::new(Asked {
        backend: "cuda",
        arch: arch.into(),
        name: name.into(),
        driver: String::new(),
        limits: Limits {
            group_bytes: 48 * 1024,
            dynamic_group_bytes: 99 * 1024,
            ..Limits::assumed()
        },
        units,
        bandwidth: bw_gbs * 1e9,
        integrated: arch.starts_with("sm_121"),
        memory: 32 << 30,
    })
}

fn lowrank_graph(k: u64, n: u64, epi: Epi, x_bf16: bool) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, 65_536),
        Dim::fixed(Hidden, k),
        Dim::fixed(OUT, n),
    ]);
    let x_port = Port {
        role: Role::Tokens,
        ty: TensorType::new([Rows, Hidden], DType::F32),
    };
    let mut path = vec![PathSeg::Field("w".into())];
    let w = Linear::declare(&m, &mut path, &[Hidden.into(), OUT.into()]);
    let [x] = m.entry(EntryKind::Step, [x_port]);
    let mm = x.matmul(&w);
    let out = match epi {
        Epi::Plain => mm,
        Epi::Scale(s) => mm.scale(s),
        Epi::HcDown => mm.scale(0.25).act(Act::Silu),
        Epi::SiluPost => mm.scale(0.5).act(Act::Silu).scale(1.5),
        Epi::SigmoidPost => mm.scale(0.25).act(Act::Sigmoid).scale(2.0),
        Epi::Tanh => mm.act(Act::Tanh),
        Epi::Relu => mm.scale(0.5).act(Act::Relu).scale(0.75),
    };
    let mut g = m.finish([(Role::Logits, &out)]);
    if x_bf16 {
        g.entries[0].inputs[0].ty.dtype = DType::Bf16;
        for node in &mut g.nodes {
            if matches!(node.op, Op::Input { port: 0, .. }) {
                node.ty.dtype = DType::Bf16;
            }
        }
    }
    g
}

fn live_cuda() -> Option<(Settings, Device)> {
    if picked() != Some(Backend::Cuda) {
        return None;
    }
    let settings = runs()
        .into_iter()
        .find(|s| s.gpu() == Some(Backend::Cuda))?;
    let probe = lower(
        &lowrank_graph(256, 16, Epi::Plain, false),
        0,
        &[(Rows, 64)],
        &Device::guess(&settings),
    )
    .unwrap();
    let platform = open(probe, &settings).unwrap().platform();
    platform.mxfp8_tile()?;
    let dev = Device::guess(&settings)
        .on(platform)
        .with_compute(Compute::Bf16);
    Some((settings, dev))
}

fn entries_of(plan: &tessera_lower::Plan) -> Vec<String> {
    plan.steps
        .iter()
        .map(|s| match s.kernel.source() {
            Source::Fixed { entry, .. } => entry.to_string(),
            _ => s.kernel.name().to_string(),
        })
        .collect()
}

fn dev_on(plat: Platform, pins: Pins) -> Device {
    Device::default()
        .on(plat)
        .with_compute(Compute::Bf16)
        .pinned(pins)
}

fn pack_inputs(
    rng: &mut Noise,
    mxfp8: &dyn Stored,
    m: usize,
    n: usize,
    k: usize,
    scale: f32,
    x_bf16: bool,
) -> (Vec<f32>, Vec<f32>, Tensor, Tensor) {
    let x_q = mxfp8.roundtrip(&(0..m * k).map(|_| rng.draw() * scale).collect::<Vec<_>>());
    let w_q = mxfp8.roundtrip(&(0..n * k).map(|_| rng.draw() * scale).collect::<Vec<_>>());
    let x_ref = if x_bf16 {
        BF16_FORM.roundtrip(&x_q)
    } else {
        x_q.clone()
    };
    let x_gpu = if x_bf16 {
        Tensor::from_bytes(vec![m, k], DType::Bf16, &BF16_FORM.pack(&x_q))
    } else {
        Tensor::f32(vec![m, k], x_q)
    };
    let w_t = Tensor::f32(vec![n, k], w_q.clone());
    (x_ref, w_q, x_gpu, w_t)
}

#[test]
fn lowrank_selection() {
    let mxfp8 = named("mxfp8").expect("mxfp8 form");
    let gb10 = cuda_plat("sm_121", "GB10", 48, 273.0);
    let rtx5090 = cuda_plat("sm_120", "RTX 5090", 170, 1792.0);
    let g_f32 = lowrank_graph(10240, 320, Epi::HcDown, false);
    let g_bf16 = lowrank_graph(10240, 320, Epi::HcDown, true);
    let pins_bf16 = Pins::all(mxfp8)
        .site(Site::Matmul, BF16_FORM)
        .outputs(BF16_FORM);

    // GB10 F32 picks single-pass direct without Prep.
    let dev_gb10 = dev_on(gb10.clone(), Pins::all(mxfp8));
    assert_eq!(
        entries_of(&lower(&g_f32, 0, &[(Rows, 2048)], &dev_gb10).unwrap()),
        vec!["cuda_mm_mxfp8_lr_dir_f32_f32"]
    );

    // GB10 BF16 picks single-pass direct (ks=1).
    let dev_gb10_bf16 = dev_on(gb10, pins_bf16.clone());
    assert_eq!(
        entries_of(&lower(&g_bf16, 0, &[(Rows, 2048)], &dev_gb10_bf16).unwrap()),
        vec!["cuda_mm_mxfp8_lr_dir_bf16_bf16"]
    );

    // RTX 5090 F32 picks split-K direct without Prep.
    let dev_5090 = dev_on(rtx5090.clone(), Pins::all(mxfp8));
    assert_eq!(
        entries_of(&lower(&g_f32, 0, &[(Rows, 2048)], &dev_5090).unwrap()),
        vec!["cuda_mm_mxfp8_lr_dir_f32_sk", "cuda_mm_mxfp8_lr_reduce_f32"]
    );

    // RTX 5090 BF16 picks prepped 128x64 split-K.
    let dev_5090_bf16 = dev_on(rtx5090, pins_bf16);
    assert_eq!(
        entries_of(&lower(&g_bf16, 0, &[(Rows, 2048)], &dev_5090_bf16).unwrap()),
        vec![
            "cuda_mm_mxfp8_lr_prep_bf16",
            "cuda_mm_mxfp8_lr_128x64_sk",
            "cuda_mm_mxfp8_lr_reduce_bf16",
        ]
    );

    // N=384 uses prepped 128x64 (ks=1, 96 CTAs).
    let g_384 = lowrank_graph(10240, 384, Epi::HcDown, true);
    assert_eq!(
        entries_of(&lower(&g_384, 0, &[(Rows, 2048)], &dev_5090_bf16).unwrap()),
        vec!["cuda_mm_mxfp8_lr_prep_bf16", "cuda_mm_mxfp8_lr_128x64_bf16"]
    );

    // GB10 N=384 uses prepped 128x64 when favored.
    let g_384_f32 = lowrank_graph(10240, 384, Epi::HcDown, false);
    assert_eq!(
        entries_of(
            &lower(
                &g_384_f32,
                0,
                &[(Rows, 2048)],
                &dev_gb10.favoring("cuda_mm_mxfp8_lowrank")
            )
            .unwrap()
        ),
        vec!["cuda_mm_mxfp8_lr_prep_f32", "cuda_mm_mxfp8_lr_128x64_f32"]
    );
}

#[test]
fn lowrank_shared_prep() {
    let mxfp8 = named("mxfp8").expect("mxfp8 form");
    let rtx5090 = cuda_plat("sm_120", "RTX 5090", 170, 1792.0);
    let m = Model::new(vec![
        Dim::bounded(Rows, 4096),
        Dim::fixed(Hidden, 2560),
        Dim::fixed(OUT, 320),
    ]);
    let x_port = Port {
        role: Role::Tokens,
        ty: TensorType::new([Rows, Hidden], DType::F32),
    };
    let mut p1 = vec![PathSeg::Field("w1".into())];
    let mut p2 = vec![PathSeg::Field("w2".into())];
    let w1 = Linear::declare(&m, &mut p1, &[Hidden.into(), OUT.into()]);
    let w2 = Linear::declare(&m, &mut p2, &[Hidden.into(), OUT.into()]);
    let [x] = m.entry(EntryKind::Step, [x_port]);
    let y1 = x.matmul(&w1).scale(0.25).act(Act::Silu);
    let y2 = x.matmul(&w2).scale(0.25).act(Act::Sigmoid);
    let mut g = m.finish([(Role::Logits, &y1), (Role::Logits, &y2)]);
    g.entries[0].inputs[0].ty.dtype = DType::Bf16;
    for node in &mut g.nodes {
        if matches!(node.op, Op::Input { port: 0, .. }) {
            node.ty.dtype = DType::Bf16;
        }
    }

    let pins = Pins::all(mxfp8)
        .site(Site::Matmul, BF16_FORM)
        .outputs(BF16_FORM);
    let plan = lower(&g, 0, &[(Rows, 2048)], &dev_on(rtx5090, pins)).unwrap();
    let entries = entries_of(&plan);
    assert_eq!(
        entries
            .iter()
            .filter(|e| e.as_str() == "cuda_mm_mxfp8_lr_prep_bf16")
            .count(),
        1,
        "expected shared prep reuse, got {entries:?}"
    );
    assert_eq!(
        entries
            .iter()
            .filter(|e| e.starts_with("cuda_mm_mxfp8_lr_128x64"))
            .count(),
        2,
        "expected two lowrank matmuls, got {entries:?}"
    );
}

#[test]
fn lowrank_rejects() {
    let mxfp8 = named("mxfp8").expect("mxfp8 form");
    let gb10 = cuda_plat("sm_121", "GB10", 48, 273.0);
    let hopper = cuda_plat("sm_90", "H100", 132, 3350.0);
    let g = lowrank_graph(10240, 320, Epi::HcDown, false);
    let has_lr = |plan: &tessera_lower::Plan| {
        plan.steps
            .iter()
            .any(|s| s.kernel.name().starts_with("cuda_mm_mxfp8_lowrank"))
    };

    // Compute::Exact must NEVER quantize X to E4M3.
    let exact_dev = Device::default()
        .on(gb10.clone())
        .pinned(Pins::all(mxfp8))
        .with_compute(Compute::Exact);
    assert!(!has_lr(&lower(&g, 0, &[(Rows, 2048)], &exact_dev).unwrap()));

    // Non-Blackwell (no mxfp8_tile) must NEVER fire.
    let hopper_dev = dev_on(hopper, Pins::all(mxfp8));
    assert!(!has_lr(
        &lower(&g, 0, &[(Rows, 2048)], &hopper_dev).unwrap()
    ));

    // Rows < 64 and Rows > MAX_M (65535) stay rejected.
    let gb10_dev = dev_on(gb10.clone(), Pins::all(mxfp8));
    for rows in [1, 4, 8, 16, 32, 63, 65_536] {
        assert!(
            !has_lr(&lower(&g, 0, &[(Rows, rows)], &gb10_dev).unwrap()),
            "should not fire for rows={rows}"
        );
    }

    // Invalid N, K, and BF16 weights stay rejected.
    for (k, n) in [(1024, 528), (1024, 24), (384, 320)] {
        let g_bad = lowrank_graph(k, n, Epi::HcDown, false);
        assert!(
            !has_lr(&lower(&g_bad, 0, &[(Rows, 128)], &gb10_dev).unwrap()),
            "should reject k={k} n={n}"
        );
    }
    assert!(!has_lr(
        &lower(&g, 0, &[(Rows, 2048)], &dev_on(gb10, Pins::all(BF16_FORM))).unwrap()
    ));

    // Direct rejects N > 320 and BF16 split-K.
    let g_336 = lowrank_graph(1024, 336, Epi::HcDown, false);
    let e_336 = entries_of(
        &lower(
            &g_336,
            0,
            &[(Rows, 256)],
            &gb10_dev.clone().favoring("cuda_mm_mxfp8_lowrank_direct"),
        )
        .unwrap(),
    );
    assert!(!e_336.iter().any(|e| e.starts_with("cuda_mm_mxfp8_lr_dir")));

    let g_bf16 = lowrank_graph(10240, 320, Epi::HcDown, true);
    let e_bf16 = entries_of(
        &lower(
            &g_bf16,
            0,
            &[(Rows, 128)],
            &gb10_dev
                .clone()
                .favoring("cuda_mm_mxfp8_lowrank_direct_wide"),
        )
        .unwrap(),
    );
    assert!(
        !e_bf16
            .iter()
            .any(|e| e == "cuda_mm_mxfp8_lr_dir_f32_sk" || e == "cuda_mm_mxfp8_lr_dir_bf16_sk")
    );

    // Escaping matmul keeps a separate epilogue.
    let m = Model::new(vec![
        Dim::bounded(Rows, 4096),
        Dim::fixed(Hidden, 1024),
        Dim::fixed(OUT, 320),
    ]);
    let x_port = Port {
        role: Role::Tokens,
        ty: TensorType::new([Rows, Hidden], DType::F32),
    };
    let mut path = vec![PathSeg::Field("w".into())];
    let w = Linear::declare(&m, &mut path, &[Hidden.into(), OUT.into()]);
    let [x] = m.entry(EntryKind::Step, [x_port]);
    let mm = x.matmul(&w);
    let y = mm.scale(0.25).act(Act::Silu);
    let g_esc = m.finish([(Role::Logits, &mm), (Role::Logits, &y)]);
    let plan_esc = lower(&g_esc, 0, &[(Rows, 256)], &gb10_dev).unwrap();
    assert!(plan_esc.steps.iter().any(|s| s.kernel.name() == "map"));
}

#[test]
fn lowrank_boundaries() {
    let mxfp8 = named("mxfp8").expect("mxfp8 form");
    let dev = dev_on(cuda_plat("sm_121", "GB10", 48, 273.0), Pins::all(mxfp8));

    // Prepped 128x64 min, odd k/256, max, and split-K.
    for (m, n, k, expect_sk) in [
        (64, 16, 256, false),
        (65, 48, 768, false),
        (65_535, 512, 256, false),
        (128, 64, 2048, true),
    ] {
        let g = lowrank_graph(k, n, Epi::HcDown, false);
        let entries = entries_of(
            &lower(
                &g,
                0,
                &[(Rows, m)],
                &dev.clone().favoring("cuda_mm_mxfp8_lowrank"),
            )
            .unwrap(),
        );
        let want_mm = if expect_sk {
            "cuda_mm_mxfp8_lr_128x64_sk"
        } else {
            "cuda_mm_mxfp8_lr_128x64_f32"
        };
        assert!(entries.iter().any(|e| e == "cuda_mm_mxfp8_lr_prep_f32"));
        assert!(
            entries.iter().any(|e| e == want_mm),
            "{m}x{n}x{k}: {entries:?}"
        );
    }

    // Direct 32xN min, N-stage boundaries, and max M.
    for (m, n, k, x_bf16, want) in [
        (
            64,
            16,
            256,
            false,
            vec!["cuda_mm_mxfp8_lr_dir_f32_sk", "cuda_mm_mxfp8_lr_reduce_f32"],
        ),
        (64, 16, 256, true, vec!["cuda_mm_mxfp8_lr_dir_bf16_f32"]),
        (65, 144, 768, true, vec!["cuda_mm_mxfp8_lr_dir_bf16_f32"]),
        (
            128,
            272,
            1024,
            false,
            vec!["cuda_mm_mxfp8_lr_dir_f32_sk", "cuda_mm_mxfp8_lr_reduce_f32"],
        ),
        (
            65_535,
            320,
            256,
            false,
            vec!["cuda_mm_mxfp8_lr_dir_f32_f32"],
        ),
    ] {
        let g = lowrank_graph(k, n, Epi::HcDown, x_bf16);
        let entries = entries_of(
            &lower(
                &g,
                0,
                &[(Rows, m)],
                &dev.clone().favoring("cuda_mm_mxfp8_lowrank_direct"),
            )
            .unwrap(),
        );
        assert_eq!(entries, want, "{m}x{n}x{k}");
    }
}

#[test]
fn lowrank_cuda_parity() {
    let Some((settings, base_dev)) = live_cuda() else {
        return;
    };
    let mxfp8 = named("mxfp8").expect("mxfp8 form");
    let mut rng = Noise(0xC0DE_5090_u64);

    // Prepped 128x64 and Direct 32xN parity matrix.
    let cases: &[(u64, u64, u64, Epi, bool, bool, Family)] = &[
        (64, 16, 256, Epi::Plain, false, false, Family::Prepped),
        (65, 48, 768, Epi::HcDown, false, false, Family::Prepped),
        (130, 80, 512, Epi::SiluPost, true, false, Family::Prepped),
        (
            193,
            112,
            1024,
            Epi::SigmoidPost,
            false,
            true,
            Family::Prepped,
        ),
        (128, 64, 2048, Epi::Tanh, true, true, Family::PreppedWide),
        (256, 384, 2560, Epi::Relu, false, false, Family::PreppedWide),
        (192, 512, 1024, Epi::HcDown, true, true, Family::Prepped),
        (
            2048,
            320,
            10240,
            Epi::HcDown,
            true,
            true,
            Family::PreppedWide,
        ),
        (2048, 320, 10240, Epi::HcDown, false, false, Family::Prepped),
        (64, 16, 256, Epi::Plain, true, false, Family::Direct),
        (64, 256, 512, Epi::Plain, false, false, Family::Direct),
        (65, 48, 768, Epi::HcDown, true, true, Family::Direct),
        (
            130,
            144,
            1024,
            Epi::SiluPost,
            false,
            false,
            Family::DirectWide,
        ),
        (
            193,
            256,
            1024,
            Epi::SigmoidPost,
            true,
            false,
            Family::Direct,
        ),
        (129, 272, 768, Epi::Tanh, false, true, Family::DirectWide),
        (1600, 320, 512, Epi::Relu, false, false, Family::Direct),
        (1600, 320, 512, Epi::HcDown, false, true, Family::Direct),
        (
            2048,
            320,
            10240,
            Epi::HcDown,
            false,
            false,
            Family::DirectWide,
        ),
        (2048, 320, 10240, Epi::HcDown, true, true, Family::Direct),
    ];

    for &(m, n, k, epi, x_bf16, y_bf16, family) in cases {
        let g = lowrank_graph(k, n, epi, x_bf16);
        let g_ref = lowrank_graph(k, n, epi, false);
        let pins = if y_bf16 {
            Pins::all(mxfp8).outputs(BF16_FORM)
        } else {
            Pins::all(mxfp8)
        };
        let rule = match family {
            Family::Prepped => "cuda_mm_mxfp8_lowrank",
            Family::PreppedWide => "cuda_mm_mxfp8_lowrank_wide",
            Family::Direct => "cuda_mm_mxfp8_lowrank_direct",
            Family::DirectWide => "cuda_mm_mxfp8_lowrank_direct_wide",
        };
        let plan = lower(
            &g,
            0,
            &[(Rows, m)],
            &base_dev.clone().pinned(pins).favoring(rule),
        )
        .unwrap();
        let entries = entries_of(&plan);
        match family {
            Family::Prepped | Family::PreppedWide => {
                assert!(
                    entries
                        .iter()
                        .any(|e| e.starts_with("cuda_mm_mxfp8_lr_prep"))
                );
                if matches!(family, Family::PreppedWide) && k.is_multiple_of(512) {
                    assert!(entries.iter().any(|e| e == "cuda_mm_mxfp8_lr_128x64_sk"));
                }
            }
            Family::Direct | Family::DirectWide => {
                assert!(
                    entries
                        .iter()
                        .any(|e| e.starts_with("cuda_mm_mxfp8_lr_dir"))
                );
                if matches!(family, Family::DirectWide) {
                    assert!(entries.iter().any(|e| e == "cuda_mm_mxfp8_lr_dir_f32_sk"));
                }
            }
        }

        // Quantized inputs verify exact packing, swizzle, and split-K.
        let (x_ref, _, x_gpu, w_t) = pack_inputs(
            &mut rng, mxfp8, m as usize, n as usize, k as usize, 0.5, x_bf16,
        );
        let ref_x = Tensor::f32(vec![m as usize, k as usize], x_ref);
        let want = run(&g_ref, std::slice::from_ref(&w_t), 0, &[ref_x]).unwrap();
        let want_v = if y_bf16 {
            BF16_FORM.roundtrip(want[0].floats().unwrap())
        } else {
            want[0].floats().unwrap().to_vec()
        };

        let mut runner = open(plan, &settings).unwrap();
        runner.load(0, w_t.view()).unwrap();
        let got = runner.run(&[x_gpu.view()]).unwrap().remove(0);
        let got_v = got.floats().unwrap();
        let diff = max_abs_diff(got_v, &want_v);
        let cos = cosine_f32(got_v, &want_v);
        let tol = if y_bf16 || x_bf16 { 0.05 } else { 5e-3 };
        assert!(
            cos >= 0.9999 && diff <= tol,
            "parity failed {m}x{n}x{k} {rule} {entries:?}: cos={cos} diff={diff}"
        );
    }
}

#[test]
fn lowrank_cuda_rounding() {
    let Some((settings, base_dev)) = live_cuda() else {
        return;
    };
    let mxfp8 = named("mxfp8").expect("mxfp8 form");
    let mut rng = Noise(0xBEEF_120A_u64);

    // Large-magnitude FP32 accumulation stays finite after scaling down.
    for (rule, m, n, k) in [
        ("cuda_mm_mxfp8_lowrank_wide", 128u64, 64u64, 1024u64),
        ("cuda_mm_mxfp8_lowrank_direct", 1600u64, 320u64, 512u64),
    ] {
        let g = lowrank_graph(k, n, Epi::Scale(1e-4), false);
        let plan = lower(
            &g,
            0,
            &[(Rows, m)],
            &base_dev.clone().pinned(Pins::all(mxfp8)).favoring(rule),
        )
        .unwrap();
        let (_, _, x_t, w_t) = pack_inputs(
            &mut rng, mxfp8, m as usize, n as usize, k as usize, 64.0, false,
        );
        let want = run(
            &g,
            std::slice::from_ref(&w_t),
            0,
            std::slice::from_ref(&x_t),
        )
        .unwrap();
        let mut runner = open(plan, &settings).unwrap();
        runner.load(0, w_t.view()).unwrap();
        let got = runner.run(&[x_t.view()]).unwrap().remove(0);
        let got_v = got.floats().unwrap();
        assert!(got_v.iter().all(|v| v.is_finite()), "{rule} non-finite!");
        assert!(cosine_f32(got_v, want[0].floats().unwrap()) >= 0.9999);
    }

    // Pinned BF16 intermediate rounding across prepped, direct, and reduce.
    let rbf16 = |v: f32| BF16_FORM.roundtrip(&[v])[0];
    for (rule, m, n, k, x_bf16, want_entries) in [
        (
            "cuda_mm_mxfp8_lowrank",
            128u64,
            64u64,
            512u64,
            false,
            vec!["cuda_mm_mxfp8_lr_prep_f32", "cuda_mm_mxfp8_lr_128x64_f32"],
        ),
        (
            "cuda_mm_mxfp8_lowrank_direct",
            128u64,
            272u64,
            512u64,
            true,
            vec!["cuda_mm_mxfp8_lr_dir_bf16_f32"],
        ),
        (
            "cuda_mm_mxfp8_lowrank_direct",
            128u64,
            272u64,
            512u64,
            false,
            vec!["cuda_mm_mxfp8_lr_dir_f32_sk", "cuda_mm_mxfp8_lr_reduce_f32"],
        ),
    ] {
        let g = lowrank_graph(k, n, Epi::SiluPost, x_bf16);
        let pins = Pins::all(mxfp8).activations(BF16_FORM).outputs(F32_FORM);
        let plan = lower(
            &g,
            0,
            &[(Rows, m)],
            &base_dev.clone().pinned(pins).favoring(rule),
        )
        .unwrap();
        assert_eq!(entries_of(&plan), want_entries);

        let (x_ref, w_q, x_gpu, w_t) = pack_inputs(
            &mut rng, mxfp8, m as usize, n as usize, k as usize, 0.5, x_bf16,
        );
        let mut want = vec![0.0f32; (m * n) as usize];
        for r in 0..m as usize {
            for c in 0..n as usize {
                let mut acc = 0.0f32;
                for kk in 0..k as usize {
                    acc += x_ref[r * k as usize + kk] * w_q[c * k as usize + kk];
                }
                let s = rbf16(rbf16(acc) * 0.5);
                want[r * n as usize + c] = rbf16(s / (1.0 + (-s).exp())) * 1.5;
            }
        }
        let mut runner = open(plan, &settings).unwrap();
        runner.load(0, w_t.view()).unwrap();
        let got = runner.run(&[x_gpu.view()]).unwrap().remove(0);
        let diff = max_abs_diff(got.floats().unwrap(), &want);
        assert!(
            diff <= if x_bf16 { 0.05 } else { 2e-3 },
            "{rule} diff={diff}"
        );
    }
}
