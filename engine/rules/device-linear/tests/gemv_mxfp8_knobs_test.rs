//! Lowering and CUDA parity tests for fast_gemv_mxfp8 tunable decode knobs.

use tessera_device_linear as _;
use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::DimName::Rows;
use tessera_graph::{DType, Dim, Graph, Op};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{BF16_FORM, named};
use tessera_lower::{Device, Limits, Pins, Platform, Shape, Source, Weight, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::linear;
use tessera_testkit::{Noise, cosine_f32};

fn mxfp8_dev(platform: Platform) -> Device {
    let mxfp8 = named("mxfp8").expect("mxfp8 form registered");
    Device::default()
        .on(platform)
        .pinned(Pins::default().pin("w", mxfp8))
}

fn bf16_io_graph(k: u64, n: u64) -> Graph {
    let mut g = linear(&[Dim::bounded(Rows, 64)], k, n);
    g.entries[0].inputs[0].ty.dtype = DType::Bf16;
    for node in &mut g.nodes {
        if matches!(node.op, Op::Input { port: 0, .. }) {
            node.ty.dtype = DType::Bf16;
        }
    }
    g
}

fn cuda_platform() -> Platform {
    let limits = Limits {
        group_bytes: 48 * 1024,
        dynamic_group_bytes: 99 * 1024,
        ..Limits::assumed()
    };
    Platform {
        backend: "cuda".into(),
        arch: "sm_121a".into(),
        name: "NVIDIA GB10".into(),
        units: 48,
        bandwidth: 273e9,
        ..Platform::host(limits)
    }
}

#[test]
fn fast_gemv_mxfp8_knobs_lower_and_emit_defines() {
    let mut dev = mxfp8_dev(cuda_platform());
    // Default (unset): 8 warps = 256 threads, no custom GEMV_MXFP8_* defines.
    let g_wide = linear(&[Dim::bounded(Rows, 64)], 2304, 3072);
    let plan_def = lower(&g_wide, 0, &[(Rows, 1)], &dev).unwrap();
    let step = &plan_def.steps[0];
    assert_eq!(step.kernel.name(), "fast_gemv_mxfp8");
    assert_eq!(
        step.kernel.shape(),
        Some(Shape::Grid {
            across: 3072 / 8,
            down: 1,
            threads: 256,
        })
    );
    let preamble = |step: &tessera_lower::Step| -> String {
        let Source::Fixed { text, .. } = step.kernel.source() else {
            panic!("expected fixed source");
        };
        text.0
            .iter()
            .find(|src| src.contains("TESSERA_CUDA"))
            .unwrap()
            .split("#line 1 ")
            .next()
            .unwrap_or("")
            .to_string()
    };
    let p_def = preamble(step);
    assert!(!p_def.contains("GEMV_MXFP8_WARPS"), "got: {p_def}");
    assert!(!p_def.contains("GEMV_MXFP8_PREFETCH"), "got: {p_def}");
    assert!(!p_def.contains("GEMV_MXFP8_LOAD"), "got: {p_def}");
    assert!(!p_def.contains("GEMV_MXFP8_UNROLL"), "got: {p_def}");

    // Custom knobs including narrow_max_n / narrow_warps split.
    for spec in [
        "fast_gemv_mxfp8:warps=4",
        "fast_gemv_mxfp8:narrow_max_n=1024",
        "fast_gemv_mxfp8:narrow_warps=2",
        "fast_gemv_mxfp8:prefetch=0",
        "fast_gemv_mxfp8:load_hint=1",
        "fast_gemv_mxfp8:unroll=4",
        "fast_gemv_mxfp8:min_blocks=4",
    ] {
        dev.knobs.parse(spec).unwrap();
    }

    // Wide N=3072 > narrow_max_n=1024 -> uses warps=4 (128 threads, 768 blocks).
    let plan_wide = lower(&g_wide, 0, &[(Rows, 1)], &dev).unwrap();
    let sw = &plan_wide.steps[0];
    assert_eq!(sw.kernel.name(), "fast_gemv_mxfp8");
    assert_eq!(
        sw.kernel.shape(),
        Some(Shape::Grid {
            across: 3072 / 4,
            down: 1,
            threads: 128,
        })
    );
    let pw = preamble(sw);
    assert!(pw.contains("#define GEMV_MXFP8_WARPS 4"), "got: {pw}");
    assert!(pw.contains("#define GEMV_MXFP8_PREFETCH 0"), "got: {pw}");
    assert!(pw.contains("#define GEMV_MXFP8_LOAD 1"), "got: {pw}");
    assert!(pw.contains("#define GEMV_MXFP8_UNROLL 4"), "got: {pw}");
    assert!(pw.contains("#define GEMV_MXFP8_BLK 4"), "got: {pw}");

    // Narrow N=384 <= narrow_max_n=1024 -> uses narrow_warps=2 (64 threads, 192 blocks).
    let g_narrow = linear(&[Dim::bounded(Rows, 64)], 2304, 384);
    let plan_narrow = lower(&g_narrow, 0, &[(Rows, 1)], &dev).unwrap();
    let sn = &plan_narrow.steps[0];
    assert_eq!(sn.kernel.name(), "fast_gemv_mxfp8");
    assert_eq!(
        sn.kernel.shape(),
        Some(Shape::Grid {
            across: 384 / 2,
            down: 1,
            threads: 64,
        })
    );
    assert!(preamble(sn).contains("#define GEMV_MXFP8_WARPS 2"));
}

#[test]
fn fast_gemv_mxfp8_knobs_gpu_parity() {
    let Some(settings) = (picked() == Some(Backend::Cuda))
        .then(|| runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)))
        .flatten()
    else {
        return;
    };
    let probe = lower(
        &linear(&[Dim::bounded(Rows, 64)], 64, 64),
        0,
        &[(Rows, 1)],
        &Device::guess(&settings),
    )
    .unwrap();
    let plat = open(probe, &settings).unwrap().platform();
    let mxfp8 = named("mxfp8").expect("mxfp8 form registered");
    let mut rng = Noise(0x5EED_F808);

    // Exercise warps={1, 2, 4, 8, 16}, prefetch={0, 1}, load_hint={0, 1, 2}, unroll={1, 2, 4, 8}
    // across all K tail combinations (256, 512, 768, 1024, 2304) and both f32/bf16 inputs.
    let cases = [
        (
            2304u64,
            384u64,
            false,
            &[
                "fast_gemv_mxfp8:warps=1",
                "fast_gemv_mxfp8:prefetch=0",
                "fast_gemv_mxfp8:load_hint=1",
                "fast_gemv_mxfp8:unroll=2",
            ][..],
        ),
        (
            2304,
            384,
            true,
            &[
                "fast_gemv_mxfp8:warps=2",
                "fast_gemv_mxfp8:prefetch=0",
                "fast_gemv_mxfp8:load_hint=2",
                "fast_gemv_mxfp8:unroll=4",
            ][..],
        ),
        (
            2304,
            1024,
            true,
            &[
                "fast_gemv_mxfp8:warps=4",
                "fast_gemv_mxfp8:prefetch=0",
                "fast_gemv_mxfp8:load_hint=1",
                "fast_gemv_mxfp8:unroll=1",
            ][..],
        ),
        (
            3072,
            1024,
            false,
            &[
                "fast_gemv_mxfp8:warps=8",
                "fast_gemv_mxfp8:prefetch=1",
                "fast_gemv_mxfp8:load_hint=2",
                "fast_gemv_mxfp8:unroll=8",
            ][..],
        ),
        (
            1792,
            512,
            true,
            &[
                "fast_gemv_mxfp8:warps=16",
                "fast_gemv_mxfp8:prefetch=0",
                "fast_gemv_mxfp8:load_hint=0",
                "fast_gemv_mxfp8:unroll=4",
            ][..],
        ),
        (
            768,
            256,
            false,
            &[
                "fast_gemv_mxfp8:warps=1",
                "fast_gemv_mxfp8:prefetch=1",
                "fast_gemv_mxfp8:load_hint=1",
                "fast_gemv_mxfp8:unroll=8",
            ][..],
        ),
        (
            256,
            128,
            true,
            &[
                "fast_gemv_mxfp8:warps=4",
                "fast_gemv_mxfp8:prefetch=0",
                "fast_gemv_mxfp8:load_hint=2",
                "fast_gemv_mxfp8:unroll=2",
            ][..],
        ),
    ];

    for (k, n, x_bf16, specs) in cases {
        let mut dev = mxfp8_dev(plat.clone()).favoring("fast_gemv");
        for s in specs {
            dev.knobs.parse(s).unwrap();
        }
        let g = if x_bf16 {
            bf16_io_graph(k, n)
        } else {
            linear(&[Dim::bounded(Rows, 64)], k, n)
        };
        let plan = lower(&g, 0, &[(Rows, 1)], &dev).unwrap();
        assert_eq!(plan.steps[0].kernel.name(), "fast_gemv_mxfp8");

        let w_f32: Vec<f32> = (0..(n * k) as usize).map(|_| rng.draw() * 0.25).collect();
        let w_raw = mxfp8.pack(&w_f32);
        let w_dec = mxfp8.unpack_all(&w_raw);
        let x_f32: Vec<f32> = (0..k as usize).map(|_| rng.draw() * 0.5).collect();
        let x_in = if x_bf16 {
            Tensor::from_bytes(vec![1, k as usize], DType::Bf16, &BF16_FORM.pack(&x_f32))
        } else {
            Tensor::f32(vec![1, k as usize], x_f32.clone())
        };
        let ref_x = if x_bf16 {
            Tensor::f32(
                vec![1, k as usize],
                BF16_FORM.unpack_all(&BF16_FORM.pack(&x_f32)),
            )
        } else {
            Tensor::f32(vec![1, k as usize], x_f32)
        };
        let ref_w = vec![Tensor::f32(vec![n as usize, k as usize], w_dec)];
        let want = run(
            &linear(&[Dim::bounded(Rows, 64)], k, n),
            &ref_w,
            0,
            &[ref_x],
        )
        .unwrap();

        let mut exe = open(plan, &settings).unwrap();
        exe.load_weight(0, &Weight::Packed(mxfp8, w_raw)).unwrap();
        let got = exe.run(&[x_in.view()]).unwrap();
        let cos = cosine_f32(got[0].floats().unwrap(), want[0].floats().unwrap());
        assert!(
            cos > 0.9999,
            "k={k} n={n} x_bf16={x_bf16} specs={specs:?}: cos={cos}"
        );
    }
}
