//! CPU lowering and ABI verification for `cuda_mxfp8_decode` and `cuda_mxfp8_decode_narrow`.

use tessera_cuda_linear as _;
use tessera_device_linear as _;
use tessera_kernels as _;
use tessera_linear as _;

use tessera_graph::DimName::Rows;
use tessera_graph::{DType, Dim, DimExpr, Graph, PathSeg, TensorType};
use tessera_lower::form::{BF16_FORM, F32_FORM, named};
use tessera_lower::{Device, Limits, Pins, Platform, Shape, Source, lower};
use tessera_trace::{Act, EntryKind, Linear, Model, Port, Role};

fn gb10_platform() -> Platform {
    let mut plat = Platform::host(Limits {
        group_bytes: 48 * 1024,
        dynamic_group_bytes: 99 * 1024,
        ..Limits::assumed()
    });
    plat.backend = "cuda".into();
    plat.arch = "sm_121a".into();
    plat.name = "NVIDIA GB10".into();
    plat.units = 48;
    plat.bandwidth = 273e9;
    let row = plat.row.as_mut().unwrap();
    row.bf16_tile = Some([16, 8, 16]);
    row.mxfp8_tile = Some([16, 8, 32]);
    plat
}

fn mxfp8_dev(gb10: &Platform, bf16: bool) -> Device {
    let mx8 = named("mxfp8").expect("mxfp8 form");
    let form = if bf16 { BF16_FORM } else { F32_FORM };
    let pins = Pins::default()
        .pin("w", mx8)
        .activations(form)
        .outputs(form);
    Device::default().on(gb10.clone()).pinned(pins)
}

fn linear_graph(n: u64, k: u64, bf16_in: bool, relu2: bool) -> Graph {
    let dt = if bf16_in { DType::Bf16 } else { DType::F32 };
    let m = Model::new(vec![Dim::bounded(Rows, 2048)]);
    let rows: DimExpr = Rows.into();
    let w = Linear::of(m.weight(
        &[PathSeg::Field("w".into())],
        TensorType::new(vec![n.into(), k.into()], dt),
    ));
    let [x] = m.entry(
        EntryKind::Forward,
        [Port {
            role: Role::Logits,
            ty: TensorType::new(vec![rows, k.into()], dt),
        }],
    );
    let out = x.matmul(&w);
    if relu2 {
        let r = out.act(Act::Relu);
        let sq = r.mul(&r);
        m.finish([(Role::Logits, &sq)])
    } else {
        m.finish([(Role::Logits, &out)])
    }
}

fn step_entry(step: &tessera_lower::Step) -> &'static str {
    match step.kernel.source() {
        Source::Fixed { entry, .. } => entry,
        _ => panic!("expected fixed source for {}", step.kernel.name()),
    }
}

#[test]
fn mxfp8_decode_wins_gb10() {
    let gb10 = gb10_platform();

    // Wide decode (C=1..4): Q, O, L0, and head.
    let wide_cases = [
        (1u64, 2048u64, 8192u64, "cuda_mxfp8_dec_wide_m1", 512usize),
        (1, 8192, 2048, "cuda_mxfp8_dec_wide_m1", 2048),
        (1, 8192, 8192, "cuda_mxfp8_dec_wide_m1", 2048),
        (2, 2048, 8192, "cuda_mxfp8_dec_wide_m2", 512),
        (3, 2048, 8192, "cuda_mxfp8_dec_wide_m3", 512),
        (4, 2048, 8192, "cuda_mxfp8_dec_wide_m4", 512),
        (4, 8192, 2048, "cuda_mxfp8_dec_wide_m4", 2048),
        (4, 8192, 8192, "cuda_mxfp8_dec_wide_m4", 2048),
        (4, 65536, 8192, "cuda_mxfp8_dec_wide_m4", 16384),
    ];
    for bf16 in [false, true] {
        let dev = mxfp8_dev(&gb10, bf16);
        for (rows, n, k, want_entry, want_across) in wide_cases {
            let g = linear_graph(n, k, bf16, false);
            let plan = lower(&g, 0, &[(Rows, rows)], &dev).expect("lowers");
            assert_eq!(plan.steps.len(), 1, "bf16={bf16} {rows}x{n}x{k}");
            let step = &plan.steps[0];
            assert_eq!(step.kernel.name(), "cuda_mxfp8_decode");
            assert_eq!(step_entry(step), want_entry);
            assert_eq!(
                step.kernel.shape(),
                Some(Shape::Grid {
                    across: want_across,
                    down: 1,
                    threads: 128,
                })
            );
            let launches = step.kernel.launches(step);
            assert_eq!(launches.len(), 1);
            assert_eq!(launches[0].args.len(), 7);
        }
    }

    // Narrow decode (C=2..4, n<=512, k>=2048): K/V and small N.
    let narrow_cases = [
        (2u64, 256u64, 8192u64, "cuda_mxfp8_dec_nar8_m2", 256usize),
        (3, 256, 8192, "cuda_mxfp8_dec_nar8_m3", 256),
        (4, 256, 8192, "cuda_mxfp8_dec_nar8_m4", 256),
        (4, 256, 4096, "cuda_mxfp8_dec_nar8_m4", 256),
        (4, 256, 2048, "cuda_mxfp8_dec_nar4_m4", 128),
        (4, 128, 8192, "cuda_mxfp8_dec_nar8_m4", 256),
    ];
    for bf16 in [false, true] {
        let dev = mxfp8_dev(&gb10, bf16);
        for (rows, n, k, want_entry, want_threads) in narrow_cases {
            let g = linear_graph(n, k, bf16, false);
            let plan = lower(&g, 0, &[(Rows, rows)], &dev).expect("lowers");
            assert_eq!(plan.steps.len(), 1, "bf16={bf16} {rows}x{n}x{k}");
            let step = &plan.steps[0];
            assert_eq!(step.kernel.name(), "cuda_mxfp8_decode_narrow");
            assert_eq!(step_entry(step), want_entry);
            assert_eq!(
                step.kernel.shape(),
                Some(Shape::Grid {
                    across: n as usize,
                    down: 1,
                    threads: want_threads,
                })
            );
        }
    }
}

#[test]
fn mxfp8_decode_keeps_rules() {
    let gb10 = gb10_platform();
    let dev = mxfp8_dev(&gb10, false);

    // m=1 narrow (256x8192) keeps fast_gemv_mxfp8_narrow.
    let g_nar = linear_graph(256, 8192, false, false);
    let p_nar = lower(&g_nar, 0, &[(Rows, 1)], &dev).expect("lowers");
    assert_eq!(p_nar.steps[0].kernel.name(), "fast_gemv_mxfp8_narrow");

    // m=1 ReLU^2 (8192x8192) keeps fast_gemv_mxfp8_relu2.
    let g_r2 = linear_graph(8192, 8192, false, true);
    let p_r2 = lower(&g_r2, 0, &[(Rows, 1)], &dev).expect("lowers");
    assert_eq!(p_r2.steps[0].kernel.name(), "fast_gemv_mxfp8_relu2");

    // Prefill (m=256) never selects cuda_mxfp8_decode.
    let g_pre = linear_graph(2048, 8192, false, false);
    let p_pre = lower(&g_pre, 0, &[(Rows, 256)], &dev).expect("lowers");
    assert!(
        p_pre
            .steps
            .iter()
            .all(|s| !s.kernel.name().starts_with("cuda_mxfp8_decode"))
    );

    // Explicit fast_gemv_mxfp8 knob yields back to fast_gemv_mxfp8.
    let mut dev_k1 = dev.clone();
    dev_k1.knobs.parse("fast_gemv_mxfp8:warps=8").unwrap();
    let g_q = linear_graph(2048, 8192, false, false);
    let p_k1 = lower(&g_q, 0, &[(Rows, 1)], &dev_k1).expect("lowers");
    assert_eq!(p_k1.steps[0].kernel.name(), "fast_gemv_mxfp8");

    // Explicit fast_mm_mxfp8 knob yields back from cuda_mxfp8_decode on m=4.
    let mut dev_k4 = dev;
    dev_k4.knobs.parse("fast_mm_mxfp8_sk:splits=4").unwrap();
    let p_k4 = lower(&g_q, 0, &[(Rows, 4)], &dev_k4).expect("lowers");
    assert!(
        p_k4.steps
            .iter()
            .all(|s| !s.kernel.name().starts_with("cuda_mxfp8_decode"))
    );
}
