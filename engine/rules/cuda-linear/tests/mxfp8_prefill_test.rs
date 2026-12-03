//! Lowering and guard tests for prefill matmul rules.

use tessera_cuda_linear as _;
use tessera_device_linear as _;
use tessera_kernels as _;
use tessera_linear as _;

use tessera_graph::DimName::Rows;
use tessera_graph::{Act, DType, Dim, DimExpr, Graph, PathSeg, TensorType};
use tessera_lower::form::{BF16_FORM, F32_FORM, named};
use tessera_lower::{Compute, Device, Limits, Pins, Platform, Settings, Shape, explain, lower};
use tessera_trace::{EntryKind, Linear, Model, Port, Role};

fn cuda_platform(arch: &str, name: &str, dyn_smem: usize) -> Platform {
    let mut p = Platform {
        backend: "cuda".into(),
        arch: arch.into(),
        name: name.into(),
        units: 48,
        bandwidth: 273e9,
        integrated: arch.starts_with("sm_121"),
        memory: 128 << 30,
        ..Platform::host(Limits {
            lanes: 32,
            group_bytes: 48 * 1024,
            dynamic_group_bytes: dyn_smem,
            ..Limits::assumed()
        })
    };
    if let Some(row) = p.row.as_mut() {
        row.bf16_tile = Some([16, 8, 16]);
        if arch.starts_with("sm_12") {
            row.mxfp8_tile = Some([16, 8, 32]);
        }
    }
    p
}

fn gb10() -> Platform {
    cuda_platform("sm_121", "NVIDIA GB10", 99 * 1024)
}

fn mm_graph(n: u64, k: u64, with_sig: bool, with_add: bool) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 8192)]);
    let rows: DimExpr = Rows.into();
    let w = Linear::of(m.weight(
        &[PathSeg::Field("w".into())],
        TensorType::new(vec![n.into(), k.into()], DType::F32),
    ));
    if with_add {
        let [x, resid] = m.entry(
            EntryKind::Forward,
            [
                Port {
                    role: Role::Logits,
                    ty: TensorType::new(vec![rows.clone(), k.into()], DType::F32),
                },
                Port {
                    role: Role::Logits,
                    ty: TensorType::new(vec![rows, n.into()], DType::F32),
                },
            ],
        );
        let y = x.matmul(&w).add(&resid);
        return m.finish([(Role::Logits, &y)]);
    }
    let [x] = m.entry(
        EntryKind::Forward,
        [Port {
            role: Role::Logits,
            ty: TensorType::new(vec![rows, k.into()], DType::F32),
        }],
    );
    let mut y = x.matmul(&w);
    if with_sig {
        y = y.act(Act::Sigmoid);
    }
    m.finish([(Role::Logits, &y)])
}

fn qkv_graph(k: u64, nq: u64, nkv: u64) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 4096)]);
    let rows: DimExpr = Rows.into();
    let wq = Linear::of(m.weight(
        &[PathSeg::Field("wq".into())],
        TensorType::new(vec![nq.into(), k.into()], DType::F32),
    ));
    let wk = Linear::of(m.weight(
        &[PathSeg::Field("wk".into())],
        TensorType::new(vec![nkv.into(), k.into()], DType::F32),
    ));
    let wv = Linear::of(m.weight(
        &[PathSeg::Field("wv".into())],
        TensorType::new(vec![nkv.into(), k.into()], DType::F32),
    ));
    let [x] = m.entry(
        EntryKind::Forward,
        [Port {
            role: Role::Logits,
            ty: TensorType::new(vec![rows, k.into()], DType::F32),
        }],
    );
    let q = x.matmul(&wq);
    let kv_k = x.matmul(&wk);
    let kv_v = x.matmul(&wv);
    m.finish([
        (Role::Logits, &q),
        (Role::Logits, &kv_k),
        (Role::Logits, &kv_v),
    ])
}

#[test]
fn mxfp8_256x128_gb10() {
    let settings = Settings::default();
    let mx8 = named("mxfp8").expect("mxfp8 form");
    let plat = gb10();
    let shapes = [
        (2048u64, 2048u64, 8192u64),
        (1536, 2048, 8192),
        (2048, 8192, 2048),
        (1536, 8192, 2048),
        (2048, 8192, 8192),
        (1536, 8192, 8192),
    ];

    for act in [F32_FORM, BF16_FORM] {
        let pins = Pins::all(act).pin("w", mx8);
        for compute in [Compute::Exact, Compute::Bf16] {
            let dev = Device::guess(&settings)
                .on(plat.clone())
                .pinned(pins.clone())
                .with_compute(compute);
            for &(m, n, k) in &shapes {
                for with_add in [false, true] {
                    let g = mm_graph(n, k, false, with_add);
                    let plan = lower(&g, 0, &[(Rows, m)], &dev).expect("lower 256x128");
                    let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
                    assert_eq!(
                        names,
                        vec!["cuda_mm_mxfp8_prep", "cuda_mm_mxfp8_256x128"],
                        "m={m} n={n} k={k} act={} compute={compute:?} add={with_add}: {}",
                        act.name(),
                        explain(&g, 0, &[(Rows, m)], &dev).unwrap().format(10)
                    );
                }
            }
        }
    }
}

#[test]
fn mxfp8_128_sk_gb10() {
    let settings = Settings::default();
    let mx8 = named("mxfp8").expect("mxfp8 form");
    let plat = gb10();
    let cases = [
        (2048u64, 256u64, 8192u64, 3usize),
        (1536, 256, 8192, 4),
        (512, 256, 8192, 8),
    ];

    for act in [F32_FORM, BF16_FORM] {
        let pins = Pins::all(act).pin("w", mx8);
        for compute in [Compute::Exact, Compute::Bf16] {
            let dev = Device::guess(&settings)
                .on(plat.clone())
                .pinned(pins.clone())
                .with_compute(compute);
            for &(m, n, k, want_ks) in &cases {
                for with_add in [false, true] {
                    let g = mm_graph(n, k, false, with_add);
                    let plan = lower(&g, 0, &[(Rows, m)], &dev).expect("lower 128_sk");
                    let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
                    assert_eq!(
                        names,
                        vec![
                            "cuda_mm_mxfp8_prep",
                            "cuda_mm_mxfp8_128_sk",
                            "cuda_mm_mxfp8_reduce",
                        ],
                        "m={m} n={n} k={k} act={} compute={compute:?} add={with_add}: {}",
                        act.name(),
                        explain(&g, 0, &[(Rows, m)], &dev).unwrap().format(10)
                    );
                    let Shape::Grid {
                        across,
                        down,
                        threads,
                    } = plan.steps[1].kernel.shape().unwrap()
                    else {
                        panic!("expected grid shape");
                    };
                    assert_eq!(threads, 256);
                    assert_eq!(across, (n as usize / 128) * want_ks);
                    assert_eq!(down, (m as usize).div_ceil(128));
                }
            }
        }
    }
}

#[test]
fn mxfp8_qkv_shared_prep() {
    let settings = Settings::default();
    let mx8 = named("mxfp8").expect("mxfp8 form");
    let pins = Pins::all(BF16_FORM)
        .pin("wq", mx8)
        .pin("wk", mx8)
        .pin("wv", mx8);
    let dev = Device::guess(&settings)
        .on(gb10())
        .pinned(pins)
        .with_compute(Compute::Bf16);
    let g = qkv_graph(8192, 2048, 256);

    for m in [2048u64, 1536] {
        let plan = lower(&g, 0, &[(Rows, m)], &dev).expect("lower qkv");
        let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        let preps = names.iter().filter(|&&n| n == "cuda_mm_mxfp8_prep").count();
        let q256 = names
            .iter()
            .filter(|&&n| n == "cuda_mm_mxfp8_256x128")
            .count();
        let kv128 = names
            .iter()
            .filter(|&&n| n == "cuda_mm_mxfp8_128_sk")
            .count();
        let reds = names
            .iter()
            .filter(|&&n| n == "cuda_mm_mxfp8_reduce")
            .count();
        assert_eq!(
            (preps, q256, kv128, reds),
            (1, 1, 2, 2),
            "m={m} unexpected QKV plan: {names:?}"
        );
    }
}

#[test]
fn bf16_n256_gb10() {
    let settings = Settings::default();
    let plat = gb10();
    let sk_cases = [
        (2048u64, 256u64, 8192u64, 3usize),
        (1536, 256, 8192, 4),
        (512, 256, 8192, 12),
    ];

    for act in [F32_FORM, BF16_FORM] {
        let pins = Pins::all(act).pin("w", BF16_FORM);
        for compute in [Compute::Exact, Compute::Bf16] {
            let dev = Device::guess(&settings)
                .on(plat.clone())
                .pinned(pins.clone())
                .with_compute(compute);
            for &(m, n, k, want_ks) in &sk_cases {
                for &(with_sig, with_add) in &[(false, false), (true, false), (false, true)] {
                    let g = mm_graph(n, k, with_sig, with_add);
                    let plan = lower(&g, 0, &[(Rows, m)], &dev).expect("lower bf16_n256_sk");
                    let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
                    assert_eq!(
                        names,
                        vec!["cuda_mm_bf16_n256_sk", "cuda_mm_bf16_n256_reduce"],
                        "m={m} n={n} k={k} act={} compute={compute:?} sig={with_sig} add={with_add}: {}",
                        act.name(),
                        explain(&g, 0, &[(Rows, m)], &dev).unwrap().format(10)
                    );
                    let Shape::Grid {
                        across,
                        down,
                        threads,
                    } = plan.steps[0].kernel.shape().unwrap()
                    else {
                        panic!("expected grid shape");
                    };
                    assert_eq!(threads, 512);
                    assert_eq!(across, want_ks);
                    assert_eq!(down, (m as usize).div_ceil(128));
                }
            }
            // Large M (M=6144 -> 48 M-tiles) uses direct non-split kernel.
            let g_big = mm_graph(256, 8192, true, false);
            let plan_big = lower(&g_big, 0, &[(Rows, 6144)], &dev).expect("lower bf16_n256");
            let names_big: Vec<_> = plan_big.steps.iter().map(|s| s.kernel.name()).collect();
            assert_eq!(
                names_big,
                vec!["cuda_mm_bf16_n256"],
                "m=6144 act={} compute={compute:?}: {}",
                act.name(),
                explain(&g_big, 0, &[(Rows, 6144)], &dev)
                    .unwrap()
                    .format(10)
            );
        }
    }
}

#[test]
fn arch_and_smem_guards() {
    let settings = Settings::default();
    let mx8 = named("mxfp8").expect("mxfp8 form");
    let sm90 = cuda_platform("sm_90", "NVIDIA H100", 227 * 1024);
    let dev_mx_sm90 = Device::guess(&settings)
        .on(sm90.clone())
        .pinned(Pins::all(BF16_FORM).pin("w", mx8))
        .with_compute(Compute::Bf16);
    for &(m, n, k) in &[(2048u64, 2048u64, 8192u64), (2048, 256, 8192)] {
        let g = mm_graph(n, k, false, false);
        if let Ok(plan) = lower(&g, 0, &[(Rows, m)], &dev_mx_sm90) {
            for s in &plan.steps {
                assert!(
                    !s.kernel.name().starts_with("cuda_mm_mxfp8_"),
                    "sm_90 must not pick {}: {:?}",
                    s.kernel.name(),
                    plan.steps
                        .iter()
                        .map(|x| x.kernel.name())
                        .collect::<Vec<_>>()
                );
            }
        }
    }

    // BF16 narrow-N needs bf16_tile and fires on sm_90.
    let dev_bf_sm90 = Device::guess(&settings)
        .on(sm90)
        .pinned(Pins::all(BF16_FORM).pin("w", BF16_FORM))
        .with_compute(Compute::Bf16);
    let g_router = mm_graph(256, 8192, true, false);
    let plan_sm90 = lower(&g_router, 0, &[(Rows, 2048)], &dev_bf_sm90).expect("sm_90 router");
    assert_eq!(
        plan_sm90
            .steps
            .iter()
            .map(|s| s.kernel.name())
            .collect::<Vec<_>>(),
        vec!["cuda_mm_bf16_n256_sk", "cuda_mm_bf16_n256_reduce"]
    );

    // 48 KB dynamic SMEM cap excludes large-SMEM prefill rules.
    let small_smem = cuda_platform("sm_121", "NVIDIA GB10", 48 * 1024);
    let dev_small_mx = Device::guess(&settings)
        .on(small_smem.clone())
        .pinned(Pins::all(BF16_FORM).pin("w", mx8))
        .with_compute(Compute::Bf16);
    let plan_small_mx = lower(
        &mm_graph(2048, 8192, false, false),
        0,
        &[(Rows, 2048)],
        &dev_small_mx,
    )
    .expect("small smem mx");
    assert!(
        plan_small_mx
            .steps
            .iter()
            .all(|s| s.kernel.name() != "cuda_mm_mxfp8_256x128")
    );
    let dev_small_bf = Device::guess(&settings)
        .on(small_smem)
        .pinned(Pins::all(BF16_FORM).pin("w", BF16_FORM))
        .with_compute(Compute::Bf16);
    let plan_small_bf = lower(&g_router, 0, &[(Rows, 2048)], &dev_small_bf).expect("small smem bf");
    assert!(
        plan_small_bf
            .steps
            .iter()
            .all(|s| !s.kernel.name().starts_with("cuda_mm_bf16_n256"))
    );
}
