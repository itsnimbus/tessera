//! Selection and GPU parity tests for `rocm_gate` and `cuda_gate`.

mod common;

use tessera_cuda_kernels as _;
use tessera_rocm_kernels as _;

use common::tuned;
use tessera_device::module_text;
use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::{Asked, Platform};
use tessera_graph::DimName::{self, Hidden, Rows};
use tessera_graph::{Act, DType, Dim, EntryKind, Graph, PathSeg, Port, Role, TensorType};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::module::module;
use tessera_lower::{Compute, Device, Limits, Pins, Settings, Shape, Source, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{Linear, Model, Norm, Weights};

const SLOTS: DimName = DimName::named("Slots");

/// Knobs to run, with the threads of a group.
const TUNES: [(&[&str], usize); 3] = [
    (&[], 256),
    (&["gate:warps=16", "gate:regs=3"], 512),
    (&["gate:warps=3", "gate:regs=1"], 96),
];

fn rms_concat_graph(width: u64, slots: u64, q: u64) -> Graph {
    let mut dims = vec![Dim::bounded(Rows, 64), Dim::fixed(Hidden, width)];
    if slots > 0 {
        dims.push(Dim::fixed(SLOTS, slots));
    }
    let m = Model::new(dims);
    let plain_p = Port {
        role: Role::Tokens,
        ty: TensorType::new([Rows, Hidden], DType::F32),
    };
    let out = if slots > 0 {
        let sl_p = Port {
            role: Role::Tokens,
            ty: TensorType::new([Rows, SLOTS, Hidden], DType::F32),
        };
        let [h, msgs] = m.entry(EntryKind::Step, [plain_p, sl_p]);
        let msg = msgs.slice(1, q, 1u64).reshape([Rows, Hidden]);
        h.rms(1e-6).concat(&msg.rms(1e-6))
    } else {
        let [h, msg] = m.entry(EntryKind::Step, [plain_p.clone(), plain_p]);
        h.rms(1e-6).concat(&msg.rms(1e-6))
    };
    m.finish([(Role::Logits, &out)])
}

fn gate_graph(width: u64, mode: u8, with_norm: bool) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 2048), Dim::fixed(Hidden, width)]);
    let tok = Port {
        role: Role::Tokens,
        ty: TensorType::new([Rows, Hidden], DType::F32),
    };
    let gated = if mode == 0 {
        let [h, a, b] = m.entry(EntryKind::Step, [tok.clone(), tok.clone(), tok]);
        h.add(&a.scale(-1.0)).add(&b)
    } else {
        let [h, msg, fg, mg] = m.entry(
            EntryKind::Step,
            [tok.clone(), tok.clone(), tok.clone(), tok],
        );
        let (f, g) = if mode == 2 {
            (fg.act(Act::Tanh), mg.act(Act::Tanh))
        } else {
            (fg, mg)
        };
        h.add(&h.mul(&f).scale(-1.0)).add(&msg.mul(&g))
    };
    let out = if with_norm {
        let mut path = vec![PathSeg::Field("norm".into())];
        let w = Norm::declare(&m, &mut path, &[Hidden.into()]);
        gated.rms_norm(&w, 1e-6)
    } else {
        gated
    };
    m.finish([(Role::Logits, &out)])
}

#[test]
fn rocm_gate_entries() {
    let src = module_text(module("kernels/gate", tessera_lower::Backend::Rocm).unwrap());
    for entry in ["rocm_rms_concat_k", "rocm_gate_norm_k", "rocm_gate_blend_k"] {
        assert!(src.contains(entry), "missing {entry}");
    }
}

#[test]
fn rocm_gate_selection() {
    let mut plat = Platform::assumed(Limits {
        group_bytes: 64 * 1024,
        ..Limits::assumed()
    });
    plat.backend = "rocm".into();
    plat.arch = "gfx1151".into();
    plat.name = "Radeon 8060S Graphics".into();
    plat.units = 20;
    plat.bandwidth = 64e9;
    let dev = Device::guess(&Settings::default()).on(plat);
    let dev_bf16 = dev.clone().pinned(Pins::all(BF16_FORM));

    // Dual-RMS concat collapses plain and sliced inputs to one step.
    for (width, slots, q, rows) in [
        (2304u64, 0u64, 0u64, 1u64),
        (2304, 24, 5, 4),
        (5120, 0, 0, 2),
    ] {
        let plan = lower(&rms_concat_graph(width, slots, q), 0, &[(Rows, rows)], &dev).unwrap();
        assert_eq!(plan.steps.len(), 1, "rms_concat w={width} slots={slots}");
        assert_eq!(plan.steps[0].kernel.name(), "rocm_rms_concat");
    }

    // Gate blend with and without trailing weighted RMS norm.
    for (width, mode, norm, rows, bf16) in [
        (2304u64, 0u8, true, 1u64, false),
        (2304, 0, true, 4, true),
        (2304, 2, true, 4, false),
        (2304, 2, true, 2048, true),
        (5120, 0, true, 2, false),
        (2304, 1, false, 4, false),
        (2304, 2, false, 4, false),
    ] {
        let g = gate_graph(width, mode, norm);
        let d = if bf16 { &dev_bf16 } else { &dev };
        let plan = lower(&g, 0, &[(Rows, rows)], d).unwrap();
        let want = if norm {
            "rocm_gate_norm"
        } else {
            "rocm_gate_blend"
        };
        let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        assert_eq!(
            plan.steps.len(),
            1,
            "gate w={width} mode={mode} norm={norm} got {names:?}"
        );
        assert_eq!(plan.steps[0].kernel.name(), want);
    }
}

fn live_device(backend: Backend) -> Option<(Settings, Device)> {
    if picked() != Some(backend) {
        return None;
    }
    let settings = runs().into_iter().find(|s| s.gpu() == Some(backend))?;
    let probe = lower(
        &rms_concat_graph(64, 0, 0),
        0,
        &[(Rows, 1)],
        &Device::guess(&settings),
    )
    .unwrap();
    let platform = open(probe, &settings).unwrap().platform();
    let dev = Device::guess(&settings).on(platform);
    Some((settings, dev))
}

#[test]
fn rocm_gate_parity() {
    let Some((settings, dev)) = live_device(Backend::Rocm) else {
        return;
    };
    for (knobs, threads) in TUNES {
        gate_parity(&settings, &tuned(&dev, knobs), threads);
    }
}

fn gate_parity(settings: &Settings, dev: &Device, threads: usize) {
    let dev_bf16 = dev.clone().pinned(Pins::all(BF16_FORM));
    let mut rng = Noise(5151);

    let draw = |shape: Vec<usize>, r: &mut Noise| -> Tensor {
        let n: usize = shape.iter().product();
        Tensor::f32(shape, (0..n).map(|_| r.draw() * 0.5).collect())
    };

    for (rows, width, slots, q) in [
        (1usize, 2304usize, 0usize, 0usize),
        (4, 256, 24, 7),
        (2, 5120, 0, 0),
    ] {
        let g = rms_concat_graph(width as u64, slots as u64, q as u64);
        let plan = lower(&g, 0, &[(Rows, rows as u64)], dev).unwrap();
        assert_eq!(plan.steps.len(), 1);
        assert_eq!(plan.steps[0].kernel.name(), "rocm_rms_concat");
        let shape = plan.steps[0].launches()[0].shape;
        assert!(matches!(shape, Shape::Grid { threads: t, .. } if t == threads));
        let second = if slots > 0 {
            draw(vec![rows, slots, width], &mut rng)
        } else {
            draw(vec![rows, width], &mut rng)
        };
        let inputs = vec![draw(vec![rows, width], &mut rng), second];
        let want = run(&g, &[], 0, &inputs).unwrap();
        let mut runner = open(plan, settings).unwrap();
        let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
        let got = runner.run(&views).unwrap();
        let diff = max_abs_diff(got[0].floats().unwrap(), want[0].floats().unwrap());
        assert!(
            diff < 1e-5,
            "{threads} rms_concat w={width} slots={slots} diff={diff}"
        );
    }

    for (rows, width, mode, norm, bf16) in [
        (1usize, 2304usize, 0u8, true, false),
        (4, 2304, 0, true, true),
        (4, 256, 2, true, false),
        (2, 5120, 0, true, false),
        (4, 2304, 1, false, false),
        (4, 256, 2, false, false),
    ] {
        let g = gate_graph(width as u64, mode, norm);
        let d = if bf16 { &dev_bf16 } else { dev };
        let plan = lower(&g, 0, &[(Rows, rows as u64)], d).unwrap();
        assert_eq!(plan.steps.len(), 1);
        let n_in = if mode == 0 { 3 } else { 4 };
        let inputs: Vec<_> = (0..n_in)
            .map(|_| draw(vec![rows, width], &mut rng))
            .collect();
        let weights = if norm {
            let wv: Vec<f32> = (0..width).map(|i| 0.5 + ((i % 7) as f32) * 0.125).collect();
            vec![Tensor::f32(vec![width], wv)]
        } else {
            vec![]
        };
        let want = run(&g, &weights, 0, &inputs).unwrap();
        let mut runner = open(plan, settings).unwrap();
        for (i, w) in weights.iter().enumerate() {
            runner.load(i as u32, w.view()).unwrap();
        }
        let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
        let got = runner.run(&views).unwrap();
        let diff = max_abs_diff(got[0].floats().unwrap(), want[0].floats().unwrap());
        assert!(
            diff < 2e-5,
            "{threads} gate w={width} mode={mode} norm={norm} bf16={bf16} diff={diff}"
        );
    }
}

fn gate_mm_norm_graph(width: u64, rank: u64, slots: u64, q: u64) -> Graph {
    let rank_dim = DimName::named("GateRank");
    let mut dims = vec![
        Dim::bounded(Rows, 4096),
        Dim::fixed(Hidden, width),
        Dim::fixed(rank_dim, rank),
    ];
    if slots > 0 {
        dims.push(Dim::fixed(SLOTS, slots));
    }
    let m = Model::new(dims);
    let h_p = Port {
        role: Role::Tokens,
        ty: TensorType::new([Rows, Hidden], DType::F32),
    };
    let g_p = Port {
        role: Role::Tokens,
        ty: TensorType::new([Rows, rank_dim], DType::F32),
    };
    let (h, msg, g) = if slots > 0 {
        let sl_p = Port {
            role: Role::Tokens,
            ty: TensorType::new([Rows, SLOTS, Hidden], DType::F32),
        };
        let [h, msgs, g] = m.entry(EntryKind::Step, [h_p, sl_p, g_p]);
        let msg = msgs.slice(1, q, 1u64).reshape([Rows, Hidden]);
        (h, msg, g)
    } else {
        let [h, msg, g] = m.entry(EntryKind::Step, [h_p.clone(), h_p, g_p]);
        (h, msg, g)
    };
    let mut p_fg = vec![PathSeg::Field("fg".into())];
    let w_fg = Linear::declare(&m, &mut p_fg, &[rank_dim.into(), Hidden.into()]);
    let mut p_mg = vec![PathSeg::Field("mg".into())];
    let w_mg = Linear::declare(&m, &mut p_mg, &[rank_dim.into(), Hidden.into()]);
    let mut p_norm = vec![PathSeg::Field("norm".into())];
    let norm = Norm::declare(&m, &mut p_norm, &[Hidden.into()]);
    let fg = g.matmul(&w_fg).act(Act::Tanh);
    let mg = g.matmul(&w_mg).act(Act::Tanh);
    let out = h
        .add(&h.mul(&fg).scale(-1.0))
        .add(&msg.mul(&mg))
        .rms_norm(&norm, 1e-6);
    m.finish([(Role::Logits, &out)])
}

fn gate_mm_plan(g: &Graph, rows: u64, rank: u64, dev: &Device) -> tessera_lower::Plan {
    let plan = lower(g, 0, &[(Rows, rows)], dev).unwrap();
    let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
    assert_eq!(
        names,
        vec!["cuda_gate_mm_norm"],
        "rows={rows} got {names:?}"
    );
    let want_entry = match rank {
        32 => "cuda_gate_mm_norm_r8_32_k",
        64 => "cuda_gate_mm_norm_r8_64_k",
        _ => "cuda_gate_mm_norm_r8_128_k",
    };
    let step = &plan.steps[0];
    let Source::Fixed { entry, .. } = step.kernel.source() else {
        panic!("expected fixed source for cuda_gate_mm_norm");
    };
    assert_eq!(entry, want_entry, "rows={rows} rank={rank}");
    let launches = step.kernel.launches(step);
    let [launch] = launches.as_slice() else {
        panic!("expected single launch, got {}", launches.len());
    };
    assert!(
        matches!(
            launch.shape,
            Shape::Grid {
                across,
                down: 1,
                threads: 256
            } if across == (rows as usize).div_ceil(8)
        ),
        "rows={rows} unexpected grid {:?}",
        launch.shape
    );
    plan
}

fn cuda_plat(arch: &str, name: &str, group_kb: usize, units: usize, bw_gbs: f64) -> Platform {
    Platform::new(Asked {
        backend: "cuda",
        arch: arch.into(),
        name: name.into(),
        driver: String::new(),
        limits: Limits {
            group_bytes: group_kb * 1024,
            ..Limits::assumed()
        },
        units,
        bandwidth: bw_gbs * 1e9,
        integrated: arch == "sm_121",
        memory: 32 << 30,
    })
}

/// The plan has no fused gate.
fn skips(g: &Graph, rows: u64, dev: &Device, why: &str) {
    match lower(g, 0, &[(Rows, rows)], dev) {
        Ok(plan) => assert!(
            plan.steps
                .iter()
                .all(|s| s.kernel.name() != "cuda_gate_mm_norm"),
            "{why} rows={rows} must not select cuda_gate_mm_norm"
        ),
        Err(e) => assert!(
            format!("{e:?}").contains("Matmul"),
            "{why} rows={rows} should fall through, got {e:?}"
        ),
    }
}

#[test]
fn cuda_gate_mm_parity() {
    let src = module_text(module("kernels/gate_mm", tessera_lower::Backend::Cuda).unwrap());
    for entry in [
        "cuda_gate_mm_norm_r8_32_k",
        "cuda_gate_mm_norm_r8_64_k",
        "cuda_gate_mm_norm_r8_128_k",
    ] {
        assert!(src.contains(entry), "missing {entry}");
    }
    let plat_sm121 = cuda_plat("sm_121", "NVIDIA GB10", 96, 48, 273.0);
    let pins_bf16 = Pins::all(BF16_FORM);
    let pins_f32_norm = Pins::all(BF16_FORM).pin("norm", F32_FORM);
    let dev_bf16 = Device::guess(&Settings::default())
        .on(plat_sm121.clone())
        .with_compute(Compute::Bf16)
        .pinned(pins_bf16.clone());
    let dev_f32_norm = Device::guess(&Settings::default())
        .on(plat_sm121.clone())
        .with_compute(Compute::Bf16)
        .pinned(pins_f32_norm.clone());

    for (width, rank, w_bf16, slots, q, rows) in [
        (256u64, 32u64, true, 0u64, 0u64, 2048u64),
        (2304, 64, true, 4, 2, 2048),
        (256, 64, false, 0, 0, 2048),
        (256, 128, true, 4, 1, 2048),
    ] {
        let g = gate_mm_norm_graph(width, rank, slots, q);
        let d = if w_bf16 { &dev_bf16 } else { &dev_f32_norm };
        gate_mm_plan(&g, rows, rank, d);
    }

    let graph = gate_mm_norm_graph(192, 64, 0, 0);
    for (profile, cols) in [("gate_mm:profile=1", 128), ("gate_mm:profile=2", 64)] {
        for (device, weight) in [(&dev_bf16, "bf16"), (&dev_f32_norm, "f32")] {
            let dev = tuned(device, &[profile, "gate_mm:min_rows=32"]);
            skips(&graph, 31, &dev, "below tuned minimum");
            let plan = lower(&graph, 0, &[(Rows, 33)], &dev).unwrap();
            let [step] = plan.steps.as_slice() else {
                panic!("expected fused gate")
            };
            let Source::Fixed { entry, .. } = step.kernel.source() else {
                panic!("expected CUDA")
            };
            assert_eq!(entry, format!("cuda_gate_mm_r4_c{cols}_{weight}_64_k"));
            assert!(matches!(
                step.kernel.launches(step)[0].shape,
                Shape::Grid {
                    across: 9,
                    down: 1,
                    threads: 128
                }
            ));
        }
    }
    // Row and chip scoping + out-of-range knob rejection.
    let scoped = tuned(
        &dev_bf16,
        &[
            "gate_mm:min_rows=32,rows=33..33",
            "gate_mm:profile=2,chip=sm_121",
        ],
    );
    skips(&graph, 40, &scoped, "outside scoped rows");
    let plan = lower(&graph, 0, &[(Rows, 33)], &scoped).unwrap();
    let Source::Fixed { entry, .. } = plan.steps[0].kernel.source() else {
        panic!("expected CUDA")
    };
    assert_eq!(entry, "cuda_gate_mm_r4_c64_bf16_64_k");
    for bad in [
        "gate_mm:min_rows=31",
        "gate_mm:min_rows=8193",
        "gate_mm:profile=3",
    ] {
        assert!(dev_bf16.clone().knobs.parse(bad).is_err(), "{bad}");
    }

    // Losing shapes below 2048 rows skip the fused kernel.
    let plat_sm120 = cuda_plat("sm_120", "NVIDIA RTX 5090", 96, 188, 1792.0);
    let dev_sm120 = Device::guess(&Settings::default())
        .on(plat_sm120)
        .with_compute(Compute::Bf16)
        .pinned(pins_bf16.clone());
    for dev_lose in [&dev_bf16, &dev_sm120] {
        for rows in [64u64, 128, 512, 1024] {
            skips(
                &gate_mm_norm_graph(2304, 64, 0, 0),
                rows,
                dev_lose,
                "few rows",
            );
        }
    }

    // F32 compute mode skips the BF16 kernel.
    let dev_f32_compute = Device::guess(&Settings::default())
        .on(plat_sm121)
        .pinned(pins_bf16.clone());
    skips(
        &gate_mm_norm_graph(256, 64, 0, 0),
        2048,
        &dev_f32_compute,
        "f32 compute",
    );

    // Pre-Ampere GPUs without bf16_tile fall back cleanly.
    let plat_sm75 = cuda_plat("sm_75", "NVIDIA T4", 48, 40, 300.0);
    let dev_sm75 = Device::guess(&Settings::default())
        .on(plat_sm75)
        .with_compute(Compute::Bf16)
        .pinned(pins_bf16.clone());
    skips(&gate_mm_norm_graph(256, 64, 4, 2), 2048, &dev_sm75, "sm_75");

    if let Some((settings, live)) = live_device(Backend::Cuda) {
        let live = live.with_compute(Compute::Bf16);
        gate_mm_live(
            &settings,
            &live.clone().pinned(pins_bf16),
            &live.pinned(pins_f32_norm),
        );
    }
}

fn gate_mm_live(settings: &Settings, live_bf16: &Device, live_f32_norm: &Device) {
    let mut rng = Noise(9191);
    let draw = |shape: Vec<usize>, r: &mut Noise| -> Tensor {
        let n: usize = shape.iter().product();
        Tensor::f32(shape, (0..n).map(|_| r.draw() * 0.25).collect())
    };
    let mut run_case = |rows: usize,
                        width: usize,
                        rank: usize,
                        slots: usize,
                        q: usize,
                        w_bf16: bool,
                        specs: &[&str],
                        want_entry: &str| {
        let g = gate_mm_norm_graph(width as u64, rank as u64, slots as u64, q as u64);
        let base = if w_bf16 { live_bf16 } else { live_f32_norm };
        let d = tuned(base, specs);
        let plan = if specs.is_empty() {
            gate_mm_plan(&g, rows as u64, rank as u64, &d)
        } else {
            let p = lower(&g, 0, &[(Rows, rows as u64)], &d).unwrap();
            let [step] = p.steps.as_slice() else {
                panic!("expected fused gate for specs={specs:?}")
            };
            let Source::Fixed { entry, .. } = step.kernel.source() else {
                panic!("expected CUDA")
            };
            assert_eq!(entry, want_entry);
            p
        };
        let msg_in = if slots > 0 {
            draw(vec![rows, slots, width], &mut rng)
        } else {
            draw(vec![rows, width], &mut rng)
        };
        let inputs = vec![
            draw(vec![rows, width], &mut rng),
            msg_in,
            draw(vec![rows, rank], &mut rng),
        ];
        let weights = vec![
            draw(vec![width, rank], &mut rng),
            draw(vec![width, rank], &mut rng),
            Tensor::f32(
                vec![width],
                (0..width).map(|i| 0.5 + ((i % 7) as f32) * 0.125).collect(),
            ),
        ];
        let want = run(&g, &weights, 0, &inputs).unwrap();
        let mut runner = open(plan, settings).unwrap();
        for (i, w) in weights.iter().enumerate() {
            runner.load(i as u32, w.view()).unwrap();
        }
        let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
        let got = runner.run(&views).unwrap();
        let diff = max_abs_diff(got[0].floats().unwrap(), want[0].floats().unwrap());
        assert!(
            diff < 2e-2,
            "cuda_gate_mm_norm rows={rows} w={width} r={rank} slots={slots} w_bf16={w_bf16} specs={specs:?} diff={diff}"
        );
    };
    for (rows, width, rank, slots, q, w_bf16) in [
        (2054usize, 256usize, 32usize, 0usize, 0usize, true),
        (2057, 256, 32, 4, 2, false),
        (2048, 2304, 64, 0, 0, true),
        (2053, 192, 64, 4, 2, true),
        (2057, 256, 64, 4, 2, false),
        (2064, 256, 128, 4, 1, true),
        (2054, 256, 128, 0, 0, false),
    ] {
        run_case(rows, width, rank, slots, q, w_bf16, &[], "");
    }
    for (rows, width, rank, slots, q, w_bf16, profile, want_entry) in [
        (
            33usize,
            192usize,
            32usize,
            0usize,
            0usize,
            true,
            "gate_mm:profile=1",
            "cuda_gate_mm_r4_c128_bf16_32_k",
        ),
        (
            37,
            192,
            64,
            4,
            2,
            false,
            "gate_mm:profile=1",
            "cuda_gate_mm_r4_c128_f32_64_k",
        ),
        (
            33,
            192,
            64,
            4,
            1,
            true,
            "gate_mm:profile=2",
            "cuda_gate_mm_r4_c64_bf16_64_k",
        ),
        (
            37,
            256,
            128,
            0,
            0,
            false,
            "gate_mm:profile=2",
            "cuda_gate_mm_r4_c64_f32_128_k",
        ),
    ] {
        run_case(
            rows,
            width,
            rank,
            slots,
            q,
            w_bf16,
            &[profile, "gate_mm:min_rows=32"],
            want_entry,
        );
    }
}
