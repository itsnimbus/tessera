//! Lowering and parity for fused RMS gather mix.

use tessera_rules as _;

use tessera_graph::DimName::{Experts, Hidden, Rows, TopK};
use tessera_graph::{DType, Dim, PathSeg, Placement, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Device, Knobs, Limits, Pins, Platform, Shape, Source, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{EntryKind, Model, Port, Role};

fn draw(shape: Vec<usize>, noise: &mut Noise) -> Tensor {
    let data = (0..shape.iter().product()).map(|_| noise.draw()).collect();
    Tensor::f32(shape, data)
}

fn rgm_ports() -> [Port; 3] {
    let tok = |ty| Port {
        role: Role::Tokens,
        ty,
    };
    [
        tok(TensorType::new([Rows, TopK, Hidden], DType::F32)),
        tok(TensorType::new([Rows, TopK], DType::U32)),
        tok(TensorType::new([Rows, TopK], DType::F32)),
    ]
}

fn rgm_dims(topk: usize, experts: usize, width: usize) -> Model {
    Model::new(vec![
        Dim::bounded(Rows, 8),
        Dim::fixed(TopK, topk as u64),
        Dim::fixed(Experts, experts as u64),
        Dim::fixed(Hidden, width as u64),
    ])
}

fn rgm_graph(topk: usize, experts: usize, width: usize) -> tessera_graph::Graph {
    let m = rgm_dims(topk, experts, width);
    let [x_port, id_port, w_port] = rgm_ports();
    let tbl_port = Port {
        role: Role::Tokens,
        ty: TensorType::new([Experts, Hidden], DType::F32),
    };
    let [x, ids, w, tbl] = m.entry(EntryKind::Forward, [x_port, id_port, w_port, tbl_port]);
    let out = x.rms(1e-6).mul(&tbl.gather(&ids)).mix(1, &w);
    m.finish([(Role::Logits, &out)])
}

fn rgm_ep_graphs_sized(
    max_rows: u64,
    topk: usize,
    experts: usize,
    width: usize,
    scale_x: bool,
) -> (tessera_graph::Graph, tessera_graph::Graph) {
    let m = Model::new(vec![
        Dim::bounded(Rows, max_rows),
        Dim::fixed(TopK, topk as u64),
        Dim::fixed(Experts, experts as u64),
        Dim::fixed(Hidden, width as u64),
    ]);
    let tbl_w = m.weight(
        &[PathSeg::Index(0)],
        TensorType::new([Experts, Hidden], DType::F32),
    );
    let [x_in, ids, w] = m.entry(EntryKind::Forward, rgm_ports());
    let x = if scale_x { x_in.scale(1.0) } else { x_in };
    let out = x.rms(1e-6).mul(&tbl_w.gather(&ids)).mix(1, &w);
    let g_ref = m.finish([(Role::Logits, &out)]);

    let mut g_ep = g_ref.clone();
    g_ep.weights[0].ty.placement = Placement::split(0);
    for i in 0..g_ep.nodes.len() {
        let op = g_ep.nodes[i].op.clone();
        let arg_tys: Vec<TensorType> = g_ep.nodes[i]
            .args
            .iter()
            .map(|a| g_ep.node(*a).ty.clone())
            .collect();
        let refs: Vec<&TensorType> = arg_tys.iter().collect();
        g_ep.nodes[i].ty = tessera_graph::infer(&g_ep, &op, &refs).expect("valid EP graph");
    }
    (g_ref, g_ep)
}

fn rgm_ep_graphs(
    topk: usize,
    experts: usize,
    width: usize,
) -> (tessera_graph::Graph, tessera_graph::Graph) {
    rgm_ep_graphs_sized(8, topk, experts, width, false)
}

#[test]
fn rms_gather_mix_matches() {
    let (rows, topk, experts, width) = (4usize, 4usize, 8usize, 64usize);
    let g = rgm_graph(topk, experts, width);

    let mut noise = Noise(41);
    let x_t = draw(vec![rows, topk, width], &mut noise);
    let id_t = Tensor::u32(
        vec![rows, topk],
        (0..rows * topk)
            .map(|i| ((i * 3 + 1) % experts) as u32)
            .collect(),
    );
    let w_t = draw(vec![rows, topk], &mut noise);
    let tbl_t = draw(vec![experts, width], &mut noise);
    let want = run(
        &g,
        &[],
        0,
        &[x_t.clone(), id_t.clone(), w_t.clone(), tbl_t.clone()],
    )
    .unwrap();

    for settings in runs() {
        for (form, tol) in [(F32_FORM, 1e-5f32), (BF16_FORM, 3e-2f32)] {
            let dev = Device::guess(&settings).pinned(Pins::all(form));
            let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
            if dev.platform.limits.lanes >= 4 {
                assert!(
                    plan.steps
                        .iter()
                        .any(|s| s.kernel.name() == "rms_gather_mix"),
                    "expected rms_gather_mix on {:?}",
                    dev.platform.backend
                );
            }
            let mut exe = open(plan, &settings).unwrap();
            let got = exe
                .run(&[x_t.view(), id_t.view(), w_t.view(), tbl_t.view()])
                .unwrap();
            assert!(
                max_abs_diff(got[0].floats().unwrap(), want[0].floats().unwrap()) < tol,
                "form={} backend={:?}",
                form.name(),
                dev.platform.backend
            );
        }
    }
}

#[test]
fn two_pass_decode_matches() {
    let (topk, experts, width) = (8usize, 16usize, 512usize);
    let g = rgm_graph(topk, experts, width);

    let mut noise = Noise(97);
    for rows in [1usize, 4usize] {
        let x_t = draw(vec![rows, topk, width], &mut noise);
        let id_t = Tensor::u32(
            vec![rows, topk],
            (0..rows * topk)
                .map(|i| ((i * 5 + 3) % experts) as u32)
                .collect(),
        );
        let w_t = draw(vec![rows, topk], &mut noise);
        let tbl_t = draw(vec![experts, width], &mut noise);
        let want = run(
            &g,
            &[],
            0,
            &[x_t.clone(), id_t.clone(), w_t.clone(), tbl_t.clone()],
        )
        .unwrap();

        for settings in runs() {
            for (form, tol) in [(F32_FORM, 1e-5f32), (BF16_FORM, 3e-2f32)] {
                let dev = Device::guess(&settings).pinned(Pins::all(form));
                let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
                if dev.platform.limits.lanes >= 4 {
                    let step = plan
                        .steps
                        .iter()
                        .find(|s| s.kernel.name() == "rms_gather_mix")
                        .unwrap_or_else(|| {
                            panic!(
                                "expected 2-pass rms_gather_mix for rows={rows} on {:?}",
                                dev.platform.backend
                            )
                        });
                    assert_eq!(step.kernel.launches(step).len(), 2);
                }
                let mut exe = open(plan, &settings).unwrap();
                let got = exe
                    .run(&[x_t.view(), id_t.view(), w_t.view(), tbl_t.view()])
                    .unwrap();
                assert!(
                    max_abs_diff(got[0].floats().unwrap(), want[0].floats().unwrap()) < tol,
                    "rows={} form={} backend={:?}",
                    rows,
                    form.name(),
                    dev.platform.backend
                );
            }
        }
    }
}

#[test]
fn rms_gather_mix_ep() {
    let (rows, topk, experts, width, nranks) = (4usize, 4usize, 8usize, 64usize, 4usize);
    let (g_ref, g_ep) = rgm_ep_graphs(topk, experts, width);

    let mut noise = Noise(99);
    let x_t = draw(vec![rows, topk, width], &mut noise);
    // Row 0 uses ranks 0-1, row 1 uses ranks 2-3.
    let id_vals: Vec<u32> = vec![
        0, 1, 2, 3, // row 0
        4, 5, 6, 7, // row 1
        1, 3, 5, 7, // row 2
        0, 2, 4, 6, // row 3
    ];
    let id_t = Tensor::u32(vec![rows, topk], id_vals);
    let w_t = draw(vec![rows, topk], &mut noise);
    let tbl_t = draw(vec![experts, width], &mut noise);
    let want = run(
        &g_ref,
        std::slice::from_ref(&tbl_t),
        0,
        &[x_t.clone(), id_t.clone(), w_t.clone()],
    )
    .unwrap();

    let modes = [
        ("cached", "", 1usize),
        ("uncached", "rms_gather_mix:cache_trips=0", 1usize),
        ("two_pass", "rms_gather_mix:min_rows=256", 2usize),
    ];

    for settings in runs() {
        for (form, tol) in [(F32_FORM, 1e-5f32), (BF16_FORM, 3e-2f32)] {
            for (mode, knob_str, expected_launches) in modes {
                let mut sum = vec![0.0f32; rows * width];
                for rank in 0..nranks {
                    let mut dev = Device::guess(&settings).pinned(Pins::all(form));
                    dev.ranks = (0..nranks as u32).collect();
                    dev.rank = rank as u32;
                    if !knob_str.is_empty() {
                        let mut knobs = Knobs::default();
                        knobs.parse(knob_str).unwrap();
                        dev.knobs = knobs;
                    }
                    let plan = lower(&g_ep, 0, &[(Rows, rows as u64)], &dev).unwrap();
                    if dev.platform.limits.lanes >= 4 {
                        let step = plan
                            .steps
                            .iter()
                            .find(|s| s.kernel.name() == "rms_gather_mix")
                            .unwrap_or_else(|| panic!("expected rms_gather_mix for mode={mode}"));
                        assert_eq!(
                            step.kernel.launches(step).len(),
                            expected_launches,
                            "unexpected launch count for mode={mode}"
                        );
                    }
                    let mut exe = open(plan, &settings).unwrap();
                    exe.load(0, tbl_t.view()).unwrap();
                    let got = exe.run(&[x_t.view(), id_t.view(), w_t.view()]).unwrap();
                    let vals = got[0].floats().unwrap();
                    // Verify all-unowned rows produce exact zero.
                    let zero_row = if rank >= 2 { 0 } else { 1 };
                    let slice = &vals[zero_row * width..(zero_row + 1) * width];
                    assert!(
                        slice.iter().all(|&v| v == 0.0),
                        "expected exact 0 on unowned row={zero_row} rank={rank} mode={mode}"
                    );
                    for (s, &v) in sum.iter_mut().zip(vals.iter()) {
                        *s += v;
                    }
                }
                assert!(
                    max_abs_diff(&sum, want[0].floats().unwrap()) < tol,
                    "mode={mode} form={} backend={:?}",
                    form.name(),
                    settings.gpu()
                );
            }
        }
    }
}

#[test]
fn rgm_ep_2pass() {
    let (topk, experts, width, nranks) = (8usize, 16usize, 512usize, 4usize);
    let (g_ref, g_ep) = rgm_ep_graphs(topk, experts, width);

    let mut noise = Noise(103);
    for rows in [1usize, 4usize] {
        let x_t = draw(vec![rows, topk, width], &mut noise);
        // Row 0 uses ranks 0..1, row 1 uses ranks 2..3.
        let mut id_vals = Vec::with_capacity(rows * topk);
        for r in 0..rows {
            for e in 0..topk {
                let id = match r {
                    0 => e as u32,
                    1 => (8 + e) as u32,
                    _ => ((r * 3 + e * 2) % experts) as u32,
                };
                id_vals.push(id);
            }
        }
        let id_t = Tensor::u32(vec![rows, topk], id_vals);
        let w_t = draw(vec![rows, topk], &mut noise);
        let tbl_t = draw(vec![experts, width], &mut noise);
        let want = run(
            &g_ref,
            std::slice::from_ref(&tbl_t),
            0,
            &[x_t.clone(), id_t.clone(), w_t.clone()],
        )
        .unwrap();

        for settings in runs() {
            for (form, tol) in [(F32_FORM, 1e-5f32), (BF16_FORM, 3e-2f32)] {
                let mut sum = vec![0.0f32; rows * width];
                for rank in 0..nranks {
                    let mut dev = Device::guess(&settings).pinned(Pins::all(form));
                    dev.ranks = (0..nranks as u32).collect();
                    dev.rank = rank as u32;
                    let plan = lower(&g_ep, 0, &[(Rows, rows as u64)], &dev).unwrap();
                    if dev.platform.limits.lanes >= 4 {
                        let step = plan
                            .steps
                            .iter()
                            .find(|s| s.kernel.name() == "rms_gather_mix")
                            .unwrap_or_else(|| {
                                panic!(
                                    "expected 2-pass rms_gather_mix for rows={rows} rank={rank} on {:?}",
                                    dev.platform.backend
                                )
                            });
                        assert_eq!(step.kernel.launches(step).len(), 2);
                    }
                    let mut exe = open(plan, &settings).unwrap();
                    exe.load(0, tbl_t.view()).unwrap();
                    let got = exe.run(&[x_t.view(), id_t.view(), w_t.view()]).unwrap();
                    let vals = got[0].floats().unwrap();
                    if rank >= 2 {
                        let slice = &vals[..width];
                        assert!(
                            slice.iter().all(|&v| v == 0.0),
                            "expected exact 0 on unowned row=0 rank={rank} rows={rows}"
                        );
                    } else if rows > 1 {
                        let slice = &vals[width..2 * width];
                        assert!(
                            slice.iter().all(|&v| v == 0.0),
                            "expected exact 0 on unowned row=1 rank={rank} rows={rows}"
                        );
                    }
                    for (s, &v) in sum.iter_mut().zip(vals.iter()) {
                        *s += v;
                    }
                }
                assert!(
                    max_abs_diff(&sum, want[0].floats().unwrap()) < tol,
                    "rows={rows} form={} backend={:?}",
                    form.name(),
                    settings.gpu()
                );
            }
        }
    }
}

#[test]
fn rgm_cuda_lowering() {
    let mut lim = Limits::assumed();
    (lim.group_bytes, lim.dynamic_group_bytes) = (48 * 1024, 99 * 1024);
    let mut sm121 = Platform::assumed(lim);
    (sm121.backend, sm121.arch, sm121.units) = ("cuda".into(), "sm_121a".into(), 48);
    sm121.bandwidth = 273e9;

    let all_bf16 = Pins::all(BF16_FORM)
        .activations(BF16_FORM)
        .outputs(BF16_FORM);
    let ergo_pins = Pins::all(F32_FORM)
        .activations(BF16_FORM)
        .outputs(BF16_FORM);
    let all_f32 = Pins::all(F32_FORM);

    // Prefill rows pick vectorized 512-thread CUDA kernels.
    let (g8k_tp, g8k_ep) = rgm_ep_graphs_sized(2048, 8, 256, 8192, true);
    for (ep, g8k) in [(false, &g8k_tp), (true, &g8k_ep)] {
        for (rows, pins, want_entry) in [
            (16u64, ergo_pins.clone(), "cuda_rgm_pf_t2_ergo"),
            (512, ergo_pins.clone(), "cuda_rgm_pf_t2_ergo"),
            (2048, ergo_pins.clone(), "cuda_rgm_pf_t2_ergo"),
            (512, all_bf16.clone(), "cuda_rgm_pf_t2_bf16"),
            (512, all_f32.clone(), "cuda_rgm_pf_t2_f32"),
        ] {
            let mut dev = Device::default().on(sm121.clone()).pinned(pins);
            if ep {
                dev.ranks = vec![0, 1, 2, 3];
                dev.rank = 1;
            }
            let plan = lower(g8k, 0, &[(Rows, rows)], &dev).expect("lowers");
            let step = plan
                .steps
                .iter()
                .find(|s| s.kernel.name() == "cuda_rms_gather_mix")
                .expect("expected cuda_rms_gather_mix");
            let Source::Fixed { entry, .. } = step.kernel.source() else {
                panic!("expected Fixed CUDA source");
            };
            assert_eq!(entry, want_entry);
            assert_eq!(
                step.kernel.shape(),
                Some(Shape::Grid {
                    across: rows as usize,
                    down: 1,
                    threads: 512,
                })
            );
            let launches = step.kernel.launches(step);
            assert_eq!(launches.len(), 1);
            assert_eq!(launches[0].args.len(), 12);
        }

        // Small decode rows (1..8): single-launch cooperative split-width kernel wins.
        for (rows, pins, splits, want_entry) in [
            (1u64, ergo_pins.clone(), 16usize, "cuda_rgm_sm_t1_bf16"),
            (2, ergo_pins.clone(), 16, "cuda_rgm_sm_t1_bf16"),
            (4, ergo_pins.clone(), 16, "cuda_rgm_sm_t1_bf16"),
            (8, ergo_pins.clone(), 8, "cuda_rgm_sm_t2_mix"),
            (1, all_f32.clone(), 16, "cuda_rgm_sm_t1_mix"),
        ] {
            let mut dev = Device::default().on(sm121.clone()).pinned(pins);
            if ep {
                dev.ranks = vec![0, 1, 2, 3];
                dev.rank = 2;
            }
            let plan = lower(g8k, 0, &[(Rows, rows)], &dev).expect("lowers");
            let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
            let step = plan
                .steps
                .iter()
                .find(|s| s.kernel.name() == "cuda_rms_gather_mix_small")
                .unwrap_or_else(|| {
                    panic!(
                        "expected cuda_rms_gather_mix_small for ep={ep} rows={rows}, got {names:?}"
                    )
                });
            let Source::Fixed { entry, .. } = step.kernel.source() else {
                panic!("expected Fixed CUDA source");
            };
            assert_eq!(entry, want_entry);
            assert_eq!(
                step.kernel.shape(),
                Some(Shape::Grid {
                    across: splits,
                    down: rows as usize,
                    threads: 64,
                })
            );
            let launches = step.kernel.launches(step);
            assert_eq!(launches.len(), 1);
            assert_eq!(launches[0].args.len(), 14);
            assert_eq!(step.also.len(), 2);
        }
    }

    // Width 4096 picks the 1-trip Ergo kernel.
    let (g4k, _) = rgm_ep_graphs_sized(64, 8, 256, 4096, true);
    let dev = Device::default().on(sm121).pinned(ergo_pins);
    let plan = lower(&g4k, 0, &[(Rows, 32)], &dev).expect("lowers");
    let step = plan
        .steps
        .iter()
        .find(|s| s.kernel.name() == "cuda_rms_gather_mix")
        .expect("expected cuda_rms_gather_mix");
    let Source::Fixed { entry, .. } = step.kernel.source() else {
        panic!("expected Fixed CUDA source");
    };
    assert_eq!(entry, "cuda_rgm_pf_t1_ergo");
}
