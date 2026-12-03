//! Lowering and host parity for fused Ergo residual gate norms.

use tessera_rules as _;

use tessera_codegen::Dialect;
use tessera_graph::DimName::{Hidden, Rows};
use tessera_graph::{DType, Dim, Graph, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Device, Limits, Pins, Platform, Settings, Source, lower};
use tessera_run::open;
use tessera_run_device::testing::{host, runs};
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{Act, EntryKind, Model, Norm, Port, Role, Tensor as TrTensor, Vector};

fn draw(shape: Vec<usize>, noise: &mut Noise) -> Tensor {
    let data = (0..shape.iter().product()).map(|_| noise.draw()).collect();
    Tensor::f32(shape, data)
}

fn row_port() -> Port {
    Port {
        role: Role::Tokens,
        ty: TensorType::new([Rows, Hidden], DType::F32),
    }
}

fn vec_port() -> Port {
    Port {
        role: Role::Tokens,
        ty: TensorType::new([Hidden], DType::F32),
    }
}

fn model_of(max_rows: u64, width: usize) -> Model {
    Model::new(vec![
        Dim::bounded(Rows, max_rows),
        Dim::fixed(Hidden, width as u64),
    ])
}

fn trace_gate(branch: &TrTensor, resid: &TrTensor, w: &TrTensor) -> TrTensor {
    let b = w.act(Act::Sigmoid);
    let r = b
        .shift(1.0)
        .act(Act::SignedSqrt)
        .mul(&w.act(Act::Softplus).scale(-0.5).act(Act::Exp));
    branch
        .mul_vector(&Vector::of(b))
        .add(&resid.mul_vector(&Vector::of(r)))
}

fn bf16_pins() -> Pins {
    Pins::all(BF16_FORM)
        .activations(BF16_FORM)
        .outputs(BF16_FORM)
}

fn make_inputs(n_rows: usize, n_vecs: usize, rows: usize, width: usize, seed: u64) -> Vec<Tensor> {
    let mut noise = Noise(seed);
    let mut out = Vec::with_capacity(n_rows + n_vecs);
    for _ in 0..n_rows {
        out.push(draw(vec![rows, width], &mut noise));
    }
    for _ in 0..n_vecs {
        out.push(draw(vec![width], &mut noise));
    }
    out
}

fn check_parity(
    g: &Graph,
    rows: usize,
    inputs: &[Tensor],
    want_kernel: &str,
    want_steps: usize,
    pins: Option<Pins>,
    tol: f32,
) {
    let want = run(g, &[], 0, inputs).unwrap();
    let wide = Settings {
        host_lanes: 64,
        ..host()
    };
    for settings in runs().into_iter().chain([wide]) {
        let mut dev = Device::guess(&settings);
        if let Some(ref p) = pins {
            dev = dev.pinned(p.clone());
        }
        let plan = lower(g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        let cuda_want = format!("cuda_{want_kernel}");
        assert_eq!(plan.steps.len(), want_steps, "got {names:?}");
        assert!(
            names.contains(&want_kernel) || names.contains(&cuda_want.as_str()),
            "got {names:?}"
        );
        let mut exe = open(plan, &settings).unwrap();
        let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
        let got = exe.run(&views).unwrap();
        assert_eq!(got.len(), want.len());
        for (g_out, w_out) in got.iter().zip(&want) {
            let diff = max_abs_diff(g_out.floats().unwrap(), w_out.floats().unwrap());
            assert!(diff < tol, "{want_kernel}: diff={diff:.3e} >= {tol:.3e}");
        }
    }
}

fn post_chain_graph(max_rows: u64, width: usize, eps: f32, save_x: bool, root_post: bool) -> Graph {
    let m = model_of(max_rows, width);
    let [a, resid, wp, gate, wn] = m.entry(
        EntryKind::Forward,
        [row_port(), row_port(), vec_port(), vec_port(), vec_port()],
    );
    let post = a.rms_norm(&Norm::of(wp), eps);
    let x = trace_gate(&post, &resid, &gate);
    let h = x.rms_norm(&Norm::of(wn), eps);
    match (save_x, root_post) {
        (true, true) => m.finish([
            (Role::Logits, &h),
            (Role::Logits, &x),
            (Role::Logits, &post),
        ]),
        (true, false) => m.finish([(Role::Logits, &h), (Role::Logits, &x)]),
        (false, _) => m.finish([(Role::Logits, &h)]),
    }
}

fn moe_chain_graph(
    max_rows: u64,
    width: usize,
    swap_add: bool,
    save_x: bool,
    root_shared: bool,
) -> Graph {
    let m = model_of(max_rows, width);
    let [sh_in, routed, resid, w_sh, w_post, gate, w_next] = m.entry(
        EntryKind::Forward,
        [
            row_port(),
            row_port(),
            row_port(),
            vec_port(),
            vec_port(),
            vec_port(),
            vec_port(),
        ],
    );
    let shared = sh_in.rms_norm(&Norm::of(w_sh), 1e-12);
    let sum = if swap_add {
        shared.add(&routed)
    } else {
        routed.add(&shared)
    };
    let post = sum.rms_norm(&Norm::of(w_post), 1e-12);
    let x = trace_gate(&post, &resid, &gate);
    let h = x.rms_norm(&Norm::of(w_next), 1e-12);
    match (save_x, root_shared) {
        (true, true) => m.finish([
            (Role::Logits, &h),
            (Role::Logits, &x),
            (Role::Logits, &shared),
        ]),
        (true, false) => m.finish([(Role::Logits, &h), (Role::Logits, &x)]),
        (false, _) => m.finish([(Role::Logits, &h)]),
    }
}

#[test]
fn resid_gate_matches() {
    let m = model_of(8, 32);
    let [branch, resid, w] = m.entry(EntryKind::Forward, [row_port(), row_port(), vec_port()]);
    let out = trace_gate(&branch, &resid, &w);
    let g = m.finish([(Role::Logits, &out)]);
    let inputs = make_inputs(2, 1, 3, 32, 73);
    check_parity(&g, 3, &inputs, "resid_gate", 1, None, 1e-5);
}

#[test]
fn resid_gate_post_chain() {
    for (width, rows) in [(36usize, 3usize), (4096, 2)] {
        let g = post_chain_graph(8, width, 1e-12, true, false);
        let inputs = make_inputs(2, 3, rows, width, 101 + width as u64);
        check_parity(
            &g,
            rows,
            &inputs,
            "post_resid_gate_norm_save",
            1,
            None,
            1e-4,
        );
        if width == 36 {
            let bf = Some(bf16_pins());
            check_parity(&g, rows, &inputs, "post_resid_gate_norm_save", 1, bf, 2e-2);
        }
    }
}

#[test]
fn resid_gate_moe_chain() {
    for (swap_add, save_x, width) in [
        (false, true, 140),
        (true, true, 140),
        (false, false, 64),
        (false, true, 8192),
    ] {
        let g = moe_chain_graph(4, width, swap_add, save_x, false);
        let inputs = make_inputs(3, 4, 2, width, 211 + width as u64 + u64::from(swap_add));
        let want = if save_x {
            "norm_add_post_resid_gate_norm_save"
        } else {
            "norm_add_post_resid_gate_norm"
        };
        check_parity(&g, 2, &inputs, want, 1, None, 1e-4);
        if width == 64 {
            check_parity(&g, 2, &inputs, want, 1, Some(bf16_pins()), 2e-2);
        }
    }
}

#[test]
fn resid_gate_other_variants() {
    let (width, rows) = (64usize, 3usize);

    // Unweighted post_norm after add, with weighted next_norm.
    let m = model_of(4, width);
    let [a, b, resid, gate, wn] = m.entry(
        EntryKind::Forward,
        [row_port(), row_port(), row_port(), vec_port(), vec_port()],
    );
    let x = trace_gate(&a.add(&b).rms(1e-6), &resid, &gate);
    let h = x.rms_norm(&Norm::of(wn), 1e-6);
    let g = m.finish([(Role::Logits, &h), (Role::Logits, &x)]);
    let inputs = make_inputs(3, 2, rows, width, 301);
    check_parity(
        &g,
        rows,
        &inputs,
        "add_post_resid_gate_norm_save",
        1,
        None,
        1e-4,
    );

    // No post_norm, unweighted next_norm (save_x true and false).
    for save_x in [true, false] {
        let m = model_of(4, width);
        let [br, resid, gate] = m.entry(EntryKind::Forward, [row_port(), row_port(), vec_port()]);
        let x = trace_gate(&br, &resid, &gate);
        let h = x.rms(1e-6);
        let g = if save_x {
            m.finish([(Role::Logits, &h), (Role::Logits, &x)])
        } else {
            m.finish([(Role::Logits, &h)])
        };
        let want = if save_x {
            "resid_gate_norm_save"
        } else {
            "resid_gate_norm"
        };
        check_parity(
            &g,
            rows,
            &make_inputs(2, 1, rows, width, 310),
            want,
            1,
            None,
            1e-4,
        );
    }

    // Trailing norm absent: post_resid_gate and norm_add_post_resid_gate.
    let m = model_of(4, width);
    let [a, resid, wp, gate] = m.entry(
        EntryKind::Forward,
        [row_port(), row_port(), vec_port(), vec_port()],
    );
    let x = trace_gate(&a.rms_norm(&Norm::of(wp), 1e-6), &resid, &gate);
    let g = m.finish([(Role::Logits, &x)]);
    check_parity(
        &g,
        rows,
        &make_inputs(2, 2, rows, width, 320),
        "post_resid_gate",
        1,
        None,
        1e-4,
    );

    let m = model_of(4, width);
    let [sh, routed, resid, w_sh, wp, gate] = m.entry(
        EntryKind::Forward,
        [
            row_port(),
            row_port(),
            row_port(),
            vec_port(),
            vec_port(),
            vec_port(),
        ],
    );
    let post = routed
        .add(&sh.rms_norm(&Norm::of(w_sh), 1e-6))
        .rms_norm(&Norm::of(wp), 1e-6);
    let g = m.finish([(Role::Logits, &trace_gate(&post, &resid, &gate))]);
    let inputs = make_inputs(3, 3, rows, width, 330);
    check_parity(&g, rows, &inputs, "norm_add_post_resid_gate", 1, None, 1e-4);
}

#[test]
fn resid_gate_roots() {
    // Rooted `shared` or `post` must not be swallowed.
    let g_sh = moe_chain_graph(4, 64, false, true, true);
    let f32_p = Some(Pins::all(F32_FORM));
    check_parity(
        &g_sh,
        2,
        &make_inputs(3, 4, 2, 64, 401),
        "add_post_resid_gate_norm_save",
        2,
        f32_p,
        1e-4,
    );

    let g_post = post_chain_graph(4, 64, 1e-6, true, true);
    check_parity(
        &g_post,
        2,
        &make_inputs(2, 3, 2, 64, 402),
        "resid_gate_norm_save",
        2,
        None,
        1e-4,
    );
}

#[test]
fn resid_gate_keys() {
    let key = |eps: f32, save_x: bool, pins: Pins| -> u64 {
        let g = post_chain_graph(4, 64, eps, save_x, false);
        let plan = lower(&g, 0, &[(Rows, 2)], &Device::guess(&host()).pinned(pins)).unwrap();
        assert_eq!(plan.steps.len(), 1);
        plan.steps[0].kernel.load_key().expect("load_key")
    };
    let k0 = key(1e-6, true, Pins::all(F32_FORM));
    assert_ne!(k0, key(1e-12, true, Pins::all(F32_FORM)));
    assert_ne!(k0, key(1e-6, false, Pins::all(F32_FORM)));
    assert_ne!(k0, key(1e-6, true, bf16_pins()));
}

#[test]
fn resid_gate_cuda_codegen() {
    let mut lim = Limits::assumed();
    (lim.group_bytes, lim.dynamic_group_bytes) = (48 * 1024, 99 * 1024);
    let mut sm121 = Platform::assumed(lim);
    (sm121.backend, sm121.arch, sm121.units) = ("cuda".into(), "sm_121".into(), 48);
    sm121.bandwidth = 273e9;

    // Prefill rows win with vectorized CUDA kernels on GB10.
    let check_cuda_pf =
        |g: &Graph, rows: u64, pins: Pins, want_name: &str, want_entry: &str, save_x: bool| {
            let dev = Device::default().on(sm121.clone()).pinned(pins);
            let plan = lower(g, 0, &[(Rows, rows)], &dev).unwrap();
            assert_eq!(plan.steps.len(), 1);
            let step = &plan.steps[0];
            assert_eq!(step.kernel.name(), want_name);
            let Source::Fixed { entry, .. } = step.kernel.source() else {
                panic!("expected Fixed CUDA source, got {:?}", step.kernel.name());
            };
            assert_eq!(entry, want_entry);
            assert_eq!(
                step.kernel.shape(),
                Some(tessera_lower::Shape::Grid {
                    across: rows as usize,
                    down: 1,
                    threads: 512,
                })
            );
            let launches = step.kernel.launches(step);
            assert_eq!(launches.len(), 1);
            assert_eq!(launches[0].args.len(), 15);
            assert_eq!(step.also.len(), usize::from(save_x));
        };

    let g_a = post_chain_graph(2048, 8192, 1e-12, true, false);
    check_cuda_pf(
        &g_a,
        512,
        Pins::all(F32_FORM),
        "cuda_post_resid_gate_norm_save",
        "cuda_rgn_pf_t2_post_f32",
        true,
    );
    check_cuda_pf(
        &g_a,
        512,
        bf16_pins(),
        "cuda_post_resid_gate_norm_save",
        "cuda_rgn_pf_t2_post_mix",
        true,
    );

    let g_b = moe_chain_graph(2048, 8192, false, true, false);
    check_cuda_pf(
        &g_b,
        512,
        Pins::all(F32_FORM),
        "cuda_norm_add_post_resid_gate_norm_save",
        "cuda_rgn_pf_t2_moe_f32",
        true,
    );
    check_cuda_pf(
        &g_b,
        512,
        bf16_pins(),
        "cuda_norm_add_post_resid_gate_norm_save",
        "cuda_rgn_pf_t2_moe_mix",
        true,
    );

    // Ergo BF16 acts with F32 weights hit *_bf16.
    let m_ergo = model_of(2048, 8192);
    let [sh_in, routed_in, resid_in] =
        m_ergo.entry(EntryKind::Forward, [row_port(), row_port(), row_port()]);
    let (sh, routed, resid) = (sh_in.scale(1.0), routed_in.scale(1.0), resid_in.scale(1.0));
    let w_sh = m_ergo.weight(
        &[tessera_graph::PathSeg::Index(0)],
        TensorType::new([Hidden], DType::F32),
    );
    let w_post = m_ergo.weight(
        &[tessera_graph::PathSeg::Index(1)],
        TensorType::new([Hidden], DType::F32),
    );
    let gate = m_ergo.weight(
        &[tessera_graph::PathSeg::Index(2)],
        TensorType::new([Hidden], DType::F32),
    );
    let w_next = m_ergo.weight(
        &[tessera_graph::PathSeg::Index(3)],
        TensorType::new([Hidden], DType::F32),
    );
    let post = routed
        .add(&sh.rms_norm(&Norm::of(w_sh), 1e-12))
        .rms_norm(&Norm::of(w_post), 1e-12);
    let x = trace_gate(&post, &resid, &gate);
    let h = x.rms_norm(&Norm::of(w_next), 1e-12);
    let g_ergo = m_ergo.finish([(Role::Logits, &h), (Role::Logits, &x)]);
    let ergo_pins = Pins::all(F32_FORM)
        .activations(BF16_FORM)
        .outputs(BF16_FORM);
    let dev = Device::default().on(sm121.clone()).pinned(ergo_pins);
    let plan = lower(&g_ergo, 0, &[(Rows, 2048)], &dev).unwrap();
    let step = plan
        .steps
        .iter()
        .find(|s| s.kernel.name() == "cuda_norm_add_post_resid_gate_norm_save")
        .expect("expected cuda_norm_add_post_resid_gate_norm_save");
    let Source::Fixed { entry, .. } = step.kernel.source() else {
        panic!("expected Fixed CUDA source");
    };
    assert_eq!(entry, "cuda_rgn_pf_t2_moe_bf16");

    // IR fallback path still emits 512-thread CUDA code.
    let check_ir_cu = |g: &Graph, pins: Pins, want: &str| {
        let dev = Device::default()
            .on(sm121.clone())
            .pinned(pins)
            .favoring("resid_gate");
        let plan = lower(g, 0, &[(Rows, 512)], &dev).unwrap();
        assert_eq!(plan.steps.len(), 1);
        assert_eq!(plan.steps[0].kernel.name(), want);
        let Source::Made(body) = plan.steps[0].kernel.source() else {
            panic!("expected Made source");
        };
        let threads = plan.steps[0].kernel.needs().group_threads;
        assert_eq!(threads, 512);
        let cu = body.text().bounded(Dialect::Cuda, Some(threads));
        assert!(cu.contains(&body.entry) && cu.contains("__launch_bounds__(512)"));
    };
    check_ir_cu(&g_a, bf16_pins(), "post_resid_gate_norm_save");
    check_ir_cu(&g_b, bf16_pins(), "norm_add_post_resid_gate_norm_save");

    // Small decode rows (1..8) all use 16 splits (MAX_TOTAL_CTAS = 128).
    for (rows, want_splits) in [(1u64, 16usize), (2, 16), (4, 16), (8, 16)] {
        for (g, want_name) in [
            (&g_a, "cuda_post_resid_gate_norm_save"),
            (&g_b, "cuda_norm_add_post_resid_gate_norm_save"),
        ] {
            for pins in [Pins::all(F32_FORM), bf16_pins()] {
                let dev = Device::default().on(sm121.clone()).pinned(pins);
                let plan = lower(g, 0, &[(Rows, rows)], &dev).unwrap();
                assert_eq!(plan.steps.len(), 1);
                assert_eq!(plan.steps[0].kernel.name(), want_name);
                assert_eq!(
                    plan.steps[0].kernel.shape(),
                    Some(tessera_lower::Shape::Grid {
                        across: want_splits,
                        down: rows as usize,
                        threads: 128,
                    })
                );
            }
        }
    }
}

#[test]
fn rgn_small_lowers_slots() {
    let mut lim = Limits::assumed();
    (lim.group_bytes, lim.dynamic_group_bytes) = (48 * 1024, 99 * 1024);
    let mut sm121 = Platform::assumed(lim);
    (sm121.backend, sm121.arch, sm121.units) = ("cuda".into(), "sm_121a".into(), 48);
    sm121.bandwidth = 273e9;

    let cases = [
        (
            1u64,
            8192usize,
            16usize,
            "cuda_rgn_small_t1_f32",
            "cuda_rgn_small_t1_mix",
        ),
        (
            2,
            8192,
            16,
            "cuda_rgn_small_t1_f32",
            "cuda_rgn_small_t1_mix",
        ),
        (4, 8192, 16, "cuda_rgn_small_t1_f32", "cuda_rgn_small_t1_mix"),
        (8, 8192, 16, "cuda_rgn_small_t1_f32", "cuda_rgn_small_t1_mix"),
        (8, 16384, 16, "cuda_rgn_small_t2_f32", "cuda_rgn_small_t2_mix"),
        (4, 4096, 8, "cuda_rgn_small_t1_f32", "cuda_rgn_small_t1_mix"),
    ];
    for save_x in [true, false] {
        for (rows, width, splits, f32_entry, mix_entry) in cases {
            let g_post = post_chain_graph(64, width, 1e-12, save_x, false);
            let g_moe = moe_chain_graph(64, width, false, save_x, false);
            for (pins, want_entry) in [(Pins::all(F32_FORM), f32_entry), (bf16_pins(), mix_entry)] {
                let dev = Device::default().on(sm121.clone()).pinned(pins);
                for (g, want_name) in [
                    (
                        &g_post,
                        if save_x {
                            "cuda_post_resid_gate_norm_save"
                        } else {
                            "cuda_post_resid_gate_norm"
                        },
                    ),
                    (
                        &g_moe,
                        if save_x {
                            "cuda_norm_add_post_resid_gate_norm_save"
                        } else {
                            "cuda_norm_add_post_resid_gate_norm"
                        },
                    ),
                ] {
                    let plan = lower(g, 0, &[(Rows, rows)], &dev).expect("lowers");
                    assert_eq!(plan.steps.len(), 1);
                    let step = &plan.steps[0];
                    assert_eq!(step.kernel.name(), want_name);
                    let Source::Fixed { entry, .. } = step.kernel.source() else {
                        panic!("expected Fixed source");
                    };
                    assert_eq!(entry, want_entry);
                    assert_eq!(
                        step.kernel.shape(),
                        Some(tessera_lower::Shape::Grid {
                            across: splits,
                            down: rows as usize,
                            threads: 128,
                        })
                    );
                    let launches = step.kernel.launches(step);
                    assert_eq!(launches.len(), 1);
                    assert_eq!(launches[0].args.len(), 17);
                    assert_eq!(step.also.len(), if save_x { 3 } else { 2 });
                }
            }
        }
    }
}

#[test]
fn resid_gate_stack() {
    // Ergo-shaped stack: attn0 -> dense0 -> moe1 -> final norm.
    let (width, rows) = (64usize, 2usize);
    let m = model_of(4, width);
    let [x0, a0, r1, s1, w0, wp0, g0, wf0, ws1, wfp1, gf1, wn] = m.entry(
        EntryKind::Forward,
        [
            row_port(),
            row_port(),
            row_port(),
            row_port(),
            vec_port(),
            vec_port(),
            vec_port(),
            vec_port(),
            vec_port(),
            vec_port(),
            vec_port(),
            vec_port(),
        ],
    );
    let h0 = x0.rms_norm(&Norm::of(w0), 1e-12);
    let x1 = trace_gate(&a0.add(&h0).rms_norm(&Norm::of(wp0), 1e-12), &x0, &g0);
    let f0 = x1.rms_norm(&Norm::of(wf0), 1e-12);
    let moe = r1.add(&f0).add(&s1.rms_norm(&Norm::of(ws1), 1e-12));
    let x2 = trace_gate(&moe.rms_norm(&Norm::of(wfp1), 1e-12), &x1, &gf1);
    let out = x2.rms_norm(&Norm::of(wn), 1e-12);
    let g = m.finish([(Role::Logits, &out)]);
    let inputs = make_inputs(4, 8, rows, width, 505);
    let want = run(&g, &[], 0, &inputs).unwrap();
    for settings in runs() {
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &Device::guess(&settings)).unwrap();
        let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        assert!(!names.contains(&"resid_gate"), "got {names:?}");
        assert!(!names.contains(&"block_add_norm"), "got {names:?}");
        assert!(names.contains(&"norm_add_post_resid_gate_norm_save"));
        assert!(names.contains(&"norm_add_post_resid_gate_norm"));
        let mut exe = open(plan, &settings).unwrap();
        let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
        let got = exe.run(&views).unwrap();
        assert!(max_abs_diff(got[0].floats().unwrap(), want[0].floats().unwrap()) < 1e-4);
    }
}
