//! CUDA DeltaNet WY pipelined fast-path, fallback, and multi-tile parity tests.

use tessera_cuda_kernels as _;
use tessera_kernels as _;

use tessera_gpukit::platform::{Asked, Platform};
use tessera_graph::DimName::{HeadDim, Heads, Hidden, KvHeads, Rows, Seqs};
use tessera_graph::{Bf16, DType, Dim, EntryKind, Graph, Port, Role, TensorType};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Backend, Compute, Device, Limits, Pick, Pins, Settings, Source, lower};
use tessera_run::{Run, open};
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::Model;

fn entry_of(src: &Source) -> &str {
    match src {
        Source::Fixed { entry, .. } => entry,
        Source::Made(_) => "",
    }
}

fn bf16_runs() -> Vec<Settings> {
    runs()
        .into_iter()
        .filter(|s| {
            s.backend == Pick::Gpu(Backend::Cuda) && Device::guess(s).platform.bf16_tile().is_some()
        })
        .collect()
}

fn build_graph(seqs: u64, [h, kh, dk, dv]: [u64; 4], max_rows: u64, bf16: bool) -> Graph {
    let dt = if bf16 { DType::Bf16 } else { DType::F32 };
    let m = Model::new(vec![
        Dim::bounded(Rows, max_rows),
        Dim::fixed(Seqs, seqs),
        Dim::fixed(Heads, h),
        Dim::fixed(KvHeads, kh),
        Dim::fixed(HeadDim, dk),
        Dim::fixed(Hidden, dv),
    ]);
    let p = |role, ty| Port { role, ty };
    let [q, k, v, g, b, sl, ps] = m.entry(
        EntryKind::Step,
        [
            p(Role::Tokens, TensorType::new([Rows, KvHeads, HeadDim], dt)),
            p(Role::Tokens, TensorType::new([Rows, KvHeads, HeadDim], dt)),
            p(Role::Tokens, TensorType::new([Rows, Heads, Hidden], dt)),
            p(Role::Tokens, TensorType::new([Rows, Heads], dt)),
            p(Role::Tokens, TensorType::new([Rows, Heads], dt)),
            p(Role::Slots, TensorType::new([Rows], DType::U32)),
            p(Role::Positions, TensorType::new([Rows], DType::U32)),
        ],
    );
    let st = m.kept(TensorType::new([Seqs, Heads, HeadDim, Hidden], DType::F32));
    let out = m.delta_rows(
        1.0 / (dk as f32).sqrt(),
        &st,
        [&q, &k, &v],
        [&g, &b],
        [&sl, &ps],
    );
    m.finish([(Role::Logits, &out)])
}

fn quant_bf16(t: &Tensor) -> (Tensor, Tensor) {
    let raw = t.floats().unwrap();
    let bytes: Vec<u8> = raw
        .iter()
        .flat_map(|&x| Bf16::from(x).0.to_le_bytes())
        .collect();
    let dev = Tensor::from_bytes(t.shape.clone(), DType::Bf16, &bytes);
    (
        Tensor::f32(t.shape.clone(), dev.view().to_f32().unwrap()),
        dev,
    )
}

fn quant_batch(raw: &[Tensor; 7]) -> ([Tensor; 7], [Tensor; 7]) {
    let (mut rf, mut dv) = (raw.clone(), raw.clone());
    for i in 0..5 {
        let (w, b) = quant_bf16(&raw[i]);
        (rf[i], dv[i]) = (w, b);
    }
    (rf, dv)
}

fn synth(
    [h, kh, dk, dv]: [usize; 4],
    sl: Vec<u32>,
    ps: Vec<u32>,
    seed: u64,
    bf16: bool,
) -> ([Tensor; 7], [Tensor; 7]) {
    let r = sl.len();
    let mut rng = Noise(seed);
    let raw = [
        Tensor::f32(
            vec![r, kh, dk],
            (0..r * kh * dk).map(|_| rng.draw() * 0.1).collect(),
        ),
        Tensor::f32(
            vec![r, kh, dk],
            (0..r * kh * dk).map(|_| rng.draw() * 0.1).collect(),
        ),
        Tensor::f32(
            vec![r, h, dv],
            (0..r * h * dv).map(|_| rng.draw() * 0.2).collect(),
        ),
        Tensor::f32(
            vec![r, h],
            (0..r * h)
                .map(|_| -0.04 - 0.12 * rng.draw().abs())
                .collect(),
        ),
        Tensor::f32(
            vec![r, h],
            (0..r * h).map(|_| 0.06 + 0.08 * rng.draw().abs()).collect(),
        ),
        Tensor::u32(vec![r], sl),
        Tensor::u32(vec![r], ps),
    ];
    if bf16 {
        quant_batch(&raw)
    } else {
        (raw.clone(), raw)
    }
}

fn check_seq(
    g_ref: &Graph,
    g_dev: &Graph,
    dev: &Device,
    settings: &Settings,
    steps: &[(&[Tensor; 7], &[Tensor; 7], &str)],
    [tol, min_cos]: [f32; 2],
    tag: &str,
) {
    let (mut store, mut runner): (Store, Option<Box<dyn Run>>) = (Store::default(), None);
    for (idx, &(rf, dv, entry)) in steps.iter().enumerate() {
        let want = run_kept(g_ref, &[], &mut store, 0, rf).unwrap().remove(0);
        let plan = lower(g_dev, 0, &[(Rows, dv[5].len() as u64)], dev).unwrap();
        assert_eq!(
            entry_of(&plan.steps[0].kernel.source()),
            entry,
            "{tag}[{idx}]"
        );
        let r = match &mut runner {
            Some(ex) => {
                ex.replan(&plan).unwrap();
                ex
            }
            None => runner.insert(open(plan, settings).unwrap()),
        };
        let views: Vec<_> = dv.iter().map(|t| t.view()).collect();
        let got = r.run(&views).unwrap().remove(0).view().to_f32().unwrap();
        let w = want.floats().unwrap();
        assert!(
            got.iter().all(|x| x.is_finite()),
            "{tag}[{idx}]: non-finite"
        );
        let (diff, cos) = (max_abs_diff(&got, w), cosine_f32(&got, w));
        assert!(
            diff < tol && cos > min_cos,
            "{tag}[{idx}]: max_abs={diff:.3e} cos={cos:.7}"
        );
    }
}

/// Static SMEM selection on sm_80+ and sm_75 fallback.
#[test]
fn wy_sm75_smem_selection() {
    let mk = |arch: &str| {
        Device::guess(&Settings::default())
            .on(Platform::new(Asked {
                backend: "cuda",
                arch: arch.into(),
                name: arch.into(),
                driver: String::new(),
                limits: Limits {
                    group_bytes: 48 * 1024,
                    dynamic_group_bytes: 48 * 1024,
                    ..Limits::assumed()
                },
                units: 48,
                bandwidth: 273e9,
                integrated: false,
                memory: 32 << 30,
            }))
            .with_compute(Compute::Bf16)
    };
    let (gb, gf) = (
        build_graph(2, [4, 2, 128, 128], 128, true),
        build_graph(2, [4, 2, 128, 128], 128, false),
    );
    for (arch, wb, wf) in [
        ("sm_75", "cuda_delta_128_bf16", "cuda_delta_128"),
        ("sm_80", "cuda_delta_wy128_bf16", "cuda_delta_wy128_reg32"),
        ("sm_89", "cuda_delta_wy128_bf16", "cuda_delta_wy128_reg32"),
        ("sm_90", "cuda_delta_wy128_bf16", "cuda_delta_wy128_reg32"),
        ("sm_100", "cuda_delta_wy128_bf16", "cuda_delta_wy128_reg32"),
        ("sm_120", "cuda_delta_wy128_bf16", "cuda_delta_wy128_reg32"),
        ("sm_121", "cuda_delta_wy128_bf16", "cuda_delta_wy128_reg32"),
    ] {
        let d = mk(arch);
        assert_eq!(
            entry_of(
                &lower(&gb, 0, &[(Rows, 64)], &d).unwrap().steps[0]
                    .kernel
                    .source()
            ),
            wb
        );
        assert_eq!(
            entry_of(
                &lower(&gf, 0, &[(Rows, 64)], &d).unwrap().steps[0]
                    .kernel
                    .source()
            ),
            wf
        );
    }
}

/// Live parity for mono chunks, duplicates, and width=256.
#[test]
fn wy_mono_dups_multitile() {
    for settings in bf16_runs() {
        let base = Device::guess(&settings).with_compute(Compute::Bf16);
        let dev_b = base.clone().pinned(
            Pins::all(BF16_FORM)
                .activations(BF16_FORM)
                .outputs(BF16_FORM),
        );
        let (gr, gb) = (
            build_graph(2, [4, 2, 128, 128], 128, false),
            build_graph(2, [4, 2, 128, 128], 128, true),
        );

        // Partial and exact 32-row chunk boundaries.
        for (i, rows) in [17usize, 31, 32, 33, 64, 97].into_iter().enumerate() {
            let (rp, dp) = synth(
                [4, 2, 128, 128],
                vec![0; rows],
                (0..rows as u32).collect(),
                100 + i as u64,
                true,
            );
            let (rd, dd) = synth(
                [4, 2, 128, 128],
                vec![0, 0],
                vec![rows as u32, rows as u32 + 1],
                200 + i as u64,
                true,
            );
            let steps = [
                (&rp, &dp, "cuda_delta_wy128_bf16"),
                (&rd, &dd, "cuda_delta_dec128_bf16"),
            ];
            check_seq(
                &gr,
                &gb,
                &dev_b,
                &settings,
                &steps,
                [5e-3, 0.9995],
                &format!("mono_b_r{rows}"),
            );
            check_seq(
                &gr,
                &gb,
                &base,
                &settings,
                &steps,
                [5e-3, 0.9995],
                &format!("mono_m_r{rows}"),
            );
        }

        // Monotonic resume with trailing duplicate positions.
        let (r1, d1) = synth([4, 2, 128, 128], vec![0; 40], (0..40).collect(), 301, true);
        let mut dp: Vec<u32> = (40..77).collect();
        dp.extend([76, 76, 76, 76]);
        let (r2, d2) = synth([4, 2, 128, 128], vec![0; dp.len()], dp, 302, true);
        let (r3, d3) = synth([4, 2, 128, 128], vec![0], vec![77], 303, true);
        check_seq(
            &gr,
            &gb,
            &dev_b,
            &settings,
            &[
                (&r1, &d1, "cuda_delta_wy128_bf16"),
                (&r2, &d2, "cuda_delta_wy128_bf16"),
                (&r3, &d3, "cuda_delta_dec128_bf16"),
            ],
            [5e-3, 0.9995],
            "mono_resume_dup",
        );

        // All-zero duplicate positions on BF16 mono path.
        let (rz, dz) = synth([4, 2, 128, 128], vec![0; 20], vec![0; 20], 304, true);
        check_seq(
            &gr,
            &gb,
            &dev_b,
            &settings,
            &[(&rz, &dz, "cuda_delta_wy128_bf16")],
            [5e-3, 0.9995],
            "mono_zdup",
        );

        // Multi-tile width=256 on BF16 and reg32.
        let (g2r, g2b) = (
            build_graph(2, [4, 2, 128, 256], 96, false),
            build_graph(2, [4, 2, 128, 256], 96, true),
        );
        let (rb, db) = synth([4, 2, 128, 256], vec![0; 70], (0..70).collect(), 401, true);
        let (rbd, dbd) = synth([4, 2, 128, 256], vec![0; 2], vec![70, 71], 402, true);
        check_seq(
            &g2r,
            &g2b,
            &dev_b,
            &settings,
            &[
                (&rb, &db, "cuda_delta_wy128_bf16"),
                (&rbd, &dbd, "cuda_delta_dec128_bf16"),
            ],
            [5e-3, 0.9995],
            "w256_bf16",
        );
        let (rf, df) = synth([4, 2, 128, 256], vec![0; 70], (0..70).collect(), 403, false);
        let (rfd, dfd) = synth([4, 2, 128, 256], vec![0; 2], vec![70, 71], 404, false);
        check_seq(
            &g2r,
            &g2r,
            &base,
            &settings,
            &[
                (&rf, &df, "cuda_delta_wy128_reg32"),
                (&rfd, &dfd, "cuda_delta_dec128"),
            ],
            [2e-4, 0.99999],
            "w256_reg32",
        );
    }
}

/// Pipelined re-staging stays exact after chunk 0 fallback.
#[test]
fn wy_mono_fallback_chunks() {
    for settings in bf16_runs() {
        let base = Device::guess(&settings).with_compute(Compute::Bf16);
        let dev_b = base.clone().pinned(
            Pins::all(BF16_FORM)
                .activations(BF16_FORM)
                .outputs(BF16_FORM),
        );
        let (gr, gb) = (
            build_graph(2, [4, 2, 128, 128], 128, false),
            build_graph(2, [4, 2, 128, 128], 128, true),
        );

        // Four fallback triggers on chunk 0 before valid chunks.
        for (mode, name) in [(0u32, "k64"), (1, "posg"), (2, "b16"), (3, "inv")] {
            let (mut raw, _) = synth(
                [4, 2, 128, 128],
                vec![0; 96],
                (0..96).collect(),
                500 + mode as u64,
                false,
            );
            let (mut k, mut g, mut b) = (
                raw[1].floats().unwrap().to_vec(),
                raw[3].floats().unwrap().to_vec(),
                raw[4].floats().unwrap().to_vec(),
            );
            match mode {
                0 => {
                    k[5 * 2 * 128 + 3] = 65.0;
                    for h in 0..4 {
                        b[5 * 4 + h] = 1e-4;
                    }
                }
                1 => {
                    for h in 0..4 {
                        g[3 * 4 + h] = 0.25;
                    }
                }
                2 => {
                    for x in &mut k[7 * 2 * 128..8 * 2 * 128] {
                        *x *= 0.01;
                    }
                    for h in 0..4 {
                        b[7 * 4 + h] = 17.0;
                    }
                }
                _ => {
                    // Orthogonal k=2*e_r triggers fallback with O(1) state.
                    for r in 0..16 {
                        for kh in 0..2 {
                            for d in 0..128 {
                                k[(r * 2 + kh) * 128 + d] = if d == r { 2.0 } else { 0.0 };
                            }
                        }
                        for h in 0..4 {
                            (g[r * 4 + h], b[r * 4 + h]) = (-0.1, 1.0);
                        }
                    }
                }
            }
            raw[1] = Tensor::f32(raw[1].shape.clone(), k);
            raw[3] = Tensor::f32(raw[3].shape.clone(), g);
            raw[4] = Tensor::f32(raw[4].shape.clone(), b);
            let (rf_b, dv_b) = quant_batch(&raw);
            let (rdb, ddb) = synth([4, 2, 128, 128], vec![0], vec![96], 600 + mode as u64, true);
            let (rdf, ddf) = synth(
                [4, 2, 128, 128],
                vec![0],
                vec![96],
                600 + mode as u64,
                false,
            );
            check_seq(
                &gr,
                &gb,
                &dev_b,
                &settings,
                &[
                    (&rf_b, &dv_b, "cuda_delta_wy128_bf16"),
                    (&rdb, &ddb, "cuda_delta_dec128_bf16"),
                ],
                [1e-2, 0.999],
                &format!("fb_bf16_{name}"),
            );
            check_seq(
                &gr,
                &gr,
                &base,
                &settings,
                &[
                    (&raw, &raw, "cuda_delta_wy128_reg32"),
                    (&rdf, &ddf, "cuda_delta_dec128"),
                ],
                [5e-4, 0.9999],
                &format!("fb_reg32_{name}"),
            );
        }
    }
}
