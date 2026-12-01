//! Selection and live CUDA parity tests for `cuda_gate_down_mxfp8`.

use tessera_cuda_kernels as _;

use tessera_device::module_text;
use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::{Asked, Platform};
use tessera_graph::DimName::{self, Hidden, Rows};
use tessera_graph::{DType, Dim, EntryKind, Graph, PathSeg, Port, Role, TensorType};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{BF16_FORM, named};
use tessera_lower::module::module;
use tessera_lower::{Compute, Device, Limits, Pins, Settings, Site, Source, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::{Linear, Model, Weights};

const SLOTS: DimName = DimName::named("Slots");
const GATE_IN: DimName = DimName::named("GateIn");
const GATE_RANK: DimName = DimName::named("GateRank");

fn gate_down_graph(width: u64, rank: u64, slots: u64, q: u64) -> Graph {
    let mut dims = vec![
        Dim::bounded(Rows, 4096),
        Dim::fixed(Hidden, width),
        Dim::fixed(GATE_IN, width * 2),
        Dim::fixed(GATE_RANK, rank),
    ];
    if slots > 0 {
        dims.push(Dim::fixed(SLOTS, slots));
    }
    let m = Model::new(dims);
    let plain_p = Port {
        role: Role::Tokens,
        ty: TensorType::new([Rows, Hidden], DType::F32),
    };
    let both = if slots > 0 {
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
    let mut path = vec![PathSeg::Field("down".into())];
    let w = Linear::declare(&m, &mut path, &[GATE_IN.into(), GATE_RANK.into()]);
    let out = both.reshape([Rows, GATE_IN]).matmul(&w);
    m.finish([(Role::Logits, &out)])
}

fn gate_down_unequal_graph(w_a: u64, w_b: u64, rank: u64) -> Graph {
    let dim_a = DimName::named("GateA");
    let dim_b = DimName::named("GateB");
    let m = Model::new(vec![
        Dim::bounded(Rows, 4096),
        Dim::fixed(dim_a, w_a),
        Dim::fixed(dim_b, w_b),
        Dim::fixed(GATE_IN, w_a + w_b),
        Dim::fixed(GATE_RANK, rank),
    ]);
    let pa = Port {
        role: Role::Tokens,
        ty: TensorType::new([Rows, dim_a], DType::F32),
    };
    let pb = Port {
        role: Role::Tokens,
        ty: TensorType::new([Rows, dim_b], DType::F32),
    };
    let [h, msg] = m.entry(EntryKind::Step, [pa, pb]);
    let both = h.rms(1e-6).concat(&msg.rms(1e-6));
    let mut path = vec![PathSeg::Field("down".into())];
    let w = Linear::declare(&m, &mut path, &[GATE_IN.into(), GATE_RANK.into()]);
    let out = both.reshape([Rows, GATE_IN]).matmul(&w);
    m.finish([(Role::Logits, &out)])
}

fn cuda_plat(arch: &str, name: &str, units: usize) -> Platform {
    Platform::new(Asked {
        backend: "cuda",
        arch: arch.into(),
        name: name.into(),
        driver: String::new(),
        limits: Limits {
            group_bytes: 96 * 1024,
            ..Limits::assumed()
        },
        units,
        bandwidth: 1792e9,
        integrated: arch == "sm_121",
        memory: 32 << 30,
    })
}

#[test]
fn cuda_gate_down_selection() {
    let src = module_text(module("kernels/gate_down", tessera_lower::Backend::Cuda).unwrap());
    for entry in [
        "cuda_gatedown_f32_b4n16",
        "cuda_gatedown_mx8_b8n16",
        "cuda_gatedown_mx8_b16n64",
    ] {
        assert!(src.contains(entry), "missing {entry}");
    }
    let mxfp8 = named("mxfp8").expect("mxfp8 form");
    let dev_5090_exact = Device::guess(&Settings::default())
        .on(cuda_plat("sm_120", "NVIDIA GeForce RTX 5090", 170))
        .pinned(Pins::all(mxfp8));
    let dev_5090 = dev_5090_exact.clone().with_compute(Compute::Bf16);
    let dev_89 = Device::guess(&Settings::default())
        .on(cuda_plat("sm_89", "NVIDIA GeForce RTX 4090", 128))
        .pinned(Pins::all(mxfp8))
        .with_compute(Compute::Bf16);

    let not_fused = |p: &tessera_lower::Plan| {
        p.steps
            .iter()
            .all(|s| s.kernel.name() != "cuda_gate_down_mxfp8")
    };
    for (rows, width, rank, slots, q, want_entry) in [
        (1u64, 2304u64, 64u64, 0u64, 0u64, "cuda_gatedown_f32_b4n16"),
        (8, 2304, 64, 4, 3, "cuda_gatedown_f32_b4n16"),
        (16, 128, 64, 0, 0, "cuda_gatedown_f32_b4n16"),
        (48, 2304, 64, 4, 1, "cuda_gatedown_mx8_b8n16"),
        (128, 2304, 64, 0, 0, "cuda_gatedown_mx8_b16n64"),
        (2048, 2304, 64, 4, 2, "cuda_gatedown_mx8_b16n64"),
    ] {
        let g = gate_down_graph(width, rank, slots, q);
        let plan = lower(&g, 0, &[(Rows, rows)], &dev_5090).unwrap();
        assert_eq!(plan.steps.len(), 1, "rows={rows} slots={slots}");
        assert_eq!(plan.steps[0].kernel.name(), "cuda_gate_down_mxfp8");
        let Source::Fixed { entry, .. } = plan.steps[0].kernel.source() else {
            panic!("expected fixed source");
        };
        assert_eq!(entry, want_entry, "rows={rows}");
        assert!(not_fused(
            &lower(&g, 0, &[(Rows, rows)], &dev_5090_exact).unwrap()
        ));
        assert!(not_fused(&lower(&g, 0, &[(Rows, rows)], &dev_89).unwrap()));
    }

    // Non-256-aligned K stays on F32 small-row or declines fusion.
    let g_un16 = gate_down_unequal_graph(256, 384, 64);
    let plan_un16 = lower(&g_un16, 0, &[(Rows, 16)], &dev_5090).unwrap();
    assert_eq!(plan_un16.steps.len(), 1);
    assert_eq!(plan_un16.steps[0].kernel.name(), "cuda_gate_down_mxfp8");
    let Source::Fixed { entry, .. } = plan_un16.steps[0].kernel.source() else {
        panic!("expected fixed source");
    };
    assert_eq!(entry, "cuda_gatedown_f32_b4n16");

    let g_un128 = gate_down_unequal_graph(128, 512, 64);
    assert!(not_fused(
        &lower(&g_un128, 0, &[(Rows, 128)], &dev_5090).unwrap()
    ));

    // Overridden RMS warp tree declines fusion to match parent.
    let mut dev_w1 = dev_5090.clone();
    dev_w1.knobs.parse("pair_rms_concat:warps=1").unwrap();
    let g_w1 = gate_down_graph(2304, 64, 0, 0);
    assert!(not_fused(&lower(&g_w1, 0, &[(Rows, 1)], &dev_w1).unwrap()));
    let mut dev_lw1 = dev_5090.clone();
    dev_lw1.knobs.parse("lane_norm:warps=1").unwrap();
    assert!(not_fused(
        &lower(&g_un128, 0, &[(Rows, 1)], &dev_lw1).unwrap()
    ));

    // Ambiguous equal-width schedule (rows=9, w=512) declines fusion.
    let dev_bar = dev_5090
        .clone()
        .without("pair_lane_rms")
        .without("pair_block_rms");
    let g_amb = gate_down_graph(512, 64, 0, 0);
    assert!(not_fused(
        &lower(&g_amb, 0, &[(Rows, 9)], &dev_bar).unwrap()
    ));

    // Non-F32 Site::Norm pin declines fusion to preserve rounding.
    let dev_nbf = dev_bar.pinned(Pins::all(mxfp8).site(Site::Norm, BF16_FORM));
    assert!(not_fused(
        &lower(&g_amb, 0, &[(Rows, 1)], &dev_nbf).unwrap()
    ));
}

#[test]
fn cuda_gate_down_parity() {
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let mxfp8 = named("mxfp8").expect("mxfp8 form");
    let probe = lower(
        &gate_down_graph(256, 64, 0, 0),
        0,
        &[(Rows, 8)],
        &Device::guess(&settings)
            .pinned(Pins::all(mxfp8))
            .with_compute(Compute::Bf16),
    )
    .unwrap();
    let platform = open(probe, &settings).unwrap().platform();
    if platform.mxfp8_tile().is_none() {
        return;
    }
    let dev = Device::guess(&settings)
        .on(platform)
        .pinned(Pins::all(mxfp8))
        .with_compute(Compute::Bf16);
    let mut rng = Noise(0x6A7E_D001);
    let draw = |shape: Vec<usize>, r: &mut Noise| -> Tensor {
        let n: usize = shape.iter().product();
        Tensor::f32(shape, (0..n).map(|_| r.draw() * 0.5).collect())
    };
    for (rows, width, rank, slots, q) in [
        (1usize, 2304usize, 64usize, 0usize, 0usize),
        (5, 2304, 64, 4, 3),
        (16, 2304, 64, 4, 1),
        (37, 2304, 64, 0, 0),
        (129, 2304, 64, 4, 2),
        (256, 2304, 64, 0, 0),
    ] {
        let g = gate_down_graph(width as u64, rank as u64, slots as u64, q as u64);
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        assert_eq!(plan.steps.len(), 1);
        assert_eq!(plan.steps[0].kernel.name(), "cuda_gate_down_mxfp8");
        let second = if slots > 0 {
            draw(vec![rows, slots, width], &mut rng)
        } else {
            draw(vec![rows, width], &mut rng)
        };
        let inputs = vec![draw(vec![rows, width], &mut rng), second];
        let raw_w: Vec<f32> = (0..(rank * width * 2)).map(|_| rng.draw() * 0.5).collect();
        let w = Tensor::f32(vec![rank, width * 2], mxfp8.roundtrip(&raw_w));
        let want = run(&g, std::slice::from_ref(&w), 0, &inputs).unwrap();
        let mut runner = open(plan, &settings).unwrap();
        runner.load(0, w.view()).unwrap();
        let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
        let got = runner.run(&views).unwrap().remove(0);
        let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
        let diff = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
        assert!(
            cos >= 0.995 && diff < 2.0,
            "gate_down rows={rows} w={width} n={rank} slots={slots}: cos={cos:.6} diff={diff:.3e}"
        );
    }

    // Pre-dot RMS normalization stays finite when A * W overflows.
    let g_ext = gate_down_graph(128, 16, 0, 0);
    let plan_ext = lower(&g_ext, 0, &[(Rows, 1)], &dev).unwrap();
    assert_eq!(plan_ext.steps.len(), 1);
    assert_eq!(plan_ext.steps[0].kernel.name(), "cuda_gate_down_mxfp8");
    let a_ext = Tensor::f32(vec![1, 128], vec![4096.0f32; 128]);
    let b_ext = Tensor::f32(vec![1, 128], vec![0.0f32; 128]);
    let half_fill = |val: f32| {
        let mut raw = vec![0.0f32; 16 * 256];
        for r in 0..16 {
            raw[r * 256..r * 256 + 128].fill(val);
        }
        Tensor::f32(vec![16, 256], mxfp8.roundtrip(&raw))
    };
    let w_ext = half_fill(2.0f32.powi(110));
    let want_ext = run(
        &g_ext,
        std::slice::from_ref(&w_ext),
        0,
        &[a_ext.clone(), b_ext.clone()],
    )
    .unwrap();
    let mut runner_ext = open(plan_ext, &settings).unwrap();
    runner_ext.load(0, w_ext.view()).unwrap();
    let got_ext = runner_ext
        .run(&[a_ext.view(), b_ext.view()])
        .unwrap()
        .remove(0);
    for (&g, &w) in got_ext
        .floats()
        .unwrap()
        .iter()
        .zip(want_ext[0].floats().unwrap())
    {
        let rel = (g - w).abs() / w.abs().max(1.0);
        assert!(
            g.is_finite() && rel < 1e-4,
            "extreme mismatch: {g:e} vs {w:e}"
        );
    }

    // Overflowing FP32 squares match unfused pair_lane_rms.
    let a_ovf = Tensor::f32(vec![1, 128], vec![2.0f32.powi(70); 128]);
    let w_ones = half_fill(1.0);
    runner_ext.load(0, w_ones.view()).unwrap();
    let got_ovf = runner_ext
        .run(&[a_ovf.view(), b_ext.view()])
        .unwrap()
        .remove(0);
    assert!(got_ovf.floats().unwrap().iter().all(|&g| g == 0.0));

    // Extreme sibling row leaves ordinary row bit-identical.
    let g_mix = gate_down_graph(256, 64, 0, 0);
    let mut raw_mix = vec![0.0f32; 64 * 512];
    raw_mix[0] = 2.0f32.powi(20);
    raw_mix[1] = -2.0f32.powi(20);
    let w_mix = Tensor::f32(vec![64, 512], mxfp8.roundtrip(&raw_mix));

    let mut raw_sel0 = vec![0.0f32; 64 * 512];
    raw_sel0[0] = 1.0;
    let w_sel0 = Tensor::f32(vec![64, 512], mxfp8.roundtrip(&raw_sel0));

    let mut raw_col_ord = vec![0.0f32; 64 * 512];
    for col in 1..64 {
        raw_col_ord[col * 512] = 2.0f32.powi(20);
        raw_col_ord[col * 512 + 1] = -2.0f32.powi(20);
    }
    let w_col_ord = Tensor::f32(vec![64, 512], mxfp8.roundtrip(&raw_col_ord));
    let mut raw_col_mix = raw_col_ord;
    raw_col_mix[0] = 2.0f32.powi(110);
    let w_col_mix = Tensor::f32(vec![64, 512], mxfp8.roundtrip(&raw_col_mix));

    for (rows, want_entry) in [
        (2usize, "cuda_gatedown_f32_b4n16"),
        (16usize, "cuda_gatedown_mx8_b8n16"),
        (128usize, "cuda_gatedown_mx8_b16n64"),
    ] {
        let plan_mix = lower(&g_mix, 0, &[(Rows, rows as u64)], &dev).unwrap();
        assert_eq!(plan_mix.steps.len(), 1);
        let Source::Fixed { entry, .. } = plan_mix.steps[0].kernel.source() else {
            panic!("expected fixed source");
        };
        assert_eq!(entry, want_entry);
        let mut runner_mix = open(plan_mix, &settings).unwrap();
        runner_mix.load(0, w_mix.view()).unwrap();

        let mut a_ord = vec![1.0f32; rows * 256];
        a_ord[1] = 1.0 + 1.0 / 32.0;
        let b_zero = Tensor::f32(vec![rows, 256], vec![0.0f32; rows * 256]);
        let a_ord_t = Tensor::f32(vec![rows, 256], a_ord.clone());
        let got_ord = runner_mix
            .run(&[a_ord_t.view(), b_zero.view()])
            .unwrap()
            .remove(0);

        // Small-row F32 path preserves exact cancellation.
        if rows <= 8 {
            let want_ord = run(
                &g_mix,
                std::slice::from_ref(&w_mix),
                0,
                &[a_ord_t.clone(), b_zero.clone()],
            )
            .unwrap();
            let got0 = got_ord.floats().unwrap()[0];
            let want0 = want_ord[0].floats().unwrap()[0];
            let rel = (got0 - want0).abs() / want0.abs().max(1.0);
            assert!(
                rel < 1e-4,
                "small-row exact mismatch rows={rows}: got={got0:e} want={want0:e}"
            );
        }

        let mut a_mixed = a_ord.clone();
        for c in 0..256 {
            a_mixed[256 + c] = 2.0f32.powi(44);
        }
        let got_mixed = runner_mix
            .run(&[Tensor::f32(vec![rows, 256], a_mixed).view(), b_zero.view()])
            .unwrap()
            .remove(0);

        let ord_r0 = &got_ord.floats().unwrap()[..64];
        let mix_r0 = &got_mixed.floats().unwrap()[..64];
        for (c, (&o, &m)) in ord_r0.iter().zip(mix_r0.iter()).enumerate() {
            assert_eq!(
                o.to_bits(),
                m.to_bits(),
                "cross-row leakage rows={rows} col={c}: ord={o:e} mixed={m:e}"
            );
        }
        let mix_r1 = &got_mixed.floats().unwrap()[64..128];
        for (c, &v) in mix_r1.iter().enumerate() {
            assert_eq!(v, 0.0, "extreme sibling row rows={rows} col={c}: got={v:e}");
        }

        // Lane-tree RMS overflow matches pair_lane_rms.
        let mut a_tree = vec![2.0f32.powi(50); rows * 256];
        for r in 0..rows {
            a_tree[r * 256] = (2.0f32.powi(64)).next_down();
        }
        runner_mix.load(0, w_sel0.view()).unwrap();
        let got_tree = runner_mix
            .run(&[Tensor::f32(vec![rows, 256], a_tree).view(), b_zero.view()])
            .unwrap()
            .remove(0);
        for r in 0..rows {
            let v = got_tree.floats().unwrap()[r * 64];
            assert_eq!(v, 0.0, "rms tree overflow rows={rows} r={r}: got={v:e}");
        }

        // Extreme weight column leaves ordinary columns bit-identical.
        runner_mix.load(0, w_col_ord.view()).unwrap();
        let got_c_ord = runner_mix
            .run(&[a_ord_t.view(), b_zero.view()])
            .unwrap()
            .remove(0);
        runner_mix.load(0, w_col_mix.view()).unwrap();
        let got_c_mix = runner_mix
            .run(&[a_ord_t.view(), b_zero.view()])
            .unwrap()
            .remove(0);
        let want_c_mix = run(
            &g_mix,
            std::slice::from_ref(&w_col_mix),
            0,
            &[a_ord_t, b_zero],
        )
        .unwrap();
        let g_ord = got_c_ord.floats().unwrap();
        let g_mix_c = got_c_mix.floats().unwrap();
        let w_mix_c = want_c_mix[0].floats().unwrap();
        for r in 0..rows {
            let v0 = g_mix_c[r * 64];
            let w0 = w_mix_c[r * 64];
            let rel = (v0 - w0).abs() / w0.abs().max(1.0);
            assert!(
                v0.is_finite() && rel < 1e-4,
                "extreme col0 rows={rows} r={r}: got={v0:e} want={w0:e}"
            );
            for c in 1..64 {
                let idx = r * 64 + c;
                assert_eq!(
                    g_ord[idx].to_bits(),
                    g_mix_c[idx].to_bits(),
                    "cross-col leakage rows={rows} r={r} col={c}: ord={:e} mix={:e}",
                    g_ord[idx],
                    g_mix_c[idx]
                );
            }
        }
    }

    let parent_dev = dev.clone().without("cuda_gate_down_mxfp8");
    let exec = |plan, w: &Tensor, a: &Tensor, b: &Tensor| -> Vec<f32> {
        let mut eng = open(plan, &settings).unwrap();
        eng.load(0, w.view()).unwrap();
        eng.run(&[a.view(), b.view()]).unwrap()[0]
            .floats()
            .unwrap()
            .to_vec()
    };
    let unfused = |p: &tessera_lower::Plan| {
        p.steps
            .iter()
            .all(|s| s.kernel.name() != "cuda_gate_down_mxfp8")
    };

    // Unequal-width K % 256 != 0 preserves exact FP32 cancellation.
    let g_un = gate_down_unequal_graph(256, 384, 64);
    let plan_un = lower(&g_un, 0, &[(Rows, 16)], &dev).unwrap();
    let plan_un_p = lower(&g_un, 0, &[(Rows, 16)], &parent_dev).unwrap();
    assert_eq!(plan_un.steps.len(), 1);
    assert!(unfused(&plan_un_p), "unequal parent plan must be unfused");
    let Source::Fixed { entry, .. } = plan_un.steps[0].kernel.source() else {
        panic!("expected fixed source");
    };
    assert_eq!(entry, "cuda_gatedown_f32_b4n16");
    let mut a_un = vec![0.0f32; 16 * 256];
    for r in 0..16 {
        a_un[r * 256] = 1.0;
        a_un[r * 256 + 1] = 1.0 + 1.0 / 32.0;
    }
    let a_un_t = Tensor::f32(vec![16, 256], a_un);
    let b_un_t = Tensor::f32(vec![16, 384], vec![0.0f32; 16 * 384]);
    let mut raw_un = vec![0.0f32; 64 * 640];
    raw_un[0] = 1.0;
    raw_un[1] = -1.0;
    let w_un = Tensor::f32(vec![64, 640], mxfp8.roundtrip(&raw_un));
    let got_un = exec(plan_un, &w_un, &a_un_t, &b_un_t);
    let want_un = exec(plan_un_p, &w_un, &a_un_t, &b_un_t);
    for r in 0..16 {
        let (g0, w0) = (got_un[r * 64], want_un[r * 64]);
        assert!(
            (g0 - w0).abs() < 1e-4 && g0.abs() > 0.1,
            "unequal cancellation r={r}: got={g0:e} want={w0:e}"
        );
    }

    // Wide-row RMS overflow matches 8-warp pair_block_rms parent.
    let g_wide = gate_down_graph(2304, 64, 0, 0);
    let plan_wide = lower(&g_wide, 0, &[(Rows, 1)], &dev).unwrap();
    let plan_wide_p = lower(&g_wide, 0, &[(Rows, 1)], &parent_dev).unwrap();
    assert_eq!(plan_wide.steps.len(), 1);
    assert_eq!(plan_wide.steps[0].kernel.name(), "cuda_gate_down_mxfp8");
    assert!(unfused(&plan_wide_p), "wide parent plan must be unfused");
    let mut a_wide = vec![0.0f32; 2304];
    a_wide[0] = (2.0f32.powi(64)).next_down();
    for j in 1..18 {
        a_wide[128 * j] = 1.25 * 2.0f32.powi(51);
    }
    let a_wide_t = Tensor::f32(vec![1, 2304], a_wide);
    let b_wide_t = Tensor::f32(vec![1, 2304], vec![0.0f32; 2304]);
    let mut raw_wide = vec![0.0f32; 64 * 4608];
    raw_wide[0] = 1.0;
    let w_wide = Tensor::f32(vec![64, 4608], mxfp8.roundtrip(&raw_wide));
    let g0 = exec(plan_wide, &w_wide, &a_wide_t, &b_wide_t)[0];
    let w0 = exec(plan_wide_p, &w_wide, &a_wide_t, &b_wide_t)[0];
    assert_eq!(g0.to_bits(), w0.to_bits());
    assert_eq!(g0, 0.0);

    let chk_declined = |g: &Graph, rows: u64, d: &Device, w: &Tensor, a: &Tensor, b: &Tensor| {
        let p = lower(g, 0, &[(Rows, rows)], d).unwrap();
        let pp = lower(
            g,
            0,
            &[(Rows, rows)],
            &d.clone().without("cuda_gate_down_mxfp8"),
        )
        .unwrap();
        assert!(unfused(&p));
        let (gv, wv) = (exec(p, w, a, b)[0], exec(pp, w, a, b)[0]);
        assert_eq!(gv.to_bits(), wv.to_bits());
        gv
    };

    // Tuned pair_rms_concat:warps=1 declines fusion and matches parent.
    let mut dev_w1 = dev.clone();
    dev_w1.knobs.parse("pair_rms_concat:warps=1").unwrap();
    let gw1 = chk_declined(&g_wide, 1, &dev_w1, &w_wide, &a_wide_t, &b_wide_t);
    assert!((gw1 - 48.0).abs() < 1e-4);

    // Barred pair_rms at (9, 512+512) declines and matches 8-warp.
    let dev_bar = dev
        .clone()
        .without("pair_lane_rms")
        .without("pair_block_rms");
    let g_bar = gate_down_graph(512, 64, 0, 0);
    let mut a_bar = vec![0.0f32; 9 * 512];
    a_bar[0] = (2.0f32.powi(64)).next_down();
    for l in [1usize, 2, 4, 8, 16] {
        a_bar[128 + 4 * l] = 1.25 * 2.0f32.powi(51);
    }
    let a_bar_t = Tensor::f32(vec![9, 512], a_bar);
    let b_bar_t = Tensor::f32(vec![9, 512], vec![0.0f32; 9 * 512]);
    let mut raw_bar = vec![0.0f32; 64 * 1024];
    raw_bar[0] = 1.0;
    let w_bar = Tensor::f32(vec![64, 1024], mxfp8.roundtrip(&raw_bar));
    assert_eq!(
        chk_declined(&g_bar, 9, &dev_bar, &w_bar, &a_bar_t, &b_bar_t),
        0.0
    );

    // Site::Norm=BF16 declines fusion and preserves BF16 norm rounding.
    let dev_nbf16 = dev_bar.pinned(Pins::all(mxfp8).site(Site::Norm, BF16_FORM));
    let mut a_nbf = vec![1.0f32; 512];
    a_nbf[1] = 1.0 + 2.0f32.powi(-10);
    let a_nbf_t = Tensor::f32(vec![1, 512], a_nbf);
    let b_nbf_t = Tensor::f32(vec![1, 512], vec![0.0f32; 512]);
    let mut raw_nbf = vec![0.0f32; 64 * 1024];
    (raw_nbf[0], raw_nbf[1]) = (1024.0, -1024.0);
    let w_nbf = Tensor::f32(vec![64, 1024], mxfp8.roundtrip(&raw_nbf));
    assert_eq!(
        chk_declined(&g_bar, 1, &dev_nbf16, &w_nbf, &a_nbf_t, &b_nbf_t),
        0.0
    );
}
