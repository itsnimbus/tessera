//! Selection and live CUDA parity tests for `cuda_mm_bf16_narrow`.

use tessera_cuda_kernels as _;
use tessera_linear as _;

use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::{Asked, Platform};
use tessera_graph::DimName::{self, Hidden, Rows};
use tessera_graph::{Act, DType, Dim, EntryKind, Graph, PathSeg, Port, Role, TensorType};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Compute, Device, Limits, Pins, Settings, Source, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{Linear, Model, Weights};

const OUT: DimName = DimName::named("Out");

#[derive(Clone, Copy)]
enum Epi {
    Plain,
    Scale(f32),
    Silu,
    Sigmoid,
    HcInject,
    Tanh,
    Relu,
    Bias,
    Residual,
}

fn cuda_plat(arch: &str, name: &str, units: usize, bw_gbs: f64) -> Platform {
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
        bandwidth: bw_gbs * 1e9,
        integrated: arch.starts_with("sm_121"),
        memory: 32 << 30,
    })
}

fn live_cuda() -> Option<(Settings, Device)> {
    if picked() != Some(Backend::Cuda) {
        return None;
    }
    let settings = runs()
        .into_iter()
        .find(|s| s.gpu() == Some(Backend::Cuda))?;
    let probe = lower(
        &narrow_graph(64, 4, Epi::Plain, false),
        0,
        &[(Rows, 2)],
        &Device::guess(&settings).pinned(Pins::all(BF16_FORM)),
    )
    .unwrap();
    let platform = open(probe, &settings).unwrap().platform();
    let dev = Device::guess(&settings).on(platform);
    Some((settings, dev))
}

fn narrow_graph(k: u64, n: u64, epi: Epi, prep_act: bool) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, 4096),
        Dim::fixed(Hidden, k),
        Dim::fixed(OUT, n),
    ]);
    let x_port = Port {
        role: Role::Tokens,
        ty: TensorType::new([Rows, Hidden], DType::F32),
    };
    let mut path = vec![PathSeg::Field("w".into())];
    let w = Linear::declare(&m, &mut path, &[Hidden.into(), OUT.into()]);
    let out = match epi {
        Epi::Bias => {
            let b_port = Port {
                role: Role::Tokens,
                ty: TensorType::new([OUT], DType::F32),
            };
            let [x, b] = m.entry(EntryKind::Step, [x_port, b_port]);
            let x = if prep_act { x.scale(1.0) } else { x };
            let b = if prep_act { b.scale(1.0) } else { b };
            x.matmul(&w).add(&b)
        }
        Epi::Residual => {
            let r_port = Port {
                role: Role::Tokens,
                ty: TensorType::new([Rows, OUT], DType::F32),
            };
            let [x, r] = m.entry(EntryKind::Step, [x_port, r_port]);
            let x = if prep_act { x.scale(1.0) } else { x };
            let r = if prep_act { r.rms(1e-6) } else { r };
            x.matmul(&w).add(&r)
        }
        _ => {
            let [x] = m.entry(EntryKind::Step, [x_port]);
            let x = if prep_act { x.scale(1.0) } else { x };
            let mm = x.matmul(&w);
            match epi {
                Epi::Plain => mm,
                Epi::Scale(s) => mm.scale(s),
                Epi::Silu => mm.scale(0.5).act(Act::Silu),
                Epi::Sigmoid => mm.act(Act::Sigmoid),
                Epi::HcInject => mm.scale(0.25).act(Act::Sigmoid).scale(2.0),
                Epi::Tanh => mm.act(Act::Tanh),
                Epi::Relu => mm.act(Act::Relu),
                Epi::Bias | Epi::Residual => unreachable!(),
            }
        }
    };
    m.finish([(Role::Logits, &out)])
}

fn multi_consumer_graph(k: u64, n: u64) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, 256),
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
    let sig = mm.act(Act::Sigmoid);
    m.finish([(Role::Logits, &mm), (Role::Logits, &sig)])
}

fn entry_of(plan: &tessera_lower::Plan) -> Option<&str> {
    plan.steps.iter().find_map(|s| {
        if s.kernel.name() == "cuda_mm_bf16_narrow" {
            match s.kernel.source() {
                Source::Fixed { entry, .. } => Some(entry),
                _ => None,
            }
        } else {
            None
        }
    })
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na == 0.0 && nb == 0.0 {
        1.0
    } else {
        dot / (na.sqrt() * nb.sqrt())
    }
}

fn quant_bf16(v: f32) -> f32 {
    let bits = v.to_bits();
    let round = ((bits >> 16) & 1) + 0x7fff;
    f32::from_bits(bits.wrapping_add(round) & 0xffff_0000)
}

fn to_f32_vec(t: &Tensor) -> Vec<f32> {
    if let Ok(fs) = t.floats() {
        return fs.to_vec();
    }
    let raw = t.bytes();
    raw.as_chunks::<2>()
        .0
        .iter()
        .map(|&[lo, hi]| f32::from_bits(u32::from(u16::from_le_bytes([lo, hi])) << 16))
        .collect()
}

fn pins_combo(x_bf16: bool, y_bf16: bool) -> Pins {
    let mut p = Pins::all(BF16_FORM);
    if x_bf16 {
        p = p.activations(BF16_FORM);
    }
    if y_bf16 {
        p = p.outputs(BF16_FORM);
    }
    p
}

#[test]
fn narrow_selection_and_rejections() {
    let gb10 = cuda_plat("sm_121a", "NVIDIA GB10", 48, 251.0);
    let rtx = cuda_plat("sm_120a", "NVIDIA RTX 5090", 170, 1792.0);
    for plat in [gb10, rtx] {
        for compute in [Compute::Exact, Compute::Bf16] {
            let base = Device::guess(&Settings::default())
                .on(plat.clone())
                .with_compute(compute);
            let dev = base.clone().pinned(Pins::all(BF16_FORM));

            // Small-M selects elem entry in a single step.
            for (rows, n, k, epi) in [
                (2u64, 1u64, 2560u64, Epi::Sigmoid),
                (4, 4, 10240, Epi::HcInject),
                (8, 4, 10240, Epi::HcInject),
                (16, 1, 2560, Epi::Sigmoid),
                (32, 16, 256, Epi::Plain),
                (8, 7, 512, Epi::Bias),
                (8, 5, 512, Epi::Residual),
            ] {
                let g = narrow_graph(k, n, epi, false);
                let plan = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
                assert_eq!(plan.steps.len(), 1, "small-M {rows}x{n}x{k}");
                assert_eq!(
                    entry_of(&plan),
                    Some("cuda_mm_bf16_narrow_elem_f32_f32"),
                    "small-M entry {rows}x{n}x{k}"
                );
            }

            // Large-M selects row4 (n<=4) or row16 (5<=n<=16).
            let g_inj = narrow_graph(10240, 4, Epi::HcInject, false);
            let p_inj = lower(&g_inj, 0, &[(Rows, 2048)], &dev).unwrap();
            assert_eq!(p_inj.steps.len(), 1);
            assert_eq!(entry_of(&p_inj), Some("cuda_mm_bf16_narrow_row4_f32_f32"));

            let g_n16 = narrow_graph(2560, 16, Epi::Plain, false);
            let p_n16 = lower(&g_n16, 0, &[(Rows, 64)], &dev).unwrap();
            assert_eq!(p_n16.steps.len(), 1);
            assert_eq!(entry_of(&p_n16), Some("cuda_mm_bf16_narrow_row16_f32_f32"));

            // All four F32/BF16 I/O combos pick matching entries.
            for (xb, yb, suf) in [
                (false, false, "f32_f32"),
                (false, true, "f32_bf16"),
                (true, false, "bf16_f32"),
                (true, true, "bf16_bf16"),
            ] {
                let g_io = narrow_graph(10240, 4, Epi::HcInject, xb);
                let d = base.clone().pinned(pins_combo(xb, yb));
                let plan = lower(&g_io, 0, &[(Rows, 2048)], &d).unwrap();
                let want = format!("cuda_mm_bf16_narrow_row4_{suf}");
                assert_eq!(entry_of(&plan), Some(want.as_str()));
            }

            // Reject m=1, n>16, small/unaligned k, and F32 weights.
            let p_m1 = lower(&g_inj, 0, &[(Rows, 1)], &dev).unwrap();
            assert_eq!(entry_of(&p_m1), None, "m=1 must stay with GEMV");

            for (k, n, why) in [(2560u64, 17u64, "n>16"), (56, 4, "k<64"), (68, 4, "k%8!=0")] {
                let g = narrow_graph(k, n, Epi::Plain, false);
                let plan = lower(&g, 0, &[(Rows, 8)], &dev).unwrap();
                assert_eq!(entry_of(&plan), None, "must skip {why}");
            }

            let dev_f32w = base.clone().pinned(Pins::all(F32_FORM));
            let p_f32w = lower(&g_inj, 0, &[(Rows, 8)], &dev_f32w).unwrap();
            assert_eq!(entry_of(&p_f32w), None, "f32 weight must skip");

            // Multi-consumer matmul does not swallow the root node.
            let g_mc = multi_consumer_graph(256, 4);
            let p_mc = lower(&g_mc, 0, &[(Rows, 8)], &dev).unwrap();
            assert_eq!(p_mc.steps.len(), 2, "must keep both outputs");
            assert_eq!(entry_of(&p_mc), Some("cuda_mm_bf16_narrow_elem_f32_f32"));
        }
    }
}

fn check_case(
    settings: &Settings,
    base: &Device,
    dims: [usize; 3],
    epi: Epi,
    io: [bool; 2],
    rng: &mut Noise,
) {
    let [rows, k, n] = dims;
    let [xb, yb] = io;
    let g = narrow_graph(k as u64, n as u64, epi, xb);
    let dev = base.clone().pinned(pins_combo(xb, yb));
    let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
    let kind = if rows <= 32 {
        "elem"
    } else if n <= 4 {
        "row4"
    } else {
        "row16"
    };
    let suf = match (xb, yb) {
        (false, false) => "f32_f32",
        (false, true) => "f32_bf16",
        (true, false) => "bf16_f32",
        (true, true) => "bf16_bf16",
    };
    let want_entry = format!("cuda_mm_bf16_narrow_{kind}_{suf}");
    let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
    assert_eq!(
        entry_of(&plan),
        Some(want_entry.as_str()),
        "narrow entry {rows}x{n}x{k} got {names:?}"
    );

    let draw = |shape: Vec<usize>, r: &mut Noise, scale: f32, as_bf16: bool| -> Tensor {
        let len: usize = shape.iter().product();
        let vals: Vec<f32> = (0..len)
            .map(|_| {
                let v = r.draw() * scale;
                if as_bf16 { quant_bf16(v) } else { v }
            })
            .collect();
        Tensor::f32(shape, vals)
    };

    let scale = (k as f32).sqrt().recip();
    let x = draw(vec![rows, k], rng, 0.5, xb);
    let w = draw(vec![n, k], rng, scale, true);
    let mut inputs = vec![x];
    match epi {
        Epi::Bias => inputs.push(draw(vec![n], rng, 0.25, xb)),
        Epi::Residual => inputs.push(draw(vec![rows, n], rng, 0.25, xb)),
        _ => {}
    }
    let want = run(&g, std::slice::from_ref(&w), 0, &inputs).unwrap();
    let want_f = want[0].floats().unwrap();

    let mut runner = open(plan, settings).unwrap();
    runner.load(0, w.view()).unwrap();
    let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
    let got = runner.run(&views).unwrap();
    let got_f = to_f32_vec(&got[0]);

    let diff = max_abs_diff(&got_f, want_f);
    let cos = cosine(&got_f, want_f);
    let bf16_mid = yb || xb;
    let tol = if bf16_mid { 1.5e-2 } else { 2e-5 };
    let cos_min = if bf16_mid { 0.9999 } else { 0.999999 };
    assert!(
        diff <= tol && cos >= cos_min,
        "parity fail rows={rows} n={n} k={k} xb={xb} yb={yb} diff={diff:.3e} cos={cos:.7}"
    );
}

#[test]
fn narrow_live_cuda_parity() {
    let Some((settings, base)) = live_cuda() else {
        return;
    };
    let mut rng = Noise(4242);
    for (rows, n, k, epi) in [
        (2, 1, 64, Epi::Plain),
        (4, 4, 10240, Epi::HcInject),
        (8, 4, 10240, Epi::HcInject),
        (16, 1, 2560, Epi::Sigmoid),
        (32, 13, 264, Epi::Silu),
        (33, 3, 264, Epi::HcInject),
        (64, 7, 512, Epi::Tanh),
        (129, 16, 2560, Epi::Relu),
        (2048, 4, 10240, Epi::HcInject),
        (2048, 1, 2560, Epi::Sigmoid),
        (8, 5, 256, Epi::Scale(0.125)),
        (8, 6, 256, Epi::Bias),
        (65, 9, 256, Epi::Bias),
        (8, 4, 1024, Epi::Residual),
        (65, 11, 1024, Epi::Residual),
    ] {
        for (xb, yb) in [(false, false), (false, true), (true, false), (true, true)] {
            check_case(&settings, &base, [rows, k, n], epi, [xb, yb], &mut rng);
        }
    }
}

#[test]
fn narrow_live_fp32_range() {
    let Some((settings, base)) = live_cuda() else {
        return;
    };
    let dev = base
        .with_compute(Compute::Exact)
        .pinned(Pins::all(BF16_FORM));

    // Exact FP32 range survives without BF16 truncation.
    let g_plain = narrow_graph(64, 4, Epi::Plain, false);
    for rows in [4usize, 64usize] {
        let plan = lower(&g_plain, 0, &[(Rows, rows as u64)], &dev).unwrap();
        assert!(entry_of(&plan).is_some());
        let mut x_vals = vec![0.0f32; rows * 64];
        let mut w_vals = vec![0.0f32; 4 * 64];
        for r in 0..rows {
            x_vals[r * 64] = 131072.0f32;
            x_vals[r * 64 + 1] = 2.0f32.powi(-25);
            x_vals[r * 64 + 2] = 1.0e38f32;
            x_vals[r * 64 + 3] = -1.0f32;
        }
        w_vals[0] = 1.0;
        w_vals[1] = 1.0;
        w_vals[64 + 1] = 1.0;
        w_vals[2 * 64] = 1.0;
        w_vals[2 * 64 + 3] = 1.0;
        w_vals[3 * 64 + 2] = 1.0;
        let x = Tensor::f32(vec![rows, 64], x_vals);
        let w = Tensor::f32(vec![4, 64], w_vals);
        let want = run(
            &g_plain,
            std::slice::from_ref(&w),
            0,
            std::slice::from_ref(&x),
        )
        .unwrap();
        let mut runner = open(plan, &settings).unwrap();
        runner.load(0, w.view()).unwrap();
        let got = runner.run(&[x.view()]).unwrap();
        let g = got[0].floats().unwrap();
        let e = want[0].floats().unwrap();
        for (idx, (&gv, &ev)) in g.iter().zip(e.iter()).enumerate() {
            assert_eq!(
                gv.to_bits(),
                ev.to_bits(),
                "bit mismatch rows={rows} idx={idx}"
            );
        }
    }

    // Extreme activations (+-1e38) must stay finite with zero NaN.
    for epi in [Epi::HcInject, Epi::Sigmoid, Epi::Silu, Epi::Tanh, Epi::Relu] {
        let g = narrow_graph(64, 4, epi, false);
        let plan = lower(&g, 0, &[(Rows, 4)], &dev).unwrap();
        assert!(entry_of(&plan).is_some());
        let mut x_vals = vec![0.0f32; 4 * 64];
        for r in 0..4 {
            x_vals[r * 64] = if r % 2 == 0 { 1.0e38 } else { -1.0e38 };
        }
        let mut w_vals = vec![0.0f32; 4 * 64];
        for c in 0..4 {
            w_vals[c * 64] = 1.0;
        }
        let x = Tensor::f32(vec![4, 64], x_vals);
        let w = Tensor::f32(vec![4, 64], w_vals);
        let mut runner = open(plan, &settings).unwrap();
        runner.load(0, w.view()).unwrap();
        let got = runner.run(&[x.view()]).unwrap();
        for &v in got[0].floats().unwrap() {
            assert!(!v.is_nan(), "NaN produced for extreme +/-1e38 input");
        }
    }
}

#[test]
fn narrow_live_bf16_round() {
    let Some((settings, base)) = live_cuda() else {
        return;
    };
    let dev = base
        .with_compute(Compute::Exact)
        .pinned(Pins::all(BF16_FORM).activations(BF16_FORM));

    // BF16 intermediates before F32 output must match exact boundary rounding.
    let g = narrow_graph(64, 4, Epi::HcInject, false);
    for rows in [4usize, 40usize] {
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        assert_eq!(plan.steps.len(), 1);
        let want_entry = if rows <= 32 {
            "cuda_mm_bf16_narrow_elem_f32_f32"
        } else {
            "cuda_mm_bf16_narrow_row4_f32_f32"
        };
        assert_eq!(entry_of(&plan), Some(want_entry));

        let mut x_vals = vec![0.0f32; rows * 64];
        let mut w_vals = vec![0.0f32; 4 * 64];
        for r in 0..rows {
            for k in 0..64 {
                x_vals[r * 64 + k] = ((r * 7 + k * 3) as f32 * 0.017).sin();
            }
        }
        for c in 0..4 {
            for k in 0..64 {
                w_vals[c * 64 + k] = quant_bf16(((c * 13 + k * 5) as f32 * 0.031).cos() * 0.25);
            }
        }
        let mut want = vec![0.0f32; rows * 4];
        for r in 0..rows {
            for c in 0..4 {
                let mut s = 0.0f32;
                for k in 0..64 {
                    s = w_vals[c * 64 + k].mul_add(x_vals[r * 64 + k], s);
                }
                let s = quant_bf16(s);
                let t = quant_bf16(0.25 * s);
                let v = quant_bf16(1.0 / (1.0 + (-t).exp()));
                want[r * 4 + c] = 2.0 * v;
            }
        }
        let x = Tensor::f32(vec![rows, 64], x_vals);
        let w = Tensor::f32(vec![4, 64], w_vals);
        let mut runner = open(plan, &settings).unwrap();
        runner.load(0, w.view()).unwrap();
        let got = runner.run(&[x.view()]).unwrap();
        let got_f = got[0].floats().unwrap();
        let diff = max_abs_diff(got_f, &want);
        let cos = cosine(got_f, &want);
        assert!(
            diff <= 1e-6 && cos >= 0.9999999,
            "bf16 intermediate rounding rows={rows} diff={diff:.3e} cos={cos:.7}"
        );
    }
}
