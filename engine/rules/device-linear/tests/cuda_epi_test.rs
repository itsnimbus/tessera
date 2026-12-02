//! CUDA sigmoid/tanh, gated epilogue, and 128x128 BF16 matmul tests.

mod common;

use common::cuda_platform;
use tessera_device_linear as _;
use tessera_graph::{Act, Dim, DimName::Rows, Graph, Stage};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Device, Limits, Pins, Platform, Site, Weight, lower};
use tessera_run::open;
use tessera_testkit::graphs::{linear, with_bf16_x, with_stage};
use tessera_testkit::{Noise, cosine_f32, x_pair};

fn gated_graph(k: u64, n: u64, act: Option<Act>, gated: bool) -> Graph {
    let base = linear(&[Dim::bounded(Rows, 4096)], k, n);
    let Some(act) = act else { return base };
    let g = with_stage(base, Stage::Act(act), None);
    let ty = g.nodes[g.entries[0].outputs[0].node.0 as usize].ty.clone();
    match gated {
        true => with_stage(g, Stage::Mul, Some(ty)),
        false => g,
    }
}

#[test]
fn cuda_epi_selection() {
    let mut cuda = Platform::host(Limits {
        group_bytes: 48 * 1024,
        dynamic_group_bytes: 99 * 1024,
        ..Limits::assumed()
    });
    (cuda.backend, cuda.arch, cuda.name) = ("cuda".into(), "sm_120".into(), "RTX PRO 6000".into());
    (cuda.units, cuda.bandwidth) = (188, 1792e9);
    let pins = Pins::default().pin("w", BF16_FORM);
    let dev = Device::default().on(cuda.clone()).pinned(pins.clone());
    let (sig, tan) = (Act::Sigmoid, Act::Tanh);
    let check_epi = |k, n, m, act, gated| {
        let w = match m {
            1 => "fast_gemv_bf16",
            _ => "fast_mm_bf16",
        };
        let plan = lower(&gated_graph(k, n, Some(act), gated), 0, &[(Rows, m)], &dev).unwrap();
        let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        assert!(names[0].starts_with(w) && !names.iter().any(|nm| nm.starts_with("map")));
    };
    for m in [1, 4, 64] {
        check_epi(2304, 3072, m, sig, true);
        check_epi(2304, 128, m, sig, false);
    }
    check_epi(1024, 64, 1, sig, true);
    for gated in [true, false] {
        check_epi(256, 2304, 1, tan, gated);
        check_epi(64, 2304, if gated { 4 } else { 64 }, tan, gated);
    }
    (cuda.limits.group_bytes, cuda.limits.dynamic_group_bytes) = (32 * 1024, 0);
    let sdev = Device::default().on(cuda).pinned(pins);
    let big = "tessera_mm_bf128x128";
    let (wide, tall) = ("tessera_mm_bf128", "tessera_mm_bf64");
    let check_ent = |k, n, m, act, g, xb, d, want| {
        let b = gated_graph(k, n, act, g);
        let gr = if xb { with_bf16_x(b) } else { b };
        assert_eq!(
            lower(&gr, 0, &[(Rows, m)], d).unwrap().steps[0]
                .kernel
                .source()
                .entry(),
            want
        );
    };
    check_ent(320, 10240, 4096, Some(sig), true, true, &dev, big);
    check_ent(2560, 6144, 4096, None, false, true, &dev, big);
    check_ent(2560, 6144, 4096, None, false, false, &dev, wide);
    check_ent(256, 256, 2048, None, false, true, &dev, wide);
    check_ent(512, 4304, 192, None, false, true, &dev, wide);
    check_ent(512, 256, 4096, None, false, true, &sdev, tall);
    for n in [256, 336, 480] {
        check_ent(256, n, 4096, None, false, true, &dev, big);
        check_ent(256, n, 4096, None, false, false, &dev, tall);
    }
}

#[test]
fn cuda_epi_gpu_parity() {
    let Some((set, plat)) = cuda_platform() else {
        return;
    };
    let mut rng = Noise(0xC0DA_E110);
    let (sig, tan, big) = (
        Some(Act::Sigmoid),
        Some(Act::Tanh),
        Some("tessera_mm_bf128x128"),
    );
    let mut check = |k, n, m, act, gated, (xb, yb), we: Option<&str>| {
        let base = gated_graph(k, n, act, gated);
        let g = match xb {
            true => with_bf16_x(base.clone()),
            false => base.clone(),
        };
        let mut pins = Pins::default().pin("w", BF16_FORM);
        if yb {
            pins = pins.site(Site::Matmul, BF16_FORM).outputs(BF16_FORM);
        }
        let dev = Device::default().on(plat.clone()).pinned(pins);
        let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
        if let Some(w) = we {
            assert_eq!(plan.steps[0].kernel.source().entry(), w, "{k}x{n}x{m}");
        }
        let wf: Vec<f32> = (0..(n * k) as usize).map(|_| rng.draw() * 0.25).collect();
        let wr = BF16_FORM.pack(&wf);
        let rw = vec![Tensor::f32(
            vec![n as usize, k as usize],
            BF16_FORM.unpack_all(&wr),
        )];
        let (xr, xg) = x_pair(m as usize, k as usize, xb, &mut rng);
        let (mut ri, mut gi) = (vec![xr], vec![xg]);
        if gated {
            let ov: Vec<f32> = (0..(m * n) as usize).map(|_| rng.draw() * 0.5).collect();
            let o = Tensor::f32(vec![m as usize, n as usize], ov);
            ri.push(o.clone());
            gi.push(o);
        }
        let want = run(&base, &rw, 0, &ri).unwrap();
        let mut exe = open(plan, &set).unwrap();
        exe.load_weight(0, &Weight::Packed(BF16_FORM, wr)).unwrap();
        let views: Vec<_> = gi.iter().map(Tensor::view).collect();
        let got = exe.run(&views).unwrap();
        let wv = want[0].floats().unwrap();
        let rv = match yb {
            true => BF16_FORM.roundtrip(wv),
            false => wv.to_vec(),
        };
        assert!(
            cosine_f32(got[0].floats().unwrap(), &rv) > 0.9999,
            "{k}x{n}x{m}"
        );
    };
    let ff = (false, false);
    for m in [1, 4, 64] {
        check(2304, 128, m, sig, false, ff, None);
    }
    for m in [1, 4] {
        check(2304, 3072, m, sig, true, ff, None);
    }
    for k in [2304, 256] {
        check(k, 24, 8, sig, false, ff, None);
    }
    for g in [true, false] {
        check(256, 512, 1, tan, g, ff, None);
        check(64, 256, if g { 4 } else { 64 }, tan, g, ff, None);
    }
    check(1024, 64, 1, sig, true, ff, None);
    check(256, 512, 64, sig, true, ff, None);
    check(16, 1024, 768, None, false, (true, false), big);
    check(32, 1024, 768, sig, true, (true, true), big);
    check(48, 768, 1024, None, false, (false, true), None);
    check(48, 1024, 768, None, false, (true, true), big);
    check(96, 1280, 773, None, false, (true, false), big);
    check(160, 1040, 773, None, false, (true, true), big);
    check(192, 1040, 773, sig, true, (true, true), big);
    check(208, 1280, 1024, None, false, (true, true), big);
    check(320, 2048, 513, sig, true, (true, false), big);
    check(512, 1408, 2048, None, false, (true, true), big);

    // Multi-strip serpentine swizzle parity for M-strip and N-strip.
    let sp = Pins::default()
        .pin("w", BF16_FORM)
        .site(Site::Matmul, BF16_FORM)
        .outputs(BF16_FORM);
    let sdev = Device::default().on(plat).pinned(sp);
    for (k, n, m) in [(6144usize, 1152usize, 1157usize), (6144, 1168, 1152)] {
        let g = with_bf16_x(gated_graph(k as u64, n as u64, None, false));
        let plan = lower(&g, 0, &[(Rows, m as u64)], &sdev).unwrap();
        assert_eq!(plan.steps[0].kernel.source().entry(), big.unwrap());
        let wr = BF16_FORM.pack(&(0..n * k).map(|_| rng.draw() * 0.25).collect::<Vec<_>>());
        let (wu, (xr, xg)) = (BF16_FORM.unpack_all(&wr), x_pair(m, k, true, &mut rng));
        let mut exe = open(plan, &set).unwrap();
        exe.load_weight(0, &Weight::Packed(BF16_FORM, wr)).unwrap();
        let got = exe.run(&[xg.view()]).unwrap();
        let (xu, gv) = (xr.floats().unwrap(), got[0].floats().unwrap());
        let (mut gs, mut ws) = (Vec::new(), Vec::new());
        for (by, bx) in
            (0..m.div_ceil(128)).flat_map(|by| (0..n.div_ceil(128)).map(move |bx| (by, bx)))
        {
            let (r, c) = ((by * 128 + 37).min(m - 1), (bx * 128 + 53).min(n - 1));
            gs.push(gv[r * n + c]);
            ws.push((0..k).map(|t| xu[r * k + t] * wu[c * k + t]).sum::<f32>());
        }
        assert!(
            cosine_f32(&gs, &BF16_FORM.roundtrip(&ws)) > 0.9999,
            "{k}x{n}x{m}"
        );
    }
}
