//! CUDA selection and parity tests for `pmul1x-f16` and half-width trellis.

use tessera_cuda_rocm_trellis as _;
use tessera_device_linear as _;
use tessera_gpukit::backend::Backend;
use tessera_graph::DimName::Rows;
use tessera_graph::{
    Act, Composite, DType, Dim, DimExpr, Node, NodeId, Op, PathSeg, Region, Row, Select, Stage,
    TensorType,
};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{Weight, named};
use tessera_lower::{
    Compute, Device, Knobs, Limits, Pick, Pins, Platform, Recipe, Scoped, Settings, Source, lower,
};
use tessera_mem::trellis::{self, Codebook, form_for_half, packed};
use tessera_run::open;
use tessera_run_device::testing::{host, runs};
use tessera_testkit::graphs::{linear, picked_trellis, turned};
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

const EXPERTS: usize = 8;
const TOP_K: usize = 4;
const INP: usize = 256;
const OUT: usize = 256;

fn gpu_platform(
    backend: &str,
    arch: &str,
    units: usize,
    bandwidth: f64,
    group_bytes: usize,
    dynamic_group_bytes: usize,
    mx8: bool,
) -> Platform {
    let mut plat = Platform::host(Limits {
        group_bytes,
        dynamic_group_bytes,
        ..Limits::assumed()
    });
    plat.backend = backend.into();
    plat.arch = arch.into();
    plat.name = format!("{backend} {arch}");
    plat.units = units;
    plat.bandwidth = bandwidth;
    if mx8 {
        plat.row.as_mut().unwrap().mxfp8_tile = Some([16, 8, 32]);
    }
    plat
}

fn cuda_sm120() -> Platform {
    gpu_platform("cuda", "sm_120", 188, 1792e9, 48 * 1024, 99 * 1024, true)
}

fn rocm_gfx942() -> Platform {
    gpu_platform("rocm", "gfx942", 304, 5300e9, 64 * 1024, 64 * 1024, false)
}

fn check_cuda_select(
    g: &tessera_graph::Graph,
    fnames: &[&str],
    rows: u64,
    rule: &str,
    prefix: &str,
    need_fp16: bool,
) {
    let cuda = cuda_sm120();
    for fname in fnames {
        let form = named(fname).unwrap();
        let dev = Device::default()
            .on(cuda.clone())
            .with_compute(Compute::Bf16)
            .pinned(Pins::default().pin("w", form));
        let plan = lower(g, 0, &[(Rows, rows)], &dev).unwrap();
        let step = plan
            .steps
            .iter()
            .rfind(|s| s.rule == rule)
            .unwrap_or_else(|| panic!("{fname} rows={rows} missed {rule}"));
        let Source::Fixed { text, entry } = step.kernel.source() else {
            panic!("{fname}: expected fixed kernel");
        };
        assert!(entry.starts_with(prefix), "{fname}: got {entry}");
        if need_fp16 {
            let src = text[Backend::Cuda];
            assert!(
                src.contains("#define DTR_FORCE_FP16 1"),
                "{fname} rows={rows} missing DTR_FORCE_FP16"
            );
        }
    }
}

fn check_rocm_fallback(g: &tessera_graph::Graph, fnames: &[&str], rules: &[&str], prefix: &str) {
    let rocm = rocm_gfx942();
    for fname in fnames {
        let form = named(fname).unwrap();
        let dev = Device::default()
            .on(rocm.clone())
            .pinned(Pins::default().pin("w", form));
        let plan = lower(g, 0, &[(Rows, 1)], &dev).unwrap();
        for step in &plan.steps {
            for rule in rules {
                assert_ne!(step.rule, *rule, "rocm {fname} hit {rule}");
            }
            if let Source::Fixed { entry, .. } = step.kernel.source() {
                assert!(!entry.starts_with(prefix), "rocm {fname} hit {entry}");
            }
        }
    }
}

fn check_cuda_exact_declined(g: &tessera_graph::Graph, fnames: &[&str], rows: u64) {
    let cuda = cuda_sm120();
    for fname in fnames {
        let form = named(fname).unwrap();
        let dev = Device::default()
            .on(cuda.clone())
            .with_compute(Compute::Exact)
            .pinned(Pins::default().pin("w", form));
        let plan = lower(g, 0, &[(Rows, rows)], &dev).unwrap();
        for step in &plan.steps {
            assert_ne!(
                step.rule, "trellis_mma",
                "exact {fname} rows={rows} hit mma"
            );
            if let Source::Fixed { entry, .. } = step.kernel.source() {
                assert!(
                    !entry.starts_with("dtr_"),
                    "exact {fname} rows={rows} hit {entry}"
                );
            }
        }
    }
}

#[test]
fn dense_pmul1x_cuda_select() {
    let g = linear(&[Dim::bounded(Rows, 64)], 256, 256);
    let fnames = [
        "trellis_k1p5_pmul1x_f16",
        "trellis_k2_pmul1x_f16",
        "trellis_k2p5_pmul1x_f16",
        "trellis_k3_pmul1x_f16",
        "trellis_k4_pmul1x_f16",
        "trellis_k1p5_pmcgx",
        "trellis_k2p5_pmcgx",
    ];
    check_cuda_select(&g, &fnames, 4, "trellis_mma", "dtr_k2_gen", false);
    check_cuda_select(&g, &fnames, 32, "trellis_mma", "dtr_pre_pm", true);
    check_cuda_exact_declined(&g, &fnames, 4);
    check_cuda_exact_declined(&g, &fnames, 32);
    check_rocm_fallback(&g, &fnames, &["trellis_mma", "trellis_turned"], "rocm_");
}

#[test]
fn picked_pmul1x_cuda_select() {
    let g = picked_trellis([128, 8, 2304, 1152], true, true, 0);
    let fnames = [
        "trellis_k1p5_pmul1x_f16",
        "trellis_k2_pmul1x_f16",
        "trellis_k2p5_pmul1x_f16",
        "trellis_k3_pmul1x_f16",
        "trellis_k4_pmul1x_f16",
        "trellis_mix_pmul1x_f16",
        "trellis_k1p5_pmcgx",
        "trellis_k2p5_pmcgx",
    ];
    check_cuda_select(&g, &fnames, 1, "picked_trellis", "ptr_k2_gen", false);
    check_cuda_select(&g, &fnames, 128, "picked_trellis", "ptr_pf", false);
    check_cuda_select(&g, &fnames, 512, "picked_trellis_prefill", "ptr_pre", true);
    check_rocm_fallback(
        &g,
        &fnames,
        &["picked_trellis", "picked_trellis_prefill"],
        "rocm_",
    );
}

#[test]
fn half_width_codegen_parity() {
    let g = linear(&[Dim::bounded(Rows, 16)], 128, 128);
    let mut draws = Noise(17);
    let x = Tensor::f32(vec![4, 128], (0..4 * 128).map(|_| draws.draw()).collect());
    let native = Settings {
        backend: Pick::Cpu,
        ..host()
    };
    for (k2, book) in [
        (3u32, Codebook::Pmcgx),
        (5, Codebook::Pmcgx),
        (3, Codebook::Pmul1xF16),
        (5, Codebook::Pmul1xF16),
    ] {
        let form = form_for_half(k2, book).unwrap();
        let load = named(form.name()).unwrap();
        let mut s = 13u32 + k2 * 31;
        let codes: Vec<u8> = (0..128 * 128 * k2 as usize / 16)
            .map(|_| {
                s = s.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                (s >> 16) as u8
            })
            .collect();
        let bytes = packed(128, 128, 1, &codes);
        let w_f32 = form.unpack_all(&bytes);
        let xf = x.floats().unwrap();
        let mut want = vec![0.0f32; 4 * 128];
        for r in 0..4 {
            for c in 0..128 {
                let mut acc = 0.0f32;
                for i in 0..128 {
                    acc += xf[r * 128 + i] * w_f32[c * 128 + i];
                }
                want[r * 128 + c] = acc;
            }
        }
        assert!(want.iter().all(|v| v.is_finite()));
        let weight = Weight::Packed(load, bytes);
        for target in runs().into_iter().chain([native.clone()]) {
            let mut dev = Device::guess(&target)
                .with_compute(Compute::Exact)
                .pinned(Pins::default().pin("w", load));
            // Keep coded weights on host instead of widening.
            if dev.platform.backend == Platform::HOST {
                dev.platform.host_memory = 0;
            }
            let plan = lower(&g, 0, &[(Rows, 4)], &dev).unwrap();
            assert_eq!(plan.weights[0].slot.form.name(), form.name());
            let mut runner = open(plan, &target).unwrap();
            runner.load_weight(0, &weight).unwrap();
            let got = runner
                .run(&[x.view()])
                .unwrap()
                .remove(0)
                .floats()
                .unwrap()
                .to_vec();
            assert_eq!(got.len(), want.len());
            assert!(
                got.iter().all(|v| v.is_finite()),
                "{} {:?}: non-finite",
                form.name(),
                target.backend
            );
            let off = max_abs_diff(&got, &want);
            let cos = cosine_f32(&got, &want);
            let (max_off, min_cos) = if target.gpu() == Some(Backend::Cuda) {
                (2e-2, 0.9999)
            } else {
                (1e-4, 0.999999)
            };
            assert!(
                off < max_off,
                "{} {:?}: off={off:e}",
                form.name(),
                target.backend
            );
            assert!(
                cos > min_cos,
                "{} {:?}: cos={cos}",
                form.name(),
                target.backend
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_dense_check(
    target: &Settings,
    g: &tessera_graph::Graph,
    load: &'static dyn tessera_lower::form::Load,
    weight: &Weight,
    w_f32: &[f32],
    x_data: Vec<f32>,
    m: usize,
    inp: usize,
    out: usize,
    compute: Compute,
    want_mma: bool,
    max_off: f32,
    min_cos: f32,
) {
    let mut want = vec![0.0f32; m * out];
    for r in 0..m {
        for c in 0..out {
            let mut acc = 0.0f32;
            for i in 0..inp {
                acc += x_data[r * inp + i] * w_f32[c * inp + i];
            }
            want[r * out + c] = acc;
        }
    }
    let x = Tensor::f32(vec![m, inp], x_data);
    let dev = Device::guess(target)
        .with_compute(compute)
        .pinned(Pins::default().pin("w", load));
    let plan = lower(g, 0, &[(Rows, m as u64)], &dev).unwrap();
    let hit_mma = plan.steps.iter().any(|s| s.rule == "trellis_mma");
    assert_eq!(hit_mma, want_mma, "{} m={m} mma={hit_mma}", load.name());
    let mut runner = open(plan, target).unwrap();
    runner.load_weight(0, weight).unwrap();
    let got = runner
        .run(&[x.view()])
        .unwrap()
        .remove(0)
        .floats()
        .unwrap()
        .to_vec();
    assert!(
        got.iter().all(|v| v.is_finite()),
        "{} m={m}: inf/nan",
        load.name()
    );
    let off = max_abs_diff(&got, &want);
    let cos = cosine_f32(&got, &want);
    assert!(off < max_off, "{} m={m}: off={off:e}", load.name());
    assert!(cos > min_cos, "{} m={m}: cos={cos}", load.name());
}

fn make_dense_weight(
    draws: &mut Noise,
    inp: usize,
    out: usize,
    k2: u32,
    book: Codebook,
) -> (&'static dyn tessera_lower::form::Load, Vec<f32>, Weight) {
    let form = form_for_half(k2, book).unwrap();
    let load = named(form.name()).unwrap();
    let codes: Vec<u8> = (0..inp * out * k2 as usize / 16)
        .map(|_| (draws.word() & 0xFF) as u8)
        .collect();
    let bytes = packed(inp, out, 1, &codes);
    let w_f32 = form.unpack_all(&bytes);
    (load, w_f32, Weight::Packed(load, bytes))
}

#[test]
fn dense_pmul1x_exact_overflow() {
    let Some(target) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let g = linear(&[Dim::bounded(Rows, 64)], 128, 128);
    let mut draws = Noise(0xE1AC_7001);
    for (k2, book) in [(3u32, Codebook::Pmul1xF16), (5, Codebook::Pmcgx)] {
        let (load, w_f32, weight) = make_dense_weight(&mut draws, 128, 128, k2, book);
        for m in [4usize, 32] {
            let mut x_data: Vec<f32> = (0..m * 128).map(|_| draws.draw()).collect();
            x_data[0] = 65536.0;
            run_dense_check(
                &target,
                &g,
                load,
                &weight,
                &w_f32,
                x_data,
                m,
                128,
                128,
                Compute::Exact,
                false,
                2e-1,
                0.999999,
            );
        }
    }
}

#[test]
fn dense_pmul1x_cuda_parity() {
    let Some(target) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let g = linear(&[Dim::bounded(Rows, 64)], INP as u64, OUT as u64);
    let mut draws = Noise(0x5A17_004B);
    let cases = [
        (3u32, Codebook::Pmul1xF16),
        (4, Codebook::Pmul1xF16),
        (5, Codebook::Pmul1xF16),
        (6, Codebook::Pmul1xF16),
        (8, Codebook::Pmul1xF16),
        (3, Codebook::Pmcgx),
        (5, Codebook::Pmcgx),
    ];
    for (k2, book) in cases {
        let (load, w_f32, weight) = make_dense_weight(&mut draws, INP, OUT, k2, book);
        for m in [4usize, 32, 37] {
            let x_data: Vec<f32> = (0..m * INP).map(|_| draws.draw() * 0.5).collect();
            run_dense_check(
                &target,
                &g,
                load,
                &weight,
                &w_f32,
                x_data,
                m,
                INP,
                OUT,
                Compute::Bf16,
                true,
                5e-2,
                0.9999,
            );
        }
    }
}

fn make_picked_fixture(
    rng: &mut Noise,
    inp: usize,
    out_d: usize,
    form: &'static dyn tessera_lower::form::Load,
    widths: Option<&[u32]>,
    k2: u32,
) -> (Vec<Tensor>, [Tensor; 2], Weight) {
    let bytes = if let Some(ws) = widths {
        let (mut buf, offs) = trellis::alloc_mixed(inp, out_d, 1, ws);
        for (&off, &k) in offs.iter().zip(ws) {
            let end = off + inp * out_d * k as usize / 8;
            buf[off..end].fill_with(|| (rng.word() & 0xFF) as u8);
        }
        buf
    } else {
        let entries: Vec<u8> = (0..EXPERTS * out_d * inp * k2 as usize / 16)
            .map(|_| (rng.word() & 0xFF) as u8)
            .collect();
        packed(inp, out_d, 1, &entries)
    };
    let mut ref_w = vec![Tensor::f32(
        vec![EXPERTS, out_d, inp],
        form.unpack_all(&bytes),
    )];
    let extra = [
        Tensor::f32(
            vec![EXPERTS, inp],
            (0..EXPERTS * inp).map(|_| rng.draw() * 0.5).collect(),
        ),
        Tensor::f32(
            vec![EXPERTS, out_d],
            (0..EXPERTS * out_d).map(|_| rng.draw() * 0.5).collect(),
        ),
    ];
    ref_w.extend(extra.iter().cloned());
    (ref_w, extra, Weight::Packed(form, bytes))
}

#[test]
fn picked_pmul1x_cuda_parity() {
    let Some(target) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let mut rng = Noise(0xC0DA_4B01);
    let mix_w = [2u32, 4, 3, 2, 4, 3, 2, 3];
    let cases: [(&str, Option<&[u32]>, u32); 7] = [
        ("trellis_k1p5_pmul1x_f16", None, 3),
        ("trellis_k2_pmul1x_f16", None, 4),
        ("trellis_k2p5_pmul1x_f16", None, 5),
        ("trellis_k4_pmul1x_f16", None, 8),
        ("trellis_k1p5_pmcgx", None, 3),
        ("trellis_k2p5_pmcgx", None, 5),
        ("trellis_mix_pmul1x_f16", Some(&mix_w[..]), 0),
    ];
    for (fname, widths, k2) in cases {
        let g = picked_trellis([EXPERTS, TOP_K, INP, OUT].map(|d| d as u64), true, true, 0);
        let form = named(fname).unwrap();
        let (ref_w, extra, packed_w) = make_picked_fixture(&mut rng, INP, OUT, form, widths, k2);
        for (m, want_rule) in [(4usize, "picked_trellis"), (37, "picked_trellis")] {
            let ids: Vec<u32> = (0..m * TOP_K).map(|i| (i % EXPERTS) as u32).collect();
            let inputs = vec![
                Tensor::f32(
                    vec![m, INP],
                    (0..m * INP).map(|_| rng.draw() * 0.5).collect(),
                ),
                Tensor::u32(vec![m, TOP_K], ids),
            ];
            let want = run(&g, &ref_w, 0, &inputs).unwrap();
            let dev = Device::guess(&target)
                .with_compute(Compute::Bf16)
                .pinned(Pins::default().pin("w", form));
            let plan = lower(&g, 0, &[(Rows, m as u64)], &dev).unwrap();
            assert!(
                plan.steps.iter().any(|s| s.rule == want_rule),
                "{fname} m={m} missed {want_rule}"
            );
            let mut runner = open(plan, &target).unwrap();
            runner.load_weight(0, &packed_w).unwrap();
            for (idx, w) in extra.iter().enumerate() {
                runner.load((idx + 1) as u32, w.view()).unwrap();
            }
            let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
            let got = runner.run(&views).unwrap().remove(0);
            let gf = got.floats().unwrap();
            let wf = want[0].floats().unwrap();
            assert!(
                gf.iter().all(|v| v.is_finite()),
                "{fname} m={m}: non-finite"
            );
            let off = max_abs_diff(gf, wf);
            let cos = cosine_f32(gf, wf);
            assert!(off < 5e-2, "{fname} m={m}: off={off:e}");
            assert!(cos > 0.9999, "{fname} m={m}: cos={cos}");
        }
    }
}

fn check_picked_prefill(bm: u64) {
    let Some(target) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let probe = lower(
        &linear(&[Dim::bounded(Rows, 64)], 64, 64),
        0,
        &[(Rows, 1)],
        &Device::guess(&target),
    )
    .unwrap();
    let platform = open(probe, &target).unwrap().platform();
    if platform.row.as_ref().and_then(|r| r.mxfp8_tile).is_none() {
        return;
    }
    let mut rng = Noise(0xC0DA_4B02 + bm);
    let (inp, out_d, m) = (256usize, 256usize, 73usize);
    let mix_w = [2u32, 4, 3, 2, 4, 3, 2, 3];
    let cases: [(&str, Option<&[u32]>, u32); 4] = [
        ("trellis_k1p5_pmul1x_f16", None, 3),
        ("trellis_k4_pmul1x_f16", None, 8),
        ("trellis_k2p5_pmcgx", None, 5),
        ("trellis_mix_pmul1x_f16", Some(&mix_w[..]), 0),
    ];
    for (fname, widths, k2) in cases {
        let g = picked_trellis(
            [EXPERTS, TOP_K, inp, out_d].map(|d| d as u64),
            true,
            true,
            0,
        );
        let form = named(fname).unwrap();
        let (ref_w, extra, packed_w) = make_picked_fixture(&mut rng, inp, out_d, form, widths, k2);
        let ids: Vec<u32> = (0..m * TOP_K).map(|i| (i % EXPERTS) as u32).collect();
        let inputs = vec![
            Tensor::f32(
                vec![m, inp],
                (0..m * inp).map(|_| rng.draw() * 0.5).collect(),
            ),
            Tensor::u32(vec![m, TOP_K], ids),
        ];
        let want = run(&g, &ref_w, 0, &inputs).unwrap();
        let mut shape = Knobs::default();
        shape.set("picked_trellis:pre_bm", bm).unwrap();
        let recipe = Recipe {
            pins: Pins::default().pin("w", form),
            compute: Compute::Bf16,
            shape,
            favor: Some("picked_trellis_prefill".into()),
            require_favored: true,
            ..Recipe::default()
        };
        let dev = Device::default().on(platform.clone()).with(&recipe);
        let plan = lower(&g, 0, &[(Rows, m as u64)], &dev).unwrap();
        let rules: Vec<&str> = plan.steps.iter().map(|s| s.rule).collect();
        assert!(
            rules.contains(&"picked_trellis_prefill"),
            "{fname} bm={bm} m={m} missed picked_trellis_prefill: {rules:?}"
        );
        let mut runner = open(plan, &target).unwrap();
        runner.load_weight(0, &packed_w).unwrap();
        for (idx, w) in extra.iter().enumerate() {
            runner.load((idx + 1) as u32, w.view()).unwrap();
        }
        let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
        let got = runner.run(&views).unwrap().remove(0);
        let gf = got.floats().unwrap();
        let wf = want[0].floats().unwrap();
        assert!(
            gf.iter().all(|v| v.is_finite()),
            "{fname} bm={bm}: non-finite"
        );
        let off = max_abs_diff(gf, wf);
        let cos = cosine_f32(gf, wf);
        assert!(off < 5e-2, "{fname} bm={bm} m={m}: off={off:e}");
        assert!(cos > 0.9999, "{fname} bm={bm} m={m}: cos={cos}");
    }
}

#[test]
fn picked_pmul1x_pre8_parity() {
    check_picked_prefill(64);
}

#[test]
fn picked_pmul1x_pre16_parity() {
    check_picked_prefill(128);
}

#[test]
fn rotated_scoped_exact_declined() {
    let mut g = turned(&[Dim::bounded(Rows, 64)]);
    let i = g.nodes.iter().position(|n| n.op == Op::Matmul).unwrap() as u32;
    let (a, b) = (NodeId(i), NodeId(i + 1));
    g.regions.push(Region {
        kind: Composite::Layer,
        start: a,
        end: b,
        inputs: g.reads(a, b),
        outputs: vec![a],
    });
    let cuda = cuda_sm120();
    let recipe = Recipe {
        compute: Compute::Bf16,
        scoped: vec![Scoped {
            at: "layer.0".into(),
            compute: Some(Compute::Exact),
            ..Scoped::default()
        }],
        pins: Pins::default().pin("w", named("trellis_k2p5_pmul1x_f16").unwrap()),
        favor: Some("trellis_mma".into()),
        ..Recipe::default()
    };
    let dev = Device::default().on(cuda).with(&recipe);
    for m in [4u64, 32] {
        let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
        for step in &plan.steps {
            assert_ne!(step.rule, "trellis_mma", "scoped exact rotated m={m}");
            if let Source::Fixed { entry, .. } = step.kernel.source() {
                assert!(
                    !entry.starts_with("dtr_"),
                    "scoped exact rotated m={m} hit {entry}"
                );
            }
        }
    }
}

#[test]
fn picked_pmul1x_exact_declined() {
    let g = picked_trellis([128, 8, 2304, 1152], true, true, 0);
    let cuda = cuda_sm120();
    let dev = Device::default()
        .on(cuda)
        .with_compute(Compute::Exact)
        .pinned(Pins::default().pin("w", named("trellis_k2p5_pmul1x_f16").unwrap()));
    for m in [1u64, 37, 512] {
        let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
        for step in &plan.steps {
            assert_ne!(step.rule, "picked_trellis", "exact picked m={m}");
            assert_ne!(step.rule, "picked_trellis_prefill", "exact picked m={m}");
            if let Source::Fixed { entry, .. } = step.kernel.source() {
                assert!(!entry.starts_with("ptr_"), "exact picked m={m} hit {entry}");
            }
        }
    }
}

fn fused_moe_prefill_graph() -> tessera_graph::Graph {
    let mut g = picked_trellis([8, 4, 128, 128], true, true, 0);
    let up_out = g.entries[0].outputs[0].node;
    let ty = g.nodes[up_out.0 as usize].ty.clone();
    let orig_n = g.nodes.len();
    let w_gate = g.weights.len() as u32;
    for i in 0..3 {
        let mut w = g.weights[i].clone();
        w.path.push(PathSeg::Field("gate".into()));
        g.weights.push(w);
    }
    let mut remap = vec![NodeId(0); orig_n];
    for i in 0..orig_n {
        let n = g.nodes[i].clone();
        if matches!(n.op, Op::Input { .. }) {
            remap[i] = NodeId(i as u32);
        } else {
            let op = match n.op {
                Op::Weight(k) => Op::Weight(k + w_gate),
                other => other,
            };
            let args = n.args.iter().map(|a| remap[a.0 as usize]).collect();
            let id = NodeId(g.nodes.len() as u32);
            g.nodes.push(Node {
                op,
                args,
                ty: n.ty,
                numerics: None,
            });
            remap[i] = id;
        }
    }
    let mut emit = |op, args, out_ty| {
        let id = NodeId(g.nodes.len() as u32);
        g.nodes.push(Node {
            op,
            args,
            ty: out_ty,
            numerics: None,
        });
        id
    };
    let gate_silu = emit(
        Op::Row(Row(vec![Stage::Act(Act::Silu)])),
        vec![remap[orig_n - 1]],
        ty.clone(),
    );
    let gated = emit(
        Op::Row(Row(vec![Stage::Mul])),
        vec![gate_silu, up_out],
        ty.clone(),
    );
    let w_down = g.weights.len() as u32;
    let mut dw = Vec::new();
    for i in 0..3u32 {
        let mut w = g.weights[i as usize].clone();
        w.path.push(PathSeg::Field("down".into()));
        let wty = w.ty.clone();
        g.weights.push(w);
        dw.push(emit(Op::Weight(w_down + i), vec![], wty));
    }
    let (r, tk, d) = (DimExpr::from(Rows), DimExpr::Const(4), DimExpr::Const(128));
    let wt = TensorType::new(
        vec![r.clone(), tk.clone(), d.clone(), d.clone()],
        DType::F32,
    );
    let st = TensorType::new(vec![r, tk, d], DType::F32);
    let wp = emit(Op::Select(Select::Gather), vec![dw[0], NodeId(1)], wt);
    let sup = emit(
        Op::Select(Select::Gather),
        vec![dw[1], NodeId(1)],
        st.clone(),
    );
    let svp = emit(Op::Select(Select::Gather), vec![dw[2], NodeId(1)], st);
    let sc = emit(Op::Row(Row(vec![Stage::Mul])), vec![gated, sup], ty.clone());
    let ht = emit(
        Op::Row(Row(vec![Stage::Hadamard { block: 128 }])),
        vec![sc],
        ty.clone(),
    );
    let mm = emit(Op::Matmul, vec![ht, wp], ty.clone());
    let yh = emit(
        Op::Row(Row(vec![Stage::Hadamard { block: 128 }])),
        vec![mm],
        ty.clone(),
    );
    let down_out = emit(Op::Row(Row(vec![Stage::Mul])), vec![yh, svp], ty);
    g.entries[0].outputs[0].node = down_out;
    g
}

#[test]
fn picked_prepack_abi_separation() {
    let cuda = cuda_sm120();
    let mx8_form = named("trellis_k3_pmcgx").unwrap();
    let f16_form = named("trellis_k2p5_pmul1x_f16").unwrap();
    let single = picked_trellis([8, 4, 128, 128], true, true, 0);
    let entries_of = |g: &tessera_graph::Graph, pins: Pins| -> Vec<String> {
        let recipe = Recipe {
            pins,
            compute: Compute::Bf16,
            favor: Some("picked_trellis_prefill".into()),
            require_favored: true,
            ..Recipe::default()
        };
        let dev = Device::default().on(cuda.clone()).with(&recipe);
        lower(g, 0, &[(Rows, 512)], &dev)
            .unwrap()
            .steps
            .into_iter()
            .filter_map(|s| match s.kernel.source() {
                Source::Fixed { entry, .. } => Some(entry.to_string()),
                _ => None,
            })
            .collect()
    };
    let e_mx8 = entries_of(&single, Pins::default().pin("w", mx8_form));
    let e_f16 = entries_of(&single, Pins::default().pin("w", f16_form));
    assert!(e_mx8.iter().any(|e| e == "ptr_prep"), "{e_mx8:?}");
    assert!(e_f16.iter().any(|e| e == "ptr_prep_f16"), "{e_f16:?}");
    assert!(!e_f16.iter().any(|e| e == "ptr_prep"), "{e_f16:?}");

    let fused = fused_moe_prefill_graph();
    let mx8_fused = entries_of(
        &fused,
        Pins::default()
            .pin("w", mx8_form)
            .pin("w.gate", mx8_form)
            .pin("w.down", mx8_form),
    );
    let mix_fused = entries_of(
        &fused,
        Pins::default()
            .pin("w", mx8_form)
            .pin("w.gate", f16_form)
            .pin("w.down", mx8_form),
    );
    assert!(mx8_fused.iter().any(|e| e == "ptr_prep2"), "{mx8_fused:?}");
    assert!(
        mix_fused.iter().any(|e| e == "ptr_prep2_f16"),
        "{mix_fused:?}"
    );
    assert!(!mix_fused.iter().any(|e| e == "ptr_prep2"), "{mix_fused:?}");
    assert!(
        !mix_fused
            .iter()
            .any(|e| e == "ptr_pre8_t" || e == "ptr_pre16_t"),
        "mixed fused chain must not reuse legacy MX8 entry: {mix_fused:?}"
    );
    assert_eq!(
        mix_fused
            .iter()
            .filter(|e| e.ends_with("_k2") || e.ends_with("_f16"))
            .count(),
        4,
        "prep2_f16 + all 3 mixed-format consumers must use FP16 entries: {mix_fused:?}"
    );
}

#[test]
fn dense_prepack_abi_separation() {
    let cuda = cuda_sm120();
    let mx8_form = named("trellis_k3_pmcgx").unwrap();
    let f16_form = named("trellis_k2p5_pmul1x_f16").unwrap();
    let plain = linear(&[Dim::bounded(Rows, 64)], 256, 256);

    // RmsNorm + paired Matmuls triggers fused dense prep (`dtr_prep_fused` vs `dtr_prep_fused_f16`).
    let mut rms_mm = linear(&[Dim::bounded(Rows, 64)], 512, 256);
    let old_mm = rms_mm.nodes.pop().unwrap();
    let [x_id, w_id] = [old_mm.args[0], old_mm.args[1]];
    let x_ty = rms_mm.nodes[x_id.0 as usize].ty.clone();
    let w_ty = rms_mm.nodes[w_id.0 as usize].ty.clone();
    let nw_ty = TensorType::new(vec![x_ty.shape.0[1].clone()], DType::F32);
    let nw_idx = rms_mm.weights.len() as u32;
    rms_mm.weights.push(tessera_graph::Weight {
        path: vec![PathSeg::Field("nw".into())],
        ty: nw_ty.clone(),
    });
    let nw = NodeId(rms_mm.nodes.len() as u32);
    rms_mm.nodes.push(Node {
        op: Op::Weight(nw_idx),
        args: Vec::new(),
        ty: nw_ty,
        numerics: None,
    });
    let w2_idx = rms_mm.weights.len() as u32;
    rms_mm.weights.push(tessera_graph::Weight {
        path: vec![PathSeg::Field("w2".into())],
        ty: w_ty.clone(),
    });
    let w2 = NodeId(rms_mm.nodes.len() as u32);
    rms_mm.nodes.push(Node {
        op: Op::Weight(w2_idx),
        args: Vec::new(),
        ty: w_ty,
        numerics: None,
    });
    let normed = NodeId(rms_mm.nodes.len() as u32);
    rms_mm.nodes.push(Node {
        op: Op::Row(Row(vec![Stage::RmsNorm { eps: 1e-6 }])),
        args: vec![x_id, nw],
        ty: x_ty,
        numerics: None,
    });
    let mm1 = NodeId(rms_mm.nodes.len() as u32);
    rms_mm.nodes.push(Node {
        op: Op::Matmul,
        args: vec![normed, w_id],
        ty: old_mm.ty.clone(),
        numerics: None,
    });
    let mm2 = NodeId(rms_mm.nodes.len() as u32);
    rms_mm.nodes.push(Node {
        op: Op::Matmul,
        args: vec![normed, w2],
        ty: old_mm.ty.clone(),
        numerics: None,
    });
    let sum = NodeId(rms_mm.nodes.len() as u32);
    rms_mm.nodes.push(Node {
        op: Op::Row(Row(vec![Stage::Add])),
        args: vec![mm1, mm2],
        ty: old_mm.ty,
        numerics: None,
    });
    rms_mm.entries[0].outputs[0].node = sum;

    let entries = |g: &tessera_graph::Graph, pins: Pins| -> Vec<(String, bool)> {
        let dev = Device::default()
            .on(cuda.clone())
            .with_compute(Compute::Bf16)
            .pinned(pins);
        lower(g, 0, &[(Rows, 48)], &dev)
            .unwrap()
            .steps
            .into_iter()
            .filter_map(|s| match s.kernel.source() {
                Source::Fixed { text, entry } => Some((
                    entry.to_string(),
                    text[Backend::Cuda].contains("#define DTR_FORCE_FP16 1"),
                )),
                _ => None,
            })
            .collect()
    };

    let p_mx8 = entries(&plain, Pins::default().pin("w", mx8_form));
    let p_f16 = entries(&plain, Pins::default().pin("w", f16_form));
    assert!(
        p_mx8.iter().any(|(e, f)| e == "dtr_prep" && !f),
        "{p_mx8:?}"
    );
    assert!(
        p_f16.iter().any(|(e, f)| e == "dtr_prep_f16" && *f),
        "{p_f16:?}"
    );
    assert!(!p_f16.iter().any(|(e, _)| e == "dtr_prep"), "{p_f16:?}");

    let rot_mx8 = named("trellis_k3_pmcgx_rot").unwrap();
    let rot_f16 = named("trellis_k2p5_pmul1x_f16_rot").unwrap();
    let f_mx8 = entries(
        &rms_mm,
        Pins::default().pin("w", rot_mx8).pin("w2", rot_mx8),
    );
    let f_f16 = entries(
        &rms_mm,
        Pins::default().pin("w", rot_f16).pin("w2", rot_f16),
    );
    assert!(
        f_mx8.iter().any(|(e, f)| e == "dtr_prep_fused" && !f),
        "{f_mx8:?}"
    );
    assert!(
        f_f16.iter().any(|(e, f)| e == "dtr_prep_fused_f16" && *f),
        "{f_f16:?}"
    );
    assert!(
        !f_f16.iter().any(|(e, _)| e == "dtr_prep_fused"),
        "{f_f16:?}"
    );
}
