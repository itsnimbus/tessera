//! Selection and GPU parity tests for wave32 MoE router.

mod common;

use tessera_cuda_kernels as _;
use tessera_rocm_kernels as _;

use common::tuned;
use tessera_device::module_text;
use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::Platform;
use tessera_graph::DimName::{self, Rows, TopK};
use tessera_graph::{Bf16, DType, Dim, EntryKind, Graph, PathSeg, Port, Role, TensorType};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::module::module;
use tessera_lower::{
    Arg, Compute, Device, Limits, Pins, Plan, Settings, Shape, Source, Step, lower,
};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{Model, Vector, Weights};

const WIDTH: DimName = DimName::named("Width");

fn rbf16(v: f32) -> f32 {
    Bf16::from(v).to_f32()
}

fn bf16_tensor(shape: Vec<usize>, vals: &[f32]) -> (Vec<f32>, Tensor) {
    let half: Vec<Bf16> = vals.iter().copied().map(Bf16::from).collect();
    let wide: Vec<f32> = half.iter().map(|h| h.to_f32()).collect();
    let bytes: Vec<u8> = half.iter().flat_map(|h| h.0.to_le_bytes()).collect();
    (wide, Tensor::from_bytes(shape, DType::Bf16, &bytes))
}

fn make_tensor(bf16: bool, shape: Vec<usize>, vals: &[f32]) -> (Vec<f32>, Tensor) {
    if bf16 {
        bf16_tensor(shape, vals)
    } else {
        (vals.to_vec(), Tensor::f32(shape, vals.to_vec()))
    }
}

fn tok_port(dims: impl Into<Vec<tessera_graph::DimExpr>>, dt: DType) -> Port {
    Port {
        role: Role::Tokens,
        ty: TensorType::new(dims.into(), dt),
    }
}

fn route_graph_kind(width: u64, k: u64, with_bias: bool, scale: f32, dt: DType, kind: u8) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, 2048),
        Dim::fixed(WIDTH, width),
        Dim::fixed(TopK, k),
    ]);
    let (scores, picked) = if with_bias && dt == DType::Bf16 {
        let [s, b] = m.entry(
            EntryKind::Step,
            [
                tok_port([Rows.into(), WIDTH.into()], DType::Bf16),
                tok_port([WIDTH.into()], DType::Bf16),
            ],
        );
        let p = s.add(&b);
        (s, p)
    } else {
        let [s] = m.entry(EntryKind::Step, [tok_port([Rows.into(), WIDTH.into()], dt)]);
        let p = if with_bias {
            let mut path = vec![PathSeg::Field("router_bias".into())];
            let bias = Vector::declare(&m, &mut path, &[WIDTH.into()]);
            s.add_vector(&bias)
        } else {
            s.clone()
        };
        (s, p)
    };
    let (ids, norm, extra) = match kind {
        1 | 2 => {
            let probs = scores.softmax();
            let ids = probs.top_k(TopK);
            (
                ids.clone(),
                probs.take(&ids).unit_sum(),
                (kind == 2).then_some(probs),
            )
        }
        3 => {
            let ids = picked.top_k(TopK);
            (ids.clone(), scores.take(&ids).softmax(), None)
        }
        _ => {
            let ids = picked.top_k(TopK);
            (ids.clone(), scores.take(&ids).unit_sum(), None)
        }
    };
    let gates = if (scale - 1.0).abs() > 0.0 {
        norm.scale(scale)
    } else {
        norm
    };
    if let Some(ref probs) = extra {
        m.finish([
            (Role::Logits, &gates),
            (Role::Positions, &ids),
            (Role::Logits, probs),
        ])
    } else {
        m.finish([(Role::Logits, &gates), (Role::Positions, &ids)])
    }
}

fn route_graph(width: u64, k: u64, with_bias: bool, scale: f32) -> Graph {
    route_graph_kind(width, k, with_bias, scale, DType::F32, 0)
}

fn topk_graph_typed(width: u64, k: u64, dt: DType) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, 64),
        Dim::fixed(WIDTH, width),
        Dim::fixed(TopK, k),
    ]);
    let [scores] = m.entry(EntryKind::Step, [tok_port([Rows.into(), WIDTH.into()], dt)]);
    let ids = scores.top_k(TopK);
    m.finish([(Role::Positions, &ids)])
}

/// Shifts input 0 by `shift` bytes into a new buffer.
fn shift_input0_bytes(plan: &mut Plan, shift: usize) {
    let new_buf = plan.buffers.len() as u32;
    plan.buffers.push(plan.inputs[0].bytes() + shift);
    if !plan.zones.is_empty() {
        plan.zones.push(0);
    }
    for loc in [&mut plan.inputs[0], &mut plan.steps[0].reads[0]] {
        loc.buffer = new_buf;
        loc.offset = shift;
    }
}

fn step_entry(step: &Step) -> &'static str {
    let Source::Fixed { entry, .. } = step.kernel.source() else {
        panic!("expected fixed source");
    };
    entry
}

fn step_mode_flags(step: &Step) -> u32 {
    let Arg::Value(bytes) = &step.launches()[0].args[12] else {
        panic!("expected u32 mode_flags at arg 12");
    };
    u32::from_ne_bytes(bytes.as_slice().try_into().unwrap())
}

fn step_read0_byte_offset(step: &Step) -> usize {
    let Arg::Buffer(slot, ext) = &step.launches()[0].args[0] else {
        panic!("expected buffer at arg 0");
    };
    slot.at(ext.most())
}

fn assert_step(plan: &Plan, name: &str, entry: &str, flags: u32, form: &str) {
    assert_eq!(plan.steps.len(), 1, "{entry}");
    let s = &plan.steps[0];
    let smem = match entry {
        "rocm_route_wave512" => 1552,
        "rocm_route_wide" | "rocm_route_wide_bf16" => 352,
        _ => 0,
    };
    let got = (
        s.kernel.name(),
        step_entry(s),
        step_mode_flags(s),
        s.write.form.name(),
        s.kernel.needs().group_bytes,
    );
    assert_eq!(got, (name, entry, flags, form, smem));
}

fn exec(plan: Plan, weights: &[Tensor], inputs: &[Tensor], settings: &Settings) -> Vec<Tensor> {
    let mut runner = open(plan, settings).unwrap();
    for (i, w) in weights.iter().enumerate() {
        runner.load(i as u32, w.view()).unwrap();
    }
    let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
    runner.run(&views).unwrap()
}

fn assert_gates_close(got: &[f32], want: &[f32], tol: f32, tag: &str) {
    assert_eq!(got.len(), want.len(), "{tag} len");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        if w.is_nan() {
            assert!(g.is_nan(), "{tag}[{i}] expected NaN, got {g}");
        } else {
            assert!((g - w).abs() < tol, "{tag}[{i}] got={g} want={w}");
        }
    }
}

/// Exact typed CPU oracle matching BF16/F32 rounding at every boundary.
fn route_oracle(
    scores: &[f32],
    bias: Option<&[f32]>,
    [rows, width, k]: [usize; 3],
    scale: f32,
    flags: u32,
) -> (Vec<f32>, Vec<usize>) {
    let (post_sm, pre_sm, sm_mode) = (
        (flags & 0xff) == 2,
        (flags & 0xff) == 3,
        (flags & 0xff) >= 2,
    );
    let bit = |b: u32| (flags & (1 << b)) != 0;
    let (sc_bf, out_bf, add_bf, unit_bf, bias_bf) = (bit(8), bit(9), bit(10), bit(11), bit(12));
    let has_scale = (scale - 1.0).abs() > 0.0;
    let (mut out_g, mut out_i) = (Vec::with_capacity(rows * k), Vec::with_capacity(rows * k));
    for r in 0..rows {
        let row_sc: Vec<f32> = scores[r * width..(r + 1) * width]
            .iter()
            .map(|&s| if sc_bf { rbf16(s) } else { s })
            .collect();
        if pre_sm && row_sc.iter().any(|&v| v.is_nan() || v == f32::INFINITY) {
            out_i.extend(std::iter::repeat_n(width, k));
            out_g.extend(std::iter::repeat_n(f32::NAN, k));
            continue;
        }
        let mut vals: Vec<f32> = (0..width)
            .map(|c| match bias {
                Some(b) => {
                    let sum = row_sc[c] + if bias_bf { rbf16(b[c]) } else { b[c] };
                    if add_bf { rbf16(sum) } else { sum }
                }
                None => row_sc[c],
            })
            .collect();
        let mut picked = Vec::with_capacity(k);
        for _ in 0..k {
            let (mut bv, mut bi) = (f32::NEG_INFINITY, usize::MAX);
            for (c, &v) in vals.iter().enumerate() {
                if v > f32::NEG_INFINITY && (v > bv || (v == bv && c < bi)) {
                    (bv, bi) = (v, c);
                }
            }
            if bi < width {
                vals[bi] = f32::NEG_INFINITY;
                out_i.push(bi);
                picked.push(Some(row_sc[bi]));
            } else {
                out_i.push(width);
                picked.push(None);
            }
        }
        let mut max_sc = f32::NEG_INFINITY;
        for &p in &picked {
            if let Some(sc) = p.or(post_sm.then_some(0.0)) {
                max_sc = max_sc.max(sc);
            }
        }
        let weights: Vec<f32> = picked
            .iter()
            .map(|p| match *p {
                Some(sc) if sm_mode => (sc - max_sc).exp(),
                None if post_sm => (0.0 - max_sc).exp(),
                Some(sc) => sc,
                None => 0.0,
            })
            .collect();
        let sum: f32 = weights.iter().sum();
        for &w in &weights {
            let mut g = w / sum;
            if has_scale && unit_bf {
                g = rbf16(g);
            }
            g *= scale;
            out_g.push(if out_bf { rbf16(g) } else { g });
        }
    }
    (out_g, out_i)
}

fn check_entries(backend: tessera_lower::Backend) {
    let src = module_text(module("kernels/route", backend).unwrap());
    for entry in [
        "rocm_route_wave",
        "rocm_route_wave_bf16",
        "rocm_route_wave512",
        "rocm_route_wide",
        "rocm_route_wide_bf16",
    ] {
        assert!(src.contains(entry), "missing {entry}");
    }
}

#[test]
fn cuda_route_entries() {
    check_entries(tessera_lower::Backend::Cuda);
}

#[test]
fn rocm_route_entries() {
    check_entries(tessera_lower::Backend::Rocm);
}

fn route_devs(dev: &Device) -> (Device, Device, Device) {
    let bf = Pins::all(BF16_FORM);
    (
        dev.clone().pinned(bf.clone()),
        dev.clone()
            .pinned(bf.clone().activations(BF16_FORM).outputs(BF16_FORM)),
        dev.clone()
            .pinned(bf.activations(BF16_FORM).outputs(F32_FORM)),
    )
}

/// Knobs with wave, 512-wave, and wide thread counts.
const TUNES: [(&[&str], u64, usize, usize); 2] = [
    (&[], 256, 128, 256),
    (&["route:slots=2", "route:warps=4"], 64, 128, 128),
];

fn check_selection(backend: &str, arch: &str, prefix: &str) {
    let mut plat = Platform::assumed(Limits {
        group_bytes: if backend == "cuda" { 48 } else { 64 } * 1024,
        ..Limits::assumed()
    });
    (plat.backend, plat.arch, plat.name) = (backend.into(), arch.into(), arch.into());
    plat.units = if backend == "cuda" { 188 } else { 40 };
    let dev = Device::guess(&Settings::default()).on(plat);
    let (dev_w_bf16, dev_full_bf16, dev_act_bf16_out_f32) = route_devs(&dev);
    let (route_name, topk_name) = (
        format!("{prefix}_moe_route"),
        format!("{prefix}_topk_small"),
    );

    // Legacy F32 routes keep original entries and flags <= 1.
    let f32_cases: &[(u64, u64, bool, f32, u64, bool, &str)] = &[
        (128, 8, true, 8.0, 1, false, "rocm_route_wave"),
        (128, 8, true, 8.0, 4, true, "rocm_route_wave"),
        (128, 8, true, 8.0, 64, false, "rocm_route_wave"),
        (64, 4, false, 1.0, 4, false, "rocm_route_wave"),
        (512, 16, true, 2.5, 4, false, "rocm_route_wave512"),
        (576, 8, true, 2.5, 4, false, "rocm_route_wide"),
    ];
    for &(w, k, bias, scale, rows, bf16_b, entry) in f32_cases {
        let g = route_graph(w, k, bias, scale);
        let d = if bf16_b { &dev_w_bf16 } else { &dev };
        let plan = lower(&g, 0, &[(Rows, rows)], d).unwrap();
        assert_step(&plan, &route_name, entry, 1, "f32");
    }

    // BF16 routes use versioned BF16 entries with exact flags.
    let bf16_cases: &[(u64, u64, bool, f32, &str, u32)] = &[
        (128, 8, true, 8.0, "rocm_route_wave_bf16", 0xf01),
        (512, 10, false, 1.0, "rocm_route_wave512", 0x301),
        (512, 16, true, 2.5, "rocm_route_wave512", 0xf01),
        (576, 8, true, 2.5, "rocm_route_wide_bf16", 0xf01),
    ];
    for &(w, k, bias, scale, entry, flags) in bf16_cases {
        let g = route_graph_kind(w, k, bias, scale, DType::Bf16, 0);
        let plan = lower(&g, 0, &[(Rows, 4)], &dev_full_bf16).unwrap();
        assert_step(&plan, &route_name, entry, flags, "bf16");
    }

    // Swallowed BF16 UnitSum sets `unit_bf16` and keeps F32 output.
    let g_unit = route_graph_kind(128, 8, false, 2.5, DType::Bf16, 0);
    let p_unit = lower(&g_unit, 0, &[(Rows, 4)], &dev_act_bf16_out_f32).unwrap();
    assert_step(&p_unit, &route_name, "rocm_route_wave_bf16", 0x901, "f32");

    // Narrowing F32->BF16 Take declines fusion.
    let g_narrow = route_graph_kind(128, 8, false, 1.0, DType::F32, 0);
    let p_narrow = lower(&g_narrow, 0, &[(Rows, 4)], &dev_act_bf16_out_f32).unwrap();
    assert!(p_narrow.steps.iter().all(|s| s.kernel.name() != route_name));

    // Misaligned BF16 view shifts pointer by +2B on wave512.
    let g_mis = route_graph_kind(512, 10, false, 1.0, DType::Bf16, 0);
    let mut p_mis = lower(&g_mis, 0, &[(Rows, 4)], &dev_full_bf16).unwrap();
    shift_input0_bytes(&mut p_mis, 2);
    assert_step(&p_mis, &route_name, "rocm_route_wave512", 0x301, "bf16");
    assert_eq!(step_read0_byte_offset(&p_mis.steps[0]), 2);

    // Standalone top_k: F32 keeps legacy entries, BF16 uses versioned entries.
    let topk_cases: &[(u64, u64, DType, &str, u32)] = &[
        (128, 8, DType::F32, "rocm_route_wave", 0),
        (128, 8, DType::Bf16, "rocm_route_wave_bf16", 0x100),
        (512, 16, DType::F32, "rocm_route_wave512", 0),
        (512, 16, DType::Bf16, "rocm_route_wave512", 0x100),
        (576, 8, DType::F32, "rocm_route_wide", 0),
        (576, 8, DType::Bf16, "rocm_route_wide_bf16", 0x100),
    ];
    for &(w, k, dt, entry, flags) in topk_cases {
        let plan = lower(&topk_graph_typed(w, k, dt), 0, &[(Rows, 4)], &dev).unwrap();
        assert_step(&plan, &topk_name, entry, flags, "u32");
    }

    // The knobs set the wave, 512-wave, and wide threads.
    for (knobs, wave, w512, wide) in TUNES {
        let d = tuned(&dev, knobs);
        for (w, threads) in [(wave, 32), (512, w512), (513, wide)] {
            let plan = lower(&topk_graph_typed(w, 8, DType::F32), 0, &[(Rows, 4)], &d).unwrap();
            assert_eq!(plan.steps[0].kernel.name(), topk_name);
            let shape = plan.steps[0].launches()[0].shape;
            assert!(matches!(shape, Shape::Grid { threads: t, .. } if t == threads));
        }
    }
    if prefix == "cuda" {
        // Wave512 row stride reads runtime blockDim, safe across overrides.
        let plan = lower(&topk_graph_typed(512, 8, DType::F32), 0, &[(Rows, 8)], &dev).unwrap();
        let Source::Fixed { text, .. } = plan.steps[0].kernel.source() else {
            panic!("expected fixed source");
        };
        assert!(
            text[tessera_lower::Backend::Cuda].contains("blockIdx.x * (blockDim.x >> 5u) + warp")
        );
    }
    let big = lower(
        &topk_graph_typed(4096, 8, DType::F32),
        0,
        &[(Rows, 2)],
        &dev,
    )
    .unwrap();
    assert!(big.steps.iter().all(|s| s.kernel.name() != topk_name));

    // Pre-softmax (mode=3) and post-softmax (mode=2) routing selection.
    struct SmCase(u64, u64, u8, bool, f32, bool, &'static str, u32);
    let dev_f32_cmp = dev.clone().with_compute(Compute::Bf16);
    let dev_bf16_cmp = dev_full_bf16.clone().with_compute(Compute::Bf16);
    let sm_cases = [
        SmCase(128, 8, 1, false, 1.0, false, "rocm_route_wave", 3),
        SmCase(512, 10, 1, false, 1.0, false, "rocm_route_wave512", 3),
        SmCase(576, 8, 1, false, 2.5, false, "rocm_route_wide", 3),
        SmCase(128, 8, 1, false, 2.5, true, "rocm_route_wave_bf16", 0xb03),
        SmCase(512, 10, 1, false, 1.0, true, "rocm_route_wave512", 0x303),
        SmCase(576, 8, 1, false, 1.0, true, "rocm_route_wide_bf16", 0x303),
        SmCase(128, 8, 3, true, 2.5, false, "rocm_route_wave", 2),
        SmCase(512, 10, 3, true, 1.0, true, "rocm_route_wave512", 0x702),
        SmCase(576, 8, 3, true, 2.5, true, "rocm_route_wide_bf16", 0xf02),
    ];
    for SmCase(w, k, kind, bias, scale, bf16, entry, flags) in sm_cases {
        let (dt, form) = if bf16 {
            (DType::Bf16, "bf16")
        } else {
            (DType::F32, "f32")
        };
        let d = match (bf16, kind) {
            (true, 1) => &dev_bf16_cmp,
            (false, 1) => &dev_f32_cmp,
            (true, _) => &dev_full_bf16,
            _ => &dev,
        };
        let g = route_graph_kind(w, k, bias, scale, dt, kind);
        let plan = lower(&g, 0, &[(Rows, 8)], d).unwrap();
        assert_step(&plan, &route_name, entry, flags, form);
        if w == 512 && bf16 && !bias {
            let s = plan.steps[0].launches()[0].shape;
            assert!(matches!(
                s,
                Shape::Grid {
                    across: 2,
                    threads: 128,
                    ..
                }
            ));
        }
    }

    // Exact compute or shared softmax declines pre-softmax absorption.
    for (kind, dt, d) in [
        (1u8, DType::F32, &dev),
        (1u8, DType::Bf16, &dev_full_bf16),
        (2u8, DType::Bf16, &dev_bf16_cmp),
    ] {
        let g = route_graph_kind(512, 10, false, 1.0, dt, kind);
        let plan = lower(&g, 0, &[(Rows, 4)], d).unwrap();
        assert!(plan.steps.len() >= 2);
        let rs = plan
            .steps
            .iter()
            .find(|s| s.kernel.name() == route_name)
            .unwrap();
        assert_eq!(step_mode_flags(rs) & 0xff, 1);
    }
}

#[test]
fn cuda_route_selection() {
    check_selection("cuda", "sm_120", "cuda");
}

#[test]
fn rocm_route_selection() {
    check_selection("rocm", "gfx1151", "rocm");
}

fn check_gpu_parity(backend: Backend, prefix: &str) {
    if picked() != Some(backend) {
        return;
    }
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(backend)) else {
        return;
    };
    let probe = lower(
        &topk_graph_typed(32, 4, DType::F32),
        0,
        &[(Rows, 1)],
        &Device::guess(&settings),
    )
    .unwrap();
    let dev = Device::guess(&settings).on(open(probe, &settings).unwrap().platform());
    let (dev_w_bf16, dev_full_bf16, dev_act_bf16_out_f32) = route_devs(&dev);
    let named = tessera_lower::Backend::named(backend.name()).unwrap();
    // Each knob end alone, then the mixed set.
    let mut tunes = module("kernels/route", named).unwrap().sweep();
    tunes.push(TUNES[1].0.iter().map(|k| k.to_string()).collect());
    let mut rng = Noise(7331);
    let (route_name, topk_name) = (
        format!("{prefix}_moe_route"),
        format!("{prefix}_topk_small"),
    );

    // 1. Legacy F32 routes (with optional BF16 bias weight).
    let f32_cases: &[(usize, usize, usize, bool, f32, bool)] = &[
        (1, 128, 8, true, 8.0, false),
        (4, 128, 8, true, 8.0, true),
        (64, 128, 8, true, 8.0, false),
        (4, 64, 4, false, 1.0, false),
        (3, 512, 16, true, 2.5, false),
        (4, 576, 8, true, 2.5, false),
    ];
    for &(rows, width, k, bias, scale, bf16_b) in f32_cases {
        let g = route_graph(width as u64, k as u64, bias, scale);
        let d = if bf16_b { &dev_w_bf16 } else { &dev };
        let mut sc: Vec<f32> = (0..rows * width)
            .map(|_| 0.1 + 0.8 * rng.draw().abs())
            .collect();
        (sc[0], sc[3], sc[width - 1]) = (0.75, 0.75, f32::NEG_INFINITY);
        let inputs = vec![Tensor::f32(vec![rows, width], sc)];
        let weights = if bias {
            let mut bv: Vec<f32> = (0..width)
                .map(|i| ((i % 7) as f32 - 3.0) * 0.0625)
                .collect();
            (bv[0], bv[3]) = (0.125, 0.125);
            vec![Tensor::f32(vec![width], bv)]
        } else {
            vec![]
        };
        let want = run(&g, &weights, 0, &inputs).unwrap();
        let tol = if bf16_b { 2e-2 } else { 1e-5 };
        for knobs in &tunes {
            let plan = lower(&g, 0, &[(Rows, rows as u64)], &tuned(d, knobs)).unwrap();
            assert_eq!(
                (plan.steps.len(), plan.steps[0].kernel.name()),
                (1, route_name.as_str())
            );
            assert_eq!(step_mode_flags(&plan.steps[0]), 1);
            let got = exec(plan, &weights, &inputs, &settings);
            let diff = max_abs_diff(got[0].floats().unwrap(), want[0].floats().unwrap());
            assert!(diff < tol, "{knobs:?} w={width} diff={diff}");
            assert_eq!(got[1].indices().unwrap(), want[1].indices().unwrap());
        }
    }

    // 2. BF16 unit-sum and fused softmax routing parity.
    struct RunCase([usize; 3], u8, bool, f32, bool, usize, &'static str);
    let cases = [
        RunCase([4, 128, 8], 0, true, 8.0, true, 0, "rocm_route_wave_bf16"),
        RunCase([16, 512, 10], 0, false, 1.0, true, 0, "rocm_route_wave512"),
        RunCase([8, 512, 10], 0, false, 1.0, true, 2, "rocm_route_wave512"),
        RunCase([3, 512, 16], 0, true, 2.5, true, 0, "rocm_route_wave512"),
        RunCase([4, 576, 8], 0, true, 2.5, true, 0, "rocm_route_wide_bf16"),
        RunCase([4, 128, 8], 1, false, 2.5, false, 0, "rocm_route_wave"),
        RunCase([3, 512, 10], 1, false, 1.0, false, 0, "rocm_route_wave512"),
        RunCase([4, 576, 8], 1, false, 1.0, false, 0, "rocm_route_wide"),
        RunCase([1, 512, 10], 1, false, 1.0, true, 0, "rocm_route_wave512"),
        RunCase([6, 512, 10], 1, false, 1.0, true, 0, "rocm_route_wave512"),
        RunCase(
            [2048, 512, 10],
            1,
            false,
            1.0,
            true,
            0,
            "rocm_route_wave512",
        ),
        RunCase([4, 128, 8], 1, false, 2.5, true, 0, "rocm_route_wave_bf16"),
        RunCase([4, 576, 8], 1, false, 2.5, true, 0, "rocm_route_wide_bf16"),
        RunCase([4, 512, 10], 1, false, 1.0, true, 2, "rocm_route_wave512"),
        RunCase([3, 128, 8], 3, true, 2.5, false, 0, "rocm_route_wave"),
        RunCase([3, 512, 10], 3, true, 1.0, true, 0, "rocm_route_wave512"),
        RunCase([4, 576, 8], 3, true, 2.5, true, 0, "rocm_route_wide_bf16"),
    ];
    let dev_f32_cmp = dev.clone().with_compute(Compute::Bf16);
    let dev_bf16_cmp = dev_full_bf16.clone().with_compute(Compute::Bf16);
    for RunCase([rows, width, k], kind, bias, scale, bf16, shift, want_entry) in cases {
        let dt = if bf16 { DType::Bf16 } else { DType::F32 };
        let d = match (bf16, kind) {
            (true, 1) => &dev_bf16_cmp,
            (false, 1) => &dev_f32_cmp,
            (true, _) => &dev_full_bf16,
            _ => &dev,
        };
        let g = route_graph_kind(width as u64, k as u64, bias, scale, dt, kind);
        let mut sc: Vec<f32> = (0..rows * width)
            .map(|_| {
                if kind == 0 {
                    0.1 + 0.8 * rng.draw().abs()
                } else {
                    rng.draw() * 2.0
                }
            })
            .collect();
        (sc[0], sc[3], sc[width - 2]) = (1.5, 1.5, f32::NEG_INFINITY);
        if kind == 3 {
            sc[width - 1] = f32::NAN;
        }
        if kind != 0 && rows >= 2 && !bias {
            // Row 1: sparse finite, zero tie. Row 2: NaN.
            sc[width..2 * width].fill(f32::NEG_INFINITY);
            (sc[width + 2], sc[width + 9], sc[width + 17]) = (-0.0, 0.0, -2.0);
            if rows >= 3 {
                sc[2 * width + 31] = f32::NAN;
            }
        }
        let bv: Vec<f32> = (0..width)
            .map(|i| ((i % 7) as f32 - 3.0) * 0.0625)
            .collect();
        let mode = match kind {
            1 => 3u32,
            3 => 2u32,
            _ => 1u32,
        };
        let mut plan = lower(&g, 0, &[(Rows, rows as u64)], d).unwrap();
        if shift > 0 {
            shift_input0_bytes(&mut plan, shift);
            assert_eq!(step_read0_byte_offset(&plan.steps[0]), shift);
        }
        let st = &plan.steps[0];
        assert_eq!(
            (plan.steps.len(), step_entry(st), step_mode_flags(st) & 0xff),
            (1, want_entry, mode)
        );
        let (sc_w, sc_t) = make_tensor(bf16, vec![rows, width], &sc);
        let (bv_w, bv_t) = make_tensor(bf16, vec![width], &bv);
        let sc_flag = u32::from((scale - 1.0).abs() > 0.0) << 11;
        let flags = if bf16 {
            mode | 0x1300 | (u32::from(bias) << 10) | sc_flag
        } else {
            mode
        };
        let b_opt = bias.then_some(bv_w.as_slice());
        let (want_g, want_i) = route_oracle(&sc_w, b_opt, [rows, width, k], scale, flags);
        let (weights, inputs) = match (bf16, bias) {
            (true, true) => (vec![], vec![sc_t, bv_t]),
            (false, true) => (vec![bv_t], vec![sc_t]),
            _ => (vec![], vec![sc_t]),
        };
        let got = exec(plan, &weights, &inputs, &settings);
        let tag = format!("k={kind} r={rows} w={width}");
        assert_eq!(got[1].indices().unwrap(), want_i.as_slice(), "{tag}");
        let got_g = got[0].view().to_f32().unwrap();
        if bf16 {
            assert!(got_g.iter().all(|&v| v.is_nan() || v == rbf16(v)));
        }
        assert_gates_close(&got_g, &want_g, 1e-5, &tag);
    }

    // 3. Interpreter parity: pre-softmax (mode=3), post-softmax (mode=2), Exact tie.
    for (w, k, bf16) in [
        (128usize, 8usize, false),
        (512, 10, false),
        (576, 8, false),
        (512, 10, true),
    ] {
        let (rows, dt) = (4usize, if bf16 { DType::Bf16 } else { DType::F32 });
        let d = if bf16 { &dev_bf16_cmp } else { &dev_f32_cmp };
        let g = route_graph_kind(w as u64, k as u64, false, 1.0, dt, 1);
        let g_ref = route_graph_kind(w as u64, k as u64, false, 1.0, DType::F32, 1);
        let mut sc: Vec<f32> = (0..rows * w).map(|_| rng.draw() * 2.0).collect();
        (sc[0], sc[3], sc[2 * w + 7]) = (1.5, 1.5, f32::NAN);
        sc[w..2 * w].fill(f32::NEG_INFINITY);
        (sc[w + 2], sc[w + 9], sc[w + 17]) = (-0.0, 0.0, -2.0);
        sc[3 * w..4 * w].fill(f32::NEG_INFINITY);
        let (sc_ref, in_t) = make_tensor(bf16, vec![rows, w], &sc);
        let ref_t = Tensor::f32(vec![rows, w], sc_ref);
        let want = run(&g_ref, &[], 0, std::slice::from_ref(&ref_t)).unwrap();
        let plan = lower(&g, 0, &[(Rows, rows as u64)], d).unwrap();
        assert_eq!(
            (plan.steps.len(), step_mode_flags(&plan.steps[0]) & 0xff),
            (1, 3)
        );
        let got = exec(plan, &[], &[in_t], &settings);
        let (gg, wg) = (got[0].view().to_f32().unwrap(), want[0].floats().unwrap());
        let (gi, wi) = (got[1].indices().unwrap(), want[1].indices().unwrap());
        let tol = if bf16 { 1e-2 } else { 1e-5 };
        for r in [0usize, 2, 3] {
            let (a, b) = (r * k, (r + 1) * k);
            assert_eq!(&gi[a..b], &wi[a..b], "interp w={w} r={r}");
            assert_gates_close(&gg[a..b], &wg[a..b], tol, &format!("interp w={w} r={r}"));
        }
        // Sparse -inf row: finite slots and MoE sum match.
        let (gi1, wi1, gg1, wg1) = (&gi[k..2 * k], &wi[k..2 * k], &gg[k..2 * k], &wg[k..2 * k]);
        assert_eq!(&gi1[..3], &wi1[..3]);
        assert!(gi1[3..].iter().all(|&id| id == w));
        assert_gates_close(gg1, wg1, tol, &format!("sparse w={w}"));
        let moe = |ids: &[usize], gs: &[f32]| -> f32 {
            ids.iter()
                .zip(gs)
                .map(|(&id, &g)| if id < w { g * (id + 1) as f32 } else { 0.0 })
                .sum()
        };
        assert!((moe(gi1, gg1) - moe(wi1, wg1)).abs() < tol * 20.0);
    }
    // Post-softmax (mode=2) vs interpreter across all 5 paths.
    for (rows, w, bf16) in [
        (6usize, 128usize, false),
        (6, 512, false),
        (64, 512, false),
        (6, 512, true),
        (6, 576, false),
    ] {
        let (k, dt) = (2usize, if bf16 { DType::Bf16 } else { DType::F32 });
        let d = if bf16 { &dev_full_bf16 } else { &dev };
        let g = route_graph_kind(w as u64, k as u64, false, 1.0, dt, 3);
        let g_ref = route_graph_kind(w as u64, k as u64, false, 1.0, DType::F32, 3);
        let mut sc = vec![-8.0f32; rows * w];
        (sc[3], sc[5]) = (0.0, 1.0);
        sc[w..2 * w].fill(f32::NEG_INFINITY);
        sc[w + 3] = 0.0;
        sc[2 * w..3 * w].fill(f32::NEG_INFINITY);
        sc[2 * w + 3] = -5.0;
        (sc[3 * w], sc[3 * w + 1], sc[3 * w + 7]) = (0.0, 0.0, f32::NAN);
        (sc[4 * w], sc[4 * w + 6]) = (0.0, f32::INFINITY);
        sc[5 * w..6 * w].fill(f32::NEG_INFINITY);
        let (sc_ref, in_t) = make_tensor(bf16, vec![rows, w], &sc);
        let ref_t = Tensor::f32(vec![rows, w], sc_ref);
        let want = run(&g_ref, &[], 0, std::slice::from_ref(&ref_t)).unwrap();
        let plan = lower(&g, 0, &[(Rows, rows as u64)], d).unwrap();
        assert_eq!(
            (plan.steps.len(), step_mode_flags(&plan.steps[0]) & 0xff),
            (1, 2)
        );
        let got = exec(plan, &[], &[in_t], &settings);
        let (tol, gg) = (
            if bf16 { 1e-2 } else { 1e-5 },
            got[0].view().to_f32().unwrap(),
        );
        assert_eq!(got[1].indices().unwrap(), want[1].indices().unwrap());
        assert_gates_close(&gg, want[0].floats().unwrap(), tol, &format!("post w={w}"));
    }
    // Exact F32 pre-softmax tie stays bit-identical to interpreter.
    let g_tie = route_graph_kind(128, 1, false, 1.0, DType::F32, 1);
    let mut sc_tie = vec![-8.0f32; 128];
    (sc_tie[3], sc_tie[5]) = (0.0, 1e-8);
    let t_tie = Tensor::f32(vec![1, 128], sc_tie);
    let want_tie = run(&g_tie, &[], 0, std::slice::from_ref(&t_tie)).unwrap();
    let p_tie = lower(&g_tie, 0, &[(Rows, 1)], &dev).unwrap();
    let got_tie = exec(p_tie, &[], &[t_tie], &settings);
    assert_eq!(
        got_tie[1].indices().unwrap(),
        want_tie[1].indices().unwrap()
    );

    // 4. Swallowed BF16 Add tie-break counterexample across all entries.
    for (w, entry) in [
        (128usize, "rocm_route_wave_bf16"),
        (512, "rocm_route_wave512"),
        (576, "rocm_route_wide_bf16"),
    ] {
        let mut sc = vec![0.25f32; w];
        (sc[0], sc[1]) = (1.0, 1.0);
        let mut bv = vec![0.0f32; w];
        bv[1] = 1.0 / 512.0; // 2^-9, exact in BF16 (0x3b00)
        let (_, sc_bf16) = bf16_tensor(vec![1, w], &sc);
        let (_, bv_bf16) = bf16_tensor(vec![w], &bv);
        let w_bias = Tensor::f32(vec![w], bv);

        // F32 Add picks ID 1.
        let p_f32 = lower(
            &route_graph(w as u64, 1, true, 1.0),
            0,
            &[(Rows, 1)],
            &dev_w_bf16,
        )
        .unwrap();
        let g_f32 = exec(p_f32, &[w_bias], &[Tensor::f32(vec![1, w], sc)], &settings);
        assert_eq!(g_f32[1].indices().unwrap(), &[1usize]);

        // BF16 Add rounds to 1 and picks ID 0.
        let g_bf16 = route_graph_kind(w as u64, 1, true, 1.0, DType::Bf16, 0);
        let p_bf16 = lower(&g_bf16, 0, &[(Rows, 1)], &dev_full_bf16).unwrap();
        assert_eq!(step_entry(&p_bf16.steps[0]), entry);
        assert_ne!(step_mode_flags(&p_bf16.steps[0]) & (1 << 10), 0);
        let got_bf16 = exec(p_bf16, &[], &[sc_bf16, bv_bf16], &settings);
        assert_eq!(got_bf16[1].indices().unwrap(), &[0usize]);
    }

    // 5. Swallowed BF16 UnitSum before F32 Scale.
    for (w, entry) in [
        (128usize, "rocm_route_wave_bf16"),
        (512, "rocm_route_wave512"),
        (576, "rocm_route_wide_bf16"),
    ] {
        let mut sc = vec![0.0f32; w];
        (sc[0], sc[1]) = (1.0, 2.0);
        let (sc_wide, sc_bf16) = bf16_tensor(vec![1, w], &sc);
        let (want_g, want_i) = route_oracle(&sc_wide, None, [1, w, 2], 2.5, 0x901);
        let g = route_graph_kind(w as u64, 2, false, 2.5, DType::Bf16, 0);
        let plan = lower(&g, 0, &[(Rows, 1)], &dev_act_bf16_out_f32).unwrap();
        assert_step(&plan, &route_name, entry, 0x901, "f32");
        let got = exec(plan, &[], &[sc_bf16], &settings);
        assert_eq!(got[1].indices().unwrap(), want_i.as_slice());
        assert!(max_abs_diff(got[0].floats().unwrap(), &want_g) < 1e-6);
    }

    // 6. Standalone TopK (F32 + BF16 aligned + BF16 misaligned wave512).
    for (rows, width, k) in [
        (2usize, 8usize, 2usize),
        (4, 256, 8),
        (3, 512, 16),
        (2, 4, 6),
    ] {
        let g = topk_graph_typed(width as u64, k as u64, DType::F32);
        let mut sc: Vec<f32> = (0..rows * width).map(|_| rng.draw()).collect();
        sc[0] = 1.0;
        if width > 2 {
            (sc[2], sc[width - 1]) = (1.0, f32::NEG_INFINITY);
        }
        let inputs = vec![Tensor::f32(vec![rows, width], sc)];
        let want = run(&g, &[], 0, &inputs).unwrap();
        for knobs in &tunes {
            let plan = lower(&g, 0, &[(Rows, rows as u64)], &tuned(&dev, knobs)).unwrap();
            assert_eq!(
                (plan.steps.len(), plan.steps[0].kernel.name()),
                (1, topk_name.as_str())
            );
            assert_eq!(step_mode_flags(&plan.steps[0]), 0);
            let got = exec(plan, &[], &inputs, &settings);
            assert_eq!(got[0].indices().unwrap(), want[0].indices().unwrap());
        }
    }

    for (rows, width, k, shift, entry) in [
        (4usize, 128usize, 8usize, 0usize, "rocm_route_wave_bf16"),
        (8, 512, 10, 0, "rocm_route_wave512"),
        (4, 512, 10, 2, "rocm_route_wave512"),
        (4, 576, 8, 0, "rocm_route_wide_bf16"),
    ] {
        let g = topk_graph_typed(width as u64, k as u64, DType::Bf16);
        let mut sc: Vec<f32> = (0..rows * width).map(|_| rng.draw()).collect();
        (sc[0], sc[5], sc[width - 1]) = (1.0, 1.0, f32::NEG_INFINITY);
        let (sc_wide, sc_bf16) = bf16_tensor(vec![rows, width], &sc);
        let (_, want_i) = route_oracle(&sc_wide, None, [rows, width, k], 1.0, 0x100);
        let mut plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        if shift > 0 {
            shift_input0_bytes(&mut plan, shift);
            assert_eq!(step_read0_byte_offset(&plan.steps[0]), shift);
        }
        assert_step(&plan, &topk_name, entry, 0x100, "u32");
        let got = exec(plan, &[], &[sc_bf16], &settings);
        assert_eq!(got[0].indices().unwrap(), want_i.as_slice());
    }
}

#[test]
fn cuda_route_parity() {
    check_gpu_parity(Backend::Cuda, "cuda");
}

#[test]
fn rocm_route_parity() {
    check_gpu_parity(Backend::Rocm, "rocm");
}
