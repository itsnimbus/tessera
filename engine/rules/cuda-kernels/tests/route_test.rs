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
use tessera_lower::{Arg, Device, Limits, Pins, Plan, Settings, Shape, Source, Step, lower};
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

fn route_graph_typed(
    width: u64,
    k: u64,
    with_bias: bool,
    scale: f32,
    scores_dtype: DType,
) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, 128),
        Dim::fixed(WIDTH, width),
        Dim::fixed(TopK, k),
    ]);
    let (scores, picked) = if with_bias && scores_dtype == DType::Bf16 {
        let [scores, bias] = m.entry(
            EntryKind::Step,
            [
                Port {
                    role: Role::Tokens,
                    ty: TensorType::new([Rows, WIDTH], DType::Bf16),
                },
                Port {
                    role: Role::Tokens,
                    ty: TensorType::new([WIDTH], DType::Bf16),
                },
            ],
        );
        let picked = scores.add(&bias);
        (scores, picked)
    } else {
        let [scores] = m.entry(
            EntryKind::Step,
            [Port {
                role: Role::Tokens,
                ty: TensorType::new([Rows, WIDTH], scores_dtype),
            }],
        );
        let picked = if with_bias {
            let mut path = vec![PathSeg::Field("router_bias".into())];
            let bias = Vector::declare(&m, &mut path, &[WIDTH.into()]);
            scores.add_vector(&bias)
        } else {
            scores.clone()
        };
        (scores, picked)
    };
    let ids = picked.top_k(TopK);
    let norm = scores.take(&ids).unit_sum();
    let gates = if (scale - 1.0).abs() > 0.0 {
        norm.scale(scale)
    } else {
        norm
    };
    m.finish([(Role::Logits, &gates), (Role::Positions, &ids)])
}

fn route_graph(width: u64, k: u64, with_bias: bool, scale: f32) -> Graph {
    route_graph_typed(width, k, with_bias, scale, DType::F32)
}

fn topk_graph_typed(width: u64, k: u64, scores_dtype: DType) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, 64),
        Dim::fixed(WIDTH, width),
        Dim::fixed(TopK, k),
    ]);
    let [scores] = m.entry(
        EntryKind::Step,
        [Port {
            role: Role::Tokens,
            ty: TensorType::new([Rows, WIDTH], scores_dtype),
        }],
    );
    let ids = scores.top_k(TopK);
    m.finish([(Role::Positions, &ids)])
}

fn topk_graph(width: u64, k: u64) -> Graph {
    topk_graph_typed(width, k, DType::F32)
}

/// Shifts input 0 by `shift` bytes into a new buffer.
fn shift_input0_bytes(plan: &mut Plan, shift: usize) {
    let new_buf = plan.buffers.len() as u32;
    plan.buffers.push(plan.inputs[0].bytes() + shift);
    if !plan.zones.is_empty() {
        plan.zones.push(0);
    }
    plan.inputs[0].buffer = new_buf;
    plan.inputs[0].offset = shift;
    plan.steps[0].reads[0].buffer = new_buf;
    plan.steps[0].reads[0].offset = shift;
}

fn step_entry(step: &Step) -> &'static str {
    match step.kernel.source() {
        Source::Fixed { entry, .. } => entry,
        Source::Made(_) | Source::Prebuilt { .. } => panic!("expected fixed source"),
    }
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

/// Exact typed CPU oracle matching BF16/F32 rounding at every boundary.
#[allow(clippy::too_many_arguments)]
fn typed_route_oracle(
    scores: &[f32],
    bias: Option<&[f32]>,
    rows: usize,
    width: usize,
    k: usize,
    scale: f32,
    has_scale: bool,
    scores_bf16: bool,
    bias_bf16: bool,
    add_bf16: bool,
    unit_bf16: bool,
    out_bf16: bool,
) -> (Vec<f32>, Vec<usize>) {
    let mut out_gates = Vec::with_capacity(rows * k);
    let mut out_ids = Vec::with_capacity(rows * k);
    for r in 0..rows {
        let row_sc: Vec<f32> = (0..width)
            .map(|c| {
                let s = scores[r * width + c];
                if scores_bf16 { rbf16(s) } else { s }
            })
            .collect();
        let mut vals: Vec<f32> = (0..width)
            .map(|c| match bias {
                Some(b) => {
                    let bv = if bias_bf16 { rbf16(b[c]) } else { b[c] };
                    let sum = row_sc[c] + bv;
                    if add_bf16 { rbf16(sum) } else { sum }
                }
                None => row_sc[c],
            })
            .collect();
        let mut picked_sc = Vec::with_capacity(k);
        for _ in 0..k {
            let mut best_v = f32::NEG_INFINITY;
            let mut best_i = usize::MAX;
            for (c, &v) in vals.iter().enumerate() {
                if v > f32::NEG_INFINITY && (v > best_v || (v == best_v && c < best_i)) {
                    best_v = v;
                    best_i = c;
                }
            }
            if best_i < width {
                vals[best_i] = f32::NEG_INFINITY;
                out_ids.push(best_i);
                picked_sc.push(row_sc[best_i]);
            } else {
                out_ids.push(width);
                picked_sc.push(0.0);
            }
        }
        let sum: f32 = picked_sc.iter().copied().sum();
        for &sc in &picked_sc {
            let mut g = sc / sum;
            if has_scale && unit_bf16 {
                g = rbf16(g);
            }
            g *= scale;
            if out_bf16 {
                g = rbf16(g);
            }
            out_gates.push(g);
        }
    }
    (out_gates, out_ids)
}

#[test]
fn cuda_route_entries() {
    let src = module_text(module("kernels/route", tessera_lower::Backend::Cuda).unwrap());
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
fn rocm_route_entries() {
    let src = module_text(module("kernels/route", tessera_lower::Backend::Rocm).unwrap());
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
    plat.backend = backend.into();
    plat.arch = arch.into();
    plat.name = arch.into();
    plat.units = if backend == "cuda" { 188 } else { 40 };
    let dev = Device::guess(&Settings::default()).on(plat);
    let dev_w_bf16 = dev.clone().pinned(Pins::all(BF16_FORM));
    let dev_full_bf16 = dev.clone().pinned(
        Pins::all(BF16_FORM)
            .activations(BF16_FORM)
            .outputs(BF16_FORM),
    );
    let dev_act_bf16_out_f32 = dev.clone().pinned(
        Pins::all(BF16_FORM)
            .activations(BF16_FORM)
            .outputs(F32_FORM),
    );
    let route_name = format!("{prefix}_moe_route");
    let topk_name = format!("{prefix}_topk_small");

    // Legacy F32 routes keep original entries and flags <= 1.
    for (width, k, bias, scale, rows, use_bf16_bias, want_entry) in [
        (128u64, 8u64, true, 8.0f32, 1u64, false, "rocm_route_wave"),
        (128, 8, true, 8.0, 4, true, "rocm_route_wave"),
        (128, 8, true, 8.0, 64, false, "rocm_route_wave"),
        (64, 4, false, 1.0, 4, false, "rocm_route_wave"),
        (512, 16, true, 2.5, 4, false, "rocm_route_wave512"),
        (576, 8, true, 2.5, 4, false, "rocm_route_wide"),
    ] {
        let g = route_graph(width, k, bias, scale);
        let d = if use_bf16_bias { &dev_w_bf16 } else { &dev };
        let plan = lower(&g, 0, &[(Rows, rows)], d).unwrap();
        assert_eq!(plan.steps.len(), 1, "w={width} k={k} rows={rows}");
        assert_eq!(plan.steps[0].kernel.name(), route_name);
        assert_eq!(step_entry(&plan.steps[0]), want_entry);
        assert_eq!(step_mode_flags(&plan.steps[0]), 1);
        assert_eq!(plan.steps[0].write.form.name(), "f32");
    }

    // BF16 routes use versioned BF16 entries with exact flags.
    for (width, k, bias, scale, want_entry, want_flags) in [
        (
            128u64,
            8u64,
            true,
            8.0f32,
            "rocm_route_wave_bf16",
            1 | (1 << 8) | (1 << 9) | (1 << 10) | (1 << 11),
        ),
        (
            512,
            10,
            false,
            1.0,
            "rocm_route_wave512",
            1 | (1 << 8) | (1 << 9),
        ),
        (
            512,
            16,
            true,
            2.5,
            "rocm_route_wave512",
            1 | (1 << 8) | (1 << 9) | (1 << 10) | (1 << 11),
        ),
        (
            576,
            8,
            true,
            2.5,
            "rocm_route_wide_bf16",
            1 | (1 << 8) | (1 << 9) | (1 << 10) | (1 << 11),
        ),
    ] {
        let g = route_graph_typed(width, k, bias, scale, DType::Bf16);
        let plan = lower(&g, 0, &[(Rows, 4)], &dev_full_bf16).unwrap();
        assert_eq!(plan.steps.len(), 1, "bf16 w={width} k={k}");
        assert_eq!(plan.steps[0].kernel.name(), route_name);
        assert_eq!(step_entry(&plan.steps[0]), want_entry);
        assert_eq!(step_mode_flags(&plan.steps[0]), want_flags);
        assert_eq!(plan.steps[0].write.form.name(), "bf16");
    }

    // Swallowed BF16 UnitSum sets `unit_bf16` and keeps F32 output.
    let g_unit = route_graph_typed(128, 8, false, 2.5, DType::Bf16);
    let plan_unit = lower(&g_unit, 0, &[(Rows, 4)], &dev_act_bf16_out_f32).unwrap();
    assert_eq!(plan_unit.steps.len(), 1);
    assert_eq!(step_entry(&plan_unit.steps[0]), "rocm_route_wave_bf16");
    assert_eq!(
        step_mode_flags(&plan_unit.steps[0]),
        1 | (1 << 8) | (1 << 11)
    );
    assert_eq!(plan_unit.steps[0].write.form.name(), "f32");

    // Narrowing F32->BF16 Take declines fusion.
    let g_narrow_take = route_graph_typed(128, 8, false, 1.0, DType::F32);
    let plan_narrow = lower(&g_narrow_take, 0, &[(Rows, 4)], &dev_act_bf16_out_f32).unwrap();
    assert!(
        plan_narrow
            .steps
            .iter()
            .all(|s| s.kernel.name() != route_name),
        "narrowing F32->BF16 Take must decline fused route"
    );

    // Misaligned BF16 view shifts pointer by +2B on wave512.
    let g_mis = route_graph_typed(512, 10, false, 1.0, DType::Bf16);
    let mut plan_mis = lower(&g_mis, 0, &[(Rows, 4)], &dev_full_bf16).unwrap();
    shift_input0_bytes(&mut plan_mis, 2);
    assert_eq!(plan_mis.steps.len(), 1);
    assert_eq!(step_entry(&plan_mis.steps[0]), "rocm_route_wave512");
    assert_eq!(step_mode_flags(&plan_mis.steps[0]), 1 | (1 << 8) | (1 << 9));
    assert_eq!(step_read0_byte_offset(&plan_mis.steps[0]), 2);

    // Standalone top_k: F32 keeps legacy entries, BF16 uses versioned entries.
    for (width, k, dtype, want_entry, want_flags) in [
        (128u64, 8u64, DType::F32, "rocm_route_wave", 0u32),
        (128, 8, DType::Bf16, "rocm_route_wave_bf16", 1 << 8),
        (512, 16, DType::F32, "rocm_route_wave512", 0),
        (512, 16, DType::Bf16, "rocm_route_wave512", 1 << 8),
        (576, 8, DType::F32, "rocm_route_wide", 0),
        (576, 8, DType::Bf16, "rocm_route_wide_bf16", 1 << 8),
    ] {
        let plan = lower(&topk_graph_typed(width, k, dtype), 0, &[(Rows, 4)], &dev).unwrap();
        assert_eq!(plan.steps.len(), 1);
        assert_eq!(plan.steps[0].kernel.name(), topk_name);
        assert_eq!(step_entry(&plan.steps[0]), want_entry);
        assert_eq!(step_mode_flags(&plan.steps[0]), want_flags);
        assert_eq!(plan.steps[0].write.form.name(), "u32");
    }

    // The knobs set the wave, 512-wave, and wide threads.
    for (knobs, wave, w512, wide) in TUNES {
        let dev = tuned(&dev, knobs);
        let cases = [(wave, 32), (512, w512), (513, wide)];
        for (width, threads) in cases {
            let plan = lower(&topk_graph(width, 8), 0, &[(Rows, 4)], &dev).unwrap();
            assert_eq!(plan.steps[0].kernel.name(), topk_name);
            let shape = plan.steps[0].launches()[0].shape;
            assert!(matches!(shape, Shape::Grid { threads: t, .. } if t == threads));
        }
    }
    if prefix == "cuda" {
        // Wave512 row stride reads runtime blockDim, safe across overrides.
        let plan = lower(&topk_graph(512, 8), 0, &[(Rows, 8)], &dev).unwrap();
        let Source::Fixed { text, .. } = plan.steps[0].kernel.source() else {
            panic!("expected fixed source");
        };
        let src = text[tessera_lower::Backend::Cuda];
        assert!(src.contains("blockIdx.x * (blockDim.x >> 5u) + warp"));
    }
    let big = lower(&topk_graph(4096, 8), 0, &[(Rows, 2)], &dev).unwrap();
    assert!(
        big.steps.iter().all(|s| s.kernel.name() != topk_name),
        "width=4096 must not pick {topk_name}"
    );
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
        &topk_graph(32, 4),
        0,
        &[(Rows, 1)],
        &Device::guess(&settings),
    )
    .unwrap();
    let platform = open(probe, &settings).unwrap().platform();
    let dev = Device::guess(&settings).on(platform);
    let dev_w_bf16 = dev.clone().pinned(Pins::all(BF16_FORM));
    let dev_full_bf16 = dev.clone().pinned(
        Pins::all(BF16_FORM)
            .activations(BF16_FORM)
            .outputs(BF16_FORM),
    );
    let dev_act_bf16_out_f32 = dev.clone().pinned(
        Pins::all(BF16_FORM)
            .activations(BF16_FORM)
            .outputs(F32_FORM),
    );
    let named = tessera_lower::Backend::named(backend.name()).unwrap();
    // Each knob end alone, then the mixed set.
    let mut tunes = module("kernels/route", named).unwrap().sweep();
    tunes.push(TUNES[1].0.iter().map(|k| k.to_string()).collect());
    let mut rng = Noise(7331);
    let route_name = format!("{prefix}_moe_route");
    let topk_name = format!("{prefix}_topk_small");

    // 1. Legacy F32 routes (with optional BF16 bias weight).
    for (rows, width, k, bias, scale, use_bf16_bias) in [
        (1usize, 128usize, 8usize, true, 8.0f32, false),
        (4, 128, 8, true, 8.0, true),
        (64, 128, 8, true, 8.0, false),
        (4, 64, 4, false, 1.0, false),
        (3, 512, 16, true, 2.5, false),
        (4, 576, 8, true, 2.5, false),
    ] {
        let g = route_graph(width as u64, k as u64, bias, scale);
        let d = if use_bf16_bias { &dev_w_bf16 } else { &dev };

        let mut sc: Vec<f32> = (0..rows * width)
            .map(|_| 0.1 + 0.8 * rng.draw().abs())
            .collect();
        sc[0] = 0.75;
        sc[3] = 0.75;
        sc[width - 1] = f32::NEG_INFINITY;
        let inputs = vec![Tensor::f32(vec![rows, width], sc)];
        let weights = if bias {
            let mut bv: Vec<f32> = (0..width)
                .map(|i| ((i % 7) as f32 - 3.0) * 0.0625)
                .collect();
            bv[0] = 0.125;
            bv[3] = 0.125;
            vec![Tensor::f32(vec![width], bv)]
        } else {
            vec![]
        };
        let want = run(&g, &weights, 0, &inputs).unwrap();
        for knobs in &tunes {
            let plan = lower(&g, 0, &[(Rows, rows as u64)], &tuned(d, knobs)).unwrap();
            assert_eq!(plan.steps.len(), 1);
            assert_eq!(plan.steps[0].kernel.name(), route_name);
            assert_eq!(step_mode_flags(&plan.steps[0]), 1);
            let mut runner = open(plan, &settings).unwrap();
            for (i, w) in weights.iter().enumerate() {
                runner.load(i as u32, w.view()).unwrap();
            }
            let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
            let got = runner.run(&views).unwrap();

            let g_diff = max_abs_diff(got[0].floats().unwrap(), want[0].floats().unwrap());
            let tol = if use_bf16_bias { 2e-2 } else { 1e-5 };
            assert!(
                g_diff < tol,
                "{knobs:?} w={width} k={k} bf16_bias={use_bf16_bias} gates diff={g_diff}"
            );
            assert_eq!(
                got[1].indices().unwrap(),
                want[1].indices().unwrap(),
                "{knobs:?} w={width} k={k} ids mismatch"
            );
        }
    }

    // 2. BF16 storage routes against exact typed CPU oracle.
    for (rows, width, k, bias, scale, want_entry) in [
        (
            4usize,
            128usize,
            8usize,
            true,
            8.0f32,
            "rocm_route_wave_bf16",
        ),
        (16, 512, 10, false, 1.0, "rocm_route_wave512"),
        (3, 512, 16, true, 2.5, "rocm_route_wave512"),
        (4, 576, 8, true, 2.5, "rocm_route_wide_bf16"),
    ] {
        let g = route_graph_typed(width as u64, k as u64, bias, scale, DType::Bf16);
        let mut sc: Vec<f32> = (0..rows * width)
            .map(|_| 0.1 + 0.8 * rng.draw().abs())
            .collect();
        sc[0] = 0.75;
        sc[3] = 0.75;
        sc[width - 1] = f32::NEG_INFINITY;
        let (sc_wide, sc_bf16) = bf16_tensor(vec![rows, width], &sc);
        let bv_vec: Vec<f32> = (0..width)
            .map(|i| ((i % 7) as f32 - 3.0) * 0.0625)
            .collect();
        let (bv_wide, bv_bf16) = bf16_tensor(vec![width], &bv_vec);
        let has_scale = (scale - 1.0).abs() > 0.0;
        let (want_g, want_i) = typed_route_oracle(
            &sc_wide,
            bias.then_some(bv_wide.as_slice()),
            rows,
            width,
            k,
            scale,
            has_scale,
            true,
            true,
            bias,
            has_scale,
            true,
        );
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev_full_bf16).unwrap();
        assert_eq!(plan.steps.len(), 1);
        assert_eq!(step_entry(&plan.steps[0]), want_entry);
        assert_eq!(plan.inputs[0].form.name(), "bf16");
        assert_eq!(plan.steps[0].write.form.name(), "bf16");
        assert_eq!(plan.outputs[0].slot.form.name(), "bf16");
        assert_ne!(step_mode_flags(&plan.steps[0]) & (1 << 8), 0);
        assert_ne!(step_mode_flags(&plan.steps[0]) & (1 << 9), 0);
        let mut runner = open(plan, &settings).unwrap();
        let got = if bias {
            runner.run(&[sc_bf16.view(), bv_bf16.view()]).unwrap()
        } else {
            runner.run(&[sc_bf16.view()]).unwrap()
        };
        assert_eq!(
            got[1].indices().unwrap(),
            want_i.as_slice(),
            "bf16 w={width} k={k} ids mismatch"
        );
        let got_g = got[0].view().to_f32().unwrap();
        assert!(got_g.iter().all(|&v| v == rbf16(v)));
        let g_diff = max_abs_diff(&got_g, &want_g);
        assert!(g_diff < 1e-5, "bf16 w={width} k={k} gates diff={g_diff}");
    }

    // 3. Misaligned BF16 view (+2B offset hits scalar path).
    {
        let (rows, width, k) = (8usize, 512usize, 10usize);
        let g = route_graph_typed(width as u64, k as u64, false, 1.0, DType::Bf16);
        let mut sc: Vec<f32> = (0..rows * width)
            .map(|_| 0.1 + 0.8 * rng.draw().abs())
            .collect();
        sc[0] = 0.75;
        sc[7] = 0.75;
        sc[width - 1] = f32::NEG_INFINITY;
        let (sc_wide, sc_bf16) = bf16_tensor(vec![rows, width], &sc);
        let (want_g, want_i) = typed_route_oracle(
            &sc_wide, None, rows, width, k, 1.0, false, true, false, false, false, true,
        );
        let mut plan = lower(&g, 0, &[(Rows, rows as u64)], &dev_full_bf16).unwrap();
        shift_input0_bytes(&mut plan, 2);
        assert_eq!(plan.steps.len(), 1);
        assert_eq!(step_entry(&plan.steps[0]), "rocm_route_wave512");
        assert_eq!(step_read0_byte_offset(&plan.steps[0]), 2);
        assert_eq!(plan.steps[0].write.form.name(), "bf16");
        assert_eq!(plan.outputs[0].slot.form.name(), "bf16");
        let mut runner = open(plan, &settings).unwrap();
        let got = runner.run(&[sc_bf16.view()]).unwrap();
        assert_eq!(
            got[1].indices().unwrap(),
            want_i.as_slice(),
            "misaligned bf16 wave512 ids mismatch"
        );
        let got_g = got[0].view().to_f32().unwrap();
        assert!(got_g.iter().all(|&v| v == rbf16(v)));
        let g_diff = max_abs_diff(&got_g, &want_g);
        assert!(g_diff < 1e-5, "misaligned bf16 wave512 gates diff={g_diff}");
    }

    // 4. Swallowed BF16 Add tie-break counterexample across all entries.
    for (width, want_bf16_entry) in [
        (128usize, "rocm_route_wave_bf16"),
        (512, "rocm_route_wave512"),
        (576, "rocm_route_wide_bf16"),
    ] {
        let mut sc = vec![0.25f32; width];
        sc[0] = 1.0;
        sc[1] = 1.0;
        let mut bv = vec![0.0f32; width];
        bv[1] = 1.0 / 512.0; // 2^-9, exact in BF16 (0x3b00)
        let (_, sc_bf16) = bf16_tensor(vec![1, width], &sc);
        let (_, bv_bf16) = bf16_tensor(vec![width], &bv);
        let w_bias = Tensor::f32(vec![width], bv.clone());

        // F32 Add picks ID 1.
        let g_f32 = route_graph(width as u64, 1, true, 1.0);
        let plan_f32 = lower(&g_f32, 0, &[(Rows, 1)], &dev_w_bf16).unwrap();
        let mut r_f32 = open(plan_f32, &settings).unwrap();
        r_f32.load(0, w_bias.view()).unwrap();
        let got_f32 = r_f32
            .run(&[Tensor::f32(vec![1, width], sc.clone()).view()])
            .unwrap();
        assert_eq!(
            got_f32[1].indices().unwrap(),
            &[1usize],
            "F32 Add tie-break w={width} expected ID 1"
        );

        // BF16 Add rounds to 1 and picks ID 0.
        let g_bf16 = route_graph_typed(width as u64, 1, true, 1.0, DType::Bf16);
        let plan_bf16 = lower(&g_bf16, 0, &[(Rows, 1)], &dev_full_bf16).unwrap();
        assert_eq!(step_entry(&plan_bf16.steps[0]), want_bf16_entry);
        assert_ne!(step_mode_flags(&plan_bf16.steps[0]) & (1 << 10), 0);
        let mut r_bf16 = open(plan_bf16, &settings).unwrap();
        let got_bf16 = r_bf16.run(&[sc_bf16.view(), bv_bf16.view()]).unwrap();
        assert_eq!(
            got_bf16[1].indices().unwrap(),
            &[0usize],
            "BF16 Add tie-break w={width} expected ID 0"
        );
    }

    // 5. Swallowed BF16 UnitSum before F32 Scale.
    for (width, want_entry) in [
        (128usize, "rocm_route_wave_bf16"),
        (512, "rocm_route_wave512"),
        (576, "rocm_route_wide_bf16"),
    ] {
        let mut sc = vec![0.0f32; width];
        sc[0] = 1.0;
        sc[1] = 2.0;
        let (sc_wide, sc_bf16) = bf16_tensor(vec![1, width], &sc);
        let (want_g, want_i) = typed_route_oracle(
            &sc_wide, None, 1, width, 2, 2.5, true, true, false, false, true, false,
        );
        let g = route_graph_typed(width as u64, 2, false, 2.5, DType::Bf16);
        let plan = lower(&g, 0, &[(Rows, 1)], &dev_act_bf16_out_f32).unwrap();
        assert_eq!(step_entry(&plan.steps[0]), want_entry);
        assert_ne!(step_mode_flags(&plan.steps[0]) & (1 << 11), 0);
        assert_eq!(step_mode_flags(&plan.steps[0]) & (1 << 9), 0);
        assert_eq!(plan.steps[0].write.form.name(), "f32");
        let mut runner = open(plan, &settings).unwrap();
        let got = runner.run(&[sc_bf16.view()]).unwrap();
        assert_eq!(got[1].indices().unwrap(), want_i.as_slice());
        let g_diff = max_abs_diff(got[0].floats().unwrap(), &want_g);
        assert!(
            g_diff < 1e-6,
            "BF16 UnitSum->F32 Scale w={width} diff={g_diff} got={:?} want={want_g:?}",
            got[0].floats().unwrap()
        );
    }

    // 6. Standalone TopK (F32 + BF16 aligned + BF16 misaligned wave512).
    for (rows, width, k) in [
        (2usize, 8usize, 2usize),
        (4, 256, 8),
        (3, 512, 16),
        (2, 4, 6),
    ] {
        let g = topk_graph(width as u64, k as u64);

        let mut sc: Vec<f32> = (0..rows * width).map(|_| rng.draw()).collect();
        sc[0] = 1.0;
        if width > 2 {
            sc[2] = 1.0;
            sc[width - 1] = f32::NEG_INFINITY;
        }
        let inputs = vec![Tensor::f32(vec![rows, width], sc)];
        let want = run(&g, &[], 0, &inputs).unwrap();
        for knobs in &tunes {
            let plan = lower(&g, 0, &[(Rows, rows as u64)], &tuned(&dev, knobs)).unwrap();
            assert_eq!(plan.steps.len(), 1);
            assert_eq!(plan.steps[0].kernel.name(), topk_name);
            assert_eq!(step_mode_flags(&plan.steps[0]), 0);
            let mut runner = open(plan, &settings).unwrap();
            let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
            let got = runner.run(&views).unwrap();
            assert_eq!(
                got[0].indices().unwrap(),
                want[0].indices().unwrap(),
                "{knobs:?} topk w={width} k={k} mismatch"
            );
        }
    }

    for (rows, width, k, want_entry) in [
        (4usize, 128usize, 8usize, "rocm_route_wave_bf16"),
        (8, 512, 10, "rocm_route_wave512"),
        (4, 576, 8, "rocm_route_wide_bf16"),
    ] {
        let g = topk_graph_typed(width as u64, k as u64, DType::Bf16);
        let mut sc: Vec<f32> = (0..rows * width).map(|_| rng.draw()).collect();
        sc[0] = 1.0;
        sc[5] = 1.0;
        sc[width - 1] = f32::NEG_INFINITY;
        let (sc_wide, sc_bf16) = bf16_tensor(vec![rows, width], &sc);
        let (_, want_i) = typed_route_oracle(
            &sc_wide, None, rows, width, k, 1.0, false, true, false, false, false, false,
        );
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        assert_eq!(plan.steps.len(), 1);
        assert_eq!(step_entry(&plan.steps[0]), want_entry);
        assert_eq!(step_mode_flags(&plan.steps[0]), 1 << 8);
        let mut runner = open(plan, &settings).unwrap();
        let got = runner.run(&[sc_bf16.view()]).unwrap();
        assert_eq!(
            got[0].indices().unwrap(),
            want_i.as_slice(),
            "bf16 topk w={width} k={k} mismatch"
        );
    }

    // Misaligned BF16 standalone TopK on width=512 (+2B offset).
    {
        let (rows, width, k) = (4usize, 512usize, 10usize);
        let g = topk_graph_typed(width as u64, k as u64, DType::Bf16);
        let mut sc: Vec<f32> = (0..rows * width).map(|_| rng.draw()).collect();
        sc[0] = 1.0;
        sc[7] = 1.0;
        let (sc_wide, sc_bf16) = bf16_tensor(vec![rows, width], &sc);
        let (_, want_i) = typed_route_oracle(
            &sc_wide, None, rows, width, k, 1.0, false, true, false, false, false, false,
        );
        let mut plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        shift_input0_bytes(&mut plan, 2);
        assert_eq!(step_entry(&plan.steps[0]), "rocm_route_wave512");
        assert_eq!(step_read0_byte_offset(&plan.steps[0]), 2);
        assert_eq!(step_mode_flags(&plan.steps[0]), 1 << 8);
        let mut runner = open(plan, &settings).unwrap();
        let got = runner.run(&[sc_bf16.view()]).unwrap();
        assert_eq!(
            got[0].indices().unwrap(),
            want_i.as_slice(),
            "misaligned bf16 topk wave512 mismatch"
        );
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
