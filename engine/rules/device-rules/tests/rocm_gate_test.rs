//! Selection and ROCm GPU parity tests for `rocm_gate`.

use tessera_device_rules::rocm_gate_source;
use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::Platform;
use tessera_graph::DimName::{self, Hidden, Rows};
use tessera_graph::{Act, DType, Dim, EntryKind, Graph, PathSeg, Port, Role, TensorType};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Device, Limits, Pins, Settings, lower};
use tessera_run::open;
use tessera_run::testing::runs;
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{Model, Norm, Weights};

const SLOTS: DimName = DimName::named("Slots");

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
    let src = rocm_gate_source();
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

#[test]
fn rocm_gate_parity() {
    if picked() != Some(Backend::Rocm) {
        return;
    }
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Rocm)) else {
        return;
    };
    let probe = lower(
        &rms_concat_graph(64, 0, 0),
        0,
        &[(Rows, 1)],
        &Device::guess(&settings),
    )
    .unwrap();
    let platform = open(probe, &settings).unwrap().platform();
    let dev = Device::guess(&settings).on(platform);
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
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        assert_eq!(plan.steps.len(), 1);
        assert_eq!(plan.steps[0].kernel.name(), "rocm_rms_concat");
        let second = if slots > 0 {
            draw(vec![rows, slots, width], &mut rng)
        } else {
            draw(vec![rows, width], &mut rng)
        };
        let inputs = vec![draw(vec![rows, width], &mut rng), second];
        let want = run(&g, &[], 0, &inputs).unwrap();
        let mut runner = open(plan, &settings).unwrap();
        let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
        let got = runner.run(&views).unwrap();
        let diff = max_abs_diff(got[0].floats().unwrap(), want[0].floats().unwrap());
        assert!(
            diff < 1e-5,
            "rms_concat w={width} slots={slots} diff={diff}"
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
        let d = if bf16 { &dev_bf16 } else { &dev };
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
        let mut runner = open(plan, &settings).unwrap();
        for (i, w) in weights.iter().enumerate() {
            runner.load(i as u32, w.view()).unwrap();
        }
        let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
        let got = runner.run(&views).unwrap();
        let diff = max_abs_diff(got[0].floats().unwrap(), want[0].floats().unwrap());
        assert!(
            diff < 2e-5,
            "gate w={width} mode={mode} norm={norm} bf16={bf16} diff={diff}"
        );
    }
}
