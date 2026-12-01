//! Verifies native Metal GQA split-K decode and FlashAttention-2 prefill.

use tessera_attention as _;
use tessera_kernels as _;
use tessera_metal_attention as _;

use tessera_graph::Dim;
use tessera_graph::DimName::{Context, Rows, Segments, Seqs};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, FP8_FORM, Load};
use tessera_lower::kept::{self, Layout};
use tessera_lower::{
    Backend, Device, Knobs, Limits, Pick, Pins, Plan, Platform, Settings, View, lower,
};
use tessera_run::{Run, open};
use tessera_run_device::testing::{host, runs};
use tessera_testkit::{Noise, graphs, max_abs_diff};

fn build_rows(segs: &[(u32, u32, u32)]) -> (Vec<u32>, Vec<u32>) {
    let (mut sl, mut po) = (Vec::new(), Vec::new());
    for &(slot, start, count) in segs {
        for i in 0..count {
            sl.push(slot);
            po.push(start + i);
        }
    }
    (sl, po)
}

fn eval_plan(
    state: &mut Option<Box<dyn Run>>,
    plan: Plan,
    settings: &Settings,
    inputs: &[Tensor],
) -> Tensor {
    if let Some(exec) = state.as_mut() {
        exec.replan(&plan).unwrap();
    } else {
        let mut exec = open(plan.clone(), settings).unwrap();
        if let Some(tbl) = plan.table {
            let rev: Vec<u8> = (0..tbl.len as u32)
                .rev()
                .flat_map(u32::to_le_bytes)
                .collect();
            exec.held_mut().upload(tbl, &rev).unwrap();
        }
        *state = Some(exec);
    }
    let views: Vec<View> = inputs.iter().map(Tensor::view).collect();
    state.as_mut().unwrap().run(&views).unwrap().remove(0)
}

#[test]
fn attn_metal_matches() {
    let Some(settings) = runs()
        .into_iter()
        .find(|s| matches!(s.backend, Pick::Gpu(Backend::Metal)))
    else {
        return;
    };
    let mut draws = Noise(83);
    let fill = |shape: Vec<usize>, d: &mut Noise| {
        let len: usize = shape.iter().product();
        Tensor::f32(shape, (0..len).map(|_| d.draw()).collect())
    };
    let layouts: [&'static dyn Layout; 2] = [&kept::Dense, &kept::PAGED16];
    let forms: [(Option<&'static dyn Load>, f32); 3] = [
        (None, 5e-3),
        (Some(BF16_FORM), 3e-2),
        (Some(FP8_FORM), 5e-2),
    ];
    for &(heads, kv_heads, width) in &[(4u64, 2u64, 64u64), (8, 2, 128), (6, 1, 256)] {
        let g =
            graphs::gqa_attend_rows(&[Dim::bounded(Rows, 64)], [heads, kv_heads, width], 128, 4);
        for (kv_form, tol) in forms {
            let pins = kv_form.map_or_else(Pins::default, |f| Pins::default().kept(f));
            for layout in layouts {
                let mut store = Store::default();
                let mut runner = None;
                for segs in [
                    &[(0u32, 0u32, 24u32), (2, 0, 18)][..],
                    &[(0, 24, 1), (2, 18, 1)][..],
                    &[(0, 25, 4), (2, 19, 3)][..],
                ] {
                    let (slots, positions) = build_rows(segs);
                    let n = slots.len();
                    let ctx = segs.iter().map(|&(_, s, c)| (s + c) as u64).max().unwrap();
                    let inputs = [
                        fill(vec![n, heads as usize, width as usize], &mut draws),
                        fill(vec![n, kv_heads as usize, width as usize], &mut draws),
                        fill(vec![n, kv_heads as usize, width as usize], &mut draws),
                        Tensor::u32(vec![n], slots),
                        Tensor::u32(vec![n], positions),
                    ];
                    let want = run_kept(&g, &[], &mut store, 0, &inputs).unwrap();
                    let sizes = [
                        (Seqs, 4),
                        (Rows, n as u64),
                        (Context, ctx),
                        (Segments, segs.len() as u64),
                    ];
                    let mut device = Device::guess(&settings).pinned(pins.clone());
                    device.kept = layout;
                    let plan = lower(&g, 0, &sizes, &device).unwrap();
                    let want_k = if n > 16 {
                        "attn_metal_pf"
                    } else {
                        "attn_metal_dec"
                    };
                    let deferred = n > 16
                        && layout.name() == "dense"
                        && width == 128
                        && kv_form.is_none_or(|f| f.name() == "bf16");
                    if !deferred {
                        assert!(plan.steps.iter().any(|s| s.kernel.name() == want_k));
                    }
                    let got = eval_plan(&mut runner, plan, &settings, &inputs);
                    let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
                    assert!(off < tol, "d={width} {} n={n}: off {off:e}", layout.name());
                }
            }
        }
    }
    // Split-K decode at long context.
    for &(heads, count) in &[(8u64, 1u32), (6, 6)] {
        let g_long = graphs::gqa_attend_rows(&[Dim::bounded(Rows, 600)], [heads, 1, 256], 600, 2);
        let mut store = Store::default();
        let mut runner = None;
        for &(start, cnt) in &[(0u32, 550u32), (550u32, count)] {
            let (slots, positions) = build_rows(&[(0, start, cnt)]);
            let n = slots.len();
            let inputs = [
                fill(vec![n, heads as usize, 256], &mut draws),
                fill(vec![n, 1, 256], &mut draws),
                fill(vec![n, 1, 256], &mut draws),
                Tensor::u32(vec![n], slots),
                Tensor::u32(vec![n], positions),
            ];
            let want = run_kept(&g_long, &[], &mut store, 0, &inputs).unwrap();
            let sizes = [
                (Seqs, 2),
                (Rows, n as u64),
                (Context, (start + cnt) as u64),
                (Segments, 1),
            ];
            let mut device = Device::guess(&settings).pinned(Pins::default().kept(FP8_FORM));
            device.kept = &kept::PAGED16;
            let plan = lower(&g_long, 0, &sizes, &device).unwrap();
            if cnt <= 16 {
                let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
                assert!(
                    names.contains(&"attn_metal_dec"),
                    "expected attn_metal_dec, got {names:?}"
                );
                assert!(
                    names.contains(&"attn_metal_reduce"),
                    "expected attn_metal_reduce, got {names:?}"
                );
            } else {
                assert!(
                    plan.steps
                        .iter()
                        .any(|s| s.kernel.name() == "attn_metal_pf")
                );
            }
            let got = eval_plan(&mut runner, plan, &settings, &inputs);
            let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
            assert!(off < 5e-2, "split-K h={heads} n={n}: off {off:e}");
        }
    }
}

fn metal_dev(arch: &str, knobs: Knobs) -> Device {
    let mut dev = Device::guess(&host())
        .on(Platform {
            backend: "metal".into(),
            arch: arch.into(),
            name: format!("Apple {arch}"),
            units: 20,
            bandwidth: 273e9,
            ..Platform::assumed(Limits::assumed())
        })
        .pinned(Pins::default().kept(BF16_FORM));
    dev.knobs = knobs;
    dev
}

fn attn_splits(plan: &Plan) -> usize {
    plan.steps
        .iter()
        .find(|s| s.kernel.name() == "attn_metal_reduce")
        .map_or(1, |s| s.kernel.sizes()[1])
}

fn mla_splits(plan: &Plan) -> usize {
    plan.steps
        .iter()
        .find(|s| s.kernel.name() == "mla_metal_reduce")
        .map_or(1, |s| s.kernel.sizes()[1])
}

#[test]
fn knobs_override_attn_schedule() {
    let g = graphs::gqa_attend_rows(&[Dim::bounded(Rows, 64)], [8, 2, 64], 2048, 2);
    let run_plan = |rows: u64, ctx: u64, specs: &[&str]| {
        let mut knobs = Knobs::default();
        for spec in specs {
            knobs.parse(spec).unwrap();
        }
        let dev = metal_dev("apple9", knobs);
        let sizes = [(Seqs, 2), (Rows, rows), (Context, ctx), (Segments, 1)];
        lower(&g, 0, &sizes, &dev).unwrap()
    };

    // Default at ctx=2048 uses split-K decode with splits=8.
    let p_base = run_plan(1, 2048, &[]);
    assert_eq!(attn_splits(&p_base), 8);

    // splits=1 disables split-K reduction.
    let p_s1 = run_plan(1, 2048, &["attn_metal:splits=1"]);
    assert_eq!(attn_splits(&p_s1), 1);

    // split_min_keys=256 enables split-K at ctx=384.
    assert_eq!(attn_splits(&run_plan(1, 384, &[])), 1);
    assert!(attn_splits(&run_plan(1, 384, &["attn_metal:split_min_keys=256"])) >= 1);

    // split_goal=4 lowers auto splits to 2 for kv_heads=2.
    let p_g4 = run_plan(1, 2048, &["attn_metal:split_goal=4"]);
    assert_eq!(attn_splits(&p_g4), 2);

    // prefill_min_rows=8 switches rows=8 from decode to prefill.
    let p_pf = run_plan(8, 2048, &["attn_metal:prefill_min_rows=8"]);
    assert!(
        p_pf.steps
            .iter()
            .any(|s| s.kernel.name() == "attn_metal_pf")
    );
}

#[test]
fn knobs_override_mla_schedule() {
    let g = graphs::mla_attend_rows(&[Dim::bounded(Rows, 64)], 16, 2048, 2);
    let run_plan = |arch: &str, rows: u64, ctx: u64, specs: &[&str]| {
        let mut knobs = Knobs::default();
        for spec in specs {
            knobs.parse(spec).unwrap();
        }
        let dev = metal_dev(arch, knobs);
        let sizes = [(Seqs, 2), (Rows, rows), (Context, ctx), (Segments, 1)];
        lower(&g, 0, &sizes, &dev).unwrap()
    };

    // Default at ctx=2048 uses split-K with splits=16.
    assert_eq!(mla_splits(&run_plan("apple9", 1, 2048, &[])), 16);

    // splits=4 overrides auto split-K count.
    assert_eq!(
        mla_splits(&run_plan("apple9", 1, 2048, &["mla_metal:splits=4"])),
        4
    );

    // split_goal=8 lowers auto splits to 8 for hgroups=1.
    assert_eq!(
        mla_splits(&run_plan("apple9", 1, 2048, &["mla_metal:split_goal=8"])),
        8
    );

    // split_min_keys=512 disables split-K at ctx=384.
    assert_eq!(mla_splits(&run_plan("apple9", 1, 384, &[])), 3);
    assert_eq!(
        mla_splits(&run_plan(
            "apple9",
            1,
            384,
            &["mla_metal:split_min_keys=512"]
        )),
        1
    );

    // Scoped rows=1,chip=apple9 applies only on matching target.
    let scoped = &["mla_metal:splits=4,rows=1,chip=apple9"];
    assert_eq!(mla_splits(&run_plan("apple9", 1, 2048, scoped)), 4);
    assert_eq!(mla_splits(&run_plan("apple8", 1, 2048, scoped)), 16);
    assert_eq!(mla_splits(&run_plan("apple9", 2, 2048, scoped)), 16);
}

#[test]
fn knobs_scoped_rows_chip() {
    let g = graphs::gqa_attend_rows(&[Dim::bounded(Rows, 64)], [8, 2, 64], 2048, 2);
    let mut knobs = Knobs::default();
    knobs
        .parse("attn_metal:splits=4,rows=1,chip=apple9")
        .unwrap();
    knobs
        .parse("attn_metal:prefill_min_rows=8,rows=8,chip=apple9")
        .unwrap();

    let lower_at = |arch: &str, rows: u64| {
        let dev = metal_dev(arch, knobs.clone());
        let sizes = [(Seqs, 2), (Rows, rows), (Context, 2048), (Segments, 1)];
        lower(&g, 0, &sizes, &dev).unwrap()
    };

    // Matching (rows, chip) applies scoped overrides.
    assert_eq!(attn_splits(&lower_at("apple9", 1)), 4);
    assert!(
        lower_at("apple9", 8)
            .steps
            .iter()
            .any(|s| s.kernel.name() == "attn_metal_pf")
    );

    // Non-matching chip falls back to defaults.
    assert_eq!(attn_splits(&lower_at("apple8", 1)), 8);
    assert!(
        lower_at("apple8", 8)
            .steps
            .iter()
            .any(|s| s.kernel.name() == "attn_metal_dec")
    );

    // Non-matching rows falls back to defaults.
    assert_eq!(attn_splits(&lower_at("apple9", 2)), 8);
}

#[test]
fn knobs_tuned_parity() {
    let Some(settings) = runs()
        .into_iter()
        .find(|s| matches!(s.backend, Pick::Gpu(Backend::Metal)))
    else {
        return;
    };
    let mut draws = Noise(257);
    let fill = |shape: Vec<usize>, d: &mut Noise| {
        let len: usize = shape.iter().product();
        Tensor::f32(shape, (0..len).map(|_| d.draw()).collect())
    };
    let g = graphs::gqa_attend_rows(&[Dim::bounded(Rows, 600)], [8, 2, 64], 600, 2);
    let mut store = Store::default();
    let mut runner = None;

    // Prefill 550 tokens then run tuned decode steps.
    let steps: &[(u32, u32, &[&str], &str)] = &[
        (0, 550, &[], "attn_metal_pf"),
        (550, 1, &["attn_metal:splits=1"], "attn_metal_dec"),
        (551, 1, &["attn_metal:splits=2"], "attn_metal_reduce"),
        (552, 8, &["attn_metal:prefill_min_rows=8"], "attn_metal_pf"),
    ];
    for &(start, cnt, specs, expect_k) in steps {
        let (slots, positions) = build_rows(&[(0, start, cnt)]);
        let n = slots.len();
        let inputs = [
            fill(vec![n, 8, 64], &mut draws),
            fill(vec![n, 2, 64], &mut draws),
            fill(vec![n, 2, 64], &mut draws),
            Tensor::u32(vec![n], slots),
            Tensor::u32(vec![n], positions),
        ];
        let want = run_kept(&g, &[], &mut store, 0, &inputs).unwrap();
        let sizes = [
            (Seqs, 2),
            (Rows, n as u64),
            (Context, (start + cnt) as u64),
            (Segments, 1),
        ];
        let mut dev = Device::guess(&settings).pinned(Pins::default().kept(BF16_FORM));
        for spec in specs {
            dev.knobs.parse(spec).unwrap();
        }
        let plan = lower(&g, 0, &sizes, &dev).unwrap();
        assert!(plan.steps.iter().any(|s| s.kernel.name() == expect_k));
        let got = eval_plan(&mut runner, plan, &settings, &inputs);
        let got_f = got.floats().unwrap();
        let want_f = want[0].floats().unwrap();
        assert_eq!(got_f.len(), want_f.len());
        assert!(got_f.iter().all(|v| v.is_finite()), "non-finite {specs:?}");
        assert!(want_f.iter().all(|v| v.is_finite()));
        let off = max_abs_diff(got_f, want_f);
        assert!(off < 3e-2, "{specs:?} cnt={cnt}: off {off:e}");
    }
}
