//! Dense Metal trellis decode, prefill, and Hadamard fusion parity.

use tessera_kernels as _;
use tessera_linear as _;
use tessera_metal_linear as _;

use tessera_codegen::trellis::{INPUT_SIDE, packed};
use tessera_graph::DimName::{Ffn, Hidden, Rows};
use tessera_interp::{Tensor, run};
use tessera_lower::form::named;
use tessera_lower::{Device, Knobs, Limits, Pins, Plan, Platform, Source, Weight, lower};
use tessera_run::open;
use tessera_run_device::testing::{host, runs};
use tessera_testkit::graphs::picked_trellis;
use tessera_testkit::{Noise, cosine_f32};
use tessera_trace::{
    DType, Dim, EntryKind, Graph, Linear, Model, Port, Role, TensorType, Vector, Weights,
};

const RULE: &str = "trellis_metal";
const PICKED_RULE: &str = "picked_trellis_metal";
const INP: usize = 256;
const OUT: usize = 128;

#[derive(Weights)]
struct DenseWeights {
    #[shape(Hidden, Ffn)]
    w: Linear,
    #[shape(Hidden)]
    su: Vector,
    #[shape(Ffn)]
    sv: Vector,
}

/// Mode: 0 plain, 1 rotated, 2 rotated without trailing `sv`.
fn dense_graph_shape(mode: u8, inp: usize, out: usize) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, 128),
        Dim::fixed(Hidden, inp as u64),
        Dim::fixed(Ffn, out as u64),
    ]);
    let w: DenseWeights = tessera_trace::declare(&m);
    let ty = TensorType::new([Rows, Hidden], DType::F32);
    let [x] = m.entry(
        EntryKind::Forward,
        [Port {
            role: Role::Logits,
            ty,
        }],
    );
    let y = match mode {
        0 => x.matmul(&w.w),
        1 => x
            .mul_vector(&w.su)
            .hadamard(128)
            .matmul(&w.w)
            .hadamard(128)
            .mul_vector(&w.sv),
        _ => x.mul_vector(&w.su).hadamard(128).matmul(&w.w).hadamard(128),
    };
    m.finish([(Role::Logits, &y)])
}

fn dense_graph(mode: u8) -> Graph {
    dense_graph_shape(mode, INP, OUT)
}

fn rule_entries(plan: &Plan, rule: &str) -> Vec<&'static str> {
    plan.steps
        .iter()
        .filter_map(|s| match s.kernel.source() {
            Source::Fixed { entry, .. } if s.rule == rule => Some(entry),
            _ => None,
        })
        .collect()
}

fn entries(plan: &Plan) -> Vec<&'static str> {
    rule_entries(plan, RULE)
}

fn fill_f32(shape: Vec<usize>, draws: &mut Noise) -> Tensor {
    let data = (0..shape.iter().product()).map(|_| draws.draw()).collect();
    Tensor::f32(shape, data)
}

fn pack_codes(bits: usize, draws: &mut Noise) -> Vec<u8> {
    let len = OUT * INP * bits / 8;
    let codes: Vec<u8> = (0..len).map(|_| (draws.draw() * 256.0) as u8).collect();
    packed(INP, OUT, INPUT_SIDE, &codes)
}

#[test]
fn metal_trellis_matches_cpu() {
    let Some(settings) = runs().into_iter().find(|s| s.gpu().is_some()) else {
        return;
    };
    let mut draws = Noise(71);
    let su = fill_f32(vec![INP], &mut draws);
    let sv = fill_f32(vec![OUT], &mut draws);

    let cases: &[(&str, usize, u8, &[usize])] = &[
        ("trellis_k2_pmcgx", 2, 1, &[1, 2, 3, 5, 8, 12, 24, 40]),
        ("trellis_k3_pmcgx", 3, 1, &[1, 2, 4, 7, 8, 24, 40]),
        ("trellis_k4_pmcgx", 4, 2, &[1, 3, 8, 12, 40]),
        ("trellis_k3", 3, 0, &[1, 6, 12, 40]),
        ("trellis_k2_mul1", 2, 1, &[1, 4, 24]),
    ];

    for &(form_name, bits, mode, row_counts) in cases {
        let g = dense_graph(mode);
        let form = named(form_name).unwrap();
        let raw = pack_codes(bits, &mut draws);
        let w_f32 = Tensor::f32(vec![OUT, INP], form.unpack_all(&raw));
        let weights = [w_f32, su.clone(), sv.clone()];
        let dev = Device::guess(&settings)
            .favoring(RULE)
            .pinned(Pins::default().pin("w", form));

        for &rows in row_counts {
            let x = fill_f32(vec![rows, INP], &mut draws);
            let want = run(&g, &weights, 0, std::slice::from_ref(&x)).unwrap();
            let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
            if dev.platform.backend == "metal" {
                let got_entries = entries(&plan);
                assert!(!got_entries.is_empty(), "{form_name} mode={mode} m={rows}");
                if rows <= 8 {
                    assert_eq!(got_entries[0], "tm_turn_in_swiz");
                } else if rows > 16 {
                    assert_eq!(got_entries[0], "tm_turn_in_pf");
                }
            }
            let mut runner = open(plan, &settings).unwrap();
            runner
                .load_weight(0, &Weight::Packed(form, raw.clone()))
                .unwrap();
            runner.load_weight(1, &Weight::Floats(su.clone())).unwrap();
            runner.load_weight(2, &Weight::Floats(sv.clone())).unwrap();
            let got = runner.run(&[x.view()]).unwrap().remove(0);
            let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
            assert!(
                cos > 0.999,
                "{form_name} mode={mode} m={rows}: cosine {cos}"
            );
        }
    }
}

fn metal_dev(arch: &str, rule: &str, form_name: &str, knobs: Knobs) -> Device {
    let mut dev = Device::guess(&host())
        .on(Platform {
            backend: "metal".into(),
            arch: arch.into(),
            name: format!("Apple {arch}"),
            units: 20,
            bandwidth: 273e9,
            ..Platform::assumed(Limits::assumed())
        })
        .favoring(rule)
        .pinned(Pins::default().pin("w", named(form_name).unwrap()));
    dev.knobs = knobs;
    dev
}

fn dense_splits(plan: &Plan) -> usize {
    plan.steps
        .iter()
        .find(|s| s.rule == RULE && s.kernel.name() == "trellis_reduce")
        .map_or(1, |s| s.kernel.sizes()[2])
}

#[test]
fn knobs_override_dense_schedule() {
    // split_cap=16 lifts auto split-K cap from 8 to 16.
    let g_sk = dense_graph_shape(1, 2048, 128);
    let mut k_base = Knobs::default();
    k_base.parse("trellis_metal:split_goal=128").unwrap();
    let d_base = metal_dev("apple9", RULE, "trellis_k3_pmcgx", k_base.clone());
    let p_base = lower(&g_sk, 0, &[(Rows, 1)], &d_base).unwrap();
    assert_eq!(dense_splits(&p_base), 8);

    let mut k_cap = k_base;
    k_cap.parse("trellis_metal:split_cap=16").unwrap();
    let d_cap = metal_dev("apple9", RULE, "trellis_k3_pmcgx", k_cap);
    let p_cap = lower(&g_sk, 0, &[(Rows, 1)], &d_cap).unwrap();
    assert_eq!(dense_splits(&p_cap), 16);

    // mid_rows=24 keeps pf16 at m=24 across rotated and unscaled modes.
    for mode in [1u8, 2] {
        let g = dense_graph(mode);
        let d0 = metal_dev("apple9", RULE, "trellis_k3_pmcgx", Knobs::default());
        let p0 = lower(&g, 0, &[(Rows, 24)], &d0).unwrap();
        assert_eq!(entries(&p0), ["tm_turn_in_pf", "tm_pmcgx_k3_pf32"]);

        let mut km = Knobs::default();
        km.parse("trellis_metal:mid_rows=24").unwrap();
        let dm = metal_dev("apple9", RULE, "trellis_k3_pmcgx", km);
        let pm = lower(&g, 0, &[(Rows, 24)], &dm).unwrap();
        assert_eq!(entries(&pm), ["tm_pmcgx_k3_pf16"]);

        // pf32_max_rows=64 keeps pf32 at m=48 instead of pf64.
        let p48 = lower(&g, 0, &[(Rows, 48)], &d0).unwrap();
        assert_eq!(entries(&p48), ["tm_turn_in_pf", "tm_pmcgx_k3_pf64"]);
        let mut kp = Knobs::default();
        kp.parse("trellis_metal:pf32_max_rows=64").unwrap();
        let dp = metal_dev("apple9", RULE, "trellis_k3_pmcgx", kp);
        let pp = lower(&g, 0, &[(Rows, 48)], &dp).unwrap();
        assert_eq!(entries(&pp), ["tm_turn_in_pf", "tm_pmcgx_k3_pf32"]);
    }
}

#[test]
fn knobs_override_picked_schedule() {
    let g = picked_trellis([8, 2, INP as u64, OUT as u64], true, false, 0);
    let pick = |rows: u64, specs: &[&str]| {
        let mut knobs = Knobs::default();
        for spec in specs {
            knobs.parse(spec).unwrap();
        }
        let dev = metal_dev("apple9", PICKED_RULE, "trellis_k3_pmcgx", knobs);
        let plan = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
        rule_entries(&plan, PICKED_RULE)
    };

    // rows=4 (8 routed rows) stays ungrouped by default.
    assert_eq!(pick(4, &[]), ["tm_pickmix_pmcgx_t"]);

    // group_min_rows=4 enables grouped decode at 8 routed rows.
    assert_eq!(
        pick(4, &["picked_trellis_metal:group_min_rows=4"]),
        ["tm_pick_group", "tm_pickgrp_pmcgx_t"]
    );

    // pf_min_rows=8 and pf_density=1 enable pf16 at 8 routed rows.
    assert_eq!(
        pick(
            4,
            &[
                "picked_trellis_metal:group_min_rows=4",
                "picked_trellis_metal:pf_min_rows=8",
                "picked_trellis_metal:pf_density=1",
            ]
        ),
        ["tm_pick_group", "tm_pickmix_pf16_pmcgx_t"]
    );

    // pf_bm32_per_expert=32 switches 200 routed rows from pf32 to pf16.
    assert_eq!(pick(100, &[]), ["tm_pick_group", "tm_pickmix_pf32_pmcgx_t"]);
    assert_eq!(
        pick(100, &["picked_trellis_metal:pf_bm32_per_expert=32"]),
        ["tm_pick_group", "tm_pickmix_pf16_pmcgx_t"]
    );
}

#[test]
fn knobs_scoped_rows_chip() {
    let g_dense = dense_graph(1);
    let mut k_dense = Knobs::default();
    k_dense
        .parse("trellis_metal:mid_rows=24,rows=24,chip=apple9")
        .unwrap();
    k_dense
        .parse("trellis_metal:pf32_max_rows=64,rows=48,chip=apple9")
        .unwrap();

    let dense_at = |arch: &str, rows: u64| {
        let dev = metal_dev(arch, RULE, "trellis_k3_pmcgx", k_dense.clone());
        entries(&lower(&g_dense, 0, &[(Rows, rows)], &dev).unwrap())
    };
    assert_eq!(dense_at("apple9", 24), ["tm_pmcgx_k3_pf16"]);
    assert_eq!(
        dense_at("apple8", 24),
        ["tm_turn_in_pf", "tm_pmcgx_k3_pf32"]
    );
    assert_eq!(
        dense_at("apple9", 20),
        ["tm_turn_in_pf", "tm_pmcgx_k3_pf32"]
    );
    assert_eq!(
        dense_at("apple9", 48),
        ["tm_turn_in_pf", "tm_pmcgx_k3_pf32"]
    );
    assert_eq!(
        dense_at("apple8", 48),
        ["tm_turn_in_pf", "tm_pmcgx_k3_pf64"]
    );

    let g_pick = picked_trellis([8, 2, INP as u64, OUT as u64], true, false, 0);
    let mut k_pick = Knobs::default();
    k_pick
        .parse("picked_trellis_metal:group_min_rows=4,rows=8,chip=apple9")
        .unwrap();
    let pick_at = |arch: &str, rows: u64| {
        let dev = metal_dev(arch, PICKED_RULE, "trellis_k3_pmcgx", k_pick.clone());
        rule_entries(
            &lower(&g_pick, 0, &[(Rows, rows)], &dev).unwrap(),
            PICKED_RULE,
        )
    };
    assert_eq!(
        pick_at("apple9", 4),
        ["tm_pick_group", "tm_pickgrp_pmcgx_t"]
    );
    assert_eq!(pick_at("apple8", 4), ["tm_pickmix_pmcgx_t"]);
    assert_eq!(pick_at("apple9", 5), ["tm_pickmix_pmcgx_t"]);
}

#[test]
fn knobs_tuned_parity() {
    let Some(settings) = runs().into_iter().find(|s| s.gpu().is_some()) else {
        return;
    };
    if Device::guess(&settings).platform.backend != "metal" {
        return;
    }
    let mut draws = Noise(193);
    let form = named("trellis_k3_pmcgx").unwrap();

    // Dense tuned cases: mid_rows=24, pf32_max_rows=64, and split_cap=16.
    let cases: &[(usize, usize, &[&str], &[&str])] = &[
        (
            24,
            INP,
            &["trellis_metal:mid_rows=24"],
            &["tm_pmcgx_k3_pf16"],
        ),
        (
            40,
            INP,
            &["trellis_metal:pf32_max_rows=64"],
            &["tm_turn_in_pf", "tm_pmcgx_k3_pf32"],
        ),
        (
            1,
            2048,
            &["trellis_metal:split_goal=128", "trellis_metal:split_cap=16"],
            &["tm_turn_in_swiz", "tm_pmcgx_k3_d1", "tm_reduce"],
        ),
    ];
    for &(rows, inp, specs, expect) in cases {
        let g = dense_graph_shape(1, inp, OUT);
        let len = OUT * inp * 3 / 8;
        let codes: Vec<u8> = (0..len).map(|_| (draws.draw() * 256.0) as u8).collect();
        let raw = packed(inp, OUT, INPUT_SIDE, &codes);
        let w_f32 = Tensor::f32(vec![OUT, inp], form.unpack_all(&raw));
        let su = fill_f32(vec![inp], &mut draws);
        let sv = fill_f32(vec![OUT], &mut draws);
        let x = fill_f32(vec![rows, inp], &mut draws);
        let weights = [w_f32, su.clone(), sv.clone()];
        let want = run(&g, &weights, 0, std::slice::from_ref(&x)).unwrap();

        let mut dev = Device::guess(&settings)
            .favoring(RULE)
            .pinned(Pins::default().pin("w", form));
        for spec in specs {
            dev.knobs.parse(spec).unwrap();
        }
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        assert_eq!(entries(&plan), expect);
        let mut runner = open(plan, &settings).unwrap();
        runner.load_weight(0, &Weight::Packed(form, raw)).unwrap();
        runner.load_weight(1, &Weight::Floats(su)).unwrap();
        runner.load_weight(2, &Weight::Floats(sv)).unwrap();
        let got = runner.run(&[x.view()]).unwrap().remove(0);
        let got_f = got.floats().unwrap();
        let want_f = want[0].floats().unwrap();
        assert_eq!(got_f.len(), want_f.len());
        assert!(got_f.iter().all(|v| v.is_finite()), "non-finite {specs:?}");
        assert!(want_f.iter().all(|v| v.is_finite()));
        let cos = cosine_f32(got_f, want_f);
        assert!(cos > 0.999, "tuned {specs:?} m={rows}: cos {cos}");
    }
}
