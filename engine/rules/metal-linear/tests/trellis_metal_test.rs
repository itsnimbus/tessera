//! Dense Metal trellis decode, prefill, and Hadamard fusion parity.

use tessera_kernels as _;
use tessera_linear as _;
use tessera_metal_linear as _;

use tessera_codegen::trellis::{INPUT_SIDE, packed};
use tessera_graph::DimName::{Ffn, Hidden, Rows};
use tessera_interp::{Tensor, run};
use tessera_lower::form::named;
use tessera_lower::{
    Device, Knobs, Limits, Pins, Plan, Platform, Recipe, Shape, Source, Weight, lower,
};
use tessera_run::open;
use tessera_run_device::testing::{host, runs};
use tessera_testkit::{Noise, cosine_f32};
use tessera_trace::{
    DType, Dim, EntryKind, Graph, Linear, Model, Port, Role, TensorType, Vector, Weights,
};

const RULE: &str = "trellis_metal";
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
fn dense_graph(mode: u8) -> Graph {
    sized_graph(mode, INP, OUT)
}

fn sized_graph(mode: u8, inp: usize, out: usize) -> Graph {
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

fn entries(plan: &Plan) -> Vec<&'static str> {
    plan.steps
        .iter()
        .filter_map(|s| match s.kernel.source() {
            Source::Fixed { entry, .. } if s.rule == RULE => Some(entry),
            _ => None,
        })
        .collect()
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

fn metal_dev(arch: &str, knobs: Knobs) -> Device {
    let platform = Platform {
        backend: "metal".into(),
        arch: arch.into(),
        name: "Apple M4 Pro".into(),
        units: 20,
        bandwidth: 273e9,
        ..Platform::assumed(Limits::assumed())
    };
    let form = named("trellis_k2_pmcgx").unwrap();
    let recipe = Recipe {
        shape: knobs,
        ..Recipe::default()
    };
    Device::guess(&host())
        .on(platform)
        .with(&recipe)
        .favoring(RULE)
        .pinned(Pins::default().pin("w", form))
}

fn grid_of(plan: &Plan, want: &str) -> (usize, usize) {
    let step = plan
        .steps
        .iter()
        .find(|s| matches!(s.kernel.source(), Source::Fixed { entry, .. } if entry == want))
        .unwrap_or_else(|| panic!("missing step {want}"));
    match step.kernel.launches(step)[0].shape {
        Shape::Grid { across, down, .. } => (across, down),
        other => panic!("unexpected shape {other:?}"),
    }
}

#[test]
fn knob_bounds_checked() {
    let mut knobs = Knobs::default();
    assert!(knobs.set("trellis_metal:mid_rows", 8).is_ok());
    assert!(knobs.set("trellis_metal:mid_rows", 64).is_ok());
    assert!(knobs.set("trellis_metal:mid_rows", 7).is_err());
    assert!(knobs.set("trellis_metal:mid_rows", 65).is_err());

    assert!(knobs.set("trellis_metal:split_goal", 1).is_ok());
    assert!(knobs.set("trellis_metal:split_goal", 1024).is_ok());
    assert!(knobs.set("trellis_metal:split_goal", 0).is_err());
    assert!(knobs.set("trellis_metal:split_goal", 1025).is_err());

    assert!(knobs.set("trellis_metal:split_max_rows", 8).is_ok());
    assert!(knobs.set("trellis_metal:split_max_rows", 9).is_err());
}

#[test]
fn mid_rows_widened() {
    for mode in [1u8, 2u8] {
        let g = dense_graph(mode);
        let base = metal_dev("apple9", Knobs::default());
        let p24 = lower(&g, 0, &[(Rows, 24)], &base).unwrap();
        assert_eq!(entries(&p24), vec!["tm_turn_in_pf", "tm_pmcgx_k2_pf32"]);
        assert_eq!(grid_of(&p24, "tm_pmcgx_k2_pf32"), (1, 1));

        let mut knobs = Knobs::default();
        knobs.set("trellis_metal:mid_rows", 48).unwrap();
        let wide = metal_dev("apple9", knobs);

        let p24 = lower(&g, 0, &[(Rows, 24)], &wide).unwrap();
        assert_eq!(entries(&p24), vec!["tm_pmcgx_k2_pf16"]);
        assert_eq!(grid_of(&p24, "tm_pmcgx_k2_pf16"), (1, 2));

        let p48 = lower(&g, 0, &[(Rows, 48)], &wide).unwrap();
        assert_eq!(entries(&p48), vec!["tm_pmcgx_k2_pf16"]);
        assert_eq!(grid_of(&p48, "tm_pmcgx_k2_pf16"), (1, 3));

        let p64 = lower(&g, 0, &[(Rows, 64)], &wide).unwrap();
        assert_eq!(entries(&p64), vec!["tm_turn_in_pf", "tm_pmcgx_k2_pf64"]);
        assert_eq!(grid_of(&p64, "tm_pmcgx_k2_pf64"), (1, 1));
    }
}

#[test]
fn split_goal_widened() {
    let g = sized_graph(1, 1024, 16384);
    let base = metal_dev("apple9", Knobs::default());
    let p_base = lower(&g, 0, &[(Rows, 1)], &base).unwrap();
    assert_eq!(entries(&p_base), vec!["tm_turn_in_swiz", "tm_pmcgx_k2_d1"]);
    assert_eq!(grid_of(&p_base, "tm_pmcgx_k2_d1"), (128, 1));

    let mut knobs = Knobs::default();
    knobs.set("trellis_metal:split_goal", 512).unwrap();
    let wide = metal_dev("apple9", knobs);
    let p_wide = lower(&g, 0, &[(Rows, 1)], &wide).unwrap();
    assert_eq!(
        entries(&p_wide),
        vec!["tm_turn_in_swiz", "tm_pmcgx_k2_d1", "tm_reduce"]
    );
    assert_eq!(grid_of(&p_wide, "tm_pmcgx_k2_d1"), (512, 1));
}

#[test]
fn scoped_knobs_honored() {
    let g = dense_graph(1);
    let mut knobs = Knobs::default();
    knobs
        .set("trellis_metal:mid_rows,rows=17..48,chip=apple9", 48)
        .unwrap();

    let hit = metal_dev("apple9", knobs.clone());
    let p24 = lower(&g, 0, &[(Rows, 24)], &hit).unwrap();
    assert_eq!(entries(&p24), vec!["tm_pmcgx_k2_pf16"]);

    let miss_chip = metal_dev("apple8", knobs);
    let p24_miss = lower(&g, 0, &[(Rows, 24)], &miss_chip).unwrap();
    assert_eq!(
        entries(&p24_miss),
        vec!["tm_turn_in_pf", "tm_pmcgx_k2_pf32"]
    );

    let wide_g = sized_graph(1, 1024, 16384);
    let mut sk_knobs = Knobs::default();
    sk_knobs
        .set("trellis_metal:split_goal,rows=1..2,chip=apple9", 512)
        .unwrap();
    let sk_hit = metal_dev("apple9", sk_knobs.clone());
    let p1 = lower(&wide_g, 0, &[(Rows, 1)], &sk_hit).unwrap();
    assert_eq!(grid_of(&p1, "tm_pmcgx_k2_d1"), (512, 1));
    let p4 = lower(&wide_g, 0, &[(Rows, 4)], &sk_hit).unwrap();
    assert_eq!(grid_of(&p4, "tm_pmcgx_k2_d4"), (128, 1));
    let sk_miss = metal_dev("apple8", sk_knobs);
    let p1_miss = lower(&wide_g, 0, &[(Rows, 1)], &sk_miss).unwrap();
    assert_eq!(grid_of(&p1_miss, "tm_pmcgx_k2_d1"), (128, 1));
}
