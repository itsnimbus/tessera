//! Parity tests for fused MLA Q and KV prep.

#[allow(dead_code)]
mod common;

use tessera_attention as _;
use tessera_kernels as _;

use common::run_step_w;
use tessera_graph::DimName::{Context, Rows, Seqs};
use tessera_graph::Graph;
use tessera_interp::{Store, Tensor, run, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, INT4_FORM};
use tessera_lower::kept::{self, Layout};
use tessera_lower::{Device, Pins, Settings, View, lower};
use tessera_run::{Run, open};
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, graphs, max_abs_diff};
use tessera_trace::Pairs;

fn draw(shape: Vec<usize>, noise: &mut Noise) -> Tensor {
    let data = (0..shape.iter().product()).map(|_| noise.draw()).collect();
    Tensor::f32(shape, data)
}

/// Rows for `(slot, first_pos, count)` runs.
fn make_rows(runs: &[(u32, u32, u32)]) -> (Vec<u32>, Vec<u32>) {
    let slots = runs.iter().flat_map(|(s, _, n)| (0..*n).map(move |_| *s));
    let pos = runs
        .iter()
        .flat_map(|(_, p, n)| (0..*n).map(move |i| p + i));
    (slots.collect(), pos.collect())
}

/// Single MLA KV-prep + scatter followed by ragged attention readback.
fn kv_graph(latent: u64, rope: u64, pairs: Pairs) -> Graph {
    let (seqs, max_rows, context, heads) = (4, 64, 64, 2);
    graphs::mla_kv(&graphs::MlaKv {
        seqs,
        max_rows,
        context,
        heads,
        latent,
        rope,
        pairs,
    })
}

/// Runs one step, initializing a reversed page table when paged.
fn run_step(
    runner: &mut Option<Box<dyn Run>>,
    plan: tessera_lower::Plan,
    settings: &Settings,
    norm_w: &Tensor,
    inputs: &[Tensor],
) -> Tensor {
    run_step_w(runner, plan, settings, Some(norm_w), inputs)
}

#[test]
fn kv_scatter_matches() {
    let mut draws = Noise(71);
    let layouts: [&'static dyn Layout; 4] = [
        kept::DENSE,
        kept::INTERLEAVED,
        kept::named("paged").unwrap(),
        &kept::PAGED16,
    ];
    let launches: [&[(u32, u32, u32)]; 3] = [
        &[(0, 0, 1)],
        &[(0, 1, 8), (1, 0, 5), (2, 0, 7)],
        &[(0, 9, 1), (1, 5, 1), (3, 0, 3)],
    ];
    let cases = [
        (32u64, 16u64, Pairs::Adjacent, F32_FORM, 1e-4f32, false),
        (32, 16, Pairs::Halves, F32_FORM, 1e-4, true),
        (16, 6, Pairs::Adjacent, F32_FORM, 1e-4, false),
        (32, 16, Pairs::Adjacent, BF16_FORM, 2e-2, false),
        (32, 16, Pairs::Adjacent, FP8_FORM, 0.25, false),
        (512, 64, Pairs::Adjacent, F32_FORM, 1e-4, false),
        (512, 64, Pairs::Adjacent, INT4_FORM, 0.45, false),
        (1152, 16, Pairs::Adjacent, F32_FORM, 1e-4, false),
    ];
    for (lat, rope, pairs, form, tol, force_plain) in cases {
        let g = kv_graph(lat, rope, pairs);
        let w = draw(vec![lat as usize], &mut draws);
        let pins = match form.name() {
            "f32" => Pins::default(),
            _ => Pins::default().activations(BF16_FORM).kept(form),
        };
        for &layout in &layouts {
            // Odd-rope and wide-latent cases run on dense layouts.
            let wide_skip = if form.name() == "int4" {
                layout.name() != "dense" && layout.name() != "paged"
            } else {
                lat > 32 && layout.name() != "dense"
            };
            if (rope == 6 && layout.name() != "dense" && layout.name() != "paged16") || wide_skip {
                continue;
            }
            for settings in runs() {
                let (mut store, mut runner): (Store, Option<Box<dyn Run>>) =
                    (Store::default(), None);
                for spec in launches {
                    let (slots, positions) = make_rows(spec);
                    let n = slots.len();
                    let width = (lat + rope) as usize;
                    let furthest = *positions.iter().max().unwrap() as u64 + 1;
                    let inputs = [
                        draw(vec![n, 2, width], &mut draws),
                        draw(vec![n, width], &mut draws),
                        Tensor::u32(vec![n], slots),
                        Tensor::u32(vec![n], positions),
                    ];
                    let want =
                        run_kept(&g, std::slice::from_ref(&w), &mut store, 0, &inputs).unwrap();
                    let sizes = [(Seqs, 4), (Rows, n as u64), (Context, furthest)];
                    let mut device = Device::guess(&settings).pinned(pins.clone());
                    device.kept = layout;
                    if force_plain {
                        device = device.without("mla_kv_scatter");
                    }
                    let plan = lower(&g, 0, &sizes, &device).unwrap();
                    let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
                    let expect = if force_plain || rope == 6 {
                        "mla_kv_scatter_plain"
                    } else {
                        "mla_kv_scatter"
                    };
                    assert!(names.contains(&expect), "{names:?}");
                    assert!(!names.contains(&"scatter"), "{names:?}");
                    if form.name() != "int4" {
                        assert!(!names.contains(&"join"), "{names:?}");
                        assert!(!names.contains(&"strided"), "{names:?}");
                    }
                    assert!(plan.kept.iter().all(|k| k.1.form == form));
                    let got = run_step(&mut runner, plan, &settings, &w, &inputs);
                    let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
                    assert!(
                        off < tol,
                        "{expect} {} {layout:?} {pairs:?}: off by {off:e}",
                        form.name()
                    );
                }
            }
        }
    }
}

/// Absorbed MLA Q-prep: permuted latent joined with sliced rotary part.
fn absorbed_q(heads: u64, latent: u64, nope: u64, rope: u64, pairs: Pairs) -> Graph {
    let max_rows = 32;
    graphs::absorbed_q(&graphs::AbsorbedQ {
        max_rows,
        heads,
        latent,
        nope,
        rope,
        pairs,
    })
}

/// Whole-sequence partial RoPE, either trailing or leading rotary slice.
fn partial_q(heads: u64, nope: u64, rope: u64, rope_first: bool, pairs: Pairs) -> Graph {
    let (seqs, context) = (4, 32);
    graphs::partial_q(&graphs::PartialQ {
        seqs,
        context,
        heads,
        nope,
        rope,
        rope_first,
        pairs,
    })
}

#[test]
fn join_rope_matches() {
    let mut draws = Noise(83);
    for (rows, pairs, form, tol) in [
        (1usize, Pairs::Adjacent, F32_FORM, 1e-4f32),
        (8, Pairs::Adjacent, F32_FORM, 1e-4),
        (8, Pairs::Halves, BF16_FORM, 2e-2),
        (8, Pairs::Adjacent, FP8_FORM, 0.25),
        (8, Pairs::Halves, FP8_FORM, 0.25),
    ] {
        let g = absorbed_q(4, 32, 16, 16, pairs);
        let inputs = [
            draw(vec![4, rows, 32], &mut draws),
            draw(vec![rows, 4, 32], &mut draws),
            Tensor::u32(vec![rows], (0..rows as u32).map(|i| i + 3).collect()),
        ];
        let want = run(&g, &[], 0, &inputs).unwrap();
        let views: Vec<View> = inputs.iter().map(Tensor::view).collect();
        let pins = match form.name() {
            "f32" => Pins::default(),
            _ => Pins::default().activations(form),
        };
        for settings in runs() {
            let device = Device::guess(&settings).pinned(pins.clone());
            let plan = lower(&g, 0, &[(Rows, rows as u64)], &device).unwrap();
            let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
            assert_eq!(names, ["join_rope"], "rows={rows} {pairs:?}");
            let mut runner = open(plan, &settings).unwrap();
            let got = runner.run(&views).unwrap().remove(0);
            let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
            assert!(off < tol, "absorbed rows={rows}: off by {off:e}");
        }
    }
    for (rope_first, pairs, rope) in [
        (false, Pairs::Adjacent, 16u64),
        (true, Pairs::Halves, 16),
        (true, Pairs::Adjacent, 6),
    ] {
        let g = partial_q(4, 24, rope, rope_first, pairs);
        let (seqs, ctx) = (2usize, 5usize);
        let inputs = [
            draw(vec![seqs, ctx, 4, (24 + rope) as usize], &mut draws),
            Tensor::u32(
                vec![seqs, ctx],
                (0..(seqs * ctx) as u32).map(|i| i % ctx as u32).collect(),
            ),
        ];
        let want = run(&g, &[], 0, &inputs).unwrap();
        let views: Vec<View> = inputs.iter().map(Tensor::view).collect();
        for settings in runs() {
            let device = Device::guess(&settings);
            let plan = lower(
                &g,
                0,
                &[(Seqs, seqs as u64), (Context, ctx as u64)],
                &device,
            )
            .unwrap();
            let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
            assert_eq!(names, ["join_rope"], "rope_first={rope_first} rope={rope}");
            let tessera_lower::Source::Made(body) = plan.steps[0].kernel.source() else {
                panic!("expected Made source");
            };
            let flags: usize = body.entry.split('_').nth(3).unwrap().parse().unwrap();
            assert_eq!((flags & 16) != 0, rope >= 8, "{}", body.entry);
            let mut runner = open(plan, &settings).unwrap();
            let got = runner.run(&views).unwrap().remove(0);
            let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
            assert!(
                off < 1e-4,
                "partial rope_first={rope_first}: off by {off:e}"
            );
        }
    }
}
