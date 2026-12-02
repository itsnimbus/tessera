//! In-place single-rank recipe retuning without weight reloads.

use tessera_engine::kv::KvConfig;
use tessera_engine::testing::{collect_ids as ids, gen_events as events, open_engine, row};
use tessera_engine::{Batch, Engine, Event, Fair, Graph, Request, Row, Tensor};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Compute, Dtype, Launching, Pins, Recipe, Settings, kept};
use tessera_models::decoder::{Config, Swiglu, stepper};
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, weights};
use tessera_trace::Norm;

fn toy(seqs: u64, ctx: u64, seed: u64) -> (Graph, Vec<Tensor>) {
    let graph = stepper::<Norm, Swiglu>(&Config::toy(seqs, ctx));
    let w = weights(&graph, &mut Noise(seed));
    (graph, w)
}

fn generate(engine: &mut Engine, prompt: &[u32], max_tokens: usize) -> Vec<u32> {
    let req = Request {
        tokens: prompt.to_vec(),
        max_tokens,
        ..Request::default()
    };
    ids(&events(engine, req))
}

fn fresh(
    graph: &Graph,
    w: &[Tensor],
    ctx: usize,
    recipe: &Recipe,
    prompt: &[u32],
    max_tokens: usize,
    settings: &Settings,
) -> Vec<u32> {
    let mut engine = open_engine(graph, w, ctx, recipe, settings);
    generate(&mut engine, prompt, max_tokens)
}

fn run_reuse(engine: &mut Engine, prompt: &[u32], max_tokens: usize) -> Vec<u32> {
    let (tx, rx) = std::sync::mpsc::channel();
    let mut batch = Batch::new(engine, Box::new(Fair));
    batch.reuse();
    batch.submit(
        Request {
            tokens: prompt.to_vec(),
            max_tokens,
            ..Request::default()
        },
        Box::new(move |ev| {
            if let Event::Token(id) = ev {
                let _ = tx.send(id);
            }
            true
        }),
    );
    while batch.step().unwrap() {}
    drop(batch);
    rx.into_iter().collect()
}

#[test]
fn retune_matches_fresh() {
    let (graph, w) = toy(2, 16, 41);
    for settings in runs() {
        let mut engine = open_engine(&graph, &w, 16, &Recipe::default(), &settings);
        // Move runner off the initial single-row plan bucket first.
        let _ = generate(&mut engine, &[3, 9, 4, 2], 4);
        let mut next = Recipe {
            barred: vec!["lanes".into()],
            launch: Launching {
                graphs: false,
                pdl: false,
            },
            ..Recipe::default()
        };
        next.shape.parse("tiled:band=4").unwrap();
        assert!(engine.retune(&next).unwrap());
        assert!(!engine.kernels().contains_key("lanes"));
        for prompt in [&[1u32, 5, 2][..], &[7, 3, 8, 4, 6][..]] {
            assert_eq!(
                generate(&mut engine, prompt, 5),
                fresh(&graph, &w, 16, &next, prompt, 5, &settings)
            );
        }
    }
}

#[test]
fn retune_paged_matches() {
    let (graph, w) = toy(2, 16, 53);
    let base = Recipe {
        kept: Engine::paged_layout(),
        ..Recipe::default()
    };
    for settings in runs() {
        let mut engine = open_engine(&graph, &w, 16, &base, &settings);
        let _ = generate(&mut engine, &[2, 6, 1, 8], 4);
        let next = Recipe {
            barred: vec!["lanes".into()],
            ..base.clone()
        };
        assert!(engine.retune(&next).unwrap());
        assert!(!engine.kernels().contains_key("lanes"));
        assert_eq!(
            generate(&mut engine, &[4, 7, 2], 5),
            fresh(&graph, &w, 16, &next, &[4, 7, 2], 5, &settings)
        );
    }
}

#[test]
fn retune_rejects_incompatible() {
    let (graph, w) = toy(1, 16, 67);
    let base = Recipe {
        pins: Pins::all(F32_FORM),
        ..Recipe::default()
    };
    let bad_weights = Recipe {
        pins: Pins {
            weights: BF16_FORM,
            ..Pins::all(F32_FORM)
        },
        ..base.clone()
    };
    let bad_kept = Recipe {
        dtype: vec![Dtype::parse("@kept=bf16").unwrap()],
        ..base.clone()
    };
    let bad_layout = Recipe {
        kept: Engine::paged_layout(),
        ..base.clone()
    };
    let mut bad_mixed = base.clone();
    bad_mixed.pins.mixed.insert("w0".into(), vec![2, 4]);
    for settings in runs() {
        let mut engine = open_engine(&graph, &w, 16, &base, &settings);
        let want = generate(&mut engine, &[3, 9, 4], 5);
        for bad in [&bad_weights, &bad_kept, &bad_layout, &bad_mixed] {
            assert!(!engine.retune(bad).unwrap());
        }
        assert_eq!(generate(&mut engine, &[3, 9, 4], 5), want);
    }
}

fn step_both(engine: &mut Engine) -> Vec<f32> {
    let seq0: Vec<Row> = [1, 2, 3, 4]
        .iter()
        .enumerate()
        .map(|(i, &t)| row(0, t, i as u32))
        .collect();
    let seq1: Vec<Row> = [9, 8, 7, 6]
        .iter()
        .enumerate()
        .map(|(i, &t)| row(1, t, i as u32))
        .collect();
    let _ = engine.step(&seq0).unwrap();
    let _ = engine.step(&seq1).unwrap();
    engine.last_logits(&[row(0, 5, 4), row(1, 5, 4)]).unwrap().0
}

fn alias_slots(engine: &mut Engine, prefix: &[u32]) {
    let mut batch = Batch::new(engine, Box::new(Fair));
    batch.reuse();
    let submit = |batch: &mut Batch<'_>, tokens: Vec<u32>| {
        batch.submit(
            Request {
                tokens,
                max_tokens: 2,
                ..Request::default()
            },
            Box::new(|_| true),
        );
    };
    submit(&mut batch, [prefix, &[1, 2]].concat());
    while batch.step().unwrap() {}
    submit(&mut batch, [prefix, &[3, 4]].concat());
    submit(&mut batch, [prefix, &[5, 6]].concat());
    while batch.step().unwrap() {}
}

#[test]
fn retune_resets_prefix() {
    let (g, w) = toy(2, 64, 67);
    let base = Recipe {
        kept: &kept::PAGED16,
        ..Recipe::default()
    };
    let bf16 = Recipe {
        compute: Compute::Bf16,
        ..base.clone()
    };
    let prompt: Vec<u32> = (0..35).map(|i| 1 + i % 7).collect();
    let prefix: Vec<u32> = (0..16).map(|i| 1 + i % 7).collect();
    for settings in runs() {
        let mut engine = open_engine(&g, &w, 64, &base, &settings);
        // Alias physical page 0 across slots 0 and 1.
        alias_slots(&mut engine, &prefix);
        let mut clean_base = open_engine(&g, &w, 64, &base, &settings);
        assert_ne!(step_both(&mut engine), step_both(&mut clean_base));
        assert!(engine.retune(&bf16).unwrap());
        // Direct step proves retune unaliased lanes without Batch::new.
        let mut clean = open_engine(&g, &w, 64, &bf16, &settings);
        assert_eq!(step_both(&mut engine), step_both(&mut clean));

        let exact_toks = run_reuse(&mut open_engine(&g, &w, 64, &base, &settings), &prompt, 3);
        assert!(engine.retune(&base).unwrap());
        assert_eq!(run_reuse(&mut engine, &prompt, 3), exact_toks);

        // Attached disk KV falls back to full reload.
        engine
            .set_kv_store(&KvConfig::parse("ram:,size=16M;ram:,size=16M").unwrap())
            .unwrap();
        assert!(!engine.retune(&bf16).unwrap());
        assert_eq!(run_reuse(&mut engine, &prompt, 3), exact_toks);
    }
}
