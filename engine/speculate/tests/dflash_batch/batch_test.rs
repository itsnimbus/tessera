//! Multi-slot DFlash batching, prefix reuse, and sampling tests.

use super::*;

#[test]
fn batch_dflash_matches_single() {
    let (t_graph, d_graph) = toy_pair(32);
    let tw = weights(&t_graph, &mut Noise(83));
    let dw = weights(&d_graph, &mut Noise(89));
    let prompts: &[(&[u32], usize)] = &[
        (&[2, 5, 1, 7, 3], 6),
        (&[4, 2, 6], 5),
        (&[1, 3, 5, 2, 4, 6, 7], 4),
        (&[6, 1], 7),
    ];
    for settings in runs() {
        let want = run_solo_refs(&t_graph, &d_graph, &tw, &dw, 32, &settings, prompts);
        for paged in [false, true] {
            let mut te = open_engine(&t_graph, &tw, 32, &paged_recipe(paged), &settings);
            let mut dr = open_drafter(&d_graph, &dw, 32, 4, 0, &settings);
            assert_eq!(
                run_batch_reqs(&mut te, &mut dr, prompts),
                want,
                "paged={paged}"
            );
        }
    }
}

#[test]
fn batch_dflash_tp() {
    let (t_graph, d_graph) = toy_pair(24);
    let settings = host_settings();
    let tw = weights(&t_graph, &mut Noise(97));
    let dw = weights(&d_graph, &mut Noise(101));
    let prompts: &[(&[u32], usize)] = &[(&[2, 5, 1, 4], 6), (&[6, 3, 2], 5), (&[1, 7, 3, 5, 2], 4)];
    let want = run_solo_refs(&t_graph, &d_graph, &tw, &dw, 24, &settings, prompts);
    for adaptive in [false, true] {
        let got = with_tp_batch(
            (&t_graph, &d_graph),
            24,
            (97, 101),
            Some(3),
            (false, adaptive),
            |batch| {
                let mut rxs = Vec::new();
                for &(p, max) in prompts {
                    let (tx, rx) = std::sync::mpsc::channel();
                    batch.submit(req(p, max), Box::new(move |e| tx.send(e).is_ok()));
                    rxs.push(rx);
                }
                while batch.step().unwrap() {}
                rxs.into_iter()
                    .map(|r| collect_ids(&r.try_iter().collect::<Vec<_>>()))
                    .collect::<Vec<_>>()
            },
        );
        assert_eq!(got, want);
    }
}

#[test]
fn batch_dflash_reuses_prefix() {
    let (t_graph, d_graph) = toy_pair(48);
    let tw = weights(&t_graph, &mut Noise(103));
    let dw = weights(&d_graph, &mut Noise(107));
    let p1: Vec<u32> = (0..20).map(|i| (i % 7) + 1).collect();
    let mut p2 = p1.clone();
    p2.extend_from_slice(&[6, 2, 5, 1]);
    let prompts: &[(&[u32], usize)] = &[(&p1, 6), (&p2, 6)];
    let settings = host_settings();
    let want = run_solo_refs(&t_graph, &d_graph, &tw, &dw, 48, &settings, prompts);
    for paged in [false, true] {
        let mut te = open_engine(&t_graph, &tw, 48, &paged_recipe(paged), &settings);
        let mut dr = open_drafter(&d_graph, &dw, 48, 4, 0, &settings);
        let mut batch = BatchDFlash::new(&mut te, &mut dr)
            .unwrap()
            .with_prefill_chunk(6);
        batch.reuse();
        let (got, kept) = run_reuse_seq(&mut batch, prompts);
        assert_eq!(got, want, "paged={paged}");
        assert_eq!(kept, vec![0, 20], "paged={paged}");
    }
    let (got, kept) = with_tp_batch(
        (&t_graph, &d_graph),
        48,
        (103, 107),
        Some(6),
        (true, false),
        |batch| run_reuse_seq(batch, prompts),
    );
    assert_eq!(got, want);
    assert_eq!(kept, vec![0, 20]);
}

#[test]
fn dflash_sampling_seeded() {
    let (t_graph, d_graph) = toy_pair(24);
    let tw = weights(&t_graph, &mut Noise(113));
    let dw = weights(&d_graph, &mut Noise(127));
    let settings = host_settings();
    let prompt = [2u32, 5, 1, 4, 3];
    let greedy = run_solo_refs(&t_graph, &d_graph, &tw, &dw, 24, &settings, &[(&prompt, 8)])
        .pop()
        .unwrap();
    let run_solo = |sampling| {
        let mut te = open_target(&t_graph, &tw, 24, &settings);
        let mut dr = open_drafter(&d_graph, &dw, 24, 4, 0, &settings);
        let r = Request {
            sampling,
            ..req(&prompt, 8)
        };
        collect_ids(&spec_events(|e| Speculate::new(&mut te, &mut dr).unwrap().generate(r, e)).0)
    };
    let top1 = tessera_engine::Sampling {
        temperature: 0.9,
        top_k: 1,
        seed: Some(7),
        ..Default::default()
    };
    assert_eq!(run_solo(top1), greedy);
    let sampled = tessera_engine::Sampling {
        temperature: 1.5,
        top_p: 0.95,
        seed: Some(42),
        ..Default::default()
    };
    let a = run_solo(sampled);
    assert_eq!(a, run_solo(sampled));
    assert_eq!(a.len(), 8);
    // BatchDFlash with 2-rank TP agrees with single-rank sampled output.
    let (evs, _) = spec_events(|e| {
        Speculate::new(
            &mut open_target(&t_graph, &tw, 24, &settings),
            &mut open_drafter(&d_graph, &dw, 24, 4, 0, &settings),
        )
        .unwrap()
        .generate(
            Request {
                logprobs: Some(3),
                ..req(&prompt, 4)
            },
            e,
        )
    });
    assert_eq!(
        evs.iter()
            .filter(|e| matches!(e, tessera_engine::Event::Logprob(lp) if lp.top.len() == 3))
            .count(),
        4
    );
    let got_tp = with_tp_batch(
        (&t_graph, &d_graph),
        24,
        (113, 127),
        None,
        (false, false),
        |batch| {
            let (tx, rx) = std::sync::mpsc::channel();
            batch.submit(
                Request {
                    sampling: sampled,
                    ..req(&prompt, 8)
                },
                Box::new(move |e| tx.send(e).is_ok()),
            );
            while batch.step().unwrap() {}
            collect_ids(&rx.try_iter().collect::<Vec<_>>())
        },
    );
    assert_eq!(got_tp, a);
}

#[test]
fn batch_dflash_rolls_window() {
    let (t_graph, _) = toy_pair(48);
    let (_, d_graph) = toy_pair(16);
    let tw = weights(&t_graph, &mut Noise(109));
    let dw = weights(&d_graph, &mut Noise(113));
    let p1: Vec<u32> = (0..22).map(|i| (i % 7) + 1).collect();
    let p2: Vec<u32> = (0..18).map(|i| ((i * 3) % 7) + 1).collect();
    let prompts: &[(&[u32], usize)] = &[(&p1, 14), (&p2, 12)];
    let settings = host_settings();
    let (_, d_full) = toy_pair(48);
    let want = run_solo_refs(&t_graph, &d_full, &tw, &dw, 48, &settings, prompts);
    let mut te = open_target(&t_graph, &tw, 48, &settings);
    let mut dr = open_drafter(&d_graph, &dw, 16, 4, 0, &settings);
    assert_eq!(run_batch_reqs(&mut te, &mut dr, prompts), want);
}

#[test]
fn batch_dflash_packs_prefill() {
    let (t_graph, d_graph) = toy_pair(32);
    let tw = weights(&t_graph, &mut Noise(131));
    let dw = weights(&d_graph, &mut Noise(137));
    let settings = host_settings();
    let p_long: Vec<u32> = (0..18).map(|i| (i % 7) + 1).collect();
    let p_short: Vec<u32> = vec![3, 5, 2];
    let p_mid: Vec<u32> = vec![4, 1, 6, 2, 7];

    let step_once = |items: &[(&[u32], usize)]| -> (Vec<Vec<u32>>, Vec<Vec<u32>>) {
        let mut te = open_target(&t_graph, &tw, 32, &settings);
        let mut dr = open_drafter(&d_graph, &dw, 32, 4, 0, &settings);
        let mut batch = BatchDFlash::new(&mut te, &mut dr)
            .unwrap()
            .with_prefill_chunk(10);
        let mut rxs = Vec::new();
        for &(p, max) in items {
            let (tx, rx) = std::sync::mpsc::channel();
            batch.submit(req(p, max), Box::new(move |e| tx.send(e).is_ok()));
            rxs.push(rx);
        }
        assert!(batch.step().unwrap());
        let first: Vec<Vec<u32>> = rxs
            .iter()
            .map(|r| collect_ids(&r.try_iter().collect::<Vec<_>>()))
            .collect();
        let mut full = first.clone();
        while batch.step().unwrap() {}
        for (i, rx) in rxs.into_iter().enumerate() {
            full[i].extend(collect_ids(&rx.try_iter().collect::<Vec<_>>()));
        }
        (first, full)
    };

    // Two short prompts pack into one prefill step.
    let pair: &[(&[u32], usize)] = &[(&p_mid, 4), (&p_short, 4)];
    let want_pair = run_solo_refs(&t_graph, &d_graph, &tw, &dw, 32, &settings, pair);
    let (first, got) = step_once(pair);
    assert!(!first[0].is_empty() && !first[1].is_empty());
    assert_eq!(got, want_pair);

    // Short prompt finishes prefill ahead of a queued long prompt.
    let mixed: &[(&[u32], usize)] = &[(&p_long, 4), (&p_short, 4)];
    let want_mixed = run_solo_refs(&t_graph, &d_graph, &tw, &dw, 32, &settings, mixed);
    let (first, got) = step_once(mixed);
    assert!(first[0].is_empty() && !first[1].is_empty());
    assert_eq!(got, want_mixed);

    // Sampled multi-lane prefill packs cleanly and matches 2-rank TP.
    let sampled = tessera_engine::Sampling {
        temperature: 1.2,
        top_p: 0.9,
        seed: Some(99),
        ..Default::default()
    };
    let run_sampled = |batch: &mut BatchDFlash<'_>| {
        let mut chans = Vec::new();
        for &(p, max) in pair {
            let (tx, rx) = std::sync::mpsc::channel();
            let r = Request {
                sampling: sampled,
                ..req(p, max)
            };
            batch.submit(r, Box::new(move |e| tx.send(e).is_ok()));
            chans.push(rx);
        }
        while batch.step().unwrap() {}
        chans
            .into_iter()
            .map(|r| collect_ids(&r.try_iter().collect::<Vec<_>>()))
            .collect::<Vec<_>>()
    };
    let mut te = open_target(&t_graph, &tw, 32, &settings);
    let mut dr = open_drafter(&d_graph, &dw, 32, 4, 0, &settings);
    let mut solo_batch = BatchDFlash::new(&mut te, &mut dr)
        .unwrap()
        .with_prefill_chunk(10);
    let want_sampled = run_sampled(&mut solo_batch);
    let got_tp = with_tp_batch(
        (&t_graph, &d_graph),
        32,
        (131, 137),
        Some(10),
        (false, false),
        run_sampled,
    );
    assert_eq!(got_tp, want_sampled);
}

#[test]
fn taps_before_final_layer() {
    let mut cfg = Config::toy(2, 32);
    (cfg.tied, cfg.stack.layers, cfg.stack.taps) = (false, 4, vec![1, 2]);
    let spec = target_spec(cfg.stack.vocab, cfg.stack.hidden, 4, false);
    let mut d_cfg = dflash::Config::toy(&spec, 4, 0, 2, 32);
    d_cfg.target_layers = vec![0, 1];
    let (t_graph, d_graph) = (
        stepper::<Norm, Swiglu>(&cfg),
        dflash::stepper::<Norm>(&d_cfg),
    );
    let (tw, dw) = (
        weights(&t_graph, &mut Noise(149)),
        weights(&d_graph, &mut Noise(151)),
    );
    let prompt: Vec<u32> = (0..12).map(|i| (i % 7) + 1).collect();
    let s = host_settings();
    let want = gen_ids(&mut open_target(&t_graph, &tw, 32, &s), req(&prompt, 8));
    // Chunked prefill must keep untapped tail layers.
    assert_eq!(
        run_solo_refs(&t_graph, &d_graph, &tw, &dw, 32, &s, &[(&prompt, 8)])[0],
        want
    );
    let mut te = open_target(&t_graph, &tw, 32, &s);
    let mut dr = open_drafter(&d_graph, &dw, 32, 4, 0, &s);
    assert_eq!(run_batch_reqs(&mut te, &mut dr, &[(&prompt, 8)])[0], want);
}

#[test]
fn batch_dflash2_and_dspine() {
    let mut cfg = Config::toy(2, 32);
    cfg.stack.taps = vec![1, 2];
    let spec = target_spec(
        cfg.stack.vocab,
        cfg.stack.hidden,
        cfg.stack.layers,
        cfg.tied,
    );
    let t_graph = stepper::<Norm, Swiglu>(&cfg);
    let tw = weights(&t_graph, &mut Noise(157));
    let prompts: &[(&[u32], usize)] = &[(&[2, 5, 1, 7], 8), (&[4, 2, 6, 3], 8)];

    let mut d2 = dflash::Config::toy(&spec, 4, 0, 2, 32);
    d2.conv = Some(dflash::ConvConfig {
        taps: 2,
        group_size: 4,
    });
    d2.selector = Some(dflash::SelectorConfig {
        rank: 4,
        top_k: 3,
        svd_rank: None,
    });
    let mut d3 = dflash::Config::toy(&spec, 4, 0, 2, 32);
    d3.conv = Some(dflash::ConvConfig {
        taps: 2,
        group_size: 4,
    });
    d3.bridge = Some(dflash::BridgeConfig {
        code_size: 4,
        rank: 4,
        top_k: 3,
        eps: 1e-6,
    });

    let mut d4 = dflash::Config::toy(&spec, 4, 0, 2, 32);
    d4.sample_from_anchor = true;
    d4.markov = Some(dflash::MarkovConfig {
        rank: 4,
        confidence: Some(true),
    });

    for (label, d_cfg, seed) in [
        ("dflash2", d2, 163),
        ("dspine", d3, 167),
        ("dspark", d4, 173),
    ] {
        let d_graph = dflash::stepper::<Norm>(&d_cfg);
        let dw = weights(&d_graph, &mut Noise(seed));
        for settings in runs() {
            let mut solo_launches = 0u64;
            let mut want = Vec::with_capacity(prompts.len());
            for &(p, max) in prompts {
                let mut te = open_target(&t_graph, &tw, 32, &settings);
                let mut dr = open_drafter(&d_graph, &dw, 32, 4, 0, &settings);
                let (ev, _) = spec_events(|e| {
                    Speculate::new(&mut te, &mut dr)
                        .unwrap()
                        .generate(req(p, max), e)
                });
                solo_launches += dr.launches();
                want.push(collect_ids(&ev));
            }
            let mut te = open_target(&t_graph, &tw, 32, &settings);
            let mut dr = open_drafter(&d_graph, &dw, 32, 4, 0, &settings);
            let mut batch = BatchDFlash::new(&mut te, &mut dr).unwrap();
            let chans: Vec<_> = prompts
                .iter()
                .map(|&(p, max)| {
                    let (tx, rx) = std::sync::mpsc::channel();
                    batch.submit(req(p, max), Box::new(move |e| tx.send(e).is_ok()));
                    rx
                })
                .collect();
            while batch.step().unwrap() {}
            let got: Vec<Vec<u32>> = chans
                .into_iter()
                .map(|r| collect_ids(&r.try_iter().collect::<Vec<_>>()))
                .collect();
            assert_eq!(got, want, "{label}");
            assert!(
                dr.launches() < solo_launches,
                "{label}: batched launches {} should be fewer than solo sum {solo_launches}",
                dr.launches()
            );
        }
    }
}

/// Stateful target and DFlash drafter graphs without PLE.
fn stateful_pair(seqs: u64, ctx: u64) -> (tessera_graph::Graph, tessera_graph::Graph) {
    use tessera_engine::qwen4_exp::{self, Moe};
    let mut cfg = qwen4_exp::Config::tiny();
    cfg.ple = None;
    (cfg.stack.max_seqs, cfg.stack.max_context) = (seqs, ctx);
    let spec = target_spec(
        cfg.stack.vocab,
        cfg.stack.hidden,
        cfg.stack.layers,
        cfg.tied,
    );
    let d_cfg = dflash::Config::toy(&spec, 4, 0, seqs, ctx);
    cfg.stack.taps = d_cfg.tap_layers();
    (
        qwen4_exp::stepper::<Moe>(&cfg),
        dflash::stepper::<Norm>(&d_cfg),
    )
}

/// Stateful `BatchDFlash` without PLE matches greedy and exact-tail reuse.
#[test]
fn stateful_exact_reuse() {
    use tessera_engine::{Batch, Fair};

    let (t_graph, d_graph) = stateful_pair(4, 32);
    let (tw, dw, settings) = (
        weights(&t_graph, &mut Noise(173)),
        weights(&d_graph, &mut Noise(179)),
        host_settings(),
    );
    let plain_one = |p: &[u32], max: usize| {
        let mut e = open_target(&t_graph, &tw, 32, &settings);
        let mut b = Batch::new(&mut e, Box::new(Fair));
        let (tx, rx) = std::sync::mpsc::channel();
        b.submit(req(p, max), Box::new(move |ev| tx.send(ev).is_ok()));
        while b.step().unwrap() {}
        collect_ids(&rx.try_iter().collect::<Vec<_>>())
    };
    let prompts: &[(&[u32], usize)] = &[(&[1, 3, 5, 2], 7), (&[4, 9, 2, 6, 1], 9), (&[7, 2, 8], 6)];
    let want: Vec<Vec<u32>> = prompts.iter().map(|&(p, m)| plain_one(p, m)).collect();
    for paged in [false, true] {
        let recipe = paged_recipe(paged);
        for slice in [&prompts[..1], prompts] {
            let mut te = open_engine(&t_graph, &tw, 32, &recipe, &settings);
            let mut dr = open_drafter(&d_graph, &dw, 32, 4, 0, &settings);
            assert_eq!(run_batch_reqs(&mut te, &mut dr, slice), want[..slice.len()]);
        }
        let mut te = open_engine(&t_graph, &tw, 32, &recipe, &settings);
        assert!(te.stateful() && te.exact_tail_reusable());
        let mut dr = open_drafter(&d_graph, &dw, 32, 4, 0, &settings);
        let mut batch = BatchDFlash::new(&mut te, &mut dr)
            .unwrap()
            .with_prefill_chunk(6);
        batch.reuse();
        let base = [1u32, 3, 5, 2, 7];
        let (ids1, kept1) = run_reuse_seq(&mut batch, &[(&base, 4)]);
        let longer = [&base[..], &ids1[0][..], &[9]].concat();
        let diverged = [1, 3, 11, 2, 7];
        let (ids2, kept2) = run_reuse_seq(&mut batch, &[(&longer, 4), (&diverged, 4)]);
        assert_eq!((kept1[0], kept2[1]), (0, 0));
        assert!(kept2[0] >= base.len() + ids1[0].len() - 1);
        assert_eq!(ids1[0], plain_one(&base, 4));
        assert_eq!(ids2[0], plain_one(&longer, 4));
        assert_eq!(ids2[1], plain_one(&diverged, 4));

        // Multi-chunk prefill saves rolling boundaries preserved across queries.
        let doc: Vec<u32> = (0..13).map(|i| (i % 7) + 1).collect();
        let q1 = [&doc[..], &[4, 5]].concat();
        let q2 = [&doc[..], &[6, 7]].concat();
        let q3 = [&doc[..], &[8, 2]].concat();
        let q4 = [&doc[..7], &[9, 8, 7]].concat();
        let (r1, k1) = run_reuse_seq(&mut batch, &[(&q1, 4)]);
        let (r2, k2) = run_reuse_seq(&mut batch, &[(&q2, 4)]);
        let (r3, k3) = run_reuse_seq(&mut batch, &[(&q3, 4)]);
        let (r4, k4) = run_reuse_seq(&mut batch, &[(&q4, 4)]);
        assert_eq!((k1[0], k2[0], k3[0], k4[0]), (0, 12, 12, 6));
        assert_eq!(r1[0], plain_one(&q1, 4));
        assert_eq!(r2[0], plain_one(&q2, 4));
        assert_eq!(r3[0], plain_one(&q3, 4));
        assert_eq!(r4[0], plain_one(&q4, 4));
    }
}

/// Sampled stateful `BatchDFlash` preserves the 64-token tail split.
#[test]
fn sampled_tail_split() {
    use tessera_engine::Sampling;

    let (t_graph, d_graph) = stateful_pair(2, 600);
    let (tw, dw, settings) = (
        weights(&t_graph, &mut Noise(181)),
        weights(&d_graph, &mut Noise(191)),
        host_settings(),
    );
    let mut te = open_engine(&t_graph, &tw, 600, &paged_recipe(false), &settings);
    let mut dr = open_drafter(&d_graph, &dw, 600, 4, 0, &settings);
    let mut batch = BatchDFlash::new(&mut te, &mut dr)
        .unwrap()
        .with_prefill_chunk(512);
    batch.reuse();
    let run_sampled = |b: &mut BatchDFlash<'_>, toks: &[u32]| -> usize {
        let mut r = req(toks, 2);
        r.sampling = Sampling {
            temperature: 0.8,
            seed: Some(11),
            ..Sampling::default()
        };
        let (tx, rx) = std::sync::mpsc::channel();
        b.submit(r, Box::new(move |ev| tx.send(ev).is_ok()));
        while b.step().unwrap() {}
        rx.try_iter()
            .find_map(|ev| match ev {
                tessera_engine::Event::Kept(k) => Some(k),
                _ => None,
            })
            .unwrap_or(0)
    };
    let base: Vec<u32> = (0..520).map(|i| ((i % 7) + 1) as u32).collect();
    let mut q2 = base.clone();
    q2[480] = 9;
    let mut q3 = base.clone();
    q3[470] = 10;
    assert_eq!(run_sampled(&mut batch, &base), 0);
    assert_eq!(run_sampled(&mut batch, &q2), 456);
    assert_eq!(run_sampled(&mut batch, &q3), 456);
}

#[test]
fn batch_dflash_knobs() {
    let (t_graph, d_graph) = toy_pair(32);
    let tw = weights(&t_graph, &mut Noise(83));
    let dw = weights(&d_graph, &mut Noise(89));
    let prompts: &[(&[u32], usize)] = &[(&[2, 5, 1, 7, 3, 4, 6], 6), (&[4, 2, 6], 5)];
    let settings = Settings::default();
    let run = |shape: &[&str], chunk: Option<usize>| {
        let mut recipe = paged_recipe(true);
        for flag in shape {
            recipe.shape.parse(flag).unwrap();
        }
        let mut te = open_engine(&t_graph, &tw, 32, &recipe, &settings);
        let mut dr = open_drafter(&d_graph, &dw, 32, 4, 0, &settings);
        let knob = te.knob_reader();
        let mut batch = BatchDFlash::new(&mut te, &mut dr).unwrap().with_knobs(knob);
        if let Some(rows) = chunk {
            batch = batch.with_prefill_chunk(rows);
        }
        stepped(&mut batch, prompts)
    };
    let (steps, want) = run(&[], None);
    // Two prompt rows a step: more steps, the same tokens.
    let (chunked, got) = run(&["batch:rows=2"], None);
    assert!(chunked > steps && got == want, "{chunked} vs {steps}");
    // `--max-batch-rows` goes after the knobs and wins.
    assert_eq!(run(&["batch:rows=2"], Some(2048)), (steps, want.clone()));
    let pool = [
        "kv:grow_percent=150",
        "kv:keep_percent=1000",
        "spec:headroom_rows=0",
    ];
    assert_eq!(run(&pool, None).1, want);
}

#[test]
fn sliding_window_matches_solo() {
    let mut cfg = Config::toy(2, 48);
    cfg.tied = false;
    cfg.stack.taps = vec![1, 2];
    let spec = target_spec(cfg.stack.vocab, cfg.stack.hidden, cfg.stack.layers, false);
    let mut d_cfg = dflash::Config::toy(&spec, 4, 0, 2, 48);
    d_cfg.sliding_window = Some(6);
    let (t_graph, d_graph) = (
        stepper::<Norm, Swiglu>(&cfg),
        dflash::stepper::<Norm>(&d_cfg),
    );
    let (tw, dw) = (
        weights(&t_graph, &mut Noise(157)),
        weights(&d_graph, &mut Noise(163)),
    );
    let p1: Vec<u32> = (0..22).map(|i| (i % 7) + 1).collect();
    let p2: Vec<u32> = (0..17).map(|i| ((i * 3) % 7) + 1).collect();
    let mut p3 = p1.clone();
    p3.extend_from_slice(&[5, 2, 4, 1, 6, 3, 2, 7]);
    let prompts: &[(&[u32], usize)] = &[(&p1, 10), (&p2, 8)];
    let settings = host_settings();
    let want = run_solo_refs(&t_graph, &d_graph, &tw, &dw, 48, &settings, prompts);
    for chunk in [3usize, 10] {
        let mut te = open_target(&t_graph, &tw, 48, &settings);
        let mut dr = open_drafter(&d_graph, &dw, 48, 4, 0, &settings);
        assert_eq!(dr.sliding_window(), Some(6));
        let mut batch = BatchDFlash::new(&mut te, &mut dr)
            .unwrap()
            .with_prefill_chunk(chunk);
        let mut rxs = Vec::new();
        for &(p, max) in prompts {
            let (tx, rx) = std::sync::mpsc::channel();
            batch.submit(req(p, max), Box::new(move |e| tx.send(e).is_ok()));
            rxs.push(rx);
        }
        while batch.step().unwrap() {}
        let got: Vec<Vec<u32>> = rxs
            .into_iter()
            .map(|r| collect_ids(&r.try_iter().collect::<Vec<_>>()))
            .collect();
        assert_eq!(got, want, "chunk={chunk}");
        let (tap_rows, max_tap_end) = dr.tap_stats();
        assert!(
            tap_rows <= 12 + 18 && max_tap_end <= 6 + 10,
            "chunk={chunk}: expected windowed taps <= 30 / end <= 16, got {tap_rows} / {max_tap_end}"
        );
    }
    let reuse_prompts: &[(&[u32], usize)] = &[(&p1, 6), (&p3, 6)];
    let want_reuse = run_solo_refs(&t_graph, &d_graph, &tw, &dw, 48, &settings, reuse_prompts);
    let mut te = open_target(&t_graph, &tw, 48, &settings);
    let mut dr = open_drafter(&d_graph, &dw, 48, 4, 0, &settings);
    let mut batch = BatchDFlash::new(&mut te, &mut dr)
        .unwrap()
        .with_prefill_chunk(6);
    batch.reuse();
    let (got_reuse, kept) = run_reuse_seq(&mut batch, reuse_prompts);
    assert_eq!(got_reuse, want_reuse);
    assert_eq!(kept, vec![0, 22]);
    let (tap_rows, max_tap_end) = dr.tap_stats();
    assert!(
        tap_rows <= 12 + 12 && max_tap_end <= 6 + 6,
        "reuse: expected windowed taps <= 24 / end <= 12, got {tap_rows} / {max_tap_end}"
    );
}
