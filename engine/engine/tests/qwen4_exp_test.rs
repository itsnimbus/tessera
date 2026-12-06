//! End-to-end parity between qwen4_exp forward and ragged stepper.

use tessera_engine::comm::Sockets;
use tessera_engine::qwen4_exp::{Config, DenseMlp, Index, Moe, program, stepper};
use tessera_engine::testing::{
    argmax_rows, batch_events, collect_ids, float_weights, host_settings, kept_k, loopback_links,
    open_ranked_target, open_target, ple_table, req, row, two_place,
};
use tessera_engine::{Batch, Engine, Event, Fair, PleConfig, PleStore, Row, Settings, Tensor};
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, max_abs_diff, weights};

fn push_rows(out: &mut Vec<Row>, slot: u32, seq: &[u32], range: std::ops::Range<usize>) {
    for (t, &token) in seq[range.clone()].iter().enumerate() {
        out.push(row(slot, token, (range.start + t) as u32));
    }
}

fn check_chunked(engine: &mut Engine, [seq0, seq1]: [&[u32]; 2], logits: &[f32], vocab: usize) {
    let ctx = seq0.len();
    let want = argmax_rows(logits, vocab);
    let argmax = |s: usize, t: usize| want[s * ctx + t];
    let mut chunk1 = Vec::new();
    push_rows(&mut chunk1, 0, seq0, 0..5);
    push_rows(&mut chunk1, 1, seq1, 0..3);
    let out1 = engine.step(&chunk1).unwrap();
    for (t, &got) in out1[..5].iter().enumerate() {
        assert_eq!(got, argmax(0, t), "slot 0 chunk1 pos {t}");
    }
    for (t, &got) in out1[5..8].iter().enumerate() {
        assert_eq!(got, argmax(1, t), "slot 1 chunk1 pos {t}");
    }
    let mut chunk2 = Vec::new();
    push_rows(&mut chunk2, 0, seq0, 5..9);
    push_rows(&mut chunk2, 1, seq1, 3..ctx);
    let out2 = engine.step(&chunk2).unwrap();
    for (i, &got) in out2[..4].iter().enumerate() {
        assert_eq!(got, argmax(0, 5 + i), "slot 0 chunk2 pos {}", 5 + i);
    }
    for (i, &got) in out2[4..].iter().enumerate() {
        assert_eq!(got, argmax(1, 3 + i), "slot 1 chunk2 pos {}", 3 + i);
    }
    for (i, &token) in seq0[9..ctx].iter().enumerate() {
        let t = 9 + i;
        let got = engine.step(&[row(0, token, t as u32)]).unwrap();
        assert_eq!(got[0], argmax(0, t), "slot 0 decode pos {t}");
    }
    let mut reset_rows = Vec::new();
    push_rows(&mut reset_rows, 0, seq0, 0..ctx);
    let got_reset = engine.last(&reset_rows).unwrap();
    assert_eq!(got_reset[0], argmax(0, ctx - 1), "slot 0 reset parity");
}

fn check_moe_parity(c: &Config, ple_cfg: PleConfig) -> Vec<f32> {
    let fwd = program::<Moe>(c);
    let step = stepper::<Moe>(c);
    let w = weights(&fwd, &mut Noise(7));

    let seq0 = [1u32, 3, 5, 2, 7, 4, 9, 6, 15, 2, 8];
    let seq1 = [4u32, 0, 11, 13, 2, 1, 6, 3, 5, 7, 10];
    let ctx = seq0.len();

    let ple_width = ple_cfg.embed_dim();
    let mut ref_ple = PleStore::open(ple_cfg.clone()).unwrap();
    let mut all_rows = Vec::new();
    for (s, seq) in [seq0, seq1].iter().enumerate() {
        push_rows(&mut all_rows, s as u32, seq, 0..ctx);
    }
    let ple_flat = ref_ple.fill(&all_rows, all_rows.len()).unwrap();
    let ple_fwd = Tensor::f32(vec![2, ctx, ple_width], ple_flat.floats().unwrap().to_vec());

    let mut toks = Vec::new();
    toks.extend_from_slice(&seq0);
    toks.extend_from_slice(&seq1);
    let mut pos = Vec::new();
    for _ in 0..2 {
        pos.extend(0..ctx as u32);
    }
    let fwd_out = tessera_interp::run(
        &fwd,
        &w,
        0,
        &[
            Tensor::u32(vec![2, ctx], toks),
            Tensor::u32(vec![2, ctx], pos),
            ple_fwd,
        ],
    )
    .unwrap();
    let ref_logits = fwd_out[0].floats().unwrap().to_vec();
    let mut engine = open_target(&step, &w, 16, &host_settings());
    engine.set_ple(PleStore::open(ple_cfg).unwrap());
    check_chunked(
        &mut engine,
        [&seq0, &seq1],
        &ref_logits,
        c.stack.vocab as usize,
    );
    ref_logits
}

#[test]
fn step_matches_forward() {
    let c = Config::tiny();
    let (ple_path, ple_cfg) = ple_table();
    let norm_logits = check_moe_parity(&c, ple_cfg.clone());

    let mut unnorm = c.clone();
    unnorm.norm_topk_prob = false;
    let raw_logits = check_moe_parity(&unnorm, ple_cfg.clone());
    assert_ne!(norm_logits, raw_logits, "norm_topk_prob=false must differ");

    let (ple_path2, mut ple_cfg2) = ple_table();
    ple_cfg2.tables[0].multipliers = vec![400_009, 500_009, 600_011];
    let multi_ple = PleConfig {
        tables: vec![ple_cfg.tables[0].clone(), ple_cfg2.tables[0].clone()],
        ..ple_cfg
    };
    let mut multi = unnorm;
    multi.ple.as_mut().unwrap().layers = vec![0, 1];
    check_moe_parity(&multi, multi_ple);

    let _ = std::fs::remove_file(ple_path);
    let _ = std::fs::remove_file(ple_path2);
}

/// A tiny model rank with its own PLE store.
fn ple_engine(links: Option<[Sockets; 2]>) -> Engine {
    let g = stepper::<Moe>(&Config::tiny());
    let mut engine = match links {
        Some([sums, control]) => {
            let weights = float_weights(&g, 3);
            open_ranked_target(
                g,
                16,
                &host_settings(),
                two_place(false),
                (Box::new(sums), control),
                &weights,
            )
        }
        None => open_target(&g, &weights(&g, &mut Noise(3)), 16, &host_settings()),
    };
    engine.set_ple(PleStore::open(ple_table().1).unwrap());
    engine
}

/// Two ranks with PLE step as one engine does.
#[test]
fn ranks_feed_ple() {
    let [[sums, others], [control, told]] = loopback_links();
    let follower = std::thread::spawn(move || ple_engine(Some([others, told])).follow().unwrap());
    let mut lead = ple_engine(Some([sums, control]));
    let mut alone = ple_engine(None);
    let mut rows = Vec::new();
    push_rows(&mut rows, 0, &[1, 3, 5, 2], 0..4);
    push_rows(&mut rows, 1, &[4, 15, 11], 0..3);
    for rows in [rows, vec![row(0, 7, 4)]] {
        assert_eq!(lead.step(&rows).unwrap(), alone.step(&rows).unwrap());
    }
    assert!(lead.kernels().contains_key("all_reduce"));
    let g = stepper::<Moe>(&Config::tiny());
    let at = |name: &str| {
        g.weights
            .iter()
            .position(|w| tessera_engine::PathSeg::dotted(&w.path) == name)
            .unwrap() as u32
    };
    for name in [
        "layers.0.linear.q",
        "layers.0.linear.k",
        "layers.0.linear.v",
        "layers.0.linear.conv_q",
        "layers.0.linear.dt_bias",
        "layers.0.linear.a_log",
        "layers.0.linear.out",
    ] {
        assert!(lead.share(at(name)).is_some(), "expected {name} split");
    }
    assert!(lead.share(at("layers.0.linear.norm")).is_none());
    lead.dismiss().unwrap();
    follower.join().unwrap();
}

/// The events of one answer.
fn answer(batch: &mut Batch, tokens: Vec<u32>) -> Vec<Event> {
    batch_events(batch, &tokens, 3)
}

/// Stateful PLE models reuse prompt snapshots and exact tails.
#[test]
fn stateful_ple_reuses_prefix() {
    let mut engine = ple_engine(None);
    assert!(engine.stateful() && engine.exact_tail_reusable());
    let mut batch = Batch::new(&mut engine, Box::new(Fair));
    batch.reuse();
    let base = vec![1u32, 3, 5, 2, 7];
    batch_events(&mut batch, &base, 3);
    let check = |b: &mut Batch<'_>, p: Vec<u32>, min_k: usize| {
        let ev = answer(b, p.clone());
        assert!(kept_k(&ev).is_some_and(|k| k >= min_k));
        let (got, mut f) = (collect_ids(&ev), ple_engine(None));
        let exp = collect_ids(&answer(&mut Batch::new(&mut f, Box::new(Fair)), p));
        assert_eq!(got, exp);
        got
    };
    let sib = [&base[..], &[9u32, 4]].concat();
    let out = check(&mut batch, sib.clone(), base.len());
    check(&mut batch, [&sib[..], &out[..]].concat(), sib.len());
}

/// Stateful sconv+SWA models reuse exact tails and prompt snapshots.
#[test]
fn exact_tail_reuses() {
    use tessera_lower::kept as layout;
    use tessera_models::inkling2::{self, Plain};
    let c = inkling2::Config::small();
    let g = inkling2::stepper::<Plain>(&c);
    let w = float_weights(&g, 41);
    let settings = host_settings();
    let layouts: [&'static dyn layout::Layout; 2] = [layout::DENSE, &layout::PAGED16];
    for kept in layouts {
        let recipe = tessera_engine::Recipe {
            kept,
            ..tessera_engine::Recipe::default()
        };
        let open = || {
            let mut e = Engine::open(g.clone(), 16, &recipe, &settings).unwrap();
            e.load(&w).unwrap();
            e
        };
        let fresh = |t: Vec<u32>| {
            collect_ids(&batch_events(
                &mut Batch::new(&mut open(), Box::new(Fair)),
                &t,
                3,
            ))
        };
        let mut engine = open();
        assert!(engine.stateful());
        assert!(engine.exact_tail_reusable());
        let mut batch = Batch::new(&mut engine, Box::new(Fair));
        batch.reuse();
        let base = vec![1u32, 3, 5, 2, 7];
        let first = collect_ids(&batch_events(&mut batch, &base, 3));
        let fed_len = base.len() + first.len() - 1;
        let mut longer = [&base[..], &first[..]].concat();
        longer.push(9);
        let events = batch_events(&mut batch, &longer, 3);
        assert_eq!(kept_k(&events), Some(fed_len));
        assert_eq!(batch.totals().unwrap().hits, 1);
        assert_eq!(collect_ids(&events), fresh(longer.clone()));

        // A reply that diverges rewinds to the prompt boundary.
        let mut alt = [&longer[..], &collect_ids(&events)[..]].concat();
        alt[longer.len()] = (alt[longer.len()] + 1) % 50 + 1;
        let snap = batch_events(&mut batch, &alt, 3);
        assert_eq!(kept_k(&snap), Some(longer.len()));
        assert_eq!(batch.totals().unwrap().hits, 2);
        assert_eq!(collect_ids(&snap), fresh(alt));

        // Modified prefix safely misses without corrupting output.
        let mut diverged = base.clone();
        diverged[2] = 11;
        let miss = batch_events(&mut batch, &diverged, 3);
        assert_eq!(kept_k(&miss), None);
        assert_eq!(batch.totals().unwrap().hits, 2);
        assert_eq!(collect_ids(&miss), fresh(diverged));
    }
}

fn bits(floats: &[f32]) -> Vec<u32> {
    floats.iter().map(|x| x.to_bits()).collect()
}

/// A tapped tiny model with its own PLE store.
fn tapped_engine(g: &tessera_engine::Graph, settings: &Settings) -> Engine {
    let mut engine = open_target(g, &weights(g, &mut Noise(3)), 16, settings);
    engine.set_ple(PleStore::open(ple_table().1).unwrap());
    engine
}

/// A verify then a commit store what plain steps store.
#[test]
fn commit_matches_steps() {
    let mut c = Config::tiny();
    c.stack.taps = vec![1, 2];
    let g = stepper::<Moe>(&c);
    let (mut prompt, mut drafts) = (Vec::new(), Vec::new());
    let seq = [1u32, 3, 5, 2, 7, 4, 9, 6];
    push_rows(&mut prompt, 0, &seq, 0..4);
    push_rows(&mut drafts, 0, &seq, 4..8);
    for settings in runs() {
        for kept in 1..=drafts.len() {
            let mut spec = tapped_engine(&g, &settings);
            let mut plain = tapped_engine(&g, &settings);
            spec.step_taps(&prompt).unwrap();
            plain.step_taps(&prompt).unwrap();
            let before = spec.recurrent_state().unwrap();
            let (ids, taps) = spec.verify(&drafts).unwrap();
            assert_eq!(bits(&spec.recurrent_state().unwrap()), bits(&before));
            spec.commit(kept).unwrap();
            let (want_ids, want_taps) = plain.step_taps(&drafts[..kept]).unwrap();
            // A commit with no verify before it stores nothing.
            let stored = bits(&plain.recurrent_state().unwrap());
            spec.commit(kept).unwrap();
            plain.commit(kept).unwrap();
            assert_eq!(bits(&plain.recurrent_state().unwrap()), stored);
            assert_eq!(ids[..kept], want_ids);
            assert_eq!(bits(&taps[..want_taps.len()]), bits(&want_taps));
            let (got, want) = (spec.recurrent_state(), plain.recurrent_state());
            assert_eq!(bits(&got.unwrap()), bits(&want.unwrap()));
        }
    }
}

/// Multi-slot `commit_rows` keeps per-slot counts and preserves idle slots.
#[test]
fn commit_rows_multi() {
    let mut c = Config::tiny();
    (c.stack.max_seqs, c.stack.max_context, c.stack.taps) = (5, 24, vec![1, 2]);
    let (g, ple) = (stepper::<Moe>(&c), ple_table().1);
    let w = weights(&g, &mut Noise(7));
    let (mut prompt, mut drafts, mut plain_rows, mut keep) = (vec![], vec![], vec![], vec![]);
    // Four active slots (32 rows hits `conv_span`) plus idle slot.
    for (s, k) in [(0, 1), (1, 4), (2, 8), (3, 2), (4, 0)] {
        let base: Vec<u32> = (0..12).map(|i| (s * 3 + i + 1) % 15 + 1).collect();
        push_rows(&mut prompt, s, &base, 0..4);
        if k > 0 {
            push_rows(&mut drafts, s, &base, 4..12);
            push_rows(&mut plain_rows, s, &base, 4..4 + k);
            keep.extend((0..8).map(|i| i < k));
        }
    }
    for settings in runs() {
        let open = || {
            let mut e = open_target(&g, &w, 24, &settings);
            e.set_ple(PleStore::open(ple.clone()).unwrap());
            e.step_taps(&prompt).unwrap();
            e
        };
        let (mut spec, mut plain) = (open(), open());
        let before = bits(&spec.recurrent_state().unwrap());
        spec.verify(&drafts).unwrap();
        assert_eq!(bits(&spec.recurrent_state().unwrap()), before);
        spec.commit_rows(&keep).unwrap();
        plain.step_taps(&plain_rows).unwrap();
        let diff = max_abs_diff(
            &spec.recurrent_state().unwrap(),
            &plain.recurrent_state().unwrap(),
        );
        assert!(diff < 1e-5, "recurrent state diff {diff}");
    }
}

/// Dense Qwen4 with QSA (text and multimodal) matches forward.
#[test]
fn dense_qsa_matches_forward() {
    use tessera_engine::{VisualPrompt, VisualSpan};

    let plain_cfg = Config::dense_tiny();
    let mut mm_cfg = plain_cfg.clone();
    mm_cfg.multimodal = true;
    let (fwd, step) = (
        program::<DenseMlp>(&plain_cfg),
        stepper::<DenseMlp>(&plain_cfg),
    );
    let (mm_fwd, mm_step) = (program::<DenseMlp>(&mm_cfg), stepper::<DenseMlp>(&mm_cfg));
    let mut moe_mm = Config::tiny();
    moe_mm.multimodal = true;
    moe_mm.qsa = Some(Index {
        heads: 2,
        head_dim: 8,
        budget: 4,
        compress: 2,
    });
    tessera_graph::verify(&stepper::<Moe>(&moe_mm)).unwrap();
    tessera_graph::verify(&mm_fwd).unwrap();
    tessera_graph::verify(&mm_step).unwrap();
    let w = weights(&fwd, &mut Noise(11));

    let seq0 = [1u32, 17, 5, 22, 7, 41, 9, 6, 33, 2, 58];
    let seq1 = [4u32, 0, 11, 53, 2, 19, 6, 31, 5, 47, 10];
    let (ctx, hidden, vocab) = (
        seq0.len(),
        plain_cfg.stack.hidden as usize,
        plain_cfg.stack.vocab as usize,
    );
    let toks = [seq0, seq1].concat();
    let pos: Vec<u32> = (0..2).flat_map(|_| 0..ctx as u32).collect();
    let plain_out = tessera_interp::run(
        &fwd,
        &w,
        0,
        &[
            Tensor::u32(vec![2, ctx], toks.clone()),
            Tensor::u32(vec![2, ctx], pos.clone()),
        ],
    )
    .unwrap();
    let plain_logits = plain_out[0].floats().unwrap();
    for settings in runs() {
        let mut engine = open_target(&step, &w, 16, &settings);
        check_chunked(&mut engine, [&seq0, &seq1], plain_logits, vocab);
    }

    // Diagonal 1D M-RoPE with mask=1 matches text-only forward.
    let diag_mr: Vec<u32> = pos.iter().flat_map(|&p| [p, p, p]).collect();
    let run_mm = |tok_in: Vec<u32>, mr_in: Vec<u32>, emb: Vec<f32>, mk: Vec<f32>| {
        tessera_interp::run(
            &mm_fwd,
            &w,
            0,
            &[
                Tensor::u32(vec![2, ctx], tok_in),
                Tensor::u32(vec![2, ctx], pos.clone()),
                Tensor::u32(vec![2, ctx, 3], mr_in),
                Tensor::f32(vec![2, ctx, hidden], emb),
                Tensor::f32(vec![2, ctx, 1], mk),
            ],
        )
        .unwrap()[0]
            .floats()
            .unwrap()
            .to_vec()
    };
    let diag = run_mm(
        toks.clone(),
        diag_mr.clone(),
        vec![0.0; 2 * ctx * hidden],
        vec![1.0; 2 * ctx],
    );
    let max_diag = max_abs_diff(plain_logits, &diag);
    assert!(max_diag < 1e-5, "diagonal mrope parity diff {max_diag}");

    // Visual span in slot 0 tests 3D M-RoPE and QSA.
    let vis = VisualPrompt {
        spans: vec![VisualSpan {
            pos: 2,
            len: 4,
            embed_off: 0,
            grid_h: 2,
            grid_w: 2,
            row_stride: 2,
        }],
        embeddings: (0..4 * hidden)
            .map(|i| ((i % 23) as f32 - 11.0) * 0.08)
            .collect(),
        hidden,
    };
    let mut mrope = Vec::with_capacity(2 * ctx * 3);
    let mut embeds = vec![0.0f32; 2 * ctx * hidden];
    let mut mask = vec![1.0f32; 2 * ctx];
    for s in 0..2 {
        for p in 0..ctx {
            let sv = (s == 0).then_some(&vis);
            mrope.extend_from_slice(&sv.map_or([p as u32; 3], |v| v.mrope_at(p as u32)));
            if let Some(e) = sv.and_then(|v| v.embed_at(p as u32)) {
                let row_idx = s * ctx + p;
                embeds[row_idx * hidden..(row_idx + 1) * hidden].copy_from_slice(e);
                mask[row_idx] = 0.0;
            }
        }
    }
    let mm_logits = run_mm(toks.clone(), mrope.clone(), embeds.clone(), mask.clone());
    let mut alt_toks = toks.clone();
    alt_toks[2..6].copy_from_slice(&[61, 62, 63, 60]);
    assert_eq!(
        bits(&run_mm(alt_toks, mrope, embeds.clone(), mask.clone())),
        bits(&mm_logits)
    );
    let flat = run_mm(toks, diag_mr, embeds, mask);
    let shift = max_abs_diff(&mm_logits, &flat);
    assert!(shift > 1e-3, "3D M-RoPE should shift logits");
    for settings in runs() {
        let mut engine = open_target(&mm_step, &w, 16, &settings);
        engine.set_slot_visual(0, Some(vis.clone()));
        check_chunked(&mut engine, [&seq0, &seq1], &mm_logits, vocab);
    }
}

/// Visual cuts drop exact reuse and bad IDs return false.
#[test]
fn visual_cut_clears() {
    use tessera_engine::{Recipe, VisualPrompt, VisualSpan};
    use tessera_models::inkling2::{self, Plain};

    let mut c = inkling2::Config::small();
    c.stack.max_context = 48;
    let g = inkling2::stepper::<Plain>(&c);
    let w = float_weights(&g, 53);
    let settings = host_settings();
    let hidden = c.stack.hidden as usize;
    let vis_prompt = || VisualPrompt {
        spans: vec![VisualSpan {
            pos: 4,
            len: 2,
            embed_off: 0,
            grid_h: 1,
            grid_w: 2,
            row_stride: 2,
        }],
        embeddings: vec![0.1; 2 * hidden],
        hidden,
    };

    // Out-of-range snapshot IDs are rejected without allocation.
    let mut probe = Engine::open(g.clone(), 48, &Recipe::default(), &settings).unwrap();
    probe.load(&w).unwrap();
    assert!(!probe.copy_state(0, 4, false).unwrap());
    assert!(!probe.copy_state(0, u32::MAX, true).unwrap());
    assert!(!probe.copy_state(0, u32::MAX, false).unwrap());

    // Retire path: visual cut drops exact entry before text-only admission.
    let mut recipe = Recipe::default();
    recipe.share_kept(1);
    let page = recipe.kept.page().expect("paged layout");
    recipe.share_kept(page * 2);
    let open = || {
        let mut e = Engine::open(g.clone(), 48, &recipe, &settings).unwrap();
        e.load(&w).unwrap();
        e
    };
    let mut e1 = open();
    let mut b1 = Batch::new(&mut e1, Box::new(Fair));
    b1.reuse();
    b1.budget(2);
    let vis_toks: Vec<u32> = (1..=10).collect();
    let mut vr = req(&vis_toks, 3);
    vr.visual = Some(vis_prompt());
    let (tx0, rx0) = std::sync::mpsc::channel();
    b1.submit(vr, Box::new(move |ev| tx0.send(ev).is_ok()));
    while b1.step().unwrap() {}
    assert!(!collect_ids(&rx0.try_iter().collect::<Vec<_>>()).is_empty());
    let text_q = vec![1u32, 2, 3, 4, 20, 21];
    let ev = answer(&mut b1, text_q.clone());
    assert_eq!(kept_k(&ev), None);
    let exp = collect_ids(&answer(
        &mut Batch::new(&mut open(), Box::new(Fair)),
        text_q.clone(),
    ));
    assert_eq!(collect_ids(&ev), exp);

    // Pause path: preempting a visual request clears exact reuse too.
    let mut e2 = open();
    let mut b2 = Batch::new(&mut e2, Box::new(Fair));
    b2.reuse();
    b2.budget(8);
    let long_vis: Vec<u32> = (1..=20).collect();
    let filler: Vec<u32> = (30..50).collect();
    let mut vr2 = req(&long_vis, 2);
    vr2.visual = Some(vis_prompt());
    let (txa, rxa) = std::sync::mpsc::channel();
    let (txb, rxb) = std::sync::mpsc::channel();
    b2.submit(vr2, Box::new(move |ev| txa.send(ev).is_ok()));
    b2.submit(req(&filler, 2), Box::new(move |ev| txb.send(ev).is_ok()));
    while b2.step().unwrap() {}
    assert!(!collect_ids(&rxa.try_iter().collect::<Vec<_>>()).is_empty());
    assert!(!collect_ids(&rxb.try_iter().collect::<Vec<_>>()).is_empty());
    let ev2 = answer(&mut b2, text_q);
    assert_eq!(kept_k(&ev2), None);
    assert_eq!(collect_ids(&ev2), exp);
}
