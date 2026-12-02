use crate::probe::{Launch, Picked};
use crate::ranks::{decode_visual, encode_visual, zigzag_order};
use crate::testing::{float_weights, host_settings, loopback_links, row, two_place};
use crate::{Engine, VisualPrompt, VisualSpan};
use tessera_engine_comm::Transport;
use tessera_lower::Recipe;
use tessera_models::hy4::{Config, PlainLatent, stepper};

#[test]
fn zigzag_balances_chunks() {
    for (filled, chunks, ranks, page) in [(4096, 2, 4, 64), (2048, 1, 4, 64), (16, 2, 2, 8)] {
        let (perm, inv) = zigzag_order(filled, chunks, ranks, page).expect("order");
        assert_eq!(perm.len(), filled);
        assert_eq!(inv.len(), filled);
        for i in 0..filled {
            assert_eq!(perm[inv[i] as usize], i);
            assert_eq!(inv[perm[i]] as usize, i);
        }
        let len = filled / chunks;
        let per = len / ranks;
        for c in 0..chunks {
            let base = c * len;
            let mut sums = Vec::with_capacity(ranks);
            for r in 0..ranks {
                let slice = &perm[base + r * per..base + (r + 1) * per];
                assert!(slice.iter().all(|&i| i >= base && i < base + len));
                assert!(slice.windows(2).all(|w| w[0] < w[1]));
                sums.push(slice.iter().sum::<usize>());
            }
            assert!(sums.iter().all(|&s| s == sums[0]), "imbalanced: {sums:?}");
        }
    }
    assert!(zigzag_order(4, 2, 2, 8).is_none());
    assert!(zigzag_order(16, 1, 1, 8).is_none());
}

#[test]
fn visual_codec_roundtrip() {
    let vis = VisualPrompt {
        embeddings: vec![1.5, -2.25, 0.0, 4.0],
        hidden: 2,
        spans: vec![VisualSpan {
            pos: 3,
            len: 2,
            embed_off: 0,
            grid_h: 1,
            grid_w: 2,
            row_stride: 2,
        }],
    };
    let wire = encode_visual(2, Some(&vis));
    let (slot, got) = decode_visual(&wire[4..]).unwrap();
    let got = got.unwrap();
    assert_eq!((slot, got.hidden, got.spans), (2, 2, vis.spans));
    assert_eq!(got.embeddings, vis.embeddings);

    let clear = encode_visual(2, None);
    assert_eq!(clear.len(), 12);
    let (slot, cleared) = decode_visual(&clear[4..]).unwrap();
    assert_eq!(slot, 2);
    assert!(cleared.is_none());
}

fn open_vis(g: tessera_graph::Graph, links: Option<[tessera_engine_comm::Sockets; 2]>) -> Engine {
    let settings = host_settings();
    let stored = float_weights(&g, 13);
    let mut eng = match links {
        Some([sums, ctrl]) => Engine::open_ranked(
            g,
            16,
            (&Recipe::default(), &settings),
            two_place(false),
            sums,
            Box::new(ctrl) as Box<dyn Transport>,
        ),
        None => Engine::open(g, 16, &Recipe::default(), &settings),
    }
    .unwrap();
    eng.load(&stored).unwrap();
    eng
}

#[test]
fn ranks_sync_visual() {
    let mut cfg = Config::hy4_small();
    (cfg.mrope_section, cfg.multimodal) = ([1, 1, 0], true);
    let hidden = cfg.stack.hidden as usize;
    let g = stepper::<PlainLatent>(&cfg);
    let [[s0, s1], [c0, c1]] = loopback_links();
    let g1 = g.clone();
    let follower = std::thread::spawn(move || open_vis(g1, Some([s1, c1])).follow().unwrap());
    let mut lead = open_vis(g.clone(), Some([s0, c0]));
    let mut alone = open_vis(g, None);

    let vis = VisualPrompt {
        embeddings: (0..2 * hidden)
            .map(|i| if i % 2 == 0 { 2.5 } else { -1.5 })
            .collect(),
        hidden,
        spans: vec![VisualSpan {
            pos: 1,
            len: 2,
            embed_off: 0,
            grid_h: 1,
            grid_w: 2,
            row_stride: 2,
        }],
    };
    let rows = vec![row(0, 2, 0), row(0, 9, 1), row(0, 9, 2), row(0, 4, 3)];
    lead.set_slot_visual(0, Some(vis.clone()));
    alone.set_slot_visual(0, Some(vis));
    let (got_vis, want_vis) = (lead.step(&rows).unwrap(), alone.step(&rows).unwrap());
    assert_eq!(got_vis, want_vis);

    lead.set_slot_visual(0, None);
    alone.set_slot_visual(0, None);
    let (got_txt, want_txt) = (lead.step(&rows).unwrap(), alone.step(&rows).unwrap());
    assert_eq!(got_txt, want_txt);
    assert_ne!(got_vis, got_txt);
    lead.dismiss().unwrap();
    follower.join().unwrap();
}

#[test]
fn ranks_agree_tune() {
    let g = stepper::<PlainLatent>(&Config::hy4_small());
    let [[s0, s1], [c0, c1]] = loopback_links();
    let g1 = g.clone();
    let follower = std::thread::spawn(move || {
        let mut eng = open_vis(g1, Some([s1, c1]));
        let ask = eng.heed().unwrap();
        let agreed = eng.agree(Err("no room".into())).unwrap();
        (ask, agreed, eng.heed().unwrap())
    });
    let mut lead = open_vis(g, Some([s0, c0]));
    lead.tune_ranks(b"{}").unwrap();
    let agreed = lead.agree(Ok(())).unwrap();
    assert_eq!(agreed, Err("rank 1: no room".to_string()));
    lead.dismiss().unwrap();
    let (ask, theirs, after) = follower.join().unwrap();
    assert_eq!((ask.as_deref(), after), (Some(&b"{}"[..]), None));
    assert_eq!(theirs, agreed);
}

#[test]
fn multimodal_mla_ranks() {
    use tessera_models::mla;
    let mut c = mla::Config::glm53_small();
    (c.stack.ffn, c.stack.max_context, c.multimodal) = (512, 64, true);
    let hidden = c.stack.hidden as usize;
    let g = mla::stepper::<mla::RotatedMoe>(&c);
    let open = |g: tessera_graph::Graph, links: Option<[tessera_engine_comm::Sockets; 2]>, on| {
        let mut settings = host_settings();
        if on {
            (settings.own_rows, settings.split_rows) = (4, 8);
        }
        let stored = float_weights(&g, 3);
        let mut eng = match links {
            Some([s, c]) => Engine::open_ranked(
                g,
                64,
                (&Recipe::default(), &settings),
                two_place(true),
                s,
                Box::new(c) as Box<dyn Transport>,
            ),
            None => Engine::open(g, 64, &Recipe::default(), &settings),
        }
        .unwrap();
        eng.load(&stored).unwrap();
        eng
    };
    let [[s0, s1], [c0, c1]] = loopback_links();
    let g1 = g.clone();
    let follower = std::thread::spawn(move || open(g1, Some([s1, c1]), true).follow().unwrap());
    let (mut lead, mut alone) = (open(g.clone(), Some([s0, c0]), true), open(g, None, false));
    let vis = VisualPrompt {
        embeddings: (0..12 * hidden)
            .map(|i| (((i * 37 + 11) % 29) as f32 - 14.0) * 0.25)
            .collect(),
        hidden,
        spans: vec![VisualSpan {
            pos: 3,
            len: 12,
            embed_off: 0,
            grid_h: 3,
            grid_w: 3,
            row_stride: 4,
        }],
    };
    lead.set_slot_visual(0, Some(vis.clone()));
    alone.set_slot_visual(0, Some(vis));
    let rows: Vec<_> = (0..28u32).map(|p| row(0, (p * 5 + 3) % 32, p)).collect();
    let (got, want) = (
        lead.last_logits(&rows).unwrap().0,
        alone.last_logits(&rows).unwrap().0,
    );
    let norm = want.iter().map(|x| x * x).sum::<f32>().sqrt();
    let diff = got
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f32>()
        .sqrt();
    assert!(diff / norm < 1e-4, "rel diff {}", diff / norm);
    assert_eq!(
        lead.last(&[row(0, 7, 28)]).unwrap(),
        alone.last(&[row(0, 7, 28)]).unwrap()
    );
    // Sixteen rows split in halves of eight, each owned.
    let probe = lead.probe();
    let lowered = probe.explain(&Recipe::default(), Launch::Prefill(16));
    let lowered = lowered.unwrap();
    assert_eq!(lowered.picked, Picked::SplitOwned);
    let graph = probe.graph_of(&lowered);
    assert!(!std::ptr::eq(graph, probe.graph()));
    let covered = lowered.plan.steps.iter().flat_map(|s| &s.covers);
    assert!(covered.clone().all(|c| (c.0 as usize) < graph.nodes.len()));
    lead.dismiss().unwrap();
    follower.join().unwrap();
}
