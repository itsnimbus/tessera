//! Headless host-embed MLA MTP speculative decoding parity (TP=2).

mod common;

use common::{
    collect_ids, gen_ids, host_settings, loopback_links, open_mtp, open_ranked_target, open_target,
    req, spec_events, two_place,
};
use std::io::Write;
use tessera_engine::{Event, PleConfig, PleRowFormat, PleStore, Reason, Recipe, Settings, Weight};
use tessera_graph::Graph;
use tessera_interp::Tensor;
use tessera_models::{mla, mtp};
use tessera_speculate::{BatchMtp, Drafter, MtpDrafter, MtpSpeculate};
use tessera_testkit::{Noise, weights};

fn small_mla_cfg() -> mla::Config {
    let mut cfg = mla::Config::deepseek_small();
    cfg.stack.vocab = 128;
    cfg.stack.max_seqs = 2;
    cfg.stack.max_context = 24;
    cfg.stack.ffn = 64;
    cfg.index = Some(mla::Index {
        heads: 2,
        dim: 16,
        keep: 8,
        every: 1,
        rope_interleave: true,
    });
    cfg.stack.taps = vec![mtp::tap_layer(&cfg)];
    cfg
}

fn ple_from_embed(embed: &[f32], vocab: usize, hidden: usize) -> PleConfig {
    let dir = tessera_testkit::scratch(&format!("{}-mla-ple", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("embed.f32");
    let mut f = std::fs::File::create(&path).unwrap();
    for &v in embed {
        f.write_all(&v.to_le_bytes()).unwrap();
    }
    PleConfig::direct(path, 0, PleRowFormat::F32, vocab, hidden, 64)
}

fn as_weights(ts: &[Tensor]) -> Vec<Weight> {
    ts.iter().map(|t| Weight::Floats(t.clone())).collect()
}

fn ranked_mtp(
    g: &Graph,
    seed: u64,
    ctx: usize,
    settings: &Settings,
    sums: Box<dyn tessera_engine::comm::Transport>,
) -> MtpDrafter {
    let mut dr = MtpDrafter::open_ranked(
        g.clone(),
        ctx,
        (&Recipe::default(), settings),
        two_place(true),
        sums,
    )
    .unwrap();
    let ws = as_weights(&weights(g, &mut Noise(seed)));
    for (i, w) in ws.iter().enumerate() {
        dr.load_weight(i as u32, w).unwrap();
    }
    dr
}

#[test]
fn headless_ple_tp_matches() {
    let cfg = small_mla_cfg();
    let base_g = mla::stepper::<mla::Moe>(&cfg);
    let host_g = mla::stepper_host_embed::<mla::Moe>(&cfg);
    let mtp_g = mtp::headless_host_embed::<mla::Moe>(&mtp::config(&cfg, true));
    let base_t = weights(&base_g, &mut Noise(97));
    let embed = base_t[0].floats().unwrap();
    let ple = ple_from_embed(embed, cfg.stack.vocab as usize, cfg.stack.hidden as usize);
    let body_t = base_t[1..].to_vec();
    let settings = host_settings();
    let mut baseline = open_target(&base_g, &base_t, 24, &settings);
    let prompts: &[(&[u32], usize)] = &[(&[2, 6, 1, 9], 7), (&[4, 1, 5, 3], 7), (&[8, 3, 7], 6)];
    let expected: Vec<Vec<u32>> = prompts
        .iter()
        .map(|&(p, max)| gen_ids(&mut baseline, req(p, max)))
        .collect();

    let [[s0, s1], [c0, c1]] = loopback_links();
    let (bg_f, hg_f, mg_f, ple_f, s_f) = (
        base_g.clone(),
        host_g.clone(),
        mtp_g.clone(),
        ple.clone(),
        settings.clone(),
    );
    let follower = std::thread::spawn(move || {
        let [ts, ms] = Drafter::share_transport(Box::new(s1));
        let bt = weights(&bg_f, &mut Noise(97));
        let bw = as_weights(&bt[1..]);
        let mut te = open_ranked_target(hg_f, 24, &s_f, two_place(true), (ts, c1), &bw);
        te.set_ple(PleStore::open(ple_f).unwrap());
        let mut dr = ranked_mtp(&mg_f, 101, 24, &s_f, ms);
        BatchMtp::new(&mut te, &mut dr, 2)
            .unwrap()
            .with_prefill_chunk(3)
            .follow()
            .unwrap();
    });

    let [ts, ms] = Drafter::share_transport(Box::new(s0));
    let bw = as_weights(&body_t);
    let mut target = open_ranked_target(host_g, 24, &settings, two_place(true), (ts, c0), &bw);
    target.set_ple(PleStore::open(ple).unwrap());
    assert!(!target.stateful(), "direct host embed must stay stateless");
    let mut drafter = ranked_mtp(&mtp_g, 101, 24, &settings, ms);
    let mut batch = BatchMtp::new(&mut target, &mut drafter, 2)
        .unwrap()
        .with_prefill_chunk(3);
    let mut rxs = Vec::new();
    for &(p, max) in prompts {
        let (tx, rx) = std::sync::mpsc::channel();
        batch.submit(
            req(p, max),
            Box::new(move |e| {
                let _ = tx.send(e);
                true
            }),
        );
        rxs.push(rx);
    }
    while batch.step().unwrap() {}
    drop(batch);
    target.dismiss().unwrap();
    follower.join().unwrap();

    for (rx, want) in rxs.into_iter().zip(&expected) {
        let evs: Vec<_> = rx.try_iter().collect();
        assert_eq!(&collect_ids(&evs), want);
        assert_eq!(evs.last(), Some(&Event::Done(Reason::Length)));
    }
}

#[test]
fn solo_headless_ple() {
    let mut cfg = small_mla_cfg();
    cfg.stack.max_seqs = 1;
    let base_g = mla::stepper::<mla::Moe>(&cfg);
    let host_g = mla::stepper_host_embed::<mla::Moe>(&cfg);
    let mtp_g = mtp::headless_host_embed::<mla::Moe>(&mtp::config(&cfg, true));
    let base_t = weights(&base_g, &mut Noise(71));
    let mtp_t = weights(&mtp_g, &mut Noise(73));
    let ple = ple_from_embed(
        base_t[0].floats().unwrap(),
        cfg.stack.vocab as usize,
        cfg.stack.hidden as usize,
    );
    let settings = host_settings();
    let mut baseline = open_target(&base_g, &base_t, 24, &settings);
    let mut target = open_target(&host_g, &base_t[1..], 24, &settings);
    target.set_ple(PleStore::open(ple).unwrap());
    assert!(!target.stateful(), "direct host embed must stay stateless");
    let mut drafter = open_mtp(&mtp_g, &mtp_t, 24, &settings);
    let prompt = [3u32, 9, 4, 11];
    let mut sp = MtpSpeculate::new(&mut target, &mut drafter, 2)
        .unwrap()
        .with_prefill_chunk(2);
    let (got, _) = spec_events(|e| sp.generate(req(&prompt, 8), e));
    assert_eq!(collect_ids(&got), gen_ids(&mut baseline, req(&prompt, 8)));
}
