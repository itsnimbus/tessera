//! BatchMtp preemption and tiered SSD KV restore tests.

mod common;

use common::{
    collect_ids, float_weights, gen_ids, greedy_answers, host_settings, kept_count, loopback_links,
    mla_cfg, open_drafter, open_target, req, two_place,
};
use tessera_engine::{Engine, Recipe, VisualPrompt, VisualSpan};
use tessera_graph::{Bf16, Graph};
use tessera_models::dflash::{self, TargetSpec};
use tessera_models::{mla, mtp};
use tessera_speculate::{BatchMtp, CostModel, Drafter, DualSelector, MtpDrafter, SpecLen};
use tessera_testkit::{Noise, weights};

fn tight_paged(pool_pages: usize, ctx_pages: usize) -> (Recipe, usize, usize) {
    let mut paged = Recipe::default();
    paged.share_kept(1);
    let page = paged.kept.page().expect("paged layout");
    paged.share_kept(page * pool_pages);
    (paged, page, page * ctx_pages)
}

fn open_tp_pair(
    (tg, mg, ctx): (Graph, Graph, usize),
    (r, s): (&Recipe, &tessera_lower::Settings),
    (t_seed, m_seed): (u64, u64),
    sum: Box<dyn tessera_engine::comm::Transport>,
    ctl: Box<dyn tessera_engine::comm::Transport>,
) -> (Engine, MtpDrafter) {
    let [ts, ms] = Drafter::share_transport(sum);
    let (tw, mw) = (float_weights(&tg, t_seed), float_weights(&mg, m_seed));
    let mut te = Engine::open_ranked(tg, ctx, (r, s), two_place(true), ts, ctl).unwrap();
    te.load(&tw).unwrap();
    let mut dr = MtpDrafter::open_ranked(mg, ctx, (r, s), two_place(true), ms).unwrap();
    dr.load(&mw).unwrap();
    (te, dr)
}

fn run_and_check(
    batch: &mut BatchMtp<'_>,
    prompts: &[(Vec<u32>, usize)],
    expected: &[Vec<u32>],
    tag: &str,
) {
    let mut rxs = Vec::new();
    for (toks, max_tokens) in prompts {
        let (tx, rx) = std::sync::mpsc::channel();
        batch.submit(
            req(toks, *max_tokens),
            Box::new(move |e| tx.send(e).is_ok()),
        );
        rxs.push(rx);
    }
    while batch.step().unwrap() {}
    for (i, (rx, want)) in rxs.into_iter().zip(expected).enumerate() {
        let evs: Vec<_> = rx.try_iter().collect();
        assert_eq!(&collect_ids(&evs), want, "{tag} req {i} mismatch");
    }
}

#[test]
fn batch_mtp_preempts() {
    // Pool holds two pages, smaller than two active runs.
    let (paged, page, ctx) = tight_paged(2, 3);
    let mut t_cfg = mla_cfg(true, 16);
    t_cfg.stack.max_seqs = 3;
    t_cfg.stack.max_context = ctx as u64;
    let t_graph = mla::stepper::<mla::Moe>(&t_cfg);
    let m_graph = mtp::stepper::<mla::Moe>(&mtp::config(&t_cfg, true));
    let t_weights = weights(&t_graph, &mut Noise(211));
    let (t_stored, m_stored) = (float_weights(&t_graph, 211), float_weights(&m_graph, 223));
    let settings = host_settings();
    let mut baseline = open_target(&t_graph, &t_weights, ctx, &settings);

    // Two prompts admit at headroom=0 then preempt during decode.
    let p0: Vec<u32> = (0..(page - 2) as u32).map(|i| (i * 3 + 1) % 16).collect();
    let p1: Vec<u32> = (0..(page - 2) as u32).map(|i| (i * 5 + 2) % 16).collect();
    let p2: Vec<u32> = (0..(page + 2) as u32).map(|i| (i * 7 + 4) % 16).collect();
    let prompts = [(p0, 10usize), (p1, 10), (p2, 8)];
    let expected = greedy_answers(&mut baseline, &prompts);

    for headroom in [0usize, 2048] {
        let mut target = Engine::open(t_graph.clone(), ctx, &paged, &settings).unwrap();
        target.load(&t_stored).unwrap();
        let mut drafter = MtpDrafter::open(m_graph.clone(), ctx, &paged, &settings).unwrap();
        drafter.load(&m_stored).unwrap();
        let mut batch = BatchMtp::new(&mut target, &mut drafter, 2)
            .unwrap()
            .with_prefill_chunk(page / 2 + 1)
            .with_admit_headroom(headroom);
        batch.reuse();
        run_and_check(
            &mut batch,
            &prompts,
            &expected,
            &format!("headroom={headroom}"),
        );
    }
}

#[test]
fn batch_mtp_ssd_restore() {
    let (paged, page, ctx) = tight_paged(3, 3);
    let mut t_cfg = mla_cfg(true, 512);
    t_cfg.stack.vocab = 128;
    t_cfg.stack.max_seqs = 2;
    t_cfg.stack.max_context = ctx as u64;
    let t_graph = mla::stepper::<mla::Moe>(&t_cfg);
    let m_graph = mtp::stepper::<mla::Moe>(&mtp::config(&t_cfg, true));
    let settings = host_settings();

    let tmp = tessera_testkit::scratch(&format!("{}-mtp-ssd", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let mk_cfg = |sub: &str| {
        let dir = tmp.join(sub);
        let spec = format!("ssd:{},size=64M,persist=off,keep=all", dir.display());
        tessera_kv::KvConfig::parse_all(&[spec], None).unwrap()
    };
    let (t_kv, m_kv) = (mk_cfg("target"), mk_cfg("mtp"));

    let [[s0, s1], [c0, c1]] = loopback_links();
    let (tg_f, mg_f, s_f, r_f, tk_f, mk_f) = (
        t_graph.clone(),
        m_graph.clone(),
        settings.clone(),
        paged.clone(),
        t_kv.clone(),
        m_kv.clone(),
    );
    let open_pair = move |tg: Graph,
                          mg: Graph,
                          r: &Recipe,
                          s: &tessera_lower::Settings,
                          tk: &tessera_kv::KvConfig,
                          mk: &tessera_kv::KvConfig,
                          sum,
                          ctl| {
        let [ts, ms] = Drafter::share_transport(sum);
        let (tw, mw) = (float_weights(&tg, 227), float_weights(&mg, 229));
        let mut te = Engine::open_ranked(tg, ctx, (r, s), two_place(true), ts, ctl).unwrap();
        te.load(&tw).unwrap();
        te.set_kv_store(tk).unwrap();
        let mut dr = MtpDrafter::open_ranked(mg, ctx, (r, s), two_place(true), ms).unwrap();
        dr.load(&mw).unwrap();
        dr.set_kv_store(mk).unwrap();
        (te, dr)
    };
    let follower = std::thread::spawn(move || {
        let (mut te, mut dr) = open_pair(
            tg_f,
            mg_f,
            &r_f,
            &s_f,
            &tk_f,
            &mk_f,
            Box::new(s1),
            Box::new(c1),
        );
        let mut batch = BatchMtp::new(&mut te, &mut dr, 2)
            .unwrap()
            .with_prefill_chunk(page + 3);
        batch.reuse();
        batch.follow().unwrap();
    });
    let (mut target, mut drafter) = open_pair(
        t_graph.clone(),
        m_graph,
        &paged,
        &settings,
        &t_kv,
        &m_kv,
        Box::new(s0),
        Box::new(c0),
    );
    let t_weights = weights(&t_graph, &mut Noise(227));
    let mut baseline = open_target(&t_graph, &t_weights, ctx, &settings);

    // A spills, B evicts RAM, A2 restores, A_diff0 misses.
    let a: Vec<u32> = (0..(page * 2 + 3) as u32)
        .map(|i| (i * 5 + 1) % 64)
        .collect();
    let b: Vec<u32> = (0..(page * 2 + 5) as u32)
        .map(|i| (i * 11 + 65) % 128)
        .collect();
    let mut a2 = a.clone();
    a2.extend_from_slice(&[9, 13, 17]);
    let mut a_diff0 = a2.clone();
    a_diff0[0] = (a_diff0[0] + 7) % 64;
    let prompts = [(a, 4usize), (b, 4), (a2, 6), (a_diff0, 6)];
    let expected = greedy_answers(&mut baseline, &prompts);

    let mut batch = BatchMtp::new(&mut target, &mut drafter, 2)
        .unwrap()
        .with_prefill_chunk(page + 3);
    batch.reuse();
    let mut kepts = Vec::new();
    for ((toks, max_tokens), want) in prompts.iter().zip(&expected) {
        let (tx, rx) = std::sync::mpsc::channel();
        batch.submit(
            req(toks, *max_tokens),
            Box::new(move |e| tx.send(e).is_ok()),
        );
        while batch.step().unwrap() {}
        let evs: Vec<_> = rx.try_iter().collect();
        kepts.push(kept_count(&evs));
        assert_eq!(&collect_ids(&evs), want);
    }
    assert_eq!(kepts[0], 0);
    assert_eq!(kepts[1], 0);
    assert_eq!(
        kepts[2],
        page * 2,
        "expected SSD KV restore of 2 full pages after RAM eviction"
    );
    assert_eq!(
        kepts[3], 0,
        "distinct token 0 must not restore companion or target pages"
    );
    drop(batch);
    target.dismiss().unwrap();
    follower.join().unwrap();
    let _ = std::fs::remove_dir_all(&tmp);
}

fn run_tp_preempt(
    (tg, mg, ctx, chunk): (Graph, Graph, usize, usize),
    (paged, settings): (&Recipe, &tessera_lower::Settings),
    seeds: (u64, u64),
    lead_kv: Option<(&tessera_kv::KvConfig, &tessera_kv::KvConfig)>,
    run_lead: impl FnOnce(&mut BatchMtp<'_>),
) {
    let [[s0, s1], [c0, c1]] = loopback_links();
    let (tg_f, mg_f, r_f, s_f) = (tg.clone(), mg.clone(), paged.clone(), settings.clone());
    let follower = std::thread::spawn(move || {
        let (mut te, mut dr) = open_tp_pair(
            (tg_f, mg_f, ctx),
            (&r_f, &s_f),
            seeds,
            Box::new(s1),
            Box::new(c1),
        );
        let mut fb = BatchMtp::new(&mut te, &mut dr, 2)
            .unwrap()
            .with_prefill_chunk(chunk)
            .with_admit_headroom(0);
        fb.reuse();
        fb.follow().unwrap();
    });
    let (mut target, mut drafter) = open_tp_pair(
        (tg, mg, ctx),
        (paged, settings),
        seeds,
        Box::new(s0),
        Box::new(c0),
    );
    if let Some((tk, mk)) = lead_kv {
        target.set_kv_store(tk).unwrap();
        drafter.set_kv_store(mk).unwrap();
    }
    let mut batch = BatchMtp::new(&mut target, &mut drafter, 2)
        .unwrap()
        .with_prefill_chunk(chunk)
        .with_admit_headroom(0);
    batch.reuse();
    run_lead(&mut batch);
    drop(batch);
    target.dismiss().unwrap();
    follower.join().unwrap();
}

#[test]
fn tp_asym_store_preempt() {
    let (paged, page, ctx) = tight_paged(2, 3);
    let mut t_cfg = mla_cfg(true, 16);
    t_cfg.stack.max_seqs = 3;
    t_cfg.stack.max_context = ctx as u64;
    let t_graph = mla::stepper::<mla::Moe>(&t_cfg);
    let m_graph = mtp::stepper::<mla::Moe>(&mtp::config(&t_cfg, true));
    let settings = host_settings();
    let tmp = tessera_testkit::scratch(&format!("{}-mtp-tp-asym", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let mk_cfg = |sub: &str| {
        let dir = tmp.join(sub);
        let spec = format!("ssd:{},size=64M,persist=off,keep=all", dir.display());
        tessera_kv::KvConfig::parse_all(&[spec], None).unwrap()
    };
    let (t_kv, m_kv) = (mk_cfg("target"), mk_cfg("mtp"));

    let t_weights = weights(&t_graph, &mut Noise(233));
    let mut baseline = open_target(&t_graph, &t_weights, ctx, &settings);
    let p0: Vec<u32> = (0..(page - 2) as u32).map(|i| (i * 3 + 1) % 16).collect();
    let p1: Vec<u32> = (0..(page - 2) as u32).map(|i| (i * 5 + 2) % 16).collect();
    let p2: Vec<u32> = (0..(page + 2) as u32).map(|i| (i * 7 + 4) % 16).collect();
    let prompts = [(p0, 10usize), (p1, 10), (p2, 8)];
    let expected = greedy_answers(&mut baseline, &prompts);

    // Follower has no store while lead uses SSD.
    run_tp_preempt(
        (t_graph, m_graph, ctx, page / 2 + 1),
        (&paged, &settings),
        (233, 239),
        Some((&t_kv, &m_kv)),
        |batch| run_and_check(batch, &prompts, &expected, "tp asym preempt"),
    );
    let _ = std::fs::remove_dir_all(&tmp);
}

fn run_dual_preempt(
    d_seqs: u64,
    ctx_pages: usize,
    window: Option<u64>,
    p2_len: usize,
    lens: [usize; 3],
    tag: &str,
) -> (u64, usize) {
    let (paged, page, ctx) = tight_paged(2, ctx_pages);
    let settings = host_settings();
    let p0: Vec<u32> = (0..(page - 2) as u32).map(|i| (i * 3 + 1) % 16).collect();
    let p1: Vec<u32> = (0..(page - 2) as u32).map(|i| (i * 5 + 2) % 16).collect();
    let p2: Vec<u32> = (0..p2_len as u32).map(|i| (i * 7 + 4) % 16).collect();
    let prompts = [(p0, lens[0]), (p1, lens[1]), (p2, lens[2])];
    let mut t_cfg = mla_cfg(false, 16);
    t_cfg.stack.max_seqs = 3;
    t_cfg.stack.max_context = ctx as u64;
    let spec = TargetSpec {
        vocab: t_cfg.stack.vocab,
        hidden: t_cfg.stack.hidden,
        layers: t_cfg.stack.layers,
        tied: false,
    };
    let mut d_cfg = dflash::Config::toy(&spec, 4, 0, d_seqs, ctx as u64);
    d_cfg.sliding_window = window;
    t_cfg.stack.taps = d_cfg
        .tap_layers()
        .into_iter()
        .chain([mtp::tap_layer(&t_cfg)])
        .collect();
    let t_graph = mla::stepper::<mla::Moe>(&t_cfg);
    let d_graph = dflash::stepper::<()>(&d_cfg);
    let m_graph = mtp::stepper::<mla::Moe>(&mtp::config(&t_cfg, false));
    let t_w = weights(&t_graph, &mut Noise(241));
    let d_w = weights(&d_graph, &mut Noise(251));
    let (t_stored, m_stored) = (float_weights(&t_graph, 241), float_weights(&m_graph, 257));
    let mut baseline = open_target(&t_graph, &t_w, ctx, &settings);
    let expected = greedy_answers(&mut baseline, &prompts);

    let mut target = Engine::open(t_graph, ctx, &paged, &settings).unwrap();
    target.load(&t_stored).unwrap();
    let mut dflash_dr = open_drafter(&d_graph, &d_w, ctx, 4, 0, &settings);
    let mut mtp_dr = MtpDrafter::open(m_graph, ctx, &paged, &settings).unwrap();
    mtp_dr.load(&m_stored).unwrap();
    let sel = DualSelector::new(
        SpecLen::adaptive(3, CostModel::dual_dflash()),
        SpecLen::adaptive(2, CostModel::dual_mtp()).with_mtp_seeds(),
    );
    let mut batch = BatchMtp::new_dual(&mut target, &mut dflash_dr, &mut mtp_dr, 2, sel)
        .unwrap()
        .with_prefill_chunk(page / 2 + 1)
        .with_admit_headroom(0);
    batch.reuse();
    run_and_check(&mut batch, &prompts, &expected, tag);
    dflash_dr.tap_stats()
}

#[test]
fn dual_preempt_resume() {
    let (_, page, _) = tight_paged(2, 3);
    for d_seqs in [1u64, 3u64] {
        run_dual_preempt(
            d_seqs,
            3,
            None,
            page + 2,
            [10, 10, 8],
            &format!("dual d_seqs={d_seqs}"),
        );
    }
}

#[test]
fn dual_preempt_sliding_window() {
    let (_, page, _) = tight_paged(2, 4);
    let (tap_rows, max_tap_end) = run_dual_preempt(
        3,
        4,
        Some(6),
        (page * 2 - 2).max(28),
        [8, 8, 6],
        "dual sliding preempt",
    );
    assert!(
        max_tap_end <= 6 + 8 && tap_rows <= 18 + 22,
        "paused-prefill resume must preserve sliding window, got taps={tap_rows} max_tap_end={max_tap_end}"
    );
}

fn visual_fixture() -> (Recipe, usize, usize, Graph, Graph, Vec<u32>, VisualPrompt) {
    let (paged, page, ctx) = tight_paged(2, 3);
    let mut t_cfg = mla_cfg(true, 16);
    t_cfg.stack.max_seqs = 2;
    t_cfg.stack.max_context = ctx as u64;
    t_cfg.multimodal = true;
    let hidden = t_cfg.stack.hidden as usize;
    let t_graph = mla::stepper::<mla::Moe>(&t_cfg);
    let m_graph = mtp::stepper::<mla::Moe>(&mtp::config(&t_cfg, true));
    let p_vis: Vec<u32> = (0..(page - 2) as u32).map(|i| (i * 3 + 1) % 16).collect();
    let emb: Vec<f32> = (0..2 * hidden)
        .map(|i| f32::from(Bf16::from(((i % 13) as f32 - 6.0) * 0.1)))
        .collect();
    let vis = VisualPrompt {
        spans: vec![VisualSpan {
            pos: 2,
            len: 2,
            embed_off: 0,
            grid_h: 1,
            grid_w: 2,
            row_stride: 2,
        }],
        embeddings: emb,
        hidden,
    };
    (paged, page, ctx, t_graph, m_graph, p_vis, vis)
}

#[test]
fn visual_skip_preempt() {
    let (paged, page, ctx, t_graph, m_graph, p_vis, vis) = visual_fixture();
    let p_txt: Vec<u32> = (0..(page - 2) as u32).map(|i| (i * 5 + 2) % 16).collect();
    let t_w = weights(&t_graph, &mut Noise(263));
    let settings = host_settings();
    let mk_vis = || {
        let mut r = req(&p_vis, 8);
        r.visual = Some(vis.clone());
        r
    };

    let mut baseline = open_target(&t_graph, &t_w, ctx, &settings);
    let want_vis = gen_ids(&mut baseline, mk_vis());
    let want_txt = gen_ids(&mut baseline, req(&p_txt, 8));

    run_tp_preempt(
        (t_graph, m_graph, ctx, page / 2 + 1),
        (&paged, &settings),
        (263, 269),
        None,
        |batch| {
            let (tx0, rx0) = std::sync::mpsc::channel();
            let (tx1, rx1) = std::sync::mpsc::channel();
            batch.submit(mk_vis(), Box::new(move |e| tx0.send(e).is_ok()));
            batch.submit(req(&p_txt, 8), Box::new(move |e| tx1.send(e).is_ok()));
            while batch.step().unwrap() {}
            assert_eq!(collect_ids(&rx0.try_iter().collect::<Vec<_>>()), want_vis);
            assert_eq!(collect_ids(&rx1.try_iter().collect::<Vec<_>>()), want_txt);
        },
    );
}

fn count_kv_files(dir: &std::path::Path) -> usize {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return 0;
    };
    let mut n = 0;
    for entry in rd.flatten() {
        let p = entry.path();
        if p.is_dir() {
            n += count_kv_files(&p);
        } else if p.extension().is_some_and(|e| e == "kv") {
            n += 1;
        }
    }
    n
}

#[test]
fn two_visual_preempt() {
    let (paged, page, ctx, t_graph, m_graph, p_vis, vis) = visual_fixture();
    let t_w = weights(&t_graph, &mut Noise(263));
    let settings = host_settings();
    let mk_vis = || {
        let mut r = req(&p_vis, 8);
        r.visual = Some(vis.clone());
        r
    };

    let mut baseline = open_target(&t_graph, &t_w, ctx, &settings);
    let want_vis = gen_ids(&mut baseline, mk_vis());
    let want_txt_same = gen_ids(&mut baseline, req(&p_vis, 8));

    let tmp = tessera_testkit::scratch(&format!("{}-mtp-two-vis", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let mk_cfg = |sub: &str| {
        let dir = tmp.join(sub);
        let spec = format!("ssd:{},size=64M,persist=off,keep=all", dir.display());
        tessera_kv::KvConfig::parse_all(&[spec], None).unwrap()
    };
    let (tk, mk) = (mk_cfg("target"), mk_cfg("mtp"));

    run_tp_preempt(
        (t_graph, m_graph, ctx, page / 2 + 1),
        (&paged, &settings),
        (263, 269),
        Some((&tk, &mk)),
        |batch| {
            let (tx0, rx0) = std::sync::mpsc::channel();
            let (tx1, rx1) = std::sync::mpsc::channel();
            batch.submit(mk_vis(), Box::new(move |e| tx0.send(e).is_ok()));
            batch.submit(mk_vis(), Box::new(move |e| tx1.send(e).is_ok()));
            while batch.step().unwrap() {}
            assert_eq!(collect_ids(&rx0.try_iter().collect::<Vec<_>>()), want_vis);
            assert_eq!(collect_ids(&rx1.try_iter().collect::<Vec<_>>()), want_vis);
            // Neither target nor MTP companion may spill visual-derived pages.
            assert_eq!(count_kv_files(&tmp.join("target")), 0);
            assert_eq!(count_kv_files(&tmp.join("mtp")), 0);
            // A later text prompt with the same prefix stays clean.
            let (tx2, rx2) = std::sync::mpsc::channel();
            batch.submit(req(&p_vis, 8), Box::new(move |e| tx2.send(e).is_ok()));
            while batch.step().unwrap() {}
            assert_eq!(
                collect_ids(&rx2.try_iter().collect::<Vec<_>>()),
                want_txt_same
            );
        },
    );
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn atomic_batch_grow() {
    use tessera_engine_hooks::{Error, Kept, Row};
    let mut kept = Kept::paged(2, 16, 3, 4);
    let (a, _) = kept.admit(&[1; 4], 0).unwrap();
    let (b, _) = kept.admit(&[2; 4], 0).unwrap();
    let row = |slot, position| Row {
        slot,
        position,
        token: 1,
    };
    let mut lanes = vec![Vec::<u32>::new(); 2];
    kept.grow_rows_with(&[row(a, 3), row(b, 3)], |s, p| {
        lanes[s as usize] = p.to_vec();
    })
    .unwrap();
    let err = kept
        .grow_rows_with(&[row(a, 4), row(b, 4)], |s, p| {
            lanes[s as usize] = p.to_vec();
        })
        .unwrap_err();
    assert!(matches!(err, Error::Kept(tessera_kv::Error::NoRoom(_))));
    assert_eq!(kept.pages(a).unwrap(), lanes[a as usize].as_slice());
    kept.finish(b, vec![]);
    kept.grow_rows_with(&[row(a, 4)], |s, p| lanes[s as usize] = p.to_vec())
        .unwrap();
    assert_eq!(kept.pages(a).unwrap().len(), 2);
    assert_eq!(kept.pages(a).unwrap(), lanes[a as usize].as_slice());
}

#[test]
fn headless_shared_preempt_spill() {
    let (paged, page, ctx) = tight_paged(3, 3);
    let mut t_cfg = mla_cfg(true, 128);
    t_cfg.stack.max_seqs = 3;
    t_cfg.stack.max_context = ctx as u64;
    let t_graph = mla::stepper::<mla::Moe>(&t_cfg);
    let m_graph = mtp::headless_stepper::<mla::Moe>(&mtp::config(&t_cfg, true));
    let settings = host_settings();
    let t_w = weights(&t_graph, &mut Noise(271));
    let (t_stored, m_stored) = (float_weights(&t_graph, 271), float_weights(&m_graph, 277));
    let mut baseline = open_target(&t_graph, &t_w, ctx, &settings);

    // Shared sub-page prefixes force COW copies after headless unembed.
    let make = |salt: u32| -> Vec<u32> {
        let mut v = vec![7, 11, 13];
        v.extend((0..(page - 1) as u32).map(|i| (i * salt + 19 + salt) % 120));
        v
    };
    let (p0, p1, p2) = (make(3), make(5), make(7));
    let evict: Vec<u32> = (0..(page * 2 + 2) as u32)
        .map(|i| (i * 11 + 61) % 120)
        .collect();
    let mut p0_ext = p0.clone();
    p0_ext.extend_from_slice(&[23, 29]);
    let conc = [(p0, 8usize), (p1, 8), (p2, 8)];
    let expected = greedy_answers(&mut baseline, &conc);
    let want_ext = gen_ids(&mut baseline, req(&p0_ext, 6));

    let tmp = tessera_testkit::scratch(&format!("{}-headless-preempt", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let mk_cfg = |sub: &str| {
        let dir = tmp.join(sub);
        let spec = format!("ssd:{},size=64M,persist=off,keep=all", dir.display());
        tessera_kv::KvConfig::parse_all(&[spec], None).unwrap()
    };
    let (tk, mk) = (mk_cfg("target"), mk_cfg("mtp"));

    let mut target = Engine::open(t_graph, ctx, &paged, &settings).unwrap();
    target.load(&t_stored).unwrap();
    target.set_kv_store(&tk).unwrap();
    let mut drafter = MtpDrafter::open(m_graph, ctx, &paged, &settings).unwrap();
    drafter.load(&m_stored).unwrap();
    drafter.set_kv_store(&mk).unwrap();

    let mut batch = BatchMtp::new(&mut target, &mut drafter, 2)
        .unwrap()
        .with_prefill_chunk(page / 2 + 1)
        .with_admit_headroom(0);
    batch.reuse();
    run_and_check(&mut batch, &conc, &expected, "headless shared preempt");

    let target_files = count_kv_files(&tmp.join("target"));
    let mtp_files = count_kv_files(&tmp.join("mtp"));
    assert!(
        target_files >= 3,
        "expected target SSD spills for all prompts, got {target_files}"
    );
    assert_eq!(
        target_files, mtp_files,
        "target ({target_files}) and MTP ({mtp_files}) SSD page counts must match"
    );

    // Flush RAM, then restore p0_ext from SSD.
    let (tx_e, rx_e) = std::sync::mpsc::channel();
    batch.submit(req(&evict, 2), Box::new(move |e| tx_e.send(e).is_ok()));
    while batch.step().unwrap() {}
    let _ = rx_e.try_iter().count();

    let (tx_r, rx_r) = std::sync::mpsc::channel();
    batch.submit(req(&p0_ext, 6), Box::new(move |e| tx_r.send(e).is_ok()));
    while batch.step().unwrap() {}
    let evs: Vec<_> = rx_r.try_iter().collect();
    assert!(kept_count(&evs) >= page, "expected SSD restore for p0_ext");
    assert_eq!(collect_ids(&evs), want_ext);
    let _ = std::fs::remove_dir_all(&tmp);
}
