//! DFlash speculative decoding and tapped step tests.

mod common;
mod dflash_batch;

use common::{
    check_sharded_head, collect_ids, dflash2_cfg, dim_max, dspark_cfg, gen_ids, host_settings,
    kept_count, kfly_cfg, loopback_links, open_drafter, open_engine, open_target, open_tp_dflash,
    plan_gathers, req, row, spec_events, step_feeds, target_spec,
};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
use tessera_engine::comm::{Error as CommError, Sockets, Transport};
use tessera_engine::{Engine, Event, Prefix, Reason, Recipe, Request, ThinkLimit};
use tessera_engine_hooks::open_rank;
use tessera_graph::DimName::{Context, Embedding, Picks, Rows, Segments, Seqs, Vocab};
use tessera_graph::{Graph, Parts, PathSeg, Role};
use tessera_interp::{Store, Tensor, run, run_kept, run_ranks};
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Cache, Cluster, Device, Pins, Settings, Wants, Weight};
use tessera_models::decoder::{Config, stepper};
use tessera_models::dflash;
use tessera_models::mla;
use tessera_models::shared::Swiglu;
use tessera_run_device::testing::runs;
use tessera_speculate::{BatchDFlash, CostModel, Drafter, SpecLen, Speculate};
use tessera_testkit::{Noise, weights};
use tessera_trace::Norm;

#[test]
fn tapped_step_matches() {
    let mut dec_cfg = Config::toy(1, 16);
    dec_cfg.stack.taps = vec![1, 2];
    let mut mla_cfg = mla::Config::deepseek_small();
    mla_cfg.stack.vocab = 600;
    mla_cfg.stack.max_seqs = 1;
    mla_cfg.stack.max_context = 16;
    mla_cfg.stack.taps = vec![1, 2];
    let graphs = [
        stepper::<Norm, Swiglu>(&dec_cfg),
        mla::stepper::<mla::Moe>(&mla_cfg),
    ];
    let launches = [
        vec![row(0, 3, 0), row(0, 9, 1), row(0, 4, 2)],
        vec![row(0, 7, 3), row(0, 2, 4)],
        // Overwrites position 4 to verify KV rewind.
        vec![row(0, 5, 4), row(0, 1, 5)],
    ];
    for settings in runs() {
        for g in &graphs {
            let w = weights(g, &mut Noise(7));
            let mut engine = open_target(g, &w, 16, &settings);
            let mut store = Store::default();
            for rows in &launches {
                let want = run_kept(g, &w, &mut store, 0, &step_feeds(rows)).unwrap();
                let want_ids: Vec<u32> = want[0]
                    .indices()
                    .unwrap()
                    .iter()
                    .map(|&i| i as u32)
                    .collect();
                let want_taps = want[2].floats().unwrap();
                let (got_ids, got_taps) = engine.step_taps(rows).unwrap();
                assert_eq!(got_ids, want_ids);
                assert_eq!(got_taps.len(), want_taps.len());
                for (a, b) in got_taps.iter().zip(want_taps) {
                    assert!((a - b).abs() < 1e-3 * b.abs().max(1.0), "{a} vs {b}");
                }
            }
        }
    }
}

#[test]
fn kfly_reads_config() {
    let mut t_cfg = Config::toy(1, 24);
    t_cfg.stack.taps = vec![1, 2];
    let spec = target_spec(
        t_cfg.stack.vocab,
        t_cfg.stack.hidden,
        t_cfg.stack.layers,
        t_cfg.tied,
    );
    let o = tessera_models::keys::Offered::parse("c", r#"{"block_size":4,"hidden_size":16,"intermediate_size":32,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":8,"num_hidden_layers":2,"rms_norm_eps":1e-6,"rope_theta":1e6,"dflash_config":{"draft_block_causal":true,"mask_token_id":0,"target_layer_ids":[0,1]},"kfly_config":{"transfer_rank":16,"message_size":8,"top_k":4}}"#).unwrap();
    let mut k = tessera_models::keys::Keys::new(std::slice::from_ref(&o));
    let kcfg = dflash::Config::read(&mut k, &spec, 1, 24);
    assert_eq!(kcfg.bridge, kfly_cfg(&spec, 24).bridge);
}

fn toy_feeds(tap_w: usize) -> Vec<Tensor> {
    vec![
        Tensor::u32(vec![4], vec![2, 0, 0, 0]),
        Tensor::u32(vec![4], vec![2, 3, 4, 5]),
        Tensor::u32(vec![4], vec![0; 4]),
        Tensor::u32(vec![4], vec![5; 4]),
        Tensor::f32(vec![2, tap_w], vec![0.1; 2 * tap_w]),
        Tensor::u32(vec![6], vec![0, 1, 2, 3, 4, 5]),
        Tensor::u32(vec![6], vec![0; 6]),
    ]
}

fn verify_local_topk(g: &Graph, seed: u64, k: usize, selector: bool) {
    let parts = Parts::even(2);
    let sharded = tessera_models::dflash_shard::shard(g, &parts, &|_, _, _, _| true)
        .unwrap()
        .graph
        .wired(tessera_graph::DType::F32);
    let (vocab, tap_w) = (dim_max(g, Vocab), dim_max(g, Embedding));
    let w = weights(g, &mut Noise(seed));
    let feeds = toy_feeds(tap_w);
    let (want, got) = check_sharded_head(g, &sharded, &w, &feeds);
    for (a, b) in got[1]
        .floats()
        .unwrap()
        .iter()
        .zip(want[1].floats().unwrap())
    {
        assert!((a - b).abs() < 1e-3 * b.abs().max(1.0), "{a} vs {b}");
    }
    let wants = match selector {
        true => Wants::roles(&sharded, 0, &[Role::Candidates, Role::Taps]),
        false => Wants::role(&sharded, 0, Role::Tokens),
    };
    let gathers = plan_gathers(&sharded, &parts, 4, wants);
    assert!(
        gathers.contains(&(2 * 3 * 2 * k)),
        "missing top-k gather: {gathers:?}"
    );
    assert!(
        !gathers.contains(&(3 * vocab)),
        "full logits gather remained: {gathers:?}"
    );
    let logits_gathers = plan_gathers(&sharded, &parts, 4, Wants::role(&sharded, 0, Role::Logits));
    assert!(logits_gathers.contains(&(3 * vocab)));
}

#[test]
fn tp_drafter_matches_one() {
    let mut t_cfg = Config::toy(1, 24);
    t_cfg.tied = false;
    t_cfg.stack.taps = vec![1, 2];
    let spec = target_spec(
        t_cfg.stack.vocab,
        t_cfg.stack.hidden,
        t_cfg.stack.layers,
        false,
    );

    let d1_g = dflash::stepper::<Norm>(&dflash::Config::toy(&spec, 4, 0, 1, 24));
    verify_local_topk(&d1_g, 67, 1, false);

    let d2_g = dflash::stepper::<Norm>(&dflash2_cfg(&spec, 24));
    verify_local_topk(&d2_g, 71, 4, true);

    let d4_g = dflash::stepper::<Norm>(&dspark_cfg(&spec, 24));
    let parts = Parts::even(2);
    let d4_sharded = tessera_models::dflash_shard::shard(&d4_g, &parts, &|_, _, _, _| true)
        .unwrap()
        .graph
        .wired(tessera_graph::DType::F32);
    let d4_vocab = dim_max(&d4_g, Vocab);
    let d4_tap_w = dim_max(&d4_g, Embedding);
    let d4_w = weights(&d4_g, &mut Noise(79));
    let d4_feeds = toy_feeds(d4_tap_w);
    let (d4_want, d4_got) = check_sharded_head(&d4_g, &d4_sharded, &d4_w, &d4_feeds);
    for (a, b) in d4_got[1]
        .floats()
        .unwrap()
        .iter()
        .zip(d4_want[1].floats().unwrap())
    {
        assert!((a - b).abs() < 1e-3 * b.abs().max(1.0), "{a} vs {b}");
    }
    let d4_gathers = plan_gathers(
        &d4_sharded,
        &parts,
        4,
        Wants::roles(&d4_sharded, 0, &[Role::Tokens, Role::Taps]),
    );
    assert_eq!(
        d4_gathers.iter().filter(|&&n| n == 4).count(),
        4,
        "missing per-step top-k gathers: {d4_gathers:?}"
    );
    assert!(
        !d4_gathers.contains(&(4 * d4_vocab))
            && d4_gathers.iter().filter(|&&n| n == d4_vocab).count() <= 1,
        "full logits gather remained: {d4_gathers:?}"
    );
    let d4_logits_gathers = plan_gathers(
        &d4_sharded,
        &parts,
        4,
        Wants::role(&d4_sharded, 0, Role::Logits),
    );
    assert!(
        d4_logits_gathers.iter().filter(|&&n| n == d4_vocab).count() >= 4,
        "missing logits gathers: {d4_logits_gathers:?}"
    );
    let w2 = d4_sharded
        .weights
        .iter()
        .find(|w| PathSeg::dotted(&w.path) == "markov_head.markov_w2")
        .unwrap();
    assert!(w2.ty.placement != tessera_graph::Placement::Replicated);

    let rot_spec = target_spec(32, 256, 2, false);
    let mut rot_cfg = dflash2_cfg(&rot_spec, 24);
    rot_cfg.stack.head_dim = 128;
    rot_cfg.stack.ffn = 256;
    rot_cfg.conv = Some(dflash::ConvConfig {
        taps: 2,
        group_size: 16,
    });
    let rot_g = dflash::stepper_rotated::<Norm>(&rot_cfg);
    let sharded = tessera_models::dflash_shard::shard(&rot_g, &Parts::even(2), &|_, _, _, _| true)
        .unwrap()
        .graph;
    for name in [
        "fc.w",
        "fc.svh",
        "layers.0.o.w",
        "layers.0.o.suh",
        "layers.0.mlp.down.w",
        "layers.0.mlp.down.suh",
        "head",
    ] {
        let w = sharded
            .weights
            .iter()
            .find(|w| PathSeg::dotted(&w.path) == name)
            .unwrap_or_else(|| panic!("missing {name}"));
        assert_ne!(
            w.ty.placement,
            tessera_graph::Placement::Replicated,
            "{name}"
        );
    }
    verify_local_topk(&rot_g, 79, 4, true);
}

#[test]
fn rotated_hadamard_guard() {
    let rot_spec = target_spec(32, 256, 2, false);
    let mut rot_cfg = dflash2_cfg(&rot_spec, 24);
    rot_cfg.stack.head_dim = 128;
    rot_cfg.stack.ffn = 256;
    rot_cfg.conv = Some(dflash::ConvConfig {
        taps: 2,
        group_size: 16,
    });
    let rot_g = dflash::stepper_rotated::<Norm>(&rot_cfg);
    // TP=4 cuts 128-wide Hadamard blocks, leaving weights replicated.
    let sharded =
        tessera_models::dflash_shard::shard(&rot_g, &Parts::even(4), &|_, _, _, count| {
            count.is_multiple_of(16)
        })
        .unwrap()
        .graph
        .wired(tessera_graph::DType::F32);
    for name in [
        "fc.w",
        "fc.svh",
        "layers.0.o.w",
        "layers.0.o.suh",
        "layers.0.mlp.gate.w",
        "layers.0.mlp.gate.svh",
        "layers.0.mlp.up.w",
        "layers.0.mlp.up.svh",
        "layers.0.mlp.down.w",
        "layers.0.mlp.down.suh",
    ] {
        let w = sharded
            .weights
            .iter()
            .find(|w| PathSeg::dotted(&w.path) == name)
            .unwrap_or_else(|| panic!("missing {name}"));
        assert_eq!(
            w.ty.placement,
            tessera_graph::Placement::Replicated,
            "{name} cut Hadamard block"
        );
    }
    let tap_w = dim_max(&rot_g, Embedding);
    let w = weights(&rot_g, &mut Noise(83));
    let feeds = toy_feeds(tap_w);
    let want = run(&rot_g, &w, 0, &feeds).unwrap();
    let got = run_ranks(&sharded, &w, 0, &feeds, 4).unwrap();
    assert_eq!(got[0].indices().unwrap(), want[0].indices().unwrap());
    for (a, b) in got[1]
        .floats()
        .unwrap()
        .iter()
        .zip(want[1].floats().unwrap())
    {
        assert!((a - b).abs() < 1e-3 * b.abs().max(1.0), "{a} vs {b}");
    }
}

struct Counting(Sockets, Arc<AtomicUsize>);

impl Transport for Counting {
    fn rank(&self) -> u32 {
        self.0.rank()
    }

    fn ranks(&self) -> u32 {
        self.0.ranks()
    }

    fn exchange(&mut self, mine: &[u8]) -> Result<Vec<Vec<u8>>, CommError> {
        self.1.fetch_add(1, Ordering::Relaxed);
        self.0.exchange(mine)
    }
}

#[test]
fn tp_early_stop() {
    let mut t_cfg = Config::toy(1, 24);
    t_cfg.tied = false;
    t_cfg.stack.taps = vec![1, 2];
    let t_graph = stepper::<Norm, Swiglu>(&t_cfg);
    let spec = target_spec(
        t_cfg.stack.vocab,
        t_cfg.stack.hidden,
        t_cfg.stack.layers,
        false,
    );
    let d_graph = dflash::stepper::<Norm>(&dflash::Config::toy(&spec, 4, 0, 1, 24));
    let settings = host_settings();
    let [[s0, s1], [c0, c1]] = loopback_links();
    let exchanges = Arc::new(AtomicUsize::new(0));
    let (tg_f, dg_f, s_f) = (t_graph.clone(), d_graph.clone(), settings.clone());
    let follower = std::thread::spawn(move || {
        let (mut te, mut dr) = open_tp_dflash(
            (&tg_f, 61),
            (&dg_f, 67),
            24,
            false,
            &s_f,
            (Box::new(s1), c1),
        );
        Speculate::new(&mut te, &mut dr).unwrap().follow().unwrap();
    });
    let (mut target, mut drafter) = open_tp_dflash(
        (&t_graph, 61),
        (&d_graph, 67),
        24,
        false,
        &settings,
        (Box::new(s0), Counting(c0, exchanges.clone())),
    );
    let mut spec = Speculate::new(&mut target, &mut drafter).unwrap();
    // Normal multi-step request uses only request-start and end sync.
    let (full, stats) = spec_events(|e| spec.generate(req(&[2, 6, 1], 7), e));
    assert!(stats.steps >= 2);
    assert_eq!(exchanges.load(Ordering::Relaxed), 2);
    // Early emit stop avoids hangs and allows later requests.
    let mut cut = Vec::new();
    let cut_stats = spec
        .generate(req(&[2, 6, 1], 7), &mut |e| {
            cut.push(e);
            collect_ids(&cut).len() < 2
        })
        .unwrap();
    assert_eq!(cut_stats.emitted, 2);
    assert_eq!(collect_ids(&cut), collect_ids(&full)[..2]);
    assert_eq!(cut.last(), Some(&Event::Done(Reason::Stop)));
    let (after, _) = spec_events(|e| spec.generate(req(&[4, 1, 5], 5), e));
    assert_eq!(collect_ids(&after).len(), 5);
    target.dismiss().unwrap();
    follower.join().unwrap();
}

#[test]
fn dflash_tp3_ragged() {
    let spec = target_spec(64, 32, 2, false);
    for mut cfg in [dflash2_cfg(&spec, 24), kfly_cfg(&spec, 24)] {
        cfg.stack.heads = 8;
        cfg.kv_heads = 4;
        cfg.stack.head_dim = 4;
        cfg.stack.ffn = 64;
        let g = dflash::stepper::<Norm>(&cfg);
        let sh =
            tessera_models::dflash_shard::shard(&g, &Parts::even(3), &|_, _, _, _| true).unwrap();
        assert!(sh.whole.is_empty(), "{:?}", sh.whole);
        let sharded = sh.graph.wired(tessera_graph::DType::F32);
        let tap_w = dim_max(&g, Embedding);
        let w = weights(&g, &mut Noise(91));
        let feeds = toy_feeds(tap_w);
        let want = run(&g, &w, 0, &feeds).unwrap();
        let got = run_ranks(&sharded, &w, 0, &feeds, 3).unwrap();
        assert_eq!(got[0].indices().unwrap(), want[0].indices().unwrap());
        for (a, b) in got[1]
            .floats()
            .unwrap()
            .iter()
            .zip(want[1].floats().unwrap())
        {
            assert!((a - b).abs() < 1e-4, "dflash tp3 {a} vs {b}");
        }
    }
}

#[test]
fn bf16_store_tp2() {
    let spec = target_spec(1024, 16, 2, false);
    let g = dflash::stepper::<Norm>(&dflash::Config::toy(&spec, 4, 0, 1, 24));
    let sh = tessera_models::dflash_shard::shard(&g, &Parts::even(2), &|_, _, _, _| true)
        .unwrap()
        .graph
        .wired(tessera_graph::DType::F32);
    let tap_w = dim_max(&g, Embedding);
    let mk_w = |g: &Graph, pos: usize, neg: usize| {
        let mut w = weights(g, &mut Noise(83));
        let at = g
            .weights
            .iter()
            .position(|wt| matches!(wt.path.last(), Some(PathSeg::Field(f)) if f == "head"))
            .unwrap();
        let cols = w[at].shape[1];
        let mut d = vec![0.0f32; w[at].shape[0] * cols];
        d[pos * cols..(pos + 1) * cols].fill(100.0);
        d[neg * cols..(neg + 1) * cols].fill(-100.0);
        w[at] = Tensor::f32(w[at].shape.clone(), d);
        w
    };
    for (pos, neg) in [(333usize, 335usize), (777, 779)] {
        let want = run_ranks(&sh, &mk_w(&g, pos, neg), 0, &toy_feeds(tap_w), 2).unwrap()[0]
            .indices()
            .unwrap()
            .to_vec();
        let run_one = move |g: Graph, sh: Graph, rank: u32, sums: Sockets| {
            let s = host_settings();
            let dev = Device::guess(&s)
                .pinned(Pins::default().activations(BF16_FORM))
                .zoned(Cluster::two("a", "b"))
                .ranked(vec![0, 1])
                .uneven(Parts::even(2).0)
                .as_rank(rank);
            let dims = [
                (Seqs, 1),
                (Rows, 2),
                (Context, 6),
                (Segments, 1),
                (Picks, 1),
            ];
            let plan = Cache::default()
                .wanting(&sh, 0, Wants::role(&sh, 0, Role::Tokens), &dims, &[], &dev)
                .unwrap()
                .0
                .clone();
            let mut r = open_rank(plan, &s, sums, None).unwrap();
            for (i, t) in mk_w(&g, pos, neg).iter().enumerate() {
                r.load_weight(i as u32, &Weight::Floats(t.clone())).unwrap();
            }
            let f = toy_feeds(tap_w);
            let v: Vec<_> = f.iter().map(Tensor::view).collect();
            r.run(&v).unwrap()[0].indices().unwrap().to_vec()
        };
        let [[s0, s1], _] = loopback_links();
        let (g1, sh1) = (g.clone(), sh.clone());
        let h1 = std::thread::spawn(move || run_one(g1, sh1, 1, s1));
        let got0 = run_one(g.clone(), sh.clone(), 0, s0);
        assert_eq!(got0, h1.join().unwrap());
        assert_eq!(got0, want);
        assert!(got0.iter().all(|&id| id == pos || id == neg));
    }
}

fn fast_skip_policy(max_k: usize, allow_zero: bool) -> SpecLen {
    // Synthetic fast-GPU profile where low acceptance favors k=0 skipping.
    let cost = CostModel {
        base_ms: 4.5,
        per_row_ms: 0.35,
        draft_round_ms: 1.85,
        draft_each_ms: 0.0,
    };
    let sl = SpecLen::adaptive(max_k, cost).with_pow2_levels();
    if allow_zero { sl.with_allow_zero() } else { sl }
}

#[test]
fn dflash_skip_resume() {
    let settings = host_settings();
    let mut t_cfg = Config::toy(1, 48);
    t_cfg.stack.taps = vec![1, 2];
    let t_graph = stepper::<Norm, Swiglu>(&t_cfg);
    let t_weights = weights(&t_graph, &mut Noise(101));
    let spec = target_spec(
        t_cfg.stack.vocab,
        t_cfg.stack.hidden,
        t_cfg.stack.layers,
        t_cfg.tied,
    );
    let mut win_cfg = dflash2_cfg(&spec, 48);
    win_cfg.sliding_window = Some(8);
    let long_prompt = [3u32, 9, 4, 11, 2, 7, 1, 5, 6, 8, 10, 3];
    let plain_cfg = dflash::Config::toy(&spec, 4, 0, 1, 48);
    let plain_g = dflash::stepper::<Norm>(&plain_cfg);
    let plain_w = weights(&plain_g, &mut Noise(103));
    let win_g = dflash::stepper::<Norm>(&win_cfg);
    let win_w = weights(&win_g, &mut Noise(107));
    for (dg, dw, prompt, exact_rows) in [
        (&plain_g, &plain_w, &[3u32, 9, 4, 11][..], true),
        (&win_g, &win_w, &long_prompt[..], false),
    ] {
        let mut base = open_target(&t_graph, &t_weights, 48, &settings);
        let want = gen_ids(&mut base, req(prompt, 24));
        let mut target = open_target(&t_graph, &t_weights, 48, &settings);
        let mut dr = open_drafter(dg, dw, 48, 4, 0, &settings);
        let (got, _) = spec_events(|e| {
            Speculate::new(&mut target, &mut dr)
                .unwrap()
                .with_spec_len(fast_skip_policy(3, true))
                .generate(req(prompt, 24), e)
        });
        assert_eq!(collect_ids(&got), want);
        assert!((2..=11).contains(&dr.launches()), "{}", dr.launches());
        if exact_rows {
            let (tap_rows, max_end) = dr.tap_stats();
            assert_eq!(tap_rows, max_end as u64);
            assert!(max_end > prompt.len() + 4);
        }
    }
    // Guided forced span exercises remaining == 0 immediate tap flush.
    let guided = || {
        let mut r = req(&[3u32, 9, 4, 11], 20);
        r.guide = Some(Box::new(Prefix(vec![1; 10])));
        r
    };
    let mut base = open_target(&t_graph, &t_weights, 48, &settings);
    let want_g = gen_ids(&mut base, guided());
    let mut target = open_target(&t_graph, &t_weights, 48, &settings);
    let mut dr = open_drafter(&plain_g, &plain_w, 48, 4, 0, &settings);
    let (got_g, _) = spec_events(|e| {
        Speculate::new(&mut target, &mut dr)
            .unwrap()
            .with_spec_len(fast_skip_policy(3, true))
            .generate(guided(), e)
    });
    assert_eq!(collect_ids(&got_g), want_g);
}

#[test]
fn batch_dflash_skip_tp() {
    let settings = host_settings();
    let mut cfg = Config::toy(2, 48);
    cfg.tied = false;
    cfg.stack.taps = vec![1, 2];
    let spec2 = target_spec(cfg.stack.vocab, cfg.stack.hidden, cfg.stack.layers, false);
    let t_graph = stepper::<Norm, Swiglu>(&cfg);
    let d_graph = dflash::stepper::<Norm>(&dflash::Config::toy(&spec2, 4, 0, 2, 48));
    let (t_w, d_w) = (
        weights(&t_graph, &mut Noise(109)),
        weights(&d_graph, &mut Noise(113)),
    );
    let prompts: [(&[u32], usize); 2] = [(&[2, 6, 1, 4], 20), (&[7, 3, 5], 20)];
    let mut base = open_target(&t_graph, &t_w, 48, &settings);
    let wants: Vec<Vec<u32>> = prompts
        .iter()
        .map(|&(p, m)| gen_ids(&mut base, req(p, m)))
        .collect();
    let run_checked = |batch: &mut BatchDFlash<'_>, ps: &[(&[u32], usize)], ws: &[Vec<u32>]| {
        let rxs: Vec<_> = ps
            .iter()
            .map(|&(p, m)| {
                let (tx, rx) = std::sync::mpsc::channel();
                batch.submit(req(p, m), Box::new(move |e| tx.send(e).is_ok()));
                rx
            })
            .collect();
        while batch.step().unwrap() {}
        for (rx, want) in rxs.into_iter().zip(ws) {
            assert_eq!(&collect_ids(&rx.try_iter().collect::<Vec<_>>()), want);
        }
    };
    let mut base_c2 = 0u64;
    for (count, d_ctx) in [(1usize, 48usize), (2, 48), (1, 16)] {
        let d_g = dflash::stepper::<Norm>(&dflash::Config::toy(&spec2, 4, 0, 2, d_ctx as u64));
        let d_w_cur = if d_ctx == 48 {
            d_w.clone()
        } else {
            weights(&d_g, &mut Noise(113))
        };
        let run_one = |allow_zero: bool| {
            let mut te = open_target(&t_graph, &t_w, 48, &settings);
            let mut dr = open_drafter(&d_g, &d_w_cur, d_ctx, 4, 0, &settings);
            let mut batch = BatchDFlash::new(&mut te, &mut dr)
                .unwrap()
                .with_spec_len(fast_skip_policy(3, allow_zero))
                .with_prefill_chunk(3);
            run_checked(&mut batch, &prompts[..count], &wants[..count]);
            dr.launches()
        };
        let (skip_n, base_n) = (run_one(true), run_one(false));
        if count == 2 {
            base_c2 = base_n;
        }
        let margin = if count == 1 { 4 } else { 2 };
        assert!(
            skip_n + margin <= base_n,
            "C={count} ctx={d_ctx}: {skip_n} vs {base_n}"
        );
    }
    // Exercises BatchDFlash and Speculate under 2-rank TP with k=0 skip.
    let tp_run = |batched: bool| {
        let [[s0, s1], [c0, c1]] = loopback_links();
        let (tg_f, dg_f, s_f) = (t_graph.clone(), d_graph.clone(), settings.clone());
        let h = std::thread::spawn(move || {
            let (mut te, mut dr) = open_tp_dflash(
                (&tg_f, 109),
                (&dg_f, 113),
                48,
                false,
                &s_f,
                (Box::new(s1), c1),
            );
            if batched {
                BatchDFlash::new(&mut te, &mut dr)
                    .unwrap()
                    .with_spec_len(fast_skip_policy(3, true))
                    .follow()
                    .unwrap();
            } else {
                Speculate::new(&mut te, &mut dr).unwrap().follow().unwrap();
            }
        });
        let (mut te, mut dr) = open_tp_dflash(
            (&t_graph, 109),
            (&d_graph, 113),
            48,
            false,
            &settings,
            (Box::new(s0), c0),
        );
        if batched {
            let mut batch = BatchDFlash::new(&mut te, &mut dr)
                .unwrap()
                .with_spec_len(fast_skip_policy(3, true));
            run_checked(&mut batch, &prompts, &wants);
            assert!(
                dr.launches() + 2 <= base_c2,
                "TP BatchDFlash: {} vs {base_c2}",
                dr.launches()
            );
        } else {
            let mut spec = Speculate::new(&mut te, &mut dr)
                .unwrap()
                .with_spec_len(fast_skip_policy(3, true));
            for ((p, m), want) in prompts.iter().zip(&wants) {
                let (got, _) = spec_events(|e| spec.generate(req(p, *m), e));
                assert_eq!(&collect_ids(&got), want);
            }
        }
        te.dismiss().unwrap();
        h.join().unwrap();
    };
    tp_run(true);
    tp_run(false);
}
