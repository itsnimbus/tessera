//! End-to-end CPU greedy parity test for Hy4-flash + built-in DFly2.

mod common;

use common::{host_settings, loopback_links, two_place};
use tessera_engine::{Engine, Event, Graph, Recipe, Request, Settings, Weight};
use tessera_interp::Tensor;
use tessera_models::hy4::{self, PlainLatent, dfly};
use tessera_speculate::{DflyDrafter, DflySpeculate, SpecLen};

fn synth_weights(g: &Graph, mut s: u64) -> Vec<Weight> {
    g.weights
        .iter()
        .map(|w| {
            let shape: Vec<usize> =
                w.ty.shape
                    .0
                    .iter()
                    .map(|d| d.value(&g.dims, &|_| None).unwrap() as usize)
                    .collect();
            let data = (0..shape.iter().product::<usize>())
                .map(|_| {
                    s = s
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    (((s >> 40) as f32 / (1u32 << 24) as f32) - 0.5) * 0.2
                })
                .collect();
            Weight::Floats(Tensor::f32(shape, data))
        })
        .collect()
}

fn dfly_pair(mut cfg: hy4::Config, max_context: u64) -> (Graph, Graph, Graph, dfly::DflyConfig) {
    cfg.stack.max_seqs = 1;
    cfg.stack.max_context = max_context;
    let dcfg = dfly::DflyConfig {
        layers: 1,
        vocab: cfg.stack.vocab,
        hidden: cfg.stack.hidden,
        heads: cfg.stack.heads,
        q_lora: cfg.q_latent,
        kv_lora: cfg.latent,
        nope: cfg.nope,
        rope: cfg.rope,
        v_head: cfg.stack.head_dim,
        intermediate: 48,
        hc_intermediate: cfg.stack.hidden,
        rope_theta: cfg.rope_theta_dsa,
        eps: cfg.eps,
        mask_token: (cfg.stack.vocab - 1) as u32,
        target_kv_layers: vec![1],
        draft_k: 3,
        slots: 1,
        max_context,
    };
    let mut plain_cfg = cfg.clone();
    plain_cfg.stack.taps.clear();
    let plain_g = hy4::stepper::<PlainLatent>(&plain_cfg);
    cfg.stack.taps = dcfg.target_taps(cfg.stack.layers);
    let tapped_g = hy4::stepper::<PlainLatent>(&cfg);
    let dfly_g = dfly::stepper(&dcfg);
    (plain_g, tapped_g, dfly_g, dcfg)
}

fn small_dfly_pair() -> (Graph, Graph, Graph, dfly::DflyConfig) {
    dfly_pair(hy4::Config::hy4_small(), 32)
}

fn load_drafter(drafter: &mut DflyDrafter, weights: &[Weight]) {
    for (at, w) in weights.iter().enumerate() {
        drafter.load_weight(at as u32, w).unwrap();
    }
}

fn sample_req(max_tokens: usize) -> Request {
    Request {
        tokens: vec![1, 3, 5, 7, 9, 11],
        max_tokens,
        ..Request::default()
    }
}

fn collect_base(
    plain_g: Graph,
    target_w: &[Weight],
    settings: &Settings,
    max_tokens: usize,
) -> Vec<u32> {
    let mut base = Engine::open(plain_g, 32, &Recipe::default(), settings).unwrap();
    base.load(target_w).unwrap();
    let mut out = Vec::new();
    base.generate(sample_req(max_tokens), &mut |ev| {
        if let Event::Token(t) = ev {
            out.push(t);
        }
    })
    .unwrap();
    out
}

fn collect_spec(spec: &mut DflySpeculate<'_>, max_tokens: usize) -> Vec<u32> {
    let mut out = Vec::new();
    spec.generate(sample_req(max_tokens), &mut |ev| {
        if let Event::Token(t) = ev {
            out.push(t);
        }
        true
    })
    .unwrap();
    spec.settle().unwrap();
    out
}

#[test]
fn dfly_matches_target() {
    let (plain_g, tapped_g, dfly_g, dcfg) = small_dfly_pair();
    let target_w = synth_weights(&plain_g, 7);
    let dfly_w = synth_weights(&dfly_g, 19);
    let (settings, recipe) = (Settings::default(), Recipe::default());
    let ref_toks = collect_base(plain_g, &target_w, &settings, 10);
    let mut target = Engine::open(tapped_g, 32, &recipe, &settings).unwrap();
    target.load(&target_w).unwrap();
    let mut drafter = DflyDrafter::open(dfly_g, 32, dcfg.mask_token, &recipe, &settings).unwrap();
    assert_eq!(drafter.weight_count() as usize, dfly_w.len());
    assert!(drafter.share(0).is_none());
    load_drafter(&mut drafter, &dfly_w);
    let mut spec = DflySpeculate::new(&mut target, &mut drafter)
        .unwrap()
        .with_spec_len(SpecLen::fixed(dcfg.draft_k as usize))
        .with_prefill_chunk(4);
    assert_eq!(collect_spec(&mut spec, 10), ref_toks);
}

#[test]
fn dfly_tp_matches_target() {
    let (plain_g, tapped_g, dfly_g, dcfg) = small_dfly_pair();
    let target_w = synth_weights(&plain_g, 7);
    let dfly_w = synth_weights(&dfly_g, 19);
    let (settings, recipe) = (host_settings(), Recipe::default());
    let ref_toks = collect_base(plain_g, &target_w, &settings, 6);
    let [[ts0, ts1], [tc0, tc1]] = loopback_links();
    let [[ds0, ds1], _] = loopback_links();
    let (tg_f, dg_f, s_f, r_f, mask) = (
        tapped_g.clone(),
        dfly_g.clone(),
        settings.clone(),
        recipe.clone(),
        dcfg.mask_token,
    );
    let follower = std::thread::spawn(move || {
        let mut te = Engine::open_ranked(
            tg_f.clone(),
            32,
            (&r_f, &s_f),
            two_place(false),
            ts1,
            Box::new(tc1),
        )
        .unwrap();
        te.load(&synth_weights(&tg_f, 7)).unwrap();
        let mut dr =
            DflyDrafter::open_ranked(dg_f.clone(), 32, mask, (&r_f, &s_f), two_place(false), ds1)
                .unwrap();
        load_drafter(&mut dr, &synth_weights(&dg_f, 19));
        DflySpeculate::new(&mut te, &mut dr)
            .unwrap()
            .follow()
            .unwrap();
    });
    let mut target = Engine::open_ranked(
        tapped_g,
        32,
        (&recipe, &settings),
        two_place(false),
        ts0,
        Box::new(tc0),
    )
    .unwrap();
    target.load(&target_w).unwrap();
    let mut drafter = DflyDrafter::open_ranked(
        dfly_g,
        32,
        dcfg.mask_token,
        (&recipe, &settings),
        two_place(false),
        ds0,
    )
    .unwrap();
    assert!((0..drafter.weight_count()).any(|at| drafter.share(at).is_some()));
    load_drafter(&mut drafter, &dfly_w);
    let spec_toks = {
        let mut spec = DflySpeculate::new(&mut target, &mut drafter).unwrap();
        collect_spec(&mut spec, 6)
    };
    target.dismiss().unwrap();
    follower.join().unwrap();
    assert_eq!(spec_toks, ref_toks);
}

fn check_dfly_ring_parity(cfg: hy4::Config, steps: usize) {
    let (plain_g, tapped_g, dfly_g, dcfg) = dfly_pair(cfg, 4096);
    let target_w = synth_weights(&plain_g, 11);
    let dfly_w = synth_weights(&dfly_g, 29);
    let (settings, recipe) = (Settings::default(), Recipe::default());
    let mut base = Engine::open(plain_g, 4096, &recipe, &settings).unwrap();
    base.load(&target_w).unwrap();
    assert!(
        base.stateful(),
        "hy4_small at ctx=4096 must use a sliding ring"
    );
    let mut ref_toks = Vec::new();
    base.generate(sample_req(steps), &mut |ev| {
        if let Event::Token(t) = ev {
            ref_toks.push(t);
        }
    })
    .unwrap();
    let mut target = Engine::open(tapped_g, 4096, &recipe, &settings).unwrap();
    target.load(&target_w).unwrap();
    assert!(target.stateful());
    let mut drafter = DflyDrafter::open(dfly_g, 4096, dcfg.mask_token, &recipe, &settings).unwrap();
    load_drafter(&mut drafter, &dfly_w);
    let mut spec = DflySpeculate::new(&mut target, &mut drafter)
        .unwrap()
        .with_spec_len(SpecLen::fixed(dcfg.draft_k as usize))
        .with_prefill_chunk(4);
    assert_eq!(collect_spec(&mut spec, steps), ref_toks);
}

#[test]
fn dfly_sliding_ring_parity() {
    check_dfly_ring_parity(hy4::Config::hy4_small(), 12);
}

#[test]
fn dfly_sparse_ring_parity() {
    check_dfly_ring_parity(hy4::Config::hy4_small_sparse(), 20);
}
