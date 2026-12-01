#![allow(dead_code)]
//! Helpers for speculative decoding tests.

use tessera_engine::comm::Transport;
pub use tessera_engine::testing::*;
use tessera_engine::{Engine, Error, Event, Reason, Recipe, Request};
use tessera_graph::DimName::{Context, Picks, Rows, Segments, Seqs};
use tessera_graph::{DimName, Graph, Parts, PathSeg};
use tessera_interp::{Tensor, run, run_ranks};
use tessera_lower::{Cache, Cluster, Device, Settings, Wants, Weight};
use tessera_models::{mla, mtp};
use tessera_speculate::{Drafter, MtpDrafter, SpecStats};

pub fn kept_count(events: &[Event]) -> usize {
    events
        .iter()
        .find_map(|e| match *e {
            Event::Kept(n) => Some(n),
            _ => None,
        })
        .unwrap_or(0)
}

pub fn spec_events(
    run: impl FnOnce(&mut dyn FnMut(Event) -> bool) -> Result<SpecStats, Error>,
) -> (Vec<Event>, SpecStats) {
    let mut out = Vec::new();
    let stats = run(&mut |e| {
        out.push(e);
        true
    })
    .unwrap();
    (out, stats)
}

pub fn zero_weight(g: &Graph, w: &mut [Tensor], field: &str) {
    let at = g
        .weights
        .iter()
        .position(|wt| matches!(wt.path.last(), Some(PathSeg::Field(f)) if f == field))
        .unwrap();
    w[at] = Tensor::f32(w[at].shape.clone(), vec![0.0; w[at].len()]);
}

pub fn open_drafter(
    g: &Graph,
    w: &[Tensor],
    ctx: usize,
    block: usize,
    mask: u32,
    s: &Settings,
) -> Drafter {
    let mut drafter = Drafter::open(g.clone(), ctx, block, mask, &Recipe::default(), s).unwrap();
    let stored: Vec<Weight> = w.iter().cloned().map(Weight::Floats).collect();
    drafter.load(&stored).unwrap();
    drafter
}

pub fn open_mtp(g: &Graph, w: &[Tensor], ctx: usize, s: &Settings) -> MtpDrafter {
    let mut drafter = MtpDrafter::open(g.clone(), ctx, &Recipe::default(), s).unwrap();
    let stored: Vec<Weight> = w.iter().cloned().map(Weight::Floats).collect();
    drafter.load(&stored).unwrap();
    drafter
}

pub fn dim_max(g: &Graph, name: DimName) -> usize {
    g.dims.iter().find(|d| d.name == name).unwrap().size.max() as usize
}

/// Verifies sharded head argmax and tied-head tie-breaking match `g`.
pub fn check_sharded_head(
    g: &Graph,
    sharded: &Graph,
    w: &[Tensor],
    feeds: &[Tensor],
) -> (Vec<Tensor>, Vec<Tensor>) {
    let want = run(g, w, 0, feeds).unwrap();
    let got = run_ranks(sharded, w, 0, feeds, 2).unwrap();
    assert_eq!(got[0].indices().unwrap(), want[0].indices().unwrap());
    let mut tied = w.to_vec();
    zero_weight(g, &mut tied, "head");
    let want_tie = run(g, &tied, 0, feeds).unwrap();
    let got_tie = run_ranks(sharded, &tied, 0, feeds, 2).unwrap();
    assert_eq!(
        got_tie[0].indices().unwrap(),
        want_tie[0].indices().unwrap()
    );
    (want, got)
}

fn open_ranked_dflash(
    g: &Graph,
    seed: u64,
    ctx: usize,
    causal: bool,
    settings: &Settings,
    sums: Box<dyn Transport>,
) -> Drafter {
    let mut dr = Drafter::open_ranked(
        g.clone(),
        ctx,
        4,
        0,
        (&Recipe::default(), settings),
        two_place(false),
        sums,
        None,
    )
    .unwrap();
    dr.set_causal(causal);
    dr.load(&float_weights(g, seed)).unwrap();
    dr
}

fn open_ranked_mtp(
    g: &Graph,
    seed: u64,
    ctx: usize,
    moe_tp: bool,
    settings: &Settings,
    sums: Box<dyn Transport>,
) -> MtpDrafter {
    let mut dr = MtpDrafter::open_ranked(
        g.clone(),
        ctx,
        (&Recipe::default(), settings),
        two_place(moe_tp),
        sums,
    )
    .unwrap();
    dr.load(&float_weights(g, seed)).unwrap();
    dr
}

pub fn open_tp_dflash<C: Transport + 'static>(
    (t_graph, t_seed): (&Graph, u64),
    (d_graph, d_seed): (&Graph, u64),
    ctx: usize,
    causal: bool,
    settings: &Settings,
    (sums, control): (Box<dyn Transport>, C),
) -> (Engine, Drafter) {
    let [ts, ds] = Drafter::share_transport(sums);
    let te = open_ranked_target(
        t_graph.clone(),
        ctx,
        settings,
        two_place(false),
        (ts, control),
        &float_weights(t_graph, t_seed),
    );
    let dr = open_ranked_dflash(d_graph, d_seed, ctx, causal, settings, ds);
    (te, dr)
}

pub fn open_tp_mtp<C: Transport + 'static>(
    (t_graph, t_seed): (&Graph, u64),
    (m_graph, m_seed): (&Graph, u64),
    ctx: usize,
    moe_tp: bool,
    settings: &Settings,
    (sums, control): (Box<dyn Transport>, C),
) -> (Engine, MtpDrafter) {
    let [ts, ms] = Drafter::share_transport(sums);
    let te = open_ranked_target(
        t_graph.clone(),
        ctx,
        settings,
        two_place(moe_tp),
        (ts, control),
        &float_weights(t_graph, t_seed),
    );
    let dr = open_ranked_mtp(m_graph, m_seed, ctx, moe_tp, settings, ms);
    (te, dr)
}

pub fn open_tp_dual<C: Transport + 'static>(
    (t_graph, d_graph, m_graph): (&Graph, &Graph, &Graph),
    (t_seed, d_seed, m_seed): (u64, u64, u64),
    ctx: usize,
    settings: &Settings,
    (sums, control): (Box<dyn Transport>, C),
) -> (Engine, Drafter, MtpDrafter) {
    let [ts, ds, ms] = Drafter::share_transports(sums);
    let te = open_ranked_target(
        t_graph.clone(),
        ctx,
        settings,
        two_place(false),
        (ts, control),
        &float_weights(t_graph, t_seed),
    );
    let dr = open_ranked_dflash(d_graph, d_seed, ctx, false, settings, ds);
    let mtp = open_ranked_mtp(m_graph, m_seed, ctx, false, settings, ms);
    (te, dr, mtp)
}

/// Returns `all_gather` output lengths for a 2-rank sharded plan.
pub fn plan_gathers(g: &Graph, parts: &Parts, rows: u64, wants: Wants) -> Vec<usize> {
    let dev = Device::guess(&host_settings())
        .zoned(Cluster::two("a", "b"))
        .ranked(vec![0, 1])
        .uneven(parts.0.clone())
        .as_rank(0);
    let mut cache = Cache::default();
    let mut dims = vec![(Seqs, 1), (Rows, rows), (Context, rows), (Segments, 1)];
    if g.dims.iter().any(|d| d.name == Picks) {
        dims.push((Picks, 1));
    }
    let (plan, _) = cache
        .wanting(g, 0, wants, &dims, &[Context, Segments], &dev)
        .unwrap();
    plan.steps
        .iter()
        .filter(|s| s.kernel.name() == "all_gather")
        .map(|s| s.write.len)
        .collect()
}

/// Checks length, stop-token, and context-tail agreement against `baseline`.
pub fn check_spec(
    baseline: &mut Engine,
    mut run: impl FnMut(Request) -> (Vec<Event>, SpecStats),
    prompt: &[u32],
    [max_tokens, stop_at, overlong]: [usize; 3],
) -> SpecStats {
    let want = gen_ids(baseline, req(prompt, max_tokens));
    let (got, stats) = run(req(prompt, max_tokens));
    assert_eq!(collect_ids(&got), want);
    assert_eq!(got.last(), Some(&Event::Done(Reason::Length)));
    assert!(stats.steps > 0);
    let stop_req = || Request {
        stop: vec![want[stop_at]],
        ..req(prompt, max_tokens)
    };
    let (stop_got, _) = run(stop_req());
    assert_eq!(collect_ids(&stop_got), gen_ids(baseline, stop_req()));
    assert_eq!(stop_got.last(), Some(&Event::Done(Reason::Stop)));
    let (ctx_got, _) = run(req(prompt, overlong));
    assert_eq!(
        collect_ids(&ctx_got),
        gen_ids(baseline, req(prompt, overlong))
    );
    assert_eq!(ctx_got.last(), Some(&Event::Done(Reason::Context)));
    stats
}

pub fn mla_cfg(indexed: bool, ffn: u64) -> mla::Config {
    let mut cfg = mla::Config::deepseek_small();
    cfg.stack.max_seqs = 1;
    cfg.stack.max_context = 24;
    cfg.stack.ffn = ffn;
    cfg.index = indexed.then_some(mla::Index {
        heads: 2,
        dim: 16,
        keep: 8,
        every: 1,
        rope_interleave: true,
    });
    cfg.stack.taps = vec![mtp::tap_layer(&cfg)];
    cfg
}

pub fn greedy_answers(base: &mut Engine, prompts: &[(Vec<u32>, usize)]) -> Vec<Vec<u32>> {
    prompts
        .iter()
        .map(|(toks, max_tokens)| gen_ids(base, req(toks, *max_tokens)))
        .collect()
}
