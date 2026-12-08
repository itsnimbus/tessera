//! Multimodal visual prompt tests for speculative decoders.

use super::helpers::{open_drafter, open_mtp, open_tp_dflash, open_tp_dual, open_tp_mtp};
use super::{kept_count, spec_events};
use std::sync::{Arc, Mutex};
use tessera_engine::comm::{Sockets, Transport};
use tessera_engine::testing::{
    collect_ids, gen_ids, host_settings, loopback_links, open_target, req,
};
use tessera_engine::{Engine, Event, Request, Sink, VisualPrompt, VisualSpan};
use tessera_graph::{Bf16, Graph};
use tessera_interp::Tensor;
use tessera_models::dflash::{self, TargetSpec};
use tessera_models::{mla, mtp};
use tessera_speculate::{
    BatchDFlash, BatchMtp, CostModel, DualSelector, DualSpeculate, MtpSpeculate, SpecLen, Speculate,
};
use tessera_testkit::{Noise, weights};
use tessera_trace::Norm;

trait BatchDriver {
    fn submit_one(&mut self, request: Request, sink: Sink);
    fn busy_now(&self) -> bool;
    fn step_one(&mut self);
    fn enable_reuse(&mut self);
    fn follow_all(&mut self);
}

impl BatchDriver for BatchDFlash<'_> {
    fn submit_one(&mut self, request: Request, sink: Sink) {
        self.submit(request, sink);
    }
    fn busy_now(&self) -> bool {
        self.busy()
    }
    fn step_one(&mut self) {
        self.step().unwrap();
    }
    fn enable_reuse(&mut self) {
        self.reuse();
    }
    fn follow_all(&mut self) {
        self.follow().unwrap();
    }
}

impl BatchDriver for BatchMtp<'_> {
    fn submit_one(&mut self, request: Request, sink: Sink) {
        self.submit(request, sink);
    }
    fn busy_now(&self) -> bool {
        self.busy()
    }
    fn step_one(&mut self) {
        self.step().unwrap();
    }
    fn enable_reuse(&mut self) {
        self.reuse();
    }
    fn follow_all(&mut self) {
        self.follow().unwrap();
    }
}

fn run_batch_one(batch: &mut (impl BatchDriver + ?Sized), request: Request) -> Vec<Event> {
    let events = Arc::new(Mutex::new(Vec::new()));
    let sink_events = Arc::clone(&events);
    batch.submit_one(
        request,
        Box::new(move |e| {
            sink_events.lock().unwrap().push(e);
            true
        }),
    );
    while batch.busy_now() {
        batch.step_one();
    }
    Arc::try_unwrap(events).unwrap().into_inner().unwrap()
}

fn check_solo_seq(
    mut run: impl FnMut(Request) -> Vec<Event>,
    prompt: &[u32],
    cases: &[(Option<VisualPrompt>, &[u32])],
) {
    for (vis, want) in cases {
        let got = run(vis_req(prompt, 5, vis.clone()));
        assert_eq!(collect_ids(&got), *want);
    }
}

fn check_batch_isolation(
    batch: &mut (impl BatchDriver + ?Sized),
    prompt: &[u32],
    text: &[u32],
    r: &Refs,
) {
    let ev_a = run_batch_one(batch, vis_req(prompt, 5, Some(r.vis_a.clone())));
    assert_eq!(collect_ids(&ev_a), r.want_a);
    let ev_b = run_batch_one(batch, vis_req(prompt, 5, Some(r.vis_b.clone())));
    assert!(kept_count(&ev_b) <= 2, "visual must not reuse image KV");
    assert_eq!(collect_ids(&ev_b), r.want_b);
    let ev_t = run_batch_one(batch, req(text, 5));
    assert!(kept_count(&ev_t) <= 2, "kept must stop at pos=2");
    assert_eq!(collect_ids(&ev_t), r.want_prefix_t);
}

fn mla_vis_cfg(slots: u64, ctx: u64, taps: Vec<u64>) -> mla::Config {
    let mut cfg = mla::Config::deepseek_small();
    cfg.stack.max_seqs = slots;
    cfg.stack.max_context = ctx;
    cfg.stack.ffn = 16;
    cfg.stack.taps = taps;
    cfg.multimodal = true;
    cfg
}

fn dflash_pair(
    slots: u64,
    ctx: u64,
    taps: Vec<u64>,
    (t_seed, d_seed): (u64, u64),
) -> (mla::Config, Graph, Vec<Tensor>, Graph, Vec<Tensor>) {
    let t_cfg = mla_vis_cfg(slots, ctx, taps);
    let t_graph = mla::stepper::<mla::Moe>(&t_cfg);
    let spec = TargetSpec {
        vocab: t_cfg.stack.vocab,
        hidden: t_cfg.stack.hidden,
        layers: t_cfg.stack.layers,
        tied: false,
    };
    let mut d_cfg = dflash::Config::toy(&spec, 4, 0, 1, ctx);
    d_cfg.stack.max_seqs = slots;
    d_cfg.target_layers = vec![0, 1];
    let d_graph = dflash::stepper::<Norm>(&d_cfg);
    let tw = weights(&t_graph, &mut Noise(t_seed));
    let dw = weights(&d_graph, &mut Noise(d_seed));
    (t_cfg, t_graph, tw, d_graph, dw)
}

/// BF16-rounded visual prompt matching TP wire precision.
fn vis_prompt(hidden: usize, pos: u32, len: u32, scale: f32) -> VisualPrompt {
    let total = len as usize * hidden;
    let embeddings = (0..total)
        .map(|i| f32::from(Bf16::from(scale * (((i % 7) as f32) - 3.0))))
        .collect();
    VisualPrompt {
        embeddings,
        hidden,
        spans: vec![VisualSpan {
            pos,
            len,
            embed_off: 0,
            grid_h: 1,
            grid_w: len,
            row_stride: len,
        }],
    }
}

fn run_tp<F, L>(follow: F, lead: L)
where
    F: FnOnce(Box<dyn Transport>, Sockets) + Send + 'static,
    L: FnOnce(Box<dyn Transport>, Sockets) -> Engine,
{
    let [[s0, s1], [c0, c1]] = loopback_links();
    let follower = std::thread::spawn(move || follow(Box::new(s1), c1));
    let mut target = lead(Box::new(s0), c0);
    target.dismiss().unwrap();
    follower.join().unwrap();
}

type OpenPair<D> = fn(
    (&Graph, u64),
    (&Graph, u64),
    usize,
    bool,
    &tessera_lower::Settings,
    (Box<dyn Transport>, Sockets),
) -> (Engine, D);

fn run_tp_pair<D: 'static, F, L>(
    open: OpenPair<D>,
    t: (&Graph, u64),
    d: (&Graph, u64),
    ctx: usize,
    settings: &tessera_lower::Settings,
    follow: F,
    lead: L,
) where
    F: FnOnce(&mut Engine, &mut D) + Send + 'static,
    L: FnOnce(&mut Engine, &mut D),
{
    let (tg_f, dg_f, s_f) = (t.0.clone(), d.0.clone(), settings.clone());
    let (ts, ds) = (t.1, d.1);
    run_tp(
        move |s1, c1| {
            let (mut te, mut dr) = open((&tg_f, ts), (&dg_f, ds), ctx, false, &s_f, (s1, c1));
            follow(&mut te, &mut dr);
        },
        |s0, c0| {
            let (mut te, mut dr) = open(t, d, ctx, false, settings, (s0, c0));
            lead(&mut te, &mut dr);
            te
        },
    );
}

type SoloCase<'a> = (Option<VisualPrompt>, &'a [u32]);

trait PairSpec: Sized + 'static {
    fn open_tp(
        t: (&Graph, u64),
        d: (&Graph, u64),
        ctx: usize,
        moe_tp: bool,
        s: &tessera_lower::Settings,
        links: (Box<dyn Transport>, Sockets),
    ) -> (Engine, Self);
    fn follow_solo(te: &mut Engine, dr: &mut Self);
    fn run_solo(te: &mut Engine, dr: &mut Self, p: &[u32], cases: &[SoloCase<'_>]);
    fn with_batch(te: &mut Engine, dr: &mut Self, f: &mut dyn FnMut(&mut dyn BatchDriver));
}

macro_rules! impl_pair_spec {
    ($dr:ty, $open:ident, $spec:ident, $batch:ident $(, $depth:expr)?) => {
        impl PairSpec for $dr {
            fn open_tp(
                t: (&Graph, u64),
                d: (&Graph, u64),
                ctx: usize,
                moe_tp: bool,
                s: &tessera_lower::Settings,
                links: (Box<dyn Transport>, Sockets),
            ) -> (Engine, Self) {
                $open(t, d, ctx, moe_tp, s, links)
            }
            fn follow_solo(te: &mut Engine, dr: &mut Self) {
                $spec::new(te, dr $(, $depth)?).unwrap().follow().unwrap();
            }
            fn run_solo(te: &mut Engine, dr: &mut Self, p: &[u32], cases: &[SoloCase<'_>]) {
                let mut tp = $spec::new(te, dr $(, $depth)?).unwrap().with_prefill_chunk(3);
                check_solo_seq(|q| spec_events(|e| tp.generate(q, e)).0, p, cases);
            }
            fn with_batch(te: &mut Engine, dr: &mut Self, f: &mut dyn FnMut(&mut dyn BatchDriver)) {
                f(&mut $batch::new(te, dr $(, $depth)?).unwrap().with_prefill_chunk(3));
            }
        }
    };
}

impl_pair_spec!(
    tessera_speculate::Drafter,
    open_tp_dflash,
    Speculate,
    BatchDFlash
);
impl_pair_spec!(
    tessera_speculate::MtpDrafter,
    open_tp_mtp,
    MtpSpeculate,
    BatchMtp,
    2
);

fn run_tp_checks<D: PairSpec>(
    (t, d): ((&Graph, u64), (&Graph, u64)),
    (ctx, settings): (usize, &tessera_lower::Settings),
    (prompt, prompt_text, r): (&[u32], &[u32], &Refs),
) {
    let cases = r.tp_cases();
    run_tp_pair(
        D::open_tp,
        t,
        d,
        ctx,
        settings,
        D::follow_solo,
        move |te, dr| {
            D::run_solo(te, dr, prompt, &cases);
        },
    );
    run_tp_pair(
        D::open_tp,
        t,
        d,
        ctx,
        settings,
        |te, dr| {
            D::with_batch(te, dr, &mut |b| {
                b.enable_reuse();
                b.follow_all();
            });
        },
        move |te, dr| {
            D::with_batch(te, dr, &mut |b| {
                b.enable_reuse();
                check_batch_isolation(b, prompt, prompt_text, r);
            });
        },
    );
}

fn vis_req(prompt: &[u32], max_tokens: usize, visual: Option<VisualPrompt>) -> Request {
    Request {
        visual,
        ..req(prompt, max_tokens)
    }
}

struct Refs {
    vis_a: VisualPrompt,
    vis_b: VisualPrompt,
    want_a: Vec<u32>,
    want_b: Vec<u32>,
    want_text: Vec<u32>,
    want_prefix_t: Vec<u32>,
}

impl Refs {
    fn tp_cases(&self) -> [(Option<VisualPrompt>, &[u32]); 3] {
        [
            (Some(self.vis_a.clone()), self.want_a.as_slice()),
            (Some(self.vis_b.clone()), self.want_b.as_slice()),
            (None, self.want_text.as_slice()),
        ]
    }
}

fn build_refs(
    (t_graph, t_weights, hidden, ctx): (&Graph, &[Tensor], usize, usize),
    (prompt, prompt_text, settings): (&[u32], &[u32], &tessera_lower::Settings),
) -> Refs {
    let vis_a = vis_prompt(hidden, 2, 2, 4.0);
    let vis_b = vis_prompt(hidden, 2, 2, -6.0);
    let mut base = open_target(t_graph, t_weights, ctx, settings);
    let want_text = gen_ids(&mut base, req(prompt, 5));
    let want_a = gen_ids(&mut base, vis_req(prompt, 5, Some(vis_a.clone())));
    let want_b = gen_ids(&mut base, vis_req(prompt, 5, Some(vis_b.clone())));
    let want_prefix_t = gen_ids(&mut base, req(prompt_text, 5));
    assert_ne!(want_a, want_text);
    assert_ne!(want_a, want_b);
    Refs {
        vis_a,
        vis_b,
        want_a,
        want_b,
        want_text,
        want_prefix_t,
    }
}

fn run_solo_and_tp<D: PairSpec>(
    (t_graph, t_weights, t_seed): (&Graph, &[Tensor], u64),
    (d_graph, d_seed): (&Graph, u64),
    (hidden, ctx): (usize, usize),
    (prompt, prompt_text): (&[u32], &[u32]),
    check_local: impl FnOnce(&mut Engine, &Refs),
) {
    let settings = host_settings();
    let r = build_refs(
        (t_graph, t_weights, hidden, ctx),
        (prompt, prompt_text, &settings),
    );
    let mut target = open_target(t_graph, t_weights, ctx, &settings);
    check_local(&mut target, &r);
    run_tp_checks::<D>(
        ((t_graph, t_seed), (d_graph, d_seed)),
        (ctx, &settings),
        (prompt, prompt_text, &r),
    );
}

pub fn dflash_multimodal_tp() {
    let (ctx, t_seed, d_seed) = (24usize, 211, 223);
    let (t_cfg, t_graph, t_weights, d_graph, d_weights) =
        dflash_pair(2, ctx as u64, vec![1, 2], (t_seed, d_seed));
    let (prompt, prompt_text) = ([3u32, 9, 4, 11, 2, 7], [3u32, 9, 4, 5, 6]);
    let settings = host_settings();
    run_solo_and_tp::<tessera_speculate::Drafter>(
        (&t_graph, &t_weights, t_seed),
        (&d_graph, d_seed),
        (t_cfg.stack.hidden as usize, ctx),
        (&prompt, &prompt_text),
        |target, r| {
            let mut drafter = open_drafter(&d_graph, &d_weights, ctx, 4, 0, &settings);
            let mut spec = Speculate::new(target, &mut drafter).unwrap();
            check_solo_seq(
                |q| spec_events(|e| spec.generate(q, e)).0,
                &prompt,
                &[(Some(r.vis_a.clone()), &r.want_a), (None, &r.want_text)],
            );
            let mut chunked = spec.with_prefill_chunk(3);
            check_solo_seq(
                |q| spec_events(|e| chunked.generate(q, e)).0,
                &prompt,
                &[(Some(r.vis_b.clone()), &r.want_b)],
            );
            let mut batch = BatchDFlash::new(target, &mut drafter)
                .unwrap()
                .with_prefill_chunk(3);
            batch.reuse();
            check_batch_isolation(&mut batch, &prompt, &prompt_text, r);
        },
    );
}

pub fn mtp_multimodal_tp() {
    let (ctx, t_seed, m_seed) = (24usize, 227, 229);
    let mut t_cfg = mla_vis_cfg(2, ctx as u64, vec![]);
    t_cfg.stack.taps = vec![mtp::tap_layer(&t_cfg)];
    let t_graph = mla::stepper::<mla::Moe>(&t_cfg);
    let m_graph = mtp::stepper::<mla::Moe>(&mtp::config(&t_cfg, false));
    let (t_weights, m_weights) = (
        weights(&t_graph, &mut Noise(t_seed)),
        weights(&m_graph, &mut Noise(m_seed)),
    );
    let (prompt, prompt_text) = ([2u32, 6, 1, 5, 8, 3], [2u32, 6, 1, 7, 4]);
    let settings = host_settings();
    run_solo_and_tp::<tessera_speculate::MtpDrafter>(
        (&t_graph, &t_weights, t_seed),
        (&m_graph, m_seed),
        (t_cfg.stack.hidden as usize, ctx),
        (&prompt, &prompt_text),
        |target, r| {
            let mut drafter = open_mtp(&m_graph, &m_weights, ctx, &settings);
            let mut spec = MtpSpeculate::new(target, &mut drafter, 2)
                .unwrap()
                .with_prefill_chunk(3);
            check_solo_seq(
                |q| spec_events(|e| spec.generate(q, e)).0,
                &prompt,
                &[(Some(r.vis_a.clone()), &r.want_a), (None, &r.want_text)],
            );
        },
    );
}

pub fn dual_multimodal_tp() {
    let (ctx, t_seed, d_seed, m_seed) = (24usize, 233, 239, 241);
    let base_cfg = mla_vis_cfg(2, ctx as u64, vec![]);
    let taps = vec![1, 2, mtp::tap_layer(&base_cfg)];
    let (t_cfg, t_graph, t_weights, d_graph, d_weights) =
        dflash_pair(2, ctx as u64, taps, (t_seed, d_seed));
    let m_graph = mtp::stepper::<mla::Moe>(&mtp::config(&t_cfg, false));
    let m_weights = weights(&m_graph, &mut Noise(m_seed));
    let settings = host_settings();
    let (prompt, prompt_text) = ([3u32, 7, 1, 9, 4, 2], [3u32, 7, 1, 5, 6]);
    let r = build_refs(
        (&t_graph, &t_weights, t_cfg.stack.hidden as usize, ctx),
        (&prompt, &prompt_text, &settings),
    );

    let mut target = open_target(&t_graph, &t_weights, ctx, &settings);
    let mut dflash = open_drafter(&d_graph, &d_weights, ctx, 4, 0, &settings);
    let mut mtp = open_mtp(&m_graph, &m_weights, ctx, &settings);
    let mut spec = DualSpeculate::new(&mut target, &mut dflash, &mut mtp, 2).unwrap();
    check_solo_seq(
        |q| spec_events(|e| spec.generate(q, e)).0,
        &prompt,
        &[(Some(r.vis_a.clone()), &r.want_a), (None, &r.want_text)],
    );

    let selector = DualSelector::new(
        SpecLen::fixed(3).with_cost(CostModel::dual_dflash()),
        SpecLen::fixed(2).with_cost(CostModel::dual_mtp()),
    );
    let mut dual_batch = BatchMtp::new_dual(&mut target, &mut dflash, &mut mtp, 2, selector)
        .unwrap()
        .with_prefill_chunk(3);
    dual_batch.reuse();
    check_batch_isolation(&mut dual_batch, &prompt, &prompt_text, &r);
    let _ = run_batch_one(&mut dual_batch, vis_req(&prompt, 5, Some(r.vis_a.clone())));
    let ev_a2 = run_batch_one(&mut dual_batch, vis_req(&prompt, 5, Some(r.vis_a.clone())));
    assert!(kept_count(&ev_a2) > 2, "same image reuses past span");
    assert_eq!(collect_ids(&ev_a2), r.want_a);

    let (tg_f, dg_f, mg_f, s_f) = (
        t_graph.clone(),
        d_graph.clone(),
        m_graph.clone(),
        settings.clone(),
    );
    run_tp(
        move |s1, c1| {
            let (mut te, mut dr, mut mt) = open_tp_dual(
                (&tg_f, &dg_f, &mg_f),
                (t_seed, d_seed, m_seed),
                ctx,
                &s_f,
                (s1, c1),
            );
            DualSpeculate::new(&mut te, &mut dr, &mut mt, 2)
                .unwrap()
                .follow()
                .unwrap();
        },
        |s0, c0| {
            let (mut te, mut dr, mut mt) = open_tp_dual(
                (&t_graph, &d_graph, &m_graph),
                (t_seed, d_seed, m_seed),
                ctx,
                &settings,
                (s0, c0),
            );
            let mut tp = DualSpeculate::new(&mut te, &mut dr, &mut mt, 2)
                .unwrap()
                .with_prefill_chunk(3);
            check_solo_seq(
                |q| spec_events(|e| tp.generate(q, e)).0,
                &prompt,
                &[(Some(r.vis_a), &r.want_a), (None, &r.want_text)],
            );
            drop(tp);
            te
        },
    );
}
