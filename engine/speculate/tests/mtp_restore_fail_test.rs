//! Injected TP KV-restore failure tests on non-page-aligned reused prefixes.

mod common;

use common::{
    collect_ids, float_weights, greedy_answers, host_settings, kept_count, loopback_links, mla_cfg,
    open_target, req, two_place,
};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use tessera_engine::{Engine, Recipe};
use tessera_engine_hooks::lanes::Lanes;
use tessera_engine_hooks::sample::Sampler;
use tessera_engine_hooks::{
    Allowed, Edit, Error, Head, Hooks, Kept, Row, Rules, TapsBuf, VerifyOut, VisualPrompt,
};
use tessera_graph::Graph;
use tessera_lower::Slot;
use tessera_models::{mla, mtp};
use tessera_run::{Profile, Run};
use tessera_speculate::{BatchMtp, Drafter, MtpDrafter};
use tessera_testkit::{Noise, weights};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Fault {
    CopyErr,
    LoadErr,
    LoadMiss,
}

struct FaultHooks<'a> {
    inner: &'a mut Engine,
    fault: Fault,
    armed: Arc<AtomicBool>,
    hits: Arc<AtomicUsize>,
}

impl Hooks for FaultHooks<'_> {
    fn context(&self) -> usize {
        Hooks::context(self.inner)
    }
    fn slots(&self) -> usize {
        Hooks::slots(self.inner)
    }
    fn words(&self) -> Option<usize> {
        Hooks::words(self.inner)
    }
    fn edits_fit(&self, n: usize) -> bool {
        Hooks::edits_fit(self.inner, n)
    }
    fn stateful(&self) -> bool {
        Hooks::stateful(self.inner)
    }
    fn tap_width(&self) -> Option<usize> {
        Hooks::tap_width(self.inner)
    }
    fn draft_taps(&self) -> Result<usize, Error> {
        Hooks::draft_taps(self.inner)
    }
    fn draft_vocab_cap(&self) -> Option<usize> {
        Hooks::draft_vocab_cap(self.inner)
    }
    fn rank(&self) -> Option<u32> {
        Hooks::rank(self.inner)
    }
    fn lanes(&self) -> Option<&Lanes> {
        Hooks::lanes(self.inner)
    }
    fn lanes_mut(&mut self) -> Option<&mut Lanes> {
        Hooks::lanes_mut(self.inner)
    }
    fn min_pool_pages(&self) -> usize {
        Hooks::min_pool_pages(self.inner)
    }
    fn max_pool_pages(&self) -> usize {
        Hooks::max_pool_pages(self.inner)
    }
    fn resize_kv_pool(&mut self, target_pages: usize) -> Result<usize, Error> {
        Hooks::resize_kv_pool(self.inner, target_pages)
    }
    fn runner(&self) -> &dyn Run {
        Hooks::runner(self.inner)
    }
    fn copy_from(&mut self, dst: Slot, offset: usize, src: u64, bytes: usize) -> Result<(), Error> {
        Hooks::copy_from(self.inner, dst, offset, src, bytes)
    }
    fn edited(&self, allowed: &[&Allowed], edits: &[&[Edit]]) -> Result<Head, Error> {
        Hooks::edited(self.inner, allowed, edits)
    }
    fn settle(&mut self) -> Result<(), Error> {
        Hooks::settle(self.inner)
    }
    fn told(&mut self, mine: &[u8]) -> Result<Option<Vec<u8>>, Error> {
        Hooks::told(self.inner, mine)
    }
    fn set_slot_visual(&mut self, slot: u32, visual: Option<VisualPrompt>) {
        Hooks::set_slot_visual(self.inner, slot, visual);
    }
    fn set_slot_visual_local(&mut self, slot: u32, visual: Option<VisualPrompt>) {
        Hooks::set_slot_visual_local(self.inner, slot, visual);
    }
    fn take_slot_visual_local(&mut self, slot: u32) -> Option<VisualPrompt> {
        Hooks::take_slot_visual_local(self.inner, slot)
    }
    fn clear_slot_visual_local(&mut self, slot: u32) {
        Hooks::clear_slot_visual_local(self.inner, slot);
    }
    fn has_slot_visual(&self, slot: u32) -> bool {
        Hooks::has_slot_visual(self.inner, slot)
    }
    fn slot_visual_cut(&self, slot: u32, len: usize) -> usize {
        Hooks::slot_visual_cut(self.inner, slot, len)
    }
    fn take_held(&mut self) -> Option<Profile> {
        Hooks::take_held(self.inner)
    }
    fn sync(&mut self, stopped: bool, hash: u32) -> Result<bool, Error> {
        Hooks::sync(self.inner, stopped, hash)
    }
    fn commit(&mut self, rows: usize) -> Result<(), Error> {
        Hooks::commit(self.inner, rows)
    }
    fn grow_kept(&mut self, kept: &mut Kept, rows: &[Row]) -> Result<(), Error> {
        Hooks::grow_kept(self.inner, kept, rows)
    }
    fn copy_kept_pages(
        &mut self,
        page: usize,
        copies: &[tessera_kv::PageCopy],
        sparse: Option<bool>,
    ) -> Result<(), Error> {
        if self.fault == Fault::CopyErr && self.armed.load(Ordering::SeqCst) && !copies.is_empty() {
            self.hits.fetch_add(1, Ordering::SeqCst);
            return Err(Error::RowPlace);
        }
        Hooks::copy_kept_pages(self.inner, page, copies, sparse)
    }
    fn restore_kv(
        &mut self,
        kept: Option<&mut Kept>,
        slot: u32,
        tokens: &[u32],
        skip: usize,
        lead: bool,
    ) -> Result<usize, Error> {
        Hooks::restore_kv(self.inner, kept, slot, tokens, skip, lead)
    }
    fn spill_kv(&mut self, kept: Option<&Kept>, slot: u32, history: &[u32], lead: bool) {
        Hooks::spill_kv(self.inner, kept, slot, history, lead);
    }
    fn sync_min(&mut self, value: usize) -> Result<usize, Error> {
        Hooks::sync_min(self.inner, value)
    }
    fn kv_prefix_local(&self, tokens: &[u32], skip: usize) -> Option<(usize, usize)> {
        Hooks::kv_prefix_local(self.inner, tokens, skip)
    }
    fn load_kv_pages(
        &mut self,
        pages: &[u32],
        tokens: &[u32],
        vram: usize,
        count: usize,
    ) -> Result<usize, Error> {
        if self.armed.load(Ordering::SeqCst) && count > 0 {
            if self.fault == Fault::LoadErr {
                self.hits.fetch_add(1, Ordering::SeqCst);
                return Err(Error::RowPlace);
            }
            if self.fault == Fault::LoadMiss {
                self.hits.fetch_add(1, Ordering::SeqCst);
                return Ok(0);
            }
        }
        Hooks::load_kv_pages(self.inner, pages, tokens, vram, count)
    }
    fn fill_local(&mut self, rows: &[Row]) -> Result<(), Error> {
        Hooks::fill_local(self.inner, rows)
    }
    fn step_taps_only(&mut self, rows: &[Row]) -> Result<TapsBuf, Error> {
        Hooks::step_taps_only(self.inner, rows)
    }
    fn step_verify_local(
        &mut self,
        rows: &[Row],
        sampling: bool,
    ) -> Result<(VerifyOut, TapsBuf), Error> {
        Hooks::step_verify_local(self.inner, rows, sampling)
    }
    fn prefill_pick(
        &mut self,
        rows: &[Row],
        sampler: &mut Sampler,
    ) -> Result<(u32, TapsBuf), Error> {
        Hooks::prefill_pick(self.inner, rows, sampler)
    }
    fn logits_local(
        &mut self,
        rows: &[Row],
        picks: &[u32],
        taps: bool,
        peek: bool,
    ) -> Result<(Vec<f32>, usize, Option<TapsBuf>), Error> {
        Hooks::logits_local(self.inner, rows, picks, taps, peek)
    }
    fn launch_local(
        &mut self,
        rows: &[Row],
        picks: &[u32],
        head: Head,
        taps: bool,
        peek: bool,
    ) -> Result<(Vec<u32>, Option<TapsBuf>), Error> {
        Hooks::launch_local(self.inner, rows, picks, head, taps, peek)
    }
    fn pick_last(
        &mut self,
        rows: &[Row],
        rules: &Rules,
        taps: bool,
    ) -> Result<(u32, Option<TapsBuf>), Error> {
        Hooks::pick_last(self.inner, rows, rules, taps)
    }
}

fn open_pair(
    (tg, mg, ctx): (Graph, Graph, usize),
    (r, s): (&Recipe, &tessera_lower::Settings),
    (tk, mk): (&tessera_kv::KvConfig, &tessera_kv::KvConfig),
    sum: Box<dyn tessera_engine::comm::Transport>,
    ctl: Box<dyn tessera_engine::comm::Transport>,
) -> (Engine, MtpDrafter) {
    let [ts, ms] = Drafter::share_transport(sum);
    let (tw, mw) = (float_weights(&tg, 271), float_weights(&mg, 277));
    let mut te = Engine::open_ranked(tg, ctx, (r, s), two_place(true), ts, ctl).unwrap();
    te.load(&tw).unwrap();
    te.set_kv_store(tk).unwrap();
    let mut dr = MtpDrafter::open_ranked(mg, ctx, (r, s), two_place(true), ms).unwrap();
    dr.load(&mw).unwrap();
    dr.set_kv_store(mk).unwrap();
    (te, dr)
}

fn run_fault_case(fault: Fault, tag: &str) {
    let mut paged = Recipe::default();
    paged.share_kept(1);
    let page = paged.kept.page().expect("paged layout");
    paged.share_kept(page * 4);
    let ctx = page * 3;

    let mut t_cfg = mla_cfg(true, 512);
    t_cfg.stack.vocab = 128;
    t_cfg.stack.max_seqs = 2;
    t_cfg.stack.max_context = ctx as u64;
    let t_graph = mla::stepper::<mla::Moe>(&t_cfg);
    let m_graph = mtp::stepper::<mla::Moe>(&mtp::config(&t_cfg, true));
    let settings = host_settings();

    let tmp = tessera_testkit::scratch(&format!("{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let mk_cfg = |sub: &str| {
        let dir = tmp.join(sub);
        let spec = format!("ssd:{},size=64M,persist=off,keep=all", dir.display());
        tessera_kv::KvConfig::parse_all(&[spec], None).unwrap()
    };
    let (tk, mk) = (mk_cfg("target"), mk_cfg("mtp"));

    // Seed SSD with `a`, evict RAM, retain partial `a_short`.
    let a: Vec<u32> = (0..(page * 2 + 3) as u32)
        .map(|i| (i * 5 + 1) % 64)
        .collect();
    let b: Vec<u32> = (0..(page * 2 + 5) as u32)
        .map(|i| (i * 11 + 65) % 128)
        .collect();
    let a_short = a[..page / 2].to_vec();
    let mut a_long = a.clone();
    a_long.extend_from_slice(&[9, 13, 17]);

    let t_w = weights(&t_graph, &mut Noise(271));
    let mut baseline = open_target(&t_graph, &t_w, ctx, &settings);
    let expected = greedy_answers(&mut baseline, &[(a_long.clone(), 6)]);

    let armed = Arc::new(AtomicBool::new(false));
    let hits = Arc::new(AtomicUsize::new(0));
    let [[s0, s1], [c0, c1]] = loopback_links();

    let (tg_f, mg_f, r_f, s_f, tk_f, mk_f) = (
        t_graph.clone(),
        m_graph.clone(),
        paged.clone(),
        settings.clone(),
        tk.clone(),
        mk.clone(),
    );
    let (armed_f, hits_f) = (Arc::clone(&armed), Arc::clone(&hits));
    let follower = std::thread::spawn(move || -> (Result<(), Error>, bool, bool) {
        let (mut te, mut dr) = open_pair(
            (tg_f, mg_f, ctx),
            (&r_f, &s_f),
            (&tk_f, &mk_f),
            Box::new(s1),
            Box::new(c1),
        );
        let res = {
            let mut wrapped = FaultHooks {
                inner: &mut te,
                fault,
                armed: armed_f,
                hits: hits_f,
            };
            let mut fb = BatchMtp::new(&mut wrapped, &mut dr, 2)
                .unwrap()
                .with_prefill_chunk(page + 3);
            fb.reuse();
            fb.follow()
        };
        let t_clean = te.lanes().is_some_and(|l| l.pending().is_empty());
        let d_clean = dr.lanes().is_some_and(|l| l.pending().is_empty());
        (res, t_clean, d_clean)
    });

    let (mut target, mut drafter) = open_pair(
        (t_graph, m_graph, ctx),
        (&paged, &settings),
        (&tk, &mk),
        Box::new(s0),
        Box::new(c0),
    );
    let mut batch = BatchMtp::new(&mut target, &mut drafter, 2)
        .unwrap()
        .with_prefill_chunk(page + 3);
    batch.reuse();

    for (toks, max_tok) in [(&a, 4usize), (&b, 4), (&a_short, 4)] {
        let (tx, _rx) = std::sync::mpsc::channel();
        batch.submit(req(toks, max_tok), Box::new(move |e| tx.send(e).is_ok()));
        while batch.step().unwrap() {}
    }

    armed.store(true, Ordering::SeqCst);
    let (tx, rx) = std::sync::mpsc::channel();
    batch.submit(req(&a_long, 6), Box::new(move |e| tx.send(e).is_ok()));
    let mut lead_res = Ok(());
    loop {
        match batch.step() {
            Ok(true) => continue,
            Ok(false) => break,
            Err(e) => {
                lead_res = Err(e);
                break;
            }
        }
    }
    drop(batch);
    if lead_res.is_ok() {
        target.dismiss().unwrap();
    }
    let t_clean = target.lanes().is_some_and(|l| l.pending().is_empty());
    let d_clean = drafter.lanes().is_some_and(|l| l.pending().is_empty());
    let (follow_res, ft_clean, fd_clean) = follower.join().unwrap();
    assert!(hits.load(Ordering::SeqCst) >= 1, "{tag}: fault not hit");

    match fault {
        Fault::CopyErr | Fault::LoadErr => {
            assert!(lead_res.is_err(), "{tag}: lead must abort on {tag}");
            assert!(follow_res.is_err(), "{tag}: follower must abort on {tag}");
            assert!(t_clean && d_clean, "{tag}: lead lanes must stay clean");
            assert!(
                ft_clean && fd_clean,
                "{tag}: follower lanes must stay clean"
            );
        }
        Fault::LoadMiss => {
            lead_res.unwrap();
            follow_res.unwrap();
            let evs: Vec<_> = rx.try_iter().collect();
            assert_eq!(kept_count(&evs), page / 2 - 1);
            assert_eq!(collect_ids(&evs), expected[0]);
        }
    }
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn restore_copy_error() {
    run_fault_case(Fault::CopyErr, "mtp-copy-err");
}

#[test]
fn restore_load_error() {
    run_fault_case(Fault::LoadErr, "mtp-load-err");
}

#[test]
fn restore_cache_miss() {
    run_fault_case(Fault::LoadMiss, "mtp-load-miss");
}
