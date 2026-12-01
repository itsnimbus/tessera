use crate::testing::{host_settings, open_target};
use crate::{
    Batch, Engine, Event, Fair, Read, Recipe, Request, Settings, Steps, VisualPrompt, VisualSpan,
    Weight,
};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Mutex};
use tessera_kv::PageCopy;
use tessera_lower::{KeptInfo, Knobs, Plan, Slot, kept as layout};
use tessera_models::decoder::{Config, Swiglu, stepper};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, weights};
use tessera_trace::Norm;

#[test]
fn pool_grows_shrinks() {
    let c = Config::toy(4, 64);
    let g = stepper::<Norm, Swiglu>(&c);
    let w = weights(&g, &mut Noise(19));
    let stored: Vec<Weight> = w.iter().cloned().map(Weight::Floats).collect();
    let prompts: [&[u32]; 4] = [
        &[3, 9, 4, 11, 2, 7, 5, 1, 8, 6, 10, 12, 1, 3, 5, 7, 9, 2],
        &[5, 2, 8, 1, 9, 3, 4, 6, 7, 10, 11, 2, 4, 6, 8, 12, 1, 5],
        &[12, 1, 6, 7, 10, 2, 3, 8, 5, 4, 9, 11, 2, 3, 6, 8, 10, 4],
        &[2, 14, 1, 5, 9, 4, 7, 3, 6, 8, 12, 10, 3, 5, 7, 9, 11, 1],
    ];
    let run_all = |engine: &mut Engine| -> (Vec<Vec<u32>>, usize) {
        let mut batch = Batch::new(engine, Box::new(Fair));
        let mut outs = Vec::new();
        for &p in &prompts {
            let buf = Arc::new(Mutex::new(Vec::new()));
            let out = buf.clone();
            batch.submit(
                Request {
                    tokens: p.to_vec(),
                    max_tokens: 18,
                    ..Request::default()
                },
                Box::new(move |e| {
                    if let Event::Token(id) = e {
                        out.lock().unwrap().push(id);
                    }
                    true
                }),
            );
            outs.push(buf);
        }
        while batch.step().unwrap() {}
        let pool_size = batch.totals().map_or(0, |t| t.pool.size);
        let got = outs
            .into_iter()
            .map(|b| b.lock().unwrap().clone())
            .collect();
        (got, pool_size)
    };

    let settings = Settings::default();
    let recipe = Recipe {
        kept: &layout::PAGED16,
        kept_rows: Some(256),
        ..Recipe::default()
    };
    let mut reference = Engine::open(g.clone(), 64, &recipe, &settings).unwrap();
    reference.load(&stored).unwrap();
    let (want, _) = run_all(&mut reference);

    // Start at 2 pages, growing 2 -> 4 -> 8 -> 16.
    let mut dynamic = Engine::open(g, 64, &recipe, &settings).unwrap();
    dynamic.load(&stored).unwrap();
    dynamic.min_pool_pages = 2;
    dynamic.max_pool_pages = 16;
    assert_eq!(dynamic.resize_kv_pool(2).unwrap(), 2);
    assert!(dynamic.bytes() < reference.bytes());
    let (got, end_pool_size) = run_all(&mut dynamic);
    assert_eq!(got, want, "dynamic KV growth must be bit-exact");
    assert_eq!(end_pool_size, 256);
    let peak_bytes = dynamic.bytes();
    // Idle stateful engines shrink back to minimum pages.
    dynamic.stateful = true;
    let (got2, end_pool_size2) = run_all(&mut dynamic);
    assert_eq!(got2, want, "post-shrink growth must be bit-exact");
    assert_eq!(end_pool_size2, 32);
    assert!(dynamic.bytes() < peak_bytes);
}

#[test]
fn reuse_shrink_copy() {
    let c = Config::toy(2, 1024);
    let g = stepper::<Norm, Swiglu>(&c);
    let w = weights(&g, &mut Noise(23));
    let stored: Vec<Weight> = w.iter().cloned().map(Weight::Floats).collect();
    let recipe = Recipe {
        kept: &layout::PAGED16,
        kept_rows: Some(1024),
        ..Recipe::default()
    };
    let long: Vec<u32> = (0..520).map(|i| (i % 15) as u32 + 1).collect();
    let short = [1u32, 2, 3, 4];
    let mut follow = long.clone();
    follow.extend_from_slice(&[7, 8, 9, 10]);
    let seq = [(&long[..], 2usize), (&short[..], 1), (&follow[..], 4)];
    for settings in runs() {
        let run_seq = |reuse: bool| -> Vec<Vec<u32>> {
            let mut eng = Engine::open(g.clone(), 1024, &recipe, &settings).unwrap();
            eng.load(&stored).unwrap();
            let mut batch = Batch::new(&mut eng, Box::new(Fair));
            if reuse {
                batch.reuse();
            }
            let mut outs = Vec::new();
            for &(toks, max_tokens) in &seq {
                let buf = Arc::new(Mutex::new(Vec::new()));
                let out = buf.clone();
                batch.submit(
                    Request {
                        tokens: toks.to_vec(),
                        max_tokens,
                        ..Request::default()
                    },
                    Box::new(move |e| {
                        if let Event::Token(id) = e {
                            out.lock().unwrap().push(id);
                        }
                        true
                    }),
                );
                while batch.step().unwrap() {}
                outs.push(buf.lock().unwrap().clone());
            }
            outs
        };
        assert_eq!(run_seq(true), run_seq(false));
    }
}

fn kept_plan(pool_pages: usize, slot_rows: usize) -> (Plan, Slot) {
    let (page, width) = (16usize, 4usize);
    let slot = Slot::floats(0, slot_rows * width);
    let plan = Plan {
        id: Plan::fresh(),
        buffers: vec![pool_pages * page * width * 4],
        zones: vec![0],
        kept: vec![(0, slot)],
        kept_info: vec![KeptInfo {
            slots: 2,
            context: (slot_rows / 2).max(2) as u32,
            width: width as u32,
            page_rows: page as u32,
            interleaved: false,
            sparse: false,
        }],
        pool_pages,
        ..Plan::default()
    };
    (plan, slot)
}

#[test]
fn copy_kept_span() {
    let (plan, slot) = kept_plan(8, 32);
    let (tight, big_slot) = kept_plan(4, 128);
    let page_bytes = 16 * 4 * 4;
    assert!(5 * page_bytes >= slot.bytes());
    let src: Vec<u8> = (0..page_bytes).map(|i| (i % 251) as u8 + 1).collect();
    let copy = PageCopy {
        from: 5,
        to: 6,
        rows: 4,
    };
    let oob = PageCopy {
        from: 5,
        to: 8,
        rows: 4,
    };
    for settings in runs() {
        let mut runner = open(plan.clone(), &settings).unwrap();
        assert!(runner.held_mut().upload_page(&plan, 5, 16, &src).unwrap());
        assert!(runner.copy_kept_pages(16, &[copy], None).unwrap());
        let mut dst = vec![0u8; page_bytes];
        assert!(runner.download_kept_pages(&[6], 16, &mut dst).unwrap());
        let head = 4 * 4 * 4;
        assert_eq!(&dst[..head], &src[..head]);
        assert!(dst[head..].iter().all(|&b| b == 0));
        assert!(!runner.copy_kept_pages(16, &[oob], None).unwrap());

        let mut capped = open(tight.clone(), &settings).unwrap();
        let span = capped.held().span(big_slot);
        assert!(big_slot.bytes() > span);
        assert!(
            catch_unwind(AssertUnwindSafe(|| {
                let _ = capped.held_mut().upload_at(big_slot, span, &[1; 4]);
            }))
            .is_err()
        );
        if let Some(addr) = capped.address(big_slot) {
            assert!(
                catch_unwind(AssertUnwindSafe(|| {
                    let _ = capped.copy_from(big_slot, span, addr, 4);
                }))
                .is_err()
            );
        }
    }
}

/// Visual rows never pollute the token-keyed KV prefix cache.
#[test]
fn visual_kv_isolated() {
    let mut cfg = tessera_models::hy4::Config::hy4_small();
    (cfg.mrope_section, cfg.multimodal) = ([1, 1, 0], true);
    let hidden = cfg.stack.hidden as usize;
    let step = tessera_models::hy4::stepper::<tessera_models::hy4::PlainLatent>(&cfg);
    let w = weights(&step, &mut Noise(97));
    let prompt = vec![1u32, 2, 9, 9, 3, 4];
    let vis = |val: f32| VisualPrompt {
        embeddings: vec![val; 2 * hidden],
        hidden,
        spans: vec![VisualSpan {
            pos: 2,
            len: 2,
            embed_off: 0,
            grid_h: 1,
            grid_w: 2,
            row_stride: 2,
        }],
    };
    let ask = |v: Option<VisualPrompt>| Request {
        tokens: prompt.clone(),
        max_tokens: 2,
        visual: v,
        ..Request::default()
    };
    let run = |batch: &mut Batch<'_>, r: Request| -> (usize, Vec<u32>) {
        let out = Arc::new(Mutex::new((0usize, Vec::new())));
        let seen = out.clone();
        batch.submit(
            r,
            Box::new(move |ev| {
                let mut g = seen.lock().unwrap();
                match ev {
                    Event::Kept(n) => g.0 = n,
                    Event::Token(t) => g.1.push(t),
                    _ => {}
                }
                true
            }),
        );
        while batch.step().unwrap() {}
        let g = out.lock().unwrap();
        (g.0, g.1.clone())
    };
    let fresh = |v: Option<VisualPrompt>| {
        let mut e = open_target(&step, &w, 16, &host_settings());
        run(&mut Batch::new(&mut e, Box::new(Fair)), ask(v)).1
    };
    let (want_b, want_txt) = (fresh(Some(vis(-3.0))), fresh(None));
    let mut eng = open_target(&step, &w, 16, &host_settings());
    let mut batch = Batch::new(&mut eng, Box::new(Fair));
    batch.reuse();
    let (kept_a, got_a) = run(&mut batch, ask(Some(vis(3.0))));
    let (kept_b, got_b) = run(&mut batch, ask(Some(vis(-3.0))));
    let (kept_txt, got_txt) = run(&mut batch, ask(None));
    assert_eq!((kept_a, kept_b), (0, 0));
    assert_eq!((&got_b, &got_txt), (&want_b, &want_txt));
    assert_ne!(got_a, got_b);
    assert!(kept_txt <= 2);
}

/// Knobs from `kernel:knob=value[,rows=..][,chip=..]` flags.
fn knobbed(flags: &[&str]) -> Knobs {
    let mut knobs = Knobs::default();
    for flag in flags {
        knobs.parse(flag).unwrap();
    }
    knobs
}

/// A loaded toy engine of `slots` under `recipe`.
fn toy(slots: u64, recipe: &Recipe) -> Engine {
    let mut config = Config::toy(slots, 64);
    config.stack.steps = Steps::Scored;
    let g = stepper::<Norm, Swiglu>(&config);
    let w = weights(&g, &mut Noise(19));
    let stored: Vec<Weight> = w.into_iter().map(Weight::Floats).collect();
    let mut engine = Engine::open(g, 64, recipe, &Settings::default()).unwrap();
    engine.load(&stored).unwrap();
    engine
}

#[test]
fn runtime_knob_scopes() {
    let flags = [
        "batch:rows=48",
        "batch:rows=16,rows=1..2",
        "batch:rows=8,chip=sm_121",
    ];
    let recipe = Recipe {
        shape: knobbed(&flags),
        ..Recipe::default()
    };
    let mut engine = toy(2, &recipe);
    // The host chip misses `sm_121`. Rows count decoding answers.
    assert_eq!(engine.chunk(None), 48);
    assert_eq!(engine.chunk_at(None, 2), 16);
    assert_eq!(engine.chunk_at(None, 3), 48);
    assert_eq!(engine.chunk(Some(32)), 32);
    engine.device.platform.arch = "sm_121".into();
    assert_eq!(engine.chunk(None), 8);
    assert_eq!(engine.knob("batch", "prefill_rows", 1), None);
}

/// Steps until a prompt ends that joins one decoding answer.
fn joined(flags: &[&str]) -> (usize, Vec<u32>) {
    let recipe = Recipe {
        shape: knobbed(flags),
        ..Recipe::default()
    };
    let mut engine = toy(2, &recipe);
    let mut batch = Batch::new(&mut engine, Box::new(Fair));
    let decoding = Request {
        tokens: vec![3, 9, 4],
        max_tokens: 30,
        ..Request::default()
    };
    batch.submit(decoding, Box::new(|_| true));
    batch.step().unwrap();
    let made = Arc::new(Mutex::new((Vec::new(), false)));
    let out = made.clone();
    let joining = Request {
        tokens: (0..24).map(|i| (i * 5 + 1) % 31).collect(),
        max_tokens: 2,
        ..Request::default()
    };
    let sink = move |e| {
        let mut out = out.lock().unwrap();
        match e {
            Event::Token(id) => out.0.push(id),
            Event::Done(_) => out.1 = true,
            _ => {}
        }
        true
    };
    batch.submit(joining, Box::new(sink));
    let mut steps = 0;
    while !made.lock().unwrap().1 {
        batch.step().unwrap();
        steps += 1;
    }
    let tokens = made.lock().unwrap().0.clone();
    (steps, tokens)
}

#[test]
fn prefill_rows_cap() {
    let (steps, want) = joined(&[]);
    assert_eq!(steps, 2);
    // A scope of 2 to 8 decoding answers misses one.
    let scoped = joined(&["batch:prefill_rows=4,rows=2..8"]);
    assert_eq!(scoped, (2, want.clone()));
    // Four prompt rows a step: 24 rows take 6 steps.
    assert_eq!(joined(&["batch:prefill_rows=4"]), (7, want));
}

/// Peak and last pool rows, and four answers' tokens.
fn pooled(flags: &[&str]) -> ((usize, usize), Vec<Vec<u32>>) {
    let recipe = Recipe {
        kept: &layout::PAGED16,
        kept_rows: Some(256),
        shape: knobbed(flags),
        ..Recipe::default()
    };
    let mut engine = toy(4, &recipe);
    (engine.min_pool_pages, engine.max_pool_pages) = (2, 16);
    engine.resize_kv_pool(2).unwrap();
    // Idle stateful engines shrink their pools.
    engine.stateful = true;
    let mut batch = Batch::new(&mut engine, Box::new(Fair));
    let mut outs = Vec::new();
    for i in 0..4 {
        let buf = Arc::new(Mutex::new(Vec::new()));
        let out = buf.clone();
        let request = Request {
            tokens: (0..18).map(|j| (i * 7 + j * 3) % 31 + 1).collect(),
            max_tokens: 18,
            ..Request::default()
        };
        batch.submit(
            request,
            Box::new(move |e| {
                if let Event::Token(id) = e {
                    out.lock().unwrap().push(id);
                }
                true
            }),
        );
        outs.push(buf);
    }
    let rows = |b: &Batch| b.totals().map_or(0, |t| t.pool.size);
    let mut peak = 0;
    while batch.step().unwrap() {
        peak = peak.max(rows(&batch));
    }
    let tokens = outs.iter().map(|b| b.lock().unwrap().clone()).collect();
    ((peak, rows(&batch)), tokens)
}

#[test]
fn kv_pool_knobs() {
    let (rows, want) = pooled(&[]);
    assert_eq!(rows, (256, 32));
    // Growth by half reaches 9 then 13 pages, not 16.
    assert_eq!(pooled(&["kv:grow_percent=150"]), ((208, 32), want.clone()));
    // Ten times the least 2 pages keeps all 16.
    assert_eq!(pooled(&["kv:keep_percent=1000"]), ((256, 256), want));
}

#[test]
fn caps_spare_decodes() {
    let flags = ["batch:rows=1,rows=2", "batch:prefill_rows=1"];
    let recipe = Recipe {
        shape: knobbed(&flags),
        ..Recipe::default()
    };
    let mut engine = toy(3, &recipe);
    let mut batch = Batch::new(&mut engine, Box::new(Fair));
    let made = Arc::new(Mutex::new((0, 0)));
    let sink = || {
        let out = made.clone();
        Box::new(move |e| {
            let mut out = out.lock().unwrap();
            match e {
                Event::Token(_) => out.0 += 1,
                Event::Scores(_) => out.1 += 1,
                _ => {}
            }
            true
        })
    };
    for tokens in [vec![3, 9], vec![5, 7]] {
        let max_tokens = 4;
        batch.submit(
            Request {
                tokens,
                max_tokens,
                ..Request::default()
            },
            sink(),
        );
    }
    batch.step().unwrap();
    batch.step().unwrap();
    // Two decodes pass a one-row budget.
    assert_eq!(*made.lock().unwrap(), (4, 0));
    let reads = vec![Read {
        row: 23,
        ids: vec![1],
    }];
    let tokens = vec![1; 24];
    batch.submit(
        Request {
            tokens,
            reads,
            ..Request::default()
        },
        sink(),
    );
    batch.step().unwrap();
    // A read runs whole before decode, past `batch:prefill_rows`.
    assert_eq!(*made.lock().unwrap(), (6, 1));
}
