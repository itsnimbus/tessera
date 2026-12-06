use super::generate::{Opened, check_lowering, draft_recipe, kv_ready, lowering};
use super::tune::reopen;
use super::{Pick, pick};
use crate::ranks::Ranks;
use crate::ranks_test::{host, pair};
use crate::start::{Options, flags};
use std::sync::{Arc, Mutex};
use tessera_engine::form::{BF16_FORM, F32_FORM};
use tessera_engine::progress::{Event, Open, Progress, Report, State};
use tessera_engine::{Backend, Compute, DType, Dtype, Engine, Pick as DevicePick, Pins, Recipe};
use tessera_engine::{Norm, Settings, Site, Weight, mla};
use tessera_models::decoder::{Config, stepper};
use tessera_models::shared::Swiglu;
use tessera_testkit::{Noise, weights};

/// Owned flags parse, and the most given flags pick.
#[test]
fn flags_pick_entries() {
    let mut o = Options::default();
    assert!(o.switch("--guided") && !o.explain_lowering && o.switch("--explain-lowering"));
    assert!(o.explain_lowering && o.switch("--require-fast-path") && o.require_fast_path);
    let fl = flags();
    assert!(fl.contains("--explain-lowering") && fl.contains("--kv-dtype"));
    assert!(fl.contains("--head-dtype") && o.flag("--image-size", "big".into()).is_none());
    assert!(o.flag("--max-batch-rows", "0".into()).is_none());
    o.flag("--max-batch-rows", "64".into()).unwrap();
    assert_eq!(o.max_batch_rows, Some(64));
    assert!(o.flag("--kv-dtype", "int4_g32".into()).is_none());
    assert!(o.flag("--kv-dtype", "bogus".into()).is_none());
    let bf16 = Pins::default().kept(BF16_FORM);
    let kept = |o: &Options, pins| draft_recipe(o, pins, Recipe::default()).pins.kept.name();
    o.flag("--kv-dtype", "int4".into()).unwrap();
    assert_eq!(kept(&o, Pins::default()), "fp8");
    o.flag("--kv-dtype", "f32".into()).unwrap();
    assert_eq!(kept(&o, bf16.clone()), "f32");
    o.dtypes = vec![Dtype::parse("@kept=fp8").unwrap()];
    assert_eq!(kept(&o, bf16.clone()), "bf16");
    o.flag("--kv-dtype", "bf16".into()).unwrap();
    assert_eq!(kept(&o, Pins::default()), "fp8");
    o.dtypes.clear();
    o.flag("--kv-dtype", "fp8".into()).unwrap();
    assert_eq!((kept(&o, bf16), kept(&o, Pins::default())), ("bf16", "fp8"));
    assert!(o.flag("--head-dtype", "bogus".into()).is_none());
    assert!(o.flag("--head-dtype", "int4".into()).is_none());
    o.flag("--head-dtype", "int4_g32".into()).unwrap();
    assert_eq!(o.head_dtype.as_deref(), Some("int4_g32"));
    let base = Pins::all(BF16_FORM).pin("*.down", BF16_FORM);
    let pinned = |pins| {
        Some(Recipe {
            pins,
            ..Recipe::default()
        })
    };
    o.lower = pinned(Pins::all(F32_FORM).kept(BF16_FORM));
    let m = lowering(&o, Some(base.clone()));
    assert_eq!((m.pins.weights.name(), m.pins.named.len()), ("bf16", 1));
    assert_eq!(m.pins.kept.name(), "fp8");
    o.kv_dtype = None;
    let r = lowering(&o, Some(base.clone()));
    assert!(r.pins.kept.name() == "bf16" && r.pins.named.len() == 1 && r.pins.is_native());
    (o.lower, o.lower_kept) = (Some(Recipe::default()), Some(F32_FORM));
    let p = lowering(&o, Some(Pins::all(BF16_FORM).kept(BF16_FORM)));
    assert_eq!(p.pins.kept.name(), "f32");
    (o.lower_kept, o.lower) = (None, pinned(Pins::all(F32_FORM).activations(F32_FORM)));
    let f = lowering(&o, Some(base));
    assert!(!f.pins.is_native() && f.pins.activations.name() == "f32");
    assert!(o.flag("--task", "paint".into()).is_none());
    assert!(matches!(pick(&o).map(|e| &e.pick), Ok(Pick::Plain)));
    o.flag("--draft", "d".into()).unwrap();
    assert!(matches!(pick(&o).map(|e| &e.pick), Ok(Pick::Given(_))));
    assert!(o.flag("--mtp", "0".into()).is_none());
    o.flag("--mtp", "2".into()).unwrap();
    assert!(matches!(pick(&o).map(|e| e.pick), Ok(Pick::Given(f)) if f.len() == 2));
    o.flag("--task", "image".into()).unwrap();
    assert!(pick(&o).is_err());
    for (s, m, c, want) in [
        (1, false, Some((128, 8)), false),
        (4, false, None, false),
        (4, false, Some((8, 8)), false),
        (4, true, Some((128, 8)), false),
        (4, false, Some((128, 8)), true),
    ] {
        assert_eq!(super::draft::auto_batch_adaptive(s, m, c), want);
    }
    let (model, d) = (
        std::path::Path::new("/models/qwen"),
        std::path::Path::new("/d"),
    );
    assert_eq!(super::draft::draft_path(Some("auto"), model), model);
    assert_eq!(super::draft::draft_path(Some("/d"), model), d);
    let mut page = Options::default();
    assert!(page.flag("--kv-cache-tokens", "0".into()).is_none());
    assert!(page.flag("--kv-cache-tokens", "1024".into()).is_some());
    let pr = lowering(&page, None);
    assert_eq!((pr.kept.name(), pr.kept_rows), ("paged", Some(1024)));
}

#[test]
fn dtypes_fold() {
    let mut lower = Recipe::default();
    lower.dtype.push(Dtype::parse("@kept=bf16").unwrap());
    let mut opts = Options::default();
    opts.lower.replace(lower);
    for flag in [
        "@kept=fp8",
        "@norm=f32",
        ":operand=bf16",
        "*.down@sum=fp8",
        "layer.*@norm=bf16",
        "layer.0,2.attention@kept=bf16",
        "layer.1-26@matmul:operand=bf16",
        "layer.0@sum=bf16",
    ] {
        assert!(opts.flag("--dtype", flag.into()).is_some(), "{flag}");
    }
    let recipe = lowering(&opts, None);
    let norm = recipe.pins.site_form(Site::Norm).map(|f| f.name());
    assert_eq!((recipe.pins.kept.name(), norm), ("fp8", Some("f32")));
    assert_eq!(recipe.sums.named, [("*.down".into(), DType::Fp8)]);
    assert_eq!(recipe.sums.spots, [("layer.0".into(), DType::Bf16)]);
    assert_eq!(recipe.compute, Compute::Bf16);
    let l0 = recipe.pins.at("layer.0.attention");
    assert_eq!(l0.site_form(Site::Norm).map(|f| f.name()), Some("bf16"));
    assert_eq!(
        (
            l0.kept.name(),
            recipe.pins.at("layer.1.attention").kept.name()
        ),
        ("bf16", "fp8")
    );
    assert!(recipe.scoped.len() == 1 && recipe.scoped[0].at == "layer.1-26");
    assert_eq!(recipe.scoped[0].compute, Some(Compute::Bf16));
    for bad in [
        "@sum=u8",
        "@nowhere=bf16",
        "a.*@norm=bf16",
        "layer.0@output=bf16",
        "layer.0@activation=native",
        "layer.0@kept=native",
        "@kept",
    ] {
        assert!(opts.flag("--dtype", bad.into()).is_none(), "{bad}");
    }
    assert!(recipe.pins.is_native() && !recipe.pins.is_native_kept());
    let mut kv = Options::default();
    assert!(lowering(&kv, None).pins.is_native_kept());
    let set = |o: &mut Options, k, v: &str| o.flag(k, v.into()).is_some();
    assert!(
        set(&mut opts, "--dtype", "@activation=f32") && !lowering(&opts, None).pins.is_native()
    );
    assert!(set(&mut opts, "--dtype", "@activation=native"));
    assert!(set(&mut opts, "--dtype", "@kept=native"));
    let nat = lowering(&opts, None);
    assert!(nat.pins.is_native() && nat.pins.is_native_kept());
    let json = serde_json::to_string(&nat.pins).unwrap();
    assert_eq!(serde_json::from_str::<Pins>(&json).unwrap(), nat.pins);
    assert!(set(&mut kv, "--kv-dtype", "native") && lowering(&kv, None).pins.is_native_kept());
    assert!(set(&mut kv, "--kv-dtype", "f32") && !lowering(&kv, None).pins.is_native_kept());
    assert!(set(&mut opts, "--shape", "p2p_sum:threads=256"));
    assert!(!set(&mut opts, "--shape", "p2p_sum:threads=7"));
    assert!(!set(&mut opts, "--shape", "p2p_sum:lanes=64"));
    let sh = lowering(&opts, None).shape;
    assert_eq!(sh.get("p2p_sum", "threads"), Some(256));
}

fn with_backend(backend: DevicePick) -> Settings {
    Settings {
        backend,
        ..Settings::default()
    }
}

#[test]
fn deep_warm_fails_offline() {
    let mut cfg = mla::Config::glm53_small();
    (cfg.stack.max_seqs, cfg.stack.max_context) = (1, 1024);
    cfg.index.as_mut().unwrap().keep = 512;
    let g = mla::stepper::<mla::RotatedMoe>(&cfg);
    let recipe: Recipe = serde_json::from_str(
        r#"{"scoped":[{"at":"*","barred":["listed","listed_fused","cpu_listed"]}]}"#,
    )
    .unwrap();
    // Ordinary serving skips deep warm and emits phase progress.
    let (open, starts) = (Arc::new(Open::default()), Arc::new(Mutex::new(Vec::new())));
    let warm = Arc::new(Mutex::new((0u64, 0u64)));
    struct Spy(Arc<Mutex<Vec<String>>>, Arc<Mutex<(u64, u64)>>);
    impl Report for Spy {
        fn report(&self, e: &Event) {
            if e.state == State::Start {
                self.0.lock().unwrap().push(e.name.to_string());
            } else if e.state == State::Done && &*e.name == "warm plans" {
                *self.1.lock().unwrap() = (e.done, e.total.unwrap_or(0));
            }
        }
    }
    let spy = Arc::new(Spy(starts.clone(), warm.clone()));
    let opts = Options {
        slots: 1,
        max_batch_rows: Some(4),
        progress: Progress::new(open.clone()).also(spy),
        ..Options::default()
    };
    let host = with_backend(DevicePick::Host);
    let mut serving = Engine::open(g.clone(), 1024, &recipe, &host).unwrap();
    check_lowering(&opts, &mut serving, None).unwrap();
    assert!(open.steps().is_empty());
    let got: Vec<String> = starts.lock().unwrap().clone();
    assert_eq!(
        got,
        [
            "check lowering",
            "warm plans",
            "warm prefill 4",
            "warm decode 1"
        ]
    );
    assert_eq!(*warm.lock().unwrap(), (2, 2));

    // Shallow warm passes while deep warm fails offline checks.
    let _session = tessera_engine::check::start("sm_121").unwrap();
    let cuda = with_backend(DevicePick::Gpu(Backend::Cuda));
    let mut offline = Engine::open(g, 1024, &recipe, &cuda).unwrap();
    offline.warm(4, true).unwrap();
    offline.warm(1, false).unwrap();
    let err = check_lowering(&opts, &mut offline, None).unwrap_err();
    assert!(
        err.contains("phase=prefill") && err.contains("rows=4") && err.contains("context=1024"),
        "{err}"
    );
}

#[test]
fn host_tier_ratio() {
    let mut cfg = mla::Config::glm53_small();
    (cfg.stack.layers, cfg.dense_layers) = (8, 1);
    (cfg.stack.max_seqs, cfg.stack.max_context) = (4, 4096);
    cfg.index.as_mut().unwrap().every = 4;
    let g = mla::stepper::<mla::RotatedMoe>(&cfg);
    let (kv_w, idx_w) = tessera_engine::kept_row_widths(&g);
    let want_kv = 8 * (cfg.latent + cfg.rope) as usize;
    let want_idx = (g.kept.len() - 8) * cfg.index.as_ref().unwrap().dim as usize;
    assert_eq!((kv_w, idx_w), (want_kv, want_idx));

    let _session = tessera_engine::check::start("sm_120").unwrap();
    let cuda = with_backend(DevicePick::Gpu(Backend::Cuda));
    let opts = Options {
        slots: 4,
        max_model_len: 262_144,
        kv_cache_tokens: Some(262_144),
        ..Options::default()
    };
    let mut recipe = Recipe::default();
    super::generate::apply_host_tier(&opts, &cuda, &g, &mut recipe, false);
    let (kv_vram, cap) = recipe.index_rows.expect("host tier split set");
    assert_eq!(cap, 1_048_576);
    assert_eq!(kv_vram, (262_144 * (kv_w + idx_w) - cap * idx_w) / kv_w);
    assert!(kv_vram >= 131_072, "got kv_vram={kv_vram}");

    // Explicit large RAM scales past 2.5x within VRAM budget.
    let fp8 = tessera_engine::form::named("fp8").unwrap();
    let big = Options {
        slots: 32,
        kv_stores: vec!["ram:,size=500G".into()],
        max_batch_rows: Some(2048),
        ..opts
    };
    let mut r_big = Recipe::default();
    r_big.pins = r_big.pins.kept(fp8);
    super::generate::apply_host_tier(&big, &cuda, &g, &mut r_big, false);
    let (kv_b, cap_b) = r_big.index_rows.expect("explicit ram split");
    assert_eq!(cap_b, (262_144 * (kv_w + idx_w) - 16_384 * kv_w) / idx_w);
    assert_eq!(kv_b, 16_384);
    assert!(kv_b * kv_w + cap_b * idx_w <= 262_144 * (kv_w + idx_w));

    // Smaller explicit RAM caps index rows within the budget.
    let small_mb = (500_000 * kv_w).div_ceil(1 << 20);
    let small = Options {
        kv_stores: vec![format!("ram:,size={small_mb}M")],
        ..big
    };
    let mut r_small = Recipe::default();
    r_small.pins = r_small.pins.kept(fp8);
    super::generate::apply_host_tier(&small, &cuda, &g, &mut r_small, false);
    let (kv_s, cap_s) = r_small.index_rows.expect("small ram split");
    assert!(cap_s < cap_b && cap_s >= 262_144 && kv_s > kv_b);

    // Stateful (sliding-ring) graphs skip host-tier VRAM shrinking.
    let mut hcfg = tessera_models::hy4::Config::hy4_small_sparse();
    (hcfg.stack.max_seqs, hcfg.stack.max_context) = (4, 4096);
    let hg = tessera_models::hy4::stepper::<tessera_models::hy4::PlainLatent>(&hcfg);
    let mut r_hy4 = Recipe::default();
    super::generate::apply_host_tier(&small, &cuda, &hg, &mut r_hy4, false);
    assert!(tessera_engine::graph_stateful(&hg) && r_hy4.index_rows.is_none());
}

/// Reopens as `Source::reload` does, over a faux model.
fn reloaded(o: &Options, now: &Recipe) -> (Opened, Recipe, Option<String>) {
    reopen(now, Recipe::default(), |r: &Recipe| opened(o, r)).unwrap()
}

/// Opens a faux model under `r`, as `Source::engine_as` does.
fn opened(o: &Options, r: &Recipe) -> Result<Opened, String> {
    let settings = host();
    let g = stepper::<Norm, Swiglu>(&Config::toy(2, 128));
    let stored: Vec<Weight> = weights(&g, &mut Noise(3))
        .into_iter()
        .map(Weight::Floats)
        .collect();
    let links = o.ranks.rejoin(&settings, r)?;
    let mut engine = o.ranks.open(links, g, 128, (r, &settings))?;
    engine.load(&stored).map_err(|e| e.to_string())?;
    let kv_on = kv_ready(o, &settings, &mut engine, &Progress::default())?;
    Ok((engine, kv_on))
}

#[test]
fn kv_rolls_back() {
    let [lead, other] = pair();
    let paged = Recipe {
        kept: Engine::paged_layout(),
        ..Recipe::default()
    };
    let current = paged.clone();
    let ssd = |rank: u32| {
        let dir = format!("{}-kvrb{rank}", std::process::id());
        vec![format!(
            "ssd:{},size=1M",
            tessera_testkit::scratch(&dir).display()
        )]
    };
    let (mine, theirs) = (ranked(lead, ssd(0)), ranked(other, ssd(1)));
    let follower = std::thread::spawn(move || {
        let ((mut eng, kv_on), now, failed) = reloaded(&theirs, &current);
        eng.follow().unwrap();
        (kv_on, now.kept.page().is_some(), failed.unwrap_or_default())
    });
    // KV stores need paged rows, so every rank rolls back.
    let ((mut eng, kv_on), now, failed) = reloaded(&mine, &paged);
    let failed = failed.unwrap_or_default();
    assert!(kv_on && now.kept.page().is_some() && failed.contains("kv store"));
    eng.dismiss().unwrap();
    let (kv_on, paged, failed) = follower.join().unwrap();
    assert!(kv_on && paged && failed.contains("kv store"), "{failed}");
}

#[test]
fn kv_kinds_differ() {
    let [lead, other] = pair();
    let paged = Recipe {
        kept: Engine::paged_layout(),
        kept_rows: Some(32),
        ..Recipe::default()
    };
    let current = paged.clone();
    // Rank 1 alone would join a host pool round.
    let theirs = ranked(other, vec!["ram:,size=1M".into()]);
    let follower = std::thread::spawn(move || opened(&theirs, &current).map(drop));
    let mine = opened(&ranked(lead, Vec::new()), &paged).map(drop);
    let theirs = follower.join().unwrap();
    for failed in [mine, theirs] {
        let failed = failed.unwrap_err();
        assert!(failed.contains("ranks differ, kinds [0, 2]"), "{failed}");
    }
}

/// Options for `ranks`, with `kv_stores`.
fn ranked(ranks: Ranks, kv_stores: Vec<String>) -> Options {
    Options {
        ranks,
        kv_stores,
        ..Options::default()
    }
}
