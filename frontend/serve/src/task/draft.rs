//! Generation with a DFlash drafter, when `--draft` is given.

use super::generate::{
    VISION_PATH, apply_host_tier, attach_kv, check_lowering, config_with_vision, guides, lowering,
    open_towers, ready_ranks, repack_target, user_rules, wants_paged,
};
use super::intake::Feed;
use super::tune::{Asked, Served, Tuner};
use super::{Entry, Flag, Load, Pick, phase};
use crate::ranks::{Grids, Links};
use crate::start::Options;
use std::collections::HashMap;
use std::time::Instant;
use tessera_bundle::dflash::DFlash;
use tessera_bundle::{Bundle, Weights};
use tessera_engine::comm::Transport;
use tessera_engine::note;
use tessera_engine::sums::Sum;
use tessera_engine::{
    BatchDFlash, CostModel, Drafter, Engine, Graph, ModeTokens, Place, PleConfig, PleStore, Recipe,
    Request, Settings, Sink, SpecLen, SpecStats, Speculate, Steps,
};
use tessera_tasks::{Generate, Job, Steer};

super::entry!(Entry {
    task: "generate",
    pick: Pick::Given(&["--draft"]),
    flags: &[
        Flag::text("--draft", "<path>"),
        ADAPTIVE,
        SPEC_LEN,
        Flag::switch("--reuse-prefix"),
        VISION_PATH,
    ],
    open,
});

/// Picks the draft length from measured acceptance.
pub(super) const ADAPTIVE: Flag = Flag::switch("--spec-adaptive");

/// A fixed or largest draft length.
pub(super) const SPEC_LEN: Flag = Flag {
    name: "--spec-len",
    value: "<k>",
    check: |v| v.parse::<usize>().is_ok_and(|k| k > 0),
    repeat: false,
};

/// Default adaptive spec length for multi-slot sparse MoE.
pub(super) fn auto_batch_adaptive(
    slots: usize,
    explicit_len: bool,
    moe: Option<(usize, usize)>,
) -> bool {
    slots > 1 && !explicit_len && moe.is_some_and(|(e, k)| k > 0 && k < e)
}

/// The draft-length policy, at most `limit` tokens.
pub(super) fn spec_len(
    load: &Load,
    limit: usize,
    cost: CostModel,
    mtp_seeds: bool,
    auto_adaptive: bool,
) -> SpecLen {
    let cap = load.count("--spec-len", limit).min(limit);
    let adaptive = load.on("--spec-adaptive") || auto_adaptive;
    SpecLen::configured(cap, cost, adaptive, mtp_seeds)
}

/// Opens a ranked target engine and loads its sharded weights.
pub(super) fn open_target(
    load: &Load,
    links: Option<Links>,
    target: Bundle,
    settings: &Settings,
) -> Result<(Engine, Bundle, Recipe), String> {
    let target = repack_target(load, target)?;
    let recipe = target_recipe(load.options, settings, &target);
    let parts = (&target.graph, &target.weights, target.ple.as_ref());
    let engine = open_engine(load.options, links, parts, &recipe, settings)?;
    Ok((engine, target, recipe))
}

/// The recipe a target opens with.
pub(super) fn target_recipe(o: &Options, settings: &Settings, target: &Bundle) -> Recipe {
    let mut recipe = lowering(o, target.pins.clone());
    if wants_paged(o, settings) && recipe.kept.page().is_none() {
        recipe.kept = Engine::paged_layout();
    }
    apply_host_tier(o, settings, &target.graph, &mut recipe, false);
    if recipe.config.is_none() {
        recipe.config = target.config.clone();
    }
    recipe
}

/// A target's graph, weights and host PLE table.
pub(super) type Parts<'a> = (&'a Graph, &'a Weights, Option<&'a PleConfig>);

/// Streams `weights` into `target` using its per-weight shares.
macro_rules! load_weights {
    ($target:expr, $weights:expr, $progress:expr, $count:expr, $label:expr) => {{
        let shares: Vec<_> = (0..$count).map(|at| $target.share(at)).collect();
        $weights
            .each_counted(
                $progress,
                $count,
                |at| shares[at as usize],
                |at, w| $target.load_weight(at, w),
            )
            .map_err(|e| format!("{}: {e}", $label))
    }};
}
pub(super) use load_weights;

/// Opens a target's graph under `recipe` and loads its weights.
pub(super) fn open_engine(
    o: &Options,
    links: Option<Links>,
    (graph, weights, ple): Parts<'_>,
    recipe: &Recipe,
    settings: &Settings,
) -> Result<Engine, String> {
    let count = graph.weights.len() as u32;
    let mut engine = phase(&o.progress, "target", |progress| {
        let mut engine = phase(progress, "compile", |_| {
            o.ranks
                .open(links, graph.clone(), o.max_model_len, (recipe, settings))
        })?;
        if let Some(ple) = ple.cloned() {
            let mut store = PleStore::open(ple).map_err(|e| format!("ple store: {e}"))?;
            if !engine.device().contains("sizing") {
                let _ = store.prewarm_direct();
            }
            engine.set_ple(store);
        }
        load_weights!(engine, weights, progress, count, "target weights")?;
        Ok(engine)
    })?;
    ready_ranks(o, &mut engine, &o.progress)?;
    Ok(engine)
}

/// The timer, links and rules a speculative entry starts with.
pub(super) struct Begin<'a> {
    pub start: Instant,
    pub links: Option<Links>,
    pub rules: Vec<tessera_bundle::names::Rule>,
    pub manifest: Option<&'a str>,
    /// The serving mode that refuses guides, if any.
    pub mode: Option<&'static str>,
    pub steps: Steps,
}

/// Refuses flags speculation cannot honor, then joins the ranks.
pub(super) fn begin<'a>(
    load: &'a Load,
    settings: &Settings,
    refuse_guided: bool,
) -> Result<Begin<'a>, String> {
    if load.on("--prefix-marks") {
        return Err("--prefix-marks does not combine with --draft or --mtp".into());
    }
    let mode = match (refuse_guided, load.options.ranks.alone()) {
        (true, _) => Some("batched speculative decoding"),
        (false, false) => Some("speculative decoding over ranks"),
        (false, true) => None,
    };
    let guided = load.on("--guided");
    if let Some(mode) = mode
        && guided
    {
        return Err(format!("{mode} cannot combine with --guided"));
    }
    let start = Instant::now();
    let links = load
        .options
        .ranks
        .join(settings, &load.options.knobs(), &load.options.progress)?;
    Ok(Begin {
        start,
        links,
        rules: user_rules(settings)?,
        manifest: load.given("--manifest"),
        mode,
        steps: if guided { Steps::Masked } else { Steps::Plain },
    })
}

/// The front for `target`, with guides when serving solo.
pub(super) fn front(
    load: &Load,
    mode: Option<&'static str>,
    engine: &Engine,
    target: Bundle,
    settings: &Settings,
) -> Result<Generate, String> {
    let steer = match mode {
        Some(mode) => Steer::Unguided(mode),
        None => Steer::Guided(guides(load, engine, &target.tokenizer, &target.stop)?),
    };
    let chat = tessera_tasks::open_chat(
        target.chat.as_ref(),
        load.options.default_effort.as_deref(),
        load.options.default_thinking_budget,
        &target.tokenizer,
    )?;
    let (vision, audio) = open_towers(load.options, target.vision, target.audio, settings)?;
    let mut generate = Generate {
        tokenizer: target.tokenizer,
        template: chat.template,
        response: chat.response,
        stop: target.stop,
        steer,
        sampling: true,
        vision,
        audio,
    };
    if !load.options.ranks.follows() {
        let config = target.config.as_deref();
        generate.mark_data(config).map_err(|e| e.to_string())?;
    }
    Ok(generate)
}

/// As `front`. Under `--tune`, rank 0 tunes `engine` at `recipe`.
pub(super) fn serving(
    load: &Load,
    mode: Option<&'static str>,
    engine: &mut Engine,
    (target, recipe): (Bundle, &Recipe),
    settings: &Settings,
    batched: bool,
) -> Result<Served, String> {
    let tuned = load.on("--tune") && !load.options.ranks.follows();
    let graph = tuned.then(|| target.graph.clone());
    let generate = front(load, mode, engine, target, settings)?;
    let at = graph.as_ref().map(|g| (g, recipe));
    Ok(Served::new(load, generate, engine, at, batched))
}

/// Transport, optional sum grid, and link speed for a drafter.
pub(super) type DraftLinks = (
    Box<dyn Transport>,
    Option<Box<dyn Sum>>,
    tessera_frontend_comm::LinkInfo,
);

/// Shares `links`'s sums and grid across target and drafter.
pub(super) fn split_links(links: Option<Links>) -> (Option<Links>, Option<DraftLinks>) {
    let Some(([sums, control], grids, link)) = links else {
        return (None, None);
    };
    let [target_sums, draft_sums] = Drafter::share_transport(sums);
    let (target_grids, draft_grid) = match grids {
        Grids::Sums(grid) => {
            let [g0, g1] = Drafter::share_sum(grid);
            (Grids::Sums(g0), Some(g1))
        }
        other => (other, None),
    };
    (
        Some(([target_sums, control], target_grids, link)),
        Some((draft_sums, draft_grid, link)),
    )
}

/// Warms DFlash drafter plans across solo and batched row buckets.
pub(super) fn warm_drafter(
    o: &Options,
    engine: &Engine,
    drafter: &mut Drafter,
) -> Result<(), String> {
    if !(o.warm || tessera_engine::check::active()) {
        return Ok(());
    }
    phase(&o.progress, "warm drafter", |_| {
        drafter
            .warm(engine.chunk(o.max_batch_rows))
            .map_err(|e| e.to_string())
    })
}

/// Opens a single-rank or TP-sharded drafter and streams its weights.
pub(super) fn open_drafter(
    o: &Options,
    links: Option<DraftLinks>,
    pair: &DFlash,
    settings: &Settings,
) -> Result<Drafter, String> {
    let base = Recipe {
        sums: o.lower.as_ref().map(|r| r.sums.clone()).unwrap_or_default(),
        ..Recipe::default()
    };
    let recipe = super::generate::draft_recipe(o, pair.pins.clone(), base);
    phase(&o.progress, "dflash", |progress| {
        let mut drafter = phase(progress, "compile", |_| {
            match links {
                Some((sums, grid, link)) => {
                    let gpu = settings.gpu().is_some();
                    let place = Place::mesh(sums.ranks() as usize, o.ranks.parts().to_vec(), gpu)
                        .with_link(link.latency, link.rate, link.tag)
                        .with_wire(o.ranks.sum_wire());
                    Drafter::open_ranked(
                        pair.graph.clone(),
                        pair.context,
                        pair.block,
                        pair.mask_token,
                        (&recipe, settings),
                        place,
                        sums,
                        grid,
                    )
                }
                None => Drafter::open(
                    pair.graph.clone(),
                    pair.context,
                    pair.block,
                    pair.mask_token,
                    &recipe,
                    settings,
                ),
            }
            .map_err(|e| e.to_string())
        })?;
        drafter.set_causal(pair.causal);
        let count = drafter.weight_count();
        load_weights!(
            drafter,
            pair.weights,
            progress,
            count,
            "DFlash drafter weights"
        )?;
        Ok(drafter)
    })
}

/// Drives a single-slot speculative decoder loop.
pub(super) trait SpecRun {
    fn generate(
        &mut self,
        request: Request,
        sink: &mut Sink,
    ) -> Result<SpecStats, tessera_engine::Error>;
    fn settle(&mut self) -> Result<(), tessera_engine::Error>;
    fn follow(&mut self) -> Result<(), tessera_engine::Error>;
}

macro_rules! impl_spec_run {
    ($($ty:ty),+ $(,)?) => {$(
        impl $crate::task::draft::SpecRun for $ty {
            fn generate(
                &mut self,
                request: tessera_engine::Request,
                sink: &mut tessera_engine::Sink,
            ) -> Result<tessera_engine::SpecStats, tessera_engine::Error> {
                self.generate(request, sink)
            }
            fn settle(&mut self) -> Result<(), tessera_engine::Error> {
                self.settle()
            }
            fn follow(&mut self) -> Result<(), tessera_engine::Error> {
                self.follow()
            }
        }
    )+};
}
pub(super) use impl_spec_run;

impl_spec_run!(Speculate<'_>);

/// Drives a continuous-batching speculative decoder loop.
pub(crate) trait SpecBatch {
    fn busy(&self) -> bool;
    fn submit(&mut self, request: Request, sink: Sink);
    fn step(&mut self) -> Result<bool, tessera_engine::Error>;
    fn follow(&mut self) -> Result<(), tessera_engine::Error>;
}

macro_rules! impl_spec_batch {
    ($ty:ty) => {
        impl $crate::task::draft::SpecBatch for $ty {
            fn busy(&self) -> bool {
                self.busy()
            }
            fn submit(&mut self, request: tessera_engine::Request, sink: tessera_engine::Sink) {
                self.submit(request, sink);
            }
            fn step(&mut self) -> Result<bool, tessera_engine::Error> {
                self.step()
            }
            fn follow(&mut self) -> Result<(), tessera_engine::Error> {
                self.follow()
            }
        }
    };
}
pub(super) use impl_spec_batch;

impl_spec_batch!(BatchDFlash<'_>);

/// Runs rank 0's job loop or follower loop on `batch`.
pub(crate) fn drive_batch(
    load: &Load,
    batch: &mut impl SpecBatch,
    served: Served,
) -> Result<(), String> {
    if load.options.ranks.follows() {
        load.ready();
        return batch.follow().map_err(|e| e.to_string());
    }
    drive_tuned(batch, &mut served.queue(load), None)?;
    Ok(())
}

/// Steps `batch` until the queue closes or an apply waits.
// A waiting apply pauses intake until running answers finish.
pub(crate) fn drive_tuned(
    batch: &mut impl SpecBatch,
    jobs: &mut Feed<Job>,
    tuner: Option<&Tuner>,
) -> Result<Option<Asked>, String> {
    loop {
        if let Some(tuner) = tuner.filter(|t| t.asked()) {
            if !batch.busy() {
                return Ok(tuner.take());
            }
        } else {
            let Some(started) = jobs.pull(batch.busy()) else {
                return Ok(None);
            };
            let woke = started.is_empty();
            for (request, sink) in started {
                batch.submit(request, sink);
            }
            if woke && !batch.busy() && tuner.is_some_and(Tuner::asked) {
                continue;
            }
        }
        batch.step().map_err(|e| e.to_string())?;
    }
}

/// Collects backtick and tool-call marker tokens for adaptive mode tracking.
pub(super) fn mode_tokens(generate: &Generate) -> ModeTokens {
    let tok = &generate.tokenizer;
    let mut backticks = HashMap::new();
    for id in tok.matching(|t| t.contains('`')) {
        backticks.insert(id, tok.decode(&[id]));
    }
    let mut tool_open = Vec::new();
    let mut tool_close = Vec::new();
    if let Some(resp) = &generate.response {
        let m = resp.markers();
        for s in m.call_open {
            if let Some(id) = tok.id(s.trim()) {
                tool_open.push(id);
            }
        }
        for s in m.call_close {
            if let Some(id) = tok.id(s.trim()) {
                tool_close.push(id);
            }
        }
    }
    tool_open.sort_unstable();
    tool_open.dedup();
    tool_close.sort_unstable();
    tool_close.dedup();
    ModeTokens {
        backticks,
        tool_open,
        tool_close,
    }
}

/// Runs continuous-batching DFlash decoding across many slots.
fn serve_batch(
    load: &Load,
    engine: &mut Engine,
    drafter: &mut Drafter,
    served: Served,
    sl: SpecLen,
    kv_on: bool,
) -> Result<(), String> {
    let adaptive = sl.is_adaptive();
    let knob = engine.knob_reader();
    let mut batch = BatchDFlash::new(engine, drafter)
        .map_err(|e| e.to_string())?
        .with_spec_len(sl)
        .with_knobs(knob);
    if adaptive {
        batch = batch.with_mode_tokens(mode_tokens(&served.generate));
    }
    if let Some(rows) = load.options.max_batch_rows {
        batch = batch.with_prefill_chunk(rows);
    }
    if load.on("--reuse-prefix") || kv_on {
        batch.reuse();
    }
    drive_batch(load, &mut batch, served)?;
    let _ = engine.dismiss();
    Ok(())
}

/// Enables adaptive levels, confidence priors, and zero-draft fallback.
pub(super) fn fine_conf(sl: SpecLen) -> SpecLen {
    if !sl.is_adaptive() {
        return sl;
    }
    sl.with_fine_levels().with_conf_prior().with_allow_zero()
}

/// Resolves `--draft`, mapping `"auto"` to the model directory.
pub(super) fn draft_path<'a>(
    given: Option<&'a str>,
    model: &'a std::path::Path,
) -> &'a std::path::Path {
    match given.unwrap_or_default() {
        "auto" => model,
        other => std::path::Path::new(other),
    }
}

/// Loads a target and DFlash drafter, then answers requests.
fn open(load: &Load, settings: Settings) -> Result<(), String> {
    let o = load.options;
    let draft_dir = draft_path(load.given("--draft"), &o.model);
    let b = begin(load, &settings, o.slots > 1)?;
    let (target_links, draft_links) = split_links(b.links);
    let (start, rules, manifest) = (b.start, b.rules, b.manifest);
    let at = [o.slots as u64, o.max_model_len as u64];
    let config = config_with_vision(o, &settings);
    let pair = phase(&o.progress, "read model", |_| {
        tessera_bundle::dflash::load(
            [&o.model, draft_dir],
            (at, b.steps),
            &rules,
            &config,
            manifest,
        )
        .map_err(|e| e.to_string())
    })?;
    let mut drafter = open_drafter(o, draft_links, &pair, &settings)?;
    let (mut engine, target, recipe) = open_target(load, target_links, pair.target, &settings)?;
    let seconds = start.elapsed().as_secs_f64();
    note!(
        o.progress,
        "{}: loaded target + dflash (block {}, slots {}) in {seconds:.1} s",
        engine.device(),
        pair.block,
        o.slots,
    );
    let kv_on = attach_kv(o, &settings, &mut engine)?;
    let own = recipe
        .shape
        .with_legacy(&settings.legacy_knobs)
        .rank_thresholds()
        .0;
    let max_rows = (o.slots * (pair.draft_k + 1)).min(own);
    check_lowering(o, &mut engine, Some(max_rows))?;
    warm_drafter(o, &engine, &mut drafter)?;
    let batched = o.slots > 1;
    let served = serving(
        load,
        b.mode,
        &mut engine,
        (target, &recipe),
        &settings,
        batched,
    )?;
    let auto = auto_batch_adaptive(
        o.slots,
        load.given("--spec-len").is_some(),
        engine.moe_shape(),
    );
    let sl = fine_conf(spec_len(
        load,
        pair.draft_k,
        CostModel::dual_dflash(),
        false,
        auto,
    ));
    if batched {
        return serve_batch(load, &mut engine, &mut drafter, served, sl, kv_on);
    }
    let mut spec = Speculate::new(&mut engine, &mut drafter)
        .map_err(|e| e.to_string())?
        .with_spec_len(sl);
    if let Some(rows) = o.max_batch_rows {
        spec = spec.with_prefill_chunk(rows);
    }
    serve(load, &settings, served, "dflash", &mut spec)?;
    let _ = engine.dismiss();
    Ok(())
}

/// Serves speculative decode jobs over one target and drafter.
pub(super) fn serve(
    load: &Load,
    settings: &Settings,
    served: Served,
    label: &str,
    spec: &mut impl SpecRun,
) -> Result<(), String> {
    if load.options.ranks.follows() {
        load.ready();
        return spec.follow().map_err(|e| e.to_string());
    }
    serve_tuned(settings, &mut served.queue(load), None, label, spec)?;
    Ok(())
}

/// As `serve`, until an apply waits. Gives its recipe.
pub(super) fn serve_tuned(
    settings: &Settings,
    jobs: &mut Feed<Job>,
    tuner: Option<&Tuner>,
    label: &str,
    spec: &mut impl SpecRun,
) -> Result<Option<Asked>, String> {
    loop {
        if let Some(tuner) = tuner.filter(|t| t.asked()) {
            return Ok(tuner.take());
        }
        let Some(started) = jobs.pull(false) else {
            return Ok(None);
        };
        if started.is_empty() {
            spec.settle().map_err(|e| e.to_string())?;
            continue;
        }
        for (request, mut sink) in started {
            let t0 = Instant::now();
            let stats = spec
                .generate(request, &mut sink)
                .map_err(|e| e.to_string())?;
            if settings.profile.is_some() && stats.steps > 0 {
                let ms = t0.elapsed().as_secs_f64() * 1e3;
                eprintln!(
                    "{label}: {} tok in {} steps ({:.2} tok/step, {:.1} ms/step, {:.1} ms, dflash {}, mtp {}, sw {})",
                    stats.emitted,
                    stats.steps,
                    stats.mean_step(),
                    ms / stats.steps as f64,
                    ms,
                    stats.dflash_steps,
                    stats.mtp_steps,
                    stats.switches,
                );
            }
        }
    }
}
