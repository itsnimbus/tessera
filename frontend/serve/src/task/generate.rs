//! Text generation, batched over slots and ranks.

use super::intake::{Arrival, Feed, Wake, Waker};
use super::tune::{Asked, Tuner, prepare, reopen};
use super::{Entry, Flag, Load, Pick, phase};
use crate::ranks::Links;
use crate::start::Options;
use std::sync::{Arc, Mutex, mpsc};
use std::time::Instant;
use tessera_bundle::{ChatConfig, Weights};
use tessera_chat::Chat;
use tessera_engine::kv::KvConfig;
use tessera_engine::note;
use tessera_engine::progress::{Progress, Unit};
use tessera_engine::turns::{Seated, Turn};
use tessera_engine::{Batch, Engine, Error, Fair, Graph, Parked, Pins, PleConfig, PleStore};
use tessera_engine::{Recipe, Settings, Steps};
use tessera_tasks::api::{Params, Score, Tune};
use tessera_tasks::scopes::think_limit;
use tessera_tasks::{AudioTower, Generate, Guides, Job, Queued, Steer, VisionTower};
use tessera_tokenize::hf::Hf;

/// Explicit sidecar vision checkpoint path.
pub(super) const VISION_PATH: Flag = Flag::text("--vision-path", "<path>");

super::entry!(Entry {
    task: "generate",
    pick: Pick::Plain,
    flags: &[
        Flag::switch("--guided"),
        Flag::switch("--reuse-prefix"),
        Flag::count("--prefix-marks", "<MiB>"),
        Flag::switch("--tune"),
        Flag::text("--manifest", "<name>"),
        Flag::text("--weight-dtype", "<form>"),
        VISION_PATH,
    ],
    open,
});

/// Whether KV store settings require the paged KV layout.
pub(super) fn wants_paged(o: &Options, settings: &Settings) -> bool {
    if !o.kv_stores.is_empty() {
        return KvConfig::parse_all(&o.kv_stores, o.kv_keep)
            .is_ok_and(|c| !c.disabled && !c.tiers.is_empty());
    }
    settings.gpu().is_some() && !tessera_engine::sizer::platform(settings).integrated
}

/// Whether sparse MLA models should enable the host tier.
pub(super) fn wants_host_tier(o: &Options, settings: &Settings, multi_plain: bool) -> bool {
    if multi_plain || o.kv_cache_tokens.is_none() || settings.gpu().is_none() {
        return false;
    }
    if tessera_engine::sizer::platform(settings).integrated {
        return false;
    }
    if o.kv_stores.is_empty() {
        return true;
    }
    KvConfig::parse_all(&o.kv_stores, o.kv_keep).is_ok_and(|c| {
        !c.disabled
            && c.tiers.len() == 1
            && matches!(c.tiers[0].store, tessera_engine::kv::StoreKind::Ram { .. })
    })
}

/// Default discrete-GPU host RAM tier cap when `--kv-store` is omitted.
const DEFAULT_RAM_CAP: u64 = 64u64 << 30;

/// Explicit single-tier RAM capacity from `--kv-store`, if given.
fn explicit_ram_bytes(o: &Options) -> Option<u64> {
    if o.kv_stores.is_empty() {
        return None;
    }
    let cfg = KvConfig::parse_all(&o.kv_stores, o.kv_keep).ok()?;
    if cfg.disabled || cfg.tiers.len() != 1 {
        return None;
    }
    match cfg.tiers[0].store {
        tessera_engine::kv::StoreKind::Ram { bytes } => Some(bytes),
        _ => None,
    }
}

/// Splits KV and index VRAM using graph row widths.
pub(super) fn apply_host_tier(
    o: &Options,
    settings: &Settings,
    graph: &Graph,
    recipe: &mut Recipe,
    multi_plain: bool,
) {
    if !wants_host_tier(o, settings, multi_plain) || tessera_engine::graph_stateful(graph) {
        return;
    }
    let Some(tokens) = o.kv_cache_tokens else {
        return;
    };
    let full = o.slots.saturating_mul(o.max_model_len);
    if full <= tokens {
        return;
    }
    let (kv_w, idx_w) = tessera_engine::kept_row_widths(graph);
    if kv_w == 0 || idx_w == 0 {
        return;
    }
    let total_w = kv_w.saturating_add(idx_w);
    let budget_w = tokens.saturating_mul(total_w);
    let explicit_ram = explicit_ram_bytes(o);
    let min_kv = match explicit_ram {
        Some(_) => o
            .max_batch_rows
            .unwrap_or(4096)
            .saturating_mul(8)
            .max(o.slots.saturating_mul(512))
            .max(16_384)
            .min(tokens / 2)
            .max(256),
        None => (tokens / 2).max(256),
    };
    let vram_cap = budget_w.saturating_sub(min_kv.saturating_mul(kv_w)) / idx_w;
    let ram_bytes = explicit_ram.unwrap_or(DEFAULT_RAM_CAP);
    let row_bytes = recipe.pins.kept.bytes(kv_w).max(1) as u64;
    let ram_cap = (ram_bytes / row_bytes).min(usize::MAX as u64) as usize;
    // Lowering sizes dense index buffers to at least `max_model_len`.
    let cap = full
        .min(vram_cap)
        .min(ram_cap)
        .max(o.max_model_len)
        .min(full);
    if cap <= tokens {
        return;
    }
    let kv_vram = budget_w.saturating_sub(cap.saturating_mul(idx_w)) / kv_w;
    let kv_vram = kv_vram.max(min_kv).min(tokens);
    recipe.share_index(kv_vram, cap);
}

/// Resolves explicit `--kv-store` flags or default discrete-GPU RAM tier.
pub(super) fn resolve_kv(
    o: &Options,
    settings: &Settings,
    eng: &Engine,
) -> Result<Option<KvConfig>, String> {
    if !o.kv_stores.is_empty() {
        let mut cfg = KvConfig::parse_all(&o.kv_stores, o.kv_keep)?;
        if let Some(n) = o.kv_system_after {
            cfg.system_after = n;
        }
        return Ok((!cfg.disabled && !cfg.tiers.is_empty()).then_some(cfg));
    }
    if settings.gpu().is_none() || eng.integrated() {
        return Ok(None);
    }
    let [total, avail] = tessera_engine::sizer::host();
    let floor = (8u64 << 30).min(total / 4);
    let ranks = eng.rank_count().max(1) as u64;
    let bytes = (avail.saturating_sub(floor) / (2 * ranks)).min(DEFAULT_RAM_CAP);
    if bytes < (256u64 << 20) {
        return Ok(None);
    }
    let mut cfg = KvConfig::default_ram(bytes);
    if let Some(keep) = o.kv_keep {
        cfg.keep = keep;
        cfg.tiers[0].keep = Some(keep);
    }
    if let Some(n) = o.kv_system_after {
        cfg.system_after = n;
    }
    Ok(Some(cfg))
}

/// Attaches the resolved KV store to `eng`. Returns whether active.
pub(super) fn attach_kv(
    o: &Options,
    settings: &Settings,
    eng: &mut Engine,
) -> Result<bool, String> {
    let cfg = resolve_kv(o, settings, eng)?;
    attach(o, cfg, eng)
}

/// Attaches `cfg` to `eng`. Returns whether active.
fn attach(o: &Options, cfg: Option<KvConfig>, eng: &mut Engine) -> Result<bool, String> {
    let explicit = !o.kv_stores.is_empty();
    let Some(cfg) = cfg else {
        return Ok(false);
    };
    match eng.set_kv_store(&cfg) {
        Ok(()) => {
            if !o.ranks.follows() {
                if let Some((vram, host, cap)) = eng.host_tier_info() {
                    note!(
                        o.progress,
                        "kv host tier: {vram} vram + {host} pinned host ({cap} active tokens)"
                    );
                } else {
                    note!(o.progress, "kv store: {}", cfg.describe());
                }
            }
            Ok(true)
        }
        Err(Error::Stateful) if !explicit => Ok(false),
        Err(e) => Err(format!("kv store: {e}")),
    }
}

/// Applies any `--kv-dtype` override to `pins`.
pub(super) fn kv_pin(options: &Options, pins: Pins) -> Pins {
    match options
        .kv_dtype
        .as_deref()
        .and_then(tessera_engine::form::named)
    {
        Some(form) => pins.kept(form),
        None => pins,
    }
}

/// Builds a drafter recipe, keeping model-pinned BF16 KV.
pub(super) fn draft_recipe(o: &Options, pins: Pins, mut base: Recipe) -> Recipe {
    let keep = pins.kept.name() == "bf16";
    base.pins = match o.kv_dtype.as_deref() {
        Some("fp8" | "int4") if keep => pins,
        Some("int4") => pins.kept(tessera_engine::form::FP8_FORM),
        _ => kv_pin(o, pins),
    };
    let mut r = dtyped(o, base);
    if keep {
        tessera_engine::keep_bf16_kept(&mut r);
    }
    r
}

/// Folds the recipe's dtype and shape rules, then the flags'.
pub(super) fn dtyped(options: &Options, mut recipe: Recipe) -> Recipe {
    let filed = options.lower.iter().flat_map(|r| r.dtype.iter());
    recipe.dtype = filed.chain(&options.dtypes).cloned().collect();
    recipe.shape = options.knobs();
    recipe.settle();
    recipe
}

/// The lowering choices, with the model's pins by default.
pub(crate) fn lowering(options: &Options, pins: Option<Pins>) -> Recipe {
    let mut recipe = options.lower.clone().unwrap_or_default();
    let base = pins.unwrap_or_else(|| Pins::all(tessera_engine::form::BF16_FORM));
    if recipe.pins == Pins::default() {
        recipe.pins = base;
    } else if recipe.pins.weights.name() == "f32" && recipe.pins.named.is_empty() {
        // Keep checkpoint weight forms when recipe overrides float pins.
        let over = recipe.pins;
        recipe.pins = base;
        if over.activations.name() != "f32" {
            recipe.pins = recipe.pins.activations(over.activations);
        }
        if over.kept.name() != "f32" {
            recipe.pins = recipe.pins.kept(over.kept);
        }
        if over.outputs.name() != "f32" {
            recipe.pins = recipe.pins.outputs(over.outputs);
        }
        for (site, form) in over.sites {
            recipe.pins = recipe.pins.site(site, form);
        }
        recipe.pins.spots.extend(over.spots);
    }
    recipe.pins = kv_pin(options, recipe.pins);
    if let Some(tokens) = options.kv_cache_tokens {
        recipe.share_kept(tokens);
    }
    if options.require_favored {
        recipe.require_favored = true;
    }
    dtyped(options, recipe)
}

/// Loads optional user weight-name rules from `settings`.
pub(super) fn user_rules(settings: &Settings) -> Result<Vec<tessera_bundle::names::Rule>, String> {
    match &settings.names {
        Some(path) => std::fs::read_to_string(path)
            .map_err(|e| e.to_string())
            .and_then(|text| tessera_bundle::names::rules(&text).map_err(|e| e.to_string())),
        None => Ok(Vec::new()),
    }
}

/// Distinct prefill row buckets to warm at boot, largest first.
pub(crate) fn warm_prefill_rows(chunk: usize) -> Vec<usize> {
    if chunk <= 1 {
        return Vec::new();
    }
    let mut rows = vec![chunk];
    for r in [1024, 512, 256, 128, 64, 48, 32] {
        if r < chunk && !rows.contains(&r) {
            rows.push(r);
        }
    }
    rows
}

/// Distinct decode row buckets to warm at boot.
pub(crate) fn warm_rows(slots: usize, extra_rows: Option<usize>) -> Vec<usize> {
    let mut rows = vec![1];
    let mut n = 2usize;
    while n < slots {
        rows.push(n);
        n = n.saturating_mul(2);
    }
    if slots > 1 {
        rows.push(slots);
    }
    if let Some(extra) = extra_rows.filter(|&r| r > 1) {
        let mut r = 2usize;
        while r <= extra {
            if !rows.contains(&r) {
                rows.push(r);
            }
            r += if r < 8 {
                1
            } else if r < 16 {
                2
            } else if r < 24 {
                4
            } else {
                8
            };
        }
        let top = if extra <= 24 {
            extra
        } else {
            extra.div_ceil(8) * 8
        };
        if !rows.contains(&top) {
            rows.push(top);
        }
    }
    rows
}

/// Propagates warm errors during offline checks, else warns.
fn warm_bucket(
    checking: bool,
    show: bool,
    phase: &str,
    rows: usize,
    context: usize,
    res: Result<(), tessera_engine::Error>,
) -> Result<(), String> {
    let Err(e) = res else {
        return Ok(());
    };
    if checking {
        return Err(format!(
            "offline warm failed (phase={phase}, rows={rows}, context={context}): {e}"
        ));
    }
    if show {
        match phase {
            "prefill" => eprintln!("warning: prefill warm failed: {e}"),
            _ => eprintln!("warning: decode warm ({rows}) failed: {e}"),
        }
    }
    Ok(())
}

/// Waits for every rank to finish loading, if ranked.
pub(super) fn ready_ranks(o: &Options, engine: &mut Engine, p: &Progress) -> Result<(), String> {
    if o.ranks.alone() {
        return engine.ready().map_err(|e| e.to_string());
    }
    phase(p, "sync ranks", |_| {
        engine.ready().map_err(|e| e.to_string())
    })
}

/// An engine, and whether its KV store attached.
pub(super) type Opened = (Engine, bool);

/// Attaches any KV store, then syncs ranks. Gives whether attached.
pub(super) fn kv_ready(
    o: &Options,
    settings: &Settings,
    engine: &mut Engine,
    p: &Progress,
) -> Result<bool, String> {
    let cfg = resolve_kv(o, settings, engine)?;
    let cfg = kv_agreed(o, cfg, engine)?;
    let attached = attach(o, cfg, engine);
    // Each rank hears every verdict before the sync.
    let mine = attached.as_ref().map(drop).map_err(String::clone);
    engine.agree(mine).map_err(|e| e.to_string())??;
    ready_ranks(o, engine, p)?;
    attached
}

/// `cfg` if ranks attach alike. Else none, or an error.
fn kv_agreed(
    o: &Options,
    cfg: Option<KvConfig>,
    engine: &mut Engine,
) -> Result<Option<KvConfig>, String> {
    // Kinds: 0 none, 1 store, 2 host pool.
    let kind = cfg
        .as_ref()
        .map_or(0, |c| 1 + u8::from(engine.pool_pages(c).is_some()));
    let said = engine.exchange(&[kind, u8::from(!o.kv_stores.is_empty())]);
    let said = said.map_err(|e| e.to_string())?;
    let kinds: Vec<u8> = said
        .iter()
        .map(|m| m.first().copied().unwrap_or(0))
        .collect();
    if kinds.iter().all(|&k| k == kind) {
        return Ok(cfg);
    }
    if said.iter().any(|m| m.get(1) == Some(&1)) {
        return Err(format!("kv store: ranks differ, kinds {kinds:?}"));
    }
    if !o.ranks.follows() {
        let p = &o.progress;
        note!(p, "kv store: ranks differ, kinds {kinds:?}: attaching none");
    }
    Ok(None)
}

/// Reports lowering on rank 0 and warms plans.
pub(super) fn check_lowering(
    o: &Options,
    engine: &mut Engine,
    extra_rows: Option<usize>,
) -> Result<(), String> {
    let show = !o.ranks.follows();
    let checking = tessera_engine::check::active();
    if !(o.warm || checking || o.explain_lowering || o.require_fast_path) {
        return Ok(());
    }
    let chunk = engine.chunk(o.max_batch_rows);
    if show {
        let fell = phase(&o.progress, "check lowering", |_| {
            let mut fell = false;
            match engine.lowering_report(1) {
                Ok(report) => {
                    fell |= report.has_fallbacks();
                    if let Some(text) = report.notice(o.explain_lowering, "--explain-lowering") {
                        o.progress.note(&text);
                    }
                }
                Err(e) if checking => {
                    return Err(format!(
                        "offline lowering failed (phase=decode, rows=1, context=1): {e}"
                    ));
                }
                Err(e) => note!(o.progress, "warning: lowering report failed: {e}"),
            }
            if o.explain_lowering
                && let Some(rows) = extra_rows
                && rows > 1
                && let Ok(report) = engine.lowering_report(rows)
            {
                o.progress.note(&report.format(12));
            }
            // A prefill step off the fast path runs far slower.
            match engine.prefill_report(chunk) {
                Ok(_) if chunk == 1 => {}
                Ok(report) => {
                    fell |= report.has_fallbacks();
                    if let Some(text) = report.notice(o.explain_lowering, "--explain-lowering") {
                        o.progress.note(&text);
                    }
                }
                Err(e) if checking => {
                    return Err(format!(
                        "offline lowering failed (phase=prefill, rows={chunk}, context={chunk}): {e}"
                    ));
                }
                Err(e) => note!(o.progress, "warning: prefill lowering report failed: {e}"),
            }
            Ok(fell)
        })?;
        if fell && o.require_fast_path {
            return Err("lowering fell off fast path and --require-fast-path is set".into());
        }
    }
    let decode = warm_rows(o.slots, extra_rows);
    let mut buckets = Vec::new();
    for r in warm_prefill_rows(chunk) {
        buckets.push(("prefill", r, true, r));
    }
    for &rows in &decode {
        buckets.push(("decode", rows, false, 1));
    }
    if checking {
        let deep = engine.context().min(chunk.saturating_mul(2).max(4096));
        if deep > chunk {
            buckets.push(("prefill", chunk, true, deep));
            for &rows in &decode {
                buckets.push(("decode", rows, false, deep));
            }
        }
    }
    let warming = (o.progress).step("warm plans", Unit::Items, Some(buckets.len() as u64));
    let inner = warming.progress();
    engine.building(inner.clone());
    match engine.prebuild(buckets.iter().map(|&(_, r, p, c)| (r, p, c))) {
        Err(e) if checking => return Err(format!("offline kernel build failed: {e}")),
        Err(e) if show => note!(o.progress, "warning: kernel build failed: {e}"),
        _ => {}
    }
    for (kind, rows, prefill, context) in buckets {
        let label = format!("warm {kind} {rows}");
        phase(&inner, label, |at| {
            engine.building(at.clone());
            warm_bucket(
                checking,
                show,
                kind,
                rows,
                context,
                engine.warm_at(rows, prefill, context),
            )
        })?;
        warming.advance(1);
    }
    warming.finish();
    engine.building(o.progress.root());
    Ok(())
}

/// The chat template and reply parser `config` declares.
pub(super) fn chat(
    config: Option<&ChatConfig>,
    o: &Options,
    tokenizer: &Hf,
) -> Result<Chat, String> {
    let chat = match config {
        Some(c) => Chat::from_config(&c.dir, &c.text).map_err(|e| e.to_string())?,
        None => Chat::default(),
    };
    if let Some(effort) = o.default_effort.as_deref() {
        let bad = format!("--default-reasoning-effort {effort}");
        chat.check_effort(effort)
            .map_err(|e| format!("{bad}: {e}"))?;
    }
    if let Some(budget) = o.default_thinking_budget {
        let params = Params {
            thinking_budget: Some(budget),
            ..Params::default()
        };
        think_limit(chat.response.as_ref(), tokenizer, &params)
            .map_err(|e| format!("--default-thinking-budget {budget}: {e}"))?;
    }
    Ok(chat)
}

/// Guides under `--guided`, sized by the engine's mask port.
pub(super) fn guides(
    load: &Load,
    engine: &Engine,
    tokenizer: &Hf,
    stop: &[u32],
) -> Result<Option<Arc<dyn Guides>>, String> {
    match (load.on("--guided"), engine.words()) {
        (false, _) => Ok(None),
        (true, None) => Err("the model has no mask port".into()),
        (true, Some(words)) => phase(&load.options.progress, "guides", |_| {
            tessera_tasks::guides(tokenizer, stop, words)
                .map(Some)
                .map_err(|e| e.to_string())
        }),
    }
}

/// Notifies `Wake` when dropped so closing the queue wakes `pull`.
struct WakeGuard(Wake);

impl Drop for WakeGuard {
    fn drop(&mut self) {
        self.0.notify();
    }
}

/// Fills the slot, giving the job queue. Jobs tell `waker`.
pub(super) fn seated(
    load: &Load,
    generate: Generate,
    score: bool,
    waker: Waker,
    tune: Option<Arc<dyn Tune>>,
) -> Feed<Job> {
    let generate = Arc::new(generate);
    let (queue, jobs) = mpsc::channel::<Job>();
    let (sent, feed) = match waker {
        Waker::Seat(s) => {
            if let Some(asks) = &load.asks {
                let nudge = s.clone();
                asks.on_empty(move || nudge.nudge());
            }
            let sent = Some(Box::new(move || s.asked()) as Box<dyn Fn() + Send + Sync>);
            (sent, Feed::new(jobs, Box::new(Arrival::default())))
        }
        Waker::Feed(wake) => {
            if let Some(asks) = &load.asks {
                let flush = wake.clone();
                asks.on_empty(move || flush.notify());
            }
            let guard = WakeGuard(wake.clone());
            let sent = Some(Box::new(move || guard.0.notify()) as Box<dyn Fn() + Send + Sync>);
            (
                sent,
                Feed::with_wake(jobs, Box::new(Arrival::default()), wake),
            )
        }
    };
    let queued = Arc::new(Queued {
        generate: generate.clone(),
        jobs: Mutex::new(queue),
        sent,
    });
    load.fill(generate.clone(), |m| {
        m.chat = Some(generate);
        m.generator = Some(queued.clone());
        m.score = score.then_some(queued as Arc<dyn Score>);
        m.tune = tune;
    });
    feed
}

/// A model's graph and weights, kept for each reload.
struct Source<'a> {
    o: &'a Options,
    graph: Graph,
    weights: Weights,
    recipe: Recipe,
    settings: Settings,
    ple: Option<PleConfig>,
}

impl Source<'_> {
    /// Opens the engine and loads every weight. Gives `kv_ready`'s flag.
    fn engine(&self, links: Option<Links>, p: &Progress) -> Result<Opened, String> {
        self.engine_as(&self.recipe, links, p)
    }

    /// As `engine`, under `recipe`. Checks `--prefix-marks`, so retunes roll back.
    fn engine_as(
        &self,
        recipe: &Recipe,
        links: Option<Links>,
        progress: &Progress,
    ) -> Result<Opened, String> {
        let o = self.o;
        let at = (recipe, &self.settings);
        let count = self.graph.weights.len() as u32;
        let mut engine = phase(progress, "compile", |_| {
            o.ranks.open(links, self.graph.clone(), o.max_model_len, at)
        })?;
        engine.building(progress.root());
        if let Some(ple) = self.ple.clone() {
            let mut store = PleStore::open(ple).map_err(|e| format!("ple store: {e}"))?;
            if !engine.device().contains("sizing") {
                let _ = store.prewarm_direct();
            }
            engine.set_ple(store);
        }
        let shares: Vec<_> = (0..count).map(|at| engine.share(at)).collect();
        let shares = |at: u32| shares[at as usize];
        let take = |at, w: &_| engine.load_weight(at, w);
        let loading = (self.weights).each_counted(progress, count, shares, take);
        loading.map_err(|e| e.to_string())?;
        // Any rank's KV failure fails every rank's sync.
        let kv_on = kv_ready(o, &self.settings, &mut engine, progress)?;
        let reuse = o.given.contains_key("--reuse-prefix") || kv_on;
        if o.given.contains_key("--prefix-marks") && !(reuse && engine.marks_fit()) {
            return Err("--prefix-marks needs --reuse-prefix and dense one-rank state".into());
        }
        Ok((engine, kv_on))
    }

    /// Opens under `recipe` over fresh links, else under the last.
    fn reload(&self, recipe: Recipe) -> Result<(Opened, Recipe, Option<String>), String> {
        let o = self.o;
        // A rank that fails drops its links, failing every rank.
        let open = |r: &Recipe| {
            let links = o.ranks.rejoin(&self.settings, r)?;
            self.engine_as(r, links, &Progress::default())
        };
        reopen(&self.recipe, recipe, open)
    }

    /// Waits for room, loads, and tells the seat the cost.
    fn enter(&self, seat: &Seated, links: Option<Links>, p: &Progress) -> Result<Opened, String> {
        while seat.next() != Turn::Load {}
        for warning in tessera_engine::pressure(&self.settings).warnings() {
            p.note(&warning);
        }
        let start = Instant::now();
        let (engine, kv_on) = self.engine(links, p)?;
        let seconds = start.elapsed().as_secs_f64();
        seat.loaded(engine.bytes(), seconds, engine.memory());
        let name = self.o.name.as_deref().unwrap_or("model");
        note!(p, "{name} on {}: loaded in {seconds:.1} s", engine.device());
        Ok((engine, kv_on))
    }
}

/// Why `serve` stopped stepping.
enum Stopped {
    /// The model must leave the device.
    Left(Parked),
    /// An apply asked for this recipe.
    Retune(Parked, Box<Asked>),
}

/// Steps `batch` until the model must leave or reload.
fn serve(
    mut batch: Batch,
    jobs: &mut Feed<Job>,
    seat: &Seated,
    tuner: Option<&Tuner>,
) -> Result<Stopped, String> {
    let park = |b: Batch| b.park().map_err(|e| e.to_string());
    loop {
        match seat.next() {
            Turn::Step { admit } => batch.admitting(admit),
            Turn::Leave => return Ok(Stopped::Left(park(batch)?)),
            Turn::Load => continue,
        }
        if let Some(recipe) = tuner.and_then(Tuner::take) {
            seat.stepped((false, batch.running()), batch.bytes());
            return Ok(Stopped::Retune(park(batch)?, Box::new(recipe)));
        }
        for (request, sink) in jobs.ready(batch.busy()) {
            batch.submit(request, sink);
        }
        batch.step().map_err(|e| e.to_string())?;
        seat.stepped((batch.busy(), batch.running()), batch.bytes());
    }
}

/// Repacks target weights and head for dtype overrides.
pub(super) fn repack_target(
    load: &Load,
    bundle: tessera_bundle::Bundle,
) -> Result<tessera_bundle::Bundle, String> {
    tessera_bundle::repack_weights(
        bundle,
        load.given("--weight-dtype"),
        load.options.head_dtype.as_deref(),
        load.options.ranks.count(),
    )
    .map_err(|e| e.to_string())
}

/// Model config overrides with any `--vision-path` or `TESSERA_VISION_PATH`.
pub(crate) fn config_with_vision(o: &Options, settings: &Settings) -> tessera_bundle::Overrides {
    let mut config = o.config.clone();
    if let Some(path) = o
        .given
        .get("--vision-path")
        .and_then(|v| v.last())
        .map(std::path::PathBuf::from)
        .or_else(|| settings.vision_path.clone())
    {
        config.set_vision_path(path);
    }
    config
}

/// Opens a multimodal tower on rank 0 when present.
fn open_tower<T, D>(
    o: &Options,
    desc: Option<D>,
    label: &str,
    open: impl FnOnce(D, Settings) -> Result<T, tessera_tasks::Error>,
    settings: &Settings,
) -> Result<Option<Arc<T>>, String> {
    if o.ranks.follows() {
        return Ok(None);
    }
    let Some(d) = desc else { return Ok(None) };
    let t = phase(&o.progress, label, |_| {
        open(d, settings.clone()).map_err(|e| e.to_string())
    })?;
    Ok(Some(Arc::new(t)))
}

pub(crate) type Towers = (Option<Arc<VisionTower>>, Option<Arc<AudioTower>>);

pub(crate) fn open_towers(
    o: &Options,
    v: Option<tessera_bundle::DecoderVision>,
    a: Option<tessera_bundle::DecoderAudio>,
    s: &Settings,
) -> Result<Towers, String> {
    Ok((
        open_tower(o, v, "vision tower", VisionTower::open, s)?,
        open_tower(o, a, "audio encoder", AudioTower::open, s)?,
    ))
}

/// Loads the generator, fills the slot, then steps jobs.
fn open(load: &Load, settings: Settings) -> Result<(), String> {
    let o = load.options;
    let guided = load.on("--guided");
    let links = o.ranks.join(&settings, &o.knobs(), &o.progress)?;
    let rules = user_rules(&settings)?;
    let (slots, context) = (o.slots as u64, o.max_model_len as u64);
    // Ranks keep one entry, as they did before scoring.
    let steps = match (guided, o.ranks.alone()) {
        (true, _) => Steps::Masked,
        (false, true) => Steps::Scored,
        (false, false) => Steps::Plain,
    };
    let at = [slots, context];
    let manifest = load.given("--manifest");
    let config = config_with_vision(o, &settings);
    let module = o.module.as_deref();
    let loaded = phase(&o.progress, "read model", |_| {
        let built =
            module.map(|m| tessera_bundle::load_module(&o.model, at, &rules, &config, manifest, m));
        match built.transpose().map_err(|e| e.to_string())?.flatten() {
            Some(bundle) => Ok(bundle),
            None => tessera_bundle::load_named(&o.model, at, &rules, steps, &config, manifest)
                .map_err(|e| e.to_string()),
        }
    })?;
    let loaded = repack_target(load, loaded)?;
    let scores = loaded.graph.entries.len() > 1;
    let mut recipe = lowering(o, loaded.pins);
    if wants_paged(o, &settings) && recipe.kept.page().is_none() {
        recipe.kept = Engine::paged_layout();
    }
    apply_host_tier(o, &settings, &loaded.graph, &mut recipe, !o.ranks.alone());
    if recipe.config.is_none() {
        recipe.config = loaded.config;
    }
    let mut source = Source {
        o,
        graph: loaded.graph,
        weights: loaded.weights,
        recipe,
        settings: settings.clone(),
        ple: loaded.ple,
    };
    let seat = load.seat();
    let (mut engine, mut kv_on) = source.enter(&seat, links, &o.progress)?;
    check_lowering(o, &mut engine, (o.slots > 1).then(|| o.slots.min(4)))?;
    if o.ranks.follows() {
        load.ready();
        return follow(&mut source, engine);
    }
    let chat = chat(loaded.chat.as_ref(), o, &loaded.tokenizer)?;
    let (vision, audio) = open_towers(o, loaded.vision, loaded.audio, &settings)?;
    let generate = Generate {
        steer: Steer::Guided(guides(load, &engine, &loaded.tokenizer, &loaded.stop)?),
        tokenizer: loaded.tokenizer,
        template: chat.template,
        response: chat.response,
        stop: loaded.stop,
        sampling: true,
        vision,
        audio,
    };
    let tuner = match load.on("--tune") {
        true => {
            let (name, chunk) = (&load.info.name, engine.chunk(o.max_batch_rows));
            let asker = (Waker::Seat(seat.asker()), load.asks.clone());
            let tuner = Tuner::new(name, &engine, &source.graph, chunk, &source.recipe, asker);
            tuner.attach(&mut engine);
            Some(Arc::new(tuner.ranked(!o.ranks.alone()).slots(o.slots)))
        }
        false => None,
    };
    let tune = tuner.clone().map(|t| t as Arc<dyn Tune>);
    let marks = load.count("--prefix-marks", 0).saturating_mul(1 << 20);
    let mut jobs = seated(load, generate, scores, Waker::Seat(seat.asker()), tune);
    let mut parked = Parked::default();
    loop {
        let mut batch = Batch::resumed(&mut engine, Box::new(Fair), parked);
        if let Some(rows) = o.max_batch_rows {
            batch.budget(rows);
        }
        if load.on("--reuse-prefix") || kv_on {
            batch.reuse();
        }
        if marks > 0 {
            batch.mark_prefixes(marks);
        }
        let stopped = serve(batch, &mut jobs, &seat, tuner.as_deref())?;
        let start = Instant::now();
        let stopped = match (stopped, &tuner) {
            (Stopped::Retune(held, asked), Some(tuner)) => match agreed(&mut engine, &asked)? {
                Ok(()) if o.ranks.alone() => {
                    let fast = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        engine.retune(&asked.recipe)
                    }));
                    if matches!(fast, Ok(Ok(true))) {
                        let seconds = start.elapsed().as_secs_f64();
                        tuner.loaded(&engine, &asked.recipe, seconds, None);
                        seat.loaded(engine.bytes(), seconds, engine.memory());
                        source.recipe = asked.recipe;
                        parked = held;
                        continue;
                    }
                    Stopped::Retune(held, asked)
                }
                Ok(()) => Stopped::Retune(held, asked),
                Err(e) => {
                    let seconds = start.elapsed().as_secs_f64();
                    tuner.loaded(&engine, &source.recipe, seconds, Some(e));
                    parked = held;
                    continue;
                }
            },
            (stopped, _) => stopped,
        };
        drop(engine);
        (engine, kv_on) = match (stopped, &tuner) {
            (Stopped::Retune(held, asked), Some(tuner)) => {
                parked = held;
                let (opened, now, failed) = source.reload(asked.recipe)?;
                let (seconds, engine) = (start.elapsed().as_secs_f64(), &opened.0);
                tuner.loaded(engine, &now, seconds, failed);
                seat.loaded(engine.bytes(), seconds, engine.memory());
                source.recipe = now;
                opened
            }
            (Stopped::Left(held) | Stopped::Retune(held, _), _) => {
                parked = held;
                seat.left();
                source.enter(&seat, None, &Progress::default())?
            }
        };
        if let Some(tuner) = &tuner {
            tuner.attach(&mut engine);
        }
    }
}

/// Hands `asked` to the other ranks for their verdict.
fn agreed(engine: &mut Engine, asked: &Asked) -> Result<Result<(), String>, String> {
    engine.tune_ranks(&asked.ask).map_err(|e| e.to_string())?;
    engine.agree(Ok(())).map_err(|e| e.to_string())
}

/// Runs rank 0's launches. Reloads with it on each tune.
fn follow(source: &mut Source, mut engine: Engine) -> Result<(), String> {
    let o = source.o;
    while let Some(ask) = engine.heed().map_err(|e| e.to_string())? {
        let chunk = engine.chunk(o.max_batch_rows);
        let tried = prepare(&engine, &source.recipe, &ask, chunk);
        let mine = tried.as_ref().map(drop).map_err(String::clone);
        let agreed = engine.agree(mine).map_err(|e| e.to_string())?;
        // Any rank's refusal keeps every rank on its recipe.
        let (Ok(recipe), Ok(())) = (tried, agreed) else {
            continue;
        };
        drop(engine);
        let ((opened, _), now, _) = source.reload(recipe)?;
        (engine, source.recipe) = (opened, now);
    }
    Ok(())
}
