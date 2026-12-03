//! MTP drafting, given `--mtp`. DFlash joins when `--draft` is given.

use super::draft::{
    ADAPTIVE, DraftLinks, SPEC_LEN, auto_batch_adaptive, begin, drive_batch, drive_tuned,
    fine_conf, front, impl_spec_batch, impl_spec_run, load_weights, mode_tokens, open_drafter,
    open_engine, open_target, serve, serve_tuned, serving, spec_len, split_links,
};
use super::generate::{VISION_PATH, attach_kv, check_lowering, config_with_vision, resolve_kv};
use super::tune::{Served, Tuner, reopen};
use super::{Entry, Flag, Load, Pick, phase};
use crate::ranks::{Grids, Links};
use crate::start::Options;
use std::sync::Arc;
use std::time::Instant;
use tessera_bundle::mtp::Mtp;
use tessera_bundle::{Bundle, Weights};
use tessera_engine::note;
use tessera_engine::{
    BatchMtp, CostModel, DflyDrafter, DflySpeculate, Drafter, DualSelector, DualSpeculate, Engine,
    Graph, Knobs, MtpDrafter, MtpSpeculate, Pins, Place, PleConfig, Recipe, Settings, SpecLen,
};

super::entry!(Entry {
    task: "generate",
    pick: Pick::Given(&["--mtp"]),
    flags: &[
        Flag {
            name: "--mtp",
            value: "<k>",
            check: |v| v.parse::<usize>().is_ok_and(|depth| depth > 0),
        },
        ADAPTIVE,
        SPEC_LEN,
        Flag::switch("--reuse-prefix"),
        VISION_PATH,
    ],
    open,
});

fn draft_recipe(
    o: &Options,
    pins: tessera_engine::Pins,
    config: &Option<String>,
    share_kept: bool,
) -> tessera_engine::Recipe {
    let mut recipe = o.lower.clone().unwrap_or_default();
    recipe.pins = super::generate::draft_kv_pin(o, pins, false);
    if share_kept && let Some(tokens) = o.kv_cache_tokens {
        recipe.share_kept(tokens);
    }
    let mut recipe = super::generate::dtyped(o, recipe);
    if o.require_favored {
        recipe.require_favored = true;
    }
    if recipe.config.is_none() {
        recipe.config = config.clone();
    }
    recipe
}

fn draft_place(
    o: &Options,
    settings: &Settings,
    ranks: usize,
    grid: Option<Box<dyn tessera_engine::sums::Sum>>,
) -> Place {
    Place::mesh(ranks, o.ranks.parts().to_vec(), settings.gpu().is_some())
        .with_grid(grid)
        .with_moe(o.ranks.moe())
        .with_wire(o.ranks.sum_wire())
}

/// An MTP layer without its target.
pub(super) struct Layer {
    graph: Graph,
    weights: Weights,
    pins: Pins,
    layer: u64,
    /// The target's model config.
    config: Option<String>,
}

impl Layer {
    /// Splits `pair` into its layer and its target.
    pub(super) fn split(pair: Mtp) -> (Self, Bundle) {
        let config = pair.target.config.clone();
        let layer = Self {
            graph: pair.graph,
            weights: pair.weights,
            pins: pair.pins,
            layer: pair.layer,
            config,
        };
        (layer, pair.target)
    }
}

/// Opens an MTP drafter, with `shape` for the flags' knobs.
pub(super) fn open_mtp(
    o: &Options,
    links: Option<DraftLinks>,
    pair: &Layer,
    settings: &Settings,
    shape: Option<&Knobs>,
) -> Result<MtpDrafter, String> {
    let mut recipe = draft_recipe(o, pair.pins.clone(), &pair.config, true);
    if let Some(shape) = shape {
        recipe.shape = shape.clone();
    }
    phase(&o.progress, "mtp", |progress| {
        let mut drafter = phase(progress, "compile", |_| {
            match links {
                Some((sums, grid)) => {
                    let place = draft_place(o, settings, sums.ranks() as usize, grid);
                    MtpDrafter::open_ranked(
                        pair.graph.clone(),
                        o.max_model_len,
                        (&recipe, settings),
                        place,
                        sums,
                    )
                }
                None => MtpDrafter::open(pair.graph.clone(), o.max_model_len, &recipe, settings),
            }
            .map_err(|e| e.to_string())
        })?;
        let count = drafter.weight_count();
        load_weights!(
            drafter,
            pair.weights,
            progress,
            count,
            format!("MTP layer {} weights", pair.layer)
        )?;
        Ok(drafter)
    })
}

impl_spec_run!(DflySpeculate<'_>, MtpSpeculate<'_>, DualSpeculate<'_>);
impl_spec_batch!(BatchMtp<'_>);

fn open_hy4_dfly(load: &Load, settings: Settings, depth: usize) -> Result<(), String> {
    let o = load.options;
    let b = begin(load, &settings, false)?;
    let (target_links, draft_links) = split_links(b.links);
    let (start, rules, manifest) = (b.start, b.rules, b.manifest);
    let at = [o.slots as u64, o.max_model_len as u64];
    let config = config_with_vision(o, &settings);
    let pair = phase(&o.progress, "read model", |_| {
        tessera_bundle::hy4_dfly::load(&o.model, (at, b.steps), depth, &rules, &config, manifest)
            .map_err(|e| e.to_string())
    })?;
    let recipe = draft_recipe(o, pair.pins.clone(), &pair.target.config, false);
    let mut drafter = phase(&o.progress, "dfly", |progress| {
        let mut d = phase(progress, "compile", |_| {
            let (g, len, mask) = (pair.graph.clone(), o.max_model_len, pair.mask_token);
            match draft_links {
                Some((sums, grid)) => {
                    let place = draft_place(o, &settings, sums.ranks() as usize, grid);
                    DflyDrafter::open_ranked(g, len, mask, (&recipe, &settings), place, sums)
                }
                None => DflyDrafter::open(g, len, mask, &recipe, &settings),
            }
            .map_err(|e| e.to_string())
        })?;
        let count = d.weight_count();
        load_weights!(d, pair.weights, progress, count, "DFly2 weights")?;
        Ok(d)
    })?;
    let (mut engine, target, recipe) = open_target(load, target_links, pair.target, &settings)?;
    let seconds = start.elapsed().as_secs_f64();
    note!(
        o.progress,
        "{}: loaded hy4 + dfly (k={}, slots {}) in {seconds:.1} s",
        engine.device(),
        pair.draft_k,
        o.slots,
    );
    check_lowering(o, &mut engine, Some((depth + 1).min(16)))?;
    let served = serving(
        load,
        b.mode,
        &mut engine,
        (target, &recipe),
        &settings,
        false,
    )?;
    let sl = spec_len(load, pair.draft_k, CostModel::mtp(), false, false);
    let mut spec = DflySpeculate::new(&mut engine, &mut drafter)
        .map_err(|e| e.to_string())?
        .with_spec_len(sl);
    if let Some(rows) = o.max_batch_rows {
        spec = spec.with_prefill_chunk(rows);
    }
    serve(load, &settings, served, "dfly", &mut spec)?;
    let _ = engine.dismiss();
    Ok(())
}

/// `batch` with the flags' prefill chunk and prefix reuse.
fn batch_options<'a>(load: &Load, mut batch: BatchMtp<'a>) -> BatchMtp<'a> {
    if let Some(rows) = load.options.max_batch_rows {
        batch = batch.with_prefill_chunk(rows);
    }
    if load.on("--reuse-prefix") {
        batch.reuse();
    }
    batch
}

/// Runs rank 0's job loop or follower loop on `batch`.
fn run_batch_loop(load: &Load, batch: BatchMtp<'_>, served: Served) -> Result<(), String> {
    drive_batch(load, &mut batch_options(load, batch), served)
}

/// A target and MTP layer that `--tune` reopens.
struct Kept<'a> {
    graph: Graph,
    weights: Weights,
    ple: Option<PleConfig>,
    recipe: Recipe,
    layer: &'a Layer,
}

/// A batched MTP decoder over `engine` and `drafter`.
fn mtp_batch<'a>(
    load: &Load,
    engine: &'a mut Engine,
    drafter: &'a mut MtpDrafter,
    cap: usize,
    sl: &SpecLen,
) -> Result<BatchMtp<'a>, String> {
    let knob = engine.knob_reader();
    let batch = BatchMtp::new(engine, drafter, cap)
        .map_err(|e| e.to_string())?
        .with_spec_len(sl.clone())
        .with_knobs(knob);
    Ok(batch_options(load, batch))
}

/// A solo MTP decoder over `engine` and `drafter`.
fn mtp_solo<'a>(
    o: &Options,
    engine: &'a mut Engine,
    drafter: &'a mut MtpDrafter,
    depth: usize,
    sl: &SpecLen,
) -> Result<MtpSpeculate<'a>, String> {
    let mut spec = MtpSpeculate::new(engine, drafter, depth).map_err(|e| e.to_string())?;
    if let Some(rows) = o.max_batch_rows {
        spec = spec.with_prefill_chunk(rows);
    }
    Ok(spec.with_spec_len(sl.clone()))
}

/// Serves MTP decoding, solo or over slots, reopening on apply.
fn serve_mtp(
    load: &Load,
    settings: &Settings,
    (mut engine, mut drafter): (Engine, MtpDrafter),
    (served, tuner): (Served, Option<Arc<Tuner>>),
    (depth, max_decode): (usize, usize),
    mut kept: Option<Kept<'_>>,
) -> Result<(), String> {
    let o = load.options;
    let batched = o.slots > 1;
    let cap = match batched {
        true => load.count("--spec-len", depth).min(depth),
        false => depth,
    };
    let cost = if engine.device().contains("metal") {
        CostModel::mtp_metal()
    } else {
        CostModel::mtp()
    };
    let sl = fine_conf(spec_len(load, cap, cost, true, false));
    if o.ranks.follows() {
        load.ready();
        let followed = match batched {
            true => mtp_batch(load, &mut engine, &mut drafter, cap, &sl)?.follow(),
            false => mtp_solo(o, &mut engine, &mut drafter, depth, &sl)?.follow(),
        };
        return followed.map_err(|e| e.to_string());
    }
    let mut jobs = served.queue(load);
    loop {
        let asked = match batched {
            true => {
                let mut batch = mtp_batch(load, &mut engine, &mut drafter, cap, &sl)?;
                drive_tuned(&mut batch, &mut jobs, tuner.as_deref())?
            }
            false => {
                let mut spec = mtp_solo(o, &mut engine, &mut drafter, depth, &sl)?;
                serve_tuned(settings, &mut jobs, tuner.as_deref(), "mtp", &mut spec)?
            }
        };
        let (Some(asked), Some(tuner), Some(kept)) = (asked, &tuner, &mut kept) else {
            break;
        };
        let start = Instant::now();
        drop(engine);
        drop(drafter);
        let open = |r: &Recipe| {
            let parts = (&kept.graph, &kept.weights, kept.ple.as_ref());
            let mut engine = open_engine(o, None, parts, r, settings)?;
            let mut drafter = open_mtp(o, None, kept.layer, settings, Some(&r.shape))?;
            if attach_kv(o, settings, &mut engine)? && o.slots > 1 {
                attach_mtp_kv(o, settings, &engine, &mut drafter)?;
            }
            warm_mtp(o, &mut drafter, max_decode)?;
            Ok((engine, drafter))
        };
        let (now, err);
        ((engine, drafter), now, err) = reopen(&kept.recipe, asked.recipe, open)?;
        tuner.loaded(&engine, &now, start.elapsed().as_secs_f64(), err);
        kept.recipe = now;
        tuner.attach(&mut engine);
    }
    let _ = engine.dismiss();
    Ok(())
}

/// Warms MTP drafter plans up to `max_rows` at startup.
fn warm_mtp(o: &Options, mtp: &mut MtpDrafter, max_rows: usize) -> Result<(), String> {
    if o.warm || tessera_engine::check::active() {
        phase(&o.progress, "warm mtp", |_| {
            mtp.warm(max_rows).map_err(|e| e.to_string())
        })?;
    }
    Ok(())
}

/// Attaches a companion KV store to the MTP drafter.
fn attach_mtp_kv(
    o: &Options,
    settings: &Settings,
    engine: &Engine,
    drafter: &mut MtpDrafter,
) -> Result<(), String> {
    if engine.host_tier_info().is_some() {
        return Ok(());
    }
    let Some(mut cfg) = resolve_kv(o, settings, engine)? else {
        return Ok(());
    };
    for tier in &mut cfg.tiers {
        match &mut tier.store {
            tessera_engine::kv::StoreKind::Ssd { path, bytes, .. } => {
                path.push("mtp");
                *bytes = (*bytes / 16).max(256 << 20);
            }
            tessera_engine::kv::StoreKind::Ram { bytes } => {
                *bytes = (*bytes / 16).max(64 << 20);
            }
            tessera_engine::kv::StoreKind::Remote { .. } => {}
        }
    }
    drafter
        .set_kv_store(&cfg)
        .map_err(|e| format!("mtp kv store: {e}"))
}

/// Loads an MLA target and its MTP layer, then serves.
fn open(load: &Load, settings: Settings) -> Result<(), String> {
    let o = load.options;
    let depth = load.count("--mtp", 1);
    let manifest = o.manifest();
    if tessera_bundle::hy4_dfly::is_dfly(&o.model, &o.config, manifest) {
        return open_hy4_dfly(load, settings, depth);
    }
    let b = begin(load, &settings, o.slots > 1)?;
    let (target_links, draft_links) = split_links(b.links);
    let (start, rules, manifest) = (b.start, b.rules, b.manifest);
    let at = [o.slots as u64, o.max_model_len as u64];
    let config = config_with_vision(o, &settings);
    let pair = phase(&o.progress, "read model", |_| {
        tessera_bundle::mtp::load(&o.model, (at, b.steps), &rules, &config, manifest)
            .map_err(|e| e.to_string())
    })?;
    let (layer, target) = Layer::split(pair);
    let mut drafter = open_mtp(o, draft_links, &layer, &settings, None)?;
    let (mut engine, mut target, recipe) = open_target(load, target_links, target, &settings)?;
    if attach_kv(o, &settings, &mut engine)? && o.slots > 1 {
        attach_mtp_kv(o, &settings, &engine, &mut drafter)?;
    }
    let seconds = start.elapsed().as_secs_f64();
    note!(
        o.progress,
        "{}: loaded target + mtp (layer {}, depth {depth}, slots {}) in {seconds:.1} s",
        engine.device(),
        layer.layer,
        o.slots,
    );
    let max_decode = (o.slots * (depth + 1)).min(settings.own_rows);
    check_lowering(o, &mut engine, Some(max_decode))?;
    warm_mtp(o, &mut drafter, max_decode)?;
    let batched = o.slots > 1;
    let tuned = load.on("--tune") && !o.ranks.follows();
    let graph = tuned.then(|| target.graph.clone());
    // Single-rank `--tune` keeps weights to reopen on apply.
    let kept = (tuned && o.ranks.alone()).then(|| Kept {
        graph: target.graph.clone(),
        weights: std::mem::replace(&mut target.weights, Weights::Held(Vec::new())),
        ple: target.ple.clone(),
        recipe: recipe.clone(),
        layer: &layer,
    });
    let generate = front(load, b.mode, &engine, target, &settings)?;
    let at = graph.as_ref().map(|g| (g, &recipe));
    let served = Served::reloadable(load, generate, &mut engine, at, batched);
    serve_mtp(
        load,
        &settings,
        (engine, drafter),
        served,
        (depth, max_decode),
        kept,
    )
}

super::entry!(Entry {
    task: "generate",
    pick: Pick::Given(&["--draft", "--mtp"]),
    flags: &[],
    open: open_dual,
});

/// Shares `links`'s sums and grid across target and both drafters.
fn split_dual(links: Option<Links>) -> (Option<Links>, Option<DraftLinks>, Option<DraftLinks>) {
    let Some(([sums, control], grids)) = links else {
        return (None, None, None);
    };
    let [target_sums, dflash_sums, mtp_sums] = Drafter::share_transports(sums);
    let (target_grids, dflash_grid, mtp_grid) = match grids {
        Grids::Sums(grid) => {
            let [g0, g1, g2] = Drafter::share_sums(grid);
            (Grids::Sums(g0), Some(g1), Some(g2))
        }
        other => (other, None, None),
    };
    (
        Some(([target_sums, control], target_grids)),
        Some((dflash_sums, dflash_grid)),
        Some((mtp_sums, mtp_grid)),
    )
}

/// Loads an MLA target with DFlash and MTP drafters.
fn open_dual(load: &Load, settings: Settings) -> Result<(), String> {
    let o = load.options;
    let draft_dir = super::draft::draft_path(load.given("--draft"), &o.model);
    let depth = load.count("--mtp", 1);
    let b = begin(load, &settings, o.slots > 1)?;
    let (target_links, dflash_links, mtp_links) = split_dual(b.links);
    let (start, rules, manifest) = (b.start, b.rules, b.manifest);
    let at_batch = [o.slots as u64, o.max_model_len as u64];
    let config = config_with_vision(o, &settings);
    // Drop each pair before the next, to limit open files.
    let (mut drafter, dflash_block, mut taps) = {
        let pair = phase(&o.progress, "read dflash", |_| {
            tessera_bundle::dflash::load(
                [&o.model, draft_dir],
                (at_batch, b.steps),
                &rules,
                &config,
                manifest,
            )
            .map_err(|e| e.to_string())
        })?;
        let drafter = open_drafter(o, dflash_links, &pair, &settings)?;
        let taps: Vec<u64> = pair.target_layers.iter().map(|&l| l + 1).collect();
        (drafter, pair.block, taps)
    };
    let (mut mtp, mtp_layer) = {
        let pair = phase(&o.progress, "read mtp", |_| {
            tessera_bundle::mtp::load(&o.model, (at_batch, b.steps), &rules, &config, manifest)
                .map_err(|e| e.to_string())
        })?;
        let (layer, _) = Layer::split(pair);
        let mtp = open_mtp(o, mtp_links, &layer, &settings, None)?;
        (mtp, layer.layer)
    };
    taps.push(mtp_layer + 1);
    let combined = phase(&o.progress, "read model", |_| {
        tessera_bundle::load_tapped(
            &o.model, at_batch, &rules, b.steps, &config, manifest, &taps,
        )
        .map_err(|e| e.to_string())
    })?;
    let (mut engine, target, recipe) = open_target(load, target_links, combined, &settings)?;
    if attach_kv(o, &settings, &mut engine)? && o.slots > 1 {
        attach_mtp_kv(o, &settings, &engine, &mut mtp)?;
    }
    let seconds = start.elapsed().as_secs_f64();
    note!(
        o.progress,
        "{}: loaded target + dflash (block {dflash_block}) + mtp (layer {mtp_layer}, depth {depth}, slots {}) in {seconds:.1} s",
        engine.device(),
        o.slots,
    );
    let max_decode = (o.slots * (drafter.draft_k() + 1)).min(settings.own_rows);
    check_lowering(o, &mut engine, Some(max_decode))?;
    super::draft::warm_drafter(o, &engine, &mut drafter)?;
    warm_mtp(o, &mut mtp, max_decode)?;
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
    let d_sl = fine_conf(spec_len(
        load,
        drafter.draft_k(),
        CostModel::dual_dflash(),
        false,
        auto,
    ));
    let m_sl = fine_conf(spec_len(load, depth, CostModel::dual_mtp(), true, auto));
    let selector = DualSelector::new(d_sl, m_sl).with_mode_tokens(mode_tokens(&served.generate));
    if batched {
        let knob = engine.knob_reader();
        let batch = BatchMtp::new_dual(&mut engine, &mut drafter, &mut mtp, depth, selector)
            .map_err(|e| e.to_string())?
            .with_knobs(knob);
        run_batch_loop(load, batch, served)?;
        let _ = engine.dismiss();
        return Ok(());
    }
    let mut spec = DualSpeculate::new(&mut engine, &mut drafter, &mut mtp, depth)
        .map_err(|e| e.to_string())?
        .with_selector(selector);
    if let Some(rows) = o.max_batch_rows {
        spec = spec.with_prefill_chunk(rows);
    }
    serve(load, &settings, served, "dual", &mut spec)?;
    let _ = engine.dismiss();
    Ok(())
}
