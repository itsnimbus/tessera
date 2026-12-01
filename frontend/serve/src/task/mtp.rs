//! MTP drafting, given `--mtp`. DFlash joins when `--draft` is given.

use super::draft::{
    ADAPTIVE, DraftLinks, SPEC_LEN, SpecBatch, SpecRun, auto_batch_adaptive, begin, drive_batch,
    fine_conf, front, mode_tokens, open_drafter, open_target, serve, spec_len, split_links,
};
use super::generate::{VISION_PATH, attach_kv, check_lowering, config_with_vision, resolve_kv};
use super::{Entry, Flag, Load, Pick, phase};
use crate::ranks::{Grids, Links};
use crate::start::Options;
use tessera_bundle::mtp::Mtp;
use tessera_engine::{
    BatchMtp, CostModel, DflyDrafter, DflySpeculate, Drafter, DualSelector, DualSpeculate, Engine,
    MtpDrafter, MtpSpeculate, Place, Settings,
};
use tessera_tasks::Generate;

pub static ENTRY: Entry = Entry {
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
};

fn draft_recipe(
    o: &Options,
    pins: tessera_engine::Pins,
    config: &Option<String>,
    share_kept: bool,
) -> tessera_engine::Recipe {
    let mut recipe = o.lower.clone().unwrap_or_default();
    recipe.pins = super::generate::draft_kv_pin(o, pins);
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

/// Opens a single-rank or TP-sharded MTP drafter and loads weights.
pub(super) fn open_mtp(
    o: &Options,
    links: Option<DraftLinks>,
    pair: &Mtp,
    settings: &Settings,
) -> Result<MtpDrafter, String> {
    let recipe = draft_recipe(o, pair.pins.clone(), &pair.target.config, true);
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
        let shares: Vec<_> = (0..count).map(|at| drafter.share(at)).collect();
        let take = |at, w: &_| drafter.load_weight(at, w);
        pair.weights
            .each_counted(progress, count, |at| shares[at as usize], take)
            .map_err(|e| format!("MTP layer {} weights: {e}", pair.layer))?;
        Ok(drafter)
    })
}

impl SpecRun for DflySpeculate<'_> {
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
}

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
            match draft_links {
                Some((sums, grid)) => {
                    let place = draft_place(o, &settings, sums.ranks() as usize, grid);
                    DflyDrafter::open_ranked(
                        pair.graph.clone(),
                        o.max_model_len,
                        pair.mask_token,
                        (&recipe, &settings),
                        place,
                        sums,
                    )
                }
                None => DflyDrafter::open(
                    pair.graph.clone(),
                    o.max_model_len,
                    pair.mask_token,
                    &recipe,
                    &settings,
                ),
            }
            .map_err(|e| e.to_string())
        })?;
        let count = d.weight_count();
        let shares: Vec<_> = (0..count).map(|at| d.share(at)).collect();
        pair.weights
            .each_counted(progress, count, |at| shares[at as usize], |at, w| {
                d.load_weight(at, w)
            })
            .map_err(|e| format!("DFly2 weights: {e}"))?;
        Ok(d)
    })?;
    let (mut engine, target) = open_target(load, target_links, pair.target, &settings)?;
    let seconds = start.elapsed().as_secs_f64();
    eprintln!(
        "{}: loaded hy4 + dfly (k={}, slots {}) in {seconds:.1} s",
        engine.device(),
        pair.draft_k,
        o.slots,
    );
    check_lowering(o, &mut engine, Some((depth + 1).min(16)))?;
    let generate = front(load, b.mode, &engine, target, &settings)?;
    let mut spec = DflySpeculate::new(&mut engine, &mut drafter).map_err(|e| e.to_string())?;
    if let Some(rows) = o.max_batch_rows {
        spec = spec.with_prefill_chunk(rows);
    }
    if o.ranks.follows() {
        load.ready();
        return spec.follow().map_err(|e| e.to_string());
    }
    let sl = spec_len(load, pair.draft_k, CostModel::mtp(), false, false);
    let mut spec = spec.with_spec_len(sl);
    serve(load, &settings, generate, "dfly", &mut spec)?;
    let _ = engine.dismiss();
    Ok(())
}

impl SpecRun for MtpSpeculate<'_> {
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
}

impl SpecRun for DualSpeculate<'_> {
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
}

impl SpecBatch for BatchMtp<'_> {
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

/// Runs rank 0's job loop or follower loop on `batch`.
fn run_batch_loop(load: &Load, mut batch: BatchMtp<'_>, generate: Generate) -> Result<(), String> {
    if let Some(rows) = load.options.max_batch_rows {
        batch = batch.with_prefill_chunk(rows);
    }
    if load.on("--reuse-prefix") {
        batch.reuse();
    }
    drive_batch(load, &mut batch, generate)
}

/// Serves continuous-batching MTP decoding across many slots.
fn serve_batch(
    load: &Load,
    engine: &mut Engine,
    drafter: &mut MtpDrafter,
    generate: Generate,
    depth: usize,
) -> Result<(), String> {
    let cap = load.count("--spec-len", depth).min(depth);
    let cost = if engine.device().contains("metal") {
        CostModel::mtp_metal()
    } else {
        CostModel::mtp()
    };
    let sl = fine_conf(spec_len(load, cap, cost, true, false));
    let knob = engine.knob_reader();
    let batch = BatchMtp::new(engine, drafter, cap)
        .map_err(|e| e.to_string())?
        .with_spec_len(sl)
        .with_knobs(knob);
    run_batch_loop(load, batch, generate)?;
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
    let mut drafter = open_mtp(o, draft_links, &pair, &settings)?;
    let (mut engine, target) = open_target(load, target_links, pair.target, &settings)?;
    if attach_kv(o, &settings, &mut engine)? && o.slots > 1 {
        attach_mtp_kv(o, &settings, &engine, &mut drafter)?;
    }
    let seconds = start.elapsed().as_secs_f64();
    eprintln!(
        "{}: loaded target + mtp (layer {}, depth {depth}, slots {}) in {seconds:.1} s",
        engine.device(),
        pair.layer,
        o.slots,
    );
    let max_decode = (o.slots * (depth + 1)).min(settings.own_rows);
    check_lowering(o, &mut engine, Some(max_decode))?;
    warm_mtp(o, &mut drafter, max_decode)?;
    let generate = front(load, b.mode, &engine, target, &settings)?;
    if o.slots > 1 {
        return serve_batch(load, &mut engine, &mut drafter, generate, depth);
    }
    let is_metal = engine.device().contains("metal");
    let mut spec =
        MtpSpeculate::new(&mut engine, &mut drafter, depth).map_err(|e| e.to_string())?;
    if let Some(rows) = o.max_batch_rows {
        spec = spec.with_prefill_chunk(rows);
    }
    if o.ranks.follows() {
        load.ready();
        return spec.follow().map_err(|e| e.to_string());
    }
    let cost = if is_metal {
        CostModel::mtp_metal()
    } else {
        CostModel::mtp()
    };
    let sl = fine_conf(spec_len(load, depth, cost, true, false));
    let mut spec = spec.with_spec_len(sl);
    serve(load, &settings, generate, "mtp", &mut spec)?;
    let _ = engine.dismiss();
    Ok(())
}

pub static DUAL: Entry = Entry {
    task: "generate",
    pick: Pick::Given(&["--draft", "--mtp"]),
    flags: &[],
    open: open_dual,
};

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
    let draft_dir = std::path::Path::new(load.given("--draft").unwrap_or_default());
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
        let mtp = open_mtp(o, mtp_links, &pair, &settings)?;
        (mtp, pair.layer)
    };
    taps.push(mtp_layer + 1);
    let combined = phase(&o.progress, "read model", |_| {
        tessera_bundle::load_tapped(
            &o.model,
            at_batch,
            &rules,
            b.steps,
            &config,
            manifest,
            &taps,
        )
        .map_err(|e| e.to_string())
    })?;
    let (mut engine, target) = open_target(load, target_links, combined, &settings)?;
    if attach_kv(o, &settings, &mut engine)? && o.slots > 1 {
        attach_mtp_kv(o, &settings, &engine, &mut mtp)?;
    }
    let seconds = start.elapsed().as_secs_f64();
    eprintln!(
        "{}: loaded target + dflash (block {dflash_block}) + mtp (layer {mtp_layer}, depth {depth}, slots {}) in {seconds:.1} s",
        engine.device(),
        o.slots,
    );
    let max_decode = (o.slots * dflash_block).min(settings.own_rows);
    check_lowering(o, &mut engine, Some(max_decode))?;
    super::draft::warm_drafter(o, &engine, &mut drafter)?;
    warm_mtp(o, &mut mtp, max_decode)?;
    let generate = front(load, b.mode, &engine, target, &settings)?;
    let auto = auto_batch_adaptive(
        o.slots,
        load.given("--spec-len").is_some(),
        engine.moe_shape(),
    );
    let d_sl = fine_conf(spec_len(
        load,
        dflash_block - 1,
        CostModel::dual_dflash(),
        false,
        auto,
    ));
    let m_sl = fine_conf(spec_len(load, depth, CostModel::dual_mtp(), true, auto));
    let selector = DualSelector::new(d_sl, m_sl).with_mode_tokens(mode_tokens(&generate));
    if o.slots > 1 {
        let knob = engine.knob_reader();
        let batch = BatchMtp::new_dual(&mut engine, &mut drafter, &mut mtp, depth, selector)
            .map_err(|e| e.to_string())?
            .with_knobs(knob);
        run_batch_loop(load, batch, generate)?;
        let _ = engine.dismiss();
        return Ok(());
    }
    let mut spec =
        DualSpeculate::new(&mut engine, &mut drafter, &mut mtp, depth).map_err(|e| e.to_string())?;
    if let Some(rows) = o.max_batch_rows {
        spec = spec.with_prefill_chunk(rows);
    }
    if o.ranks.follows() {
        load.ready();
        return spec.follow().map_err(|e| e.to_string());
    }
    let mut spec = spec.with_selector(selector);
    serve(load, &settings, generate, "dual", &mut spec)?;
    let _ = engine.dismiss();
    Ok(())
}
