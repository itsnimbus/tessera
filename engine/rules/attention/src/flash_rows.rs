//! Ragged flash attention kernel wrapper.

use crate::flash::{BQ, CW, THREADS, WAYS, flash_rows_ir, form_suffix, kv_accepts, stream_floats};
use std::cell::RefCell;
use std::collections::HashMap;
use tessera_codegen::ir::Body;
use tessera_codegen::kept;
use tessera_graph::{Mask, Order};
use tessera_lower::form::Load as Stored;
use tessera_lower::module::{LANES, Target};
use tessera_lower::{
    Attn, Kernel, Launch, Load, Needs, Shape, Source, Step, Tree, load_key, sites,
};

tessera_lower::knob_table! {
    kernel "flash_rows";
    bk = WAYS[0].0 as usize, knob 16..=32;
}

/// Key block size set for ragged `flash_rows` at `rows`.
pub(crate) fn rows_bk(tree: &Tree, rows: usize) -> u32 {
    let target = Target {
        rows: rows as u64,
        chip: &tree.chip,
    };
    Tune::at(&tree.knobs, target).bk() as u32
}

/// Checks ragged flash shape, mask, `bk`, and kept run.
pub(crate) fn check_rows(site: &sites::Attend, bk: u32) -> Result<(), String> {
    let w = site.sizes.width;
    if bk != 16 && bk != 32 {
        return Err(format!("ragged flash bk {bk} must be 16 or 32"));
    }
    if !w.is_multiple_of(16) {
        return Err(format!("ragged head width {w} is not a multiple of 16"));
    }
    if site.sizes.mask != Mask::Causal {
        return Err("ragged flash requires causal mask".into());
    }
    if w > CW as usize {
        return Err(format!("head width {w} exceeds ragged limit {CW}"));
    }
    if bk == 32 && w > 64 && site.sizes.kept.page().is_none() {
        return Err(format!(
            "ragged flash bk {bk} requires width <= 64 or paged kept"
        ));
    }
    // Keys stage a block at a time, in one run.
    let run = site.sizes.kept.run(site.sizes.context);
    if !run.is_multiple_of(bk as usize) {
        return Err(format!("kept run {run} is not a multiple of {bk}"));
    }
    Ok(())
}

type Key = (u32, u32, bool, &'static str, &'static str, &'static str);

thread_local! {
    static TREES: RefCell<HashMap<Key, Body>> = RefCell::new(HashMap::new());
}

/// Scaled query rows over kept keys, by slot and position.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "flash_rows",
    order = Order::PerConfig,
    sizes = self.0.sizes(),
    work = self.0.heads * self.0.queries * self.0.keys.most() * self.0.width * self.passes(),
    needs = rows_needs(&self.0, self.1),
    accepts = rows_accepts,
    emits = rows_emits,
    source = rows_source,
    launches = rows_launches,
    load = rows_load,
    load_key = load_key((self.0.load_key(), self.1)),
)]
pub(crate) struct FlashRows(pub Attn, pub u32);

fn rows_accepts(k: &FlashRows, input: usize, form: &dyn Stored) -> bool {
    kv_accepts(&k.0, input, form)
}

fn rows_emits(k: &FlashRows, form: &dyn Stored) -> bool {
    form.name() == k.0.out_form.name()
}

impl FlashRows {
    fn tree(&self) -> Body {
        let a = &self.0;
        let (w, bk, tiered) = (a.width as u32, self.1, a.kept.page().is_some());
        let key = (
            w,
            bk,
            tiered,
            a.k_form.name(),
            a.v_form.name(),
            a.out_form.name(),
        );
        TREES.with(|t| {
            t.borrow_mut()
                .entry(key)
                .or_insert_with(|| {
                    let mut body = flash_rows_ir(
                        LANES as u32,
                        w,
                        bk,
                        false,
                        tiered,
                        a.k_form,
                        a.v_form,
                        a.out_form,
                    );
                    if !tiered {
                        body.params
                            .retain(|p| !matches!(p.name(), "k_host" | "v_host"));
                    }
                    body
                })
                .clone()
        })
    }

    fn groups(&self) -> usize {
        self.0.heads * self.0.queries.div_ceil(BQ as usize)
    }

    /// Key passes: one a segment, up to a block.
    fn passes(&self) -> usize {
        self.0.segments.min(BQ as usize)
    }
}

/// One launch. A block streams keys once per slot.
fn rows_load(k: &FlashRows, len: usize) -> Option<Load> {
    let a = &k.0;
    let (keys, side) = (a.keys.most() as f64, (a.kv_heads * a.width) as f64);
    let blocks = a.queries.div_ceil(BQ as usize) as f64;
    let passes = k.passes() as f64;
    let k_stream = a.k_form.element_bytes() * keys * side * blocks * passes;
    let v_stream = a.v_form.element_bytes() * keys * side * blocks * passes;
    Some(Load {
        threads: k.groups() * THREADS as usize,
        group: THREADS as usize,
        trips: passes * keys / k.1 as f64,
        trip: k.tree().trip(),
        reads: vec![4.0 * len as f64, k_stream, v_stream],
        written: a.out_form.bytes(len) as f64,
        flight: 16.0,
        ..Load::default()
    })
}

fn rows_source(k: &FlashRows) -> Source {
    let body = kept::attach(k.tree(), k.0.kept);
    let suffix = form_suffix(&k.0);
    let mid = if k.1 == WAYS[0].0 { "" } else { "_k32" };
    let entry = format!("flash_rows_{}{mid}_{}{suffix}", k.0.width, k.0.kept.name());
    Source::named(body, entry)
}

fn rows_launches(k: &FlashRows, step: &Step) -> Vec<Launch> {
    let a = &k.0;
    let mut args = a.rows_args(step);
    args.extend(a.kept_args());
    vec![Launch {
        args,
        shape: Shape::Grid {
            across: k.groups(),
            down: 1,
            threads: THREADS as usize,
        },
    }]
}

/// Q, the K and V slot, P, sums, seen counts.
fn rows_needs(a: &Attn, bk: u32) -> Needs {
    let floats = stream_floats(a.width, bk, false);
    Needs {
        lanes: LANES,
        group_bytes: 4 * floats,
        group_threads: THREADS as usize,
        tile: true,
        ..Needs::default()
    }
}
