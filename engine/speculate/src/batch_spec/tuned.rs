//! Runtime knobs a speculative batch reads as it opens.

use super::admit::Headroom;
use super::mode::Lone;
use super::{BatchCore, BatchMtp, RoundHost};
use tessera_engine_comm::{Reader, Writer};

// Admit headroom rows, then solo mode thresholds.
tessera_lower::knob_table! {
    kernel "spec" as SpecKnobs;
    headroom_rows = Headroom::DEFAULT_ROWS, knob 0..=1_048_576;
    solo_least = Lone::DEFAULT_LEAST, knob 1..=65_536;
    tail_answers = Lone::DEFAULT_NEAR, knob 0..=4_096;
}

/// Reads `kernel:name` from the recipe of the target.
pub(crate) type Knob<'k> = &'k dyn Fn(&str, &str) -> Option<usize>;

impl BatchCore<'_> {
    /// Takes the prefill chunk, KV pool and admit knobs.
    pub(crate) fn tune(&mut self, knob: Knob) {
        if let Some(rows) = knob("batch", "rows") {
            self.prefill_chunk = rows.max(1);
        }
        let percent = |name| knob("kv", name).unwrap_or(200);
        self.pool = [percent("grow_percent"), percent("keep_percent")];
        if let Some(rows) = knob("spec", "headroom_rows") {
            self.admit = Box::new(Headroom { rows });
        }
    }

    /// `pages` grown by `kv:grow_percent`, doubled by default.
    pub(crate) fn grown(&self, pages: usize) -> usize {
        pages * self.pool[0] / 100
    }
}

/// `Lone` with `spec:solo_least` and `spec:tail_answers`.
pub(crate) fn lone(knob: Knob) -> Lone {
    let unset = Lone::default();
    Lone {
        least: knob("spec", "solo_least").unwrap_or(unset.least),
        near: knob("spec", "tail_answers").unwrap_or(unset.near),
    }
}

impl BatchMtp<'_> {
    /// Takes runtime knobs. `--max-batch-rows` goes after.
    pub fn with_knobs(mut self, knob: impl Fn(&str, &str) -> Option<usize>) -> Self {
        self.core.tune(&knob);
        self.mode = lone(&knob);
        self
    }
}

/// Batch knobs rank 0 sends with each round.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Policy {
    pub chunk: usize,
    pub pool: [usize; 2],
    pub lone: Lone,
}

impl Policy {
    /// The knobs `host` runs with on this rank.
    pub(crate) fn of<'a>(host: &mut impl RoundHost<'a>) -> Self {
        let lone = host.lone().map_or_else(Lone::default, |l| *l);
        let core = host.core();
        Self {
            chunk: core.prefill_chunk,
            pool: core.pool,
            lone,
        }
    }

    /// Runs `host` with these knobs.
    pub(crate) fn set<'a>(self, host: &mut impl RoundHost<'a>) {
        if let Some(lone) = host.lone() {
            *lone = self.lone;
        }
        let core = host.core();
        core.prefill_chunk = self.chunk;
        core.pool = self.pool;
    }

    pub(crate) fn encode(&self, w: &mut Writer) {
        let [grow, keep] = self.pool;
        let words = [self.chunk, grow, keep, self.lone.least, self.lone.near];
        w.u64s(&words.map(|v| v as u64));
    }

    pub(crate) fn decode(r: &mut Reader) -> Option<Self> {
        let words = r.u64s()?;
        let &[chunk, grow, keep, least, near] = words.as_slice() else {
            return None;
        };
        let [chunk, grow, keep, least, near] = [chunk, grow, keep, least, near].map(|v| v as usize);
        Some(Self {
            chunk,
            pool: [grow, keep],
            lone: Lone { least, near },
        })
    }
}
