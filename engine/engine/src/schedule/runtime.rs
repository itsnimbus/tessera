//! Knobs the scheduler reads each step, scoped by decoding answers.

use super::{Batch, Seq};
use crate::Engine;
use tessera_lower::module::Target;

tessera_lower::knob_table! {
    kernel "batch" as BatchKnobs;
    // Each step's row budget. Decodes always run, as with `Fair`.
    rows = tessera_engine_settings::FAST_MAX_ROWS, knob 1..=65_536;
    // Prompt rows beside decodes. Reads keep `batch:rows` chunks.
    prefill_rows, knob 1..=65_536, unset;
}

tessera_lower::knob_table! {
    kernel "kv" as KvKnobs;
    // Pool growth, then idle pool size, as percents.
    grow_percent = 200, knob 101..=1_000;
    keep_percent = 200, knob 100..=1_000;
}

impl Engine {
    fn target(&self, decoding: usize) -> Target<'_> {
        Target {
            rows: decoding as u64,
            chip: &self.device.platform.arch,
        }
    }

    /// As `chunk`, while `decoding` answers decode.
    pub(crate) fn chunk_at(&self, asked: Option<usize>, decoding: usize) -> usize {
        let target = self.target(decoding);
        let mut rows = asked.unwrap_or_else(|| BatchKnobs::at(&self.device.knobs, target).rows());
        if self.ring_chunk > 0 {
            rows = rows.min(self.ring_chunk);
        }
        rows.min(self.context).max(1)
    }

    /// The recipe's runtime `kernel:name` while `decoding` answers decode.
    pub fn knob(&self, kernel: &str, name: &str, decoding: usize) -> Option<usize> {
        self.device.knobs.at(kernel, name, &self.target(decoding))
    }

    /// Idle pool size threshold as a percent of minimum pages.
    pub(super) fn keep_percent(&self) -> usize {
        KvKnobs::at(&self.device.knobs, self.target(0)).keep_percent()
    }

    /// As `knob` with no answers decoding, apart from the engine.
    pub fn knob_reader(&self) -> impl Fn(&str, &str) -> Option<usize> + Send + use<> {
        let (knobs, chip) = (self.device.knobs.clone(), self.device.platform.arch.clone());
        move |kernel, name| {
            knobs.at(
                kernel,
                name,
                &Target {
                    rows: 0,
                    chip: &chip,
                },
            )
        }
    }
}

impl Batch<'_> {
    /// Answers that feed one decode row next step.
    pub(super) fn decoding(&self) -> usize {
        let one = |s: &&Seq| !s.prefilling() && s.pending() > 0;
        self.active.iter().filter(one).count()
    }

    /// The row budget, and its `prefill_rows` cap for `Fair`.
    pub(super) fn rows(&self) -> (usize, usize) {
        let decoding = self.decoding();
        let rows = match self.budget {
            Some(rows) => rows,
            None => self.engine.chunk_at(None, decoding),
        };
        let cap = match decoding {
            0 => None,
            _ => BatchKnobs::at(&self.engine.device.knobs, self.engine.target(decoding))
                .prefill_rows(),
        };
        (rows, cap.map_or(rows, |cap| rows.min(decoding + cap)))
    }

    /// `pages` grown by `kv:grow_percent`, doubled by default.
    pub(super) fn grow_percent(&self) -> usize {
        let target = self.engine.target(self.decoding());
        KvKnobs::at(&self.engine.device.knobs, target).grow_percent()
    }
}
