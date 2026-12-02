//! Knobs the scheduler reads each step, scoped by decoding answers.

use super::{Batch, Seq};
use crate::{Engine, Error, Row};
use tessera_engine_hooks::{EXACT_SPLIT_MIN_PROMPT, EXACT_TAIL_SPLIT};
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

    /// Trims near-end prompt rows so a checkpoint lands before `prompt_len`.
    pub(super) fn split_exact_tail(&self, rows: &mut Vec<Row>) {
        if !self.exact_reuse() {
            return;
        }
        for seq in &self.active {
            if seq.prompt_len < 2 {
                continue;
            }
            let off = if seq.prompt_len >= EXACT_SPLIT_MIN_PROMPT {
                EXACT_TAIL_SPLIT
            } else {
                1
            };
            let target = seq.prompt_len - off;
            if seq.fed >= target {
                continue;
            }
            let mine = rows.iter().filter(|r| r.slot == seq.slot).count();
            let over = (seq.fed + mine).saturating_sub(target);
            if over > 0 {
                let mut drop = over;
                let mut i = rows.len();
                while i > 0 && drop > 0 {
                    i -= 1;
                    if rows[i].slot == seq.slot {
                        rows.remove(i);
                        drop -= 1;
                    }
                }
            }
        }
    }

    /// Saves a recurrent checkpoint for `active[idx]` at its current `fed`.
    pub(super) fn save_seq_snap(&mut self, idx: usize) -> Result<(), Error> {
        if !self.exact_reuse() {
            return Ok(());
        }
        let (slot, fed, prompt_len) = {
            let s = &self.active[idx];
            (s.slot, s.fed, s.prompt_len)
        };
        if fed == 0 || fed > prompt_len {
            return Ok(());
        }
        let id = self.active[idx].snaps.pick_id(fed, prompt_len);
        if self.engine.copy_state(slot, id, true)? {
            self.active[idx].snaps.record(fed, id);
        }
        Ok(())
    }

    /// Releases `slot`, dropping exact state on visual cuts.
    pub(super) fn release_slot(
        &mut self,
        slot: u32,
        mut history: Vec<u32>,
        mut snaps: Vec<(usize, u32)>,
        written: usize,
    ) {
        self.engine.set_slot_visual(slot, None);
        let exact = self.exact_reuse();
        if exact && history.len() < written {
            history.clear();
            snaps.clear();
        }
        if !self.engine.stateful() {
            self.engine
                .spill_kv(self.kept.as_ref(), slot, &history, true);
        }
        match &mut self.kept {
            Some(kept) if exact => {
                kept.finish_exact_snaps(slot, history, snaps, written);
            }
            Some(kept) => {
                let kept_hist = if self.engine.stateful() {
                    Vec::new()
                } else {
                    history
                };
                kept.finish(slot, kept_hist);
            }
            None => self.free.push(slot),
        }
    }
}

impl Engine {
    /// Saves (`save`) or restores `slot`'s `snap` recurrent kept state.
    pub fn copy_state(&mut self, slot: u32, snap: u32, save: bool) -> Result<bool, Error> {
        if snap == u32::MAX {
            return Ok(false);
        }
        self.ensure_kept_plan()?;
        Ok(self.runner.copy_state(slot, snap, save)?)
    }

    /// Restores `src_slot`'s `snap` recurrent kept state into `dst_slot`.
    pub fn restore_state(
        &mut self,
        dst_slot: u32,
        src_slot: u32,
        snap: u32,
    ) -> Result<bool, Error> {
        if snap == u32::MAX {
            return Ok(false);
        }
        self.ensure_kept_plan()?;
        Ok(self.runner.restore_state(dst_slot, src_slot, snap)?)
    }

    /// Drops host-backed landmark snapshots owned by `slot`.
    pub fn clear_state_snaps(&mut self, slot: u32) {
        self.runner.clear_state_snaps(slot);
    }
}
