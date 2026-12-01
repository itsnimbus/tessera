//! Fits a cost model to the latencies a batch measures.

use super::CostModel;
use crate::mtp_headless::verify_tile_rows;
use tessera_engine_hooks::row_bucket;

/// Weight of the seed's shape, in observations of unit spread.
const SEED: f64 = 4.0;
/// Weight an observation keeps after each later one.
const KEEP: f64 = 0.95;
/// Most an observation may exceed the fit, as a factor.
const SPIKE: f64 = 3.0;

/// Least squares `y = a + b x + c z` with forgetting.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Plane {
    seed: [f64; 3],
    /// Weighted sums of each term `observe` adds.
    sums: [f64; 9],
    /// Whether the first point went by.
    primed: bool,
}

impl Plane {
    fn new(seed: [f64; 3]) -> Self {
        Self {
            seed,
            sums: [0.0; 9],
            primed: false,
        }
    }

    /// Intercept and slopes, each at least zero.
    fn fit(&self) -> [f64; 3] {
        let [w, wx, wz, wy, wxx, wxz, wzz, wxy, wzy] = self.sums;
        if w <= 0.0 {
            return self.seed;
        }
        let [mx, mz, my] = [wx / w, wz / w, wy / w];
        // Without spread, keep the seed's shape at the measured level.
        let [a0, b0, c0] = self.seed;
        let scale = my / (a0 + b0 * mx + c0 * mz).max(f64::MIN_POSITIVE);
        let cxx = (wxx - w * mx * mx).max(0.0) + SEED;
        let czz = (wzz - w * mz * mz).max(0.0) + SEED;
        let cxz = wxz - w * mx * mz;
        let rx = wxy - w * mx * my + SEED * b0 * scale;
        let rz = wzy - w * mz * my + SEED * c0 * scale;
        let det = cxx * czz - cxz * cxz;
        let b = ((rx * czz - rz * cxz) / det).max(0.0);
        let c = ((rz * cxx - rx * cxz) / det).max(0.0);
        [(my - b * mx - c * mz).max(0.0), b, c]
    }

    fn at(&self, x: f64, z: f64) -> f64 {
        let [a, b, c] = self.fit();
        a + b * x + c * z
    }

    /// Adds a point. A first point or spike builds plans.
    fn observe(&mut self, x: f64, z: f64, y: f64) {
        if !y.is_finite() || y < 0.0 {
            return;
        }
        if !self.primed {
            self.primed = true;
            return;
        }
        if self.sums[0] > 0.0 && y > SPIKE * self.at(x, z) {
            return;
        }
        for s in &mut self.sums {
            *s *= KEEP;
        }
        let point = [1.0, x, z, y, x * x, x * z, z * z, x * y, z * y];
        for (s, p) in self.sums.iter_mut().zip(point) {
            *s += p;
        }
    }
}

/// A cost model fit to measured latencies from a seed.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Calibration {
    /// Verify ms over extra rows and peeked streams.
    verify: Plane,
    /// Draft ms over extra chained steps.
    draft: Plane,
    /// Row buckets verified once. A first verify builds its plan.
    built: Vec<usize>,
}

impl Calibration {
    pub(crate) fn new(seed: CostModel) -> Self {
        Self {
            verify: Plane::new([seed.base_ms, seed.per_row_ms, seed.commit_ms]),
            draft: Plane::new([seed.draft_round_ms, seed.draft_each_ms, 0.0]),
            built: Vec::new(),
        }
    }

    /// One verify of `rows` rows, committing `peeked` streams.
    pub(crate) fn verify(&mut self, rows: usize, peeked: usize, ms: f64) {
        let bucket = row_bucket(rows);
        if !self.built.contains(&bucket) {
            self.built.push(bucket);
            return;
        }
        let x = verify_tile_rows(rows).saturating_sub(1) as f64;
        self.verify.observe(x, peeked as f64, ms);
    }

    /// One draft that ran `steps` chained steps.
    pub(crate) fn draft(&mut self, steps: usize, ms: f64) {
        self.draft.observe(steps.saturating_sub(1) as f64, 0.0, ms);
    }

    /// The fitted model.
    pub(crate) fn model(&self) -> CostModel {
        let [base_ms, per_row_ms, commit_ms] = self.verify.fit();
        let [draft_round_ms, draft_each_ms, _] = self.draft.fit();
        CostModel {
            base_ms,
            per_row_ms,
            draft_round_ms,
            draft_each_ms,
            commit_ms,
        }
    }
}
