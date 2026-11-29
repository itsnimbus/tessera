//! Deterministic adaptive draft length controller for speculative decoding.

use length::{ADAPTIVE, FIXED, LENGTHS};
use tessera_engine_comm::{Reader, Writer};
use tessera_engine_hooks::{BatchSlot, MoeProfile, choose_batch};

mod length;

/// Speculative decoding telemetry for one generation call.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpecStats {
    /// Target verification launches run.
    pub steps: usize,
    /// Draft tokens proposed across verify steps.
    pub drafted: usize,
    /// Draft tokens accepted by the target model.
    pub accepted: usize,
    /// Total tokens emitted to the caller.
    pub emitted: usize,
    /// Verify steps proposed by the DFlash drafter.
    pub dflash_steps: usize,
    /// Verify steps proposed by the MTP drafter.
    pub mtp_steps: usize,
    /// Online drafter switches during this request.
    pub switches: usize,
}

impl SpecStats {
    /// Average tokens produced per speculative verify step.
    pub fn mean_step(&self) -> f32 {
        if self.steps == 0 {
            return 0.0;
        }
        (self.accepted + self.steps) as f32 / self.steps as f32
    }
}

/// Maximum draft tokens tracked per speculative round.
pub const MAX_K: usize = 15;

/// Number of confidence buckets for optional draft log-probabilities.
pub const BUCKETS: usize = 8;

const EDGES: [f64; BUCKETS - 1] = [0.2, 0.4, 0.6, 0.75, 0.88, 0.95, 0.99];

const DEFAULT_LEVELS: [usize; 7] = [1, 2, 3, 5, 7, 11, 15];

const DEFAULT_SEEDS: [f64; MAX_K + 1] = [
    0.0, 0.75, 0.72, 0.70, 0.70, 0.70, 0.68, 0.68, 0.65, 0.65, 0.65, 0.65, 0.65, 0.65, 0.65, 0.65,
];

const MTP_SEEDS: [f64; MAX_K + 1] = [
    0.0, 0.75, 0.70, 0.60, 0.55, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50,
];

/// Fixed deterministic step-latency model in milliseconds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CostModel {
    pub base_ms: f64,
    pub per_row_ms: f64,
    pub draft_round_ms: f64,
    pub draft_each_ms: f64,
}

impl Default for CostModel {
    fn default() -> Self {
        Self::dflash()
    }
}

impl CostModel {
    /// Default GB10 cost model for a DFlash drafter.
    pub const fn dflash() -> Self {
        Self {
            base_ms: 44.0,
            per_row_ms: 8.0,
            draft_round_ms: 6.0,
            draft_each_ms: 0.0,
        }
    }

    /// Default GB10 cost model for an MTP drafter.
    pub const fn mtp() -> Self {
        Self {
            base_ms: 44.0,
            per_row_ms: 8.0,
            draft_round_ms: 2.5,
            draft_each_ms: 2.0,
        }
    }

    /// Apple Silicon Metal cost model for unified-memory MTP drafting.
    pub const fn mtp_metal() -> Self {
        Self {
            base_ms: 118.0,
            per_row_ms: 10.5,
            draft_round_ms: 4.5,
            draft_each_ms: 4.2,
        }
    }

    /// Default GB10 DFlash cost inside dual-drafter mode.
    pub const fn dual_dflash() -> Self {
        Self {
            base_ms: 44.0,
            per_row_ms: 8.0,
            draft_round_ms: 6.7,
            draft_each_ms: 0.0,
        }
    }

    /// Default GB10 MTP cost inside dual-drafter mode.
    pub const fn dual_mtp() -> Self {
        Self {
            base_ms: 44.0,
            per_row_ms: 8.0,
            draft_round_ms: 4.0,
            draft_each_ms: 2.0,
        }
    }

    /// Deterministic verify latency for `rows` target rows.
    pub fn verify_ms(&self, rows: usize) -> f64 {
        let extra = rows.saturating_sub(1) as f64;
        self.base_ms + self.per_row_ms * extra
    }

    /// Deterministic drafting latency for `drafted` proposed tokens.
    pub fn draft_ms(&self, drafted: usize) -> f64 {
        let extra = drafted.saturating_sub(1) as f64;
        self.draft_round_ms + self.draft_each_ms * extra
    }
}

/// Deterministic draft-length policy and acceptance rate estimator.
#[derive(Clone, Debug, PartialEq)]
pub struct SpecLen {
    /// The length choice, by wire index.
    length: usize,
    max_k: usize,
    levels: Vec<usize>,
    pub cost: CostModel,
    pub seed: [f64; MAX_K + 1],
    pn: [f64; MAX_K + 1],
    pk: [f64; MAX_K + 1],
    bn: [[f64; BUCKETS]; MAX_K + 1],
    bk: [[f64; BUCKETS]; MAX_K + 1],
    pub pos_decay: f64,
    pub bucket_decay: f64,
    pub prior: f64,
    /// Seed cold-start bucket priors from draft softmax `exp(lp)`.
    pub(super) conf_prior: bool,
    /// Allow adaptive `choose` to pick `k = 0` drafts.
    pub(super) allow_zero: bool,
}

impl SpecLen {
    /// Fixed draft length policy capped at `max_k`.
    pub fn fixed(max_k: usize) -> Self {
        let cap = max_k.clamp(1, MAX_K);
        Self {
            length: FIXED,
            max_k: cap,
            levels: LENGTHS[FIXED].levels(cap),
            cost: CostModel::default(),
            seed: DEFAULT_SEEDS,
            pn: [0.0; MAX_K + 1],
            pk: [0.0; MAX_K + 1],
            bn: [[0.0; BUCKETS]; MAX_K + 1],
            bk: [[0.0; BUCKETS]; MAX_K + 1],
            pos_decay: 0.9,
            bucket_decay: 0.998,
            prior: 4.0,
            conf_prior: false,
            allow_zero: false,
        }
    }

    /// Adaptive draft length policy over compact levels up to `max_k`.
    pub fn adaptive(max_k: usize, cost: CostModel) -> Self {
        let cap = max_k.clamp(1, MAX_K);
        let mut s = Self::fixed(cap);
        s.length = ADAPTIVE;
        s.levels = LENGTHS[ADAPTIVE].levels(cap);
        s.cost = cost;
        s
    }

    /// Sets MTP-tuned position acceptance priors.
    pub fn with_mtp_seeds(mut self) -> Self {
        self.seed = MTP_SEEDS;
        self
    }

    /// Replaces the deterministic cost model.
    pub fn with_cost(mut self, cost: CostModel) -> Self {
        self.cost = cost;
        self
    }

    /// Replaces the allowed draft lengths up to `max_k`.
    pub fn with_levels(mut self, levels: &[usize]) -> Self {
        let mut out: Vec<usize> = levels
            .iter()
            .copied()
            .filter(|&k| k >= 1 && k <= self.max_k)
            .collect();
        out.sort_unstable();
        out.dedup();
        if !out.is_empty() {
            self.levels = out;
        }
        self
    }

    /// Enables confidence-seeded cold-start priors from draft softmax `exp(lp)`.
    pub fn with_conf_prior(mut self) -> Self {
        self.conf_prior = true;
        self
    }

    /// Allows adaptive `choose` to pick `k = 0` drafts.
    pub fn with_allow_zero(mut self) -> Self {
        self.allow_zero = true;
        self
    }

    /// Whether this policy adapts draft length online.
    pub fn is_adaptive(&self) -> bool {
        self.length == ADAPTIVE
    }

    /// Returns a fresh estimator keeping policy and costs.
    pub fn fresh(&self) -> Self {
        Self {
            pn: [0.0; MAX_K + 1],
            pk: [0.0; MAX_K + 1],
            bn: [[0.0; BUCKETS]; MAX_K + 1],
            bk: [[0.0; BUCKETS]; MAX_K + 1],
            ..self.clone()
        }
    }

    /// MTP drafts to chain from `avail`.
    pub(crate) fn chain(&self, avail: usize) -> usize {
        LENGTHS[self.length].chain(self, avail)
    }

    pub fn max_k(&self) -> usize {
        self.max_k
    }

    pub fn levels(&self) -> &[usize] {
        &self.levels
    }

    /// Maps a draft log-probability to its confidence bucket.
    pub fn bucket(lp: f32) -> usize {
        if !lp.is_finite() {
            return 0;
        }
        let p = (lp as f64).exp();
        let mut b = 0;
        while b < BUCKETS - 1 && p >= EDGES[b] {
            b += 1;
        }
        b
    }

    /// Smoothed acceptance rate for 1-based draft position `j`.
    pub fn rate(&self, j: usize) -> f64 {
        let j = j.clamp(1, MAX_K);
        (self.pk[j] + self.prior * self.seed[j]) / (self.pn[j] + self.prior)
    }

    /// Conditional acceptance probability for position `j` and optional `lp`.
    pub fn cond(&self, j: usize, lp: Option<f32>) -> f64 {
        let j = j.clamp(1, MAX_K);
        let r = self.rate(j);
        let Some(lp) = lp else {
            return r;
        };
        if lp.is_nan() {
            return r;
        }
        let b = Self::bucket(lp);
        let (mut n, mut k) = (0.0, 0.0);
        for i in 1..=MAX_K {
            n += self.bn[i][b];
            k += self.bk[i][b];
        }
        let prior_rate = if self.conf_prior {
            let p = (lp as f64).exp().clamp(0.05, 0.995);
            p.min(r.max(p * 0.95))
        } else {
            r
        };
        let pool = (k + self.prior * prior_rate) / (n + self.prior);
        (self.bk[j][b] + self.prior * pool) / (self.bn[j][b] + self.prior)
    }

    /// Marginal acceptance gains for positions `1..=k`.
    fn marginals(&self, lp: Option<&[f32]>, k: usize) -> Vec<f64> {
        let (mut out, mut s) = (Vec::with_capacity(k), 1.0);
        for j in 1..=k.min(MAX_K) {
            s *= self.cond(j, lp.and_then(|arr| arr.get(j - 1).copied()));
            out.push(s);
        }
        out
    }

    /// Expected committed tokens `E(k)` and tokens per ms.
    pub fn ratio(&self, k: usize, lp: Option<&[f32]>, drafted: usize) -> (f64, f64) {
        let e = 1.0 + self.marginals(lp, k).into_iter().sum::<f64>();
        let ms = self.cost.verify_ms(k + 1) + self.cost.draft_ms(drafted.max(k));
        (e, e / ms)
    }

    /// Best expected tokens per ms across allowed levels.
    pub fn best_rate(&self, lp: Option<&[f32]>, n: usize, drafted: usize) -> f64 {
        self.pick(lp, n, drafted).1
    }

    /// Picks draft count `k` to verify from `n` drafts.
    pub fn choose(&self, lp: Option<&[f32]>, n: usize, drafted: usize) -> usize {
        self.pick(lp, n, drafted).0
    }

    /// Picks per-slot draft counts for a batched verify launch.
    pub fn choose_batch(
        slots: &[(&SpecLen, Option<&[f32]>, usize)],
        base_rows: usize,
        drafted: usize,
        moe: Option<MoeProfile>,
    ) -> Vec<usize> {
        let Some(&(first, _, _)) = slots.first() else {
            return Vec::new();
        };
        let items: Vec<BatchSlot> = slots
            .iter()
            .map(|&(s, lp, avail)| {
                let limit = avail.min(s.max_k);
                BatchSlot {
                    limit,
                    marginals: s.marginals(lp, limit),
                    allow_zero: s.allow_zero,
                }
            })
            .collect();
        let lv = if first.is_adaptive() {
            first.levels()
        } else {
            &DEFAULT_LEVELS
        };
        let c = first.cost;
        choose_batch(
            &items,
            lv,
            base_rows,
            (c.base_ms, c.per_row_ms, c.draft_ms(drafted)),
            moe,
        )
    }

    /// Best `(k, tokens_per_ms)` across allowed levels up to `n`.
    fn pick(&self, lp: Option<&[f32]>, n: usize, drafted: usize) -> (usize, f64) {
        let limit = n.min(self.max_k);
        if limit == 0 {
            return (0, 0.0);
        }
        LENGTHS[self.length].pick(self, lp, limit, drafted)
    }

    /// Whether chaining another MTP draft past `n` improves rate.
    pub fn more(&self, lp: Option<&[f32]>, n: usize) -> bool {
        LENGTHS[self.length].more(self, lp, n)
    }

    /// Updates estimates after verifying `k` drafts with `accepted` matches.
    pub fn observe(&mut self, k: usize, accepted: usize, lp: Option<&[f32]>) {
        let k = k.min(MAX_K);
        if k == 0 {
            return;
        }
        for j in 1..=MAX_K {
            self.pn[j] *= self.pos_decay;
            self.pk[j] *= self.pos_decay;
            for b in 0..BUCKETS {
                self.bn[j][b] *= self.bucket_decay;
                self.bk[j][b] *= self.bucket_decay;
            }
        }
        let stop = k.min(accepted + 1);
        for j in 1..=stop {
            let acc = if j <= accepted { 1.0 } else { 0.0 };
            self.pn[j] += 1.0;
            self.pk[j] += acc;
            if let Some(lps) = lp
                && let Some(&v) = lps.get(j - 1)
                && !v.is_nan()
            {
                let b = Self::bucket(v);
                self.bn[j][b] += 1.0;
                self.bk[j][b] += acc;
            }
        }
    }

    /// Encodes static policy settings for rank broadcast.
    pub(crate) fn encode(&self, w: &mut Writer) {
        let levels: Vec<u32> = self.levels.iter().map(|&k| k as u32).collect();
        w.u32(self.length as u32)
            .u32(self.max_k as u32)
            .u32s(&levels)
            .f64(self.cost.base_ms)
            .f64(self.cost.per_row_ms)
            .f64(self.cost.draft_round_ms)
            .f64(self.cost.draft_each_ms)
            .f64s(&self.seed)
            .f64(self.pos_decay)
            .f64(self.bucket_decay)
            .f64(self.prior)
            .u32(u32::from(self.conf_prior) | (u32::from(self.allow_zero) << 1));
    }

    /// Decodes static policy settings sent by rank 0.
    pub(crate) fn decode(r: &mut Reader) -> Option<Self> {
        let length = r.u32()? as usize;
        LENGTHS.get(length)?;
        let max_k = r.u32()? as usize;
        let levels: Vec<usize> = r.u32s()?.into_iter().map(|k| k as usize).collect();
        let cost = CostModel {
            base_ms: r.f64()?,
            per_row_ms: r.f64()?,
            draft_round_ms: r.f64()?,
            draft_each_ms: r.f64()?,
        };
        let seed: [f64; MAX_K + 1] = r.f64s()?.try_into().ok()?;
        let pos_decay = r.f64()?;
        let bucket_decay = r.f64()?;
        let prior = r.f64()?;
        let flags = r.u32()?;
        let mut s = Self::fixed(max_k);
        s.length = length;
        s.levels = levels;
        s.cost = cost;
        s.seed = seed;
        s.pos_decay = pos_decay;
        s.bucket_decay = bucket_decay;
        s.prior = prior;
        s.conf_prior = (flags & 1) != 0;
        s.allow_zero = (flags & 2) != 0;
        Some(s)
    }
}
