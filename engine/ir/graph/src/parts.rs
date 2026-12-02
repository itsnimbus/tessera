//! How a split axis divides among ranks, evenly or not.

/// Each rank's weight. Equal weights give equal parts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Parts(pub Vec<u32>);

impl Parts {
    pub fn even(ranks: usize) -> Self {
        Self(vec![1; ranks])
    }

    pub fn ranks(&self) -> usize {
        self.0.len()
    }

    /// Each rank's elements of a `whole` axis the sum divides.
    pub fn counts(&self, whole: usize) -> Option<Vec<usize>> {
        let sum: u32 = self.0.iter().sum();
        if sum == 0 || !whole.is_multiple_of(sum as usize) {
            return None;
        }
        let unit = whole / sum as usize;
        Some(self.0.iter().map(|w| *w as usize * unit).collect())
    }

    /// Rank `rank`'s start and length of `whole` rows, any count.
    pub fn rows(&self, whole: usize, rank: usize) -> (usize, usize) {
        let sum: u64 = self.0.iter().map(|w| u64::from(*w)).sum();
        let before = |r: usize| -> usize {
            let held: u64 = self.0[..r].iter().map(|w| u64::from(*w)).sum();
            (whole as u64 * held / sum.max(1)) as usize
        };
        (before(rank), before(rank + 1) - before(rank))
    }

    /// Rank `rank`'s start and length along a `whole` axis.
    pub fn part(&self, whole: usize, rank: usize) -> Option<(usize, usize)> {
        let counts = self.counts(whole)?;
        let first = counts[..rank].iter().sum();
        Some((first, counts[rank]))
    }

    /// Each rank's elements of `whole`, raggedly over `groups`.
    pub fn split_counts(&self, whole: usize, groups: u32) -> Option<Vec<usize>> {
        if groups == 0 {
            return self.counts(whole);
        }
        let g = groups as usize;
        let sum: u32 = self.0.iter().sum();
        if sum == 0 || !whole.is_multiple_of(g) {
            return None;
        }
        let unit = whole / g;
        let counts: Vec<usize> = (0..self.ranks())
            .map(|r| self.rows(g, r).1 * unit)
            .collect();
        if counts.contains(&0) {
            return None;
        }
        Some(counts)
    }

    /// Rank `rank`'s `(first, count)` of `whole` over `groups`.
    pub fn split_part(&self, whole: usize, groups: u32, rank: usize) -> Option<(usize, usize)> {
        let counts = self.split_counts(whole, groups)?;
        let first = counts[..rank].iter().sum();
        Some((first, counts[rank]))
    }

    /// Whether every rank holds an equal share.
    pub fn is_even(&self) -> bool {
        self.0
            .first()
            .is_some_and(|&w| w > 0 && self.0.iter().all(|&p| p == w))
    }

    /// `(ep, tp_rank, ep_rank)` for `rank` in a `tp`-wide grid.
    pub fn group(&self, tp: u32, rank: usize) -> Option<(usize, usize, usize)> {
        let tp = tp as usize;
        let ranks = self.ranks();
        if tp <= 1 || !self.is_even() || !ranks.is_multiple_of(tp) || rank >= ranks {
            return None;
        }
        Some((ranks / tp, rank % tp, rank / tp))
    }
}
