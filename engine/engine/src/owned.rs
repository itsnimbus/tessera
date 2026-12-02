//! Owned attention graphs and their staged weights.

use crate::{Error, Row, launch_of, ranks};
use tessera_graph::Graph;
use tessera_lower::{Cache, Device};
use tessera_run::Run;

/// Builds owned graph and stages whole attention weights.
pub(crate) fn stage_owned(
    base: &Graph,
    full: usize,
    (slots, context, min): (usize, usize, usize),
    device: &Device,
    runner: &mut dyn Run,
) -> Result<(ranks::Variant, bool), Error> {
    let Some((g, min)) = ranks::build_owned(base, min, true) else {
        return Ok((None, false));
    };
    let extra: Vec<u32> = g
        .weights
        .iter()
        .enumerate()
        .filter(|(i, w)| w.ty.placement != base.weights[*i].ty.placement)
        .map(|(i, _)| i as u32)
        .collect();
    if extra.is_empty() {
        return Ok((Some((g, min)), false));
    }
    let ranks = device.division().ranks();
    let probe = vec![
        Row {
            slot: 0,
            token: 0,
            position: 0,
        };
        ranks
    ];
    let (sizes, _) = launch_of(&probe, &[0], slots, context);
    let mut tmp = Cache::default();
    let Ok(plan) = tmp.lower(&g, full, &sizes, device) else {
        return Ok((ranks::build_owned(base, min, false), false));
    };
    let extra_bytes: u64 = plan
        .weights
        .iter()
        .filter(|l| extra.contains(&l.weight))
        .map(|l| l.slot.bytes() as u64)
        .sum();
    // A paged runner's expert cache fills the budget.
    let base_bytes = runner.base().planned();
    let fits = runner
        .base()
        .budget()
        .is_none_or(|b| base_bytes.saturating_add(extra_bytes) <= b);
    if !fits {
        return Ok((ranks::build_owned(base, min, false), false));
    }
    runner.stage_weights(&plan)?;
    Ok((Some((g, min)), true))
}
