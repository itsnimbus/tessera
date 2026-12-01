//! Split-K and tile resolution helpers for CUDA attention.

use super::AttendKind;
use tessera_lower::Knobs;

/// Default split-K ladder keyed on total `(rows * hgroups)` parallelism.
pub(super) fn split_count(kind: AttendKind, rows: usize, hgroups: usize) -> usize {
    let groups = rows * hgroups;
    match kind {
        AttendKind::Mla if groups <= 8 => 16,
        AttendKind::Mla if groups <= 16 => 8,
        AttendKind::Mla if groups <= 64 => 4,
        AttendKind::Mla if groups <= 128 => 2,
        AttendKind::Mla => 1,
        AttendKind::Mla64 if groups <= 1 => 32,
        AttendKind::Mla64 if groups <= 2 => 16,
        AttendKind::Mla64 if groups <= 4 => 8,
        AttendKind::Mla64 if groups <= 8 => 4,
        AttendKind::Mla64 if groups <= 16 => 2,
        AttendKind::Mla64 => 1,
        AttendKind::Gqa if groups <= 16 => 16,
        AttendKind::Gqa if groups <= 32 => 8,
        AttendKind::Gqa if groups <= 64 => 4,
        AttendKind::Gqa if groups <= 128 => 2,
        AttendKind::Gqa => 1,
    }
}

/// Resolves split-K count honoring forced `splits`, `split_goal`, and `split_cap`.
pub(super) fn resolve_splits(
    knobs: &Knobs,
    rule: &str,
    kind: AttendKind,
    rows: usize,
    hgroups: usize,
) -> usize {
    if let Some(forced) = knobs.get(rule, "splits") {
        return forced;
    }
    let goal = knobs.get(rule, "split_goal");
    let cap_knob = knobs.get(rule, "split_cap");
    if goal.is_none() && cap_knob.is_none() {
        return split_count(kind, rows, hgroups);
    }
    let cap = cap_knob.unwrap_or(if kind == AttendKind::Mla64 { 32 } else { 16 });
    match goal {
        Some(target) => {
            let groups = (rows * hgroups).max(1);
            let want = (target / groups).clamp(1, cap);
            (1usize << want.ilog2()).clamp(1, cap)
        }
        None => split_count(kind, rows, hgroups).clamp(1, cap),
    }
}

/// Resolves `fast_indexer` QT key tile across short-row and long-context regimes.
pub(super) fn resolve_qt_tile(knobs: &Knobs, rows: usize, out_keys: usize) -> usize {
    if let Some(forced) = knobs.get("fast_indexer", "qt_tile_keys") {
        return forced;
    }
    let small_rows = knobs.get("fast_indexer", "qt_small_rows").unwrap_or(8);
    let long_keys = knobs.get("fast_indexer", "qt_long_keys").unwrap_or(32_768);
    if rows <= small_rows {
        knobs
            .get("fast_indexer", "qt_small_tile_keys")
            .unwrap_or(256)
    } else if out_keys > long_keys {
        knobs
            .get("fast_indexer", "qt_long_tile_keys")
            .unwrap_or(2048)
    } else {
        1024
    }
}
