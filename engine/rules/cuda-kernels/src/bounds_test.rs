//! Allocation-free u32 loop-wrap boundary tests.

use crate::delta_tree_wy::{
    MAX_ROWS as TWY_MAX_ROWS, MAX_WIDTH as TWY_MAX_WIDTH, check_twy_bounds,
};
use crate::norm_gate::{
    MAX_ROWS as NG_MAX_ROWS, MAX_WIDTH as NG_MAX_WIDTH, SMALL_ROW_LIMIT, check_bounds,
};
use crate::shared_mlp::{
    MAX_K as SMLP_MAX_K, MAX_ROWS as SMLP_MAX_ROWS, WeightKind, check_single_row_bounds,
};

#[test]
fn smlp_bounds_reject_wrap() {
    for kind in [WeightKind::Bf16, WeightKind::Mxfp8, WeightKind::Int4] {
        assert!(check_single_row_bounds(kind, 1, 0xffff_ffe0).is_none());
        assert!(check_single_row_bounds(kind, 1, 0xffff_ff00).is_none());
        assert!(check_single_row_bounds(kind, 1, SMLP_MAX_K + 1).is_none());
        assert!(check_single_row_bounds(kind, u32::MAX as usize, 32).is_none());
        assert!(check_single_row_bounds(kind, SMLP_MAX_ROWS + 1, 32).is_none());
        assert!(check_single_row_bounds(kind, 0, 32).is_none());
        assert!(check_single_row_bounds(kind, 1, 0).is_none());
        assert!(check_single_row_bounds(kind, 1, 33).is_none());
        assert!(check_single_row_bounds(kind, 1, SMLP_MAX_K & !31).is_some());
        assert!(check_single_row_bounds(kind, SMLP_MAX_ROWS, 32).is_some());
    }
}

#[test]
fn norm_bounds_reject_wrap() {
    assert!(check_bounds(1, 0xffff_fffc).is_none());
    assert!(check_bounds(1, 0xffff_ff80).is_none());
    assert!(check_bounds(1, NG_MAX_WIDTH + 1).is_none());
    assert!(check_bounds(u32::MAX as usize, 128).is_none());
    assert!(check_bounds(NG_MAX_ROWS + 1, 128).is_none());
    assert!(check_bounds(0, 128).is_none());
    assert!(check_bounds(1, 0).is_none());
    assert!(check_bounds(1, 6).is_none());
    assert_eq!(check_bounds(1, NG_MAX_WIDTH & !3), Some(1));
    assert_eq!(check_bounds(SMALL_ROW_LIMIT, 128), Some(1));
    assert_eq!(check_bounds(NG_MAX_ROWS, 128), Some(4));
}

#[test]
fn twy_bounds_reject_wrap() {
    let (q, b) = ([32, 16, 128, 128], [2, 0]);
    for (s, d, r, o) in [
        (1, [32, 16, 64, 128], 16, b),
        (0, q, 16, b),
        (1, [32, 12, 128, 128], 16, b),
        (1, [32, 16, 128, 20], 16, b),
        (1, [32, 16, 128, TWY_MAX_WIDTH + 8], 16, b),
        (1, q, 1, b),
        (1, q, 33, [2, 32]),
        (1, q, TWY_MAX_ROWS + 1, b),
        (u32::MAX as usize, q, 16, b),
    ] {
        assert!(check_twy_bounds(s, d, r, o).is_none());
    }
    let mw = [32, 16, 128, TWY_MAX_WIDTH];
    assert_eq!(check_twy_bounds(1, q, 16, [4, 0]), Some(128));
    assert!(check_twy_bounds(1, mw, TWY_MAX_ROWS, [4, 0]) == Some(TWY_MAX_WIDTH));
}
