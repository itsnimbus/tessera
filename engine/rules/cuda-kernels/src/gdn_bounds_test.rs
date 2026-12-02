use crate::gdn_gates::{
    MAX_COLS, MAX_DUAL_K, MAX_EPI_TOTAL, MAX_ROWS, MAX_SCALAR_K, check_epi_bounds,
    check_scalar_bounds, dual_bounds_ok,
};

#[test]
fn gdn_bounds_reject_wrap() {
    assert!(dual_bounds_ok(1, 48, 2560));
    assert!(dual_bounds_ok(8, 48, 2560));
    assert!(!dual_bounds_ok(1, 48, MAX_DUAL_K + 8));
    assert!(!dual_bounds_ok(1, MAX_COLS + 1, 64));
    assert!(!dual_bounds_ok(0, 48, 64));

    assert!(check_scalar_bounds(2, 2560, true, false).is_some());
    assert!(check_scalar_bounds(1, 2560, true, false).is_none());
    assert!(check_scalar_bounds(MAX_ROWS + 1, 64, true, false).is_none());
    assert!(check_scalar_bounds(2, MAX_SCALAR_K + 8, true, false).is_none());

    assert!(check_epi_bounds(2048 * 48, 48).is_some());
    assert!(check_epi_bounds(MAX_EPI_TOTAL + 1, 1).is_none());
    assert!(check_epi_bounds(49, 48).is_none());
}
