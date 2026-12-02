//! Allocation-free u32 loop-wrap boundary tests.

use crate::mxfp8_k32::{MAX_K, MAX_M, MAX_N, check_bounds};

#[test]
fn mxfp8_k32_rejects_wrap() {
    assert!(check_bounds(0, 16, 32, 1).is_none());
    assert!(check_bounds(1, 0, 32, 1).is_none());
    assert!(check_bounds(1, 16, 0, 1).is_none());
    assert!(check_bounds(1, 16, 32, 0).is_none());
    assert!(check_bounds(1, 16, 32, 9).is_none());
    assert!(check_bounds(1, 24, 32, 1).is_none());
    assert!(check_bounds(1, 16, 48, 1).is_none());
    assert!(check_bounds(MAX_M + 1, 16, 32, 1).is_none());
    assert!(check_bounds(1, MAX_N + 1, 32, 1).is_none());
    assert!(check_bounds(1, 16, MAX_K + 1, 1).is_none());
    assert!(check_bounds(1, 0x4000_0000, 32, 4).is_none());
    assert!(check_bounds(1, 2560, 320, 4).is_some());
    assert!(check_bounds(2048, 2560, 320, 1).is_some());
}
