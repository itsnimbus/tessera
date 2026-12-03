//! Allocation-free u32 bounds tests for `tessera-rules` CUDA kernels.

use crate::resid_gate_small::{MAX_ROWS, MAX_WIDTH, check_bounds};

#[test]
fn rgn_small_rejects_wrap() {
    assert!(check_bounds(0, 8192).is_none());
    assert!(check_bounds(MAX_ROWS + 1, 8192).is_none());
    assert!(check_bounds(1, 0).is_none());
    assert!(check_bounds(1, 1536).is_none());
    assert!(check_bounds(1, 8192 + 128).is_none());
    assert!(check_bounds(1, MAX_WIDTH + 512).is_none());
    assert_eq!(check_bounds(1, 8192), Some((16, 1)));
    assert_eq!(check_bounds(2, 8192), Some((16, 1)));
    assert_eq!(check_bounds(4, 8192), Some((8, 2)));
    assert_eq!(check_bounds(8, 8192), Some((4, 4)));
    assert_eq!(check_bounds(1, 2048), Some((4, 1)));
    assert_eq!(check_bounds(4, 4096), Some((8, 1)));
}
