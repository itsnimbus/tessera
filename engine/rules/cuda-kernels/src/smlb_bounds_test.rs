//! Allocation-free u32 overflow boundary tests for batched SharedMlp.

use crate::shared_mlp_batched::{MAX_K, MAX_M, MAX_M_DOWN_BF, MAX_N, WKind, check_bounds};

#[test]
fn smlb_bounds_reject_wrap() {
    for (kind, align) in [(WKind::Bf16, 64usize), (WKind::Mxfp8, 128usize)] {
        for (dual, bn) in [(true, 8usize), (false, 16usize)] {
            let max_m = if !dual && kind == WKind::Bf16 {
                MAX_M_DOWN_BF
            } else {
                MAX_M
            };
            assert!(check_bounds(kind, dual, 1, bn, align, 1).is_none());
            assert!(check_bounds(kind, dual, max_m + 1, bn, align, 1).is_none());
            assert!(check_bounds(kind, dual, u32::MAX as usize, bn, align, 1).is_none());
            assert!(check_bounds(kind, dual, 4, 0, align, 1).is_none());
            assert!(check_bounds(kind, dual, 4, bn, 0, 1).is_none());
            assert!(check_bounds(kind, dual, 4, bn, align, 0).is_none());
            assert!(check_bounds(kind, dual, 4, MAX_N + bn, align, 1).is_none());
            assert!(check_bounds(kind, dual, 4, bn, MAX_K + align, 1).is_none());
            assert!(check_bounds(kind, dual, 4, u32::MAX as usize, align, 1).is_none());
            assert!(check_bounds(kind, dual, 4, bn, u32::MAX as usize, 1).is_none());
            assert!(check_bounds(kind, dual, 4, bn, 0xffff_ff80, 1).is_none());
            assert!(check_bounds(kind, dual, 4, bn, align, 2).is_none());
            assert!(check_bounds(kind, dual, max_m, MAX_N, MAX_K, 1).is_some());
            assert!(check_bounds(kind, dual, 2, bn, align, 1).is_some());
        }
    }
}
