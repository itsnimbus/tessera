//! Unit tests for MoE coupon-collector profile and batch draft choice.

use crate::moe::{BatchSlot, MoeProfile, choose_batch};

const LEVELS: [usize; 5] = [1, 2, 3, 5, 7];

fn geom_slot(p: f64, limit: usize, allow_zero: bool) -> BatchSlot {
    let mut marginals = Vec::with_capacity(limit);
    let mut s = 1.0;
    for _ in 0..limit {
        s *= p;
        marginals.push(s);
    }
    BatchSlot {
        limit,
        marginals,
        allow_zero,
    }
}

#[test]
fn moe_batch_choice() {
    let moe = MoeProfile {
        experts: 128,
        top_k: 8,
        moe_to_dense: 6.0,
    };
    assert!((moe.active_experts(1) - 8.0).abs() < 1e-6);
    assert!(moe.active_experts(8) > 50.0 && moe.active_experts(8) < 53.0);
    assert!(moe.active_experts(32) > 110.0 && moe.active_experts(32) < 114.0);
    assert!((moe.verify_scale(1) - 1.0).abs() < 1e-6);
    assert!(moe.verify_scale(32) > 3.2 && moe.verify_scale(32) < 3.8);

    let cost = (44.0, 8.0, 6.0);
    // High-acceptance solo and c=4 batches keep max K=7.
    let math = geom_slot(0.84, 7, false);
    assert_eq!(
        choose_batch(std::slice::from_ref(&math), &LEVELS, 0, cost, Some(moe)),
        vec![7]
    );
    assert_eq!(
        choose_batch(
            &[math.clone(), math.clone(), math.clone(), math.clone()],
            &LEVELS,
            0,
            cost,
            Some(moe)
        ),
        vec![7, 7, 7, 7]
    );

    // Lower-acceptance c=4 prose trims K to save MoE bandwidth.
    let prose = geom_slot(0.55, 7, false);
    let ks_prose = choose_batch(
        &[prose.clone(), prose.clone(), prose.clone(), prose.clone()],
        &LEVELS,
        0,
        cost,
        Some(moe),
    );
    assert!(
        ks_prose.iter().all(|&k| (1..=3).contains(&k)),
        "{ks_prose:?}"
    );

    // Mixed batch gives more drafts to high-acceptance slots.
    let ks_mix = choose_batch(
        &[math.clone(), math.clone(), prose.clone(), prose.clone()],
        &LEVELS,
        0,
        cost,
        Some(moe),
    );
    assert!(ks_mix[0] > ks_mix[2] && ks_mix[1] > ks_mix[3], "{ks_mix:?}");

    // Allow-zero skips drafts when acceptance collapses.
    let zero = geom_slot(0.05, 7, true);
    let ks_zero = choose_batch(
        &[zero.clone(), zero.clone(), zero.clone(), zero],
        &LEVELS,
        0,
        cost,
        Some(moe),
    );
    assert_eq!(ks_zero, vec![0, 0, 0, 0]);
}
