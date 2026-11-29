//! Unit tests for MoE profile and EMA batch choice.

use crate::moe::{BatchSlot, LatencyCal, MoeProfile, choose_batch};

const LEVELS: [usize; 5] = [1, 2, 3, 5, 7];

fn geom_slot(p: f64, limit: usize, allow_zero: bool) -> BatchSlot {
    let (mut marginals, mut s) = (Vec::with_capacity(limit), 1.0);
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
    let math = geom_slot(0.84, 7, false);
    let prose = geom_slot(0.55, 7, false);
    assert_eq!(
        choose_batch(
            std::slice::from_ref(&math),
            &LEVELS,
            0,
            cost,
            Some(moe),
            None
        ),
        vec![7]
    );
    assert_eq!(
        choose_batch(&vec![math.clone(); 4], &LEVELS, 0, cost, Some(moe), None),
        vec![7; 4]
    );
    let ks_prose = choose_batch(&vec![prose.clone(); 4], &LEVELS, 0, cost, Some(moe), None);
    assert!(
        ks_prose.iter().all(|&k| (1..=3).contains(&k)),
        "{ks_prose:?}"
    );
    let mix = [math.clone(), math, prose.clone(), prose];
    let ks_mix = choose_batch(&mix, &LEVELS, 0, cost, Some(moe), None);
    assert!(ks_mix[0] > ks_mix[2] && ks_mix[1] > ks_mix[3], "{ks_mix:?}");
    let ks_zero = choose_batch(
        &vec![geom_slot(0.05, 7, true); 4],
        &LEVELS,
        0,
        cost,
        Some(moe),
        None,
    );
    assert_eq!(ks_zero, vec![0; 4]);
}

#[test]
fn ema_cal_probe() {
    let moe = MoeProfile {
        experts: 128,
        top_k: 8,
        moe_to_dense: 6.0,
    };
    let cost = (44.0, 8.0, 6.0);
    let mut cal = LatencyCal::default();
    // Cold first sample is skipped, warm samples converge cleanly.
    for ms in [250.0, 70.0, 74.0] {
        cal.record_verify(8, ms);
    }
    assert!((cal.verify_ms(8, |_| 44.0) - 71.0).abs() < 1e-6);
    for (rows, ms) in [
        (64, 300.0),
        (64, 260.0),
        (64, 260.0),
        (16, 180.0),
        (16, 120.0),
        (16, 120.0),
    ] {
        cal.record_verify(rows, ms);
    }
    for ms in [20.0, 14.0, 14.0] {
        cal.record_draft(8, ms);
    }
    let slots = vec![geom_slot(0.55, 7, true); 8];
    let ks = choose_batch(&slots, &LEVELS, 0, cost, Some(moe), Some(&mut cal));
    assert!(ks.iter().all(|&k| k <= 2), "cliff ks={ks:?}");
    let low = vec![geom_slot(0.05, 7, true); 8];
    let mut cal_z = LatencyCal::default();
    for _ in 0..8 {
        assert_eq!(
            choose_batch(&low, &LEVELS, 0, cost, Some(moe), Some(&mut cal_z)),
            vec![0; 8]
        );
    }
    let probed = choose_batch(&low, &LEVELS, 0, cost, Some(moe), Some(&mut cal_z));
    assert!(probed.iter().all(|&k| k >= 1), "probed={probed:?}");
}
