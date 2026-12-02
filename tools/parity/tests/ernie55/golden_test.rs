#[test]
fn baidu_golden() {
    let (cos, diff) = super::check_baidu_golden();
    assert!(
        cos >= 0.99999 && diff < 1e-4,
        "Baidu golden mismatch: cos={cos:.7}, max_abs={diff:.6}"
    );
}
