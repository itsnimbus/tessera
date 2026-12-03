//! Tests for MoE route count dumper accumulation and JSON output.

use super::route_dump::RouteDump;
use std::path::PathBuf;

#[test]
fn route_dump_json() {
    let mut d = RouteDump::new(PathBuf::from("/tmp/unused.json"));
    d.set_moe_layers(2);
    d.accumulate(0, 4, 8, 2, &[0, 3, 0, 5, 3, 7, 0, 1], Some(vec![0.1; 8]));
    d.accumulate(1, 4, 8, 2, &[2, 2, 4, 6, 1, 1, 0, 7], None);
    d.accumulate(0, 1, 8, 2, &[3, 7], None);
    d.accumulate(1, 1, 8, 2, &[0, 4], None);
    let parsed: serde_json::Value = serde_json::from_str(&d.to_json()).unwrap();
    assert_eq!(parsed["moe_layers"], 2);
    assert_eq!(parsed["experts"], 8);
    assert_eq!(parsed["prefill_tokens"], 4);
    assert_eq!(parsed["decode_tokens"], 1);
    assert_eq!(parsed["prefill_counts"][0][0], 3);
    assert_eq!(parsed["prefill_counts"][0][3], 2);
    assert_eq!(parsed["decode_counts"][0][3], 1);
    assert_eq!(parsed["decode_counts"][1][4], 1);
    assert!(parsed["router_bias"][0].is_array());
    assert!(parsed["router_bias"][1].is_null());
}
