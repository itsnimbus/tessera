use super::table::{Entry, Target, acts, span, value};
use crate::{Knob, Knobs, register_knob};

const fn entry(
    value: usize,
    rows: Option<(u64, u64)>,
    chip: Option<&'static str>,
) -> Entry<'static> {
    Entry {
        name: "k",
        value,
        rows,
        chip,
        fault: "",
    }
}

const BASE: [Entry; 2] = [
    entry(2, Some(span(24..=32)), None),
    entry(3, None, Some("sm_100")),
];

fn at(rows: u64, chip: &str) -> Target<'_> {
    Target { rows, chip }
}

#[test]
fn last_match_wins() {
    let pick = |rows, chip| value("k", Some(1), [&BASE, &[]], None, &at(rows, chip));
    assert_eq!(pick(8, ""), Some(1));
    assert_eq!(pick(24, ""), Some(2));
    assert_eq!(pick(33, ""), Some(1));
    assert_eq!(pick(24, "sm_100"), Some(3));
    assert_eq!(value("other", None, [&BASE, &[]], None, &at(24, "")), None);
}

#[test]
fn idle_entries_show() {
    let acts_on = |upper: &[Entry]| acts(Some(1), [&BASE[..1], upper], upper.len() - 1);
    // Equal to the value under it, for each plan.
    assert!(!acts_on(&[entry(1, Some((4, 8)), None)]));
    assert!(!acts_on(&[entry(2, Some((25, 30)), None)]));
    assert!(!acts(Some(1), [&BASE, &[BASE[1]]], 0));
    // One row of the range differs, or one chip does.
    assert!(acts_on(&[entry(2, Some((25, 33)), None)]));
    assert!(acts(Some(1), [&BASE, &[entry(2, Some((25, 30)), None)]], 0));
    // A duplicate, then an entry a later one hides.
    assert!(!acts_on(&[entry(5, None, None), entry(5, None, None)]));
    let hidden = [entry(5, Some((4, 8)), None), entry(6, Some((2, 9)), None)];
    assert!(!acts(Some(1), [&BASE, &hidden], 0));
    assert!(acts(Some(1), [&BASE, &hidden], 1));
}

#[test]
fn flags_take_tests() {
    register_knob(Knob {
        kernel: "table_test",
        name: "k",
        least: 1,
        most: 9,
        default: None,
    });
    let mut knobs = Knobs::default();
    knobs.parse("table_test:k=5").unwrap();
    knobs.parse("table_test:k=2,rows=16..32").unwrap();
    knobs.parse("table_test:k=3,chip=sm_100,rows=32").unwrap();
    assert_eq!(knobs.at("table_test", "k", &at(8, "")), Some(5));
    assert_eq!(knobs.at("table_test", "k", &at(32, "")), Some(2));
    assert_eq!(knobs.at("table_test", "k", &at(32, "sm_100")), Some(3));
    assert_eq!(knobs.get("table_test", "k"), Some(5));
    let idle = knobs.parse("table_test:k=2,rows=20..24").unwrap_err();
    assert!(idle.contains("k=2,rows=20..24` changes"), "{idle}");
    let typo = knobs.parse("table_test:k=4,chip=sm100").unwrap_err();
    assert!(typo.contains("chip `sm100` is outside"), "{typo}");
    let bad = ["table_test:k=4,cols=3", "table_test:k=4,rows=9..3"];
    assert!(bad.iter().all(|flag| knobs.parse(flag).is_err()));
}
