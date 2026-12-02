use crate::ple_pre::{HC, HIDDEN, MAX_ROWS, rows_fit};

#[test]
fn ple_rows_bounds() {
    assert_eq!(rows_fit(0), None);
    assert_eq!(rows_fit(HC * HIDDEN - 1), None);
    assert_eq!(rows_fit(HC * HIDDEN), Some(1));
    assert_eq!(rows_fit(MAX_ROWS * HC * HIDDEN), Some(MAX_ROWS));
    assert_eq!(rows_fit((MAX_ROWS + 1) * HC * HIDDEN), None);
}
