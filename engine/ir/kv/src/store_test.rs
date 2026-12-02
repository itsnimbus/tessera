use crate::store::{page_keys, shifted_page_keys};

#[test]
fn shifted_keys_causal() {
    let seed = [11, 17];
    let a = [1, 2, 3, 4, 5];
    let diff_first = [9, 2, 3, 4, 5];
    let diff_next = [1, 2, 3, 4, 9];
    assert_ne!(
        page_keys(seed, &a[..4], 4),
        page_keys(seed, &diff_first[..4], 4)
    );
    assert_ne!(
        shifted_page_keys(seed, &a, 4),
        shifted_page_keys(seed, &diff_first, 4)
    );
    assert_eq!(
        page_keys(seed, &a[..4], 4),
        page_keys(seed, &diff_next[..4], 4)
    );
    assert_ne!(
        shifted_page_keys(seed, &a, 4),
        shifted_page_keys(seed, &diff_next, 4)
    );
    assert!(shifted_page_keys(seed, &a[..4], 4).is_empty());
}
