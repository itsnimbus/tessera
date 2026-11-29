use std::collections::HashMap;

use super::e4m3_cache::{CacheKey, CachedBuf, fits_budget, lru_victims, reserve_bytes};

fn key(id: u64) -> CacheKey {
    CacheKey {
        w_ptr: id,
        n: 640,
        k: 2560,
        count: 512,
        bits: 3,
    }
}

fn buf(ptr: u64, bytes: u64, last_used: u64, pinned: bool) -> Option<CachedBuf> {
    Some(CachedBuf {
        ptr,
        w_end: ptr + bytes,
        bytes,
        last_used,
        pinned,
    })
}

#[test]
fn budget_scales() {
    let total = 112u64 << 30;
    let res = reserve_bytes(total);
    assert_eq!(res, 14u64 << 30);
    assert!(fits_budget(800 << 20, res + (800 << 20), total));
    assert!(!fits_budget(800 << 20, res + (799 << 20), total));
}

#[test]
fn lru_evicts_oldest_unpinned() {
    let mut entries = HashMap::new();
    entries.insert(key(1), buf(1, 800, 1, true));
    entries.insert(key(2), buf(2, 800, 2, false));
    entries.insert(key(3), buf(3, 800, 5, false));
    entries.insert(key(4), buf(4, 800, 3, false));
    entries.insert(key(5), None);

    let v1 = lru_victims(&entries, 800).unwrap();
    assert_eq!(v1, vec![key(2)]);

    let v2 = lru_victims(&entries, 1200).unwrap();
    assert_eq!(v2, vec![key(2), key(4)]);

    // Pinned entry 1 stays, so 2500 cannot fit.
    assert!(lru_victims(&entries, 2500).is_none());
}
