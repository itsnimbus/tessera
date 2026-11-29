use crate::Row;
use crate::kept::Kept;
use crate::lanes::Lanes;
use tessera_kv::Move;

fn row(slot: u32, pos: u32) -> Row {
    Row {
        slot,
        token: pos,
        position: pos,
    }
}

#[test]
fn grow_rows_matches_single() {
    let (slots, context, pages, page) = (4, 128, 32, 16);
    let mut one = Kept::paged(slots, context, pages, page);
    let mut batched = Kept::paged(slots, context, pages, page);
    let mut lanes_one = Lanes::new(page, slots * (context / page), slots, pages);
    let mut lanes_batched = Lanes::new(page, slots * (context / page), slots, pages);
    let (s0, _) = one.admit(&[1, 2], 0).unwrap();
    let (s1, _) = one.admit(&[3, 4], 0).unwrap();
    assert_eq!(batched.admit(&[1, 2], 0).unwrap().0, s0);
    assert_eq!(batched.admit(&[3, 4], 0).unwrap().0, s1);
    let mut rows: Vec<Row> = (0..40).map(|p| row(s0, p)).collect();
    rows.extend((0..20).map(|p| row(s1, p)));
    rows.push(row(s0, 40));
    for r in &rows {
        if let (Some(ps), _) = one.grow(r.slot, r.position as usize + 1).unwrap() {
            lanes_one.set(r.slot, ps);
        }
    }
    batched.grow_rows(&rows, &mut lanes_batched).unwrap();
    assert_eq!(lanes_batched.pending(), lanes_one.pending());
    assert_eq!(batched.totals(), one.totals());
}

#[test]
fn tier_demote_reuse() {
    let (slots, context, page) = (2, 128, 16);
    let (kv_pages, idx_pages) = (4, 16);
    let mut lanes = Lanes::new_split(page, slots * (context / page), slots, kv_pages, idx_pages);
    lanes.enable_tier(idx_pages, Box::new(tessera_kv::Aged::default()));
    assert!(lanes.tiered());
    assert_eq!(lanes.pages(), idx_pages);
    let mut kept = Kept::paged(slots, context, lanes.pages(), page);
    let moves = std::cell::RefCell::new(Vec::new());
    let mut note = |kind, pairs: &[(u32, u32)]| {
        moves.borrow_mut().push((kind, pairs.len()));
        Ok(true)
    };
    let (s0, _) = kept.admit(&[1; 80], 0).unwrap();
    let rows0: Vec<Row> = (0..80).map(|p| row(s0, p)).collect();
    kept.grow_rows_tiered(&rows0[..64], &mut lanes, &mut note)
        .unwrap();
    assert!(moves.borrow().is_empty());
    // Five pages exceed four VRAM pages, demoting older pages.
    kept.grow_rows_tiered(&rows0[64..80], &mut lanes, &mut note)
        .unwrap();
    // The tail page's reserve starts one more copy.
    assert_eq!(*moves.borrow(), [(Move::Demote, 3), (Move::Depart, 1)]);
    let kv_tbl = lanes.pending()[0].1.to_vec();
    let host_bit = 1u32 << 30;
    assert!(kv_tbl[..5].iter().any(|&e| (e & host_bit) != 0));
    assert_eq!(kv_tbl[4] & host_bit, 0, "written tail page stays in VRAM");

    // Prefix reuse keeps host pages in host RAM.
    kept.finish(s0, (0..80).collect());
    let prompt: Vec<u32> = (0..80).chain([99]).collect();
    let (s1, skip) = kept.admit(&prompt, 80).unwrap();
    assert_eq!(skip, 80);
    kept.grow_rows_tiered(&[row(s1, 80)], &mut lanes, &mut note)
        .unwrap();
    assert_eq!(moves.borrow()[2..], [(Move::Settle, 0)]);
}

#[test]
fn tail_cow_adopt() {
    let (slots, context, page) = (2, 64, 16);
    let (kv_pages, idx_pages) = (4, 16);
    let mut lanes = Lanes::new_split(page, slots * (context / page), slots, kv_pages, idx_pages);
    lanes.enable_tier(idx_pages, Box::new(tessera_kv::Aged::default()));
    let mut kept = Kept::paged(slots, context, lanes.pages(), page);
    let mut allow = |_: Move, _: &[(u32, u32)]| Ok(true);
    let (s0, _) = kept.admit(&[1; 20], 0).unwrap();
    let rows0: Vec<Row> = (0..20).map(|p| row(s0, p)).collect();
    assert!(
        kept.grow_rows_tiered(&rows0, &mut lanes, &mut allow)
            .unwrap()
            .is_empty()
    );
    kept.finish(s0, (0..20).collect());
    let prompt: Vec<u32> = (0..20).chain([99]).collect();
    let (s1, skip) = kept.admit(&prompt, 20).unwrap();
    assert_eq!(skip, 20);
    let ops = kept
        .grow_rows_tiered(&[row(s1, 20)], &mut lanes, &mut allow)
        .unwrap();
    assert_eq!(ops.len(), 2);
    assert_eq!((ops[0].1.rows, ops[0].2), (4, Some(true)));
    assert_eq!((ops[1].1.rows, ops[1].2), (4, Some(false)));

    // Tight 1-slot pool adopts partial tail in place.
    let mut tight = Kept::paged(1, 32, 2, 16);
    let mut tight_lanes = Lanes::new(16, 2, 1, 2);
    let (t0, _) = tight.admit(&[1; 10], 0).unwrap();
    let r0: Vec<Row> = (0..10).map(|p| row(t0, p)).collect();
    tight.grow_rows(&r0, &mut tight_lanes).unwrap();
    tight.finish(t0, (0..10).collect());
    let (t1, tskip) = tight
        .admit(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 50], 10)
        .unwrap();
    assert_eq!(tskip, 10);
    assert!(
        tight
            .grow_rows(&[row(t1, 10)], &mut tight_lanes)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn exact_tail_adopt() {
    let mut dense = Kept::new(2, 32);
    let (d0, skip) = dense.admit_exact(&[1, 2, 3], 2).unwrap();
    assert_eq!(skip, 0);
    dense.finish_exact(d0, vec![1, 2, 3]);
    let (d1, skip) = dense.admit_exact(&[1, 2, 3, 4], 3).unwrap();
    assert_eq!((d1, skip), (d0, 3));
    dense.finish_exact(d1, vec![1, 2, 3, 4]);
    // Shorter prefix never rewinds an exact tail.
    let (_, miss) = dense.admit_exact(&[1, 2, 3], 2).unwrap();
    assert_eq!(miss, 0);

    let mut paged = Kept::paged(2, 64, 8, 16);
    let mut lanes = Lanes::new(16, 8, 2, 8);
    let (s0, _) = paged.admit_exact(&[1, 2, 3, 4], 3).unwrap();
    let (s1, _) = paged.admit_exact(&[9, 8, 7], 2).unwrap();
    let r0: Vec<Row> = (0..4).map(|p| row(s0, p)).collect();
    let r1: Vec<Row> = (0..3).map(|p| row(s1, p)).collect();
    paged.grow_rows(&r0, &mut lanes).unwrap();
    paged.grow_rows(&r1, &mut lanes).unwrap();
    paged.finish_exact(s0, vec![1, 2, 3, 4]);
    paged.finish_exact(s1, vec![9, 8, 7]);
    // Out-of-order continuations adopt their own physical slots.
    let (a0, k0) = paged.admit_exact(&[1, 2, 3, 4, 5], 4).unwrap();
    assert_eq!((a0, k0), (s0, 4));
    let (a1, k1) = paged.admit_exact(&[9, 8, 7, 6], 3).unwrap();
    assert_eq!((a1, k1), (s1, 3));
    assert_eq!(paged.totals().hits, 2);
}

#[test]
fn prompt_boundary_adopt() {
    let mut dense = Kept::new(2, 32).with_slack(4);
    let (s0, skip, restored) = dense.admit_exact_snap(&[1, 2, 3, 4], 3).unwrap();
    assert_eq!((skip, restored), (0, false));
    dense.finish_exact_prompt(s0, vec![1, 2, 3, 4, 5, 6], Some(4), 6);
    // Exact tail wins without snapshot restore.
    let (a0, k0, r0) = dense.admit_exact_snap(&[1, 2, 3, 4, 5, 6, 7], 6).unwrap();
    assert_eq!((a0, k0, r0), (s0, 6, false));
    dense.finish_exact_prompt(a0, vec![1, 2, 3, 4, 5, 6, 7, 8], Some(4), 8);
    // Diverging reply rewinds to prompt boundary within ring slack.
    let (a1, k1, r1) = dense.admit_exact_snap(&[1, 2, 3, 4, 9, 10], 5).unwrap();
    assert_eq!((a1, k1, r1), (s0, 4, true));
    // Overrunning ring slack disables prompt-boundary fallback.
    dense.finish_exact_prompt(a1, vec![1, 2, 3, 4, 9, 10], Some(4), 9);
    let (_, miss, r2) = dense.admit_exact_snap(&[1, 2, 3, 4, 11], 4).unwrap();
    assert_eq!((miss, r2), (0, false));

    let mut paged = Kept::paged(2, 64, 8, 4).with_slack(4);
    let mut lanes = Lanes::new(4, 8, 2, 8);
    let (p0, _, _) = paged.admit_exact_snap(&[1, 2, 3, 4, 5], 4).unwrap();
    let rows: Vec<Row> = (0..8).map(|p| row(p0, p)).collect();
    paged.grow_rows(&rows, &mut lanes).unwrap();
    paged.finish_exact_prompt(p0, vec![1, 2, 3, 4, 5, 6, 7, 8], Some(5), 8);
    let (p1, kp, rp) = paged.admit_exact_snap(&[1, 2, 3, 4, 5, 9], 5).unwrap();
    assert_eq!((p1, kp, rp), (p0, 5, true));
}

#[test]
fn row_buckets_compact() {
    use crate::row_bucket;
    assert_eq!((row_bucket(0), row_bucket(1), row_bucket(8)), (1, 1, 8));
    assert_eq!(
        (row_bucket(9), row_bucket(12), row_bucket(13)),
        (12, 12, 16)
    );
    assert_eq!(
        (row_bucket(17), row_bucket(58), row_bucket(64)),
        (24, 64, 64)
    );
    assert_eq!(
        (row_bucket(65), row_bucket(257), row_bucket(512)),
        (128, 512, 512)
    );
}
