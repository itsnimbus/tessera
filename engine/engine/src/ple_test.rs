use crate::testing::{engram_tables, ple_table, row};
use crate::{PleConfig, PleRowFormat, PleStore, PleTable, Row};
use tessera_graph::{Bf16, E4M3};

#[test]
fn ple_slot_reuse() {
    let (_, cfg) = ple_table();
    let fresh = [row(0, 5, 0), row(0, 7, 1)];
    let want = PleStore::open(cfg.clone())
        .unwrap()
        .fill(&fresh, 2)
        .unwrap();
    let mut reused = PleStore::open(cfg).unwrap();
    reused.fill(&[row(0, 3, 0)], 1).unwrap();
    let got = reused.fill(&fresh, 2).unwrap();
    assert_eq!(got.floats().unwrap(), want.floats().unwrap());
    // FP8 E4M3 PLE table read at a non-zero file offset.
    let dir = tessera_testkit::scratch(&format!("{}-ple-fp8", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let fp8_path = dir.join("ple_fp8.bin");
    let mut raw = vec![0xAAu8; 32];
    for r in 0..128usize {
        raw.push(E4M3::from((r % 16) as f32 * 0.25).0);
    }
    std::fs::write(&fp8_path, &raw).unwrap();
    let fp8_cfg = PleConfig::single(
        PleTable {
            path: fp8_path.clone(),
            data_offset: 32,
            format: PleRowFormat::Fp8(0.5),
            multipliers: vec![100003, 200003, 300007],
            offsets: (0..16).map(|h| h * 8).collect(),
            vocab_sizes: vec![8; 16],
            token_map: None,
        },
        15,
        1,
        32,
    );
    let mut store = PleStore::open(fp8_cfg).unwrap();
    let mut ids = [0u64; 16];
    store.hash_token(&[5], &mut ids);
    let out = store.fill(&[row(0, 5, 0)], 1).unwrap();
    let expected: Vec<f32> = ids
        .iter()
        .map(|&id| f32::from(E4M3(raw[32 + id as usize])) * 0.5)
        .collect();
    assert_eq!(out.floats().unwrap(), expected);
    let _ = std::fs::remove_file(fp8_path);
}

#[test]
fn ple_hash_orders() {
    let (_, base) = ple_table();
    let mut cfg = base.clone();
    cfg.tables[0].multipliers = vec![3, 5, 7, 11];
    cfg.tables[0].offsets = vec![0, 10, 20, 30, 40, 50];
    cfg.tables[0].vocab_sizes = vec![7, 9, 7, 9, 7, 9];
    let store = PleStore::open(cfg).unwrap();
    // The 4-gram reaches back to the EOS.
    let mut ids = [0u64; 6];
    store.hash_token(&[15, 4, 6, 8], &mut ids);
    let two = (8 * 3) ^ (6 * 5);
    let three = two ^ (4 * 7);
    let four = three ^ (15 * 11);
    let want = [two, two, three, three, four, four].map(|m: i64| m as u64);
    let got: Vec<u64> = (0..6)
        .map(|h| ids[h] - [0, 10, 20, 30, 40, 50][h])
        .collect();
    let sizes = [7, 9, 7, 9, 7, 9];
    assert_eq!(got, (0..6).map(|h| want[h] % sizes[h]).collect::<Vec<_>>());
    let mut uneven = base;
    uneven.tables[0].offsets = vec![0; 5];
    uneven.tables[0].vocab_sizes = vec![1; 5];
    assert!(PleStore::open(uneven).is_err());
}

#[test]
fn engram_row_scale() {
    let dir = tessera_testkit::scratch(&format!("{}-hy4-ple", std::process::id()));
    let cfg = engram_tables(&dir, 2);
    let mut store = PleStore::open(cfg.clone()).unwrap();

    // Out-of-range token 99 falls back to `pad_token`.
    let seq = [3u32, 31, 7, 99];
    let rows: Vec<Row> = seq
        .iter()
        .enumerate()
        .map(|(p, &tok)| row(0, tok, p as u32))
        .collect();
    let got = store.fill(&rows, rows.len()).unwrap();
    let vals = got.floats().unwrap();
    assert_eq!(got.shape, [4, 2 * 4 * 4]);

    // With `stop_at_eos=false`, `pad_token` does not truncate history.
    let mut ids = [0u64; 8];
    store.hash_token(&[3, 31, 7], &mut ids);
    for (ti, tbl) in cfg.tables.iter().enumerate() {
        let lut = tbl.token_map.as_ref().unwrap();
        let m0 = i64::from(lut[7]) * tbl.multipliers[0];
        let m1 = i64::from(lut[31]) * tbl.multipliers[1];
        let m2 = i64::from(lut[3]) * tbl.multipliers[2];
        let x2 = m0 ^ m1;
        let x3 = x2 ^ m2;
        for h in 0..2 {
            assert_eq!(
                ids[ti * 4 + h],
                (x2.rem_euclid(tbl.vocab_sizes[h]) + tbl.offsets[h]) as u64
            );
        }
        for h in 2..4 {
            assert_eq!(
                ids[ti * 4 + h],
                (x3.rem_euclid(tbl.vocab_sizes[h]) + tbl.offsets[h]) as u64
            );
        }
        let bytes = std::fs::read(&tbl.path).unwrap();
        for h in 0..4 {
            let rid = ids[ti * 4 + h] as usize;
            let raw = &bytes[rid * 128..rid * 128 + 6];
            let scale = f32::from(Bf16(u16::from_le_bytes([raw[4], raw[5]])));
            for d in 0..4 {
                let want = f32::from(E4M3(raw[d])) * scale;
                let got_v = vals[2 * 32 + ti * 16 + h * 4 + d];
                assert_eq!(got_v, want);
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn direct_token_table() {
    let dir = tessera_testkit::scratch(&format!("{}-ple-direct", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let f32_path = dir.join("embed_f32.bin");
    let mut raw = Vec::new();
    for tok in 0..4u32 {
        for d in 0..3u32 {
            raw.extend_from_slice(&((tok * 10 + d) as f32).to_le_bytes());
        }
    }
    std::fs::write(&f32_path, &raw).unwrap();
    let cfg = crate::PleConfig::direct(f32_path, 0, crate::PleRowFormat::F32, 4, 3, 8);
    let mut store = crate::PleStore::open(cfg).unwrap();
    let rows = [row(0, 2, 0), row(0, 0, 1), row(0, 3, 2)];
    let got = store.fill(&rows, 4).unwrap();
    let vals = got.floats().unwrap();
    assert_eq!(&vals[0..3], &[20.0, 21.0, 22.0]);
    assert_eq!(&vals[3..6], &[0.0, 1.0, 2.0]);
    assert_eq!(&vals[6..9], &[30.0, 31.0, 32.0]);
    assert_eq!(&vals[9..12], &[30.0, 31.0, 32.0]);
    let by_tok = store.fill_tokens(&[1, 3], 3).unwrap();
    let tv = by_tok.floats().unwrap();
    assert_eq!(&tv[0..3], &[10.0, 11.0, 12.0]);
    assert_eq!(&tv[3..6], &[30.0, 31.0, 32.0]);
    assert_eq!(&tv[6..9], &[30.0, 31.0, 32.0]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ple_parallel_spans() {
    let dir = tessera_testkit::scratch(&format!("{}-ple-spans", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let f32_path = dir.join("embed_20k.bin");
    // 20,480 rows at stride 300 exceed `COALESCE_BYTES`.
    let vocab = 20480u32;
    let mut raw = Vec::with_capacity((vocab as usize) * 16);
    for tok in 0..vocab {
        for d in 0..4u32 {
            raw.extend_from_slice(&((tok * 7 + d) as f32).to_le_bytes());
        }
    }
    std::fs::write(&f32_path, &raw).unwrap();
    let cfg = PleConfig::direct(f32_path, 0, PleRowFormat::F32, vocab as usize, 4, 16);
    let c0: Vec<Row> = (0..64u32).map(|p| row(0, p * 300 + 1, p)).collect();
    let c1: Vec<Row> = (0..64u32).map(|p| row(0, p * 300 + 101, 64 + p)).collect();
    let check = |vals: &[f32], add: u32| {
        for p in 0..64usize {
            let tok = (p as u32) * 300 + add;
            for d in 0..4usize {
                assert_eq!(vals[p * 4 + d], (tok * 7 + d as u32) as f32);
            }
        }
    };
    let mut store = PleStore::open(cfg.clone()).unwrap();
    check(store.fill(&c0, 64).unwrap().floats().unwrap(), 1);
    let mut want_id = [0u64; 1];
    PleStore::open(cfg)
        .unwrap()
        .hash_token(&[1234], &mut want_id);
    store.set_hint(c1.clone());
    store.start_hint(|n| n);
    let mut got_id = [0u64; 1];
    store.hash_token(&[1234], &mut got_id);
    assert_eq!(got_id, want_id);
    check(store.fill(&c1, 64).unwrap().floats().unwrap(), 101);
    store.hash_token(&[1234], &mut got_id);
    assert_eq!(got_id, want_id);
    assert!(store.fill(&[row(0, vocab - 1, 128)], 1).is_ok());
    let short_path = dir.join("short.bin");
    std::fs::write(&short_path, vec![0u8; 32]).unwrap();
    let short_cfg = PleConfig::direct(short_path, 0, PleRowFormat::F32, vocab as usize, 4, 16);
    assert!(PleStore::open(short_cfg).unwrap().fill(&c0, 64).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ple_prefetch_rollback() {
    let dir = tessera_testkit::scratch(&format!("{}-ple-rollback", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let f32_path = dir.join("ngram_rows.bin");
    let total_rows = 256u32;
    let mut raw = Vec::with_capacity((total_rows as usize) * 16);
    for r in 0..total_rows {
        for d in 0..4u32 {
            raw.extend_from_slice(&((r * 13 + d + 1) as f32).to_le_bytes());
        }
    }
    std::fs::write(&f32_path, &raw).unwrap();
    let mut cfg = PleConfig::single(
        PleTable {
            path: f32_path,
            data_offset: 0,
            format: PleRowFormat::F32,
            multipliers: vec![3, 5, 7],
            offsets: vec![0, 64, 128, 192],
            vocab_sizes: vec![61, 59, 53, 47],
            token_map: None,
        },
        0,
        4,
        16,
    );
    cfg.stop_at_eos = false;

    let c0 = [row(0, 10, 0), row(0, 20, 1), row(0, 30, 2), row(0, 40, 3)];
    let spec = [row(0, 99, 4), row(0, 88, 5)];
    // Skip pos 4 so stale history changes the hash.
    let actual = [row(0, 77, 5)];

    let mut clean = PleStore::open(cfg.clone()).unwrap();
    clean.fill(&c0, 4).unwrap();
    let want = clean.fill(&actual, 1).unwrap();

    // Confirm a leaked token at pos 4 changes output.
    let mut polluted = PleStore::open(cfg.clone()).unwrap();
    polluted.fill(&c0, 4).unwrap();
    polluted.fill(&spec[..1], 1).unwrap();
    let leaked = polluted.fill(&actual, 1).unwrap();
    assert_ne!(want.floats().unwrap(), leaked.floats().unwrap());

    let mut pref = PleStore::open(cfg.clone()).unwrap();
    pref.fill(&c0, 4).unwrap();
    pref.set_hint(spec.to_vec());
    pref.start_hint(|n| n);
    let mut ids_during = [0u64; 4];
    let mut ids_ref = [0u64; 4];
    pref.hash_token(&[10, 20, 30], &mut ids_during);
    clean.hash_token(&[10, 20, 30], &mut ids_ref);
    assert_eq!(ids_during, ids_ref);
    let got = pref.fill(&actual, 1).unwrap();
    assert_eq!(got.floats().unwrap(), want.floats().unwrap());
    let _ = std::fs::remove_dir_all(&dir);
}
