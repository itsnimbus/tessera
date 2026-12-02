use super::prep_fuse::resolve_tile;
use super::{cuda_pre_ks, dtr_ks, dtr_tile, moe};
use tessera_graph::{Dim, DimName::Rows, Graph};
use tessera_lower::kept::Dense;
use tessera_lower::{Knobs, Pins, Tree};
use tessera_testkit::graphs::linear;

fn base_graph() -> Graph {
    linear(&[Dim::bounded(Rows, 64)], 128, 128)
}

fn tree_with<'a>(g: &'a Graph, kernel: &str, entries: &[(&str, u64)]) -> Tree<'a> {
    let mut knobs = Knobs::default();
    for &(name, val) in entries {
        knobs
            .set(&format!("{kernel}:{name}"), val)
            .unwrap_or_else(|e| panic!("set {kernel}:{name}={val} failed: {e}"));
    }
    let mut tree = Tree::new(g, 0, &[(Rows, 64)], &Pins::default(), &Dense).unwrap();
    tree.knobs = knobs;
    tree
}

#[test]
fn t7_tile_knobs() {
    let g = base_graph();
    let tile = |t: &Tree, m, n| resolve_tile(t, "trellis_turned", m, n, false);
    let base = tree_with(&g, "trellis_turned", &[]);
    for (m, n, want) in [
        (24, 1024, 32),
        (80, 2048, 128),
        (80, 1024, 64),
        (256, 3072, 128),
    ] {
        assert_eq!(tile(&base, m, n), Ok(want));
    }
    // T7 regression: default thresholds preserve tile-32 and wide-N.
    let same = tree_with(
        &g,
        "trellis_turned",
        &[("prefill_min_groups", 48), ("prefill_large_rows", 128)],
    );
    for (m, n, want) in [(24, 1024, 32), (80, 2048, 128), (80, 1024, 64)] {
        assert_eq!(tile(&same, m, n), Ok(want));
    }
    let forced = tree_with(&g, "trellis_turned", &[("prefill_tile", 64)]);
    assert_eq!(tile(&forced, 24, 1024), Ok(64));
    let bad = tree_with(&g, "trellis_turned", &[("prefill_tile", 96)]);
    assert!(tile(&bad, 24, 1024).is_err());

    let custom = tree_with(
        &g,
        "trellis_turned",
        &[
            ("prefill_tile32_max_rows", 64),
            ("prefill_wide_rows", 128),
            ("prefill_wide_cols", 4096),
        ],
    );
    for (m, n, want) in [(48, 2048, 32), (96, 2048, 64), (129, 4096, 128)] {
        assert_eq!(tile(&custom, m, n), Ok(want));
    }
}

#[test]
fn decode_schedule_knobs() {
    let g = base_graph();
    let ks = |t: &Tree, m| dtr_ks(m, 1024, 4096, t, "trellis_turned");
    let base = tree_with(&g, "trellis_turned", &[]);
    for (m, want) in [(2, 16), (4, 16), (20, 8)] {
        assert_eq!(ks(&base, m), want);
    }
    let only_large = tree_with(&g, "trellis_turned", &[("target_large", 16)]);
    assert_eq!((ks(&only_large, 4), ks(&only_large, 20)), (16, 2));

    let tuned = tree_with(
        &g,
        "trellis_turned",
        &[
            ("small_rows", 4),
            ("mid_rows", 8),
            ("target_mid", 32),
            ("split_cap_mid", 4),
            ("split_cap_large", 2),
        ],
    );
    for (m, want) in [(4, 4), (6, 4), (12, 2)] {
        assert_eq!(ks(&tuned, m), want);
    }
    for (m, want) in [(8, 8), (9, 16), (16, 16), (17, 32)] {
        assert_eq!(dtr_tile(&base, "trellis_mma", m), want);
    }
    let custom = tree_with(
        &g,
        "trellis_mma",
        &[("tile8_max_rows", 4), ("tile16_max_rows", 24)],
    );
    for (m, want) in [(4, 8), (5, 16), (24, 16), (25, 32)] {
        assert_eq!(dtr_tile(&custom, "trellis_mma", m), want);
    }
}

#[test]
fn prefill_moe_knobs() {
    let g = base_graph();
    let pks = |t: &Tree, m, n, tile| cuda_pre_ks(t, "trellis_turned", m, n, 4096, tile);
    let base = tree_with(&g, "trellis_pre_sk", &[]);
    assert_eq!(pks(&base, 64, 1024, 64), 8);
    assert_eq!(
        pks(
            &tree_with(&g, "trellis_pre_sk", &[("min_ibs", 64)]),
            64,
            1024,
            64
        ),
        1
    );
    assert_eq!(
        pks(
            &tree_with(&g, "trellis_pre_sk", &[("max_base", 8)]),
            64,
            1024,
            64
        ),
        1
    );

    let capped = tree_with(
        &g,
        "trellis_pre_sk",
        &[
            ("cap_small", 4),
            ("cap_t128", 2),
            ("cap", 4),
            ("target", 128),
        ],
    );
    assert_eq!(
        (pks(&capped, 64, 1024, 64), pks(&capped, 128, 3072, 128)),
        (4, 2)
    );
    let shifted = tree_with(&g, "trellis_pre_sk", &[("mid_base", 4), ("cap", 4)]);
    assert_eq!(pks(&shifted, 64, 1024, 64), 4);

    assert_eq!(moe::prefill_min_rows(&base, 8), 192);
    assert_eq!(
        (
            moe::prefill_bm(&base, 767, 8, true),
            moe::prefill_bm(&base, 768, 8, true)
        ),
        (64, 128)
    );
    for (rows, want) in [(31, 8), (32, 16), (96, 32)] {
        assert_eq!(moe::group_bm(&base, rows, 8), want);
    }
    let ratios = tree_with(
        &g,
        "picked_trellis",
        &[
            ("pre_min_rows_per_expert", 16),
            ("pre_bm_rows_per_expert", 32),
            ("group_bm32_per_expert", 8),
            ("group_bm16_per_expert", 2),
        ],
    );
    assert_eq!(moe::prefill_min_rows(&ratios, 8), 128);
    assert_eq!(moe::prefill_bm(&ratios, 256, 8, true), 128);
    assert_eq!(
        (moe::group_bm(&ratios, 16, 8), moe::group_bm(&ratios, 64, 8)),
        (16, 32)
    );

    let overrides = tree_with(
        &g,
        "picked_trellis",
        &[
            ("pre_min_rows_per_expert", 16),
            ("pre_min_rows", 512),
            ("pre_bm_rows_per_expert", 32),
            ("pre_bm", 64),
        ],
    );
    assert_eq!(moe::prefill_min_rows(&overrides, 8), 512);
    assert_eq!(moe::prefill_bm(&overrides, 512, 8, true), 64);
}
