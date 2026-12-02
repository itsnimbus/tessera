use super::*;
use tessera_guest::site::Input;

const PLAN_WORDS: usize = 1 + MAX_SLOTS * 50 + MOST_ROWS * PICKS * 2;
const SCORES_OFF: usize = PLAN_WORDS.next_multiple_of(4);

fn input(shape: Vec<usize>, form: &str, weight: Option<&str>, parts: Option<[usize; 2]>) -> Input {
    Input {
        dims: vec![None; shape.len()],
        shape,
        form: form.into(),
        weight: weight.map(|w| format!("moe.{w}")),
        share: None,
        outer: None,
        parts,
    }
}

fn site(rows: usize, experts: usize, hidden: usize, ffn: usize) -> Site {
    let mut inputs = vec![input(vec![rows, hidden], "f32", None, None)];
    for (i, field) in ROUTED.iter().enumerate() {
        let shape = match i {
            0 => vec![experts, hidden],
            5 => vec![experts, ffn],
            _ => vec![experts, hidden],
        };
        let form = match i {
            0 => "bf16",
            4 | 7 | 10 => "trellis_k3_mul1",
            _ => "f32",
        };
        inputs.push(input(shape, form, Some(field), None));
    }
    for (i, field) in SHARED.iter().enumerate() {
        let parts = if i == 2 { [ffn, hidden] } else { [hidden, ffn] };
        inputs.push(input(vec![], "trellis_k3_mul1", Some(field), Some(parts)));
    }
    Site::Region {
        kind: Kind::Moe,
        inputs,
        outputs: vec![rows * hidden],
        kept: vec![],
        sums: vec![],
        scalars: vec![],
        knobs: vec![],
    }
}

fn define(src: &str, name: &str) -> usize {
    let prefix = format!("#define {name} ");
    let line = src.lines().find(|l| l.starts_with(&prefix)).unwrap();
    line[prefix.len()..].trim().parse().unwrap()
}

fn plan_bytes(src: &str) -> usize {
    let from = src.find("struct Plan {").unwrap();
    let body = &src[from..];
    let body = &body[body.find('{').unwrap() + 1..body.find("};").unwrap()];
    let (mut off, mut max_align) = (0usize, 1usize);
    for raw in body.lines() {
        let line = raw.trim().trim_end_matches(';');
        if line.is_empty() {
            continue;
        }
        let mut parts = line.split_whitespace();
        let (elem, align) = match parts.next().unwrap() {
            "u8" => (1, 1),
            "u16" => (2, 2),
            "u32" | "float" => (4, 4),
            other => panic!("unexpected Plan field type {other}"),
        };
        let mut count = 1usize;
        for seg in parts.next().unwrap().split('[').skip(1) {
            let dim = seg.trim_end_matches(']');
            count *= match dim {
                "MAX_ROWS" => define(src, "MAX_ROWS"),
                "MAX_SLOTS" => define(src, "MAX_SLOTS"),
                "PICKS" => define(src, "PICKS"),
                n => n.parse().unwrap(),
            };
        }
        off = off.div_ceil(align) * align + elem * count;
        max_align = max_align.max(align);
    }
    off.div_ceil(max_align) * max_align
}

#[test]
fn offer_row_bounds() {
    for rows in [1, 8, 16, 32, 64, 128, 256, 512, 1024, 2048] {
        for experts in [256, 32] {
            let got = offer(&site(rows, experts, 512, 256)).expect("must accept");
            let split_pick = experts == 256 && (12..=64).contains(&rows);
            let base_len = if rows <= 32 || rows > 64 { 5 } else { 4 };
            assert_eq!(got.len(), base_len + usize::from(split_pick));
            let rks = if rows > 6 && rows <= 64 {
                let nb = experts / 32;
                let rm = rows.div_ceil(if rows > 32 { 64 } else { 32 });
                split_dim(512 / 64, 144usize.div_ceil(nb * rm).clamp(1, 12))
            } else if rows >= 64 && experts == 256 {
                1
            } else if rows >= 64 && experts % 64 == 0 {
                let rm = if rows >= 512 { 64 } else { 32 };
                let nb = experts / 64;
                split_dim(
                    512 / 32,
                    192usize.div_ceil(nb * rows.div_ceil(rm)).clamp(1, 8),
                )
            } else if rows > 6 {
                let nb = experts / 16;
                let rm = rows.div_ceil(16);
                split_dim(512 / 256, 128usize.div_ceil(nb * rm).max(1))
            } else {
                1
            };
            assert_eq!(
                got[0].len,
                if split_pick {
                    rows * experts * rks
                } else {
                    SCORES_OFF + rows * experts * rks
                }
            );
            let fc1_idx = 1 + usize::from(split_pick);
            let Shape::Grid { down, .. } = got[fc1_idx].shape else {
                panic!("fc1 must be grid");
            };
            let cap = if rows > 64 { 64 } else { 8 };
            assert!(down <= rows.div_ceil(cap) + MAX_SLOTS);
        }
    }
    assert!(offer(&site(0, 256, 512, 256)).is_none());
    assert!(offer(&site(2049, 256, 512, 256)).is_none());
    assert!(offer(&site(2049, 32, 512, 256)).is_none());
    let Shape::Grid { down: d512, .. } = offer(&site(512, 256, 512, 256)).unwrap()[1].shape else {
        panic!("fc1 must be grid");
    };
    assert_eq!(d512, 8 + 316);
    let Shape::Grid { down: d2048, .. } = offer(&site(2048, 256, 512, 256)).unwrap()[1].shape
    else {
        panic!("fc1 must be grid");
    };
    assert_eq!(d2048, 32 + 508);
    let Shape::Grid { down: d32, .. } = offer(&site(512, 32, 512, 256)).unwrap()[1].shape else {
        panic!("fc1 must be grid");
    };
    assert_eq!(d32, 8 + 47);
}

#[test]
fn plan_words_match() {
    let cu = include_str!("shared.cuh");
    assert_eq!(define(cu, "MAX_ROWS"), MOST_ROWS);
    assert_eq!(define(cu, "MAX_SLOTS"), MAX_SLOTS);
    assert_eq!(define(cu, "PICKS"), PICKS);
    assert_eq!(plan_bytes(cu), PLAN_WORDS * 4);
}

#[test]
fn mixed_fc_widths() {
    let mut s = site(1, 256, 512, 256);
    let Site::Region { inputs, .. } = &mut s else {
        panic!("region");
    };
    // Routed gate and up at K2, down at K3.
    inputs[5].form = "trellis_k2_mul1".into();
    inputs[8].form = "trellis_k2_mul1".into();
    inputs[11].form = "trellis_k3_mul1".into();
    let got = offer(&s).expect("must accept mixed fc1/fc2");
    assert!(matches!(
        got[1].counts[4],
        tessera_guest::site::Count::Fixed(2)
    ));
    assert!(matches!(
        got[3].counts[4],
        tessera_guest::site::Count::Fixed(3)
    ));
}

#[test]
fn moe_split_knobs() {
    let mut s = site(1, 256, 512, 256);
    assert!(offer(&s).unwrap()[0].defines.is_empty());
    let Site::Region { knobs, .. } = &mut s else {
        panic!("region");
    };
    knobs.push(("glm53_moe:ks1".into(), 2));
    knobs.push(("glm53_moe:route_min_blocks".into(), 4));
    knobs.push(("glm53_moe:fc1_min_blocks".into(), 6));
    let got = offer(&s).unwrap();
    assert!(matches!(
        got[1].counts[10],
        tessera_guest::site::Count::Fixed(2)
    ));
    assert!(
        got[0]
            .defines
            .iter()
            .any(|(k, v)| k == "ROUTE_MIN_BLOCKS" && v == "4")
    );
    assert!(
        got[1]
            .defines
            .iter()
            .any(|(k, v)| k == "FC1_MIN_BLOCKS" && v == "6")
    );
}

#[test]
fn route_gemv_dispatch() {
    for rows in 1..=6 {
        let got = offer(&site(rows, 256, 512, 256)).expect("must accept");
        assert_eq!(got[0].kernel, ROUTE_GEMV);
        assert_eq!(got[0].len, SCORES_OFF + rows * 256);
        assert!(matches!(
            got[0].shape,
            Shape::Grid {
                across: 128,
                down: 1,
                threads: 256
            }
        ));
    }
    let r7 = offer(&site(7, 256, 512, 256)).expect("must accept");
    assert_eq!(r7[0].kernel, ROUTE_TC_BF16);
    let mut f32_router = site(3, 256, 512, 256);
    if let Site::Region { inputs, .. } = &mut f32_router {
        inputs[1].form = "f32".into();
    }
    assert_eq!(offer(&f32_router).unwrap()[0].kernel, ROUTE);
    let small_exp = offer(&site(3, 32, 512, 256)).expect("must accept");
    assert_eq!(small_exp[0].kernel, ROUTE_GEMV);
    assert_eq!(small_exp[0].len, SCORES_OFF + 3 * 32);
    assert!(matches!(
        small_exp[0].shape,
        Shape::Grid {
            across: 16,
            down: 1,
            threads: 256
        }
    ));
}

#[test]
fn grid_shard_offer() {
    let mut s = site(64, 256, 512, 1024);
    let Site::Region { inputs, .. } = &mut s else {
        panic!("region");
    };
    for &idx in &[5usize, 6, 8, 9, 10] {
        inputs[idx].share = Some([1, 1024, 1024, 2048]);
    }
    inputs[11].share = Some([2, 1024, 1024, 2048]);
    for &idx in &[5usize, 8, 11] {
        inputs[idx].outer = Some([128, 128, 256]);
    }
    inputs[14].parts = Some([512, 512]);
    inputs[15].parts = Some([512, 512]);
    inputs[16].parts = Some([512, 512]);
    let got = offer(&s).expect("must accept 2D TPxEP");
    assert_eq!(got.len(), 6);
    assert_eq!(got[1].kernel, ROUTE_PICK);
    assert!(matches!(
        got[0].counts[5],
        tessera_guest::site::Count::Fixed(128)
    ));
    assert!(matches!(
        got[0].counts[6],
        tessera_guest::site::Count::Fixed(128)
    ));
    assert!(matches!(
        got[3].counts[2],
        tessera_guest::site::Count::Fixed(1024)
    ));
    let Shape::Grid { across, .. } = got[3].shape else {
        panic!("fc1_pf must be grid");
    };
    assert_eq!(across, 8);
}

#[test]
fn moe_extended_knobs() {
    let mut dec = site(4, 256, 512, 256);
    if let Site::Region { knobs, .. } = &mut dec {
        knobs.push(("glm53_moe:fc1_chunk".into(), 2));
        knobs.push(("glm53_moe:use_fc2_pf".into(), 1));
        knobs.push(("glm53_moe:pf2_wtile_bufs".into(), 1));
        knobs.push(("glm53_moe:pack_min_blocks".into(), 8));
        knobs.push(("glm53_moe:route_gemv_rows".into(), 2));
        knobs.push(("glm53_moe:route_tc_rm".into(), 64));
        knobs.push(("glm53_moe:route_split_pick".into(), 1));
        knobs.push(("glm53_moe:pick_min_blocks".into(), 6));
    }
    let got = offer(&dec).expect("must accept extended knobs");
    assert_eq!(got[0].kernel, ROUTE_TC_BF16);
    assert!(
        got[0]
            .defines
            .iter()
            .any(|(k, v)| k == "ROUTE_TC_BF16_RM" && v == "64u")
    );
    assert_eq!(got[1].kernel, ROUTE_PICK);
    assert!(
        got[1]
            .defines
            .iter()
            .any(|(k, v)| k == "ROUTE_PICK_MIN_BLOCKS" && v == "6")
    );
    assert_eq!(got[2].kernel, FC1);
    assert!(
        got[2]
            .defines
            .iter()
            .any(|(k, v)| k == "FC1_CHUNK" && v == "2u")
    );
    assert_eq!(got[3].kernel, SWIGLU_PACK);
    assert!(
        got[3]
            .defines
            .iter()
            .any(|(k, v)| k == "PACK_MIN_BLOCKS" && v == "8")
    );
    assert_eq!(got[4].kernel, FC2_PF);
    assert!(
        got[4]
            .defines
            .iter()
            .any(|(k, v)| k == "PF2_WTILE_BUFS_DEF" && v == "1u")
    );
    let mut bad = site(4, 256, 512, 256);
    if let Site::Region { knobs, .. } = &mut bad {
        knobs.push(("glm53_moe:fc1_chunk".into(), 3));
    }
    assert!(offer(&bad).is_none());
    let mut force_fc2 = site(4, 256, 512, 256);
    if let Site::Region { knobs, .. } = &mut force_fc2 {
        knobs.push(("glm53_moe:use_fc2_pf".into(), 0));
        knobs.push(("glm53_moe:finish_min_blocks".into(), 4));
    }
    let fc2_got = offer(&force_fc2).unwrap();
    assert_eq!(fc2_got[2].kernel, FC2);
    assert!(
        fc2_got
            .last()
            .unwrap()
            .defines
            .iter()
            .any(|(k, v)| k == "FINISH_MAX_THREADS" && v == "288")
    );
    let mut pf_fin = site(64, 256, 512, 256);
    if let Site::Region { knobs, .. } = &mut pf_fin {
        knobs.push(("glm53_moe:finish_min_blocks".into(), 4));
        knobs.push(("glm53_moe:pf2_k4_bbufs".into(), 1));
        knobs.push(("glm53_moe:inline_max_rows".into(), 32));
        knobs.push(("glm53_moe:route_tc_max_rows".into(), 32));
    }
    let pf_got = offer(&pf_fin).unwrap();
    assert_eq!(pf_got[0].kernel, ROUTE);
    assert_eq!(pf_got[1].kernel, FC1_TURN);
    assert!(
        pf_got[3]
            .defines
            .iter()
            .any(|(k, v)| k == "PF2_K4_BBUFS_DEF" && v == "1u")
    );
    assert!(
        pf_got
            .last()
            .unwrap()
            .defines
            .iter()
            .any(|(k, v)| k == "FINISH_MAX_THREADS" && v == "256")
    );
    let mut bad_bbufs = site(64, 256, 512, 256);
    if let Site::Region { knobs, .. } = &mut bad_bbufs {
        knobs.push(("glm53_moe:pf2_k4_bbufs".into(), 3));
    }
    assert!(offer(&bad_bbufs).is_none());
}

#[test]
fn route_cutoff_agreement() {
    type Case<'a> = (usize, &'a [(&'a str, u64)], &'a str, usize, Option<&'a str>);
    let cases: &[Case<'_>] = &[
        (7, &[("route_tc_max_rows", 0)], ROUTE, 32, None),
        (
            4,
            &[("route_gemv_rows", 2), ("route_tc_max_rows", 0)],
            ROUTE,
            32,
            Some("2u"),
        ),
        (
            7,
            &[("route_gemv_rows", 8), ("route_tc_max_rows", 0)],
            ROUTE_GEMV,
            128,
            None,
        ),
    ];
    for &(rows, kvs, kernel, across, gemv_def) in cases {
        let mut s = site(rows, 256, 512, 256);
        if let Site::Region { knobs, .. } = &mut s {
            for &(k, v) in kvs {
                knobs.push((format!("{NAME}:{k}"), v));
            }
        }
        let got = offer(&s).expect("must accept route cutoff case");
        assert_eq!(got[0].kernel, kernel);
        assert!(matches!(
            got[0].shape,
            Shape::Grid { across: a, down: 1, threads: 256 } if a == across
        ));
        let found = got[0]
            .defines
            .iter()
            .find(|(k, _)| k == "ROUTE_GEMV_MAX_ROWS")
            .map(|(_, v)| v.as_str());
        assert_eq!(found, gemv_def);
    }
}
