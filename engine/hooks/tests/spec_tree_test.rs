use tessera_engine_hooks::sample::{Sampler, Sampling, Target, ThinkLimit, accept};
use tessera_engine_hooks::spec_tree::{
    MAX_TREE_NODES, SampledTreeVerify, SpecTree, SpecTreeConfig, TreeError, TreeVerifyResult,
    extract_spec_tree, extract_spec_tree_rows, verify_tree_greedy, verify_tree_sampled,
    verify_tree_weights,
};
use tessera_engine_hooks::{Allowed, Edit, Request, Rules};

fn next_u(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    ((*state >> 33) & 0x7fff_ffff) as f32 / (1u64 << 31) as f32
}

fn make_lattice(seed: u64, peaked: bool) -> (Vec<u32>, Vec<f32>) {
    let (n, k) = (15usize, 16usize);
    let mut cands = vec![0u32; n * k];
    let mut scores = vec![0.0f32; n * k * k];
    let mut st = seed;
    for s in 0..n {
        for c in 0..k {
            cands[s * k + c] = (100 + s * 32 + c) as u32;
        }
        for p in 0..k {
            for c in 0..k {
                let u = next_u(&mut st);
                let val = if peaked {
                    let base = if c == (p + s) % k {
                        4.0
                    } else if c == (p + s + 1) % k {
                        -0.5
                    } else {
                        -2.0
                    };
                    base + (u - 0.5) * 1.4
                } else {
                    (u - 0.5) * 2.2 - 0.15 * c as f32
                };
                scores[(s * k + p) * k + c] = val;
            }
        }
    }
    (cands, scores)
}

fn sample_branching_tree() -> SpecTree {
    let parents = vec![-1, 0, 0, 1, 1, 2, 3, 5];
    let mut ancestor_mask = vec![1u64; 8];
    let mut children = vec![Vec::new(); 8];
    for i in 1..8 {
        let p = parents[i] as usize;
        ancestor_mask[i] = ancestor_mask[p] | (1u64 << i);
        children[p].push(i);
    }
    SpecTree {
        tokens: vec![10, 20, 30, 40, 41, 50, 60, 70],
        parents,
        depths: vec![0, 1, 1, 2, 2, 2, 3, 3],
        ancestor_mask,
        cond_logp: vec![0.0; 8],
        cum_logp: vec![0.0; 8],
        children,
    }
}

fn assert_near(a: &[f32], b: &[f32], tol: f32) {
    assert_eq!(a.len(), b.len());
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        assert!((x - y).abs() <= tol, "idx {i}: {x} vs {y}");
    }
}

fn assert_linear_verify_parity(
    drafts: &[u32],
    base_logits: &[f32],
    vocab: usize,
    req: &Request,
    rules: &[Rules],
    fixed: usize,
    top_n: Option<usize>,
) {
    let tree = SpecTree::linear(7, drafts).unwrap();
    let (mut lt, mut ls) = (base_logits.to_vec(), base_logits.to_vec());
    let (mut st, mut ss) = (Sampler::of(req), Sampler::of(req));
    let got: SampledTreeVerify =
        verify_tree_sampled(&tree, &mut lt, vocab, &mut st, rules, fixed, top_n).unwrap();
    let (acc, bonus, lps) = ss.verify_lps(drafts, &mut ls, vocab, rules, fixed, top_n);
    assert_eq!(got.result.accepted_tokens, drafts[..acc]);
    assert_eq!(got.result.accepted_indices, (0..=acc).collect::<Vec<_>>());
    assert_eq!((got.result.bonus, got.logprobs, lt), (bonus, lps, ls));
    assert_eq!(st.unit(), ss.unit());
}

#[test]
fn extract_parity() {
    let cfg = SpecTreeConfig::default();
    let (pc, ps) = make_lattice(42, true);
    let mut seen16 = Vec::new();
    let pt = extract_spec_tree_rows(7, &pc, 15, 16, &cfg, |s, p| {
        seen16.push((s, p));
        let base = (s * 16 + p) * 16;
        Some(&ps[base..base + 16])
    });
    pt.validate().unwrap();
    assert_eq!(pt, extract_spec_tree(7, &pc, &ps, 15, 16, &cfg));
    // Budget 16 evaluates only 15 rows out of 240.
    assert_eq!(seen16.len(), 15);
    assert_eq!(
        pt.parents,
        [-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 2, 11, 0, 12]
    );
    assert_eq!(
        pt.tokens,
        [
            7, 100, 133, 167, 202, 238, 275, 297, 336, 360, 401, 427, 168, 454, 101, 203
        ]
    );
    assert_eq!(
        pt.depths,
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 3, 12, 1, 4]
    );
    assert_near(
        &pt.cum_logp[..5],
        &[0.0, -0.23502, -0.41683, -0.74433, -1.01901],
        1e-4,
    );
    // Budget 2 evaluates only root row (0, 0).
    let mut seen2 = Vec::new();
    let c2 = SpecTreeConfig { budget: 2, ..cfg };
    let t2 = extract_spec_tree_rows(7, &pc, 15, 16, &c2, |s, p| {
        assert_eq!((s, p), (0, 0), "eagerly touched unexpanded row ({s}, {p})");
        seen2.push((s, p));
        Some(&ps[..16])
    });
    assert_eq!((t2.len(), seen2), (2, vec![(0, 0)]));
    let (fc, fs) = make_lattice(99, false);
    let ft = extract_spec_tree(7, &fc, &fs, 15, 16, &cfg);
    ft.validate().unwrap();
    assert_eq!(
        ft.parents,
        [-1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    );
    assert_eq!(
        ft.tokens,
        [
            7, 102, 101, 103, 108, 109, 105, 100, 107, 110, 112, 113, 104, 115, 114, 106
        ]
    );
    // Frozen golden vectors from origin/main walk_lattice on both lattices.
    let mut seen_lin = Vec::new();
    let lin_p = extract_spec_tree_rows(7, &pc, 15, 16, &SpecTreeConfig::linear(16), |s, p| {
        seen_lin.push((s, p));
        let base = (s * 16 + p) * 16;
        Some(&ps[base..base + 16])
    });
    assert_eq!(seen_lin.len(), 15);
    assert_eq!(
        &lin_p.tokens[1..],
        &[
            100, 133, 167, 202, 238, 275, 297, 336, 360, 401, 427, 454, 498, 527, 557
        ]
    );
    assert_near(
        &lin_p.cond_logp[1..],
        &[
            -0.03620, -0.02386, -0.06695, -0.04825, -0.03268, -0.06919, -0.02813, -0.05704,
            -0.10057, -0.02718, -0.08488, -0.03800, -0.06689, -0.03661, -0.02579,
        ],
        1e-4,
    );
    let lin_f = extract_spec_tree(7, &fc, &fs, 15, 16, &SpecTreeConfig::linear(16));
    assert_eq!(
        &lin_f.tokens[1..],
        &[
            102, 133, 164, 197, 230, 262, 295, 325, 359, 388, 420, 452, 486, 516, 549
        ]
    );
    assert_near(
        &lin_f.cond_logp[1..],
        &[
            -1.56930, -1.65482, -1.45817, -1.26014, -1.52996, -1.82159, -1.62746, -1.39393,
            -1.67386, -1.51195, -1.73530, -1.84896, -1.67068, -1.16043, -1.47781,
        ],
        1e-4,
    );
}

#[test]
fn extract_edges() {
    let (pc, ps) = make_lattice(42, true);
    for m in [1usize, 2, 16, 32, 64, 100] {
        let cfg = SpecTreeConfig {
            budget: m,
            ..SpecTreeConfig::default()
        };
        let t = extract_spec_tree(5, &pc, &ps, 15, 16, &cfg);
        t.validate().unwrap();
        assert_eq!(t.len(), m.min(MAX_TREE_NODES));
    }
    assert!(SpecTree::linear(1, &vec![2; MAX_TREE_NODES - 1]).is_ok());
    assert_eq!(
        SpecTree::linear(1, &vec![2; MAX_TREE_NODES]),
        Err(TreeError::TooLarge {
            len: MAX_TREE_NODES + 1
        })
    );
    // Duplicate siblings deduplicate by highest score, masking NaN.
    let dup_cands = [42, 42, 42, 99];
    let mut dup_scores = [0.0f32; 16];
    dup_scores[..4].copy_from_slice(&[5.0, 4.0, f32::NAN, 1.0]);
    let cfg8 = |temp| SpecTreeConfig {
        budget: 8,
        temp,
        max_width: None,
    };
    assert_eq!(
        extract_spec_tree(1, &dup_cands, &dup_scores, 1, 4, &cfg8(1.5)).tokens,
        [1, 42, 99]
    );
    for t in [0.0f32, -1.0, f32::NAN] {
        let gt = extract_spec_tree(1, &dup_cands, &dup_scores, 1, 4, &cfg8(t));
        assert_eq!((gt.tokens, gt.cond_logp[1]), (vec![1, 42], 0.0));
    }
    // Positive infinity temp yields uniform probabilities over finite entries.
    let c4 = [10, 20, 30, 40];
    let mut f_scores = [0.0f32; 16];
    f_scores[..4].copy_from_slice(&[5.0, -3.0, f32::NAN, 1.0]);
    let ut = extract_spec_tree(1, &c4, &f_scores, 1, 4, &cfg8(f32::INFINITY));
    assert_eq!(ut.tokens, [1, 10, 20, 40]);
    assert_near(&ut.cond_logp[1..], &[-(3.0f32).ln(); 3], 1e-6);
    // Positive infinity scores split mass uniformly, or pick first greedily.
    let mut inf_scores = [0.0f32; 16];
    inf_scores[..4].copy_from_slice(&[1.0, f32::INFINITY, f32::NAN, f32::INFINITY]);
    let it = extract_spec_tree(1, &c4, &inf_scores, 1, 4, &cfg8(1.5));
    assert_eq!(it.tokens, [1, 20, 40]);
    assert_near(&it.cond_logp[1..], &[-(2.0f32).ln(); 2], 1e-6);
    let it0 = extract_spec_tree(1, &c4, &inf_scores, 1, 4, &cfg8(0.0));
    assert_eq!((it0.tokens, it0.cond_logp[1]), (vec![1, 20], 0.0));
    assert_eq!(
        extract_spec_tree(1, &c4, &[f32::NAN; 16], 1, 4, &cfg8(1.5)).tokens,
        [1]
    );
    assert_eq!(
        extract_spec_tree(9, &[], &[], 0, 0, &SpecTreeConfig::default()).tokens,
        [9]
    );
    let mut bad = sample_branching_tree();
    bad.parents[2] = 5;
    assert!(matches!(bad.validate(), Err(TreeError::BadParent { .. })));
    let mut dup = sample_branching_tree();
    dup.tokens[2] = dup.tokens[1];
    assert!(matches!(
        dup.validate(),
        Err(TreeError::DuplicateChild { .. })
    ));
}

#[test]
fn verify_greedy() {
    let tree = sample_branching_tree();
    let r0: TreeVerifyResult = verify_tree_greedy(&tree, &[99, 0, 0, 0, 0, 0, 0, 0]).unwrap();
    assert_eq!(
        (r0.accepted_indices, r0.accepted_tokens, r0.bonus),
        (vec![0], vec![], 99)
    );
    let rm = verify_tree_greedy(&tree, &[20, 41, 0, 0, 88, 0, 0, 0]).unwrap();
    assert_eq!(
        (rm.accepted_indices, rm.accepted_tokens, rm.bonus),
        (vec![0, 1, 4], vec![20, 41], 88)
    );
    let r1 = verify_tree_greedy(&tree, &[30, 0, 50, 0, 0, 70, 0, 88]).unwrap();
    assert_eq!(
        (r1.accepted_indices, r1.accepted_tokens, r1.bonus),
        (vec![0, 2, 5, 7], vec![30, 50, 70], 88)
    );
    for m in [1usize, 2, 16, 32] {
        let drafts: Vec<u32> = (0..m - 1).map(|i| 10 + i as u32).collect();
        let lin = SpecTree::linear(5, &drafts).unwrap();
        let mut ids: Vec<u32> = drafts.iter().copied().chain([999]).collect();
        if m > 2 {
            ids[m / 2] = 777;
        }
        let rl = verify_tree_greedy(&lin, &ids).unwrap();
        assert_eq!(
            (rl.accepted_tokens.len(), rl.bonus),
            accept(&drafts, Target::Ids(&ids))
        );
    }
}

#[test]
fn verify_sampled_linear_parity() {
    let (vocab, drafts) = (64usize, [11u32, 22, 33, 44]);
    let mut base = vec![0.0f32; 5 * vocab];
    let mut st = 2026u64;
    for (r, row) in base.chunks_exact_mut(vocab).enumerate() {
        for v in row.iter_mut() {
            *v = (next_u(&mut st) - 0.5) * 4.0;
        }
        if let Some(&d) = drafts.get(r) {
            row[d as usize] += 2.2;
        }
    }
    let samp = Sampling {
        temperature: 0.85,
        top_p: 0.9,
        top_k: 20,
        min_p: 0.05,
        seed: Some(1337),
    };
    let req_s = Request {
        sampling: samp,
        ..Request::default()
    };
    let req_g = Request {
        sampling: Sampling {
            seed: Some(42),
            ..Sampling::default()
        },
        ..Request::default()
    };
    let req_t = Request {
        sampling: samp,
        think: Some(ThinkLimit {
            open: 11,
            close: 33,
            budget: 1,
            inside: false,
        }),
        ..Request::default()
    };
    let rules: Vec<Rules> = vec![
        (Allowed::Any, vec![]),
        (
            Allowed::Few(vec![22, 23, 24]),
            vec![
                Edit {
                    id: 22,
                    add: 1.25,
                    rep: 1.0,
                },
                Edit {
                    id: 23,
                    add: 0.0,
                    rep: 1.5,
                },
            ],
        ),
        (Allowed::One(33), vec![]),
        (
            Allowed::Any,
            vec![Edit {
                id: 44,
                add: -0.75,
                rep: 1.2,
            }],
        ),
        (
            Allowed::Few(vec![5, 6, 7]),
            vec![Edit {
                id: 6,
                add: 0.4,
                rep: 1.0,
            }],
        ),
    ];
    for (req, r, fixed, top_n) in [
        (&req_s, &[][..], 0, Some(3)),
        (&req_s, &[], 0, None),
        (&req_g, &[], 0, Some(2)),
        (&req_t, &[], 0, Some(3)),
        (&req_s, &rules[..], 0, Some(3)),
        (&req_t, &rules[..], 1, Some(3)),
        (&req_t, &rules[..], 2, Some(2)),
    ] {
        assert_linear_verify_parity(&drafts, &base, vocab, req, r, fixed, top_n);
    }
}

#[test]
fn verify_sampled_branching() {
    let tree = sample_branching_tree();
    let vocab = 80usize;
    let mut logits = vec![-2.0f32; tree.len() * vocab];
    for (id, lv) in [(20usize, 1.4f32), (30, 0.9), (75, 0.6), (76, 0.1)] {
        logits[id] = lv;
    }
    let s0 = Sampler::new(Sampling {
        temperature: 1.0,
        seed: Some(55),
        ..Sampling::default()
    });
    let weights = vec![s0.weights(&mut logits[..vocab], None, &[]); tree.len()];
    let mut tree_rev = tree.clone();
    tree_rev.children[0].reverse();
    let u = [0.37, 0.11, 0.82, 0.5, 0.21, 0.63, 0.44, 0.77];
    assert_eq!(
        verify_tree_weights(&tree, &weights, &u).unwrap(),
        verify_tree_weights(&tree_rev, &weights, &u).unwrap()
    );
    let mut s_fix = Sampler::new(Sampling {
        temperature: 1.0,
        seed: Some(7),
        ..Sampling::default()
    });
    assert_eq!(
        verify_tree_sampled(&tree, &mut logits.clone(), vocab, &mut s_fix, &[], 1, None),
        Err(TreeError::Geometry)
    );
    // Joint 2-token and leaf unbiasedness with fresh random units.
    let jtree = SpecTree {
        tokens: vec![0, 1, 2, 3, 4],
        parents: vec![-1, 0, 0, 1, 2],
        depths: vec![0, 1, 1, 2, 2],
        ancestor_mask: vec![1, 3, 5, 11, 21],
        cond_logp: vec![0.0; 5],
        cum_logp: vec![0.0; 5],
        children: vec![vec![1, 2], vec![3], vec![4], vec![], vec![]],
    };
    jtree.validate().unwrap();
    let raw: [[f32; 6]; 5] = [
        [-0.4, 1.1, 0.9, -0.2, 0.1, -0.5],
        [0.2, -0.3, 0.4, 0.9, -0.1, 0.5],
        [-0.2, 0.6, -0.4, 0.1, 1.0, 0.3],
        [0.7, -0.1, 0.2, -0.4, 0.5, 0.0],
        [-0.3, 0.3, 0.8, 0.1, -0.2, 0.4],
    ];
    let jw: Vec<_> = raw
        .iter()
        .map(|r| s0.weights(&mut r.to_vec(), None, &[]))
        .collect();
    let mut sampler = Sampler::new(Sampling {
        temperature: 1.0,
        seed: Some(9001),
        ..Sampling::default()
    });
    let draws = 100_000usize;
    let (mut c1, mut c_b1, mut c_b2, mut c_l3, mut l3_n) = ([0; 6], [0; 6], [0; 6], [0; 6], 0usize);
    for _ in 0..draws {
        let units = std::array::from_fn::<f32, 5, _>(|_| sampler.unit());
        let res = verify_tree_weights(&jtree, &jw, &units).unwrap();
        let t1 = res.accepted_tokens.first().copied().unwrap_or(res.bonus);
        c1[t1 as usize] += 1;
        if t1 == 1 {
            let t2 = res.accepted_tokens.get(1).copied().unwrap_or(res.bonus);
            c_b1[t2 as usize] += 1;
            if t2 == 3 {
                c_l3[res.bonus as usize] += 1;
                l3_n += 1;
            }
        } else if t1 == 2 {
            let t2 = res.accepted_tokens.get(1).copied().unwrap_or(res.bonus);
            c_b2[t2 as usize] += 1;
        }
    }
    for x in 0..6usize {
        let u = x as u32;
        assert!((c1[x] as f32 / draws as f32 - jw[0].share(u)).abs() < 0.01);
        assert!((c_b1[x] as f32 / draws as f32 - jw[0].share(1) * jw[1].share(u)).abs() < 0.01);
        assert!((c_b2[x] as f32 / draws as f32 - jw[0].share(2) * jw[2].share(u)).abs() < 0.01);
        assert!((c_l3[x] as f32 / l3_n as f32 - jw[3].share(u)).abs() < 0.02);
    }
}
