//! CUDA MXFP8 Tensor-Core QSA (`tessera_qsa_batch_fp8`) tests.

mod qsa_common;

use std::collections::HashSet;

use qsa_common::{
    Ctx, FP8_ENTRY, TC_ENTRY, build_qsa, cfg, check_edge, check_layouts, chunk, cuda_dev, entry_of,
    fp8_dev, open_with, sz, weights,
};
use tessera_attention as _;
use tessera_cuda_attention as _;
use tessera_device::Backend;
use tessera_interp::Tensor;
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM};
use tessera_lower::{Compute, Device, Pins, Settings, kept, lower};
use tessera_run_device::testing::runs;
use tessera_testkit::Noise;

fn has_mx8(s: &Settings) -> bool {
    s.gpu() == Some(Backend::Cuda) && Device::guess(s).platform.mxfp8_tile().is_some()
}

fn recall(got: &[usize], exact: &[usize], picks: usize, c: usize) -> f64 {
    let (mut h, mut tot) = (0usize, 0usize);
    for (a, b) in got.chunks_exact(picks).zip(exact.chunks_exact(picks)) {
        let s = |x: &[usize]| -> HashSet<_> {
            x.iter()
                .copied()
                .filter(|&v| v != u32::MAX as usize)
                .map(|v| v / c)
                .collect()
        };
        let (sa, sb) = (s(a), s(b));
        h += sa.intersection(&sb).count();
        tot += sb.len();
    }
    if tot == 0 { 1.0 } else { h as f64 / tot as f64 }
}

#[test]
fn fast_qsa_fp8_selection() {
    check_layouts("sm_121", fp8_dev, FP8_ENTRY);
    let v2 = "tessera_qsa_batch_v2";
    let table = [
        ("sm_75", v2, v2),
        ("sm_80", TC_ENTRY, TC_ENTRY),
        ("sm_89", TC_ENTRY, TC_ENTRY),
        ("sm_90", TC_ENTRY, TC_ENTRY),
        ("sm_100", TC_ENTRY, TC_ENTRY),
        ("sm_120", TC_ENTRY, FP8_ENTRY),
        ("sm_121", TC_ENTRY, FP8_ENTRY),
    ];
    let graph = build_qsa([2, 2048, 2048, 4, 128], cfg(4, 64, 64), true, false);
    for (arch, def, opt) in table {
        let dev = cuda_dev(arch).pinned(Pins::all(BF16_FORM).kept(FP8_FORM));
        let mut exact_opt = dev.clone();
        exact_opt.knobs.parse("fast_qsa:fp8_score=1").unwrap();
        let bf16 = dev.clone().with_compute(Compute::Bf16);
        let opted = fp8_dev(&dev);
        for rows in [1u64, 8, 64, 2048] {
            let dims = sz(2, 2048, rows);
            assert_eq!(entry_of(&lower(&graph, 0, &dims, &exact_opt).unwrap()), v2);
            assert_eq!(entry_of(&lower(&graph, 0, &dims, &bf16).unwrap()), def);
            assert_eq!(entry_of(&lower(&graph, 0, &dims, &opted).unwrap()), opt);
        }
    }
    let big_h = build_qsa(
        [1, 64, 1, u64::from(u32::MAX) - 2, 64],
        cfg(4, 8, 0),
        true,
        false,
    );
    let sm121 = fp8_dev(&cuda_dev("sm_121").pinned(Pins::all(BF16_FORM).kept(FP8_FORM)));
    assert_eq!(
        entry_of(&lower(&big_h, 0, &sz(1, 64, 1), &sm121).unwrap()),
        TC_ENTRY
    );
}

#[test]
fn qsa_fp8_shapes_parity() {
    let cases = [
        (2, 64, 4, 128, cfg(4, 16, 64), true),
        (1, 96, 16, 256, cfg(4, 16, 64), true),
        (1, 96, 24, 256, cfg(4, 12, 64), false),
        (2, 48, 1, 12, cfg(2, 4, 8), true),
        (2, 48, 3, 20, cfg(4, 12, 16), true),
        (1, 64, 5, 36, cfg(4, 12, 16), false),
        (1, 64, 7, 136, cfg(4, 12, 64), true),
        (1, 320, 4, 128, cfg(4, 32, 64), true),
    ];
    for s in runs().into_iter().filter(has_mx8) {
        Ctx(&s, fp8_dev, FP8_ENTRY).shapes(&cases, 511, |a, e, q, ci| {
            assert!(
                recall(a, e, q.picks() as usize, q.compress as usize) >= 0.96,
                "case={ci}"
            );
        });
    }
}

#[test]
fn qsa_fp8_ragged_parity() {
    let ps = [Pins::all(BF16_FORM).activations(BF16_FORM).kept(FP8_FORM)];
    for s in runs().into_iter().filter(has_mx8) {
        Ctx(&s, fp8_dev, FP8_ENTRY).ragged(&[true], &ps, |a, e, _, _, lbl| {
            assert!(
                recall(a, e, cfg(4, 12, 64).picks() as usize, 4) >= 0.96,
                "{lbl}"
            );
        });
    }
}

fn run_paged(
    s: &Settings,
    dims: [u64; 5],
    bw: (u32, u32),
    pos: &[(usize, usize)],
    seed: u64,
    pages: Option<&[u32]>,
    rand: bool,
) -> f64 {
    let (q, d) = (cfg(4, bw.0, bw.1), sz(dims[0], dims[1], dims[2]));
    let g = build_qsa(dims, q, true, true);
    let mut n = Noise(seed);
    let (wt, f) = (weights(&g, &d, &mut n), chunk(&g, pos, &mut n));
    let vs: Vec<_> = f.iter().map(Tensor::view).collect();
    let pins = Pins::all(BF16_FORM).activations(BF16_FORM).kept(BF16_FORM);
    let mut de = Device::guess(s).pinned(pins);
    de.kept = &kept::PAGED16;
    let run = |dev: &Device| {
        open_with(lower(&g, 0, &d, dev).unwrap(), s, &wt, pages, rand)
            .run(&vs)
            .unwrap()[0]
            .indices()
            .unwrap()
    };
    recall(&run(&fp8_dev(&de)), &run(&de), q.picks() as usize, 4)
}

#[test]
fn qsa_fp8_outlier_recall() {
    let (ctx, rows, h, dim) = (4096usize, 512usize, 4usize, 128usize);
    let (q, d) = (cfg(4, 256, 64), sz(1, ctx as u64, rows as u64));
    let g = build_qsa([1, ctx as u64, rows as u64, 4, 128], q, true, true);
    let w = [Tensor::f32(vec![dim], vec![0.0; dim])];
    let mut rng: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut nu = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        ((rng >> 40) as f32) / 16_777_216.0 - 0.5
    };
    let chunks: Vec<_> = (0..ctx / rows)
        .map(|ch| {
            let (mut qi, mut kr) = (vec![0.0f32; rows * h * dim], vec![0.0f32; rows * dim]);
            for r in 0..rows {
                let b = (ch * rows + r) / 4;
                for j in 0..dim {
                    let s = if matches!(j, 3 | 37 | 99) { 200.0 } else { 1.0 };
                    let bump = if b % 13 == 0 && j == 64 + (b % 32) {
                        25.0
                    } else {
                        0.0
                    };
                    kr[r * dim + j] = nu() * s + bump;
                    for hi in 0..h {
                        let qs = if (j == 3 && hi == 0) || (j == 37 && hi == 2) {
                            350.0
                        } else {
                            1.0
                        };
                        let qb = if j == 64 + ((r + hi * 7) % 32) {
                            12.0
                        } else {
                            0.0
                        };
                        qi[(r * h + hi) * dim + j] = nu() * qs + qb;
                    }
                }
            }
            let pos = (0..rows as u32).map(|i| (ch * rows) as u32 + i).collect();
            vec![
                Tensor::f32(vec![rows, h, dim], qi),
                Tensor::f32(vec![rows, dim], kr),
                Tensor::u32(vec![rows], vec![0; rows]),
                Tensor::u32(vec![rows], pos),
            ]
        })
        .collect();
    let pins = Pins::all(BF16_FORM).activations(BF16_FORM).kept(BF16_FORM);
    for s in runs().into_iter().filter(has_mx8) {
        let de = Device::guess(&s).pinned(pins.clone());
        let mut re = open_with(lower(&g, 0, &d, &de).unwrap(), &s, &w, None, false);
        let mut rf = open_with(
            lower(&g, 0, &d, &fp8_dev(&de)).unwrap(),
            &s,
            &w,
            None,
            false,
        );
        for (ci, f) in chunks.iter().enumerate() {
            let vs: Vec<_> = f.iter().map(Tensor::view).collect();
            let e = re.run(&vs).unwrap()[0].indices().unwrap();
            let a = rf.run(&vs).unwrap()[0].indices().unwrap();
            assert!(
                recall(&a, &e, q.picks() as usize, 4) >= 0.95,
                "outlier ch={ci}"
            );
        }
    }
}

#[test]
fn qsa_fp8_btiles_parity() {
    let pos: Vec<_> = (0..64).map(|i| (0, 16_320 + i)).collect();
    for s in runs().into_iter().filter(has_mx8) {
        assert!(
            run_paged(
                &s,
                [1, 16_384, 64, 4, 128],
                (256, 64),
                &pos,
                4242,
                None,
                true
            ) >= 0.96
        );
    }
}

#[test]
fn qsa_fp8_edge_parity() {
    check_edge(true, None);
    for s in runs().into_iter().filter(has_mx8) {
        check_edge(true, Some(&Ctx(&s, fp8_dev, FP8_ENTRY)));
    }
}

#[test]
fn qsa_fp8_unmapped_paged16() {
    let np = u32::MAX;
    let p0 = vec![0, np, np, np, np, np, np, np];
    let p1: Vec<u32> = (0..256).map(|p| if p < 130 { p } else { np }).collect();
    let cases: [([u64; 5], u32, &[u32]); 2] = [
        ([2, 64, 16, 4, 128], 8, &p0),
        ([1, 4096, 2080, 4, 128], 64, &p1),
    ];
    for s in runs().into_iter().filter(has_mx8) {
        for (ci, (dims, b, pages)) in cases.iter().enumerate() {
            let pos: Vec<_> = (0..dims[2] as usize).map(|p| (0, p)).collect();
            let r = run_paged(
                &s,
                *dims,
                (*b, 32),
                &pos,
                990 + ci as u64,
                Some(pages),
                false,
            );
            assert!(r >= 0.96, "unmapped case={ci}");
        }
    }
}

#[test]
fn qsa_fp8_tied_topk() {
    let (ctx, h, dim, q) = (4096usize, 4usize, 128usize, cfg(4, 512, 0));
    let g = build_qsa(
        [1, ctx as u64, ctx as u64, h as u64, dim as u64],
        q,
        false,
        false,
    );
    let w = [Tensor::f32(vec![dim], vec![0.0; dim])];
    let (mut qi, mut kr) = (vec![0.0f32; ctx * h * dim], vec![0.0f32; ctx * dim]);
    for r in 0..ctx {
        qi[r * h * dim] = 1.0;
        kr[r * dim] = 1.0;
    }
    let f = [
        Tensor::f32(vec![ctx, h, dim], qi),
        Tensor::f32(vec![ctx, dim], kr),
        Tensor::u32(vec![ctx], vec![0; ctx]),
        Tensor::u32(vec![ctx], (0..ctx as u32).collect()),
    ];
    for s in runs().into_iter().filter(has_mx8) {
        let de = Device::guess(&s).pinned(Pins::all(F32_FORM));
        let (e, a) = Ctx(&s, fp8_dev, FP8_ENTRY).pair(&g, &sz(1, 4096, 4096), &w, &f, &de);
        assert_eq!(a, e);
        let p = q.picks() as usize;
        assert_eq!(
            &a[(ctx - 1) * p..(ctx - 1) * p + 512],
            &(0..512usize).collect::<Vec<_>>()[..]
        );
    }
}
