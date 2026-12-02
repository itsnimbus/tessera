//! CUDA MXFP8 Tensor-Core QSA (`tessera_qsa_batch_fp8`) selection, parity, and recall tests.

mod qsa_common;

use std::collections::HashSet;

use qsa_common::{
    INDEX_DIM, INDEX_HEADS, batch_entry, build_ragged_qsa, cuda_dev, fill_ragged_feeds,
    open_loaded, qsa_cfg,
};
use tessera_attention as _;
use tessera_cuda_attention as _;
use tessera_device::Backend;
use tessera_graph::{DType, DimName, TensorType};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM};
use tessera_lower::{Compute, Device, Pins, Settings, kept, lower};
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, fill};

use DimName::{Context, Rows, Seqs};

fn has_cuda_mxfp8(settings: &Settings) -> bool {
    settings.gpu() == Some(Backend::Cuda) && Device::guess(settings).platform.mxfp8_tile().is_some()
}

fn topk_block_recall(got: &[usize], exact: &[usize], picks: usize, compress: usize) -> f64 {
    let rows = got.len() / picks;
    let mut hits = 0usize;
    let mut total = 0usize;
    for r in 0..rows {
        let a = &got[r * picks..(r + 1) * picks];
        let b = &exact[r * picks..(r + 1) * picks];
        let set_b: HashSet<usize> = b
            .iter()
            .copied()
            .filter(|&v| v != u32::MAX as usize)
            .map(|v| v / compress)
            .collect();
        let set_a: HashSet<usize> = a
            .iter()
            .copied()
            .filter(|&v| v != u32::MAX as usize)
            .map(|v| v / compress)
            .collect();
        hits += set_a.intersection(&set_b).count();
        total += set_b.len();
    }
    if total == 0 {
        1.0
    } else {
        hits as f64 / total as f64
    }
}

#[test]
fn fast_qsa_fp8_selection() {
    let g_qwen = build_ragged_qsa([2, 2048, 2048, 4, 128], qsa_cfg(4, 64, 64), true, false);
    for rows in [1u64, 8, 16, 64, 2048] {
        let sz = [(Seqs, 2), (Context, 2048), (Rows, rows)];
        for (arch, want_bf16) in [
            ("sm_75", "tessera_qsa_batch_v2"),
            ("sm_80", "tessera_qsa_batch_tc"),
            ("sm_86", "tessera_qsa_batch_tc"),
            ("sm_87", "tessera_qsa_batch_tc"),
            ("sm_89", "tessera_qsa_batch_tc"),
            ("sm_90", "tessera_qsa_batch_tc"),
            ("sm_100", "tessera_qsa_batch_tc"),
            ("sm_120", "tessera_qsa_batch_fp8"),
            ("sm_121", "tessera_qsa_batch_fp8"),
        ] {
            let base = cuda_dev(arch).pinned(Pins::all(BF16_FORM).kept(FP8_FORM));
            let p_exact = lower(&g_qwen, 0, &sz, &base).unwrap();
            let p_bf16 = lower(&g_qwen, 0, &sz, &base.clone().with_compute(Compute::Bf16)).unwrap();
            assert_eq!(
                batch_entry(&p_exact),
                "tessera_qsa_batch_v2",
                "{arch} exact"
            );
            assert_eq!(batch_entry(&p_bf16), want_bf16, "{arch} bf16 rows={rows}");
        }
    }
    // Cached/uncached across all KV forms and cache layouts on sm_120/sm_121.
    let sz = [(Seqs, 2), (Context, 64), (Rows, 32)];
    for cached in [false, true] {
        let g = build_ragged_qsa([2, 64, 32, 4, 128], qsa_cfg(4, 16, 64), cached, false);
        for kv_form in [F32_FORM, BF16_FORM, FP8_FORM] {
            for lay in [
                kept::DENSE,
                &kept::PAGED16 as &'static dyn kept::Layout,
                kept::RING,
            ] {
                let mut dev = cuda_dev("sm_121")
                    .pinned(Pins::default().kept(kv_form))
                    .with_compute(Compute::Bf16);
                dev.kept = lay;
                let p = lower(&g, 0, &sz, &dev).unwrap();
                assert_eq!(batch_entry(&p), "tessera_qsa_batch_fp8");
            }
        }
    }
    // Shallow cached all_blocks stays on 1-launch v2 expand.
    let g_all = build_ragged_qsa([2, 64, 16, 4, 128], qsa_cfg(4, 64, 64), true, false);
    let dev121 = cuda_dev("sm_121")
        .pinned(Pins::all(BF16_FORM).kept(FP8_FORM))
        .with_compute(Compute::Bf16);
    let p_all = lower(&g_all, 0, &[(Seqs, 2), (Context, 64), (Rows, 16)], &dev121).unwrap();
    assert_eq!(batch_entry(&p_all), "tessera_qsa_batch_v2");
    let step = p_all
        .steps
        .iter()
        .find(|s| s.kernel.name() == "fast_qsa_batch")
        .unwrap();
    assert_eq!(step.kernel.launches(step).len(), 1);
}

#[test]
fn qsa_fp8_shapes_parity() {
    // Diverse head counts, odd/unaligned dims, multi-batch rows, cached & uncached.
    let cases = [
        (2u64, 64u64, 4u64, 128u64, qsa_cfg(4, 16, 64), true),
        (1, 96, 16, 256, qsa_cfg(4, 16, 64), true),
        (1, 96, 24, 256, qsa_cfg(4, 12, 64), false),
        (2, 48, 1, 12, qsa_cfg(2, 4, 8), true),
        (2, 48, 3, 20, qsa_cfg(4, 12, 16), true),
        (1, 64, 5, 36, qsa_cfg(4, 12, 16), false),
        (1, 64, 7, 136, qsa_cfg(4, 12, 64), true),
        (1, 320, 4, 128, qsa_cfg(4, 32, 64), true),
    ];
    for settings in runs() {
        if !has_cuda_mxfp8(&settings) {
            continue;
        }
        for (ci, &(seqs, ctx, heads, dim, cfg, cached)) in cases.iter().enumerate() {
            let rows = seqs * ctx;
            let g = build_ragged_qsa([seqs, ctx, rows, heads, dim], cfg, cached, true);
            let sizes = [(Seqs, seqs), (Context, ctx), (Rows, rows)];
            let (w, feeds) = fill_ragged_feeds(&g, seqs, ctx, 511 + ci as u64 * 23);
            let views: Vec<_> = feeds.iter().map(Tensor::view).collect();
            let pins = Pins::all(BF16_FORM).activations(BF16_FORM).kept(BF16_FORM);
            let dev_exact = Device::guess(&settings).pinned(pins);
            let dev_fp8 = dev_exact.clone().with_compute(Compute::Bf16);
            let p_exact = lower(&g, 0, &sizes, &dev_exact).unwrap();
            let p_fp8 = lower(&g, 0, &sizes, &dev_fp8).unwrap();
            assert_eq!(batch_entry(&p_exact), "tessera_qsa_batch_v2");
            assert_eq!(batch_entry(&p_fp8), "tessera_qsa_batch_fp8");
            let got_exact = open_loaded(p_exact, &settings, &w, false)
                .run(&views)
                .unwrap()[0]
                .indices()
                .unwrap();
            let got_fp8 = open_loaded(p_fp8, &settings, &w, false)
                .run(&views)
                .unwrap()[0]
                .indices()
                .unwrap();
            let recall = topk_block_recall(
                &got_fp8,
                &got_exact,
                cfg.picks() as usize,
                cfg.compress as usize,
            );
            assert!(
                recall >= 0.96,
                "case={ci} ({seqs},{ctx},{heads},{dim},cached={cached}) recall={recall:.4}"
            );
        }
    }
}

#[test]
fn qsa_fp8_ragged_parity() {
    // Interleaved ragged chunks and decode rows=1,8 across layouts.
    let (seqs, ctx, rows) = (2usize, 128usize, 40usize);
    let cfg = qsa_cfg(4, 16, 64);
    let sizes = [
        (Seqs, seqs as u64),
        (Context, ctx as u64),
        (Rows, rows as u64),
    ];
    let g = build_ragged_qsa([2, 128, 40, 4, 128], cfg, true, true);
    let mut noise = Noise(821);
    let w = qsa_common::fill_weights(&g, &sizes, &mut noise);
    let c0: Vec<_> = (0..20).flat_map(|p| [(0, p), (1, p)]).collect();
    let c1: Vec<_> = (20..40).flat_map(|p| [(1, p), (0, p)]).collect();
    let c2: Vec<_> = (40..60).flat_map(|p| [(0, p), (1, p)]).collect();
    let chunks = [
        qsa_common::mk_ragged_chunk(&g, &c0, &mut noise),
        qsa_common::mk_ragged_chunk(&g, &c1, &mut noise),
        qsa_common::mk_ragged_chunk(&g, &c2, &mut noise),
    ];
    for settings in runs() {
        if !has_cuda_mxfp8(&settings) {
            continue;
        }
        for lay in [
            kept::DENSE,
            &kept::PAGED16 as &'static dyn kept::Layout,
            kept::RING,
        ] {
            let pins = Pins::all(BF16_FORM).activations(BF16_FORM).kept(FP8_FORM);
            let mut dev_exact = Device::guess(&settings).pinned(pins);
            dev_exact.kept = lay;
            let dev_fp8 = dev_exact.clone().with_compute(Compute::Bf16);
            let p_exact = lower(&g, 0, &sizes, &dev_exact).unwrap();
            let p_fp8 = lower(&g, 0, &sizes, &dev_fp8).unwrap();
            assert_eq!(batch_entry(&p_fp8), "tessera_qsa_batch_fp8");
            let rev = lay.page().is_some();
            let mut r_exact = open_loaded(p_exact, &settings, &w, rev);
            let mut r_fp8 = open_loaded(p_fp8, &settings, &w, rev);
            for (ci, feeds) in chunks.iter().enumerate() {
                let vs: Vec<_> = feeds.iter().map(Tensor::view).collect();
                let ge = r_exact.run(&vs).unwrap()[0].indices().unwrap();
                let gf = r_fp8.run(&vs).unwrap()[0].indices().unwrap();
                let recall =
                    topk_block_recall(&gf, &ge, cfg.picks() as usize, cfg.compress as usize);
                assert!(
                    recall >= 0.96,
                    "lay={} chunk={ci} recall={recall:.4}",
                    lay.name()
                );
            }
        }
        // Decode rows=1 and rows=8 on PAGED16.
        for dr in [1usize, 8usize] {
            let gd = build_ragged_qsa([1, 128, dr as u64, 4, 128], cfg, true, true);
            let dsz = [(Seqs, 1), (Context, 128), (Rows, dr as u64)];
            let mut dev_exact = Device::guess(&settings)
                .pinned(Pins::all(BF16_FORM).activations(BF16_FORM).kept(FP8_FORM));
            dev_exact.kept = &kept::PAGED16;
            let dev_fp8 = dev_exact.clone().with_compute(Compute::Bf16);
            let p_exact = lower(&gd, 0, &dsz, &dev_exact).unwrap();
            let p_fp8 = lower(&gd, 0, &dsz, &dev_fp8).unwrap();
            assert_eq!(batch_entry(&p_fp8), "tessera_qsa_batch_fp8");
            let mut r_exact = open_loaded(p_exact, &settings, &w, true);
            let mut r_fp8 = open_loaded(p_fp8, &settings, &w, true);
            for st in 0..(48 / dr).min(24) {
                let pairs: Vec<_> = (0..dr).map(|i| (0usize, st * dr + i)).collect();
                let feeds = qsa_common::mk_ragged_chunk(&g, &pairs, &mut noise);
                let vs: Vec<_> = feeds.iter().map(Tensor::view).collect();
                let ge = r_exact.run(&vs).unwrap()[0].indices().unwrap();
                let gf = r_fp8.run(&vs).unwrap()[0].indices().unwrap();
                let recall =
                    topk_block_recall(&gf, &ge, cfg.picks() as usize, cfg.compress as usize);
                assert!(
                    recall >= 0.96,
                    "decode rows={dr} step={st} recall={recall:.4}"
                );
            }
        }
    }
}

#[test]
fn qsa_fp8_outlier_recall() {
    // Extreme outlier-channel Qwen 3.8 QSA shape (ctx=4096, d=128).
    let (ctx, rows, heads, dim) = (4096usize, 512usize, 4usize, 128usize);
    let cfg = qsa_cfg(4, 256, 64); // 1024 blocks -> top 64 blocks
    let sizes = [(Seqs, 1u64), (Context, ctx as u64), (Rows, rows as u64)];
    let g = build_ragged_qsa(
        [1, ctx as u64, rows as u64, heads as u64, dim as u64],
        cfg,
        true,
        true,
    );
    let mut noise = Noise(1337);
    let w = [Tensor::f32(vec![dim], vec![0.0f32; dim])];
    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_u = || -> f32 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32);
        u * 2.0 - 1.0
    };
    // Prefill chunks with 200x outlier channels in specific dims.
    let mut chunks = Vec::new();
    for ch in 0..(ctx / rows) {
        let mut qi = vec![0.0f32; rows * heads * dim];
        let mut kr = vec![0.0f32; rows * dim];
        for r in 0..rows {
            let pos = ch * rows + r;
            for d in 0..dim {
                let mut v = next_u() * 0.5;
                // Heavy-tailed outlier channels in d=3, d=37, d=99.
                if d == 3 || d == 37 || d == 99 {
                    v *= 200.0;
                }
                // Plant distinct high-signal blocks.
                if (pos / 4) % 13 == 0 && d == 64 + ((pos / 4) % 32) {
                    v += 25.0;
                }
                kr[r * dim + d] = v;
            }
            for h in 0..heads {
                for d in 0..dim {
                    let mut v = next_u() * 0.5;
                    if d == 3 && h == 0 {
                        v *= 400.0;
                    }
                    if d == 37 && h == 2 {
                        v *= 300.0;
                    }
                    if d == 64 + ((r + h * 7) % 32) {
                        v += 12.0;
                    }
                    qi[(r * heads + h) * dim + d] = v;
                }
            }
        }
        let sl = Tensor::u32(vec![rows], vec![0u32; rows]);
        let ps = Tensor::u32(
            vec![rows],
            (0..rows as u32).map(|i| (ch * rows) as u32 + i).collect(),
        );
        chunks.push(vec![
            Tensor::f32(vec![rows, heads, dim], qi),
            Tensor::f32(vec![rows, dim], kr),
            sl,
            ps,
        ]);
    }
    let _ = &mut noise;
    for settings in runs() {
        if !has_cuda_mxfp8(&settings) {
            continue;
        }
        let pins = Pins::all(BF16_FORM).activations(BF16_FORM).kept(BF16_FORM);
        let dev_exact = Device::guess(&settings).pinned(pins);
        let dev_fp8 = dev_exact.clone().with_compute(Compute::Bf16);
        let p_exact = lower(&g, 0, &sizes, &dev_exact).unwrap();
        let p_fp8 = lower(&g, 0, &sizes, &dev_fp8).unwrap();
        assert_eq!(batch_entry(&p_fp8), "tessera_qsa_batch_fp8");
        let mut r_exact = open_loaded(p_exact, &settings, &w, false);
        let mut r_fp8 = open_loaded(p_fp8, &settings, &w, false);
        let mut min_recall = 1.0f64;
        for (ci, feeds) in chunks.iter().enumerate() {
            let vs: Vec<_> = feeds.iter().map(Tensor::view).collect();
            let ge = r_exact.run(&vs).unwrap()[0].indices().unwrap();
            let gf = r_fp8.run(&vs).unwrap()[0].indices().unwrap();
            let recall = topk_block_recall(&gf, &ge, cfg.picks() as usize, cfg.compress as usize);
            min_recall = min_recall.min(recall);
            // MXFP8 E4M3 achieves >= 0.95 recall under 400x outliers.
            assert!(
                recall >= 0.95,
                "outlier chunk={ci} recall={recall:.5} (< 0.95)"
            );
        }
        assert!(min_recall >= 0.95);
    }
}

#[test]
fn qsa_fp8_btiles_parity() {
    // Exercises Q-resident btiles=2 loop on PAGED16 (max_blocks=4096).
    let (ctx, rows, heads, dim) = (16_384usize, 64usize, 4usize, 128usize);
    let cfg = qsa_cfg(4, 256, 64);
    let sizes = [(Seqs, 1u64), (Context, ctx as u64), (Rows, rows as u64)];
    let g = build_ragged_qsa(
        [1, ctx as u64, rows as u64, heads as u64, dim as u64],
        cfg,
        true,
        true,
    );
    let mut noise = Noise(4242);
    let w: Vec<Tensor> = g
        .weights
        .iter()
        .map(|w| fill(&g, &w.ty, &sizes, &mut noise).unwrap())
        .collect();
    for settings in runs() {
        if !has_cuda_mxfp8(&settings) {
            continue;
        }
        let pins = Pins::all(BF16_FORM).activations(BF16_FORM).kept(BF16_FORM);
        let mut dev_exact = Device::guess(&settings).pinned(pins);
        dev_exact.kept = &kept::PAGED16;
        let dev_fp8 = dev_exact.clone().with_compute(Compute::Bf16);
        let p_exact = lower(&g, 0, &sizes, &dev_exact).unwrap();
        let p_fp8 = lower(&g, 0, &sizes, &dev_fp8).unwrap();
        assert_eq!(batch_entry(&p_fp8), "tessera_qsa_batch_fp8");
        let mut r_exact = open_loaded(p_exact, &settings, &w, true);
        let mut r_fp8 = open_loaded(p_fp8, &settings, &w, true);
        // Tail chunk exercises btiles=2 across 4096 blocks.
        let qi = fill(
            &g,
            &TensorType::new([Rows, INDEX_HEADS, INDEX_DIM], DType::F32),
            &[(Rows, rows as u64)],
            &mut noise,
        )
        .unwrap();
        let kr = fill(
            &g,
            &TensorType::new([Rows, INDEX_DIM], DType::F32),
            &[(Rows, rows as u64)],
            &mut noise,
        )
        .unwrap();
        let sl = Tensor::u32(vec![rows], vec![0u32; rows]);
        let ps = Tensor::u32(
            vec![rows],
            (0..rows as u32).map(|i| (ctx - rows) as u32 + i).collect(),
        );
        let feeds = [qi, kr, sl, ps];
        let vs: Vec<_> = feeds.iter().map(Tensor::view).collect();
        let ge = r_exact.run(&vs).unwrap()[0].indices().unwrap();
        let gf = r_fp8.run(&vs).unwrap()[0].indices().unwrap();
        let recall = topk_block_recall(&gf, &ge, cfg.picks() as usize, cfg.compress as usize);
        assert!(recall >= 0.96, "long ctx btiles=2 recall={recall:.5}");
    }
}

#[test]
fn qsa_fp8_edge_parity() {
    // NaN, -Inf, +Inf, zero, and extreme finite scales.
    let sizes = [(Seqs, 1u64), (Context, 32u64), (Rows, 32u64)];
    let (g, norm, feeds) = qsa_common::edge_parity_fixture(true);
    let want_interp = run_kept(&g, &norm, &mut Store::default(), 0, &feeds).unwrap();

    for settings in runs() {
        if !has_cuda_mxfp8(&settings) {
            continue;
        }
        let dev_exact = Device::guess(&settings).pinned(Pins::all(F32_FORM));
        let dev_fp8 = dev_exact.clone().with_compute(Compute::Bf16);
        let p_exact = lower(&g, 0, &sizes, &dev_exact).unwrap();
        let p_fp8 = lower(&g, 0, &sizes, &dev_fp8).unwrap();
        assert_eq!(batch_entry(&p_fp8), "tessera_qsa_batch_fp8");
        let vs: Vec<_> = feeds.iter().map(Tensor::view).collect();
        let got_exact = open_loaded(p_exact, &settings, &norm, false)
            .run(&vs)
            .unwrap()[0]
            .indices()
            .unwrap();
        let got_fp8 = open_loaded(p_fp8, &settings, &norm, false)
            .run(&vs)
            .unwrap()[0]
            .indices()
            .unwrap();
        assert_eq!(got_fp8, got_exact, "fp8 vs exact edge cases");
        assert_eq!(
            got_fp8,
            want_interp[0].indices().unwrap(),
            "fp8 vs interp edge cases"
        );
    }
}
