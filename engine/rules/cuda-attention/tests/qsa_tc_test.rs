//! CUDA BF16 Tensor-Core QSA (`tessera_qsa_batch_tc`) selection and parity tests.

mod qsa_common;

use tessera_attention as _;
use tessera_cuda_attention as _;

use qsa_common::{
    INDEX_DIM, INDEX_HEADS, batch_entry, build_ragged_qsa, cuda_dev, open_loaded, qsa_cfg,
};
use tessera_device::Backend;
use tessera_graph::{
    DType, Dim,
    DimName::{self, Context, Rows, Seqs},
    EntryKind, Graph, PathSeg, Port, Qsa, Role, TensorType,
};
use tessera_interp::{Store, Tensor, run, run_kept};
use tessera_lower::{
    Compute, Device, Pins, Settings,
    form::{BF16_FORM, F32_FORM, FP8_FORM},
    kept, lower,
};
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, fill};
use tessera_trace::Model;

fn whole_qsa_graph(seqs: u64, ctx: u64, heads: u64, dim: u64, cfg: Qsa) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Seqs, seqs),
        Dim::bounded(Context, ctx),
        Dim::fixed(INDEX_HEADS, heads),
        Dim::fixed(INDEX_DIM, dim),
    ]);
    let tok = |ty| Port {
        role: Role::Tokens,
        ty,
    };
    let [qi, kr] = m.entry(
        EntryKind::Forward,
        [
            tok(TensorType::new(
                [Seqs, Context, INDEX_HEADS, INDEX_DIM],
                DType::F32,
            )),
            tok(TensorType::new([Seqs, Context, INDEX_DIM], DType::F32)),
        ],
    );
    let kn = m.weight(
        &[PathSeg::Field("k_norm".into())],
        TensorType::new([INDEX_DIM], DType::F32),
    );
    let out = m.qsa(cfg, [&qi, &kr, &kn]);
    m.finish([(Role::Keys, &out)])
}

fn has_cuda_bf16_tc(settings: &Settings) -> bool {
    settings.gpu() == Some(Backend::Cuda) && Device::guess(settings).platform.bf16_tile().is_some()
}

fn bf16_tc_only(dev: &Device) -> Device {
    let mut d = dev.clone().with_compute(Compute::Bf16);
    if let Some(row) = d.platform.row.as_mut() {
        row.mxfp8_tile = None;
    }
    d
}

#[test]
fn fast_qsa_tc_selection() {
    let sm80 = cuda_dev("sm_80");
    let sz = [(Seqs, 2), (Context, 64), (Rows, 16)];
    for cached in [false, true] {
        let g = build_ragged_qsa([2, 64, 16, 4, 128], qsa_cfg(4, 16, 64), cached, false);
        for kv_form in [F32_FORM, BF16_FORM, FP8_FORM] {
            for lay in [
                kept::DENSE,
                &kept::PAGED16 as &'static dyn kept::Layout,
                kept::RING,
            ] {
                let mut dev_exact = sm80.clone().pinned(Pins::default().kept(kv_form));
                dev_exact.kept = lay;
                let mut dev_bf16 = dev_exact.clone().with_compute(Compute::Bf16);
                dev_bf16.kept = lay;
                let p_exact = lower(&g, 0, &sz, &dev_exact).unwrap();
                let p_bf16 = lower(&g, 0, &sz, &dev_bf16).unwrap();
                assert_eq!(batch_entry(&p_exact), "tessera_qsa_batch_v2");
                assert_eq!(batch_entry(&p_bf16), "tessera_qsa_batch_tc");
            }
        }
    }
    // sm_75 lacks bf16_tile: Exact and Bf16 stay on v2.
    let g_qwen = build_ragged_qsa([2, 2048, 2048, 4, 128], qsa_cfg(4, 64, 64), true, false);
    let sm75 = cuda_dev("sm_75").pinned(Pins::all(BF16_FORM).kept(FP8_FORM));
    for rows in [1u64, 64, 2048] {
        let sz_r = [(Seqs, 2), (Context, 2048), (Rows, rows)];
        let p75_exact = lower(&g_qwen, 0, &sz_r, &sm75).unwrap();
        let p75_bf16 = lower(&g_qwen, 0, &sz_r, &sm75.clone().with_compute(Compute::Bf16)).unwrap();
        assert_eq!(batch_entry(&p75_exact), "tessera_qsa_batch_v2");
        assert_eq!(batch_entry(&p75_bf16), "tessera_qsa_batch_v2");
        // sm_80..sm_100 select BF16 TC, sm_120+ select FP8 TC.
        for arch in [
            "sm_80", "sm_86", "sm_89", "sm_90", "sm_100", "sm_120", "sm_121",
        ] {
            let dev = cuda_dev(arch)
                .pinned(Pins::all(BF16_FORM).kept(FP8_FORM))
                .with_compute(Compute::Bf16);
            let p_tc = lower(&g_qwen, 0, &sz_r, &dev).unwrap();
            let want = if matches!(arch, "sm_120" | "sm_121") {
                "tessera_qsa_batch_fp8"
            } else {
                "tessera_qsa_batch_tc"
            };
            assert_eq!(batch_entry(&p_tc), want, "{arch} rows={rows}");
        }
    }
    // Shallow cached all_blocks stays on 1-launch v2 expand.
    let g_all = build_ragged_qsa([2, 64, 16, 4, 128], qsa_cfg(4, 64, 64), true, false);
    let dev_bf16 = sm80
        .clone()
        .pinned(Pins::all(BF16_FORM).kept(FP8_FORM))
        .with_compute(Compute::Bf16);
    let p_all = lower(&g_all, 0, &sz, &dev_bf16).unwrap();
    assert_eq!(batch_entry(&p_all), "tessera_qsa_batch_v2");
    let b_step = p_all
        .steps
        .iter()
        .find(|s| s.kernel.name() == "fast_qsa_batch")
        .unwrap();
    assert_eq!(b_step.kernel.launches(b_step).len(), 1);
}

fn assert_row_parity(
    got_tc: &[usize],
    got_exact: &[usize],
    picks: usize,
    max_diff_rows: usize,
    label: &str,
) {
    if got_tc == got_exact {
        return;
    }
    let rows = got_tc.len() / picks;
    let mut bad = 0usize;
    let mut first = String::new();
    for r in 0..rows {
        let a = &got_tc[r * picks..(r + 1) * picks];
        let b = &got_exact[r * picks..(r + 1) * picks];
        if a != b {
            bad += 1;
            if first.is_empty() {
                first = format!("row {r}: tc={a:?} exact={b:?}");
            }
        }
    }
    assert!(
        bad <= max_diff_rows,
        "{label}: {bad}/{rows} rows differed (max {max_diff_rows}); first {first}"
    );
}

#[test]
fn qsa_tc_bf16_parity() {
    // Bit-identical BF16 Q and block_cache across all shapes.
    let cases = [
        (2u64, 48u64, 4u64, 128u64, qsa_cfg(4, 16, 64)),
        (1, 64, 16, 256, qsa_cfg(4, 16, 64)),
        (1, 64, 24, 256, qsa_cfg(4, 12, 64)),
        (2, 32, 1, 12, qsa_cfg(2, 4, 8)),
        (2, 40, 3, 20, qsa_cfg(4, 12, 16)),
        (1, 48, 5, 36, qsa_cfg(4, 12, 16)),
        (1, 48, 7, 136, qsa_cfg(4, 12, 64)),
    ];
    for settings in runs() {
        if !has_cuda_bf16_tc(&settings) {
            continue;
        }
        for (ci, &(seqs, ctx, heads, dim, cfg)) in cases.iter().enumerate() {
            let rows = seqs * ctx;
            let g = build_ragged_qsa([seqs, ctx, rows, heads, dim], cfg, true, true);
            let sizes = [(Seqs, seqs), (Context, ctx), (Rows, rows)];
            let (w, feeds) = qsa_common::fill_ragged_feeds(&g, seqs, ctx, 301 + ci as u64 * 17);
            let views: Vec<_> = feeds.iter().map(Tensor::view).collect();
            let picks = cfg.picks() as usize;
            let pins = Pins::all(BF16_FORM).activations(BF16_FORM).kept(BF16_FORM);
            let dev_exact = Device::guess(&settings).pinned(pins);
            let dev_tc = bf16_tc_only(&dev_exact);
            let p_exact = lower(&g, 0, &sizes, &dev_exact).unwrap();
            let p_tc = lower(&g, 0, &sizes, &dev_tc).unwrap();
            assert_eq!(batch_entry(&p_exact), "tessera_qsa_batch_v2");
            assert_eq!(batch_entry(&p_tc), "tessera_qsa_batch_tc");
            let got_exact = open_loaded(p_exact, &settings, &w, false)
                .run(&views)
                .unwrap();
            let got_tc = open_loaded(p_tc, &settings, &w, false).run(&views).unwrap();
            assert_row_parity(
                &got_tc[0].indices().unwrap(),
                &got_exact[0].indices().unwrap(),
                picks,
                0,
                &format!("cached bf16 exact case={ci} ({seqs},{ctx},{heads},{dim})"),
            );
        }
    }
}

#[test]
fn qsa_tc_whole_parity() {
    // Whole-sequence and F32 input rounding paths.
    let cases = [
        (2u64, 48u64, 4u64, 128u64, qsa_cfg(4, 16, 64)),
        (1, 64, 16, 256, qsa_cfg(4, 16, 64)),
        (2, 32, 3, 20, qsa_cfg(4, 8, 8)),
    ];
    for settings in runs() {
        if !has_cuda_bf16_tc(&settings) {
            continue;
        }
        for (ci, &(seqs, ctx, heads, dim, cfg)) in cases.iter().enumerate() {
            let g = whole_qsa_graph(seqs, ctx, heads, dim, cfg);
            let sizes = [(Seqs, seqs), (Context, ctx)];
            let mut noise = Noise(401 + ci as u64 * 19);
            let w: Vec<Tensor> = g
                .weights
                .iter()
                .map(|w| fill(&g, &w.ty, &sizes, &mut noise).unwrap())
                .collect();
            let ins: Vec<Tensor> = g.entries[0]
                .inputs
                .iter()
                .map(|p| fill(&g, &p.ty, &sizes, &mut noise).unwrap())
                .collect();
            let views: Vec<_> = ins.iter().map(Tensor::view).collect();
            let want_interp = run(&g, &w, 0, &ins).unwrap();
            let dev_exact = Device::guess(&settings).pinned(Pins::all(F32_FORM));
            let dev_tc = bf16_tc_only(&dev_exact);
            let p_exact = lower(&g, 0, &sizes, &dev_exact).unwrap();
            let p_tc = lower(&g, 0, &sizes, &dev_tc).unwrap();
            assert_eq!(batch_entry(&p_tc), "tessera_qsa_batch_tc");
            let got_exact = open_loaded(p_exact, &settings, &w, false)
                .run(&views)
                .unwrap();
            let got_tc = open_loaded(p_tc, &settings, &w, false).run(&views).unwrap();
            assert_eq!(
                got_exact[0].indices().unwrap(),
                want_interp[0].indices().unwrap(),
                "exact vs interp whole case={ci}"
            );
            // Allow at most 2 near-tie flips from BF16 rounding.
            assert_row_parity(
                &got_tc[0].indices().unwrap(),
                &got_exact[0].indices().unwrap(),
                cfg.picks() as usize,
                2,
                &format!("whole f32 case={ci}"),
            );
        }
    }
}

#[test]
fn qsa_tc_ragged_parity() {
    // Multi-slot interleaved chunks across DENSE, PAGED16, and RING.
    let (seqs, ctx, rows, heads, dim) = (2usize, 128usize, 36usize, 4usize, 128usize);
    let cfg = qsa_cfg(4, 12, 64);
    let sizes = [
        (Seqs, seqs as u64),
        (Context, ctx as u64),
        (Rows, rows as u64),
    ];
    let g_cached = build_ragged_qsa(
        [
            seqs as u64,
            ctx as u64,
            rows as u64,
            heads as u64,
            dim as u64,
        ],
        cfg,
        true,
        true,
    );
    let g_uncached = build_ragged_qsa(
        [
            seqs as u64,
            ctx as u64,
            rows as u64,
            heads as u64,
            dim as u64,
        ],
        cfg,
        false,
        true,
    );
    let mut noise = Noise(709);
    let w = qsa_common::fill_weights(&g_cached, &sizes, &mut noise);
    // Interleaved slots inside each 16-row CTA.
    let c0: Vec<_> = (0..18).flat_map(|p| [(0, p), (1, p)]).collect();
    let c1: Vec<_> = (18..36).flat_map(|p| [(1, p), (0, p)]).collect();
    let c2: Vec<_> = (36..54).flat_map(|p| [(0, p), (1, p)]).collect();
    // Asymmetric slot lengths and ring wrap in one CTA.
    let c3: Vec<_> = (0..18)
        .flat_map(|i| {
            let p0 = if i < 10 { 54 + i } else { i - 10 };
            let p1 = i % 8;
            [(0, p0), (1, p1)]
        })
        .collect();
    let chunks = [
        qsa_common::mk_ragged_chunk(&g_cached, &c0, &mut noise),
        qsa_common::mk_ragged_chunk(&g_cached, &c1, &mut noise),
        qsa_common::mk_ragged_chunk(&g_cached, &c2, &mut noise),
        qsa_common::mk_ragged_chunk(&g_cached, &c3, &mut noise),
    ];
    // Decode shapes smaller than the 16-row tile.
    let decode_cases = [1usize, 8usize];

    for settings in runs() {
        if !has_cuda_bf16_tc(&settings) {
            continue;
        }
        let lays: [&'static dyn kept::Layout; 3] = [kept::DENSE, &kept::PAGED16, kept::RING];
        let pin_sets = [
            Pins::all(BF16_FORM).activations(BF16_FORM).kept(FP8_FORM),
            Pins::all(BF16_FORM).activations(BF16_FORM).kept(BF16_FORM),
            Pins::all(F32_FORM),
        ];
        for (cached, g) in [(true, &g_cached), (false, &g_uncached)] {
            for lay in lays {
                for pins in &pin_sets {
                    let mut dev_exact = Device::guess(&settings).pinned(pins.clone());
                    dev_exact.kept = lay;
                    let dev_tc = bf16_tc_only(&dev_exact);
                    let p_exact = lower(g, 0, &sizes, &dev_exact).unwrap();
                    let p_tc = lower(g, 0, &sizes, &dev_tc).unwrap();
                    assert_eq!(batch_entry(&p_exact), "tessera_qsa_batch_v2");
                    assert_eq!(batch_entry(&p_tc), "tessera_qsa_batch_tc");
                    let rev = lay.page().is_some();
                    let mut r_exact = open_loaded(p_exact, &settings, &w, rev);
                    let mut r_tc = open_loaded(p_tc, &settings, &w, rev);
                    let picks = cfg.picks() as usize;
                    // Cached narrow KV gives exact parity.
                    let max_diff = if cached && pins.kept.name() != "f32" {
                        0
                    } else {
                        2
                    };
                    for (ci, feeds) in chunks.iter().enumerate() {
                        let vs: Vec<_> = feeds.iter().map(Tensor::view).collect();
                        let got_exact = r_exact.run(&vs).unwrap()[0].indices().unwrap();
                        let got_tc = r_tc.run(&vs).unwrap()[0].indices().unwrap();
                        assert_row_parity(
                            &got_tc,
                            &got_exact,
                            picks,
                            max_diff,
                            &format!(
                                "ragged cached={cached} lay={} act={} kept={} chunk={ci}",
                                lay.name(),
                                pins.activations.name(),
                                pins.kept.name(),
                            ),
                        );
                    }
                }
            }
        }
        // Decode rows=1 and rows=8 on cached PAGED16.
        for dr in decode_cases {
            let gd = build_ragged_qsa(
                [1, ctx as u64, dr as u64, heads as u64, dim as u64],
                cfg,
                true,
                true,
            );
            let dsz = [(Seqs, 1), (Context, ctx as u64), (Rows, dr as u64)];
            let mut dev_exact = Device::guess(&settings)
                .pinned(Pins::all(BF16_FORM).activations(BF16_FORM).kept(FP8_FORM));
            dev_exact.kept = &kept::PAGED16;
            let dev_tc = bf16_tc_only(&dev_exact);
            let p_exact = lower(&gd, 0, &dsz, &dev_exact).unwrap();
            let p_tc = lower(&gd, 0, &dsz, &dev_tc).unwrap();
            assert_eq!(batch_entry(&p_tc), "tessera_qsa_batch_tc");
            let mut r_exact = open_loaded(p_exact, &settings, &w, true);
            let mut r_tc = open_loaded(p_tc, &settings, &w, true);
            let picks = cfg.picks() as usize;
            let steps = (32usize / dr).min(24);
            for st in 0..steps {
                let pairs: Vec<_> = (0..dr).map(|i| (0usize, st * dr + i)).collect();
                let feeds = qsa_common::mk_ragged_chunk(&g_cached, &pairs, &mut noise);
                let vs: Vec<_> = feeds.iter().map(Tensor::view).collect();
                let got_exact = r_exact.run(&vs).unwrap()[0].indices().unwrap();
                let got_tc = r_tc.run(&vs).unwrap()[0].indices().unwrap();
                assert_row_parity(
                    &got_tc,
                    &got_exact,
                    picks,
                    0,
                    &format!("decode rows={dr} step={st}"),
                );
            }
        }
    }
}

fn run_pair(
    g: &Graph,
    sizes: &[(DimName, u64)],
    weights: &[Tensor],
    feeds: &[Tensor],
    pins: Pins,
    settings: &tessera_lower::Settings,
) -> (Vec<usize>, Vec<usize>) {
    let dev_exact = Device::guess(settings).pinned(pins);
    let dev_tc = bf16_tc_only(&dev_exact);
    let p_exact = lower(g, 0, sizes, &dev_exact).unwrap();
    let p_tc = lower(g, 0, sizes, &dev_tc).unwrap();
    assert_eq!(batch_entry(&p_exact), "tessera_qsa_batch_v2");
    assert_eq!(batch_entry(&p_tc), "tessera_qsa_batch_tc");
    let vs: Vec<_> = feeds.iter().map(Tensor::view).collect();
    let exact = open_loaded(p_exact, settings, weights, false)
        .run(&vs)
        .unwrap()[0]
        .indices()
        .unwrap();
    let tc = open_loaded(p_tc, settings, weights, false)
        .run(&vs)
        .unwrap()[0]
        .indices()
        .unwrap();
    (exact, tc)
}

#[test]
fn qsa_tc_batch_parity() {
    // Exercises multi-batch rows and multi-group sm.tot accumulation.
    let cfg = qsa_cfg(4, 16, 64);
    let (rows, heads, dim) = (300usize, 16usize, 256usize);
    let sizes = [(Seqs, 1u64), (Context, 320u64), (Rows, rows as u64)];
    let g = build_ragged_qsa(
        [1, 320, rows as u64, heads as u64, dim as u64],
        cfg,
        true,
        true,
    );
    let mut noise = Noise(911);
    let w: Vec<Tensor> = g
        .weights
        .iter()
        .map(|w| fill(&g, &w.ty, &sizes, &mut noise).unwrap())
        .collect();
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
    let feeds = [
        qi,
        kr,
        Tensor::u32(vec![rows], vec![0u32; rows]),
        Tensor::u32(vec![rows], (0..rows as u32).collect()),
    ];
    let pins = Pins::all(BF16_FORM).activations(BF16_FORM).kept(BF16_FORM);

    for settings in runs() {
        if !has_cuda_bf16_tc(&settings) {
            continue;
        }
        let (got_exact, got_tc) = run_pair(&g, &sizes, &w, &feeds, pins.clone(), &settings);
        assert_row_parity(
            &got_tc,
            &got_exact,
            cfg.picks() as usize,
            0,
            "multi-batch h=16 d=256",
        );
    }
}

#[test]
fn qsa_tc_edge_parity() {
    // Checks NaN and Inf ReLU clamping without cross-row leakage.
    let sizes = [(Seqs, 1u64), (Context, 32u64), (Rows, 32u64)];
    let (g, norm, feeds) = qsa_common::edge_parity_fixture(false);
    let want_interp = run_kept(&g, &norm, &mut Store::default(), 0, &feeds).unwrap();

    for settings in runs() {
        if !has_cuda_bf16_tc(&settings) {
            continue;
        }
        let (got_exact, got_tc) =
            run_pair(&g, &sizes, &norm, &feeds, Pins::all(F32_FORM), &settings);
        assert_eq!(got_tc, got_exact, "tc vs exact nonfinite");
        assert_eq!(
            got_tc,
            want_interp[0].indices().unwrap(),
            "tc vs interp nonfinite"
        );
    }
}
