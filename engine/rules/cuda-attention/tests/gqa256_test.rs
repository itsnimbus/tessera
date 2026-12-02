//! CUDA listed GQA-256 attention selection and parity tests.

mod common;

use tessera_attention as _;
use tessera_cuda_attention as _;

use common::{
    RaggedCase, SKIP, forward_gqa256_graph, make_ids, max_abs_diff, ragged_gqa256_graph,
    run_ragged_case, whole_gqa256_graph,
};
use tessera_device::Backend;
use tessera_graph::DimName::{Context, Rows, Seqs};
use tessera_graph::{DType, Graph, Mask};
use tessera_interp::{Store, Tensor, run, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, Load};
use tessera_lower::{Compute, Device, Pins, Source, kept, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, fill};

fn cuda_dev(arch: &str) -> Device {
    common::cuda_dev(arch, Compute::Bf16)
}

#[test]
fn gqa256_selection_and_splitk() {
    let dev = cuda_dev("sm_121");
    let g_dec = ragged_gqa256_graph(2, 128, 4, 24, 2, 64, false);
    let plan_dec = lower(&g_dec, 0, &[(Seqs, 2), (Context, 128), (Rows, 4)], &dev).unwrap();
    let names_dec: Vec<&str> = plan_dec.steps.iter().map(|s| s.kernel.name()).collect();
    assert!(
        names_dec.contains(&"fast_gqa256_attend") && names_dec.contains(&"fast_gqa256_reduce"),
        "expected split-K gqa256 at rows=4, got {names_dec:?}"
    );

    let g_pf = ragged_gqa256_graph(1, 256, 64, 24, 2, 64, false);
    let plan_pf = lower(&g_pf, 0, &[(Seqs, 1), (Context, 256), (Rows, 64)], &dev).unwrap();
    let names_pf: Vec<&str> = plan_pf.steps.iter().map(|s| s.kernel.name()).collect();
    assert!(
        names_pf.contains(&"fast_gqa256_attend"),
        "expected fast_gqa256_attend without favoring on prefill, got {names_pf:?}"
    );

    let g_whole = whole_gqa256_graph(1, 64, 24, 2, 32);
    let plan_whole = lower(&g_whole, 0, &[(Seqs, 1), (Context, 64)], &dev).unwrap();
    let names_whole: Vec<&str> = plan_whole.steps.iter().map(|s| s.kernel.name()).collect();
    assert!(
        names_whole.contains(&"fast_gqa256_attend"),
        "expected fast_gqa256_attend on whole listed, got {names_whole:?}"
    );

    let dev75 = cuda_dev("sm_75");
    let plan75 = lower(&g_pf, 0, &[(Seqs, 1), (Context, 256), (Rows, 64)], &dev75).unwrap();
    assert!(
        plan75
            .steps
            .iter()
            .all(|s| s.kernel.name() != "fast_gqa256_attend"),
        "sm_75 without bf16_tile should not pick fast_gqa256_attend"
    );
}

#[allow(clippy::too_many_arguments)]
fn check_ragged_case(
    label: &'static str,
    seqs: usize,
    ctx: usize,
    rows: usize,
    heads: usize,
    kv_heads: usize,
    picks: usize,
    io_form: &'static dyn Load,
    kv_form: &'static dyn Load,
    paged: bool,
    with_sinks: bool,
    tol: f32,
) {
    let layout: &'static dyn kept::Layout = if paged { &kept::PAGED16 } else { kept::DENSE };
    run_ragged_case(RaggedCase {
        label,
        seqs,
        ctx,
        rows,
        heads,
        kv_heads,
        picks,
        io_form,
        kv_form,
        layout,
        with_sinks,
        compute: Compute::Bf16,
        kernel: "fast_gqa256_attend",
        tol,
    });
}

#[test]
fn gqa256_ragged_parity() {
    // Qwen 3.8 geometry (gqa=12) across prefill and split-K decode.
    check_ragged_case(
        "bf16_pf", 2, 64, 64, 24, 2, 48, BF16_FORM, BF16_FORM, false, false, 2.0e-2,
    );
    check_ragged_case(
        "bf16_dec_splitk",
        1,
        64,
        4,
        24,
        2,
        48,
        BF16_FORM,
        BF16_FORM,
        false,
        false,
        2.0e-2,
    );
    check_ragged_case(
        "bf16_paged16",
        2,
        64,
        64,
        24,
        2,
        48,
        BF16_FORM,
        BF16_FORM,
        true,
        false,
        2.0e-2,
    );
    check_ragged_case(
        "fp8_kv_paged16",
        2,
        64,
        32,
        24,
        2,
        32,
        BF16_FORM,
        FP8_FORM,
        true,
        false,
        3.5e-2,
    );
    check_ragged_case(
        "f32_kv_sinks_splitk",
        1,
        64,
        4,
        24,
        2,
        48,
        F32_FORM,
        F32_FORM,
        false,
        true,
        2.0e-2,
    );
    check_ragged_case(
        "gqa24_multi_group",
        1,
        48,
        32,
        24,
        1,
        32,
        BF16_FORM,
        BF16_FORM,
        false,
        true,
        2.0e-2,
    );
}

#[test]
fn gqa256_whole_parity() {
    let (seqs, ctx, heads, kv_heads, picks) = (2usize, 48usize, 24usize, 2usize, 32usize);
    let g = whole_gqa256_graph(
        seqs as u64,
        ctx as u64,
        heads as u64,
        kv_heads as u64,
        picks as u64,
    );
    let sizes = [(Seqs, seqs as u64), (Context, ctx as u64)];
    let mut noise = Noise(123);
    let q_t = fill(&g, &g.entries[0].inputs[0].ty, &sizes, &mut noise).unwrap();
    let k_t = fill(&g, &g.entries[0].inputs[1].ty, &sizes, &mut noise).unwrap();
    let v_t = fill(&g, &g.entries[0].inputs[2].ty, &sizes, &mut noise).unwrap();
    let positions: Vec<u32> = (0..seqs * ctx).map(|i| (i % ctx) as u32).collect();
    let ids = make_ids(&positions, picks, ctx, true);
    let ins = vec![q_t, k_t, v_t, Tensor::u32(vec![seqs, ctx, picks], ids)];
    let want = run(&g, &[], 0, &ins).unwrap();
    let expected = want[0].floats().unwrap();
    let views: Vec<_> = ins.iter().map(Tensor::view).collect();
    for settings in runs() {
        if settings.gpu() != Some(Backend::Cuda) {
            continue;
        }
        let pins = Pins::all(BF16_FORM).kept(BF16_FORM);
        let dev = Device::guess(&settings)
            .pinned(pins)
            .with_compute(Compute::Bf16);
        let plan = lower(&g, 0, &sizes, &dev).unwrap();
        let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        assert!(names.contains(&"fast_gqa256_attend"), "got {names:?}");
        let mut runner = open(plan, &settings).unwrap();
        let got_t = runner.run(&views).unwrap();
        let got = got_t[0].floats().unwrap();
        let (diff, at) = max_abs_diff(got, expected);
        assert!(diff <= 2.0e-2, "whole: max_abs={diff:.5} at {at}");
    }
}

fn unequal_gqa256_graph(
    mask: Mask,
    seqs: u64,
    queries: u64,
    keys: u64,
    heads: u64,
    kv_heads: u64,
    picks: u64,
) -> Graph {
    forward_gqa256_graph(mask, seqs, Some(queries), keys, heads, kv_heads, picks)
}

#[test]
fn gqa256_edge_cases() {
    // 1. Exact compute declines fast_gqa256_attend, Bf16 selects it.
    let g_exact = whole_gqa256_graph(1, 64, 24, 2, 32);
    let exact_dev = cuda_dev("sm_121")
        .pinned(Pins::all(F32_FORM))
        .with_compute(Compute::Exact);
    let plan_exact = lower(&g_exact, 0, &[(Seqs, 1), (Context, 64)], &exact_dev).unwrap();
    assert!(
        plan_exact
            .steps
            .iter()
            .all(|s| s.kernel.name() != "fast_gqa256_attend"),
        "Compute::Exact must not select BF16 MMA fast_gqa256_attend"
    );
    let bf16_dev = cuda_dev("sm_121").pinned(Pins::all(F32_FORM));
    let plan_bf16 = lower(&g_exact, 0, &[(Seqs, 1), (Context, 64)], &bf16_dev).unwrap();
    assert!(
        plan_bf16
            .steps
            .iter()
            .any(|s| s.kernel.name() == "fast_gqa256_attend"),
        "Compute::Bf16 should select fast_gqa256_attend"
    );

    // 2. Distinct entry names and load_keys across X_BF16 / Y_BF16 variants.
    let mut entries = Vec::new();
    let mut keys = Vec::new();
    for (q_dt, y_form, splits, want_entry) in [
        (DType::F32, F32_FORM, 1, "tessera_gqa256_attend_bf16"),
        (DType::Bf16, F32_FORM, 1, "bf16x_tessera_gqa256_attend_bf16"),
        (DType::F32, BF16_FORM, 1, "bf16y_tessera_gqa256_attend_bf16"),
        (
            DType::Bf16,
            BF16_FORM,
            1,
            "bf16xy_tessera_gqa256_attend_bf16",
        ),
        (
            DType::Bf16,
            BF16_FORM,
            2,
            "bf16x_tessera_gqa256_attend_bf16",
        ),
    ] {
        let mut g_io = ragged_gqa256_graph(1, 64, 4, 24, 2, 32, false);
        g_io.entries[0].inputs[0].ty.dtype = q_dt;
        g_io.nodes[0].ty.dtype = q_dt;
        let pins = Pins::default().kept(BF16_FORM).outputs(y_form);
        let mut dev = cuda_dev("sm_121").pinned(pins);
        dev.knobs
            .parse(&format!("fast_gqa256_attend:splits={splits}"))
            .unwrap();
        let plan = lower(&g_io, 0, &[(Seqs, 1), (Context, 64), (Rows, 4)], &dev).unwrap();
        let step = plan
            .steps
            .iter()
            .find(|s| s.kernel.name() == "fast_gqa256_attend")
            .unwrap();
        let Source::Fixed { entry, .. } = step.kernel.source() else {
            panic!("expected fixed source");
        };
        assert_eq!(entry, want_entry);
        if splits == 1 {
            entries.push(entry);
            keys.push(step.kernel.load_key().unwrap());
        }
    }
    entries.sort_unstable();
    entries.dedup();
    keys.sort_unstable();
    keys.dedup();
    assert_eq!(entries.len(), 4, "4 I/O variants need distinct entry names");
    assert_eq!(keys.len(), 4, "4 I/O variants need distinct load_keys");

    // 3. Causal queries > keys declines, bidirectional selects.
    let g_causal_bad = unequal_gqa256_graph(Mask::Causal, 1, 4, 2, 24, 2, 1);
    let plan_bad = lower(
        &g_causal_bad,
        0,
        &[(Seqs, 1), (Rows, 4), (Context, 2)],
        &bf16_dev,
    )
    .unwrap();
    assert!(
        plan_bad
            .steps
            .iter()
            .all(|s| s.kernel.name() != "fast_gqa256_attend"),
        "causal queries > keys must decline fast_gqa256_attend"
    );

    // 4. Live CUDA parity for holes, exact, and bidirectional.
    let (ctx, heads, kv, picks) = (64usize, 24usize, 2usize, 32usize);
    let z = |r, h, val| Tensor::f32(vec![1, r, h, 256], vec![val; r * h * 256]);
    let mut hole_ids = vec![SKIP; ctx * picks];
    for (r, row) in hole_ids.chunks_mut(picks).enumerate() {
        row[23] = 0;
        if r >= 2 {
            row[29] = (r.min(ctx - 1)) as u32;
        }
    }
    let hole_ins = vec![
        z(ctx, heads, 0.0),
        z(ctx, kv, 0.0),
        z(ctx, kv, 12.5),
        Tensor::u32(vec![1, ctx, picks], hole_ids),
    ];
    let hole_want = run(&g_exact, &[], 0, &hole_ins).unwrap();
    let hole_exp = hole_want[0].floats().unwrap();
    let hole_views: Vec<_> = hole_ins.iter().map(Tensor::view).collect();

    let mut exact_ids = vec![SKIP; ctx * picks];
    for row in exact_ids.chunks_mut(picks) {
        row[0] = 0;
    }
    let exact_ins = [
        z(ctx, heads, 0.0),
        z(ctx, kv, 0.0),
        z(ctx, kv, 257.0),
        Tensor::u32(vec![1, ctx, picks], exact_ids),
    ];
    let exact_views: Vec<_> = exact_ins.iter().map(Tensor::view).collect();

    let g_bidir = unequal_gqa256_graph(Mask::Bidirectional, 1, 4, 2, 24, 2, 1);
    let bidir_ins = vec![
        z(4, 24, 0.0),
        z(2, 2, 0.0),
        z(2, 2, 1.0),
        Tensor::u32(vec![1, 4, 1], vec![0; 4]),
    ];
    let bidir_want = run(&g_bidir, &[], 0, &bidir_ins).unwrap();
    let bidir_exp = bidir_want[0].floats().unwrap();
    let bidir_views: Vec<_> = bidir_ins.iter().map(Tensor::view).collect();

    for settings in runs() {
        if settings.gpu() != Some(Backend::Cuda) {
            continue;
        }
        // Interior holes + trailing padding on live CUDA.
        let dev_bf = Device::guess(&settings)
            .pinned(Pins::all(F32_FORM))
            .with_compute(Compute::Bf16);
        let plan_h = lower(&g_exact, 0, &[(Seqs, 1), (Context, ctx as u64)], &dev_bf).unwrap();
        assert!(
            plan_h
                .steps
                .iter()
                .any(|s| s.kernel.name() == "fast_gqa256_attend")
        );
        let got_h = open(plan_h, &settings).unwrap().run(&hole_views).unwrap();
        let (diff_h, at_h) = max_abs_diff(got_h[0].floats().unwrap(), hole_exp);
        assert!(diff_h <= 1.0e-2, "holes: max_abs={diff_h:.5} at {at_h}");

        // Exact compute preserves F32 V=257.0 exactly.
        let dev_ex = Device::guess(&settings)
            .pinned(Pins::all(F32_FORM))
            .with_compute(Compute::Exact);
        let plan_e = lower(&g_exact, 0, &[(Seqs, 1), (Context, ctx as u64)], &dev_ex).unwrap();
        assert!(
            plan_e
                .steps
                .iter()
                .all(|s| s.kernel.name() != "fast_gqa256_attend")
        );
        let got_e = open(plan_e, &settings).unwrap().run(&exact_views).unwrap();
        assert!(
            got_e[0].floats().unwrap().iter().all(|&v| v == 257.0),
            "Compute::Exact must preserve exact 257.0"
        );

        // Non-causal queries > keys matches interpreter on live CUDA.
        let plan_b = lower(&g_bidir, 0, &[(Seqs, 1), (Rows, 4), (Context, 2)], &dev_bf).unwrap();
        assert!(
            plan_b
                .steps
                .iter()
                .any(|s| s.kernel.name() == "fast_gqa256_attend")
        );
        let got_b = open(plan_b, &settings).unwrap().run(&bidir_views).unwrap();
        let (diff_b, at_b) = max_abs_diff(got_b[0].floats().unwrap(), bidir_exp);
        assert!(
            diff_b <= 1.0e-2,
            "bidir queries>keys: max_abs={diff_b:.5} at {at_b}"
        );
    }
}

#[test]
fn gqa256_r3_regressions() {
    // 1. Large window radii saturate to u32::MAX.
    let (ctx, heads, kv, picks) = (4usize, 24usize, 2usize, 32usize);
    let z4 = |h, val| Tensor::f32(vec![1, ctx, h, 256], vec![val; ctx * h * 256]);
    let mut win_ids = vec![SKIP; ctx * picks];
    for row in win_ids.chunks_mut(picks) {
        row[23] = 0;
    }
    let win_ins = [
        z4(heads, 0.0),
        z4(kv, 0.0),
        z4(kv, 2.0),
        Tensor::u32(vec![1, ctx, picks], win_ids),
    ];
    let win_views: Vec<_> = win_ins.iter().map(Tensor::view).collect();
    for (mask, want_after) in [
        (Mask::Within(1u64 << 32), u32::MAX),
        (Mask::Back(1u64 << 32), 0u32),
    ] {
        let g = forward_gqa256_graph(mask, 1, None, ctx as u64, heads as u64, kv as u64, 32);
        let dev = cuda_dev("sm_121").pinned(Pins::all(F32_FORM));
        let plan = lower(&g, 0, &[(Seqs, 1), (Context, ctx as u64)], &dev).unwrap();
        let step = plan
            .steps
            .iter()
            .find(|s| s.kernel.name() == "fast_gqa256_attend")
            .unwrap();
        let args = &step.kernel.launches(step)[0].args;
        assert_eq!(args[17].u32(), Some(u32::MAX));
        assert_eq!(args[18].u32(), Some(want_after));
        let exp = run(&g, &[], 0, &win_ins).unwrap();
        for settings in runs() {
            if settings.gpu() != Some(Backend::Cuda) {
                continue;
            }
            let d = Device::guess(&settings)
                .pinned(Pins::all(F32_FORM))
                .with_compute(Compute::Bf16);
            let p = lower(&g, 0, &[(Seqs, 1), (Context, ctx as u64)], &d).unwrap();
            let got = open(p, &settings).unwrap().run(&win_views).unwrap();
            let (diff, at) = max_abs_diff(got[0].floats().unwrap(), exp[0].floats().unwrap());
            assert!(diff <= 1.0e-2, "{mask:?}: max_abs={diff:.5} at {at}");
        }
    }

    // 2. Empty sink split must not read stale partials.
    let sink = common::empty_sink_case();
    let z1 = |h, val| Tensor::f32(vec![1, h, 256], vec![val; h * 256]);
    let v0: Vec<_> = sink.f0.iter().map(Tensor::view).collect();
    let v1: Vec<_> = sink.f1.iter().map(Tensor::view).collect();

    // 3. FP8 KV preserves out-of-FP16-range BF16 queries (Q=131072).
    let g_fp8 = ragged_gqa256_graph(1, 64, 1, 24, 2, 16, false);
    let mut fp8_ids = vec![SKIP; 16];
    fp8_ids[0] = 0;
    let fp8_feeds = [
        z1(24, 131_072.0),
        z1(2, 0.0),
        z1(2, 2.0),
        Tensor::u32(vec![1, 16], fp8_ids),
        Tensor::u32(vec![1], vec![0]),
        Tensor::u32(vec![1], vec![0]),
    ];
    let fp8_exp = run_kept(&g_fp8, &[], &mut Store::default(), 0, &fp8_feeds).unwrap();
    let fp8_views: Vec<_> = fp8_feeds.iter().map(Tensor::view).collect();

    for settings in runs() {
        if settings.gpu() != Some(Backend::Cuda) {
            continue;
        }
        let mut dev_s = Device::guess(&settings)
            .pinned(Pins::all(F32_FORM))
            .with_compute(Compute::Bf16);
        dev_s.knobs.parse("fast_gqa256_attend:splits=2").unwrap();
        let plan_s = lower(
            &sink.graph,
            0,
            &[(Seqs, 1), (Context, 64), (Rows, 1)],
            &dev_s,
        )
        .unwrap();
        assert!(
            plan_s
                .steps
                .iter()
                .any(|s| s.kernel.name() == "fast_gqa256_reduce")
        );
        let mut runner = open(plan_s, &settings).unwrap();
        runner.load(0, sink.weight.view()).unwrap();
        let got0 = runner.run(&v0).unwrap();
        let got1 = runner.run(&v1).unwrap();
        let (d0, a0) = max_abs_diff(got0[0].floats().unwrap(), sink.w0[0].floats().unwrap());
        let (d1, a1) = max_abs_diff(got1[0].floats().unwrap(), sink.w1[0].floats().unwrap());
        assert!(d0 <= 1.0e-2, "sink call0: max_abs={d0:.5} at {a0}");
        assert!(d1 <= 1.0e-2, "sink empty split0: max_abs={d1:.5} at {a1}");

        let dev_f = Device::guess(&settings)
            .pinned(Pins::all(F32_FORM).kept(FP8_FORM))
            .with_compute(Compute::Bf16);
        let plan_f = lower(&g_fp8, 0, &[(Seqs, 1), (Context, 64), (Rows, 1)], &dev_f).unwrap();
        assert!(
            plan_f
                .steps
                .iter()
                .any(|s| s.kernel.name() == "fast_gqa256_attend")
        );
        let got_f = open(plan_f, &settings).unwrap().run(&fp8_views).unwrap();
        let (df, af) = max_abs_diff(got_f[0].floats().unwrap(), fp8_exp[0].floats().unwrap());
        assert!(df <= 1.0e-2, "fp8 Q=131072: max_abs={df:.5} at {af}");
    }

    // Wide picks exceeding u32 split geometry decline cleanly.
    let shape_dev = cuda_dev("sm_121").pinned(Pins::all(F32_FORM));
    for wide in [0xffff_fff0u64, 0xffff_ffffu64, 1u64 << 32] {
        let g_wide = whole_gqa256_graph(1, 1, 24, 2, wide);
        let plan_w = lower(&g_wide, 0, &[(Seqs, 1), (Context, 1)], &shape_dev).unwrap();
        assert!(
            plan_w
                .steps
                .iter()
                .all(|s| s.kernel.name() != "fast_gqa256_attend"),
            "picks={wide:#x} must decline fast_gqa256_attend"
        );
    }
}
