//! CUDA exact-FP32 listed GQA-256 selection, parity, and edge tests.

use tessera_attention as _;
use tessera_cuda_attention as _;

mod common;

use tessera_device::Backend;
use tessera_graph::DimName::{Context, Rows, Seqs};
use tessera_graph::{DType, Mask, NodeId, Op, Role};
use tessera_interp::{Store, Tensor, run, run_kept};
use tessera_kv::Move;
use tessera_lower::{
    Arg, Cache, Compute, Device, Extent, Pins, Source,
    form::{BF16_FORM, F32_FORM, FP8_FORM, Load},
    kept, lower,
};
use tessera_run::{Backed, HostPool, open};
use tessera_run_device::testing::runs;

use common::{
    RaggedCase, SKIP, cuda_dev, forward_gqa256_graph, make_ids, max_abs_diff, ragged_gqa256_graph,
    run_ragged_case,
};

const HOST_BIT: u32 = 1 << 30;

fn draw_f32(len: usize, state: &mut u64) -> Vec<f32> {
    (0..len)
        .map(|_| {
            *state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let bits = (*state >> 40) as i32 - (1 << 23);
            (bits as f32) * (1.0 / (1u32 << 23) as f32)
        })
        .collect()
}

fn run_ragged(
    label: &'static str,
    [seqs, ctx, rows, heads, kv_heads, picks]: [usize; 6],
    [io_form, kv_form]: [&'static dyn Load; 2],
    layout: &'static dyn kept::Layout,
    with_sinks: bool,
    tol: f32,
) {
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
        compute: Compute::Exact,
        kernel: "fast_gqa256_f32_attend",
        tol,
    });
}

fn exact_dev_min1(settings: &tessera_lower::Settings) -> Device {
    let mut dev = Device::guess(settings)
        .pinned(Pins::all(F32_FORM))
        .with_compute(Compute::Exact);
    dev.knobs
        .parse("fast_gqa256_f32_attend:min_groups=1")
        .unwrap();
    dev
}

fn check_variants(kv_form: &'static dyn Load, kv_tag: &str) {
    let mut entries = Vec::new();
    let mut keys = Vec::new();
    for (q_dt, y_form, prefix) in [
        (DType::F32, F32_FORM, ""),
        (DType::Bf16, F32_FORM, "bf16x_"),
        (DType::F32, BF16_FORM, "bf16y_"),
        (DType::Bf16, BF16_FORM, "bf16xy_"),
    ] {
        let mut g = ragged_gqa256_graph(1, 64, 16, 24, 2, 32, false);
        g.entries[0].inputs[0].ty.dtype = q_dt;
        g.nodes[0].ty.dtype = q_dt;
        let pins = Pins::default().kept(kv_form).outputs(y_form);
        let dev = cuda_dev("sm_121", Compute::Exact).pinned(pins);
        let plan = lower(&g, 0, &[(Seqs, 1), (Context, 64), (Rows, 16)], &dev).unwrap();
        let step = plan
            .steps
            .iter()
            .find(|s| s.kernel.name() == "fast_gqa256_f32_attend")
            .unwrap();
        let Source::Fixed { entry, .. } = step.kernel.source() else {
            panic!("expected fixed source");
        };
        assert_eq!(entry, format!("{prefix}tessera_gqa256_f32_{kv_tag}"));
        assert!(
            plan.steps
                .iter()
                .all(|s| s.kernel.name() != "fast_gqa256_reduce")
        );
        entries.push(entry);
        keys.push(step.kernel.load_key().unwrap());
    }
    entries.sort_unstable();
    entries.dedup();
    keys.sort_unstable();
    keys.dedup();
    assert_eq!(entries.len(), 4);
    assert_eq!(keys.len(), 4);
}

#[test]
fn gqa256_f32_selection() {
    let dev = cuda_dev("sm_121", Compute::Exact);
    // Default min_groups=32 declines decode-sized grids to listed_fused.
    for rows in [1u64, 4, 8] {
        let g = ragged_gqa256_graph(2, 128, rows, 24, 2, 64, false);
        let plan = lower(&g, 0, &[(Seqs, 2), (Context, 128), (Rows, rows)], &dev).unwrap();
        let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        assert!(
            !names.contains(&"fast_gqa256_f32_attend"),
            "rows={rows}: expected default min_groups=32 to decline, got {names:?}"
        );
        assert!(
            plan.steps.iter().any(|s| s.rule == "listed_fused"),
            "rows={rows}: expected listed_fused fallback, got {names:?}"
        );
    }

    // groups >= 32 selects direct fast_gqa256_f32_attend under default knobs.
    for rows in [16u64, 64] {
        let g = ragged_gqa256_graph(2, 128, rows, 24, 2, 64, false);
        let plan = lower(&g, 0, &[(Seqs, 2), (Context, 128), (Rows, rows)], &dev).unwrap();
        let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        assert!(
            names.contains(&"fast_gqa256_f32_attend"),
            "rows={rows}: expected fast_gqa256_f32_attend, got {names:?}"
        );
        assert!(
            !names.contains(&"fast_gqa256_reduce"),
            "rows={rows}: exact path must stay direct, got {names:?}"
        );
    }

    // min_groups knob override enables small-row dispatch explicitly.
    let mut dev_min1 = cuda_dev("sm_121", Compute::Exact);
    dev_min1
        .knobs
        .parse("fast_gqa256_f32_attend:min_groups=1")
        .unwrap();
    let g_dec = ragged_gqa256_graph(1, 128, 1, 24, 2, 64, false);
    let plan_dec = lower(
        &g_dec,
        0,
        &[(Seqs, 1), (Context, 128), (Rows, 1)],
        &dev_min1,
    )
    .unwrap();
    assert!(
        plan_dec
            .steps
            .iter()
            .any(|s| s.kernel.name() == "fast_gqa256_f32_attend")
    );

    let g_bf = ragged_gqa256_graph(1, 64, 16, 24, 2, 32, false);
    let dev_bf = cuda_dev("sm_121", Compute::Bf16);
    let plan_bf = lower(&g_bf, 0, &[(Seqs, 1), (Context, 64), (Rows, 16)], &dev_bf).unwrap();
    assert!(
        plan_bf
            .steps
            .iter()
            .all(|s| s.kernel.name() != "fast_gqa256_f32_attend")
    );

    let g_mha = ragged_gqa256_graph(1, 64, 16, 2, 2, 32, false);
    let plan_mha = lower(&g_mha, 0, &[(Seqs, 1), (Context, 64), (Rows, 16)], &dev).unwrap();
    assert!(
        plan_mha
            .steps
            .iter()
            .all(|s| s.kernel.name() != "fast_gqa256_f32_attend")
    );

    let dev75_f32 = cuda_dev("sm_75", Compute::Exact).pinned(Pins::all(F32_FORM));
    let plan75 = lower(
        &g_bf,
        0,
        &[(Seqs, 1), (Context, 64), (Rows, 16)],
        &dev75_f32,
    )
    .unwrap();
    assert!(
        plan75
            .steps
            .iter()
            .any(|s| s.kernel.name() == "fast_gqa256_f32_attend")
    );
    let dev75_bf =
        cuda_dev("sm_75", Compute::Exact).pinned(Pins::all(BF16_FORM).outputs(BF16_FORM));
    let plan75_bf = lower(&g_bf, 0, &[(Seqs, 1), (Context, 64), (Rows, 16)], &dev75_bf).unwrap();
    assert!(
        plan75_bf
            .steps
            .iter()
            .all(|s| s.kernel.name() != "fast_gqa256_f32_attend")
    );

    let g_bad = forward_gqa256_graph(Mask::Causal, 1, Some(16), 2, 24, 2, 1);
    let plan_bad = lower(&g_bad, 0, &[(Seqs, 1), (Rows, 16), (Context, 2)], &dev).unwrap();
    assert!(
        plan_bad
            .steps
            .iter()
            .all(|s| s.kernel.name() != "fast_gqa256_f32_attend")
    );

    let wide = (u32::MAX as u64) - 8;
    let g_wide = ragged_gqa256_graph(1, 64, 16, 24, 2, wide, false);
    let plan_wide = lower(&g_wide, 0, &[(Seqs, 1), (Context, 64), (Rows, 16)], &dev).unwrap();
    assert!(
        plan_wide
            .steps
            .iter()
            .all(|s| s.kernel.name() != "fast_gqa256_f32_attend")
    );

    check_variants(FP8_FORM, "fp8");
    check_variants(BF16_FORM, "bf16");
    check_variants(F32_FORM, "f32");
}

#[test]
fn gqa256_f32_parity() {
    let d = kept::DENSE;
    let p = &kept::PAGED16;
    run_ragged(
        "f32_kv_splitk",
        [1, 64, 16, 24, 2, 48],
        [F32_FORM, F32_FORM],
        d,
        false,
        1e-5,
    );
    run_ragged(
        "bf16_kv_f32_io",
        [2, 64, 16, 24, 2, 48],
        [F32_FORM, BF16_FORM],
        p,
        false,
        1e-2,
    );
    run_ragged(
        "bf16_io_paged16",
        [2, 64, 32, 24, 2, 48],
        [BF16_FORM, BF16_FORM],
        p,
        false,
        2e-2,
    );
    run_ragged(
        "fp8_kv_paged16",
        [2, 64, 16, 24, 2, 48],
        [BF16_FORM, FP8_FORM],
        p,
        false,
        5e-2,
    );
    run_ragged(
        "f32_ring_kv",
        [2, 32, 16, 24, 2, 24],
        [F32_FORM, F32_FORM],
        kept::RING,
        false,
        1e-5,
    );
    run_ragged(
        "gqa24_sinks",
        [1, 48, 16, 24, 1, 32],
        [F32_FORM, F32_FORM],
        d,
        true,
        1e-5,
    );
}

fn check_exact_and_range(settings: &tessera_lower::Settings) {
    let g = forward_gqa256_graph(Mask::Causal, 1, None, 16, 24, 2, 32);
    let z = |h, val| Tensor::f32(vec![1, 16, h, 256], vec![val; 16 * h * 256]);
    let mut ids_one = vec![SKIP; 16 * 32];
    for row in ids_one.chunks_mut(32) {
        row[0] = 0;
    }
    let ins_257 = [
        z(24, 0.0),
        z(2, 0.0),
        z(2, 257.0),
        Tensor::u32(vec![1, 16, 32], ids_one),
    ];
    let views_257: Vec<_> = ins_257.iter().map(Tensor::view).collect();

    let mut ids_multi = vec![SKIP; 16 * 32];
    for (r, row) in ids_multi.chunks_mut(32).enumerate() {
        for (i, dst) in row.iter_mut().take((r + 1).min(16)).enumerate() {
            *dst = i as u32;
        }
    }
    let ins_max = [
        z(24, 0.0),
        z(2, 0.0),
        z(2, f32::MAX),
        Tensor::u32(vec![1, 16, 32], ids_multi.clone()),
    ];
    let views_max: Vec<_> = ins_max.iter().map(Tensor::view).collect();

    let mut k_ext = vec![0.0f32; 16 * 2 * 256];
    let mut v_ext = vec![0.0f32; 16 * 2 * 256];
    for t in 0..16 {
        let k_val = if t % 2 == 0 { 40.0f32 } else { -40.0f32 };
        let v_val = (t as f32) + 1.5;
        for h in 0..2 {
            for d in 0..256 {
                k_ext[(t * 2 + h) * 256 + d] = k_val;
                v_ext[(t * 2 + h) * 256 + d] = v_val;
            }
        }
    }
    let ins_ext = vec![
        z(24, 1.0),
        Tensor::f32(vec![1, 16, 2, 256], k_ext),
        Tensor::f32(vec![1, 16, 2, 256], v_ext),
        Tensor::u32(vec![1, 16, 32], ids_multi),
    ];
    let exp_ext = run(&g, &[], 0, &ins_ext).unwrap();
    let views_ext: Vec<_> = ins_ext.iter().map(Tensor::view).collect();

    let dev = Device::guess(settings)
        .pinned(Pins::all(F32_FORM))
        .with_compute(Compute::Exact);
    let plan = lower(&g, 0, &[(Seqs, 1), (Context, 16)], &dev).unwrap();
    assert!(
        plan.steps
            .iter()
            .any(|s| s.kernel.name() == "fast_gqa256_f32_attend")
    );
    let got_257 = open(plan.clone(), settings)
        .unwrap()
        .run(&views_257)
        .unwrap();
    assert!(
        got_257[0].floats().unwrap().iter().all(|&v| v == 257.0),
        "expected exact 257.0"
    );
    let got_max = open(plan.clone(), settings)
        .unwrap()
        .run(&views_max)
        .unwrap();
    assert!(
        got_max[0]
            .floats()
            .unwrap()
            .iter()
            .all(|&v| v.is_finite() && (v - f32::MAX).abs() <= f32::MAX * 1e-5),
        "expected finite f32::MAX output"
    );
    let got_ext = open(plan, settings).unwrap().run(&views_ext).unwrap();
    let (de, ae) = max_abs_diff(got_ext[0].floats().unwrap(), exp_ext[0].floats().unwrap());
    assert!(de <= 1.0e-5, "extreme: diff={de} at {ae}");
}

fn check_holes_and_windows(settings: &tessera_lower::Settings) {
    let g_hole = forward_gqa256_graph(Mask::Causal, 1, None, 16, 24, 2, 32);
    let z = |r, h, val| Tensor::f32(vec![1, r, h, 256], vec![val; r * h * 256]);
    let mut hole_ids = vec![SKIP; 16 * 32];
    for (r, row) in hole_ids.chunks_mut(32).enumerate() {
        if r == 0 {
            continue;
        }
        row[11] = 0;
        if r >= 2 {
            row[29] = r as u32;
        }
    }
    let hole_ins = vec![
        z(16, 24, 0.25),
        z(16, 2, 0.5),
        z(16, 2, 12.5),
        Tensor::u32(vec![1, 16, 32], hole_ids),
    ];
    let hole_exp = run(&g_hole, &[], 0, &hole_ins).unwrap();
    let hole_views: Vec<_> = hole_ins.iter().map(Tensor::view).collect();
    for kv in [F32_FORM, BF16_FORM] {
        let dev = Device::guess(settings)
            .pinned(Pins::all(F32_FORM).kept(kv))
            .with_compute(Compute::Exact);
        let plan = lower(&g_hole, 0, &[(Seqs, 1), (Context, 16)], &dev).unwrap();
        assert!(
            plan.steps
                .iter()
                .any(|s| s.kernel.name() == "fast_gqa256_f32_attend")
        );
        let got = open(plan, settings).unwrap().run(&hole_views).unwrap();
        let (diff, at) = max_abs_diff(got[0].floats().unwrap(), hole_exp[0].floats().unwrap());
        assert!(
            diff <= 1.0e-5,
            "holes kv={}: diff={diff} at {at}",
            kv.name()
        );
    }

    let g_bi = forward_gqa256_graph(Mask::Bidirectional, 1, Some(4), 2, 24, 2, 1);
    let bi_ins = vec![
        z(4, 24, 0.0),
        z(2, 2, 0.0),
        z(2, 2, 3.25),
        Tensor::u32(vec![1, 4, 1], vec![0; 4]),
    ];
    let bi_exp = run(&g_bi, &[], 0, &bi_ins).unwrap();
    let bi_views: Vec<_> = bi_ins.iter().map(Tensor::view).collect();
    let dev = exact_dev_min1(settings);
    let plan_bi = lower(&g_bi, 0, &[(Seqs, 1), (Rows, 4), (Context, 2)], &dev).unwrap();
    assert!(
        plan_bi
            .steps
            .iter()
            .any(|s| s.kernel.name() == "fast_gqa256_f32_attend")
    );
    let got_bi = open(plan_bi, settings).unwrap().run(&bi_views).unwrap();
    let (diff_bi, at_bi) = max_abs_diff(got_bi[0].floats().unwrap(), bi_exp[0].floats().unwrap());
    assert!(diff_bi <= 1.0e-5, "bidir: diff={diff_bi} at {at_bi}");

    let mut win_ids = vec![SKIP; 4 * 32];
    for row in win_ids.chunks_mut(32) {
        row[23] = 0;
    }
    let win_ins = [
        z(4, 24, 0.0),
        z(4, 2, 0.0),
        z(4, 2, 2.0),
        Tensor::u32(vec![1, 4, 32], win_ids),
    ];
    let win_views: Vec<_> = win_ins.iter().map(Tensor::view).collect();
    for (mask, want_after) in [
        (Mask::Within(1u64 << 32), u32::MAX),
        (Mask::Back(1u64 << 32), 0u32),
    ] {
        let g = forward_gqa256_graph(mask, 1, None, 4, 24, 2, 32);
        let plan = lower(&g, 0, &[(Seqs, 1), (Context, 4)], &dev).unwrap();
        let step = plan
            .steps
            .iter()
            .find(|s| s.kernel.name() == "fast_gqa256_f32_attend")
            .unwrap();
        let args = &step.launches()[0].args;
        assert_eq!(args[17].u32(), Some(u32::MAX));
        assert_eq!(args[18].u32(), Some(want_after));
        let exp = run(&g, &[], 0, &win_ins).unwrap();
        let got = open(plan, settings).unwrap().run(&win_views).unwrap();
        let (d, at) = max_abs_diff(got[0].floats().unwrap(), exp[0].floats().unwrap());
        assert!(d <= 1.0e-5, "{mask:?}: diff={d} at {at}");
    }
}

fn check_empty_sink(settings: &tessera_lower::Settings) {
    let sink = common::empty_sink_case();
    let v0: Vec<_> = sink.f0.iter().map(Tensor::view).collect();
    let v1: Vec<_> = sink.f1.iter().map(Tensor::view).collect();
    let dev = exact_dev_min1(settings);
    let plan = lower(&sink.graph, 0, &[(Seqs, 1), (Context, 64), (Rows, 1)], &dev).unwrap();
    assert!(
        plan.steps
            .iter()
            .any(|s| s.kernel.name() == "fast_gqa256_f32_attend")
    );
    let mut runner = open(plan, settings).unwrap();
    runner.load(0, sink.weight.view()).unwrap();
    let got0 = runner.run(&v0).unwrap();
    let got1 = runner.run(&v1).unwrap();
    let (d0, a0) = max_abs_diff(got0[0].floats().unwrap(), sink.w0[0].floats().unwrap());
    let (d1, a1) = max_abs_diff(got1[0].floats().unwrap(), sink.w1[0].floats().unwrap());
    assert!(d0 <= 1.0e-5, "sink call0: diff={d0} at {a0}");
    assert!(d1 <= 1.0e-5, "sink empty: diff={d1} at {a1}");
}

fn check_small_and_extreme(settings: &tessera_lower::Settings) {
    let dev = exact_dev_min1(settings);

    // Small probability (exp(-103) * 1e38) across tiles.
    let g_sp = forward_gqa256_graph(Mask::Causal, 1, None, 2, 24, 2, 32);
    let mut q_sp = vec![0.0f32; 2 * 24 * 256];
    for row in q_sp.chunks_mut(256) {
        row[0] = 16.0;
    }
    let mut k_sp = vec![0.0f32; 2 * 2 * 256];
    for h in 0..2 {
        k_sp[(2 + h) * 256] = -103.0;
    }
    let mut v_sp = vec![0.0f32; 2 * 2 * 256];
    v_sp[2 * 256..].fill(1.0e38);
    let mut ids_sp = vec![SKIP; 2 * 32];
    ids_sp[0] = 0;
    ids_sp[32] = 0;
    ids_sp[32 + 16] = 1;
    let ins_sp = vec![
        Tensor::f32(vec![1, 2, 24, 256], q_sp),
        Tensor::f32(vec![1, 2, 2, 256], k_sp),
        Tensor::f32(vec![1, 2, 2, 256], v_sp),
        Tensor::u32(vec![1, 2, 32], ids_sp),
    ];
    let exp_sp = run(&g_sp, &[], 0, &ins_sp).unwrap();
    let views_sp: Vec<_> = ins_sp.iter().map(Tensor::view).collect();
    let plan = lower(&g_sp, 0, &[(Seqs, 1), (Context, 2)], &dev).unwrap();
    assert!(
        plan.steps
            .iter()
            .any(|s| s.kernel.name() == "fast_gqa256_f32_attend")
    );
    let got = open(plan.clone(), settings)
        .unwrap()
        .run(&views_sp)
        .unwrap();
    let got_r1 = &got[0].floats().unwrap()[24 * 256..];
    let exp_r1 = &exp_sp[0].floats().unwrap()[24 * 256..];
    let (diff, at) = max_abs_diff(got_r1, exp_r1);
    assert!(
        diff <= 1.0e-10 && got_r1[0] > 1.0e-7,
        "small_prob: got={} exp={} diff={diff} at {at}",
        got_r1[0],
        exp_r1[0]
    );

    // Subnormal V=from_bits(1) and mixed-channel (f32::MAX + from_bits(1)).
    let tiny = f32::from_bits(1);
    let mut v_mix = vec![tiny; 2 * 2 * 256];
    for row in v_mix.chunks_mut(256) {
        row[0] = f32::MAX;
    }
    let mut ids_one = vec![SKIP; 2 * 32];
    ids_one[0] = 0;
    ids_one[32] = 0;
    let ins_mix = [
        Tensor::f32(vec![1, 2, 24, 256], vec![0.0; 2 * 24 * 256]),
        Tensor::f32(vec![1, 2, 2, 256], vec![0.0; 2 * 2 * 256]),
        Tensor::f32(vec![1, 2, 2, 256], v_mix),
        Tensor::u32(vec![1, 2, 32], ids_one),
    ];
    let views_mix: Vec<_> = ins_mix.iter().map(Tensor::view).collect();
    let got = open(plan, settings).unwrap().run(&views_mix).unwrap();
    for (i, &val) in got[0].floats().unwrap().iter().enumerate() {
        if i % 256 == 0 {
            assert!(
                val.is_finite() && (val - f32::MAX).abs() <= f32::MAX * 1.0e-5,
                "mixed d=0 at {i}: got {val}"
            );
        } else {
            assert_eq!(
                val.to_bits(),
                1,
                "subnormal at {i}: got bits {}",
                val.to_bits()
            );
        }
    }

    // Three equal f32::MAX keys across tiles.
    let g_max3 = forward_gqa256_graph(Mask::Causal, 1, None, 3, 24, 2, 48);
    let mut ids_max3 = vec![SKIP; 3 * 48];
    for r in 0..3 {
        ids_max3[r * 48] = 0;
        if r >= 1 {
            ids_max3[r * 48 + 16] = 1;
        }
        if r >= 2 {
            ids_max3[r * 48 + 32] = 2;
        }
    }
    let ins_max3 = [
        Tensor::f32(vec![1, 3, 24, 256], vec![0.0; 3 * 24 * 256]),
        Tensor::f32(vec![1, 3, 2, 256], vec![0.0; 3 * 2 * 256]),
        Tensor::f32(vec![1, 3, 2, 256], vec![f32::MAX; 3 * 2 * 256]),
        Tensor::u32(vec![1, 3, 48], ids_max3),
    ];
    let views_max3: Vec<_> = ins_max3.iter().map(Tensor::view).collect();
    let plan3 = lower(&g_max3, 0, &[(Seqs, 1), (Context, 3)], &dev).unwrap();
    let got3 = open(plan3, settings).unwrap().run(&views_max3).unwrap();
    assert!(
        got3[0]
            .floats()
            .unwrap()
            .iter()
            .all(|&v| v.is_finite() && (v - f32::MAX).abs() <= f32::MAX * 1.0e-5),
        "max3: expected finite f32::MAX"
    );
}

fn check_split_pool(settings: &tessera_lower::Settings) {
    let mut g = ragged_gqa256_graph(1, 32, 16, 24, 2, 32, false);
    let mut extra = g
        .nodes
        .iter()
        .find(|n| n.op == Op::Append(0))
        .unwrap()
        .clone();
    extra.op = Op::Append(2);
    g.kept.push(g.kept[0].clone());
    let extra_id = NodeId(g.nodes.len() as u32);
    g.nodes.push(extra);
    let mut extra_out = g.entries[0].outputs[0].clone();
    extra_out.node = extra_id;
    extra_out.role = Role::Keys;
    g.entries[0].outputs.push(extra_out);
    tessera_graph::verify(&g).unwrap();

    // Mixed sparse/dense K vs V must decline fast_gqa256_f32_attend cleanly.
    let mut g_mix = ragged_gqa256_graph(1, 32, 4, 24, 2, 32, false);
    let v_id = NodeId(
        g_mix
            .nodes
            .iter()
            .position(|n| n.op == Op::Append(1))
            .unwrap() as u32,
    );
    let mut dense_att = g_mix
        .nodes
        .iter()
        .find(|n| matches!(n.op, Op::Attend(_)))
        .unwrap()
        .clone();
    if let Op::Attend(ref mut a) = dense_att.op {
        a.picked = false;
    }
    dense_att.args = vec![
        dense_att.args[0],
        v_id,
        v_id,
        dense_att.args[3],
        dense_att.args[4],
    ];
    let touch_id = NodeId(g_mix.nodes.len() as u32);
    g_mix.nodes.push(dense_att);
    let mut v_out = g_mix.entries[0].outputs[0].clone();
    v_out.node = touch_id;
    g_mix.entries[0].outputs.push(v_out);
    tessera_graph::verify(&g_mix).unwrap();

    let mut dev = exact_dev_min1(settings);
    dev.kept = &kept::PAGED16;
    dev.index_rows = Some((64, 128));
    let plan_mix = lower(&g_mix, 0, &[(Seqs, 1), (Context, 32), (Rows, 4)], &dev).unwrap();
    assert!(
        plan_mix
            .steps
            .iter()
            .all(|s| s.kernel.name() != "fast_gqa256_f32_attend"),
        "mixed sparse/dense KV pools must decline fast_gqa256_f32_attend"
    );

    let plan_pre = lower(&g, 0, &[(Seqs, 1), (Context, 32), (Rows, 16)], &dev).unwrap();
    let plan_dec = lower(&g, 0, &[(Seqs, 1), (Context, 32), (Rows, 4)], &dev).unwrap();
    let sparse_tbl = plan_pre.table.expect("sparse page table");
    let dense_tbl = plan_pre.index_table.expect("dense index page table");
    assert_ne!(sparse_tbl, dense_tbl);
    for plan in [&plan_pre, &plan_dec] {
        let step = plan
            .steps
            .iter()
            .find(|s| s.kernel.name() == "fast_gqa256_f32_attend")
            .unwrap();
        assert_eq!(
            step.launches()[0].args[20],
            Arg::at(plan.table.unwrap(), 0),
            "sparse picked KV must bind plan.table, not plan.index_table"
        );
    }

    let mut seed = 713u64;
    let make_step = |start: u32, rows: usize, n: &mut u64| {
        let slots = vec![0u32; rows];
        let pos: Vec<u32> = (start..start + rows as u32).collect();
        let ids = make_ids(&pos, 32, 32, false);
        vec![
            Tensor::f32(vec![rows, 24, 256], draw_f32(rows * 24 * 256, n)),
            Tensor::f32(vec![rows, 2, 256], draw_f32(rows * 2 * 256, n)),
            Tensor::f32(vec![rows, 2, 256], draw_f32(rows * 2 * 256, n)),
            Tensor::u32(vec![rows, 32], ids),
            Tensor::u32(vec![rows], slots),
            Tensor::u32(vec![rows], pos),
        ]
    };
    let pre_in = make_step(0, 16, &mut seed);
    let dec_in = make_step(16, 4, &mut seed);
    let mut store = Store::default();
    let want_pre = run_kept(&g, &[], &mut store, 0, &pre_in).unwrap();
    let want_dec = run_kept(&g, &[], &mut store, 0, &dec_in).unwrap();

    let upload_u32 = |r: &mut dyn tessera_run::Run, slot, vals: &[u32]| {
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        r.held_mut().upload(slot, &bytes).unwrap();
    };
    let mut runner = open(plan_pre.clone(), settings).unwrap();
    assert_ne!(
        runner.open_host_kv(4, 16, Backed::Own).unwrap(),
        HostPool::None
    );
    // Distinct sparse [1, 0] vs dense [0, 1] maps.
    upload_u32(&mut *runner, sparse_tbl, &[1, 0]);
    upload_u32(&mut *runner, dense_tbl, &[0, 1]);
    let pre_views: Vec<_> = pre_in.iter().map(Tensor::view).collect();
    let got_pre = runner.run(&pre_views).unwrap();
    let (dp, ap) = max_abs_diff(got_pre[0].floats().unwrap(), want_pre[0].floats().unwrap());
    assert!(dp <= 1.0e-5, "split-pool prefill: diff={dp} at {ap}");

    // Demote sparse phys page 1 to host and poison VRAM.
    assert!(runner.move_kv_pages(Move::Demote, &[(1, 2)]).unwrap());
    let pbytes = 16 * 2 * 256 * 4;
    let poison: Vec<u8> = vec![f32::NAN; 16 * 2 * 256]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    for &(_, slot) in &plan_pre.kept[..2] {
        runner.held_mut().upload_at(slot, pbytes, &poison).unwrap();
    }

    runner.replan(&plan_dec).unwrap();
    upload_u32(&mut *runner, plan_dec.table.unwrap(), &[HOST_BIT | 2, 0]);
    upload_u32(&mut *runner, plan_dec.index_table.unwrap(), &[0, 1]);
    let dec_views: Vec<_> = dec_in.iter().map(Tensor::view).collect();
    let got_dec = runner.run(&dec_views).unwrap();
    let (dd, ad) = max_abs_diff(got_dec[0].floats().unwrap(), want_dec[0].floats().unwrap());
    assert!(
        dd <= 1.0e-5,
        "split-pool host-tier decode: diff={dd} at {ad}"
    );
}

fn pad_f32(t: &Tensor, bucket: usize) -> Tensor {
    let mut shape = t.shape.clone();
    let row_len: usize = shape[1..].iter().product();
    shape[0] = bucket;
    let mut data = vec![f32::NAN; bucket * row_len];
    let src = t.floats().unwrap();
    data[..src.len()].copy_from_slice(src);
    Tensor::f32(shape, data)
}

fn pad_u32(t: &Tensor, bucket: usize, fill_val: u32) -> Tensor {
    let mut shape = t.shape.clone();
    let row_len: usize = shape[1..].iter().product();
    shape[0] = bucket;
    let mut data = vec![fill_val; bucket * row_len];
    let bytes = t.view().bytes().unwrap();
    let (chunks, _) = bytes.as_chunks::<4>();
    for (dst, &chunk) in data.iter_mut().zip(chunks) {
        *dst = u32::from_le_bytes(chunk);
    }
    Tensor::u32(shape, data)
}

fn check_bucketed_rows(settings: &tessera_lower::Settings) {
    let g = ragged_gqa256_graph(2, 64, 16, 24, 2, 32, false);
    let dev = Device::guess(settings)
        .pinned(Pins::all(F32_FORM))
        .with_compute(Compute::Exact);
    let mut cache = Cache::default();
    let (plan, bound) = cache
        .upto(&g, 0, &[(Rows, 3), (Context, 64), (Seqs, 2)], &[Rows], &dev)
        .unwrap();
    let bucket = bound[0].1 as usize;
    assert!(bucket >= 16);
    let attend = plan
        .steps
        .iter()
        .find(|s| s.kernel.name() == "fast_gqa256_f32_attend")
        .unwrap();
    assert!(
        matches!(
            attend.launches()[0].args[9],
            Arg::Size(Extent::Dim {
                name: Rows,
                mul: 1,
                add: 0,
                ..
            })
        ),
        "expected runtime Rows arg, got {:?}",
        attend.launches()[0].args[9]
    );

    let mut runner = open(plan.clone(), settings).unwrap();
    let mut store = Store::default();
    let mut seed = 919u64;
    let mut cursor = [0u32; 2];
    for live in [5usize, 3, 1, 7, 2] {
        let mut slots = Vec::with_capacity(live);
        let mut pos = Vec::with_capacity(live);
        for r in 0..live {
            let s = r % 2;
            slots.push(s as u32);
            pos.push(cursor[s]);
            cursor[s] += 1;
        }
        let ids = make_ids(&pos, 32, 64, false);
        let raw = vec![
            Tensor::f32(vec![live, 24, 256], draw_f32(live * 24 * 256, &mut seed)),
            Tensor::f32(vec![live, 2, 256], draw_f32(live * 2 * 256, &mut seed)),
            Tensor::f32(vec![live, 2, 256], draw_f32(live * 2 * 256, &mut seed)),
            Tensor::u32(vec![live, 32], ids),
            Tensor::u32(vec![live], slots),
            Tensor::u32(vec![live], pos),
        ];
        let want = run_kept(&g, &[], &mut store, 0, &raw).unwrap();
        let padded = [
            pad_f32(&raw[0], bucket),
            pad_f32(&raw[1], bucket),
            pad_f32(&raw[2], bucket),
            pad_u32(&raw[3], bucket, 0),
            pad_u32(&raw[4], bucket, 0),
            pad_u32(&raw[5], bucket, 63),
        ];
        let views: Vec<_> = padded.iter().map(Tensor::view).collect();
        let out_slot = plan.outputs[0].slot;
        let sentinel: Vec<u8> = vec![-777.0f32; bucket * 24 * 256]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        runner.held_mut().upload(out_slot, &sentinel).unwrap();
        runner.bind(Rows, live as u32);
        let got = runner.run(&views).unwrap();
        let all_out = got[0].floats().unwrap();
        let live_elems = live * 24 * 256;
        let (d, at) = max_abs_diff(&all_out[..live_elems], want[0].floats().unwrap());
        assert!(d <= 1.0e-5, "bucketed live={live}: diff={d} at {at}");
        assert!(
            all_out[live_elems..].iter().all(|&v| v == -777.0),
            "bucketed live={live}: inactive output rows were overwritten"
        );
    }
}

fn check_same_channel_cancel(settings: &tessera_lower::Settings) {
    let run_case = |scores: &[f32], vals: &[f32], picks: usize, at: &[usize]| {
        let n = vals.len();
        let g = forward_gqa256_graph(Mask::Causal, 1, None, n as u64, 24, 2, picks as u64);
        let mut q_data = vec![0.0f32; n * 24 * 256];
        for row in q_data.chunks_mut(256) {
            row[0] = 16.0;
        }
        let mut k_data = vec![0.0f32; n * 2 * 256];
        let mut v_data = vec![0.0f32; n * 2 * 256];
        for (k, (&sc, &val)) in scores.iter().zip(vals).enumerate() {
            for h in 0..2 {
                k_data[(k * 2 + h) * 256] = sc;
            }
            v_data[k * 2 * 256..(k + 1) * 2 * 256].fill(val);
        }
        let mut ids = vec![SKIP; n * picks];
        for (k, &pos) in at.iter().enumerate() {
            ids[(n - 1) * picks + pos] = k as u32;
        }
        let ins = vec![
            Tensor::f32(vec![1, n, 24, 256], q_data),
            Tensor::f32(vec![1, n, 2, 256], k_data),
            Tensor::f32(vec![1, n, 2, 256], v_data),
            Tensor::u32(vec![1, n, picks], ids),
        ];
        let exp = run(&g, &[], 0, &ins).unwrap();
        let dev = exact_dev_min1(settings);
        let plan = lower(&g, 0, &[(Seqs, 1), (Context, n as u64)], &dev).unwrap();
        assert!(
            plan.steps
                .iter()
                .any(|s| s.kernel.name() == "fast_gqa256_f32_attend")
        );
        let views: Vec<_> = ins.iter().map(Tensor::view).collect();
        let got = open(plan, settings).unwrap().run(&views).unwrap();
        let off = (n - 1) * 24 * 256;
        (
            got[0].floats().unwrap()[off..].to_vec(),
            exp[0].floats().unwrap()[off..].to_vec(),
        )
    };

    // Four equal scores: MAX, -MAX, from_bits(4), 0 -> bits(1).
    let z4 = [0.0; 4];
    let four = [f32::MAX, -f32::MAX, f32::from_bits(4), 0.0];
    for (picks, at) in [(8, &[0usize, 1, 2, 3][..]), (32, &[0, 8, 16, 24][..])] {
        let (got, exp) = run_case(&z4, &four, picks, at);
        assert!(exp.iter().all(|&v| v.to_bits() == 1));
        assert!(
            got.iter().all(|&v| v.to_bits() == 1),
            "cancel4 picks={picks}: got bits {}",
            got[0].to_bits()
        );
    }

    // Three equal scores: MAX, -MAX, 0 -> exact 0.0.
    let z3 = [0.0; 3];
    let three = [f32::MAX, -f32::MAX, 0.0];
    for (picks, at) in [(8, &[0usize, 1, 2][..]), (24, &[0, 8, 16][..])] {
        let (got, exp) = run_case(&z3, &three, picks, at);
        assert!(exp.iter().all(|&v| v == 0.0));
        assert!(
            got.iter().all(|&v| v == 0.0),
            "cancel3 picks={picks}: got {}",
            got[0]
        );
    }

    // Unequal 3+2 occupancy: MAX, 0, 0, -MAX, 0 -> exact 0.0.
    let (got5, exp5) = run_case(
        &[0.0; 5],
        &[f32::MAX, 0.0, 0.0, -f32::MAX, 0.0],
        16,
        &[0, 1, 2, 8, 9],
    );
    assert!(exp5.iter().all(|&v| v == 0.0));
    assert!(got5.iter().all(|&v| v == 0.0), "cancel5: got {}", got5[0]);

    // Finite cancellation residual across tiles: [2^25, 0, -2^25, 1] -> 0.25.
    let (got_fin, exp_fin) = run_case(&z4, &[33554432.0, 0.0, -33554432.0, 1.0], 16, &[0, 1, 8, 9]);
    assert!(exp_fin.iter().all(|&v| v == 0.25));
    assert!(
        got_fin.iter().all(|&v| v == 0.25),
        "finite_cancel: got {}",
        got_fin[0]
    );

    // Underflowing merge weight must propagate valid NaN (both tile orders).
    for (sc, vs) in [
        ([-200.0, -200.0, 0.0, 0.0], [f32::NAN, 0.0, 2.0, 2.0]),
        ([0.0, 0.0, -200.0, -200.0], [2.0, 2.0, f32::NAN, 0.0]),
    ] {
        let (got_nan, exp_nan) = run_case(&sc, &vs, 16, &[0, 1, 8, 9]);
        assert!(exp_nan.iter().all(|v| v.is_nan()));
        assert!(
            got_nan.iter().all(|v| v.is_nan()),
            "underflow_nan sc={sc:?}: got {}",
            got_nan[0]
        );
    }
}

#[test]
fn gqa256_f32_edges() {
    for settings in runs() {
        if settings.gpu() != Some(Backend::Cuda) {
            continue;
        }
        check_exact_and_range(&settings);
        check_holes_and_windows(&settings);
        check_empty_sink(&settings);
        check_small_and_extreme(&settings);
        check_same_channel_cancel(&settings);
        check_split_pool(&settings);
        check_bucketed_rows(&settings);
    }
}
