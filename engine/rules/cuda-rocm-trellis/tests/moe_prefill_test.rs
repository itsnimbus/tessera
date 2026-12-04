//! Selection, knob, and CUDA parity tests for fused prefill MoE.

mod common;

use common::{
    MoeSpec, entries, fill_f32, layer_scope, live_cuda, moe_graph, moe_pins, pack_cycled, sm120,
};
use tessera_cuda_rocm_trellis as _;
use tessera_device_linear as _;
use tessera_graph::DimName::Rows;
use tessera_graph::Order;
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::named;
use tessera_lower::{Compute, Device, Platform, Settings, Source, Weight, lower};
use tessera_run::open;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

type GpuCtx = (Settings, Platform);

fn synth_device(fname: &str, bf16: bool, compute: Compute) -> (Platform, Device) {
    let plat = sm120("NVIDIA RTX 5090", 170, 1792e9);
    let dev = pf_device(&plat, fname, bf16, compute);
    (plat, dev)
}

fn pf_device(plat: &Platform, fname: &str, bf16: bool, compute: Compute) -> Device {
    Device::default()
        .on(plat.clone())
        .with_compute(compute)
        .pinned(moe_pins(fname, bf16))
}

fn live_gpu() -> Option<GpuCtx> {
    let ctx = live_cuda()?;
    ctx.1.row.as_ref()?.bf16_tile?;
    Some(ctx)
}

fn assert_entries(tag: &str, plan: &tessera_lower::Plan, wants: &[&str]) {
    let got = entries(plan, |_| true);
    for &want in wants {
        assert!(got.contains(&want), "{tag}: missing {want} in {got:?}");
    }
}

struct PfCase<'a> {
    spec: MoeSpec,
    fname: &'a str,
    rows: usize,
    knobs: &'a [&'a str],
    picks: Vec<u32>,
    wts: Vec<f32>,
    x_in: Option<Tensor>,
    seed: u64,
}

fn run_case(ctx: &GpuCtx, c: PfCase<'_>) -> (Vec<f32>, Vec<f32>) {
    let dev = pf_device(&ctx.1, c.fname, c.spec.bf16_io, Compute::Bf16);
    run_on(ctx, c, dev, "picked_trellis_moe_prefill")
}

fn run_on(ctx: &GpuCtx, c: PfCase<'_>, mut dev: Device, rule: &str) -> (Vec<f32>, Vec<f32>) {
    let PfCase {
        spec,
        fname,
        rows,
        knobs: knob_specs,
        picks,
        wts,
        x_in,
        seed,
    } = c;
    let mut rng = Noise(seed);
    let g = moe_graph(spec, None);
    let form = named(fname).unwrap();
    for ks in knob_specs.iter().copied().chain(["f16=1"]) {
        dev.knobs
            .parse(&format!("picked_trellis_moe_prefill:{ks}"))
            .unwrap();
    }
    let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
    assert!(
        plan.steps.iter().any(|s| s.rule == rule),
        "{fname}: {:?}",
        plan.steps.iter().map(|s| s.rule).collect::<Vec<_>>()
    );
    if rule == "picked_trellis_moe_prefill" && spec.signs_in && !spec.bf16_w {
        assert!(!plan.steps.iter().any(|s| s.rule == "map"));
    }

    let mut runner = open(plan, &ctx.0).unwrap();
    let mut ref_w = Vec::new();
    let side = 1u32;
    let dims = [
        (spec.hidden, spec.ffn),
        (spec.hidden, spec.ffn),
        (spec.ffn, spec.out_dim),
    ];
    for (idx, (in_d, out_d)) in dims.into_iter().enumerate() {
        let packed = pack_cycled([spec.experts, in_d, out_d], fname, side, &mut rng);
        let su = fill_f32(vec![spec.experts, in_d], 1.0, &mut rng);
        let sv = fill_f32(vec![spec.experts, out_d], 0.25, &mut rng);
        let base = (idx * 3) as u32;
        runner
            .load_weight(base, &Weight::Packed(form, packed.clone()))
            .unwrap();
        runner.load(base + 1, su.view()).unwrap();
        runner.load(base + 2, sv.view()).unwrap();
        ref_w.push(Tensor::f32(
            vec![spec.experts, out_d, in_d],
            form.unpack_all(&packed),
        ));
        ref_w.push(su);
        ref_w.push(sv);
    }
    let mut wi = 9u32;
    if spec.signs_out {
        let sg = fill_f32(vec![spec.out_dim], 1.0, &mut rng);
        runner.load(wi, sg.view()).unwrap();
        ref_w.push(sg);
        wi += 1;
    }
    if spec.signs_in {
        let sg = fill_f32(vec![spec.hidden], 1.0, &mut rng);
        runner.load(wi, sg.view()).unwrap();
        ref_w.push(sg);
    }

    let x_t = x_in.unwrap_or_else(|| fill_f32(vec![rows, spec.hidden], 0.5, &mut rng));
    let p_t = Tensor::u32(vec![rows, spec.top_k], picks);
    let w_t = Tensor::f32(vec![rows, spec.top_k], wts);
    let got = runner
        .run(&[x_t.view(), p_t.view(), w_t.view()])
        .unwrap()
        .remove(0)
        .floats()
        .unwrap()
        .to_vec();
    let want = run(&g, &ref_w, 0, &[x_t, p_t, w_t])
        .unwrap()
        .remove(0)
        .floats()
        .unwrap()
        .to_vec();
    (got, want)
}

fn assert_parity(tag: &str, got: &[f32], want: &[f32], min_cos: f32) {
    assert_eq!(got.len(), want.len(), "{tag}: length");
    assert!(got.iter().all(|v| v.is_finite()), "{tag}: non-finite");
    let peak = want.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    if peak == 0.0 {
        assert!(got.iter().all(|&v| v == 0.0), "{tag}: non-zero");
        return;
    }
    let cos = cosine_f32(got, want);
    let diff = max_abs_diff(got, want);
    assert!(
        cos >= min_cos && diff < 0.08 * peak + 1e-3,
        "{tag}: cos={cos:.6} diff={diff:.6} peak={peak:.6}"
    );
}

#[test]
fn pf_select_rules() {
    let (plat, dev) = synth_device("trellis_k3_pmcgx", true, Compute::Bf16);
    let spec = MoeSpec::default();
    let g = moe_graph(spec, None);
    let plan = lower(&g, 0, &[(Rows, 128)], &dev).unwrap();
    assert_entries(
        "k3_default",
        &plan,
        &["pf_prep2", "pf_fc1_k3", "pf_dn2_k3", "ptr_cast_bf16"],
    );
    let g_now = moe_graph(
        MoeSpec {
            bf16_w: false,
            ..spec
        },
        None,
    );
    let plan_now = lower(&g_now, 0, &[(Rows, 128)], &dev).unwrap();
    assert!(!plan_now.steps.iter().any(|s| s.rule == "map"));
    assert!(
        plan.steps
            .iter()
            .any(|s| s.kernel.name() == "picked_trellis_pf_down" && s.kernel.order() == Order::Any)
    );

    let dev_ex = pf_device(&plat, "trellis_k3_pmcgx", true, Compute::Exact);
    let p_ex = lower(&g, 0, &[(Rows, 128)], &dev_ex).unwrap();
    assert!(
        !p_ex
            .steps
            .iter()
            .any(|s| s.rule.starts_with("picked_trellis_"))
    );
    let g_f32 = moe_graph(
        MoeSpec {
            bf16_io: false,
            softcap: Some(25.0),
            ..spec
        },
        None,
    );
    let mut d_f32 = pf_device(&plat, "trellis_mix_pmcgx", false, Compute::Exact);
    let p_f16 = lower(&g_f32, 0, &[(Rows, 128)], &d_f32).unwrap();
    assert_entries("exact_f16", &p_f16, &["ptr_prep2_f16", "ptr_pre8_pmcgx_k2"]);
    assert!(!p_f16.steps.iter().any(|s| s.kernel.order() == Order::Any));
    d_f32
        .knobs
        .parse("picked_trellis:group_min_rows=512")
        .unwrap();
    let p_ug = lower(&g_f32, 0, &[(Rows, 100)], &d_f32).unwrap();
    assert!(!entries(&p_ug, |_| true).contains(&"ptr_prep2_f16"));

    for (proj, bf16_io) in ["up", "gate", "down"]
        .map(|p| [(p, true), (p, false)])
        .concat()
    {
        let gs = moe_graph(MoeSpec { bf16_io, ..spec }, Some(proj));
        let mut rec = pf_device(&plat, "trellis_k3_pmcgx", bf16_io, Compute::Bf16).recipe();
        rec.scoped.push(layer_scope(Compute::Exact));
        let ps = lower(
            &gs,
            0,
            &[(Rows, 128)],
            &Device::default().on(plat.clone()).with(&rec),
        )
        .unwrap();
        let fused = entries(&ps, |_| true)
            .iter()
            .any(|e| e.starts_with("ptr_prep2") || e.starts_with("pf_prep2"));
        assert!(!fused, "{proj} Exact, bf16 io {bf16_io}");
    }

    let g_ax0 = moe_graph(
        MoeSpec {
            mix_axis: Some(0),
            ..spec
        },
        None,
    );
    assert!(
        !lower(&g_ax0, 0, &[(Rows, 128)], &dev)
            .unwrap()
            .steps
            .iter()
            .any(|s| s.rule == "picked_trellis_moe_prefill")
    );
    assert!(
        !lower(&g, 0, &[(Rows, 1)], &dev)
            .unwrap()
            .steps
            .iter()
            .any(|s| s.rule == "picked_trellis_moe_prefill")
    );

    for (fname, prep, fc1, dn) in [
        ("trellis_k4_pmcgx", "pf_prep2", "pf_fc1_k4", "pf_dn2_k4"),
        (
            "trellis_mix_pmcgx",
            "pf_prep2",
            "pf_fc1_pmcgx",
            "pf_dn2_pmcgx",
        ),
        (
            "trellis_k3_mul1",
            "pf_prep2",
            "pf_fc1_k3_mul1",
            "pf_dn2_k3_mul1",
        ),
        (
            "trellis_k2p5_pmcgx",
            "pf_prep2_f16",
            "pf_fc1_k2",
            "pf_dn2_k2",
        ),
        (
            "trellis_k3_pmul1x_f16",
            "pf_prep2_f16",
            "pf_fc1_k2",
            "pf_dn2_k2",
        ),
    ] {
        let mut d = pf_device(&plat, fname, true, Compute::Bf16);
        if fc1 == "pf_fc1_k2" {
            let plan = lower(&g, 0, &[(Rows, 128)], &d).unwrap();
            assert!(!entries(&plan, |_| true).contains(&fc1), "{fname}");
            d.knobs.parse("picked_trellis_moe_prefill:f16=1").unwrap();
        }
        assert_entries(
            fname,
            &lower(&g, 0, &[(Rows, 128)], &d).unwrap(),
            &[prep, fc1, dn],
        );
    }
    let mut plat86 = plat.clone();
    plat86.arch = "sm_86".into();
    if let Some(row) = plat86.row.as_mut() {
        row.mxfp8_tile = None;
    }
    for (fname, fc1, dn) in [
        (
            "trellis_k2_mul1",
            "pf_fc1_k2_mul1_f16",
            "pf_dn2_k2_mul1_f16",
        ),
        (
            "trellis_k3_mul1",
            "pf_fc1_k3_mul1_f16",
            "pf_dn2_k3_mul1_f16",
        ),
        (
            "trellis_k4_mul1",
            "pf_fc1_k4_mul1_f16",
            "pf_dn2_k4_mul1_f16",
        ),
        ("trellis_k3_pmcgx", "pf_fc1_k3_f16", "pf_dn2_k3_f16"),
    ] {
        let d86 = pf_device(&plat86, fname, true, Compute::Bf16);
        let p86 = lower(&g, 0, &[(Rows, 128)], &d86).unwrap();
        assert_entries(fname, &p86, &["pf_prep2_f16", fc1, dn, "ptr_cast_bf16"]);
        let d120 = pf_device(&plat, fname, true, Compute::Bf16);
        let p120 = lower(&g, 0, &[(Rows, 128)], &d120).unwrap();
        assert_ne!(entries(&p86, |_| true), entries(&p120, |_| true));
    }
}

#[test]
fn pf_knobs_route() {
    let (_, mut dev) = synth_device("trellis_k3_pmcgx", true, Compute::Bf16);
    let g = moe_graph(MoeSpec::default(), None);
    for ks in [
        "dual_ob=0",
        "prep_min_blocks=4",
        "fc1_min_blocks=1",
        "down_min_blocks=1",
    ] {
        dev.knobs
            .parse(&format!("picked_trellis_moe_prefill:{ks}"))
            .unwrap();
    }
    let plan = lower(&g, 0, &[(Rows, 128)], &dev).unwrap();
    assert_entries("knobs_dn1", &plan, &["pf_dn1_k3"]);
    let has_def = |want_entry: &str, needle: &str| {
        plan.steps.iter().any(|s| match s.kernel.source() {
            Source::Fixed { entry, text, .. } if entry == want_entry => {
                text.0.iter().any(|t| t.contains(needle))
            }
            _ => false,
        })
    };
    assert!(has_def("pf_prep2", "#define PF_PREP_BLK 4"));
    assert!(has_def("pf_fc1_k3", "#define PF_FC1_BLK 1"));
    assert!(has_def("pf_dn1_k3", "#define PF_DOWN_BLK 1"));
}

// Skewed routing: expert 0 exceeds 64 rows, expert 4 empty.
fn skewed(rows: usize) -> (Vec<u32>, Vec<f32>) {
    let picks = (0..rows)
        .flat_map(|r| [0u32, (1 + (r % 3)) as u32, if r % 11 == 0 { 5 } else { 2 }])
        .collect();
    let wts = (0..rows * 3).map(|i| 0.2 + 0.1 * (i % 5) as f32).collect();
    (picks, wts)
}

#[test]
fn pf_cuda_parity() {
    let Some(ctx) = live_gpu() else {
        return;
    };
    let rows = 73usize;
    let spec = MoeSpec {
        experts: 6,
        top_k: 3,
        out_dim: 384,
        ..MoeSpec::default()
    };
    let (picks, wts) = skewed(rows);
    for (idx, fname) in [
        "trellis_k3_pmcgx",
        "trellis_k4_pmcgx",
        "trellis_mix_pmcgx",
        "trellis_k3_mul1",
        "trellis_k2p5_pmcgx",
        "trellis_k3_pmul1x_f16",
    ]
    .into_iter()
    .enumerate()
    {
        let (got, want) = run_case(
            &ctx,
            PfCase {
                spec,
                fname,
                rows,
                knobs: &[],
                picks: picks.clone(),
                wts: wts.clone(),
                x_in: None,
                seed: 0xA11C_0001 + idx as u64,
            },
        );
        assert_parity(fname, &got, &want, 0.998);
    }

    let cap_spec = MoeSpec {
        softcap: Some(8.0),
        bf16_io: false,
        bf16_w: false,
        ..spec
    };
    let (got_d, want_d) = run_case(
        &ctx,
        PfCase {
            spec: cap_spec,
            fname: "trellis_k3_pmcgx",
            rows,
            knobs: &[],
            picks: picks.clone(),
            wts: wts.clone(),
            x_in: None,
            seed: 0xCA95_0002,
        },
    );
    assert_parity("softcap_dual", &got_d, &want_d, 0.998);
    let (got_s, _) = run_case(
        &ctx,
        PfCase {
            spec: cap_spec,
            fname: "trellis_k3_pmcgx",
            rows,
            knobs: &["dual_ob=0"],
            picks: picks.clone(),
            wts: wts.clone(),
            x_in: None,
            seed: 0xCA95_0002,
        },
    );
    assert_parity("dual_vs_single", &got_d, &got_s, 0.99999);

    let clamp_spec = MoeSpec {
        clamp: Some(7.0),
        ..spec
    };
    let dev_k4 = pf_device(&ctx.1, "trellis_k4_pmcgx", true, Compute::Bf16);
    assert!(
        lower(&moe_graph(clamp_spec, None), 0, &[(Rows, 128)], &dev_k4)
            .unwrap()
            .steps
            .iter()
            .any(|s| s.rule == "picked_trellis_moe_prefill")
    );
    let (got_cl, want_cl) = run_case(
        &ctx,
        PfCase {
            spec: clamp_spec,
            fname: "trellis_k4_pmcgx",
            rows,
            knobs: &[],
            picks,
            wts,
            x_in: None,
            seed: 0xC1A0_0003,
        },
    );
    assert_parity("clamp_k4_dual", &got_cl, &want_cl, 0.998);
}

#[test]
fn pf_cuda_exact_chain() {
    let Some(ctx) = live_gpu().filter(|c| c.1.row.as_ref().is_some_and(|r| r.mxfp8_tile.is_some()))
    else {
        return;
    };
    let rows = 73usize;
    let (picks, wts) = skewed(rows);
    for (fname, softcap) in [("trellis_mix_pmcgx", Some(25.0)), ("trellis_k3_mul1", None)] {
        let spec = MoeSpec {
            experts: 6,
            top_k: 3,
            out_dim: 384,
            softcap,
            bf16_io: false,
            bf16_w: false,
            ..MoeSpec::default()
        };
        let lowered = |dev: Device, rule: &str| {
            let case = PfCase {
                spec,
                fname,
                rows,
                knobs: &[],
                picks: picks.clone(),
                wts: wts.clone(),
                x_in: None,
                seed: 0xE7AC_0001,
            };
            run_on(&ctx, case, dev, rule)
        };
        let dev = pf_device(&ctx.1, fname, false, Compute::Exact);
        let chain_dev = dev.clone().without("picked_trellis_prep2_f16");
        let chain = lower(
            &moe_graph(spec, None),
            0,
            &[(Rows, rows as u64)],
            &chain_dev,
        )
        .unwrap();
        let grouped = entries(&chain, |r| r == "picked_trellis");
        assert_eq!(
            grouped.iter().filter(|e| e.starts_with("ptr_pf")).count(),
            3,
            "{grouped:?}"
        );
        let (fused, want) = lowered(dev, "picked_trellis_prefill");
        let (chain, _) = lowered(chain_dev, "picked_trellis");
        assert_parity(fname, &fused, &want, 0.998);
        let diff = fused
            .iter()
            .zip(&chain)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(diff, 0, "{fname}: {diff} of {} values differ", chain.len());
    }
}

#[test]
fn pf_cuda_edges() {
    let Some(ctx) = live_gpu() else {
        return;
    };
    let spec = MoeSpec {
        experts: 4,
        top_k: 2,
        hidden: 128,
        ffn: 128,
        out_dim: 384,
        signs_in: false,
        signs_out: false,
        bf16_w: false,
        ..MoeSpec::default()
    };
    let rows = 68usize;
    let (got_off, want_off) = run_case(
        &ctx,
        PfCase {
            spec,
            fname: "trellis_k3_pmcgx",
            rows,
            knobs: &[],
            picks: vec![99u32; rows * 2],
            wts: vec![0.5f32; rows * 2],
            x_in: None,
            seed: 0x0FF0_0001,
        },
    );
    assert_parity("all_off_rank", &got_off, &want_off, 1.0);

    let picks_mix: Vec<u32> = (0..rows)
        .flat_map(|r| {
            if r % 3 == 0 {
                [99u32, 99u32]
            } else {
                [0u32, 99u32]
            }
        })
        .collect();
    let x_sz = Tensor::f32(
        vec![rows, spec.hidden],
        (0..rows * spec.hidden)
            .map(|i| {
                if i % 7 == 0 {
                    -0.0f32
                } else {
                    0.25 * ((i % 5) as f32 - 2.0)
                }
            })
            .collect(),
    );
    let (got_m, want_m) = run_case(
        &ctx,
        PfCase {
            spec,
            fname: "trellis_k3_pmcgx",
            rows,
            knobs: &[],
            picks: picks_mix,
            wts: vec![0.5f32; rows * 2],
            x_in: Some(x_sz),
            seed: 0x0FF0_0002,
        },
    );
    assert_parity("mixed_off_rank_neg_zero", &got_m, &want_m, 0.998);
}

#[test]
fn pf_cuda_odd_tails() {
    let Some(ctx) = live_gpu() else {
        return;
    };
    // Odd MX8 tails: nr = 1, 17, 33, 49.
    let odd_spec = MoeSpec {
        experts: 4,
        top_k: 2,
        hidden: 128,
        ffn: 128,
        ..MoeSpec::default()
    };
    let odd_rows = 50usize;
    let odd_picks: Vec<u32> = (0..odd_rows)
        .flat_map(|r| {
            [
                if r < 49 { 3u32 } else { 0u32 },
                if r < 17 { 1u32 } else { 2u32 },
            ]
        })
        .collect();
    let odd_wts: Vec<f32> = (0..odd_rows * 2)
        .map(|i| 0.25 + 0.1 * (i % 4) as f32)
        .collect();
    for (idx, (tag, fname, knobs)) in [
        ("odd_mx8_k3_dual", "trellis_k3_pmcgx", &[][..]),
        ("odd_mx8_k3_single", "trellis_k3_pmcgx", &["dual_ob=0"][..]),
        ("odd_mx8_mix_dual", "trellis_mix_pmcgx", &[][..]),
    ]
    .into_iter()
    .enumerate()
    {
        let (got, want) = run_case(
            &ctx,
            PfCase {
                spec: odd_spec,
                fname,
                rows: odd_rows,
                knobs,
                picks: odd_picks.clone(),
                wts: odd_wts.clone(),
                x_in: None,
                seed: 0x0DD7_0001 + idx as u64,
            },
        );
        assert_parity(tag, &got, &want, 0.998);
    }
}
