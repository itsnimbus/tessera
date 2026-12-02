//! Verifies Metal shared-KV split-K multi-row decode attention (`sunk_dec_metal`).

use tessera_attention as _;
use tessera_kernels as _;
use tessera_metal_attention as _;

use tessera_graph::DimName::{self, Context, HeadDim, Heads, KvHeads, Rows, Segments, Seqs};
use tessera_graph::{DType, Dim, Graph, PathSeg, TensorType};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Device, Knobs, Limits, Pins, Plan, Platform, lower};
use tessera_run::{Run, open};
use tessera_run_device::testing::{host, runs};
use tessera_testkit::{Noise, cosine_f32};
use tessera_trace::{EntryKind, Mask, Model, Port, Role};

const KERNEL: &str = "sunk_dec_metal";
const REDUCE: &str = "sunk_dec_metal_reduce";

#[derive(Clone, Copy, Debug)]
struct Case {
    mask: Mask,
    heads: usize,
    kv_heads: usize,
    sinks: usize,
    win: usize,
    peel: bool,
}

fn case(mask: Mask, heads: usize, kv_heads: usize, sinks: usize, win: usize, peel: bool) -> Case {
    Case {
        mask,
        heads,
        kv_heads,
        sinks,
        win,
        peel,
    }
}

fn apple_m4_pro() -> Platform {
    let mut limits = Limits::assumed();
    limits.msl_bfloat = true;
    Platform {
        backend: "metal".into(),
        arch: "apple9".into(),
        name: "Apple M4 Pro".into(),
        units: 20,
        bandwidth: 273e9,
        ..Platform::assumed(limits)
    }
}

fn plan_names(plan: &Plan) -> Vec<&'static str> {
    plan.steps.iter().map(|s| s.kernel.name()).collect()
}

fn rand_f32(shape: Vec<usize>, draws: &mut Noise) -> Tensor {
    let count: usize = shape.iter().product();
    Tensor::f32(shape, (0..count).map(|_| draws.draw()).collect())
}

fn step_dims(segs: &[(u32, u32, u32)], ctx: u64) -> [(DimName, u64); 3] {
    let total_rows: u32 = segs.iter().map(|s| s.2).sum();
    [
        (Context, ctx),
        (Rows, total_rows as u64),
        (Segments, segs.len() as u64),
    ]
}

fn trace_decode(c: Case, max_ctx: u64) -> Graph {
    trace_decode_seqs(c, max_ctx, 2)
}

fn trace_decode_seqs(c: Case, max_ctx: u64, seqs: u64) -> Graph {
    let rw = DimName::named("RelWin");
    let rd = DimName::named("RelDim");
    let model = Model::new(vec![
        Dim::bounded(Context, max_ctx),
        Dim::bounded(Rows, 128),
        Dim::bounded(Segments, 4),
        Dim::fixed(Seqs, seqs),
        Dim::fixed(Heads, c.heads as u64),
        Dim::fixed(KvHeads, c.kv_heads as u64),
        Dim::fixed(HeadDim, 128),
        Dim::fixed(rw, c.win.max(1) as u64),
        Dim::fixed(rd, 16),
    ]);
    let tok = |ty| Port {
        role: Role::Tokens,
        ty,
    };
    let u32_row = TensorType::new([Rows], DType::U32);
    let sink_ty = if c.sinks == 2 {
        TensorType::new([Rows, Heads], DType::F32)
    } else {
        TensorType::new([Heads], DType::F32)
    };
    let rel_ty = if c.peel {
        TensorType::new([Rows, Heads, rd], DType::F32)
    } else {
        TensorType::new([Rows, Heads, rw], DType::F32)
    };
    let [q, k, v, slots, pos, sinks, rel_in] = model.entry(
        EntryKind::Step,
        [
            tok(TensorType::new([Rows, Heads, HeadDim], DType::F32)),
            tok(TensorType::new([Rows, KvHeads, HeadDim], DType::F32)),
            tok(TensorType::new([Rows, KvHeads, HeadDim], DType::F32)),
            Port {
                role: Role::Slots,
                ty: u32_row.clone(),
            },
            Port {
                role: Role::Positions,
                ty: u32_row,
            },
            tok(sink_ty),
            tok(rel_ty),
        ],
    );
    let rel_bias = if c.peel {
        let w = model.weight(
            &[PathSeg::Field("rel_proj".into())],
            TensorType::new([rw, rd], DType::F32),
        );
        Some(rel_in.matmul_rows(&w))
    } else if c.win > 0 {
        Some(rel_in)
    } else {
        None
    };
    let cache_ty = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
    let k_cache = model.kept(cache_ty.clone());
    let v_cache = model.kept(cache_ty);
    let idx = [&slots, &pos];
    let k_all = k.append(&k_cache, idx);
    let v_all = v.append(&v_cache, idx);
    let out = model.attend_rows_biased(
        c.mask,
        0.088_388_35,
        [&q, &k_all, &v_all],
        idx,
        None,
        [(c.sinks > 0).then_some(&sinks), rel_bias.as_ref()],
    );
    model.finish([(Role::Logits, &out)])
}

fn make_inputs_pos(
    c: Case,
    slot_ids: Vec<u32>,
    pos_ids: Vec<u32>,
    draws: &mut Noise,
) -> Vec<Tensor> {
    let n = slot_ids.len();
    let sink_shape = if c.sinks == 2 {
        vec![n, c.heads]
    } else {
        vec![c.heads]
    };
    let mut sink_vals: Vec<f32> = (0..sink_shape.iter().product())
        .map(|_| draws.draw())
        .collect();
    if let Some(last) = sink_vals.last_mut() {
        *last = f32::NEG_INFINITY;
    }
    let rel_shape = if c.peel {
        vec![n, c.heads, 16]
    } else {
        vec![n, c.heads, c.win.max(1)]
    };
    vec![
        rand_f32(vec![n, c.heads, 128], draws),
        rand_f32(vec![n, c.kv_heads, 128], draws),
        rand_f32(vec![n, c.kv_heads, 128], draws),
        Tensor::u32(vec![n], slot_ids),
        Tensor::u32(vec![n], pos_ids),
        Tensor::f32(sink_shape, sink_vals),
        rand_f32(rel_shape, draws),
    ]
}

fn make_inputs(c: Case, segs: &[(u32, u32, u32)], draws: &mut Noise) -> Vec<Tensor> {
    let mut slot_ids = Vec::new();
    let mut pos_ids = Vec::new();
    for &(slot, start, len) in segs {
        slot_ids.extend(std::iter::repeat_n(slot, len as usize));
        pos_ids.extend(start..start + len);
    }
    make_inputs_pos(c, slot_ids, pos_ids, draws)
}

fn flat_inputs(c: Case, start: u32, n: usize, val: f32, sink: f32, bias: f32) -> Vec<Tensor> {
    let sink_shape = if c.sinks == 2 {
        vec![n, c.heads]
    } else {
        vec![c.heads]
    };
    let rel_shape = if c.peel {
        vec![n, c.heads, 16]
    } else {
        vec![n, c.heads, c.win.max(1)]
    };
    vec![
        Tensor::f32(vec![n, c.heads, 128], vec![0.0; n * c.heads * 128]),
        Tensor::f32(vec![n, c.kv_heads, 128], vec![0.0; n * c.kv_heads * 128]),
        Tensor::f32(vec![n, c.kv_heads, 128], vec![val; n * c.kv_heads * 128]),
        Tensor::u32(vec![n], vec![0; n]),
        Tensor::u32(vec![n], (start..start + n as u32).collect()),
        Tensor::f32(sink_shape.clone(), vec![sink; sink_shape.iter().product()]),
        Tensor::f32(rel_shape.clone(), vec![bias; rel_shape.iter().product()]),
    ]
}

#[test]
fn sunk_dec_metal_selection() {
    let cases = [
        case(Mask::Causal, 24, 8, 2, 64, true),
        case(Mask::Back(255), 24, 8, 2, 64, true),
        case(Mask::Back(255), 32, 8, 0, 0, false),
    ];
    let apple = Device::guess(&host())
        .on(apple_m4_pro())
        .pinned(Pins::all(BF16_FORM));
    let apple_kv_bf16 = Device::guess(&host())
        .on(apple_m4_pro())
        .pinned(Pins::all(BF16_FORM).kept(BF16_FORM));
    for c in cases {
        let g = trace_decode(c, 512);
        for rows in [1u32, 4, 8, 16, 32] {
            for dev in [&apple, &apple_kv_bf16] {
                let plan = lower(&g, 0, &step_dims(&[(0, 320, rows)], 512), dev).unwrap();
                let names = plan_names(&plan);
                assert!(names.contains(&KERNEL), "{c:?} m={rows}: {names:?}");
                assert!(names.contains(&REDUCE), "{c:?} m={rows}: {names:?}");
                assert!(
                    !names.contains(&"listed_split"),
                    "{c:?} m={rows}: {names:?}"
                );
                let dec = plan
                    .steps
                    .iter()
                    .find(|s| s.kernel.name() == KERNEL)
                    .unwrap();
                let expect_entry = if rows == 1 || rows == 4 || rows == 16 {
                    "sunk_dec_metal_q16"
                } else {
                    "sunk_dec_metal_q32"
                };
                assert_eq!(dec.kernel.source().entry(), expect_entry, "{c:?} m={rows}");
                if c.peel {
                    assert!(
                        !names
                            .iter()
                            .any(|n| n.contains("tiled") || n.contains("lanes")),
                        "rel_proj not absorbed for {c:?} m={rows}: {names:?}"
                    );
                }
            }
        }
        if c.peel {
            assert!(lower(&g, 0, &step_dims(&[(0, 32, 4)], 128), &apple).is_err());
        } else {
            let short = lower(&g, 0, &step_dims(&[(0, 32, 4)], 128), &apple).unwrap();
            assert!(!plan_names(&short).contains(&KERNEL), "{c:?} short");
        }
        let wide = lower(&g, 0, &step_dims(&[(0, 0, 33)], 512), &apple).unwrap();
        assert!(!plan_names(&wide).contains(&KERNEL), "{c:?} wide");
    }
    // Single-sequence cache keeps bq=32 at m=16 (no multi-seq split needed).
    let single_seq = trace_decode_seqs(case(Mask::Causal, 24, 8, 2, 64, true), 512, 1);
    let plan = lower(&single_seq, 0, &step_dims(&[(0, 320, 16)], 512), &apple).unwrap();
    let dec = plan
        .steps
        .iter()
        .find(|s| s.kernel.name() == KERNEL)
        .unwrap();
    assert_eq!(dec.kernel.source().entry(), "sunk_dec_metal_q32");
    // High base_groups >= 40 selects splits == 1 (no reduce kernel).
    let no_split = trace_decode(case(Mask::Causal, 40, 40, 2, 64, true), 512);
    let plan = lower(&no_split, 0, &step_dims(&[(0, 320, 4)], 512), &apple).unwrap();
    let names = plan_names(&plan);
    assert!(names.contains(&KERNEL), "splits=1: {names:?}");
    assert!(!names.contains(&REDUCE), "splits=1 reduce: {names:?}");
}

#[test]
fn sunk_dec_metal_parity() {
    let Some(settings) = runs().into_iter().find(|s| s.gpu().is_some()) else {
        return;
    };
    let plat = Device::guess(&settings).platform;
    if plat.backend != "metal" || !plat.limits.msl_bfloat {
        return;
    }
    let cases = [
        case(Mask::Causal, 12, 4, 2, 48, true),
        case(Mask::Back(127), 12, 4, 1, 32, true),
        case(Mask::Back(127), 16, 4, 0, 24, false),
        // High kv_heads triggers splits == 1 direct epilogue.
        case(Mask::Causal, 40, 40, 2, 48, true),
        case(Mask::Causal, 40, 40, 2, 0, false),
    ];
    let mut draws = Noise(211);
    for c in cases {
        let g = trace_decode(c, 384);
        let forms: &[&dyn tessera_lower::form::Load] = &[F32_FORM, BF16_FORM];
        for &form in forms {
            let weights: Vec<Tensor> = if c.peel {
                let raw_w = rand_f32(vec![c.win, 16], &mut draws);
                let w_data = if form.name() == BF16_FORM.name() {
                    BF16_FORM.roundtrip(raw_w.floats().unwrap())
                } else {
                    raw_w.floats().unwrap().to_vec()
                };
                vec![Tensor::f32(vec![c.win, 16], w_data)]
            } else {
                vec![]
            };
            // Exercise F32/BF16 rel_proj, kept KV, and ring wrap.
            let pins = if c.peel {
                Pins::all(form)
            } else {
                Pins::all(form).kept(form)
            };
            let device = Device::guess(&settings).pinned(pins);
            let (mut store, mut runner): (Store, Option<Box<dyn Run>>) = (Store::default(), None);
            type LaunchSpec = (&'static [(u32, u32, u32)], u64, bool);
            let prefill: &[LaunchSpec] = &[
                (&[(0, 0, 64), (1, 0, 32)], 96, false),
                (&[(0, 64, 64)], 160, false),
                (&[(0, 128, 64)], 256, false),
                (&[(0, 192, 64)], 256, false),
                // Wraps past ring kept=192 for Mask::Back(127).
                (&[(0, 256, 1)], 257, true),
                (&[(0, 257, 4)], 261, true),
                (&[(0, 261, 8)], 269, true),
                (&[(0, 269, 3), (1, 32, 2)], 272, true),
                (&[(0, 272, 6), (1, 34, 10)], 288, true),
                (&[(0, 278, 16), (1, 44, 16)], 304, true),
            ];
            for &(segs, ctx, expect_dec) in prefill {
                let inputs = make_inputs(c, segs, &mut draws);
                let want = run_kept(&g, &weights, &mut store, 0, &inputs).unwrap();
                let plan = lower(&g, 0, &step_dims(segs, ctx), &device).unwrap();
                if expect_dec {
                    let names = plan_names(&plan);
                    assert!(names.contains(&KERNEL), "{c:?} {segs:?}: {names:?}");
                    if c.kv_heads >= 40 {
                        assert!(!names.contains(&REDUCE), "{c:?} splits=1: {names:?}");
                    }
                }
                if let Some(active) = runner.as_mut() {
                    active.replan(&plan).unwrap();
                } else {
                    let mut created = open(plan, &settings).unwrap();
                    if let Some(w0) = weights.first() {
                        created.load(0, w0.view()).unwrap();
                    }
                    runner = Some(created);
                }
                let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
                let got = runner.as_mut().unwrap().run(&views).unwrap().remove(0);
                let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
                assert!(
                    cos > 0.999,
                    "{c:?} {} on {segs:?} ctx={ctx}: cos {cos}",
                    form.name()
                );
            }
            // Non-contiguous same-slot positions (span >= 16) exercise un-staged `sd_rel_dot`.
            if c.peel && matches!(c.mask, Mask::Causal) {
                let inputs = make_inputs_pos(c, vec![0, 0], vec![240, 270], &mut draws);
                let want = run_kept(&g, &weights, &mut store, 0, &inputs).unwrap();
                let plan =
                    lower(&g, 0, &[(Context, 272), (Rows, 2), (Segments, 1)], &device).unwrap();
                assert!(plan_names(&plan).contains(&KERNEL));
                let active = runner.as_mut().unwrap();
                active.replan(&plan).unwrap();
                let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
                let got = active.run(&views).unwrap().remove(0);
                let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
                assert!(
                    cos > 0.999,
                    "{c:?} {} non-contig rel_dot: cos {cos}",
                    form.name()
                );
            }
        }
    }
}

#[test]
fn sunk_dec_metal_edges() {
    let Some(settings) = runs().into_iter().find(|s| s.gpu().is_some()) else {
        return;
    };
    let plat = Device::guess(&settings).platform;
    if plat.backend != "metal" || !plat.limits.msl_bfloat {
        return;
    }
    let (ni, pi, na) = (f32::NEG_INFINITY, f32::INFINITY, f32::NAN);

    let run_edge_step = |c: Case,
                         pf_inputs: &[Tensor],
                         dec_inputs: &[Tensor],
                         expect_reduce: bool|
     -> (Vec<f32>, Vec<f32>) {
        let g = trace_decode(c, 384);
        let device = Device::guess(&settings);
        let pf_plan = lower(
            &g,
            0,
            &[(Context, 260), (Rows, 128), (Segments, 1)],
            &device,
        )
        .unwrap();
        let dec_plan = lower(&g, 0, &[(Context, 260), (Rows, 4), (Segments, 1)], &device).unwrap();
        let names = plan_names(&dec_plan);
        assert!(names.contains(&KERNEL), "edge {c:?}: {names:?}");
        assert_eq!(
            names.contains(&REDUCE),
            expect_reduce,
            "edge reduce {c:?}: {names:?}"
        );

        let mut runner = open(pf_plan, &settings).unwrap();
        let pf_views: Vec<_> = pf_inputs.iter().map(Tensor::view).collect();
        let _ = runner.run(&pf_views).unwrap();
        let mut pf2 = pf_inputs.to_vec();
        pf2[4] = Tensor::u32(vec![128], (128u32..256).collect());
        let pf2_views: Vec<_> = pf2.iter().map(Tensor::view).collect();
        let _ = runner.run(&pf2_views).unwrap();

        let mut ref_store = Store::default();
        let _ = run_kept(&g, &[], &mut ref_store, 0, pf_inputs).unwrap();
        let _ = run_kept(&g, &[], &mut ref_store, 0, &pf2).unwrap();
        let want_full = run_kept(&g, &[], &mut ref_store, 0, dec_inputs).unwrap();

        runner.replan(&dec_plan).unwrap();
        let dec_views: Vec<_> = dec_inputs.iter().map(Tensor::view).collect();
        let got = runner.run(&dec_views).unwrap().remove(0);
        (
            got.floats().unwrap().to_vec(),
            want_full[0].floats().unwrap().to_vec(),
        )
    };

    for (heads, kv_heads, expect_reduce) in [(8usize, 2usize, true), (40, 40, false)] {
        // Masked non-finite V must not poison earlier rows.
        let c = case(Mask::Causal, heads, kv_heads, 1, 0, false);
        let pf = flat_inputs(c, 0, 128, 1.0, -30.0, 0.0);
        let mut dec = flat_inputs(c, 256, 4, 1.0, -30.0, 0.0);
        let mut v = vec![1.0f32; 4 * kv_heads * 128];
        for kvh in 0..kv_heads {
            let base = (2 * kv_heads + kvh) * 128;
            v[base] = pi;
            v[base + 1] = ni;
            v[base + 2] = na;
        }
        dec[2] = Tensor::f32(vec![4, kv_heads, 128], v);
        let (got, _) = run_edge_step(c, &pf, &dec, expect_reduce);
        for row in 0..4 {
            for h in 0..heads {
                let off = (row * heads + h) * 128;
                if row < 2 {
                    assert!(
                        got[off..off + 128].iter().all(|x| (x - 1.0).abs() < 2e-2),
                        "odd_values_masked leaked into row={row} h={h} kv={kv_heads}: {:?}",
                        &got[off..off + 4]
                    );
                } else {
                    assert!(got[off].is_infinite() && got[off].is_sign_positive());
                    assert!(got[off + 1].is_infinite() && got[off + 1].is_sign_negative());
                    assert!(got[off + 2].is_nan());
                    assert!(
                        got[off + 3..off + 128]
                            .iter()
                            .all(|x| (x - 1.0).abs() < 2e-2)
                    );
                }
            }
        }

        // Large finite V with strong and weak sinks.
        for (sink, val) in [
            (90.0f32, 1e37f32),
            (90.0, f32::MAX),
            (-30.0, f32::MAX),
            (0.5, f32::MAX),
        ] {
            let pf = flat_inputs(c, 0, 128, val, sink, 0.0);
            let dec = flat_inputs(c, 256, 4, val, sink, 0.0);
            let (got, want) = run_edge_step(c, &pf, &dec, expect_reduce);
            assert!(
                got.iter().all(|x| x.is_finite()),
                "sink={sink} val={val} kv={kv_heads} overflowed: {}",
                got[0]
            );
            if sink >= 60.0 {
                // Strong sink scales large V smoothly without flushing to zero.
                assert!(
                    got[0] > 0.0 && (got[0] / want[0] - 1.0).abs() < 0.05,
                    "strong sink={sink} val={val} kv={kv_heads}: got={} want={}",
                    got[0],
                    want[0]
                );
            }
        }

        // 3. Opposing f32::MAX values cancel cleanly across splits (`split_cancels_large`).
        let mut pf = flat_inputs(c, 0, 128, 0.0, -30.0, 0.0);
        let mut v_pf = vec![0.0f32; 128 * kv_heads * 128];
        for t in 0..128 {
            let sgn = if (t / 8) % 2 == 0 {
                f32::MAX
            } else {
                -f32::MAX
            };
            v_pf[t * kv_heads * 128..(t + 1) * kv_heads * 128].fill(sgn);
        }
        pf[2] = Tensor::f32(vec![128, kv_heads, 128], v_pf);
        let mut dec = flat_inputs(c, 256, 4, 0.0, -30.0, 0.0);
        let mut v_dec = vec![0.0f32; 4 * kv_heads * 128];
        for t in 0..4 {
            let sgn = if t % 2 == 0 { f32::MAX } else { -f32::MAX };
            v_dec[t * kv_heads * 128..(t + 1) * kv_heads * 128].fill(sgn);
        }
        dec[2] = Tensor::f32(vec![4, kv_heads, 128], v_dec);
        let (got, _) = run_edge_step(c, &pf, &dec, expect_reduce);
        // Even rows have balanced +/- values near zero.
        let r1 = heads * 128;
        assert!(
            got[r1].is_finite() && got[r1].abs() < 1e33,
            "split_cancels_large kv={kv_heads}: got={}",
            got[r1]
        );
    }

    // Barred keys, barred NaN values, and sink endpoints.
    for (heads, kv_heads, expect_reduce) in [(8usize, 2usize, true), (40, 40, false)] {
        let cb = case(Mask::Causal, heads, kv_heads, 1, 264, false);
        let mut pf = flat_inputs(cb, 0, 128, 1.0, ni, 0.0);
        // Set V[pos=0, ch=0] = NaN in the first split!
        let mut v_pf = vec![1.0f32; 128 * kv_heads * 128];
        for kvh in 0..kv_heads {
            v_pf[kvh * 128] = na;
        }
        pf[2] = Tensor::f32(vec![128, kv_heads, 128], v_pf);
        let mut dec = flat_inputs(cb, 256, 4, 1.0, ni, 0.0);
        // Heads test +Inf/NaN sinks and barred key propagation.
        let mut sinks = vec![ni; heads];
        sinks[0] = pi;
        sinks[2] = 0.0;
        sinks[4] = na;
        dec[5] = Tensor::f32(vec![heads], sinks);
        let mut bias = vec![0.0f32; 4 * heads * 264];
        for r in 0..4 {
            let pos = 256 + r;
            for h in [1usize, 2] {
                bias[(r * heads + h) * 264..(r * heads + h + 1) * 264].fill(ni);
            }
            // Bar key 0 (distance = pos) on head 3.
            bias[(r * heads + 3) * 264 + pos] = ni;
        }
        dec[6] = Tensor::f32(vec![4, heads, 264], bias);
        // Keep NaN only at pos 0 in split 0.
        let g = trace_decode(cb, 384);
        let device = Device::guess(&settings);
        let pf_plan = lower(
            &g,
            0,
            &[(Context, 260), (Rows, 128), (Segments, 1)],
            &device,
        )
        .unwrap();
        let dec_plan = lower(&g, 0, &[(Context, 260), (Rows, 4), (Segments, 1)], &device).unwrap();
        assert_eq!(plan_names(&dec_plan).contains(&REDUCE), expect_reduce);
        let mut runner = open(pf_plan, &settings).unwrap();
        let pf1_v: Vec<_> = pf.iter().map(Tensor::view).collect();
        let _ = runner.run(&pf1_v).unwrap();
        let pf2 = flat_inputs(cb, 128, 128, 1.0, ni, 0.0);
        let pf2_v: Vec<_> = pf2.iter().map(Tensor::view).collect();
        let _ = runner.run(&pf2_v).unwrap();
        runner.replan(&dec_plan).unwrap();
        let dec_v: Vec<_> = dec.iter().map(Tensor::view).collect();
        let got = runner.run(&dec_v).unwrap().remove(0);
        let got = got.floats().unwrap();
        // Check row 0 across heads 0..5.
        assert!(got[0].is_nan(), "h0 +Inf sink kv={kv_heads}");
        assert!(got[128].is_nan(), "h1 all-barred sinkless kv={kv_heads}");
        assert!(
            got[2 * 128].is_nan(),
            "h2 all-barred finite sink V=NaN kv={kv_heads}"
        );
        assert!(
            got[2 * 128 + 1..3 * 128].iter().all(|x| *x == 0.0),
            "h2 all-barred finite sink finite V kv={kv_heads}: {}",
            got[2 * 128 + 1]
        );
        assert!(got[3 * 128].is_nan(), "h3 barred_value_shows kv={kv_heads}");
        assert!(
            got[3 * 128 + 1..4 * 128]
                .iter()
                .all(|x| (x - 1.0).abs() < 2e-2),
            "h3 barred_key_drops kv={kv_heads}: {}",
            got[3 * 128 + 1]
        );
        assert!(got[4 * 128].is_nan(), "h4 NaN sink kv={kv_heads}");
    }
}

fn decode_spec(plan: &Plan) -> (usize, String) {
    let step = plan
        .steps
        .iter()
        .find(|s| s.kernel.name() == KERNEL)
        .expect("missing sunk_dec_metal step");
    (
        step.kernel.sizes()[2],
        step.kernel.source().entry().to_string(),
    )
}

#[test]
fn knobs_override_schedule() {
    let c = case(Mask::Causal, 24, 8, 2, 64, true);
    let g = trace_decode(c, 512);
    let base_dev = Device::guess(&host())
        .on(apple_m4_pro())
        .pinned(Pins::all(BF16_FORM).kept(BF16_FORM));

    // splits=1 disables split-K and bq32=1 selects q32 on m=1.
    let mut k1 = Knobs::default();
    k1.parse("sunk_dec_metal:splits=1").unwrap();
    k1.parse("sunk_dec_metal:bq32=1").unwrap();
    let mut d1 = base_dev.clone();
    d1.knobs = k1;
    let p1 = lower(&g, 0, &step_dims(&[(0, 320, 1)], 512), &d1).unwrap();
    let n1 = plan_names(&p1);
    assert!(n1.contains(&KERNEL));
    assert!(!n1.contains(&REDUCE), "splits=1 must omit reduce: {n1:?}");
    assert_eq!(decode_spec(&p1), (1, "sunk_dec_metal_q32".into()));

    // splits=12 overrides auto cap and keeps reduce.
    let mut k12 = Knobs::default();
    k12.parse("sunk_dec_metal:splits=12").unwrap();
    let mut d12 = base_dev.clone();
    d12.knobs = k12;
    let p12 = lower(&g, 0, &step_dims(&[(0, 512, 1)], 512), &d12).unwrap();
    let n12 = plan_names(&p12);
    assert!(n12.contains(&KERNEL));
    assert!(n12.contains(&REDUCE));
    assert_eq!(decode_spec(&p12).0, 12);

    // target_groups=8 lowers auto splits to 1.
    let mut ktg = Knobs::default();
    ktg.parse("sunk_dec_metal:target_groups=8").unwrap();
    let mut dtg = base_dev.clone();
    dtg.knobs = ktg;
    let ptg = lower(&g, 0, &step_dims(&[(0, 320, 1)], 512), &dtg).unwrap();
    assert!(!plan_names(&ptg).contains(&REDUCE));

    // min_keys=128 allows keys=128 to lower with sunk_dec_metal.
    let mut kmk = Knobs::default();
    kmk.parse("sunk_dec_metal:min_keys=128").unwrap();
    let mut dmk = base_dev;
    dmk.knobs = kmk;
    let pmk = lower(&g, 0, &step_dims(&[(0, 128, 1)], 128), &dmk).unwrap();
    assert!(plan_names(&pmk).contains(&KERNEL));
}

#[test]
fn knobs_scoped_rows_chip() {
    let c = case(Mask::Causal, 24, 8, 2, 64, true);
    let g = trace_decode(c, 512);
    let mut knobs = Knobs::default();
    knobs
        .parse("sunk_dec_metal:splits=12,rows=1,chip=apple9")
        .unwrap();
    knobs
        .parse("sunk_dec_metal:bq32=1,rows=1,chip=apple9")
        .unwrap();

    let run_spec = |arch: &str, rows: u32| {
        let mut p = apple_m4_pro();
        p.arch = arch.into();
        let mut dev = Device::guess(&host())
            .on(p)
            .pinned(Pins::all(BF16_FORM).kept(BF16_FORM));
        dev.knobs = knobs.clone();
        let plan = lower(&g, 0, &step_dims(&[(0, 512, rows)], 512), &dev).unwrap();
        decode_spec(&plan)
    };

    // Matching (rows, chip) applies splits=12 and bq32=1.
    assert_eq!(run_spec("apple9", 1), (12, "sunk_dec_metal_q32".into()));

    // Non-matching chip falls back to defaults.
    assert_eq!(run_spec("apple8", 1), (5, "sunk_dec_metal_q16".into()));

    // Non-matching rows falls back to defaults.
    assert_eq!(run_spec("apple9", 4), (5, "sunk_dec_metal_q16".into()));
}

#[test]
fn knobs_tuned_parity() {
    let Some(settings) = runs().into_iter().find(|s| s.gpu().is_some()) else {
        return;
    };
    let plat = Device::guess(&settings).platform;
    if plat.backend != "metal" || !plat.limits.msl_bfloat {
        return;
    }
    let c = case(Mask::Causal, 12, 4, 2, 48, true);
    let g = trace_decode(c, 448);
    let mut draws = Noise(313);
    let forms: &[&dyn tessera_lower::form::Load] = &[F32_FORM, BF16_FORM];
    for &form in forms {
        let raw_w = rand_f32(vec![c.win, 16], &mut draws);
        let w_data = if form.name() == BF16_FORM.name() {
            BF16_FORM.roundtrip(raw_w.floats().unwrap())
        } else {
            raw_w.floats().unwrap().to_vec()
        };
        let weights = vec![Tensor::f32(vec![c.win, 16], w_data)];
        let base_dev = Device::guess(&settings).pinned(Pins::all(form).kept(form));
        let (mut store, mut runner): (Store, Option<Box<dyn Run>>) = (Store::default(), None);

        // Prefill to 132 keys so min_keys=128 runs at 133.
        let mut step_run = |segs: &[(u32, u32, u32)], ctx: u64, specs: &[&str]| {
            let mut dev = base_dev.clone();
            for spec in specs {
                dev.knobs.parse(spec).unwrap();
            }
            let inputs = make_inputs(c, segs, &mut draws);
            let want = run_kept(&g, &weights, &mut store, 0, &inputs).unwrap();
            let plan = lower(&g, 0, &step_dims(segs, ctx), &dev).unwrap();
            if let Some(active) = runner.as_mut() {
                active.replan(&plan).unwrap();
            } else {
                let mut created = open(plan.clone(), &settings).unwrap();
                created.load(0, weights[0].view()).unwrap();
                runner = Some(created);
            }
            let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
            let got = runner.as_mut().unwrap().run(&views).unwrap().remove(0);
            let got_f = got.floats().unwrap();
            let want_f = want[0].floats().unwrap();
            assert_eq!(got_f.len(), want_f.len());
            assert!(got_f.iter().all(|v| v.is_finite()), "non-finite {specs:?}");
            assert!(want_f.iter().all(|v| v.is_finite()));
            let cos = cosine_f32(got_f, want_f);
            assert!(
                cos > 0.999,
                "{specs:?} {} ctx={ctx}: cos {cos}",
                form.name()
            );
            plan
        };

        let _ = step_run(&[(0, 0, 64)], 64, &[]);
        let _ = step_run(&[(0, 64, 68)], 132, &[]);

        // min_keys=128 lowers odd-tail keys=133 with sunk_dec_metal.
        let p_mk = step_run(&[(0, 132, 1)], 133, &["sunk_dec_metal:min_keys=128"]);
        assert!(plan_names(&p_mk).contains(&KERNEL));

        // Prefill to 388 keys for splits=12 and bq32=1 odd-tail tests.
        let _ = step_run(&[(0, 133, 64)], 197, &[]);
        let _ = step_run(&[(0, 197, 64)], 261, &[]);
        let _ = step_run(&[(0, 261, 64)], 325, &[]);
        let _ = step_run(&[(0, 325, 63)], 388, &[]);

        // splits=12 on odd tail keys=389 exercises split-K reduction.
        let p_s12 = step_run(&[(0, 388, 1)], 389, &["sunk_dec_metal:splits=12"]);
        assert_eq!(decode_spec(&p_s12), (12, "sunk_dec_metal_q16".into()));
        assert!(plan_names(&p_s12).contains(&REDUCE));

        // bq32=1 on m=1 forces sunk_dec_metal_q32.
        let p_q32 = step_run(&[(0, 389, 1)], 390, &["sunk_dec_metal:bq32=1"]);
        assert_eq!(decode_spec(&p_q32).1, "sunk_dec_metal_q32");
    }
}
