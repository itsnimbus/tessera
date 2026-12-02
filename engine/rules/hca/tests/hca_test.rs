use tessera_graph::{DType, Dim, DimExpr, EntryKind, Graph, Hca, Port, Role, Size, TensorType};
use tessera_hca as _;
use tessera_interp::Tensor;
use tessera_lower::form::{BF16_FORM, F32_FORM, Load};
use tessera_lower::{Device, Pins, lower};
use tessera_run::{Run, open};
use tessera_run_device::testing::runs;
use tessera_trace::DimName::{self, Context, HeadDim, Heads, Rows, Seqs};
use tessera_trace::{Model, PathSeg};

const COMP_RATIO: DimName = DimName::named("CompRatio");
const HCA_STATE: DimName = DimName::named("HcaState");
const ROPE_POS: DimName = DimName::named("RopePos");
const ROPE_HALF: DimName = DimName::named("RopeHalf");

fn fill(n: usize, mul: usize, off: f32) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * mul + 13) % 29) as f32 - 14.0) * 0.08 + off)
        .collect()
}

fn port(dims: impl Into<tessera_graph::Shape>, dtype: DType) -> Port {
    Port {
        role: Role::Tokens,
        ty: TensorType::new(dims, dtype),
    }
}

fn fixed(name: DimName, n: usize) -> Dim {
    Dim {
        name,
        size: Size::Fixed(n as u64),
    }
}

fn rope_tables(ctx: usize, rope: usize) -> (Vec<f32>, Vec<f32>) {
    let half = rope / 2;
    let mut cos = Vec::with_capacity(ctx * half);
    let mut sin = Vec::with_capacity(ctx * half);
    for p in 0..ctx {
        for i in 0..half {
            let freq = 1.0f64 / 10_000.0f64.powf((2 * i) as f64 / rope as f64);
            let a = p as f64 * freq;
            cos.push(a.cos() as f32);
            sin.push(a.sin() as f32);
        }
    }
    (cos, sin)
}

fn build_whole(
    seqs: usize,
    ctx: Size,
    heads: usize,
    dim: usize,
    ratio: usize,
    window: usize,
    rope: usize,
) -> Graph {
    let dims = vec![
        fixed(Seqs, seqs),
        Dim {
            name: Context,
            size: ctx,
        },
        fixed(Heads, heads),
        fixed(HeadDim, dim),
        fixed(COMP_RATIO, ratio),
        fixed(ROPE_POS, ctx.max() as usize),
        fixed(ROPE_HALF, rope / 2),
    ];
    let m = Model::new(dims);
    let ape = m.weight(
        &[PathSeg::Field("ape".into())],
        TensorType::new([COMP_RATIO, HeadDim], DType::F32),
    );
    let norm = m.weight(
        &[PathSeg::Field("norm".into())],
        TensorType::new([HeadDim], DType::F32),
    );
    let cos = m.weight(
        &[PathSeg::Field("cos".into())],
        TensorType::new([ROPE_POS, ROPE_HALF], DType::F32),
    );
    let sin = m.weight(
        &[PathSeg::Field("sin".into())],
        TensorType::new([ROPE_POS, ROPE_HALF], DType::F32),
    );
    let sinks = m.weight(
        &[PathSeg::Field("sinks".into())],
        TensorType::new([Heads], DType::F32),
    );
    let [q, swa, c_kv, c_sc] = m.entry(
        EntryKind::Forward,
        [
            port([Seqs, Context, Heads, HeadDim], DType::F32),
            port(
                vec![
                    DimExpr::from(Seqs),
                    Context.into(),
                    1u64.into(),
                    HeadDim.into(),
                ],
                DType::F32,
            ),
            port([Seqs, Context, HeadDim], DType::F32),
            port([Seqs, Context, HeadDim], DType::F32),
        ],
    );
    let cfg = Hca {
        ratio: ratio as u32,
        window: window as u32,
        rope: rope as u32,
        scale: (dim as f32).sqrt().recip(),
        eps: 1e-5,
        state: None,
    };
    let out = m.hca(
        cfg,
        [&q, &swa, &c_kv, &c_sc, &ape, &norm, &cos, &sin, &sinks],
    );
    m.finish([(Role::Tokens, &out)])
}

fn build_ragged(dims_cfg: [usize; 7], split_ids: bool) -> Graph {
    let [seqs, ctx, heads, dim, ratio, window, rope] = dims_cfg;
    let state_rows = ctx / ratio + 2 * ratio;
    let dims = vec![
        fixed(Seqs, seqs),
        Dim {
            name: Context,
            size: Size::Bounded(ctx as u64),
        },
        fixed(Heads, heads),
        fixed(HeadDim, dim),
        fixed(COMP_RATIO, ratio),
        fixed(HCA_STATE, state_rows),
        fixed(ROPE_POS, ctx),
        fixed(ROPE_HALF, rope / 2),
        Dim {
            name: Rows,
            size: Size::Bounded((seqs * ctx) as u64),
        },
    ];
    let m = Model::new(dims);
    let ape = m.weight(
        &[PathSeg::Field("ape".into())],
        TensorType::new([COMP_RATIO, HeadDim], DType::F32),
    );
    let norm = m.weight(
        &[PathSeg::Field("norm".into())],
        TensorType::new([HeadDim], DType::F32),
    );
    let cos = m.weight(
        &[PathSeg::Field("cos".into())],
        TensorType::new([ROPE_POS, ROPE_HALF], DType::F32),
    );
    let sin = m.weight(
        &[PathSeg::Field("sin".into())],
        TensorType::new([ROPE_POS, ROPE_HALF], DType::F32),
    );
    let sinks = m.weight(
        &[PathSeg::Field("sinks".into())],
        TensorType::new([Heads], DType::F32),
    );
    let kv_kept = m.kept(TensorType::new(
        vec![
            DimExpr::from(Seqs),
            Context.into(),
            1u64.into(),
            HeadDim.into(),
        ],
        DType::F32,
    ));
    let comp_kept = m.kept(TensorType::new([Seqs, HCA_STATE, HeadDim], DType::F32));
    let cfg = Hca {
        ratio: ratio as u32,
        window: window as u32,
        rope: rope as u32,
        scale: (dim as f32).sqrt().recip(),
        eps: 1e-5,
        state: None,
    };
    let out = if split_ids {
        let [q, swa, c_kv, c_sc, a_slots, a_pos, slots, pos] = m.entry(
            EntryKind::Step,
            [
                port([Rows, Heads, HeadDim], DType::F32),
                port(
                    vec![DimExpr::from(Rows), 1u64.into(), HeadDim.into()],
                    DType::F32,
                ),
                port([Rows, HeadDim], DType::F32),
                port([Rows, HeadDim], DType::F32),
                port([Rows], DType::U32),
                port([Rows], DType::U32),
                port([Rows], DType::U32),
                port([Rows], DType::U32),
            ],
        );
        let swa_all = swa.append(&kv_kept, [&a_slots, &a_pos]);
        m.hca_rows(
            cfg,
            [&q, &swa_all, &c_kv, &c_sc, &ape, &norm, &cos, &sin, &sinks],
            [&slots, &pos],
            &comp_kept,
        )
    } else {
        let [q, swa, c_kv, c_sc, slots, pos] = m.entry(
            EntryKind::Step,
            [
                port([Rows, Heads, HeadDim], DType::F32),
                port(
                    vec![DimExpr::from(Rows), 1u64.into(), HeadDim.into()],
                    DType::F32,
                ),
                port([Rows, HeadDim], DType::F32),
                port([Rows, HeadDim], DType::F32),
                port([Rows], DType::U32),
                port([Rows], DType::U32),
            ],
        );
        let by = [&slots, &pos];
        let swa_all = swa.append(&kv_kept, by);
        m.hca_rows(
            cfg,
            [&q, &swa_all, &c_kv, &c_sc, &ape, &norm, &cos, &sin, &sinks],
            by,
            &comp_kept,
        )
    };
    m.finish([(Role::Tokens, &out)])
}

fn check_whole_ragged() {
    let (seqs, ctx, heads, dim, ratio, window, rope) = (2, 10, 4, 32, 4, 4, 16);
    let g_whole = build_whole(
        seqs,
        Size::Fixed(ctx as u64),
        heads,
        dim,
        ratio,
        window,
        rope,
    );
    let g_step = build_ragged([seqs, ctx, heads, dim, ratio, window, rope], false);

    let (cos, sin) = rope_tables(ctx, rope);
    let weights = [
        Tensor::f32(vec![ratio, dim], fill(ratio * dim, 17, 0.02)),
        Tensor::f32(vec![dim], fill(dim, 19, 1.0)),
        Tensor::f32(vec![ctx, rope / 2], cos),
        Tensor::f32(vec![ctx, rope / 2], sin),
        Tensor::f32(vec![heads], vec![-1.5, 0.25, 2.0, -0.5]),
    ];
    let q_data = fill(seqs * ctx * heads * dim, 37, 0.0);
    let swa_data = fill(seqs * ctx * dim, 23, 0.05);
    let kv_data = fill(seqs * ctx * dim, 29, -0.04);
    let sc_data = fill(seqs * ctx * dim, 31, 0.03);
    let whole_in = vec![
        Tensor::f32(vec![seqs, ctx, heads, dim], q_data.clone()),
        Tensor::f32(vec![seqs, ctx, 1, dim], swa_data.clone()),
        Tensor::f32(vec![seqs, ctx, dim], kv_data.clone()),
        Tensor::f32(vec![seqs, ctx, dim], sc_data.clone()),
    ];

    let forms: [(&str, Pins, &'static dyn Load); 3] = [
        ("f32", Pins::all(F32_FORM), F32_FORM),
        ("bf16_w", Pins::all(BF16_FORM), BF16_FORM),
        (
            "bf16_wa",
            Pins::all(BF16_FORM).activations(BF16_FORM),
            BF16_FORM,
        ),
    ];

    for settings in runs() {
        let device = Device::guess(&settings);
        for (fname, pins, form) in &forms {
            let rt_weights: Vec<Tensor> = weights
                .iter()
                .map(|t| Tensor::f32(t.shape.clone(), form.roundtrip(t.floats().unwrap())))
                .collect();
            let want = tessera_interp::run(&g_whole, &rt_weights, 0, &whole_in).unwrap();
            let want_f = want[0].floats().unwrap();

            let dev = device.clone().pinned(pins.clone());
            let plan = lower(&g_whole, 0, &[], &dev).unwrap();
            let mut runner = open(plan, &settings).unwrap();
            for (i, t) in rt_weights.iter().enumerate() {
                runner.load(i as u32, t.view()).unwrap();
            }
            let in_views: Vec<_> = whole_in.iter().map(Tensor::view).collect();
            let got = runner.run(&in_views).unwrap().remove(0);
            let got_f = got.floats().unwrap();
            let max_err = got_f
                .iter()
                .zip(want_f)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 1e-4,
                "whole {fname} on {} max_err={max_err:e}",
                runner.device()
            );

            // Ragged stepper: chunked [3, 2, 5] and single-token steps.
            for chunks in [vec![3usize, 2, 5], vec![1usize; ctx]] {
                let mut srunner: Option<Box<dyn Run>> = None;
                let mut cursor = 0usize;
                for len in chunks {
                    let rows = seqs * len;
                    let splan = lower(
                        &g_step,
                        0,
                        &[(Context, ctx as u64), (Rows, rows as u64)],
                        &dev,
                    )
                    .unwrap();
                    if let Some(r) = srunner.as_mut() {
                        r.replan(&splan).unwrap();
                    } else {
                        let mut r = open(splan, &settings).unwrap();
                        for (i, t) in rt_weights.iter().enumerate() {
                            r.load(i as u32, t.view()).unwrap();
                        }
                        srunner = Some(r);
                    }
                    let mut rq = Vec::with_capacity(rows * heads * dim);
                    let mut rswa = Vec::with_capacity(rows * dim);
                    let mut rkv = Vec::with_capacity(rows * dim);
                    let mut rsc = Vec::with_capacity(rows * dim);
                    let mut slots = Vec::with_capacity(rows);
                    let mut pos = Vec::with_capacity(rows);
                    for s in 0..seqs {
                        for dt in 0..len {
                            let p = cursor + dt;
                            let q_off = (s * ctx + p) * heads * dim;
                            rq.extend_from_slice(&q_data[q_off..q_off + heads * dim]);
                            let k_off = (s * ctx + p) * dim;
                            rswa.extend_from_slice(&swa_data[k_off..k_off + dim]);
                            rkv.extend_from_slice(&kv_data[k_off..k_off + dim]);
                            rsc.extend_from_slice(&sc_data[k_off..k_off + dim]);
                            slots.push(s as u32);
                            pos.push(p as u32);
                        }
                    }
                    let step_in = [
                        Tensor::f32(vec![rows, heads, dim], rq),
                        Tensor::f32(vec![rows, 1, dim], rswa),
                        Tensor::f32(vec![rows, dim], rkv),
                        Tensor::f32(vec![rows, dim], rsc),
                        Tensor::u32(vec![rows], slots),
                        Tensor::u32(vec![rows], pos),
                    ];
                    let sviews: Vec<_> = step_in.iter().map(Tensor::view).collect();
                    let r = srunner.as_mut().unwrap();
                    let sgot = r.run(&sviews).unwrap().remove(0);
                    let sgot_f = sgot.floats().unwrap();
                    let mut row_i = 0usize;
                    for s in 0..seqs {
                        for dt in 0..len {
                            let p = cursor + dt;
                            let w_off = (s * ctx + p) * heads * dim;
                            let g_off = row_i * heads * dim;
                            for j in 0..(heads * dim) {
                                let diff = (sgot_f[g_off + j] - want_f[w_off + j]).abs();
                                assert!(
                                    diff < 1e-4,
                                    "ragged {fname} len={len} s={s} p={p} j={j} on {}: {} vs {} (diff={diff:e})",
                                    r.device(),
                                    sgot_f[g_off + j],
                                    want_f[w_off + j]
                                );
                            }
                            row_i += 1;
                        }
                    }
                    cursor += len;
                }
            }
        }
    }
}

#[test]
fn hca_whole_ragged_parity() {
    check_whole_ragged();
}

fn check_on_runs(
    g: &Graph,
    weights: &[Tensor],
    inputs: &[Tensor],
    bind: &[(DimName, u64)],
    want_f: &[f32],
    tag: &str,
    extra: impl Fn(&[f32], &str),
) {
    let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
    for settings in runs() {
        let dev = Device::guess(&settings).pinned(Pins::all(F32_FORM));
        let plan = lower(g, 0, bind, &dev).unwrap();
        let mut runner = open(plan, &settings).unwrap();
        for (i, t) in weights.iter().enumerate() {
            runner.load(i as u32, t.view()).unwrap();
        }
        let got = runner.run(&views).unwrap().remove(0);
        let got_f = got.floats().unwrap();
        let device_name = runner.device().to_string();
        extra(got_f, &device_name);
        let max_err = got_f
            .iter()
            .zip(want_f)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-4, "{tag} on {device_name} max_err={max_err:e}");
    }
}

#[test]
fn hca_bounded_context_parity() {
    let (seqs, max_ctx, live_ctx, heads, dim, ratio, window, rope) = (2, 16, 6, 4, 32, 4, 4, 16);
    let g_bound = build_whole(
        seqs,
        Size::Bounded(max_ctx as u64),
        heads,
        dim,
        ratio,
        window,
        rope,
    );
    let (cos, sin) = rope_tables(max_ctx, rope);
    let weights = vec![
        Tensor::f32(vec![ratio, dim], fill(ratio * dim, 17, 0.02)),
        Tensor::f32(vec![dim], fill(dim, 19, 1.0)),
        Tensor::f32(vec![max_ctx, rope / 2], cos),
        Tensor::f32(vec![max_ctx, rope / 2], sin),
        Tensor::f32(vec![heads], vec![-1.0, 0.5, 1.5, -0.25]),
    ];
    let inputs = vec![
        Tensor::f32(
            vec![seqs, live_ctx, heads, dim],
            fill(seqs * live_ctx * heads * dim, 37, 0.0),
        ),
        Tensor::f32(
            vec![seqs, live_ctx, 1, dim],
            fill(seqs * live_ctx * dim, 23, 0.05),
        ),
        Tensor::f32(
            vec![seqs, live_ctx, dim],
            fill(seqs * live_ctx * dim, 29, -0.04),
        ),
        Tensor::f32(
            vec![seqs, live_ctx, dim],
            fill(seqs * live_ctx * dim, 31, 0.03),
        ),
    ];
    let want = tessera_interp::run(&g_bound, &weights, 0, &inputs).unwrap();
    check_on_runs(
        &g_bound,
        &weights,
        &inputs,
        &[(Context, live_ctx as u64)],
        want[0].floats().unwrap(),
        "bounded whole",
        |_, _| {},
    );
}

#[test]
fn hca_extreme_gates_finite() {
    let (seqs, ctx, heads, dim, ratio, window, rope) = (1, 8, 2, 16, 4, 2, 8);
    let g = build_whole(
        seqs,
        Size::Fixed(ctx as u64),
        heads,
        dim,
        ratio,
        window,
        rope,
    );
    let (cos, sin) = rope_tables(ctx, rope);
    let weights = vec![
        Tensor::f32(vec![ratio, dim], vec![0.0; ratio * dim]),
        Tensor::f32(vec![dim], vec![1.0; dim]),
        Tensor::f32(vec![ctx, rope / 2], cos),
        Tensor::f32(vec![ctx, rope / 2], sin),
        Tensor::f32(vec![heads], vec![0.0; heads]),
    ];
    let inputs = vec![
        Tensor::f32(
            vec![seqs, ctx, heads, dim],
            fill(seqs * ctx * heads * dim, 7, 0.1),
        ),
        Tensor::f32(vec![seqs, ctx, 1, dim], fill(seqs * ctx * dim, 11, 0.2)),
        Tensor::f32(vec![seqs, ctx, dim], fill(seqs * ctx * dim, 13, 0.3)),
        Tensor::f32(vec![seqs, ctx, dim], vec![-2.0e38; seqs * ctx * dim]),
    ];
    let want = tessera_interp::run(&g, &weights, 0, &inputs).unwrap();
    let want_f = want[0].floats().unwrap();
    assert!(want_f.iter().all(|v| v.is_finite()));
    check_on_runs(
        &g,
        &weights,
        &inputs,
        &[],
        want_f,
        "extreme gate",
        |got, d| {
            assert!(got.iter().all(|v| v.is_finite()), "non-finite on {d}");
        },
    );
}

fn check_ring_wrap() {
    let (seqs, ctx, heads, dim, ratio, window, rope) = (1, 64, 2, 16, 4, 4, 8);
    let g_whole = build_whole(seqs, Size::Fixed(10), heads, dim, ratio, window, rope);
    let g_step = build_ragged([seqs, ctx, heads, dim, ratio, window, rope], false);
    let (cos_w, sin_w) = rope_tables(10, rope);
    let (cos_s, sin_s) = rope_tables(ctx, rope);
    let ape_d = fill(ratio * dim, 17, 0.02);
    let norm_d = fill(dim, 19, 1.0);
    let sinks_d = vec![-0.5, 0.75];
    let w_whole = vec![
        Tensor::f32(vec![ratio, dim], ape_d.clone()),
        Tensor::f32(vec![dim], norm_d.clone()),
        Tensor::f32(vec![10, rope / 2], cos_w),
        Tensor::f32(vec![10, rope / 2], sin_w),
        Tensor::f32(vec![heads], sinks_d.clone()),
    ];
    let w_step = [
        Tensor::f32(vec![ratio, dim], ape_d),
        Tensor::f32(vec![dim], norm_d),
        Tensor::f32(vec![ctx, rope / 2], cos_s),
        Tensor::f32(vec![ctx, rope / 2], sin_s),
        Tensor::f32(vec![heads], sinks_d),
    ];
    let n_tok = 10usize;
    let q_d = fill(n_tok * heads * dim, 37, 0.1);
    let swa_d = fill(n_tok * dim, 23, 0.15);
    let kv_d = fill(n_tok * dim, 29, -0.05);
    let sc_d = fill(n_tok * dim, 31, 0.04);
    let whole_in = vec![
        Tensor::f32(vec![1, n_tok, heads, dim], q_d.clone()),
        Tensor::f32(vec![1, n_tok, 1, dim], swa_d.clone()),
        Tensor::f32(vec![1, n_tok, dim], kv_d.clone()),
        Tensor::f32(vec![1, n_tok, dim], sc_d.clone()),
    ];
    let want = tessera_interp::run(&g_whole, &w_whole, 0, &whole_in).unwrap();
    let want_f = want[0].floats().unwrap();
    for settings in runs() {
        let dev = Device::guess(&settings).pinned(Pins::all(F32_FORM));
        let plan = lower(&g_step, 0, &[(Context, ctx as u64), (Rows, 1)], &dev).unwrap();
        let mut runner = open(plan, &settings).unwrap();
        for (i, t) in w_step.iter().enumerate() {
            runner.load(i as u32, t.view()).unwrap();
        }
        for p in 0..n_tok {
            let step_in = [
                Tensor::f32(
                    vec![1, heads, dim],
                    q_d[p * heads * dim..(p + 1) * heads * dim].to_vec(),
                ),
                Tensor::f32(vec![1, 1, dim], swa_d[p * dim..(p + 1) * dim].to_vec()),
                Tensor::f32(vec![1, dim], kv_d[p * dim..(p + 1) * dim].to_vec()),
                Tensor::f32(vec![1, dim], sc_d[p * dim..(p + 1) * dim].to_vec()),
                Tensor::u32(vec![1], vec![0]),
                Tensor::u32(vec![1], vec![p as u32]),
            ];
            let views: Vec<_> = step_in.iter().map(Tensor::view).collect();
            let got = runner.run(&views).unwrap().remove(0);
            let got_f = got.floats().unwrap();
            let w_slice = &want_f[p * heads * dim..(p + 1) * heads * dim];
            let max_err = got_f
                .iter()
                .zip(w_slice)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 1e-4,
                "ring wrap p={p} on {} max_err={max_err:e}",
                runner.device()
            );
            assert!(
                got_f.iter().any(|v| v.abs() > 1e-3),
                "ring wrap p={p} unexpectedly zero on {}",
                runner.device()
            );
        }
    }
}

#[test]
fn hca_ring_wrap_parity() {
    check_ring_wrap();
}

fn check_ragged_oob() {
    let (seqs, ctx, heads, dim, ratio, window, rope) = (2, 6, 2, 16, 2, 2, 8);
    let g = build_ragged([seqs, ctx, heads, dim, ratio, window, rope], true);
    let (cos_d, sin_d) = rope_tables(ctx, rope);
    let weights = [
        Tensor::f32(vec![ratio, dim], fill(ratio * dim, 17, 0.02)),
        Tensor::f32(vec![dim], fill(dim, 19, 1.0)),
        Tensor::f32(vec![ctx, rope / 2], cos_d),
        Tensor::f32(vec![ctx, rope / 2], sin_d),
        Tensor::f32(vec![heads], vec![-0.5, 0.5]),
    ];
    let q0 = fill(heads * dim, 37, 0.1);
    let q1 = fill(heads * dim, 41, 0.2);
    let swa0 = fill(dim, 23, 0.2);
    let swa1 = fill(dim, 25, 0.1);
    let kv0 = fill(dim, 29, 0.1);
    let kv1 = fill(dim, 33, -0.1);
    let sc0 = fill(dim, 31, 0.1);
    let sc1 = fill(dim, 35, 0.05);
    let s0_in = [
        Tensor::f32(vec![1, heads, dim], q0),
        Tensor::f32(vec![1, 1, dim], swa0),
        Tensor::f32(vec![1, dim], kv0),
        Tensor::f32(vec![1, dim], sc0),
        Tensor::u32(vec![1], vec![0]),
        Tensor::u32(vec![1], vec![0]),
        Tensor::u32(vec![1], vec![0]),
        Tensor::u32(vec![1], vec![0]),
    ];
    let s1_in = [
        Tensor::f32(vec![1, heads, dim], q1),
        Tensor::f32(vec![1, 1, dim], swa1),
        Tensor::f32(vec![1, dim], kv1),
        Tensor::f32(vec![1, dim], sc1),
        Tensor::u32(vec![1], vec![0]),
        Tensor::u32(vec![1], vec![1]),
        Tensor::u32(vec![1], vec![0]),
        Tensor::u32(vec![1], vec![1]),
    ];
    for live_ctx in [ctx, 2] {
        let oob_in = [
            Tensor::f32(vec![2, heads, dim], fill(2 * heads * dim, 43, 0.5)),
            Tensor::f32(vec![2, 1, dim], fill(2 * dim, 47, 0.2)),
            Tensor::f32(vec![2, dim], vec![999.0; 2 * dim]),
            Tensor::f32(vec![2, dim], vec![999.0; 2 * dim]),
            Tensor::u32(vec![2], vec![1, 1]),
            Tensor::u32(vec![2], vec![0, 1]),
            Tensor::u32(vec![2], vec![seqs as u32, 0]),
            Tensor::u32(vec![2], vec![0, live_ctx as u32]),
        ];
        let mut store = tessera_interp::Store::default();
        tessera_interp::run_kept(&g, &weights, &mut store, 0, &s0_in).unwrap();
        let ref_oob = tessera_interp::run_kept(&g, &weights, &mut store, 0, &oob_in).unwrap();
        assert!(ref_oob[0].floats().unwrap().iter().all(|&v| v == 0.0));
        let ref_next = tessera_interp::run_kept(&g, &weights, &mut store, 0, &s1_in).unwrap();
        let ref_f = ref_next[0].floats().unwrap();
        let v0: Vec<_> = s0_in.iter().map(Tensor::view).collect();
        let v1: Vec<_> = s1_in.iter().map(Tensor::view).collect();
        let voob: Vec<_> = oob_in.iter().map(Tensor::view).collect();
        for settings in runs() {
            let dev = Device::guess(&settings).pinned(Pins::all(F32_FORM));
            let p1 = lower(&g, 0, &[(Context, live_ctx as u64), (Rows, 1)], &dev).unwrap();
            let p2 = lower(&g, 0, &[(Context, live_ctx as u64), (Rows, 2)], &dev).unwrap();
            let open_loaded = |p| {
                let mut r = open(p, &settings).unwrap();
                for (i, t) in weights.iter().enumerate() {
                    r.load(i as u32, t.view()).unwrap();
                }
                r
            };
            let mut clean = open_loaded(p1.clone());
            clean.run(&v0).unwrap();
            let want1 = clean.run(&v1).unwrap().remove(0);

            let mut dirty = open_loaded(p1.clone());
            dirty.run(&v0).unwrap();
            dirty.replan(&p2).unwrap();
            let oob_out = dirty.run(&voob).unwrap().remove(0);
            assert!(
                oob_out.floats().unwrap().iter().all(|&v| v == 0.0),
                "oob rows not zeroed live_ctx={live_ctx} on {}",
                dirty.device()
            );
            dirty.replan(&p1).unwrap();
            let got1 = dirty.run(&v1).unwrap().remove(0);
            for (tag, want_f) in [("clean", want1.floats().unwrap()), ("interp", ref_f)] {
                let max_err = got1
                    .floats()
                    .unwrap()
                    .iter()
                    .zip(want_f)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_err < 1e-4,
                    "oob corrupted state live_ctx={live_ctx} vs {tag} on {} max_err={max_err:e}",
                    dirty.device()
                );
            }
        }
    }
}

#[test]
fn hca_ragged_oob_zeroed() {
    check_ragged_oob();
}

#[test]
fn hca_rejects_invalid_shapes() {
    let mut bad_rope = build_whole(1, Size::Fixed(8), 2, 16, 4, 2, 16);
    for d in &mut bad_rope.dims {
        if d.name == ROPE_HALF {
            d.size = Size::Fixed(16);
        }
    }
    for node in &mut bad_rope.nodes {
        if let tessera_graph::Op::Hca(h) = &mut node.op {
            h.rope = 32;
        }
    }
    let err = tessera_graph::verify(&bad_rope).unwrap_err();
    assert!(err.to_string().contains("exceeds head_dim"), "{err}");

    let mut short_cos = build_whole(1, Size::Fixed(10), 2, 16, 4, 2, 8);
    for d in &mut short_cos.dims {
        if d.name == ROPE_POS {
            d.size = Size::Fixed(4);
        }
    }
    let err = tessera_graph::verify(&short_cos).unwrap_err();
    assert!(err.to_string().contains("rope table"), "{err}");

    let mut short_state = build_ragged([1, 8, 2, 16, 4, 2, 8], false);
    for d in &mut short_state.dims {
        if d.name == HCA_STATE {
            d.size = Size::Fixed(7);
        }
    }
    let err = tessera_graph::verify(&short_state).unwrap_err();
    assert!(err.to_string().contains("kept state"), "{err}");

    for bad_shape in [vec![], vec![Seqs.into()]] {
        let mut bad_rank = build_ragged([1, 8, 2, 16, 4, 2, 8], false);
        bad_rank.kept[1].shape = tessera_graph::Shape(bad_shape);
        let err = tessera_graph::verify(&bad_rank).unwrap_err();
        assert!(err.to_string().contains("kept state"), "{err}");
    }
}

fn check_split_paging() {
    let g = build_ragged([2, 16, 1, 16, 4, 4, 8], false);
    for settings in runs() {
        let mut dev = Device::guess(&settings).pinned(Pins::all(F32_FORM));
        dev.kept = tessera_lower::kept::named("paged").unwrap();
        let mut plan = lower(&g, 0, &[(Rows, 2), (Context, 16)], &dev).unwrap();
        let mut scatter_arg = None;
        let mut attend_arg = None;
        for step in &mut plan.steps {
            let name = step.kernel.name();
            if !(name.contains("scatter") || name.contains("hca_attend")) {
                continue;
            }
            let primary = step.table.unwrap();
            let mut secondary = primary;
            secondary.offset += 64;
            step.index_table = Some(secondary);
            let want = tessera_lower::Arg::at(secondary, 0);
            if name.contains("scatter") {
                let got = step.launches()[0].args[4].clone();
                assert_eq!(got, want, "scatter page table mismatch on {name}");
                scatter_arg = Some(got);
            } else {
                let got = step.launches()[0].args[7].clone();
                assert_eq!(got, want, "hca_attend page table mismatch on {name}");
                attend_arg = Some(got);
            }
        }
        assert!(scatter_arg.is_some() && scatter_arg == attend_arg);
    }
}

#[test]
fn hca_split_page_table() {
    check_split_paging();
}
