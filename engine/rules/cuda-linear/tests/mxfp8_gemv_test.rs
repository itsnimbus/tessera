//! Tests for ReLU^2-fused MXFP8 decode GEMV rule.

mod common;

use tessera_cuda_linear as _;

use common::{
    act_in, cuda_settings, cuda_sized, gpu_out, opt_bf16_x, ref_out, step_entry, step_text,
};
use tessera_graph::DimName::Rows;
use tessera_graph::{Act, Dim, Graph, Node, NodeId, Op, Row, Stage};
use tessera_interp::Tensor;
use tessera_lower::form::{BF16_FORM, F32_FORM, named};
use tessera_lower::{Device, Pins, Shape, lower};
use tessera_testkit::graphs::linear;
use tessera_testkit::{Noise, max_abs_diff};

fn spark_dev(pins: Pins) -> Device {
    Device::default()
        .on(cuda_sized("sm_121a", "NVIDIA GB10", 48, 273e9, Some(true)))
        .pinned(pins)
}

fn graph(k: u64, n: u64, bf16: bool) -> Graph {
    opt_bf16_x(linear(&[Dim::bounded(Rows, 64)], k, n), bf16)
}

fn add_relu2(g: &mut Graph) -> (NodeId, NodeId) {
    let mat = g.entries[0].outputs[0].node;
    let ty = g.nodes[mat.0 as usize].ty.clone();
    let push = |g: &mut Graph, op, args| {
        let id = NodeId(g.nodes.len() as u32);
        g.nodes.push(Node {
            op,
            args,
            ty: ty.clone(),
            numerics: None,
        });
        id
    };
    let relu = push(g, Op::Row(Row(vec![Stage::Act(Act::Relu)])), vec![mat]);
    let sq = push(g, Op::Row(Row(vec![Stage::Mul])), vec![relu, relu]);
    g.entries[0].outputs[0].node = sq;
    (relu, sq)
}

#[test]
fn decode_mxfp8_relu2() {
    let form = named("mxfp8").expect("mxfp8 form");
    for bf16 in [false, true] {
        let mut g = graph(8192, 8192, bf16);
        add_relu2(&mut g);
        let mut pins = Pins::default().pin("w", form);
        if bf16 {
            pins = pins.outputs(BF16_FORM);
        }
        let plan = lower(&g, 0, &[(Rows, 1)], &spark_dev(pins)).expect("lowers");
        assert_eq!(plan.steps.len(), 1);
        assert_eq!(plan.steps[0].kernel.name(), "fast_gemv_mxfp8_relu2");
        assert_eq!(step_entry(&plan.steps[0]), "tessera_gemv_mxfp8_relu2");
        assert_eq!(
            plan.steps[0].kernel.shape(),
            Some(Shape::Grid {
                across: 8192 / 8,
                down: 1,
                threads: 256,
            })
        );
    }
}

#[test]
fn decode_mid_bf16() {
    let form = named("mxfp8").expect("mxfp8 form");
    let mid_pins = Pins::default()
        .pin("w", form)
        .activations(BF16_FORM)
        .outputs(BF16_FORM);
    let mut g = graph(8192, 8192, true);
    add_relu2(&mut g);
    let p_mid = lower(&g, 0, &[(Rows, 1)], &spark_dev(mid_pins)).expect("mid bf16 lowers");
    assert_eq!(p_mid.steps[0].kernel.name(), "fast_gemv_mxfp8_relu2");
    assert!(step_text(&p_mid.steps[0]).contains("#define MID_BF16 1"));

    let p_f32_mid = lower(
        &g,
        0,
        &[(Rows, 1)],
        &spark_dev(Pins::default().pin("w", form).outputs(BF16_FORM)),
    )
    .expect("f32 mid lowers");
    assert_eq!(p_f32_mid.steps[0].kernel.name(), "fast_gemv_mxfp8_relu2");
    assert!(!step_text(&p_f32_mid.steps[0]).contains("#define MID_BF16 1"));
}

#[test]
fn decode_relu2_scoped_knobs() {
    let pins = Pins::default().pin("w", named("mxfp8").expect("mxfp8"));
    let mut g = linear(&[Dim::bounded(Rows, 64)], 8192, 8192);
    add_relu2(&mut g);
    let run =
        |gr: &Graph, ds: &[(_, u64)], d: &Device| lower(gr, 0, ds, d).unwrap().steps.remove(0);
    let base_key = run(&g, &[(Rows, 1)], &spark_dev(pins.clone()))
        .kernel
        .load_key();
    let dev_with = |sfx: &str| {
        let mut d = spark_dev(pins.clone());
        for kv in ["min_blocks=3", "load_hint=1", "unroll=4"] {
            d.knobs
                .parse(&format!("fast_gemv_mxfp8_relu2:{kv},{sfx}"))
                .unwrap();
        }
        d
    };
    let hit = dev_with("rows=1..1,chip=sm_121a");
    let st_hit = run(&g, &[(Rows, 1)], &hit);
    assert_ne!(st_hit.kernel.load_key(), base_key);
    for d in ["RELU2_BLK 3", "RELU2_LOAD 1", "RELU2_UNROLL 4"] {
        assert!(step_text(&st_hit).contains(&format!("#define GEMV_MXFP8_{d}")));
    }
    for sfx in ["rows=2..8", "chip=sm_89"] {
        assert_eq!(
            run(&g, &[(Rows, 1)], &dev_with(sfx)).kernel.load_key(),
            base_key
        );
    }
    let mut g_st = linear(&[], 8192, 8192);
    add_relu2(&mut g_st);
    assert!(step_text(&run(&g_st, &[], &hit)).contains("#define GEMV_MXFP8_RELU2_BLK 3"));
    g_st.dims.push(Dim::bounded(Rows, 64));
    let div = dev_with("rows=9..9,chip=sm_121a");
    assert!(step_text(&run(&g_st, &[(Rows, 9)], &div)).contains("#define GEMV_MXFP8_RELU2_BLK 3"));
    assert_eq!(run(&g_st, &[(Rows, 9)], &hit).kernel.load_key(), base_key);
}

#[test]
fn decode_relu2_shared() {
    let form = named("mxfp8").expect("mxfp8 form");
    let mut g = graph(8192, 8192, false);
    let (relu, sq) = add_relu2(&mut g);
    let out0 = g.entries[0].outputs[0].clone();
    g.entries[0]
        .outputs
        .push(tessera_graph::Output { node: relu, ..out0 });
    assert_eq!(g.entries[0].outputs[0].node, sq);
    let plan = lower(
        &g,
        0,
        &[(Rows, 1)],
        &spark_dev(Pins::default().pin("w", form)),
    )
    .expect("lowers");
    assert!(
        plan.steps
            .iter()
            .all(|s| s.kernel.name() != "fast_gemv_mxfp8_relu2")
    );
}

#[test]
fn decode_cuda_parity() {
    // 1 + 1/256 rounds to 1.0 in BF16.
    let probe = 1.0f32 + 1.0 / 256.0;
    assert_eq!(BF16_FORM.roundtrip(&[probe])[0], 1.0);
    let Some(settings) = cuda_settings() else {
        return;
    };
    let form = named("mxfp8").expect("mxfp8 form");
    for (k, n) in [
        (2048usize, 1024usize),
        (2304, 1024),
        (2048, 256),
        (2304, 256),
    ] {
        let mut g = graph(k as u64, n as u64, false);
        add_relu2(&mut g);
        let mut x_raw = vec![0.0f32; k];
        x_raw[0] = 1.0;
        x_raw[32] = 1.0 / 256.0;
        let mut w_raw = vec![0.0f32; n * k];
        w_raw[0] = 1.0;
        w_raw[32] = 1.0;
        w_raw[k] = -1.0;
        let mut rng = Noise(17 + n as u64);
        for row in 2..n {
            for col in 0..k {
                w_raw[row * k + col] = rng.draw() * 0.25;
            }
        }
        let w_t = Tensor::f32(vec![n, k], form.roundtrip(&w_raw));
        let x_f32 = Tensor::f32(vec![1, k], F32_FORM.roundtrip(&x_raw));

        // BF16 intermediate rounding preserves bf16(1 + 1/256)^2 == 1.0.
        let mut g_bf = graph(k as u64, n as u64, true);
        add_relu2(&mut g_bf);
        let dev_bf = Device::guess(&settings).pinned(
            Pins::default()
                .pin("w", form)
                .activations(BF16_FORM)
                .outputs(BF16_FORM),
        );
        let plan_bf = lower(&g_bf, 0, &[(Rows, 1)], &dev_bf).expect("lower bf16");
        assert_eq!(plan_bf.steps[0].kernel.name(), "fast_gemv_mxfp8_relu2");
        let bf = gpu_out(
            plan_bf,
            &settings,
            &[&w_t],
            &[act_in(vec![1, k], &x_raw, true)],
        );
        assert_eq!(bf[0], 1.0, "bf16 mid rounding failed");
        assert_eq!(bf[1], 0.0, "negative relu failed");

        // F32 path matches interpreter directly.
        let want = ref_out(&g, std::slice::from_ref(&w_t), std::slice::from_ref(&x_f32));
        let dev_f = Device::guess(&settings).pinned(Pins::default().pin("w", form));
        let plan_f = lower(&g, 0, &[(Rows, 1)], &dev_f).expect("lower f32");
        assert_eq!(plan_f.steps[0].kernel.name(), "fast_gemv_mxfp8_relu2");
        let got_f = gpu_out(plan_f, &settings, &[&w_t], &[x_f32]);
        let diff = max_abs_diff(&want, &got_f);
        assert!(diff <= 1e-4, "f32 parity mismatch: {diff:e}");
    }
}

#[test]
fn relu2_scale_finite() {
    let form = named("mxfp8").expect("mxfp8 form");
    let w_val = 2.0f32.powi(-96);
    let x_val = 2.0f32.powi(125);
    let want = 2.0f32.powi(58);
    // Tiny weight times huge activation stays finite when pre-scaled.
    assert_eq!(form.roundtrip(&[w_val; 32])[0], w_val);
    let Some(settings) = cuda_settings() else {
        return;
    };
    let (k, n) = (2048usize, 1024usize);
    let mut w_raw = vec![0.0f32; n * k];
    w_raw[0] = w_val;
    let mut x_raw = vec![0.0f32; k];
    x_raw[0] = x_val;
    let w_t = Tensor::f32(vec![n, k], form.roundtrip(&w_raw));

    for bf16 in [false, true] {
        let mut g = graph(k as u64, n as u64, bf16);
        add_relu2(&mut g);
        let mut pins = Pins::default().pin("w", form);
        if bf16 {
            pins = pins.activations(BF16_FORM).outputs(BF16_FORM);
        }
        let dev = Device::guess(&settings)
            .pinned(pins)
            .favoring("fast_gemv_mxfp8_relu2");
        let plan = lower(&g, 0, &[(Rows, 1)], &dev).expect("lower");
        assert_eq!(plan.steps[0].kernel.name(), "fast_gemv_mxfp8_relu2");
        let got = gpu_out(
            plan,
            &settings,
            &[&w_t],
            &[act_in(vec![1, k], &x_raw, bf16)],
        );
        assert_eq!(got[0], want, "bf16={bf16}: got={}", got[0]);
    }
}
