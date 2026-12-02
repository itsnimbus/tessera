//! Lowering and CUDA parity tests for batched SharedMlp rules.

use tessera_cuda_kernels as _;
use tessera_kernels as _;
use tessera_linear as _;

use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::{Asked, Platform};
use tessera_graph::DimName::Rows;
use tessera_graph::{Act, DType, Dim, DimExpr, Graph, Op, PathSeg, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored, named};
use tessera_lower::{Arg, Compute, Device, Limits, Pins, Plan, Settings, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::{EntryKind, Linear, Model, Port, Role};

fn cuda_plat(arch: &str) -> Platform {
    Platform::new(Asked {
        backend: "cuda",
        arch: arch.into(),
        name: "RTX 5090".into(),
        driver: String::new(),
        limits: Limits {
            group_bytes: 48 * 1024,
            dynamic_group_bytes: 99 * 1024,
            ..Limits::assumed()
        },
        units: 170,
        bandwidth: 1792e9,
        integrated: false,
        memory: 32 << 30,
    })
}

fn live_cuda() -> Option<(Settings, Device)> {
    if picked() != Some(Backend::Cuda) {
        return None;
    }
    let settings = runs()
        .into_iter()
        .find(|s| s.gpu() == Some(Backend::Cuda))?;
    let probe = lower(
        &swiglu_graph(16, 128, false, false, false),
        0,
        &[(Rows, 4)],
        &Device::guess(&settings),
    )
    .ok()?;
    let platform = open(probe, &settings).ok()?.platform();
    let dev = Device::guess(&settings).on(platform);
    Some((settings, dev))
}

fn set_inputs_bf16(g: &mut Graph) {
    for inp in &mut g.entries[0].inputs {
        inp.ty.dtype = DType::Bf16;
    }
    for node in &mut g.nodes {
        if matches!(node.op, Op::Input { .. }) {
            node.ty.dtype = DType::Bf16;
        }
    }
}

fn swiglu_graph(n: u64, k: u64, swap_mul: bool, expose_up: bool, in_bf16: bool) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 64)]);
    let rows: DimExpr = Rows.into();
    let w_ty = TensorType::new(vec![n.into(), k.into()], DType::F32);
    let wg = Linear::of(m.weight(&[PathSeg::Field("w_gate".into())], w_ty.clone()));
    let wu = Linear::of(m.weight(&[PathSeg::Field("w_up".into())], w_ty));
    let [x] = m.entry(
        EntryKind::Forward,
        [Port {
            role: Role::Logits,
            ty: TensorType::new(vec![rows, k.into()], DType::F32),
        }],
    );
    let silu = x.matmul(&wg).act(Act::Silu);
    let up = x.matmul(&wu);
    let out = if swap_mul {
        up.mul(&silu)
    } else {
        silu.mul(&up)
    };
    let mut g = if expose_up {
        m.finish([(Role::Logits, &out), (Role::Logits, &up)])
    } else {
        m.finish([(Role::Logits, &out)])
    };
    if in_bf16 {
        set_inputs_bf16(&mut g);
    }
    g
}

fn f32_port(dims: Vec<DimExpr>) -> Port {
    Port {
        role: Role::Logits,
        ty: TensorType::new(dims, DType::F32),
    }
}

fn down_graph(
    n: u64,
    k: u64,
    with_res: bool,
    swap_mul: bool,
    swap_add: bool,
    expose_mul: bool,
    in_bf16: bool,
) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 64)]);
    let rows: DimExpr = Rows.into();
    let w = Linear::of(m.weight(
        &[PathSeg::Field("w_down".into())],
        TensorType::new(vec![n.into(), k.into()], DType::F32),
    ));
    let mut ports = vec![
        f32_port(vec![rows.clone(), k.into()]),
        f32_port(vec![rows.clone(), 1u64.into()]),
    ];
    if with_res {
        ports.push(f32_port(vec![rows, n.into()]));
    }
    let ins = m.entry_many(EntryKind::Forward, &ports);
    let mat = ins[0].matmul(&w);
    let g_exp = ins[1].expand(1, n);
    let scaled = if swap_mul {
        g_exp.mul(&mat)
    } else {
        mat.mul(&g_exp)
    };
    let out = match (with_res, swap_add) {
        (true, true) => scaled.add(&ins[2]),
        (true, false) => ins[2].add(&scaled),
        (false, _) => scaled.clone(),
    };
    let mut g = if expose_mul {
        m.finish([(Role::Logits, &out), (Role::Logits, &scaled)])
    } else {
        m.finish([(Role::Logits, &out)])
    };
    if in_bf16 {
        set_inputs_bf16(&mut g);
    }
    g
}

fn bad_axis_graph(n: u64, k: u64, both_axes: bool) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 64)]);
    let rows: DimExpr = Rows.into();
    let w = Linear::of(m.weight(
        &[PathSeg::Field("w_down".into())],
        TensorType::new(vec![n.into(), k.into()], DType::F32),
    ));
    let s_shape = if both_axes {
        vec![1u64.into(), 1u64.into()]
    } else {
        vec![1u64.into(), n.into()]
    };
    let ins = m.entry_many(
        EntryKind::Forward,
        &[f32_port(vec![rows.clone(), k.into()]), f32_port(s_shape)],
    );
    let g_exp = if both_axes {
        ins[1].expand(0, rows).expand(1, n)
    } else {
        ins[1].expand(0, rows)
    };
    let out = ins[0].matmul(&w).mul(&g_exp);
    m.finish([(Role::Logits, &out)])
}

fn exposed_expand_graph(n: u64, k: u64) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 64)]);
    let rows: DimExpr = Rows.into();
    let w = Linear::of(m.weight(
        &[PathSeg::Field("w_down".into())],
        TensorType::new(vec![n.into(), k.into()], DType::F32),
    ));
    let ins = m.entry_many(
        EntryKind::Forward,
        &[
            f32_port(vec![rows.clone(), k.into()]),
            f32_port(vec![rows, 1u64.into()]),
        ],
    );
    let g_exp = ins[1].expand(1, n);
    let out = ins[0].matmul(&w).mul(&g_exp);
    m.finish([(Role::Logits, &out), (Role::Logits, &g_exp)])
}

fn make_tensor(vals: &[f32], shape: Vec<usize>, bf16: bool) -> Tensor {
    if bf16 {
        Tensor::from_bytes(shape, DType::Bf16, &BF16_FORM.pack(vals))
    } else {
        Tensor::f32(shape, vals.to_vec())
    }
}

fn tensor_f32(t: &Tensor) -> Vec<f32> {
    if let Ok(fs) = t.floats() {
        fs.to_vec()
    } else {
        let mut out = vec![0.0f32; t.bytes().len() / 2];
        for (dst, &[lo, hi]) in out.iter_mut().zip(t.bytes().as_chunks::<2>().0) {
            let bits = u16::from_le_bytes([lo, hi]);
            *dst = f32::from_bits(u32::from(bits) << 16);
        }
        out
    }
}

fn last_u32_arg(plan: &Plan) -> u32 {
    let step = &plan.steps[0];
    let launches = step.kernel.launches(step);
    let Some(Arg::Value(bytes)) = launches[0].args.last() else {
        panic!("expected trailing u32 flags arg");
    };
    u32::from_le_bytes(bytes.as_slice().try_into().expect("4-byte u32"))
}

fn configure_dev(
    base: &Device,
    form: &'static dyn Stored,
    compute: Compute,
    io_bf16: bool,
) -> Device {
    let mut pins = Pins::all(form);
    if io_bf16 {
        pins = pins.activations(BF16_FORM).outputs(BF16_FORM);
    }
    base.clone().pinned(pins).with_compute(compute)
}

fn live_for(form: &'static dyn Stored) -> Option<(Settings, Device)> {
    let (settings, dev) = live_cuda()?;
    if form.name() == "mxfp8" && dev.platform.mxfp8_tile().is_none() {
        return None;
    }
    Some((settings, dev))
}

fn check_parity(
    gpu_out: &Tensor,
    ref_out: &Tensor,
    form: &'static dyn Stored,
    compute: Compute,
    io_bf16: bool,
    scale_x: f32,
    tag: &str,
) {
    let got = tensor_f32(gpu_out);
    let want = ref_out.floats().unwrap();
    assert!(got.iter().all(|v| v.is_finite()), "{tag}: non-finite");
    let cos = cosine_f32(&got, want);
    let diff = max_abs_diff(&got, want);
    let min_cos = if form.name() == "mxfp8" {
        0.9985
    } else if compute == Compute::Exact && !io_bf16 {
        0.999995
    } else {
        0.9995
    };
    assert!(cos >= min_cos, "{tag}: cos={cos:.8} diff={diff:e}");
    if compute == Compute::Exact && !io_bf16 && form.name() == "bf16" && scale_x <= 1.0 {
        assert!(diff <= 2e-3, "{tag}: exact diff={diff:e}");
    }
}

struct SwigluCase {
    m: u64,
    n: u64,
    k: u64,
    form: &'static dyn Stored,
    compute: Compute,
    io_bf16: bool,
    swap_mul: bool,
    scale_x: f32,
    scale_w: f32,
    seed: u64,
}

fn run_swiglu(c: SwigluCase) {
    let Some((settings, base_dev)) = live_for(c.form) else {
        return;
    };
    let g_ref = swiglu_graph(c.n, c.k, c.swap_mul, false, false);
    let g_gpu = swiglu_graph(c.n, c.k, c.swap_mul, false, c.io_bf16);
    let dev = configure_dev(&base_dev, c.form, c.compute, c.io_bf16);
    let plan = lower(&g_gpu, 0, &[(Rows, c.m)], &dev).expect("lower swiglu");
    assert_eq!(plan.steps.len(), 1, "expected 1 fused SwiGLU step");
    assert_eq!(plan.steps[0].rule, "shared_swiglu_batched_cuda");

    let mut rng = Noise(c.seed);
    let x_raw: Vec<f32> = (0..(c.m * c.k) as usize)
        .map(|_| rng.draw() * c.scale_x)
        .collect();
    let wg_raw: Vec<f32> = (0..(c.n * c.k) as usize)
        .map(|_| rng.draw() * c.scale_w)
        .collect();
    let wu_raw: Vec<f32> = (0..(c.n * c.k) as usize)
        .map(|_| rng.draw() * c.scale_w)
        .collect();
    let wg_t = Tensor::f32(vec![c.n as usize, c.k as usize], c.form.roundtrip(&wg_raw));
    let wu_t = Tensor::f32(vec![c.n as usize, c.k as usize], c.form.roundtrip(&wu_raw));
    let x_ref_v = if c.io_bf16 {
        BF16_FORM.roundtrip(&x_raw)
    } else {
        x_raw.clone()
    };
    let x_ref = Tensor::f32(vec![c.m as usize, c.k as usize], x_ref_v);
    let x_gpu = make_tensor(&x_raw, vec![c.m as usize, c.k as usize], c.io_bf16);

    let ref_out = run(&g_ref, &[wg_t.clone(), wu_t.clone()], 0, &[x_ref])
        .expect("interp swiglu")
        .remove(0);
    let mut runner = open(plan, &settings).expect("open swiglu");
    runner.load(0, wg_t.view()).expect("load w_gate");
    runner.load(1, wu_t.view()).expect("load w_up");
    let gpu_out = runner.run(&[x_gpu.view()]).expect("run swiglu").remove(0);
    let tag = format!("swiglu {}x{}x{} {}", c.m, c.n, c.k, c.form.name());
    check_parity(
        &gpu_out, &ref_out, c.form, c.compute, c.io_bf16, c.scale_x, &tag,
    );
}

struct DownCase {
    m: u64,
    n: u64,
    k: u64,
    form: &'static dyn Stored,
    compute: Compute,
    io_bf16: bool,
    with_res: bool,
    swap_mul: bool,
    swap_add: bool,
    scale_x: f32,
    scale_w: f32,
    seed: u64,
}

fn run_down(c: DownCase) {
    let Some((settings, base_dev)) = live_for(c.form) else {
        return;
    };
    let g_ref = down_graph(c.n, c.k, c.with_res, c.swap_mul, c.swap_add, false, false);
    let g_gpu = down_graph(
        c.n, c.k, c.with_res, c.swap_mul, c.swap_add, false, c.io_bf16,
    );
    let dev = configure_dev(&base_dev, c.form, c.compute, c.io_bf16);
    let plan = lower(&g_gpu, 0, &[(Rows, c.m)], &dev).expect("lower down");
    assert_eq!(plan.steps.len(), 1, "expected 1 fused down step");
    assert_eq!(plan.steps[0].rule, "shared_down_scaled_batched_cuda");

    let mut rng = Noise(c.seed);
    let x_raw: Vec<f32> = (0..(c.m * c.k) as usize)
        .map(|_| rng.draw() * c.scale_x)
        .collect();
    let s_raw: Vec<f32> = (0..c.m as usize)
        .map(|_| 0.25 + 0.5 * rng.draw().abs())
        .collect();
    let w_raw: Vec<f32> = (0..(c.n * c.k) as usize)
        .map(|_| rng.draw() * c.scale_w)
        .collect();
    let w_t = Tensor::f32(vec![c.n as usize, c.k as usize], c.form.roundtrip(&w_raw));

    let norm_v = |v: &[f32]| {
        if c.io_bf16 {
            BF16_FORM.roundtrip(v)
        } else {
            v.to_vec()
        }
    };
    let mut ref_ins = vec![
        Tensor::f32(vec![c.m as usize, c.k as usize], norm_v(&x_raw)),
        Tensor::f32(vec![c.m as usize, 1], norm_v(&s_raw)),
    ];
    let mut gpu_ins = vec![
        make_tensor(&x_raw, vec![c.m as usize, c.k as usize], c.io_bf16),
        make_tensor(&s_raw, vec![c.m as usize, 1], c.io_bf16),
    ];
    if c.with_res {
        let r_raw: Vec<f32> = (0..(c.m * c.n) as usize).map(|_| rng.draw()).collect();
        ref_ins.push(Tensor::f32(
            vec![c.m as usize, c.n as usize],
            norm_v(&r_raw),
        ));
        gpu_ins.push(make_tensor(
            &r_raw,
            vec![c.m as usize, c.n as usize],
            c.io_bf16,
        ));
    }

    let ref_out = run(&g_ref, std::slice::from_ref(&w_t), 0, &ref_ins)
        .expect("interp down")
        .remove(0);
    let mut runner = open(plan, &settings).expect("open down");
    runner.load(0, w_t.view()).expect("load w_down");
    let views: Vec<_> = gpu_ins.iter().map(Tensor::view).collect();
    let gpu_out = runner.run(&views).expect("run down").remove(0);
    let tag = format!("down {}x{}x{} {}", c.m, c.n, c.k, c.form.name());
    check_parity(
        &gpu_out, &ref_out, c.form, c.compute, c.io_bf16, c.scale_x, &tag,
    );
}

fn run_round_flags() {
    let Some((settings, base_dev)) = live_cuda() else {
        return;
    };
    let rbf = |v: f32| BF16_FORM.roundtrip(&[v])[0];
    let mut rng = Noise(0x51a7_f1a9);

    // Pinned BF16 intermediate rounding for SwiGLU.
    let g_sw = swiglu_graph(16, 128, false, false, false);
    let pins_bf = Pins::all(BF16_FORM)
        .activations(BF16_FORM)
        .outputs(F32_FORM);
    let dev_sw = base_dev
        .clone()
        .pinned(pins_bf.clone())
        .with_compute(Compute::Exact);
    let plan_sw = lower(&g_sw, 0, &[(Rows, 4)], &dev_sw).expect("lower swiglu flags");
    assert_eq!(plan_sw.steps[0].rule, "shared_swiglu_batched_cuda");
    assert_eq!(last_u32_arg(&plan_sw), 7, "expected gate|up|silu rounding");
    let x_v: Vec<f32> = (0..4 * 128).map(|_| rng.draw() * 0.5).collect();
    let wg_v = BF16_FORM.roundtrip(&(0..16 * 128).map(|_| rng.draw() * 0.25).collect::<Vec<_>>());
    let wu_v = BF16_FORM.roundtrip(&(0..16 * 128).map(|_| rng.draw() * 0.25).collect::<Vec<_>>());
    let mut want_sw = vec![0.0f32; 4 * 16];
    for r in 0..4 {
        for c in 0..16 {
            let mut g_acc = 0.0f32;
            let mut u_acc = 0.0f32;
            for kk in 0..128 {
                let xv = x_v[r * 128 + kk];
                g_acc += xv * wg_v[c * 128 + kk];
                u_acc += xv * wu_v[c * 128 + kk];
            }
            let gr = rbf(g_acc);
            let ur = rbf(u_acc);
            want_sw[r * 16 + c] = rbf(gr / (1.0 + (-gr).exp())) * ur;
        }
    }
    let mut runner = open(plan_sw, &settings).expect("open swiglu flags");
    runner
        .load(0, Tensor::f32(vec![16, 128], wg_v).view())
        .unwrap();
    runner
        .load(1, Tensor::f32(vec![16, 128], wu_v).view())
        .unwrap();
    let got_sw = runner
        .run(&[Tensor::f32(vec![4, 128], x_v.clone()).view()])
        .unwrap()
        .remove(0);
    assert!(max_abs_diff(got_sw.floats().unwrap(), &want_sw) <= 5e-3);

    // Pinned BF16 intermediate rounding for scaled down+residual.
    let mut g_dn = down_graph(32, 128, true, false, false, false, false);
    g_dn.entries[0].inputs[1].ty.dtype = DType::Bf16;
    for node in &mut g_dn.nodes {
        if matches!(node.op, Op::Input { port: 1, .. }) {
            node.ty.dtype = DType::Bf16;
        }
    }
    let dev_dn = base_dev
        .clone()
        .pinned(pins_bf)
        .with_compute(Compute::Exact);
    let plan_dn = lower(&g_dn, 0, &[(Rows, 4)], &dev_dn).expect("lower down flags");
    assert_eq!(plan_dn.steps[0].rule, "shared_down_scaled_batched_cuda");
    assert_eq!(last_u32_arg(&plan_dn), 3, "expected mat|mul rounding");
    let w_v = BF16_FORM.roundtrip(&(0..32 * 128).map(|_| rng.draw() * 0.25).collect::<Vec<_>>());
    let s_v: Vec<f32> = (0..4).map(|i| rbf(0.3 + 0.1 * i as f32)).collect();
    let r_v: Vec<f32> = (0..4 * 32).map(|_| rng.draw() * 0.5).collect();
    let mut want_dn = vec![0.0f32; 4 * 32];
    for r in 0..4 {
        for c in 0..32 {
            let mut acc = 0.0f32;
            for kk in 0..128 {
                acc += x_v[r * 128 + kk] * w_v[c * 128 + kk];
            }
            want_dn[r * 32 + c] = rbf(rbf(acc) * s_v[r]) + r_v[r * 32 + c];
        }
    }
    let mut r_dn = open(plan_dn, &settings).expect("open down flags");
    r_dn.load(0, Tensor::f32(vec![32, 128], w_v).view())
        .unwrap();
    let got_dn = r_dn
        .run(&[
            Tensor::f32(vec![4, 128], x_v).view(),
            make_tensor(&s_v, vec![4, 1], true).view(),
            Tensor::f32(vec![4, 32], r_v).view(),
        ])
        .unwrap()
        .remove(0);
    assert!(max_abs_diff(got_dn.floats().unwrap(), &want_dn) <= 5e-3);
}

fn assert_no_rule(g: &Graph, rows: u64, dev: &Device, rule: &str) {
    let plan = lower(g, 0, &[(Rows, rows)], dev).unwrap();
    assert!(plan.steps.iter().all(|s| s.rule != rule));
}

fn check_rejects() {
    let mxfp8 = named("mxfp8").expect("mxfp8 form");
    let plat = cuda_plat("sm_120");
    let dev_bf = Device::default()
        .on(plat.clone())
        .pinned(Pins::all(BF16_FORM))
        .with_compute(Compute::Bf16);
    let dev_mx = Device::default()
        .on(plat.clone())
        .pinned(Pins::all(mxfp8))
        .with_compute(Compute::Bf16);
    let dev_mx_ex = Device::default()
        .on(plat)
        .pinned(Pins::all(mxfp8))
        .with_compute(Compute::Exact);
    let sw = "shared_swiglu_batched_cuda";
    let dn = "shared_down_scaled_batched_cuda";
    let g_sw = swiglu_graph(640, 2560, false, false, false);
    let g_dn = down_graph(2560, 640, true, false, false, false, false);

    // Rows=1, above MAX_M / MAX_M_DOWN_BF, and Exact MXFP8 reject.
    for (g, rows, dev, rule) in [
        (&g_sw, 1, &dev_mx, sw),
        (&g_dn, 1, &dev_bf, dn),
        (&g_sw, 33, &dev_mx, sw),
        (&g_dn, 33, &dev_mx, dn),
        (&g_dn, 17, &dev_bf, dn),
        (&g_sw, 8, &dev_mx_ex, sw),
        (&g_dn, 8, &dev_mx_ex, dn),
    ] {
        assert_no_rule(g, rows, dev, rule);
    }

    // Unaligned N/K, shared intermediates, and bad expands reject.
    for (g, dev, rule) in [
        (swiglu_graph(12, 128, false, false, false), &dev_bf, sw),
        (swiglu_graph(16, 96, false, false, false), &dev_mx, sw),
        (swiglu_graph(64, 128, false, true, false), &dev_bf, sw),
        (bad_axis_graph(64, 128, false), &dev_bf, dn),
        (bad_axis_graph(64, 128, true), &dev_bf, dn),
        (exposed_expand_graph(64, 128), &dev_bf, dn),
    ] {
        assert_no_rule(&g, 4, dev, rule);
    }

    let p_shd = lower(
        &down_graph(64, 128, true, false, false, true, false),
        0,
        &[(Rows, 4)],
        &dev_bf,
    )
    .unwrap();
    assert!(p_shd.steps.iter().all(|s| {
        !s.kernel
            .name()
            .contains("shared_down_scaled_add_batched_cuda")
    }));
}

fn sw_case(
    dims: (u64, u64, u64),
    form: &'static dyn Stored,
    compute: Compute,
    io_bf16: bool,
    swap_mul: bool,
    seed: u64,
) -> SwigluCase {
    SwigluCase {
        m: dims.0,
        n: dims.1,
        k: dims.2,
        form,
        compute,
        io_bf16,
        swap_mul,
        scale_x: 0.5,
        scale_w: 0.25,
        seed,
    }
}

fn dn_case(
    dims: (u64, u64, u64),
    form: &'static dyn Stored,
    compute: Compute,
    io_bf16: bool,
    with_res: bool,
    seed: u64,
) -> DownCase {
    DownCase {
        m: dims.0,
        n: dims.1,
        k: dims.2,
        form,
        compute,
        io_bf16,
        with_res,
        swap_mul: false,
        swap_add: false,
        scale_x: 0.5,
        scale_w: 0.25,
        seed,
    }
}

#[test]
fn swiglu_mxfp8() {
    let mxfp8 = named("mxfp8").expect("mxfp8");
    for (m, n, k, bf, swap, seed) in [
        (4, 640, 2560, false, false, 1),
        (8, 640, 2560, false, true, 2),
        (16, 256, 640, true, false, 3),
        (24, 640, 2560, false, false, 4),
        (32, 640, 640, true, true, 5),
        (2, 8, 128, false, false, 6),
    ] {
        run_swiglu(sw_case((m, n, k), mxfp8, Compute::Bf16, bf, swap, seed));
    }
}

#[test]
fn swiglu_bf16() {
    for (m, n, k, compute, bf, swap, seed) in [
        (4, 640, 2560, Compute::Bf16, false, false, 11),
        (8, 640, 2560, Compute::Exact, false, true, 12),
        (16, 1280, 2560, Compute::Bf16, true, false, 13),
        (32, 16, 192, Compute::Exact, false, false, 14),
    ] {
        run_swiglu(sw_case((m, n, k), BF16_FORM, compute, bf, swap, seed));
    }
}

#[test]
fn down_bf16() {
    for (m, n, k, compute, bf, res, swap_mul, swap_add, seed) in [
        (4, 2560, 640, Compute::Bf16, false, true, false, false, 21),
        (8, 2560, 640, Compute::Exact, false, true, true, true, 22),
        (16, 2560, 640, Compute::Bf16, true, false, false, false, 23),
        (16, 32, 192, Compute::Exact, false, true, false, true, 24),
    ] {
        let mut c = dn_case((m, n, k), BF16_FORM, compute, bf, res, seed);
        c.swap_mul = swap_mul;
        c.swap_add = swap_add;
        run_down(c);
    }
}

#[test]
fn down_mxfp8() {
    let mxfp8 = named("mxfp8").expect("mxfp8");
    for (m, n, k, bf, res, seed) in [
        (4, 2560, 640, false, true, 31),
        (8, 2560, 512, false, false, 32),
        (16, 512, 640, true, true, 33),
        (2, 16, 128, false, true, 34),
    ] {
        run_down(dn_case((m, n, k), mxfp8, Compute::Bf16, bf, res, seed));
    }
}

#[test]
fn finite_range() {
    let mxfp8 = named("mxfp8").expect("mxfp8");
    for (form, seed) in [(mxfp8, 41), (BF16_FORM, 42)] {
        let mut c = sw_case((8, 64, 512), form, Compute::Bf16, false, false, seed);
        c.scale_x = 64.0;
        c.scale_w = 64.0;
        run_swiglu(c);
    }
    for (form, compute, seed) in [(mxfp8, Compute::Bf16, 43), (BF16_FORM, Compute::Exact, 44)] {
        let mut c = dn_case((8, 64, 512), form, compute, false, true, seed);
        c.scale_x = 64.0;
        c.scale_w = 64.0;
        run_down(c);
    }
}

#[test]
fn round_flags() {
    run_round_flags();
}

#[test]
fn guards_reject() {
    check_rejects();
}
