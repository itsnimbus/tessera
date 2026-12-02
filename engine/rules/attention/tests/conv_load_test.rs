//! Analytical load model and Spark selection checks for ragged conv.

use tessera_attention as _;
use tessera_kernels as _;

use tessera_gpukit::backend::{Backend as GpuBackend, picked};
use tessera_graph::DimName::{self, Hidden, Rows, Seqs};
use tessera_graph::{Act, DType, Dim, DimExpr, Graph, TensorType};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Backend, Device, Limits, PEEK, Pins, Platform, Shape, Source, lower};
use tessera_run::open;
use tessera_run_device::testing::{host, runs};
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{EntryKind, Model, Port, Role};

const RULE: &str = "conv_span";

fn spark_dev() -> Device {
    let p = Platform {
        backend: "cuda".into(),
        arch: "sm_121".into(),
        units: 48,
        bandwidth: 273e9,
        ..Platform::assumed(Limits::assumed())
    };
    Device::guess(&host()).on(p)
}

fn with_knobs(base: &Device, specs: &[&str]) -> Device {
    let mut dev = base.clone();
    for spec in specs {
        dev.knobs.parse(spec).unwrap();
    }
    dev
}

fn port(role: Role, shape: Vec<DimExpr>, dtype: DType) -> Port {
    Port {
        role,
        ty: TensorType::new(shape, dtype),
    }
}

fn dynamic_conv_graph(width: u64, max_rows: u64, taps: u64) -> Graph {
    let dims = vec![
        Dim::bounded(Seqs, 4),
        Dim::bounded(Rows, max_rows),
        Dim::fixed(Hidden, width),
    ];
    let m = Model::new(dims);
    let (r, h, t): (DimExpr, DimExpr, DimExpr) = (Rows.into(), Hidden.into(), taps.into());
    let tok = port(Role::Tokens, vec![r.clone(), h.clone()], DType::F32);
    let w_p = port(Role::Tokens, vec![r.clone(), h.clone(), t], DType::F32);
    let (sp, pp) = (
        port(Role::Slots, vec![r.clone()], DType::U32),
        port(Role::Positions, vec![r], DType::U32),
    );
    let [x, w, s, p, res] = m.entry(EntryKind::Step, [tok.clone(), w_p, sp, pp, tok]);
    let st = TensorType::new(vec![Seqs.into(), (taps - 1).into(), h], DType::F32);
    let y = x.conv_rows_dynamic(&w, 1, &m.kept(st), [&s, &p]);
    let out = res.add(&x.add(&y).scale(5f32.sqrt().recip()));
    m.finish([(Role::Logits, &out)])
}

#[test]
fn spark_conv_selection() {
    let g = dynamic_conv_graph(1024, 2048, 4);
    let plan = lower(&g, 0, &[(Seqs, 4), (Rows, 2048)], &spark_dev()).unwrap();
    assert!(
        plan.steps
            .iter()
            .any(|s| s.kernel.name() == "conv_span_cuda")
    );
}

#[test]
fn conv_commit_load_distinct() {
    let g = dynamic_conv_graph(1024, 2048, 4);
    let dev = Device::guess(&host()).favoring(RULE);
    let plan = lower(&g, 0, &[(Seqs, 4), (Rows, 2048), (PEEK, 1)], &dev).unwrap();
    let peek = &plan
        .steps
        .iter()
        .find(|s| s.kernel.name() == RULE)
        .expect("peek")
        .kernel;
    let commit = peek.commit().expect("commit");
    assert_ne!(peek.load_key(), commit.load_key());
    let (pl, cl) = (peek.load(0).unwrap(), commit.load(0).unwrap());
    let (sb, mb) = ((4 * 4 * 3 * 1024) as f64, (8 * 2048) as f64);
    assert_eq!(
        (pl.threads, pl.reads.len(), cl.threads),
        (2048 * 1024, 3, 4 * 1024)
    );
    assert!(pl.written > sb && pl.trip.float > 0.0);
    assert_eq!(
        (cl.reads, cl.written, cl.trip.float),
        (vec![sb, mb], sb, 0.0)
    );
}

fn cuda_src(src: Source) -> (&'static str, &'static str) {
    let Source::Fixed { entry, text, .. } = src else {
        panic!("expected fixed cuda source")
    };
    (entry, text[Backend::Cuda])
}

macro_rules! cuda_settings {
    () => {{
        let ok = picked() == Some(GpuBackend::Cuda);
        ok.then(|| {
            runs()
                .into_iter()
                .find(|s| s.gpu() == Some(GpuBackend::Cuda))
        })
        .flatten()
    }};
}

#[test]
fn conv_knobs_lower() {
    let base = spark_dev();
    let (gs, gsh) = (
        dynamic_conv_graph(1024, 2048, 4),
        dynamic_conv_graph(1024, 32, 4),
    );
    let step = |g: &Graph, rows: u64, specs: &[&str], nm: &str| {
        let d = with_knobs(&base, specs);
        lower(g, 0, &[(Seqs, 4), (Rows, rows)], &d)
            .unwrap()
            .steps
            .into_iter()
            .find(|s| s.kernel.name() == nm)
    };
    let src = |g, r, sp, nm| cuda_src(step(g, r, sp, nm).unwrap().kernel.source());
    let b = step(&gs, 2048, &[], "conv_span_cuda").unwrap();
    let (be, bt) = cuda_src(b.kernel.source());
    assert!(be == "cc_span64_f32_d" && !bt.lines().take(5).any(|l| l.starts_with("#define CC_")));

    let sp = [
        "conv_span_cuda:warps=4",
        "conv_span_cuda:rtile=32",
        "conv_span_cuda:min_blocks=4",
    ];
    let t = step(&gs, 2048, &sp, "conv_span_cuda").unwrap();
    let (te, tt) = cuda_src(t.kernel.source());
    assert_ne!(b.kernel.load_key(), t.kernel.load_key());
    assert_eq!(te, "cc_span64_f32_d_w4_r32");
    for d in [
        "#define CC_SPAN_CUSTOM 1",
        "#define CC_SPAN_WARPS 4",
        "#define CC_SPAN_RTILE 32",
        "#define CC_SPAN_BLK 4",
    ] {
        assert!(tt.contains(d));
    }
    let launches = t.kernel.launches(&t);
    assert_eq!(launches.len(), 2);
    assert!(matches!(
        launches[0].shape,
        Shape::Grid { threads: 128, .. }
    ));

    // Custom rtile isolates entry. High warps cap blocks. Impossible declines.
    let (re, _) = src(&gs, 2048, &["conv_span_cuda:rtile=32"], "conv_span_cuda");
    assert_eq!(re, "cc_span64_f32_d_w2_r32");
    let (we, wt) = src(&gs, 2048, &["conv_span_cuda:warps=16"], "conv_span_cuda");
    assert_eq!(we, "cc_span64_f32_d_w16_r16");
    assert!(wt.contains("#define CC_SPAN_BLK 2"));
    let bad = &["conv_span_cuda:warps=16", "conv_span_cuda:min_blocks=16"];
    assert!(step(&gs, 2048, bad, "conv_span_cuda").is_none());

    // Short batches respect span_rows and conv_rows_cuda:min_blocks.
    let (_, rwt) = src(&gsh, 32, &["conv_rows_cuda:min_blocks=4"], "conv_rows_cuda");
    assert!(rwt.contains("#define CC_ROWS_BLK 4"));
    assert!(step(&gsh, 32, &["conv_span_cuda:span_rows=16"], "conv_span_cuda").is_some());
}

fn static_conv_graph(width: u64, taps: u64, mode: u8) -> Graph {
    let dims = vec![
        Dim::bounded(Seqs, 4),
        Dim::bounded(Rows, 512),
        Dim::fixed(Hidden, width),
    ];
    let m = Model::new(dims);
    let (r, h): (DimExpr, DimExpr) = (Rows.into(), Hidden.into());
    let st = TensorType::new(vec![Seqs.into(), (taps - 1).into(), h.clone()], DType::F32);
    let (r2, w2, r1) = (
        vec![r.clone(), h.clone()],
        vec![h, taps.into()],
        vec![r.clone()],
    );
    let p_x = port(Role::Tokens, r2, DType::F32);
    let p_w = port(Role::Tokens, w2, DType::F32);
    let p_s = port(Role::Slots, r1.clone(), DType::U32);
    let p_p = port(Role::Positions, r1.clone(), DType::U32);
    if mode == 0 {
        let [x, w, s, p] = m.entry(EntryKind::Step, [p_x, p_w, p_s, p_p]);
        let y = x.conv_rows_dynamic(&w, 1, &m.kept(st), [&s, &p]);
        return m.finish([(Role::Logits, &y)]);
    }
    let r3 = vec![r, 4u64.into(), (width / 4).into()];
    let p_res = port(Role::Tokens, r3.clone(), DType::F32);
    let p_id = port(Role::Tokens, r1, DType::U32);
    let [x, w, s, p, res, id] = m.entry(EntryKind::Step, [p_x, p_w, p_s, p_p, p_res, p_id]);
    let y = x
        .scale(1.0)
        .conv_rows_dynamic(&w, 1, &m.kept(st), [&s, &p])
        .act(Act::Silu);
    // Identity gather keeps output BF16 without fusing Row ops.
    let out = if mode == 2 {
        res.scale(1.0).add(&y.reshape(r3)).gather(&id)
    } else {
        y.gather(&id)
    };
    m.finish([(Role::Logits, &out)])
}

fn feeds(at: &[(u32, u32)], width: usize, taps: usize, extra: bool, d: &mut Noise) -> Vec<Tensor> {
    let n = at.len();
    let f = |sh: Vec<usize>, d: &mut Noise| {
        let vals = (0..sh.iter().product()).map(|_| d.draw()).collect();
        Tensor::f32(sh, vals)
    };
    let sl = Tensor::u32(vec![n], at.iter().map(|&(s, _)| s).collect());
    let po = Tensor::u32(vec![n], at.iter().map(|&(_, p)| p).collect());
    let mut v = vec![f(vec![n, width], d), f(vec![width, taps], d), sl, po];
    if extra {
        v.push(f(vec![n, 4, width / 4], d));
        v.push(Tensor::u32(vec![n], (0..n as u32).collect()));
    }
    v
}

fn sizes(rows: usize) -> [(DimName, u64); 2] {
    [(Seqs, 4), (Rows, rows as u64)]
}
fn run_of(s: u32, start: u32, n: usize) -> Vec<(u32, u32)> {
    (0..n).map(|i| (s, start + i as u32)).collect()
}
fn interleaved(n: usize) -> Vec<(u32, u32)> {
    (0..n).map(|i| ((i % 2) as u32, (i / 2) as u32)).collect()
}

#[test]
fn conv_knobs_bf16_parity() {
    let f32_dev = spark_dev();
    let bf16_dev = f32_dev
        .clone()
        .pinned(Pins::default().activations(BF16_FORM));
    // BF16 IO and post>=3 use _io entries for override isolation.
    for (mode, rows, dev, want) in [
        (1, 80u64, &f32_dev, "cc_span64_f32_s_io"),
        (2, 80, &bf16_dev, "cc_span64_f32_s_io"),
        (1, 16, &bf16_dev, "cc_rows32_f32_s_io"),
        (2, 16, &f32_dev, "cc_rows32_f32_s_io"),
    ] {
        let plan = lower(
            &static_conv_graph(256, 4, mode),
            0,
            &[(Seqs, 4), (Rows, rows)],
            dev,
        )
        .unwrap();
        let st = plan
            .steps
            .iter()
            .find(|s| s.kernel.name().starts_with("conv_"))
            .unwrap();
        let (e, t) = cuda_src(st.kernel.source());
        assert_eq!(e, want);
        assert!(t.contains("#define CC_IO_ABI 1"));
    }
    // Commit twin uses cc_commit32_io for BF16 x, cc_commit32 for F32.
    let g_silu = static_conv_graph(256, 4, 1);
    for (dev, want) in [(&f32_dev, "cc_commit32"), (&bf16_dev, "cc_commit32_io")] {
        let plan = lower(&g_silu, 0, &[(Seqs, 4), (Rows, 16), (PEEK, 1)], dev).unwrap();
        let st = plan
            .steps
            .iter()
            .find(|s| s.kernel.name() == "conv_rows_cuda")
            .unwrap();
        assert_eq!(cuda_src(st.kernel.commit().unwrap().source()).0, want);
    }

    let Some(settings) = cuda_settings!() else {
        return;
    };
    let s0 = [
        "conv_span_cuda:warps=1",
        "conv_span_cuda:rtile=64",
        "conv_span_cuda:min_blocks=4",
    ];
    let s1 = [
        "conv_span_cuda:warps=4",
        "conv_span_cuda:rtile=32",
        "conv_span_cuda:min_blocks=4",
    ];
    let s2 = ["conv_span_cuda:span_rows=16", "conv_rows_cuda:min_blocks=4"];
    let cases = [
        (&s0[..], 0u8, false, interleaved(80), run_of(0, 40, 80)),
        (&s1[..], 0, false, interleaved(96), run_of(1, 48, 80)),
        (&s2[..], 0, false, run_of(0, 0, 24), run_of(0, 24, 12)),
        (&[][..], 1, false, interleaved(80), run_of(0, 40, 80)),
        (&[][..], 1, true, interleaved(80), run_of(0, 40, 80)),
        (&[][..], 2, true, interleaved(80), run_of(1, 40, 80)),
        (&[][..], 2, true, run_of(0, 0, 16), run_of(0, 16, 16)),
    ];
    for (specs, mode, bf16, s1, s2) in &cases {
        let g = static_conv_graph(256, 4, *mode);
        let mut dev = with_knobs(&Device::guess(&settings), specs);
        if *bf16 {
            dev = dev.pinned(Pins::default().activations(BF16_FORM));
        }
        let tol = if *bf16 { 5e-2 } else { 1e-4 };
        let mut d = Noise(0xC047_A00B ^ u64::from(*mode));
        let mut store = Store::default();
        let (in1, in2) = (
            feeds(s1, 256, 4, *mode > 0, &mut d),
            feeds(s2, 256, 4, *mode > 0, &mut d),
        );
        let mut runner = open(lower(&g, 0, &sizes(s1.len()), &dev).unwrap(), &settings).unwrap();
        for (i, (s, inp)) in [(s1, &in1), (s2, &in2)].into_iter().enumerate() {
            if i == 1 {
                runner
                    .replan(&lower(&g, 0, &sizes(s.len()), &dev).unwrap())
                    .unwrap();
            }
            let want = run_kept(&g, &[], &mut store, 0, inp).unwrap();
            let views: Vec<_> = inp.iter().map(Tensor::view).collect();
            let off = max_abs_diff(
                runner.run(&views).unwrap()[0].floats().unwrap(),
                want[0].floats().unwrap(),
            );
            assert!(off < tol, "mode={mode} bf16={bf16} step={i} off={off:e}");
        }
    }
}

#[test]
fn conv_bf16_intermediate_cancel() {
    let Some(settings) = cuda_settings!() else {
        return;
    };
    let dev = Device::guess(&settings).pinned(Pins::default().activations(BF16_FORM));
    let silu1 = BF16_FORM.roundtrip(&[1.0 / (1.0 + (-1.0f32).exp())])[0];
    assert_eq!(silu1, 0.73046875);
    let sc = BF16_FORM.roundtrip(&[5f32.sqrt().recip()])[0];
    let run_zero = |g: &Graph, rows: usize, inp: &[Tensor]| {
        let plan = lower(g, 0, &sizes(rows), &dev).unwrap();
        assert!(
            plan.steps
                .iter()
                .any(|s| s.kernel.name().starts_with("conv_"))
        );
        let mut r = open(plan, &settings).unwrap();
        let views: Vec<_> = inp.iter().map(Tensor::view).collect();
        let out = r.run(&views).unwrap().remove(0);
        assert_eq!(
            max_abs_diff(out.floats().unwrap(), &vec![0.0; rows * 16]),
            0.0
        );
    };
    for rows in [8usize, 80] {
        let slots = Tensor::u32(vec![rows], vec![0; rows]);
        let pos = Tensor::u32(vec![rows], (0..rows as u32).collect());
        let tap = |n: usize, v: f32| {
            (0..n * 4)
                .map(|i| if i % 4 == 3 { v } else { 0.0 })
                .collect()
        };
        // post == 3: bf16(silu(1.0))=0.73046875 + (-0.73046875) == 0.0
        let in3 = [
            Tensor::f32(vec![rows, 16], vec![1.0; rows * 16]),
            Tensor::f32(vec![16, 4], tap(16, 1.0)),
            slots.clone(),
            pos.clone(),
            Tensor::f32(vec![rows, 4, 4], vec![-silu1; rows * 16]),
            Tensor::u32(vec![rows], (0..rows as u32).collect()),
        ];
        run_zero(&static_conv_graph(16, 4, 2), rows, &in3);
        // post == 2: bf16(x+2^-9)=1.0 -> bf16(*scale)=sc -> +(-sc)==0.0
        let in2 = [
            Tensor::f32(vec![rows, 16], vec![1.0; rows * 16]),
            Tensor::f32(vec![rows, 16, 4], tap(rows * 16, 1.0 / 512.0)),
            slots,
            pos,
            Tensor::f32(vec![rows, 16], vec![-sc; rows * 16]),
        ];
        run_zero(&dynamic_conv_graph(16, 128, 4), rows, &in2);
    }
}

#[test]
fn conv_span_knobs() {
    let g = dynamic_conv_graph(64, 64, 4);
    let base = Device::guess(&host()).favoring(RULE);
    let has = |d: &Device, rows: u64| {
        let plan = lower(&g, 0, &[(Seqs, 2), (Rows, rows)], d).unwrap();
        plan.steps.iter().any(|s| s.kernel.name() == RULE)
    };
    let on_arch = |d: &Device, a: &str| {
        d.clone().on(Platform {
            arch: a.into(),
            ..Platform::assumed(Limits::assumed())
        })
    };
    let scoped = with_knobs(&base, &["conv_span:span_rows=8,rows=16..16"]);
    let sm121 = with_knobs(
        &on_arch(&base, "sm_121a"),
        &["conv_span:span_rows=8,chip=sm_121a"],
    );
    let sm90 = on_arch(&sm121, "sm_90");
    let sm90_on = with_knobs(&sm90, &["conv_span:span_rows=8,chip=sm_90"]);
    for (dev, rows, want) in [
        (&base, 16, false),
        (&base, 48, true),
        (&with_knobs(&base, &["conv_span:span_rows=8"]), 16, true),
        (&with_knobs(&base, &["conv_span:span_rows=64"]), 48, false),
        (&scoped, 16, true),
        (&scoped, 24, false),
        (&sm121, 16, true),
        (&sm90, 16, false),
        (&sm90_on, 16, true),
    ] {
        assert_eq!(has(dev, rows), want);
    }
    let mut bad = base;
    for flag in ["conv_span:span_rows=0", "conv_span:span_rows=257"] {
        assert!(bad.knobs.parse(flag).is_err(), "{flag} must fail");
    }
}
