//! Verifies fused relative-bias projection in `flash_sunk_metal`.

use tessera_attention as _;
use tessera_kernels as _;
use tessera_metal_attention as _;

use tessera_codegen::kept;
use tessera_graph::DimName::{self, Context, HeadDim, Heads, KvHeads, Rows, Segments, Seqs};
use tessera_graph::{DType, Dim, Graph, PathSeg, Size, TensorType};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM};
use tessera_lower::{Device, Limits, Pins, Plan, Platform, lower};
use tessera_run::{Run, open};
use tessera_run_device::testing::{host, runs};
use tessera_testkit::{Noise, cosine_f32};
use tessera_trace::{EntryKind, Mask, Model, Port, Role};

const METAL: &str = "flash_sunk_metal";
const LAUNCHES: &[&[(u32, u32, u32)]] = &[&[(0, 0, 40)], &[(0, 40, 20), (1, 0, 24)]];

#[derive(Clone, Copy, Debug)]
struct RelCase {
    mask: Mask,
    heads: usize,
    kv_heads: usize,
    width: usize,
    sinks: usize,
    win: usize,
}

fn rel_win() -> DimName {
    DimName::named("RelWin")
}

fn rel_dim() -> DimName {
    DimName::named("RelDim")
}

fn dim(name: DimName, size: Size) -> Dim {
    Dim { name, size }
}

fn m4_pro() -> Platform {
    let mut plat = Platform {
        backend: "metal".into(),
        arch: "apple9".into(),
        name: "Apple M4 Pro".into(),
        units: 20,
        bandwidth: 273e9,
        ..Platform::assumed(Limits::assumed())
    };
    plat.limits.msl_bfloat = true;
    plat
}

fn kernels(plan: &Plan) -> Vec<&'static str> {
    plan.steps.iter().map(|s| s.kernel.name()).collect()
}

fn noise(shape: Vec<usize>, draws: &mut Noise) -> Tensor {
    let n = shape.iter().product();
    Tensor::f32(shape, (0..n).map(|_| draws.draw()).collect())
}

fn sizes(segs: &[(u32, u32, u32)]) -> [(DimName, u64); 3] {
    let rows: u32 = segs.iter().map(|s| s.2).sum();
    [
        (Context, 96),
        (Rows, rows as u64),
        (Segments, segs.len() as u64),
    ]
}

fn fused_rel_graph(c: RelCase) -> Graph {
    let fixed = [
        (Seqs, 2),
        (Heads, c.heads),
        (KvHeads, c.kv_heads),
        (HeadDim, c.width),
        (rel_win(), c.win),
        (rel_dim(), 16),
    ];
    let mut dims = vec![
        dim(Context, Size::Bounded(96)),
        dim(Rows, Size::Bounded(128)),
        dim(Segments, Size::Bounded(4)),
    ];
    dims.extend(fixed.map(|(n, size)| dim(n, Size::Fixed(size as u64))));
    let m = Model::new(dims);
    let sink_shape: tessera_graph::Shape = if c.sinks == 2 {
        [Rows, Heads].into()
    } else {
        [Heads].into()
    };
    let f32_port = |ty| Port {
        role: Role::Tokens,
        ty,
    };
    let u32_ty = TensorType::new([Rows], DType::U32);
    let [q, k, v, slots, positions, sinks, q_rel] = m.entry(
        EntryKind::Step,
        [
            f32_port(TensorType::new([Rows, Heads, HeadDim], DType::F32)),
            f32_port(TensorType::new([Rows, KvHeads, HeadDim], DType::F32)),
            f32_port(TensorType::new([Rows, KvHeads, HeadDim], DType::F32)),
            Port {
                role: Role::Slots,
                ty: u32_ty.clone(),
            },
            Port {
                role: Role::Positions,
                ty: u32_ty,
            },
            f32_port(TensorType::new(sink_shape, DType::F32)),
            f32_port(TensorType::new([Rows, Heads, rel_dim()], DType::F32)),
        ],
    );
    let k_rel = m.weight(
        &[PathSeg::Field("rel_proj".into())],
        TensorType::new([rel_win(), rel_dim()], DType::F32),
    );
    let rel = q_rel.matmul_rows(&k_rel);
    let kept = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
    let (keys, values) = (m.kept(kept.clone()), m.kept(kept));
    let by = [&slots, &positions];
    let (k, v) = (k.append(&keys, by), v.append(&values, by));
    let extra = [(c.sinks > 0).then_some(&sinks), Some(&rel)];
    let out = m.attend_rows_biased(c.mask, 0.125, [&q, &k, &v], by, None, extra);
    m.finish([(Role::Logits, &out)])
}

fn feeds(c: RelCase, segs: &[(u32, u32, u32)], draws: &mut Noise) -> Vec<Tensor> {
    let mut slot = Vec::new();
    let mut pos = Vec::new();
    for &(s, p, len) in segs {
        slot.extend(std::iter::repeat_n(s, len as usize));
        pos.extend(p..p + len);
    }
    let n = slot.len();
    let sink_shape = if c.sinks == 2 {
        vec![n, c.heads]
    } else {
        vec![c.heads]
    };
    vec![
        noise(vec![n, c.heads, c.width], draws),
        noise(vec![n, c.kv_heads, c.width], draws),
        noise(vec![n, c.kv_heads, c.width], draws),
        Tensor::u32(vec![n], slot),
        Tensor::u32(vec![n], pos),
        noise(sink_shape, draws),
        noise(vec![n, c.heads, 16], draws),
    ]
}

#[test]
fn sunk_fuses_rel_proj() {
    let cases = [
        RelCase {
            mask: Mask::Causal,
            heads: 4,
            kv_heads: 2,
            width: 128,
            sinks: 1,
            win: 48,
        },
        RelCase {
            mask: Mask::Back(37),
            heads: 6,
            kv_heads: 2,
            width: 128,
            sinks: 2,
            win: 32,
        },
    ];
    for c in cases {
        let g = fused_rel_graph(c);
        for form in [F32_FORM, BF16_FORM] {
            for kv_form in [F32_FORM, BF16_FORM] {
                let apple = Device::guess(&host())
                    .on(m4_pro())
                    .pinned(Pins::all(form).kept(kv_form));
                let plan = lower(&g, 0, &sizes(LAUNCHES[0]), &apple).unwrap();
                let names = kernels(&plan);
                assert!(
                    names.contains(&METAL),
                    "{c:?} w={} kv={}: {names:?}",
                    form.name(),
                    kv_form.name()
                );
                assert!(
                    !names
                        .iter()
                        .any(|n| n.contains("tiled") || n.contains("lanes")),
                    "rel_proj was not absorbed for {c:?} w={} kv={}: {names:?}",
                    form.name(),
                    kv_form.name()
                );
            }
        }
    }

    let Some(settings) = runs().into_iter().find(|s| {
        let plat = Device::guess(s).platform;
        s.gpu().is_some() && plat.backend == "metal" && plat.limits.msl_bfloat
    }) else {
        return;
    };
    let mut draws = Noise(109);
    for c in cases {
        let g = fused_rel_graph(c);
        for form in [F32_FORM, BF16_FORM] {
            for kv_form in [F32_FORM, BF16_FORM] {
                let raw_w = noise(vec![c.win, 16], &mut draws);
                let w_data = if form.name() == BF16_FORM.name() {
                    BF16_FORM.roundtrip(raw_w.floats().unwrap())
                } else {
                    raw_w.floats().unwrap().to_vec()
                };
                let weights = [Tensor::f32(vec![c.win, 16], w_data)];
                run_rel_launches(
                    Device::guess(&settings),
                    &|p| open(p, &settings).unwrap(),
                    &g,
                    c,
                    &weights,
                    form,
                    kv_form,
                    None,
                    0.9999,
                    &mut draws,
                );
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_rel_launches(
    mut base_device: Device,
    open_plan: &dyn Fn(Plan) -> Box<dyn Run>,
    g: &Graph,
    c: RelCase,
    weights: &[Tensor],
    form: &'static dyn tessera_lower::form::Load,
    kv_form: &'static dyn tessera_lower::form::Load,
    layout: Option<&'static dyn kept::Layout>,
    min_cos: f32,
    draws: &mut Noise,
) {
    base_device = base_device
        .favoring(METAL)
        .pinned(Pins::all(form).kept(kv_form));
    if let Some(l) = layout {
        base_device.kept = l;
    }
    let (mut store, mut runner): (Store, Option<Box<dyn Run>>) = (Store::default(), None);
    for launch in LAUNCHES {
        let inputs = feeds(c, launch, draws);
        let want = run_kept(g, weights, &mut store, 0, &inputs).unwrap();
        let plan = lower(g, 0, &sizes(launch), &base_device).unwrap();
        assert!(kernels(&plan).contains(&METAL), "{c:?}: {launch:?}");
        let r = match runner.as_mut() {
            Some(r) => {
                r.replan(&plan).unwrap();
                r
            }
            None => {
                let table = plan.table;
                let mut opened = open_plan(plan);
                opened.load(0, weights[0].view()).unwrap();
                if layout.is_some()
                    && let Some(t) = table
                {
                    let ps: Vec<u8> = (0..t.len as u32).rev().flat_map(u32::to_le_bytes).collect();
                    opened.held_mut().upload(t, &ps).unwrap();
                }
                runner.insert(opened)
            }
        };
        let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
        let got = r.run(&views).unwrap().remove(0);
        let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
        assert!(
            cos > min_cos,
            "{c:?} {} {launch:?}: cos {cos}",
            kv_form.name()
        );
    }
}

/// Odd-V NaN propagates through bf16 KV fallback.
#[test]
fn sunk_bf16_odd_nan() {
    let Some(settings) = runs().into_iter().find(|s| s.gpu().is_some()) else {
        return;
    };
    let plat = Device::guess(&settings).platform;
    if plat.backend != "metal" || !plat.limits.msl_bfloat {
        return;
    }
    let c = RelCase {
        mask: Mask::Causal,
        heads: 2,
        kv_heads: 1,
        width: 128,
        sinks: 1,
        win: 32,
    };
    let g = fused_rel_graph(c);
    let n = 64usize;
    let weights = [Tensor::f32(vec![c.win, 16], vec![0.0f32; c.win * 16])];
    let mut v = vec![1.0f32; n * 128];
    v[0] = f32::NAN;
    let inputs = vec![
        Tensor::f32(vec![n, 2, 128], vec![0.0f32; n * 2 * 128]),
        Tensor::f32(vec![n, 1, 128], vec![0.0f32; n * 128]),
        Tensor::f32(vec![n, 1, 128], v),
        Tensor::u32(vec![n], vec![0u32; n]),
        Tensor::u32(vec![n], (0..n as u32).collect()),
        Tensor::f32(vec![2], vec![f32::NEG_INFINITY; 2]),
        Tensor::f32(vec![n, 2, 16], vec![0.0f32; n * 2 * 16]),
    ];
    let want = run_kept(&g, &weights, &mut Store::default(), 0, &inputs).unwrap();
    let run = [(0u32, 0u32, n as u32)];
    let device = Device::guess(&settings)
        .favoring(METAL)
        .pinned(Pins::all(F32_FORM).kept(BF16_FORM));
    let plan = lower(&g, 0, &sizes(&run), &device).unwrap();
    assert!(kernels(&plan).contains(&METAL));
    let mut runner = open(plan, &settings).unwrap();
    runner.load(0, weights[0].view()).unwrap();
    let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
    let got = runner.run(&views).unwrap().remove(0);
    let at = (n - 1) * c.heads * c.width;
    let got_last = &got.floats().unwrap()[at..];
    let want_last = &want[0].floats().unwrap()[at..];
    assert!(got_last[0].is_nan() && want_last[0].is_nan());
    for i in 1..c.width {
        assert!((got_last[i] - want_last[i]).abs() < 2e-2, "col {i}");
    }
}

/// Paged FP8 KV with reversed page table matches interpreter.
#[test]
fn sunk_paged_fp8() {
    let Some(settings) = runs().into_iter().find(|s| {
        let plat = Device::guess(s).platform;
        s.gpu().is_some() && plat.backend == "metal" && plat.limits.msl_bfloat
    }) else {
        return;
    };
    let mut draws = Noise(131);
    let c = RelCase {
        mask: Mask::Causal,
        heads: 4,
        kv_heads: 2,
        width: 128,
        sinks: 1,
        win: 48,
    };
    let g = fused_rel_graph(c);
    let weights = [noise(vec![c.win, 16], &mut draws)];
    run_rel_launches(
        Device::guess(&settings),
        &|p| open(p, &settings).unwrap(),
        &g,
        c,
        &weights,
        F32_FORM,
        FP8_FORM,
        kept::named("paged"),
        0.995,
        &mut draws,
    );
}
