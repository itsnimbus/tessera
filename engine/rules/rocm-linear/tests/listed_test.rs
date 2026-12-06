//! Selection and GPU parity tests for ROCm listed attention.

use tessera_attention as _;
use tessera_cuda_rocm_attention as _;
use tessera_rocm_kernels as _;
use tessera_rocm_linear as _;

use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::{Asked, Platform};
use tessera_graph::DimName::{self, Context, HeadDim, Heads, KvHeads, Picks, Rows, Seqs};
use tessera_graph::{DType, Dim, EntryKind, Graph, Mask, PathSeg, Port, Qsa, Role, TensorType};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, Load as Stored};
use tessera_lower::{Device, Limits, Pins, Source, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::Model;

fn rdna35_plat() -> Platform {
    Platform::new(Asked {
        backend: "rocm",
        arch: "gfx1151".into(),
        name: "gfx1151".into(),
        driver: String::new(),
        limits: Limits {
            group_bytes: 64 << 10,
            ..Limits::assumed()
        },
        units: 40,
        bandwidth: 256e9,
        integrated: true,
        memory: 64 << 30,
    })
}

fn draw_quant(shape: Vec<usize>, rng: &mut Noise, form: &'static dyn Stored) -> Tensor {
    let count: usize = shape.iter().product();
    let mut vals = Vec::with_capacity(count);
    for _ in 0..count {
        vals.push(rng.draw() * 0.4);
    }
    if form.name() != "f32" {
        vals = form.unpack_all(&form.pack(&vals));
    }
    Tensor::f32(shape, vals)
}

fn check_out(got: &[f32], want: &[f32], tol: f32, tag: &str) {
    let cos = cosine_f32(got, want);
    let diff = max_abs_diff(got, want);
    assert!(
        cos > 0.999 && diff < tol,
        "{tag}: cos={cos:.6} diff={diff:.4e} (tol={tol})"
    );
}

fn build_listed_graph(seqs: u64, ctx: u64, picks: u64, qsa_budget: Option<u32>) -> Graph {
    let (ih, id, bd) = (
        DimName::named("IndexH"),
        DimName::named("IndexD"),
        DimName::named("IndexB"),
    );
    let mut dims = vec![
        Dim::fixed(Seqs, seqs),
        Dim::bounded(Context, ctx),
        Dim::bounded(Rows, 64),
        Dim::fixed(Heads, 16),
        Dim::fixed(KvHeads, 2),
        Dim::fixed(HeadDim, 256),
    ];
    let mut ports = vec![
        Port {
            role: Role::Tokens,
            ty: TensorType::new([Rows, Heads, HeadDim], DType::F32),
        },
        Port {
            role: Role::Tokens,
            ty: TensorType::new([Rows, KvHeads, HeadDim], DType::F32),
        },
        Port {
            role: Role::Tokens,
            ty: TensorType::new([Rows, KvHeads, HeadDim], DType::F32),
        },
        Port {
            role: Role::Slots,
            ty: TensorType::new([Rows], DType::U32),
        },
        Port {
            role: Role::Positions,
            ty: TensorType::new([Rows], DType::U32),
        },
    ];
    if qsa_budget.is_some() {
        dims.extend([Dim::fixed(ih, 4), Dim::fixed(id, 128), Dim::fixed(bd, 32)]);
        ports.extend([
            Port {
                role: Role::Tokens,
                ty: TensorType::new([Rows, ih, id], DType::F32),
            },
            Port {
                role: Role::Tokens,
                ty: TensorType::new([Rows, id], DType::F32),
            },
        ]);
    } else {
        dims.push(Dim::fixed(Picks, picks));
        ports.push(Port {
            role: Role::Picks,
            ty: TensorType::new([Rows, Picks], DType::U32),
        });
    }
    let m = Model::new(dims);
    let e = m.entry_many(EntryKind::Step, &ports);
    let by = [&e[3], &e[4]];
    let kept_kv = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
    let ka = e[1].append(&m.kept(kept_kv.clone()), by);
    let va = e[2].append(&m.kept(kept_kv), by);
    let ids = if let Some(budget) = qsa_budget {
        let kn = m.weight(
            &[PathSeg::Field("kn".into())],
            TensorType::new([id], DType::F32),
        );
        let ik = e[6].append(
            &m.kept(TensorType::new([Seqs, Context, id], DType::F32)),
            by,
        );
        let bk = m.kept(TensorType::new([Seqs, Context, bd], DType::F32));
        let op = Qsa {
            compress: 4,
            budget,
            rotary: 64,
            theta: 1e4,
            eps: 1e-6,
            ragged: false,
            mrope: None,
            block_cache: None,
        };
        m.qsa_rows_mrope_cached(op, [&e[5], &ik, &kn], by, None, &bk)
    } else {
        e[5].clone()
    };
    let out = m.attend_rows(
        Mask::Causal,
        256.0f32.sqrt().recip(),
        [&e[0], &ka, &va],
        by,
        Some(&ids),
    );
    m.finish([(Role::Logits, &out)])
}

fn find_listed_entry(plan: &tessera_lower::Plan) -> &str {
    let step = plan
        .steps
        .iter()
        .find(|s| s.rule == "listed_gqa_rocm")
        .expect("missing listed_gqa_rocm");
    let Source::Fixed { entry, .. } = step.kernel.source() else {
        panic!("listed_gqa_rocm not a fixed source");
    };
    entry
}

#[test]
fn rocm_listed_selection() {
    let plat = rdna35_plat();
    let plain = build_listed_graph(2, 256, 96, None);
    let qsa = build_listed_graph(2, 160, 0, Some(32));
    for (kv_form, suffix) in [(F32_FORM, "f32"), (BF16_FORM, "bf16"), (FP8_FORM, "fp8")] {
        let dev = Device::default()
            .on(plat.clone())
            .pinned(Pins::default().kept(kv_form));
        let p_plain = lower(&plain, 0, &[(Context, 160), (Rows, 24)], &dev).unwrap();
        assert_eq!(
            find_listed_entry(&p_plain),
            format!("rocm_listed_gqa_256_{suffix}")
        );
        let p_grp = lower(&qsa, 0, &[(Context, 160), (Rows, 24)], &dev).unwrap();
        assert_eq!(
            find_listed_entry(&p_grp),
            format!("rocm_listed_grp_256_{suffix}")
        );
        let mut dev_off = dev;
        dev_off
            .knobs
            .parse("listed_gqa_rocm:grp_max_ratio=0")
            .unwrap();
        let p_off = lower(&qsa, 0, &[(Context, 160), (Rows, 24)], &dev_off).unwrap();
        assert_eq!(
            find_listed_entry(&p_off),
            format!("rocm_listed_gqa_256_{suffix}")
        );
    }
}

#[test]
fn rocm_listed_parity() {
    let Some(settings) = (picked() == Some(Backend::Rocm))
        .then(|| runs().into_iter().find(|s| s.gpu() == Some(Backend::Rocm)))
        .flatten()
    else {
        return;
    };
    let g = build_listed_graph(2, 256, 96, None);
    let probe = lower(
        &g,
        0,
        &[(Context, 160), (Rows, 24)],
        &Device::guess(&settings),
    )
    .unwrap();
    let live = open(probe, &settings).unwrap().platform();
    let mut rng = Noise(0x95A0_E256);
    for (kv_form, tol) in [(F32_FORM, 3e-2f32), (BF16_FORM, 4e-2), (FP8_FORM, 8e-2)] {
        let dev = Device::default()
            .on(live.clone())
            .pinned(Pins::default().kept(kv_form));
        let plan = lower(&g, 0, &[(Context, 160), (Rows, 24)], &dev).unwrap();
        assert!(find_listed_entry(&plan).starts_with("rocm_listed_gqa_256_"));
        let mut runner = open(plan, &settings).unwrap();
        let mut store = Store::default();
        for step in 0..5usize {
            let rows = 24usize;
            let slots: Vec<u32> = (0..rows).map(|r| (r % 2) as u32).collect();
            let pos: Vec<u32> = (0..rows).map(|r| (step * 12 + r / 2) as u32).collect();
            let mut ids = vec![u32::MAX; rows * 96];
            for r in 0..rows {
                let cur = pos[r] as usize;
                let count = (cur + 1).min(96);
                for p in 0..count {
                    ids[r * 96 + p] = (cur + 1 - count + p) as u32;
                }
            }
            let inputs = [
                draw_quant(vec![rows, 16, 256], &mut rng, F32_FORM),
                draw_quant(vec![rows, 2, 256], &mut rng, kv_form),
                draw_quant(vec![rows, 2, 256], &mut rng, kv_form),
                Tensor::u32(vec![rows], slots),
                Tensor::u32(vec![rows], pos),
                Tensor::u32(vec![rows, 96], ids),
            ];
            let want = run_kept(&g, &[], &mut store, 0, &inputs).unwrap();
            let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
            let got = runner.run(&views).unwrap().remove(0);
            let tag = format!("listed gqa kv={} step={step}", kv_form.name());
            check_out(got.floats().unwrap(), want[0].floats().unwrap(), tol, &tag);
        }
    }
}

#[test]
fn rocm_listed_grp_parity() {
    let Some(settings) = (picked() == Some(Backend::Rocm))
        .then(|| runs().into_iter().find(|s| s.gpu() == Some(Backend::Rocm)))
        .flatten()
    else {
        return;
    };
    let g = build_listed_graph(2, 160, 0, Some(32));
    let probe = lower(
        &g,
        0,
        &[(Context, 160), (Rows, 20)],
        &Device::guess(&settings),
    )
    .unwrap();
    let live = open(probe, &settings).unwrap().platform();
    let mut rng = Noise(0x95A0_6256);
    let kn_t = draw_quant(vec![128], &mut rng, F32_FORM);
    for (kv_form, tol) in [(F32_FORM, 3e-2f32), (BF16_FORM, 4e-2), (FP8_FORM, 8e-2)] {
        let dev = Device::default()
            .on(live.clone())
            .pinned(Pins::default().kept(kv_form));
        for interleaved in [false, true] {
            let plan = lower(&g, 0, &[(Context, 160), (Rows, 20)], &dev).unwrap();
            assert!(find_listed_entry(&plan).starts_with("rocm_listed_grp_256_"));
            let mut runner = open(plan, &settings).unwrap();
            runner.load(0, kn_t.view()).unwrap();
            let mut store = Store::default();
            for step in 0..4usize {
                let rows = 20usize;
                let (slots, pos): (Vec<u32>, Vec<u32>) = if interleaved {
                    (
                        (0..rows).map(|r| (r % 2) as u32).collect(),
                        (0..rows).map(|r| (step * 10 + r / 2) as u32).collect(),
                    )
                } else {
                    (
                        vec![0u32; rows],
                        (0..rows).map(|r| (step * rows + r) as u32).collect(),
                    )
                };
                let inputs = [
                    draw_quant(vec![rows, 16, 256], &mut rng, F32_FORM),
                    draw_quant(vec![rows, 2, 256], &mut rng, kv_form),
                    draw_quant(vec![rows, 2, 256], &mut rng, kv_form),
                    Tensor::u32(vec![rows], slots),
                    Tensor::u32(vec![rows], pos),
                    draw_quant(vec![rows, 4, 128], &mut rng, F32_FORM),
                    draw_quant(vec![rows, 128], &mut rng, kv_form),
                ];
                let want =
                    run_kept(&g, std::slice::from_ref(&kn_t), &mut store, 0, &inputs).unwrap();
                let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
                let got = runner.run(&views).unwrap().remove(0);
                let tag = format!(
                    "listed grp kv={} inter={interleaved} step={step}",
                    kv_form.name()
                );
                check_out(got.floats().unwrap(), want[0].floats().unwrap(), tol, &tag);
            }
        }
    }
}
