//! Selection and CUDA parity tests for `cuda_kfly_meld`.

use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::Platform;
use tessera_graph::{Bf16, DType, DimName::Rows, Graph, PathSeg};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Device, Limits, Pins, lower};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::{Dim, DimExpr, EntryKind, Model, Port, Role, TensorType};

fn graph(meld_w: u64, tail: u64, l3: bool, sign: bool, dt: DType) -> Graph {
    let total = meld_w + tail;
    let m = Model::new(vec![Dim::bounded(Rows, u64::MAX)]);
    let w =
        |n: &str, d: Vec<DimExpr>| m.weight(&[PathSeg::Field(n.into())], TensorType::new(d, dt));
    let (s, h) = (
        w("in_signs", vec![meld_w.into()]),
        w("h128", vec![128u64.into(), 128u64.into()]),
    );
    let sw_t = l3.then(|| w("swap_table", vec![16u64.into(), 1u64.into()]));
    let sg_t = (l3 && sign).then(|| w("sign_table", vec![16u64.into(), meld_w.into()]));
    let p = |r, d: Vec<DimExpr>, t| Port {
        role: r,
        ty: TensorType::new(d, t),
    };
    let (x, ids) = if l3 {
        let [x, i] = m.entry(
            EntryKind::Step,
            [
                p(Role::Taps, vec![Rows.into(), total.into()], dt),
                p(Role::Tokens, vec![Rows.into(), 8u64.into()], DType::U32),
            ],
        );
        (x, Some(i))
    } else {
        let [x] = m.entry(
            EntryKind::Step,
            [p(Role::Taps, vec![Rows.into(), total.into()], dt)],
        );
        (x, None)
    };
    let lat = if tail > 0 {
        x.slice(1, 0u64, meld_w)
    } else {
        x.clone()
    };
    let rxb: DimExpr = DimExpr::Dim(Rows) * (meld_w / 128);
    let lh = lat
        .mul(&s)
        .reshape(vec![rxb, 128u64.into()])
        .matmul_rows(&h)
        .reshape(vec![Rows.into(), meld_w.into()]);
    let lm = if let Some(ids) = ids.as_ref() {
        let half = meld_w / 2;
        let sw = lh.slice(1, half, half).concat(&lh.slice(1, 0u64, half));
        let sp = sw_t
            .unwrap()
            .gather(ids)
            .slice(1, 0u64, 1u64)
            .reshape(vec![Rows.into(), 1u64.into()])
            .expand(1, meld_w);
        let mix = sw.add(&lh.scale(-1.0)).mul(&sp).add(&lh);
        match sg_t {
            Some(st) => mix.mul(
                &st.gather(ids)
                    .slice(1, 0u64, 1u64)
                    .reshape(vec![Rows.into(), meld_w.into()]),
            ),
            None => mix,
        }
    } else {
        lh
    };
    let out = if tail > 0 {
        lm.concat(&x.slice(1, meld_w, tail))
    } else {
        lm
    };
    m.finish([(Role::Taps, &out)])
}

fn fill(sh: Vec<usize>, dt: DType, amp: f32, rng: &mut Noise) -> Tensor {
    let v: Vec<f32> = (0..sh.iter().product::<usize>())
        .map(|_| rng.draw() * amp)
        .collect();
    if dt == DType::Bf16 {
        let mut bytes = Vec::with_capacity(v.len() * 2);
        for x in v {
            bytes.extend(Bf16::from(x).0.to_le_bytes());
        }
        Tensor::from_bytes(sh, DType::Bf16, &bytes)
    } else {
        Tensor::f32(sh, v)
    }
}

#[test]
fn kfly_meld_select() {
    let mut plat = Platform::host(Limits {
        lanes: 32,
        group_bytes: 48 * 1024,
        dynamic_group_bytes: 99 * 1024,
        group_threads: 1024,
        compiler: true,
        ..Limits::assumed()
    });
    plat.backend = "cuda".into();
    plat.arch = "sm_120".into();
    let dev = Device::default().on(plat);
    for (l3, sg, mw, tl, ent) in [
        (false, false, 3072, 0, "cuda_kfly_meld_linear"),
        (false, false, 512, 64, "cuda_kfly_meld_linear"),
        (true, false, 3072, 0, "cuda_kfly_meld_l3"),
        (true, false, 512, 64, "cuda_kfly_meld_l3"),
        (true, true, 3072, 0, "cuda_kfly_meld_l3_sign"),
        (true, true, 512, 64, "cuda_kfly_meld_l3_sign"),
    ] {
        let plan = lower(&graph(mw, tl, l3, sg, DType::F32), 0, &[(Rows, 6)], &dev).unwrap();
        assert_eq!(
            (plan.steps.len(), plan.steps[0].rule),
            (1, "cuda_kfly_meld")
        );
        assert_eq!(plan.steps[0].kernel.source().entry(), ent);
    }
    // Misaligned tail must not fuse outer KV concat.
    let p = lower(
        &graph(256, 3, false, false, DType::F32),
        0,
        &[(Rows, 4)],
        &dev,
    )
    .unwrap();
    assert!(p.steps.len() > 1);
}

#[test]
fn kfly_meld_parity() {
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let probe = lower(
        &graph(256, 0, false, false, DType::F32),
        0,
        &[(Rows, 2)],
        &Device::guess(&settings),
    )
    .unwrap();
    let plat = open(probe, &settings).unwrap().platform();
    let mut rng = Noise(9191);
    for &(rows, mw, tl, l3, sg, dt) in &[
        (6usize, 512u64, 64u64, false, false, DType::F32),
        (6, 3072, 0, false, false, DType::F32),
        (6, 512, 64, true, false, DType::F32),
        (6, 3072, 0, true, false, DType::F32),
        (6, 512, 64, true, true, DType::F32),
        (6, 3072, 0, true, true, DType::F32),
        (4, 512, 64, true, false, DType::Bf16),
        (4, 512, 64, true, true, DType::Bf16),
    ] {
        let mut dev = Device::guess(&settings).on(plat.clone());
        if dt == DType::Bf16 {
            dev = dev.pinned(Pins::default().activations(BF16_FORM).outputs(BF16_FORM));
        }
        let plan = lower(&graph(mw, tl, l3, sg, dt), 0, &[(Rows, rows as u64)], &dev).unwrap();
        assert_eq!(
            (plan.steps.len(), plan.steps[0].rule),
            (1, "cuda_kfly_meld")
        );
        let mut ws = vec![
            fill(vec![mw as usize], dt, 1.0, &mut rng),
            fill(vec![128, 128], dt, 0.25, &mut rng),
        ];
        if l3 {
            ws.push(fill(vec![16, 1], dt, 1.0, &mut rng));
        }
        if l3 && sg {
            ws.push(fill(vec![16, mw as usize], dt, 1.0, &mut rng));
        }
        let mut ins = vec![fill(vec![rows, (mw + tl) as usize], dt, 1.0, &mut rng)];
        if l3 {
            let ids: Vec<u32> = (0..rows * 8).map(|i| ((i * 7 + 3) % 16) as u32).collect();
            ins.push(Tensor::u32(vec![rows, 8], ids));
        }
        let mut dev_run = open(plan, &settings).unwrap();
        for (i, w) in ws.iter().enumerate() {
            dev_run.load(i as u32, w.view()).unwrap();
        }
        let views: Vec<_> = ins.iter().map(Tensor::view).collect();
        let got = dev_run.run(&views).unwrap();
        let widen = |t: &Tensor| {
            if t.dtype() == DType::U32 {
                t.clone()
            } else {
                Tensor::f32(t.shape.to_vec(), t.view().to_f32().unwrap())
            }
        };
        let ws32: Vec<_> = ws.iter().map(widen).collect();
        let ins32: Vec<_> = ins.iter().map(widen).collect();
        let g_ref = graph(mw, tl, l3, sg, DType::F32);
        let want = run_kept(&g_ref, &ws32, &mut Store::default(), 0, &ins32).unwrap();
        let (gv, wv) = (
            got[0].view().to_f32().unwrap(),
            want[0].view().to_f32().unwrap(),
        );
        let max_d = max_abs_diff(&gv, &wv);
        let cos = cosine_f32(&gv, &wv);
        let (tol, mc) = if dt == DType::Bf16 {
            (4e-2, 0.9995)
        } else {
            (1e-4, 0.999999)
        };
        assert!(max_d <= tol && cos >= mc, "max_d={max_d} cos={cos}");
    }
}
