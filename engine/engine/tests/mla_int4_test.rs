//! Parity and dispatch tests for INT4 MLA v512 kernels.

use tessera_rules as _;

use tessera_engine::Settings;
use tessera_engine_settings::Backend;
use tessera_graph::DimName::{Context, HeadDim, Heads, Rows, Seqs};
use tessera_graph::{DType, Dim, DimExpr, Graph, Mask, TensorType};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::INT4_FORM;
use tessera_lower::{Device, Limits, LowerPlatform, Pins, Source, View, lower};
use tessera_run::{Run, open};
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::{EntryKind, Model, Port, Role};

fn mla_graph(heads: u64, context: u64) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Seqs, 2),
        Dim::bounded(Rows, 256),
        Dim::bounded(Context, context),
        Dim::fixed(Heads, heads),
        Dim::fixed(HeadDim, 576),
    ]);
    let (ids, one) = (TensorType::new([Rows], DType::U32), DimExpr::Const(1));
    let kv_ty = TensorType::new(vec![Rows.into(), one.clone(), HeadDim.into()], DType::F32);
    let q_ty = TensorType::new([Rows, Heads, HeadDim], DType::F32);
    let p = |role, ty| Port { role, ty };
    let [q, kv, slots, pos] = m.entry(
        EntryKind::Step,
        [
            p(Role::Tokens, q_ty),
            p(Role::Tokens, kv_ty),
            p(Role::Slots, ids.clone()),
            p(Role::Positions, ids),
        ],
    );
    let k_ty = TensorType::new(
        vec![Seqs.into(), Context.into(), one, HeadDim.into()],
        DType::F32,
    );
    let k = kv.append(&m.kept(k_ty), [&slots, &pos]);
    let out = m
        .attend_rows(Mask::Causal, 0.125, [&q, &k, &k], [&slots, &pos], None)
        .slice(2, 0u64, 512u64);
    m.finish([(Role::Logits, &out)])
}

fn entry(plan: &tessera_lower::Plan) -> Option<&'static str> {
    plan.steps.iter().find_map(|s| match s.kernel.source() {
        Source::Fixed { entry, .. } if entry.starts_with("tessera_mla_attend") => Some(entry),
        _ => None,
    })
}

fn draw(shape: Vec<usize>, amp: f32, rng: &mut Noise) -> Tensor {
    Tensor::f32(
        shape.clone(),
        (0..shape.iter().product())
            .map(|_| rng.draw() * amp)
            .collect(),
    )
}

fn plan_i4(
    g: &Graph,
    plat: impl Into<LowerPlatform>,
    set: Option<&Settings>,
    ctx: u64,
    rows: u64,
    fp8: bool,
    sp: Option<usize>,
) -> tessera_lower::Plan {
    let mut dev = set
        .map(Device::guess)
        .unwrap_or_default()
        .on(plat)
        .pinned(Pins::default().kept(INT4_FORM));
    if fp8 {
        dev.knobs.parse("fast_mla_attend:fp8_q=1").unwrap();
    }
    if let Some(s) = sp {
        dev.knobs
            .parse(&format!("fast_mla_attend:splits={s}"))
            .unwrap();
    }
    lower(g, 0, &[(Seqs, 1), (Context, ctx), (Rows, rows)], &dev).unwrap()
}

#[test]
fn mla_int4_dispatch() {
    let mut pre = LowerPlatform::host(Limits {
        lanes: 32,
        group_bytes: 48 * 1024,
        group_threads: 1024,
        compiler: true,
        ..Limits::assumed()
    });
    (pre.backend, pre.arch, pre.units, pre.bandwidth) = ("cuda".into(), "sm_90".into(), 48, 273e9);
    pre.row.as_mut().unwrap().mxfp8_tile = None;
    let g = mla_graph(32, 192);
    assert_eq!(
        entry(&plan_i4(&g, pre.clone(), None, 192, 16, true, None)),
        Some("tessera_mla_attend_int4_v512")
    );
    pre.row.as_mut().unwrap().mxfp8_tile = Some([16, 8, 32]);
    assert_eq!(
        entry(&plan_i4(&g, pre, None, 192, 16, true, None)),
        Some("tessera_mla_attend_int4_32_v512")
    );
}

#[test]
fn mla_int4_parity() {
    let Some(set) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let probe = plan_i4(
        &mla_graph(16, 128),
        Device::guess(&set).platform,
        Some(&set),
        128,
        16,
        false,
        None,
    );
    let plat = open(probe, &set).unwrap().platform();
    if plat.row.as_ref().and_then(|r| r.mxfp8_tile).is_none() {
        return;
    }
    let mut rng = Noise(20261130);
    for rows in [1u64, 12] {
        let p = plan_i4(
            &mla_graph(32, 192),
            plat.clone(),
            Some(&set),
            192,
            rows,
            true,
            None,
        );
        assert_eq!(entry(&p), Some("tessera_mla_attend_512_int4"));
    }
    for &(h, r, sp, want) in &[
        (16u64, 16u64, 1usize, "tessera_mla_attend_int4_v512"),
        (16, 33, 2, "tessera_mla_attend_int4_v512"),
        (32, 16, 1, "tessera_mla_attend_int4_32_v512"),
        (32, 33, 1, "tessera_mla_attend_int4_32_v512"),
        (32, 64, 2, "tessera_mla_attend_int4_32_v512"),
    ] {
        let g = mla_graph(h, 192);
        let (p, bp) = (
            plan_i4(&g, plat.clone(), Some(&set), 192, r, true, Some(sp)),
            plan_i4(&g, plat.clone(), Some(&set), 192, r, false, Some(sp)),
        );
        assert_eq!(entry(&p), Some(want));
        assert_eq!(entry(&bp), Some("tessera_mla_attend_512_int4"));
        let ins = [
            draw(vec![r as usize, h as usize, 576], 0.4, &mut rng),
            draw(vec![r as usize, 1, 576], 0.4, &mut rng),
            Tensor::u32(vec![r as usize], vec![0; r as usize]),
            Tensor::u32(vec![r as usize], (0..r as u32).collect()),
        ];
        let wf = run_kept(&g, &[], &mut Store::default(), 0, &ins).unwrap()[0]
            .floats()
            .unwrap()
            .to_vec();
        let vs: Vec<View> = ins.iter().map(Tensor::view).collect();
        let (mut run, mut brun): (Box<dyn Run>, Box<dyn Run>) =
            (open(p, &set).unwrap(), open(bp, &set).unwrap());
        let (go, bo) = (run.run(&vs).unwrap(), brun.run(&vs).unwrap());
        let (gf, bf) = (go[0].floats().unwrap(), bo[0].floats().unwrap());
        assert!(
            cosine_f32(gf, &wf) > 0.990
                && cosine_f32(gf, bf) > 0.999
                && max_abs_diff(gf, bf) < 0.03
        );
    }
    // Check high-magnitude (1024) and tiny (1e-4) K/V range.
    for &(h, want) in &[
        (16u64, "tessera_mla_attend_int4_v512"),
        (32u64, "tessera_mla_attend_int4_32_v512"),
    ] {
        let g = mla_graph(h, 64);
        let p = plan_i4(&g, plat.clone(), Some(&set), 64, 16, true, Some(1));
        let bp = plan_i4(&g, plat.clone(), Some(&set), 64, 16, false, Some(1));
        assert_eq!(entry(&p), Some(want));
        let (mut run, mut brun): (Box<dyn Run>, Box<dyn Run>) =
            (open(p, &set).unwrap(), open(bp, &set).unwrap());
        let (sl, po) = (
            Tensor::u32(vec![16], vec![0; 16]),
            Tensor::u32(vec![16], (0..16u32).collect()),
        );
        let mut kv_hi = vec![0.0f32; 16 * 576];
        (0..16).for_each(|r| kv_hi[r * 576..r * 576 + 512].fill(1024.0));
        let hi = [
            Tensor::f32(vec![16, h as usize, 576], vec![0.0; 16 * h as usize * 576]),
            Tensor::f32(vec![16, 1, 576], kv_hi),
            sl.clone(),
            po.clone(),
        ];
        let v_hi: Vec<View> = hi.iter().map(Tensor::view).collect();
        let (gh, bh) = (run.run(&v_hi).unwrap(), brun.run(&v_hi).unwrap());
        assert!(max_abs_diff(gh[0].floats().unwrap(), bh[0].floats().unwrap()) / 1024.0 < 0.035);
        for &(amp, q_amp) in &[(1024.0f32, 0.4 / 1024.0), (1e-4f32, 0.4f32)] {
            let ins = [
                draw(vec![16, h as usize, 576], q_amp, &mut rng),
                draw(vec![16, 1, 576], amp, &mut rng),
                sl.clone(),
                po.clone(),
            ];
            let vs: Vec<View> = ins.iter().map(Tensor::view).collect();
            let (go, bo) = (run.run(&vs).unwrap(), brun.run(&vs).unwrap());
            assert!(cosine_f32(go[0].floats().unwrap(), bo[0].floats().unwrap()) > 0.999);
        }
    }
}
