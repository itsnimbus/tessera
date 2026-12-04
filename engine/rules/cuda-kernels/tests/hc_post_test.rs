//! Selection and CUDA parity tests for `cuda_hc_post` kernels.

use tessera_cuda_kernels as _;
use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::Platform;
use tessera_graph::DType::{Bf16 as B, F32 as F};
use tessera_graph::{DimName::Rows, *};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Device, Limits, Pins, Plan, Settings, explain, lower, module::MODULES};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

const POST: &str = "cuda_hc_post";
const PN: &str = "cuda_hc_post_norm";
const PNI: &str = "cuda_hc_post_norm_inject";
// Flags: gated(1), norm(2), swap_add(4), swap_mul(8), ex_mul(16), ex_rms(32), ex_mid(64), ex_hn(128).
const G: u8 = 1;
const N: u8 = 2;
#[derive(Clone, Copy)]
struct Inj(u64, DType, f32, f32);
const DI: Inj = Inj(4, B, 0.25, 2.0);
#[derive(Clone, Copy)]
struct Sp(u64, u64, DType, u8, Option<Inj>);
struct Bld(Graph, DType, Vec<Port>);
impl Bld {
    fn nd(&mut self, op: Op, a: &[NodeId], d: &[DimExpr], dt: DType) -> NodeId {
        let id = NodeId(self.0.nodes.len() as u32);
        let (args, ty) = (a.to_vec(), TensorType::new(d.to_vec(), dt));
        self.0.nodes.push(Node {
            op,
            args,
            ty,
            numerics: None,
        });
        id
    }
    fn ip(&mut self, d: &[DimExpr]) -> NodeId {
        let (port, ty) = (self.2.len() as u32, TensorType::new(d.to_vec(), self.1));
        self.2.push(Port {
            role: Role::Tokens,
            ty,
        });
        self.nd(Op::Input { entry: 0, port }, &[], d, self.1)
    }
    fn rw(&mut self, s: Stage, a: &[NodeId], d: &[DimExpr]) -> NodeId {
        self.nd(Op::Row(Row(vec![s])), a, d, self.1)
    }
    fn ex(&mut self, axis: u32, to: u64, a: NodeId, d: &[DimExpr]) -> NodeId {
        let to = to.into();
        self.nd(Op::View(View::Expand { axis, to }), &[a], d, self.1)
    }
    fn rs(&mut self, a: NodeId, d: &[DimExpr]) -> NodeId {
        self.nd(Op::View(View::Reshape(Shape(d.to_vec()))), &[a], d, self.1)
    }
}

fn hc_graph(Sp(hc, h, dt, fl, ic): Sp) -> Graph {
    let r = DimExpr::from(Rows);
    let mut b = Bld(Graph::new(vec![Dim::bounded(Rows, u64::MAX)]), dt, vec![]);
    let hd = [r.clone(), hc.into(), h.into()];
    let (yd, id) = ([r.clone(), h.into()], [r.clone(), hc.into()]);
    let (hyper, y0, inj) = (b.ip(&hd), b.ip(&yd), b.ip(&id));
    let y = if fl & G != 0 {
        let gd = [r.clone(), 1u64.into()];
        let (y2, gt) = (b.ip(&yd), b.ip(&gd));
        let sg = b.rw(Stage::Act(Act::Sigmoid), &[gt], &gd);
        let se = b.ex(1, h, sg, &yd);
        let sc = b.rw(Stage::Mul, &[y2, se], &yd);
        b.rw(Stage::Add, &[y0, sc], &yd)
    } else {
        y0
    };
    let yr = b.rs(y, &[r.clone(), 1u64.into(), h.into()]);
    let ir = b.rs(inj, &[r.clone(), hc.into(), 1u64.into()]);
    let (y_ex, i_ex) = (b.ex(1, hc, yr, &hd), b.ex(2, h, ir, &hd));
    let sw = |a, b, f| if f { [b, a] } else { [a, b] };
    let mul = b.rw(Stage::Mul, &sw(y_ex, i_ex, fl & 8 != 0), &hd);
    let post = b.rw(Stage::Add, &sw(hyper, mul, fl & 4 != 0), &hd);
    let mut outs = Vec::new();
    if fl & N != 0 || ic.is_some() {
        let (kd, flat) = (hc * h, [r.clone(), (hc * h).into()]);
        let gain = b.ip(&[kd.into()]);
        let rms = b.rw(Stage::Rms { eps: 1e-6 }, &[post], &hd);
        let rf = b.rs(rms, &flat);
        let sc = b.rw(Stage::Mul, &[rf, gain], &flat);
        let hn = b.rw(Stage::Add, &[rf, sc], &flat);
        if let Some(Inj(ni, wdt, s1, s2)) = ic {
            let exn = (fl & 128 != 0).then(|| b.rw(Stage::Scale(0.5), &[hn], &flat));
            let (wd, path) = ([ni.into(), kd.into()], vec![PathSeg::Field("w_inj".into())]);
            b.0.weights.push(Weight {
                path,
                ty: TensorType::new(wd.to_vec(), wdt),
            });
            let (wn, od) = (b.nd(Op::Weight(0), &[], &wd, wdt), [r, ni.into()]);
            let sc = |b: &mut Bld, s, x| {
                if s != -1.0 {
                    b.rw(Stage::Scale(s), &[x], &od)
                } else {
                    x
                }
            };
            let mm = b.nd(Op::Matmul, &[hn, wn], &od, dt);
            let sc1 = sc(&mut b, s1, mm);
            let sg = b.rw(Stage::Act(Act::Sigmoid), &[sc1], &od);
            outs.extend([sc(&mut b, s2, sg), hn, post]);
            outs.extend((fl & 64 != 0).then_some(sc1).into_iter().chain(exn));
        } else {
            outs.extend([hn, post]);
        }
        outs.extend((fl & 32 != 0).then_some(rms));
    } else {
        outs.push(post);
    }
    outs.extend((fl & 16 != 0).then_some(mul));
    let (role, kind, inputs) = (Role::Logits, EntryKind::Forward, b.2);
    let outputs = outs.into_iter().map(|node| Output { role, node }).collect();
    b.0.entries.push(Entry {
        kind,
        inputs,
        outputs,
    });
    b.0
}
fn f32s(t: &Tensor) -> Vec<f32> {
    t.view().to_f32().unwrap()
}
fn low(sp: Sp, r: u64, d: &Device) -> Plan {
    lower(&hc_graph(sp), 0, &[(Rows, r)], d).unwrap()
}
fn mk(sh: &[usize], dt: DType, sc: f32, rng: &mut Noise) -> Tensor {
    let v: Vec<f32> = (0..sh.iter().product()).map(|_| rng.draw() * sc).collect();
    if dt != B {
        return Tensor::f32(sh.to_vec(), v);
    }
    let bs = v.into_iter().flat_map(|x| Bf16::from(x).0.to_le_bytes());
    Tensor::from_bytes(sh.to_vec(), B, &bs.collect::<Vec<_>>())
}
fn dev_for(s: &Settings, plat: &Platform, bf: bool, wb: bool) -> Device {
    let mut p = Pins::default();
    if bf {
        p = p.activations(BF16_FORM).outputs(BF16_FORM);
    }
    if wb {
        p = p.pin("w_inj", BF16_FORM);
    }
    Device::guess(s).pinned(p).on(plat.clone())
}
fn run_p(p: Plan, s: &Settings, w: Option<&Tensor>, x: &[Tensor]) -> Vec<Tensor> {
    let mut rp = open(p, s).unwrap();
    if let Some(t) = w {
        rp.load(0, t.view()).unwrap();
    }
    let vs: Vec<_> = x.iter().map(Tensor::view).collect();
    rp.run(&vs).unwrap()
}
type Case = (usize, usize, usize, DType, bool, u8, Option<Inj>);
const CASES: &[Case] = &[
    (1, 4, 2560, F, false, 0, None),
    (8, 4, 2560, B, true, 0, None),
    (8, 4, 2560, B, false, 0, None),
    (8, 4, 2560, F, true, G, None),
    (8, 4, 2560, B, true, G, None),
    (8, 3, 12, F, false, 0, None),
    (8, 4, 13, F, false, G, None),
    (4, 4, 2560, F, false, N, None),
    (8, 4, 2560, B, true, N, None),
    (8, 4, 2560, B, true, N | G, None),
    (4, 4, 2560, F, true, N | G, None),
    (4, 4, 3072, B, true, N | G, None),
    (8, 4, 13, F, false, N | G, None),
    (33, 4, 2560, B, true, N, Some(DI)),
    (33, 4, 2560, B, true, N | G, Some(DI)),
    (37, 4, 2560, F, false, N, Some(DI)),
    (40, 4, 2560, F, true, N | G, Some(DI)),
    (36, 4, 3072, B, true, N | G, Some(DI)),
    (41, 4, 13, F, false, N | G, Some(Inj(3, B, 0.5, 1.5))),
    (35, 2, 64, B, true, N, Some(Inj(16, B, -1.0, -1.0))),
    (38, 4, 2560, B, true, N | G, Some(Inj(7, B, 0.25, 2.0))),
    (64, 4, 2560, B, true, N | G, Some(Inj(8, B, 0.25, 2.0))),
];

#[test]
fn hc_post_select() {
    for m in [POST, PN, PNI] {
        for suf in ["f32", "bf16", "mixed", "gated_bf16", "gated_mixed"] {
            assert!(
                MODULES
                    .iter()
                    .find(|x| x.file == "hc_post.cu")
                    .unwrap()
                    .text()
                    .contains(&format!("{m}_{suf}"))
            );
        }
    }
    let mut lim = Limits::assumed();
    (lim.lanes, lim.group_bytes) = (32, 48 * 1024);
    let mut plat = Platform::host(lim);
    (plat.backend, plat.arch, plat.name) = ("cuda".into(), "sm_121".into(), "NVIDIA GB10".into());
    (plat.units, plat.bandwidth, plat.integrated) = (48, 273e9, true);
    let (s, swp) = (Settings::default(), [(2048, 4, 2560, F, false, 12, None)]);
    let want_of = |fl: u8, i: bool| [POST, PN, PNI][if i { 2 } else { usize::from(fl & N != 0) }];
    for (group, wk) in [(&CASES[..13], 12), (&swp[..], 1), (&CASES[13..], 9)] {
        let mut keys = Vec::new();
        for &(r, hc, h, dt, bf, fl, ic) in group {
            let dev = dev_for(&s, &plat, bf, ic.is_some());
            let g = hc_graph(Sp(hc as u64, h as u64, dt, fl, ic));
            let p = lower(&g, 0, &[(Rows, r as u64)], &dev).unwrap();
            let st = &p.steps[0];
            assert_eq!((p.steps.len(), st.rule), (1, want_of(fl, ic.is_some())));
            if let Some(Inj(ni, ..)) = ic {
                assert!(ni <= 4 || st.kernel.entry().ends_with("_mixed"));
            } else {
                let ex = explain(&g, 0, &[(Rows, r as u64)], &dev).unwrap();
                assert!(!ex.has_fallbacks());
            }
            let rd = 3 + ((fl & N) >> 1) + u8::from(ic.is_some()) + 2 * (fl & G);
            assert_eq!(st.kernel.load(1).unwrap().reads.len(), rd as usize);
            keys.push(st.kernel.load_key().unwrap());
        }
        keys.sort();
        keys.dedup();
        assert_eq!(keys.len(), wk);
    }
    // Reject escapes, u32/grid overflows, bad shapes, and bad dtypes.
    let (d0, db) = (
        dev_for(&s, &plat, false, false),
        dev_for(&s, &plat, true, true),
    );
    let df = Device::guess(&s)
        .pinned(Pins::default().pin("w_inj", F32_FORM))
        .on(plat);
    let (uo, ro) = ((1u64 << 32) + 8, (1u64 << 32) + 1);
    let (nan, inf, sp) = (f32::NAN, f32::INFINITY, Sp(4, 2560, B, N, Some(DI)));
    for (r, h) in [(1, uo), (ro, 8)] {
        for (fl, bad) in [(0, POST), (N, PN), (N, POST)] {
            assert!(
                low(Sp(4, h, F, fl, None), r, &d0)
                    .steps
                    .iter()
                    .all(|x| x.rule != bad)
            );
        }
    }
    for (r, spec, dev, bad) in [
        (8, Sp(4, 2560, F, 16, None), &d0, POST),
        (1, Sp(4, (u32::MAX as u64) - 16, F, N, None), &d0, PN),
        ((1u64 << 29) + 1, Sp(4, 8, F, N, None), &d0, PN),
        (1u64 << 31, Sp(4, 2048, F, 0, None), &d0, POST),
        (1, sp, &db, PNI),
        (32, sp, &db, PNI),
        (64, Sp(4, 2560, B, N, Some(Inj(17, B, 0.25, 2.0))), &db, PNI),
        (64, Sp(4, 2560, B, N, Some(Inj(4, F, 0.25, 2.0))), &df, PNI),
        (64, Sp(4, 2560, B, N, Some(Inj(4, B, nan, 2.0))), &db, PNI),
        (64, Sp(4, 2560, B, N, Some(Inj(4, B, 0.25, inf))), &db, PNI),
        (1u64 << 31, Sp(4, 64, B, N, Some(DI)), &db, PNI),
        (64, Sp(4, (1u64 << 30) + 8, B, N, Some(DI)), &db, PNI),
    ] {
        assert!(low(spec, r, dev).steps.iter().all(|x| x.rule != bad));
    }
    for ef in [32u8, 64, 128] {
        let p = low(Sp(4, 2560, B, N | ef, Some(DI)), 64, &db);
        assert!(p.steps.iter().all(|x| x.rule != PNI));
    }
}

#[test]
fn hc_post_parity() {
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let Some(s) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let Ok(op) = open(low(Sp(4, 64, F, 0, None), 1, &Device::guess(&s)), &s) else {
        return;
    };
    let (plat, mut rng) = (op.platform(), Noise(4242));
    let f32t = |t: &Tensor| Tensor::f32(t.shape.to_vec(), f32s(t));
    let want_of = |fl: u8, i: bool| [POST, PN, PNI][if i { 2 } else { usize::from(fl & N != 0) }];
    for &(r, hc, h, dt, bf, fl, ic) in CASES {
        let (hcu, hu, dev) = (hc as u64, h as u64, dev_for(&s, &plat, bf, ic.is_some()));
        let (sp, want_r) = (Sp(hcu, hu, dt, fl, ic), want_of(fl, ic.is_some()));
        let p = low(sp, r as u64, &dev);
        assert_eq!((p.steps.len(), p.steps[0].rule), (1, want_r));
        let pp = if let Some(Inj(ni, ..)) = ic {
            assert!(ni <= 4 || p.steps[0].kernel.entry().ends_with("_mixed"));
            low(sp, r as u64, &dev.without(PNI))
        } else {
            let pp = low(
                Sp(hcu, hu, dt, fl | 16 | ((fl & N) << 4), None),
                r as u64,
                &dev,
            );
            assert!(!pp.steps.iter().any(|x| x.rule == POST || x.rule == PN));
            pp
        };
        let mut x = vec![
            mk(&[r, hc, h], dt, 0.5, &mut rng),
            mk(&[r, h], dt, 0.5, &mut rng),
        ];
        x.push(mk(&[r, hc], dt, 0.5, &mut rng));
        if fl & G != 0 {
            x.extend([
                mk(&[r, h], dt, 0.5, &mut rng),
                mk(&[r, 1], dt, 0.5, &mut rng),
            ]);
        }
        if fl & N != 0 {
            x.push(mk(&[hc * h], dt, 0.5, &mut rng));
        }
        let xr: Vec<_> = x.iter().map(f32t).collect();
        let sc = ((hc * h) as f32).sqrt().recip();
        let w = ic.map(|Inj(ni, ..)| mk(&[ni as usize, hc * h], B, sc, &mut rng));
        let wf: Vec<_> = w.iter().map(f32t).collect();
        let ic_f = ic.map(|Inj(ni, _, s1, s2)| Inj(ni, F, s1, s2));
        let want = run(&hc_graph(Sp(hcu, hu, F, fl, ic_f)), &wf, 0, &xr).unwrap();
        let (got, gp) = (run_p(p, &s, w.as_ref(), &x), run_p(pp, &s, w.as_ref(), &x));
        let idx = 2 * usize::from(ic.is_some()) + usize::from(dt == B || bf);
        let mc = [0.999999, 0.9999][usize::from(dt == B || bf)];
        let (tf, tp) = [(1e-4, 1e-4), (3e-2, 5e-2), (2e-4, 2e-4), (4e-2, 4e-2)][idx];
        for (i, ((go, po), wo)) in got.iter().zip(&gp).zip(&want).enumerate() {
            let (gv, pv, wv) = (f32s(go), f32s(po), wo.floats().unwrap());
            let (op, oc) =
                [(tp, mc), (5e-3, 0.99999)][usize::from(ic.is_some() && i == 0 && dt == F && !bf)];
            assert!(gv.iter().all(|v| v.is_finite()));
            assert!(max_abs_diff(&gv, wv) <= tf && cosine_f32(&gv, wv) >= mc);
            assert!(max_abs_diff(&gv, &pv) <= op && cosine_f32(&gv, &pv) >= oc);
        }
    }
    // Extreme 1e20f pre-scale stability for fast and wide paths.
    for h in [2560usize, 3072usize] {
        let (kd, dev) = (4 * h, dev_for(&s, &plat, false, true));
        let p = low(Sp(4, h as u64, F, N, Some(DI)), 33, &dev);
        assert_eq!(p.steps[0].rule, PNI);
        let w = mk(&[4, kd], B, (kd as f32).sqrt().recip(), &mut rng);
        let b = [
            mk(&[33, 4, h], F, 0.5, &mut rng),
            mk(&[33, h], F, 0.5, &mut rng),
            mk(&[33, 4], F, 0.5, &mut rng),
            mk(&[kd], F, 0.5, &mut rng),
        ];
        let up =
            |t: &Tensor| Tensor::f32(t.shape.to_vec(), f32s(t).iter().map(|x| x * 1e20).collect());
        let big = [up(&b[0]), up(&b[1]), b[2].clone(), b[3].clone()];
        let gr = hc_graph(Sp(4, h as u64, F, N, Some(Inj(4, F, 0.25, 2.0))));
        let want = run(&gr, &[f32t(&w)], 0, &b).unwrap();
        let outs = run_p(p, &s, Some(&w), &big);
        for (i, (go, wo)) in outs.iter().zip(&want).take(2).enumerate() {
            let (gv, wv) = (f32s(go), wo.floats().unwrap());
            assert!(gv.iter().all(|v| v.is_finite()) && max_abs_diff(&gv, wv) <= [5e-4, 5e-3][i]);
        }
    }
    // BF16 RNE tie-to-even, saturation, and pinned intermediate rounding.
    let (sp, dev) = (
        Sp(2, 16, F, N, Some(Inj(2, B, 0.5, 2.0))),
        dev_for(&s, &plat, true, true),
    );
    let (w, mut hv) = (mk(&[2, 32], B, 0.25, &mut rng), vec![1.0f32; 33 * 32]);
    (hv[0], hv[1], hv[2]) = (1.0 + 1.0 / 256.0, 1.0 + 3.0 / 256.0, 3.4e38);
    let z = |sh: &[usize]| Tensor::f32(sh.to_vec(), vec![0.0; sh.iter().product()]);
    let x = [
        Tensor::f32(vec![33, 2, 16], hv),
        z(&[33, 16]),
        z(&[33, 2]),
        z(&[32]),
    ];
    let got = run_p(low(sp, 33, &dev), &s, Some(&w), &x);
    let gp = run_p(low(sp, 33, &dev.without(PNI)), &s, Some(&w), &x);
    let (hyp, g0, p0) = (f32s(&got[2]), f32s(&got[0]), f32s(&gp[0]));
    assert_eq!((hyp[0], hyp[1]), (1.0, 1.015_625));
    assert!(hyp[2].is_infinite() && hyp[2].is_sign_positive() && max_abs_diff(&g0, &p0) <= 2e-2);
}
