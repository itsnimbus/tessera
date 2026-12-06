//! Pick, guard, launch-drop, and CUDA parity tests for `cuda_dflash_bridge`.

mod common;

use common::{exec, to_f32, typed};
use tessera_gpukit::{backend::Backend, platform::Platform};
use tessera_graph::DimName::{Hidden, Picks, Rows, Vocab};
use tessera_graph::{Act, DType, Dim, DimExpr, Graph, PathSeg, TensorType};
use tessera_interp::{Tensor as ITensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load};
use tessera_lower::{Compute, Device, Pins, lower};
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, graphs::floats, max_abs_diff};
use tessera_trace::{EntryKind, Linear, Model, Norm, Port, Role, Tensor, Vector};
use {tessera_cuda_kernels as _, tessera_kernels as _, tessera_linear as _};

const RULE: &str = "cuda_dflash_bridge";
const ALL: [&str; 9] = [
    "cuda_dflash_codes",
    "cuda_dflash_rms",
    "cuda_dflash_gate",
    "cuda_dflash_refine_gate",
    "cuda_dflash_out",
    "cuda_dflash_gather_pred",
    "cuda_dflash_refine_norm",
    "cuda_dflash_dot",
    "cuda_dflash_gather_dot",
];

fn pt(d: &[u64], dt: DType) -> Port {
    let sh: Vec<DimExpr> = d.iter().map(|&x| x.into()).collect();
    let (role, ty) = (Role::Tokens, TensorType::new(sh, dt));
    Port { role, ty }
}
fn wt(m: &Model, k: &str, d: &[u64], dt: DType) -> Tensor {
    let sh: Vec<DimExpr> = d.iter().map(|&x| x.into()).collect();
    m.weight(&[PathSeg::Field(k.into())], TensorType::new(sh, dt))
}
fn ent<const N: usize>(m: &Model, ps: [Port; N]) -> [Tensor; N] {
    m.entry(EntryKind::Forward, ps)
}
fn rs(t: &Tensor, d: &[u64]) -> Tensor {
    t.reshape(d.iter().map(|&x| x.into()).collect::<Vec<DimExpr>>())
}
fn j1(a: &Tensor, b: &Tensor) -> Tensor {
    let (x, y) = (a.permute(&[0, 2, 1]), b.permute(&[0, 2, 1]));
    x.concat(&y).permute(&[0, 2, 1])
}
fn slb(t: &Tensor, [p, b, w]: [u64; 3], s: u64) -> Tensor {
    rs(&rs(t, &[p, b, w]).slice(1, s, b - 1), &[p * (b - 1), w])
}
fn tk(t: &Tensor, [p, b, k, w]: [u64; 4]) -> Tensor {
    let s = rs(t, &[p, b, w]).slice(1, 1u64, b - 1);
    rs(&s, &[p * (b - 1), 1, w]).expand(1, k)
}
fn gmul(a: &Tensor, b: &Tensor, bi: &Vector, v: &Tensor) -> Tensor {
    a.add(b).add_vector(bi).act(Act::Sigmoid).mul(v)
}
fn slb_gate(q: &Tensor, s: &Tensor, v: &Tensor, bi: &Vector, d: [u64; 3]) -> Tensor {
    gmul(&slb(q, d, 1), &slb(s, d, 0), bi, &slb(v, d, 0))
}
fn bout(raw: &Tensor, rm: &Tensor, dl: &Tensor, [p, b, h]: [u64; 3]) -> Tensor {
    let (r3, rt) = (rs(raw, &[p, b, h]), slb(rm, [p, b, 1], 1).expand(1, h));
    let t = rs(&r3.slice(1, 1u64, b - 1), &[p * (b - 1), h]).add(&rt.mul(dl));
    j1(&r3.slice(1, 0u64, 1u64), &rs(&t, &[p, b - 1, h]))
}
fn gpred_t(cb: &Tensor, bt: &Tensor, ca: &Tensor, [p, b, k, w]: [u64; 4]) -> Tensor {
    let a0 = rs(&cb.gather(bt), &[p, b, w]).slice(1, 0u64, 1u64);
    let rh = rs(&cb.gather(ca), &[p, b - 1, k * w]).slice(1, 0u64, b - 2);
    let j = j1(&rs(&a0.expand(1, k), &[p, 1, k * w]), &rh);
    rs(&j, &[p * (b - 1), k, w])
}
fn rnorm_t(raw: &Tensor, rm: &Tensor, dl: &Tensor, nw: &Norm, d: [u64; 4]) -> Tensor {
    let rt = tk(rm, [d[0], d[1], d[2], 1]).expand(2, d[3]);
    tk(raw, d).add(&rt.mul(dl)).rms_norm(nw, 1e-5)
}
fn dev_on(arch: &str, act: &'static dyn Load) -> Device {
    let pins = Pins::all(act).activations(act).outputs(act);
    let d = Device::default().on(Platform::preset("cuda", arch).unwrap());
    d.pinned(pins).with_compute(Compute::Bf16)
}
fn no_rule(g: &Graph, dev: &Device) {
    assert!(
        lower(g, 0, &[], dev)
            .unwrap()
            .steps
            .iter()
            .all(|s| s.rule != RULE)
    );
}
fn m1(h: u64) -> Model {
    Model::new(vec![Dim::fixed(Hidden, h)])
}
fn m2(v: u64, h: u64) -> Model {
    Model::new(vec![Dim::fixed(Vocab, v), Dim::fixed(Hidden, h)])
}
fn fin(m: Model, t: &Tensor) -> Graph {
    m.finish([(Role::Logits, t)])
}
fn to_ref(xs: &[ITensor]) -> Vec<ITensor> {
    let c = |t: &ITensor| ITensor::f32(t.shape.to_vec(), to_f32(t));
    xs.iter()
        .map(|t| match t.dtype() {
            DType::Bf16 => c(t),
            _ => t.clone(),
        })
        .collect()
}

fn case_graph(idx: usize, d: DType) -> Graph {
    let (p, b, k, w, h, v, u) = (2u64, 4u64, 4u64, 16u64, 32u64, 12u64, DType::U32);
    let (pb, pn) = (p * b, p * (b - 1));
    match idx {
        0 => {
            let m = m2(v, w);
            let [pr, t] = ent(&m, [pt(&[pb, w], d), pt(&[pb], u)]);
            let g = rs(&wt(&m, "cb", &[v, w], d).gather(&t), &[p, b, w]);
            let rhs = rs(&pr.rms(1e-5), &[p, b, w]).slice(1, 1u64, b - 1);
            fin(m, &j1(&g.slice(1, 0u64, 1u64).scale(0.5), &rhs))
        }
        1 => {
            let m = Model::new(vec![Dim::fixed(Rows, pb), Dim::fixed(Hidden, h)]);
            let [raw] = ent(&m, [pt(&[pb, h], d)]);
            fin(m, &raw.mul(&raw.rms(1e-5)).mean(1))
        }
        2 => {
            let (m, p0) = (m1(w), pt(&[pb, w], d));
            let [q, s, vi] = ent(&m, [p0.clone(), p0.clone(), p0]);
            let bi = Vector::of(wt(&m, "bias", &[w], d));
            fin(m, &slb_gate(&q, &s, &vi, &bi, [p, b, w]))
        }
        3 => {
            let (m, p1) = (m1(w), pt(&[pn, k, w], d));
            let [q, s, vi] = ent(&m, [pt(&[pb, w], d), p1.clone(), p1]);
            let bi = Vector::of(wt(&m, "bias", &[w], d));
            fin(m, &gmul(&tk(&q, [p, b, k, w]), &s, &bi, &vi))
        }
        4 => {
            let m = m1(h);
            let [raw, rm, dl] = ent(&m, [pt(&[pb, h], d), pt(&[pb, 1], d), pt(&[pn, h], d)]);
            fin(m, &bout(&raw, &rm, &dl, [p, b, h]))
        }
        5 => {
            let m = m2(v, w);
            let [bt, ca] = ent(&m, [pt(&[pb], u), pt(&[pn * k], u)]);
            let cb = wt(&m, "cb", &[v, w], d);
            fin(m, &gpred_t(&cb, &bt, &ca, [p, b, k, w]).scale(0.75))
        }
        6 => {
            let m = m1(h);
            let [raw, rm, dl] = ent(&m, [pt(&[pb, h], d), pt(&[pb, 1], d), pt(&[pn, k, h], d)]);
            let nw = Norm::of(wt(&m, "nw", &[h], d));
            fin(m, &rnorm_t(&raw, &rm, &dl, &nw, [p, b, k, h]))
        }
        7 => {
            let (m, p0) = (m1(w), pt(&[pn, k, w], d));
            let [x, y] = ent(&m, [p0.clone(), p0]);
            fin(m, &x.matmul_rows(&y))
        }
        _ => {
            let m = m2(v, h);
            let [x, ca] = ent(&m, [pt(&[pn, k, h], d), pt(&[pn * k], u)]);
            let rows = rs(&wt(&m, "head", &[v, h], d).gather(&ca), &[pn, k, h]);
            fin(m, &x.matmul_rows(&rows))
        }
    }
}

fn case_data(dt: DType) -> [(Vec<ITensor>, Vec<ITensor>); 9] {
    let (mut r, pb, pn, k, w, h, v) = (Noise(31415), 8, 6, 4, 16, 32, 12);
    let tk_i = ITensor::u32(vec![pb], vec![1, 3, 5, 7, 99, 2, 4, 6]);
    let mut cv: Vec<u32> = (0..pn * k).map(|i| (i % v) as u32).collect();
    cv[3] = 77;
    let cd = ITensor::u32(vec![pn * k], cv);
    let mut f = |s: &[usize]| {
        let vals = (0..s.iter().product()).map(|_| r.draw() * 0.5).collect();
        typed(s.to_vec(), dt, vals)
    };
    let (pkw, pkh) = (&[pn, k, w][..], &[pn, k, h][..]);
    [
        (vec![f(&[v, w])], vec![f(&[pb, w]), tk_i.clone()]),
        (vec![], vec![f(&[pb, h])]),
        (vec![f(&[w])], vec![f(&[pb, w]), f(&[pb, w]), f(&[pb, w])]),
        (vec![f(&[w])], vec![f(&[pb, w]), f(pkw), f(pkw)]),
        (vec![], vec![f(&[pb, h]), f(&[pb, 1]), f(&[pn, h])]),
        (vec![f(&[v, w])], vec![tk_i, cd.clone()]),
        (vec![f(&[h])], vec![f(&[pb, h]), f(&[pb, 1]), f(pkh)]),
        (vec![], vec![f(pkw), f(pkw)]),
        (vec![f(&[v, h])], vec![f(pkh), cd]),
    ]
}

/// All 9 matchers fire and match CUDA parity.
#[test]
fn dflash_bridge_parity() {
    let m0 = (DType::F32, F32_FORM, 1e-4, 1e-5);
    let m1 = (DType::Bf16, BF16_FORM, 6e-2, 2e-2);
    let mut cudas = runs();
    cudas.retain(|s| s.gpu() == Some(Backend::Cuda));
    for (dt, act, rtol, utol) in [m0, m1] {
        let (d120, d75) = (dev_on("sm_120", act), dev_on("sm_75", act));
        for (i, (wts, ins)) in case_data(dt).into_iter().enumerate() {
            let (g, e) = (case_graph(i, dt), ALL[i]);
            for dev in [&d120, &d75] {
                let p = lower(&g, 0, &[], dev).unwrap();
                assert!(p.steps.iter().any(|s| s.kernel.name() == e), "{e}");
            }
            let want = run(&case_graph(i, DType::F32), &to_ref(&wts), 0, &to_ref(&ins)).unwrap();
            for cfg in &cudas {
                let pins = Pins::all(act).activations(act).outputs(act);
                let dev = Device::guess(cfg).pinned(pins).with_compute(Compute::Bf16);
                let fused = lower(&g, 0, &[], &dev).unwrap();
                let unf = lower(&g, 0, &[], &dev.clone().without(e)).unwrap();
                assert!(fused.steps.iter().any(|s| s.kernel.name() == e));
                assert!(unf.steps.iter().all(|s| s.kernel.name() != e));
                let got = to_f32(&exec(fused, &wts, &ins, cfg)[0]);
                let base = to_f32(&exec(unf, &wts, &ins, cfg)[0]);
                let dr = max_abs_diff(&got, want[0].floats().unwrap());
                let du = max_abs_diff(&got, &base);
                assert!(dr <= rtol && du <= utol, "{e} ({dt:?}): {dr}/{du}");
            }
        }
    }
}

/// Guards: Needs, non-CUDA, unaligned, Exact, non-DFlash, width ties.
#[test]
fn dflash_bridge_guards() {
    let sm75 = Platform::preset("cuda", "sm_75").unwrap();
    let rms_g = |w| {
        let m = Model::new(vec![Dim::fixed(Rows, 4), Dim::fixed(Hidden, w)]);
        let [a] = ent(&m, [floats([Rows, Hidden])]);
        fin(m, &a.mul(&a.rms(1e-5)).mean(1))
    };
    let g256 = rms_g(256);
    let (lt, lb) = (sm75.limits.group_threads, sm75.limits.group_bytes);
    for (th, by) in [(64, lb), (lt, 0)] {
        let mut lim = sm75.clone();
        (lim.limits.group_threads, lim.limits.group_bytes) = (th, by);
        match lower(&g256, 0, &[], &Device::default().on(lim)) {
            Ok(fb) => assert!(fb.steps.iter().all(|s| s.rule != RULE)),
            Err(e) => assert!(format!("{e:?}").contains(RULE), "{e:?}"),
        }
    }
    no_rule(&rms_g(254), &Device::default().on(sm75));
    for (b, a) in [("metal", "applegpu_g15s"), ("rocm", "gfx942")] {
        let p = Platform::preset(b, a).unwrap();
        no_rule(&g256, &Device::default().on(p));
    }
    let (dev, bf, f3) = (dev_on("sm_120", BF16_FORM), DType::Bf16, DType::F32);
    let ex = dev.clone().with_compute(Compute::Exact);
    for i in [7, 8] {
        no_rule(&case_graph(i, bf), &ex);
    }
    // Generic a * b mean (not raw * rms(raw)) declines.
    let m = Model::new(vec![Dim::fixed(Rows, 4), Dim::fixed(Hidden, 64)]);
    let [a, b] = ent(&m, [floats([Rows, Hidden]), floats([Rows, Hidden])]);
    no_rule(&fin(m, &a.mul(&b).mean(1)), &dev);
    // MLA 3D matmul against weight or permute declines.
    let m = Model::new(vec![Dim::fixed(Picks, 4), Dim::fixed(Hidden, 32)]);
    let [x, st] = ent(&m, [pt(&[4, 4, 32], bf), pt(&[4, 32, 32], bf)]);
    let p0 = x.matmul_rows(&wt(&m, "w", &[4, 32, 32], bf));
    let p1 = x.matmul_rows(&st.permute(&[0, 2, 1]));
    no_rule(&fin(m, &p0.add(&p1)), &dev);
    // 4D batched matmul and large GEMM (n > 64) decline.
    let s4 = &[2u64, 4, 8, 32][..];
    for (s0, s1) in [(s4, s4), (&[2u64, 8, 32][..], &[2u64, 128, 32][..])] {
        let m = m1(32);
        let [x, y] = ent(&m, [pt(s0, bf), pt(s1, bf)]);
        no_rule(&fin(m, &x.matmul_rows(&y)), &dev);
    }
    // Mismatched Rms width in match_codes declines (no OOB).
    let m = m2(8, 16);
    let [pr, t] = ent(&m, [pt(&[16, 8], f3), pt(&[8], DType::U32)]);
    let g = rs(&wt(&m, "cb", &[8, 16], f3).gather(&t), &[2, 4, 16]);
    let rhs = rs(&pr.rms(1e-5), &[2, 4, 16]).slice(1, 1u64, 3u64);
    no_rule(&fin(m, &j1(&g.slice(1, 0u64, 1u64).scale(0.5), &rhs)), &dev);
    // Mismatched bias width in Gate/RefineGate declines (no OOB).
    let (m, p0) = (m1(8), pt(&[8, 16], f3));
    let [q, s, v] = ent(&m, [p0.clone(), p0.clone(), p0]);
    let bi = Vector::of(wt(&m, "b", &[8], f3));
    let r12 = |t: &Tensor, st| rs(&slb(t, [2, 4, 16], st), &[12, 8]);
    let o = gmul(&r12(&q, 1), &r12(&s, 0), &bi, &r12(&v, 0));
    no_rule(&fin(m, &o), &dev);
    let (m, p1) = (m1(8), pt(&[6, 8, 8], f3));
    let [q, s, v] = ent(&m, [pt(&[8, 16], f3), p1.clone(), p1]);
    let bi = Vector::of(wt(&m, "b", &[8], f3));
    let qt = rs(&tk(&q, [2, 4, 4, 16]), &[6, 8, 8]);
    no_rule(&fin(m, &gmul(&qt, &s, &bi, &v)), &dev);
}

/// 6-layer KFly bridge + refine + selector launch-count reduction.
#[test]
fn dflash_bridge_launch_drop() {
    let (p, b, k, w, h, v, dt) = (1u64, 8u64, 16u64, 256u64, 512u64, 32u64, DType::Bf16);
    let (pb, pn, u, m) = (p * b, p * (b - 1), DType::U32, m2(v, h));
    let [mut cur, bt, ca] = ent(&m, [pt(&[pb, h], dt), pt(&[pb], u), pt(&[pn * k], u)]);
    let (cb, head) = (wt(&m, "cb", &[v, w], dt), wt(&m, "head", &[v, h], dt));
    let lin = |n: &str, d: &[u64]| Linear::of(wt(&m, n, d, dt));
    let (gw, sw, vw) = (lin("gw", &[w, w]), lin("sw", &[w, w]), lin("vw", &[w, w]));
    let bi = Vector::of(wt(&m, "b", &[w], dt));
    let nw = Norm::of(wt(&m, "n", &[h], dt));
    let (mut lr, mut lrm, mut lq) = (cur.clone(), cur.clone(), cur.clone());
    let mut lw = lin("wi", &[h, w]);
    for i in 0..6 {
        let (norm, wr) = (cur.rms(1e-5), lin(&format!("w{i}"), &[h, w]));
        let rms = rs(&cur.mul(&norm).mean(1), &[pb, 1]);
        let a0 = rs(&cb.gather(&bt), &[p, b, w]).slice(1, 0u64, 1u64);
        let pr = rs(
            &norm.matmul(&lin(&format!("r{i}"), &[w, h])).rms(1e-6),
            &[p, b, w],
        );
        let codes = rs(&j1(&a0.scale(0.5), &pr.slice(1, 1u64, b - 1)), &[pb, w]);
        let (q, s, vv) = (codes.matmul(&gw), codes.matmul(&sw), codes.matmul(&vw));
        let dl = slb_gate(&q, &s, &vv, &bi, [p, b, w]).matmul(&wr);
        (lr, lrm, lq, lw) = (cur.clone(), rms.clone(), q, wr);
        cur = rs(&bout(&cur, &rms, &dl, [p, b, h]), &[pb, h]);
    }
    let pred = gpred_t(&cb, &bt, &ca, [p, b, k, w]).scale(0.5);
    let ps = pred.matmul(&sw);
    let rdl = gmul(&tk(&lq, [p, b, k, w]), &ps, &bi, &pred.matmul(&vw)).matmul(&lw);
    let rn = rnorm_t(&lr, &lrm, &rdl, &nw, [p, b, k, h]);
    let sc = rn.matmul_rows(&rs(&head.gather(&ca), &[pn, k, h]));
    let g = fin(m, &sc.add(&pred.matmul_rows(&ps)));
    let dev = dev_on("sm_120", BF16_FORM);
    let f = lower(&g, 0, &[], &dev).unwrap().steps;
    let base = ALL.iter().fold(dev, |d, &e| d.without(e));
    let u = lower(&g, 0, &[], &base).unwrap().steps;
    assert!(ALL.iter().all(|&e| f.iter().any(|s| s.kernel.name() == e)));
    assert_eq!((u.len(), f.len()), (172, 64));
}
