//! Lowering, knob, and CUDA parity tests for `cuda_delta_tree_wy`.

mod common;
use common::{cuda_plat, step_text, to_f32, tuned};
use tessera_cuda_kernels as _;
use tessera_graph::DType::{self, Bf16 as Bf, F16 as Fh, F32};
use tessera_graph::{Bf16, DimName::HeadDim, DimName::Rows, F16, Graph, Op};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_kernels as _;
use tessera_lower::Compute::{self, Bf16 as Cbf, Exact};
use tessera_lower::form::{BF16_FORM, F32_FORM, named};
use tessera_lower::{Arg, Backend, COMMIT, Device, GUESS, Limits, PEEK, Pick, Pins, Plan};
use tessera_lower::{Settings, Source, knob_faults, lower, module::bare_bounds};
use tessera_run::{Run, open};
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32, graphs::ragged_delta, max_abs_diff};

type T7 = [Tensor; 7];
const TWY: &str = "cuda_delta_tree_wy_128";
const ALL: &[&str] = &[
    "cuda_delta_tree_wy:min_rows=2",
    "cuda_delta_tree_wy:min_slot_rows=0",
];

fn dev(arch: &str, kb: usize, c: Compute, pins: Pins) -> Device {
    let mut l = Limits::assumed();
    (l.group_bytes, l.dynamic_group_bytes) = (kb * 1024, 99 * 1024);
    let d = Device::guess(&Settings::default()).on(cuda_plat([arch, arch], l, 48, 273e9));
    d.with_compute(c).pinned(pins)
}

fn dg(seqs: u64, dims: [u64; 4], dt: DType, odt: DType) -> Graph {
    let mut g = ragged_delta(seqs, dims, 128);
    for p in &mut g.entries[0].inputs[..5] {
        p.ty.dtype = dt;
    }
    for n in g.nodes.iter_mut().filter(|n| n.ty.dtype == F32) {
        let is_in = matches!(n.op, Op::Input { .. });
        n.ty.dtype = if is_in { dt } else { odt };
    }
    g
}

fn pack(sh: &[usize], dt: DType, xs: &[f32]) -> (Tensor, Tensor) {
    let enc = |x: f32| match dt {
        Bf => (Bf16::from(x).0.to_le_bytes(), f32::from(Bf16::from(x))),
        _ => (F16::from(x).0.to_le_bytes(), f32::from(F16::from(x))),
    };
    let (b, r): (Vec<_>, Vec<_>) = xs.iter().map(|&x| enc(x)).unzip();
    let t = Tensor::from_bytes(sh.into(), dt, b.as_flattened());
    (t, Tensor::f32(sh.into(), r))
}

fn batch(dm: [usize; 4], sl: &[u32], po: &[u32], dt: DType, sd: u64) -> (T7, T7) {
    let ([h, kh, dk, dv], n, mut r) = (dm, sl.len(), Noise(sd));
    let mut mk = |sh: &[usize], f: fn(f32) -> f32| {
        let v: Vec<f32> = (0..sh.iter().product()).map(|_| f(r.draw())).collect();
        pack(sh, dt, &v)
    };
    let (qt, qr) = mk(&[n, kh, dk], |x| x * 0.1);
    let (kt, kr) = mk(&[n, kh, dk], |x| x * 0.08);
    let (vt, vr) = mk(&[n, h, dv], |x| x * 0.25);
    let (gt, gr) = mk(&[n, h], |x| -0.05 - 0.15 * x.abs());
    let (bt, br) = mk(&[n, h], |x| 0.1 + 0.2 * x.abs());
    let u = |xs: &[u32]| Tensor::u32(vec![n], xs.into());
    let (s, p) = (u(sl), u(po));
    let a = [qt, kt, vt, gt, bt, s.clone(), p.clone()];
    (a, [qr, kr, vr, gr, br, s, p])
}

fn take(rf: &T7, rs: &[usize]) -> T7 {
    std::array::from_fn(|j| {
        let (b, mut sh) = (rf[j].bytes(), rf[j].shape.clone());
        let (rw, mut v) = (b.len() / sh[0], vec![]);
        sh[0] = rs.len();
        rs.iter().for_each(|&i| v.extend(&b[i * rw..][..rw]));
        Tensor::from_bytes(sh, rf[j].dtype(), &v)
    })
}

fn ref_y(g: &Graph, s: &mut Store, x: &T7) -> Vec<f32> {
    let y = run_kept(g, &[], s, 0, x).unwrap().remove(0);
    y.floats().unwrap().to_vec()
}

fn ok(g: &[f32], w: &[f32], tag: &str) {
    let (d, c) = (max_abs_diff(g, w), cosine_f32(g, w));
    eprintln!("PARITY {tag}: n={} max_abs={d:.3e} cos={c:.7}", g.len());
    let fin = g.iter().all(|x| x.is_finite());
    assert!(d < 8e-3 && c > 0.999 && fin, "{tag}");
}

fn run_ok(r: &mut dyn Run, gr: &Graph, st: &mut Store, xy: &(T7, T7), t: &str) {
    let vs: Vec<_> = xy.0.iter().map(Tensor::view).collect();
    ok(&to_f32(&r.run(&vs).unwrap()[0]), &ref_y(gr, st, &xy.1), t);
}

#[test]
fn twy_lowering_gates() {
    let cu = include_str!("../src/delta_tree_wy.cu");
    assert!(knob_faults().is_empty() && bare_bounds(cu, Backend::Cuda) == 0);
    let pin = |f, o| Pins::all(f).activations(f).outputs(o);
    let d1 = |p| dev("sm_121", 48, Cbf, p);
    let (p_bf, q4) = (pin(BF16_FORM, BF16_FORM), dg(1, [32, 16, 128, 128], Bf, Bf));
    let (s1, s0) = (d1(p_bf.clone()), dev("sm_120", 48, Cbf, p_bf.clone()));
    let is_e = |p: &Plan, i: usize, w| matches!(p.steps[i].kernel.source(), Source::Fixed { entry, .. } if entry == w);
    let hit =
        |g: &Graph, r, d: &Device, w| lower(g, 0, &[(Rows, r)], d).is_ok_and(|p| is_e(&p, 0, w));
    let _ = [4, 16, 32, 64].map(|r| assert!(hit(&q4, r, &s1, TWY) && hit(&q4, r, &s0, TWY)));
    assert!(!hit(&q4, 1, &s1, TWY) && !hit(&q4, 2, &s1, TWY));
    let d_f16 = d1(Pins::all(named("f16").unwrap()).outputs(BF16_FORM));
    let (d_mx, df) = (d1(pin(BF16_FORM, F32_FORM)), d1(pin(F32_FORM, F32_FORM)));
    assert!(hit(&dg(2, [4, 2, 128, 24], Fh, Bf), 16, &d_f16, TWY));
    assert!(hit(&dg(1, [32, 16, 128, 128], Bf, F32), 16, &d_mx, TWY));
    let g32 = ragged_delta(2, [4, 2, 128, 128], 32);
    assert!(hit(&g32, 16, &df, "cuda_delta_dec128"));
    let no_d = |a, kb, c| !hit(&q4, 16, &dev(a, kb, c, p_bf.clone()), TWY);
    assert!(no_d("sm_121", 48, Exact) && no_d("sm_75", 48, Cbf) && no_d("sm_121", 32, Cbf));
    let mut gvd = dg(2, [4, 2, 128, 128], Bf, Bf);
    gvd.entries[0].inputs[3].ty.shape.0.push(HeadDim.into());
    gvd.nodes[3].ty.shape.0.push(HeadDim.into());
    let no_g = |dm| !hit(&dg(2, dm, Bf, Bf), 16, &s1, TWY);
    assert!(!hit(&gvd, 16, &s1, TWY) && no_g([4, 2, 64, 128]) && no_g([4, 2, 128, 20]));
    // Multi-slot C<=16 single-row yields guess to dec_fast.
    let (q30, g20) = (dg(30, [32, 16, 128, 128], Bf, Bf), GUESS * 0.20);
    let lo = |g: &Graph, sz: &[(_, u64)], d: &Device| lower(g, 0, sz, d).unwrap();
    let g_of = |g, sz, d| lo(g, sz, d).steps[0].kernel.guess();
    assert!(g_of(&q30, &[(Rows, 8)], &s1) > g20 && g_of(&q30, &[(Rows, 17)], &s1) < g20);
    assert!(g_of(&q30, &[(Rows, 16), (PEEK, 1)], &s1) < g20 && g_of(&q4, &[(Rows, 4)], &s1) < g20);
    let td = |d, s| tuned(d, &[s]);
    let d_all = tuned(&s1, ALL);
    assert!(hit(&q4, 2, &d_all, TWY) && g_of(&q30, &[(Rows, 8)], &d_all) < g20);
    let pk = lo(&q4, &[(Rows, 16), (PEEK, 1)], &s1);
    let cm = pk.commit().start;
    let is_v = |i: usize, v: u32| {
        let l = pk.steps[i].kernel.launches(&pk.steps[i]);
        matches!(&l[0].args[16], Arg::Value(b) if b.as_slice() == v.to_ne_bytes())
    };
    assert!(is_e(&pk, 0, TWY) && is_e(&pk, cm, TWY) && is_v(0, 0) && is_v(cm, 1));
    let d_m = td(&s1, "cuda_delta_tree_wy:min_rows=8");
    let cap = "cuda_delta_tree_wy:max_rows=16,chip=sm_121";
    assert!(!hit(&q4, 4, &d_m, TWY) && hit(&q4, 8, &d_m, TWY));
    assert!(!hit(&q4, 32, &td(&s1, cap), TWY) && hit(&q4, 32, &td(&s0, cap), TWY));
    let txt = |d| step_text(&lo(&q4, &[(Rows, 16)], d).steps[0]);
    let d_g1 = td(&s1, "delta_tree_wy:twy_groups=1");
    assert!(txt(&s1).contains("TWY_GROUPS 2\n") && txt(&d_g1).contains("TWY_GROUPS 1\n"));
}

#[test]
fn cuda_twy_parity() {
    let cuda = |s: &Settings| s.backend == Pick::Gpu(Backend::Cuda);
    let Some(set) = runs().into_iter().find(cuda) else {
        return;
    };
    let base = tuned(&Device::guess(&set).with_compute(Cbf), ALL);
    let pin = |f, o| base.clone().pinned(Pins::all(f).activations(f).outputs(o));
    let (d_bf, d_mx) = (pin(BF16_FORM, BF16_FORM), pin(BF16_FORM, F32_FORM));
    let d_f16 = base.pinned(Pins::all(named("f16").unwrap()).outputs(BF16_FORM));
    let is_twy = |p: &Plan| matches!(p.steps[0].kernel.source(), Source::Fixed { entry: TWY, .. });
    let (dm, dm64) = ([4usize, 2, 128, 128], [4u64, 2, 128, 128]);
    let (g_bf, g_ref) = (dg(4, dm64, Bf, Bf), ragged_delta(4, dm64, 128));
    let lp = |n: usize| lower(&g_bf, 0, &[(Rows, n as u64)], &d_bf).unwrap();
    let mut st = Store::default();
    let mut run = open(lp(16), &set).unwrap();
    for (i, n) in [16usize, 2, 33, 48, 64].into_iter().enumerate() {
        let (div, off) = (if n == 2 { 1 } else { 2 }, 100 * u32::from(i > 0));
        let sl: Vec<u32> = (0..n).map(|r| (r % div) as u32).collect();
        let mut po: Vec<u32> = (0..n).map(|r| (r / div) as u32 + off).collect();
        (n >= 33).then(|| (po[10], po[12], po[24]) = (po[8], 0, 0));
        let (xy, p) = (batch(dm, &sl, &po, Bf, 100 + i as u64), lp(n));
        assert!(is_twy(&p));
        run.replan(&p).unwrap();
        run_ok(run.as_mut(), &g_ref, &mut st, &xy, &format!("ml_{n}"));
    }
    let pk = batch(dm, &[0; 16], &(200..216).collect::<Vec<_>>(), Bf, 201);
    let p_pk = lower(&g_bf, 0, &[(Rows, 16), (PEEK, 1)], &d_bf).unwrap();
    assert!(is_twy(&p_pk));
    run.replan(&p_pk).unwrap();
    let pkv: Vec<_> = pk.0.iter().map(Tensor::view).collect();
    run.feed(&pkv).unwrap();
    let (fwd, out) = (run.plan().forward(), run.plan().outputs[0].slot);
    run.submit(fwd).unwrap();
    let gp = to_f32(&run.read(out).unwrap());
    ok(&gp, &ref_y(&g_ref, &mut st.clone(), &pk.1), "peek");
    run.bind(COMMIT, 6);
    run.submit(p_pk.commit()).unwrap();
    ref_y(&g_ref, &mut st, &take(&pk.1, &[0, 1, 2, 3, 4, 5]));
    let (nx, p4) = (batch(dm, &[0; 4], &[206, 207, 208, 209], Bf, 202), lp(4));
    assert!(is_twy(&p4));
    run.replan(&p4).unwrap();
    run_ok(run.as_mut(), &g_ref, &mut st, &nx, "cm");
    let (so, po) = ([1, u32::MAX, 2, u32::MAX], [u32::MAX, 0, 0, 0]);
    let oor = batch(dm, &so, &po, Bf, 301);
    let wo = ref_y(&g_ref, &mut st, &take(&oor.1, &[0, 2]));
    let ov: Vec<_> = oor.0.iter().map(Tensor::view).collect();
    let go = to_f32(&run.run(&ov).unwrap()[0]);
    ok(&go[..512], &wo[..512], "oor0");
    ok(&go[1024..1536], &wo[512..1024], "oor2");
    let mut fg = batch(dm, &[0; 4], &[210, 211, 212, 213], Bf, 501);
    (fg.0[3], fg.1[3]) = pack(&[4, 4], Bf, &[0.05; 16]);
    run_ok(run.as_mut(), &g_ref, &mut st, &fg, "fb_g");
    let mut fk = batch(dm, &[0; 4], &[214, 215, 216, 217], Bf, 502);
    let mut qk = vec![0.0; 8 * 128];
    (0..4).for_each(|r| (qk[r * 256 + r], qk[r * 256 + 128 + r]) = (2.0, 2.0));
    let (q1, q2) = pack(&[4, 2, 128], Bf, &qk);
    (fk.0[0], fk.0[1], fk.1[0], fk.1[1]) = (q1.clone(), q1, q2.clone(), q2);
    (fk.0[4], fk.1[4]) = pack(&[4, 4], Bf, &[1.0; 16]);
    run_ok(run.as_mut(), &g_ref, &mut st, &fk, "fb_kk");
    let fa = batch(dm, &[0; 4], &[218, 219, 220, 221], Bf, 503);
    run_ok(run.as_mut(), &g_ref, &mut st, &fa, "fb_after");
    for (n, off, sd) in [(33usize, 222u32, 601u64), (80, 255, 602)] {
        let po: Vec<u32> = (off..off + n as u32).collect();
        let (xy, p) = (batch(dm, &vec![0; n], &po, Bf, sd), lp(n));
        assert!(is_twy(&p));
        run.replan(&p).unwrap();
        run_ok(run.as_mut(), &g_ref, &mut st, &xy, &format!("carry_{n}"));
    }
    let p16: Vec<u32> = (0..16).collect();
    for (tag, d_u, dt, odt, d4) in [
        ("f16_w24", &d_f16, Fh, Bf, [4u64, 2, 128, 24]),
        ("mx_q4", &d_mx, Bf, F32, [32, 16, 128, 128]),
    ] {
        let (gi, gr) = (dg(2, d4, dt, odt), ragged_delta(2, d4, 64));
        let xy = batch(d4.map(|x| x as usize), &[0; 16], &p16, dt, 401);
        let p = lower(&gi, 0, &[(Rows, 16)], d_u).unwrap();
        assert!(is_twy(&p));
        let mut r = open(p, &set).unwrap();
        run_ok(&mut *r, &gr, &mut Store::default(), &xy, tag);
    }
}
