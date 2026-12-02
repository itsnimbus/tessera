use tessera_attention as _;
use tessera_graph::DType::{F32, U32};
use tessera_graph::EntryKind::{Forward, Step};
use tessera_graph::{DType, Dim, Graph, Mask, Port, Role, TensorType};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::{Device, Limits, Platform, Settings, kept, lower};
use tessera_run::{Run, open};
use tessera_run_device::testing::{host, runs};
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::DimName::{self, Context, HeadDim, Heads, KvHeads, Rows, Segments, Seqs};
use tessera_trace::Model;

fn fill(n: usize, mul: usize, off: f32) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * mul + 13) % 29) as f32 - 14.0) * 0.08 + off)
        .collect()
}

fn port(dims: impl Into<tessera_graph::Shape>, dtype: DType) -> Port {
    Port {
        role: Role::Tokens,
        ty: TensorType::new(dims, dtype),
    }
}

fn token_sinks(shape: Vec<usize>) -> Tensor {
    let n = shape.iter().product();
    let mut vals = fill(n, 11, 0.4);
    vals[n - 1] = f32::NEG_INFINITY;
    Tensor::f32(shape, vals)
}

fn check_parity(g: &Graph, inputs: &[Tensor], tag: &str) -> Vec<f32> {
    let want = tessera_interp::run(g, &[], 0, inputs).unwrap()[0]
        .floats()
        .unwrap()
        .to_vec();
    let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
    let (device, settings) = (Device::guess(&host()), Settings::default());
    for passes in [false, true] {
        let dev = if passes {
            device.clone().without("listed_fused")
        } else {
            device.clone()
        };
        let mut runner = open(lower(g, 0, &[], &dev).unwrap(), &settings).unwrap();
        let got = runner.run(&views).unwrap().remove(0);
        for (a, b) in got.floats().unwrap().iter().zip(&want) {
            assert!((a - b).abs() < 1e-5, "{tag} passes={passes}: {a} vs {b}");
        }
    }
    want
}

fn base_case() -> (Vec<Dim>, Port, Tensor, Tensor, [Tensor; 5]) {
    let dims = vec![
        Dim::fixed(Seqs, 2),
        Dim::fixed(Context, 6),
        Dim::fixed(Heads, 4),
        Dim::fixed(KvHeads, 2),
        Dim::fixed(HeadDim, 8),
    ];
    let kv_p = port([Seqs, Context, KvHeads, HeadDim], F32);
    let kt = Tensor::f32(vec![2, 6, 2, 8], fill(192, 37, 0.1));
    let vt = Tensor::f32(vec![2, 6, 2, 8], fill(192, 37, -0.05));
    let qw = Tensor::f32(vec![2, 6, 4, 8], fill(384, 37, 0.0));
    let qr = Tensor::f32(vec![3, 4, 8], fill(96, 23, 0.0));
    let slt = Tensor::u32(vec![3], vec![0, 1, 0]);
    let pot = Tensor::u32(vec![3], vec![0, 4, 5]);
    let idt = Tensor::u32(vec![3, 3], vec![0, 9, 9, 1, 3, 4, 2, 4, 5]);
    (dims, kv_p, kt, vt, [qw, qr, slt, pot, idt])
}

fn ragged_base(dims: &[Dim], kv: &Port, pd: DimName) -> (Model, [Port; 6]) {
    let mut d = dims.to_vec();
    d.extend([Dim::fixed(Rows, 3), Dim::fixed(pd, 3)]);
    let up = port([Rows], U32);
    let ps = [
        port([Rows, Heads, HeadDim], F32),
        kv.clone(),
        kv.clone(),
        up.clone(),
        up,
        port([Rows, pd], U32),
    ];
    (Model::new(d), ps)
}

#[test]
fn attend_sinks_parity() {
    let (dims, kv, kt, vt, [qw, qr, slt, pot, idt]) = base_case();
    let sc = 8f32.sqrt().recip();
    let (sp, qp) = (
        port([Heads], F32),
        port([Seqs, Context, Heads, HeadDim], F32),
    );
    let st_w = Tensor::f32(vec![4], vec![-2.0, 0.5, 3.0, f32::NEG_INFINITY]);
    for mask in [Mask::Causal, Mask::Back(2)] {
        let m = Model::new(dims.clone());
        let [q, k, v, si] = m.entry(Forward, [qp.clone(), kv.clone(), kv.clone(), sp.clone()]);
        let out = m.attend_sinks(mask, sc, [&q, &k, &v], None, &si);
        let ins = [qw.clone(), kt.clone(), vt.clone(), st_w.clone()];
        let tag = format!("whole {mask:?}");
        let wf = check_parity(&m.finish([(Role::Tokens, &out)]), &ins, &tag);
        // Sink = -inf on head 3 matches no-sink attention.
        let mp = Model::new(dims.clone());
        let [pq, pk, pv] = mp.entry(Forward, [qp.clone(), kv.clone(), kv.clone()]);
        let gp = mp.finish([(Role::Tokens, &mp.attend(mask, sc, [&pq, &pk, &pv], None))]);
        let plain = tessera_interp::run(&gp, &[], 0, &ins[..3]).unwrap();
        let pf = plain[0].floats().unwrap();
        for i in 0..12 {
            let h3 = (i * 4 + 3) * 8;
            for d in 0..8 {
                assert!((wf[h3 + d] - pf[h3 + d]).abs() < 1e-6);
            }
        }
    }
    let pd = DimName::named("SinkPicks");
    let st_r = Tensor::f32(vec![4], vec![-1.0, 2.5, 0.0, f32::NEG_INFINITY]);
    let rins = [qr, kt, vt, slt, pot, idt, st_r];
    for picked in [false, true] {
        let (m, [a, b, c, d, e, f]) = ragged_base(&dims, &kv, pd);
        let [q, k, v, sl, po, ids, si] = m.entry(Forward, [a, b, c, d, e, f, sp.clone()]);
        let pk = picked.then_some(&ids);
        let out = m.attend_rows_sinks(Mask::Back(3), sc, [&q, &k, &v], [&sl, &po], pk, &si);
        let tag = format!("ragged picked={picked}");
        check_parity(&m.finish([(Role::Tokens, &out)]), &rins, &tag);
    }
}

#[test]
fn token_sinks_parity() {
    let (mut dims, kv, kt, vt, [qw, qr, slt, pot, idt]) = base_case();
    let (sc, rw) = (8f32.sqrt().recip(), DimName::named("RelWin"));
    dims.push(Dim::fixed(rw, 3));
    let qp = port([Seqs, Context, Heads, HeadDim], F32);
    let (sp, rp) = (
        port([Seqs, Context, Heads], F32),
        port([Seqs, Context, Heads, rw], F32),
    );
    let st = token_sinks(vec![2, 6, 4]);
    let rt = Tensor::f32(vec![2, 6, 4, 3], fill(144, 17, 0.3));
    let wins = [qw.clone(), kt.clone(), vt.clone(), st, rt];
    for mask in [Mask::Causal, Mask::Back(2)] {
        for (ws, wr) in [(true, true), (false, true), (true, false)] {
            let m = Model::new(dims.clone());
            let ps = [qp.clone(), kv.clone(), kv.clone(), sp.clone(), rp.clone()];
            let [q, k, v, si, rel] = m.entry(Forward, ps);
            let b = [ws.then_some(&si), wr.then_some(&rel)];
            let out = m.attend_biased(mask, sc, [&q, &k, &v], None, b);
            let tag = format!("whole {mask:?} s={ws} r={wr}");
            check_parity(&m.finish([(Role::Tokens, &out)]), &wins, &tag);
        }
    }
    // Uniform token sinks and zero bias match per-head sinks.
    let hs = [-2.0, 0.5, 3.0, f32::NEG_INFINITY];
    let m = Model::new(dims.clone());
    let [q, k, v, si, rel] = m.entry(Forward, [qp.clone(), kv.clone(), kv.clone(), sp, rp]);
    let b = [Some(&si), Some(&rel)];
    let out = m.attend_biased(Mask::Causal, sc, [&q, &k, &v], None, b);
    let spread = Tensor::f32(vec![2, 6, 4], hs.repeat(12));
    let zeros = Tensor::f32(vec![2, 6, 4, 3], vec![0.0; 144]);
    let uins = [qw.clone(), kt.clone(), vt.clone(), spread, zeros];
    let got = check_parity(&m.finish([(Role::Tokens, &out)]), &uins, "uniform");
    let m = Model::new(dims.clone());
    let [q, k, v, si] = m.entry(Forward, [qp, kv.clone(), kv.clone(), port([Heads], F32)]);
    let out = m.attend_sinks(Mask::Causal, sc, [&q, &k, &v], None, &si);
    let sins = [qw, kt.clone(), vt.clone(), Tensor::f32(vec![4], hs.into())];
    let want = tessera_interp::run(&m.finish([(Role::Tokens, &out)]), &[], 0, &sins).unwrap();
    for (a, b) in got.iter().zip(want[0].floats().unwrap()) {
        assert!((a - b).abs() < 1e-6, "uniform sinks: {a} vs {b}");
    }
    let pd = DimName::named("SinkPicks");
    let (rsp, rrp) = (port([Rows, Heads], F32), port([Rows, Heads, rw], F32));
    let st = token_sinks(vec![3, 4]);
    let rt = Tensor::f32(vec![3, 4, 3], fill(36, 17, 0.3));
    let rins = [qr, kt, vt, slt, pot, idt, st, rt];
    for (mask, picked) in [
        (Mask::Causal, false),
        (Mask::Back(3), false),
        (Mask::Causal, true),
        (Mask::Back(3), true),
    ] {
        let (m, [a, b, c, d, e, f]) = ragged_base(&dims, &kv, pd);
        let [q, k, v, sl, po, ids, si, rel] =
            m.entry(Forward, [a, b, c, d, e, f, rsp.clone(), rrp.clone()]);
        let (pk, b) = (picked.then_some(&ids), [Some(&si), Some(&rel)]);
        let out = m.attend_rows_biased(mask, sc, [&q, &k, &v], [&sl, &po], pk, b);
        let tag = format!("ragged {mask:?} picked={picked}");
        check_parity(&m.finish([(Role::Tokens, &out)]), &rins, &tag);
    }
}

fn ragged_knob_graph(head_dim: usize) -> Graph {
    let dims = vec![
        Dim::bounded(Seqs, 4),
        Dim::bounded(Rows, 128),
        Dim::bounded(Context, 128),
        Dim::fixed(Heads, 4),
        Dim::fixed(KvHeads, 2),
        Dim::fixed(HeadDim, head_dim as u64),
    ];
    let m = Model::new(dims);
    let (qp, kvp) = (
        port([Rows, Heads, HeadDim], F32),
        port([Rows, KvHeads, HeadDim], F32),
    );
    let up = |role| Port {
        role,
        ty: TensorType::new([Rows], U32),
    };
    let kv = TensorType::new([Seqs, Context, KvHeads, HeadDim], F32);
    let (ks, vs) = (m.kept(kv.clone()), m.kept(kv));
    let ps = [qp, kvp.clone(), kvp, up(Role::Slots), up(Role::Positions)];
    let [q, k, v, s, p] = m.entry(Step, ps);
    let (k, v) = (k.append(&ks, [&s, &p]), v.append(&vs, [&s, &p]));
    let out = m.attend_rows(Mask::Causal, 0.125, [&q, &k, &v], [&s, &p], None);
    m.finish([(Role::Logits, &out)])
}

#[test]
fn flash_rows_knobs() {
    let (g, g128) = (ragged_knob_graph(64), ragged_knob_graph(128));
    let base = Device::guess(&host()).favoring("flash");
    let step_at = |gr: &Graph, d: &Device, rows: u64| {
        let sz = [(Seqs, 4), (Rows, rows), (Context, 64), (Segments, 2)];
        let plan = lower(gr, 0, &sz, d).unwrap();
        plan.steps
            .into_iter()
            .find(|s| s.kernel.name() == "flash_rows")
    };
    let with = |d: &Device, f: &str| {
        let mut n = d.clone();
        n.knobs.parse(f).unwrap();
        n
    };
    let arch = |d: &Device, a: &str| {
        d.clone().on(Platform {
            arch: a.into(),
            ..Platform::assumed(Limits::assumed())
        })
    };

    let k16 = step_at(&g, &base, 32).unwrap().kernel;
    let d32 = with(&base, "flash_rows:bk=32");
    let k32 = step_at(&g, &d32, 32).unwrap().kernel;
    assert_eq!(k16.entry().as_ref(), "flash_rows_64_dense");
    assert_eq!(k32.entry().as_ref(), "flash_rows_64_k32_dense");
    assert!(k16.identity() != k32.identity() && k16.load_key() != k32.load_key());
    assert!(k32.needs().group_bytes > k16.needs().group_bytes);
    let (l16, l32) = (k16.load(8192).unwrap(), k32.load(8192).unwrap());
    assert!((l16.trips - 2.0 * l32.trips).abs() < 1e-6);

    let scoped = with(&base, "flash_rows:bk=32,rows=32..32");
    let sm121 = with(&arch(&base, "sm_121a"), "flash_rows:bk=32,chip=sm_121a");
    let sm90 = arch(&sm121, "sm_90");
    let (mut p64, mut p16) = (d32.clone(), d32.clone());
    (p64.kept, p16.kept) = (kept::named("paged").unwrap(), &kept::PAGED16);
    let mid = with(&base, "flash_rows:bk=24");
    for (gr, dev, rows, want) in [
        (&g, &scoped, 32, Some("flash_rows_64_k32_dense")),
        (&g, &scoped, 16, Some("flash_rows_64_dense")),
        (&g, &sm121, 32, Some("flash_rows_64_k32_dense")),
        (&g, &sm90, 32, Some("flash_rows_64_dense")),
        (&g128, &d32, 32, None),
        (&g128, &p64, 32, Some("flash_rows_128_k32_paged")),
        (&g, &p16, 32, None),
        (&g, &mid, 32, None),
    ] {
        let got = step_at(gr, dev, rows).map(|s| s.kernel.entry());
        assert_eq!(got.as_deref(), want);
    }
    let mut bad = base;
    for flag in ["flash_rows:bk=8", "flash_rows:bk=64"] {
        assert!(bad.knobs.parse(flag).is_err(), "{flag} must fail");
    }

    let mut draws = Noise(91);
    let mut mk = |s: Vec<usize>| {
        let vals = (0..s.iter().product()).map(|_| draws.draw()).collect();
        Tensor::f32(s, vals)
    };
    let slots: Vec<u32> = (0..20).map(|_| 0).chain((0..16).map(|_| 1)).collect();
    let pos: Vec<u32> = (0..20).chain(0..16).collect();
    let n = slots.len();
    let ins = [
        mk(vec![n, 4, 64]),
        mk(vec![n, 2, 64]),
        mk(vec![n, 2, 64]),
        Tensor::u32(vec![n], slots),
        Tensor::u32(vec![n], pos),
    ];
    let want = run_kept(&g, &[], &mut Store::default(), 0, &ins).unwrap();
    let views: Vec<_> = ins.iter().map(Tensor::view).collect();
    let sz = [(Seqs, 4), (Rows, n as u64), (Context, 64), (Segments, 2)];
    for settings in runs() {
        for (bk, entry) in [
            (16u32, "flash_rows_64_dense"),
            (32, "flash_rows_64_k32_dense"),
        ] {
            let mut dev = Device::guess(&settings).favoring("flash");
            dev.knobs.parse(&format!("flash_rows:bk={bk}")).unwrap();
            let plan = lower(&g, 0, &sz, &dev).unwrap();
            let s = plan
                .steps
                .iter()
                .find(|s| s.kernel.name() == "flash_rows")
                .unwrap();
            assert_eq!(s.kernel.entry().as_ref(), entry);
            let mut runner: Box<dyn Run> = open(plan, &settings).unwrap();
            let got = runner.run(&views).unwrap().remove(0);
            let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
            assert!(off < 1e-3, "bk={bk}: off by {off:e}");
        }
    }
}
