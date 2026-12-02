//! QSA block indexer parity across interpreter, CPU and GPU backends.

use tessera_attention as _;
use tessera_graph::DimName::{Context, HeadDim, Heads, KvHeads, Rows, Seqs};
use tessera_graph::{
    DType, Dim, DimExpr, DimName, EntryKind, Graph, Mask, PathSeg, Port, Qsa, Role, TensorType,
};
use tessera_interp::{Store, Tensor, run, run_kept};
use tessera_kernels as _;
use tessera_lower::form::BF16_FORM;
use tessera_lower::kept::{self, Layout};
use tessera_lower::{Device, Pins, Source, lower};
use tessera_run::{Run, open};
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, fill, max_abs_diff};
use tessera_trace::Model;

const IH: DimName = DimName::named("IndexHeads");
const ID: DimName = DimName::named("IndexDim");
const IBD: DimName = DimName::named("IndexBlockDim");
const LAYS: [&'static dyn Layout; 3] = [kept::DENSE, &kept::PAGED16, kept::INTERLEAVED];

fn qsa_cfg(budget: u32, rotary: u32) -> Qsa {
    Qsa {
        compress: 2,
        budget,
        rotary,
        theta: 1e4,
        eps: 1e-6,
        ragged: false,
        block_cache: None,
    }
}

fn qsa_graph(seqs: u64, ctx: u64, cfg: Qsa, ragged: bool, cached: bool, mode: u8) -> Graph {
    let mut dims = vec![Dim::bounded(Seqs, seqs), Dim::bounded(Context, ctx)];
    let fixed = [(Heads, 4), (KvHeads, 2), (HeadDim, 8), (IH, 2), (ID, 16)];
    dims.extend(fixed.map(|(n, v)| Dim::fixed(n, v)));
    dims.extend(ragged.then(|| Dim::bounded(Rows, ctx)));
    dims.extend(cached.then(|| Dim::fixed(IBD, 16 / u64::from(cfg.compress))));
    let m = Model::new(dims);
    let ty = |s: &[DimName]| {
        TensorType::new(
            s.iter().map(|&d| DimExpr::from(d)).collect::<Vec<_>>(),
            DType::F32,
        )
    };
    let kn_w = (mode != 2).then(|| m.weight(&[PathSeg::Field("k_norm".into())], ty(&[ID])));
    let lead: &[DimName] = if ragged { &[Rows] } else { &[Seqs, Context] };
    let pt = |role, ty| Port { role, ty };
    let tp = |t: &[DimName]| pt(Role::Tokens, ty(&[lead, t].concat()));
    let shapes: [&[DimName]; 5] = [
        &[IH, ID],
        &[ID],
        &[Heads, HeadDim],
        &[KvHeads, HeadDim],
        &[KvHeads, HeadDim],
    ];
    let p = shapes.map(tp);
    let (out, picked) = if !ragged {
        let [qi, kr, q, k, v] = m.entry(EntryKind::Forward, p);
        let idx = m.qsa(cfg, [&qi, &kr, kn_w.as_ref().unwrap()]);
        (m.attend(Mask::Causal, 0.25, [&q, &k, &v], Some(&idx)), idx)
    } else {
        let u = |role| pt(role, TensorType::new([Rows], DType::U32));
        let ([p0, p1, p2, p3, p4], sp, pp) = (p, u(Role::Slots), u(Role::Positions));
        let ([qi, kr, q, k, v, sl, pos], kn) = if mode == 2 {
            let kp = pt(Role::Tokens, ty(&[ID]));
            let [a, b, c, d, e, f, g, kn] =
                m.entry(EntryKind::Step, [p0, p1, p2, p3, p4, sp, pp, kp]);
            ([a, b, c, d, e, f, g], kn)
        } else {
            (
                m.entry(EntryKind::Step, [p0, p1, p2, p3, p4, sp, pp]),
                kn_w.unwrap(),
            )
        };
        let (kv, by) = (ty(&[Seqs, Context, KvHeads, HeadDim]), [&sl, &pos]);
        let kr_a = kr.append(&m.kept(ty(&[Seqs, Context, ID])), by);
        let kr_in = if mode == 1 { kr_a.scale(1.0) } else { kr_a };
        let (k_a, v_a) = (k.append(&m.kept(kv.clone()), by), v.append(&m.kept(kv), by));
        let idx = if cached {
            let bk = m.kept(ty(&[Seqs, Context, IBD]));
            m.qsa_rows_cached(cfg, [&qi, &kr_in, &kn], by, &bk)
        } else {
            m.qsa_rows(cfg, [&qi, &kr_in, &kn], by)
        };
        (
            m.attend_rows(Mask::Causal, 0.25, [&q, &k_a, &v_a], by, Some(&idx)),
            idx,
        )
    };
    m.finish([(Role::Logits, &out), (Role::Keys, &picked)])
}

fn run_v(r: &mut dyn Run, feeds: &[Tensor]) -> Vec<Tensor> {
    r.run(&feeds.iter().map(Tensor::view).collect::<Vec<_>>())
        .unwrap()
}

fn each_kept(
    g: &Graph,
    sz: &[(DimName, u64)],
    lays: &[&'static dyn Layout],
    bf16s: &[bool],
    w: &[Tensor],
    cached: bool,
    mut f: impl FnMut(&mut dyn Run, bool, &str),
) {
    for st in runs() {
        for &lay in lays {
            for &bf16 in bf16s {
                if bf16 && lay.name() == "interleaved" {
                    continue;
                }
                let mut dev = Device::guess(&st);
                dev.kept = lay;
                if bf16 {
                    dev = dev.pinned(Pins::all(BF16_FORM));
                }
                let plan = lower(g, 0, sz, &dev).unwrap();
                let has = |p: &str| {
                    plan.steps.iter().any(
                        |s| matches!(s.kernel.source(), Source::Made(b) if b.entry.starts_with(p)),
                    )
                };
                assert_eq!(has("plan_qsa_keys_inc_"), cached);
                assert_eq!(has("plan_qsa_score_cached_"), cached);
                let tables = [plan.table, plan.index_table];
                let mut r = open(plan, &st).unwrap();
                for (i, t) in w.iter().enumerate() {
                    r.load(i as u32, t.view()).unwrap();
                }
                for tbl in tables.into_iter().flatten() {
                    let b: Vec<u8> = (0..tbl.len as u32)
                        .rev()
                        .flat_map(u32::to_le_bytes)
                        .collect();
                    r.held_mut().upload(tbl, &b).unwrap();
                }
                let tag = format!("{} {} bf16={bf16}", r.device(), lay.name());
                f(&mut *r, bf16, &tag);
            }
        }
    }
}

fn fill_all(g: &Graph, sz: &[(DimName, u64)], seed: u64) -> (Vec<Tensor>, Vec<Tensor>) {
    let mut n = Noise(seed);
    let mut mk = |t: &TensorType| fill(g, t, sz, &mut n).unwrap();
    let w = g.weights.iter().map(|w| mk(&w.ty)).collect();
    (w, g.entries[0].inputs.iter().map(|p| mk(&p.ty)).collect())
}

#[test]
fn qsa_whole_matches_interp() {
    for (ctx, budget, bf16) in [(10u64, 4u32, false), (6, 8, false), (10, 4, true)] {
        let g = qsa_graph(2, ctx, qsa_cfg(budget, 8), false, false, 0);
        let sz = [(Seqs, 2), (Context, ctx)];
        let (w, ins) = fill_all(&g, &sz, 13 + ctx);
        let want = run(&g, &w, 0, &ins).unwrap();
        each_kept(&g, &sz, &[kept::DENSE], &[bf16], &w, false, |r, _, _| {
            let got = run_v(r, &ins);
            if !bf16 {
                assert_eq!(got[1].indices().unwrap(), want[1].indices().unwrap());
            }
            let off = max_abs_diff(got[0].floats().unwrap(), want[0].floats().unwrap());
            assert!(off < if bf16 { 5e-2 } else { 1e-4 }, "{ctx} {bf16}: {off}");
        });
    }
}

fn slice_feeds(ins: &[Tensor], ctx: usize, pairs: &[(usize, usize)]) -> Vec<Tensor> {
    let mut f: Vec<_> = ins
        .iter()
        .map(|t| {
            let (w, src) = (t.shape[2..].iter().product::<usize>(), t.floats().unwrap());
            let d = pairs
                .iter()
                .flat_map(|&(s, p)| &src[(s * ctx + p) * w..][..w])
                .copied()
                .collect();
            Tensor::f32([&[pairs.len()][..], &t.shape[2..]].concat(), d)
        })
        .collect();
    for col in [0usize, 1] {
        f.push(Tensor::u32(
            vec![pairs.len()],
            pairs.iter().map(|p| [p.0, p.1][col] as u32).collect(),
        ));
    }
    f
}

fn check_ragged(
    seed: u64,
    ctx: usize,
    cached: bool,
    lays: &[&'static dyn Layout],
    bf16s: &[bool],
    ow: Option<usize>,
) {
    let cfg = qsa_cfg(4, 8);
    let (fwd, step) = (
        qsa_graph(2, ctx as u64, cfg, false, false, 0),
        qsa_graph(2, 16, cfg, true, cached, 0),
    );
    let (w, ins) = fill_all(&fwd, &[(Seqs, 2), (Context, ctx as u64)], seed);
    let want = run(&fwd, &w, 0, &ins).unwrap();
    let (wo, wi, pk) = (
        want[0].floats().unwrap(),
        want[1].indices().unwrap(),
        cfg.picks() as usize,
    );
    let chunks: Vec<Vec<(usize, usize)>> = [(0..5, 0..3), (5..8, 3..8), (8..ctx, 8..ctx)]
        .into_iter()
        .map(|(r0, r1)| r0.map(|p| (0, p)).chain(r1.map(|p| (1, p))).collect())
        .collect();
    let verify = |got: &[Tensor], pairs: &[(usize, usize)], tol: f32, ids: bool, tag: &str| {
        let (go, gi) = (got[0].floats().unwrap(), got[1].indices().unwrap());
        for (i, &(s, p)) in pairs.iter().enumerate() {
            let at = s * ctx + p;
            if ids {
                assert_eq!(&gi[i * pk..][..pk], &wi[at * pk..][..pk], "{tag}");
            }
            assert!(
                max_abs_diff(&go[i * 32..][..32], &wo[at * 32..][..32]) < tol,
                "{tag}"
            );
        }
    };
    let mut store = Store::default();
    for ch in &chunks {
        let out = run_kept(&step, &w, &mut store, 0, &slice_feeds(&ins, ctx, ch)).unwrap();
        verify(&out, ch, 1e-5, true, "interp");
    }
    let sz = [(Seqs, 2), (Rows, 8), (Context, 16)];
    let run_chunks = if cached { &chunks[..] } else { &chunks[..2] };
    each_kept(&step, &sz, lays, bf16s, &w, cached, |r, bf16, tag| {
        let tol = if bf16 { 5e-2 } else { 1e-4 };
        for (ci, ch) in run_chunks.iter().enumerate() {
            if ow == Some(ci) {
                let mut bogus = slice_feeds(&ins, ctx, ch);
                let n = bogus[1].floats().unwrap().len();
                bogus[1] = Tensor::f32(bogus[1].shape.clone(), vec![-7.0; n]);
                let _ = run_v(r, &bogus);
            }
            verify(&run_v(r, &slice_feeds(&ins, ctx, ch)), ch, tol, !bf16, tag);
        }
    });
}

#[test]
fn qsa_ragged_and_cached() {
    check_ragged(29, 11, false, &[kept::DENSE], &[false], None);
    check_ragged(41, 12, true, &LAYS, &[false, true], Some(1));
}

#[test]
fn qsa_cached_nonfinal_overwrite() {
    let w = [Tensor::f32(vec![16], vec![0.0; 16])];
    let feed = |pos: &[u32], rw: bool, kn: Option<f32>| {
        let n = pos.len();
        let (mut q, mut k) = (vec![0.0f32; n * 32], vec![0.0f32; n * 16]);
        for (i, &p) in pos.iter().enumerate() {
            q[i * 32 + 8] = 1.0;
            k[i * 16 + 8] = [1.0, -1.0, -5.0][if rw { 2 } else { usize::from(p >= 4) }];
        }
        let z = |(a, b)| Tensor::f32(vec![n, a, b], vec![0.0; n * a * b]);
        let mut out = vec![Tensor::f32(vec![n, 2, 16], q), Tensor::f32(vec![n, 16], k)];
        out.extend([(4, 8), (2, 8), (2, 8)].map(z));
        out.extend([vec![0; n], pos.to_vec()].map(|v| Tensor::u32(vec![n], v)));
        out.extend(kn.map(|v| Tensor::f32(vec![16], vec![v; 16])));
        out
    };
    let sz = [(Seqs, 1), (Rows, 1), (Context, 16)];
    for (c, m, run_dev) in [
        (false, 0, false),
        (true, 0, true),
        (true, 1, true),
        (false, 2, false),
        (true, 2, true),
    ] {
        let gr = qsa_graph(1, 16, qsa_cfg(2, 0), true, c, m);
        let (ok, dk) = (c && m == 0, m == 2);
        let (wt, k0, k1, want) = match dk {
            true => (&[][..], Some(0.0), Some(-2.0), [4, 5, 6]),
            false => (&w[..], None, None, [2, 3, 6]),
        };
        let mut s = Store::default();
        run_kept(&gr, wt, &mut s, 0, &feed(&[0, 1, 2, 3, 4, 5], false, k0)).unwrap();
        if !dk {
            run_kept(&gr, wt, &mut s, 0, &feed(&[0], true, k0)).unwrap();
        }
        let got = run_kept(&gr, wt, &mut s, 0, &feed(&[6], false, k1)).unwrap();
        assert_eq!(got[1].indices().unwrap(), &want);
        if run_dev {
            let ls = if ok { &LAYS[..] } else { &[kept::DENSE][..] };
            each_kept(&gr, &sz, ls, &[false, true], wt, ok, |r, _, t| {
                (0..6).for_each(|p| drop(run_v(r, &feed(&[p], false, k0))));
                if !dk {
                    run_v(r, &feed(&[0], true, k0));
                }
                let got = run_v(r, &feed(&[6], false, k1));
                assert_eq!(got[1].indices().unwrap(), &want, "{t}");
            });
        }
    }
}
