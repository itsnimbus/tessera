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

fn qsa_graph(seqs: u64, ctx: u64, cfg: Qsa, ragged: bool, cached: bool, wrap: bool) -> Graph {
    let mut dims = vec![Dim::bounded(Seqs, seqs), Dim::bounded(Context, ctx)];
    for (n, v) in [(Heads, 4), (KvHeads, 2), (HeadDim, 8), (IH, 2), (ID, 16)] {
        dims.push(Dim::fixed(n, v));
    }
    dims.extend(ragged.then(|| Dim::bounded(Rows, ctx)));
    dims.extend(cached.then(|| Dim::fixed(IBD, 16 / u64::from(cfg.compress))));
    let m = Model::new(dims);
    let ty = |s: &[DimName]| {
        TensorType::new(
            s.iter().copied().map(DimExpr::from).collect::<Vec<_>>(),
            DType::F32,
        )
    };
    let kn = m.weight(&[PathSeg::Field("k_norm".into())], ty(&[ID]));
    let lead: &[DimName] = if ragged { &[Rows] } else { &[Seqs, Context] };
    let tp = |t: &[DimName]| Port {
        role: Role::Tokens,
        ty: ty(&[lead, t].concat()),
    };
    let p = [
        &[IH, ID][..],
        &[ID],
        &[Heads, HeadDim],
        &[KvHeads, HeadDim],
        &[KvHeads, HeadDim],
    ]
    .map(tp);
    let (out, picked) = if !ragged {
        let [qi, kr, q, k, v] = m.entry(EntryKind::Forward, p);
        let idx = m.qsa(cfg, [&qi, &kr, &kn]);
        (m.attend(Mask::Causal, 0.25, [&q, &k, &v], Some(&idx)), idx)
    } else {
        let u = |role| Port {
            role,
            ty: TensorType::new([Rows], DType::U32),
        };
        let [p0, p1, p2, p3, p4] = p;
        let ps = [p0, p1, p2, p3, p4, u(Role::Slots), u(Role::Positions)];
        let [qi, kr, q, k, v, sl, pos] = m.entry(EntryKind::Step, ps);
        let (kv, by) = (ty(&[Seqs, Context, KvHeads, HeadDim]), [&sl, &pos]);
        let kr_a = kr.append(&m.kept(ty(&[Seqs, Context, ID])), by);
        let kr_in = if wrap { kr_a.scale(1.0) } else { kr_a };
        let (k_a, v_a) = (k.append(&m.kept(kv.clone()), by), v.append(&m.kept(kv), by));
        let idx = if cached {
            m.qsa_rows_cached(
                cfg,
                [&qi, &kr_in, &kn],
                by,
                &m.kept(ty(&[Seqs, Context, IBD])),
            )
        } else {
            m.qsa_rows(cfg, [&qi, &kr_in, &kn], by)
        };
        let o = m.attend_rows(Mask::Causal, 0.25, [&q, &k_a, &v_a], by, Some(&idx));
        (o, idx)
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
        let g = qsa_graph(2, ctx, qsa_cfg(budget, 8), false, false, false);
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
            let mut sh = vec![pairs.len()];
            sh.extend_from_slice(&t.shape[2..]);
            Tensor::f32(sh, d)
        })
        .collect();
    for col in [0usize, 1] {
        let v = pairs.iter().map(|p| [p.0, p.1][col] as u32).collect();
        f.push(Tensor::u32(vec![pairs.len()], v));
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
    let fwd = qsa_graph(2, ctx as u64, cfg, false, false, false);
    let step = qsa_graph(2, 16, cfg, true, cached, false);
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
            if ids {
                assert_eq!(
                    &gi[i * pk..][..pk],
                    &wi[(s * ctx + p) * pk..][..pk],
                    "{tag}"
                );
            }
            assert!(
                max_abs_diff(&go[i * 32..][..32], &wo[(s * ctx + p) * 32..][..32]) < tol,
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
    let feed = |pos: &[u32], rw: bool| {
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
        out
    };
    let [u, c, cw] = [(false, false), (true, false), (true, true)]
        .map(|(cached, wrap)| qsa_graph(1, 16, qsa_cfg(2, 0), true, cached, wrap));
    for g in [&u, &c, &cw] {
        let mut s = Store::default();
        for (p, rw) in [(&[0, 1, 2, 3, 4, 5][..], false), (&[0], true)] {
            run_kept(g, &w, &mut s, 0, &feed(p, rw)).unwrap();
        }
        let got = run_kept(g, &w, &mut s, 0, &feed(&[6], false)).unwrap();
        assert_eq!(got[1].indices().unwrap(), &[2, 3, 6]);
    }
    let (sz, bf) = ([(Seqs, 1), (Rows, 1), (Context, 16)], &[false, true]);
    for (g, ls, ok) in [(&c, &LAYS[..], true), (&cw, &[kept::DENSE][..], false)] {
        each_kept(g, &sz, ls, bf, &w, ok, |r, _, t| {
            for p in 0..6 {
                run_v(r, &feed(&[p], false));
            }
            run_v(r, &feed(&[0], true));
            assert_eq!(
                run_v(r, &feed(&[6], false))[1].indices().unwrap(),
                &[2, 3, 6],
                "{t}"
            );
        });
    }
}
