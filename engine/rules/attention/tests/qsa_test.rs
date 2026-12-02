//! QSA block indexer parity across interpreter, CPU and GPU backends.

use tessera_attention as _;
use tessera_graph::DimName::{Context, HeadDim as Hd, Heads, KvHeads as Kv, Rows, Seqs};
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

fn ty(s: &[DimName]) -> TensorType {
    let ds: Vec<DimExpr> = s.iter().copied().map(Into::into).collect();
    TensorType::new(ds, DType::F32)
}

fn qsa_graph(seqs: u64, ctx: u64, cfg: Qsa, ragged: bool, cached: bool, mode: u8) -> Graph {
    let mut dims = vec![Dim::bounded(Seqs, seqs), Dim::bounded(Context, ctx)];
    let fixed = [(Heads, 4), (Kv, 2), (Hd, 8), (IH, 2), (ID, 16)];
    dims.extend(fixed.map(|(n, v)| Dim::fixed(n, v)));
    dims.extend(ragged.then(|| Dim::bounded(Rows, ctx)));
    dims.extend(cached.then(|| Dim::fixed(IBD, 16 / u64::from(cfg.compress))));
    let m = Model::new(dims);
    let kn_w = (mode != 2).then(|| m.weight(&[PathSeg::Field("k_norm".into())], ty(&[ID])));
    let lead: &[DimName] = if ragged { &[Rows] } else { &[Seqs, Context] };
    let pt = |role, ty| Port { role, ty };
    let tp = |t: &[DimName]| pt(Role::Tokens, ty(&[lead, t].concat()));
    let [p0, p1, p2, p3, p4] = [&[IH, ID][..], &[ID], &[Heads, Hd], &[Kv, Hd], &[Kv, Hd]].map(tp);
    let (out, picked) = if !ragged {
        let [qi, kr, q, k, v] = m.entry(EntryKind::Forward, [p0, p1, p2, p3, p4]);
        let idx = m.qsa(cfg, [&qi, &kr, kn_w.as_ref().unwrap()]);
        (m.attend(Mask::Causal, 0.25, [&q, &k, &v], Some(&idx)), idx)
    } else {
        let u = |role| pt(role, TensorType::new([Rows], DType::U32));
        let (sp, pp) = (u(Role::Slots), u(Role::Positions));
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
        let (kv, by) = (ty(&[Seqs, Context, Kv, Hd]), [&sl, &pos]);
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

fn cfg(budget: u32, rotary: u32) -> Qsa {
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

fn run_v(r: &mut dyn Run, feeds: &[Tensor]) -> Vec<Tensor> {
    let vs: Vec<_> = feeds.iter().map(Tensor::view).collect();
    r.run(&vs).unwrap()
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
    let old = ["plan_qsa_keys_dense", "plan_qsa_score", "plan_qsa_all"];
    for st in runs() {
        for (&lay, &bf16) in lays.iter().flat_map(|l| bf16s.iter().map(move |b| (l, b))) {
            if bf16 && lay.name() == "interleaved" {
                continue;
            }
            let mut dev = Device::guess(&st);
            dev.kept = lay;
            let dev = if bf16 {
                dev.pinned(Pins::all(BF16_FORM))
            } else {
                dev
            };
            let plan = lower(g, 0, sz, &dev).unwrap();
            let mut hits = [false; 2];
            for s in &plan.steps {
                if let Source::Made(b) = s.kernel.source() {
                    let e = b.entry.as_str();
                    assert!(!old.contains(&e), "legacy {e}");
                    hits[0] |= e.starts_with("plan_qsa_keys_inc_");
                    hits[1] |= e.starts_with("plan_qsa_score_cached_");
                }
            }
            assert_eq!(hits, [cached; 2]);
            let tables = [plan.table, plan.index_table];
            let mut r = open(plan, &st).unwrap();
            for (i, t) in w.iter().enumerate() {
                r.load(i as u32, t.view()).unwrap();
            }
            for tbl in tables.into_iter().flatten() {
                let it: Vec<u8> = (0..tbl.len as u32)
                    .rev()
                    .flat_map(u32::to_le_bytes)
                    .collect();
                r.held_mut().upload(tbl, &it).unwrap();
            }
            let tag = format!("{} {} {bf16}", r.device(), lay.name());
            f(&mut *r, bf16, &tag);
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
        let (g, sz) = (
            qsa_graph(2, ctx, cfg(budget, 8), false, false, 0),
            [(Seqs, 2), (Context, ctx)],
        );
        let (w, ins) = fill_all(&g, &sz, 13 + ctx);
        let want = run(&g, &w, 0, &ins).unwrap();
        each_kept(&g, &sz, &LAYS[..1], &[bf16], &w, false, |r, _, _| {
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
    let n = pairs.len();
    let mut f: Vec<_> = ins
        .iter()
        .map(|t| {
            let (w, src) = (t.shape[2..].iter().product::<usize>(), t.floats().unwrap());
            let d = pairs
                .iter()
                .flat_map(|&(s, p)| &src[(s * ctx + p) * w..][..w])
                .copied()
                .collect();
            Tensor::f32([&[n][..], &t.shape[2..]].concat(), d)
        })
        .collect();
    f.extend([0, 1].map(|i| {
        Tensor::u32(
            vec![n],
            pairs.iter().map(|p| [p.0, p.1][i] as u32).collect(),
        )
    }));
    f
}

#[test]
fn qsa_ragged_and_cached() {
    let cases = [
        (29u64, 11usize, false, &LAYS[..1], &[false][..], None),
        (41, 12, true, &LAYS[..], &[false, true][..], Some(1)),
    ];
    for (seed, ctx, cached, lays, bf16s, ow) in cases {
        let c = cfg(4, 8);
        let fwd = qsa_graph(2, ctx as u64, c, false, false, 0);
        let step = qsa_graph(2, 16, c, true, cached, 0);
        let (w, ins) = fill_all(&fwd, &[(Seqs, 2), (Context, ctx as u64)], seed);
        let want = run(&fwd, &w, 0, &ins).unwrap();
        let (wo, wi) = (want[0].floats().unwrap(), want[1].indices().unwrap());
        let chunks: Vec<Vec<(usize, usize)>> = [(0..5, 0..3), (5..8, 3..8), (8..ctx, 8..ctx)]
            .into_iter()
            .map(|(r0, r1)| r0.map(|p| (0, p)).chain(r1.map(|p| (1, p))).collect())
            .collect();
        let verify = |got: &[Tensor], pairs: &[(usize, usize)], tol: f32, ids: bool, tag: &str| {
            let (go, gi) = (got[0].floats().unwrap(), got[1].indices().unwrap());
            for (i, &(s, p)) in pairs.iter().enumerate() {
                let at = s * ctx + p;
                if ids {
                    assert_eq!(&gi[i * 5..][..5], &wi[at * 5..][..5], "{tag}");
                }
                let d = max_abs_diff(&go[i * 32..][..32], &wo[at * 32..][..32]);
                assert!(d < tol, "{tag}");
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
}

fn ow_feed(pos: &[u32], rw: bool, kn: Option<f32>) -> Vec<Tensor> {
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
}

fn check_ow(mut exec: impl FnMut(&[Tensor]) -> Vec<Tensor>, dk: bool, one: bool, tag: &str) {
    let (k0, k1, want) = if dk {
        (Some(0.0), Some(-2.0), [4, 5, 6])
    } else {
        (None, None, [2, 3, 6])
    };
    let ps: &[&[u32]] = if one {
        &[&[0], &[1], &[2], &[3], &[4], &[5]]
    } else {
        &[&[0, 1, 2, 3, 4, 5]]
    };
    for p in ps {
        exec(&ow_feed(p, false, k0));
    }
    if !dk {
        exec(&ow_feed(&[0], true, k0));
    }
    let got = exec(&ow_feed(&[6], false, k1));
    assert_eq!(got[1].indices().unwrap(), &want, "{tag}");
}

#[test]
fn qsa_cached_nonfinal_overwrite() {
    let w = [Tensor::f32(vec![16], vec![0.0; 16])];
    let sz = [(Seqs, 1), (Rows, 1), (Context, 16)];
    let cases = [
        (false, 0, false),
        (true, 0, true),
        (true, 1, true),
        (false, 2, false),
        (true, 2, true),
    ];
    for (c, m, dev) in cases {
        let (gr, ok, dk) = (qsa_graph(1, 16, cfg(2, 0), true, c, m), c && m == 0, m == 2);
        let wt = if dk { &[][..] } else { &w[..] };
        let mut s = Store::default();
        check_ow(|f| run_kept(&gr, wt, &mut s, 0, f).unwrap(), dk, false, "i");
        if dev {
            let ls = if ok { &LAYS[..] } else { &LAYS[..1] };
            each_kept(&gr, &sz, ls, &[false, true], wt, ok, |r, _, t| {
                check_ow(|f| run_v(r, f), dk, true, t)
            });
        }
    }
}
