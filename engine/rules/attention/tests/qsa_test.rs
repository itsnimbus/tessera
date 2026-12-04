//! QSA block indexer parity across interpreter, CPU and GPU backends.

use tessera_attention as _;
use tessera_graph::DimName::{Context, HeadDim, Heads, KvHeads, Rows, Seqs};
use tessera_graph::{
    DType, Dim, DimName, EntryKind, Graph, Mask, Pairs, PathSeg, Port, Qsa, Role, TensorType,
};
use tessera_interp::{Store, Tensor, run, run_kept};
use tessera_kernels as _;
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Device, Pins, kept, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, fill, max_abs_diff};
use tessera_trace::{Model, QsaMrope};

const INDEX_HEADS: DimName = DimName::named("IndexHeads");
const INDEX_DIM: DimName = DimName::named("IndexDim");
const INDEX_ROPE: DimName = DimName::named("IndexRope");
const INDEX_NOPE: DimName = DimName::named("IndexNope");

fn qsa_cfg(compress: u32, budget: u32, mrope: Option<QsaMrope>) -> Qsa {
    Qsa {
        compress,
        budget,
        rotary: 8,
        theta: 1e4,
        eps: 1e-6,
        ragged: false,
        mrope,
        block_cache: None,
    }
}

fn rotate_q(
    qi: tessera_trace::Tensor,
    cfg: Qsa,
    mrope: Option<&tessera_trace::Tensor>,
) -> tessera_trace::Tensor {
    let Some((mr, mc)) = mrope.zip(cfg.mrope) else {
        return qi;
    };
    let last = qi.ty().rank() as u32 - 1;
    let front = qi.slice(last, 0u64, INDEX_ROPE).mrope_pairs(
        mr,
        cfg.theta,
        mc.sections,
        mc.interleaved,
        Pairs::Halves,
    );
    front.concat(&qi.slice(last, INDEX_ROPE, INDEX_NOPE))
}

fn base_dims(seqs: u64, ctx: u64, rows: Option<u64>, rotary: u32) -> Vec<Dim> {
    let mut dims = vec![
        Dim::bounded(Seqs, seqs),
        Dim::bounded(Context, ctx),
        Dim::fixed(Heads, 4),
        Dim::fixed(KvHeads, 2),
        Dim::fixed(HeadDim, 8),
        Dim::fixed(INDEX_HEADS, 2),
        Dim::fixed(INDEX_DIM, 16),
        Dim::fixed(INDEX_ROPE, u64::from(rotary)),
        Dim::fixed(INDEX_NOPE, 16 - u64::from(rotary)),
    ];
    if let Some(r) = rows {
        dims.push(Dim::bounded(Rows, r));
    }
    dims
}

fn whole_graph(seqs: u64, ctx: u64, cfg: Qsa, turn_q: bool) -> Graph {
    let m = Model::new(base_dims(seqs, ctx, None, cfg.rotary));
    let kn = m.weight(
        &[PathSeg::Field("k_norm".into())],
        TensorType::new([INDEX_DIM], DType::F32),
    );
    let mut ports = vec![
        Port {
            role: Role::Tokens,
            ty: TensorType::new([Seqs, Context, INDEX_HEADS, INDEX_DIM], DType::F32),
        },
        Port {
            role: Role::Tokens,
            ty: TensorType::new([Seqs, Context, INDEX_DIM], DType::F32),
        },
        Port {
            role: Role::Tokens,
            ty: TensorType::new([Seqs, Context, Heads, HeadDim], DType::F32),
        },
        Port {
            role: Role::Tokens,
            ty: TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32),
        },
        Port {
            role: Role::Tokens,
            ty: TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32),
        },
    ];
    if cfg.mrope.is_some() {
        ports.push(Port {
            role: Role::Mrope,
            ty: TensorType::new(vec![Seqs.into(), Context.into(), 3u64.into()], DType::U32),
        });
    }
    let mut ins = m.entry_many(EntryKind::Forward, &ports).into_iter();
    let (qi, kr, q, k, v, mr) = (
        ins.next().unwrap(),
        ins.next().unwrap(),
        ins.next().unwrap(),
        ins.next().unwrap(),
        ins.next().unwrap(),
        ins.next(),
    );
    let qi = if turn_q {
        rotate_q(qi, cfg, mr.as_ref())
    } else {
        qi
    };
    let picked = m.qsa_mrope(cfg, [&qi, &kr, &kn], mr.as_ref());
    let out = m.attend(Mask::Causal, 0.25, [&q, &k, &v], Some(&picked));
    m.finish([(Role::Logits, &out), (Role::Keys, &picked)])
}

fn ragged_graph(seqs: u64, ctx: u64, cfg: Qsa) -> Graph {
    let m = Model::new(base_dims(seqs, ctx, Some(ctx), cfg.rotary));
    let kn = m.weight(
        &[PathSeg::Field("k_norm".into())],
        TensorType::new([INDEX_DIM], DType::F32),
    );
    let mut ports = vec![
        Port {
            role: Role::Tokens,
            ty: TensorType::new([Rows, INDEX_HEADS, INDEX_DIM], DType::F32),
        },
        Port {
            role: Role::Tokens,
            ty: TensorType::new([Rows, INDEX_DIM], DType::F32),
        },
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
    if cfg.mrope.is_some() {
        ports.push(Port {
            role: Role::Mrope,
            ty: TensorType::new(vec![Rows.into(), 3u64.into()], DType::U32),
        });
    }
    let mut ins = m.entry_many(EntryKind::Step, &ports).into_iter();
    let (qi, kr, q, k, v, slots, pos, mr) = (
        ins.next().unwrap(),
        ins.next().unwrap(),
        ins.next().unwrap(),
        ins.next().unwrap(),
        ins.next().unwrap(),
        ins.next().unwrap(),
        ins.next().unwrap(),
        ins.next(),
    );
    let kr_kept = m.kept(TensorType::new([Seqs, Context, INDEX_DIM], DType::F32));
    let k_kept = m.kept(TensorType::new(
        [Seqs, Context, KvHeads, HeadDim],
        DType::F32,
    ));
    let v_kept = m.kept(TensorType::new(
        [Seqs, Context, KvHeads, HeadDim],
        DType::F32,
    ));
    let by = [&slots, &pos];
    let kr_all = kr.append(&kr_kept, by);
    let k_all = k.append(&k_kept, by);
    let v_all = v.append(&v_kept, by);
    let mr_all = mr.as_ref().map(|mr_in| {
        let kept_mr = m.kept(TensorType::new(
            vec![Seqs.into(), Context.into(), 3u64.into()],
            DType::U32,
        ));
        mr_in.append(&kept_mr, by)
    });
    let qi = rotate_q(qi, cfg, mr.as_ref());
    let picked = m.qsa_rows_mrope(cfg, [&qi, &kr_all, &kn], by, mr_all.as_ref());
    let out = m.attend_rows(Mask::Causal, 0.25, [&q, &k_all, &v_all], by, Some(&picked));
    m.finish([(Role::Logits, &out), (Role::Keys, &picked)])
}

fn mrope_coords(seqs: usize, ctx: usize, diagonal: bool) -> Tensor {
    let mut data = Vec::with_capacity(seqs * ctx * 3);
    for s in 0..seqs {
        for t in 0..ctx {
            let (ct, ch, cw) = if diagonal {
                (t as u32, t as u32, t as u32)
            } else if (2..8).contains(&t) {
                let p = t - 2;
                ((2 + s) as u32, (p / 3 + s) as u32, (p % 3 + 2 * s) as u32)
            } else {
                let p = (t + s * 3) as u32;
                (p, p + 1, p + 2)
            };
            data.extend_from_slice(&[ct, ch, cw]);
        }
    }
    Tensor::u32(vec![seqs, ctx, 3], data)
}

fn sample_inputs(g: &Graph, sizes: &[(DimName, u64)], seed: u64) -> (Vec<Tensor>, Vec<Tensor>) {
    let mut noise = Noise(seed);
    let w = g
        .weights
        .iter()
        .map(|w| fill(g, &w.ty, sizes, &mut noise).unwrap())
        .collect();
    let ins = g.entries[0]
        .inputs
        .iter()
        .map(|p| match p.role {
            Role::Mrope => mrope_coords(sizes[0].1 as usize, sizes[1].1 as usize, false),
            _ => fill(g, &p.ty, sizes, &mut noise).unwrap(),
        })
        .collect();
    (w, ins)
}

fn slice_rows(t: &Tensor, ctx: usize, pairs: &[(usize, usize)]) -> Tensor {
    let width: usize = t.shape[2..].iter().product();
    let mut shape = vec![pairs.len()];
    shape.extend_from_slice(&t.shape[2..]);
    if t.dtype() == DType::U32 {
        let src = t.indices().unwrap();
        let mut data = Vec::with_capacity(pairs.len() * width);
        for &(s, p) in pairs {
            for c in 0..width {
                data.push(src[(s * ctx + p) * width + c] as u32);
            }
        }
        return Tensor::u32(shape, data);
    }
    let src = t.floats().unwrap();
    let mut data = Vec::with_capacity(pairs.len() * width);
    for &(s, p) in pairs {
        data.extend_from_slice(&src[(s * ctx + p) * width..][..width]);
    }
    Tensor::f32(shape, data)
}

fn step_feeds(ins: &[Tensor], ctx: usize, chunk: &[(usize, usize)]) -> Vec<Tensor> {
    let mut feeds: Vec<Tensor> = ins[..5].iter().map(|t| slice_rows(t, ctx, chunk)).collect();
    feeds.push(Tensor::u32(
        vec![chunk.len()],
        chunk.iter().map(|p| p.0 as u32).collect(),
    ));
    feeds.push(Tensor::u32(
        vec![chunk.len()],
        chunk.iter().map(|p| p.1 as u32).collect(),
    ));
    if let Some(mr) = ins.get(5) {
        feeds.push(slice_rows(mr, ctx, chunk));
    }
    feeds
}

fn check_chunk(
    got: &[Tensor],
    want: &[Tensor],
    ctx: usize,
    picks: usize,
    chunk: &[(usize, usize)],
    tol: f32,
    tag: &str,
) {
    let (got_out, want_out) = (got[0].floats().unwrap(), want[0].floats().unwrap());
    let (got_ids, want_ids) = (got[1].indices().unwrap(), want[1].indices().unwrap());
    for (i, &(s, p)) in chunk.iter().enumerate() {
        assert_eq!(
            &got_ids[i * picks..][..picks],
            &want_ids[(s * ctx + p) * picks..][..picks],
            "{tag} ids ({s}, {p})"
        );
        let off = max_abs_diff(
            &got_out[i * 32..][..32],
            &want_out[(s * ctx + p) * 32..][..32],
        );
        assert!(off < tol, "{tag} ({s}, {p}): off={off}");
    }
}

#[test]
fn qsa_whole_matches_interp() {
    let inter = Some(QsaMrope {
        sections: [2, 1, 1],
        interleaved: true,
    });
    let contig = Some(QsaMrope {
        sections: [2, 1, 1],
        interleaved: false,
    });
    let cases = [
        (10u64, 4u32, None, false),
        (6, 8, None, false),
        (10, 4, None, true),
        (10, 4, inter, false),
        (10, 4, contig, false),
        (6, 8, inter, false),
        (10, 4, inter, true),
    ];
    for (idx, (ctx, budget, mrope, bf16)) in cases.into_iter().enumerate() {
        let g = whole_graph(2, ctx, qsa_cfg(2, budget, mrope), true);
        let sizes = [(Seqs, 2), (Context, ctx)];
        let (w, ins) = sample_inputs(&g, &sizes, 13 + ctx + idx as u64);
        let want = run(&g, &w, 0, &ins).unwrap();
        let views: Vec<_> = ins.iter().map(Tensor::view).collect();
        for settings in runs() {
            let mut dev = Device::guess(&settings);
            if bf16 {
                dev = dev.pinned(Pins::all(BF16_FORM));
            }
            let plan = lower(&g, 0, &sizes, &dev).unwrap();
            let mut runner = open(plan, &settings).unwrap();
            for (i, t) in w.iter().enumerate() {
                runner.load(i as u32, t.view()).unwrap();
            }
            let got = runner.run(&views).unwrap();
            if !bf16 {
                assert_eq!(got[1].indices().unwrap(), want[1].indices().unwrap());
            }
            let tol = if bf16 { 5e-2 } else { 1e-4 };
            let off = max_abs_diff(got[0].floats().unwrap(), want[0].floats().unwrap());
            assert!(
                off < tol,
                "ctx={ctx} budget={budget} mrope={mrope:?} bf16={bf16}: off={off}"
            );
        }
    }
    // Diagonal interleaved M-RoPE matches 1D QSA. Distinct coords differ.
    let sizes = [(Seqs, 2), (Context, 10)];
    let g_1d = whole_graph(2, 10, qsa_cfg(2, 4, None), false);
    let g_3d = whole_graph(2, 10, qsa_cfg(2, 4, inter), false);
    let (w, base_ins) = sample_inputs(&g_1d, &sizes, 97);
    let out_1d = run(&g_1d, &w, 0, &base_ins).unwrap();
    let mut diag_ins = base_ins.clone();
    diag_ins.push(mrope_coords(2, 10, true));
    let mut dist_ins = base_ins;
    dist_ins.push(mrope_coords(2, 10, false));
    let out_diag = run(&g_3d, &w, 0, &diag_ins).unwrap();
    let out_dist = run(&g_3d, &w, 0, &dist_ins).unwrap();
    assert_eq!(out_diag[1].indices().unwrap(), out_1d[1].indices().unwrap());
    assert_ne!(
        out_diag[1].indices().unwrap(),
        out_dist[1].indices().unwrap()
    );
}

#[test]
fn qsa_ragged_matches_whole() {
    let (seqs, ctx) = (2usize, 11usize);
    let chunks: Vec<Vec<(usize, usize)>> = vec![
        vec![
            (0, 0),
            (0, 1),
            (0, 2),
            (0, 3),
            (0, 4),
            (1, 0),
            (1, 1),
            (1, 2),
        ],
        vec![
            (0, 5),
            (0, 6),
            (0, 7),
            (1, 3),
            (1, 4),
            (1, 5),
            (1, 6),
            (1, 7),
        ],
        vec![(0, 8), (0, 9), (0, 10), (1, 8), (1, 9), (1, 10)],
    ];
    let inter = Some(QsaMrope {
        sections: [2, 1, 1],
        interleaved: true,
    });
    let contig = Some(QsaMrope {
        sections: [2, 1, 1],
        interleaved: false,
    });
    let cases: &[(Option<QsaMrope>, &[&'static dyn kept::Layout])] = &[
        (None, &[kept::DENSE]),
        (inter, &[kept::DENSE, &kept::PAGED16]),
        (contig, &[kept::DENSE]),
    ];
    for (idx, &(mrope, layouts)) in cases.iter().enumerate() {
        let cfg = qsa_cfg(2, 4, mrope);
        let fwd = whole_graph(seqs as u64, ctx as u64, cfg, true);
        let step = ragged_graph(seqs as u64, 16, cfg);
        let sizes = [(Seqs, seqs as u64), (Context, ctx as u64)];
        let (w, ins) = sample_inputs(&fwd, &sizes, 29 + idx as u64);
        let want = run(&fwd, &w, 0, &ins).unwrap();
        let picks = cfg.picks() as usize;

        let mut store = Store::default();
        for chunk in &chunks {
            let feeds = step_feeds(&ins, ctx, chunk);
            let got = run_kept(&step, &w, &mut store, 0, &feeds).unwrap();
            check_chunk(&got, &want, ctx, picks, chunk, 1e-5, "interp");
        }
        for settings in runs() {
            for &layout in layouts {
                let mut dev = Device::guess(&settings);
                dev.kept = layout;
                let plan = lower(
                    &step,
                    0,
                    &[(Seqs, seqs as u64), (Rows, 8), (Context, 16)],
                    &dev,
                )
                .unwrap();
                let tables = [plan.table, plan.index_table];
                let mut runner = open(plan, &settings).unwrap();
                for table in tables.into_iter().flatten() {
                    let pages: Vec<u8> = (0..table.len as u32)
                        .rev()
                        .flat_map(u32::to_le_bytes)
                        .collect();
                    runner.held_mut().upload(table, &pages).unwrap();
                }
                for (i, t) in w.iter().enumerate() {
                    runner.load(i as u32, t.view()).unwrap();
                }
                let tag = format!("{} {}", runner.device(), layout.name());
                for chunk in &chunks[..2] {
                    let feeds = step_feeds(&ins, ctx, chunk);
                    let views: Vec<_> = feeds.iter().map(Tensor::view).collect();
                    let got = runner.run(&views).unwrap();
                    check_chunk(&got, &want, ctx, picks, chunk, 1e-4, &tag);
                }
            }
        }
    }
}

#[test]
fn qsa_cached_matches_interp() {
    use tessera_graph::DimName::{HeadDim, KvHeads};
    const IBD: DimName = DimName::named("IndexBlockDim");
    let mk_graph = |seqs: u64, ctx: u64, cfg: Qsa, cached: bool| -> Graph {
        let mut dims = vec![
            Dim::fixed(Seqs, seqs),
            Dim::bounded(Context, ctx),
            Dim::fixed(Heads, 4),
            Dim::fixed(KvHeads, 2),
            Dim::fixed(HeadDim, 8),
            Dim::fixed(INDEX_HEADS, 2),
            Dim::fixed(INDEX_DIM, 8),
            Dim::fixed(IBD, 4),
            Dim::bounded(Rows, seqs * ctx),
        ];
        if cfg.mrope.is_some() {
            dims.push(Dim::fixed(INDEX_ROPE, u64::from(cfg.rotary)));
        }
        let m = Model::new(dims);
        let mk = |role, ty| Port { role, ty };
        let mut ports = vec![
            mk(
                Role::Tokens,
                TensorType::new([Rows, Heads, HeadDim], DType::F32),
            ),
            mk(
                Role::Tokens,
                TensorType::new([Rows, KvHeads, HeadDim], DType::F32),
            ),
            mk(
                Role::Tokens,
                TensorType::new([Rows, KvHeads, HeadDim], DType::F32),
            ),
            mk(
                Role::Tokens,
                TensorType::new([Rows, INDEX_HEADS, INDEX_DIM], DType::F32),
            ),
            mk(Role::Tokens, TensorType::new([Rows, INDEX_DIM], DType::F32)),
            mk(Role::Slots, TensorType::new([Rows], DType::U32)),
            mk(Role::Positions, TensorType::new([Rows], DType::U32)),
        ];
        if cfg.mrope.is_some() {
            ports.push(Port {
                role: Role::Positions,
                ty: TensorType::new(vec![Rows.into(), 3u64.into()], DType::U32),
            });
        }
        let mut ins = m.entry_many(EntryKind::Step, &ports).into_iter();
        let (q, k, v) = (
            ins.next().unwrap(),
            ins.next().unwrap(),
            ins.next().unwrap(),
        );
        let (qi, kr) = (ins.next().unwrap(), ins.next().unwrap());
        let (slots, pos) = (ins.next().unwrap(), ins.next().unwrap());
        let mr = ins.next();
        let kn = m.weight(
            &[PathSeg::Field("k_norm".into())],
            TensorType::new([INDEX_DIM], DType::F32),
        );
        let kk = m.kept(TensorType::new(
            [Seqs, Context, KvHeads, HeadDim],
            DType::F32,
        ));
        let kv = m.kept(TensorType::new(
            [Seqs, Context, KvHeads, HeadDim],
            DType::F32,
        ));
        let ki = m.kept(TensorType::new([Seqs, Context, INDEX_DIM], DType::F32));
        let bk = m.kept(TensorType::new([Seqs, Context, IBD], DType::F32));
        let by = [&slots, &pos];
        let k_all = k.append(&kk, by);
        let v_all = v.append(&kv, by);
        let kr_all = kr.append(&ki, by);
        let mr_all = mr.as_ref().map(|mr_in| {
            let km = m.kept(TensorType::new(
                vec![Seqs.into(), Context.into(), 3u64.into()],
                DType::U32,
            ));
            mr_in.append(&km, by)
        });
        let picked = if cached {
            m.qsa_rows_mrope_cached(cfg, [&qi, &kr_all, &kn], by, mr_all.as_ref(), &bk)
        } else {
            m.qsa_rows_mrope(cfg, [&qi, &kr_all, &kn], by, mr_all.as_ref())
        };
        let out = m.attend_rows(Mask::Causal, 0.25, [&q, &k_all, &v_all], by, Some(&picked));
        m.finish([(Role::Logits, &out), (Role::Keys, &picked)])
    };
    let inter = Some(QsaMrope {
        sections: [2, 1, 1],
        interleaved: true,
    });
    for mrope in [None, inter] {
        let cfg = qsa_cfg(2, 4, mrope);
        let g = mk_graph(2, 10, cfg, true);
        let sizes = [(Seqs, 2), (Context, 10), (Rows, 2)];
        let mut rng = Noise(77 + u64::from(mrope.is_some()));
        let w: Vec<Tensor> = g
            .weights
            .iter()
            .map(|w| fill(&g, &w.ty, &sizes, &mut rng).unwrap())
            .collect();
        let mut store = Store::default();
        let mut chunks = Vec::new();
        for step in 0..5usize {
            let p0 = (step * 2) as u32;
            let p1 = p0 + 1;
            let mut feeds = Vec::new();
            for p in &g.entries[0].inputs[..5] {
                feeds.push(fill(&g, &p.ty, &sizes, &mut rng).unwrap());
            }
            feeds.push(Tensor::u32(vec![2], vec![0, 0]));
            feeds.push(Tensor::u32(vec![2], vec![p0, p1]));
            if mrope.is_some() {
                feeds.push(Tensor::u32(
                    vec![2, 3],
                    vec![p0, p0 + 1, p0 + 2, p1, p1 + 2, p1 + 4],
                ));
            }
            let want = run_kept(&g, &w, &mut store, 0, &feeds).unwrap();
            chunks.push((feeds, want));
        }
        for settings in runs() {
            for paged in [false, true] {
                let mut dev = Device::guess(&settings);
                dev.kept = if paged { &kept::PAGED16 } else { kept::DENSE };
                let plan = lower(&g, 0, &sizes, &dev).unwrap();
                let mut rt = open(plan, &settings).unwrap();
                rt.load(0, w[0].view()).unwrap();
                for (ci, (feeds, want)) in chunks.iter().enumerate() {
                    let vs: Vec<_> = feeds.iter().map(Tensor::view).collect();
                    let got = rt.run(&vs).unwrap();
                    assert_eq!(
                        got[1].indices().unwrap(),
                        want[1].indices().unwrap(),
                        "mrope={} paged={paged} chunk={ci}",
                        mrope.is_some()
                    );
                }
            }
        }
    }
}
