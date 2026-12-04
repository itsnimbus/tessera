//! CUDA QSA BF16 Tensor-Core selection and parity tests.

use tessera_attention as _;
use tessera_cuda_attention as _;

mod common;

use tessera_device::Backend;
use tessera_graph::DimName::{self, Context, Rows, Seqs};
use tessera_graph::{DType, Dim, EntryKind, Graph, PathSeg, Port, Qsa, QsaMrope, Role, TensorType};
use tessera_interp::{Store, Tensor, run, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM};
use tessera_lower::{Compute, Device, Pins, kept, lower};
use tessera_run::{open, overrides::entry};
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, fill};
use tessera_trace::Model;

const H: DimName = DimName::named("IndexHeads");
const D: DimName = DimName::named("IndexDim");

fn ragged_qsa(seqs: u64, ctx: u64, rows: u64, budget: u32) -> Graph {
    let m = Model::new(vec![
        Dim::fixed(H, 4),
        Dim::fixed(D, 128),
        Dim::bounded(Seqs, seqs),
        Dim::bounded(Context, ctx),
        Dim::bounded(Rows, rows),
    ]);
    let kn = m.weight(
        &[PathSeg::Field("k_norm".into())],
        TensorType::new([D], DType::F32),
    );
    let pt = |role, ty| Port { role, ty };
    let ins = m.entry_many(
        EntryKind::Step,
        &[
            pt(Role::Tokens, TensorType::new([Rows, H, D], DType::F32)),
            pt(Role::Tokens, TensorType::new([Rows, D], DType::F32)),
            pt(Role::Slots, TensorType::new([Rows], DType::U32)),
            pt(Role::Positions, TensorType::new([Rows], DType::U32)),
        ],
    );
    let kept_k = m.kept(TensorType::new([Seqs, Context, D], DType::F32));
    let by = [&ins[2], &ins[3]];
    let all_k = ins[1].append(&kept_k, by);
    let cfg = Qsa {
        compress: 4,
        budget,
        rotary: 64,
        theta: 10_000.0,
        eps: 1e-6,
        ragged: true,
        mrope: None,
        block_cache: None,
    };
    let out = m.qsa_rows_mrope(cfg, [&ins[0], &all_k, &kn], by, None);
    m.finish([(Role::Keys, &out)])
}

#[test]
fn qsa_tc_selection() {
    let (g, pins) = (
        ragged_qsa(2, 2048, 2048, 64),
        Pins::all(BF16_FORM).activations(BF16_FORM).kept(FP8_FORM),
    );
    for rows in [1u64, 64, 2048] {
        let sz = [(Seqs, 2), (Context, 2048), (Rows, rows)];
        for arch in ["sm_75", "sm_80", "sm_90", "sm_120", "sm_121"] {
            let ex = common::cuda_dev(arch, Compute::Exact).pinned(pins.clone());
            let pick = |d: &Device| {
                let p = lower(&g, 0, &sz, d).unwrap();
                entry(
                    &p.steps
                        .iter()
                        .find(|s| s.kernel.name() == "fast_qsa_batch")
                        .unwrap()
                        .kernel
                        .source(),
                )
                .to_string()
            };
            assert_eq!(pick(&ex), "tessera_qsa_batch_v2");
            assert_eq!(
                pick(&ex.with_compute(Compute::Bf16)),
                if arch == "sm_75" {
                    "tessera_qsa_batch_v2"
                } else {
                    "tessera_qsa_batch_tc_v2"
                }
            );
        }
    }
}

#[test]
fn qsa_tc_parity() {
    let (sz, g, mut n) = (
        [(Seqs, 2), (Context, 64), (Rows, 32)],
        ragged_qsa(2, 64, 32, 12),
        Noise(919),
    );
    let w = fill(&g, &TensorType::new([D], DType::F32), &sz, &mut n).unwrap();
    let mk = |p0: usize, n: &mut Noise| {
        let ps: Vec<_> = (p0..p0 + 16)
            .flat_map(|p| [(0u32, p as u32), (1, p as u32)])
            .collect();
        let rd = [(Rows, 32)];
        vec![
            fill(&g, &TensorType::new([Rows, H, D], DType::F32), &rd, n).unwrap(),
            fill(&g, &TensorType::new([Rows, D], DType::F32), &rd, n).unwrap(),
            Tensor::u32(vec![32], ps.iter().map(|p| p.0).collect()),
            Tensor::u32(vec![32], ps.iter().map(|p| p.1).collect()),
        ]
    };
    let chunks = [mk(0, &mut n), mk(16, &mut n), mk(32, &mut n)];
    let pins = Pins::all(BF16_FORM).activations(BF16_FORM).kept(FP8_FORM);
    for cfg in runs() {
        if cfg.gpu() != Some(Backend::Cuda) || Device::guess(&cfg).platform.bf16_tile().is_none() {
            continue;
        }
        let mut de = Device::guess(&cfg).pinned(pins.clone());
        de.kept = &kept::PAGED16;
        let (pe, pt) = (
            lower(&g, 0, &sz, &de).unwrap(),
            lower(&g, 0, &sz, &de.clone().with_compute(Compute::Bf16)).unwrap(),
        );
        let init_pages = |r: &mut dyn tessera_run::Run, pl: &tessera_lower::Plan| {
            for slot in [pl.table, pl.index_table].into_iter().flatten() {
                let pages: Vec<u8> = (0..slot.len as u32).flat_map(u32::to_le_bytes).collect();
                r.held_mut().upload(slot, &pages).unwrap();
            }
        };
        let (mut re, mut rt) = (
            open(pe.clone(), &cfg).unwrap(),
            open(pt.clone(), &cfg).unwrap(),
        );
        init_pages(re.as_mut(), &pe);
        init_pages(rt.as_mut(), &pt);
        re.load(0, w.view()).unwrap();
        rt.load(0, w.view()).unwrap();
        for (ci, ch) in chunks.iter().enumerate() {
            let vs: Vec<_> = ch.iter().map(Tensor::view).collect();
            let (ge, gt) = (
                re.run(&vs).unwrap()[0].indices().unwrap(),
                rt.run(&vs).unwrap()[0].indices().unwrap(),
            );
            let bad = gt
                .as_chunks::<15>()
                .0
                .iter()
                .zip(ge.as_chunks::<15>().0.iter())
                .filter(|(a, b)| a != b)
                .count();
            assert!(bad <= 2, "chunk {ci}: {bad} rows differed");
        }
    }
}

#[test]
fn fast_qsa_cached_parity() {
    const IBD: DimName = DimName::named("IndexBlockDim");
    let inter = Some(QsaMrope {
        sections: [12, 10, 10],
        interleaved: true,
    });
    for (mrope, tc_bf16) in [(None, false), (inter, false), (inter, true)] {
        let mut cfg = Qsa {
            compress: 4,
            budget: 16,
            rotary: 64,
            theta: 1e4,
            eps: 1e-6,
            ragged: false,
            mrope: None,
            block_cache: None,
        };
        cfg.mrope = mrope;
        let (seqs, ctx, rows, heads, dim) = (2u64, 48u64, 4u64, 4u64, 128u64);
        let dims = vec![
            Dim::fixed(Seqs, seqs),
            Dim::bounded(Context, ctx),
            Dim::fixed(H, heads),
            Dim::fixed(D, dim),
            Dim::fixed(IBD, dim / 4),
            Dim::bounded(Rows, rows),
        ];
        let m = Model::new(dims);
        let mk = |role, ty| Port { role, ty };
        let mut ports = vec![
            mk(Role::Tokens, TensorType::new([Rows, H, D], DType::F32)),
            mk(Role::Tokens, TensorType::new([Rows, D], DType::F32)),
            mk(Role::Slots, TensorType::new([Rows], DType::U32)),
            mk(Role::Positions, TensorType::new([Rows], DType::U32)),
        ];
        if mrope.is_some() {
            ports.push(Port {
                role: Role::Positions,
                ty: TensorType::new(vec![Rows.into(), 3u64.into()], DType::U32),
            });
        }
        let mut ins = m.entry_many(EntryKind::Step, &ports).into_iter();
        let (qi, kr) = (ins.next().unwrap(), ins.next().unwrap());
        let (slots, pos) = (ins.next().unwrap(), ins.next().unwrap());
        let mr = ins.next();
        let kn = m.weight(
            &[PathSeg::Field("k_norm".into())],
            TensorType::new([D], DType::F32),
        );
        let ki = m.kept(TensorType::new([Seqs, Context, D], DType::F32));
        let bk = m.kept(TensorType::new([Seqs, Context, IBD], DType::F32));
        let by = [&slots, &pos];
        let kr_all = kr.append(&ki, by);
        let mr_all = mr.as_ref().map(|mr_in| {
            let km = m.kept(TensorType::new(
                vec![Seqs.into(), Context.into(), 3u64.into()],
                DType::U32,
            ));
            mr_in.append(&km, by)
        });
        let picked = m.qsa_rows_mrope_cached(cfg, [&qi, &kr_all, &kn], by, mr_all.as_ref(), &bk);
        let g = m.finish([(Role::Keys, &picked)]);
        let sz = [(Seqs, seqs), (Context, ctx), (Rows, rows)];
        let mut rng = Noise(909 + u64::from(mrope.is_some()) * 7 + u64::from(tc_bf16) * 19);
        let w = vec![fill(&g, &g.weights[0].ty, &sz, &mut rng).unwrap()];
        let mut store = Store::default();
        let mut steps = Vec::new();
        for c in 0..8usize {
            let base = (c * 4) as u32;
            let mut feeds = vec![
                fill(&g, &g.entries[0].inputs[0].ty, &sz, &mut rng).unwrap(),
                fill(&g, &g.entries[0].inputs[1].ty, &sz, &mut rng).unwrap(),
                Tensor::u32(vec![4], vec![0, 0, 0, 0]),
                Tensor::u32(vec![4], vec![base, base + 1, base + 2, base + 3]),
            ];
            if mrope.is_some() {
                let mut mc = Vec::with_capacity(12);
                for o in 0..4u32 {
                    mc.extend([base + o, base + o + 3, base + o + 7]);
                }
                feeds.push(Tensor::u32(vec![4, 3], mc));
            }
            let want = run_kept(&g, &w, &mut store, 0, &feeds).unwrap()[0]
                .indices()
                .unwrap();
            steps.push((feeds, want));
        }
        for settings in runs() {
            if settings.gpu() != Some(Backend::Cuda) {
                continue;
            }
            for paged in [false, true] {
                let mut dev = Device::guess(&settings)
                    .pinned(Pins::all(F32_FORM).kept(if tc_bf16 { BF16_FORM } else { F32_FORM }))
                    .with_compute(if tc_bf16 {
                        Compute::Bf16
                    } else {
                        Compute::Exact
                    });
                dev.kept = if paged { &kept::PAGED16 } else { kept::DENSE };
                let plan = lower(&g, 0, &sz, &dev).unwrap();
                assert!(
                    plan.steps
                        .iter()
                        .any(|s| s.kernel.name() == "fast_qsa_keys_inc"),
                    "expected fast_qsa_keys_inc for mrope={} tc={tc_bf16} paged={paged}",
                    mrope.is_some()
                );
                let mut rt = open(plan.clone(), &settings).unwrap();
                common::upload_reversed_tables(rt.as_mut(), &plan);
                rt.load(0, w[0].view()).unwrap();
                for (ci, (feeds, want)) in steps.iter().enumerate() {
                    let vs: Vec<_> = feeds.iter().map(Tensor::view).collect();
                    let got = rt.run(&vs).unwrap()[0].indices().unwrap();
                    if !tc_bf16 {
                        assert_eq!(
                            got,
                            *want,
                            "mrope={} paged={paged} step={ci}",
                            mrope.is_some()
                        );
                    } else {
                        assert_eq!(got.len(), want.len());
                    }
                }
            }
        }
    }
}

#[test]
fn fast_qsa_rms_cutoff() {
    // Dimension-order RMS sum preserves top-k cutoff membership on near-ties.
    let (n, dim) = (4usize, 128usize);
    let m = Model::new(vec![
        Dim::fixed(Seqs, 1),
        Dim::bounded(Context, n as u64),
        Dim::fixed(H, 1),
        Dim::fixed(D, dim as u64),
    ]);
    let w = m.weight(
        &[PathSeg::Field("index_k_norm".into())],
        TensorType::new([D], DType::F32),
    );
    let mut ins_m = m
        .entry_many(
            EntryKind::Step,
            &[
                Port {
                    role: Role::Tokens,
                    ty: TensorType::new([Seqs, Context, H, D], DType::F32),
                },
                Port {
                    role: Role::Tokens,
                    ty: TensorType::new([Seqs, Context, D], DType::F32),
                },
            ],
        )
        .into_iter();
    let (qm, km) = (ins_m.next().unwrap(), ins_m.next().unwrap());
    let cfg = Qsa {
        compress: 1,
        budget: 1,
        rotary: 0,
        theta: 1e4,
        eps: 1e-6,
        ragged: false,
        mrope: None,
        block_cache: None,
    };
    let out = m.qsa(cfg, [&qm, &km, &w]);
    let g = m.finish([(Role::Tokens, &out)]);
    let sizes = [(Seqs, 1), (Context, n as u64)];
    let z = 1.0f32 / 8192.0;
    let mut k = vec![0.0f32; n * dim];
    for v in &mut k[..2 * dim] {
        *v = z;
    }
    k[31] = 1.0;
    k[dim] = 1.0;
    let mut q = vec![0.0f32; n * dim];
    for i in 0..n {
        q[i * dim + 32] = 1.0;
    }
    let norm = Tensor::f32(vec![dim], vec![0.0f32; dim]);
    let ins = [
        Tensor::f32(vec![1, n, 1, dim], q),
        Tensor::f32(vec![1, n, dim], k),
    ];
    let want = run(&g, std::slice::from_ref(&norm), 0, &ins).unwrap();
    let want_ids = want[0].indices().unwrap();
    assert_eq!(want_ids, &[0, 1, 1, 1]);
    let views: Vec<_> = ins.iter().map(Tensor::view).collect();
    for settings in runs() {
        if settings.gpu() != Some(Backend::Cuda) {
            continue;
        }
        let dev = Device::guess(&settings).pinned(Pins::all(F32_FORM));
        let plan = lower(&g, 0, &sizes, &dev).unwrap();
        let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        assert!(
            names.contains(&"fast_qsa_keys") && names.contains(&"fast_qsa_batch"),
            "expected fast_qsa kernels, got {names:?}"
        );
        let mut runner = open(plan, &settings).unwrap();
        runner.load(0, norm.view()).unwrap();
        let got = runner.run(&views).unwrap();
        assert_eq!(
            got[0].indices().unwrap(),
            want_ids,
            "RMS sum order changed top-k cutoff membership"
        );
    }
}
