//! CUDA QSA key, scoring, and top-k parity tests.

use tessera_attention as _;
use tessera_cuda_attention as _;

use tessera_device::Backend;
use tessera_graph::DimName::{self, Context, Rows, Seqs};
use tessera_graph::{DType, Dim, EntryKind, Graph, PathSeg, Port, Qsa, QsaMrope, Role, TensorType};
use tessera_interp::{Store, Tensor, run, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM};
use tessera_lower::{Arg, Device, Limits, LowerPlatform, Pins, Source, kept, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, fill};
use tessera_trace::Model;

const INDEX_HEADS: DimName = DimName::named("IndexHeads");
const INDEX_DIM: DimName = DimName::named("IndexDim");

fn qsa_cfg(compress: u32, budget: u32, rotary: u32) -> Qsa {
    Qsa {
        compress,
        budget,
        rotary,
        theta: 1e4,
        eps: 1e-6,
        ragged: false,
        mrope: None,
        block_cache: None,
    }
}

fn make_qsa_model(seqs: u64, ctx: u64, rows: Option<u64>, heads: u64, dim: u64) -> Model {
    let mut dims = vec![
        Dim::fixed(INDEX_HEADS, heads),
        Dim::fixed(INDEX_DIM, dim),
        Dim::bounded(Seqs, seqs),
        Dim::bounded(Context, ctx),
    ];
    if let Some(r) = rows {
        dims.push(Dim::bounded(Rows, r));
    }
    Model::new(dims)
}

fn qsa_mrope_cfg(
    compress: u32,
    budget: u32,
    rotary: u32,
    theta: f32,
    sections: [u32; 3],
    interleaved: bool,
) -> Qsa {
    Qsa {
        theta,
        mrope: Some(QsaMrope {
            sections,
            interleaved,
        }),
        ..qsa_cfg(compress, budget, rotary)
    }
}

fn whole_qsa_graph(seqs: u64, ctx: u64, heads: u64, dim: u64, cfg: Qsa) -> Graph {
    let m = make_qsa_model(seqs, ctx, None, heads, dim);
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
    ];
    if cfg.mrope.is_some() {
        ports.push(Port {
            role: Role::Mrope,
            ty: TensorType::new(vec![Seqs.into(), Context.into(), 3u64.into()], DType::U32),
        });
    }
    let mut ins = m.entry_many(EntryKind::Forward, &ports).into_iter();
    let (qi, kr, mr) = (ins.next().unwrap(), ins.next().unwrap(), ins.next());
    let picked = m.qsa_mrope(cfg, [&qi, &kr, &kn], mr.as_ref());
    m.finish([(Role::Keys, &picked)])
}

fn ragged_qsa_graph(seqs: u64, ctx: u64, rows: u64, heads: u64, dim: u64, cfg: Qsa) -> Graph {
    let m = make_qsa_model(seqs, ctx, Some(rows), heads, dim);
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
    let (qi, kr, slots, pos, mr) = (
        ins.next().unwrap(),
        ins.next().unwrap(),
        ins.next().unwrap(),
        ins.next().unwrap(),
        ins.next(),
    );
    let kr_kept = m.kept(TensorType::new([Seqs, Context, INDEX_DIM], DType::F32));
    let by = [&slots, &pos];
    let kr_all = kr.append(&kr_kept, by);
    let mr_all = mr.map(|mr_in| {
        let mr_kept = m.kept(TensorType::new(
            vec![Seqs.into(), Context.into(), 3u64.into()],
            DType::U32,
        ));
        mr_in.append(&mr_kept, by)
    });
    let picked = m.qsa_rows_mrope(cfg, [&qi, &kr_all, &kn], by, mr_all.as_ref());
    m.finish([(Role::Keys, &picked)])
}

#[test]
fn fast_qsa_selection() {
    let cuda = Device::default().favoring("fast_qsa");
    for kv_form in [F32_FORM, BF16_FORM, FP8_FORM] {
        let g = ragged_qsa_graph(2, 64, 16, 4, 128, qsa_cfg(4, 16, 64));
        let dev = cuda.clone().pinned(Pins::default().kept(kv_form));
        let plan = lower(&g, 0, &[(Seqs, 2), (Context, 64), (Rows, 16)], &dev).unwrap();
        let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        assert!(
            names.contains(&"fast_qsa_keys") && names.contains(&"fast_qsa_batch"),
            "kv={}: expected fast_qsa kernels, got {names:?}",
            kv_form.name()
        );
    }

    // Budget covers all blocks -> fast_qsa declines so qsa_all handles it.
    let g_all = ragged_qsa_graph(2, 16, 8, 4, 128, qsa_cfg(4, 32, 64));
    let plan_all = lower(&g_all, 0, &[(Seqs, 2), (Context, 16), (Rows, 8)], &cuda).unwrap();
    let names_all: Vec<&str> = plan_all.steps.iter().map(|s| s.kernel.name()).collect();
    assert!(
        !names_all.contains(&"fast_qsa_batch") && names_all.contains(&"qsa_expand"),
        "expected qsa_all fallback, got {names_all:?}"
    );

    // block_topk > 2048 -> fast_qsa declines cleanly.
    let g_big = ragged_qsa_graph(1, 16384, 8, 4, 128, qsa_cfg(4, 8196, 64));
    let plan_big = lower(&g_big, 0, &[(Seqs, 1), (Context, 16384), (Rows, 8)], &cuda).unwrap();
    let names_big: Vec<&str> = plan_big.steps.iter().map(|s| s.kernel.name()).collect();
    assert!(
        !names_big.contains(&"fast_qsa_batch"),
        "expected fallback for block_topk > 2048, got {names_big:?}"
    );
}

#[test]
fn fast_qsa_whole_parity() {
    let cases = [
        (2u64, 24u64, 2u64, 20u64, qsa_cfg(2, 4, 8)),
        (2, 48, 4, 128, qsa_cfg(4, 16, 64)),
        (1, 40, 5, 64, qsa_cfg(4, 12, 32)),
    ];
    for (seqs, ctx, heads, dim, cfg) in cases {
        let g = whole_qsa_graph(seqs, ctx, heads, dim, cfg);
        let sizes = [(Seqs, seqs), (Context, ctx)];
        let mut noise = Noise(41 + ctx + heads);
        let w: Vec<Tensor> = g
            .weights
            .iter()
            .map(|w| fill(&g, &w.ty, &sizes, &mut noise).unwrap())
            .collect();
        let ins: Vec<Tensor> = g.entries[0]
            .inputs
            .iter()
            .map(|p| fill(&g, &p.ty, &sizes, &mut noise).unwrap())
            .collect();
        let want = run(&g, &w, 0, &ins).unwrap();
        let views: Vec<_> = ins.iter().map(Tensor::view).collect();
        for settings in runs() {
            if settings.gpu() != Some(Backend::Cuda) {
                continue;
            }
            let dev = Device::guess(&settings);
            let plan = lower(&g, 0, &sizes, &dev).unwrap();
            let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
            assert!(
                names.contains(&"fast_qsa_keys") && names.contains(&"fast_qsa_batch"),
                "whole ({seqs},{ctx},{heads},{dim}): expected fast_qsa, got {names:?}"
            );
            let mut runner = open(plan, &settings).unwrap();
            for (i, t) in w.iter().enumerate() {
                runner.load(i as u32, t.view()).unwrap();
            }
            let got = runner.run(&views).unwrap();
            assert_eq!(
                got[0].indices().unwrap(),
                want[0].indices().unwrap(),
                "whole ({seqs},{ctx},{heads},{dim}) ids mismatch"
            );
        }
    }
}

fn upload_reversed_tables(runner: &mut dyn tessera_run::Run, plan: &tessera_lower::Plan) {
    for slot in [plan.table, plan.index_table].into_iter().flatten() {
        let pages: Vec<u8> = (0..slot.len as u32)
            .rev()
            .flat_map(u32::to_le_bytes)
            .collect();
        runner.held_mut().upload(slot, &pages).unwrap();
    }
}

#[test]
fn fast_qsa_ragged_parity() {
    let seqs = 2usize;
    let ctx = 64usize;
    let heads = 4usize;
    let dim = 128usize;
    // Non-power-of-2 block_topk=3 stresses bitonic padding and tie clamping.
    let cfg = qsa_cfg(4, 12, 64);
    let picks = cfg.picks() as usize;
    let g = ragged_qsa_graph(seqs as u64, ctx as u64, 36, heads as u64, dim as u64, cfg);
    let sizes = [(Seqs, seqs as u64), (Context, ctx as u64), (Rows, 36)];
    let mut noise = Noise(97);
    let w: Vec<Tensor> = g
        .weights
        .iter()
        .map(|w| fill(&g, &w.ty, &sizes, &mut noise).unwrap())
        .collect();

    // Mixed-slot chunks: boundary, all-zero ties, and multi-page reads.
    let mut chunk0_pairs = Vec::new();
    for p in 0..18 {
        chunk0_pairs.push((0usize, p));
        chunk0_pairs.push((1usize, p));
    }
    let mut chunk1_pairs = Vec::new();
    for p in 18..36 {
        chunk1_pairs.push((1usize, p));
        chunk1_pairs.push((0usize, p));
    }
    let mut chunk2_pairs = Vec::new();
    for p in 36..54 {
        chunk2_pairs.push((0usize, p));
        chunk2_pairs.push((1usize, p));
    }

    let make_chunk = |pairs: &[(usize, usize)], zero_q: bool, noise: &mut Noise| -> Vec<Tensor> {
        let rows = pairs.len();
        let mut qi_data = vec![0.0f32; rows * heads * dim];
        if !zero_q {
            let tmp = fill(
                &g,
                &TensorType::new([Rows, INDEX_HEADS, INDEX_DIM], DType::F32),
                &[(Rows, rows as u64)],
                noise,
            )
            .unwrap();
            qi_data.copy_from_slice(tmp.floats().unwrap());
        }
        let kr_t = fill(
            &g,
            &TensorType::new([Rows, INDEX_DIM], DType::F32),
            &[(Rows, rows as u64)],
            noise,
        )
        .unwrap();
        let slots = Tensor::u32(vec![rows], pairs.iter().map(|p| p.0 as u32).collect());
        let pos = Tensor::u32(vec![rows], pairs.iter().map(|p| p.1 as u32).collect());
        vec![
            Tensor::f32(vec![rows, heads, dim], qi_data),
            kr_t,
            slots,
            pos,
        ]
    };

    let feeds0 = make_chunk(&chunk0_pairs, false, &mut noise);
    // All-zero queries force 100% ties to verify index tie-breaking.
    let feeds1 = make_chunk(&chunk1_pairs, true, &mut noise);
    let feeds2 = make_chunk(&chunk2_pairs, false, &mut noise);

    let mut store = Store::default();
    let want0 = run_kept(&g, &w, &mut store, 0, &feeds0).unwrap();
    let want1 = run_kept(&g, &w, &mut store, 0, &feeds1).unwrap();
    let want2 = run_kept(&g, &w, &mut store, 0, &feeds2).unwrap();

    for settings in runs() {
        if settings.gpu() != Some(Backend::Cuda) {
            continue;
        }
        for paged in [false, true] {
            let mut dev = Device::guess(&settings);
            if paged {
                dev.kept = &kept::PAGED16;
            }
            let plan = lower(&g, 0, &sizes, &dev).unwrap();
            let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
            assert!(
                names.contains(&"fast_qsa_keys") && names.contains(&"fast_qsa_batch"),
                "paged={paged}: expected fast_qsa, got {names:?}"
            );
            let mut runner = open(plan.clone(), &settings).unwrap();
            upload_reversed_tables(runner.as_mut(), &plan);
            for (i, t) in w.iter().enumerate() {
                runner.load(i as u32, t.view()).unwrap();
            }
            let v0: Vec<_> = feeds0.iter().map(Tensor::view).collect();
            let v1: Vec<_> = feeds1.iter().map(Tensor::view).collect();
            let v2: Vec<_> = feeds2.iter().map(Tensor::view).collect();
            let got0 = runner.run(&v0).unwrap();
            let got1 = runner.run(&v1).unwrap();
            let got2 = runner.run(&v2).unwrap();
            assert_eq!(
                got0[0].indices().unwrap(),
                want0[0].indices().unwrap(),
                "paged={paged} chunk0 ids mismatch (picks={picks})"
            );
            assert_eq!(
                got1[0].indices().unwrap(),
                want1[0].indices().unwrap(),
                "paged={paged} chunk1 all-zero tie ids mismatch"
            );
            assert_eq!(
                got2[0].indices().unwrap(),
                want2[0].indices().unwrap(),
                "paged={paged} chunk2 multi-page ids mismatch"
            );
        }
    }
}

#[test]
fn fast_qsa_qwen38_parity() {
    // Qwen 3.8 Flash dimensions: heads=4, dim=128, compress=4, budget=2048.
    let ctx = 2600u64;
    let rows = 64u64;
    let cfg = qsa_cfg(4, 2048, 64);
    let g = ragged_qsa_graph(1, ctx, rows, 4, 128, cfg);
    let sizes = [(Seqs, 1), (Context, ctx), (Rows, rows)];
    let mut noise = Noise(313);
    let w: Vec<Tensor> = g
        .weights
        .iter()
        .map(|w| fill(&g, &w.ty, &sizes, &mut noise).unwrap())
        .collect();

    // Populate KV in 64-row chunks up to 640 complete blocks.
    let mut chunks = Vec::new();
    for base in (0..2560usize).step_by(rows as usize) {
        let qi = fill(
            &g,
            &TensorType::new([Rows, INDEX_HEADS, INDEX_DIM], DType::F32),
            &[(Rows, rows)],
            &mut noise,
        )
        .unwrap();
        let kr = fill(
            &g,
            &TensorType::new([Rows, INDEX_DIM], DType::F32),
            &[(Rows, rows)],
            &mut noise,
        )
        .unwrap();
        let slots = Tensor::u32(vec![rows as usize], vec![0u32; rows as usize]);
        let pos = Tensor::u32(
            vec![rows as usize],
            (base..base + rows as usize).map(|p| p as u32).collect(),
        );
        chunks.push(vec![qi, kr, slots, pos]);
    }

    for settings in runs() {
        if settings.gpu() != Some(Backend::Cuda) {
            continue;
        }
        // Compare CUDA fast_qsa against portable CUDA qsa across dense & paged16.
        let pin_cases = [
            (Pins::default().kept(F32_FORM), "f32"),
            (Pins::default().kept(BF16_FORM), "bf16"),
            (Pins::default().kept(FP8_FORM), "fp8"),
            (Pins::all(BF16_FORM).kept(FP8_FORM), "bf16_io_fp8_kv"),
        ];
        for paged in [false, true] {
            for (pins, label) in &pin_cases {
                let mut dev_fast = Device::guess(&settings).pinned(pins.clone());
                let mut dev_ref = Device::guess(&settings)
                    .pinned(pins.clone())
                    .without("fast_qsa_batch");
                if paged {
                    dev_fast.kept = &kept::PAGED16;
                    dev_ref.kept = &kept::PAGED16;
                } else {
                    dev_fast.kept = kept::DENSE;
                    dev_ref.kept = kept::DENSE;
                }
                let plan_fast = lower(&g, 0, &sizes, &dev_fast).unwrap();
                let plan_ref = lower(&g, 0, &sizes, &dev_ref).unwrap();
                assert!(
                    plan_fast
                        .steps
                        .iter()
                        .any(|s| s.kernel.name() == "fast_qsa_batch")
                );
                assert!(
                    plan_ref
                        .steps
                        .iter()
                        .all(|s| s.kernel.name() != "fast_qsa_batch")
                );
                let mut r_fast = open(plan_fast.clone(), &settings).unwrap();
                let mut r_ref = open(plan_ref.clone(), &settings).unwrap();
                upload_reversed_tables(r_fast.as_mut(), &plan_fast);
                upload_reversed_tables(r_ref.as_mut(), &plan_ref);
                for (i, t) in w.iter().enumerate() {
                    r_fast.load(i as u32, t.view()).unwrap();
                    r_ref.load(i as u32, t.view()).unwrap();
                }
                for (ci, feeds) in chunks.iter().enumerate() {
                    let views: Vec<_> = feeds.iter().map(Tensor::view).collect();
                    let got = r_fast.run(&views).unwrap();
                    let want = r_ref.run(&views).unwrap();
                    if ci + 2 >= chunks.len() {
                        let g_ids = got[0].indices().unwrap();
                        let w_ids = want[0].indices().unwrap();
                        let diffs = g_ids
                            .iter()
                            .zip(w_ids.iter())
                            .filter(|(a, b)| a != b)
                            .count();
                        let picks = cfg.picks() as usize;
                        let mut set_mismatches = 0usize;
                        for r in 0..rows as usize {
                            let mut gs: Vec<usize> = g_ids[r * picks..(r + 1) * picks].to_vec();
                            let mut ws: Vec<usize> = w_ids[r * picks..(r + 1) * picks].to_vec();
                            gs.sort_unstable();
                            ws.sort_unstable();
                            if gs != ws {
                                set_mismatches += 1;
                            }
                        }
                        assert_eq!(
                            set_mismatches, 0,
                            "Qwen 3.8 scale paged={paged} {label} chunk {ci} set mismatch",
                        );
                        // Allow rare 1-ULP near-tie adjacent rank swaps.
                        assert!(
                            diffs <= 32,
                            "Qwen 3.8 scale paged={paged} {label} chunk {ci}: {diffs} rank diffs",
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn fast_qsa_parent_parity() {
    let (n, dim) = (4usize, 128usize);
    let sizes = [(Seqs, 1), (Context, n as u64)];
    let norm = Tensor::f32(vec![dim], vec![0.0f32; dim]);

    // Serial FMA RMS matches parent CUDA on cutoff boundary.
    let g_rms = whole_qsa_graph(1, n as u64, 1, dim as u64, qsa_cfg(1, 1, 0));
    let x = f32::from_bits(0x3c2431ec);
    let mut k_rms = vec![0.0f32; n * dim];
    k_rms[0] = 1.0;
    k_rms[1..127].fill(x);
    k_rms[dim..dim + 126].fill(x);
    k_rms[dim + 126] = 1.0;
    let mut q_rms = vec![0.0f32; n * dim];
    for row in q_rms.chunks_mut(dim) {
        row[1] = 1.0;
    }
    let ins_rms = [
        Tensor::f32(vec![1, n, 1, dim], q_rms),
        Tensor::f32(vec![1, n, dim], k_rms),
    ];

    // Full-range RoPE preserves sign at extreme angle 2^55.
    let mut cfg_rope = qsa_cfg(1, 1, 4);
    cfg_rope.theta = 2.0f32.powi(-110);
    cfg_rope.eps = 1.0 - 1.0 / 128.0;
    let g_rope = whole_qsa_graph(1, n as u64, 1, dim as u64, cfg_rope);
    let mut k_rope = vec![0.0f32; n * dim];
    k_rope[dim + 1] = 1.0;
    let mut q_rope = vec![0.0f32; n * dim];
    for row in q_rope.chunks_mut(dim) {
        row[1] = 1.0;
    }
    let ins_rope = [
        Tensor::f32(vec![1, n, 1, dim], q_rope),
        Tensor::f32(vec![1, n, dim], k_rope),
    ];
    let rope_interp = run(&g_rope, std::slice::from_ref(&norm), 0, &ins_rope).unwrap();
    assert_eq!(rope_interp[0].indices().unwrap(), &[0, 0, 0, 0]);

    // Angle=5 tie matches parent CUDA cosf(5) = 0x3e913c2b.
    let (n_trig, dim_trig) = (6usize, 4usize);
    let sizes_trig = [(Seqs, 1), (Context, n_trig as u64)];
    let norm_trig = Tensor::f32(vec![dim_trig], vec![0.0f32; dim_trig]);
    let g_trig = whole_qsa_graph(1, n_trig as u64, 1, dim_trig as u64, qsa_cfg(1, 1, 2));
    let mut k_trig = vec![0.0f32; n_trig * dim_trig];
    k_trig[2] = 1.0;
    k_trig[5 * dim_trig] = 1.0;
    let mut q_trig = vec![0.0f32; n_trig * dim_trig];
    let anchor = f32::from_bits(0x3e913c2b);
    for row in q_trig.chunks_mut(dim_trig) {
        row[0] = 1.0;
        row[2] = anchor;
    }
    let ins_trig = [
        Tensor::f32(vec![1, n_trig, 1, dim_trig], q_trig),
        Tensor::f32(vec![1, n_trig, dim_trig], k_trig),
    ];

    // Angle=2 two-lane rotation matches parent FMA order.
    let n_rot = 3usize;
    let sizes_rot = [(Seqs, 1), (Context, n_rot as u64)];
    let mut cfg_rot = qsa_cfg(1, 1, 2);
    cfg_rot.eps = 1.0 - (1.0 + 0.375 * 0.375) / 128.0;
    let g_rot = whole_qsa_graph(1, n_rot as u64, 1, dim as u64, cfg_rot);
    let mut k_rot = vec![0.0f32; n_rot * dim];
    k_rot[2] = 1.0;
    k_rot[3] = 0.375;
    k_rot[2 * dim] = 1.0;
    k_rot[2 * dim + 1] = 0.375;
    let mut q_rot = vec![0.0f32; n_rot * dim];
    let rot_anchor = f32::from_bits(0x3f40d47e);
    for row in q_rot.chunks_mut(dim) {
        row[1] = 1.0;
        row[2] = rot_anchor;
    }
    let ins_rot = [
        Tensor::f32(vec![1, n_rot, 1, dim], q_rot),
        Tensor::f32(vec![1, n_rot, dim], k_rot),
    ];

    for settings in runs() {
        if settings.gpu() != Some(Backend::Cuda) {
            continue;
        }
        let dev_fast = Device::guess(&settings).pinned(Pins::all(F32_FORM));
        let dev_parent = dev_fast
            .clone()
            .without("fast_qsa_keys")
            .without("fast_qsa_batch");

        let run_pair = |g: &Graph,
                        sz: &[(DimName, u64)],
                        norm_t: &Tensor,
                        ins: &[Tensor],
                        expect_fast: bool,
                        want: &[usize],
                        label: &str| {
            let plan_f = lower(g, 0, sz, &dev_fast).unwrap();
            let plan_p = lower(g, 0, sz, &dev_parent).unwrap();
            assert_eq!(
                plan_f
                    .steps
                    .iter()
                    .any(|s| s.kernel.name() == "fast_qsa_keys"),
                expect_fast,
                "{label}: unexpected fast_qsa selection"
            );
            assert!(
                plan_p
                    .steps
                    .iter()
                    .all(|s| s.kernel.name() != "fast_qsa_keys"),
                "{label}: parent plan unexpectedly selected fast_qsa"
            );
            let mut rf = open(plan_f, &settings).unwrap();
            let mut rp = open(plan_p, &settings).unwrap();
            rf.load(0, norm_t.view()).unwrap();
            rp.load(0, norm_t.view()).unwrap();
            let views: Vec<_> = ins.iter().map(Tensor::view).collect();
            let got_f = rf.run(&views).unwrap();
            let got_p = rp.run(&views).unwrap();
            assert_eq!(
                got_f[0].indices().unwrap(),
                got_p[0].indices().unwrap(),
                "{label}: diverged from parent CUDA"
            );
            assert_eq!(got_f[0].indices().unwrap(), want, "{label}: wrong IDs");
        };

        run_pair(
            &g_rms,
            &sizes,
            &norm,
            &ins_rms,
            true,
            &[0, 1, 1, 1],
            "RMS FMA cutoff",
        );
        run_pair(
            &g_rope,
            &sizes,
            &norm,
            &ins_rope,
            false,
            &rope_interp[0].indices().unwrap(),
            "large-angle RoPE",
        );
        run_pair(
            &g_trig,
            &sizes_trig,
            &norm_trig,
            &ins_trig,
            true,
            &[0, 0, 0, 0, 0, 0],
            "angle=5 trig tie",
        );
        run_pair(
            &g_rot,
            &sizes_rot,
            &norm,
            &ins_rot,
            true,
            &[0, 0, 2],
            "angle=2 rotation FMA",
        );
    }
}

fn mrope_grid(seqs: usize, ctx: usize, mode: u8) -> Tensor {
    let mut data = Vec::with_capacity(seqs * ctx * 3);
    for s in 0..seqs {
        for t in 0..ctx {
            let (ct, ch, cw) = match mode {
                0 => (t as u32, t as u32, t as u32),
                2 => (
                    200_000 + (s * 128 + t) as u32,
                    500_000 + (t / 4 + s * 19) as u32,
                    1_000_000 + (t % 4 + s * 29) as u32,
                ),
                _ => (
                    (t / 4 + s * 5) as u32,
                    (t % 6 + s * 7 + 3) as u32,
                    (t * 2 + s * 11 + 1) as u32,
                ),
            };
            data.extend_from_slice(&[ct, ch, cw]);
        }
    }
    Tensor::u32(vec![seqs, ctx, 3], data)
}

fn cuda_device() -> Device {
    let mut plat = LowerPlatform::host(Limits {
        lanes: 32,
        group_bytes: 48 * 1024,
        group_threads: 1024,
        compiler: true,
        ..Limits::assumed()
    });
    plat.backend = "cuda".into();
    plat.arch = "sm_121".into();
    plat.units = 48;
    plat.bandwidth = 273e9;
    Device::default().on(plat)
}

fn find_qsa_keys(plan: &tessera_lower::Plan) -> &tessera_lower::Step {
    let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
    assert!(
        names.contains(&"fast_qsa_batch"),
        "expected fast_qsa_batch, got {names:?}"
    );
    plan.steps
        .iter()
        .find(|s| s.kernel.name() == "fast_qsa_keys")
        .unwrap_or_else(|| panic!("expected fast_qsa_keys, got {names:?}"))
}

fn mrope_tail(step: &tessera_lower::Step) -> Vec<u32> {
    let args = &step.launches()[0].args;
    assert_eq!(args.len(), 26);
    args[19..26].iter().map(|a| a.u32().unwrap()).collect()
}

#[test]
fn fast_qsa_mrope_selection() {
    let cuda = cuda_device();
    let qwen4 = qsa_mrope_cfg(4, 2048, 64, 1e7, [11, 11, 10], true);
    let contig = qsa_mrope_cfg(4, 16, 16, 1e4, [4, 2, 2], false);

    // Whole-sequence Qwen4 M-RoPE lowers with 3 reads and stride=ctx.
    let g_whole = whole_qsa_graph(1, 2600, 4, 128, qwen4);
    let plan_w = lower(&g_whole, 0, &[(Seqs, 1), (Context, 2600)], &cuda).unwrap();
    let ks_w = find_qsa_keys(&plan_w);
    assert_eq!(ks_w.reads.len(), 3);
    assert!(!matches!(ks_w.launches()[0].args[18], Arg::KeptHost(_)));
    assert_eq!(mrope_tail(ks_w), vec![1, 1, 3, 11, 11, 10, 2600]);
    let Source::Fixed { text, entry } = ks_w.kernel.source() else {
        panic!("expected fixed CUDA source");
    };
    assert_eq!(entry, "tessera_qsa_keys");
    assert!(text[Backend::Cuda].contains("s_mrope"));

    // Ragged Qwen4 M-RoPE across forms and dense/paged16 layouts.
    let pin_cases = [
        Pins::default().kept(F32_FORM),
        Pins::default().kept(BF16_FORM),
        Pins::default().kept(FP8_FORM),
        Pins::all(BF16_FORM).kept(FP8_FORM),
    ];
    let g_rag = ragged_qsa_graph(2, 2600, 16, 4, 128, qwen4);
    for (paged, layout) in [(false, kept::DENSE), (true, &kept::PAGED16 as _)] {
        for pins in &pin_cases {
            let mut dev = cuda.clone().pinned(pins.clone());
            dev.kept = layout;
            let plan = lower(&g_rag, 0, &[(Seqs, 2), (Context, 2600), (Rows, 16)], &dev).unwrap();
            let ks = find_qsa_keys(&plan);
            assert_eq!(ks.reads.len(), 3);
            let args = &ks.launches()[0].args;
            assert_eq!(
                matches!(args[4], Arg::KeptHost(s) if s == ks.reads[0]),
                paged
            );
            assert_eq!(
                matches!(args[18], Arg::KeptHost(s) if s == ks.reads[2]),
                paged
            );
            assert_eq!(mrope_tail(ks), vec![1, 1, 3, 11, 11, 10, 0]);
        }
    }

    // Qwen4 1M context stays within QSA_MAX_ROPE_ANGLE.
    let g_1m = ragged_qsa_graph(1, 1_048_576, 4, 4, 128, qwen4);
    let mut dev_1m = cuda.clone().pinned(Pins::all(BF16_FORM).kept(FP8_FORM));
    dev_1m.kept = &kept::PAGED16;
    let plan_1m = lower(
        &g_1m,
        0,
        &[(Seqs, 1), (Context, 1_048_576), (Rows, 4)],
        &dev_1m,
    )
    .unwrap();
    find_qsa_keys(&plan_1m);

    // Contiguous M-RoPE sets interleaved=0, 1D QSA keeps zero flags.
    let g_ctg = whole_qsa_graph(1, 48, 4, 32, contig);
    let plan_c = lower(&g_ctg, 0, &[(Seqs, 1), (Context, 48)], &cuda).unwrap();
    assert_eq!(
        mrope_tail(find_qsa_keys(&plan_c)),
        vec![1, 0, 3, 4, 2, 2, 48]
    );

    let g_1d = whole_qsa_graph(1, 48, 4, 128, qsa_cfg(4, 16, 64));
    let plan_1d = lower(&g_1d, 0, &[(Seqs, 1), (Context, 48)], &cuda).unwrap();
    let ks_1d = find_qsa_keys(&plan_1d);
    assert_eq!(ks_1d.reads.len(), 2);
    assert_eq!(mrope_tail(ks_1d), vec![0; 7]);

    // Budget covering all blocks falls back to qsa_all.
    let g_all = ragged_qsa_graph(1, 64, 8, 4, 128, qwen4);
    let plan_all = lower(&g_all, 0, &[(Seqs, 1), (Context, 64), (Rows, 8)], &cuda).unwrap();
    assert!(
        plan_all
            .steps
            .iter()
            .all(|s| s.kernel.name() != "fast_qsa_keys")
    );
    assert!(
        plan_all
            .steps
            .iter()
            .any(|s| s.kernel.name() == "qsa_expand")
    );
}

#[test]
fn fast_qsa_mrope_parity() {
    let (seqs, ctx, heads, dim) = (2usize, 48usize, 4usize, 128usize);
    let sizes = [(Seqs, seqs as u64), (Context, ctx as u64)];
    let cfg_1d = Qsa {
        theta: 1e7,
        ..qsa_cfg(4, 16, 64)
    };
    let cfg_inter = qsa_mrope_cfg(4, 16, 64, 1e7, [11, 11, 10], true);
    let g_1d = whole_qsa_graph(seqs as u64, ctx as u64, heads as u64, dim as u64, cfg_1d);
    let g_mr = whole_qsa_graph(seqs as u64, ctx as u64, heads as u64, dim as u64, cfg_inter);
    let mut noise = Noise(701);
    let w: Vec<Tensor> = g_1d
        .weights
        .iter()
        .map(|wt| fill(&g_1d, &wt.ty, &sizes, &mut noise).unwrap())
        .collect();
    let base: Vec<Tensor> = g_1d.entries[0]
        .inputs
        .iter()
        .map(|p| fill(&g_1d, &p.ty, &sizes, &mut noise).unwrap())
        .collect();
    let with_mr = |mode| {
        [
            base[0].clone(),
            base[1].clone(),
            mrope_grid(seqs, ctx, mode),
        ]
    };
    let (ins_diag, ins_dist, ins_high) = (with_mr(0), with_mr(1), with_mr(2));

    let want_1d = run(&g_1d, &w, 0, &base).unwrap()[0].indices().unwrap();
    let want_diag = run(&g_mr, &w, 0, &ins_diag).unwrap()[0].indices().unwrap();
    let want_dist = run(&g_mr, &w, 0, &ins_dist).unwrap()[0].indices().unwrap();
    let want_high = run(&g_mr, &w, 0, &ins_high).unwrap()[0].indices().unwrap();
    assert_eq!(want_diag, want_1d, "diagonal M-RoPE must match 1D RoPE");
    assert_ne!(
        want_dist, want_1d,
        "distinct 3D coords must differ from 1D RoPE"
    );

    // Contiguous M-RoPE whole-sequence reference.
    let cfg_ctg = qsa_mrope_cfg(4, 12, 16, 1e4, [4, 2, 2], false);
    let g_ctg = whole_qsa_graph(2, 40, 4, 32, cfg_ctg);
    let sz_ctg = [(Seqs, 2), (Context, 40)];
    let w_ctg = vec![fill(&g_ctg, &g_ctg.weights[0].ty, &sz_ctg, &mut noise).unwrap()];
    let ins_ctg = [
        fill(&g_ctg, &g_ctg.entries[0].inputs[0].ty, &sz_ctg, &mut noise).unwrap(),
        fill(&g_ctg, &g_ctg.entries[0].inputs[1].ty, &sz_ctg, &mut noise).unwrap(),
        mrope_grid(2, 40, 1),
    ];
    let want_ctg = run(&g_ctg, &w_ctg, 0, &ins_ctg).unwrap()[0]
        .indices()
        .unwrap();

    // Ragged multi-chunk Qwen4 M-RoPE reference.
    let cfg_rag = qsa_mrope_cfg(4, 12, 64, 1e7, [11, 11, 10], true);
    let g_rag = ragged_qsa_graph(2, 64, 36, 4, 128, cfg_rag);
    let sz_rag = [(Seqs, 2), (Context, 64), (Rows, 36)];
    let w_rag = vec![fill(&g_rag, &g_rag.weights[0].ty, &sz_rag, &mut noise).unwrap()];
    let make_rag = |range: std::ops::Range<usize>, flip: bool, noise: &mut Noise| -> Vec<Tensor> {
        let pairs: Vec<(usize, usize)> = range
            .flat_map(|p| [(usize::from(flip), p), (usize::from(!flip), p)])
            .collect();
        let rows = pairs.len();
        let rsz = [(Rows, rows as u64)];
        let qi = fill(&g_rag, &g_rag.entries[0].inputs[0].ty, &rsz, noise).unwrap();
        let kr = fill(&g_rag, &g_rag.entries[0].inputs[1].ty, &rsz, noise).unwrap();
        let slots = Tensor::u32(vec![rows], pairs.iter().map(|p| p.0 as u32).collect());
        let pos = Tensor::u32(vec![rows], pairs.iter().map(|p| p.1 as u32).collect());
        let mr: Vec<u32> = pairs
            .iter()
            .flat_map(|&(s, p)| {
                [
                    (p / 4 + s * 3) as u32,
                    (p % 5 + s * 7 + 2) as u32,
                    (200_000 + p * 2 + s * 11) as u32,
                ]
            })
            .collect();
        vec![qi, kr, slots, pos, Tensor::u32(vec![rows, 3], mr)]
    };
    let rag_chunks = [
        make_rag(0..18, false, &mut noise),
        make_rag(18..36, true, &mut noise),
        make_rag(36..54, false, &mut noise),
    ];
    let mut store = Store::default();
    let rag_wants: Vec<Vec<usize>> = rag_chunks
        .iter()
        .map(|f| {
            run_kept(&g_rag, &w_rag, &mut store, 0, f).unwrap()[0]
                .indices()
                .unwrap()
        })
        .collect();

    for settings in runs() {
        if settings.gpu() != Some(Backend::Cuda) {
            continue;
        }
        let dev_fast = Device::guess(&settings);
        let dev_ref = dev_fast
            .clone()
            .without("fast_qsa_keys")
            .without("fast_qsa_batch");
        let check_whole = |g: &Graph,
                           sz: &[(DimName, u64)],
                           wt: &[Tensor],
                           ins: &[Tensor],
                           want_ids: &[usize],
                           exact_interp: bool,
                           label: &str| {
            let (pf, pr) = (
                lower(g, 0, sz, &dev_fast).unwrap(),
                lower(g, 0, sz, &dev_ref).unwrap(),
            );
            find_qsa_keys(&pf);
            assert!(pr.steps.iter().all(|s| s.kernel.name() != "fast_qsa_keys"));
            let (mut rf, mut rr) = (open(pf, &settings).unwrap(), open(pr, &settings).unwrap());
            for (i, t) in wt.iter().enumerate() {
                rf.load(i as u32, t.view()).unwrap();
                rr.load(i as u32, t.view()).unwrap();
            }
            let views: Vec<_> = ins.iter().map(Tensor::view).collect();
            let got_f = rf.run(&views).unwrap()[0].indices().unwrap();
            let got_r = rr.run(&views).unwrap()[0].indices().unwrap();
            assert_eq!(got_f, got_r, "{label} vs ref");
            if exact_interp {
                assert_eq!(got_f, want_ids, "{label} vs interp");
            } else {
                // CUDA vs libm powf 1-ULP diffs amplify at 1e6 coords.
                let diff = got_f.iter().zip(want_ids).filter(|(a, b)| a != b).count();
                assert!(diff * 100 <= got_f.len(), "{label}: {diff} diffs vs interp");
            }
        };
        check_whole(&g_mr, &sizes, &w, &ins_diag, &want_diag, true, "diag");
        check_whole(&g_mr, &sizes, &w, &ins_dist, &want_dist, true, "distinct");
        check_whole(
            &g_mr,
            &sizes,
            &w,
            &ins_high,
            &want_high,
            false,
            "payne-hanek",
        );
        check_whole(
            &g_ctg,
            &sz_ctg,
            &w_ctg,
            &ins_ctg,
            &want_ctg,
            true,
            "contiguous",
        );
        for paged in [false, true] {
            let mut dev = Device::guess(&settings);
            if paged {
                dev.kept = &kept::PAGED16;
            }
            let plan = lower(&g_rag, 0, &sz_rag, &dev).unwrap();
            find_qsa_keys(&plan);
            let mut runner = open(plan.clone(), &settings).unwrap();
            upload_reversed_tables(runner.as_mut(), &plan);
            runner.load(0, w_rag[0].view()).unwrap();
            for (ci, (feeds, want)) in rag_chunks.iter().zip(&rag_wants).enumerate() {
                let views: Vec<_> = feeds.iter().map(Tensor::view).collect();
                let got = runner.run(&views).unwrap()[0].indices().unwrap();
                assert_eq!(got, *want, "ragged mrope paged={paged} chunk={ci}");
            }
        }
    }
}
