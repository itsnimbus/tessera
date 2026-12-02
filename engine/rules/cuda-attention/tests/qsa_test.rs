//! CUDA QSA key, scoring, and top-k parity tests.

use tessera_attention as _;
use tessera_cuda_attention as _;

use tessera_device::Backend;
use tessera_graph::DimName::{self, Context, Rows, Seqs};
use tessera_graph::{DType, Dim, EntryKind, Graph, PathSeg, Port, Qsa, Role, TensorType};
use tessera_interp::{Store, Tensor, run, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM};
use tessera_lower::{Device, Pins, kept, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, fill};
use tessera_trace::Model;

const INDEX_HEADS: DimName = DimName::named("IndexHeads");
const INDEX_DIM: DimName = DimName::named("IndexDim");
const INDEX_BLOCK_DIM: DimName = DimName::named("IndexBlockDim");

fn qsa_cfg(compress: u32, budget: u32, rotary: u32) -> Qsa {
    Qsa {
        compress,
        budget,
        rotary,
        theta: 1e4,
        eps: 1e-6,
        ragged: false,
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

fn whole_qsa_graph(seqs: u64, ctx: u64, heads: u64, dim: u64, cfg: Qsa) -> Graph {
    let m = make_qsa_model(seqs, ctx, None, heads, dim);
    let kn = m.weight(
        &[PathSeg::Field("k_norm".into())],
        TensorType::new([INDEX_DIM], DType::F32),
    );
    let [qi, kr] = m.entry(
        EntryKind::Forward,
        [
            Port {
                role: Role::Tokens,
                ty: TensorType::new([Seqs, Context, INDEX_HEADS, INDEX_DIM], DType::F32),
            },
            Port {
                role: Role::Tokens,
                ty: TensorType::new([Seqs, Context, INDEX_DIM], DType::F32),
            },
        ],
    );
    let picked = m.qsa(cfg, [&qi, &kr, &kn]);
    m.finish([(Role::Keys, &picked)])
}

fn ragged_qsa_graph(seqs: u64, ctx: u64, rows: u64, heads: u64, dim: u64, cfg: Qsa) -> Graph {
    build_ragged_qsa([seqs, ctx, rows, heads, dim], cfg, false, 0)
}

fn build_ragged_qsa(
    [seqs, ctx, rows, heads, dim]: [u64; 5],
    cfg: Qsa,
    cached: bool,
    mode: u8,
) -> Graph {
    let mut dims = vec![
        Dim::fixed(INDEX_HEADS, heads),
        Dim::fixed(INDEX_DIM, dim),
        Dim::bounded(Seqs, seqs),
        Dim::bounded(Context, ctx),
        Dim::bounded(Rows, rows),
    ];
    if cached {
        dims.push(Dim::fixed(INDEX_BLOCK_DIM, dim / u64::from(cfg.compress)));
    }
    let m = Model::new(dims);
    let kn_w = (mode != 2).then(|| {
        m.weight(
            &[PathSeg::Field("k_norm".into())],
            TensorType::new([INDEX_DIM], DType::F32),
        )
    });
    let pt = |role, ty| Port { role, ty };
    let p_q = pt(
        Role::Tokens,
        TensorType::new([Rows, INDEX_HEADS, INDEX_DIM], DType::F32),
    );
    let p_k = pt(Role::Tokens, TensorType::new([Rows, INDEX_DIM], DType::F32));
    let p_sl = pt(Role::Slots, TensorType::new([Rows], DType::U32));
    let p_pos = pt(Role::Positions, TensorType::new([Rows], DType::U32));
    let ([qi, kr, slots, pos], kn) = if mode == 2 {
        let p_kn = pt(Role::Tokens, TensorType::new([INDEX_DIM], DType::F32));
        let [qi, kr, slots, pos, kn] = m.entry(EntryKind::Step, [p_q, p_k, p_sl, p_pos, p_kn]);
        ([qi, kr, slots, pos], kn)
    } else {
        (
            m.entry(EntryKind::Step, [p_q, p_k, p_sl, p_pos]),
            kn_w.unwrap(),
        )
    };
    let kr_kept = m.kept(TensorType::new([Seqs, Context, INDEX_DIM], DType::F32));
    let by = [&slots, &pos];
    let kr_all = kr.append(&kr_kept, by);
    let kr_in = if mode == 1 { kr_all.scale(1.0) } else { kr_all };
    let picked = if cached {
        let bk = m.kept(TensorType::new(
            [Seqs, Context, INDEX_BLOCK_DIM],
            DType::F32,
        ));
        m.qsa_rows_cached(cfg, [&qi, &kr_in, &kn], by, &bk)
    } else {
        m.qsa_rows(cfg, [&qi, &kr_in, &kn], by)
    };
    m.finish([(Role::Keys, &picked)])
}

#[test]
fn fast_qsa_selection() {
    let cuda = Device::default().favoring("fast_qsa");
    for kv_form in [F32_FORM, BF16_FORM, FP8_FORM] {
        let g = ragged_qsa_graph(2, 64, 16, 4, 128, qsa_cfg(4, 16, 64));
        let dev = cuda.clone().pinned(Pins::default().kept(kv_form));
        let ns = plan_names(&lower(&g, 0, &[(Seqs, 2), (Context, 64), (Rows, 16)], &dev).unwrap());
        assert!(
            ns.contains(&"fast_qsa_keys") && ns.contains(&"fast_qsa_batch"),
            "{ns:?}"
        );
    }
    // Budget covers all blocks so qsa_expand handles it.
    let g_all = ragged_qsa_graph(2, 16, 8, 4, 128, qsa_cfg(4, 32, 64));
    let ns_all =
        plan_names(&lower(&g_all, 0, &[(Seqs, 2), (Context, 16), (Rows, 8)], &cuda).unwrap());
    assert!(
        !ns_all.contains(&"fast_qsa_batch") && ns_all.contains(&"qsa_expand"),
        "{ns_all:?}"
    );
    // block_topk > 2048 -> fast_qsa declines cleanly.
    let g_big = ragged_qsa_graph(1, 16384, 8, 4, 128, qsa_cfg(4, 8196, 64));
    let ns_big =
        plan_names(&lower(&g_big, 0, &[(Seqs, 1), (Context, 16384), (Rows, 8)], &cuda).unwrap());
    assert!(!ns_big.contains(&"fast_qsa_batch"), "{ns_big:?}");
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
            let plan = lower(&g, 0, &sizes, &Device::guess(&settings)).unwrap();
            let ns = plan_names(&plan);
            assert!(
                ns.contains(&"fast_qsa_keys") && ns.contains(&"fast_qsa_batch"),
                "{ns:?}"
            );
            let got = open_loaded(plan, &settings, &w).run(&views).unwrap();
            assert_eq!(
                got[0].indices().unwrap(),
                want[0].indices().unwrap(),
                "whole ({seqs},{ctx},{heads},{dim})"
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
    let (seqs, ctx, heads, dim) = (2usize, 64usize, 4usize, 128usize);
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
    let chunk0_pairs: Vec<_> = (0..18).flat_map(|p| [(0usize, p), (1, p)]).collect();
    let chunk1_pairs: Vec<_> = (18..36).flat_map(|p| [(1usize, p), (0, p)]).collect();
    let chunk2_pairs: Vec<_> = (36..54).flat_map(|p| [(0usize, p), (1, p)]).collect();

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
fn fast_qsa_rms_cutoff() {
    // Dimension-order RMS sum preserves top-k cutoff membership on near-ties.
    let (n, dim) = (4usize, 128usize);
    let g = whole_qsa_graph(1, n as u64, 1, dim as u64, qsa_cfg(1, 1, 0));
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

fn open_loaded(
    plan: tessera_lower::Plan,
    settings: &tessera_lower::Settings,
    w: &[Tensor],
) -> Box<dyn tessera_run::Run> {
    let mut r = open(plan.clone(), settings).unwrap();
    upload_reversed_tables(r.as_mut(), &plan);
    for (i, t) in w.iter().enumerate() {
        r.load(i as u32, t.view()).unwrap();
    }
    r
}

fn plan_names(plan: &tessera_lower::Plan) -> Vec<&'static str> {
    plan.steps.iter().map(|s| s.kernel.name()).collect()
}

fn assert_shallow_cuda(plan: &tessera_lower::Plan, tag: &str) {
    let ns = plan_names(plan);
    assert!(
        ns.contains(&"fast_qsa_keys_inc") && !ns.contains(&"qsa_keys"),
        "{tag}: {ns:?}"
    );
    let bs = plan
        .steps
        .iter()
        .find(|s| s.kernel.name() == "fast_qsa_batch")
        .unwrap();
    assert_eq!(
        bs.launches().len(),
        1,
        "{tag}: shallow batch must skip score launch"
    );
}

#[test]
fn fast_qsa_cached_selection() {
    let cuda = Device::default().favoring("fast_qsa");
    let sizes = [(Seqs, 2), (Context, 64), (Rows, 16)];
    let g = build_ragged_qsa([2, 64, 16, 4, 128], qsa_cfg(4, 16, 64), true, 0);
    for kv_form in [F32_FORM, BF16_FORM, FP8_FORM] {
        for lay in [kept::DENSE, &kept::PAGED16 as &'static dyn kept::Layout] {
            let mut dev = cuda.clone().pinned(Pins::default().kept(kv_form));
            dev.kept = lay;
            let ns = plan_names(&lower(&g, 0, &sizes, &dev).unwrap());
            assert!(
                ns.contains(&"fast_qsa_keys_inc")
                    && ns.contains(&"fast_qsa_batch")
                    && !ns.contains(&"fast_qsa_keys"),
                "{ns:?}"
            );
        }
    }
    // Transformed k and dynamic k_norm fall back to uncached.
    for mode in [1u8, 2u8] {
        let gm = build_ragged_qsa([2, 64, 16, 4, 128], qsa_cfg(4, 16, 64), true, mode);
        let ns = plan_names(&lower(&gm, 0, &sizes, &cuda).unwrap());
        assert!(
            ns.contains(&"fast_qsa_keys")
                && ns.contains(&"fast_qsa_batch")
                && !ns.contains(&"fast_qsa_keys_inc"),
            "{ns:?}"
        );
    }
}

#[test]
fn fast_qsa_cached_parity() {
    let g = build_ragged_qsa([2, 64, 36, 4, 128], qsa_cfg(4, 12, 64), true, 0);
    let sizes = [(Seqs, 2), (Context, 64), (Rows, 36)];
    let mut noise = Noise(211);
    let w: Vec<Tensor> = g
        .weights
        .iter()
        .map(|w| fill(&g, &w.ty, &sizes, &mut noise).unwrap())
        .collect();
    let mk = |pairs: &[(usize, usize)], n: &mut Noise| -> Vec<Tensor> {
        let (r, sz) = (pairs.len(), [(Rows, pairs.len() as u64)]);
        vec![
            fill(
                &g,
                &TensorType::new([Rows, INDEX_HEADS, INDEX_DIM], DType::F32),
                &sz,
                n,
            )
            .unwrap(),
            fill(&g, &TensorType::new([Rows, INDEX_DIM], DType::F32), &sz, n).unwrap(),
            Tensor::u32(vec![r], pairs.iter().map(|p| p.0 as u32).collect()),
            Tensor::u32(vec![r], pairs.iter().map(|p| p.1 as u32).collect()),
        ]
    };
    // Mixed-slot chunks with block split and overwrite.
    let c0: Vec<_> = (0..18).flat_map(|p| [(0, p), (1, p)]).collect();
    let c1: Vec<_> = [(0, 0), (1, 18)]
        .into_iter()
        .chain((18..35).flat_map(|p| [(0, p), (1, p + 1)]))
        .collect();
    let c2: Vec<_> = (35..53).flat_map(|p| [(0, p), (1, p + 1)]).collect();
    let chunks = [
        mk(&c0, &mut noise),
        mk(&c1, &mut noise),
        mk(&c2, &mut noise),
    ];
    let mut store = Store::default();
    let wants: Vec<_> = chunks
        .iter()
        .map(|f| run_kept(&g, &w, &mut store, 0, f).unwrap())
        .collect();
    let lays: [&'static dyn kept::Layout; 2] = [kept::DENSE, &kept::PAGED16];

    for settings in runs() {
        if settings.gpu() != Some(Backend::Cuda) {
            continue;
        }
        // Exact F32 parity across dense and paged16.
        for lay in lays {
            let mut dev = Device::guess(&settings).pinned(Pins::default().kept(F32_FORM));
            dev.kept = lay;
            let plan = lower(&g, 0, &sizes, &dev).unwrap();
            assert!(
                plan.steps
                    .iter()
                    .any(|s| s.kernel.name() == "fast_qsa_keys_inc")
            );
            let mut runner = open_loaded(plan, &settings, &w);
            for (ci, (feeds, want)) in chunks.iter().zip(&wants).enumerate() {
                let vs: Vec<_> = feeds.iter().map(Tensor::view).collect();
                assert_eq!(
                    runner.run(&vs).unwrap()[0].indices().unwrap(),
                    want[0].indices().unwrap(),
                    "f32 {} c={ci}",
                    lay.name()
                );
            }
        }
        // Narrow KV and pinned BF16 parity vs portable qsa.
        for pins in [
            Pins::default().kept(BF16_FORM),
            Pins::default().kept(FP8_FORM),
            Pins::all(BF16_FORM),
            Pins::all(BF16_FORM).kept(FP8_FORM),
        ] {
            for lay in lays {
                let mut df = Device::guess(&settings).pinned(pins.clone());
                df.kept = lay;
                let dr = df
                    .clone()
                    .without("fast_qsa_keys_inc")
                    .without("fast_qsa_batch");
                let (pf, pr) = (
                    lower(&g, 0, &sizes, &df).unwrap(),
                    lower(&g, 0, &sizes, &dr).unwrap(),
                );
                assert!(
                    pf.steps
                        .iter()
                        .any(|s| s.kernel.name() == "fast_qsa_keys_inc")
                );
                assert!(pr.steps.iter().all(|s| s.kernel.name() != "fast_qsa_batch"));
                let (mut rf, mut rr) = (
                    open_loaded(pf, &settings, &w),
                    open_loaded(pr, &settings, &w),
                );
                for (ci, feeds) in chunks.iter().enumerate() {
                    let vs: Vec<_> = feeds.iter().map(Tensor::view).collect();
                    assert_eq!(
                        rf.run(&vs).unwrap()[0].indices().unwrap(),
                        rr.run(&vs).unwrap()[0].indices().unwrap(),
                        "{} c={ci}",
                        lay.name()
                    );
                }
            }
        }
        // Shallow cached (max_blocks <= block_topk): unfavored CUDA picks inc + 1-launch batch.
        let mut ds = Device::guess(&settings).pinned(Pins::default().kept(FP8_FORM));
        ds.kept = &kept::PAGED16;
        for rows in [1u64, 6] {
            let g2 = build_ragged_qsa([1, 2048, rows, 4, 128], qsa_cfg(4, 2048, 64), true, 0);
            let p2 = lower(&g2, 0, &[(Seqs, 1), (Context, 2048), (Rows, rows)], &ds).unwrap();
            assert_shallow_cuda(&p2, &format!("r={rows}"));
        }
        let gs = build_ragged_qsa([2, 64, 36, 4, 128], qsa_cfg(4, 64, 64), true, 0);
        let ps = lower(&gs, 0, &sizes, &ds).unwrap();
        assert_shallow_cuda(&ps, "ctx64");
        let (mut rs, mut st) = (open_loaded(ps, &settings, &w), Store::default());
        for (ci, feeds) in chunks.iter().enumerate() {
            let want = run_kept(&gs, &w, &mut st, 0, feeds).unwrap();
            let vs: Vec<_> = feeds.iter().map(Tensor::view).collect();
            assert_eq!(
                rs.run(&vs).unwrap()[0].indices().unwrap(),
                want[0].indices().unwrap(),
                "shallow c={ci}"
            );
        }
    }
}

#[test]
fn fast_qsa_cached_range() {
    // Extreme finite keys and cancellation stay bit-consistent across all paths.
    let (mx, tiny, empty) = (f32::MAX, f32::from_bits(1), &[][..]);
    let cancel_f32 = [16777216.0f32, 1.0, -16777216.0, 0.0];
    let cancel_ovf = [mx, mx, -mx, -mx, 1e-12, 0.0, 0.0, 0.0];
    let cancel_f64_4 = [2.0f32.powi(-60), -2.0f32.powi(30), 2.0f32.powi(30), 0.0];
    let cancel_f64_8 = [1e-30f32, 1e30, -1e30, 0.0, 0.0, 0.0, 0.0, 0.0];
    let neg_zero = [0.0f32, -tiny];
    let cases = [
        (4, 1e20, empty, 1e-6, 1, "1e20"),
        (4, 1e38, empty, 1e-6, 1, "1e38"),
        (4, 1e-20, empty, 0.0, 1, "1e-20"),
        (4, tiny, empty, 0.0, 1, "tiny"),
        (10, mx, empty, 1e-6, 1, "max"),
        (4, 1.0, &cancel_f32[..], 1e-6, 1, "cancel-f32"),
        (8, 1.0, &cancel_ovf[..], 1e-6, 1, "cancel-ovf"),
        (4, 1.0, &cancel_f64_4[..], 1e-6, 1, "cancel-f64-4"),
        (4, 1.0, &cancel_f64_4[..], 0.0, 1, "cancel-f64-4-0"),
        (8, 1.0, &cancel_f64_8[..], 0.0, 1, "cancel-f64-8"),
        (2, 1.0, &neg_zero[..], 1e-6, 0, "neg-zero"),
    ];
    for (r, scale, b1, eps, wb, lbl) in cases {
        let (rows, dim) = (4 * r, 4 * r);
        let sz = [(Seqs, 1), (Context, rows as u64), (Rows, rows as u64)];
        let norm = [Tensor::f32(vec![dim], vec![0.0f32; dim])];
        let want: Vec<usize> = (wb * r..(wb + 1) * r).collect();
        let cfg = Qsa {
            eps,
            ..qsa_cfg(r as u32, r as u32, 0)
        };
        let (mut kr, mut qi) = (vec![0.0f32; rows * dim], vec![0.0f32; rows * dim]);
        for t in 0..rows {
            let v = if t / r == 1 && !b1.is_empty() {
                b1[t % r]
            } else {
                scale
            };
            kr[t * dim + [0, 1, 2, 2][t / r]] = v;
            qi[t * dim + 1] = 1.0;
        }
        let feeds = [
            Tensor::f32(vec![rows, 1, dim], qi),
            Tensor::f32(vec![rows, dim], kr),
            Tensor::u32(vec![rows], vec![0u32; rows]),
            Tensor::u32(vec![rows], (0..rows as u32).collect()),
        ];
        let vs: Vec<_> = feeds.iter().map(Tensor::view).collect();
        let base = (rows - 1) * cfg.picks() as usize;
        for (cached, mode, want_k) in [
            (true, "cached", "fast_qsa_keys_inc"),
            (false, "uncached", "fast_qsa_keys"),
        ] {
            let chk = |got: Vec<usize>, tag| {
                assert_eq!(&got[base..base + r], &want[..], "{lbl} {mode} {tag}");
            };
            let g = build_ragged_qsa([1, rows as u64, rows as u64, 1, dim as u64], cfg, cached, 0);
            let w = run_kept(&g, &norm, &mut Store::default(), 0, &feeds).unwrap();
            chk(w[0].indices().unwrap(), "i");
            for st in runs() {
                let dp = Device::guess(&st)
                    .pinned(Pins::all(F32_FORM))
                    .without("fast_qsa_keys")
                    .without("fast_qsa_keys_inc")
                    .without("fast_qsa_batch");
                let plan_p = lower(&g, 0, &sz, &dp).unwrap();
                assert!(
                    plan_names(&plan_p)
                        .iter()
                        .all(|n| !n.starts_with("fast_qsa"))
                );
                let gp = open_loaded(plan_p, &st, &norm).run(&vs).unwrap();
                chk(gp[0].indices().unwrap(), "p");
                if st.gpu() != Some(Backend::Cuda) {
                    continue;
                }
                let plan =
                    lower(&g, 0, &sz, &Device::guess(&st).pinned(Pins::all(F32_FORM))).unwrap();
                assert!(plan_names(&plan).contains(&want_k), "{lbl} {mode} {want_k}");
                let gc = open_loaded(plan, &st, &norm).run(&vs).unwrap();
                chk(gc[0].indices().unwrap(), "c");
            }
        }
    }
}

#[test]
fn fast_qsa_override_isolation() {
    use tessera_run::overrides::{Overrides, entry};

    let dir = tessera_testkit::scratch(&format!("qsa-cuda-ov-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let files = Overrides::<()>::new(dir.clone(), Backend::Cuda);
    let legacy = [
        "tessera_qsa_batch",
        "plan_qsa_keys_dense",
        "plan_qsa_score",
        "plan_qsa_all",
    ];
    for n in legacy {
        std::fs::write(files.path(n), "// legacy\n").unwrap();
    }
    let dev_fast = Device::default().favoring("fast_qsa");
    let dev_port = Device::default()
        .without("fast_qsa_batch")
        .without("fast_qsa_keys")
        .without("fast_qsa_keys_inc");
    let sz = [(Seqs, 2), (Context, 64), (Rows, 16)];
    let gs = [
        (
            build_ragged_qsa([2, 64, 16, 4, 128], qsa_cfg(4, 16, 64), true, 0),
            "c",
        ),
        (ragged_qsa_graph(2, 64, 16, 4, 128, qsa_cfg(4, 16, 64)), "u"),
    ];
    for (dev, is_fast) in [(&dev_fast, true), (&dev_port, false)] {
        for (g, tag) in &gs {
            let plan = lower(g, 0, &sz, dev).unwrap();
            if is_fast {
                let b = plan
                    .steps
                    .iter()
                    .find(|s| s.kernel.name() == "fast_qsa_batch")
                    .unwrap();
                assert_eq!(entry(&b.kernel.source()), "tessera_qsa_batch_v2", "{tag}");
            }
            for step in &plan.steps {
                let src = step.kernel.source();
                let key = entry(&src);
                assert!(!legacy.contains(&key), "{tag}: reused {key}");
                assert!(
                    files.scan(key, false, String::new).is_none(),
                    "{tag}: hit {key}"
                );
            }
        }
    }
    for n in legacy {
        std::fs::remove_file(files.path(n)).unwrap();
    }
    std::fs::remove_dir(dir).unwrap();
}
