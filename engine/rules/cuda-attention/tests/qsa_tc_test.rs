//! CUDA BF16 Tensor-Core QSA (`tessera_qsa_batch_tc`) tests.

mod qsa_common;

use qsa_common::{
    Ctx, DIM, HEADS, TC_ENTRY, build_qsa, cfg, check_edge, check_layouts, chunk, cuda_dev,
    entry_of, sz, tc_dev, weights,
};
use tessera_attention as _;
use tessera_cuda_attention as _;
use tessera_device::Backend;
use tessera_graph::{
    DType, Dim,
    DimName::{Context, Seqs},
    EntryKind, Graph, PathSeg, Port, Qsa, Role, TensorType,
};
use tessera_interp::run;
use tessera_lower::{
    Compute, Device, Pins, Settings,
    form::{BF16_FORM, F32_FORM, FP8_FORM},
    lower,
};
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, fill};
use tessera_trace::Model;

fn has_tc(s: &Settings) -> bool {
    s.gpu() == Some(Backend::Cuda) && Device::guess(s).platform.bf16_tile().is_some()
}

fn whole_graph(seqs: u64, ctx: u64, h: u64, d: u64, q: Qsa) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Seqs, seqs),
        Dim::bounded(Context, ctx),
        Dim::fixed(HEADS, h),
        Dim::fixed(DIM, d),
    ]);
    let tok = |ty| Port {
        role: Role::Tokens,
        ty,
    };
    let [qi, kr] = m.entry(
        EntryKind::Forward,
        [
            tok(TensorType::new([Seqs, Context, HEADS, DIM], DType::F32)),
            tok(TensorType::new([Seqs, Context, DIM], DType::F32)),
        ],
    );
    let kn = m.weight(
        &[PathSeg::Field("k_norm".into())],
        TensorType::new([DIM], DType::F32),
    );
    let out = m.qsa(q, [&qi, &kr, &kn]);
    m.finish([(Role::Keys, &out)])
}

fn assert_rows(got: &[usize], exact: &[usize], picks: usize, max_d: usize, label: &str) {
    if got != exact {
        let bad = got
            .chunks_exact(picks)
            .zip(exact.chunks_exact(picks))
            .filter(|(a, b)| a != b)
            .count();
        assert!(bad <= max_d, "{label}: {bad} rows differed (max {max_d})");
    }
}

#[test]
fn fast_qsa_tc_selection() {
    check_layouts("sm_80", tc_dev, TC_ENTRY);
    let g = build_qsa([2, 2048, 2048, 4, 128], cfg(4, 64, 64), true, false);
    for rows in [1u64, 64, 2048] {
        let d = sz(2, 2048, rows);
        for arch in [
            "sm_75", "sm_80", "sm_86", "sm_89", "sm_90", "sm_100", "sm_120", "sm_121",
        ] {
            let base = cuda_dev(arch).pinned(Pins::all(BF16_FORM).kept(FP8_FORM));
            assert_eq!(
                entry_of(&lower(&g, 0, &d, &base).unwrap()),
                "tessera_qsa_batch_v2"
            );
            let want = if arch == "sm_75" {
                "tessera_qsa_batch_v2"
            } else {
                TC_ENTRY
            };
            assert_eq!(
                entry_of(&lower(&g, 0, &d, &base.with_compute(Compute::Bf16)).unwrap()),
                want
            );
        }
    }
}

#[test]
fn qsa_tc_bf16_parity() {
    let cases = [
        (2, 48, 4, 128, cfg(4, 16, 64), true),
        (1, 64, 16, 256, cfg(4, 16, 64), true),
        (1, 64, 24, 256, cfg(4, 12, 64), true),
        (2, 32, 1, 12, cfg(2, 4, 8), true),
        (2, 40, 3, 20, cfg(4, 12, 16), true),
        (1, 48, 5, 36, cfg(4, 12, 16), true),
        (1, 48, 7, 136, cfg(4, 12, 64), true),
    ];
    for s in runs().into_iter().filter(has_tc) {
        Ctx(&s, tc_dev, TC_ENTRY).shapes(&cases, 301, |a, e, q, ci| {
            assert_rows(a, e, q.picks() as usize, 0, &format!("bf16 case={ci}"));
        });
    }
}

#[test]
fn qsa_tc_whole_parity() {
    let cases = [
        (2, 48, 4, 128, cfg(4, 16, 64)),
        (1, 64, 16, 256, cfg(4, 16, 64)),
        (2, 32, 3, 20, cfg(4, 8, 8)),
    ];
    for s in runs().into_iter().filter(has_tc) {
        let (c, de) = (
            Ctx(&s, tc_dev, TC_ENTRY),
            Device::guess(&s).pinned(Pins::all(F32_FORM)),
        );
        for (ci, &(seqs, ctx, h, d, q)) in cases.iter().enumerate() {
            let (g, dims) = (
                whole_graph(seqs, ctx, h, d, q),
                [(Seqs, seqs), (Context, ctx)],
            );
            let mut n = Noise(401 + ci as u64 * 19);
            let w = weights(&g, &dims, &mut n);
            let ins: Vec<_> = g.entries[0]
                .inputs
                .iter()
                .map(|p| fill(&g, &p.ty, &dims, &mut n).unwrap())
                .collect();
            let (e, t) = c.pair(&g, &dims, &w, &ins, &de);
            assert_eq!(e, run(&g, &w, 0, &ins).unwrap()[0].indices().unwrap());
            assert_rows(&t, &e, q.picks() as usize, 2, &format!("whole case={ci}"));
        }
    }
}

#[test]
fn qsa_tc_ragged_parity() {
    let ps = [
        Pins::all(BF16_FORM).activations(BF16_FORM).kept(FP8_FORM),
        Pins::all(BF16_FORM).activations(BF16_FORM).kept(BF16_FORM),
        Pins::all(F32_FORM),
    ];
    for s in runs().into_iter().filter(has_tc) {
        Ctx(&s, tc_dev, TC_ENTRY).ragged(&[true, false], &ps, |a, e, c, p, lbl| {
            let md = if c && p.kept.name() != "f32" { 0 } else { 2 };
            assert_rows(a, e, cfg(4, 12, 64).picks() as usize, md, lbl);
        });
    }
}

#[test]
fn qsa_tc_batch_parity() {
    let (q, d) = (cfg(4, 16, 64), sz(1, 320, 300));
    let g = build_qsa([1, 320, 300, 16, 256], q, true, true);
    let mut n = Noise(911);
    let (w, f) = (
        weights(&g, &d, &mut n),
        chunk(&g, &(0..300).map(|p| (0, p)).collect::<Vec<_>>(), &mut n),
    );
    let pins = Pins::all(BF16_FORM).activations(BF16_FORM).kept(BF16_FORM);
    for s in runs().into_iter().filter(has_tc) {
        let de = Device::guess(&s).pinned(pins.clone());
        let (e, t) = Ctx(&s, tc_dev, TC_ENTRY).pair(&g, &d, &w, &f, &de);
        assert_rows(&t, &e, q.picks() as usize, 0, "multi-batch");
    }
}

#[test]
fn qsa_tc_edge_parity() {
    check_edge(false, None);
    for s in runs().into_iter().filter(has_tc) {
        check_edge(false, Some(&Ctx(&s, tc_dev, TC_ENTRY)));
    }
}
