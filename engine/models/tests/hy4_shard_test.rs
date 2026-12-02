//! TP=2 sharding and numerical parity tests for Hy4-flash.

use tessera_graph::{Graph, MoeShard, NodeId, Op, Parts, Placement, Stage, shard_mode};
use tessera_interp::{Tensor, run, run_parts};
use tessera_models::hy4::{Config, PlainLatent, RotatedLatent, program, stepper};
use tessera_testkit::{Noise, max_abs_diff, weights};

/// Counts `Stage::AllReduce` nodes reachable from entry 0 outputs.
fn live_all_reduces(g: &Graph) -> usize {
    let mut live = vec![false; g.nodes.len()];
    let mut stack: Vec<NodeId> = g.entries[0].outputs.iter().map(|o| o.node).collect();
    while let Some(id) = stack.pop() {
        let i = id.0 as usize;
        if std::mem::replace(&mut live[i], true) {
            continue;
        }
        stack.extend(g.node(id).args.iter().copied());
    }
    g.nodes
        .iter()
        .enumerate()
        .filter(|(i, n)| live[*i] && matches!(&n.op, Op::Row(r) if r.0.contains(&Stage::AllReduce)))
        .count()
}

#[test]
fn hy4_tp2_shard_counts() {
    let cfg = Config::hy4_flash(1, 2048);
    let g = stepper::<RotatedLatent>(&cfg);
    for (name, mode) in [("EP", MoeShard::Ep), ("TP", MoeShard::Tp)] {
        let sh = shard_mode(&g, &Parts::even(2), &|_, _, _, _| true, mode).unwrap();
        let ar = live_all_reduces(&sh.graph);
        let split_w = sh
            .graph
            .weights
            .iter()
            .filter(|w| w.ty.placement != Placement::Replicated)
            .count();
        let dsa_o_split = sh
            .graph
            .weights
            .iter()
            .filter(|w| {
                let p = format!("{:?}", w.path);
                p.contains("Field(\"dsa\")")
                    && p.contains("Field(\"o\")")
                    && w.ty.placement != Placement::Replicated
            })
            .count();
        let swa_o_split = sh
            .graph
            .weights
            .iter()
            .filter(|w| {
                let p = format!("{:?}", w.path);
                p.contains("Field(\"swa\")")
                    && p.contains("Field(\"o\")")
                    && w.ty.placement != Placement::Replicated
            })
            .count();
        let dense_split = sh
            .graph
            .weights
            .iter()
            .filter(|w| {
                format!("{:?}", w.path).contains("Field(\"dense\")")
                    && w.ty.placement != Placement::Replicated
            })
            .count();
        eprintln!(
            "HY4 {name} TP=2: live_AllReduce={ar} split_w={split_w} dsa_o={dsa_o_split}/12 swa_o={swa_o_split}/30 dense={dense_split}/3 whole_rej={}",
            sh.whole.len()
        );
        assert_eq!(dsa_o_split, 12, "{name}: all 12 DSA layers must shard");
        assert_eq!(swa_o_split, 30, "{name}: all 30 SWA layers must shard");
        assert_eq!(dense_split, 3, "{name}: layer-0 dense MLP must shard");
        assert_eq!(
            ar, 84,
            "{name}: expected 84 live AllReduces (42 attn + 1 dense + 41 merged MoE)"
        );
    }
}

#[test]
fn hy4_tp2_parity() {
    let cfg = Config::hy4_small();
    let g = program::<PlainLatent>(&cfg);
    let mut rng = Noise(4242);
    let w = weights(&g, &mut rng);
    let toks = Tensor::u32(vec![1, 6], vec![1, 4, 2, 7, 5, 3]);
    let pos = Tensor::u32(vec![1, 6], vec![0, 1, 2, 3, 4, 5]);
    let want = run(&g, &w, 0, &[toks.clone(), pos.clone()]).unwrap();

    let parts = Parts::even(2);
    for mode in [MoeShard::Ep, MoeShard::Tp] {
        let sh = shard_mode(&g, &parts, &|_, _, _, _| true, mode).unwrap();
        let got = run_parts(&sh.graph, &w, 0, &[toks.clone(), pos.clone()], &parts).unwrap();
        let diff = max_abs_diff(got[0].floats().unwrap(), want[0].floats().unwrap());
        eprintln!("hy4_small {mode:?} TP=2 max_abs_diff={diff:.3e}");
        assert!(diff < 1e-4, "{mode:?} TP=2 max_abs_diff={diff:.3e}");
    }
}
