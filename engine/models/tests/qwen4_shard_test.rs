//! TP=2 sharding regressions for Qwen 3.8 and rotated DFlash.

use tessera_graph::DimName::{Context, Embedding, Picks, Rows, Segments, Seqs};
use tessera_graph::{
    Act, DType, Dim, DimExpr, EntryKind, MoeShard, NodeId, Op, Parts, PathSeg, Placement, Port,
    Role, Select, Sharded, Stage, TensorType, View, shard_mode,
};
use tessera_interp::{Tensor, run};
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Cache, Device, Pins, T, Term, Tree, Wants, lower};
use tessera_models::Stack;
use tessera_models::dflash;
use tessera_models::qwen4_exp::{self, Index, Ple, RotatedMoe};
use tessera_models::qwen35::{Mixing, Recurrent};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, weights};
use tessera_trace::{Model, Norm};

/// Asserts no whole placements and the expected live `AllReduce` count.
fn assert_clean_shard(sh: &Sharded, want_ar: usize, label: &str) {
    assert!(
        sh.whole.is_empty(),
        "{label}: {:?}",
        &sh.whole[..sh.whole.len().min(5)]
    );
    let g = &sh.graph;
    let mut live = vec![false; g.nodes.len()];
    let mut stack: Vec<NodeId> = g.entries[0].outputs.iter().map(|o| o.node).collect();
    while let Some(id) = stack.pop() {
        if !std::mem::replace(&mut live[id.0 as usize], true) {
            stack.extend(g.node(id).args.iter().copied());
        }
    }
    let ar = g
        .nodes
        .iter()
        .enumerate()
        .filter(|(i, n)| live[*i] && matches!(&n.op, Op::Row(r) if r.0.contains(&Stage::AllReduce)))
        .count();
    assert_eq!(ar, want_ar, "{label}");
}

fn qwen38_cfg() -> qwen4_exp::Config {
    let layers = (0..48)
        .map(|l| match (l + 1) % 4 {
            0 => Mixing::Full,
            _ => Mixing::Linear,
        })
        .collect();
    qwen4_exp::Config {
        stack: Stack::sized([248_320, 2560, 48, 16, 256, 512], 1, 2048),
        kv_heads: 2,
        rotary: 64,
        rope_theta: 1e7,
        eps: 1e-6,
        hc_count: 4,
        hc_rank: 320,
        experts: 512,
        top_k: 10,
        shared_ffn: 512,
        linear: Recurrent {
            key_heads: 16,
            value_heads: 32,
            key_dim: 128,
            value_dim: 128,
            window: 4,
        },
        gate_act: Act::Sigmoid,
        layers,
        qsa: Some(Index {
            heads: 4,
            head_dim: 128,
            budget: 2048,
            compress: 4,
        }),
        ple: Some(Ple {
            layer: 1,
            dim: 256,
            window: 4,
            dilation: 3,
            heads: 16,
        }),
        eos_token: 151_645,
        tied: false,
    }
}

#[test]
fn qwen38_tp2_shard_clean() {
    let g = qwen4_exp::stepper::<RotatedMoe>(&qwen38_cfg());
    for (mode, want_split) in [(MoeShard::Ep, 769usize), (MoeShard::Tp, 913)] {
        let sh = shard_mode(&g, &Parts::even(2), &|_, _, _, _| true, mode).unwrap();
        assert_clean_shard(&sh, 96, &format!("{mode:?}"));
        let split_w = sh
            .graph
            .weights
            .iter()
            .filter(|w| w.ty.placement != Placement::Replicated)
            .count();
        assert_eq!(split_w, want_split, "{mode:?}");
    }

    let dg = qwen4_exp::stepper::<qwen4_exp::DenseMlp>(&qwen4_exp::Config::qwen4_27b(1, 2048));
    let dsh = shard_mode(&dg, &Parts::even(2), &|_, _, _, _| true, MoeShard::Ep).unwrap();
    assert!(
        dsh.whole.is_empty(),
        "27b: {:?}",
        &dsh.whole[..dsh.whole.len().min(5)]
    );
    let embed = dsh
        .graph
        .weights
        .iter()
        .find(|w| PathSeg::dotted(&w.path) == "embed")
        .unwrap();
    assert_eq!(embed.ty.placement, Placement::Replicated);
}

#[test]
fn dflash_rotated_tp2_clean() {
    let target = dflash::TargetSpec {
        vocab: 248_320,
        hidden: 2560,
        layers: 48,
        tied: false,
    };
    let mut cfg = dflash::Config::toy(&target, 16, 0, 1, 2048);
    cfg.stack.layers = 5;
    cfg.stack.hidden = 2560;
    cfg.stack.heads = 16;
    cfg.kv_heads = 2;
    cfg.stack.head_dim = 128;
    cfg.stack.ffn = 512;
    cfg.target_layers = vec![1, 12, 24, 36, 47];
    let g = dflash::stepper_rotated::<Norm>(&cfg);
    let sh = dflash::shard(&g, &Parts::even(2), &|_, _, _, _| true).unwrap();
    assert_clean_shard(&sh, 10, "dflash");
    for suffix in [
        "q.w", "q.svh", "k.w", "k.svh", "v.w", "v.svh", "o.w", "o.suh",
    ] {
        let count = sh
            .graph
            .weights
            .iter()
            .filter(|w| {
                PathSeg::dotted(&w.path).ends_with(suffix)
                    && w.ty.placement != Placement::Replicated
            })
            .count();
        assert_eq!(count, 5, "{suffix}");
    }
}

/// Checks exact f32 forms on integer-cast chains and bf16 elsewhere.
fn assert_exact_chain(tree: &Tree, expect_gather: bool) {
    let (mut cast_u32, mut cast_f32, mut exact_concat, mut exact_gather) = (0, 0, 0, 0);
    let (mut bf16_val_branch, mut bf16_matmuls) = (0, 0);
    for i in 0..tree.len() {
        let n = tree.node(T(i as u32));
        if matches!(n.term, Term::Op(Op::Matmul)) && n.form.name() == "bf16" {
            bf16_matmuls += 1;
        }
        if n.term != Term::Op(Op::Cast(DType::U32)) {
            continue;
        }
        cast_u32 += 1;
        let (mut stack, mut seen) = (vec![n.args[0]], vec![false; tree.len()]);
        while let Some(cur) = stack.pop() {
            if std::mem::replace(&mut seen[cur.0 as usize], true) {
                continue;
            }
            let cn = tree.node(cur);
            assert_eq!(cn.form.name(), "f32", "term {:?} rounded", cn.term);
            match &cn.term {
                Term::Op(Op::Cast(DType::F32)) => {
                    assert_eq!(tree.node(cn.args[0]).form.dtype(), DType::U32);
                    cast_f32 += 1;
                }
                Term::Op(Op::View(View::Concat)) => {
                    exact_concat += 1;
                    for &a in &cn.args {
                        if tree.node(a).form.name() == "bf16" {
                            bf16_val_branch += 1;
                        } else {
                            stack.push(a);
                        }
                    }
                }
                Term::Op(Op::View(_) | Op::Select(Select::Take | Select::Gather)) => {
                    stack.push(cn.args[0]);
                }
                Term::Stage(Stage::AllGather) => {
                    exact_gather += 1;
                    stack.push(cn.args[0]);
                }
                _ => {}
            }
        }
    }
    assert!(cast_u32 > 0 && cast_f32 > 0 && exact_concat > 0 && bf16_matmuls > 0);
    if expect_gather {
        assert!(exact_gather > 0 && bf16_val_branch > 0);
        let val_slice = (0..tree.len()).any(|i| {
            let n = tree.node(T(i as u32));
            matches!(
                &n.term,
                Term::Op(Op::View(View::Slice { axis: 1, .. }))
                    if n.form.name() == "bf16"
                        && tree.node(n.args[0]).term == Term::Stage(Stage::AllGather)
            )
        });
        assert!(val_slice, "gathered value slice must stay bf16");
    }
}

#[test]
fn bf16_store_forms() {
    let pins = Pins::default().activations(BF16_FORM);
    let kept = Device::default().kept;

    // TP=2 shard_topk_from at Qwen 3.8 vocab size.
    let target = dflash::TargetSpec {
        vocab: 248_320,
        hidden: 64,
        layers: 4,
        tied: false,
    };
    let mut cfg = dflash::Config::toy(&target, 4, 0, 1, 32);
    cfg.target_layers = vec![1, 2];
    let g = dflash::stepper::<Norm>(&cfg);
    let parts = Parts::even(2);
    let sh = dflash::shard(&g, &parts, &|_, _, _, _| true)
        .unwrap()
        .graph
        .wired(DType::F32);
    let sizes = [
        (Seqs, 1),
        (Rows, 4),
        (Context, 16),
        (Segments, 1),
        (Picks, 1),
    ];
    for rank in 0..2 {
        let tree = Tree::upto(
            &sh,
            0,
            Wants::role(&sh, 0, Role::Tokens),
            &sizes,
            &[],
            &pins,
            kept,
            &parts,
            rank,
        )
        .unwrap();
        assert_exact_chain(&tree, true);
    }

    // TP=1 MarkovWeights::walk lowering and execution > 256.
    let mk_target = dflash::TargetSpec {
        vocab: 1024,
        hidden: 16,
        layers: 2,
        tied: false,
    };
    let mut mk_cfg = dflash::Config::toy(&mk_target, 4, 0, 1, 24);
    mk_cfg.sliding_window = Some(16);
    mk_cfg.sample_from_anchor = true;
    mk_cfg.markov = Some(dflash::MarkovConfig {
        rank: 8,
        confidence: Some(true),
    });
    let mk_g = dflash::stepper::<Norm>(&mk_cfg);
    let mk_dims = [
        (Seqs, 1),
        (Rows, 2),
        (Context, 6),
        (Segments, 1),
        (Picks, 1),
    ];
    let mk_tree = Tree::upto(
        &mk_g,
        0,
        Wants::role(&mk_g, 0, Role::Tokens),
        &mk_dims,
        &[],
        &pins,
        kept,
        &Parts::even(1),
        0,
    )
    .unwrap();
    assert_exact_chain(&mk_tree, false);

    let mut mk_w = weights(&mk_g, &mut Noise(89));
    let head = mk_g
        .weights
        .iter()
        .position(|wt| matches!(wt.path.last(), Some(PathSeg::Field(f)) if f == "head"))
        .unwrap();
    let cols = mk_w[head].shape[1];
    let mut hdata = vec![0.0f32; mk_w[head].shape[0] * cols];
    hdata[777 * cols..778 * cols].fill(100.0);
    hdata[779 * cols..780 * cols].fill(-100.0);
    mk_w[head] = Tensor::f32(mk_w[head].shape.clone(), hdata);
    let tap_w = mk_g
        .dims
        .iter()
        .find(|d| d.name == Embedding)
        .unwrap()
        .size
        .max() as usize;
    let feeds = vec![
        Tensor::u32(vec![4], vec![2, 0, 0, 0]),
        Tensor::u32(vec![4], vec![2, 3, 4, 5]),
        Tensor::u32(vec![4], vec![0; 4]),
        Tensor::u32(vec![4], vec![5; 4]),
        Tensor::f32(vec![2, tap_w], vec![0.1; 2 * tap_w]),
        Tensor::u32(vec![6], vec![0, 1, 2, 3, 4, 5]),
        Tensor::u32(vec![6], vec![0; 6]),
    ];
    let want = run(&mk_g, &mk_w, 0, &feeds).unwrap()[0]
        .indices()
        .unwrap()
        .to_vec();
    assert!(want.iter().all(|&id| id == 777 || id == 779));
    let wants = Wants::role(&mk_g, 0, Role::Tokens);
    for settings in runs() {
        let dev = Device::guess(&settings).pinned(pins.clone());
        let mut cache = Cache::default();
        let (plan, _) = cache.wanting(&mk_g, 0, wants, &mk_dims, &[], &dev).unwrap();
        let mut runner = open(plan.clone(), &settings).unwrap();
        for (i, t) in mk_w.iter().enumerate() {
            runner.load(i as u32, t.view()).unwrap();
        }
        let views: Vec<_> = feeds.iter().map(Tensor::view).collect();
        let got = runner.run(&views).unwrap()[0].indices().unwrap().to_vec();
        assert_eq!(got, want, "markov bf16-store rounded");
    }
}

#[test]
fn bf16_store_roundtrip() {
    let m = Model::new(vec![Dim::bounded(Rows, 4)]);
    let r = DimExpr::from(Rows);
    let [vals, ids, pick] = m.entry(
        EntryKind::Forward,
        [
            Port {
                role: Role::Logits,
                ty: TensorType::new(vec![r.clone(), 4u64.into()], DType::F32),
            },
            Port {
                role: Role::Tokens,
                ty: TensorType::new(vec![r.clone(), 4u64.into()], DType::U32),
            },
            Port {
                role: Role::Positions,
                ty: TensorType::new(vec![r.clone(), 4u64.into()], DType::U32),
            },
        ],
    );
    let score = vals.scale(1.0);
    let v3 = score.reshape(vec![r.clone(), 4u64.into(), 1u64.into()]);
    let i3 = ids
        .cast(DType::F32)
        .reshape(vec![r.clone(), 4u64.into(), 1u64.into()]);
    let both = v3.concat(&i3).permute(&[0, 2, 1]);
    let s_val = both
        .slice(1, 0u64, 1u64)
        .reshape(vec![r.clone(), 4u64.into()]);
    let s_idx = both.slice(1, 1u64, 1u64).reshape(vec![r, 4u64.into()]);
    let out_ids = s_idx.take(&pick).cast(DType::U32);
    let out_vals = s_val.take(&pick);
    let g = m.finish([(Role::Tokens, &out_ids), (Role::Logits, &out_vals)]);

    let pins = Pins::default().activations(BF16_FORM);
    let tree = Tree::new(&g, 0, &[(Rows, 1)], &pins, Device::default().kept).unwrap();
    let bf16_slices = (0..tree.len())
        .filter(|&i| {
            let n = tree.node(T(i as u32));
            matches!(n.term, Term::Op(Op::View(View::Slice { .. }))) && n.form.name() == "bf16"
        })
        .count();
    assert_eq!(bf16_slices, 1, "value slice stays bf16");

    let want_ids = vec![257u32, 777, 131_073, 248_319];
    let in_vals = Tensor::f32(vec![1, 4], vec![1.0, 2.0, 3.0, 4.0]);
    let in_ids = Tensor::u32(vec![1, 4], want_ids.clone());
    let in_pick = Tensor::u32(vec![1, 4], vec![0, 1, 2, 3]);
    for settings in runs() {
        let dev = Device::guess(&settings).pinned(pins.clone());
        let plan = lower(&g, 0, &[(Rows, 1)], &dev).unwrap();
        let mut runner = open(plan, &settings).unwrap();
        let got = runner
            .run(&[in_vals.view(), in_ids.view(), in_pick.view()])
            .unwrap();
        assert_eq!(
            got[0].indices().unwrap(),
            want_ids.iter().map(|&v| v as usize).collect::<Vec<_>>(),
        );
    }
}
