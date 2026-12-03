use crate::*;
use DimName::*;
use Placement::*;

/// Input `x`, then weights of these shapes.
fn graph(w: &[[DimName; 2]]) -> Graph {
    let mut g = Graph::new(vec![
        Dim::bounded(Rows, 8),
        Dim::fixed(Hidden, 4),
        Dim::fixed(Ffn, 6),
    ]);
    let ty = |shape: [DimName; 2]| TensorType::new(shape, DType::F32);
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs: vec![Port {
            role: Role::Tokens,
            ty: ty([Rows, Hidden]),
        }],
        outputs: vec![],
    });
    g.nodes.push(Node {
        op: Op::Input { entry: 0, port: 0 },
        args: vec![],
        ty: ty([Rows, Hidden]),
        numerics: None,
    });
    for (i, shape) in w.iter().enumerate() {
        g.weights.push(Weight {
            path: vec![PathSeg::Index(i as u32)],
            ty: ty(*shape),
        });
        g.nodes.push(Node {
            op: Op::Weight(i as u32),
            args: vec![],
            ty: ty(*shape),
            numerics: None,
        });
    }
    g
}

/// Appends `op` over `args`, typed by the rules.
fn push(g: &mut Graph, op: Op, args: &[NodeId]) -> NodeId {
    let tys: Vec<&TensorType> = args.iter().map(|a| &g.node(*a).ty).collect();
    let ty = infer(g, &op, &tys).unwrap();
    let numerics = op.reduces().then(Numerics::default);
    g.nodes.push(Node {
        op,
        args: args.to_vec(),
        ty,
        numerics,
    });
    NodeId(g.nodes.len() as u32 - 1)
}

fn finish(g: &mut Graph, out: NodeId) {
    g.entries[0].outputs.push(Output {
        role: Role::Logits,
        node: out,
    });
    verify(g).unwrap();
}

/// `x + act(x w1) w2`, with `mid` between the matmuls.
fn mlp(mid: Stage) -> Graph {
    let mut g = graph(&[[Ffn, Hidden], [Hidden, Ffn]]);
    let [x, w1, w2] = [NodeId(0), NodeId(1), NodeId(2)];
    let up = push(&mut g, Op::Matmul, &[x, w1]);
    let inner = push(&mut g, Op::Row(Row(vec![mid])), &[up]);
    let down = push(&mut g, Op::Matmul, &[inner, w2]);
    let out = push(&mut g, Op::Row(Row(vec![Stage::Add])), &[x, down]);
    finish(&mut g, out);
    g
}

fn placements(g: &Graph) -> Vec<Placement> {
    g.weights.iter().map(|w| w.ty.placement).collect()
}

#[test]
fn mlp_splits_and_sums() {
    let g = shard(&mlp(Stage::Act(Act::Silu)), &Parts::even(2))
        .unwrap()
        .graph;
    assert_eq!(placements(&g), [Placement::split(0), Placement::split(1)]);
    let sums = |n: &Node| n.op == Op::Row(Row(vec![Stage::AllReduce]));
    assert_eq!(g.nodes.iter().filter(|n| sums(n)).count(), 1);
    // Partial down, then whole sum and add.
    assert_eq!(g.nodes[5].ty.placement, Partial);
    assert_eq!(g.nodes[6].ty.placement, Replicated);
    let out = g.entries[0].outputs[0].node;
    assert_eq!((out, g.node(out).ty.placement), (NodeId(7), Replicated));
}

#[test]
fn whole_rows_stay_whole() {
    // A norm between them needs whole rows, so nothing splits.
    let g = shard(&mlp(Stage::Rms { eps: 1e-6 }), &Parts::even(2)).unwrap();
    assert_eq!(placements(&g.graph), [Replicated, Replicated]);
    assert_eq!(g.graph.nodes.len(), 7);
    let held: Vec<u32> = g.whole.iter().map(|w| w.weight).collect();
    assert_eq!(held, [0, 1]);
}

#[test]
fn ragged_splits_uneven_parts() {
    // Six columns split raggedly over [3, 1].
    let g = shard(&mlp(Stage::Act(Act::Silu)), &Parts(vec![3, 1])).unwrap();
    assert_eq!(
        placements(&g.graph),
        [Split { axis: 0, groups: 6 }, Split { axis: 1, groups: 6 }]
    );
    assert_eq!(Parts(vec![3, 1]).split_counts(6, 6), Some(vec![4, 2]));
}

#[test]
fn ragged_small_whole() {
    // Six columns cannot fit blocks of four on two ranks.
    let four = |w, _: &[usize], _, count| w == 0 || count % 4 == 0;
    let g = shard_aligned(&mlp(Stage::Act(Act::Silu)), &Parts::even(2), &four).unwrap();
    assert_eq!(placements(&g.graph), [Replicated, Replicated]);
    assert!(g.whole[0].why.contains("cuts its form"), "{:?}", g.whole);
}

#[test]
fn cut_runs_split_ragged() {
    // Blocks of two split six columns into [2, 4].
    let even = |w, _: &[usize], _, count| w == 0 || count % 2 == 0;
    let g = shard_aligned(&mlp(Stage::Act(Act::Silu)), &Parts::even(2), &even).unwrap();
    assert_eq!(
        placements(&g.graph),
        [Split { axis: 0, groups: 3 }, Split { axis: 1, groups: 3 }]
    );
    assert_eq!(Parts::even(2).split_counts(6, 3), Some(vec![2, 4]));
}

#[test]
fn gather_leaves_region() {
    let mut g = graph(&[[Ffn, Hidden]]);
    let out = push(&mut g, Op::Matmul, &[NodeId(0), NodeId(1)]);
    g.regions.push(Region {
        kind: Composite::Model,
        start: out,
        end: NodeId(out.0 + 1),
        inputs: vec![NodeId(0), NodeId(1)],
        outputs: vec![out],
    });
    finish(&mut g, out);
    let g = shard(&g, &Parts::even(2)).unwrap().graph;
    assert_eq!(placements(&g), [Placement::split(0)]);
    let gather = NodeId(out.0 + 1);
    assert_eq!(g.node(gather).op, Op::Row(Row(vec![Stage::AllGather])));
    assert_eq!(g.entries[0].outputs[0].node, gather);
    assert_eq!(
        (g.regions[0].end, &g.regions[0].outputs),
        (gather, &vec![out])
    );
}

#[test]
fn gathered_residual_splits() {
    let mut g = graph(&[[Ffn, Hidden], [Hidden, Ffn]]);
    g.dims.push(Dim::bounded(Picks, 4));
    let ids_ty = TensorType::new([Picks], DType::U32);
    g.entries[0].inputs.push(Port {
        role: Role::Picks,
        ty: ids_ty,
    });
    let ids = push(&mut g, Op::Input { entry: 0, port: 1 }, &[]);
    let [x, w1, w2] = [NodeId(0), NodeId(1), NodeId(2)];
    let up = push(&mut g, Op::Matmul, &[x, w1]);
    let inner = push(&mut g, Op::Row(Row(vec![Stage::Act(Act::Silu)])), &[up]);
    let down = push(&mut g, Op::Matmul, &[inner, w2]);
    let x_pick = push(&mut g, Op::Select(Select::Gather), &[x, ids]);
    let d_pick = push(&mut g, Op::Select(Select::Gather), &[down, ids]);
    let out = push(&mut g, Op::Row(Row(vec![Stage::Add])), &[x_pick, d_pick]);
    finish(&mut g, out);
    let sharded = shard(&g, &Parts::even(2)).unwrap();
    assert!(sharded.whole.is_empty(), "{:?}", sharded.whole);
    assert_eq!(
        placements(&sharded.graph),
        [Placement::split(0), Placement::split(1)]
    );
    let sums = |n: &Node| n.op == Op::Row(Row(vec![Stage::AllReduce]));
    assert_eq!(sharded.graph.nodes.iter().filter(|n| sums(n)).count(), 1);
}

/// Two `mlp` layers with a norm between them.
fn two_layers() -> Graph {
    let mut g = graph(&[[Ffn, Hidden], [Hidden, Ffn], [Ffn, Hidden], [Hidden, Ffn]]);
    let mut x = NodeId(0);
    for layer in 0..2 {
        let [w1, w2] = [1, 2].map(|w| NodeId(layer * 2 + w));
        let normed = push(&mut g, Op::Row(Row(vec![Stage::Rms { eps: 1e-6 }])), &[x]);
        let up = push(&mut g, Op::Matmul, &[normed, w1]);
        let inner = push(&mut g, Op::Row(Row(vec![Stage::Act(Act::Silu)])), &[up]);
        let down = push(&mut g, Op::Matmul, &[inner, w2]);
        x = push(&mut g, Op::Row(Row(vec![Stage::Add])), &[x, down]);
    }
    finish(&mut g, x);
    g
}

#[test]
fn owned_rows_gather_late() {
    let sharded = shard(&two_layers(), &Parts::even(2)).unwrap().graph;
    let g = own_rows(&sharded).unwrap();
    let count = |s: Stage| {
        let op = Op::Row(Row(vec![s]));
        g.nodes.iter().filter(|n| n.op == op).count()
    };
    assert_eq!(count(Stage::AllReduce), 0);
    assert_eq!(count(Stage::ReduceScatter), 2);
    // One before the second split matmul, one for the output.
    assert_eq!(count(Stage::GatherRows), 2);
    // The second layer's norm and add run on owned rows.
    let owned = g
        .nodes
        .iter()
        .filter(|n| matches!(n.ty.placement, Owned { .. }));
    assert_eq!(owned.count(), 5);
    let out = g.entries[0].outputs[0].node;
    assert_eq!(g.node(out).ty.placement, Replicated);
}

#[test]
fn owned_rows_mean() {
    let mut g = two_layers();
    let out = g.entries[0].outputs[0].node;
    let reshaped = push(
        &mut g,
        Op::View(View::Reshape(Shape(vec![
            Rows.into(),
            2u64.into(),
            2u64.into(),
        ]))),
        &[out],
    );
    let mean = push(&mut g, Op::Mean(1), &[reshaped]);
    g.entries[0].outputs[0].node = mean;
    let sharded = shard(&g, &Parts::even(2)).unwrap().graph;
    let owned = own_rows(&sharded).unwrap();
    let mean_node = owned
        .nodes
        .iter()
        .find(|n| n.op == Op::Mean(1))
        .expect("mean node");
    assert_eq!(mean_node.ty.placement, Owned { axis: 0 });
}

#[test]
fn owned_rows_mix() {
    let mut g = two_layers();
    let out = g.entries[0].outputs[0].node;
    let reshaped = push(
        &mut g,
        Op::View(View::Reshape(Shape(vec![
            Rows.into(),
            2u64.into(),
            2u64.into(),
        ]))),
        &[out],
    );
    let w = push(
        &mut g,
        Op::View(View::Slice {
            axis: 1,
            start: 0u64.into(),
            len: 2u64.into(),
        }),
        &[out],
    );
    let mixed = push(&mut g, Op::Mix(1), &[reshaped, w]);
    g.entries[0].outputs[0].node = mixed;
    let sharded = shard(&g, &Parts::even(2)).unwrap().graph;
    let owned = own_rows(&sharded).unwrap();
    let mix_node = owned
        .nodes
        .iter()
        .find(|n| n.op == Op::Mix(1))
        .expect("mix node");
    assert_eq!(mix_node.ty.placement, Owned { axis: 0 });
}

fn row(g: &mut Graph, stages: Vec<Stage>, args: &[NodeId]) -> NodeId {
    push(g, Op::Row(Row(stages)), args)
}

#[test]
fn post_norm_splits() {
    let mut g = graph(&[[Ffn, Hidden], [Hidden, Ffn]]);
    g.weights.push(Weight {
        path: vec![PathSeg::Index(2)],
        ty: TensorType::new([Hidden], DType::F32),
    });
    let nw = push(&mut g, Op::Weight(2), &[]);
    let [x, w1, w2] = [NodeId(0), NodeId(1), NodeId(2)];
    let up = push(&mut g, Op::Matmul, &[x, w1]);
    let inner = row(&mut g, vec![Stage::Act(Act::Relu)], &[up]);
    let down = push(&mut g, Op::Matmul, &[inner, w2]);
    let turn = row(&mut g, vec![Stage::Hadamard { block: 4 }], &[down]);
    let norm = row(&mut g, vec![Stage::RmsNorm { eps: 1e-12 }], &[turn, nw]);
    let out = row(&mut g, vec![Stage::Add], &[x, norm]);
    finish(&mut g, out);
    let s = shard(&g, &Parts::even(2)).unwrap();
    assert!(s.whole.is_empty(), "{:?}", s.whole);
    assert_eq!(
        placements(&s.graph),
        [Placement::split(0), Placement::split(1), Replicated]
    );
    let at = |st: Stage| {
        let op = Op::Row(Row(vec![st]));
        s.graph.nodes.iter().position(|n| n.op == op).unwrap()
    };
    assert!(at(Stage::AllReduce) < at(Stage::Hadamard { block: 4 }));
}

/// Routed MoE with post-down rotation and expert RMS norm.
fn routed_norm() -> Graph {
    let mut g = graph(&[]);
    g.dims.extend([Dim::fixed(Experts, 4), Dim::fixed(TopK, 2)]);
    let mut w = |shape: Vec<DimExpr>| {
        let id = g.weights.len() as u32;
        g.weights.push(Weight {
            path: vec![PathSeg::Index(id)],
            ty: TensorType::new(Shape(shape), DType::F32),
        });
        push(&mut g, Op::Weight(id), &[])
    };
    let router = w(vec![Experts.into(), Hidden.into()]);
    let up = w(vec![Experts.into(), Ffn.into(), Hidden.into()]);
    let dn = w(vec![Experts.into(), Hidden.into(), Ffn.into()]);
    let sc = w(vec![Experts.into(), Hidden.into()]);
    let x = NodeId(0);
    let logits = push(&mut g, Op::Matmul, &[x, router]);
    let ids = push(
        &mut g,
        Op::Select(Select::TopK { k: TopK.into() }),
        &[logits],
    );
    let gates = push(&mut g, Op::Select(Select::Take), &[logits, ids]);
    let [wu, wd, ws] = [up, dn, sc].map(|n| push(&mut g, Op::Select(Select::Gather), &[n, ids]));
    let xk = push(
        &mut g,
        Op::View(View::Reshape(Shape(vec![
            Rows.into(),
            1u64.into(),
            Hidden.into(),
        ]))),
        &[x],
    );
    let mut h = push(
        &mut g,
        Op::View(View::Expand {
            axis: 1,
            to: TopK.into(),
        }),
        &[xk],
    );
    h = push(&mut g, Op::Matmul, &[h, wu]);
    h = row(&mut g, vec![Stage::Act(Act::Relu)], &[h]);
    h = push(&mut g, Op::Matmul, &[h, wd]);
    h = row(
        &mut g,
        vec![Stage::Hadamard { block: 4 }, Stage::Rms { eps: 1e-12 }],
        &[h],
    );
    h = row(&mut g, vec![Stage::Mul], &[h, ws]);
    let mixed = push(&mut g, Op::Mix(1), &[h, gates]);
    let out = row(&mut g, vec![Stage::Add], &[x, mixed]);
    finish(&mut g, out);
    g
}

#[test]
fn routed_norm_shards() {
    let g = routed_norm();
    let ep = [
        Replicated,
        Placement::split(0),
        Placement::split(0),
        Placement::split(0),
    ];
    let tp = [
        Replicated,
        Placement::split(1),
        Placement::split(2),
        Replicated,
    ];
    for (ffn, moe, want) in [
        (6, MoeShard::Ep, ep),
        (6, MoeShard::Tp, ep),
        (512, MoeShard::Tp, tp),
    ] {
        let mut h = g.clone();
        *h.dims.iter_mut().find(|d| d.name == Ffn).unwrap() = Dim::fixed(Ffn, ffn);
        let s = shard_mode(&h, &Parts::even(2), &|_, _, _, _| true, moe).unwrap();
        assert!(s.whole.is_empty() && placements(&s.graph) == want);
        let at = |f: fn(&Node) -> bool| s.graph.nodes.iter().position(f).unwrap();
        let sum = at(|n| n.op == Op::Row(Row(vec![Stage::AllReduce])));
        let norm = at(|n| matches!(&n.op, Op::Row(r) if r.0.len() == 2));
        assert_eq!(ffn == 512, sum < norm);
        if ffn == 512 {
            let owned = own_rows(&s.graph).unwrap();
            let rs = Op::Row(Row(vec![Stage::ReduceScatter]));
            assert!(owned.nodes.iter().any(|n| n.op == rs && n.ty.rank() == 3));
            let mix = owned.nodes.iter().find(|n| n.op == Op::Mix(1)).unwrap();
            assert_eq!(mix.ty.placement, Owned { axis: 0 });
        }
    }
}

fn vec_w(g: &mut Graph, d: DimName) -> NodeId {
    let i = g.weights.len() as u32;
    let ty = TensorType::new([d], DType::F32);
    g.weights.push(Weight {
        path: vec![PathSeg::Index(i)],
        ty,
    });
    push(g, Op::Weight(i), &[])
}

#[test]
fn zero_norm_not_summed() {
    let mut g = graph(&[[Hidden, Hidden], [Ffn, Hidden]]);
    let [x, w0, w1] = [NodeId(0), NodeId(1), NodeId(2)];
    let gain = vec_w(&mut g, Ffn);
    let prev = push(&mut g, Op::Matmul, &[x, w0]);
    let mut v = push(&mut g, Op::Matmul, &[prev, w1]);
    for _ in 0..24 {
        let rms = row(&mut g, vec![Stage::Rms { eps: 1e-6 }], &[v]);
        let scaled = row(&mut g, vec![Stage::Mul], &[rms, gain]);
        v = row(&mut g, vec![Stage::Add], &[rms, scaled]);
    }
    finish(&mut g, v);
    let s = shard(&g, &Parts::even(2)).unwrap();
    assert!(s.whole.is_empty(), "{:?}", s.whole);
    assert_eq!(placements(&s.graph), [Replicated; 3]);
}

#[test]
fn non_norm_gain_splits() {
    let mut g = graph(&[[Ffn, Hidden], [Hidden, Ffn]]);
    let [x, up, dn] = [NodeId(0), NodeId(1), NodeId(2)];
    let gain = vec_w(&mut g, Hidden);
    let u = push(&mut g, Op::Matmul, &[x, up]);
    let u = row(&mut g, vec![Stage::Act(Act::Silu)], &[u]);
    let d = push(&mut g, Op::Matmul, &[u, dn]);
    let scaled = row(&mut g, vec![Stage::Mul], &[d, gain]);
    let out = row(&mut g, vec![Stage::Add], &[d, scaled]);
    finish(&mut g, out);
    let s = shard(&g, &Parts::even(2)).unwrap();
    assert!(s.whole.is_empty(), "{:?}", s.whole);
    assert_eq!(
        placements(&s.graph),
        [Placement::split(0), Placement::split(1), Replicated]
    );
}

#[test]
fn rotated_input_scale_splits() {
    let mut g = graph(&[[Hidden, Hidden], [Hidden, Hidden]]);
    let [x, w1, w2] = [NodeId(0), NodeId(1), NodeId(2)];
    let (su, sv) = (vec_w(&mut g, Hidden), vec_w(&mut g, Hidden));
    let up = push(&mut g, Op::Matmul, &[x, w1]);
    let up = row(&mut g, vec![Stage::Hadamard { block: 2 }], &[up]);
    let up = row(&mut g, vec![Stage::Mul], &[up, sv]);
    let up = row(&mut g, vec![Stage::Act(Act::Relu)], &[up]);
    let shape = Shape(vec![Rows.into(), Hidden.into()]);
    let up = push(&mut g, Op::View(View::Reshape(shape)), &[up]);
    let dn = row(&mut g, vec![Stage::Mul], &[up, su]);
    let dn = row(&mut g, vec![Stage::Hadamard { block: 2 }], &[dn]);
    let dn = push(&mut g, Op::Matmul, &[dn, w2]);
    let dn = row(&mut g, vec![Stage::Hadamard { block: 2 }], &[dn]);
    let out = row(&mut g, vec![Stage::Add], &[x, dn]);
    finish(&mut g, out);
    let s = shard(&g, &Parts::even(2)).unwrap();
    let p0 = Placement::split(0);
    assert!(s.whole.is_empty(), "{:?}", s.whole);
    assert_eq!(placements(&s.graph), [p0, Placement::split(1), p0, p0]);
}
