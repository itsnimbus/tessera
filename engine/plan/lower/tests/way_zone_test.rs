//! Per-way zone fitness checks for mixed CPU/GPU rules.

use tessera_graph::DimName::Rows;
use tessera_graph::{
    DType, Dim, Entry, EntryKind, Graph, Node, NodeId, Op, Output, Placement, Port, Role, Row,
    Shape, Stage, TensorType,
};
use tessera_lower::kernels::{Map, MapStage};
use tessera_lower::rule::ProposeFn;
use tessera_lower::{
    ByBackend, Cluster, Device, Draft, Error, Kernel, Launch, Needs, Rule, Source, Step, T, Term,
    Tree, Unsupported, lower,
};

#[derive(Clone, Copy, Debug)]
struct FixedGpu;

impl Kernel for FixedGpu {
    fn name(&self) -> &'static str {
        "fixed_gpu_only"
    }

    fn source(&self) -> Source {
        Source::Fixed {
            text: ByBackend::default(),
            entry: "fixed_gpu_only",
        }
    }

    fn launches(&self, _: &Step) -> Vec<Launch> {
        Vec::new()
    }

    fn needs(&self) -> Needs {
        Needs::text()
    }
}

fn propose_mixed(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    if !matches!(node.term, Term::Stage(Stage::Softmax)) {
        return None;
    }
    let len = tree.elements(at);
    let x = node.args[0];
    Some(vec![
        Draft::new(Map::plain(vec![MapStage::Scale(1.0)]), [x], len).choice(0),
        Draft::new(FixedGpu, [x], len).choice(1),
    ])
}

fn stage_chain(stages: &[Stage]) -> Graph {
    let mut g = Graph::new(vec![Dim::bounded(Rows, 8)]);
    let ty = TensorType {
        dtype: DType::F32,
        shape: Shape(vec![Rows.into(), 16u64.into()]),
        placement: Placement::Replicated,
    };
    g.nodes.push(Node {
        op: Op::Input { entry: 0, port: 0 },
        args: vec![],
        ty: ty.clone(),
        numerics: None,
    });
    for (i, stage) in stages.iter().enumerate() {
        g.nodes.push(Node {
            op: Op::Row(Row(vec![stage.clone()])),
            args: vec![NodeId(i as u32)],
            ty: ty.clone(),
            numerics: None,
        });
    }
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs: vec![Port {
            role: Role::Tokens,
            ty,
        }],
        outputs: vec![Output {
            role: Role::Logits,
            node: NodeId(stages.len() as u32),
        }],
    });
    g
}

fn propose_fused(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    if !matches!(node.term, Term::Stage(Stage::UnitSum)) {
        return None;
    }
    let mid = node.args[0];
    if !matches!(tree.node(mid).term, Term::Stage(Stage::Center)) {
        return None;
    }
    let len = tree.elements(at);
    let x = tree.node(mid).args[0];
    Some(vec![Draft::new(
        Map::plain(vec![MapStage::Scale(1.0)]),
        [x],
        len,
    )])
}

#[test]
fn cpu_keeps_made() {
    let g = stage_chain(&[Stage::Softmax]);
    let rule = Rule::made("mixed_ways", "way_zone_test", propose_mixed as ProposeFn);
    let cpu = Device::default().zoned(Cluster::cpu("cpu")).adding(rule);
    let plan = lower(&g, 0, &[(Rows, 4)], &cpu).unwrap();
    assert_eq!(plan.steps.len(), 1);
    assert_eq!(plan.steps[0].kernel.name(), "map");
    let favored = lower(&g, 0, &[(Rows, 4)], &cpu.favoring("mixed_ways")).unwrap();
    assert_eq!(favored.steps[0].kernel.name(), "map");
}

#[test]
fn deep_chain_stack() {
    let depth = 1500;
    let g = stage_chain(&vec![Stage::Softmax; depth]);
    let rule = Rule::made("mixed_ways", "way_zone_test", propose_mixed as ProposeFn);
    let cpu = Device::default().zoned(Cluster::cpu("cpu")).adding(rule);
    let handle = std::thread::Builder::new()
        .stack_size(2 << 20)
        .spawn(move || lower(&g, 0, &[(Rows, 4)], &cpu).unwrap())
        .unwrap();
    let plan = handle.join().expect("deep chain overflowed 2 MiB stack");
    assert_eq!(plan.steps.len(), depth);
}

#[test]
fn uncovered_skips_covered() {
    let g = stage_chain(&[Stage::Center, Stage::UnitSum, Stage::Softmax]);
    let rule = Rule::made("fused_center", "way_zone_test", propose_fused as ProposeFn);
    let cpu = Device::default().zoned(Cluster::cpu("cpu")).adding(rule);
    let Err(Error::Unsupported(what)) = lower(&g, 0, &[(Rows, 4)], &cpu) else {
        panic!("expected uncovered error");
    };
    let Unsupported::Uncovered(u) = what else {
        panic!("expected Uncovered, got {what:?}");
    };
    assert_eq!(u.term, Term::Stage(Stage::Softmax));
}
