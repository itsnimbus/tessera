//! Per-way zone fitness checks for mixed CPU/GPU rules.

use tessera_graph::DimName::{Rows, Seqs};
use tessera_graph::{
    DType, Dim, Entry, EntryKind, Graph, Node, NodeId, Op, Output, Placement, Port, Role, Row,
    Shape, Stage, TensorType, Weight,
};
use tessera_lower::form::named;
use tessera_lower::kernels::{Map, MapStage};
use tessera_lower::rule::ProposeFn;
use tessera_lower::{
    ByBackend, Cluster, Device, Draft, Error, Kernel, Launch, Limits, Link, Load, Needs, Pins,
    Platform, Rejection, Rule, Source, Step, T, Term, Tree, Uncovered, Unsupported, Wants, Zone,
    ZoneKind, lower,
};
use tessera_sim::Tag;

#[derive(Clone, Copy, Debug)]
struct FixedGpu {
    heavy: bool,
}

impl Kernel for FixedGpu {
    fn name(&self) -> &'static str {
        if self.heavy {
            "heavy_gpu_only"
        } else {
            "fixed_gpu_only"
        }
    }

    fn source(&self) -> Source {
        Source::Fixed {
            text: ByBackend::default(),
            entry: self.name(),
        }
    }

    fn launches(&self, _: &Step) -> Vec<Launch> {
        Vec::new()
    }

    fn needs(&self) -> Needs {
        Needs::text()
    }

    fn guess(&self) -> f64 {
        if self.heavy { 0.0 } else { 1e-9 }
    }

    fn load(&self, len: usize) -> Option<Load> {
        self.heavy.then(|| Load {
            threads: len,
            group: 256,
            trips: 1.0,
            reads: vec![512e6],
            written: (len * 4) as f64,
            ..Load::default()
        })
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
        Draft::new(FixedGpu { heavy: false }, [x], len).choice(1),
    ])
}

fn propose_heavy(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    if !matches!(node.term, Term::Stage(Stage::Softmax)) {
        return None;
    }
    let len = tree.elements(at);
    let x = node.args[0];
    Some(vec![Draft::new(FixedGpu { heavy: true }, [x], len)])
}

fn stage_chain(dims: Vec<Dim>, stages: &[Stage]) -> Graph {
    let mut g = Graph::new(dims);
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

fn gb10_platform() -> Platform {
    Platform {
        backend: "cuda".into(),
        name: "NVIDIA GB10".into(),
        ..Platform::assumed(Limits::assumed())
    }
}

#[test]
fn cpu_keeps_made() {
    let g = stage_chain(vec![Dim::bounded(Rows, 8)], &[Stage::Softmax]);
    let rule = Rule::made("mixed_ways", "way_zone_test", propose_mixed as ProposeFn);
    let cpu = Device::default().zoned(Cluster::cpu("cpu")).adding(rule);
    let plan = lower(&g, 0, &[(Rows, 4)], &cpu).unwrap();
    assert_eq!(plan.steps.len(), 1);
    assert_eq!(plan.steps[0].kernel.name(), "map");
    let favored = lower(&g, 0, &[(Rows, 4)], &cpu.favoring("mixed_ways")).unwrap();
    assert_eq!(favored.steps[0].kernel.name(), "map");
}

#[test]
fn gpu_zones_match() {
    let g = stage_chain(
        vec![Dim::bounded(Seqs, 30), Dim::bounded(Rows, 240)],
        &[Stage::Softmax],
    );
    let rule = Rule::made("heavy_gpu", "way_zone_test", propose_heavy as ProposeFn);
    let dev = Device::default()
        .on(gb10_platform())
        .zoned(Cluster::mesh(2, ZoneKind::Gpu))
        .adding(rule);
    let len = 240 * 16;
    let heavy = FixedGpu { heavy: true };
    assert_eq!(
        dev.seconds_in(0, &heavy, len, false),
        dev.seconds_in(1, &heavy, len, false),
        "peer GPU zones must use the same cost model as zone 0"
    );
    let plan = lower(&g, 0, &[(Seqs, 30), (Rows, 240)], &dev).unwrap();
    assert!(!plan.zoned());
    assert!(plan.zones.iter().all(|&z| z == 0));
}

#[test]
fn ranked_plans_one_zone() {
    let g = stage_chain(
        vec![Dim::bounded(Seqs, 30), Dim::bounded(Rows, 240)],
        &[Stage::Softmax],
    );
    let rule = Rule::made("heavy_gpu", "way_zone_test", propose_heavy as ProposeFn);
    let ranked_mesh = Device::default()
        .on(gb10_platform())
        .zoned(Cluster::mesh(2, ZoneKind::Gpu))
        .ranked(vec![0, 1])
        .adding(rule);
    let plan = lower(&g, 0, &[(Seqs, 30), (Rows, 240)], &ranked_mesh).unwrap();
    assert!(!plan.zoned());
    assert!(plan.zones.iter().all(|&z| z == 0));

    // Zero-latency host links still stay on zone 0.
    let mut mixed = Cluster::one("gpu");
    let host = mixed.add(Zone {
        name: "host".into(),
        kind: ZoneKind::Cpu,
        parent: None,
    });
    for (from, to) in [(0, host), (host, 0)] {
        mixed.links.push(Link {
            from,
            to,
            latency: 0.0,
            rate: 1e12,
            tag: Tag::Assumed,
        });
    }
    let mix_rule = Rule::made("mixed_ways", "way_zone_test", propose_mixed as ProposeFn);
    let ranked_mixed = Device::default()
        .on(gb10_platform())
        .zoned(mixed)
        .ranked(vec![0, 1])
        .adding(mix_rule);
    let plan = lower(&g, 0, &[(Seqs, 30), (Rows, 240)], &ranked_mixed).unwrap();
    assert!(!plan.zoned());
    assert!(plan.zones.iter().all(|&z| z == 0));
}

#[test]
fn deep_chain_stack() {
    let depth = 1500;
    let g = stage_chain(vec![Dim::bounded(Rows, 8)], &vec![Stage::Softmax; depth]);
    let rule = Rule::made("mixed_ways", "way_zone_test", propose_mixed as ProposeFn);
    let cpu = Device::default().zoned(Cluster::cpu("cpu")).adding(rule);
    let handle = std::thread::Builder::new()
        .stack_size(2 << 20)
        .spawn(move || lower(&g, 0, &[(Rows, 4)], &cpu).unwrap())
        .unwrap();
    let plan = handle.join().expect("deep chain overflowed 2 MiB stack");
    assert_eq!(plan.steps.len(), depth);
}

fn uncovered(stages: &[Stage], device: &Device) -> Box<Uncovered> {
    let g = stage_chain(vec![Dim::bounded(Rows, 8)], stages);
    let Err(Error::Unsupported(what)) = lower(&g, 0, &[(Rows, 4)], device) else {
        panic!("expected uncovered error");
    };
    let Unsupported::Uncovered(u) = what else {
        panic!("expected Uncovered, got {what:?}");
    };
    u
}

#[test]
fn uncovered_skips_covered() {
    let stages = [Stage::Center, Stage::UnitSum, Stage::Softmax];
    let rule = Rule::made("fused_center", "way_zone_test", propose_fused as ProposeFn);
    let cpu = Device::default().zoned(Cluster::cpu("cpu")).adding(rule);
    assert_eq!(uncovered(&stages, &cpu).term, Term::Stage(Stage::Softmax));
}

/// Names the refused node under an absorbed one.
#[test]
fn uncovered_names_refusal() {
    let stages = [Stage::Softmax, Stage::Center, Stage::UnitSum];
    let heavy = Rule::made("heavy_gpu", "way_zone_test", propose_heavy as ProposeFn);
    let fused = Rule::made("fused_center", "way_zone_test", propose_fused as ProposeFn);
    let platform = Platform {
        limits: Limits {
            compiler: false,
            ..Limits::assumed()
        },
        ..gb10_platform()
    };
    let gpu = Device::default()
        .on(platform)
        .zoned(Cluster::one("gpu"))
        .adding(heavy)
        .adding(fused);
    let u = uncovered(&stages, &gpu);
    assert_eq!(u.term, Term::Stage(Stage::Softmax));
    assert_eq!(u.under, Some(Term::Stage(Stage::UnitSum)));
    let refused = Rejection {
        rule: "heavy_gpu",
        reason: "requires kernel compiler".into(),
    };
    assert_eq!(u.refused, [refused]);
}

#[test]
fn turned_weight_rank() {
    let rot = named("trellis_k4_rot").expect("trellis_k4_rot registered");
    let dev = Device::default().pinned(Pins::all(rot));
    let parts = dev.division();
    for dims in [&[][..], &[128][..], &[2, 128, 128][..]] {
        let ty = TensorType {
            dtype: DType::F32,
            shape: Shape(dims.iter().copied().map(Into::into).collect()),
            placement: Placement::Replicated,
        };
        let mut g = Graph::new(Vec::new());
        g.weights.push(Weight {
            path: Vec::new(),
            ty: ty.clone(),
        });
        g.nodes.push(Node {
            op: Op::Weight(0),
            args: Vec::new(),
            ty,
            numerics: None,
        });
        g.entries.push(Entry {
            kind: EntryKind::Step,
            inputs: Vec::new(),
            outputs: vec![Output {
                role: Role::Logits,
                node: NodeId(0),
            }],
        });
        let Err(err) = Tree::upto(&g, 0, Wants::ALL, &[], &[], &dev.pins, dev.kept, &parts, 0)
        else {
            panic!("non-2D rotated weight should fail for {dims:?}");
        };
        assert!(
            matches!(
                err,
                Error::Unsupported(Unsupported::TurnedRank {
                    node: 0,
                    form: "trellis_k4_rot",
                    rank,
                }) if rank == dims.len()
            ),
            "unexpected error for {dims:?}: {err:?}"
        );
    }
}

tessera_lower::knob_table! {
    kernel "trace_k" as TraceTune;
    def_k = 16, knob 1..=64;
    dyn_k, knob 1..=64, dynamic;
    raw_k, knob 1..=64, unset;
    def_k = 20, rows 1..=3;
    def_k = 24, chip "sm_100";
}

fn propose_trace_win(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    if !matches!(node.term, Term::Stage(Stage::Softmax)) {
        return None;
    }
    let target = tessera_lower::module::Target {
        rows: tree.size(Rows).unwrap_or(0),
        chip: &tree.chip,
    };
    let tune = TraceTune::of(&tree.knobs);
    let tune_at = TraceTune::at(&tree.knobs, target);
    assert_eq!(tune.def_k(), tune_at.def_k());
    let _ = tune.dyn_k(|| 12);
    let _ = tune_at.dyn_k(|| 12);
    let _ = tune.raw_k();
    Some(vec![Draft::new(
        Map::plain(vec![MapStage::Scale(1.0)]),
        [node.args[0]],
        tree.elements(at),
    )])
}

fn propose_trace_lose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if matches!(tree.node(at).term, Term::Stage(Stage::Softmax)) {
        let _ = TraceTune::of(&tree.knobs).def_k();
    }
    None
}

#[test]
fn knob_explain_trace() {
    use tessera_lower::{explain, find_knob, knob_faults};

    assert_eq!(find_knob("trace_k", "def_k").unwrap().default, Some(16));
    assert_eq!(find_knob("trace_k", "dyn_k").unwrap().default, None);
    assert!(knob_faults().is_empty());

    let win = Rule::made("trace_win", "way_zone_test", propose_trace_win as ProposeFn);
    let lose = Rule::made(
        "trace_lose",
        "way_zone_test",
        propose_trace_lose as ProposeFn,
    );
    let g = stage_chain(vec![Dim::bounded(Rows, 16)], &[Stage::Softmax]);
    let mut dev = Device::default()
        .zoned(Cluster::cpu("cpu"))
        .adding(win)
        .adding(lose)
        .favoring("trace_win");
    let rep = explain(&g, 0, &[(Rows, 8)], &dev).unwrap();
    let got: Vec<_> = rep
        .knobs
        .iter()
        .map(|r| {
            (
                r.rule,
                r.name.as_str(),
                r.value,
                r.default,
                r.from,
                r.chosen,
            )
        })
        .collect();
    assert_eq!(
        got,
        vec![
            ("trace_lose", "def_k", Some(16), Some(16), "default", false),
            ("trace_win", "def_k", Some(16), Some(16), "default", true),
            ("trace_win", "dyn_k", Some(12), None, "dynamic", true),
            ("trace_win", "raw_k", None, None, "unset", true),
        ]
    );

    dev.knobs.parse("trace_k:def_k=32,rows=4..12").unwrap();
    dev.knobs.parse("trace_k:dyn_k=24").unwrap();
    let hit = explain(&g, 0, &[(Rows, 8)], &dev).unwrap();
    assert!(hit.knobs.iter().any(|r| r.rule == "trace_win"
        && r.name == "def_k"
        && r.value == Some(32)
        && r.from == "recipe"));
    assert!(hit.knobs.iter().any(|r| r.rule == "trace_win"
        && r.name == "dyn_k"
        && r.value == Some(24)
        && r.from == "recipe"));
    let miss = explain(&g, 0, &[(Rows, 2)], &dev).unwrap();
    assert!(miss.knobs.iter().any(|r| r.rule == "trace_win"
        && r.name == "def_k"
        && r.value == Some(20)
        && r.from == "entry"));
    let mut plat = Platform::host(Limits::host(32));
    plat.arch = "sm_100".into();
    let chip_dev = dev.clone().on(plat);
    let chip_hit = explain(&g, 0, &[(Rows, 2)], &chip_dev).unwrap();
    assert!(chip_hit.knobs.iter().any(|r| r.rule == "trace_win"
        && r.name == "def_k"
        && r.value == Some(24)
        && r.from == "entry"));
    assert!(lower(&g, 0, &[(Rows, 8)], &dev).is_ok());
}
