//! Lowers each preset at 64 lanes and lists the stops.

use std::collections::BTreeSet;
use tessera_graph::{DimName, Graph, Size};
use tessera_lower::rule::Propose;
use tessera_lower::{
    ByBackend, Device, Draft, Kernel, Launch, Limits, Needs, Platform, Rule, Settings, Source,
    Step, T, Tree, lower,
};
use tessera_models::preset;
use tessera_rules as _;

const PRESETS: &[&str] = &[
    "qwen2",
    "qwen3",
    "smollm2",
    "granite",
    "qwen4_dense",
    "deepseek",
    "glm53",
    "hy4",
    "inkling2",
    "gemma4",
    "qwen35",
    "nanogpt",
    "eg2",
    "tagger",
    "qwen3_vl_vision",
    "qwen3_vl_text",
];

/// Sites that stop at 64 lanes: preset, graph kind, term.
const STOPS: &[&str] = &[
    "deepseek step Op(Matmul)",
    "glm53 forward Op(Matmul)",
    "glm53 forward Stage(Hadamard { block: 128 })",
    "glm53 small Stage(Hadamard { block: 128 })",
    "glm53 step Op(Matmul)",
    "glm53 step Stage(Hadamard { block: 128 })",
    "granite forward Op(Matmul)",
    "granite step Op(Matmul)",
    "hy4 forward Op(Matmul)",
    "hy4 step Op(Matmul)",
    "inkling2 forward Op(Matmul)",
    "inkling2 small Op(Matmul)",
    "inkling2 step Op(Matmul)",
    "qwen2 forward Op(Matmul)",
    "qwen2 step Op(Matmul)",
    "qwen3 forward Op(Matmul)",
    "qwen3 step Op(Matmul)",
    "qwen3_vl_text forward Op(Matmul)",
    "qwen3_vl_vision forward Op(Matmul)",
    "qwen3_vl_vision small Op(Matmul)",
    "qwen4_dense forward Op(Matmul)",
    "qwen4_dense step Op(Matmul)",
    "smollm2 forward Op(Matmul)",
    "smollm2 step Op(Matmul)",
];

#[derive(Debug)]
struct Stub(&'static str);

impl Kernel for Stub {
    fn name(&self) -> &'static str {
        self.0
    }
    fn source(&self) -> Source {
        Source::Fixed {
            text: ByBackend::default(),
            entry: self.0,
        }
    }
    fn launches(&self, _: &Step) -> Vec<Launch> {
        Vec::new()
    }
    fn needs(&self) -> Needs {
        Needs::NONE
    }
    fn guess(&self) -> f64 {
        1e3
    }
}

/// Covers any inner node, so lowering goes on.
struct Cover;

impl Propose for Cover {
    fn at(&self, tree: &Tree, at: T) -> Option<Vec<Draft>> {
        let node = tree.node(at);
        if node.args.is_empty() {
            return None;
        }
        let name: &'static str = Box::leak(format!("stop:{:?}", node.term).into());
        let len = tree.elements(at);
        Some(vec![Draft::new(Stub(name), node.args.clone(), len)])
    }
}

fn rocm(lanes: usize) -> Device {
    let mut plat = Platform::assumed(Limits {
        lanes,
        group_bytes: 64 * 1024,
        compiler: true,
        ..Limits::assumed()
    });
    plat.backend = "rocm".into();
    plat.arch = "gfx1151".into();
    plat.name = "Radeon 8060S Graphics".into();
    plat.units = 20;
    plat.bandwidth = 64e9;
    Device::guess(&Settings::default()).on(plat)
}

fn sizes(g: &Graph, rows: u64) -> Vec<(DimName, u64)> {
    let mut out = Vec::new();
    for d in &g.dims {
        let Size::Bounded(max) = d.size else {
            continue;
        };
        let size = match d.name {
            DimName::Seqs | DimName::Segments => 1,
            DimName::Rows => rows.min(max),
            DimName::Context => max.min(256),
            _ => max,
        };
        out.push((d.name, size));
    }
    out
}

#[test]
fn wide_stops() {
    let device = rocm(64).adding(Rule::made("stop_cover", "lanes64_test", Cover));
    let narrow = rocm(32);
    let mut stops = BTreeSet::new();
    for name in PRESETS {
        let p = preset::named(name).unwrap();
        let mut graphs = Vec::new();
        if let Some(f) = p.small {
            graphs.push(("small", f(), [1, 64]));
        }
        if let Some(f) = p.step {
            graphs.push(("step", f(512), [1, 256]));
        }
        if let Some(f) = p.forward {
            graphs.push(("forward", f(512), [64, 256]));
        }
        for (kind, g, rows) in graphs {
            for r in rows {
                let at = sizes(&g, r);
                if lower(&g, 0, &at, &narrow).is_err() {
                    continue;
                }
                let plan = lower(&g, 0, &at, &device).unwrap();
                for step in &plan.steps {
                    if let Some(term) = step.kernel.name().strip_prefix("stop:") {
                        stops.insert(format!("{name} {kind} {term}"));
                    }
                }
            }
        }
    }
    let got: Vec<_> = stops.iter().map(String::as_str).collect();
    assert_eq!(got, STOPS);
}
