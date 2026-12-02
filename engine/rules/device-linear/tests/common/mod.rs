//! Shared CUDA test helpers for device-linear tests.

use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::{Dim, DimName::Rows, Graph, Node, NodeId, Op, PathSeg, Row, Stage};
use tessera_lower::{Device, Limits, Platform, Settings, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::linear;

/// Returns `(settings, platform)` when CUDA is selected and available.
#[allow(dead_code)]
pub fn cuda_platform() -> Option<(Settings, Platform)> {
    if picked() != Some(Backend::Cuda) {
        return None;
    }
    let settings = runs()
        .into_iter()
        .find(|s| s.gpu() == Some(Backend::Cuda))?;
    let probe = lower(
        &linear(&[Dim::bounded(Rows, 64)], 64, 64),
        0,
        &[(Rows, 1)],
        &Device::guess(&settings),
    )
    .unwrap();
    let plat = open(probe, &settings).unwrap().platform();
    Some((settings, plat))
}

/// Builds a graph with `count` sibling projections sharing one input.
#[allow(dead_code)]
pub fn multi_linear_graph(rows: &[Dim], k: u64, n: u64, count: u32) -> Graph {
    let mut g = linear(rows, k, n);
    let mat0_id = g.entries[0].outputs[0].node;
    let mat0 = g.nodes[mat0_id.0 as usize].clone();
    let x_in = mat0.args[0];
    let w0_ty = g.nodes[mat0.args[1].0 as usize].ty.clone();
    let mut mats = vec![mat0_id];
    for idx in 1..count {
        let mut w_spec = g.weights[0].clone();
        w_spec.path.push(PathSeg::Index(idx));
        g.weights.push(w_spec);
        let w_id = NodeId(g.nodes.len() as u32);
        g.nodes.push(Node {
            op: Op::Weight(idx),
            args: vec![],
            ty: w0_ty.clone(),
            numerics: None,
        });
        let m_id = NodeId(g.nodes.len() as u32);
        g.nodes.push(Node {
            args: vec![x_in, w_id],
            ..mat0.clone()
        });
        mats.push(m_id);
    }
    let out_tmpl = g.entries[0].outputs[0].clone();
    g.entries[0].outputs.clear();
    for m_id in mats {
        let s_id = NodeId(g.nodes.len() as u32);
        g.nodes.push(Node {
            op: Op::Row(Row(vec![Stage::Scale(1.0)])),
            args: vec![m_id],
            ty: mat0.ty.clone(),
            numerics: None,
        });
        let mut out = out_tmpl.clone();
        out.node = s_id;
        g.entries[0].outputs.push(out);
    }
    g
}

/// Builds a CUDA test platform with optional dynamic smem.
#[allow(dead_code)]
pub fn cuda_plat(arch: &str, units: usize, bw: f64, dyn_bytes: usize) -> Platform {
    let mut p = Platform {
        backend: "cuda".into(),
        arch: arch.into(),
        units,
        bandwidth: bw,
        ..Platform::host(Limits {
            group_bytes: 48 * 1024,
            dynamic_group_bytes: dyn_bytes,
            ..Limits::assumed()
        })
    };
    if arch.starts_with("sm_12") {
        p.row.as_mut().unwrap().mxfp8_tile = Some([16, 8, 32]);
    }
    p
}
