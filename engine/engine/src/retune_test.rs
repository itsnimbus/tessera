use crate::retune::Loaded;
use crate::testing::{host_settings, open_engine};
use tessera_graph::DimName::{Context, Rows, Segments, Seqs};
use tessera_lower::{Compute, Device, Recipe, Settings, kept, lower};
use tessera_models::decoder::{Config, Swiglu, stepper};
use tessera_testkit::{Noise, weights};
use tessera_trace::Norm;

#[test]
fn loaded_rejects_shifted() {
    let graph = stepper::<Norm, Swiglu>(&Config::toy(1, 16));
    let device = Device::guess(&Settings::default()).with(&Recipe::default());
    let sizes = [(Seqs, 1), (Rows, 1), (Context, 16), (Segments, 1)];
    let plan = lower(&graph, 0, &sizes, &device).unwrap();
    let loaded = Loaded::from_plan(&plan);
    assert!(loaded.covers(&plan));
    assert!(!plan.weights.is_empty());

    let mut shifted = plan.clone();
    shifted.weights[0].slot.offset += 64;
    assert!(!loaded.covers(&shifted));

    let mut sized = plan.clone();
    let cur = sized.weights[0].bytes();
    sized.weights[0].bytes = Some(cur.saturating_sub(1));
    assert!(!loaded.covers(&sized));
}

#[test]
fn retune_resets_lanes() {
    let graph = stepper::<Norm, Swiglu>(&Config::toy(2, 64));
    let w = weights(&graph, &mut Noise(17));
    let base = Recipe {
        kept: &kept::PAGED16,
        ..Recipe::default()
    };
    let next = Recipe {
        compute: Compute::Bf16,
        ..base.clone()
    };
    let mut engine = open_engine(&graph, &w, 64, &base, &host_settings());
    let lanes = engine.lanes.as_mut().unwrap();
    lanes.set(0, &[3, 2, 1, 0]);
    let _ = lanes.take_dirty();
    assert!(lanes.pending().is_empty());
    assert!(engine.retune(&next).unwrap());
    let dirty = engine.lanes.as_ref().unwrap().pending();
    assert_eq!(dirty, vec![(0, &[0, 1, 2, 3][..])]);
}
