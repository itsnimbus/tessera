//! Plain-MoE, preset, and release-config lowering tests.

use tessera_graph::DimName::{Context, Rows, Seqs};
use tessera_interp::{Tensor, run};
use tessera_lower::{Compute, Device, Limits, Platform, lower};
use tessera_models::kimi_k31::{Config, Mixing, Moe, RotatedMoe, program, stepper};
use tessera_rules as _;
use tessera_run_device::testing::host;
use tessera_testkit::{Noise, weights_with};

#[test]
fn release_and_plain_moe() {
    let small = Config::kimi_k31_small();
    assert!(small.nope + small.rope > small.stack.head_dim);
    assert!(tessera_models::preset::named("kimi_k31").is_ok());
    let g = program::<Moe>(&small);
    let ws = weights_with(&g, &mut Noise(0x4B31), |_| (0.0, 0.08));
    let u = |v| Tensor::u32(vec![1, 4], v);
    let out = run(&g, &ws, 0, &[u(vec![3, 17, 5, 42]), u(vec![0, 1, 2, 3])]).unwrap();
    assert!(out[0].floats().unwrap().iter().all(|v| v.is_finite()));
    let c = Config::kimi_k31(1, 4096);
    assert_eq!((c.layers.len(), c.layers[92]), (93, Mixing::Mla));
    assert_eq!(c.layers.iter().filter(|&&k| k == Mixing::Kda).count(), 69);
    let mut cuda = Platform::host(Limits::assumed());
    (cuda.limits.group_bytes, cuda.limits.dynamic_group_bytes) = (48 * 1024, 99 * 1024);
    (cuda.backend, cuda.arch) = ("cuda".into(), "sm_120".into());
    let (w, d) = (
        [(Seqs, 1), (Context, 8)],
        [(Seqs, 1), (Rows, 1), (Context, 8)],
    );
    let sm120 = Device::default().on(cuda).with_compute(Compute::Bf16);
    for dev in [Device::guess(&host()), sm120] {
        for g in [program::<Moe>(&c), program::<RotatedMoe>(&c)] {
            lower(&g, 0, &w, &dev).unwrap();
        }
        for g in [stepper::<Moe>(&c), stepper::<RotatedMoe>(&c)] {
            lower(&g, 0, &d, &dev).unwrap();
        }
    }
}
