//! Parity and lowering tests for scaled Hadamard and permute-join.

use std::slice::from_ref;
use tessera_codegen::Dialect;
use tessera_gpukit::platform::Platform;
use tessera_graph::DimName::{Hidden, Rows};
use tessera_graph::{DType, Dim, Graph, PathSeg, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Device, Pins, Settings, Source, lower};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::{host, runs};
use tessera_testkit::graphs::floats;
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{EntryKind, Model, Role};

fn mk(sh: &[usize], bias: f32, rng: &mut Noise) -> Tensor {
    let n = sh.iter().product();
    Tensor::f32(sh.to_vec(), (0..n).map(|_| bias + rng.draw()).collect())
}

fn hs_graph() -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 16), Dim::fixed(Hidden, 256)]);
    let [x] = m.entry(EntryKind::Forward, [floats([Rows, Hidden])]);
    let ty = TensorType::new([Hidden], DType::F32);
    let su = m.weight(&[PathSeg::Field("su".into())], ty.clone());
    let sv = m.weight(&[PathSeg::Field("sv".into())], ty);
    let out = x.mul(&su).hadamard(128).hadamard(128).mul(&sv);
    m.finish([(Role::Logits, &out)])
}

#[test]
fn hadamard_scale_parity() {
    let (g, mut rng) = (hs_graph(), Noise(17));
    let x = mk(&[3, 256], 0.0, &mut rng);
    let su = mk(&[256], 0.5, &mut rng);
    let sv = mk(&[256], 0.7, &mut rng);
    let want = run(&g, &[su.clone(), sv.clone()], 0, from_ref(&x)).unwrap();
    let mut targets = runs();
    targets.push(Settings {
        host_lanes: 64,
        ..host()
    });
    for s in targets {
        for (act, tol) in [(F32_FORM, 1e-4), (BF16_FORM, 6e-2)] {
            let dev = Device::guess(&s).pinned(Pins::all(F32_FORM).activations(act));
            let fused = lower(&g, 0, &[(Rows, 3)], &dev).unwrap();
            let ns: Vec<_> = fused.steps.iter().map(|t| t.kernel.name()).collect();
            assert_eq!(ns, ["scale_hadamard", "hadamard_scale"], "{ns:?}");
            let unfused = lower(&g, 0, &[(Rows, 3)], &dev.favoring("hadamard")).unwrap();
            assert_eq!(unfused.steps.len(), 4);
            let exec = |p| {
                let mut r = open(p, &s).unwrap();
                r.load(0, su.view()).unwrap();
                r.load(1, sv.view()).unwrap();
                r.run(&[x.view()]).unwrap()
            };
            let (got, base) = (exec(fused), exec(unfused));
            let gv = got[0].floats().unwrap();
            assert!(max_abs_diff(gv, want[0].floats().unwrap()) < tol);
            assert_eq!(max_abs_diff(gv, base[0].floats().unwrap()), 0.0);
        }
    }
}

#[test]
fn hadamard_scale_rocm_64() {
    let (g, rocm) = (hs_graph(), Platform::preset("rocm", "gfx942").unwrap());
    for act in [F32_FORM, BF16_FORM] {
        let pins = Pins::all(F32_FORM).activations(act);
        let dev = Device::default().on(rocm.clone()).pinned(pins);
        let plan = lower(&g, 0, &[(Rows, 3)], &dev).unwrap();
        let ns: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        assert_eq!(ns, ["scale_hadamard", "hadamard_scale"], "{ns:?}");
        for step in &plan.steps {
            assert_eq!(step.kernel.needs().lanes, 64);
            let Source::Made(body) = step.kernel.source() else {
                panic!("expected generated source");
            };
            let src = body.text().render(Dialect::Cuda);
            assert!(src.contains("gid / 64") && src.contains("32u"));
            assert!(!src.contains("gid / 32"));
        }
    }
}

#[test]
fn permute_concat_join() {
    let (mut rng, dev) = (Noise(99), Device::guess(&host()));
    let cases: &[(u64, u64, &[u32], &[usize])] =
        &[(2, 16, &[1, 0], &[2, 16]), (3, 8, &[0, 2, 1], &[3, 3, 8])];
    for &(r, h, ord, sh) in cases {
        let m = Model::new(vec![Dim::fixed(Rows, r), Dim::fixed(Hidden, h)]);
        let ty = match ord.len() {
            3 => floats([Rows, Rows, Hidden]),
            _ => floats([Rows, Hidden]),
        };
        let [a, b] = m.entry(EntryKind::Forward, [ty.clone(), ty]);
        let cat = a.permute(ord).concat(&b.permute(ord)).permute(ord);
        let g = m.finish([(Role::Logits, &cat)]);
        let (ta, tb) = (mk(sh, 0.0, &mut rng), mk(sh, 0.0, &mut rng));
        let want = run(&g, &[], 0, &[ta.clone(), tb.clone()]).unwrap();
        let plan = lower(&g, 0, &[], &dev).unwrap();
        let s0 = &plan.steps[0];
        assert_eq!(
            (plan.steps.len(), s0.rule, s0.kernel.name()),
            (1, "permute_join", "join")
        );
        let unfused = lower(&g, 0, &[], &dev.clone().favoring("view")).unwrap();
        assert_eq!(unfused.steps.len(), 4);
        let mut runner = open(plan, &host()).unwrap();
        let got = runner.run(&[ta.view(), tb.view()]).unwrap();
        let diff = max_abs_diff(got[0].floats().unwrap(), want[0].floats().unwrap());
        assert_eq!(diff, 0.0);
    }
}
