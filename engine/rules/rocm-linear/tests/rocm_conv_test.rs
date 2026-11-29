//! Selection and ROCm GPU parity tests for `rocm_conv1d`.

use tessera_attention as _;
use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::Platform;
use tessera_graph::DimName::{Hidden, Rows, Seqs};
use tessera_graph::{Act, DType, Dim, DimExpr, Graph, Role};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::{Device, Limits, PEEK, Settings, Source, lower};
use tessera_rocm_linear::rocm_conv_source;
use tessera_run::open;
use tessera_run::testing::runs;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::{EntryKind, Model, Port, TensorType};

fn conv_graph(seqs: u64, width: u64, dilation: u32, mode: &str) -> Graph {
    let m = Model::new(vec![
        Dim::fixed(Seqs, seqs),
        Dim::fixed(Hidden, width),
        Dim::bounded(Rows, 2048),
    ]);
    let port = |role, ty| Port { role, ty };
    let x_ty = TensorType::new([Rows, Hidden], DType::F32);
    let w_ty = TensorType::new(vec![DimExpr::from(Hidden), DimExpr::Const(4)], DType::F32);
    let id_ty = TensorType::new([Rows], DType::U32);
    let state = m.kept(TensorType::new(
        vec![
            DimExpr::from(Seqs),
            DimExpr::Const(3 * u64::from(dilation)),
            DimExpr::from(Hidden),
        ],
        DType::F32,
    ));
    if mode == "sconv_res" {
        let [x, w, slots, pos, res] = m.entry(
            EntryKind::Step,
            [
                port(Role::Tokens, x_ty.clone()),
                port(Role::Tokens, w_ty),
                port(Role::Slots, id_ty.clone()),
                port(Role::Positions, id_ty),
                port(Role::Tokens, x_ty),
            ],
        );
        let conv = x.conv_rows_dynamic(&w, dilation, &state, [&slots, &pos]);
        let out = res.add(&x.add(&conv).scale(0.5));
        return m.finish([(Role::Logits, &out)]);
    }
    let [x, w, slots, pos] = m.entry(
        EntryKind::Step,
        [
            port(Role::Tokens, x_ty),
            port(Role::Tokens, w_ty),
            port(Role::Slots, id_ty.clone()),
            port(Role::Positions, id_ty),
        ],
    );
    let conv = x.conv_rows_dynamic(&w, dilation, &state, [&slots, &pos]);
    let out = match mode {
        "silu" => conv.act(Act::Silu),
        "sconv" => x.add(&conv).scale(0.5),
        _ => conv,
    };
    m.finish([(Role::Logits, &out)])
}

fn rand_f32(shape: Vec<usize>, rng: &mut Noise) -> Tensor {
    let n: usize = shape.iter().product();
    Tensor::f32(shape, (0..n).map(|_| rng.draw() * 0.4).collect())
}

#[test]
fn rocm_conv_entries() {
    let src = rocm_conv_source();
    for entry in ["rocm_conv_t4_d1", "rocm_conv_t4_d3"] {
        assert!(src.contains(entry), "missing {entry}");
    }
}

#[test]
fn rocm_conv_selection() {
    let limits = Limits {
        group_bytes: 64 * 1024,
        ..Limits::assumed()
    };
    let dev = Device::guess(&Settings::default()).on(Platform {
        backend: "rocm".into(),
        arch: "gfx1151".into(),
        units: 40,
        bandwidth: 256e9,
        ..Platform::assumed(limits)
    });
    let cases = [
        (1u32, 1u64, 8192u64, "silu", "rocm_conv_t4_d1"),
        (1, 8, 8192, "silu", "rocm_conv_t4_d1"),
        (1, 2048, 8192, "silu", "rocm_conv_t4_d1"),
        (3, 1, 10240, "plain", "rocm_conv_t4_d3"),
        (3, 2048, 10240, "plain", "rocm_conv_t4_d3"),
        (1, 8, 256, "sconv", "rocm_conv_t4_d1"),
        (1, 8, 256, "sconv_res", "rocm_conv_t4_d1"),
    ];
    for (dil, rows, width, mode, want) in cases {
        let g = conv_graph(8, width, dil, mode);
        let plan = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
        let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        assert_eq!(
            plan.steps.len(),
            1,
            "d={dil} rows={rows} mode={mode}: {names:?}"
        );
        assert_eq!(plan.steps[0].kernel.name(), "rocm_conv_rows");
        let Source::Fixed { entry, .. } = plan.steps[0].kernel.source() else {
            panic!("expected fixed source");
        };
        assert_eq!(entry, want);
        let peek_plan = lower(&g, 0, &[(Rows, rows), (PEEK, 1)], &dev).unwrap();
        assert!(peek_plan.steps[0].kernel.commit().is_some());
    }
}

#[test]
fn rocm_conv_parity() {
    if picked() != Some(Backend::Rocm) {
        return;
    }
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Rocm)) else {
        return;
    };
    let dev = Device::guess(&settings);
    let mut rng = Noise(0xC047_1D35);
    let (seqs, width) = (2usize, 64usize);

    for (dil, rows, mode) in [
        (1u32, 8usize, "silu"),
        (1, 64, "silu"),
        (3, 8, "plain"),
        (3, 64, "plain"),
        (1, 8, "sconv_res"),
    ] {
        let g = conv_graph(seqs as u64, width as u64, dil, mode);
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        assert_eq!(plan.steps[0].kernel.name(), "rocm_conv_rows");
        let mut store = Store::default();
        let mut runner = open(plan, &settings).unwrap();
        let w = rand_f32(vec![width, 4], &mut rng);
        for step in 0..3u32 {
            let mut slots = Vec::with_capacity(rows);
            let mut pos = Vec::with_capacity(rows);
            for r in 0..rows {
                slots.push((r % seqs) as u32);
                let p = if step == 0 && r < seqs {
                    0
                } else {
                    step * (rows / seqs).max(1) as u32 + (r / seqs) as u32
                };
                pos.push(p);
            }
            let mut inputs = vec![
                rand_f32(vec![rows, width], &mut rng),
                w.clone(),
                Tensor::u32(vec![rows], slots),
                Tensor::u32(vec![rows], pos),
            ];
            if mode == "sconv_res" {
                inputs.push(rand_f32(vec![rows, width], &mut rng));
            }
            let want = run_kept(&g, &[], &mut store, 0, &inputs).unwrap();
            let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
            let got = runner.run(&views).unwrap().remove(0);
            let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
            let diff = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
            assert!(
                cos >= 0.99999 && diff < 2e-4,
                "d={dil} rows={rows} mode={mode} step={step}: cos={cos:.6} diff={diff:.3e}"
            );
        }
    }
}
