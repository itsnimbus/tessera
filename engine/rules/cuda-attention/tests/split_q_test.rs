//! Tests for split nope/rope MLA query view peeling.

use tessera_cuda_attention as _;
use tessera_graph::DimName::{Context, HeadDim, Heads, KvHeads, Rows, Seqs};
use tessera_graph::{
    Attend, DType, Dim, Entry, EntryKind, Graph, Mask, Node, NodeId, Op, Output, Port, Role,
    TensorType,
};
use tessera_lower::Device;
use tessera_lower::form::{BF16_FORM, Pins};

const MLA_WIDTH: usize = 576;

#[test]
fn mla_split_q() {
    use tessera_gpukit::backend::{Backend, picked};
    use tessera_graph::{DimExpr, DimName, Shape, View};
    use tessera_interp::{Store, Tensor, run_kept};
    use tessera_lower::{Arg, Limits, Platform, lower};
    use tessera_run::open;
    use tessera_run_device::testing::runs;
    use tessera_testkit::{Noise, max_abs_diff};

    let split_g = |dt: DType| {
        let mut g = Graph::new(vec![
            Dim::bounded(Seqs, 2),
            Dim::bounded(Rows, 4),
            Dim::bounded(Context, 4096),
            Dim::fixed(Heads, 32),
            Dim::fixed(KvHeads, 1),
            Dim::fixed(HeadDim, MLA_WIDTH as u64),
        ]);
        let sh = |a: DimName, b: DimName, c: u64| {
            TensorType::new(Shape(vec![a.into(), b.into(), DimExpr::Const(c)]), dt)
        };
        let (kv_ty, kept_ty, id_ty) = (
            TensorType::new([Rows, KvHeads, HeadDim], dt),
            TensorType::new([Seqs, Context, KvHeads, HeadDim], dt),
            TensorType::new([Rows], DType::U32),
        );
        let p = |g: &mut Graph, op, args, ty| {
            let id = NodeId(g.nodes.len() as u32);
            g.nodes.push(Node {
                op,
                args,
                ty,
                numerics: None,
            });
            id
        };
        let (n_in, k_in, sl, pos, r_in) = (
            p(
                &mut g,
                Op::Input { entry: 0, port: 0 },
                vec![],
                sh(Heads, Rows, 512),
            ),
            p(
                &mut g,
                Op::Input { entry: 0, port: 1 },
                vec![],
                kv_ty.clone(),
            ),
            p(
                &mut g,
                Op::Input { entry: 0, port: 2 },
                vec![],
                id_ty.clone(),
            ),
            p(
                &mut g,
                Op::Input { entry: 0, port: 3 },
                vec![],
                id_ty.clone(),
            ),
            p(
                &mut g,
                Op::Input { entry: 0, port: 4 },
                vec![],
                sh(Heads, Rows, 64),
            ),
        );
        g.kept.push(kept_ty.clone());
        let k = p(&mut g, Op::Append(0), vec![k_in, sl, pos], kept_ty);
        let n_sw = p(
            &mut g,
            Op::View(View::Permute(vec![1, 0, 2])),
            vec![n_in],
            sh(Rows, Heads, 512),
        );
        let r_sw = p(
            &mut g,
            Op::View(View::Permute(vec![1, 0, 2])),
            vec![r_in],
            sh(Rows, Heads, 64),
        );
        let q = p(
            &mut g,
            Op::View(View::Concat),
            vec![n_sw, r_sw],
            sh(Rows, Heads, MLA_WIDTH as u64),
        );
        let att = p(
            &mut g,
            Op::Attend(Attend {
                mask: Mask::Back(511),
                scale: 0.125,
                picked: false,
                ragged: true,
                sinks: false,
                rel_bias: false,
            }),
            vec![q, k, k, sl, pos],
            sh(Rows, Heads, MLA_WIDTH as u64),
        );
        let out = p(
            &mut g,
            Op::View(View::Slice {
                axis: 2,
                start: 0u64.into(),
                len: 512u64.into(),
            }),
            vec![att],
            sh(Rows, Heads, 512),
        );
        g.entries.push(Entry {
            kind: EntryKind::Step,
            inputs: vec![
                Port {
                    role: Role::Tokens,
                    ty: sh(Heads, Rows, 512),
                },
                Port {
                    role: Role::Tokens,
                    ty: kv_ty,
                },
                Port {
                    role: Role::Slots,
                    ty: id_ty.clone(),
                },
                Port {
                    role: Role::Positions,
                    ty: id_ty,
                },
                Port {
                    role: Role::Tokens,
                    ty: sh(Heads, Rows, 64),
                },
            ],
            outputs: vec![Output {
                role: Role::Logits,
                node: out,
            }],
        });
        g
    };
    let mut plat = Platform {
        backend: "cuda".into(),
        arch: "sm_120".into(),
        name: "cuda".into(),
        units: 188,
        bandwidth: 1792e9,
        ..Platform::host(Limits {
            group_bytes: 48 << 10,
            dynamic_group_bytes: 99 << 10,
            ..Limits::assumed()
        })
    };
    plat.limits.compiler = true;
    let dev = Device::default()
        .on(plat)
        .pinned(Pins::default().kept(BF16_FORM));
    let plan = lower(
        &split_g(DType::F32),
        0,
        &[(Rows, 4), (Seqs, 2), (Context, 4096)],
        &dev,
    )
    .unwrap();
    assert!(!plan.steps.iter().any(|s| s.kernel.name() == "join"));
    let mla = plan
        .steps
        .iter()
        .find(|s| s.rule == "fast_mla_attend")
        .unwrap();
    assert_eq!(mla.launches()[0].args.last(), Some(&Arg::count(0)));
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let Some(cfg) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let (g, mut rng) = (split_g(DType::F32), Noise(0x51A7_0001));
    let plan = lower(
        &g,
        0,
        &[(Rows, 4), (Seqs, 1), (Context, 128)],
        &Device::guess(&cfg),
    )
    .unwrap();
    let mut t = |sh: Vec<usize>| {
        let n: usize = sh.iter().product();
        Tensor::f32(sh, (0..n).map(|_| rng.draw() * 0.3).collect())
    };
    let ins = [
        t(vec![32, 4, 512]),
        t(vec![4, 1, 576]),
        Tensor::u32(vec![4], vec![0; 4]),
        Tensor::u32(vec![4], vec![0, 1, 2, 3]),
        t(vec![32, 4, 64]),
    ];
    let vs: Vec<_> = ins.iter().map(Tensor::view).collect();
    let (got, mut store) = (
        open(plan, &cfg).unwrap().run(&vs).unwrap(),
        Store::default(),
    );
    let want = run_kept(&g, &[], &mut store, 0, &ins).unwrap();
    assert!(max_abs_diff(got[0].floats().unwrap(), want[0].floats().unwrap()) < 1e-3);
}
