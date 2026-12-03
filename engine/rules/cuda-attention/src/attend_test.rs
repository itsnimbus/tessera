use super::*;
use tessera_graph::DimName::{Context, HeadDim, Heads, KvHeads, Rows, Seqs};
use tessera_graph::{
    Attend, Dim, Entry, EntryKind, Graph, Mask, Node, NodeId, Op, Output, Port, Role, TensorType,
};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, INT4_FORM};
use tessera_lower::kept;
use tessera_lower::{Device, Pins, Tree, Wants};

fn ring_graph(heads: u64, kv_heads: u64, width: u64, mla: bool) -> Graph {
    let mut g = Graph::new(vec![
        Dim::bounded(Seqs, 2),
        Dim::bounded(Rows, 4),
        Dim::bounded(Context, 4096),
        Dim::fixed(Heads, heads),
        Dim::fixed(KvHeads, kv_heads),
        Dim::fixed(HeadDim, width),
    ]);
    let q_ty = TensorType::new([Rows, Heads, HeadDim], DType::F32);
    let kv_ty = TensorType::new([Rows, KvHeads, HeadDim], DType::F32);
    let kept_ty = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
    let ids_ty = TensorType::new([Rows], DType::U32);
    let push = |g: &mut Graph, op: Op, args: Vec<NodeId>, ty: TensorType| -> NodeId {
        let id = NodeId(g.nodes.len() as u32);
        g.nodes.push(Node {
            op,
            args,
            ty,
            numerics: None,
        });
        id
    };
    let inp = |port| Op::Input { entry: 0, port };
    let q = push(&mut g, inp(0), vec![], q_ty.clone());
    let k_in = push(&mut g, inp(1), vec![], kv_ty.clone());
    let (v_in, s_i, p_i, mut ports) = if mla {
        (
            k_in,
            2,
            3,
            vec![
                Port {
                    role: Role::Tokens,
                    ty: q_ty.clone(),
                },
                Port {
                    role: Role::Tokens,
                    ty: kv_ty,
                },
            ],
        )
    } else {
        let v = push(&mut g, inp(2), vec![], kv_ty.clone());
        (
            v,
            3,
            4,
            vec![
                Port {
                    role: Role::Tokens,
                    ty: q_ty.clone(),
                },
                Port {
                    role: Role::Tokens,
                    ty: kv_ty.clone(),
                },
                Port {
                    role: Role::Tokens,
                    ty: kv_ty,
                },
            ],
        )
    };
    ports.push(Port {
        role: Role::Slots,
        ty: ids_ty.clone(),
    });
    ports.push(Port {
        role: Role::Positions,
        ty: ids_ty.clone(),
    });
    let slots = push(&mut g, inp(s_i), vec![], ids_ty.clone());
    let pos = push(&mut g, inp(p_i), vec![], ids_ty);
    g.kept.push(kept_ty.clone());
    let k = push(
        &mut g,
        Op::Append(0),
        vec![k_in, slots, pos],
        kept_ty.clone(),
    );
    let v = if mla {
        k
    } else {
        g.kept.push(kept_ty.clone());
        push(&mut g, Op::Append(1), vec![v_in, slots, pos], kept_ty)
    };
    let op = Op::Attend(Attend {
        mask: Mask::Back(511),
        scale: 0.125,
        picked: false,
        ragged: true,
        sinks: false,
        rel_bias: false,
    });
    let out = push(&mut g, op, vec![q, k, v, slots, pos], q_ty);
    g.entries.push(Entry {
        kind: EntryKind::Step,
        inputs: ports,
        outputs: vec![Output {
            role: Role::Logits,
            node: out,
        }],
    });
    g
}

fn ring_tree<'a>(g: &'a Graph, dev: &Device, rows: u64) -> Tree<'a> {
    let mut tree = Tree::upto(
        g,
        0,
        Wants::ALL,
        &[(Rows, rows), (Seqs, 2), (Context, 4096)],
        &[],
        &dev.pins,
        dev.kept,
        &dev.division(),
        0,
    )
    .unwrap();
    tree.knobs = dev.knobs.clone();
    tree.chip.clone_from(&dev.platform.arch);
    tree
}

fn check_ring(g: &Graph, mla: bool, want: &'static str) {
    let mut offers = Vec::new();
    let rows = if mla { 4 } else { 16 };
    for kv_form in [FP8_FORM, BF16_FORM, F32_FORM] {
        let dev = Device::default().pinned(Pins::default().kept(kv_form));
        let tree = ring_tree(g, &dev, rows);
        let (_, layout, ring) = tree.kept_layout(0).unwrap();
        assert_eq!(layout.name(), "ring");
        assert!(ring < 4096);
        let check = if mla { check_mla } else { check_gqa };
        let mut drafts = check(&tree, tree.outputs[0].0).unwrap().unwrap();
        assert_eq!(drafts[0].kernel.name(), want);
        if !mla {
            let reads: Vec<tessera_lower::Slot> =
                (0..6).map(|i| tessera_lower::Slot::floats(i, 16)).collect();
            let step = tessera_lower::Step {
                kernel: drafts[0].kernel.clone(),
                rule: want,
                site: None,
                reads: reads.clone(),
                write: tessera_lower::Slot::floats(6, 16),
                also: Vec::new(),
                covers: Vec::new(),
                zone: 0,
                lane: 0,
                table: None,
                index_table: None,
            };
            let args = step.launches().remove(0).args;
            assert_eq!(
                &args[args.len() - 2..],
                &[Arg::KeptHost(reads[1]), Arg::KeptHost(reads[2])]
            );
        }
        offers.push(drafts.remove(0));
    }
    let gpu = || {
        Device::default().on(tessera_lower::Platform {
            name: "NVIDIA GB10".into(),
            backend: "cuda".into(),
            units: 48,
            bandwidth: 273e9,
            limits: tessera_lower::Limits::assumed(),
            ..Default::default()
        })
    };
    let (a, b) = (&offers[0], &offers[2]);
    let (x, y) = (
        gpu().seconds(&*a.kernel, a.len),
        gpu().seconds(&*b.kernel, b.len),
    );
    let (ab, ba) = (gpu(), gpu());
    assert_ne!(x, y);
    assert_eq!(
        (
            ab.seconds(&*a.kernel, a.len),
            ab.seconds(&*b.kernel, b.len),
            ba.seconds(&*b.kernel, b.len),
            ba.seconds(&*a.kernel, a.len)
        ),
        (x, y, y, x),
    );
}

#[test]
fn ring_layout_shift() {
    assert_eq!(kept_stride(kept::DENSE, 512), Some((512, kept::DENSE)));
    assert_eq!(kept_stride(kept::RING, 512), Some((512, kept::RING)));
    let p16: &dyn Layout = &kept::PAGED16;
    assert_eq!(kept_stride(p16, 512), Some((32, p16)));
    assert_eq!(page_shift(kept::DENSE), 0);
    assert_eq!(page_shift(kept::RING), RING_SHIFT);
    assert_eq!(page_shift(p16), 4);
}

#[test]
fn ring_attend_matches() {
    let mla = ring_graph(32, 1, MLA_WIDTH as u64, true);
    check_ring(&mla, true, "fast_mla_attend");
    let gqa = ring_graph(16, 4, GQA_WIDTH as u64, false);
    check_ring(&gqa, false, "fast_gqa_attend");
}

#[test]
fn gqa_multirow_grid() {
    for (kv_form, heads, kv_heads, rows, want_down) in [
        (BF16_FORM, 32u64, 8u64, 8u64, 2 * 8usize),
        (BF16_FORM, 32, 8, 7, 2 * 8),
        (BF16_FORM, 32, 8, 1, 8),
        (BF16_FORM, 32, 4, 8, 4 * 4),
        (BF16_FORM, 32, 2, 8, 8 * 2),
        (FP8_FORM, 32, 8, 8, 2 * 8),
        (F32_FORM, 32, 8, 8, 8 * 8),
    ] {
        let dev = Device::default().pinned(Pins::default().kept(kv_form));
        let g = ring_graph(heads, kv_heads, GQA_WIDTH as u64, false);
        let tree = ring_tree(&g, &dev, rows);
        let drafts = check_gqa(&tree, tree.outputs[0].0).unwrap().unwrap();
        let reads: Vec<tessera_lower::Slot> =
            (0..6).map(|i| tessera_lower::Slot::floats(i, 16)).collect();
        let step = tessera_lower::Step {
            kernel: drafts[0].kernel.clone(),
            rule: "fast_gqa_attend",
            site: None,
            reads,
            write: tessera_lower::Slot::floats(6, 16),
            also: Vec::new(),
            covers: Vec::new(),
            zone: 0,
            lane: 0,
            table: None,
            index_table: None,
        };
        let Shape::Grid { down, .. } = step.launches()[0].shape else {
            panic!("expected grid launch");
        };
        assert_eq!(
            down,
            want_down,
            "kv={} heads={heads} kv_h={kv_heads} rows={rows}",
            kv_form.name()
        );
    }
}

#[test]
fn mla_attend_knobs() {
    let g = ring_graph(32, 1, MLA_WIDTH as u64, true);
    let mut base_dev = Device::default().pinned(Pins::default().kept(BF16_FORM));
    base_dev.platform.arch = "sm_120".into();
    let mut tuned_dev = base_dev.clone();
    for setting in [
        "split_goal=4,rows=1,chip=sm_120",
        "splits=1,rows=2",
        "splits=1,chip=sm_80",
        "min_blocks=4",
        "reduce_threads=128",
    ] {
        tuned_dev
            .knobs
            .parse(&format!("fast_mla_attend:{setting}"))
            .unwrap();
    }
    let (t_base, t_tuned) = (ring_tree(&g, &base_dev, 1), ring_tree(&g, &tuned_dev, 1));
    let d_base = check_mla(&t_base, t_base.outputs[0].0).unwrap().unwrap();
    let d_tuned = check_mla(&t_tuned, t_tuned.outputs[0].0).unwrap().unwrap();
    assert_eq!(d_base.len(), 2);
    assert_eq!(d_tuned.len(), 2);
    assert_eq!(d_tuned[0].kernel.sizes().last(), Some(&2));
    assert_ne!(d_base[0].kernel.identity(), d_tuned[0].kernel.identity());
    let Source::Fixed { text, .. } = d_tuned[0].kernel.source() else {
        panic!("expected fixed source");
    };
    assert!(text[tessera_lower::Backend::Cuda].contains("#define MLA_MIN_BLOCKS 4"));
    assert_eq!(d_tuned[1].kernel.needs().group_threads, 128);
    assert_eq!(d_base[1].kernel.source().entry(), "tessera_mla_reduce");
    assert_eq!(
        d_tuned[1].kernel.source().entry(),
        "t128_tessera_mla_reduce"
    );
}

#[test]
fn mla_fp8_opt() {
    use tessera_graph::DimName::Ffn;
    let mut g = ring_graph(32, 1, MLA_WIDTH as u64, true);
    g.dims.push(Dim::fixed(Ffn, MLA_LATENT as u64));
    let attend = g.entries[0].outputs[0].node;
    let sliced = NodeId(g.nodes.len() as u32);
    g.nodes.push(Node {
        op: Op::View(View::Slice {
            axis: 2,
            start: 0.into(),
            len: (MLA_LATENT as u64).into(),
        }),
        args: vec![attend],
        ty: TensorType::new([Rows, Heads, Ffn], DType::F32),
        numerics: None,
    });
    g.entries[0].outputs[0].node = sliced;
    let base_dev = Device::default().pinned(Pins::default().kept(FP8_FORM));
    let mut opt_dev = base_dev.clone();
    opt_dev.knobs.parse("fast_mla_attend:fp8_q=1").unwrap();

    let t_def = ring_tree(&g, &base_dev, 4);
    let d_def = check_mla(&t_def, t_def.outputs[0].0).unwrap().unwrap();
    let Source::Fixed { entry, .. } = d_def[0].kernel.source() else {
        panic!("expected fixed source");
    };
    assert_eq!(entry, "tessera_mla_attend_512_fp8");

    let t_opt = ring_tree(&g, &opt_dev, 4);
    let d_opt = check_mla(&t_opt, t_opt.outputs[0].0).unwrap().unwrap();
    let Source::Fixed { entry, .. } = d_opt[0].kernel.source() else {
        panic!("expected fixed source");
    };
    assert_eq!(entry, MLA_FP8_V512_ENTRY);

    let mut i4 = Device::default().pinned(Pins::default().kept(INT4_FORM));
    i4.knobs.parse("fast_mla_attend:fp8_q=1").unwrap();
    let ti = ring_tree(&g, &i4, 16);
    let oi = ti.node(ti.outputs[0].0).args[0];
    let d32 = check_mla(&ti, oi).unwrap().unwrap();
    let d16 = check_mla_fallback(&ti, oi).unwrap().unwrap();
    assert!(d32[0].kernel.needs().mxfp8_tile && !d16[0].kernel.needs().mxfp8_tile);

    // Nonuniform Q (+8.25/-8.0) needs default F16 Q precision.
    let f16_round = |x: f32| -> f32 { f32::from_bits(x.to_bits() & !0x1FFF) };
    let mut dot_ref = 0.0f32;
    let mut dot_f16 = 0.0f32;
    for i in 0..64 {
        let q = if i % 2 == 1 { -8.0f32 } else { 8.25f32 };
        dot_ref += q * 8.0;
        dot_f16 += f16_round(q) * 8.0;
    }
    let p_ref = (-dot_ref / 24.0).exp();
    let p_f16 = (-dot_f16 / 24.0).exp();
    let out_ref = (1.0 - p_ref) / (1.0 + p_ref);
    let out_f16 = (1.0 - p_f16) / (1.0 + p_f16);
    assert!((out_ref - out_f16).abs() < 1e-4);
    assert!(out_f16 > 0.85);
}

fn indexer_graph() -> Graph {
    let mut g = Graph::new(vec![
        Dim::bounded(Seqs, 2),
        Dim::bounded(Rows, 8),
        Dim::bounded(Context, 4096),
        Dim::fixed(Heads, 32),
        Dim::fixed(KvHeads, 1),
        Dim::fixed(HeadDim, 128),
    ]);
    let q_ty = TensorType::new([Rows, Heads, HeadDim], DType::F32);
    let k_in_ty = TensorType::new([Rows, HeadDim], DType::F32);
    let kept_ty = TensorType::new([Seqs, Context, HeadDim], DType::F32);
    let w_ty = TensorType::new([Rows, KvHeads, Heads], DType::F32);
    let ids_ty = TensorType::new([Rows], DType::U32);
    let push = |g: &mut Graph, op: Op, args: Vec<NodeId>, ty: TensorType| -> NodeId {
        let id = NodeId(g.nodes.len() as u32);
        g.nodes.push(Node {
            op,
            args,
            ty,
            numerics: None,
        });
        id
    };
    let inp = |port| Op::Input { entry: 0, port };
    let q = push(&mut g, inp(0), vec![], q_ty.clone());
    let k_in = push(&mut g, inp(1), vec![], k_in_ty.clone());
    let w = push(&mut g, inp(2), vec![], w_ty.clone());
    let slots = push(&mut g, inp(3), vec![], ids_ty.clone());
    let pos = push(&mut g, inp(4), vec![], ids_ty.clone());
    g.kept.push(kept_ty.clone());
    let k_app = push(&mut g, Op::Append(0), vec![k_in, slots, pos], kept_ty);
    let k_gath = push(
        &mut g,
        Op::Select(Select::Gather),
        vec![k_app, slots],
        TensorType::new([Rows, Context, HeadDim], DType::F32),
    );
    let hits = push(
        &mut g,
        Op::Matmul,
        vec![q, k_gath],
        TensorType::new([Rows, Heads, Context], DType::F32),
    );
    let relu = push(
        &mut g,
        Op::Row(tessera_graph::Row(vec![Stage::Act(Act::Relu)])),
        vec![hits],
        TensorType::new([Rows, Heads, Context], DType::F32),
    );
    let perm = push(
        &mut g,
        Op::View(View::Permute(vec![0, 2, 1])),
        vec![relu],
        TensorType::new([Rows, Context, Heads], DType::F32),
    );
    let scored = push(
        &mut g,
        Op::Matmul,
        vec![perm, w],
        TensorType::new([Rows, Context], DType::F32),
    );
    let out = push(
        &mut g,
        Op::Row(tessera_graph::Row(vec![Stage::Causal])),
        vec![scored, pos],
        TensorType::new([Rows, Context], DType::F32),
    );
    g.entries.push(Entry {
        kind: EntryKind::Step,
        inputs: vec![
            Port {
                role: Role::Tokens,
                ty: q_ty,
            },
            Port {
                role: Role::Tokens,
                ty: k_in_ty,
            },
            Port {
                role: Role::Tokens,
                ty: w_ty,
            },
            Port {
                role: Role::Slots,
                ty: ids_ty.clone(),
            },
            Port {
                role: Role::Positions,
                ty: ids_ty,
            },
        ],
        outputs: vec![Output {
            role: Role::Logits,
            node: out,
        }],
    });
    g
}

#[test]
fn indexer_knobs() {
    let g = indexer_graph();
    let base_dev = Device::default().pinned(Pins::default().kept(FP8_FORM));
    let mut opt_dev = base_dev.clone();
    opt_dev.knobs.parse("fast_indexer:fp8_q=0").unwrap();
    opt_dev.knobs.parse("fast_indexer:min_blocks=2").unwrap();
    opt_dev.knobs.parse("fast_indexer:qt_min_blocks=3").unwrap();
    for (rows, def_entry, opt_entry, macro_def) in [
        (
            1,
            "tessera_indexer_mx8",
            "tessera_indexer_fp8",
            "#define IDX_MIN_BLOCKS 2",
        ),
        (
            8,
            "tessera_indexer_qt_mx8",
            "tessera_indexer_qt_fp8",
            "#define IDX_QT_MIN_BLOCKS 3",
        ),
    ] {
        let t_def = ring_tree(&g, &base_dev, rows);
        let d_def = check_indexer(&t_def, t_def.outputs[0].0).unwrap().unwrap();
        let Source::Fixed { entry, .. } = d_def[0].kernel.source() else {
            panic!("expected fixed source");
        };
        assert_eq!(entry, def_entry);

        let t_opt = ring_tree(&g, &opt_dev, rows);
        let d_opt = check_indexer(&t_opt, t_opt.outputs[0].0).unwrap().unwrap();
        let Source::Fixed { entry, text } = d_opt[0].kernel.source() else {
            panic!("expected fixed source");
        };
        assert_eq!(entry, opt_entry);
        assert!(text[tessera_lower::Backend::Cuda].contains(macro_def));
    }
}

#[test]
fn mla64_wins() {
    let g = ring_graph(64, 1, MLA_WIDTH as u64, true);
    let dev = Device::default().pinned(Pins::default().kept(F32_FORM));
    let tree = ring_tree(&g, &dev, 4);
    let d16 = check_mla(&tree, tree.outputs[0].0).unwrap().unwrap();
    let d64 = check_mla64(&tree, tree.outputs[0].0).unwrap().unwrap();
    assert_eq!(d64[0].kernel.name(), "fast_mla_attend_64");
    assert_eq!(d64[0].kernel.needs().dynamic_shared, MLA64_SMEM);
    let mut plat = tessera_lower::LowerPlatform::host(tessera_lower::Limits {
        lanes: 32,
        group_bytes: 48 * 1024,
        group_threads: 1024,
        compiler: true,
        ..tessera_lower::Limits::assumed()
    });
    plat.name = "NVIDIA GB10".into();
    plat.backend = "cuda".into();
    plat.arch = "sm_121".into();
    plat.units = 48;
    plat.bandwidth = 273e9;
    assert!(!d64[0].kernel.needs().fits(&plat));
    plat.limits.dynamic_group_bytes = 99 * 1024;
    assert!(d64[0].kernel.needs().fits(&plat));
    let gpu = Device::default().on(plat);
    assert!(gpu.seconds(&*d64[0].kernel, d64[0].len) < gpu.seconds(&*d16[0].kernel, d16[0].len));
}

#[test]
fn kernel_flattens() {
    let flat = super::mla_source();
    for entry in [
        "MLA_DEF(tessera_mla_attend_int4,",
        "kv_row_tier(",
        "void REDUCE_FORM(MLA_REDUCE_NAME)(",
        "tessera_mla_attend_fp8_v512(",
        "tessera_indexer_fp8",
        "tessera_indexer_mx8(",
        "tessera_indexer_qt_mx8(",
        "tessera_indexer_bf16",
        "tessera_indexer_f32",
    ] {
        assert!(flat.contains(entry), "missing {entry}");
    }
    let flat_gqa = super::gqa_source();
    for entry in [
        "GQA_DEF(tessera_gqa_attend_fp8,",
        "GQA_DEF(tessera_gqa_attend_bf16,",
        "GQA_DEF(tessera_gqa_attend_f32,",
        "const T* k_host, const T* v_host",
        "kv_row_tier(",
        "void GQA_REDUCE_FORM(GQA_REDUCE_NAME)(",
    ] {
        assert!(flat_gqa.contains(entry), "missing {entry}");
    }
    let flat64 = super::mla64_source();
    for entry in [
        "MLA64_DEF(tessera_mla_attend_64_fp8,",
        "MLA64_DEF(tessera_mla_attend_64_bf16,",
        "MLA64_DEF(tessera_mla_attend_64_f32,",
        "MLA64_DEF(tessera_mla_attend_64_int4,",
    ] {
        assert!(flat64.contains(entry), "missing {entry}");
    }
    assert!(super::stage::stage_text().contains("tessera_mla_stage("));
}

#[test]
fn attend_bf16_io_defines() {
    for (mla, heads, kv_heads, width) in [
        (true, 32, 1, MLA_WIDTH as u64),
        (false, 16, 4, GQA_WIDTH as u64),
    ] {
        let mut g = ring_graph(heads, kv_heads, width, mla);
        g.entries[0].inputs[0].ty.dtype = DType::Bf16;
        g.nodes[0].ty.dtype = DType::Bf16;
        let dev = Device::default().pinned(Pins::default().kept(BF16_FORM).outputs(BF16_FORM));
        let tree = ring_tree(&g, &dev, 1);
        let check = if mla { check_mla } else { check_gqa };
        let drafts = check(&tree, tree.outputs[0].0).unwrap().unwrap();
        let way0: Vec<_> = drafts.iter().filter(|d| d.choice == 0).collect();
        assert_eq!(way0.len(), 2);
        let cuda = |i: usize| match way0[i].kernel.source() {
            Source::Fixed { text, .. } => text[tessera_lower::Backend::Cuda],
            Source::Made(_) => panic!("expected fixed source"),
        };
        let (cuda_a, cuda_r) = (cuda(0), cuda(1));
        assert!(way0[0].kernel.accepts(0, BF16_FORM));
        assert!(way0[0].kernel.accepts(5, BF16_FORM));
        assert!(cuda_a.contains("#define X_BF16 1"));
        assert!(!cuda_a.contains("#define Y_BF16 1"));
        assert!(cuda_r.contains("#define Y_BF16 1"));
    }
}

#[test]
fn reducer_override_storage() {
    use tessera_run::overrides::{Overrides, Pending};

    let dir = tessera_testkit::scratch(&format!("attend-reduce-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let files = Overrides::<()>::new(dir.clone(), Backend::Cuda);
    for mla in [true, false] {
        let (rule, width) = if mla {
            ("fast_mla_attend", MLA_WIDTH)
        } else {
            ("fast_gqa_attend", GQA_WIDTH)
        };
        let g = ring_graph(16, 1, width as u64, mla);
        let key = |form| {
            let mut dev = Device::default().pinned(Pins::default().kept(BF16_FORM).outputs(form));
            dev.knobs
                .parse(&format!("{rule}:reduce_threads=256"))
                .unwrap();
            let tree = ring_tree(&g, &dev, 1);
            let check = if mla { check_mla } else { check_gqa };
            let drafts = check(&tree, tree.outputs[0].0).unwrap().unwrap();
            let Source::Fixed { text, entry } = drafts[1].kernel.source() else {
                panic!("expected fixed reducer");
            };
            (entry, text[Backend::Cuda])
        };
        let (f32_key, source) = key(F32_FORM);
        let (bf16_key, _) = key(BF16_FORM);
        assert_eq!(bf16_key, format!("bf16_{f32_key}"));
        std::fs::write(files.path(f32_key), source).unwrap();
        assert!(matches!(
            files.scan(f32_key, false, String::new),
            Some(Pending::Compile { .. })
        ));
        assert!(files.scan(bf16_key, false, String::new).is_none());
        std::fs::remove_file(files.path(f32_key)).unwrap();
    }
    std::fs::remove_dir(dir).unwrap();
}

#[test]
fn gqa_split_selection() {
    let pick_for = |dev: &Device, kv_heads: u64, ctx: u64, rows: u64| -> usize {
        let mut g = ring_graph(16, kv_heads, GQA_WIDTH as u64, false);
        for n in &mut g.nodes {
            if let Op::Attend(a) = &mut n.op {
                a.mask = Mask::Back(ctx.saturating_sub(1));
            }
        }
        let mut tree = Tree::upto(
            &g,
            0,
            Wants::ALL,
            &[(Rows, rows), (Seqs, 4), (Context, ctx)],
            &[],
            &dev.pins,
            dev.kept,
            &dev.division(),
            0,
        )
        .unwrap();
        tree.knobs = dev.knobs.clone();
        tree.chip.clone_from(&dev.platform.arch);
        let drafts = check_gqa(&tree, tree.outputs[0].0).unwrap().unwrap();
        let mut by_way: std::collections::BTreeMap<usize, Vec<&Draft>> =
            std::collections::BTreeMap::new();
        for d in &drafts {
            by_way.entry(d.choice).or_default().push(d);
        }
        by_way
            .into_values()
            .map(|way| {
                let splits = *way[0].kernel.sizes().last().unwrap();
                let secs: f64 = way.iter().map(|d| dev.seconds(&*d.kernel, d.len)).sum();
                (splits, secs)
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap()
            .0
    };
    let pick_best = |dev: &Device, ctx: u64, rows: u64| pick_for(dev, 4, ctx, rows);
    let gb10 = Device::default()
        .pinned(Pins::default().kept(FP8_FORM).outputs(BF16_FORM))
        .on(tessera_lower::Platform {
            name: "NVIDIA GB10".into(),
            backend: "cuda".into(),
            arch: "sm_121a".into(),
            units: 48,
            bandwidth: 273e9,
            limits: tessera_lower::Limits::assumed(),
            ..Default::default()
        });
    assert_eq!(AttendKind::Gqa.smem(), 13_184);
    assert_eq!(pick_best(&gb10, 64, 1), 1);
    assert_eq!(pick_best(&gb10, 1024, 1), 12);
    assert_eq!(pick_best(&gb10, 4096, 1), 24);
    assert_eq!(pick_best(&gb10, 16384, 1), 24);
    assert_eq!(pick_best(&gb10, 65536, 1), 24);
    assert_eq!(pick_best(&gb10, 64, 4), 1);
    assert_eq!(pick_best(&gb10, 1024, 4), 12);
    assert_eq!(pick_best(&gb10, 4096, 4), 24);
    assert_eq!(pick_best(&gb10, 16384, 4), 24);
    assert_eq!(pick_best(&gb10, 65536, 4), 24);

    // Ergo TP=4 sliding window splits across GB10 SMs at C=4.
    let pick_ergo = |ctx: u64, rows: u64| pick_for(&gb10, 2, ctx, rows);
    assert_eq!(pick_ergo(64, 1), 1);
    assert_eq!(pick_ergo(512, 1), 24);
    assert_eq!(pick_ergo(2048, 1), 24);
    assert_eq!(pick_ergo(64, 4), 1);
    assert_eq!(pick_ergo(512, 4), 12);
    assert_eq!(pick_ergo(2048, 4), 12);
    assert_eq!(pick_ergo(8192, 4), 24);
    let sm120 = Device::default()
        .pinned(Pins::default().kept(FP8_FORM).outputs(BF16_FORM))
        .on(tessera_lower::Platform {
            name: "NVIDIA GeForce RTX 5090".into(),
            backend: "cuda".into(),
            arch: "sm_120".into(),
            units: 170,
            bandwidth: 1792e9,
            limits: tessera_lower::Limits::assumed(),
            ..Default::default()
        });
    assert_eq!(pick_best(&sm120, 64, 1), 1);
    assert_eq!(pick_best(&sm120, 4096, 1), 32);
    assert_eq!(pick_best(&sm120, 65536, 1), 32);

    // Explicit splits knob overrides multi-way choices cleanly.
    let mut forced = gb10.clone();
    forced.knobs.parse("fast_gqa_attend:splits=8").unwrap();
    assert_eq!(pick_best(&forced, 4096, 1), 8);
}
