use super::stage::stage_cap;
use super::{MLA_WIDTH, check_mla64};
use tessera_graph::DimName::{Context, HeadDim, Heads, KvHeads, Rows, Seqs, TopK};
use tessera_lower::form::FP8_FORM;
use tessera_lower::kept;
use tessera_lower::{Arg, Device, Limits, Pins, Platform, Read, Tree, Wants};
use tessera_trace::{DType, Dim, EntryKind, Graph, Mask, Model, Port, Role, TensorType};

fn sparse_mla(heads: u64, picks: u64) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Seqs, 2),
        Dim::bounded(Rows, 256),
        Dim::bounded(Context, 4096),
        Dim::fixed(Heads, heads),
        Dim::fixed(KvHeads, 1),
        Dim::fixed(HeadDim, MLA_WIDTH as u64),
        Dim::fixed(TopK, picks),
    ]);
    let port = |role, ty| Port { role, ty };
    let [q, kv, slots, pos, ids] = m.entry(
        EntryKind::Step,
        [
            port(
                Role::Tokens,
                TensorType::new([Rows, Heads, HeadDim], DType::F32),
            ),
            port(
                Role::Tokens,
                TensorType::new([Rows, KvHeads, HeadDim], DType::F32),
            ),
            port(Role::Slots, TensorType::new([Rows], DType::U32)),
            port(Role::Positions, TensorType::new([Rows], DType::U32)),
            port(Role::Tokens, TensorType::new([Rows, TopK], DType::U32)),
        ],
    );
    let kept_kv = m.kept(TensorType::new(
        [Seqs, Context, KvHeads, HeadDim],
        DType::F32,
    ));
    let k = kv.append(&kept_kv, [&slots, &pos]);
    let out = m.attend_rows(
        Mask::Causal,
        0.125,
        [&q, &k, &k],
        [&slots, &pos],
        Some(&ids),
    );
    m.finish([(Role::Logits, &out)])
}

fn paged_tree<'a>(g: &'a Graph, dev: &Device, rows: u64) -> Tree<'a> {
    let mut t = Tree::upto(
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
    t.knobs = dev.knobs.clone();
    t
}

fn cuda_dev() -> Device {
    let mut plat = Platform::host(Limits {
        lanes: 32,
        group_bytes: 48 * 1024,
        dynamic_group_bytes: 99 * 1024,
        group_threads: 1024,
        compiler: true,
        ..Limits::assumed()
    });
    plat.backend = "cuda".into();
    plat.arch = "sm_120".into();
    plat.units = 188;
    plat.bandwidth = 1800e9;
    let mut gpu = Device::default()
        .on(plat)
        .pinned(Pins::default().kept(FP8_FORM));
    gpu.kept = kept::named("paged").unwrap();
    gpu
}

#[test]
fn host_stage_plan() {
    assert_eq!(stage_cap(256, 2048, 576, 48 << 20), 65_536);
    assert_eq!(stage_cap(256, 2048, 1152, 48 << 20), 32_768);
    assert_eq!(stage_cap(256, 2048, 2304, 48 << 20), 16_384);
    assert_eq!(stage_cap(16, 2048, 576, 48 << 20), 32_768);

    let g = sparse_mla(64, 2048);
    let dev = cuda_dev();

    let t_small = paged_tree(&g, &dev, 4);
    let d_small = check_mla64(&t_small, t_small.outputs[0].0)
        .unwrap()
        .unwrap();
    assert_eq!(d_small[0].kernel.name(), "fast_mla_attend_64");

    let t_pre = paged_tree(&g, &dev, 256);
    let d_pre = check_mla64(&t_pre, t_pre.outputs[0].0).unwrap().unwrap();
    assert_eq!(d_pre.len(), 2);
    assert_eq!(d_pre[0].kernel.name(), "fast_mla_stage");
    assert_eq!(d_pre[1].reads.last(), Some(&Read::Draft(0)));
    assert!(d_pre[0].len * 4 <= 48 << 20);

    let mut off = dev.clone();
    off.knobs
        .parse("fast_mla_attend_64:host_stage_min_rows=0")
        .unwrap();
    let t_off = paged_tree(&g, &off, 256);
    assert_eq!(
        check_mla64(&t_off, t_off.outputs[0].0)
            .unwrap()
            .unwrap()
            .len(),
        1
    );

    let mut sp = dev.clone();
    sp.knobs.parse("fast_mla_attend_64:splits=2").unwrap();
    let t_sp = paged_tree(&g, &sp, 256);
    let d_sp = check_mla64(&t_sp, t_sp.outputs[0].0).unwrap().unwrap();
    assert_eq!(d_sp.len(), 3);
    assert_eq!(d_sp[2].reads, vec![Read::Draft(1)]);

    let plan =
        tessera_lower::lower(&g, 0, &[(Rows, 256), (Seqs, 2), (Context, 4096)], &dev).unwrap();
    let st = plan
        .steps
        .iter()
        .find(|s| s.kernel.name() == "fast_mla_stage")
        .unwrap();
    let at = plan
        .steps
        .iter()
        .find(|s| s.kernel.name() == "fast_mla_attend_64")
        .unwrap();
    assert_eq!(st.launches().len(), 3);
    assert!(matches!(st.launches()[0].args[0], Arg::KeptHost(_)));
    assert_eq!(at.reads[6], st.write);
}
