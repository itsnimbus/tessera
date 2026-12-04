//! Tests for `fast_qsa_dense_attend` selection, absorption, and CUDA parity.

use tessera_attention as _;
use tessera_cuda_attention as _;
use tessera_cuda_rocm_attention::cuda_qsa_dense_source;
use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::{Asked, Platform};
use tessera_graph::DimName::{self, Context, HeadDim, Heads, KvHeads, Picks, Rows, Seqs};
use tessera_graph::{DType, Dim, EntryKind, Graph, Mask, PathSeg, Port, Qsa, Role, TensorType};
use tessera_interp::{Store, Tensor, run, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, Load as Stored};
use tessera_lower::kept::{self, Layout};
use tessera_lower::{Compute, Device, Limits, Pins, Settings, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::Model;

const INDEX_HEADS: DimName = DimName::named("IndexHeads");
const INDEX_DIM: DimName = DimName::named("IndexDim");
const INDEX_BLOCK_DIM: DimName = DimName::named("IndexBlockDim");

fn cuda_platform_arch(arch: &str) -> Platform {
    let mut limits = Limits::assumed();
    limits.group_bytes = 99 * 1024;
    let asked = Asked {
        backend: "cuda",
        arch: arch.into(),
        name: arch.into(),
        driver: String::new(),
        limits,
        units: 170,
        bandwidth: 1792e9,
        integrated: false,
        memory: 32 << 30,
    };
    Platform::new(asked)
}

fn cuda_platform() -> Platform {
    cuda_platform_arch("sm_120")
}

fn cuda_device(layout: &'static dyn Layout, pins: Pins, compute: Compute) -> Device {
    let mut dev = Device::default()
        .on(cuda_platform())
        .pinned(pins)
        .with_compute(compute);
    dev.kept = layout;
    dev
}

fn live_cuda_device(
    settings: &Settings,
    layout: &'static dyn Layout,
    pins: Pins,
    compute: Compute,
) -> Device {
    let mut dev = Device::guess(settings).pinned(pins).with_compute(compute);
    dev.kept = layout;
    dev
}

fn qsa_cfg(compress: u32, budget: u32) -> Qsa {
    Qsa {
        compress,
        budget,
        rotary: 8,
        theta: 1e4,
        eps: 1e-6,
        ragged: false,
        mrope: None,
        block_cache: None,
    }
}

fn draw_scaled(shape: Vec<usize>, scale: f32, rng: &mut Noise) -> Tensor {
    let n: usize = shape.iter().product();
    let data = (0..n).map(|_| rng.draw() * scale).collect();
    Tensor::f32(shape, data)
}

#[derive(Clone, Copy)]
struct RaggedSpec {
    seqs: u64,
    ctx: u64,
    rows: u64,
    heads: u64,
    kv_heads: u64,
    dim: u64,
    mask: Mask,
    scale: f32,
    cfg: Qsa,
    sink_mode: u8,
    emit_picked: bool,
    block_cache: bool,
    idx_dim: u64,
}

impl Default for RaggedSpec {
    fn default() -> Self {
        Self {
            seqs: 2,
            ctx: 2048,
            rows: 2048,
            heads: 24,
            kv_heads: 2,
            dim: 256,
            mask: Mask::Causal,
            scale: 1.0 / 16.0,
            cfg: qsa_cfg(4, 2048),
            sink_mode: 0,
            emit_picked: false,
            block_cache: false,
            idx_dim: 16,
        }
    }
}

fn ragged_qsa_graph(s: RaggedSpec) -> Graph {
    let mut dims = vec![
        Dim::bounded(Seqs, s.seqs),
        Dim::bounded(Context, s.ctx),
        Dim::bounded(Rows, s.rows),
        Dim::fixed(Heads, s.heads),
        Dim::fixed(KvHeads, s.kv_heads),
        Dim::fixed(HeadDim, s.dim),
        Dim::fixed(INDEX_HEADS, 2),
        Dim::fixed(INDEX_DIM, s.idx_dim),
    ];
    if s.block_cache {
        dims.push(Dim::fixed(
            INDEX_BLOCK_DIM,
            s.idx_dim / u64::from(s.cfg.compress),
        ));
    }
    let m = Model::new(dims);
    let kn = m.weight(
        &[PathSeg::Field("k_norm".into())],
        TensorType::new([INDEX_DIM], DType::F32),
    );
    let qi_p = f32_port(&[Rows, INDEX_HEADS, INDEX_DIM]);
    let kr_p = f32_port(&[Rows, INDEX_DIM]);
    let q_p = f32_port(&[Rows, Heads, HeadDim]);
    let kv_p = f32_port(&[Rows, KvHeads, HeadDim]);
    let sl_p = u32_port(Role::Slots, &[Rows]);
    let po_p = u32_port(Role::Positions, &[Rows]);
    let kr_kept = m.kept(TensorType::new([Seqs, Context, INDEX_DIM], DType::F32));
    let k_kept = m.kept(TensorType::new(
        [Seqs, Context, KvHeads, HeadDim],
        DType::F32,
    ));
    let v_kept = m.kept(TensorType::new(
        [Seqs, Context, KvHeads, HeadDim],
        DType::F32,
    ));
    let bk_kept = s.block_cache.then(|| {
        m.kept(TensorType::new(
            [Seqs, Context, INDEX_BLOCK_DIM],
            DType::F32,
        ))
    });

    let (out, picked) = if s.sink_mode > 0 {
        let sink_p = if s.sink_mode == 1 {
            f32_port(&[Heads])
        } else {
            f32_port(&[Rows, Heads])
        };
        let [qi, kr, q, k, v, sl, po, sink] = m.entry(
            EntryKind::Step,
            [qi_p, kr_p, q_p, kv_p.clone(), kv_p, sl_p, po_p, sink_p],
        );
        let by = [&sl, &po];
        let kr_all = kr.append(&kr_kept, by);
        let k_all = k.append(&k_kept, by);
        let v_all = v.append(&v_kept, by);
        let picked = match &bk_kept {
            Some(bk) => m.qsa_rows_cached(s.cfg, [&qi, &kr_all, &kn], by, bk),
            None => m.qsa_rows(s.cfg, [&qi, &kr_all, &kn], by),
        };
        let out = m.attend_rows_sinks(
            s.mask,
            s.scale,
            [&q, &k_all, &v_all],
            by,
            Some(&picked),
            &sink,
        );
        (out, picked)
    } else {
        let [qi, kr, q, k, v, sl, po] = m.entry(
            EntryKind::Step,
            [qi_p, kr_p, q_p, kv_p.clone(), kv_p, sl_p, po_p],
        );
        let by = [&sl, &po];
        let kr_all = kr.append(&kr_kept, by);
        let k_all = k.append(&k_kept, by);
        let v_all = v.append(&v_kept, by);
        let picked = match &bk_kept {
            Some(bk) => m.qsa_rows_cached(s.cfg, [&qi, &kr_all, &kn], by, bk),
            None => m.qsa_rows(s.cfg, [&qi, &kr_all, &kn], by),
        };
        let out = m.attend_rows(s.mask, s.scale, [&q, &k_all, &v_all], by, Some(&picked));
        (out, picked)
    };
    if s.emit_picked {
        m.finish([(Role::Logits, &out), (Role::Keys, &picked)])
    } else {
        m.finish([(Role::Logits, &out)])
    }
}

fn f32_port(dims: &[DimName]) -> Port {
    Port {
        role: Role::Tokens,
        ty: TensorType::new(
            dims.iter().copied().map(Into::into).collect::<Vec<_>>(),
            DType::F32,
        ),
    }
}

fn u32_port(role: Role, dims: &[DimName]) -> Port {
    Port {
        role,
        ty: TensorType::new(
            dims.iter().copied().map(Into::into).collect::<Vec<_>>(),
            DType::U32,
        ),
    }
}

fn whole_qsa_graph(
    seqs: u64,
    ctx: u64,
    heads: u64,
    kv_heads: u64,
    mask: Mask,
    cfg: Qsa,
    emit_picked: bool,
) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Seqs, seqs),
        Dim::bounded(Context, ctx),
        Dim::fixed(Heads, heads),
        Dim::fixed(KvHeads, kv_heads),
        Dim::fixed(HeadDim, 256),
        Dim::fixed(INDEX_HEADS, 2),
        Dim::fixed(INDEX_DIM, 16),
    ]);
    let kn = m.weight(
        &[PathSeg::Field("k_norm".into())],
        TensorType::new([INDEX_DIM], DType::F32),
    );
    let kv = f32_port(&[Seqs, Context, KvHeads, HeadDim]);
    let [qi, kr, q, k, v] = m.entry(
        EntryKind::Forward,
        [
            f32_port(&[Seqs, Context, INDEX_HEADS, INDEX_DIM]),
            f32_port(&[Seqs, Context, INDEX_DIM]),
            f32_port(&[Seqs, Context, Heads, HeadDim]),
            kv.clone(),
            kv,
        ],
    );
    let picked = m.qsa(cfg, [&qi, &kr, &kn]);
    let out = m.attend(mask, 1.0 / 16.0, [&q, &k, &v], Some(&picked));
    if emit_picked {
        m.finish([(Role::Logits, &out), (Role::Keys, &picked)])
    } else {
        m.finish([(Role::Logits, &out)])
    }
}

fn non_qsa_listed_graph(ctx: u64, rows: u64, picks: u64) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Seqs, 1),
        Dim::bounded(Context, ctx),
        Dim::bounded(Rows, rows),
        Dim::fixed(Heads, 24),
        Dim::fixed(KvHeads, 2),
        Dim::fixed(HeadDim, 256),
        Dim::fixed(Picks, picks),
    ]);
    let kv = f32_port(&[Seqs, Context, KvHeads, HeadDim]);
    let [q, k, v, sl, po, ids] = m.entry(
        EntryKind::Step,
        [
            f32_port(&[Rows, Heads, HeadDim]),
            kv.clone(),
            kv,
            u32_port(Role::Slots, &[Rows]),
            u32_port(Role::Positions, &[Rows]),
            u32_port(Role::Tokens, &[Rows, Picks]),
        ],
    );
    let out = m.attend_rows(
        Mask::Causal,
        1.0 / 16.0,
        [&q, &k, &v],
        [&sl, &po],
        Some(&ids),
    );
    m.finish([(Role::Logits, &out)])
}

fn has_step(plan: &tessera_lower::Plan, name: &str) -> bool {
    plan.steps.iter().any(|s| s.kernel.name() == name)
}

fn count_steps_containing(plan: &tessera_lower::Plan, needle: &str) -> usize {
    plan.steps
        .iter()
        .filter(|s| s.kernel.name().contains(needle))
        .count()
}

fn cuda_settings() -> Option<Settings> {
    if picked() != Some(Backend::Cuda) {
        return None;
    }
    let settings = runs()
        .into_iter()
        .find(|s| s.gpu() == Some(Backend::Cuda))?;
    let g = whole_qsa_graph(1, 32, 4, 1, Mask::Causal, qsa_cfg(4, 64), false);
    let probe = lower(
        &g,
        0,
        &[(Seqs, 1), (Context, 32)],
        &Device::guess(&settings),
    )
    .unwrap();
    open(probe, &settings).unwrap().platform().bf16_tile()?;
    Some(settings)
}

fn upload_reversed_tables(runner: &mut dyn tessera_run::Run, plan: &tessera_lower::Plan) {
    for slot in [plan.table, plan.index_table].into_iter().flatten() {
        let pages: Vec<u8> = (0..slot.len as u32)
            .rev()
            .flat_map(u32::to_le_bytes)
            .collect();
        runner.held_mut().upload(slot, &pages).unwrap();
    }
}

fn pins_with(io: &'static dyn Stored, kv: &'static dyn Stored) -> Pins {
    Pins::all(io).kept(kv)
}

#[test]
fn qsa_dense_entries() {
    let src = cuda_qsa_dense_source();
    for entry in [
        "tessera_qsa_dense_256_fp8",
        "tessera_qsa_dense_256_bf16",
        "tessera_qsa_dense_256_f32",
    ] {
        assert!(src.contains(entry), "missing {entry}");
    }
}

#[test]
fn qsa_dense_selection() {
    for &(heads, kv_heads) in &[(24u64, 2u64), (12, 1), (8, 1), (3, 1)] {
        let g = ragged_qsa_graph(RaggedSpec {
            heads,
            kv_heads,
            ..Default::default()
        });
        let sizes = [(Seqs, 1), (Context, 2048), (Rows, 2048)];
        for &(layout, mask) in &[
            (kept::DENSE, Mask::Causal),
            (&kept::PAGED16 as &'static dyn Layout, Mask::Causal),
            (kept::RING, Mask::Back(512)),
        ] {
            let g_case = if mask == Mask::Causal {
                g.clone()
            } else {
                ragged_qsa_graph(RaggedSpec {
                    heads,
                    kv_heads,
                    mask,
                    ..Default::default()
                })
            };
            for &kv in &[FP8_FORM, BF16_FORM, F32_FORM] {
                for &io in &[F32_FORM, BF16_FORM] {
                    let dev = cuda_device(layout, pins_with(io, kv), Compute::Bf16);
                    let plan = lower(&g_case, 0, &sizes, &dev).unwrap();
                    assert!(
                        has_step(&plan, "fast_qsa_dense_attend"),
                        "expected fast_qsa_dense_attend for h={heads}/{kv_heads} layout={} kv={} io={}",
                        layout.name(),
                        kv.name(),
                        io.name(),
                    );
                }
            }
        }
    }
}

#[test]
fn qsa_dense_absorption() {
    let g_private = ragged_qsa_graph(RaggedSpec {
        emit_picked: false,
        ..Default::default()
    });
    let sizes = [(Seqs, 1), (Context, 2048), (Rows, 2048)];
    let dev = cuda_device(
        &kept::PAGED16,
        pins_with(BF16_FORM, FP8_FORM),
        Compute::Bf16,
    );
    let plan = lower(&g_private, 0, &sizes, &dev).unwrap();
    let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
    assert!(
        has_step(&plan, "fast_qsa_dense_attend"),
        "expected fast_qsa_dense_attend in {names:?}"
    );
    // Private QSA is absorbed while kept scatters remain live.
    assert_eq!(
        plan.steps
            .iter()
            .filter(
                |s| s.kernel.name().contains("qsa") && s.kernel.name() != "fast_qsa_dense_attend"
            )
            .count(),
        0,
        "Op::Qsa should be absorbed when picked has no outside reader: {names:?}"
    );
    assert_eq!(
        count_steps_containing(&plan, "scatter"),
        3,
        "expected all 3 kept appends (idx_kept, k_kept, v_kept) preserved: {names:?}"
    );

    // Public `picked` keeps QSA live alongside dense attention.
    let g_public = ragged_qsa_graph(RaggedSpec {
        emit_picked: true,
        ..Default::default()
    });
    let plan_pub = lower(&g_public, 0, &sizes, &dev).unwrap();
    assert!(has_step(&plan_pub, "fast_qsa_dense_attend"));
    assert!(
        plan_pub
            .steps
            .iter()
            .any(|s| s.kernel.name().contains("qsa") && s.kernel.name() != "fast_qsa_dense_attend"),
        "expected Op::Qsa preserved when picked is an output"
    );

    // Keep cached block_cache live across short/long and wide dims.
    let kept_sig = |p: &tessera_lower::Plan| {
        let mut s: Vec<_> = p
            .kept
            .iter()
            .zip(&p.kept_info)
            .map(|((id, sl), i)| (*id, sl.form.name(), i.width, i.page_rows, i.sparse))
            .collect();
        s.sort_by_key(|x| x.0);
        s
    };
    for (idx_dim, want_k) in [(16, "fast_qsa_keys_inc"), (516, "qsa_keys")] {
        let gc = ragged_qsa_graph(RaggedSpec {
            ctx: 4096,
            rows: 2048,
            block_cache: true,
            idx_dim,
            ..Default::default()
        });
        let ps = lower(&gc, 0, &[(Seqs, 1), (Context, 2048), (Rows, 2048)], &dev).unwrap();
        let pl = lower(&gc, 0, &[(Seqs, 1), (Context, 4096), (Rows, 1)], &dev).unwrap();
        assert!(has_step(&ps, "fast_qsa_dense_attend") && has_step(&ps, want_k));
        assert!(has_step(&pl, want_k) && kept_sig(&ps).len() == 4);
        assert_eq!(kept_sig(&ps), kept_sig(&pl));
    }
}

#[test]
fn qsa_dense_declines() {
    let dev_bf16 = cuda_device(kept::DENSE, pins_with(BF16_FORM, FP8_FORM), Compute::Bf16);
    let dev_exact = cuda_device(kept::DENSE, pins_with(F32_FORM, F32_FORM), Compute::Exact);

    // Boundary: `ctx=2051` selects dense, `ctx=2052` declines.
    let g_2051 = ragged_qsa_graph(RaggedSpec {
        ctx: 2051,
        rows: 2051,
        ..Default::default()
    });
    let p_2051 = lower(
        &g_2051,
        0,
        &[(Seqs, 1), (Context, 2051), (Rows, 2051)],
        &dev_bf16,
    )
    .unwrap();
    assert!(has_step(&p_2051, "fast_qsa_dense_attend"));

    let g_2052 = ragged_qsa_graph(RaggedSpec {
        ctx: 2052,
        rows: 2052,
        ..Default::default()
    });
    let p_2052 = lower(
        &g_2052,
        0,
        &[(Seqs, 1), (Context, 2052), (Rows, 2052)],
        &dev_bf16,
    )
    .unwrap();
    assert!(!has_step(&p_2052, "fast_qsa_dense_attend"));

    // Compute::Exact must decline.
    let g_ok = ragged_qsa_graph(RaggedSpec::default());
    let p_exact = lower(
        &g_ok,
        0,
        &[(Seqs, 1), (Context, 2048), (Rows, 2048)],
        &dev_exact,
    )
    .unwrap();
    assert!(!has_step(&p_exact, "fast_qsa_dense_attend"));

    // rows < min_rows (16) must decline.
    for rows in [1u64, 8] {
        let p_small = lower(
            &g_ok,
            0,
            &[(Seqs, 1), (Context, 2048), (Rows, rows)],
            &dev_bf16,
        )
        .unwrap();
        assert!(!has_step(&p_small, "fast_qsa_dense_attend"));
    }

    // D != 256 must decline.
    let g_128 = ragged_qsa_graph(RaggedSpec {
        dim: 128,
        ..Default::default()
    });
    let p_128 = lower(
        &g_128,
        0,
        &[(Seqs, 1), (Context, 256), (Rows, 64)],
        &dev_bf16,
    )
    .unwrap();
    assert!(!has_step(&p_128, "fast_qsa_dense_attend"));

    // Mask::Bidirectional must decline.
    let g_bi = whole_qsa_graph(1, 64, 24, 2, Mask::Bidirectional, qsa_cfg(4, 128), false);
    let p_bi = lower(&g_bi, 0, &[(Seqs, 1), (Context, 64)], &dev_bf16).unwrap();
    assert!(!has_step(&p_bi, "fast_qsa_dense_attend"));

    // Non-QSA listed attention (ids is a Port) must decline.
    let g_port = non_qsa_listed_graph(256, 64, 256);
    let p_port = lower(
        &g_port,
        0,
        &[(Seqs, 1), (Context, 256), (Rows, 64)],
        &dev_bf16,
    )
    .unwrap();
    assert!(!has_step(&p_port, "fast_qsa_dense_attend"));

    // Non-ragged whole-sequence selects within `picks`, declines above.
    let g_whole_eq = whole_qsa_graph(1, 64, 24, 2, Mask::Causal, qsa_cfg(4, 128), false);
    let p_whole_eq = lower(&g_whole_eq, 0, &[(Seqs, 1), (Context, 64)], &dev_bf16).unwrap();
    assert!(has_step(&p_whole_eq, "fast_qsa_dense_attend"));

    let g_whole_over = whole_qsa_graph(1, 132, 24, 2, Mask::Causal, qsa_cfg(4, 128), false);
    let p_whole_over = lower(&g_whole_over, 0, &[(Seqs, 1), (Context, 132)], &dev_bf16).unwrap();
    assert!(!has_step(&p_whole_over, "fast_qsa_dense_attend"));

    // Pre-Ampere sm_75 without bf16_tile must decline and lower via fallback.
    let mut dev75 = Device::default()
        .on(cuda_platform_arch("sm_75"))
        .pinned(pins_with(BF16_FORM, FP8_FORM))
        .with_compute(Compute::Bf16);
    dev75.kept = kept::DENSE;
    let p75 = lower(&g_whole_eq, 0, &[(Seqs, 1), (Context, 64)], &dev75).unwrap();
    assert!(
        !has_step(&p75, "fast_qsa_dense_attend"),
        "sm_75 without bf16_tile must decline fast_qsa_dense_attend"
    );
}

#[allow(clippy::too_many_arguments)]
fn run_ragged_parity(
    settings: &Settings,
    spec: RaggedSpec,
    layout: &'static dyn Layout,
    pins: Pins,
    slot_ids: &[u32],
    pos_ids: &[u32],
    seed: u64,
    tol: f32,
) {
    let rows = slot_ids.len();
    let g = ragged_qsa_graph(spec);
    let sizes = [(Seqs, spec.seqs), (Context, spec.ctx), (Rows, rows as u64)];
    let mut rng = Noise(seed);
    let kn = draw_scaled(vec![16], 0.5, &mut rng);
    let qi = draw_scaled(vec![rows, 2, 16], 0.5, &mut rng);
    let kr = draw_scaled(vec![rows, 16], 0.5, &mut rng);
    let q = draw_scaled(
        vec![rows, spec.heads as usize, spec.dim as usize],
        0.4,
        &mut rng,
    );
    let k = draw_scaled(
        vec![rows, spec.kv_heads as usize, spec.dim as usize],
        0.4,
        &mut rng,
    );
    let v = draw_scaled(
        vec![rows, spec.kv_heads as usize, spec.dim as usize],
        0.4,
        &mut rng,
    );
    let sl = Tensor::u32(vec![rows], slot_ids.to_vec());
    let po = Tensor::u32(vec![rows], pos_ids.to_vec());
    let mut ins = vec![qi, kr, q, k, v, sl, po];
    if spec.sink_mode == 1 {
        let mut s_data: Vec<f32> = (0..spec.heads).map(|_| rng.draw() * 0.8).collect();
        if !s_data.is_empty() {
            s_data[0] = f32::NEG_INFINITY;
        }
        ins.push(Tensor::f32(vec![spec.heads as usize], s_data));
    } else if spec.sink_mode == 2 {
        let mut s_data: Vec<f32> = (0..rows * spec.heads as usize)
            .map(|_| rng.draw() * 0.8)
            .collect();
        if s_data.len() > 2 {
            s_data[0] = f32::NEG_INFINITY;
        }
        ins.push(Tensor::f32(vec![rows, spec.heads as usize], s_data));
    }
    let mut store = Store::default();
    let want = run_kept(&g, std::slice::from_ref(&kn), &mut store, 0, &ins).unwrap();

    let dev = live_cuda_device(settings, layout, pins, Compute::Bf16);
    let plan = lower(&g, 0, &sizes, &dev).unwrap();
    assert!(
        has_step(&plan, "fast_qsa_dense_attend"),
        "expected fast_qsa_dense_attend on live CUDA"
    );
    let mut runner = open(plan.clone(), settings).unwrap();
    upload_reversed_tables(runner.as_mut(), &plan);
    runner.load(0, kn.view()).unwrap();
    let views: Vec<_> = ins.iter().map(Tensor::view).collect();
    let got = runner.run(&views).unwrap();
    let g_out = got[0].floats().unwrap();
    let w_out = want[0].floats().unwrap();
    assert!(
        g_out.iter().all(|x| x.is_finite()),
        "non-finite output in ragged parity"
    );
    let diff = max_abs_diff(g_out, w_out);
    let cos = cosine_f32(g_out, w_out);
    assert!(
        diff < tol && cos > 0.995,
        "layout={} h={}/{} rows={rows} sink={}: diff={diff} cos={cos}",
        layout.name(),
        spec.heads,
        spec.kv_heads,
        spec.sink_mode,
    );
}

#[test]
fn qsa_dense_ragged() {
    let Some(settings) = cuda_settings() else {
        return;
    };
    // Single-slot tail rows across layouts and KV formats.
    let sl37 = vec![0u32; 37];
    let po37: Vec<u32> = (0..37).collect();
    for &(layout, mask) in &[
        (kept::DENSE, Mask::Causal),
        (&kept::PAGED16 as &'static dyn Layout, Mask::Causal),
        (kept::RING, Mask::Back(15)),
    ] {
        for &(kv, tol) in &[(F32_FORM, 2.5e-2), (BF16_FORM, 2.5e-2), (FP8_FORM, 6.0e-2)] {
            for &io in &[F32_FORM, BF16_FORM] {
                let spec = RaggedSpec {
                    seqs: 1,
                    ctx: 64,
                    rows: 64,
                    heads: 24,
                    kv_heads: 2,
                    mask,
                    cfg: qsa_cfg(4, 128),
                    ..Default::default()
                };
                run_ragged_parity(
                    &settings,
                    spec,
                    layout,
                    pins_with(io, kv),
                    &sl37,
                    &po37,
                    101,
                    tol,
                );
            }
        }
    }

    // Diverse GQA packing ratios at `rows=131`.
    let sl131 = vec![0u32; 131];
    let po131: Vec<u32> = (0..131).collect();
    for &(heads, kv_heads) in &[(12u64, 1u64), (8, 1), (3, 1)] {
        let spec = RaggedSpec {
            seqs: 1,
            ctx: 131,
            rows: 131,
            heads,
            kv_heads,
            cfg: qsa_cfg(4, 128),
            ..Default::default()
        };
        run_ragged_parity(
            &settings,
            spec,
            &kept::PAGED16,
            pins_with(BF16_FORM, BF16_FORM),
            &sl131,
            &po131,
            202 + heads,
            2.5e-2,
        );
    }
}

#[test]
fn qsa_dense_multislot() {
    let Some(settings) = cuda_settings() else {
        return;
    };
    // Interleaved 2-slot ragged batch within one CTA.
    let mut slots = Vec::with_capacity(48);
    let mut pos = Vec::with_capacity(48);
    let mut c = [0u32; 2];
    for i in 0..48 {
        let s = (i % 2) as u32;
        slots.push(s);
        pos.push(c[s as usize]);
        c[s as usize] += 1;
    }
    for sink_mode in [0u8, 1, 2] {
        let spec = RaggedSpec {
            seqs: 2,
            ctx: 64,
            rows: 64,
            heads: 24,
            kv_heads: 2,
            cfg: qsa_cfg(4, 128),
            sink_mode,
            ..Default::default()
        };
        run_ragged_parity(
            &settings,
            spec,
            &kept::PAGED16,
            pins_with(BF16_FORM, BF16_FORM),
            &slots,
            &pos,
            303 + sink_mode as u64,
            2.5e-2,
        );
    }

    // Non-ragged whole-sequence parity (seqs=2, ctx=40).
    let g = whole_qsa_graph(2, 40, 24, 2, Mask::Causal, qsa_cfg(4, 128), false);
    let sizes = [(Seqs, 2), (Context, 40)];
    let mut rng = Noise(404);
    let kn = draw_scaled(vec![16], 0.5, &mut rng);
    let ins = vec![
        draw_scaled(vec![2, 40, 2, 16], 0.5, &mut rng),
        draw_scaled(vec![2, 40, 16], 0.5, &mut rng),
        draw_scaled(vec![2, 40, 24, 256], 0.4, &mut rng),
        draw_scaled(vec![2, 40, 2, 256], 0.4, &mut rng),
        draw_scaled(vec![2, 40, 2, 256], 0.4, &mut rng),
    ];
    let want = run(&g, std::slice::from_ref(&kn), 0, &ins).unwrap();
    let dev = Device::guess(&settings)
        .pinned(pins_with(BF16_FORM, BF16_FORM))
        .with_compute(Compute::Bf16);
    let plan = lower(&g, 0, &sizes, &dev).unwrap();
    assert!(has_step(&plan, "fast_qsa_dense_attend"));
    let mut runner = open(plan, &settings).unwrap();
    runner.load(0, kn.view()).unwrap();
    let views: Vec<_> = ins.iter().map(Tensor::view).collect();
    let got = runner.run(&views).unwrap();
    let diff = max_abs_diff(got[0].floats().unwrap(), want[0].floats().unwrap());
    assert!(diff < 2.5e-2, "whole-sequence parity diff={diff}");
}

#[test]
fn qsa_dense_prescale() {
    let Some(settings) = cuda_settings() else {
        return;
    };
    // Large scale with tiny Q verifies FP32 post-QK scaling.
    let rows = 32usize;
    let spec = RaggedSpec {
        seqs: 1,
        ctx: 32,
        rows: 32,
        heads: 12,
        kv_heads: 1,
        scale: 64.0,
        cfg: qsa_cfg(4, 64),
        ..Default::default()
    };
    let g = ragged_qsa_graph(spec);
    let sizes = [(Seqs, 1), (Context, 32), (Rows, rows as u64)];
    let mut rng = Noise(505);
    let kn = draw_scaled(vec![16], 0.5, &mut rng);
    let ins = vec![
        draw_scaled(vec![rows, 2, 16], 0.5, &mut rng),
        draw_scaled(vec![rows, 16], 0.5, &mut rng),
        draw_scaled(vec![rows, 12, 256], 1e-4, &mut rng),
        draw_scaled(vec![rows, 1, 256], 100.0, &mut rng),
        draw_scaled(vec![rows, 1, 256], 0.5, &mut rng),
        Tensor::u32(vec![rows], vec![0u32; rows]),
        Tensor::u32(vec![rows], (0..rows as u32).collect()),
    ];
    let mut store = Store::default();
    let want = run_kept(&g, std::slice::from_ref(&kn), &mut store, 0, &ins).unwrap();

    // Check mixed F32/BF16 and fully pinned BF16 parity.
    for &(io, tol) in &[(F32_FORM, 2.5e-2), (BF16_FORM, 2.5e-2)] {
        let dev = live_cuda_device(
            &settings,
            kept::DENSE,
            pins_with(io, BF16_FORM),
            Compute::Bf16,
        );
        let plan = lower(&g, 0, &sizes, &dev).unwrap();
        assert!(has_step(&plan, "fast_qsa_dense_attend"));
        let mut runner = open(plan.clone(), &settings).unwrap();
        upload_reversed_tables(runner.as_mut(), &plan);
        runner.load(0, kn.view()).unwrap();
        let views: Vec<_> = ins.iter().map(Tensor::view).collect();
        let got = runner.run(&views).unwrap();
        let g_out = got[0].floats().unwrap();
        assert!(g_out.iter().all(|x| x.is_finite()));
        let diff = max_abs_diff(g_out, want[0].floats().unwrap());
        assert!(diff < tol, "prescale io={} diff={diff}", io.name());
    }

    // Live boundary: `ctx=131` dense vs `ctx=132` sparse.
    for &(ctx, expect_dense) in &[(131u64, true), (132u64, false)] {
        let spec_b = RaggedSpec {
            seqs: 1,
            ctx,
            rows: ctx,
            heads: 12,
            kv_heads: 1,
            cfg: qsa_cfg(4, 128),
            ..Default::default()
        };
        let gb = ragged_qsa_graph(spec_b);
        let sz = [(Seqs, 1), (Context, ctx), (Rows, ctx)];
        let n = ctx as usize;
        let mut r2 = Noise(600 + ctx);
        let kn2 = draw_scaled(vec![16], 0.5, &mut r2);
        let ins2 = vec![
            draw_scaled(vec![n, 2, 16], 0.5, &mut r2),
            draw_scaled(vec![n, 16], 0.5, &mut r2),
            draw_scaled(vec![n, 12, 256], 0.3, &mut r2),
            draw_scaled(vec![n, 1, 256], 0.3, &mut r2),
            draw_scaled(vec![n, 1, 256], 0.3, &mut r2),
            Tensor::u32(vec![n], vec![0u32; n]),
            Tensor::u32(vec![n], (0..n as u32).collect()),
        ];
        let mut st2 = Store::default();
        let want2 = run_kept(&gb, std::slice::from_ref(&kn2), &mut st2, 0, &ins2).unwrap();
        let dev2 = live_cuda_device(
            &settings,
            &kept::PAGED16,
            pins_with(BF16_FORM, BF16_FORM),
            Compute::Bf16,
        );
        let plan2 = lower(&gb, 0, &sz, &dev2).unwrap();
        assert_eq!(
            has_step(&plan2, "fast_qsa_dense_attend"),
            expect_dense,
            "ctx={ctx} expect_dense={expect_dense}"
        );
        let mut runner2 = open(plan2.clone(), &settings).unwrap();
        upload_reversed_tables(runner2.as_mut(), &plan2);
        runner2.load(0, kn2.view()).unwrap();
        let views2: Vec<_> = ins2.iter().map(Tensor::view).collect();
        let got2 = runner2.run(&views2).unwrap();
        let diff2 = max_abs_diff(got2[0].floats().unwrap(), want2[0].floats().unwrap());
        assert!(diff2 < 3.0e-2, "boundary ctx={ctx} diff={diff2}");
    }
}

fn upload_identity_tables(runner: &mut dyn tessera_run::Run, plan: &tessera_lower::Plan) {
    for slot in [plan.table, plan.index_table].into_iter().flatten() {
        let pages: Vec<u8> = (0..slot.len as u32).flat_map(u32::to_le_bytes).collect();
        runner.held_mut().upload(slot, &pages).unwrap();
    }
}

#[test]
fn qsa_dense_incremental() {
    let Some(settings) = cuda_settings() else {
        return;
    };
    let cfg = qsa_cfg(4, 64);
    let g = ragged_qsa_graph(RaggedSpec {
        seqs: 1,
        ctx: 96,
        rows: 32,
        heads: 12,
        kv_heads: 1,
        cfg,
        ..Default::default()
    });
    let mut rng = Noise(808);
    let kn = draw_scaled(vec![16], 0.5, &mut rng);
    let make_step = |start: u32, len: usize, rng: &mut Noise| {
        vec![
            draw_scaled(vec![len, 2, 16], 0.5, rng),
            draw_scaled(vec![len, 16], 0.5, rng),
            draw_scaled(vec![len, 12, 256], 0.35, rng),
            draw_scaled(vec![len, 1, 256], 0.35, rng),
            draw_scaled(vec![len, 1, 256], 0.35, rng),
            Tensor::u32(vec![len], vec![0u32; len]),
            Tensor::u32(vec![len], (start..start + len as u32).collect()),
        ]
    };
    let a1 = make_step(0, 32, &mut rng);
    let a2 = make_step(32, 32, &mut rng);
    let a3 = make_step(64, 32, &mut rng);
    let mut st = Store::default();
    let wa1 = run_kept(&g, std::slice::from_ref(&kn), &mut st, 0, &a1).unwrap();
    let wa2 = run_kept(&g, std::slice::from_ref(&kn), &mut st, 0, &a2).unwrap();
    let wa3 = run_kept(&g, std::slice::from_ref(&kn), &mut st, 0, &a3).unwrap();

    for layout in [kept::DENSE, &kept::PAGED16 as &'static dyn Layout] {
        let dev = live_cuda_device(
            &settings,
            layout,
            pins_with(BF16_FORM, BF16_FORM),
            Compute::Bf16,
        );
        let plan_dense = lower(&g, 0, &[(Seqs, 1), (Context, 64), (Rows, 32)], &dev).unwrap();
        let plan_sparse = lower(&g, 0, &[(Seqs, 1), (Context, 96), (Rows, 32)], &dev).unwrap();
        assert!(has_step(&plan_dense, "fast_qsa_dense_attend"));
        assert!(!has_step(&plan_sparse, "fast_qsa_dense_attend"));
        assert!(
            plan_sparse
                .steps
                .iter()
                .any(|s| s.kernel.name().contains("qsa")),
            "expected sparse QSA on ctx=96 > picks=67"
        );
        let mut runner = open(plan_dense.clone(), &settings).unwrap();
        upload_identity_tables(runner.as_mut(), &plan_dense);
        runner.load(0, kn.view()).unwrap();
        let va1: Vec<_> = a1.iter().map(Tensor::view).collect();
        let va2: Vec<_> = a2.iter().map(Tensor::view).collect();
        let va3: Vec<_> = a3.iter().map(Tensor::view).collect();
        let ga1 = runner.run(&va1).unwrap();
        let ga2 = runner.run(&va2).unwrap();
        // Switch to sparse QSA sharing kept idx/K/V caches.
        runner.replan(&plan_sparse).unwrap();
        upload_identity_tables(runner.as_mut(), &plan_sparse);
        let ga3 = runner.run(&va3).unwrap();
        let d1 = max_abs_diff(ga1[0].floats().unwrap(), wa1[0].floats().unwrap());
        let d2 = max_abs_diff(ga2[0].floats().unwrap(), wa2[0].floats().unwrap());
        let d3 = max_abs_diff(ga3[0].floats().unwrap(), wa3[0].floats().unwrap());
        let cos3 = cosine_f32(ga3[0].floats().unwrap(), wa3[0].floats().unwrap());
        assert!(d1 < 2.5e-2, "layout={} step 1 diff={d1}", layout.name());
        assert!(d2 < 2.5e-2, "layout={} step 2 diff={d2}", layout.name());
        assert!(
            d3 < 3.5e-2 && cos3 > 0.995,
            "layout={} sparse handoff diff={d3} cos={cos3}",
            layout.name(),
        );
    }
}
