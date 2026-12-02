//! CUDA FP8 listed GQA-256 kernel parity and edge-case tests.

use tessera_attention as _;
use tessera_cuda_attention as _;

use tessera_device::Backend;
use tessera_gpukit::platform::{Asked, Platform};
use tessera_graph::DimName::{Context, HeadDim, Heads, KvHeads, Picks, Rows, Seqs};
use tessera_graph::{DType, Dim, EntryKind, Graph, Mask, PathSeg, Port, Role, TensorType};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM};
use tessera_lower::{Compute, Device, Limits, Pins, Source, kept, lower};
use tessera_run::{Backed, HostPool, open};
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, fill};
use tessera_trace::Model;

const SKIP: u32 = u32::MAX;
const SCALE: f32 = 1.0 / 16.0;
const TIER_HOST_BIT: u32 = 1 << 30;

fn ragged_graph(
    seqs: u64,
    ctx: u64,
    rows: u64,
    heads: u64,
    kv_heads: u64,
    picks: u64,
    with_sinks: bool,
) -> Graph {
    let m = Model::new(vec![
        Dim::fixed(HeadDim, 256),
        Dim::fixed(Heads, heads),
        Dim::fixed(KvHeads, kv_heads),
        Dim::fixed(Picks, picks),
        Dim::bounded(Seqs, seqs),
        Dim::bounded(Context, ctx),
        Dim::bounded(Rows, rows),
    ]);
    let kv_ty = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
    let (kk, vk) = (m.kept(kv_ty.clone()), m.kept(kv_ty));
    let mk_port = |role, shape: tessera_graph::Shape, dtype| Port {
        role,
        ty: TensorType::new(shape, dtype),
    };
    let [q, k, v, ids, slots, pos] = m.entry(
        EntryKind::Step,
        [
            mk_port(Role::Tokens, [Rows, Heads, HeadDim].into(), DType::F32),
            mk_port(Role::Tokens, [Rows, KvHeads, HeadDim].into(), DType::F32),
            mk_port(Role::Tokens, [Rows, KvHeads, HeadDim].into(), DType::F32),
            mk_port(Role::Keys, [Rows, Picks].into(), DType::U32),
            mk_port(Role::Slots, [Rows].into(), DType::U32),
            mk_port(Role::Positions, [Rows].into(), DType::U32),
        ],
    );
    let (ka, va) = (k.append(&kk, [&slots, &pos]), v.append(&vk, [&slots, &pos]));
    let (qkv, meta) = ([&q, &ka, &va], [&slots, &pos]);
    let out = match with_sinks {
        true => {
            let s = m.weight(
                &[PathSeg::Field("sinks".into())],
                TensorType::new([Heads], DType::F32),
            );
            m.attend_rows_sinks(Mask::Causal, SCALE, qkv, meta, Some(&ids), &s)
        }
        false => m.attend_rows(Mask::Causal, SCALE, qkv, meta, Some(&ids)),
    };
    m.finish([(Role::Tokens, &out)])
}

fn cuda_dev(arch: &str) -> Device {
    let mut lim = Limits::assumed();
    lim.group_bytes = 96 * 1024;
    Device::default()
        .on(Platform::new(Asked {
            backend: "cuda",
            arch: arch.into(),
            name: arch.into(),
            driver: String::new(),
            limits: lim,
            units: 48,
            bandwidth: 273e9,
            integrated: true,
            memory: 128 << 30,
        }))
        .with_compute(Compute::Bf16)
}

fn assert_close(label: &str, got: &[f32], want: &[f32], tol: f32) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    let (mut worst, mut at) = (0.0f32, 0usize);
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!(
            g.is_finite() && w.is_finite(),
            "{label}: non-finite at {i}: got={g} want={w}"
        );
        let d = (g - w).abs();
        if d > worst {
            (worst, at) = (d, i);
        }
    }
    assert!(
        worst <= tol,
        "{label}: max_abs={worst:.5} > tol={tol} at {at} (got={} want={})",
        got[at],
        want[at]
    );
}

fn pack_feeds(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    ids: Vec<u32>,
    slots: Vec<u32>,
    positions: Vec<u32>,
    picks: usize,
) -> [Tensor; 6] {
    let rows = slots.len();
    [
        q,
        k,
        v,
        Tensor::u32(vec![rows, picks], ids),
        Tensor::u32(vec![rows], slots),
        Tensor::u32(vec![rows], positions),
    ]
}

fn find_entry(plan: &tessera_lower::Plan, kernel: &str) -> (&'static str, Option<u64>) {
    let step = plan
        .steps
        .iter()
        .find(|s| s.kernel.name() == kernel)
        .unwrap_or_else(|| panic!("missing kernel {kernel}"));
    let Source::Fixed { entry, .. } = step.kernel.source() else {
        panic!("expected fixed source for {kernel}");
    };
    (entry, step.kernel.load_key())
}

fn upload_pages(runner: &mut dyn tessera_run::Run, plan: &tessera_lower::Plan, pages: &[u32]) {
    let bytes: Vec<u8> = pages.iter().copied().flat_map(u32::to_le_bytes).collect();
    for slot in [plan.table, plan.index_table].into_iter().flatten() {
        runner.held_mut().upload(slot, &bytes).unwrap();
    }
}

#[test]
fn gqa256_fp8_io_variants() {
    // Distinct entry names and load_keys across all 4 I/O combos.
    let mut entries = Vec::new();
    let mut keys = Vec::new();
    let combos = [
        (DType::F32, F32_FORM, 1, "tessera_gqa256_attend_fp8"),
        (DType::Bf16, F32_FORM, 1, "bf16x_tessera_gqa256_attend_fp8"),
        (DType::F32, BF16_FORM, 1, "bf16y_tessera_gqa256_attend_fp8"),
        (
            DType::Bf16,
            BF16_FORM,
            1,
            "bf16xy_tessera_gqa256_attend_fp8",
        ),
        (DType::Bf16, BF16_FORM, 2, "bf16x_tessera_gqa256_attend_fp8"),
    ];
    for (q_dt, y_form, splits, want_entry) in combos {
        let mut g = ragged_graph(1, 64, 4, 24, 2, 64, false);
        g.entries[0].inputs[0].ty.dtype = q_dt;
        g.nodes[0].ty.dtype = q_dt;
        let mut dev = cuda_dev("sm_121").pinned(Pins::default().kept(FP8_FORM).outputs(y_form));
        dev.knobs
            .parse(&format!("fast_gqa256_attend:splits={splits}"))
            .unwrap();
        let dims = [(Seqs, 1), (Context, 64), (Rows, 4)];
        let plan = lower(&g, 0, &dims, &dev).unwrap();
        let (entry, key) = find_entry(&plan, "fast_gqa256_attend");
        assert_eq!(entry, want_entry);
        if splits == 1 {
            entries.push(entry);
            keys.push(key.unwrap());
        } else {
            let (re, _) = find_entry(&plan, "fast_gqa256_reduce");
            assert_eq!(re, "bf16_tessera_gqa256_reduce");
        }
    }
    entries.sort_unstable();
    entries.dedup();
    keys.sort_unstable();
    keys.dedup();
    assert_eq!(entries.len(), 4);
    assert_eq!(keys.len(), 4);

    // Live CUDA parity across all 4 I/O variants.
    let (ctx, rows, picks) = (64usize, 16usize, 64usize);
    let sizes = [(Seqs, 1), (Context, ctx as u64), (Rows, rows as u64)];
    let g_ref = ragged_graph(1, ctx as u64, rows as u64, 24, 2, picks as u64, false);
    let mut noise = Noise(701);
    let q_t = fill(&g_ref, &g_ref.entries[0].inputs[0].ty, &sizes, &mut noise).unwrap();
    let k_t = fill(&g_ref, &g_ref.entries[0].inputs[1].ty, &sizes, &mut noise).unwrap();
    let v_t = fill(&g_ref, &g_ref.entries[0].inputs[2].ty, &sizes, &mut noise).unwrap();
    let slots: Vec<u32> = vec![0; rows];
    let positions: Vec<u32> = (0..rows as u32).collect();
    let mut ids = vec![SKIP; rows * picks];
    for r in 0..rows {
        for i in 0..=r {
            ids[r * picks + i] = ((i * 5 + r) % (r + 1)) as u32;
        }
    }
    let q_bf16_bytes: Vec<u8> = q_t
        .floats()
        .unwrap()
        .iter()
        .flat_map(|&v| {
            let b = v.to_bits();
            let r = b.wrapping_add(0x7fff + ((b >> 16) & 1));
            ((r >> 16) as u16).to_le_bytes()
        })
        .collect();
    let q_bf16 = Tensor::from_bytes(vec![rows, 24, 256], DType::Bf16, &q_bf16_bytes);
    let feeds = pack_feeds(q_t, k_t, v_t, ids, slots, positions, picks);
    let want = run_kept(&g_ref, &[], &mut Store::default(), 0, &feeds).unwrap();
    let expected = want[0].floats().unwrap();
    let views_f32: Vec<_> = feeds.iter().map(Tensor::view).collect();
    let mut views_bf16 = views_f32.clone();
    views_bf16[0] = q_bf16.view();

    for settings in runs() {
        if settings.gpu() != Some(Backend::Cuda) {
            continue;
        }
        for (q_form, y_form, splits, want_entry) in [
            (F32_FORM, F32_FORM, 1, "tessera_gqa256_attend_fp8"),
            (BF16_FORM, F32_FORM, 1, "bf16x_tessera_gqa256_attend_fp8"),
            (F32_FORM, BF16_FORM, 1, "bf16y_tessera_gqa256_attend_fp8"),
            (BF16_FORM, BF16_FORM, 1, "bf16xy_tessera_gqa256_attend_fp8"),
            (BF16_FORM, BF16_FORM, 2, "bf16x_tessera_gqa256_attend_fp8"),
        ] {
            let mut g = g_ref.clone();
            let use_bf16_q = q_form.name() == "bf16";
            if use_bf16_q {
                g.entries[0].inputs[0].ty.dtype = DType::Bf16;
                g.nodes[0].ty.dtype = DType::Bf16;
            }
            let pins = Pins::default().kept(FP8_FORM).outputs(y_form);
            let mut dev = Device::guess(&settings)
                .pinned(pins)
                .with_compute(Compute::Bf16);
            dev.knobs
                .parse(&format!("fast_gqa256_attend:splits={splits}"))
                .unwrap();
            let plan = lower(&g, 0, &sizes, &dev).unwrap();
            let (entry, _) = find_entry(&plan, "fast_gqa256_attend");
            assert_eq!(entry, want_entry);
            let views = if use_bf16_q { &views_bf16 } else { &views_f32 };
            let got = open(plan, &settings).unwrap().run(views).unwrap();
            let got_f32 = got[0].view().to_f32().unwrap();
            assert_close(
                &format!("{want_entry} splits={splits}"),
                &got_f32,
                expected,
                4.0e-2,
            );
        }
    }
}

fn snap_fp8(t: Tensor) -> Tensor {
    let shape = t.shape.clone();
    let vals: Vec<f32> = t
        .floats()
        .unwrap()
        .iter()
        .map(|&x| (x.clamp(-3.0, 3.0) * 4.0).round() * 0.25)
        .collect();
    Tensor::f32(shape, vals)
}

#[test]
fn gqa256_fp8_picks_holes() {
    // Non-multiple-of-32 picks, interior holes, empty tiles, empty rows.
    for (picks, splits) in [
        (1usize, 1usize),
        (17, 1),
        (33, 1),
        (33, 2),
        (65, 1),
        (65, 3),
    ] {
        let (ctx, rows) = (96usize, 16usize);
        let sizes = [(Seqs, 1), (Context, ctx as u64), (Rows, rows as u64)];
        let g = ragged_graph(1, ctx as u64, rows as u64, 24, 2, picks as u64, false);
        let mut noise = Noise(811 + picks as u64 * 13 + splits as u64);
        let q_t = fill(&g, &g.entries[0].inputs[0].ty, &sizes, &mut noise).unwrap();
        let k_t = snap_fp8(fill(&g, &g.entries[0].inputs[1].ty, &sizes, &mut noise).unwrap());
        let v_t = snap_fp8(fill(&g, &g.entries[0].inputs[2].ty, &sizes, &mut noise).unwrap());
        let slots = vec![0u32; rows];
        let positions: Vec<u32> = (0..rows as u32).collect();
        let mut ids = vec![SKIP; rows * picks];
        for (r, &pos) in positions.iter().enumerate() {
            let row = &mut ids[r * picks..(r + 1) * picks];
            if r == rows - 1 {
                continue;
            }
            if picks >= 65 && r == 4 {
                // Empty leading and middle tiles, valid trailing tail.
                row[64] = pos;
                continue;
            }
            if picks >= 33 && r == 5 {
                // Empty first tile, scattered hits in second tile.
                row[32] = 0;
                continue;
            }
            for (i, dst) in row.iter_mut().enumerate() {
                if (i + r) % 3 == 0 {
                    *dst = ((pos as usize + i * 7) % (pos as usize + 1)) as u32;
                }
            }
        }
        let feeds = pack_feeds(q_t, k_t, v_t, ids, slots, positions, picks);
        let want = run_kept(&g, &[], &mut Store::default(), 0, &feeds).unwrap();
        let expected = want[0].floats().unwrap();
        let views: Vec<_> = feeds.iter().map(Tensor::view).collect();

        for settings in runs() {
            if settings.gpu() != Some(Backend::Cuda) {
                continue;
            }
            let pins = Pins::all(BF16_FORM).kept(FP8_FORM);
            let mut dev = Device::guess(&settings)
                .pinned(pins)
                .with_compute(Compute::Bf16);
            dev.knobs
                .parse(&format!("fast_gqa256_attend:splits={splits}"))
                .unwrap();
            let plan = lower(&g, 0, &sizes, &dev).unwrap();
            assert!(
                plan.steps
                    .iter()
                    .any(|s| s.kernel.name() == "fast_gqa256_attend")
            );
            let got = open(plan, &settings).unwrap().run(&views).unwrap();
            assert_close(
                &format!("picks={picks} splits={splits}"),
                got[0].floats().unwrap(),
                expected,
                1.0e-2,
            );
        }
    }
}

#[test]
fn gqa256_fp8_sinks_splitk() {
    // Sinks across direct and split-K with empty splits.
    let mut sinks_data = vec![0.25f32; 24];
    sinks_data[0] = f32::NEG_INFINITY;
    sinks_data[7] = -1.5;
    sinks_data[15] = 2.0;
    sinks_data[23] = f32::NEG_INFINITY;
    let w_sink = Tensor::f32(vec![24], sinks_data);
    let z1 = |h, val| Tensor::f32(vec![1, h, 256], vec![val; h * 256]);

    for (picks, splits) in [(33usize, 1usize), (33, 2), (64, 2)] {
        let g = ragged_graph(1, 64, 1, 24, 2, picks as u64, true);
        let sizes = [(Seqs, 1), (Context, 64), (Rows, 1)];
        // Call 0: split 0 non-empty, split 1 empty.
        let mut ids0 = vec![SKIP; picks];
        ids0[0] = 0;
        // Call 1: empty split 0 checks stale partials.
        let mut ids1 = vec![SKIP; picks];
        ids1[32] = 0;
        // Call 2: both splits non-empty.
        let mut ids2 = vec![SKIP; picks];
        ids2[1] = 0;
        ids2[32] = 1;
        // Call 3: both splits empty.
        let ids3 = vec![SKIP; picks];

        let calls = [
            (0u32, 2.0f32, ids0),
            (1u32, 3.0f32, ids1),
            (2u32, 1.5f32, ids2),
            (3u32, 4.0f32, ids3),
        ];
        let mut store = Store::default();
        let mut ref_outs = Vec::new();
        let mut feed_sets = Vec::new();
        for (pos, vval, ids) in calls {
            let f = vec![
                z1(24, 0.25),
                z1(2, 0.125),
                z1(2, vval),
                Tensor::u32(vec![1, picks], ids),
                Tensor::u32(vec![1], vec![0]),
                Tensor::u32(vec![1], vec![pos]),
            ];
            let out = run_kept(&g, std::slice::from_ref(&w_sink), &mut store, 0, &f).unwrap();
            ref_outs.push(out);
            feed_sets.push(f);
        }

        for settings in runs() {
            if settings.gpu() != Some(Backend::Cuda) {
                continue;
            }
            let pins = Pins::all(F32_FORM).kept(FP8_FORM);
            let mut dev = Device::guess(&settings)
                .pinned(pins)
                .with_compute(Compute::Bf16);
            dev.knobs
                .parse(&format!("fast_gqa256_attend:splits={splits}"))
                .unwrap();
            let plan = lower(&g, 0, &sizes, &dev).unwrap();
            if splits > 1 {
                assert!(
                    plan.steps
                        .iter()
                        .any(|s| s.kernel.name() == "fast_gqa256_reduce")
                );
            }
            let mut runner = open(plan, &settings).unwrap();
            runner.load(0, w_sink.view()).unwrap();
            for (ci, (feeds, want)) in feed_sets.iter().zip(&ref_outs).enumerate() {
                let views: Vec<_> = feeds.iter().map(Tensor::view).collect();
                let got = runner.run(&views).unwrap();
                assert_close(
                    &format!("sinks picks={picks} splits={splits} call={ci}"),
                    got[0].floats().unwrap(),
                    want[0].floats().unwrap(),
                    3.0e-2,
                );
            }
        }
    }
}

#[test]
fn gqa256_fp8_range_nan() {
    // Extreme BF16 query dynamic range and NaN score propagation.
    let g = ragged_graph(1, 64, 1, 24, 2, 32, false);
    let sizes = [(Seqs, 1), (Context, 64), (Rows, 1)];
    let mut q_vec = vec![0.0f32; 24 * 256];
    let mut k_vec = vec![0.0f32; 2 * 256];
    let v_vec = vec![3.0f32; 2 * 256];
    for h in 0..24 {
        q_vec[h * 256] = 1.0e10;
        q_vec[h * 256 + 1] = 1.0;
    }
    for kh in 0..2 {
        k_vec[kh * 256 + 1] = 1.0;
    }
    let mut ids = vec![SKIP; 32];
    ids[0] = 0;
    let feeds_range = vec![
        Tensor::f32(vec![1, 24, 256], q_vec.clone()),
        Tensor::f32(vec![1, 2, 256], k_vec.clone()),
        Tensor::f32(vec![1, 2, 256], v_vec.clone()),
        Tensor::u32(vec![1, 32], ids.clone()),
        Tensor::u32(vec![1], vec![0]),
        Tensor::u32(vec![1], vec![0]),
    ];
    let exp_range = run_kept(&g, &[], &mut Store::default(), 0, &feeds_range).unwrap();
    let views_range: Vec<_> = feeds_range.iter().map(Tensor::view).collect();

    // Inject NaN on head 5 only.
    let mut q_nan = q_vec;
    q_nan[5 * 256 + 1] = f32::NAN;
    let feeds_nan = [
        Tensor::f32(vec![1, 24, 256], q_nan),
        Tensor::f32(vec![1, 2, 256], k_vec),
        Tensor::f32(vec![1, 2, 256], v_vec),
        Tensor::u32(vec![1, 32], ids),
        Tensor::u32(vec![1], vec![0]),
        Tensor::u32(vec![1], vec![0]),
    ];
    let views_nan: Vec<_> = feeds_nan.iter().map(Tensor::view).collect();

    for settings in runs() {
        if settings.gpu() != Some(Backend::Cuda) {
            continue;
        }
        let dev = Device::guess(&settings)
            .pinned(Pins::all(F32_FORM).kept(FP8_FORM))
            .with_compute(Compute::Bf16);
        let plan = lower(&g, 0, &sizes, &dev).unwrap();
        let got_r = open(plan.clone(), &settings)
            .unwrap()
            .run(&views_range)
            .unwrap();
        assert_close(
            "extreme range",
            got_r[0].floats().unwrap(),
            exp_range[0].floats().unwrap(),
            1.0e-2,
        );

        let got_n = open(plan, &settings).unwrap().run(&views_nan).unwrap();
        let out = got_n[0].floats().unwrap();
        assert!(
            out[5 * 256..6 * 256].iter().all(|v| v.is_nan()),
            "head 5 with NaN Q must produce NaN"
        );
        assert!(
            out[0..256].iter().all(|v| (*v - 3.0).abs() <= 1.0e-2),
            "head 0 without NaN must remain 3.0"
        );
    }
}

#[test]
fn gqa256_fp8_layouts_host() {
    // RING, DENSE, PAGED16, and mixed TIER_HOST + VRAM tile parity.
    let (ctx, rows, picks) = (64usize, 32usize, 32usize);
    let sizes = [(Seqs, 1), (Context, ctx as u64), (Rows, rows as u64)];
    let g = ragged_graph(1, ctx as u64, rows as u64, 24, 2, picks as u64, false);
    let mut noise = Noise(919);
    let q_t = fill(&g, &g.entries[0].inputs[0].ty, &sizes, &mut noise).unwrap();
    let k_t = fill(&g, &g.entries[0].inputs[1].ty, &sizes, &mut noise).unwrap();
    let v_t = fill(&g, &g.entries[0].inputs[2].ty, &sizes, &mut noise).unwrap();
    let slots = vec![0u32; rows];
    let positions: Vec<u32> = (0..rows as u32).collect();
    let mut ids = vec![SKIP; rows * picks];
    for r in 0..rows {
        for i in 0..=r {
            ids[r * picks + i] = i as u32;
        }
    }
    let feeds = pack_feeds(q_t, k_t, v_t, ids, slots, positions, picks);
    let want = run_kept(&g, &[], &mut Store::default(), 0, &feeds).unwrap();
    let expected = want[0].floats().unwrap();
    let views: Vec<_> = feeds.iter().map(Tensor::view).collect();

    for settings in runs() {
        if settings.gpu() != Some(Backend::Cuda) {
            continue;
        }
        for (label, layout) in [
            ("dense", kept::DENSE),
            ("ring", kept::RING),
            ("paged16", &kept::PAGED16),
        ] {
            let mut dev = Device::guess(&settings)
                .pinned(Pins::all(BF16_FORM).kept(FP8_FORM))
                .with_compute(Compute::Bf16);
            dev.kept = layout;
            let plan = lower(&g, 0, &sizes, &dev).unwrap();
            let mut runner = open(plan.clone(), &settings).unwrap();
            if label == "paged16" {
                let len = plan.table.unwrap().len;
                let rev: Vec<u32> = (0..len as u32).rev().collect();
                upload_pages(runner.as_mut(), &plan, &rev);
            }
            let got = runner.run(&views).unwrap();
            assert_close(label, got[0].floats().unwrap(), expected, 4.0e-2);
        }

        // Mixed TIER_HOST (page 0 zeroed, VRAM poisoned) + VRAM (page 1).
        let g_host = ragged_graph(1, 32, 1, 24, 2, 32, false);
        let h_sizes = [(Seqs, 1), (Context, 32), (Rows, 1)];
        let mut dev = Device::guess(&settings)
            .pinned(Pins::all(F32_FORM).kept(FP8_FORM))
            .with_compute(Compute::Bf16);
        dev.kept = &kept::PAGED16;
        let plan = lower(&g_host, 0, &h_sizes, &dev).unwrap();
        let mut runner = open(plan.clone(), &settings).unwrap();
        let pool = runner.open_host_kv(2, 16, Backed::Lead).unwrap();
        if pool == HostPool::None {
            continue;
        }
        // Populate VRAM page 0 with poisoned K and V.
        let z1 = |h, val| Tensor::f32(vec![1, h, 256], vec![val; h * 256]);
        upload_pages(runner.as_mut(), &plan, &[0, 1]);
        let mut ids_p0 = vec![SKIP; 32];
        ids_p0[0] = 0;
        let f_poison = [
            z1(24, 1.0),
            z1(2, 4.0),
            z1(2, 8.0),
            Tensor::u32(vec![1, 32], ids_p0),
            Tensor::u32(vec![1], vec![0]),
            Tensor::u32(vec![1], vec![0]),
        ];
        let v_poison: Vec<_> = f_poison.iter().map(Tensor::view).collect();
        runner.run(&v_poison).unwrap();

        // Remap page 0 to zeroed host tier.
        upload_pages(runner.as_mut(), &plan, &[TIER_HOST_BIT, 1]);
        let mut ids_mix = vec![SKIP; 32];
        ids_mix[0] = 0;
        ids_mix[1] = 16;
        let f_mix = [
            z1(24, 1.0),
            z1(2, 0.0),
            z1(2, 2.0),
            Tensor::u32(vec![1, 32], ids_mix),
            Tensor::u32(vec![1], vec![0]),
            Tensor::u32(vec![1], vec![16]),
        ];
        let v_mix: Vec<_> = f_mix.iter().map(Tensor::view).collect();
        let got = runner.run(&v_mix).unwrap();
        let out = got[0].floats().unwrap();
        assert_close(
            "tier_host mixed tile",
            out,
            &vec![1.0f32; out.len()],
            1.0e-2,
        );
    }
}
