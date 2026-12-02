//! Live CUDA parity tests for multi-row shared-KV GQA-128 attention.

use tessera_attention as _;
use tessera_cuda_attention as _;

use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::Platform;
use tessera_graph::DimName::{Context, HeadDim, Heads, KvHeads, Rows, Seqs};
use tessera_graph::{DType, Dim, EntryKind, Graph, Mask, Port, Role, TensorType};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, Load as Stored};
use tessera_lower::{Compute, Device, Pins, Settings, Source, Step, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::Model;

fn gqa_graph(seqs: u64, ctx: u64, max_rows: u64, heads: u64, kv_heads: u64, mask: Mask) -> Graph {
    let m = Model::new(vec![
        Dim::fixed(Seqs, seqs),
        Dim::bounded(Context, ctx),
        Dim::bounded(Rows, max_rows),
        Dim::fixed(Heads, heads),
        Dim::fixed(KvHeads, kv_heads),
        Dim::fixed(HeadDim, 128),
    ]);
    let tok = |dims: [tessera_graph::DimName; 3]| Port {
        role: Role::Tokens,
        ty: TensorType::new(dims, DType::F32),
    };
    let ids = |role| Port {
        role,
        ty: TensorType::new([Rows], DType::U32),
    };
    let kept_ty = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
    let (kk, vk) = (m.kept(kept_ty.clone()), m.kept(kept_ty));
    let ports = [
        tok([Rows, Heads, HeadDim]),
        tok([Rows, KvHeads, HeadDim]),
        tok([Rows, KvHeads, HeadDim]),
        ids(Role::Slots),
        ids(Role::Positions),
        ids(Role::Positions),
    ];
    let [q, k, v, sl, kv_pos, att_pos] = m.entry(EntryKind::Step, ports);
    let (ka, va) = (k.append(&kk, [&sl, &kv_pos]), v.append(&vk, [&sl, &kv_pos]));
    let out = m.attend_rows(
        mask,
        (128.0f32).sqrt().recip(),
        [&q, &ka, &va],
        [&sl, &att_pos],
        None,
    );
    m.finish([(Role::Logits, &out)])
}

fn cuda_live() -> Option<(Settings, Platform)> {
    if picked() != Some(Backend::Cuda) {
        return None;
    }
    let settings = runs()
        .into_iter()
        .find(|s| s.gpu() == Some(Backend::Cuda))?;
    let probe = lower(
        &gqa_graph(1, 64, 8, 16, 4, Mask::Causal),
        0,
        &[(Context, 64), (Rows, 1)],
        &Device::guess(&settings),
    )
    .unwrap();
    let platform = open(probe, &settings).unwrap().platform();
    platform.bf16_tile()?;
    Some((settings, platform))
}

fn fixed_entries(steps: &[Step]) -> Vec<&'static str> {
    steps
        .iter()
        .filter_map(|s| match s.kernel.source() {
            Source::Fixed { entry, .. } => Some(entry),
            Source::Made(_) => None,
        })
        .collect()
}

fn draw_quant(shape: Vec<usize>, scale: f32, form: &dyn Stored, rng: &mut Noise) -> Tensor {
    let n: usize = shape.iter().product();
    let raw: Vec<f32> = (0..n).map(|_| rng.draw() * scale).collect();
    if form.name() == "f32" {
        return Tensor::f32(shape, raw);
    }
    let packed = form.pack(&raw);
    Tensor::f32(shape, form.unpack_all(&packed))
}

#[test]
fn gqa_multirow_parity() {
    let Some((settings, platform)) = cuda_live() else {
        return;
    };
    let (seqs, ctx, rows, heads, kv_heads) = (2usize, 256usize, 8usize, 32usize, 8usize);
    let mut rng = Noise(98765);

    for (mask, bidir_block) in [(Mask::Back(63), true), (Mask::Causal, false)] {
        let g = gqa_graph(
            seqs as u64,
            ctx as u64,
            16,
            heads as u64,
            kv_heads as u64,
            mask,
        );
        for (kv_form, io_bf16, want_entry, tol) in [
            (BF16_FORM, false, "tessera_gqa_attend_bf16", 6e-3f32),
            (BF16_FORM, true, "tessera_gqa_attend_bf16", 6e-3f32),
            (FP8_FORM, false, "tessera_gqa_attend_fp8", 6e-3f32),
            (F32_FORM, false, "tessera_gqa_attend_f32", 6e-3f32),
        ] {
            for splits in [1usize, 4usize] {
                let pins = if io_bf16 {
                    Pins::all(BF16_FORM).kept(kv_form)
                } else {
                    Pins::default().kept(kv_form)
                };
                let mut dev = Device::guess(&settings)
                    .on(platform.clone())
                    .with_compute(Compute::Bf16)
                    .pinned(pins);
                dev.knobs
                    .parse(&format!("fast_gqa_attend:splits={splits}"))
                    .unwrap();
                let plan =
                    lower(&g, 0, &[(Context, ctx as u64), (Rows, rows as u64)], &dev).unwrap();
                let entries = fixed_entries(&plan.steps);
                assert!(
                    entries.contains(&want_entry),
                    "expected {want_entry} in {entries:?} (mask={mask:?} splits={splits})"
                );
                let mut runner = open(plan, &settings).unwrap();
                let mut store = Store::default();
                let q_form: &dyn Stored = if io_bf16 { BF16_FORM } else { F32_FORM };

                for step in 0..12u32 {
                    let base = step * rows as u32;
                    let kv_pos: Vec<u32> = (0..rows as u32).map(|r| base + r).collect();
                    let att_pos = if bidir_block {
                        vec![base + rows as u32 - 1; rows]
                    } else {
                        kv_pos.clone()
                    };
                    let inputs = vec![
                        draw_quant(vec![rows, heads, 128], 1.2, q_form, &mut rng),
                        draw_quant(vec![rows, kv_heads, 128], 1.2, kv_form, &mut rng),
                        draw_quant(vec![rows, kv_heads, 128], 1.2, kv_form, &mut rng),
                        Tensor::u32(vec![rows], vec![0u32; rows]),
                        Tensor::u32(vec![rows], kv_pos),
                        Tensor::u32(vec![rows], att_pos),
                    ];
                    let want = run_kept(&g, &[], &mut store, 0, &inputs).unwrap();
                    let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
                    let got = runner.run(&views).unwrap().remove(0);
                    let (got_f, want_f) = (got.floats().unwrap(), want[0].floats().unwrap());
                    let (cos, diff) = (cosine_f32(got_f, want_f), max_abs_diff(got_f, want_f));
                    assert!(
                        cos > 0.9998 && diff < tol,
                        "parity fail step={step} kv={} io_bf16={io_bf16} splits={splits} mask={mask:?}: cos={cos} diff={diff}",
                        kv_form.name()
                    );
                }
            }
        }
    }
}

#[test]
fn gqa_multirow_mixed_slots() {
    let Some((settings, platform)) = cuda_live() else {
        return;
    };
    let (seqs, ctx) = (2usize, 256usize);
    let mut rng = Noise(24680);

    for (heads, kv_heads, slots) in [
        (32usize, 8usize, vec![0u32, 1, 0, 1, 1, 0, 1]),
        (32, 4, vec![0, 1, 1, 0, 1]),
    ] {
        let rows = slots.len();
        let g = gqa_graph(
            seqs as u64,
            ctx as u64,
            16,
            heads as u64,
            kv_heads as u64,
            Mask::Causal,
        );
        for (kv_form, want_entry) in [
            (BF16_FORM, "tessera_gqa_attend_bf16"),
            (FP8_FORM, "tessera_gqa_attend_fp8"),
        ] {
            for splits in [1usize, 4usize] {
                let mut dev = Device::guess(&settings)
                    .on(platform.clone())
                    .with_compute(Compute::Bf16)
                    .pinned(Pins::default().kept(kv_form));
                dev.knobs
                    .parse(&format!("fast_gqa_attend:splits={splits}"))
                    .unwrap();
                let plan =
                    lower(&g, 0, &[(Context, ctx as u64), (Rows, rows as u64)], &dev).unwrap();
                let entries = fixed_entries(&plan.steps);
                assert!(entries.contains(&want_entry), "got {entries:?}");

                let mut runner = open(plan, &settings).unwrap();
                let mut store = Store::default();
                let mut next_pos = [0u32; 2];

                for step in 0..14u32 {
                    let mut kv_pos = Vec::with_capacity(rows);
                    for &s in &slots {
                        let p = next_pos[s as usize];
                        next_pos[s as usize] += 1;
                        kv_pos.push(p);
                    }
                    // Short attend_pos exercises disjoint splits within one tile.
                    let mut att_pos = kv_pos.clone();
                    if step >= 6 {
                        att_pos[1] = 2;
                    }
                    let inputs = vec![
                        draw_quant(vec![rows, heads, 128], 1.2, F32_FORM, &mut rng),
                        draw_quant(vec![rows, kv_heads, 128], 1.2, kv_form, &mut rng),
                        draw_quant(vec![rows, kv_heads, 128], 1.2, kv_form, &mut rng),
                        Tensor::u32(vec![rows], slots.clone()),
                        Tensor::u32(vec![rows], kv_pos),
                        Tensor::u32(vec![rows], att_pos),
                    ];
                    let want = run_kept(&g, &[], &mut store, 0, &inputs).unwrap();
                    let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
                    let got = runner.run(&views).unwrap().remove(0);
                    let (got_f, want_f) = (got.floats().unwrap(), want[0].floats().unwrap());
                    let (cos, diff) = (cosine_f32(got_f, want_f), max_abs_diff(got_f, want_f));
                    assert!(
                        cos > 0.9998 && diff < 6e-3,
                        "mixed-slot fail step={step} heads={heads} kv_heads={kv_heads} kv={} splits={splits}: cos={cos} diff={diff}",
                        kv_form.name()
                    );
                }
            }
        }
    }
}

#[test]
fn gqa_isolation_disjoint_back() {
    let Some((settings, platform)) = cuda_live() else {
        return;
    };

    // Causal isolation with large finite V[1] on F32/BF16 KV.
    let g_iso = gqa_graph(1, 16, 4, 16, 4, Mask::Causal);
    for (kv_form, want_entry) in [
        (F32_FORM, "tessera_gqa_attend_f32"),
        (BF16_FORM, "tessera_gqa_attend_bf16"),
    ] {
        let mut dev = Device::guess(&settings)
            .on(platform.clone())
            .with_compute(Compute::Bf16)
            .pinned(Pins::default().kept(kv_form));
        dev.knobs.parse("fast_gqa_attend:splits=1").unwrap();
        let plan = lower(&g_iso, 0, &[(Context, 16), (Rows, 2)], &dev).unwrap();
        assert!(fixed_entries(&plan.steps).contains(&want_entry));
        let mut runner = open(plan, &settings).unwrap();
        let mut v_data = vec![1.0f32; 4 * 128];
        v_data.extend(vec![100_000.0f32; 4 * 128]);
        let inputs = [
            Tensor::f32(vec![2, 16, 128], vec![0.0; 2 * 16 * 128]),
            Tensor::f32(vec![2, 4, 128], vec![0.0; 2 * 4 * 128]),
            Tensor::f32(vec![2, 4, 128], v_data),
            Tensor::u32(vec![2], vec![0, 0]),
            Tensor::u32(vec![2], vec![0, 1]),
            Tensor::u32(vec![2], vec![0, 1]),
        ];
        let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
        let got = runner.run(&views).unwrap().remove(0);
        let row0 = &got.floats().unwrap()[..16 * 128];
        assert!(
            row0.iter().all(|x| x.is_finite() && (x - 1.0).abs() < 1e-3),
            "causal isolation failed on kv={}: first={:?}",
            kv_form.name(),
            &row0[..4]
        );
    }

    // Disjoint same-slot Back windows in one multi-row tile.
    let g_back = gqa_graph(1, 256, 128, 32, 8, Mask::Back(31));
    let mut rng = Noise(13579);
    for (kv_form, want_entry) in [
        (BF16_FORM, "tessera_gqa_attend_bf16"),
        (FP8_FORM, "tessera_gqa_attend_fp8"),
    ] {
        for splits in [1usize, 4usize] {
            let mut dev = Device::guess(&settings)
                .on(platform.clone())
                .with_compute(Compute::Bf16)
                .pinned(Pins::default().kept(kv_form));
            dev.knobs
                .parse(&format!("fast_gqa_attend:splits={splits}"))
                .unwrap();
            let plan = lower(&g_back, 0, &[(Context, 256), (Rows, 2)], &dev).unwrap();
            assert!(fixed_entries(&plan.steps).contains(&want_entry));
            let mut runner = open(plan, &settings).unwrap();
            let mut store = Store::default();
            for base in (0u32..126).step_by(2) {
                let inputs = vec![
                    draw_quant(vec![2, 32, 128], 1.2, F32_FORM, &mut rng),
                    draw_quant(vec![2, 8, 128], 1.2, kv_form, &mut rng),
                    draw_quant(vec![2, 8, 128], 1.2, kv_form, &mut rng),
                    Tensor::u32(vec![2], vec![0, 0]),
                    Tensor::u32(vec![2], vec![base, base + 1]),
                    Tensor::u32(vec![2], vec![base, base + 1]),
                ];
                let _ = run_kept(&g_back, &[], &mut store, 0, &inputs).unwrap();
                let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
                let _ = runner.run(&views).unwrap();
            }
            // Query disjoint windows [9..=40] and [89..=120] on slot 0.
            let q_inputs = vec![
                draw_quant(vec![2, 32, 128], 1.2, F32_FORM, &mut rng),
                draw_quant(vec![2, 8, 128], 1.2, kv_form, &mut rng),
                draw_quant(vec![2, 8, 128], 1.2, kv_form, &mut rng),
                Tensor::u32(vec![2], vec![0, 0]),
                Tensor::u32(vec![2], vec![126, 127]),
                Tensor::u32(vec![2], vec![40, 120]),
            ];
            let want = run_kept(&g_back, &[], &mut store, 0, &q_inputs).unwrap();
            let views: Vec<_> = q_inputs.iter().map(Tensor::view).collect();
            let got = runner.run(&views).unwrap().remove(0);
            let (got_f, want_f) = (got.floats().unwrap(), want[0].floats().unwrap());
            let (cos, diff) = (cosine_f32(got_f, want_f), max_abs_diff(got_f, want_f));
            assert!(
                cos > 0.9998 && diff < 6e-3,
                "disjoint Back fail kv={} splits={splits}: cos={cos} diff={diff}",
                kv_form.name()
            );
        }
    }
}
