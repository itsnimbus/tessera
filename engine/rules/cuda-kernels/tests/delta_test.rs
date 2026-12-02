//! CUDA Gated DeltaNet decode, chunk, and WY parity checks.

use tessera_cuda_kernels as _;
use tessera_kernels as _;

use tessera_gpukit::platform::{Asked, Platform};
use tessera_graph::DimName::{HeadDim, Heads, Hidden, KvHeads, Rows, Seqs};
use tessera_graph::{Bf16, DType, Dim, EntryKind, Graph, Port, Role, TensorType};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Backend, Compute, Device, Limits, Pick, Pins, Settings, Source, lower};
use tessera_run::overrides::{Overrides, Pending};
use tessera_run::{Run, kernel_text, open, set_flattener};
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::ragged_delta;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::Model;

fn to_bf16_tensor(t: &Tensor) -> Tensor {
    let vals = t.floats().unwrap();
    let bytes: Vec<u8> = vals
        .iter()
        .copied()
        .flat_map(|v| Bf16::from(v).0.to_le_bytes())
        .collect();
    Tensor::from_bytes(t.shape.clone(), DType::Bf16, &bytes)
}

fn bf16_inputs(f32_in: &[Tensor; 7], mask: u8) -> ([Tensor; 7], [Tensor; 7]) {
    let mut ref_in = f32_in.clone();
    let mut dev_in = f32_in.clone();
    for i in 0..5 {
        if (mask & (1u8 << i)) != 0 {
            let b = to_bf16_tensor(&f32_in[i]);
            let wide = b.view().to_f32().unwrap();
            ref_in[i] = Tensor::f32(f32_in[i].shape.clone(), wide);
            dev_in[i] = b;
        }
    }
    (ref_in, dev_in)
}

fn ragged_delta_typed(
    seqs: u64,
    [heads, kv_heads, dk, dv]: [u64; 4],
    max_rows: u64,
    dtypes: [DType; 5],
) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, max_rows),
        Dim::fixed(Seqs, seqs),
        Dim::fixed(Heads, heads),
        Dim::fixed(KvHeads, kv_heads),
        Dim::fixed(HeadDim, dk),
        Dim::fixed(Hidden, dv),
    ]);
    let port = |role, ty| Port { role, ty };
    let [q, k, v, decay, rate, slots, pos] = m.entry(
        EntryKind::Step,
        [
            port(
                Role::Tokens,
                TensorType::new([Rows, KvHeads, HeadDim], dtypes[0]),
            ),
            port(
                Role::Tokens,
                TensorType::new([Rows, KvHeads, HeadDim], dtypes[1]),
            ),
            port(
                Role::Tokens,
                TensorType::new([Rows, Heads, Hidden], dtypes[2]),
            ),
            port(Role::Tokens, TensorType::new([Rows, Heads], dtypes[3])),
            port(Role::Tokens, TensorType::new([Rows, Heads], dtypes[4])),
            port(Role::Slots, TensorType::new([Rows], DType::U32)),
            port(Role::Positions, TensorType::new([Rows], DType::U32)),
        ],
    );
    let state = m.kept(TensorType::new([Seqs, Heads, HeadDim, Hidden], DType::F32));
    let out = m.delta_rows(
        1.0 / (dk as f32).sqrt(),
        &state,
        [&q, &k, &v],
        [&decay, &rate],
        [&slots, &pos],
    );
    m.finish([(Role::Logits, &out)])
}

fn make_inputs(dims: [usize; 4], slots: Vec<u32>, positions: Vec<u32>, seed: u64) -> [Tensor; 7] {
    let [heads, kv_heads, dk, dv] = dims;
    let rows = slots.len();
    let mut draws = Noise(seed);
    let mut scaled = |n: usize, s: f32| -> Vec<f32> { (0..n).map(|_| draws.draw() * s).collect() };
    let q = Tensor::f32(vec![rows, kv_heads, dk], scaled(rows * kv_heads * dk, 0.1));
    let k = Tensor::f32(vec![rows, kv_heads, dk], scaled(rows * kv_heads * dk, 0.1));
    let v = Tensor::f32(vec![rows, heads, dv], scaled(rows * heads * dv, 0.2));
    let decay = Tensor::f32(
        vec![rows, heads],
        (0..rows * heads)
            .map(|_| -0.05 - 0.15 * draws.draw().abs())
            .collect(),
    );
    let rate = Tensor::f32(
        vec![rows, heads],
        (0..rows * heads)
            .map(|_| 0.05 + 0.10 * draws.draw().abs())
            .collect(),
    );
    [
        q,
        k,
        v,
        decay,
        rate,
        Tensor::u32(vec![rows], slots),
        Tensor::u32(vec![rows], positions),
    ]
}

fn assert_close(got: &[f32], want: &[f32], max_err: f32, min_cos: f32, label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    assert!(got.iter().all(|x| x.is_finite()), "{label}: non-finite");
    let off = max_abs_diff(got, want);
    let cos = cosine_f32(got, want);
    eprintln!(
        "PARITY {label}: n={} max_abs={off:.3e} cos={cos:.7}",
        got.len()
    );
    assert!(
        off < max_err && cos > min_cos,
        "{label}: max_abs={off:.3e} (limit {max_err:.3e}), cos={cos:.7} (limit {min_cos:.7})"
    );
}

fn check_wy_case(
    g: &tessera_graph::Graph,
    dev_bf16: &Device,
    settings: &Settings,
    in_pf: &[Tensor; 7],
    in_dec: Option<&[Tensor; 7]>,
    max_err: f32,
    label: &str,
) {
    let rows = in_pf[5].len() as u64;
    let mut store = Store::default();
    let want = run_kept(g, &[], &mut store, 0, in_pf).unwrap().remove(0);
    let plan = lower(g, 0, &[(Rows, rows)], dev_bf16).unwrap();
    assert_eq!(
        entry_of(&plan.steps[0].kernel.source()),
        "cuda_delta_wy128_reg32"
    );
    let mut runner = open(plan, settings).unwrap();
    let views: Vec<_> = in_pf.iter().map(|t| t.view()).collect();
    let got = runner.run(&views).unwrap().remove(0);
    let off = max_abs_diff(got.floats().unwrap(), want.floats().unwrap());
    assert!(
        got.floats().unwrap().iter().all(|x| x.is_finite()) && off < max_err,
        "{label}: max_abs={off:.3e}"
    );
    if let Some(dec) = in_dec {
        let want_dec = run_kept(g, &[], &mut store, 0, dec).unwrap().remove(0);
        let p_dec = lower(g, 0, &[(Rows, dec[5].len() as u64)], dev_bf16).unwrap();
        assert_eq!(
            entry_of(&p_dec.steps[0].kernel.source()),
            "cuda_delta_dec128"
        );
        runner.replan(&p_dec).unwrap();
        let dv: Vec<_> = dec.iter().map(|t| t.view()).collect();
        let got_dec = runner.run(&dv).unwrap().remove(0);
        let dec_off = max_abs_diff(got_dec.floats().unwrap(), want_dec.floats().unwrap());
        assert!(
            got_dec.floats().unwrap().iter().all(|x| x.is_finite()) && dec_off < max_err,
            "{label} decode: max_abs={dec_off:.3e}"
        );
    }
}

fn entry_of(src: &Source) -> &str {
    match src {
        Source::Fixed { entry, .. } => entry,
        Source::Made(_) => "",
    }
}

fn cuda_runs() -> Vec<Settings> {
    runs()
        .into_iter()
        .filter(|s| s.backend == Pick::Gpu(Backend::Cuda))
        .collect()
}

fn cuda_plat(arch: &str, name: &str, smem_kb: usize) -> Platform {
    Platform::new(Asked {
        backend: "cuda",
        arch: arch.into(),
        name: name.into(),
        driver: String::new(),
        limits: Limits {
            group_bytes: smem_kb * 1024,
            dynamic_group_bytes: smem_kb * 1024,
            ..Limits::assumed()
        },
        units: 48,
        bandwidth: 273e9,
        integrated: arch == "sm_121",
        memory: 32 << 30,
    })
}

/// Lowering selects dec128, wy128, wy128_bf16, fallbacks, chunk64, and scoped knobs.
#[test]
fn cuda_delta_lowering() {
    let sm121 = Device::guess(&Settings::default()).on(cuda_plat("sm_121", "NVIDIA GB10", 48));
    let sm120 = Device::guess(&Settings::default()).on(cuda_plat("sm_120", "NVIDIA RTX 5090", 48));
    let g128 = ragged_delta(2, [4, 2, 128, 128], 256);
    let dev_bf16 = sm121.clone().with_compute(Compute::Bf16);

    let dec = lower(&g128, 0, &[(Rows, 4)], &dev_bf16).unwrap();
    assert_eq!(dec.steps[0].kernel.name(), "cuda_delta_rows");
    assert_eq!(entry_of(&dec.steps[0].kernel.source()), "cuda_delta_dec128");

    // 32-tok WY fits <=48 KB static shared memory.
    let wy = lower(&g128, 0, &[(Rows, 128)], &dev_bf16).unwrap();
    assert_eq!(
        entry_of(&wy.steps[0].kernel.source()),
        "cuda_delta_wy128_reg32"
    );
    assert_eq!(wy.steps[0].kernel.needs().dynamic_shared, 0);
    assert!(wy.steps[0].kernel.needs().group_bytes <= 48 * 1024);

    let exact = lower(&g128, 0, &[(Rows, 128)], &sm121).unwrap();
    assert_eq!(entry_of(&exact.steps[0].kernel.source()), "cuda_delta_128");

    // Pre-Ampere arch lacks bf16_tile even with ample shared memory.
    let no_bf16 = Device::guess(&Settings::default())
        .on(cuda_plat("sm_75", "NVIDIA T4", 48))
        .with_compute(Compute::Bf16);
    let fb_arch = lower(&g128, 0, &[(Rows, 128)], &no_bf16).unwrap();
    assert_eq!(
        entry_of(&fb_arch.steps[0].kernel.source()),
        "cuda_delta_128"
    );

    // 32 KB shared memory falls back to chunk128.
    let small_smem = Device::guess(&Settings::default())
        .on(cuda_plat("sm_121", "NVIDIA GB10", 32))
        .with_compute(Compute::Bf16);
    let fb_smem = lower(&g128, 0, &[(Rows, 128)], &small_smem).unwrap();
    assert_eq!(
        entry_of(&fb_smem.steps[0].kernel.source()),
        "cuda_delta_128"
    );

    // BF16 I/O lowering for all-BF16 and mixed pins.
    let g_bf16 = ragged_delta_typed(2, [4, 2, 128, 128], 256, [DType::Bf16; 5]);
    let full_bf16 = dev_bf16.clone().pinned(
        Pins::all(BF16_FORM)
            .activations(BF16_FORM)
            .outputs(BF16_FORM),
    );
    let wy_b = lower(&g_bf16, 0, &[(Rows, 128)], &full_bf16).unwrap();
    assert_eq!(
        entry_of(&wy_b.steps[0].kernel.source()),
        "cuda_delta_wy128_bf16"
    );
    assert_eq!(wy_b.steps[0].write.form.name(), "bf16");
    assert!(wy_b.steps[0].kernel.needs().group_bytes <= 48 * 1024);
    let dec_b = lower(&g_bf16, 0, &[(Rows, 4)], &full_bf16).unwrap();
    assert_eq!(
        entry_of(&dec_b.steps[0].kernel.source()),
        "cuda_delta_dec128_bf16"
    );
    assert_eq!(dec_b.steps[0].write.form.name(), "bf16");
    let exact_b = lower(
        &g_bf16,
        0,
        &[(Rows, 128)],
        &sm121.clone().pinned(
            Pins::all(BF16_FORM)
                .activations(BF16_FORM)
                .outputs(BF16_FORM),
        ),
    )
    .unwrap();
    assert_eq!(
        entry_of(&exact_b.steps[0].kernel.source()),
        "cuda_delta_128_bf16"
    );
    assert_eq!(exact_b.steps[0].write.form.name(), "bf16");

    // Mixed BF16 inputs with F32 output (flags = 0b01_1111).
    let wy_mix = lower(&g_bf16, 0, &[(Rows, 128)], &dev_bf16).unwrap();
    assert_eq!(
        entry_of(&wy_mix.steps[0].kernel.source()),
        "cuda_delta_wy128_bf16"
    );
    assert_eq!(wy_mix.steps[0].write.form.name(), "f32");

    let g64 = ragged_delta(2, [4, 2, 64, 64], 128);
    let k64 = lower(&g64, 0, &[(Rows, 64)], &dev_bf16).unwrap();
    assert_eq!(entry_of(&k64.steps[0].kernel.source()), "cuda_delta_64");

    // Row-scoped wy_min_rows applies inside range and leaves outside untouched.
    let mut row_wy = dev_bf16.clone();
    row_wy
        .knobs
        .parse("cuda_delta_rows:wy_min_rows=65,rows=17..64")
        .unwrap();
    let in_range = lower(&g128, 0, &[(Rows, 32)], &row_wy).unwrap();
    assert_eq!(
        entry_of(&in_range.steps[0].kernel.source()),
        "cuda_delta_128"
    );
    let out_range = lower(&g128, 0, &[(Rows, 128)], &row_wy).unwrap();
    assert_eq!(
        entry_of(&out_range.steps[0].kernel.source()),
        "cuda_delta_wy128_reg32"
    );

    // Chip-scoped wy_min_rows applies only on the matching chip.
    let mut chip_wy = dev_bf16.clone();
    chip_wy
        .knobs
        .parse("cuda_delta_rows:wy_min_rows=256,chip=sm_121")
        .unwrap();
    let hit_chip = lower(&g128, 0, &[(Rows, 128)], &chip_wy).unwrap();
    assert_eq!(
        entry_of(&hit_chip.steps[0].kernel.source()),
        "cuda_delta_128"
    );
    let mut miss_chip = sm120.with_compute(Compute::Bf16);
    miss_chip
        .knobs
        .parse("cuda_delta_rows:wy_min_rows=256,chip=sm_121")
        .unwrap();
    let other_chip = lower(&g128, 0, &[(Rows, 128)], &miss_chip).unwrap();
    assert_eq!(
        entry_of(&other_chip.steps[0].kernel.source()),
        "cuda_delta_wy128_reg32"
    );

    // Row-scoped dec_max_rows applies inside range and leaves outside untouched.
    let mut row_dec = dev_bf16;
    row_dec
        .knobs
        .parse("cuda_delta_rows:dec_max_rows=2,rows=1..8")
        .unwrap();
    let dec_hit = lower(&g128, 0, &[(Rows, 4)], &row_dec).unwrap();
    assert_eq!(
        entry_of(&dec_hit.steps[0].kernel.source()),
        "cuda_delta_128"
    );
    let dec_miss = lower(&g128, 0, &[(Rows, 12)], &row_dec).unwrap();
    assert_eq!(
        entry_of(&dec_miss.steps[0].kernel.source()),
        "cuda_delta_dec128"
    );
}

/// Live CUDA parity across decode, WY, and F32 chunk paths.
#[test]
fn cuda_delta_parity() {
    for settings in cuda_runs() {
        let device = Device::guess(&settings);
        let dev_bf16 = device.clone().with_compute(Compute::Bf16);
        let g = ragged_delta(4, [4, 2, 128, 128], 256);

        // Multi-slot ragged WY prefill with reset and dup pos.
        let rows = 150usize;
        let (slots, pos) = ragged_slots_pos(rows);
        let in_pf = make_inputs([4, 2, 128, 128], slots, pos, 77);
        let in_dec = make_inputs(
            [4, 2, 128, 128],
            vec![0, 1, 0, 1],
            vec![200, 200, 201, 201],
            99,
        );

        let mut store = Store::default();
        let want_pf = run_kept(&g, &[], &mut store, 0, &in_pf).unwrap().remove(0);
        let want_dec = run_kept(&g, &[], &mut store, 0, &in_dec).unwrap().remove(0);

        let plan_wy = lower(&g, 0, &[(Rows, rows as u64)], &dev_bf16).unwrap();
        assert_eq!(
            entry_of(&plan_wy.steps[0].kernel.source()),
            "cuda_delta_wy128_reg32"
        );
        let mut runner: Box<dyn Run> = open(plan_wy, &settings).unwrap();
        let v_pf: Vec<_> = in_pf.iter().map(|t| t.view()).collect();
        let got_pf = runner.run(&v_pf).unwrap().remove(0);
        assert_close(
            got_pf.floats().unwrap(),
            want_pf.floats().unwrap(),
            5e-3,
            0.9995,
            "cuda_delta_wy128",
        );

        // Replan to decode on WY kept state.
        let plan_dec = lower(&g, 0, &[(Rows, 4)], &dev_bf16).unwrap();
        runner.replan(&plan_dec).unwrap();
        let v_dec: Vec<_> = in_dec.iter().map(|t| t.view()).collect();
        let got_dec = runner.run(&v_dec).unwrap().remove(0);
        assert_close(
            got_dec.floats().unwrap(),
            want_dec.floats().unwrap(),
            5e-3,
            0.9995,
            "cuda_delta_dec128_after_wy",
        );

        // Exact F32 chunk path under Compute::Exact (declines WY).
        let plan_f32 = lower(&g, 0, &[(Rows, rows as u64)], &device).unwrap();
        assert_eq!(
            entry_of(&plan_f32.steps[0].kernel.source()),
            "cuda_delta_128"
        );
        let mut r_f32 = open(plan_f32, &settings).unwrap();
        let got_f32 = r_f32.run(&v_pf).unwrap().remove(0);
        assert_close(
            got_f32.floats().unwrap(),
            want_pf.floats().unwrap(),
            1e-4,
            0.999999,
            "cuda_delta_128",
        );
        r_f32.replan(&plan_dec).unwrap();
        let got_dec_exact = r_f32.run(&v_dec).unwrap().remove(0);
        assert_close(
            got_dec_exact.floats().unwrap(),
            want_dec.floats().unwrap(),
            1e-4,
            0.999999,
            "cuda_delta_dec128_exact",
        );

        // Unnormalized keys (K=Q=4*e0, beta=1, decay=0, V=0) trigger WY guard.
        let un_rows = 64usize;
        let mut qk_un = vec![0.0f32; un_rows * 2 * 128];
        for r in 0..un_rows {
            for kh in 0..2 {
                qk_un[(r * 2 + kh) * 128] = 4.0;
            }
        }
        let in_un = [
            Tensor::f32(vec![un_rows, 2, 128], qk_un.clone()),
            Tensor::f32(vec![un_rows, 2, 128], qk_un),
            Tensor::f32(vec![un_rows, 4, 128], vec![0.0; un_rows * 4 * 128]),
            Tensor::f32(vec![un_rows, 4], vec![0.0; un_rows * 4]),
            Tensor::f32(vec![un_rows, 4], vec![1.0; un_rows * 4]),
            Tensor::u32(vec![un_rows], vec![0; un_rows]),
            Tensor::u32(vec![un_rows], (0..un_rows as u32).collect()),
        ];
        check_wy_case(
            &g,
            &dev_bf16,
            &settings,
            &in_un,
            None,
            1e-5,
            "cuda_delta_wy128 unnormalized 4*e0",
        );

        // Nonzero unnormalized keys with follow-up decode check state handoff.
        let mut qk_nz = vec![0.0f32; un_rows * 2 * 128];
        let mut v_nz = vec![0.0f32; un_rows * 4 * 128];
        for r in 0..un_rows {
            let d = r % 128;
            for kh in 0..2 {
                qk_nz[(r * 2 + kh) * 128 + d] = 2.0;
            }
            for h in 0..4 {
                v_nz[(r * 4 + h) * 128 + (d ^ 1)] = 0.25 * ((r & 3) as f32 + 1.0);
            }
        }
        let in_nz = [
            Tensor::f32(vec![un_rows, 2, 128], qk_nz.clone()),
            Tensor::f32(vec![un_rows, 2, 128], qk_nz),
            Tensor::f32(vec![un_rows, 4, 128], v_nz),
            Tensor::f32(vec![un_rows, 4], vec![-0.1; un_rows * 4]),
            Tensor::f32(vec![un_rows, 4], vec![1.0; un_rows * 4]),
            Tensor::u32(vec![un_rows], vec![0; un_rows]),
            Tensor::u32(vec![un_rows], (0..un_rows as u32).collect()),
        ];
        check_wy_case(
            &g,
            &dev_bf16,
            &settings,
            &in_nz,
            Some(&in_dec),
            1e-4,
            "cuda_delta_wy128_unnorm_nz",
        );

        // Internal log-decay swing must not produce Inf*0 NaN.
        let mut qk_swing = vec![0.0f32; un_rows * 2 * 128];
        let mut dec_swing = vec![0.0f32; un_rows * 4];
        for r in 0..un_rows {
            for kh in 0..2 {
                qk_swing[(r * 2 + kh) * 128] = 2.0;
            }
            let dv = [-5.5f32, 5.5, -5.5, 0.0][r / 16];
            for h in 0..4 {
                dec_swing[r * 4 + h] = dv;
            }
        }
        let in_swing = [
            Tensor::f32(vec![un_rows, 2, 128], qk_swing.clone()),
            Tensor::f32(vec![un_rows, 2, 128], qk_swing),
            Tensor::f32(vec![un_rows, 4, 128], vec![0.0; un_rows * 4 * 128]),
            Tensor::f32(vec![un_rows, 4], dec_swing),
            Tensor::f32(vec![un_rows, 4], vec![0.0; un_rows * 4]),
            Tensor::u32(vec![un_rows], vec![0; un_rows]),
            Tensor::u32(vec![un_rows], (0..un_rows as u32).collect()),
        ];
        check_wy_case(
            &g,
            &dev_bf16,
            &settings,
            &in_swing,
            Some(&in_dec),
            1e-4,
            "cuda_delta_wy128 decay swing",
        );

        // Biased U_new first differences must not drift.
        let mut q_dr = vec![0.0f32; un_rows * 2 * 128];
        let mut k_dr = vec![0.0f32; un_rows * 2 * 128];
        let mut v_dr = vec![0.0f32; un_rows * 4 * 128];
        for r in 0..un_rows {
            for kh in 0..2 {
                k_dr[(r * 2 + kh) * 128] = 1.0;
                if r == un_rows - 1 {
                    q_dr[(r * 2 + kh) * 128] = 1.0;
                }
            }
            let vv = if r == un_rows - 1 {
                0.0
            } else {
                [-1.0f32, 1.0, 1.0 / 256.0][r % 3]
            };
            for h in 0..4 {
                v_dr[(r * 4 + h) * 128] = vv;
            }
        }
        let in_dr = [
            Tensor::f32(vec![un_rows, 2, 128], q_dr),
            Tensor::f32(vec![un_rows, 2, 128], k_dr),
            Tensor::f32(vec![un_rows, 4, 128], v_dr),
            Tensor::f32(vec![un_rows, 4], vec![0.0; un_rows * 4]),
            Tensor::f32(vec![un_rows, 4], vec![1.0; un_rows * 4]),
            Tensor::u32(vec![un_rows], vec![0; un_rows]),
            Tensor::u32(vec![un_rows], (0..un_rows as u32).collect()),
        ];
        let mut q_probe = vec![0.0f32; 4 * 2 * 128];
        for kh in 0..2 {
            q_probe[kh * 128] = 1.0;
        }
        let in_dr_dec = [
            Tensor::f32(vec![4, 2, 128], q_probe),
            Tensor::f32(vec![4, 2, 128], vec![0.0; 4 * 2 * 128]),
            Tensor::f32(vec![4, 4, 128], vec![0.0; 4 * 4 * 128]),
            Tensor::f32(vec![4, 4], vec![0.0; 4 * 4]),
            Tensor::f32(vec![4, 4], vec![0.0; 4 * 4]),
            Tensor::u32(vec![4], vec![0, 1, 2, 3]),
            Tensor::u32(vec![4], vec![64, 64, 64, 64]),
        ];
        check_wy_case(
            &g,
            &dev_bf16,
            &settings,
            &in_dr,
            Some(&in_dr_dec),
            1e-5,
            "cuda_delta_wy128 U_new drift",
        );

        let h1_case = |rows: usize,
                       q: Vec<f32>,
                       k: Vec<f32>,
                       v: Vec<f32>,
                       g: Vec<f32>,
                       b: Vec<f32>,
                       pos0: u32|
         -> [Tensor; 7] {
            [
                Tensor::f32(vec![rows, 1, 128], q),
                Tensor::f32(vec![rows, 1, 128], k),
                Tensor::f32(vec![rows, 1, 128], v),
                Tensor::f32(vec![rows, 1], g),
                Tensor::f32(vec![rows, 1], b),
                Tensor::u32(vec![rows], vec![0; rows]),
                Tensor::u32(vec![rows], (pos0..pos0 + rows as u32).collect()),
            ]
        };
        let h1_dec = |pos: u32| -> [Tensor; 7] {
            let mut q = vec![0.0f32; 128];
            q[0] = 1.0;
            h1_case(
                1,
                q,
                vec![0.0; 128],
                vec![0.0; 128],
                vec![0.0],
                vec![0.0],
                pos,
            )
        };

        // Two-chunk exact overwrite (zero and nonzero decay) + decode handoff.
        let ow_rows = 128usize;
        let g1 = ragged_delta(1, [1, 1, 128, 128], 128);
        let in_ow_dec = h1_dec(ow_rows as u32);
        for (decay64, tol, name) in [
            (0.0f32, 1e-5, "cuda_delta_wy128 two-chunk overwrite"),
            (
                -1.0 / 16.0,
                1e-4,
                "cuda_delta_wy128 nonzero-decay cross-chunk",
            ),
        ] {
            let (mut q, mut k, mut v) = (
                vec![0.0f32; ow_rows * 128],
                vec![0.0f32; ow_rows * 128],
                vec![0.0f32; ow_rows * 128],
            );
            let (mut g_in, mut b) = (vec![0.0f32; ow_rows], vec![0.0f32; ow_rows]);
            k[0] = 0.75;
            v[0] = 43.5;
            b[0] = 1.0;
            k[64 * 128] = 1.0;
            b[64] = 1.0;
            g_in[64] = decay64;
            q[64 * 128] = 1.0;
            q[65 * 128] = 1.0;
            q[127 * 128] = 1.0;
            let inp = h1_case(ow_rows, q, k, v, g_in, b, 0);
            check_wy_case(&g1, &dev_bf16, &settings, &inp, Some(&in_ow_dec), tol, name);
        }

        // T_beta hi+lo 21-triplet regression + decode handoff.
        let tb_rows = 64usize;
        let in_tb_dec = h1_dec(tb_rows as u32);
        let (mut q_tb, mut k_tb, mut v_tb) = (
            vec![0.0f32; tb_rows * 128],
            vec![0.0f32; tb_rows * 128],
            vec![0.0f32; tb_rows * 128],
        );
        let mut r_tb = vec![0.0f32; tb_rows];
        q_tb[63 * 128] = 1.0;
        for i in 0..63 {
            k_tb[i * 128] = 1.0;
            r_tb[i] = if i % 3 == 2 { 1.0 } else { 17.0 / 32.0 };
            if i % 3 == 0 {
                v_tb[i * 128] = 4.0;
            }
        }
        let in_tb = h1_case(tb_rows, q_tb, k_tb, v_tb, vec![0.0; tb_rows], r_tb, 0);
        check_wy_case(
            &g1,
            &dev_bf16,
            &settings,
            &in_tb,
            Some(&in_tb_dec),
            1e-5,
            "cuda_delta_wy128 T_beta hi+lo triplet",
        );

        // Nonzero-decay intra-chunk overwrite + decode handoff (causal A & state K).
        let (mut q_d2, mut k_d2, mut v_d2) = (
            vec![0.0f32; tb_rows * 128],
            vec![0.0f32; tb_rows * 128],
            vec![0.0f32; tb_rows * 128],
        );
        let (mut g_d2, mut b_d2) = (vec![0.0f32; tb_rows], vec![0.0f32; tb_rows]);
        k_d2[0] = 1.0;
        k_d2[128] = 1.0;
        v_d2[0] = 40.0;
        b_d2[0] = 1.0;
        b_d2[1] = 1.0;
        g_d2[1] = -1.0 / 16.0;
        q_d2[63 * 128] = 1.0;
        let in_d2 = h1_case(tb_rows, q_d2, k_d2, v_d2, g_d2, b_d2, 0);
        check_wy_case(
            &g1,
            &dev_bf16,
            &settings,
            &in_d2,
            Some(&in_tb_dec),
            1e-4,
            "cuda_delta_wy128 nonzero-decay intra-chunk",
        );

        // Key width 64 F32 path.
        let g64 = ragged_delta(2, [4, 2, 64, 64], 64);
        let in64 = make_inputs(
            [4, 2, 64, 64],
            (0..32).map(|i| (i & 1) as u32).collect(),
            (0..32).map(|i| (i >> 1) as u32).collect(),
            42,
        );
        let mut s64 = Store::default();
        let w64 = run_kept(&g64, &[], &mut s64, 0, &in64).unwrap().remove(0);
        let p64 = lower(&g64, 0, &[(Rows, 32)], &device).unwrap();
        let mut r64 = open(p64, &settings).unwrap();
        let v64: Vec<_> = in64.iter().map(|t| t.view()).collect();
        let got64 = r64.run(&v64).unwrap().remove(0);
        assert_close(
            got64.floats().unwrap(),
            w64.floats().unwrap(),
            1e-4,
            0.999999,
            "cuda_delta_64",
        );
    }
}

fn ragged_slots_pos(rows: usize) -> (Vec<u32>, Vec<u32>) {
    let slots = (0..rows).map(|i| if i % 3 == 0 { 1 } else { 0 }).collect();
    let mut pos: Vec<u32> = (0..rows).map(|i| i as u32 + 1).collect();
    (pos[0], pos[1], pos[70], pos[71], pos[73]) = (0, 0, 0, 1, 1);
    (slots, pos)
}

fn check_bf16_pair(
    g: &Graph,
    dev: &Device,
    settings: &Settings,
    want: [&Tensor; 2],
    inp: [&[Tensor; 7]; 2],
    meta: [&str; 3],
    tol: [f32; 2],
) {
    let [entry, out_form, label] = meta;
    let plan = lower(g, 0, &[(Rows, inp[0][5].len() as u64)], dev).unwrap();
    assert_eq!(entry_of(&plan.steps[0].kernel.source()), entry);
    assert_eq!(plan.steps[0].write.form.name(), out_form);
    let mut runner = open(plan, settings).unwrap();
    let v0: Vec<_> = inp[0].iter().map(|t| t.view()).collect();
    let g0 = runner.run(&v0).unwrap().remove(0).view().to_f32().unwrap();
    assert_close(&g0, want[0].floats().unwrap(), tol[0], tol[1], label);
    let p_dec = lower(g, 0, &[(Rows, inp[1][5].len() as u64)], dev).unwrap();
    assert_eq!(
        entry_of(&p_dec.steps[0].kernel.source()),
        "cuda_delta_dec128_bf16"
    );
    runner.replan(&p_dec).unwrap();
    let v1: Vec<_> = inp[1].iter().map(|t| t.view()).collect();
    let g1 = runner.run(&v1).unwrap().remove(0).view().to_f32().unwrap();
    assert_close(
        &g1,
        want[1].floats().unwrap(),
        tol[0],
        tol[1],
        &format!("{label}_dec"),
    );
}

/// Live CUDA parity for BF16 and mixed I/O.
#[test]
fn cuda_delta_bf16_parity() {
    for settings in cuda_runs() {
        let base_dev = Device::guess(&settings);
        let pins = Pins::all(BF16_FORM)
            .activations(BF16_FORM)
            .outputs(BF16_FORM);
        let dev_wy = base_dev
            .clone()
            .with_compute(Compute::Bf16)
            .pinned(pins.clone());
        let dev_ex = base_dev.clone().pinned(pins);
        let g_ref = ragged_delta(4, [4, 2, 128, 128], 256);
        let g_b = ragged_delta_typed(4, [4, 2, 128, 128], 256, [DType::Bf16; 5]);

        let (slots, pos) = ragged_slots_pos(150);
        let raw_pf = make_inputs([4, 2, 128, 128], slots, pos, 77);
        let raw_dec = make_inputs(
            [4, 2, 128, 128],
            vec![0, 1, 0, 1],
            vec![200, 200, 201, 201],
            99,
        );
        let (ref_pf, dev_pf) = bf16_inputs(&raw_pf, 0b1_1111);
        let (ref_dec, dev_dec) = bf16_inputs(&raw_dec, 0b1_1111);
        let mut store = Store::default();
        let w_pf = run_kept(&g_ref, &[], &mut store, 0, &ref_pf)
            .unwrap()
            .remove(0);
        let w_dec = run_kept(&g_ref, &[], &mut store, 0, &ref_dec)
            .unwrap()
            .remove(0);

        check_bf16_pair(
            &g_b,
            &dev_wy,
            &settings,
            [&w_pf, &w_dec],
            [&dev_pf, &dev_dec],
            ["cuda_delta_wy128_bf16", "bf16", "cuda_delta_wy128_bf16"],
            [5e-3, 0.9995],
        );
        check_bf16_pair(
            &g_b,
            &dev_ex,
            &settings,
            [&w_pf, &w_dec],
            [&dev_pf, &dev_dec],
            ["cuda_delta_128_bf16", "bf16", "cuda_delta_128_bf16"],
            [2e-3, 0.9999],
        );
        let dev_mix = base_dev.clone().with_compute(Compute::Bf16);
        check_bf16_pair(
            &g_b,
            &dev_mix,
            &settings,
            [&w_pf, &w_dec],
            [&dev_pf, &dev_dec],
            [
                "cuda_delta_wy128_bf16",
                "f32",
                "cuda_delta_wy128_bf16_mixed",
            ],
            [5e-3, 0.9995],
        );

        // Unnormalized BF16 keys trigger exact fallback.
        let un = 64usize;
        let (mut qk, mut vu) = (vec![0.0f32; un * 2 * 128], vec![0.0f32; un * 4 * 128]);
        for r in 0..un {
            let d = r % 128;
            for kh in 0..2 {
                qk[(r * 2 + kh) * 128 + d] = 2.0;
            }
            for h in 0..4 {
                vu[(r * 4 + h) * 128 + (d ^ 1)] = 0.25 * ((r & 3) as f32 + 1.0);
            }
        }
        let raw_adv = [
            Tensor::f32(vec![un, 2, 128], qk.clone()),
            Tensor::f32(vec![un, 2, 128], qk),
            Tensor::f32(vec![un, 4, 128], vu),
            Tensor::f32(vec![un, 4], vec![-0.1; un * 4]),
            Tensor::f32(vec![un, 4], vec![1.0; un * 4]),
            Tensor::u32(vec![un], vec![0; un]),
            Tensor::u32(vec![un], (0..un as u32).collect()),
        ];
        let (ref_adv, dev_adv) = bf16_inputs(&raw_adv, 0b1_1111);
        let w_adv = run_kept(&g_ref, &[], &mut Store::default(), 0, &ref_adv)
            .unwrap()
            .remove(0);
        let p_adv = lower(&g_b, 0, &[(Rows, un as u64)], &dev_wy).unwrap();
        assert_eq!(
            entry_of(&p_adv.steps[0].kernel.source()),
            "cuda_delta_wy128_bf16"
        );
        let va: Vec<_> = dev_adv.iter().map(|t| t.view()).collect();
        let g_adv = open(p_adv, &settings)
            .unwrap()
            .run(&va)
            .unwrap()
            .remove(0)
            .view()
            .to_f32()
            .unwrap();
        let w_adv_b: Vec<f32> = w_adv
            .floats()
            .unwrap()
            .iter()
            .map(|&x| Bf16::from(x).to_f32())
            .collect();
        assert_close(
            &g_adv,
            &w_adv_b,
            1e-4,
            0.999999,
            "cuda_delta_wy128_bf16_adv_fallback",
        );

        // Key width 64 BF16-I/O path.
        let g64_r = ragged_delta(2, [4, 2, 64, 64], 64);
        let g64_b = ragged_delta_typed(2, [4, 2, 64, 64], 64, [DType::Bf16; 5]);
        let raw64 = make_inputs(
            [4, 2, 64, 64],
            (0..32).map(|i| (i & 1) as u32).collect(),
            (0..32).map(|i| (i >> 1) as u32).collect(),
            42,
        );
        let (ref64, dev64) = bf16_inputs(&raw64, 0b1_1111);
        let w64 = run_kept(&g64_r, &[], &mut Store::default(), 0, &ref64)
            .unwrap()
            .remove(0);
        let p64 = lower(&g64_b, 0, &[(Rows, 32)], &dev_ex).unwrap();
        assert_eq!(
            entry_of(&p64.steps[0].kernel.source()),
            "cuda_delta_64_bf16"
        );
        let v64: Vec<_> = dev64.iter().map(|t| t.view()).collect();
        let got64 = open(p64, &settings)
            .unwrap()
            .run(&v64)
            .unwrap()
            .remove(0)
            .view()
            .to_f32()
            .unwrap();
        assert_close(
            &got64,
            w64.floats().unwrap(),
            2e-3,
            0.9999,
            "cuda_delta_64_bf16",
        );
    }
}

/// Legacy overrides never match incompatible WY or BF16 plans.
#[test]
fn cuda_delta_override_keys() {
    set_flattener(|b, n, s, _| Ok(tessera_device::flatten_for(b, n, s).to_string()));
    let dir = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("tessera-delta-ov-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let legacy = [
        "cuda_delta_wy128",
        "cuda_delta_dec128",
        "cuda_delta_128",
        "cuda_delta_64",
    ];
    for k in legacy {
        let src = format!("extern \"C\" __global__ void {k}() {{}}\n");
        std::fs::write(dir.join(format!("{k}.cu")), src).unwrap();
    }
    let files: Overrides<String> = Overrides::new(dir.clone(), Backend::Cuda);
    let base = Device::guess(&Settings::default()).on(cuda_plat("sm_121", "NVIDIA GB10", 48));
    let wy = base.clone().with_compute(Compute::Bf16);
    let out_b = base.clone().pinned(Pins::all(BF16_FORM).outputs(BF16_FORM));
    let (f32s, bf16s) = ([DType::F32; 5], [DType::Bf16; 5]);

    // Incompatible WY or BF16 plans skip legacy keys.
    for (dk, rows, dev, forms, want) in [
        (128, 64, &wy, f32s, "cuda_delta_wy128_reg32"),
        (128, 64, &wy, bf16s, "cuda_delta_wy128_bf16"),
        (128, 4, &base, bf16s, "cuda_delta_dec128_bf16"),
        (128, 64, &base, bf16s, "cuda_delta_128_bf16"),
        (64, 64, &base, bf16s, "cuda_delta_64_bf16"),
        (128, 64, &out_b, f32s, "cuda_delta_128_bf16"),
    ] {
        let g = ragged_delta_typed(2, [4, 2, dk, 128], 64, forms);
        let p = lower(&g, 0, &[(Rows, rows)], dev).unwrap();
        let step = &p.steps[0];
        let src = step.kernel.source();
        let key = entry_of(&src);
        assert_eq!(key, want);
        assert!(
            files
                .scan(key, false, || kernel_text(step, Backend::Cuda))
                .is_none()
        );
    }

    // All-F32 exact plans retain ABI-identical legacy keys.
    for (dk, rows, want) in [
        (128, 4, legacy[1]),
        (128, 64, legacy[2]),
        (64, 64, legacy[3]),
    ] {
        let g = ragged_delta_typed(2, [4, 2, dk, 128], 64, f32s);
        let p = lower(&g, 0, &[(Rows, rows)], &base).unwrap();
        let step = &p.steps[0];
        let src = step.kernel.source();
        let key = entry_of(&src);
        assert_eq!(key, want);
        assert!(matches!(
            step.launches()[0].args.last().and_then(|a| a.u32()),
            Some(0 | 1)
        ));
        let pending = files.scan(key, false, || kernel_text(step, Backend::Cuda));
        assert!(matches!(pending, Some(Pending::Compile { .. })));
    }
    let _ = std::fs::remove_dir_all(&dir);
}
