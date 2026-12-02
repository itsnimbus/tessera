//! CUDA Gated DeltaNet decode, chunk, and WY parity checks.

use tessera_cuda_kernels as _;
use tessera_kernels as _;

use tessera_gpukit::platform::{Asked, Platform};
use tessera_graph::DimName::Rows;
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::{Backend, Compute, Device, Limits, Pick, Settings, Source, lower};
use tessera_run::{Run, open};
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::ragged_delta;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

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
    assert_eq!(entry_of(&plan.steps[0].kernel.source()), "cuda_delta_wy128");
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

fn cuda_plat(arch: &str, name: &str, dyn_kb: usize) -> Platform {
    Platform::new(Asked {
        backend: "cuda",
        arch: arch.into(),
        name: name.into(),
        driver: String::new(),
        limits: Limits {
            group_bytes: 48 * 1024,
            dynamic_group_bytes: dyn_kb * 1024,
            ..Limits::assumed()
        },
        units: 48,
        bandwidth: 273e9,
        integrated: arch == "sm_121",
        memory: 32 << 30,
    })
}

/// Lowering selects dec128, wy128, fallbacks, chunk64, and scoped knobs.
#[test]
fn cuda_delta_lowering() {
    let sm121 = Device::guess(&Settings::default()).on(cuda_plat("sm_121", "NVIDIA GB10", 99));
    let sm120 = Device::guess(&Settings::default()).on(cuda_plat("sm_120", "NVIDIA RTX 5090", 99));
    let g128 = ragged_delta(2, [4, 2, 128, 128], 256);
    let dev_bf16 = sm121.clone().with_compute(Compute::Bf16);

    let dec = lower(&g128, 0, &[(Rows, 4)], &dev_bf16).unwrap();
    assert_eq!(dec.steps[0].kernel.name(), "cuda_delta_rows");
    assert_eq!(entry_of(&dec.steps[0].kernel.source()), "cuda_delta_dec128");

    let wy = lower(&g128, 0, &[(Rows, 128)], &dev_bf16).unwrap();
    assert_eq!(entry_of(&wy.steps[0].kernel.source()), "cuda_delta_wy128");

    let exact = lower(&g128, 0, &[(Rows, 128)], &sm121).unwrap();
    assert_eq!(entry_of(&exact.steps[0].kernel.source()), "cuda_delta_128");

    // Pre-Ampere arch lacks bf16_tile even with large dynamic shared memory.
    let no_bf16 = Device::guess(&Settings::default())
        .on(cuda_plat("sm_75", "NVIDIA T4", 99))
        .with_compute(Compute::Bf16);
    let fb_arch = lower(&g128, 0, &[(Rows, 128)], &no_bf16).unwrap();
    assert_eq!(
        entry_of(&fb_arch.steps[0].kernel.source()),
        "cuda_delta_128"
    );

    // Small dynamic shared memory declines WY even on BF16-capable arch.
    let small_smem = Device::guess(&Settings::default())
        .on(cuda_plat("sm_121", "NVIDIA GB10", 48))
        .with_compute(Compute::Bf16);
    let fb_smem = lower(&g128, 0, &[(Rows, 128)], &small_smem).unwrap();
    assert_eq!(
        entry_of(&fb_smem.steps[0].kernel.source()),
        "cuda_delta_128"
    );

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
        "cuda_delta_wy128"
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
        "cuda_delta_wy128"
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
        let mut slots = Vec::with_capacity(rows);
        let mut pos = Vec::with_capacity(rows);
        for i in 0..rows {
            slots.push(if i % 3 == 0 { 1 } else { 0 });
            pos.push((i as u32) + 1);
        }
        pos[0] = 0;
        pos[1] = 0;
        pos[70] = 0;
        pos[71] = 1;
        pos[73] = 1;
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
            "cuda_delta_wy128"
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
