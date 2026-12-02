//! Paged host-tier tests for verify TC decode.

use tessera_attention as _;

mod common;
use std::path::PathBuf;
use tessera_cuda_rocm_attention::cuda_decode_source;
use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::Platform;
use tessera_graph::DimName::{Context, Rows};
use tessera_graph::{Graph, Mask};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_kv::Move;
use tessera_lower::form::FP8_FORM;
use tessera_lower::kept::PAGED16;
use tessera_lower::{Arg, Compute, Device, Pins, Plan, Settings, Slot, Source, lower};
use tessera_run::overrides::{self, Overrides};
use tessera_run::{Backed, HostPool, Run, open};
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

const HOST_BIT: u32 = 1 << 30;
const PAGE: usize = 16;
const TC_128: &str = "cuda_dec_verify_tc_128_fp8_v2";
const TC_256: &str = "cuda_dec_verify_tc_256_fp8";

fn draw_f32(shape: Vec<usize>, rng: &mut Noise) -> Tensor {
    let n: usize = shape.iter().product();
    Tensor::f32(shape, (0..n).map(|_| rng.draw() * 0.4).collect())
}

fn draw_fp8(shape: Vec<usize>, rng: &mut Noise) -> Tensor {
    let n: usize = shape.iter().product();
    let raw: Vec<f32> = (0..n).map(|_| rng.draw() * 1.5).collect();
    let packed = FP8_FORM.pack(&raw);
    Tensor::f32(shape, FP8_FORM.unpack_all(&packed))
}

fn upload_table(runner: &mut Box<dyn Run>, slot: Slot, map: &[u32]) {
    let mut entries = vec![0u32; slot.len];
    entries[..map.len()].copy_from_slice(map);
    let bytes: Vec<u8> = entries.into_iter().flat_map(u32::to_le_bytes).collect();
    runner.held_mut().upload(slot, &bytes).unwrap();
}

fn step_inputs(
    rows: usize,
    dim: usize,
    start: u32,
    with_ids: bool,
    rng: &mut Noise,
) -> Vec<Tensor> {
    let mut out = vec![
        draw_f32(vec![rows, 24, dim], rng),
        draw_fp8(vec![rows, 8, dim], rng),
        draw_fp8(vec![rows, 8, dim], rng),
        Tensor::u32(vec![rows], vec![0u32; rows]),
        Tensor::u32(vec![rows], (start..start + rows as u32).collect()),
        draw_f32(vec![rows, 24], rng),
    ];
    if with_ids {
        let mut ids = Vec::with_capacity(rows * 8);
        for r in 0..rows as u32 {
            if start >= 16 {
                ids.extend_from_slice(&[0, 2, 5, 8, 11, 14, 15, 16 + r]);
            } else {
                ids.extend_from_slice(&[0, 1, 2, 3, 4, 5, 6, 7]);
            }
        }
        out.push(Tensor::u32(vec![rows, 8], ids));
    }
    out
}

fn step_lockstep(
    g: &Graph,
    store: &mut Store,
    runner: &mut Box<dyn Run>,
    inp: &[Tensor],
) -> (Tensor, Tensor) {
    let want = run_kept(g, &[], store, 0, inp).unwrap().remove(0);
    let views: Vec<_> = inp.iter().map(Tensor::view).collect();
    let got = runner.run(&views).unwrap().remove(0);
    (got, want)
}

fn open_host_runner(plan: Plan, settings: &Settings, platform: &Platform) -> Option<Box<dyn Run>> {
    let mut runner = open(plan, settings).unwrap();
    let pool = runner.open_host_kv(4, PAGE, Backed::Own).unwrap();
    if pool == HostPool::None {
        assert!(platform.integrated, "discrete CUDA must open host KV pool");
        return None;
    }
    Some(runner)
}

fn fill_and_demote(
    g: &Graph,
    store: &mut Store,
    runner: &mut Box<dyn Run>,
    dim: usize,
    with_ids: bool,
    rng: &mut Noise,
) {
    for start in [0u32, 8] {
        let inp = step_inputs(8, dim, start, with_ids, rng);
        step_lockstep(g, store, runner, &inp);
    }
    assert!(runner.move_kv_pages(Move::Demote, &[(0, 1)]).unwrap());
}

fn check_step_parity(
    g: &Graph,
    store: &mut Store,
    runner: &mut Box<dyn Run>,
    inp: &[Tensor],
    tol: f32,
    label: &str,
) {
    let (got, want_out) = step_lockstep(g, store, runner, inp);
    let diff = max_abs_diff(got.floats().unwrap(), want_out.floats().unwrap());
    let cos = cosine_f32(got.floats().unwrap(), want_out.floats().unwrap());
    assert!(
        diff < tol && cos > 0.999,
        "{label}: cos={cos:.6} diff={diff:.3e}"
    );
}

fn cuda_bf16_live() -> Option<(Settings, Platform)> {
    if picked() != Some(Backend::Cuda) {
        return None;
    }
    let settings = runs()
        .into_iter()
        .find(|s| s.gpu() == Some(Backend::Cuda))?;
    let probe = lower(
        &common::kept_graph_sunk_dim(Mask::Causal, 64, 16, 128, true),
        0,
        &[(Context, 64), (Rows, 8)],
        &Device::guess(&settings),
    )
    .unwrap();
    let platform = open(probe, &settings).unwrap().platform();
    platform
        .bf16_tile()
        .is_some()
        .then_some((settings, platform))
}

#[test]
fn tc_paged_host_args() {
    let src = cuda_decode_source();
    assert!(src.contains("dec_kept_row_tier"));
    assert!(src.contains(TC_128));
    assert!(!src.contains("cuda_dec_verify_tc_128_fp8("));
    let ov = Overrides::<()>::new(PathBuf::from("/tmp/ov"), Backend::Cuda);
    let mut dev = Device::guess(&Settings::default())
        .on(common::test_platform("cuda", "sm_120", 100 * 1024))
        .with_compute(Compute::Bf16)
        .pinned(Pins::default().kept(FP8_FORM));
    dev.kept = &PAGED16;
    for (dim, want) in [(128u64, TC_128), (256u64, TC_256)] {
        let g = common::kept_graph_sunk_dim(Mask::Causal, 8192, 64, dim, true);
        let plan = lower(&g, 0, &[(Context, 8192), (Rows, 16)], &dev).unwrap();
        let step = plan
            .steps
            .iter()
            .find(|s| s.kernel.source().entry() == want)
            .unwrap_or_else(|| panic!("D={dim} PAGED16 missing {want}"));
        let src_k = step.kernel.source();
        let key = overrides::entry(&src_k);
        assert_eq!(key, want);
        assert_ne!(key, "cuda_dec_verify_tc_128_fp8");
        assert_eq!(ov.path(key), PathBuf::from(format!("/tmp/ov/{want}.cu")));
        assert!(step.table.is_some(), "D={dim} missing page table");
        let args = &step.launches()[0].args;
        assert_eq!(
            &args[args.len() - 2..],
            &[Arg::KeptHost(step.reads[1]), Arg::KeptHost(step.reads[2])],
            "D={dim} PAGED16 must pass host K/V"
        );
    }
}

#[test]
fn tc_mixed_pool_table() {
    let mut dev = Device::guess(&Settings::default())
        .on(common::test_platform("cuda", "sm_120", 100 * 1024))
        .with_compute(Compute::Bf16)
        .pinned(Pins::default().kept(FP8_FORM));
    dev.kept = &PAGED16;
    dev.index_rows = Some((16_384, 32_768));
    for (dim, rows, want) in [(128u64, 8u64, TC_128), (256u64, 16u64, TC_256)] {
        let g = common::mixed_kept_graph(8192, 64, dim);
        let plan = lower(&g, 0, &[(Context, 8192), (Rows, rows)], &dev).unwrap();
        let sparse_tbl = plan.table.expect("sparse table");
        let dense_tbl = plan.index_table.expect("dense index table");
        assert_ne!(sparse_tbl, dense_tbl);
        let step = plan
            .steps
            .iter()
            .find(|s| s.kernel.source().entry() == want)
            .unwrap_or_else(|| panic!("D={dim} mixed missing {want}"));
        let args = &step.launches()[0].args;
        assert_eq!(args[8], Arg::at(dense_tbl, 0), "D={dim} wrong page table");
        assert_eq!(
            &args[args.len() - 2..],
            &[Arg::KeptHost(step.reads[1]), Arg::KeptHost(step.reads[2])]
        );
        // Verify producer scatters for dense K/V use the same table.
        for kv in [step.reads[1], step.reads[2]] {
            let scatter = plan
                .steps
                .iter()
                .find(|s| s.kernel.name() == "scatter" && s.write == kv)
                .expect("dense scatter");
            assert_eq!(scatter.launches()[0].args[4], Arg::at(dense_tbl, 0));
        }
    }
}

#[test]
fn tc_tier_host_parity() {
    let Some((settings, platform)) = cuda_bf16_live() else {
        return;
    };
    let mut rng = Noise(24680);
    for (dim, want) in [(128usize, TC_128), (256usize, TC_256)] {
        for splits in [1usize, 2] {
            let g = common::kept_graph_sunk_dim(Mask::Causal, 64, 16, dim as u64, true);
            let mut dev = Device::guess(&settings)
                .on(platform.clone())
                .with_compute(Compute::Bf16)
                .pinned(Pins::default().kept(FP8_FORM));
            dev.kept = &PAGED16;
            dev.knobs
                .parse(&format!("cuda_decode_sunk:splits={splits}"))
                .unwrap();
            let plan = lower(&g, 0, &[(Context, 64), (Rows, 8)], &dev).unwrap();
            assert!(plan.steps.iter().any(|s| matches!(
                s.kernel.source(),
                Source::Fixed { entry, .. } if entry == want
            )));
            let tbl_slot = plan.table.expect("paged table");
            let (k_slot, v_slot) = (plan.kept[0].1, plan.kept[1].1);
            let Some(mut runner) = open_host_runner(plan, &settings, &platform) else {
                return;
            };
            // Populate logical page 0 in VRAM page 0.
            upload_table(&mut runner, tbl_slot, &[0, 2, 3, 4]);
            let mut store = Store::default();
            fill_and_demote(&g, &mut store, &mut runner, dim, false, &mut rng);
            // Poison VRAM pages 0 and 1 so bit-30 drop fails.
            let pbytes = PAGE * 8 * dim;
            let k_poison = vec![FP8_FORM.pack(&[224.0])[0]; pbytes];
            let v_poison = vec![FP8_FORM.pack(&[-448.0])[0]; pbytes];
            for page in [0usize, 1] {
                runner
                    .held_mut()
                    .upload_at(k_slot, page * pbytes, &k_poison)
                    .unwrap();
                runner
                    .held_mut()
                    .upload_at(v_slot, page * pbytes, &v_poison)
                    .unwrap();
            }
            // Map page 0 to host 1, page 1 to VRAM.
            upload_table(&mut runner, tbl_slot, &[HOST_BIT | 1, 2, 3, 4]);
            let tag = format!("tier_host d={dim} splits={splits}");
            let inp = step_inputs(8, dim, 16, false, &mut rng);
            check_step_parity(&g, &mut store, &mut runner, &inp, 2e-2, &tag);
        }
    }
}

#[test]
fn tc_mixed_pool_parity() {
    let Some((settings, platform)) = cuda_bf16_live() else {
        return;
    };
    let mut rng = Noise(97531);
    for (dim, want) in [(128usize, TC_128), (256usize, TC_256)] {
        let g = common::mixed_kept_graph(64, 16, dim as u64);
        let mut dev = Device::guess(&settings)
            .on(platform.clone())
            .with_compute(Compute::Bf16)
            .pinned(Pins::default().kept(FP8_FORM));
        dev.kept = &PAGED16;
        dev.index_rows = Some((64, 64));
        let plan = lower(&g, 0, &[(Context, 64), (Rows, 8)], &dev).unwrap();
        assert!(plan.steps.iter().any(|s| s.kernel.source().entry() == want));
        let sparse_tbl = plan.table.expect("sparse table");
        let dense_tbl = plan.index_table.expect("dense table");
        assert_ne!(sparse_tbl, dense_tbl);
        let slots: Vec<Slot> = plan.kept.iter().map(|&(_, s)| s).collect();
        let Some(mut runner) = open_host_runner(plan, &settings, &platform) else {
            return;
        };
        // Distinct physical pages for sparse and dense pools.
        upload_table(&mut runner, sparse_tbl, &[0, 2, 3, 1]);
        upload_table(&mut runner, dense_tbl, &[3, 2, 0, 1]);
        let mut store = Store::default();
        fill_and_demote(&g, &mut store, &mut runner, dim, true, &mut rng);
        // Poison VRAM pages 0 and 1 across all kept buffers.
        let pbytes = PAGE * 8 * dim;
        let poison = vec![FP8_FORM.pack(&[-448.0])[0]; pbytes];
        for &slot in &slots {
            for page in [0usize, 1] {
                runner
                    .held_mut()
                    .upload_at(slot, page * pbytes, &poison)
                    .unwrap();
            }
        }
        // Sparse page 0 on host 1, dense on 3.
        upload_table(&mut runner, sparse_tbl, &[HOST_BIT | 1, 2, 3, 1]);
        upload_table(&mut runner, dense_tbl, &[3, 2, 0, 1]);
        let tag = format!("mixed_pool d={dim}");
        let inp = step_inputs(8, dim, 16, true, &mut rng);
        check_step_parity(&g, &mut store, &mut runner, &inp, 4e-2, &tag);
    }
}
