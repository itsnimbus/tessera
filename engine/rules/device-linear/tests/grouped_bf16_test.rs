//! CUDA parity for grouped BF16 BM64 and BM128 kernels.

mod common;

use common::{cuda_platform, device_run, packed_weight, tuned};
use tessera_device_linear as _;
use tessera_graph::DimName::Rows;
use tessera_graph::Graph;
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::{Device, Limits, Pins, Plan, Platform, Source, lower};
use tessera_testkit::graphs::picked_ffn;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

const EXPS: usize = 8;
const TOPK: usize = 4;
const HID: usize = 256;
const OUT: usize = 256;

fn moe_graph(fused: bool, max_rows: u64) -> Graph {
    let dims = [EXPS, TOPK, HID, OUT].map(|d| d as u64);
    picked_ffn(max_rows, dims, fused)
}

fn bf16_dev(
    platform: Platform,
    act_form: &'static dyn Stored,
    out_form: &'static dyn Stored,
    specs: &[&str],
) -> Device {
    let pins = Pins::all(BF16_FORM).activations(act_form).outputs(out_form);
    let dev = Device::default().on(platform).pinned(pins);
    tuned(dev.favoring("picked_bf16"), specs)
}

fn plan_entry(plan: &Plan) -> Option<&'static str> {
    plan.steps
        .iter()
        .rev()
        .find_map(|s| match s.kernel.source() {
            Source::Fixed { entry, .. } if s.rule == "picked_bf16" => Some(entry),
            _ => None,
        })
}

/// Builds 300 picks with uneven counts across 64-row boundaries.
fn uneven_picks() -> Vec<u32> {
    // Uneven expert counts crossing 64-row boundaries.
    let counts = [0usize, 1, 63, 64, 65, 107, 0, 0];
    let mut ids = Vec::with_capacity(300);
    for (e, &n) in counts.iter().enumerate() {
        ids.extend(std::iter::repeat_n(e as u32, n));
    }
    // Interleave picks so experts are unordered across token rows.
    let mut mixed = vec![0u32; ids.len()];
    for (i, &id) in ids.iter().enumerate() {
        mixed[(i * 73) % ids.len()] = id;
    }
    mixed
}

#[test]
fn rows_bounds_lowering() {
    let limits = Limits {
        group_bytes: 48 * 1024,
        dynamic_group_bytes: 99 * 1024,
        ..Limits::assumed()
    };
    let cuda = Platform {
        backend: "cuda".into(),
        arch: "sm_120".into(),
        name: "NVIDIA RTX 5090".into(),
        units: 170,
        bandwidth: 1792e9,
        ..Platform::host(limits)
    };
    let g = moe_graph(false, 2048);
    let dev = bf16_dev(cuda.clone(), BF16_FORM, BF16_FORM, &[]);

    // Rows=1 -> 4 picks (< min_rows=16) falls back cleanly.
    let p1 = lower(&g, 0, &[(Rows, 1)], &dev).unwrap();
    assert_eq!(plan_entry(&p1), None);

    // Rows=2048 -> 8192 picks lowers to picked_bf16 BM128.
    let p2048 = lower(&g, 0, &[(Rows, 2048)], &dev).unwrap();
    assert_eq!(plan_entry(&p2048), Some("pbf16_gemm_bf16_bf16"));

    let bm64_dev = bf16_dev(cuda, F32_FORM, F32_FORM, &["picked_bf16:bm=64"]);
    let p2048_64 = lower(&g, 0, &[(Rows, 2048)], &bm64_dev).unwrap();
    assert_eq!(plan_entry(&p2048_64), Some("pbf16_gemm_bm64_f32_f32"));
}

#[test]
fn bm64_gpu_parity() {
    let Some((settings, plat)) = cuda_platform() else {
        return;
    };

    let rows = 75usize;
    let mut rng = Noise(0xB640_1478);
    let x_f32: Vec<f32> = (0..rows * HID).map(|_| rng.draw() * 0.5).collect();
    let x_raw = BF16_FORM.pack(&x_f32);
    let x_ref = Tensor::f32(vec![rows, HID], BF16_FORM.unpack_all(&x_raw));
    let ids = Tensor::u32(vec![rows, TOPK], uneven_picks());

    let (wg_ref, wg) = packed_weight(BF16_FORM, vec![EXPS, OUT, HID], &mut rng);
    let (wu_ref, wu) = packed_weight(BF16_FORM, vec![EXPS, OUT, HID], &mut rng);

    for fused in [false, true] {
        let g = moe_graph(fused, 80);
        let (ref_w, dev_w) = if fused {
            (vec![wg_ref.clone(), wu_ref.clone()], vec![&wg, &wu])
        } else {
            (vec![wg_ref.clone()], vec![&wg])
        };
        let want = run(&g, &ref_w, 0, &[x_ref.clone(), ids.clone()]).unwrap();
        let kind = if fused { "gu" } else { "gemm" };
        for act_form in [BF16_FORM, F32_FORM] {
            let x_in = if act_form.name() == "f32" {
                Tensor::f32(vec![rows, HID], x_f32.clone())
            } else {
                x_ref.clone()
            };
            let ins = [&x_in, &ids];
            for out_form in [BF16_FORM, F32_FORM] {
                let (an, on) = (act_form.name(), out_form.name());
                let e128 = format!("pbf16_{kind}_{an}_{on}");
                let e64 = format!("pbf16_{kind}_bm64_{an}_{on}");
                let run_one = |specs: &[&str], expect: &str| {
                    let dev = bf16_dev(plat.clone(), act_form, out_form, specs);
                    let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
                    assert_eq!(plan_entry(&plan), Some(expect));
                    device_run(&settings, plan, &dev_w, &ins).remove(0)
                };
                let y128 = run_one(&[], &e128);
                let y64 = run_one(&["picked_bf16:bm=64"], &e64);
                let f128 = y128.floats().unwrap();
                let f64 = y64.floats().unwrap();
                let fref = want[0].floats().unwrap();
                let max_diff = max_abs_diff(f128, f64);
                let cos_pair = cosine_f32(f128, f64);
                let cos_ref = cosine_f32(f64, fref);
                assert!(
                    max_diff < 1e-4 && cos_pair > 0.99999 && cos_ref > 0.9999,
                    "{e64} vs {e128}: max_diff={max_diff} cos_pair={cos_pair} cos_ref={cos_ref}"
                );
            }
        }
    }
}
