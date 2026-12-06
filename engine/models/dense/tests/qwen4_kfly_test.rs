//! Qwen4 KFly melding parity, fusion, and adapter tests.

use std::collections::HashMap;
use tessera_graph::DimName::{Context, Rows, Seqs};
use tessera_graph::{PathSeg, verify};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, FP8_FORM};
use tessera_lower::{Device, Limits, Pins, Platform, Settings, lower};
use tessera_models_core::Stack;
use tessera_models_dense::dflash::{self, TargetSpec};
use tessera_models_dense::qwen4_exp::{Config, KflyMeldConfig, KflyMeldMode, Moe, stepper};
use tessera_rules as _;
use tessera_testkit::{Noise, max_abs_diff, weights};
use tessera_trace::Norm;

fn qwen4_kfly_cfg(with_kfly: bool) -> Config {
    let mut c = Config::tiny();
    c.stack = Stack::sized([64, 256, 2, 4, 64, 128], 2, 16);
    c.kv_heads = 2;
    c.rotary = 16;
    c.hc_rank = 32;
    c.shared_ffn = 128;
    c.ple = None;
    c.stack.taps = vec![2];
    if with_kfly {
        c.kfly_meld = Some(KflyMeldConfig {
            mode: KflyMeldMode::L3BijectiveK2,
            tap_layers: vec![1],
            head_lock: true,
        });
    }
    c
}

fn walsh_matrix(n: usize) -> Vec<f32> {
    let s = (n as f64).sqrt().recip();
    (0..n * n)
        .map(|k| if ((k / n) & (k % n)).count_ones().is_multiple_of(2) { s } else { -s } as f32)
        .collect()
}

fn block_matmul(x: &[f32], mat: &[f32], blk: usize) -> Vec<f32> {
    x.chunks_exact(blk)
        .flat_map(|ch| {
            (0..blk).map(move |c| {
                ch.iter()
                    .enumerate()
                    .map(|(r, &v)| v * mat[r * blk + c])
                    .sum()
            })
        })
        .collect()
}

#[test]
fn qwen4_kfly_taps_parity() {
    let mut cfg_plain = qwen4_kfly_cfg(false);
    cfg_plain.stack.taps = vec![2, 2002];
    let (g_plain, g_meld) = (
        stepper::<Moe>(&cfg_plain),
        stepper::<Moe>(&qwen4_kfly_cfg(true)),
    );
    verify(&g_plain).expect("plain verify");
    verify(&g_meld).expect("meld verify");

    let w_plain = weights(&g_plain, &mut Noise(42));
    let by_name: HashMap<String, &Tensor> = g_plain
        .weights
        .iter()
        .enumerate()
        .map(|(i, w)| (PathSeg::dotted(&w.path), &w_plain[i]))
        .collect();
    let (n_exp, hid) = (cfg_plain.experts as usize, cfg_plain.stack.hidden as usize);
    let head_signs: Vec<f32> = (0..hid)
        .map(|i| if i.is_multiple_of(3) { -1.0 } else { 1.0 })
        .collect();
    let in_signs: Vec<f32> = (0..hid)
        .map(|i| if i.is_multiple_of(5) { -1.0 } else { 1.0 })
        .collect();
    let h128 = walsh_matrix(128);
    let swap_tbl: Vec<f32> = (0..n_exp)
        .map(|e| if e.is_multiple_of(2) { 0.0 } else { 1.0 })
        .collect();
    let sign_tbl: Vec<f32> = (0..n_exp)
        .flat_map(|e| {
            let base = if e.is_multiple_of(2) { 1.0f32 } else { -1.0f32 };
            (0..hid).map(move |d| if d.is_multiple_of(7) { -base } else { base })
        })
        .collect();

    let w_meld: Vec<Tensor> = g_meld
        .weights
        .iter()
        .map(|w| match PathSeg::dotted(&w.path).as_str() {
            "head" => {
                let orig = by_name["head"];
                let sh = orig.shape.to_vec();
                let mut v = orig.floats().unwrap().to_vec();
                for r in 0..sh[0] {
                    for c in 0..hid {
                        v[r * hid + c] *= head_signs[c];
                    }
                }
                Tensor::f32(sh, v)
            }
            "kfly.h128" => Tensor::f32(vec![128, 128], h128.clone()),
            "kfly.head_signs" => Tensor::f32(vec![hid], head_signs.clone()),
            "kfly.tap.0.in_signs" => Tensor::f32(vec![hid], in_signs.clone()),
            "kfly.tap.0.swap_table" => Tensor::f32(vec![n_exp, 1], swap_tbl.clone()),
            "kfly.tap.0.sign_table" => Tensor::f32(vec![n_exp, hid], sign_tbl.clone()),
            other => by_name[other].clone(),
        })
        .collect();

    let ins = [
        Tensor::u32(vec![4], vec![3, 17, 29, 41]),
        Tensor::u32(vec![4], vec![0, 1, 2, 3]),
        Tensor::u32(vec![4], vec![0, 0, 0, 0]),
    ];
    let out_p = run_kept(&g_plain, &w_plain, &mut Store::default(), 0, &ins).expect("plain");
    let out_m = run_kept(&g_meld, &w_meld, &mut Store::default(), 0, &ins).expect("meld");

    let max_ld = max_abs_diff(out_p[1].floats().unwrap(), out_m[1].floats().unwrap());
    assert!(max_ld < 1e-5, "target logit drift: {max_ld}");

    let (tp, tm, half) = (
        out_p[2].floats().unwrap(),
        out_m[2].floats().unwrap(),
        hid / 2,
    );
    let mut max_td = 0.0f32;
    for row in 0..4 {
        let e = tp[row * (hid + 1) + hid].round() as usize;
        let sc: Vec<f32> = tp[row * (hid + 1)..row * (hid + 1) + hid]
            .iter()
            .zip(&in_signs)
            .map(|(a, b)| a * b)
            .collect();
        let xh = block_matmul(&sc, &h128, 128);
        for d in 0..hid {
            let sw = if d < half { xh[d + half] } else { xh[d - half] };
            let exp_v = (xh[d] + (sw - xh[d]) * swap_tbl[e]) * sign_tbl[e * hid + d];
            max_td = max_td.max((tm[row * hid + d] - exp_v).abs());
        }
    }
    assert!(max_td < 1e-4, "melded tap mismatch: {max_td}");
}

#[test]
fn qwen4_kfly_cuda_fusion() {
    let mut gpu = Platform::assumed(Limits::assumed());
    gpu.backend = "cuda".into();
    let dev = Device::stored(gpu, &Settings::default())
        .unwrap()
        .pinned(Pins::default().kept(FP8_FORM).activations(BF16_FORM));
    let sizes = [(Seqs, 1u64), (Rows, 16u64), (Context, 64u64)];
    let p_s = lower(&stepper::<Moe>(&qwen4_kfly_cfg(false)), 0, &sizes, &dev).expect("stock");
    let p_m = lower(&stepper::<Moe>(&qwen4_kfly_cfg(true)), 0, &sizes, &dev).expect("meld");
    let cnt =
        |p: &tessera_lower::Plan, n: &str| p.steps.iter().filter(|s| s.kernel.name() == n).count();
    assert_eq!(cnt(&p_m, "cuda_moe_route"), cnt(&p_s, "cuda_moe_route"));
    assert_eq!(cnt(&p_m, "cuda_kfly_meld"), 1);
    assert_eq!(cnt(&p_m, "cuda_topk_small"), cnt(&p_s, "cuda_topk_small"));
}

#[test]
fn dflash_kfly_adapter() {
    let spec = TargetSpec {
        vocab: 64,
        hidden: 128,
        layers: 4,
        tied: false,
    };
    for norm_up in [false, true] {
        let mut c = dflash::Config::toy(&spec, 4, 0, 1, 16);
        c.kfly_tap_ffn = Some(128);
        c.kfly_ad_norm_up = norm_up;
        let g = dflash::stepper::<Norm>(&c);
        verify(&g).expect("dflash kfly_tap_adapter verify");
        assert!(
            g.weights
                .iter()
                .any(|w| PathSeg::dotted(&w.path) == "kfly_ad.tap.0.gate")
        );
    }
}
