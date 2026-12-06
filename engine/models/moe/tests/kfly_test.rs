//! KFly melding parity and zero-drift tests.

use tessera_graph::{Graph, verify};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_models_core::{Stack, Steps};
use tessera_models_moe::hy4::{Config, KflyMeldConfig, KflyMeldMode, PlainLatent, stepper};
use tessera_testkit::{Noise, max_abs_diff, weights};

fn kfly_small_cfg(mode: Option<KflyMeldMode>) -> Config {
    let mut c = Config::hy4_small();
    // Hidden=256 (2x128), latent=256 (2x128) so H_128 block
    c.stack = Stack::sized([64, 256, 2, 4, 32, 64], 2, 16);
    c.stack.steps = Steps::Plain;
    c.stack.taps = vec![2 + 2 + 1, 2 + 1]; // Layer 1 KV tap + hidden tap.
    c.dense_layers = 1; // layer 0 dense, layer 1 MoE
    c.swa_heads = 4;
    c.swa_pattern = vec![false, true];
    c.nope = 16;
    c.rope = 16;
    c.q_latent = 32;
    c.latent = 256;
    c.routed_hidden = 32;
    c.experts = 4;
    c.top_k = 2;
    c.kfly_meld = mode.map(|m| KflyMeldConfig {
        mode: m,
        tap_layers: vec![1],
    });
    c
}

fn hadamard_128() -> Vec<f32> {
    let mut h = vec![1.0f64];
    let mut n = 1usize;
    while n < 128 {
        let mut next = vec![0.0f64; (2 * n) * (2 * n)];
        for r in 0..n {
            for c in 0..n {
                let v = h[r * n + c];
                next[r * (2 * n) + c] = v;
                next[r * (2 * n) + (n + c)] = v;
                next[(n + r) * (2 * n) + c] = v;
                next[(n + r) * (2 * n) + (n + c)] = -v;
            }
        }
        h = next;
        n *= 2;
    }
    let inv = 1.0 / (128.0f64).sqrt();
    h.into_iter().map(|v| (v * inv) as f32).collect()
}

fn apply_h128_cpu(x: &[f32], h128: &[f32]) -> Vec<f32> {
    let blocks = x.len() / 128;
    let mut out = vec![0.0f32; x.len()];
    for b in 0..blocks {
        let xb = &x[b * 128..(b + 1) * 128];
        let ob = &mut out[b * 128..(b + 1) * 128];
        for j in 0..128 {
            let mut acc = 0.0f32;
            for i in 0..128 {
                acc += xb[i] * h128[i * 128 + j];
            }
            ob[j] = acc;
        }
    }
    out
}

fn path_str(g: &Graph, wi: usize) -> String {
    g.weights[wi]
        .path
        .iter()
        .map(|s| match s {
            tessera_graph::PathSeg::Field(f) => f.clone(),
            tessera_graph::PathSeg::Index(i) => i.to_string(),
        })
        .collect::<Vec<_>>()
        .join(".")
}

#[test]
fn kfly_all_modes_verify() {
    for mode in [
        KflyMeldMode::Step0Linear,
        KflyMeldMode::L3HidOnly,
        KflyMeldMode::L3DualK2,
        KflyMeldMode::L3DualK2Anchor1,
        KflyMeldMode::L3DualK2SignKv,
    ] {
        let cfg = kfly_small_cfg(Some(mode));
        let g = stepper::<PlainLatent>(&cfg);
        verify(&g).unwrap_or_else(|e| panic!("verify failed for {mode:?}: {e:?}"));
    }
}

#[test]
fn kfly_l3_exact_taps() {
    let mut cfg_plain = kfly_small_cfg(None);
    // Also capture layer 1 router top1 (2*2
    cfg_plain.stack.taps = vec![5, 7, 3];
    let g_plain = stepper::<PlainLatent>(&cfg_plain);
    verify(&g_plain).expect("plain verify");

    let cfg_meld = kfly_small_cfg(Some(KflyMeldMode::L3DualK2));
    let g_meld = stepper::<PlainLatent>(&cfg_meld);
    verify(&g_meld).expect("meld verify");

    let w_plain = weights(&g_plain, &mut Noise(42));
    let plain_by_name: std::collections::HashMap<String, &Tensor> = (0..g_plain.weights.len())
        .map(|i| (path_str(&g_plain, i), &w_plain[i]))
        .collect();

    // Deterministic Lock-2 s_head in {-1, +1}^256 and
    let s_head: Vec<f32> = (0..256)
        .map(|i| if i % 3 == 0 { -1.0 } else { 1.0 })
        .collect();
    let signs_hid: Vec<f32> = (0..256)
        .map(|i| if i % 5 == 0 { -1.0 } else { 1.0 })
        .collect();
    let signs_kv: Vec<f32> = (0..256)
        .map(|i| if i % 7 == 0 { -1.0 } else { 1.0 })
        .collect();
    let h128 = hadamard_128();
    // Experts [0, 2] -> bucket 0, [1,
    let bmap: [usize; 4] = [0, 1, 0, 1];
    let swap_tbl: Vec<f32> = bmap
        .iter()
        .map(|&b| if b == 1 { 1.0 } else { 0.0 })
        .collect();
    let mut sign_tbl = Vec::with_capacity(4 * 256);
    for &b in &bmap {
        let s = if b == 0 { 1.0f32 } else { -1.0f32 };
        for blk in 0..2 {
            let bs = if blk == 0 { s } else { -s };
            for _ in 0..128 {
                sign_tbl.push(bs);
            }
        }
    }

    let mut w_meld: Vec<Tensor> = Vec::with_capacity(g_meld.weights.len());
    for i in 0..g_meld.weights.len() {
        let name = path_str(&g_meld, i);
        let t = match name.as_str() {
            "norm" => {
                let orig = plain_by_name["norm"];
                let mut v = orig.floats().unwrap().to_vec();
                for (a, &s) in v.iter_mut().zip(&s_head) {
                    *a *= s;
                }
                Tensor::f32(orig.shape.to_vec(), v)
            }
            "head" => {
                // head shape in graph is [Hidden, Vocab]
                let orig = plain_by_name["head"];
                let sh = orig.shape.to_vec();
                let mut v = orig.floats().unwrap().to_vec();
                // Linear weight stored as [out, in] =
                assert_eq!(sh[1], 256, "unexpected head shape {sh:?}");
                for r in 0..sh[0] {
                    for c in 0..sh[1] {
                        v[r * sh[1] + c] *= s_head[c];
                    }
                }
                Tensor::f32(sh, v)
            }
            "kfly.h128" => Tensor::f32(vec![128, 128], h128.clone()),
            "kfly.hid_in_signs" => {
                let comb: Vec<f32> = s_head.iter().zip(&signs_hid).map(|(a, b)| a * b).collect();
                Tensor::f32(vec![256], comb)
            }
            "kfly.hid_swap_table" | "kfly.kv.0.swap_table" => {
                Tensor::f32(vec![4, 1], swap_tbl.clone())
            }
            "kfly.hid_sign_table" | "kfly.kv.0.sign_table" => {
                Tensor::f32(vec![4, 256], sign_tbl.clone())
            }
            "kfly.kv.0.in_signs" => Tensor::f32(vec![256], signs_kv.clone()),
            other => plain_by_name[other].clone(),
        };
        w_meld.push(t);
    }

    let tokens = Tensor::u32(vec![4], vec![3, 17, 29, 41]);
    let positions = Tensor::u32(vec![4], vec![0, 1, 2, 3]);
    let slots = Tensor::u32(vec![4], vec![0, 0, 0, 0]);
    let ins = [tokens, positions, slots];

    let mut st_plain = Store::default();
    let out_plain = run_kept(&g_plain, &w_plain, &mut st_plain, 0, &ins).expect("run plain");
    let mut st_meld = Store::default();
    let out_meld = run_kept(&g_meld, &w_meld, &mut st_meld, 0, &ins).expect("run meld");

    // 1) Exact 0.000000 target logit drift!
    let lp = out_plain[1].floats().unwrap();
    let lm = out_meld[1].floats().unwrap();
    assert_eq!(lp.len(), lm.len());
    let max_logit_diff = max_abs_diff(lp, lm);
    assert!(
        max_logit_diff < 1e-5,
        "target logit drift too high: {max_logit_diff}"
    );

    // 2) Verify emitted taps match exact Python.
    let tp = out_plain[2].floats().unwrap();
    let tm = out_meld[2].floats().unwrap();
    let mut max_tap_diff = 0.0f32;
    for row in 0..4 {
        let p_row = &tp[row * 529..(row + 1) * 529];
        let m_row = &tm[row * 528..(row + 1) * 528];
        let lat_p = &p_row[0..256];
        let rope_p = &p_row[256..272];
        let r1 = p_row[272].round() as usize;
        let hid_p = &p_row[273..529];

        // RoPE part must be identical
        for j in 0..16 {
            max_tap_diff = max_tap_diff.max((rope_p[j] - m_row[256 + j]).abs());
        }

        // Expected KV latent meld
        let lat_s: Vec<f32> = lat_p.iter().zip(&signs_kv).map(|(a, b)| a * b).collect();
        let lh = apply_h128_cpu(&lat_s, &h128);
        let bk = bmap[r1];
        for j in 0..256 {
            let src = if bk == 1 { (j + 128) % 256 } else { j };
            let exp = lh[src] * sign_tbl[r1 * 256 + j];
            max_tap_diff = max_tap_diff.max((exp - m_row[j]).abs());
        }

        // Expected target_hid meld
        let hid_s: Vec<f32> = hid_p.iter().zip(&signs_hid).map(|(a, b)| a * b).collect();
        let xh = apply_h128_cpu(&hid_s, &h128);
        for j in 0..256 {
            let src = if bk == 1 { (j + 128) % 256 } else { j };
            let exp = xh[src] * sign_tbl[r1 * 256 + j];
            max_tap_diff = max_tap_diff.max((exp - m_row[272 + j]).abs());
        }
    }
    assert!(
        max_tap_diff < 1e-4,
        "KFly tap mismatch vs analytical formula: {max_tap_diff}"
    );
}

#[test]
fn dfly_kfly_adapter_verify() {
    let mut cfg = tessera_models_moe::hy4::dfly::DflyConfig::small();
    cfg.kfly_hid_ffn = 32;
    cfg.kfly_kv_ffn = 32;
    let g = tessera_models_moe::hy4::dfly::stepper(&cfg);
    tessera_graph::verify(&g).expect("dfly kfly adapter graph verify");
}
