//! Coded Ergo experts match their Hadamard-folded plain weights.

use super::{Config, program, program_rotated, stepper_rotated};
use std::collections::BTreeMap;
use tessera_interp::{Tensor, run};
use tessera_testkit::{Noise, cosine_f32, weights_with};
use tessera_trace::PathSeg;

fn fwht128(v: &mut [f32]) {
    let mut step = 1;
    while step < 128 {
        for base in (0..128).step_by(step * 2) {
            for i in 0..step {
                let (a, b) = (v[base + i], v[base + i + step]);
                (v[base + i], v[base + i + step]) = (a + b, a - b);
            }
        }
        step *= 2;
    }
    let scale = 128.0_f32.sqrt().recip();
    for x in v {
        *x *= scale;
    }
}

fn fold_set(w: &[f32], n: usize, su: &[f32], sv: &[f32], signs: [Option<&[f32]>; 2]) -> Vec<f32> {
    let mut out = Vec::with_capacity(w.len());
    for e in 0..n {
        let mut m = w[e * 128 * 128..(e + 1) * 128 * 128].to_vec();
        let (a, b) = (&su[e * 128..(e + 1) * 128], &sv[e * 128..(e + 1) * 128]);
        for row in m.as_chunks_mut::<128>().0 {
            fwht128(row);
            for i in 0..128 {
                row[i] *= a[i] * signs[0].map_or(1.0, |s| s[i]);
            }
        }
        let mut col = [0.0f32; 128];
        for c in 0..128 {
            for r in 0..128 {
                col[r] = m[r * 128 + c];
            }
            fwht128(&mut col);
            for r in 0..128 {
                m[r * 128 + c] = col[r] * b[r] * signs[1].map_or(1.0, |s| s[r]);
            }
        }
        out.extend_from_slice(&m);
    }
    out
}

#[test]
fn rotated_matches_plain() {
    let mut c = Config::ergo_small();
    (c.stack.hidden, c.stack.head_dim, c.stack.ffn) = (128, 32, 128);
    (c.dense_ffn, c.shared_ffn, c.experts) = (128, 128, 4);
    let (turned, plain) = (program_rotated(&c), program(&c));
    assert_eq!(stepper_rotated(&c).weights.len(), turned.weights.len());
    let mut noise = Noise(7);
    let tensors = weights_with(&turned, &mut noise, |w| match PathSeg::dotted(&w.path) {
        p if p.ends_with("_su") || p.ends_with("_sv") => (1.0, 0.1),
        p if p.contains("signs_") => (0.0, 1.0),
        _ => (0.0, 0.2),
    });
    let sides: BTreeMap<_, _> = turned
        .weights
        .iter()
        .map(|w| PathSeg::dotted(&w.path))
        .zip(tensors)
        .collect();
    let f = |k: &str| sides[k].floats().unwrap();
    let mut folded = Vec::with_capacity(plain.weights.len());
    for w in &plain.weights {
        let p = PathSeg::dotted(&w.path);
        let mapped = if let Some(m) = p.strip_suffix(".up").filter(|m| m.starts_with("moe.")) {
            Some((
                format!("{m}.up_su"),
                format!("{m}.up_sv"),
                [Some(f(&format!("{m}.signs_in"))), None],
            ))
        } else {
            p.strip_suffix(".down")
                .filter(|m| m.starts_with("moe."))
                .map(|m| {
                    (
                        format!("{m}.down_su"),
                        format!("{m}.down_sv"),
                        [None, Some(f(&format!("{m}.signs_out")))],
                    )
                })
        };
        if let Some((su, sv, signs)) = mapped {
            let vals = fold_set(f(&p), 4, f(&su), f(&sv), signs);
            folded.push(Tensor::f32(vec![4, 128, 128], vals));
        } else {
            folded.push(sides[&p].clone());
        }
    }
    let tw: Vec<_> = turned
        .weights
        .iter()
        .map(|w| sides[&PathSeg::dotted(&w.path)].clone())
        .collect();
    let inputs = [
        Tensor::u32(vec![1, 6], vec![3, 9, 27, 1, 14, 60]),
        Tensor::u32(vec![1, 6], (0..6).collect()),
    ];
    let a = run(&turned, &tw, 0, &inputs).unwrap();
    let b = run(&plain, &folded, 0, &inputs).unwrap();
    let cos = cosine_f32(a[0].floats().unwrap(), b[0].floats().unwrap());
    assert!(cos > 0.99999, "rotated Ergo differs from plain: cos {cos}");
}
