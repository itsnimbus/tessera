//! Coded Ergo experts equal their Hadamard-folded plain weights.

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
                v[base + i] = a + b;
                v[base + i + step] = a - b;
            }
        }
        step *= 2;
    }
    let scale = (128.0_f32).sqrt().recip();
    for x in v.iter_mut() {
        *x *= scale;
    }
}

fn fold_matrix(t: &[f32], su: &[f32], sv: &[f32]) -> Vec<f32> {
    let mut m = t.to_vec();
    for row in m.as_chunks_mut::<128>().0 {
        fwht128(row);
        for (x, s) in row.iter_mut().zip(su) {
            *x *= *s;
        }
    }
    let mut col = [0.0f32; 128];
    for c in 0..128 {
        for r in 0..128 {
            col[r] = m[r * 128 + c];
        }
        fwht128(&mut col);
        for r in 0..128 {
            m[r * 128 + c] = col[r] * sv[r];
        }
    }
    m
}

fn key(path: &[PathSeg]) -> String {
    path.iter()
        .map(|p| match p {
            PathSeg::Field(f) => f.as_str().into(),
            PathSeg::Index(n) => n.to_string(),
        })
        .collect::<Vec<String>>()
        .join(".")
}

fn fold_experts(
    w: &[f32],
    experts: usize,
    su: &[f32],
    sv: &[f32],
    signs: [Option<&[f32]>; 2],
) -> Vec<f32> {
    let mul = |r: &[f32], k: Option<&[f32]>| match k {
        Some(v) => r.iter().zip(v).map(|(a, b)| a * b).collect::<Vec<_>>(),
        None => r.to_vec(),
    };
    (0..experts)
        .flat_map(|i| {
            let a = mul(&su[i * 128..(i + 1) * 128], signs[0]);
            let b = mul(&sv[i * 128..(i + 1) * 128], signs[1]);
            fold_matrix(&w[i * 128 * 128..(i + 1) * 128 * 128], &a, &b)
        })
        .collect()
}

#[test]
fn rotated_matches_plain() {
    let mut c = Config::ergo_small();
    (c.stack.hidden, c.stack.head_dim, c.stack.ffn) = (128, 32, 128);
    (c.dense_ffn, c.shared_ffn, c.experts) = (128, 128, 4);
    let (turned, plain) = (program_rotated(&c), program(&c));
    assert_eq!(stepper_rotated(&c).weights.len(), turned.weights.len());
    let mut noise = Noise(7);
    let tensors = weights_with(&turned, &mut noise, |w| match key(&w.path) {
        p if p.ends_with("_su") || p.ends_with("_sv") => (1.0, 0.1),
        p if p.contains("signs_") => (0.0, 1.0),
        _ => (0.0, 0.2),
    });
    let sides: BTreeMap<_, _> = turned
        .weights
        .iter()
        .map(|w| key(&w.path))
        .zip(tensors)
        .collect();
    let f = |k: &str| sides[k].floats().unwrap();
    let folded: Vec<_> = plain
        .weights
        .iter()
        .map(|w| {
            let p = key(&w.path);
            let (su, sv, signs) =
                if let Some(m) = p.strip_suffix(".up").filter(|m| m.starts_with("moe.")) {
                    (
                        format!("{m}.up_su"),
                        format!("{m}.up_sv"),
                        [Some(f(&format!("{m}.signs_in"))), None],
                    )
                } else if let Some(m) = p.strip_suffix(".down").filter(|m| m.starts_with("moe.")) {
                    (
                        format!("{m}.down_su"),
                        format!("{m}.down_sv"),
                        [None, Some(f(&format!("{m}.signs_out")))],
                    )
                } else {
                    return sides[&p].clone();
                };
            Tensor::f32(
                vec![4, 128, 128],
                fold_experts(f(&p), 4, f(&su), f(&sv), signs),
            )
        })
        .collect();
    let tw: Vec<_> = turned
        .weights
        .iter()
        .map(|w| sides[&key(&w.path)].clone())
        .collect();
    let inputs = [
        Tensor::u32(vec![1, 6], vec![3, 9, 27, 1, 14, 60]),
        Tensor::u32(vec![1, 6], (0..6).collect()),
    ];
    let (a, b) = (
        run(&turned, &tw, 0, &inputs).unwrap(),
        run(&plain, &folded, 0, &inputs).unwrap(),
    );
    let cos = cosine_f32(a[0].floats().unwrap(), b[0].floats().unwrap());
    assert!(cos > 0.99999, "rotated Ergo differs from plain: cos {cos}");
}
