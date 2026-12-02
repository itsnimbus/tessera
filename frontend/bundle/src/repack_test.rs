use crate::repack::{self, Repack};
use crate::{Bundle, Weights, repack_weights};
use tessera_engine::decoder::{Config, Swiglu, stepper};
use tessera_engine::form::{BF16_FORM, Load, named};
use tessera_engine::{Bf16, Norm, PathSeg, Pins, Stack, Tensor, Weight, WeightShare};
use tessera_testkit::{Noise, weights};
use tessera_tokenize::hf::Hf;

fn pack_bytes(
    w: Weight,
    dims: [usize; 2],
    share: Option<WeightShare>,
    to: &'static dyn Load,
) -> Vec<u8> {
    let Weight::Packed(_, bytes) = repack::repack_weight(w, Some(dims), share, to).unwrap() else {
        panic!("expected packed weight");
    };
    bytes
}

fn col_slice(src: &[f32], rows: usize, cols: usize, start: usize, len: usize) -> Vec<f32> {
    (0..rows)
        .flat_map(|r| {
            src[r * cols + start..r * cols + start + len]
                .iter()
                .copied()
        })
        .collect()
}

fn toy_bundle(hidden: u64, ffn: u64) -> Bundle {
    let mut cfg = Config::toy(1, 32);
    cfg.stack = Stack::sized([32, hidden, 1, 4, hidden / 4, ffn], 1, 32);
    cfg.kv_heads = 4;
    cfg.tied = false;
    let graph = stepper::<Norm, Swiglu>(&cfg);
    let held = weights(&graph, &mut Noise(1))
        .into_iter()
        .map(|t| Weight::Packed(BF16_FORM, BF16_FORM.pack(t.floats().unwrap())))
        .collect();
    let tok = r#"{"model":{"type":"WordLevel","unk_token":"a","vocab":{"a":0}}}"#;
    Bundle {
        graph,
        weights: Weights::Held(held),
        pins: Some(Pins::all(BF16_FORM)),
        tokenizer: Hf::from_json(tok.as_bytes()).unwrap(),
        chat: None,
        stop: Vec::new(),
        config: None,
        ple: None,
        vision: None,
    }
}

#[test]
fn repacks_forms() {
    let (mxfp8, int4) = (named("mxfp8").unwrap(), named("int4_g32").unwrap());
    let dims @ [rows, cols] = [32, 512];
    let f32s: Vec<f32> = (0..rows * cols)
        .map(|i| {
            let s = if i % 2 == 0 { 1.0 } else { -1.0 };
            f32::from(Bf16::from(s * (((i * 37) % 1000) as f32 / 250.0)))
        })
        .collect();
    let bytes: Vec<u8> = f32s
        .iter()
        .flat_map(|&v| Bf16::from(v).0.to_le_bytes())
        .collect();
    let wb = || Weight::Packed(BF16_FORM, bytes.clone());
    let full = pack_bytes(wb(), dims, None, mxfp8);
    assert_eq!(full, mxfp8.pack(&f32s));
    let round = mxfp8.unpack_all(&full);
    let (mut dot, mut na, mut nb, mut max_rel) = (0.0f64, 0.0f64, 0.0f64, 0.0f32);
    for (&x, &y) in f32s.iter().zip(&round) {
        dot += f64::from(x) * f64::from(y);
        na += f64::from(x) * f64::from(x);
        nb += f64::from(y) * f64::from(y);
        if x.abs() > 1e-3 {
            max_rel = max_rel.max((x - y).abs() / x.abs());
        }
    }
    let cos = dot / (na.sqrt() * nb.sqrt());
    assert!(cos > 0.999 && max_rel < 0.08, "cos={cos} max_rel={max_rel}");
    let rs = Some(WeightShare::axis(0, 8, 16));
    let r_slice = pack_bytes(wb(), dims, rs, mxfp8);
    assert_eq!(r_slice, mxfp8.pack(&f32s[8 * cols..24 * cols]));
    let cs = Some(WeightShare::axis(1, 256, 256));
    assert_eq!(
        pack_bytes(wb(), dims, cs, mxfp8),
        mxfp8.pack(&col_slice(&f32s, rows, cols, 256, 256))
    );
    let wf = Weight::Floats(Tensor::f32(vec![rows, cols], f32s.clone()));
    assert_eq!(pack_bytes(wf, dims, rs, mxfp8), r_slice);
    assert_eq!(pack_bytes(wb(), dims, None, int4), int4.pack(&f32s));
    assert!(Repack::into(int4).fits([32, 64]) && !Repack::into(int4).fits([32, 16]));
}

#[test]
fn repacks_mxfp8_edges() {
    let mxfp8 = named("mxfp8").unwrap();
    let f16 = named("f16").unwrap();
    let int4 = named("int4_g32").unwrap();
    let dims @ [rows, cols] = [16, 256];
    let vals: Vec<f32> = (0..rows * cols)
        .map(|i| (if i % 2 == 0 { 1.0 } else { -1.0 }) * (((i * 29) % 1000) as f32 / 128.0))
        .collect();
    let bytes = f16.pack(&vals);
    let f16s = f16.unpack_all(&bytes);
    let wf = || Weight::Packed(f16, bytes.clone());
    assert_eq!(pack_bytes(wf(), dims, None, mxfp8), mxfp8.pack(&f16s));
    let rs = Some(WeightShare::axis(0, 4, 8));
    assert_eq!(
        pack_bytes(wf(), dims, rs, mxfp8),
        mxfp8.pack(&f16s[4 * cols..12 * cols])
    );
    let cs = Some(WeightShare::axis(1, 64, 128));
    assert_eq!(
        pack_bytes(wf(), dims, cs, mxfp8),
        mxfp8.pack(&col_slice(&f16s, rows, cols, 64, 128))
    );
    assert_eq!(pack_bytes(wf(), dims, None, int4), int4.pack(&f16s));

    // Exhaustive binary16 widening parity.
    for bits in 0u16..=u16::MAX {
        let (got, want) = (repack::widen_f16(bits), f16.unpack(&bits.to_le_bytes(), 0));
        if want.is_nan() {
            assert!(got.is_nan(), "f16 {bits:#06x} expected NaN, got {got}");
        } else {
            assert_eq!(got.to_bits(), want.to_bits(), "f16 {bits:#06x}");
        }
    }

    // Edge MXFP8 blocks: zeros, subnormals, ties, overflow, Inf, NaN.
    let mut mixed = std::array::from_fn(|i| ((i as f32) - 16.0) * 1.375);
    let special = [
        448.0,
        -448.0,
        0.5 / 512.0,
        1.5 / 512.0,
        7.5 / 512.0,
        1.0 / 64.0,
        f32::NAN,
        -0.0,
    ];
    mixed[..8].copy_from_slice(&special);
    let mut huge = [1.0e38f32; 32];
    huge[..3].copy_from_slice(&[-3.0e38, 0.0, f32::NAN]);
    let blocks = [
        [0.0; 32],
        [-0.0; 32],
        [f32::MAX; 32],
        [f32::INFINITY; 32],
        [f32::NAN; 32],
        mixed,
        huge,
    ];
    let flat: Vec<f32> = blocks.iter().flatten().copied().collect();
    let want = mxfp8.pack(&flat);
    let wf = Weight::Floats(Tensor::f32(vec![blocks.len(), 32], flat));
    assert_eq!(pack_bytes(wf, [blocks.len(), 32], None, mxfp8), want);
    let mut scalar = Vec::with_capacity(blocks.len() * 33);
    for blk in &blocks {
        let mut dst = [0u8; 33];
        repack::pack_mxfp8_scalar(blk, &mut dst);
        scalar.extend_from_slice(&dst);
    }
    assert_eq!(scalar, want);
}

#[test]
fn repacks_head_and_body() {
    let f = |s: &str| PathSeg::Field(s.into());
    let head = [f("head")];
    for want in ["int4_g32", "bf16", "f16"] {
        let out = repack_weights(toy_bundle(256, 256), Some("mxfp8"), Some(want), 1).unwrap();
        let pins = out.pins.as_ref().expect("repacked pins");
        assert_eq!(pins.form(&head).name(), want);
        let Weights::Held(ws) = &out.weights else {
            panic!("expected held weights");
        };
        let (mut saw_head, mut saw_mx8) = (false, false);
        for (desc, w) in out.graph.weights.iter().zip(ws) {
            let Weight::Packed(form, _) = w else { continue };
            if desc.path == head {
                assert_eq!(form.name(), want);
                saw_head = true;
            } else if pins.form(&desc.path).name() == "mxfp8" {
                assert_eq!(form.name(), "mxfp8");
                saw_mx8 = true;
            }
        }
        assert!(saw_head && saw_mx8, "want={want}");
    }
    let body = repack_weights(toy_bundle(256, 256), Some("mxfp8"), None, 1).unwrap();
    assert_eq!(body.pins.as_ref().unwrap().form(&head).name(), "mxfp8");

    let q = [f("layers"), PathSeg::Index(0), f("q")];
    let dn = [f("layers"), PathSeg::Index(0), f("mlp"), f("down")];
    let cases = [
        (320, 640, 1, "mxfp8", "mxfp8"),
        (320, 640, 2, "mxfp8", "mxfp8"),
        (320, 640, 4, "bf16", "mxfp8"),
        (320, 640, 8, "bf16", "bf16"),
        (128, 128, 1, "bf16", "bf16"),
    ];
    for (h, ffn, r, wq, wd) in cases {
        let out = repack_weights(toy_bundle(h, ffn), Some("mxfp8"), None, r).unwrap();
        let pins = out.pins.as_ref().unwrap();
        assert_eq!(pins.form(&q).name(), wq, "h={h} r={r}");
        assert_eq!(pins.form(&dn).name(), wd, "ffn={ffn} r={r}");
    }
}
