//! Tests for load-time per-layer expert permutation invariance and EP slicing.

use crate::family::ergo::{ErgoOffer, rules};
use crate::permute::{PermSpec, PermuteOffer, mod_perm, parse_json, snake_perm, validate_perm};
use crate::pull;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use tessera_checkpoint::{Error as CpError, Offer, Slice, Stored};
use tessera_engine::ergo::{Config, stepper, stepper_rotated};
use tessera_engine::storage::{Bf16, Form};
use tessera_engine::trellis::{self, Codebook, HEAD};
use tessera_engine::{Engine, PathSeg, Pick, Recipe, Row, Settings};

struct Lcg(u64);

impl Lcg {
    fn fill(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n)
            .map(|_| {
                self.0 = self
                    .0
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((self.0 >> 33) as f32) / (u32::MAX as f32);
                (u * 2.0 - 1.0) * scale
            })
            .collect()
    }
}

struct MockOffer {
    slices: Vec<Slice>,
    floats: HashMap<String, Vec<f32>>,
    packed: HashMap<String, Vec<u8>>,
    mixed: HashMap<String, Vec<u32>>,
    slice_reads: Arc<AtomicUsize>,
    sliced_axis0: bool,
}

impl Offer for MockOffer {
    fn slices(&self) -> Vec<Slice> {
        self.slices.clone()
    }
    fn mixed_widths(&self, name: &str) -> Option<Vec<u32>> {
        self.mixed.get(name).cloned()
    }
    fn floats(&self, name: &str) -> Result<Vec<f32>, CpError> {
        self.floats
            .get(name)
            .cloned()
            .ok_or_else(|| CpError::Missing(name.into()))
    }
    fn packed(&self, name: &str) -> Result<Vec<u8>, CpError> {
        self.packed
            .get(name)
            .cloned()
            .ok_or_else(|| CpError::Missing(name.into()))
    }
    fn packed_share(&self, name: &str, rows: (usize, usize)) -> Result<Vec<u8>, CpError> {
        self.packed_axis(name, 0, rows)
    }
    fn packed_axis(
        &self,
        name: &str,
        axis: u32,
        range: (usize, usize),
    ) -> Result<Vec<u8>, CpError> {
        if axis == 0 && self.sliced_axis0 {
            self.slice_reads.fetch_add(1, Ordering::Relaxed);
            let s = self
                .slices
                .iter()
                .find(|s| s.name == name)
                .ok_or_else(|| CpError::Missing(name.into()))?;
            let Stored::Form(form) = s.stored else {
                return self.packed(name);
            };
            let raw = self.packed(name)?;
            let inner: usize = s.shape[1..].iter().product();
            if let Some(cut) = form.share(&raw, [1, s.shape[0], inner], [range.0, range.1]) {
                return Ok(cut);
            }
        }
        self.packed(name)
    }
}

fn sl(name: impl Into<String>, shape: Vec<usize>, stored: Stored) -> Slice {
    Slice {
        name: name.into(),
        shape,
        stored,
    }
}

fn build_ergo_mock(c: &Config, rotated: bool) -> (MockOffer, Arc<AtomicUsize>) {
    let g = if rotated {
        stepper_rotated(c)
    } else {
        stepper(c)
    };
    let seed = if rotated {
        vec![
            sl("model.embed_tokens.weight", vec![1, 1], Stored::F32),
            sl(
                "model.layers.1.mlp.experts.signs_in",
                vec![128],
                Stored::F32,
            ),
        ]
    } else {
        vec![sl("model.embed_tokens.weight", vec![1, 1], Stored::F32)]
    };
    let r = rules(c, &seed);
    let axis = |e: &tessera_engine::DimExpr| e.value(&g.dims, &|_| None).unwrap() as usize;
    let trellis_form = trellis::form_for_half(4, Codebook::Mul1).unwrap();
    let mut noise = Lcg(0x5eed_cafe);
    let mut slices = Vec::new();
    let mut floats = HashMap::new();
    let mut packed = HashMap::new();

    for w in &g.weights {
        let dot = PathSeg::dotted(&w.path);
        let stem = &r.iter().find(|(k, _)| *k == dot).unwrap().1;
        let sh: Vec<usize> = w.ty.shape.0.iter().map(axis).collect();
        let elems: usize = sh.iter().product();
        if rotated && (stem.ends_with(".mlp.experts.up") || stem.ends_with(".mlp.experts.down")) {
            let name = format!("{stem}.weight");
            let is_down = stem.ends_with(".down");
            let (e_cnt, out_d, inp_d) = (sh[0], sh[1], sh[2]);
            let side = if is_down { trellis::INPUT_SIDE } else { 1 };
            let body_len = e_cnt * inp_d * out_d * 4 / 16;
            let mut buf = trellis::alloc_packed(inp_d, out_d, side, body_len);
            for (i, b) in buf[HEAD..].iter_mut().enumerate() {
                *b = ((i.wrapping_mul(37) ^ (i >> 3) ^ 0x5a) & 0xff) as u8;
            }
            slices.push(sl(name.clone(), sh, Stored::Form(trellis_form)));
            packed.insert(name, buf);
            continue;
        }
        let is_bare = stem.ends_with(".e_score_correction_bias")
            || stem.ends_with(".signs_in")
            || stem.ends_with(".signs_out")
            || stem.ends_with(".su")
            || stem.ends_with(".sv")
            || stem.ends_with("_gate");
        let name = if is_bare {
            stem.clone()
        } else {
            format!("{stem}.weight")
        };
        let vals: Vec<f32> = if stem.ends_with(".signs_in") || stem.ends_with(".signs_out") {
            (0..elems)
                .map(|i| if (i & 1) == 0 { 1.0 } else { -1.0 })
                .collect()
        } else if stem.ends_with(".e_score_correction_bias") {
            (0..elems)
                .map(|i| ((i as f32) - (elems as f32) * 0.5) * 0.13)
                .collect()
        } else {
            noise.fill(elems, 0.25)
        };
        let stored = if stem.ends_with(".su")
            || stem.ends_with(".sv")
            || stem.ends_with(".signs_in")
            || stem.ends_with(".signs_out")
            || stem.ends_with(".e_score_correction_bias")
        {
            Stored::F32
        } else {
            Stored::BF16
        };
        if stored == Stored::BF16 {
            packed.insert(name.clone(), Bf16.pack(&vals));
        }
        floats.insert(name.clone(), vals);
        slices.push(sl(name, sh, stored));
    }

    let reads = Arc::new(AtomicUsize::new(0));
    (
        MockOffer {
            slices,
            floats,
            packed,
            mixed: HashMap::new(),
            slice_reads: reads.clone(),
            sliced_axis0: true,
        },
        reads,
    )
}

fn run_ergo_cpu(c: &Config, rotated: bool, offer: &dyn Offer) -> Vec<f32> {
    let g = if rotated {
        stepper_rotated(c)
    } else {
        stepper(c)
    };
    let slices = offer.slices();
    let r = rules(c, &slices);
    let (weights, pins) = pull(&g, offer, c.stack.layers, &[&r]).unwrap();
    let recipe = Recipe {
        pins,
        ..Recipe::default()
    };
    let settings = Settings {
        backend: Pick::Cpu,
        ..Settings::default()
    };
    let mut eng = Engine::open(g, 8, &recipe, &settings).unwrap();
    eng.load(&weights).unwrap();
    let rows = [
        Row {
            slot: 0,
            token: 3,
            position: 0,
        },
        Row {
            slot: 0,
            token: 11,
            position: 1,
        },
        Row {
            slot: 0,
            token: 27,
            position: 2,
        },
    ];
    eng.last_logits(&rows).unwrap().0
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn perm_helpers_json() {
    assert_eq!(mod_perm(8, 4), vec![0, 4, 1, 5, 2, 6, 3, 7]);
    let s = snake_perm(&[10.0, 2.0, 9.0, 1.0, 8.0, 3.0, 7.0, 4.0], 4);
    validate_perm(&s, 8, 1).unwrap();
    // Bin 0 pairs highest (0) and lowest (3).
    assert_eq!(&s[0..2], &[0, 3]);
    assert_eq!(&s[2..4], &[2, 1]);

    assert!(validate_perm(&[0, 1, 1, 3], 4, 1).is_err());
    assert!(validate_perm(&[0, 1, 2, 4], 4, 1).is_err());
    assert!(validate_perm(&[0, 1, 2], 4, 1).is_err());

    let slices = vec![
        sl(
            "model.layers.1.mlp.gate.linear.weight",
            vec![4, 8],
            Stored::BF16,
        ),
        sl(
            "model.layers.2.mlp.gate.linear.weight",
            vec![4, 8],
            Stored::BF16,
        ),
    ];
    let obj = r#"{"layers": {"1": [3, 1, 0, 2], "2": [2, 0, 3, 1]}}"#;
    let PermSpec::Map(m) = parse_json(obj, 4, 1, &slices).unwrap() else {
        panic!("expected map");
    };
    assert_eq!(m[&1], vec![3, 1, 0, 2]);
    assert_eq!(m[&2], vec![2, 0, 3, 1]);

    let arr = r#"[[3, 1, 0, 2], [2, 0, 3, 1]]"#;
    let PermSpec::Map(m2) = parse_json(arr, 4, 1, &slices).unwrap() else {
        panic!("expected map");
    };
    assert_eq!(m2, m);
}

#[test]
fn ergo_plain_permutation_invariance() {
    let c = Config::ergo_small();
    let (base_offer, _) = build_ergo_mock(&c, false);
    let base_logits = run_ergo_cpu(&c, false, &ErgoOffer::new(Box::new(base_offer), &c));

    for spec in [
        PermSpec::Mod(4),
        PermSpec::Bias(4),
        PermSpec::Map(HashMap::from([
            (1, vec![7, 2, 5, 0, 6, 1, 4, 3]),
            (2, vec![3, 6, 1, 4, 7, 0, 2, 5]),
            (3, vec![5, 4, 3, 2, 1, 0, 7, 6]),
        ])),
    ] {
        let (raw, _) = build_ergo_mock(&c, false);
        let wrapped = PermuteOffer::new(
            Box::new(ErgoOffer::new(Box::new(raw), &c)),
            spec.clone(),
            c.experts as usize,
            c.dense_layers as usize,
        )
        .unwrap();
        let perm_logits = run_ergo_cpu(&c, false, &wrapped);
        let diff = max_diff(&base_logits, &perm_logits);
        assert!(
            diff < 1e-4,
            "plain invariance failed for {spec:?}: diff={diff}"
        );
    }
}

#[test]
fn ergo_rotated_invariance_slicing() {
    let mut c = Config::ergo_small();
    c.stack.hidden = 128;
    c.stack.head_dim = 32;
    c.stack.ffn = 128;
    c.dense_ffn = 128;
    c.shared_ffn = 128;

    let (base_offer, _) = build_ergo_mock(&c, true);
    let base_logits = run_ergo_cpu(&c, true, &ErgoOffer::new(Box::new(base_offer), &c));

    let custom = HashMap::from([
        (1, vec![5, 1, 7, 3, 2, 6, 0, 4]),
        (2, vec![4, 0, 6, 2, 7, 3, 5, 1]),
        (3, vec![1, 5, 3, 7, 0, 4, 2, 6]),
    ]);
    for spec in [PermSpec::Mod(4), PermSpec::Bias(4), PermSpec::Map(custom)] {
        let (raw, _) = build_ergo_mock(&c, true);
        let wrapped = PermuteOffer::new(
            Box::new(ErgoOffer::new(Box::new(raw), &c)),
            spec.clone(),
            c.experts as usize,
            c.dense_layers as usize,
        )
        .unwrap();
        let perm_logits = run_ergo_cpu(&c, true, &wrapped);
        let diff = max_diff(&base_logits, &perm_logits);
        assert!(
            diff < 1e-4,
            "rotated invariance failed for {spec:?}: diff={diff}"
        );
    }

    // EP rank 1 slice issues only 2 single-expert reads.
    let (raw, reads) = build_ergo_mock(&c, true);
    let up_name = "model.layers.1.mlp.experts.up.weight";
    let expected_1 = raw.packed_axis(up_name, 0, (1, 1)).unwrap();
    let expected_5 = raw.packed_axis(up_name, 0, (5, 1)).unwrap();
    reads.store(0, Ordering::Relaxed);
    let wrapped = PermuteOffer::new(
        Box::new(ErgoOffer::new(Box::new(raw), &c)),
        PermSpec::Mod(4),
        c.experts as usize,
        c.dense_layers as usize,
    )
    .unwrap();
    let rank1 = wrapped.packed_axis(up_name, 0, (2, 2)).unwrap();
    assert_eq!(reads.load(Ordering::Relaxed), 2);
    let mut want = expected_1.clone();
    want.extend_from_slice(&expected_5[HEAD..]);
    assert_eq!(rank1, want);
}

#[test]
fn trellis_mix_slicing() {
    let mix_form = trellis::mixed_for(Codebook::Mul1).unwrap();
    let (inp, out_d) = (128usize, 128usize);
    let orig_widths = vec![2u32, 3, 4, 2, 3, 4, 2, 4];
    let (mut bytes, at) = trellis::alloc_mixed(inp, out_d, 1, &orig_widths);
    for (e, (&off, &k)) in at.iter().zip(&orig_widths).enumerate() {
        let len = inp * out_d * k as usize / 8;
        bytes[off..off + len].fill((e as u8) + 11);
    }
    let name = "model.layers.1.mlp.experts.up.weight".to_string();
    let reads = Arc::new(AtomicUsize::new(0));
    let mock = MockOffer {
        slices: vec![sl(
            name.clone(),
            vec![8, out_d, inp],
            Stored::Form(mix_form),
        )],
        floats: HashMap::new(),
        packed: HashMap::from([(name.clone(), bytes.clone())]),
        mixed: HashMap::from([(name.clone(), orig_widths.clone())]),
        slice_reads: reads.clone(),
        sliced_axis0: true,
    };
    let perm = PermSpec::Mod(4); // [0, 4, 1, 5, 2, 6, 3, 7]
    let wrapped = PermuteOffer::new(Box::new(mock), perm, 8, 1).unwrap();
    assert_eq!(
        wrapped.mixed_widths(&name).unwrap(),
        vec![2, 3, 3, 4, 4, 2, 2, 4]
    );
    let rank1 = wrapped.packed_axis(&name, 0, (2, 2)).unwrap(); // original experts 1 (k=3) and 5 (k=4)
    assert_eq!(reads.load(Ordering::Relaxed), 2);
    assert!(mix_form.fits_shape(&[2, out_d, inp], &rank1));
    let full = wrapped.packed(&name).unwrap();
    assert!(mix_form.fits_shape(&[8, out_d, inp], &full));
    let decoded_rank1 = mix_form.unpack_all(&rank1);
    let decoded_orig_1 =
        mix_form.unpack_all(&mix_form.share(&bytes, [1, 8, inp * out_d], [1, 1]).unwrap());
    let decoded_orig_5 =
        mix_form.unpack_all(&mix_form.share(&bytes, [1, 8, inp * out_d], [5, 1]).unwrap());
    assert_eq!(&decoded_rank1[..inp * out_d], &decoded_orig_1[..]);
    assert_eq!(&decoded_rank1[inp * out_d..], &decoded_orig_5[..]);
}
