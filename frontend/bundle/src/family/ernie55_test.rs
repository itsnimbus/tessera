use super::ernie55::{ErnieOffer, mlp_shared_layers, parse_config, rules_with};
use crate::arch::spot;
use std::collections::{HashMap, HashSet};
use tessera_checkpoint::{Error as CkptError, Offer, Slice, Stored};
use tessera_engine::PathSeg;
use tessera_engine::ernie55::{Config, Mixing, Moe, RotatedMoe, stepper};

fn path_string(segs: &[PathSeg]) -> String {
    segs.iter()
        .map(|s| match s {
            PathSeg::Field(f) => f.to_string(),
            PathSeg::Index(i) => i.to_string(),
        })
        .collect::<Vec<_>>()
        .join(".")
}

const SAMPLE_CFG: &str = r#"{
  "architectures": ["Ernie5_5_MoeForCausalLM"], "model_type": "ernie5_5_moe",
  "vocab_size": 201216, "hidden_size": 4096, "num_hidden_layers": 43, "num_nextn_predict_layers": 1,
  "num_attention_heads": 64, "head_dim": 512, "v_head_dim": 512, "kv_lora_rank": 512,
  "routed_scaling_factor": 3.0, "intermediate_size": 14336, "moe_intermediate_size": 2048,
  "first_k_dense_replace": 1, "n_shared_experts": 1, "moe_latent_size": 2048, "n_routed_experts": 512,
  "num_experts_per_tok": 10, "qk_nope_head_dim": 448, "qk_rope_head_dim": 64, "q_lora_rank": 1024,
  "o_groups": 8, "o_lora_rank": 1024, "sliding_window": 128, "compress_rope_theta": 160000.0,
  "hca_rope_type": "yarn",
  "rope_scaling": {"beta_fast": 32, "beta_slow": 1, "factor": 16, "original_max_position_embeddings": 65536, "type": "yarn"},
  "hybrid_mla_num_attention_heads": 64, "hybrid_mla_q_lora_rank": 1024, "hybrid_mla_kv_lora_rank": 512,
  "hybrid_mla_qk_nope_head_dim": 192, "hybrid_mla_v_head_dim": 256, "rope_theta": 8000000.0,
  "index_n_heads": 64, "index_head_dim": 128, "index_topk": 2048, "hc_mult": 4, "hc_eps": 1e-6,
  "hc_sinkhorn_iters": 20, "activation_situ_beta": 4.0, "activation_situ_linear_beta": 25.0,
  "multimax": "lm_head", "rms_norm_eps": 1e-6,
  "compress_ratios": [
    128,128,128,128,128,128,128,-2, 128,128,128,128,128,128,-2, 128,128,128,128,128,128,-2,
    128,128,128,128,128,128,-2, 128,128,128,128,128,128,-2, 128,128,128,128,128,128,-2, -2
  ]
}"#;

#[test]
fn spot_and_parse() {
    let arch = spot(SAMPLE_CFG).expect("should match ernie55 uniquely");
    assert_eq!(arch.name, "ernie55");
    assert!(parse_config(SAMPLE_CFG, [1, 128]).is_err());
    let got = parse_config(SAMPLE_CFG, [2, 127]).expect("valid ernie55 config");
    let want = Config::ernie55_flash(2, 127);
    assert_eq!(got.layers, want.layers);
    assert_eq!(got.hca_yarn, want.hca_yarn);
    assert_eq!(
        (
            got.stack.vocab,
            got.stack.hidden,
            got.stack.layers,
            got.multimax
        ),
        (want.stack.vocab, want.stack.hidden, want.stack.layers, true)
    );
    assert_eq!(
        (got.layers[0], got.layers[7], got.layers[42]),
        (Mixing::Hca, Mixing::Mla, Mixing::Mla)
    );
}

#[test]
fn rules_cover_graphs() {
    let c = Config::ernie55_small();
    for (rotated, g) in [
        (false, stepper::<Moe>(&c)),
        (true, stepper::<RotatedMoe>(&c)),
    ] {
        let mut expected: Vec<String> = g.weights.iter().map(|w| path_string(&w.path)).collect();
        let mut actual: Vec<String> = rules_with(&c, rotated, &HashSet::new())
            .into_iter()
            .map(|(k, _)| k)
            .collect();
        expected.sort();
        actual.sort();
        assert_eq!(actual, expected, "rotated={rotated}");
    }
    let ex = rules_with(&c, true, &HashSet::from([1usize]));
    assert!(ex.iter().any(|(k, v)| {
        k == "layers.1.moe.shared.gate" && v == "model.layers.1.mlp.shared_experts.gate_proj"
    }));
}

struct MockOffer {
    slices: Vec<Slice>,
    floats: HashMap<String, Vec<f32>>,
}

impl Offer for MockOffer {
    fn slices(&self) -> Vec<Slice> {
        self.slices.clone()
    }
    fn floats(&self, name: &str) -> Result<Vec<f32>, CkptError> {
        self.floats
            .get(name)
            .cloned()
            .ok_or_else(|| CkptError::Missing(name.into()))
    }
    fn packed(&self, name: &str) -> Result<Vec<u8>, CkptError> {
        let v = self.floats(name)?;
        Ok(v.iter().flat_map(|x| x.to_le_bytes()).collect())
    }
}

#[test]
fn transposes_mhc_projections() {
    let name = "model.mhc_contract.hc_head_fn";
    let slice = Slice {
        name: name.into(),
        shape: vec![3, 2],
        stored: Stored::F32,
    };
    let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let mock = MockOffer {
        slices: vec![slice],
        floats: HashMap::from([(name.into(), data)]),
    };
    let offer = ErnieOffer::with_rope(Box::new(mock), &Config::ernie55_small());
    assert_eq!(offer.slices()[0].shape, vec![2, 3]);
    assert_eq!(
        offer.floats(name).unwrap(),
        vec![1.0, 3.0, 5.0, 2.0, 4.0, 6.0]
    );
    let to_f32 = |b: Vec<u8>| -> Vec<f32> {
        b.as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect()
    };
    assert_eq!(
        to_f32(offer.packed(name).unwrap()),
        vec![1.0, 3.0, 5.0, 2.0, 4.0, 6.0]
    );
    assert_eq!(
        to_f32(offer.packed_rows(name, (0, 1)).unwrap()),
        vec![1.0, 3.0, 5.0]
    );
    assert_eq!(
        to_f32(offer.packed_rows(name, (1, 1)).unwrap()),
        vec![2.0, 4.0, 6.0]
    );
    assert!(offer.packed_rows(name, (1, 2)).is_err());
    assert!(offer.packed_axis(name, 1, (0, 1)).is_err());
    assert!(offer.packed_axes(name, (0, 1), (1, 0, 1)).is_err());
    assert!(offer.packed_share(name, (0, 1)).is_err());
    let cos = offer.floats("__ernie55.hca_cos").unwrap();
    let sin = offer.floats("__ernie55.hca_sin").unwrap();
    assert_eq!((cos.len(), sin.len(), cos[0], sin[0]), (128, 128, 1.0, 0.0));
    assert_eq!(
        to_f32(offer.packed_rows("__ernie55.hca_cos", (1, 1)).unwrap()),
        cos[8..16]
    );
    assert!(offer.packed_rows("__ernie55.hca_cos", (15, 2)).is_err());
    assert_eq!(mlp_shared_layers(&offer.slices()), HashSet::new());
}
