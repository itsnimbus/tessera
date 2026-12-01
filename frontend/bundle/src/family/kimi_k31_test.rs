use super::kimi_k31::{KimiOffer, mlp_shared_layers, parse_config, rules_with};
use crate::arch::spot;
use std::collections::{HashMap, HashSet};
use tessera_checkpoint::{Error as CkptError, Offer, Slice, Stored};
use tessera_engine::PathSeg;
use tessera_engine::kimi_k31::{Config, Mixing, Moe, RotatedMoe, stepper};

fn path_string(segs: &[PathSeg]) -> String {
    segs.iter()
        .map(|s| match s {
            PathSeg::Field(f) => f.to_string(),
            PathSeg::Index(i) => i.to_string(),
        })
        .collect::<Vec<_>>()
        .join(".")
}

const SAMPLE_VLM: &str = r#"{
  "architectures": ["KimiK31ForConditionalGeneration"],
  "model_type": "kimi_k31",
  "text_config": {
    "architectures": ["KimiLinearForCausalLM"],
    "model_type": "kimi_linear",
    "vocab_size": 163840,
    "hidden_size": 7168,
    "num_hidden_layers": 93,
    "num_attention_heads": 96,
    "v_head_dim": 128,
    "intermediate_size": 33792,
    "moe_intermediate_size": 3072,
    "first_k_dense_replace": 1,
    "num_shared_experts": 2,
    "routed_expert_hidden_size": 3584,
    "num_experts": 896,
    "num_experts_per_token": 16,
    "routed_scaling_factor": 1.0,
    "q_lora_rank": 1536,
    "kv_lora_rank": 512,
    "qk_nope_head_dim": 128,
    "qk_rope_head_dim": 64,
    "attn_res_block_size": 12,
    "activation_situ_beta": 4.0,
    "activation_situ_linear_beta": 25.0,
    "rms_norm_eps": 1e-5,
    "dsa_config": {
      "index_num_heads": 32,
      "index_head_dim": 128,
      "index_topk": 2048
    },
    "linear_attn_config": {
      "full_attn_layers": [4,8,12,16,20,24,28,32,36,40,44,48,52,56,60,64,68,72,76,80,84,88,92,93],
      "short_conv_kernel_size": 4,
      "gate_lower_bound": -5.0
    }
  }
}"#;

#[test]
fn spot_and_parse() {
    assert_eq!(spot(SAMPLE_VLM).unwrap().name, "kimi_k31");
    let got = parse_config(SAMPLE_VLM, [4, 1024]).unwrap();
    let want = Config::kimi_k31(4, 1024);
    assert_eq!(got.stack.vocab, want.stack.vocab);
    assert_eq!(got.stack.hidden, want.stack.hidden);
    assert_eq!(got.stack.layers, want.stack.layers);
    assert_eq!(got.dense_ffn, want.dense_ffn);
    assert_eq!(got.shared_ffn, want.shared_ffn);
    assert_eq!(got.routed_hidden, want.routed_hidden);
    assert_eq!(got.experts, want.experts);
    assert_eq!(got.top_k, want.top_k);
    assert_eq!(got.attn_res_block, want.attn_res_block);
    assert_eq!(got.layers, want.layers);
    assert_eq!(got.layers[3], Mixing::Mla);
    assert_eq!(got.layers[92], Mixing::Mla);
}

#[test]
fn rules_cover_graphs() {
    let c = Config::kimi_k31_small();
    for rotated in [false, true] {
        let g = if rotated {
            stepper::<RotatedMoe>(&c)
        } else {
            stepper::<Moe>(&c)
        };
        let mapped: HashSet<String> =
            rules_with(&c, rotated, "language_model.model", &HashSet::new())
                .into_iter()
                .map(|(k, _)| k)
                .collect();
        for w in &g.weights {
            let p = path_string(&w.path);
            assert!(
                mapped.contains(&p),
                "rotated={rotated}: unmapped weight {p}"
            );
        }
        assert_eq!(
            mapped.len(),
            g.weights.len(),
            "rotated={rotated}: extra rules"
        );
    }
    let mlp_shared = HashSet::from([1usize]);
    let plain = rules_with(&c, true, "model", &mlp_shared);
    assert!(plain.iter().any(|(k, v)| k == "head" && v == "lm_head"));
    assert!(plain.iter().any(|(k, v)| k == "layers.1.moe.shared.gate"
        && v == "model.layers.1.mlp.shared_experts.gate_proj"));
    assert!(plain.iter().any(|(k, v)| k == "layers.2.moe.shared.gate"
        && v == "model.layers.2.block_sparse_moe.shared_experts.gate_proj"));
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
        Ok(self
            .floats(name)?
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect())
    }
}

fn eval_dim(d: &tessera_engine::DimExpr, g: &tessera_engine::Graph) -> usize {
    use tessera_engine::DimExpr::*;
    match d {
        Const(n) => *n as usize,
        Dim(name) => g.dims.iter().find(|x| x.name == *name).unwrap().size.max() as usize,
        Add(a, b) => eval_dim(a, g) + eval_dim(b, g),
        Mul(a, b) => eval_dim(a, g) * eval_dim(b, g),
    }
}

#[test]
fn resolve_padded_and_mixed() {
    let c = Config::kimi_k31_small();
    let heads = c.stack.heads as usize;
    let g = stepper::<Moe>(&c);
    let want_mlp = HashSet::from([1usize]);
    let rule_map: HashMap<String, String> =
        rules_with(&c, false, "language_model.model", &want_mlp)
            .into_iter()
            .collect();
    let padded_a: Vec<f32> = (0..heads * 2)
        .map(|i| if i < heads { i as f32 + 1.5 } else { 99.0 })
        .collect();
    let unpadded_a: Vec<f32> = (0..heads).map(|i| -(i as f32 + 1.0)).collect();
    let (mut slices, mut floats) = (Vec::new(), HashMap::new());
    for w in &g.weights {
        let p = path_string(&w.path);
        let stem = &rule_map[&p];
        let shape: Vec<usize> = w.ty.shape.0.iter().map(|d| eval_dim(d, &g)).collect();
        if let Some((pre, post)) = stem.split_once("{}") {
            let sub = shape[1..].to_vec();
            let n: usize = sub.iter().product();
            for e in 0..shape[0] {
                let name = format!("{pre}{e}{post}.weight");
                slices.push(Slice {
                    name: name.clone(),
                    shape: sub.clone(),
                    stored: Stored::F32,
                });
                floats.insert(name, vec![0.25; n]);
            }
            continue;
        }
        let raw = stem.ends_with("A_log")
            || stem.ends_with("dt_bias")
            || stem.ends_with("e_score_correction_bias")
            || stem.ends_with("k_norm.bias");
        let name = if raw {
            stem.clone()
        } else {
            format!("{stem}.weight")
        };
        let (s_shape, data) = match p.as_str() {
            "layers.0.kda.a_log" => (vec![heads * 2], padded_a.clone()),
            "layers.1.kda.a_log" => (vec![heads], unpadded_a.clone()),
            _ => {
                let n: usize = shape.iter().product();
                (shape, vec![0.5; n])
            }
        };
        slices.push(Slice {
            name: name.clone(),
            shape: s_shape,
            stored: Stored::F32,
        });
        floats.insert(name, data);
    }
    let offer = KimiOffer::new(Box::new(MockOffer { slices, floats }), heads);
    let p_name = "language_model.model.layers.0.self_attn.A_log";
    assert!(offer.filed(p_name).is_none());
    let got_mlp = mlp_shared_layers(&offer.slices(), "language_model.model");
    assert_eq!(got_mlp, want_mlp);
    let rules = rules_with(&c, false, "language_model.model", &got_mlp);
    crate::pins(&g, &offer, c.stack.layers, &[&rules]).unwrap();
    let (loaded, _) = crate::pull_shared(&g, &offer, c.stack.layers, &[&rules], &|_| None).unwrap();
    let by_path: HashMap<String, Vec<f32>> = g
        .weights
        .iter()
        .zip(loaded)
        .map(|(w, wt)| {
            let vals = match wt {
                tessera_engine::Weight::Floats(t) => t.floats().unwrap().to_vec(),
                tessera_engine::Weight::Packed(_, b) => b
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect(),
                tessera_engine::Weight::Filed(_, _) => panic!("unexpected filed weight"),
            };
            (path_string(&w.path), vals)
        })
        .collect();
    assert_eq!(by_path["layers.0.kda.a_log"], padded_a[..heads]);
    assert_eq!(by_path["layers.1.kda.a_log"], unpadded_a);
}
