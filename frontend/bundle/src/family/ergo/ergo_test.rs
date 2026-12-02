use super::{ErgoOffer, parse_config, rules};
use crate::family::mla::has_rotated_experts;
use crate::names::resolve;
use std::collections::HashMap;
use tessera_checkpoint::{Error as CpError, Offer, Slice, Stored};
use tessera_engine::block;
use tessera_engine::ergo::{Config, program, program_rotated, stepper, stepper_rotated};
use tessera_engine::storage::Form;
use tessera_engine::trellis::{self, Codebook};

struct MemOffer {
    slices: Vec<Slice>,
    floats: HashMap<String, Vec<f32>>,
    packed: HashMap<String, Vec<u8>>,
}

impl Offer for MemOffer {
    fn slices(&self) -> Vec<Slice> {
        self.slices.clone()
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
}

fn push(out: &mut Vec<Slice>, prefix: &str, items: &[(&str, Vec<usize>, Stored)]) {
    for (name, shape, stored) in items {
        let full = if prefix.is_empty() {
            (*name).to_string()
        } else {
            format!("{prefix}.{name}")
        };
        out.push(Slice {
            name: full,
            shape: shape.clone(),
            stored: *stored,
        });
    }
}

fn push_trunk(out: &mut Vec<Slice>, c: &Config, hf: bool) {
    let (v, h) = (c.stack.vocab as usize, c.stack.hidden as usize);
    let names = if hf {
        [
            "model.embed_tokens.weight",
            "model.norm.weight",
            "lm_head.weight",
        ]
    } else {
        ["tok_embeddings.weight", "norm.weight", "output.weight"]
    };
    push(
        out,
        "",
        &[
            (names[0], vec![v, h], Stored::F32),
            (names[1], vec![h], Stored::F32),
            (names[2], vec![v, h], Stored::BF16),
        ],
    );
}

fn push_layer_attn(out: &mut Vec<Slice>, p: &str, c: &Config, hf: bool) {
    let h = c.stack.hidden as usize;
    let q = (c.stack.heads * c.stack.head_dim) as usize;
    let kv = (c.kv_heads * c.stack.head_dim) as usize;
    let hd = c.stack.head_dim as usize;
    let specs: &[(&str, Vec<usize>, Stored)] = if hf {
        &[
            ("input_layernorm.weight", vec![h], Stored::F32),
            (
                "self_attn.qkv_proj.weight",
                vec![q + 2 * kv, h],
                Stored::BF16,
            ),
            ("self_attn.q_norm.weight", vec![hd], Stored::F32),
            ("self_attn.k_norm.weight", vec![hd], Stored::F32),
            ("self_attn.o_proj.weight", vec![h, q], Stored::BF16),
            ("post_attention_layernorm.weight", vec![h], Stored::F32),
            ("attention_residual_gate", vec![h], Stored::F32),
            ("pre_feedforward_layernorm.weight", vec![h], Stored::F32),
            ("post_feedforward_layernorm.weight", vec![h], Stored::F32),
            ("feedforward_residual_gate", vec![h], Stored::F32),
        ]
    } else {
        &[
            ("attention_norm.weight", vec![h], Stored::F32),
            ("attention.wqkv.weight", vec![q + 2 * kv, h], Stored::BF16),
            ("attention.q_norm.weight", vec![hd], Stored::F32),
            ("attention.k_norm.weight", vec![hd], Stored::F32),
            ("attention.wo.weight", vec![h, q], Stored::BF16),
            ("post_attention_norm.weight", vec![h], Stored::F32),
            ("post_attention_residual.scale", vec![h], Stored::F32),
            ("ffn_norm.weight", vec![h], Stored::F32),
            ("post_ffn_norm.weight", vec![h], Stored::F32),
            ("post_ffn_residual.scale", vec![h], Stored::F32),
        ]
    };
    push(out, p, specs);
}

fn push_dense_mlp(out: &mut Vec<Slice>, p: &str, c: &Config, hf: bool) {
    let (h, df) = (c.stack.hidden as usize, c.dense_ffn as usize);
    let (up, down) = if hf {
        ("mlp.up_proj.weight", "mlp.down_proj.weight")
    } else {
        ("feed_forward.up.weight", "feed_forward.down.weight")
    };
    push(
        out,
        p,
        &[
            (up, vec![df, h], Stored::BF16),
            (down, vec![h, df], Stored::BF16),
        ],
    );
}

fn mock_official(c: &Config, expert_stored: Stored) -> MemOffer {
    let (h, q, kv) = (
        c.stack.hidden as usize,
        (c.stack.heads * c.stack.head_dim) as usize,
        (c.kv_heads * c.stack.head_dim) as usize,
    );
    let (sf, ef, e) = (
        c.shared_ffn as usize,
        c.stack.ffn as usize,
        c.experts as usize,
    );
    let mut slices = Vec::new();
    push_trunk(&mut slices, c, false);
    let mut floats = HashMap::new();
    let mut packed = HashMap::new();
    let qkv_vals: Vec<f32> = (0..(q + 2 * kv) * h).map(|i| i as f32).collect();
    let router_vals: Vec<f32> = (0..h * e).map(|i| i as f32).collect();
    let up_vals: Vec<f32> = (0..e * h * ef).map(|i| i as f32).collect();
    for l in 0..c.stack.layers as usize {
        let p = format!("layers.{l}");
        if l == 0 {
            let wqkv = format!("{p}.attention.wqkv.weight");
            floats.insert(wqkv.clone(), qkv_vals.clone());
            packed.insert(wqkv, tessera_engine::storage::Bf16.pack(&qkv_vals));
        }
        push_layer_attn(&mut slices, &p, c, false);
        if (l as u64) < c.dense_layers {
            push_dense_mlp(&mut slices, &p, c, false);
        } else {
            let quant = !matches!(expert_stored.name(), "bf16" | "f32" | "f16");
            let (up_shape, down_shape) = if quant {
                (vec![e, ef, h], vec![e, h, ef])
            } else {
                (vec![e, h, ef], vec![e, ef, h])
            };
            if l == 1 {
                let gk = format!("{p}.feed_forward.gate_kernel");
                floats.insert(gk.clone(), router_vals.clone());
                packed.insert(gk, tessera_engine::storage::Bf16.pack(&router_vals));
                if !quant {
                    let up = format!("{p}.feed_forward.up_proj.weight");
                    floats.insert(up.clone(), up_vals.clone());
                    packed.insert(up, tessera_engine::storage::Bf16.pack(&up_vals));
                }
            }
            push(
                &mut slices,
                &p,
                &[
                    ("feed_forward.gate_kernel", vec![h, e], Stored::BF16),
                    ("feed_forward.router_bias", vec![e], Stored::F32),
                    ("feed_forward.up_proj.weight", up_shape, expert_stored),
                    ("feed_forward.down_proj.weight", down_shape, expert_stored),
                    (
                        "feed_forward.expert_output_norm.scale",
                        vec![e, h],
                        Stored::F32,
                    ),
                    ("feed_forward.shared_up_proj", vec![h, sf], Stored::BF16),
                    ("feed_forward.shared_down_proj", vec![sf, h], Stored::BF16),
                    (
                        "feed_forward.shared_expert_output_norm.scale",
                        vec![h],
                        Stored::F32,
                    ),
                ],
            );
        }
    }
    MemOffer {
        slices,
        floats,
        packed,
    }
}

fn mock_exlr8(c: &Config, hf: bool) -> MemOffer {
    let (h, sf, ef, e) = (
        c.stack.hidden as usize,
        c.shared_ffn as usize,
        c.stack.ffn as usize,
        c.experts as usize,
    );
    let routed = Stored::Form(trellis::form_for_half(6, Codebook::Mul1).unwrap());
    let shared = Stored::Form(trellis::turned_for_half(8, Codebook::Mul1).unwrap());
    let mut slices = Vec::new();
    push_trunk(&mut slices, c, hf);
    for l in 0..c.stack.layers as usize {
        let p = if hf {
            format!("model.layers.{l}")
        } else {
            format!("layers.{l}")
        };
        push_layer_attn(&mut slices, &p, c, hf);
        if (l as u64) < c.dense_layers {
            push_dense_mlp(&mut slices, &p, c, hf);
            continue;
        }
        let meta: &[(&str, Vec<usize>, Stored)] = if hf {
            &[
                ("mlp.gate.linear.weight", vec![e, h], Stored::BF16),
                ("mlp.gate.e_score_correction_bias", vec![e], Stored::F32),
                (
                    "mlp.experts.post_expert_norm.weight",
                    vec![e, h],
                    Stored::F32,
                ),
                ("mlp.shared_experts.norm.weight", vec![h], Stored::F32),
            ]
        } else {
            &[
                ("feed_forward.gate_kernel", vec![h, e], Stored::BF16),
                ("feed_forward.router_bias", vec![e], Stored::F32),
                (
                    "feed_forward.expert_output_norm.scale",
                    vec![e, h],
                    Stored::F32,
                ),
                (
                    "feed_forward.shared_expert_output_norm.scale",
                    vec![h],
                    Stored::F32,
                ),
            ]
        };
        push(&mut slices, &p, meta);
        push(
            &mut slices,
            &p,
            &[
                ("mlp.experts.signs_in", vec![h], Stored::F32),
                ("mlp.experts.signs_out", vec![h], Stored::F32),
                ("mlp.experts.up.weight", vec![e, ef, h], routed),
                ("mlp.experts.up.su", vec![e, h], Stored::F32),
                ("mlp.experts.up.sv", vec![e, ef], Stored::F32),
                ("mlp.experts.down.weight", vec![e, h, ef], routed),
                ("mlp.experts.down.su", vec![e, ef], Stored::F32),
                ("mlp.experts.down.sv", vec![e, h], Stored::F32),
                ("mlp.shared_experts.up_proj.weight", vec![sf, h], shared),
                ("mlp.shared_experts.down_proj.weight", vec![h, sf], shared),
            ],
        );
    }
    MemOffer {
        slices,
        floats: HashMap::new(),
        packed: HashMap::new(),
    }
}

#[test]
fn release_config_parses() {
    let json = r#"{
        "architectures": ["ErgoForCausalLM"],
        "first_dense_intermediate_size": 32768,
        "global_attention_every_n_layers": 4,
        "global_attention_scale": null,
        "head_dim": 128,
        "hidden_size": 8192,
        "intermediate_size": 4096,
        "local_attention_window": 512,
        "model_type": "ergo",
        "moe_expert_output_rms_norm": true,
        "moe_intermediate_size": 4096,
        "moe_latent_size": 0,
        "moe_load_balance_strategy": "deepseek",
        "moe_routed_scaling_factor": 2.8284271247461903,
        "moe_routing_method": "sigmoid_topk",
        "num_attention_heads": 64,
        "num_dense_blocks": 1,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "num_hidden_layers": 64,
        "num_key_value_heads": 8,
        "rms_norm_eps": 1e-12,
        "rope_theta": 1000000.0,
        "shared_intermediate_size": 8192,
        "tie_word_embeddings": false,
        "vocab_size": 262144
    }"#;
    let c = parse_config(json, [1, 1024]).unwrap();
    assert_eq!(c.stack.layers, 64);
    assert_eq!(c.dense_layers, 1);
    assert_eq!(c.window, 512);
    assert_eq!(c.full_layers.iter().filter(|&&f| f).count(), 16);
    assert!(c.full_layers[3] && !c.full_layers[0] && c.full_layers[63]);
}

#[test]
fn offer_resolves_and_transforms() {
    let mut c = Config::ergo_small();
    c.stack.ffn = 32;
    for stored in [
        Stored::BF16,
        Stored::Form(&block::MXFP4),
        Stored::Form(&block::MXFP8),
    ] {
        let offer = ErgoOffer::new(Box::new(mock_official(&c, stored)), &c);
        let slices = offer.slices();
        let r = rules(&c, &slices);
        let g = program(&c);
        let claims = resolve(&g, &slices, &[&r]).unwrap();
        assert_eq!(claims.len(), g.weights.len());
        let sg = stepper(&c);
        assert_eq!(
            resolve(&sg, &slices, &[&r]).unwrap().len(),
            sg.weights.len()
        );
        if stored == Stored::BF16 {
            let (h, e, ef) = (
                c.stack.hidden as usize,
                c.experts as usize,
                c.stack.ffn as usize,
            );
            let q = offer.floats("layers.0.attention.wq.weight").unwrap();
            let k = offer.floats("layers.0.attention.wk.weight").unwrap();
            assert_eq!(q[0], 0.0);
            assert_eq!(
                k[0],
                (c.stack.heads * c.stack.head_dim * c.stack.hidden) as f32
            );
            let gk = offer.floats("layers.1.feed_forward.gate_kernel").unwrap();
            assert_eq!(gk[1], e as f32);
            let up = offer
                .floats("layers.1.feed_forward.up_proj.weight")
                .unwrap();
            assert_eq!(up[1], ef as f32);
            let row1 = offer
                .packed_rows("layers.1.feed_forward.up_proj.weight", (1, 1))
                .unwrap();
            assert_eq!(row1.len(), ef * h * 2);
        }
    }
}

#[test]
fn exlr8_rotated_resolves() {
    let mut c = Config::ergo_small();
    c.stack.hidden = 128;
    c.stack.ffn = 128;
    c.shared_ffn = 128;
    for hf in [false, true] {
        let offer = ErgoOffer::new(Box::new(mock_exlr8(&c, hf)), &c);
        let slices = offer.slices();
        assert!(has_rotated_experts(&slices));
        let r = rules(&c, &slices);
        let g = program_rotated(&c);
        assert_eq!(resolve(&g, &slices, &[&r]).unwrap().len(), g.weights.len());
        let sg = stepper_rotated(&c);
        assert_eq!(
            resolve(&sg, &slices, &[&r]).unwrap().len(),
            sg.weights.len()
        );
    }
}
