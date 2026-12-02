use crate::arch::{Ask, spot};
use crate::family::mla::{config, rules};
use crate::family::qwen4_exp::{parse_config, ple, prefix_of, rules as qwen4_rules, rules_with};
use crate::names::resolve;
use crate::{Overrides, Stream, Weights};
use std::collections::HashMap;
use tessera_checkpoint::{Slice, Stored};
use tessera_engine::PathSeg;
use tessera_engine::Weight;
use tessera_engine::mla::{RotatedMoe, program};
use tessera_engine::qwen4_exp::{DenseMlp, program as qwen4_program};

/// Two layers, one routed with two experts, both indexing.
const CONFIG: &str = r#"{
  "vocab_size": 64, "hidden_size": 128, "num_hidden_layers": 2,
  "num_attention_heads": 2, "q_lora_rank": 32, "kv_lora_rank": 32,
  "qk_nope_head_dim": 16, "qk_rope_head_dim": 16, "v_head_dim": 32,
  "intermediate_size": 128, "moe_intermediate_size": 128,
  "n_routed_experts": 2, "num_experts_per_tok": 2, "first_k_dense_replace": 1,
  "routed_scaling_factor": 2.5, "rope_parameters": {"rope_theta": 8000000},
  "rms_norm_eps": 1e-5, "index_n_heads": 2, "index_head_dim": 32,
  "index_topk": 4, "index_topk_freq": 1
}"#;

/// One f32 slice shaped like weight `at` in `g`.
fn weight_slice(g: &tessera_engine::Graph, at: usize, name: String) -> Slice {
    let axis = |e: &tessera_engine::DimExpr| e.value(&g.dims, &|_| None).unwrap() as usize;
    let shape = g.weights[at].ty.shape.0.iter().map(axis).collect();
    Slice {
        name,
        shape,
        stored: Stored::F32,
    }
}

/// Every weight finds the slice an exlr8 release names.
#[test]
fn rotated_names_resolve() {
    let c = config(CONFIG, 1, 8).unwrap();
    assert!(c.index.unwrap().rope_interleave);
    let split = CONFIG.replace(
        r#""index_topk_freq": 1"#,
        r#""index_topk_freq": 1, "indexer_rope_interleave": false"#,
    );
    assert!(!config(&split, 1, 8).unwrap().index.unwrap().rope_interleave);
    let g = program::<RotatedMoe>(&c);
    let rules = rules(&c, true);
    let mut slices = Vec::new();
    for (at, w) in g.weights.iter().enumerate() {
        let seg = |s: &PathSeg| match s {
            PathSeg::Field(f) => f.clone(),
            PathSeg::Index(i) => i.to_string(),
        };
        let mut path: Vec<String> = w.path.iter().map(seg).collect();
        let part = path
            .last()
            .filter(|p| ["w", "suh", "svh"].contains(&p.as_str()))
            .cloned();
        if part.is_some() {
            path.pop();
        }
        let (_, stem) = rules.iter().find(|(p, _)| *p == path.join(".")).unwrap();
        let bare = ["bias", ".su", ".sv", "signs_in", "signs_out"];
        let name = match part.as_deref() {
            Some("w") => format!("{stem}.codes"),
            Some(end) => format!("{stem}.{end}"),
            None if bare.iter().any(|b| stem.ends_with(b)) => stem.clone(),
            None => format!("{stem}.weight"),
        };
        slices.push(weight_slice(&g, at, name));
    }
    let claims = resolve(&g, &slices, &[&rules]).unwrap();
    assert_eq!(claims.len(), g.weights.len());
    let at = "model.layers.1.mlp.";
    assert!(
        slices
            .iter()
            .any(|s| s.name == format!("{at}experts.down.su"))
    );
    assert!(
        slices
            .iter()
            .any(|s| s.name == format!("{at}shared_experts.up_proj.weight"))
    );
}

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

/// A two-layer `qwen4_exp` config with PLE on the second layer.
const QWEN4_EXP: &str = r#"{
  "architectures": ["Qwen4ExpForConditionalGeneration"],
  "model_type": "qwen4_exp",
  "text_config": {
    "vocab_size": 16, "hidden_size": 16, "num_hidden_layers": 2,
    "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 8,
    "moe_intermediate_size": 8, "shared_expert_intermediate_size": 8,
    "layer_types": ["linear_attention", "full_attention"],
    "linear_num_key_heads": 2, "linear_num_value_heads": 4,
    "linear_key_head_dim": 4, "linear_value_head_dim": 4, "linear_conv_kernel_dim": 4,
    "partial_rotary_factor": 0.5,
    "rope_parameters": {"rope_theta": 10000, "partial_rotary_factor": 0.5},
    "rms_norm_eps": 1e-6, "hc_count": 4, "hc_lowrank": 8,
    "num_experts": 4, "num_experts_per_tok": 2,
    "ple_layer_ids": [2], "ple_embed_dim": 12, "ple_conv_kernel_size": 4,
    "ngram_size": 4, "heads_per_ngram": 2,
    "eos_token_id": 15, "hidden_act": "silu", "attention_bias": false,
    "output_gate_type": "sigmoid", "tie_word_embeddings": false
  }
}"#;

/// Integer tensors by name, and no weights.
struct Ints(HashMap<String, Vec<i64>>);

impl Stream for Ints {
    fn stream(
        &self,
        _: &dyn Fn(u32) -> Option<tessera_engine::WeightShare>,
        _: &mut dyn FnMut(u32, Weight) -> Result<()>,
    ) -> Result<()> {
        Ok(())
    }

    fn i64s(&self, name: &str) -> Result<Vec<i64>> {
        Ok(self.0.get(name).ok_or(name)?.clone())
    }
}

#[test]
fn config_reads_ple() {
    let c = parse_config(QWEN4_EXP, [1, 16]).unwrap();
    let p = c.ple.unwrap();
    assert_eq!((p.layer, p.dim, p.dilation, p.heads), (1, 12, 4, 6));
    let rules = qwen4_rules(&c, false);
    assert!(rules.iter().any(|(from, _)| from == "layers.1.ple.conv"));
    assert!(
        !rules
            .iter()
            .any(|(from, _)| from.starts_with("layers.0.ple"))
    );
}

#[test]
fn ple_sizes_from_config() {
    let dir = tessera_testkit::scratch(&format!("{}-qwen4-exp-ple", std::process::id()));
    std::fs::create_dir_all(dir.join("ple")).unwrap();
    std::fs::write(dir.join("ple/exlr8-ple-L001.bin"), [0u8; 4]).unwrap();
    let overrides = Overrides::default();
    let ask = Ask::plain(&dir, [1, 16], &overrides, QWEN4_EXP);
    let base = "model.language_model.layers.1.ple.ple_embedding";
    let ints = |multipliers: usize| {
        let mut by = HashMap::new();
        by.insert(format!("{base}.layer_multipliers"), vec![3; multipliers]);
        by.insert(format!("{base}.ngram_heads_offsets"), (0..6).collect());
        by.insert(format!("{base}.ngram_heads_vocab_sizes"), vec![1; 6]);
        Weights::Streamed(Box::new(Ints(by)))
    };
    let got = ple(&ask, &ints(4)).unwrap().unwrap();
    assert_eq!(
        (got.heads(), got.row_dim, got.tables[0].multipliers.len()),
        (6, 2, 4)
    );
    assert!(ple(&ask, &ints(3)).is_err());
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn module_picks_manifest() {
    let dir = tessera_testkit::scratch(&format!("{}-module-manifest", std::process::id()));
    std::fs::create_dir_all(dir.join("dense")).unwrap();
    std::fs::create_dir_all(dir.join("manifests")).unwrap();
    let header = br#"{"__metadata__":{"format":"pt"}}"#;
    let mut st = Vec::from((header.len() as u64).to_le_bytes());
    st.extend_from_slice(header);
    std::fs::write(dir.join("dense/exlr8-vocab.safetensors"), &st).unwrap();
    std::fs::write(dir.join("manifests/exlr8-manifest-a.json"), "{}").unwrap();
    std::fs::write(dir.join("manifests/exlr8-manifest-b.json"), "{}").unwrap();
    let overrides = Overrides::default();
    let none = crate::module_ask(&dir, [1, 16], &[], &overrides, "{}", None);
    let err = crate::offer(none.dir, none.manifest).err().unwrap();
    assert!(err.to_string().contains("pick one"), "got: {err}");
    let picked = crate::module_ask(&dir, [1, 16], &[], &overrides, "{}", Some("a"));
    assert!(crate::offer(picked.dir, picked.manifest).is_ok());
    let qh_hdr = br#"{"__metadata__":{"format":"exlr8-v4-manifest","manifest":"{}"}}"#;
    let mut qh = Vec::from((qh_hdr.len() as u64).to_le_bytes());
    qh.extend_from_slice(qh_hdr);
    std::fs::write(dir.join("manifests/exlr8-manifest-qh.safetensors"), &qh).unwrap();
    let safe = crate::module_ask(&dir, [1, 16], &[], &overrides, "{}", Some("qh"));
    assert!(crate::offer(safe.dir, safe.manifest).is_ok());
    std::fs::write(dir.join("manifests/exlr8-manifest-qh.json"), "{}").unwrap();
    let dup = crate::module_ask(&dir, [1, 16], &[], &overrides, "{}", Some("qh"));
    let err = crate::offer(dup.dir, dup.manifest).err().unwrap();
    assert!(err.to_string().contains("ambiguous manifest"), "got: {err}");
    std::fs::remove_dir_all(dir).unwrap();
}

/// Writes a mixed NVFP4/MXFP8/BF16 `qwen4_exp` checkpoint with FP8 PLE.
fn write_nvfp4_qwen4(dir: &std::path::Path) {
    use serde_json::json;
    use tessera_engine::storage::Form;
    use tessera_engine::{Bf16, E4M3, block};

    let cfg = r#"{"model_type":"qwen4_exp","vocab_size":32,"hidden_size":32,"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":16,"moe_intermediate_size":16,"shared_expert_intermediate_size":16,"num_experts":2,"num_experts_per_tok":1,"hc_count":4,"hc_lowrank":8,"linear_num_key_heads":2,"linear_num_value_heads":4,"linear_key_head_dim":8,"linear_value_head_dim":8,"linear_conv_kernel_dim":4,"layer_types":["linear_attention","full_attention"],"partial_rotary_factor":0.5,"rope_theta":10000.0,"rms_norm_eps":1e-6,"ple_layer_ids":[2],"ple_embed_dim":32,"ple_conv_kernel_size":4,"ngram_size":3,"heads_per_ngram":8,"eos_token_id":15,"tie_word_embeddings":false}"#;
    std::fs::write(dir.join("config.json"), cfg).unwrap();
    std::fs::write(
        dir.join("tokenizer.json"),
        r#"{"version":"1.0","model":{"type":"BPE","vocab":{"a":0,"b":1},"merges":[]}}"#,
    )
    .unwrap();
    std::fs::write(dir.join("tokenizer_config.json"), "{}").unwrap();
    let c = parse_config(cfg, [1, 8]).unwrap();
    let g = tessera_engine::qwen4_exp::stepper::<tessera_engine::qwen4_exp::Moe>(&c);
    let rules = qwen4_rules(&c, false);
    let (mut hdr, mut data) = (serde_json::Map::new(), Vec::new());
    let mut add = |k: String, dt: &str, sh: Vec<usize>, b: &[u8]| {
        let a = data.len();
        data.extend_from_slice(b);
        hdr.insert(
            k,
            json!({"dtype": dt, "shape": sh, "data_offsets": [a, data.len()]}),
        );
    };
    let split_nvfp4 = |vals: &[f32]| {
        let p = block::NVFP4.pack(vals);
        let (mut s, mut q) = (Vec::new(), Vec::new());
        for blk in p[4..].as_chunks::<9>().0 {
            s.push(blk[0]);
            q.extend_from_slice(&blk[1..]);
        }
        (q, s, p[..4].to_vec())
    };
    let (mut qkv_buf, mut qkv_rows) = (Vec::new(), 0usize);
    let (mut conv_buf, mut conv_rows) = (Vec::new(), 0usize);
    for (idx, w) in g.weights.iter().enumerate() {
        let path = PathSeg::dotted(&w.path);
        let stem = rules.iter().find(|(p, _)| *p == path).unwrap().1.clone();
        let sh: Vec<usize> =
            w.ty.shape
                .0
                .iter()
                .map(|e| e.value(&g.dims, &|_| None).unwrap() as usize)
                .collect();
        let len: usize = sh.iter().product();
        let vals: Vec<f32> = (0..len)
            .map(|i| (((i + idx) % 15) as f32 - 7.0) * 0.02)
            .collect();
        if stem.contains("layers.0.mlp.experts.{}.") {
            // Stacked 3D bare experts (fused gate_up_proj + bare down_proj).
            if stem.ends_with(".up_proj") {
                continue;
            }
            let is_gate = stem.ends_with(".gate_proj");
            let rows = if is_gate { sh[1] * 2 } else { sh[1] };
            let (mut all_q, mut all_s, mut all_h) = (Vec::new(), Vec::new(), Vec::new());
            for e in 0..sh[0] {
                let mut ev = vals[e * sh[1] * sh[2]..(e + 1) * sh[1] * sh[2]].to_vec();
                if is_gate {
                    ev.extend_from_slice(&vals[e * sh[1] * sh[2]..(e + 1) * sh[1] * sh[2]]);
                }
                let (q, s, h) = split_nvfp4(&ev);
                all_q.extend(q);
                all_s.extend(s);
                all_h.extend(h);
            }
            let base = stem
                .replace(".{}.gate_proj", ".gate_up_proj")
                .replace(".{}.down_proj", ".down_proj");
            add(base.clone(), "U8", vec![sh[0], rows, sh[2] / 2], &all_q);
            add(
                format!("{base}_scale"),
                "F8_E4M3",
                vec![sh[0], rows, sh[2] / 16],
                &all_s,
            );
            add(format!("{base}_scale_2"), "F32", vec![sh[0]], &all_h);
        } else if stem.contains(".mlp.experts.{}.") {
            for e in 0..sh[0] {
                let (q, s, h) = split_nvfp4(&vals[e * sh[1] * sh[2]..(e + 1) * sh[1] * sh[2]]);
                let k = stem.replace("{}", &e.to_string());
                add(format!("{k}.weight"), "U8", vec![sh[1], sh[2] / 2], &q);
                add(
                    format!("{k}.weight_scale"),
                    "F8_E4M3",
                    vec![sh[1], sh[2] / 16],
                    &s,
                );
                add(format!("{k}.weight_scale_2"), "F32", vec![], &h);
            }
        } else if stem.contains(".self_attn.") && sh.len() == 2 && sh[1].is_multiple_of(32) {
            let p = block::MXFP8.pack(&vals);
            let (mut s, mut q) = (Vec::new(), Vec::new());
            for blk in p.as_chunks::<33>().0 {
                s.push(blk[0]);
                q.extend_from_slice(&blk[1..]);
            }
            add(format!("{stem}.weight"), "F8_E4M3", sh.clone(), &q);
            add(
                format!("{stem}.weight_scale"),
                "U8",
                vec![sh[0], sh[1] / 32],
                &s,
            );
        } else {
            let b: Vec<u8> = vals
                .iter()
                .flat_map(|&v| Bf16::from(v).0.to_le_bytes())
                .collect();
            if stem.ends_with(".in_proj_q")
                || stem.ends_with(".in_proj_k")
                || stem.ends_with(".in_proj_v")
            {
                qkv_buf.extend_from_slice(&b);
                qkv_rows += sh[0];
                if stem.ends_with(".in_proj_v") {
                    let base = &stem[..stem.len() - 1];
                    add(
                        format!("{base}qkv.weight"),
                        "BF16",
                        vec![qkv_rows, sh[1]],
                        &qkv_buf,
                    );
                    qkv_buf.clear();
                    qkv_rows = 0;
                }
            } else if stem.ends_with(".conv1d_q")
                || stem.ends_with(".conv1d_k")
                || stem.ends_with(".conv1d_v")
            {
                conv_buf.extend_from_slice(&b);
                conv_rows += sh[0];
                if stem.ends_with(".conv1d_v") {
                    let base = &stem[..stem.len() - 2];
                    add(
                        format!("{base}.weight"),
                        "BF16",
                        vec![conv_rows, sh[1]],
                        &conv_buf,
                    );
                    conv_buf.clear();
                    conv_rows = 0;
                }
            } else {
                add(format!("{stem}.weight"), "BF16", sh, &b);
            }
        }
    }
    let pb = "model.language_model.layers.1.ple.ple_embedding";
    let ple_bytes: Vec<u8> = (0..256)
        .map(|i| E4M3::from((i % 9) as f32 * 0.1).0)
        .collect();
    add(
        format!("{pb}.ngram_embedding.weight"),
        "F8_E4M3",
        vec![128, 2],
        &ple_bytes,
    );
    add(
        format!("{pb}.ngram_embedding.weight_scale"),
        "BF16",
        vec![1],
        &Bf16::from(0.25).0.to_le_bytes(),
    );
    let i64b = |xs: &[i64]| xs.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>();
    add(
        format!("{pb}.layer_multipliers"),
        "I64",
        vec![3],
        &i64b(&[100003, 200003, 300007]),
    );
    let offs: Vec<i64> = (0..16).map(|h| h * 8).collect();
    add(
        format!("{pb}.ngram_heads_offsets"),
        "I64",
        vec![16],
        &i64b(&offs),
    );
    add(
        format!("{pb}.ngram_heads_vocab_sizes"),
        "I64",
        vec![16],
        &i64b(&[8; 16]),
    );
    let text = serde_json::to_string(&hdr).unwrap();
    let mut raw = (text.len() as u64).to_le_bytes().to_vec();
    raw.extend_from_slice(text.as_bytes());
    raw.extend_from_slice(&data);
    std::fs::write(dir.join("model.safetensors"), raw).unwrap();
}

#[test]
fn nvfp4_qwen4_loads() {
    use tessera_engine::{Engine, Pick, PleStore, Recipe, Row, Settings};

    let dir = tessera_testkit::scratch(&format!("qwen4-nvfp4-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    write_nvfp4_qwen4(&dir);
    let b = crate::load(&dir, 1, 8).unwrap();
    let pins = b.pins.clone().unwrap();
    let pin = |n: &str| {
        let w = b
            .graph
            .weights
            .iter()
            .find(|w| PathSeg::dotted(&w.path) == n)
            .unwrap();
        pins.form(&w.path).name()
    };
    assert_eq!(
        (
            pin("layers.0.moe.gate"),
            pin("layers.1.moe.gate"),
            pin("layers.1.attn.q")
        ),
        ("nvfp4", "nvfp4", "mxfp8")
    );
    let ple_cfg = b.ple.unwrap();
    assert_eq!(
        ple_cfg.tables[0].format,
        tessera_engine::PleRowFormat::Fp8(0.25)
    );
    let recipe = Recipe {
        pins,
        ..Recipe::default()
    };
    let settings = Settings {
        backend: Pick::Cpu,
        ..Settings::default()
    };
    let mut eng = Engine::open(b.graph, 8, &recipe, &settings).unwrap();
    eng.set_ple(PleStore::open(ple_cfg).unwrap());
    b.weights.each(|at, w| eng.load_weight(at, w)).unwrap();
    let tok = Row {
        slot: 0,
        token: 1,
        position: 0,
    };
    assert!(eng.step(&[tok]).unwrap()[0] < 32);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn nvfp4_qwen4_tp2() {
    use tessera_engine::{DimName, Weight, WeightShare};

    let dir = tessera_testkit::scratch(&format!("qwen4-tp2-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    write_nvfp4_qwen4(&dir);

    let overrides = crate::Overrides::default();
    let spec = crate::parts::Spec {
        overrides: &overrides,
        user: &[],
        manifest: None,
        module: None,
        size: &|d| match d {
            DimName::Seqs => Some(1),
            DimName::Context => Some(8),
            _ => None,
        },
    };
    let part = crate::parts::open_with(&dir, "model", &spec).unwrap();
    let (full, pins) = part.weights(&part.graph).unwrap();
    let g = &part.graph;

    let names = [
        "layers.0.linear.q",
        "layers.0.linear.k",
        "layers.0.linear.v",
        "layers.0.linear.conv_q",
        "layers.0.linear.conv_k",
        "layers.0.linear.conv_v",
    ];
    let split_ids: Vec<(usize, usize)> = names
        .iter()
        .map(|name| {
            let at = g
                .weights
                .iter()
                .position(|w| PathSeg::dotted(&w.path) == *name)
                .unwrap();
            let whole = g.weights[at].ty.shape.0[0]
                .value(&g.dims, &|_| None)
                .unwrap() as usize;
            (at, whole)
        })
        .collect();

    let rank_weights = |rank: usize| -> Vec<Weight> {
        let shares = |at: u32| -> Option<WeightShare> {
            let (_, whole) = split_ids.iter().find(|&&(id, _)| id == at as usize)?;
            let half = whole / 2;
            let (first, count) = if rank == 0 {
                (0, half)
            } else {
                (half, whole - half)
            };
            Some(WeightShare::axis(0, first, count))
        };
        part.weights_shared(g, &shares).unwrap().0
    };
    let r0 = rank_weights(0);
    let r1 = rank_weights(1);

    fn bytes(w: &Weight) -> &[u8] {
        let Weight::Packed(_, bytes) = w else {
            panic!("expected packed weight");
        };
        bytes
    }
    for (name, (at, _)) in names.iter().zip(&split_ids) {
        assert_eq!(pins.form(&g.weights[*at].path).name(), "bf16");
        let full_b = bytes(&full[*at]);
        assert_eq!(bytes(&r0[*at]).len(), full_b.len() / 2);
        assert_eq!(bytes(&r1[*at]).len(), full_b.len() / 2);
        let joined: Vec<u8> = bytes(&r0[*at])
            .iter()
            .chain(bytes(&r1[*at]))
            .copied()
            .collect();
        assert_eq!(joined, full_b, "rank halves differ for {name}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

const QWEN4_DENSE: &str = r#"{
  "architectures": ["Qwen4ForCausalLM"],
  "model_type": "qwen4",
  "vocab_size": 64, "hidden_size": 32, "num_hidden_layers": 2,
  "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
  "intermediate_size": 64,
  "layer_types": ["linear_attention", "indexed_attention"],
  "linear_num_key_heads": 2, "linear_num_value_heads": 4,
  "linear_key_head_dim": 8, "linear_value_head_dim": 8, "linear_conv_kernel_dim": 4,
  "rope_parameters": {"rope_theta": 10000, "partial_rotary_factor": 0.5},
  "rms_norm_eps": 1e-6, "hc_count": 4, "hc_lowrank": 8,
  "indexer_n_heads": 2, "indexer_kv_heads": 1, "indexer_head_dim": 16,
  "indexer_budget": 4, "indexer_compress_ratio": 2,
  "hidden_act": "silu", "attention_bias": false, "output_gate_type": null,
  "tie_word_embeddings": false
}"#;

#[test]
fn qwen4_dense_rules() {
    assert_eq!(spot(QWEN4_DENSE).unwrap().name, "qwen4_exp");
    let c = parse_config(QWEN4_DENSE, [1, 16]).unwrap();
    assert!(c.is_dense());
    assert!(c.ple.is_none());
    let qsa = c.qsa.unwrap();
    assert_eq!(
        (qsa.heads, qsa.head_dim, qsa.budget, qsa.compress),
        (2, 16, 4, 2)
    );
    let g = qwen4_program::<DenseMlp>(&c);
    for lm in ["model", "model.language_model"] {
        let rules = rules_with(&c, false, lm);
        let slices: Vec<Slice> = g
            .weights
            .iter()
            .enumerate()
            .map(|(at, w)| {
                let path = PathSeg::dotted(&w.path);
                let (_, stem) = rules.iter().find(|(p, _)| *p == path).unwrap();
                let bare = stem.ends_with("dt_bias") || stem.ends_with("A_log");
                let name = if bare {
                    stem.clone()
                } else {
                    format!("{stem}.weight")
                };
                weight_slice(&g, at, name)
            })
            .collect();
        assert_eq!(prefix_of(&slices), lm);
        assert_eq!(
            resolve(&g, &slices, &[&rules]).unwrap().len(),
            g.weights.len()
        );
        assert!(
            slices
                .iter()
                .any(|s| s.name == format!("{lm}.layers.0.mlp.gate_proj.weight"))
        );
        assert!(
            slices
                .iter()
                .any(|s| s.name == format!("{lm}.layers.1.self_attn.indexer.index_qk_proj.weight"))
        );
    }
}
