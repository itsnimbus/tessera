use crate::family::mla::config;
use crate::mtp::{mtp_pins, rules};
use crate::names::resolve;
use crate::repack::Streamed;
use tessera_checkpoint::{Error, Offer, Slice, Stored};
use tessera_engine::block::MXFP8;
use tessera_engine::form::named;
use tessera_engine::mla::{Moe, RotatedMoe};
use tessera_engine::{PathSeg, Weight, mtp_model};

const GLM_CONFIG: &str = r#"{
  "vocab_size": 64, "hidden_size": 128, "num_hidden_layers": 78,
  "num_attention_heads": 2, "q_lora_rank": 32, "kv_lora_rank": 32,
  "qk_nope_head_dim": 16, "qk_rope_head_dim": 16, "v_head_dim": 32,
  "intermediate_size": 128, "moe_intermediate_size": 128,
  "n_routed_experts": 2, "num_experts_per_tok": 2, "first_k_dense_replace": 3,
  "routed_scaling_factor": 2.5, "rope_parameters": {"rope_theta": 8000000},
  "rms_norm_eps": 1e-5, "index_n_heads": 2, "index_head_dim": 32,
  "index_topk": 4, "index_topk_freq": 4
}"#;

struct MockOffer(Vec<Slice>);

impl Offer for MockOffer {
    fn slices(&self) -> Vec<Slice> {
        self.0.clone()
    }
    fn floats(&self, name: &str) -> Result<Vec<f32>, Error> {
        let s = self.0.iter().find(|s| s.name == name).unwrap();
        Ok(vec![0.0; s.elements()])
    }
    fn packed(&self, name: &str) -> Result<Vec<u8>, Error> {
        let s = self.0.iter().find(|s| s.name == name).unwrap();
        let Stored::Form(f) = s.stored else {
            return Err(Error::Format(name.into()));
        };
        Ok(vec![0u8; f.bytes(s.elements())])
    }
}

fn mock_slices(
    g: &tessera_engine::Graph,
    rules: &[crate::names::Rule],
    stored: Stored,
    head_stored: Stored,
) -> Vec<Slice> {
    let bare = ["bias", ".su", ".sv", "signs_in", "signs_out"];
    let mut slices = Vec::new();
    for w in &g.weights {
        let path = PathSeg::dotted(&w.path);
        let (_, stem) = rules
            .iter()
            .find(|(p, _)| *p == path)
            .unwrap_or_else(|| panic!("no rule for {path}"));
        let axis = |e: &tessera_engine::DimExpr| e.value(&g.dims, &|_| None).unwrap() as usize;
        let shape: Vec<usize> = w.ty.shape.0.iter().map(axis).collect();
        let stored = if path == "head" { head_stored } else { stored };
        if stem.contains("{}") {
            for e in 0..shape[0] {
                let name = format!("{}.weight", stem.replace("{}", &e.to_string()));
                slices.push(Slice {
                    name,
                    shape: shape[1..].to_vec(),
                    stored,
                });
            }
            continue;
        }
        let name = if bare.iter().any(|b| stem.ends_with(b)) {
            stem.clone()
        } else {
            format!("{stem}.weight")
        };
        slices.push(Slice {
            name,
            shape,
            stored,
        });
    }
    slices
}

fn check_head_mxfp8() {
    let seg = |s: &str| PathSeg::Field(s.into());
    let (head, embed, router) = ([seg("head")], [seg("embed")], [seg("moe"), seg("router")]);
    let mut target = config(GLM_CONFIG, 1, 8).unwrap();
    let r = rules(target.stack.layers, true, true);
    let pins_for = |t: &tessera_engine::mla::Config, hs: Stored| {
        let g = mtp_model::stepper::<RotatedMoe>(&mtp_model::config(t, true));
        let off = MockOffer(mock_slices(&g, &r, Stored::BF16, hs));
        let p = mtp_pins(&g, &off, &[&r]).unwrap();
        (g, off, p)
    };
    let (_, _, np) = pins_for(&target, Stored::Form(&MXFP8));
    assert_eq!(
        (np.form(&head).name(), np.form(&embed).name()),
        ("mxfp8", "bf16")
    );
    assert_eq!(pins_for(&target, Stored::BF16).2.form(&head).name(), "bf16");
    target.stack.hidden = 512;
    let (g_wide, wide_bf16, wp) = pins_for(&target, Stored::BF16);
    assert_eq!(
        (
            wp.form(&head).name(),
            wp.form(&embed).name(),
            wp.form(&router).name()
        ),
        ("int4_g32", "bf16", "bf16")
    );
    let head_at = g_wide.weights.iter().position(|w| w.path == head).unwrap() as u32;
    let s = Streamed {
        graph: g_wide,
        offer: Box::new(wide_bf16),
        rules: r.clone(),
        pins: wp,
    };
    let mw = crate::Weights::Streamed(Box::new(s));
    let mut got_head = None;
    mw.each_share(
        |at| (at == head_at).then_some(tessera_engine::WeightShare::axis(0, 0, 32)),
        |at, w| -> Result<(), Error> {
            if at == head_at
                && let Weight::Packed(f, b) = w
            {
                got_head = Some((f.name(), b.len()));
            }
            Ok(())
        },
    )
    .unwrap();
    let exp = 32 * named("int4_g32").unwrap().bytes(512);
    assert_eq!(got_head, Some(("int4_g32", exp)));
    target.stack.hidden = 256;
    assert_eq!(
        pins_for(&target, Stored::BF16).2.form(&head).name(),
        "int4_g32"
    );
}

/// Writes one minimal safetensors file with zero-filled tensors.
fn write_st(path: &std::path::Path, entries: &[(&str, &str, &[usize])]) {
    let bufs: Vec<Vec<u8>> = entries
        .iter()
        .map(|&(_, dt, sh)| {
            let w = if dt == "F32" {
                4
            } else if dt == "F16" || dt == "BF16" {
                2
            } else {
                1
            };
            vec![0u8; sh.iter().product::<usize>() * w]
        })
        .collect();
    let specs: Vec<_> = entries
        .iter()
        .zip(&bufs)
        .map(|(&(n, dt, sh), b)| (n, dt, sh, b.as_slice()))
        .collect();
    crate::names_test::write_safetensors(path, None, &specs);
}

/// Checks MTP load diagnostics for absent layer and missing codes.
fn check_missing_mtp() {
    let dir = tessera_testkit::scratch(&format!("{}-mtp-diag", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let load_err = |d: &std::path::Path| {
        let ov = crate::Overrides::default();
        crate::mtp::load(d, ([1, 8], tessera_engine::Steps::Plain), &[], &ov, None)
            .err()
            .unwrap()
            .to_string()
    };
    std::fs::write(dir.join("config.json"), GLM_CONFIG).unwrap();
    let zero = [
        ("embed_tokens.weight", "F32", [64, 128].as_slice()),
        ("norm.weight", "F32", [128].as_slice()),
        ("lm_head.weight", "F32", [64, 128].as_slice()),
    ];
    write_st(&dir.join("dense/exlr8-vocab.safetensors"), &zero);
    let absent = load_err(&dir);
    let dstr = dir.display().to_string();
    for want in [
        "MTP layer 78",
        &dstr,
        "model.layers.78.eh_proj.weight",
        "Drop --mtp",
    ] {
        assert!(absent.contains(want), "{absent}");
    }
    // Present MTP dense shard and expert index, missing expert codes.
    let target = config(GLM_CONFIG, 1, 8).unwrap();
    let g = mtp_model::stepper::<Moe>(&mtp_model::config(&target, false));
    let r = rules(78, false, false);
    let dense: Vec<_> = mock_slices(&g, &r, Stored::F32, Stored::F32)
        .into_iter()
        .filter(|s| {
            s.name.strip_prefix("model.layers.78.").is_some_and(|l| {
                !l.starts_with("mlp.experts.") && !l.starts_with("mlp.shared_experts.")
            })
        })
        .collect();
    let refs: Vec<_> = dense
        .iter()
        .map(|s| (s.name.as_str(), "F32", s.shape.as_slice()))
        .collect();
    write_st(&dir.join("dense/exlr8-dense.safetensors"), &refs);
    write_st(
        &dir.join("experts/exlr8-layer-078.index.safetensors"),
        &[
            ("signs.in", "I8", &[128]),
            ("k3.gate.svh", "F16", &[2, 128]),
        ],
    );
    let err = load_err(&dir);
    for want in [
        "MTP layer 78",
        &dstr,
        "moe.gate (expected model.layers.78.mlp.experts.{}.gate_proj): in no slice",
        "experts/exlr8-layer-078.index.safetensors has no experts/exlr8-layer-078.k3.safetensors",
        "Drop --mtp",
    ] {
        assert!(err.contains(want), "{err}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn mtp_names_resolve() {
    let target = config(GLM_CONFIG, 1, 8).unwrap();
    let layer = target.stack.layers;
    for (rot, idx) in [(true, true), (false, false)] {
        let mc = mtp_model::config(&target, idx);
        let g = match rot {
            true => mtp_model::stepper::<RotatedMoe>(&mc),
            false => mtp_model::stepper::<Moe>(&mc),
        };
        let r = rules(layer, idx, rot);
        let slices = mock_slices(&g, &r, Stored::F32, Stored::F32);
        assert_eq!(resolve(&g, &slices, &[&r]).unwrap().len(), g.weights.len());
        assert_eq!(crate::family::mla::has_rotated_experts(&slices), rot);
        if rot {
            for exp in [
                "model.layers.78.eh_proj.weight",
                "model.layers.78.enorm.weight",
                "model.layers.78.hnorm.weight",
                "model.layers.78.shared_head.norm.weight",
                "model.layers.78.self_attn.indexer.wq_b.weight",
                "model.layers.78.mlp.experts.gate.weight",
            ] {
                assert!(slices.iter().any(|s| s.name == exp), "{exp}");
            }
        }
    }
    check_head_mxfp8();
    check_missing_mtp();
    check_qwen4_mtp();
}

fn check_qwen4_mtp() {
    use tessera_engine::qwen4_exp as q4;
    let mut moe_cfg = q4::mtp_config(&q4::Config::moe_tiny());
    (moe_cfg.stack.hidden, moe_cfg.stack.ffn, moe_cfg.shared_ffn) = (256, 256, 256);
    for (rot, plural, lm) in [
        (false, false, "model.language_model"),
        (true, true, "model"),
    ] {
        let g = match rot {
            true => q4::mtp_stepper::<q4::RotatedMoe>(&moe_cfg),
            false => q4::mtp_stepper::<q4::Moe>(&moe_cfg),
        };
        let r = crate::family::qwen4_exp::mtp_rules(&moe_cfg, rot, lm, plural);
        let slices = mock_slices(&g, &r, Stored::BF16, Stored::BF16);
        assert_eq!(resolve(&g, &slices, &[&r]).unwrap().len(), g.weights.len());
        if !rot {
            let pins = crate::mtp::qwen4_mtp_pins(&g, &MockOffer(slices), &[&r]).unwrap();
            let f = |p: &[&str]| {
                let segs: Vec<_> = p.iter().map(|s| PathSeg::Field((*s).into())).collect();
                pins.form(&segs).name()
            };
            assert_eq!(
                (f(&["embed"]), f(&["moe", "router"]), f(&["fc_hidden"])),
                ("bf16", "bf16", "mxfp8")
            );
        }
    }
    let mut dense_cfg = q4::mtp_config(&q4::Config::tiny());
    (dense_cfg.experts, dense_cfg.top_k) = (0, 0);
    let dg = q4::mtp_stepper::<q4::DenseMlp>(&dense_cfg);
    let dr = crate::family::qwen4_exp::mtp_rules(&dense_cfg, false, "model", false);
    let ds = mock_slices(&dg, &dr, Stored::BF16, Stored::BF16);
    assert_eq!(resolve(&dg, &ds, &[&dr]).unwrap().len(), dg.weights.len());
    check_qwen4_mtp_exlr8_fused_3d();
}

fn write_st_bytes(path: &std::path::Path, tensors: &[(&str, &str, &[usize], &[u8])]) {
    let mut header = serde_json::Map::new();
    let mut off = 0usize;
    let mut body = Vec::new();
    for &(name, dtype, shape, bytes) in tensors {
        let end = off + bytes.len();
        header.insert(
            name.into(),
            serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [off, end]}),
        );
        body.extend_from_slice(bytes);
        off = end;
    }
    let hb = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
    let mut out = Vec::with_capacity(8 + hb.len() + body.len());
    out.extend_from_slice(&(hb.len() as u64).to_le_bytes());
    out.extend_from_slice(&hb);
    out.extend_from_slice(&body);
    std::fs::write(path, out).unwrap();
}

fn check_qwen4_mtp_exlr8_fused_3d() {
    use tessera_engine::Bf16;
    use tessera_engine::qwen4_exp as q4;

    let mut cfg = q4::mtp_config(&q4::Config::moe_tiny());
    (cfg.stack.hidden, cfg.stack.ffn, cfg.shared_ffn) = (64, 32, 32);
    let g = q4::mtp_stepper::<q4::Moe>(&cfg);
    let r = crate::family::qwen4_exp::mtp_rules(&cfg, false, "model.language_model", false);
    let dir = tessera_testkit::scratch(&format!("{}-qwen4-mtp-fused", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("dense")).unwrap();

    let bf = |v: f32, n: usize| -> Vec<u8> {
        let bits = Bf16::from(v).0.to_le_bytes();
        let mut out = Vec::with_capacity(n * 2);
        for _ in 0..n {
            out.extend_from_slice(&bits);
        }
        out
    };

    let mut vocab = Vec::new();
    let mut mtp = Vec::new();
    for s in mock_slices(&g, &r, Stored::BF16, Stored::BF16) {
        if s.name.ends_with(".embed_tokens.weight") {
            let bytes = bf(0.25, s.elements());
            vocab.push((s.name, s.shape, bytes));
        } else if s.name.starts_with("mtp.layers.0.mlp.experts.") {
            continue;
        } else {
            let bytes = bf(0.5, s.elements());
            mtp.push((s.name, s.shape, bytes));
        }
    }
    let (e, i, h) = (
        cfg.experts as usize,
        cfg.stack.ffn as usize,
        cfg.stack.hidden as usize,
    );
    let down_shape = vec![e, h, i];
    let mut gu = Vec::with_capacity(e * 2 * i * h * 2);
    for _ in 0..e {
        gu.extend_from_slice(&bf(1.0, i * h));
        gu.extend_from_slice(&bf(2.0, i * h));
    }
    mtp.push((
        "mtp.layers.0.mlp.experts.gate_up_proj".into(),
        vec![e, 2 * i, h],
        gu,
    ));
    mtp.push((
        "mtp.layers.0.mlp.experts.down_proj".into(),
        down_shape.clone(),
        bf(3.0, down_shape.iter().product()),
    ));

    let vref: Vec<(&str, &str, &[usize], &[u8])> = vocab
        .iter()
        .map(|(n, sh, b)| (n.as_str(), "BF16", sh.as_slice(), b.as_slice()))
        .collect();
    write_st_bytes(&dir.join("dense/exlr8-vocab.safetensors"), &vref);
    let mref: Vec<(&str, &str, &[usize], &[u8])> = mtp
        .iter()
        .map(|(n, sh, b)| (n.as_str(), "BF16", sh.as_slice(), b.as_slice()))
        .collect();
    write_st_bytes(&dir.join("dense/exlr8-mtp.safetensors"), &mref);

    let off = crate::mtp::mtp_offer(&dir, None).unwrap();
    let slices = off.slices();
    assert_eq!(resolve(&g, &slices, &[&r]).unwrap().len(), g.weights.len());
    let g_vals = off
        .floats("mtp.layers.0.mlp.experts.gate_proj.weight")
        .unwrap();
    let u_vals = off
        .floats("mtp.layers.0.mlp.experts.up_proj.weight")
        .unwrap();
    assert_eq!(g_vals.len(), e * i * h);
    assert_eq!(u_vals.len(), e * i * h);
    assert!(g_vals.iter().all(|&x| (x - 1.0).abs() < 1e-3));
    assert!(u_vals.iter().all(|&x| (x - 2.0).abs() < 1e-3));
    let _ = std::fs::remove_dir_all(&dir);
}
