use tessera_graph::{Role, verify};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_models_core::keys::{Keys, Offered};
use tessera_models_dense::qwen35::{Config, mtp_tap_layer, small, stepper, stepper_host_embed};
use tessera_models_encoders::qwen3_vl::{VisionConfig, vision_program};
use tessera_testkit::{Noise, max_abs_diff, weights};
use tessera_trace::Linear;

#[test]
fn qwen35_multimodal_parity() {
    let mut plain_cfg = small();
    plain_cfg.stack.max_context = 16;
    let plain = stepper(&plain_cfg);
    verify(&plain).expect("plain stepper verifies");

    let mut mm_cfg = plain_cfg.clone();
    mm_cfg.multimodal = true;
    let mm = stepper(&mm_cfg);
    verify(&mm).expect("multimodal stepper verifies");
    let roles = |g: &tessera_graph::Graph| -> Vec<Role> {
        g.entries[0].inputs.iter().map(|p| p.role).collect()
    };
    assert_eq!(
        roles(&mm),
        [
            Role::Tokens,
            Role::Positions,
            Role::Slots,
            Role::Mrope,
            Role::Visual,
            Role::VisualMask,
        ]
    );

    let mut tapped_cfg = mm_cfg.clone();
    tapped_cfg.stack.taps = vec![mtp_tap_layer(&tapped_cfg)];
    let host_mm = stepper_host_embed(&tapped_cfg);
    verify(&host_mm).expect("tapped host-embed multimodal stepper verifies");
    assert_eq!(
        roles(&host_mm),
        [
            Role::Tokens,
            Role::Positions,
            Role::Slots,
            Role::Ple,
            Role::Mrope,
            Role::Visual,
            Role::VisualMask,
        ]
    );

    let ws = weights(&mm, &mut Noise(19));
    let (hidden, rows) = (mm_cfg.stack.hidden as usize, 4usize);
    let toks = vec![1u32, 2, 3, 4];
    let pos: Vec<u32> = (0..rows as u32).collect();
    let slots = vec![0u32; rows];
    let mrope_1d: Vec<u32> = (0..rows as u32).flat_map(|p| [p, p, p]).collect();

    let base = run_kept(
        &plain,
        &ws,
        &mut Store::default(),
        0,
        &[
            Tensor::u32(vec![rows], toks.clone()),
            Tensor::u32(vec![rows], pos.clone()),
            Tensor::u32(vec![rows], slots.clone()),
        ],
    )
    .unwrap();
    let run_mm = |t: Vec<u32>, mr: Vec<u32>, v: Vec<f32>, m: Vec<f32>| {
        run_kept(
            &mm,
            &ws,
            &mut Store::default(),
            0,
            &[
                Tensor::u32(vec![rows], t),
                Tensor::u32(vec![rows], pos.clone()),
                Tensor::u32(vec![rows], slots.clone()),
                Tensor::u32(vec![rows, 3], mr),
                Tensor::f32(vec![rows, hidden], v),
                Tensor::f32(vec![rows, 1], m),
            ],
        )
        .unwrap()
    };

    let same = run_mm(
        toks.clone(),
        mrope_1d.clone(),
        vec![0.0; rows * hidden],
        vec![1.0; rows],
    );
    let (base_f, same_f) = (base[1].floats().unwrap(), same[1].floats().unwrap());
    let max_diff = max_abs_diff(base_f, same_f);
    assert!(
        base_f.len() == same_f.len() && max_diff < 1e-5,
        "diff {max_diff}"
    );

    let mut vis = vec![0.0f32; rows * hidden];
    vis[hidden..2 * hidden].fill(1.25);
    let mask = vec![1.0f32, 0.0, 1.0, 1.0];
    let with_vis = run_mm(toks.clone(), mrope_1d.clone(), vis.clone(), mask.clone());
    assert_ne!(with_vis[1].floats().unwrap(), same_f);

    let mut alt_toks = toks.clone();
    alt_toks[1] = 17;
    let with_alt = run_mm(alt_toks, mrope_1d, vis.clone(), mask.clone());
    assert_eq!(with_vis[1].floats().unwrap(), with_alt[1].floats().unwrap());

    let mrope_3d = vec![0u32, 0, 0, 1, 1, 2, 1, 2, 1, 3, 3, 3];
    let with_3d = run_mm(toks, mrope_3d, vis, mask);
    assert_ne!(with_3d[1].floats().unwrap(), with_vis[1].floats().unwrap());
}

#[test]
fn qwen35_vision_config() {
    let raw = r#"{"model_type":"qwen3_5","image_token_id":248056,"text_config":{"vocab_size":248320,"hidden_size":5120,"num_hidden_layers":4,"num_attention_heads":24,"num_key_value_heads":4,"head_dim":256,"intermediate_size":17408,"rms_norm_eps":1e-6,"hidden_act":"silu","attention_bias":false,"attn_output_gate":true,"output_gate_type":"swish","rope_scaling":null,"linear_num_key_heads":16,"linear_num_value_heads":48,"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,"rope_parameters":{"mrope_interleaved":true,"mrope_section":[11,11,10],"partial_rotary_factor":0.25,"rope_theta":10000000.0,"rope_type":"default"}},"vision_config":{"deepstack_visual_indexes":[],"depth":27,"hidden_act":"gelu_pytorch_tanh","hidden_size":1152,"in_channels":3,"intermediate_size":4304,"num_heads":16,"num_position_embeddings":2304,"out_hidden_size":5120,"patch_size":16,"spatial_merge_size":2,"temporal_patch_size":2}}"#;
    let offered = [Offered::parse("config.json", raw).unwrap()];
    let mut keys = Keys::new(&offered);
    let cfg = Config::read(&mut keys, 4, 262_144);
    assert_eq!(
        (
            cfg.rotary,
            cfg.mrope_section,
            cfg.mrope_interleaved,
            cfg.multimodal
        ),
        (64, [11, 11, 10], true, false)
    );
    let vcfg = VisionConfig::read(&mut keys, 4096).expect("vision config parsed");
    assert_eq!(
        (
            vcfg.depth,
            vcfg.hidden,
            vcfg.intermediate,
            vcfg.heads,
            vcfg.out_hidden,
            vcfg.pos_grid()
        ),
        (27, 1152, 4304, 16, 5120, 48)
    );
    assert!(vcfg.deepstack_indexes.is_empty());
    assert_eq!(vcfg.image_token, 248_056);

    let mut tiny = tessera_models_encoders::qwen3_vl::Config::small().vision;
    tiny.deepstack_indexes.clear();
    let g = vision_program::<Linear>(&tiny);
    verify(&g).expect("qwen35 vision tower verifies");
    assert_eq!(g.entries[0].outputs.len(), 1);
}
