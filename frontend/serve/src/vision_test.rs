use crate::mocks::{MockGenerator, call, json, loaded_glm53};
use crate::start::Options;
use crate::task::generate::{config_with_vision, open_vision};
use crate::task::{Pick, flags_of, pick};
use serde_json::json;
use std::path::Path;
use std::sync::Arc;
use tessera_bundle::DecoderVision;
use tessera_engine::Settings;
use tessera_tasks::api::Finish;

#[test]
fn glm53_vision_chat() {
    let img_url = "data:image/png;base64,AQID";
    let direct = Arc::new(MockGenerator {
        pieces: vec!["Red square, ".into(), "blue circle.".into()],
        vision_model: Some("glm53v"),
        ..MockGenerator::default()
    });
    let slot = loaded_glm53(&direct);

    // Multimodal reasoning_effort=low closes <think> for whole and SSE content.
    let low_req = json!({
        "model": "m",
        "chat_template_kwargs": {"reasoning_effort": "low"},
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": img_url}},
            {"type": "text", "text": "List the shapes."}
        ]}]
    });
    let (status, got) = json(&slot, "/v1/chat/completions", Some(low_req.clone()));
    assert_eq!(status, 200);
    assert_eq!(
        got["choices"][0]["message"]["content"],
        "Red square, blue circle."
    );
    assert!(
        got["choices"][0]["message"]
            .get("reasoning_content")
            .is_none()
    );
    assert!(got["usage"].get("completion_tokens_details").is_none());

    let mut low_sse = low_req;
    low_sse["stream"] = json!(true);
    let (s_status, sse) = call(&slot, "/v1/chat/completions", Some(low_sse));
    assert_eq!(s_status, 200);
    assert!(sse.contains("\"content\":\"Red square, \""));
    assert!(sse.contains("\"content\":\"blue circle.\""));
    assert!(!sse.contains("reasoning_content"));

    // Explicit enable_thinking=true without </think> recovers content on clean stop.
    let forced_req = json!({
        "model": "m",
        "chat_template_kwargs": {"enable_thinking": true, "reasoning_effort": "low"},
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": img_url}},
            {"type": "text", "text": "List the shapes."}
        ]}]
    });
    let (f_status, forced) = json(&slot, "/v1/chat/completions", Some(forced_req.clone()));
    assert_eq!(f_status, 200);
    assert_eq!(
        forced["choices"][0]["message"]["content"],
        "Red square, blue circle."
    );
    assert!(
        forced["choices"][0]["message"]
            .get("reasoning_content")
            .is_none()
    );
    assert!(forced["usage"].get("completion_tokens_details").is_none());

    // Length truncation mid-thought keeps reasoning_content instead of promoting.
    let cut = Arc::new(MockGenerator {
        pieces: vec!["Checking shapes...".into()],
        vision_model: Some("glm53v"),
        finish: Some(Finish::Length),
        ..MockGenerator::default()
    });
    let (c_status, cut_got) = json(
        &loaded_glm53(&cut),
        "/v1/chat/completions",
        Some(forced_req),
    );
    assert_eq!(c_status, 200);
    assert_eq!(cut_got["choices"][0]["finish_reason"], "length");
    assert_eq!(cut_got["choices"][0]["message"]["content"], "");
    assert_eq!(
        cut_got["choices"][0]["message"]["reasoning_content"],
        "Checking shapes..."
    );

    // Text-only GLM-5.3 still starts in thinking and splits </think> normally.
    let text_gen = Arc::new(MockGenerator {
        pieces: vec!["2+2=4".into(), "</think>4".into()],
        vision_model: Some("glm53v"),
        ..MockGenerator::default()
    });
    let text_req = json!({
        "model": "m",
        "chat_template_kwargs": {"reasoning_effort": "low"},
        "messages": [{"role": "user", "content": "2+2?"}]
    });
    let (t_status, t_got) = json(
        &loaded_glm53(&text_gen),
        "/v1/chat/completions",
        Some(text_req),
    );
    assert_eq!(t_status, 200);
    assert_eq!(t_got["choices"][0]["message"]["reasoning_content"], "2+2=4");
    assert_eq!(t_got["choices"][0]["message"]["content"], "4");
}

#[test]
fn vision_path_spec_flags() {
    let mut o = Options::default();
    o.flag("--vision-path", "/models/vis.safetensors".into())
        .unwrap();
    assert!(matches!(pick(&o).map(|e| &e.pick), Ok(Pick::Plain)));

    o.flag("--draft", "/models/draft".into()).unwrap();
    assert!(matches!(
        pick(&o).map(|e| e.pick),
        Ok(Pick::Given(flags)) if flags == ["--draft"]
    ));
    o.flag("--mtp", "2".into()).unwrap();
    assert!(matches!(
        pick(&o).map(|e| e.pick),
        Ok(Pick::Given(flags)) if flags == ["--draft", "--mtp"]
    ));

    let mut mtp_only = Options::default();
    mtp_only
        .flag("--vision-path", "/models/vis.safetensors".into())
        .unwrap();
    mtp_only.flag("--mtp", "2".into()).unwrap();
    assert!(matches!(
        pick(&mtp_only).map(|e| e.pick),
        Ok(Pick::Given(flags)) if flags == ["--mtp"]
    ));

    // Explicit `--vision-path` overrides `TESSERA_VISION_PATH`.
    let env_settings = Settings {
        vision_path: Some("/env/vis.safetensors".into()),
        ..Settings::default()
    };
    let from_flag = config_with_vision(&o, &env_settings);
    assert_eq!(
        from_flag.vision_path(),
        Some(Path::new("/models/vis.safetensors"))
    );
    let from_env = config_with_vision(&Options::default(), &env_settings);
    assert_eq!(
        from_env.vision_path(),
        Some(Path::new("/env/vis.safetensors"))
    );
    assert_eq!(
        config_with_vision(&Options::default(), &Settings::default()).vision_path(),
        None
    );

    let gen_flags = flags_of("generate");
    assert_eq!(
        gen_flags
            .iter()
            .filter(|f| f.name == "--vision-path")
            .count(),
        1
    );

    // Follower ranks skip opening VisionTower.
    let mut follower = Options::default();
    follower.flag("--rank", "1".into()).unwrap();
    let fake_vis = DecoderVision {
        kind: "glm53",
        dir: "/nonexistent".into(),
        vision_path: Some("/nonexistent/vision.safetensors".into()),
        manifest: None,
        json: "{}".into(),
        pos_grid: 0,
        min_pixels: 0,
        max_pixels: 0,
        image_token: 0,
        max_merged: 0,
    };
    assert!(
        open_vision(&follower, Some(fake_vis), &Settings::default())
            .unwrap()
            .is_none()
    );
}
