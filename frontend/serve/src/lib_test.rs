use crate::Slot;
use crate::mocks::{MockGenerator, call, json, loaded};
use crate::start::Options;
use crate::task::Load;
use crate::task::draft::{SpecBatch, drive_batch, drive_tuned};
use crate::task::intake::{Arrival, Feed};
use crate::task::tune::{Served, Tuner};
use serde_json::{Value, json};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock, mpsc};
use tessera_engine::progress::{Open, Progress, Unit};
use tessera_engine::settings::FAST_MAX_ROWS;
use tessera_engine::testing::{host_settings, open_engine};
use tessera_engine::turns::{Rules, Turns};
use tessera_engine::{Batch, Engine, Error, Fair, Graph, Norm, Recipe, Request, Sink};
use tessera_models::decoder::{Config, stepper};
use tessera_models::shared::Swiglu;
use tessera_tasks::api::{Info, Params};
use tessera_tasks::{Generate, Steer};
use tessera_testkit::{Noise, weights};
use tessera_tokenize::hf::Hf;

fn auth_status(method: &str, path: &str, hdr: Option<(&str, &str)>) -> Option<u16> {
    let headers = hdr.into_iter().map(|(a, b)| (a.into(), b.into())).collect();
    let req = crate::http::Request {
        method: method.into(),
        path: path.into(),
        headers,
        body: Vec::new(),
    };
    crate::start::check_auth("k", &req).map(|r| r.status)
}

#[test]
fn api_key_auth() {
    let mut o = crate::start::Options::default();
    assert!(o.flag("--api-key", String::new()).is_none());
    assert!(o.flag("--api-key", "k".into()).is_some());
    assert_eq!(auth_status("GET", "/health", None), None);
    assert_eq!(auth_status("POST", "/v1/chat/completions", None), Some(401));
    for (method, path) in [("GET", "/tune/schema"), ("POST", "/tune/apply")] {
        assert_eq!(auth_status(method, path, None), Some(401));
    }
    let slot = loaded(&Arc::new(MockGenerator::default()), false);
    assert_eq!(json(&slot, "/tune/schema", None).0, 404);
    assert_eq!(json(&slot, "/tune/apply", Some(json!({}))).0, 404);
    assert_eq!(
        auth_status("POST", "/v1/messages", Some(("x-api-key", "x"))),
        Some(401)
    );
    assert_eq!(
        auth_status(
            "POST",
            "/v1/chat/completions",
            Some(("authorization", "Bearer k"))
        ),
        None
    );
    assert_eq!(
        auth_status("POST", "/v1/messages", Some(("x-api-key", "k"))),
        None
    );
}

#[test]
fn health_waits() {
    let empty: Slot = Arc::new(OnceLock::new());
    let (status, loading) = json(&empty, "/v1/health", None);
    assert_eq!(status, 503);
    assert_eq!(loading["error"]["type"], "unavailable_error");
    let (status, _) = call(&empty, "/v1/completions", Some(json!({"prompt": "a"})));
    assert_eq!(status, 503);
    let slot = loaded(&Arc::new(MockGenerator::default()), false);
    assert_eq!(json(&slot, "/ping", None).1, json!({"status": "ok"}));
    let (_, version) = json(&slot, "/version", None);
    assert_eq!(version["version"], env!("CARGO_PKG_VERSION"));
}

#[test]
fn small_routes() {
    let slot = loaded(&Arc::new(MockGenerator::default()), false);
    let (_, models) = json(&slot, "/v1/models", None);
    assert_eq!(
        (
            &models["data"][0]["id"],
            &models["data"][0]["max_model_len"]
        ),
        (&json!("m"), &json!(16))
    );
    let (_, tokens) = json(&slot, "/tokenize", Some(json!({"prompt": "ab"})));
    assert_eq!(
        tokens,
        json!({"count": 2, "max_model_len": 16, "tokens": [97, 98]})
    );
    let (_, text) = json(&slot, "/detokenize", Some(json!({"tokens": [97, 98]})));
    assert_eq!(text["prompt"], "ab");
    let (_, embedded) = json(
        &slot,
        "/v1/embeddings",
        Some(json!({"input": ["a", "bcd"]})),
    );
    assert_eq!(embedded["data"][1]["embedding"], json!([3.0]));
    assert_eq!(embedded["usage"]["prompt_tokens"], 2);
}

#[test]
fn metrics_text() {
    let slot = loaded(&Arc::new(MockGenerator::default()), false);
    let (status, text) = call(&slot, "/metrics", None);
    let has = |line: &str| text.lines().any(|l| l == line);
    assert_eq!(status, 200);
    assert!(has("# TYPE vllm:kv_cache_size_tokens gauge"));
    assert!(has("# TYPE tessera:requests_running gauge"));
    assert!(has("# TYPE tessera:http_connections_open gauge"));
    assert!(has("# TYPE tessera:completion_requests_total counter"));
}

#[test]
fn retrieve_model() {
    let empty: Slot = Arc::new(OnceLock::new());
    assert_eq!(json(&empty, "/v1/models/m", None).0, 503);
    let slot = loaded(&Arc::new(MockGenerator::default()), false);
    let (status, found) = json(&slot, "/v1/models/m", None);
    assert_eq!(status, 200);
    assert_eq!(found["id"], "m");
    assert_eq!(found["object"], "model");
    assert_eq!(found["max_model_len"], 16);
    let (status, decoded) = json(&slot, "/v1/models/%6D", None);
    assert_eq!(status, 200);
    assert_eq!(decoded["id"], "m");
    let (status, missing) = json(&slot, "/v1/models/other", None);
    assert_eq!(status, 404);
    assert_eq!(missing["error"]["type"], "NotFoundError");
    assert_eq!(missing["error"]["param"], "model");

    let vis = Arc::new(MockGenerator {
        vision_model: Some("glm53v"),
        ..MockGenerator::default()
    });
    let (status, card) = json(&loaded(&vis, false), "/v1/models/m", None);
    assert_eq!(
        (status, &card["vision"], &card["vision_model"]),
        (200, &serde_json::json!(true), &serde_json::json!("glm53v"))
    );
    let reordered = crate::reorder_images(vec![vec![1], vec![2]], &[1, 0]).unwrap();
    assert_eq!(reordered, vec![vec![2], vec![1]]);
}

#[test]
fn warm_rows_buckets() {
    use crate::task::{warm_prefill_rows, warm_rows};
    assert_eq!(warm_rows(1, None), vec![1]);
    assert_eq!(warm_rows(8, Some(4)), vec![1, 2, 4, 8, 3]);
    assert_eq!(warm_rows(6, Some(12)), vec![1, 2, 4, 6, 3, 5, 7, 8, 10, 12]);
    assert_eq!(
        warm_rows(8, Some(32)),
        vec![1, 2, 4, 8, 3, 5, 6, 7, 10, 12, 14, 16, 20, 24, 32]
    );
    assert_eq!(warm_prefill_rows(1), Vec::<usize>::new());
    assert_eq!(warm_prefill_rows(4), vec![4]);
    assert_eq!(warm_prefill_rows(64), vec![64, 48, 32]);
    assert_eq!(
        warm_prefill_rows(2048),
        vec![2048, 1024, 512, 256, 128, 64, 48, 32]
    );
}

/// A plain batch for a speculative one. Fails once stopped.
struct Plain<'a>(Batch<'a>, &'a AtomicBool);

impl SpecBatch for Plain<'_> {
    fn busy(&self) -> bool {
        self.0.busy()
    }

    fn submit(&mut self, request: Request, sink: Sink) {
        self.0.submit(request, sink);
    }

    fn step(&mut self) -> Result<bool, Error> {
        match self.1.load(Ordering::Acquire) {
            true => Err(Error::Stateful),
            false => self.0.step(),
        }
    }

    fn follow(&mut self) -> Result<(), Error> {
        Ok(())
    }
}

/// A generator over 32 one-word tokens.
fn words() -> Generate {
    let vocab: Vec<String> = (0..32).map(|i| format!("\"w{i}\": {i}")).collect();
    let file = format!(
        r#"{{"model": {{"type": "WordLevel", "vocab": {{{}}}, "unk_token": "w0"}}}}"#,
        vocab.join(", ")
    );
    Generate {
        tokenizer: Hf::from_json(file.as_bytes()).unwrap(),
        template: None,
        response: None,
        stop: Vec::new(),
        steer: Steer::Unguided("speculative decoding"),
        sampling: false,
        vision: None,
        audio: None,
    }
}

/// Serves `served` on `engine` in the loop draft servers use.
fn serving(load: &Load, engine: &mut Engine, served: Served, stop: &AtomicBool) -> String {
    let mut batch = Plain(Batch::new(engine, Box::new(Fair)), stop);
    drive_batch(load, &mut batch, served).unwrap_err()
}

/// A `--tune` host engine at `shape`, its load and slot.
fn spec_load(
    shape: &[&str],
    peers: Option<&str>,
    check: impl FnOnce(&Load, &mut Engine, (&Graph, &Recipe), &Slot),
) {
    let g = stepper::<Norm, Swiglu>(&Config::toy(2, 32));
    let mut recipe = Recipe::default();
    for knob in shape {
        recipe.shape.parse(knob).unwrap();
    }
    let settings = host_settings();
    let mut engine = open_engine(&g, &weights(&g, &mut Noise(3)), 32, &recipe, &settings);
    let mut options = Options::default();
    options.given.insert("--tune", vec![String::new()]);
    if let Some(peers) = peers {
        options.ranks.flag("--peers", peers).unwrap();
    }
    let (slot, open) = (Arc::new(OnceLock::new()), Arc::new(Open::default()));
    let (step, turns) = (
        Progress::new(open).step("m", Unit::Items, None),
        Turns::new(RULES),
    );
    let load = Load::new(&options, INFO, &slot, step, None, &turns);
    check(&load, &mut engine, (&g, &recipe), &slot);
}

/// Answers that each take three steps.
#[derive(Default)]
struct Answers {
    left: Vec<usize>,
    submitted: usize,
    steps: usize,
}

impl SpecBatch for Answers {
    fn busy(&self) -> bool {
        !self.left.is_empty()
    }

    fn submit(&mut self, _: Request, _: Sink) {
        self.left.push(3);
        self.submitted += 1;
    }

    fn step(&mut self) -> Result<bool, Error> {
        self.steps += 1;
        for left in &mut self.left {
            *left -= 1;
        }
        self.left.retain(|&l| l > 0);
        Ok(true)
    }

    fn follow(&mut self) -> Result<(), Error> {
        Ok(())
    }
}

/// Verifies `drive_tuned` drains running answers while an apply waits.
fn drain_on_apply(tuner: &Tuner) {
    let (queue, jobs) = mpsc::channel();
    let mut feed = Feed::new(jobs, Box::new(Arrival::default()));
    let mut batch = Answers::default();
    batch.submit(Request::default(), Box::new(|_| true));
    let sink: Sink = Box::new(|_| true);
    queue.send((Request::default(), sink)).unwrap();
    // The running answer finishes. The queued one waits.
    let asked = drive_tuned(&mut batch, &mut feed, Some(tuner)).unwrap();
    assert_eq!(
        asked.unwrap().recipe.shape.get("attn_res", "warps"),
        Some(4)
    );
    assert_eq!((batch.steps, batch.submitted), (3, 1));
    assert_eq!(feed.ready(false).len(), 1);
    drop(queue);
    assert!(drive_tuned(&mut batch, &mut feed, None).unwrap().is_none());
}

#[test]
fn spec_measures() {
    spec_load(&[], None, |load, engine, at, slot| {
        let (live, tuner) = Served::reloadable(load, words(), engine, Some(at), true);
        let body = br#"{"recipe": {"shape": [["attn_res:warps", 4]]}}"#;
        assert!(live.tune.unwrap().apply(body).is_ok());
        drain_on_apply(&tuner.unwrap());
        let served = Served::new(load, words(), engine, Some(at), true);
        let stop = AtomicBool::new(false);
        let (ended, (got, refused)) = std::thread::scope(|s| {
            let asked = s.spawn(|| ask(slot, &stop));
            (serving(load, engine, served, &stop), asked.join().unwrap())
        });
        let got = got.unwrap();
        let made = got["launches"].as_u64() > Some(0) && got["tokens"] == 2;
        assert!(made, "{got}");
        assert!(refused.unwrap_err().contains("cannot reload"));
        assert_eq!(ended, Error::Stateful.to_string());
    });
}

#[test]
fn spec_schema() {
    let peers = Some("127.0.0.1:12001,127.0.0.1:12002");
    spec_load(&["batch:rows=2"], peers, |load, engine, at, _| {
        let (fixed, live) = Served::reloadable(load, words(), engine, Some(at), true);
        assert!(live.is_none());
        let refused = fixed.tune.unwrap().apply(br#"{"recipe": {}}"#).unwrap_err();
        assert!(refused.contains("cannot reload"), "{refused}");
        let mut schema = |batched| {
            let served = Served::new(load, words(), engine, Some(at), batched);
            served.tune.unwrap().schema()
        };
        let (one, many) = (schema(false), schema(true));
        assert_eq!(one["ranked"], true);
        let rows = [&one["prefill_rows"], &many["prefill_rows"]];
        assert_eq!(rows, [&json!(FAST_MAX_ROWS), &json!(2)]);
        assert_eq!([&one["slots"], &many["slots"]], [&json!(1), &json!(4)]);
    });
}

/// Measures and applies through `slot`, then stops the loop.
fn ask(slot: &Slot, stop: &AtomicBool) -> (Result<Value, String>, Result<Value, String>) {
    let model = slot.wait();
    let (tune, generator) = (model.tune.as_deref().unwrap(), model.generator.as_deref());
    let ask = br#"{"prompt_tokens": 3, "tokens": 2}"#;
    let got = tune.measure(ask, model.tokens.as_ref(), generator.unwrap());
    let refused = tune.apply(br#"{"recipe": {}}"#);
    // A last job wakes the loop, which then stops.
    stop.store(true, Ordering::Release);
    let _ = generator
        .unwrap()
        .generate(vec![1], Params::default(), Box::new(|_| true));
    (got, refused)
}

const RULES: Rules = Rules {
    budget: None,
    learn: false,
    quantum: 4.0,
};

const INFO: Info = Info {
    name: String::new(),
    context: 32,
};
