use super::tuner::{
    Asked, Measure, Reload, Tuner, plain_entries, prepare, prompts, reopen, run, values,
};
use crate::Slot;
use crate::mocks::{MockGenerator, MockTokens, json, tuned};
use crate::task::intake::Waker;
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Duration;
use tessera_engine::turns::{Rules, Turns};
use tessera_engine::{
    Engine, Graph, KnobEntry, KnobTable, Knobs, Norm, Pick, Recipe, Settings, Target,
};
use tessera_models::decoder::{Config, Swiglu, stepper};
use tessera_tasks::api::{Finish, Generator, Params, Sink, Step};

/// The mocks, with a tuner over a host toy model.
fn slot() -> Slot {
    tuned_slot().0
}

/// Host toy engine, graph, and a recipe barring `k`.
fn toy() -> (Engine, Graph, Recipe) {
    let g = stepper::<Norm, Swiglu>(&Config::toy(1, 16));
    let settings = Settings {
        backend: Pick::Cpu,
        ..Settings::default()
    };
    let mut recipe = Recipe {
        barred: vec!["k".into()],
        ..Recipe::default()
    };
    recipe.pins.mixed.insert("experts".into(), vec![2, 3]);
    let engine = Engine::open(g.clone(), 16, &recipe, &settings).unwrap();
    (engine, g, recipe)
}

/// The same, with the tuner. The running recipe bars `k`.
fn tuned_slot() -> (Slot, Arc<Tuner>) {
    let (engine, g, recipe) = toy();
    let rules = Rules {
        budget: None,
        learn: false,
        quantum: 4.0,
    };
    let asker = Turns::new(rules).seat("m", 0, 0).asker();
    let tuner = Tuner::new("m", &engine, &g, 4, &recipe, (Waker::Seat(asker), None));
    let tuner = Arc::new(tuner.slots(4));
    let generator = Arc::new(MockGenerator::default());
    (tuned(&generator, tuner.clone()), tuner)
}

/// The status and error text of a recipe with `shape`.
fn refused(slot: &Slot, path: &str, shape: Value) -> (u16, String) {
    let (status, body) = json(slot, path, Some(json!({"recipe": {"shape": shape}})));
    (
        status,
        body["error"]["message"].as_str().unwrap_or("").into(),
    )
}

#[test]
fn shape_refusals() {
    let slot = slot();
    let cases = [
        (
            json!([["attn_res:warps", 99]]),
            "`attn_res:warps` takes 1 to 32",
        ),
        (
            json!([["attn_res:warps,rows=24..32", 99]]),
            "`attn_res:warps,rows=24..32` takes 1 to 32",
        ),
        (
            json!([["attn_res:warps", 4], ["attn_res:warps", 4]]),
            "`attn_res:warps=4` changes nothing",
        ),
        (
            json!([["attn_res:warps,chip=nochip", 4]]),
            "chip `nochip` is outside the platform tables",
        ),
        (
            json!([["attn_res:nope", 4]]),
            "no kernel knob called `attn_res:nope`",
        ),
    ];
    for (shape, want) in cases {
        for path in ["/tune/explain", "/tune/apply"] {
            let (status, text) = refused(&slot, path, shape.clone());
            assert_eq!(status, 400, "{path} {shape}: {text}");
            assert!(text.contains(want), "{path}: `{text}` lacks `{want}`");
        }
    }
    let ask = json!({"recipe": {"shape": [["attn_res:warps,rows=24..32", 4]]}, "rows": [1, 24]});
    let (status, body) = json(&slot, "/tune/explain", Some(ask));
    assert_eq!(status, 200, "{body}");
    let targets: Vec<_> = body["decode"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| &r["target"]["rows"])
        .collect();
    assert_eq!(targets, [&json!(1), &json!(24)]);
}

#[test]
fn schema_kinds() {
    let (status, body) = json(&slot(), "/tune/schema", None);
    assert_eq!(status, 200);
    let knobs = body["knobs"].as_array().unwrap();
    let find = |k: &str, n: &str| {
        knobs
            .iter()
            .find(|x| x["kernel"] == k && x["name"] == n)
            .unwrap()
            .clone()
    };
    let warps = find("attn_res", "warps");
    assert_eq!(
        (&warps["kind"], &warps["base"], &warps["define"]),
        (&json!("base"), &json!(9), &json!("AR_WARPS"))
    );
    assert!(
        warps["files"]
            .as_array()
            .unwrap()
            .iter()
            .any(|f| f["backend"] == "cuda" && f["reads"] == true)
    );
    let n3 = find("attn_res", "min_groups_n3");
    assert_eq!(
        (&n3["unset"], &n3["entries"]),
        (
            &json!(true),
            &json!([{"value": 3, "rows": null, "chip": "sm_100"}])
        )
    );
    let plain = find("fast_gemv_bf16", "warps");
    assert_eq!(
        (&plain["kind"], &plain["default"]),
        (&json!("plain"), &Value::Null)
    );
    let with_def = find("listed_split", "row_cap");
    assert_eq!(
        (&with_def["kind"], &with_def["default"]),
        (&json!("plain"), &json!(16))
    );
    assert_eq!(find("kv", "grow_percent")["default"], json!(200));
    const E: KnobEntry = KnobEntry {
        name: "tile",
        value: 8,
        rows: Some((1, 4)),
        chip: Some("sm_100"),
        fault: "",
    };
    let t = KnobTable {
        kernel: "demo",
        file: "demo.rs",
        entries: &[E],
    };
    assert_eq!(
        plain_entries(&[t], "demo", "tile"),
        vec![json!({"value": 8, "rows": [1, 4], "chip": "sm_100"})]
    );
}

#[test]
fn explain_plain_reads() {
    let ask = json!({"recipe": {"shape": [["lanes:max_rows,rows=2..8", 4]]}, "rows": [1, 4]});
    let (status, body) = json(&slot(), "/tune/explain", Some(ask));
    assert_eq!(status, 200, "{body}");
    let find_lanes = |i: usize| {
        body["decode"][i]["values"]
            .as_array()
            .unwrap()
            .iter()
            .find(|v| v["kind"] == "plain" && v["kernel"] == "lanes" && v["name"] == "max_rows")
            .unwrap()
            .clone()
    };
    let (r1, r4) = (find_lanes(0), find_lanes(1));
    assert_eq!(
        (&r1["from"], &r1["value"], &r1["default"]),
        (&json!("default"), &json!(32), &json!(32))
    );
    assert_eq!((&r4["from"], &r4["value"]), (&json!("recipe"), &json!(4)));
}

#[test]
fn values_resolve() {
    let rules = BTreeSet::from(["attn_res_cuda"]);
    let mut knobs = Knobs::default();
    knobs.set("attn_res:warps,rows=24..32", 4).unwrap();
    let at = |rows, chip| values(&rules, "cuda", &Target { rows, chip }, &knobs);
    let pick = |all: Value, name: &str| {
        let hit = all.as_array().unwrap().iter().find(|v| v["name"] == name);
        let hit = hit.unwrap().clone();
        (hit["value"].clone(), hit["from"].clone())
    };
    assert_eq!(pick(at(1, "sm_121"), "warps"), (json!(9), json!("base")));
    assert_eq!(pick(at(24, "sm_121"), "warps"), (json!(4), json!("recipe")));
    let n3 = |chip| pick(at(1, chip), "min_groups_n3");
    assert_eq!(n3("sm_100"), (json!(3), json!("entry")));
    assert_eq!(n3("sm_121"), (json!(0), json!("unset")));
    assert_eq!(values(&rules, "rocm", &Target::NONE, &knobs), json!([]));
}

#[test]
fn apply_keeps_fields() {
    let (slot, tuner) = tuned_slot();
    let ask = json!({"recipe": {"shape": [["attn_res:warps", 4]]}});
    let (status, body) = json(&slot, "/tune/apply", Some(ask.clone()));
    assert_eq!((status, &body["applying"]), (200, &json!(true)));
    assert_eq!(json(&slot, "/tune/apply", Some(ask.clone())).0, 400);
    let asked = tuner.take().unwrap();
    assert_eq!(asked.recipe.barred, ["k"]);
    assert_eq!(asked.recipe.pins.mixed.get("experts"), Some(&vec![2, 3]));
    assert_eq!(asked.recipe.shape.get("attn_res", "warps"), Some(4));
    // Other ranks get the same ask to lower.
    let sent: Value = serde_json::from_slice(&asked.ask).unwrap();
    assert_eq!(sent, ask);
}

#[test]
fn reload_stages() {
    let asked = || Asked {
        recipe: Recipe::default(),
        ask: Vec::new(),
    };
    let mut reload = Reload::default();
    assert!(!reload.applying() && reload.take().is_none());
    reload.ask(asked()).unwrap();
    assert!(reload.applying());
    assert!(reload.ask(asked()).is_err());
    assert!(reload.take().is_some());
    // Loading: nothing to take, and a new apply waits.
    assert!(reload.take().is_none() && reload.applying());
    assert!(reload.ask(asked()).is_err());
    reload.done(0.5, Some("failed".into()));
    assert!(!reload.applying());
    reload.ask(asked()).unwrap();
}

#[test]
fn prepare_lowers_ask() {
    let (engine, _, now) = toy();
    let ask = |warps: u64| {
        let ask = json!({"recipe": {"shape": [["attn_res:warps", warps]]}});
        serde_json::to_vec(&ask).unwrap()
    };
    let recipe = prepare(&engine, &now, &ask(4), 4).unwrap();
    assert_eq!(recipe.barred, ["k"]);
    assert_eq!(recipe.pins.mixed.get("experts"), Some(&vec![2, 3]));
    assert_eq!(recipe.shape.get("attn_res", "warps"), Some(4));
    let refused = prepare(&engine, &now, &ask(99), 4).unwrap_err();
    assert!(refused.contains("takes 1 to 32"), "{refused}");
}

#[test]
fn measure_streams() {
    let built = |ask: Value| {
        let ask: Measure = serde_json::from_value(ask).unwrap();
        let each = prompts(&MockTokens, &ask).unwrap();
        let text = |p: &Vec<u32>| p.iter().filter_map(|&c| char::from_u32(c)).collect();
        each.iter().map(text).collect::<Vec<String>>()
    };
    assert_eq!(built(json!({"prompt_tokens": 5, "tokens": 1})), ["The q"]);
    let ask = json!({"prompt_tokens": 6, "tokens": 2, "streams": 2, "text": "abcd"});
    assert_eq!(built(ask.clone()), ["abcdab", "cdabcd"]);
    let each = prompts(&MockTokens, &serde_json::from_value(ask).unwrap()).unwrap();
    let ran = run(each, 2, &MockGenerator::default()).unwrap();
    let sizes: Vec<_> = ran
        .iter()
        .map(|r| (r.prompt_tokens, r.tokens, r.cached))
        .collect();
    assert_eq!(sizes, [(6, 2, 3), (6, 2, 3)]);
    assert!(
        ran.iter()
            .all(|r| r.first <= r.last && r.last <= Some(r.seconds))
    );
    let slot = slot();
    let cases = [
        (json!({"streams": 0}), "`streams` takes 1 to 4"),
        (json!({"streams": 5}), "`streams` takes 1 to 4"),
        (json!({"text": ""}), "`text` has no tokens"),
    ];
    for (extra, want) in cases {
        let mut ask = json!({"prompt_tokens": 2, "tokens": 1});
        ask.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let (status, body) = json(&slot, "/tune/measure", Some(ask));
        assert_eq!(status, 400, "{body}");
        assert_eq!(body["error"]["message"], want);
    }
    for streams in [8, 65] {
        let ask = json!({"prompt_tokens": 12, "tokens": 1, "streams": streams});
        let each = prompts(&MockTokens, &serde_json::from_value(ask).unwrap()).unwrap();
        let firsts: BTreeSet<u32> = each.iter().map(|p| p[0]).collect();
        assert_eq!(firsts.len(), streams);
        assert!(each.iter().all(|p| p.len() == 12));
    }
}

/// Shows `shown` tokens, waits, then ends at `tokens`.
struct Delayed {
    shown: usize,
    tokens: usize,
}

impl Generator for Delayed {
    fn generate(&self, _: Vec<u32>, _: Params, mut sink: Sink) -> Result<(), tessera_tasks::Error> {
        for id in 0..self.shown as u32 {
            sink(Step::Token {
                id,
                text: String::new(),
            });
        }
        std::thread::sleep(Duration::from_millis(20));
        sink(Step::Done {
            text: String::new(),
            finish: Finish::Stop,
            tokens: self.tokens,
            cached: 0,
        });
        Ok(())
    }
}

#[test]
fn measure_times_tokens() {
    let ran = |shown, tokens| run(vec![vec![1]], 4, &Delayed { shown, tokens }).unwrap()[0];
    // A stop id step adds time after the last token.
    let late = ran(2, 2);
    let (first, last) = (late.first.unwrap(), late.last.unwrap());
    assert!(first <= last && last + 0.015 < late.seconds, "{late:?}");
    let none = ran(0, 0);
    assert_eq!((none.first, none.last), (None, None));
    // A cut stop ends on a token only `Done` counts.
    let cut = ran(1, 2);
    assert_eq!(cut.last, Some(cut.seconds));
}

#[test]
fn reopen_shapes() {
    let shaped = |warps| {
        let mut recipe = Recipe::default();
        recipe.shape.set("attn_res:warps", warps).unwrap();
        recipe
    };
    let (current, candidate) = (shaped(2), shaped(4));
    let seen = std::cell::RefCell::new(Vec::new());
    // Each open sees its own recipe's shape. Warps 4 fail.
    let open = |r: &Recipe| {
        let warps = r.shape.get("attn_res", "warps");
        seen.borrow_mut().push(warps);
        warps.filter(|&w| w == 2).ok_or(format!("{warps:?}"))
    };
    let (got, now, failed) = reopen(&current, candidate.clone(), open).unwrap();
    assert_eq!((got, failed.as_deref()), (2, Some("Some(4)")));
    assert_eq!(now.shape, current.shape);
    assert_eq!(seen.take(), [Some(4), Some(2)]);
    let (_, now, failed) = reopen(&candidate, current.clone(), open).unwrap();
    assert_eq!((now.shape, failed), (current.shape, None));
    assert_eq!(seen.take(), [Some(2)]);
}
