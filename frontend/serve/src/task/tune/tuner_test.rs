use super::tuner::{Measure, Reload, Tuner, plain_entries, plain_values, prompts, run, values};
use crate::Slot;
use crate::mocks::{MockGenerator, MockTokens, json, tuned};
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Duration;
use tessera_engine::turns::{Rules, Turns};
use tessera_engine::{
    Engine, KnobEntry, KnobRead, KnobTable, Knobs, Norm, Pick, Recipe, Settings, Target,
};
use tessera_models::decoder::{Config, Swiglu, stepper};
use tessera_tasks::api::{Finish, Generator, Params, Sink, Step};

/// The mocks, with a tuner over a host toy model.
fn slot() -> Slot {
    tuned_slot().0
}

/// The same, with the tuner. The running recipe bars `k`.
fn tuned_slot() -> (Slot, Arc<Tuner>) {
    let g = stepper::<Norm, Swiglu>(&Config::toy(1, 16));
    let settings = Settings {
        backend: Pick::Cpu,
        ..Settings::default()
    };
    let recipe = Recipe {
        barred: vec!["k".into()],
        ..Recipe::default()
    };
    let engine = Engine::open(g.clone(), 16, &recipe, &settings).unwrap();
    let rules = Rules {
        budget: None,
        learn: false,
        quantum: 4.0,
    };
    let asker = Turns::new(rules).seat("m", 0, 0).asker();
    let tuner = Tuner::new("m", &engine, &g, 4, &recipe, (asker, None));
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
        (
            json!([["nokernel:warps", 4]]),
            "no kernel knob called `nokernel:warps`",
        ),
    ];
    for (shape, want) in cases {
        for path in ["/tune/explain", "/tune/apply"] {
            let (status, text) = refused(&slot, path, shape.clone());
            assert_eq!(status, 400, "{path} {shape}: {text}");
            assert!(text.contains(want), "{path}: `{text}` lacks `{want}`");
        }
    }
    let shape = json!([["attn_res:warps,rows=24..32", 4]]);
    let ask = json!({"recipe": {"shape": shape}, "rows": [1, 24]});
    let (status, body) = json(&slot, "/tune/explain", Some(ask));
    assert_eq!(status, 200, "{body}");
    let rows: Vec<&Value> = body["decode"].as_array().unwrap().iter().collect();
    let targets: Vec<&Value> = rows.iter().map(|r| &r["target"]["rows"]).collect();
    assert_eq!(targets, [&json!(1), &json!(24)]);
}

#[test]
fn schema_kinds() {
    let (status, body) = json(&slot(), "/tune/schema", None);
    assert_eq!(status, 200);
    let knobs = body["knobs"].as_array().unwrap();
    let find = |kernel: &str, name: &str| {
        let hit = knobs
            .iter()
            .find(|k| k["kernel"] == kernel && k["name"] == name);
        hit.unwrap_or_else(|| panic!("no {kernel}:{name}")).clone()
    };
    let warps = find("attn_res", "warps");
    assert_eq!(
        (&warps["kind"], &warps["base"], &warps["define"]),
        (&json!("base"), &json!(9), &json!("AR_WARPS"))
    );
    let files = warps["files"].as_array().unwrap();
    assert!(
        files
            .iter()
            .any(|f| f["backend"] == "cuda" && f["reads"] == true)
    );
    let n3 = find("attn_res", "min_groups_n3");
    assert_eq!(n3["unset"], true);
    assert_eq!(
        n3["entries"],
        json!([{"value": 3, "rows": null, "chip": "sm_100"}])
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
    const ENTRY: KnobEntry = KnobEntry {
        name: "tile",
        value: 8,
        rows: Some((1, 4)),
        chip: Some("sm_100"),
        fault: "",
    };
    let table = KnobTable {
        kernel: "demo",
        file: "demo.rs",
        entries: &[ENTRY],
    };
    let want = vec![json!({"value": 8, "rows": [1, 4], "chip": "sm_100"})];
    assert_eq!(plain_entries(&[table], "demo", "tile"), want);
}

#[test]
fn explain_plain_reads() {
    let ask = json!({
        "recipe": {"shape": [["lanes:max_rows,rows=2..8", 4]]},
        "rows": [1, 4],
    });
    let (status, body) = json(&slot(), "/tune/explain", Some(ask));
    assert_eq!(status, 200, "{body}");
    let find_lanes = |idx: usize| {
        body["decode"][idx]["values"]
            .as_array()
            .unwrap()
            .iter()
            .find(|v| v["kind"] == "plain" && v["kernel"] == "lanes" && v["name"] == "max_rows")
            .cloned()
            .unwrap_or_else(|| panic!("missing lanes:max_rows at decode[{idx}]"))
    };
    let r1 = find_lanes(0);
    assert_eq!(
        (&r1["from"], &r1["value"], &r1["default"]),
        (&json!("unset"), &Value::Null, &Value::Null)
    );
    let r4 = find_lanes(1);
    assert_eq!((&r4["from"], &r4["value"]), (&json!("recipe"), &json!(4)));

    let formatted = plain_values(&[
        KnobRead {
            rule: "demo_rule",
            kernel: "demo".into(),
            name: "tile".into(),
            value: Some(16),
            default: Some(16),
            from: "default",
            chosen: true,
        },
        KnobRead {
            rule: "demo_rule",
            kernel: "demo".into(),
            name: "ahead".into(),
            value: Some(4),
            default: None,
            from: "dynamic",
            chosen: true,
        },
    ]);
    assert_eq!(
        formatted,
        vec![
            json!({
                "kind": "plain", "rule": "demo_rule", "kernel": "demo", "name": "tile",
                "value": 16, "default": 16, "from": "default", "chosen": true,
            }),
            json!({
                "kind": "plain", "rule": "demo_rule", "kernel": "demo", "name": "ahead",
                "value": 4, "default": null, "from": "dynamic", "chosen": true,
            }),
        ]
    );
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
    assert_eq!(json(&slot, "/tune/apply", Some(ask)).0, 400);
    let recipe = tuner.take().unwrap();
    assert_eq!(recipe.barred, ["k"]);
    assert_eq!(recipe.shape.get("attn_res", "warps"), Some(4));
}

#[test]
fn reload_stages() {
    let mut reload = Reload::default();
    assert!(!reload.applying() && reload.take().is_none());
    reload.ask(Recipe::default()).unwrap();
    assert!(reload.applying());
    assert!(reload.ask(Recipe::default()).is_err());
    assert!(reload.take().is_some());
    // Loading: nothing to take, and a new apply waits.
    assert!(reload.take().is_none() && reload.applying());
    assert!(reload.ask(Recipe::default()).is_err());
    reload.done(0.5, Some("failed".into()));
    assert!(!reload.applying());
    reload.ask(Recipe::default()).unwrap();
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
}

#[test]
fn measure_prompts_differ() {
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
