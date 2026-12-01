//! In-place single-rank recipe retuning without weight reloads.

use tessera_engine::kv::{KvConfig, StoreStats};
use tessera_engine::testing::{collect_ids as ids, gen_events as events, open_engine};
use tessera_engine::{Batch, Engine, Event, Fair, Graph, Pick, Request, Tensor};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{
    Compute, Draft, Dtype, Launching, Pins, Propose, Recipe, Rule, Settings, T, Tree, kept,
};
use tessera_models::decoder::{Config, Swiglu, stepper};
use tessera_testkit::{Noise, weights};
use tessera_trace::Norm;

fn cpu_settings() -> Settings {
    Settings {
        backend: Pick::Cpu,
        ..Settings::default()
    }
}

fn toy(seqs: u64, ctx: u64, seed: u64) -> (Graph, Vec<Tensor>) {
    let graph = stepper::<Norm, Swiglu>(&Config::toy(seqs, ctx));
    let w = weights(&graph, &mut Noise(seed));
    (graph, w)
}

fn generate(engine: &mut Engine, prompt: &[u32], max_tokens: usize) -> Vec<u32> {
    let req = Request {
        tokens: prompt.to_vec(),
        max_tokens,
        ..Request::default()
    };
    ids(&events(engine, req))
}

fn fresh(
    graph: &Graph,
    w: &[Tensor],
    ctx: usize,
    recipe: &Recipe,
    prompt: &[u32],
    max_tokens: usize,
) -> Vec<u32> {
    let mut engine = open_engine(graph, w, ctx, recipe, &cpu_settings());
    generate(&mut engine, prompt, max_tokens)
}

fn run_reuse(engine: &mut Engine, prompt: &[u32], max_tokens: usize) -> Vec<u32> {
    let (tx, rx) = std::sync::mpsc::channel();
    let mut batch = Batch::new(engine, Box::new(Fair));
    batch.reuse();
    batch.submit(
        Request {
            tokens: prompt.to_vec(),
            max_tokens,
            ..Request::default()
        },
        Box::new(move |ev| {
            if let Event::Token(id) = ev {
                let _ = tx.send(id);
            }
            true
        }),
    );
    while batch.step().unwrap() {}
    drop(batch);
    rx.into_iter().collect()
}

fn paged_base() -> Recipe {
    Recipe {
        kept: &kept::PAGED16,
        ..Recipe::default()
    }
}

fn act_bf16(base: &Recipe) -> Recipe {
    Recipe {
        pins: Pins {
            activations: BF16_FORM,
            ..base.pins.clone()
        },
        ..base.clone()
    }
}

fn ssd_store(tag: &str) -> (std::path::PathBuf, KvConfig) {
    let dir = tessera_testkit::scratch(&format!("{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let spec = format!("ssd:{},size=16M,persist=on,keep=all", dir.display());
    (dir, KvConfig::parse(&spec).unwrap())
}

fn long_prompt() -> Vec<u32> {
    (0..35).map(|i| 1 + i % 7).collect()
}

fn ssd_step(
    (g, w, prompt): (&Graph, &[Tensor], &[u32]),
    open: &Recipe,
    next: Option<&Recipe>,
    store: &KvConfig,
    attach_after: bool,
) -> (Vec<u32>, StoreStats) {
    let mut e = open_engine(g, w, 64, open, &cpu_settings());
    if !attach_after {
        e.set_kv_store(store).unwrap();
    }
    if let Some(target) = next {
        assert!(e.retune(target).unwrap());
    }
    if attach_after {
        e.set_kv_store(store).unwrap();
    }
    let toks = run_reuse(&mut e, prompt, 3);
    let st = e.kv_store_stats().unwrap();
    (toks, st)
}

#[test]
fn retune_matches_fresh() {
    let (graph, w) = toy(2, 16, 41);
    let mut engine = open_engine(&graph, &w, 16, &Recipe::default(), &cpu_settings());
    // Move runner off the initial single-row plan bucket first.
    let _ = generate(&mut engine, &[3, 9, 4, 2], 4);
    let mut next = Recipe {
        barred: vec!["lanes".into()],
        launch: Launching {
            graphs: false,
            pdl: false,
        },
        ..Recipe::default()
    };
    next.shape.parse("tiled:band=4").unwrap();
    assert!(engine.retune(&next).unwrap());
    assert!(!engine.kernels().contains_key("lanes"));
    for prompt in [&[1u32, 5, 2][..], &[7, 3, 8, 4, 6][..]] {
        assert_eq!(
            generate(&mut engine, prompt, 5),
            fresh(&graph, &w, 16, &next, prompt, 5)
        );
    }
}

#[test]
fn retune_paged_matches() {
    let (graph, w) = toy(2, 16, 53);
    let base = Recipe {
        kept: Engine::paged_layout(),
        ..Recipe::default()
    };
    let mut engine = open_engine(&graph, &w, 16, &base, &cpu_settings());
    let _ = generate(&mut engine, &[2, 6, 1, 8], 4);
    let next = Recipe {
        barred: vec!["lanes".into()],
        ..base
    };
    assert!(engine.retune(&next).unwrap());
    assert!(!engine.kernels().contains_key("lanes"));
    assert_eq!(
        generate(&mut engine, &[4, 7, 2], 5),
        fresh(&graph, &w, 16, &next, &[4, 7, 2], 5)
    );
}

#[test]
fn retune_rejects_incompatible() {
    let (graph, w) = toy(1, 16, 67);
    let base = Recipe {
        pins: Pins::all(F32_FORM),
        ..Recipe::default()
    };
    let mut engine = open_engine(&graph, &w, 16, &base, &cpu_settings());
    let want = generate(&mut engine, &[3, 9, 4], 5);
    let bad_weights = Recipe {
        pins: Pins {
            weights: BF16_FORM,
            ..Pins::all(F32_FORM)
        },
        ..base.clone()
    };
    let bad_kept = Recipe {
        dtype: vec![Dtype::parse("@kept=bf16").unwrap()],
        ..base.clone()
    };
    let bad_layout = Recipe {
        kept: Engine::paged_layout(),
        ..base
    };
    for bad in [&bad_weights, &bad_kept, &bad_layout] {
        assert!(!engine.retune(bad).unwrap());
    }
    assert_eq!(generate(&mut engine, &[3, 9, 4], 5), want);
}

#[test]
fn retune_isolates_prefix() {
    let (g, w) = toy(2, 64, 67);
    let (base, prompt) = (paged_base(), long_prompt());
    let mut engine = open_engine(&g, &w, 64, &base, &cpu_settings());
    engine
        .set_kv_store(&KvConfig::parse("ram:,size=16M;ram:,size=16M").unwrap())
        .unwrap();

    let exact_toks = run_reuse(&mut engine, &prompt, 3);
    let s0 = engine.kv_store_stats().unwrap();
    assert!(s0.saves > 0 && s0.hits == 0);

    let bf16 = Recipe {
        compute: Compute::Bf16,
        ..base.clone()
    };
    assert!(engine.retune(&bf16).unwrap());
    let got = run_reuse(&mut engine, &prompt, 3);
    let s1 = engine.kv_store_stats().unwrap();
    assert!(s1.hits == s0.hits && s1.saves > s0.saves);
    assert_eq!(got, fresh(&g, &w, 64, &bf16, &prompt, 3));

    let _ = run_reuse(&mut engine, &prompt, 3);
    let s2 = engine.kv_store_stats().unwrap();
    assert!(s2.hits > s1.hits);

    let act = act_bf16(&base);
    assert!(engine.retune(&act).unwrap());
    let got_act = run_reuse(&mut engine, &prompt, 3);
    let s3 = engine.kv_store_stats().unwrap();
    assert!(s3.hits == s2.hits && s3.saves > s2.saves);
    assert_eq!(got_act, fresh(&g, &w, 64, &act, &prompt, 3));

    assert!(engine.retune(&base).unwrap());
    let back = run_reuse(&mut engine, &prompt, 3);
    assert!(engine.kv_store_stats().unwrap().hits > s3.hits && back == exact_toks);
}

#[test]
fn retune_ssd_isolates() {
    let (g, w) = toy(2, 64, 71);
    let (base, prompt) = (paged_base(), long_prompt());
    let bf16 = Recipe {
        compute: Compute::Bf16,
        ..base.clone()
    };
    let (act, (dir, store)) = (act_bf16(&base), ssd_store("retune-ssd"));
    let case = (&g, w.as_slice(), prompt.as_slice());

    let (bf16_toks, s1) = ssd_step(case, &base, Some(&bf16), &store, false);
    assert!(s1.saves > 0 && s1.hits == 0);
    let (exact_toks, s2) = ssd_step(case, &base, Some(&base), &store, false);
    assert!(s2.hits == 0 && s2.saves > 0);
    assert_eq!(exact_toks, fresh(&g, &w, 64, &base, &prompt, 3));

    for (recipe, want) in [(&base, &exact_toks), (&bf16, &bf16_toks)] {
        let (toks, st) = ssd_step(case, recipe, None, &store, false);
        assert!(st.hits > 0 && st.saves == 0 && &toks == want);
    }

    let (act_toks, s4) = ssd_step(case, &base, Some(&act), &store, true);
    assert!(s4.hits == 0 && s4.saves > 0);
    assert_eq!(act_toks, fresh(&g, &w, 64, &act, &prompt, 3));
    let _ = std::fs::remove_dir_all(&dir);
}

struct Opaque;
impl Propose for Opaque {
    fn at(&self, _: &Tree, _: T) -> Option<Vec<Draft>> {
        None
    }
}

fn uleb(out: &mut Vec<u8>, mut n: u64) {
    loop {
        let b = (n as u8) & 0x7f;
        n >>= 7;
        out.push(if n == 0 { b } else { b | 0x80 });
        if n == 0 {
            break;
        }
    }
}

fn sleb(out: &mut Vec<u8>, mut n: i64) {
    loop {
        let b = (n as u8) & 0x7f;
        n >>= 7;
        let done = (n == 0 && b & 0x40 == 0) || (n == -1 && b & 0x40 != 0);
        out.push(if done { b } else { b | 0x80 });
        if done {
            break;
        }
    }
}

fn wasm_sec(out: &mut Vec<u8>, id: u8, body: &[u8]) {
    out.push(id);
    uleb(out, body.len() as u64);
    out.extend_from_slice(body);
}

fn wasm_rule(tag: &str) -> &'static Rule {
    let manifest = format!(
        r#"{{"abi":6,"kernels":[{{"name":"wk","entry":"k","cuda":"// {tag}"}}],"rules":[{{"name":"wasm_matmul","site":"matmul"}}]}}"#
    );
    let (m, o) = (manifest.as_bytes(), b"null".as_slice());
    let mut bin = vec![0x00, b'a', b's', b'm', 1, 0, 0, 0];
    let types = [
        3, 0x60, 1, 0x7f, 1, 0x7f, 0x60, 0, 1, 0x7e, 0x60, 2, 0x7f, 0x7f, 1, 0x7e,
    ];
    wasm_sec(&mut bin, 1, &types);
    wasm_sec(&mut bin, 3, &[3, 0, 1, 2]);
    wasm_sec(&mut bin, 5, &[1, 0, 1]);
    let mut exp = vec![4];
    for (name, kind, idx) in [
        ("memory", 2u8, 0u8),
        ("alloc", 0, 0),
        ("manifest", 0, 1),
        ("propose", 0, 2),
    ] {
        uleb(&mut exp, name.len() as u64);
        exp.extend_from_slice(name.as_bytes());
        exp.extend_from_slice(&[kind, idx]);
    }
    wasm_sec(&mut bin, 7, &exp);
    let mut code = vec![3];
    for (op, val) in [
        (0x41u8, 32768i64),
        (0x42, m.len() as i64),
        (0x42, (16384i64 << 32) | o.len() as i64),
    ] {
        let mut body = vec![0, op];
        sleb(&mut body, val);
        body.push(0x0b);
        uleb(&mut code, body.len() as u64);
        code.extend_from_slice(&body);
    }
    wasm_sec(&mut bin, 10, &code);
    let mut data = vec![2];
    for (off, seg) in [(0i64, m), (16384, o)] {
        data.extend_from_slice(&[0, 0x41]);
        sleb(&mut data, off);
        data.push(0x0b);
        uleb(&mut data, seg.len() as u64);
        data.extend_from_slice(seg);
    }
    wasm_sec(&mut bin, 11, &data);
    tessera_wasm::load(&bin).unwrap()[0]
}

fn rules_ssd(
    case: (&Graph, &[Tensor], &[u32]),
    base: &Recipe,
    store: &KvConfig,
    rules: Vec<&'static Rule>,
) -> (Vec<u32>, StoreStats) {
    let recipe = Recipe {
        rules,
        ..base.clone()
    };
    ssd_step(case, &recipe, None, store, false)
}

#[test]
fn retune_wasm_ssd() {
    let (g, w) = toy(2, 64, 73);
    let (base, prompt, (dir, store)) = (paged_base(), long_prompt(), ssd_store("retune-wasm"));
    let case = (&g, w.as_slice(), prompt.as_slice());
    let (v1, s1) = rules_ssd(case, &base, &store, vec![wasm_rule("v1")]);
    let (v1b, s2) = rules_ssd(case, &base, &store, vec![wasm_rule("v1")]);
    let (_, s3) = rules_ssd(case, &base, &store, vec![wasm_rule("v2")]);
    assert!(s1.saves > 0 && s1.hits == 0 && s2.hits > 0 && s2.saves == 0 && v1b == v1);
    assert!(s3.hits == 0 && s3.saves > 0);
    // Tied rule names keep registration order across restarts.
    let (ab, s4) = rules_ssd(case, &base, &store, vec![wasm_rule("a"), wasm_rule("b")]);
    let (ab2, s5) = rules_ssd(case, &base, &store, vec![wasm_rule("a"), wasm_rule("b")]);
    let (_, s6) = rules_ssd(case, &base, &store, vec![wasm_rule("b"), wasm_rule("a")]);
    assert!(s4.saves > 0 && s4.hits == 0 && s5.hits > 0 && s5.saves == 0 && ab2 == ab);
    assert!(s6.hits == 0 && s6.saves > 0);
    let opaque = Rule::made("opaque", "retune_test", Opaque);
    let (_, s7) = rules_ssd(case, &base, &store, vec![opaque]);
    assert!(s7.hits == 0 && s7.saves == 0);
    let _ = std::fs::remove_dir_all(&dir);
}
