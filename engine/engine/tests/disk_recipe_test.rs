//! Recipe-scoped disk KV prefix cache isolation.

use tessera_engine::comm::Transport;
use tessera_engine::kv::{KvConfig, StoreStats};
use tessera_engine::testing::{float_weights, loopback_links, open_engine, two_place};
use tessera_engine::{Batch, DType, Engine, Event, Fair, Graph, Pick, Request, Tensor};
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Compute, Draft, Pins, Propose, Recipe, Rule, Settings, T, Tree, Wires, kept};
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

fn run_reuse(engine: &mut Engine, prompt: &[u32], max_tokens: usize) -> (Vec<u32>, Option<usize>) {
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
            let _ = tx.send(ev);
            true
        }),
    );
    while batch.step().unwrap() {}
    drop(batch);
    let (mut toks, mut kept) = (Vec::new(), None);
    for ev in rx {
        match ev {
            Event::Token(id) => toks.push(id),
            Event::Kept(n) if kept.is_none() => kept = Some(n),
            _ => {}
        }
    }
    (toks, kept)
}

fn paged_base() -> Recipe {
    Recipe {
        kept: &kept::PAGED16,
        ..Recipe::default()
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

fn ssd_run(
    (g, w, prompt): (&Graph, &[Tensor], &[u32]),
    recipe: &Recipe,
    store: &KvConfig,
) -> (Vec<u32>, StoreStats) {
    let mut e = open_engine(g, w, 64, recipe, &cpu_settings());
    e.set_kv_store(store).unwrap();
    let (toks, _) = run_reuse(&mut e, prompt, 3);
    let st = e.kv_store_stats().unwrap();
    (toks, st)
}

#[test]
fn disk_recipe_isolation() {
    let (g, w) = toy(2, 64, 71);
    let (base, prompt) = (paged_base(), long_prompt());
    let bf16 = Recipe {
        compute: Compute::Bf16,
        ..base.clone()
    };
    let act = Recipe {
        pins: Pins {
            activations: BF16_FORM,
            ..base.pins.clone()
        },
        ..base.clone()
    };
    let mut mixed_a = base.clone();
    mixed_a.pins.mixed.insert("w0".into(), vec![2, 4]);
    let mut mixed_b = base.clone();
    mixed_b.pins.mixed.insert("w0".into(), vec![4, 2]);
    let (dir, store) = ssd_store("disk-recipe");
    let case = (&g, w.as_slice(), prompt.as_slice());

    let (bf16_toks, s1) = ssd_run(case, &bf16, &store);
    assert!(s1.saves > 0 && s1.hits == 0);
    let (exact_toks, s2) = ssd_run(case, &base, &store);
    assert!(s2.hits == 0 && s2.saves > 0);
    for (recipe, want) in [(&base, &exact_toks), (&bf16, &bf16_toks)] {
        let (toks, st) = ssd_run(case, recipe, &store);
        assert!(st.hits > 0 && st.saves == 0 && &toks == want);
    }

    let (_, s3) = ssd_run(case, &act, &store);
    assert!(s3.hits == 0 && s3.saves > 0);
    let (ma_toks, s4) = ssd_run(case, &mixed_a, &store);
    assert!(s4.hits == 0 && s4.saves > 0);
    let (ma_hit, s5) = ssd_run(case, &mixed_a, &store);
    assert!(s5.hits > 0 && s5.saves == 0 && ma_hit == ma_toks);
    let (_, s6) = ssd_run(case, &mixed_b, &store);
    assert!(s6.hits == 0 && s6.saves > 0);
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
    ssd_run(case, &recipe, store)
}

#[test]
fn disk_wasm_isolation() {
    let (g, w) = toy(2, 64, 73);
    let (base, prompt, (dir, store)) = (paged_base(), long_prompt(), ssd_store("disk-wasm"));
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
    let opaque = Rule::made("opaque", "disk_recipe_test", Opaque);
    let (_, s7) = rules_ssd(case, &base, &store, vec![opaque]);
    assert!(s7.hits == 0 && s7.saves == 0);
    let _ = std::fs::remove_dir_all(&dir);
}

fn ranked_ssd_run(
    (g, seed, prompt): (&Graph, u64, &[u32]),
    recipe: &Recipe,
    wire: Option<DType>,
    store: &KvConfig,
) -> (Vec<u32>, Option<usize>, StoreStats) {
    let [[s0, s1], [c0, c1]] = loopback_links();
    let (fg, fr, fs) = (g.clone(), recipe.clone(), store.clone());
    let follower = std::thread::spawn(move || {
        let loaded = float_weights(&fg, seed);
        let mut e = Engine::open_ranked(
            fg,
            64,
            (&fr, &cpu_settings()),
            two_place(false).with_wire(wire),
            s1,
            Box::new(c1) as Box<dyn Transport>,
        )
        .unwrap();
        e.load(&loaded).unwrap();
        e.set_kv_store(&fs).unwrap();
        e.follow().unwrap();
    });
    let loaded = float_weights(g, seed);
    let mut lead = Engine::open_ranked(
        g.clone(),
        64,
        (recipe, &cpu_settings()),
        two_place(false).with_wire(wire),
        s0,
        Box::new(c0) as Box<dyn Transport>,
    )
    .unwrap();
    lead.load(&loaded).unwrap();
    lead.set_kv_store(store).unwrap();
    let (toks, kept) = run_reuse(&mut lead, prompt, 3);
    let st = lead.kv_store_stats().unwrap();
    lead.dismiss().unwrap();
    follower.join().unwrap();
    (toks, kept, st)
}

fn sums_recipe(base: &Recipe, sums: Wires) -> Recipe {
    Recipe {
        sums,
        ..base.clone()
    }
}

#[test]
fn disk_sums_isolation() {
    let (g, _) = toy(2, 64, 79);
    let (base, prompt, (dir, store)) = (paged_base(), long_prompt(), ssd_store("disk-sums"));
    let case = (&g, 79, prompt.as_slice());

    let f32_all = sums_recipe(
        &base,
        Wires {
            all: Some(DType::F32),
            ..Wires::default()
        },
    );
    let bf16_all = sums_recipe(
        &base,
        Wires {
            all: Some(DType::Bf16),
            ..Wires::default()
        },
    );
    let (t1, k1, s1) = ranked_ssd_run(case, &f32_all, None, &store);
    assert!(s1.saves > 0 && s1.hits == 0 && k1.is_none());
    let (t2, k2, s2) = ranked_ssd_run(case, &bf16_all, None, &store);
    assert!(s2.hits == 0 && s2.saves > 0 && k2.is_none());
    for (recipe, want) in [(&f32_all, &t1), (&bf16_all, &t2)] {
        let (toks, kept, st) = ranked_ssd_run(case, recipe, None, &store);
        assert!(st.hits > 0 && st.saves == 0 && kept == Some(32) && &toks == want);
    }

    // Ordered named and scoped sum rules preserve last-match-wins isolation.
    let named_a = sums_recipe(
        &base,
        Wires {
            named: vec![("*".into(), DType::Bf16), ("*.o.*".into(), DType::F32)],
            ..Wires::default()
        },
    );
    let named_b = sums_recipe(
        &base,
        Wires {
            named: vec![("*.o.*".into(), DType::F32), ("*".into(), DType::Bf16)],
            ..Wires::default()
        },
    );
    let (na, k3, s3) = ranked_ssd_run(case, &named_a, None, &store);
    assert!(s3.saves > 0 && s3.hits == 0 && k3.is_none());
    let (na2, k4, s4) = ranked_ssd_run(case, &named_a, None, &store);
    assert!(s4.hits > 0 && s4.saves == 0 && k4 == Some(32) && na2 == na);
    let (_, k5, s5) = ranked_ssd_run(case, &named_b, None, &store);
    assert!(s5.hits == 0 && s5.saves > 0 && k5.is_none());

    let spots_a = sums_recipe(
        &base,
        Wires {
            spots: vec![
                ("layer.0".into(), DType::Bf16),
                ("layer.0.attention".into(), DType::F32),
            ],
            ..Wires::default()
        },
    );
    let spots_b = sums_recipe(
        &base,
        Wires {
            spots: vec![
                ("layer.0.attention".into(), DType::F32),
                ("layer.0".into(), DType::Bf16),
            ],
            ..Wires::default()
        },
    );
    let (sa, k6, s6) = ranked_ssd_run(case, &spots_a, None, &store);
    assert!(s6.saves > 0 && s6.hits == 0 && k6.is_none());
    let (sa2, k7, s7) = ranked_ssd_run(case, &spots_a, None, &store);
    assert!(s7.hits > 0 && s7.saves == 0 && k7 == Some(32) && sa2 == sa);
    let (_, k8, s8) = ranked_ssd_run(case, &spots_b, None, &store);
    assert!(s8.hits == 0 && s8.saves > 0 && k8.is_none());

    // Setup wire overrides isolate even when recipe.sums is default.
    let (wf, k9, s9) = ranked_ssd_run(case, &base, Some(DType::F32), &store);
    assert!(s9.saves > 0 && s9.hits == 0 && k9.is_none());
    let (wf2, k10, s10) = ranked_ssd_run(case, &base, Some(DType::F32), &store);
    assert!(s10.hits > 0 && s10.saves == 0 && k10 == Some(32) && wf2 == wf);
    let (_, k11, s11) = ranked_ssd_run(case, &base, Some(DType::Bf16), &store);
    assert!(s11.hits == 0 && s11.saves > 0 && k11.is_none());
    let _ = std::fs::remove_dir_all(&dir);
}
