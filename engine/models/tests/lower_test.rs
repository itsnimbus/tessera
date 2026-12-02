//! Model graph trimming and rule-fusion lowering checks.

use tessera_graph::DimName::{Context, Rows, Seqs};
use tessera_graph::{DType, Op, Parts, shard_mode};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, INT4_FORM, named};
use tessera_lower::{Cluster, Device, Limits, Pins, Plan, Platform, Recipe, Settings, lower};
use tessera_models::decoder::{Config, Moe, Swiglu, stepper};
use tessera_models::qwen4_exp::{self, Ple, RotatedMoe};
use tessera_models::qwen35::Recurrent;
use tessera_models::{Stack, mla};
use tessera_rules as _;
use tessera_run_device::testing::{host, runs};
use tessera_testkit::{Noise, weights};
use tessera_trace::DimName::Picks;
use tessera_trace::Norm;

fn step_feeds(rows: &[(u32, u32, u32)]) -> Vec<Tensor> {
    let n = rows.len();
    vec![
        Tensor::u32(vec![n], rows.iter().map(|r| r.1).collect()),
        Tensor::u32(vec![n], rows.iter().map(|r| r.2).collect()),
        Tensor::u32(vec![n], rows.iter().map(|r| r.0).collect()),
    ]
}

fn count(plan: &Plan, name: &str) -> usize {
    plan.steps
        .iter()
        .filter(|s| s.kernel.name() == name)
        .count()
}

/// Bars every `add_rms_norm` kernel variant from `d`.
fn without_add_norm(d: Device) -> Device {
    [
        "block_add_norm_save",
        "block_add_rms_save",
        "block_add_norm",
        "block_add_rms",
        "block_add3_norm_save",
        "block_add3_rms_save",
        "block_add3_norm",
        "block_add3_rms",
        "lane_add_norm_save",
        "lane_add_rms_save",
        "lane_add_norm",
        "lane_add_rms",
        "lane_add3_norm_save",
        "lane_add3_rms_save",
        "lane_add3_norm",
        "lane_add3_rms",
    ]
    .into_iter()
    .fold(d, Device::without)
}

/// Checks fused vs unfused launch counts on MLA.
fn check_launch_drop(cfg: &mla::Config, rows: u64, device: &Device) {
    let g = mla::stepper::<mla::RotatedMoe>(cfg);
    let sizes = [(Seqs, cfg.stack.max_seqs), (Rows, rows), (Context, 64)];
    let fused = lower(&g, 0, &sizes, device).unwrap();
    let bare = device
        .clone()
        .without("mla_kv_scatter")
        .without("mla_kv_scatter_plain")
        .without("join_rope");
    let unfused = lower(&g, 0, &sizes, &bare).unwrap();
    let layers = cfg.stack.layers as usize;
    let indexing = (0..cfg.stack.layers).filter(|&l| cfg.indexes(l)).count();
    let idx_joins = indexing
        * if cfg.index.is_some_and(|i| 64 > i.keep) {
            2
        } else {
            1
        };
    assert_eq!(count(&fused, "mla_kv_scatter"), layers);
    assert_eq!(count(&fused, "join_rope"), layers + idx_joins);
    assert_eq!(count(&fused, "rope_adjacent"), 0);
    assert_eq!(count(&fused, "join"), 0);
    // Saves 5 KV launches plus 2 or 3 Q launches.
    let min_drop = layers * if rows == 1 { 7 } else { 8 };
    assert!(
        unfused.steps.len() >= fused.steps.len() + min_drop,
        "rows={rows}: fused={} unfused={} (want >= {min_drop} drop)",
        fused.steps.len(),
        unfused.steps.len(),
    );
}

/// Trimmed steps return the whole graph's rows at their picks.
#[test]
fn trim_keeps_picks() {
    let graphs = [
        stepper::<Norm, Swiglu>(&Config::qwen3_small()),
        stepper::<(), Moe>(&Config::granite_small()),
        mla::stepper::<mla::Moe>(&mla::Config::deepseek_small()),
        mla::stepper::<mla::RotatedMoe>(&mla::Config::glm53_small()),
    ];
    let launches = [
        (vec![(1, 5, 0), (1, 7, 1), (0, 9, 0)], vec![1, 2]),
        (vec![(0, 4, 1), (1, 3, 2)], vec![0, 1]),
    ];
    for g in graphs {
        let trimmed = tessera_graph::trim(&g, 0).unwrap();
        let picked =
            |n: &tessera_graph::Node| n.op == Op::Matmul && n.ty.shape.0[0] == Picks.into();
        assert!(trimmed.nodes.iter().any(picked));
        let weights = weights(&g, &mut Noise(3));
        let (mut whole, mut cut) = (Store::default(), Store::default());
        for (rows, picks) in &launches {
            let mut feeds = step_feeds(rows);
            let want = run_kept(&g, &weights, &mut whole, 0, &feeds).unwrap();
            feeds.push(Tensor::u32(vec![picks.len()], picks.clone()));
            let got = run_kept(&trimmed, &weights, &mut cut, 0, &feeds).unwrap();
            let (want, got) = (want[1].floats().unwrap(), got[1].floats().unwrap());
            let width = got.len() / picks.len();
            for (at, p) in picks.iter().enumerate() {
                let p = *p as usize;
                assert_eq!(got[at * width..][..width], want[p * width..][..width]);
            }
        }
    }
}

#[test]
fn rotated_trims() {
    let tiny = qwen4_exp::Config::tiny();
    let c = qwen4_exp::Config {
        stack: Stack::sized([256, 128, 2, 2, 64, 128], 2, 16),
        rotary: 16,
        hc_rank: 32,
        shared_ffn: 128,
        linear: Recurrent {
            key_dim: 32,
            value_dim: 32,
            ..tiny.linear
        },
        ple: tiny.ple.map(|p| Ple { dim: 128, ..p }),
        ..tiny
    };
    let g = qwen4_exp::stepper::<RotatedMoe>(&c);
    let trimmed = tessera_graph::trim(&g, 0).unwrap();
    assert!(!trimmed.nodes.is_empty());
}

/// GLM-5.3 lowers its indexer to one fused kernel without gather.
#[test]
fn mla_indexer_fused() {
    let mut cfg = mla::Config::glm53_small();
    cfg.stack.max_context = 512;
    let g = mla::stepper::<mla::RotatedMoe>(&cfg);
    let sizes = [(Seqs, 4), (Rows, 4), (Context, 512)];
    for settings in runs() {
        let device = Device::guess(&settings);
        let fused = lower(&g, 0, &sizes, &device).unwrap();
        let names: Vec<&str> = fused.steps.iter().map(|s| s.kernel.name()).collect();
        assert!(names.contains(&"indexer_warp"), "{names:?}");
        assert!(!names.contains(&"kept_gather"), "{names:?}");
        let bare = device.without("indexer_warp").without("indexer");
        let unfused = lower(&g, 0, &sizes, &bare).unwrap();
        assert!(fused.steps.len() < unfused.steps.len());
        assert!(
            fused.scratch() < unfused.scratch(),
            "fused={} unfused={}",
            fused.scratch(),
            unfused.scratch()
        );
    }
    let whole = mla::program::<mla::RotatedMoe>(&cfg);
    let device = Device::guess(&Settings::default());
    let plan = lower(&whole, 0, &[(Seqs, 1), (Context, 8)], &device).unwrap();
    let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
    assert!(names.contains(&"indexer_warp"), "{names:?}");
    let indexing = (0..cfg.stack.layers).filter(|&l| cfg.indexes(l)).count();
    let ropes: usize = g
        .nodes
        .iter()
        .map(|n| match &n.op {
            Op::Row(row) => row
                .0
                .iter()
                .filter(|s| matches!(s, tessera_graph::Stage::Rope { .. }))
                .count(),
            _ => 0,
        })
        .sum();
    assert_eq!(ropes, 2 * cfg.stack.layers as usize + 2 * indexing);
}

#[test]
fn mla_prep_launch_reduction() {
    let mut small = mla::Config::glm53_small();
    small.stack.max_context = 64;
    let fwd = mla::program::<mla::RotatedMoe>(&small);
    for settings in runs() {
        let device = Device::guess(&settings);
        for rows in [1u64, 8] {
            check_launch_drop(&small, rows, &device);
        }
        let plan = lower(&fwd, 0, &[(Seqs, 1), (Context, 8)], &device).unwrap();
        let indexing = (0..small.stack.layers)
            .filter(|&l| small.indexes(l))
            .count();
        assert_eq!(
            count(&plan, "join_rope"),
            small.stack.layers as usize + 2 * indexing
        );
    }
    let full = mla::Config::glm53(4, 512);
    let device = Device::guess(&host());
    for rows in [1u64, 8] {
        check_launch_drop(&full, rows, &device);
    }
}

#[test]
fn mla_stacked_permute() {
    let cfg = mla::Config::glm53(4, 512);
    let g = mla::stepper::<mla::RotatedMoe>(&cfg);
    let mut platform = Platform::assumed(Limits::assumed());
    platform.units = 48;
    platform.bandwidth = 273e9;
    platform.row.as_mut().unwrap().bf16_tile = Some([16, 8, 16]);
    let base = Device::default().pinned(Pins::all(BF16_FORM)).on(platform);
    let sizes = [(Seqs, 4), (Rows, 8), (Context, 64)];
    let dev = base
        .clone()
        .without("stacked_wide_bf16")
        .without("stacked_lanes_bf16")
        .without("batched");
    let plan = lower(&g, 0, &sizes, &dev).unwrap();
    let bare = lower(
        &g,
        0,
        &sizes,
        &base
            .without("fast_stacked_wide")
            .without("fast_stacked_lanes"),
    )
    .unwrap();
    let layers = cfg.stack.layers as usize;
    assert_eq!(count(&plan, "fast_stacked_wide"), layers);
    assert_eq!(count(&plan, "fast_stacked_lanes"), layers);
    // Eliminates MLA input and output permute launches.
    assert!(
        count(&bare, "strided") >= count(&plan, "strided") + layers * 3,
        "bare={} plan={}",
        count(&bare, "strided"),
        count(&plan, "strided"),
    );
}

/// Fused `add_rms_norm` reduces steps and traffic on GLM-5.3 and Qwen3.
#[test]
fn glm53_and_qwen3_fuse() {
    let gpu = Platform {
        backend: "cuda".into(),
        name: "Test GPU".into(),
        units: 128,
        bandwidth: 1e12,
        ..Platform::assumed(Limits::assumed())
    };
    // Full 78-layer GLM-5.3 single-rank with MXFP8 linear weights.
    let mxfp8 = named("mxfp8").unwrap();
    let mxfp8_pins = Pins::all(mxfp8)
        .pin("embed", BF16_FORM)
        .pin("head", BF16_FORM)
        .pin("*.norm", BF16_FORM)
        .pin("*.q_norm", BF16_FORM)
        .pin("*.kv_norm", BF16_FORM)
        .pin("*.k_norm", BF16_FORM)
        .pin("*.k_bias", BF16_FORM)
        .pin("*.mlp_norm.*", BF16_FORM)
        .pin("norm", BF16_FORM)
        .pin("*.router", BF16_FORM)
        .pin("*.router_bias", BF16_FORM)
        .pin("*.weights", BF16_FORM);
    let mxfp8_device = Device::default().on(gpu.clone()).pinned(mxfp8_pins);
    let glm = mla::stepper::<mla::RotatedMoe>(&mla::Config::glm53(1, 2048));
    let sizes = [(Seqs, 1), (Rows, 1), (Context, 2048)];
    let fused = lower(&glm, 0, &sizes, &mxfp8_device).unwrap();
    let unfused = lower(&glm, 0, &sizes, &without_add_norm(mxfp8_device.clone())).unwrap();
    let fused_norms = fused
        .steps
        .iter()
        .filter(|s| s.rule == "add_rms_norm")
        .count();
    let fused_add3 = fused
        .steps
        .iter()
        .filter(|s| s.kernel.name().contains("add3"))
        .count();
    let (fused_cost, unfused_cost) = (mxfp8_device.cost(&fused), mxfp8_device.cost(&unfused));
    assert_eq!(fused_norms, 156);
    assert_eq!(fused_add3, 75);
    assert_eq!(unfused.steps.len() - fused.steps.len(), 156);
    assert!(fused_cost.bytes < unfused_cost.bytes);
    // Six-layer GLM-5.3 on 2-rank TP bf16.
    let bf16_pins = Pins::all(BF16_FORM);
    let tp_device = Device::default()
        .on(gpu)
        .zoned(Cluster::two("gpu0", "gpu1"))
        .ranked(vec![0, 1])
        .pinned(bf16_pins.clone());
    let mut glm6_cfg = mla::Config::glm53(1, 512);
    glm6_cfg.stack.layers = 6;
    let glm6 = mla::stepper::<mla::RotatedMoe>(&glm6_cfg);
    let glm6_tp = shard_mode(&glm6, &Parts::even(2), &bf16_pins.shares(&glm6), false)
        .unwrap()
        .graph
        .wired(DType::F32);
    let tp_sizes = [(Seqs, 1), (Rows, 1), (Context, 512)];
    let tp_fused = lower(&glm6_tp, 0, &tp_sizes, &tp_device).unwrap();
    let tp_unfused = lower(&glm6_tp, 0, &tp_sizes, &without_add_norm(tp_device.clone())).unwrap();
    let tp_norms = tp_fused
        .steps
        .iter()
        .filter(|s| s.rule == "add_rms_norm")
        .count();
    assert_eq!(tp_norms, 12);
    assert_eq!(tp_unfused.steps.len() - tp_fused.steps.len(), 12);
    assert!(tp_device.cost(&tp_fused).bytes < tp_device.cost(&tp_unfused).bytes);
    // Qwen3-0.6B decoder on 2-rank TP bf16.
    let qwen = stepper::<Norm, Swiglu>(&Config::qwen3(1, 256));
    let qwen_tp = shard_mode(&qwen, &Parts::even(2), &bf16_pins.shares(&qwen), false)
        .unwrap()
        .graph
        .wired(DType::F32);
    let q_sizes = [(Seqs, 1), (Rows, 1), (Context, 256)];
    let q_fused = lower(&qwen_tp, 0, &q_sizes, &tp_device).unwrap();
    let q_unfused = lower(&qwen_tp, 0, &q_sizes, &without_add_norm(tp_device.clone())).unwrap();
    let q_norms = q_fused
        .steps
        .iter()
        .filter(|s| s.rule == "add_rms_norm")
        .count();
    assert_eq!(q_norms, 56);
    assert_eq!(q_unfused.steps.len() - q_fused.steps.len(), 56);
    assert!(tp_device.cost(&q_fused).bytes < tp_device.cost(&q_unfused).bytes);
}

/// Small GLM-5.3 parity with `add_rms_norm` required.
#[test]
fn glm53_small_parity() {
    let small = mla::stepper::<mla::RotatedMoe>(&mla::Config::glm53_small());
    let w = weights(&small, &mut Noise(19));
    let recipe = Recipe {
        favor: Some("add_rms_norm".into()),
        require_favored: true,
        ..Recipe::default()
    };
    let inputs = step_feeds(&[(0, 3, 0), (1, 7, 0)]);
    let mut store = Store::default();
    let ref_out = run_kept(&small, &w, &mut store, 0, &inputs).unwrap();
    let want = ref_out[0].indices().unwrap();
    let sizes = [(Seqs, 4), (Rows, 2), (Context, 16)];
    let feeds: Vec<_> = inputs.iter().map(Tensor::view).collect();
    for settings in runs() {
        let device = Device::guess(&settings).with(&recipe);
        let plan = lower(&small, 0, &sizes, &device).unwrap();
        let mut runner = tessera_run::open(plan, &settings).unwrap();
        for (at, weight) in w.iter().enumerate() {
            runner.load(at as u32, weight.view()).unwrap();
        }
        let got = runner.run(&feeds).unwrap();
        assert_eq!(got[0].indices().unwrap(), want);
    }
}

/// Kernel names of the steps that start in region `label`.
fn kernels_at<'a>(plan: &'a Plan, labels: &[String], label: &str) -> Vec<&'a str> {
    let mut out = Vec::new();
    for s in &plan.steps {
        if labels[s.covers[0].0 as usize] == label {
            out.push(s.kernel.name());
        }
    }
    out
}

/// A scoped bar changes one layer and leaves the rest.
#[test]
fn scoped_bar_stays() {
    let g = stepper::<Norm, Swiglu>(&Config::qwen3_small());
    let sizes = [(Seqs, 4), (Rows, 1), (Context, 64)];
    let labels = tessera_lower::labels(&g);
    let device = Device::guess(&Settings::default());
    let plan = lower(&g, 0, &sizes, &device).unwrap();
    let attend = kernels_at(&plan, &labels, "layer.0.attention");
    let kernel = *attend
        .iter()
        .find(|k| k.contains("attend"))
        .expect("an attention kernel");
    let text = format!(r#"{{"scoped": [{{"at": "layer.0.attention", "barred": ["{kernel}"]}}]}}"#);
    let recipe: Recipe = serde_json::from_str(&text).unwrap();
    let barred = lower(&g, 0, &sizes, &device.clone().with(&recipe)).unwrap();
    assert!(!kernels_at(&barred, &labels, "layer.0.attention").contains(&kernel));
    assert!(kernels_at(&barred, &labels, "layer.1.attention").contains(&kernel));
}

/// A picked kernel wins at its spot only.
#[test]
fn picks_stay() {
    let g = stepper::<Norm, Swiglu>(&Config::qwen3_small());
    let sizes = [(Seqs, 4), (Rows, 64), (Context, 64)];
    let labels = tessera_lower::labels(&g);
    let device = Device::guess(&Settings::default());
    let lowered = |text: &str| {
        let recipe: Recipe = serde_json::from_str(text).unwrap();
        lower(&g, 0, &sizes, &device.clone().with(&recipe)).unwrap()
    };
    let chosen = kernels_at(&lowered("{}"), &labels, "layer.0.mlp").join("\", \"");
    let other = lowered(&format!(r#"{{"barred": ["{chosen}"]}}"#));
    let pick = kernels_at(&other, &labels, "layer.0.mlp")[0].to_string();
    let plan = lowered(&format!(
        r#"{{"scoped": [{{"at": "layer.0.mlp", "pick": "{pick}"}}]}}"#
    ));
    assert!(kernels_at(&plan, &labels, "layer.0.mlp").contains(&pick.as_str()));
    assert!(!kernels_at(&plan, &labels, "layer.1.mlp").contains(&pick.as_str()));
}

/// Spot pins set KV forms for the named layer set.
#[test]
fn spot_pins_stay() {
    let mut c = Config::qwen3_small();
    c.stack.layers = 3;
    let g = stepper::<Norm, Swiglu>(&c);
    let sizes = [(Seqs, 4), (Rows, 1), (Context, 64)];
    let text = r#"{"pins": {"spots": [{"at": "layer.0,2.attention", "kept": "bf16"}]}}"#;
    let recipe: Recipe = serde_json::from_str(text).unwrap();
    let device = Device::guess(&Settings::default()).with(&recipe);
    let plan = lower(&g, 0, &sizes, &device).unwrap();
    let forms: Vec<&str> = plan.kept.iter().map(|(_, s)| s.form.name()).collect();
    assert_eq!(
        forms,
        ["bf16", "bf16", "f32", "f32", "bf16", "bf16"],
        "{forms:?}"
    );
    // Scoped --dtype preserves per-weight named pins and covers layer sub-blocks.
    let mut recipe = Recipe {
        pins: Pins::all(BF16_FORM).pin("*.norm*", tessera_lower::form::F32_FORM),
        ..Default::default()
    };
    recipe
        .dtype
        .push(tessera_lower::Dtype::parse("layer.0@norm=bf16").unwrap());
    recipe.settle();
    let l0 = recipe.pins.at("layer.0.attention");
    assert_eq!(
        l0.site_form(tessera_lower::Site::Norm).map(|f| f.name()),
        Some("bf16")
    );
    assert_eq!(
        l0.form(&[
            tessera_graph::PathSeg::Field("layer".into()),
            tessera_graph::PathSeg::Field("norm".into()),
        ])
        .name(),
        "f32"
    );
}

/// Spot wires pin the sums of the named layers only.
#[test]
fn spot_wires_stay() {
    let g = stepper::<Norm, Swiglu>(&Config::qwen3_small());
    let pins = Pins::all(BF16_FORM);
    let tp = shard_mode(&g, &Parts::even(2), &pins.shares(&g), false)
        .unwrap()
        .graph;
    let text = r#"{"spots": [["layer.0.*", "Bf16"]]}"#;
    let wires: tessera_lower::Wires = serde_json::from_str(text).unwrap();
    let pinned = wires.pin(tp);
    let labels = tessera_lower::labels(&pinned);
    let mut seen = Vec::new();
    for (at, n) in pinned.nodes.iter().enumerate() {
        if tessera_graph::sums_ranks(&n.op) {
            seen.push((
                labels[at].starts_with("layer.0."),
                n.numerics.and_then(|m| m.wire),
            ));
        }
    }
    assert!(seen.iter().any(|s| s.0), "{seen:?}");
    for (first, wire) in seen {
        assert_eq!(wire, first.then_some(DType::Bf16));
    }
}

/// Explain lists each costed way, the chosen one among them.
#[test]
fn variants_hold_chosen() {
    let g = stepper::<Norm, Swiglu>(&Config::qwen3_small());
    let sizes = [(Seqs, 4), (Rows, 64), (Context, 64)];
    let device = Device::guess(&Settings::default());
    let report = tessera_lower::explain(&g, 0, &sizes, &device).unwrap();
    assert!(!report.variants.is_empty());
    for v in &report.variants {
        assert!(v.ways.len() > 1, "{v:?}");
        assert!(v.ways.iter().any(|w| w.1 == v.chosen), "{v:?}");
    }
}

#[test]
fn bf16_edges_stay() {
    let mut cfg = mla::Config::glm53_small();
    cfg.stack.max_seqs = 1;
    cfg.stack.max_context = 256;
    cfg.stack.ffn = 256;
    cfg.index.as_mut().unwrap().keep = 128;
    let g_mla = mla::stepper::<mla::RotatedMoe>(&cfg);

    let mut q_cfg = Config::qwen3_small();
    q_cfg.stack.heads = 16;
    q_cfg.kv_heads = 4;
    q_cfg.stack.head_dim = 128;
    q_cfg.stack.hidden = 2048;
    q_cfg.stack.ffn = 2048;
    q_cfg.stack.layers = 1;
    let g_qwen = stepper::<Norm, Swiglu>(&q_cfg);

    let mut r_mla = Recipe {
        pins: Pins::all(BF16_FORM)
            .pin("*q_a", named("mxfp8").unwrap())
            .pin("*kv_a", named("mxfp8").unwrap())
            .pin("*dense*.down", named("mxfp8").unwrap())
            .pin("*q_b", named("int4_g32").unwrap())
            .pin("*.o", named("int4_g32").unwrap())
            .pin("*moe*.gate", named("trellis_k3_pmcgx").unwrap())
            .pin("*moe*.up", named("trellis_k2_mul1").unwrap())
            .pin("*moe*.down", named("trellis_k3_pmcgx").unwrap())
            .pin("*shared*", named("trellis_k4_rot").unwrap())
            .pin("*norm*", tessera_lower::form::F32_FORM)
            .kept(BF16_FORM),
        ..Default::default()
    };
    let mut r_qwen = Recipe {
        pins: Pins::all(BF16_FORM)
            .pin("*norm*", tessera_lower::form::F32_FORM)
            .kept(BF16_FORM),
        ..Default::default()
    };
    for s in [
        "@activation=bf16",
        "@residual=f32",
        "@router=f32",
        "@logits=f32",
        "@softmax=f32",
    ] {
        r_mla.dtype.push(tessera_lower::Dtype::parse(s).unwrap());
        r_qwen.dtype.push(tessera_lower::Dtype::parse(s).unwrap());
    }
    r_mla.settle();
    r_qwen.settle();

    let gpu = Platform {
        backend: "cuda".into(),
        name: "Test GPU".into(),
        units: 128,
        bandwidth: 1e12,
        ..Platform::assumed(Limits::assumed())
    };
    for (tag, g, recipe, rows, want_casts) in [
        ("glm53 m=1", &g_mla, &r_mla, 1u64, 2usize),
        ("glm53 m=64", &g_mla, &r_mla, 64u64, 2usize),
        ("qwen3 m=1", &g_qwen, &r_qwen, 1u64, 0usize),
        ("qwen3 m=64", &g_qwen, &r_qwen, 64u64, 0usize),
    ] {
        let dev = Device::stored(gpu.clone(), &Settings::default())
            .unwrap()
            .with(recipe);
        let plan = lower(g, 0, &[(Seqs, 1), (Rows, rows), (Context, 256)], &dev).unwrap();
        let casts: Vec<&str> = plan
            .steps
            .iter()
            .map(|s| s.kernel.name())
            .filter(|n| matches!(*n, "widen" | "narrow"))
            .collect();
        assert_eq!(casts.len(), want_casts, "{tag}: unexpected casts {casts:?}");
    }
}

#[test]
fn mxfp8_edges_stay() {
    assert!(tessera_lower::Dtype::parse("@norm=mxfp8").is_ok());
    assert!(tessera_lower::Dtype::parse("@kept=mxfp8").is_err());

    let mut q_cfg = Config::qwen3_small();
    q_cfg.stack.heads = 16;
    q_cfg.kv_heads = 4;
    q_cfg.stack.head_dim = 128;
    q_cfg.stack.hidden = 2048;
    q_cfg.stack.ffn = 2048;
    q_cfg.stack.layers = 1;
    let g_qwen = stepper::<Norm, Swiglu>(&q_cfg);

    let mxfp8 = named("mxfp8").unwrap();
    let mut recipe = Recipe {
        pins: Pins::all(mxfp8)
            .pin("embed", BF16_FORM)
            .pin("head", BF16_FORM)
            .pin("*norm*", tessera_lower::form::F32_FORM)
            .kept(BF16_FORM),
        ..Default::default()
    };
    for s in [
        "@activation=bf16",
        "@norm=mxfp8",
        "tail@norm=bf16",
        "@residual=f32",
        "@router=f32",
        "@logits=f32",
        "@softmax=f32",
    ] {
        recipe.dtype.push(tessera_lower::Dtype::parse(s).unwrap());
    }
    recipe.settle();

    let limits = Limits {
        group_bytes: 48 * 1024,
        dynamic_group_bytes: 99 * 1024,
        ..Limits::assumed()
    };
    let mut sm121 = Platform {
        backend: "cuda".into(),
        arch: "sm_121".into(),
        name: "NVIDIA GB10".into(),
        units: 48,
        bandwidth: 273e9,
        ..Platform::assumed(limits)
    };
    sm121.row.as_mut().unwrap().mxfp8_tile = Some([16, 8, 32]);
    let dev = Device::stored(sm121, &Settings::default())
        .unwrap()
        .with(&recipe);
    let plan = lower(&g_qwen, 0, &[(Seqs, 1), (Rows, 128), (Context, 256)], &dev).unwrap();
    let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
    assert!(
        names.contains(&"fast_norm_mxfp8"),
        "expected fast_norm_mxfp8 in {names:?}"
    );
    let preps = names.iter().filter(|&&n| n == "fast_mm_mxfp8_prep").count();
    assert!(
        preps <= 2,
        "expected <= 2 preps (o + down), got {preps}: {names:?}"
    );
}

#[test]
fn mla_int4_runs() {
    let mut cfg = mla::Config::glm53_small();
    cfg.stack = Stack::sized([256, 256, 2, 16, 32, 64], 2, 16);
    cfg.q_latent = 64;
    cfg.latent = 512;
    cfg.nope = 32;
    cfg.rope = 64;
    cfg.dense_ffn = 128;
    cfg.dense_layers = 2;
    cfg.index = Some(mla::Index {
        heads: 4,
        dim: 128,
        keep: 8,
        every: 1,
        rope_interleave: true,
    });
    let g = mla::stepper::<mla::Moe>(&cfg);
    let pins = Pins::default().activations(BF16_FORM).kept(INT4_FORM);
    let sizes = [(Seqs, 2), (Rows, 2), (Context, 16)];

    // Non-MLA models reject INT4 KV cleanly.
    let g_gqa = stepper::<Norm, Swiglu>(&Config::qwen3_small());
    let gqa_dev = Device::default().pinned(pins.clone());
    assert!(lower(&g_gqa, 0, &[(Seqs, 2), (Rows, 2), (Context, 16)], &gqa_dev).is_err());

    // CUDA GB10 lowers INT4 MLA and keeps indexers FP8.
    let mut sm121 = Platform {
        backend: "cuda".into(),
        arch: "sm_121".into(),
        name: "NVIDIA GB10".into(),
        units: 48,
        bandwidth: 273e9,
        ..Platform::assumed(Limits {
            group_bytes: 48 * 1024,
            dynamic_group_bytes: 99 * 1024,
            ..Limits::assumed()
        })
    };
    sm121.row.as_mut().unwrap().bf16_tile = Some([16, 8, 16]);
    let cuda_dev = Device::stored(sm121, &Settings::default())
        .unwrap()
        .pinned(pins.clone());
    let cuda_plan = lower(&g, 0, &sizes, &cuda_dev).unwrap();
    let kv_kept: Vec<_> = cuda_plan
        .kept
        .iter()
        .filter(|(_, s)| s.form.name() == "int4")
        .collect();
    let idx_kept: Vec<_> = cuda_plan
        .kept
        .iter()
        .filter(|(_, s)| s.form.name() == "fp8")
        .collect();
    assert_eq!(kv_kept.len(), 2);
    assert_eq!(idx_kept.len(), 2);
    assert!(kv_kept.iter().all(|(_, s)| s.bytes() == 2 * 16 * 416));
    assert_eq!(count(&cuda_plan, "mla_kv_scatter"), 2);
    assert_eq!(count(&cuda_plan, "fast_mla_attend"), 2);
    let mla_entries: Vec<_> = cuda_plan
        .steps
        .iter()
        .filter(|s| s.kernel.name() == "fast_mla_attend")
        .map(|s| match s.kernel.source() {
            tessera_lower::Source::Fixed { entry, .. } => entry,
            _ => "",
        })
        .collect();
    assert_eq!(
        mla_entries,
        ["tessera_mla_attend_512_int4", "tessera_mla_attend_512_int4"]
    );

    // Run on CPU (32 and 64 lanes) and Metal.
    let w = weights(&g, &mut Noise(19));
    let launches = [vec![(0, 1, 0), (1, 2, 0)], vec![(0, 3, 1), (1, 4, 1)]];
    let mut cpu_logits: Vec<Vec<f32>> = Vec::new();
    let wide = Settings {
        host_lanes: 64,
        ..host()
    };
    for settings in runs().into_iter().chain([wide]) {
        let mut store = Store::default();
        let dev = Device::guess(&settings).pinned(pins.clone());
        let plan = lower(&g, 0, &sizes, &dev).unwrap();
        assert_eq!(count(&plan, "mla_kv_scatter"), 2);
        if settings.gpu().is_some() {
            assert_eq!(count(&plan, "mla_metal"), 2);
        }
        let mut runner = tessera_run::open(plan, &settings).unwrap();
        for (i, t) in w.iter().enumerate() {
            runner.load(i as u32, t.view()).unwrap();
        }
        for (si, step) in launches.iter().enumerate() {
            let feeds = step_feeds(step);
            let want = run_kept(&g, &w, &mut store, 0, &feeds).unwrap();
            let views: Vec<_> = feeds.iter().map(Tensor::view).collect();
            let got = runner.run(&views).unwrap();
            let (g_l, w_l) = (got[1].floats().unwrap(), want[1].floats().unwrap());
            let (mut dot, mut ng, mut nw) = (0.0f64, 0.0f64, 0.0f64);
            for (&a, &b) in g_l.iter().zip(w_l) {
                dot += f64::from(a) * f64::from(b);
                ng += f64::from(a) * f64::from(a);
                nw += f64::from(b) * f64::from(b);
            }
            let cos = dot / (ng.sqrt() * nw.sqrt());
            assert!(cos > 0.96, "{:?} step {si}: cosine={cos}", settings.backend);
            if settings.gpu().is_none() && settings.host_lanes != 64 {
                cpu_logits.push(g_l.to_vec());
            } else if let Some(ref_l) = cpu_logits.get(si) {
                let peak = ref_l.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
                let gpu_diff = tessera_testkit::max_abs_diff(g_l, ref_l);
                assert!(
                    gpu_diff / peak.max(1.0) < 0.05,
                    "{} vs CPU step {si}: diff={gpu_diff} peak={peak}",
                    runner.device()
                );
            }
        }
    }
}
