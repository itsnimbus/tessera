//! Unit tests for preserving BF16 KV on drafter recipes.

use tessera_engine::form::{BF16_FORM, F32_FORM, FP8_FORM};
use tessera_engine::{Compute, DimName, Dtype, Pins, Recipe, Settings, Site, keep_bf16_kept};
use tessera_engine_hooks::{resolve_activations, resolve_engine};
use tessera_lower::{Device, Platform};
use tessera_models::decoder::{Config, stepper};
use tessera_models::shared::Swiglu;
use tessera_rules as _;
use tessera_run::testing::host;
use tessera_trace::Norm;

#[test]
fn keep_bf16_kept_guards() {
    let mut recipe = Recipe {
        pins: Pins::default().kept(BF16_FORM),
        dtype: vec![
            Dtype::parse("@kept=fp8").unwrap(),
            Dtype::parse("*@kept=int4").unwrap(),
        ],
        ..Recipe::default()
    };
    recipe.settle();
    assert_eq!(recipe.pins.kept.name(), FP8_FORM.name());
    keep_bf16_kept(&mut recipe);
    assert_eq!(recipe.pins.kept.name(), BF16_FORM.name());
    assert!(
        recipe
            .pins
            .spots
            .iter()
            .all(|s| s.kept.is_none_or(|f| f.name() == BF16_FORM.name()))
    );

    let mut f32_recipe = Recipe {
        pins: Pins::default().kept(BF16_FORM),
        dtype: vec![Dtype::parse("@kept=f32").unwrap()],
        ..Recipe::default()
    };
    f32_recipe.settle();
    keep_bf16_kept(&mut f32_recipe);
    assert_eq!(f32_recipe.pins.kept.name(), F32_FORM.name());
}

fn preset_dev(backend: &str, arch: &str) -> Device {
    let plat = Platform::preset(backend, arch).unwrap();
    Device::stored(plat, &Settings::default()).unwrap()
}

fn native_bf16_pins() -> Pins {
    Pins::all(BF16_FORM)
        .pin("*norm*", F32_FORM)
        .native_activations()
        .native_kept()
}

#[test]
fn native_activations_cost() {
    let mut cfg = Config::qwen3_small();
    cfg.stack =
        tessera_models::shared::Stack::sized([cfg.stack.vocab, 2048, 1, 16, 128, 2048], 1, 4096);
    cfg.kv_heads = 4;
    let g = stepper::<Norm, Swiglu>(&cfg);
    let paged = Recipe {
        pins: native_bf16_pins(),
        kept: tessera_engine::Engine::paged_layout(),
        ..Default::default()
    };
    let decode = [
        (DimName::Seqs, 1),
        (DimName::Rows, 1),
        (DimName::Context, 2048),
    ];

    for (backend, arch, want_act, want_kv) in [
        ("cuda", "sm_121", "bf16", "bf16"),
        ("cuda", "sm_86", "f32", "bf16"),
        ("cuda", "sm_75", "f32", "f32"),
        ("rocm", "gfx1151", "f32", "bf16"),
        ("intel", "0xe223", "f32", "bf16"),
        ("metal", "applegpu_g15s", "f32", "bf16"),
    ] {
        let dev = preset_dev(backend, arch).with(&paged);
        let resolved = resolve_engine(&dev, &g, 0, &decode).unwrap();
        assert_eq!(
            (resolved.pins.activations.name(), resolved.pins.kept.name()),
            (want_act, want_kv),
            "{backend} {arch}"
        );
        assert!(!resolved.pins.needs_resolve());
        if want_act == "bf16" {
            assert_eq!(resolved.compute, Compute::Bf16);
            for site in [Site::Residual, Site::Router, Site::Logits, Site::Softmax] {
                assert_eq!(resolved.pins.site_form(site).map(|f| f.name()), Some("f32"));
            }
        }
    }

    let cpu = Device::guess(&host()).with(&paged);
    let cpu_res = resolve_activations(&cpu, &g, 0, &decode).unwrap();
    assert_eq!(
        (cpu_res.pins.activations.name(), cpu_res.pins.kept.name()),
        ("f32", "f32")
    );
    let mut old_metal = Platform::preset("metal", "applegpu_g15s").unwrap();
    old_metal.limits.msl_bfloat = false;
    let old_dev = Device::stored(old_metal, &Settings::default())
        .unwrap()
        .with(&paged);
    assert_eq!(
        resolve_engine(&old_dev, &g, 0, &decode)
            .unwrap()
            .pins
            .kept
            .name(),
        "f32"
    );

    let mut exact = Recipe {
        dtype: vec![Dtype::parse(":operand=f32").unwrap()],
        ..paged.clone()
    };
    exact.settle();
    let gb10 = preset_dev("cuda", "sm_121").with(&exact);
    assert_eq!(
        resolve_engine(&gb10, &g, 0, &decode).unwrap().compute,
        Compute::Exact
    );

    // Sparse MoE with :operand=bf16 resolves bf16 via scaled prefill.
    let mut mla_cfg = tessera_models::mla::Config::deepseek_v3(1, 4096);
    mla_cfg.stack.layers = 2;
    mla_cfg.dense_layers = 1;
    let mla_g = tessera_models::mla::stepper::<tessera_models::mla::Moe>(&mla_cfg);
    let mut op_bf16 = Recipe {
        dtype: vec![Dtype::parse(":operand=bf16").unwrap()],
        ..paged
    };
    op_bf16.settle();
    let moe_dev = preset_dev("cuda", "sm_121").with(&op_bf16);
    let moe_res = resolve_engine(&moe_dev, &mla_g, 0, &decode).unwrap();
    assert_eq!(
        (
            moe_res.pins.activations.name(),
            moe_res.pins.kept.name(),
            moe_res.compute
        ),
        ("bf16", "bf16", Compute::Bf16)
    );
}
