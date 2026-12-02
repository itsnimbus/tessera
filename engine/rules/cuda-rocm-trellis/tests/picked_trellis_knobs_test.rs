//! Lowering and CUDA parity tests for picked trellis knobs.

use tessera_cuda_rocm_trellis as _;
use tessera_device_linear as _;
use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::Dim;
use tessera_graph::DimName::Rows;
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{BF16_FORM, named};
use tessera_lower::{Compute, Device, Knobs, Limits, Pins, Platform, Source, Weight, lower};
use tessera_mem::trellis;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::{linear, picked_trellis};
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

const EXPERTS: usize = 8;
const TOP_K: usize = 4;
const INP: usize = 640;
const OUT: usize = 256;

fn cuda_platform() -> Platform {
    let mut lim = Limits::assumed();
    lim.group_bytes = 48 * 1024;
    lim.dynamic_group_bytes = 99 * 1024;
    let mut plat = Platform::host(lim);
    plat.backend = "cuda".into();
    plat.arch = "sm_120".into();
    plat.name = "NVIDIA sm_120".into();
    plat.units = 48;
    plat.bandwidth = 273e9;
    plat.row.as_mut().unwrap().mxfp8_tile = Some([16, 8, 32]);
    plat
}

fn rand_tensor(shape: Vec<usize>, rng: &mut Noise) -> Tensor {
    let len: usize = shape.iter().product();
    let vals = (0..len).map(|_| rng.draw() * 0.5).collect();
    Tensor::f32(shape, vals)
}

fn pack_weights(fname: &str, widths: Option<&[u32]>, side: u32, rng: &mut Noise) -> Vec<u8> {
    if let Some(ws) = widths {
        let (mut buf, offsets) = trellis::alloc_mixed(INP, OUT, side, ws);
        for (&off, &k) in offsets.iter().zip(ws) {
            let end = off + INP * OUT * k as usize / 8;
            buf[off..end].fill_with(|| (rng.word() & 0xFF) as u8);
        }
        return buf;
    }
    let (k, _) = trellis::parse_form(fname).unwrap();
    let entries: Vec<u8> = (0..EXPERTS * OUT * INP * k as usize / 8)
        .map(|_| (rng.word() & 0xFF) as u8)
        .collect();
    trellis::packed(INP, OUT, side, &entries)
}

fn dev_with(platform: Platform, form_name: &str, bf16_out: bool, specs: &str) -> Device {
    let mut pins = Pins::default().pin("w", named(form_name).unwrap());
    if bf16_out {
        pins = pins.outputs(BF16_FORM);
    }
    let mut knobs = Knobs::default();
    for spec in specs.split(',').filter(|s| !s.is_empty()) {
        let full = format!("picked_trellis:{spec}");
        knobs.parse(&full).unwrap_or_else(|e| panic!("{full}: {e}"));
    }
    let mut dev = Device::default()
        .on(platform)
        .with_compute(Compute::Exact)
        .pinned(pins);
    dev.knobs = knobs;
    dev
}

fn preamble(step: &tessera_lower::Step) -> String {
    let Source::Fixed { text, .. } = step.kernel.source() else {
        panic!("expected fixed source");
    };
    let cuda = text.0.iter().find(|s| s.contains("TESSERA_CUDA")).unwrap();
    cuda.split("#line 1 ").next().unwrap_or("").to_string()
}

fn entry_of(step: &tessera_lower::Step) -> String {
    let Source::Fixed { entry, .. } = step.kernel.source() else {
        panic!("expected fixed source");
    };
    entry.to_string()
}

fn ptr_steps(
    plat: &Platform,
    g: &tessera_graph::Graph,
    form: &str,
    rows: u64,
    compute: Compute,
    specs: &str,
) -> Vec<tessera_lower::Step> {
    let dev = dev_with(plat.clone(), form, false, specs).with_compute(compute);
    let plan = lower(g, 0, &[(Rows, rows)], &dev).unwrap();
    plan.steps
        .into_iter()
        .filter(|s| s.rule == "picked_trellis")
        .collect()
}

#[test]
fn picked_knobs_lower() {
    let plat = cuda_platform();
    let g = picked_trellis([128, 8, 2304, 1152], true, true, 0);
    let g_gen = picked_trellis([128, 8, 2304, 1152], false, true, 0);

    // Default, split+clamp, generic split+clamp, and max_blocks cap.
    let ptr0 = ptr_steps(&plat, &g, "trellis_k3_pmcgx", 1, Compute::Exact, "");
    assert_eq!(
        (ptr0.len(), entry_of(&ptr0[0]).as_str()),
        (1, "ptr_k3_pmcgx_t")
    );
    assert!(!preamble(&ptr0[0]).contains("PTR_EVICT"));

    let sk_specs = "split_k=2,split_k_max_blocks=72,evict=0,min_blocks=8,reduce_min_blocks=4";
    let ptr_sk = ptr_steps(&plat, &g, "trellis_k3_pmcgx", 1, Compute::Exact, sk_specs);
    assert_eq!(
        (ptr_sk.len(), entry_of(&ptr_sk[0]).as_str()),
        (2, "ptr_k3_pmcgx_sk_t")
    );
    let pre0 = preamble(&ptr_sk[0]);
    assert!(pre0.contains("#define PTR_EVICT 0") && pre0.contains("#define PTR_K3_MIN_BLOCKS 4"));
    assert_eq!(entry_of(&ptr_sk[1]), "ptr_split_reduce");
    assert!(preamble(&ptr_sk[1]).contains("#define PTR_RED_MIN_BLOCKS 4"));

    let gen_specs = "split_k=2,gen_min_blocks=13";
    let gen_sk = ptr_steps(
        &plat,
        &g_gen,
        "trellis_k3_pmcgx",
        1,
        Compute::Exact,
        gen_specs,
    );
    assert_eq!(
        (gen_sk.len(), entry_of(&gen_sk[0]).as_str()),
        (2, "ptr_gen_sk")
    );
    assert!(preamble(&gen_sk[0]).contains("#define PTR_GEN_MIN_BLOCKS 4"));

    let cap_specs = "split_k=2,split_k_max_blocks=64,evict=0";
    let ptr_cap = ptr_steps(&plat, &g, "trellis_k3_pmcgx", 1, Compute::Exact, cap_specs);
    assert_eq!(
        (ptr_cap.len(), entry_of(&ptr_cap[0]).as_str()),
        (1, "ptr_k3_pmcgx_t")
    );
    assert!(preamble(&ptr_cap[0]).contains("#define PTR_EVICT 0"));

    // Grouped path applies 7-arch 0-spill pf_min_blocks caps.
    assert!(
        Knobs::default()
            .parse("picked_trellis:pf_min_blocks=5")
            .is_err()
    );
    for (graph, form, rows, entry, def) in [
        (
            &g,
            "trellis_k3_pmcgx",
            8,
            "ptr_pf1_t",
            "#define DTR_T1_BLK 4",
        ),
        (
            &g,
            "trellis_mix_pmcgx",
            64,
            "ptr_pf2_pmcgx_t",
            "#define DTR_T2_BLK 3",
        ),
        (
            &g,
            "trellis_k3_pmcgx",
            192,
            "ptr_pf4_t",
            "#define DTR_T4_BLK 2",
        ),
        (
            &g_gen,
            "trellis_k3_pmcgx",
            8,
            "ptr_pf1_gen",
            "#define DTR_GEN_BLK 2",
        ),
    ] {
        let steps = ptr_steps(
            &plat,
            graph,
            form,
            rows,
            Compute::Exact,
            "pf_min_blocks=4,split_k=2",
        );
        let pf = steps
            .iter()
            .find(|s| s.kernel.name() != "picked_trellis_group")
            .unwrap();
        assert_eq!(entry_of(pf), entry);
        assert!(preamble(pf).contains(def), "{entry}: missing {def}");
    }

    let dev_pre = dev_with(plat.clone(), "trellis_k3_pmcgx", false, "split_k=2");
    let plan_pre = lower(&g, 0, &[(Rows, 256)], &dev_pre).unwrap();
    assert!(
        plan_pre
            .steps
            .iter()
            .all(|s| s.rule != "reference" && !s.kernel.name().contains("fallback"))
    );

    // Half-width K2 and pmul1x-f16 forms skip split-K and keep ptr_k2_gen.
    for form in ["trellis_k2p5_pmcgx", "trellis_k3_pmul1x_f16"] {
        let ptr = ptr_steps(&plat, &g, form, 1, Compute::Bf16, "split_k=2");
        assert_eq!(
            (ptr.len(), entry_of(&ptr[0]).as_str()),
            (1, "ptr_k2_gen"),
            "{form}"
        );
    }
}

type Spec = (
    &'static str,
    Option<&'static [u32]>,
    [bool; 3],
    [u32; 3],
    &'static str,
    &'static str,
);

fn check_one<F>(plat: &Platform, eval: &F, spec: Spec, rng: &mut Noise)
where
    F: Fn(tessera_lower::Plan, &Weight, &[Tensor], &[Tensor]) -> Tensor,
{
    let (form, widths, [turned, repeat, bf16_out], [post, side, m_u32], want_entry, specs) = spec;
    let m = m_u32 as u64;
    let dims = [EXPERTS as u64, TOP_K as u64, INP as u64, OUT as u64];
    let graph = picked_trellis(dims, turned, repeat, post);
    let stored = named(form).unwrap();
    let packed_bytes = pack_weights(form, widths, side, rng);
    let w_f32 = Tensor::f32(vec![EXPERTS, OUT, INP], stored.unpack_all(&packed_bytes));
    let mut cpu_weights = vec![w_f32];
    let mut aux_weights = Vec::new();
    if turned {
        aux_weights.push(rand_tensor(vec![EXPERTS, INP], rng));
        aux_weights.push(rand_tensor(vec![EXPERTS, OUT], rng));
    }
    if post == 1 {
        aux_weights.push(rand_tensor(vec![OUT], rng));
    }
    cpu_weights.extend(aux_weights.iter().cloned());

    let ms = m as usize;
    let act_shape = if repeat {
        vec![ms, INP]
    } else {
        vec![ms, TOP_K, INP]
    };
    let expert_ids: Vec<u32> = (0..ms * TOP_K).map(|i| (i % EXPERTS) as u32).collect();
    let mut args = vec![
        rand_tensor(act_shape, rng),
        Tensor::u32(vec![ms, TOP_K], expert_ids),
    ];
    if post == 2 {
        args.push(rand_tensor(vec![ms, TOP_K, OUT], rng));
    }

    let expected = run(&graph, &cpu_weights, 0, &args).unwrap();
    let dev = dev_with(plat.clone(), form, bf16_out, specs);
    let plan = lower(&graph, 0, &[(Rows, m)], &dev).unwrap();
    let stages: Vec<_> = plan
        .steps
        .iter()
        .filter(|s| s.rule == "picked_trellis")
        .collect();
    assert_eq!(stages.len(), 2, "{form}: expected split+reduce");
    assert_eq!(entry_of(stages[0]), want_entry);
    assert_eq!(entry_of(stages[1]), "ptr_split_reduce");

    let actual = eval(
        plan,
        &Weight::Packed(stored, packed_bytes),
        &aux_weights,
        &args,
    );
    let exp_f = expected[0].floats().unwrap();
    let want_vec = if bf16_out {
        BF16_FORM.roundtrip(exp_f)
    } else {
        exp_f.to_vec()
    };
    let got_f = actual.floats().unwrap();
    let (cos, diff) = (cosine_f32(got_f, &want_vec), max_abs_diff(got_f, &want_vec));
    let max_tol = if bf16_out { 0.25 } else { 0.05 };
    assert!(
        cos >= 0.9999 && diff <= max_tol,
        "{form} turned={turned} post={post} m={m} bf16={bf16_out} specs={specs}: cos={cos} max_abs={diff}"
    );
}

#[test]
fn picked_splitk_parity() {
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let tiny = linear(&[Dim::bounded(Rows, 64)], 64, 64);
    let probe = lower(&tiny, 0, &[(Rows, 1)], &Device::guess(&settings)).unwrap();
    let plat = open(probe, &settings).unwrap().platform();
    let mut rng = Noise(0x5B17_91C3);
    const MIX_W: [u32; 8] = [2, 3, 4, 3, 2, 4, 3, 4];
    const CASES: &[Spec] = &[
        (
            "trellis_k3_pmcgx",
            None,
            [true, true, false],
            [0, 1, 1],
            "ptr_k3_pmcgx_sk_t",
            "split_k=2",
        ),
        (
            "trellis_k3_pmcgx",
            None,
            [true, false, false],
            [1, 2, 2],
            "ptr_k3_pmcgx_sk_t",
            "split_k=3",
        ),
        (
            "trellis_k3_pmcgx",
            None,
            [true, true, true],
            [0, 1, 1],
            "ptr_k3_pmcgx_sk_t",
            "split_k=5,evict=0,min_blocks=8,reduce_min_blocks=4",
        ),
        (
            "trellis_k4_pmcgx",
            None,
            [true, true, false],
            [2, 1, 1],
            "ptr_k4_pmcgx_sk_t",
            "split_k=4",
        ),
        (
            "trellis_mix_pmcgx",
            Some(&MIX_W),
            [true, true, true],
            [0, 1, 1],
            "ptr_pmcgx_sk_t",
            "split_k=3,evict=0",
        ),
        (
            "trellis_mix_pmcgx",
            Some(&MIX_W),
            [false, true, false],
            [0, 1, 2],
            "ptr_gen_sk",
            "split_k=2,gen_min_blocks=8",
        ),
        (
            "trellis_mix",
            Some(&MIX_W),
            [true, true, false],
            [0, 2, 1],
            "ptr_gen_sk",
            "split_k=3",
        ),
    ];
    let eval = |plan: tessera_lower::Plan, packed: &Weight, aux: &[Tensor], args: &[Tensor]| {
        let mut runner = open(plan, &settings).unwrap();
        runner.load_weight(0, packed).unwrap();
        for (idx, w) in aux.iter().enumerate() {
            runner.load((idx + 1) as u32, w.view()).unwrap();
        }
        let views: Vec<_> = args.iter().map(Tensor::view).collect();
        runner.run(&views).unwrap().remove(0)
    };
    for &spec in CASES {
        check_one(&plat, &eval, spec, &mut rng);
    }
}
