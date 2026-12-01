//! Each GPU toolkit compiles every kernel small models plan.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use tessera_gpukit::backend::Backend;
use tessera_gpukit::platform::{Asked, Platform, backend_of, rows};
use tessera_lower::form::{BF16_FORM, FP8_FORM, named};
use tessera_lower::{Device, Pins, lower};
use tessera_models::decoder::{Config, Moe, Swiglu, stepper};
use tessera_models::mla;
use tessera_rules as _;
use tessera_run::kernel_text;
use tessera_run_device::testing::host;
use tessera_testkit::{run, scratch, toolkit};
use tessera_trace::DimName::{Context, Rows, Seqs};
use tessera_trace::Norm;

/// Compiler target `target` of `backend` with `lanes`, as a platform.
fn platform(backend: Backend, target: &str, lanes: usize) -> Platform {
    Platform::new(Asked {
        backend: backend.name(),
        arch: target.into(),
        name: target.into(),
        driver: String::new(),
        limits: tessera_gpukit::Limits {
            lanes,
            ..tessera_gpukit::Limits::assumed()
        },
        units: 0,
        bandwidth: 0.0,
        integrated: true,
        memory: 0,
    })
}

/// Each table row's compiler targets on `backend`, as platforms.
fn platforms(backend: Backend) -> Vec<Platform> {
    let name = backend.name();
    let lanes = tessera_gpukit::Limits::assumed().lanes;
    let mut out = Vec::new();
    for row in rows().iter().filter(|r| backend_of(r) == name) {
        for target in &row.check {
            out.push(platform(backend, target, lanes));
        }
    }
    out
}

/// A 64-lane compiler target, where `backend` has one.
fn wide(backend: Backend) -> Option<Platform> {
    (backend.name() == "rocm").then(|| platform(backend, "gfx942", 64))
}

/// Each kernel text small models plan, and its targets.
fn planned(backend: Backend) -> BTreeMap<String, BTreeSet<String>> {
    let graphs = [
        stepper::<Norm, Swiglu>(&Config::qwen3_small()),
        stepper::<Norm, Moe>(&Config::qwen3_moe_small()),
        mla::stepper::<mla::RotatedMoe>(&mla::Config::glm53_small()),
    ];
    // MXFP8 weights and FP8 KV cover the e4m3 kernels.
    let mxfp8 = Pins::all(named("mxfp8").unwrap())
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
    let pins = [
        Pins::default(),
        Pins::all(BF16_FORM).activations(BF16_FORM),
        mxfp8,
        Pins::all(BF16_FORM).activations(BF16_FORM).kept(FP8_FORM),
    ];
    // bf16 and 8-bit forms need sm_80. Older arches use F32.
    let arch_pins = |arch: &str| {
        // 75 means sm_7.5: the number is major plus minor digits.
        let num = arch.trim_start_matches("sm_").parse::<u32>().unwrap_or(0);
        if num >= 80 {
            pins.to_vec()
        } else {
            vec![Pins::default()]
        }
    };
    let mut texts: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for platform in platforms(backend).into_iter().chain(wide(backend)) {
        let pins = arch_pins(&platform.arch);
        for (g, pins) in graphs.iter().flat_map(|g| pins.iter().map(move |p| (g, p))) {
            let device = Device::guess(&host())
                .on(platform.clone())
                .pinned(pins.clone());
            for rows in [1, 64] {
                let sizes = [(Seqs, 4), (Rows, rows), (Context, 64)];
                // Some tables cannot cover every form. Nothing to compile.
                let Ok(plan) = lower(g, 0, &sizes, &device) else {
                    println!("{} rows={rows}: does not lower, skipped", platform.arch);
                    continue;
                };
                for step in &plan.steps {
                    let text = kernel_text(step, backend);
                    texts.entry(text).or_default().insert(platform.arch.clone());
                }
            }
        }
    }
    for m in tessera_lower::module::MODULES.iter() {
        if m.backend().map(|b| b.name()) != Some(backend.name()) {
            continue;
        }
        // Each knob end must compile for each target.
        for (_, text) in m.ends() {
            let targets = texts.entry(text.into()).or_default();
            targets.extend(platforms(backend).into_iter().map(|p| p.arch));
        }
    }
    texts
}

/// Compiles planned texts in parallel, per target when `each`.
fn compile_all(
    backend: Backend,
    (ext, each): (&str, bool),
    command: impl Fn(&str, &str) -> Vec<String> + Sync,
) {
    let dir = scratch(&format!("compiles-{ext}"));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("hiprtc.h"), include_str!("hiprtc.h")).unwrap();
    let mut jobs = Vec::new();
    for (at, (text, targets)) in planned(backend).into_iter().enumerate() {
        let file = format!("k{at}.{ext}");
        std::fs::write(dir.join(&file), text).unwrap();
        for target in targets.into_iter().take(if each { usize::MAX } else { 1 }) {
            jobs.push((file.clone(), target));
        }
    }
    let width = std::thread::available_parallelism().map_or(4, |n| n.get());
    let failed = std::sync::Mutex::new(Vec::new());
    // Threads take the next job, so slow ones spread out.
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..width {
            let (dir, failed, command, jobs, next) = (&dir, &failed, &command, &jobs, &next);
            s.spawn(move || {
                while let Some((file, target)) =
                    jobs.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
                {
                    let args = command(file, target);
                    let rest: Vec<&str> = args[1..].iter().map(String::as_str).collect();
                    let (ok, log) = run(&args[0], &rest, dir);
                    if !ok {
                        failed
                            .lock()
                            .unwrap()
                            .push(format!("{file} {target}:\n{log}"));
                    }
                }
            });
        }
    });
    let failed = failed.into_inner().unwrap();
    println!("{ext}: {} compiles, {} failed", jobs.len(), failed.len());
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

/// Words as owned arguments.
fn words(text: &str) -> Vec<String> {
    text.split_whitespace().map(String::from).collect()
}

/// nvcc compiles each planned kernel as NVRTC would.
#[test]
fn cuda_kernels_compile() {
    if !toolkit("cuda") {
        return;
    }
    let (_, listed) = run("nvcc", &["--list-gpu-arch"], Path::new("."));
    let known = |version: &str| {
        listed
            .lines()
            .any(|l| l.trim() == format!("compute_{version}"))
    };
    for platform in platforms(Backend::Cuda) {
        if !known(platform.arch.trim_start_matches("sm_")) {
            println!("cuda {}: nvcc does not list it, skipped", platform.arch);
        }
    }
    compile_all(Backend::Cuda, ("cu", true), |file, target| {
        let version = target.trim_start_matches("sm_");
        if !known(version) {
            return words("true");
        }
        // Compile to CUBIN so ptxas validates target instructions.
        let major: u32 = version[..version.len() - 1].parse().unwrap();
        let suffix = if major >= 12 { "a" } else { "" };
        let mut args = words("nvcc --std=c++17 --diag-suppress=177 -cubin -o /dev/null");
        args.extend([
            format!("--gpu-architecture=sm_{version}{suffix}"),
            file.into(),
        ]);
        args
    });
}

/// clang compiles each planned kernel as hiprtc would.
#[test]
fn rocm_kernels_compile() {
    if !toolkit("rocm") {
        return;
    }
    compile_all(Backend::Rocm, ("hip", true), |file, target| {
        let mut args = words(
            "clang++ -x hip -std=c++17 --cuda-device-only -nogpulib -nogpuinc -D__HIPCC_RTC__ \
             -include __clang_hip_runtime_wrapper.h -include hiprtc.h -O3 -S -o /dev/null",
        );
        args.extend([format!("--offload-arch={target}"), file.into()]);
        args
    });
}

/// The Metal compiler builds each planned kernel.
#[test]
fn metal_kernels_compile() {
    if !toolkit("metal") {
        return;
    }
    compile_all(Backend::Metal, ("metal", false), |file, _| {
        let mut args = words("xcrun -sdk macosx metal -c -o /dev/null");
        args.push(file.into());
        args
    });
}

#[test]
fn kernel_files_agree() {
    let rules = Path::new(env!("CARGO_MANIFEST_DIR")).join("../rules");
    let none = Vec::<String>::new();
    assert_eq!(tessera_lower::module::faults(), none);
    assert_eq!(tessera_lower::knob_faults(), none);
    let split = ["cuda-kernels", "rocm-kernels", "metal-kernels"];
    assert_eq!(tessera_lower::module::orphans(&rules, &split), none);
    // Kernel texts go in backend crates. CUDA conv must move.
    let family = ["kernels", "linear", "attention"];
    let stray = tessera_lower::module::orphans(&rules, &family);
    assert_eq!(stray, ["attention/src/cuda_conv.cu"]);
}
