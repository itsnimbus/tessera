use super::Context;
use super::context::apple_specs;

const SRC: &str = "\
#include <metal_stdlib>
using namespace metal;
kernel void pc_k0(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i] = 0.0f; }
kernel void pc_k1(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i] = 1.0f; }
kernel void pc_k2(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i] = 2.0f; }
kernel void pc_k3(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i] = 3.0f; }
";

/// Pinned and registered host memory work via GPU addresses.
#[test]
fn pin_round_trip() {
    use crate::backend::Backend;
    use crate::device::{Device, DeviceBuffer};
    use crate::launch::{KernelArgs, Launch};
    use tessera_mem::Backing;

    assert!(Backend::Metal.pins());
    let Ok(ctx) = Context::new() else {
        eprintln!("skip: no Metal device");
        return;
    };
    let mut buf = DeviceBuffer::pinned(&ctx, 16).expect("pin");
    assert_ne!(buf.device_ptr(), 0);
    let mapped = buf.mapped_mut().expect("host view");
    for (i, chunk) in mapped.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        *chunk = (i as f32).to_le_bytes();
    }
    let mut host = [1.0f32, 2.0, 3.0, 4.0];
    let reg = ctx
        .register(host.as_mut_ptr().cast(), size_of_val(&host))
        .expect("register");
    let src = "\
#include <metal_stdlib>
using namespace metal;
kernel void inc(constant ulong& dst_addr [[buffer(0)]],
                device const float* add [[buffer(1)]],
                uint i [[thread_position_in_grid]]) {
    device float* dst = reinterpret_cast<device float*>(dst_addr);
    dst[i] += add[i];
}
";
    let kernel = ctx.compile_kernel(src, "inc").expect("compile");
    let mut args = KernelArgs::new();
    args.u64(buf.device_ptr()).device_ptr(reg);
    ctx.launch(&kernel, (1, 1, 1), (4, 1, 1), 0, &mut args)
        .expect("launch");
    let graph = ctx
        .capture(|| -> Result<(), crate::Error> {
            let mut g_args = KernelArgs::new();
            g_args.u64(buf.device_ptr()).device_ptr(reg);
            ctx.launch(&kernel, (1, 1, 1), (4, 1, 1), 0, &mut g_args)
        })
        .expect("capture");
    ctx.replay(&graph).expect("replay");
    ctx.finish().expect("finish");
    let mut bytes = [0u8; 16];
    buf.read_bytes(&mut bytes).expect("read");
    let out: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    assert_eq!(out, [2.0, 5.0, 8.0, 11.0]);
    ctx.unregister(host.as_mut_ptr().cast());
    assert_eq!(ctx.unified(), ctx.platform().integrated);
}

/// Concurrent compiles share one set of pipelines.
#[test]
fn compile_race_free() {
    let Ok(ctx) = Context::new() else {
        eprintln!("skip: no Metal device");
        return;
    };
    let a = ctx.compile_library(SRC).expect("first library compile");
    let b = ctx.compile_library(SRC).expect("cached library compile");
    assert!(std::ptr::eq(
        objc2::rc::Retained::as_ptr(&a),
        objc2::rc::Retained::as_ptr(&b)
    ));
    let entries = ["pc_k0", "pc_k1", "pc_k2", "pc_k3"];
    let handles: Vec<_> = (0..8)
        .map(|_| {
            std::thread::spawn(move || {
                let ctx = Context::new().expect("device");
                for _ in 0..4 {
                    for e in entries {
                        ctx.compile_kernel(SRC, e).expect("pipeline compile");
                    }
                }
            })
        })
        .collect();
    for h in handles {
        h.join().expect("worker panicked: a pipeline race?");
    }
}

#[test]
fn apple_specs_match_tiers() {
    assert_eq!(apple_specs("Apple M4 Pro"), (20, 273e9));
    assert_eq!(apple_specs("Apple M4 Max"), (40, 546e9));
    assert_eq!(apple_specs("Apple M4"), (10, 120e9));
    assert_eq!(apple_specs("Apple M3 Pro"), (14, 150e9));
    assert_eq!(apple_specs("Unknown GPU"), (0, 0.0));
}

const CHAIN_SRC: &str = "\
#include <metal_stdlib>
using namespace metal;
kernel void add_one(
    device float* x [[buffer(0)]],
    constant float& step [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
    if (i == 0u) x[0] += step;
}
";

fn capture_chain(ctx: &Context, ptr: u64, steps: usize) -> super::Graph {
    use crate::device::Device;
    use crate::launch::{KernelArgs, Launch};

    let kernel = ctx.compile_kernel(CHAIN_SRC, "add_one").expect("compile");
    let graph = ctx
        .capture(|| -> Result<(), crate::Error> {
            assert!(ctx.capturing());
            ctx.set_concurrent(true);
            for _ in 0..steps {
                let mut args = KernelArgs::new();
                args.device_ptr(ptr).bytes(&1.0f32.to_le_bytes());
                ctx.launch(&kernel, (1, 1, 1), (1, 1, 1), 0, &mut args)?;
                ctx.barrier()?;
            }
            ctx.set_concurrent(false);
            Ok(())
        })
        .expect("capture");
    assert!(!ctx.capturing());
    graph
}

/// Captured graphs replay across chunked buffers with barriers.
#[test]
fn graph_replay_chunked() {
    use crate::device::Device;

    let Ok(ctx) = Context::new() else {
        eprintln!("skip: no Metal device");
        return;
    };
    let ptr = ctx.alloc(16).expect("alloc");
    let steps = 700usize;
    let graph = capture_chain(&ctx, ptr, steps);

    for round in 1..=3 {
        let init = (round as f32) * 10.0;
        ctx.upload(ptr, &init.to_le_bytes()).expect("upload");
        ctx.replay(&graph).expect("replay");
        if round == 3 {
            drop(graph.clone());
        }
        ctx.finish().expect("finish");
        let mut raw = [0u8; 4];
        ctx.download(ptr, &mut raw).expect("download");
        let got = f32::from_le_bytes(raw);
        let want = init + steps as f32;
        assert_eq!(got, want, "round {round}: got {got}, want {want}");
    }
    // Worker teardown without explicit finish still commits the tail.
    ctx.upload(ptr, &0.0f32.to_le_bytes()).expect("reset");
    let (w_ctx, w_graph) = (ctx.clone(), graph.clone());
    std::thread::spawn(move || w_ctx.replay(&w_graph).expect("worker replay"))
        .join()
        .expect("worker join");
    let mut raw = [0u8; 4];
    ctx.download(ptr, &mut raw).expect("download after drop");
    assert_eq!(f32::from_le_bytes(raw), steps as f32);
    ctx.free(ptr);
}

/// Capture guards, mode flips, and mixed replay paths work.
#[test]
fn graph_capture_guards() {
    use crate::device::{Device, DeviceBuffer};
    use crate::launch::{KernelArgs, Launch};
    use tessera_mem::Backing;

    let Ok(ctx) = Context::new() else {
        eprintln!("skip: no Metal device");
        return;
    };
    let kernel = ctx.compile_kernel(CHAIN_SRC, "add_one").expect("compile");
    let ptr = ctx.alloc(16).expect("alloc");
    let mut pinned = DeviceBuffer::pinned(&ctx, 16).expect("pin");
    pinned.upload(0, &[7u8; 4]).expect("init pinned");
    let empty = ctx
        .capture(|| -> Result<(), crate::Error> { Ok(()) })
        .expect("empty");
    ctx.replay(&empty).expect("replay empty");
    ctx.finish().expect("finish empty");

    let g1 = ctx
        .capture(|| -> Result<(), crate::Error> {
            assert!(
                ctx.capture(|| -> Result<(), crate::Error> { Ok(()) })
                    .is_err()
            );
            assert!(ctx.replay(&empty).is_err());
            assert!(ctx.finish().is_err());
            assert!(ctx.upload(ptr, &[0u8; 4]).is_err());
            let mut raw = [0u8; 4];
            assert!(ctx.download(ptr, &mut raw).is_err());
            assert!(ctx.zero(ptr, 4).is_err());
            assert!(ctx.copy_d2d(ptr, ptr, 4).is_err());
            assert!(ctx.mapped(ptr, 4).is_none());
            assert!(pinned.mapped().is_none());
            assert!(pinned.mapped_mut().is_none());
            assert!(pinned.upload(0, &[9u8; 4]).is_err());
            assert!(pinned.download(0, &mut raw).is_err());

            ctx.set_concurrent(true);
            let mut a1 = KernelArgs::new();
            a1.device_ptr(ptr).bytes(&2.0f32.to_le_bytes());
            ctx.launch(&kernel, (1, 1, 1), (1, 1, 1), 0, &mut a1)?;
            // Mode flip preserves the fence between launches.
            ctx.set_concurrent(false);
            ctx.set_concurrent(true);
            let mut a2 = KernelArgs::new();
            a2.device_ptr(ptr).bytes(&3.0f32.to_le_bytes());
            ctx.launch(&kernel, (1, 1, 1), (1, 1, 1), 0, &mut a2)?;
            ctx.set_concurrent(false);
            Ok(())
        })
        .expect("capture g1");
    let mut check = [0u8; 4];
    pinned.download(0, &mut check).expect("read pinned");
    assert_eq!(check, [7u8; 4]);

    // Mixed direct launch and back-to-back graph replays.
    ctx.upload(ptr, &10.0f32.to_le_bytes()).expect("upload");
    let mut direct = KernelArgs::new();
    direct.device_ptr(ptr).bytes(&1.0f32.to_le_bytes());
    ctx.launch(&kernel, (1, 1, 1), (1, 1, 1), 0, &mut direct)
        .expect("direct 1");
    ctx.replay(&g1).expect("replay 1");
    ctx.replay(&g1).expect("replay 2");
    ctx.launch(&kernel, (1, 1, 1), (1, 1, 1), 0, &mut direct)
        .expect("direct 2");
    ctx.finish().expect("finish mixed");

    let mut raw = [0u8; 4];
    ctx.download(ptr, &mut raw).expect("download");
    assert_eq!(f32::from_le_bytes(raw), 22.0);
    ctx.free(ptr);
    drop(pinned);
    drop(ctx);

    // Dropped context IDs never match fresh contexts.
    for _ in 0..8 {
        let fresh = Context::new().expect("fresh context");
        assert!(fresh.replay(&g1).is_err());
    }
}

/// A stored kernel loads and runs without its source.
#[test]
fn disk_cache_round_trip() {
    use crate::cache::DiskCache;
    use crate::device::Device;
    use crate::launch::{KernelArgs, Launch};

    let Ok(ctx) = Context::new() else {
        eprintln!("skip: no Metal device");
        return;
    };
    let dir = tessera_testkit::scratch(&format!("metal-disk-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let disk = DiskCache::new(Some(dir.clone()), Vec::new());
    let src = CHAIN_SRC.replace("add_one", "disk_add_one");
    ctx.compile_cached(&disk, &src, "disk_add_one")
        .expect("compile");
    let mut stored = Vec::new();
    if let Ok(entries) = std::fs::read_dir(&dir) {
        for entry in entries {
            stored.push(entry.expect("entry").path());
        }
    }
    if stored.is_empty() && ctx.name().contains("Paravirtual") {
        let _ = std::fs::remove_dir_all(&dir);
        eprintln!("skip: paravirtual Metal device cannot load stored archives");
        return;
    }
    assert_eq!(stored.len(), 1);
    let device = objc2_metal::MTLCreateSystemDefaultDevice().expect("device");
    let library = super::pipeline_cache::load(&device, &stored[0]).expect("stored library");
    let kernel = ctx
        .pipeline(&library, "disk_add_one", "disk_add_one#stored")
        .expect("stored pipeline");
    let ptr = ctx.alloc(16).expect("alloc");
    let mut args = KernelArgs::new();
    args.device_ptr(ptr).bytes(&2.0f32.to_le_bytes());
    ctx.launch(&kernel, (1, 1, 1), (1, 1, 1), 0, &mut args)
        .expect("launch");
    ctx.finish().expect("finish");
    let mut raw = [0u8; 4];
    ctx.download(ptr, &mut raw).expect("download");
    assert_eq!(f32::from_le_bytes(raw), 2.0);
    ctx.free(ptr);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Tuned chunks honor barriers without exhausting the command queue.
#[test]
fn graph_replay_tuned_chunks() {
    use crate::device::Device;

    let Ok(ctx) = Context::new() else {
        eprintln!("skip: no Metal device");
        return;
    };
    let ptr = ctx.alloc(16).expect("alloc");
    for (steps, chunks) in [(700, (8, 32)), (700, (256, 2048)), (9000, (8, 32))] {
        let graph = capture_chain(&ctx, ptr, steps);
        ctx.upload(ptr, &0.0f32.to_le_bytes()).expect("upload");
        ctx.replay_chunks(&graph, chunks).expect("replay_chunks");
        ctx.finish().expect("finish");
        let mut raw = [0u8; 4];
        ctx.download(ptr, &mut raw).expect("download");
        assert_eq!(f32::from_le_bytes(raw), steps as f32);
    }
    ctx.free(ptr);
}
