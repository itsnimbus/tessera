use crate::cache::{CacheKey, DiskCache, portable_key};

#[test]
fn caches_compiled_images() {
    let dir = tessera_testkit::scratch(&format!("gpukit-cache-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let plain = DiskCache::new(Some(dir.clone()), Vec::new());
    let base = ["--gpu-architecture=compute_121", "--std=c++17"];
    let make = |compiler, unit| CacheKey {
        backend: "cuda",
        compiler,
        arch: "compute_121",
        unit,
        base: &base,
        source: "ka",
    };
    let key = make("13.1", "a.cu");
    let mut builds = 0usize;
    let build = |c: &DiskCache, k: CacheKey<'_>, out: &[u8], n: &mut usize| {
        c.load_or::<()>(k, "ptx", |_| {
            *n += 1;
            Ok(out.to_vec())
        })
        .unwrap()
    };
    assert_eq!(build(&plain, key, b"PTX_A", &mut builds), b"PTX_A");
    assert_eq!(build(&plain, key, b"PTX_STALE", &mut builds), b"PTX_A");
    assert_eq!(builds, 1);
    assert_ne!(plain.key(key), plain.key(make("13.2", "a.cu")));
    let other = make("13.1", "b.cu");
    assert_ne!(plain.key(key), plain.key(other));
    assert_eq!(build(&plain, other, b"PTX_B", &mut builds), b"PTX_B");
    assert_eq!(builds, 2);
    let tuned = DiskCache::new(Some(dir.clone()), vec!["--maxrregcount=128".into()]);
    assert_ne!(plain.key(key), tuned.key(key));
    assert_eq!(build(&tuned, key, b"PTX_TUNED", &mut builds), b"PTX_TUNED");
    assert_eq!(builds, 3);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn portable_pack_lookup() {
    let dir = tessera_testkit::scratch(&format!("gpukit-pack-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let base = ["--gpu-architecture=sm_121a", "--std=c++17"];
    let src = "extern \"C\" __global__ void k() {}";
    let key = portable_key("cuda", "sm_121a", &base, src);
    assert_eq!(key.len(), 32);
    assert_ne!(key, portable_key("cuda", "sm_89", &base, src));
    assert_ne!(key, portable_key("cuda", "sm_121a", &base, "other"));

    let pack = DiskCache::new(None, Vec::new()).with_pack(Some(dir.clone()));
    assert!(!pack.has_pack("cuda", "sm_121a", &base, src, "cubin"));

    std::fs::create_dir_all(&dir).unwrap();
    let flat = dir.join(format!("{key}.cubin"));
    std::fs::write(&flat, b"FLAT").unwrap();
    assert_eq!(
        pack.load_pack("cuda", "sm_121a", &base, src, "cubin")
            .as_deref(),
        Some(&b"FLAT"[..])
    );

    let nested_dir = dir.join("sm_121a");
    std::fs::create_dir_all(&nested_dir).unwrap();
    std::fs::write(nested_dir.join(format!("{key}.cubin")), b"NESTED").unwrap();
    assert_eq!(
        pack.load_pack("cuda", "sm_121a", &base, src, "cubin")
            .as_deref(),
        Some(&b"NESTED"[..])
    );

    let flagged = DiskCache::new(None, vec!["-use_fast_math".into()]).with_pack(Some(dir.clone()));
    assert!(!flagged.has_pack("cuda", "sm_121a", &base, src, "cubin"));
    assert!(!pack.has_pack(
        "cuda",
        "sm_121a",
        &base,
        "const char* f = __FILE__;",
        "cubin"
    ));

    let _ = std::fs::remove_dir_all(&dir);
}
