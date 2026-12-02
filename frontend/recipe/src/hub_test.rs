use crate::hub::{
    Files, exlr8_files, has_weights, header_only, manifest_widths, part_of, safe_path, small_spans,
    wanted,
};
use crate::manifest::{
    Pick, fetch_header, pick_manifest, read_header, read_range, remote_header, safe_manifest,
};
use std::io::Read;
use std::thread::JoinHandle;

fn owned(list: &[&str]) -> Vec<String> {
    list.iter().map(|n| n.to_string()).collect()
}

#[test]
fn diffusers_folders() {
    let keep = [
        "model_index.json",
        "text_encoder/model-00001-of-00002.safetensors",
        "tokenizer/merges.txt",
        "transformer/config.json",
        "vae/diffusion_pytorch_model.safetensors",
    ];
    let mut names = owned(&keep);
    let drop = [
        "flux-2-klein-4b.safetensors",
        "vae/x.bin",
        "assets/a.png",
        "extra/a.json",
    ];
    names.extend(owned(&drop));
    let folders = owned(&["text_encoder", "tokenizer", "transformer", "vae"]);
    assert_eq!(wanted(&names, Some(&folders)), keep);
}

#[test]
fn plain_repo() {
    let names = owned(&[
        "config.json",
        "model.safetensors",
        "x.bin",
        "onnx/config.json",
    ]);
    assert_eq!(wanted(&names, None), ["config.json", "model.safetensors"]);
    let pt_only = owned(&["config.json", "model.pt", "README.md"]);
    assert_eq!(wanted(&pt_only, None), ["config.json", "model.pt"]);
    assert!(has_weights(&["config.json", "model.pt"]));
    assert!(!has_weights(&["config.json", "README.md"]));
    assert!(safe_path("vae/config.json"));
    for bad in ["../x.json", "a/../b.json", "/etc/x.json", "a\\b.json"] {
        assert!(!safe_path(bad), "{bad}");
    }
}

#[test]
fn exlr8_one_width() {
    let names = owned(&[
        "config.json",
        "dense/exlr8-dense-000.safetensors",
        "dense/exlr8-extra-audio.safetensors",
        "dense/exlr8-extra-vision.safetensors",
        "dense/exlr8-vocab.safetensors",
        "manifests/exlr8-manifest-bit309.json",
        "engram/exlr8-engram-L001.bin",
        "engram/exlr8-engram-L001.json",
        "ple/exlr8-ple-L001.bin",
        "ple/exlr8-ple-L001.json",
        "ple/exlr8-ple-L001.sha256",
        "drafter/dflash.q4_0.pack",
        "drafter/config.json",
        "drafter/dflash2-melded.safetensors",
        "drafter/notes.md",
        "experts/exlr8-layer-001.index.safetensors",
        "experts/exlr8-layer-001.k2.safetensors",
        "experts/exlr8-layer-001.k3.safetensors",
        "experts/exlr8-layer-001.k4.safetensors",
        "hashes/exlr8-layer-001.k3.sha256",
        "index-slices/tp4/k3/rank0.safetensors",
    ]);
    let at = |k| exlr8_files(&names, k, None, None).join(" ");
    let head = "config.json dense/exlr8-dense-000.safetensors dense/exlr8-vocab.safetensors \
                manifests/exlr8-manifest-bit309.json engram/exlr8-engram-L001.bin \
                engram/exlr8-engram-L001.json ple/exlr8-ple-L001.bin ple/exlr8-ple-L001.json \
                drafter/dflash.q4_0.pack drafter/config.json drafter/dflash2-melded.safetensors";
    let experts = "experts/exlr8-layer-001";
    assert_eq!(
        at(4),
        format!("{head} {experts}.index.safetensors {experts}.k4.safetensors")
    );
    assert_eq!(
        at(2),
        format!(
            "{head} {experts}.index.safetensors {experts}.k2.safetensors {experts}.k3.safetensors"
        )
    );
}

#[test]
fn exlr8_manifest_widths() {
    let manifest = r#"{
        "layers": {
            "3": { "gate": [2, 2], "up": 2, "down": 2, "shared": { "gate": 4, "up": 4, "down": 4 } },
            "23": { "gate": 3, "up": 3, "down": 3, "shared": { "gate": 4, "up": 4, "down": 4 } },
            "78": { "gate": 3, "up": 3, "down": 3 }
        }
    }"#;
    let widths = manifest_widths(manifest).unwrap();
    let names = owned(&[
        "config.json",
        "dense/exlr8-vocab.safetensors",
        "manifests/exlr8-manifest-mixed.json",
        "experts/exlr8-layer-003.index.safetensors",
        "experts/exlr8-layer-003.k2.safetensors",
        "experts/exlr8-layer-003.k3.safetensors",
        "experts/exlr8-layer-003.k4.safetensors",
        "experts/exlr8-layer-023.index.safetensors",
        "experts/exlr8-layer-023.k2.safetensors",
        "experts/exlr8-layer-023.k3.safetensors",
        "experts/exlr8-layer-023.k4.safetensors",
        "experts/exlr8-layer-078.index.safetensors",
        "experts/exlr8-layer-078.k3.safetensors",
    ]);
    let got = exlr8_files(&names, 3, Some("mixed"), Some(&widths));
    let want = [
        "config.json",
        "dense/exlr8-vocab.safetensors",
        "manifests/exlr8-manifest-mixed.json",
        "experts/exlr8-layer-003.index.safetensors",
        "experts/exlr8-layer-003.k2.safetensors",
        "experts/exlr8-layer-003.k4.safetensors",
        "experts/exlr8-layer-023.index.safetensors",
        "experts/exlr8-layer-023.k3.safetensors",
        "experts/exlr8-layer-023.k4.safetensors",
        "experts/exlr8-layer-078.index.safetensors",
        "experts/exlr8-layer-078.k3.safetensors",
    ];
    assert_eq!(got, want);
    assert!(
        manifest_widths(r#"{"dense": {"0": {"q": 4}}}"#)
            .unwrap()
            .is_empty()
    );
    let large = manifest_widths(
        r#"{"layers": {"0": {"gate": 2, "shared": null}, "1": {"up": [64, 128], "shared": {}}}}"#,
    )
    .unwrap();
    assert_eq!(large[&0].iter().copied().collect::<Vec<_>>(), [2, 3]);
    assert_eq!(large[&1].iter().copied().collect::<Vec<_>>(), [64, 128]);
}

#[test]
fn small_spans_joins_gaps() {
    let header = br#"{
        "__metadata__": {"format": "pt"},
        "a": {"dtype": "BF16", "shape": [4], "data_offsets": [0, 8]},
        "b": {"dtype": "BF16", "shape": [4], "data_offsets": [1000, 2000]},
        "big": {"dtype": "BF16", "shape": [100000], "data_offsets": [2000, 200000]},
        "c": {"dtype": "BF16", "shape": [4], "data_offsets": [200000, 200016]},
        "empty": {"dtype": "BF16", "shape": [0], "data_offsets": [300000, 300000]},
        "bad": {"dtype": "BF16", "data_offsets": ["x", 1]}
    }"#;
    assert_eq!(small_spans(header), [(0, 2000), (200000, 200016)]);
    assert!(small_spans(b"not json").is_empty());
    let edge = format!(
        r#"{{"a":{{"data_offsets":[{},{}]}},"b":{{"data_offsets":[{},{}]}}}}"#,
        u64::MAX - 32,
        u64::MAX - 16,
        u64::MAX - 8,
        u64::MAX,
    );
    assert_eq!(small_spans(edge.as_bytes()), [(u64::MAX - 32, u64::MAX)]);
}

fn check_safe_manifest() {
    let names = owned(&[
        "config.json",
        "dense/exlr8-vocab.safetensors",
        "manifests/exlr8-manifest-bit225.json",
        "manifests/exlr8-manifest-qh225.safetensors",
        "manifests/exlr8-manifest-qh325.safetensors",
        "manifests/exlr8-manifest-dup.json",
        "manifests/exlr8-manifest-dup.safetensors",
        "experts/exlr8-layer-003.index.safetensors",
        "experts/exlr8-layer-003.k2.safetensors",
        "experts/exlr8-layer-003.k4.safetensors",
    ]);
    assert_eq!(
        pick_manifest("r", "bit225", &names).unwrap(),
        Pick::Json("manifests/exlr8-manifest-bit225.json".into())
    );
    assert_eq!(
        pick_manifest("r", "qh225", &names).unwrap(),
        Pick::Safe("manifests/exlr8-manifest-qh225.safetensors".into())
    );
    assert!(pick_manifest("r", "dup", &names).is_err());
    assert!(pick_manifest("r", "missing", &names).is_err());

    let inner = r#"{"dense":{"0":{"q":3}},"layers":{"3":{"gate":[2,2],"shared":{"gate":4}}}}"#;
    let hdr = serde_json::json!({
        "__metadata__": {"format": "exlr8-v4-manifest", "manifest": inner}
    })
    .to_string();
    let got_json = safe_manifest(hdr.as_bytes()).unwrap();
    let widths = manifest_widths(&got_json).unwrap();
    assert_eq!(widths[&3].iter().copied().collect::<Vec<_>>(), [2, 4]);
    let dense = crate::dense::manifest_dense(&got_json);
    assert_eq!(dense["0"]["q"], 3);
    for bad in [
        r#"{}"#,
        r#"{"__metadata__":{"format":"exlr8-v4","manifest":"{}"}}"#,
        r#"{"__metadata__":{"format":"exlr8-v4-manifest"}}"#,
        r#"{"__metadata__":{"format":"exlr8-v4-manifest","manifest":""}}"#,
    ] {
        assert!(safe_manifest(bad.as_bytes()).is_err(), "{bad}");
    }

    let dir = tessera_testkit::scratch(&format!("{}-recipe-mh", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("ok.safetensors");
    let mut raw = (hdr.len() as u64).to_le_bytes().to_vec();
    raw.extend_from_slice(hdr.as_bytes());
    std::fs::write(&path, &raw).unwrap();
    assert_eq!(read_header(&path).unwrap(), hdr.as_bytes());
    let short = dir.join("short.safetensors");
    std::fs::write(&short, 999u64.to_le_bytes()).unwrap();
    assert!(read_header(&short).is_err());
    let huge = dir.join("huge.safetensors");
    let mut f = std::fs::File::create(&huge).unwrap();
    std::io::Write::write_all(&mut f, &((128u64 << 20) + 1).to_le_bytes()).unwrap();
    f.set_len(200 << 20).unwrap();
    let err = read_header(&huge).unwrap_err();
    assert!(err.to_string().contains("header too large"), "{err}");
    std::fs::remove_dir_all(dir).unwrap();

    let qh_files = exlr8_files(&names, 3, Some("qh225"), Some(&widths));
    assert!(qh_files.contains(&"manifests/exlr8-manifest-qh225.safetensors"));
    assert!(!qh_files.contains(&"manifests/exlr8-manifest-qh325.safetensors"));
    let json_files = exlr8_files(&names, 3, Some("bit225"), Some(&widths));
    assert!(
        !json_files
            .iter()
            .any(|n| n.ends_with(".safetensors") && n.starts_with("manifests/"))
    );
    let all_files = exlr8_files(&names, 3, None, None);
    assert!(all_files.contains(&"manifests/exlr8-manifest-qh225.safetensors"));
}

#[test]
fn exlr8_safe_manifest() {
    check_safe_manifest();
    check_sparse_ranges();
}

#[derive(Clone, Copy)]
enum RangeFault {
    None,
    HeadOnly,
    Short(u64, usize),
    WrongRange(u64),
    MissingRange(u64),
    OverLength(u64, usize),
    OverStream(u64, usize),
}

/// Serves one synthetic safetensors file with optional 206 fault injection.
fn serve_range(data: Vec<u8>, size: u64, fault: RangeFault) -> (String, JoinHandle<()>) {
    let (base, server) = tessera_testkit::http_serve(move |_, range| {
        let (a, b) = range.unwrap().split_once('-').unwrap();
        let start: u64 = a.parse().unwrap();
        let end: u64 = b.parse().unwrap();
        if matches!(fault, RangeFault::HeadOnly) && start > 0 {
            return tessera_testkit::HttpReply {
                status: "500 Internal Server Error",
                headers: Vec::new(),
                body: Vec::new(),
            };
        }
        let mut take = (end - start + 1) as usize;
        let mut headers = vec![format!("Content-Range: bytes {start}-{end}/{size}")];
        match fault {
            RangeFault::Short(from, short_len) if start == from => take = short_len,
            RangeFault::WrongRange(from) if start == from => {
                headers = vec![format!("Content-Range: bytes 0-{}/{size}", end - start)];
            }
            RangeFault::MissingRange(from) if start == from => headers.clear(),
            RangeFault::OverLength(from, extra) if start == from => take += extra,
            RangeFault::OverStream(from, extra) if start == from => {
                take += extra;
                headers.push("Connection: close".into());
            }
            _ => {}
        }
        let mut body = vec![0u8; take];
        let s_idx = start as usize;
        if s_idx < data.len() {
            let avail = (data.len() - s_idx).min(take);
            body[..avail].copy_from_slice(&data[s_idx..s_idx + avail]);
        }
        tessera_testkit::HttpReply {
            status: "206 Partial Content",
            headers,
            body,
        }
    });
    (format!("{base}/shard.safetensors"), server)
}

fn check_sparse_ranges() {
    let size: u64 = 16 << 20;
    assert!(header_only(
        Files::Headers,
        "dense/exlr8-dense-000.safetensors",
        size
    ));
    assert!(header_only(Files::Headers, "ple/exlr8-ple-L001.bin", size));
    assert!(!header_only(
        Files::Headers,
        "ple/exlr8-ple-L001.json",
        size
    ));
    assert!(header_only(
        Files::Headers,
        "drafter/dflash.q4_0.pack",
        size
    ));
    assert!(!header_only(
        Files::Whole,
        "dense/exlr8-dense-000.safetensors",
        size
    ));
    assert!(!header_only(Files::Whole, "drafter/dflash.q4_0.pack", size));
    let scale_bytes: Vec<u8> = [1.5f32, 2.5, 3.5, 4.5]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let hdr = format!(
        r#"{{"__metadata__":{{"format":"exlr8-v4-manifest","manifest":"{{}}"}},"scale":{{"dtype":"F32","shape":[4],"data_offsets":[0,16]}},"big":{{"dtype":"U8","shape":[{}],"data_offsets":[16,{}]}}}}"#,
        size - 1024,
        size - 1008
    );
    let mut raw = (hdr.len() as u64).to_le_bytes().to_vec();
    raw.extend_from_slice(hdr.as_bytes());
    let data_start = raw.len() as u64;
    raw.extend_from_slice(&scale_bytes);

    let dir = tessera_testkit::scratch(&format!("{}-recipe-206", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();

    // Valid sparse fetch publishes exact header and scale span.
    let (url, srv) = serve_range(raw.clone(), size, RangeFault::None);
    let ok_path = dir.join("ok.safetensors");
    fetch_header(&url, &ok_path, None, size).unwrap();
    assert!(ok_path.is_file());
    assert!(!part_of(&ok_path).exists());
    assert_eq!(std::fs::metadata(&ok_path).unwrap().len(), size);
    assert_eq!(read_header(&ok_path).unwrap(), hdr.as_bytes());
    let mut f = std::fs::File::open(&ok_path).unwrap();
    let mut got_scale = [0u8; 16];
    std::io::Seek::seek(&mut f, std::io::SeekFrom::Start(data_start)).unwrap();
    f.read_exact(&mut got_scale).unwrap();
    assert_eq!(got_scale, scale_bytes.as_slice());
    // Range overflow fails cleanly without panicking.
    assert!(read_range(&url, None, u64::MAX, 8).is_err());
    let _ = ureq::get(&url.replace("/shard.safetensors", "/stop")).call();
    srv.join().unwrap();

    // Short 206 header fails without publishing a cache file.
    let (url, srv) = serve_range(raw.clone(), size, RangeFault::Short(8, hdr.len() - 5));
    let bad_hdr = dir.join("short_hdr.safetensors");
    let err = fetch_header(&url, &bad_hdr, None, size).unwrap_err();
    assert!(err.to_string().contains("short byte range"), "{err}");
    assert!(!bad_hdr.exists() && !part_of(&bad_hdr).exists());
    let err = remote_header(&url, None, Some(size)).unwrap_err();
    assert!(err.to_string().contains("short byte range"), "{err}");
    let _ = ureq::get(&url.replace("/shard.safetensors", "/stop")).call();
    srv.join().unwrap();

    // Bad 206 scale responses fail without publishing a cache file.
    let faults = [
        (
            "short_scale",
            RangeFault::Short(data_start, 8),
            "short byte range",
        ),
        (
            "wrong_range",
            RangeFault::WrongRange(data_start),
            "wrong Content-Range",
        ),
        (
            "missing_range",
            RangeFault::MissingRange(data_start),
            "missing Content-Range",
        ),
        (
            "over_len",
            RangeFault::OverLength(data_start, 4),
            "oversized byte range",
        ),
        (
            "over_stream",
            RangeFault::OverStream(data_start, 4),
            "oversized byte range",
        ),
    ];
    for (tag, fault, want) in faults {
        let (url, srv) = serve_range(raw.clone(), size, fault);
        let dst = dir.join(format!("{tag}.safetensors"));
        let err = fetch_header(&url, &dst, None, size).unwrap_err();
        assert!(err.to_string().contains(want), "{tag}: {err}");
        assert!(!dst.exists() && !part_of(&dst).exists(), "{tag}");
        let _ = ureq::get(&url.replace("/shard.safetensors", "/stop")).call();
        srv.join().unwrap();
    }

    // Tensor span past declared file size fails before caching.
    let oob_hdr = format!(
        r#"{{"scale":{{"dtype":"F32","shape":[4],"data_offsets":[{},{}]}}}}"#,
        size,
        size + 16
    );
    let mut oob = (oob_hdr.len() as u64).to_le_bytes().to_vec();
    oob.extend_from_slice(oob_hdr.as_bytes());
    let (url, srv) = serve_range(oob, size, RangeFault::None);
    let bad_oob = dir.join("oob.safetensors");
    assert!(fetch_header(&url, &bad_oob, None, size).is_err());
    assert!(!bad_oob.exists() && !part_of(&bad_oob).exists());
    let _ = ureq::get(&url.replace("/shard.safetensors", "/stop")).call();
    srv.join().unwrap();

    // Oversized remote header fails before body fetch.
    let huge_size: u64 = 200 << 20;
    let huge_head = ((128u64 << 20) + 1).to_le_bytes().to_vec();
    let (url, srv) = serve_range(huge_head, huge_size, RangeFault::HeadOnly);
    let err = remote_header(&url, None, None).unwrap_err();
    assert!(err.to_string().contains("header too large"), "{err}");
    let bad_huge = dir.join("huge_remote.safetensors");
    let err = fetch_header(&url, &bad_huge, None, huge_size).unwrap_err();
    assert!(err.to_string().contains("header too large"), "{err}");
    assert!(!bad_huge.exists() && !part_of(&bad_huge).exists());
    let _ = ureq::get(&url.replace("/shard.safetensors", "/stop")).call();
    srv.join().unwrap();

    std::fs::remove_dir_all(dir).unwrap();
}
