//! Tests single-file safetensors manifests, qheal overrides and checksums.

use crate::exlr8::{self, Release};
use crate::exlr8_fixture::{
    Tensor, bf16_bytes, floats, halves, i64s, make_qheal_release, ramp, record, serve, serve_with,
    u64s, write, write_qheal, xxh64,
};
use crate::{File, Offer};
use std::path::Path;
use tessera_engine::block::{INT4_G32, MXFP8};
use tessera_engine::storage::Form;
use tessera_engine::trellis;

fn check_xxh64_vectors() {
    let hundred: Vec<u8> = (0..100).map(|i| ((i * 37 + 11) % 256) as u8).collect();
    let seq16: Vec<u8> = (0..16).collect();
    let seq32: Vec<u8> = (0..32).collect();
    assert_eq!(xxh64(&[]), 0xef46_db37_51d8_e999);
    assert_eq!(xxh64(&[b"a"]), 0xd24e_c4f1_a98c_6e5b);
    assert_eq!(xxh64(&[b"abc"]), 0x44bc_2cf5_ad77_0999);
    assert_eq!(xxh64(&[&seq16]), 0x44b6_ef2f_b841_69f7);
    assert_eq!(xxh64(&[&seq32]), 0xcbf5_9c51_16ff_32b4);
    assert_eq!(xxh64(&[&hundred]), 0x4826_e367_566e_a023);
    // Streaming splits across arbitrary boundaries must match one-shot digest.
    assert_eq!(
        xxh64(&[
            &hundred[..7],
            &hundred[7..40],
            &hundred[40..99],
            &hundred[99..]
        ]),
        0x4826_e367_566e_a023
    );
}

fn check_qheal_dense(dir: &Path) {
    make_qheal_release(dir);
    assert_eq!(Release::open(dir).manifests(), ["bit225", "qh225"]);
    let base = Release::open(dir).manifest("bit225").unwrap();
    let healed = Release::open(dir).manifest("qh225").unwrap();
    let qh_file = dir.join("manifests/exlr8-manifest-qh225.safetensors");
    assert_eq!(
        healed.floats("model.layers.0.norm.weight").unwrap(),
        [2.0; 4]
    );
    assert_eq!(
        Offer::packed(&healed, "model.layers.0.norm.weight").unwrap(),
        bf16_bytes(&[2.0; 4])
    );
    assert_eq!(
        Offer::packed_rows(&healed, "model.layers.0.norm.weight", (1, 2)).unwrap(),
        bf16_bytes(&[2.0; 2])
    );
    assert_eq!(
        healed
            .raw_location("model.norm.weight")
            .unwrap()
            .unwrap()
            .path,
        qh_file
    );
    assert_eq!(healed.floats("model.norm.weight").unwrap(), [3.0; 4]);
    assert_eq!(healed.floats("aux.norm.weight").unwrap(), [9.0, 10.0]);
    assert_eq!(healed.floats("model.layers.0.tr.suh").unwrap(), [1.0; 128]);
    assert_eq!(healed.floats("model.layers.0.tr.svh").unwrap(), [4.0; 128]);
    let scaled = |name: &str, factor: f32| {
        let want: Vec<f32> = base
            .floats(name)
            .unwrap()
            .into_iter()
            .map(|v| v * factor)
            .collect();
        let got = healed.floats(name).unwrap();
        assert_eq!(got.len(), want.len(), "{name}");
        for (a, b) in got.iter().zip(&want) {
            assert!((a - b).abs() <= 1e-4, "{name}: {a} != {b}");
        }
        got
    };
    let tr_w = scaled("model.layers.0.tr.weight", 4.0);
    let tr_p = healed.packed("model.layers.0.tr.weight", None).unwrap();
    assert_eq!(trellis::TRELLIS_K2_ROT.unpack_all(&tr_p), tr_w);
    assert_eq!(
        healed
            .packed("model.layers.0.tr.weight", Some((0, 128)))
            .unwrap(),
        tr_p
    );
    let q_w = scaled("model.layers.0.q.weight", 3.0);
    let q_p = healed.packed("model.layers.0.q.weight", None).unwrap();
    assert_eq!(trellis::TRELLIS_K3_PMCGX_ROT.unpack_all(&q_p), q_w);
    for (short, form) in [
        ("i4", &INT4_G32 as &dyn Form),
        ("i4i", &INT4_G32),
        ("mx", &MXFP8),
    ] {
        let name = format!("model.layers.0.{short}.weight");
        let want = scaled(&name, 2.0);
        assert_eq!(form.unpack_all(&healed.packed(&name, None).unwrap()), want);
        let row = healed.packed(&name, Some((1, 1))).unwrap();
        assert_eq!(form.unpack_all(&row), want[want.len() / 2..]);
    }
    for (name, factor) in [
        ("model.layers.0.blk.weight", 3.0),
        ("model.layers.0.row.weight", 2.0),
        ("model.embed_tokens.weight", 2.0),
    ] {
        let want = scaled(name, factor);
        let packed = Offer::packed(&healed, name).unwrap();
        let want_b = bf16_bytes(&want);
        assert_eq!(packed, want_b, "{name}");
        let row = Offer::packed_rows(&healed, name, (1, 1)).unwrap();
        assert_eq!(row, &want_b[want_b.len() / 2..], "{name} row");
    }
    // Switching back to a JSON manifest clears qheal overrides.
    let reset = healed.manifest("bit225").unwrap();
    assert_eq!(reset.floats("model.norm.weight").unwrap(), [1.0; 4]);
    assert_eq!(
        reset.floats("model.layers.0.norm.weight").unwrap(),
        [1.0; 4]
    );
}

fn check_qheal_single(dir: &Path) {
    let key = "model.language_model.layers.0.norm.weight";
    write(
        &dir.join("dense/exlr8-dense.safetensors"),
        &[(key, "F32", vec![2], floats(&[1.0, 2.0]))],
    );
    write(
        &dir.join("dense/exlr8-vocab.safetensors"),
        &[("norm.weight", "F32", vec![1], floats(&[1.0]))],
    );
    write_qheal(
        dir,
        "qh",
        &[("format", "exlr8-v4-manifest"), ("manifest", "{}")],
        &[(
            "dense.L000.norm.weight",
            "F32",
            vec![2],
            floats(&[5.0, 6.0]),
        )],
    );
    let rel = exlr8::open_manifest(dir, None).unwrap();
    assert_eq!(rel.floats(key).unwrap(), [5.0, 6.0]);
}

fn check_qheal_remote(dir: &Path) {
    let pad = "x".repeat(70_000);
    let big_json =
        format!(r#"{{"format":"exlr8-v4-manifest","note":"{pad}","dense":{{"0":{{"q":3}}}}}}"#);
    write_qheal(
        dir,
        "big",
        &[("format", "exlr8-v4-manifest"), ("manifest", &big_json)],
        &[("vocab.norm.weight", "BF16", vec![4], bf16_bytes(&[4.0; 4]))],
    );
    let nan = [0xC0u8, 0x7F].repeat(4);
    write_qheal(
        dir,
        "rnan",
        &[
            ("format", "exlr8-v4-manifest"),
            ("manifest", r#"{"dense":{"0":{"q":3}}}"#),
        ],
        &[("vocab.norm.weight", "BF16", vec![4], nan)],
    );
    std::fs::write(dir.join("manifests/exlr8-manifest-rdup.json"), "{}").unwrap();
    write_qheal(
        dir,
        "rdup",
        &[("format", "exlr8-v4-manifest"), ("manifest", "{}")],
        &[],
    );
    let (base, server) = serve(dir.to_path_buf());
    let qh = Release::from_url(&base).manifest("qh225").unwrap();
    assert_eq!(qh.floats("model.norm.weight").unwrap(), [3.0; 4]);
    assert_eq!(qh.floats("model.layers.0.tr.suh").unwrap(), [1.0; 128]);
    let big = Release::from_url(&base).manifest("big").unwrap();
    assert_eq!(big.floats("model.norm.weight").unwrap(), [4.0; 4]);
    let dup = Release::from_url(&base).manifest("rdup").err().unwrap();
    assert!(dup.to_string().contains("ambiguous manifest"), "{dup}");
    let rnan = Release::from_url(&base).manifest("rnan").unwrap();
    let err = rnan.floats("model.norm.weight").unwrap_err();
    assert!(err.to_string().contains("non-finite"), "{err}");
    let _ = ureq::get(&format!("{base}/stop")).call();
    server.join().unwrap();
    check_remote_range_faults(dir);
}

#[derive(Clone, Copy)]
enum RemoteFault {
    WrongSpan,
    MissingRange,
    OverLength,
    OverStream,
    ShortContinuation,
    ContinuationOob,
    HugeKnownTotal,
    HugeUnknownTotal,
}

fn serve_faulty_remote(
    root: std::path::PathBuf,
    fault: RemoteFault,
) -> (String, std::thread::JoinHandle<()>) {
    serve_with(root, move |path, span, reply| {
        if !path.contains("exlr8-manifest-") {
            return;
        }
        let Some((start, end)) = span else {
            return;
        };
        match fault {
            RemoteFault::HugeKnownTotal | RemoteFault::HugeUnknownTotal => {
                let len = if matches!(fault, RemoteFault::HugeKnownTotal) {
                    64
                } else {
                    65_536
                };
                let mut body = vec![0u8; len];
                body[..8].copy_from_slice(&500_000_000u64.to_le_bytes());
                let total = if matches!(fault, RemoteFault::HugeKnownTotal) {
                    len.to_string()
                } else {
                    "*".into()
                };
                reply.headers = vec![format!("Content-Range: bytes 0-{}/{total}", len - 1)];
                reply.body = body;
            }
            RemoteFault::ContinuationOob if start == 0 => {
                reply.headers = vec![format!("Content-Range: bytes 0-{end}/*")];
            }
            RemoteFault::ContinuationOob => {
                reply.headers = vec![format!("Content-Range: bytes {start}-{end}/{}", end + 1)];
            }
            RemoteFault::WrongSpan if start > 0 => {
                let total = reply.headers[0].rsplit('/').next().unwrap().to_string();
                reply.headers = vec![format!("Content-Range: bytes 0-{}/{total}", end - start)];
            }
            RemoteFault::MissingRange if start > 0 => reply.headers.clear(),
            RemoteFault::OverLength if start > 0 => reply.body.extend_from_slice(&[0u8; 4]),
            RemoteFault::OverStream if start > 0 => {
                reply.body.extend_from_slice(&[0u8; 4]);
                reply.headers.push("Connection: close".into());
            }
            RemoteFault::ShortContinuation if start > 0 => {
                reply.body.truncate(reply.body.len().saturating_sub(4));
                reply.headers.push("Connection: close".into());
            }
            _ => {}
        }
    })
}

/// Remote reads reject bad ranges, oversized bodies, and huge headers.
fn check_remote_range_faults(dir: &Path) {
    let overlay_cases = [
        ("wrong_span", RemoteFault::WrongSpan, "wrong Content-Range"),
        (
            "missing_range",
            RemoteFault::MissingRange,
            "missing Content-Range",
        ),
        ("over_len", RemoteFault::OverLength, "Content-Length"),
        (
            "over_stream",
            RemoteFault::OverStream,
            "oversized byte range",
        ),
    ];
    for (tag, fault, want) in overlay_cases {
        let (base, srv) = serve_faulty_remote(dir.to_path_buf(), fault);
        let qh = Release::from_url(&base).manifest("qh225").unwrap();
        let err = qh.floats("model.norm.weight").unwrap_err();
        assert!(err.to_string().contains(want), "{tag}: {err}");
        let _ = ureq::get(&format!("{base}/stop")).call();
        srv.join().unwrap();
    }
    let open_cases = [
        (
            "short_cont",
            "big",
            RemoteFault::ShortContinuation,
            "short byte range",
        ),
        (
            "cont_oob",
            "big",
            RemoteFault::ContinuationOob,
            "lies outside the file",
        ),
        (
            "huge_known",
            "qh225",
            RemoteFault::HugeKnownTotal,
            "header in 64 bytes",
        ),
        (
            "huge_star",
            "qh225",
            RemoteFault::HugeUnknownTotal,
            "remote header too large",
        ),
    ];
    for (tag, name, fault, want) in open_cases {
        let (base, srv) = serve_faulty_remote(dir.to_path_buf(), fault);
        let err = Release::from_url(&base).manifest(name).err().expect(tag);
        assert!(err.to_string().contains(want), "{tag}: {err}");
        let _ = ureq::get(&format!("{base}/stop")).call();
        srv.join().unwrap();
    }
}

fn check_qheal_bad(dir: &Path) {
    let valid_json =
        r#"{"format":"exlr8-v4-manifest","name":"qh","set_id":"s1","dense":{"0":{"q":3}}}"#;
    let ok_meta = [("format", "exlr8-v4-manifest"), ("manifest", valid_json)];
    let check_err = |name: &str, meta: &[(&str, &str)], tensors: &[Tensor], want: &str| {
        write_qheal(dir, name, meta, tensors);
        let err = Release::open(dir).manifest(name).err().expect(name);
        assert!(err.to_string().contains(want), "{name}: {err}");
        let _ =
            std::fs::remove_file(dir.join(format!("manifests/exlr8-manifest-{name}.safetensors")));
    };
    let dup_dir = dir.join("dup_only");
    write(&dup_dir.join("dense/exlr8-vocab.safetensors"), &[]);
    std::fs::create_dir_all(dup_dir.join("manifests")).unwrap();
    std::fs::write(dup_dir.join("manifests/exlr8-manifest-a.json"), "{}").unwrap();
    write_qheal(
        &dup_dir,
        "a",
        &[("format", "exlr8-v4-manifest"), ("manifest", "{}")],
        &[],
    );
    let err = exlr8::open_manifest(&dup_dir, None).err().unwrap();
    assert!(err.to_string().contains("ambiguous manifest"), "{err}");
    let err = Release::open(&dup_dir).manifest("a").err().unwrap();
    assert!(err.to_string().contains("ambiguous manifest"), "{err}");
    let vnorm = ("vocab.norm.weight", "BF16", vec![4], bf16_bytes(&[1.0; 4]));
    type Pairs<'a> = &'a [(&'a str, &'a str)];
    let bad_meta: &[(&str, Pairs<'_>, &str)] = &[
        (
            "m1",
            &[("format", "exlr8-v4"), ("manifest", "{}")],
            "exlr8-v4-manifest",
        ),
        (
            "m2",
            &[("format", "exlr8-v4-manifest")],
            "missing 'manifest'",
        ),
        (
            "m3",
            &[("format", "exlr8-v4-manifest"), ("manifest", "")],
            "missing 'manifest'",
        ),
        (
            "m4",
            &[("format", "exlr8-v4-manifest"), ("manifest", "[]")],
            "JSON object",
        ),
        (
            "m5",
            &[
                ("format", "exlr8-v4-manifest"),
                ("manifest", valid_json),
                ("name", "other"),
            ],
            "manifest name",
        ),
        (
            "m6",
            &[
                ("format", "exlr8-v4-manifest"),
                ("manifest", valid_json),
                ("set_id", "bad"),
            ],
            "manifest set_id",
        ),
        (
            "m7",
            &[
                ("format", "exlr8-v4-manifest"),
                ("manifest", "{}"),
                ("slices", "[]"),
            ],
            "slices metadata",
        ),
        (
            "m8",
            &[
                ("format", "exlr8-v4-manifest"),
                ("manifest", "{}"),
                ("slices", "{"),
            ],
            "slices metadata",
        ),
    ];
    for &(name, meta, want) in bad_meta {
        check_err(name, meta, std::slice::from_ref(&vnorm), want);
    }
    for (i, key) in [
        "unknown.foo",
        "dense.L0.norm.weight",
        "dense.L000.",
        "vocab.",
        "extra.aux.",
        "slices.tpX.k4.rank0.L000.chan",
    ]
    .iter()
    .enumerate()
    {
        check_err(
            &format!("ns{i}"),
            &ok_meta,
            &[(key, "BF16", vec![4], bf16_bytes(&[1.0; 4]))],
            "invalid manifest tensor namespace",
        );
    }
    let bad_floats: &[(&str, &str, Vec<usize>, Vec<u8>)] = &[
        (
            "extra.aux.aux.norm.weight",
            "F32",
            vec![2],
            floats(&[f32::NAN, 1.0]),
        ),
        (
            "extra.aux.aux.norm.weight",
            "F32",
            vec![2],
            floats(&[f32::INFINITY, 1.0]),
        ),
        (
            "dense.L000.tr.suh",
            "F16",
            vec![128],
            [0x00u8, 0x7E].repeat(128),
        ),
        (
            "dense.L000.tr.suh",
            "F16",
            vec![128],
            [0x00u8, 0x7C].repeat(128),
        ),
        (
            "vocab.norm.weight",
            "BF16",
            vec![4],
            [0xC0u8, 0x7F].repeat(4),
        ),
        (
            "vocab.norm.weight",
            "BF16",
            vec![4],
            [0x80u8, 0x7F].repeat(4),
        ),
        (
            "slices.tp2.k4.rank0.L000.chan",
            "F16",
            vec![2],
            [0x00u8, 0x7E].repeat(2),
        ),
        (
            "slices.tp2.k4.rank0.L000.f8",
            "F8_E4M3",
            vec![2],
            vec![0x7F, 0x00],
        ),
        (
            "slices.tp2.k4.rank0.L000.f8",
            "F8_E5M2",
            vec![2],
            vec![0x7C, 0x00],
        ),
    ];
    for (i, (k, dt, sh, b)) in bad_floats.iter().enumerate() {
        check_err(
            &format!("nf{i}"),
            &ok_meta,
            &[(k, dt, sh.clone(), b.clone())],
            "non-finite",
        );
    }
    let bad_targets = [
        (
            "dense.L000.tr.trellis",
            "U8",
            vec![1, 4096],
            vec![0; 4096],
            "not an eligible",
        ),
        (
            "dense.L000.q.k3.trellis.pmcgx",
            "U8",
            vec![1, 6144],
            vec![0; 6144],
            "not an eligible",
        ),
        (
            "dense.L000.i4.q4",
            "U8",
            vec![2, 32],
            vec![0; 64],
            "not an eligible",
        ),
        (
            "dense.L000.mx.fp8",
            "U8",
            vec![2, 64],
            vec![0; 128],
            "not an eligible",
        ),
        (
            "dense.L000.raw.bf16",
            "BF16",
            vec![2, 2],
            bf16_bytes(&[1.0; 4]),
            "not an eligible",
        ),
        (
            "dense.L000.raw32.fp32",
            "F32",
            vec![2, 2],
            floats(&[1.0; 4]),
            "not an eligible",
        ),
        (
            "dense.L000.tr.record",
            "I64",
            vec![8],
            record(1, 128, 128, 1),
            "not an eligible",
        ),
        (
            "dense.L000.tr.checksum",
            "U64",
            vec![1],
            vec![0; 8],
            "not an eligible",
        ),
        (
            "dense.L000.signs.in",
            "I8",
            vec![4],
            vec![1; 4],
            "not an eligible",
        ),
        (
            "dense.L000.err_gate",
            "F32",
            vec![1],
            floats(&[0.0]),
            "not an eligible",
        ),
        (
            "dense.L000.heldout_tokens",
            "I32",
            vec![1],
            vec![0; 4],
            "not an eligible",
        ),
        (
            "dense.L000.__pad.0",
            "U8",
            vec![8],
            vec![0; 8],
            "not an eligible",
        ),
        (
            "dense.L000.q.k2.suh",
            "F16",
            vec![128],
            halves(&[1.0; 128]),
            "unpicked dense width",
        ),
        (
            "vocab.missing.weight",
            "BF16",
            vec![4],
            bf16_bytes(&[1.0; 4]),
            "absent from",
        ),
        (
            "vocab.norm.weight",
            "F32",
            vec![4],
            floats(&[1.0; 4]),
            "expected BF16",
        ),
        (
            "vocab.norm.weight",
            "BF16",
            vec![2],
            bf16_bytes(&[1.0; 2]),
            "expected BF16 [4]",
        ),
    ];
    for (i, (k, dt, sh, b, want)) in bad_targets.iter().enumerate() {
        check_err(
            &format!("bt{i}"),
            &ok_meta,
            &[(k, dt, sh.clone(), b.clone())],
            want,
        );
    }
    check_err(
        "absent_shard",
        &ok_meta,
        &[(
            "dense.L099.norm.weight",
            "BF16",
            vec![4],
            bf16_bytes(&[1.0; 4]),
        )],
        "checkpoint",
    );
}

fn flip_tensor_byte(path: &Path, tensor: &str) {
    let off = File::open(path).unwrap().data_range(tensor).unwrap().0 as usize;
    let mut bytes = std::fs::read(path).unwrap();
    bytes[off] ^= 0x01;
    std::fs::write(path, bytes).unwrap();
}

/// Corrupted base matrices must fail checksum verification before substitution.
fn check_corrupt_base(dir: &Path) {
    let d1 = dir.join("corrupt_dense");
    make_qheal_release(&d1);
    let dense_path = d1.join("dense/exlr8-dense-000.safetensors");
    flip_tensor_byte(&dense_path, "tr.trellis");
    flip_tensor_byte(&dense_path, "i4.q4");
    flip_tensor_byte(
        &d1.join("dense/exlr8-vocab.safetensors"),
        "embed_tokens.fp8",
    );
    // Sparse header-only inspection (manifest + slices) stays valid.
    let healed = Release::open(&d1).manifest("qh225").unwrap();
    assert!(!healed.slices().is_empty());
    // Every read on a corrupted overridden matrix must fail.
    for name in [
        "model.layers.0.tr.suh",
        "model.layers.0.tr.svh",
        "model.layers.0.tr.codes",
        "model.layers.0.tr.weight",
        "model.layers.0.i4.weight",
        "model.embed_tokens.weight",
    ] {
        let err = healed.floats(name).unwrap_err();
        assert!(err.to_string().contains("base checksum"), "{name}: {err}");
    }
    for name in [
        "model.layers.0.tr.weight",
        "model.layers.0.tr.codes",
        "model.layers.0.i4.weight",
        "model.embed_tokens.weight",
    ] {
        let err = Offer::packed(&healed, name).unwrap_err();
        assert!(err.to_string().contains("base checksum"), "{name}: {err}");
    }
    // Missing base checksum on an overridden matrix must fail too.
    let d2 = dir.join("missing_ck");
    write(
        &d2.join("dense/exlr8-vocab.safetensors"),
        &[
            ("embed_tokens.record", "I64", vec![8], record(5, 2, 4, 1)),
            ("embed_tokens.fp8", "U8", vec![2, 4], ramp(8, 3)),
            ("embed_tokens.scale", "F32", vec![2], floats(&[1.0, 2.0])),
        ],
    );
    write_qheal(
        &d2,
        "qh",
        &[("format", "exlr8-v4-manifest"), ("manifest", "{}")],
        &[(
            "vocab.embed_tokens.scale",
            "F32",
            vec![2],
            floats(&[2.0, 4.0]),
        )],
    );
    let r = Release::open(&d2).manifest("qh").unwrap();
    let err = r.floats("model.embed_tokens.weight").unwrap_err();
    assert!(err.to_string().contains("missing base checksum"), "{err}");
    // Multi-block matrix catches block 1 corruption on row 0.
    let d3 = dir.join("multi_block");
    let rows = 130usize;
    let fp8 = ramp(rows * 4, 5);
    let scales = floats(&vec![1.0; rows]);
    let b0 = xxh64(&[&fp8[..128 * 4], &scales[..128 * 4]]);
    let b1 = xxh64(&[&fp8[128 * 4..], &scales[128 * 4..]]);
    write(
        &d3.join("dense/exlr8-vocab.safetensors"),
        &[
            ("embed_tokens.record", "I64", vec![8], record(5, rows, 4, 1)),
            ("embed_tokens.checksum", "U64", vec![2], u64s(&[b0, b1 ^ 1])),
            ("embed_tokens.fp8", "U8", vec![rows, 4], fp8),
            ("embed_tokens.scale", "F32", vec![rows], scales),
        ],
    );
    write_qheal(
        &d3,
        "qh",
        &[("format", "exlr8-v4-manifest"), ("manifest", "{}")],
        &[(
            "vocab.embed_tokens.scale",
            "F32",
            vec![rows],
            floats(&vec![2.0; rows]),
        )],
    );
    let r3 = Release::open(&d3).manifest("qh").unwrap();
    let err = Offer::packed_rows(&r3, "model.embed_tokens.weight", (0, 1)).unwrap_err();
    assert!(err.to_string().contains("block 1: base checksum"), "{err}");
}

/// Malformed base `.record` tensors return format errors without panicking.
fn check_malformed_record(dir: &Path) {
    let cases: [(Tensor<'_>, &str); 4] = [
        (
            ("short", "I64", vec![3], i64s(&[1, 128, 128])),
            "malformed record",
        ),
        (("dtype", "I32", vec![8], vec![0u8; 32]), "expected I64"),
        (
            ("neg", "I64", vec![8], i64s(&[1, -4, 128, 2, 1, 0, 0, 0])),
            "invalid out",
        ),
        (
            ("side", "I64", vec![8], i64s(&[1, 128, 128, 2, 9, 0, 0, 0])),
            "invalid side",
        ),
    ];
    for ((tag, dt, sh, bytes), want) in cases {
        let sub = dir.join(format!("rec_{tag}"));
        write(
            &sub.join("dense/exlr8-vocab.safetensors"),
            &[("norm.weight", "F32", vec![1], floats(&[1.0]))],
        );
        write(
            &sub.join("dense/exlr8-dense-000.safetensors"),
            &[
                ("tr.record", dt, sh, bytes),
                ("tr.suh", "F16", vec![128], halves(&[0.5; 128])),
            ],
        );
        write_qheal(
            &sub,
            "qh",
            &[("format", "exlr8-v4-manifest"), ("manifest", "{}")],
            &[("dense.L000.tr.suh", "F16", vec![128], halves(&[1.0; 128]))],
        );
        let err = Release::open(&sub).manifest("qh").err().expect(tag);
        assert!(err.to_string().contains(want), "{tag}: {err}");
    }
}

#[test]
fn qheal_manifest() {
    let dir = tessera_testkit::scratch(&format!("{}-qheal-exlr8", std::process::id()));
    let main = dir.join("main");
    check_xxh64_vectors();
    check_qheal_dense(&main);
    check_qheal_single(&dir.join("single"));
    check_qheal_remote(&main);
    check_qheal_bad(&main);
    check_corrupt_base(&dir.join("corrupt"));
    check_malformed_record(&dir.join("malformed"));
    std::fs::remove_dir_all(dir).unwrap();
}
