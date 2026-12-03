//! Allocation-free u32 loop-wrap boundary tests.

use crate::bf16_n256;
use crate::mxfp8_decode;
use crate::mxfp8_k32::{MAX_K, MAX_M, MAX_N, check_bounds};
use crate::mxfp8_prefill;

#[test]
fn mxfp8_k32_rejects_wrap() {
    assert!(check_bounds(0, 16, 32, 1).is_none());
    assert!(check_bounds(1, 0, 32, 1).is_none());
    assert!(check_bounds(1, 16, 0, 1).is_none());
    assert!(check_bounds(1, 16, 32, 0).is_none());
    assert!(check_bounds(1, 16, 32, 9).is_none());
    assert!(check_bounds(1, 24, 32, 1).is_none());
    assert!(check_bounds(1, 16, 48, 1).is_none());
    assert!(check_bounds(MAX_M + 1, 16, 32, 1).is_none());
    assert!(check_bounds(1, MAX_N + 1, 32, 1).is_none());
    assert!(check_bounds(1, 16, MAX_K + 1, 1).is_none());
    assert!(check_bounds(1, 0x4000_0000, 32, 4).is_none());
    assert!(check_bounds(1, 2560, 320, 4).is_some());
    assert!(check_bounds(2048, 2560, 320, 1).is_some());
}

#[test]
fn mxfp8_prefill_bounds() {
    assert!(mxfp8_prefill::check_bounds(127, 256, 256, 1).is_none());
    assert!(mxfp8_prefill::check_bounds(128, 112, 256, 1).is_none());
    assert!(mxfp8_prefill::check_bounds(128, 136, 256, 1).is_none());
    assert!(mxfp8_prefill::check_bounds(128, 256, 128, 1).is_none());
    assert!(mxfp8_prefill::check_bounds(128, 256, 256, 0).is_none());
    assert!(mxfp8_prefill::check_bounds(mxfp8_prefill::MAX_M + 1, 256, 256, 1).is_none());
    assert!(mxfp8_prefill::check_bounds(128, mxfp8_prefill::MAX_N + 1, 256, 1).is_none());
    assert!(mxfp8_prefill::check_bounds(128, 256, mxfp8_prefill::MAX_K + 1, 1).is_none());

    assert!(mxfp8_prefill::check_bounds(2048, 2048, 8192, 1).is_some());
    assert!(mxfp8_prefill::check_bounds(2048, 256, 8192, 3).is_some());
    assert!(mxfp8_prefill::check_bounds(1536, 256, 8192, 4).is_some());

    assert_eq!(mxfp8_prefill::pick_sk(2048, 256, 8192), 3);
    assert_eq!(mxfp8_prefill::pick_sk(1536, 256, 8192), 4);
    assert_eq!(mxfp8_prefill::pick_sk(512, 256, 8192), 8);
    assert_eq!(mxfp8_prefill::pick_sk(2048, 2048, 8192), 1);
    assert_eq!(mxfp8_prefill::pick_sk(2048, 256, 256), 1);
}

#[test]
fn bf16_n256_bounds() {
    assert!(bf16_n256::check_bounds(255, 256, 256, 1).is_none());
    assert!(bf16_n256::check_bounds(256, 128, 256, 1).is_none());
    assert!(bf16_n256::check_bounds(256, 272, 256, 1).is_none());
    assert!(bf16_n256::check_bounds(256, 152, 256, 1).is_none());
    assert!(bf16_n256::check_bounds(256, 256, 16, 1).is_none());
    assert!(bf16_n256::check_bounds(256, 256, 256, 0).is_none());
    assert!(bf16_n256::check_bounds(bf16_n256::MAX_M + 1, 256, 256, 1).is_none());
    assert!(bf16_n256::check_bounds(256, 256, bf16_n256::MAX_K + 1, 1).is_none());

    assert!(bf16_n256::check_bounds(2048, 256, 8192, 3).is_some());
    assert!(bf16_n256::check_bounds(1536, 256, 8192, 4).is_some());
    assert!(bf16_n256::check_bounds(512, 256, 8192, 12).is_some());

    assert_eq!(bf16_n256::pick_sk(2048, 256, 8192), 3);
    assert_eq!(bf16_n256::pick_sk(1536, 256, 8192), 4);
    assert_eq!(bf16_n256::pick_sk(512, 256, 8192), 12);
    assert_eq!(bf16_n256::pick_sk(6144, 256, 8192), 1);
    assert_eq!(bf16_n256::pick_sk(2048, 256, 64), 1);
}

#[test]
fn mxfp8_decode_rejects_wrap() {
    assert!(mxfp8_decode::check_bounds(0, 2048, 8192).is_none());
    assert!(mxfp8_decode::check_bounds(5, 2048, 8192).is_none());
    assert!(mxfp8_decode::check_bounds(1, 0, 8192).is_none());
    assert!(mxfp8_decode::check_bounds(1, 2048, 0).is_none());
    assert!(mxfp8_decode::check_bounds(1, 2048, 768).is_none());
    assert!(mxfp8_decode::check_bounds(1, 2048, 1152).is_none());
    assert!(mxfp8_decode::check_bounds(mxfp8_decode::MAX_M + 1, 2048, 8192).is_none());
    assert!(mxfp8_decode::check_bounds(1, mxfp8_decode::MAX_N + 1, 8192).is_none());
    assert!(mxfp8_decode::check_bounds(1, 2048, mxfp8_decode::MAX_K + 1).is_none());
    assert!(mxfp8_decode::check_bounds(1, 2048, 8192).is_some());
    assert!(mxfp8_decode::check_bounds(4, 256, 8192).is_some());
    assert!(mxfp8_decode::check_bounds(4, 8192, 2048).is_some());
    assert!(mxfp8_decode::check_bounds(2, 1024, 1280).is_some());
}

#[test]
fn fp8_g128_lowers() {
    use tessera_graph::DimName::*;
    use tessera_graph::{DType, Dim, Port};
    use tessera_lower::form::named;
    use tessera_lower::{Device, Limits, Pins, Platform, explain};
    use tessera_trace::{EntryKind, Linear, Model, Role, Weights, declare};

    #[derive(Weights)]
    struct W {
        #[shape(Hidden, Ffn)]
        w: Linear,
    }

    let form = named("fp8_g128").expect("fp8_g128 form");
    let m = Model::new(vec![
        Dim::bounded(Rows, 8),
        Dim::fixed(Hidden, 256),
        Dim::fixed(Ffn, 64),
    ]);
    let w: W = declare(&m);
    let p = Port {
        role: Role::Tokens,
        ty: tessera_graph::TensorType::new([Rows, Hidden], DType::F32),
    };
    let [x] = m.entry(EntryKind::Forward, [p]);
    let y = x.matmul(&w.w);
    let g = m.finish([(Role::Logits, &y)]);
    for backend in ["cuda", "rocm"] {
        let plat = Platform {
            backend: backend.into(),
            ..Platform::assumed(Limits::assumed())
        };
        let dev = Device::default().on(plat).pinned(Pins::all(form));
        for rows in [1u64, 2] {
            let r = explain(&g, 0, &[(Rows, rows)], &dev).unwrap();
            assert!(
                !r.has_fallbacks(),
                "{backend} rows={rows}: {}",
                r.format(10)
            );
        }
    }
}
