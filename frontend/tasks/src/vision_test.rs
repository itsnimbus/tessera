use super::api::{EmbedMessage, EmbedPart, Image};
use super::png;
use super::vision::{
    IMAGE_TOKEN, ImageSpan, MAX_PIXELS, MIN_PIXELS, decode_base64, decode_image, decode_uri,
    encode_image, expand_images, format_chat, mrope_ids, pack_text, pack_vision, pos_bilinear,
    resize_bicubic, smart_resize, synthetic_rgb,
};

fn b64_enc(bytes: &[u8]) -> String {
    const ALPHA: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for g in bytes.chunks(3) {
        let n = (u32::from(g[0]) << 16)
            | (u32::from(*g.get(1).unwrap_or(&0)) << 8)
            | u32::from(*g.get(2).unwrap_or(&0));
        for i in 0..4 {
            out.push(if i > g.len() {
                '='
            } else {
                ALPHA[((n >> (18 - 6 * i)) & 63) as usize] as char
            });
        }
    }
    out
}

#[test]
fn resize_and_decode() {
    assert_eq!(
        smart_resize(512, 512, MIN_PIXELS, MAX_PIXELS).unwrap(),
        (512, 512)
    );
    assert_eq!(
        smart_resize(16, 16, MIN_PIXELS, MAX_PIXELS).unwrap(),
        (64, 64)
    );
    let (h, w) = smart_resize(4000, 3000, MIN_PIXELS, MAX_PIXELS).unwrap();
    assert!(h * w <= MAX_PIXELS && h % 32 == 0 && w % 32 == 0);
    assert!(smart_resize(0, 64, MIN_PIXELS, MAX_PIXELS).is_err());
    assert!(smart_resize(10000, 10, MIN_PIXELS, MAX_PIXELS).is_err());
    let resized = resize_bicubic(&vec![64u8; 64 * 64 * 3], 64, 64, 32, 32);
    assert!(resized.len() == 32 * 32 * 3 && resized.iter().all(|&b| b == 64));
    let rgba = Image {
        width: 32,
        height: 32,
        rgba: vec![128u8; 32 * 32 * 4],
    };
    let png_bytes = png::encode(&rgba);
    let raw = decode_uri(&format!("data:image/png;base64,{}", b64_enc(&png_bytes))).unwrap();
    assert_eq!(raw, png_bytes);
    assert_eq!(decode_base64(" aGVs\n bG8= ").unwrap(), b"hello");
    assert!(decode_base64("ab=c").is_err() && decode_base64("abc").is_err());
    let big: Vec<u8> = (0..300_000usize).map(|i| (i * 31 + 7) as u8).collect();
    assert_eq!(decode_base64(&b64_enc(&big)).unwrap(), big);
    let rgb = decode_image(&raw).unwrap();
    assert_eq!((rgb.width, rgb.height), (32, 32));
    let prep = encode_image(&rgb, MIN_PIXELS, MAX_PIXELS, 48).unwrap();
    assert_eq!((prep.vit_h, prep.vit_w, prep.tokens()), (4, 4, 4));
    let big_enc = encode_image(&synthetic_rgb(640, 480, 3), MIN_PIXELS, MAX_PIXELS, 48).unwrap();
    assert_eq!((big_enc.vit_h, big_enc.vit_w), (30, 40));
    let vis_big = pack_vision(&[&big_enc]);
    assert!(
        vis_big[0].shape == [300, 4, 1536]
            && vis_big[0]
                .floats()
                .unwrap()
                .iter()
                .all(|&v| (-1.0..=1.0).contains(&v))
    );
}

#[test]
fn pack_vision_and_text() {
    let prep = encode_image(&synthetic_rgb(64, 64, 1), MIN_PIXELS, MAX_PIXELS, 48).unwrap();
    let (pos_ids, pos_w) = pos_bilinear(48, 4, 4);
    assert_eq!((pos_ids.len(), pos_w.len()), (64, 64));
    assert!((pos_w[..4].iter().sum::<f32>() - 1.0).abs() < 1e-6);
    let vis = pack_vision(&[&prep]);
    assert_eq!(
        (
            vis.len(),
            vis[0].shape.as_slice(),
            vis[1].shape.as_slice(),
            vis[3].shape.as_slice()
        ),
        (5, &[4, 4, 1536][..], &[4, 4, 4][..], &[4, 4, 2][..])
    );
    let ids = mrope_ids(
        8,
        &[ImageSpan {
            pos: 2,
            vit_h: 4,
            vit_w: 4,
        }],
    );
    assert_eq!(
        (ids[0], ids[2], ids[5], ids[6]),
        ([0, 0, 0], [2, 2, 2], [2, 3, 3], [4, 4, 4])
    );
    let msgs = vec![EmbedMessage {
        role: "user".into(),
        parts: vec![EmbedPart::Image(vec![1]), EmbedPart::Text("hi".into())],
    }];
    let (prompt, imgs) = format_chat(&msgs, true);
    assert!(imgs.len() == 1 && prompt.contains("<|vision_start|><|image_pad|><|vision_end|>hi"));
    let (expanded, got_spans) =
        expand_images(&[10, IMAGE_TOKEN, 20], IMAGE_TOKEN, &[prep]).unwrap();
    assert_eq!(
        expanded,
        [10, IMAGE_TOKEN, IMAGE_TOKEN, IMAGE_TOKEN, IMAGE_TOKEN, 20]
    );
    let packed = pack_text(&[expanded.as_slice()], &[got_spans.as_slice()]);
    assert_eq!(
        (
            packed.len(),
            packed[0].shape.as_slice(),
            packed[1].shape.as_slice(),
            packed[3].shape.as_slice()
        ),
        (5, &[6][..], &[6, 3][..], &[1][..])
    );
}

#[test]
fn hy4_mrope_and_lanczos() {
    use super::vision::resize_lanczos;
    use tessera_engine::{VisualPrompt, VisualSpan};

    // Uniform image remains uniform under Lanczos resampling.
    let out = resize_lanczos(&vec![123u8; 64 * 48 * 3], 64, 48, 32, 32);
    assert!(out.len() == 32 * 32 * 3 && out.iter().all(|&b| b == 123));

    // Two images with newline stride W+1.
    let span = |pos, len, embed_off, grid_h, grid_w, row_stride| VisualSpan {
        pos,
        len,
        embed_off,
        grid_h,
        grid_w,
        row_stride,
    };
    let vp = VisualPrompt {
        embeddings: vec![1.0; 40],
        hidden: 4,
        spans: vec![span(2, 6, 0, 2, 2, 3), span(10, 4, 6, 2, 1, 2)],
    };
    for (pos, want) in [
        (1, [1, 1, 1]),
        (2, [2, 2, 2]),
        (4, [2, 2, 4]),
        (5, [2, 3, 2]),
        (8, [5, 5, 5]),
        (10, [7, 7, 7]),
        (14, [9, 9, 9]),
    ] {
        assert_eq!(vp.mrope_at(pos), want);
    }
    assert!(vp.embed_at(1).is_none() && vp.embed_at(2).is_some() && vp.embed_at(8).is_none());
}

#[test]
fn hy4_vision_graph_runs() {
    use tessera_engine::hy4::{VisionConfig, vision_program};
    use tessera_engine::progress::Progress;
    use tessera_engine::{Linear, Model, Pick, Recipe, Settings, Tensor, Weight};

    let vc = VisionConfig::small();
    let g = vision_program::<Linear>(&vc);
    let ws: Vec<Weight> = g
        .weights
        .iter()
        .map(|w| {
            let shape: Vec<usize> =
                w.ty.shape
                    .0
                    .iter()
                    .map(|d| d.value(&g.dims, &|_| None).unwrap() as usize)
                    .collect();
            Weight::Floats(Tensor::f32(
                shape.clone(),
                vec![0.01f32; shape.iter().product()],
            ))
        })
        .collect();
    let host = Settings {
        backend: Pick::Host,
        ..Settings::default()
    };
    let mut model =
        Model::open_loaded(g, &Recipe::default(), &host, &ws, &Progress::default()).unwrap();
    let d = vc.patch_dim() as usize;
    let ins = [
        Tensor::f32(vec![2, 4, d], vec![0.1f32; 8 * d]),
        Tensor::u32(vec![2, 4, 4], vec![1u32; 32]),
        Tensor::f32(vec![2, 4, 4], vec![0.25f32; 32]),
        Tensor::u32(vec![2, 4, 2], (0..8).flat_map(|_| [0u32, 8]).collect()),
    ];
    assert_eq!(
        model.run(&ins).unwrap()[0].floats().unwrap().len(),
        2 * vc.out_hidden as usize
    );
}

#[test]
fn image_chat_parity() {
    use super::vision::tower::expand_prompt;
    use tessera_engine::qwen4_exp::{Config, Moe, stepper};
    use tessera_engine::testing::{collect_ids, host_settings, open_target, ple_table, req};
    use tessera_engine::{Batch, Event, Fair, PleStore, Request};
    use tessera_testkit::{Noise, weights};

    let mut c = Config::tiny();
    c.multimodal = true;
    c.stack.max_context = 48;
    let graph = stepper::<Moe>(&c);
    let w = weights(&graph, &mut Noise(3));
    let open = || {
        let mut e = open_target(&graph, &w, 48, &host_settings());
        e.set_ple(PleStore::open(ple_table().1).unwrap());
        e
    };
    let width = c.stack.hidden as usize;
    let (mut prompt, image) = expand_prompt(
        vec![1, 3, 2, 7, 4, 5, 6],
        2,
        vec![(4, 0, 2, 2, 2)],
        (0..4 * width).map(|i| i as f32 * 0.0001).collect(),
        width,
    )
    .unwrap();
    let answer = |batch: &mut Batch<'_>, request: Request| {
        let (tx, rx) = std::sync::mpsc::channel();
        batch.submit(request, Box::new(move |e| tx.send(e).is_ok()));
        while batch.step().unwrap() {}
        rx.try_iter().collect::<Vec<_>>()
    };
    let (mut warm, mut cold) = (open(), open());
    let (mut warm, mut cold) = (
        Batch::new(&mut warm, Box::new(Fair)),
        Batch::new(&mut cold, Box::new(Fair)),
    );
    warm.reuse();
    warm.budget(2);
    cold.budget(2);
    for turn in 0..3 {
        let request = || Request {
            visual: Some(image.clone()),
            ..req(&prompt, 3)
        };
        let reused = answer(&mut warm, request());
        let fresh = answer(&mut cold, request());
        let got = collect_ids(&reused);
        assert_eq!(got.len(), 3);
        assert_eq!(got, collect_ids(&fresh));
        if turn > 0 {
            assert!(reused.iter().any(|e| matches!(e, Event::Kept(n) if *n > 6)));
        }
        prompt.extend(got);
        prompt.extend([9, 10]);
    }
}
