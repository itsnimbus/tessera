//! `/v1/images/generations` over `GenerateImage`, as base64 PNGs.

use crate::http::Response;
use crate::wire::{self, Images, Refusal, bad, refuse};
use crate::{Slot, reply};
use serde_json::{Value, json};
use tessera_tasks::api::{Sizes, fresh};
use tessera_tasks::png;

/// The most pictures one request may ask for.
const MOST: usize = 10;

const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Encodes full 3-byte input chunks into 4-byte ASCII chunks.
fn encode_scalar(in_chunks: &[[u8; 3]], out_chunks: &mut [[u8; 4]]) {
    for (g, slot) in in_chunks.iter().zip(out_chunks) {
        let n = u32::from(g[0]) << 16 | u32::from(g[1]) << 8 | u32::from(g[2]);
        slot[0] = ALPHABET[(n >> 18) as usize];
        slot[1] = ALPHABET[((n >> 12) & 63) as usize];
        slot[2] = ALPHABET[((n >> 6) & 63) as usize];
        slot[3] = ALPHABET[(n & 63) as usize];
    }
}

/// Encodes 48-byte blocks via NEON `vld3`/`vtbl4`/`vst4`.
#[cfg(target_arch = "aarch64")]
fn encode_neon(src: &[u8], dst: &mut [u8]) -> usize {
    use std::arch::aarch64::{
        uint8x16x4_t, vandq_u8, vdupq_n_u8, vld1q_u8, vld3q_u8, vorrq_u8, vqtbl4q_u8, vshlq_n_u8,
        vshrq_n_u8, vst4q_u8,
    };
    let blocks = src.len() / 48;
    if blocks == 0 {
        return 0;
    }
    // NEON reads `blocks * 48` and writes `blocks * 64` bytes.
    unsafe {
        let tbl = uint8x16x4_t(
            vld1q_u8(ALPHABET.as_ptr()),
            vld1q_u8(ALPHABET.as_ptr().add(16)),
            vld1q_u8(ALPHABET.as_ptr().add(32)),
            vld1q_u8(ALPHABET.as_ptr().add(48)),
        );
        let mask63 = vdupq_n_u8(63);
        let mut s = src.as_ptr();
        let mut d = dst.as_mut_ptr();
        for _ in 0..blocks {
            let in3 = vld3q_u8(s);
            let i0 = vshrq_n_u8::<2>(in3.0);
            let i1 = vandq_u8(
                vorrq_u8(vshlq_n_u8::<4>(in3.0), vshrq_n_u8::<4>(in3.1)),
                mask63,
            );
            let i2 = vandq_u8(
                vorrq_u8(vshlq_n_u8::<2>(in3.1), vshrq_n_u8::<6>(in3.2)),
                mask63,
            );
            let i3 = vandq_u8(in3.2, mask63);
            let out4 = uint8x16x4_t(
                vqtbl4q_u8(tbl, i0),
                vqtbl4q_u8(tbl, i1),
                vqtbl4q_u8(tbl, i2),
                vqtbl4q_u8(tbl, i3),
            );
            vst4q_u8(d, out4);
            s = s.add(48);
            d = d.add(64);
        }
    }
    blocks * 48
}

/// Standard base64 with padding.
pub fn base64(bytes: &[u8]) -> String {
    let out_len = bytes.len().div_ceil(3) * 4;
    let mut out = vec![0u8; out_len];
    #[cfg(target_arch = "aarch64")]
    let done = encode_neon(bytes, &mut out);
    #[cfg(not(target_arch = "aarch64"))]
    let done = 0;
    let (in_chunks, rem) = bytes[done..].as_chunks::<3>();
    let out_pos = (done / 3) * 4;
    let (out_chunks, _) = out[out_pos..].as_chunks_mut::<4>();
    encode_scalar(in_chunks, out_chunks);
    let tail_pos = out_pos + in_chunks.len() * 4;
    match rem {
        [b0] => {
            let n = u32::from(*b0) << 16;
            out[tail_pos] = ALPHABET[(n >> 18) as usize];
            out[tail_pos + 1] = ALPHABET[((n >> 12) & 63) as usize];
            out[tail_pos + 2] = b'=';
            out[tail_pos + 3] = b'=';
        }
        [b0, b1] => {
            let n = u32::from(*b0) << 16 | u32::from(*b1) << 8;
            out[tail_pos] = ALPHABET[(n >> 18) as usize];
            out[tail_pos + 1] = ALPHABET[((n >> 12) & 63) as usize];
            out[tail_pos + 2] = ALPHABET[((n >> 6) & 63) as usize];
            out[tail_pos + 3] = b'=';
        }
        _ => {}
    }
    // Every byte comes from ASCII `ALPHABET` or `b'='`.
    unsafe { String::from_utf8_unchecked(out) }
}

/// The side a square `size` ("WxH") asks for.
fn side(size: Option<&str>, s: Sizes) -> Result<usize, Refusal> {
    let Some(size) = size else {
        return Ok(s.default);
    };
    let wrong = || {
        bad(
            format!(
                "`size` must be square, a multiple of {} up to {}",
                s.step, s.largest
            ),
            "size",
        )
    };
    let (w, h) = size.split_once('x').ok_or_else(wrong)?;
    let (w, h): (usize, usize) = (
        w.parse().map_err(|_| wrong())?,
        h.parse().map_err(|_| wrong())?,
    );
    match w == h {
        true => s.square(w).map_err(|_| wrong()),
        false => Err(wrong()),
    }
}

crate::endpoint!("POST", "/v1/images/generations", "tessera:image_requests_total", "Requests to /v1/images/generations." => |ctx| generations(ctx.slot, &ctx.request.body));

pub(crate) fn generations(slot: &Slot, body: &[u8]) -> Response {
    reply(slot, |m| {
        let paint = m
            .image
            .as_ref()
            .ok_or_else(|| refuse(404, "the model does not paint pictures", None))?;
        let r: Images = wire::parse(m, body)?;
        let n = r.n.unwrap_or(1);
        if n == 0 || n > MOST {
            return Err(bad(format!("`n` must be 1 to {MOST}"), "n"));
        }
        if r.response_format
            .as_deref()
            .is_some_and(|f| f != "b64_json")
        {
            return Err(bad("`b64_json` is the supported format", "response_format"));
        }
        let size = side(r.size.as_deref(), paint.sizes())?;
        let seed = r.seed.unwrap_or_else(fresh);
        let images = paint
            .generate(&r.prompt, n, seed, size)
            .map_err(|e| refuse(500, e.to_string(), None))?;
        let data: Vec<Value> = (images.iter())
            .map(|i| json!({"b64_json": base64(&png::encode(i))}))
            .collect();
        Ok(json!({"created": wire::now(), "data": data}))
    })
}

/// One OpenAI `image_url` object inside a chat content array.
#[derive(serde::Deserialize)]
pub(crate) struct ChatImageUrl {
    pub(crate) url: String,
    #[serde(flatten)]
    pub(crate) extra: std::collections::BTreeMap<String, serde_json::Value>,
}

/// One typed part inside an OpenAI chat message `content` array.
#[derive(serde::Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(crate) enum ChatPart {
    Text {
        text: String,
        #[serde(flatten)]
        extra: std::collections::BTreeMap<String, serde_json::Value>,
    },
    ImageUrl {
        image_url: ChatImageUrl,
        #[serde(flatten)]
        extra: std::collections::BTreeMap<String, serde_json::Value>,
    },
}

pub(crate) type DecodedParts = (
    Option<String>,
    Option<Vec<tessera_chat::MessagePart>>,
    Vec<Vec<u8>>,
);

/// Decodes OpenAI chat `content` parts into text or multimodal parts.
pub(crate) fn decode_chat_parts(parts: Vec<ChatPart>) -> Result<DecodedParts, crate::Refusal> {
    let has_img = parts.iter().any(|p| matches!(p, ChatPart::ImageUrl { .. }));
    if !has_img {
        let text: String = parts
            .into_iter()
            .map(|p| match p {
                ChatPart::Text { text, .. } => text,
                ChatPart::ImageUrl { .. } => String::new(),
            })
            .collect();
        return Ok((Some(text), None, Vec::new()));
    }
    let mut out_parts = Vec::with_capacity(parts.len());
    let mut images = Vec::new();
    for part in parts {
        match part {
            ChatPart::Text { text, .. } => {
                out_parts.push(tessera_chat::MessagePart::Text { text });
            }
            ChatPart::ImageUrl { image_url, .. } => {
                let bytes = tessera_tasks::vision::decode_uri(&image_url.url)
                    .map_err(|e| crate::bad(e.to_string(), "messages"))?;
                images.push(bytes);
                out_parts.push(tessera_chat::MessagePart::ImageUrl {});
            }
        }
    }
    Ok((None, Some(out_parts), images))
}

impl ChatPart {
    pub(crate) fn extra_paths(&self, base: &str, out: &mut Vec<String>) {
        let push = |prefix: &str,
                    bag: &std::collections::BTreeMap<String, serde_json::Value>,
                    out: &mut Vec<String>| {
            for k in bag.keys() {
                out.push(format!("{prefix}.{k}"));
            }
        };
        match self {
            Self::Text { extra, .. } => push(base, extra, out),
            Self::ImageUrl { image_url, extra } => {
                push(base, extra, out);
                push(&format!("{base}.image_url"), &image_url.extra, out);
            }
        }
    }
}
