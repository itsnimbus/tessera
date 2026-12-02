use crate::{Backend, Options, flatten};
use tessera_codegen::block::{LoadCode, LoadScale};
use tessera_codegen::prelude::*;
use tessera_codegen::trellis::{LoadBook, book};
use tessera_codegen::{Precision, form::F32_FORM};
use tessera_gpukit::backend::{OnGpu, dispatch, picked};
use tessera_gpukit::device::{Device, DeviceBuffer, cached_context};
use tessera_gpukit::launch::{KernelArgs, Launch};
use tessera_graph::{E2M1, E4M3, E8M0, F16};
use tessera_host::exec::{self, ArgVal, Grid};
use tessera_mem::block::{Code, Crumb, I8, Nibble, Scale};
use tessera_mem::trellis::{Codebook, form_for_half, packed};

/// Lanes the tests run with.
const LANES: usize = 32;

const MUL1_SCALE: f32 = 1774.0 / 262_144.0;

const HAND: &str = r#"#include <tessera/1/core>
#include <tessera/1/trellis>

using namespace tessera;

// pmcgx, mcg, mul1, and pmul1x-f16 integer pairs.
extern "C" __global__ void trellis_states(u32* out) {
    u32 s = blockIdx.x * blockDim.x + threadIdx.x;
    out[s] = trellis::decode_pmcgx(s);
    out[1179648u + s] = trellis::decode_pmul1x_f16_int_f16x2(s);
    if (s < 65536u) {
        out[1048576u + s] = trellis::decode_pair<trellis::BOOK_MCG>(s, 65535u - s);
        out[1114112u + s] = trellis::decode_pair<trellis::BOOK_MUL1>(s, 65535u - s);
    }
}
"#;
/// pmcgx, mcg, mul1, and pmul1x-f16 pairs.
const WORDS: usize = 2 * (1 << 20) + 2 * (1 << 16);

const K2_WORD: &str = r#"#include <tessera/1/core>
#include <tessera/1/trellis>

using namespace tessera;

template <u32 K2, u32 BOOK>
TESSERA_FN void run_tile(const u32* tile, float* out) {
    u32 lane = threadIdx.x;
    auto wm = trellis::map_word_pair<K2>(lane);
    u32 frag[4];
    trellis::decode_tile_k2<K2, BOOK>(tile, wm, frag);
    float s = trellis::book_scale<BOOK>();
    u32 c0 = lane >> 2u, r0 = (lane & 3u) * 2u;
    const u32 cols[4] = {c0, c0 + 8u, c0, c0 + 8u};
    const u32 rows[4] = {r0, r0, r0 + 8u, r0 + 8u};
    for (u32 q = 0u; q < 4u; q++) {
        u32 base = cols[q] * 16u + rows[q];
        out[base] = trellis::half_to_f32(frag[q] & 0xFFFFu) * s;
        out[base + 1u] = trellis::half_to_f32(frag[q] >> 16u) * s;
    }
}

// Decodes 5 half/pair tiles and checks form_kind decoders (0..32).
extern "C" __global__ void trellis_k2_words(const u32* tiles, float* out, u32* kinds) {
    run_tile<3u, trellis::BOOK_PMCGX>(tiles, out);
    run_tile<5u, trellis::BOOK_PMCGX>(tiles + 12u, out + 256u);
    run_tile<3u, trellis::BOOK_PMUL1X_F16>(tiles + 32u, out + 512u);
    run_tile<4u, trellis::BOOK_PMUL1X_F16>(tiles + 44u, out + 768u);
    run_tile<5u, trellis::BOOK_PMUL1X_F16>(tiles + 60u, out + 1024u);
    u32 fk = threadIdx.x, k = 0x55u, b = 0xAAu, k2 = 0x55u, b2 = 0xAAu;
    u32 ok1 = trellis::from_form_kind(fk, &k, &b) ? 1u : 0u;
    u32 ok2 = trellis::from_form_kind_k2(fk, &k2, &b2) ? 1u : 0u;
    kinds[fk] = (ok1 << 16u) | (k << 8u) | b;
    kinds[32u + fk] = (ok2 << 16u) | (k2 << 8u) | b2;
}
"#;

/// Both weights of each of `n` states.
#[kernel]
fn weights<B: LoadBook>(mut out: BufMut<F32>, n: u32) {
    let s = gid();
    if s < n {
        out[2 * s as u64] = B::weight(s, 0);
        out[2 * s as u64 + 1] = B::weight(s, 1);
    }
}

/// The hand decode's words, on a CUDA device.
struct Hand(String);

impl OnGpu for Hand {
    type Out = Vec<u32>;

    fn on<D: Device + Launch<Kernel = <D as Device>::Kernel>>(self) -> Vec<u32> {
        let ctx = cached_context::<D>().expect("a device");
        let kernel = ctx.compile(&self.0, "trellis_states").expect("compiles");
        let out = DeviceBuffer::alloc(ctx, 4 * WORDS).expect("allocates");
        let mut args = KernelArgs::new();
        args.device_ptr(out.device_ptr());
        let grid = ((1 << 20) / 256, 1, 1);
        ctx.launch(&kernel, grid, (256, 1, 1), 0, &mut args)
            .expect("launches");
        ctx.finish().expect("finishes");
        let mut bytes = vec![0; 4 * WORDS];
        out.read_bytes(&mut bytes).expect("reads");
        let (words, _) = bytes.as_chunks::<4>();
        words.iter().map(|w| u32::from_le_bytes(*w)).collect()
    }
}

/// Every state: kernel text and hand GPU match the host.
#[test]
fn trellis_states_match() {
    let cuda_text = flatten(
        "trellis_states.cu",
        HAND,
        &|_| None,
        &Options::plain(Backend::Cuda),
    )
    .expect("flattens cuda")
    .text;
    let rocm_text = flatten(
        "trellis_states.kernel",
        HAND,
        &|_| None,
        &Options::plain(Backend::Rocm),
    )
    .expect("flattens rocm")
    .text;
    tessera_gpukit::testing::require_gpu();
    let hand = match picked() {
        Some(Backend::Cuda) => dispatch(Some(Backend::Cuda), Hand(cuda_text)).ok(),
        Some(Backend::Rocm) => dispatch(Some(Backend::Rocm), Hand(rocm_text)).ok(),
        _ => None,
    };
    let half = |w: u32, high: bool| f32::from(F16((w >> (16 * u32::from(high))) as u16));
    macro_rules! each_book {
        ($(($b:ident, $name:literal, $suffix:literal, $bits:literal, $pairs:literal,
            $weight:ident),)*) => {$({
            let codebook = Codebook::$b;
            let n = 1u32 << $bits;
            let mut out = vec![0u8; 8 * n as usize];
            let args = [
                ArgVal::Buf { at: 0, skip: 0, form: F32_FORM },
                ArgVal::U32(n),
            ];
            let grid = Grid { groups: n as usize / 4096, threads: 4096 };
            let body = weights_ir::<book::$b>();
            exec::run(&body, &args, &mut [&mut out], grid, LANES, Precision::EXACT);
            let (got, _) = out.as_chunks::<4>();
            for s in 0..n {
                for odd in 0..2 {
                    let want = codebook.weight(s, odd == 1 && $pairs);
                    let kernel = f32::from_le_bytes(got[(2 * s + odd) as usize]);
                    assert_eq!(kernel.to_bits(), want.to_bits(), "{codebook:?} {s:#x} {odd}");
                }
                let Some(words) = &hand else { continue };
                let (at, other, scale) = match codebook {
                    Codebook::Pmcgx => (s as usize, s, 1.0),
                    Codebook::Mcg => (1 << 20 | s as usize, 65535 - s, 1.0),
                    Codebook::Mul1 => ((1 << 20) + (1 << 16) + s as usize, 65535 - s, 1.0),
                    Codebook::Pmul1xF16 => {
                        ((1 << 20) + 2 * (1 << 16) + s as usize, s, MUL1_SCALE)
                    }
                };
                let pair = [codebook.weight(s, false), codebook.weight(other, $pairs)];
                let cuda = [
                    half(words[at], false) * scale,
                    half(words[at], true) * scale,
                ];
                let [cuda, pair] = [cuda, pair].map(|p| p.map(f32::to_bits));
                assert_eq!(cuda, pair, "CUDA {codebook:?} {s:#x}");
            }
        })*};
    }
    tessera_mem::codebooks!(each_book);
}

/// Decoded floats for five half/pair trellis tiles on GPU.
struct K2Words {
    text: String,
    tiles: Vec<u8>,
}

impl OnGpu for K2Words {
    type Out = (Vec<f32>, Vec<u32>);

    fn on<D: Device + Launch<Kernel = <D as Device>::Kernel>>(self) -> Self::Out {
        let ctx = cached_context::<D>().expect("a device");
        let kernel = ctx
            .compile(&self.text, "trellis_k2_words")
            .expect("compiles");
        let inp = DeviceBuffer::alloc(ctx, self.tiles.len()).expect("allocates");
        inp.write_bytes(&self.tiles).expect("writes");
        let out = DeviceBuffer::alloc(ctx, 4 * 5 * 256).expect("allocates");
        let kinds = DeviceBuffer::alloc(ctx, 4 * 64).expect("allocates");
        let mut args = KernelArgs::new();
        args.device_ptr(inp.device_ptr());
        args.device_ptr(out.device_ptr());
        args.device_ptr(kinds.device_ptr());
        ctx.launch(&kernel, (1, 1, 1), (32, 1, 1), 0, &mut args)
            .expect("launches");
        ctx.finish().expect("finishes");
        let mut bytes = vec![0u8; 4 * 5 * 256];
        out.read_bytes(&mut bytes).expect("reads");
        let (words, _) = bytes.as_chunks::<4>();
        let floats = words.iter().map(|w| f32::from_le_bytes(*w)).collect();
        let mut kbytes = vec![0u8; 4 * 64];
        kinds.read_bytes(&mut kbytes).expect("reads");
        let (kwords, _) = kbytes.as_chunks::<4>();
        let kout = kwords.iter().map(|w| u32::from_le_bytes(*w)).collect();
        (floats, kout)
    }
}

/// Half-width and pmul1x-f16 tile decodes match the host bit-for-bit.
#[test]
fn trellis_k2_word_match() {
    let cuda_text = flatten(
        "trellis_k2_words.cu",
        K2_WORD,
        &|_| None,
        &Options::plain(Backend::Cuda),
    )
    .expect("flattens cuda")
    .text;
    let rocm_text = flatten(
        "trellis_k2_words.kernel",
        K2_WORD,
        &|_| None,
        &Options::plain(Backend::Rocm),
    )
    .expect("flattens rocm")
    .text;
    let cases = [
        (3u32, Codebook::Pmcgx),
        (5, Codebook::Pmcgx),
        (3, Codebook::Pmul1xF16),
        (4, Codebook::Pmul1xF16),
        (5, Codebook::Pmul1xF16),
    ];
    let mut tiles = Vec::new();
    let mut want = Vec::new();
    for (k2, book) in cases {
        let tile: Vec<u8> = (0..16 * k2 as usize).map(|j| (37 * j + 11) as u8).collect();
        let form = form_for_half(k2, book).expect("form");
        let buf = packed(16, 16, 1, &tile);
        want.extend(form.unpack_all(&buf));
        tiles.extend_from_slice(&tile);
    }
    tessera_gpukit::testing::require_gpu();
    let got = match picked() {
        Some(Backend::Cuda) => dispatch(
            Some(Backend::Cuda),
            K2Words {
                text: cuda_text,
                tiles,
            },
        )
        .ok(),
        Some(Backend::Rocm) => dispatch(
            Some(Backend::Rocm),
            K2Words {
                text: rocm_text,
                tiles,
            },
        )
        .ok(),
        _ => None,
    };
    let Some((got, kinds)) = got else { return };
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        assert_eq!(g.to_bits(), w.to_bits(), "elem {i}: got={g} want={w}");
    }
    let sentinel = (0x55u32 << 8) | 0xAA;
    for fk in 0u32..32 {
        let want1 = match fk {
            8..=16 => (1 << 16) | ((2 + (fk - 8) % 3) << 8) | ((fk - 8) / 3),
            _ => sentinel,
        };
        let want2 = match fk {
            8..=16 => (1 << 16) | ((2 * (2 + (fk - 8) % 3)) << 8) | ((fk - 8) / 3),
            23..=25 => (1 << 16) | ((2 * (2 + (fk - 23))) << 8) | 3,
            27 => (1 << 16) | (3 << 8) | 2,
            28 => (1 << 16) | (5 << 8) | 2,
            29 => (1 << 16) | (3 << 8) | 3,
            30 => (1 << 16) | (5 << 8) | 3,
            _ => sentinel,
        };
        assert_eq!(kinds[fk as usize], want1, "from_form_kind({fk})");
        assert_eq!(kinds[32 + fk as usize], want2, "from_form_kind_k2({fk})");
    }
}

/// Each code at bit 4 of `s << 4 | 5`.
#[kernel]
fn codes<C: LoadCode>(mut out: BufMut<F32>, n: u32) {
    let s = gid();
    if s < n {
        out[s as u64] = C::field((s << 4) | 5, 4);
    }
}

/// Scale `s`, read from its bytes in `p`.
#[kernel]
fn scales<S: LoadScale>(mut out: BufMut<F32>, p: Buf<U8>, n: u32) {
    let s = gid();
    if s < n {
        let at = p + s as u64 * S::BYTES as u64;
        out[s as u64] = S::load(at);
    }
}

/// `n` floats from `body` on the host, after `bytes`.
fn host_run(body: &tessera_codegen::ir::Body, bytes: &mut [u8], n: u32) -> Vec<u32> {
    let mut out = vec![0u8; 4 * n as usize];
    let mut args = vec![
        ArgVal::Buf {
            at: 0,
            skip: 0,
            form: F32_FORM,
        },
        ArgVal::U32(n),
    ];
    if !bytes.is_empty() {
        args.insert(
            1,
            ArgVal::Buf {
                at: 1,
                skip: 0,
                form: <U8 as Form>::FORM,
            },
        );
    }
    let threads = (n as usize).min(4096);
    let grid = Grid {
        groups: n as usize / threads,
        threads,
    };
    exec::run(
        body,
        &args,
        &mut [&mut out, bytes],
        grid,
        LANES,
        Precision::EXACT,
    );
    let (got, _) = out.as_chunks::<4>();
    got.iter().map(|w| u32::from_le_bytes(*w)).collect()
}

/// Every code and scale word: kernel text matches the host.
#[test]
fn block_reads_match() {
    macro_rules! each_read {
        (scales: $(($s:ident, $repr:ty, $smax:literal, $get:ident)),*;
         codes: $(($c:ident, $bits:literal, $cmax:literal, $field:ident)),*;) => {
            $({
                let n = 1u32 << (8 * <$s as Scale>::BYTES);
                let mut bytes = Vec::new();
                for s in 0..n {
                    bytes.extend_from_slice(&s.to_le_bytes()[..<$s as Scale>::BYTES]);
                }
                let got = host_run(&scales_ir::<$s>(), &mut bytes, n);
                for s in 0..n as usize {
                    let at = s * <$s as Scale>::BYTES;
                    let want = <$s as Scale>::get(&bytes[at..]).to_bits();
                    assert_eq!(got[s], want, "{} {s:#x}", stringify!($s));
                }
            })*
            $({
                let got = host_run(&codes_ir::<$c>(), &mut [], 256);
                for s in 0..256u32 {
                    let want = <$c as Code>::decode((s << 4) | 5, 4).to_bits();
                    assert_eq!(got[s as usize], want, "{} {s:#x}", stringify!($c));
                }
            })*
        };
    }
    tessera_mem::block_reads!(each_read);
}
