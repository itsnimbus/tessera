//! exlr8 matrix formats: records and their decoders.

use super::pack::{e4m3_lut, fp8_row_bf16, pack_blocks, pack_turned};
use super::qheal::View;
use crate::file::{Error, File};
use crate::offer::narrow;
use std::ops::Range;
use tessera_engine::storage::Form;
use tessera_engine::trellis::{self, Codebook};
use tessera_engine::{F16, block};

/// Record field 0: how the matrix is stored.
pub(crate) const TRELLIS: i64 = 1;
pub(crate) const INT4: i64 = 2;
pub(crate) const MXFP8: i64 = 3;
pub(crate) const FP8_BLOCK: i64 = 4;
pub(crate) const FP8_ROW: i64 = 5;
pub(crate) const BF16: i64 = 6;
pub(crate) const FP32: i64 = 7;
pub(crate) const ROWS: i64 = 9;
pub(crate) const INT2: i64 = 10;

/// A matrix's record: format, shape, trellis width, sharded side.
pub(crate) struct Record {
    pub(crate) format: i64,
    pub(crate) out: usize,
    pub(crate) inp: usize,
    pub(crate) k: u32,
    pub(crate) side: i64,
}

pub(crate) fn record(f: View<'_>, name: &str) -> Result<Record, Error> {
    let key = format!("{name}.record");
    let Some(dtype) = f.dtype(&key) else {
        return Err(Error::Missing(key));
    };
    if dtype != "I64" {
        return Err(Error::Format(format!("{key}: expected I64, got {dtype}")));
    }
    let Some(shape) = f.shape(&key) else {
        return Err(Error::Missing(key));
    };
    let bytes = f.bytes(&key)?;
    let (chunks, rem) = bytes.as_chunks::<8>();
    if shape.len() != 1 || shape[0] != chunks.len() || !rem.is_empty() || chunks.len() < 5 {
        return Err(Error::Format(format!(
            "{key}: malformed record {shape:?} ({} bytes)",
            bytes.len()
        )));
    }
    let field = |i: usize| i64::from_le_bytes(chunks[i]);
    let out = usize::try_from(field(1))
        .map_err(|_| Error::Format(format!("{key}: invalid out {}", field(1))))?;
    let inp = usize::try_from(field(2))
        .map_err(|_| Error::Format(format!("{key}: invalid in {}", field(2))))?;
    let k = u32::try_from(field(3))
        .map_err(|_| Error::Format(format!("{key}: invalid width {}", field(3))))?;
    let side = field(4);
    if !(0..=2).contains(&side) {
        return Err(Error::Format(format!("{key}: invalid side {side}")));
    }
    Ok(Record {
        format: field(0),
        out,
        inp,
        k,
        side,
    })
}

pub(crate) fn halves(f: View<'_>, name: &str) -> Result<Vec<f32>, Error> {
    Ok(F16::floats(&f.bytes(name)?))
}

/// Tensor `stem` in a known codebook, and that codebook.
pub(crate) fn coded(f: View<'_>, stem: &str) -> Result<(String, Codebook), Error> {
    for book in Codebook::ALL {
        let tensor = format!("{stem}{}", book.suffix());
        if f.shape(&tensor).is_some() {
            return Ok((tensor, book));
        }
    }
    Err(Error::Missing(format!("{stem} in a known codebook")))
}

/// Row trellis `name`, each value through `each`.
pub(crate) fn rows<T: Clone + Send>(
    f: View<'_>,
    name: &str,
    r: &Record,
    each: impl Fn(&f32) -> T + Sync,
) -> Result<Vec<T>, Error> {
    let (tensor, book) = coded(f, &format!("{name}.rows"))?;
    let side = |s: &str| halves(f, &format!("{name}.{s}"));
    let (suh, svh) = (side("suh")?, side("svh")?);
    let bad = || Error::DType(format!("{name}: unreadable K{} {book:?} rows", r.k));
    trellis::rows(r.k, book, &f.bytes(&tensor)?, [&suh, &svh], each).ok_or_else(bad)
}

/// Trellis matrix `name` packed: a header, then its entries.
fn packed(f: View<'_>, name: &str, r: &Record) -> Result<Vec<u8>, Error> {
    let tensor = coded(f, &format!("{name}.trellis"))?.0;
    let len = f.byte_len(&tensor)? as usize;
    let mut out = trellis::alloc_packed(r.inp, r.out, r.side as u32, len);
    f.read_into(&tensor, 0, &mut out[trellis::HEAD..])?;
    Ok(out)
}

/// Trellis matrix `name` as f32 `[out][in]`, before its rotations.
fn decoded(f: View<'_>, name: &str, r: &Record) -> Result<Vec<f32>, Error> {
    let book = coded(f, &format!("{name}.trellis"))?.1;
    let form = trellis::form_for(r.k, book)
        .ok_or_else(|| Error::DType(format!("{name}: K{} {book:?}", r.k)))?;
    let bytes = packed(f, name, r)?;
    Ok(form.unpack_all(&bytes))
}

/// Matrix `name` as f32 `[out][in]`, decoded by its record.
pub(crate) fn matrix(f: View<'_>, name: &str) -> Result<Vec<f32>, Error> {
    let r = record(f, name)?;
    match r.format {
        TRELLIS => {
            let suh = halves(f, &format!("{name}.suh"))?;
            let svh = halves(f, &format!("{name}.svh"))?;
            let t = decoded(f, name, &r)?;
            Ok(trellis::rotated(&t, r.inp, r.out, &suh, &svh))
        }
        other => plain(f, name, &r, other),
    }
}

/// Packed codes of `name`, or `rows` as `(first, count)`.
pub(crate) fn codes_packed(
    f: View<'_>,
    name: &str,
    rows: Option<(usize, usize)>,
) -> Result<Vec<u8>, Error> {
    let r = record(f, name)?;
    if r.format != TRELLIS {
        let what = format!("{name} is in exlr8 format {}, not trellis", r.format);
        return Err(Error::DType(what));
    }
    let Some((first, count)) = rows else {
        return packed(f, name, &r);
    };
    // Output-side entries are 128 rows: a range is whole entries.
    let entry = r.inp * 128 * r.k as usize / 8;
    if r.side == trellis::INPUT_SIDE as i64 || first % 128 != 0 || count % 128 != 0 {
        return Err(Error::DType(format!(
            "{name}: rows {first}.. are not whole entries"
        )));
    }
    let tensor = coded(f, &format!("{name}.trellis"))?.0;
    let at = (first / 128 * entry) as u64;
    let take = count / 128 * entry;
    let mut out = trellis::alloc_packed(r.inp, count, r.side as u32, take);
    f.read_into(&tensor, at, &mut out[trellis::HEAD..])?;
    Ok(out)
}

/// Matrix `name` as f32 `[out][in]` before rotations, with overrides.
pub(crate) fn codes(f: View<'_>, name: &str) -> Result<Vec<f32>, Error> {
    let r = record(f, name)?;
    match r.format {
        TRELLIS => decoded(f, name, &r),
        other => plain(f, name, &r, other),
    }
}

/// A trellis matrix as a rotated file, rotations after codes.
pub(crate) fn turned(
    f: View<'_>,
    name: &str,
    rows: Option<(usize, usize)>,
) -> Result<Vec<u8>, Error> {
    let r = record(f, name)?;
    if r.format != TRELLIS {
        let what = format!("{name} is in exlr8 format {}, not trellis", r.format);
        return Err(Error::DType(what));
    }
    pack_turned(f, name, r.out, r.inp, r.k, r.side, rows)
}

/// The block form a format's planes join into.
pub(crate) fn block_form(format: i64) -> Option<&'static dyn Form> {
    match format {
        INT4 => Some(&block::INT4_G32),
        INT2 => Some(&block::INT2_G32),
        MXFP8 => Some(&block::MXFP8),
        _ => None,
    }
}

/// Rows `first..first + count` of a block form matrix.
pub(crate) fn blocks(
    f: View<'_>,
    name: &str,
    r: &Record,
    (first, count): (usize, usize),
) -> Result<Vec<u8>, Error> {
    let (scale_part, code_part, scale_bytes, code_bytes) = match r.format {
        INT4 => ("s4", "q4", 2, 16),
        INT2 => ("s2", "q2", 2, 8),
        _ => ("e8m0", "fp8", 1, 32),
    };
    if !r.inp.is_multiple_of(32) || first + count > r.out {
        return Err(Error::DType(format!("{name}: {count} rows of {}", r.inp)));
    }
    if count == 0 || r.inp == 0 {
        return Ok(Vec::new());
    }
    let grouped = r.format == INT4 && r.side == trellis::INPUT_SIDE as i64;
    let groups = r.inp / 32;
    let (scales, codes, base_first) = if grouped {
        (
            f.bytes(&format!("{name}.{scale_part}"))?,
            f.bytes(&format!("{name}.{code_part}"))?,
            first,
        )
    } else {
        (
            f.bytes_at(
                &format!("{name}.{scale_part}"),
                (first * groups * scale_bytes) as u64,
                Some((count * groups * scale_bytes) as u64),
            )?,
            f.bytes_at(
                &format!("{name}.{code_part}"),
                (first * groups * code_bytes) as u64,
                Some((count * groups * code_bytes) as u64),
            )?,
            0,
        )
    };
    Ok(pack_blocks(
        &scales,
        &codes,
        r.out,
        groups,
        scale_bytes,
        code_bytes,
        grouped,
        (base_first, count),
    ))
}

/// A matrix in a format other than trellis, as `[out][in]`.
pub(crate) fn plain(f: View<'_>, name: &str, r: &Record, format: i64) -> Result<Vec<f32>, Error> {
    let inp = r.inp;
    let fp8 = || f.bytes(&format!("{name}.fp8"));
    if let Some(form) = block_form(format) {
        return Ok(form.unpack_all(&blocks(f, name, r, (0, r.out))?));
    }
    let lut = e4m3_lut();
    match format {
        FP8_ROW => {
            let scale = f.floats(&format!("{name}.scale"))?;
            let row = |(i, c): (usize, &u8)| lut[*c as usize] * scale[i / inp];
            Ok(fp8()?.iter().enumerate().map(row).collect())
        }
        FP8_BLOCK => {
            let scale = f.floats(&format!("{name}.scale"))?;
            let at = |i: usize| scale[i / inp / 128 * inp.div_ceil(128) + i % inp / 128];
            let value = |(i, c): (usize, &u8)| lut[*c as usize] * at(i);
            Ok(fp8()?.iter().enumerate().map(value).collect())
        }
        BF16 => f.floats(&format!("{name}.bf16")),
        FP32 => f.floats(&format!("{name}.fp32")),
        ROWS => rows(f, name, r, |x| *x),
        other => Err(Error::DType(format!("{name} is in exlr8 format {other}"))),
    }
}

/// Element range of rows `(first, count)`, clamped to `len`.
pub(crate) fn bounds(len: usize, rows: Option<(usize, usize)>, width: usize) -> Range<usize> {
    let Some((first, count)) = rows else {
        return 0..len;
    };
    let end = ((first + count) * width).min(len);
    (first * width).min(end)..end
}

/// Packed bytes of dense tensor `local`, or `range` rows.
pub(crate) fn packed_dense(
    f: View<'_>,
    local: &str,
    range: Option<(usize, usize)>,
) -> Result<Vec<u8>, Error> {
    let matrix = local
        .strip_suffix(".codes")
        .or(local.strip_suffix(".weight"))
        .unwrap_or(local);
    let whole = local.ends_with(".weight");
    match record(f, matrix) {
        Ok(r) => {
            f.verify_matrix(matrix)?;
            match r.format {
                fmt if block_form(fmt).is_some() => {
                    blocks(f, matrix, &r, range.unwrap_or((0, r.out)))
                }
                BF16 | FP32 => {
                    let (ext, width) = if r.format == BF16 {
                        ("bf16", 2u64)
                    } else {
                        ("fp32", 4u64)
                    };
                    let tensor = format!("{matrix}.{ext}");
                    match range {
                        Some((first, count)) => {
                            let stride = width * r.inp as u64;
                            f.bytes_at(&tensor, first as u64 * stride, Some(count as u64 * stride))
                        }
                        None => f.bytes(&tensor),
                    }
                }
                ROWS => {
                    let mut all = rows(f, matrix, &r, narrow)?;
                    let keep = bounds(all.len(), range, r.inp);
                    all.truncate(keep.end);
                    all.drain(..keep.start);
                    Ok(all.into_flattened())
                }
                FP8_ROW => fp8_row_bf16(f, matrix, r.out, r.inp, range.unwrap_or((0, r.out))),
                FP8_BLOCK => {
                    let floats = plain(f, matrix, &r, r.format)?;
                    Ok(span(&floats, range, r.inp)
                        .iter()
                        .flat_map(narrow)
                        .collect())
                }
                TRELLIS if whole => turned(f, matrix, range),
                _ => codes_packed(f, matrix, range),
            }
        }
        Err(e) => {
            if f.is_half(local) {
                return match range {
                    Some(r) => f.packed_rows(local, r),
                    None => f.bytes(local),
                };
            }
            Err(e)
        }
    }
}

/// Rows `first..first + count` of `all`, each `width` long.
pub(crate) fn span<T>(all: &[T], rows: Option<(usize, usize)>, width: usize) -> &[T] {
    &all[bounds(all.len(), rows, width)]
}

const XXH_P1: u64 = 0x9E37_79B1_85EB_CA87;
const XXH_P2: u64 = 0xC2B2_AE3D_27D4_EB4F;
const XXH_P3: u64 = 0x1656_67B1_9E37_79F9;
const XXH_P4: u64 = 0x85EB_CA77_C2B2_AE63;
const XXH_P5: u64 = 0x27D4_EB2F_1656_67C5;

fn xxh_round(acc: u64, lane: u64) -> u64 {
    acc.wrapping_add(lane.wrapping_mul(XXH_P2))
        .rotate_left(31)
        .wrapping_mul(XXH_P1)
}

fn xxh_merge(acc: u64, val: u64) -> u64 {
    (acc ^ xxh_round(0, val))
        .wrapping_mul(XXH_P1)
        .wrapping_add(XXH_P4)
}

/// Streaming xxHash64 hasher with seed 0.
pub(crate) struct Xxh64 {
    v: [u64; 4],
    total: u64,
    buf: [u8; 32],
    fill: usize,
}

impl Xxh64 {
    pub(crate) fn new() -> Self {
        Self {
            v: [
                XXH_P1.wrapping_add(XXH_P2),
                XXH_P2,
                0,
                0u64.wrapping_sub(XXH_P1),
            ],
            total: 0,
            buf: [0; 32],
            fill: 0,
        }
    }

    fn stripe(&mut self, block: &[u8; 32]) {
        for (slot, chunk) in self.v.iter_mut().zip(block.as_chunks::<8>().0) {
            *slot = xxh_round(*slot, u64::from_le_bytes(*chunk));
        }
    }

    pub(crate) fn update(&mut self, mut data: &[u8]) {
        self.total = self.total.wrapping_add(data.len() as u64);
        if self.fill > 0 {
            let need = 32 - self.fill;
            if data.len() < need {
                self.buf[self.fill..self.fill + data.len()].copy_from_slice(data);
                self.fill += data.len();
                return;
            }
            self.buf[self.fill..].copy_from_slice(&data[..need]);
            let block = self.buf;
            self.stripe(&block);
            data = &data[need..];
            self.fill = 0;
        }
        let (blocks, rest) = data.as_chunks::<32>();
        for block in blocks {
            self.stripe(block);
        }
        self.buf[..rest.len()].copy_from_slice(rest);
        self.fill = rest.len();
    }

    pub(crate) fn finish(&self) -> u64 {
        let mut h = if self.total >= 32 {
            let mut acc = self.v[0]
                .rotate_left(1)
                .wrapping_add(self.v[1].rotate_left(7))
                .wrapping_add(self.v[2].rotate_left(12))
                .wrapping_add(self.v[3].rotate_left(18));
            for v in self.v {
                acc = xxh_merge(acc, v);
            }
            acc
        } else {
            XXH_P5
        };
        h = h.wrapping_add(self.total);
        let mut rem = &self.buf[..self.fill];
        while let Some((head, tail)) = rem.split_at_checked(8) {
            let k = u64::from_le_bytes(head.try_into().expect("8 bytes"));
            h ^= xxh_round(0, k);
            h = h.rotate_left(27).wrapping_mul(XXH_P1).wrapping_add(XXH_P4);
            rem = tail;
        }
        if let Some((head, tail)) = rem.split_at_checked(4) {
            let k = u64::from(u32::from_le_bytes(head.try_into().expect("4 bytes")));
            h ^= k.wrapping_mul(XXH_P1);
            h = h.rotate_left(23).wrapping_mul(XXH_P2).wrapping_add(XXH_P3);
            rem = tail;
        }
        for &b in rem {
            h ^= u64::from(b).wrapping_mul(XXH_P5);
            h = h.rotate_left(11).wrapping_mul(XXH_P1);
        }
        h ^= h >> 33;
        h = h.wrapping_mul(XXH_P2);
        h ^= h >> 29;
        h = h.wrapping_mul(XXH_P3);
        h ^ (h >> 32)
    }
}

/// Reads and validates a `U64` checksum tensor of `want_shape`.
pub(crate) fn read_checksums(
    file: &File,
    name: &str,
    want_shape: &[usize],
) -> Result<Vec<u64>, Error> {
    let Some(dtype) = file.dtype(name) else {
        return Err(Error::Format(format!("missing base checksum {name}")));
    };
    if dtype != "U64" {
        return Err(Error::Format(format!("{name}: expected U64, got {dtype}")));
    }
    if file.shape(name) != Some(want_shape) {
        return Err(Error::Format(format!(
            "{name}: expected shape {want_shape:?}, got {:?}",
            file.shape(name)
        )));
    }
    let bytes = file.bytes(name)?;
    let elems: usize = want_shape.iter().product();
    if bytes.len() != elems * 8 {
        return Err(Error::Format(format!("{name}: wrong byte length")));
    }
    Ok(bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| u64::from_le_bytes(*b))
        .collect())
}

fn slice_dim0(file: &File, name: &str, r0: usize, r1: usize) -> Result<Vec<u8>, Error> {
    let Some(shape) = file.shape(name) else {
        return Err(Error::Missing(name.into()));
    };
    let Some(&dim0) = shape.first() else {
        return Err(Error::Format(format!("{name}: scalar tensor")));
    };
    let total = file.byte_len(name)?;
    if dim0 == 0 || !total.is_multiple_of(dim0 as u64) {
        return Err(Error::Format(format!("{name}: bad shape {shape:?}")));
    }
    if r0 >= dim0 {
        return Err(Error::Format(format!("{name}: row {r0} past {dim0}")));
    }
    let stride = total / dim0 as u64;
    let end = r1.min(dim0);
    file.bytes_at(name, r0 as u64 * stride, Some((end - r0) as u64 * stride))
}

fn check_sum(label: &str, block: usize, got: u64, want: u64) -> Result<(), Error> {
    if got != want {
        return Err(Error::Format(format!(
            "{label} block {block}: base checksum {got:#x} != {want:#x}"
        )));
    }
    Ok(())
}

fn hash_blocks(
    base: &File,
    label: &str,
    parts: [(&str, usize); 2],
    tail: &[u8],
    want: &[u64],
) -> Result<(), Error> {
    let [(a, sa), (b, sb)] = parts;
    for (idx, &exp) in want.iter().enumerate() {
        let mut h = Xxh64::new();
        h.update(&slice_dim0(base, a, sa * idx, sa * (idx + 1))?);
        h.update(&slice_dim0(base, b, sb * idx, sb * (idx + 1))?);
        if !tail.is_empty() {
            h.update(tail);
        }
        check_sum(label, idx, h.finish(), exp)?;
    }
    Ok(())
}

/// Verifies stored base dense checksums before applying overrides.
pub(crate) fn verify_dense(base: &File, shard: &str, stem: &str) -> Result<(), Error> {
    let rec = record(View::plain(base), stem)?;
    let label = format!("{shard}:{stem}");
    if rec.out == 0 || rec.inp == 0 {
        return Err(Error::Format(format!("{label}: empty matrix")));
    }
    let is_int8 = rec.format == 0 && base.shape(&format!("{stem}.q8")).is_some();
    let in_side = rec.side == trellis::INPUT_SIDE as i64
        || (is_int8
            && base
                .shape(&format!("{stem}.q8"))
                .is_some_and(|s| s.len() == 3));
    if in_side && matches!(rec.format, MXFP8 | FP8_BLOCK | FP8_ROW | BF16 | FP32 | ROWS) {
        return Err(Error::Format(format!(
            "{label}: invalid side=IN for format {}",
            rec.format
        )));
    }
    let dim = if in_side { rec.inp } else { rec.out };
    let want = read_checksums(base, &format!("{stem}.checksum"), &[dim.div_ceil(128)])?;
    let step = if in_side { 1 } else { 128 };
    match rec.format {
        TRELLIS => {
            let codes = coded(View::plain(base), &format!("{stem}.trellis"))?.0;
            let (own_s, other_s) = if in_side {
                ("suh", "svh")
            } else {
                ("svh", "suh")
            };
            let own = format!("{stem}.{own_s}");
            let other = base.bytes(&format!("{stem}.{other_s}"))?;
            hash_blocks(base, &label, [(&codes, 1), (&own, 128)], &other, &want)?;
        }
        ROWS => {
            let codes = coded(View::plain(base), &format!("{stem}.rows"))?.0;
            let svh = format!("{stem}.svh");
            let suh = base.bytes(&format!("{stem}.suh"))?;
            hash_blocks(base, &label, [(&codes, 128), (&svh, 128)], &suh, &want)?;
        }
        INT4 => {
            let (q, s) = (format!("{stem}.q4"), format!("{stem}.s4"));
            hash_blocks(base, &label, [(&q, step), (&s, step)], &[], &want)?;
        }
        MXFP8 => {
            let (q, s) = (format!("{stem}.fp8"), format!("{stem}.e8m0"));
            hash_blocks(base, &label, [(&q, 128), (&s, 128)], &[], &want)?;
        }
        FP8_ROW => {
            let (q, s) = (format!("{stem}.fp8"), format!("{stem}.scale"));
            hash_blocks(base, &label, [(&q, 128), (&s, 128)], &[], &want)?;
        }
        FP8_BLOCK => {
            let (q, s) = (format!("{stem}.fp8"), format!("{stem}.scale"));
            hash_blocks(base, &label, [(&q, 128), (&s, 1)], &[], &want)?;
        }
        8 => {
            let (q, s) = (format!("{stem}.fp8"), format!("{stem}.e8m0"));
            let (sq, ss) = if in_side { (1, 1) } else { (128, 4) };
            hash_blocks(base, &label, [(&q, sq), (&s, ss)], &[], &want)?;
        }
        BF16 | FP32 => {
            let ext = if rec.format == BF16 { "bf16" } else { "fp32" };
            let data = format!("{stem}.{ext}");
            for (idx, &exp) in want.iter().enumerate() {
                let mut h = Xxh64::new();
                h.update(&slice_dim0(base, &data, 128 * idx, 128 * (idx + 1))?);
                check_sum(&label, idx, h.finish(), exp)?;
            }
        }
        0 if is_int8 => {
            let (q, s) = (format!("{stem}.q8"), format!("{stem}.s8"));
            hash_blocks(base, &label, [(&q, step), (&s, step)], &[], &want)?;
        }
        other => {
            return Err(Error::Format(format!(
                "{label}: unsupported checksum format {other}"
            )));
        }
    }
    Ok(())
}
