//! Reference Qwen Sparse Attention block indexer.

use crate::cpu::{angle, mrope_angle};
use crate::tensor::Error;
use std::cmp::Ordering;
use tessera_graph::Qsa;
use tessera_mem::Tensor;

/// Pools one dimension across `r` rows via 2-band scaled TwoSum.
fn pool_dim(k: &[f32], row0: usize, dim: usize, r: usize, d: usize) -> f32 {
    let up = f32::from_bits(0x5f80_0000);
    let dn = f32::from_bits(0x1f80_0000);
    let (mut h0, mut h1, mut l0, mut l1) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    for o in 0..r {
        let v = k[(row0 + o) * dim + d];
        if v > -1.0 && v < 1.0 {
            let x = v * up;
            let t = l0 + x;
            let bb = t - l0;
            l1 += (l0 - (t - bb)) + (x - bb);
            l0 = t;
        } else {
            let x = v * dn;
            let t = h0 + x;
            if (t.to_bits() & 0x7f80_0000) != 0x7f80_0000 {
                let bb = t - h0;
                h1 += (h0 - (t - bb)) + (x - bb);
            }
            h0 = t;
        }
    }
    let rf = r as f32;
    (h0 / rf + h1 / rf) * up + (l0 / rf + l1 / rf) * dn
}

/// Validates and extracts optional M-RoPE coordinate indices.
fn parse_mrope(
    op: &Qsa,
    mrope: Option<&Tensor>,
    [seqs, keys]: [usize; 2],
) -> Result<Option<(Vec<usize>, usize)>, Error> {
    if op.mrope.is_some() != mrope.is_some() {
        return Err(Error::Mismatch("qsa mrope flag and operand differ".into()));
    }
    match mrope {
        Some(m) => {
            let [ms, mk, axes] = m.shape[..] else {
                return Err(Error::Mismatch("qsa mrope wants rank 3".into()));
            };
            if ms != seqs || mk != keys {
                return Err(Error::Mismatch(
                    "qsa mrope shape does not match keys".into(),
                ));
            }
            Ok(Some((m.indices()?, axes)))
        }
        None => Ok(None),
    }
}

/// Pools, normalizes and rotates one block key into `dst`.
fn one_block_key(
    op: &Qsa,
    k: &[f32],
    kn: &[f32],
    mrope: Option<(&[usize], usize)>,
    [keys, dim]: [usize; 2],
    (s, b): (usize, usize),
    dst: &mut [f32],
) {
    let r = op.compress as usize;
    let rotary = op.rotary as usize;
    let half = rotary / 2;
    let row0 = s * keys + b * r;
    for (d, cell) in dst.iter_mut().enumerate().take(dim) {
        *cell = pool_dim(k, row0, dim, r, d);
    }
    let mut max_abs = 0.0f32;
    for &v in dst.iter() {
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    let scale = if max_abs.is_finite() && (max_abs > 1e10 || (max_abs > 0.0 && max_abs < 1e-10)) {
        max_abs.max(op.eps.sqrt())
    } else {
        1.0
    };
    let mut sq = 0.0f32;
    for &v in dst.iter() {
        let u = if scale == 1.0 { v } else { v / scale };
        sq += u * u;
    }
    let eps_s = if scale == 1.0 {
        op.eps
    } else {
        (op.eps / scale) / scale
    };
    let inv = 1.0 / (sq / dim as f32 + eps_s).sqrt();
    for d in 0..dim {
        let base = if scale == 1.0 { dst[d] } else { dst[d] / scale };
        dst[d] = base * inv * (1.0 + kn[d]);
    }
    let pos = b * r;
    for j in 0..half {
        let ang = match (op.mrope, mrope) {
            (Some(mr), Some((coords, axes))) => {
                let at = (s * keys + pos) * axes;
                mrope_angle(
                    &coords[at..at + axes],
                    j,
                    rotary,
                    op.theta,
                    mr.sections,
                    mr.interleaved,
                )
            }
            _ => angle(pos, j, rotary, op.theta),
        };
        let (sin, cos) = ang.sin_cos();
        let (a, c) = (dst[j], dst[j + half]);
        dst[j] = a * cos - c * sin;
        dst[j + half] = a * sin + c * cos;
    }
}

/// Builds normalized and rotated block keys `[seqs, blocks, dim]`.
fn block_keys(
    op: &Qsa,
    k: &[f32],
    kn: &[f32],
    mrope: Option<(&[usize], usize)>,
    [seqs, keys, dim]: [usize; 3],
) -> Vec<f32> {
    let blocks = keys / op.compress as usize;
    let mut out = vec![0.0f32; seqs * blocks * dim];
    for s in 0..seqs {
        for b in 0..blocks {
            let dst = &mut out[(s * blocks + b) * dim..][..dim];
            one_block_key(op, k, kn, mrope, [keys, dim], (s, b), dst);
        }
    }
    out
}

/// Descending score order, NaN last, ties to lower index.
fn cmp_score(a: &(usize, f32), b: &(usize, f32)) -> Ordering {
    match (a.1.is_nan(), b.1.is_nan()) {
        (true, true) => a.0.cmp(&b.0),
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)),
    }
}

/// Picks token indices for each query row using `key_at(slot, block)`.
fn pick_rows_with(
    op: &Qsa,
    q: &[f32],
    [seqs, keys, heads, dim]: [usize; 4],
    rows: &[(usize, usize)],
    key_at: impl Fn(usize, usize) -> usize,
    bk: &[f32],
) -> Result<Vec<u32>, Error> {
    let r = op.compress as usize;
    let block_topk = (op.budget / op.compress) as usize;
    let picks = op.picks() as usize;
    let blocks = keys / r;
    let mut out = vec![u32::MAX; rows.len() * picks];
    let mut scored = Vec::with_capacity(blocks);
    for (row, &(slot, pos)) in rows.iter().enumerate() {
        if slot >= seqs || pos >= keys {
            let msg = format!("qsa row {row} at slot {slot}, pos {pos} outside ({seqs}, {keys})");
            return Err(Error::Mismatch(msg));
        }
        let dst = &mut out[row * picks..][..picks];
        let complete = (pos + 1) / r;
        if complete <= block_topk {
            for (t, cell) in dst[..=pos].iter_mut().enumerate() {
                *cell = t as u32;
            }
            continue;
        }
        scored.clear();
        for b in 0..complete {
            let kb = &bk[key_at(slot, b)..][..dim];
            let mut sum = 0.0f32;
            for h in 0..heads {
                let qh = &q[(row * heads + h) * dim..][..dim];
                let mut dot = 0.0f32;
                for d in 0..dim {
                    dot += qh[d] * kb[d];
                }
                if dot > 0.0 {
                    sum += dot;
                }
            }
            scored.push((b, sum));
        }
        scored.sort_by(cmp_score);
        for (i, &(b, _)) in scored[..block_topk].iter().enumerate() {
            for o in 0..r {
                dst[i * r + o] = (b * r + o) as u32;
            }
        }
        let tail_start = complete * r;
        let tail_len = (pos + 1) % r;
        for o in 0..tail_len {
            dst[block_topk * r + o] = (tail_start + o) as u32;
        }
    }
    Ok(out)
}

/// Picks token indices for each query row.
fn pick_rows(
    op: &Qsa,
    q: &[f32],
    k: &[f32],
    kn: &[f32],
    mrope: Option<&Tensor>,
    dims: [usize; 4],
    rows: &[(usize, usize)],
) -> Result<Vec<u32>, Error> {
    let [seqs, keys, _, dim] = dims;
    let mr_owned = parse_mrope(op, mrope, [seqs, keys])?;
    let mr_ref = mr_owned.as_ref().map(|(v, a)| (v.as_slice(), *a));
    let r = op.compress as usize;
    let blocks = keys / r;
    let bk = if blocks > (op.budget / op.compress) as usize {
        block_keys(op, k, kn, mr_ref, [seqs, keys, dim])
    } else {
        Vec::new()
    };
    pick_rows_with(op, q, dims, rows, |s, b| (s * blocks + b) * dim, &bk)
}

/// Whole-sequence QSA indexer over `[Seqs, Context, Heads, Dim]`.
pub(crate) fn qsa(
    op: &Qsa,
    [q, k, kn]: [&Tensor; 3],
    mrope: Option<&Tensor>,
) -> Result<Tensor, Error> {
    let [seqs, ctx, heads, dim] = q.shape[..] else {
        return Err(Error::Mismatch("qsa wants rank 4 queries".into()));
    };
    let mut rows = Vec::with_capacity(seqs * ctx);
    for s in 0..seqs {
        for t in 0..ctx {
            rows.push((s, t));
        }
    }
    let ids = pick_rows(
        op,
        q.floats()?,
        k.floats()?,
        kn.floats()?,
        mrope,
        [seqs, ctx, heads, dim],
        &rows,
    )?;
    Ok(Tensor::u32(vec![seqs, ctx, op.picks() as usize], ids))
}

/// Ragged QSA indexer over `[Rows, Heads, Dim]` queries.
pub(crate) fn qsa_rows(
    op: &Qsa,
    [q, k, kn]: [&Tensor; 3],
    [slots, positions]: [&Tensor; 2],
    mrope: Option<&Tensor>,
) -> Result<Tensor, Error> {
    let [n_rows, heads, dim] = q.shape[..] else {
        return Err(Error::Mismatch("ragged qsa wants rank 3 queries".into()));
    };
    let [seqs, keys, _] = k.shape[..] else {
        return Err(Error::Mismatch("ragged qsa wants rank 3 keys".into()));
    };
    let (sl, po) = (slots.indices()?, positions.indices()?);
    let rows: Vec<_> = (0..n_rows).map(|r| (sl[r], po[r])).collect();
    let ids = pick_rows(
        op,
        q.floats()?,
        k.floats()?,
        kn.floats()?,
        mrope,
        [seqs, keys, heads, dim],
        &rows,
    )?;
    Ok(Tensor::u32(vec![n_rows, op.picks() as usize], ids))
}

/// Ragged QSA indexer backed by a persistent block-key cache.
pub(crate) fn qsa_rows_cached(
    op: &Qsa,
    [q, k, kn]: [&Tensor; 3],
    [slots, positions]: [&Tensor; 2],
    mrope: Option<&Tensor>,
    ctx: usize,
    bk: &mut [f32],
) -> Result<Tensor, Error> {
    let [n_rows, heads, dim] = q.shape[..] else {
        return Err(Error::Mismatch("ragged qsa wants rank 3 queries".into()));
    };
    let [seqs, keys, _] = k.shape[..] else {
        return Err(Error::Mismatch("ragged qsa wants rank 3 keys".into()));
    };
    let mr_owned = parse_mrope(op, mrope, [seqs, keys])?;
    let mr_ref = mr_owned.as_ref().map(|(v, a)| (v.as_slice(), *a));
    let (sl, po) = (slots.indices()?, positions.indices()?);
    let (qf, kf, knf) = (q.floats()?, k.floats()?, kn.floats()?);
    let r = op.compress as usize;
    let row_w = dim / r;
    let rows: Vec<_> = (0..n_rows).map(|i| (sl[i], po[i])).collect();
    for (row, &(slot, pos)) in rows.iter().enumerate() {
        if slot >= seqs || pos >= keys {
            let msg = format!("qsa row {row} at slot {slot}, pos {pos} outside ({seqs}, {keys})");
            return Err(Error::Mismatch(msg));
        }
    }
    for &(slot, pos) in &rows {
        let b = pos / r;
        if (b + 1) * r <= keys {
            let dst = &mut bk[(slot * ctx + b * r) * row_w..][..dim];
            one_block_key(op, kf, knf, mr_ref, [keys, dim], (slot, b), dst);
        }
    }
    let ids = pick_rows_with(
        op,
        qf,
        [seqs, keys, heads, dim],
        &rows,
        |s, b| (s * ctx + b * r) * row_w,
        bk,
    )?;
    Ok(Tensor::u32(vec![n_rows, op.picks() as usize], ids))
}
