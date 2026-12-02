//! Reference CPU interpreter for hierarchical compressed attention (HCA).

use crate::tensor::Error;
use tessera_graph::Hca;
use tessera_mem::Tensor;

/// Pools `ratio` token keys into one normalized rotated block key.
fn pool_block(
    [c_kv, c_sc, ape, norm, cos_row, sin_row]: [&[f32]; 6],
    ratio: usize,
    dim: usize,
    rope: usize,
    eps: f32,
    out: &mut [f32],
) {
    let mut sq = 0.0f32;
    for (d, slot) in out.iter_mut().enumerate().take(dim) {
        let gate = |k: usize| c_sc[k * dim + d] + ape[k * dim + d];
        let peak = (0..ratio).map(gate).fold(f32::NEG_INFINITY, f32::max);
        let (acc, denom) = (0..ratio).fold((0.0f32, 0.0f32), |(a, z), k| {
            let w = (gate(k) - peak).exp();
            (a + w * c_kv[k * dim + d], z + w)
        });
        let pooled = acc / denom;
        *slot = pooled;
        sq += pooled * pooled;
    }
    let scale = (sq / dim as f32 + eps).sqrt().recip();
    for (slot, &w) in out[..dim].iter_mut().zip(norm) {
        *slot *= scale * w;
    }
    let rot = rope.min(dim);
    let tail = &mut out[dim - rot..dim];
    for (pair, (&cs, &sn)) in tail
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(cos_row.iter().zip(sin_row))
    {
        let [x0, x1] = [pair[0], pair[1]];
        pair[0] = x0 * cs - x1 * sn;
        pair[1] = x1 * cs + x0 * sn;
    }
}

/// Shared softmax over compressed blocks, sliding-window keys, and one sink.
#[allow(clippy::too_many_arguments)]
fn attend_head(
    qh: &[f32],
    comp: &[f32],
    n_comp: usize,
    swa: &[f32],
    lo: usize,
    hi: usize,
    sink: f32,
    scale: f32,
    dim: usize,
    out: &mut [f32],
) {
    let mut m = sink;
    let mut l = 1.0f32;
    out[..dim].fill(0.0);
    let mut take = |k: &[f32]| {
        let mut dot = 0.0f32;
        for d in 0..dim {
            dot += qh[d] * k[d];
        }
        let s = dot * scale;
        let m_new = m.max(s);
        let corr = (m - m_new).exp();
        let p = (s - m_new).exp();
        m = m_new;
        l = l * corr + p;
        for d in 0..dim {
            out[d] = out[d] * corr + p * k[d];
        }
    };
    for b in 0..n_comp {
        take(&comp[b * dim..(b + 1) * dim]);
    }
    for t in lo..=hi {
        take(&swa[t * dim..(t + 1) * dim]);
    }
    let inv = if l > 0.0 { 1.0 / l } else { 0.0 };
    for v in &mut out[..dim] {
        *v *= inv;
    }
}

/// Whole-sequence HCA: `[Seqs, Context, Heads, HeadDim]`.
pub fn hca(cfg: Hca, args: &[&Tensor]) -> Result<Tensor, Error> {
    let [q, swa, c_kv, c_sc, ape, norm, cos, sin, sinks] = [
        args[0], args[1], args[2], args[3], args[4], args[5], args[6], args[7], args[8],
    ];
    let [seqs, ctx, heads, dim] = [q.shape[0], q.shape[1], q.shape[2], q.shape[3]];
    let ratio = cfg.ratio as usize;
    let window = cfg.window as usize;
    let rope = cfg.rope as usize;
    let half = rope / 2;
    let n_blk = ctx / ratio;
    let q_f = q.floats()?;
    let swa_f = swa.floats()?;
    let kv_f = c_kv.floats()?;
    let sc_f = c_sc.floats()?;
    let ape_f = ape.floats()?;
    let norm_f = norm.floats()?;
    let cos_f = cos.floats()?;
    let sin_f = sin.floats()?;
    let sinks_f = sinks.floats()?;

    let mut comp = vec![0.0f32; seqs * n_blk * dim];
    for s in 0..seqs {
        for b in 0..n_blk {
            let base = (s * ctx + b * ratio) * dim;
            let bpos = b * ratio;
            pool_block(
                [
                    &kv_f[base..base + ratio * dim],
                    &sc_f[base..base + ratio * dim],
                    ape_f,
                    norm_f,
                    &cos_f[bpos * half..(bpos + 1) * half],
                    &sin_f[bpos * half..(bpos + 1) * half],
                ],
                ratio,
                dim,
                rope,
                cfg.eps,
                &mut comp[(s * n_blk + b) * dim..(s * n_blk + b + 1) * dim],
            );
        }
    }

    let mut out = vec![0.0f32; seqs * ctx * heads * dim];
    for s in 0..seqs {
        let comp_s = &comp[s * n_blk * dim..(s + 1) * n_blk * dim];
        let swa_s = &swa_f[s * ctx * dim..(s + 1) * ctx * dim];
        for p in 0..ctx {
            let n_comp = ((p + 1) / ratio).min(n_blk);
            let lo = p.saturating_sub(window - 1);
            for (h, &sink) in sinks_f.iter().enumerate().take(heads) {
                let q_off = ((s * ctx + p) * heads + h) * dim;
                attend_head(
                    &q_f[q_off..q_off + dim],
                    comp_s,
                    n_comp,
                    swa_s,
                    lo,
                    p,
                    sink,
                    cfg.scale,
                    dim,
                    &mut out[q_off..q_off + dim],
                );
            }
        }
    }
    Ok(Tensor::f32(q.shape.clone(), out))
}

/// Ragged HCA updating per-slot kept state.
pub fn hca_rows(
    cfg: Hca,
    args: &[&Tensor],
    state_rows: usize,
    st: &mut [f32],
) -> Result<Tensor, Error> {
    let [
        q,
        swa,
        c_kv,
        c_sc,
        ape,
        norm,
        cos,
        sin,
        sinks,
        slots,
        positions,
    ] = [
        args[0], args[1], args[2], args[3], args[4], args[5], args[6], args[7], args[8], args[9],
        args[10],
    ];
    let [rows, heads, dim] = [q.shape[0], q.shape[1], q.shape[2]];
    let [seqs, ctx] = [swa.shape[0], swa.shape[1]];
    let ratio = cfg.ratio as usize;
    let window = cfg.window as usize;
    let rope = cfg.rope as usize;
    let half = rope / 2;
    let max_blocks = state_rows.saturating_sub(2 * ratio);
    let q_f = q.floats()?;
    let swa_f = swa.floats()?;
    let kv_f = c_kv.floats()?;
    let sc_f = c_sc.floats()?;
    let ape_f = ape.floats()?;
    let norm_f = norm.floats()?;
    let cos_f = cos.floats()?;
    let sin_f = sin.floats()?;
    let sinks_f = sinks.floats()?;
    let slots_u = slots.indices()?;
    let pos_u = positions.indices()?;

    let slot_stride = state_rows * dim;
    for r in 0..rows {
        let s = slots_u[r];
        let p = pos_u[r];
        if s >= seqs || p >= ctx {
            continue;
        }
        let sub = p % ratio;
        let blk = p / ratio;
        let sbase = s * slot_stride;
        let kv_off = sbase + (max_blocks + sub) * dim;
        let sc_off = sbase + (max_blocks + ratio + sub) * dim;
        st[kv_off..kv_off + dim].copy_from_slice(&kv_f[r * dim..(r + 1) * dim]);
        st[sc_off..sc_off + dim].copy_from_slice(&sc_f[r * dim..(r + 1) * dim]);
        if sub + 1 == ratio && blk < max_blocks {
            let bpos = blk * ratio;
            let raw_kv = st[sbase + max_blocks * dim..sbase + (max_blocks + ratio) * dim].to_vec();
            let raw_sc = st
                [sbase + (max_blocks + ratio) * dim..sbase + (max_blocks + 2 * ratio) * dim]
                .to_vec();
            pool_block(
                [
                    &raw_kv,
                    &raw_sc,
                    ape_f,
                    norm_f,
                    &cos_f[bpos * half..(bpos + 1) * half],
                    &sin_f[bpos * half..(bpos + 1) * half],
                ],
                ratio,
                dim,
                rope,
                cfg.eps,
                &mut st[sbase + blk * dim..sbase + (blk + 1) * dim],
            );
        }
    }

    let mut out = vec![0.0f32; rows * heads * dim];
    for r in 0..rows {
        let s = slots_u[r];
        let p = pos_u[r];
        if s >= seqs || p >= ctx {
            continue;
        }
        let sbase = s * slot_stride;
        let comp_s = &st[sbase..sbase + max_blocks * dim];
        let swa_s = &swa_f[s * ctx * dim..(s + 1) * ctx * dim];
        let n_comp = ((p + 1) / ratio).min(max_blocks);
        let lo = p.saturating_sub(window - 1);
        for (h, &sink) in sinks_f.iter().enumerate().take(heads) {
            let q_off = (r * heads + h) * dim;
            attend_head(
                &q_f[q_off..q_off + dim],
                comp_s,
                n_comp,
                swa_s,
                lo,
                p,
                sink,
                cfg.scale,
                dim,
                &mut out[q_off..q_off + dim],
            );
        }
    }
    Ok(Tensor::f32(q.shape.clone(), out))
}
