use crate::Noise;
use tessera_graph::{Bf16, DType, DimExpr, DimName, Graph, Port, Role, TensorType, Weight};
use tessera_mem::Tensor;

/// The shape of `ty`, given `sizes`.
fn shape(g: &Graph, ty: &TensorType, sizes: &[(DimName, u64)]) -> Option<Vec<usize>> {
    let size = |name| sizes.iter().find(|(n, _)| *n == name).map(|(_, s)| *s);
    let mut out = Vec::new();
    for e in &ty.shape.0 {
        out.push(e.poly(&g.dims).ok()?.eval(&size)? as usize);
    }
    Some(out)
}

/// Full-range mask words, then edits with sorted ids below 8.
fn edits(shape: &[usize], words: usize, noise: &mut Noise) -> Tensor {
    let k = (shape[shape.len() - 1] - words) / 3;
    let rows: usize = shape[..shape.len() - 1].iter().product();
    let mut out = Vec::with_capacity(rows * (words + 3 * k));
    for _ in 0..rows {
        out.extend((0..words).map(|_| noise.word()));
        let first = ((noise.draw() + 1.0) * 2.0) as u32;
        out.extend((0..k as u32).map(|j| first + 2 * j));
        for _ in 0..k {
            out.push(noise.draw().to_bits());
        }
        for _ in 0..k {
            out.push((1.5 + noise.draw() / 2.0).to_bits());
        }
    }
    Tensor::u32(shape.to_vec(), out)
}

/// Noise, small ids or edits for `ty`. `None` if unsized.
pub fn fill(
    g: &Graph,
    ty: &TensorType,
    sizes: &[(DimName, u64)],
    noise: &mut Noise,
) -> Option<Tensor> {
    let shape = shape(g, ty, sizes)?;
    if let Some(DimExpr::Add(mask, rest)) = ty.shape.0.last()
        && **rest == DimExpr::Dim(DimName::EditWords)
    {
        let size = |name| sizes.iter().find(|(n, _)| *n == name).map(|(_, s)| *s);
        let words = mask.poly(&g.dims).ok()?.eval(&size)? as usize;
        return Some(edits(&shape, words, noise));
    }
    let mut values = (0..shape.iter().product()).map(|_| noise.draw());
    Some(match ty.dtype {
        DType::U32 => Tensor::u32(shape, values.map(|v| ((v + 1.0) * 4.0) as u32).collect()),
        _ => Tensor::f32(shape, values.by_ref().collect()),
    })
}

/// Each ragged row's slot and position.
pub struct Placed<'a> {
    pub slots: &'a [u32],
    pub positions: &'a [u32],
}

/// `fill`, with real slots, positions and pick ids.
pub fn fill_port(
    g: &Graph,
    port: &Port,
    sizes: &[(DimName, u64)],
    placed: Option<&Placed>,
    noise: &mut Noise,
) -> Option<Tensor> {
    let t = fill(g, &port.ty, sizes, noise)?;
    let ragged = matches!(port.role, Role::Slots | Role::Positions | Role::Keys);
    if port.ty.dtype != DType::U32 || !ragged {
        return Some(t);
    }
    let size = |name| sizes.iter().find(|(n, _)| *n == name).map(|(_, s)| *s);
    let dim = |name| Some(DimExpr::Dim(name).poly(&g.dims).ok()?.eval(&size)? as usize);
    // Whole forwards and unslotted rows number positions per last axis.
    let unslotted = t.shape.len() > 1 || dim(DimName::Seqs).is_none();
    if port.role == Role::Positions && placed.is_none() && unslotted {
        let last = *t.shape.last()?;
        let out = (0..t.len()).map(|i| (i % last) as u32).collect();
        return Some(Tensor::u32(t.shape.to_vec(), out));
    }
    let (seqs, context) = (dim(DimName::Seqs)?, dim(DimName::Context));
    // A `[seqs, n, picks]` id port is a whole forward.
    let per_seq = port.role == Role::Keys && t.shape.len() == 3;
    let (rows, width) = match per_seq {
        true => (t.shape[0] * t.shape[1], t.shape[2]),
        false => (t.shape[0], t.shape[1..].iter().product()),
    };
    let mut out = Vec::with_capacity(rows * width);
    for r in 0..rows {
        let (slot, pos) = match (per_seq, placed) {
            (true, _) => (0, (r % t.shape[1]) as u32),
            (false, Some(p)) => (*p.slots.get(r)?, *p.positions.get(r)?),
            (false, None) => ((r % seqs) as u32, (r / seqs) as u32),
        };
        match port.role {
            Role::Slots => out.extend(std::iter::repeat_n(slot, width)),
            Role::Positions => out.extend(std::iter::repeat_n(pos, width)),
            _ => {
                let avail = (pos as usize + 1).min(context?);
                for i in 0..width {
                    let id = match (i < avail, avail <= width) {
                        (false, _) => u32::MAX,
                        (true, true) => i as u32,
                        (true, false) => ((i * 13 + r * 7) % avail) as u32,
                    };
                    out.push(id);
                }
            }
        }
    }
    Some(Tensor::u32(t.shape.to_vec(), out))
}

/// Every weight as noise, in graph order.
pub fn weights(g: &Graph, noise: &mut Noise) -> Vec<Tensor> {
    weights_with(g, noise, |_| (0.0, 1.0))
}

/// Weight noise. `spread` gives offset and gain: `offset + gain * noise`.
pub fn weights_with(
    g: &Graph,
    noise: &mut Noise,
    spread: impl Fn(&Weight) -> (f32, f32),
) -> Vec<Tensor> {
    let mut out = Vec::new();
    for w in &g.weights {
        let shape = shape(g, &w.ty, &[]).expect("a weight with a fixed shape");
        let (offset, gain) = spread(w);
        let values = (0..shape.iter().product()).map(|_| offset + gain * noise.draw());
        out.push(Tensor::f32(shape, values.collect()));
    }
    out
}

/// Random activations: the f32 reference and the tensor kernels read.
pub fn x_pair(m: usize, k: usize, x_bf16: bool, rng: &mut Noise) -> (Tensor, Tensor) {
    let vals: Vec<f32> = (0..m * k).map(|_| rng.draw() * 0.5).collect();
    x_pair_of(vec![m, k], vals, x_bf16)
}

/// `vals` as the f32 reference and the tensor kernels read.
pub fn x_pair_of(shape: Vec<usize>, vals: Vec<f32>, x_bf16: bool) -> (Tensor, Tensor) {
    if !x_bf16 {
        let t = Tensor::f32(shape, vals);
        return (t.clone(), t);
    }
    let half: Vec<Bf16> = vals.into_iter().map(Bf16::from).collect();
    let wide = half.iter().map(|h| h.to_f32()).collect();
    let bytes: Vec<u8> = half.iter().flat_map(|h| h.0.to_le_bytes()).collect();
    (
        Tensor::f32(shape.clone(), wide),
        Tensor::from_bytes(shape, DType::Bf16, &bytes),
    )
}

/// Noise rows of `width`, each scaled to unit length.
pub fn unit_keys(shape: Vec<usize>, width: usize, noise: &mut Noise) -> Tensor {
    let len: usize = shape.iter().product();
    let mut vals: Vec<f32> = (0..len).map(|_| noise.draw()).collect();
    for row in vals.chunks_mut(width) {
        let norm = row.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
        for v in row {
            *v /= norm;
        }
    }
    Tensor::f32(shape, vals)
}
