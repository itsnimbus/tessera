use crate::Noise;
use tessera_graph::{Bf16, DType, DimExpr, DimName, Graph, TensorType, Weight};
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
    let shape = vec![m, k];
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

/// Noise scaled and biased into a tensor.
pub fn noise_f32(shape: Vec<usize>, scale: f32, bias: f32, noise: &mut Noise) -> Tensor {
    let len: usize = shape.iter().product();
    Tensor::f32(
        shape,
        (0..len).map(|_| noise.draw() * scale + bias).collect(),
    )
}

/// Inputs for step `step` of a ragged delta run.
pub fn delta_step(
    rows: usize,
    seqs: usize,
    [heads, kv, dk, dv]: [usize; 4],
    step: u32,
    noise: &mut Noise,
) -> Vec<Tensor> {
    let per = (rows / seqs).max(1) as u32;
    let mut slots = Vec::with_capacity(rows);
    let mut pos = Vec::with_capacity(rows);
    for r in 0..rows {
        let lead = (r / seqs) as u32;
        // Row 4 of 8 repeats a position as a filler.
        pos.push(match (step, r < seqs, rows == 8 && r == 4) {
            (0, true, _) => 0,
            (_, _, true) => step * 4 + lead - 1,
            _ => step * per + lead,
        });
        slots.push((r % seqs) as u32);
    }
    vec![
        unit_keys(vec![rows, kv, dk], dk, noise),
        unit_keys(vec![rows, kv, dk], dk, noise),
        noise_f32(vec![rows, heads, dv], 0.3, 0.0, noise),
        noise_f32(vec![rows, heads], 0.2, -0.3, noise),
        noise_f32(vec![rows, heads], 0.2, 0.3, noise),
        Tensor::u32(vec![rows], slots),
        Tensor::u32(vec![rows], pos),
    ]
}
