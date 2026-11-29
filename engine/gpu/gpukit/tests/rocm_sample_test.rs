//! Parity tests for on-GPU ROCm F32 logit sampling.

use tessera_gpukit::sample::SampleRow;

fn cpu_sample_row(logits: &[f32], p: SampleRow) -> u32 {
    let mut best_id = 0u32;
    let mut best = f32::NEG_INFINITY;
    let mut found = false;
    for (i, &v) in logits.iter().enumerate() {
        if v.is_finite() && (!found || v > best || (v == best && (i as u32) < best_id)) {
            best = v;
            best_id = i as u32;
            found = true;
        }
    }
    if p.temp <= 0.0 || !best.is_finite() {
        return best_id;
    }
    let mut floor = best - 20.0 * p.temp;
    if p.min_p > 0.0 {
        floor = floor.max(best + p.temp * p.min_p.ln());
    }
    let mut cands: Vec<(u32, f32)> = logits
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| (v.is_finite() && v >= floor).then_some((i as u32, v)))
        .collect();
    if cands.len() <= 1 {
        return best_id;
    }
    let by_logit = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0));
    if p.top_k > 0 && cands.len() > p.top_k as usize {
        cands.sort_unstable_by(by_logit);
        cands.truncate(p.top_k as usize);
    }
    if p.top_p < 1.0 && cands.len() > 1 {
        cands.sort_unstable_by(by_logit);
        let total: f32 = cands
            .iter()
            .map(|&(_, v)| ((v - best) / p.temp).exp())
            .sum();
        let limit = p.top_p * total;
        let mut acc = 0.0f32;
        let mut keep = cands.len();
        for (i, &(_, v)) in cands.iter().enumerate() {
            acc += ((v - best) / p.temp).exp();
            if acc >= limit {
                keep = i + 1;
                break;
            }
        }
        cands.truncate(keep.max(1));
    }
    let weights: Vec<(u32, f32)> = cands
        .into_iter()
        .map(|(id, v)| (id, ((v - best) / p.temp).exp()))
        .collect();
    let total: f32 = weights.iter().map(|c| c.1).sum();
    let target = p.unit * total;
    let mut acc = 0.0f32;
    for &(id, w) in &weights {
        acc += w;
        if target < acc {
            return id;
        }
    }
    weights.last().map_or(best_id, |c| c.0)
}

#[test]
fn sample_row_layout() {
    assert_eq!(std::mem::size_of::<SampleRow>(), 20);
    assert_eq!(std::mem::align_of::<SampleRow>(), 4);
    let p = SampleRow {
        temp: 0.0,
        top_p: 1.0,
        min_p: 0.0,
        unit: 0.5,
        top_k: 0,
    };
    assert_eq!(cpu_sample_row(&[-1.0, 3.0, 3.0, f32::NAN], p), 1);
}

#[cfg(feature = "rocm")]
#[test]
fn rocm_sample_parity() {
    use tessera_gpukit::device::{DeviceBuffer, cached_context};
    use tessera_gpukit::rocm::Context;
    use tessera_gpukit::sample::RocmSampler;

    let Ok(ctx) = cached_context::<Context>() else {
        return;
    };
    let vocab = 200_058usize;
    let mut logits = vec![-100.0f32; 5 * vocab];
    // Row 0: greedy with ties and NaN.
    logits[17] = 5.0;
    logits[12345] = f32::NAN;
    logits[199_999] = 5.0;
    // Row 1: exact <= 256 candidates with top_k + top_p.
    for k in 0..80 {
        logits[vocab + k * 2500] = 10.0 - k as f32 * 0.15;
    }
    // Row 2: min_p filtering.
    for k in 0..40 {
        logits[2 * vocab + 3 + k * 4000] = 8.0 - k as f32 * 0.25;
    }
    // Row 3: > 256 candidates, pure temperature draw.
    for k in 0..600 {
        logits[3 * vocab + k * 333] = 4.0 - (k % 20) as f32 * 0.1;
    }
    // Row 4: > 256 candidates with top_k + top_p histogram path.
    for k in 0..600 {
        logits[4 * vocab + k * 333] = 6.0 - (k as f32) * 0.01;
    }
    let params = [
        SampleRow {
            temp: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            unit: 0.5,
            top_k: 0,
        },
        SampleRow {
            temp: 0.7,
            top_p: 0.9,
            min_p: 0.0,
            unit: 0.42,
            top_k: 40,
        },
        SampleRow {
            temp: 0.8,
            top_p: 1.0,
            min_p: 0.05,
            unit: 0.73,
            top_k: 0,
        },
        SampleRow {
            temp: 1.0,
            top_p: 1.0,
            min_p: 0.0,
            unit: 0.37,
            top_k: 0,
        },
        SampleRow {
            temp: 0.9,
            top_p: 0.9,
            min_p: 0.0,
            unit: 0.25,
            top_k: 50,
        },
    ];
    let buf = DeviceBuffer::alloc(ctx, logits.len() * 4).unwrap();
    buf.write_f32(&logits).unwrap();
    let mut sampler = RocmSampler::<Context>::open().unwrap();
    let got = sampler.draw(ctx, buf.device_ptr(), vocab, &params).unwrap();
    for r in 0..4 {
        let want = cpu_sample_row(&logits[r * vocab..(r + 1) * vocab], params[r]);
        assert_eq!(got[r], want, "row {r} mismatch");
    }
    assert!(
        logits[4 * vocab + got[4] as usize] > 4.0,
        "row 4 outside top-k/top-p support"
    );
}
