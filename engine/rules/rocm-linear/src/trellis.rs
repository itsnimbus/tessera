//! RDNA 3/3.5 ROCm trellis WMMA rule dispatch.

use tessera_cuda_rocm_trellis::{
    PrepCfg, TrellisMma, TrellisReduce, plan_trellis_pre, rocm_dense_pick,
};
use tessera_device::rocm_rule;
use tessera_linear::Dense;
use tessera_linear::io::{BLOCK, RocmSource, pick_divisor};
use tessera_linear::match_epi_site;
use tessera_lower::{Draft, T, Tree};

const ROCM_TRELLIS: &str = include_str!("trellis.cu");

/// Packed f16 dot helpers that trellis and MoE kernels share.
pub(crate) const DOT_CUH: (&str, &str) = ("dot.cuh", include_str!("dot.cuh"));
const TRELLIS_LOCAL: &[(&str, &str)] = &[DOT_CUH];

tessera_device::device_module!(pub(crate) rocm_trellis_source = Rocm("rocm_trellis.kernel", ROCM_TRELLIS, TRELLIS_LOCAL));

tessera_lower::knob!("rocm_trellis_mma", "target_small", 1, 1024);
tessera_lower::knob!("rocm_trellis_mma", "target_large", 1, 1024);
tessera_lower::knob!("rocm_trellis_mma", "narrow_rows", 1, 16);

fn dtr_ks_for(m: usize, n: usize, k: usize, narrow_m: usize, targets: [usize; 2]) -> usize {
    let ibs = k / BLOCK;
    if m > 16 || ibs <= 1 {
        return 1;
    }
    let target = if m <= narrow_m {
        targets[0]
    } else {
        targets[1]
    };
    let cap = ibs.min(16);
    let want = target.div_ceil(n / BLOCK).clamp(1, cap);
    pick_divisor(ibs, want, cap)
}

fn small_tile(m: usize) -> usize {
    if m <= 16 { 16 } else { 32 }
}

fn eval_rocm_trellis(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let Some((d, epi)) = match_epi_site(tree, at, rocm_dense_pick) else {
        return Dense::find(tree, at, BLOCK).and_then(|r| r.err().map(Err));
    };
    let (m, n, k, turned) = (d.m, d.n, d.k, d.turned());
    let rocm = RocmSource(Some(rocm_trellis_source()));
    if m < 33 && epi.mode != 0 {
        return None;
    }
    if m >= 33 {
        let cfg = PrepCfg {
            mx8: false,
            rocm,
            prep_blk: None,
            red_blk: None,
        };
        return Some(plan_trellis_pre(tree, at, &d, epi, cfg));
    }
    let knob = |name, base| tree.knobs.get("rocm_trellis_mma", name).unwrap_or(base);
    let targets = [knob("target_small", 80), knob("target_large", 96)];
    let ks = dtr_ks_for(m, n, k, knob("narrow_rows", 4), targets);
    let mma = TrellisMma {
        m,
        n,
        k,
        ks,
        tile: small_tile(m),
        min_blocks: None,
        bits: d.bits,
        book: d.book,
        turned,
        x_bf16: false,
        y_bf16: false,
        rocm,
        form: d.form,
    };
    let red = TrellisReduce {
        m,
        n,
        ks,
        min_blocks: None,
        turned,
        y_bf16: false,
        rocm,
    };
    Some(Ok(d.drafts(mma, ks, red)))
}

rocm_rule!("rocm_trellis_mma", check = eval_rocm_trellis);
