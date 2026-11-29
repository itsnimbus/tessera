//! RDNA 3/3.5 ROCm trellis WMMA rule dispatch.

use std::sync::OnceLock;
use tessera_device::{Backend, flatten_for, rocm_rule};
use tessera_device_linear::epi::{match_epi_site, pick_divisor};
use tessera_device_linear::prep_fuse::{PrepCfg, plan_trellis_pre};
use tessera_device_linear::{BLOCK, TrellisMma, TrellisReduce};
use tessera_linear::Dense;
use tessera_lower::{Draft, T, Tree};

const ROCM_TRELLIS: &str = include_str!("rocm_trellis.cu");

pub(crate) fn rocm_trellis_source() -> &'static str {
    static ROCM: OnceLock<&'static str> = OnceLock::new();
    ROCM.get_or_init(|| flatten_for(Backend::Rocm, "rocm_trellis.kernel", ROCM_TRELLIS))
}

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

fn dense_pick(tree: &Tree, at: T) -> Option<Dense> {
    Dense::find(tree, at, BLOCK)?.ok()
}

fn eval_rocm_trellis(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let Some((d, epi)) = match_epi_site(tree, at, dense_pick) else {
        return Dense::find(tree, at, BLOCK).and_then(|r| r.err().map(Err));
    };
    let (m, n, k, turned) = (d.m, d.n, d.k, d.turned());
    if m < 33 && epi.mode != 0 {
        return None;
    }
    let rocm_src = Some(rocm_trellis_source());
    if m >= 33 {
        let cfg = PrepCfg {
            mx8: false,
            rocm_src,
            prep_blk: None,
            red_blk: None,
        };
        return Some(plan_trellis_pre(tree, at, &d, epi, cfg));
    }
    let ks = dtr_ks_for(m, n, k, 4, [80, 40]);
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
        rocm_src,
        form: d.form,
    };
    let red = TrellisReduce {
        m,
        n,
        ks,
        min_blocks: None,
        turned,
        y_bf16: false,
        rocm_src,
    };
    Some(Ok(d.drafts(mma, ks, red)))
}

rocm_rule!("rocm_trellis_mma", check = eval_rocm_trellis);
