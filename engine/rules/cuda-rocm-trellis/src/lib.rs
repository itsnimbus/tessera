//! CUDA and ROCm trellis matmul rules. Linking registers them.

mod mma;
pub(crate) mod moe;
mod prep_fuse;
#[cfg(test)]
mod prep_fuse_test;
mod reduce;
#[cfg(test)]
mod source_test;

pub use mma::{TrellisMma, TrellisPreMma};
pub use prep_fuse::{PrepCfg, plan_trellis_pre, rocm_dense_pick};
pub use reduce::TrellisReduce;
pub(crate) use reduce::{TrellisPrep, TrellisRedEpi};
pub(crate) use tessera_device::{Backend, cuda_rule, f32_only, io_defs, needs};
use tessera_linear::Dense;
use tessera_linear::io::{BLOCK, RocmSource, cuda_needs, pick_divisor};
use tessera_linear::{Epi, match_cuda_site};
use tessera_lower::{Compute, Draft, Needs, T, Tree};

const TRELLIS: &str = include_str!("mma.cu");
const PREFILL: &str = include_str!("prefill.cu");
const DTR_SMEM: usize = 4096 * 4;

tessera_device::device_module!(pub(crate) trellis_source, pub(crate) trellis_source_with = Cuda("trellis.kernel", TRELLIS));
tessera_device::device_module!(pub(crate) prefill_source, pub(crate) prefill_source_with = Cuda("prefill.kernel", PREFILL));

macro_rules! dtr_knobs {
    ($k:literal) => {
        tessera_lower::knob!($k, "splits", 1, 16);
        tessera_lower::knob!($k, "split_max_rows", 1, 64);
        tessera_lower::knob!($k, "target_small", 1, 1024);
        tessera_lower::knob!($k, "target_large", 1, 1024);
        tessera_lower::knob!($k, "tile_rows", 8, 32);
        tessera_lower::knob!($k, "prefill_min_rows", 1, 1024);
        tessera_lower::knob!($k, "prefill_tile", 32, 128);
        tessera_lower::knob!($k, "prefill_large_rows", 64, 2048);
        tessera_lower::knob!($k, "prefill_min_groups", 1, 1024);
        tessera_lower::knob!($k, "min_blocks", 1, 16);
        tessera_lower::knob!($k, "t8_min_blocks", 1, 16);
        tessera_lower::knob!($k, "t16_min_blocks", 1, 16);
        tessera_lower::knob!($k, "prep_min_blocks", 1, 16);
        tessera_lower::knob!($k, "reduce_min_blocks", 1, 16);
    };
}

dtr_knobs!("trellis_mma");
dtr_knobs!("trellis_turned");
tessera_lower::knob!("trellis_pre_sk", "splits", 1, 16);

/// Split groups a matmul of 16 rows or fewer targets.
const TARGET_GROUPS: usize = 288;

fn dtr_ks(m: usize, n: usize, k: usize, tree: &Tree, rule: &str) -> usize {
    let ibs = k / BLOCK;
    if let Some(want) = tree.knobs.get(rule, "splits") {
        let cap = ibs.clamp(1, 16);
        return pick_divisor(ibs, want.clamp(1, cap), cap);
    }
    let split_max_rows = tree.knobs.get(rule, "split_max_rows").unwrap_or(32);
    if m > split_max_rows || ibs <= 1 {
        return 1;
    }
    let ob = n / BLOCK;
    let knob = if m <= 2 {
        "target_small"
    } else {
        "target_large"
    };
    let base = if m <= 16 { TARGET_GROUPS } else { 96 };
    let target = tree.knobs.get(rule, knob).unwrap_or(base);
    let cap = if m <= 16 { 16 } else { 8 }.min(ibs);
    let want = target.div_ceil(ob).clamp(1, cap);
    pick_divisor(ibs, want, cap)
}

pub(crate) fn dtr_pre_tile(m: usize, n: usize) -> usize {
    if m <= 32 {
        32
    } else if (m > 64 && n >= 2048) || (m >= 128 && m.div_ceil(128) * (n / BLOCK) >= 48) {
        128
    } else {
        64
    }
}

pub(crate) fn cuda_pre_ks(
    tree: &Tree,
    rule: &str,
    m: usize,
    n: usize,
    k: usize,
    tile: usize,
) -> usize {
    let ibs = k / BLOCK;
    if let Some(want) = tree
        .knobs
        .get("trellis_pre_sk", "splits")
        .or_else(|| tree.knobs.get(rule, "splits"))
    {
        let cap = want.min((ibs / 2).max(1));
        return pick_divisor(ibs, want.min(cap), cap);
    }
    if ibs < 8 {
        return 1;
    }
    let base = (n / BLOCK) * m.div_ceil(tile);
    if base >= 32 {
        return 1;
    }
    let max_k = if base <= 16 {
        8
    } else if tile == 128 {
        4
    } else {
        6
    };
    let cap = max_k.min(ibs / 2);
    pick_divisor(ibs, 96usize.div_ceil(base).clamp(1, cap), cap)
}

fn dtr_tile(m: usize) -> usize {
    if m <= 8 {
        8
    } else if m <= 16 {
        16
    } else {
        32
    }
}

pub(crate) fn dtr_needs(bytes: usize) -> Needs {
    Needs {
        bf16_tile: true,
        ..cuda_needs(bytes)
    }
}

pub(crate) fn prefill_dtr_defs(
    mx8: bool,
    only_k4: bool,
    blk: Option<(&'static str, u32)>,
    x_bf16: bool,
    y_bf16: bool,
    o_bf16: bool,
) -> Vec<(&'static str, usize)> {
    let mut defs = Vec::new();
    if !mx8 {
        defs.push(("DTR_FORCE_FP16", 1));
    }
    if only_k4 {
        defs.push(("PRE_ONLY_DTR_K4", 1));
    }
    if let Some((name, val)) = blk {
        defs.push((name, val as usize));
    }
    io_defs(defs, x_bf16, y_bf16, o_bf16)
}

pub(crate) fn ptr_pre_defs(
    mx8: bool,
    only_pmcgx: bool,
    blk: Option<(&'static str, u32)>,
    x_bf16: bool,
    y_bf16: bool,
    o_bf16: bool,
) -> Vec<(&'static str, usize)> {
    let mut defs = vec![("PTR_PREFILL", 1)];
    if !mx8 {
        defs.push(("DTR_FORCE_FP16", 1));
    }
    if only_pmcgx {
        defs.push(("PTR_PRE_ONLY_PMCGX", 1));
    }
    if let Some((name, val)) = blk {
        defs.push((name, val as usize));
    }
    io_defs(defs, x_bf16, y_bf16, o_bf16)
}

pub(crate) fn is_k2_form(k2: u32, book: u32) -> bool {
    book == 3 || !k2.is_multiple_of(2)
}

pub(crate) fn arg_bits(bits: u32, book: u32) -> u32 {
    if is_k2_form(bits, book) {
        bits
    } else {
        bits / 2
    }
}

pub(crate) fn find_matmul(tree: &Tree, at: T, skip: Option<T>, depth: usize) -> Option<T> {
    if Some(at) == skip || depth == 0 {
        return None;
    }
    let node = tree.node(at);
    if node.term == tessera_lower::Term::Op(tessera_graph::Op::Matmul) {
        return Some(at);
    }
    if tree.leaf(at)
        || matches!(
            node.term,
            tessera_lower::Term::Op(tessera_graph::Op::Select(_))
        )
    {
        return None;
    }
    for &arg in &node.args {
        if let Some(mm) = find_matmul(tree, arg, skip, depth - 1) {
            return Some(mm);
        }
    }
    None
}

fn trellis_drafts(tree: &Tree, at: T, d: &Dense, epi: Epi) -> Option<Result<Vec<Draft>, String>> {
    let (m, n, k, turned) = (d.m, d.n, d.k, d.turned());
    let rule = if turned {
        "trellis_turned"
    } else {
        "trellis_mma"
    };
    let pre_min_rows = tree.knobs.get(rule, "prefill_min_rows").unwrap_or(17);
    if m >= pre_min_rows {
        let mm = find_matmul(tree, at, None, 12).unwrap_or(at);
        let cfg = prep_fuse::PrepCfg {
            mx8: tree.compute_at(mm) == Compute::Bf16 && !is_k2_form(d.k2, d.book),
            rocm: RocmSource(None),
            prep_blk: tree.knobs.get(rule, "prep_min_blocks").map(|v| v as u32),
            red_blk: tree.knobs.get(rule, "reduce_min_blocks").map(|v| v as u32),
        };
        return Some(prep_fuse::plan_trellis_pre(tree, at, d, epi, cfg));
    }
    if epi.mode != 0 {
        return None;
    }
    let ks = dtr_ks(m, n, k, tree, rule);
    let tile = match tree.knobs.get(rule, "tile_rows") {
        Some(8) => 8,
        Some(16) => 16,
        Some(32) => 32,
        Some(v) => return Some(Err(format!("tile_rows={v} (requires 8, 16, or 32)"))),
        None => dtr_tile(m),
    };
    let mma = TrellisMma {
        m,
        n,
        k,
        ks,
        tile,
        min_blocks: tree.knobs.get(rule, "min_blocks").map(|v| v as u32),
        bits: d.k2,
        book: d.book,
        turned,
        y_bf16: d.y_bf16,
        rocm: RocmSource(None),
        x_bf16: d.x_bf16,
        form: d.form,
    };
    let reads = [d.x, d.w].into_iter().chain(d.turn.into_iter().flatten());
    let mut draft = Draft::new(mma, reads, m * n);
    if ks > 1 {
        draft = draft
            .scratch(ks * m * n)
            .counters((n / BLOCK) * m.div_ceil(tile));
    }
    Some(Ok(vec![draft]))
}

pub(crate) fn dense_pick(tree: &Tree, at: T) -> Option<Dense> {
    let d = Dense::find_half(tree, at, BLOCK, true)?.ok()?;
    let mm = find_matmul(tree, at, None, 12).unwrap_or(at);
    if tree.compute_at(mm) == Compute::Exact && is_k2_form(d.k2, d.book) {
        return None;
    }
    Some(d)
}

/// Rotated or plain dense trellis matmul.
fn eval_trellis(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let Some((d, epi)) = match_cuda_site(tree, at, dense_pick) else {
        return Dense::find_half(tree, at, BLOCK, true).and_then(|r| r.err().map(Err));
    };
    trellis_drafts(tree, at, &d, epi)
}

cuda_rule!("trellis_mma", check = eval_trellis);
