//! CUDA and ROCm trellis matmul rules. Linking registers them.

#[cfg(test)]
mod knobs_test;
mod mma;
pub(crate) mod moe;
mod moe_decode;
mod moe_prefill;
mod moe_split;
#[cfg(test)]
mod moe_split_test;
mod prep_fuse;
#[cfg(test)]
mod prep_fuse_test;
mod reduce;
mod relu2;
mod shared_relu2;
#[cfg(test)]
mod shared_relu2_test;
#[cfg(test)]
mod source_test;
mod tune;

use tune::{DtrTune, PreSkTune};

pub use mma::{TrellisMma, TrellisPreMma};
pub use prep_fuse::{PrepCfg, plan_trellis_pre, rocm_dense_pick};
pub(crate) use reduce::{TrellisPrep, TrellisRedEpi};
pub(crate) use tessera_device::{Backend, cuda_rule, f32_only, io_defs, needs};
use tessera_linear::Dense;
use tessera_linear::io::{BLOCK, RocmSource, cuda_needs, pick_divisor};
use tessera_linear::{Epi, match_cuda_site};
use tessera_lower::{Arg, Compute, Draft, Kernel, Launch, Load, Needs, Shape, Step, T, Tree};

const TRELLIS: &str = include_str!("mma.cu");
const PREFILL: &str = include_str!("prefill.cu");
pub(crate) const DTR_SMEM: usize = 4096 * 4;

tessera_device::device_module!(pub(crate) trellis_source, pub(crate) trellis_source_with = Cuda("trellis.kernel", TRELLIS));
tessera_device::device_module!(pub(crate) prefill_source, pub(crate) prefill_source_with = Cuda("prefill.kernel", PREFILL));

/// Split groups a matmul of 16 rows or fewer targets.
pub(crate) const TARGET_GROUPS: usize = 288;

pub(crate) fn dtr_ks(m: usize, n: usize, k: usize, tree: &Tree, rule: &str) -> usize {
    let tune = DtrTune::of(&tree.knobs, rule);
    let ibs = k / BLOCK;
    if let Some(want) = tune.splits() {
        let cap = ibs.clamp(1, 16);
        return pick_divisor(ibs, want.clamp(1, cap), cap);
    }
    if m > tune.split_max_rows() || ibs <= 1 {
        return 1;
    }
    let ob = n / BLOCK;
    let small_rows = tune.small_rows();
    let mid_rows = tune.mid_rows();
    let target = if m <= small_rows {
        tune.target_small()
    } else if m <= mid_rows {
        tune.target_mid()
    } else {
        tune.target_large()
    };
    let cap_limit = if m <= mid_rows {
        tune.split_cap_mid()
    } else {
        tune.split_cap_large()
    };
    let cap = cap_limit.min(ibs);
    let want = target.div_ceil(ob).clamp(1, cap);
    pick_divisor(ibs, want, cap)
}

pub(crate) fn dtr_pre_tile(tree: &Tree, rule: &str, m: usize, n: usize) -> usize {
    let tune = DtrTune::of(&tree.knobs, rule);
    let tile32_max = tune.prefill_tile32_max_rows();
    let wide_rows = tune.prefill_wide_rows();
    let wide_cols = tune.prefill_wide_cols();
    let large = tune.prefill_large_rows();
    let groups = tune.prefill_min_groups();
    if m <= tile32_max {
        32
    } else if (m > wide_rows && n >= wide_cols)
        || (m >= large && m.div_ceil(128) * (n / BLOCK) >= groups)
    {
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
    let pre = PreSkTune::of(&tree.knobs);
    let dtr = DtrTune::of(&tree.knobs, rule);
    let ibs = k / BLOCK;
    if let Some(want) = pre.splits().or_else(|| dtr.splits()) {
        let cap = want.min((ibs / 2).max(1));
        return pick_divisor(ibs, want.min(cap), cap);
    }
    if ibs < pre.min_ibs() {
        return 1;
    }
    let base = (n / BLOCK) * m.div_ceil(tile);
    if base >= pre.max_base() {
        return 1;
    }
    let max_k = if base <= pre.mid_base() {
        pre.cap_small()
    } else if tile == 128 {
        pre.cap_t128()
    } else {
        pre.cap()
    };
    let cap = max_k.min((ibs / 2).max(1));
    pick_divisor(ibs, pre.target().div_ceil(base).clamp(1, cap), cap)
}

pub(crate) fn dtr_tile(tree: &Tree, rule: &str, m: usize) -> usize {
    let tune = DtrTune::of(&tree.knobs, rule);
    if m <= tune.tile8_max_rows() {
        8
    } else if m <= tune.tile16_max_rows() {
        16
    } else {
        32
    }
}

pub(crate) fn dtr_needs(bytes: usize) -> Needs {
    Needs {
        fp16_tile: true,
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
    let tune = DtrTune::of(&tree.knobs, rule);
    if m >= tune.prefill_min_rows() {
        let mm = find_matmul(tree, at, None, 12).unwrap_or(at);
        let cfg = prep_fuse::PrepCfg {
            mx8: tree.compute_at(mm) == Compute::Bf16 && !is_k2_form(d.k2, d.book),
            rocm: RocmSource(None),
            prep_blk: tune.prep_min_blocks().map(|v| v as u32),
            red_blk: tune.reduce_min_blocks().map(|v| v as u32),
        };
        return Some(prep_fuse::plan_trellis_pre(tree, at, d, epi, cfg));
    }
    if epi.mode != 0 {
        return None;
    }
    let ks = dtr_ks(m, n, k, tree, rule);
    let tile = match tune.tile_rows() {
        Some(8) => 8,
        Some(16) => 16,
        Some(32) => 32,
        Some(v) => return Some(Err(format!("tile_rows={v} (requires 8, 16, or 32)"))),
        None => dtr_tile(tree, rule, m),
    };
    let mma = TrellisMma {
        m,
        n,
        k,
        ks,
        tile,
        min_blocks: tune.min_blocks().map(|v| v as u32),
        bits: d.k2,
        book: d.book,
        turned,
        y_bf16: d.y_bf16,
        rocm: RocmSource(None),
        x_bf16: d.x_bf16,
        form: d.form,
    };
    Some(Ok(vec![trellis_mma_draft(d, mma)]))
}

/// Builds a fused split-K draft for `TrellisMma`.
pub fn trellis_mma_draft(d: &Dense, mma: TrellisMma) -> Draft {
    let (m, n, ks, tile) = (mma.m, mma.n, mma.ks, mma.tile);
    let reads = [d.x, d.w].into_iter().chain(d.turn.into_iter().flatten());
    let mut draft = Draft::new(mma, reads, m * n);
    if ks > 1 {
        draft = draft
            .scratch(ks * m * n)
            .counters((n / BLOCK) * m.div_ceil(tile));
    }
    draft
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

pub(crate) fn max_tiles(rows: usize, count: usize, bm: usize) -> usize {
    (rows / bm + count + 1).min(rows)
}

pub(crate) fn meta_len(rows: usize, count: usize, bm: usize) -> usize {
    1 + 3 * max_tiles(rows, count, bm) + rows + 2 * (count + 1)
}

pub(crate) fn pre_len(rows: usize, count: usize, k: usize, bm: usize) -> usize {
    max_tiles(rows, count, bm) * (k / BLOCK) * (bm / 8) * 512
}

pub(crate) fn pre_smem(bm: usize, mx8: bool) -> usize {
    match (mx8, bm) {
        (true, 128) => 2 * 16 * 272 * 4 + 1536 * 4,
        (true, _) => 2 * 8 * 272 * 4 + 2048 * 4,
        (false, _) => ((bm / 8) * 512 * 4 + 2048 * 4).max(25088),
    }
}

pub(crate) fn pre_name(turned: bool, mx8: bool, bm: usize) -> &'static str {
    match (bm, mx8, turned) {
        (128, true, true) => "picked_pre16_t",
        (128, true, false) => "picked_pre16",
        (128, false, true) => "picked_pre16_f16_t",
        (128, false, false) => "picked_pre16_f16",
        (_, true, true) => "picked_pre8_t",
        (_, true, false) => "picked_pre8",
        (_, false, true) => "picked_pre8_f16_t",
        (_, false, false) => "picked_pre8_f16",
    }
}

pub(crate) fn prep_entry(dual: bool, mx8: bool, x_bf16: bool) -> &'static str {
    match (dual, mx8, x_bf16) {
        (true, true, true) => "ptr_prep2_bf16",
        (true, true, false) => "ptr_prep2",
        (true, false, true) => "ptr_prep2_f16_bf16",
        (true, false, false) => "ptr_prep2_f16",
        (false, true, true) => "ptr_prep_bf16",
        (false, true, false) => "ptr_prep",
        (false, false, true) => "ptr_prep_f16_bf16",
        (false, false, false) => "ptr_prep_f16",
    }
}

pub(crate) fn pre_bf16_entry(
    base: &'static str,
    y_bf16: bool,
    o_bf16: bool,
    mw_bf16: bool,
) -> &'static str {
    let suffix = match (mw_bf16, y_bf16, o_bf16) {
        (true, _, true) => "_omwb",
        (true, _, false) => "_mwb",
        (false, true, true) => "_yob",
        (false, true, false) => "_yb",
        (false, false, true) => "_ob",
        (false, false, false) => return base,
    };
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    static NAMES: OnceLock<Mutex<HashMap<(&'static str, &'static str), &'static str>>> =
        OnceLock::new();
    let mut map = NAMES.get_or_init(Default::default).lock().unwrap();
    map.entry((base, suffix))
        .or_insert_with(|| Box::leak(format!("{base}{suffix}").into_boxed_str()))
}

/// Vectorized F32-to-BF16 cast after F32-accumulated MoE Mix.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "picked_trellis_cast_bf16",
    sizes = [self.len],
    work = self.len,
    accepts = form.name() == "f32",
    emits = form.name() == "bf16",
    needs = needs(Backend::Cuda, 0, 256),
    source = prefill_source_with("ptr_cast_bf16", vec![("PTR_PREFILL", 1), ("PTR_CAST_ONLY", 1)]),
    launches = cast_bf16_launches,
    load = cast_bf16_load,
    load_key = tessera_lower::load_key(self.len),
)]
pub(crate) struct PtrCastBf16 {
    pub(crate) len: usize,
}

fn cast_bf16_launches(k: &PtrCastBf16, step: &Step) -> Vec<Launch> {
    let n_v4 = k.len / 4;
    vec![Launch {
        args: vec![step.read(0), step.out(), Arg::count(n_v4)],
        shape: Shape::Grid {
            across: n_v4.div_ceil(256),
            down: 1,
            threads: 256,
        },
    }]
}

fn cast_bf16_load(k: &PtrCastBf16, _: usize) -> Option<Load> {
    Some(Load {
        reads: vec![(4 * k.len) as f64],
        written: (2 * k.len) as f64,
        threads: (k.len / 4).div_ceil(256) * 256,
        group: 256,
        trips: 1.0,
        flight: 512.0,
        ..Load::default()
    })
}

cuda_rule!("trellis_mma", check = eval_trellis);
