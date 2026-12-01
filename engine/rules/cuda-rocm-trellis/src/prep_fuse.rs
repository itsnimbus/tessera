//! Fused CUDA/ROCm trellis prep (norm + multi-output) and direct xpre chains.

use super::{
    TrellisPreMma, TrellisPrep, TrellisRedEpi, cuda_pre_ks, dense_pick, dtr_needs, dtr_pre_tile,
    prefill_dtr_defs,
};
use crate::f32_only;
use tessera_device::epilogue::{self, EPI_ROT_OUT, EPI_SILU_MUL, EPI_SLOT_SHIFT};
use tessera_graph::{Order, Stage};
use tessera_linear::Dense;
use tessera_linear::io::{BLOCK, RocmSource, THREADS, pick_divisor, rocm_needs, x_accepts};
use tessera_linear::{Epi, is_io, match_cuda_site, match_epi_site};
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Compute, Draft, Kernel, Launch, Load, Read, Shape, Source, Step, T, Term, Tree,
};

const PREP_FUSE: &str = include_str!("prep_fuse.cu");

tessera_device::device_module!(pub(crate) prep_fuse_cuda, prep_fuse_source_with = Cuda("prep_fuse.kernel", PREP_FUSE));

tessera_device::device_module!(pub(crate) prep_fuse_rocm = Rocm("prep_fuse.kernel", PREP_FUSE));

fn prep_fuse_source(p: &TrellisPrepFused) -> Source {
    if p.rocm {
        return tessera_lower::Source::rocm(prep_fuse_rocm(), "dtr_prep_fused");
    }
    prep_fuse_source_with(
        if p.mx8 {
            "dtr_prep_fused"
        } else {
            "dtr_prep_fused_f16"
        },
        prefill_dtr_defs(
            p.mx8,
            false,
            p.min_blocks.map(|v| ("DTR_PREP_BLK", v)),
            p.x_bf16,
            false,
            false,
        ),
    )
}

fn pre_len(m: usize, k: usize) -> usize {
    m.div_ceil(64) * (k / BLOCK) * 8 * 512
}

fn prep_fused_name(p: &TrellisPrepFused) -> &'static str {
    match (p.rocm, p.flags & 32 != 0, p.flags & 16 != 0, p.count) {
        (true, true, true, _) => "rocm_trellis_prep_ln",
        (true, true, false, 1) => "rocm_trellis_prep_rms",
        (true, true, false, 2) => "rocm_trellis_prep_rms2",
        (true, true, false, _) => "rocm_trellis_prep_rms3",
        (true, false, _, 2) => "rocm_trellis_prep_pair",
        (true, false, _, _) => "rocm_trellis_prep_multi",
        (false, true, true, _) => "trellis_prep_ln",
        (false, true, false, 1) => "trellis_prep_rms",
        (false, true, false, 2) => "trellis_prep_rms2",
        (false, true, false, _) => "trellis_prep_rms3",
        (false, false, _, 2) => "trellis_prep_pair",
        (false, false, _, _) => "trellis_prep_multi",
    }
}

/// Fused norm and multi-output trellis input rotation.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = prep_fused_name(self),
    sizes = [self.m, self.k, self.count],
    work = self.m * self.k * self.count,
    accepts = prep_fused_accepts,
    emits = f32_only,
    needs = if self.rocm { rocm_needs(4096, THREADS, true) } else { dtr_needs(4096) },
    order = Order::PerConfig,
    source = prep_fuse_source(self),
    launches = prep_fused_launches,
    load = prep_fused_load,
    load_key = tessera_lower::load_key((
        self.m, self.k, self.count, self.flags, self.min_blocks, self.mx8, self.x_bf16, self.rocm,
    )),
    shared,
    unproven,
)]
struct TrellisPrepFused {
    m: usize,
    k: usize,
    count: usize,
    eps: f32,
    flags: u32,
    min_blocks: Option<u32>,
    mx8: bool,
    x_bf16: bool,
    rocm: bool,
}

fn prep_fused_accepts(p: &TrellisPrepFused, input: usize, form: &dyn Stored) -> bool {
    if input == 0 {
        return x_accepts(p.x_bf16, form);
    }
    let mut idx = 1;
    if (p.flags & 1) != 0 {
        if input == idx {
            return x_accepts((p.flags & 2) != 0, form);
        }
        idx += 1;
    }
    if (p.flags & 4) != 0 && input == idx {
        return x_accepts((p.flags & 8) != 0, form);
    }
    form.name() == "f32"
}

fn prep_fused_load(p: &TrellisPrepFused, _: usize) -> Option<Load> {
    let share = p.count.max(1) as f64;
    let across = if (p.flags & 32) != 0 { 1 } else { p.k / BLOCK };
    let x_elem = if p.x_bf16 { 2 } else { 4 };
    let mut reads = vec![(x_elem * p.m * p.k) as f64 / share];
    if (p.flags & 1) != 0 {
        reads.push((if (p.flags & 2) != 0 { 2 } else { 4 } * p.k) as f64 / share);
    }
    if (p.flags & 4) != 0 {
        reads.push((if (p.flags & 8) != 0 { 2 } else { 4 } * p.k) as f64 / share);
    }
    if (p.flags & 64) != 0 {
        for _ in 0..p.count {
            reads.push((4 * p.k) as f64 / share);
        }
    }
    Some(Load {
        threads: across * p.m.div_ceil(8) * THREADS,
        group: THREADS,
        trips: 1.0,
        reads,
        written: (p.m * p.k) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn prep_fused_launches(p: &TrellisPrepFused, step: &Step) -> Vec<Launch> {
    let across = if (p.flags & 32) != 0 { 1 } else { p.k / BLOCK };
    let shape = Shape::Grid {
        across,
        down: p.m.div_ceil(8),
        threads: THREADS,
    };
    let mut idx = 1;
    let w_norm = if (p.flags & 1) != 0 {
        let a = step.read(idx);
        idx += 1;
        a
    } else {
        step.read(0)
    };
    let b_norm = if (p.flags & 4) != 0 {
        let a = step.read(idx);
        idx += 1;
        a
    } else {
        step.read(0)
    };
    let turned = (p.flags & 64) != 0;
    let suh0 = if turned { step.read(idx) } else { step.read(0) };
    let suh1 = if turned && p.count >= 2 {
        step.read(idx + 1)
    } else if turned {
        step.read(idx)
    } else {
        step.read(0)
    };
    let suh2 = if turned && p.count >= 3 {
        step.read(idx + 2)
    } else if turned {
        step.read(idx)
    } else {
        step.read(0)
    };
    let args = vec![
        step.read(0),
        w_norm,
        b_norm,
        suh0,
        suh1,
        suh2,
        step.out(),
        Arg::count(p.m),
        Arg::count(p.k),
        Arg::value(&p.eps),
        Arg::count(p.count),
        Arg::value(&p.flags),
    ];
    vec![Launch { args, shape }]
}

/// Prefill trellis plan settings.
#[derive(Clone, Copy)]
pub struct PrepCfg {
    pub mx8: bool,
    pub rocm: RocmSource,
    pub prep_blk: Option<u32>,
    pub red_blk: Option<u32>,
}

#[derive(Clone, Copy)]
struct NormSpec {
    x: T,
    w: Option<T>,
    b: Option<T>,
    eps: f32,
    center: bool,
    x_bf16: bool,
}

#[derive(Clone, Copy, Default)]
struct EpiRead {
    mode: u32,
    other: Option<Read>,
    bias2: Option<Read>,
    y_bf16: bool,
    o_bf16: bool,
}

impl EpiRead {
    fn from_epi(epi: Epi) -> Self {
        Self {
            mode: epi.mode,
            other: epi.other.map(Read::Node),
            bias2: epi.bias2.map(Read::Node),
            y_bf16: epi.y_bf16,
            o_bf16: epi.o_bf16,
        }
    }
}

fn plain_1d(tree: &Tree, t: T, width: usize) -> Option<bool> {
    if tree.elements(t) != width || tree.node(t).shape.last() != Some(&width) {
        return None;
    }
    match tree.node(t).form.name() {
        "f32" => Some(false),
        "bf16" => Some(true),
        _ => None,
    }
}

fn match_norm_input(tree: &Tree, h: T, m: usize, k: usize, allow_bf16: bool) -> Option<NormSpec> {
    let len = m * k;
    let node = tree.node(h);
    if !is_io(node.form, allow_bf16) || tree.elements(h) != len || node.shape.last() != Some(&k) {
        return None;
    }
    let (norm_t, b) = if node.term == Term::Stage(Stage::Add) && node.args.len() == 2 {
        let (a, c) = (node.args[0], node.args[1]);
        let pair = if tree.elements(a) == len && plain_1d(tree, c, k).is_some() {
            Some((a, c))
        } else if tree.elements(c) == len && plain_1d(tree, a, k).is_some() {
            Some((c, a))
        } else {
            None
        };
        let (nt, bt) = pair?;
        if tree.root(nt) {
            return None;
        }
        (nt, Some(bt))
    } else {
        (h, None)
    };
    let n_node = tree.node(norm_t);
    if n_node.shape.last() != Some(&k) {
        return None;
    }
    let (src, w, eps) = match n_node.term {
        Term::Stage(Stage::RmsNorm { eps }) => {
            let wt = n_node.args[1];
            plain_1d(tree, wt, k)?;
            (n_node.args[0], Some(wt), eps)
        }
        Term::Stage(Stage::Rms { eps }) => (n_node.args[0], None, eps),
        _ => return None,
    };
    let (x, center) = if !tree.root(src) && tree.node(src).term == Term::Stage(Stage::Center) {
        let c_node = tree.node(src);
        if c_node.shape.last() != Some(&k) {
            return None;
        }
        (c_node.args[0], true)
    } else {
        (src, false)
    };
    if tree.elements(x) != len
        || tree.node(x).shape.last() != Some(&k)
        || !is_io(tree.node(x).form, allow_bf16)
    {
        return None;
    }
    let x_bf16 = allow_bf16 && tree.node(x).form.name() == "bf16";
    Some(NormSpec {
        x,
        w,
        b,
        eps,
        center,
        x_bf16,
    })
}

fn build_fused_prep(
    tree: &Tree,
    h: T,
    norm: Option<NormSpec>,
    suhs: &[T],
    [m, k]: [usize; 2],
    cfg: PrepCfg,
) -> Draft {
    let mut flags = 64u32;
    let mut reads = Vec::with_capacity(3 + suhs.len());
    let (eps, x_bf16) = if let Some(ns) = norm {
        flags |= 32;
        if ns.center {
            flags |= 16;
        }
        reads.push(Read::Node(ns.x));
        if let Some(w) = ns.w {
            flags |= 1;
            if tree.node(w).form.name() == "bf16" {
                flags |= 2;
            }
            reads.push(Read::Node(w));
        }
        if let Some(b) = ns.b {
            flags |= 4;
            if tree.node(b).form.name() == "bf16" {
                flags |= 8;
            }
            reads.push(Read::Node(b));
        }
        (ns.eps, ns.x_bf16)
    } else {
        reads.push(Read::Node(h));
        (
            0.0,
            !cfg.rocm.is_some() && tree.node(h).form.name() == "bf16",
        )
    };
    for &s in suhs {
        reads.push(Read::Node(s));
    }
    let kernel = TrellisPrepFused {
        m,
        k,
        count: suhs.len(),
        eps,
        flags,
        min_blocks: cfg.prep_blk,
        mx8: !cfg.rocm.is_some() && cfg.mx8,
        x_bf16,
        rocm: cfg.rocm.is_some(),
    };
    Draft::new(kernel, reads, suhs.len() * pre_len(m, k))
}

/// Finds shared norm and multi-suh prep for rotated trellis readers.
fn shared_prep_plan(
    tree: &Tree,
    at: T,
    h: T,
    [m, k]: [usize; 2],
    cfg: PrepCfg,
    absorb_norm: bool,
) -> Option<(Draft, Vec<T>)> {
    if tree.outputs.iter().any(|(o, _)| *o == h) || tree.appends(h) {
        return None;
    }
    let mut direct = Vec::new();
    for i in (h.0 + 1)..(tree.len() as u32) {
        let t = T(i);
        if tree.node(t).args.contains(&h) {
            direct.push(t);
            if direct.len() > 3 {
                return None;
            }
        }
    }
    if direct.is_empty() {
        return None;
    }
    for &dr in &direct {
        let n = tree.node(dr);
        if tree.root(dr) || n.term != Term::Stage(Stage::Mul) || n.args.first() != Some(&h) {
            return None;
        }
    }
    let want_c = tree.compute_at(at);
    let allow_bf16 = !cfg.rocm.is_some();
    let mut found = 0usize;
    let mut suhs = Vec::with_capacity(direct.len());
    for i in (h.0 + 1)..(tree.len() as u32) {
        let t = T(i);
        let n = tree.node(t);
        if n.term != Term::Stage(Stage::Mul) {
            continue;
        }
        let Some(&prev) = n.args.first() else {
            continue;
        };
        if !matches!(
            tree.node(prev).term,
            Term::Stage(Stage::Hadamard { block }) if block as usize == BLOCK
        ) {
            continue;
        }
        let found_d = if cfg.rocm.is_some() {
            Dense::find_with(tree, t, BLOCK, allow_bf16)
        } else {
            Dense::find_half(tree, t, BLOCK, allow_bf16)
        };
        let Some(Ok(c)) = found_d else {
            continue;
        };
        let c_mx8 = want_c == Compute::Bf16 && c.book != 3 && c.k2.is_multiple_of(2);
        if c.x == h
            && c.m == m
            && c.k == k
            && tree.compute_at(t) == want_c
            && (cfg.rocm.is_some() || c_mx8 == cfg.mx8)
            && let Some([suh, _]) = c.turn
        {
            found += 1;
            suhs.push(suh);
        }
    }
    if found != direct.len() {
        return None;
    }
    suhs.sort_by_key(|t| t.0);
    suhs.dedup();
    // Fuse norm only when 8-row CTAs saturate SMs.
    let norm_fits_sm = m >= 384 && m * k >= 1_500_000;
    let can_absorb = absorb_norm && norm_fits_sm && direct.len() <= 2;
    let norm = if can_absorb {
        match_norm_input(tree, h, m, k, allow_bf16)
    } else {
        None
    };
    if norm.is_none() && suhs.len() < 2 {
        return None;
    }
    let draft = build_fused_prep(tree, h, norm, &suhs, [m, k], cfg);
    Some((draft, suhs))
}

fn plain_prep_draft(d: &Dense, cfg: PrepCfg) -> Draft {
    let suh = d.turn.map(|[u, _]| u);
    let reads = [d.x].into_iter().chain(suh).map(Read::Node);
    let prep = TrellisPrep {
        m: d.m,
        k: d.k,
        min_blocks: cfg.prep_blk,
        turned: d.turned(),
        mx8: !cfg.rocm.is_some() && cfg.mx8,
        x_bf16: !cfg.rocm.is_some() && d.x_bf16,
        rocm: cfg.rocm,
    };
    Draft::new(prep, reads, pre_len(d.m, d.k))
}

fn rocm_pre_tile(m: usize, n: usize) -> usize {
    let tail_ok = m >= 512 || m.is_multiple_of(256) || (m % 256) >= 192;
    if m >= 256 && tail_ok && m.div_ceil(256) * (n / BLOCK) >= 40 {
        256
    } else if m > 64 {
        128
    } else {
        64
    }
}

fn rocm_pre_ks(m: usize, n: usize, k: usize) -> usize {
    let ibs = k / BLOCK;
    let tile = rocm_pre_tile(m, n);
    let base = (n / BLOCK) * m.div_ceil(tile);
    if tile == 256 || ibs < 8 || base >= 64 {
        return 1;
    }
    let cap = if base <= 8 { 8 } else { 4 }.min(ibs / 2);
    let want = 64usize.div_ceil(base).clamp(1, cap);
    pick_divisor(ibs, want, cap)
}

/// Dense trellis site for ROCm rules.
pub fn rocm_dense_pick(tree: &Tree, at: T) -> Option<Dense> {
    Dense::find(tree, at, BLOCK)?.ok()
}

fn resolve_tile(tree: &Tree, rule: &str, m: usize, n: usize, rocm: bool) -> Result<usize, String> {
    if rocm {
        return Ok(rocm_pre_tile(m, n));
    }
    let custom_large = tree.knobs.get(rule, "prefill_large_rows");
    let custom_groups = tree.knobs.get(rule, "prefill_min_groups");
    match tree.knobs.get(rule, "prefill_tile") {
        Some(32) => Ok(32),
        Some(64) => Ok(64),
        Some(128) => Ok(128),
        Some(v) => Err(format!("prefill_tile={v} (requires 32, 64, or 128)")),
        None if custom_large.is_none() && custom_groups.is_none() => Ok(dtr_pre_tile(m, n)),
        None => {
            let large = custom_large.unwrap_or(128);
            let groups = custom_groups.unwrap_or(48);
            if m >= large && m.div_ceil(128) * (n / BLOCK) >= groups {
                Ok(128)
            } else {
                Ok(64)
            }
        }
    }
}

fn resolve_blk(tree: &Tree, rule: &str, tile: usize, d: &Dense, rocm: bool) -> Option<u32> {
    if rocm {
        return None;
    }
    match (tile, d.bits, d.book, d.turned()) {
        (128, 4, 0, true) => tree
            .knobs
            .get(rule, "t16_min_blocks")
            .or_else(|| tree.knobs.get(rule, "min_blocks")),
        (64, 4, 0, true) => tree
            .knobs
            .get(rule, "t8_min_blocks")
            .or_else(|| tree.knobs.get(rule, "min_blocks")),
        _ => tree.knobs.get(rule, "min_blocks"),
    }
    .map(|v| v as u32)
}

#[allow(
    clippy::too_many_arguments,
    reason = "trellis draft builder takes site and epilogue state"
)]
fn append_trellis_drafts(
    drafts: &mut Vec<Draft>,
    tree: &Tree,
    d: &Dense,
    xpre: Read,
    xslot: u32,
    epi: EpiRead,
    rot_out: Option<T>,
    cfg: PrepCfg,
) -> Result<usize, String> {
    let (m, n, k, turned) = (d.m, d.n, d.k, d.turned());
    let rule = if turned {
        "trellis_turned"
    } else {
        "trellis_mma"
    };
    let tile = resolve_tile(tree, rule, m, n, cfg.rocm.is_some())?;
    let ks = if d.bits == 4 && d.book == 0 && turned {
        if cfg.rocm.is_some() {
            rocm_pre_ks(m, n, k)
        } else {
            cuda_pre_ks(tree, rule, m, n, k, tile)
        }
    } else {
        1
    };
    let pre_blk = resolve_blk(tree, rule, tile, d, cfg.rocm.is_some());
    let svh = d.turn.map(|[_, v]| Read::Node(v));
    let out_len = if rot_out.is_some() {
        pre_len(m, n)
    } else {
        m * n
    };
    let slot_bits = xslot << EPI_SLOT_SHIFT;
    let mx8 = !cfg.rocm.is_some() && cfg.mx8;
    let bits = if cfg.rocm.is_some() { d.bits } else { d.k2 };
    if ks > 1 {
        let mma_idx = drafts.len();
        let mma = TrellisPreMma {
            m,
            n,
            k,
            ks,
            tile,
            min_blocks: pre_blk,
            bits,
            book: d.book,
            turned,
            y_bf16: false,
            rocm: cfg.rocm,
            mx8,
            mode: slot_bits,
            o_bf16: false,
            rot_out: false,
            form: d.form,
        };
        drafts.push(Draft::new(mma, [xpre, Read::Node(d.w)], ks * m * n));
        let r_mode = epi.mode | if rot_out.is_some() { EPI_ROT_OUT } else { 0 };
        let red = TrellisRedEpi {
            m,
            n,
            ks,
            turned,
            mode: r_mode,
            mx8,
            min_blocks: cfg.red_blk,
            y_bf16: rot_out.is_none() && epi.y_bf16,
            o_bf16: epi.o_bf16,
            rocm: cfg.rocm,
        };
        let r_reads = [Read::Draft(mma_idx)]
            .into_iter()
            .chain(svh)
            .chain(epi.other)
            .chain(epi.bias2)
            .chain(rot_out.map(Read::Node));
        let red_idx = drafts.len();
        drafts.push(Draft::new(red, r_reads, out_len));
        return Ok(red_idx);
    }
    let m_reads = [xpre, Read::Node(d.w)]
        .into_iter()
        .chain(svh)
        .chain(epi.other)
        .chain(epi.bias2)
        .chain(rot_out.map(Read::Node));
    let mma_idx = drafts.len();
    let mma = TrellisPreMma {
        m,
        n,
        k,
        ks: 1,
        tile,
        min_blocks: pre_blk,
        bits,
        book: d.book,
        turned,
        y_bf16: rot_out.is_none() && epi.y_bf16,
        rocm: cfg.rocm,
        mx8,
        mode: epi.mode | slot_bits,
        o_bf16: epi.o_bf16,
        rot_out: rot_out.is_some(),
        form: d.form,
    };
    drafts.push(Draft::new(mma, m_reads, out_len));
    Ok(mma_idx)
}

fn try_fuse_chain(
    tree: &Tree,
    at: T,
    d: &Dense,
    d_epi: Epi,
    cfg: PrepCfg,
) -> Option<Result<Vec<Draft>, String>> {
    let [d_suh, _] = d.turn?;
    if tree.root(d.x) || tree.compute_at(d.x) != tree.compute_at(at) {
        return None;
    }
    let pick = if cfg.rocm.is_some() {
        rocm_dense_pick
    } else {
        dense_pick
    };
    let (p, p_epi) = if cfg.rocm.is_some() {
        match_epi_site(tree, d.x, pick)?
    } else {
        match_cuda_site(tree, d.x, pick)?
    };
    if p_epi.bias2.is_some()
        || !p.turned()
        || p.bits != 4
        || p.book != 0
        || d.book == 3
        || !d.k2.is_multiple_of(2)
        || p.m != d.m
        || p.n != d.k
    {
        return None;
    }
    let [p_suh, _] = p.turn?;
    let mut drafts = Vec::with_capacity(6);
    let (p_slot, p_read) = if epilogue::code(p_epi.mode) == EPI_SILU_MUL
        && let Some(up_t) = p_epi.other
        && !tree.root(up_t)
        && tree.compute_at(up_t) == tree.compute_at(at)
        && let Some(up) = pick(tree, up_t)
        && up.book != 3
        && up.k2.is_multiple_of(2)
        && up.x == p.x
        && up.m == p.m
        && up.n == p.n
        && up.k == p.k
        && let Some([up_suh, _]) = up.turn
    {
        let (prep_d, up_slot, gate_slot) =
            if let Some((pd, suhs)) = shared_prep_plan(tree, d.x, p.x, [p.m, p.k], cfg, true) {
                let us = suhs.iter().position(|&s| s == up_suh)? as u32;
                let gs = suhs.iter().position(|&s| s == p_suh)? as u32;
                (pd, us, gs)
            } else if up_suh == p_suh {
                (plain_prep_draft(&up, cfg), 0, 0)
            } else {
                let mut suhs = vec![up_suh, p_suh];
                suhs.sort_by_key(|t| t.0);
                let us = suhs.iter().position(|&s| s == up_suh)? as u32;
                let gs = suhs.iter().position(|&s| s == p_suh)? as u32;
                (
                    build_fused_prep(tree, p.x, None, &suhs, [p.m, p.k], cfg),
                    us,
                    gs,
                )
            };
        drafts.push(prep_d);
        let up_idx = match append_trellis_drafts(
            &mut drafts,
            tree,
            &up,
            Read::Draft(0),
            up_slot,
            EpiRead::default(),
            None,
            cfg,
        ) {
            Ok(i) => i,
            Err(e) => return Some(Err(e)),
        };
        let gate_epi = EpiRead {
            mode: p_epi.mode,
            other: Some(Read::Draft(up_idx)),
            bias2: None,
            y_bf16: false,
            o_bf16: false,
        };
        (gate_slot, gate_epi)
    } else {
        let (prep_d, p_slot) = if let Some((pd, suhs)) =
            shared_prep_plan(tree, d.x, p.x, [p.m, p.k], cfg, !tree.root(p.x))
        {
            let ps = suhs.iter().position(|&s| s == p_suh)? as u32;
            (pd, ps)
        } else {
            (plain_prep_draft(&p, cfg), 0)
        };
        drafts.push(prep_d);
        let p_read = EpiRead {
            mode: p_epi.mode,
            other: p_epi.other.map(Read::Node),
            bias2: None,
            y_bf16: false,
            o_bf16: p_epi.o_bf16,
        };
        (p_slot, p_read)
    };
    let xpre_next = match append_trellis_drafts(
        &mut drafts,
        tree,
        &p,
        Read::Draft(0),
        p_slot,
        p_read,
        Some(d_suh),
        cfg,
    ) {
        Ok(i) => i,
        Err(e) => return Some(Err(e)),
    };
    if let Err(e) = append_trellis_drafts(
        &mut drafts,
        tree,
        d,
        Read::Draft(xpre_next),
        0,
        EpiRead::from_epi(d_epi),
        None,
        cfg,
    ) {
        return Some(Err(e));
    }
    Some(Ok(drafts))
}

/// Plans prefill trellis drafts with fused prep and chains.
pub fn plan_trellis_pre(
    tree: &Tree,
    at: T,
    d: &Dense,
    epi: Epi,
    cfg: PrepCfg,
) -> Result<Vec<Draft>, String> {
    if let Some(fused) = try_fuse_chain(tree, at, d, epi, cfg) {
        return fused;
    }
    let (prep_d, slot) = if let Some([my_suh, _]) = d.turn
        && let Some((pd, suhs)) = shared_prep_plan(tree, at, d.x, [d.m, d.k], cfg, !tree.root(d.x))
        && let Some(pos) = suhs.iter().position(|&s| s == my_suh)
    {
        (pd, pos as u32)
    } else {
        (plain_prep_draft(d, cfg), 0)
    };
    let mut drafts = vec![prep_d];
    append_trellis_drafts(
        &mut drafts,
        tree,
        d,
        Read::Draft(0),
        slot,
        EpiRead::from_epi(epi),
        None,
        cfg,
    )?;
    Ok(drafts)
}
