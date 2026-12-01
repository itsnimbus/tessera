//! Multi-output streaming MXFP8 matmul sharing one input activation.

use super::mx8::{MX8_R64_SMEM, MxIo, Mxfp8Prep, mx8_defs, mxfp8_pre_len, r64_is_k512};
use super::{linear_source_with, mx8_source_with};
use crate::{io_defs, needs};
use tessera_device::Backend;
use tessera_graph::{Order, Stage};
use tessera_linear::io::{pick_divisor, x_accepts};
use tessera_linear::{MatmulBase, check_mm_base_with};
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Compute, Draft, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Term, Tree,
};

/// Two or three sibling MXFP8 projections launched on one grid.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_mm_mxfp8_multi",
    sizes = [self.m, self.total_n(), self.k],
    work = self.m * self.total_n() * self.k,
    accepts = multi_accepts,
    emits = multi_emits,
    emits_at = multi_emits_at,
    needs = multi_needs(self),
    order = Order::PerConfig,
    source = multi_source,
    load = multi_load,
    load_key = tessera_lower::load_key((
        self.count,
        self.m,
        self.ns,
        self.k,
        self.ks,
        self.tier,
        self.dbuf,
        self.x_bf16,
        self.y_bf16,
        self.min_blocks,
    )),
    launches = multi_launches,
    unproven,
)]
struct FastMmMulti {
    count: u8,
    m: usize,
    ns: [usize; 3],
    k: usize,
    ks: usize,
    tier: u8,
    dbuf: bool,
    x_bf16: bool,
    y_bf16: bool,
    min_blocks: Option<u32>,
    form: &'static dyn Stored,
}

impl FastMmMulti {
    fn total_n(self) -> usize {
        self.ns[..self.count as usize].iter().sum()
    }

    fn entry(self) -> &'static str {
        let k512 = r64_is_k512(self.k, self.ks);
        match (self.tier, self.dbuf, self.count, self.ks > 1, k512) {
            (0, _, 2, false, _) => "tessera_mm_mxfp8_r8_m2",
            (0, _, 3, false, _) => "tessera_mm_mxfp8_r8_m3",
            (1, _, 2, false, _) => "tessera_mm_mxfp8_r16_m2",
            (1, _, 3, false, _) => "tessera_mm_mxfp8_r16_m3",
            (2, _, 2, false, _) => "tessera_mm_mxfp8_r32_m2",
            (2, _, 3, false, _) => "tessera_mm_mxfp8_r32_m3",
            (3, false, 2, false, _) => "tessera_mm_mxfp8_r64_m2",
            (3, false, 3, false, _) => "tessera_mm_mxfp8_r64_m3",
            (3, true, 2, false, _) => "tessera_mm_mxfp8_r64_dbuf_m2",
            (3, true, 3, false, _) => "tessera_mm_mxfp8_r64_dbuf_m3",
            (4, _, 2, false, true) => "tessera_mm_mxfp8_r64_mx8_m2",
            (4, _, 3, false, true) => "tessera_mm_mxfp8_r64_mx8_m3",
            (4, _, 2, false, false) => "tessera_mm_mxfp8_r64_mx8_k256_m2",
            (4, _, 3, false, false) => "tessera_mm_mxfp8_r64_mx8_k256_m3",
            (0, _, 2, true, _) => "tessera_mm_mxfp8_r8_m2_sk",
            (0, _, 3, true, _) => "tessera_mm_mxfp8_r8_m3_sk",
            (1, _, 2, true, _) => "tessera_mm_mxfp8_r16_m2_sk",
            (1, _, 3, true, _) => "tessera_mm_mxfp8_r16_m3_sk",
            (2, _, 2, true, _) => "tessera_mm_mxfp8_r32_m2_sk",
            (2, _, 3, true, _) => "tessera_mm_mxfp8_r32_m3_sk",
            (3, false, 2, true, _) => "tessera_mm_mxfp8_r64_m2_sk",
            (3, false, 3, true, _) => "tessera_mm_mxfp8_r64_m3_sk",
            (3, true, 2, true, _) => "tessera_mm_mxfp8_r64_dbuf_m2_sk",
            (3, true, 3, true, _) => "tessera_mm_mxfp8_r64_dbuf_m3_sk",
            (4, _, 2, true, true) => "tessera_mm_mxfp8_r64_mx8_m2_sk",
            (4, _, 3, true, true) => "tessera_mm_mxfp8_r64_mx8_m3_sk",
            (4, _, 2, true, false) => "tessera_mm_mxfp8_r64_mx8_k256_m2_sk",
            (4, _, 3, true, false) => "tessera_mm_mxfp8_r64_mx8_k256_m3_sk",
            _ => unreachable!("multi supports 2 or 3 outputs"),
        }
    }
}

fn multi_needs(k: &FastMmMulti) -> Needs {
    let split_pad = if k.ks > 1 { 16 } else { 0 };
    if k.tier == 4 {
        return Needs {
            dynamic_shared: MX8_R64_SMEM,
            mxfp8_tile: true,
            ..needs(Backend::Cuda, split_pad, 256)
        };
    }
    if k.tier == 3 {
        if k.dbuf {
            return Needs {
                bf16_tile: true,
                mxfp8_tile: true,
                dynamic_shared: super::MX64_DBUF_SMEM,
                ..needs(Backend::Cuda, split_pad, 256)
            };
        }
        return Needs {
            bf16_tile: true,
            ..needs(Backend::Cuda, super::MX64_SMEM + split_pad, 256)
        };
    }
    let mult = if k.k.is_multiple_of(512) { 2 } else { 1 };
    Needs {
        bf16_tile: true,
        ..needs(Backend::Cuda, mult * 16 * 140 * 4 + split_pad, 128)
    }
}

fn multi_accepts(k: &FastMmMulti, input: usize, form: &dyn Stored) -> bool {
    if input == 0 {
        if k.tier == 4 {
            form.name() == "f32"
        } else {
            x_accepts(k.x_bf16, form)
        }
    } else {
        form.name() == k.form.name()
    }
}

fn multi_emits(k: &FastMmMulti, form: &dyn Stored) -> bool {
    x_accepts(k.y_bf16, form)
}

fn multi_emits_at(k: &FastMmMulti, output: usize, form: &dyn Stored) -> bool {
    if output < k.count as usize {
        x_accepts(k.y_bf16, form)
    } else {
        true
    }
}

fn multi_source(k: &FastMmMulti) -> Source {
    if k.tier == 4 {
        return mx8_source_with(
            k.entry(),
            mx8_defs(
                k.min_blocks.map(|v| ("MM_MX8_R64_BLK", v)),
                MxIo::F32,
                MxIo::from_flags(k.y_bf16, false),
                MxIo::F32,
            ),
        );
    }
    let def = match (k.tier, k.dbuf, k.ks > 1) {
        (0, _, false) => "MM_MX_R8_BLK",
        (1, _, false) => "MM_MX_R16_BLK",
        (2, _, false) => "MM_MX_R32_BLK",
        (_, true, false) => "MM_MX_R64_DBUF_BLK",
        (_, false, false) => "MM_MX_R64_BLK",
        (0, _, true) => "MM_MX_R8_SK_BLK",
        (1, _, true) => "MM_MX_R16_SK_BLK",
        (2, _, true) => "MM_MX_R32_SK_BLK",
        (_, true, true) => "MM_MX_R64_DBUF_SK_BLK",
        (_, false, true) => "MM_MX_R64_SK_BLK",
    };
    let mut defs = io_defs(
        k.min_blocks.map(|v| (def, v as usize)),
        k.x_bf16,
        k.y_bf16,
        false,
    );
    if k.tier < 3 && k.k.is_multiple_of(512) {
        defs.push(("MM_MX_DBUF", 1));
    }
    linear_source_with(k.entry(), defs)
}

fn multi_load(k: &FastMmMulti, _: usize) -> Option<Load> {
    let total_n = k.total_n();
    let (n_tile, threads) = if k.tier >= 3 { (64, 256) } else { (16, 128) };
    let gx = (total_n / n_tile) * k.ks;
    let x_elem = if k.x_bf16 { 2 } else { 4 };
    let y_elem = if k.y_bf16 { 2 } else { 4 };
    let mut reads = Vec::with_capacity(2 + k.count as usize);
    reads.push(if k.tier == 4 {
        (4 * mxfp8_pre_len(k.m, k.k)) as f64
    } else {
        (x_elem * k.m * k.k) as f64
    });
    for &n in &k.ns[..k.count as usize] {
        reads.push(k.form.bytes(n * k.k) as f64);
    }
    let mut written = (y_elem * k.m * total_n) as f64;
    if k.ks > 1 {
        let sk_bytes = (4 * k.ks * k.m * total_n) as f64;
        reads.push(sk_bytes);
        written += sk_bytes;
    }
    let k512 = k.tier == 4 && r64_is_k512(k.k, k.ks);
    let k_step = if k.tier == 4 {
        if k512 { 512.0 } else { 128.0 }
    } else {
        256.0
    };
    let mut load = Load {
        threads: gx * threads,
        group: threads,
        trips: k.k as f64 / (k_step * k.ks as f64),
        reads,
        written,
        flight: if k.tier == 4 { 16.0 } else { 1024.0 },
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    if k.tier == 4 {
        load.trip.fp8_flops = if k512 {
            (2 * 64 * 64 * 512 / 256) as f64
        } else {
            (2 * 64 * 64 * 128 / 256) as f64
        };
        load.trip.loads = if k512 { 10.25 } else { 3.0 };
        load.trip.width = 16.0;
    } else if k.tier == 3 && k.dbuf {
        load.trip.held = 80.0;
        load.trip.bf16_flops = (2 * 64 * 64 * 256 / 256) as f64;
        load.trip.loads = 20.25;
        load.trip.width = 16.0;
        load.trip.e4m3 = 128.0;
    } else if k.tier == 3 {
        load.trip.held = 80.0;
        load.trip.bf16_flops = (2 * 64 * 64 * 256 / 256) as f64;
        load.trip.loads = 20.25;
        load.trip.width = 16.0;
        load.trip.float = 128.0;
        load.trip.e4m3 = 256.0;
    } else {
        let rows = match k.tier {
            0 => 8,
            1 => 16,
            _ => 32,
        };
        super::mx8::mxfp8_tile_ops(&mut load, rows, k.m, k.x_bf16);
    }
    Some(load)
}

fn multi_launches(k: &FastMmMulti, step: &Step) -> Vec<Launch> {
    let c = k.count as usize;
    let mut args = Vec::with_capacity(1 + 2 * c + 5 + c);
    args.push(step.read(0));
    for i in 0..c {
        args.push(step.read(1 + i));
    }
    for i in 0..c {
        args.push(step.out_at(i));
    }
    args.push(Arg::count(k.m));
    for i in 0..c {
        args.push(Arg::count(k.ns[i]));
    }
    args.push(Arg::count(k.k));
    if k.ks > 1 {
        args.push(Arg::count(k.ks));
        args.push(step.out_at(c));
        args.push(step.out_at(c + 1));
    }
    let (n_tile, threads) = if k.tier >= 3 { (64, 256) } else { (16, 128) };
    let shape = Shape::Grid {
        across: (k.total_n() / n_tile) * k.ks,
        down: 1,
        threads,
    };
    vec![Launch { args, shape }]
}

fn has_fused_reader(tree: &Tree, t: T) -> bool {
    if tree.root(t) {
        return false;
    }
    let mut reader = None;
    for u in ((t.0 + 1)..tree.len() as u32).map(T) {
        if tree.node(u).args.contains(&t) {
            if reader.is_some() {
                return false;
            }
            reader = Some(u);
        }
    }
    reader.is_some_and(|u| {
        matches!(
            tree.node(u).term,
            Term::Stage(Stage::Add | Stage::Mul | Stage::Act(_))
        )
    })
}

type MultiGroup = (MatmulBase, Vec<(T, T, usize)>, usize);

fn find_multi_group(tree: &Tree, at: T, min_m: usize, k_align: usize) -> Option<MultiGroup> {
    let first = check_mm_base_with(tree, at, true, false)?.ok()?;
    if first.form.name() != "mxfp8"
        || first.x_mx8
        || first.m < min_m
        || first.m > 64
        || !first.n.is_multiple_of(16)
        || !first.k.is_multiple_of(k_align)
        || has_fused_reader(tree, at)
    {
        return None;
    }
    let want_c = tree.compute_at(at);
    let mut group = Vec::with_capacity(3);
    group.push((at, first.w, first.n));
    for i in ((first.x.0 + 1)..at.0).rev() {
        let t = T(i);
        let Some(Ok(s)) = check_mm_base_with(tree, t, true, false) else {
            continue;
        };
        if s.x == first.x
            && s.m == first.m
            && s.k == first.k
            && s.x_bf16 == first.x_bf16
            && s.form.name() == "mxfp8"
            && !s.x_mx8
            && s.n.is_multiple_of(16)
            && tree.compute_at(t) == want_c
            && !tree.outputs.iter().any(|(o, _)| *o == t)
            && !((t.0 + 1)..at.0)
                .map(T)
                .any(|u| tree.node(u).args.contains(&t))
            && !has_fused_reader(tree, t)
        {
            group.push((t, s.w, s.n));
            if group.len() == 3 {
                break;
            }
        }
    }
    if group.len() < 2 {
        return None;
    }
    let total_nb: usize = group.iter().map(|&(_, _, n)| n / 16).sum();
    if total_nb < 96 {
        return None;
    }
    Some((first, group, total_nb))
}

fn finish_multi_draft(
    kernel: FastMmMulti,
    reads: Vec<Read>,
    group: &[(T, T, usize)],
    total_nb: usize,
) -> Draft {
    let mut draft = Draft::new(kernel, reads, kernel.m * kernel.ns[0]);
    for &(t, _, n) in &group[1..] {
        draft = draft.also(t, kernel.m * n);
    }
    if kernel.ks > 1 {
        let cnts = if kernel.tier >= 3 {
            total_nb / 4
        } else {
            total_nb
        };
        draft = draft
            .scratch(kernel.ks * kernel.m * total_nb * 16)
            .counters(cnts);
    }
    draft
}

fn propose_mm_multi_for(tree: &Tree, at: T, r64_dbuf: bool) -> Option<Vec<Draft>> {
    let (first, group, total_nb) = find_multi_group(tree, at, 2, 256)?;
    let take = group.len();
    let all_n64 = group.iter().all(|&(_, _, n)| n.is_multiple_of(64));
    let tier = if first.m <= 8 {
        0u8
    } else if first.m <= 16 {
        1u8
    } else if all_n64 {
        3u8
    } else if first.m <= 32 {
        2u8
    } else {
        return None;
    };
    if !r64_dbuf && tier != 3 {
        return None;
    }
    let min_blocks = tree
        .knobs
        .get(
            "fast_mm_mxfp8",
            match tier {
                3 => "tall_min_blocks",
                1 | 2 => "wide_min_blocks",
                _ => "min_blocks",
            },
        )
        .map(|v| v as u32);
    let mut ns = [0usize; 3];
    let mut reads = Vec::with_capacity(1 + take);
    reads.push(Read::Node(first.x));
    for (idx, &(_, w, n)) in group.iter().enumerate() {
        ns[idx] = n;
        reads.push(Read::Node(w));
    }
    let chunks = first.k / 256;
    let ks = if tier == 3 {
        let total_nb64 = total_nb / 4;
        if chunks <= 1 || total_nb64 >= 64 {
            1
        } else {
            let base = if chunks.is_multiple_of(2) && chunks > 2 {
                chunks / 2
            } else {
                chunks
            };
            let mut d = (96usize / total_nb64).clamp(1, 4).min(base);
            while d > 1 && !base.is_multiple_of(d) {
                d -= 1;
            }
            d.max(1)
        }
    } else {
        let max_nb = if tier > 0 { 112 } else { 128 };
        if chunks <= 1 || total_nb >= max_nb {
            1
        } else {
            let mut d = 240usize.div_ceil(total_nb).min(3).min(chunks);
            while d > 1 && !chunks.is_multiple_of(d) {
                d -= 1;
            }
            d.max(1)
        }
    };
    let kernel = FastMmMulti {
        count: take as u8,
        m: first.m,
        ns,
        k: first.k,
        ks,
        tier,
        dbuf: tier == 3 && r64_dbuf,
        x_bf16: first.x_bf16,
        y_bf16: false,
        min_blocks,
        form: first.form,
    };
    Some(vec![finish_multi_draft(kernel, reads, &group, total_nb)])
}

pub(super) fn propose_mm_multi(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose_mm_multi_for(tree, at, true)
}

pub(super) fn propose_mm_multi_fallback(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose_mm_multi_for(tree, at, false)
}

fn draft_multi_mx8(tree: &Tree, at: T, wide: bool) -> Option<Vec<Draft>> {
    let (first, group, total_nb) = find_multi_group(tree, at, 9, 256)?;
    if !group
        .iter()
        .all(|&(t, _, n)| n.is_multiple_of(64) && tree.compute_at(t) == Compute::Bf16)
    {
        return None;
    }
    let chunks = first.k / 256;
    let total_nb64 = total_nb / 4;
    let base_ks = if chunks <= 1 || total_nb64 >= 32 {
        1
    } else {
        let cap = 4usize.min(chunks);
        pick_divisor(chunks, 48usize.div_ceil(total_nb64).clamp(1, cap), cap)
    };
    let ks = if wide {
        if chunks <= 1 || total_nb64 >= 128 {
            return None;
        }
        let cap = if total_nb64 >= 32 { 6 } else { 9 }.min(chunks);
        let wide_ks = pick_divisor(chunks, 160usize.div_ceil(total_nb64).clamp(1, cap), cap);
        if wide_ks <= base_ks {
            return None;
        }
        wide_ks
    } else {
        base_ks
    };
    let take = group.len();
    let mut ns = [0usize; 3];
    let mut reads = Vec::with_capacity(1 + take);
    reads.push(Read::Draft(0));
    for (idx, &(_, w, n)) in group.iter().enumerate() {
        ns[idx] = n;
        reads.push(Read::Node(w));
    }
    let prep = Mxfp8Prep {
        m: first.m,
        k: first.k,
        min_blocks: tree
            .knobs
            .get("fast_mm_mxfp8_mx8", "prep_min_blocks")
            .map(|v| v as u32),
        x_bf16: first.x_bf16,
    };
    let kernel = FastMmMulti {
        count: take as u8,
        m: first.m,
        ns,
        k: first.k,
        ks,
        tier: 4,
        dbuf: false,
        x_bf16: first.x_bf16,
        y_bf16: false,
        min_blocks: None,
        form: first.form,
    };
    Some(vec![
        Draft::new(prep, [Read::Node(first.x)], mxfp8_pre_len(first.m, first.k)),
        finish_multi_draft(kernel, reads, &group, total_nb),
    ])
}

pub(super) fn propose_mm_multi_mx8(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    draft_multi_mx8(tree, at, false)
}

pub(super) fn propose_multi_mx8_wide(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    draft_multi_mx8(tree, at, true)
}
