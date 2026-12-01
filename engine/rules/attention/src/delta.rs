//! The gated delta rule: a thread or lanes per column.

use crate::slots::slot_scan;
use tessera_codegen::prelude::*;
use tessera_lower::{
    Arg, Draft, Keeping, Kernel, KernelRef, Launch, Needs, Read, Shape, Step, T, Tree, ZoneKind,
    knob, sites,
};
use tessera_lower::{GUESS, small, source};

/// Keys wider than this do not fit a thread's column.
const WIDEST: usize = 128;

/// Threads in a GPU group.
const THREADS: usize = 128;

/// Lanes sharing one ragged value column's state.
const SPLIT: usize = 4;

knob!("delta", "threads", 32, 1024);
knob!("delta", "split", 1, 64);

/// Per row: decay, write the value, answer the query.
#[kernel]
fn delta_rule(
    q: Buf<F32>,
    k: Buf<F32>,
    v: Buf<F32>,
    decay: Buf<F32>,
    rate: Buf<F32>,
    mut out: BufMut<F32>,
    scale: f32,
    jobs: u32,
    rows: u32,
    #[build] heads: u32,
    #[build] kv_heads: u32,
    #[build] key_width: u32,
    #[build] width: u32,
    #[build] decay_stride: u32,
    #[build] decay_step: u32,
) {
    if gid() >= jobs {
        return;
    }
    let j = gid() % width;
    let sh = gid() / width;
    let s = sh / heads;
    let h = sh % heads;
    let kh = h / (heads / kv_heads);
    let mut col = [0.0f32; 128];
    for i in 0..key_width {
        col[i as usize] = 0.0;
    }
    for t in 0..rows {
        let row = (s * rows + t) * heads + h;
        let at = ((s * rows + t) * kv_heads + kh) as u64 * key_width as u64;
        let d_base = row as u64 * decay_stride as u64;
        let mut seen = 0.0f32;
        for i in 0..key_width {
            col[i as usize] *= exp(decay[d_base + (i * decay_step) as u64]);
            seen += col[i as usize] * k[at + i as u64];
        }
        let o = row as u64 * width as u64 + j as u64;
        let change = (v[o] - seen) * rate[row as u64];
        let mut read = 0.0f32;
        for i in 0..key_width {
            col[i as usize] += k[at + i as u64] * change;
            read += col[i as usize] * q[at + i as u64];
        }
        out[o] = read * scale;
    }
}

/// `v` summed over the `split` lanes sharing a column.
#[kernel]
fn split_sum(mut v: f32, #[build] lanes: u32, #[build] split: u32) -> f32 {
    if split > 1u32 {
        v += shfl_xor(v, lanes / 2u32);
    }
    if split > 2u32 {
        v += shfl_xor(v, lanes / 4u32);
    }
    if split > 4u32 {
        v += shfl_xor(v, lanes / 8u32);
    }
    if split > 8u32 {
        v += shfl_xor(v, lanes / 16u32);
    }
    if split > 16u32 {
        v += shfl_xor(v, lanes / 32u32);
    }
    if split > 32u32 {
        v += shfl_xor(v, lanes / 64u32);
    }
    v
}

slot_scan!(
    /// Ragged delta rule with `split` lanes sharing each value column.
    fn delta_rule_rows(
        q: Buf<F32>,
        k: Buf<F32>,
        v: Buf<F32>,
        decay: Buf<F32>,
        rate: Buf<F32>,
        slots: Buf<U32>,
        positions: Buf<U32>,
        mut state: BufMut<F32>,
        mut out: BufMut<F32>,
        mut keep: BufMut<F32>,
        scale: f32,
        jobs: u32,
        rows: u32,
        #[build] heads: u32,
        #[build] kv_heads: u32,
        #[build] key_width: u32,
        #[build] width: u32,
        #[build] decay_stride: u32,
        #[build] decay_step: u32,
        #[build] split: u32,
        #[build] lanes: u32,
    ),
    [slots, positions, out, rows],
    [s, r, pos, o, last],
    setup: {
        if gid() >= jobs {
            return;
        }
        // Adjacent lanes take adjacent columns so state loads coalesce.
        let part = lane() / (lanes / split);
        let column = gid() / lanes * (lanes / split) + lane() % (lanes / split);
        let j = column % width;
        let sh = column / width;
        let s = sh / heads;
        let h = sh % heads;
        let kh = h / (heads / kv_heads);
        let mut col = [0.0f32; WIDEST];
        let base = (sh * key_width) as u64 * width as u64 + j as u64;
    },
    open: {},
    zero: {
        for c in 0..(key_width + split - 1u32) / split {
            col[c as usize] = 0.0;
        }
    },
    load: {
        for c in 0..(key_width + split - 1u32) / split {
            let i = part + c * split;
            if i < key_width {
                col[c as usize] = state[base + (i * width) as u64];
            }
        }
    },
    store: {
        for c in 0..(key_width + split - 1u32) / split {
            let i = part + c * split;
            if i < key_width {
                keep[base + (i * width) as u64] = col[c as usize];
            }
        }
    },
    row: {
        let row = r * heads + h;
        let o = row as u64 * width as u64 + j as u64;
    },
    step: {
        let at = (r * kv_heads + kh) as u64 * key_width as u64;
        let d_base = row as u64 * decay_stride as u64;
        let mut seen = 0.0f32;
        for c in 0..(key_width + split - 1u32) / split {
            let i = part + c * split;
            if i < key_width {
                col[c as usize] *= exp(decay[d_base + (i * decay_step) as u64]);
                seen += col[c as usize] * k[at + i as u64];
            }
        }
        seen = split_sum(seen, lanes, split);
        let change = (v[o] - seen) * rate[row as u64];
        let mut read = 0.0f32;
        for c in 0..(key_width + split - 1u32) / split {
            let i = part + c * split;
            if i < key_width {
                col[c as usize] += k[at + i as u64] * change;
                read += col[c as usize] * q[at + i as u64];
            }
        }
        last = split_sum(read, lanes, split) * scale;
    },
    write: {
        if part == 0u32 {
            out[o] = last;
        }
    },
);

/// Whole or ragged sequences, on the CPU or a GPU.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    crate = tessera_lower,
    name = self.name(),
    sizes = vec![self.site.seqs, self.site.rows.most(), self.site.heads, self.site.width],
    work = self.site.out() * self.site.key_width * 4,
    guess = GUESS,
    runs_on = self.zone,
    source = source(self.name(), self.body()),
    launches = launches,
    needs = delta_needs(&self),
    commit = commit,
)]
pub(crate) struct Delta {
    site: sites::Delta,
    zone: ZoneKind,
    keeping: Keeping,
    threads: usize,
    split: usize,
    lanes: usize,
}

impl Delta {
    fn name(&self) -> &'static str {
        match (self.zone, self.site.state.is_some()) {
            (ZoneKind::Cpu, true) => "cpu_delta_rows",
            (ZoneKind::Cpu, false) => "cpu_delta",
            (_, true) => "delta_rows",
            (_, false) => "delta",
        }
    }

    fn jobs(&self) -> usize {
        let jobs = self.site.seqs * self.site.heads * self.site.width;
        match self.site.state {
            Some(_) => jobs * self.split,
            None => jobs,
        }
    }

    fn body(&self) -> tessera_codegen::ir::Body {
        let d = &self.site;
        let [heads, kv_heads] = [d.heads, d.kv_heads].map(|n| n as u32);
        let [key_width, width] = [d.key_width, d.width].map(|n| n as u32);
        let (decay_stride, decay_step) = if d.vector_decay {
            (key_width, 1)
        } else {
            (1, 0)
        };
        match d.state {
            Some(_) => delta_rule_rows_ir(
                heads,
                kv_heads,
                key_width,
                width,
                decay_stride,
                decay_step,
                self.split as u32,
                self.lanes as u32,
            ),
            None => delta_rule_ir(heads, kv_heads, key_width, width, decay_stride, decay_step),
        }
    }
}

/// One launch: the scale, the job count, then the rows.
fn launches(k: &Delta, step: &Step) -> Vec<Launch> {
    let jobs = k.jobs();
    let shape = match k.zone {
        ZoneKind::Cpu if k.site.state.is_none() => small(jobs),
        _ => Shape::Grid {
            across: jobs.div_ceil(k.threads),
            down: 1,
            threads: k.threads,
        },
    };
    let mut launch = Launch::plain(step, &[jobs], shape);
    let at = launch.args.len() - 1;
    if k.site.state.is_some() {
        launch.args.insert(at, k.keeping.keep(step));
    }
    let at = launch.args.len() - 1;
    launch.args.insert(at, Arg::value(&k.site.scale));
    launch.args.push(Arg::size(k.keeping.rows(k.site.rows)));
    vec![launch]
}

fn commit(k: &Delta) -> Option<KernelRef> {
    k.keeping.twin(|keeping| Delta { keeping, ..*k })
}

fn propose(zone: ZoneKind, tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site: sites::Delta = tree.site(at)?;
    if site.key_width > WIDEST {
        return None;
    }
    let len = site.out();
    let mut reads: Vec<Read> = site.reads.into_iter().map(Read::Node).collect();
    if let Some((idx, [slots, positions])) = site.state {
        reads.extend([Read::Node(slots), Read::Node(positions), Read::Kept(idx)]);
    }
    let keeping = match site.state {
        Some(_) => tree.keeping(),
        None => Keeping::Stores,
    };
    let threads = tree.knobs.get("delta", "threads").unwrap_or(THREADS);
    // Ragged columns share warps, so groups hold whole warps.
    let lanes = tree.lanes;
    let threads = threads.max(lanes) / lanes * lanes;
    let split = tree.knobs.get("delta", "split").unwrap_or(SPLIT);
    // A warp holds whole columns of one head.
    let mut split = 1 << split.clamp(1, lanes).ilog2();
    while !site.width.is_multiple_of(lanes / split) {
        split *= 2;
    }
    let kernel = Delta {
        site,
        zone,
        keeping,
        threads,
        split,
        lanes,
    };
    Some(vec![Draft::new(kernel, reads, len)])
}

/// Ragged columns shuffle within one SIMD group.
fn delta_needs(k: &Delta) -> Needs {
    let lanes = match k.site.state {
        Some(_) => k.lanes,
        None => 0,
    };
    Needs {
        lanes,
        group_threads: k.threads,
        ..Needs::default()
    }
}

fn on_cpu(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose(ZoneKind::Cpu, tree, at)
}

fn on_gpu(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose(ZoneKind::Gpu, tree, at)
}

tessera_lower::rule!("cpu_delta", on_cpu);
tessera_lower::rule!("delta", on_gpu);
