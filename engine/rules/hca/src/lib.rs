//! Portable hierarchical compressed attention (HCA) rules for CPU and GPU.

use tessera_codegen::kept::{self, Layout};
use tessera_codegen::prelude::*;
use tessera_graph::Op;
use tessera_lower::form::{Load as Stored, plain, writable};
use tessera_lower::{
    Arg, Draft, Extent, Keeping, Kernel, KernelRef, Launch, Load, Ops, Read, Shape, Source, Step,
    T, Term, Tree, ZoneKind,
};

const POOL_THREADS: u32 = 128;
const POOL_STEPS: u32 = 7;
const POOL_HALF: u32 = 64;

const ATTN_THREADS: u32 = 256;
const ATTN_STEPS: u32 = 8;
const ATTN_HALF: u32 = 128;

/// Cooperative block compressor for whole-sequence and ragged modes.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn hca_pool<const RAGGED: bool>(
    c_kv: Buf<F32>,
    c_sc: Buf<F32>,
    ape: Buf<F32>,
    norm: Buf<F32>,
    cos_t: Buf<F32>,
    sin_t: Buf<F32>,
    slots: Buf<U32>,
    positions: Buf<U32>,
    state_in: Buf<F32>,
    mut state_out: BufMut<F32>,
    mut comp_out: BufMut<F32>,
    seqs: u32,
    rows: u32,
    logical_ctx: u32,
    max_blocks: u32,
    copy_state: u32,
    #[build] ratio: u32,
    #[build] dim: u32,
    #[build] rope: u32,
    eps: f32,
) {
    let group = gid() / POOL_THREADS;
    let total_groups = if RAGGED { seqs } else { seqs * max_blocks };
    if group >= total_groups {
        return;
    }
    let half = rope / 2;
    let start = dim - rope;
    let mut red = shared::<f32>(POOL_THREADS);
    let slot_rows = max_blocks + 2 * ratio;
    let slot_elems = slot_rows * dim;
    let slot_base = group as u64 * slot_elems as u64;
    if RAGGED && copy_state != 0 {
        for i in (lid()..slot_elems).by(POOL_THREADS) {
            state_out[slot_base + i as u64] = state_in[slot_base + i as u64];
        }
        barrier();
    }
    let iters = if RAGGED { rows } else { 1u32 };
    for r in 0..iters {
        let mut fire = !RAGGED;
        let mut blk = if RAGGED { 0u32 } else { group % max_blocks };
        let s = if RAGGED { group } else { group / max_blocks };
        if !RAGGED && (blk + 1) * ratio > rows {
            fire = false;
        }
        if RAGGED && slots[r as u64] == group {
            let p = positions[r as u64];
            if p < logical_ctx {
                let sub = p % ratio;
                let kv_dst = slot_base + ((max_blocks + sub) * dim) as u64;
                let sc_dst = slot_base + ((max_blocks + ratio + sub) * dim) as u64;
                let src = r as u64 * dim as u64;
                for d in (lid()..dim).by(POOL_THREADS) {
                    state_out[kv_dst + d as u64] = c_kv[src + d as u64];
                    state_out[sc_dst + d as u64] = c_sc[src + d as u64];
                }
                barrier();
                blk = p / ratio;
                if sub + 1 == ratio && blk < max_blocks {
                    fire = true;
                }
            }
        }
        if fire {
            let dst = if RAGGED {
                slot_base + (blk * dim) as u64
            } else {
                group as u64 * dim as u64
            };
            let mut partial_sq = 0.0f32;
            for d in (lid()..dim).by(POOL_THREADS) {
                let sc0 = if RAGGED {
                    state_out[slot_base + ((max_blocks + ratio) as u64 * dim as u64 + d as u64)]
                } else {
                    c_sc[((s as u64 * rows as u64 + (blk * ratio) as u64) * dim as u64) + d as u64]
                };
                let mut mg = sc0 + ape[d as u64];
                for k in 1..ratio {
                    let sc = if RAGGED {
                        state_out
                            [slot_base + ((max_blocks + ratio + k) as u64 * dim as u64 + d as u64)]
                    } else {
                        c_sc[((s as u64 * rows as u64 + (blk * ratio + k) as u64) * dim as u64)
                            + d as u64]
                    };
                    let v = sc + ape[(k as u64 * dim as u64) + d as u64];
                    if v > mg {
                        mg = v;
                    }
                }
                let mut sum_e = 0.0f32;
                let mut acc = 0.0f32;
                for k in 0..ratio {
                    let sc = if RAGGED {
                        state_out
                            [slot_base + ((max_blocks + ratio + k) as u64 * dim as u64 + d as u64)]
                    } else {
                        c_sc[((s as u64 * rows as u64 + (blk * ratio + k) as u64) * dim as u64)
                            + d as u64]
                    };
                    let kv = if RAGGED {
                        state_out[slot_base + ((max_blocks + k) as u64 * dim as u64 + d as u64)]
                    } else {
                        c_kv[((s as u64 * rows as u64 + (blk * ratio + k) as u64) * dim as u64)
                            + d as u64]
                    };
                    let e = exp(sc + ape[(k as u64 * dim as u64) + d as u64] - mg);
                    sum_e += e;
                    acc += e * kv;
                }
                let pooled = acc / sum_e;
                if RAGGED {
                    state_out[dst + d as u64] = pooled;
                } else {
                    comp_out[dst + d as u64] = pooled;
                }
                partial_sq += pooled * pooled;
            }
            red[lid()] = partial_sq;
            barrier();
            for level in 0..POOL_STEPS {
                let span = POOL_HALF >> level;
                if lid() < span {
                    red[lid()] += red[lid() + span];
                }
                barrier();
            }
            let inv = rsqrt(red[0] / dim as f32 + eps);
            barrier();
            for d in (lid()..start).by(POOL_THREADS) {
                if RAGGED {
                    state_out[dst + d as u64] = state_out[dst + d as u64] * inv * norm[d as u64];
                } else {
                    comp_out[dst + d as u64] = comp_out[dst + d as u64] * inv * norm[d as u64];
                }
            }
            let bpos = blk * ratio;
            for pr in (lid()..half).by(POOL_THREADS) {
                let i0 = start + 2 * pr;
                let i1 = i0 + 1;
                let x0 = if RAGGED {
                    state_out[dst + i0 as u64]
                } else {
                    comp_out[dst + i0 as u64]
                } * inv
                    * norm[i0 as u64];
                let x1 = if RAGGED {
                    state_out[dst + i1 as u64]
                } else {
                    comp_out[dst + i1 as u64]
                } * inv
                    * norm[i1 as u64];
                let cs = cos_t[(bpos * half + pr) as u64];
                let sn = sin_t[(bpos * half + pr) as u64];
                if RAGGED {
                    state_out[dst + i0 as u64] = x0 * cs - x1 * sn;
                    state_out[dst + i1 as u64] = x1 * cs + x0 * sn;
                } else {
                    comp_out[dst + i0 as u64] = x0 * cs - x1 * sn;
                    comp_out[dst + i1 as u64] = x1 * cs + x0 * sn;
                }
            }
            barrier();
        }
    }
    if RAGGED {
        let comp_elems = max_blocks * dim;
        let comp_base = group as u64 * comp_elems as u64;
        for i in (lid()..comp_elems).by(POOL_THREADS) {
            comp_out[comp_base + i as u64] = state_out[slot_base + i as u64];
        }
    }
}

/// Shared-softmax HCA attention over compressed blocks, SWA keys, and sinks.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn hca_attend<const RAGGED: bool>(
    #[form(q_form)] q: Buf<Dyn>,
    #[form(swa_form)] swa: Buf<Dyn>,
    comp: Buf<F32>,
    sinks: Buf<F32>,
    slots: Buf<U32>,
    positions: Buf<U32>,
    #[form(out_form)] mut out: BufMut<Dyn>,
    seqs: u32,
    total_rows: u32,
    ctx: u32,
    max_blocks: u32,
    heads: u32,
    #[build] ratio: u32,
    #[build] window: u32,
    #[build] dim: u32,
    scale: f32,
    #[build] q_form: &'static dyn Stored,
    #[build] swa_form: &'static dyn Stored,
    #[build] out_form: &'static dyn Stored,
) {
    let group = gid() / ATTN_THREADS;
    let row = group / heads;
    let qh = group % heads;
    let limit = if RAGGED { total_rows } else { seqs * ctx };
    if row >= limit {
        return;
    }
    let s = if RAGGED { slots[row as u64] } else { row / ctx };
    let p = if RAGGED {
        positions[row as u64]
    } else {
        row % ctx
    };
    let q_off = (row as u64 * heads as u64 + qh as u64) * dim as u64;
    if RAGGED && (s >= seqs || p >= ctx) {
        for i in 0..2 {
            let d = lid() + i * ATTN_THREADS;
            if d < dim {
                out[q_off + d as u64] = 0.0f32;
            }
        }
        return;
    }
    let mut red = shared::<f32>(ATTN_THREADS);
    let mut m = sinks[qh as u64];
    let mut l = 1.0f32;
    let mut acc = [0.0f32; 2];

    let raw_comp = (p + 1) / ratio;
    let n_comp = if raw_comp < max_blocks {
        raw_comp
    } else {
        max_blocks
    };
    let lo = if p + 1 > window { p + 1 - window } else { 0 };
    let n_swa = p + 1 - lo;
    let comp_base = (s * max_blocks) as u64 * dim as u64;
    for idx in 0..(n_comp + n_swa) {
        let is_comp = idx < n_comp;
        let t = if is_comp { 0u32 } else { lo + (idx - n_comp) };
        let k_off = if is_comp {
            comp_base + (idx * dim) as u64
        } else if RAGGED {
            kept_row(s, t) as u64 * dim as u64
        } else {
            (s as u64 * ctx as u64 + t as u64) * dim as u64
        };
        let mut partial = 0.0f32;
        for d in (lid()..dim).by(ATTN_THREADS) {
            let kv = if is_comp {
                comp[k_off + d as u64]
            } else {
                swa[k_off + d as u64]
            };
            partial += q[q_off + d as u64] * kv;
        }
        red[lid()] = partial;
        barrier();
        for level in 0..ATTN_STEPS {
            let span = ATTN_HALF >> level;
            if lid() < span {
                red[lid()] += red[lid() + span];
            }
            barrier();
        }
        let dot = red[0] * scale;
        barrier();
        let m_new = max(m, dot);
        let corr = exp(m - m_new);
        let pr = exp(dot - m_new);
        m = m_new;
        l = l * corr + pr;
        for i in 0..2 {
            let d = lid() + i * ATTN_THREADS;
            if d < dim {
                let kv = if is_comp {
                    comp[k_off + d as u64]
                } else {
                    swa[k_off + d as u64]
                };
                acc[i as usize] = acc[i as usize] * corr + pr * kv;
            }
        }
    }

    let inv = if l > 0.0 { 1.0 / l } else { 0.0 };
    for i in 0..2 {
        let d = lid() + i * ATTN_THREADS;
        if d < dim {
            out[q_off + d as u64] = acc[i as usize] * inv;
        }
    }
}

/// Block-pooling step for HCA.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    crate = tessera_lower,
    name = self.name(),
    sizes = [self.seqs, self.rows.most(), self.max_blocks.max(1), self.dim],
    work = self.rows.most() * self.dim,
    runs_on = self.zone,
    accepts = pool_accepts,
    emits = pool_emits,
    source = pool_source(self),
    launches = pool_launches,
    commit = pool_commit,
    shape = Shape::grid((self.groups().max(1), 1), POOL_THREADS as usize),
    load = pool_load,
    load_key = tessera_lower::load_key((self.seqs, self.rows, self.live_ctx, self.max_blocks, self.ratio, self.dim, self.rope, self.keeping as u8)),
    unproven,
)]
struct HcaPoolStep {
    zone: ZoneKind,
    ragged: bool,
    keeping: Keeping,
    seqs: usize,
    rows: Extent,
    live_ctx: Extent,
    max_blocks: usize,
    ratio: usize,
    dim: usize,
    rope: usize,
    eps: f32,
}

fn step_name(zone: ZoneKind, ragged: bool, names: [&'static str; 4]) -> &'static str {
    names[usize::from(zone == ZoneKind::Cpu) * 2 + usize::from(ragged)]
}

impl HcaPoolStep {
    fn name(&self) -> &'static str {
        step_name(
            self.zone,
            self.ragged,
            [
                "hca_pool",
                "hca_pool_rows",
                "cpu_hca_pool",
                "cpu_hca_pool_rows",
            ],
        )
    }

    fn groups(&self) -> usize {
        if self.ragged {
            self.seqs
        } else {
            self.seqs * self.max_blocks
        }
    }
}

fn pool_accepts(k: &HcaPoolStep, input: usize, form: &dyn Stored) -> bool {
    let want = match (k.ragged, input) {
        (true, 6 | 7) => "u32",
        _ => "f32",
    };
    form.name() == want
}

fn pool_emits(_: &HcaPoolStep, form: &dyn Stored) -> bool {
    form.name() == "f32"
}

fn pool_commit(k: &HcaPoolStep) -> Option<KernelRef> {
    k.keeping.twin(|keeping| HcaPoolStep { keeping, ..*k })
}

fn pool_source(k: &HcaPoolStep) -> Source {
    let [r, d, rp] = [k.ratio as u32, k.dim as u32, k.rope as u32];
    let body = if k.ragged {
        hca_pool_ir::<true>(r, d, rp)
    } else {
        hca_pool_ir::<false>(r, d, rp)
    };
    let mode = if k.ragged { "rows" } else { "seq" };
    let entry = format!("plan_hca_pool_{mode}_{r}_{d}_{rp}");
    Source::named(body, entry)
}

fn pool_launches(k: &HcaPoolStep, step: &Step) -> Vec<Launch> {
    let n_groups = k.groups();
    if n_groups == 0 {
        return Vec::new();
    }
    let copy_state = usize::from(k.ragged && k.keeping == Keeping::Peeks);
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.read(3),
        step.read(4),
        step.read(5),
        if k.ragged { step.read(6) } else { step.read(0) },
        if k.ragged { step.read(7) } else { step.read(0) },
        if k.ragged { step.read(8) } else { step.read(0) },
        if k.ragged {
            k.keeping.keep(step)
        } else {
            step.out()
        },
        step.out(),
        Arg::count(k.seqs),
        if k.ragged {
            Arg::size(k.keeping.rows(k.rows))
        } else {
            Arg::size(k.rows)
        },
        Arg::size(k.live_ctx),
        Arg::count(k.max_blocks),
        Arg::count(copy_state),
        Arg::value(&k.eps),
    ];
    let shape = Shape::grid((n_groups, 1), POOL_THREADS as usize);
    vec![Launch { args, shape }]
}

fn pool_load(k: &HcaPoolStep, _: usize) -> Option<Load> {
    let groups = k.groups();
    if groups == 0 {
        return None;
    }
    let threads = groups * POOL_THREADS as usize;
    let trips = if k.ragged { k.rows.most() } else { 1 } as f64;
    let bytes = (k.rows.most() * k.dim * 4 * 2) as f64;
    Some(Load {
        threads,
        group: POOL_THREADS as usize,
        trips,
        trip: Ops::default(),
        reads: vec![bytes],
        written: bytes,
        ..Default::default()
    })
}

/// Shared-softmax HCA attention step.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    crate = tessera_lower,
    name = self.name(),
    sizes = [self.seqs, self.total_rows.most(), self.heads, self.dim],
    work = self.total_rows.most() * self.heads * self.dim,
    runs_on = self.zone,
    accepts = attn_accepts,
    emits = attn_emits,
    source = attn_source(self),
    launches = attn_launches,
    shape = Shape::grid(((self.total_rows.most() * self.heads).max(1), 1), ATTN_THREADS as usize),
    load = attn_load,
    load_key = tessera_lower::load_key(((self.seqs, self.total_rows, self.live_ctx, self.context, self.max_blocks, self.heads, self.ratio, self.window, self.dim, self.swa_sparse), (self.swa_kept.name(), self.q_form.name(), self.swa_form.name(), self.out_form.name()))),
    unproven,
)]
struct HcaAttendStep {
    zone: ZoneKind,
    ragged: bool,
    seqs: usize,
    total_rows: Extent,
    live_ctx: Extent,
    context: usize,
    max_blocks: usize,
    heads: usize,
    ratio: usize,
    window: usize,
    dim: usize,
    scale: f32,
    swa_kept: &'static dyn Layout,
    swa_sparse: bool,
    q_form: &'static dyn Stored,
    swa_form: &'static dyn Stored,
    out_form: &'static dyn Stored,
}

impl HcaAttendStep {
    fn name(&self) -> &'static str {
        step_name(
            self.zone,
            self.ragged,
            [
                "hca_attend",
                "hca_attend_rows",
                "cpu_hca_attend",
                "cpu_hca_attend_rows",
            ],
        )
    }
}

fn attn_emits(k: &HcaAttendStep, form: &dyn Stored) -> bool {
    form.name() == k.out_form.name()
}

fn attn_accepts(k: &HcaAttendStep, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == k.q_form.name(),
        1 => form.name() == k.swa_form.name(),
        2 | 3 => form.name() == "f32",
        4 | 5 => !k.ragged || form.name() == "u32",
        _ => false,
    }
}

fn attn_source(k: &HcaAttendStep) -> Source {
    let [r, w, d] = [k.ratio as u32, k.window as u32, k.dim as u32];
    let body = if k.ragged {
        kept::attach(
            hca_attend_ir::<true>(r, w, d, k.q_form, k.swa_form, k.out_form),
            k.swa_kept,
        )
    } else {
        kept::attach(
            hca_attend_ir::<false>(r, w, d, k.q_form, k.swa_form, k.out_form),
            kept::DENSE,
        )
    };
    let mode = if k.ragged { "rows" } else { "seq" };
    let entry = format!(
        "plan_hca_attend_{mode}_{}_{}_{}_{}_{}_{}_{}",
        k.swa_kept.name(),
        k.q_form.name(),
        k.swa_form.name(),
        k.out_form.name(),
        r,
        w,
        d
    );
    Source::named(body, entry)
}

fn attn_launches(k: &HcaAttendStep, step: &Step) -> Vec<Launch> {
    let mut args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.read(3),
        if k.ragged { step.read(4) } else { step.read(0) },
        if k.ragged { step.read(5) } else { step.read(0) },
        step.out(),
    ];
    if k.ragged {
        args.extend(step.kept_for(k.swa_kept, !k.swa_sparse));
    }
    args.extend([
        Arg::count(k.seqs),
        Arg::size(k.total_rows),
        Arg::size(k.live_ctx),
        Arg::count(k.max_blocks),
        Arg::count(k.heads),
        Arg::value(&k.scale),
    ]);
    let kept = if k.ragged { k.swa_kept } else { kept::DENSE };
    args.extend(
        kept.values(k.seqs, k.context)
            .into_iter()
            .map(|v| Arg::count(v as usize)),
    );
    let groups = (k.total_rows.most() * k.heads).max(1);
    let shape = Shape::grid((groups, 1), ATTN_THREADS as usize);
    vec![Launch { args, shape }]
}

fn attn_load(k: &HcaAttendStep, _: usize) -> Option<Load> {
    let groups = (k.total_rows.most() * k.heads).max(1);
    let keys = (k.max_blocks + k.window) as f64;
    let rows = k.total_rows.most() as f64;
    let bytes = rows * keys * k.dim as f64 * 4.0;
    Some(Load {
        threads: groups * ATTN_THREADS as usize,
        group: ATTN_THREADS as usize,
        trips: keys,
        trip: Ops::default(),
        reads: vec![bytes],
        written: rows * k.heads as f64 * k.dim as f64 * 4.0,
        ..Default::default()
    })
}

#[derive(Clone, Copy, Debug)]
struct HcaSite {
    cfg: tessera_graph::Hca,
    reads: [T; 9],
    state: Option<(u32, [T; 2])>,
    seqs: usize,
    rows: Extent,
    context: usize,
    live_ctx: Extent,
    max_blocks: usize,
    heads: usize,
    dim: usize,
    swa_kept: &'static dyn Layout,
    swa_sparse: bool,
    swa_form: &'static dyn Stored,
    q_form: &'static dyn Stored,
}

impl HcaSite {
    fn find(tree: &Tree, at: T) -> Option<Self> {
        let node = tree.node(at);
        let Term::Op(Op::Hca(cfg)) = &node.term else {
            return None;
        };
        let (
            reads,
            state,
            seqs,
            rows,
            context,
            live_ctx,
            max_blocks,
            heads,
            dim,
            swa_kept,
            swa_sparse,
        ) = if let Some(st_idx) = cfg.state {
            let [
                q_t,
                swa_t,
                c_kv,
                c_sc,
                ape,
                norm,
                cos,
                sin,
                sinks,
                slots,
                positions,
            ] = node.args[..]
            else {
                return None;
            };
            let &[_, heads, dim] = &tree.node(q_t).shape[..] else {
                return None;
            };
            let swa = tree.node(swa_t);
            let &[seqs, _, _, _] = &swa.shape[..] else {
                return None;
            };
            let Term::Op(Op::Append(swa_idx)) = swa.term else {
                return None;
            };
            let (_, swa_kept, context) = tree.kept_layout(swa_idx)?;
            let swa_sparse = tree.is_sparse_kept(swa_idx);
            let max_blocks = tree.fixed_kept(st_idx)?[1].saturating_sub(2 * cfg.ratio as usize);
            (
                [q_t, swa_t, c_kv, c_sc, ape, norm, cos, sin, sinks],
                Some((st_idx, [slots, positions])),
                seqs,
                tree.node(q_t).extents[0],
                context,
                swa.extents[1],
                max_blocks,
                heads,
                dim,
                swa_kept,
                swa_sparse,
            )
        } else {
            let [q_t, swa_t, c_kv, c_sc, ape, norm, cos, sin, sinks] = node.args[..] else {
                return None;
            };
            let q = tree.node(q_t);
            if q.extents[0].runtime() {
                return None;
            }
            let &[seqs, ctx, heads, dim] = &q.shape[..] else {
                return None;
            };
            (
                [q_t, swa_t, c_kv, c_sc, ape, norm, cos, sin, sinks],
                None,
                seqs,
                q.extents[1],
                ctx,
                q.extents[1],
                ctx / cfg.ratio as usize,
                heads,
                dim,
                kept::DENSE,
                false,
            )
        };
        Some(Self {
            cfg: *cfg,
            reads,
            state,
            seqs,
            rows,
            context,
            live_ctx,
            max_blocks,
            heads,
            dim,
            swa_kept,
            swa_sparse,
            swa_form: plain(tree.node(reads[1]).form),
            q_form: plain(tree.node(reads[0]).form),
        })
    }
}

fn propose(zone: ZoneKind, tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site = HcaSite::find(tree, at)?;
    if site.dim > 2 * ATTN_THREADS as usize {
        return None;
    }
    let ratio = site.cfg.ratio as usize;
    let window = site.cfg.window as usize;
    let rope = site.cfg.rope as usize;
    let [q, swa, c_kv, c_sc, ape, norm, cos, sin, sinks] = site.reads;
    let out_form = writable(tree.node(at).form);
    let (ragged, keeping, total_rows) = match site.state {
        Some(_) => (true, tree.keeping(), site.rows),
        None => (
            false,
            Keeping::Stores,
            Extent::Fixed(site.seqs * site.rows.most()),
        ),
    };
    let comp_len = (site.seqs * site.max_blocks * site.dim).max(1);
    let out_len = total_rows.most() * site.heads * site.dim;
    let pool = HcaPoolStep {
        zone,
        ragged,
        keeping,
        seqs: site.seqs,
        rows: site.rows,
        live_ctx: site.live_ctx,
        max_blocks: site.max_blocks,
        ratio,
        dim: site.dim,
        rope,
        eps: site.cfg.eps,
    };
    let attend = HcaAttendStep {
        zone,
        ragged,
        seqs: site.seqs,
        total_rows,
        live_ctx: site.live_ctx,
        context: site.context,
        max_blocks: site.max_blocks,
        heads: site.heads,
        ratio,
        window,
        dim: site.dim,
        scale: site.cfg.scale,
        swa_kept: site.swa_kept,
        swa_sparse: site.swa_sparse,
        q_form: site.q_form,
        swa_form: site.swa_form,
        out_form,
    };
    match site.state {
        Some((st_idx, [slots, positions])) => {
            let d0 = Draft::new(
                pool,
                vec![
                    Read::Node(c_kv),
                    Read::Node(c_sc),
                    Read::Node(ape),
                    Read::Node(norm),
                    Read::Node(cos),
                    Read::Node(sin),
                    Read::Node(slots),
                    Read::Node(positions),
                    Read::Kept(st_idx),
                ],
                comp_len,
            );
            let d1 = Draft::new(
                attend,
                vec![
                    Read::Node(q),
                    Read::Node(swa),
                    Read::Draft(0),
                    Read::Node(sinks),
                    Read::Node(slots),
                    Read::Node(positions),
                ],
                out_len,
            );
            Some(vec![d0, d1])
        }
        None => {
            let d0 = Draft::new(
                pool,
                vec![
                    Read::Node(c_kv),
                    Read::Node(c_sc),
                    Read::Node(ape),
                    Read::Node(norm),
                    Read::Node(cos),
                    Read::Node(sin),
                ],
                comp_len,
            );
            let d1 = Draft::new(
                attend,
                vec![
                    Read::Node(q),
                    Read::Node(swa),
                    Read::Draft(0),
                    Read::Node(sinks),
                ],
                out_len,
            );
            Some(vec![d0, d1])
        }
    }
}

fn on_cpu(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose(ZoneKind::Cpu, tree, at)
}

fn on_gpu(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose(ZoneKind::Gpu, tree, at)
}

tessera_lower::rule!("cpu_hca", on_cpu);
tessera_lower::rule!("hca", on_gpu);
