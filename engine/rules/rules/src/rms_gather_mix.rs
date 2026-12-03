//! Fused RMS norm, table gather multiply, and weighted mix kernel.

use tessera_codegen::prelude::*;
use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::{Op, Order, Select, Stage};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored, plain, writable};
use tessera_lower::{
    Arg, Draft, Kernel, Launch, Load, Needs, Ops, Shape, Source, Step, T, Term, ToArg, Tree,
    load_key,
};

const WIDE: u32 = 4;
const RGM_CUDA_SRC: &str = include_str!("rms_gather_mix.cu");
const RGM_PF_THREADS: usize = 512;
const RGM_PF_ELEMS: usize = RGM_PF_THREADS * 8;
const RGM_PF_SMEM: usize = 128;
const RGM_SM_THREADS: usize = 64;
const RGM_SM_BLOCK_ELEMS: usize = RGM_SM_THREADS * 8;
const RGM_SM_MAX_EXPERTS: usize = 8;
const RGM_SM_MAX_CTAS: usize = 64;
pub(crate) const RGM_SM_MAX_ROWS: usize = 8;
const RGM_SM_MIN_WIDTH: usize = 2048;
pub(crate) const RGM_SM_MAX_WIDTH: usize = 65_536;
const RGM_SM_MAX_TRIPS: usize = 4;

tessera_device::device_module!(
    rgm_cuda_source,
    rgm_cuda_source_with = Cuda("rms_gather_mix.cu", RGM_CUDA_SRC, &[])
);

tessera_lower::knob_table! {
    kernel "rms_gather_mix";
    warps, knob 1..=32, dynamic;
    cache_trips = 8, knob 0..=16;
    min_rows, knob 1..=256, dynamic;
}

/// Sums per-warp totals across all warps in a block.
#[kernel]
pub(crate) fn block_reduce(acc: f32, #[build] lanes: u32, #[build] warps: u32) -> f32 {
    let mut red = shared::<f32>(warps);
    if lane() == 0 {
        red[lid() / lanes] = acc;
    }
    barrier();
    let mut tot = 0.0f32;
    for wi in 0..warps {
        tot += red[wi];
    }
    barrier();
    tot
}

/// Fused per-expert RMS norm, expert-table gather multiply, and weighted mix.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn rms_gather_mix(
    #[form(x_form)] x: Buf<Dyn>,
    #[form(t_form)] table: Buf<Dyn>,
    ids: Buf<U32>,
    #[form(w_form)] w: Buf<Dyn>,
    #[form(o_form)] mut out: BufMut<Dyn>,
    outer: u32,
    count: u32,
    inner: u32,
    table_rows: u32,
    first: u32,
    eps: f32,
    #[build] lanes: u32,
    #[build] warps: u32,
    #[build] x_form: &'static dyn Stored,
    #[build] t_form: &'static dyn Stored,
    #[build] w_form: &'static dyn Stored,
    #[build] o_form: &'static dyn Stored,
    #[build] use_cache: bool,
    #[build] trips: u32,
    #[build] trip_cap: u32,
    #[build] cache_slots: usize,
    #[build] exact: bool,
) {
    let group_w = warps * lanes;
    let o = gid() / group_w;
    if o >= outer {
        return;
    }
    let tid = lid();
    let out_base = o as u64 * inner as u64;
    if use_cache {
        let mut acc = local::<f32>(cache_slots);
        let mut vals = local::<f32>(cache_slots);
        for t in (0..trips).unroll(trip_cap) {
            let idx = (t * WIDE) as usize;
            acc[idx] = 0.0f32;
            acc[idx + 1] = 0.0f32;
            acc[idx + 2] = 0.0f32;
            acc[idx + 3] = 0.0f32;
        }
        for e in 0..count {
            let pick = (o * count + e) as u64;
            let id = ids[pick];
            if id >= first && id - first < table_rows {
                let local_id = id - first;
                let row_off = pick * inner as u64;
                let mut sq = 0.0f32;
                for t in (0..trips).unroll(trip_cap) {
                    let col = tid * WIDE + t * (group_w * WIDE);
                    if exact || col < inner {
                        let v = x.load4(row_off + col as u64);
                        let idx = (t * WIDE) as usize;
                        vals[idx] = v.x;
                        vals[idx + 1] = v.y;
                        vals[idx + 2] = v.z;
                        vals[idx + 3] = v.w;
                        sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
                    }
                }
                sq = sum32(sq);
                let tot = if warps > 1 {
                    block_reduce(sq, lanes, warps)
                } else {
                    sq
                };
                let scale = rsqrt(tot / inner as f32 + eps) * w[pick];
                let tbl_off = local_id as u64 * inner as u64;
                for t in (0..trips).unroll(trip_cap) {
                    let col = tid * WIDE + t * (group_w * WIDE);
                    if exact || col < inner {
                        let g = table.load4(tbl_off + col as u64);
                        let idx = (t * WIDE) as usize;
                        acc[idx] += vals[idx] * scale * g.x;
                        acc[idx + 1] += vals[idx + 1] * scale * g.y;
                        acc[idx + 2] += vals[idx + 2] * scale * g.z;
                        acc[idx + 3] += vals[idx + 3] * scale * g.w;
                    }
                }
            }
        }
        for t in (0..trips).unroll(trip_cap) {
            let col = tid * WIDE + t * (group_w * WIDE);
            if exact || col < inner {
                let idx = (t * WIDE) as usize;
                out.store4(
                    out_base + col as u64,
                    F32x4::new(acc[idx], acc[idx + 1], acc[idx + 2], acc[idx + 3]),
                );
            }
        }
    } else {
        let mut wrote = 0u32;
        for e in 0..count {
            let pick = (o * count + e) as u64;
            let id = ids[pick];
            if id >= first && id - first < table_rows {
                let local_id = id - first;
                let row_off = pick * inner as u64;
                let mut sq = 0.0f32;
                for col in (tid * WIDE..inner).by(group_w * WIDE) {
                    let v = x.load4(row_off + col as u64);
                    sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
                }
                sq = sum32(sq);
                let tot = if warps > 1 {
                    block_reduce(sq, lanes, warps)
                } else {
                    sq
                };
                let scale = rsqrt(tot / inner as f32 + eps) * w[pick];
                let tbl_off = local_id as u64 * inner as u64;
                for col in (tid * WIDE..inner).by(group_w * WIDE) {
                    let v = x.load4(row_off + col as u64);
                    let g = table.load4(tbl_off + col as u64);
                    let add = F32x4::new(
                        v.x * scale * g.x,
                        v.y * scale * g.y,
                        v.z * scale * g.z,
                        v.w * scale * g.w,
                    );
                    let out_off = out_base + col as u64;
                    if wrote == 0u32 {
                        out.store4(out_off, add);
                    } else {
                        let prev = out.load4(out_off);
                        out.store4(
                            out_off,
                            F32x4::new(
                                prev.x + add.x,
                                prev.y + add.y,
                                prev.z + add.z,
                                prev.w + add.w,
                            ),
                        );
                    }
                }
                wrote = 1u32;
            }
        }
        if wrote == 0u32 {
            for col in (tid * WIDE..inner).by(group_w * WIDE) {
                out.store4(out_base + col as u64, F32x4::zero());
            }
        }
    }
}

/// Two-pass multi-CTA RMS gather mix for small decode batches.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn rms_gather_mix_2pass(
    #[form(x_form)] x: Buf<Dyn>,
    #[form(t_form)] table: Buf<Dyn>,
    ids: Buf<U32>,
    #[form(w_form)] w: Buf<Dyn>,
    #[form(o_form)] mut out: BufMut<Dyn>,
    mut scales: BufMut<F32>,
    phase: u32,
    outer: u32,
    count: u32,
    inner: u32,
    tiles: u32,
    table_rows: u32,
    first: u32,
    eps: f32,
    #[build] lanes: u32,
    #[build] warps: u32,
    #[build] x_form: &'static dyn Stored,
    #[build] t_form: &'static dyn Stored,
    #[build] w_form: &'static dyn Stored,
    #[build] o_form: &'static dyn Stored,
) {
    let group_w = warps * lanes;
    let blk = gid() / group_w;
    let tid = lid();
    if phase == 0 {
        let total = outer * count;
        if blk >= total {
            return;
        }
        let pick = blk as u64;
        let id = ids[pick];
        if id >= first && id - first < table_rows {
            let row_off = pick * inner as u64;
            let mut sq = 0.0f32;
            for col in (tid * WIDE..inner).by(group_w * WIDE) {
                let v = x.load4(row_off + col as u64);
                sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            }
            sq = sum32(sq);
            let tot = if warps > 1 {
                block_reduce(sq, lanes, warps)
            } else {
                sq
            };
            if tid == 0 {
                scales[pick] = rsqrt(tot / inner as f32 + eps) * w[pick];
            }
        } else if tid == 0 {
            scales[pick] = 0.0f32;
        }
    } else {
        let o = blk / tiles;
        let tile = blk - o * tiles;
        if o >= outer {
            return;
        }
        let col = (tile * group_w + tid) * WIDE;
        if col >= inner {
            return;
        }
        let mut a0 = 0.0f32;
        let mut a1 = 0.0f32;
        let mut a2 = 0.0f32;
        let mut a3 = 0.0f32;
        let base_pick = (o * count) as u64;
        for e in 0..count {
            let pick = base_pick + e as u64;
            let id = ids[pick];
            if id >= first && id - first < table_rows {
                let local_id = id - first;
                let s = scales[pick];
                let v = x.load4(pick * inner as u64 + col as u64);
                let g = table.load4(local_id as u64 * inner as u64 + col as u64);
                a0 += v.x * s * g.x;
                a1 += v.y * s * g.y;
                a2 += v.z * s * g.z;
                a3 += v.w * s * g.w;
            }
        }
        out.store4(
            o as u64 * inner as u64 + col as u64,
            F32x4::new(a0, a1, a2, a3),
        );
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "rms_gather_mix",
    sizes = [self.outer, self.count, self.inner],
    work = self.outer * self.count * self.inner * 6,
    accepts = rgm_accepts,
    emits = rgm_emits,
    needs = rgm_needs(self),
    source = rgm_source(self),
    launches = rgm_launches,
    load = rgm_load,
    load_key = load_key((
        self.outer,
        self.count,
        self.inner,
        self.table_rows,
        self.first,
        self.whole_rows,
        self.eps.to_bits(),
        self.lanes,
        self.warps,
        self.cache_trips,
        self.two_pass,
        self.forms.map(|f| f.name()),
    )),
)]
struct RmsGatherMix {
    outer: usize,
    count: usize,
    inner: usize,
    table_rows: usize,
    first: usize,
    whole_rows: usize,
    eps: f32,
    lanes: usize,
    warps: u32,
    cache_trips: u32,
    two_pass: bool,
    forms: [&'static dyn Stored; 4],
}

impl RmsGatherMix {
    fn trips(&self) -> u32 {
        let stride = self.warps as usize * self.lanes * WIDE as usize;
        self.inner.div_ceil(stride) as u32
    }

    fn tiles(&self) -> usize {
        self.trips() as usize
    }

    fn use_cache(&self) -> bool {
        !self.two_pass && self.cache_trips > 0 && self.trips() <= self.cache_trips
    }

    fn exact(&self) -> bool {
        let stride = self.warps as usize * self.lanes * WIDE as usize;
        self.inner.is_multiple_of(stride)
    }

    fn body(&self) -> tessera_codegen::ir::Body {
        let [xf, tf, wf, of] = self.forms;
        if self.two_pass {
            return rms_gather_mix_2pass_ir(self.lanes as u32, self.warps, xf, tf, wf, of);
        }
        let use_cache = self.use_cache();
        let trips = if use_cache { self.trips() } else { 1 };
        rms_gather_mix_ir(
            self.lanes as u32,
            self.warps,
            xf,
            tf,
            wf,
            of,
            use_cache,
            trips,
            trips,
            (trips * WIDE) as usize,
            self.exact(),
        )
    }
}

fn forms_accept(forms: [&'static dyn Stored; 4], input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == forms[0].name(),
        1 => form.name() == forms[1].name(),
        2 => form.name() == "u32",
        3 => form.name() == forms[2].name(),
        _ => false,
    }
}

fn rgm_accepts(k: &RmsGatherMix, input: usize, form: &dyn Stored) -> bool {
    forms_accept(k.forms, input, form)
}

fn rgm_emits(k: &RmsGatherMix, form: &dyn Stored) -> bool {
    form.name() == k.forms[3].name()
}

fn rgm_needs(k: &RmsGatherMix) -> Needs {
    Needs {
        lanes: k.lanes,
        group_bytes: if k.warps > 1 { 4 * k.warps as usize } else { 0 },
        group_threads: k.warps as usize * k.lanes,
        ..Needs::default()
    }
}

fn rgm_source(k: &RmsGatherMix) -> Source {
    let mut body = k.body();
    body.entry = format!("plan_rms_gather_mix_{:x}", body.hash());
    Source::Made(body)
}

fn rgm_launches(k: &RmsGatherMix, step: &Step) -> Vec<Launch> {
    let body = k.body();
    let threads = k.warps as usize * k.lanes;
    if k.two_pass {
        let tiles = k.tiles();
        let make = |phase: u32, across: usize| {
            let scalar = |name: &str| match name {
                "phase" => phase.arg(),
                "outer" => k.outer.arg(),
                "count" => k.count.arg(),
                "inner" => k.inner.arg(),
                "tiles" => tiles.arg(),
                "table_rows" => k.table_rows.arg(),
                "first" => k.first.arg(),
                "eps" => k.eps.arg(),
                other => panic!("rms_gather_mix_2pass has no field `{other}`"),
            };
            let shape = Shape::Grid {
                across,
                down: 1,
                threads,
            };
            Launch::of(&body, step, false, &scalar, shape)
        };
        return vec![make(0, k.outer * k.count), make(1, k.outer * tiles)];
    }
    let scalar = |name: &str| match name {
        "outer" => k.outer.arg(),
        "count" => k.count.arg(),
        "inner" => k.inner.arg(),
        "table_rows" => k.table_rows.arg(),
        "first" => k.first.arg(),
        "eps" => k.eps.arg(),
        other => panic!("rms_gather_mix has no field `{other}`"),
    };
    let shape = Shape::Grid {
        across: k.outer,
        down: 1,
        threads,
    };
    vec![Launch::of(&body, step, false, &scalar, shape)]
}

fn rgm_reads(
    forms: [&'static dyn Stored; 4],
    outer: usize,
    count: usize,
    inner: usize,
    table_rows: usize,
    whole_rows: usize,
) -> (f64, Vec<f64>) {
    let active = (table_rows as f64 / whole_rows.max(table_rows) as f64).min(1.0);
    let x_bytes = forms[0].bytes(outer * count * inner) as f64 * active;
    let t_bytes = forms[1].bytes((outer * count).min(table_rows) * inner) as f64;
    let id_bytes = (4 * outer * count) as f64;
    let w_bytes = forms[2].bytes(outer * count) as f64 * active;
    (active, vec![x_bytes, t_bytes, id_bytes, w_bytes])
}

fn rgm_load(k: &RmsGatherMix, _: usize) -> Option<Load> {
    let cached = k.use_cache();
    let (active, mut reads) = rgm_reads(
        k.forms,
        k.outer,
        k.count,
        k.inner,
        k.table_rows,
        k.whole_rows,
    );
    if !cached {
        reads.push(reads[0]);
    }
    let threads = k.warps as usize * k.lanes;
    let (total_threads, trips, written) = if k.two_pass {
        let scale_bytes = (4 * k.outer * k.count) as f64;
        reads.push(scale_bytes);
        (
            k.outer * k.tiles() * threads,
            k.count as f64 * active,
            k.forms[3].bytes(k.outer * k.inner) as f64 + scale_bytes,
        )
    } else {
        (
            k.outer * threads,
            (k.count * k.trips() as usize) as f64 * active,
            k.forms[3].bytes(k.outer * k.inner) as f64,
        )
    };
    Some(Load {
        threads: total_threads,
        group: threads,
        group_bytes: if k.warps > 1 {
            (4 * k.warps) as f64
        } else {
            0.0
        },
        trips,
        trip: k.body().trip(),
        reads,
        written,
        flight: (k.forms[0].element_bytes() + k.forms[1].element_bytes()) * WIDE as f64,
    })
}

fn is_plain_float(form: &dyn Stored) -> bool {
    matches!(form.name(), "f32" | "bf16" | "f16")
}

/// Matches `rms(x)` paired with `gather(table, ids)` in either order.
fn match_pair(tree: &Tree, a: T, b: T, shape: &[usize]) -> Option<(T, f32, T, T, usize)> {
    let try_one = |rms_t: T, gather_t: T| -> Option<(T, f32, T, T, usize)> {
        if tree.root(rms_t) || tree.root(gather_t) {
            return None;
        }
        let rms = tree.node(rms_t);
        let Term::Stage(Stage::Rms { eps }) = rms.term else {
            return None;
        };
        let x = *rms.args.first()?;
        if tree.node(x).shape != shape {
            return None;
        }
        let gather = tree.node(gather_t);
        if gather.term != Term::Op(Op::Select(Select::Gather)) {
            return None;
        }
        let (table, ids) = (*gather.args.first()?, *gather.args.get(1)?);
        if matches!(tree.node(table).term, Term::Op(Op::Append(_))) {
            return None;
        }
        let table_rows = *tree.node(table).shape.first()?;
        Some((x, eps, table, ids, table_rows))
    };
    try_one(a, b).or_else(|| try_one(b, a))
}

fn match_rgm(tree: &Tree, at: T, align: usize) -> Option<([T; 4], RgmCudaCfg)> {
    let node = tree.node(at);
    let Term::Op(Op::Mix(axis)) = node.term else {
        return None;
    };
    let (scaled, w) = (*node.args.first()?, *node.args.get(1)?);
    if tree.root(scaled) {
        return None;
    }
    let mul = tree.node(scaled);
    if mul.term != Term::Stage(Stage::Mul) {
        return None;
    }
    let shape = &mul.shape;
    let axis = axis as usize;
    if axis + 1 >= shape.len() {
        return None;
    }
    let outer: usize = shape[..axis].iter().product();
    let count = shape[axis];
    let inner: usize = shape[axis + 1..].iter().product();
    if outer == 0 || count == 0 || inner < align || !inner.is_multiple_of(align) {
        return None;
    }
    if tree.elements(w) != outer * count || tree.elements(at) != outer * inner {
        return None;
    }
    let (x, eps, table, ids, table_rows) = match_pair(tree, mul.args[0], mul.args[1], shape)?;
    if table_rows == 0
        || tree.elements(table) != table_rows * inner
        || tree.elements(ids) != outer * count
        || tree.node(ids).form.name() != "u32"
    {
        return None;
    }
    let (first, whole_rows) = tree
        .share(table)
        .and_then(|s| {
            s.first_axis0().map(|f| {
                let whole = if s.axis == 0 {
                    s.whole
                } else {
                    s.outer_axis.map_or(table_rows, |[_, _, wh]| wh)
                };
                (f, whole)
            })
        })
        .unwrap_or((0, table_rows));
    let forms = [
        plain(tree.node(x).form),
        plain(tree.node(table).form),
        plain(tree.node(w).form),
        writable(node.form),
    ];
    let cfg = RgmCudaCfg {
        outer,
        count,
        inner,
        table_rows,
        first,
        whole_rows,
        eps,
        flags: 0,
        forms,
    };
    Some(([x, table, ids, w], cfg))
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if tree.lanes < 4 {
        return None;
    }
    let (reads, c) = match_rgm(tree, at, WIDE as usize)?;
    if !reads[0..2]
        .iter()
        .chain([&reads[3]])
        .all(|&t| is_plain_float(tree.node(t).form))
    {
        return None;
    }
    let target = tessera_lower::module::Target {
        rows: c.outer as u64,
        chip: &tree.chip,
    };
    let tune = Tune::at(&tree.knobs, target);
    let two_pass = c.outer < tune.min_rows(|| c.count);
    let max_warps = (1024 / tree.lanes).clamp(1, 32);
    let default_warps = if two_pass {
        4
    } else if c.inner >= 4096 && tree.lanes <= 32 {
        16
    } else if c.inner >= 1024 {
        8
    } else {
        4
    }
    .min(max_warps);
    let warps = tune.warps(|| default_warps).min(max_warps) as u32;
    let kernel = RmsGatherMix {
        outer: c.outer,
        count: c.count,
        inner: c.inner,
        table_rows: c.table_rows,
        first: c.first,
        whole_rows: c.whole_rows,
        eps: c.eps,
        lanes: tree.lanes,
        warps,
        cache_trips: tune.cache_trips() as u32,
        two_pass,
        forms: c.forms,
    };
    if !two_pass && !kernel.use_cache() && c.forms[3].name() != "f32" {
        return None;
    }
    let mut draft = Draft::new(kernel, reads, c.outer * c.inner);
    if two_pass {
        draft = draft.scratch(c.outer * c.count);
    }
    Some(vec![draft])
}

tessera_lower::rule!("rms_gather_mix", propose);

fn rgm_bf16(form: &dyn Stored) -> Option<bool> {
    match form.name() {
        n if n == F32_FORM.name() => Some(false),
        n if n == BF16_FORM.name() => Some(true),
        _ => None,
    }
}

/// Picks `(splits, trips)` for single-launch decode `cuda_rms_gather_mix_small`.
pub(crate) fn check_small_bounds(
    outer: usize,
    count: usize,
    inner: usize,
) -> Option<(usize, usize)> {
    if outer == 0
        || outer > RGM_SM_MAX_ROWS
        || count == 0
        || count > RGM_SM_MAX_EXPERTS
        || !(RGM_SM_MIN_WIDTH..=RGM_SM_MAX_WIDTH).contains(&inner)
        || !inner.is_multiple_of(RGM_SM_BLOCK_ELEMS)
    {
        return None;
    }
    outer
        .checked_mul(count)?
        .checked_mul(inner)?
        .checked_mul(4)?;
    let blocks = inner / RGM_SM_BLOCK_ELEMS;
    let cap = (RGM_SM_MAX_CTAS / outer).clamp(2, 16).min(blocks);
    let mut splits = cap;
    while splits >= 2 && !blocks.is_multiple_of(splits) {
        splits -= 1;
    }
    if splits < 2 {
        return None;
    }
    let trips = blocks / splits;
    (1..=RGM_SM_MAX_TRIPS)
        .contains(&trips)
        .then_some((splits, trips))
}

#[derive(Clone, Copy, Debug)]
struct RgmCudaCfg {
    outer: usize,
    count: usize,
    inner: usize,
    table_rows: usize,
    first: usize,
    whole_rows: usize,
    eps: f32,
    flags: u32,
    forms: [&'static dyn Stored; 4],
}

impl RgmCudaCfg {
    fn key_hash(&self) -> u64 {
        load_key((
            self.outer,
            self.count,
            self.inner,
            self.table_rows,
            self.first,
            self.whole_rows,
            self.eps.to_bits(),
            self.flags,
            self.forms.map(|f| f.name()),
        ))
    }

    fn load(&self, threads: usize, group: usize, group_bytes: f64, trips: f64, trip: Ops) -> Load {
        let (active, reads) = rgm_reads(
            self.forms,
            self.outer,
            self.count,
            self.inner,
            self.table_rows,
            self.whole_rows,
        );
        Load {
            threads,
            group,
            group_bytes,
            trips: trips * active,
            trip,
            reads,
            written: self.forms[3].bytes(self.outer * self.inner) as f64,
            flight: (self.forms[0].element_bytes() + self.forms[1].element_bytes()) * 8.0,
        }
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_rms_gather_mix",
    sizes = [self.c.outer, self.c.count, self.c.inner],
    work = self.c.outer * self.c.count * self.c.inner * 6,
    needs = needs(Backend::Cuda, RGM_PF_SMEM, RGM_PF_THREADS),
    order = Order::PerConfig,
    accepts = cuda_pf_accepts,
    emits = cuda_pf_emits,
    source = cuda_pf_source(self),
    launches = cuda_pf_launches,
    shape = Shape::grid((self.c.outer, 1), RGM_PF_THREADS),
    load = cuda_pf_load,
    load_key = self.c.key_hash(),
    unproven,
)]
struct CudaRmsGatherMixPf {
    c: RgmCudaCfg,
}

fn cuda_pf_accepts(k: &CudaRmsGatherMixPf, i: usize, f: &dyn Stored) -> bool {
    forms_accept(k.c.forms, i, f)
}
fn cuda_pf_emits(k: &CudaRmsGatherMixPf, f: &dyn Stored) -> bool {
    f.name() == k.c.forms[3].name()
}

fn cuda_pf_source(k: &CudaRmsGatherMixPf) -> Source {
    let entry = match (k.c.inner.div_ceil(RGM_PF_ELEMS), k.c.flags) {
        (1, f) if (f & 0b1011) == 0b1001 => "cuda_rgm_pf_t1_ergo",
        (_, f) if (f & 0b1011) == 0b1001 => "cuda_rgm_pf_t2_ergo",
        (1, f) if (f & 1) != 0 => "cuda_rgm_pf_t1_bf16",
        (_, f) if (f & 1) != 0 => "cuda_rgm_pf_t2_bf16",
        (1, _) => "cuda_rgm_pf_t1_f32",
        _ => "cuda_rgm_pf_t2_f32",
    };
    rgm_cuda_source_with(entry, Vec::new())
}

fn cuda_pf_launches(k: &CudaRmsGatherMixPf, step: &Step) -> Vec<Launch> {
    let c = &k.c;
    vec![Launch {
        args: vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.read(3),
            step.out(),
            Arg::count(c.outer),
            Arg::count(c.count),
            Arg::count(c.inner),
            Arg::count(c.table_rows),
            Arg::count(c.first),
            Arg::value(&c.eps),
            Arg::value(&c.flags),
        ],
        shape: k.shape().expect("a grid"),
    }]
}

fn cuda_pf_load(k: &CudaRmsGatherMixPf, _: usize) -> Option<Load> {
    let c = &k.c;
    let trips = (c.count * c.inner.div_ceil(RGM_PF_ELEMS)) as f64;
    let held = match c.flags {
        f if (f & 0b1011) == 0b1001 => 56.0,
        f if (f & 1) != 0 => 64.0,
        _ => 70.0,
    };
    let ops = Ops {
        float: 24.0,
        int: 6.0,
        loads: 2.0,
        stores: 0.25,
        width: 16.0,
        fresh: 1.0,
        held,
        ..Ops::default()
    };
    Some(c.load(
        c.outer * RGM_PF_THREADS,
        RGM_PF_THREADS,
        RGM_PF_SMEM as f64,
        trips,
        ops,
    ))
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_rms_gather_mix_small",
    sizes = [self.c.outer, self.c.count, self.c.inner],
    work = self.c.outer * self.c.count * self.c.inner * 6,
    needs = needs(Backend::Cuda, self.smem_bytes(), RGM_SM_THREADS),
    order = Order::PerConfig,
    accepts = cuda_sm_accepts,
    emits = cuda_sm_emits,
    emits_at = cuda_sm_emits_at,
    source = cuda_sm_source(self),
    launches = cuda_sm_launches,
    shape = Shape::grid((self.splits, self.c.outer), RGM_SM_THREADS),
    load = cuda_sm_load,
    load_key = load_key((self.splits, self.trips, self.c.key_hash())),
    unproven,
)]
struct CudaRmsGatherMixSmall {
    c: RgmCudaCfg,
    splits: usize,
    trips: usize,
}

impl CudaRmsGatherMixSmall {
    fn cache_x_smem(&self) -> bool {
        self.trips == 1 && (self.c.flags & 1) != 0
    }
    fn smem_bytes(&self) -> usize {
        // x and table slices live in registers; smem holds only per-expert scalars.
        164
    }
}

fn cuda_sm_accepts(k: &CudaRmsGatherMixSmall, i: usize, f: &dyn Stored) -> bool {
    forms_accept(k.c.forms, i, f)
}
fn cuda_sm_emits(k: &CudaRmsGatherMixSmall, f: &dyn Stored) -> bool {
    f.name() == k.c.forms[3].name()
}
fn cuda_sm_emits_at(k: &CudaRmsGatherMixSmall, output: usize, f: &dyn Stored) -> bool {
    output != 0 || f.name() == k.c.forms[3].name()
}

fn cuda_sm_source(k: &CudaRmsGatherMixSmall) -> Source {
    let entry = match (k.trips, k.cache_x_smem()) {
        (1, true) => "cuda_rgm_sm_t1_bf16",
        (1, false) => "cuda_rgm_sm_t1_mix",
        (2, _) => "cuda_rgm_sm_t2_mix",
        (3, _) => "cuda_rgm_sm_t3_mix",
        _ => "cuda_rgm_sm_t4_mix",
    };
    rgm_cuda_source_with(entry, Vec::new())
}

fn cuda_sm_launches(k: &CudaRmsGatherMixSmall, step: &Step) -> Vec<Launch> {
    let c = &k.c;
    vec![Launch {
        args: vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.read(3),
            step.out_at(0),
            step.out_at(1),
            step.out_at(2),
            Arg::count(c.count),
            Arg::count(c.inner),
            Arg::count(k.splits),
            Arg::count(c.table_rows),
            Arg::count(c.first),
            Arg::value(&c.eps),
            Arg::value(&c.flags),
        ],
        shape: k.shape().expect("a grid"),
    }]
}

fn cuda_sm_load(k: &CudaRmsGatherMixSmall, _: usize) -> Option<Load> {
    let (c, sm) = (&k.c, k.cache_x_smem());
    let ops = Ops {
        float: 20.0,
        int: 6.0,
        loads: if sm { 2.0 } else { 3.0 },
        stores: 0.25,
        width: 16.0,
        fresh: 1.0,
        held: if sm { 72.0 } else { 96.0 },
        ..Ops::default()
    };
    Some(c.load(
        c.outer * k.splits * RGM_SM_THREADS,
        RGM_SM_THREADS,
        k.smem_bytes() as f64,
        (c.count * k.trips) as f64,
        ops,
    ))
}

fn propose_cuda(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (reads, mut c) = match_rgm(tree, at, 8)?;
    for (i, fm) in c.forms.into_iter().enumerate() {
        c.flags |= u32::from(rgm_bf16(fm)?) << i;
    }
    let out_len = c.outer * c.inner;
    let mut drafts = Vec::new();
    if let Some((splits, trips)) = check_small_bounds(c.outer, c.count, c.inner) {
        drafts.push(
            Draft::new(CudaRmsGatherMixSmall { c, splits, trips }, reads, out_len)
                .scratch(c.outer * splits * RGM_SM_MAX_EXPERTS)
                .counters(c.outer * 2)
                .choice(0),
        );
    }
    let fits_pf = c.outer > RGM_SM_MAX_ROWS
        && c.inner <= 2 * RGM_PF_ELEMS
        && c.outer
            .checked_mul(c.count)
            .and_then(|v| v.checked_mul(c.inner))
            .is_some()
        && [c.outer, c.count, c.inner, c.table_rows, c.first]
            .into_iter()
            .all(|v| u32::try_from(v).is_ok());
    if fits_pf {
        drafts.push(Draft::new(CudaRmsGatherMixPf { c }, reads, out_len).choice(1));
    }
    (!drafts.is_empty()).then_some(drafts)
}

cuda_rule!("cuda_rms_gather_mix", propose_cuda);
