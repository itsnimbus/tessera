//! Softmax over rows, one warp or block per row.

use crate::{AHEAD, WIDE};
use tessera_codegen::prelude::*;
use tessera_graph::{Order, Stage};
use tessera_lower::form::{Load as Stored, plain, writable};
use tessera_lower::{
    Draft, Kernel, Knobs, Launch, Load, Needs, Shape, Source, Step, T, ToArg, Tree, sites,
};

tessera_lower::knob!("lane_softmax", "warps", 1, 32);
tessera_lower::knob!("lane_softmax", "block_min", 32, 65536);
tessera_lower::knob!("lane_softmax", "wide_block_min", 32, 65536);
tessera_lower::knob!("lane_softmax", "block_rows", 1, 65536);
tessera_lower::knob!("lane_softmax", "wide_block_rows", 1, 65536);
tessera_lower::knob!("lane_softmax", "huge_width", 32, 131072);
tessera_lower::knob!("lane_softmax", "cache_trips", 0, 32);
tessera_lower::knob!("lane_softmax", "ahead", 1, 16);

/// SIMD groups sharing one wide row in block mode.
const WARPS: u32 = 8;

/// Threads per row in block mode.
fn block_threads(warps: u32, lanes: usize) -> usize {
    warps as usize * lanes
}

/// Whether `warp_max` has a shuffle chain for `lanes`.
fn chained(lanes: usize) -> bool {
    matches!(lanes, 32 | 64)
}

/// Minimum width to split across a whole block.
const BLOCK_MIN: usize = 512;

/// Minimum width that prefers block mode for prefill batches.
const WIDE_BLOCK_MIN: usize = 1024;

/// Maximum rows where narrow block-wide softmax wins.
const BLOCK_ROWS: usize = 16;

/// Maximum rows where wide block-wide softmax wins.
const WIDE_BLOCK_ROWS: usize = 2048;

/// Width above which block mode always runs.
const HUGE_WIDTH: usize = 4096;

/// Maximum wide trips held in registers across passes.
const CACHE_TRIPS: u32 = 8;

/// Tunable shape parameters for row softmax kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SoftmaxCfg {
    warps: u32,
    block_min: usize,
    wide_block_min: usize,
    block_rows: usize,
    wide_block_rows: usize,
    huge_width: usize,
    cache_trips: u32,
    ahead: u32,
}

impl SoftmaxCfg {
    /// Reads softmax tuning knobs, keeping defaults when unset.
    fn of(knobs: &Knobs) -> Self {
        Self {
            warps: knobs.get("lane_softmax", "warps").unwrap_or(WARPS as usize) as u32,
            block_min: knobs.get("lane_softmax", "block_min").unwrap_or(BLOCK_MIN),
            wide_block_min: knobs
                .get("lane_softmax", "wide_block_min")
                .unwrap_or(WIDE_BLOCK_MIN),
            block_rows: knobs
                .get("lane_softmax", "block_rows")
                .unwrap_or(BLOCK_ROWS),
            wide_block_rows: knobs
                .get("lane_softmax", "wide_block_rows")
                .unwrap_or(WIDE_BLOCK_ROWS),
            huge_width: knobs
                .get("lane_softmax", "huge_width")
                .unwrap_or(HUGE_WIDTH),
            cache_trips: knobs
                .get("lane_softmax", "cache_trips")
                .unwrap_or(CACHE_TRIPS as usize) as u32,
            ahead: knobs.get("lane_softmax", "ahead").unwrap_or(AHEAD as usize) as u32,
        }
    }

    /// Whether `rows` of `width` should run one block per row.
    fn use_block(self, rows: usize, width: usize) -> bool {
        width >= self.huge_width
            || (rows <= self.block_rows && width >= self.block_min)
            || (rows <= self.wide_block_rows && width >= self.wide_block_min)
    }
}

/// Maximum across 32 or 64 lanes via butterfly shuffles.
#[kernel]
fn warp_max(mut v: f32, #[build] lanes: u32) -> f32 {
    if lanes == 64 {
        v = max(v, shfl_xor(v, 32));
    }
    v = max(v, shfl_xor(v, 16));
    v = max(v, shfl_xor(v, 8));
    v = max(v, shfl_xor(v, 4));
    v = max(v, shfl_xor(v, 2));
    v = max(v, shfl_xor(v, 1));
    v
}

/// Reduces per-warp values across a block via sum or max.
#[kernel]
fn block_reduce<const SUM: bool>(
    v: f32,
    #[build] lanes: u32,
    #[build] warps: u32,
    #[build] cap: u32,
) -> f32 {
    let mut red = shared::<f32>(cap);
    if lane() == 0 {
        red[lid() / lanes] = v;
    }
    barrier();
    let mut acc = if SUM { 0.0f32 } else { red[0] };
    for w_i in 0..warps {
        if SUM {
            acc += red[w_i];
        } else {
            acc = max(acc, red[w_i]);
        }
    }
    barrier();
    acc
}

/// Trip count cached in registers, or zero when uncached.
fn cache_trips(
    width: usize,
    block: bool,
    wide: bool,
    warps: u32,
    max_trips: u32,
    lanes: usize,
) -> u32 {
    if !wide || max_trips == 0 {
        return 0;
    }
    let stride = if block {
        block_threads(warps, lanes)
    } else {
        lanes
    } * WIDE as usize;
    let trips = width.div_ceil(stride);
    if trips <= max_trips as usize {
        trips as u32
    } else {
        0
    }
}

/// Parallel row softmax, register-cached or two-pass online.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn softmax_lanes<const WIDE: u32>(
    #[form(x_form)] x: Buf<Dyn>,
    #[form(out_form)] mut out: BufMut<Dyn>,
    rows: u32,
    width: u32,
    #[build] lanes: u32,
    #[build] x_form: &'static dyn Stored,
    #[build] out_form: &'static dyn Stored,
    #[build] wide: bool,
    #[build] ahead: u32,
    #[build] block: bool,
    #[build] warps: u32,
    #[build] cached: u32,
    #[build] cache_slots: usize,
) {
    let group_w = if block { warps * lanes } else { lanes };
    let row = gid() / group_w;
    if row >= rows {
        return;
    }
    let at = row as u64 * width as u64;
    let first = if block { lid() } else { lane() };
    let mut hi = f32::NEG_INFINITY;
    if cached > 0 {
        let mut vals = local::<f32>(cache_slots);
        for t in (0..cached).unroll(cached) {
            let i = first * WIDE + t * (group_w * WIDE);
            if i < width {
                let v = x.load4(at + i as u64);
                let idx = (t * WIDE) as usize;
                vals[idx] = v.x;
                vals[idx + 1] = v.y;
                vals[idx + 2] = v.z;
                vals[idx + 3] = v.w;
                hi = max(hi, max(max(v.x, v.y), max(v.z, v.w)));
            }
        }
        let w_hi = warp_max(hi, lanes);
        let top = if block {
            block_reduce::<false>(w_hi, lanes, warps, warps)
        } else {
            w_hi
        };
        let mut sum = 0.0f32;
        for t in (0..cached).unroll(cached) {
            let i = first * WIDE + t * (group_w * WIDE);
            if i < width {
                let idx = (t * WIDE) as usize;
                let e0 = exp(vals[idx] - top);
                let e1 = exp(vals[idx + 1] - top);
                let e2 = exp(vals[idx + 2] - top);
                let e3 = exp(vals[idx + 3] - top);
                vals[idx] = e0;
                vals[idx + 1] = e1;
                vals[idx + 2] = e2;
                vals[idx + 3] = e3;
                sum += (e0 + e1) + (e2 + e3);
            }
        }
        sum = sum32(sum);
        let tot = if block {
            block_reduce::<true>(sum, lanes, warps, warps)
        } else {
            sum
        };
        let inv = 1.0f32 / tot;
        for t in (0..cached).unroll(cached) {
            let i = first * WIDE + t * (group_w * WIDE);
            if i < width {
                let idx = (t * WIDE) as usize;
                let o = F32x4::new(
                    vals[idx] * inv,
                    vals[idx + 1] * inv,
                    vals[idx + 2] * inv,
                    vals[idx + 3] * inv,
                );
                out.store4(at + i as u64, o);
            }
        }
    } else {
        let mut sum = 0.0f32;
        if wide {
            for i in (first * WIDE..width).by(group_w * WIDE).unroll(ahead) {
                let v = x.load4(at + i as u64);
                let qm = max(max(v.x, v.y), max(v.z, v.w));
                if qm > hi {
                    if sum != 0.0f32 {
                        sum *= exp(hi - qm);
                    }
                    hi = qm;
                }
                if qm > f32::NEG_INFINITY {
                    sum += (exp(v.x - hi) + exp(v.y - hi)) + (exp(v.z - hi) + exp(v.w - hi));
                }
            }
        } else {
            for i in (first..width).by(group_w) {
                let v = x[at + i as u64];
                if v > hi {
                    if sum != 0.0f32 {
                        sum *= exp(hi - v);
                    }
                    hi = v;
                }
                if v > f32::NEG_INFINITY {
                    sum += exp(v - hi);
                }
            }
        }
        let w_hi = warp_max(hi, lanes);
        if sum != 0.0f32 {
            sum *= exp(hi - w_hi);
        }
        sum = sum32(sum);
        let mut top = w_hi;
        let mut tot = sum;
        if block {
            let mut red_hi = shared::<f32>(warps);
            let mut red_sum = shared::<f32>(warps);
            if lane() == 0 {
                red_hi[lid() / lanes] = w_hi;
                red_sum[lid() / lanes] = sum;
            }
            barrier();
            top = red_hi[0];
            for w_i in 1..warps {
                top = max(top, red_hi[w_i]);
            }
            tot = 0.0f32;
            for w_i in 0..warps {
                let ws = red_sum[w_i];
                if ws != 0.0f32 {
                    tot += ws * exp(red_hi[w_i] - top);
                }
            }
        }
        let inv = 1.0f32 / tot;
        if wide {
            for i in (first * WIDE..width).by(group_w * WIDE).unroll(ahead) {
                let v = x.load4(at + i as u64);
                let o = F32x4::new(
                    exp(v.x - top) * inv,
                    exp(v.y - top) * inv,
                    exp(v.z - top) * inv,
                    exp(v.w - top) * inv,
                );
                out.store4(at + i as u64, o);
            }
        } else {
            for i in (first..width).by(group_w) {
                out[at + i as u64] = exp(x[at + i as u64] - top) * inv;
            }
        }
    }
}

/// Warp- or block-parallel softmax over `rows` of `width`.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.block { "block_softmax" } else { "lane_softmax" },
    launches = softmax_launches,
    shape = softmax_shape(self),
    work = self.rows * self.width,
    needs = softmax_needs(self),
    order = Order::PerConfig,
    accepts = softmax_accepts,
    emits = softmax_emits,
    source = softmax_source,
    load = softmax_load,
    load_key = tessera_lower::load_key((
        self.rows,
        self.width,
        self.block,
        self.wide,
        self.warps,
        self.cache_trips,
        self.ahead,
        self.x_form.name(),
        self.out_form.name(),
    )),
    unproven,
)]
pub(crate) struct LaneSoftmax {
    pub lanes: usize,
    pub rows: usize,
    pub width: usize,
    pub block: bool,
    pub wide: bool,
    pub warps: u32,
    pub cache_trips: u32,
    pub ahead: u32,
    pub x_form: &'static dyn Stored,
    pub out_form: &'static dyn Stored,
}

fn softmax_shape(k: &LaneSoftmax) -> Shape {
    if k.block {
        Shape::Grid {
            across: k.rows,
            down: 1,
            threads: block_threads(k.warps, k.lanes),
        }
    } else {
        Shape::Line(k.rows * k.lanes)
    }
}

fn softmax_needs(k: &LaneSoftmax) -> Needs {
    if k.block {
        Needs {
            lanes: k.lanes,
            group_bytes: 8 * k.warps as usize,
            group_threads: block_threads(k.warps, k.lanes),
            ..Needs::default()
        }
    } else {
        Needs::lanes(k.lanes)
    }
}

fn softmax_accepts(k: &LaneSoftmax, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == k.x_form.name(),
        _ => !form.narrow(),
    }
}

fn softmax_emits(k: &LaneSoftmax, form: &dyn Stored) -> bool {
    form.name() == k.out_form.name()
}

fn softmax_body(k: &LaneSoftmax) -> tessera_codegen::ir::Body {
    let cached = cache_trips(k.width, k.block, k.wide, k.warps, k.cache_trips, k.lanes);
    let cache_slots = (cached.max(1) * WIDE) as usize;
    softmax_lanes_ir::<WIDE>(
        k.lanes as u32,
        k.x_form,
        k.out_form,
        k.wide,
        k.ahead,
        k.block,
        k.warps,
        cached,
        cache_slots,
    )
}

fn softmax_launches(k: &LaneSoftmax, step: &Step) -> Vec<Launch> {
    let body = softmax_body(k);
    let scalar = |name: &str| match name {
        "rows" => k.rows.arg(),
        "width" => k.width.arg(),
        other => panic!("LaneSoftmax has no field `{other}`"),
    };
    vec![Launch::of(&body, step, false, &scalar, softmax_shape(k))]
}

fn softmax_source(k: &LaneSoftmax) -> Source {
    let body = softmax_body(k);
    let base = k.name();
    let cached = cache_trips(k.width, k.block, k.wide, k.warps, k.cache_trips, k.lanes);
    let mut mode = match (k.wide, cached) {
        (true, n) if n > 0 => format!("_c{n}"),
        (true, _) => "_w4".into(),
        (false, _) => String::new(),
    };
    if k.block && k.warps != WARPS {
        mode.push_str(&format!("_wp{}", k.warps));
    }
    if k.ahead != AHEAD {
        mode.push_str(&format!("_a{}", k.ahead));
    }
    let entry = match (k.x_form.name(), k.out_form.name()) {
        ("f32", "f32") => format!("plan_{base}{mode}"),
        (x, o) => format!("plan_{base}{mode}_{x}_{o}"),
    };
    Source::named(body, entry)
}

fn softmax_load(k: &LaneSoftmax, _: usize) -> Option<Load> {
    let body = softmax_body(k);
    let elems = k.rows * k.width;
    let x_bytes = k.x_form.bytes(elems) as f64;
    let cached = cache_trips(k.width, k.block, k.wide, k.warps, k.cache_trips, k.lanes) > 0;
    let reads = if cached {
        vec![x_bytes]
    } else {
        vec![x_bytes, x_bytes]
    };
    let per_row = if k.block {
        block_threads(k.warps, k.lanes)
    } else {
        k.lanes
    };
    let step = if k.wide { WIDE as usize } else { 1 };
    let trips = if cached {
        1.0
    } else {
        (k.width as f64 / (per_row * step) as f64).ceil()
    };
    let flight_elems = if k.wide { (WIDE * k.ahead) as usize } else { 1 };
    Some(Load {
        threads: k.rows * per_row,
        group: block_threads(k.warps, k.lanes),
        trips,
        trip: body.trip(),
        reads,
        written: k.out_form.bytes(elems) as f64,
        flight: k.x_form.bytes(flight_elems) as f64,
        ..Load::default()
    })
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site: sites::Stage = tree.site(at)?;
    if site.stage != Stage::Softmax {
        return None;
    }
    let x_form = plain(tree.node(site.x).form);
    let out_form = writable(tree.node(at).form);
    let rows = site.len / site.width;
    let width = site.width;
    if !chained(tree.lanes) {
        return None;
    }
    let cfg = SoftmaxCfg::of(&tree.knobs);
    let kernel = LaneSoftmax {
        lanes: tree.lanes,
        rows,
        width,
        block: cfg.use_block(rows, width),
        wide: width.is_multiple_of(WIDE as usize),
        warps: cfg.warps,
        cache_trips: cfg.cache_trips,
        ahead: cfg.ahead,
        x_form,
        out_form,
    };
    Some(vec![Draft::new(kernel, [site.x], site.len)])
}

tessera_lower::rule!("lane_softmax", propose);
