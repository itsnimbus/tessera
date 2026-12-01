//! RMS norm, one SIMD group or one block per row.

use crate::{AHEAD, WIDE};
use tessera_codegen::prelude::*;
use tessera_graph::{Op, Order, Stage, View};
use tessera_lower::form::{F32_FORM, Load as Stored, plain, writable};
use tessera_lower::{
    Draft, Kernel, Launch, Load, Needs, Shape, Source, Step, T, Term, ToArg, Tree, sites,
};

pub(crate) use super::{CACHE_TRIPS, MAX_WARPS, RowCfg, WARPS};

/// Declares row-norm tuning knobs for one kernel rule.
macro_rules! norm_knobs {
    ($k:literal) => {
        $crate::__knob!($k, "warps", 1, 32);
        $crate::__knob!($k, "wide_warps", 1, 32);
        $crate::__knob!($k, "block_min", 32, 65536);
        $crate::__knob!($k, "wide_block_min", 32, 65536);
        $crate::__knob!($k, "wide_warps_min", 32, 131072);
        $crate::__knob!($k, "block_rows", 1, 65536);
        $crate::__knob!($k, "wide_block_rows", 1, 65536);
        $crate::__knob!($k, "cache_trips", 0, 32);
        $crate::__knob!($k, "ahead", 1, 16);
    };
}

pub(crate) use norm_knobs;
norm_knobs!("lane_norm");

/// Thread count in block mode for `warps`.
pub(crate) fn block_threads(warps: u32, lanes: usize) -> u32 {
    warps * lanes as u32
}

/// Trip count cached in registers, or zero when too wide.
pub(crate) fn cache_trips(
    width: usize,
    block: bool,
    warps: u32,
    max_trips: u32,
    lanes: usize,
) -> u32 {
    if max_trips == 0 {
        return 0;
    }
    let trips = width.div_ceil(stride(block, warps, lanes)) as u32;
    if trips <= max_trips { trips } else { 0 }
}

/// Elements one pass of a row's threads covers.
fn stride(block: bool, warps: u32, lanes: usize) -> usize {
    let groups = if block { warps as usize } else { 1 };
    groups * lanes * WIDE as usize
}

/// Whether `width` divides the row tile cleanly.
pub(crate) fn exact_trips(width: usize, block: bool, warps: u32, lanes: usize) -> bool {
    width.is_multiple_of(stride(block, warps, lanes))
}

/// Source entry tag capturing block warps, cached trips, and alignment.
pub(crate) fn row_tag(
    width: usize,
    block: bool,
    warps: u32,
    max_trips: u32,
    ahead: u32,
    lanes: usize,
) -> String {
    let mut tag = String::new();
    if block && warps != WARPS {
        tag.push_str(&format!("_w{warps}"));
    }
    let cached = cache_trips(width, block, warps, max_trips, lanes);
    if cached > 0 {
        tag.push_str(&format!("_c{cached}"));
        if exact_trips(width, block, warps, lanes) {
            tag.push('x');
        }
    } else if max_trips != CACHE_TRIPS {
        tag.push_str("_nc");
    }
    if ahead != AHEAD {
        tag.push_str(&format!("_a{ahead}"));
    }
    tag
}

/// Reduces per-thread partial sums across all warps in a block.
#[kernel]
pub(crate) fn block_sum(
    acc: f32,
    #[build] lanes: u32,
    #[build] warps: u32,
    #[build] cap: u32,
) -> f32 {
    let mut red = shared::<f32>(cap);
    if lane() == 0 {
        red[lid() / lanes] = acc;
    }
    barrier();
    let mut tot = 0.0f32;
    for w_i in 0..warps {
        tot += red[w_i];
    }
    tot
}

/// Loads up to three four-wide vectors and optional 1D bias.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn load_sum4(
    #[form(a_form)] a: Buf<Dyn>,
    #[form(b_form)] b: Buf<Dyn>,
    #[form(c_form)] c: Buf<Dyn>,
    #[form(in_bias_form)] in_bias: Buf<Dyn>,
    off: u64,
    col: u64,
    #[build] a_form: &'static dyn Stored,
    #[build] b_form: &'static dyn Stored,
    #[build] c_form: &'static dyn Stored,
    #[build] in_bias_form: &'static dyn Stored,
    #[build] add2: bool,
    #[build] add3: bool,
    #[build] add_bias: bool,
) -> F32x4 {
    // A packed load decodes per lane and cannot take `+=`.
    let va = a.load4(off);
    let mut s = F32x4::new(va.x, va.y, va.z, va.w);
    if add2 {
        let vb = b.load4(off);
        s.x += vb.x;
        s.y += vb.y;
        s.z += vb.z;
        s.w += vb.w;
    }
    if add3 {
        let vc = c.load4(off);
        s.x += vc.x;
        s.y += vc.y;
        s.z += vc.z;
        s.w += vc.w;
    }
    if add_bias {
        let vd = in_bias.load4(col);
        s.x += vd.x;
        s.y += vd.y;
        s.z += vd.z;
        s.w += vd.w;
    }
    s
}

/// Reloads a saved sum or recomputes the fused input sum.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn reload_or_sum4(
    #[form(a_form)] a: Buf<Dyn>,
    #[form(b_form)] b: Buf<Dyn>,
    #[form(c_form)] c: Buf<Dyn>,
    #[form(in_bias_form)] in_bias: Buf<Dyn>,
    #[form(sum_form)] sum_out: BufMut<Dyn>,
    off: u64,
    col: u64,
    #[build] a_form: &'static dyn Stored,
    #[build] b_form: &'static dyn Stored,
    #[build] c_form: &'static dyn Stored,
    #[build] in_bias_form: &'static dyn Stored,
    #[build] sum_form: &'static dyn Stored,
    #[build] add2: bool,
    #[build] add3: bool,
    #[build] add_bias: bool,
    #[build] reload_sum: bool,
) -> F32x4 {
    if reload_sum {
        sum_out.load4(off)
    } else {
        load_sum4(
            a,
            b,
            c,
            in_bias,
            off,
            col,
            a_form,
            b_form,
            c_form,
            in_bias_form,
            add2,
            add3,
            add_bias,
        )
    }
}

/// Scales four values by `inv`, optional weight and bias.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn scale_store4(
    #[form(w_form)] w: Buf<Dyn>,
    #[form(bias_form)] bias: Buf<Dyn>,
    #[form(out_form)] mut out: BufMut<Dyn>,
    off: u64,
    col: u64,
    x: f32,
    y: f32,
    z: f32,
    v: f32,
    inv: f32,
    #[build] w_form: &'static dyn Stored,
    #[build] bias_form: &'static dyn Stored,
    #[build] out_form: &'static dyn Stored,
    #[build] weighted: bool,
    #[build] plus_one: bool,
    #[build] biased: bool,
) {
    let mut o = F32x4::zero();
    let rx = x * inv;
    let ry = y * inv;
    let rz = z * inv;
    let rv = v * inv;
    if weighted {
        let g = w.load4(col);
        if plus_one {
            o.x = rx + rx * g.x;
            o.y = ry + ry * g.y;
            o.z = rz + rz * g.z;
            o.w = rv + rv * g.w;
        } else {
            o.x = rx * g.x;
            o.y = ry * g.y;
            o.z = rz * g.z;
            o.w = rv * g.w;
        }
    } else {
        o.x = rx;
        o.y = ry;
        o.z = rz;
        o.w = rv;
    }
    if biased {
        let d = bias.load4(col);
        o.x += d.x;
        o.y += d.y;
        o.z += d.z;
        o.w += d.w;
    }
    out.store4(off, o);
}

/// Sums rows, optionally saves the sum, and norms.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn rms_norm_lanes<const WIDE: u32>(
    #[form(a_form)] a: Buf<Dyn>,
    #[form(b_form)] b: Buf<Dyn>,
    #[form(c_form)] c: Buf<Dyn>,
    #[form(in_bias_form)] in_bias: Buf<Dyn>,
    #[form(w_form)] w: Buf<Dyn>,
    #[form(bias_form)] bias: Buf<Dyn>,
    #[form(out_form)] mut out: BufMut<Dyn>,
    #[form(sum_form)] mut sum_out: BufMut<Dyn>,
    rows: u32,
    width: u32,
    eps: f32,
    in_stride: u32,
    in_off: u32,
    #[build] lanes: u32,
    #[build] a_form: &'static dyn Stored,
    #[build] b_form: &'static dyn Stored,
    #[build] c_form: &'static dyn Stored,
    #[build] in_bias_form: &'static dyn Stored,
    #[build] w_form: &'static dyn Stored,
    #[build] bias_form: &'static dyn Stored,
    #[build] out_form: &'static dyn Stored,
    #[build] sum_form: &'static dyn Stored,
    #[build] add2: bool,
    #[build] add3: bool,
    #[build] add_bias: bool,
    #[build] center: bool,
    #[build] weighted: bool,
    #[build] plus_one: bool,
    #[build] w_groups: u32,
    #[build] biased: bool,
    #[build] save_sum: bool,
    #[build] reload_sum: bool,
    #[build] strided_in: bool,
    #[build] block: bool,
    #[build] warps: u32,
    #[build] shared_cap: u32,
    #[build] use_cache: bool,
    #[build] cached: u32,
    #[build] cache_cap: u32,
    #[build] cache_slots: usize,
    #[build] ahead: u32,
    #[build] exact: bool,
) {
    let group_w = if block { warps * lanes } else { lanes };
    let row = gid() / group_w;
    if row >= rows {
        return;
    }
    let at = row as u64 * width as u64;
    let w_at = if w_groups > 1 {
        (row % w_groups) as u64 * width as u64
    } else {
        0u64
    };
    let mut in_at = at;
    if strided_in {
        in_at = row as u64 * in_stride as u64 + in_off as u64;
    }
    let first = if block { lid() } else { lane() };
    let mut vals = local::<f32>(cache_slots);
    let mut acc = 0.0f32;
    let mut mean = 0.0f32;
    if use_cache {
        for t in (0..cached).unroll(cache_cap) {
            let i = first * WIDE + t * (group_w * WIDE);
            if exact || i < width {
                let off = at + i as u64;
                let s = load_sum4(
                    a,
                    b,
                    c,
                    in_bias,
                    in_at + i as u64,
                    i as u64,
                    a_form,
                    b_form,
                    c_form,
                    in_bias_form,
                    add2,
                    add3,
                    add_bias,
                );
                if save_sum {
                    sum_out.store4(off, s);
                }
                let idx = (t * WIDE) as usize;
                vals[idx] = s.x;
                vals[idx + 1] = s.y;
                vals[idx + 2] = s.z;
                vals[idx + 3] = s.w;
                if center {
                    acc += (s.x + s.y) + (s.z + s.w);
                } else {
                    acc += s.x * s.x + s.y * s.y + s.z * s.z + s.w * s.w;
                }
            }
        }
    } else {
        for i in (first * WIDE..width).by(group_w * WIDE).unroll(ahead) {
            let off = at + i as u64;
            let s = load_sum4(
                a,
                b,
                c,
                in_bias,
                in_at + i as u64,
                i as u64,
                a_form,
                b_form,
                c_form,
                in_bias_form,
                add2,
                add3,
                add_bias,
            );
            if save_sum {
                sum_out.store4(off, s);
            }
            if center {
                acc += (s.x + s.y) + (s.z + s.w);
            } else {
                acc += s.x * s.x + s.y * s.y + s.z * s.z + s.w * s.w;
            }
        }
    }
    if center {
        acc = sum32(acc);
        let sum_x = if block {
            block_sum(acc, lanes, warps, shared_cap)
        } else {
            acc
        };
        mean = sum_x / width as f32;
        acc = 0.0f32;
        if use_cache {
            for t in (0..cached).unroll(cache_cap) {
                let i = first * WIDE + t * (group_w * WIDE);
                if exact || i < width {
                    let idx = (t * WIDE) as usize;
                    let dx = vals[idx] - mean;
                    let dy = vals[idx + 1] - mean;
                    let dz = vals[idx + 2] - mean;
                    let dw = vals[idx + 3] - mean;
                    vals[idx] = dx;
                    vals[idx + 1] = dy;
                    vals[idx + 2] = dz;
                    vals[idx + 3] = dw;
                    acc += dx * dx + dy * dy + dz * dz + dw * dw;
                }
            }
        } else {
            for i in (first * WIDE..width).by(group_w * WIDE).unroll(ahead) {
                let off = at + i as u64;
                let load_off = if reload_sum { off } else { in_at + i as u64 };
                let s = reload_or_sum4(
                    a,
                    b,
                    c,
                    in_bias,
                    sum_out,
                    load_off,
                    i as u64,
                    a_form,
                    b_form,
                    c_form,
                    in_bias_form,
                    sum_form,
                    add2,
                    add3,
                    add_bias,
                    reload_sum,
                );
                let dx = s.x - mean;
                let dy = s.y - mean;
                let dz = s.z - mean;
                let dw = s.w - mean;
                acc += dx * dx + dy * dy + dz * dz + dw * dw;
            }
        }
    }
    acc = sum32(acc);
    let tot = if block {
        block_sum(acc, lanes, warps, shared_cap)
    } else {
        acc
    };
    let inv = rsqrt(tot / width as f32 + eps);
    if use_cache {
        for t in (0..cached).unroll(cache_cap) {
            let i = first * WIDE + t * (group_w * WIDE);
            if exact || i < width {
                let idx = (t * WIDE) as usize;
                scale_store4(
                    w,
                    bias,
                    out,
                    at + i as u64,
                    w_at + i as u64,
                    vals[idx],
                    vals[idx + 1],
                    vals[idx + 2],
                    vals[idx + 3],
                    inv,
                    w_form,
                    bias_form,
                    out_form,
                    weighted,
                    plus_one,
                    biased,
                );
            }
        }
    } else {
        for i in (first * WIDE..width).by(group_w * WIDE).unroll(ahead) {
            let off = at + i as u64;
            let load_off = if reload_sum { off } else { in_at + i as u64 };
            let mut s = reload_or_sum4(
                a,
                b,
                c,
                in_bias,
                sum_out,
                load_off,
                i as u64,
                a_form,
                b_form,
                c_form,
                in_bias_form,
                sum_form,
                add2,
                add3,
                add_bias,
                reload_sum,
            );
            if center {
                s.x -= mean;
                s.y -= mean;
                s.z -= mean;
                s.w -= mean;
            }
            scale_store4(
                w,
                bias,
                out,
                off,
                w_at + i as u64,
                s.x,
                s.y,
                s.z,
                s.w,
                inv,
                w_form,
                bias_form,
                out_form,
                weighted,
                plus_one,
                biased,
            );
        }
    }
}

/// An RMS norm over `rows` of `width`, one launch.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = match (self.weighted, self.block, self.plus_one) {
        (true, true, true) => "block_norm1",
        (true, true, false) => "block_norm",
        (false, true, _) => "block_rms",
        (true, false, true) => "lane_norm1",
        (true, false, false) => "lane_norm",
        (false, false, _) => "lane_rms",
    },
    launches = norm_launches,
    shape = row_shape(self.rows, self.block, self.warps, self.lanes),
    work = self.rows * self.width,
    needs = row_needs(self.block, self.warps, self.lanes),
    // Rows sum alike at any count. Other kernels differ.
    order = Order::PerConfig,
    accepts = norm_accepts,
    emits = norm_emits,
    source = norm_source,
    load = norm_load,
    load_key = tessera_lower::load_key((
        self.rows, self.width, self.eps.to_bits(),
        (self.weighted, self.plus_one, self.w_groups, self.block, self.strided_in()),
        self.warps, self.cache_trips, self.ahead,
        (self.x_form.name(), self.w_form.name(), self.out_form.name()),
    )),
    unproven,
)]
pub(crate) struct LaneNorm {
    pub lanes: usize,
    pub rows: usize,
    pub width: usize,
    pub eps: f32,
    pub weighted: bool,
    pub plus_one: bool,
    pub w_groups: u32,
    pub block: bool,
    pub warps: u32,
    pub cache_trips: u32,
    pub ahead: u32,
    pub in_stride: usize,
    pub in_off: usize,
    pub x_form: &'static dyn Stored,
    pub w_form: &'static dyn Stored,
    pub out_form: &'static dyn Stored,
}

impl LaneNorm {
    fn strided_in(&self) -> bool {
        self.in_stride != self.width || self.in_off != 0
    }
}

/// Launch grid for `rows` in block or lane mode.
pub(crate) fn row_shape(rows: usize, block: bool, warps: u32, lanes: usize) -> Shape {
    if block {
        Shape::Grid {
            across: rows,
            down: 1,
            threads: block_threads(warps, lanes) as usize,
        }
    } else {
        Shape::Line(rows * lanes)
    }
}

/// Device requirements for block or lane row kernels.
pub(crate) fn row_needs(block: bool, warps: u32, lanes: usize) -> Needs {
    if block {
        Needs {
            lanes,
            group_bytes: 4 * warps.max(MAX_WARPS) as usize,
            group_threads: block_threads(warps, lanes) as usize,
            ..Needs::default()
        }
    } else {
        Needs::lanes(lanes)
    }
}

fn norm_accepts(k: &LaneNorm, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == k.x_form.name(),
        1 => form.name() == k.w_form.name(),
        _ => !form.narrow(),
    }
}

fn norm_emits(k: &LaneNorm, form: &dyn Stored) -> bool {
    form.name() == k.out_form.name()
}

/// Parameters for lowering a row-wise RMS norm body.
#[derive(Clone, Copy)]
pub(crate) struct RowSpec {
    pub lanes: usize,
    pub width: usize,
    pub block: bool,
    pub warps: u32,
    pub cache_trips: u32,
    pub ahead: u32,
    pub a_form: &'static dyn Stored,
    pub b_form: &'static dyn Stored,
    pub c_form: &'static dyn Stored,
    pub in_bias_form: &'static dyn Stored,
    pub w_form: &'static dyn Stored,
    pub bias_form: &'static dyn Stored,
    pub out_form: &'static dyn Stored,
    pub sum_form: &'static dyn Stored,
    pub add2: bool,
    pub add3: bool,
    pub add_bias: bool,
    pub center: bool,
    pub weighted: bool,
    pub plus_one: bool,
    pub w_groups: u32,
    pub keep_w: bool,
    pub biased: bool,
    pub save_sum: bool,
    pub reload_sum: bool,
    pub strided_in: bool,
}

impl RowSpec {
    /// Base spec for plain row norm, overridable for fused variants.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn base(
        lanes: usize,
        width: usize,
        block: bool,
        warps: u32,
        cache_trips: u32,
        ahead: u32,
        a_form: &'static dyn Stored,
        w_form: &'static dyn Stored,
        out_form: &'static dyn Stored,
        weighted: bool,
    ) -> Self {
        Self {
            lanes,
            width,
            block,
            warps,
            cache_trips,
            ahead,
            a_form,
            b_form: F32_FORM,
            c_form: F32_FORM,
            in_bias_form: F32_FORM,
            w_form,
            bias_form: F32_FORM,
            out_form,
            sum_form: out_form,
            add2: false,
            add3: false,
            add_bias: false,
            center: false,
            weighted,
            plus_one: false,
            w_groups: 1,
            keep_w: weighted,
            biased: false,
            save_sum: false,
            reload_sum: false,
            strided_in: false,
        }
    }
}

/// Builds the IR body for a row-wise RMS norm kernel.
pub(crate) fn row_body(s: RowSpec) -> tessera_codegen::ir::Body {
    let cached = cache_trips(s.width, s.block, s.warps, s.cache_trips, s.lanes);
    let exact = exact_trips(s.width, s.block, s.warps, s.lanes);
    let shared_cap = s.warps.max(MAX_WARPS);
    let cache_cap = cached.max(1);
    let cache_slots = (cache_cap * WIDE) as usize;
    let mut body = rms_norm_lanes_ir::<WIDE>(
        s.lanes as u32,
        s.a_form,
        s.b_form,
        s.c_form,
        s.in_bias_form,
        s.w_form,
        s.bias_form,
        s.out_form,
        s.sum_form,
        s.add2,
        s.add3,
        s.add_bias,
        s.center,
        s.weighted,
        s.plus_one,
        s.w_groups,
        s.biased,
        s.save_sum,
        s.reload_sum,
        s.strided_in,
        s.block,
        s.warps,
        shared_cap,
        cached > 0,
        cached,
        cache_cap,
        cache_slots,
        s.ahead,
        exact,
    );
    if !s.add2 {
        body.params.retain(|p| p.name() != "b");
    }
    if !s.add3 {
        body.params.retain(|p| p.name() != "c");
    }
    if !s.add_bias {
        body.params.retain(|p| p.name() != "in_bias");
    }
    if !s.keep_w {
        body.params.retain(|p| p.name() != "w");
    }
    if !s.biased {
        body.params.retain(|p| p.name() != "bias");
    }
    if !s.save_sum {
        body.params.retain(|p| p.name() != "sum_out");
    }
    if !s.strided_in {
        body.params
            .retain(|p| p.name() != "in_stride" && p.name() != "in_off");
    }
    body
}

fn norm_body(k: &LaneNorm) -> tessera_codegen::ir::Body {
    row_body(norm_spec(k))
}

/// Builds the single launch for a row-wise RMS norm kernel.
pub(crate) fn row_launches(
    body: &tessera_codegen::ir::Body,
    step: &Step,
    rows: usize,
    width: usize,
    eps: f32,
    block: bool,
    warps: u32,
) -> Vec<Launch> {
    let scalar = |name: &str| match name {
        "rows" => rows.arg(),
        "width" => width.arg(),
        "eps" => eps.arg(),
        other => panic!("row norm has no field `{other}`"),
    };
    vec![Launch::of(
        body,
        step,
        false,
        &scalar,
        row_shape(rows, block, warps, body.lanes),
    )]
}

fn norm_launches(k: &LaneNorm, step: &Step) -> Vec<Launch> {
    let body = norm_body(k);
    if !k.strided_in() {
        return row_launches(&body, step, k.rows, k.width, k.eps, k.block, k.warps);
    }
    let scalar = |name: &str| match name {
        "rows" => k.rows.arg(),
        "width" => k.width.arg(),
        "eps" => k.eps.arg(),
        "in_stride" => k.in_stride.arg(),
        "in_off" => k.in_off.arg(),
        other => panic!("row norm has no field `{other}`"),
    };
    vec![Launch::of(
        &body,
        step,
        false,
        &scalar,
        row_shape(k.rows, k.block, k.warps, k.lanes),
    )]
}

fn norm_source(k: &LaneNorm) -> Source {
    let body = norm_body(k);
    let base = k.name();
    let tag = row_tag(k.width, k.block, k.warps, k.cache_trips, k.ahead, k.lanes);
    let grp = if k.w_groups > 1 {
        format!("_g{}", k.w_groups)
    } else {
        String::new()
    };
    let st = if k.strided_in() { "_strided" } else { "" };
    let entry = match (k.x_form.name(), k.w_form.name(), k.out_form.name()) {
        ("f32", "f32", "f32") => format!("plan_{base}{tag}{grp}{st}"),
        (x, w, o) => format!("plan_{base}{tag}{grp}{st}_{x}_{w}_{o}"),
    };
    Source::named(body, entry)
}

/// Builds the cost-model load for a row-wise norm spec.
pub(crate) fn row_load(s: &RowSpec, rows: usize, uncached_passes: usize) -> Option<Load> {
    let body = row_body(*s);
    let elems = rows * s.width;
    let cached = cache_trips(s.width, s.block, s.warps, s.cache_trips, s.lanes) > 0;
    let passes = if cached { 1 } else { uncached_passes };
    let mut reads = Vec::new();
    for _ in 0..passes {
        reads.push(s.a_form.bytes(elems) as f64);
        if s.add2 {
            reads.push(s.b_form.bytes(elems) as f64);
        }
        if s.add3 {
            reads.push(s.c_form.bytes(elems) as f64);
        }
    }
    if s.add_bias {
        reads.push(s.in_bias_form.bytes(s.width) as f64);
    }
    if s.weighted {
        reads.push(s.w_form.bytes(s.width * s.w_groups as usize) as f64);
    }
    if s.biased {
        reads.push(s.bias_form.bytes(s.width) as f64);
    }
    let mut written = s.out_form.bytes(elems) as f64;
    if s.save_sum {
        written += s.sum_form.bytes(elems) as f64;
    }
    let span = (WIDE * s.ahead) as usize;
    let mut flight = s.a_form.bytes(span) as f64;
    if s.add2 {
        flight += s.b_form.bytes(span) as f64;
    }
    if s.add3 {
        flight += s.c_form.bytes(span) as f64;
    }
    let threads = block_threads(s.warps, s.lanes) as usize;
    let per_row = if s.block { threads } else { s.lanes };
    let trips = if cached {
        1.0
    } else {
        (s.width as f64 / (per_row * WIDE as usize) as f64).ceil()
    };
    Some(Load {
        threads: rows * per_row,
        group: threads,
        trips,
        trip: body.trip(),
        reads,
        written,
        flight,
        ..Load::default()
    })
}

/// Matches `r + r * gain` where `r` is `rms(x, eps)`.
pub(crate) fn rms_plus_one(tree: &Tree, at: T) -> Option<(T, T, f32, usize, usize, u32)> {
    let node = tree.node(at);
    let Term::Stage(Stage::Add) = &node.term else {
        return None;
    };
    let [a, b] = node.args.as_slice() else {
        return None;
    };
    let (len, full_w) = (tree.elements(at), *node.shape.last()?);
    for &(r, m) in &[(*a, *b), (*b, *a)] {
        let r_base = match &tree.node(r).term {
            Term::Op(Op::View(View::Reshape(_))) => *tree.node(r).args.first()?,
            _ => r,
        };
        let Term::Stage(Stage::Rms { eps }) = &tree.node(r_base).term else {
            continue;
        };
        let [x] = tree.node(r_base).args.as_slice() else {
            continue;
        };
        let m_node = tree.node(m);
        if tree.root(m) || m_node.term != Term::Stage(Stage::Mul) {
            continue;
        }
        let [u, v] = m_node.args.as_slice() else {
            continue;
        };
        let gain = if *u == r && tree.elements(*v) == full_w {
            *v
        } else if *v == r && tree.elements(*u) == full_w {
            *u
        } else {
            continue;
        };
        let width = *tree.node(*x).shape.last()?;
        if width > 0
            && tree.elements(*x) == len
            && full_w.is_multiple_of(width)
            && (len / width).is_multiple_of(full_w / width)
        {
            let groups = u32::try_from(full_w / width).ok()?;
            return Some((*x, gain, *eps, len, width, groups));
        }
    }
    None
}

fn norm_spec(k: &LaneNorm) -> RowSpec {
    RowSpec {
        keep_w: true,
        plus_one: k.plus_one,
        w_groups: k.w_groups,
        strided_in: k.strided_in(),
        ..RowSpec::base(
            k.lanes,
            k.width,
            k.block,
            k.warps,
            k.cache_trips,
            k.ahead,
            k.x_form,
            k.w_form,
            k.out_form,
            k.weighted,
        )
    }
}

fn norm_load(k: &LaneNorm, _: usize) -> Option<Load> {
    row_load(&norm_spec(k), k.rows, 2)
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (x, w, eps, weighted, plus_one, w_groups, len, width) =
        if let Some((x, g, eps, len, width, groups)) = rms_plus_one(tree, at) {
            (x, Some(g), eps, true, true, groups, len, width)
        } else {
            let site: sites::Stage = tree.site(at)?;
            let (eps, weighted) = site.rms()?;
            let w = site.operand.map(|(o, _)| o);
            (site.x, w, eps, weighted, false, 1, site.len, site.width)
        };
    if !width.is_multiple_of(WIDE as usize) {
        return None;
    }
    let x_form = plain(tree.node(x).form);
    let w_form = w.map_or(x_form, |o| plain(tree.node(o).form));
    let out_form = writable(tree.node(at).form);
    let rows = len / width;
    let cfg = RowCfg::of(tree, rows, "lane_norm");
    let block = cfg.use_block(rows, width);
    let kernel = LaneNorm {
        lanes: tree.lanes,
        rows,
        width,
        eps,
        weighted,
        plus_one,
        w_groups,
        block,
        warps: cfg.warps(width),
        cache_trips: cfg.cache_trips,
        ahead: cfg.ahead,
        in_stride: width,
        in_off: 0,
        x_form,
        w_form,
        out_form,
    };
    let mut drafts = vec![Draft::new(kernel, [x, w.unwrap_or(x)], len).choice(0)];
    if let Some((src, in_stride, in_off)) = super::peel_row_slice(tree, x, rows, width, x_form) {
        let strided = LaneNorm {
            in_stride,
            in_off,
            ..kernel
        };
        let reads = [src, w.unwrap_or(src)];
        drafts.push(Draft::new(strided, reads, len).choice(1));
    }
    Some(drafts)
}

tessera_lower::rule!("lane_norm", propose);
