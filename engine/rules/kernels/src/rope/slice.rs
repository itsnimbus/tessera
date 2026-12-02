//! Fused strided slice and rotary embedding.

use crate::io_name;
use tessera_codegen::prelude::*;
use tessera_graph::{Op, View};
use tessera_lower::form::{F32_FORM, Load as Stored};
use tessera_lower::{
    Home, Kernel, Launch, Load, Shape, Source, Step, T, Term, ToArg, Tree, load_key,
};

/// Fused strided slice and rotary embedding into a dense output.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn slice_rope(
    #[form(in_form)] x: Buf<Dyn>,
    freqs: Buf<F32>,
    #[form(out_form)] mut out: BufMut<Dyn>,
    positions: u32,
    heads: u32,
    width: u32,
    src_stride: u32,
    col_off: u32,
    #[build] in_form: &'static dyn Stored,
    #[build] out_form: &'static dyn Stored,
    #[build] wide: bool,
) {
    let pairs = width / 2;
    if wide {
        let pairs4 = pairs / 4;
        if gid() >= positions * heads * pairs4 {
            return;
        }
        let p4 = gid() % pairs4;
        let h = (gid() / pairs4) % heads;
        let s = gid() / (pairs4 * heads);
        let p = p4 * 4;
        let src_at = (s * src_stride + col_off + h * width) as u64;
        let dst_at = ((s * heads + h) * width) as u64;
        let f_at = (s * width + 2 * p) as u64;
        let a = x.load4(src_at + p as u64);
        let b = x.load4(src_at + (pairs + p) as u64);
        let f01 = freqs.load4(f_at);
        let f23 = freqs.load4(f_at + 4);
        let mut oa = F32x4::zero();
        let mut ob = F32x4::zero();
        oa.x = a.x * f01.x - b.x * f01.y;
        ob.x = a.x * f01.y + b.x * f01.x;
        oa.y = a.y * f01.z - b.y * f01.w;
        ob.y = a.y * f01.w + b.y * f01.z;
        oa.z = a.z * f23.x - b.z * f23.y;
        ob.z = a.z * f23.y + b.z * f23.x;
        oa.w = a.w * f23.z - b.w * f23.w;
        ob.w = a.w * f23.w + b.w * f23.z;
        out.store4(dst_at + p as u64, oa);
        out.store4(dst_at + (pairs + p) as u64, ob);
    } else {
        if gid() >= positions * heads * pairs {
            return;
        }
        let pair = gid() % pairs;
        let h = (gid() / pairs) % heads;
        let s = gid() / (pairs * heads);
        let src_at = (s * src_stride + col_off + h * width) as u64;
        let dst_at = ((s * heads + h) * width) as u64;
        let c = freqs[(s * width + 2 * pair) as u64];
        let sn = freqs[(s * width + 2 * pair + 1) as u64];
        let a = pair;
        let b = pairs + pair;
        let x0 = x[src_at + a as u64];
        let x1 = x[src_at + b as u64];
        out[dst_at + a as u64] = x0 * c - x1 * sn;
        out[dst_at + b as u64] = x0 * sn + x1 * c;
    }
}

/// Fused strided slice and RoPE, vectorized when four-aligned.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = slice_rope_name(self),
    launches = slice_rope_launch,
    shape = slice_rope_shape(self),
    work = self.positions * self.heads * self.width,
    accepts = slice_rope_accepts,
    emits = slice_rope_emits,
    source = slice_rope_source,
    load = slice_rope_load, load_key = load_key((self.positions, self.heads, self.width, self.wide, self.in_form.name(), self.out_form.name())),
    unproven,
)]
pub(super) struct SliceRope {
    pub positions: usize,
    pub heads: usize,
    pub width: usize,
    pub src_stride: usize,
    pub col_off: usize,
    pub in_form: &'static dyn Stored,
    pub out_form: &'static dyn Stored,
    pub wide: bool,
}

fn slice_rope_name(k: &SliceRope) -> &'static str {
    if k.wide {
        "slice_rope_x4"
    } else {
        "slice_rope"
    }
}

fn slice_rope_shape(k: &SliceRope) -> Shape {
    let pairs = k.width / 2;
    let per = if k.wide { pairs / 4 } else { pairs };
    Shape::Line(k.positions * k.heads * per)
}

fn slice_rope_accepts(k: &SliceRope, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == k.in_form.name(),
        1 => form.name() == F32_FORM.name(),
        _ => !form.narrow(),
    }
}

fn slice_rope_emits(k: &SliceRope, form: &dyn Stored) -> bool {
    form.name() == k.out_form.name()
}

fn slice_rope_body(k: &SliceRope) -> tessera_codegen::ir::Body {
    slice_rope_ir(k.in_form, k.out_form, k.wide)
}

fn slice_rope_launch(k: &SliceRope, step: &Step) -> Vec<Launch> {
    let body = slice_rope_body(k);
    let scalar = |name: &str| match name {
        "positions" => k.positions.arg(),
        "heads" => k.heads.arg(),
        "width" => k.width.arg(),
        "src_stride" => k.src_stride.arg(),
        "col_off" => k.col_off.arg(),
        other => panic!("slice_rope has no field `{other}`"),
    };
    vec![Launch::of(&body, step, false, &scalar, slice_rope_shape(k))]
}

fn slice_rope_source(k: &SliceRope) -> Source {
    Source::named(slice_rope_body(k), io_name(k.name(), k.in_form, k.out_form))
}

fn slice_rope_load(k: &SliceRope, _: usize) -> Option<Load> {
    let body = slice_rope_body(k);
    let elems = k.positions * k.heads * k.width;
    let per = if k.wide { k.width / 8 } else { k.width / 2 };
    Some(Load {
        threads: k.positions * k.heads * per,
        group: 256,
        trips: 1.0,
        trip: body.trip(),
        reads: vec![
            k.in_form.bytes(elems) as f64,
            4.0 * (k.positions * k.width) as f64,
        ],
        written: k.out_form.bytes(elems) as f64,
        flight: k.in_form.bytes(if k.wide { 8 } else { 2 }) as f64
            + if k.wide { 32.0 } else { 8.0 },
        ..Load::default()
    })
}

/// Unshared slice (past any reshapes) feeding `x`, if row-aligned.
pub(super) fn fused_slice(
    tree: &Tree,
    mut cur: T,
    positions: usize,
    heads: usize,
    width: usize,
) -> Option<(T, usize, usize)> {
    while matches!(tree.node(cur).term, Term::Op(Op::View(View::Reshape(_)))) {
        if tree.root(cur) {
            return None;
        }
        cur = tree.node(cur).args[0];
    }
    if tree.root(cur) {
        return None;
    }
    let node = tree.node(cur);
    let Term::Op(Op::View(View::Slice { axis, start, .. })) = &node.term else {
        return None;
    };
    let src = node.args[0];
    let src_node = tree.node(src);
    if !src_node.form.dtype().is_float()
        || matches!(src_node.term, Term::Leaf(Home::Weight(_) | Home::Part(..)))
    {
        return None;
    }
    let a = *axis as usize;
    let outer: usize = src_node.shape[..a].iter().product();
    let inner: usize = src_node.shape[a + 1..].iter().product();
    let start = tree.eval(start)? as usize;
    if outer != positions || tree.elements(cur) != positions * heads * width {
        return None;
    }
    Some((src, src_node.shape[a] * inner, start * inner))
}
