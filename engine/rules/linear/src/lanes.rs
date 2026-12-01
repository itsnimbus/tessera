//! A matmul for few rows, a SIMD group per column.

use crate::product::{Product, Rows, Variant, untiled};
use tessera_codegen::ir::{Body, Expr};
use tessera_codegen::prelude::*;
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::sites::Matmul;
use tessera_lower::{Draft, Kernel, Launch, Load, Needs, Shape, Step, T, Tree, knob};

/// Elements one wide load brings a lane.
const WIDE: u32 = 4;

/// Trips unrolled, so a lane keeps several loads in flight.
const AHEAD: u32 = 4;

/// Rows a SIMD group sums: each row keeps one sum.
const ROWS: usize = 32;

knob!("lanes", "max_rows", 1, 64);
knob!("lanes", "split", 0, 1);
knob!("lanes", "ahead", 1, 16);

/// Kernel names: rows whole, then rows split.
const KINDS: [&str; 2] = ["lanes", "lanes_split"];

/// Entry names, in the order of `KINDS`.
const ENTRIES: [&str; 2] = ["linear", "linear_split"];

/// A lanes kernel. The caller gives column and rows.
macro_rules! linear_kernel {
    (
        $(#[$doc:meta])* $name:ident,
        [$n:ident, $k:ident, $group:ident, $col:ident, $r:ident],
        [$cap:ident, $count:ident],
        [$($scalars:tt)*],
        [$($builds:tt)*],
        [$($column:tt)*],
        [$($from:tt)*]
    ) => {
        $(#[$doc])*
        #[kernel]
        #[allow(clippy::too_many_arguments)]
        fn $name<const WIDE: u32>(
            #[form(x_form)] x: Buf<Dyn>,
            #[form(form)] w: Buf<Dyn>,
            #[form(out_form)] out: BufMut<Dyn>,
            $($scalars)*
            $n: u32,
            $k: u32,
            #[build] lanes: u32,
            $($builds)*
            #[build] ahead: u32,
            #[build] x_form: &'static dyn Stored,
            #[build] form: &'static dyn Stored,
            #[build] out_form: &'static dyn Stored,
            #[build] gap: u32,
            #[build] per: u32,
            #[build] span: u32,
        ) {
            let $group = gid() / lanes;
            $($column)*
            let at = $col as u64 * $k as u64;
            let mut s = local::<f32>($cap);
            for $r in 0..$count as u32 {
                s[$r as usize] = 0.0;
            }
            // `per` lanes share a `span`, their loads `gap` apart.
            for i in ((lane() / per) * span + (lane() % per) * WIDE..$k)
                .by(lanes / per * span)
                .unroll(ahead)
            {
                for h in 0..span / (WIDE * per) {
                    let o = i + h * gap;
                    let c = w.load4(at + o as u64);
                    for $r in 0..$count as u32 {
                        let v = x.load4($($from)* $r as u64 * $k as u64 + o as u64);
                        s[$r as usize] += v.x * c.x;
                        s[$r as usize] += v.y * c.y;
                        s[$r as usize] += v.z * c.z;
                        s[$r as usize] += v.w * c.w;
                    }
                }
            }
            for $r in 0..$count as u32 {
                s[$r as usize] = sum32(s[$r as usize]);
            }
            if lane() != 0 {
                return;
            }
        }
    };
}

linear_kernel!(
    /// Lanes sum parts of every row, then the group reduces.
    linear,
    [n, k, col, col, r],
    [rows_cap, m],
    [],
    [#[build] m: usize, #[build] rows_cap: usize,],
    [
        if col >= n {
            return;
        }
    ],
    []
);

linear_kernel!(
    /// `linear` for many rows: each SIMD group sums `rows` rows.
    linear_split,
    [n, k, group, col, r],
    [rows, rows],
    [m: u32,],
    [#[build] rows: usize,],
    [
        let col = group % n;
        let start = group / n * rows as u32;
        if start >= m {
            return;
        }
        // The last chunk moves back to end at `m`.
        let mut base = start;
        if start + rows as u32 > m {
            base = m - rows as u32;
        }
        let from = base as u64 * k as u64;
    ],
    [from +]
);

/// `x[m, k]` times `w[n, k]` transposed, per SIMD group.
#[derive(Clone, Debug, Kernel)]
#[launch(
    name = self.product.form.suffixed(self.kind()),
    sizes = self.product.sizes(),
    work = self.product.work(),
    accepts = self.product.accepts(input, form),
    emits = self.product.emits(form),
    needs = Needs::lanes(self.lanes),
    // The lanes sum in one fixed tree on every device.
    order = Order::PerConfig,
    source = self.product.source(self.tree(), self.rows.kind(ENTRIES)),
    launches = lanes_launches,
    shape = Shape::Line(self.product.n * self.chunks() * self.lanes),
    load = lanes_load,
    load_key = self.product.rows_key(self.rows, (self.rows.cap, self.ahead)),
    unproven,
)]
pub(crate) struct Lanes {
    pub product: Product,
    pub rows: Rows,
    pub ahead: u32,
    pub lanes: usize,
}

impl Lanes {
    fn kind(&self) -> &'static str {
        self.rows.kind(KINDS)
    }

    fn chunks(&self) -> usize {
        self.product.chunks(self.rows)
    }

    /// Variant key shared by IR and loop-trip caches.
    fn variant(&self) -> Variant {
        let rows = self.product.fixed_rows(self.rows);
        let (cap, ahead) = (self.rows.cap as u8, self.ahead as usize);
        let mut key = self.product.variant(self.kind(), rows, cap, ahead);
        key.7 = self.lanes;
        key
    }

    /// The kernel with the chain's operands and its stores added.
    fn tree(&self) -> Body {
        let Product {
            m,
            x_form,
            form,
            out_form,
            ..
        } = self.product;
        let gap = form.pairs() as u32;
        let (per, span) = ((gap / WIDE).max(1), (2 * gap).max(WIDE));
        let (cap, ahead, lanes) = (self.rows.cap, self.ahead, self.lanes as u32);
        if self.rows.split {
            let build = || {
                linear_split_ir::<WIDE>(lanes, cap, ahead, x_form, form, out_form, gap, per, span)
            };
            let mut body = self.product.tree(self.variant(), build);
            body.stmts.push(self.product.split_rows(cap, "s"));
            return body;
        }
        let build =
            || linear_ir::<WIDE>(lanes, m, cap, ahead, x_form, form, out_form, gap, per, span);
        let mut body = self.product.tree(self.variant(), build);
        body.stmts
            .push(self.product.rows("r", "s", Expr::var("col")));
        body
    }
}

fn lanes_load(k: &Lanes, _: usize) -> Option<Load> {
    let Product {
        m,
        n,
        k: depth,
        form,
        out_form,
        ..
    } = k.product;
    let loads = 1 + usize::from(form.pairs() > 0);
    let bytes = form.bytes(WIDE as usize) * loads;
    Some(Load {
        threads: n * k.chunks() * k.lanes,
        group: 256,
        trips: depth.div_ceil(k.lanes * WIDE as usize * loads) as f64,
        trip: k.product.trip(k.variant(), || k.tree()),
        reads: k.product.chunk_reads(k.chunks()),
        written: out_form.bytes(m * n) as f64,
        flight: (bytes * k.ahead as usize) as f64,
        ..Load::default()
    })
}

fn lanes_launches(k: &Lanes, step: &Step) -> Vec<Launch> {
    let shape = k.shape().expect("a line");
    k.product.rows_launch(step, k.rows, shape)
}

/// Whether the wide loads and lane spans fit `m`.
pub(crate) fn fits(tree: &Tree, m: &Matmul) -> bool {
    let gap = m.form.pairs();
    // Wide loads need whole groups of four, pairs whole spans.
    let span = (2 * gap).max(WIDE as usize);
    // Lanes sharing a span split the group evenly.
    let per = (gap / WIDE as usize).max(1);
    m.picked.is_none() && m.k.is_multiple_of(span) && tree.lanes.is_multiple_of(per)
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let max_rows = |rows| crate::shape_knob(tree, rows, "lanes", "max_rows").unwrap_or(ROWS);
    let knob = |rows| crate::shape_knob(tree, rows, "lanes", "split");
    let splits = |m| knob(m).map_or(untiled(tree), |v| v != 0);
    let keep = |m: &Matmul| fits(tree, m) && (splits(m.m) || m.m <= max_rows(m.m));
    let (product, reads) = Product::find_if(tree, at, keep)?;
    let gap = product.form.pairs() as u32;
    let default_ahead = match (gap, product.form.heavy()) {
        (0, true) => 1,
        (0, false) => AHEAD,
        _ => 2,
    };
    let ahead =
        crate::shape_knob(tree, product.m, "lanes", "ahead").map_or(default_ahead, |v| v as u32);
    let len = product.outputs();
    let rows = Rows::of(product.m, max_rows(product.m), ROWS);
    if !product.indexed(rows, tree.lanes) {
        return None;
    }
    let lanes = Lanes {
        product,
        rows,
        ahead,
        lanes: tree.lanes,
    };
    Some(vec![Draft::new(lanes, reads, len)])
}

tessera_lower::rule!("lanes", propose);
