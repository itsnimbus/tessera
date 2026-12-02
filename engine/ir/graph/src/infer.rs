//! Per-op typing rules: shapes, dtypes and placements.

mod attend;
mod rows;

use crate::dims::{Dim, DimExpr, DimName, Poly, Shape};
use crate::node::{Graph, GroupIndex, Hca, Op, Qsa, View};
use crate::select;
use crate::types::{DType, Outer, Placement, TensorType};
use attend::{attend, heads_fit};
pub(crate) use rows::keeps_zero;
use rows::{mean, mix, row, shift};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorKind {
    Arity,
    /// A bad op parameter, like an infinite constant.
    Value,
    Reference,
    Shape,
    DType,
    Placement,
    Numerics,
    Region,
}

#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{kind:?} error: {message}")]
pub struct TypeError {
    pub kind: ErrorKind,
    pub message: String,
}

impl ErrorKind {
    pub(crate) fn err(self, message: impl Into<String>) -> TypeError {
        TypeError {
            kind: self,
            message: message.into(),
        }
    }
}

/// A side operand must hold `dtype` and `placement`.
pub(crate) fn side(
    what: &str,
    t: &TensorType,
    dtype: DType,
    placement: Placement,
) -> Result<(), TypeError> {
    need(t.dtype == dtype, ErrorKind::DType, || {
        format!("{what} are {:?}, want {dtype:?}", t.dtype)
    })?;
    need(t.placement == placement, ErrorKind::Placement, || {
        format!("{what} are {:?}, want {placement:?}", t.placement)
    })
}

pub(crate) fn need(
    ok: bool,
    kind: ErrorKind,
    message: impl FnOnce() -> String,
) -> Result<(), TypeError> {
    if ok {
        return Ok(());
    }
    Err(kind.err(message()))
}

fn undeclared(name: DimName) -> TypeError {
    ErrorKind::Reference.err(format!("undeclared dimension {name:?}"))
}

pub(crate) fn poly(dims: &[Dim], e: &DimExpr) -> Result<Poly, TypeError> {
    e.poly(dims).map_err(undeclared)
}

pub(crate) fn elements(dims: &[Dim], s: &Shape) -> Result<Poly, TypeError> {
    s.elements(dims).map_err(undeclared)
}

pub(crate) fn same(dims: &[Dim], a: &DimExpr, b: &DimExpr) -> Result<bool, TypeError> {
    Ok(poly(dims, a)? == poly(dims, b)?)
}

pub(crate) fn same_shape(dims: &[Dim], a: &Shape, b: &Shape) -> Result<bool, TypeError> {
    if a.rank() != b.rank() {
        return Ok(false);
    }
    for (x, y) in a.0.iter().zip(&b.0) {
        if !same(dims, x, y)? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// The first `n` axes.
pub(crate) fn front(s: &Shape, n: usize) -> Shape {
    Shape(s.0[..n].to_vec())
}

pub(crate) fn finite(x: f32, what: &str) -> Result<(), TypeError> {
    need(x.is_finite(), ErrorKind::Value, || format!("{what} is {x}"))
}

/// The type `op` gives `args`, or why they don't fit.
pub fn infer(g: &Graph, op: &Op, args: &[&TensorType]) -> Result<TensorType, TypeError> {
    let want = op.facts().args;
    need(args.len() == want, ErrorKind::Arity, || {
        format!("{op:?} takes {want} arguments, got {}", args.len())
    })?;
    let missing = || ErrorKind::Reference.err(format!("{op:?} names nothing in the graph"));
    match op {
        Op::Input { entry, port } => g
            .entries
            .get(*entry as usize)
            .and_then(|e| e.inputs.get(*port as usize))
            .map(|p| p.ty.clone())
            .ok_or_else(missing),
        Op::Weight(i) => g
            .weights
            .get(*i as usize)
            .map(|w| w.ty.clone())
            .ok_or_else(missing),
        Op::Matmul => matmul(&g.dims, args[0], args[1]),
        Op::Conv(c) => {
            need(c.dilation >= 1, ErrorKind::Value, || {
                format!("conv dilation is {}", c.dilation)
            })?;
            match c.state {
                Some(i) => {
                    let kept = g.kept.get(i as usize).ok_or_else(missing)?;
                    conv_rows(&g.dims, kept, c.dilation, args)
                }
                None => conv(&g.dims, args[0], args[1]),
            }
        }
        Op::Attend(a) => {
            finite(a.scale, "attention scale")?;
            need(!a.ragged || a.mask.causal(), ErrorKind::Value, || {
                format!("ragged attention is causal only, got {:?}", a.mask)
            })?;
            need(
                !a.packed() || (!a.ragged && !a.picked && !a.sinks && !a.rel_bias),
                ErrorKind::Value,
                || "packed attention cannot combine with ragged, picked, sinks or rel_bias".into(),
            )?;
            attend(&g.dims, a, args)
        }
        Op::Delta(d) => {
            finite(d.scale, "delta rule scale")?;
            match d.state {
                Some(i) => {
                    let kept = g.kept.get(i as usize).ok_or_else(missing)?;
                    delta_rows(&g.dims, kept, args)
                }
                None => delta(&g.dims, args),
            }
        }
        Op::GroupIndex(gi) => group_index(g, *gi, args),
        Op::Hca(h) => hca(g, *h, args),
        Op::Qsa(q) => qsa(&g.dims, q, args),
        Op::Row(r) => row(&g.dims, &r.0, args),
        Op::Mask(_) => select::mask(args[0]),
        Op::Append(i) => {
            let kept = g.kept.get(*i as usize).ok_or_else(missing)?;
            append(&g.dims, kept, args)
        }
        Op::Select(s) => select::select(&g.dims, s, args),
        Op::View(View::Concat) => select::concat(&g.dims, args[0], args[1]),
        Op::View(v) => select::view(&g.dims, v, args[0]),
        Op::Mean(axis) => mean(*axis, args[0]),
        Op::Mix(axis) => mix(&g.dims, *axis, args[0], args[1]),
        Op::Cast(dtype) => {
            // Rounding each rank's share is not rounding the sum.
            need(
                args[0].placement != Placement::Partial,
                ErrorKind::Placement,
                || "cast of partial sums".into(),
            )?;
            // No kernel or interp path casts other types yet.
            let plain = |d| matches!(d, DType::F32 | DType::I32 | DType::U32);
            need(
                plain(args[0].dtype) && plain(*dtype),
                ErrorKind::DType,
                || format!("no cast from {:?} to {dtype:?}", args[0].dtype),
            )?;
            Ok(TensorType {
                dtype: *dtype,
                ..args[0].clone()
            })
        }
    }
}

fn matmul(dims: &[Dim], x: &TensorType, w: &TensorType) -> Result<TensorType, TypeError> {
    use Placement::*;
    // The batch axes of `x` lead those of `w`.
    let lead = w.rank().saturating_sub(2);
    let own = x.rank().saturating_sub(1).min(lead);
    let fits = w.rank() >= 2
        && x.rank() >= 1
        && same_shape(dims, &front(&x.shape, own), &front(&w.shape, own))?;
    need(fits, ErrorKind::Shape, || {
        format!(
            "matmul takes x [.., K] and w [.., N, K], got {} and {}",
            x.shape, w.shape
        )
    })?;
    let k = x.shape.0.last().expect("rank checked");
    need(
        same(dims, k, &w.shape.0[lead + 1])?,
        ErrorKind::Shape,
        || format!("matmul K differs: x {} and w {}", x.shape, w.shape),
    )?;
    need(
        x.dtype.is_float() && x.dtype == w.dtype,
        ErrorKind::DType,
        || {
            format!(
                "matmul needs matching floats, got {:?} and {:?}",
                x.dtype, w.dtype
            )
        },
    )?;
    let last = x.rank() as u32 - 1;
    let n = lead as u32;
    let out_last = (lead + x.rank() - 1 - own) as u32;
    let placement = match (x.placement, w.placement) {
        (Replicated, Replicated) => Replicated,
        // Zero rows stay zero, so routed rows stay routed.
        (Replicated | Routed, Routed) | (Routed, Replicated) => Routed,
        (Replicated, Split { axis, groups }) if axis == n => Split {
            axis: out_last,
            groups,
        },
        (Split { axis, groups }, Replicated) if (n..last).contains(&axis) => Split { axis, groups },
        (Partial, Replicated) => Partial,
        // A whole weight serves any share of the rows.
        (Owned { axis }, Replicated) if axis < last && ((axis as usize) >= own || axis == 0) => {
            let out_axis = if (axis as usize) < own {
                axis
            } else {
                (lead + axis as usize - own) as u32
            };
            Owned { axis: out_axis }
        }
        (
            Split { axis, groups: gx },
            Split {
                axis: k,
                groups: gw,
            },
        ) if axis == last && k == n + 1 && gx == gw => Partial,
        // Both split or owned along one shared batch axis.
        (
            Split { axis, groups: gx },
            Split {
                axis: k,
                groups: gw,
            },
        ) if axis == k && (axis as usize) < own && gx == gw => Split { axis, groups: gx },
        (Owned { axis }, Owned { axis: k }) if axis == k && (axis as usize) < own => Owned { axis },
        // Subgroup-split weights keep the group split on output.
        (
            Replicated,
            Group {
                axis,
                tp,
                outer,
                groups,
            },
        ) if axis == n && outer != Outer::Split => Group {
            axis: out_last,
            tp,
            outer,
            groups,
        },
        (
            Group {
                axis,
                tp,
                outer: o1,
                groups: g1,
            },
            Group {
                axis: k,
                tp: t2,
                outer: o2,
                groups: g2,
            },
        ) if axis == last
            && k == n + 1
            && tp == t2
            && g1 == g2
            && o1 != Outer::Split
            && o2 != Outer::Split =>
        {
            Partial
        }
        (xp, wp) => {
            return Err(
                ErrorKind::Placement.err(format!("matmul cannot combine x {xp:?} with w {wp:?}"))
            );
        }
    };
    let mut shape = w.shape.0[..lead].to_vec();
    shape.extend_from_slice(&x.shape.0[own..x.rank() - 1]);
    shape.push(w.shape.0[lead].clone());
    Ok(TensorType {
        shape: Shape(shape),
        dtype: x.dtype,
        placement,
    })
}

/// Known `heads` must divide by `base`. Returns the base.
pub(crate) fn groups(
    dims: &[Dim],
    heads: &DimExpr,
    base: &DimExpr,
    of: &str,
    over: &str,
) -> Result<Option<u64>, TypeError> {
    let base = poly(dims, base)?.as_const();
    if let (Some(h), Some(b)) = (poly(dims, heads)?.as_const(), base) {
        need(b != 0 && h % b == 0, ErrorKind::Shape, || {
            format!("{h} {of} heads do not group over {b} {over} heads")
        })?;
    }
    Ok(base)
}

/// Rows `[Seqs, Context, C]` through taps `[C, K]`.
fn conv(dims: &[Dim], x: &TensorType, w: &TensorType) -> Result<TensorType, TypeError> {
    let fits = x.rank() == 3 && taps_fit(dims, x, w)?;
    need(fits, ErrorKind::Shape, || {
        format!(
            "conv takes x [Seqs, Context, C] and w [C, K] or [Seqs, Context, C, K], got {} and {}",
            x.shape, w.shape
        )
    })?;
    conv_types(x, w)?;
    Ok(x.clone())
}

/// Ragged `[Rows, C]` through taps `[C, K]` with kept state.
fn conv_rows(
    dims: &[Dim],
    kept: &TensorType,
    dilation: u32,
    a: &[&TensorType],
) -> Result<TensorType, TypeError> {
    let (x, w, slots, positions) = (a[0], a[1], a[2], a[3]);
    let taps = match w.shape.0.last() {
        Some(k) => poly(dims, k)?.as_const(),
        None => None,
    };
    let hist = kept
        .shape
        .0
        .get(1)
        .and_then(|e| poly(dims, e).ok()?.as_const());
    let want = taps
        .and_then(|k| k.checked_sub(1))
        .map(|k| k * u64::from(dilation));
    let fits = x.rank() == 2
        && kept.rank() == 3
        && taps_fit(dims, x, w)?
        && same(dims, &x.shape.0[1], &kept.shape.0[2])?
        && want.is_some_and(|n| n > 0 && hist == Some(n));
    need(fits, ErrorKind::Shape, || {
        format!(
            "ragged conv takes x [Rows, C], w [C, K] or [Rows, C, K] and state [Seqs, (K-1)*d, C], got {}, {}, {}",
            x.shape, w.shape, kept.shape
        )
    })?;
    conv_types(x, w)?;
    let want_kept = match x.placement {
        Placement::Split { axis: 1, groups } => Placement::Split { axis: 2, groups },
        other => other,
    };
    side("conv state", kept, DType::F32, want_kept)?;
    row_ids(dims, &x.shape, slots, positions)?;
    Ok(x.clone())
}

/// Whether `w` is `[C, K]` or per-row taps.
fn taps_fit(dims: &[Dim], x: &TensorType, w: &TensorType) -> Result<bool, TypeError> {
    let Some(c) = x.shape.0.last() else {
        return Ok(false);
    };
    match w.rank() == 2 {
        true => same(dims, c, &w.shape.0[0]),
        false => {
            Ok(w.rank() == x.rank() + 1 && same_shape(dims, &front(&w.shape, x.rank()), &x.shape)?)
        }
    }
}

fn conv_types(x: &TensorType, w: &TensorType) -> Result<(), TypeError> {
    need(
        x.dtype.is_float() && x.dtype == w.dtype,
        ErrorKind::DType,
        || {
            format!(
                "conv needs matching floats, got {:?} and {:?}",
                x.dtype, w.dtype
            )
        },
    )?;
    let last = x.rank() as u32 - 1;
    let w_axis = if w.rank() == 2 { 0 } else { last };
    let ok = (x.placement == Placement::Replicated && w.placement == Placement::Replicated)
        || matches!(
            (x.placement, w.placement),
            (
                Placement::Split {
                    axis: xa,
                    groups: xg
                },
                Placement::Split {
                    axis: wa,
                    groups: wg
                }
            ) if xa == last && wa == w_axis && xg == wg
        );
    need(ok, ErrorKind::Placement, || {
        format!(
            "conv takes whole or channel-split tensors, got {:?} and {:?}",
            x.placement, w.placement
        )
    })
}

/// Value heads group over the query and key heads.
fn delta(dims: &[Dim], a: &[&TensorType]) -> Result<TensorType, TypeError> {
    let (q, k, v) = (a[0], a[1], a[2]);
    let fits = [q, k, v].iter().all(|t| t.rank() == 4)
        && same_shape(dims, &q.shape, &k.shape)?
        && same_shape(dims, &front(&q.shape, 2), &front(&v.shape, 2))?;
    need(fits, ErrorKind::Shape, || {
        format!(
            "the delta rule takes [Seqs, Context, Heads, HeadDim] rows, got {}, {} and {}",
            q.shape, k.shape, v.shape
        )
    })?;
    heads_fit(dims, [v, q, k], 2, 2, false)?;
    delta_gates(dims, q, v, &a[3..5], 3)?;
    Ok(v.clone())
}

/// Ragged delta rule with kept per-slot state.
fn delta_rows(dims: &[Dim], kept: &TensorType, a: &[&TensorType]) -> Result<TensorType, TypeError> {
    let (q, k, v) = (a[0], a[1], a[2]);
    let fits = [q, k, v].iter().all(|t| t.rank() == 3)
        && kept.rank() == 4
        && same_shape(dims, &q.shape, &k.shape)?
        && same(dims, &q.shape.0[0], &v.shape.0[0])?
        && same(dims, &kept.shape.0[1], &v.shape.0[1])?
        && same(dims, &kept.shape.0[2], &q.shape.0[2])?
        && same(dims, &kept.shape.0[3], &v.shape.0[2])?;
    need(fits, ErrorKind::Shape, || {
        format!(
            "ragged delta takes [Rows, Heads, Dim] and state [Seqs, Heads, Dk, Dv], got {}, {}, {}, {}",
            q.shape, k.shape, v.shape, kept.shape
        )
    })?;
    groups(dims, &v.shape.0[1], &q.shape.0[1], "value", "key")?;
    need(
        q.dtype.is_float() && q.dtype == k.dtype && k.dtype == v.dtype && kept.dtype == DType::F32,
        ErrorKind::DType,
        || "ragged delta needs matching floats and f32 state".into(),
    )?;
    let p = [v.placement, q.placement, k.placement, kept.placement];
    let split = matches!(
        v.placement,
        Placement::Split { axis: 1, groups } if p == [Placement::Split { axis: 1, groups }; 4]
    );
    need(
        p == [Placement::Replicated; 4] || split,
        ErrorKind::Placement,
        || format!("ragged delta needs whole or head-split tensors, got {p:?}"),
    )?;
    delta_gates(dims, q, v, &a[3..5], 2)?;
    row_ids(dims, &v.shape, a[5], a[6])?;
    Ok(v.clone())
}

/// Block-compressed sparse attention indexer.
fn qsa(dims: &[Dim], op: &Qsa, a: &[&TensorType]) -> Result<TensorType, TypeError> {
    need(op.compress >= 1, ErrorKind::Value, || {
        format!("qsa compress is {}", op.compress)
    })?;
    need(
        op.budget >= op.compress && op.budget.is_multiple_of(op.compress),
        ErrorKind::Value,
        || format!("qsa budget {} must divide by {}", op.budget, op.compress),
    )?;
    need(op.rotary.is_multiple_of(2), ErrorKind::Value, || {
        format!("qsa rotary {} must be even", op.rotary)
    })?;
    need(
        op.theta.is_finite() && op.theta > 0.0,
        ErrorKind::Value,
        || format!("qsa rope base is {}", op.theta),
    )?;
    need(
        op.eps.is_finite() && op.eps >= 0.0,
        ErrorKind::Value,
        || format!("qsa norm epsilon is {}", op.eps),
    )?;
    let (qi, kr, kn) = (a[0], a[1], a[2]);
    let lead = if op.ragged {
        let fits = qi.rank() == 3
            && kr.rank() == 3
            && kn.rank() == 1
            && same(dims, &qi.shape.0[2], &kr.shape.0[2])?
            && same(dims, &qi.shape.0[2], &kn.shape.0[0])?;
        need(fits, ErrorKind::Shape, || {
            format!(
                "ragged qsa takes q [Rows, H, D], k [Seqs, Context, D], norm [D], got {}, {}, {}",
                qi.shape, kr.shape, kn.shape
            )
        })?;
        row_ids(dims, &qi.shape, a[3], a[4])?;
        1
    } else {
        let fits = qi.rank() == 4
            && kr.rank() == 3
            && kn.rank() == 1
            && same_shape(dims, &front(&qi.shape, 2), &front(&kr.shape, 2))?
            && same(dims, &qi.shape.0[3], &kr.shape.0[2])?
            && same(dims, &qi.shape.0[3], &kn.shape.0[0])?;
        need(fits, ErrorKind::Shape, || {
            format!(
                "qsa takes q [Seqs, Context, H, D], k [Seqs, Context, D], norm [D], got {}, {}, {}",
                qi.shape, kr.shape, kn.shape
            )
        })?;
        2
    };
    if let Some(dim) = poly(dims, &kn.shape.0[0])?.as_const() {
        need(u64::from(op.rotary) <= dim, ErrorKind::Value, || {
            format!("qsa rotary {} exceeds head dim {dim}", op.rotary)
        })?;
    }
    need(
        qi.dtype.is_float() && qi.dtype == kr.dtype && kr.dtype == kn.dtype,
        ErrorKind::DType,
        || "qsa needs matching floats".into(),
    )?;
    let whole = [qi, kr, kn]
        .iter()
        .all(|t| t.placement == Placement::Replicated);
    need(whole, ErrorKind::Placement, || {
        format!(
            "qsa takes whole tensors, got {:?}, {:?}, {:?}",
            qi.placement, kr.placement, kn.placement
        )
    })?;
    let mut shape = qi.shape.0[..lead].to_vec();
    shape.push(DimExpr::Const(op.picks()));
    Ok(TensorType {
        shape: Shape(shape),
        dtype: DType::U32,
        placement: Placement::Replicated,
    })
}

fn delta_gates(
    dims: &[Dim],
    q: &TensorType,
    v: &TensorType,
    gates: &[&TensorType],
    lead: usize,
) -> Result<(), TypeError> {
    let base = front(&v.shape, lead);
    let (decay, rate) = (gates[0], gates[1]);
    let mut vec_decay = base.0.clone();
    vec_decay.push(q.shape.0[lead].clone());
    let decay_fits = same_shape(dims, &decay.shape, &base)?
        || same_shape(dims, &decay.shape, &Shape(vec_decay))?;
    need(decay_fits, ErrorKind::Shape, || {
        format!(
            "decay {} does not match values {} or key dim {}",
            decay.shape, v.shape, q.shape.0[lead]
        )
    })?;
    side("gates", decay, v.dtype, v.placement)?;
    let rate_fits = same_shape(dims, &rate.shape, &base)?;
    need(rate_fits, ErrorKind::Shape, || {
        format!("gates {} do not match values {}", rate.shape, v.shape)
    })?;
    side("gates", rate, v.dtype, v.placement)?;
    Ok(())
}

/// One integer key list per query, over `lead` axes.
pub(crate) fn key_lists(
    dims: &[Dim],
    ids: &TensorType,
    q: &TensorType,
    lead: usize,
) -> Result<(), TypeError> {
    let fits = ids.rank() == lead + 1
        && same_shape(dims, &front(&ids.shape, lead), &front(&q.shape, lead))?;
    need(fits, ErrorKind::Shape, || {
        format!("key lists {} do not match queries {}", ids.shape, q.shape)
    })?;
    need(ids.dtype.is_int(), ErrorKind::DType, || {
        format!("key lists must be integers, got {:?}", ids.dtype)
    })?;
    let placed = match q.placement {
        Placement::Owned { axis: 0 } => {
            matches!(
                ids.placement,
                Placement::Replicated | Placement::Owned { axis: 0 }
            )
        }
        _ => ids.placement == Placement::Replicated,
    };
    need(placed, ErrorKind::Placement, || {
        format!(
            "key lists {:?} do not match queries {:?}",
            ids.placement, q.placement
        )
    })
}

/// Queries' type with the values' width.
pub(crate) fn valued(q: &TensorType, v: &TensorType) -> TensorType {
    let mut out = q.clone();
    let width = v.shape.0.last().expect("rank checked").clone();
    *out.shape.0.last_mut().expect("rank checked") = width;
    out
}

/// `slots` and `positions`: one integer each per row of `rows`.
pub(crate) fn row_ids(
    dims: &[Dim],
    rows: &Shape,
    slots: &TensorType,
    positions: &TensorType,
) -> Result<(), TypeError> {
    for (what, t) in [("slots", slots), ("positions", positions)] {
        let fits = t.rank() == 1 && same(dims, &t.shape.0[0], &rows.0[0])?;
        need(fits, ErrorKind::Shape, || {
            format!("{what} {} do not match rows {rows}", t.shape)
        })?;
        need(t.dtype.is_int(), ErrorKind::DType, || {
            format!("{what} must be integers, got {:?}", t.dtype)
        })?;
    }
    Ok(())
}
/// Rows go to kept `[Seqs, Context, ..]` by slot and position.
fn append(dims: &[Dim], kept: &TensorType, a: &[&TensorType]) -> Result<TensorType, TypeError> {
    let (rows, slots, positions) = (a[0], a[1], a[2]);
    let rest = |t: &TensorType, skip| Shape(t.shape.0.iter().skip(skip).cloned().collect());
    let fits = kept.rank() >= 2
        && rows.rank() + 1 == kept.rank()
        && same_shape(dims, &rest(kept, 2), &rest(rows, 1))?;
    need(fits, ErrorKind::Shape, || {
        format!("rows {} cannot join kept {}", rows.shape, kept.shape)
    })?;
    row_ids(dims, &rows.shape, slots, positions)?;
    need(rows.dtype == kept.dtype, ErrorKind::DType, || {
        format!("rows are {:?}, kept rows {:?}", rows.dtype, kept.dtype)
    })?;
    // Kept rows have one more leading axis than new rows.
    need(
        kept.placement == shift(rows.placement, 1)
            && !matches!(
                rows.placement,
                Placement::Partial | Placement::Routed | Placement::Owned { .. }
            ),
        ErrorKind::Placement,
        || {
            let (r, k) = (rows.placement, kept.placement);
            format!("{r:?} rows cannot join {k:?} kept rows")
        },
    )?;
    Ok(kept.clone())
}

/// Validates a compressed group indexer in forward or ragged mode.
fn group_index(g: &Graph, gi: GroupIndex, a: &[&TensorType]) -> Result<TensorType, TypeError> {
    finite(gi.theta, "group index rope theta")?;
    finite(gi.eps, "group index norm eps")?;
    let valid = gi.ratio > 0
        && gi.group_topk > 0
        && gi.candidate_topk > 0
        && gi.rope.is_multiple_of(2)
        && gi.raw_state.is_some() == gi.group_cache.is_some();
    need(valid, ErrorKind::Shape, || {
        "group index requires positive ratio, topk, even rope, and paired kept caches".into()
    })?;
    let (q, hw, kv, kg, ape, kn) = (a[0], a[1], a[2], a[3], a[4], a[5]);
    let ragged = gi.raw_state.is_some();
    let lead = if ragged { 1 } else { 2 };
    let fits = q.rank() == lead + 2
        && hw.rank() == lead + 1
        && kv.rank() == lead + 1
        && kg.rank() == lead + 1
        && ape.rank() == 2
        && kn.rank() == 1
        && same_shape(&g.dims, &front(&q.shape, lead), &front(&hw.shape, lead))?
        && same_shape(&g.dims, &front(&q.shape, lead), &front(&kv.shape, lead))?
        && same_shape(&g.dims, &front(&q.shape, lead), &front(&kg.shape, lead))?
        && same(&g.dims, &q.shape.0[lead], &hw.shape.0[lead])?
        && same(&g.dims, &q.shape.0[lead + 1], &kv.shape.0[lead])?
        && same(&g.dims, &q.shape.0[lead + 1], &kg.shape.0[lead])?
        && same(&g.dims, &ape.shape.0[0], &DimExpr::Const(gi.ratio as u64))?
        && same(&g.dims, &ape.shape.0[1], &kv.shape.0[lead])?
        && same(&g.dims, &kn.shape.0[0], &kv.shape.0[lead])?;
    need(fits, ErrorKind::Shape, || {
        format!(
            "group index shapes mismatch: q={}, hw={}, kv={}, kg={}, ape={}, kn={}",
            q.shape, hw.shape, kv.shape, kg.shape, ape.shape, kn.shape
        )
    })?;
    let floats = [q, hw, kv, kg, ape, kn]
        .iter()
        .all(|t| t.dtype.is_float() && t.placement == Placement::Replicated);
    need(floats, ErrorKind::DType, || {
        "group index requires replicated float inputs".into()
    })?;
    if ragged {
        let raw_i = gi.raw_state.expect("checked") as usize;
        let grp_i = gi.group_cache.expect("checked") as usize;
        let miss = || TypeError {
            kind: ErrorKind::Reference,
            message: "group index kept cache index out of range".into(),
        };
        let raw = g.kept.get(raw_i).ok_or_else(miss)?;
        let grp = g.kept.get(grp_i).ok_or_else(miss)?;
        let cache_ok = raw.rank() == 3
            && grp.rank() == 3
            && raw.dtype == DType::F32
            && grp.dtype == DType::F32
            && raw.placement == Placement::Replicated
            && grp.placement == Placement::Replicated
            && same(&g.dims, &raw.shape.0[0], &grp.shape.0[0])?
            && same(&g.dims, &raw.shape.0[1], &DimExpr::Const(gi.ratio as u64))?;
        need(cache_ok, ErrorKind::Shape, || {
            format!(
                "group index caches require [Seqs, R, 2*D] and [Seqs, Context, D/R], got {} and {}",
                raw.shape, grp.shape
            )
        })?;
        row_ids(&g.dims, &kv.shape, a[6], a[7])?;
    } else {
        let pos = a[6];
        let ok = pos.dtype == DType::U32
            && pos.placement == Placement::Replicated
            && same_shape(&g.dims, &pos.shape, &front(&q.shape, lead))?;
        need(ok, ErrorKind::Shape, || {
            format!("group index positions {} must match query lead", pos.shape)
        })?;
    }
    let mut out = front(&q.shape, lead).0;
    out.push(DimExpr::Const(gi.candidate_topk as u64));
    Ok(TensorType {
        shape: Shape(out),
        dtype: DType::U32,
        placement: Placement::Replicated,
    })
}

fn hca(g: &Graph, h: Hca, a: &[&TensorType]) -> Result<TensorType, TypeError> {
    finite(h.scale, "hca scale")?;
    finite(h.eps, "hca norm eps")?;
    let valid = h.ratio > 0 && h.window > 0 && h.rope.is_multiple_of(2);
    need(valid, ErrorKind::Shape, || {
        "hca requires positive ratio, window, and even rope".into()
    })?;
    let (q, swa, c_kv, c_sc, ape, norm, cos, sin, sinks) =
        (a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8]);
    let ragged = h.state.is_some();
    let lead = if ragged { 1 } else { 2 };
    let head_ax = lead;
    let dim_ax = lead + 1;
    let rope_half = DimExpr::Const((h.rope / 2) as u64);
    let fits = q.rank() == lead + 2
        && swa.rank() == 4
        && c_kv.rank() == lead + 1
        && c_sc.rank() == lead + 1
        && ape.rank() == 2
        && norm.rank() == 1
        && cos.rank() == 2
        && sin.rank() == 2
        && sinks.rank() == 1
        && same_shape(&g.dims, &front(&q.shape, lead), &front(&c_kv.shape, lead))?
        && same_shape(&g.dims, &front(&q.shape, lead), &front(&c_sc.shape, lead))?
        && same(&g.dims, &swa.shape.0[2], &DimExpr::Const(1))?
        && same(&g.dims, &swa.shape.0[3], &q.shape.0[dim_ax])?
        && same(&g.dims, &c_kv.shape.0[lead], &q.shape.0[dim_ax])?
        && same(&g.dims, &c_sc.shape.0[lead], &q.shape.0[dim_ax])?
        && same(&g.dims, &ape.shape.0[0], &DimExpr::Const(h.ratio as u64))?
        && same(&g.dims, &ape.shape.0[1], &q.shape.0[dim_ax])?
        && same(&g.dims, &norm.shape.0[0], &q.shape.0[dim_ax])?
        && same_shape(&g.dims, &cos.shape, &sin.shape)?
        && same(&g.dims, &cos.shape.0[1], &rope_half)?
        && same(&g.dims, &sinks.shape.0[0], &q.shape.0[head_ax])?;
    need(fits, ErrorKind::Shape, || {
        format!(
            "hca shapes mismatch: q={}, swa={}, c_kv={}, c_sc={}, ape={}, norm={}, sinks={}",
            q.shape, swa.shape, c_kv.shape, c_sc.shape, ape.shape, norm.shape, sinks.shape
        )
    })?;
    let head_dim = poly(&g.dims, &q.shape.0[dim_ax])?.as_const();
    need(
        head_dim.is_some_and(|d| u64::from(h.rope) <= d),
        ErrorKind::Shape,
        || format!("hca rope {} exceeds head_dim {}", h.rope, q.shape.0[dim_ax]),
    )?;
    if !ragged {
        need(
            same_shape(&g.dims, &front(&q.shape, 2), &front(&swa.shape, 2))?,
            ErrorKind::Shape,
            || format!("hca swa lead {} != q lead {}", swa.shape, q.shape),
        )?;
    }
    let floats = [q, swa, c_kv, c_sc, ape, norm, cos, sin, sinks]
        .iter()
        .all(|t| t.dtype.is_float());
    need(floats, ErrorKind::DType, || {
        "hca requires float inputs".into()
    })?;
    let expected_sinks = match q.placement {
        Placement::Replicated => Placement::Replicated,
        Placement::Split { axis, groups } if axis == head_ax as u32 => {
            Placement::Split { axis: 0, groups }
        }
        other => {
            return Err(TypeError {
                kind: ErrorKind::Placement,
                message: format!("hca q placement {other:?} unsupported"),
            });
        }
    };
    let repl_ok = [swa, c_kv, c_sc, ape, norm, cos, sin]
        .iter()
        .all(|t| t.placement == Placement::Replicated);
    need(
        repl_ok && sinks.placement == expected_sinks,
        ErrorKind::Placement,
        || {
            format!(
                "hca placement mismatch: q={:?}, sinks={:?}",
                q.placement, sinks.placement
            )
        },
    )?;
    let max_blocks = if let Some(idx) = h.state {
        let st = g.kept.get(idx as usize).ok_or_else(|| TypeError {
            kind: ErrorKind::Reference,
            message: "hca kept state index out of range".into(),
        })?;
        let min_rows = 2 * u64::from(h.ratio);
        need(st.rank() == 3, ErrorKind::Shape, || {
            format!(
                "hca kept state requires [Seqs, >={min_rows}, HeadDim], got {}",
                st.shape
            )
        })?;
        let st_rows = poly(&g.dims, &st.shape.0[1])?.as_const();
        let state_ok = st.dtype == DType::F32
            && st.placement == Placement::Replicated
            && same(&g.dims, &st.shape.0[0], &swa.shape.0[0])?
            && st_rows.is_some_and(|r| r >= min_rows)
            && same(&g.dims, &st.shape.0[2], &q.shape.0[dim_ax])?;
        need(state_ok, ErrorKind::Shape, || {
            format!(
                "hca kept state requires [Seqs, >={min_rows}, HeadDim], got {}",
                st.shape
            )
        })?;
        row_ids(&g.dims, &c_kv.shape, a[9], a[10])?;
        st_rows.expect("checked") - min_rows
    } else {
        let max_ctx = q.shape.0[1]
            .value(&g.dims, &|n| {
                g.dims.iter().find(|d| d.name == n).map(|d| d.size.max())
            })
            .unwrap_or(0);
        max_ctx / u64::from(h.ratio)
    };
    if h.rope > 0 && max_blocks > 0 {
        let need_pos = (max_blocks - 1) * u64::from(h.ratio) + 1;
        let cos_ok = poly(&g.dims, &cos.shape.0[0])?
            .as_const()
            .is_some_and(|n| n >= need_pos)
            || (!ragged && same(&g.dims, &cos.shape.0[0], &q.shape.0[1])?);
        need(cos_ok, ErrorKind::Shape, || {
            format!(
                "hca rope table {} needs at least {need_pos} rows",
                cos.shape.0[0]
            )
        })?;
    }
    Ok(q.clone())
}
