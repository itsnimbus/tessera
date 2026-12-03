//! Coalesces two independent MoE `AllReduce` sums into one.

use super::open;
use crate::dims::{DimExpr, Shape};
use crate::node::{Composite, Graph, Node, NodeId, Op, Row, View};
use crate::stages::Stage;
use crate::types::{Placement, TensorType};

fn product_expr(dims: &[DimExpr]) -> DimExpr {
    dims.iter()
        .cloned()
        .reduce(|a, b| a * b)
        .unwrap_or(DimExpr::Const(1))
}

fn is_live(g: &Graph, id: NodeId) -> bool {
    g.nodes.iter().any(|n| n.args.contains(&id))
        || g.entries
            .iter()
            .flat_map(|e| &e.outputs)
            .any(|o| o.node == id)
        || g.regions.iter().flat_map(|r| &r.outputs).any(|&o| o == id)
}

fn is_sum(node: &Node) -> bool {
    node.op == Op::Row(Row(vec![Stage::AllReduce]))
}

fn blocks_hoist(node: &Node) -> bool {
    match &node.op {
        Op::Append(_) => true,
        Op::Row(r) => r.0.iter().any(|s| {
            matches!(
                s,
                Stage::AllReduce | Stage::AllGather | Stage::ReduceScatter | Stage::GatherRows
            )
        }),
        _ => false,
    }
}

fn redirect(g: &mut Graph, from: NodeId, to: NodeId) {
    let sub = |n: &mut NodeId| {
        if *n == from {
            *n = to;
        }
    };
    for n in &mut g.nodes {
        n.args.iter_mut().for_each(sub);
    }
    for e in &mut g.entries {
        e.outputs.iter_mut().for_each(|o| sub(&mut o.node));
    }
    for r in &mut g.regions {
        r.inputs.iter_mut().chain(&mut r.outputs).for_each(sub);
    }
}

fn remove_dead(g: &mut Graph, dead: NodeId) {
    debug_assert!(!is_live(g, dead));
    g.nodes.remove(dead.0 as usize);
    let shift = |n: &mut NodeId| {
        if *n > dead {
            n.0 -= 1;
        }
    };
    for n in &mut g.nodes {
        n.args.iter_mut().for_each(shift);
    }
    for e in &mut g.entries {
        e.outputs.iter_mut().for_each(|o| shift(&mut o.node));
    }
    for r in &mut g.regions {
        shift(&mut r.start);
        shift(&mut r.end);
        r.inputs.iter_mut().chain(&mut r.outputs).for_each(shift);
    }
}

/// Hoists `pb`'s backward cone in `[ar_a..=pb]` ahead of `ar_a`.
fn hoist_cone(
    g: &mut Graph,
    pa: NodeId,
    pb: NodeId,
    ar_a: NodeId,
    ar_b: NodeId,
) -> Option<[NodeId; 4]> {
    if pb < ar_a {
        return Some([pa, pb, ar_a, ar_b]);
    }
    let lo = ar_a.0 as usize;
    let hi = pb.0 as usize;
    let span = hi - lo + 1;
    let mut in_cone = vec![false; span];
    let mut stack = vec![pb];
    while let Some(cur) = stack.pop() {
        if cur < ar_a || cur > pb {
            continue;
        }
        let idx = cur.0 as usize - lo;
        if in_cone[idx] {
            continue;
        }
        if cur == ar_a || blocks_hoist(g.node(cur)) {
            return None;
        }
        in_cone[idx] = true;
        for &arg in &g.node(cur).args {
            if arg >= ar_a && arg <= pb {
                stack.push(arg);
            }
        }
    }
    let mut order = Vec::with_capacity(span);
    for (i, &yes) in in_cone.iter().enumerate() {
        if yes {
            order.push(lo + i);
        }
    }
    for (i, &yes) in in_cone.iter().enumerate() {
        if !yes {
            order.push(lo + i);
        }
    }
    let mut remap = vec![0usize; span];
    for (new_off, &old_idx) in order.iter().enumerate() {
        remap[old_idx - lo] = lo + new_off;
    }
    let map_id = |id: NodeId| -> NodeId {
        let u = id.0 as usize;
        if u >= lo && u <= hi {
            NodeId(remap[u - lo] as u32)
        } else {
            id
        }
    };
    let moved: Vec<Node> = order.iter().map(|&idx| g.nodes[idx].clone()).collect();
    for (off, node) in moved.into_iter().enumerate() {
        g.nodes[lo + off] = node;
    }
    for n in &mut g.nodes {
        for a in &mut n.args {
            *a = map_id(*a);
        }
    }
    for e in &mut g.entries {
        for o in &mut e.outputs {
            o.node = map_id(o.node);
        }
    }
    for r in &mut g.regions {
        for x in r.inputs.iter_mut().chain(&mut r.outputs) {
            *x = map_id(*x);
        }
    }
    Some([map_id(pa), map_id(pb), map_id(ar_a), map_id(ar_b)])
}

/// Coalesces two independent MoE `AllReduce` sums into one.
pub(super) fn coalesce_moe_sums(g: &Graph) -> Graph {
    let mut g = g.clone();
    for ri in 0..g.regions.len() {
        if g.regions[ri].kind != Composite::Moe {
            continue;
        }
        let (r_start, r_end) = (g.regions[ri].start, g.regions[ri].end);
        let sums: Vec<NodeId> = (r_start.0..r_end.0)
            .map(NodeId)
            .filter(|&id| is_sum(g.node(id)) && is_live(&g, id))
            .collect();
        if sums.len() != 2 {
            continue;
        }
        let [ar_a, ar_b] = [sums[0], sums[1]];
        let (pa, pb) = (g.node(ar_a).args[0], g.node(ar_b).args[0]);
        if pa == pb {
            continue;
        }
        let ta = g.node(pa).ty.clone();
        let tb = g.node(pb).ty.clone();
        if ta.placement != Placement::Partial
            || tb.placement != Placement::Partial
            || ta.dtype != tb.dtype
            || g.node(ar_a).numerics != g.node(ar_b).numerics
            || ta.rank() < 1
            || tb.rank() < 1
        {
            continue;
        }
        let lead = ta.rank().min(tb.rank()) - 1;
        if ta.shape.0[..lead] != tb.shape.0[..lead] {
            continue;
        }
        if pb >= ar_a
            && g.regions.iter().any(|reg| {
                (ar_a < reg.start && reg.start <= pb) || (ar_a < reg.end && reg.end <= pb)
            })
        {
            continue;
        }
        let Some([pa, pb, mut ar_a, mut ar_b]) = hoist_cone(&mut g, pa, pb, ar_a, ar_b) else {
            continue;
        };
        let ar_numerics = g.node(ar_a).numerics;
        let wa = product_expr(&ta.shape.0[lead..]);
        let wb = product_expr(&tb.shape.0[lead..]);
        let mut cursor = ar_a;
        let mut emit = |g: &mut Graph, op: Op, args: Vec<NodeId>, ty: TensorType, numerics| {
            let id = cursor;
            open(
                g,
                id,
                Node {
                    op,
                    args,
                    ty,
                    numerics,
                },
            );
            cursor.0 += 1;
            ar_a.0 += 1;
            ar_b.0 += 1;
            id
        };

        let pa_flat = if ta.rank() > lead + 1 {
            let mut ty = ta.clone();
            let mut s = ta.shape.0[..lead].to_vec();
            s.push(wa.clone());
            ty.shape = Shape(s);
            let op = Op::View(View::Reshape(ty.shape.clone()));
            emit(&mut g, op, vec![pa], ty, None)
        } else {
            pa
        };
        let pb_flat = if tb.rank() > lead + 1 {
            let mut ty = tb.clone();
            let mut s = tb.shape.0[..lead].to_vec();
            s.push(wb.clone());
            ty.shape = Shape(s);
            let op = Op::View(View::Reshape(ty.shape.clone()));
            emit(&mut g, op, vec![pb], ty, None)
        } else {
            pb
        };

        let mut cat_ty = ta.clone();
        let mut cat_s = ta.shape.0[..lead].to_vec();
        cat_s.push(wa.clone() + wb.clone());
        cat_ty.shape = Shape(cat_s);
        let joined = emit(
            &mut g,
            Op::View(View::Concat),
            vec![pa_flat, pb_flat],
            cat_ty.clone(),
            None,
        );

        let mut sum_ty = cat_ty;
        sum_ty.placement = Placement::Replicated;
        let summed = emit(
            &mut g,
            Op::Row(Row(vec![Stage::AllReduce])),
            vec![joined],
            sum_ty,
            ar_numerics,
        );

        let mut slice_a_ty = ta.clone();
        slice_a_ty.placement = Placement::Replicated;
        let mut sa_s = ta.shape.0[..lead].to_vec();
        sa_s.push(wa.clone());
        slice_a_ty.shape = Shape(sa_s);
        let a_slice = emit(
            &mut g,
            Op::View(View::Slice {
                axis: lead as u32,
                start: DimExpr::Const(0),
                len: wa.clone(),
            }),
            vec![summed],
            slice_a_ty,
            None,
        );
        let a_out = if ta.rank() > lead + 1 {
            let mut ty = ta.clone();
            ty.placement = Placement::Replicated;
            let op = Op::View(View::Reshape(ta.shape.clone()));
            emit(&mut g, op, vec![a_slice], ty, None)
        } else {
            a_slice
        };

        let mut slice_b_ty = tb.clone();
        slice_b_ty.placement = Placement::Replicated;
        let mut sb_s = tb.shape.0[..lead].to_vec();
        sb_s.push(wb.clone());
        slice_b_ty.shape = Shape(sb_s);
        let b_slice = emit(
            &mut g,
            Op::View(View::Slice {
                axis: lead as u32,
                start: wa,
                len: wb,
            }),
            vec![summed],
            slice_b_ty,
            None,
        );
        let b_out = if tb.rank() > lead + 1 {
            let mut ty = tb.clone();
            ty.placement = Placement::Replicated;
            let op = Op::View(View::Reshape(tb.shape.clone()));
            emit(&mut g, op, vec![b_slice], ty, None)
        } else {
            b_slice
        };

        redirect(&mut g, ar_a, a_out);
        redirect(&mut g, ar_b, b_out);
        remove_dead(&mut g, ar_b);
        remove_dead(&mut g, ar_a);
        for r in 0..g.regions.len() {
            let (s, e) = (g.regions[r].start, g.regions[r].end);
            g.regions[r].inputs = g.reads(s, e);
        }
    }
    g
}
