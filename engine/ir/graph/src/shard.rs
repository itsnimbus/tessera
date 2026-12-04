//! Tensor parallel splits matmuls. Expert parallel splits sets.

mod coalesce;
#[cfg(test)]
mod coalesce_test;
mod ragged;

use coalesce::coalesce_moe_sums as coalesce_pass;

use crate::infer::{infer, keeps_zero, poly};
use crate::node::{Graph, Node, NodeId, Op, Row, Select, View};
use crate::numerics::Numerics;
use crate::parts::Parts;
use crate::stages::Stage;
use crate::types::{Outer, Placement};
use crate::verify::{VerifyError, verify};
use ragged::{claimed_weights, meets_min, try_ragged};

/// A split graph, and the splits it left out.
#[derive(Clone, Debug)]
pub struct Sharded {
    pub graph: Graph,
    pub whole: Vec<Whole>,
}

/// A weight a split would claim, kept whole, and why.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Whole {
    pub weight: u32,
    pub why: String,
}

/// Splits residual-bound matmuls and gathered sets that `parts` divides.
pub fn shard(g: &Graph, parts: &Parts) -> Result<Sharded, VerifyError> {
    shard_aligned(g, parts, &|_, _, _, _| true)
}

/// Whether weight `w` shares `(w, shape, axis, count)` as bytes.
pub type Shares<'a> = dyn Fn(u32, &[usize], usize, usize) -> bool + 'a;

/// As `shard`. A split weight's form `shares` each part.
pub fn shard_aligned(g: &Graph, parts: &Parts, shares: &Shares) -> Result<Sharded, VerifyError> {
    shard_mode(g, parts, shares, false)
}

/// How routed experts split across ranks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MoeShard {
    /// Split experts across all ranks.
    #[default]
    Ep,
    /// Split inner width across all ranks.
    Tp,
    /// Split inner width by `tp`, experts by `ranks / tp`.
    Grid(u32),
}

impl From<bool> for MoeShard {
    fn from(moe_tp: bool) -> Self {
        if moe_tp { Self::Tp } else { Self::Ep }
    }
}

/// As `shard_aligned`, choosing how routed experts split.
pub fn shard_mode(
    g: &Graph,
    parts: &Parts,
    shares: &Shares,
    moe: impl Into<MoeShard>,
) -> Result<Sharded, VerifyError> {
    let moe = moe.into();
    let fit = &Fit { parts, shares };
    let mut out = g.clone();
    let mut whole = Vec::new();
    let mut at = 0;
    while at < out.nodes.len() {
        let id = NodeId(at as u32);
        at += 1;
        if !returns(&out, id) {
            continue;
        }
        let Some(tried) = split(&out, id) else {
            continue;
        };
        let tried = settle(tried, &out);
        // The sum is the new node behind this one.
        if adopt(&mut out, tried, fit, 0, Some(&mut whole)) {
            at += 1;
        }
    }
    let moe_grid = match moe {
        MoeShard::Ep => None,
        MoeShard::Tp => Some(None),
        MoeShard::Grid(tp) if tp <= 1 => None,
        MoeShard::Grid(tp) if tp as usize == parts.ranks() => Some(None),
        MoeShard::Grid(tp) => Some(Some(tp)),
    };
    if let Some(grid) = moe_grid {
        let mut at = 0;
        while at < out.nodes.len() {
            let id = NodeId(at as u32);
            at += 1;
            let Some(tried) = split_moe(&out, id, fit.parts, grid) else {
                continue;
            };
            let tried = settle(tried, &out);
            if adopt(&mut out, tried, fit, 256, None) {
                at += 1;
            }
        }
    }
    let routed = route(&out);
    adopt(&mut out, routed, fit, 0, Some(&mut whole));
    gather(&mut out, fit, &mut whole);
    if let Ok(merged) = retype(&merge(&out)) {
        out = merged;
    }
    verify(&out)?;
    Ok(Sharded { graph: out, whole })
}

/// Coalesces paired MoE `AllReduce` sums on two ranks.
pub fn coalesce_moe_sums(g: &Graph, ranks: usize) -> Graph {
    retype(&coalesce_pass(g, ranks)).unwrap_or_else(|_| g.clone())
}

/// Drops each split a failed op reads, until it types.
fn settle(tried: Graph, was: &Graph) -> Graph {
    let first = tried.clone();
    let mut tried = tried;
    loop {
        let Err(at) = retype_at(&tried) else {
            return tried;
        };
        let mut reverted = false;
        for w in feeders(&tried, at) {
            let placement = &mut tried.weights[w as usize].ty.placement;
            let whole = was.weights[w as usize].ty.placement;
            reverted |= std::mem::replace(placement, whole) != whole;
        }
        // Nothing left to drop: the first try keeps its reason.
        if !reverted {
            return first;
        }
    }
}

/// The weights `at` reads, through any ops.
fn feeders(g: &Graph, at: usize) -> Vec<u32> {
    let mut found = Vec::new();
    let mut pending = vec![NodeId(at as u32)];
    let mut seen = vec![false; g.nodes.len()];
    while let Some(n) = pending.pop() {
        if std::mem::replace(&mut seen[n.0 as usize], true) {
            continue;
        }
        match g.node(n).op {
            Op::Weight(w) => found.push(w),
            _ => pending.extend(g.node(n).args.iter().copied()),
        }
    }
    found
}

/// Adopts `tried` into `out` when it types, with ragged fallback.
pub fn adopt_split(out: &mut Graph, tried: Graph, parts: &Parts, shares: &Shares) -> bool {
    let fit = Fit { parts, shares };
    adopt(out, tried, &fit, 0, None)
}

/// Takes `tried` if it types and fits `fit`.
fn adopt(
    out: &mut Graph,
    tried: Graph,
    fit: &Fit,
    min_part: usize,
    whole: Option<&mut Vec<Whole>>,
) -> bool {
    let claimed = claimed_weights(out, &tried);
    let why = match retype(&tried) {
        Ok(typed) => match misfit(&typed, fit) {
            None if meets_min(&typed, &claimed, fit.parts, min_part) => {
                *out = typed;
                return true;
            }
            err => {
                if let Some(ragged) = try_ragged(&typed, &tried, &claimed, fit, min_part) {
                    *out = ragged;
                    return true;
                }
                err.unwrap_or_else(|| format!("split below minimum width {min_part}"))
            }
        },
        Err(e) => e.to_string(),
    };
    let Some(whole) = whole else {
        return false;
    };
    for w in claimed {
        whole.push(Whole {
            weight: w as u32,
            why: why.clone(),
        });
    }
    false
}

/// The ranks' parts, and whether a weight's form shares them.
pub(crate) struct Fit<'a> {
    pub(crate) parts: &'a Parts,
    pub(crate) shares: &'a Shares<'a>,
}

/// Checks one split `axis` of node `n` against `parts`.
fn axis_misfit(
    g: &Graph,
    n: &Node,
    axis: u32,
    groups: u32,
    parts: &Parts,
    shares: &Shares,
) -> Option<String> {
    let shape = &n.ty.shape;
    let at = axis as usize;
    let whole = poly(&g.dims, &shape.0[at]).ok()?.as_const();
    let Some(counts) = whole.and_then(|s| parts.split_counts(s as usize, groups)) else {
        return Some(format!(
            "axis {axis} of {shape} does not divide by {:?}",
            parts.0
        ));
    };
    if at + 1 == shape.0.len()
        && let Op::Row(r) = &n.op
    {
        for s in &r.0 {
            if let Stage::Hadamard { block } = *s
                && counts.iter().any(|c| !c.is_multiple_of(block as usize))
            {
                return Some(format!("axis {axis} of {shape} cuts hadamard {block}"));
            }
        }
    }
    let Op::Weight(w) = n.op else {
        return None;
    };
    let size = |d| poly(&g.dims, d).ok()?.as_const().map(|s| s as usize);
    let sizes = shape.0.iter().map(size).collect::<Option<Vec<usize>>>()?;
    if counts.iter().any(|c| !shares(w, &sizes, at, *c)) {
        return Some(format!(
            "axis {axis} of {shape} over {:?} cuts its form's blocks",
            parts.0
        ));
    }
    None
}

/// The first split `fit` cannot divide or share.
pub(crate) fn misfit(g: &Graph, fit: &Fit) -> Option<String> {
    for n in &g.nodes {
        match n.ty.placement {
            Placement::Split { axis, groups } => {
                if let Some(why) = axis_misfit(g, n, axis, groups, fit.parts, fit.shares) {
                    return Some(why);
                }
            }
            Placement::Group {
                axis,
                tp,
                outer,
                groups,
            } => {
                let Some((ep, _, _)) = fit.parts.group(tp, 0) else {
                    return Some(format!("group tp {tp} does not fit {:?}", fit.parts.0));
                };
                let tp_parts = Parts::even(tp as usize);
                if let Some(why) = axis_misfit(g, n, axis, groups, &tp_parts, fit.shares) {
                    return Some(why);
                }
                if outer == Outer::Split {
                    let ep_parts = Parts::even(ep);
                    if let Some(why) = axis_misfit(g, n, 0, 0, &ep_parts, fit.shares) {
                        return Some(why);
                    }
                }
            }
            _ => {}
        }
    }
    None
}

/// A matmul of a whole weight, read by an add.
fn returns(g: &Graph, id: NodeId) -> bool {
    let node = g.node(id);
    node.op == Op::Matmul && whole_weight(g, node.args[1], 2) && summed(g, id)
}

/// Whether `id` is an RMS-normalized activation (optionally reshaped).
fn is_rms(g: &Graph, mut id: NodeId) -> bool {
    if let Op::View(View::Reshape(_)) = &g.node(id).op {
        id = g.node(id).args[0];
    }
    matches!(
        &g.node(id).op,
        Op::Row(r) if r.0.last().is_some_and(|s| matches!(s, Stage::Rms { .. }))
    )
}

/// Whether `args` form `r + r * weight` for an RMS-normalized `r`.
fn gain_add(g: &Graph, args: &[NodeId]) -> bool {
    let [a, b] = args else {
        return false;
    };
    let scales = |base: NodeId, prod: NodeId| {
        let p = g.node(prod);
        is_rms(g, base)
            && matches!(&p.op, Op::Row(r) if r.0 == [Stage::Mul])
            && matches!(
                p.args.as_slice(),
                [x, w] if (*x == base && matches!(g.node(*w).op, Op::Weight(_)))
                    || (*w == base && matches!(g.node(*x).op, Op::Weight(_)))
            )
    };
    scales(*a, *b) || scales(*b, *a)
}

/// Whether a non-bias add reads `id` through post-ops.
fn summed(g: &Graph, id: NodeId) -> bool {
    let mut seen = vec![false; g.nodes.len()];
    summed_walk(g, id, &mut seen)
}

fn summed_walk(g: &Graph, id: NodeId, seen: &mut [bool]) -> bool {
    if std::mem::replace(&mut seen[id.0 as usize], true) {
        return false;
    }
    let readers = (0..g.nodes.len())
        .map(|i| NodeId(i as u32))
        .filter(|n| g.node(*n).args.contains(&id));
    for reader in readers {
        let node = g.node(reader);
        match &node.op {
            Op::Select(Select::Gather) if node.args[0] == id && summed_walk(g, reader, seen) => {
                return true;
            }
            Op::View(View::Reshape(_) | View::Expand { .. }) if summed_walk(g, reader, seen) => {
                return true;
            }
            Op::Row(r) if r.0.contains(&Stage::Add) => {
                let non_res = gain_add(g, &node.args)
                    || node
                        .args
                        .iter()
                        .any(|&a| matches!(g.node(a).op, Op::Weight(_)));
                if !non_res || summed_walk(g, reader, seen) {
                    return true;
                }
            }
            Op::Row(r)
                if r.0.iter().all(|s| {
                    matches!(
                        s,
                        Stage::Scale(_)
                            | Stage::Mul
                            | Stage::Hadamard { .. }
                            | Stage::Rms { .. }
                            | Stage::RmsNorm { .. }
                            | Stage::L2Clip { .. }
                    )
                }) && summed_walk(g, reader, seen) =>
            {
                return true;
            }
            _ => {}
        }
    }
    false
}

/// Replicated weight of rank `rank` gathered by `id`.
fn gathered(g: &Graph, id: NodeId, rank: usize) -> Option<u32> {
    if g.node(id).op != Op::Select(Select::Gather) {
        return None;
    }
    let Op::Weight(w) = g.node(set_of(g, g.node(id).args[0])).op else {
        return None;
    };
    let ty = &g.weights[w as usize].ty;
    (ty.rank() == rank && ty.placement == Placement::Replicated).then_some(w)
}

/// The routed down matmul and node before any post-down norm.
fn down_matmul(g: &Graph, mut id: NodeId) -> Option<(NodeId, u32, Option<NodeId>)> {
    let mut sum_at = None;
    loop {
        let node = g.node(id);
        match &node.op {
            Op::Matmul => return gathered(g, node.args[1], 3).map(|w| (id, w, sum_at)),
            Op::Row(r)
                if r.0.iter().all(|s| {
                    matches!(s, Stage::Hadamard { .. } | Stage::Mul | Stage::Scale(_))
                        || keeps_zero(s)
                }) =>
            {
                if r.0
                    .iter()
                    .any(|s| !matches!(s, Stage::Hadamard { .. } | Stage::Mul | Stage::Scale(_)))
                {
                    sum_at = Some(node.args[0]);
                }
                id = node.args[0];
            }
            _ => return None,
        }
    }
}

/// Splits wide routed experts along width, optionally 2D.
fn split_moe(g: &Graph, id: NodeId, parts: &Parts, grid: Option<u32>) -> Option<Graph> {
    if !matches!(g.node(id).op, Op::Mix(_)) || g.node(id).ty.placement != Placement::Replicated {
        return None;
    }
    let (down, down_w, sum_at) = down_matmul(g, g.node(id).args[0])?;
    let whole = poly(&g.dims, &g.weights[down_w as usize].ty.shape.0[2])
        .ok()?
        .as_const()? as usize;
    let split_ranks = match grid {
        Some(tp) => {
            let (ep, _, _) = parts.group(tp, 0)?;
            if ep <= 1 {
                return None;
            }
            tp as usize
        }
        None => parts.ranks(),
    };
    if split_ranks == 0 || whole / split_ranks < 256 {
        return None;
    }
    let place_3d = |axis: u32| match grid {
        Some(tp) => Placement::Group {
            axis,
            tp,
            outer: Outer::Split,
            groups: 0,
        },
        None => Placement::split(axis),
    };
    let place_2d = |axis: u32| match grid {
        Some(tp) => Placement::Group {
            axis,
            tp,
            outer: Outer::Replicated,
            groups: 0,
        },
        None => Placement::split(axis),
    };
    let mut out = g.clone();
    let mut pending = vec![g.node(down).args[0]];
    let mut seen = vec![false; g.nodes.len()];
    while let Some(n) = pending.pop() {
        if std::mem::replace(&mut seen[n.0 as usize], true) {
            continue;
        }
        let node = g.node(n);
        if node.op == Op::Matmul
            && let Some(w) = gathered(g, node.args[1], 3)
        {
            out.weights[w as usize].ty.placement = place_3d(1);
            continue;
        }
        if let Some(w) = gathered(g, n, 2) {
            out.weights[w as usize].ty.placement = place_2d(1);
            continue;
        }
        pending.extend(node.args.iter().copied());
    }
    out.weights[down_w as usize].ty.placement = place_3d(2);
    let target = sum_at.unwrap_or(id);
    let sum = Node {
        op: Op::Row(Row(vec![Stage::AllReduce])),
        args: vec![target],
        ty: g.node(target).ty.clone(),
        numerics: Some(Numerics::default()),
    };
    insert(&mut out, target, sum);
    Some(out)
}

/// Every gathered set split by matrix, each mix summed back.
fn route(g: &Graph) -> Graph {
    let mut out = g.clone();
    let mut changed = false;
    for n in &g.nodes {
        if n.op != Op::Select(Select::Gather) {
            continue;
        }
        let Op::Weight(w) = g.node(set_of(g, n.args[0])).op else {
            continue;
        };
        let ty = &g.weights[w as usize].ty;
        if ty.rank() == 3 && ty.placement == Placement::Replicated {
            out.weights[w as usize].ty.placement = Placement::split(0);
            changed = true;
        }
    }
    if !changed {
        return out;
    }
    let mixes: Vec<(NodeId, NodeId, Option<NodeId>)> = (0..g.nodes.len())
        .map(|i| NodeId(i as u32))
        .filter_map(|id| {
            if !matches!(g.node(id).op, Op::Mix(_)) || g.node(id).ty.placement == Placement::Partial
            {
                return None;
            }
            let (down, _, sum_at) = down_matmul(g, g.node(id).args[0])?;
            Some((id, down, sum_at))
        })
        .collect();
    for &(id, down, sum_at) in &mixes {
        let Some(stop) = sum_at else {
            continue;
        };
        let down_ids = g.node(g.node(down).args[1]).args[1];
        let mut cur = g.node(id).args[0];
        while cur != stop {
            let node = g.node(cur);
            for &arg in &node.args[1..] {
                if let Some(w) = gathered(g, arg, 2)
                    && g.node(arg).args[1] == down_ids
                {
                    out.weights[w as usize].ty.placement = Placement::split(0);
                }
            }
            cur = node.args[0];
        }
    }
    for (id, _, _) in mixes.into_iter().rev() {
        let sum = Node {
            op: Op::Row(Row(vec![Stage::AllReduce])),
            args: vec![id],
            ty: out.node(id).ty.clone(),
            numerics: Some(Numerics::default()),
        };
        insert(&mut out, id, sum);
    }
    out
}

/// Returned matmuls of shared or lone weights split, then gather.
fn gather(out: &mut Graph, fit: &Fit, whole: &mut Vec<Whole>) {
    let mut at = 0;
    while at < out.nodes.len() {
        let id = NodeId(at as u32);
        at += 1;
        let node = out.node(id);
        let returned = (out.entries.iter().flat_map(|e| &e.outputs)).any(|o| o.node == id);
        let weight = node.args.get(1).copied();
        let Some(weight) = weight.filter(|_| returned && node.op == Op::Matmul) else {
            continue;
        };
        if !whole_weight(out, weight, 2) {
            continue;
        }
        let Some(readers) = gather_readers(out, weight) else {
            continue;
        };
        let mut tried = out.clone();
        place(&mut tried, weight, 0);
        for &reader in readers.iter().rev() {
            let joined = Node {
                op: Op::Row(Row(vec![Stage::AllGather])),
                args: vec![reader],
                ty: tried.node(reader).ty.clone(),
                numerics: Some(Numerics::default()),
            };
            insert(&mut tried, reader, joined);
            leave_region(&mut tried, reader);
        }
        if adopt(out, tried, fit, 0, Some(whole)) {
            at += 1;
        }
    }
}

/// Returned matmul readers if every reader of `weight` matches.
fn gather_readers(g: &Graph, weight: NodeId) -> Option<Vec<NodeId>> {
    let w = &g.node(weight).op;
    let mut readers = Vec::new();
    for (i, n) in g.nodes.iter().enumerate() {
        if !n.args.iter().any(|a| g.node(*a).op == *w) {
            continue;
        }
        let id = NodeId(i as u32);
        let returned = (g.entries.iter().flat_map(|e| &e.outputs)).any(|o| o.node == id);
        let ok = returned
            && n.op == Op::Matmul
            && n.args.len() >= 2
            && g.node(n.args[0]).op != *w
            && g.node(n.args[1]).op == *w;
        if !ok {
            return None;
        }
        readers.push(id);
    }
    (!readers.is_empty()).then_some(readers)
}

/// Whether only `reader` reads `id`.
fn lone_use(g: &Graph, id: NodeId, reader: NodeId) -> bool {
    let others = (g.nodes.iter().enumerate())
        .filter(|(i, n)| *i != reader.0 as usize && n.args.contains(&id));
    others.count() == 0
}

/// Whether `id` is a sum that only `reader` reads.
fn lone_sum(g: &Graph, id: NodeId, reader: NodeId) -> bool {
    g.node(id).op == Op::Row(Row(vec![Stage::AllReduce])) && lone_use(g, id, reader)
}

/// Partial operand inside `id`, walking linear replicated `Mul`/`Matmul` ops.
fn sum_branch(g: &Graph, id: NodeId, reader: NodeId) -> Option<(NodeId, Option<(NodeId, usize)>)> {
    if lone_sum(g, id, reader) {
        return Some((g.node(id).args[0], None));
    }
    let mut cur = id;
    let mut parent = reader;
    loop {
        if !lone_use(g, cur, parent) {
            return None;
        }
        let node = g.node(cur);
        let (next, slot) = match &node.op {
            Op::Row(r) if r.0 == [Stage::Mul] => {
                let [x, y] = node.args[..] else {
                    return None;
                };
                if g.node(y).ty.placement == Placement::Replicated {
                    (x, 0)
                } else if g.node(x).ty.placement == Placement::Replicated {
                    (y, 1)
                } else {
                    return None;
                }
            }
            Op::Matmul => {
                let [x, w] = node.args[..] else {
                    return None;
                };
                if g.node(w).ty.placement != Placement::Replicated {
                    return None;
                }
                (x, 0)
            }
            _ => return None,
        };
        if lone_sum(g, next, cur) {
            return Some((g.node(next).args[0], Some((cur, slot))));
        }
        parent = cur;
        cur = next;
    }
}

/// Two sums an add reads become one, after any region.
fn merge(g: &Graph) -> Graph {
    let mut g = g.clone();
    let add = Op::Row(Row(vec![Stage::Add]));
    let mut at = 0;
    while at < g.nodes.len() {
        let id = NodeId(at as u32);
        at += 1;
        let node = g.node(id);
        let [a, b] = node.args[..] else {
            continue;
        };
        if node.op != add || a == b {
            continue;
        }
        let (Some((pa, ma)), Some((pb, mb))) = (sum_branch(&g, a, id), sum_branch(&g, b, id))
        else {
            continue;
        };
        let arg_a = match ma {
            Some((op, slot)) => {
                g.nodes[op.0 as usize].args[slot] = pa;
                a
            }
            None => pa,
        };
        let arg_b = match mb {
            Some((op, slot)) => {
                g.nodes[op.0 as usize].args[slot] = pb;
                b
            }
            None => pb,
        };
        g.nodes[at - 1].args = vec![arg_a, arg_b];
        let sum = Node {
            op: Op::Row(Row(vec![Stage::AllReduce])),
            args: vec![id],
            ty: g.node(id).ty.clone(),
            numerics: Some(Numerics::default()),
        };
        insert(&mut g, id, sum);
        leave_region(&mut g, id);
        at += 1;
    }
    g
}

/// Keeps the node after `id` outside regions ending there.
fn leave_region(g: &mut Graph, id: NodeId) {
    let new = NodeId(id.0 + 1);
    for r in &mut g.regions {
        if r.outputs == [new] && r.end == NodeId(new.0 + 1) {
            r.outputs = vec![id];
            r.end = new;
        }
    }
}

/// The node under any slices of `id`.
fn set_of(g: &Graph, mut id: NodeId) -> NodeId {
    while let Op::View(crate::node::View::Slice { .. }) = &g.node(id).op {
        id = g.node(id).args[0];
    }
    id
}

/// A weight of `rank` that earlier splits left unclaimed.
fn whole_weight(g: &Graph, id: NodeId, rank: usize) -> bool {
    let Op::Weight(w) = g.node(id).op else {
        return false;
    };
    let ty = &g.weights[w as usize].ty;
    ty.rank() == rank && ty.placement == Placement::Replicated
}

/// Whether `id` sits on row ops directly above a matmul.
fn matmul_tail(g: &Graph, mut id: NodeId) -> bool {
    while let Op::Row(_) = &g.node(id).op {
        id = g.node(id).args[0];
    }
    g.node(id).op == Op::Matmul
}

/// Whether `target` sits on row ops directly feeding `from`.
fn row_chain(g: &Graph, mut from: NodeId, target: NodeId) -> bool {
    loop {
        if from == target {
            return true;
        }
        let node = g.node(from);
        let Op::Row(_) = &node.op else {
            return false;
        };
        let Some(&prev) = node.args.first() else {
            return false;
        };
        from = prev;
    }
}

/// `g` with `id` split over rows, its feeders over columns.
fn split(g: &Graph, id: NodeId) -> Option<Graph> {
    let mut out = g.clone();
    let head_in = g.node(id).args[0];
    let mut pending = vec![head_in];
    let mut seen = vec![false; g.nodes.len()];
    let mut feeders = 0usize;
    let mut head_scales = Vec::new();
    while let Some(n) = pending.pop() {
        if std::mem::replace(&mut seen[n.0 as usize], true) {
            continue;
        }
        let node = g.node(n);
        if node.op == Op::Matmul && whole_weight(g, node.args[1], 2) {
            place(&mut out, node.args[1], 0);
            feeders += 1;
            continue;
        }
        // Weights read through views or vectors split with readers.
        if whole_weight(g, n, 2) || whole_weight(g, n, 1) {
            place(&mut out, n, 0);
            feeders += 1;
            continue;
        }
        if matches!(node.op, Op::Mix(_)) {
            continue;
        }
        if node.op == Op::Select(Select::Gather) {
            pending.push(node.args[0]);
            continue;
        }
        // Keep per-head norm weights replicated.
        if let Op::Row(r) = &node.op {
            pending.push(node.args[0]);
            let mut arg_at = 1usize;
            for s in &r.0 {
                let operand = s.facts().operand;
                if operand != crate::stages::Takes::Nothing {
                    if operand != crate::stages::Takes::RowWeight
                        && let Some(&arg) = node.args.get(arg_at)
                    {
                        if g.node(arg).ty.rank() != 1 || matmul_tail(g, node.args[0]) {
                            pending.push(arg);
                        } else if whole_weight(g, arg, 1) && row_chain(g, head_in, n) {
                            head_scales.push(arg);
                        }
                    }
                    arg_at += 1;
                }
            }
            continue;
        }
        pending.extend(node.args.iter().copied());
    }
    if feeders == 0 {
        return None;
    }
    for arg in head_scales {
        place(&mut out, arg, 0);
    }
    place(&mut out, g.node(id).args[1], 1);
    let sum = Node {
        op: Op::Row(Row(vec![Stage::AllReduce])),
        args: vec![id],
        ty: g.node(id).ty.clone(),
        numerics: Some(Numerics::default()),
    };
    insert(&mut out, id, sum);
    Some(out)
}

fn place(g: &mut Graph, weight: NodeId, axis: u32) {
    let Op::Weight(w) = g.node(weight).op else {
        unreachable!("checked by whole_weight")
    };
    g.weights[w as usize].ty.placement = Placement::split(axis);
}

/// Puts `node` at `new`. Later nodes move up by one.
pub(crate) fn open(g: &mut Graph, new: NodeId, node: Node) {
    let shift = |n: &mut NodeId| {
        if *n >= new {
            n.0 += 1;
        }
    };
    for n in &mut g.nodes[new.0 as usize..] {
        n.args.iter_mut().for_each(shift);
    }
    g.nodes.insert(new.0 as usize, node);
    for e in &mut g.entries {
        e.outputs.iter_mut().for_each(|o| shift(&mut o.node));
    }
    for r in &mut g.regions {
        shift(&mut r.start);
        // The end is past the last, so it moves.
        shift(&mut r.end);
        r.inputs.iter_mut().chain(&mut r.outputs).for_each(shift);
    }
}

/// Puts `node` after `at`. Reads of `at` move to it.
fn insert(g: &mut Graph, at: NodeId, node: Node) {
    let new = NodeId(at.0 + 1);
    open(g, new, node);
    let redirect = |n: &mut NodeId| {
        if *n == at {
            *n = new;
        }
    };
    for n in &mut g.nodes[new.0 as usize + 1..] {
        n.args.iter_mut().for_each(redirect);
    }
    for e in &mut g.entries {
        e.outputs.iter_mut().for_each(|o| redirect(&mut o.node));
    }
    for r in &mut g.regions {
        r.inputs.iter_mut().chain(&mut r.outputs).for_each(redirect);
    }
}

/// The first op that fails to retype, if any.
fn retype_at(g: &Graph) -> Result<(), usize> {
    typed(g).map(|_| ()).map_err(|(at, _)| at)
}

/// Retypes every op in order. Kept rows follow their appends.
pub(crate) fn retype(g: &Graph) -> Result<Graph, crate::infer::TypeError> {
    typed(g).map_err(|(_, e)| e)
}

/// `retype`, with the index of the op that failed.
fn typed(g: &Graph) -> Result<Graph, (usize, crate::infer::TypeError)> {
    let mut out = g.clone();
    for i in 0..out.nodes.len() {
        retype_node(&mut out, i).map_err(|e| (i, e))?;
    }
    Ok(out)
}

/// Retypes op `i` from its arguments' types.
pub(crate) fn retype_node(out: &mut Graph, i: usize) -> Result<(), crate::infer::TypeError> {
    if let Op::Append(k) = out.nodes[i].op {
        let rows = out.node(out.nodes[i].args[0]).ty.placement;
        out.kept[k as usize].placement = match rows {
            Placement::Split { axis, groups } => Placement::Split {
                axis: axis + 1,
                groups,
            },
            // Kept rows never follow a share of the rows.
            Placement::Owned { .. } => out.kept[k as usize].placement,
            p => p,
        };
    } else if let Op::Conv(c) = out.nodes[i].op
        && let Some(k) = c.state
    {
        out.kept[k as usize].placement = match out.node(out.nodes[i].args[0]).ty.placement {
            Placement::Split { axis: 1, groups } => Placement::Split { axis: 2, groups },
            Placement::Owned { .. } => out.kept[k as usize].placement,
            other => other,
        };
    } else if let Op::Delta(d) = out.nodes[i].op
        && let Some(k) = d.state
    {
        out.kept[k as usize].placement = out.node(out.nodes[i].args[2]).ty.placement;
    } else if let Op::GroupIndex(gi) = out.nodes[i].op
        && let (Some(rk), Some(gk)) = (gi.raw_state, gi.group_cache)
    {
        out.kept[rk as usize].placement = Placement::Replicated;
        out.kept[gk as usize].placement = Placement::Replicated;
    } else if let Op::Qsa(qsa) = out.nodes[i].op
        && let Some(bk) = qsa.block_cache
    {
        out.kept[bk as usize].placement = Placement::Replicated;
    }
    let args: Vec<_> = out.nodes[i]
        .args
        .iter()
        .map(|a| &out.nodes[a.0 as usize].ty)
        .collect();
    out.nodes[i].ty = infer(out, &out.nodes[i].op, &args)?;
    Ok(())
}
