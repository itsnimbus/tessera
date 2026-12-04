//! Owned rows, rotated weights, kept state, ring size.

use crate::Extent;
use crate::Share;
use crate::form::{F32_FORM, Load, writable};
use crate::select::Home;
use crate::tree::{Node, RING_CHUNK, T, Term, Tree};
use crate::{Error, Size, Unsupported};
use std::collections::HashMap;
use tessera_codegen::kept::{self, Layout};
use tessera_graph::{
    DType, DimExpr, DimName, Graph, Mask, NodeId, Op, Outer, Parts, Placement, Select, Stage, View,
};
use tessera_mem::form::{MLA_LATENT, MLA_ROPE, MLA_WIDTH};

/// Ring capacity and window size for sliding-window kept `index`.
fn sliding_ring_window(g: &Graph, index: u32) -> Option<(usize, usize)> {
    let k = g.kept.get(index as usize)?;
    let DimExpr::Dim(axis) = k.shape.0.get(1)? else {
        return None;
    };
    let context = g.dims.iter().find(|d| d.name == *axis)?.size.max() as usize;
    let appends: Vec<NodeId> = g
        .nodes
        .iter()
        .enumerate()
        .filter(|(_, n)| n.op == Op::Append(index))
        .map(|(i, _)| NodeId(i as u32))
        .collect();
    if appends.is_empty() {
        return None;
    }
    let mut max_back: Option<usize> = None;
    for n in &g.nodes {
        let reads = n
            .args
            .iter()
            .enumerate()
            .filter(|(_, a)| appends.contains(a));
        for (pos, _) in reads {
            let Op::Attend(a) = &n.op else {
                return None;
            };
            let Mask::Back(back) = a.mask else {
                return None;
            };
            if !a.ragged || a.picked || (pos != 1 && pos != 2) {
                return None;
            }
            let b = back as usize;
            max_back = Some(max_back.map_or(b, |m| m.max(b)));
        }
    }
    let back = max_back?;
    let window = back + 1;
    let rows_max = g
        .dims
        .iter()
        .find(|d| d.name == DimName::Rows)
        .map_or(RING_CHUNK, |d| d.size.max() as usize);
    let chunk = rows_max.min(RING_CHUNK);
    let raw = window + chunk;
    let ring = if rows_max < 64 {
        raw
    } else {
        raw.next_multiple_of(64)
    };
    (ring < context).then_some((ring, window))
}

/// Ring capacity for sliding-window kept `index`, if smaller than context.
pub fn sliding_ring(g: &Graph, index: u32) -> Option<usize> {
    sliding_ring_window(g, index).map(|(ring, _)| ring)
}

/// Max tokens written past a boundary before sliding rings wrap.
pub fn sliding_ring_slack(g: &Graph) -> usize {
    let mut slack = usize::MAX;
    for i in 0..g.kept.len() as u32 {
        if let Some((ring, window)) = sliding_ring_window(g, i) {
            slack = slack.min(ring.saturating_sub(window));
        }
    }
    slack
}

/// Restricts split or group axes of `extents` to this rank.
pub(crate) fn split_extents(
    n: &tessera_graph::Node,
    extents: &mut [Extent],
    parts: &Parts,
    rank: u32,
) -> Result<Option<Share>, Error> {
    if parts.ranks() <= 1 {
        return Ok(None);
    }
    let bad = |ax| {
        Error::from(Size::Split {
            axis: ax,
            shape: n.ty.shape.clone(),
            parts: parts.clone(),
        })
    };
    match n.ty.placement {
        Placement::Split { axis, groups } => {
            let a = axis as usize;
            let whole = extents[a].most();
            let fixed = extents[a] == Extent::Fixed(whole);
            let (first, count) = parts
                .split_part(whole, groups, rank as usize)
                .filter(|_| fixed)
                .ok_or_else(|| bad(a))?;
            extents[a] = Extent::Fixed(count);
            let inner = extents[a + 1..].iter().map(Extent::most).product();
            Ok(Some(Share {
                axis,
                first,
                count,
                whole,
                inner,
                outer_axis: None,
            }))
        }
        Placement::Group {
            axis,
            tp,
            outer,
            groups,
        } => {
            let a = axis as usize;
            let (ep, tp_rank, ep_rank) = parts.group(tp, rank as usize).ok_or_else(|| bad(a))?;
            let whole = extents[a].most();
            let fixed = extents[a] == Extent::Fixed(whole);
            let (first, count) = Parts::even(tp as usize)
                .split_part(whole, groups, tp_rank)
                .filter(|_| fixed)
                .ok_or_else(|| bad(a))?;
            extents[a] = Extent::Fixed(count);
            let outer_axis = if outer == Outer::Split {
                let whole0 = extents[0].most();
                let fixed0 = extents[0] == Extent::Fixed(whole0);
                let (first0, count0) = Parts::even(ep)
                    .part(whole0, ep_rank)
                    .filter(|_| fixed0)
                    .ok_or_else(|| bad(0))?;
                extents[0] = Extent::Fixed(count0);
                Some([first0, count0, whole0])
            } else {
                None
            };
            let inner = extents[a + 1..].iter().map(Extent::most).product();
            Ok(Some(Share {
                axis,
                first,
                count,
                whole,
                inner,
                outer_axis,
            }))
        }
        _ => Ok(None),
    }
}

/// Restricts the owned axis of `extents` to this rank's share.
pub(crate) fn own_extents(
    n: &tessera_graph::Node,
    extents: &mut [Extent],
    parts: &Parts,
    rank: u32,
) -> Result<(), Error> {
    let Placement::Owned { axis } = n.ty.placement else {
        return Ok(());
    };
    if parts.ranks() <= 1 {
        return Ok(());
    }
    let a = axis as usize;
    let whole = extents[a].most();
    let fixed = extents[a] == Extent::Fixed(whole);
    let (_, count) = parts.rows(whole, rank as usize);
    if !fixed || count == 0 {
        return Err(Size::Split {
            axis: a,
            shape: n.ty.shape.clone(),
            parts: parts.clone(),
        }
        .into());
    }
    extents[a] = Extent::Fixed(count);
    Ok(())
}

/// Slices `slot` on axis 0, pushing through rank-1 row gathers.
pub(crate) fn slice_axis0(
    tree: &mut Tree<'_>,
    slot: T,
    first: usize,
    count: usize,
    sliced: &mut HashMap<(T, usize, usize), T>,
) -> T {
    let key = (slot, first, count);
    if let Some(&t) = sliced.get(&key) {
        return t;
    }
    let src = tree.node(slot).clone();
    let whole = src.shape[0];
    let mut extents = src.extents;
    extents[0] = Extent::Fixed(count);
    let shape = extents.iter().map(Extent::most).collect();
    let (term, args) = if src.term == Term::Op(Op::Select(Select::Gather))
        && tree.node(src.args[1]).shape.first() == Some(&whole)
    {
        let cut_ids = slice_axis0(tree, src.args[1], first, count, sliced);
        (src.term, vec![src.args[0], cut_ids])
    } else {
        let view = View::Slice {
            axis: 0,
            start: DimExpr::Const(first as u64),
            len: DimExpr::Const(count as u64),
        };
        (Term::Op(Op::View(view)), vec![slot])
    };
    let node = Node::new(term, args, (shape, extents), src.form, src.from);
    let t = tree.add(node, None);
    sliced.insert(key, t);
    t
}

/// Slices replicated args matching an owned arg's leading axis.
pub(crate) fn slice_owned_args(
    tree: &mut Tree<'_>,
    g: &Graph,
    n: &tessera_graph::Node,
    args: &mut [T],
    sliced: &mut HashMap<(T, usize, usize), T>,
) {
    if tree.parts.ranks() <= 1 {
        return;
    }
    let owned = n
        .args
        .iter()
        .find(|a| g.node(**a).ty.placement == Placement::Owned { axis: 0 });
    let Some(owned) = owned else {
        return;
    };
    let lead = &g.node(*owned).ty.shape.0[0];
    for (a, slot) in n.args.iter().zip(args.iter_mut()) {
        let ty = &g.node(*a).ty;
        if ty.placement != Placement::Replicated || ty.shape.0.first() != Some(lead) {
            continue;
        }
        let whole = tree.node(*slot).shape[0];
        let (first, count) = tree.parts.rows(whole, tree.rank as usize);
        if count == whole && first == 0 {
            continue;
        }
        *slot = slice_axis0(tree, *slot, first, count, sliced);
    }
}

/// Sparse KV and dense index kept row widths.
pub fn kept_row_widths(g: &Graph) -> (usize, usize) {
    let (sparse, rings) = kept_flags(g);
    let dim_max = |expr: &DimExpr| {
        expr.value(&g.dims, &|name| {
            g.dims.iter().find(|d| d.name == name).map(|d| d.size.max())
        })
        .unwrap_or(0) as usize
    };
    let (mut kv_w, mut idx_w) = (0usize, 0usize);
    for ((k, is_sparse), ring) in g.kept.iter().zip(sparse).zip(rings) {
        if ring.is_some() || k.shape.0.len() < 2 || !matches!(k.shape.0[1], DimExpr::Dim(_)) {
            continue;
        }
        let width: usize = k.shape.0[2..].iter().map(dim_max).product();
        if is_sparse {
            kv_w = kv_w.saturating_add(width);
        } else {
            idx_w = idx_w.saturating_add(width);
        }
    }
    (kv_w, idx_w)
}

/// Precomputes sparse-kept flags and sliding-ring capacities in one graph pass.
pub(crate) fn kept_flags(g: &Graph) -> (Vec<bool>, Vec<Option<usize>>) {
    let n_kept = g.kept.len();
    if n_kept == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut append_of: Vec<Option<u32>> = vec![None; g.nodes.len()];
    let mut kept_of: Vec<Option<u32>> = vec![None; g.nodes.len()];
    let mut sparse_found = vec![false; n_kept];
    let mut sparse_bad = vec![false; n_kept];
    let mut ring_max: Vec<Option<usize>> = vec![None; n_kept];
    let mut ring_bad = vec![false; n_kept];
    for (i, n) in g.nodes.iter().enumerate() {
        if let Op::Append(k) = n.op {
            append_of[i] = Some(k);
            kept_of[i] = Some(k);
        }
        for (pos, a) in n.args.iter().enumerate() {
            if let Some(k) = kept_of[a.0 as usize]
                && (k as usize) < n_kept
            {
                match &n.op {
                    Op::View(_) => kept_of[i] = Some(k),
                    Op::Attend(att) if att.picked => sparse_found[k as usize] = true,
                    _ => sparse_bad[k as usize] = true,
                }
            }
            if let Some(k) = append_of[a.0 as usize]
                && (k as usize) < n_kept
            {
                if let Op::Attend(att) = &n.op
                    && let Mask::Back(back) = att.mask
                    && att.ragged
                    && !att.picked
                    && (pos == 1 || pos == 2)
                {
                    let b = back as usize;
                    ring_max[k as usize] = Some(ring_max[k as usize].map_or(b, |m| m.max(b)));
                } else {
                    ring_bad[k as usize] = true;
                }
            }
        }
    }
    let sparse_kept = sparse_found
        .into_iter()
        .zip(sparse_bad)
        .map(|(f, b)| f && !b)
        .collect();
    let rows_max = g
        .dims
        .iter()
        .find(|d| d.name == DimName::Rows)
        .map_or(RING_CHUNK, |d| d.size.max() as usize);
    let chunk = rows_max.min(RING_CHUNK);
    let kept_rings = (0..n_kept)
        .map(|index| {
            if ring_bad[index] {
                return None;
            }
            let back = ring_max[index]?;
            let DimExpr::Dim(axis) = g.kept[index].shape.0.get(1)? else {
                return None;
            };
            let context = g.dims.iter().find(|d| d.name == *axis)?.size.max() as usize;
            let raw = back + 1 + chunk;
            let ring = if rows_max < 64 {
                raw
            } else {
                raw.next_multiple_of(64)
            };
            (ring < context).then_some(ring)
        })
        .collect();
    (sparse_kept, kept_rings)
}

impl<'a> Tree<'a> {
    /// Indexes kept appends, sparsity, and sliding-window rings.
    pub(crate) fn index_kept(&mut self) {
        let n_kept = self.g.kept.len();
        let mut kept_appends = vec![None; n_kept];
        for (idx, n) in self.nodes.iter().enumerate() {
            let k = match &n.term {
                Term::Op(Op::Append(k)) => Some(*k),
                Term::Op(Op::GroupIndex(gi)) => gi.group_cache,
                Term::Op(Op::Qsa(qsa)) => qsa.block_cache,
                _ => None,
            };
            if let Some(k) = k
                && let Some(slot) = kept_appends.get_mut(k as usize)
                && slot.is_none()
            {
                *slot = Some(T(idx as u32));
            }
        }
        self.kept_appends = kept_appends;
        let (sparse_kept, kept_rings) = kept_flags(self.g);
        self.sparse_kept = sparse_kept;
        self.kept_rings = kept_rings;
    }

    /// A rotated 2-D weight's leaves: codes, `suh` and `svh`.
    pub(super) fn turned(
        &mut self,
        weight: u32,
        (shape, extents): (&[usize], &[Extent]),
        share: Option<Share>,
        form: &'static dyn Load,
        codes: &'static dyn Load,
        from: NodeId,
    ) -> Result<[T; 3], Unsupported> {
        let (&[rows, cols], &[e_rows, e_cols]) = (shape, extents) else {
            return Err(Unsupported::TurnedRank {
                node: from.0 as usize,
                form: form.name(),
                rank: shape.len(),
            });
        };
        let leaf = |part: u8, dims, f: &'static dyn Load| {
            let term = Term::Leaf(Home::Part(weight, part));
            Node::new(term, Vec::new(), dims, f, from)
        };
        let along = |axis: u32| {
            let cut = |s: Share| Share {
                axis: 0,
                inner: 1,
                ..s
            };
            share.filter(|s| s.axis == axis).map(cut)
        };
        Ok([
            self.add(
                leaf(0, (vec![rows, cols], vec![e_rows, e_cols]), codes),
                share,
            ),
            self.add(leaf(1, (vec![cols], vec![e_cols]), F32_FORM), along(1)),
            self.add(leaf(2, (vec![rows], vec![e_rows]), F32_FORM), along(0)),
        ])
    }

    /// `x` through a rotated matmul: scale, turn, codes, turn, scale.
    pub(super) fn turn(
        &mut self,
        x: T,
        [codes, suh, svh]: [T; 3],
        (shape, extents): (&[usize], &[Extent]),
        out_form: &'static dyn Load,
        from: NodeId,
    ) -> T {
        let (rows, wide) = (self.node(x).shape.clone(), self.node(x).extents.clone());
        let turn = Stage::Hadamard { block: 128 };
        let mut step = |term: Term, args: Vec<T>, out: bool, form: &'static dyn Load| {
            let (shape, extents) = match out {
                true => (shape.to_vec(), extents.to_vec()),
                false => (rows.clone(), wide.clone()),
            };
            self.add(Node::new(term, args, (shape, extents), form, from), None)
        };
        let f32 = F32_FORM;
        let scaled = step(Term::Stage(Stage::Mul), vec![x, suh], false, f32);
        let turned = step(Term::Stage(turn.clone()), vec![scaled], false, f32);
        let product = step(Term::Op(Op::Matmul), vec![turned, codes], true, f32);
        let back = step(Term::Stage(turn), vec![product], true, f32);
        step(Term::Stage(Stage::Mul), vec![back, svh], true, out_form)
    }

    /// Whether `t` closes a rotated matmul chain.
    pub(super) fn closes_turn(&self, t: T) -> bool {
        let n = self.node(t);
        if n.term != Term::Stage(Stage::Mul) {
            return false;
        }
        let Some(&back) = n.args.first() else {
            return false;
        };
        let b = self.node(back);
        if !matches!(b.term, Term::Stage(Stage::Hadamard { .. })) {
            return false;
        }
        let Some(&prod) = b.args.first() else {
            return false;
        };
        self.node(prod).term == Term::Op(Op::Matmul)
    }

    /// The node appending to kept `index`, and rows per slot.
    pub fn kept_rows(&self, index: u32) -> Option<(T, usize)> {
        let t = (*self.kept_appends.get(index as usize)?)?;
        let DimExpr::Dim(axis) = &self.g.kept[index as usize].shape.0[1] else {
            return None;
        };
        // A slot holds the axis's bound, whatever this launch sees.
        let most = self.g.dims.iter().find(|d| d.name == *axis);
        Some((t, most.map_or(0, |d| d.size.max() as usize)))
    }

    /// Append node, layout, and rows per slot for kept `index`.
    pub fn kept_layout(&self, index: u32) -> Option<(T, &'static dyn Layout, usize)> {
        let (t, context) = self.kept_rows(index)?;
        match self.kept_rings.get(index as usize).copied().flatten() {
            Some(ring) => Some((t, kept::RING, ring)),
            None => Some((t, self.kept, context)),
        }
    }

    /// Storage form for `GroupIndex`'s compressed group cache.
    pub fn group_cache_form(&self, q: T) -> &'static dyn Load {
        match self.kept_form.name() {
            "fp8" | "int4" => crate::form::FP8_FORM,
            "bf16" => crate::form::BF16_FORM,
            _ if self.node(q).form.name() == "bf16" => crate::form::BF16_FORM,
            _ => F32_FORM,
        }
    }

    /// True if kept `index` feeds only picked attention.
    pub fn is_sparse_kept(&self, index: u32) -> bool {
        self.sparse_kept
            .get(index as usize)
            .copied()
            .unwrap_or(false)
    }

    /// True if any kept tensor is sparse-read.
    pub fn has_sparse_kept(&self) -> bool {
        self.sparse_kept.iter().any(|&s| s)
    }

    /// Fixed shape of kept state `index`, split for this rank.
    pub fn fixed_kept(&self, index: u32) -> Option<Vec<usize>> {
        let k = self.g.kept.get(index as usize)?;
        let size = |name| {
            self.size(name).or_else(|| {
                self.g
                    .dims
                    .iter()
                    .find(|d| d.name == name)
                    .map(|d| d.size.max())
            })
        };
        let mut shape: Vec<usize> = k
            .shape
            .0
            .iter()
            .map(|e| e.value(&self.g.dims, &size).map(|n| n as usize))
            .collect::<Option<_>>()?;
        if let Placement::Split { axis, groups } = k.placement
            && self.parts.ranks() > 1
        {
            let a = axis as usize;
            shape[a] = self.split_part(shape[a], groups)?.1;
        }
        Some(shape)
    }

    /// Appends a 128-wide Walsh-Hadamard transform on `t`.
    pub(crate) fn add_hadamard(&mut self, t: T, from: NodeId) -> T {
        let src = self.node(t);
        let dims = (src.shape.clone(), src.extents.clone());
        let form = writable(src.form);
        let term = Term::Stage(Stage::Hadamard { block: 128 });
        self.add(Node::new(term, vec![t], dims, form, from), None)
    }

    /// Rotates the 512-dim latent prefix of a 576-dim tensor.
    pub(crate) fn rotate_mla(&mut self, t: T, from: NodeId) -> T {
        let src = self.node(t).clone();
        let last = src.shape.len() - 1;
        let form = writable(src.form);
        let mut slice = |start: usize, len: usize| {
            let mut shape = src.shape.clone();
            let mut extents = src.extents.clone();
            shape[last] = len;
            extents[last] = Extent::Fixed(len);
            let view = View::Slice {
                axis: last as u32,
                start: DimExpr::Const(start as u64),
                len: DimExpr::Const(len as u64),
            };
            self.add(
                Node::new(
                    Term::Op(Op::View(view)),
                    vec![t],
                    (shape, extents),
                    form,
                    from,
                ),
                None,
            )
        };
        let lat = slice(0, MLA_LATENT);
        let rope = slice(MLA_LATENT, MLA_ROPE);
        let rot = self.add_hadamard(lat, from);
        self.add(
            Node::new(
                Term::Op(Op::View(View::Concat)),
                vec![rot, rope],
                (src.shape, src.extents),
                form,
                from,
            ),
            None,
        )
    }
}

/// Precomputed INT4 MLA caches and Hadamard rotation sites.
#[derive(Default)]
pub(crate) struct MlaInt4Plan {
    pub mla_kept: Vec<bool>,
    pub has_mla_kept: bool,
    pub rot_arg0: Vec<bool>,
    pub rot_prefix_arg0: Vec<bool>,
    pub rot_out: Vec<bool>,
    pub rot_prefix_out: Vec<bool>,
}

/// Finds MLA caches and Hadamard sites for INT4 KV.
pub(crate) fn mla_int4_plan(
    g: &Graph,
    sizes: &[(DimName, u64)],
    entry: usize,
    needed: &[bool],
) -> MlaInt4Plan {
    let n_kept = g.kept.len();
    let n_nodes = g.nodes.len();
    if n_kept == 0 {
        return MlaInt4Plan::default();
    }
    let dim_val = |expr: &DimExpr| {
        let size = |name| {
            sizes
                .iter()
                .find(|(n, _)| *n == name)
                .map(|(_, v)| *v)
                .or_else(|| g.dims.iter().find(|d| d.name == name).map(|d| d.size.max()))
        };
        expr.value(&g.dims, &size).map(|v| v as usize)
    };
    let last_dim = |idx: usize| g.nodes[idx].ty.shape.0.last().and_then(dim_val);
    let shape_ok: Vec<bool> = g
        .kept
        .iter()
        .map(|k| {
            k.shape.0.len() == 4
                && dim_val(&k.shape.0[2]) == Some(1)
                && dim_val(&k.shape.0[3]) == Some(MLA_WIDTH)
        })
        .collect();
    let mut kept_of: Vec<Option<u32>> = vec![None; n_nodes];
    let mut found = vec![false; n_kept];
    let mut bad = vec![false; n_kept];
    for (i, n) in g.nodes.iter().enumerate() {
        if !needed[i] {
            continue;
        }
        if let Op::Append(k) = n.op {
            kept_of[i] = Some(k);
        }
        for (pos, a) in n.args.iter().enumerate() {
            if let Some(k) = kept_of[a.0 as usize]
                && (k as usize) < n_kept
            {
                match &n.op {
                    Op::View(_) => kept_of[i] = Some(k),
                    Op::Attend(att)
                        if att.ragged
                            && n.args.len() >= 3
                            && n.args[1] == n.args[2]
                            && (pos == 1 || pos == 2) =>
                    {
                        found[k as usize] = true;
                    }
                    _ => bad[k as usize] = true,
                }
            }
        }
    }
    let mla_kept: Vec<bool> = (0..n_kept)
        .map(|k| shape_ok[k] && found[k] && !bad[k])
        .collect();
    let has_mla_kept = mla_kept.iter().any(|&v| v);
    if !has_mla_kept {
        return MlaInt4Plan {
            mla_kept,
            has_mla_kept,
            ..MlaInt4Plan::default()
        };
    }
    let mut readers = vec![0usize; n_nodes];
    let mut is_out = vec![false; n_nodes];
    let mut users: Vec<Vec<usize>> = vec![Vec::new(); n_nodes];
    for (i, n) in g.nodes.iter().enumerate() {
        if !needed[i] {
            continue;
        }
        for a in &n.args {
            let u = a.0 as usize;
            readers[u] += 1;
            users[u].push(i);
        }
    }
    for o in &g.entries[entry].outputs {
        let u = o.node.0 as usize;
        is_out[u] = true;
        readers[u] += 1;
    }
    let is_mla_concat = |idx: usize| {
        let node = &g.nodes[idx];
        node.op == Op::View(View::Concat)
            && node.args.len() == 2
            && last_dim(node.args[0].0 as usize) == Some(MLA_LATENT)
            && last_dim(node.args[1].0 as usize) == Some(MLA_ROPE)
            && readers[idx] == 1
    };
    let mut rot_arg0 = vec![false; n_nodes];
    let mut rot_prefix_arg0 = vec![false; n_nodes];
    let mut rot_out = vec![false; n_nodes];
    let mut rot_prefix_out = vec![false; n_nodes];
    for (i, n) in g.nodes.iter().enumerate() {
        if !needed[i] {
            continue;
        }
        match &n.op {
            Op::Append(k) if mla_kept.get(*k as usize).copied().unwrap_or(false) => {
                let raw = n.args[0].0 as usize;
                let cat = match &g.nodes[raw].op {
                    Op::View(View::Reshape(_)) if readers[raw] == 1 => {
                        g.nodes[raw].args[0].0 as usize
                    }
                    _ => raw,
                };
                if is_mla_concat(cat) {
                    rot_arg0[cat] = true;
                } else {
                    rot_prefix_arg0[i] = true;
                }
            }
            Op::Attend(att)
                if att.ragged
                    && n.args.len() >= 3
                    && n.args[1] == n.args[2]
                    && kept_of[n.args[1].0 as usize]
                        .is_some_and(|k| mla_kept.get(k as usize).copied().unwrap_or(false)) =>
            {
                let q = n.args[0].0 as usize;
                if is_mla_concat(q) {
                    let q_lat = g.nodes[q].args[0].0 as usize;
                    let swap = matches!(
                        &g.nodes[q_lat].op,
                        Op::View(View::Permute(order)) if order[..] == [1, 0, 2]
                    );
                    if swap && readers[q_lat] == 1 {
                        rot_arg0[q_lat] = true;
                    } else {
                        rot_arg0[q] = true;
                    }
                } else {
                    rot_prefix_arg0[i] = true;
                }
                let slices_only =
                    !is_out[i] && !users[i].is_empty() && users[i].iter().all(|&r| {
                        let rn = &g.nodes[r];
                        rn.args.len() == 1
                            && rn.args[0].0 as usize == i
                            && matches!(
                                &rn.op,
                                Op::View(View::Slice { axis: 2, start, len })
                                    if dim_val(start) == Some(0) && dim_val(len) == Some(MLA_LATENT)
                            )
                    });
                if slices_only {
                    for &r in &users[i] {
                        rot_out[r] = true;
                    }
                } else {
                    rot_prefix_out[i] = true;
                }
            }
            _ => {}
        }
    }
    MlaInt4Plan {
        mla_kept,
        has_mla_kept,
        rot_arg0,
        rot_prefix_arg0,
        rot_out,
        rot_prefix_out,
    }
}

/// Whether `op` carries float elements unchanged without arithmetic.
fn exact_carry(op: &Op) -> bool {
    match op {
        Op::View(_) | Op::Select(Select::Take | Select::Gather) => true,
        Op::Row(r) => {
            !r.0.is_empty()
                && r.0
                    .iter()
                    .all(|s| matches!(s, Stage::AllGather | Stage::GatherRows | Stage::OwnRows))
        }
        _ => false,
    }
}

/// Float nodes carrying integer round-trips that must stay f32.
pub(super) fn exact_f32(g: &Graph) -> Vec<bool> {
    let len = g.nodes.len();
    let mut fwd = vec![false; len];
    for (i, n) in g.nodes.iter().enumerate() {
        if n.op == Op::Cast(DType::F32)
            && n.args
                .first()
                .is_some_and(|a| !g.nodes[a.0 as usize].ty.dtype.is_float())
        {
            fwd[i] = true;
            continue;
        }
        if !n.ty.dtype.is_float() || !exact_carry(&n.op) {
            continue;
        }
        fwd[i] = match &n.op {
            Op::View(_) => n.args.iter().any(|a| fwd[a.0 as usize]),
            _ => n.args.first().is_some_and(|a| fwd[a.0 as usize]),
        };
    }
    let mut bwd = vec![false; len];
    for (i, n) in g.nodes.iter().enumerate().rev() {
        if let Op::Cast(to) = n.op
            && !to.is_float()
            && let Some(a) = n.args.first()
        {
            bwd[a.0 as usize] = true;
            continue;
        }
        if !bwd[i] || !n.ty.dtype.is_float() || !exact_carry(&n.op) {
            continue;
        }
        match &n.op {
            Op::View(_) => {
                for a in &n.args {
                    bwd[a.0 as usize] = true;
                }
            }
            _ => {
                if let Some(a) = n.args.first() {
                    bwd[a.0 as usize] = true;
                }
            }
        }
    }
    (0..len).map(|i| fwd[i] && bwd[i]).collect()
}
