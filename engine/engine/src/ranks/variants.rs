//! Graph-sharding variants and causal zigzag ordering across ranks.

use tessera_graph::Graph;
use tessera_lower::{Device, Wants};

/// Builds the two-microbatch overlap graph and its row threshold.
pub(crate) fn build_split(graph: &Graph, entry: usize, min: usize) -> Option<(Graph, usize)> {
    tessera_graph::split_batch(graph, entry)
        .ok()
        .map(|g| (g, min))
}

/// Builds the row-owned graph and its minimum row threshold.
pub(crate) fn build_owned(graph: &Graph, min: usize, attn: bool) -> Option<(Graph, usize)> {
    let has_sum = graph.nodes.iter().any(|n| {
        matches!(
            &n.op,
            tessera_graph::Op::Row(r) if r.0.contains(&tessera_graph::Stage::AllReduce)
        )
    });
    if !has_sum {
        return None;
    }
    let out = if attn {
        tessera_graph::own_rows_attn(graph)
    } else {
        tessera_graph::own_rows(graph)
    };
    out.ok().map(|g| (g, min))
}

/// Optional transformed graph paired with its minimum row count.
pub(crate) type Variant = Option<(Graph, usize)>;

/// Graph variants selected per launch: base, owned, split, split-owned.
pub(crate) type Variants<'a> = (&'a Graph, &'a Variant, &'a Variant, &'a Variant);

fn even_rows(device: &Device, rows: usize) -> bool {
    let parts = device.division();
    let ranks = parts.ranks();
    let each = parts.rows(rows, 0).1;
    ranks > 1 && each > 0 && (1..ranks).all(|r| parts.rows(rows, r).1 == each)
}

/// Picks split-owned, split, owned, or base graph for `filled` rows.
pub(crate) fn pick_graph<'a>(
    (base, owned, split, split_owned): Variants<'a>,
    device: &Device,
    allow_split: bool,
    filled: usize,
    sizes: &mut Vec<(tessera_graph::DimName, u64)>,
) -> &'a Graph {
    if let Some((g, min)) = split
        && allow_split
        && *min > 0
        && filled >= *min
        && filled.is_multiple_of(2)
    {
        let half = filled / 2;
        sizes.push((tessera_graph::HALF_ROWS, half as u64));
        if let Some((sg, _)) = split_owned
            && owned.as_ref().is_some_and(|(_, om)| *om > 0 && half >= *om)
            && even_rows(device, half)
        {
            return sg;
        }
        return g;
    }
    if let Some((g, min)) = owned
        && *min > 0
        && filled >= *min
        && even_rows(device, filled)
    {
        return g;
    }
    base
}

/// Whether every wanted output of `entry` is indexed by `Picks`.
pub(crate) fn order_free(graph: &Graph, entry: usize, wants: Wants) -> bool {
    let e = &graph.entries[entry];
    let has_picks = e
        .inputs
        .iter()
        .any(|p| p.role == tessera_graph::Role::Picks);
    let picks_dim = tessera_graph::DimExpr::Dim(tessera_graph::DimName::Picks);
    e.outputs.iter().enumerate().all(|(i, o)| {
        wants.0 >> i & 1 == 0
            || (has_picks && graph.node(o.node).ty.shape.0.first() == Some(&picks_dim))
    })
}

/// Block-zigzag permutation `(perm, inv)` balancing causal lengths across ranks.
pub(crate) fn zigzag_order(
    filled: usize,
    chunks: usize,
    ranks: usize,
    page: usize,
) -> Option<(Vec<usize>, Vec<u32>)> {
    if ranks <= 1 || chunks == 0 || !filled.is_multiple_of(chunks) {
        return None;
    }
    let len = filled / chunks;
    if !len.is_multiple_of(ranks) {
        return None;
    }
    let per = len / ranks;
    if per < 2 || !per.is_multiple_of(2) {
        return None;
    }
    let half_per = per / 2;
    let mut block = 1usize;
    while block * 2 <= page && half_per.is_multiple_of(block * 2) {
        block *= 2;
    }
    let pairs = half_per / block;
    let stride = 2 * ranks * block;
    let mut perm = vec![0usize; filled];
    let mut inv = vec![0u32; filled];
    for c in 0..chunks {
        let base = c * len;
        for p in 0..pairs {
            let cycle = base + p * stride;
            for r in 0..ranks {
                let dst = base + r * per + 2 * p * block;
                let fwd = cycle + r * block;
                let rev = cycle + (2 * ranks - 1 - r) * block;
                for k in 0..block {
                    perm[dst + k] = fwd + k;
                    inv[fwd + k] = (dst + k) as u32;
                    perm[dst + block + k] = rev + k;
                    inv[rev + k] = (dst + block + k) as u32;
                }
            }
        }
    }
    Some((perm, inv))
}
