//! Split nope/rope MLA query view peeling.

use super::{MLA_LATENT, MLA_WIDTH};
use tessera_graph::{Op, View};
use tessera_lower::{Arg, Read, Step, T, Term, Tree};

const NOPE: usize = 512;
const ROPE: usize = MLA_WIDTH - NOPE;

fn peel_swap(tree: &Tree, t: T) -> (T, bool) {
    let swap = Term::Op(Op::View(View::Permute(vec![1, 0, 2])));
    match tree.inner(t, &swap) {
        Some(&[src]) if tree.node(src).form == tree.node(t).form => (src, true),
        _ => (t, false),
    }
}

/// Unwraps `Concat(nope, rope)` and `[1, 0, 2]` permutes.
pub(super) fn peel(tree: &Tree, q: T, rows: usize, heads: usize) -> (T, Option<(T, bool, bool)>) {
    let Some(&[nope, rope]) = tree.inner(q, &Term::Op(Op::View(View::Concat))) else {
        return (q, None);
    };
    let form = tree.node(q).form;
    if tree.node(nope).shape[..] != [rows, heads, NOPE]
        || tree.node(rope).shape[..] != [rows, heads, ROPE]
        || tree.node(nope).form != form
        || tree.node(rope).form != form
    {
        return (q, None);
    }
    let (nq, n_swap) = peel_swap(tree, nope);
    let (rq, r_swap) = peel_swap(tree, rope);
    (nq, Some((rq, n_swap, r_swap)))
}

/// Appends optional split `q_rope` read after stage buffer.
pub(super) fn push_read(reads: &mut Vec<Read>, rope: Option<T>) {
    if let Some(r) = rope {
        reads.push(Read::Node(r));
    }
}

/// Pushes `(q_rope, q_nope_rs, q_nope_hs, q_rope_rs, q_rope_hs, q_rope_off)` kernel args.
pub(super) fn push_args(
    args: &mut Vec<Arg>,
    rows: usize,
    heads: usize,
    split: Option<(bool, bool)>,
    has_stage: bool,
    step: &Step,
) {
    let (q_rope, n_rs, n_hs, r_rs, r_hs, r_off) = match split {
        None => (
            step.read(0),
            heads * MLA_WIDTH,
            MLA_WIDTH,
            heads * MLA_WIDTH,
            MLA_WIDTH,
            NOPE,
        ),
        Some((n_swap, r_swap)) => (
            step.read(if has_stage { 7 } else { 6 }),
            if n_swap { NOPE } else { heads * NOPE },
            if n_swap { rows * NOPE } else { NOPE },
            if r_swap { ROPE } else { heads * ROPE },
            if r_swap { rows * ROPE } else { ROPE },
            0,
        ),
    };
    args.extend([
        q_rope,
        Arg::count(n_rs),
        Arg::count(n_hs),
        Arg::count(r_rs),
        Arg::count(r_hs),
        Arg::count(r_off),
    ]);
}

/// Peels optional `..512` latent output slice on MLA attend.
pub(super) fn out_width(tree: &Tree, at: T, mla: bool, full: usize) -> (T, usize) {
    let outer = tree.node(at);
    if mla
        && let Term::Op(Op::View(View::Slice { axis: 2, start, .. })) = &outer.term
        && outer.shape.last() == Some(&MLA_LATENT)
        && start.value(&tree.g.dims, &|d| tree.size(d)) == Some(0)
        && !tree.root(outer.args[0])
        && matches!(tree.node(outer.args[0]).term, Term::Op(Op::Attend(_)))
    {
        (outer.args[0], MLA_LATENT)
    } else {
        (at, full)
    }
}
