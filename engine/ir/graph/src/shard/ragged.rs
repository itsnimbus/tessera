//! Ragged group sizing for uneven tensor-parallel splits.

use super::{Fit, Shares, misfit, retype};
use crate::infer::poly;
use crate::node::{Graph, Op};
use crate::parts::Parts;
use crate::stages::Stage;
use crate::types::Placement;

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

fn lcm(a: usize, b: usize) -> usize {
    if a == 0 || b == 0 {
        0
    } else {
        a / gcd(a, b) * b
    }
}

/// Newly split weights between `out` and `tried`.
pub(crate) fn claimed_weights(out: &Graph, tried: &Graph) -> Vec<usize> {
    let mut claimed = Vec::new();
    for (w, (was, now)) in out.weights.iter().zip(&tried.weights).enumerate() {
        if was.ty.placement != now.ty.placement {
            claimed.push(w);
        }
    }
    claimed
}

/// Checks whether newly split weights meet `min_part` on every rank.
pub(crate) fn meets_min(g: &Graph, claimed: &[usize], parts: &Parts, min_part: usize) -> bool {
    if min_part == 0 {
        return true;
    }
    for &w in claimed {
        let ty = &g.weights[w].ty;
        let (axis, groups, split_parts) = match ty.placement {
            Placement::Split { axis, groups } => (axis as usize, groups, parts.clone()),
            Placement::Group {
                axis, tp, groups, ..
            } => (axis as usize, groups, Parts::even(tp as usize)),
            _ => continue,
        };
        let Some(whole) = poly(&g.dims, &ty.shape.0[axis])
            .ok()
            .and_then(|p| p.as_const())
        else {
            return false;
        };
        let Some(counts) = split_parts.split_counts(whole as usize, groups) else {
            return false;
        };
        if counts.iter().any(|&c| c < min_part) {
            return false;
        }
    }
    true
}

/// Smallest power-of-two block count `shares` accepts for weight `w`.
fn weight_align(w: u32, sizes: &[usize], axis: usize, shares: &Shares) -> usize {
    let whole = sizes[axis];
    for shift in 0..=8 {
        let a = 1usize << shift;
        if whole.is_multiple_of(a) && shares(w, sizes, axis, a) {
            return a;
        }
    }
    1
}

/// Divisors of `n` in descending order, down to `min_d`.
fn divisors_desc(n: usize, min_d: usize) -> Vec<usize> {
    let mut lo = Vec::new();
    let mut hi = Vec::new();
    let mut d = 1usize;
    while d * d <= n {
        if n.is_multiple_of(d) {
            if d >= min_d {
                lo.push(d);
            }
            let other = n / d;
            if other != d && other >= min_d {
                hi.push(other);
            }
        }
        d += 1;
    }
    lo.reverse();
    hi.extend(lo);
    hi
}

/// Tries ragged `groups` on `claimed` weights when exact split misfits.
pub(crate) fn try_ragged(
    typed: &Graph,
    tried: &Graph,
    claimed: &[usize],
    fit: &Fit,
    min_part: usize,
) -> Option<Graph> {
    if claimed.is_empty() || fit.parts.ranks() <= 1 {
        return None;
    }
    let mut active = vec![false; typed.nodes.len()];
    let mut split_ranks = fit.parts.ranks();
    for (i, n) in typed.nodes.iter().enumerate() {
        let is_claimed = matches!(n.op, Op::Weight(w) if claimed.contains(&(w as usize)));
        let reads_active = n.args.iter().any(|a| active[a.0 as usize]);
        match n.ty.placement {
            Placement::Split { groups: 0, .. } if is_claimed || reads_active => {
                active[i] = true;
            }
            Placement::Group { tp, groups: 0, .. } if is_claimed || reads_active => {
                active[i] = true;
                split_ranks = tp as usize;
            }
            _ => {}
        }
    }
    let mut base_g = 0usize;
    let mut pref_g = 0usize;
    for (i, n) in typed.nodes.iter().enumerate() {
        if !active[i] {
            continue;
        }
        let axis = match n.ty.placement {
            Placement::Split { axis, .. } | Placement::Group { axis, .. } => axis as usize,
            _ => continue,
        };
        let whole = poly(&typed.dims, &n.ty.shape.0[axis]).ok()?.as_const()? as usize;
        let mut req = 1usize;
        if axis + 1 == n.ty.shape.0.len()
            && let Op::Row(r) = &n.op
        {
            for s in &r.0 {
                if let Stage::Hadamard { block } = *s {
                    req = lcm(req, block as usize);
                }
            }
        }
        let mut pref = req;
        if let Op::Weight(w) = n.op {
            let size = |d| poly(&typed.dims, d).ok()?.as_const().map(|s| s as usize);
            let sizes = n.ty.shape.0.iter().map(size).collect::<Option<Vec<_>>>()?;
            let wa = weight_align(w, &sizes, axis, fit.shares);
            req = lcm(req, wa);
            pref = req;
            if wa == 1
                && sizes.len() == 2
                && whole.is_multiple_of(16)
                && whole / 16 >= split_ranks * 16
            {
                pref = lcm(pref, 16);
            }
        }
        if req == 0 || !whole.is_multiple_of(req) {
            return None;
        }
        base_g = gcd(base_g, whole / req);
        if pref > 0 && whole.is_multiple_of(pref) {
            pref_g = gcd(pref_g, whole / pref);
        }
    }
    if base_g < split_ranks {
        return None;
    }
    let mut cands = Vec::new();
    if pref_g >= split_ranks && pref_g != base_g && pref_g <= u32::MAX as usize {
        cands.push(pref_g);
    }
    for g in divisors_desc(base_g, split_ranks) {
        if g <= u32::MAX as usize && !cands.contains(&g) {
            cands.push(g);
        }
    }
    for g_try in cands {
        let mut cand = tried.clone();
        for &w in claimed {
            match &mut cand.weights[w].ty.placement {
                Placement::Split { groups, .. } | Placement::Group { groups, .. } => {
                    *groups = g_try as u32;
                }
                _ => {}
            }
        }
        if let Ok(cand_typed) = retype(&cand)
            && misfit(&cand_typed, fit).is_none()
            && meets_min(&cand_typed, claimed, fit.parts, min_part)
        {
            return Some(cand_typed);
        }
    }
    None
}
