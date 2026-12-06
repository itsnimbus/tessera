//! Best-first speculative token tree extraction and lossless verification.

use crate::TokenLogprob;
use crate::guide::Rules;
use crate::sample::{Sampler, Weights, top_logprobs};
use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// Maximum nodes in a speculative tree (`u64` ancestor mask).
pub const MAX_TREE_NODES: usize = 64;

/// Validation or input-shape error for speculative tree operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum TreeError {
    #[error("speculative tree has no root node")]
    Empty,
    #[error("speculative tree has {len} nodes, exceeding {MAX_TREE_NODES}")]
    TooLarge { len: usize },
    #[error("speculative tree root must have parent -1")]
    BadRoot,
    #[error("tree node {node} has invalid parent {parent}")]
    BadParent { node: usize, parent: i32 },
    #[error("tree node {node} has depth {depth}, expected {want}")]
    BadDepth { node: usize, depth: u16, want: u16 },
    #[error("tree node {node} ancestor mask mismatch")]
    BadMask { node: usize },
    #[error("tree parent {parent} has duplicate child token {token}")]
    DuplicateChild { parent: usize, token: u32 },
    #[error("tree children adjacency does not match parents")]
    BadChildren,
    #[error("expected {want} elements, got {got}")]
    Length { want: usize, got: usize },
    #[error("invalid tree verification geometry")]
    Geometry,
}

/// Configuration for best-first speculative tree extraction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpecTreeConfig {
    /// Total tree node budget including root (`1..=64`).
    pub budget: usize,
    /// Softmax temperature applied to lattice scores.
    pub temp: f32,
    /// Optional per-parent child cap (`Some(1)` equals linear).
    pub max_width: Option<usize>,
}

impl Default for SpecTreeConfig {
    fn default() -> Self {
        Self {
            budget: 16,
            temp: 1.5,
            max_width: None,
        }
    }
}

impl SpecTreeConfig {
    /// Returns a linear-mode config matching a 1D greedy walk.
    pub fn linear(budget: usize) -> Self {
        Self {
            budget: budget.clamp(1, MAX_TREE_NODES),
            temp: 1.0,
            max_width: Some(1),
        }
    }
}

/// Compact topological speculative token tree rooted at node 0.
#[derive(Clone, Debug, PartialEq)]
pub struct SpecTree {
    /// Token id per node (`tokens[0]` is root).
    pub tokens: Vec<u32>,
    /// Parent index per node (`-1` for root).
    pub parents: Vec<i32>,
    /// Depth from root (`depths[0] == 0`).
    pub depths: Vec<u16>,
    /// Bitmask of ancestors including self per node.
    pub ancestor_mask: Vec<u64>,
    /// Conditional log-probability given parent (`0.0` for root).
    pub cond_logp: Vec<f32>,
    /// Cumulative path log-probability from root.
    pub cum_logp: Vec<f32>,
    /// Direct child indices per node, deduplicated by token.
    pub children: Vec<Vec<usize>>,
}

impl SpecTree {
    /// Builds a single-node tree containing only `root`.
    fn root_only(root: u32) -> Self {
        Self {
            tokens: vec![root],
            parents: vec![-1],
            depths: vec![0],
            ancestor_mask: vec![1u64],
            cond_logp: vec![0.0],
            cum_logp: vec![0.0],
            children: vec![Vec::new()],
        }
    }

    /// Builds a linear chain tree from `root` and `drafts`.
    pub fn linear(root: u32, drafts: &[u32]) -> Result<Self, TreeError> {
        let len = drafts.len().saturating_add(1);
        if len > MAX_TREE_NODES {
            return Err(TreeError::TooLarge { len });
        }
        let mut tokens = Vec::with_capacity(len);
        let mut parents = Vec::with_capacity(len);
        let mut depths = Vec::with_capacity(len);
        let mut ancestor_mask = Vec::with_capacity(len);
        let mut children = vec![Vec::new(); len];
        tokens.push(root);
        parents.push(-1);
        depths.push(0);
        ancestor_mask.push(1u64);
        for (i, &tok) in drafts.iter().enumerate() {
            let idx = i + 1;
            tokens.push(tok);
            parents.push(i as i32);
            depths.push(idx as u16);
            ancestor_mask.push(ancestor_mask[i] | (1u64 << idx));
            children[i].push(idx);
        }
        Ok(Self {
            tokens,
            parents,
            depths,
            ancestor_mask,
            cond_logp: vec![0.0; len],
            cum_logp: vec![0.0; len],
            children,
        })
    }

    /// Total nodes including root.
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    /// True when the tree has zero nodes.
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Finds the direct child of `parent` carrying `token`.
    pub fn find_child(&self, parent: usize, token: u32) -> Option<usize> {
        self.children
            .get(parent)?
            .iter()
            .copied()
            .find(|&c| self.tokens[c] == token)
    }

    /// Validates all topological, mask, and child-uniqueness invariants.
    pub fn validate(&self) -> Result<(), TreeError> {
        let len = self.tokens.len();
        if self.is_empty() {
            return Err(TreeError::Empty);
        }
        if len > MAX_TREE_NODES {
            return Err(TreeError::TooLarge { len });
        }
        for other in [
            self.parents.len(),
            self.depths.len(),
            self.ancestor_mask.len(),
            self.cond_logp.len(),
            self.cum_logp.len(),
            self.children.len(),
        ] {
            if other != len {
                return Err(TreeError::Length {
                    want: len,
                    got: other,
                });
            }
        }
        if self.parents[0] != -1 {
            return Err(TreeError::BadRoot);
        }
        if self.depths[0] != 0 {
            return Err(TreeError::BadDepth {
                node: 0,
                depth: self.depths[0],
                want: 0,
            });
        }
        if self.ancestor_mask[0] != 1u64 {
            return Err(TreeError::BadMask { node: 0 });
        }
        let mut expected_children = vec![Vec::new(); len];
        for i in 1..len {
            let p = self.parents[i];
            if p < 0 || p as usize >= i {
                return Err(TreeError::BadParent { node: i, parent: p });
            }
            let pu = p as usize;
            let want_depth = self.depths[pu] + 1;
            if self.depths[i] != want_depth {
                return Err(TreeError::BadDepth {
                    node: i,
                    depth: self.depths[i],
                    want: want_depth,
                });
            }
            let want_mask = self.ancestor_mask[pu] | (1u64 << i);
            if self.ancestor_mask[i] != want_mask {
                return Err(TreeError::BadMask { node: i });
            }
            expected_children[pu].push(i);
        }
        for (p, want_kids) in expected_children.iter().enumerate() {
            let mut got = self.children[p].clone();
            got.sort_unstable();
            if got != *want_kids {
                return Err(TreeError::BadChildren);
            }
            for (a, &ci) in self.children[p].iter().enumerate() {
                let tok = self.tokens[ci];
                if self.children[p][..a]
                    .iter()
                    .any(|&cj| self.tokens[cj] == tok)
                {
                    return Err(TreeError::DuplicateChild {
                        parent: p,
                        token: tok,
                    });
                }
            }
        }
        Ok(())
    }
}

/// Priority-queue frontier candidate ordered by cumulative log-prob.
#[derive(Clone, Copy, Debug)]
struct Frontier {
    cum_lp: f64,
    cond_lp: f32,
    parent: usize,
    slot: usize,
    cand: usize,
}

impl PartialEq for Frontier {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Frontier {}

impl PartialOrd for Frontier {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Frontier {
    fn cmp(&self, other: &Self) -> Ordering {
        self.cum_lp
            .total_cmp(&other.cum_lp)
            .then_with(|| other.parent.cmp(&self.parent))
            .then_with(|| other.slot.cmp(&self.slot))
            .then_with(|| other.cand.cmp(&self.cand))
    }
}

/// Lazy `f64` log-softmax for one row, masking `NaN` and `-inf`.
fn row_logp(slice: &[f32], temp: f32, out: &mut [f64]) -> bool {
    out.fill(f64::NEG_INFINITY);
    let greedy = temp.is_nan() || temp <= 0.0;
    let mut pos_inf = 0usize;
    let mut first_pos_inf = None;
    for (c, &v) in slice.iter().enumerate() {
        if v == f32::INFINITY {
            pos_inf += 1;
            first_pos_inf.get_or_insert(c);
        }
    }
    if pos_inf > 0 {
        if greedy {
            out[first_pos_inf.unwrap()] = 0.0;
        } else {
            let lp = -(pos_inf as f64).ln();
            for (c, &v) in slice.iter().enumerate() {
                if v == f32::INFINITY {
                    out[c] = lp;
                }
            }
        }
        return true;
    }
    if greedy {
        let mut best = None;
        let mut best_v = f32::NEG_INFINITY;
        for (c, &v) in slice.iter().enumerate() {
            if v.is_finite() && (best.is_none() || v > best_v) {
                best = Some(c);
                best_v = v;
            }
        }
        if let Some(b) = best {
            out[b] = 0.0;
            return true;
        }
        return false;
    }
    if temp == f32::INFINITY {
        let count = slice.iter().filter(|v| v.is_finite()).count();
        if count == 0 {
            return false;
        }
        let lp = -(count as f64).ln();
        for (c, &v) in slice.iter().enumerate() {
            if v.is_finite() {
                out[c] = lp;
            }
        }
        return true;
    }
    let inv_t = 1.0 / f64::from(temp);
    let mut max_s = f64::NEG_INFINITY;
    for &v in slice {
        if v.is_finite() {
            let s = f64::from(v) * inv_t;
            if s > max_s {
                max_s = s;
            }
        }
    }
    if !max_s.is_finite() {
        return false;
    }
    let mut sum = 0.0f64;
    for &v in slice {
        if v.is_finite() {
            sum += (f64::from(v) * inv_t - max_s).exp();
        }
    }
    let lse = max_s + sum.ln();
    for (c, &v) in slice.iter().enumerate() {
        if v.is_finite() {
            out[c] = f64::from(v) * inv_t - lse;
        }
    }
    true
}

/// Lazily extracts a deduplicated best-first tree from row callbacks.
pub fn extract_spec_tree_rows<'a>(
    root: u32,
    cands: &[u32],
    n: usize,
    k: usize,
    cfg: &SpecTreeConfig,
    mut row_scores: impl FnMut(usize, usize) -> Option<&'a [f32]>,
) -> SpecTree {
    let budget = cfg.budget.clamp(1, MAX_TREE_NODES);
    if budget <= 1 || n == 0 || k == 0 || cands.len() < n.saturating_mul(k) {
        return SpecTree::root_only(root);
    }
    let mut tree = SpecTree::root_only(root);
    let mut heap = BinaryHeap::new();
    let mut row_lp = vec![f64::NEG_INFINITY; k];
    if let Some(row) = row_scores(0, 0).filter(|r| r.len() >= k)
        && row_logp(&row[..k], cfg.temp, &mut row_lp)
    {
        for (c, &lp) in row_lp.iter().enumerate() {
            if lp.is_finite() {
                heap.push(Frontier {
                    cum_lp: lp,
                    cond_lp: lp as f32,
                    parent: 0,
                    slot: 0,
                    cand: c,
                });
            }
        }
    }
    while tree.tokens.len() < budget
        && let Some(top) = heap.pop()
    {
        if cfg
            .max_width
            .is_some_and(|w| tree.children[top.parent].len() >= w)
        {
            continue;
        }
        let tok = cands[top.slot * k + top.cand];
        if tree.find_child(top.parent, tok).is_some() {
            continue;
        }
        let idx = tree.tokens.len();
        let depth = tree.depths[top.parent] + 1;
        let mask = tree.ancestor_mask[top.parent] | (1u64 << idx);
        tree.tokens.push(tok);
        tree.parents.push(top.parent as i32);
        tree.depths.push(depth);
        tree.ancestor_mask.push(mask);
        tree.cond_logp.push(top.cond_lp);
        tree.cum_logp.push(top.cum_lp as f32);
        tree.children.push(Vec::new());
        tree.children[top.parent].push(idx);
        if tree.tokens.len() < budget
            && top.slot + 1 < n
            && let Some(row) = row_scores(top.slot + 1, top.cand).filter(|r| r.len() >= k)
            && row_logp(&row[..k], cfg.temp, &mut row_lp)
        {
            for (nc, &clp) in row_lp.iter().enumerate() {
                if clp.is_finite() {
                    heap.push(Frontier {
                        cum_lp: top.cum_lp + clp,
                        cond_lp: clp as f32,
                        parent: idx,
                        slot: top.slot + 1,
                        cand: nc,
                    });
                }
            }
        }
    }
    tree
}

/// Lazily extracts a deduplicated best-first `f64` tree from a lattice.
pub fn extract_spec_tree(
    root: u32,
    cands: &[u32],
    scores: &[f32],
    n: usize,
    k: usize,
    cfg: &SpecTreeConfig,
) -> SpecTree {
    if scores.len() < n.saturating_mul(k).saturating_mul(k) {
        return SpecTree::root_only(root);
    }
    extract_spec_tree_rows(root, cands, n, k, cfg, |slot, pred| {
        let base = (slot * k + pred) * k;
        Some(&scores[base..base + k])
    })
}

/// Accepted root-to-node path and bonus token after verification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TreeVerifyResult {
    /// Strictly increasing accepted node indices starting with 0.
    pub accepted_indices: Vec<usize>,
    /// Accepted drafted tokens along the path excluding root.
    pub accepted_tokens: Vec<u32>,
    /// Bonus token emitted after the last accepted node.
    pub bonus: u32,
}

/// Output of coupled stochastic tree verification.
#[derive(Clone, Debug, PartialEq)]
pub struct SampledTreeVerify {
    /// Accepted path and bonus token.
    pub result: TreeVerifyResult,
    /// Optional per-emitted-token logprobs past `fixed`.
    pub logprobs: Vec<Option<TokenLogprob>>,
}

/// Verifies `tree` greedily against per-node target argmax ids.
pub fn verify_tree_greedy(
    tree: &SpecTree,
    target_ids: &[u32],
) -> Result<TreeVerifyResult, TreeError> {
    tree.validate()?;
    if target_ids.len() != tree.len() {
        return Err(TreeError::Length {
            want: tree.len(),
            got: target_ids.len(),
        });
    }
    let mut accepted_indices = vec![0usize];
    let mut accepted_tokens = Vec::new();
    let mut cur = 0usize;
    loop {
        let next = target_ids[cur];
        if let Some(child) = tree.find_child(cur, next) {
            accepted_indices.push(child);
            accepted_tokens.push(next);
            cur = child;
        } else {
            return Ok(TreeVerifyResult {
                accepted_indices,
                accepted_tokens,
                bonus: next,
            });
        }
    }
}

/// Walks a pre-validated tree against per-node weights and uniforms.
fn verify_tree_weights_unchecked(
    tree: &SpecTree,
    weights: &[Weights],
    units: &[f32],
) -> Result<TreeVerifyResult, TreeError> {
    if weights.len() != tree.len() {
        return Err(TreeError::Length {
            want: tree.len(),
            got: weights.len(),
        });
    }
    if units.len() != tree.len() {
        return Err(TreeError::Length {
            want: tree.len(),
            got: units.len(),
        });
    }
    let bonus_unit = units[tree.len() - 1];
    let mut accepted_indices = vec![0usize];
    let mut accepted_tokens = Vec::new();
    let mut cur = 0usize;
    let mut step = 0usize;
    loop {
        match tree.children[cur].as_slice() {
            [] => {
                return Ok(TreeVerifyResult {
                    accepted_indices,
                    accepted_tokens,
                    bonus: weights[cur].draw(bonus_unit),
                });
            }
            &[child] => {
                let draft = tree.tokens[child];
                if weights[cur].holds(draft, units[step]) {
                    accepted_indices.push(child);
                    accepted_tokens.push(draft);
                    cur = child;
                    step += 1;
                } else {
                    return Ok(TreeVerifyResult {
                        accepted_indices,
                        accepted_tokens,
                        bonus: weights[cur].drawn(draft, bonus_unit).id,
                    });
                }
            }
            _ => {
                let tok = weights[cur].draw(units[step]);
                if let Some(child) = tree.find_child(cur, tok) {
                    accepted_indices.push(child);
                    accepted_tokens.push(tok);
                    cur = child;
                    step += 1;
                } else {
                    return Ok(TreeVerifyResult {
                        accepted_indices,
                        accepted_tokens,
                        bonus: tok,
                    });
                }
            }
        }
    }
}

/// Lossless stochastic tree verification from precomputed node weights.
pub fn verify_tree_weights(
    tree: &SpecTree,
    weights: &[Weights],
    units: &[f32],
) -> Result<TreeVerifyResult, TreeError> {
    tree.validate()?;
    verify_tree_weights_unchecked(tree, weights, units)
}

/// Coupled stochastic tree verification with rules, fixed prefix, and logprobs.
pub fn verify_tree_sampled(
    tree: &SpecTree,
    logits: &mut [f32],
    vocab: usize,
    sampler: &mut Sampler,
    rules: &[Rules],
    fixed: usize,
    top_n: Option<usize>,
) -> Result<SampledTreeVerify, TreeError> {
    tree.validate()?;
    if vocab == 0 {
        return Err(TreeError::Geometry);
    }
    let len = tree.len();
    let want = len.checked_mul(vocab).ok_or(TreeError::Geometry)?;
    if logits.len() != want {
        return Err(TreeError::Length {
            want,
            got: logits.len(),
        });
    }
    if fixed >= len {
        return Err(TreeError::Geometry);
    }
    let mut weights = Vec::with_capacity(len);
    let mut thoughts = vec![None; len];
    thoughts[0] = sampler.think;
    for node in 0..len {
        let depth = usize::from(tree.depths[node]);
        if depth < fixed {
            let &[child] = tree.children[node].as_slice() else {
                return Err(TreeError::Geometry);
            };
            weights.push(Weights::one(tree.tokens[child]));
            thoughts[child] = thoughts[node];
            continue;
        }
        let row = &mut logits[node * vocab..(node + 1) * vocab];
        let (allowed, edits) = match rules.get(node) {
            Some((a, e)) => (Some(a), e.as_slice()),
            None => (None, &[][..]),
        };
        let narrowed = thoughts[node].and_then(|(l, t)| l.narrow(t, allowed, None, &sampler.stop));
        weights.push(sampler.weights(row, narrowed.as_ref().or(allowed), edits));
        for &child in &tree.children[node] {
            thoughts[child] = thoughts[node].map(|(l, t)| (l, l.after(t, tree.tokens[child])));
        }
    }
    let units: Vec<f32> = (0..len).map(|_| sampler.unit()).collect();
    let result = verify_tree_weights_unchecked(tree, &weights, &units)?;
    let logprobs = match top_n {
        Some(n) => result
            .accepted_indices
            .iter()
            .enumerate()
            .skip(fixed)
            .map(|(step, &node)| {
                let token = result
                    .accepted_tokens
                    .get(step)
                    .copied()
                    .unwrap_or(result.bonus);
                let row = &logits[node * vocab..(node + 1) * vocab];
                let (logprob, top) = top_logprobs(row, token, n);
                Some(TokenLogprob {
                    token,
                    logprob,
                    top,
                })
            })
            .collect(),
        None => Vec::new(),
    };
    Ok(SampledTreeVerify { result, logprobs })
}
