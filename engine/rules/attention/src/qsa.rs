//! Qwen Sparse Attention block key preparation and selection.

use tessera_codegen::kept::{self, Dense, Layout};
use tessera_codegen::prelude::*;
use tessera_graph::{Op, Qsa};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored, plain};
use tessera_lower::{
    Arg, Draft, Extent, Home, Kernel, Launch, Read, Shape, Source, Step, T, Term, Tree,
};

/// Sentinel index skipped by listed attention.
const SKIP: u32 = 0xffff_ffffu32;

/// Pools one dimension across `r` rows without overflow or underflow.
#[kernel]
fn qsa_pool(
    #[form(kf)] k: Buf<Dyn>,
    s: u32,
    b0: u32,
    dim: u32,
    r: u32,
    d: u32,
    #[build] kf: &'static dyn Stored,
) -> f32 {
    let mut sum = 0.0f32;
    for o in 0..r {
        sum += k[kept_row(s, b0 + o) as u64 * dim as u64 + d as u64];
    }
    let mut m = sum / r as f32;
    if (m.to_bits() & 0x7f80_0000) == 0x7f80_0000 {
        let mut dmax = 0.0f32;
        let mut bad = 0u32;
        for o in 0..r {
            let v = k[kept_row(s, b0 + o) as u64 * dim as u64 + d as u64];
            if (v.to_bits() & 0x7f80_0000) == 0x7f80_0000 {
                bad = 1;
            }
            dmax = max(dmax, if v < 0.0f32 { -v } else { v });
        }
        if bad == 0 && dmax > 0.0f32 {
            let mut ssum = 0.0f32;
            for o in 0..r {
                ssum += k[kept_row(s, b0 + o) as u64 * dim as u64 + d as u64] / dmax;
            }
            m = clamp(ssum / r as f32, -1.0f32, 1.0f32) * dmax;
        }
    }
    m
}

/// Pools, normalizes and rotates block keys (whole or incremental cache).
#[kernel]
#[allow(clippy::too_many_arguments)]
fn qsa_keys(
    #[form(k_form)] k: Buf<Dyn>,
    #[form(n_form)] kn: Buf<Dyn>,
    slots: Buf<U32>,
    positions: Buf<U32>,
    #[form(b_form)] mut out: BufMut<Dyn>,
    theta: f32,
    eps: f32,
    jobs: u32,
    max_blocks: u32,
    live_keys: u32,
    dim: u32,
    compress: u32,
    rotary: u32,
    #[build] inc: bool,
    #[build] contig: bool,
    #[build] k_form: &'static dyn Stored,
    #[build] n_form: &'static dyn Stored,
    #[build] b_form: &'static dyn Stored,
) {
    let g = gid();
    if g >= jobs {
        return;
    }
    let mut s = 0u32;
    let mut start = 0u32;
    if inc {
        let pos = positions[g as u64];
        let b = pos / compress;
        if b >= max_blocks {
            return;
        }
        start = b * compress;
        s = slots[g as u64];
        for j in (g + 1)..jobs {
            if slots[j as u64] == s && positions[j as u64] / compress == b {
                return;
            }
        }
    } else {
        s = g / max_blocks;
        let b = g % max_blocks;
        if b >= live_keys / compress {
            for d in 0..dim {
                out[g as u64 * dim as u64 + d as u64] = 0.0f32;
            }
            return;
        }
        start = b * compress;
    }
    let row_w = dim / compress;
    let mut max_abs = 0.0f32;
    for d in 0..dim {
        let sum = qsa_pool(k, s, start, dim, compress, d, k_form);
        max_abs = max(max_abs, if sum < 0.0f32 { -sum } else { sum });
    }
    let fin = (max_abs.to_bits() & 0x7f80_0000) != 0x7f80_0000;
    let norm_sc = if fin && (max_abs > 1e10f32 || (max_abs > 0.0f32 && max_abs < 1e-10f32)) {
        max(max_abs, if eps > 0.0f32 { eps * rsqrt(eps) } else { 0.0 })
    } else {
        1.0f32
    };
    let mut sq = 0.0f32;
    for d in 0..dim {
        let u = qsa_pool(k, s, start, dim, compress, d, k_form) / norm_sc;
        sq += u * u;
    }
    let inv = rsqrt(sq / dim as f32 + (eps / norm_sc) / norm_sc);
    let base = if !inc {
        g as u64 * dim as u64
    } else if contig {
        kept_row(s, start) as u64 * row_w as u64
    } else {
        0u64
    };
    let pairs = rotary / 2;
    let fpos = start as f32;
    for j in 0..pairs {
        let j2 = j + pairs;
        let a = qsa_pool(k, s, start, dim, compress, j, k_form) / norm_sc * inv;
        let c = qsa_pool(k, s, start, dim, compress, j2, k_form) / norm_sc * inv;
        let a = a * (1.0f32 + kn[j as u64]);
        let c = c * (1.0f32 + kn[j2 as u64]);
        let ang = fpos * pow(theta, -((2 * j) as f32) / rotary as f32);
        let cs = cos(ang);
        let sn = sin(ang);
        let mut d0 = base + j as u64;
        let mut d1 = base + j2 as u64;
        if inc && !contig {
            d0 = kept_row(s, start + j / row_w) as u64 * row_w as u64 + (j % row_w) as u64;
            d1 = kept_row(s, start + j2 / row_w) as u64 * row_w as u64 + (j2 % row_w) as u64;
        }
        out[d0] = a * cs - c * sn;
        out[d1] = a * sn + c * cs;
    }
    for d in rotary..dim {
        let m = qsa_pool(k, s, start, dim, compress, d, k_form);
        let v = (m / norm_sc) * inv * (1.0f32 + kn[d as u64]);
        let dst = if !inc || contig {
            base + d as u64
        } else {
            kept_row(s, start + d / row_w) as u64 * row_w as u64 + (d % row_w) as u64
        };
        out[dst] = v;
    }
}

/// Scores every visible complete block with ReLU-rectified head dots.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn qsa_score(
    #[form(q_form)] q: Buf<Dyn>,
    #[form(b_form)] bk: Buf<Dyn>,
    slots: Buf<U32>,
    positions: Buf<U32>,
    mut out: BufMut<F32>,
    rows: u32,
    queries: u32,
    max_blocks: u32,
    heads: u32,
    dim: u32,
    compress: u32,
    ragged: u32,
    #[build] cached: bool,
    #[build] contig: bool,
    #[build] q_form: &'static dyn Stored,
    #[build] b_form: &'static dyn Stored,
) {
    if gid() >= rows * max_blocks {
        return;
    }
    let row = gid() / max_blocks;
    let b = gid() % max_blocks;
    let mut slot = row / queries;
    let mut pos = row % queries;
    if ragged == 1 {
        slot = slots[row as u64];
        pos = positions[row as u64];
    }
    if b >= (pos + 1) / compress {
        out[gid() as u64] = f32::NEG_INFINITY;
        return;
    }
    let start = b * compress;
    let row_w = dim / compress;
    let kb = if cached && contig {
        kept_row(slot, start) as u64 * row_w as u64
    } else {
        (slot * max_blocks + b) as u64 * dim as u64
    };
    let mut sum = 0.0f32;
    for h in 0..heads {
        let qh = (row * heads + h) as u64 * dim as u64;
        let mut dot = 0.0f32;
        if cached && !contig {
            for d in 0..dim {
                let idx =
                    kept_row(slot, start + d / row_w) as u64 * row_w as u64 + (d % row_w) as u64;
                dot += q[qh + d as u64] * bk[idx];
            }
        } else {
            for d in 0..dim {
                dot += q[qh + d as u64] * bk[kb + d as u64];
            }
        }
        if dot > 0.0f32 {
            sum += dot;
        }
    }
    out[gid() as u64] = sum;
}

/// Selects top `k` blocks per row, lower index wins.
#[kernel]
fn qsa_top(x: Buf<F32>, mut out: BufMut<U32>, rows: u32, width: u32, k: u32) {
    if gid() >= rows * width {
        return;
    }
    let row = gid() / width;
    let t = gid() % width;
    let at = row as u64 * width as u64;
    let v = x[at + t as u64];
    let mut place = 0u32;
    let mut finite = 0u32;
    for i in 0..width {
        let w = x[at + i as u64];
        if w > f32::NEG_INFINITY {
            finite += 1;
        }
        if w > v || (w == v && i < t) {
            place += 1;
        }
    }
    if v > f32::NEG_INFINITY && place < k {
        out[(row * k + place) as u64] = t;
    }
    if t >= finite && t < k {
        out[(row * k + t) as u64] = width;
    }
}

/// Expands selected blocks into token indices plus the incomplete tail.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn qsa_expand(
    top: Buf<U32>,
    positions: Buf<U32>,
    mut out: BufMut<U32>,
    rows: u32,
    queries: u32,
    picks: u32,
    block_topk: u32,
    compress: u32,
    ragged: u32,
    #[build] all: bool,
) {
    if gid() >= rows * picks {
        return;
    }
    let row = gid() / picks;
    let i = gid() % picks;
    let mut pos = row % queries;
    if ragged == 1 {
        pos = positions[row as u64];
    }
    let complete = (pos + 1) / compress;
    if all || complete <= block_topk {
        out[gid() as u64] = if i <= pos { i } else { SKIP };
        return;
    }
    let block_tokens = block_topk * compress;
    let tail_len = (pos + 1) % compress;
    if i < block_tokens {
        out[gid() as u64] = top[(row * block_topk + i / compress) as u64] * compress + i % compress;
    } else if i < block_tokens + tail_len {
        out[gid() as u64] = complete * compress + (i - block_tokens);
    } else {
        out[gid() as u64] = SKIP;
    }
}

/// Sizes and storage forms for one QSA indexer launch.
#[derive(Clone, Copy, Debug)]
struct Sizes {
    op: Qsa,
    rows: usize,
    rows_ext: Extent,
    seqs: usize,
    queries: usize,
    keys: Extent,
    context: usize,
    kept: &'static dyn Layout,
    heads: usize,
    dim: usize,
    cached: bool,
    /// `[q, k, k_norm, block_cache]` storage forms.
    forms: [&'static dyn Stored; 4],
}

impl Sizes {
    fn r(&self) -> usize {
        self.op.compress as usize
    }
    fn blocks(&self) -> usize {
        self.keys.most() / self.r()
    }
    fn kept_launch(
        &self,
        step: &Step,
        lay: &'static dyn Layout,
        out: Arg,
        extra: &[Arg],
        n: usize,
    ) -> Vec<Launch> {
        let mut args = vec![step.read(0), step.read(1), step.read(2), step.read(3), out];
        args.extend(step.kept_for(lay, true));
        args.extend_from_slice(extra);
        let vals = lay.values(self.seqs, self.context);
        args.extend(vals.into_iter().map(|v| Arg::count(v as usize)));
        vec![Launch {
            args,
            shape: Shape::Line(n),
        }]
    }
}

/// Pass 1: pool, norm and rotate block keys.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "qsa_keys",
    sizes = [self.0.seqs, self.0.blocks(), self.0.dim],
    work = if self.0.cached { self.0.rows * self.0.dim } else { self.0.seqs * self.0.blocks() * self.0.dim * self.0.r() },
    accepts = keys_accepts,
    source = keys_source,
    launches = keys_launches,
)]
struct QsaKeys(Sizes);

fn keys_accepts(k: &QsaKeys, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == k.0.forms[1].name(),
        1 => form.name() == k.0.forms[2].name(),
        2 | 3 if !k.0.cached => true,
        4 if k.0.cached => form.name() == k.0.forms[3].name(),
        _ => !form.narrow(),
    }
}

fn keys_source(k: &QsaKeys) -> Source {
    let (s, [_, kf, nf, bf]) = (&k.0, k.0.forms);
    let contig = s.kept.run(s.context) >= s.r();
    let body = kept::attach(qsa_keys_ir(s.cached, contig, kf, nf, bf), s.kept);
    let m = ["_v2", "_inc_s", "_inc_c"][usize::from(s.cached) * (1 + usize::from(contig))];
    let tag = crate::listed::Sizes::form_suffix(&[kf, nf, bf]);
    Source::named(body, format!("plan_qsa_keys{m}_{}{tag}", s.kept.name()))
}

fn keys_launches(k: &QsaKeys, step: &Step) -> Vec<Launch> {
    let s = &k.0;
    let n = s.seqs * s.blocks();
    let (out, jobs, threads) = if s.cached {
        (step.read(4), Arg::size(s.rows_ext), s.rows)
    } else {
        (step.out(), Arg::count(n), n)
    };
    let ex = [
        Arg::value(&s.op.theta),
        Arg::value(&s.op.eps),
        jobs,
        Arg::count(s.blocks()),
        Arg::size(s.keys),
        Arg::count(s.dim),
        Arg::count(s.r()),
        Arg::count(s.op.rotary as usize),
    ];
    s.kept_launch(step, s.kept, out, &ex, threads)
}

/// Pass 2: score block keys per query row.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "qsa_score",
    sizes = [self.0.rows, self.0.blocks(), self.0.heads, self.0.dim],
    work = self.0.rows * self.0.blocks() * self.0.heads * self.0.dim,
    accepts = score_accepts,
    source = score_source,
    launches = score_launches,
)]
struct QsaScore(Sizes);

fn score_accepts(k: &QsaScore, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == k.0.forms[0].name(),
        1 if k.0.cached => form.name() == k.0.forms[3].name(),
        2 | 3 if !k.0.op.ragged => true,
        4 if k.0.cached => true,
        _ => !form.narrow(),
    }
}

fn score_source(k: &QsaScore) -> Source {
    let (s, [qf, _, _, bf]) = (&k.0, k.0.forms);
    let lay: &dyn Layout = if s.cached { s.kept } else { &Dense };
    let contig = s.kept.run(s.context) >= s.r();
    let body = kept::attach(qsa_score_ir(s.cached, contig, qf, bf), lay);
    let suf = crate::listed::Sizes::form_suffix(&[qf, bf][..1 + usize::from(s.cached)]);
    let name = if s.cached {
        let m = ["s", "c"][usize::from(contig)];
        format!("plan_qsa_score_cached_{}_{m}{suf}", lay.name())
    } else {
        format!("plan_qsa_score_v2{suf}")
    };
    Source::named(body, name)
}

fn score_launches(k: &QsaScore, step: &Step) -> Vec<Launch> {
    let (s, b) = (&k.0, k.0.blocks());
    let lay: &dyn Layout = if s.cached { s.kept } else { &Dense };
    let c = [
        s.rows,
        s.queries,
        b,
        s.heads,
        s.dim,
        s.r(),
        s.op.ragged as usize,
    ];
    s.kept_launch(step, lay, step.out(), &c.map(Arg::count), s.rows * b)
}

/// Pass 3: stable top-k over block scores.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(qsa_top, threads = self.rows * self.width, work = self.rows * self.width * self.width)]
struct QsaTop {
    rows: usize,
    width: usize,
    k: usize,
}

/// Pass 4: expand top blocks and tail, or all tokens.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "qsa_expand",
    sizes = [self.0.rows, self.0.op.picks() as usize],
    work = self.0.rows * self.0.op.picks() as usize,
    accepts = expand_accepts,
    source = expand_source,
    launches = expand_launches,
)]
struct QsaExpand(Sizes, bool);

fn expand_accepts(k: &QsaExpand, input: usize, form: &dyn Stored) -> bool {
    match (k.1, input) {
        (true, 0..=2) => form.name() == k.0.forms[input].name(),
        (true, 3 | 4) | (false, 1) if !k.0.op.ragged => true,
        _ => !form.narrow(),
    }
}

fn expand_source(k: &QsaExpand) -> Source {
    let name = ["plan_qsa_expand", "plan_qsa_all_v2"][usize::from(k.1)];
    Source::named(qsa_expand_ir(k.1), name)
}

fn expand_launches(k: &QsaExpand, step: &Step) -> Vec<Launch> {
    let s = &k.0;
    let (pk, tk) = (
        s.op.picks() as usize,
        (s.op.budget / s.op.compress) as usize,
    );
    let c = [s.rows, s.queries, pk, tk, s.r(), s.op.ragged as usize];
    let r = |i| step.read(if k.1 { 4 } else { i });
    let mut args = vec![r(0), r(1), step.out()];
    args.extend(c.map(Arg::count));
    vec![Launch {
        args,
        shape: Shape::Line(s.rows * pk),
    }]
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    use Read::{Draft as Rd, Kept as Rk, Node as Rn};
    let node = tree.node(at);
    let Term::Op(Op::Qsa(op)) = node.term else {
        return None;
    };
    let [q, k, kn] = [node.args[0], node.args[1], node.args[2]];
    let &[seqs, most, dim] = &tree.node(k).shape[..] else {
        return None;
    };
    let pf = |t| plain(tree.node(t).form);
    let kf = pf(k);
    let mut s = Sizes {
        op,
        rows: 0,
        rows_ext: Extent::Fixed(0),
        seqs,
        queries: 1,
        keys: Extent::Fixed(most),
        context: most,
        kept: &Dense,
        heads: 0,
        dim,
        cached: false,
        forms: [pf(q), kf, pf(kn), F32_FORM],
    };
    let (sl, pos) = if op.ragged {
        let &[rows, heads, _] = &tree.node(q).shape[..] else {
            return None;
        };
        if let Term::Op(Op::Append(ki)) = &tree.node(k).term {
            let (_, l, c) = tree.kept_layout(*ki)?;
            (s.kept, s.context) = (l, c);
        }
        (s.rows, s.rows_ext) = (rows, tree.node(q).extents[0]);
        (s.heads, s.keys) = (heads, tree.node(k).extents[1]);
        (node.args[3], node.args[4])
    } else {
        let &[_, queries, heads, _] = &tree.node(q).shape[..] else {
            return None;
        };
        let ke = tree.node(k).extents[1];
        if ke.runtime() || tree.kept.run(ke.most()) < ke.most() {
            return None;
        }
        let rows = seqs * queries;
        (s.rows, s.rows_ext, s.queries, s.heads) = (rows, Extent::Fixed(rows), queries, heads);
        (q, q)
    };
    let direct_k = matches!(&tree.node(k).term, Term::Op(Op::Append(_)))
        && tree.node(k).args[1] == sl
        && tree.node(k).args[2] == pos
        && matches!(&tree.node(kn).term, Term::Leaf(Home::Weight(_)));
    let r = op.compress as usize;
    let cached_bk = op.block_cache.filter(|&bk| {
        let same = tree
            .kept_layout(bk)
            .is_some_and(|(_, l, c)| l == s.kept && c == s.context);
        direct_k
            && dim.is_multiple_of(r)
            && same
            && s.kept.page().is_none_or(|p| p >= r && p.is_multiple_of(r))
    });
    if cached_bk.is_some() {
        (s.cached, s.forms[3]) = (true, [F32_FORM, BF16_FORM][usize::from(kf.name() != "f32")]);
    }
    let inc = |bk| Draft::new(QsaKeys(s), [Rn(k), Rn(kn), Rn(sl), Rn(pos), Rk(bk)], 1);
    let (b, tk) = (s.blocks(), (s.op.budget / s.op.compress) as usize);
    let out = s.rows * s.op.picks() as usize;
    if b <= tk {
        let mut d: Vec<_> = cached_bk.into_iter().map(inc).collect();
        d.push(Draft::new(QsaExpand(s, true), [q, k, kn, sl, pos], out));
        return Some(d);
    }
    let (prep, sr) = match cached_bk {
        Some(bk) => (inc(bk), vec![Rn(q), Rk(bk), Rn(sl), Rn(pos), Rd(0)]),
        None => (
            Draft::new(QsaKeys(s), [k, kn, k, k], seqs * b * dim),
            vec![Rn(q), Rd(0), Rn(sl), Rn(pos)],
        ),
    };
    let top = QsaTop {
        rows: s.rows,
        width: b,
        k: tk,
    };
    Some(vec![
        prep,
        Draft::new(QsaScore(s), sr, s.rows * b),
        Draft::new(top, [Rd(1)], s.rows * tk),
        Draft::new(QsaExpand(s, false), [Rd(2), Rn(pos)], out),
    ])
}

tessera_lower::rule!("qsa", propose);
