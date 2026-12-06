//! Fused scaled Walsh-Hadamard and axis-0/axis-1 permute-join rules.

use tessera_codegen::prelude::*;
use tessera_graph::{DType, Op, Stage, View};
use tessera_lower::form::{Load as Stored, plain, writable};
use tessera_lower::kernels::Join;
use tessera_lower::{Draft, Extent, Home, Kernel, Needs, Source, T, Term, Tree};

const BLOCK: u32 = 128;

/// 32-lane Walsh-Hadamard transform of four values per lane.
#[kernel]
fn spin_quad(x: f32, y: f32, z: f32, w: f32) -> F32x4 {
    let mut a = (x + y) + (z + w);
    let mut b = (x - y) + (z - w);
    let mut c = (x + y) - (z + w);
    let mut d = (x - y) - (z - w);
    for level in 0..5 {
        let mask = 1u32 << level;
        let up = (lane() & mask) != 0;
        let oa = shfl_xor(a, mask);
        let ob = shfl_xor(b, mask);
        let oc = shfl_xor(c, mask);
        let od = shfl_xor(d, mask);
        a = if up { oa - a } else { a + oa };
        b = if up { ob - b } else { b + ob };
        c = if up { oc - c } else { c + oc };
        d = if up { od - d } else { d + od };
    }
    let sc = rsqrt(128.0);
    F32x4::new(a * sc, b * sc, c * sc, d * sc)
}

/// Values of a block per lane: two or four.
fn per_lane(lanes: usize) -> Option<u32> {
    let per = BLOCK as usize / lanes.max(1);
    (per * lanes == BLOCK as usize && matches!(per, 2 | 4)).then_some(per as u32)
}

/// Rounds `x` to BF16 and widens to F32.
#[kernel]
fn round_bf16(x: f32) -> f32 {
    let b = x.to_bits();
    let rounded = if (b & 0x7fff_ffffu32) > 0x7f80_0000u32 {
        (b & 0xffff_0000u32) | 0x0040_0000u32
    } else {
        (b + 0x7fffu32 + ((b >> 16) & 1u32)) & 0xffff_0000u32
    };
    f32::from_bits(rounded)
}

/// Butterfly exchange across `1 << levels` lanes.
#[kernel]
fn spin_across(v: f32, #[build] levels: u32) -> f32 {
    let mut a = v;
    for level in 0..levels {
        let mask = 1u32 << level;
        let other = shfl_xor(a, mask);
        a = if (lane() & mask) != 0 {
            other - a
        } else {
            a + other
        };
    }
    a
}

/// One SIMD group per block with fused scaling.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn hadamard_scale(
    #[form(x_form)] x: Buf<Dyn>,
    #[form(s_form)] s: Buf<Dyn>,
    #[form(out_form)] mut out: BufMut<Dyn>,
    blocks: u32,
    bpr: u32,
    #[build] lanes: u32,
    #[build] x_form: &'static dyn Stored,
    #[build] s_form: &'static dyn Stored,
    #[build] out_form: &'static dyn Stored,
    #[build] scale_first: bool,
    #[build] round_mid_bf16: bool,
) {
    let block = gid() / lanes;
    if block >= blocks {
        return;
    }
    let at = block as u64 * BLOCK as u64 + lane() as u64 * 4;
    let col = ((block % bpr) * BLOCK + lane() * 4) as u64;
    let v = x.load4(at);
    let sc = s.load4(col);
    if scale_first {
        let mut a = v.x * sc.x;
        let mut b = v.y * sc.y;
        let mut c = v.z * sc.z;
        let mut d = v.w * sc.w;
        if round_mid_bf16 {
            a = round_bf16(a);
            b = round_bf16(b);
            c = round_bf16(c);
            d = round_bf16(d);
        }
        out.store4(at, spin_quad(a, b, c, d));
    } else {
        let t = spin_quad(v.x, v.y, v.z, v.w);
        let mut a = t.x;
        let mut b = t.y;
        let mut c = t.z;
        let mut d = t.w;
        if round_mid_bf16 {
            a = round_bf16(a);
            b = round_bf16(b);
            c = round_bf16(c);
            d = round_bf16(d);
        }
        out.store4(at, F32x4::new(a * sc.x, b * sc.y, c * sc.z, d * sc.w));
    }
}

/// `hadamard_scale` with two values a lane (64-lane wavefronts).
#[kernel]
#[allow(clippy::too_many_arguments)]
fn hadamard_scale_pair(
    #[form(x_form)] x: Buf<Dyn>,
    #[form(s_form)] s: Buf<Dyn>,
    #[form(out_form)] mut out: BufMut<Dyn>,
    blocks: u32,
    bpr: u32,
    #[build] lanes: u32,
    #[build] levels: u32,
    #[build] x_form: &'static dyn Stored,
    #[build] s_form: &'static dyn Stored,
    #[build] out_form: &'static dyn Stored,
    #[build] scale_first: bool,
    #[build] round_mid_bf16: bool,
) {
    let block = gid() / lanes;
    if block >= blocks {
        return;
    }
    let at = block as u64 * BLOCK as u64 + lane() as u64 * 2;
    let col = ((block % bpr) * BLOCK + lane() * 2) as u64;
    let x0 = x[at];
    let x1 = x[at + 1];
    let s0 = s[col];
    let s1 = s[col + 1];
    let inv = rsqrt((2u32 << levels) as f32);
    if scale_first {
        let mut a = x0 * s0;
        let mut b = x1 * s1;
        if round_mid_bf16 {
            a = round_bf16(a);
            b = round_bf16(b);
        }
        out[at] = spin_across(a + b, levels) * inv;
        out[at + 1] = spin_across(a - b, levels) * inv;
    } else {
        let mut a = spin_across(x0 + x1, levels) * inv;
        let mut b = spin_across(x0 - x1, levels) * inv;
        if round_mid_bf16 {
            a = round_bf16(a);
            b = round_bf16(b);
        }
        out[at] = a * s0;
        out[at + 1] = b * s1;
    }
}

/// `blocks` transforms of `BLOCK` values with channel scaling.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    hadamard_scale(
        self.lanes as u32,
        self.x_form,
        self.s_form,
        self.out_form,
        self.pre,
        self.round_mid_bf16
    ),
    name = if self.pre { "scale_hadamard" } else { "hadamard_scale" },
    threads = self.blocks * self.lanes,
    work = self.blocks * BLOCK as usize,
    accepts = hs_accepts,
    emits = hs_emits,
    source = hs_source,
    needs = Needs::lanes(self.lanes),
)]
struct HadamardScale {
    blocks: usize,
    bpr: usize,
    lanes: usize,
    per: u32,
    pre: bool,
    round_mid_bf16: bool,
    x_form: &'static dyn Stored,
    s_form: &'static dyn Stored,
    out_form: &'static dyn Stored,
}

fn hs_accepts(k: &HadamardScale, input: usize, form: &dyn Stored) -> bool {
    [k.x_form.name(), k.s_form.name()]
        .get(input)
        .is_some_and(|&want| form.name() == want)
}

fn hs_emits(k: &HadamardScale, form: &dyn Stored) -> bool {
    form.name() == k.out_form.name()
}

fn hs_source(k: &HadamardScale) -> Source {
    let (lanes, levels) = (k.lanes as u32, k.lanes.trailing_zeros());
    let body = if k.per == 4 {
        hadamard_scale_ir(
            lanes,
            k.x_form,
            k.s_form,
            k.out_form,
            k.pre,
            k.round_mid_bf16,
        )
    } else {
        hadamard_scale_pair_ir(
            lanes,
            levels,
            k.x_form,
            k.s_form,
            k.out_form,
            k.pre,
            k.round_mid_bf16,
        )
    };
    let kind = if k.pre {
        "scale_hadamard"
    } else {
        "hadamard_scale"
    };
    let mid = if k.round_mid_bf16 { "_rbf16" } else { "" };
    let entry = format!(
        "plan_{kind}{mid}_{}_{}_{}",
        k.x_form.name(),
        k.s_form.name(),
        k.out_form.name()
    );
    Source::named(body, entry)
}

fn plain_float(f: &dyn Stored) -> bool {
    matches!(
        f.dtype(),
        DType::F32 | DType::Bf16 | DType::F16 | DType::Fp8
    )
}

fn mid_round_bf16(f: &dyn Stored) -> Option<bool> {
    match f.name() {
        "f32" => Some(false),
        "bf16" => Some(true),
        _ => None,
    }
}

fn build_hs(tree: &Tree, at: T, x: T, s: T, mid: T, pre: bool) -> Option<Draft> {
    let len = tree.elements(at);
    let width = *tree.node(at).shape.last()?;
    if width == 0
        || !width.is_multiple_of(BLOCK as usize)
        || len == 0
        || !len.is_multiple_of(width)
        || tree.elements(x) != len
        || tree.node(s).shape.as_slice() != [width]
    {
        return None;
    }
    let blocks = len / BLOCK as usize;
    let bpr = width / BLOCK as usize;
    let per = per_lane(tree.lanes)?;
    u32::try_from(width).ok()?;
    u32::try_from(blocks).ok()?;
    u32::try_from(bpr).ok()?;
    blocks
        .checked_mul(tree.lanes)
        .and_then(|t| u32::try_from(t).ok())?;
    let round_mid_bf16 = mid_round_bf16(tree.node(mid).form)?;
    let (x_form, s_form, out_form) = (
        plain(tree.node(x).form),
        plain(tree.node(s).form),
        writable(tree.node(at).form),
    );
    if !plain_float(x_form) || !plain_float(s_form) || !plain_float(out_form) {
        return None;
    }
    let kernel = HadamardScale {
        blocks,
        bpr,
        lanes: tree.lanes,
        per,
        pre,
        round_mid_bf16,
        x_form,
        s_form,
        out_form,
    };
    Some(Draft::new(kernel, [x, s], len))
}

fn propose_scale(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    if node.term == Term::Stage(Stage::Mul) {
        let [a, b] = node.args[..] else { return None };
        for (had, s) in [(a, b), (b, a)] {
            if !tree.root(had)
                && tree.node(had).term == Term::Stage(Stage::Hadamard { block: BLOCK })
                && let Some(d) = build_hs(tree, at, tree.node(had).args[0], s, had, false)
            {
                return Some(vec![d]);
            }
        }
        return None;
    }
    if node.term == Term::Stage(Stage::Hadamard { block: BLOCK }) {
        let mid = node.args[0];
        if !tree.root(mid) && tree.node(mid).term == Term::Stage(Stage::Mul) {
            let [a, b] = tree.node(mid).args[..] else {
                return None;
            };
            let map_stage = |t: T| {
                !tree.root(t)
                    && matches!(
                        tree.node(t).term,
                        Term::Stage(Stage::Add | Stage::Mul | Stage::Scale(_) | Stage::Act(_))
                    )
            };
            for (x, s) in [(a, b), (b, a)] {
                if !map_stage(x)
                    && let Some(d) = build_hs(tree, at, x, s, mid, true)
                {
                    return Some(vec![d]);
                }
            }
        }
    }
    None
}

/// Fuses axis-0 or axis-1 permute-concat-permute into one Join.
fn propose_join(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    let Term::Op(Op::View(View::Permute(order))) = &node.term else {
        return None;
    };
    if !matches!(order.as_slice(), [1, 0] | [0, 2, 1]) {
        return None;
    }
    let cat = node.args[0];
    if tree.root(cat)
        || tree.node(cat).term != Term::Op(Op::View(View::Concat))
        || tree.node(cat).args.len() != 2
        || tree.node(cat).form.name() != node.form.name()
    {
        return None;
    }
    let [pa, pb] = [tree.node(cat).args[0], tree.node(cat).args[1]];
    if tree.root(pa)
        || tree.root(pb)
        || !matches!(&tree.node(pa).term, Term::Op(Op::View(View::Permute(o))) if o == order)
        || !matches!(&tree.node(pb).term, Term::Op(Op::View(View::Permute(o))) if o == order)
    {
        return None;
    }
    let (a, b) = (tree.node(pa).args[0], tree.node(pb).args[0]);
    let ok_src = |t: T, p: T| {
        let n = tree.node(t);
        n.form.dtype().is_float()
            && n.form.name() == tree.node(p).form.name()
            && !matches!(
                n.term,
                Term::Leaf(Home::Weight(_) | Home::Part(..)) | Term::Op(Op::Append(_))
            )
    };
    if !ok_src(a, pa) || !ok_src(b, pb) {
        return None;
    }
    let (as_, bs_) = (&tree.node(a).shape, &tree.node(b).shape);
    let (rows, left, right) = match (order.as_slice(), as_.as_slice(), bs_.as_slice()) {
        ([1, 0], [ar, aw], [br, bw]) if aw == bw => {
            (1usize, ar.checked_mul(*aw)?, br.checked_mul(*bw)?)
        }
        ([0, 2, 1], [ao, ar, aw], [bo, br, bw]) if ao == bo && aw == bw => {
            (*ao, ar.checked_mul(*aw)?, br.checked_mul(*bw)?)
        }
        _ => return None,
    };
    let len = tree.elements(at);
    if left.checked_add(right)?.checked_mul(rows)? != len {
        return None;
    }
    let join = Join {
        left,
        right,
        rows: Extent::Fixed(rows),
        a_form: plain(tree.node(a).form),
        b_form: plain(tree.node(b).form),
        out_form: writable(node.form),
    };
    join.fits().then(|| vec![Draft::new(join, [a, b], len)])
}

tessera_lower::rule!("hadamard_scale", propose_scale);
tessera_lower::rule!("permute_join", propose_join);
