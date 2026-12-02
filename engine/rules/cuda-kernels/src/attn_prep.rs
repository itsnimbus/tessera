//! Fused CUDA attention prep, KV scatter, and gated multiply.

use tessera_device::cuda_rule;
use tessera_graph::{Act, DType, Op, Order, Pairs, Stage, View};
use tessera_lower::form::Load as Stored;
use tessera_lower::kept::Layout;
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Draft, Home, Kernel, Launch, Load, Ops, Shape, Step, T, Term, Tree, load_key,
};

mod base {
    use super::*;

    tessera_lower::kernel_base! {
        abstract {}
        concrete {
            nr_threads: AP_NR_THREADS = 128;
            nr_min_groups: AP_NR_MIN_GROUPS = 4;
            vec_threads: AP_VEC_THREADS = 256;
        }
    }

    const fn required(_: &Port) -> &'static [&'static str] {
        &["nr_threads", "nr_min_groups", "vec_threads"]
    }

    pub fn check(tree: &Tree, at: T, port: &'static Port) -> Option<Result<Vec<Draft>, String>> {
        propose_norm_rope(tree, at, port).map(Ok)
    }
}

tessera_lower::kernel_module! {
    file = "attn_prep.cu",
    base = base,
    rule = "cuda_norm_rope",
}

fn ap_tune(port: &'static base::Port, tree: &Tree, rows: usize) -> base::Tune {
    port.tune(
        &tree.knobs,
        &Target {
            rows: rows as u64,
            chip: &tree.chip,
        },
    )
}

#[rustfmt::skip]
const NORM_ROPE_ENTRIES: [[&str; 2]; 8] = [
    ["cuda_norm_rope_c1_ff_f32", "cuda_norm_rope_c1_ff_bf16"], ["cuda_norm_rope_c1_fb_f32", "cuda_norm_rope_c1_fb_bf16"],
    ["cuda_norm_rope_c1_bf_f32", "cuda_norm_rope_c1_bf_bf16"], ["cuda_norm_rope_c1_bb_f32", "cuda_norm_rope_c1_bb_bf16"],
    ["cuda_norm_rope_c2_ff_f32", "cuda_norm_rope_c2_ff_bf16"], ["cuda_norm_rope_c2_fb_f32", "cuda_norm_rope_c2_fb_bf16"],
    ["cuda_norm_rope_c2_bf_f32", "cuda_norm_rope_c2_bf_bf16"], ["cuda_norm_rope_c2_bb_f32", "cuda_norm_rope_c2_bb_bf16"],
];

#[rustfmt::skip]
const NORM_ROPE_SCAT_ENTRIES: [[&str; 3]; 8] = [
    ["cuda_norm_rope_scat_c1_ff_f32", "cuda_norm_rope_scat_c1_ff_bf16", "cuda_norm_rope_scat_c1_ff_fp8"],
    ["cuda_norm_rope_scat_c1_fb_f32", "cuda_norm_rope_scat_c1_fb_bf16", "cuda_norm_rope_scat_c1_fb_fp8"],
    ["cuda_norm_rope_scat_c1_bf_f32", "cuda_norm_rope_scat_c1_bf_bf16", "cuda_norm_rope_scat_c1_bf_fp8"],
    ["cuda_norm_rope_scat_c1_bb_f32", "cuda_norm_rope_scat_c1_bb_bf16", "cuda_norm_rope_scat_c1_bb_fp8"],
    ["cuda_norm_rope_scat_c2_ff_f32", "cuda_norm_rope_scat_c2_ff_bf16", "cuda_norm_rope_scat_c2_ff_fp8"],
    ["cuda_norm_rope_scat_c2_fb_f32", "cuda_norm_rope_scat_c2_fb_bf16", "cuda_norm_rope_scat_c2_fb_fp8"],
    ["cuda_norm_rope_scat_c2_bf_f32", "cuda_norm_rope_scat_c2_bf_bf16", "cuda_norm_rope_scat_c2_bf_fp8"],
    ["cuda_norm_rope_scat_c2_bb_f32", "cuda_norm_rope_scat_c2_bb_bf16", "cuda_norm_rope_scat_c2_bb_fp8"],
];

#[rustfmt::skip]
const SLICE_SCAT_ENTRIES: [[&str; 3]; 2] = [
    ["cuda_slice_scat_f32_f32", "cuda_slice_scat_f32_bf16", "cuda_slice_scat_f32_fp8"],
    ["cuda_slice_scat_bf16_f32", "cuda_slice_scat_bf16_bf16", "cuda_slice_scat_bf16_fp8"],
];

#[rustfmt::skip]
const GATE_MUL_ENTRIES: [&str; 8] = [
    "cuda_strided_gate_mul_fff", "cuda_strided_gate_mul_ffb", "cuda_strided_gate_mul_fbf", "cuda_strided_gate_mul_fbb",
    "cuda_strided_gate_mul_bff", "cuda_strided_gate_mul_bfb", "cuda_strided_gate_mul_bbf", "cuda_strided_gate_mul_bbb",
];

fn fmt_code(form: &dyn Stored, allow_fp8: bool) -> Option<u8> {
    match form.name() {
        "f32" => Some(0),
        "bf16" => Some(1),
        "fp8" if allow_fp8 => Some(2),
        _ => None,
    }
}

fn fmt_matches(code: u8, form: &dyn Stored) -> bool {
    matches!((code, form.name()), (0, "f32") | (1, "bf16") | (2, "fp8"))
}

fn fmt_bytes(code: u8) -> usize {
    [4, 2, 1][usize::from(code.min(2))]
}

fn kept_params(layout: &'static dyn Layout, slots: usize, context: usize) -> Option<[u32; 4]> {
    match layout.name() {
        "dense" => Some([0, u32::try_from(context).ok()?, 0, 0]),
        "ring" if context > 0 => Some([1, u32::try_from(context).ok()?, 0, 0]),
        "interleaved" => Some([3, u32::try_from(slots).ok()?, 0, 0]),
        n if n.starts_with("paged") => {
            let page = layout.page()?;
            if page == 0 || !page.is_power_of_two() {
                return None;
            }
            Some([
                2,
                u32::try_from(context.div_ceil(page)).ok()?,
                page.trailing_zeros(),
                u32::try_from(page - 1).ok()?,
            ])
        }
        _ => None,
    }
}

fn peel_reshapes(tree: &Tree, mut t: T) -> T {
    while !tree.root(t) && matches!(tree.node(t).term, Term::Op(Op::View(View::Reshape(_)))) {
        t = tree.node(t).args[0];
    }
    t
}

fn is_plain_activation(tree: &Tree, t: T) -> bool {
    let n = tree.node(t);
    fmt_code(n.form, false).is_some()
        && !matches!(
            n.term,
            Term::Leaf(Home::Weight(_) | Home::Part(..)) | Term::Op(Op::Append(_))
        )
}

fn peel_last_slice(tree: &Tree, t: T) -> Option<(T, usize, usize, usize)> {
    let cur = peel_reshapes(tree, t);
    if tree.root(cur) {
        return None;
    }
    let node = tree.node(cur);
    let Term::Op(Op::View(View::Slice { axis, start, .. })) = &node.term else {
        return None;
    };
    let parent = node.args[0];
    let pnode = tree.node(parent);
    if *axis as usize + 1 != pnode.shape.len() || !is_plain_activation(tree, parent) {
        return None;
    }
    let off = start.value(&tree.g.dims, &|n| tree.size(n))? as usize;
    Some((parent, *pnode.shape.last()?, off, *node.shape.last()?))
}

fn peel_head_slice(
    tree: &Tree,
    x_in: T,
    rows: usize,
    heads: usize,
    head_dim: usize,
) -> Option<(T, usize, usize, usize)> {
    let expected = rows.checked_mul(heads)?.checked_mul(head_dim)?;
    if let Some((parent, stride, off, width)) = peel_last_slice(tree, x_in) {
        let src = peel_reshapes(tree, parent);
        if !is_plain_activation(tree, src) {
            return None;
        }
        let sliced = peel_reshapes(tree, x_in);
        if width == head_dim && tree.elements(sliced) == expected {
            let row_stride = heads.checked_mul(stride)?;
            if tree.elements(src) == rows.checked_mul(row_stride)? {
                return Some((src, row_stride, stride, off));
            }
        }
        if width == heads.checked_mul(head_dim)?
            && tree.elements(sliced) == expected
            && tree.elements(src) == rows.checked_mul(stride)?
        {
            return Some((src, stride, head_dim, off));
        }
    }
    let src = peel_reshapes(tree, x_in);
    if !is_plain_activation(tree, src) || tree.elements(src) != expected {
        return None;
    }
    Some((src, heads.checked_mul(head_dim)?, head_dim, 0))
}

/// Matches `r + r * gain` or `r * gain` over RMS.
fn match_rms_gain(tree: &Tree, at: T, head_dim: usize) -> Option<(T, T, f32, bool)> {
    let cur = peel_reshapes(tree, at);
    let node = tree.node(cur);
    match &node.term {
        Term::Stage(Stage::Add) => {
            let [a, b] = node.args.as_slice() else {
                return None;
            };
            for &(r, m) in &[(*a, *b), (*b, *a)] {
                let r_base = peel_reshapes(tree, r);
                let Term::Stage(Stage::Rms { eps }) = tree.node(r_base).term else {
                    continue;
                };
                let [x] = tree.node(r_base).args.as_slice() else {
                    continue;
                };
                let m_node = tree.node(m);
                if tree.root(m) || m_node.term != Term::Stage(Stage::Mul) {
                    continue;
                }
                let [u, v] = m_node.args.as_slice() else {
                    continue;
                };
                let gain = if peel_reshapes(tree, *u) == r_base && tree.elements(*v) == head_dim {
                    peel_reshapes(tree, *v)
                } else if peel_reshapes(tree, *v) == r_base && tree.elements(*u) == head_dim {
                    peel_reshapes(tree, *u)
                } else {
                    continue;
                };
                if *tree.node(*x).shape.last()? == head_dim {
                    return Some((*x, gain, eps, true));
                }
            }
            None
        }
        Term::Stage(Stage::Mul) => {
            let [u, v] = node.args.as_slice() else {
                return None;
            };
            for &(r, gain) in &[(*u, *v), (*v, *u)] {
                if tree.elements(gain) != head_dim {
                    continue;
                }
                let r_base = peel_reshapes(tree, r);
                let Term::Stage(Stage::Rms { eps }) = tree.node(r_base).term else {
                    continue;
                };
                let [x] = tree.node(r_base).args.as_slice() else {
                    continue;
                };
                if *tree.node(*x).shape.last()? == head_dim {
                    return Some((*x, peel_reshapes(tree, gain), eps, false));
                }
            }
            None
        }
        _ => None,
    }
}

#[derive(Clone, Copy, Debug)]
struct NrSpec {
    rows: usize,
    heads: usize,
    head_dim: usize,
    in_row_stride: usize,
    in_head_stride: usize,
    in_off: usize,
    rot_off: usize,
    rope_w: usize,
    turned: usize,
    flags: u32,
    eps: f32,
    theta: f32,
    x_fmt: u8,
    w_fmt: u8,
    out_fmt: u8,
}

impl NrSpec {
    fn warps(self) -> usize {
        (self.rows * self.heads).clamp(1, 4)
    }

    fn grid(self) -> Shape {
        let wpb = self.warps();
        Shape::Grid {
            across: (self.rows * self.heads).div_ceil(wpb),
            down: 1,
            threads: wpb * 32,
        }
    }

    fn entry_idx(self) -> usize {
        usize::from(self.head_dim > 128) * 4 + usize::from(self.x_fmt) * 2 + usize::from(self.w_fmt)
    }

    fn key(self) -> impl std::hash::Hash {
        (
            (
                self.rows,
                self.heads,
                self.head_dim,
                self.in_row_stride,
                self.in_head_stride,
            ),
            (
                self.in_off,
                self.rot_off,
                self.rope_w,
                self.turned,
                self.flags,
            ),
            (
                self.eps.to_bits(),
                self.theta.to_bits(),
                self.x_fmt,
                self.w_fmt,
                self.out_fmt,
            ),
        )
    }

    fn scalar_args(self) -> [Arg; 13] {
        [
            Arg::count(self.rows),
            Arg::count(self.heads),
            Arg::count(self.head_dim),
            Arg::count(self.in_row_stride),
            Arg::count(self.in_head_stride),
            Arg::count(self.in_off),
            Arg::count(self.rot_off),
            Arg::count(self.rope_w),
            Arg::count(self.turned),
            Arg::count(self.flags as usize),
            Arg::value(&self.eps),
            Arg::value(&self.theta),
            Arg::value(&((-2.0 * (self.theta as f64).ln() / self.rope_w as f64) as f32)),
        ]
    }

    fn load(self, scatter: bool) -> Option<Load> {
        let elems = self.rows * self.heads * self.head_dim;
        let idx_bytes = if scatter { 8 } else { 4 };
        Some(Load {
            threads: self.rows * self.heads * 32,
            group: self.warps() * 32,
            trips: if self.head_dim > 128 { 2.0 } else { 1.0 },
            trip: Ops {
                float: 12.0,
                int: if scatter { 8.0 } else { 6.0 },
                loads: 2.0,
                width: (fmt_bytes(self.x_fmt) * 4) as f64,
                ..Ops::default()
            },
            reads: vec![
                (elems * fmt_bytes(self.x_fmt)) as f64,
                (self.head_dim * fmt_bytes(self.w_fmt)) as f64,
                (self.rows * idx_bytes) as f64,
            ],
            written: (elems * fmt_bytes(self.out_fmt)) as f64,
            flight: 32.0,
            ..Load::default()
        })
    }
}

fn match_norm_rope(tree: &Tree, at: T, out_fmt: u8) -> Option<(NrSpec, [T; 3])> {
    let node = tree.node(at);
    let (normed, pos, rot_off, rope_w, theta, pairs, turned) = match &node.term {
        Term::Op(Op::View(View::Concat)) => {
            let [a, b] = node.args.as_slice() else {
                return None;
            };
            let is_rope = |t: T| {
                !tree.root(t) && matches!(tree.node(t).term, Term::Stage(Stage::Rope { .. }))
            };
            let (plain_t, rope_t, rope_first) = match (is_rope(*a), is_rope(*b)) {
                (true, false) => (*b, *a, true),
                (false, true) => (*a, *b, false),
                _ => return None,
            };
            let Term::Stage(Stage::Rope {
                theta,
                pairs,
                turned,
            }) = tree.node(rope_t).term
            else {
                return None;
            };
            let [rot_in, pos] = tree.node(rope_t).args.as_slice() else {
                return None;
            };
            let (r_parent, r_stride, r_off, r_w) = peel_last_slice(tree, *rot_in)?;
            let (p_parent, p_stride, p_off, p_w) = peel_last_slice(tree, plain_t)?;
            if peel_reshapes(tree, r_parent) != peel_reshapes(tree, p_parent)
                || r_stride != p_stride
                || r_w + p_w != r_stride
                || node.shape != tree.node(r_parent).shape
            {
                return None;
            }
            let ok = if rope_first {
                r_off == 0 && p_off == r_w
            } else {
                p_off == 0 && r_off == p_w
            };
            if !ok {
                return None;
            }
            let t_pairs = turned.unwrap_or((r_w / 2) as u32) as usize;
            (r_parent, *pos, r_off, r_w, theta, pairs, t_pairs)
        }
        Term::Stage(Stage::Rope {
            theta,
            pairs,
            turned,
        }) => {
            let [normed, pos] = node.args.as_slice() else {
                return None;
            };
            let w = *node.shape.last()?;
            let t_pairs = turned.unwrap_or((w / 2) as u32) as usize;
            (*normed, *pos, 0, w, *theta, *pairs, t_pairs)
        }
        _ => return None,
    };

    if tree.node(pos).form.dtype() != DType::U32 {
        return None;
    }
    if !theta.is_finite() || theta < 1.0 {
        return None;
    }
    let rot_fmt = fmt_code(node.form, false)?;
    let norm_fmt = fmt_code(tree.node(normed).form, false)?;
    if let Term::Op(Op::View(View::Concat)) = &node.term {
        for &arg in &node.args {
            if fmt_code(tree.node(arg).form, false) != Some(rot_fmt) {
                return None;
            }
        }
    }
    let head_dim = *node.shape.last()?;
    if !(32..=256).contains(&head_dim) || !head_dim.is_multiple_of(4) {
        return None;
    }
    if rope_w < 8
        || !rope_w.is_multiple_of(4)
        || !rot_off.is_multiple_of(4)
        || rot_off + rope_w > head_dim
    {
        return None;
    }
    let rows = tree.elements(pos);
    let total = tree.elements(at);
    if rows == 0 || !total.is_multiple_of(rows * head_dim) {
        return None;
    }
    let heads = total / (rows * head_dim);
    if heads == 0 {
        return None;
    }
    let adjacent = pairs == Pairs::Adjacent;
    if !adjacent {
        let half = rope_w / 2;
        let full256 = head_dim > 128 && rope_w == 256 && rot_off == 0;
        let in_chunk = matches!(half, 4 | 8 | 16 | 32 | 64)
            && rot_off.is_multiple_of(rope_w)
            && (rot_off % 128) + rope_w <= 128;
        if !full256 && !in_chunk {
            return None;
        }
    }

    let (x_in, gain, eps, plus_one) = match_rms_gain(tree, normed, head_dim)?;
    let (x_src, in_row_stride, in_head_stride, in_off) =
        peel_head_slice(tree, x_in, rows, heads, head_dim)?;
    if !in_row_stride.is_multiple_of(4)
        || !in_head_stride.is_multiple_of(4)
        || !in_off.is_multiple_of(4)
    {
        return None;
    }
    let x_fmt = fmt_code(tree.node(x_src).form, false)?;
    let w_fmt = fmt_code(tree.node(gain).form, false)?;
    // Guard all u32 kernel scalar parameters and grid index bounds.
    let total_heads = rows.checked_mul(heads)?;
    if total_heads > (u32::MAX - 128) as usize {
        return None;
    }
    u32::try_from(in_row_stride).ok()?;
    u32::try_from(in_head_stride).ok()?;
    u32::try_from(in_off).ok()?;
    u32::try_from(turned).ok()?;

    let norm_bf16 = norm_fmt == 1;
    let rope_bf16 = rot_fmt == 1 && out_fmt != 1;
    let flags = u32::from(plus_one)
        | (u32::from(adjacent) << 1)
        | (u32::from(norm_bf16) << 2)
        | (u32::from(rope_bf16) << 3);

    let spec = NrSpec {
        rows,
        heads,
        head_dim,
        in_row_stride,
        in_head_stride,
        in_off,
        rot_off,
        rope_w,
        turned,
        flags,
        eps,
        theta,
        x_fmt,
        w_fmt,
        out_fmt,
    };
    Some((spec, [x_src, gain, pos]))
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_norm_rope",
    sizes = [self.spec.rows, self.spec.heads, self.spec.head_dim, self.spec.rope_w],
    work = self.spec.rows * self.spec.heads * self.spec.head_dim,
    accepts = nr_accepts,
    emits = nr_emits,
    needs = PORT.module.needs(0, self.spec.warps() * 32),
    order = Order::PerConfig,
    source = PORT.source(self.tune, NORM_ROPE_ENTRIES[self.spec.entry_idx()][usize::from(self.spec.out_fmt)]),
    launches = nr_launches,
    shape = self.spec.grid(),
    load = self.spec.load(false),
    load_key = load_key((self.spec.key(), self.tune)),
    unproven,
)]
struct CudaNormRope {
    spec: NrSpec,
    tune: base::Tune,
}

fn nr_accepts(k: &CudaNormRope, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => fmt_matches(k.spec.x_fmt, form),
        1 => fmt_matches(k.spec.w_fmt, form),
        2 => !form.narrow(),
        _ => false,
    }
}

fn nr_emits(k: &CudaNormRope, form: &dyn Stored) -> bool {
    fmt_matches(k.spec.out_fmt, form)
}

fn nr_launches(k: &CudaNormRope, step: &Step) -> Vec<Launch> {
    let mut args = vec![step.read(0), step.read(1), step.read(2), step.out()];
    args.extend(k.spec.scalar_args());
    vec![Launch {
        args,
        shape: k.spec.grid(),
    }]
}

fn propose_norm_rope(tree: &Tree, at: T, port: &'static base::Port) -> Option<Vec<Draft>> {
    let out_fmt = fmt_code(tree.node(at).form, false)?;
    let (spec, reads) = match_norm_rope(tree, at, out_fmt)?;
    let out = spec.rows * spec.heads * spec.head_dim;
    let tune = ap_tune(port, tree, spec.rows);
    Some(vec![Draft::new(CudaNormRope { spec, tune }, reads, out)])
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_norm_rope_scatter",
    sizes = [self.spec.rows, self.spec.heads, self.spec.head_dim, self.spec.rope_w],
    work = self.spec.rows * self.spec.heads * self.spec.head_dim,
    accepts = nrs_accepts,
    emits = nrs_emits,
    needs = PORT.module.needs(0, self.spec.warps() * 32),
    order = Order::PerConfig,
    source = PORT.source(self.tune, NORM_ROPE_SCAT_ENTRIES[self.spec.entry_idx()][usize::from(self.spec.out_fmt)]),
    launches = nrs_launches,
    shape = self.spec.grid(),
    load = self.spec.load(true),
    load_key = load_key((self.spec.key(), self.kept.name(), self.kept_cfg, self.tune)),
    unproven,
)]
struct CudaNormRopeScatter {
    spec: NrSpec,
    kept: &'static dyn Layout,
    sparse: bool,
    kept_cfg: [u32; 4],
    tune: base::Tune,
}

fn nrs_accepts(k: &CudaNormRopeScatter, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => fmt_matches(k.spec.x_fmt, form),
        1 => fmt_matches(k.spec.w_fmt, form),
        2 | 3 => !form.narrow(),
        _ => false,
    }
}

fn nrs_emits(k: &CudaNormRopeScatter, form: &dyn Stored) -> bool {
    fmt_matches(k.spec.out_fmt, form)
}

fn nrs_launches(k: &CudaNormRopeScatter, step: &Step) -> Vec<Launch> {
    let table = step
        .kept_for(k.kept, !k.sparse)
        .unwrap_or_else(|| step.read(3));
    let mut args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.read(3),
        table,
        step.out(),
    ];
    args.extend(k.spec.scalar_args());
    args.extend(k.kept_cfg.map(|v| Arg::count(v as usize)));
    vec![Launch {
        args,
        shape: k.spec.grid(),
    }]
}

fn propose_norm_rope_scatter(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    let Term::Op(Op::Append(index)) = node.term else {
        return None;
    };
    let (_, kept, context) = tree.kept_layout(index)?;
    let [raw_src, slots, positions] = node.args[..] else {
        return None;
    };
    if tree.node(slots).form.dtype() != DType::U32
        || tree.node(positions).form.dtype() != DType::U32
    {
        return None;
    }
    let out_fmt = fmt_code(node.form, true)?;
    let rot_root = peel_reshapes(tree, raw_src);
    if tree.root(rot_root) || tree.node(raw_src).form.name() != tree.node(rot_root).form.name() {
        return None;
    }
    let (spec, [x_src, gain, pos]) = match_norm_rope(tree, rot_root, out_fmt)?;
    if pos != positions || tree.elements(slots) != spec.rows {
        return None;
    }
    let total_width: usize = node.shape[2..].iter().product();
    if total_width != spec.heads * spec.head_dim {
        return None;
    }
    let kept_cfg = kept_params(kept, node.shape[0], context)?;
    let k = CudaNormRopeScatter {
        spec,
        kept,
        sparse: tree.is_sparse_kept(index),
        kept_cfg,
        tune: ap_tune(&PORT, tree, spec.rows),
    };
    let out = spec.rows * total_width;
    Some(vec![Draft::new(k, [x_src, gain, positions, slots], out)])
}

fn vec4_threads(quads: usize) -> usize {
    quads.next_multiple_of(32).clamp(32, 256)
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_slice_scatter",
    sizes = [self.rows, self.width, self.in_stride, self.in_off],
    work = self.rows * self.width,
    accepts = ss_accepts,
    emits = ss_emits,
    needs = PORT.module.needs(0, vec4_threads(self.rows * (self.width / 4))),
    order = Order::PerConfig,
    source = PORT.source(self.tune, SLICE_SCAT_ENTRIES[usize::from(self.x_fmt)][usize::from(self.out_fmt)]),
    launches = ss_launches,
    shape = Shape::Grid {
        across: (self.rows * (self.width / 4)).div_ceil(vec4_threads(self.rows * (self.width / 4))),
        down: 1,
        threads: vec4_threads(self.rows * (self.width / 4)),
    },
    load = ss_load,
    load_key = load_key((
        self.rows, self.width, self.in_stride, self.in_off,
        self.kept.name(), self.kept_cfg, (self.x_fmt, self.out_fmt), self.tune,
    )),
    unproven,
)]
struct CudaSliceScatter {
    rows: usize,
    width: usize,
    in_stride: usize,
    in_off: usize,
    kept: &'static dyn Layout,
    sparse: bool,
    kept_cfg: [u32; 4],
    x_fmt: u8,
    out_fmt: u8,
    tune: base::Tune,
}

fn ss_accepts(k: &CudaSliceScatter, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => fmt_matches(k.x_fmt, form),
        1 | 2 => !form.narrow(),
        _ => false,
    }
}

fn ss_emits(k: &CudaSliceScatter, form: &dyn Stored) -> bool {
    fmt_matches(k.out_fmt, form)
}

fn ss_launches(k: &CudaSliceScatter, step: &Step) -> Vec<Launch> {
    let total = k.rows * (k.width / 4);
    let threads = vec4_threads(total);
    let table = step
        .kept_for(k.kept, !k.sparse)
        .unwrap_or_else(|| step.read(1));
    let mut args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        table,
        step.out(),
        Arg::count(k.rows),
        Arg::count(k.width),
        Arg::count(k.in_stride),
        Arg::count(k.in_off),
    ];
    args.extend(k.kept_cfg.map(|v| Arg::count(v as usize)));
    vec![Launch {
        args,
        shape: Shape::Grid {
            across: total.div_ceil(threads),
            down: 1,
            threads,
        },
    }]
}

fn ss_load(k: &CudaSliceScatter, _: usize) -> Option<Load> {
    let elems = k.rows * k.width;
    let total = k.rows * (k.width / 4);
    Some(Load {
        threads: total,
        group: vec4_threads(total),
        trips: 1.0,
        trip: Ops {
            int: 6.0,
            loads: 1.0,
            width: (fmt_bytes(k.x_fmt) * 4) as f64,
            ..Ops::default()
        },
        reads: vec![(elems * fmt_bytes(k.x_fmt)) as f64, (k.rows * 8) as f64],
        written: (elems * fmt_bytes(k.out_fmt)) as f64,
        flight: 32.0,
        ..Load::default()
    })
}

fn propose_slice_scatter(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    let Term::Op(Op::Append(index)) = node.term else {
        return None;
    };
    let (_, kept, context) = tree.kept_layout(index)?;
    let [raw_src, slots, positions] = node.args[..] else {
        return None;
    };
    if tree.node(slots).form.dtype() != DType::U32
        || tree.node(positions).form.dtype() != DType::U32
    {
        return None;
    }
    let out_fmt = fmt_code(node.form, true)?;
    let (parent, in_stride, in_off, width) = peel_last_slice(tree, raw_src)?;
    let total_width: usize = node.shape[2..].iter().product();
    if width != total_width
        || width == 0
        || !width.is_multiple_of(4)
        || !in_stride.is_multiple_of(4)
        || !in_off.is_multiple_of(4)
        || (in_stride == width && in_off == 0)
    {
        return None;
    }
    let rows = tree.elements(slots);
    if rows == 0
        || tree.elements(positions) != rows
        || tree.elements(raw_src) != rows.checked_mul(width)?
    {
        return None;
    }
    let src = peel_reshapes(tree, parent);
    if !is_plain_activation(tree, src) || tree.elements(src) != rows.checked_mul(in_stride)? {
        return None;
    }
    let x_fmt = fmt_code(tree.node(src).form, false)?;
    let kept_cfg = kept_params(kept, node.shape[0], context)?;
    let total_quads = rows.checked_mul(width / 4)?;
    if total_quads > (u32::MAX - 256) as usize {
        return None;
    }
    u32::try_from(rows).ok()?;
    u32::try_from(width).ok()?;
    u32::try_from(in_stride).ok()?;
    u32::try_from(in_off).ok()?;

    let k = CudaSliceScatter {
        rows,
        width,
        in_stride,
        in_off,
        kept,
        sparse: tree.is_sparse_kept(index),
        kept_cfg,
        x_fmt,
        out_fmt,
        tune: ap_tune(&PORT, tree, rows),
    };
    Some(vec![Draft::new(k, [src, slots, positions], rows * width)])
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_strided_gate_mul",
    sizes = [self.rows, self.width, self.in_stride, self.in_off],
    work = self.rows * self.width,
    accepts = gm_accepts,
    emits = gm_emits,
    needs = PORT.module.needs(0, vec4_threads(self.rows * (self.width / 4))),
    order = Order::PerConfig,
    source = PORT.source(self.tune, GATE_MUL_ENTRIES[usize::from(self.o_fmt) * 4 + usize::from(self.g_fmt) * 2 + usize::from(self.y_fmt)]),
    launches = gm_launches,
    shape = Shape::Grid {
        across: (self.rows * (self.width / 4)).div_ceil(vec4_threads(self.rows * (self.width / 4))),
        down: 1,
        threads: vec4_threads(self.rows * (self.width / 4)),
    },
    load = gm_load,
    load_key = load_key((
        self.rows, self.width, self.in_stride, self.in_off, self.act_kind,
        (self.o_fmt, self.g_fmt, self.y_fmt), self.tune,
    )),
    unproven,
)]
struct CudaStridedGateMul {
    rows: usize,
    width: usize,
    in_stride: usize,
    in_off: usize,
    act_kind: u32,
    o_fmt: u8,
    g_fmt: u8,
    y_fmt: u8,
    tune: base::Tune,
}

fn gm_accepts(k: &CudaStridedGateMul, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => fmt_matches(k.o_fmt, form),
        1 => fmt_matches(k.g_fmt, form),
        _ => false,
    }
}

fn gm_emits(k: &CudaStridedGateMul, form: &dyn Stored) -> bool {
    fmt_matches(k.y_fmt, form)
}

fn gm_launches(k: &CudaStridedGateMul, step: &Step) -> Vec<Launch> {
    let total = k.rows * (k.width / 4);
    let threads = vec4_threads(total);
    vec![Launch {
        args: vec![
            step.read(0),
            step.read(1),
            step.out(),
            Arg::count(k.rows),
            Arg::count(k.width),
            Arg::count(k.in_stride),
            Arg::count(k.in_off),
            Arg::count(k.act_kind as usize),
        ],
        shape: Shape::Grid {
            across: total.div_ceil(threads),
            down: 1,
            threads,
        },
    }]
}

fn gm_load(k: &CudaStridedGateMul, _: usize) -> Option<Load> {
    let elems = k.rows * k.width;
    let total = k.rows * (k.width / 4);
    Some(Load {
        threads: total,
        group: vec4_threads(total),
        trips: 1.0,
        trip: Ops {
            float: 8.0,
            int: 4.0,
            loads: 2.0,
            width: ((fmt_bytes(k.o_fmt) + fmt_bytes(k.g_fmt)) * 2) as f64,
            ..Ops::default()
        },
        reads: vec![
            (elems * fmt_bytes(k.o_fmt)) as f64,
            (elems * fmt_bytes(k.g_fmt)) as f64,
        ],
        written: (elems * fmt_bytes(k.y_fmt)) as f64,
        flight: 32.0,
        ..Load::default()
    })
}

fn propose_strided_gate_mul(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    if node.term != Term::Stage(Stage::Mul) {
        return None;
    }
    let y_fmt = fmt_code(node.form, false)?;
    let [a, b] = node.args.as_slice() else {
        return None;
    };
    let total = tree.elements(at);
    if total == 0 {
        return None;
    }
    for &(out_t, gate_t) in &[(*a, *b), (*b, *a)] {
        if tree.elements(out_t) != total || tree.elements(gate_t) != total {
            continue;
        }
        let g_act = peel_reshapes(tree, gate_t);
        if tree.root(g_act) {
            continue;
        }
        let act_kind = match tree.node(g_act).term {
            Term::Stage(Stage::Act(Act::Sigmoid)) => 0u32,
            Term::Stage(Stage::Act(Act::Silu)) => 1u32,
            _ => continue,
        };
        let [act_in] = tree.node(g_act).args.as_slice() else {
            continue;
        };
        let Some((parent, in_stride, in_off, width)) = peel_last_slice(tree, *act_in) else {
            continue;
        };
        if width == 0
            || !width.is_multiple_of(4)
            || !in_stride.is_multiple_of(4)
            || !in_off.is_multiple_of(4)
            || (in_stride == width && in_off == 0)
            || !total.is_multiple_of(width)
        {
            continue;
        }
        let gate_src = peel_reshapes(tree, parent);
        let a_src = peel_reshapes(tree, out_t);
        if !is_plain_activation(tree, gate_src) || !is_plain_activation(tree, a_src) {
            continue;
        }
        let Some(o_fmt) = fmt_code(tree.node(a_src).form, false) else {
            continue;
        };
        let Some(g_fmt) = fmt_code(tree.node(gate_src).form, false) else {
            continue;
        };
        let rows = total / width;
        if rows.checked_mul(in_stride) != Some(tree.elements(gate_src)) {
            continue;
        }
        let Some(total_quads) = rows.checked_mul(width / 4) else {
            continue;
        };
        if total_quads > (u32::MAX - 256) as usize
            || u32::try_from(rows).is_err()
            || u32::try_from(width).is_err()
            || u32::try_from(in_stride).is_err()
            || u32::try_from(in_off).is_err()
        {
            continue;
        }
        let k = CudaStridedGateMul {
            rows,
            width,
            in_stride,
            in_off,
            act_kind,
            o_fmt,
            g_fmt,
            y_fmt,
            tune: ap_tune(&PORT, tree, rows),
        };
        return Some(vec![Draft::new(k, [a_src, gate_src], total)]);
    }
    None
}

cuda_rule!("cuda_norm_rope_scatter", propose_norm_rope_scatter);
cuda_rule!("cuda_slice_scatter", propose_slice_scatter);
cuda_rule!("cuda_strided_gate_mul", propose_strided_gate_mul);
