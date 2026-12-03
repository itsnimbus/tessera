//! Fused Ergo RMS norm and residual gate kernels.

use crate::resid_gate::{blend_one, blend_one_inline, float_form, match_resid_gate};
use crate::rms_gather_mix::{block_reduce, block_reduce_inline};
use tessera_codegen::prelude::*;
use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::{Order, Stage};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored, plain, writable};
use tessera_lower::{
    Arg, Draft, Kernel, Launch, Load, Needs, Ops, Shape, Source, Step, T, Term, ToArg, Tree,
    load_key, sites,
};

const WIDE: u32 = 4;
const MAX_CACHE_TRIPS: u32 = 8;
const RGN_PF_SRC: &str = include_str!("resid_gate_norm.cu");
const RGN_PF_THREADS: usize = 512;
const RGN_PF_ELEMS: usize = RGN_PF_THREADS * 8;
const RGN_PF_SMEM: usize = 128;
const RGN_PF_MIN_ROWS: usize = 8;

tessera_device::device_module!(
    rgn_pf_source,
    rgn_pf_source_with = Cuda("resid_gate_norm.cu", RGN_PF_SRC, &[])
);

/// Scales a four-wide vector by `inv` and optional weight.
#[kernel]
fn scale4(
    x: f32,
    y: f32,
    z: f32,
    v: f32,
    inv: f32,
    #[form(w_form)] w: Buf<Dyn>,
    col: u64,
    #[build] w_form: &'static dyn Stored,
    #[build] weighted: bool,
) -> F32x4 {
    let mut o = F32x4::new(x * inv, y * inv, z * inv, v * inv);
    if weighted {
        let g = w.load4(col);
        o.x *= g.x;
        o.y *= g.y;
        o.z *= g.z;
        o.w *= g.w;
    }
    o
}

/// Fused inner/post RMS norm, residual gate, and next RMS norm.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn resid_gate_norm(
    #[form(a_form)] a: Buf<Dyn>,
    #[form(b_form)] b: Buf<Dyn>,
    #[form(r_form)] resid: Buf<Dyn>,
    #[form(wi_form)] w_inner: Buf<Dyn>,
    #[form(wp_form)] w_post: Buf<Dyn>,
    #[form(g_form)] gate: Buf<Dyn>,
    #[form(wn_form)] w_next: Buf<Dyn>,
    #[form(o_form)] mut out: BufMut<Dyn>,
    #[form(x_form)] mut out_x: BufMut<Dyn>,
    rows: u32,
    width: u32,
    eps_inner: f32,
    eps_post: f32,
    eps_next: f32,
    #[build] lanes: u32,
    #[build] warps: u32,
    #[build] trips: u32,
    #[build] cache_slots: usize,
    #[build] exact: bool,
    #[build] has_inner: bool,
    #[build] inner_w: bool,
    #[build] has_add: bool,
    #[build] has_post: bool,
    #[build] post_w: bool,
    #[build] has_next: bool,
    #[build] next_w: bool,
    #[build] save_x: bool,
    #[build] a_form: &'static dyn Stored,
    #[build] b_form: &'static dyn Stored,
    #[build] r_form: &'static dyn Stored,
    #[build] wi_form: &'static dyn Stored,
    #[build] wp_form: &'static dyn Stored,
    #[build] g_form: &'static dyn Stored,
    #[build] wn_form: &'static dyn Stored,
    #[build] o_form: &'static dyn Stored,
    #[build] x_form: &'static dyn Stored,
) {
    let group_w = warps * lanes;
    let row = gid() / group_w;
    if row >= rows {
        return;
    }
    let tid = lid();
    let at = row as u64 * width as u64;
    let mut vals = local::<f32>(cache_slots);
    let mut inv_inner = 0.0f32;
    if has_inner {
        let mut sq0 = 0.0f32;
        for t in (0..trips).unroll(trips) {
            let col = tid * WIDE + t * (group_w * WIDE);
            if exact || col < width {
                let v = a.load4(at + col as u64);
                let idx = (t * WIDE) as usize;
                vals[idx] = v.x;
                vals[idx + 1] = v.y;
                vals[idx + 2] = v.z;
                vals[idx + 3] = v.w;
                sq0 += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            }
        }
        sq0 = sum32(sq0);
        let tot0 = if warps > 1 {
            block_reduce(sq0, lanes, warps)
        } else {
            sq0
        };
        inv_inner = rsqrt(tot0 / width as f32 + eps_inner);
    }
    let mut inv_post = 0.0f32;
    if has_post {
        let mut sq1 = 0.0f32;
        for t in (0..trips).unroll(trips) {
            let col = tid * WIDE + t * (group_w * WIDE);
            if exact || col < width {
                let off = at + col as u64;
                let idx = (t * WIDE) as usize;
                let mut s = F32x4::zero();
                if has_inner {
                    let sh = scale4(
                        vals[idx],
                        vals[idx + 1],
                        vals[idx + 2],
                        vals[idx + 3],
                        inv_inner,
                        w_inner,
                        col as u64,
                        wi_form,
                        inner_w,
                    );
                    let vb = b.load4(off);
                    s.x = vb.x + sh.x;
                    s.y = vb.y + sh.y;
                    s.z = vb.z + sh.z;
                    s.w = vb.w + sh.w;
                } else {
                    let va = a.load4(off);
                    s.x = va.x;
                    s.y = va.y;
                    s.z = va.z;
                    s.w = va.w;
                    if has_add {
                        let vb = b.load4(off);
                        s.x += vb.x;
                        s.y += vb.y;
                        s.z += vb.z;
                        s.w += vb.w;
                    }
                }
                vals[idx] = s.x;
                vals[idx + 1] = s.y;
                vals[idx + 2] = s.z;
                vals[idx + 3] = s.w;
                sq1 += s.x * s.x + s.y * s.y + s.z * s.z + s.w * s.w;
            }
        }
        sq1 = sum32(sq1);
        let tot1 = if warps > 1 {
            block_reduce(sq1, lanes, warps)
        } else {
            sq1
        };
        inv_post = rsqrt(tot1 / width as f32 + eps_post);
    }
    let mut sq2 = 0.0f32;
    for t in (0..trips).unroll(trips) {
        let col = tid * WIDE + t * (group_w * WIDE);
        if exact || col < width {
            let off = at + col as u64;
            let idx = (t * WIDE) as usize;
            let br = if has_post {
                scale4(
                    vals[idx],
                    vals[idx + 1],
                    vals[idx + 2],
                    vals[idx + 3],
                    inv_post,
                    w_post,
                    col as u64,
                    wp_form,
                    post_w,
                )
            } else {
                a.load4(off)
            };
            let rv = resid.load4(off);
            let gv = gate.load4(col as u64);
            let xv = F32x4::new(
                blend_one(br.x, rv.x, gv.x),
                blend_one(br.y, rv.y, gv.y),
                blend_one(br.z, rv.z, gv.z),
                blend_one(br.w, rv.w, gv.w),
            );
            if has_next {
                if save_x {
                    out_x.store4(off, xv);
                }
                vals[idx] = xv.x;
                vals[idx + 1] = xv.y;
                vals[idx + 2] = xv.z;
                vals[idx + 3] = xv.w;
                sq2 += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
            } else {
                out.store4(off, xv);
            }
        }
    }
    if has_next {
        sq2 = sum32(sq2);
        let tot2 = if warps > 1 {
            block_reduce(sq2, lanes, warps)
        } else {
            sq2
        };
        let inv_next = rsqrt(tot2 / width as f32 + eps_next);
        for t in (0..trips).unroll(trips) {
            let col = tid * WIDE + t * (group_w * WIDE);
            if exact || col < width {
                let idx = (t * WIDE) as usize;
                let hv = scale4(
                    vals[idx],
                    vals[idx + 1],
                    vals[idx + 2],
                    vals[idx + 3],
                    inv_next,
                    w_next,
                    col as u64,
                    wn_form,
                    next_w,
                );
                out.store4(at + col as u64, hv);
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = rgn_name(self),
    sizes = [self.rows, self.width],
    work = self.rows * self.width * (8 + 2 * self.norm_count()),
    needs = rgn_needs(self),
    order = Order::PerConfig,
    accepts = rgn_accepts,
    emits = rgn_emits,
    emits_at = rgn_emits_at,
    source = rgn_source(self),
    launches = rgn_launches,
    load = rgn_load,
    load_key = load_key((
        self.rows,
        self.width,
        self.lanes,
        self.warps,
        self.flags,
        self.eps.map(f32::to_bits),
        self.forms.map(|f| f.name()),
    )),
    unproven,
)]
pub(crate) struct ResidGateNorm {
    rows: usize,
    width: usize,
    lanes: usize,
    warps: u32,
    flags: u32,
    eps: [f32; 3],
    forms: [&'static dyn Stored; 9],
}

fn has_bit(flags: u32, bit: u32) -> bool {
    (flags & (1u32 << bit)) != 0
}

fn norm_count_flags(flags: u32) -> usize {
    usize::from(has_bit(flags, 0)) + usize::from(has_bit(flags, 3)) + usize::from(has_bit(flags, 5))
}

fn input_slots_of(flags: u32, forms: [&'static dyn Stored; 9]) -> Vec<(&'static dyn Stored, bool)> {
    let mut out = vec![(forms[0], true)];
    if has_bit(flags, 2) {
        out.push((forms[1], true));
    }
    out.push((forms[2], true));
    if has_bit(flags, 0) && has_bit(flags, 1) {
        out.push((forms[3], false));
    }
    if has_bit(flags, 3) && has_bit(flags, 4) {
        out.push((forms[4], false));
    }
    out.push((forms[5], false));
    if has_bit(flags, 5) && has_bit(flags, 6) {
        out.push((forms[6], false));
    }
    out
}

impl ResidGateNorm {
    fn has(&self, bit: u32) -> bool {
        has_bit(self.flags, bit)
    }

    fn stride(&self) -> usize {
        self.warps as usize * self.lanes * WIDE as usize
    }

    fn trips(&self) -> u32 {
        self.width.div_ceil(self.stride()) as u32
    }

    fn exact(&self) -> bool {
        self.width.is_multiple_of(self.stride())
    }

    fn norm_count(&self) -> usize {
        norm_count_flags(self.flags)
    }

    fn body(&self) -> tessera_codegen::ir::Body {
        let trips = self.trips();
        let f = self.forms;
        let mut body = resid_gate_norm_ir(
            self.lanes as u32,
            self.warps,
            trips,
            (trips * WIDE) as usize,
            self.exact(),
            self.has(0),
            self.has(1),
            self.has(2),
            self.has(3),
            self.has(4),
            self.has(5),
            self.has(6),
            self.has(7),
            f[0],
            f[1],
            f[2],
            f[3],
            f[4],
            f[5],
            f[6],
            f[7],
            f[8],
        );
        for (keep, name) in [
            (self.has(2), "b"),
            (self.has(0) && self.has(1), "w_inner"),
            (self.has(3) && self.has(4), "w_post"),
            (self.has(5) && self.has(6), "w_next"),
            (self.has(5) && self.has(7), "out_x"),
            (self.has(0), "eps_inner"),
            (self.has(3), "eps_post"),
            (self.has(5), "eps_next"),
        ] {
            if !keep {
                body.params.retain(|p| p.name() != name);
            }
        }
        body
    }
}

pub(crate) fn chain_name(
    has_inner: bool,
    has_add: bool,
    has_post: bool,
    has_next: bool,
    save_x: bool,
    cuda: bool,
) -> &'static str {
    const NAMES: [(&str, &str); 11] = [
        (
            "norm_add_post_resid_gate_norm_save",
            "cuda_norm_add_post_resid_gate_norm_save",
        ),
        (
            "norm_add_post_resid_gate_norm",
            "cuda_norm_add_post_resid_gate_norm",
        ),
        (
            "add_post_resid_gate_norm_save",
            "cuda_add_post_resid_gate_norm_save",
        ),
        ("add_post_resid_gate_norm", "cuda_add_post_resid_gate_norm"),
        (
            "post_resid_gate_norm_save",
            "cuda_post_resid_gate_norm_save",
        ),
        ("post_resid_gate_norm", "cuda_post_resid_gate_norm"),
        ("resid_gate_norm_save", "cuda_resid_gate_norm_save"),
        ("resid_gate_norm", "cuda_resid_gate_norm"),
        ("norm_add_post_resid_gate", "cuda_norm_add_post_resid_gate"),
        ("add_post_resid_gate", "cuda_add_post_resid_gate"),
        ("post_resid_gate", "cuda_post_resid_gate"),
    ];
    let idx = match (has_inner, has_add, has_post, has_next, save_x) {
        (true, true, true, true, true) => 0,
        (true, true, true, true, false) => 1,
        (false, true, true, true, true) => 2,
        (false, true, true, true, false) => 3,
        (false, false, true, true, true) => 4,
        (false, false, true, true, false) => 5,
        (false, false, false, true, true) => 6,
        (false, false, false, true, false) => 7,
        (true, true, true, false, _) => 8,
        (false, true, true, false, _) => 9,
        _ => 10,
    };
    let (plain_name, cuda_name) = NAMES[idx];
    if cuda { cuda_name } else { plain_name }
}

fn rgn_name(k: &ResidGateNorm) -> &'static str {
    chain_name(k.has(0), k.has(2), k.has(3), k.has(5), k.has(7), false)
}

fn rgn_needs(k: &ResidGateNorm) -> Needs {
    Needs {
        lanes: k.lanes,
        group_bytes: if k.warps > 1 {
            4 * k.warps as usize * k.norm_count()
        } else {
            0
        },
        group_threads: k.warps as usize * k.lanes,
        ..Needs::default()
    }
}

fn rgn_accepts(k: &ResidGateNorm, input: usize, form: &dyn Stored) -> bool {
    input_slots_of(k.flags, k.forms)
        .get(input)
        .is_some_and(|(f, _)| f.name() == form.name())
}

fn rgn_emits(k: &ResidGateNorm, form: &dyn Stored) -> bool {
    form.name() == k.forms[7].name()
}

fn rgn_emits_at(k: &ResidGateNorm, output: usize, form: &dyn Stored) -> bool {
    match output {
        0 => form.name() == k.forms[7].name(),
        1 if k.has(5) && k.has(7) => form.name() == k.forms[8].name(),
        _ => false,
    }
}

fn rgn_source(k: &ResidGateNorm) -> Source {
    let body = k.body();
    let entry = format!("plan_{}_{:x}", k.name(), body.hash());
    Source::named(body, entry)
}

fn rgn_launches(k: &ResidGateNorm, step: &Step) -> Vec<Launch> {
    let body = k.body();
    let scalar = |name: &str| match name {
        "rows" => k.rows.arg(),
        "width" => k.width.arg(),
        "eps_inner" => k.eps[0].arg(),
        "eps_post" => k.eps[1].arg(),
        "eps_next" => k.eps[2].arg(),
        other => panic!("resid_gate_norm has no field `{other}`"),
    };
    let shape = Shape::Grid {
        across: k.rows,
        down: 1,
        threads: k.warps as usize * k.lanes,
    };
    vec![Launch::of(&body, step, false, &scalar, shape)]
}

fn rgn_io_bytes(
    rows: usize,
    width: usize,
    flags: u32,
    forms: [&'static dyn Stored; 9],
    wide: f64,
) -> (Vec<f64>, f64, f64) {
    let elems = rows * width;
    let reads = input_slots_of(flags, forms)
        .into_iter()
        .map(|(f, row)| f.bytes(if row { elems } else { width }) as f64)
        .collect();
    let save_x = has_bit(flags, 5) && has_bit(flags, 7);
    let written = forms[7].bytes(elems) as f64
        + if save_x {
            forms[8].bytes(elems) as f64
        } else {
            0.0
        };
    let add_b = if has_bit(flags, 2) {
        forms[1].element_bytes()
    } else {
        0.0
    };
    let flight = (forms[0].element_bytes() + forms[2].element_bytes() + add_b) * wide;
    (reads, written, flight)
}

fn rgn_load(k: &ResidGateNorm, _: usize) -> Option<Load> {
    let (reads, written, flight) = rgn_io_bytes(k.rows, k.width, k.flags, k.forms, WIDE as f64);
    let threads = k.warps as usize * k.lanes;
    Some(Load {
        threads: k.rows * threads,
        group: threads,
        group_bytes: if k.warps > 1 {
            (4 * k.warps as usize * k.norm_count()) as f64
        } else {
            0.0
        },
        trips: 1.0,
        trip: k.body().trip(),
        reads,
        written,
        flight,
    })
}

fn pick_warps(lanes: usize, width: usize) -> u32 {
    let max_warps = (512 / lanes).clamp(1, 16);
    if width >= 4096 {
        max_warps as u32
    } else if width >= 512 {
        (max_warps / 2).max(1) as u32
    } else {
        width.div_ceil(lanes * WIDE as usize).clamp(1, 4) as u32
    }
}

fn match_rms(tree: &Tree, t: T, len: usize, width: usize) -> Option<(T, Option<T>, f32)> {
    let site: sites::Stage = tree.site(t)?;
    let (eps, _) = site.rms()?;
    (site.len == len && site.width == width).then(|| (site.x, site.operand.map(|(o, _)| o), eps))
}

fn match_add(tree: &Tree, t: T, len: usize) -> Option<(T, T)> {
    let n = tree.node(t);
    if n.term != Term::Stage(Stage::Add) || n.args.len() != 2 {
        return None;
    }
    let [u, v] = [n.args[0], n.args[1]];
    (tree.elements(u) == len && tree.elements(v) == len).then_some((u, v))
}

pub(crate) struct Chain {
    pub(crate) a: T,
    pub(crate) b: Option<T>,
    pub(crate) resid: T,
    pub(crate) w_inner: Option<T>,
    pub(crate) w_post: Option<T>,
    pub(crate) gate: T,
    pub(crate) w_next: Option<T>,
    pub(crate) eps_inner: f32,
    pub(crate) eps_post: f32,
    pub(crate) eps_next: f32,
    pub(crate) has_inner: bool,
    pub(crate) has_post: bool,
    pub(crate) has_next: bool,
    pub(crate) save_x: Option<T>,
}

pub(crate) fn chain_forms(tree: &Tree, at: T, c: &Chain) -> [&'static dyn Stored; 9] {
    let f = |t: T| plain(tree.node(t).form);
    let opt_f = |o: Option<T>| o.map_or(F32_FORM, f);
    [
        f(c.a),
        opt_f(c.b),
        f(c.resid),
        opt_f(c.w_inner),
        opt_f(c.w_post),
        f(c.gate),
        opt_f(c.w_next),
        writable(tree.node(at).form),
        c.save_x.map_or(F32_FORM, |x| writable(tree.node(x).form)),
    ]
}

pub(crate) fn chain_reads(c: &Chain) -> Vec<T> {
    let mut reads = vec![c.a];
    if let Some(b) = c.b {
        reads.push(b);
    }
    reads.push(c.resid);
    if let Some(wi) = c.w_inner {
        reads.push(wi);
    }
    if let Some(wp) = c.w_post {
        reads.push(wp);
    }
    reads.push(c.gate);
    if let Some(wn) = c.w_next {
        reads.push(wn);
    }
    reads
}

fn chain_flags(c: &Chain) -> u32 {
    let bits = [
        c.has_inner,
        c.has_inner && c.w_inner.is_some(),
        c.b.is_some(),
        c.has_post,
        c.has_post && c.w_post.is_some(),
        c.has_next,
        c.has_next && c.w_next.is_some(),
        c.has_next && c.save_x.is_some(),
    ];
    bits.into_iter()
        .enumerate()
        .fold(0u32, |a, (i, on)| a | (u32::from(on) << i))
}

fn build_draft(tree: &Tree, at: T, len: usize, width: usize, c: Chain) -> Option<Draft> {
    if tree.lanes < 4 || len == 0 || !width.is_multiple_of(WIDE as usize) {
        return None;
    }
    let warps = pick_warps(tree.lanes, width);
    let stride = warps as usize * tree.lanes * WIDE as usize;
    if width.div_ceil(stride) as u32 > MAX_CACHE_TRIPS {
        return None;
    }
    let forms = chain_forms(tree, at, &c);
    if !forms.iter().all(|fm| float_form(*fm)) {
        return None;
    }
    let reads = chain_reads(&c);
    let kernel = ResidGateNorm {
        rows: len / width,
        width,
        lanes: tree.lanes,
        warps,
        flags: chain_flags(&c),
        eps: [c.eps_inner, c.eps_post, c.eps_next],
        forms,
    };
    let mut draft = Draft::new(kernel, reads, len);
    if let Some(x) = c.save_x {
        draft = draft.also(x, len);
    }
    Some(draft)
}

fn match_branch(tree: &Tree, branch: T, len: usize, width: usize) -> BranchMatch {
    if tree.root(branch) {
        return BranchMatch::plain(branch);
    }
    let Some((post_in, w_post, eps_post)) = match_rms(tree, branch, len, width) else {
        return BranchMatch::plain(branch);
    };
    let mut bm = BranchMatch {
        w_post,
        eps_post,
        has_post: true,
        ..BranchMatch::plain(post_in)
    };
    if !tree.root(post_in)
        && let Some((u, v)) = match_add(tree, post_in, len)
    {
        for (normed, other) in [(v, u), (u, v)] {
            if !tree.root(normed)
                && let Some((inner_x, w_inner, eps_inner)) = match_rms(tree, normed, len, width)
            {
                return BranchMatch {
                    a: inner_x,
                    b: Some(other),
                    w_inner,
                    eps_inner,
                    has_inner: true,
                    ..bm
                };
            }
        }
        (bm.a, bm.b) = (u, Some(v));
    }
    bm
}

struct BranchMatch {
    a: T,
    b: Option<T>,
    w_inner: Option<T>,
    w_post: Option<T>,
    eps_inner: f32,
    eps_post: f32,
    has_inner: bool,
    has_post: bool,
}

impl BranchMatch {
    fn plain(a: T) -> Self {
        Self {
            a,
            b: None,
            w_inner: None,
            w_post: None,
            eps_inner: 0.0,
            eps_post: 0.0,
            has_inner: false,
            has_post: false,
        }
    }

    fn into_chain(
        self,
        resid: T,
        gate: T,
        w_next: Option<T>,
        eps_next: f32,
        has_next: bool,
        save_x: Option<T>,
    ) -> Chain {
        Chain {
            a: self.a,
            b: self.b,
            resid,
            w_inner: self.w_inner,
            w_post: self.w_post,
            gate,
            w_next,
            eps_inner: self.eps_inner,
            eps_post: self.eps_post,
            eps_next,
            has_inner: self.has_inner,
            has_post: self.has_post,
            has_next,
            save_x,
        }
    }
}

/// Matches a fused norm + residual gate chain at `at`.
pub(crate) fn match_chain(tree: &Tree, at: T) -> Option<(usize, usize, Chain)> {
    if let Some(site) = tree.site::<sites::Stage>(at)
        && let Some((eps_next, _)) = site.rms()
    {
        let (x, w_next, len, width) = (site.x, site.operand.map(|(o, _)| o), site.len, site.width);
        let [branch, resid, gate] = match_resid_gate(tree, x)?;
        if tree.elements(x) != len {
            return None;
        }
        let bm = match_branch(tree, branch, len, width);
        let save_x = tree.root(x).then_some(x);
        return Some((
            len,
            width,
            bm.into_chain(resid, gate, w_next, eps_next, true, save_x),
        ));
    }
    let [branch, resid, gate] = match_resid_gate(tree, at)?;
    let width = *tree.node(at).shape.last()?;
    let len = tree.elements(at);
    let bm = match_branch(tree, branch, len, width);
    bm.has_post.then(|| {
        (
            len,
            width,
            bm.into_chain(resid, gate, None, 0.0, false, None),
        )
    })
}

/// Proposes fused norm + residual gate drafts at `at`.
pub(crate) fn propose_fused(tree: &Tree, at: T) -> Option<Draft> {
    let (len, width, chain) = match_chain(tree, at)?;
    build_draft(tree, at, len, width, chain)
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = cuda_rgn_name(self),
    sizes = [self.rows, self.width],
    work = self.rows * self.width * (10 + 4 * self.norm_count()),
    needs = needs(Backend::Cuda, RGN_PF_SMEM, RGN_PF_THREADS),
    order = Order::PerConfig,
    accepts = cuda_rgn_accepts,
    emits = cuda_rgn_emits,
    emits_at = cuda_rgn_emits_at,
    source = cuda_rgn_source(self),
    launches = cuda_rgn_launches,
    shape = Shape::grid((self.rows, 1), RGN_PF_THREADS),
    load = cuda_rgn_load,
    load_key = load_key((
        self.rows, self.width, self.flags, self.eps.map(f32::to_bits),
        self.forms.map(|f| f.name()),
    )),
    unproven,
)]
struct CudaResidGateNorm {
    rows: usize,
    width: usize,
    flags: u32,
    eps: [f32; 3],
    forms: [&'static dyn Stored; 9],
}

impl CudaResidGateNorm {
    fn has(&self, bit: u32) -> bool {
        has_bit(self.flags, bit)
    }

    fn norm_count(&self) -> usize {
        norm_count_flags(self.flags)
    }

    fn io_mode(&self) -> u8 {
        if (self.flags >> 8) == 0 {
            return 0;
        }
        let act = (1u32 << 8)
            | (u32::from(self.has(2)) << 9)
            | (1u32 << 10)
            | (1u32 << 15)
            | (u32::from(self.has(5) && self.has(7)) << 16);
        let wt = (1u32 << 11) | (1u32 << 12) | (1u32 << 13) | (1u32 << 14);
        if (self.flags & act) == act && (self.flags & wt) == 0 {
            1
        } else {
            2
        }
    }
}

fn cuda_rgn_name(k: &CudaResidGateNorm) -> &'static str {
    chain_name(k.has(0), k.has(2), k.has(3), k.has(5), k.has(7), true)
}

fn cuda_rgn_accepts(k: &CudaResidGateNorm, i: usize, f: &dyn Stored) -> bool {
    input_slots_of(k.flags, k.forms)
        .get(i)
        .is_some_and(|(s, _)| s.name() == f.name())
}

fn cuda_rgn_emits(k: &CudaResidGateNorm, f: &dyn Stored) -> bool {
    f.name() == k.forms[7].name()
}

fn cuda_rgn_emits_at(k: &CudaResidGateNorm, out: usize, f: &dyn Stored) -> bool {
    match out {
        0 => f.name() == k.forms[7].name(),
        1 if k.has(5) && k.has(7) => f.name() == k.forms[8].name(),
        _ => true,
    }
}

fn cuda_rgn_source(k: &CudaResidGateNorm) -> Source {
    let trips = k.width.div_ceil(RGN_PF_ELEMS);
    let entry = match (trips, k.flags & 0xFF, k.io_mode()) {
        (1, 0xFF, 1) => "cuda_rgn_pf_t1_moe_bf16",
        (1, 0xF8, 1) => "cuda_rgn_pf_t1_post_bf16",
        (1, _, 0) => "cuda_rgn_pf_t1_gen_f32",
        (1, _, _) => "cuda_rgn_pf_t1_gen_mix",
        (_, 0xFF, 1) => "cuda_rgn_pf_t2_moe_bf16",
        (_, 0xF8, 1) => "cuda_rgn_pf_t2_post_bf16",
        (_, 0x7F, 1) => "cuda_rgn_pf_t2_moe_ns_bf16",
        (_, 0x78, 1) => "cuda_rgn_pf_t2_post_ns_bf16",
        (_, 0xFC, 1) => "cuda_rgn_pf_t2_add_bf16",
        (_, 0xFF, 0) => "cuda_rgn_pf_t2_moe_f32",
        (_, 0xF8, 0) => "cuda_rgn_pf_t2_post_f32",
        (_, 0x7F, 0) => "cuda_rgn_pf_t2_moe_ns_f32",
        (_, 0x78, 0) => "cuda_rgn_pf_t2_post_ns_f32",
        (_, 0xFC, 0) => "cuda_rgn_pf_t2_add_f32",
        (_, 0xFF, _) => "cuda_rgn_pf_t2_moe_mix",
        (_, 0xF8, _) => "cuda_rgn_pf_t2_post_mix",
        (_, 0x7F, _) => "cuda_rgn_pf_t2_moe_ns_mix",
        (_, 0x78, _) => "cuda_rgn_pf_t2_post_ns_mix",
        (_, 0xFC, _) => "cuda_rgn_pf_t2_add_mix",
        _ => "cuda_rgn_pf_t2_gen_mix",
    };
    rgn_pf_source_with(entry, Vec::new())
}

fn cuda_rgn_launches(k: &CudaResidGateNorm, step: &Step) -> Vec<Launch> {
    let dummy = step.read(0);
    let mut idx = 0usize;
    let mut next_r = |on: bool| {
        if on {
            let r = step.read(idx);
            idx += 1;
            r
        } else {
            dummy.clone()
        }
    };
    let save_x = k.has(5) && k.has(7);
    let out = step.out_at(0);
    let out_x = if save_x { step.out_at(1) } else { out.clone() };
    vec![Launch {
        args: vec![
            next_r(true),
            next_r(k.has(2)),
            next_r(true),
            next_r(k.has(0) && k.has(1)),
            next_r(k.has(3) && k.has(4)),
            next_r(true),
            next_r(k.has(5) && k.has(6)),
            out,
            out_x,
            Arg::count(k.rows),
            Arg::count(k.width),
            Arg::value(&k.flags),
            Arg::value(&k.eps[0]),
            Arg::value(&k.eps[1]),
            Arg::value(&k.eps[2]),
        ],
        shape: k.shape().expect("a grid"),
    }]
}

fn cuda_rgn_load(k: &CudaResidGateNorm, _: usize) -> Option<Load> {
    let (reads, written, flight) = rgn_io_bytes(k.rows, k.width, k.flags, k.forms, 8.0);
    let save_x = k.has(5) && k.has(7);
    Some(Load {
        threads: k.rows * RGN_PF_THREADS,
        group: RGN_PF_THREADS,
        group_bytes: RGN_PF_SMEM as f64,
        trips: k.width.div_ceil(RGN_PF_ELEMS) as f64,
        trip: Ops {
            float: (14 + 6 * k.norm_count()) as f64,
            int: 6.0,
            special: 8.0,
            loads: reads.len() as f64,
            stores: if save_x { 2.0 } else { 1.0 },
            width: 16.0,
            fresh: 1.0,
            held: if k.io_mode() == 1 { 56.0 } else { 64.0 },
            ..Ops::default()
        },
        reads,
        written,
        flight,
    })
}

fn propose_cuda(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (len, width, c) = match_chain(tree, at)?;
    let rows = len / width;
    if len == 0
        || !len.is_multiple_of(width)
        || rows <= RGN_PF_MIN_ROWS
        || width == 0
        || !width.is_multiple_of(8)
        || width > 2 * RGN_PF_ELEMS
        || u32::try_from(rows).is_err()
        || (!c.has_inner && !c.has_post && !c.has_next)
    {
        return None;
    }
    let forms = chain_forms(tree, at, &c);
    let mut flags = chain_flags(&c);
    for (i, fm) in forms.into_iter().enumerate() {
        let bf16 = match fm.name() {
            n if n == F32_FORM.name() => false,
            n if n == BF16_FORM.name() => true,
            _ => return None,
        };
        flags |= u32::from(bf16) << (8 + i);
    }
    let reads = chain_reads(&c);
    let kernel = CudaResidGateNorm {
        rows,
        width,
        flags,
        eps: [c.eps_inner, c.eps_post, c.eps_next],
        forms,
    };
    let mut draft = Draft::new(kernel, reads, len);
    if let Some(x) = c.save_x {
        draft = draft.also(x, len);
    }
    Some(vec![draft])
}

cuda_rule!("cuda_resid_gate_norm", propose_cuda);
