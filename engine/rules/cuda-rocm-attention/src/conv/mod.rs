//! Single-row fused CUDA conv with SiLU and per-head RMS.

use tessera_device::{Backend, cuda_rule, f32_only, needs};
use tessera_graph::{Act, Op, Order, Stage, View};
use tessera_lower::form::{Load as Stored, plain};
use tessera_lower::{
    Arg, Draft, Extent, GUESS, Keeping, Kernel, KernelRef, Launch, Load, Needs, Read, Shape,
    Source, Step, T, Term, Tree, load_key,
};

const KERNEL: &str = include_str!("conv_fused.cu");
const MAX_HIST: usize = 16;
const WARP_THREADS: usize = 32;
const CHANNELS_PER_CTA: usize = WARP_THREADS * 4;

tessera_device::device_module!(
    conv_fused_source,
    conv_fused_with = Cuda("conv_fused.kernel", KERNEL)
);

fn pick_entry(commit: bool, bf16: bool, rms: bool) -> &'static str {
    if commit {
        return "cf_row1_commit";
    }
    match (rms, bf16) {
        (false, false) => "cf_row1_silu_f32",
        (false, true) => "cf_row1_silu_bf16",
        (true, false) => "cf_row1_rms_f32",
        (true, true) => "cf_row1_rms_bf16",
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.w_form.suffixed(if self.rms_dim > 0 { "conv_silu_rms_cuda" } else { "conv_silu_cuda" }),
    sizes = [
        self.seqs,
        self.rows.most(),
        self.width,
        self.taps,
        self.dilation,
        self.rms_dim,
    ],
    work = self.width * self.taps,
    guess = GUESS * 0.2,
    order = Order::PerConfig,
    needs = fused_needs(self),
    accepts = fused_accepts,
    emits = f32_only,
    source = fused_source(self),
    launches = fused_launches,
    load = fused_load,
    load_key = load_key((
        self.keeping == Keeping::Commits,
        self.seqs,
        self.rows,
        self.width,
        self.taps,
        self.dilation,
        self.rms_dim,
        self.w_form.name(),
    )),
    commit = fused_commit,
)]
struct Row1ConvFused {
    seqs: usize,
    rows: Extent,
    width: usize,
    taps: usize,
    dilation: usize,
    rms_dim: usize,
    eps: f32,
    scale: f32,
    keeping: Keeping,
    w_form: &'static dyn Stored,
}

fn fused_source(k: &Row1ConvFused) -> Source {
    let entry = pick_entry(
        k.keeping == Keeping::Commits,
        k.w_form.name() == "bf16",
        k.rms_dim > 0,
    );
    conv_fused_with(entry, [])
}

fn fused_needs(_: &Row1ConvFused) -> Needs {
    needs(Backend::Cuda, 0, WARP_THREADS)
}

fn fused_accepts(k: &Row1ConvFused, input: usize, form: &dyn Stored) -> bool {
    k.w_form.taken(input, 1, form)
}

fn fused_commit(k: &Row1ConvFused) -> Option<KernelRef> {
    k.keeping.twin(|keeping| Row1ConvFused { keeping, ..*k })
}

fn fused_load(k: &Row1ConvFused, _: usize) -> Option<Load> {
    let c_blocks = k.width.div_ceil(CHANNELS_PER_CTA);
    let hist = (k.taps - 1) * k.dilation;
    let row_bytes = (4 * k.width) as f64;
    let state_bytes = (4 * hist * k.width) as f64;
    let w_bytes = k.w_form.bytes(k.width * k.taps) as f64;
    Some(Load {
        threads: c_blocks * WARP_THREADS,
        group: WARP_THREADS,
        trips: 1.0,
        reads: vec![row_bytes + state_bytes, w_bytes],
        written: row_bytes + state_bytes,
        flight: 1024.0,
        group_bytes: 0.0,
        ..Load::default()
    })
}

fn fused_launches(k: &Row1ConvFused, step: &Step) -> Vec<Launch> {
    let rows = k.keeping.rows(k.rows);
    let state = step.read(step.reads.len() - 1);
    let across = k.width.div_ceil(CHANNELS_PER_CTA);
    let shape = Shape::Grid {
        across,
        down: 1,
        threads: WARP_THREADS,
    };
    if k.keeping == Keeping::Commits {
        let hist = (k.taps - 1) * k.dilation;
        return vec![Launch {
            args: vec![
                step.read(0),
                step.read(2),
                step.read(3),
                state,
                k.keeping.keep(step),
                Arg::size(rows),
                Arg::count(k.seqs),
                Arg::count(k.width),
                Arg::count(hist),
            ],
            shape,
        }];
    }
    vec![Launch {
        args: vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.read(3),
            state,
            step.out(),
            k.keeping.keep(step),
            Arg::value(&k.eps),
            Arg::value(&k.scale),
            Arg::size(rows),
            Arg::count(k.seqs),
            Arg::count(k.width),
            Arg::count(k.taps),
            Arg::count(k.dilation),
            Arg::count(k.rms_dim),
        ],
        shape,
    }]
}

struct FusedSite {
    conv: T,
    rms_dim: usize,
    eps: f32,
    scale: f32,
}

fn match_site(tree: &Tree, at: T) -> Option<FusedSite> {
    let node = tree.node(at);
    if node.form.name() != "f32" {
        return None;
    }
    if node.term == Term::Stage(Stage::Act(Act::Silu)) {
        let [conv] = node.args[..] else {
            return None;
        };
        if matches!(tree.node(conv).term, Term::Op(Op::Conv(c)) if c.state.is_some()) {
            return Some(FusedSite {
                conv,
                rms_dim: 0,
                eps: 0.0,
                scale: 1.0,
            });
        }
        return None;
    }
    let (scale, rms_t) = match node.term {
        Term::Stage(Stage::Scale(s)) => {
            let [inner] = node.args[..] else {
                return None;
            };
            if tree.root(inner) {
                return None;
            }
            (s, inner)
        }
        Term::Stage(Stage::Rms { .. }) => (1.0, at),
        _ => return None,
    };
    let rms_node = tree.node(rms_t);
    let Term::Stage(Stage::Rms { eps }) = rms_node.term else {
        return None;
    };
    if rms_node.form.name() != "f32" || !eps.is_finite() || eps < 0.0 || !scale.is_finite() {
        return None;
    }
    let rms_dim = *rms_node.shape.last()?;
    if !(4..=CHANNELS_PER_CTA).contains(&rms_dim) || !rms_dim.is_power_of_two() {
        return None;
    }
    let [mut mid] = rms_node.args[..] else {
        return None;
    };
    if matches!(tree.node(mid).term, Term::Op(Op::View(View::Reshape(_)))) {
        if tree.root(mid) || tree.node(mid).form.name() != "f32" {
            return None;
        }
        let [inner] = tree.node(mid).args[..] else {
            return None;
        };
        mid = inner;
    }
    let [conv] = *tree.inner(mid, &Term::Stage(Stage::Act(Act::Silu)))? else {
        return None;
    };
    if tree.node(mid).form.name() != "f32" {
        return None;
    }
    let conv_node = tree.node(conv);
    if !matches!(conv_node.term, Term::Op(Op::Conv(c)) if c.state.is_some()) {
        return None;
    }
    let width = *conv_node.shape.last()?;
    if !width.is_multiple_of(CHANNELS_PER_CTA) || tree.elements(at) != tree.elements(conv) {
        return None;
    }
    Some(FusedSite {
        conv,
        rms_dim,
        eps,
        scale,
    })
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site = match_site(tree, at)?;
    let conv = tree.node(site.conv);
    let Term::Op(Op::Conv(c)) = conv.term else {
        return None;
    };
    let state_idx = c.state?;
    let [x, w, slots, positions] = conv.args[..] else {
        return None;
    };
    if conv.shape.len() != 2 || conv.form.name() != "f32" || tree.node(x).form.name() != "f32" {
        return None;
    }
    let rows = tree.node(x).extents[0];
    if rows.most() != 1 {
        return None;
    }
    let width = conv.shape[1];
    if !width.is_multiple_of(4) {
        return None;
    }
    let w_node = tree.node(w);
    if w_node.shape.len() != 2 || w_node.shape[0] != width {
        return None;
    }
    let w_form = plain(w_node.form);
    if !matches!(w_form.name(), "f32" | "bf16") {
        return None;
    }
    let taps = w_node.shape[1];
    let dilation = c.dilation as usize;
    let hist = taps.checked_sub(1)?.checked_mul(dilation)?;
    if hist == 0 || hist > MAX_HIST || taps > MAX_HIST {
        return None;
    }
    let seqs = *tree.fixed_kept(state_idx)?.first()?;
    let c_blocks = width.div_ceil(CHANNELS_PER_CTA);
    u32::try_from(seqs).ok()?;
    u32::try_from(width).ok()?;
    u32::try_from(taps).ok()?;
    u32::try_from(dilation).ok()?;
    u32::try_from(site.rms_dim).ok()?;
    u32::try_from(c_blocks.checked_mul(CHANNELS_PER_CTA)?).ok()?;
    seqs.checked_mul(hist)?.checked_mul(width)?;

    let kernel = Row1ConvFused {
        seqs,
        rows,
        width,
        taps,
        dilation,
        rms_dim: site.rms_dim,
        eps: site.eps,
        scale: site.scale,
        keeping: tree.keeping(),
        w_form,
    };
    let reads = vec![
        Read::Node(x),
        Read::Node(w),
        Read::Node(slots),
        Read::Node(positions),
        Read::Kept(state_idx),
    ];
    Some(vec![Draft::new(kernel, reads, width)])
}

cuda_rule!("conv_silu_rms_cuda", propose);
