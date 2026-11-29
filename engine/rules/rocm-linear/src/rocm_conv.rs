//! Native ROCm wave32 causal conv1d rule with fused epilogues.

use std::sync::OnceLock;
use tessera_device::{Backend, ROCM_LACKS, f32_only, flatten_for, rocm_rule};
use tessera_graph::{Act, Op, Order, Stage};
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Draft, Extent, GUESS, Keeping, Kernel, KernelRef, Launch, Needs, Read, Shape, Source,
    Step, T, Term, Tree,
};

const KERNEL: &str = include_str!("rocm_conv.cu");
const PREFILL_THREADS: usize = 256;
const DECODE_THREADS: usize = 64;
const CONV_BR: usize = 16;

pub fn rocm_conv_source() -> &'static str {
    static ROCM: OnceLock<&'static str> = OnceLock::new();
    ROCM.get_or_init(|| flatten_for(Backend::Rocm, "rocm_conv.kernel", KERNEL))
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "rocm_conv_rows",
    source = Source::rocm(rocm_conv_source(), self.entry),
    order = Order::PerConfig,
    sizes = [self.seqs, self.rows.most(), self.width, self.dilation],
    work = self.rows.most() * self.width * 8,
    guess = GUESS * 0.25,
    emits = f32_only,
    accepts = conv_accepts,
    needs = conv_needs(self),
    launches = conv_launches,
    commit = conv_commit,
)]
struct RocmConvRows {
    seqs: usize,
    rows: Extent,
    width: usize,
    dilation: usize,
    w_bf16: bool,
    keeping: Keeping,
    entry: &'static str,
    post_mode: u32,
    post_scale: f32,
}

fn conv_accepts(k: &RocmConvRows, input: usize, form: &dyn Stored) -> bool {
    match input {
        1 => form.name() == if k.w_bf16 { "bf16" } else { "f32" },
        2 | 3 => !form.narrow(),
        _ => form.name() == "f32",
    }
}

fn conv_threads(rows: Extent) -> usize {
    if rows.most() > 16 {
        PREFILL_THREADS
    } else {
        DECODE_THREADS
    }
}

fn conv_needs(k: &RocmConvRows) -> Needs {
    Needs {
        lanes: 32,
        group_bytes: 256,
        group_threads: conv_threads(k.rows),
        compiler: true,
        lacks: ROCM_LACKS,
        ..Needs::default()
    }
}

fn conv_launches(k: &RocmConvRows, step: &Step) -> Vec<Launch> {
    let threads = conv_threads(k.rows);
    let across = (k.width / 4).div_ceil(threads);
    let passes: &[(usize, usize)] = if k.rows.most() <= 16 {
        &[(2, k.seqs)]
    } else if k.keeping == Keeping::Commits {
        &[(1, k.seqs)]
    } else {
        &[(0, k.rows.most().div_ceil(CONV_BR)), (1, k.seqs)]
    };
    let mut out = Vec::with_capacity(passes.len());
    for &(mode, down) in passes {
        let mut args = Vec::with_capacity(15);
        for i in [0usize, 1, 2, 3, 5, 4] {
            args.push(step.read(i));
        }
        args.extend([
            step.out(),
            k.keeping.keep(step),
            Arg::count(k.seqs),
            Arg::count(k.width),
            Arg::size(k.keeping.rows(k.rows)),
            Arg::count(mode),
            Arg::count(usize::from(k.w_bf16)),
            Arg::count(k.post_mode as usize),
            Arg::value(&k.post_scale),
        ]);
        out.push(Launch {
            args,
            shape: Shape::Grid {
                across,
                down,
                threads,
            },
        });
    }
    out
}

fn conv_commit(k: &RocmConvRows) -> Option<KernelRef> {
    k.keeping.twin(|keeping| RocmConvRows { keeping, ..*k })
}

fn peel_sconv(tree: &Tree, at: T) -> Option<(T, f32)> {
    let n = tree.node(at);
    let Term::Stage(Stage::Scale(sc)) = n.term else {
        return None;
    };
    if n.form.name() != "f32" {
        return None;
    }
    let add = n.args[0];
    let &[a, b] = tree.inner(add, &Term::Stage(Stage::Add))? else {
        return None;
    };
    if tree.node(add).form.name() != "f32" {
        return None;
    }
    for (x, cid) in [(a, b), (b, a)] {
        let cn = tree.node(cid);
        if matches!(cn.term, Term::Op(Op::Conv(c)) if c.state.is_some())
            && cn.args.first() == Some(&x)
        {
            return Some((cid, sc));
        }
    }
    None
}

fn propose_rocm_conv(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    if node.form.name() != "f32" {
        return None;
    }
    let (conv_id, post_mode, post_scale, res_id) = match &node.term {
        Term::Stage(Stage::Act(Act::Silu)) if node.args.len() == 1 => {
            let cid = node.args[0];
            if !matches!(tree.node(cid).term, Term::Op(Op::Conv(_))) {
                return None;
            }
            (cid, 3u32, 1.0f32, None)
        }
        Term::Stage(Stage::Add) if node.args.len() == 2 => {
            let [a, b] = [node.args[0], node.args[1]];
            let mut hit = None;
            for (res, s) in [(a, b), (b, a)] {
                if !tree.root(s)
                    && tree.node(res).form.name() == "f32"
                    && tree.elements(res) == tree.elements(at)
                    && let Some((cid, sc)) = peel_sconv(tree, s)
                    && res != cid
                {
                    hit = Some((cid, 2u32, sc, Some(res)));
                    break;
                }
            }
            hit?
        }
        Term::Stage(Stage::Scale(_)) => {
            let (cid, sc) = peel_sconv(tree, at)?;
            (cid, 1u32, sc, None)
        }
        Term::Op(Op::Conv(_)) => (at, 0u32, 1.0f32, None),
        _ => return None,
    };
    let cn = tree.node(conv_id);
    let Term::Op(Op::Conv(c)) = cn.term else {
        return None;
    };
    let idx = c.state?;
    let [x, w, slots, positions] = cn.args[..] else {
        return None;
    };
    let w_bf16 = match tree.node(w).form.name() {
        "f32" => false,
        "bf16" => true,
        _ => return None,
    };
    if cn.form.name() != "f32" || tree.node(x).form.name() != "f32" {
        return None;
    }
    let width = *cn.shape.last()?;
    if width == 0 || !width.is_multiple_of(4) || tree.node(w).shape.len() != 2 {
        return None;
    }
    if tree.node(w).shape[1] != 4 {
        return None;
    }
    let dilation = c.dilation as usize;
    let entry = match dilation {
        1 => "rocm_conv_t4_d1",
        3 => "rocm_conv_t4_d3",
        _ => return None,
    };
    let seqs = *tree.fixed_kept(idx)?.first()?;
    let rows = tree.node(x).extents[0];
    let conv = RocmConvRows {
        seqs,
        rows,
        width,
        dilation,
        w_bf16,
        keeping: Keeping::of(tree),
        entry,
        post_mode,
        post_scale,
    };
    let reads = [
        Read::Node(x),
        Read::Node(w),
        Read::Node(slots),
        Read::Node(positions),
        Read::Node(res_id.unwrap_or(x)),
        Read::Kept(idx),
    ];
    Some(vec![Draft::new(conv, reads, rows.most() * width)])
}

rocm_rule!("rocm_conv1d", propose_rocm_conv);
