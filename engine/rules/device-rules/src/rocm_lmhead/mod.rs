//! Fused ROCm wave32 BF16 lm_head + softcap + block argmax rule.

use std::sync::OnceLock;
use tessera_device::{Backend, ROCM_LACKS, flatten_for, rocm_rule};
use tessera_graph::{Act, DimExpr, Op, Stage, View};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Term, Tree,
    load_key, sites,
};

const KERNEL: &str = include_str!("rocm_lmhead_argmax.cu");
const PART_THREADS: usize = 128;
const PART_COLS: usize = 64;
const PART_SMEM: usize = 256;
const FIN_THREADS: usize = 256;
const FIN_SMEM: usize = 64;
const MAX_ROWS: usize = 8;
const MIN_WIDTH: usize = 8192;

pub fn rocm_lmhead_argmax_source() -> &'static str {
    static ROCM: OnceLock<&'static str> = OnceLock::new();
    ROCM.get_or_init(|| flatten_for(Backend::Rocm, "rocm_lmhead_argmax.kernel", KERNEL))
}

fn u32_out<K>(_: &K, form: &dyn Stored) -> bool {
    form.name() == "u32"
}

fn lmhead_needs(threads: usize, smem: usize) -> Needs {
    Needs {
        lanes: 32,
        group_bytes: smem,
        group_threads: threads,
        compiler: true,
        lacks: ROCM_LACKS,
        ..Needs::default()
    }
}

/// Stage 1: fused BF16 matmul + softcap + per-block argmax.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "rocm_lmhead_part",
    sizes = [self.rows, self.width, self.k, self.parts],
    work = self.rows * self.width * self.k,
    guess = GUESS * 0.1,
    needs = lmhead_needs(PART_THREADS, PART_SMEM),
    accepts = accepts_part,
    emits = u32_out,
    source = Source::rocm(rocm_lmhead_argmax_source(), "rocm_lmhead_part"),
    launches = part_launches,
    load = part_load,
    load_key = load_key((self.rows, self.width, self.k, self.x_bf16, self.cap_bits)),
)]
struct LmheadPart {
    rows: usize,
    width: usize,
    k: usize,
    parts: usize,
    x_bf16: bool,
    cap_bits: u32,
}

fn accepts_part(k: &LmheadPart, i: usize, f: &dyn Stored) -> bool {
    match i {
        0 => {
            f.name()
                == if k.x_bf16 {
                    BF16_FORM.name()
                } else {
                    F32_FORM.name()
                }
        }
        1 => f.name() == BF16_FORM.name(),
        _ => false,
    }
}

fn part_launches(k: &LmheadPart, s: &Step) -> Vec<Launch> {
    let cap = f32::from_bits(k.cap_bits);
    let args = vec![
        s.read(0),
        s.read(1),
        s.out(),
        Arg::count(k.rows),
        Arg::count(k.width),
        Arg::count(k.k),
        Arg::count(k.parts),
        Arg::count(usize::from(k.x_bf16)),
        Arg::value(&cap),
    ];
    let shape = Shape::Grid {
        across: k.parts,
        down: 1,
        threads: PART_THREADS,
    };
    vec![Launch { args, shape }]
}

fn part_load(k: &LmheadPart, _: usize) -> Option<Load> {
    let x_elem = if k.x_bf16 { 2 } else { 4 };
    Some(Load {
        threads: k.parts * PART_THREADS,
        group: PART_THREADS,
        trips: (k.k / 8).div_ceil(32) as f64 * (PART_COLS / 4) as f64,
        reads: vec![(k.rows * k.k * x_elem) as f64, (k.width * k.k * 2) as f64],
        written: (k.rows * k.parts * 8) as f64,
        flight: PART_THREADS as f64,
        group_bytes: PART_SMEM as f64,
        ..Load::default()
    })
}

/// Stage 2: reduces block pairs to token IDs.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "rocm_lmhead_fin",
    sizes = [self.rows, self.width, self.parts],
    work = self.rows * self.parts,
    guess = GUESS * 0.1,
    needs = lmhead_needs(FIN_THREADS, FIN_SMEM),
    accepts = accepts_fin,
    emits = u32_out,
    source = Source::rocm(rocm_lmhead_argmax_source(), "rocm_lmhead_fin"),
    launches = fin_launches,
    load = fin_load,
    load_key = load_key((self.rows, self.parts)),
)]
struct LmheadFin {
    rows: usize,
    width: usize,
    parts: usize,
    first: usize,
    whole: usize,
}

fn accepts_fin(_: &LmheadFin, i: usize, f: &dyn Stored) -> bool {
    i == 0 && f.name() == "u32"
}

fn fin_launches(k: &LmheadFin, s: &Step) -> Vec<Launch> {
    let counts = [k.rows, k.width, k.parts, k.first, k.whole];
    let shape = Shape::Grid {
        across: k.rows,
        down: 1,
        threads: FIN_THREADS,
    };
    vec![Launch::plain(s, &counts, shape)]
}

fn fin_load(k: &LmheadFin, _: usize) -> Option<Load> {
    Some(Load {
        threads: k.rows * FIN_THREADS,
        group: FIN_THREADS,
        trips: k.parts.div_ceil(FIN_THREADS) as f64,
        reads: vec![(k.rows * k.parts * 8) as f64],
        written: (k.rows * 4) as f64,
        flight: FIN_THREADS as f64,
        group_bytes: FIN_SMEM as f64,
        ..Load::default()
    })
}

/// Peels optional `cap * tanh(x / cap)` softcap if unshared.
fn peel_softcap(tree: &Tree, mut cur: T) -> (T, f32) {
    if tree.root(cur) {
        return (cur, 0.0);
    }
    let Term::Stage(Stage::Scale(cap)) = tree.node(cur).term else {
        return (cur, 0.0);
    };
    if cap <= 0.0 {
        return (cur, 0.0);
    }
    let th = tree.node(cur).args[0];
    if tree.root(th) || tree.node(th).term != Term::Stage(Stage::Act(Act::Tanh)) {
        return (cur, 0.0);
    }
    let sc = tree.node(th).args[0];
    if tree.root(sc) {
        return (cur, 0.0);
    }
    let Term::Stage(Stage::Scale(inv)) = tree.node(sc).term else {
        return (cur, 0.0);
    };
    if (cap * inv - 1.0).abs() > 1e-4 {
        return (cur, 0.0);
    }
    cur = tree.node(sc).args[0];
    (cur, cap)
}

/// Peels optional leading slice `[0..width]` on last axis.
fn peel_slice(tree: &Tree, cur: T, width: usize) -> T {
    if tree.root(cur) {
        return cur;
    }
    let node = tree.node(cur);
    let Term::Op(Op::View(View::Slice { axis, start, .. })) = &node.term else {
        return cur;
    };
    let last = node.shape.len().saturating_sub(1);
    if *axis as usize == last && *start == DimExpr::Const(0) && node.shape[last] == width {
        node.args[0]
    } else {
        cur
    }
}

fn check_lmhead(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let sites::Top {
        x,
        rows,
        width,
        k: top_k,
        first,
        whole,
    } = tree.site(at)?;
    if top_k != 1 || rows == 0 || rows > MAX_ROWS || width < MIN_WIDTH {
        return None;
    }
    let (after_cap, cap) = peel_softcap(tree, x);
    let mat = peel_slice(tree, after_cap, width);
    if tree.root(mat) {
        return None;
    }
    let node = tree.node(mat);
    if node.term != Term::Op(Op::Matmul) {
        return None;
    }
    let (x_in, w) = (node.args[0], node.args[1]);
    if !tree.leaf(w) || tree.node(w).form.name() != BF16_FORM.name() {
        return None;
    }
    let [n, k] = tree.node(w).shape[..] else {
        return None;
    };
    if n < width || k == 0 || !k.is_multiple_of(8) || tree.elements(x_in) != rows * k {
        return None;
    }
    let x_bf16 = match tree.node(x_in).form.name() {
        "f32" => false,
        "bf16" => true,
        _ => return None,
    };
    let parts = width.div_ceil(PART_COLS);
    Some(Ok(vec![
        Draft::new(
            LmheadPart {
                rows,
                width,
                k,
                parts,
                x_bf16,
                cap_bits: cap.to_bits(),
            },
            [x_in, w],
            rows * parts * 2,
        ),
        Draft::new(
            LmheadFin {
                rows,
                width,
                parts,
                first,
                whole,
            },
            [Read::Draft(0)],
            rows,
        ),
    ]))
}

rocm_rule!("rocm_lmhead_argmax", check = check_lmhead);
