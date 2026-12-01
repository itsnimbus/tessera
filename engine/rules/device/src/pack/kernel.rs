//! Kernel ABI matching, launch generation and cost modelling.

use serde::Deserialize;
use std::path::PathBuf;
use std::sync::Arc;
use tessera_graph::Op;
use tessera_lower::form::Load as Stored;
use tessera_lower::kept::{DENSE, Layout};
use tessera_lower::sites::{Coded, Matmul, Picked, Rotated};
use tessera_lower::{
    Arg, Backend, Draft, Extent, Kernel, Launch, Load, Needs, Ops, Propose, Read, Shape, Source,
    Step, T, Term, Tree, load_key,
};
use tessera_mem::trellis::{parse_form_half, parse_mix_form};

/// Supported kernel ABI families.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum AbiKind {
    Matmul,
    PickedMatmul,
    DenseCoded,
    Coded,
    Attend,
}

impl AbiKind {
    pub(super) fn parse(abi: &str) -> Option<Self> {
        match abi {
            "matmul.v1" => Some(Self::Matmul),
            "picked_matmul.v1" => Some(Self::PickedMatmul),
            "dense_coded.v1" => Some(Self::DenseCoded),
            "coded.v1" => Some(Self::Coded),
            "attend.v1" => Some(Self::Attend),
            _ => None,
        }
    }

    pub(super) fn slot(self) -> usize {
        match self {
            Self::Matmul => 0,
            Self::PickedMatmul => 1,
            Self::DenseCoded => 2,
            Self::Coded => 3,
            Self::Attend => 4,
        }
    }
}

/// Optional range and alignment constraint on one dimension.
#[derive(Clone, Copy, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Bound {
    pub min: Option<usize>,
    pub max: Option<usize>,
    pub mult: Option<usize>,
    pub exact: Option<usize>,
}

impl Bound {
    fn fits(self, value: usize) -> bool {
        if self.exact.is_some_and(|e| value != e) {
            return false;
        }
        if self.min.is_some_and(|m| value < m) {
            return false;
        }
        if self.max.is_some_and(|m| value > m) {
            return false;
        }
        if self.mult.is_some_and(|m| m > 0 && !value.is_multiple_of(m)) {
            return false;
        }
        true
    }
}

/// One validated prebuilt kernel entry from a pack manifest.
#[derive(Debug)]
pub(super) struct AbiEntry {
    pub name: &'static str,
    pub abi: String,
    pub backend: Backend,
    pub path: PathBuf,
    pub entry: String,
    pub digest: u64,
    pub x_form: String,
    pub w_forms: Vec<String>,
    pub y_form: String,
    pub o_form: Option<String>,
    pub tile: [usize; 2],
    pub threads: usize,
    pub dynamic_shared: usize,
    pub tensor_core: bool,
    pub m: Bound,
    pub n: Bound,
    pub k: Bound,
    pub q_width: Bound,
    pub v_width: Bound,
    pub turned: Option<bool>,
    pub post: Option<u32>,
    pub picked: Option<bool>,
    pub paged: Option<bool>,
    pub block: usize,
    pub k2: Option<u32>,
    pub book: Option<u32>,
    pub guess: Option<f64>,
}

impl AbiEntry {
    fn dims_fit(&self, m: usize, n: usize, k: usize) -> bool {
        self.m.fits(m) && self.n.fits(n) && self.k.fits(k)
    }

    fn matches_weight(&self, name: &str) -> bool {
        for pat in &self.w_forms {
            if pat == "*" || pat == name {
                return true;
            }
            if let Some(prefix) = pat.strip_suffix('*')
                && name.starts_with(prefix)
            {
                return true;
            }
        }
        false
    }

    fn grid(&self, down_dim: usize, across_dim: usize) -> Shape {
        Shape::Grid {
            across: across_dim.div_ceil(self.tile[1]),
            down: down_dim.div_ceil(self.tile[0]),
            threads: self.threads,
        }
    }

    fn needs(&self) -> Needs {
        Needs {
            group_threads: self.threads,
            dynamic_shared: self.dynamic_shared,
            compiler: false,
            lacks: self.backend.others(),
            ..Needs::NONE
        }
    }

    fn source(&self) -> Source {
        Source::Prebuilt {
            path: self.path.clone(),
            entry: self.entry.clone(),
            abi: self.abi.clone(),
            digest: self.digest,
        }
    }

    fn matmul_load(&self, m: usize, n: usize, k: usize, x_rows: usize, w_bytes: usize) -> Load {
        let across = n.div_ceil(self.tile[1]);
        let down = m.div_ceil(self.tile[0]);
        let threads = across * down * self.threads;
        let flops_per_thread = (2 * m * n * k) as f64 / threads.max(1) as f64;
        let mut trip = Ops::default();
        if self.tensor_core {
            if self.x_form == "bf16" {
                trip.bf16_flops = flops_per_thread;
            } else {
                trip.tile_flops = flops_per_thread;
            }
        } else {
            trip.float = flops_per_thread;
        }
        Load {
            threads,
            group: self.threads,
            trips: 1.0,
            trip,
            reads: vec![
                (x_rows * k * form_bytes(&self.x_form)) as f64,
                w_bytes as f64,
            ],
            written: (m * n * form_bytes(&self.y_form)) as f64,
            group_bytes: self.dynamic_shared as f64,
            ..Load::default()
        }
    }
}

fn form_fits(want: &str, form: &dyn Stored) -> bool {
    form.name() == want || (want == "f32" && !form.narrow())
}

fn can_io(want: &str, form: &dyn Stored) -> bool {
    want == "f32" || form.name() == want
}

fn form_bytes(name: &str) -> usize {
    match name {
        "bf16" | "f16" => 2,
        "u8" | "i8" | "e4m3" | "fp8" => 1,
        _ => 4,
    }
}

/// Parses half-bit, pmul1x-f16 and mixed trellis forms as `(k2, book)`.
fn parse_trellis(name: &str) -> Option<(u32, u32)> {
    parse_form_half(name)
        .or_else(|| parse_mix_form(name).map(|book| (0, book)))
        .or_else(|| (name == "trellis_mix_pmul1x_f16").then_some((0, 3)))
}

#[derive(Clone, Debug)]
struct AttendCall {
    rows: usize,
    keys: Extent,
    seen: usize,
    heads: usize,
    kv_heads: usize,
    q_width: usize,
    v_width: usize,
    picks: usize,
    back: usize,
    scale: f32,
    kept: &'static dyn Layout,
    k_form: &'static dyn Stored,
    v_form: &'static dyn Stored,
}

#[derive(Clone, Debug)]
enum Call {
    Matmul {
        m: usize,
        n: usize,
        k: usize,
        w_form: &'static dyn Stored,
        w_bytes: usize,
    },
    Picked {
        m: usize,
        n: usize,
        k: usize,
        count: usize,
        stride: usize,
        offset: usize,
        repeat: usize,
        first: usize,
        w_form: &'static dyn Stored,
        w_bytes: usize,
    },
    DenseCoded {
        m: usize,
        n: usize,
        k: usize,
        k2: u32,
        book: u32,
        turned: bool,
        w_form: &'static dyn Stored,
        w_bytes: usize,
    },
    Coded {
        site: Coded,
        k2: u32,
        book: u32,
    },
    Attend(AttendCall),
}

#[derive(Clone, Debug)]
struct AbiKernel {
    spec: Arc<AbiEntry>,
    call: Call,
}

impl Kernel for AbiKernel {
    fn name(&self) -> &'static str {
        self.spec.name
    }

    fn source(&self) -> Source {
        self.spec.source()
    }

    fn launches(&self, step: &Step) -> Vec<Launch> {
        match &self.call {
            Call::Matmul { m, n, k, .. } => {
                vec![Launch::plain(step, &[*m, *n, *k], self.spec.grid(*m, *n))]
            }
            Call::Picked {
                m,
                n,
                k,
                count,
                stride,
                offset,
                repeat,
                first,
                ..
            } => {
                let counts = [*m, *n, *k, *count, *stride, *offset, *repeat, *first];
                vec![Launch::plain(step, &counts, self.spec.grid(*m, *n))]
            }
            Call::DenseCoded {
                m,
                n,
                k,
                k2,
                book,
                turned,
                ..
            } => {
                let suh = if *turned { step.read(2) } else { step.read(0) };
                let svh = if *turned { step.read(3) } else { step.read(0) };
                let args = vec![
                    step.read(0),
                    step.read(1),
                    suh,
                    svh,
                    step.out(),
                    Arg::count(*m),
                    Arg::count(*n),
                    Arg::count(*k),
                    Arg::value(k2),
                    Arg::value(book),
                    Arg::count(usize::from(*turned)),
                ];
                vec![Launch {
                    args,
                    shape: self.spec.grid(*m, *n),
                }]
            }
            Call::Coded { site, k2, book } => {
                let mut args = site.args(step, *k2, *book);
                args.push(Arg::value(&site.cap));
                vec![Launch {
                    args,
                    shape: self.spec.grid(site.rows, site.n),
                }]
            }
            Call::Attend(a) => {
                let ids = if a.picks > 0 {
                    step.read(5)
                } else {
                    step.read(4)
                };
                let mut args = vec![
                    step.read(0),
                    step.read(1),
                    step.read(2),
                    step.out(),
                    step.read(3),
                    step.read(4),
                    ids,
                ];
                if a.kept.page().is_some() {
                    args.push(Arg::KeptHost(step.reads[1]));
                    args.push(Arg::KeptHost(step.reads[2]));
                }
                args.extend(step.kept(a.kept));
                args.extend([
                    Arg::count(a.rows),
                    Arg::size(a.keys),
                    Arg::count(a.heads),
                    Arg::count(a.kv_heads),
                    Arg::count(a.q_width),
                    Arg::count(a.v_width),
                    Arg::count(a.picks),
                    Arg::count(a.back),
                    Arg::value(&a.scale),
                ]);
                vec![Launch {
                    args,
                    shape: self.spec.grid(a.rows, a.heads),
                }]
            }
        }
    }

    fn shape(&self) -> Option<Shape> {
        let (down, across) = match &self.call {
            Call::Matmul { m, n, .. }
            | Call::Picked { m, n, .. }
            | Call::DenseCoded { m, n, .. } => (*m, *n),
            Call::Coded { site, .. } => (site.rows, site.n),
            Call::Attend(a) => (a.rows, a.heads),
        };
        Some(self.spec.grid(down, across))
    }

    fn work(&self, _len: usize) -> f64 {
        match &self.call {
            Call::Matmul { m, n, k, .. }
            | Call::Picked { m, n, k, .. }
            | Call::DenseCoded { m, n, k, .. } => (2 * m * n * k) as f64,
            Call::Coded { site, .. } => (2 * site.rows * site.n * site.k) as f64,
            Call::Attend(a) => (2 * a.rows * a.heads * a.seen * (a.q_width + a.v_width)) as f64,
        }
    }

    fn sizes(&self) -> Vec<usize> {
        match &self.call {
            Call::Matmul { m, n, k, .. } | Call::DenseCoded { m, n, k, .. } => vec![*m, *n, *k],
            Call::Picked { m, n, k, count, .. } => vec![*m, *n, *k, *count],
            Call::Coded { site, .. } => vec![site.rows, site.n, site.k, site.count],
            Call::Attend(a) => vec![a.rows, a.seen, a.heads, a.q_width, a.v_width],
        }
    }

    fn guess(&self) -> f64 {
        self.spec.guess.unwrap_or(1e-11)
    }

    fn load(&self, _len: usize) -> Option<Load> {
        match &self.call {
            Call::Matmul {
                m, n, k, w_bytes, ..
            } => Some(self.spec.matmul_load(*m, *n, *k, *m, *w_bytes)),
            Call::Picked {
                m,
                n,
                k,
                repeat,
                w_bytes,
                ..
            } => {
                let x_rows = m / (*repeat).max(1);
                Some(self.spec.matmul_load(*m, *n, *k, x_rows, *w_bytes))
            }
            Call::DenseCoded {
                m,
                n,
                k,
                turned,
                w_bytes,
                ..
            } => {
                let mut load = self.spec.matmul_load(*m, *n, *k, *m, *w_bytes);
                if *turned {
                    load.reads.push((4 * k) as f64);
                    load.reads.push((4 * n) as f64);
                }
                Some(load)
            }
            Call::Coded { site, .. } => Some(site.load(self.spec.block, self.spec.threads)),
            Call::Attend(a) => {
                let groups =
                    a.rows.div_ceil(self.spec.tile[0]) * a.heads.div_ceil(self.spec.tile[1]);
                let threads = groups * self.spec.threads;
                let kv_rows = a.seen * a.kv_heads;
                let reads = vec![
                    (a.rows * a.heads * a.q_width * form_bytes(&self.spec.x_form)) as f64,
                    a.k_form.bytes(kv_rows * a.q_width) as f64,
                    a.v_form.bytes(kv_rows * a.v_width) as f64,
                ];
                let flops = (2 * a.rows * a.heads * a.seen * (a.q_width + a.v_width)) as f64
                    / threads.max(1) as f64;
                let mut trip = Ops::default();
                if self.spec.tensor_core {
                    trip.bf16_flops = flops;
                } else {
                    trip.float = flops;
                }
                Some(Load {
                    threads,
                    group: self.spec.threads,
                    trips: 1.0,
                    trip,
                    reads,
                    written: (a.rows * a.heads * a.v_width * form_bytes(&self.spec.y_form)) as f64,
                    group_bytes: self.spec.dynamic_shared as f64,
                    ..Load::default()
                })
            }
        }
    }

    fn load_key(&self) -> Option<u64> {
        Some(match &self.call {
            Call::Matmul {
                m, n, k, w_bytes, ..
            } => load_key((self.spec.digest, 0u8, *m, *n, *k, *w_bytes)),
            Call::Picked {
                m,
                n,
                k,
                repeat,
                w_bytes,
                ..
            } => load_key((self.spec.digest, 1u8, *m, *n, *k, *repeat, *w_bytes)),
            Call::DenseCoded {
                m,
                n,
                k,
                k2,
                book,
                turned,
                w_bytes,
                ..
            } => load_key((
                self.spec.digest,
                2u8,
                *m,
                *n,
                *k,
                *k2,
                *book,
                *turned,
                *w_bytes,
            )),
            Call::Coded { site, k2, book } => load_key((
                self.spec.digest,
                3u8,
                site.rows,
                site.n,
                site.k,
                site.count,
                site.turned,
                site.post,
                *k2,
                *book,
            )),
            Call::Attend(a) => load_key((
                self.spec.digest,
                4u8,
                a.rows,
                a.seen,
                a.heads,
                a.kv_heads,
                a.q_width,
                a.v_width,
                a.picks,
                a.k_form.name(),
                a.v_form.name(),
            )),
        })
    }

    fn accepts(&self, input: usize, form: &dyn Stored) -> bool {
        match &self.call {
            Call::Matmul { w_form, .. } => match input {
                0 => form_fits(&self.spec.x_form, form),
                1 => form.name() == w_form.name(),
                _ => !form.narrow(),
            },
            Call::Picked { w_form, .. } => match input {
                0 => form_fits(&self.spec.x_form, form),
                1 => form.name() == w_form.name(),
                2 => form.name() == "u32",
                _ => !form.narrow(),
            },
            Call::DenseCoded { w_form, .. } => match input {
                0 => form_fits(&self.spec.x_form, form),
                1 => form.name() == w_form.name(),
                _ => !form.narrow(),
            },
            Call::Coded { site, .. } => site.accepts(input, form),
            Call::Attend(a) => match input {
                0 => form_fits(&self.spec.x_form, form),
                1 => form.name() == a.k_form.name(),
                2 => form.name() == a.v_form.name(),
                3..=5 => form.name() == "u32",
                _ => !form.narrow(),
            },
        }
    }

    fn emits(&self, form: &dyn Stored) -> bool {
        match &self.call {
            Call::Coded { site, .. } => site.emits(form),
            _ => form_fits(&self.spec.y_form, form),
        }
    }

    fn needs(&self) -> Needs {
        self.spec.needs()
    }
}

/// Proposes prebuilt pack kernels matching one ABI family.
pub(super) struct PackRule {
    kind: AbiKind,
    lacks: &'static [Backend],
    entries: Vec<Arc<AbiEntry>>,
}

impl PackRule {
    pub(super) fn new(
        kind: AbiKind,
        lacks: &'static [Backend],
        entries: Vec<Arc<AbiEntry>>,
    ) -> Self {
        Self {
            kind,
            lacks,
            entries,
        }
    }

    fn propose_matmul(&self, tree: &Tree, at: T) -> Option<Vec<Draft>> {
        let site = tree.site::<Matmul>(at)?;
        if site.picked.is_some() {
            return None;
        }
        let x_form = tree.node(site.x).form;
        let y_form = tree.node(at).form;
        let w_bytes = site.form.bytes(site.n * site.k);
        let mut drafts = Vec::new();
        for (choice, spec) in self.entries.iter().enumerate() {
            if !spec.matches_weight(site.form.name())
                || !can_io(&spec.x_form, x_form)
                || !can_io(&spec.y_form, y_form)
                || !spec.dims_fit(site.m, site.n, site.k)
            {
                continue;
            }
            let kernel = AbiKernel {
                spec: Arc::clone(spec),
                call: Call::Matmul {
                    m: site.m,
                    n: site.n,
                    k: site.k,
                    w_form: site.form,
                    w_bytes,
                },
            };
            drafts.push(Draft::new(kernel, [site.x, site.w], site.m * site.n).choice(choice));
        }
        (!drafts.is_empty()).then_some(drafts)
    }

    fn propose_picked(&self, tree: &Tree, at: T) -> Option<Vec<Draft>> {
        let site = tree.site::<Matmul>(at)?;
        let Picked {
            ids,
            count,
            stride,
            offset,
            repeat,
            first,
        } = site.picked?;
        let x_form = tree.node(site.x).form;
        let y_form = tree.node(at).form;
        let w_bytes = site.form.bytes(site.m * site.n * site.k);
        let mut drafts = Vec::new();
        for (choice, spec) in self.entries.iter().enumerate() {
            if !spec.matches_weight(site.form.name())
                || !can_io(&spec.x_form, x_form)
                || !can_io(&spec.y_form, y_form)
                || !spec.dims_fit(site.m, site.n, site.k)
            {
                continue;
            }
            let kernel = AbiKernel {
                spec: Arc::clone(spec),
                call: Call::Picked {
                    m: site.m,
                    n: site.n,
                    k: site.k,
                    count,
                    stride,
                    offset,
                    repeat,
                    first: first.unwrap_or(0),
                    w_form: site.form,
                    w_bytes,
                },
            };
            let reads = [site.x, site.w, ids];
            drafts.push(Draft::new(kernel, reads, site.m * site.n).choice(choice));
        }
        (!drafts.is_empty()).then_some(drafts)
    }

    fn propose_dense(&self, tree: &Tree, at: T) -> Option<Vec<Draft>> {
        let node = tree.node(at);
        let rotated = tree.site::<Rotated>(at);
        let (x, w, turn, rot_block) = match rotated {
            Some(r) => (r.x, r.w, Some([r.suh, r.svh]), Some(r.block as usize)),
            None if node.term == Term::Op(Op::Matmul) => (node.args[0], node.args[1], None, None),
            None => return None,
        };
        let w_node = tree.node(w);
        if !tree.leaf(w) {
            return None;
        }
        let [n, k] = w_node.shape[..] else {
            return None;
        };
        let m = tree.elements(x) / k;
        if m == 0 {
            return None;
        }
        let turned = turn.is_some();
        if let Some([suh, svh]) = turn
            && (tree.elements(suh) != k
                || tree.elements(svh) != n
                || tree.node(suh).form.name() != "f32"
                || tree.node(svh).form.name() != "f32")
        {
            return None;
        }
        let (x_form, y_form, w_form) = (tree.node(x).form, node.form, w_node.form);
        let w_bytes = w_form.bytes(n * k);
        let mut drafts = Vec::new();
        for (choice, spec) in self.entries.iter().enumerate() {
            if rot_block.is_some_and(|b| b != spec.block)
                || spec.turned.is_some_and(|t| t != turned)
                || !spec.matches_weight(w_form.name())
                || !can_io(&spec.x_form, x_form)
                || !can_io(&spec.y_form, y_form)
                || !spec.dims_fit(m, n, k)
            {
                continue;
            }
            if turned && (!n.is_multiple_of(spec.block) || !k.is_multiple_of(spec.block)) {
                continue;
            }
            let (k2, book) = match (spec.k2, spec.book) {
                (Some(k2), Some(book)) => (k2, book),
                _ => match parse_trellis(w_form.name()) {
                    Some(pair) => pair,
                    None => continue,
                },
            };
            let kernel = AbiKernel {
                spec: Arc::clone(spec),
                call: Call::DenseCoded {
                    m,
                    n,
                    k,
                    k2,
                    book,
                    turned,
                    w_form,
                    w_bytes,
                },
            };
            let mut reads = vec![Read::Node(x), Read::Node(w)];
            if let Some([suh, svh]) = turn {
                reads.push(Read::Node(suh));
                reads.push(Read::Node(svh));
            }
            drafts.push(Draft::new(kernel, reads, m * n).choice(choice));
        }
        (!drafts.is_empty()).then_some(drafts)
    }

    fn propose_coded(&self, tree: &Tree, at: T) -> Option<Vec<Draft>> {
        let mut drafts = Vec::new();
        for (choice, spec) in self.entries.iter().enumerate() {
            let Some((site, reads)) = Coded::find_capped(tree, at, spec.block) else {
                continue;
            };
            if !spec.matches_weight(site.form.name())
                || !spec.dims_fit(site.rows, site.n, site.k)
                || spec.turned.is_some_and(|t| t != site.turned)
                || spec.post.is_some_and(|p| p != site.post)
            {
                continue;
            }
            let x_name = if site.x_bf16 { "bf16" } else { "f32" };
            let y_name = if site.y_bf16 { "bf16" } else { "f32" };
            if spec.x_form != x_name || spec.y_form != y_name {
                continue;
            }
            if let Some(ref o_want) = spec.o_form {
                let o_name = if site.o_bf16 { "bf16" } else { "f32" };
                if o_want != o_name {
                    continue;
                }
            }
            let (k2, book) = match (spec.k2, spec.book) {
                (Some(k2), Some(book)) => (k2, book),
                _ => match parse_trellis(site.form.name()) {
                    Some(pair) => pair,
                    None => continue,
                },
            };
            let kernel = AbiKernel {
                spec: Arc::clone(spec),
                call: Call::Coded { site, k2, book },
            };
            let reads: Vec<Read> = reads.into_iter().map(Read::Node).collect();
            drafts.push(Draft::new(kernel, reads, site.rows * site.n).choice(choice));
        }
        (!drafts.is_empty()).then_some(drafts)
    }

    fn propose_attend(&self, tree: &Tree, at: T) -> Option<Vec<Draft>> {
        let node = tree.node(at);
        let Term::Op(Op::Attend(a)) = &node.term else {
            return None;
        };
        if !a.ragged || a.sinks || a.rel_bias {
            return None;
        }
        let (q, k, v) = (node.args[0], node.args[1], node.args[2]);
        let &[rows, heads, q_width] = &tree.node(q).shape[..] else {
            return None;
        };
        let &[_, _, kv_heads, k_width] = &tree.node(k).shape[..] else {
            return None;
        };
        let &[_, _, v_kv_heads, v_width] = &tree.node(v).shape[..] else {
            return None;
        };
        if k_width != q_width || v_kv_heads != kv_heads {
            return None;
        }
        let kept: &'static dyn Layout = match (&tree.node(k).term, &tree.node(v).term) {
            (Term::Op(Op::Append(ki)), Term::Op(Op::Append(vi))) => {
                let (_, kl, kc) = tree.kept_layout(*ki)?;
                let (_, vl, vc) = tree.kept_layout(*vi)?;
                if kl != vl || kc != vc {
                    return None;
                }
                kl
            }
            (Term::Op(Op::Append(_)), _) | (_, Term::Op(Op::Append(_))) => return None,
            _ => DENSE,
        };
        let (ids, picks) = match a.ids_arg() {
            Some(i) => {
                let ids = node.args[i];
                (Some(ids), *tree.node(ids).shape.last()?)
            }
            None => (None, 0),
        };
        let keys = tree.node(k).extents[1];
        let (back, ahead) = a.mask.window(u32::MAX as usize);
        let seen_cap = if picks > 0 { picks } else { keys.most() };
        let seen = seen_cap.min(back.saturating_add(ahead).saturating_add(1));
        let paged = kept.page().is_some();
        let (q_form, k_form, v_form, y_form) = (
            tree.node(q).form,
            tree.node(k).form,
            tree.node(v).form,
            node.form,
        );
        let mut drafts = Vec::new();
        for (choice, spec) in self.entries.iter().enumerate() {
            if spec.picked.is_some_and(|p| p != a.picked)
                || spec.paged.is_some_and(|p| p != paged)
                || !spec.m.fits(rows)
                || !spec.q_width.fits(q_width)
                || !spec.v_width.fits(v_width)
                || !spec.matches_weight(k_form.name())
                || !spec.matches_weight(v_form.name())
                || !can_io(&spec.x_form, q_form)
                || !can_io(&spec.y_form, y_form)
            {
                continue;
            }
            let call = AttendCall {
                rows,
                keys,
                seen,
                heads,
                kv_heads,
                q_width,
                v_width,
                picks,
                back,
                scale: a.scale,
                kept,
                k_form,
                v_form,
            };
            let kernel = AbiKernel {
                spec: Arc::clone(spec),
                call: Call::Attend(call),
            };
            let mut reads = vec![
                Read::Node(q),
                Read::Node(k),
                Read::Node(v),
                Read::Node(node.args[3]),
                Read::Node(node.args[4]),
            ];
            if let Some(ids) = ids {
                reads.push(Read::Node(ids));
            }
            let len = rows * heads * v_width;
            drafts.push(Draft::new(kernel, reads, len).choice(choice));
        }
        (!drafts.is_empty()).then_some(drafts)
    }
}

impl Propose for PackRule {
    fn at(&self, tree: &Tree, at: T) -> Option<Vec<Draft>> {
        match self.kind {
            AbiKind::Matmul => self.propose_matmul(tree, at),
            AbiKind::PickedMatmul => self.propose_picked(tree, at),
            AbiKind::DenseCoded => self.propose_dense(tree, at),
            AbiKind::Coded => self.propose_coded(tree, at),
            AbiKind::Attend => self.propose_attend(tree, at),
        }
    }

    fn fast(&self) -> bool {
        true
    }

    fn lacks(&self) -> &'static [Backend] {
        self.lacks
    }
}
