//! Kernel ABI matching, launch generation and cost modelling.

use serde::Deserialize;
use std::path::PathBuf;
use std::sync::Arc;
use tessera_lower::form::Load as Stored;
use tessera_lower::sites::{Coded, Matmul, Picked};
use tessera_lower::{
    Backend, Draft, Kernel, Launch, Load, Needs, Ops, Propose, Read, Shape, Source, Step, T, Tree,
    load_key,
};

/// Supported kernel ABI families.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum AbiKind {
    Matmul,
    PickedMatmul,
    Coded,
}

impl AbiKind {
    pub(super) fn parse(abi: &str) -> Option<Self> {
        match abi {
            "matmul.v1" => Some(Self::Matmul),
            "picked_matmul.v1" => Some(Self::PickedMatmul),
            "coded.v1" => Some(Self::Coded),
            _ => None,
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
    pub w_form: String,
    pub y_form: String,
    pub o_form: Option<String>,
    pub tile: [usize; 2],
    pub threads: usize,
    pub dynamic_shared: usize,
    pub tensor_core: bool,
    pub m: Bound,
    pub n: Bound,
    pub k: Bound,
    pub turned: Option<bool>,
    pub post: Option<u32>,
    pub block: usize,
    pub bits: Option<u32>,
    pub book: Option<u32>,
    pub guess: Option<f64>,
}

impl AbiEntry {
    fn dims_fit(&self, m: usize, n: usize, k: usize) -> bool {
        self.m.fits(m) && self.n.fits(n) && self.k.fits(k)
    }

    fn grid(&self, m: usize, n: usize) -> Shape {
        Shape::Grid {
            across: n.div_ceil(self.tile[1]),
            down: m.div_ceil(self.tile[0]),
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

#[derive(Clone, Debug)]
enum Call {
    Matmul {
        m: usize,
        n: usize,
        k: usize,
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
        w_bytes: usize,
    },
    Coded {
        site: Coded,
        bits: u32,
        book: u32,
    },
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
            Call::Coded { site, bits, book } => {
                let args = site.args(step, *bits, *book);
                let shape = self.spec.grid(site.rows, site.n);
                vec![Launch { args, shape }]
            }
        }
    }

    fn shape(&self) -> Option<Shape> {
        let (m, n) = match &self.call {
            Call::Matmul { m, n, .. } | Call::Picked { m, n, .. } => (*m, *n),
            Call::Coded { site, .. } => (site.rows, site.n),
        };
        Some(self.spec.grid(m, n))
    }

    fn work(&self, _len: usize) -> f64 {
        let (m, n, k) = match &self.call {
            Call::Matmul { m, n, k, .. } | Call::Picked { m, n, k, .. } => (*m, *n, *k),
            Call::Coded { site, .. } => (site.rows, site.n, site.k),
        };
        (2 * m * n * k) as f64
    }

    fn sizes(&self) -> Vec<usize> {
        match &self.call {
            Call::Matmul { m, n, k, .. } => vec![*m, *n, *k],
            Call::Picked { m, n, k, count, .. } => vec![*m, *n, *k, *count],
            Call::Coded { site, .. } => vec![site.rows, site.n, site.k, site.count],
        }
    }

    fn guess(&self) -> f64 {
        self.spec.guess.unwrap_or(1e-11)
    }

    fn load(&self, _len: usize) -> Option<Load> {
        match &self.call {
            Call::Matmul { m, n, k, w_bytes } => {
                Some(self.spec.matmul_load(*m, *n, *k, *m, *w_bytes))
            }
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
            Call::Coded { site, .. } => Some(site.load(self.spec.block, self.spec.threads)),
        }
    }

    fn load_key(&self) -> Option<u64> {
        Some(match &self.call {
            Call::Matmul { m, n, k, w_bytes } => {
                load_key((self.spec.digest, 0u8, *m, *n, *k, *w_bytes))
            }
            Call::Picked {
                m,
                n,
                k,
                repeat,
                w_bytes,
                ..
            } => load_key((self.spec.digest, 1u8, *m, *n, *k, *repeat, *w_bytes)),
            Call::Coded { site, bits, book } => load_key((
                self.spec.digest,
                2u8,
                site.rows,
                site.n,
                site.k,
                site.count,
                site.turned,
                site.post,
                *bits,
                *book,
            )),
        })
    }

    fn accepts(&self, input: usize, form: &dyn Stored) -> bool {
        match &self.call {
            Call::Matmul { .. } => match input {
                0 => form_fits(&self.spec.x_form, form),
                1 => form_fits(&self.spec.w_form, form),
                _ => !form.narrow(),
            },
            Call::Picked { .. } => match input {
                0 => form_fits(&self.spec.x_form, form),
                1 => form_fits(&self.spec.w_form, form),
                2 => form.name() == "u32",
                _ => !form.narrow(),
            },
            Call::Coded { site, .. } => site.accepts(input, form),
        }
    }

    fn emits(&self, form: &dyn Stored) -> bool {
        match &self.call {
            Call::Matmul { .. } | Call::Picked { .. } => form_fits(&self.spec.y_form, form),
            Call::Coded { site, .. } => site.emits(form),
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
            if site.form.name() != spec.w_form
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
            if site.form.name() != spec.w_form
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
                    w_bytes,
                },
            };
            let reads = [site.x, site.w, ids];
            drafts.push(Draft::new(kernel, reads, site.m * site.n).choice(choice));
        }
        (!drafts.is_empty()).then_some(drafts)
    }

    fn propose_coded(&self, tree: &Tree, at: T) -> Option<Vec<Draft>> {
        let mut drafts = Vec::new();
        for (choice, spec) in self.entries.iter().enumerate() {
            let Some((site, reads)) = Coded::find(tree, at, spec.block) else {
                continue;
            };
            if site.form.name() != spec.w_form {
                continue;
            }
            if !spec.dims_fit(site.rows, site.n, site.k) {
                continue;
            }
            if spec.turned.is_some_and(|t| t != site.turned) {
                continue;
            }
            if spec.post.is_some_and(|p| p != site.post) {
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
            let (bits, book) = match (spec.bits, spec.book) {
                (Some(bits), Some(book)) => (bits, book),
                _ => match tessera_mem::trellis::parse_form(site.form.name()) {
                    Some((bits, book)) => (bits, book),
                    None => continue,
                },
            };
            let kernel = AbiKernel {
                spec: Arc::clone(spec),
                call: Call::Coded { site, bits, book },
            };
            let reads: Vec<Read> = reads.into_iter().map(Read::Node).collect();
            drafts.push(Draft::new(kernel, reads, site.rows * site.n).choice(choice));
        }
        (!drafts.is_empty()).then_some(drafts)
    }
}

impl Propose for PackRule {
    fn at(&self, tree: &Tree, at: T) -> Option<Vec<Draft>> {
        match self.kind {
            AbiKind::Matmul => self.propose_matmul(tree, at),
            AbiKind::PickedMatmul => self.propose_picked(tree, at),
            AbiKind::Coded => self.propose_coded(tree, at),
        }
    }

    fn fast(&self) -> bool {
        true
    }

    fn lacks(&self) -> &'static [Backend] {
        self.lacks
    }
}
