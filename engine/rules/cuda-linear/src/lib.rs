//! CUDA MXFP8 and linear lowering rules.

mod bf16_n256;
#[cfg(test)]
mod bounds_test;
mod fp8_g128;
mod gemv_mxfp8;
mod mxfp8_decode;
mod mxfp8_k32;
mod mxfp8_prefill;

use tessera_device::epilogue::{EPI_SIGMOID, has_bias2, has_other};
use tessera_device::module_text as kernel_text;
use tessera_device::{Backend, io_defs, needs};
use tessera_graph::{Op, Order};
use tessera_linear::io::{epi_accepts, push_epi_reads, x_accepts};
use tessera_linear::{Epi, MmDims};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored, writable};
use tessera_lower::{
    Arg, Draft, Kernel, Launch, Load, Needs, Read, Shape, Step, T, Term, Tree, load_key,
};

tessera_lower::kernel_header!("mxfp8_k32_tc.cuh");

#[allow(clippy::too_many_arguments)]
pub(crate) fn pick_split_k(
    base: usize,
    min_base: usize,
    target: usize,
    chunks: usize,
    min_div: usize,
    max_ks: usize,
    m: usize,
    n: usize,
) -> usize {
    if base >= min_base || chunks < 4 {
        return 1;
    }
    let out_bytes = m.saturating_mul(n).saturating_mul(4).max(1);
    let by_l2 = (8 * 1024 * 1024) / out_bytes;
    let cap = (chunks / min_div).min(max_ks).min(by_l2).max(1);
    target.div_ceil(base).clamp(1, cap)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn mm_prefill_launches(
    step: &Step,
    shape: Shape,
    m: usize,
    n: usize,
    k: usize,
    ks: usize,
    mode: u32,
    always_epi: bool,
) -> Vec<Launch> {
    let args = if ks > 1 {
        vec![
            step.read(0),
            step.read(1),
            step.out(),
            Arg::count(m),
            Arg::count(n),
            Arg::count(k),
            Arg::count(ks),
        ]
    } else if !always_epi && mode == 0 {
        vec![
            step.read(0),
            step.read(1),
            step.out(),
            Arg::count(m),
            Arg::count(n),
            Arg::count(k),
        ]
    } else {
        let pick = |ok, i| step.read(if ok { i } else { 0 });
        vec![
            step.read(0),
            step.read(1),
            pick(has_other(mode), 2),
            pick(has_bias2(mode), 3),
            step.out(),
            Arg::count(m),
            Arg::count(n),
            Arg::count(k),
            Arg::value(&mode),
        ]
    };
    vec![Launch { args, shape }]
}

pub(crate) fn split_red_launches(
    step: &Step,
    shape: Shape,
    m: usize,
    n: usize,
    ks: usize,
    mode: u32,
) -> Vec<Launch> {
    let pick = |ok, i| step.read(if ok { i } else { 0 });
    vec![Launch {
        args: vec![
            step.read(0),
            pick(has_other(mode), 1),
            pick(has_bias2(mode), 2),
            step.out(),
            Arg::count(m),
            Arg::count(n),
            Arg::count(ks),
            Arg::value(&mode),
        ],
        shape,
    }]
}

pub(crate) fn split_red_load(
    m: usize,
    n: usize,
    ks: usize,
    mode: u32,
    y_bf16: bool,
    o_bf16: bool,
) -> Option<Load> {
    let y_elem = if y_bf16 { 2 } else { 4 };
    let mut reads = vec![(4 * ks * m * n) as f64];
    push_epi_reads(&mut reads, mode, o_bf16, m, n);
    let groups = (m * (n / 4)).div_ceil(256);
    Some(Load {
        threads: groups * 256,
        group: 256,
        trips: ks as f64,
        reads,
        written: (y_elem * m * n) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

/// Shared split-K reduction kernel for MXFP8 and BF16 narrow-N prefill.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.mxfp8 { "cuda_mm_mxfp8_reduce" } else { "cuda_mm_bf16_n256_reduce" },
    sizes = [self.m, self.n, self.ks],
    work = self.m * self.n * self.ks,
    accepts = split_red_accepts,
    emits = split_red_emits,
    needs = Needs {
        bf16_tile: !self.mxfp8,
        mxfp8_tile: self.mxfp8,
        ..needs(Backend::Cuda, 0, 256)
    },
    order = Order::PerConfig,
    source = split_red_source(self),
    launches = split_red_step_launches,
    shape = Shape::grid(((self.m * (self.n / 4)).div_ceil(256), 1), 256),
    load = split_red_step_load,
    load_key = load_key((self.mxfp8, self.m, self.n, self.ks, self.mode, self.y_bf16, self.o_bf16)),
    unproven,
)]
pub(crate) struct CudaSplitReduce {
    pub(crate) mxfp8: bool,
    pub(crate) m: usize,
    pub(crate) n: usize,
    pub(crate) ks: usize,
    pub(crate) mode: u32,
    pub(crate) y_bf16: bool,
    pub(crate) o_bf16: bool,
}

fn split_red_source(r: &CudaSplitReduce) -> tessera_lower::Source {
    let defs = io_defs(None, false, r.y_bf16, r.o_bf16);
    if r.mxfp8 {
        return mxfp8_prefill::mxfp8_prefill_source_with("cuda_mxfp8_reduce", defs);
    }
    let entry = match r.mode {
        0 => "cuda_bf16_n256_reduce_plain",
        EPI_SIGMOID => "cuda_bf16_n256_reduce_sig",
        _ => "cuda_bf16_n256_reduce_epi",
    };
    bf16_n256::bf16_n256_source_with(entry, defs)
}

fn split_red_accepts(r: &CudaSplitReduce, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == "f32",
        _ => epi_accepts(r.mode, input, 1, r.o_bf16, form),
    }
}

fn split_red_emits(r: &CudaSplitReduce, form: &dyn Stored) -> bool {
    x_accepts(r.y_bf16, form)
}

fn split_red_step_launches(r: &CudaSplitReduce, step: &Step) -> Vec<Launch> {
    split_red_launches(step, r.shape().expect("a grid"), r.m, r.n, r.ks, r.mode)
}

fn split_red_step_load(r: &CudaSplitReduce, _: usize) -> Option<Load> {
    split_red_load(r.m, r.n, r.ks, r.mode, r.y_bf16, r.o_bf16)
}

pub(crate) fn split_red_draft(
    mxfp8: bool,
    m: usize,
    n: usize,
    ks: usize,
    epi: &Epi,
    partial_draft: usize,
) -> Draft {
    let red = CudaSplitReduce {
        mxfp8,
        m,
        n,
        ks,
        mode: epi.mode,
        y_bf16: epi.y_bf16,
        o_bf16: epi.o_bf16,
    };
    let reads = [Read::Draft(partial_draft)]
        .into_iter()
        .chain(epi.other.map(Read::Node))
        .chain(epi.bias2.map(Read::Node));
    Draft::new(red, reads, m * n)
}

pub(crate) struct PrefillSite {
    pub(crate) x: T,
    pub(crate) w: T,
    pub(crate) m: usize,
    pub(crate) n: usize,
    pub(crate) k: usize,
    pub(crate) ks: usize,
    pub(crate) x_bf16: bool,
    pub(crate) form: &'static dyn Stored,
}

impl MmDims for PrefillSite {
    fn dims(&self) -> (usize, usize) {
        (self.m, self.n)
    }
}

pub(crate) struct MatmulSite {
    pub(crate) x_t: T,
    pub(crate) w_t: T,
    pub(crate) form: &'static dyn Stored,
    pub(crate) m: usize,
    pub(crate) n: usize,
    pub(crate) k: usize,
    pub(crate) x_bf16: bool,
    pub(crate) y_bf16: bool,
}

pub(crate) fn plain_bf16(form: &dyn Stored) -> Option<bool> {
    match form.name() {
        n if n == F32_FORM.name() => Some(false),
        n if n == BF16_FORM.name() => Some(true),
        _ => None,
    }
}

pub(crate) fn match_matmul(
    tree: &Tree,
    at: T,
    form_name: &str,
    k_mult: usize,
) -> Option<MatmulSite> {
    let node = tree.node(at);
    if node.term != Term::Op(Op::Matmul) {
        return None;
    }
    let [x_t, w_t] = node.args[..] else {
        return None;
    };
    if !tree.leaf(w_t) {
        return None;
    }
    let w_node = tree.node(w_t);
    if w_node.form.name() != form_name {
        return None;
    }
    let [n, k] = w_node.shape[..] else {
        return None;
    };
    if k == 0 || !k.is_multiple_of(k_mult) {
        return None;
    }
    let x_bf16 = plain_bf16(tree.node(x_t).form)?;
    let y_bf16 = plain_bf16(writable(node.form))?;
    let x_elems = tree.elements(x_t);
    if !x_elems.is_multiple_of(k) {
        return None;
    }
    let m = x_elems / k;
    if tree.elements(at) != m.checked_mul(n)? {
        return None;
    }
    Some(MatmulSite {
        x_t,
        w_t,
        form: w_node.form,
        m,
        n,
        k,
        x_bf16,
        y_bf16,
    })
}
