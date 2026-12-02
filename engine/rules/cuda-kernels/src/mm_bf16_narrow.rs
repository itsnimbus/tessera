//! Streaming multi-row narrow BF16 matmul rule on CUDA.

use tessera_graph::Order;
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Draft, Kernel, Launch, Load, Needs, Ops, Shape, Source, Step, T, Tree, load_key,
};

mod site;

const THREADS: usize = 256;
const SMALL_M_MAX: usize = 32;
const MAX_N: usize = 16;
const MIN_K: usize = 64;
const MAX_ROWS: usize = 1 << 24;
const MAX_K: usize = 1 << 24;

const ELEM_ENTRIES: [&str; 4] = [
    "cuda_mm_bf16_narrow_elem_f32_f32",
    "cuda_mm_bf16_narrow_elem_f32_bf16",
    "cuda_mm_bf16_narrow_elem_bf16_f32",
    "cuda_mm_bf16_narrow_elem_bf16_bf16",
];

const ROW4_ENTRIES: [&str; 4] = [
    "cuda_mm_bf16_narrow_row4_f32_f32",
    "cuda_mm_bf16_narrow_row4_f32_bf16",
    "cuda_mm_bf16_narrow_row4_bf16_f32",
    "cuda_mm_bf16_narrow_row4_bf16_bf16",
];

const ROW16_ENTRIES: [&str; 4] = [
    "cuda_mm_bf16_narrow_row16_f32_f32",
    "cuda_mm_bf16_narrow_row16_f32_bf16",
    "cuda_mm_bf16_narrow_row16_bf16_f32",
    "cuda_mm_bf16_narrow_row16_bf16_bf16",
];

fn form_bf16(form: &dyn Stored) -> Option<bool> {
    match form.name() {
        n if n == F32_FORM.name() => Some(false),
        n if n == BF16_FORM.name() => Some(true),
        _ => None,
    }
}

fn nm_entry(m: usize, n: usize, x_bf16: bool, y_bf16: bool) -> &'static str {
    let io = usize::from(x_bf16) * 2 + usize::from(y_bf16);
    if m <= SMALL_M_MAX {
        ELEM_ENTRIES[io]
    } else if n <= 4 {
        ROW4_ENTRIES[io]
    } else {
        ROW16_ENTRIES[io]
    }
}

fn nm_smem(m: usize, n: usize) -> usize {
    if m <= SMALL_M_MAX {
        8 * 4
    } else if n <= 4 {
        8 * 4 * 4
    } else {
        8 * 16 * 4
    }
}

fn nm_grid(m: usize, n: usize) -> (usize, usize) {
    if m <= SMALL_M_MAX { (n, m) } else { (m, 1) }
}

/// Multi-row streaming narrow BF16 matmul with fused epilogues.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_mm_bf16_narrow",
    sizes = [self.m, self.n, self.k],
    work = self.m * self.n * self.k,
    accepts = nm_accepts,
    emits = nm_emits,
    needs = nm_needs(self),
    order = Order::PerConfig,
    source = nm_source(self),
    launches = nm_launches,
    shape = Shape::grid(nm_grid(self.m, self.n), THREADS),
    load = nm_load,
    load_key = load_key((
        self.m,
        self.n,
        self.k,
        self.mode,
        self.a.to_bits(),
        self.b.to_bits(),
        self.x_bf16,
        self.y_bf16,
        self.flags,
        self.tune,
    )),
    unproven,
)]
struct NarrowMm {
    m: usize,
    n: usize,
    k: usize,
    mode: u32,
    a: f32,
    b: f32,
    x_bf16: bool,
    y_bf16: bool,
    flags: u32,
    tune: base::Tune,
}

fn nm_accepts(k: &NarrowMm, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form_bf16(form) == Some(k.x_bf16),
        1 => form.name() == BF16_FORM.name(),
        2 if k.mode >= 5 => form_bf16(form) == Some((k.flags & 1) != 0),
        _ => false,
    }
}

fn nm_emits(k: &NarrowMm, form: &dyn Stored) -> bool {
    form_bf16(form) == Some(k.y_bf16)
}

fn nm_needs(k: &NarrowMm) -> Needs {
    PORT.module.needs(nm_smem(k.m, k.n), THREADS)
}

fn nm_source(k: &NarrowMm) -> Source {
    PORT.source(k.tune, nm_entry(k.m, k.n, k.x_bf16, k.y_bf16))
}

fn nm_load(k: &NarrowMm, _: usize) -> Option<Load> {
    let (across, down) = nm_grid(k.m, k.n);
    let groups = across * down;
    let x_elem = if k.x_bf16 { 2 } else { 4 };
    let y_elem = if k.y_bf16 { 2 } else { 4 };
    let o_elem = if (k.flags & 1) != 0 { 2 } else { 4 };
    let mut reads = vec![(2 * k.n * k.k) as f64, (x_elem * k.m * k.k) as f64];
    if k.mode == 5 {
        reads.push((o_elem * k.n) as f64);
    } else if k.mode == 6 {
        reads.push((o_elem * k.m * k.n) as f64);
    }
    let cols = if k.m <= SMALL_M_MAX { 1 } else { k.n };
    let x_loads = if k.x_bf16 { 1 } else { 2 };
    let trip = Ops {
        float: (8 * cols) as f64,
        int: (4 * cols) as f64,
        loads: (x_loads + cols) as f64,
        width: 16.0,
        fresh: 1.0,
        ..Ops::default()
    };
    Some(Load {
        threads: groups * THREADS,
        group: THREADS,
        trips: k.k as f64 / 2048.0,
        trip,
        reads,
        written: (y_elem * k.m * k.n) as f64,
        flight: 1024.0,
        ..Load::default()
    })
}

fn nm_launches(k: &NarrowMm, step: &Step) -> Vec<Launch> {
    let other = step.read(if k.mode >= 5 { 2 } else { 0 });
    vec![Launch {
        args: vec![
            step.read(0),
            step.read(1),
            other,
            step.out(),
            Arg::count(k.m),
            Arg::count(k.n),
            Arg::count(k.k),
            Arg::value(&k.mode),
            Arg::value(&k.a),
            Arg::value(&k.b),
            Arg::value(&k.flags),
        ],
        shape: k.shape().expect("a grid"),
    }]
}

fn propose(tree: &Tree, at: T, port: &'static base::Port) -> Option<Vec<Draft>> {
    let y_bf16 = form_bf16(tree.node(at).form)?;
    let site = site::match_site(tree, at)?;
    let mat = tree.node(site.mat);
    let (x, w) = (mat.args[0], mat.args[1]);
    if !tree.leaf(w) || tree.node(w).form.name() != BF16_FORM.name() {
        return None;
    }
    let x_bf16 = form_bf16(tree.node(x).form)?;
    let [n, k] = tree.node(w).shape[..] else {
        return None;
    };
    if n == 0 || n > MAX_N || !(MIN_K..=MAX_K).contains(&k) || !k.is_multiple_of(8) {
        return None;
    }
    if tree.node(x).shape.last() != Some(&k) || tree.node(at).shape.last() != Some(&n) {
        return None;
    }
    let total_x = tree.elements(x);
    if total_x == 0 || !total_x.is_multiple_of(k) {
        return None;
    }
    let m = total_x / k;
    if !(2..=MAX_ROWS).contains(&m) || tree.elements(at) != m.checked_mul(n)? {
        return None;
    }
    if u32::try_from(m).is_err()
        || u32::try_from(n).is_err()
        || u32::try_from(k).is_err()
        || m.checked_mul(k).is_none()
        || n.checked_mul(k).is_none()
    {
        return None;
    }
    let o_bf16 = site
        .other
        .and_then(|o| form_bf16(tree.node(o).form))
        .unwrap_or(false);
    let flags = u32::from(o_bf16) | site.round_flags;
    let target = Target {
        rows: m as u64,
        chip: &tree.chip,
    };
    let kernel = NarrowMm {
        m,
        n,
        k,
        mode: site.mode,
        a: site.a,
        b: site.b,
        x_bf16,
        y_bf16,
        flags,
        tune: port.tune(&tree.knobs, &target),
    };
    let reads = [x, w].into_iter().chain(site.other);
    Some(vec![Draft::new(kernel, reads, m * n)])
}

mod base {
    use super::{Draft, T, Tree, propose};

    const REQUIRED: &[&str] = &["threads"];

    tessera_lower::kernel_base! {
        abstract {}
        concrete {
            threads: NM_THREADS = 256;
        }
    }

    pub fn check(tree: &Tree, at: T, port: &'static Port) -> Option<Result<Vec<Draft>, String>> {
        propose(tree, at, port).map(Ok)
    }

    const fn required(_: &Port) -> &'static [&'static str] {
        REQUIRED
    }
}

tessera_lower::kernel_module! {
    file = "mm_bf16_narrow.cu",
    base = base,
    rule = "cuda_mm_bf16_narrow",
}
