//! Native ROCm wave32 vectorized argmax rule for f32 and bf16.

use std::sync::OnceLock;
use tessera_device::{Backend, ROCM_LACKS, flatten_for, rocm_rule};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::{
    Draft, GUESS, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Tree, load_key, sites,
};

const KERNEL: &str = include_str!("rocm_argmax.cu");
const THREADS: usize = 256;
const SMEM: usize = 64;
const SPLIT_MIN_WIDTH: usize = 8192;

pub fn rocm_argmax_source() -> &'static str {
    static ROCM: OnceLock<&'static str> = OnceLock::new();
    ROCM.get_or_init(|| flatten_for(Backend::Rocm, "rocm_argmax.kernel", KERNEL))
}

fn accepts_in(bf16: bool, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => {
            form.name()
                == if bf16 {
                    BF16_FORM.name()
                } else {
                    F32_FORM.name()
                }
        }
        _ => form.name() == "u32",
    }
}

fn u32_out<K>(_: &K, form: &dyn Stored) -> bool {
    form.name() == "u32"
}

fn argmax_needs() -> Needs {
    Needs {
        lanes: 32,
        group_bytes: SMEM,
        group_threads: THREADS,
        compiler: true,
        lacks: ROCM_LACKS,
        ..Needs::default()
    }
}

fn grid_load(groups: usize, trips: usize, read_bytes: usize, write_bytes: usize) -> Option<Load> {
    Some(Load {
        threads: groups * THREADS,
        group: THREADS,
        trips: trips as f64,
        reads: vec![read_bytes as f64],
        written: write_bytes as f64,
        flight: THREADS as f64,
        group_bytes: SMEM as f64,
        ..Load::default()
    })
}

/// Single-launch vectorized ROCm argmax, one block per row.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "rocm_argmax_row",
    sizes = [self.rows, self.width],
    work = self.rows * self.width,
    guess = GUESS * 0.25,
    needs = argmax_needs(),
    accepts = accepts_row,
    emits = u32_out,
    source = Source::rocm(rocm_argmax_source(), "rocm_argmax_row"),
    launches = row_launches,
    load = row_load,
    load_key = load_key((self.rows, self.width, self.bf16)),
)]
struct ArgmaxRow {
    rows: usize,
    width: usize,
    first: usize,
    whole: usize,
    bf16: bool,
}

fn accepts_row(k: &ArgmaxRow, i: usize, f: &dyn Stored) -> bool {
    accepts_in(k.bf16, i, f)
}

fn row_launches(k: &ArgmaxRow, s: &Step) -> Vec<Launch> {
    let counts = [k.rows, k.width, k.first, k.whole, usize::from(k.bf16)];
    let shape = Shape::Grid {
        across: k.rows,
        down: 1,
        threads: THREADS,
    };
    vec![Launch::plain(s, &counts, shape)]
}

fn row_load(k: &ArgmaxRow, _: usize) -> Option<Load> {
    let elem = if k.bf16 { 2 } else { 4 };
    let stride = if k.bf16 { 2048 } else { 1024 };
    grid_load(
        k.rows,
        k.width.div_ceil(stride),
        elem * k.rows * k.width,
        4 * k.rows,
    )
}

/// Stage 1 vectorized split-width argmax across chunk peaks.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "rocm_argmax_part",
    sizes = [self.rows, self.width, self.parts],
    work = self.rows * self.width,
    guess = GUESS * 0.25,
    needs = argmax_needs(),
    accepts = accepts_part,
    emits = u32_out,
    source = Source::rocm(rocm_argmax_source(), "rocm_argmax_part"),
    launches = part_launches,
    load = part_load,
    load_key = load_key((self.rows, self.width, self.parts, self.bf16)),
)]
struct ArgmaxPart {
    rows: usize,
    width: usize,
    parts: usize,
    bf16: bool,
}

fn accepts_part(k: &ArgmaxPart, i: usize, f: &dyn Stored) -> bool {
    accepts_in(k.bf16, i, f)
}

fn part_launches(k: &ArgmaxPart, s: &Step) -> Vec<Launch> {
    let counts = [k.rows, k.width, k.parts, usize::from(k.bf16)];
    let shape = Shape::Grid {
        across: k.parts,
        down: k.rows,
        threads: THREADS,
    };
    vec![Launch::plain(s, &counts, shape)]
}

fn part_load(k: &ArgmaxPart, _: usize) -> Option<Load> {
    let elem = if k.bf16 { 2 } else { 4 };
    let stride = if k.bf16 { 2048 } else { 1024 };
    let chunk = k.width.div_ceil(k.parts).div_ceil(stride);
    grid_load(
        k.rows * k.parts,
        chunk,
        elem * k.rows * k.width,
        4 * k.rows * k.parts,
    )
}

/// Stage 2 argmax reduction across split-width chunk peaks.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "rocm_argmax_fin",
    sizes = [self.rows, self.width, self.parts],
    work = self.rows * self.parts,
    guess = GUESS * 0.25,
    needs = argmax_needs(),
    accepts = accepts_fin,
    emits = u32_out,
    source = Source::rocm(rocm_argmax_source(), "rocm_argmax_fin"),
    launches = fin_launches,
    load = fin_load,
    load_key = load_key((self.rows, self.parts, self.bf16)),
)]
struct ArgmaxFin {
    rows: usize,
    width: usize,
    parts: usize,
    first: usize,
    whole: usize,
    bf16: bool,
}

fn accepts_fin(k: &ArgmaxFin, i: usize, f: &dyn Stored) -> bool {
    accepts_in(k.bf16, i, f)
}

fn fin_launches(k: &ArgmaxFin, s: &Step) -> Vec<Launch> {
    let counts = [
        k.rows,
        k.width,
        k.parts,
        k.first,
        k.whole,
        usize::from(k.bf16),
    ];
    let shape = Shape::Grid {
        across: k.rows,
        down: 1,
        threads: THREADS,
    };
    vec![Launch::plain(s, &counts, shape)]
}

fn fin_load(k: &ArgmaxFin, _: usize) -> Option<Load> {
    let elem = if k.bf16 { 2 } else { 4 };
    grid_load(
        k.rows,
        k.parts.div_ceil(THREADS),
        (4 + elem) * k.rows * k.parts,
        4 * k.rows,
    )
}

fn check_argmax(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let sites::Top {
        x,
        rows,
        width,
        k,
        first,
        whole,
    } = tree.site(at)?;
    if k != 1 || rows == 0 || width == 0 {
        return None;
    }
    let form = tree.node(x).form.name();
    let bf16 = if form == F32_FORM.name() {
        false
    } else if form == BF16_FORM.name() {
        true
    } else {
        return Some(Err(format!("rocm_argmax unsupported form {form}")));
    };
    if rows < 32 && width > SPLIT_MIN_WIDTH {
        let parts = (80 / rows).clamp(2, width.div_ceil(1024)).min(64);
        return Some(Ok(vec![
            Draft::new(
                ArgmaxPart {
                    rows,
                    width,
                    parts,
                    bf16,
                },
                [x],
                rows * parts,
            ),
            Draft::new(
                ArgmaxFin {
                    rows,
                    width,
                    parts,
                    first,
                    whole,
                    bf16,
                },
                [Read::Node(x), Read::Draft(0)],
                rows,
            ),
        ]));
    }
    Some(Ok(vec![Draft::new(
        ArgmaxRow {
            rows,
            width,
            first,
            whole,
            bf16,
        },
        [x],
        rows,
    )]))
}

rocm_rule!("rocm_argmax", check = check_argmax);
