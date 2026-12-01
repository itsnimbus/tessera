//! The split-width radix top-k site and kernels for wide rows.

use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::module::Target;
use tessera_lower::{
    Draft, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Tree, load_key, sites,
};

const LANES: usize = 32;
const MAX_SPLITS: usize = 64;
/// The route kernels take each smaller `k`.
const MIN_K: usize = 33;
const MIN_WIDTH: usize = 4096;
const MIN_ROW_ROWS: usize = 64;
const MIN_ROW_WIDTH: usize = 16_384;
/// Thread groups one launch aims for.
const TARGET_GROUPS: usize = 128;
/// The most splits the target gives.
const TARGET_SPLITS: usize = 32;
/// Entries each split holds at least.
const SPLIT_WIDTH: usize = 2048;
/// Tie words the load estimate counts.
const TIE_WORDS: usize = 2048;

tessera_lower::knob!("fast_top_k", "target_ctas", 1, 1024);
tessera_lower::knob!("fast_top_k", "splits", 1, MAX_SPLITS as u64);
tessera_lower::knob!("fast_top_k", "min_width", 1024, 1_048_576);
tessera_lower::knob!("fast_top_k", "min_k", 2, 2048);
tessera_lower::knob!("fast_top_k", "row_min_rows", 1, 4096);
tessera_lower::knob!("fast_top_k", "row_min_width", 1024, 1_048_576);
tessera_lower::knob!("fast_top_k", "split_width", 256, 65_536);
tessera_lower::knob!("fast_top_k", "target_splits", 1, MAX_SPLITS as u64);

tessera_lower::kernel_base! {
    abstract {
        // Names for the histogram, filter, finish and row kernels.
        names: [&'static str; 4],
        entries: [&'static str; 4],
    }
    concrete {
        // Each thread owns eight bins of one digit.
        bins: TOPK_BINS = 2048;
        threads: TOPK_THREADS = 256;
        max_splits: TOPK_MAX_SPLITS = MAX_SPLITS;
        // Tied entries one row keeps in scratch.
        cand_cap: TOPK_CAND_CAP = 65536;
        // Entries the row kernel holds in shared memory.
        row_buf: TOPK_ROW_BUF = 3840;
        max_k: TOPK_MAX_K = 2048;
        // Fewest groups one unit holds, for each kernel.
        hist_groups: TOPK_HIST_GROUPS = 4, knob 1..=6;
        filter_groups: TOPK_FILTER_GROUPS = 4, knob 1..=5;
        finish_groups: TOPK_FINISH_GROUPS = 2, knob 1..=6;
        row_groups: TOPK_ROW_GROUPS = 3, knob 1..=6;
    }
}

/// The base sizes its launches and buffers from each value.
const fn required(_: &Port) -> &'static [&'static str] {
    &[
        "bins",
        "threads",
        "max_splits",
        "cand_cap",
        "row_buf",
        "max_k",
    ]
}

const BINS: usize = tessera_lower::module::at(&DEFINES, "bins");
const THREADS: usize = tessera_lower::module::at(&DEFINES, "threads");
const SPLITS: usize = tessera_lower::module::at(&DEFINES, "max_splits");
const CAND_CAP: usize = tessera_lower::module::at(&DEFINES, "cand_cap");
const ROW_BUF: usize = tessera_lower::module::at(&DEFINES, "row_buf");
const MAX_K: usize = tessera_lower::module::at(&DEFINES, "max_k");

const HIST: usize = 0;
const FILTER: usize = 1;
const FINISH: usize = 2;
const ROW: usize = 3;

/// One backend's file and its values after knobs.
#[derive(Clone, Copy, Debug)]
struct Text {
    port: &'static Port,
    tune: Tune,
}

impl Text {
    /// The text's value of the define at `slot`.
    fn read(&self, slot: usize) -> usize {
        self.tune.0[slot].expect("the text reads each define")
    }

    fn threads(&self) -> usize {
        self.read(THREADS)
    }

    fn warps(&self) -> usize {
        self.threads() / LANES
    }

    /// Header words of one candidate row.
    fn header(&self) -> usize {
        4 + 2 * self.read(SPLITS)
    }

    fn cand_stride(&self, k: usize) -> usize {
        self.header() + 2 * k + 2 * self.read(CAND_CAP)
    }

    /// Histogram words of each split of `rows`.
    fn hist_words(&self, rows: usize, splits: usize) -> usize {
        rows * splits * self.read(BINS)
    }

    /// The load of one group for each split.
    fn split_load(
        &self,
        rows: usize,
        width: usize,
        splits: usize,
        read_words: &[usize],
        written_words: usize,
    ) -> Option<Load> {
        let trips = self.trips(width.div_ceil(splits));
        self.load(rows * splits, trips, 1024.0, read_words, written_words)
    }

    /// Candidate words a typical load moves for `rows`.
    fn cand_words(&self, rows: usize, k: usize) -> usize {
        rows * (self.header() + 2 * k + TIE_WORDS)
    }

    /// Shared words of the kernel `which`.
    fn shared(&self, which: usize) -> usize {
        let (bins, threads, warps) = (self.read(BINS), self.threads(), self.warps());
        match which {
            HIST => bins,
            FILTER => threads + 2 * warps + 8,
            FINISH => 2 * self.read(MAX_K) + bins + threads + warps + 8,
            _ => (2 * self.read(ROW_BUF)).max(bins) + threads + 2 * warps + 10,
        }
    }

    fn needs(&self, which: usize) -> Needs {
        self.port
            .module
            .needs(4 * self.shared(which), self.threads())
    }

    fn source(&self, which: usize) -> Source {
        self.port.source(self.tune, self.port.entries[which])
    }

    fn load(
        &self,
        groups: usize,
        trips: f64,
        flight: f64,
        read_words: &[usize],
        written_words: usize,
    ) -> Option<Load> {
        let mut load = Load {
            threads: groups * self.threads(),
            group: self.threads(),
            trips,
            flight,
            written: (4 * written_words) as f64,
            ..Load::default()
        };
        load.reads = read_words.iter().map(|&w| (4 * w) as f64).collect();
        Some(load)
    }

    fn launch(&self, step: &Step, across: usize, down: usize, counts: &[usize]) -> Vec<Launch> {
        let shape = Shape::Grid {
            across,
            down,
            threads: self.threads(),
        };
        vec![Launch::plain(step, counts, shape)]
    }

    /// Passes over `width` entries, four for each thread.
    fn trips(&self, width: usize) -> f64 {
        width.div_ceil(self.threads() * 4) as f64
    }
}

fn u32_only(_: &Topk, form: &dyn Stored) -> bool {
    form.name() == "u32"
}

/// Input 0 is the f32 rows, the scratch is u32.
fn rows_then_u32(_: &Topk, input: usize, form: &dyn Stored) -> bool {
    if input == 0 {
        form.name() == "f32"
    } else {
        form.name() == "u32"
    }
}

/// One of the file's four kernels, by `stage`.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.text.port.names[self.stage],
    sizes = self.counts(),
    accepts = rows_then_u32,
    emits = u32_only,
    work = self.work(),
    needs = self.text.needs(self.stage),
    order = Order::PerConfig,
    source = self.text.source(self.stage),
    launches = topk_launches,
    load = topk_load,
    load_key = load_key((self.stage, self.counts(), self.text.tune)),
    unproven,
)]
struct Topk {
    text: Text,
    stage: usize,
    rows: usize,
    width: usize,
    k: usize,
    splits: usize,
    first: usize,
    whole: usize,
}

impl Topk {
    /// The sizes the stage's entry takes, in order.
    fn counts(&self) -> Vec<usize> {
        let Self {
            rows,
            width,
            k,
            splits,
            first,
            whole,
            ..
        } = *self;
        match self.stage {
            HIST => vec![rows, width, splits],
            FILTER => vec![rows, width, k, splits],
            FINISH => vec![rows, width, k, splits, first, whole],
            _ => vec![rows, width, k, first, whole],
        }
    }

    fn work(&self) -> usize {
        match self.stage {
            HIST | FILTER => self.rows * self.width,
            FINISH => self.rows * self.k * 12,
            _ => self.rows * (self.width * 2 + self.k * 12),
        }
    }
}

fn topk_load(k: &Topk, _: usize) -> Option<Load> {
    let text = k.text;
    let whole = k.rows * k.width;
    let hist = text.hist_words(k.rows, k.splits);
    let cand = text.cand_words(k.rows, k.k);
    let picked = k.rows * k.k;
    match k.stage {
        HIST => text.split_load(k.rows, k.width, k.splits, &[whole], hist),
        FILTER => text.split_load(k.rows, k.width, k.splits, &[whole, hist], cand),
        FINISH => text.load(k.rows, 32.0, 256.0, &[cand], picked),
        _ => {
            let trips = text.trips(k.width * 2);
            text.load(k.rows, trips, 1024.0, &[whole, whole], picked)
        }
    }
}

fn topk_launches(k: &Topk, step: &Step) -> Vec<Launch> {
    let (across, down) = match k.stage {
        HIST | FILTER => (k.splits, k.rows),
        _ => (k.rows, 1),
    };
    k.text.launch(step, across, down, &k.counts())
}

/// Drafts the split or row kernels with `port`'s file.
pub fn check(tree: &Tree, at: T, port: &'static Port) -> Option<Result<Vec<Draft>, String>> {
    let sites::Top {
        x,
        rows,
        width,
        k,
        first,
        whole,
    } = tree.site(at)?;
    let target = Target {
        rows: rows as u64,
        chip: &tree.chip,
    };
    let text = Text {
        port,
        tune: port.tune(&tree.knobs, &target),
    };
    let min_k = tree.knobs.get("fast_top_k", "min_k").unwrap_or(MIN_K);
    if !(min_k..=text.read(MAX_K)).contains(&k) || rows == 0 || width <= k {
        return None;
    }
    let min_width = tree
        .knobs
        .get("fast_top_k", "min_width")
        .unwrap_or(MIN_WIDTH);
    if width < min_width {
        return None;
    }
    if tree.node(x).form.name() != "f32" {
        return Some(Err(format!(
            "input form {} (requires f32)",
            tree.node(x).form.name()
        )));
    }
    let target = tree
        .knobs
        .get("fast_top_k", "target_ctas")
        .unwrap_or(TARGET_GROUPS);
    let split_width = tree
        .knobs
        .get("fast_top_k", "split_width")
        .unwrap_or(SPLIT_WIDTH);
    let target_splits = tree
        .knobs
        .get("fast_top_k", "target_splits")
        .unwrap_or(TARGET_SPLITS);
    let max_splits = (width / split_width).clamp(1, text.read(SPLITS));
    let splits = tree
        .knobs
        .get("fast_top_k", "splits")
        .unwrap_or_else(|| (target / rows).clamp(1, max_splits.min(target_splits)))
        .clamp(1, max_splits);
    let stage = |stage, splits| Topk {
        text,
        stage,
        rows,
        width,
        k,
        splits,
        first,
        whole,
    };
    if splits < 2 {
        let min_row_rows = tree
            .knobs
            .get("fast_top_k", "row_min_rows")
            .unwrap_or(MIN_ROW_ROWS);
        let min_row_width = tree
            .knobs
            .get("fast_top_k", "row_min_width")
            .unwrap_or(MIN_ROW_WIDTH);
        if rows < min_row_rows || width < min_row_width {
            return None;
        }
        let row = stage(ROW, 1);
        return Some(Ok(vec![Draft::new(row, [Read::Node(x)], rows * k)]));
    }
    let hist_len = text.hist_words(rows, splits);
    let cand_len = rows * text.cand_stride(k);
    Some(Ok(vec![
        Draft::new(stage(HIST, splits), [Read::Node(x)], hist_len),
        Draft::new(
            stage(FILTER, splits),
            [Read::Node(x), Read::Draft(0)],
            cand_len,
        ),
        Draft::new(
            stage(FINISH, splits),
            [Read::Node(x), Read::Draft(1)],
            rows * k,
        ),
    ]))
}
