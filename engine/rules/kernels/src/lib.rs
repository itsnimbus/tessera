//! Kernels and their lowering rules. Linking this crate registers them.

mod allow;
pub mod argmax;
pub mod attn_res;
pub mod batched;
mod by_sum;
mod cast;
mod causal;
pub mod gate;
pub mod gate_down;
pub mod gate_mm;
mod gather;
mod hadamard;
mod l2_clip;
pub mod lmhead;
mod log_scale;
mod mask;
pub mod mean;
pub mod neighbours;
mod norm;
mod radix;
pub mod rope;
pub mod route;
mod softmax;
mod softmax_lanes;
mod take;
pub mod topk;
mod view;

pub use hadamard::{BLOCK, spin, spin_inline};
pub use norm::rms_norm::RmsNorm;

use tessera_lower::form::{Load as Stored, plain, writable};
pub(crate) use tessera_lower::knob as __knob;
use tessera_work::{Load, Ops};

/// Coerces input and output forms to supported plain/writable float forms.
pub(crate) fn io_pair(
    in_form: &'static dyn Stored,
    out_form: &'static dyn Stored,
) -> (&'static dyn Stored, &'static dyn Stored) {
    (plain(in_form), writable(out_form))
}

/// Unique entry name for a kernel specialized on `(in_form, out_form)`.
pub(crate) fn io_name(base: &str, in_form: &dyn Stored, out_form: &dyn Stored) -> String {
    match (in_form.name(), out_form.name()) {
        ("f32", "f32") => format!("plan_{base}"),
        (a, b) => format!("plan_{base}_{a}_{b}"),
    }
}

/// Elements one wide load brings a lane.
pub(crate) const WIDE: u32 = 4;

/// Trips unrolled, so a lane keeps several loads in flight.
pub(crate) const AHEAD: u32 = 4;

/// A SIMD group per row. It reads each row twice.
pub(crate) fn per_lane_row(
    rows: usize,
    width: usize,
    lanes: usize,
    trip: Ops,
    shared: f64,
) -> Load {
    let all = 4.0 * (rows * width) as f64;
    Load {
        threads: rows * lanes,
        group: 256,
        trips: (width / (lanes * WIDE as usize)) as f64,
        trip,
        reads: vec![2.0 * all, shared],
        written: all,
        flight: (4 * WIDE * AHEAD) as f64,
        ..Load::default()
    }
}

/// One thread per row of `width`, reading each row twice.
pub(crate) fn per_row(rows: usize, width: usize, trip: Ops, shared: f64) -> Load {
    let all = 4.0 * (rows * width) as f64;
    Load {
        threads: rows,
        group: 256,
        trips: width as f64,
        trip,
        reads: vec![2.0 * all, shared],
        written: all,
        flight: 4.0,
        ..Load::default()
    }
}

fn shape_knob(tree: &tessera_lower::Tree, rows: usize, rule: &str, key: &str) -> Option<usize> {
    tree.knobs.at(
        rule,
        key,
        &tessera_lower::module::Target {
            rows: rows as u64,
            chip: &tree.chip,
        },
    )
}
