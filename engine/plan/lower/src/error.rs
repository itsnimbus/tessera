use crate::Term;
use crate::select::Rejection;
use tessera_graph::{Parts, Shape};

/// Ops with no lowering rule.
#[derive(Debug, thiserror::Error)]
pub enum Unsupported {
    #[error("entry {0} has no lowering rule")]
    Entry(usize),
    #[error("another entry's input has no lowering rule")]
    EntryInput,
    #[error("kept rows along a computed axis has no lowering rule")]
    KeptRows,
    #[error("node {node} reads an unsupported node has no lowering rule")]
    Unread { node: usize },
    #[error("node {node} reads a rotated weight other than as a matmul has no lowering rule")]
    Turned { node: usize },
    #[error("node {node} in {form} needs a 2-D weight, got {rank}-D")]
    TurnedRank {
        node: usize,
        form: &'static str,
        rank: usize,
    },
    #[error("node {node} in {form} needs rows of {align} has no lowering rule")]
    Align {
        node: usize,
        form: &'static str,
        align: usize,
    },
    #[error(
        "node {node} sums across ranks with no wire dtype; resolve it first has no lowering rule"
    )]
    Wire { node: usize },
    #[error("{0}")]
    Uncovered(Box<Uncovered>),
    #[error("any node: no rule crate is linked; add `use rules as _;` has no lowering rule")]
    Unlinked,
}

/// An uncovered node, its root, and its refused rules.
#[derive(Debug, thiserror::Error)]
#[error(
    "{term:?} over {shape:?} from {reads:?}{} has no lowering rule{}",
    under_text(.under),
    refused_text(.refused)
)]
pub struct Uncovered {
    pub term: Term,
    pub shape: Vec<usize>,
    pub reads: Vec<Vec<usize>>,
    pub under: Option<Term>,
    pub refused: Vec<Rejection>,
}

/// A size that does not fit this launch.
#[derive(Debug, thiserror::Error)]
pub enum Size {
    #[error("{0}")]
    Shape(Shape),
    #[error("axis {axis} of {shape} over {parts:?}")]
    Split {
        axis: usize,
        shape: Shape,
        parts: Parts,
    },
}

fn under_text(under: &Option<Term>) -> String {
    under
        .as_ref()
        .map_or_else(String::new, |t| format!(", under {t:?}"))
}

fn refused_text(refused: &[Rejection]) -> String {
    let mut out = String::new();
    for (i, r) in refused.iter().enumerate() {
        out += if i == 0 { " that runs here: " } else { "; " };
        out += &format!("{} ({})", r.rule, r.reason);
    }
    out
}
