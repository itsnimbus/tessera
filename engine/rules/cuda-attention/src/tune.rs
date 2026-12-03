use super::{AttendKind, Tree};
use tessera_lower::module::Target;

tessera_lower::knob_table! {
    kernel "fast_mla_attend" as MlaTune;
    splits, knob 1..=32, unset;
    split_goal, knob 1..=2048, unset;
    split_cap = 32, knob 1..=32;
    min_blocks, knob 1..=16, unset;
    reduce_min_blocks, knob 1..=16, unset;
    reduce_threads = 160, knob 32..=1024;
    fp8_q = 0, knob 0..=1;
    i4_v512_min_rows = 16, knob 1..=128;
    i4_wide_min_heads = 32, knob 32..=128;
    host_stage_min_rows = 16, knob 0..=4096;
    host_stage_mb = 48, knob 1..=512;
}

tessera_lower::knob_table! {
    kernel "fast_mla_attend_64" as Mla64Tune;
    splits, knob 1..=32, unset;
    split_goal, knob 1..=2048, unset;
    split_cap = 32, knob 1..=32;
    min_blocks, knob 1..=16, unset;
    reduce_min_blocks, knob 1..=16, unset;
    reduce_threads = 160, knob 32..=1024;
    host_stage_min_rows = 16, knob 0..=4096;
    host_stage_mb = 48, knob 1..=512;
}

tessera_lower::knob_table! {
    kernel "fast_gqa_attend" as GqaTune;
    splits, knob 1..=32, unset;
    split_goal, knob 1..=2048, unset;
    split_cap = 32, knob 1..=32;
    min_blocks, knob 1..=16, unset;
    reduce_min_blocks, knob 1..=16, unset;
    reduce_threads = 128, knob 32..=256;
}

tessera_lower::knob_table! {
    kernel "fast_indexer" as IndexerTune;
    qt_small_rows = 8, knob 1..=4096;
    qt_long_keys = 32_768, knob 1024..=1_048_576;
    qt_short_tile = 256, knob 32..=4096;
    qt_mid_tile = 1024, knob 32..=4096;
    qt_long_tile = 2048, knob 32..=4096;
    min_blocks, knob 1..=16, unset;
    qt_min_rows = 2, knob 1..=65_536;
    qt_min_blocks, knob 1..=16, unset;
    tile_keys, knob 16..=4096, unset;
    small_rows = 4, knob 1..=4096;
    small_tile_keys = 64, knob 16..=4096;
    large_tile_keys = 256, knob 16..=4096;
    qt_tile_keys, knob 32..=4096, dynamic;
    fp8_q = 1, knob 0..=1;
}

#[derive(Clone, Copy)]
pub(super) enum AttendTune<'a> {
    Mla(MlaTune<'a>),
    Mla64(Mla64Tune<'a>),
    Gqa(GqaTune<'a>),
}

macro_rules! dispatch {
    ($self:expr, $method:ident) => {
        match $self {
            Self::Mla(t) => t.$method(),
            Self::Mla64(t) => t.$method(),
            Self::Gqa(t) => t.$method(),
        }
    };
}

impl<'a> AttendTune<'a> {
    pub(super) fn at(tree: &'a Tree, kind: AttendKind, rows: usize) -> Self {
        let target = Target {
            rows: rows as u64,
            chip: &tree.chip,
        };
        match kind {
            AttendKind::Mla => Self::Mla(MlaTune::at(&tree.knobs, target)),
            AttendKind::Mla64 => Self::Mla64(Mla64Tune::at(&tree.knobs, target)),
            AttendKind::Gqa => Self::Gqa(GqaTune::at(&tree.knobs, target)),
        }
    }

    pub(super) fn splits(self) -> Option<usize> {
        dispatch!(self, splits)
    }
    pub(super) fn split_goal(self) -> Option<usize> {
        dispatch!(self, split_goal)
    }
    pub(super) fn split_cap(self) -> usize {
        dispatch!(self, split_cap)
    }
    pub(super) fn min_blocks(self) -> Option<usize> {
        dispatch!(self, min_blocks)
    }
    pub(super) fn reduce_min_blocks(self) -> Option<usize> {
        dispatch!(self, reduce_min_blocks)
    }
    pub(super) fn reduce_threads(self) -> usize {
        dispatch!(self, reduce_threads)
    }

    pub(super) fn fp8_q(self) -> bool {
        match self {
            Self::Mla(t) => t.fp8_q() != 0,
            _ => false,
        }
    }

    pub(super) fn i4_v512_min_rows(self) -> usize {
        match self {
            Self::Mla(t) => t.i4_v512_min_rows(),
            _ => 16,
        }
    }

    pub(super) fn i4_wide_min_heads(self) -> usize {
        match self {
            Self::Mla(t) => t.i4_wide_min_heads(),
            _ => 32,
        }
    }

    pub(super) fn host_stage_min_rows(self) -> usize {
        match self {
            Self::Mla(t) => t.host_stage_min_rows(),
            Self::Mla64(t) => t.host_stage_min_rows(),
            Self::Gqa(_) => 0,
        }
    }

    pub(super) fn host_stage_mb(self) -> usize {
        match self {
            Self::Mla(t) => t.host_stage_mb(),
            Self::Mla64(t) => t.host_stage_mb(),
            Self::Gqa(_) => 48,
        }
    }
}

pub(super) fn split_count(kind: AttendKind, groups: usize, tune: AttendTune<'_>) -> usize {
    if let Some(n) = tune.splits() {
        return n;
    }
    let cap = tune.split_cap();
    if let Some(goal) = tune.split_goal() {
        return goal.div_ceil(groups.max(1)).next_power_of_two().min(cap);
    }
    let ends: &[usize] = match kind {
        AttendKind::Mla => &[8, 16, 64, 128],
        AttendKind::Mla64 => &[1, 2, 4, 8, 16],
        AttendKind::Gqa => &[16, 32, 64, 128],
    };
    (1usize << ends.iter().filter(|&&end| groups <= end).count()).min(cap)
}

pub(super) fn gqa_split_candidates(
    groups: usize,
    seen: usize,
    cap: usize,
    chip: &str,
    default: usize,
) -> Vec<usize> {
    let max_s = cap.min(seen.div_ceil(16)).max(1);
    let mut out = Vec::new();
    let push = |out: &mut Vec<usize>, s: usize| {
        if (1..=max_s).contains(&s) && !out.contains(&s) {
            out.push(s);
        }
    };
    if chip.starts_with("sm_121") {
        let g = groups.max(1);
        for target in [96usize, 48, 192, 144] {
            if target.is_multiple_of(g) {
                push(&mut out, target / g);
            }
        }
        if out.is_empty() && g < 48 {
            push(&mut out, 48usize.div_ceil(g));
        }
        push(&mut out, 1);
        if out.len() == 1 {
            push(&mut out, default.min(max_s));
        }
    } else {
        push(&mut out, default.min(max_s));
        push(&mut out, 1);
        for s in [4, 8, 12, 16, 24, 32] {
            push(&mut out, s);
        }
    }
    out
}

pub(super) fn indexer<'a>(tree: &'a Tree<'_>, rows: usize) -> IndexerTune<'a> {
    let target = Target {
        rows: rows as u64,
        chip: &tree.chip,
    };
    IndexerTune::at(&tree.knobs, target)
}
