use super::TARGET_GROUPS;
use tessera_lower::Knobs;

macro_rules! dtr_table {
    ($kernel:literal as $ty:ident) => {
        tessera_lower::knob_table! {
            kernel $kernel as $ty;
            splits, knob 1..=16, unset;
            split_max_rows = 32, knob 1..=64;
            small_rows = 2, knob 1..=16;
            mid_rows = 16, knob 2..=64;
            target_small = TARGET_GROUPS, knob 1..=1024;
            target_mid = TARGET_GROUPS, knob 1..=1024;
            target_large = 96, knob 1..=1024;
            split_cap_mid = 16, knob 1..=16;
            split_cap_large = 8, knob 1..=16;
            tile_rows, knob 8..=32, unset;
            tile8_max_rows = 8, knob 1..=32;
            tile16_max_rows = 16, knob 1..=64;
            prefill_min_rows = 17, knob 1..=1024;
            prefill_tile, knob 32..=128, unset;
            prefill_tile32_max_rows = 32, knob 1..=128;
            prefill_wide_rows = 64, knob 32..=2048;
            prefill_wide_cols = 2048, knob 128..=65536;
            prefill_large_rows = 128, knob 64..=2048;
            prefill_min_groups = 48, knob 1..=1024;
            min_blocks, knob 1..=16, unset;
            t8_min_blocks, knob 1..=16, unset;
            t16_min_blocks, knob 1..=16, unset;
            prep_min_blocks, knob 1..=16, unset;
            reduce_min_blocks, knob 1..=16, unset;
        }
    };
}

dtr_table!("trellis_mma" as MmaTune);
dtr_table!("trellis_turned" as TurnedTune);

tessera_lower::knob_table! {
    kernel "trellis_pre_sk" as PreSkTune;
    splits, knob 1..=16, unset;
    min_ibs = 8, knob 2..=64;
    max_base = 32, knob 1..=1024;
    mid_base = 16, knob 1..=256;
    target = 96, knob 1..=1024;
    cap_small = 8, knob 1..=16;
    cap_t128 = 4, knob 1..=16;
    cap = 6, knob 1..=16;
}

tessera_lower::knob_table! {
    kernel "picked_trellis" as PickedTune;
    chunk, knob 1..=4, unset;
    min_blocks, knob 1..=16, unset;
    gen_min_blocks, knob 1..=16, unset;
    group_min_rows = 32, knob 16..=512;
    group_bm32_per_expert = 12, knob 1..=256;
    group_bm16_per_expert = 4, knob 1..=256;
    pre_min_rows, knob 64..=65536, dynamic;
    pre_min_rows_per_expert = 24, knob 1..=1024;
    pre_bm, knob 64..=128, unset;
    pre_bm_rows_per_expert = 96, knob 1..=4096;
    prep_min_blocks, knob 1..=16, unset;
    pre_min_blocks, knob 1..=16, unset;
    evict, knob 0..=1, unset;
    split_k = 1, knob 1..=8;
    split_k_max_blocks = 0, knob 0..=1024;
    reduce_min_blocks, knob 1..=16, unset;
    pf_min_blocks, knob 1..=4, unset;
}

#[derive(Clone, Copy)]
pub(crate) enum DtrTune<'a> {
    Mma(MmaTune<'a>),
    Turned(TurnedTune<'a>),
}

macro_rules! dtr_methods {
    ($($name:ident -> $ret:ty;)*) => {
        impl<'a> DtrTune<'a> {
            $(pub(crate) fn $name(self) -> $ret {
                match self {
                    Self::Mma(t) => t.$name(),
                    Self::Turned(t) => t.$name(),
                }
            })*
        }
    };
}

impl<'a> DtrTune<'a> {
    pub(crate) fn of(knobs: &'a Knobs, rule: &str) -> Self {
        if rule == "trellis_turned" {
            Self::Turned(TurnedTune::of(knobs))
        } else {
            Self::Mma(MmaTune::of(knobs))
        }
    }
}

dtr_methods! {
    splits -> Option<usize>;
    split_max_rows -> usize;
    small_rows -> usize;
    mid_rows -> usize;
    target_small -> usize;
    target_mid -> usize;
    target_large -> usize;
    split_cap_mid -> usize;
    split_cap_large -> usize;
    tile_rows -> Option<usize>;
    tile8_max_rows -> usize;
    tile16_max_rows -> usize;
    prefill_min_rows -> usize;
    prefill_tile -> Option<usize>;
    prefill_tile32_max_rows -> usize;
    prefill_wide_rows -> usize;
    prefill_wide_cols -> usize;
    prefill_large_rows -> usize;
    prefill_min_groups -> usize;
    min_blocks -> Option<usize>;
    t8_min_blocks -> Option<usize>;
    t16_min_blocks -> Option<usize>;
    prep_min_blocks -> Option<usize>;
    reduce_min_blocks -> Option<usize>;
}
