use super::MmKind;
use tessera_linear::io::pick_divisor;
use tessera_lower::Knobs;

macro_rules! sk_knobs {
    ($kernel:literal as $name:ident $(, $extra:ident)*) => {
        tessera_lower::knob_table! {
            kernel $kernel as $name;
            splits, knob 1..=16, unset;
            min_blocks, knob 1..=16, unset;
            $($extra, knob 1..=16, unset;)*
            reduce_min_blocks, knob 1..=16, unset;
        }
    };
}
pub(super) use sk_knobs;

tessera_lower::knob_table! {
    kernel "fast_mm_bf16" as Bf16Tune;
    split_groups = 144, knob 0..=2048;
    target_groups = 320, knob 1..=2048;
    min_blocks, knob 1..=16, unset;
    ks2_min_blocks, knob 1..=16, unset;
}

sk_knobs!("fast_mm_bf16_sk" as Bf16SkTune);

tessera_lower::knob_table! {
    kernel "fast_mm_mxfp8" as Mxfp8Tune;
    wide_rows = 8, knob 1..=8;
    tall_rows = 32, knob 1..=32;
    target_groups = 144, knob 1..=2048;
    tall_min_groups = 160, knob 1..=2048;
    tall_target_groups = 192, knob 1..=2048;
    min_blocks, knob 1..=16, unset;
    wide_min_blocks, knob 1..=16, unset;
    tall_min_blocks, knob 1..=16, unset;
}

sk_knobs!(
    "fast_mm_mxfp8_sk" as Mxfp8SkTune,
    wide_min_blocks,
    tall_min_blocks
);

tessera_lower::knob_table! {
    kernel "fast_mm_int4_sk" as Int4SkTune;
    splits, knob 1..=16, unset;
}

tessera_lower::knob_table! {
    kernel "fast_mm_f32" as F32Tune;
    min_blocks, knob 1..=16, unset;
}

pub(super) fn fit_splits(want: Option<usize>, chunks: usize) -> Option<usize> {
    let want = want?;
    Some(pick_divisor(chunks, want, want))
}

impl MmKind {
    pub(super) fn min_blocks(self, knobs: &Knobs) -> Option<u32> {
        use MmKind::*;
        match self {
            Bf16 => Bf16Tune::of(knobs).min_blocks(),
            Bf16Split => Bf16Tune::of(knobs).ks2_min_blocks(),
            Bf16SplitK => Bf16SkTune::of(knobs).min_blocks(),
            F32Narrow => F32Tune::of(knobs).min_blocks(),
            Mxfp8 => Mxfp8Tune::of(knobs).min_blocks(),
            Mxfp8Split => Mxfp8SkTune::of(knobs).min_blocks(),
            Mxfp8Wide | Mxfp8Mid => Mxfp8Tune::of(knobs).wide_min_blocks(),
            Mxfp8WideSplit | Mxfp8MidSplit => Mxfp8SkTune::of(knobs).wide_min_blocks(),
            Mxfp8Tall | Mxfp8TallDbuf => Mxfp8Tune::of(knobs).tall_min_blocks(),
            Mxfp8TallSplit | Mxfp8TallDbufSplit => Mxfp8SkTune::of(knobs).tall_min_blocks(),
            _ => None,
        }
        .map(|v| v as u32)
    }

    pub(super) fn reduce_min_blocks(self, knobs: &Knobs) -> Option<u32> {
        use MmKind::*;
        match self {
            Bf16SplitK | Bf16TallSplit => Bf16SkTune::of(knobs).reduce_min_blocks(),
            Mxfp8Split | Mxfp8WideSplit | Mxfp8MidSplit | Mxfp8TallSplit | Mxfp8TallDbufSplit => {
                Mxfp8SkTune::of(knobs).reduce_min_blocks()
            }
            _ => None,
        }
        .map(|v| v as u32)
    }
}
