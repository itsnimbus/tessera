//! Tile shape selection and tunable knobs for `tiled_metal`.

use tessera_lower::module::Target;
use tessera_lower::{Knobs, knob};

pub(crate) const BLOCK_8X64: (usize, usize, usize) = (8, 64, 64);
pub(crate) const BLOCK_32X32: (usize, usize, usize) = (32, 32, 32);
pub(crate) const BLOCK_64X32: (usize, usize, usize) = (64, 32, 32);
pub(crate) const BLOCK_32X64: (usize, usize, usize) = (32, 64, 32);
pub(crate) const BLOCK_64X64: (usize, usize, usize) = (64, 64, 32);

const MIN_ROWS: usize = 32;
const SMALL_M_MIN: usize = 7;
const WIDE_N_M_MIN: usize = 4;
const WIDE_N_MIN: usize = 8192;
const SMALL_M_TILE_MAX: usize = 16;
const SMALL_M_MIN_N: usize = 1024;
const SMALL_M_MIN_K: usize = 256;
const BIG_GROUPS: usize = 64;
const CAT_RMS_MIN_ROWS: usize = 512;

knob!("tiled_metal", "tile", 0, 5);
knob!("tiled_metal", "min_rows", 1, 64);
knob!("tiled_metal", "small_m_min", 1, 32);
knob!("tiled_metal", "wide_m_min", 1, 32);
knob!("tiled_metal", "small_tile_max", 1, 64);
knob!("tiled_metal", "big_groups", 1, 512);
knob!("tiled_metal", "cat_rms_min_rows", 32, 2048);

/// Tile shape variant for `TiledMetal`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum TileKind {
    T8x64,
    T32x32,
    T64x32,
    T32x64,
    T64x64,
}

impl TileKind {
    pub(crate) fn block(self) -> (usize, usize, usize) {
        match self {
            Self::T8x64 => BLOCK_8X64,
            Self::T32x32 => BLOCK_32X32,
            Self::T64x32 => BLOCK_64X32,
            Self::T32x64 => BLOCK_32X64,
            Self::T64x64 => BLOCK_64X64,
        }
    }
}

/// Resolved per-site schedule thresholds for `tiled_metal`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TiledPolicy {
    pub(crate) tile_override: usize,
    pub(crate) min_rows: usize,
    pub(crate) small_m_min: usize,
    pub(crate) wide_m_min: usize,
    pub(crate) small_tile_max: usize,
    pub(crate) big_groups: usize,
    pub(crate) cat_rms_min_rows: usize,
}

impl TiledPolicy {
    pub(crate) fn resolve(knobs: &Knobs, m: usize, chip: &str) -> Self {
        let target = Target {
            rows: m as u64,
            chip,
        };
        let get = |name, default| knobs.at("tiled_metal", name, &target).unwrap_or(default);
        Self {
            tile_override: get("tile", 0),
            min_rows: get("min_rows", MIN_ROWS),
            small_m_min: get("small_m_min", SMALL_M_MIN),
            wide_m_min: get("wide_m_min", WIDE_N_M_MIN),
            small_tile_max: get("small_tile_max", SMALL_M_TILE_MAX),
            big_groups: get("big_groups", BIG_GROUPS),
            cat_rms_min_rows: get("cat_rms_min_rows", CAT_RMS_MIN_ROWS),
        }
    }

    pub(crate) fn accepts_rows(self, m: usize, n: usize, k: usize) -> bool {
        if m >= self.min_rows {
            return true;
        }
        k >= SMALL_M_MIN_K
            && ((m >= self.small_m_min && n >= SMALL_M_MIN_N)
                || (m >= self.wide_m_min && n >= WIDE_N_MIN))
    }

    pub(crate) fn pick_tile(self, m: usize, n: usize) -> TileKind {
        match self.tile_override {
            1 => return TileKind::T8x64,
            2 => return TileKind::T32x32,
            3 => return TileKind::T64x32,
            4 => return TileKind::T32x64,
            5 => return TileKind::T64x64,
            _ => {}
        }
        if m < self.small_tile_max {
            TileKind::T8x64
        } else if n <= BLOCK_32X32.1 {
            TileKind::T32x32
        } else if m >= 512 && n > BLOCK_32X64.1 && n <= 128 {
            TileKind::T64x32
        } else if m >= BLOCK_64X64.0
            && m.div_ceil(BLOCK_64X64.0) * n.div_ceil(BLOCK_64X64.1) >= self.big_groups
        {
            TileKind::T64x64
        } else {
            TileKind::T32x64
        }
    }
}
