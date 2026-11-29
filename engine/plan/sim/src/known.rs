//! Tables for the machines these models were fitted on.

use crate::nvidia::gb10;
use crate::{Chip, Fit, Pool};

/// The name an Apple M3 Pro reports through Metal.
const M3_PRO: &str = "metal Apple M3 Pro";

/// The name an Apple M4 reports through Metal.
const M4: &str = "metal Apple M4";

/// Ryzen AI Max (Strix Halo) names reported by ROCm.
const RADEON_8060S: &str = "rocm Radeon 8060S";
const RADEON_8060S_GFX: &str = "rocm Radeon 8060S Graphics";

/// An Apple M3 Pro, through Metal. Its step varies twofold.
pub fn m3_pro() -> Pool {
    m3_pro_fit().pool(M3_PRO)
}

/// An Apple M4, through Metal.
pub(crate) fn m4() -> Pool {
    m4_fit().pool(M4)
}

/// A Radeon 8060S (Strix Halo `gfx1151`), through ROCm.
pub(crate) fn strix_halo() -> Pool {
    strix_halo_fit().pool(RADEON_8060S)
}

/// Registers and group memory share one store per core.
fn m3_pro_fit() -> Fit {
    Fit {
        floor: 3e-6,
        spawn: 9e-11,
        step: 3.2e-8,
        curve: 1.4e-8,
        rate: 3.8e11,
        wait: 3.1e-7,
        near: 6.5e-8,
        cache: 4e6,
        cached: 2.54e11,
        read: 1.28e11,
        scan: 8.5e10,
        write: 1.15e11,
        tile: 3.9e12,
        cores: 14.0,
        store: 320e3,
        resident: 1024.0,
        held: 128.0,
        shared: 3e-8,
        banked: 1.8e11,
        mma: 5e-10,
        spill: 3.2e-7,
    }
}

fn tuned_fit(timing: [f64; 4], mem: [f64; 4], bus: [f64; 5], shared: [f64; 2]) -> Fit {
    let mut f = m3_pro_fit();
    (f.floor, f.spawn, f.step, f.curve) = (timing[0], timing[1], timing[2], timing[3]);
    (f.rate, f.wait, f.near, f.cached) = (mem[0], mem[1], mem[2], mem[3]);
    (f.read, f.scan, f.write, f.tile, f.cores) = (bus[0], bus[1], bus[2], bus[3], bus[4]);
    (f.shared, f.mma) = (shared[0], shared[1]);
    f
}

/// Apple M4 constants from Metal micro-probes.
fn m4_fit() -> Fit {
    tuned_fit(
        [2.8e-6, 3.1e-11, 2.5e-8, 1.24e-8],
        [3.65e11, 2.56e-7, 5.7e-8, 7.8e11],
        [1.02e11, 7.5e10, 9.0e10, 3.08e12, 10.0],
        [2.3e-8, 4.0e-10],
    )
}

/// Radeon 8060S (`gfx1151`) constants from ROCm micro-probes.
fn strix_halo_fit() -> Fit {
    tuned_fit(
        [7.4e-6, 6e-12, 1.0e-8, 2.4e-8],
        [2.0e12, 3.35e-7, 4.3e-8, 3.24e11],
        [2.23e11, 1.19e11, 2.04e11, 1.5e13, 40.0],
        [2.5e-8, 4.0e-10],
    )
}

/// The table's constants for a pool device, if any.
pub(crate) fn fit(device: &str) -> Option<Fit> {
    match device {
        M3_PRO => Some(m3_pro_fit()),
        M4 => Some(m4_fit()),
        RADEON_8060S | RADEON_8060S_GFX => Some(strix_halo_fit()),
        _ => None,
    }
}

/// The table for a runner's device name.
pub fn known(device: &str) -> Option<Box<dyn Chip>> {
    if device == RADEON_8060S_GFX {
        return Some(Box::new(strix_halo_fit().pool(device)));
    }
    let chips: [Box<dyn Chip>; 4] = [
        Box::new(gb10()),
        Box::new(m3_pro()),
        Box::new(m4()),
        Box::new(strix_halo()),
    ];
    chips.into_iter().find(|c| c.name() == device)
}

/// A generic chip model from driver-reported specs.
pub fn generic(
    backend: &str,
    name: &str,
    units: usize,
    bandwidth: f64,
    group_bytes: usize,
) -> Option<Box<dyn Chip>> {
    if units == 0 || bandwidth <= 0.0 {
        return None;
    }
    match backend {
        "cuda" => Some(Box::new(crate::nvidia::scaled(
            name,
            units,
            bandwidth,
            group_bytes,
        ))),
        "metal" | "rocm" => {
            let (mut fit, [r, s, w]) = match backend {
                "metal" => (m4_fit(), [0.85, 0.60, 0.75]),
                _ => (strix_halo_fit(), [0.87, 0.46, 0.80]),
            };
            let scale = units as f64 / fit.cores;
            fit.cores = units as f64;
            fit.read = bandwidth * r;
            fit.scan = bandwidth * s;
            fit.write = bandwidth * w;
            fit.cached = (fit.cached * scale).max(bandwidth * 2.0);
            fit.rate *= scale;
            fit.tile *= scale;
            if backend == "rocm" && group_bytes > 0 {
                fit.store = 256e3 + group_bytes as f64;
            }
            Some(Box::new(fit.pool(name)))
        }
        _ => None,
    }
}
