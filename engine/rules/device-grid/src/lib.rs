//! Persistent-grid collectives and the resident whole-step decoder.

pub mod arx;
pub mod p2p;
#[cfg(test)]
mod p2p_test;
pub mod sums;
pub mod whole;
#[cfg(test)]
mod whole_test;

use tessera_device::resident;

use tessera_lower::{Knobs, module::Target};

/// Resolves launch settings without letting ranks choose different protocols.
fn settings<'a>(
    knobs: &'a Knobs,
    rule: &'a str,
    chip: &'a str,
    global: &[&str],
) -> Result<impl Fn(&str) -> Option<usize> + 'a, resident::Error> {
    for (spot, _) in knobs.entries() {
        let Some((key, scope)) = spot.split_once(',') else {
            continue;
        };
        let Some((owner, name)) = key.split_once(':') else {
            continue;
        };
        if owner == rule
            && (global.contains(&name) || scope.split(',').any(|q| q.starts_with("rows=")))
        {
            return Err(resident::Error::Plan(format!(
                "unsupported collective scope: {spot}"
            )));
        }
    }
    let target = Target { rows: 0, chip };
    Ok(move |key: &str| knobs.at(rule, key, &target))
}

/// Bytes of `prim::Timing` (`enabled`, `waited`, `moved`, `t0`, `t1`).
pub(crate) const TIMING_BYTES: usize = 40;

pub(crate) fn write_timed<D: tessera_gpukit::device::Device>(ctx: &D, ptr: u64, on: bool) {
    let _ = ctx.upload(ptr, &u64::from(on).to_ne_bytes());
}

/// Reads `[waited, moved]` ticks at `ptr`, returning seconds since `last`.
pub(crate) fn read_ticks<D: tessera_gpukit::device::Device>(
    ctx: &D,
    ptr: u64,
    last: &mut [u64; 2],
) -> Result<[f64; 2], resident::Error> {
    ctx.finish()?;
    let mut raw = [0u8; 16];
    ctx.download(ptr, &mut raw)?;
    let words = raw.as_chunks::<8>().0;
    let now = [u64::from_ne_bytes(words[0]), u64::from_ne_bytes(words[1])];
    let ticks = ctx.ticks();
    let spent = [0, 1].map(|i| now[i].wrapping_sub(last[i]) as f64 / ticks);
    *last = now;
    Ok(spent)
}
