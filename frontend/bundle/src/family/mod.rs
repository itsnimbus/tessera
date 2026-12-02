//! Model families, each registered with `arch!`.

pub(crate) mod decoder;
pub mod encoder;
pub mod ergo;
pub mod ernie55;
#[cfg(test)]
mod ernie55_test;
pub mod flux2;
pub(crate) mod gemma4;
pub mod hy4;
pub(crate) mod inkling2;
pub mod kimi_k31;
#[cfg(test)]
mod kimi_k31_test;
pub mod mla;
#[cfg(test)]
mod mla_test;
pub mod qwen35;
pub(crate) mod qwen3_vl;
pub mod qwen4_exp;
pub mod tagger;
pub mod vae;

use crate::Overrides;
use std::error::Error;
use std::path::{Path, PathBuf};
use tessera_checkpoint::Offer;

pub(crate) type VisionOffer = (Option<PathBuf>, Box<dyn Offer>);

/// Locates vision weights from `--vision-path`, `sidecars`, or `dir`.
pub(crate) fn vision_offer(
    dir: &Path,
    manifest: Option<&str>,
    overrides: &Overrides,
    sidecars: &[&str],
    sentinel: &str,
) -> Result<Option<VisionOffer>, Box<dyn Error + Send + Sync>> {
    let has = |o: &dyn Offer| o.slices().iter().any(|s| s.name == sentinel);
    if let Some(path) = overrides.vision_path() {
        let offer = tessera_checkpoint::open(path, None)?;
        if !has(offer.as_ref()) {
            return Err(format!("{}: missing {sentinel}", path.display()).into());
        }
        return Ok(Some((Some(path.to_path_buf()), offer)));
    }
    for rel in sidecars {
        let sidecar = dir.join(rel);
        if sidecar.is_file()
            && let Ok(offer) = tessera_checkpoint::open(&sidecar, None)
            && has(offer.as_ref())
        {
            return Ok(Some((Some(sidecar), offer)));
        }
    }
    if let Ok(offer) = tessera_checkpoint::open(dir, manifest)
        && has(offer.as_ref())
    {
        return Ok(Some((None, offer)));
    }
    Ok(None)
}
