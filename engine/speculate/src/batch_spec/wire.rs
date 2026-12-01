//! Wire codec and rank loop for batched speculative rounds.

use super::{Admitted, BatchCore};
use tessera_engine_comm::{Reader, Writer};
use tessera_engine_hooks::sample::Sampling;
use tessera_engine_hooks::{Error, Request};
use tessera_run::Error as RunError;

/// Latencies rank 0 measured last round, for every rank.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Timing {
    /// A whole step: verify rows and milliseconds.
    pub(crate) step: Option<(u32, f64)>,
    /// A verify: rows and milliseconds.
    pub(crate) verify: Option<(u32, f64)>,
    /// A draft: chained steps and milliseconds.
    pub(crate) draft: Option<(u32, f64)>,
    /// A commit: peeked streams and milliseconds.
    pub(crate) commit: Option<(u32, f64)>,
}

impl Timing {
    fn parts(&self) -> [Option<(u32, f64)>; 4] {
        [self.step, self.verify, self.draft, self.commit]
    }

    fn encode(&self, w: &mut Writer) {
        for part in self.parts() {
            match part {
                Some((n, ms)) => {
                    w.u32(1).u32(n).f64(ms);
                }
                None => {
                    w.u32(0);
                }
            }
        }
    }

    fn decode(r: &mut Reader) -> Option<Self> {
        let mut parts = [None; 4];
        for part in &mut parts {
            *part = match r.u32()? {
                0 => None,
                1 => Some((r.u32()?, r.f64()?)),
                _ => return None,
            };
        }
        let [step, verify, draft, commit] = parts;
        Some(Self {
            step,
            verify,
            draft,
            commit,
        })
    }
}

/// Shared coordinator and follower lifecycle for batched speculative loops.
pub(crate) trait RoundHost<'a> {
    fn core(&mut self) -> &mut BatchCore<'a>;
    fn is_busy(&self) -> bool;
    fn collect_cancelled(&self) -> Vec<u32>;
    fn admit_local(&mut self) -> Vec<Admitted>;
    fn retire_slots(&mut self, slots: &[u32]);
    fn take_timing(&mut self) -> Timing {
        Timing::default()
    }
    fn apply_timing(&mut self, _timing: Timing) {}
    fn run_round(&mut self, admitted: Vec<Admitted>, follower: bool) -> Result<(), Error>;
}

/// Executes one coordinator round on `host`.
pub(crate) fn drive_step<'a>(host: &mut impl RoundHost<'a>) -> Result<bool, Error> {
    host.core().target.settle()?;
    if !host.is_busy() {
        return Ok(false);
    }
    let cancelled = host.collect_cancelled();
    let admitted = host.admit_local();
    let timing = host.take_timing();
    let hash = host.core().hash;
    for a in &admitted {
        host.core()
            .target
            .set_slot_visual(a.slot, a.request.visual.clone());
    }
    if host.core().target.rank().is_some() {
        let msg = encode_round(hash, &cancelled, &admitted, timing);
        let _ = host.core().target.told(&msg)?;
    }
    host.apply_timing(timing);
    host.retire_slots(&cancelled);
    host.run_round(admitted, false)?;
    host.core().target.settle()?;
    Ok(true)
}

/// Runs the follower rank loop on `host`.
pub(crate) fn drive_follow<'a>(host: &mut impl RoundHost<'a>) -> Result<(), Error> {
    loop {
        let mine = host
            .core()
            .target
            .take_held()
            .map_or_else(Vec::new, |p| p.to_bytes());
        let Some(told) = host.core().target.told(&mine)? else {
            return Ok(());
        };
        let Some((want_hash, cancelled, admitted, timing)) = decode_round(&told) else {
            return Ok(());
        };
        if want_hash != host.core().hash {
            return Err(RunError::OutputsDisagree.into());
        }
        host.apply_timing(timing);
        host.retire_slots(&cancelled);
        host.run_round(admitted, true)?;
    }
}

/// Wire tag identifying a batched speculative round header.
const BATCH_STEP_TAG: u32 = 2;

pub(crate) fn encode_round(
    hash: u32,
    cancelled: &[u32],
    admitted: &[Admitted],
    timing: Timing,
) -> Vec<u8> {
    let mut w = Writer(Vec::new());
    w.u32(BATCH_STEP_TAG)
        .u32(hash)
        .u32s(cancelled)
        .u32(admitted.len() as u32);
    for a in admitted {
        w.u32(a.slot)
            .u32(a.skip as u32)
            .u32(a.request.max_tokens as u32)
            .u32s(&a.request.tokens)
            .u32s(&a.request.stop);
        a.request.sampling.encode(&mut w);
    }
    timing.encode(&mut w);
    w.0
}

pub(crate) type DecodedRound = (u32, Vec<u32>, Vec<Admitted>, Timing);

pub(crate) fn decode_round(bytes: &[u8]) -> Option<DecodedRound> {
    let mut r = Reader(bytes);
    if r.u32()? != BATCH_STEP_TAG {
        return None;
    }
    let hash = r.u32()?;
    let cancelled = r.u32s()?;
    let n = r.u32()? as usize;
    let mut admitted = Vec::with_capacity(n);
    for _ in 0..n {
        let slot = r.u32()?;
        let skip = r.u32()? as usize;
        let max_tokens = r.u32()? as usize;
        let tokens = r.u32s()?;
        let stop = r.u32s()?;
        let sampling = Sampling::decode(&mut r)?;
        admitted.push(Admitted {
            slot,
            skip,
            request: Request {
                tokens,
                max_tokens,
                stop,
                sampling,
                ..Request::default()
            },
            sink: None,
        });
    }
    let timing = Timing::decode(&mut r)?;
    Some((hash, cancelled, admitted, timing))
}
