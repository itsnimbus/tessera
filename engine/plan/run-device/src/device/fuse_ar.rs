//! Peephole fusion of adjacent `AllReduce` and residual-add RMS norm steps.

use super::Runner;
use tessera_gpukit::device::Device;
use tessera_gpukit::launch::Launch;
use tessera_lower::kernels::AllReduce;
use tessera_lower::{Arg, Plan, Slot, Step};
use tessera_run::rank::wire;
use tessera_run::{AddNorm, Error};

fn slot_overlaps(a: Slot, b: Slot) -> bool {
    a.buffer == b.buffer && a.start() < b.start() + b.bytes() && b.start() < a.start() + a.bytes()
}

fn slot_same(a: Slot, b: Slot) -> bool {
    a.buffer == b.buffer && a.offset == b.offset && a.len == b.len && a.form.name() == b.form.name()
}

fn range_overlaps(live: &[(usize, usize)], slot: Slot, buf: u32) -> bool {
    if slot.buffer != buf {
        return false;
    }
    let (lo, hi) = (slot.start(), slot.start() + slot.bytes());
    live.iter().any(|&(a, b)| a < hi && lo < b)
}

fn subtract_slot(live: &mut Vec<(usize, usize)>, slot: Slot, buf: u32) {
    if slot.buffer != buf {
        return;
    }
    let (lo, hi) = (slot.start(), slot.start() + slot.bytes());
    let mut next = Vec::with_capacity(live.len() + 1);
    for &(a, b) in live.iter() {
        if hi <= a || lo >= b {
            next.push((a, b));
        } else {
            if a < lo {
                next.push((a, lo));
            }
            if hi < b {
                next.push((hi, b));
            }
        }
    }
    *live = next;
}

pub(super) fn slot_dead_after(plan: &Plan, after: usize, target: Slot) -> bool {
    let buf = target.buffer;
    let mut live = vec![(target.start(), target.start() + target.bytes())];
    let cur = &plan.steps[after];
    subtract_slot(&mut live, cur.write, buf);
    for &w in &cur.also {
        subtract_slot(&mut live, w, buf);
    }
    if live.is_empty() {
        return true;
    }
    for (off, s) in plan.steps[after + 1..].iter().enumerate() {
        let idx = after + 1 + off;
        for &(before, ref copy) in &plan.staged {
            if before == idx && copy.reads.iter().any(|&r| range_overlaps(&live, r, buf)) {
                return false;
            }
        }
        if s.reads.iter().any(|&r| range_overlaps(&live, r, buf)) {
            return false;
        }
        subtract_slot(&mut live, s.write, buf);
        for &w in &s.also {
            subtract_slot(&mut live, w, buf);
        }
        if live.is_empty() {
            return true;
        }
    }
    !plan
        .outputs
        .iter()
        .any(|o| range_overlaps(&live, o.slot, buf))
        && !plan
            .kept
            .iter()
            .any(|&(_, k)| range_overlaps(&live, k, buf))
}

/// Matches an `AllReduce` followed by a compatible add-RMS-norm step.
pub(super) fn match_add_norm<D: Device + Launch<Kernel = <D as Device>::Kernel>>(
    runner: &Runner<D>,
    order: &[(usize, Option<usize>, &Step)],
    at: usize,
) -> Result<Option<(usize, AddNorm)>, Error> {
    let (_, Some(_), step) = order[at] else {
        return Ok(None);
    };
    if step.kernel.name() != AllReduce::NAME || step.reads.len() != 1 {
        return Ok(None);
    }
    let Some(&(next_rel, Some(next_i), next)) = order.get(at + 1) else {
        return Ok(None);
    };
    if next.lane != step.lane
        || runner.resident[next_i]
        || runner.step_marked[next_i]
        || next.kernel.crosses()
        || next.kernel.staged().is_some()
        || runner
            .override_launch(next_i)
            .is_some_and(|o| !o.is_empty())
    {
        return Ok(None);
    }
    let launches = runner.base.launches(next_i)?;
    if launches.len() != 1 {
        return Ok(None);
    }
    let vals: Vec<u32> = launches[0].args.iter().filter_map(Arg::u32).collect();
    let ptr = |s: Slot| runner.buffer(s).device_ptr() + s.at(0) as u64;
    Ok(check_add_norm(&runner.base.plan, step, next_i, next, &vals, ptr).map(|a| (next_rel, a)))
}

pub(super) fn check_add_norm(
    plan: &Plan,
    step: &Step,
    next_i: usize,
    next: &Step,
    vals: &[u32],
    ptr: impl Fn(Slot) -> u64,
) -> Option<AddNorm> {
    let (save_sum, need_resid) = match next.kernel.name() {
        "block_add_norm_save" | "lane_add_norm_save" => (true, true),
        "block_add_norm" | "lane_add_norm" => (false, true),
        "block_norm" | "lane_norm" => (false, false),
        _ => return None,
    };
    let want_reads = 2 + usize::from(need_resid);
    if next.reads.len() != want_reads || next.also.len() != usize::from(save_sum) {
        return None;
    }
    let (src, ar_out) = (step.reads[0], step.write);
    let io_bf16 = match (src.form.name(), ar_out.form.name()) {
        ("f32", "f32") => false,
        ("bf16", "bf16") => true,
        _ => return None,
    };
    let io_name = if io_bf16 { "bf16" } else { "f32" };
    let (resid, weight) = if need_resid {
        let r = if slot_same(next.reads[0], ar_out) && !slot_overlaps(next.reads[1], ar_out) {
            next.reads[1]
        } else if slot_same(next.reads[1], ar_out) && !slot_overlaps(next.reads[0], ar_out) {
            next.reads[0]
        } else {
            return None;
        };
        if r.form.name() != io_name {
            return None;
        }
        (Some(r), next.reads[2])
    } else if slot_same(next.reads[0], ar_out) && !slot_overlaps(next.reads[1], ar_out) {
        (None, next.reads[1])
    } else {
        return None;
    };
    let out = next.write;
    let save = save_sum.then(|| next.also[0]);
    if out.form.name() != io_name || save.is_some_and(|s| s.form.name() != io_name) {
        return None;
    }
    let w_bf16 = match weight.form.name() {
        "f32" => false,
        "bf16" => true,
        _ => return None,
    };
    if resid.is_some_and(|r| slot_overlaps(out, r))
        || slot_overlaps(out, weight)
        || save.is_some_and(|s| slot_overlaps(s, weight) || slot_overlaps(s, out))
        || !slot_dead_after(plan, next_i, ar_out)
        || vals.len() != 3
    {
        return None;
    }
    let (rows, width, eps) = (vals[0] as usize, vals[1] as usize, f32::from_bits(vals[2]));
    if rows.checked_mul(width) != Some(ar_out.len) || weight.len != width {
        return None;
    }
    Some(AddNorm {
        from: ptr(src),
        resid: resid.map_or(0, &ptr),
        weight: ptr(weight),
        out: ptr(out),
        save: save.map(ptr),
        rows,
        width,
        eps,
        wire: wire(step),
        w_bf16,
        io_bf16,
    })
}
