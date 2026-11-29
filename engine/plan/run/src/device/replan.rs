//! Plan switching: cached tables, binding, and kernel compilation.

use super::Runner;
use crate::Error;
use crate::cache::Prepared;
use crate::kernels;
use crate::marks;
use crate::paged;
use crate::rank::Sum;
use std::time::Instant;
use tessera_gpukit::device::{Device, cached_prefixed, cached_source};
use tessera_gpukit::launch::Launch;
use tessera_lower::Plan;
use tessera_mem::Buffer;

impl<D: Device + Launch<Kernel = <D as Device>::Kernel>> Runner<D> {
    /// Moves the active plan's tables into the plan cache.
    fn stash_plan(&mut self) {
        let id = self.base.plan.id;
        if id == 0 {
            return;
        }
        let (mut plan, mut launches) = (Plan::default(), Vec::new());
        self.base.swap(&mut plan, &mut launches);
        self.plans.insert(
            id,
            Prepared {
                plan,
                launches,
                kernels: std::mem::take(&mut self.kernels),
                planned: std::mem::take(&mut self.planned),
                entries: std::mem::take(&mut self.entries),
                uses: std::mem::take(&mut self.uses),
                waits: std::mem::take(&mut self.waits),
                resident: std::mem::take(&mut self.resident),
                planned_marked: std::mem::take(&mut self.planned_marked),
                step_marked: std::mem::take(&mut self.step_marked),
                attrs: std::mem::take(&mut self.attrs),
                range_dims: std::mem::take(&mut self.range_dims),
                bound_epoch: self.base.held.epoch(),
                bound_slots: self.base.held.bound_slots().to_vec(),
                ptrs: self.ptrs.clone(),
            },
        );
    }

    /// Installs a cached plan's tables as active.
    fn restore_plan(&mut self, mut c: Prepared<<D as Device>::Kernel>) {
        self.base.swap(&mut c.plan, &mut c.launches);
        (self.kernels, self.planned, self.entries, self.uses) =
            (c.kernels, c.planned, c.entries, c.uses);
        (
            self.waits,
            self.resident,
            self.planned_marked,
            self.step_marked,
        ) = (c.waits, c.resident, c.planned_marked, c.step_marked);
        (self.attrs, self.range_dims) = (c.attrs, c.range_dims);
    }

    /// Reads each step's compiled resource counts.
    fn read_attrs(&mut self, plan: &Plan, ids: Option<&[usize]>) {
        self.attrs = kernels::step_attrs(
            self.ctx,
            plan,
            &self.kernels,
            &self.resident,
            self.overrides.as_ref(),
            ids,
        );
    }

    /// Finishes switching to a plan whose kernels are already built.
    fn rebind(&mut self, plan: &Plan) -> Result<(), Error> {
        self.apply();
        if self.overrides.is_some() {
            self.read_attrs(plan, None);
        }
        self.sync_grid();
        self.ready(plan)?;
        self.dirty = false;
        Ok(())
    }

    /// Replans, pausing `sum` before any allocation or compilation.
    pub(crate) fn replan_with(
        &mut self,
        plan: &Plan,
        mut sum: Option<&mut (dyn Sum + 'static)>,
    ) -> Result<(), Error> {
        let pending = self.dirty || !self.retired.is_empty() || !self.evicted.is_empty();
        if !pending && plan.id != 0 && plan.id == self.base.plan.id {
            return Ok(());
        }
        if !pending
            && self.pager.is_none()
            && self.overrides.is_none()
            && plan.id != 0
            && self
                .plans
                .get(&plan.id)
                .is_some_and(|c| c.bound_epoch == self.base.held.epoch())
        {
            self.flush_stamps()?;
            let mut c = self.plans.remove(&plan.id).expect("checked above");
            self.base.beside = 0;
            self.stash_plan();
            self.base
                .held
                .restore_bound(std::mem::take(&mut c.bound_slots));
            self.ptrs = std::mem::take(&mut c.ptrs);
            self.restore_plan(c);
            self.kv.bind(&self.base.plan);
            if self.grid.get_mut().is_some() {
                self.sync_grid();
                let active = self.base.plan.clone();
                self.ready(&active)?;
            }
            return Ok(());
        }
        if !self.dirty {
            self.flush_stamps()?;
        }
        if self.pager.is_none()
            && self
                .base
                .budget
                .is_some_and(|l| plan.buffers.iter().map(|&b| b as u64).sum::<u64>() > l)
            && let Some(g) = sum.as_deref_mut()
        {
            g.pause()?;
        }
        self.base.shared_bus |= sum.as_deref().is_some_and(|s| s.shares_bus());
        let (plan, extra) = paged::prepare(&mut self.pager, self.ctx, plan, &self.base)?;
        self.base.beside = extra;
        let pager = self.pager.as_ref();
        let sized = |w, p| pager.and_then(|g| g.slot_bytes(w, p));
        let plan = self.base.held.reuse_weights(plan.as_ref(), sized);
        let plan = plan.as_ref();
        if pending {
            self.base.validate(plan, extra)?;
        } else if !self.base.fresh_with(plan, extra)? {
            return Ok(());
        }
        let (ctx, unified) = (self.ctx, self.ctx.unified());
        let alloc_start = self.base.profile.is_some().then(Instant::now);
        let mut allocated = false;
        let pager = self.pager.as_ref();
        let sized = |w, p| pager.and_then(|g| g.slot_bytes(w, p));
        self.dirty = true;
        let before = self.retired.len();
        let bound =
            self.base
                .held
                .bind_sized(plan, sized, &mut self.retired, |zone, bytes, holds| {
                    allocated = true;
                    if let Some(g) = sum.as_deref_mut() {
                        g.pause()?;
                    }
                    let buffer = crate::held::alloc_buf(ctx, unified, bytes, holds)?;
                    Ok(Buffer::new(zone, buffer))
                });
        let replaced = match bound {
            Ok(r) => r,
            Err(e) => {
                // Keep retired buffers alive until graphs evict and stream syncs.
                let _ = self.retire(sum.as_deref_mut(), true);
                return Err(e);
            }
        };
        let retired_count = self.retired.len() - before;
        if replaced || !self.retired.is_empty() || !self.evicted.is_empty() {
            self.retire(sum.as_deref_mut(), false)?;
        }
        if (allocated || retired_count > 0)
            && let Some(t0) = alloc_start
        {
            self.note_cold(
                "plan: alloc",
                t0,
                format_args!("plan={} retired={retired_count}", plan.id),
            );
        }
        self.ptrs = self.bound_ptrs();
        self.kv.bind(plan);
        if let Some(pager) = &mut self.pager {
            // Loans above this plan's scratch stay. The rest go cold.
            let tail = self.base.held.scratch_tail(plan);
            let tail = tail.map(|(buf, need)| {
                let held = super::device_buf::<D>(buf);
                (held.device_ptr(), held.size(), need)
            });
            pager.unlend(self.ctx, tail)?;
        }
        if plan.id != 0 && plan.id == self.base.plan.id && self.kernels.len() == plan.steps.len() {
            return self.rebind(plan);
        }
        if plan.id != 0
            && let Some(cached) = self.plans.remove(&plan.id)
        {
            self.stash_plan();
            self.restore_plan(cached);
            return self.rebind(plan);
        }
        let compile_start = self.base.profile.is_some().then(Instant::now);
        if let Some(g) = sum {
            g.pause()?;
        }
        let resident: Vec<bool> = plan
            .steps
            .iter()
            .map(|s| s.kernel.resident().is_some())
            .collect();
        let can_mark = tessera_codegen::Dialect::of(D::BACKEND) != tessera_codegen::Dialect::Metal;
        let (n, mut planned_marked) = (plan.steps.len(), Vec::with_capacity(plan.steps.len()));
        let (mut kernels, mut waits, mut ids) = (
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
        );
        for (i, step) in plan.steps.iter().enumerate() {
            let fixed =
                |text: &'static str, entry: &'static str, marked: bool| -> Result<_, Error> {
                    match marked {
                        true => Ok(cached_prefixed::<D>(marks::OFF, text, entry)?),
                        false => Ok(cached_source::<D>(text, entry)?),
                    }
                };
            let made = |s: &str, e: &str| -> Result<_, Error> { Ok(ctx.compile(s, e)?) };
            // Generated kernels wait on `griddepcontrol`. Fixed ones do not.
            let (kernel, generated, id, marked) =
                self.compiled.get(step, D::BACKEND, fixed, made)?;
            kernels.push(kernel);
            waits.push(generated);
            ids.push(id);
            planned_marked.push(can_mark && !resident[i] && marked);
        }
        if self.base.plan.id != plan.id {
            self.stash_plan();
        }
        self.range_dims.clear();
        self.planned = kernels.clone();
        (self.kernels, self.waits, self.resident) = (kernels, waits, resident);
        self.planned_marked = planned_marked;
        self.index(plan);
        self.apply();
        self.read_attrs(plan, Some(&ids));
        if self.log_attrs || self.base.profile.is_some() {
            kernels::log_spills(plan, &self.attrs, &mut self.spills);
        }
        self.sync_grid();
        self.ready(plan)?;
        self.base.adopt(plan);
        self.dirty = false;
        if let Some(t0) = compile_start {
            let msg = format_args!("plan={} steps={}", plan.id, plan.steps.len());
            self.note_cold("plan: compile", t0, msg);
        }
        Ok(())
    }
}
