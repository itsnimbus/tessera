//! Dynamic paged KV pool sizing and live resizing.

use crate::{Engine, Error, launch_of};
use tessera_engine_hooks::Row;
use tessera_graph::DimName::{Context, Segments};
use tessera_graph::Role;
use tessera_lower::Wants;

impl Engine {
    pub(crate) fn min_pool_pages(&self) -> usize {
        self.min_pool_pages
    }

    pub(crate) fn max_pool_pages(&self) -> usize {
        self.max_pool_pages
    }

    /// Resizes physical paged KV pool, preserving live KV pages.
    pub(crate) fn resize_kv_pool(&mut self, target_pages: usize) -> Result<usize, Error> {
        let Some(lanes) = &self.lanes else {
            return Ok(0);
        };
        if lanes.split() || lanes.tiered() {
            return Ok(lanes.pages());
        }
        let cur = lanes.pages();
        let page = lanes.page;
        let new_pages = target_pages.clamp(self.min_pool_pages, self.max_pool_pages);
        if new_pages == cur {
            return Ok(cur);
        }
        let new_rows = new_pages * page;
        let old_device = self.device.clone();
        self.device = self.device.clone().with_kept_alloc(Some(new_rows));
        self.plans.clear();
        self.kept_plan = None;
        let first = [Row {
            slot: 0,
            token: 0,
            position: 0,
        }];
        let (sizes, _) = launch_of(&first, &[0], self.slots, self.context);
        let res = self
            .plans
            .wanting(
                &self.graph,
                self.full,
                Wants::role(&self.graph, self.full, Role::Tokens),
                &sizes,
                &[Context, Segments],
                &self.device,
            )
            .map(|(p, _)| p.clone())
            .map_err(Error::from)
            .and_then(|plan| {
                self.runner.replan(&plan)?;
                Ok(())
            });
        if let Err(e) = res {
            self.device = old_device;
            self.plans.clear();
            self.kept_plan = None;
            return Err(e);
        }
        if let Some(lanes) = &mut self.lanes {
            lanes.set_pool(new_pages);
        }
        if self.control.as_ref().is_none_or(|c| c.rank() == 0) {
            eprintln!(
                "tessera: resized paged KV pool {} -> {} rows",
                cur * page,
                new_rows
            );
        }
        Ok(new_pages)
    }

    pub(crate) fn grow_solo_pool(&mut self, rows: &[Row]) -> Result<(), Error> {
        if self.slots != 1 {
            return Ok(());
        }
        let Some(lanes) = &self.lanes else {
            return Ok(());
        };
        if lanes.split() || lanes.tiered() || lanes.pages() >= self.max_pool_pages {
            return Ok(());
        }
        let max_pos = rows.iter().map(|r| r.position as usize).max().unwrap_or(0);
        let need = (max_pos + 1).div_ceil(lanes.page);
        if need > lanes.pages() {
            let target = (lanes.pages() * 2).max(need).min(self.max_pool_pages);
            self.resize_kv_pool(target)?;
        }
        Ok(())
    }
}
