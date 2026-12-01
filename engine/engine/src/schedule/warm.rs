//! Builds the kernels of every warm plan at once.

use crate::{Engine, Error};
use tessera_lower::Plan;
use tessera_run::Run;

/// Takes up one lowered plan on the runner.
pub(super) type Visit<'a> = dyn FnMut(&mut dyn Run, &Plan) -> Result<(), Error> + 'a;

impl Engine {
    /// Builds the kernels of every `(rows, prefill, context)` at once.
    pub fn prebuild(
        &mut self,
        warms: impl IntoIterator<Item = (usize, bool, usize)>,
    ) -> Result<(), Error> {
        let mut jobs = Vec::new();
        for (rows, prefill, context) in warms {
            let mut gather = |run: &mut dyn Run, plan: &Plan| {
                run.gather(plan, &mut jobs);
                Ok(())
            };
            // `warm_at` reports the plans that fail to lower.
            let _ = self.warm_with(rows, prefill, context, &mut gather);
        }
        Ok(self.runner.build(jobs)?)
    }
}
