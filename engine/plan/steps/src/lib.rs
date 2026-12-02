//! A plan of kernel launches, with its slots and hazards.

#![allow(
    clippy::len_without_is_empty,
    reason = "the workspace dead code check removes unused is_empty"
)]

mod abi;
mod body;
mod extent;
pub mod hazard;
mod kernel;
#[cfg(test)]
mod kernel_test;
pub mod paging;
#[cfg(test)]
mod paging_test;
mod plan;

pub use abi::{Arg, Launch, Shape, Source, ToArg, define_prefix, prefixed};
pub use body::{GUESS, small, source};
pub use extent::Extent;
pub use kernel::{
    COMMIT, Collective, Keeping, Kernel, KernelRef, Needs, PEEK, Resident, kernel_identity,
    load_key,
};
pub use plan::{KeptInfo, Loaded, Output, Plan, Share, Slot, Step, WeightShare, pack_shape};
