//! snkit: spatial networks data cleaning toolkit
//!
//! A [`Network`] is loose when it is created: it stores the tables it is
//! given. [`Network::to_strict`] checks the invariants of a strict network and
//! returns a strict network, or the list of problems found.

pub mod geometry;
pub mod network;
#[cfg(feature = "python")]
mod python;
mod report;
mod strict;

pub use network::{Network, NotStrict, Table};
