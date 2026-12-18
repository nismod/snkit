//! snkit: spatial networks data cleaning toolkit
//!
//! A [`Network`] is loose when it is created: it stores the tables it is
//! given. [`Network::to_strict`] checks the invariants of a strict network and
//! returns a strict network, or the list of problems found.
//! [`Network::from_lines`] constructs a strict network from lines.

mod construct;
pub mod geometry;
pub mod network;
#[cfg(feature = "python")]
mod python;
mod report;
mod split;
mod strict;

pub use network::{InvalidLines, Lineage, Network, NotStrict, Refused, Table};
