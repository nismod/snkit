//! snkit: spatial networks data cleaning toolkit
//!
//! A [`Network`] holds nodes and edges that form a consistent topology.
//! [`Network::from_tables`] checks tables of nodes and edges and returns a
//! network, and [`Network::from_lines`] constructs one from lines. Each
//! returns every problem found, as [`Problems`], if the input is refused.

mod assign;
mod columns;
mod components;
mod construct;
mod crossings;
pub mod geometry;
mod graph;
mod index;
mod lengths;
mod link;
mod merge;
mod metric;
mod near;
mod network;
mod nodes;
mod overlaps;
mod parallel;
mod problems;
#[cfg(feature = "python")]
mod python;
mod reduce;
mod split;
mod strict;
mod table;
mod threads;
mod topology;
mod vertices;

pub use components::component_of_each;
pub use network::Network;
pub use problems::Problems;
pub use table::Table;
pub use threads::{set_threads, threads};
