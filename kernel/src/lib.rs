//! Array kernel for spatial network operations.
//!
//! Everything here takes and returns flat arrays: there are no tables, no
//! attributes and no geometry objects. A network is
//!
//! - `xy`: node coordinates, interleaved `x0, y0, x1, y1, ...`
//! - `src`, `dst`: for each edge, the position of its end nodes
//! - `coords`, `offsets`: edge geometries as one interleaved coordinate array
//!   and `m + 1` offsets, so that edge `e` has vertices
//!   `offsets[e]..offsets[e + 1]` (the GeoArrow layout)
//!
//! The network API builds full operations on these primitives and exchanges
//! geometry, topology, and attributes as Arrow tables.

pub mod components;
pub mod crossings;
pub mod dispatch;
pub mod geoarrow;
pub mod measures;
pub mod nearest;
pub mod network;
pub mod overlaps;
pub mod points;
pub mod reduce;
pub mod rtree;
pub mod simplify;
pub mod split;
pub mod tiles;

#[cfg(feature = "python")]
mod python;
