//! Measure the length of each edge.

use std::sync::Arc;

use arrow::array::{ArrayRef, Float64Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use geographiclib_rs::{Geodesic, InverseGeodesic};
use rayon::prelude::*;

use crate::geometry::Lines;
use crate::network::Network;
use crate::problems::Problems;
use crate::table::Table;

/// The length of each edge, in the order of the edges. See [`Network::edge_lengths`].
pub(crate) fn edge_lengths(
    network: &Network,
    ellipsoid: Option<(f64, f64)>,
    problems: &mut Problems,
) -> Option<Table> {
    if let Some((radius, flattening)) = ellipsoid {
        if !(radius > 0.0 && radius.is_finite() && (0.0..1.0).contains(&flattening)) {
            problems.whole(
                None,
                "the ellipsoid needs a radius above zero and a flattening from 0 up to 1",
            );
            return None;
        }
    }
    let on_ellipsoid = ellipsoid.map(|(radius, flattening)| Geodesic::new(radius, flattening));
    let mut start = 0u64;
    let mut batches = Vec::with_capacity(network.edges.len());
    for edges in &network.edges {
        let lines = Lines::new(&edges.lines);
        // a latitude beyond a pole cannot be measured from
        let lengths: Vec<Option<f64>> = (0..edges.ids.len())
            .into_par_iter()
            .map(|row| {
                let mut length = 0.0;
                for segment in 0..lines.vertices(row) - 1 {
                    let (a, b) = (lines.vertex(row, segment), lines.vertex(row, segment + 1));
                    length += match &on_ellipsoid {
                        Some(_) if a[1].abs() > 90.0 || b[1].abs() > 90.0 => return None,
                        Some(geodesic) => {
                            let along: f64 = geodesic.inverse(a[1], a[0], b[1], b[0]);
                            along
                        }
                        None => (b[0] - a[0]).hypot(b[1] - a[1]),
                    };
                }
                Some(length)
            })
            .collect();
        for (row, length) in lengths.iter().enumerate() {
            if length.is_none() {
                problems.row("edges", "a latitude outside -90 to 90", start + row as u64);
            }
        }
        start += lengths.len() as u64;
        batches.push(lengths);
    }
    if !problems.is_empty() {
        return None;
    }
    let schema = Arc::new(Schema::new(vec![Field::new("length", DataType::Float64, false)]));
    let batches = batches.into_iter().map(|lengths| {
        let column: ArrayRef = Arc::new(Float64Array::from_iter_values(lengths.into_iter().flatten()));
        RecordBatch::try_new(schema.clone(), vec![column]).expect("one column")
    });
    let batches = batches.collect();
    Some(Table::try_new(schema, batches).expect("the batches have the schema"))
}
