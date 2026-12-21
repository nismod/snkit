//! Add vertices along the lines of edges.

use crate::columns::{numbers, whole_numbers};
use crate::geometry::{self, Lines};
use crate::graph::Starts;
use crate::network::{EdgeBatch, Network};
use crate::problems::Problems;
use crate::table::Table;

const VERTICES: &str = "vertices";

/// One vertex to add.
#[derive(Clone, Copy)]
pub(crate) struct Asked {
    /// The position of the edge among the edges.
    pub edge: usize,
    /// The vertex that the segment starts at.
    pub segment: u64,
    /// How far along the segment the vertex is, from 0 to 1.
    pub fraction: f64,
    /// Where to put it, if that was given: X and Y, and Z if it was given too.
    pub place: Option<([f64; 2], Option<f64>)>,
}

/// The order in which vertices are added: by edge, by segment, and by how far along the segment.
pub(crate) fn in_order(a: &Asked, b: &Asked) -> std::cmp::Ordering {
    (a.edge, a.segment)
        .cmp(&(b.edge, b.segment))
        .then(a.fraction.total_cmp(&b.fraction))
}

/// A number between two others: `from` at 0 and `to` at 1.
pub(crate) fn between(from: f64, to: f64, fraction: f64) -> f64 {
    if fraction == 0.0 {
        from
    } else if fraction == 1.0 {
        to
    } else if (to - from).is_finite() {
        from + fraction * (to - from)
    } else {
        // the numbers are too far apart for their difference to be a number
        (1.0 - fraction) * from + fraction * to
    }
}

/// Read a table of vertices, which is named `of` in the problems, and check
/// every row against the network. Returns the vertices in the order of the
/// edges and along each line.
/// The names of the columns that say where a vertex goes.
pub(crate) struct Names {
    pub segment: &'static str,
    pub fraction: &'static str,
    pub x: &'static str,
    pub y: &'static str,
    pub z: &'static str,
}

/// The names in a table of vertices.
pub(crate) const NAMES: Names = Names {
    segment: "segment",
    fraction: "fraction",
    x: "x",
    y: "y",
    z: "z",
};

pub(crate) fn read(
    network: &Network,
    vertices: &Table,
    (of, names): (&'static str, &Names),
    problems: &mut Problems,
) -> Option<Vec<Asked>> {
    let edge = whole_numbers(vertices, "edge", of, false, problems);
    let segment = whole_numbers(vertices, names.segment, of, false, problems);
    let fraction = numbers(vertices, names.fraction, of, problems);
    let has = |name: &str| vertices.schema().index_of(name).is_ok();
    let (x, y) = match (has(names.x), has(names.y)) {
        (true, true) => (
            numbers(vertices, names.x, of, problems),
            numbers(vertices, names.y, of, problems),
        ),
        (false, false) => (None, None),
        _ => {
            problems.whole(
                Some(of),
                format!("'{}' and '{}' must both be given, or neither", names.x, names.y),
            );
            (None, None)
        }
    };
    let has_z = geometry::has_z(network.edge_layout.dimension);
    let z = if has_z && has(names.z) {
        numbers(vertices, names.z, of, problems)
    } else {
        None
    };
    let (edge, segment, fraction) = (edge?, segment?, fraction?);

    let edge_of = network.edge_lookup();
    let starts = Starts::new(network.edges.iter().map(|batch| batch.ids.len()));
    let mut asked = Vec::with_capacity(edge.len());
    for row in 0..edge.len() {
        let at = row as u64;
        let (Some(edge), Some(segment), Some(fraction)) = (edge[row], segment[row], fraction[row]) else {
            problems.row(of, "a null edge, segment or fraction", at);
            continue;
        };
        if !(0.0..=1.0).contains(&fraction) {
            problems.row(of, "a fraction that is not from 0 to 1", at);
        }
        let place = match (x.as_ref().map(|x| x[row]), y.as_ref().map(|y| y[row])) {
            (Some(Some(x)), Some(Some(y))) => Some(([x, y], z.as_ref().and_then(|z| z[row]))),
            (None | Some(None), None | Some(None)) => None,
            _ => {
                problems.row(of, "an x without a y, or a y without an x", at);
                None
            }
        };
        let finite = |(xy, z): &([f64; 2], Option<f64>)| {
            xy.iter().all(|number| number.is_finite()) && z.is_none_or(f64::is_finite)
        };
        if !place.as_ref().is_none_or(finite) {
            problems.row(of, "a place that is not finite", at);
        }
        let Some(edge) = edge_of.get(edge) else {
            problems.row(of, "an edge that is not the id of an edge", at);
            continue;
        };
        let (batch, line) = starts.at(edge);
        let count = Lines::new(&network.edges[batch].lines).vertices(line) as u64;
        if segment + 1 >= count {
            problems.row(of, "a segment that its line does not have", at);
        }
        asked.push(Asked {
            edge,
            segment,
            fraction,
            place,
        });
    }
    if !problems.is_empty() {
        return None;
    }
    // vertices in one segment go in by how far along it they are, and then as they were given
    asked.sort_by(in_order);
    Some(asked)
}

/// Where a vertex goes: X and Y, and Z if the edges have it. `from` and `to`
/// are the ends of its segment.
pub(crate) fn place_of(vertex: &Asked, from: &[f64], to: &[f64], has_z: bool) -> Vec<f64> {
    let at = |axis: usize| between(from[axis], to[axis], vertex.fraction);
    let mut numbers = match vertex.place {
        Some((xy, _)) => xy.to_vec(),
        None => vec![at(0), at(1)],
    };
    if has_z {
        numbers.push(vertex.place.and_then(|(_, z)| z).unwrap_or_else(|| at(2)));
    }
    numbers
}

/// Add the vertices listed to the lines of their edges, recording each
/// problem with a row of `vertices`.
///
/// Returns the new network, or `None` if there is any problem.
pub(crate) fn add_vertices(network: &Network, vertices: &Table, problems: &mut Problems) -> Option<Network> {
    let asked = read(network, vertices, (VERTICES, &NAMES), problems)?;
    insert(network, &asked, problems)
}

/// Add vertices that have been checked, and are in the order of the edges,
/// of the segments of each and of the fractions along each segment.
pub(crate) fn insert(network: &Network, asked: &[Asked], problems: &mut Problems) -> Option<Network> {
    let layout = &network.edge_layout;
    let size = layout.dimension.size();
    let place_size = geometry::place(layout.dimension).size();
    let has_z = geometry::has_z(layout.dimension);

    let mut next = asked.iter().peekable();
    let mut position = 0;
    let mut edges = Vec::with_capacity(network.edges.len());
    for batch in &network.edges {
        let rows_before = position;
        position += batch.ids.len();
        if next.peek().is_none_or(|vertex| vertex.edge >= position) {
            edges.push(batch.clone());
            continue;
        }
        let lines = Lines::new(&batch.lines);
        let mut coords: Vec<f64> = Vec::new();
        let mut offsets = vec![0i32];
        for row in 0..batch.ids.len() {
            let line = lines.line(row);
            if next.peek().is_none_or(|vertex| vertex.edge != rows_before + row) {
                coords.extend_from_slice(line);
                offsets.push((coords.len() / size).min(i32::MAX as usize) as i32);
                continue;
            }
            let start = coords.len();
            for segment in 0..lines.vertices(row) - 1 {
                let (from, to) = (lines.vertex(row, segment), lines.vertex(row, segment + 1));
                coords.extend_from_slice(from);
                while let Some(vertex) = next
                    .next_if(|vertex| vertex.edge == rows_before + row && vertex.segment == segment as u64)
                {
                    let at = |axis: usize| between(from[axis], to[axis], vertex.fraction);
                    let mut numbers = place_of(vertex, from, to, has_z);
                    // a vertex at the place of the one before it, or of the end of its segment, adds nothing
                    let before = &coords[coords.len() - size..coords.len() - size + place_size];
                    let same = |other: &[f64]| geometry::place_key(other) == geometry::place_key(&numbers);
                    if same(before) || same(&to[..place_size]) {
                        continue;
                    }
                    if size > place_size {
                        // the measure there, which is missing if either end of the segment has none
                        numbers.push(at(size - 1));
                    }
                    coords.extend_from_slice(&numbers);
                }
            }
            coords.extend_from_slice(&line[line.len() - size..]);
            debug_assert!(coords.len() - start >= line.len());
            offsets.push((coords.len() / size).min(i32::MAX as usize) as i32);
        }
        if coords.len() / size >= i32::MAX as usize {
            problems.whole(
                Some("edges"),
                "a batch has more than 2^31 vertices once the vertices are added",
            );
            return None;
        }
        edges.push(EdgeBatch {
            ids: batch.ids.clone(),
            from: batch.from.clone(),
            to: batch.to.clone(),
            lines: geometry::line_array(coords, offsets, layout.dimension, layout.metadata.clone()),
            attributes: batch.attributes.clone(),
        });
    }
    let mut result = network.clone();
    result.edges = edges;
    Some(result)
}
