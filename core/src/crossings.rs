//! Find where edges meet without sharing a vertex.
//!
//! Two segments meet at a crossing if they have exactly one point in common
//! and that point is not a vertex of both edges. Either they cross, so that
//! each edge needs a vertex there, or a vertex of one lies along a segment of
//! the other, so that only the other needs one. Segments that run along one
//! another are not crossings.
//!
//! Whether segments meet is decided exactly, with no tolerance, on the
//! coordinates as a plane. The place where two segments cross is then worked
//! out in floating point, so it is as near to both as numbers allow and not
//! exactly on either.

use std::sync::Arc;

use arrow::array::{ArrayRef, Float64Array, UInt64Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use rayon::prelude::*;
use robust::{orient2d, Coord};

use crate::geometry::{self, Lines};
use crate::graph::Starts;
use crate::index::IdMap;
use crate::network::Network;
use crate::problems::Problems;
use crate::split;
use crate::table::Table;
use crate::vertices::{self, between};

/// How many cells of the grid a segment may pass along its length before
/// it is tried against every other segment instead.
const MOST_CELLS: u64 = 1 << 16;

/// A segment, with what is needed to try it against another.
#[derive(Clone, Copy)]
pub(crate) struct Segment {
    /// The position of its edge, and of the vertex it starts at along the line.
    pub edge: usize,
    pub at: usize,
    pub a: [f64; 2],
    pub b: [f64; 2],
}

impl Segment {
    pub fn low(&self) -> [f64; 2] {
        [self.a[0].min(self.b[0]), self.a[1].min(self.b[1])]
    }

    pub fn high(&self) -> [f64; 2] {
        [self.a[0].max(self.b[0]), self.a[1].max(self.b[1])]
    }
}

/// A vertex that an edge needs where another edge meets it.
#[derive(Clone, Copy)]
struct Needed {
    edge: usize,
    segment: usize,
    fraction: f64,
    place: [f64; 2],
    /// The position of the other edge, and of its segment.
    other: (usize, usize),
    /// How far along the other segment the place is, or `None` if it is a vertex of the other edge.
    other_fraction: Option<f64>,
}

/// Which side of the line from `a` to `b` the point `c` is on: positive to
/// the left, negative to the right, zero on the line.
pub(crate) fn side(a: [f64; 2], b: [f64; 2], c: [f64; 2], exact: bool) -> f64 {
    if exact {
        let coord = |point: [f64; 2]| Coord {
            x: point[0],
            y: point[1],
        };
        orient2d(coord(a), coord(b), coord(c))
    } else {
        (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    }
}

/// How far along the segment from `a` to `b` a point on it is, from 0 to 1.
pub(crate) fn along(a: [f64; 2], b: [f64; 2], point: [f64; 2]) -> f64 {
    let axis = if (b[0] - a[0]).abs() >= (b[1] - a[1]).abs() {
        0
    } else {
        1
    };
    ((point[axis] - a[axis]) / (b[axis] - a[axis])).clamp(0.0, 1.0)
}

/// Whether a point on the line of a segment is between its ends, and is neither of them.
fn inside(segment: &Segment, point: [f64; 2]) -> bool {
    let (low, high) = (segment.low(), segment.high());
    let within = (0..2).all(|axis| low[axis] <= point[axis] && point[axis] <= high[axis]);
    within && point != segment.a && point != segment.b
}

/// Try two segments, and record the vertices that their edges need.
fn meet(first: &Segment, second: &Segment, exact: bool, needed: &mut Vec<Needed>) {
    // segments that follow one another along a line share the vertex between them
    if first.edge == second.edge && first.at.abs_diff(second.at) <= 1 {
        return;
    }
    let (low, high) = (first.low(), first.high());
    let (other_low, other_high) = (second.low(), second.high());
    if (0..2).any(|axis| high[axis] < other_low[axis] || other_high[axis] < low[axis]) {
        return;
    }
    let sides = [
        side(first.a, first.b, second.a, exact),
        side(first.a, first.b, second.b, exact),
        side(second.a, second.b, first.a, exact),
        side(second.a, second.b, first.b, exact),
    ];
    if sides.iter().all(|side| *side == 0.0) {
        // On one line: they run along one another, or meet end to end, or are apart.
        // A segment of no length is a single vertex, which the other needs if it is along it.
        for (point, on, of) in [(first, second, first), (second, first, second)] {
            if point.a == point.b && inside(on, point.a) {
                needed.push(Needed {
                    edge: on.edge,
                    segment: on.at,
                    fraction: along(on.a, on.b, point.a),
                    place: point.a,
                    other: (of.edge, of.at),
                    other_fraction: None,
                });
            }
        }
        return;
    }
    if sides[0] * sides[1] < 0.0 && sides[2] * sides[3] < 0.0 {
        // they cross: each edge needs a vertex at the same place
        let (d1, d2) = (
            [first.b[0] - first.a[0], first.b[1] - first.a[1]],
            [second.b[0] - second.a[0], second.b[1] - second.a[1]],
        );
        let across = d1[0] * d2[1] - d1[1] * d2[0];
        let offset = [second.a[0] - first.a[0], second.a[1] - first.a[1]];
        let fraction = ((offset[0] * d2[1] - offset[1] * d2[0]) / across).clamp(0.0, 1.0);
        let other_fraction = ((offset[0] * d1[1] - offset[1] * d1[0]) / across).clamp(0.0, 1.0);
        let place = [
            between(first.a[0], first.b[0], fraction),
            between(first.a[1], first.b[1], fraction),
        ];
        needed.push(Needed {
            edge: first.edge,
            segment: first.at,
            fraction,
            place,
            other: (second.edge, second.at),
            other_fraction: Some(other_fraction),
        });
        needed.push(Needed {
            edge: second.edge,
            segment: second.at,
            fraction: other_fraction,
            place,
            other: (first.edge, first.at),
            other_fraction: Some(fraction),
        });
        return;
    }
    // a vertex of one on the line of the other: the other needs it, if it is between its ends
    for (side, on, vertex, of) in [
        (sides[0], first, second.a, second),
        (sides[1], first, second.b, second),
        (sides[2], second, first.a, first),
        (sides[3], second, first.b, first),
    ] {
        if side == 0.0 && inside(on, vertex) {
            needed.push(Needed {
                edge: on.edge,
                segment: on.at,
                fraction: along(on.a, on.b, vertex),
                place: vertex,
                other: (of.edge, of.at),
                other_fraction: None,
            });
        }
    }
}

/// Try every pair of segments that may have a point in common, on threads.
/// `try_pair` records what it finds for a pair. A pair may be tried more than
/// once, so what is recorded must be the same each time, to be kept once.
///
/// Returns `None` with a problem if the edges cannot be searched.
pub(crate) fn pairs<T: Send>(
    network: &Network,
    geographic: bool,
    problems: &mut Problems,
    try_pair: impl Fn(&Segment, &Segment, &mut Vec<T>) + Sync,
) -> Option<Vec<T>> {
    let views: Vec<Lines> = network
        .edges
        .iter()
        .map(|batch| Lines::new(&batch.lines))
        .collect();
    let starts = Starts::new(network.edges.iter().map(|batch| batch.ids.len()));

    // every segment, in the order of the edges: its edge and where along the line it starts
    let mut refs: Vec<(u32, u32)> = Vec::new();
    let mut edge = 0usize;
    let mut total = 0.0;
    let mut origin = [f64::INFINITY; 2];
    for lines in &views {
        for row in 0..lines.rows() {
            for at in 0..lines.vertices(row) - 1 {
                let (a, b) = (lines.vertex(row, at), lines.vertex(row, at + 1));
                if geographic && (a[0] - b[0]).abs() > 180.0 {
                    problems.row(
                        "edges",
                        "a segment that spans more than 180 degrees of longitude",
                        edge as u64,
                    );
                }
                total += (b[0] - a[0]).abs().max((b[1] - a[1]).abs());
                origin = [origin[0].min(a[0]).min(b[0]), origin[1].min(a[1]).min(b[1])];
                refs.push((edge as u32, at as u32));
            }
            edge += 1;
        }
    }
    if edge > u32::MAX as usize || refs.len() > u32::MAX as usize {
        problems.whole(
            Some("edges"),
            "more than 2^32 edges or segments, which is too many to search at once",
        );
    }
    if !problems.is_empty() {
        return None;
    }
    let segment = |index: usize| -> Segment {
        let (edge, at) = (refs[index].0 as usize, refs[index].1 as usize);
        let (batch, row) = starts.at(edge);
        let (a, b) = (views[batch].vertex(row, at), views[batch].vertex(row, at + 1));
        Segment {
            edge,
            at,
            a: [a[0], a[1]],
            b: [b[0], b[1]],
        }
    };

    // a grid with cells about twice as wide as a segment is long
    let mean = total / refs.len().max(1) as f64;
    let width = if mean > 0.0 && mean.is_finite() {
        2.0 * mean
    } else {
        1.0
    };
    let cell = |number: f64, axis: usize| ((number - origin[axis]) / width) as u64;
    let slack = width * 1e-6;
    let packed = |x: u64, y: u64| (x << 32) | (y & 0xFFFF_FFFF);
    // The cells that a segment passes: for each cell along its longer axis,
    // those across that it covers there. `None`
    // if the grid is too fine to number, or the segment passes very many.
    let cells_of = |segment: &Segment| -> Option<Vec<u64>> {
        let (low, high) = (segment.low(), segment.high());
        let main = if high[0] - low[0] >= high[1] - low[1] {
            0
        } else {
            1
        };
        let cross = 1 - main;
        let (first, last) = (cell(low[main], main), cell(high[main], main));
        if last > u32::MAX as u64 || cell(high[cross], cross) > u32::MAX as u64 || last - first >= MOST_CELLS
        {
            return None;
        }
        let (a, b) = if segment.a[main] <= segment.b[main] {
            (segment.a, segment.b)
        } else {
            (segment.b, segment.a)
        };
        let length = b[main] - a[main];
        // where the segment is across, at a place along
        let across = |along: f64| {
            if length > 0.0 {
                let fraction = ((along - a[main]) / length).clamp(0.0, 1.0);
                between(a[cross], b[cross], fraction)
            } else {
                a[cross]
            }
        };
        let mut cells = Vec::with_capacity(2 * (last - first + 1) as usize);
        for step in first..=last {
            // the stretch of this cell along, and a little more each way to allow for rounding
            let from = origin[main] + step as f64 * width - slack;
            let (start, end) = (across(from), across(from + width + 2.0 * slack));
            let (lowest, highest) = (
                cell(start.min(end) - slack, cross),
                cell(start.max(end) + slack, cross),
            );
            for other in lowest..=highest {
                cells.push(if main == 0 {
                    packed(step, other)
                } else {
                    packed(other, step)
                });
            }
        }
        Some(cells)
    };

    // each segment in each cell it may pass, sorted so that the segments of a cell are together
    let mut placed: Vec<(u64, u32)> = (0..refs.len())
        .into_par_iter()
        .flat_map_iter(|index| {
            let cells = cells_of(&segment(index)).unwrap_or_default();
            cells.into_iter().map(move |cell| (cell, index as u32))
        })
        .collect();
    placed.par_sort_unstable();
    // parts of the sorted list that each hold whole cells
    let pieces = (rayon::current_num_threads() * 16).max(1);
    let mut cuts: Vec<usize> = (0..=pieces).map(|piece| piece * placed.len() / pieces).collect();
    for cut in &mut cuts[1..pieces] {
        while *cut > 0 && *cut < placed.len() && placed[*cut].0 == placed[*cut - 1].0 {
            *cut += 1;
        }
    }
    // a pair that shares several cells is tried in each, and what it needs is kept once below
    let in_cells: Vec<T> = cuts
        .par_windows(2)
        .flat_map_iter(|cut| {
            let mut needed = Vec::new();
            let part = &placed[cut[0]..cut[1].max(cut[0])];
            let mut together: Vec<Segment> = Vec::new();
            for group in part.chunk_by(|a, b| a.0 == b.0) {
                if group.len() < 2 {
                    continue;
                }
                together.clear();
                together.extend(group.iter().map(|(_, index)| segment(*index as usize)));
                for (at, first) in together.iter().enumerate() {
                    for second in &together[at + 1..] {
                        try_pair(first, second, &mut needed);
                    }
                }
            }
            needed
        })
        .collect();
    drop(placed);
    // a segment that passes very many cells is tried against every segment
    let long: Vec<usize> = (0..refs.len())
        .into_par_iter()
        .filter(|index| cells_of(&segment(*index)).is_none())
        .collect();
    let by_long: Vec<T> = long
        .par_iter()
        .flat_map_iter(|index| {
            let mut needed = Vec::new();
            let first = segment(*index);
            for other in (0..refs.len()).filter(|other| other != index) {
                try_pair(&first, &segment(other), &mut needed);
            }
            needed
        })
        .collect();

    Some(in_cells.into_iter().chain(by_long).collect())
}

/// Find where edges meet without sharing a vertex. See [`Network::crossings`].
pub(crate) fn crossings(
    network: &Network,
    geographic: bool,
    exact: bool,
    problems: &mut Problems,
) -> Option<Table> {
    let found = pairs(network, geographic, problems, |first, second, needed| {
        meet(first, second, exact, needed)
    });
    let views: Vec<Lines> = network
        .edges
        .iter()
        .map(|batch| Lines::new(&batch.lines))
        .collect();
    let starts = Starts::new(network.edges.iter().map(|batch| batch.ids.len()));

    // one row for each edge at each place, in the order of the edges and along each line
    let mut needed: Vec<Needed> = found?;
    let key = |row: &Needed| geometry::place_key(&row.place);
    let edge_id = |edge: usize| {
        let (batch, row) = starts.at(edge);
        network.edges[batch].ids.value(row)
    };
    needed.sort_by(|a, b| {
        (a.edge, a.segment)
            .cmp(&(b.edge, b.segment))
            .then(a.fraction.total_cmp(&b.fraction))
            .then(key(a).cmp(&key(b)))
            .then(edge_id(a.other.0).cmp(&edge_id(b.other.0)))
            .then(a.other.1.cmp(&b.other.1))
    });
    needed.dedup_by(|b, a| a.edge == b.edge && a.segment == b.segment && key(a) == key(b));

    let has_z = geometry::has_z(network.edge_layout.dimension);
    let height = |edge: usize, segment: usize, fraction: f64| {
        let (batch, row) = starts.at(edge);
        let (from, to) = (
            views[batch].vertex(row, segment),
            views[batch].vertex(row, segment + 1),
        );
        between(from[2], to[2], fraction)
    };
    let mut numbers: IdMap<[u64; 3], u64> = IdMap::default();
    let (mut edge, mut segment, mut fraction) = (Vec::new(), Vec::new(), Vec::new());
    let (mut x, mut y, mut z, mut z_gap) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (mut crossing, mut other_edge) = (Vec::new(), Vec::new());
    for row in &needed {
        edge.push(edge_id(row.edge));
        segment.push(row.segment as u64);
        fraction.push(row.fraction);
        x.push(row.place[0]);
        y.push(row.place[1]);
        if has_z {
            let here = height(row.edge, row.segment, row.fraction);
            match row.other_fraction {
                // two edges that cross are given the height between them
                Some(other_fraction) => {
                    let there = height(row.other.0, row.other.1, other_fraction);
                    z.push(here / 2.0 + there / 2.0);
                    z_gap.push((here - there).abs());
                }
                // a vertex of the other edge keeps its height
                None => {
                    let (batch, line) = starts.at(row.other.0);
                    let lines = &views[batch];
                    let ends = [
                        lines.vertex(line, row.other.1),
                        lines.vertex(line, row.other.1 + 1),
                    ];
                    let vertex = ends.iter().find(|vertex| vertex[..2] == row.place);
                    let there = vertex.expect("the place is an end of the other segment")[2];
                    z.push(there);
                    z_gap.push((here - there).abs());
                }
            }
        }
        let next = numbers.len() as u64;
        crossing.push(*numbers.entry(key(row)).or_insert(next));
        other_edge.push(edge_id(row.other.0));
    }

    let mut fields = vec![
        Field::new("edge", DataType::UInt64, false),
        Field::new("segment", DataType::UInt64, false),
        Field::new("fraction", DataType::Float64, false),
        Field::new("x", DataType::Float64, false),
        Field::new("y", DataType::Float64, false),
    ];
    let mut columns: Vec<ArrayRef> = vec![
        Arc::new(UInt64Array::from(edge)),
        Arc::new(UInt64Array::from(segment)),
        Arc::new(Float64Array::from(fraction)),
        Arc::new(Float64Array::from(x)),
        Arc::new(Float64Array::from(y)),
    ];
    if has_z {
        fields.push(Field::new("z", DataType::Float64, false));
        columns.push(Arc::new(Float64Array::from(z)));
        fields.push(Field::new("z_gap", DataType::Float64, false));
        columns.push(Arc::new(Float64Array::from(z_gap)));
    }
    fields.push(Field::new("crossing", DataType::UInt64, false));
    columns.push(Arc::new(UInt64Array::from(crossing)));
    fields.push(Field::new("other_edge", DataType::UInt64, false));
    columns.push(Arc::new(UInt64Array::from(other_edge)));
    let batch = RecordBatch::try_new(Arc::new(Schema::new(fields)), columns);
    Some(Table::from_batch(batch.expect("the columns have one length")))
}

/// Add a vertex at each crossing listed and split the edges there, recording
/// each problem with a row of `crossings`.
pub(crate) fn split_at_crossings(
    network: &Network,
    crossings: &Table,
    problems: &mut Problems,
) -> Option<Network> {
    let asked = vertices::read(network, crossings, ("crossings", &vertices::NAMES), problems)?;
    split::split_at_places(network, &asked, problems)
}
