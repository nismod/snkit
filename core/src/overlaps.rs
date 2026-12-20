//! Find where edges run along one another.
//!
//! Two segments overlap if they are on one line and have more than a point
//! in common. A stretch is a run of such segments, one after another, of two
//! edges. Whether segments overlap is decided exactly, with no tolerance, on
//! X and Y as a plane. The ends of a stretch are vertices of one edge or the
//! other, so no coordinate is worked out.

use std::sync::Arc;

use arrow::array::{ArrayRef, Float64Array, UInt64Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;

use crate::crossings::{along, pairs, side, Segment};
use crate::geometry::{self, Lines};
use crate::graph::Starts;
use crate::index::IdMap;
use crate::network::Network;
use crate::problems::Problems;
use crate::split;
use crate::table::Table;
use crate::vertices::{self, Names};

const OVERLAPS: &str = "overlaps";

/// An end of a stretch along one edge.
#[derive(Clone, Copy, PartialEq)]
struct End {
    segment: usize,
    fraction: f64,
    place: [f64; 2],
    /// The vertex that is at the place: the position of its edge, and its position along the line.
    vertex: (usize, usize),
}

/// A place along a line: a segment, and how far along it.
type Along = (usize, f64);

/// A part of one edge that runs along another edge.
#[derive(Clone, Copy, PartialEq)]
struct Piece {
    edge: usize,
    other: usize,
    start: End,
    end: End,
    /// Where along the other edge the start and the end are.
    other_start: Along,
    other_end: Along,
}

/// Whether two places along a line are one: the end of a segment is the start of the next.
fn same(a: Along, b: Along) -> bool {
    let next = |a: Along, b: Along| a.0 + 1 == b.0 && a.1 == 1.0 && b.1 == 0.0;
    a == b || next(a, b) || next(b, a)
}

impl Piece {
    /// Whether the other edge runs the same way as this one along the piece.
    fn same_way(&self) -> bool {
        self.other_start.0 < self.other_end.0
            || (self.other_start.0 == self.other_end.0 && self.other_start.1 < self.other_end.1)
    }

    /// Whether the piece comes before the part of the other edge it runs
    /// along. Where an edge runs along itself, each stretch is found from
    /// both of its parts, and this tells the two apart.
    fn comes_first(&self) -> bool {
        let before = |a: Along, b: Along| a.0 < b.0 || (a.0 == b.0 && a.1 < b.1);
        let start = (self.start.segment, self.start.fraction);
        before(start, self.other_start) || before(start, self.other_end)
    }

    /// Whether `next` carries this piece on, along both edges.
    fn carried_on_by(&self, next: &Piece) -> bool {
        let own = same(
            (self.end.segment, self.end.fraction),
            (next.start.segment, next.start.fraction),
        );
        own && same(self.other_end, next.other_start)
            && self.same_way() == next.same_way()
            && (self.edge != self.other || self.comes_first() == next.comes_first())
    }
}

/// Try two segments, and record the part of each that the other runs along.
fn overlap(first: &Segment, second: &Segment, found: &mut Vec<Piece>) {
    // Segments that follow one another along a line are tried too: they
    // overlap where the line turns straight back along itself.
    if first.a == first.b || second.a == second.b {
        return;
    }
    let on_one_line = [
        side(first.a, first.b, second.a, true),
        side(first.a, first.b, second.b, true),
        side(second.a, second.b, first.a, true),
        side(second.a, second.b, first.b, true),
    ];
    if on_one_line.iter().any(|side| *side != 0.0) {
        return;
    }
    // the four vertices in order along the line: the stretch is between the middle two
    let axis = if (first.b[0] - first.a[0]).abs() >= (first.b[1] - first.a[1]).abs() {
        0
    } else {
        1
    };
    let mut ends = [
        (first.a, (first.edge, first.at)),
        (first.b, (first.edge, first.at + 1)),
        (second.a, (second.edge, second.at)),
        (second.b, (second.edge, second.at + 1)),
    ];
    let reach = |segment: &Segment| (segment.low()[axis], segment.high()[axis]);
    let (low, high) = (
        reach(first).0.max(reach(second).0),
        reach(first).1.min(reach(second).1),
    );
    if low >= high {
        // apart, or end to end
        return;
    }
    ends.sort_by(|a, b| a.0[axis].total_cmp(&b.0[axis]));
    let (from, to) = (ends[1], ends[2]);
    for (segment, other) in [(first, second), (second, first)] {
        let end = |(place, vertex): ([f64; 2], (usize, usize))| End {
            segment: segment.at,
            // adding zero makes a negative zero a zero
            fraction: along(segment.a, segment.b, place) + 0.0,
            place,
            vertex,
        };
        let (mut start, mut end) = (end(from), end(to));
        if start.fraction > end.fraction {
            (start, end) = (end, start);
        }
        let on_other = |place: [f64; 2]| (other.at, along(other.a, other.b, place) + 0.0);
        found.push(Piece {
            edge: segment.edge,
            other: other.edge,
            start,
            end,
            other_start: on_other(start.place),
            other_end: on_other(end.place),
        });
    }
}

/// Find where edges run along one another. See [`Network::overlaps`].
pub(crate) fn overlaps(network: &Network, geographic: bool, problems: &mut Problems) -> Option<Table> {
    let mut pieces = pairs(network, geographic, problems, overlap)?;
    let starts = Starts::new(network.edges.iter().map(|batch| batch.ids.len()));
    let views: Vec<Lines> = network
        .edges
        .iter()
        .map(|batch| Lines::new(&batch.lines))
        .collect();
    let edge_id = |edge: usize| {
        let (batch, row) = starts.at(edge);
        network.edges[batch].ids.value(row)
    };

    // the pieces of each edge along each other edge, in order along the line, each once
    let order = |piece: &Piece| (piece.edge, edge_id(piece.other), piece.other, piece.start.segment);
    pieces.sort_by(|a, b| {
        order(a)
            .cmp(&order(b))
            .then(a.start.fraction.total_cmp(&b.start.fraction))
            .then(a.end.fraction.total_cmp(&b.end.fraction))
            // a piece that is found more than once must come together, to be kept once
            .then(a.other_start.0.cmp(&b.other_start.0))
            .then(a.other_start.1.total_cmp(&b.other_start.1))
            .then(a.other_end.0.cmp(&b.other_end.0))
            .then(a.other_end.1.total_cmp(&b.other_end.1))
    });
    pieces.dedup();
    // pieces that follow one another along both edges are one stretch
    let mut stretches: Vec<Piece> = Vec::new();
    // where the stretches of the edge and other edge in hand start
    let mut group = 0;
    for piece in pieces {
        if stretches
            .last()
            .is_some_and(|last| (last.edge, last.other) != (piece.edge, piece.other))
        {
            group = stretches.len();
        }
        match stretches[group..]
            .iter_mut()
            .find(|stretch| stretch.carried_on_by(&piece))
        {
            Some(stretch) => {
                stretch.end = piece.end;
                stretch.other_end = piece.other_end;
            }
            None => stretches.push(piece),
        }
    }
    stretches.sort_by(|a, b| {
        (a.edge, a.start.segment)
            .cmp(&(b.edge, b.start.segment))
            .then(a.start.fraction.total_cmp(&b.start.fraction))
            .then(edge_id(a.other).cmp(&edge_id(b.other)))
    });

    let has_z = geometry::has_z(network.edge_layout.dimension);
    let height = |vertex: (usize, usize)| {
        let (batch, row) = starts.at(vertex.0);
        views[batch].vertex(row, vertex.1)[2]
    };
    // the two rows of a stretch each have the part of one edge and the part of the other
    type Part = (usize, (usize, u64), (usize, u64));
    let mut numbers: IdMap<(Part, Part), u64> = IdMap::default();
    let (mut edge, mut other_edge, mut overlap) = (Vec::new(), Vec::new(), Vec::new());
    let mut columns: [Vec<f64>; 8] = Default::default();
    let (mut segment, mut end_segment) = (Vec::new(), Vec::new());
    for stretch in &stretches {
        edge.push(edge_id(stretch.edge));
        other_edge.push(edge_id(stretch.other));
        segment.push(stretch.start.segment as u64);
        end_segment.push(stretch.end.segment as u64);
        for (at, end) in [stretch.start, stretch.end].iter().enumerate() {
            columns[4 * at].push(end.fraction);
            columns[4 * at + 1].push(end.place[0]);
            columns[4 * at + 2].push(end.place[1]);
            if has_z {
                columns[4 * at + 3].push(height(end.vertex));
            }
        }
        let bits = |along: Along| (along.0, along.1.to_bits());
        let (from, to) = (bits(stretch.other_start), bits(stretch.other_end));
        let mut parts: [Part; 2] = [
            (
                stretch.edge,
                (stretch.start.segment, stretch.start.fraction.to_bits()),
                (stretch.end.segment, stretch.end.fraction.to_bits()),
            ),
            (stretch.other, from.min(to), from.max(to)),
        ];
        parts.sort_unstable();
        let next = numbers.len() as u64;
        overlap.push(*numbers.entry((parts[0], parts[1])).or_insert(next));
    }

    let [fraction, x, y, z, end_fraction, end_x, end_y, end_z] = columns;
    let whole = |name: &str, values: Vec<u64>| -> (Field, ArrayRef) {
        (
            Field::new(name, DataType::UInt64, false),
            Arc::new(UInt64Array::from(values)),
        )
    };
    let number = |name: &str, values: Vec<f64>| -> (Field, ArrayRef) {
        (
            Field::new(name, DataType::Float64, false),
            Arc::new(Float64Array::from(values)),
        )
    };
    let mut named = vec![
        whole("edge", edge),
        whole("segment", segment),
        number("fraction", fraction),
        number("x", x),
        number("y", y),
    ];
    if has_z {
        named.push(number("z", z));
    }
    named.extend([
        whole("end_segment", end_segment),
        number("end_fraction", end_fraction),
        number("end_x", end_x),
        number("end_y", end_y),
    ]);
    if has_z {
        named.push(number("end_z", end_z));
    }
    named.extend([whole("overlap", overlap), whole("other_edge", other_edge)]);
    let (fields, arrays): (Vec<Field>, Vec<ArrayRef>) = named.into_iter().unzip();
    let batch = RecordBatch::try_new(Arc::new(Schema::new(fields)), arrays);
    Some(Table::from_batch(batch.expect("the columns have one length")))
}

/// The names of the columns that say where a stretch ends.
const END: Names = Names {
    segment: "end_segment",
    fraction: "end_fraction",
    x: "end_x",
    y: "end_y",
    z: "end_z",
};

/// Add a vertex at each end of each stretch listed and split the edges
/// there, recording each problem with a row of `overlaps`.
pub(crate) fn split_at_overlaps(
    network: &Network,
    overlaps: &Table,
    problems: &mut Problems,
) -> Option<Network> {
    // both ends are read before either is refused, so that every problem is found
    let starts = vertices::read(network, overlaps, (OVERLAPS, &vertices::NAMES), problems);
    let ends = vertices::read(network, overlaps, (OVERLAPS, &END), problems);
    let mut asked = starts?;
    asked.extend(ends?);
    asked.sort_by(vertices::in_order);
    split::split_at_places(network, &asked, problems)
}
