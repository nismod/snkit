//! Split edges at vertices that they share with other edges.
//!
//! [`shared_vertices`] finds the vertices. [`split_at_vertices`] splits the
//! edges at the vertices it is given, and does not search.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::ops::Range;
use std::sync::Arc;

use arrow::array::{new_null_array, ArrayRef, Float64Array, UInt32Array, UInt64Array};
use arrow::compute::take;
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::{RecordBatch, RecordBatchOptions};

use crate::columns::{next_id, whole_numbers};
use crate::geometry::{self, Lines, Place};
use crate::graph::Starts;
use crate::index::{mix, IdMap};
use crate::network::{EdgeBatch, Layout, Network, NodeBatch};
use crate::problems::Problems;
use crate::table::Table;
use crate::vertices;
use rayon::prelude::*;

const SPLITS: &str = "splits";

/// The first vertex of each run of vertices at one place, along line `row`.
fn runs<'a>(
    lines: &'a Lines<'a>,
    row: usize,
    place_size: usize,
) -> impl Iterator<Item = (usize, Place)> + 'a {
    let mut before = None;
    (0..lines.vertices(row)).filter_map(move |vertex| {
        let at = geometry::place_key(&lines.vertex(row, vertex)[..place_size]);
        (before.replace(at) != Some(at)).then_some((vertex, at))
    })
}

/// What is known of a place while looking for shared vertices.
#[derive(Default, Clone, Copy)]
struct Seen {
    /// How many times an edge visits the place, counted up to two.
    visits: u8,
    /// The node at the place with the lowest id, if there is a node.
    node: Option<u64>,
}

/// A number for a place, well mixed: equal places have equal numbers, and
/// other places almost never do.
fn fingerprint(place: &Place) -> u64 {
    place.iter().fold(0, |mixed, part| mix(mixed ^ part))
}

/// A set of fingerprints that may also say yes to a few it does not hold: a
/// bit for each of the values that the first bits of a fingerprint can take.
struct Maybe {
    bits: Vec<u64>,
    shift: u32,
}

impl Maybe {
    /// A set with room for `count` fingerprints, of which about one in thirty
    /// of those it does not hold is taken to be held.
    fn new(count: usize) -> Self {
        let size = (count.max(1) * 32).next_power_of_two().max(64);
        Self {
            bits: vec![0; size / 64],
            shift: 64 - size.trailing_zeros(),
        }
    }

    fn insert(&mut self, fingerprint: u64) {
        let bit = (fingerprint >> self.shift) as usize;
        self.bits[bit / 64] |= 1 << (bit % 64);
    }

    fn contains(&self, fingerprint: u64) -> bool {
        let bit = (fingerprint >> self.shift) as usize;
        self.bits[bit / 64] & (1 << (bit % 64)) != 0
    }
}

/// The places that edges may visit more than once.
///
/// Most vertices are at a place that nothing else visits. Sorting one number
/// for each vertex finds the few places that may be shared, without holding
/// every place in a map. Two places can have one fingerprint, and the set
/// says yes to a few fingerprints it does not hold, so a place found here is
/// only a candidate, to be counted exactly.
fn crowded(network: &Network, place_size: usize, parts: &[Part]) -> Maybe {
    let views: Vec<Lines> = network
        .edges
        .iter()
        .map(|batch| Lines::new(&batch.lines))
        .collect();
    let mut visits: Vec<u64> = parts
        .par_iter()
        .flat_map_iter(|(batch, rows)| {
            let lines = &views[*batch];
            rows.clone()
                .flat_map(move |row| runs(lines, row, place_size).map(|(_, at)| fingerprint(&at)))
        })
        .collect();
    visits.par_sort_unstable();
    let twice = |pair: &&[u64]| pair[0] == pair[1];
    let mut crowded = Maybe::new(visits.windows(2).filter(twice).count());
    for pair in visits.windows(2).filter(twice) {
        crowded.insert(pair[0]);
    }
    crowded
}

/// Some rows of one batch of edges: a piece of work for one thread.
pub(crate) type Part = (usize, Range<usize>);

/// The edges in parts of at most a few thousand rows, in order.
pub(crate) fn parts(network: &Network) -> Vec<Part> {
    const ROWS: usize = 16_384;
    let mut parts = Vec::new();
    for (batch, edges) in network.edges.iter().enumerate() {
        let rows = edges.ids.len();
        parts.extend(
            (0..rows)
                .step_by(ROWS)
                .map(|start| (batch, start..rows.min(start + ROWS))),
        );
    }
    parts
}

/// A vertex at a place that may be shared.
#[derive(Clone)]
struct Candidate {
    batch: u32,
    row: u32,
    vertex: u32,
    /// Whether the vertex is between the ends of its line.
    between: bool,
    /// Which of the places that may be shared it is at, once they are counted.
    place: u32,
}

/// A hasher for places, which mixes their numbers as a fingerprint does.
#[derive(Default)]
struct PlaceHasher(u64);

impl Hasher for PlaceHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for part in bytes.chunks_exact(8) {
            self.write_u64(u64::from_ne_bytes(part.try_into().expect("eight bytes")));
        }
    }

    fn write_u64(&mut self, part: u64) {
        self.0 = mix(self.0 ^ part);
    }

    // the length of a place is always the same, so it adds nothing
    fn write_usize(&mut self, _: usize) {}
}

/// Find the vertices along edges that are at the same place as a vertex of
/// another edge, or as another vertex of the same edge.
///
/// The table has a row for each such vertex that is not at an end of its
/// edge: `edge`, the id of the edge; `vertex`, its position along the line
/// of the edge, from zero; `node`, the id of the node already at that place,
/// or null; and its coordinates `x`, `y` and, if the edges have it, `z`.
pub(crate) fn shared_vertices(network: &Network) -> Table {
    let place_size = geometry::place(network.edge_layout.dimension).size();
    let parts = parts(network);
    let crowded = crowded(network, place_size, &parts);

    // the vertices at places that may be shared, in the order of the edges: few beside all there are
    let views: Vec<Lines> = network
        .edges
        .iter()
        .map(|batch| Lines::new(&batch.lines))
        .collect();
    let found: Vec<Vec<Candidate>> = parts
        .par_iter()
        .map(|(batch, rows)| {
            let lines = &views[*batch];
            let mut candidates = Vec::new();
            for row in rows.clone() {
                let found = candidates.len();
                let mut last = 0;
                for (vertex, place) in runs(lines, row, place_size) {
                    last = vertex;
                    if crowded.contains(fingerprint(&place)) {
                        candidates.push(Candidate {
                            batch: *batch as u32,
                            row: row as u32,
                            vertex: vertex as u32,
                            between: vertex > 0,
                            place: 0,
                        });
                    }
                }
                // the last run of vertices is the end of the line
                let end = candidates[found..].last_mut();
                if let Some(end) = end.filter(|end| end.vertex as usize == last) {
                    end.between = false;
                }
            }
            candidates
        })
        .collect();
    let mut candidates = found.concat();
    drop(crowded);

    // count the visits to each of those places exactly, and find the node at each
    let mut place_of: HashMap<Place, u32, BuildHasherDefault<PlaceHasher>> =
        HashMap::with_capacity_and_hasher(candidates.len() / 2, Default::default());
    let mut seen: Vec<Seen> = Vec::new();
    for candidate in &mut candidates {
        let lines = &views[candidate.batch as usize];
        let vertex = lines.vertex(candidate.row as usize, candidate.vertex as usize);
        let place = *place_of
            .entry(geometry::place_key(&vertex[..place_size]))
            .or_insert_with(|| {
                seen.push(Seen::default());
                (seen.len() - 1) as u32
            });
        candidate.place = place;
        let at = &mut seen[place as usize];
        at.visits = at.visits.saturating_add(1).min(2);
    }
    for batch in &network.nodes {
        for (row, id) in batch.ids.values().iter().enumerate() {
            let at = geometry::place_key(&geometry::point(&batch.points, row)[..place_size]);
            if let Some(place) = place_of.get(&at) {
                let at = &mut seen[*place as usize];
                at.node = Some(at.node.map_or(*id, |node| node.min(*id)));
            }
        }
    }
    drop(place_of);

    let has_z = geometry::has_z(network.edge_layout.dimension);
    let (mut edge, mut vertex, mut node) = (Vec::new(), Vec::new(), Vec::new());
    let (mut x, mut y, mut z) = (Vec::new(), Vec::new(), Vec::new());
    for candidate in candidates.iter().filter(|candidate| candidate.between) {
        let found = seen[candidate.place as usize];
        if found.visits < 2 {
            continue;
        }
        let (batch, row) = (candidate.batch as usize, candidate.row as usize);
        let numbers = views[batch].vertex(row, candidate.vertex as usize);
        edge.push(network.edges[batch].ids.value(row));
        vertex.push(candidate.vertex);
        node.push(found.node);
        x.push(numbers[0]);
        y.push(numbers[1]);
        if has_z {
            z.push(numbers[2]);
        }
    }

    let mut fields = vec![
        Field::new("edge", DataType::UInt64, false),
        Field::new("vertex", DataType::UInt32, false),
        Field::new("node", DataType::UInt64, true),
        Field::new("x", DataType::Float64, false),
        Field::new("y", DataType::Float64, false),
    ];
    let mut columns: Vec<ArrayRef> = vec![
        Arc::new(UInt64Array::from(edge)),
        Arc::new(UInt32Array::from(vertex)),
        Arc::new(UInt64Array::from(node)),
        Arc::new(Float64Array::from(x)),
        Arc::new(Float64Array::from(y)),
    ];
    if has_z {
        fields.push(Field::new("z", DataType::Float64, false));
        columns.push(Arc::new(Float64Array::from(z)));
    }
    let batch = RecordBatch::try_new(Arc::new(Schema::new(fields)), columns);
    Table::from_batch(batch.expect("the columns have one length"))
}

/// One split asked for along an edge.
#[derive(Clone, Copy)]
pub(crate) struct Asked {
    /// The position of the edge among the edges.
    pub edge: usize,
    pub vertex: u64,
    /// The node to join the pieces at, if one was named.
    pub node: Option<u64>,
    /// The row of the table of splits that asked for it.
    pub row: u64,
}

/// Read the table of splits and check every row against the network.
/// Returns the splits in the order of the edges and along each line, or
/// `None` if there is any problem.
fn read_splits(network: &Network, splits: &Table, problems: &mut Problems) -> Option<Vec<Asked>> {
    let edge = whole_numbers(splits, "edge", SPLITS, false, problems);
    let vertex = whole_numbers(splits, "vertex", SPLITS, false, problems);
    let node = whole_numbers(splits, "node", SPLITS, true, problems);
    let (edge, vertex) = (edge?, vertex?);
    let edge_of = network.edge_lookup();
    let mut asked: Vec<Asked> = Vec::with_capacity(edge.len());
    for row in 0..edge.len() {
        let (Some(edge), Some(vertex)) = (edge[row], vertex[row]) else {
            problems.row(SPLITS, "a null edge or vertex", row as u64);
            continue;
        };
        let Some(edge) = edge_of.get(edge) else {
            problems.row(SPLITS, "an edge that is not the id of an edge", row as u64);
            continue;
        };
        asked.push(Asked {
            edge,
            vertex,
            node: node.as_ref().and_then(|node| node[row]),
            row: row as u64,
        });
    }
    asked.sort_unstable_by_key(|cut| (cut.edge, cut.vertex, cut.row));

    let place_size = geometry::place(network.edge_layout.dimension).size();
    let node_of = network.node_lookup();
    let node_starts = Starts::new(network.nodes.iter().map(|batch| batch.ids.len()));
    let edge_starts = Starts::new(network.edges.iter().map(|batch| batch.ids.len()));
    let views: Vec<Lines> = network
        .edges
        .iter()
        .map(|batch| Lines::new(&batch.lines))
        .collect();
    let mut before: Option<(usize, u64)> = None;
    for cut in &asked {
        let (batch, row) = edge_starts.at(cut.edge);
        let lines = &views[batch];
        let count = lines.vertices(row) as u64;
        if cut.vertex == 0 || cut.vertex >= count - 1 {
            problems.row(
                SPLITS,
                "a vertex that is not between the ends of its line",
                cut.row,
            );
            continue;
        }
        if before.replace((cut.edge, cut.vertex)) == Some((cut.edge, cut.vertex)) {
            problems.row(
                SPLITS,
                "a vertex that an earlier row lists for the same edge",
                cut.row,
            );
        }
        let Some(node) = cut.node else { continue };
        let Some(node) = node_of.get(node) else {
            problems.row(SPLITS, "a node that is not the id of a node", cut.row);
            continue;
        };
        let (node_batch, node_row) = node_starts.at(node);
        let point = geometry::point(&network.nodes[node_batch].points, node_row);
        let at = &lines.vertex(row, cut.vertex as usize)[..place_size];
        if geometry::place_key(&point[..place_size]) != geometry::place_key(at) {
            problems.row(SPLITS, "a node that is not at the vertex", cut.row);
        }
    }
    problems.is_empty().then_some(asked)
}

/// Split edges at the vertices listed in `splits`, recording each problem
/// with a row of `splits`.
///
/// Returns the new network, or `None` if there is any problem.
pub(crate) fn split_at_vertices(
    network: &Network,
    splits: &Table,
    problems: &mut Problems,
) -> Option<Network> {
    let asked = read_splits(network, splits, problems)?;
    apply_splits(network, &asked, problems)
}

/// Split edges at vertices that have been checked: each is between the ends
/// of its line, none is listed twice, and they are in the order of the edges
/// and along each line.
pub(crate) fn apply_splits(network: &Network, asked: &[Asked], problems: &mut Problems) -> Option<Network> {
    let layout = &network.edge_layout;
    let (size, place_size) = (layout.dimension.size(), geometry::place(layout.dimension).size());
    let mut next_node = next_id(network.nodes.iter().map(|batch| &batch.ids));
    let mut next_edge = next_id(network.edges.iter().map(|batch| &batch.ids));
    let mut out_of_ids = false;
    let mut take_id = |next: &mut Option<u64>| -> u64 {
        let id = next.unwrap_or_else(|| {
            out_of_ids = true;
            0
        });
        *next = id.checked_add(1);
        id
    };

    // each edge that is split is replaced by its pieces, and new nodes are made where none is named
    let mut new_node_at: HashMap<Place, u64> = HashMap::new();
    let mut new_node_coords: Vec<f64> = Vec::new();
    let nodes_have_m = geometry::has_m(network.node_layout.dimension);
    let mut new_node_ids = Vec::new();
    let mut edges = Vec::with_capacity(network.edges.len());
    // the splits are in the order of the edges, so they are read off as the edges go by
    let mut cuts = asked.iter().peekable();
    let mut position = 0;
    for batch in &network.edges {
        let rows_before = position;
        position += batch.ids.len();
        if cuts.peek().is_none_or(|cut| cut.edge >= position) {
            edges.push(batch.clone());
            continue;
        }
        let lines = Lines::new(&batch.lines);
        let (mut rows, mut ids, mut from, mut to) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut coords = Vec::new();
        let mut offsets = vec![0i32];
        let mut piece =
            |row: usize, id: u64, start: u64, end: u64, vertices: std::ops::RangeInclusive<usize>| {
                rows.push(row as u32);
                ids.push(id);
                from.push(start);
                to.push(end);
                let line = lines.line(row);
                coords.extend_from_slice(&line[size * vertices.start()..size * (vertices.end() + 1)]);
                offsets.push((coords.len() / size) as i32);
            };
        for (row, id) in batch.ids.values().iter().enumerate() {
            let last = lines.vertices(row) - 1;
            if cuts.peek().is_none_or(|cut| cut.edge != rows_before + row) {
                piece(row, *id, batch.from.value(row), batch.to.value(row), 0..=last);
                continue;
            }
            let (mut start_node, mut start_vertex) = (batch.from.value(row), 0);
            while let Some(cut) = cuts.next_if(|cut| cut.edge == rows_before + row) {
                let vertex = cut.vertex as usize;
                let numbers = &lines.vertex(row, vertex)[..place_size];
                let node = cut.node.unwrap_or_else(|| {
                    *new_node_at
                        .entry(geometry::place_key(numbers))
                        .or_insert_with(|| {
                            let node = take_id(&mut next_node);
                            new_node_coords.extend_from_slice(numbers);
                            if nodes_have_m {
                                // a new node has no measure
                                new_node_coords.push(geometry::NO_MEASURE);
                            }
                            new_node_ids.push(node);
                            node
                        })
                });
                piece(
                    row,
                    take_id(&mut next_edge),
                    start_node,
                    node,
                    start_vertex..=vertex,
                );
                (start_node, start_vertex) = (node, vertex);
            }
            piece(
                row,
                take_id(&mut next_edge),
                start_node,
                batch.to.value(row),
                start_vertex..=last,
            );
        }
        if coords.len() / size > i32::MAX as usize {
            problems.whole(Some("edges"), "a batch has more than 2^31 vertices once split");
            return None;
        }
        // the attributes of each piece are those of its edge
        let rows = UInt32Array::from(rows);
        let columns: Vec<ArrayRef> = batch
            .attributes
            .columns()
            .iter()
            .map(|column| take(column, &rows, None).expect("the rows are those of the batch"))
            .collect();
        let options = RecordBatchOptions::new().with_row_count(Some(rows.len()));
        let attributes = RecordBatch::try_new_with_options(layout.attributes.clone(), columns, &options);
        edges.push(EdgeBatch {
            ids: UInt64Array::from(ids),
            from: UInt64Array::from(from),
            to: UInt64Array::from(to),
            lines: geometry::line_array(coords, offsets, layout.dimension, layout.metadata.clone()),
            attributes: attributes.expect("the pieces have the attributes of their edges"),
        });
    }
    if out_of_ids {
        problems.whole(None, "there is no id left for a new node or edge");
        return None;
    }

    // the nodes, with the new nodes after them
    let (mut node_layout, mut nodes) = (network.node_layout.clone(), network.nodes.clone());
    if !new_node_ids.is_empty() {
        // a new node has no attributes, so every attribute must allow nulls
        let fields: Vec<Field> = node_layout
            .attributes
            .fields()
            .iter()
            .map(|field| field.as_ref().clone().with_nullable(true))
            .collect();
        let schema = Arc::new(Schema::new_with_metadata(
            fields,
            node_layout.attributes.metadata().clone(),
        ));
        for batch in &mut nodes {
            let options = RecordBatchOptions::new().with_row_count(Some(batch.ids.len()));
            let columns = batch.attributes.columns().to_vec();
            batch.attributes = RecordBatch::try_new_with_options(schema.clone(), columns, &options)
                .expect("only the nullability of the attributes changed");
        }
        let count = new_node_ids.len();
        let columns: Vec<ArrayRef> = schema
            .fields()
            .iter()
            .map(|field| new_null_array(field.data_type(), count))
            .collect();
        let options = RecordBatchOptions::new().with_row_count(Some(count));
        nodes.push(NodeBatch {
            ids: UInt64Array::from(new_node_ids),
            points: geometry::point_array(
                new_node_coords,
                node_layout.dimension,
                node_layout.metadata.clone(),
            ),
            attributes: RecordBatch::try_new_with_options(schema.clone(), columns, &options)
                .expect("a null column for each attribute"),
        });
        node_layout = Layout {
            attributes: schema,
            ..node_layout
        };
    }
    Some(Network {
        index: Default::default(),
        directed: network.directed,
        node_layout,
        nodes,
        edge_layout: layout.clone(),
        edges,
    })
}

/// Add vertices to edges and split every edge at the places of those
/// vertices, without searching the network for other places.
///
/// `asked` has been checked, and is in the order that vertices are added in.
/// An edge is split wherever it has a vertex at one of the places, between
/// its ends: the edge the vertex was added to, and any edge that already had
/// a vertex there. The pieces join at the node there with the lowest id, or
/// at a new node.
pub(crate) fn split_at_places(
    network: &Network,
    asked: &[vertices::Asked],
    problems: &mut Problems,
) -> Option<Network> {
    let place_size = geometry::place(network.edge_layout.dimension).size();
    let has_z = geometry::has_z(network.edge_layout.dimension);
    let starts = Starts::new(network.edges.iter().map(|batch| batch.ids.len()));
    // the places, and the node at each if there is one
    let mut node_at: IdMap<Place, Option<u64>> = IdMap::default();
    for vertex in asked {
        let (batch, row) = starts.at(vertex.edge);
        let lines = Lines::new(&network.edges[batch].lines);
        let (from, to) = (
            lines.vertex(row, vertex.segment as usize),
            lines.vertex(row, vertex.segment as usize + 1),
        );
        let place = vertices::place_of(vertex, from, to, has_z);
        node_at.insert(geometry::place_key(&place), None);
    }
    for batch in &network.nodes {
        for (row, id) in batch.ids.values().iter().enumerate() {
            let at = geometry::place_key(&geometry::point(&batch.points, row)[..place_size]);
            if let Some(node) = node_at.get_mut(&at) {
                *node = Some(node.map_or(*id, |node| node.min(*id)));
            }
        }
    }

    let added = vertices::insert(network, asked, problems)?;
    let mut cuts: Vec<Asked> = Vec::new();
    let mut edge = 0;
    for batch in &added.edges {
        let lines = Lines::new(&batch.lines);
        for row in 0..batch.ids.len() {
            let before = cuts.len();
            let mut last = 0;
            for (vertex, place) in runs(&lines, row, place_size) {
                last = vertex;
                if let (true, Some(node)) = (vertex > 0, node_at.get(&place)) {
                    cuts.push(Asked {
                        edge,
                        vertex: vertex as u64,
                        node: *node,
                        row: 0,
                    });
                }
            }
            // the last run of vertices is the end of the line
            if cuts[before..]
                .last()
                .is_some_and(|cut| cut.vertex as usize == last)
            {
                cuts.pop();
            }
            edge += 1;
        }
    }
    apply_splits(&added, &cuts, problems)
}
