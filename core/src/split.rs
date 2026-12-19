//! Split edges at vertices that they share with other edges.
//!
//! [`shared_vertices`] finds the vertices. [`split_at_vertices`] splits the
//! edges at the vertices it is given, and does not search.

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::Arc;

use arrow::array::{new_null_array, ArrayRef, Float64Array, UInt32Array, UInt64Array};
use arrow::compute::take;
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::{RecordBatch, RecordBatchOptions};

use crate::columns::{next_id, whole_numbers};
use crate::geometry::{self, Lines, Place};
use crate::network::{EdgeBatch, Layout, Network, NodeBatch};
use crate::problems::Problems;
use crate::table::Table;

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
    let mut mixed = 0u64;
    for part in place {
        mixed ^= part;
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        mixed ^= mixed >> 31;
    }
    mixed
}

/// A hasher for numbers that are already well mixed, which uses them as they are.
#[derive(Default)]
struct Mixed(u64);

impl Hasher for Mixed {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, _: &[u8]) {
        unreachable!("only fingerprints are hashed")
    }

    fn write_u64(&mut self, number: u64) {
        self.0 = number;
    }
}

type Fingerprints = HashSet<u64, BuildHasherDefault<Mixed>>;

/// The fingerprints of the places that edges visit more than once.
///
/// Most vertices are at a place that nothing else visits. Sorting one number
/// for each vertex finds the few places that may be shared, without holding
/// every place in a map. Two places can have one fingerprint, so a place
/// found here is only a candidate, to be counted exactly.
fn crowded(network: &Network, place_size: usize) -> Fingerprints {
    let mut visits: Vec<u64> = Vec::new();
    for batch in &network.edges {
        let lines = Lines::new(&batch.lines);
        visits.reserve(numbers_of(&batch.lines) / lines.size);
        for row in 0..batch.ids.len() {
            visits.extend(runs(&lines, row, place_size).map(|(_, at)| fingerprint(&at)));
        }
    }
    visits.sort_unstable();
    let mut crowded = Fingerprints::default();
    for pair in visits.windows(2) {
        if pair[0] == pair[1] {
            crowded.insert(pair[0]);
        }
    }
    crowded
}

/// How many numbers the coordinates of some lines have.
fn numbers_of(lines: &geoarrow_array::array::LineStringArray) -> usize {
    geometry::numbers(lines.coords()).len()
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
    let crowded = crowded(network, place_size);

    // what is at each place that may be shared: these are few beside all the places there are
    let mut seen: HashMap<Place, Seen> = HashMap::new();
    for batch in &network.nodes {
        for (row, id) in batch.ids.values().iter().enumerate() {
            let at = geometry::place_key(&geometry::point(&batch.points, row)[..place_size]);
            if crowded.contains(&fingerprint(&at)) {
                let at = seen.entry(at).or_default();
                at.node = Some(at.node.map_or(*id, |node| node.min(*id)));
            }
        }
    }
    for batch in &network.edges {
        let lines = Lines::new(&batch.lines);
        for row in 0..batch.ids.len() {
            for (_, at) in runs(&lines, row, place_size) {
                if crowded.contains(&fingerprint(&at)) {
                    let at = seen.entry(at).or_default();
                    at.visits = at.visits.saturating_add(1).min(2);
                }
            }
        }
    }

    let has_z = geometry::has_z(network.edge_layout.dimension);
    let (mut edge, mut vertex, mut node) = (Vec::new(), Vec::new(), Vec::new());
    let (mut x, mut y, mut z) = (Vec::new(), Vec::new(), Vec::new());
    for batch in &network.edges {
        let lines = Lines::new(&batch.lines);
        for row in 0..batch.ids.len() {
            let last_run = runs(&lines, row, place_size).last().map(|(first, _)| first);
            for (first, at) in runs(&lines, row, place_size).skip(1) {
                if Some(first) == last_run {
                    break;
                }
                if !crowded.contains(&fingerprint(&at)) {
                    continue;
                }
                let found = seen[&at];
                if found.visits < 2 {
                    continue;
                }
                let numbers = lines.vertex(row, first);
                edge.push(batch.ids.value(row));
                vertex.push(first as u32);
                node.push(found.node);
                x.push(numbers[0]);
                y.push(numbers[1]);
                if has_z {
                    z.push(numbers[2]);
                }
            }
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
struct Asked {
    vertex: u64,
    /// The node to join the pieces at, if one was named.
    node: Option<u64>,
    /// The row of the table of splits that asked for it.
    row: u64,
}

/// The splits asked for along one edge, and whether the edge was found.
#[derive(Default)]
struct Cuts {
    cuts: Vec<Asked>,
    found: bool,
}

/// Read the table of splits and check every row against the network.
/// Returns the splits by edge, in order along each line, or `None` if there
/// is any problem.
fn read_splits(network: &Network, splits: &Table, problems: &mut Problems) -> Option<HashMap<u64, Cuts>> {
    let edge = whole_numbers(splits, "edge", SPLITS, false, problems);
    let vertex = whole_numbers(splits, "vertex", SPLITS, false, problems);
    let node = whole_numbers(splits, "node", SPLITS, true, problems);
    let (edge, vertex) = (edge?, vertex?);
    let mut asked: HashMap<u64, Cuts> = HashMap::new();
    for row in 0..edge.len() {
        let (Some(edge), Some(vertex)) = (edge[row], vertex[row]) else {
            problems.row(SPLITS, "a null edge or vertex", row as u64);
            continue;
        };
        asked.entry(edge).or_default().cuts.push(Asked {
            vertex,
            node: node.as_ref().and_then(|node| node[row]),
            row: row as u64,
        });
    }

    // where the nodes that are named are
    let place_size = geometry::place(network.edge_layout.dimension).size();
    let mut named: HashMap<u64, Option<Place>> = HashMap::new();
    let mut new_node_needed = false;
    for cut in asked.values().flat_map(|cuts| &cuts.cuts) {
        match cut.node {
            Some(node) => drop(named.insert(node, None)),
            None => new_node_needed = true,
        }
    }
    for batch in &network.nodes {
        for (row, id) in batch.ids.values().iter().enumerate() {
            if let Some(at) = named.get_mut(id) {
                *at = Some(geometry::place_key(
                    &geometry::point(&batch.points, row)[..place_size],
                ));
            }
        }
    }
    if new_node_needed && geometry::has_m(network.node_layout.dimension) {
        problems.whole(
            Some("nodes"),
            "the nodes have M coordinates, which a new node cannot be given: remove M from the nodes",
        );
    }

    for batch in &network.edges {
        let lines = Lines::new(&batch.lines);
        for (row, id) in batch.ids.values().iter().enumerate() {
            let Some(found) = asked.get_mut(id) else { continue };
            found.found = true;
            found.cuts.sort_unstable_by_key(|cut| (cut.vertex, cut.row));
            let count = lines.vertices(row) as u64;
            let mut before = None;
            for cut in &found.cuts {
                if cut.vertex == 0 || cut.vertex >= count - 1 {
                    problems.row(
                        SPLITS,
                        "a vertex that is not between the ends of its line",
                        cut.row,
                    );
                    continue;
                }
                if before.replace(cut.vertex) == Some(cut.vertex) {
                    problems.row(
                        SPLITS,
                        "a vertex that an earlier row lists for the same edge",
                        cut.row,
                    );
                }
                let at = geometry::place_key(&lines.vertex(row, cut.vertex as usize)[..place_size]);
                match cut.node.map(|node| named[&node]) {
                    Some(None) => problems.row(SPLITS, "a node that is not the id of a node", cut.row),
                    Some(Some(place)) if place != at => {
                        problems.row(SPLITS, "a node that is not at the vertex", cut.row)
                    }
                    _ => {}
                }
            }
        }
    }
    for cut in asked
        .values()
        .filter(|cuts| !cuts.found)
        .flat_map(|cuts| &cuts.cuts)
    {
        problems.row(SPLITS, "an edge that is not the id of an edge", cut.row);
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
    let mut new_node_ids = Vec::new();
    let mut edges = Vec::with_capacity(network.edges.len());
    for batch in &network.edges {
        if !batch.ids.values().iter().any(|id| asked.contains_key(id)) {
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
            let Some(found) = asked.get(id) else {
                piece(row, *id, batch.from.value(row), batch.to.value(row), 0..=last);
                continue;
            };
            let (mut start_node, mut start_vertex) = (batch.from.value(row), 0);
            for cut in &found.cuts {
                let vertex = cut.vertex as usize;
                let numbers = &lines.vertex(row, vertex)[..place_size];
                let node = cut.node.unwrap_or_else(|| {
                    *new_node_at
                        .entry(geometry::place_key(numbers))
                        .or_insert_with(|| {
                            let node = take_id(&mut next_node);
                            new_node_coords.extend_from_slice(numbers);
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
        directed: network.directed,
        node_layout,
        nodes,
        edge_layout: layout.clone(),
        edges,
    })
}
