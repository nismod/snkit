//! Link nodes to the edges nearest to them.
//!
//! [`nearest_edges`] finds, for each node asked about, the nearest place on
//! an edge. [`link_nodes`] makes a node at each place it is given and an
//! edge to it, and does not search or measure.

use std::cmp::Ordering;
use std::sync::Arc;

use arrow::array::{new_null_array, ArrayRef, Float64Array, UInt64Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::{RecordBatch, RecordBatchOptions};
use rayon::prelude::*;

use crate::columns::{next_id, numbers, whole_numbers};
use crate::geometry::{self, Lines, Place};
use crate::graph::Starts;
use crate::index::IdMap;
use crate::metric::Metric;
use crate::network::{EdgeBatch, Layout, Network, FROM, ID, TO};
use crate::nodes::widened;
use crate::problems::Problems;
use crate::split::{self, parts};
use crate::table::Table;
use crate::vertices::{self, between};

const LINKS: &str = "links";

/// The greatest distance to search within where coordinates are longitude
/// and latitude, in metres. Beyond it the plane that a nearest place is
/// found on is no longer true enough.
const FARTHEST: f64 = 100_000.0;

/// The nearest place found so far to one node.
#[derive(Clone, Copy)]
struct Found {
    distance: f64,
    /// The id and the position of the edge.
    edge: (u64, usize),
    segment: usize,
    fraction: f64,
}

impl Found {
    /// Whether this is nearer than `other`, or as near and before it by
    /// edge id, segment and fraction.
    fn before(&self, other: &Found) -> bool {
        let key = |found: &Found| (found.edge.0, found.segment);
        self.distance
            .total_cmp(&other.distance)
            .then(key(self).cmp(&key(other)))
            .then(self.fraction.total_cmp(&other.fraction))
            .is_lt()
    }
}

/// Keep the nearer of what is found for each node.
fn nearer(mut a: Vec<Option<Found>>, b: Vec<Option<Found>>) -> Vec<Option<Found>> {
    for (a, b) in a.iter_mut().zip(b) {
        if b.is_some_and(|b| a.is_none_or(|a| b.before(&a))) {
            *a = b;
        }
    }
    a
}

/// Find the nearest place on an edge to each node asked about. See
/// [`Network::nearest_edges`].
pub(crate) fn nearest_edges(
    network: &Network,
    max_distance: f64,
    nodes: Option<&[u64]>,
    geographic: bool,
    every: bool,
    problems: &mut Problems,
) -> Option<Table> {
    if !(max_distance >= 0.0 && max_distance.is_finite()) {
        problems.whole(
            None,
            "the greatest distance must be a finite number, zero or more",
        );
    } else if geographic && max_distance > FARTHEST {
        problems.whole(
            None,
            format!("the greatest distance must be no more than {FARTHEST} metres where coordinates are longitude and latitude"),
        );
    }
    let metric = Metric { geographic };
    let node_of = network.node_lookup();
    let starts = Starts::new(network.nodes.iter().map(|batch| batch.ids.len()));

    // the nodes to find a place for: those named, or those that no edge joins
    let asked: Vec<usize> = match nodes {
        Some(ids) => {
            let found: Vec<usize> = ids.iter().filter_map(|id| node_of.get(*id)).collect();
            if found.len() < ids.len() {
                let missing = ids.len() - found.len();
                problems.whole(None, format!("{missing} of the nodes named are not ids of nodes"));
            }
            found
        }
        None => {
            let mut joined = vec![false; network.num_nodes()];
            for batch in &network.edges {
                for id in batch.from.values().iter().chain(batch.to.values()) {
                    joined[node_of.get(*id).expect("the ends of an edge are nodes")] = true;
                }
            }
            (0..joined.len()).filter(|node| !joined[*node]).collect()
        }
    };
    let has_z = geometry::has_z(network.edge_layout.dimension);
    let places: Vec<[f64; 2]> = asked
        .iter()
        .map(|node| {
            let (batch, row) = starts.at(*node);
            let point = geometry::point(&network.nodes[batch].points, row);
            [point[0], point[1]]
        })
        .collect();
    if geographic {
        for (node, place) in asked.iter().zip(&places) {
            if place[1].abs() > 90.0 {
                problems.row("nodes", "a latitude outside -90 to 90", *node as u64);
            }
        }
    }
    if !problems.is_empty() {
        return None;
    }

    // the nodes by the cell of a grid they are in. A cell is at least as wide as the distance to search.
    let farthest_north = places.iter().map(|place| place[1].abs()).fold(0.0, f64::max);
    let span = metric.span(max_distance, farthest_north);
    let width = span.map(|span| if span > 0.0 { span } else { 1.0 });
    let cell = |place: [f64; 2]| {
        (
            (place[0] / width[0]).floor() as i64,
            (place[1] / width[1]).floor() as i64,
        )
    };
    let mut sorted: Vec<((i64, i64), usize)> = places
        .iter()
        .enumerate()
        .map(|(at, place)| (cell(*place), at))
        .collect();
    sorted.sort_unstable();
    let mut cells: IdMap<(i64, i64), (usize, usize)> = IdMap::default();
    for (at, (cell, _)) in sorted.iter().enumerate() {
        cells.entry(*cell).or_insert((at, at)).1 = at + 1;
    }

    // every segment is tried against the nodes in the cells it passes or comes near
    let views: Vec<Lines> = network
        .edges
        .iter()
        .map(|batch| Lines::new(&batch.lines))
        .collect();
    let edge_starts = Starts::new(network.edges.iter().map(|batch| batch.ids.len()));
    let found = parts(network)
        .par_iter()
        .fold(
            || (vec![None; places.len()], Vec::new()),
            |(mut found, mut all): (Vec<Option<Found>>, Vec<(usize, Found)>), (batch, rows)| {
                let lines = &views[*batch];
                for row in rows.clone() {
                    let edge = (network.edges[*batch].ids.value(row), edge_starts.of(*batch) + row);
                    for segment in 0..lines.vertices(row) - 1 {
                        let (a, b) = (lines.vertex(row, segment), lines.vertex(row, segment + 1));
                        let (a, b) = ([a[0], a[1]], [b[0], b[1]]);
                        let mut try_node = |at: usize| {
                            let fraction = metric.nearest_along(places[at], a, b);
                            let nearest = [between(a[0], b[0], fraction), between(a[1], b[1], fraction)];
                            let distance = metric.apart(places[at], nearest);
                            let this = Found {
                                distance,
                                edge,
                                segment,
                                fraction,
                            };
                            if distance > max_distance {
                                return;
                            }
                            if every {
                                all.push((at, this));
                            } else if found[at].is_none_or(|best| this.before(&best)) {
                                found[at] = Some(this);
                            }
                        };
                        let low = cell([a[0].min(b[0]) - span[0], a[1].min(b[1]) - span[1]]);
                        let high = cell([a[0].max(b[0]) + span[0], a[1].max(b[1]) + span[1]]);
                        let across =
                            (high.0 as i128 - low.0 as i128 + 1) * (high.1 as i128 - low.1 as i128 + 1);
                        if across > places.len() as i128 {
                            // a long segment passes more cells than there are nodes
                            (0..places.len()).for_each(&mut try_node);
                            continue;
                        }
                        for x in low.0..=high.0 {
                            for y in low.1..=high.1 {
                                if let Some((start, end)) = cells.get(&(x, y)) {
                                    sorted[*start..*end].iter().for_each(|(_, at)| try_node(*at));
                                }
                            }
                        }
                    }
                }
                (found, all)
            },
        )
        .reduce(
            || (vec![None; places.len()], Vec::new()),
            |a, mut b| {
                let mut all = a.1;
                all.append(&mut b.1);
                (nearer(a.0, b.0), all)
            },
        );
    let place_of = |found: &Found| {
        let (batch, row) = edge_starts.at(found.edge.1);
        let (a, b) = (
            views[batch].vertex(row, found.segment),
            views[batch].vertex(row, found.segment + 1),
        );
        [
            between(a[0], b[0], found.fraction),
            between(a[1], b[1], found.fraction),
        ]
    };
    let rows: Vec<(usize, Found)> = if every {
        // of each edge, the nearest place to the node
        let mut all = found.1;
        all.sort_by(|a, b| {
            (a.0, a.1.edge.0).cmp(&(b.0, b.1.edge.0)).then_with(|| {
                if a.1.before(&b.1) {
                    Ordering::Less
                } else {
                    Ordering::Greater
                }
            })
        });
        all.dedup_by(|b, a| a.0 == b.0 && a.1.edge.0 == b.1.edge.0);
        // of the edges that are nearest at one place, such as their shared end, the lowest id
        let key = |row: &(usize, Found)| (row.0, geometry::place_key(&place_of(&row.1)));
        all.sort_by(|a, b| key(a).cmp(&key(b)).then(a.1.edge.0.cmp(&b.1.edge.0)));
        all.dedup_by(|b, a| key(a) == key(b));
        // the nearest first for each node
        all.sort_by(|a, b| {
            a.0.cmp(&b.0).then_with(|| {
                if a.1.before(&b.1) {
                    Ordering::Less
                } else {
                    Ordering::Greater
                }
            })
        });
        all
    } else {
        let nearest = found.0.into_iter().enumerate();
        nearest.filter_map(|(at, found)| Some((at, found?))).collect()
    };

    let (mut node, mut edge, mut segment, mut fraction) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (mut x, mut y, mut z, mut distance) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (at, found) in &rows {
        let (batch, row) = starts.at(asked[*at]);
        node.push(network.nodes[batch].ids.value(row));
        let (batch, row) = edge_starts.at(found.edge.1);
        let (a, b) = (
            views[batch].vertex(row, found.segment),
            views[batch].vertex(row, found.segment + 1),
        );
        edge.push(found.edge.0);
        segment.push(found.segment as u64);
        fraction.push(found.fraction);
        x.push(between(a[0], b[0], found.fraction));
        y.push(between(a[1], b[1], found.fraction));
        if has_z {
            z.push(between(a[2], b[2], found.fraction));
        }
        distance.push(found.distance);
    }
    let mut fields = vec![
        Field::new("node", DataType::UInt64, false),
        Field::new("edge", DataType::UInt64, false),
        Field::new("segment", DataType::UInt64, false),
        Field::new("fraction", DataType::Float64, false),
        Field::new("x", DataType::Float64, false),
        Field::new("y", DataType::Float64, false),
    ];
    let mut columns: Vec<ArrayRef> = vec![
        Arc::new(UInt64Array::from(node)),
        Arc::new(UInt64Array::from(edge)),
        Arc::new(UInt64Array::from(segment)),
        Arc::new(Float64Array::from(fraction)),
        Arc::new(Float64Array::from(x)),
        Arc::new(Float64Array::from(y)),
    ];
    if has_z {
        fields.push(Field::new("z", DataType::Float64, false));
        columns.push(Arc::new(Float64Array::from(z)));
    }
    fields.push(Field::new("distance", DataType::Float64, false));
    columns.push(Arc::new(Float64Array::from(distance)));
    let batch = RecordBatch::try_new(Arc::new(Schema::new(fields)), columns);
    Some(Table::from_batch(batch.expect("the columns have one length")))
}

/// One link to make.
struct Link {
    /// The id of the node to link, and its numbers as far as its place.
    node: (u64, Vec<f64>),
    /// The vertex to add to the edge, with the place to link to.
    vertex: vertices::Asked,
    place: Vec<f64>,
}

/// Read the table of links and check every row against the network.
fn read(network: &Network, links: &Table, problems: &mut Problems) -> Option<Vec<Link>> {
    let node = whole_numbers(links, "node", LINKS, false, problems);
    let edge = whole_numbers(links, "edge", LINKS, false, problems);
    let segment = whole_numbers(links, "segment", LINKS, false, problems);
    let fraction = numbers(links, "fraction", LINKS, problems);
    let has = |name: &str| links.schema().index_of(name).is_ok();
    let (x, y) = match (has("x"), has("y")) {
        (true, true) => (
            numbers(links, "x", LINKS, problems),
            numbers(links, "y", LINKS, problems),
        ),
        (false, false) => (None, None),
        _ => {
            problems.whole(Some(LINKS), "'x' and 'y' must both be given, or neither");
            (None, None)
        }
    };
    let has_z = geometry::has_z(network.edge_layout.dimension);
    let z = if has_z && has("z") {
        numbers(links, "z", LINKS, problems)
    } else {
        None
    };
    let (node, edge, segment, fraction) = (node?, edge?, segment?, fraction?);
    if !problems.is_empty() {
        return None;
    }

    let (node_of, edge_of) = (network.node_lookup(), network.edge_lookup());
    let node_starts = Starts::new(network.nodes.iter().map(|batch| batch.ids.len()));
    let edge_starts = Starts::new(network.edges.iter().map(|batch| batch.ids.len()));
    let place_size = geometry::place(network.edge_layout.dimension).size();
    let mut read = Vec::with_capacity(node.len());
    for row in 0..node.len() {
        let at = row as u64;
        let (Some(node), Some(edge), Some(segment), Some(fraction)) =
            (node[row], edge[row], segment[row], fraction[row])
        else {
            problems.row(LINKS, "a null node, edge, segment or fraction", at);
            continue;
        };
        if !(0.0..=1.0).contains(&fraction) {
            problems.row(LINKS, "a fraction that is not from 0 to 1", at);
            continue;
        }
        let given = match (x.as_ref().map(|x| x[row]), y.as_ref().map(|y| y[row])) {
            (Some(Some(x)), Some(Some(y))) => Some(([x, y], z.as_ref().and_then(|z| z[row]))),
            (None | Some(None), None | Some(None)) => None,
            _ => {
                problems.row(LINKS, "an x without a y, or a y without an x", at);
                None
            }
        };
        let finite = |(xy, z): &([f64; 2], Option<f64>)| {
            xy.iter().all(|number| number.is_finite()) && z.is_none_or(f64::is_finite)
        };
        if !given.as_ref().is_none_or(finite) {
            problems.row(LINKS, "a place that is not finite", at);
            continue;
        }
        let Some(node_at) = node_of.get(node) else {
            problems.row(LINKS, "a node that is not the id of a node", at);
            continue;
        };
        let Some(edge) = edge_of.get(edge) else {
            problems.row(LINKS, "an edge that is not the id of an edge", at);
            continue;
        };
        let (batch, line) = edge_starts.at(edge);
        let lines = Lines::new(&network.edges[batch].lines);
        if segment + 1 >= lines.vertices(line) as u64 {
            problems.row(LINKS, "a segment that its line does not have", at);
            continue;
        }
        // where the link goes: as given, or worked out from the fraction
        let (from, to) = (
            lines.vertex(line, segment as usize),
            lines.vertex(line, segment as usize + 1),
        );
        let along = |axis: usize| between(from[axis], to[axis], fraction);
        let mut place = match given {
            Some((xy, _)) => xy.to_vec(),
            None => vec![along(0), along(1)],
        };
        if has_z {
            place.push(given.and_then(|(_, z)| z).unwrap_or_else(|| along(2)));
        }
        let (batch, point) = node_starts.at(node_at);
        let point = geometry::point(&network.nodes[batch].points, point)[..place_size].to_vec();
        read.push(Link {
            node: (node, point),
            vertex: vertices::Asked {
                edge,
                segment,
                fraction,
                place: Some(([place[0], place[1]], place.get(2).copied())),
            },
            place,
        });
    }
    problems.is_empty().then_some(read)
}

/// Link each node listed to the place on an edge listed for it, recording
/// each problem with a row of `links`.
///
/// Returns the new network, or `None` if there is any problem.
pub(crate) fn link_nodes(
    network: &Network,
    links: &Table,
    columns: &[String],
    problems: &mut Problems,
) -> Option<Network> {
    let given = links;
    let links = read(network, given, problems);
    // the columns of the links to put on the new edges, each as one array
    let attributes = &network.edge_layout.attributes;
    let mut carried: Vec<(Arc<Field>, ArrayRef)> = Vec::new();
    for name in columns {
        let taken = [ID, FROM, TO].contains(&name.as_str()) || *name == network.edge_layout.geometry;
        let Ok(index) = given.schema().index_of(name) else {
            problems.whole(Some(LINKS), format!("no '{name}' column to put on the new edges"));
            continue;
        };
        let field = given.schema().field(index);
        if taken {
            problems.whole(
                Some(LINKS),
                format!("'{name}' is a topology or geometry column of the edges, which cannot be given"),
            );
        } else if let Some(ours) = attributes
            .field_with_name(name)
            .ok()
            .filter(|ours| ours.data_type() != field.data_type())
        {
            problems.whole(
                Some(LINKS),
                format!(
                    "'{name}' is {} in the links and {} in the edges",
                    field.data_type(),
                    ours.data_type()
                ),
            );
        } else if carried.iter().any(|(other, _)| other.name() == name) {
            problems.whole(Some(LINKS), format!("'{name}' is named more than once"));
        } else {
            let arrays: Vec<&dyn arrow::array::Array> = given
                .batches()
                .iter()
                .map(|batch| batch.column(index).as_ref())
                .collect();
            let values = if arrays.is_empty() {
                arrow::array::new_empty_array(field.data_type())
            } else {
                arrow::compute::concat(&arrays).expect("the batches of a table have one type")
            };
            carried.push((Arc::new(field.clone().with_nullable(true)), values));
        }
    }
    if !problems.is_empty() {
        return None;
    }
    let links = links?;
    if links.is_empty() {
        return Some(network.clone());
    }
    let layout = &network.edge_layout;
    let (size, place_size) = (layout.dimension.size(), geometry::place(layout.dimension).size());
    let edge_starts = Starts::new(network.edges.iter().map(|batch| batch.ids.len()));
    let key = |place: &[f64]| geometry::place_key(&place[..place_size]);

    // 1. a vertex at each place, on its edge. One that is already there is not added again.
    let mut to_add: Vec<vertices::Asked> = links.iter().map(|link| link.vertex).collect();
    to_add.sort_by(vertices::in_order);
    let with_vertices = vertices::insert(network, &to_add, problems)?;

    // 2. split each edge at those vertices, unless the place is an end of the edge
    let mut cuts: Vec<split::Asked> = Vec::new();
    // the node at each place that needs none made: the end of an edge
    let mut node_at: IdMap<Place, u64> = IdMap::default();
    for link in &links {
        let (batch, row) = edge_starts.at(link.vertex.edge);
        let edges = &with_vertices.edges[batch];
        let lines = Lines::new(&edges.lines);
        let last = lines.vertices(row) - 1;
        let place = key(&link.place);
        if key(lines.vertex(row, 0)) == place {
            node_at.insert(place, edges.from.value(row));
        } else if key(lines.vertex(row, last)) == place {
            node_at.insert(place, edges.to.value(row));
        } else {
            // the vertex is at or after the start of its segment, since vertices are only ever added
            let vertex =
                (link.vertex.segment as usize..last).find(|vertex| key(lines.vertex(row, *vertex)) == place);
            let vertex = vertex.expect("the vertex was added to the line");
            cuts.push(split::Asked {
                edge: link.vertex.edge,
                vertex: vertex as u64,
                node: None,
                row: 0,
            });
        }
    }
    cuts.sort_unstable_by_key(|cut| (cut.edge, cut.vertex));
    cuts.dedup_by_key(|cut| (cut.edge, cut.vertex));
    let split = split::apply_splits(&with_vertices, &cuts, problems)?;

    // the nodes that the split made are after those there were
    let mut made = 0;
    for batch in &split.nodes {
        for (row, id) in batch.ids.values().iter().enumerate() {
            if made >= network.num_nodes() {
                node_at
                    .entry(key(geometry::point(&batch.points, row)))
                    .or_insert(*id);
            }
            made += 1;
        }
    }

    // 3. an edge from each node to the node at its place, with no attributes
    let Some(first_id) = next_id(split.edges.iter().map(|batch| &batch.ids)) else {
        problems.whole(None, "there is no id left for a new edge");
        return None;
    };
    if first_id.checked_add(links.len() as u64).is_none() {
        problems.whole(None, "there is no id left for a new edge");
        return None;
    }
    // the new edges have nothing in the columns of the edges but what is given, so each may be null
    let mut fields: Vec<Field> = layout
        .attributes
        .fields()
        .iter()
        .map(|field| field.as_ref().clone().with_nullable(true))
        .collect();
    for (field, _) in &carried {
        if layout.attributes.index_of(field.name()).is_err() {
            fields.push(field.as_ref().clone());
        }
    }
    let schema = Arc::new(Schema::new_with_metadata(
        fields,
        layout.attributes.metadata().clone(),
    ));
    let mut edges: Vec<EdgeBatch> = split.edges.clone();
    for batch in &mut edges {
        batch.attributes = widened(&batch.attributes, &schema, batch.ids.len());
    }
    let count = links.len();
    let (mut to, mut coords) = (Vec::with_capacity(count), Vec::with_capacity(2 * size * count));
    for link in &links {
        to.push(node_at[&key(&link.place)]);
        for end in [&link.node.1, &link.place] {
            coords.extend_from_slice(end);
            if size > place_size {
                // there is nothing to measure along a link
                coords.push(geometry::NO_MEASURE);
            }
        }
    }
    let columns: Vec<ArrayRef> = schema
        .fields()
        .iter()
        .map(
            |field| match carried.iter().find(|(given, _)| given.name() == field.name()) {
                Some((_, values)) => values.clone(),
                None => new_null_array(field.data_type(), count),
            },
        )
        .collect();
    let options = RecordBatchOptions::new().with_row_count(Some(count));
    edges.push(EdgeBatch {
        ids: UInt64Array::from_iter_values(first_id..first_id + count as u64),
        from: UInt64Array::from_iter_values(links.iter().map(|link| link.node.0)),
        to: UInt64Array::from(to),
        lines: geometry::line_array(
            coords,
            (0..=count as i32).map(|line| 2 * line).collect(),
            layout.dimension,
            layout.metadata.clone(),
        ),
        attributes: RecordBatch::try_new_with_options(schema.clone(), columns, &options)
            .expect("a null column for each attribute"),
    });
    Some(Network {
        index: Default::default(),
        directed: split.directed,
        node_layout: split.node_layout.clone(),
        nodes: split.nodes.clone(),
        edge_layout: Layout {
            attributes: schema,
            ..layout.clone()
        },
        edges,
    })
}
