//! Merge nodes that are near one another.
//!
//! [`near_nodes`] finds the groups. [`merge_nodes`] merges the groups it is
//! given, and does not search or measure.
//!
//! Distance is planar, in the units of the coordinates, or on a sphere, in
//! metres, where the coordinates are longitude and latitude in degrees. On
//! the sphere each node is a point in three dimensions, so no distance or
//! search has a special case at the antimeridian or the poles.

use std::collections::HashMap;
use std::sync::Arc;

use arrow::array::{ArrayRef, Float64Array, ListArray, UInt64Array};
use arrow::buffer::OffsetBuffer;
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;

use crate::columns::{number_lists, numbers, whole_number_lists};
use crate::components::find;
use crate::geometry::{self, Lines};
use crate::graph::{At, Starts};
use crate::network::{EdgeBatch, Layout, Network, NodeBatch};
use crate::problems::Problems;
use crate::reduce::{self, Rows, Source};
use crate::table::Table;

const GROUPS: &str = "groups";

/// The mean radius of the Earth, in metres.
const RADIUS: f64 = 6_371_008.8;

/// The point on a unit sphere at a longitude and latitude in degrees.
fn on_sphere(longitude: f64, latitude: f64) -> [f64; 3] {
    let (longitude, latitude) = (longitude.to_radians(), latitude.to_radians());
    [
        latitude.cos() * longitude.cos(),
        latitude.cos() * longitude.sin(),
        latitude.sin(),
    ]
}

/// The straight distance between two points.
fn straight(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
}

/// How distance is measured.
#[derive(Clone, Copy)]
struct Metric {
    geographic: bool,
}

impl Metric {
    /// Where a node is for measuring: on the plane, or on a unit sphere.
    fn position(self, x: f64, y: f64) -> [f64; 3] {
        if self.geographic {
            on_sphere(x, y)
        } else {
            [x, y, 0.0]
        }
    }

    /// The distance between two positions: planar, or in metres over the sphere.
    fn distance(self, a: &[f64; 3], b: &[f64; 3]) -> f64 {
        let straight = straight(a, b);
        if self.geographic {
            2.0 * RADIUS * (straight / 2.0).min(1.0).asin()
        } else {
            straight
        }
    }

    /// The straight distance between positions that are `tolerance` apart.
    fn reach(self, tolerance: f64) -> f64 {
        if self.geographic {
            2.0 * (tolerance / (2.0 * RADIUS))
                .min(std::f64::consts::FRAC_PI_2)
                .sin()
        } else {
            tolerance
        }
    }

    /// The middle of some nodes, as coordinates: the mean of their positions.
    fn middle(self, members: &[usize], x: &[f64], y: &[f64], positions: &[[f64; 3]]) -> (f64, f64) {
        let first = members[0];
        // nodes at one place stay exactly there
        if members
            .iter()
            .all(|node| x[*node] == x[first] && y[*node] == y[first])
        {
            return (x[first], y[first]);
        }
        let count = members.len() as f64;
        let mut mean = [0.0; 3];
        for node in members {
            for axis in 0..3 {
                mean[axis] += positions[*node][axis] / count;
            }
        }
        if !self.geographic {
            return (mean[0], mean[1]);
        }
        let length = straight(&mean, &[0.0; 3]);
        if length < 1e-12 {
            // the nodes are spread evenly round the sphere, which has no middle
            return (x[first], y[first]);
        }
        let latitude = mean[2].atan2(mean[0].hypot(mean[1])).to_degrees();
        (mean[1].atan2(mean[0]).to_degrees(), latitude)
    }
}

fn list_column<T: arrow::datatypes::ArrowPrimitiveType>(lists: &[Vec<T::Native>]) -> ArrayRef {
    let mut ends = Vec::with_capacity(lists.len() + 1);
    ends.push(0i32);
    for list in lists {
        ends.push(ends[ends.len() - 1] + list.len() as i32);
    }
    let values = arrow::array::PrimitiveArray::<T>::from_iter_values(lists.iter().flatten().copied());
    let field = Arc::new(Field::new_list_field(T::DATA_TYPE, false));
    Arc::new(ListArray::new(
        field,
        OffsetBuffer::new(ends.into()),
        Arc::new(values),
        None,
    ))
}

/// Find the groups of nodes that are within `tolerance` of one another. See
/// [`Network::near_nodes`].
pub(crate) fn near_nodes(
    network: &Network,
    tolerance: f64,
    geographic: bool,
    problems: &mut Problems,
) -> Option<Table> {
    if !(tolerance >= 0.0 && tolerance.is_finite()) {
        problems.whole(None, "the tolerance must be a finite number, zero or more");
    }
    let metric = Metric { geographic };
    let has_z = geometry::has_z(network.node_layout.dimension);
    let count = network.num_nodes();
    let (mut ids, mut x, mut y, mut z) = (Vec::with_capacity(count), Vec::new(), Vec::new(), Vec::new());
    for batch in &network.nodes {
        ids.extend_from_slice(batch.ids.values());
        for row in 0..batch.ids.len() {
            let point = geometry::point(&batch.points, row);
            if geographic && point[1].abs() > 90.0 {
                problems.row("nodes", "a latitude outside -90 to 90", x.len() as u64);
            }
            x.push(point[0]);
            y.push(point[1]);
            if has_z {
                z.push(point[2]);
            }
        }
    }
    if !problems.is_empty() {
        return None;
    }
    let positions: Vec<[f64; 3]> = (0..count).map(|node| metric.position(x[node], y[node])).collect();

    // nodes by the cell of a grid they are in: nodes within reach are in the same cell or the next
    // the cells are a little wider than the reach, so that rounding cannot put a pair two cells apart
    let reach = metric.reach(tolerance) * (1.0 + 1e-9);
    let cell = |position: &[f64; 3]| -> [f64; 3] {
        // with no reach, a cell is a single position
        position.map(|number| {
            if reach > 0.0 {
                (number / reach).floor()
            } else {
                number
            }
        })
    };
    let key = |cell: [f64; 3]| cell.map(|number| (number + 0.0).to_bits());
    let mut cells: HashMap<[u64; 3], Vec<usize>> = HashMap::new();
    for (node, position) in positions.iter().enumerate() {
        cells.entry(key(cell(position))).or_default().push(node);
    }
    let steps: &[f64] = if reach > 0.0 { &[-1.0, 0.0, 1.0] } else { &[0.0] };
    let depths: &[f64] = if geographic { steps } else { &[0.0] };
    let mut parent: Vec<usize> = (0..count).collect();
    for (node, position) in positions.iter().enumerate() {
        let at = cell(position);
        for (dx, dy, dz) in steps.iter().flat_map(|dx| {
            steps
                .iter()
                .flat_map(move |dy| depths.iter().map(move |dz| (dx, dy, dz)))
        }) {
            let Some(others) = cells.get(&key([at[0] + dx, at[1] + dy, at[2] + dz])) else {
                continue;
            };
            for other in others.iter().filter(|other| **other < node) {
                if metric.distance(position, &positions[*other]) <= tolerance {
                    let (a, b) = (find(&mut parent, node), find(&mut parent, *other));
                    parent[a.max(b)] = a.min(b);
                }
            }
        }
    }

    // the groups of two or more, each in order of id, and in order of their lowest id
    let mut members: HashMap<usize, Vec<usize>> = HashMap::new();
    for node in 0..count {
        members.entry(find(&mut parent, node)).or_default().push(node);
    }
    let mut groups: Vec<Vec<usize>> = members.into_values().filter(|group| group.len() > 1).collect();
    for group in &mut groups {
        group.sort_unstable_by_key(|node| ids[*node]);
    }
    groups.sort_unstable_by_key(|group| ids[group[0]]);

    let (mut nodes, mut distances) = (Vec::new(), Vec::new());
    let (mut to_x, mut to_y, mut to_z) = (Vec::new(), Vec::new(), Vec::new());
    for group in &groups {
        let (middle_x, middle_y) = metric.middle(group, &x, &y, &positions);
        let middle = metric.position(middle_x, middle_y);
        nodes.push(group.iter().map(|node| ids[*node]).collect::<Vec<u64>>());
        distances.push(
            group
                .iter()
                .map(|node| metric.distance(&positions[*node], &middle))
                .collect::<Vec<f64>>(),
        );
        to_x.push(middle_x);
        to_y.push(middle_y);
        if has_z {
            let same = group.iter().all(|node| z[*node] == z[group[0]]);
            let mean = group.iter().map(|node| z[*node] / group.len() as f64).sum();
            to_z.push(if same { z[group[0]] } else { mean });
        }
    }
    let mut columns = vec![
        list_column::<arrow::datatypes::UInt64Type>(&nodes),
        list_column::<arrow::datatypes::Float64Type>(&distances),
        Arc::new(Float64Array::from(to_x)) as ArrayRef,
        Arc::new(Float64Array::from(to_y)),
    ];
    let mut fields = vec![
        Field::new("nodes", columns[0].data_type().clone(), false),
        Field::new("distances", columns[1].data_type().clone(), false),
        Field::new("x", DataType::Float64, false),
        Field::new("y", DataType::Float64, false),
    ];
    if has_z {
        columns.push(Arc::new(Float64Array::from(to_z)));
        fields.push(Field::new("z", DataType::Float64, false));
    }
    let batch = RecordBatch::try_new(Arc::new(Schema::new(fields)), columns);
    Some(Table::from_batch(batch.expect("the columns have one length")))
}

/// One group of nodes to merge.
struct Group {
    /// Where each node is among the nodes, in the order listed.
    members: Vec<usize>,
    /// The id the merged node keeps: the lowest of the group.
    id: u64,
    /// Where the merged node is put: X and Y, and Z if the nodes have it.
    place: Vec<f64>,
    /// The row of the table of groups that lists it.
    row: u64,
}

/// What happens to the end of an edge at a node of a group.
#[derive(Clone, Copy)]
struct Moved {
    group: usize,
    /// Whether the end is moved to the merged node. If not, a vertex is added there.
    near: bool,
}

/// Read the table of groups and check every row against the network.
fn read_groups(
    network: &Network,
    groups: &Table,
    tolerance: f64,
    problems: &mut Problems,
) -> Option<(Vec<Group>, HashMap<u64, Moved>)> {
    if tolerance.is_nan() || tolerance < 0.0 {
        problems.whole(None, "the tolerance must be a number, zero or more");
    }
    let has_z = geometry::has_z(network.node_layout.dimension);
    if geometry::has_m(network.node_layout.dimension) {
        problems.whole(
            Some("nodes"),
            "the nodes have M coordinates, which a merged node cannot be given: remove M from the nodes",
        );
    }
    let nodes = whole_number_lists(groups, "nodes", GROUPS, problems);
    let distances = number_lists(groups, "distances", GROUPS, problems);
    let x = numbers(groups, "x", GROUPS, problems);
    let y = numbers(groups, "y", GROUPS, problems);
    let z = if has_z {
        Some(numbers(groups, "z", GROUPS, problems)?)
    } else {
        None
    };
    let (nodes, distances, x, y) = (nodes?, distances?, x?, y?);

    let node_of: HashMap<u64, usize> = network
        .nodes
        .iter()
        .flat_map(|batch| batch.ids.values().iter().copied())
        .enumerate()
        .map(|(at, id)| (id, at))
        .collect();
    let mut read = Vec::new();
    let mut moved: HashMap<u64, Moved> = HashMap::new();
    for row in 0..nodes.len() {
        let at = row as u64;
        let mut fits = true;
        let mut report = |problems: &mut Problems, what: &str| {
            problems.row(GROUPS, what, at);
            fits = false;
        };
        let place: Vec<Option<f64>> = [Some(&x), Some(&y), z.as_ref()]
            .into_iter()
            .flatten()
            .map(|column| column[row])
            .collect();
        if !place.iter().all(|number| number.is_some_and(f64::is_finite)) {
            report(problems, "a place that is null or not finite");
        }
        let (Some(nodes), Some(distances)) = (&nodes[row], &distances[row]) else {
            continue;
        };
        if nodes.is_empty() {
            report(problems, "an empty list of nodes");
        }
        if distances.len() != nodes.len() {
            report(problems, "distances that are not one for each node");
            continue;
        }
        if distances
            .iter()
            .any(|distance| distance.is_nan() || *distance < 0.0)
        {
            report(problems, "a distance that is not a number, or is negative");
        }
        let members: Option<Vec<usize>> = nodes.iter().map(|id| node_of.get(id).copied()).collect();
        let Some(members) = members else {
            report(problems, "a node that is not the id of a node");
            continue;
        };
        let mut again = false;
        for (id, distance) in nodes.iter().zip(distances) {
            let near = *distance <= tolerance;
            let group = read.len();
            again |= moved.insert(*id, Moved { group, near }).is_some();
        }
        if again {
            report(problems, "a node that is listed more than once");
        }
        if fits {
            read.push(Group {
                members,
                id: *nodes.iter().min().expect("the list is not empty"),
                place: place.into_iter().flatten().collect(),
                row: at,
            });
        }
    }
    problems.is_empty().then_some((read, moved))
}

/// Merge each group of nodes listed in `groups` into one node, recording
/// each problem with a row of `groups` or with `reducers`.
///
/// Returns the new network, or `None` if there is any problem.
pub(crate) fn merge_nodes(
    network: &Network,
    groups: &Table,
    tolerance: f64,
    reducers: &[(String, String)],
    problems: &mut Problems,
) -> Option<Network> {
    let read = read_groups(network, groups, tolerance, problems);
    let plan = reduce::plan(&network.node_layout.attributes, reducers, "nodes", problems);
    let ((groups, moved), plan) = (read?, plan?);

    // the nodes: each group becomes one node, in the row of its node with the lowest id
    let layout = &network.node_layout;
    let mut nodes = Vec::with_capacity(network.nodes.len());
    let mut sources = Vec::with_capacity(network.nodes.len());
    for (index, batch) in network.nodes.iter().enumerate() {
        if !batch.ids.values().iter().any(|id| moved.contains_key(id)) {
            nodes.push(batch.clone());
            sources.push(Rows::Whole(index));
            continue;
        }
        let (mut ids, mut coords, mut rows) = (Vec::new(), Vec::new(), Vec::new());
        for (row, id) in batch.ids.values().iter().enumerate() {
            match moved.get(id) {
                None => {
                    coords.extend_from_slice(geometry::point(&batch.points, row));
                    rows.push(Source::Kept((index, row)));
                }
                Some(found) if groups[found.group].id == *id => {
                    coords.extend_from_slice(&groups[found.group].place);
                    rows.push(Source::Merged(found.group));
                }
                Some(_) => continue,
            }
            ids.push(*id);
        }
        nodes.push(NodeBatch {
            ids: UInt64Array::from(ids),
            points: geometry::point_array(coords, layout.dimension, layout.metadata.clone()),
            // the attributes are reduced below
            attributes: batch.attributes.clone(),
        });
        sources.push(Rows::Each(rows));
    }
    let starts = Starts::new(network.nodes.iter().map(|batch| batch.ids.len()));
    let given: Vec<&RecordBatch> = network.nodes.iter().map(|batch| &batch.attributes).collect();
    let members: Vec<Vec<At>> = groups
        .iter()
        .map(|group| group.members.iter().map(|node| starts.at(*node)).collect())
        .collect();
    let rows: Vec<u64> = groups.iter().map(|group| group.row).collect();
    let attributes = reduce::apply(&plan, &given, &members, &sources, (GROUPS, &rows), problems)?;
    for (batch, attributes) in nodes.iter_mut().zip(attributes) {
        batch.attributes = attributes;
    }

    // the edges: each end at a node of a group goes to the merged node
    let edge_layout = &network.edge_layout;
    let size = edge_layout.dimension.size();
    let place_size = geometry::place(edge_layout.dimension).size();
    let mut edges = Vec::with_capacity(network.edges.len());
    for batch in &network.edges {
        let touched = |ids: &UInt64Array| ids.values().iter().any(|id| moved.contains_key(id));
        if !touched(&batch.from) && !touched(&batch.to) {
            edges.push(batch.clone());
            continue;
        }
        let lines = Lines::new(&batch.lines);
        let (mut from, mut to) = (Vec::new(), Vec::new());
        let mut coords: Vec<f64> = Vec::new();
        let mut offsets = vec![0i32];
        // a vertex at the merged node, with the measure of the end it stands for
        let merged_vertex = |coords: &mut Vec<f64>, group: usize, end: &[f64]| {
            coords.extend_from_slice(&groups[group].place);
            coords.extend_from_slice(&end[place_size..]);
        };
        for row in 0..batch.ids.len() {
            let line = lines.line(row);
            let (first, last) = (&line[..size], &line[line.len() - size..]);
            let (start, end) = (batch.from.value(row), batch.to.value(row));
            match moved.get(&start) {
                None => {
                    from.push(start);
                    coords.extend_from_slice(first);
                }
                Some(found) => {
                    from.push(groups[found.group].id);
                    merged_vertex(&mut coords, found.group, first);
                    if !found.near {
                        coords.extend_from_slice(first);
                    }
                }
            }
            coords.extend_from_slice(&line[size..line.len() - size]);
            match moved.get(&end) {
                None => {
                    to.push(end);
                    coords.extend_from_slice(last);
                }
                Some(found) => {
                    to.push(groups[found.group].id);
                    if !found.near {
                        coords.extend_from_slice(last);
                    }
                    merged_vertex(&mut coords, found.group, last);
                }
            }
            offsets.push((coords.len() / size).min(i32::MAX as usize) as i32);
        }
        if coords.len() / size >= i32::MAX as usize {
            problems.whole(
                Some("edges"),
                "a batch has more than 2^31 vertices once its ends are moved",
            );
            return None;
        }
        edges.push(EdgeBatch {
            ids: batch.ids.clone(),
            from: UInt64Array::from(from),
            to: UInt64Array::from(to),
            lines: geometry::line_array(
                coords,
                offsets,
                edge_layout.dimension,
                edge_layout.metadata.clone(),
            ),
            attributes: batch.attributes.clone(),
        });
    }

    Some(Network {
        directed: network.directed,
        node_layout: Layout {
            attributes: plan.schema.clone(),
            ..layout.clone()
        },
        nodes,
        edge_layout: edge_layout.clone(),
        edges,
    })
}
