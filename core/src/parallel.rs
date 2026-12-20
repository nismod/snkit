//! Merge edges that join the same two nodes along the same path.
//!
//! [`parallel_edges`] finds them. [`merge_parallel`] merges the groups it is
//! given, and does not search or compare lines.

use std::collections::HashSet;
use std::sync::Arc;

use arrow::array::UInt64Array;
use arrow::datatypes::{Field, Schema};
use arrow::record_batch::RecordBatch;

use crate::columns::whole_number_lists;
use crate::crossings::side;
use crate::geometry::{self, Lines};
use crate::graph::{At, Starts};
use crate::index::mix;
use crate::merge::id_lists;
use crate::network::{EdgeBatch, Layout, Network};
use crate::problems::Problems;
use crate::reduce::{self, Rows, Source};
use crate::table::Table;

const GROUPS: &str = "groups";

/// The path of a line, as the places it turns at: its vertices without
/// those that repeat the one before or lie straight between their
/// neighbours. With Z, only vertices that repeat are left out. `backwards`
/// gives the path from the other end.
fn path(line: &[f64], size: usize, place_size: usize, backwards: bool) -> Vec<u64> {
    let mut vertices: Vec<&[f64]> = line
        .chunks_exact(size)
        .map(|vertex| &vertex[..place_size])
        .collect();
    if backwards {
        vertices.reverse();
    }
    let key = |vertex: &[f64]| geometry::place_key(vertex);
    vertices.dedup_by(|b, a| key(a) == key(b));
    let xy = |vertex: &[f64]| [vertex[0], vertex[1]];
    let mut kept: Vec<&[f64]> = Vec::with_capacity(vertices.len());
    for (at, vertex) in vertices.iter().enumerate() {
        let straight = place_size == 2
            && at + 1 < vertices.len()
            && kept.last().is_some_and(|before| {
                let (before, after) = (xy(before), xy(vertices[at + 1]));
                let here = xy(vertex);
                // on the line through its neighbours, and between them
                let ahead = (here[0] - before[0]) * (after[0] - here[0])
                    + (here[1] - before[1]) * (after[1] - here[1]);
                side(before, after, here, true) == 0.0 && ahead > 0.0
            });
        if !straight {
            kept.push(vertex);
        }
    }
    kept.iter()
        .flat_map(|vertex| key(vertex).into_iter().take(place_size))
        .collect()
}

/// The path of an edge in the one form that every edge along it has, and
/// whichever way it is drawn if the network is undirected.
fn common_path(network: &Network, views: &[Lines], at: At, from: u64, to: u64) -> Vec<u64> {
    let lines = &views[at.0];
    let place_size = geometry::place(network.edge_layout.dimension).size();
    let forwards = path(lines.line(at.1), lines.size, place_size, false);
    if network.directed || from < to {
        return forwards;
    }
    let backwards = path(lines.line(at.1), lines.size, place_size, true);
    if from > to {
        return backwards;
    }
    // a loop has no first end: take the lesser of its two forms
    forwards.min(backwards)
}

/// Find the groups of edges that join the same two nodes along the same
/// path. See [`Network::parallel_edges`].
pub(crate) fn parallel_edges(network: &Network) -> Table {
    let views: Vec<Lines> = network
        .edges
        .iter()
        .map(|batch| Lines::new(&batch.lines))
        .collect();
    // every edge by its two nodes, so that edges that join the same two are together
    let mut by_ends: Vec<((u64, u64), u64, At)> = Vec::with_capacity(network.num_edges());
    for (batch, edges) in network.edges.iter().enumerate() {
        for row in 0..edges.ids.len() {
            let (from, to) = (edges.from.value(row), edges.to.value(row));
            let ends = if network.directed {
                (from, to)
            } else {
                (from.min(to), from.max(to))
            };
            by_ends.push((ends, edges.ids.value(row), (batch, row)));
        }
    }
    by_ends.sort_unstable();

    let mut groups: Vec<Vec<u64>> = Vec::new();
    for same_ends in by_ends.chunk_by(|a, b| a.0 == b.0) {
        if same_ends.len() < 2 {
            continue;
        }
        // of those, the edges with one path: by a number for the path first, then the path itself
        let mut paths: Vec<(u64, Vec<u64>, u64)> = same_ends
            .iter()
            .map(|(_, id, at)| {
                let edges = &network.edges[at.0];
                let found = common_path(network, &views, *at, edges.from.value(at.1), edges.to.value(at.1));
                (found.iter().fold(0, |mixed, part| mix(mixed ^ part)), found, *id)
            })
            .collect();
        paths.sort_unstable();
        for same_path in paths.chunk_by(|a, b| a.1 == b.1) {
            if same_path.len() > 1 {
                groups.push(same_path.iter().map(|(_, _, id)| *id).collect());
            }
        }
    }
    groups.sort_unstable();

    let column = id_lists(&groups);
    let schema = Schema::new(vec![Field::new("edges", column.data_type().clone(), false)]);
    let batch = RecordBatch::try_new(Arc::new(schema), vec![column]);
    Table::from_batch(batch.expect("one column"))
}

/// One group of edges to merge into the first.
struct Group {
    /// The positions of the edges, in the order listed.
    edges: Vec<usize>,
    /// The position of the edge with the lowest id, which is kept.
    kept: usize,
    /// The row of the table of groups that lists it.
    row: u64,
}

/// Read the table of groups and check every row against the network.
fn read(network: &Network, groups: &Table, problems: &mut Problems) -> Option<Vec<Group>> {
    let edges = whole_number_lists(groups, "edges", GROUPS, problems)?;
    let edge_of = network.edge_lookup();
    let starts = Starts::new(network.edges.iter().map(|batch| batch.ids.len()));
    let ends = |edge: usize| {
        let (batch, row) = starts.at(edge);
        let edges = &network.edges[batch];
        let (id, from, to) = (edges.ids.value(row), edges.from.value(row), edges.to.value(row));
        (
            id,
            if network.directed {
                (from, to)
            } else {
                (from.min(to), from.max(to))
            },
        )
    };
    let mut seen = HashSet::new();
    let mut read = Vec::new();
    for (row, edges) in edges.iter().enumerate() {
        let row = row as u64;
        let Some(edges) = edges else { continue };
        if edges.is_empty() {
            problems.row(GROUPS, "an empty list of edges", row);
            continue;
        }
        let found: Option<Vec<usize>> = edges.iter().map(|id| edge_of.get(*id)).collect();
        let Some(found) = found else {
            problems.row(GROUPS, "an edge that is not the id of an edge", row);
            continue;
        };
        let mut again = false;
        for edge in &found {
            again |= !seen.insert(*edge);
        }
        if again {
            problems.row(GROUPS, "an edge that is listed more than once", row);
            continue;
        }
        if found.iter().any(|edge| ends(*edge).1 != ends(found[0]).1) {
            let way = if network.directed {
                ", in the same direction"
            } else {
                ""
            };
            problems.row(
                GROUPS,
                &format!("edges that do not join the same two nodes{way}"),
                row,
            );
            continue;
        }
        let kept = *found.iter().min_by_key(|edge| ends(**edge).0).expect("not empty");
        read.push(Group {
            edges: found,
            kept,
            row,
        });
    }
    problems.is_empty().then_some(read)
}

/// Merge each group of edges listed into its edge with the lowest id,
/// recording each problem with a row of `groups` or with `reducers`.
///
/// Returns the new network, or `None` if there is any problem.
pub(crate) fn merge_parallel(
    network: &Network,
    groups: &Table,
    reducers: &[(String, String)],
    problems: &mut Problems,
) -> Option<Network> {
    let read = read(network, groups, problems);
    let plan = reduce::plan(&network.edge_layout.attributes, reducers, "edges", problems);
    let (groups, plan) = (read?, plan?);
    let starts = Starts::new(network.edges.iter().map(|batch| batch.ids.len()));
    let layout = &network.edge_layout;
    let size = layout.dimension.size();

    // what becomes of each edge listed: the group it is kept for, or nothing if it goes
    let mut fate: crate::index::IdMap<usize, Option<usize>> = Default::default();
    let mut changed = vec![false; network.edges.len()];
    for (at, group) in groups.iter().enumerate() {
        for edge in &group.edges {
            fate.insert(*edge, (*edge == group.kept).then_some(at));
            changed[starts.at(*edge).0] = true;
        }
    }

    let mut edges = Vec::with_capacity(network.edges.len());
    let mut sources = Vec::with_capacity(network.edges.len());
    for (index, batch) in network.edges.iter().enumerate() {
        if !changed[index] {
            edges.push(batch.clone());
            sources.push(Rows::Whole(index));
            continue;
        }
        let lines = Lines::new(&batch.lines);
        let (mut ids, mut from, mut to) = (Vec::new(), Vec::new(), Vec::new());
        let mut coords: Vec<f64> = Vec::new();
        let mut offsets = vec![0i32];
        let mut rows = Vec::new();
        for row in 0..batch.ids.len() {
            match fate.get(&(starts.of(index) + row)) {
                None => rows.push(Source::Kept((index, row))),
                Some(Some(group)) => rows.push(Source::Merged(*group)),
                Some(None) => continue,
            }
            ids.push(batch.ids.value(row));
            from.push(batch.from.value(row));
            to.push(batch.to.value(row));
            coords.extend_from_slice(lines.line(row));
            offsets.push((coords.len() / size) as i32);
        }
        edges.push(EdgeBatch {
            ids: UInt64Array::from(ids),
            from: UInt64Array::from(from),
            to: UInt64Array::from(to),
            lines: geometry::line_array(coords, offsets, layout.dimension, layout.metadata.clone()),
            // the attributes are reduced below
            attributes: batch.attributes.clone(),
        });
        sources.push(Rows::Each(rows));
    }

    let given: Vec<&RecordBatch> = network.edges.iter().map(|batch| &batch.attributes).collect();
    let members: Vec<Vec<At>> = groups
        .iter()
        .map(|group| group.edges.iter().map(|edge| starts.at(*edge)).collect())
        .collect();
    let rows: Vec<u64> = groups.iter().map(|group| group.row).collect();
    let attributes = reduce::apply(&plan, &given, &members, &sources, (GROUPS, &rows), problems)?;
    for (batch, attributes) in edges.iter_mut().zip(attributes) {
        batch.attributes = attributes;
    }
    Some(Network {
        index: Default::default(),
        directed: network.directed,
        node_layout: network.node_layout.clone(),
        nodes: network.nodes.clone(),
        edge_layout: Layout {
            attributes: plan.schema.clone(),
            ..layout.clone()
        },
        edges,
    })
}
