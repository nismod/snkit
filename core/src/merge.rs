//! Merge chains of edges through the nodes that join only two edges.
//!
//! [`through_nodes`] finds the chains. [`merge_chains`] merges the chains it
//! is given, and does not search.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use arrow::array::{ArrayRef, BooleanArray, ListArray, UInt64Array};
use arrow::buffer::OffsetBuffer;
use arrow::compute::filter_record_batch;
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;

use crate::columns::{next_id, whole_number_lists};
use crate::geometry::{self, Lines};
use crate::graph::{At, Graph, Starts};
use crate::network::{EdgeBatch, Layout, Network, NodeBatch};
use crate::problems::Problems;
use crate::reduce::{self, Rows, Source};
use crate::table::Table;

const CHAINS: &str = "chains";

/// A column of lists of ids.
pub(crate) fn id_lists(lists: &[Vec<u64>]) -> ArrayRef {
    let mut ends = Vec::with_capacity(lists.len() + 1);
    ends.push(0i32);
    for list in lists {
        ends.push(ends[ends.len() - 1] + list.len() as i32);
    }
    let values = UInt64Array::from_iter_values(lists.iter().flatten().copied());
    let field = Arc::new(Field::new_list_field(DataType::UInt64, false));
    Arc::new(ListArray::new(
        field,
        OffsetBuffer::new(ends.into()),
        Arc::new(values),
        None,
    ))
}

/// Find the chains of edges that can each merge into one edge. See
/// [`Network::through_nodes`].
pub(crate) fn through_nodes(network: &Network) -> Table {
    let graph = Graph::new(network);
    let count = graph.node_ids.len();
    // how many ends of edges meet each node, counted up to three, and the edges of the first two
    let mut degree = vec![0u8; count];
    let mut around = vec![[usize::MAX; 2]; count];
    for (edge, (from, to)) in graph.from.iter().zip(&graph.to).enumerate() {
        for node in [*from, *to] {
            if degree[node] < 2 {
                around[node][degree[node] as usize] = edge;
            }
            degree[node] = (degree[node] + 1).min(3);
        }
    }
    let arrives = |edge: usize, node: usize| graph.to[edge] == node;
    let through = |node: usize| {
        let [a, b] = around[node];
        degree[node] == 2 && a != b && (!network.directed || arrives(a, node) != arrives(b, node))
    };
    // the other edge at a node that is passed through
    let onward = |node: usize, edge: usize| {
        let [a, b] = around[node];
        if a == edge {
            b
        } else {
            a
        }
    };

    // (the lowest edge id, the ids of the nodes, the ids of the edges)
    let mut chains: Vec<(u64, Vec<u64>, Vec<u64>)> = Vec::new();
    let mut done = vec![false; count];
    for start in 0..count {
        if done[start] || !through(start) {
            continue;
        }
        // go back along the chain to its first edge, or all the way round a ring
        let [a, b] = around[start];
        let mut edge = if network.directed && !arrives(a, start) {
            b
        } else {
            a
        };
        let mut node = start;
        let ring = loop {
            let before = graph.other(edge, node);
            if before == start {
                break true;
            }
            if !through(before) {
                break false;
            }
            edge = onward(before, edge);
            node = before;
        };
        // then forwards: `first` is the node the chain starts at, which is not passed through
        let first = if ring {
            // a ring starts at its node with the lowest id, which is left in place
            let mut lowest = start;
            let (mut at, mut along) = (start, edge);
            loop {
                at = graph.other(along, at);
                if at == start {
                    break;
                }
                if graph.node_ids[at] < graph.node_ids[lowest] {
                    lowest = at;
                }
                along = onward(at, along);
            }
            // leave the lowest node by the edge that runs from it, or by either edge if undirected
            let [a, b] = around[lowest];
            edge = if network.directed && arrives(a, lowest) {
                b
            } else {
                a
            };
            node = graph.other(edge, lowest);
            done[lowest] = true;
            lowest
        } else {
            graph.other(edge, node)
        };
        let (mut nodes, mut edges) = (Vec::new(), vec![edge]);
        // whether each edge runs as the chain does
        let mut forward = vec![graph.from[edge] == first];
        loop {
            if node == first || !through(node) {
                break;
            }
            nodes.push(node);
            done[node] = true;
            edge = onward(node, edge);
            edges.push(edge);
            forward.push(graph.from[edge] == node);
            node = graph.other(edge, node);
        }
        // an undirected chain runs as its edge with the lowest id does
        let lowest = (0..edges.len())
            .min_by_key(|at| graph.edge_ids[edges[*at]])
            .expect("a chain has edges");
        let lowest_id = graph.edge_ids[edges[lowest]];
        if !network.directed && !forward[lowest] {
            nodes.reverse();
            edges.reverse();
        }
        chains.push((
            lowest_id,
            nodes.iter().map(|node| graph.node_ids[*node]).collect(),
            edges.iter().map(|edge| graph.edge_ids[*edge]).collect(),
        ));
    }
    chains.sort_unstable_by_key(|chain| chain.0);

    let (nodes, edges): (Vec<Vec<u64>>, Vec<Vec<u64>>) =
        chains.into_iter().map(|(_, nodes, edges)| (nodes, edges)).unzip();
    let columns = vec![id_lists(&nodes), id_lists(&edges)];
    let schema = Schema::new(vec![
        Field::new("nodes", columns[0].data_type().clone(), false),
        Field::new("edges", columns[1].data_type().clone(), false),
    ]);
    let batch = RecordBatch::try_new(Arc::new(schema), columns);
    Table::from_batch(batch.expect("the columns have one length"))
}

/// One chain to merge.
struct Chain {
    /// The positions of the edges, in order along the chain.
    edges: Vec<usize>,
    /// Whether each edge runs against the chain.
    reversed: Vec<bool>,
    /// The positions of the nodes the chain starts and ends at.
    ends: (usize, usize),
    /// The row of the table of chains that lists it.
    row: u64,
}

/// Read the table of chains and check every row against the network.
/// Returns the chains and the positions of the nodes they pass through, or
/// `None` if there is any problem.
fn read_chains(
    network: &Network,
    graph: &Graph,
    chains: &Table,
    problems: &mut Problems,
) -> Option<(Vec<Chain>, HashSet<usize>)> {
    let nodes = whole_number_lists(chains, "nodes", CHAINS, problems);
    let edges = whole_number_lists(chains, "edges", CHAINS, problems);
    let (nodes, edges) = (nodes?, edges?);
    let (node_of, edge_of) = (network.node_lookup(), network.edge_lookup());

    // each row as positions, if it has the shape of a chain and names what exists once
    let mut listed: Vec<(u64, Vec<usize>, Vec<usize>)> = Vec::new();
    let (mut nodes_seen, mut edges_seen) = (HashSet::new(), HashSet::new());
    for (row, (nodes, edges)) in nodes.iter().zip(&edges).enumerate() {
        let row = row as u64;
        let (Some(nodes), Some(edges)) = (nodes, edges) else {
            continue;
        };
        if edges.len() < 2 || nodes.len() + 1 != edges.len() {
            problems.row(
                CHAINS,
                "lists that are not a chain: two or more edges, with one node between each two",
                row,
            );
            continue;
        }
        let found_nodes: Option<Vec<usize>> = nodes.iter().map(|id| node_of.get(*id)).collect();
        let found_edges: Option<Vec<usize>> = edges.iter().map(|id| edge_of.get(*id)).collect();
        if found_nodes.is_none() {
            problems.row(CHAINS, "a node that is not the id of a node", row);
        }
        if found_edges.is_none() {
            problems.row(CHAINS, "an edge that is not the id of an edge", row);
        }
        let (Some(nodes), Some(edges)) = (found_nodes, found_edges) else {
            continue;
        };
        let mut again = false;
        for node in &nodes {
            again |= !nodes_seen.insert(*node);
        }
        if again {
            problems.row(CHAINS, "a node that is listed more than once", row);
        }
        let mut again_edge = false;
        for edge in &edges {
            again_edge |= !edges_seen.insert(*edge);
        }
        if again_edge {
            problems.row(CHAINS, "an edge that is listed more than once", row);
        }
        if !again && !again_edge {
            listed.push((row, nodes, edges));
        }
    }

    // the ends of edges that meet each node listed, up to three
    let mut meeting: HashMap<usize, Vec<usize>> = nodes_seen.iter().map(|node| (*node, Vec::new())).collect();
    for (edge, (from, to)) in graph.from.iter().zip(&graph.to).enumerate() {
        for node in [from, to] {
            if let Some(found) = meeting.get_mut(node) {
                if found.len() < 3 {
                    found.push(edge);
                }
            }
        }
    }

    let mut read = Vec::with_capacity(listed.len());
    for (row, nodes, edges) in listed {
        let joins = |at: usize| {
            let (found, (a, b)) = (&meeting[&nodes[at]], (edges[at], edges[at + 1]));
            found.len() == 2 && (found[..] == [a, b] || found[..] == [b, a])
        };
        if !(0..nodes.len()).all(joins) {
            problems.row(
                CHAINS,
                "a node that does not join the two edges listed around it and no others",
                row,
            );
            continue;
        }
        // each edge runs with the chain if it arrives at the node after it, or leaves the node before it
        let reversed: Vec<bool> = (0..edges.len())
            .map(|at| match at {
                0 => graph.to[edges[0]] != nodes[0],
                at => graph.from[edges[at]] != nodes[at - 1],
            })
            .collect();
        if network.directed && reversed.contains(&true) {
            problems.row(
                CHAINS,
                "edges that do not run one after another in the direction of the chain",
                row,
            );
            continue;
        }
        let last = edges.len() - 1;
        let ends = (
            graph.other(edges[0], nodes[0]),
            graph.other(edges[last], nodes[last - 1]),
        );
        read.push(Chain {
            edges,
            reversed,
            ends,
            row,
        });
    }
    problems.is_empty().then_some((read, nodes_seen))
}

/// Merge each chain of edges listed in `chains` into one edge, recording
/// each problem with a row of `chains` or with `reducers`.
///
/// Returns the new network, or `None` if there is any problem.
pub(crate) fn merge_chains(
    network: &Network,
    chains: &Table,
    reducers: &[(String, String)],
    problems: &mut Problems,
) -> Option<Network> {
    let graph = Graph::new(network);
    let read = read_chains(network, &graph, chains, problems);
    let plan = reduce::plan(&network.edge_layout.attributes, reducers, "edges", problems);
    let ((chains, passed), plan) = (read?, plan?);
    let layout = &network.edge_layout;
    let size = layout.dimension.size();
    let starts = Starts::new(network.edges.iter().map(|batch| batch.ids.len()));

    // each chain takes the row of whichever of its edges comes first
    let mut chain_of: HashMap<usize, usize> = HashMap::new();
    let mut changed = vec![false; network.edges.len()];
    for (at, chain) in chains.iter().enumerate() {
        for edge in &chain.edges {
            chain_of.insert(*edge, at);
            changed[starts.at(*edge).0] = true;
        }
    }
    let home: Vec<usize> = chains
        .iter()
        .map(|chain| *chain.edges.iter().min().expect("a chain has edges"))
        .collect();
    let Some(first_id) = next_id(network.edges.iter().map(|batch| &batch.ids)) else {
        problems.whole(None, "there is no id left for a new edge");
        return None;
    };
    if first_id.checked_add(chains.len() as u64).is_none() {
        problems.whole(None, "there is no id left for a new edge");
        return None;
    }

    let views: Vec<Lines> = network
        .edges
        .iter()
        .map(|batch| Lines::new(&batch.lines))
        .collect();
    let mut edges = Vec::with_capacity(network.edges.len());
    let mut sources = Vec::with_capacity(network.edges.len());
    for (index, batch) in network.edges.iter().enumerate() {
        if !changed[index] {
            edges.push(batch.clone());
            sources.push(Rows::Whole(index));
            continue;
        }
        let (mut ids, mut from, mut to) = (Vec::new(), Vec::new(), Vec::new());
        let mut coords: Vec<f64> = Vec::new();
        let mut offsets = vec![0i32];
        let mut rows = Vec::new();
        for row in 0..batch.ids.len() {
            let position = starts.of(index) + row;
            match chain_of.get(&position) {
                None => {
                    ids.push(batch.ids.value(row));
                    from.push(batch.from.value(row));
                    to.push(batch.to.value(row));
                    coords.extend_from_slice(views[index].line(row));
                    rows.push(Source::Kept((index, row)));
                }
                Some(at) if home[*at] == position => {
                    let chain = &chains[*at];
                    ids.push(first_id + *at as u64);
                    from.push(graph.node_ids[chain.ends.0]);
                    to.push(graph.node_ids[chain.ends.1]);
                    for (along, (edge, reversed)) in chain.edges.iter().zip(&chain.reversed).enumerate() {
                        let (batch, row) = starts.at(*edge);
                        let line = views[batch].line(row);
                        // the vertex at a node passed through is kept once, from the edge before it
                        let skip = (along > 0) as usize;
                        if *reversed {
                            for vertex in line.chunks_exact(size).rev().skip(skip) {
                                coords.extend_from_slice(vertex);
                            }
                        } else {
                            coords.extend_from_slice(&line[size * skip..]);
                        }
                    }
                    rows.push(Source::Merged(*at));
                }
                Some(_) => continue,
            }
            offsets.push((coords.len() / size).min(i32::MAX as usize) as i32);
        }
        if coords.len() / size >= i32::MAX as usize {
            problems.whole(Some("edges"), "a batch has more than 2^31 vertices once merged");
            return None;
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
    let groups: Vec<Vec<At>> = chains
        .iter()
        .map(|chain| chain.edges.iter().map(|edge| starts.at(*edge)).collect())
        .collect();
    let rows: Vec<u64> = chains.iter().map(|chain| chain.row).collect();
    let attributes = reduce::apply(&plan, &given, &groups, &sources, (CHAINS, &rows), problems)?;
    for (batch, attributes) in edges.iter_mut().zip(attributes) {
        batch.attributes = attributes;
    }

    Some(Network {
        index: Default::default(),
        directed: network.directed,
        node_layout: network.node_layout.clone(),
        nodes: without(&network.node_layout, &network.nodes, &passed),
        edge_layout: Layout {
            attributes: plan.schema.clone(),
            ..layout.clone()
        },
        edges,
    })
}

/// The nodes without those at the positions in `removed`.
pub(crate) fn without(layout: &Layout, nodes: &[NodeBatch], removed: &HashSet<usize>) -> Vec<NodeBatch> {
    let mut start = 0;
    let mut kept_nodes = Vec::with_capacity(nodes.len());
    for batch in nodes {
        let rows = batch.ids.len();
        let kept: Vec<bool> = (start..start + rows)
            .map(|node| !removed.contains(&node))
            .collect();
        start += rows;
        if kept.iter().all(|kept| *kept) {
            kept_nodes.push(batch.clone());
            continue;
        }
        let (mut ids, mut coords) = (Vec::new(), Vec::new());
        for row in (0..rows).filter(|row| kept[*row]) {
            ids.push(batch.ids.value(row));
            coords.extend_from_slice(geometry::point(&batch.points, row));
        }
        let attributes = filter_record_batch(&batch.attributes, &BooleanArray::from(kept));
        kept_nodes.push(NodeBatch {
            ids: UInt64Array::from(ids),
            points: geometry::point_array(coords, layout.dimension, layout.metadata.clone()),
            attributes: attributes.expect("one flag for each row"),
        });
    }
    kept_nodes
}
