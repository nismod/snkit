//! Label the connected components of a network.

use std::sync::Arc;

use arrow::array::{ArrayRef, UInt64Array};
use arrow::datatypes::{DataType, Field};

use crate::graph::Graph;
use crate::network::{with_attribute, Network, FROM, ID, TO};
use crate::problems::Problems;

/// The root of the set that `node` is in, halving the path to it.
pub(crate) fn find(parent: &mut [usize], mut node: usize) -> usize {
    while parent[node] != node {
        parent[node] = parent[parent[node]];
        node = parent[node];
    }
    node
}

/// For each node, by its position, the lowest of the names of the nodes it
/// is connected to. `names` has a name for each node, and each pair is the
/// positions of two nodes that are joined.
pub(crate) fn lowest(names: Vec<u64>, pairs: impl Iterator<Item = (usize, usize)>) -> Vec<u64> {
    let count = names.len();
    let mut parent: Vec<usize> = (0..count).collect();
    let mut size = vec![1usize; count];
    let mut lowest = names;
    for (from, to) in pairs {
        let (a, b) = (find(&mut parent, from), find(&mut parent, to));
        if a == b {
            continue;
        }
        let (large, small) = if size[a] >= size[b] { (a, b) } else { (b, a) };
        parent[small] = large;
        size[large] += size[small];
        lowest[large] = lowest[large].min(lowest[small]);
    }
    (0..count).map(|node| lowest[find(&mut parent, node)]).collect()
}

/// For each of `count` nodes, the lowest position of the nodes it is
/// connected to, given the positions of the two nodes of each edge. This
/// needs no network: only which nodes each edge joins.
pub fn component_of_each(count: usize, from: &[u64], to: &[u64]) -> Result<Vec<u64>, String> {
    if from.len() != to.len() {
        return Err("each edge needs two nodes".to_string());
    }
    if from.iter().chain(to).any(|node| *node >= count as u64) {
        return Err(format!("an edge names a node beyond the {count} there are"));
    }
    let pairs = from
        .iter()
        .zip(to)
        .map(|(from, to)| (*from as usize, *to as usize));
    Ok(lowest((0..count as u64).collect(), pairs))
}

/// Add a column that labels the connected component of each node and edge.
///
/// Returns the new network, or `None` if the column cannot be written.
pub(crate) fn label(network: &Network, column: &str, problems: &mut Problems) -> Option<Network> {
    let taken = [ID, FROM, TO].contains(&column)
        || column == network.node_layout.geometry
        || column == network.edge_layout.geometry;
    if taken {
        problems.whole(
            None,
            format!("'{column}' is the name of a topology or geometry column, so it cannot hold the labels"),
        );
        return None;
    }
    let graph = Graph::new(network);
    let pairs = graph.from.iter().copied().zip(graph.to.iter().copied());
    let labels = lowest(graph.node_ids.clone(), pairs);
    let field = Field::new(column, DataType::UInt64, false);

    let mut start = 0;
    let of_nodes = network.nodes.iter().map(|batch| {
        let rows = batch.ids.len();
        start += rows;
        Arc::new(UInt64Array::from(labels[start - rows..start].to_vec())) as ArrayRef
    });
    let (node_layout, node_attributes) = with_attribute(
        &network.node_layout,
        network.nodes.iter().map(|batch| &batch.attributes),
        &field,
        of_nodes,
    );
    let mut start = 0;
    let of_edges = network.edges.iter().map(|batch| {
        let rows = batch.ids.len();
        start += rows;
        let from = &graph.from[start - rows..start];
        Arc::new(UInt64Array::from_iter_values(
            from.iter().map(|node| labels[*node]),
        )) as ArrayRef
    });
    let (edge_layout, edge_attributes) = with_attribute(
        &network.edge_layout,
        network.edges.iter().map(|batch| &batch.attributes),
        &field,
        of_edges,
    );

    let mut result = network.clone();
    result.node_layout = node_layout;
    result.edge_layout = edge_layout;
    for (batch, attributes) in result.nodes.iter_mut().zip(node_attributes) {
        batch.attributes = attributes;
    }
    for (batch, attributes) in result.edges.iter_mut().zip(edge_attributes) {
        batch.attributes = attributes;
    }
    Some(result)
}
