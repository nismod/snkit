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

/// For each node, by its position, the lowest id of the nodes it is connected to.
fn labels(graph: &Graph) -> Vec<u64> {
    let count = graph.node_ids.len();
    let mut parent: Vec<usize> = (0..count).collect();
    let mut size = vec![1usize; count];
    let mut lowest = graph.node_ids.clone();
    for (from, to) in graph.from.iter().zip(&graph.to) {
        let (a, b) = (find(&mut parent, *from), find(&mut parent, *to));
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
    let labels = labels(&graph);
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
