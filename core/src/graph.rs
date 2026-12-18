//! The topology of a network as numbers: each node and edge by its position
//! through the batches, and the two nodes of each edge.

use std::collections::HashMap;

use crate::network::Network;

/// Where a row is: its batch, and its row within the batch.
pub(crate) type At = (usize, usize);

pub(crate) struct Graph {
    /// The id of each node, by its position.
    pub node_ids: Vec<u64>,
    /// The position of each node, by its id.
    pub node_of: HashMap<u64, usize>,
    /// The id of each edge, by its position.
    pub edge_ids: Vec<u64>,
    /// The position of the node each edge starts at.
    pub from: Vec<usize>,
    /// The position of the node each edge ends at.
    pub to: Vec<usize>,
}

impl Graph {
    pub fn new(network: &Network) -> Self {
        let node_ids: Vec<u64> = network
            .nodes
            .iter()
            .flat_map(|batch| batch.ids.values().iter().copied())
            .collect();
        let node_of: HashMap<u64, usize> = node_ids.iter().enumerate().map(|(at, id)| (*id, at)).collect();
        let count = network.num_edges();
        let (mut from, mut to) = (Vec::with_capacity(count), Vec::with_capacity(count));
        let mut edge_ids = Vec::with_capacity(count);
        for batch in &network.edges {
            edge_ids.extend_from_slice(batch.ids.values());
            from.extend(batch.from.values().iter().map(|id| node_of[id]));
            to.extend(batch.to.values().iter().map(|id| node_of[id]));
        }
        Self {
            node_ids,
            node_of,
            edge_ids,
            from,
            to,
        }
    }

    /// The position of each edge, by its id.
    pub fn edge_of(&self) -> HashMap<u64, usize> {
        self.edge_ids
            .iter()
            .enumerate()
            .map(|(at, id)| (*id, at))
            .collect()
    }

    /// The node at the other end of `edge` from `node`.
    pub fn other(&self, edge: usize, node: usize) -> usize {
        if self.from[edge] == node {
            self.to[edge]
        } else {
            self.from[edge]
        }
    }
}

/// Where each batch starts among the rows of all the batches.
pub(crate) struct Starts(Vec<usize>);

impl Starts {
    pub fn new(lengths: impl Iterator<Item = usize>) -> Self {
        let mut starts = vec![0];
        for length in lengths {
            starts.push(starts[starts.len() - 1] + length);
        }
        Self(starts)
    }

    /// The position of the first row of `batch`.
    pub fn of(&self, batch: usize) -> usize {
        self.0[batch]
    }

    /// The batch and row of the row at `position`.
    pub fn at(&self, position: usize) -> At {
        let batch = self.0.partition_point(|start| *start <= position) - 1;
        (batch, position - self.0[batch])
    }
}
