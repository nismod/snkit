//! The topology of a network as numbers: each node and edge by its position
//! through the batches, and the two nodes of each edge.

use std::collections::HashMap;

use crate::network::Network;

pub(crate) struct Graph {
    /// The id of each node, by its position.
    pub node_ids: Vec<u64>,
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
        for batch in &network.edges {
            from.extend(batch.from.values().iter().map(|id| node_of[id]));
            to.extend(batch.to.values().iter().map(|id| node_of[id]));
        }
        Self { node_ids, from, to }
    }
}
