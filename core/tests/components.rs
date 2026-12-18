//! Connected components are labelled with the lowest id of their nodes.

mod common;

use std::collections::HashMap;

use common::*;
use snkit_core::Network;

/// A network from lines of two numbers a vertex, in batches of two.
fn network(shapes: &[&[f64]]) -> Network {
    Network::from_lines(&lines(shapes.iter().map(|shape| wkb_line(shape)).collect(), 2)).unwrap()
}

#[test]
fn each_component_has_the_lowest_id_of_its_nodes() {
    // two lines that join, a ring, and a line that only crosses the first
    let network = network(&[
        &[0., 0., 1., 0.],
        &[1., 0., 1., 1.],
        &[5., 5., 6., 5., 5., 5.],
        &[0.5, -1., 0.5, 1.],
    ]);
    let labelled = network.label_components("component").unwrap();
    assert_strict(&labelled);

    let nodes = labelled.nodes(false).unwrap();
    let edges = labelled.edges(false).unwrap();
    assert_eq!(names(&nodes), ["id", "component", "shape"]);
    assert_eq!(
        names(&edges),
        ["id", "from_id", "to_id", "name", "component", "shape"]
    );

    let label: HashMap<u64, u64> = unsigned(&nodes, "id")
        .into_iter()
        .zip(unsigned(&nodes, "component"))
        .collect();
    let (from, to) = (unsigned(&edges, "from_id"), unsigned(&edges, "to_id"));
    let of_edges = unsigned(&edges, "component");
    for edge in 0..4 {
        assert_eq!(label[&from[edge]], of_edges[edge]);
        assert_eq!(label[&to[edge]], of_edges[edge]);
    }
    assert_eq!(of_edges[0], of_edges[1]);
    let mut distinct = of_edges.clone();
    distinct.dedup();
    assert_eq!(distinct.len(), 3);
    // a label is the lowest id of the nodes that have it
    for found in label.values() {
        let lowest = label
            .iter()
            .filter(|(_, other)| *other == found)
            .map(|(id, _)| *id)
            .min();
        assert_eq!(lowest, Some(*found));
    }
    // everything else is as it was
    assert_eq!(text(&edges, "name"), text(&network.edges(false).unwrap(), "name"));
    assert_eq!(
        shapes(&labelled.edges(true).unwrap()),
        shapes(&network.edges(true).unwrap())
    );
}

#[test]
fn labelling_again_replaces_the_column() {
    let network = network(&[&[0., 0., 1., 0.], &[3., 0., 4., 0.]]);
    let once = network.label_components("name").unwrap();
    let edges = once.edges(false).unwrap();
    // the column of names is replaced where it was
    assert_eq!(names(&edges), ["id", "from_id", "to_id", "name", "shape"]);
    assert_eq!(unsigned(&edges, "name").len(), 2);
    let twice = once.label_components("name").unwrap();
    assert_eq!(names(&twice.edges(false).unwrap()), names(&edges));
    assert_eq!(names(&twice.nodes(false).unwrap()), ["id", "name", "shape"]);
}

#[test]
fn a_topology_or_geometry_name_is_refused() {
    let network = network(&[&[0., 0., 1., 0.]]);
    for column in ["id", "from_id", "to_id", "shape"] {
        let refused = network.label_components(column);
        assert_eq!(messages(&refused).len(), 1, "{column}");
        assert_eq!(problem_rows(&refused)[0].0, None);
    }
    let empty = Network::from_lines(&lines(Vec::new(), 2)).unwrap();
    assert_eq!(empty.label_components("component").unwrap().num_nodes(), 0);
}
