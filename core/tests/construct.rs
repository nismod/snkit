//! A network constructed from lines keeps every line and joins lines only at equal ends.

mod common;

use arrow::array::{ArrayRef, Int64Array};
use arrow::datatypes::{DataType, Field};
use common::*;
use snkit_core::{Network, Table};
use std::sync::Arc;

/// A junction of three roads at (1, 0), a loop back to it, a road of no
/// length, and a road that touches nothing.
fn roads() -> Vec<Option<Vec<u8>>> {
    vec![
        wkb_line(&[0.0, 0.0, 1.0, 0.0]),
        wkb_line(&[1.0, 0.0, 1.0, 5.0, 2.0, 0.0]),
        wkb_line(&[3.0, 3.0, 1.0, 0.0]),
        wkb_line(&[1.0, 0.0, 4.0, 4.0, 1.0, 0.0]),
        wkb_line(&[7.0, 7.0, 7.0, 7.0]),
        wkb_line(&[8.0, 8.0, 9.0, 9.0]),
    ]
}

/// The places each edge runs between, which do not depend on how the nodes are numbered.
fn ends(network: &Network) -> Vec<(Vec<f64>, Vec<f64>)> {
    let places = places(network);
    let edges = network.edges(false).unwrap();
    let (from, to) = (unsigned(&edges, "from_id"), unsigned(&edges, "to_id"));
    from.iter()
        .zip(&to)
        .map(|(from, to)| (places[from].clone(), places[to].clone()))
        .collect()
}

#[test]
fn lines_join_at_equal_ends() {
    let given = lines(roads(), 4);
    let network = Network::from_lines(&given).unwrap();
    assert_strict(&network);

    // each edge runs between the nodes at the places where its line starts and ends
    let expected: Vec<(Vec<f64>, Vec<f64>)> = roads()
        .iter()
        .flatten()
        .map(|wkb| {
            let numbers = numbers(wkb);
            (numbers[..2].to_vec(), numbers[numbers.len() - 2..].to_vec())
        })
        .collect();
    assert_eq!(ends(&network), expected);
    // there is one node at each of those places and no other
    let mut found: Vec<Vec<f64>> = places(&network).into_values().collect();
    found.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let at = |x: f64, y: f64| vec![x, y];
    assert_eq!(
        found,
        [
            at(0.0, 0.0),
            at(1.0, 0.0),
            at(2.0, 0.0),
            at(3.0, 3.0),
            at(7.0, 7.0),
            at(8.0, 8.0),
            at(9.0, 9.0)
        ]
    );

    // the edges are the lines, in order and in their batches, with their attributes, name and CRS
    let edges = network.edges(true).unwrap();
    assert_eq!(names(&edges), ["id", "from_id", "to_id", "name", "shape"]);
    assert_eq!(unsigned(&edges, "id"), [0, 1, 2, 3, 4, 5]);
    assert_eq!(text(&edges, "name"), text(&given, "name"));
    assert_eq!(shapes(&edges), shapes(&given));
    assert_eq!(
        edges
            .batches()
            .iter()
            .map(|batch| batch.num_rows())
            .collect::<Vec<_>>(),
        [4, 2]
    );
    assert_eq!(
        (network.nodes_geometry(), network.edges_geometry()),
        ("shape", "shape")
    );
    let nodes = network.nodes(false).unwrap();
    assert_eq!(names(&nodes), ["id", "shape"]);
    assert!(nodes.schema().field(1).metadata()["ARROW:extension:metadata"].contains("EPSG:27700"));
}

#[test]
fn the_network_does_not_depend_on_how_the_lines_are_batched() {
    let whole = Network::from_lines(&lines(roads(), 100)).unwrap();
    for batch in 1..4 {
        let split = Network::from_lines(&lines(roads(), batch)).unwrap();
        assert_eq!(ends(&split), ends(&whole));
        assert_eq!(split.num_nodes(), whole.num_nodes());
    }
}

#[test]
fn only_exactly_equal_ends_join() {
    let near = 1.0 + f64::EPSILON;
    let shapes = vec![
        wkb_line(&[0.0, 0.0, 1.0, 1.0]),
        wkb_line(&[near, 1.0, 2.0, 2.0]),
        // a vertex along the way does not join, and nor does a crossing
        wkb_line(&[0.0, 1.0, 1.0, 1.0, 1.0, 0.0]),
        // negative zero is the same place as zero
        wkb_line(&[-0.0, 0.0, 5.0, 5.0]),
    ];
    let network = Network::from_lines(&lines(shapes, 8)).unwrap();
    let edges = network.edges(false).unwrap();
    let (from, to) = (unsigned(&edges, "from_id"), unsigned(&edges, "to_id"));
    assert_eq!(from[0], from[3]);
    let mut all = [&from[..3], &to[..]].concat();
    all.sort_unstable();
    all.dedup();
    assert_eq!(all.len(), 7, "no other ends join");
    assert_eq!(network.num_nodes(), 7);
}

#[test]
fn no_lines_give_an_empty_network() {
    let network = Network::from_lines(&lines(Vec::new(), 8)).unwrap();
    assert_eq!((network.num_nodes(), network.num_edges()), (0, 0));
    assert_eq!(
        names(&network.edges(false).unwrap()),
        ["id", "from_id", "to_id", "name", "shape"]
    );
    assert_strict(&network);
}

#[test]
fn lines_with_a_topology_column_are_refused() {
    let codes: ArrayRef = Arc::new(Int64Array::from(vec![-5, 4, 4, 0, 9, 9]));
    let given = table(
        vec![
            (Field::new("to_id", DataType::Int64, false), codes),
            (geometry_field("geometry", None), binary(roads())),
        ],
        8,
    );
    let refused = Network::from_lines(&given).unwrap_err();
    assert_eq!(
        refused.to_string(),
        "the lines cannot form a network:\n- lines: a column is already named 'to_id'; rename it, or if the \
         data already has topology, make a network from its nodes and edges and check it with to_strict"
    );
}

#[test]
fn rows_that_are_not_lines_are_refused_and_listed() {
    let shapes = vec![
        wkb_line(&[0.0, 0.0, 1.0, 1.0]),
        None,
        wkb_point([0.0, 0.0]),
        wkb_line(&[0.0, 0.0]),
        wkb_line(&[0.0, 0.0, f64::NAN, 1.0]),
        wkb_line(&[]),
        None,
    ];
    let made = Network::from_lines(&lines(shapes, 3));
    // decoding finds the point; the check then finds the rest, row by row
    assert_eq!(
        messages(&made),
        [
            "lines: 1 row with a point where a line is needed (2)",
            "lines: 2 rows with a null geometry (1, 6)",
            "lines: 1 row with a line of one vertex (3)",
            "lines: 1 row with a coordinate that is not finite (4)",
            "lines: 1 row with an empty geometry (5)",
        ]
    );
    let rows: Vec<Option<u64>> = problem_rows(&made).into_iter().map(|(_, row, _)| row).collect();
    assert_eq!(rows, [1, 2, 3, 4, 5, 6].map(Some));

    // more rows with one problem than a message lists
    let mut many: Vec<Option<Vec<u8>>> = (0..20).map(|_| None).collect();
    many.push(wkb_line(&[0.0, 0.0, 1.0, 1.0]));
    let made = Network::from_lines(&lines(many, 6));
    assert_eq!(
        messages(&made),
        ["lines: 20 rows with a null geometry (0, 1, 2, 3, 4, ...)"]
    );
    assert_eq!(problem_rows(&made).len(), 20);

    // a table with no geometry column, or with one that is not marked as geometry
    let plain = table(vec![text_column("name", vec!["a".to_string()])], 8);
    assert_eq!(
        messages(&Network::from_lines(&plain)),
        ["lines: no geometry column"]
    );
    assert_eq!(
        messages(&Network::from_lines(&Table::empty())),
        ["lines: no geometry column"]
    );
    let unmarked = table(
        vec![(Field::new("geometry", DataType::Binary, true), binary(roads()))],
        8,
    );
    assert_eq!(
        messages(&Network::from_lines(&unmarked)),
        ["lines: no geometry column"]
    );
}

#[test]
fn lines_with_z_join_where_z_is_equal_too() {
    let shapes = vec![
        Some(wkb(2, 3, false, &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0])),
        // starts where the first ends
        Some(wkb(2, 3, false, &[1.0, 0.0, 0.0, 2.0, 0.0, 5.0])),
        // starts above that place
        Some(wkb(2, 3, false, &[1.0, 0.0, 7.0, 3.0, 3.0, 7.0])),
    ];
    let network = Network::from_lines(&lines(shapes, 2)).unwrap();
    let edges = network.edges(false).unwrap();
    let (from, to) = (unsigned(&edges, "from_id"), unsigned(&edges, "to_id"));
    assert_eq!(to[0], from[1]);
    assert_ne!(to[0], from[2]);
    assert_eq!(network.num_nodes(), 5);
    assert!(
        places(&network).values().all(|place| place.len() == 3),
        "nodes have Z"
    );
    assert_strict(&network);
}

#[test]
fn m_is_kept_on_edges_and_does_not_keep_lines_apart() {
    // two lines meet at (1, 0, 4), where one has the measure 10 and the other 0
    let first = wkb(2, 4, false, &[0.0, 0.0, 4.0, 0.0, 1.0, 0.0, 4.0, 10.0]);
    let second = wkb(2, 4, false, &[1.0, 0.0, 4.0, 0.0, 1.0, 1.0, 4.0, 3.5]);
    let given = lines(vec![Some(first), Some(second)], 8);
    let network = Network::from_lines(&given).unwrap();
    let edges = network.edges(true).unwrap();
    assert_eq!(unsigned(&edges, "to_id")[0], unsigned(&edges, "from_id")[1]);
    assert_eq!(network.num_nodes(), 3);
    // nodes have Z and no M; edges keep every number
    assert!(places(&network).values().all(|place| place.len() == 3));
    assert_eq!(shapes(&edges), shapes(&given));
    assert_strict(&network);

    // with M alone, lines join on X and Y
    let flat = vec![
        Some(wkb(2, 3, true, &[0.0, 0.0, 0.0, 1.0, 0.0, 10.0])),
        Some(wkb(2, 3, true, &[1.0, 0.0, 0.0, 1.0, 1.0, 3.5])),
    ];
    let given = lines(flat, 8);
    let network = Network::from_lines(&given).unwrap();
    assert_eq!(network.num_nodes(), 3);
    assert!(places(&network).values().all(|place| place.len() == 2));
    assert_eq!(shapes(&network.edges(true).unwrap()), shapes(&given));
}

#[test]
fn lines_of_mixed_dimensions_are_refused() {
    let shapes = vec![
        wkb_line(&[0.0, 0.0, 1.0, 0.0]),
        Some(wkb(2, 3, false, &[1.0, 0.0, 0.0, 2.0, 0.0, 5.0])),
        Some(wkb(2, 3, false, &[1.0, 0.0, f64::NAN, 2.0, 0.0, 5.0])),
    ];
    let made = Network::from_lines(&lines(shapes.clone(), 2));
    assert_eq!(
        messages(&made),
        ["lines: 2 rows with XYZ coordinates where the first row has XY (1, 2)"]
    );
    // a Z that is not a number is refused like any other coordinate
    let made = Network::from_lines(&lines(shapes[1..].to_vec(), 2));
    assert_eq!(
        messages(&made),
        ["lines: 1 row with a coordinate that is not finite (1)"]
    );
}
