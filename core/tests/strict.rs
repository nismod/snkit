//! Tables form a network only when every invariant holds, and nothing changes when they do.

mod common;

use arrow::array::{ArrayRef, Int64Array};
use arrow::datatypes::{DataType, Field};
use common::*;
use snkit_core::{Network, Problems, Table};
use std::sync::Arc;

struct Parts {
    node_ids: Vec<Option<u64>>,
    points: Vec<Option<Vec<u8>>>,
    edge_ids: Vec<Option<u64>>,
    from: Vec<Option<u64>>,
    to: Vec<Option<u64>>,
    lines: Vec<Option<Vec<u8>>>,
    node_crs: Option<&'static str>,
    edge_crs: Option<&'static str>,
    batch: usize,
}

/// Three nodes and three edges: a bent edge, a self-loop of no length, and a
/// parallel edge. Nodes 7 and 9 are at the same place.
fn valid() -> Parts {
    Parts {
        node_ids: vec![Some(7), Some(u64::MAX), Some(9)],
        points: [[0.0, 0.0], [2.0, 1.0], [0.0, 0.0]].map(wkb_point).to_vec(),
        edge_ids: vec![Some(0), Some(5), Some(1)],
        from: vec![Some(7), Some(9), Some(u64::MAX)],
        to: vec![Some(u64::MAX), Some(9), Some(7)],
        lines: vec![
            wkb_line(&[0.0, 0.0, 1.0, 5.0, 2.0, 1.0]),
            wkb_line(&[0.0, 0.0, 0.0, 0.0]),
            wkb_line(&[2.0, 1.0, 0.0, 0.0]),
        ],
        node_crs: Some("EPSG:27700"),
        edge_crs: Some("EPSG:27700"),
        batch: 2,
    }
}

/// The tables of nodes and edges. The columns are not in the order a network gives them.
fn tables(parts: &Parts) -> (Table, Table) {
    let names = (0..parts.node_ids.len()).map(|i| format!("node {i}")).collect();
    let nodes = table(
        vec![
            (
                geometry_field("geometry", parts.node_crs),
                binary(parts.points.clone()),
            ),
            text_column("name", names),
            unsigned_column("id", &parts.node_ids),
        ],
        parts.batch,
    );
    let roads = (0..parts.edge_ids.len()).map(|i| format!("road {i}")).collect();
    let edges = table(
        vec![
            unsigned_column("to_id", &parts.to),
            text_column("road", roads),
            unsigned_column("id", &parts.edge_ids),
            (
                geometry_field("geometry", parts.edge_crs),
                binary(parts.lines.clone()),
            ),
            unsigned_column("from_id", &parts.from),
        ],
        parts.batch,
    );
    (nodes, edges)
}

fn network(parts: &Parts) -> Result<Network, Problems> {
    let (nodes, edges) = tables(parts);
    Network::from_tables(&nodes, &edges)
}

fn problems(change: impl FnOnce(&mut Parts)) -> Vec<String> {
    let mut parts = valid();
    change(&mut parts);
    let checked = network(&parts);
    assert!(checked.is_err(), "the tables should not form a network");
    messages(&checked)
}

#[test]
fn valid_tables_form_a_network_that_keeps_their_values() {
    let parts = valid();
    let network = network(&parts).unwrap();
    assert_eq!((network.num_nodes(), network.num_edges()), (3, 3));
    assert_eq!(
        (network.nodes_geometry(), network.edges_geometry()),
        ("geometry", "geometry")
    );

    // topology comes first, then the attributes, then the geometry
    let (nodes, edges) = (network.nodes(true).unwrap(), network.edges(true).unwrap());
    assert_eq!(names(&nodes), ["id", "name", "geometry"]);
    assert_eq!(names(&edges), ["id", "from_id", "to_id", "road", "geometry"]);
    assert_eq!(edges.batches().len(), 2);

    // every value is what was given
    assert_eq!(unsigned(&nodes, "id"), [7, u64::MAX, 9]);
    assert_eq!(text(&nodes, "name"), ["node 0", "node 1", "node 2"]);
    assert_eq!(unsigned(&edges, "id"), [0, 5, 1]);
    assert_eq!(unsigned(&edges, "from_id"), [7, 9, u64::MAX]);
    assert_eq!(unsigned(&edges, "to_id"), [u64::MAX, 9, 7]);
    assert_eq!(text(&edges, "road"), ["road 0", "road 1", "road 2"]);
    let given = |values: &[Option<Vec<u8>>]| -> Vec<Vec<u8>> { values.iter().flatten().cloned().collect() };
    assert_eq!(shapes(&nodes), given(&parts.points));
    assert_eq!(shapes(&edges), given(&parts.lines));

    // the geometry is held as GeoArrow, with its name and CRS, and is a network again when given back
    let held = network.edges(false).unwrap();
    let field = held.schema().field(4);
    assert_eq!(field.extension_type_name(), Some("geoarrow.linestring"));
    assert!(field.metadata()["ARROW:extension:metadata"].contains("EPSG:27700"));
    assert_strict(&network);
}

#[test]
fn tables_with_no_rows_form_an_empty_network() {
    let mut parts = valid();
    for ids in [
        &mut parts.node_ids,
        &mut parts.edge_ids,
        &mut parts.from,
        &mut parts.to,
    ] {
        ids.clear();
    }
    parts.points.clear();
    parts.lines.clear();
    let network = network(&parts).unwrap();
    assert_eq!((network.num_nodes(), network.num_edges()), (0, 0));
    assert_eq!(
        names(&network.edges(false).unwrap()),
        ["id", "from_id", "to_id", "road", "geometry"]
    );
    assert_strict(&network);
}

#[test]
fn each_broken_invariant_is_named() {
    // the edge at row 1 joins node 9, which is no longer the id of a node
    let found = problems(|parts| parts.node_ids[2] = Some(7));
    assert_eq!(
        found,
        [
            "nodes: 1 row with an id that an earlier row has (2)",
            "edges: 1 row with a from_id that is not the id of a node (1)",
            "edges: 1 row with a to_id that is not the id of a node (1)",
        ]
    );

    let found = problems(|parts| parts.edge_ids[2] = Some(0));
    assert_eq!(found, ["edges: 1 row with an id that an earlier row has (2)"]);

    let found = problems(|parts| parts.to[0] = Some(8));
    assert_eq!(
        found,
        ["edges: 1 row with a to_id that is not the id of a node (0)"]
    );

    let found = problems(|parts| parts.points[1] = wkb_point([2.0, 1.0 + f64::EPSILON]));
    assert_eq!(
        found,
        [
            "edges: 1 row with a line that does not start at the point of its from_id node (2)",
            "edges: 1 row with a line that does not end at the point of its to_id node (0)",
        ]
    );

    let found = problems(|parts| parts.lines[0] = wkb_line(&[0.0, 0.0, f64::INFINITY, 5.0, 2.0, 1.0]));
    assert_eq!(found, ["edges: 1 row with a coordinate that is not finite (0)"]);

    let found = problems(|parts| parts.points[0] = wkb_point([f64::NAN, 0.0]));
    assert_eq!(found, ["nodes: 1 row with a coordinate that is not finite (0)"]);

    let found = problems(|parts| parts.edge_crs = Some("EPSG:4326"));
    assert_eq!(
        found,
        ["nodes and edges have different coordinate reference systems"]
    );
    let found = problems(|parts| parts.node_crs = None);
    assert_eq!(
        found,
        ["nodes and edges have different coordinate reference systems"]
    );
}

#[test]
fn unusable_rows_are_listed_with_their_row_numbers() {
    let mut parts = valid();
    parts.node_ids[1] = None;
    parts.points[2] = None;
    parts.from[1] = None;
    parts.lines[1] = wkb_point([0.0, 0.0]);
    parts.lines[2] = wkb_line(&[2.0, 1.0]);
    let checked = network(&parts);
    assert_eq!(
        messages(&checked),
        [
            "nodes: 1 row with a null id (1)",
            "nodes: 1 row with a null geometry (2)",
            "edges: 1 row with a null from_id (1)",
            "edges: 1 row with a point where a line is needed (1)",
            "edges: 1 row with a line of one vertex (2)",
            "edges: 1 row with a from_id that is not the id of a node (2)",
            "edges: 1 row with a to_id that is not the id of a node (0)",
        ]
    );
    assert_eq!(
        checked.as_ref().unwrap_err().to_string().lines().next(),
        Some("the network is not strict:")
    );
    // the table has the problems of each table together, in the order of their rows
    let rows: Vec<(Option<String>, Option<u64>)> = problem_rows(&checked)
        .into_iter()
        .map(|(table, row, _)| (table, row))
        .collect();
    let (nodes, edges) = (Some("nodes".to_string()), Some("edges".to_string()));
    assert_eq!(
        rows,
        [
            (nodes.clone(), Some(1)),
            (nodes, Some(2)),
            (edges.clone(), Some(0)),
            (edges.clone(), Some(1)),
            (edges.clone(), Some(1)),
            (edges.clone(), Some(2)),
            (edges, Some(2)),
        ]
    );
}

#[test]
fn missing_or_mistyped_columns_are_reported_for_the_table() {
    let parts = valid();
    let (nodes, _) = tables(&parts);
    let signed = Arc::new(Int64Array::from(vec![0, 1, 2])) as ArrayRef;
    let edges = table(
        vec![
            (Field::new("id", DataType::Int64, false), signed),
            unsigned_column("from_id", &parts.from),
            // a binary column that is not marked as geometry
            (
                Field::new("shape", DataType::Binary, true),
                binary(parts.lines.clone()),
            ),
        ],
        8,
    );
    let checked = Network::from_tables(&nodes, &edges);
    assert_eq!(
        messages(&checked),
        [
            "edges: 'id' must be unsigned 64-bit integers, found Int64",
            "edges: no 'to_id' column",
            "edges: no geometry column",
        ]
    );
    assert_eq!(
        problem_rows(&checked)[0],
        (
            Some("edges".to_string()),
            None,
            "'id' must be unsigned 64-bit integers, found Int64".to_string()
        )
    );

    assert_eq!(
        messages(&Network::from_tables(&Table::empty(), &Table::empty())),
        [
            "nodes: no 'id' column",
            "nodes: no geometry column",
            "edges: no 'id' column",
            "edges: no 'from_id' column",
            "edges: no 'to_id' column",
            "edges: no geometry column",
        ]
    );

    // lines given as the nodes, and points as the edges
    let (nodes, edges) = tables(&parts);
    assert!(Network::from_tables(&edges, &nodes).is_err());
}

/// The valid network with a Z on every vertex. Nodes 7 and 9 are one above the other.
fn valid_with_z() -> Parts {
    let mut parts = valid();
    parts.points = [[0.0, 0.0, 1.0], [2.0, 1.0, 3.0], [0.0, 0.0, 9.0]]
        .map(|xyz| Some(wkb(1, 3, false, &xyz)))
        .to_vec();
    parts.lines = vec![
        Some(wkb(2, 3, false, &[0.0, 0.0, 1.0, 1.0, 5.0, 2.0, 2.0, 1.0, 3.0])),
        Some(wkb(2, 3, false, &[0.0, 0.0, 9.0, 0.0, 0.0, 9.0])),
        Some(wkb(2, 3, false, &[2.0, 1.0, 3.0, 0.0, 0.0, 1.0])),
    ];
    parts
}

#[test]
fn z_is_part_of_where_a_node_is() {
    let parts = valid_with_z();
    let network = network(&parts).unwrap();
    let given: Vec<Vec<u8>> = parts.lines.iter().flatten().cloned().collect();
    assert_eq!(shapes(&network.edges(true).unwrap()), given);
    assert_strict(&network);

    // a line that ends below its node does not end at it
    let found =
        problems_with_z(|parts| parts.lines[2] = Some(wkb(2, 3, false, &[2.0, 1.0, 3.0, 0.0, 0.0, 0.5])));
    assert_eq!(
        found,
        ["edges: 1 row with a line that does not end at the point of its to_id node (2)"]
    );

    // nodes and edges both have Z, or neither
    let found = problems_with_z(|parts| parts.points = valid().points);
    assert_eq!(
        found,
        ["nodes have XY coordinates and edges have XYZ: both need Z, or neither"]
    );
    let found = problems_with_z(|parts| parts.points[1] = wkb_point([2.0, 1.0]));
    assert_eq!(
        found[0],
        "nodes: 1 row with XY coordinates where the first row has XYZ (1)"
    );

    // measures on the edges are kept, and are not part of where a line meets its nodes
    let mut parts = valid_with_z();
    parts.lines = vec![
        Some(wkb(
            2,
            4,
            false,
            &[0.0, 0.0, 1.0, 0.0, 1.0, 5.0, 2.0, 7.5, 2.0, 1.0, 3.0, 9.0],
        )),
        Some(wkb(2, 4, false, &[0.0, 0.0, 9.0, 4.0, 0.0, 0.0, 9.0, 4.0])),
        Some(wkb(2, 4, false, &[2.0, 1.0, 3.0, 0.0, 0.0, 0.0, 1.0, 2.0])),
    ];
    let network = self::network(&parts).unwrap();
    let given: Vec<Vec<u8>> = parts.lines.iter().flatten().cloned().collect();
    assert_eq!(shapes(&network.edges(true).unwrap()), given);
    assert_strict(&network);
}

fn problems_with_z(change: impl FnOnce(&mut Parts)) -> Vec<String> {
    let mut parts = valid_with_z();
    change(&mut parts);
    messages(&network(&parts))
}

#[test]
fn ids_of_any_type_are_numbered_by_row_and_kept() {
    let nodes = table(
        vec![
            text_column("id", vec!["b".to_string(), "a".to_string()]),
            (
                geometry_field("geometry", None),
                binary(vec![wkb_point([1., 0.]), wkb_point([0., 0.])]),
            ),
        ],
        1,
    );
    let edges = table(
        vec![
            text_column("from_id", vec!["a".to_string()]),
            text_column("to_id", vec!["b".to_string()]),
            (
                geometry_field("geometry", None),
                binary(vec![wkb_line(&[0., 0., 1., 0.])]),
            ),
        ],
        1,
    );
    let network = Network::from_topology(&nodes, &edges).unwrap();
    assert_strict(&network);
    let (found_nodes, found_edges) = (network.nodes(false).unwrap(), network.edges(false).unwrap());
    assert_eq!(names(&found_nodes), ["id", "source_id", "geometry"]);
    assert_eq!(
        names(&found_edges),
        [
            "id",
            "from_id",
            "to_id",
            "source_from_id",
            "source_to_id",
            "geometry"
        ]
    );
    assert_eq!(text(&found_nodes, "source_id"), ["b", "a"]);
    assert_eq!(
        (unsigned(&found_edges, "from_id"), unsigned(&found_edges, "to_id")),
        (vec![1], vec![0])
    );

    // an end that is no node, and a node id that is repeated
    let twice = table(
        vec![
            text_column("id", vec!["a".to_string(), "a".to_string()]),
            (
                geometry_field("geometry", None),
                binary(vec![wkb_point([1., 0.]), wkb_point([0., 0.])]),
            ),
        ],
        2,
    );
    assert_eq!(
        messages(&Network::from_topology(&twice, &edges)),
        [
            "nodes: 1 row with an id that an earlier row has (1)",
            "edges: 1 row with a to_id that is not the id of a node (0)"
        ]
    );
}

/// Nodes and edges with M: two roads that cross at a vertex of both, at (1, 0).
fn measured(node_m: f64, vertex_m: f64) -> (Table, Table) {
    let point = |x: f64, y: f64, m: f64| Some(wkb(1, 3, true, &[x, y, m]));
    let nodes = table(
        vec![
            unsigned_column("id", &[Some(0), Some(1), Some(2), Some(3)]),
            (
                geometry_field("geometry", None),
                binary(vec![
                    point(0., 0., node_m),
                    point(2., 0., 7.),
                    point(1., 1., 8.),
                    point(1., -1., 9.),
                ]),
            ),
        ],
        4,
    );
    let line = |numbers: &[f64]| Some(wkb(2, 3, true, numbers));
    let edges = table(
        vec![
            unsigned_column("id", &[Some(0), Some(1)]),
            unsigned_column("from_id", &[Some(0), Some(2)]),
            unsigned_column("to_id", &[Some(1), Some(3)]),
            (
                geometry_field("geometry", None),
                binary(vec![
                    line(&[0., 0., 1., 1., 0., vertex_m, 2., 0., 3.]),
                    line(&[1., 1., 1., 1., 0., 2., 1., -1., 3.]),
                ]),
            ),
        ],
        2,
    );
    (nodes, edges)
}

#[test]
fn a_measure_may_be_missing_but_not_infinite() {
    let (nodes, edges) = measured(f64::NAN, f64::NAN);
    let network = Network::from_tables(&nodes, &edges).unwrap();
    assert_strict(&network);
    // the missing measures are given back as they came
    let lines: Vec<Vec<f64>> = shapes(&network.edges(true).unwrap())
        .iter()
        .map(|wkb| numbers(wkb))
        .collect();
    assert!(lines[0][5].is_nan() && lines[0][2] == 1.);
    assert!(places(&network)[&0][2].is_nan());

    let (nodes, edges) = measured(f64::INFINITY, 2.);
    assert_eq!(
        messages(&Network::from_tables(&nodes, &edges)),
        ["nodes: 1 row with a coordinate that is not finite (0)"]
    );
    let (nodes, edges) = measured(5., f64::NEG_INFINITY);
    assert_eq!(
        messages(&Network::from_tables(&nodes, &edges)),
        ["edges: 1 row with a coordinate that is not finite (0)"]
    );
}

#[test]
fn a_new_node_has_no_measure_where_the_nodes_have_one() {
    let (nodes, edges) = measured(5., 2.);
    let network = Network::from_tables(&nodes, &edges).unwrap();
    let split = network
        .split_edges_at_vertices(&network.shared_vertices())
        .unwrap();
    assert_strict(&split);
    assert_eq!((split.num_nodes(), split.num_edges()), (5, 4));
    let new = &places(&split)[&4];
    assert_eq!(new[..2], [1., 0.]);
    assert!(new[2].is_nan());
    // the nodes there were keep their measures
    assert_eq!(places(&split)[&0], [0., 0., 5.]);
}
