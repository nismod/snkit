//! A network becomes strict only when every invariant holds, and nothing changes when it does.

use std::collections::HashMap;
use std::sync::Arc;

use arrow::array::{Array, ArrayRef, BinaryArray, Int64Array, ListArray, StringArray, UInt64Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use snkit_core::geometry::{self, Dimension, GeoArrowType};
use snkit_core::{Network, Table};

/// The keys of field metadata that hold the name and the metadata of an Arrow extension type.
const EXTENSION_NAME: &str = "ARROW:extension:name";
const EXTENSION_METADATA: &str = "ARROW:extension:metadata";

fn wkb_point(xy: [f64; 2]) -> Vec<u8> {
    let mut bytes = vec![1, 1, 0, 0, 0];
    bytes.extend(xy.iter().flat_map(|number| number.to_le_bytes()));
    bytes
}

fn wkb_line(xy: &[f64]) -> Vec<u8> {
    let mut bytes = vec![1, 2, 0, 0, 0];
    bytes.extend(((xy.len() / 2) as u32).to_le_bytes());
    bytes.extend(xy.iter().flat_map(|number| number.to_le_bytes()));
    bytes
}

fn geometry_field(crs: Option<&str>) -> Field {
    let metadata = match crs {
        Some(crs) => format!(r#"{{"crs": "{crs}"}}"#),
        None => "{}".to_string(),
    };
    Field::new("geometry", DataType::Binary, true).with_metadata(HashMap::from([
        (EXTENSION_NAME.to_string(), "geoarrow.wkb".to_string()),
        (EXTENSION_METADATA.to_string(), metadata),
    ]))
}

/// A table from columns, split into batches of at most `batch` rows.
fn table(columns: Vec<(Field, ArrayRef)>, batch: usize) -> Table {
    let (fields, arrays): (Vec<Field>, Vec<ArrayRef>) = columns.into_iter().unzip();
    let schema = Arc::new(Schema::new(fields));
    let rows = arrays[0].len();
    let mut batches = Vec::new();
    let mut start = 0;
    while start < rows {
        let length = batch.min(rows - start);
        let columns = arrays.iter().map(|array| array.slice(start, length)).collect();
        batches.push(RecordBatch::try_new(schema.clone(), columns).unwrap());
        start += length;
    }
    Table::try_new(schema, batches, None).unwrap()
}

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
        points: [[0.0, 0.0], [2.0, 1.0], [0.0, 0.0]]
            .map(|xy| Some(wkb_point(xy)))
            .to_vec(),
        edge_ids: vec![Some(0), Some(5), Some(1)],
        from: vec![Some(7), Some(9), Some(u64::MAX)],
        to: vec![Some(u64::MAX), Some(9), Some(7)],
        lines: vec![
            Some(wkb_line(&[0.0, 0.0, 1.0, 5.0, 2.0, 1.0])),
            Some(wkb_line(&[0.0, 0.0, 0.0, 0.0])),
            Some(wkb_line(&[2.0, 1.0, 0.0, 0.0])),
        ],
        node_crs: Some("EPSG:27700"),
        edge_crs: Some("EPSG:27700"),
        batch: 2,
    }
}

fn unsigned(name: &str, values: &[Option<u64>]) -> (Field, ArrayRef) {
    (
        Field::new(name, DataType::UInt64, true),
        Arc::new(UInt64Array::from(values.to_vec())),
    )
}

fn network(parts: &Parts) -> Network {
    let names: Vec<String> = (0..parts.node_ids.len()).map(|i| format!("node {i}")).collect();
    let nodes = table(
        vec![
            unsigned("id", &parts.node_ids),
            (
                Field::new("name", DataType::Utf8, true),
                Arc::new(StringArray::from(names)),
            ),
            (
                geometry_field(parts.node_crs),
                Arc::new(BinaryArray::from_iter(parts.points.clone())),
            ),
        ],
        parts.batch,
    );
    let edges = table(
        vec![
            unsigned("id", &parts.edge_ids),
            unsigned("from_id", &parts.from),
            unsigned("to_id", &parts.to),
            (
                geometry_field(parts.edge_crs),
                Arc::new(BinaryArray::from_iter(parts.lines.clone())),
            ),
        ],
        parts.batch,
    );
    Network::new(nodes, edges)
}

fn problems(change: impl FnOnce(&mut Parts)) -> Vec<String> {
    let mut parts = valid();
    change(&mut parts);
    let network = network(&parts);
    let error = network.to_strict().expect_err("the network should not be strict");
    assert_eq!(error.problems, network.problems());
    assert!(!network.is_strict());
    error.problems
}

#[test]
fn a_valid_network_becomes_strict_and_keeps_its_values() {
    let loose = network(&valid());
    assert!(!loose.is_strict());
    assert!(loose.problems().is_empty());
    let strict = loose.to_strict().unwrap();
    assert!(strict.is_strict() && !loose.is_strict());
    assert!(strict.to_strict().unwrap().is_strict());

    // the geometry is now GeoArrow, with the same name, CRS and coordinates
    let nodes = strict.nodes();
    let field = nodes.schema().field(nodes.geometry().unwrap());
    assert!(matches!(
        geometry::geoarrow_type(field),
        Ok(GeoArrowType::Point(_))
    ));
    assert_eq!(geometry::crs(field), Some("EPSG:27700".into()));
    assert_eq!(nodes.geometry_name(), Some("geometry"));
    let edges = strict.edges();
    assert!(matches!(
        geometry::geoarrow_type(edges.schema().field(3)),
        Ok(GeoArrowType::LineString(_))
    ));
    assert_eq!((nodes.num_rows(), edges.num_rows()), (3, 3));
    assert_eq!(edges.batches().len(), 2);
    let second = edges.batches()[1]
        .column(3)
        .as_any()
        .downcast_ref::<ListArray>()
        .unwrap();
    assert_eq!(second.value_length(0), 2);

    // written as WKB, every column is what was given
    for (given, held) in [(loose.nodes(), strict.nodes()), (loose.edges(), strict.edges())] {
        let written = held.with_wkb_geometry().unwrap();
        assert_eq!(written.schema().fields().len(), given.schema().fields().len());
        for (a, b) in given.batches().iter().zip(written.batches()) {
            for (x, y) in a.columns().iter().zip(b.columns()) {
                assert_eq!(x.to_data(), y.to_data());
            }
        }
    }
}

#[test]
fn an_empty_network_with_the_right_columns_is_strict() {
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
    let strict = network(&parts).to_strict().unwrap();
    assert_eq!((strict.nodes().num_rows(), strict.edges().num_rows()), (0, 0));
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

    let found = problems(|parts| parts.points[1] = Some(wkb_point([2.0, 1.0 + f64::EPSILON])));
    assert_eq!(
        found,
        [
            "edges: 1 row with a line that does not start at the point of its from_id node (2)",
            "edges: 1 row with a line that does not end at the point of its to_id node (0)",
        ]
    );

    let found = problems(|parts| parts.lines[0] = Some(wkb_line(&[0.0, 0.0, f64::INFINITY, 5.0, 2.0, 1.0])));
    assert_eq!(found, ["edges: 1 row with a coordinate that is not finite (0)"]);

    let found = problems(|parts| parts.points[0] = Some(wkb_point([f64::NAN, 0.0])));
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
fn unusable_rows_are_counted_with_their_row_numbers() {
    let found = problems(|parts| {
        parts.node_ids[1] = None;
        parts.points[2] = None;
        parts.from[1] = None;
        parts.lines[1] = Some(wkb_point([0.0, 0.0]));
        parts.lines[2] = Some(wkb_line(&[2.0, 1.0]));
    });
    assert_eq!(
        found,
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
}

#[test]
fn missing_or_mistyped_columns_are_reported_for_the_table() {
    let parts = valid();
    let strict_nodes = network(&parts).nodes().clone();
    let signed = Arc::new(Int64Array::from(vec![0, 1, 2])) as ArrayRef;
    let lines = Arc::new(BinaryArray::from_iter(parts.lines.clone())) as ArrayRef;
    let edges = table(
        vec![
            (Field::new("id", DataType::Int64, false), signed),
            unsigned("from_id", &parts.from),
            (Field::new("shape", DataType::Binary, true), lines),
        ],
        8,
    );
    let network = Network::new(strict_nodes, edges);
    assert_eq!(
        network.problems(),
        [
            "edges: 'id' must be unsigned 64-bit integers, found Int64",
            "edges: no 'to_id' column",
            "edges: no geometry column",
        ]
    );

    let empty = Network::new(Table::empty(), Table::empty());
    assert_eq!(
        empty.problems(),
        [
            "nodes: no 'id' column",
            "nodes: no geometry column",
            "edges: no 'id' column",
            "edges: no 'from_id' column",
            "edges: no 'to_id' column",
            "edges: no geometry column",
        ]
    );

    // points given as the edges, and lines as the nodes
    let swapped = Network::new(network.edges().clone(), network.nodes().clone());
    assert!(swapped.to_strict().is_err());
}

#[test]
fn a_network_can_replace_one_table() {
    let strict = network(&valid()).to_strict().unwrap();
    let replaced = strict.with_nodes(Table::empty());
    assert!(!replaced.is_strict());
    assert_eq!((replaced.nodes().num_rows(), replaced.edges().num_rows()), (0, 3));
    assert_eq!(
        replaced.problems(),
        ["nodes: no 'id' column", "nodes: no geometry column"]
    );
    assert_eq!(strict.with_edges(Table::empty()).nodes().num_rows(), 3);
}

/// ISO WKB with Z: `code` is 1001 for a point and 1002 for a line.
fn wkb_with_z(code: u32, numbers: &[f64]) -> Option<Vec<u8>> {
    let mut bytes = vec![1];
    bytes.extend(code.to_le_bytes());
    if code % 1000 == 2 {
        bytes.extend(((numbers.len() / 3) as u32).to_le_bytes());
    }
    bytes.extend(numbers.iter().flat_map(|number| number.to_le_bytes()));
    Some(bytes)
}

/// The valid network with a Z on every vertex. Nodes 7 and 9 are one above the other.
fn valid_with_z() -> Parts {
    let mut parts = valid();
    parts.points = vec![
        wkb_with_z(1001, &[0.0, 0.0, 1.0]),
        wkb_with_z(1001, &[2.0, 1.0, 3.0]),
        wkb_with_z(1001, &[0.0, 0.0, 9.0]),
    ];
    parts.lines = vec![
        wkb_with_z(1002, &[0.0, 0.0, 1.0, 1.0, 5.0, 2.0, 2.0, 1.0, 3.0]),
        wkb_with_z(1002, &[0.0, 0.0, 9.0, 0.0, 0.0, 9.0]),
        wkb_with_z(1002, &[2.0, 1.0, 3.0, 0.0, 0.0, 1.0]),
    ];
    parts
}

#[test]
fn z_is_part_of_where_a_node_is() {
    let strict = network(&valid_with_z()).to_strict().unwrap();
    let field = strict.nodes().schema().field(strict.nodes().geometry().unwrap());
    assert_eq!(geometry::strict_dimension(field), Some(Dimension::XYZ));
    let written = strict.edges().with_wkb_geometry().unwrap();
    let given = network(&valid_with_z());
    assert_eq!(
        given.edges().batches()[0].column(3).to_data(),
        written.batches()[0].column(3).to_data()
    );

    // a line that ends below its node does not end at it
    let mut parts = valid_with_z();
    parts.lines[2] = wkb_with_z(1002, &[2.0, 1.0, 3.0, 0.0, 0.0, 0.5]);
    assert_eq!(
        network(&parts).problems(),
        ["edges: 1 row with a line that does not end at the point of its to_id node (2)"]
    );

    // nodes and edges both have Z, or neither
    let mut parts = valid_with_z();
    parts.points = valid().points;
    assert_eq!(
        network(&parts).problems(),
        ["nodes have XY coordinates and edges have XYZ: both need Z, or neither"]
    );
    let mut parts = valid_with_z();
    parts.points[1] = Some(wkb_point([2.0, 1.0]));
    assert_eq!(
        network(&parts).problems(),
        ["nodes: 1 row with XY coordinates where the first row has XYZ (1)"]
    );
}
