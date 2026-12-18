//! Edges are split at shared vertices, only where asked, and nothing else changes.

mod common;

use arrow::array::{Array, ArrayRef, Float64Array, Int64Array, StringArray, UInt32Array, UInt64Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use common::*;
use snkit_core::{Network, Table};
use std::sync::Arc;

/// A network from lines of `size` numbers a vertex, named a, b, c and so on, in batches of two.
fn network(size: usize, shapes: &[&[f64]]) -> Network {
    let names = (0..shapes.len())
        .map(|i| ((b'a' + i as u8) as char).to_string())
        .collect();
    let lines = shapes
        .iter()
        .map(|shape| Some(wkb(2, size, false, shape)))
        .collect();
    let given = table(
        vec![
            text_column("name", names),
            (geometry_field("geometry", None), binary(lines)),
        ],
        2,
    );
    Network::from_lines(&given).unwrap()
}

/// The lines of the edges, as the numbers of their vertices.
fn lines_of(network: &Network) -> Vec<Vec<f64>> {
    shapes(&network.edges(true).unwrap())
        .iter()
        .map(|wkb| numbers(wkb))
        .collect()
}

fn edge_ids(network: &Network, name: &str) -> Vec<u64> {
    unsigned(&network.edges(false).unwrap(), name)
}

/// The rows of a table of shared vertices: edge, vertex and node.
fn found(table: &Table) -> Vec<(u64, u32, Option<u64>)> {
    let batch = &table.batches()[0];
    let edge = batch.column(0).as_any().downcast_ref::<UInt64Array>().unwrap();
    let vertex = batch.column(1).as_any().downcast_ref::<UInt32Array>().unwrap();
    let node = batch.column(2).as_any().downcast_ref::<UInt64Array>().unwrap();
    (0..batch.num_rows())
        .map(|i| {
            (
                edge.value(i),
                vertex.value(i),
                node.is_valid(i).then(|| node.value(i)),
            )
        })
        .collect()
}

/// A table of splits to apply.
fn splits(rows: &[(u64, u32, Option<u64>)]) -> Table {
    let schema = Arc::new(Schema::new(vec![
        Field::new("edge", DataType::UInt64, false),
        Field::new("vertex", DataType::UInt32, false),
        Field::new("node", DataType::UInt64, true),
    ]));
    let columns: Vec<ArrayRef> = vec![
        Arc::new(UInt64Array::from_iter_values(rows.iter().map(|row| row.0))),
        Arc::new(UInt32Array::from_iter_values(rows.iter().map(|row| row.1))),
        Arc::new(UInt64Array::from_iter(rows.iter().map(|row| row.2))),
    ];
    Table::from_batch(RecordBatch::try_new(schema, columns).unwrap())
}

const CROSS: [&[f64]; 2] = [&[0.0, 0.0, 1.0, 1.0, 2.0, 2.0], &[0.0, 2.0, 1.0, 1.0, 2.0, 0.0]];

#[test]
fn a_side_road_splits_the_road_it_meets() {
    // b starts at the middle vertex of a; c is apart
    let network = network(
        2,
        &[
            &[0.0, 0.0, 1.0, 0.0, 2.0, 0.0],
            &[1.0, 0.0, 1.0, 1.0],
            &[5.0, 5.0, 6.0, 6.0],
        ],
    );
    let start_of_b = edge_ids(&network, "from_id")[1];
    let shared = network.shared_vertices();
    assert_eq!(found(&shared), [(0, 1, Some(start_of_b))]);

    let split = network.split_edges_at_vertices(&shared).unwrap();
    assert_strict(&split);
    // a is replaced by two pieces where it was; b and c keep their rows and ids
    assert_eq!(text(&split.edges(false).unwrap(), "name"), ["a", "a", "b", "c"]);
    assert_eq!(edge_ids(&split, "id"), [3, 4, 1, 2]);
    assert_eq!(
        lines_of(&split)[..2],
        [vec![0.0, 0.0, 1.0, 0.0], vec![1.0, 0.0, 2.0, 0.0]]
    );
    let (from, to) = (edge_ids(&split, "from_id"), edge_ids(&split, "to_id"));
    assert_eq!((to[0], from[1]), (start_of_b, start_of_b));
    assert_eq!(
        (from[0], to[1]),
        (edge_ids(&network, "from_id")[0], edge_ids(&network, "to_id")[0])
    );
    // no node was needed, and nothing is left to split
    assert_eq!(
        unsigned(&split.nodes(false).unwrap(), "id"),
        unsigned(&network.nodes(false).unwrap(), "id")
    );
    assert_eq!(split.shared_vertices().num_rows(), 0);
}

#[test]
fn roads_that_cross_at_a_vertex_share_a_new_node() {
    let network = network(2, &CROSS);
    let shared = network.shared_vertices();
    assert_eq!(found(&shared), [(0, 1, None), (1, 1, None)]);

    let split = network.split_edges_at_vertices(&shared).unwrap();
    assert_strict(&split);
    assert_eq!(text(&split.edges(false).unwrap(), "name"), ["a", "a", "b", "b"]);
    // the pieces have ids that the network did not have, in the order of their edges
    assert_eq!(edge_ids(&split, "id"), [2, 3, 4, 5]);
    let new_node = 4;
    assert_eq!(
        unsigned(&split.nodes(false).unwrap(), "id"),
        [0, 1, 2, 3, new_node]
    );
    let (from, to) = (edge_ids(&split, "from_id"), edge_ids(&split, "to_id"));
    assert_eq!(
        (to[0], from[1], to[2], from[3]),
        (new_node, new_node, new_node, new_node)
    );

    // with one row left out, only that edge is split, and the other passes through
    let split = network.split_edges_at_vertices(&splits(&[(1, 1, None)])).unwrap();
    assert_strict(&split);
    assert_eq!(text(&split.edges(false).unwrap(), "name"), ["a", "b", "b"]);
    assert_eq!(edge_ids(&split, "id"), [0, 2, 3]);
    assert_eq!(found(&split.shared_vertices()), [(0, 1, Some(4))]);
}

#[test]
fn no_splits_leave_the_network_as_it_is() {
    let network = network(2, &CROSS);
    let same = network.split_edges_at_vertices(&splits(&[])).unwrap();
    assert_eq!(
        same.edges(false).unwrap().batches(),
        network.edges(false).unwrap().batches()
    );
    assert_eq!(
        same.nodes(false).unwrap().batches(),
        network.nodes(false).unwrap().batches()
    );
}

#[test]
fn a_new_node_has_no_attributes() {
    // nodes that have an attribute, from tables
    let made = network(2, &CROSS);
    let nodes = made.nodes(true).unwrap();
    let kinds: Vec<String> = (0..nodes.num_rows()).map(|i| format!("end {i}")).collect();
    let mut columns: Vec<(Field, ArrayRef)> = Vec::new();
    for (field, column) in nodes.schema().fields().iter().zip(nodes.batches()[0].columns()) {
        columns.push((field.as_ref().clone(), column.clone()));
    }
    columns.insert(
        1,
        (
            Field::new("kind", DataType::Utf8, false),
            Arc::new(StringArray::from(kinds)),
        ),
    );
    let network = Network::from_tables(&table(columns, 8), &made.edges(true).unwrap()).unwrap();

    let split = network
        .split_edges_at_vertices(&network.shared_vertices())
        .unwrap();
    assert_strict(&split);
    let nodes = split.nodes(false).unwrap();
    assert_eq!(text(&nodes, "kind"), ["end 0", "end 1", "end 2", "end 3", "-"]);
    assert!(nodes.schema().field(1).is_nullable());
}

#[test]
fn an_edge_that_meets_itself_is_split_there() {
    // a goes out, round a loop and back through its second vertex; b is a closed ring
    let lollipop: &[f64] = &[0.0, 0.0, 1.0, 0.0, 2.0, 1.0, 2.0, -1.0, 1.0, 0.0, 5.0, 0.0];
    let ring: &[f64] = &[9.0, 9.0, 8.0, 9.0, 8.0, 8.0, 9.0, 9.0];
    let network = network(2, &[lollipop, ring]);
    let shared = network.shared_vertices();
    // the ends of the ring are at one place, and are ends, so the ring is not split
    assert_eq!(found(&shared), [(0, 1, None), (0, 4, None)]);
    let split = network.split_edges_at_vertices(&shared).unwrap();
    assert_strict(&split);
    assert_eq!(text(&split.edges(false).unwrap(), "name"), ["a", "a", "a", "b"]);
    // both splits are at one place, so the loop starts and ends at one new node
    let (from, to) = (edge_ids(&split, "from_id"), edge_ids(&split, "to_id"));
    assert_eq!((to[0], from[1], to[1], from[2]), (3, 3, 3, 3));
    assert_eq!(split.shared_vertices().num_rows(), 0);
}

#[test]
fn vertices_that_follow_one_another_at_one_place_count_once() {
    // a has its middle vertex twice; a line that only repeats its own vertex is not shared
    let doubled: &[f64] = &[0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 2.0, 0.0];
    assert_eq!(network(2, &[doubled]).shared_vertices().num_rows(), 0);

    let network = network(
        2,
        &[doubled, &[1.0, 0.0, 1.0, 1.0], &[3.0, 3.0, 3.0, 3.0, 4.0, 4.0]],
    );
    let shared = network.shared_vertices();
    assert_eq!(found(&shared), [(0, 1, Some(edge_ids(&network, "from_id")[1]))]);
    let split = network.split_edges_at_vertices(&shared).unwrap();
    assert_strict(&split);
    // every vertex is kept: the repeated one goes to the second piece
    assert_eq!(
        lines_of(&split)[..2],
        [vec![0.0, 0.0, 1.0, 0.0], vec![1.0, 0.0, 1.0, 0.0, 2.0, 0.0]]
    );
}

#[test]
fn z_keeps_vertices_apart_and_m_does_not() {
    // b passes over the middle vertex of a, five higher
    let over = network(
        3,
        &[
            &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0],
            &[1.0, -1.0, 5.0, 1.0, 0.0, 5.0, 1.0, 1.0, 5.0],
        ],
    );
    assert_eq!(over.shared_vertices().num_rows(), 0);

    // the same at one height, with measures that differ where they meet
    let a: &[f64] = &[0.0, 0.0, 5.0, 0.0, 1.0, 0.0, 5.0, 10.0, 2.0, 0.0, 5.0, 20.0];
    let b: &[f64] = &[1.0, -1.0, 5.0, 7.0, 1.0, 0.0, 5.0, 8.0, 1.0, 1.0, 5.0, 9.0];
    let network = network(4, &[a, b]);
    let shared = network.shared_vertices();
    assert_eq!(found(&shared), [(0, 1, None), (1, 1, None)]);
    let z = shared.batches()[0]
        .column(5)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    assert_eq!(z.values(), &[5.0, 5.0]);
    let split = network.split_edges_at_vertices(&shared).unwrap();
    assert_strict(&split);
    // each piece keeps the measures of its edge
    assert_eq!(
        lines_of(&split),
        [
            vec![0.0, 0.0, 5.0, 0.0, 1.0, 0.0, 5.0, 10.0],
            vec![1.0, 0.0, 5.0, 10.0, 2.0, 0.0, 5.0, 20.0],
            vec![1.0, -1.0, 5.0, 7.0, 1.0, 0.0, 5.0, 8.0],
            vec![1.0, 0.0, 5.0, 8.0, 1.0, 1.0, 5.0, 9.0],
        ]
    );
    assert_eq!(split.num_nodes(), 5);
}

#[test]
fn every_split_that_cannot_be_applied_is_listed() {
    let network = network(2, &CROSS);
    let refused =
        |rows: &[(u64, u32, Option<u64>)]| messages(&network.split_edges_at_vertices(&splits(rows)));
    assert_eq!(
        refused(&[(7, 1, None)]),
        ["splits: 1 row with an edge that is not the id of an edge (0)"]
    );
    assert_eq!(
        refused(&[(0, 2, None), (1, 0, None)]),
        ["splits: 2 rows with a vertex that is not between the ends of its line (0, 1)"]
    );
    assert_eq!(
        refused(&[(0, 1, None), (0, 1, None)]),
        ["splits: 1 row with a vertex that an earlier row lists for the same edge (1)"]
    );
    assert_eq!(
        refused(&[(0, 1, Some(99))]),
        ["splits: 1 row with a node that is not the id of a node (0)"]
    );
    assert_eq!(
        refused(&[(0, 1, Some(0))]),
        ["splits: 1 row with a node that is not at the vertex (0)"]
    );

    // every bad row is found at once, and the table lists them in the order of the rows
    let tried = network.split_edges_at_vertices(&splits(&[
        (0, 1, None),
        (7, 1, None),
        (1, 2, None),
        (1, 1, Some(99)),
    ]));
    let rows: Vec<Option<u64>> = problem_rows(&tried).into_iter().map(|(_, row, _)| row).collect();
    assert_eq!(rows, [Some(1), Some(2), Some(3)]);
    assert_eq!(
        tried.unwrap_err().to_string().lines().next(),
        Some("the splits cannot be applied:")
    );
}

#[test]
fn the_columns_of_the_splits_are_checked() {
    let network = network(2, &CROSS);
    let schema = Arc::new(Schema::new(vec![
        Field::new("edge", DataType::Int64, false),
        Field::new("vertex", DataType::Float64, false),
    ]));
    let columns: Vec<ArrayRef> = vec![
        Arc::new(Int64Array::from(vec![0])),
        Arc::new(Float64Array::from(vec![1.0])),
    ];
    let wrong = Table::from_batch(RecordBatch::try_new(schema, columns).unwrap());
    assert_eq!(
        messages(&network.split_edges_at_vertices(&wrong)),
        ["splits: 'vertex' must be whole numbers, found Float64"]
    );
    assert_eq!(
        messages(&network.split_edges_at_vertices(&Table::empty())),
        ["splits: no 'edge' column", "splits: no 'vertex' column"]
    );
}

#[test]
fn signed_whole_numbers_are_taken_and_a_named_node_joins_the_pieces() {
    let network = network(2, &[&[0.0, 0.0, 1.0, 1.0, 2.0, 2.0], &[1.0, 1.0, 3.0, 0.0]]);
    let start_of_b = edge_ids(&network, "from_id")[1] as i64;
    let schema = Arc::new(Schema::new(vec![
        Field::new("edge", DataType::Int64, true),
        Field::new("vertex", DataType::Int64, true),
        Field::new("node", DataType::Int64, true),
        Field::new("why", DataType::Utf8, true),
    ]));
    let rows = |edge: Option<i64>, node: Option<i64>| -> Table {
        let columns: Vec<ArrayRef> = vec![
            Arc::new(Int64Array::from(vec![edge])),
            Arc::new(Int64Array::from(vec![1])),
            Arc::new(Int64Array::from(vec![node])),
            Arc::new(StringArray::from(vec!["junction"])),
        ];
        Table::from_batch(RecordBatch::try_new(schema.clone(), columns).unwrap())
    };
    let split = network
        .split_edges_at_vertices(&rows(Some(0), Some(start_of_b)))
        .unwrap();
    assert_strict(&split);
    assert_eq!(edge_ids(&split, "to_id")[0], start_of_b as u64);

    assert_eq!(
        messages(&network.split_edges_at_vertices(&rows(Some(-1), None))),
        [
            "splits: 1 row with a negative edge (0)",
            "splits: 1 row with a null edge or vertex (0)"
        ]
    );
    assert_eq!(
        messages(&network.split_edges_at_vertices(&rows(None, None))),
        ["splits: 1 row with a null edge or vertex (0)"]
    );
}
