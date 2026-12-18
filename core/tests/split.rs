//! Edges are split at shared vertices, only where asked, and nothing else changes.

use std::collections::HashMap;
use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, BinaryArray, Float64Array, Int64Array, StringArray, UInt32Array, UInt64Array,
};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use snkit_core::geometry::{EXTENSION_METADATA, EXTENSION_NAME};
use snkit_core::{Network, Table};

/// ISO WKB for a line of `size` numbers a vertex.
fn wkb_line(size: usize, numbers: &[f64]) -> Vec<u8> {
    let code = match size {
        2 => 2u32,
        3 => 1002,
        _ => 3002,
    };
    let mut bytes = vec![1];
    bytes.extend(code.to_le_bytes());
    bytes.extend(((numbers.len() / size) as u32).to_le_bytes());
    bytes.extend(numbers.iter().flat_map(|number| number.to_le_bytes()));
    bytes
}

/// A network from lines of `size` numbers a vertex, named a, b, c and so on, in batches of two.
fn network(size: usize, shapes: &[&[f64]]) -> Network {
    let names: Vec<String> = (0..shapes.len())
        .map(|i| ((b'a' + i as u8) as char).to_string())
        .collect();
    let geometry = Field::new("geometry", DataType::Binary, true).with_metadata(HashMap::from([
        (EXTENSION_NAME.to_string(), "geoarrow.wkb".to_string()),
        (EXTENSION_METADATA.to_string(), "{}".to_string()),
    ]));
    let schema = Arc::new(Schema::new(vec![
        Field::new("name", DataType::Utf8, false),
        geometry,
    ]));
    let names: ArrayRef = Arc::new(StringArray::from(names));
    let lines: ArrayRef = Arc::new(BinaryArray::from_iter_values(
        shapes.iter().map(|shape| wkb_line(size, shape)),
    ));
    let mut batches = Vec::new();
    for start in (0..shapes.len()).step_by(2) {
        let length = 2.min(shapes.len() - start);
        let columns = vec![names.slice(start, length), lines.slice(start, length)];
        batches.push(RecordBatch::try_new(schema.clone(), columns).unwrap());
    }
    Network::from_lines(&Table::try_new(schema, batches, None).unwrap()).unwrap()
}

fn unsigned(table: &Table, name: &str) -> Vec<Option<u64>> {
    let index = table.schema().index_of(name).unwrap();
    let mut values = Vec::new();
    for batch in table.batches() {
        values.extend(
            batch
                .column(index)
                .as_any()
                .downcast_ref::<UInt64Array>()
                .unwrap()
                .iter(),
        );
    }
    values
}

fn ids(table: &Table, name: &str) -> Vec<u64> {
    unsigned(table, name).into_iter().map(Option::unwrap).collect()
}

fn names(table: &Table) -> Vec<String> {
    let index = table.schema().index_of("name").unwrap();
    let mut values = Vec::new();
    for batch in table.batches() {
        let column = batch
            .column(index)
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        values.extend(column.iter().map(|name| name.unwrap_or("-").to_string()));
    }
    values
}

/// The lines of the edges, as the numbers of their vertices.
fn shapes(network: &Network, size: usize) -> Vec<Vec<f64>> {
    let written = network.edges().with_wkb_geometry().unwrap();
    let index = written.geometry().unwrap();
    let mut values = Vec::new();
    for batch in written.batches() {
        let column = batch
            .column(index)
            .as_any()
            .downcast_ref::<BinaryArray>()
            .unwrap();
        for wkb in column.iter().flatten() {
            let numbers = wkb[9..]
                .chunks_exact(8)
                .map(|bytes| f64::from_le_bytes(bytes.try_into().unwrap()));
            let numbers: Vec<f64> = numbers.collect();
            assert_eq!(numbers.len() % size, 0);
            values.push(numbers);
        }
    }
    values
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
    let batch = RecordBatch::try_new(schema.clone(), columns).unwrap();
    Table::try_new(schema, vec![batch], None).unwrap()
}

fn pairs(table: &Table) -> Vec<(u64, Option<u64>)> {
    ids(table, "id")
        .into_iter()
        .zip(unsigned(table, "parent_id"))
        .collect()
}

fn assert_strict(network: &Network) {
    assert!(network.is_strict());
    // the check of a loose network does not depend on how this one was made
    let loose = Network::new(network.nodes().clone(), network.edges().clone());
    assert_eq!(loose.problems(), Vec::<String>::new());
}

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
    let start_of_b = ids(network.edges(), "from_id")[1];
    let shared = network.shared_vertices().unwrap();
    assert_eq!(found(&shared), [(0, 1, Some(start_of_b))]);

    let (split, lineage) = network.split_edges_at_vertices(&shared).unwrap();
    assert_strict(&split);
    // a is replaced by two pieces where it was; b and c keep their rows and ids
    assert_eq!(names(split.edges()), ["a", "a", "b", "c"]);
    assert_eq!(ids(split.edges(), "id"), [3, 4, 1, 2]);
    assert_eq!(
        shapes(&split, 2)[..2],
        [vec![0.0, 0.0, 1.0, 0.0], vec![1.0, 0.0, 2.0, 0.0]]
    );
    let (from, to) = (ids(split.edges(), "from_id"), ids(split.edges(), "to_id"));
    assert_eq!((to[0], from[1]), (start_of_b, start_of_b));
    assert_eq!(
        (from[0], to[1]),
        (
            ids(network.edges(), "from_id")[0],
            ids(network.edges(), "to_id")[0]
        )
    );
    // no node was needed
    assert_eq!(ids(split.nodes(), "id"), ids(network.nodes(), "id"));
    assert_eq!(pairs(&lineage.edges), [(3, Some(0)), (4, Some(0))]);
    assert_eq!(pairs(&lineage.nodes), []);
    // nothing is left to split
    assert_eq!(split.shared_vertices().unwrap().num_rows(), 0);
}

#[test]
fn roads_that_cross_at_a_vertex_share_a_new_node() {
    let network = network(
        2,
        &[&[0.0, 0.0, 1.0, 1.0, 2.0, 2.0], &[0.0, 2.0, 1.0, 1.0, 2.0, 0.0]],
    );
    let shared = network.shared_vertices().unwrap();
    assert_eq!(found(&shared), [(0, 1, None), (1, 1, None)]);

    let (split, lineage) = network.split_edges_at_vertices(&shared).unwrap();
    assert_strict(&split);
    assert_eq!(names(split.edges()), ["a", "a", "b", "b"]);
    let new_node = 4;
    assert_eq!(ids(split.nodes(), "id"), [0, 1, 2, 3, new_node]);
    assert_eq!(ids(split.edges(), "to_id")[0], new_node);
    assert_eq!(ids(split.edges(), "from_id")[1], new_node);
    assert_eq!(ids(split.edges(), "to_id")[2], new_node);
    assert_eq!(ids(split.edges(), "from_id")[3], new_node);
    assert_eq!(pairs(&lineage.nodes), [(new_node, None)]);
    assert_eq!(
        pairs(&lineage.edges),
        [(2, Some(0)), (3, Some(0)), (4, Some(1)), (5, Some(1))]
    );

    // with one row left out, only that edge is split, and the other passes through
    let (split, lineage) = network.split_edges_at_vertices(&splits(&[(1, 1, None)])).unwrap();
    assert_strict(&split);
    assert_eq!(names(split.edges()), ["a", "b", "b"]);
    assert_eq!(pairs(&lineage.edges), [(2, Some(1)), (3, Some(1))]);
    assert_eq!(found(&split.shared_vertices().unwrap()), [(0, 1, Some(4))]);
}

#[test]
fn no_splits_leave_the_network_as_it_is() {
    let network = network(
        2,
        &[&[0.0, 0.0, 1.0, 1.0, 2.0, 2.0], &[0.0, 2.0, 1.0, 1.0, 2.0, 0.0]],
    );
    let (same, lineage) = network.split_edges_at_vertices(&splits(&[])).unwrap();
    assert_eq!(same.edges().batches(), network.edges().batches());
    assert_eq!(same.nodes().batches(), network.nodes().batches());
    assert_eq!((lineage.nodes.num_rows(), lineage.edges.num_rows()), (0, 0));
}

#[test]
fn an_edge_that_meets_itself_is_split_there() {
    // a goes out, round a loop and back through its second vertex; b is a closed ring
    let lollipop: &[f64] = &[0.0, 0.0, 1.0, 0.0, 2.0, 1.0, 2.0, -1.0, 1.0, 0.0, 5.0, 0.0];
    let ring: &[f64] = &[9.0, 9.0, 8.0, 9.0, 8.0, 8.0, 9.0, 9.0];
    let network = network(2, &[lollipop, ring]);
    let shared = network.shared_vertices().unwrap();
    // the ends of the ring are at one place, and are ends, so the ring is not split
    assert_eq!(found(&shared), [(0, 1, None), (0, 4, None)]);
    let (split, _) = network.split_edges_at_vertices(&shared).unwrap();
    assert_strict(&split);
    assert_eq!(names(split.edges()), ["a", "a", "a", "b"]);
    // both splits are at one place, so the loop starts and ends at one new node
    let (from, to) = (ids(split.edges(), "from_id"), ids(split.edges(), "to_id"));
    assert_eq!((to[0], from[1], to[1], from[2]), (3, 3, 3, 3));
    assert_eq!(split.shared_vertices().unwrap().num_rows(), 0);
}

#[test]
fn vertices_that_follow_one_another_at_one_place_count_once() {
    // a has its middle vertex twice; a line that only repeats its own vertex is not shared
    let doubled: &[f64] = &[0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 2.0, 0.0];
    let alone = network(2, &[doubled]);
    assert_eq!(alone.shared_vertices().unwrap().num_rows(), 0);

    let network = network(
        2,
        &[doubled, &[1.0, 0.0, 1.0, 1.0], &[3.0, 3.0, 3.0, 3.0, 4.0, 4.0]],
    );
    let shared = network.shared_vertices().unwrap();
    assert_eq!(found(&shared), [(0, 1, Some(ids(network.edges(), "from_id")[1]))]);
    let (split, _) = network.split_edges_at_vertices(&shared).unwrap();
    assert_strict(&split);
    // every vertex is kept: the repeated one goes to the second piece
    assert_eq!(
        shapes(&split, 2)[..2],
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
    assert_eq!(over.shared_vertices().unwrap().num_rows(), 0);

    // the same at one height, with measures that differ where they meet
    let a: &[f64] = &[0.0, 0.0, 5.0, 0.0, 1.0, 0.0, 5.0, 10.0, 2.0, 0.0, 5.0, 20.0];
    let b: &[f64] = &[1.0, -1.0, 5.0, 7.0, 1.0, 0.0, 5.0, 8.0, 1.0, 1.0, 5.0, 9.0];
    let network = network(4, &[a, b]);
    let shared = network.shared_vertices().unwrap();
    assert_eq!(found(&shared), [(0, 1, None), (1, 1, None)]);
    let z = shared.batches()[0]
        .column(5)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    assert_eq!(z.values(), &[5.0, 5.0]);
    let (split, _) = network.split_edges_at_vertices(&shared).unwrap();
    assert_strict(&split);
    // each piece keeps the measures of its edge
    assert_eq!(
        shapes(&split, 4),
        [
            vec![0.0, 0.0, 5.0, 0.0, 1.0, 0.0, 5.0, 10.0],
            vec![1.0, 0.0, 5.0, 10.0, 2.0, 0.0, 5.0, 20.0],
            vec![1.0, -1.0, 5.0, 7.0, 1.0, 0.0, 5.0, 8.0],
            vec![1.0, 0.0, 5.0, 8.0, 1.0, 1.0, 5.0, 9.0],
        ]
    );
    assert_eq!(split.nodes().num_rows(), 5);
}

#[test]
fn splits_that_cannot_be_applied_are_refused() {
    let network = network(
        2,
        &[&[0.0, 0.0, 1.0, 1.0, 2.0, 2.0], &[0.0, 2.0, 1.0, 1.0, 2.0, 0.0]],
    );
    let refused = |rows: &[(u64, u32, Option<u64>)]| {
        network
            .split_edges_at_vertices(&splits(rows))
            .unwrap_err()
            .to_string()
    };
    assert_eq!(
        refused(&[(7, 1, None)]),
        "splits: edge 7 is not the id of an edge"
    );
    assert_eq!(
        refused(&[(0, 2, None)]),
        "splits: vertex 2 of edge 0 is not between the ends of its line, which has 3 vertices"
    );
    assert_eq!(
        refused(&[(0, 0, None)]),
        "splits: vertex 0 of edge 0 is not between the ends of its line, which has 3 vertices"
    );
    assert_eq!(
        refused(&[(0, 1, None), (0, 1, None)]),
        "splits: vertex 1 of edge 0 is listed more than once"
    );
    assert_eq!(
        refused(&[(0, 1, Some(99))]),
        "splits: node 99 is not the id of a node"
    );
    assert_eq!(
        refused(&[(0, 1, Some(0))]),
        "splits: node 0 is not at vertex 1 of edge 0"
    );

    let schema = Arc::new(Schema::new(vec![
        Field::new("edge", DataType::Int64, false),
        Field::new("vertex", DataType::Float64, false),
    ]));
    let columns: Vec<ArrayRef> = vec![
        Arc::new(Int64Array::from(vec![0])),
        Arc::new(Float64Array::from(vec![1.0])),
    ];
    let table = Table::try_new(
        schema.clone(),
        vec![RecordBatch::try_new(schema, columns).unwrap()],
        None,
    )
    .unwrap();
    let error = network.split_edges_at_vertices(&table).unwrap_err().to_string();
    assert_eq!(error, "splits: 'vertex' must be whole numbers, found Float64");
    assert_eq!(
        network
            .split_edges_at_vertices(&Table::empty())
            .unwrap_err()
            .to_string(),
        "splits: no 'edge' column"
    );

    let loose = Network::new(network.nodes().clone(), network.edges().clone());
    assert_eq!(
        loose.shared_vertices().unwrap_err().to_string(),
        "finding shared vertices needs a strict network: check this one with to_strict, or construct one from lines"
    );
    assert!(loose.split_edges_at_vertices(&splits(&[])).is_err());
}

#[test]
fn signed_whole_numbers_are_taken_and_a_named_node_joins_the_pieces() {
    let network = network(2, &[&[0.0, 0.0, 1.0, 1.0, 2.0, 2.0], &[1.0, 1.0, 3.0, 0.0]]);
    let start_of_b = ids(network.edges(), "from_id")[1] as i64;
    let schema = Arc::new(Schema::new(vec![
        Field::new("edge", DataType::Int64, false),
        Field::new("vertex", DataType::Int64, false),
        Field::new("node", DataType::Int64, true),
        Field::new("why", DataType::Utf8, true),
    ]));
    let columns: Vec<ArrayRef> = vec![
        Arc::new(Int64Array::from(vec![0])),
        Arc::new(Int64Array::from(vec![1])),
        Arc::new(Int64Array::from(vec![start_of_b])),
        Arc::new(StringArray::from(vec!["junction"])),
    ];
    let table = Table::try_new(
        schema.clone(),
        vec![RecordBatch::try_new(schema.clone(), columns).unwrap()],
        None,
    );
    let (split, _) = network.split_edges_at_vertices(&table.unwrap()).unwrap();
    assert_strict(&split);
    assert_eq!(ids(split.edges(), "to_id")[0], start_of_b as u64);

    let columns: Vec<ArrayRef> = vec![
        Arc::new(Int64Array::from(vec![-1])),
        Arc::new(Int64Array::from(vec![1])),
        Arc::new(Int64Array::from(vec![None::<i64>])),
        Arc::new(StringArray::from(vec!["junction"])),
    ];
    let table = Table::try_new(
        schema.clone(),
        vec![RecordBatch::try_new(schema, columns).unwrap()],
        None,
    );
    let error = network
        .split_edges_at_vertices(&table.unwrap())
        .unwrap_err()
        .to_string();
    assert_eq!(error, "splits: 'edge' has a negative number");
}
