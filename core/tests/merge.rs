//! Chains of edges through nodes of two edges are found, and merged only where asked.

mod common;

use std::sync::Arc;

use arrow::array::{Array, ArrayRef, Int8Array, ListArray, ListBuilder, UInt64Array, UInt64Builder};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use common::*;
use snkit_core::{Network, Table};

/// A network from lines of two numbers a vertex, with a column `lanes`, in batches of two.
fn network(shapes: &[&[f64]]) -> Network {
    let names = (0..shapes.len()).map(|i| format!("road {i}")).collect();
    let lanes: Vec<i8> = (0..shapes.len()).map(|i| 100 + i as i8).collect();
    let given = table(
        vec![
            text_column("name", names),
            (
                Field::new("lanes", DataType::Int8, true),
                Arc::new(Int8Array::from(lanes)) as ArrayRef,
            ),
            (
                geometry_field("geometry", None),
                binary(shapes.iter().map(|shape| wkb_line(shape)).collect()),
            ),
        ],
        2,
    );
    Network::from_lines(&given).unwrap()
}

/// The id of the node at a place.
fn node_at(network: &Network, at: [f64; 2]) -> u64 {
    let places = places(network);
    *places
        .iter()
        .find(|(_, place)| place[..] == at)
        .expect("a node is there")
        .0
}

fn lines_of(network: &Network) -> Vec<Vec<f64>> {
    shapes(&network.edges(true).unwrap())
        .iter()
        .map(|wkb| numbers(wkb))
        .collect()
}

/// The rows of a table of chains: the nodes and the edges of each.
fn found(table: &Table) -> Vec<(Vec<u64>, Vec<u64>)> {
    let batch = &table.batches()[0];
    let list = |column: usize, row: usize| {
        let lists = batch.column(column).as_any().downcast_ref::<ListArray>().unwrap();
        let values = lists.value(row);
        values
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap()
            .values()
            .to_vec()
    };
    (0..batch.num_rows())
        .map(|row| (list(0, row), list(1, row)))
        .collect()
}

/// The nodes and the edges of a chain.
type Chain<'a> = (&'a [u64], &'a [u64]);

/// A table of chains to merge.
fn chains(rows: &[Chain]) -> Table {
    let column = |pick: &dyn Fn(&Chain) -> Vec<u64>| -> ArrayRef {
        let mut builder = ListBuilder::new(UInt64Builder::new());
        for row in rows {
            builder.values().append_slice(&pick(row));
            builder.append(true);
        }
        Arc::new(builder.finish())
    };
    let columns = vec![column(&|row| row.0.to_vec()), column(&|row| row.1.to_vec())];
    let schema = Schema::new(vec![
        Field::new("nodes", columns[0].data_type().clone(), true),
        Field::new("edges", columns[1].data_type().clone(), true),
    ]);
    Table::from_batch(RecordBatch::try_new(Arc::new(schema), columns).unwrap())
}

fn rules(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
    pairs
        .iter()
        .map(|(column, rule)| (column.to_string(), rule.to_string()))
        .collect()
}

/// Three roads end to end, the last drawn the other way, then a junction of three.
fn road() -> Network {
    network(&[
        &[0., 0., 1., 0.],
        &[1., 0., 1.5, 0.5, 2., 0.],
        &[3., 0., 2., 0.],
        &[3., 0., 3., 1.],
        &[3., 0., 4., 0.],
    ])
}

#[test]
fn a_chain_is_found_and_merged_into_one_edge() {
    let network = road();
    let (b, c) = (node_at(&network, [1., 0.]), node_at(&network, [2., 0.]));
    let matched = network.through_nodes();
    assert_eq!(names(&matched), ["nodes", "edges"]);
    assert_eq!(found(&matched), [(vec![b, c], vec![0, 1, 2])]);

    let merged = network.merge_edges_through_nodes(&matched, &[]).unwrap();
    assert_strict(&merged);
    assert_eq!(merged.num_nodes(), network.num_nodes() - 2);
    let edges = merged.edges(false).unwrap();
    // the merged edge has a new id and takes the row of the first of its edges
    assert_eq!(unsigned(&edges, "id"), [5, 3, 4]);
    assert_eq!(unsigned(&edges, "from_id")[0], node_at(&network, [0., 0.]));
    assert_eq!(unsigned(&edges, "to_id")[0], node_at(&network, [3., 0.]));
    assert_eq!(lines_of(&merged)[0], [0., 0., 1., 0., 1.5, 0.5, 2., 0., 3., 0.]);
    assert_eq!(lines_of(&merged)[1..], lines_of(&network)[3..]);
    // each attribute keeps its first value unless a rule is given
    assert_eq!(text(&edges, "name"), ["road 0", "road 3", "road 4"]);
    assert!(merged.through_nodes().num_rows() == 0);

    // a chain need not be as long as it could be
    let part = network
        .merge_edges_through_nodes(&chains(&[(&[c], &[2, 1])]), &[])
        .unwrap();
    assert_strict(&part);
    assert_eq!(unsigned(&part.edges(false).unwrap(), "id"), [0, 5, 3, 4]);
    assert_eq!(lines_of(&part)[1], [3., 0., 2., 0., 1.5, 0.5, 1., 0.]);
    assert_eq!(found(&part.through_nodes()), [(vec![b], vec![0, 5])]);
}

#[test]
fn attributes_are_reduced_by_their_rules() {
    let network = road();
    let matched = network.through_nodes();
    let merged = network
        .merge_edges_through_nodes(&matched, &rules(&[("name", "max"), ("lanes", "mean")]))
        .unwrap();
    assert_strict(&merged);
    let edges = merged.edges(false).unwrap();
    assert_eq!(
        names(&edges),
        ["id", "from_id", "to_id", "name", "lanes", "geometry"]
    );
    assert_eq!(text(&edges, "name"), ["road 2", "road 3", "road 4"]);
    assert_eq!(edges.schema().field(4).data_type(), &DataType::Float64);

    let listed = network
        .merge_edges_through_nodes(&matched, &rules(&[("name", "list")]))
        .unwrap();
    assert_strict(&listed);
    let edges = listed.edges(false).unwrap();
    let lengths: Vec<i32> = edges
        .batches()
        .iter()
        .flat_map(|batch| {
            let lists = batch
                .column(3)
                .as_any()
                .downcast_ref::<ListArray>()
                .unwrap()
                .clone();
            (0..lists.len())
                .map(move |row| lists.value_length(row))
                .collect::<Vec<_>>()
        })
        .collect();
    assert_eq!(lengths, [3, 1, 1]);

    // the sum of 100, 101 and 102 does not fit eight bits
    let refused = network.merge_edges_through_nodes(&matched, &rules(&[("lanes", "sum")]));
    assert_eq!(
        problem_rows(&refused),
        [(
            Some("chains".to_string()),
            Some(0),
            "a sum that is too large for the type of 'lanes'".to_string()
        )]
    );
    let refused = network.merge_edges_through_nodes(&matched, &rules(&[("name", "mean"), ("x", "min")]));
    assert_eq!(messages(&refused).len(), 2);
}

#[test]
fn a_ring_becomes_a_loop_at_its_lowest_node() {
    let network = network(&[
        &[0., 0., 1., 0.],
        &[1., 1., 1., 0.],
        &[1., 1., 0., 0.],
        &[5., 5., 6., 5.],
    ]);
    let matched = found(&network.through_nodes());
    assert_eq!(matched.len(), 1);
    let (nodes, edges) = &matched[0];
    let lowest = places(&network)
        .keys()
        .copied()
        .filter(|id| places(&network)[id][0] < 2.)
        .min()
        .unwrap();
    assert!(!nodes.contains(&lowest));
    assert_eq!((nodes.len(), edges.len()), (2, 3));

    let merged = network
        .merge_edges_through_nodes(&network.through_nodes(), &[])
        .unwrap();
    assert_strict(&merged);
    assert_eq!((merged.num_nodes(), merged.num_edges()), (3, 2));
    let edges = merged.edges(false).unwrap();
    assert_eq!(unsigned(&edges, "from_id")[0], lowest);
    assert_eq!(unsigned(&edges, "to_id")[0], lowest);
    let line = &lines_of(&merged)[0];
    assert_eq!(line.len(), 8);
    assert_eq!(line[..2], line[6..]);
}

#[test]
fn a_directed_network_merges_only_where_edges_run_through() {
    // the second road arrives at the node where the first arrives
    let network = network(&[&[0., 0., 1., 0.], &[2., 0., 1., 0.], &[2., 0., 3., 0.]]);
    let (b, c) = (node_at(&network, [1., 0.]), node_at(&network, [2., 0.]));
    assert_eq!(found(&network.through_nodes()), [(vec![b, c], vec![0, 1, 2])]);

    let directed = network.clone().with_directed(true);
    assert!(directed.directed() && !network.directed());
    assert!(directed.through_nodes().num_rows() == 0);
    let refused = directed.merge_edges_through_nodes(&network.through_nodes(), &[]);
    assert_eq!(
        messages(&refused),
        ["chains: 1 row with edges that do not run one after another in the direction of the chain (0)"]
    );

    // a directed chain runs as its edges do, whatever their ids
    let one_way = self::network(&[&[1., 0., 2., 0.], &[0., 0., 1., 0.]]).with_directed(true);
    let b = node_at(&one_way, [1., 0.]);
    assert_eq!(found(&one_way.through_nodes()), [(vec![b], vec![1, 0])]);
    let merged = one_way
        .merge_edges_through_nodes(&one_way.through_nodes(), &[])
        .unwrap();
    assert!(merged.directed());
    assert_eq!(lines_of(&merged), [[0., 0., 1., 0., 2., 0.]]);
    assert_eq!(text(&merged.edges(false).unwrap(), "name"), ["road 1"]);
}

#[test]
fn every_bad_row_is_reported_and_nothing_is_applied() {
    let network = road();
    let (b, c, d) = (
        node_at(&network, [1., 0.]),
        node_at(&network, [2., 0.]),
        node_at(&network, [3., 0.]),
    );
    let refused = network.merge_edges_through_nodes(
        &chains(&[
            (&[b], &[0, 1]),
            (&[b], &[0]),
            (&[d], &[2, 3]),
            (&[c], &[1, 9]),
            (&[99], &[1, 2]),
            (&[b], &[1, 0]),
            (&[c], &[1, 3]),
        ]),
        &[],
    );
    let rows: Vec<(Option<u64>, String)> = problem_rows(&refused)
        .into_iter()
        .map(|(_, row, what)| (row, what))
        .collect();
    assert_eq!(
        rows,
        [
            (
                Some(1),
                "lists that are not a chain: two or more edges, with one node between each two".to_string()
            ),
            (
                Some(2),
                "a node that does not join the two edges listed around it and no others".to_string()
            ),
            (Some(3), "an edge that is not the id of an edge".to_string()),
            (Some(4), "a node that is not the id of a node".to_string()),
            (Some(5), "a node that is listed more than once".to_string()),
            (Some(5), "an edge that is listed more than once".to_string()),
            (Some(6), "an edge that is listed more than once".to_string()),
        ]
    );
    let no_edges = Table::from_batch(
        RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new("nodes", DataType::UInt64, false)])),
            vec![Arc::new(UInt64Array::from(vec![b])) as ArrayRef],
        )
        .unwrap(),
    );
    assert_eq!(
        messages(&network.merge_edges_through_nodes(&no_edges, &[])),
        [
            "chains: 'nodes' must be lists of whole numbers, found UInt64",
            "chains: no 'edges' column"
        ]
    );
}
