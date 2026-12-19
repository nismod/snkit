//! Nodes near one another are grouped, and merged only as asked.

mod common;

use std::sync::Arc;

use arrow::array::Float64Builder;
use arrow::array::{Array, ArrayRef, Float64Array, ListArray, ListBuilder, UInt64Array, UInt64Builder};
use arrow::datatypes::{Field, Schema};
use arrow::record_batch::RecordBatch;
use common::*;
use snkit_core::{Network, Table};

fn network(shapes: &[&[f64]]) -> Network {
    Network::from_lines(&lines(shapes.iter().map(|shape| wkb_line(shape)).collect(), 2)).unwrap()
}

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

/// A group: its nodes, their distances, and its place.
type Group = (Vec<u64>, Vec<f64>, [f64; 2]);

fn found(table: &Table) -> Vec<Group> {
    let batch = &table.batches()[0];
    let nodes = batch.column(0).as_any().downcast_ref::<ListArray>().unwrap();
    let distances = batch.column(1).as_any().downcast_ref::<ListArray>().unwrap();
    let number = |column: usize, row: usize| {
        batch
            .column(column)
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap()
            .value(row)
    };
    (0..batch.num_rows())
        .map(|row| {
            let ids = nodes.value(row);
            let far = distances.value(row);
            (
                ids.as_any()
                    .downcast_ref::<UInt64Array>()
                    .unwrap()
                    .values()
                    .to_vec(),
                far.as_any()
                    .downcast_ref::<Float64Array>()
                    .unwrap()
                    .values()
                    .to_vec(),
                [number(2, row), number(3, row)],
            )
        })
        .collect()
}

fn groups(rows: &[Group]) -> Table {
    let mut nodes = ListBuilder::new(UInt64Builder::new());
    let mut distances = ListBuilder::new(Float64Builder::new());
    for (ids, far, _) in rows {
        nodes.values().append_slice(ids);
        nodes.append(true);
        distances.values().append_slice(far);
        distances.append(true);
    }
    let columns: Vec<ArrayRef> = vec![
        Arc::new(nodes.finish()),
        Arc::new(distances.finish()),
        Arc::new(Float64Array::from_iter_values(rows.iter().map(|row| row.2[0]))),
        Arc::new(Float64Array::from_iter_values(rows.iter().map(|row| row.2[1]))),
    ];
    let fields: Vec<Field> = ["nodes", "distances", "x", "y"]
        .iter()
        .zip(&columns)
        .map(|(name, column)| Field::new(*name, column.data_type().clone(), true))
        .collect();
    Table::from_batch(RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap())
}

/// Three roads that almost meet near (10, 0), and one far away.
fn junction() -> Network {
    network(&[
        &[0., 0., 10., 0.],
        &[10.4, 0., 20., 0.],
        &[10., 0.3, 10., 10.],
        &[100., 100., 110., 100.],
    ])
}

#[test]
fn nodes_within_the_tolerance_are_grouped_and_merged() {
    let network = junction();
    let ids = [[10., 0.], [10.4, 0.], [10., 0.3]].map(|at| node_at(&network, at));
    assert!(network.near_nodes(0.29, false).unwrap().num_rows() == 0);
    // the second and third are 0.5 apart, and each is nearer the first
    let matched = network.near_nodes(0.5, false).unwrap();
    assert_eq!(names(&matched), ["nodes", "distances", "x", "y"]);
    let rows = found(&matched);
    assert_eq!(rows.len(), 1);
    let (nodes, distances, place) = &rows[0];
    let mut sorted = ids.to_vec();
    sorted.sort_unstable();
    assert_eq!(nodes, &sorted);
    assert!((place[0] - 10.4 / 3. - 20. / 3.).abs() < 1e-12 && (place[1] - 0.1).abs() < 1e-12);
    for (id, distance) in nodes.iter().zip(distances) {
        let at = &places(&network)[id];
        assert!((distance - (at[0] - place[0]).hypot(at[1] - place[1])).abs() < 1e-12);
    }

    let merged = network.merge_nodes(&matched, 0.5, &[]).unwrap();
    assert_strict(&merged);
    assert_eq!(
        (merged.num_nodes(), merged.num_edges()),
        (network.num_nodes() - 2, 4)
    );
    let edges = merged.edges(false).unwrap();
    assert_eq!(unsigned(&edges, "id"), [0, 1, 2, 3]);
    assert_eq!(unsigned(&edges, "to_id")[0], sorted[0]);
    assert_eq!(unsigned(&edges, "from_id")[1..3], [sorted[0], sorted[0]]);
    assert_eq!(places(&merged)[&sorted[0]], place);
    let lines = lines_of(&merged);
    // each end is moved, and nothing else changes
    assert_eq!(lines[0], [0., 0., place[0], place[1]]);
    assert_eq!(lines[1], [place[0], place[1], 20., 0.]);
    assert_eq!(lines[3], lines_of(&network)[3]);
    assert!(merged.near_nodes(0.5, false).unwrap().num_rows() == 0);

    // an end further from the middle than the tolerance keeps its vertex and gains one
    let nearest = distances.iter().cloned().fold(f64::INFINITY, f64::min);
    let partly = network.merge_nodes(&matched, nearest, &[]).unwrap();
    assert_strict(&partly);
    let lengths: Vec<usize> = lines_of(&partly).iter().map(Vec::len).collect();
    assert_eq!(lengths.iter().sum::<usize>(), 16 + 4);
    assert_eq!(lines_of(&partly)[1], [place[0], place[1], 10.4, 0., 20., 0.]);
}

#[test]
fn groups_are_applied_as_given() {
    let network = junction();
    let (a, b, far) = (
        node_at(&network, [10., 0.]),
        node_at(&network, [10.4, 0.]),
        node_at(&network, [100., 100.]),
    );
    // two nodes go to a place of the caller's choosing, and a node on its own is moved
    let asked = groups(&[
        (vec![b, a], vec![0., 9.], [10.2, 0.]),
        (vec![far], vec![0.], [101., 100.]),
    ]);
    let merged = network.merge_nodes(&asked, 1., &[]).unwrap();
    assert_strict(&merged);
    assert_eq!(merged.num_nodes(), network.num_nodes() - 1);
    assert_eq!(places(&merged)[&a.min(b)], [10.2, 0.]);
    assert_eq!(places(&merged)[&far], [101., 100.]);
    let lines = lines_of(&merged);
    assert_eq!(lines[0], [0., 0., 10., 0., 10.2, 0.]);
    assert_eq!(lines[1], [10.2, 0., 20., 0.]);
    assert_eq!(lines[3], [101., 100., 110., 100.]);
}

#[test]
fn distance_is_over_the_sphere_for_longitude_and_latitude() {
    // two ends 22 m apart across the antimeridian, and two 2 m apart across the north pole
    let network = network(&[
        &[179., 0., 179.9999, 0.],
        &[-179.9999, 0., -179., 0.],
        &[0., 80., 0., 89.99999],
        &[180., 89.99999, 180., 80.],
    ]);
    // as plane coordinates they are far apart
    assert!(network.near_nodes(0.001, false).unwrap().num_rows() == 0);
    let rows = found(&network.near_nodes(30., true).unwrap());
    assert_eq!(rows.len(), 2);
    let by_place = |latitude: f64| {
        rows.iter()
            .find(|row| (row.2[1] - latitude).abs() < 1e-6)
            .unwrap()
    };
    let (_, distances, place) = by_place(0.);
    assert!((place[0].abs() - 180.).abs() < 1e-9, "{place:?}");
    for distance in distances {
        assert!((distance - 11.119).abs() < 0.01, "{distance}");
    }
    let (_, distances, place) = by_place(90.);
    assert!((place[1] - 90.).abs() < 1e-9);
    for distance in distances {
        assert!((distance - 1.112).abs() < 0.01, "{distance}");
    }
    assert!(network.near_nodes(20., true).unwrap().num_rows() == 1);

    let merged = network
        .merge_nodes(&network.near_nodes(30., true).unwrap(), 30., &[])
        .unwrap();
    assert_strict(&merged);
    assert_eq!(merged.num_nodes(), 6);

    let beyond = self::network(&[&[0., 0., 0., 91.]]);
    assert_eq!(
        messages(&beyond.near_nodes(1., true)),
        ["nodes: 1 row with a latitude outside -90 to 90 (1)"]
    );
    assert!(beyond.near_nodes(1., false).is_ok());
    for tolerance in [-1., f64::NAN, f64::INFINITY] {
        assert_eq!(messages(&beyond.near_nodes(tolerance, false)).len(), 1);
    }
}

#[test]
fn every_bad_row_is_reported_and_nothing_is_applied() {
    let network = junction();
    let (a, b) = (node_at(&network, [10., 0.]), node_at(&network, [10.4, 0.]));
    let far = node_at(&network, [100., 100.]);
    let asked = groups(&[
        (vec![a, b], vec![0., 0.], [10., 0.]),
        (vec![a], vec![0.], [10., f64::NAN]),
        (vec![99], vec![0.], [0., 0.]),
        (vec![], vec![], [0., 0.]),
        (vec![b + 100, b + 101], vec![0.], [0., 0.]),
        (vec![far], vec![-1.], [0., 0.]),
    ]);
    let refused = network.merge_nodes(&asked, 1., &[]);
    let rows: Vec<(Option<u64>, String)> = problem_rows(&refused)
        .into_iter()
        .map(|(_, row, what)| (row, what))
        .collect();
    assert_eq!(
        rows,
        [
            (Some(1), "a place that is null or not finite".to_string()),
            (Some(1), "a node that is listed more than once".to_string()),
            (Some(2), "a node that is not the id of a node".to_string()),
            (Some(3), "an empty list of nodes".to_string()),
            (Some(4), "distances that are not one for each node".to_string()),
            (
                Some(5),
                "a distance that is not a number, or is negative".to_string()
            ),
        ]
    );
    assert_eq!(messages(&network.merge_nodes(&asked, -1., &[])).len(), 7);
    assert_eq!(
        messages(&network.merge_nodes(&network.through_nodes(), 1., &[])),
        [
            "groups: no 'distances' column",
            "groups: no 'x' column",
            "groups: no 'y' column"
        ]
    );
}

/// Numbers from 0 to 1 that are the same on every run.
fn numbers_from(seed: u64) -> impl FnMut() -> f64 {
    let mut state = seed;
    move || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// The groups that pairs within the tolerance join, found by trying every pair.
fn by_every_pair(
    network: &Network,
    tolerance: f64,
    distance: impl Fn(&[f64], &[f64]) -> f64,
) -> Vec<Vec<u64>> {
    let places = places(network);
    let mut ids: Vec<u64> = places.keys().copied().collect();
    ids.sort_unstable();
    let mut group: Vec<usize> = (0..ids.len()).collect();
    for a in 0..ids.len() {
        for b in 0..a {
            if distance(&places[&ids[a]], &places[&ids[b]]) <= tolerance {
                let (from, to) = (group[a], group[b]);
                group.iter_mut().filter(|at| **at == from).for_each(|at| *at = to);
            }
        }
    }
    let mut groups: Vec<Vec<u64>> = Vec::new();
    for at in 0..ids.len() {
        let members: Vec<u64> = (0..ids.len())
            .filter(|other| group[*other] == at)
            .map(|other| ids[other])
            .collect();
        if members.len() > 1 {
            groups.push(members);
        }
    }
    groups.sort();
    groups
}

/// The distance over a sphere by the haversine formula, in metres.
fn haversine(a: &[f64], b: &[f64]) -> f64 {
    let (lat_a, lat_b) = (a[1].to_radians(), b[1].to_radians());
    let (d_lat, d_lon) = (lat_b - lat_a, (b[0] - a[0]).to_radians());
    let h = (d_lat / 2.).sin().powi(2) + lat_a.cos() * lat_b.cos() * (d_lon / 2.).sin().powi(2);
    2. * 6_371_008.8 * h.sqrt().min(1.).asin()
}

#[test]
fn the_search_agrees_with_trying_every_pair() {
    // planar: ends scattered over a square, so that many are within the tolerance of another
    let mut next = numbers_from(7);
    let shapes: Vec<Vec<f64>> = (0..150)
        .map(|_| {
            (0..4)
                .map(|_| (next() * 40. - 20.).round() / 2. + next() * 0.4)
                .collect()
        })
        .collect();
    let shapes: Vec<&[f64]> = shapes.iter().map(Vec::as_slice).collect();
    let plane = network(&shapes);
    for tolerance in [0., 0.05, 0.3, 1.5, 100.] {
        let found: Vec<Vec<u64>> = found(&plane.near_nodes(tolerance, false).unwrap())
            .into_iter()
            .map(|row| row.0)
            .collect();
        let planar = |a: &[f64], b: &[f64]| (a[0] - b[0]).hypot(a[1] - b[1]);
        assert_eq!(
            found,
            by_every_pair(&plane, tolerance, planar),
            "tolerance {tolerance}"
        );
    }

    // on the sphere: ends round the north pole, across the antimeridian and near the equator
    let mut next = numbers_from(11);
    let mut shapes: Vec<Vec<f64>> = Vec::new();
    for _ in 0..60 {
        shapes.push(vec![
            next() * 360. - 180.,
            89.99 + next() * 0.01,
            next() * 360. - 180.,
            89.995,
        ]);
        let side = if next() < 0.5 { 179.999 } else { -180. };
        shapes.push(vec![
            side + next() * 0.001,
            next() * 0.002,
            10. + next() * 0.002,
            next() * 0.002,
        ]);
    }
    let shapes: Vec<&[f64]> = shapes.iter().map(Vec::as_slice).collect();
    let sphere = network(&shapes);
    for tolerance in [0., 5., 40., 300., 5_000.] {
        let found: Vec<Vec<u64>> = found(&sphere.near_nodes(tolerance, true).unwrap())
            .into_iter()
            .map(|row| row.0)
            .collect();
        assert_eq!(
            found,
            by_every_pair(&sphere, tolerance, haversine),
            "tolerance {tolerance}"
        );
        assert!(tolerance < 5. || !found.is_empty());
    }
}
