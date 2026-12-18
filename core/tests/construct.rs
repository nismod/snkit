//! A network constructed from lines is strict, keeps every line, and joins lines only at equal ends.

use std::collections::HashMap;
use std::sync::Arc;

use arrow::array::{Array, ArrayRef, BinaryArray, FixedSizeListArray, Float64Array, Int64Array, StringArray};
use arrow::array::{ListArray, UInt64Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use snkit_core::geometry::{self, Dimension, GeoArrowType};
use snkit_core::{Network, Table};

/// The keys of field metadata that hold the name and the metadata of an Arrow extension type.
const EXTENSION_NAME: &str = "ARROW:extension:name";
const EXTENSION_METADATA: &str = "ARROW:extension:metadata";

fn wkb_line(xy: &[f64]) -> Option<Vec<u8>> {
    let mut bytes = vec![1, 2, 0, 0, 0];
    bytes.extend(((xy.len() / 2) as u32).to_le_bytes());
    bytes.extend(xy.iter().flat_map(|number| number.to_le_bytes()));
    Some(bytes)
}

fn geometry_field(name: &str) -> Field {
    Field::new(name, DataType::Binary, true).with_metadata(HashMap::from([
        (EXTENSION_NAME.to_string(), "geoarrow.wkb".to_string()),
        (
            EXTENSION_METADATA.to_string(),
            r#"{"crs": "EPSG:27700"}"#.to_string(),
        ),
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

fn lines(shapes: Vec<Option<Vec<u8>>>, batch: usize) -> Table {
    let names: Vec<String> = (0..shapes.len()).map(|i| format!("road {i}")).collect();
    table(
        vec![
            (
                Field::new("name", DataType::Utf8, true),
                Arc::new(StringArray::from(names)),
            ),
            (geometry_field("shape"), Arc::new(BinaryArray::from_iter(shapes))),
        ],
        batch,
    )
}

fn unsigned(table: &Table, name: &str) -> Vec<u64> {
    let index = table.schema().index_of(name).unwrap();
    let mut values = Vec::new();
    for batch in table.batches() {
        let column = batch
            .column(index)
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap();
        values.extend(column.values().iter().copied());
    }
    values
}

fn points(table: &Table) -> Vec<[f64; 2]> {
    let mut values = Vec::new();
    for batch in table.batches() {
        let column = batch.column(table.geometry().unwrap());
        let column = column.as_any().downcast_ref::<FixedSizeListArray>().unwrap();
        let numbers = column.values().as_any().downcast_ref::<Float64Array>().unwrap();
        values.extend(numbers.values().chunks_exact(2).map(|xy| [xy[0], xy[1]]));
    }
    values
}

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

/// The place of each node, by its id.
fn places(network: &Network) -> HashMap<u64, [f64; 2]> {
    let ids = unsigned(network.nodes(), "id");
    let places: HashMap<u64, [f64; 2]> = ids.iter().copied().zip(points(network.nodes())).collect();
    assert_eq!(places.len(), ids.len(), "node ids are unique");
    places
}

#[test]
fn lines_join_at_equal_ends() {
    let network = Network::from_lines(&lines(roads(), 4)).unwrap();
    assert!(network.is_strict());

    let (nodes, edges) = (network.nodes(), network.edges());
    assert_eq!(unsigned(edges, "id"), [0, 1, 2, 3, 4, 5]);
    // each edge runs between the nodes at the places where its line starts and ends
    let places = places(&network);
    let from: Vec<[f64; 2]> = unsigned(edges, "from_id").iter().map(|id| places[id]).collect();
    let to: Vec<[f64; 2]> = unsigned(edges, "to_id").iter().map(|id| places[id]).collect();
    assert_eq!(
        from,
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [3.0, 3.0],
            [1.0, 0.0],
            [7.0, 7.0],
            [8.0, 8.0]
        ]
    );
    assert_eq!(
        to,
        [
            [1.0, 0.0],
            [2.0, 0.0],
            [1.0, 0.0],
            [1.0, 0.0],
            [7.0, 7.0],
            [9.0, 9.0]
        ]
    );
    // there is one node at each of those places and no other
    let mut found = points(nodes);
    found.sort_by(|a, b| a.partial_cmp(b).unwrap());
    assert_eq!(
        found,
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [2.0, 0.0],
            [3.0, 3.0],
            [7.0, 7.0],
            [8.0, 8.0],
            [9.0, 9.0]
        ]
    );

    // the edges keep the batches, columns, geometry name and CRS of the lines
    let names: Vec<&str> = edges
        .schema()
        .fields()
        .iter()
        .map(|field| field.name().as_str())
        .collect();
    assert_eq!(names, ["id", "from_id", "to_id", "name", "shape"]);
    assert_eq!(
        edges
            .batches()
            .iter()
            .map(RecordBatch::num_rows)
            .collect::<Vec<_>>(),
        [4, 2]
    );
    assert_eq!(
        (edges.geometry_name(), nodes.geometry_name()),
        (Some("shape"), Some("shape"))
    );
    for table in [nodes, edges] {
        let field = table.schema().field(table.geometry().unwrap());
        assert_eq!(geometry::crs(field), Some("EPSG:27700".into()));
    }
    let field = edges.schema().field(4);
    assert!(matches!(
        geometry::geoarrow_type(field),
        Ok(GeoArrowType::LineString(_))
    ));
    let second = edges.batches()[0]
        .column(4)
        .as_any()
        .downcast_ref::<ListArray>()
        .unwrap();
    assert_eq!(second.value_length(1), 3);
    let name = edges.batches()[1]
        .column(3)
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    assert_eq!(name.value(1), "road 5");
}

#[test]
fn the_result_passes_the_strict_check_and_keeps_every_line() {
    let given = lines(roads(), 2);
    let network = Network::from_lines(&given).unwrap();
    // the check of a loose network is independent of how the network was constructed
    let checked = Network::new(network.nodes().clone(), network.edges().clone());
    assert_eq!(checked.problems(), Vec::<String>::new());

    let written = network.edges().with_wkb_geometry().unwrap();
    for (before, after) in given.batches().iter().zip(written.batches()) {
        assert_eq!(before.column(0).to_data(), after.column(3).to_data());
        assert_eq!(before.column(1).to_data(), after.column(4).to_data());
    }
}

#[test]
fn the_network_does_not_depend_on_how_the_lines_are_batched() {
    let whole = Network::from_lines(&lines(roads(), 100)).unwrap();
    for batch in 1..4 {
        let split = Network::from_lines(&lines(roads(), batch)).unwrap();
        assert_eq!(points(split.nodes()), points(whole.nodes()));
        for column in ["id", "from_id", "to_id"] {
            assert_eq!(unsigned(split.edges(), column), unsigned(whole.edges(), column));
        }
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
    let (from, to) = (
        unsigned(network.edges(), "from_id"),
        unsigned(network.edges(), "to_id"),
    );
    assert_eq!(from[0], from[3]);
    let mut ends = [&from[..3], &to[..]].concat();
    ends.sort();
    ends.dedup();
    assert_eq!(ends.len(), 7, "no other ends join");
    assert_eq!(network.nodes().num_rows(), 7);
}

#[test]
fn no_lines_give_an_empty_strict_network() {
    let network = Network::from_lines(&lines(Vec::new(), 8)).unwrap();
    assert!(network.is_strict());
    assert_eq!((network.nodes().num_rows(), network.edges().num_rows()), (0, 0));
    assert_eq!(
        Network::new(network.nodes().clone(), network.edges().clone()).problems(),
        Vec::<String>::new()
    );
}

#[test]
fn lines_with_a_topology_column_are_refused() {
    let shapes: ArrayRef = Arc::new(BinaryArray::from_iter(roads()));
    let codes: ArrayRef = Arc::new(Int64Array::from(vec![-5, 4, 4, 0, 9, 9]));
    let given = table(
        vec![
            (Field::new("to_id", DataType::Int64, false), codes),
            (geometry_field("geometry"), shapes),
        ],
        8,
    );
    let error = Network::from_lines(&given).unwrap_err();
    assert_eq!(
        error.to_string(),
        "the lines cannot form a network:\n- lines: a column is already named 'to_id'; rename it, or if the \
         data already has topology, make a network from its nodes and edges and check it with to_strict"
    );
}

#[test]
fn rows_that_are_not_lines_are_refused() {
    let mut point = vec![1, 1, 0, 0, 0];
    point.extend([0u8; 16]);
    let shapes = vec![
        wkb_line(&[0.0, 0.0, 1.0, 1.0]),
        None,
        Some(point),
        wkb_line(&[0.0, 0.0]),
        wkb_line(&[0.0, 0.0, f64::NAN, 1.0]),
        wkb_line(&[]),
        None,
    ];
    let error = Network::from_lines(&lines(shapes, 3)).unwrap_err();
    assert_eq!(
        error.problems,
        [
            "lines: 2 rows with a null geometry (1, 6)",
            "lines: 1 row with a point where a line is needed (2)",
            "lines: 1 row with a line of one vertex (3)",
            "lines: 1 row with an empty geometry (5)",
            "lines: 1 row with a coordinate that is not finite (4)",
        ]
    );

    let plain = table(
        vec![(
            Field::new("name", DataType::Utf8, true),
            Arc::new(StringArray::from(vec!["a"])),
        )],
        8,
    );
    assert_eq!(
        Network::from_lines(&plain).unwrap_err().problems,
        ["lines: no geometry column"]
    );
    assert_eq!(
        Network::from_lines(&Table::empty()).unwrap_err().problems,
        ["lines: no geometry column"]
    );
}

fn problem_rows(table: &Table) -> Vec<(Option<String>, Option<u64>, String)> {
    let batch = &table.batches()[0];
    let tables = batch.column(0).as_any().downcast_ref::<StringArray>().unwrap();
    let rows = batch.column(1).as_any().downcast_ref::<UInt64Array>().unwrap();
    let problems = batch.column(2).as_any().downcast_ref::<StringArray>().unwrap();
    (0..batch.num_rows())
        .map(|i| {
            (
                tables.is_valid(i).then(|| tables.value(i).to_string()),
                rows.is_valid(i).then(|| rows.value(i)),
                problems.value(i).to_string(),
            )
        })
        .collect()
}

#[test]
fn every_problem_row_is_listed_in_a_table() {
    // more rows with one problem than a message lists
    let mut shapes: Vec<Option<Vec<u8>>> = (0..20).map(|_| None).collect();
    shapes.push(wkb_line(&[0.0, 0.0, 1.0, 1.0]));
    shapes.push(wkb_line(&[0.0, 0.0]));
    let given = lines(shapes, 6);
    let error = Network::from_lines(&given).unwrap_err();
    assert_eq!(
        error.problems[0],
        "lines: 20 rows with a null geometry (0, 1, 2, 3, 4, ...)"
    );

    let found = problem_rows(&Network::line_problems(&given));
    assert_eq!(found.len(), 21);
    for (row, problem) in found[..20].iter().enumerate() {
        assert_eq!(
            problem,
            &(
                Some("lines".to_string()),
                Some(row as u64),
                "a null geometry".to_string()
            )
        );
    }
    assert_eq!(
        found[20],
        (
            Some("lines".to_string()),
            Some(21),
            "a line of one vertex".to_string()
        )
    );

    // lines that can form a network have no problems
    assert_eq!(Network::line_problems(&lines(roads(), 4)).num_rows(), 0);
    let found = problem_rows(&Network::line_problems(&Table::empty()));
    assert_eq!(
        found,
        [(Some("lines".to_string()), None, "no geometry column".to_string())]
    );
}

#[test]
fn a_network_lists_every_row_that_stops_it_being_strict() {
    let network = Network::from_lines(&lines(roads(), 4)).unwrap();
    assert_eq!(network.problem_rows().num_rows(), 0);

    // without its nodes, both ends of all six edges are unknown
    let loose = network.with_nodes(Table::empty());
    let found = problem_rows(&loose.problem_rows());
    assert_eq!(
        found[0],
        (Some("nodes".to_string()), None, "no 'id' column".to_string())
    );
    assert_eq!(
        found[1],
        (Some("nodes".to_string()), None, "no geometry column".to_string())
    );
    assert_eq!(found.len(), 2);

    let nodes = network.nodes().clone();
    let fewer = Table::try_new(nodes.schema().clone(), vec![nodes.batches()[0].slice(0, 1)], None).unwrap();
    let found = problem_rows(&network.with_nodes(fewer).problem_rows());
    let unknown_ends = found.iter().filter(|(table, row, problem)| {
        table.as_deref() == Some("edges")
            && row.is_some()
            && problem.ends_with("that is not the id of a node")
    });
    assert!(unknown_ends.count() > 5);
}

/// ISO WKB for a line: `code` is 1002 with Z, 2002 with M and 3002 with both.
fn wkb_line_with(code: u32, size: usize, numbers: &[f64]) -> Option<Vec<u8>> {
    let mut bytes = vec![1];
    bytes.extend(code.to_le_bytes());
    bytes.extend(((numbers.len() / size) as u32).to_le_bytes());
    bytes.extend(numbers.iter().flat_map(|number| number.to_le_bytes()));
    Some(bytes)
}

fn dimensions_of(table: &Table) -> Option<Dimension> {
    geometry::strict_dimension(table.schema().field(table.geometry().unwrap()))
}

#[test]
fn lines_with_z_join_where_z_is_equal_too() {
    let shapes = vec![
        wkb_line_with(1002, 3, &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]),
        // starts where the first ends
        wkb_line_with(1002, 3, &[1.0, 0.0, 0.0, 2.0, 0.0, 5.0]),
        // starts above that place
        wkb_line_with(1002, 3, &[1.0, 0.0, 7.0, 3.0, 3.0, 7.0]),
    ];
    let network = Network::from_lines(&lines(shapes, 2)).unwrap();
    let (from, to) = (
        unsigned(network.edges(), "from_id"),
        unsigned(network.edges(), "to_id"),
    );
    assert_eq!(to[0], from[1]);
    assert_ne!(to[0], from[2]);
    assert_eq!(network.nodes().num_rows(), 5);
    assert_eq!(dimensions_of(network.nodes()), Some(Dimension::XYZ));
    assert_eq!(dimensions_of(network.edges()), Some(Dimension::XYZ));
    assert_eq!(
        Network::new(network.nodes().clone(), network.edges().clone()).problems(),
        Vec::<String>::new()
    );
}

#[test]
fn m_is_kept_on_edges_and_does_not_keep_lines_apart() {
    // two lines meet at (1, 0, 4), where one has the measure 10 and the other 0
    let first = [0.0, 0.0, 4.0, 0.0, 1.0, 0.0, 4.0, 10.0];
    let second = [1.0, 0.0, 4.0, 0.0, 1.0, 1.0, 4.0, 3.5];
    let given = lines(
        vec![wkb_line_with(3002, 4, &first), wkb_line_with(3002, 4, &second)],
        8,
    );
    let network = Network::from_lines(&given).unwrap();
    assert_eq!(
        unsigned(network.edges(), "to_id")[0],
        unsigned(network.edges(), "from_id")[1]
    );
    assert_eq!(network.nodes().num_rows(), 3);
    // nodes have Z and no M; edges keep every number
    assert_eq!(dimensions_of(network.nodes()), Some(Dimension::XYZ));
    assert_eq!(dimensions_of(network.edges()), Some(Dimension::XYZM));
    let written = network.edges().with_wkb_geometry().unwrap();
    assert_eq!(
        given.batches()[0].column(1).to_data(),
        written.batches()[0].column(4).to_data()
    );
    assert_eq!(
        Network::new(network.nodes().clone(), network.edges().clone()).problems(),
        Vec::<String>::new()
    );

    // with M alone, lines join on X and Y
    let flat = vec![
        wkb_line_with(2002, 3, &[0.0, 0.0, 0.0, 1.0, 0.0, 10.0]),
        wkb_line_with(2002, 3, &[1.0, 0.0, 0.0, 1.0, 1.0, 3.5]),
    ];
    let network = Network::from_lines(&lines(flat, 8)).unwrap();
    assert_eq!(network.nodes().num_rows(), 3);
    assert_eq!(dimensions_of(network.nodes()), Some(Dimension::XY));
    assert_eq!(dimensions_of(network.edges()), Some(Dimension::XYM));
}

#[test]
fn lines_of_mixed_dimensions_are_refused() {
    let shapes = vec![
        wkb_line(&[0.0, 0.0, 1.0, 0.0]),
        wkb_line_with(1002, 3, &[1.0, 0.0, 0.0, 2.0, 0.0, 5.0]),
        wkb_line_with(1002, 3, &[1.0, 0.0, f64::NAN, 2.0, 0.0, 5.0]),
    ];
    let error = Network::from_lines(&lines(shapes.clone(), 2)).unwrap_err();
    assert_eq!(
        error.problems,
        ["lines: 2 rows with XYZ coordinates where the first row has XY (1, 2)"]
    );
    // a Z that is not a number is refused like any other coordinate
    let error = Network::from_lines(&lines(shapes[1..].to_vec(), 2)).unwrap_err();
    assert_eq!(
        error.problems,
        ["lines: 1 row with a coordinate that is not finite (1)"]
    );

    // once the caller has removed Z, the same lines form a network
    let flat = vec![
        wkb_line(&[0.0, 0.0, 1.0, 0.0]),
        wkb_line(&[1.0, 0.0, 2.0, 0.0]),
        wkb_line(&[1.0, 0.0, 2.0, 0.0]),
    ];
    let network = Network::from_lines(&lines(flat, 2)).unwrap();
    assert_eq!(dimensions_of(network.edges()), Some(Dimension::XY));
    assert_eq!(network.nodes().num_rows(), 3);
}
