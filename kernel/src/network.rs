//! Topological node merging on immutable Arrow tables.
//!
//! A network has one point per node and one line per edge. The unsigned
//! topology IDs are separate from the columns carrying user attributes.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, FixedSizeListArray, Float64Array, LargeListArray, ListArray, StructArray, UInt64Array,
};
use arrow::buffer::{OffsetBuffer, ScalarBuffer};
use arrow::compute::concat_batches;
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use arrow::error::ArrowError;
use arrow::record_batch::{RecordBatch, RecordBatchReader};

use crate::geoarrow::{read_parts, Parts, Want};
use crate::measures::{extend_ends, group_index};
use crate::reduce::aggregate;

const ID: &str = "id";
const FROM: &str = "from_id";
const TO: &str = "to_id";
const GEOMETRY: &str = "geometry";

/// An Arrow table and its original batches, including the schema for empty streams.
#[derive(Clone, Debug)]
pub struct Table {
    schema: SchemaRef,
    batches: Vec<RecordBatch>,
}

impl Table {
    pub fn from_reader(reader: impl RecordBatchReader) -> Result<Self, ArrowError> {
        let schema = reader.schema();
        let batches = reader.collect::<Result<Vec<_>, _>>()?;
        Ok(Self { schema, batches })
    }

    pub fn from_batch(batch: RecordBatch) -> Self {
        Self {
            schema: batch.schema(),
            batches: vec![batch],
        }
    }

    pub fn into_batches(self) -> (SchemaRef, Vec<RecordBatch>) {
        (self.schema, self.batches)
    }

    pub fn concat(&self) -> Result<RecordBatch, ArrowError> {
        if let [batch] = self.batches.as_slice() {
            return Ok(batch.clone());
        }
        concat_batches(&self.schema, &self.batches)
    }

    fn project(&self, columns: &[usize]) -> Result<Self, ArrowError> {
        Ok(Self {
            schema: Arc::new(self.schema.project(columns)?),
            batches: self
                .batches
                .iter()
                .map(|batch| batch.project(columns))
                .collect::<Result<_, _>>()?,
        })
    }

    fn ids(&self, column: &str) -> Result<Vec<u64>, ArrowError> {
        let column = id_column(&self.schema, column)?;
        let mut all = Vec::with_capacity(self.batches.iter().map(RecordBatch::num_rows).sum());
        for batch in &self.batches {
            all.extend_from_slice(ids(batch, column)?.values());
        }
        Ok(all)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Position {
    First,
    Centroid,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Geometry {
    Move,
    Extend,
}

pub struct MergeOptions {
    pub tolerance: f64,
    pub position: Position,
    pub geometry: Geometry,
    pub rules: BTreeMap<String, String>,
    pub max_spread: Option<f64>,
    pub return_lineage: bool,
}

/// A table pair is treated as immutable throughout an operation.
pub struct Network {
    nodes: Table,
    edges: Table,
}

impl Network {
    pub fn new(nodes: Table, edges: Table) -> Self {
        Self { nodes, edges }
    }

    pub fn into_tables(self) -> (Table, Table) {
        (self.nodes, self.edges)
    }
}

pub struct Lineage {
    pub nodes: Table,
    pub edges: Table,
}

pub struct MergeResult {
    pub network: Network,
    pub lineage: Option<Lineage>,
}

/// Merge groups of nearby nodes, or groups connected by explicitly selected ID pairs.
///
/// A selected pair is applied as written regardless of its distance. The matching
/// tolerance applies to a spatial search only. Existing edge IDs survive, including
/// edges whose geometry becomes zero-length.
pub fn merge_nodes(
    network: &Network,
    pairs: Option<&Table>,
    options: &MergeOptions,
) -> Result<MergeResult, ArrowError> {
    let Network { nodes, edges } = network;
    if !options.tolerance.is_finite() || options.tolerance < 0.0 {
        return Err(invalid("tolerance must be finite and nonnegative"));
    }
    if options
        .max_spread
        .is_some_and(|value| !value.is_finite() || value < 0.0)
    {
        return Err(invalid("max_spread must be finite and nonnegative"));
    }

    let node_id_column = id_column(&nodes.schema, ID)?;
    let nodes_geometry = geometry_column(&nodes.schema, Want::Points)?;
    let edge_id = id_column(&edges.schema, ID)?;
    let from = id_column(&edges.schema, FROM)?;
    let to = id_column(&edges.schema, TO)?;
    let edges_geometry = geometry_column(&edges.schema, Want::Lines)?;
    let points = read_geometry(nodes, Want::Points)?;
    let original = nodes.ids(ID)?;
    if original.len() > u32::MAX as usize {
        return Err(invalid("node merging supports at most 2^32 - 1 nodes"));
    }
    let index: HashMap<u64, usize> = original.iter().copied().enumerate().map(|(i, id)| (id, i)).collect();
    if index.len() != original.len() {
        return Err(invalid("node IDs must be unique"));
    }
    let labels = match pairs {
        Some(pairs) => pair_components(pairs, &index)?,
        None => crate::points::point_components(&points.coords, options.tolerance),
    };
    let (group, first) = group_index(&labels);
    let keepers: Vec<usize> = first
        .iter()
        .enumerate()
        .filter_map(|(i, &keep)| keep.then_some(i))
        .collect();
    let same_nodes = keepers.len() == original.len();
    let (new_xy, merged_ids) = if same_nodes {
        (
            Cow::Borrowed(points.coords.as_slice()),
            Cow::Borrowed(original.as_slice()),
        )
    } else {
        let merged_ids = keepers.iter().map(|&row| original[row]).collect();
        (
            Cow::Owned(merged_points(&points.coords, &group, &keepers, options)?),
            Cow::Owned(merged_ids),
        )
    };

    let mut seen = HashSet::new();
    let mut edge_ids = Vec::new();
    let mut batches = Vec::with_capacity(edges.batches.len());
    for batch in &edges.batches {
        for &id in ids(batch, edge_id)?.values() {
            if !seen.insert(id) {
                return Err(invalid("edge IDs must be unique"));
            }
            if options.return_lineage {
                edge_ids.push(id);
            }
        }
        let lines = read_batch_geometry(batch, Want::Lines)?;
        let src = node_rows(ids(batch, from)?, &index)?;
        let dst = node_rows(ids(batch, to)?, &index)?;
        for (e, line) in lines.offsets.windows(2).enumerate() {
            if coordinates(&lines.coords, line[0] as usize) != coordinates(&points.coords, src[e])
                || coordinates(&lines.coords, line[1] as usize - 1) != coordinates(&points.coords, dst[e])
            {
                return Err(invalid("edge endpoints do not match the coordinates of their nodes"));
            }
        }
        if same_nodes {
            batches.push(batch.clone());
            continue;
        }
        let src: Vec<_> = src.iter().map(|&row| group[row]).collect();
        let dst: Vec<_> = dst.iter().map(|&row| group[row]).collect();
        let mut columns = batch.columns().to_vec();
        replace_ids(&mut columns[from], &src, &merged_ids);
        replace_ids(&mut columns[to], &dst, &merged_ids);
        let mut coords = lines.coords;
        let mut offsets = lines.offsets;
        let moved = offsets.windows(2).enumerate().any(|(e, line)| {
            coordinates(&coords, line[0] as usize) != coordinates(&new_xy, src[e] as usize)
                || coordinates(&coords, line[1] as usize - 1) != coordinates(&new_xy, dst[e] as usize)
        });
        if moved {
            match options.geometry {
                Geometry::Extend => (coords, offsets) = extend_ends(&coords, &offsets, &new_xy, &src, &dst),
                Geometry::Move => {
                    for (e, line) in offsets.windows(2).enumerate() {
                        let first = 2 * line[0] as usize;
                        let end = 2 * line[1] as usize;
                        coords[first..first + 2].copy_from_slice(coordinates(&new_xy, src[e] as usize));
                        coords[end - 2..end].copy_from_slice(coordinates(&new_xy, dst[e] as usize));
                    }
                }
            }
            columns[edges_geometry] = make_lines(coords, offsets, edges.schema.field(edges_geometry).data_type())?;
        }
        batches.push(RecordBatch::try_new(edges.schema.clone(), columns)?);
    }
    let node_lineage = options
        .return_lineage
        .then(|| group.iter().map(|&g| merged_ids[g as usize]).collect());
    let merged_nodes = if same_nodes && options.rules.is_empty() {
        nodes.clone()
    } else if same_nodes {
        // A type-changing reducer still affects singleton groups. Share
        // geometry and IDs across the original batches in that case.
        let mut batches = Vec::with_capacity(nodes.batches.len().max(1));
        let empty;
        let originals = if nodes.batches.is_empty() {
            empty = RecordBatch::new_empty(nodes.schema.clone());
            std::slice::from_ref(&empty)
        } else {
            &nodes.batches
        };
        let attrs = attribute_columns(&nodes.schema, node_id_column, nodes_geometry);
        for batch in originals {
            let groups: Vec<_> = (0..batch.num_rows() as i64).collect();
            let reduced = aggregate(&batch.project(&attrs)?, &groups, groups.len(), &options.rules)?;
            batches.push(node_batch(
                &nodes.schema,
                node_id_column,
                batch.column(node_id_column).clone(),
                nodes_geometry,
                batch.column(nodes_geometry).clone(),
                &reduced,
            )?);
        }
        Table {
            schema: batches[0].schema(),
            batches,
        }
    } else {
        let attrs = attribute_columns(&nodes.schema, node_id_column, nodes_geometry);
        let attributes = nodes.project(&attrs)?.concat()?;
        let attributes = aggregate(&attributes, &group, keepers.len(), &options.rules)?;
        let shape = make_points(new_xy.into_owned(), nodes.schema.field(nodes_geometry).data_type())?;
        let id = Arc::new(UInt64Array::from(merged_ids.into_owned()));
        Table::from_batch(node_batch(
            &nodes.schema,
            node_id_column,
            id,
            nodes_geometry,
            shape,
            &attributes,
        )?)
    };
    let lineage = if let Some(node_lineage) = node_lineage {
        Some(Lineage {
            nodes: lineage_table(node_lineage, original)?,
            edges: lineage_table(edge_ids.clone(), edge_ids)?,
        })
    } else {
        None
    };
    Ok(MergeResult {
        network: Network {
            nodes: merged_nodes,
            edges: Table {
                schema: edges.schema.clone(),
                batches,
            },
        },
        lineage,
    })
}

fn attribute_columns(schema: &Schema, id: usize, geometry: usize) -> Vec<usize> {
    (0..schema.fields().len())
        .filter(|&col| col != id && col != geometry)
        .collect()
}

fn node_batch(
    schema: &Schema,
    id_column: usize,
    id: ArrayRef,
    geometry_column: usize,
    geometry: ArrayRef,
    attributes: &RecordBatch,
) -> Result<RecordBatch, ArrowError> {
    let mut attribute = 0;
    let (fields, columns): (Vec<_>, Vec<_>) = schema
        .fields()
        .iter()
        .enumerate()
        .map(|(i, field)| {
            if i == id_column {
                (field.clone(), id.clone())
            } else if i == geometry_column {
                (field.clone(), geometry.clone())
            } else {
                let field = attributes.schema_ref().fields()[attribute].clone();
                let column = attributes.column(attribute).clone();
                attribute += 1;
                (field, column)
            }
        })
        .unzip();
    let schema = Arc::new(Schema::new_with_metadata(fields, schema.metadata().clone()));
    RecordBatch::try_new(schema, columns)
}

fn invalid(message: impl Into<String>) -> ArrowError {
    ArrowError::InvalidArgumentError(message.into())
}

fn column_index(schema: &Schema, name: &str) -> Result<usize, ArrowError> {
    let mut indices = schema
        .fields()
        .iter()
        .enumerate()
        .filter_map(|(i, field)| (field.name() == name).then_some(i));
    let index = indices
        .next()
        .ok_or_else(|| invalid(format!("missing column '{name}'")))?;
    if indices.next().is_some() {
        return Err(invalid(format!("column '{name}' must be unique")));
    }
    Ok(index)
}

fn id_column(schema: &Schema, name: &str) -> Result<usize, ArrowError> {
    let index = column_index(schema, name)?;
    if schema.field(index).data_type() != &DataType::UInt64 {
        return Err(invalid(format!("column '{name}' must contain uint64 IDs")));
    }
    Ok(index)
}

fn geometry_column(schema: &Schema, want: Want) -> Result<usize, ArrowError> {
    let index = column_index(schema, GEOMETRY)?;
    let geometry = schema.field(index).data_type();
    let vertices = match (want, geometry) {
        (Want::Points, geometry) => geometry,
        (Want::Lines, DataType::List(field) | DataType::LargeList(field)) => field.data_type(),
        _ => return Err(invalid("expected native GeoArrow lines")),
    };
    if !is_point_type(vertices) {
        return Err(invalid("expected native two-dimensional GeoArrow coordinates"));
    }
    Ok(index)
}

fn is_point_type(data_type: &DataType) -> bool {
    match data_type {
        DataType::FixedSizeList(field, 2) => field.data_type() == &DataType::Float64,
        DataType::Struct(fields) if fields.len() == 2 => {
            fields[0].name() == "x"
                && fields[1].name() == "y"
                && fields.iter().all(|field| field.data_type() == &DataType::Float64)
        }
        _ => false,
    }
}

fn ids(batch: &RecordBatch, column: usize) -> Result<&UInt64Array, ArrowError> {
    batch
        .column(column)
        .as_any()
        .downcast_ref::<UInt64Array>()
        .filter(|array| array.null_count() == 0)
        .ok_or_else(|| {
            invalid(format!(
                "column '{}' must contain non-null uint64 IDs",
                batch.schema_ref().field(column).name()
            ))
        })
}

fn node_rows(ids: &UInt64Array, index: &HashMap<u64, usize>) -> Result<Vec<usize>, ArrowError> {
    ids.values()
        .iter()
        .map(|id| {
            index
                .get(id)
                .copied()
                .ok_or_else(|| invalid(format!("unknown node ID {id}")))
        })
        .collect()
}

fn pair_components(pairs: &Table, index: &HashMap<u64, usize>) -> Result<Vec<i64>, ArrowError> {
    let a = id_column(&pairs.schema, "node_a")?;
    let b = id_column(&pairs.schema, "node_b")?;
    let mut parent: Vec<u32> = (0..index.len() as u32).collect();
    for batch in &pairs.batches {
        let a: Vec<_> = node_rows(ids(batch, a)?, index)?
            .into_iter()
            .map(|i| i as i64)
            .collect();
        let b: Vec<_> = node_rows(ids(batch, b)?, index)?
            .into_iter()
            .map(|i| i as i64)
            .collect();
        crate::components::link(&mut parent, &a, &b);
    }
    crate::components::settle(&mut parent);
    Ok(parent.into_iter().map(i64::from).collect())
}

fn read_geometry(table: &Table, want: Want) -> Result<Parts, ArrowError> {
    let parts = read_parts(
        table.batches.iter().cloned().map(Ok),
        &table.schema,
        Some(GEOMETRY),
        want,
    )
    .map_err(invalid)?;
    if !parts.invalid.is_empty() || parts.row.len() != parts.rows as usize {
        return Err(invalid("expected one finite point or line per row in the network"));
    }
    Ok(parts)
}

fn read_batch_geometry(batch: &RecordBatch, want: Want) -> Result<Parts, ArrowError> {
    read_geometry(&Table::from_batch(batch.clone()), want)
}

fn coordinates(xy: &[f64], row: usize) -> &[f64] {
    &xy[2 * row..2 * row + 2]
}

fn merged_points(xy: &[f64], group: &[i64], keepers: &[usize], options: &MergeOptions) -> Result<Vec<f64>, ArrowError> {
    let mut merged: Vec<_> = keepers
        .iter()
        .flat_map(|&row| coordinates(xy, row).iter().copied())
        .collect();
    if options.position == Position::Centroid {
        merged.fill(0.0);
        let mut counts = vec![0; keepers.len()];
        for (point, &index) in xy.chunks_exact(2).zip(group) {
            let index = index as usize;
            counts[index] += 1;
            merged[2 * index] += point[0];
            merged[2 * index + 1] += point[1];
        }
        for (i, count) in counts.into_iter().enumerate() {
            merged[2 * i] /= count as f64;
            merged[2 * i + 1] /= count as f64;
        }
    }
    if merged.iter().any(|coordinate| !coordinate.is_finite()) {
        return Err(invalid("merged node coordinates must be finite"));
    }
    if let Some(max_spread) = options.max_spread {
        let spread = xy
            .chunks_exact(2)
            .zip(group)
            .map(|(point, &i)| {
                let center = coordinates(&merged, i as usize);
                (point[0] - center[0]).hypot(point[1] - center[1])
            })
            .fold(0.0, f64::max);
        if spread > max_spread {
            return Err(invalid(format!(
                "merging would move a node {spread}, more than max_spread={max_spread}"
            )));
        }
    }
    Ok(merged)
}

fn replace_ids(column: &mut ArrayRef, groups: &[i64], keepers: &[u64]) {
    let ids = column.as_any().downcast_ref::<UInt64Array>().unwrap();
    let new_ids = groups.iter().map(|&group| keepers[group as usize]);
    if new_ids.clone().zip(ids.values()).any(|(new, &old)| new != old) {
        *column = Arc::new(UInt64Array::from_iter_values(new_ids));
    }
}

fn make_points(xy: Vec<f64>, data_type: &DataType) -> Result<ArrayRef, ArrowError> {
    match data_type {
        DataType::FixedSizeList(field, 2) => Ok(Arc::new(FixedSizeListArray::try_new(
            field.clone(),
            2,
            Arc::new(Float64Array::from(xy)),
            None,
        )?)),
        DataType::Struct(fields) => {
            let x = Float64Array::from_iter_values(xy.iter().step_by(2).copied());
            let y = Float64Array::from_iter_values(xy.into_iter().skip(1).step_by(2));
            Ok(Arc::new(StructArray::try_new(
                fields.clone(),
                vec![Arc::new(x), Arc::new(y)],
                None,
            )?))
        }
        _ => Err(invalid("expected native two-dimensional GeoArrow coordinates")),
    }
}

fn make_lines(xy: Vec<f64>, offsets: Vec<i64>, data_type: &DataType) -> Result<ArrayRef, ArrowError> {
    match data_type {
        DataType::List(field) => {
            let coordinates = make_points(xy, field.data_type())?;
            let offsets = offsets
                .into_iter()
                .map(i32::try_from)
                .collect::<Result<Vec<_>, _>>()
                .map_err(|_| invalid("line coordinates exceed 32-bit GeoArrow offsets"))?;
            let offsets = OffsetBuffer::new(ScalarBuffer::from(offsets));
            Ok(Arc::new(ListArray::try_new(field.clone(), offsets, coordinates, None)?))
        }
        DataType::LargeList(field) => {
            let coordinates = make_points(xy, field.data_type())?;
            let offsets = OffsetBuffer::new(ScalarBuffer::from(offsets));
            Ok(Arc::new(LargeListArray::try_new(
                field.clone(),
                offsets,
                coordinates,
                None,
            )?))
        }
        _ => Err(invalid("expected native GeoArrow lines")),
    }
}

fn lineage_table(ids: Vec<u64>, parents: Vec<u64>) -> Result<Table, ArrowError> {
    let schema = Arc::new(Schema::new(vec![
        Field::new(ID, DataType::UInt64, false),
        Field::new("parent_id", DataType::UInt64, false),
    ]));
    Ok(Table::from_batch(RecordBatch::try_new(
        schema,
        vec![Arc::new(UInt64Array::from(ids)), Arc::new(UInt64Array::from(parents))],
    )?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{StringArray, UInt64Array};

    fn network() -> Network {
        let point_type = DataType::FixedSizeList(Arc::new(Field::new("xy", DataType::Float64, false)), 2);
        let line_type = DataType::List(Arc::new(Field::new("vertices", point_type.clone(), false)));
        let geometry = |kind, name| {
            let metadata = HashMap::from([("ARROW:extension:name".into(), name)]);
            Field::new(GEOMETRY, kind, false).with_metadata(metadata)
        };
        let nodes = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new(ID, DataType::UInt64, false),
                Field::new("asset", DataType::Utf8, true),
                geometry(point_type.clone(), "geoarrow.point".into()),
            ])),
            vec![
                Arc::new(UInt64Array::from(vec![42, 7, 99])),
                Arc::new(StringArray::from(vec![None, Some("P-42"), Some("unmatched")])),
                make_points(vec![0., 0., 10., 0., 100., 0.], &point_type).unwrap(),
            ],
        )
        .unwrap();
        let edges = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new(ID, DataType::UInt64, false),
                Field::new(FROM, DataType::UInt64, false),
                Field::new(TO, DataType::UInt64, false),
                geometry(line_type.clone(), "geoarrow.linestring".into()),
            ])),
            vec![
                Arc::new(UInt64Array::from(vec![14, 38])),
                Arc::new(UInt64Array::from(vec![42, 99])),
                Arc::new(UInt64Array::from(vec![7, 99])),
                make_lines(
                    vec![0., 0., 10., 0., 100., 0., 101., 1., 100., 0.],
                    vec![0, 2, 5],
                    &line_type,
                )
                .unwrap(),
            ],
        )
        .unwrap();
        let schema = edges.schema();
        // Two batches let the edit share the unchanged, disjoint edge geometry.
        let edges = Table {
            schema,
            batches: vec![edges.slice(0, 1), edges.slice(1, 1)],
        };
        Network::new(Table::from_batch(nodes), edges)
    }

    fn options() -> MergeOptions {
        MergeOptions {
            tolerance: 0.0,
            position: Position::Centroid,
            geometry: Geometry::Move,
            rules: BTreeMap::new(),
            max_spread: None,
            return_lineage: true,
        }
    }

    fn pair(a: u64, b: u64) -> Table {
        let schema = Schema::new(vec![
            Field::new("node_a", DataType::UInt64, false),
            Field::new("node_b", DataType::UInt64, false),
        ]);
        Table::from_batch(
            RecordBatch::try_new(
                Arc::new(schema),
                vec![
                    Arc::new(UInt64Array::from(vec![a])),
                    Arc::new(UInt64Array::from(vec![b])),
                ],
            )
            .unwrap(),
        )
    }

    #[test]
    fn selected_pairs_build_topology_and_lineage_without_repeating_the_search() {
        let input = network();
        let output = merge_nodes(&input, Some(&pair(42, 7)), &options()).unwrap();
        assert_eq!(output.network.nodes.ids(ID).unwrap(), [42, 99]);
        assert_eq!(output.network.edges.ids(ID).unwrap(), [14, 38]);
        assert_eq!(output.network.edges.ids(FROM).unwrap(), [42, 99]);
        assert_eq!(output.network.edges.ids(TO).unwrap(), [42, 99]);
        assert_eq!(
            read_geometry(&output.network.edges, Want::Lines).unwrap().coords[..4],
            [5., 0., 5., 0.]
        );
        assert!(Arc::ptr_eq(
            input.edges.batches[1].column(3),
            output.network.edges.batches[1].column(3)
        ));
        assert_eq!(input.edges.ids(TO).unwrap(), [7, 99]);

        let attrs = output.network.nodes.concat().unwrap();
        let attrs = attrs.column(1).as_any().downcast_ref::<StringArray>().unwrap();
        assert_eq!(attrs.iter().collect::<Vec<_>>(), [Some("P-42"), Some("unmatched")]);
        let lineage = output.lineage.unwrap();
        assert_eq!(lineage.nodes.ids(ID).unwrap(), [42, 42, 99]);
        assert_eq!(lineage.nodes.ids("parent_id").unwrap(), [42, 7, 99]);
        assert_eq!(lineage.edges.ids(ID).unwrap(), [14, 38]);
    }

    #[test]
    fn default_no_op_shares_geometry_and_other_buffers() {
        let input = network();
        let output = merge_nodes(&input, None, &options()).unwrap().network;
        for (before, after) in [(&input.nodes, &output.nodes), (&input.edges, &output.edges)] {
            for (b, a) in before.batches.iter().zip(&after.batches) {
                for (b, a) in b.columns().iter().zip(a.columns()) {
                    assert!(Arc::ptr_eq(b, a));
                }
            }
        }
    }

    #[test]
    fn selected_pairs_validate_unknown_ids_and_spread() {
        let input = network();
        assert!(merge_nodes(&input, Some(&pair(42, 77)), &options())
            .err()
            .unwrap()
            .to_string()
            .contains("unknown node ID 77"));
        let limited = MergeOptions {
            max_spread: Some(4.0),
            ..options()
        };
        assert!(merge_nodes(&input, Some(&pair(42, 7)), &limited)
            .err()
            .unwrap()
            .to_string()
            .contains("max_spread"));
        let extended = MergeOptions {
            geometry: Geometry::Extend,
            ..options()
        };
        let output = merge_nodes(&input, Some(&pair(42, 7)), &extended).unwrap().network;
        assert_eq!(
            read_geometry(&output.edges, Want::Lines).unwrap().coords[..8],
            [5., 0., 0., 0., 10., 0., 5., 0.]
        );
    }
}
