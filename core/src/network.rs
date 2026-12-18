//! The network: a table of nodes and a table of edges.

use std::fmt;
use std::sync::Arc;

use arrow::datatypes::{Schema, SchemaRef};
use arrow::record_batch::RecordBatch;

use crate::geometry::{self, Encoding};
use crate::report::Report;
use crate::{construct, strict};

/// An Arrow table: a schema and the record batches that hold its rows.
///
/// The batches are shared, so a table is cheap to clone.
#[derive(Debug, Clone)]
pub struct Table {
    schema: SchemaRef,
    batches: Vec<RecordBatch>,
    geometry: Option<usize>,
}

impl Table {
    /// A table from batches that all have `schema`.
    ///
    /// `geometry` names the geometry column. Without it, the geometry column
    /// is the first with a GeoArrow extension name, or else a column named
    /// `geometry`. A table need not have one.
    pub fn try_new(
        schema: SchemaRef,
        batches: Vec<RecordBatch>,
        geometry: Option<&str>,
    ) -> Result<Self, String> {
        if let Some(batch) = batches.iter().find(|batch| batch.schema() != schema) {
            return Err(format!(
                "a batch has schema {} where {} is expected",
                batch.schema(),
                schema
            ));
        }
        let geometry = geometry::find(&schema, geometry)?;
        Ok(Self {
            schema,
            batches,
            geometry,
        })
    }

    /// A table with no columns and no rows.
    pub fn empty() -> Self {
        Self {
            schema: Arc::new(Schema::empty()),
            batches: Vec::new(),
            geometry: None,
        }
    }

    pub(crate) fn from_parts(schema: SchemaRef, batches: Vec<RecordBatch>, geometry: Option<usize>) -> Self {
        Self {
            schema,
            batches,
            geometry,
        }
    }

    pub fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    pub fn batches(&self) -> &[RecordBatch] {
        &self.batches
    }

    pub fn num_rows(&self) -> usize {
        self.batches.iter().map(RecordBatch::num_rows).sum()
    }

    /// The position of the geometry column, if the table has one.
    pub fn geometry(&self) -> Option<usize> {
        self.geometry
    }

    /// The name of the geometry column, if the table has one.
    pub fn geometry_name(&self) -> Option<&str> {
        self.geometry
            .map(|index| self.schema.field(index).name().as_str())
    }

    /// This table with Z, M or both removed from its geometry column.
    ///
    /// A WKB column may hold any kind of geometry. A GeoArrow column must
    /// hold points or lines. A table without a geometry column is returned as
    /// it is.
    pub fn without_dimensions(&self, z: bool, m: bool) -> Result<Table, String> {
        let Some(index) = self.geometry else {
            return Ok(self.clone());
        };
        let field = self.schema.field(index);
        let mut reduced = Vec::with_capacity(self.batches.len());
        let mut reduced_field = None;
        for batch in &self.batches {
            let (array, field) = geometry::without_dimensions(batch.column(index).as_ref(), field, z, m)?;
            reduced.push(array);
            reduced_field = Some(field);
        }
        let Some(reduced_field) = reduced_field else {
            return Ok(self.clone());
        };
        let mut fields: Vec<_> = self.schema.fields().iter().cloned().collect();
        fields[index] = Arc::new(reduced_field);
        let schema = Arc::new(Schema::new_with_metadata(fields, self.schema.metadata().clone()));
        let mut batches = Vec::with_capacity(self.batches.len());
        for (batch, array) in self.batches.iter().zip(reduced) {
            let mut columns = batch.columns().to_vec();
            columns[index] = array;
            batches.push(RecordBatch::try_new(schema.clone(), columns).map_err(|e| e.to_string())?);
        }
        Ok(Table {
            schema,
            batches,
            geometry: self.geometry,
        })
    }

    /// This table with a strict point or line geometry column written as WKB.
    /// A table with any other geometry column, or none, is returned as it is.
    pub fn with_wkb_geometry(&self) -> Result<Table, String> {
        let Some(index) = self.geometry else {
            return Ok(self.clone());
        };
        let field = self.schema.field(index);
        let encoding = match geometry::encoding(field) {
            Some(encoding @ (Encoding::Point | Encoding::LineString)) => encoding,
            _ => return Ok(self.clone()),
        };
        let mut fields: Vec<_> = self.schema.fields().iter().cloned().collect();
        fields[index] = Arc::new(geometry::wkb_field(field));
        let schema = Arc::new(Schema::new_with_metadata(fields, self.schema.metadata().clone()));
        let mut batches = Vec::with_capacity(self.batches.len());
        for batch in &self.batches {
            let mut columns = batch.columns().to_vec();
            columns[index] = Arc::new(geometry::to_wkb(columns[index].as_ref(), &encoding)?);
            batches.push(RecordBatch::try_new(schema.clone(), columns).map_err(|e| e.to_string())?);
        }
        Ok(Table {
            schema,
            batches,
            geometry: self.geometry,
        })
    }
}

/// The problems that stop a network from being strict.
#[derive(Debug, Clone, PartialEq)]
pub struct NotStrict {
    pub problems: Vec<String>,
}

impl fmt::Display for NotStrict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "the network is not strict:")?;
        for problem in &self.problems {
            write!(f, "\n- {problem}")?;
        }
        Ok(())
    }
}

impl std::error::Error for NotStrict {}

/// The problems that stop a table of lines from becoming a network.
#[derive(Debug, Clone, PartialEq)]
pub struct InvalidLines {
    pub problems: Vec<String>,
}

impl fmt::Display for InvalidLines {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "the lines cannot form a network:")?;
        for problem in &self.problems {
            write!(f, "\n- {problem}")?;
        }
        Ok(())
    }
}

impl std::error::Error for InvalidLines {}

/// A network of nodes and edges. It is immutable, and cheap to clone.
///
/// A network is loose when it is created: the tables are stored as given and
/// nothing is checked. A strict network satisfies these invariants:
///
/// - Node `id` values are unique, and edge `id` values are unique. They are
///   unsigned 64-bit integers.
/// - The `from_id` and `to_id` of every edge are the `id` of a node.
/// - Each node is a point. Each edge is a line that starts exactly at the
///   point of its `from_id` node and ends exactly at the point of its `to_id`
///   node.
/// - Coordinates are finite XY values.
/// - Both tables have the same coordinate reference system.
#[derive(Debug, Clone)]
pub struct Network {
    nodes: Table,
    edges: Table,
    strict: bool,
}

impl Network {
    /// A loose network that stores the tables as given.
    pub fn new(nodes: Table, edges: Table) -> Self {
        Self {
            nodes,
            edges,
            strict: false,
        }
    }

    /// A strict network with one edge for each line, in the order given.
    ///
    /// A node is made at each place where a line starts or ends. Lines join
    /// where those places are exactly equal. Nothing else joins them: lines
    /// that cross, or that meet at a vertex along the way, stay apart.
    ///
    /// The `id` of an edge is the row number of its line. Node `id` values
    /// are unique, and are the same whenever the same lines are given, but
    /// their order is not otherwise defined. Every column of the lines is
    /// kept on the edges. The nodes have the geometry column name and
    /// coordinate reference system of the lines.
    ///
    /// No coordinate changes. The lines are refused, with every problem
    /// found, if a row is not a line of at least two vertices with finite XY
    /// coordinates, or if a column is already named `id`, `from_id` or
    /// `to_id`. [`Network::line_problems`] gives the row of each problem.
    pub fn from_lines(lines: &Table) -> Result<Network, InvalidLines> {
        let mut report = Report::summary();
        match construct::from_lines(lines, &mut report) {
            Some((nodes, edges)) => Ok(Network {
                nodes,
                edges,
                strict: true,
            }),
            None => Err(InvalidLines {
                problems: report.messages(),
            }),
        }
    }

    /// Every problem that stops [`Network::from_lines`] from taking these
    /// lines, as a table.
    ///
    /// The table has a row for each problem, with the columns `table`, which
    /// is always `lines`, `row`, the number of the row of the lines, and
    /// `problem`. A problem with the whole table has a null `row`. The table
    /// is empty if the lines can form a network.
    pub fn line_problems(lines: &Table) -> Table {
        let mut report = Report::every_row();
        construct::from_lines(lines, &mut report);
        report.table()
    }

    pub fn nodes(&self) -> &Table {
        &self.nodes
    }

    pub fn edges(&self) -> &Table {
        &self.edges
    }

    pub fn is_strict(&self) -> bool {
        self.strict
    }

    /// A loose network with these nodes and the edges of this network.
    pub fn with_nodes(&self, nodes: Table) -> Self {
        Self::new(nodes, self.edges.clone())
    }

    /// A loose network with these edges and the nodes of this network.
    pub fn with_edges(&self, edges: Table) -> Self {
        Self::new(self.nodes.clone(), edges)
    }

    /// Check the invariants and return a strict network with the same nodes
    /// and edges, or every problem found.
    ///
    /// No value changes. The geometry columns of the strict network are
    /// GeoArrow points and lines with interleaved XY coordinates, whatever
    /// their encoding was.
    pub fn to_strict(&self) -> Result<Network, NotStrict> {
        if self.strict {
            return Ok(self.clone());
        }
        let mut report = Report::summary();
        match strict::check(&self.nodes, &self.edges, &mut report) {
            Some((nodes, edges)) => Ok(Network {
                nodes,
                edges,
                strict: true,
            }),
            None => Err(NotStrict {
                problems: report.messages(),
            }),
        }
    }

    /// The problems that stop this network from being strict, one message
    /// for each kind of problem. A strict network has none.
    pub fn problems(&self) -> Vec<String> {
        self.to_strict()
            .err()
            .map(|error| error.problems)
            .unwrap_or_default()
    }

    /// Every problem that stops this network from being strict, as a table.
    ///
    /// The table has a row for each problem, with the columns `table`
    /// (`nodes` or `edges`), `row`, the number of the row in that table, and
    /// `problem`. A problem with a whole table has a null `row`, and a
    /// problem with the network has a null `table` as well. A strict network
    /// gives an empty table.
    pub fn problem_rows(&self) -> Table {
        let mut report = Report::every_row();
        if !self.strict {
            strict::check(&self.nodes, &self.edges, &mut report);
        }
        report.table()
    }
}
