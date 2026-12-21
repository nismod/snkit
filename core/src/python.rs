//! The Python extension module, `snkit._core`.
//!
//! Tables cross the boundary as Arrow C streams, so nothing here depends on a
//! particular Arrow library in Python.

use std::ffi::CStr;

use arrow::array::{Array, ArrayRef, UInt64Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::ffi_stream::{FFI_ArrowArrayStream, RecordBatchStreamReader};
use arrow::record_batch::{RecordBatch, RecordBatchIterator, RecordBatchReader};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyCapsule;
use std::sync::Arc;

use crate::network::Network;
use crate::problems::Problems;
use crate::table::Table;

const STREAM: &CStr = c"arrow_array_stream";

/// Read a table from an object with an `__arrow_c_stream__` method.
fn table_from(source: &Bound<'_, PyAny>) -> PyResult<Table> {
    if !source.hasattr("__arrow_c_stream__")? {
        return Err(PyTypeError::new_err(
            "expected an Arrow table: an object with __arrow_c_stream__",
        ));
    }
    let capsule = source.call_method0("__arrow_c_stream__")?;
    let capsule = capsule.cast::<PyCapsule>()?;
    let pointer = capsule.pointer_checked(Some(STREAM))?;
    // SAFETY: a capsule of this name holds an ArrowArrayStream, by the Arrow
    // PyCapsule interface. Reading it moves the stream out and leaves a
    // released stream behind for the capsule to drop.
    let reader =
        unsafe { RecordBatchStreamReader::from_raw(pointer.as_ptr().cast::<FFI_ArrowArrayStream>()) };
    let reader = reader.map_err(|error| PyValueError::new_err(error.to_string()))?;
    let schema = reader.schema();
    let batches: Result<Vec<RecordBatch>, _> = reader.collect();
    let batches = batches.map_err(|error| PyValueError::new_err(error.to_string()))?;
    Table::try_new(schema, batches).map_err(PyValueError::new_err)
}

/// Hand a table to Python as an Arrow C stream capsule.
fn stream<'py>(py: Python<'py>, table: &Table) -> PyResult<Bound<'py, PyCapsule>> {
    let batches = table.batches().to_vec().into_iter().map(Ok);
    let reader = RecordBatchIterator::new(batches, table.schema().clone());
    let stream = FFI_ArrowArrayStream::new(Box::new(reader));
    PyCapsule::new_with_value(py, stream, STREAM)
}

fn refused(problems: Problems) -> PyErr {
    PyValueError::new_err(problems.to_string())
}

/// The table of the problems of a result, which is empty if there are none.
fn problems_of<'py, T>(
    py: Python<'py>,
    result: Result<T, Problems>,
    heading: &'static str,
) -> PyResult<Bound<'py, PyCapsule>> {
    let problems = result.err().unwrap_or_else(|| Problems::new(heading));
    stream(py, &problems.table())
}

/// A network of nodes and edges that form a consistent topology.
#[pyclass(name = "Network", module = "snkit._core", frozen)]
struct PyNetwork {
    inner: Network,
}

#[pymethods]
impl PyNetwork {
    /// Check that tables of nodes and edges form a network. Raises ValueError with every problem found.
    #[new]
    #[pyo3(signature = (nodes, edges, directed=false))]
    fn new(
        py: Python<'_>,
        nodes: &Bound<'_, PyAny>,
        edges: &Bound<'_, PyAny>,
        directed: bool,
    ) -> PyResult<Self> {
        let (nodes, edges) = (table_from(nodes)?, table_from(edges)?);
        let inner = py
            .detach(|| Network::from_tables(&nodes, &edges))
            .map_err(refused)?;
        Ok(Self {
            inner: inner.with_directed(directed),
        })
    }

    /// Every problem that stops tables of nodes and edges from forming a network, as an Arrow C stream capsule.
    #[staticmethod]
    fn problems<'py>(
        py: Python<'py>,
        nodes: &Bound<'py, PyAny>,
        edges: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyCapsule>> {
        let (nodes, edges) = (table_from(nodes)?, table_from(edges)?);
        let checked = py.detach(|| Network::from_tables(&nodes, &edges));
        problems_of(py, checked, "the network is not strict")
    }

    /// A network from nodes and edges whose ids may be of any type. Raises ValueError with every problem found.
    #[staticmethod]
    #[pyo3(signature = (nodes, edges, directed=false))]
    fn from_topology(
        py: Python<'_>,
        nodes: &Bound<'_, PyAny>,
        edges: &Bound<'_, PyAny>,
        directed: bool,
    ) -> PyResult<Self> {
        let (nodes, edges) = (table_from(nodes)?, table_from(edges)?);
        let inner = py
            .detach(|| Network::from_topology(&nodes, &edges))
            .map_err(refused)?;
        Ok(Self {
            inner: inner.with_directed(directed),
        })
    }

    /// Every problem that stops nodes and edges with ids of any type from forming a network,
    /// as an Arrow C stream capsule.
    #[staticmethod]
    fn topology_problems<'py>(
        py: Python<'py>,
        nodes: &Bound<'py, PyAny>,
        edges: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyCapsule>> {
        let (nodes, edges) = (table_from(nodes)?, table_from(edges)?);
        let made = py.detach(|| Network::from_topology(&nodes, &edges));
        problems_of(py, made, "the tables cannot form a network")
    }

    /// A network with an edge for each line and a node where lines start or end.
    /// Raises ValueError with every problem found.
    #[staticmethod]
    #[pyo3(signature = (lines, directed=false))]
    fn from_lines(py: Python<'_>, lines: &Bound<'_, PyAny>, directed: bool) -> PyResult<Self> {
        let lines = table_from(lines)?;
        let inner = py.detach(|| Network::from_lines(&lines)).map_err(refused)?;
        Ok(Self {
            inner: inner.with_directed(directed),
        })
    }

    /// Every problem that stops lines from forming a network, as an Arrow C stream capsule.
    #[staticmethod]
    fn line_problems<'py>(py: Python<'py>, lines: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyCapsule>> {
        let lines = table_from(lines)?;
        let made = py.detach(|| Network::from_lines(&lines));
        problems_of(py, made, "the lines cannot form a network")
    }

    /// The nodes as an Arrow C stream capsule. With `wkb`, the geometry is written as WKB.
    #[pyo3(signature = (wkb=false))]
    fn nodes<'py>(&self, py: Python<'py>, wkb: bool) -> PyResult<Bound<'py, PyCapsule>> {
        let table = py
            .detach(|| self.inner.nodes(wkb))
            .map_err(PyValueError::new_err)?;
        stream(py, &table)
    }

    /// The edges as an Arrow C stream capsule. With `wkb`, the geometry is written as WKB.
    #[pyo3(signature = (wkb=false))]
    fn edges<'py>(&self, py: Python<'py>, wkb: bool) -> PyResult<Bound<'py, PyCapsule>> {
        let table = py
            .detach(|| self.inner.edges(wkb))
            .map_err(PyValueError::new_err)?;
        stream(py, &table)
    }

    /// Whether the edges have a direction.
    #[getter]
    fn directed(&self) -> bool {
        self.inner.directed()
    }

    /// The coordinate reference system, as JSON, or None.
    #[getter]
    fn crs(&self) -> Option<String> {
        self.inner.crs()
    }

    #[getter]
    fn nodes_geometry(&self) -> &str {
        self.inner.nodes_geometry()
    }

    #[getter]
    fn edges_geometry(&self) -> &str {
        self.inner.edges_geometry()
    }

    #[getter]
    fn num_nodes(&self) -> usize {
        self.inner.num_nodes()
    }

    #[getter]
    fn num_edges(&self) -> usize {
        self.inner.num_edges()
    }

    /// The vertices along edges that are shared with other vertices, as an Arrow C stream capsule.
    fn shared_vertices<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyCapsule>> {
        let table = py.detach(|| self.inner.shared_vertices());
        stream(py, &table)
    }

    /// Split edges at the vertices listed. Raises ValueError with every problem found.
    fn split_edges_at_vertices(&self, py: Python<'_>, splits: &Bound<'_, PyAny>) -> PyResult<Self> {
        let splits = table_from(splits)?;
        let inner = py
            .detach(|| self.inner.split_edges_at_vertices(&splits))
            .map_err(refused)?;
        Ok(Self { inner })
    }

    /// Every problem that stops these splits from being applied, as an Arrow C stream capsule.
    fn split_problems<'py>(
        &self,
        py: Python<'py>,
        splits: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyCapsule>> {
        let splits = table_from(splits)?;
        let split = py.detach(|| self.inner.split_edges_at_vertices(&splits));
        problems_of(py, split, "the splits cannot be applied")
    }

    /// Label the connected component of each node and edge in a column of both tables.
    /// Raises ValueError if the column cannot be written.
    fn label_components(&self, py: Python<'_>, column: &str) -> PyResult<Self> {
        let inner = py
            .detach(|| self.inner.label_components(column))
            .map_err(refused)?;
        Ok(Self { inner })
    }

    /// The chains of edges that can each merge into one edge, as an Arrow C stream capsule.
    fn through_nodes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyCapsule>> {
        let table = py.detach(|| self.inner.through_nodes());
        stream(py, &table)
    }

    /// Merge each chain of edges listed into one edge, reducing each attribute by the rule
    /// paired with its name. Raises ValueError with every problem found.
    fn merge_edges_through_nodes(
        &self,
        py: Python<'_>,
        chains: &Bound<'_, PyAny>,
        reducers: Vec<(String, String)>,
    ) -> PyResult<Self> {
        let chains = table_from(chains)?;
        let inner = py
            .detach(|| self.inner.merge_edges_through_nodes(&chains, &reducers))
            .map_err(refused)?;
        Ok(Self { inner })
    }

    /// Every problem that stops these chains from being merged, as an Arrow C stream capsule.
    fn merge_edges_problems<'py>(
        &self,
        py: Python<'py>,
        chains: &Bound<'py, PyAny>,
        reducers: Vec<(String, String)>,
    ) -> PyResult<Bound<'py, PyCapsule>> {
        let chains = table_from(chains)?;
        let merged = py.detach(|| self.inner.merge_edges_through_nodes(&chains, &reducers));
        problems_of(py, merged, "the edges cannot be merged")
    }

    /// The groups of nodes within a tolerance of one another, as an Arrow C stream capsule.
    /// Raises ValueError if the search is refused.
    fn near_nodes<'py>(
        &self,
        py: Python<'py>,
        tolerance: f64,
        geographic: bool,
    ) -> PyResult<Bound<'py, PyCapsule>> {
        let table = py
            .detach(|| self.inner.near_nodes(tolerance, geographic))
            .map_err(refused)?;
        stream(py, &table)
    }

    /// Merge each group of nodes listed into one node. Raises ValueError with every problem found.
    fn merge_nodes(
        &self,
        py: Python<'_>,
        groups: &Bound<'_, PyAny>,
        tolerance: f64,
        reducers: Vec<(String, String)>,
    ) -> PyResult<Self> {
        let groups = table_from(groups)?;
        let inner = py
            .detach(|| self.inner.merge_nodes(&groups, tolerance, &reducers))
            .map_err(refused)?;
        Ok(Self { inner })
    }

    /// Every problem that stops these groups from being merged, as an Arrow C stream capsule.
    fn merge_nodes_problems<'py>(
        &self,
        py: Python<'py>,
        groups: &Bound<'py, PyAny>,
        tolerance: f64,
        reducers: Vec<(String, String)>,
    ) -> PyResult<Bound<'py, PyCapsule>> {
        let groups = table_from(groups)?;
        let merged = py.detach(|| self.inner.merge_nodes(&groups, tolerance, &reducers));
        problems_of(py, merged, "the nodes cannot be merged")
    }

    /// Add points to the network as nodes. Raises ValueError with every problem found.
    fn add_nodes(&self, py: Python<'_>, points: &Bound<'_, PyAny>) -> PyResult<Self> {
        let points = table_from(points)?;
        let inner = py.detach(|| self.inner.add_nodes(&points)).map_err(refused)?;
        Ok(Self { inner })
    }

    /// Every problem that stops these points from being added, as an Arrow C stream capsule.
    fn add_nodes_problems<'py>(
        &self,
        py: Python<'py>,
        points: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyCapsule>> {
        let points = table_from(points)?;
        let added = py.detach(|| self.inner.add_nodes(&points));
        problems_of(py, added, "the points cannot be added as nodes")
    }

    /// Add vertices along the lines of edges. Raises ValueError with every problem found.
    fn add_vertices(&self, py: Python<'_>, vertices: &Bound<'_, PyAny>) -> PyResult<Self> {
        let vertices = table_from(vertices)?;
        let inner = py
            .detach(|| self.inner.add_vertices(&vertices))
            .map_err(refused)?;
        Ok(Self { inner })
    }

    /// Every problem that stops these vertices from being added, as an Arrow C stream capsule.
    fn add_vertices_problems<'py>(
        &self,
        py: Python<'py>,
        vertices: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyCapsule>> {
        let vertices = table_from(vertices)?;
        let added = py.detach(|| self.inner.add_vertices(&vertices));
        problems_of(py, added, "the vertices cannot be added")
    }

    /// The nearest place on an edge to each node, as an Arrow C stream capsule.
    /// Raises ValueError if the search is refused.
    #[pyo3(signature = (max_distance, geographic, nodes=None))]
    fn nearest_edges<'py>(
        &self,
        py: Python<'py>,
        max_distance: f64,
        geographic: bool,
        nodes: Option<Vec<u64>>,
    ) -> PyResult<Bound<'py, PyCapsule>> {
        let table = py
            .detach(|| {
                self.inner
                    .nearest_edges(max_distance, nodes.as_deref(), geographic)
            })
            .map_err(refused)?;
        stream(py, &table)
    }

    /// The nearest place on every edge in reach of each node, as an Arrow C stream capsule.
    /// Raises ValueError if the search is refused.
    #[pyo3(signature = (max_distance, geographic, nodes=None))]
    fn edges_within<'py>(
        &self,
        py: Python<'py>,
        max_distance: f64,
        geographic: bool,
        nodes: Option<Vec<u64>>,
    ) -> PyResult<Bound<'py, PyCapsule>> {
        let table = py
            .detach(|| {
                self.inner
                    .edges_within(max_distance, nodes.as_deref(), geographic)
            })
            .map_err(refused)?;
        stream(py, &table)
    }

    /// Link each node listed to a place on an edge, with the columns named put on the new edges.
    /// Raises ValueError with every problem found.
    fn link_nodes(&self, py: Python<'_>, links: &Bound<'_, PyAny>, columns: Vec<String>) -> PyResult<Self> {
        let links = table_from(links)?;
        let inner = py
            .detach(|| self.inner.link_nodes(&links, &columns))
            .map_err(refused)?;
        Ok(Self { inner })
    }

    /// Every problem that stops these links from being made, as an Arrow C stream capsule.
    fn link_nodes_problems<'py>(
        &self,
        py: Python<'py>,
        links: &Bound<'py, PyAny>,
        columns: Vec<String>,
    ) -> PyResult<Bound<'py, PyCapsule>> {
        let links = table_from(links)?;
        let linked = py.detach(|| self.inner.link_nodes(&links, &columns));
        problems_of(py, linked, "the nodes cannot be linked")
    }

    /// Set attribute columns of the nodes or of the edges. Raises ValueError with every problem found.
    fn with_columns(&self, py: Python<'_>, of_nodes: bool, columns: &Bound<'_, PyAny>) -> PyResult<Self> {
        let columns = table_from(columns)?;
        let inner = py
            .detach(|| self.inner.with_columns(of_nodes, &columns))
            .map_err(refused)?;
        Ok(Self { inner })
    }

    /// Where edges meet without sharing a vertex, as an Arrow C stream capsule.
    /// Raises ValueError if the search is refused.
    fn crossings<'py>(
        &self,
        py: Python<'py>,
        geographic: bool,
        exact: bool,
    ) -> PyResult<Bound<'py, PyCapsule>> {
        let table = py
            .detach(|| self.inner.crossings(geographic, exact))
            .map_err(refused)?;
        stream(py, &table)
    }

    /// Add a vertex at each crossing listed and split the edges there.
    /// Raises ValueError with every problem found.
    fn split_edges_at_crossings(&self, py: Python<'_>, crossings: &Bound<'_, PyAny>) -> PyResult<Self> {
        let crossings = table_from(crossings)?;
        let inner = py
            .detach(|| self.inner.split_edges_at_crossings(&crossings))
            .map_err(refused)?;
        Ok(Self { inner })
    }

    /// Every problem that stops the edges from being split at these crossings, as an Arrow C stream capsule.
    fn split_edges_at_crossings_problems<'py>(
        &self,
        py: Python<'py>,
        crossings: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyCapsule>> {
        let crossings = table_from(crossings)?;
        let split = py.detach(|| self.inner.split_edges_at_crossings(&crossings));
        problems_of(py, split, "the edges cannot be split at the crossings")
    }

    /// Where edges run along one another, as an Arrow C stream capsule.
    /// Raises ValueError if the search is refused.
    fn overlaps<'py>(&self, py: Python<'py>, geographic: bool) -> PyResult<Bound<'py, PyCapsule>> {
        let table = py.detach(|| self.inner.overlaps(geographic)).map_err(refused)?;
        stream(py, &table)
    }

    /// Add a vertex at each end of each stretch listed and split the edges there.
    /// Raises ValueError with every problem found.
    fn split_edges_at_overlaps(&self, py: Python<'_>, overlaps: &Bound<'_, PyAny>) -> PyResult<Self> {
        let overlaps = table_from(overlaps)?;
        let inner = py
            .detach(|| self.inner.split_edges_at_overlaps(&overlaps))
            .map_err(refused)?;
        Ok(Self { inner })
    }

    /// Every problem that stops the edges from being split at these overlaps, as an Arrow C stream capsule.
    fn split_edges_at_overlaps_problems<'py>(
        &self,
        py: Python<'py>,
        overlaps: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyCapsule>> {
        let overlaps = table_from(overlaps)?;
        let split = py.detach(|| self.inner.split_edges_at_overlaps(&overlaps));
        problems_of(py, split, "the edges cannot be split at the overlaps")
    }

    /// The groups of edges that join the same two nodes along the same path, as an Arrow C stream capsule.
    fn parallel_edges<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyCapsule>> {
        let table = py.detach(|| self.inner.parallel_edges());
        stream(py, &table)
    }

    /// Merge each group of edges listed into one edge, reducing each attribute by the rule paired
    /// with its name. Raises ValueError with every problem found.
    fn merge_parallel_edges(
        &self,
        py: Python<'_>,
        groups: &Bound<'_, PyAny>,
        reducers: Vec<(String, String)>,
    ) -> PyResult<Self> {
        let groups = table_from(groups)?;
        let inner = py
            .detach(|| self.inner.merge_parallel_edges(&groups, &reducers))
            .map_err(refused)?;
        Ok(Self { inner })
    }

    /// Every problem that stops these groups from being merged, as an Arrow C stream capsule.
    fn merge_parallel_edges_problems<'py>(
        &self,
        py: Python<'py>,
        groups: &Bound<'py, PyAny>,
        reducers: Vec<(String, String)>,
    ) -> PyResult<Bound<'py, PyCapsule>> {
        let groups = table_from(groups)?;
        let merged = py.detach(|| self.inner.merge_parallel_edges(&groups, &reducers));
        problems_of(py, merged, "the edges cannot be merged")
    }

    /// The length of each edge, as an Arrow C stream capsule with one column, `length`.
    /// `ellipsoid` is the equatorial radius and flattening to measure on, or None for planar lengths.
    #[pyo3(signature = (ellipsoid=None))]
    fn edge_lengths<'py>(
        &self,
        py: Python<'py>,
        ellipsoid: Option<(f64, f64)>,
    ) -> PyResult<Bound<'py, PyCapsule>> {
        let table = py
            .detach(|| self.inner.edge_lengths(ellipsoid))
            .map_err(refused)?;
        stream(py, &table)
    }
}

/// Set how many threads operations run on. Zero is every CPU the process is allowed.
#[pyfunction]
fn set_threads(threads: usize) {
    crate::threads::set_threads(threads);
}

/// How many threads operations run on.
#[pyfunction]
fn get_threads() -> usize {
    crate::threads::threads()
}

/// For each of `count` nodes, the lowest position of the nodes it is connected to, as an Arrow C
/// stream capsule with one column, `component`. `ends` is a table with the unsigned columns
/// `from` and `to`: the positions of the two nodes of each edge.
#[pyfunction]
fn component_of_each<'py>(
    py: Python<'py>,
    count: usize,
    ends: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyCapsule>> {
    let ends = table_from(ends)?;
    let column = |name: &str| -> PyResult<Vec<u64>> {
        let index = ends.schema().index_of(name);
        let index = index.map_err(|_| PyValueError::new_err(format!("no '{name}' column")))?;
        let mut values = Vec::with_capacity(ends.num_rows());
        for batch in ends.batches() {
            let numbers = batch.column(index).as_any().downcast_ref::<UInt64Array>();
            let numbers = numbers.filter(|numbers| numbers.null_count() == 0);
            let numbers = numbers.ok_or_else(|| {
                PyValueError::new_err(format!("'{name}' must be unsigned 64-bit integers, none null"))
            })?;
            values.extend_from_slice(numbers.values());
        }
        Ok(values)
    };
    let (from, to) = (column("from")?, column("to")?);
    let found = py
        .detach(|| crate::components::component_of_each(count, &from, &to))
        .map_err(PyValueError::new_err)?;
    let schema = Arc::new(Schema::new(vec![Field::new(
        "component",
        DataType::UInt64,
        false,
    )]));
    let columns: Vec<ArrayRef> = vec![Arc::new(UInt64Array::from(found))];
    let batch =
        RecordBatch::try_new(schema, columns).map_err(|error| PyValueError::new_err(error.to_string()))?;
    stream(py, &Table::from_batch(batch))
}

#[pymodule]
fn _core(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyNetwork>()?;
    module.add_function(wrap_pyfunction!(set_threads, module)?)?;
    module.add_function(wrap_pyfunction!(get_threads, module)?)?;
    module.add_function(wrap_pyfunction!(component_of_each, module)?)?;
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
