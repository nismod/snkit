//! The Python extension module, `snkit._core`.
//!
//! Tables cross the boundary as Arrow C streams, so nothing here depends on a
//! particular Arrow library in Python.

use std::ffi::CStr;

use arrow::ffi_stream::{FFI_ArrowArrayStream, RecordBatchStreamReader};
use arrow::record_batch::{RecordBatch, RecordBatchIterator, RecordBatchReader};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyCapsule;

use crate::network::{Network, Table};

const STREAM: &CStr = c"arrow_array_stream";

/// Read a table from an object with an `__arrow_c_stream__` method. `None` gives an empty table.
fn table_from(source: Option<&Bound<'_, PyAny>>, geometry: Option<&str>) -> PyResult<Table> {
    let Some(source) = source else {
        return Ok(Table::empty());
    };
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
    Table::try_new(schema, batches, geometry).map_err(PyValueError::new_err)
}

/// Hand a table to Python as an Arrow C stream capsule.
fn stream<'py>(py: Python<'py>, table: &Table) -> PyResult<Bound<'py, PyCapsule>> {
    let batches = table.batches().to_vec().into_iter().map(Ok);
    let reader = RecordBatchIterator::new(batches, table.schema().clone());
    let stream = FFI_ArrowArrayStream::new(Box::new(reader));
    PyCapsule::new_with_value(py, stream, STREAM)
}

fn export<'py>(py: Python<'py>, table: &Table, wkb: bool) -> PyResult<Bound<'py, PyCapsule>> {
    if wkb {
        let table = py
            .detach(|| table.with_wkb_geometry())
            .map_err(PyValueError::new_err)?;
        stream(py, &table)
    } else {
        stream(py, table)
    }
}

/// A network of nodes and edges held as Arrow tables.
#[pyclass(name = "Network", module = "snkit._core", frozen)]
struct PyNetwork {
    inner: Network,
}

#[pymethods]
impl PyNetwork {
    #[new]
    #[pyo3(signature = (nodes=None, edges=None, nodes_geometry=None, edges_geometry=None))]
    fn new(
        nodes: Option<&Bound<'_, PyAny>>,
        edges: Option<&Bound<'_, PyAny>>,
        nodes_geometry: Option<&str>,
        edges_geometry: Option<&str>,
    ) -> PyResult<Self> {
        let nodes = table_from(nodes, nodes_geometry)?;
        let edges = table_from(edges, edges_geometry)?;
        Ok(Self {
            inner: Network::new(nodes, edges),
        })
    }

    /// A strict network with an edge for each line and a node where lines start or end.
    /// Raises ValueError with every problem found.
    #[staticmethod]
    #[pyo3(signature = (lines, geometry=None))]
    fn from_lines(py: Python<'_>, lines: &Bound<'_, PyAny>, geometry: Option<&str>) -> PyResult<Self> {
        let lines = table_from(Some(lines), geometry)?;
        match py.detach(|| Network::from_lines(&lines)) {
            Ok(inner) => Ok(Self { inner }),
            Err(error) => Err(PyValueError::new_err(error.to_string())),
        }
    }

    /// A loose network with these nodes and the edges of this network.
    #[pyo3(signature = (nodes, geometry=None))]
    fn with_nodes(&self, nodes: &Bound<'_, PyAny>, geometry: Option<&str>) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.with_nodes(table_from(Some(nodes), geometry)?),
        })
    }

    /// A loose network with these edges and the nodes of this network.
    #[pyo3(signature = (edges, geometry=None))]
    fn with_edges(&self, edges: &Bound<'_, PyAny>, geometry: Option<&str>) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.with_edges(table_from(Some(edges), geometry)?),
        })
    }

    #[getter]
    fn is_strict(&self) -> bool {
        self.inner.is_strict()
    }

    /// The problems that stop this network from being strict.
    fn problems(&self, py: Python<'_>) -> Vec<String> {
        py.detach(|| self.inner.problems())
    }

    /// A strict network with the same nodes and edges. Raises ValueError with every problem found.
    fn to_strict(&self, py: Python<'_>) -> PyResult<Self> {
        match py.detach(|| self.inner.to_strict()) {
            Ok(inner) => Ok(Self { inner }),
            Err(error) => Err(PyValueError::new_err(error.to_string())),
        }
    }

    /// The nodes as an Arrow C stream capsule. With `wkb`, strict geometry is written as WKB.
    #[pyo3(signature = (wkb=false))]
    fn nodes<'py>(&self, py: Python<'py>, wkb: bool) -> PyResult<Bound<'py, PyCapsule>> {
        export(py, self.inner.nodes(), wkb)
    }

    /// The edges as an Arrow C stream capsule. With `wkb`, strict geometry is written as WKB.
    #[pyo3(signature = (wkb=false))]
    fn edges<'py>(&self, py: Python<'py>, wkb: bool) -> PyResult<Bound<'py, PyCapsule>> {
        export(py, self.inner.edges(), wkb)
    }

    /// The vertices along edges that are shared with other vertices, as an Arrow C stream capsule.
    fn shared_vertices<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyCapsule>> {
        let table = py.detach(|| self.inner.shared_vertices());
        stream(
            py,
            &table.map_err(|error| PyValueError::new_err(error.to_string()))?,
        )
    }

    /// Split edges at the vertices listed. Returns the network and the lineage of its nodes and edges.
    fn split_edges_at_vertices<'py>(
        &self,
        py: Python<'py>,
        splits: &Bound<'py, PyAny>,
    ) -> PyResult<(Self, Bound<'py, PyCapsule>, Bound<'py, PyCapsule>)> {
        let splits = table_from(Some(splits), None)?;
        let (inner, lineage) = py
            .detach(|| self.inner.split_edges_at_vertices(&splits))
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok((
            Self { inner },
            stream(py, &lineage.nodes)?,
            stream(py, &lineage.edges)?,
        ))
    }

    /// Every problem that stops this network from being strict, as an Arrow C stream capsule.
    fn problem_rows<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyCapsule>> {
        let table = py.detach(|| self.inner.problem_rows());
        stream(py, &table)
    }

    /// Every problem that stops lines from forming a network, as an Arrow C stream capsule.
    #[staticmethod]
    #[pyo3(signature = (lines, geometry=None))]
    fn line_problems<'py>(
        py: Python<'py>,
        lines: &Bound<'py, PyAny>,
        geometry: Option<&str>,
    ) -> PyResult<Bound<'py, PyCapsule>> {
        let lines = table_from(Some(lines), geometry)?;
        let table = py.detach(|| Network::line_problems(&lines));
        stream(py, &table)
    }

    #[getter]
    fn nodes_geometry(&self) -> Option<&str> {
        self.inner.nodes().geometry_name()
    }

    #[getter]
    fn edges_geometry(&self) -> Option<&str> {
        self.inner.edges().geometry_name()
    }

    #[getter]
    fn num_nodes(&self) -> usize {
        self.inner.nodes().num_rows()
    }

    #[getter]
    fn num_edges(&self) -> usize {
        self.inner.edges().num_rows()
    }
}

/// A table without Z, M or both in its geometry column, as an Arrow C stream capsule.
#[pyfunction]
#[pyo3(signature = (table, geometry=None, z=true, m=true))]
fn without_dimensions<'py>(
    py: Python<'py>,
    table: &Bound<'py, PyAny>,
    geometry: Option<&str>,
    z: bool,
    m: bool,
) -> PyResult<Bound<'py, PyCapsule>> {
    let table = table_from(Some(table), geometry)?;
    let reduced = py
        .detach(|| table.without_dimensions(z, m))
        .map_err(PyValueError::new_err)?;
    stream(py, &reduced)
}

#[pymodule]
fn _core(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyNetwork>()?;
    module.add_function(wrap_pyfunction!(without_dimensions, module)?)?;
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
