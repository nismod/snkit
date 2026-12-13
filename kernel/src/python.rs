//! Python bindings: numpy arrays in, numpy arrays out, with the interpreter
//! lock released while working. Coordinates are arrays of shape (n, 2).

use std::collections::BTreeMap;
use std::ffi::CString;

use arrow::ffi_stream::{FFI_ArrowArrayStream, RecordBatchStreamReader};
use arrow::record_batch::{RecordBatchIterator, RecordBatchReader};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyTuple};

use crate::geoarrow::Want;
use crate::network::{Geometry, MergeOptions, Network, Position, Table};
use crate::tiles::Tiling;

type Int<'py> = PyReadonlyArray1<'py, i64>;
type Float<'py> = PyReadonlyArray1<'py, f64>;
type Points<'py> = PyReadonlyArray2<'py, f64>;
type IntOut<'py> = Bound<'py, PyArray1<i64>>;
type FloatOut<'py> = Bound<'py, PyArray1<f64>>;
type PointsOut<'py> = Bound<'py, PyArray2<f64>>;
type PlacesOut<'py> = (
    IntOut<'py>,
    IntOut<'py>,
    IntOut<'py>,
    FloatOut<'py>,
    PointsOut<'py>,
    FloatOut<'py>,
);

fn points<'py>(py: Python<'py>, flat: Vec<f64>) -> PyResult<PointsOut<'py>> {
    let n = flat.len() / 2;
    flat.into_pyarray(py).reshape([n, 2])
}

fn places<'py>(py: Python<'py>, found: crate::nearest::Places) -> PyResult<PlacesOut<'py>> {
    Ok((
        found.point.into_pyarray(py),
        found.line.into_pyarray(py),
        found.vertex.into_pyarray(py),
        found.frac.into_pyarray(py),
        points(py, found.xy)?,
        found.distance.into_pyarray(py),
    ))
}

/// Label connected components of n items linked by pairs (a, b), each with
/// the lowest position in its component.
#[pyfunction]
fn components<'py>(py: Python<'py>, n: usize, a: Int<'py>, b: Int<'py>) -> PyResult<IntOut<'py>> {
    let (a, b) = (a.as_slice()?, b.as_slice()?);
    Ok(py
        .allow_threads(|| crate::components::components(n, a, b))
        .into_pyarray(py))
}

/// Join the sets of each pair (a, b) in a forest kept in `parent`, an array of
/// unsigned 32-bit integers that starts as 0, 1, 2, ... and is changed in place.
#[pyfunction]
fn components_link<'py>(mut parent: numpy::PyReadwriteArray1<'py, u32>, a: Int<'py>, b: Int<'py>) -> PyResult<()> {
    crate::components::link(parent.as_slice_mut()?, a.as_slice()?, b.as_slice()?);
    Ok(())
}

/// Turn the forest in `parent` into labels, in place: each entry becomes the
/// lowest position in its set.
#[pyfunction]
fn components_settle(mut parent: numpy::PyReadwriteArray1<'_, u32>) -> PyResult<()> {
    crate::components::settle(parent.as_slice_mut()?);
    Ok(())
}

/// Connected components of a proximity search without materializing all matches.
#[pyfunction]
fn point_components<'py>(py: Python<'py>, xy: Points<'py>, tolerance: f64) -> PyResult<IntOut<'py>> {
    let xy = xy.as_slice()?;
    if xy.len() % 2 != 0 || !tolerance.is_finite() || tolerance < 0.0 || xy.iter().any(|x| !x.is_finite()) {
        return Err(PyValueError::new_err(
            "coordinates and tolerance must be finite, and tolerance nonnegative",
        ));
    }
    Ok(py
        .allow_threads(|| crate::points::point_components(xy, tolerance))
        .into_pyarray(py))
}

/// Turn component labels into consecutive group numbers, and mark the first of each group.
#[pyfunction]
fn group_index<'py>(py: Python<'py>, labels: Int<'py>) -> PyResult<(IntOut<'py>, Bound<'py, PyArray1<bool>>)> {
    let (group, is_first) = crate::measures::group_index(labels.as_slice()?);
    Ok((group.into_pyarray(py), is_first.into_pyarray(py)))
}

/// Cut edges, inserting the coordinate of a node at each cut.
#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn split<'py>(
    py: Python<'py>,
    coords: Points<'py>,
    offsets: Int<'py>,
    src: Int<'py>,
    dst: Int<'py>,
    cut_edge: Int<'py>,
    cut_seg: Int<'py>,
    cut_xy: Points<'py>,
    cut_node: Int<'py>,
) -> PyResult<(PointsOut<'py>, IntOut<'py>, IntOut<'py>, IntOut<'py>, IntOut<'py>)> {
    let (coords, offsets, src, dst) = (
        coords.as_slice()?,
        offsets.as_slice()?,
        src.as_slice()?,
        dst.as_slice()?,
    );
    let (cut_edge, cut_seg, cut_xy, cut_node) = (
        cut_edge.as_slice()?,
        cut_seg.as_slice()?,
        cut_xy.as_slice()?,
        cut_node.as_slice()?,
    );
    let out = py.allow_threads(|| crate::split::split(coords, offsets, src, dst, cut_edge, cut_seg, cut_xy, cut_node));
    Ok((
        points(py, out.coords)?,
        out.offsets.into_pyarray(py),
        out.src.into_pyarray(py),
        out.dst.into_pyarray(py),
        out.parent.into_pyarray(py),
    ))
}

/// Find every place where two segments of the given lines meet.
#[pyfunction]
#[allow(clippy::type_complexity)]
fn segment_crossings<'py>(
    py: Python<'py>,
    coords: Points<'py>,
    offsets: Int<'py>,
    end_to_end: bool,
) -> PyResult<(IntOut<'py>, IntOut<'py>, FloatOut<'py>, FloatOut<'py>, PointsOut<'py>)> {
    let (coords, offsets) = (coords.as_slice()?, offsets.as_slice()?);
    let out = py.allow_threads(|| crate::crossings::segment_crossings(coords, offsets, end_to_end));
    Ok((
        out.seg_a.into_pyarray(py),
        out.seg_b.into_pyarray(py),
        out.frac_a.into_pyarray(py),
        out.frac_b.into_pyarray(py),
        points(py, out.xy)?,
    ))
}

/// Find all pairs of points no further apart than tolerance.
#[pyfunction]
fn point_pairs<'py>(py: Python<'py>, xy: Points<'py>, tolerance: f64) -> PyResult<(IntOut<'py>, IntOut<'py>)> {
    let xy = xy.as_slice()?;
    let (a, b) = py.allow_threads(|| crate::points::point_pairs(xy, tolerance));
    Ok((a.into_pyarray(py), b.into_pyarray(py)))
}

/// For each vertex, the length of the segment starting there and the distance
/// along its line; for each line, its length.
#[pyfunction]
fn line_measures<'py>(
    py: Python<'py>,
    coords: Points<'py>,
    offsets: Int<'py>,
) -> PyResult<(FloatOut<'py>, FloatOut<'py>, FloatOut<'py>)> {
    let out = crate::measures::line_measures(coords.as_slice()?, offsets.as_slice()?);
    Ok((
        out.seglen.into_pyarray(py),
        out.measure.into_pyarray(py),
        out.length.into_pyarray(py),
    ))
}

/// Find the places given distances along lines: vertex, fraction and coordinate.
#[pyfunction]
fn locate<'py>(
    py: Python<'py>,
    coords: Points<'py>,
    offsets: Int<'py>,
    seglen: Float<'py>,
    measure: Float<'py>,
    line: Int<'py>,
    at: Float<'py>,
) -> PyResult<(IntOut<'py>, FloatOut<'py>, PointsOut<'py>)> {
    let (vertex, frac, xy) = crate::measures::locate(
        coords.as_slice()?,
        offsets.as_slice()?,
        seglen.as_slice()?,
        measure.as_slice()?,
        line.as_slice()?,
        at.as_slice()?,
    );
    Ok((vertex.into_pyarray(py), frac.into_pyarray(py), points(py, xy)?))
}

/// Move the end vertices of each edge exactly onto its end nodes.
#[pyfunction]
fn sync_ends<'py>(
    py: Python<'py>,
    coords: Points<'py>,
    offsets: Int<'py>,
    xy: Points<'py>,
    src: Int<'py>,
    dst: Int<'py>,
) -> PyResult<PointsOut<'py>> {
    let out = crate::measures::sync_ends(
        coords.as_slice()?,
        offsets.as_slice()?,
        xy.as_slice()?,
        src.as_slice()?,
        dst.as_slice()?,
    );
    points(py, out)
}

/// Add a vertex at each edge end that is not already exactly on its end node.
#[pyfunction]
fn extend_ends<'py>(
    py: Python<'py>,
    coords: Points<'py>,
    offsets: Int<'py>,
    xy: Points<'py>,
    src: Int<'py>,
    dst: Int<'py>,
) -> PyResult<(PointsOut<'py>, IntOut<'py>)> {
    let (out, out_offsets) = crate::measures::extend_ends(
        coords.as_slice()?,
        offsets.as_slice()?,
        xy.as_slice()?,
        src.as_slice()?,
        dst.as_slice()?,
    );
    Ok((points(py, out)?, out_offsets.into_pyarray(py)))
}

/// Simplify every line with the Douglas-Peucker algorithm: new coordinates and offsets.
#[pyfunction]
fn simplify_lines<'py>(
    py: Python<'py>,
    coords: Points<'py>,
    offsets: Int<'py>,
    tolerance: f64,
) -> PyResult<(PointsOut<'py>, IntOut<'py>)> {
    let (coords, offsets) = (coords.as_slice()?, offsets.as_slice()?);
    let (out, out_offsets) = py.allow_threads(|| crate::simplify::simplify_lines(coords, offsets, tolerance));
    Ok((points(py, out)?, out_offsets.into_pyarray(py)))
}

/// Find the stretches where one line runs within tolerance of another.
#[pyfunction]
#[allow(clippy::type_complexity)]
fn line_overlaps<'py>(
    py: Python<'py>,
    coords: Points<'py>,
    offsets: Int<'py>,
    tolerance: f64,
) -> PyResult<(
    IntOut<'py>,
    IntOut<'py>,
    FloatOut<'py>,
    FloatOut<'py>,
    FloatOut<'py>,
    FloatOut<'py>,
    FloatOut<'py>,
    FloatOut<'py>,
    Bound<'py, PyArray1<bool>>,
    FloatOut<'py>,
)> {
    let (coords, offsets) = (coords.as_slice()?, offsets.as_slice()?);
    let out = py.allow_threads(|| crate::overlaps::line_overlaps(coords, offsets, tolerance));
    Ok((
        out.a.into_pyarray(py),
        out.b.into_pyarray(py),
        out.near_start.into_pyarray(py),
        out.near_end.into_pyarray(py),
        out.start_a.into_pyarray(py),
        out.end_a.into_pyarray(py),
        out.start_b.into_pyarray(py),
        out.end_b.into_pyarray(py),
        out.reversed.into_pyarray(py),
        out.distance.into_pyarray(py),
    ))
}

/// The discrete Hausdorff distance between pairs of lines, given by position.
#[pyfunction]
fn hausdorff_distance<'py>(
    py: Python<'py>,
    coords: Points<'py>,
    offsets: Int<'py>,
    a: Int<'py>,
    b: Int<'py>,
) -> PyResult<FloatOut<'py>> {
    let (coords, offsets, a, b) = (coords.as_slice()?, offsets.as_slice()?, a.as_slice()?, b.as_slice()?);
    let lines = offsets.len() as i64 - 1;
    if a.len() != b.len() || a.iter().chain(b).any(|&l| l < 0 || l >= lines) {
        return Err(PyValueError::new_err(
            "a and b must be positions of lines, and as many of one as the other",
        ));
    }
    Ok(py
        .allow_threads(|| crate::overlaps::hausdorff_distance(coords, offsets, a, b))
        .into_pyarray(py))
}

/// For each point, every line within tolerance, with the nearest place on it.
#[pyfunction]
fn points_near_lines<'py>(
    py: Python<'py>,
    xy: Points<'py>,
    coords: Points<'py>,
    offsets: Int<'py>,
    tolerance: f64,
) -> PyResult<PlacesOut<'py>> {
    let (xy, coords, offsets) = (xy.as_slice()?, coords.as_slice()?, offsets.as_slice()?);
    let found = py.allow_threads(|| crate::nearest::points_near_lines(xy, coords, offsets, tolerance));
    places(py, found)
}

/// For each point, the nearest line within max_distance, passing over lines
/// that begin or end at the node named for the point.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn nearest_lines<'py>(
    py: Python<'py>,
    xy: Points<'py>,
    node: Int<'py>,
    coords: Points<'py>,
    offsets: Int<'py>,
    src: Int<'py>,
    dst: Int<'py>,
    max_distance: f64,
) -> PyResult<PlacesOut<'py>> {
    let (xy, node, coords, offsets) = (
        xy.as_slice()?,
        node.as_slice()?,
        coords.as_slice()?,
        offsets.as_slice()?,
    );
    let (src, dst) = (src.as_slice()?, dst.as_slice()?);
    let found = py.allow_threads(|| crate::nearest::nearest_lines(xy, node, coords, offsets, src, dst, max_distance));
    places(py, found)
}

/// For each point, the position of the nearest target within max_distance, or -1.
#[pyfunction]
fn nearest_points<'py>(
    py: Python<'py>,
    xy: Points<'py>,
    targets: Points<'py>,
    max_distance: f64,
) -> PyResult<IntOut<'py>> {
    let (xy, targets) = (xy.as_slice()?, targets.as_slice()?);
    Ok(py
        .allow_threads(|| crate::nearest::nearest_points(xy, targets, max_distance))
        .into_pyarray(py))
}

/// Take over the Arrow stream that a Python object offers.
fn stream(source: &Bound<'_, PyAny>) -> PyResult<RecordBatchStreamReader> {
    let capsule = source
        .call_method0("__arrow_c_stream__")
        .map_err(|_| PyTypeError::new_err("expected Arrow data: an object with an __arrow_c_stream__ method"))?;
    let capsule = capsule.downcast::<PyCapsule>()?;
    if !capsule
        .name()?
        .is_some_and(|name| name.to_bytes() == b"arrow_array_stream")
    {
        return Err(PyTypeError::new_err("expected an arrow_array_stream capsule"));
    }
    let reader = unsafe { RecordBatchStreamReader::from_raw(capsule.pointer() as *mut FFI_ArrowArrayStream) };
    reader.map_err(|e| PyValueError::new_err(e.to_string()))
}

fn arrow_capsule(py: Python<'_>, table: Table) -> PyResult<Bound<'_, PyCapsule>> {
    let (schema, batches) = table.into_batches();
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    let stream = FFI_ArrowArrayStream::new(Box::new(reader));
    PyCapsule::new(py, stream, Some(CString::new("arrow_array_stream").unwrap()))
}

/// Merge nodes using Arrow tables and return Arrow streams for the result and any lineage.
#[pyfunction]
#[pyo3(signature = (nodes, edges, tolerance, position="centroid", geometry="move", pairs=None, rules=None, max_spread=None, return_lineage=false))]
#[allow(clippy::too_many_arguments)]
fn merge_network<'py>(
    py: Python<'py>,
    nodes: &Bound<'py, PyAny>,
    edges: &Bound<'py, PyAny>,
    tolerance: f64,
    position: &str,
    geometry: &str,
    pairs: Option<&Bound<'py, PyAny>>,
    rules: Option<BTreeMap<String, String>>,
    max_spread: Option<f64>,
    return_lineage: bool,
) -> PyResult<Bound<'py, PyTuple>> {
    let position = match position {
        "centroid" => Position::Centroid,
        "first" => Position::First,
        _ => return Err(PyValueError::new_err("position must be 'centroid' or 'first'")),
    };
    let geometry = match geometry {
        "move" => Geometry::Move,
        "extend" => Geometry::Extend,
        _ => return Err(PyValueError::new_err("geometry must be 'move' or 'extend'")),
    };
    let options = MergeOptions {
        tolerance,
        position,
        geometry,
        rules: rules.unwrap_or_default(),
        max_spread,
        return_lineage,
    };
    let (nodes, edges, pairs) = (stream(nodes)?, stream(edges)?, pairs.map(stream).transpose()?);
    let output = py
        .allow_threads(move || {
            let network = Network::new(Table::from_reader(nodes)?, Table::from_reader(edges)?);
            let pairs = pairs.map(Table::from_reader).transpose()?;
            crate::network::merge_nodes(&network, pairs.as_ref(), &options)
        })
        .map_err(|err| PyValueError::new_err(err.to_string()))?;
    let (nodes, edges) = output.network.into_tables();
    let mut capsules = vec![arrow_capsule(py, nodes)?, arrow_capsule(py, edges)?];
    if let Some(lineage) = output.lineage {
        capsules.push(arrow_capsule(py, lineage.nodes)?);
        capsules.push(arrow_capsule(py, lineage.edges)?);
    }
    PyTuple::new(py, capsules)
}

/// Reduce the attribute columns of an Arrow batch using the network merge rules.
#[pyfunction]
fn reduce_attributes<'py>(
    py: Python<'py>,
    source: &Bound<'py, PyAny>,
    groups: Int<'py>,
    count: usize,
    rules: BTreeMap<String, String>,
) -> PyResult<Bound<'py, PyCapsule>> {
    let (groups, reader) = (groups.as_slice()?, stream(source)?);
    let reduced = py
        .allow_threads(move || {
            let batch = Table::from_reader(reader)?.concat()?;
            crate::reduce::aggregate(&batch, groups, count, &rules)
        })
        .map_err(|err| PyValueError::new_err(err.to_string()))?;
    arrow_capsule(py, Table::from_batch(reduced))
}

fn wanted(kind: &str) -> PyResult<Want> {
    match kind {
        "lines" => Ok(Want::Lines),
        "points" => Ok(Want::Points),
        "any" => Ok(Want::Any),
        _ => Err(PyValueError::new_err("kind must be 'lines', 'points' or 'any'")),
    }
}

/// Read the geometry column of a stream of Arrow record batches.
///
/// Returns the coordinates of every part, where each part starts, the row
/// each part came from, the rows with nothing usable, and the number of rows.
#[pyfunction]
#[pyo3(signature = (source, kind, column=None))]
#[allow(clippy::type_complexity)]
fn read_geometry<'py>(
    py: Python<'py>,
    source: &Bound<'py, PyAny>,
    kind: &str,
    column: Option<&str>,
) -> PyResult<(PointsOut<'py>, IntOut<'py>, IntOut<'py>, IntOut<'py>, i64)> {
    let (reader, want) = (stream(source)?, wanted(kind)?);
    let schema = reader.schema();
    let parts = py
        .allow_threads(|| crate::geoarrow::read_parts(reader, &schema, column, want))
        .map_err(PyValueError::new_err)?;
    Ok((
        points(py, parts.coords)?,
        parts.offsets.into_pyarray(py),
        parts.row.into_pyarray(py),
        parts.invalid.into_pyarray(py),
        parts.rows,
    ))
}

/// The bounding box of each row of a stream of Arrow record batches, as an
/// array of shape (rows, 4), NaN for a row with no geometry.
#[pyfunction]
#[pyo3(signature = (source, column=None))]
fn geometry_bounds<'py>(
    py: Python<'py>,
    source: &Bound<'py, PyAny>,
    column: Option<&str>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let reader = stream(source)?;
    let schema = reader.schema();
    let boxes = py
        .allow_threads(|| {
            crate::geoarrow::read_parts(reader, &schema, column, Want::Any).map(|p| crate::geoarrow::bounds(&p))
        })
        .map_err(PyValueError::new_err)?;
    let n = boxes.len() / 4;
    boxes.into_pyarray(py).reshape([n, 4])
}

/// The tile each point belongs to, in a tiling given as a tree of splits.
#[pyfunction]
fn tile_owners<'py>(
    py: Python<'py>,
    axis: Int<'py>,
    split: Float<'py>,
    low: Int<'py>,
    high: Int<'py>,
    xy: Points<'py>,
) -> PyResult<IntOut<'py>> {
    let tiling = Tiling {
        axis: axis.as_slice()?,
        split: split.as_slice()?,
        low: low.as_slice()?,
        high: high.as_slice()?,
    };
    Ok(crate::tiles::owners(&tiling, xy.as_slice()?).into_pyarray(py))
}

/// Every (box, tile) where a box reaches into a tile. Boxes have shape (n, 4).
#[pyfunction]
fn tile_reaches<'py>(
    py: Python<'py>,
    axis: Int<'py>,
    split: Float<'py>,
    low: Int<'py>,
    high: Int<'py>,
    boxes: PyReadonlyArray2<'py, f64>,
) -> PyResult<(IntOut<'py>, IntOut<'py>)> {
    let tiling = Tiling {
        axis: axis.as_slice()?,
        split: split.as_slice()?,
        low: low.as_slice()?,
        high: high.as_slice()?,
    };
    let (rows, tiles) = crate::tiles::reaches(&tiling, boxes.as_slice()?);
    Ok((rows.into_pyarray(py), tiles.into_pyarray(py)))
}

#[pymodule]
#[pyo3(name = "_native")]
fn native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(components, module)?)?;
    module.add_function(wrap_pyfunction!(group_index, module)?)?;
    module.add_function(wrap_pyfunction!(components_link, module)?)?;
    module.add_function(wrap_pyfunction!(components_settle, module)?)?;
    module.add_function(wrap_pyfunction!(point_components, module)?)?;
    module.add_function(wrap_pyfunction!(split, module)?)?;
    module.add_function(wrap_pyfunction!(segment_crossings, module)?)?;
    module.add_function(wrap_pyfunction!(point_pairs, module)?)?;
    module.add_function(wrap_pyfunction!(line_measures, module)?)?;
    module.add_function(wrap_pyfunction!(locate, module)?)?;
    module.add_function(wrap_pyfunction!(sync_ends, module)?)?;
    module.add_function(wrap_pyfunction!(extend_ends, module)?)?;
    module.add_function(wrap_pyfunction!(simplify_lines, module)?)?;
    module.add_function(wrap_pyfunction!(line_overlaps, module)?)?;
    module.add_function(wrap_pyfunction!(hausdorff_distance, module)?)?;
    module.add_function(wrap_pyfunction!(points_near_lines, module)?)?;
    module.add_function(wrap_pyfunction!(nearest_lines, module)?)?;
    module.add_function(wrap_pyfunction!(nearest_points, module)?)?;
    module.add_function(wrap_pyfunction!(read_geometry, module)?)?;
    module.add_function(wrap_pyfunction!(merge_network, module)?)?;
    module.add_function(wrap_pyfunction!(reduce_attributes, module)?)?;
    module.add_function(wrap_pyfunction!(geometry_bounds, module)?)?;
    module.add_function(wrap_pyfunction!(tile_owners, module)?)?;
    module.add_function(wrap_pyfunction!(tile_reaches, module)?)?;
    Ok(())
}
