//! The geometry of a network: points for nodes and lines for edges.
//!
//! A network holds its geometry as `geoarrow-array` point and line arrays
//! with interleaved coordinates. This module reads a geometry column into
//! those arrays, reporting each row that cannot be used, and writes them as
//! well-known binary (WKB).
//!
//! Reading has two steps. A WKB column is first decoded into arrays, which
//! finds the rows that are malformed, of another geometry type, or of other
//! dimensions than the first row. Then one check runs on the arrays, whatever
//! the column was encoded as: it finds rows that are null or empty, lines of
//! one vertex, and coordinates that are not finite.
//!
//! Coordinates are XY, and may also have Z, M or both. Z is part of where a
//! vertex is. M is a measure carried with the vertex, and is never part of
//! where it is. X, Y and Z must be finite. M must be finite or missing, and a
//! missing M is held as a value that is not a number.

use std::sync::Arc;

use arrow::array::{Array, ArrayRef, BinaryArray, BinaryViewArray, LargeBinaryArray};
use arrow::buffer::{Buffer, NullBuffer, OffsetBuffer, ScalarBuffer};
use arrow::datatypes::{Field, Schema};
use geo_traits::{GeometryTrait, GeometryType};
use geoarrow_array::array::{CoordBuffer, InterleavedCoordBuffer, LineStringArray, PointArray};
use geoarrow_array::{GeoArrowArray, GeoArrowArrayAccessor};
use geoarrow_schema::{CoordType, LineStringType, PointType, WkbType};
pub use geoarrow_schema::{Dimension, GeoArrowType, Metadata};
use wkb::writer::{write_line_string, write_point, WriteOptions};
use wkb::Endianness;

/// The position of the geometry column of a table: the first column with a
/// GeoArrow extension name.
pub fn column(schema: &Schema) -> Option<usize> {
    schema.fields().iter().position(|field| {
        field
            .extension_type_name()
            .is_some_and(|name| name.starts_with("geoarrow."))
    })
}

/// What a geometry field holds: its encoding, its coordinate reference
/// system and, for an encoding other than WKB, its dimensions.
pub fn geoarrow_type(field: &Field) -> Result<GeoArrowType, String> {
    GeoArrowType::from_arrow_field(field).map_err(|error| match field.extension_type_name() {
        Some(name) if name.starts_with("geoarrow.") => {
            format!("geometry column is not valid {name}: {error}")
        }
        _ => format!(
            "geometry column has type {}, which is not geometry",
            field.data_type()
        ),
    })
}

/// The extension name of a GeoArrow type, such as `geoarrow.polygon`.
fn extension_name(kind: &GeoArrowType) -> String {
    let field = kind.to_field("", true);
    field.extension_type_name().unwrap_or("geoarrow").to_string()
}

/// Whether vertices of these dimensions have Z.
pub fn has_z(dimension: Dimension) -> bool {
    matches!(dimension, Dimension::XYZ | Dimension::XYZM)
}

/// Whether vertices of these dimensions have M.
pub fn has_m(dimension: Dimension) -> bool {
    matches!(dimension, Dimension::XYM | Dimension::XYZM)
}

/// These dimensions without M: the numbers that say where a vertex is. They
/// are the first numbers of a vertex, since the order is X, Y, Z, M.
pub fn place(dimension: Dimension) -> Dimension {
    if has_z(dimension) {
        Dimension::XYZ
    } else {
        Dimension::XY
    }
}

/// A place as a key for a map: X and Y, and Z if there is one. Negative zero
/// equals zero, so the two have one key.
pub type Place = [u64; 3];

/// The key of the place given by its numbers, which are X, Y and perhaps Z.
pub fn place_key(at: &[f64]) -> Place {
    let bits = |number: f64| (number + 0.0).to_bits();
    [bits(at[0]), bits(at[1]), at.get(2).map_or(0, |&z| bits(z))]
}

/// Why a row cannot be a point or a line of a network.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Flaw {
    Null,
    Empty,
    /// A line with one vertex.
    OneVertex,
    /// Another type of geometry, by name.
    Type(&'static str),
    /// Dimensions that differ from those of the first row of the column.
    Mixed {
        found: Dimension,
        first: Dimension,
    },
    Malformed,
    /// A coordinate that is infinite or not a number.
    NotFinite,
}

impl Flaw {
    /// Words that complete "a row with ...". `want` is "point" or "line".
    pub fn describe(self, want: &str) -> String {
        match self {
            Flaw::Null => "a null geometry".to_string(),
            Flaw::Empty => "an empty geometry".to_string(),
            Flaw::OneVertex => "a line of one vertex".to_string(),
            Flaw::Type(found) => format!("a {found} where a {want} is needed"),
            Flaw::Mixed { found, first } => {
                format!("{found} coordinates where the first row has {first}")
            }
            Flaw::Malformed => "malformed WKB".to_string(),
            Flaw::NotFinite => "a coordinate that is not finite".to_string(),
        }
    }
}

/// A geometry column as it was read: an array for each batch.
pub struct Column<A> {
    pub batches: Vec<A>,
    /// For each batch, whether each row can be used. A row that cannot was reported as a flaw.
    pub ok: Vec<Vec<bool>>,
    /// The dimensions of the rows, or `None` if the column is WKB and no row could be decoded.
    pub dimension: Option<Dimension>,
    /// The coordinate reference system of the column.
    pub metadata: Arc<Metadata>,
}

// ---------------------------------------------------------------------------
// Access to the arrays of a network

/// The numbers of interleaved coordinates.
pub fn numbers(coords: &CoordBuffer) -> &[f64] {
    match coords {
        CoordBuffer::Interleaved(coords) => coords.coords(),
        CoordBuffer::Separated(_) => unreachable!("the coordinates of a network are interleaved"),
    }
}

/// The numbers of point `row`.
pub fn point(points: &PointArray, row: usize) -> &[f64] {
    let size = points.coords().dim().size();
    &numbers(points.coords())[size * row..size * (row + 1)]
}

/// The lines of one batch, for reading their vertices.
pub struct Lines<'a> {
    numbers: &'a [f64],
    offsets: &'a [i32],
    /// How many numbers each vertex has.
    pub size: usize,
}

impl<'a> Lines<'a> {
    pub fn new(lines: &'a LineStringArray) -> Self {
        Self {
            numbers: numbers(lines.coords()),
            offsets: lines.geom_offsets(),
            size: lines.coords().dim().size(),
        }
    }

    /// How many lines there are.
    pub fn rows(&self) -> usize {
        self.offsets.len() - 1
    }

    /// How many vertices line `row` has.
    pub fn vertices(&self, row: usize) -> usize {
        (self.offsets[row + 1] - self.offsets[row]) as usize
    }

    /// The numbers of line `row`, vertex after vertex.
    pub fn line(&self, row: usize) -> &'a [f64] {
        &self.numbers[self.size * self.offsets[row] as usize..self.size * self.offsets[row + 1] as usize]
    }

    /// The numbers of vertex `vertex` of line `row`.
    pub fn vertex(&self, row: usize, vertex: usize) -> &'a [f64] {
        &self.line(row)[self.size * vertex..self.size * (vertex + 1)]
    }
}

// ---------------------------------------------------------------------------
// Building arrays

fn coord_buffer(coords: Vec<f64>, dimension: Dimension) -> CoordBuffer {
    CoordBuffer::Interleaved(InterleavedCoordBuffer::new(coords.into(), dimension))
}

/// A point array from interleaved coordinates.
pub fn point_array(coords: Vec<f64>, dimension: Dimension, metadata: Arc<Metadata>) -> PointArray {
    PointArray::new(coord_buffer(coords, dimension), None, metadata)
}

/// A line array from interleaved coordinates and the offsets of each line.
pub fn line_array(
    coords: Vec<f64>,
    offsets: Vec<i32>,
    dimension: Dimension,
    metadata: Arc<Metadata>,
) -> LineStringArray {
    let offsets = OffsetBuffer::new(ScalarBuffer::from(offsets));
    LineStringArray::new(coord_buffer(coords, dimension), offsets, None, metadata)
}

/// The field of a point column of a network.
pub fn point_field(name: &str, dimension: Dimension, metadata: Arc<Metadata>) -> Field {
    PointType::new(dimension, metadata)
        .with_coord_type(CoordType::Interleaved)
        .to_field(name, false)
}

/// The field of a line column of a network.
pub fn line_field(name: &str, dimension: Dimension, metadata: Arc<Metadata>) -> Field {
    LineStringType::new(dimension, metadata)
        .with_coord_type(CoordType::Interleaved)
        .to_field(name, false)
}

/// The field of a WKB column.
pub fn wkb_field(name: &str, metadata: Arc<Metadata>) -> Field {
    GeoArrowType::Wkb(WkbType::new(metadata)).to_field(name, false)
}

// ---------------------------------------------------------------------------
// Decoding WKB

/// The numbers of a WKB point or line, as the bytes they were given in.
struct Numbers<'a> {
    bytes: &'a [u8],
    order: Endianness,
    dimension: Dimension,
}

impl Numbers<'_> {
    fn iter(&self) -> impl Iterator<Item = f64> + '_ {
        let order = self.order;
        self.bytes.chunks_exact(8).map(move |bytes| {
            let bytes: [u8; 8] = bytes.try_into().expect("chunks of eight bytes");
            match order {
                Endianness::LittleEndian => f64::from_le_bytes(bytes),
                Endianness::BigEndian => f64::from_be_bytes(bytes),
            }
        })
    }
}

/// A WKB value that is a point or a line.
enum Parsed<'a> {
    Point(Numbers<'a>),
    Line(Numbers<'a>),
}

/// Read a WKB value with the `wkb` crate, which takes ISO WKB and the
/// extended form (flags for Z, M and an SRID) in either byte order.
fn parse(value: &[u8]) -> Result<Parsed<'_>, Flaw> {
    let geometry = wkb::reader::read_wkb(value).map_err(|_| Flaw::Malformed)?;
    // the crate reads one geometry from the front: bytes left over are not part of one
    if geometry.buf().len() != value.len() {
        return Err(Flaw::Malformed);
    }
    let dimension = match geometry.dimension() {
        wkb::reader::Dimension::Xy => Dimension::XY,
        wkb::reader::Dimension::Xyz => Dimension::XYZ,
        wkb::reader::Dimension::Xym => Dimension::XYM,
        wkb::reader::Dimension::Xyzm => Dimension::XYZM,
    };
    let numbers = |bytes, order| Numbers {
        bytes,
        order,
        dimension,
    };
    Err(Flaw::Type(match geometry.as_type() {
        GeometryType::Point(point) => {
            return Ok(Parsed::Point(numbers(point.coord_slice(), point.byte_order())))
        }
        GeometryType::LineString(line) => {
            return Ok(Parsed::Line(numbers(line.coords_slice(), line.byte_order())))
        }
        GeometryType::Polygon(_) => "polygon",
        GeometryType::MultiPoint(_) => "multipoint",
        GeometryType::MultiLineString(_) => "multiline",
        GeometryType::MultiPolygon(_) => "multipolygon",
        GeometryType::GeometryCollection(_) => "geometry collection",
        _ => "geometry",
    }))
}

/// Call `each` with every value of a binary column, in order.
fn each_binary(array: &dyn Array, mut each: impl FnMut(Option<&[u8]>)) -> Result<(), String> {
    let any = array.as_any();
    if let Some(values) = any.downcast_ref::<BinaryArray>() {
        values.iter().for_each(&mut each);
    } else if let Some(values) = any.downcast_ref::<LargeBinaryArray>() {
        values.iter().for_each(&mut each);
    } else if let Some(values) = any.downcast_ref::<BinaryViewArray>() {
        values.iter().for_each(&mut each);
    } else {
        return Err(format!(
            "geometry column has type {}, which is not binary",
            array.data_type()
        ));
    }
    Ok(())
}

/// What decoding made of a row.
#[derive(Clone, Copy, PartialEq)]
enum Row {
    /// The row was null.
    Null,
    Decoded,
    /// The row could not be decoded, and was reported.
    Reported,
}

/// One batch of a WKB column, decoded. `coords` holds the numbers of the
/// decoded rows only, one after another. For lines, `ends` holds the number
/// of vertices up to the end of each row.
struct Decoded {
    coords: Vec<f64>,
    ends: Vec<i32>,
    rows: Vec<Row>,
}

/// Decode one batch of a WKB column. `want_line` says whether lines or
/// points are wanted. Each row that cannot be decoded is passed to `flaw`.
/// `first` is the dimensions of the first row decoded so far in the column,
/// which every row must have.
fn decode(
    array: &dyn Array,
    want_line: bool,
    first: &mut Option<Dimension>,
    mut flaw: impl FnMut(usize, Flaw),
) -> Result<Decoded, String> {
    let mut decoded = Decoded {
        coords: Vec::new(),
        ends: Vec::with_capacity(array.len()),
        rows: Vec::with_capacity(array.len()),
    };
    let mut vertices = 0usize;
    each_binary(array, |value| {
        let found = match value.map(parse) {
            None => Ok(None),
            Some(Err(found)) => Err(found),
            Some(Ok(Parsed::Point(_))) if want_line => Err(Flaw::Type("point")),
            Some(Ok(Parsed::Line(_))) if !want_line => Err(Flaw::Type("line")),
            Some(Ok(Parsed::Point(numbers) | Parsed::Line(numbers))) => {
                // a line of no vertices is empty whatever its dimensions, and is left for the check to report
                let empty = numbers.bytes.is_empty();
                match *first.get_or_insert(numbers.dimension) {
                    first if first == numbers.dimension || empty => Ok(Some(numbers)),
                    first => Err(Flaw::Mixed {
                        found: numbers.dimension,
                        first,
                    }),
                }
            }
        };
        decoded.rows.push(match found {
            Ok(None) => Row::Null,
            Ok(Some(numbers)) => {
                decoded.coords.extend(numbers.iter());
                vertices += numbers.bytes.len() / (8 * numbers.dimension.size());
                Row::Decoded
            }
            Err(found) => {
                flaw(decoded.rows.len(), found);
                Row::Reported
            }
        });
        decoded.ends.push(i32::try_from(vertices).unwrap_or(i32::MAX));
    })?;
    if i32::try_from(vertices).is_err() {
        return Err("geometry column has more than 2^31 vertices in one batch".to_string());
    }
    Ok(decoded)
}

impl Decoded {
    /// The rows that were null or could not be decoded are null in the array.
    fn nulls(&self) -> Option<NullBuffer> {
        let valid: Vec<bool> = self.rows.iter().map(|row| *row == Row::Decoded).collect();
        valid.contains(&false).then(|| NullBuffer::from(valid))
    }

    /// The rows that were reported, which the check must not report again.
    fn reported(&self) -> Vec<bool> {
        self.rows.iter().map(|row| *row == Row::Reported).collect()
    }

    fn into_points(self, dimension: Dimension, metadata: Arc<Metadata>) -> (PointArray, Vec<bool>) {
        let (nulls, reported, size) = (self.nulls(), self.reported(), dimension.size());
        // a point array has numbers for every row: a row that was not decoded gets zeros
        let mut decoded = self.coords.chunks_exact(size);
        let mut coords = Vec::with_capacity(size * self.rows.len());
        for row in &self.rows {
            match (*row == Row::Decoded).then(|| decoded.next()).flatten() {
                Some(point) => coords.extend_from_slice(point),
                None => coords.extend(std::iter::repeat_n(0.0, size)),
            }
        }
        let points = PointArray::new(coord_buffer(coords, dimension), nulls, metadata);
        (points, reported)
    }

    fn into_lines(self, dimension: Dimension, metadata: Arc<Metadata>) -> (LineStringArray, Vec<bool>) {
        let (nulls, reported) = (self.nulls(), self.reported());
        let mut offsets = Vec::with_capacity(self.ends.len() + 1);
        offsets.push(0);
        offsets.extend(self.ends);
        let offsets = OffsetBuffer::new(ScalarBuffer::from(offsets));
        let lines = LineStringArray::new(coord_buffer(self.coords, dimension), offsets, nulls, metadata);
        (lines, reported)
    }
}

// ---------------------------------------------------------------------------
// Reading a column

fn is_wkb(kind: &GeoArrowType) -> bool {
    matches!(
        kind,
        GeoArrowType::Wkb(_) | GeoArrowType::LargeWkb(_) | GeoArrowType::WkbView(_)
    )
}

/// The M of a vertex that has no measure. It is not a number, as in GEOS.
pub const NO_MEASURE: f64 = f64::NAN;

/// Whether the numbers of some vertices can be used: X, Y and Z are finite,
/// and M is finite or missing.
fn sound(numbers: &[f64], dimension: Dimension) -> bool {
    if !has_m(dimension) {
        return numbers.iter().all(|number| number.is_finite());
    }
    let size = dimension.size();
    numbers.chunks_exact(size).all(|vertex| {
        vertex[..size - 1].iter().all(|number| number.is_finite()) && !vertex[size - 1].is_infinite()
    })
}

/// Check the points of one batch. Returns whether each row can be used.
fn check_points(points: &PointArray, reported: &[bool], mut flaw: impl FnMut(usize, Flaw)) -> Vec<bool> {
    (0..points.len())
        .map(|row| {
            if reported.get(row).copied().unwrap_or(false) {
                return false;
            }
            let numbers = point(points, row);
            let found = if points.is_null(row) {
                Some(Flaw::Null)
            } else if numbers[0].is_nan() && numbers[1].is_nan() {
                // an empty point is written with X and Y that are not numbers
                Some(Flaw::Empty)
            } else if !sound(numbers, points.coords().dim()) {
                Some(Flaw::NotFinite)
            } else {
                None
            };
            if let Some(found) = found {
                flaw(row, found);
            }
            found.is_none()
        })
        .collect()
}

/// Check the lines of one batch. Returns whether each row can be used.
fn check_lines(lines: &LineStringArray, reported: &[bool], mut flaw: impl FnMut(usize, Flaw)) -> Vec<bool> {
    let view = Lines::new(lines);
    (0..lines.len())
        .map(|row| {
            if reported.get(row).copied().unwrap_or(false) {
                return false;
            }
            let found = if lines.is_null(row) {
                Some(Flaw::Null)
            } else {
                match view.vertices(row) {
                    0 => Some(Flaw::Empty),
                    1 => Some(Flaw::OneVertex),
                    _ if !sound(view.line(row), lines.coords().dim()) => Some(Flaw::NotFinite),
                    _ => None,
                }
            };
            if let Some(found) = found {
                flaw(row, found);
            }
            found.is_none()
        })
        .collect()
}

/// Read a geometry column as points, one array for each batch.
///
/// Each row that is not a point of finite coordinates is passed to `flaw`
/// with its number, counted through the whole column. An error means the
/// column as a whole cannot be read.
pub fn read_points<'a>(
    field: &Field,
    arrays: impl IntoIterator<Item = &'a ArrayRef>,
    mut flaw: impl FnMut(u64, Flaw),
) -> Result<Column<PointArray>, String> {
    let kind = geoarrow_type(field)?;
    let metadata = kind.metadata().clone();
    let mut read: Vec<(PointArray, Vec<bool>)> = Vec::new();
    let mut dimension = None;
    if is_wkb(&kind) {
        let mut decoded = Vec::new();
        let mut base = 0u64;
        for array in arrays {
            let batch = decode(array.as_ref(), false, &mut dimension, |row, found| {
                flaw(base + row as u64, found)
            })?;
            base += batch.rows.len() as u64;
            decoded.push(batch);
        }
        // the dimensions of the column are known only once every batch is decoded
        let known = dimension.unwrap_or(Dimension::XY);
        read.extend(
            decoded
                .into_iter()
                .map(|batch| batch.into_points(known, metadata.clone())),
        );
    } else if let GeoArrowType::Point(point_type) = &kind {
        dimension = Some(point_type.dimension());
        for array in arrays {
            let points = PointArray::try_from((array.as_ref(), point_type.clone()))
                .map_err(|error| format!("geometry column is not valid geoarrow.point: {error}"))?;
            read.push((points.into_coord_type(CoordType::Interleaved), Vec::new()));
        }
    } else {
        let name = extension_name(&kind);
        return Err(format!(
            "geometry column is encoded as {name} where points are needed"
        ));
    }
    let mut column = Column {
        batches: Vec::with_capacity(read.len()),
        ok: Vec::with_capacity(read.len()),
        dimension,
        metadata,
    };
    let mut base = 0u64;
    for (points, reported) in read {
        column.ok.push(check_points(&points, &reported, |row, found| {
            flaw(base + row as u64, found)
        }));
        base += points.len() as u64;
        column.batches.push(points);
    }
    Ok(column)
}

/// Read a geometry column as lines, one array for each batch.
///
/// Each row that is not a line of at least two vertices with finite
/// coordinates is passed to `flaw` with its number, counted through the
/// whole column. An error means the column as a whole cannot be read.
pub fn read_lines<'a>(
    field: &Field,
    arrays: impl IntoIterator<Item = &'a ArrayRef>,
    mut flaw: impl FnMut(u64, Flaw),
) -> Result<Column<LineStringArray>, String> {
    let kind = geoarrow_type(field)?;
    let metadata = kind.metadata().clone();
    let mut read: Vec<(LineStringArray, Vec<bool>)> = Vec::new();
    let mut dimension = None;
    if is_wkb(&kind) {
        let mut decoded = Vec::new();
        let mut base = 0u64;
        for array in arrays {
            let batch = decode(array.as_ref(), true, &mut dimension, |row, found| {
                flaw(base + row as u64, found)
            })?;
            base += batch.rows.len() as u64;
            decoded.push(batch);
        }
        let known = dimension.unwrap_or(Dimension::XY);
        read.extend(
            decoded
                .into_iter()
                .map(|batch| batch.into_lines(known, metadata.clone())),
        );
    } else if let GeoArrowType::LineString(line_type) = &kind {
        dimension = Some(line_type.dimension());
        for array in arrays {
            let lines = LineStringArray::try_from((array.as_ref(), line_type.clone()))
                .map_err(|error| format!("geometry column is not valid geoarrow.linestring: {error}"))?;
            read.push((lines.into_coord_type(CoordType::Interleaved), Vec::new()));
        }
    } else {
        let name = extension_name(&kind);
        return Err(format!(
            "geometry column is encoded as {name} where lines are needed"
        ));
    }
    let mut column = Column {
        batches: Vec::with_capacity(read.len()),
        ok: Vec::with_capacity(read.len()),
        dimension,
        metadata,
    };
    let mut base = 0u64;
    for (lines, reported) in read {
        column.ok.push(check_lines(&lines, &reported, |row, found| {
            flaw(base + row as u64, found)
        }));
        base += lines.len() as u64;
        column.batches.push(lines);
    }
    Ok(column)
}

// ---------------------------------------------------------------------------
// Writing WKB

/// Collects the rows of a WKB column as they are written.
struct WkbRows {
    bytes: Vec<u8>,
    ends: Vec<i32>,
}

impl WkbRows {
    fn new(rows: usize) -> Self {
        let mut ends = Vec::with_capacity(rows + 1);
        ends.push(0);
        Self {
            bytes: Vec::new(),
            ends,
        }
    }

    fn end_row(&mut self) -> Result<(), String> {
        let end = i32::try_from(self.bytes.len());
        self.ends
            .push(end.map_err(|_| "geometry column is too large to write as WKB in one batch")?);
        Ok(())
    }

    fn finish(mut self) -> BinaryArray {
        // the bytes grew as they were written: give back what was not used
        self.bytes.shrink_to_fit();
        BinaryArray::new(
            OffsetBuffer::new(ScalarBuffer::from(self.ends)),
            Buffer::from_vec(self.bytes),
            None,
        )
    }
}

const WRITE: WriteOptions = WriteOptions {
    endianness: Endianness::LittleEndian,
};

fn not_written(error: impl std::fmt::Display) -> String {
    format!("geometry column cannot be written as WKB: {error}")
}

/// Write the points of a network as little-endian ISO WKB.
pub fn points_to_wkb(points: &PointArray) -> Result<BinaryArray, String> {
    let mut rows = WkbRows::new(points.len());
    for point in points.iter_values() {
        write_point(&mut rows.bytes, &point.map_err(not_written)?, &WRITE).map_err(not_written)?;
        rows.end_row()?;
    }
    Ok(rows.finish())
}

/// Write the lines of a network as little-endian ISO WKB.
pub fn lines_to_wkb(lines: &LineStringArray) -> Result<BinaryArray, String> {
    let mut rows = WkbRows::new(lines.len());
    for line in lines.iter_values() {
        write_line_string(&mut rows.bytes, &line.map_err(not_written)?, &WRITE).map_err(not_written)?;
        rows.end_row()?;
    }
    Ok(rows.finish())
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use arrow::array::{Float64Array, LargeListArray, StructArray};
    use arrow::datatypes::{DataType, Fields};

    /// ISO WKB for a point (`kind` 1) or a line (`kind` 2), in either byte order.
    fn wkb(kind: u32, dimension: Dimension, numbers: &[f64], little: bool) -> Vec<u8> {
        let code = kind + 1000 * u32::from(has_z(dimension)) + 2000 * u32::from(has_m(dimension));
        let mut bytes = vec![u8::from(little)];
        let put = |bytes: &mut Vec<u8>, value: &[u8]| {
            if little {
                bytes.extend(value);
            } else {
                bytes.extend(value.iter().rev());
            }
        };
        put(&mut bytes, &code.to_le_bytes());
        if kind == 2 {
            put(
                &mut bytes,
                &((numbers.len() / dimension.size()) as u32).to_le_bytes(),
            );
        }
        for number in numbers {
            put(&mut bytes, &number.to_le_bytes());
        }
        bytes
    }

    fn wkb_field() -> Field {
        Field::new("geometry", DataType::Binary, true)
    }

    fn marked(data_type: DataType, name: &str) -> Field {
        let metadata = HashMap::from([("ARROW:extension:name".to_string(), name.to_string())]);
        Field::new("geometry", data_type, true).with_metadata(metadata)
    }

    fn binary(values: Vec<Option<Vec<u8>>>) -> ArrayRef {
        Arc::new(BinaryArray::from_iter(values))
    }

    /// Read lines, and return them with the flaws that were reported.
    fn lines(field: &Field, arrays: &[ArrayRef]) -> (Column<LineStringArray>, Vec<(u64, Flaw)>) {
        let mut flaws = Vec::new();
        let column = read_lines(field, arrays, |row, flaw| flaws.push((row, flaw))).unwrap();
        (column, flaws)
    }

    fn points(field: &Field, arrays: &[ArrayRef]) -> (Column<PointArray>, Vec<(u64, Flaw)>) {
        let mut flaws = Vec::new();
        let column = read_points(field, arrays, |row, flaw| flaws.push((row, flaw))).unwrap();
        (column, flaws)
    }

    #[test]
    fn wkb_is_decoded_in_either_byte_order_and_form() {
        let numbers: [f64; 6] = [0.0, 0.5, 2.0, 3.0, -4.0, 5.0];
        for dimension in [Dimension::XY, Dimension::XYZ, Dimension::XYM] {
            let used = &numbers[..2 * dimension.size()];
            // the extended form, with flags for Z and M and an SRID
            let flags = 0x8000_0000 * u32::from(has_z(dimension)) + 0x4000_0000 * u32::from(has_m(dimension));
            let mut extended = vec![1u8];
            extended.extend((2 | flags | 0x2000_0000).to_le_bytes());
            extended.extend(4326u32.to_le_bytes());
            extended.extend(2u32.to_le_bytes());
            extended.extend(used.iter().flat_map(|number| number.to_le_bytes()));
            let values = vec![
                Some(wkb(2, dimension, used, true)),
                Some(wkb(2, dimension, used, false)),
                Some(extended),
            ];
            let (column, flaws) = lines(&wkb_field(), &[binary(values)]);
            assert!(flaws.is_empty());
            assert_eq!(column.dimension, Some(dimension));
            let view = Lines::new(&column.batches[0]);
            assert_eq!((view.line(0), view.line(1), view.line(2)), (used, used, used));
            // written back, it is little-endian ISO WKB with every number
            let written = lines_to_wkb(&column.batches[0]).unwrap();
            assert_eq!(written.value(1), wkb(2, dimension, used, true));
        }
    }

    #[test]
    fn rows_that_cannot_be_decoded_or_used_are_reported_once() {
        let mut trailing = wkb(2, Dimension::XY, &[0.0, 0.0, 1.0, 1.0], true);
        trailing.push(0);
        let values = vec![
            Some(wkb(2, Dimension::XY, &[0.0, 0.0, 1.0, 1.0], true)),
            None,
            Some(wkb(1, Dimension::XY, &[0.0, 0.0], true)),
            Some(wkb(2, Dimension::XYZ, &[0.0, 0.0, 9.0, 1.0, 1.0, 9.0], true)),
            Some(trailing),
            Some(vec![1, 3, 0, 0, 0, 0, 0, 0, 0]),
            Some(wkb(2, Dimension::XY, &[0.0, 0.0], true)),
            Some(wkb(2, Dimension::XYZ, &[], true)),
            Some(wkb(2, Dimension::XY, &[0.0, 0.0, f64::NAN, 1.0], true)),
        ];
        let (column, flaws) = lines(
            &wkb_field(),
            &[binary(values[..4].to_vec()), binary(values[4..].to_vec())],
        );
        let mixed = Flaw::Mixed {
            found: Dimension::XYZ,
            first: Dimension::XY,
        };
        // decoding reports first, through the column; then the check reports what it finds
        assert_eq!(
            flaws,
            [
                (2, Flaw::Type("point")),
                (3, mixed),
                (4, Flaw::Malformed),
                (5, Flaw::Type("polygon")),
                (1, Flaw::Null),
                (6, Flaw::OneVertex),
                (7, Flaw::Empty),
                (8, Flaw::NotFinite),
            ]
        );
        assert_eq!(
            column.ok,
            [
                vec![true, false, false, false],
                vec![false, false, false, false, false]
            ]
        );
        assert_eq!(
            mixed.describe("line"),
            "XYZ coordinates where the first row has XY"
        );
    }

    #[test]
    fn points_are_decoded_with_the_dimensions_of_a_later_batch() {
        // the first batch has no point to tell the dimensions from
        let first = binary(vec![None]);
        let second = binary(vec![
            Some(wkb(1, Dimension::XYZM, &[1.0, 2.0, 3.0, 4.0], true)),
            Some(wkb(1, Dimension::XYZM, &[f64::NAN, f64::NAN, 0.0, 0.0], true)),
            Some(wkb(
                2,
                Dimension::XYZM,
                &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
                true,
            )),
        ]);
        let (column, flaws) = points(&wkb_field(), &[first, second]);
        assert_eq!(
            flaws,
            [(3, Flaw::Type("line")), (0, Flaw::Null), (2, Flaw::Empty)]
        );
        assert_eq!(column.dimension, Some(Dimension::XYZM));
        assert_eq!(column.batches[0].coords().dim(), Dimension::XYZM);
        assert_eq!(point(&column.batches[1], 0), [1.0, 2.0, 3.0, 4.0]);
        let written = points_to_wkb(&column.batches[1].slice(0, 1)).unwrap();
        assert_eq!(
            written.value(0),
            wkb(1, Dimension::XYZM, &[1.0, 2.0, 3.0, 4.0], true)
        );
    }

    #[test]
    fn geoarrow_is_read_in_either_layout_and_when_sliced() {
        let column = |values: Vec<f64>| Arc::new(Float64Array::from(values)) as ArrayRef;
        let fields = Fields::from(
            ["x", "y", "z"]
                .map(|name| Field::new(name, DataType::Float64, false))
                .to_vec(),
        );
        let columns = vec![
            column(vec![0.0, 1.0, 2.0, 3.0]),
            column(vec![5.0, 6.0, 7.0, 8.0]),
            column(vec![0.1, 0.2, 0.3, f64::INFINITY]),
        ];
        let separated: ArrayRef = Arc::new(StructArray::new(fields.clone(), columns, None));
        let field = marked(separated.data_type().clone(), "geoarrow.point");
        let (read, flaws) = points(&field, &[separated.slice(1, 3)]);
        assert_eq!(flaws, [(2, Flaw::NotFinite)]);
        assert_eq!(read.dimension, Some(Dimension::XYZ));
        assert_eq!(point(&read.batches[0], 0), [1.0, 6.0, 0.2]);

        // lines over the same coordinates, in a large list: two vertices, none, one, and a null row
        let item = Arc::new(Field::new("vertices", DataType::Struct(fields), false));
        let offsets = OffsetBuffer::new(ScalarBuffer::from(vec![0i64, 2, 2, 3, 3]));
        let nulls = NullBuffer::from(vec![true, true, true, false]);
        let list: ArrayRef = Arc::new(LargeListArray::new(item, offsets, separated, Some(nulls)));
        let field = marked(list.data_type().clone(), "geoarrow.linestring");
        let (read, flaws) = lines(&field, &[list.slice(0, 2), list.slice(2, 2)]);
        assert_eq!(flaws, [(1, Flaw::Empty), (2, Flaw::OneVertex), (3, Flaw::Null)]);
        assert_eq!(
            Lines::new(&read.batches[0]).line(0),
            [0.0, 5.0, 0.1, 1.0, 6.0, 0.2]
        );
        assert_eq!(Lines::new(&read.batches[1]).line(0), [2.0, 7.0, 0.3]);
    }

    #[test]
    fn columns_that_are_not_what_is_wanted_are_refused() {
        let refused = |field: &Field| read_lines(field, &[], |_, _| ()).err().unwrap();
        let point_type = point_field("geometry", Dimension::XY, Arc::default());
        assert_eq!(
            refused(&point_type),
            "geometry column is encoded as geoarrow.point where lines are needed"
        );
        let list = DataType::new_list(DataType::Float64, false);
        assert_eq!(
            refused(&Field::new("geometry", list, true)),
            "geometry column has type List(non-null Float64), which is not geometry"
        );
        let line_type = line_field("geometry", Dimension::XYM, Arc::default());
        let error = read_points(&line_type, &[], |_, _| ()).err().unwrap();
        assert_eq!(
            error,
            "geometry column is encoded as geoarrow.linestring where points are needed"
        );
    }

    #[test]
    fn the_geometry_column_is_the_first_marked_as_geoarrow() {
        let schema = Schema::new(vec![
            Field::new("id", DataType::UInt64, false),
            Field::new("geometry", DataType::Binary, true),
            marked(DataType::Binary, "geoarrow.wkb").with_name("shape"),
            marked(DataType::Binary, "geoarrow.wkb").with_name("other"),
        ]);
        assert_eq!(column(&schema), Some(2));
        assert_eq!(
            column(&Schema::new(vec![Field::new("geometry", DataType::Binary, true)])),
            None
        );
        assert_eq!(place_key(&[-0.0, 1.0]), place_key(&[0.0, 1.0]));
        assert_ne!(place_key(&[0.0, 1.0, 2.0]), place_key(&[0.0, 1.0, 3.0]));
        assert_eq!(place(Dimension::XYZM), Dimension::XYZ);
        assert_eq!(place(Dimension::XYM), Dimension::XY);
    }
}
