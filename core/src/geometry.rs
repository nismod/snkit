//! Read and write the geometry column of a table.
//!
//! A loose network stores a geometry column as it is given. A strict network
//! holds points and lines as GeoArrow with interleaved coordinates. This
//! module finds the geometry column, reads points and lines from well-known
//! binary (WKB) or GeoArrow, builds the GeoArrow arrays of a strict network,
//! and writes those arrays as WKB.
//!
//! The `geoarrow-schema` crate says what a field holds, and gives the types
//! and fields of a strict network. The `wkb` crate reads and writes WKB. What
//! is left here is the reading of rows one by one, so that every row that
//! cannot be a point or a line is reported, and the reading of GeoArrow
//! arrays.
//!
//! Coordinates are XY, and may also have Z, M or both. Z is part of where a
//! vertex is. M is a measure carried with the vertex, and is never part of
//! where it is.

use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, BinaryArray, BinaryViewArray, FixedSizeListArray, Float64Array, LargeBinaryArray,
    LargeListArray, ListArray, StructArray,
};
use arrow::buffer::{Buffer, OffsetBuffer, ScalarBuffer};
use arrow::datatypes::{DataType, Field, Schema};
use geo_traits::{
    CoordTrait, GeometryTrait, GeometryType, LineStringTrait, PointTrait, UnimplementedGeometryCollection,
    UnimplementedLine, UnimplementedMultiLineString, UnimplementedMultiPoint, UnimplementedMultiPolygon,
    UnimplementedPolygon, UnimplementedRect, UnimplementedTriangle,
};
use geoarrow_schema::{CoordType, LineStringType, Metadata, PointType, WkbType};
pub use geoarrow_schema::{Dimension, GeoArrowType};
use wkb::writer::{write_geometry, WriteOptions};
use wkb::Endianness;

/// The position of the geometry column of a table.
///
/// With `name`, it is the column of that name. Otherwise it is the first
/// column with a GeoArrow extension name, or else a column named `geometry`.
pub fn find(schema: &Schema, name: Option<&str>) -> Result<Option<usize>, String> {
    if let Some(name) = name {
        return match schema.index_of(name) {
            Ok(index) => Ok(Some(index)),
            Err(_) => Err(format!("no geometry column named '{name}'")),
        };
    }
    let extension = schema.fields().iter().position(|field| {
        field
            .extension_type_name()
            .is_some_and(|name| name.starts_with("geoarrow."))
    });
    Ok(extension.or_else(|| schema.index_of("geometry").ok()))
}

/// What a geometry field holds: its encoding, its coordinate reference
/// system and, for an encoding other than WKB, its dimensions.
///
/// A field with a GeoArrow extension name holds what the name says. A field
/// without one is taken as geometry only where `geoarrow-schema` can tell
/// what it holds from its type: binary as WKB, and a fixed size list or a
/// struct of numbers as points. A list is not taken as lines.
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

/// The coordinate reference system recorded on a geometry field, if any.
pub fn crs(field: &Field) -> Option<serde_json::Value> {
    geoarrow_type(field).ok()?.metadata().crs().crs_value().cloned()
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

/// Why a row cannot be a point or a line of a strict network.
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

/// The points of one batch of a column. `coords` holds `size` numbers for
/// each row. A row that is not `ok` was reported as a flaw and its
/// coordinates mean nothing.
pub struct Points {
    pub coords: ScalarBuffer<f64>,
    pub size: usize,
    pub ok: Vec<bool>,
}

impl Points {
    /// The numbers of point `i`.
    pub fn point(&self, i: usize) -> &[f64] {
        &self.coords[self.size * i..self.size * (i + 1)]
    }
}

/// The lines of one batch of a column. Line `i` has the vertices from
/// `offsets[i]` up to `offsets[i + 1]`, and `coords` holds `size` numbers
/// for each vertex. A row that is not `ok` was reported as a flaw.
pub struct Lines {
    pub coords: ScalarBuffer<f64>,
    pub offsets: Vec<i32>,
    pub size: usize,
    pub ok: Vec<bool>,
}

impl Lines {
    /// The numbers of line `i`, vertex after vertex.
    pub fn line(&self, i: usize) -> &[f64] {
        &self.coords[self.size * self.offsets[i] as usize..self.size * self.offsets[i + 1] as usize]
    }
}

/// A geometry column as it was read, batch by batch.
pub struct Column<T> {
    pub batches: Vec<T>,
    /// The dimensions of the rows, or `None` if the column is WKB and no row
    /// could be read.
    pub dimension: Option<Dimension>,
}

// ---------------------------------------------------------------------------
// WKB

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

    /// Whether these are the numbers of an empty point: X and Y are both
    /// not a number.
    fn is_empty_point(&self) -> bool {
        self.iter().take(2).all(f64::is_nan)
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

/// Check the dimensions of a row against those of the first row, which this
/// row sets if it is the first.
fn same_dimensions(first: &mut Option<Dimension>, found: Dimension) -> Result<(), Flaw> {
    match *first.get_or_insert(found) {
        first if first == found => Ok(()),
        first => Err(Flaw::Mixed { found, first }),
    }
}

// ---------------------------------------------------------------------------
// GeoArrow

/// The values of an array of numbers. A null is read as not a number, so
/// that its row is reported as not finite.
fn floats(array: &ArrayRef) -> Option<ScalarBuffer<f64>> {
    let values = array.as_any().downcast_ref::<Float64Array>()?;
    Some(match values.nulls() {
        None => values.values().clone(),
        Some(_) => values.iter().map(|value| value.unwrap_or(f64::NAN)).collect(),
    })
}

/// Interleaved coordinates from an array of GeoArrow coordinates. The array
/// is checked against the layout and dimensions that its field gives.
fn interleaved(
    array: &dyn Array,
    coord_type: CoordType,
    dimension: Dimension,
) -> Result<ScalarBuffer<f64>, String> {
    let unsupported = || {
        format!(
            "geometry column has coordinates of type {}, which are not {dimension} numbers",
            array.data_type()
        )
    };
    let size = dimension.size();
    match coord_type {
        CoordType::Interleaved => {
            let list = array.as_any().downcast_ref::<FixedSizeListArray>();
            let list = list
                .filter(|list| list.value_length() as usize == size)
                .ok_or_else(unsupported)?;
            let values = floats(list.values()).ok_or_else(unsupported)?;
            Ok(values.slice(list.value_offset_at(0), size * list.len()))
        }
        CoordType::Separated => {
            let parts = array.as_any().downcast_ref::<StructArray>();
            let parts = parts.ok_or_else(unsupported)?;
            let names = [
                Some("x"),
                Some("y"),
                has_z(dimension).then_some("z"),
                has_m(dimension).then_some("m"),
            ];
            let mut columns = Vec::with_capacity(size);
            for name in names.into_iter().flatten() {
                let column = parts.column_by_name(name).and_then(floats);
                columns.push(column.ok_or_else(unsupported)?);
            }
            let mut coords = Vec::with_capacity(size * parts.len());
            for row in 0..parts.len() {
                coords.extend(columns.iter().map(|column| column[row]));
            }
            Ok(coords.into())
        }
    }
}

/// The offsets of a list column, starting from zero, and its values.
fn list_parts(array: &dyn Array) -> Result<(Vec<i32>, ArrayRef), String> {
    let any = array.as_any();
    if let Some(list) = any.downcast_ref::<ListArray>() {
        let offsets = list.value_offsets();
        let (first, last) = (offsets[0], offsets[offsets.len() - 1]);
        let values = list.values().slice(first as usize, (last - first) as usize);
        return Ok((offsets.iter().map(|&o| o - first).collect(), values));
    }
    if let Some(list) = any.downcast_ref::<LargeListArray>() {
        let offsets = list.value_offsets();
        let (first, last) = (offsets[0], offsets[offsets.len() - 1]);
        if last - first > i32::MAX as i64 {
            return Err("geometry column has more than 2^31 vertices in one batch".to_string());
        }
        let values = list.values().slice(first as usize, (last - first) as usize);
        return Ok((offsets.iter().map(|&o| (o - first) as i32).collect(), values));
    }
    Err(format!(
        "geometry column has type {}, which is not a list of coordinates",
        array.data_type()
    ))
}

// ---------------------------------------------------------------------------
// Reading

/// Whether a column of this type holds WKB.
fn is_wkb(kind: &GeoArrowType) -> bool {
    use GeoArrowType::{LargeWkb, Wkb, WkbView};
    matches!(kind, Wkb(_) | LargeWkb(_) | WkbView(_))
}

/// The error for a column whose encoding cannot hold `want`, which is "points" or "lines".
fn other_encoding(kind: &GeoArrowType, want: &str) -> String {
    let name = extension_name(kind);
    format!("geometry column is encoded as {name} where {want} are needed")
}

fn finite(numbers: &[f64]) -> bool {
    numbers.iter().all(|number| number.is_finite())
}

/// Read one batch of a column as points: GeoArrow points if `kind` says so,
/// and otherwise WKB. `first` is the dimensions of the first row of the
/// column, once a row has been read.
fn points_of(
    array: &dyn Array,
    kind: &GeoArrowType,
    first: &mut Option<Dimension>,
    mut flaw: impl FnMut(usize, Flaw),
) -> Result<Points, String> {
    let mut ok = Vec::with_capacity(array.len());
    let coords = if let GeoArrowType::Point(point) = kind {
        let coords = interleaved(array, point.coord_type(), point.dimension())?;
        let size = point.dimension().size();
        for row in 0..array.len() {
            let found = if array.is_null(row) {
                Some(Flaw::Null)
            } else if coords[size * row].is_nan() && coords[size * row + 1].is_nan() {
                Some(Flaw::Empty)
            } else {
                None
            };
            if let Some(found) = found {
                flaw(row, found);
            }
            ok.push(found.is_none());
        }
        coords
    } else {
        let mut read = Vec::new();
        each_binary(array, |value| {
            let found = match value.map(parse) {
                None => Err(Flaw::Null),
                Some(Ok(Parsed::Point(numbers))) if numbers.is_empty_point() => Err(Flaw::Empty),
                Some(Ok(Parsed::Point(numbers))) => {
                    same_dimensions(first, numbers.dimension).map(|()| read.extend(numbers.iter()))
                }
                Some(Ok(Parsed::Line(_))) => Err(Flaw::Type("line")),
                Some(Err(found)) => Err(found),
            };
            if let Err(found) = found {
                flaw(ok.len(), found);
            }
            ok.push(found.is_ok());
        })?;
        // only the points were read: keep a place for every row
        let size = first.map_or(2, |first| first.size());
        if read.len() != size * ok.len() {
            let mut points = read.chunks_exact(size);
            let mut every_row = Vec::with_capacity(size * ok.len());
            for &ok in &ok {
                match ok.then(|| points.next()).flatten() {
                    Some(point) => every_row.extend_from_slice(point),
                    None => every_row.extend(std::iter::repeat_n(f64::NAN, size)),
                }
            }
            read = every_row;
        }
        ScalarBuffer::from(read)
    };
    let size = first.map_or(2, |first| first.size());
    let mut points = Points { coords, size, ok };
    for row in 0..points.ok.len() {
        if points.ok[row] && !finite(points.point(row)) {
            flaw(row, Flaw::NotFinite);
            points.ok[row] = false;
        }
    }
    Ok(points)
}

/// Read one batch of a column as lines: GeoArrow lines if `kind` says so,
/// and otherwise WKB. `first` is the dimensions of the first row of the
/// column, once a row has been read.
fn lines_of(
    array: &dyn Array,
    kind: &GeoArrowType,
    first: &mut Option<Dimension>,
    mut flaw: impl FnMut(usize, Flaw),
) -> Result<Lines, String> {
    let mut ok = Vec::with_capacity(array.len());
    let (coords, offsets) = if let GeoArrowType::LineString(line) = kind {
        let (offsets, vertices) = list_parts(array)?;
        if vertices.null_count() > 0 {
            return Err("geometry column has lines with null vertices".to_string());
        }
        let coords = interleaved(vertices.as_ref(), line.coord_type(), line.dimension())?;
        for row in 0..array.len() {
            let found = if array.is_null(row) {
                Some(Flaw::Null)
            } else {
                match offsets[row + 1] - offsets[row] {
                    0 => Some(Flaw::Empty),
                    1 => Some(Flaw::OneVertex),
                    _ => None,
                }
            };
            if let Some(found) = found {
                flaw(row, found);
            }
            ok.push(found.is_none());
        }
        (coords, offsets)
    } else {
        let mut read = Vec::new();
        let mut offsets = vec![0];
        let mut vertices = 0usize;
        each_binary(array, |value| {
            let found = match value.map(parse) {
                None => Some(Flaw::Null),
                Some(Ok(Parsed::Line(numbers))) if numbers.bytes.is_empty() => Some(Flaw::Empty),
                Some(Ok(Parsed::Line(numbers))) => match same_dimensions(first, numbers.dimension) {
                    Err(found) => Some(found),
                    Ok(()) => {
                        let before = read.len();
                        read.extend(numbers.iter());
                        let count = (read.len() - before) / numbers.dimension.size();
                        vertices += count;
                        (count == 1).then_some(Flaw::OneVertex)
                    }
                },
                Some(Ok(Parsed::Point(_))) => Some(Flaw::Type("point")),
                Some(Err(found)) => Some(found),
            };
            offsets.push(i32::try_from(vertices).unwrap_or(i32::MAX));
            if let Some(found) = found {
                flaw(ok.len(), found);
            }
            ok.push(found.is_none());
        })?;
        if i32::try_from(vertices).is_err() {
            return Err("geometry column has more than 2^31 vertices in one batch".to_string());
        }
        (ScalarBuffer::from(read), offsets)
    };
    let size = first.map_or(2, |first| first.size());
    let mut lines = Lines {
        coords,
        offsets,
        size,
        ok,
    };
    for row in 0..lines.ok.len() {
        if lines.ok[row] && !finite(lines.line(row)) {
            flaw(row, Flaw::NotFinite);
            lines.ok[row] = false;
        }
    }
    Ok(lines)
}

/// Read a column as points, from its field and its array in each batch.
///
/// Each row that is not a point of finite coordinates with the dimensions of
/// the first row is passed to `flaw`, with its row number in the column. An
/// error means the column as a whole cannot be read. A GeoArrow encoding
/// fixes the dimensions of every row. The rows of WKB each state their own.
pub fn read_points<'a>(
    field: &Field,
    arrays: impl IntoIterator<Item = &'a ArrayRef>,
    mut flaw: impl FnMut(usize, Flaw),
) -> Result<Column<Points>, String> {
    let kind = geoarrow_type(field)?;
    if !(is_wkb(&kind) || matches!(kind, GeoArrowType::Point(_))) {
        return Err(other_encoding(&kind, "points"));
    }
    let (mut batches, mut dimension, mut base) = (Vec::new(), kind.dimension(), 0);
    for array in arrays {
        let report = |row, found| flaw(base + row, found);
        batches.push(points_of(array.as_ref(), &kind, &mut dimension, report)?);
        base += array.len();
    }
    Ok(Column { batches, dimension })
}

/// Read a column as lines, from its field and its array in each batch.
///
/// Each row that is not a line of at least two vertices and finite
/// coordinates with the dimensions of the first row is passed to `flaw`,
/// with its row number in the column. An error means the column as a whole
/// cannot be read.
pub fn read_lines<'a>(
    field: &Field,
    arrays: impl IntoIterator<Item = &'a ArrayRef>,
    mut flaw: impl FnMut(usize, Flaw),
) -> Result<Column<Lines>, String> {
    let kind = geoarrow_type(field)?;
    if !(is_wkb(&kind) || matches!(kind, GeoArrowType::LineString(_))) {
        return Err(other_encoding(&kind, "lines"));
    }
    let (mut batches, mut dimension, mut base) = (Vec::new(), kind.dimension(), 0);
    for array in arrays {
        let report = |row, found| flaw(base + row, found);
        batches.push(lines_of(array.as_ref(), &kind, &mut dimension, report)?);
        base += array.len();
    }
    Ok(Column { batches, dimension })
}

// ---------------------------------------------------------------------------
// The geometry of a strict network

/// The GeoArrow metadata of a field, which holds its coordinate reference system.
fn metadata(source: &Field) -> Arc<Metadata> {
    geoarrow_type(source).map_or_else(|_| Arc::default(), |kind| kind.metadata().clone())
}

fn point_type(dimension: Dimension, metadata: Arc<Metadata>) -> PointType {
    PointType::new(dimension, metadata).with_coord_type(CoordType::Interleaved)
}

fn line_type(dimension: Dimension, metadata: Arc<Metadata>) -> LineStringType {
    LineStringType::new(dimension, metadata).with_coord_type(CoordType::Interleaved)
}

fn coordinates(coords: ScalarBuffer<f64>, dimension: Dimension) -> FixedSizeListArray {
    let DataType::FixedSizeList(field, size) = point_type(dimension, Arc::default()).data_type() else {
        unreachable!("interleaved coordinates are a fixed size list");
    };
    FixedSizeListArray::new(field, size, Arc::new(Float64Array::new(coords, None)), None)
}

/// A GeoArrow point array from interleaved coordinates.
pub fn point_array(coords: impl Into<ScalarBuffer<f64>>, dimension: Dimension) -> ArrayRef {
    Arc::new(coordinates(coords.into(), dimension))
}

/// A GeoArrow line array from interleaved coordinates and the offsets of each line.
pub fn line_array(coords: impl Into<ScalarBuffer<f64>>, offsets: Vec<i32>, dimension: Dimension) -> ArrayRef {
    let DataType::List(field) = line_type(dimension, Arc::default()).data_type() else {
        unreachable!("lines are a list");
    };
    let offsets = OffsetBuffer::new(ScalarBuffer::from(offsets));
    let vertices = Arc::new(coordinates(coords.into(), dimension));
    Arc::new(ListArray::new(field, offsets, vertices, None))
}

/// A field with the name of `source` that holds `kind`. It keeps the
/// metadata of `source` that is not about its extension type.
fn geometry_field(source: &Field, kind: GeoArrowType, nullable: bool) -> Field {
    let field = kind.to_field(source.name(), nullable);
    let mut metadata = field.metadata().clone();
    for (key, value) in source.metadata() {
        if !key.starts_with("ARROW:extension:") {
            metadata.insert(key.clone(), value.clone());
        }
    }
    field.with_metadata(metadata)
}

/// The field of a strict point column. It keeps the name and CRS of `source`.
pub fn point_field(source: &Field, dimension: Dimension) -> Field {
    geometry_field(source, point_type(dimension, metadata(source)).into(), false)
}

/// The field of a strict line column. It keeps the name and CRS of `source`.
pub fn line_field(source: &Field, dimension: Dimension) -> Field {
    geometry_field(source, line_type(dimension, metadata(source)).into(), false)
}

/// The field of a WKB column. It keeps the name and CRS of `source`.
pub fn wkb_field(source: &Field) -> Field {
    let wkb = GeoArrowType::Wkb(WkbType::new(metadata(source)));
    geometry_field(source, wkb, source.is_nullable())
}

/// The dimensions of a strict point or line column, from its field.
pub fn strict_dimension(field: &Field) -> Option<Dimension> {
    match geoarrow_type(field).ok()? {
        kind @ (GeoArrowType::Point(_) | GeoArrowType::LineString(_)) => kind.dimension(),
        _ => None,
    }
}

/// The coordinates of a strict point column, or of the vertices of a strict line column.
pub fn strict_coordinates(array: &dyn Array) -> Option<&[f64]> {
    let list = array.as_any().downcast_ref::<FixedSizeListArray>()?;
    let values = list.values().as_any().downcast_ref::<Float64Array>()?;
    let start = list.value_offset_at(0);
    Some(&values.values()[start..start + list.value_length() as usize * list.len()])
}

/// A vertex, as the WKB writer reads it.
struct Vertex<'a> {
    numbers: &'a [f64],
    dimension: Dimension,
}

impl CoordTrait for Vertex<'_> {
    type T = f64;

    fn dim(&self) -> geo_traits::Dimensions {
        self.dimension.into()
    }

    fn x(&self) -> f64 {
        self.numbers[0]
    }

    fn y(&self) -> f64 {
        self.numbers[1]
    }

    fn nth_or_panic(&self, n: usize) -> f64 {
        self.numbers[n]
    }
}

/// A point or a line of a strict column, as the WKB writer reads it.
/// `numbers` holds the numbers of the point, or of each vertex of the line.
struct Shape<'a> {
    numbers: &'a [f64],
    dimension: Dimension,
    is_line: bool,
}

impl<'a> Shape<'a> {
    fn vertex(&self, i: usize) -> Vertex<'a> {
        let size = self.dimension.size();
        Vertex {
            numbers: &self.numbers[size * i..size * (i + 1)],
            dimension: self.dimension,
        }
    }
}

impl<'a> GeometryTrait for Shape<'a> {
    type T = f64;
    type PointType<'b>
        = Shape<'a>
    where
        Self: 'b;
    type LineStringType<'b>
        = Shape<'a>
    where
        Self: 'b;
    type PolygonType<'b>
        = UnimplementedPolygon<f64>
    where
        Self: 'b;
    type MultiPointType<'b>
        = UnimplementedMultiPoint<f64>
    where
        Self: 'b;
    type MultiLineStringType<'b>
        = UnimplementedMultiLineString<f64>
    where
        Self: 'b;
    type MultiPolygonType<'b>
        = UnimplementedMultiPolygon<f64>
    where
        Self: 'b;
    type GeometryCollectionType<'b>
        = UnimplementedGeometryCollection<f64>
    where
        Self: 'b;
    type RectType<'b>
        = UnimplementedRect<f64>
    where
        Self: 'b;
    type TriangleType<'b>
        = UnimplementedTriangle<f64>
    where
        Self: 'b;
    type LineType<'b>
        = UnimplementedLine<f64>
    where
        Self: 'b;

    fn dim(&self) -> geo_traits::Dimensions {
        self.dimension.into()
    }

    fn as_type(
        &self,
    ) -> GeometryType<
        '_,
        Shape<'a>,
        Shape<'a>,
        UnimplementedPolygon<f64>,
        UnimplementedMultiPoint<f64>,
        UnimplementedMultiLineString<f64>,
        UnimplementedMultiPolygon<f64>,
        UnimplementedGeometryCollection<f64>,
        UnimplementedRect<f64>,
        UnimplementedTriangle<f64>,
        UnimplementedLine<f64>,
    > {
        if self.is_line {
            GeometryType::LineString(self)
        } else {
            GeometryType::Point(self)
        }
    }
}

impl<'a> PointTrait for Shape<'a> {
    type CoordType<'b>
        = Vertex<'a>
    where
        Self: 'b;

    fn coord(&self) -> Option<Vertex<'a>> {
        Some(self.vertex(0))
    }
}

impl<'a> LineStringTrait for Shape<'a> {
    type CoordType<'b>
        = Vertex<'a>
    where
        Self: 'b;

    fn num_coords(&self) -> usize {
        self.numbers.len() / self.dimension.size()
    }

    unsafe fn coord_unchecked(&self, i: usize) -> Vertex<'a> {
        self.vertex(i)
    }
}

/// Write a strict point or line column as little-endian ISO WKB, with the
/// writer of the `wkb` crate.
pub fn to_wkb(array: &dyn Array, kind: &GeoArrowType) -> Result<BinaryArray, String> {
    let options = WriteOptions {
        endianness: Endianness::LittleEndian,
    };
    let mut bytes = Vec::new();
    let mut ends = Vec::with_capacity(array.len() + 1);
    ends.push(0i32);
    let mut write = |numbers: &[f64], dimension: Dimension, is_line: bool| -> Result<(), String> {
        let shape = Shape {
            numbers,
            dimension,
            is_line,
        };
        write_geometry(&mut bytes, &shape, &options).map_err(|error| error.to_string())?;
        let end = i32::try_from(bytes.len());
        ends.push(end.map_err(|_| "geometry column is too large to write as WKB in one batch")?);
        Ok(())
    };
    match kind {
        GeoArrowType::Point(point) => {
            let coords = strict_coordinates(array).ok_or("geometry column is not a strict point column")?;
            for numbers in coords.chunks_exact(point.dimension().size()) {
                write(numbers, point.dimension(), false)?;
            }
        }
        GeoArrowType::LineString(line) => {
            let list = array.as_any().downcast_ref::<ListArray>();
            let list = list.ok_or("geometry column is not a strict line column")?;
            let coords = strict_coordinates(list.values().as_ref())
                .ok_or("geometry column is not a strict line column")?;
            let size = line.dimension().size();
            for pair in list.value_offsets().windows(2) {
                let (start, end) = (pair[0] as usize, pair[1] as usize);
                write(&coords[size * start..size * end], line.dimension(), true)?;
            }
        }
        _ => return Err("only strict point and line columns can be written as WKB".to_string()),
    }
    // the bytes grew as they were written: give back what was not used
    bytes.shrink_to_fit();
    Ok(BinaryArray::new(
        OffsetBuffer::new(ScalarBuffer::from(ends)),
        Buffer::from_vec(bytes),
        None,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::datatypes::Fields;
    use std::collections::HashMap;

    const EXTENSION_NAME: &str = "ARROW:extension:name";
    const EXTENSION_METADATA: &str = "ARROW:extension:metadata";

    /// ISO WKB for a point or a line, in either byte order.
    fn wkb(kind: u32, dimension: Dimension, numbers: &[f64], little: bool) -> Vec<u8> {
        let mut bytes = vec![u8::from(little)];
        let put = |bytes: &mut Vec<u8>, value: &[u8]| {
            if little {
                bytes.extend(value);
            } else {
                bytes.extend(value.iter().rev());
            }
        };
        let code = kind + 1000 * u32::from(has_z(dimension)) + 2000 * u32::from(has_m(dimension));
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

    fn wkb_point(x: f64, y: f64) -> Vec<u8> {
        wkb(1, Dimension::XY, &[x, y], true)
    }

    fn wkb_line(numbers: &[f64]) -> Vec<u8> {
        wkb(2, Dimension::XY, numbers, true)
    }

    /// The type of a column of WKB.
    fn wkb_type() -> GeoArrowType {
        geoarrow_type(&Field::new("geometry", DataType::Binary, true)).unwrap()
    }

    /// The type of a strict column of points or lines.
    fn strict_type(lines: bool, dimension: Dimension) -> GeoArrowType {
        if lines {
            line_type(dimension, Arc::default()).into()
        } else {
            point_type(dimension, Arc::default()).into()
        }
    }

    fn flaws_of_points(array: &dyn Array, kind: &GeoArrowType) -> (Points, Vec<(usize, Flaw)>) {
        let mut flaws = Vec::new();
        let mut first = kind.dimension();
        let points = points_of(array, kind, &mut first, |row, flaw| flaws.push((row, flaw))).unwrap();
        (points, flaws)
    }

    fn flaws_of_lines(array: &dyn Array, kind: &GeoArrowType) -> (Lines, Vec<(usize, Flaw)>) {
        let mut flaws = Vec::new();
        let mut first = kind.dimension();
        let lines = lines_of(array, kind, &mut first, |row, flaw| flaws.push((row, flaw))).unwrap();
        (lines, flaws)
    }

    #[test]
    fn wkb_points_are_read_and_other_rows_reported() {
        let mut long = wkb_point(3.0, 4.0);
        long.push(0);
        let values: Vec<Option<Vec<u8>>> = vec![
            Some(wkb_point(1.5, -2.0)),
            None,
            Some(wkb_line(&[0.0, 0.0, 1.0, 1.0])),
            Some(wkb_point(f64::NAN, f64::NAN)),
            Some(wkb(1, Dimension::XYZ, &[0.0, 0.0, 9.0], true)),
            Some(vec![1, 1, 0]),
            Some(vec![1, 3, 0, 0, 0, 0, 0, 0, 0]),
            Some(wkb_point(f64::INFINITY, 0.0)),
            Some(long),
            // a compound curve, which is a kind of geometry that the reader does not know
            Some(vec![1, 9, 0, 0, 0, 0, 0, 0, 0]),
        ];
        let array = BinaryArray::from_iter(values);
        let (points, flaws) = flaws_of_points(&array, &wkb_type());
        assert_eq!(points.point(0), [1.5, -2.0]);
        assert_eq!(points.size, 2);
        assert_eq!(
            points.ok,
            [true, false, false, false, false, false, false, false, false, false]
        );
        let mixed = Flaw::Mixed {
            found: Dimension::XYZ,
            first: Dimension::XY,
        };
        assert_eq!(
            flaws,
            [
                (1, Flaw::Null),
                (2, Flaw::Type("line")),
                (3, Flaw::Empty),
                (4, mixed),
                (5, Flaw::Malformed),
                (6, Flaw::Type("polygon")),
                (8, Flaw::Malformed),
                (9, Flaw::Malformed),
                (7, Flaw::NotFinite),
            ]
        );
        assert_eq!(
            mixed.describe("point"),
            "XYZ coordinates where the first row has XY"
        );
    }

    #[test]
    fn wkb_lines_are_read_in_either_byte_order() {
        let numbers = [0.0, 0.5, 2.0, 3.0, -4.0, 5.0];
        let mut short = wkb_line(&numbers[..2]);
        short[5] = 2;
        let values: Vec<Option<Vec<u8>>> = vec![
            Some(wkb_line(&numbers)),
            Some(wkb(2, Dimension::XY, &numbers[..4], false)),
            Some(wkb_line(&numbers[..2])),
            Some(wkb_line(&[])),
            Some(wkb_point(0.0, 0.0)),
            Some(short),
            Some(wkb_line(&[0.0, 0.0, f64::NAN, 1.0])),
        ];
        let array = LargeBinaryArray::from_iter(values);
        let kind = geoarrow_type(&Field::new("geometry", DataType::LargeBinary, true)).unwrap();
        let (lines, flaws) = flaws_of_lines(&array, &kind);
        assert_eq!(lines.line(0), numbers);
        assert_eq!(lines.line(1), &numbers[..4]);
        assert_eq!(lines.ok, [true, true, false, false, false, false, false]);
        assert_eq!(
            flaws,
            [
                (2, Flaw::OneVertex),
                (3, Flaw::Empty),
                (4, Flaw::Type("point")),
                (5, Flaw::Malformed),
                (6, Flaw::NotFinite),
            ]
        );
    }

    #[test]
    fn z_and_m_are_read_from_either_form_of_wkb() {
        let numbers = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
        for (dimension, flags) in [
            (Dimension::XYZ, 0x8000_0000u32),
            (Dimension::XYM, 0x4000_0000),
            (Dimension::XYZM, 0xc000_0000),
        ] {
            let used = &numbers[..2 * dimension.size()];
            let iso = wkb(2, dimension, used, false);
            // the extended form, with an SRID
            let mut extended = vec![1u8];
            extended.extend((2 | flags | 0x2000_0000).to_le_bytes());
            extended.extend(4326u32.to_le_bytes());
            extended.extend(2u32.to_le_bytes());
            extended.extend(used.iter().flat_map(|number| number.to_le_bytes()));
            let array = BinaryArray::from_iter_values([iso, extended]);
            let field = Field::new("geometry", DataType::Binary, true);
            let mut flaws = Vec::new();
            let column = [Arc::new(array) as ArrayRef];
            let read = read_lines(&field, &column, |row, flaw| flaws.push((row, flaw))).unwrap();
            assert!(flaws.is_empty());
            assert_eq!(read.dimension, Some(dimension));
            let lines = read.batches.into_iter().next().unwrap();
            assert_eq!((lines.line(0), lines.line(1)), (used, used));

            // as a strict column it is written back as ISO WKB with every number
            let strict = line_array(lines.coords, lines.offsets, dimension);
            let written = to_wkb(strict.as_ref(), &strict_type(true, dimension)).unwrap();
            assert_eq!(written.value(0), wkb(2, dimension, used, true));
            let strict_field = line_field(&field, dimension);
            assert_eq!(strict_dimension(&strict_field), Some(dimension));
            assert_eq!(strict_field.data_type(), strict.data_type());
        }
    }

    #[test]
    fn every_row_has_the_dimensions_of_the_first() {
        let values = [
            wkb(2, Dimension::XYZ, &[0.0, 0.0, 1.0, 1.0, 1.0, 1.0], true),
            wkb_line(&[0.0, 0.0, 1.0, 1.0]),
            wkb(2, Dimension::XYZ, &[1.0, 1.0, 1.0, 2.0, 2.0, 2.0], true),
        ];
        let array = BinaryArray::from_iter_values(values);
        let (lines, flaws) = flaws_of_lines(&array, &wkb_type());
        let mixed = Flaw::Mixed {
            found: Dimension::XY,
            first: Dimension::XYZ,
        };
        assert_eq!(flaws, [(1, mixed)]);
        assert_eq!(lines.offsets, [0, 2, 2, 4]);
        assert_eq!(lines.line(2), [1.0, 1.0, 1.0, 2.0, 2.0, 2.0]);

        // the first row may be in an earlier batch, and rows are numbered through the column
        let field = Field::new("geometry", DataType::Binary, true);
        let earlier: ArrayRef = Arc::new(BinaryArray::from_iter_values([wkb_line(&[5.0, 5.0, 6.0, 6.0])]));
        let column = [earlier, Arc::new(array)];
        let mut flaws = Vec::new();
        let read = read_lines(&field, &column, |row, flaw| flaws.push((row, flaw))).unwrap();
        assert_eq!(read.dimension, Some(Dimension::XY));
        assert_eq!(read.batches[1].ok, [false, true, false]);
        let mixed = Flaw::Mixed {
            found: Dimension::XYZ,
            first: Dimension::XY,
        };
        assert_eq!(flaws, [(1, mixed), (3, mixed)]);

        let points =
            BinaryArray::from_iter([None, Some(wkb(1, Dimension::XYZM, &[1.0, 2.0, 3.0, 4.0], true))]);
        let (points, flaws) = flaws_of_points(&points, &wkb_type());
        assert_eq!(flaws, [(0, Flaw::Null)]);
        assert_eq!(points.point(1), [1.0, 2.0, 3.0, 4.0]);

        // a column of WKB with no row that could be read has no dimensions
        let nothing = [Arc::new(BinaryArray::from_iter([None::<&[u8]>])) as ArrayRef];
        assert_eq!(read_points(&field, &nothing, |_, _| ()).unwrap().dimension, None);
    }

    #[test]
    fn strict_arrays_round_trip_through_wkb() {
        let coords = vec![0.0, 1.0, 2.5, -3.0, 1e300, f64::MIN_POSITIVE];
        let (point, line) = (
            strict_type(false, Dimension::XY),
            strict_type(true, Dimension::XY),
        );
        let points = point_array(coords.clone(), Dimension::XY);
        let wkb = to_wkb(points.as_ref(), &point).unwrap();
        let (read, flaws) = flaws_of_points(&wkb, &wkb_type());
        assert!(flaws.is_empty());
        assert_eq!(read.coords.as_ref(), coords);

        let offsets = vec![0, 2, 3];
        let lines = line_array(coords.clone(), offsets.clone(), Dimension::XY);
        let wkb = to_wkb(lines.as_ref(), &line).unwrap();
        let (read, flaws) = flaws_of_lines(&wkb, &wkb_type());
        assert_eq!(flaws, [(1, Flaw::OneVertex)]);
        assert_eq!((read.coords.as_ref(), read.offsets), (&coords[..], offsets));

        // a slice writes only its own rows
        let wkb = to_wkb(lines.slice(1, 1).as_ref(), &line).unwrap();
        let (read, _) = flaws_of_lines(&wkb, &wkb_type());
        assert_eq!(read.coords.as_ref(), &coords[4..]);
        let (read, _) = flaws_of_points(points.slice(1, 2).as_ref(), &point);
        assert_eq!(read.coords.as_ref(), &coords[2..]);
        let (read, _) = flaws_of_lines(lines.slice(1, 1).as_ref(), &line);
        assert_eq!((read.coords.as_ref(), read.offsets), (&coords[4..], vec![0, 1]));
    }

    #[test]
    fn geoarrow_layouts_are_read() {
        let column = |values: Vec<f64>| Arc::new(Float64Array::from(values)) as ArrayRef;
        let fields = Fields::from(
            ["x", "y", "m"]
                .map(|name| Field::new(name, DataType::Float64, false))
                .to_vec(),
        );
        let columns = vec![
            column(vec![0.0, 1.0, 2.0]),
            column(vec![5.0, 6.0, 7.0]),
            column(vec![0.1, 0.2, 0.3]),
        ];
        let separated = StructArray::new(fields.clone(), columns, None);
        let point = PointType::new(Dimension::XYM, Arc::default()).with_coord_type(CoordType::Separated);
        // the field of the array is the one that the type gives
        let kind = geoarrow_type(&point.to_field("geometry", true)).unwrap();
        assert_eq!(&kind.to_data_type(), separated.data_type());
        let (points, flaws) = flaws_of_points(&separated, &kind);
        assert!(flaws.is_empty());
        assert_eq!(points.size, 3);
        assert_eq!(
            points.coords.as_ref(),
            [0.0, 5.0, 0.1, 1.0, 6.0, 0.2, 2.0, 7.0, 0.3]
        );
        // an array that does not have the numbers of its type is refused
        let with_z = GeoArrowType::from(point.clone().with_dimension(Dimension::XYZ));
        let mut first = None;
        let error = points_of(&separated, &with_z, &mut first, |_, _| ())
            .err()
            .unwrap();
        assert!(error.contains("which are not XYZ numbers"), "{error}");

        let item = Arc::new(Field::new("item", DataType::Struct(fields), false));
        let offsets = OffsetBuffer::new(ScalarBuffer::from(vec![0i64, 2, 2, 3]));
        let lines = LargeListArray::new(item, offsets, Arc::new(separated), None);
        let line = LineStringType::new(Dimension::XYM, Arc::default()).with_coord_type(CoordType::Separated);
        let (lines, flaws) = flaws_of_lines(&lines, &line.into());
        assert_eq!(flaws, [(1, Flaw::Empty), (2, Flaw::OneVertex)]);
        assert_eq!(lines.line(0), [0.0, 5.0, 0.1, 1.0, 6.0, 0.2]);

        // a null number is read as not finite, and a null point as null
        let xyz = Float64Array::from(vec![Some(0.0), Some(1.0), None, Some(2.0), Some(3.0), Some(9.0)]);
        let field = Arc::new(Field::new("xyz", DataType::Float64, true));
        let with_z = FixedSizeListArray::new(field, 3, Arc::new(xyz), Some(vec![true, true].into()));
        let (points, flaws) = flaws_of_points(&with_z, &strict_type(false, Dimension::XYZ));
        assert_eq!(flaws, [(0, Flaw::NotFinite)]);
        assert_eq!(points.point(1), [2.0, 3.0, 9.0]);
    }

    #[test]
    fn the_geometry_column_and_its_crs_are_found() {
        let wkb = Field::new("shape", DataType::Binary, true).with_metadata(HashMap::from([
            (EXTENSION_NAME.to_string(), "geoarrow.wkb".to_string()),
            (
                EXTENSION_METADATA.to_string(),
                r#"{"crs": "EPSG:4326"}"#.to_string(),
            ),
            ("note".to_string(), "kept".to_string()),
        ]));
        let plain = Field::new("geometry", DataType::Binary, true);
        let schema = Schema::new(vec![
            Field::new("id", DataType::UInt64, false),
            plain.clone(),
            wkb.clone(),
        ]);
        assert_eq!(find(&schema, None), Ok(Some(2)));
        assert_eq!(find(&schema, Some("geometry")), Ok(Some(1)));
        assert!(find(&schema, Some("missing")).is_err());
        assert_eq!(find(&Schema::new(vec![plain.clone()]), None), Ok(Some(0)));
        assert_eq!(find(&Schema::empty(), None), Ok(None));

        assert_eq!(crs(&wkb), Some(serde_json::json!("EPSG:4326")));
        assert_eq!(crs(&plain), None);
        assert!(matches!(geoarrow_type(&plain), Ok(GeoArrowType::Wkb(_))));
        let strict = point_field(&wkb, Dimension::XY);
        assert!(matches!(geoarrow_type(&strict), Ok(GeoArrowType::Point(_))));
        assert_eq!((strict.name().as_str(), crs(&strict)), ("shape", crs(&wkb)));
        assert_eq!(strict.metadata().get("note").map(String::as_str), Some("kept"));
        let back = wkb_field(&strict);
        assert_eq!((back.data_type(), crs(&back)), (&DataType::Binary, crs(&wkb)));
    }

    #[test]
    fn a_field_is_geometry_only_where_its_type_says_so() {
        let error = geoarrow_type(&Field::new("id", DataType::UInt64, false));
        assert_eq!(
            error.err().unwrap(),
            "geometry column has type UInt64, which is not geometry"
        );
        // a list of coordinates without an extension name is not taken as lines
        let lines = line_type(Dimension::XY, Arc::default());
        let unmarked = Field::new("geometry", lines.data_type(), true);
        assert!(geoarrow_type(&unmarked).is_err());
        let marked = lines.to_field("geometry", true);
        assert!(matches!(geoarrow_type(&marked), Ok(GeoArrowType::LineString(_))));
        // an extension name with a type that it does not allow is refused
        let wrong = marked.clone().with_data_type(DataType::Binary);
        let error = geoarrow_type(&wrong).err().unwrap();
        assert!(
            error.starts_with("geometry column is not valid geoarrow.linestring"),
            "{error}"
        );

        // another encoding is named when points or lines are asked for, even of a column with no rows
        let text = Field::new("geometry", DataType::Utf8, true);
        let nothing: [ArrayRef; 0] = [];
        assert_eq!(
            read_lines(&text, &nothing, |_, _| ()).err().unwrap(),
            "geometry column is encoded as geoarrow.wkt where lines are needed"
        );
        assert_eq!(
            read_points(&marked, &nothing, |_, _| ()).err().unwrap(),
            "geometry column is encoded as geoarrow.linestring where points are needed"
        );
    }
}
