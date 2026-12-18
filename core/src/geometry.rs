//! Read and write the geometry column of a table.
//!
//! A loose network stores a geometry column as it is given. A strict network
//! holds points and lines as GeoArrow with interleaved coordinates. This
//! module finds the geometry column, reads points and lines from well-known
//! binary (WKB) or GeoArrow, builds the GeoArrow arrays of a strict network,
//! writes those arrays as WKB, and removes Z or M from a column.
//!
//! Coordinates are XY, and may also have Z, M or both. Z is part of where a
//! vertex is. M is a measure carried with the vertex, and is never part of
//! where it is.

use std::collections::HashMap;
use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, BinaryArray, BinaryBuilder, BinaryViewArray, FixedSizeListArray, Float64Array,
    LargeBinaryArray, LargeListArray, ListArray, StructArray,
};
use arrow::buffer::{OffsetBuffer, ScalarBuffer};
use arrow::datatypes::{DataType, Field, Schema};

/// Field metadata key for the name of an Arrow extension type.
pub const EXTENSION_NAME: &str = "ARROW:extension:name";
/// Field metadata key for the metadata of an Arrow extension type.
pub const EXTENSION_METADATA: &str = "ARROW:extension:metadata";

const POINT: &str = "geoarrow.point";
const LINESTRING: &str = "geoarrow.linestring";
const WKB: &str = "geoarrow.wkb";

/// How a geometry column is encoded.
#[derive(Debug, Clone, PartialEq)]
pub enum Encoding {
    Wkb,
    Point,
    LineString,
    /// Another GeoArrow encoding, by its extension name.
    Other(String),
}

/// The encoding of a field, or `None` if the field does not hold geometry.
///
/// A field without a GeoArrow extension name is taken as geometry from its
/// type: binary as WKB, and nested lists of coordinates as points or lines.
pub fn encoding(field: &Field) -> Option<Encoding> {
    match field.metadata().get(EXTENSION_NAME).map(String::as_str) {
        Some(WKB) => Some(Encoding::Wkb),
        Some(POINT) => Some(Encoding::Point),
        Some(LINESTRING) => Some(Encoding::LineString),
        Some(name) if name.starts_with("geoarrow.") => Some(Encoding::Other(name.to_string())),
        Some(_) => None,
        None => match field.data_type() {
            DataType::Binary | DataType::LargeBinary | DataType::BinaryView => Some(Encoding::Wkb),
            DataType::FixedSizeList(_, _) | DataType::Struct(_) => Some(Encoding::Point),
            DataType::List(_) | DataType::LargeList(_) => Some(Encoding::LineString),
            _ => None,
        },
    }
}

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
            .metadata()
            .get(EXTENSION_NAME)
            .is_some_and(|name| name.starts_with("geoarrow."))
    });
    Ok(extension.or_else(|| schema.index_of("geometry").ok()))
}

/// The coordinate reference system recorded on a geometry field, if any.
pub fn crs(field: &Field) -> Option<serde_json::Value> {
    let metadata = field.metadata().get(EXTENSION_METADATA)?;
    let value: serde_json::Value = serde_json::from_str(metadata).ok()?;
    match value.get("crs") {
        None | Some(serde_json::Value::Null) => None,
        Some(crs) => Some(crs.clone()),
    }
}

/// Which numbers each vertex has. They are held in the order X, Y, Z, M.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dimensions {
    Xy,
    Xyz,
    Xym,
    Xyzm,
}

impl Dimensions {
    pub fn new(z: bool, m: bool) -> Self {
        match (z, m) {
            (false, false) => Dimensions::Xy,
            (true, false) => Dimensions::Xyz,
            (false, true) => Dimensions::Xym,
            (true, true) => Dimensions::Xyzm,
        }
    }

    pub fn has_z(self) -> bool {
        matches!(self, Dimensions::Xyz | Dimensions::Xyzm)
    }

    pub fn has_m(self) -> bool {
        matches!(self, Dimensions::Xym | Dimensions::Xyzm)
    }

    /// How many numbers each vertex has.
    pub fn size(self) -> usize {
        2 + usize::from(self.has_z()) + usize::from(self.has_m())
    }

    /// How many of the numbers of a vertex say where it is: X and Y, and Z if there is one.
    pub fn place_size(self) -> usize {
        2 + usize::from(self.has_z())
    }

    /// These dimensions without M: what says where a vertex is.
    pub fn place(self) -> Self {
        Dimensions::new(self.has_z(), false)
    }

    /// The name as written, such as `XYZ`.
    pub fn name(self) -> &'static str {
        match self {
            Dimensions::Xy => "XY",
            Dimensions::Xyz => "XYZ",
            Dimensions::Xym => "XYM",
            Dimensions::Xyzm => "XYZM",
        }
    }

    /// The name GeoArrow gives the values of an interleaved coordinate.
    fn field_name(self) -> &'static str {
        match self {
            Dimensions::Xy => "xy",
            Dimensions::Xyz => "xyz",
            Dimensions::Xym => "xym",
            Dimensions::Xyzm => "xyzm",
        }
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
        found: Dimensions,
        first: Dimensions,
    },
    Malformed,
}

impl Flaw {
    /// Words that complete "a row with ...". `want` is "point" or "line".
    pub fn describe(self, want: &str) -> String {
        match self {
            Flaw::Null => "a null geometry".to_string(),
            Flaw::Empty => "an empty geometry".to_string(),
            Flaw::OneVertex => "a line of one vertex".to_string(),
            Flaw::Type(found) => format!("a {found} where a {want} is needed"),
            Flaw::Mixed { found, first } => format!(
                "{} coordinates where the first row has {}",
                found.name(),
                first.name()
            ),
            Flaw::Malformed => "malformed WKB".to_string(),
        }
    }
}

/// Points read from a column. `coords` holds the numbers of each row, in the
/// order of `dimensions`. A row that is not `ok` was reported as a flaw and
/// its coordinates mean nothing.
pub struct Points {
    pub coords: Vec<f64>,
    /// The dimensions of the rows, or `None` if no row could be read.
    pub dimensions: Option<Dimensions>,
    pub ok: Vec<bool>,
}

impl Points {
    /// The numbers of point `i`.
    pub fn point(&self, i: usize) -> &[f64] {
        let size = self.dimensions.map_or(2, Dimensions::size);
        &self.coords[size * i..size * (i + 1)]
    }
}

/// Lines read from a column. Line `i` has the vertices from `offsets[i]` up
/// to `offsets[i + 1]`, and `coords` holds the numbers of each vertex, in
/// the order of `dimensions`.
pub struct Lines {
    pub coords: Vec<f64>,
    pub offsets: Vec<i32>,
    /// The dimensions of the rows, or `None` if no row could be read.
    pub dimensions: Option<Dimensions>,
    pub ok: Vec<bool>,
}

impl Lines {
    /// The numbers of line `i`, vertex after vertex.
    pub fn line(&self, i: usize) -> &[f64] {
        let size = self.dimensions.map_or(2, Dimensions::size);
        &self.coords[size * self.offsets[i] as usize..size * self.offsets[i + 1] as usize]
    }
}

// ---------------------------------------------------------------------------
// WKB

const KINDS: [&str; 7] = [
    "point",
    "line",
    "polygon",
    "multipoint",
    "multiline",
    "multipolygon",
    "geometry collection",
];

fn number(bytes: &[u8], little: bool) -> f64 {
    let bytes: [u8; 8] = bytes.try_into().unwrap();
    if little {
        f64::from_le_bytes(bytes)
    } else {
        f64::from_be_bytes(bytes)
    }
}

fn count(bytes: &[u8], little: bool) -> u32 {
    let bytes: [u8; 4] = bytes.try_into().unwrap();
    if little {
        u32::from_le_bytes(bytes)
    } else {
        u32::from_be_bytes(bytes)
    }
}

/// The start of a WKB value: its byte order, the kind of geometry as a
/// number from 1, and its dimensions.
struct Header {
    little: bool,
    kind: u32,
    dimensions: Dimensions,
}

/// Read the header of a WKB value and return it with the bytes that follow.
/// Both ISO WKB and the extended form (flags for Z, M and an SRID) are read.
fn header(wkb: &[u8]) -> Option<(Header, &[u8])> {
    if wkb.len() < 5 || wkb[0] > 1 {
        return None;
    }
    let little = wkb[0] == 1;
    let code = count(&wkb[1..5], little);
    let mut rest = &wkb[5..];
    if code & 0x2000_0000 != 0 {
        rest = rest.get(4..)?;
    }
    let plain = code & 0x1fff_ffff;
    let (kind, iso) = (plain % 1000, plain / 1000);
    if !(1..=7).contains(&kind) || iso > 3 {
        return None;
    }
    let z = code & 0x8000_0000 != 0 || iso == 1 || iso == 3;
    let m = code & 0x4000_0000 != 0 || iso == 2 || iso == 3;
    let header = Header {
        little,
        kind,
        dimensions: Dimensions::new(z, m),
    };
    Some((header, rest))
}

enum Wkb<'a> {
    /// The numbers of a point, as bytes.
    Point {
        header: Header,
        data: &'a [u8],
    },
    /// The numbers of the vertices of a line, as bytes.
    Line {
        header: Header,
        vertices: usize,
        data: &'a [u8],
    },
    Flawed(Flaw),
}

/// Read a WKB value and, for a point or a line, find its coordinates.
fn parse(wkb: &[u8]) -> Wkb<'_> {
    let Some((header, rest)) = header(wkb) else {
        return Wkb::Flawed(Flaw::Malformed);
    };
    let size = 8 * header.dimensions.size();
    match header.kind {
        1 => {
            if rest.len() != size {
                return Wkb::Flawed(Flaw::Malformed);
            }
            let (x, y) = (
                number(&rest[..8], header.little),
                number(&rest[8..16], header.little),
            );
            if x.is_nan() && y.is_nan() {
                return Wkb::Flawed(Flaw::Empty);
            }
            Wkb::Point { header, data: rest }
        }
        2 => {
            if rest.len() < 4 {
                return Wkb::Flawed(Flaw::Malformed);
            }
            let vertices = count(&rest[..4], header.little) as usize;
            let data = &rest[4..];
            if vertices == 0 {
                return Wkb::Flawed(Flaw::Empty);
            }
            if data.len() != size * vertices {
                return Wkb::Flawed(Flaw::Malformed);
            }
            Wkb::Line {
                header,
                vertices,
                data,
            }
        }
        kind => Wkb::Flawed(Flaw::Type(KINDS[kind as usize - 1])),
    }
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
fn same_dimensions(first: &mut Option<Dimensions>, found: Dimensions) -> Result<(), Flaw> {
    match *first.get_or_insert(found) {
        first if first == found => Ok(()),
        first => Err(Flaw::Mixed { found, first }),
    }
}

// ---------------------------------------------------------------------------
// GeoArrow

/// Interleaved coordinates from an array of GeoArrow coordinates, with their dimensions.
fn interleaved(array: &dyn Array) -> Result<(Vec<f64>, Dimensions), String> {
    let unsupported = || format!("geometry column has coordinates of type {}", array.data_type());
    let any = array.as_any();
    if let Some(list) = any.downcast_ref::<FixedSizeListArray>() {
        let size = list.value_length() as usize;
        let values = list
            .values()
            .as_any()
            .downcast_ref::<Float64Array>()
            .ok_or_else(unsupported)?;
        let DataType::FixedSizeList(field, _) = list.data_type() else {
            unreachable!("a fixed size list has that type");
        };
        let name = field.name().to_lowercase();
        let dimensions = match size {
            2 => Dimensions::Xy,
            3 if name.contains('m') && !name.contains('z') => Dimensions::Xym,
            3 => Dimensions::Xyz,
            4 => Dimensions::Xyzm,
            _ => return Err(unsupported()),
        };
        let start = list.value_offset_at(0);
        return Ok((
            values.values()[start..start + size * list.len()].to_vec(),
            dimensions,
        ));
    }
    if let Some(parts) = any.downcast_ref::<StructArray>() {
        let part = |name: &str| {
            parts
                .column_by_name(name)
                .and_then(|column| column.as_any().downcast_ref::<Float64Array>())
        };
        let (Some(x), Some(y)) = (part("x"), part("y")) else {
            return Err(unsupported());
        };
        let (z, m) = (part("z"), part("m"));
        let dimensions = Dimensions::new(z.is_some(), m.is_some());
        if parts.num_columns() != dimensions.size() {
            return Err(unsupported());
        }
        let mut coords = Vec::with_capacity(dimensions.size() * parts.len());
        for row in 0..parts.len() {
            coords.extend([x.value(row), y.value(row)]);
            coords.extend(z.map(|z| z.value(row)));
            coords.extend(m.map(|m| m.value(row)));
        }
        return Ok((coords, dimensions));
    }
    Err(unsupported())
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

/// The error for a GeoArrow column whose dimensions differ from those of earlier batches.
fn other_dimensions(found: Dimensions, first: Dimensions) -> String {
    format!(
        "geometry column has {} coordinates where earlier batches have {}",
        found.name(),
        first.name()
    )
}

// ---------------------------------------------------------------------------
// Reading

/// Read a column as points. Each row that is not a point is passed to `flaw`.
/// An error means the column as a whole cannot be read.
///
/// `first` is the dimensions of the first row of earlier batches of the
/// column, if any. Every row must have the dimensions of the first row.
pub fn read_points(
    array: &dyn Array,
    encoding: &Encoding,
    mut first: Option<Dimensions>,
    mut flaw: impl FnMut(usize, Flaw),
) -> Result<Points, String> {
    let mut coords = Vec::new();
    let mut ok = Vec::with_capacity(array.len());
    match encoding {
        Encoding::Wkb => each_binary(array, |value| {
            let found = match value.map(parse) {
                None => Err(Flaw::Null),
                Some(Wkb::Point { header, data }) => same_dimensions(&mut first, header.dimensions)
                    .map(|()| coords.extend(data.chunks_exact(8).map(|bytes| number(bytes, header.little)))),
                Some(Wkb::Line { .. }) => Err(Flaw::Type("line")),
                Some(Wkb::Flawed(found)) => Err(found),
            };
            if let Err(found) = found {
                flaw(ok.len(), found);
            }
            ok.push(found.is_ok());
        })?,
        Encoding::Point => {
            let (values, dimensions) = interleaved(array)?;
            if let Some(first) = first.filter(|&first| first != dimensions) {
                return Err(other_dimensions(dimensions, first));
            }
            first = Some(dimensions);
            let size = dimensions.size();
            for row in 0..array.len() {
                let found = if array.is_null(row) {
                    Some(Flaw::Null)
                } else if values[size * row].is_nan() && values[size * row + 1].is_nan() {
                    Some(Flaw::Empty)
                } else {
                    None
                };
                if let Some(found) = found {
                    flaw(row, found);
                }
                ok.push(found.is_none());
            }
            coords = values;
        }
        Encoding::LineString => return Err("geometry column holds lines where points are needed".to_string()),
        Encoding::Other(name) => {
            return Err(format!(
                "geometry column is encoded as {name} where points are needed"
            ))
        }
    }
    // only the points were read from WKB: keep a place for every row
    let size = first.map_or(2, Dimensions::size);
    if coords.len() != size * ok.len() {
        let mut read = coords.chunks_exact(size);
        let mut every_row = Vec::with_capacity(size * ok.len());
        for &ok in &ok {
            match ok.then(|| read.next()).flatten() {
                Some(point) => every_row.extend_from_slice(point),
                None => every_row.extend(std::iter::repeat_n(f64::NAN, size)),
            }
        }
        coords = every_row;
    }
    let dimensions = if ok.contains(&true) || matches!(encoding, Encoding::Point) {
        first
    } else {
        None
    };
    Ok(Points {
        coords,
        dimensions,
        ok,
    })
}

/// Read a column as lines. Each row that is not a line of at least two
/// vertices is passed to `flaw`. An error means the column as a whole cannot
/// be read.
///
/// `first` is the dimensions of the first row of earlier batches of the
/// column, if any. Every row must have the dimensions of the first row.
pub fn read_lines(
    array: &dyn Array,
    encoding: &Encoding,
    mut first: Option<Dimensions>,
    mut flaw: impl FnMut(usize, Flaw),
) -> Result<Lines, String> {
    let mut coords = Vec::new();
    let mut offsets = vec![0];
    let mut ok = Vec::with_capacity(array.len());
    let mut any_read = false;
    match encoding {
        Encoding::Wkb => {
            let mut vertices_so_far = 0usize;
            each_binary(array, |value| {
                let found = match value.map(parse) {
                    None => Some(Flaw::Null),
                    Some(Wkb::Line {
                        header,
                        vertices,
                        data,
                    }) => match same_dimensions(&mut first, header.dimensions) {
                        Err(found) => Some(found),
                        Ok(()) => {
                            coords.extend(data.chunks_exact(8).map(|bytes| number(bytes, header.little)));
                            vertices_so_far += vertices;
                            any_read = true;
                            (vertices == 1).then_some(Flaw::OneVertex)
                        }
                    },
                    Some(Wkb::Point { .. }) => Some(Flaw::Type("point")),
                    Some(Wkb::Flawed(found)) => Some(found),
                };
                offsets.push(i32::try_from(vertices_so_far).unwrap_or(i32::MAX));
                if let Some(found) = found {
                    flaw(ok.len(), found);
                }
                ok.push(found.is_none());
            })?;
            if i32::try_from(vertices_so_far).is_err() {
                return Err("geometry column has more than 2^31 vertices in one batch".to_string());
            }
        }
        Encoding::LineString => {
            let (starts, values) = list_parts(array)?;
            let (values, dimensions) = interleaved(values.as_ref())?;
            if let Some(first) = first.filter(|&first| first != dimensions) {
                return Err(other_dimensions(dimensions, first));
            }
            first = Some(dimensions);
            any_read = true;
            for row in 0..array.len() {
                let found = if array.is_null(row) {
                    Some(Flaw::Null)
                } else {
                    match starts[row + 1] - starts[row] {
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
            coords = values;
            offsets = starts;
        }
        Encoding::Point => return Err("geometry column holds points where lines are needed".to_string()),
        Encoding::Other(name) => {
            return Err(format!(
                "geometry column is encoded as {name} where lines are needed"
            ))
        }
    }
    Ok(Lines {
        coords,
        offsets,
        dimensions: if any_read { first } else { None },
        ok,
    })
}

// ---------------------------------------------------------------------------
// The geometry of a strict network

fn coordinate_field(dimensions: Dimensions) -> Arc<Field> {
    Arc::new(Field::new(dimensions.field_name(), DataType::Float64, false))
}

fn point_type(dimensions: Dimensions) -> DataType {
    DataType::FixedSizeList(coordinate_field(dimensions), dimensions.size() as i32)
}

fn vertex_field(dimensions: Dimensions) -> Arc<Field> {
    Arc::new(Field::new("vertices", point_type(dimensions), false))
}

fn coordinates(coords: Vec<f64>, dimensions: Dimensions) -> FixedSizeListArray {
    FixedSizeListArray::new(
        coordinate_field(dimensions),
        dimensions.size() as i32,
        Arc::new(Float64Array::from(coords)),
        None,
    )
}

/// A GeoArrow point array from interleaved coordinates.
pub fn point_array(coords: Vec<f64>, dimensions: Dimensions) -> ArrayRef {
    Arc::new(coordinates(coords, dimensions))
}

/// A GeoArrow line array from interleaved coordinates and the offsets of each line.
pub fn line_array(coords: Vec<f64>, offsets: Vec<i32>, dimensions: Dimensions) -> ArrayRef {
    let offsets = OffsetBuffer::new(ScalarBuffer::from(offsets));
    Arc::new(ListArray::new(
        vertex_field(dimensions),
        offsets,
        Arc::new(coordinates(coords, dimensions)),
        None,
    ))
}

fn geometry_field(source: &Field, data_type: DataType, extension: &str, nullable: bool) -> Field {
    let mut metadata: HashMap<String, String> = source.metadata().clone().into();
    metadata.insert(EXTENSION_NAME.to_string(), extension.to_string());
    metadata
        .entry(EXTENSION_METADATA.to_string())
        .or_insert_with(|| "{}".to_string());
    Field::new(source.name(), data_type, nullable).with_metadata(metadata)
}

/// The field of a strict point column. It keeps the name and CRS of `source`.
pub fn point_field(source: &Field, dimensions: Dimensions) -> Field {
    geometry_field(source, point_type(dimensions), POINT, false)
}

/// The field of a strict line column. It keeps the name and CRS of `source`.
pub fn line_field(source: &Field, dimensions: Dimensions) -> Field {
    geometry_field(
        source,
        DataType::List(vertex_field(dimensions)),
        LINESTRING,
        false,
    )
}

/// The field of a WKB column. It keeps the name and CRS of `source`.
pub fn wkb_field(source: &Field) -> Field {
    geometry_field(source, DataType::Binary, WKB, source.is_nullable())
}

/// The coordinates and dimensions of a strict point column, or of the vertices of a strict line column.
pub fn strict_coordinates(array: &dyn Array) -> Option<(&[f64], Dimensions)> {
    let list = array.as_any().downcast_ref::<FixedSizeListArray>()?;
    let values = list.values().as_any().downcast_ref::<Float64Array>()?;
    let DataType::FixedSizeList(field, size) = list.data_type() else {
        return None;
    };
    let dimensions = [Dimensions::Xy, Dimensions::Xyz, Dimensions::Xym, Dimensions::Xyzm]
        .into_iter()
        .find(|dimensions| dimensions.field_name() == field.name() && dimensions.size() as i32 == *size)?;
    let start = list.value_offset_at(0);
    Some((
        &values.values()[start..start + dimensions.size() * list.len()],
        dimensions,
    ))
}

/// The dimensions of a strict point or line column, from its field.
pub fn strict_dimensions(field: &Field) -> Option<Dimensions> {
    let point = match field.data_type() {
        DataType::List(vertices) => vertices.data_type(),
        other => other,
    };
    let DataType::FixedSizeList(values, size) = point else {
        return None;
    };
    [Dimensions::Xy, Dimensions::Xyz, Dimensions::Xym, Dimensions::Xyzm]
        .into_iter()
        .find(|dimensions| dimensions.field_name() == values.name() && dimensions.size() as i32 == *size)
}

/// The code of a geometry in ISO WKB: 1 for a point and 2 for a line, plus
/// 1000 for Z, 2000 for M or 3000 for both.
fn iso_code(kind: u32, dimensions: Dimensions) -> u32 {
    kind + 1000 * u32::from(dimensions.has_z()) + 2000 * u32::from(dimensions.has_m())
}

/// Write a strict point or line column as little-endian ISO WKB.
pub fn to_wkb(array: &dyn Array, encoding: &Encoding) -> Result<BinaryArray, String> {
    let too_large = |_| "geometry column is too large to write as WKB in one batch".to_string();
    match encoding {
        Encoding::Point => {
            let (coords, dimensions) =
                strict_coordinates(array).ok_or("geometry column is not a strict point column")?;
            let size = 8 * dimensions.size();
            i32::try_from((5 + size) * array.len()).map_err(too_large)?;
            let mut builder = BinaryBuilder::with_capacity(array.len(), (5 + size) * array.len());
            let mut value = vec![1u8];
            value.extend(iso_code(1, dimensions).to_le_bytes());
            for point in coords.chunks_exact(dimensions.size()) {
                value.truncate(5);
                value.extend(point.iter().flat_map(|number| number.to_le_bytes()));
                builder.append_value(&value);
            }
            Ok(builder.finish())
        }
        Encoding::LineString => {
            let list = array.as_any().downcast_ref::<ListArray>();
            let list = list.ok_or("geometry column is not a strict line column")?;
            let (coords, dimensions) = strict_coordinates(list.values().as_ref())
                .ok_or("geometry column is not a strict line column")?;
            let size = dimensions.size();
            let offsets = list.value_offsets();
            let first = offsets[0] as usize;
            let bytes = 9 * array.len() + 8 * (coords.len() - size * first);
            i32::try_from(bytes).map_err(too_large)?;
            let mut builder = BinaryBuilder::with_capacity(array.len(), bytes);
            let mut value = vec![1u8];
            value.extend(iso_code(2, dimensions).to_le_bytes());
            for pair in offsets.windows(2) {
                let (start, end) = (pair[0] as usize, pair[1] as usize);
                value.truncate(5);
                value.extend(((end - start) as u32).to_le_bytes());
                value.extend(
                    coords[size * start..size * end]
                        .iter()
                        .flat_map(|number| number.to_le_bytes()),
                );
                builder.append_value(&value);
            }
            Ok(builder.finish())
        }
        _ => Err("only strict point and line columns can be written as WKB".to_string()),
    }
}

// ---------------------------------------------------------------------------
// Removing Z and M

/// Copy one WKB geometry from the front of `input` to `output` as
/// little-endian ISO WKB, leaving out Z, M or both. Any kind of geometry is
/// copied. `input` is left at the first byte after the geometry.
fn copy_without(input: &mut &[u8], output: &mut Vec<u8>, z: bool, m: bool) -> Option<()> {
    let (header, rest) = header(input)?;
    *input = rest;
    let found = header.dimensions;
    let kept = Dimensions::new(found.has_z() && !z, found.has_m() && !m);
    let take_count = |input: &mut &[u8], output: &mut Vec<u8>| -> Option<usize> {
        let value = count(input.get(..4)?, header.little);
        *input = &input[4..];
        output.extend(value.to_le_bytes());
        Some(value as usize)
    };
    let take_vertices = |input: &mut &[u8], output: &mut Vec<u8>, vertices: usize| -> Option<()> {
        let bytes = input.get(..8 * found.size() * vertices)?;
        for vertex in bytes.chunks_exact(8 * found.size()) {
            for (position, value) in vertex.chunks_exact(8).enumerate() {
                let is_z = found.has_z() && position == 2;
                let is_m = found.has_m() && position == found.size() - 1;
                if (is_z && z) || (is_m && m) {
                    continue;
                }
                output.extend(number(value, header.little).to_le_bytes());
            }
        }
        *input = &input[bytes.len()..];
        Some(())
    };
    output.push(1);
    output.extend(iso_code(header.kind, kept).to_le_bytes());
    match header.kind {
        1 => take_vertices(input, output, 1),
        2 => {
            let vertices = take_count(input, output)?;
            take_vertices(input, output, vertices)
        }
        3 => {
            for _ in 0..take_count(input, output)? {
                let vertices = take_count(input, output)?;
                take_vertices(input, output, vertices)?;
            }
            Some(())
        }
        _ => {
            for _ in 0..take_count(input, output)? {
                copy_without(input, output, z, m)?;
            }
            Some(())
        }
    }
}

/// Take Z, M or both out of interleaved coordinates.
fn coordinates_without(coords: &[f64], found: Dimensions, z: bool, m: bool) -> (Vec<f64>, Dimensions) {
    let kept = Dimensions::new(found.has_z() && !z, found.has_m() && !m);
    if kept == found {
        return (coords.to_vec(), kept);
    }
    let mut reduced = Vec::with_capacity(coords.len() / found.size() * kept.size());
    for vertex in coords.chunks_exact(found.size()) {
        reduced.extend_from_slice(&vertex[..2]);
        if kept.has_z() {
            reduced.push(vertex[2]);
        }
        if kept.has_m() {
            reduced.push(vertex[found.size() - 1]);
        }
    }
    (reduced, kept)
}

/// A geometry column without Z, M or both, and its field.
///
/// A WKB column may hold any kind of geometry, and is returned as ISO WKB. A
/// GeoArrow column must hold points or lines, and is returned as GeoArrow
/// with interleaved coordinates. Null rows stay null.
pub fn without_dimensions(
    array: &dyn Array,
    field: &Field,
    z: bool,
    m: bool,
) -> Result<(ArrayRef, Field), String> {
    match encoding(field) {
        Some(Encoding::Wkb) => {
            let mut builder = BinaryBuilder::new();
            let mut malformed = None;
            let mut value = Vec::new();
            let mut row = 0;
            each_binary(array, |wkb| {
                match wkb {
                    None => builder.append_null(),
                    Some(mut wkb) => {
                        value.clear();
                        if copy_without(&mut wkb, &mut value, z, m).is_none() || !wkb.is_empty() {
                            malformed.get_or_insert(row);
                        }
                        builder.append_value(&value);
                    }
                }
                row += 1;
            })?;
            if let Some(row) = malformed {
                return Err(format!("row {row} of the geometry column is malformed WKB"));
            }
            Ok((
                Arc::new(builder.finish()),
                geometry_field(field, DataType::Binary, WKB, true),
            ))
        }
        Some(Encoding::Point) => {
            let (coords, found) = interleaved(array)?;
            let (coords, kept) = coordinates_without(&coords, found, z, m);
            let points = FixedSizeListArray::new(
                coordinate_field(kept),
                kept.size() as i32,
                Arc::new(Float64Array::from(coords)),
                array.nulls().cloned(),
            );
            Ok((
                Arc::new(points),
                geometry_field(field, point_type(kept), POINT, true),
            ))
        }
        Some(Encoding::LineString) => {
            let (offsets, values) = list_parts(array)?;
            let (coords, found) = interleaved(values.as_ref())?;
            let (coords, kept) = coordinates_without(&coords, found, z, m);
            let lines = ListArray::new(
                vertex_field(kept),
                OffsetBuffer::new(ScalarBuffer::from(offsets)),
                Arc::new(coordinates(coords, kept)),
                array.nulls().cloned(),
            );
            let data_type = DataType::List(vertex_field(kept));
            Ok((
                Arc::new(lines),
                geometry_field(field, data_type, LINESTRING, true),
            ))
        }
        Some(Encoding::Other(name)) => Err(format!(
            "geometry column is encoded as {name}; give it as WKB to remove Z or M"
        )),
        None => Err(format!("geometry column has type {}", array.data_type())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::datatypes::Fields;

    /// ISO WKB for a point or a line, in either byte order.
    fn wkb(kind: u32, dimensions: Dimensions, numbers: &[f64], little: bool) -> Vec<u8> {
        let mut bytes = vec![u8::from(little)];
        let put = |bytes: &mut Vec<u8>, value: &[u8]| {
            if little {
                bytes.extend(value);
            } else {
                bytes.extend(value.iter().rev());
            }
        };
        put(&mut bytes, &iso_code(kind, dimensions).to_le_bytes());
        if kind == 2 {
            put(
                &mut bytes,
                &((numbers.len() / dimensions.size()) as u32).to_le_bytes(),
            );
        }
        for number in numbers {
            put(&mut bytes, &number.to_le_bytes());
        }
        bytes
    }

    fn wkb_point(x: f64, y: f64) -> Vec<u8> {
        wkb(1, Dimensions::Xy, &[x, y], true)
    }

    fn wkb_line(numbers: &[f64]) -> Vec<u8> {
        wkb(2, Dimensions::Xy, numbers, true)
    }

    fn flaws_of_points(array: &dyn Array, encoding: &Encoding) -> (Points, Vec<(usize, Flaw)>) {
        let mut flaws = Vec::new();
        let points = read_points(array, encoding, None, |row, flaw| flaws.push((row, flaw))).unwrap();
        (points, flaws)
    }

    fn flaws_of_lines(array: &dyn Array, encoding: &Encoding) -> (Lines, Vec<(usize, Flaw)>) {
        let mut flaws = Vec::new();
        let lines = read_lines(array, encoding, None, |row, flaw| flaws.push((row, flaw))).unwrap();
        (lines, flaws)
    }

    #[test]
    fn wkb_points_are_read_and_other_rows_reported() {
        let values: Vec<Option<Vec<u8>>> = vec![
            Some(wkb_point(1.5, -2.0)),
            None,
            Some(wkb_line(&[0.0, 0.0, 1.0, 1.0])),
            Some(wkb_point(f64::NAN, f64::NAN)),
            Some(wkb(1, Dimensions::Xyz, &[0.0, 0.0, 9.0], true)),
            Some(vec![1, 1, 0]),
            Some(vec![1, 3, 0, 0, 0, 0, 0, 0, 0]),
        ];
        let array = BinaryArray::from_iter(values);
        let (points, flaws) = flaws_of_points(&array, &Encoding::Wkb);
        assert_eq!(points.point(0), [1.5, -2.0]);
        assert_eq!(points.dimensions, Some(Dimensions::Xy));
        assert_eq!(points.ok, [true, false, false, false, false, false, false]);
        let mixed = Flaw::Mixed {
            found: Dimensions::Xyz,
            first: Dimensions::Xy,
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
            Some(wkb(2, Dimensions::Xy, &numbers[..4], false)),
            Some(wkb_line(&numbers[..2])),
            Some(wkb_line(&[])),
            Some(wkb_point(0.0, 0.0)),
            Some(short),
        ];
        let array = LargeBinaryArray::from_iter(values);
        let (lines, flaws) = flaws_of_lines(&array, &Encoding::Wkb);
        assert_eq!(lines.line(0), numbers);
        assert_eq!(lines.line(1), &numbers[..4]);
        assert_eq!(lines.ok, [true, true, false, false, false, false]);
        assert_eq!(
            flaws,
            [
                (2, Flaw::OneVertex),
                (3, Flaw::Empty),
                (4, Flaw::Type("point")),
                (5, Flaw::Malformed),
            ]
        );
    }

    #[test]
    fn z_and_m_are_read_from_either_form_of_wkb() {
        let numbers = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
        for (dimensions, flags) in [
            (Dimensions::Xyz, 0x8000_0000u32),
            (Dimensions::Xym, 0x4000_0000),
            (Dimensions::Xyzm, 0xc000_0000),
        ] {
            let used = &numbers[..2 * dimensions.size()];
            let iso = wkb(2, dimensions, used, false);
            // the extended form, with an SRID
            let mut extended = vec![1u8];
            extended.extend((2 | flags | 0x2000_0000).to_le_bytes());
            extended.extend(4326u32.to_le_bytes());
            extended.extend(2u32.to_le_bytes());
            extended.extend(used.iter().flat_map(|number| number.to_le_bytes()));
            let array = BinaryArray::from_iter_values([iso, extended]);
            let (lines, flaws) = flaws_of_lines(&array, &Encoding::Wkb);
            assert!(flaws.is_empty());
            assert_eq!(lines.dimensions, Some(dimensions));
            assert_eq!((lines.line(0), lines.line(1)), (used, used));

            // as a strict column it is written back as ISO WKB with every number
            let strict = line_array(lines.coords, lines.offsets, dimensions);
            let written = to_wkb(strict.as_ref(), &Encoding::LineString).unwrap();
            assert_eq!(written.value(0), wkb(2, dimensions, used, true));
            let field = line_field(&Field::new("geometry", DataType::Binary, true), dimensions);
            assert_eq!(strict_dimensions(&field), Some(dimensions));
        }
    }

    #[test]
    fn every_row_has_the_dimensions_of_the_first() {
        let values = [
            wkb(2, Dimensions::Xyz, &[0.0, 0.0, 1.0, 1.0, 1.0, 1.0], true),
            wkb_line(&[0.0, 0.0, 1.0, 1.0]),
            wkb(2, Dimensions::Xyz, &[1.0, 1.0, 1.0, 2.0, 2.0, 2.0], true),
        ];
        let array = BinaryArray::from_iter_values(values);
        let (lines, flaws) = flaws_of_lines(&array, &Encoding::Wkb);
        let mixed = Flaw::Mixed {
            found: Dimensions::Xy,
            first: Dimensions::Xyz,
        };
        assert_eq!(flaws, [(1, mixed)]);
        assert_eq!(lines.offsets, [0, 2, 2, 4]);
        assert_eq!(lines.line(2), [1.0, 1.0, 1.0, 2.0, 2.0, 2.0]);

        // the first row may be in an earlier batch
        let mut flaws = Vec::new();
        let read = read_lines(&array, &Encoding::Wkb, Some(Dimensions::Xy), |row, flaw| {
            flaws.push((row, flaw))
        });
        assert_eq!(read.unwrap().ok, [false, true, false]);
        let points =
            BinaryArray::from_iter([None, Some(wkb(1, Dimensions::Xyzm, &[1.0, 2.0, 3.0, 4.0], true))]);
        let (points, flaws) = flaws_of_points(&points, &Encoding::Wkb);
        assert_eq!(flaws, [(0, Flaw::Null)]);
        assert_eq!(points.point(1), [1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn strict_arrays_round_trip_through_wkb() {
        let coords = vec![0.0, 1.0, 2.5, -3.0, 1e300, f64::MIN_POSITIVE];
        let points = point_array(coords.clone(), Dimensions::Xy);
        let wkb = to_wkb(points.as_ref(), &Encoding::Point).unwrap();
        let (read, flaws) = flaws_of_points(&wkb, &Encoding::Wkb);
        assert!(flaws.is_empty());
        assert_eq!(read.coords, coords);

        let offsets = vec![0, 2, 3];
        let lines = line_array(coords.clone(), offsets.clone(), Dimensions::Xy);
        let wkb = to_wkb(lines.as_ref(), &Encoding::LineString).unwrap();
        let (read, flaws) = flaws_of_lines(&wkb, &Encoding::Wkb);
        assert_eq!(flaws, [(1, Flaw::OneVertex)]);
        assert_eq!((read.coords, read.offsets), (coords.clone(), offsets));

        // a slice writes only its own rows
        let wkb = to_wkb(lines.slice(1, 1).as_ref(), &Encoding::LineString).unwrap();
        let (read, _) = flaws_of_lines(&wkb, &Encoding::Wkb);
        assert_eq!(read.coords, &coords[4..]);
        let (read, _) = flaws_of_points(points.slice(1, 2).as_ref(), &Encoding::Point);
        assert_eq!(read.coords, &coords[2..]);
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
        let (points, flaws) = flaws_of_points(&separated, &Encoding::Point);
        assert!(flaws.is_empty());
        assert_eq!(points.dimensions, Some(Dimensions::Xym));
        assert_eq!(points.coords, [0.0, 5.0, 0.1, 1.0, 6.0, 0.2, 2.0, 7.0, 0.3]);

        let item = Arc::new(Field::new("item", DataType::Struct(fields), false));
        let offsets = OffsetBuffer::new(ScalarBuffer::from(vec![0i64, 2, 2, 3]));
        let lines = LargeListArray::new(item, offsets, Arc::new(separated), None);
        let (lines, flaws) = flaws_of_lines(&lines, &Encoding::LineString);
        assert_eq!(flaws, [(1, Flaw::Empty), (2, Flaw::OneVertex)]);
        assert_eq!(lines.line(0), [0.0, 5.0, 0.1, 1.0, 6.0, 0.2]);

        let xyz = Arc::new(Float64Array::from(vec![0.0, 1.0, 9.0, 2.0, 3.0, 9.0]));
        let field = Arc::new(Field::new("xyz", DataType::Float64, false));
        let with_z = FixedSizeListArray::new(field, 3, xyz, None);
        let (points, flaws) = flaws_of_points(&with_z, &Encoding::Point);
        assert_eq!((points.dimensions, flaws.len()), (Some(Dimensions::Xyz), 0));
        assert_eq!(points.point(1), [2.0, 3.0, 9.0]);
        // a later batch must have the dimensions of the first
        let error = read_points(&with_z, &Encoding::Point, Some(Dimensions::Xy), |_, _| ());
        assert_eq!(
            error.err().unwrap(),
            "geometry column has XYZ coordinates where earlier batches have XY"
        );
    }

    #[test]
    fn z_and_m_are_removed_from_any_geometry() {
        let field = Field::new("geometry", DataType::Binary, true);
        let line = wkb(
            2,
            Dimensions::Xyzm,
            &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
            false,
        );
        // a multiline of that line and a polygon of one ring, both with Z
        let mut multiline = vec![1u8];
        multiline.extend(1005u32.to_le_bytes());
        multiline.extend(1u32.to_le_bytes());
        multiline.extend(wkb(2, Dimensions::Xyz, &[0.0, 1.0, 9.0, 4.0, 5.0, 9.0], true));
        let mut polygon = vec![1u8];
        polygon.extend(1003u32.to_le_bytes());
        polygon.extend(1u32.to_le_bytes());
        polygon.extend(3u32.to_le_bytes());
        polygon.extend(
            [0.0, 0.0, 9.0, 1.0, 0.0, 9.0, 0.0, 0.0, 9.0f64]
                .iter()
                .flat_map(|n| n.to_le_bytes()),
        );
        let array = BinaryArray::from_iter([Some(line), None, Some(multiline), Some(polygon)]);

        let value = |array: &ArrayRef, row: usize| -> Vec<u8> {
            array
                .as_any()
                .downcast_ref::<BinaryArray>()
                .unwrap()
                .value(row)
                .to_vec()
        };
        let (both, _) = without_dimensions(&array, &field, true, true).unwrap();
        assert_eq!(value(&both, 0), wkb_line(&[0.0, 1.0, 4.0, 5.0]));
        assert!(both.is_null(1));
        let mut flat = vec![1u8];
        flat.extend(5u32.to_le_bytes());
        flat.extend(1u32.to_le_bytes());
        flat.extend(wkb_line(&[0.0, 1.0, 4.0, 5.0]));
        assert_eq!(value(&both, 2), flat);
        assert_eq!(value(&both, 3).len(), 1 + 4 + 4 + 4 + 6 * 8);

        let (no_z, _) = without_dimensions(&array, &field, true, false).unwrap();
        assert_eq!(
            value(&no_z, 0),
            wkb(2, Dimensions::Xym, &[0.0, 1.0, 3.0, 4.0, 5.0, 7.0], true)
        );
        let (no_m, _) = without_dimensions(&array, &field, false, true).unwrap();
        assert_eq!(
            value(&no_m, 0),
            wkb(2, Dimensions::Xyz, &[0.0, 1.0, 2.0, 4.0, 5.0, 6.0], true)
        );

        let broken = BinaryArray::from_iter_values([vec![1u8, 2, 0, 0, 0, 9]]);
        assert_eq!(
            without_dimensions(&broken, &field, true, true).err().unwrap(),
            "row 0 of the geometry column is malformed WKB"
        );

        // GeoArrow lines keep their nulls and lose the numbers asked for
        let strict = line_array(
            vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
            vec![0, 2],
            Dimensions::Xyzm,
        );
        let strict_field = line_field(&field, Dimensions::Xyzm);
        let (reduced, reduced_field) =
            without_dimensions(strict.as_ref(), &strict_field, false, true).unwrap();
        assert_eq!(strict_dimensions(&reduced_field), Some(Dimensions::Xyz));
        let reduced = reduced.as_any().downcast_ref::<ListArray>().unwrap();
        let (coords, dimensions) = strict_coordinates(reduced.values().as_ref()).unwrap();
        assert_eq!(
            (coords, dimensions),
            (&[0.0, 1.0, 2.0, 4.0, 5.0, 6.0][..], Dimensions::Xyz)
        );
    }

    #[test]
    fn the_geometry_column_and_its_crs_are_found() {
        let wkb = Field::new("shape", DataType::Binary, true).with_metadata(HashMap::from([
            (EXTENSION_NAME.to_string(), WKB.to_string()),
            (
                EXTENSION_METADATA.to_string(),
                r#"{"crs": "EPSG:4326"}"#.to_string(),
            ),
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
        assert_eq!(encoding(&plain), Some(Encoding::Wkb));
        assert_eq!(encoding(&Field::new("id", DataType::UInt64, false)), None);
        let strict = point_field(&wkb, Dimensions::Xy);
        assert_eq!(encoding(&strict), Some(Encoding::Point));
        assert_eq!((strict.name().as_str(), crs(&strict)), ("shape", crs(&wkb)));
    }
}
