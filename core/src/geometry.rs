//! Read and write the geometry column of a table.
//!
//! A loose network stores a geometry column as it is given. A strict network
//! holds points and lines as GeoArrow with interleaved XY coordinates. This
//! module finds the geometry column, reads points and lines from well-known
//! binary (WKB) or GeoArrow, builds the GeoArrow arrays of a strict network,
//! and writes those arrays as WKB.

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

/// Why a row cannot be a point or a line of a strict network.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Flaw {
    Null,
    Empty,
    /// A line with one vertex.
    OneVertex,
    /// Another type of geometry, by name.
    Type(&'static str),
    /// Z or M coordinates.
    ExtraDimensions,
    Malformed,
}

impl Flaw {
    /// Words that complete "N rows ...". `want` is "point" or "line".
    pub fn describe(self, want: &str) -> String {
        match self {
            Flaw::Null => "with a null geometry".to_string(),
            Flaw::Empty => "with an empty geometry".to_string(),
            Flaw::OneVertex => "with a line of one vertex".to_string(),
            Flaw::Type(found) => format!("with a {found} where a {want} is needed"),
            Flaw::ExtraDimensions => "with Z or M coordinates".to_string(),
            Flaw::Malformed => "with malformed WKB".to_string(),
        }
    }
}

/// Points read from a column. `xy` holds two numbers a row. A row that is not
/// `ok` was reported as a flaw and its coordinates mean nothing.
pub struct Points {
    pub xy: Vec<f64>,
    pub ok: Vec<bool>,
}

/// Lines read from a column. Line `i` has the vertices from `offsets[i]` up
/// to `offsets[i + 1]`, and `xy` holds two numbers a vertex.
pub struct Lines {
    pub xy: Vec<f64>,
    pub offsets: Vec<i32>,
    pub ok: Vec<bool>,
}

impl Lines {
    /// The coordinates of line `i`, two numbers a vertex.
    pub fn line(&self, i: usize) -> &[f64] {
        &self.xy[2 * self.offsets[i] as usize..2 * self.offsets[i + 1] as usize]
    }
}

// ---------------------------------------------------------------------------
// WKB

enum Wkb<'a> {
    Point([f64; 2]),
    Line {
        vertices: usize,
        data: &'a [u8],
        little: bool,
    },
    Flawed(Flaw),
}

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

/// Read the header of a WKB value and, for a point or a line, find its coordinates.
/// Both ISO WKB and the extended form (flags for Z, M and an SRID) are read.
fn parse(wkb: &[u8]) -> Wkb<'_> {
    if wkb.len() < 5 || wkb[0] > 1 {
        return Wkb::Flawed(Flaw::Malformed);
    }
    let little = wkb[0] == 1;
    let code = count(&wkb[1..5], little);
    let mut rest = &wkb[5..];
    if code & 0x2000_0000 != 0 {
        if rest.len() < 4 {
            return Wkb::Flawed(Flaw::Malformed);
        }
        rest = &rest[4..];
    }
    let plain = code & 0x1fff_ffff;
    let extra = code & 0xc000_0000 != 0 || plain >= 1000;
    let kind = match plain % 1000 {
        1 => "point",
        2 => "line",
        3 => "polygon",
        4 => "multipoint",
        5 => "multiline",
        6 => "multipolygon",
        7 => "geometry collection",
        _ => return Wkb::Flawed(Flaw::Malformed),
    };
    match kind {
        "point" => {
            if extra {
                return Wkb::Flawed(Flaw::ExtraDimensions);
            }
            if rest.len() != 16 {
                return Wkb::Flawed(Flaw::Malformed);
            }
            let (x, y) = (number(&rest[..8], little), number(&rest[8..], little));
            if x.is_nan() && y.is_nan() {
                return Wkb::Flawed(Flaw::Empty);
            }
            Wkb::Point([x, y])
        }
        "line" => {
            if rest.len() < 4 {
                return Wkb::Flawed(Flaw::Malformed);
            }
            let vertices = count(&rest[..4], little) as usize;
            let data = &rest[4..];
            if vertices == 0 {
                return Wkb::Flawed(Flaw::Empty);
            }
            if extra {
                return Wkb::Flawed(Flaw::ExtraDimensions);
            }
            if data.len() != 16 * vertices {
                return Wkb::Flawed(Flaw::Malformed);
            }
            Wkb::Line {
                vertices,
                data,
                little,
            }
        }
        other => Wkb::Flawed(Flaw::Type(other)),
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

// ---------------------------------------------------------------------------
// GeoArrow

/// Interleaved XY coordinates from an array of GeoArrow coordinates, and
/// whether the array has further dimensions.
fn interleaved(array: &dyn Array) -> Result<(Vec<f64>, bool), String> {
    let unsupported = || format!("geometry column has coordinates of type {}", array.data_type());
    let any = array.as_any();
    if let Some(list) = any.downcast_ref::<FixedSizeListArray>() {
        let size = list.value_length() as usize;
        let values = list
            .values()
            .as_any()
            .downcast_ref::<Float64Array>()
            .ok_or_else(unsupported)?;
        if size < 2 {
            return Err(unsupported());
        }
        let start = list.value_offset_at(0);
        let values = &values.values()[start..start + size * list.len()];
        let xy = if size == 2 {
            values.to_vec()
        } else {
            values.chunks_exact(size).flat_map(|c| [c[0], c[1]]).collect()
        };
        return Ok((xy, size > 2));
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
        let xy = x
            .values()
            .iter()
            .zip(y.values().iter())
            .flat_map(|(&x, &y)| [x, y])
            .collect();
        return Ok((xy, parts.num_columns() > 2));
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

// ---------------------------------------------------------------------------
// Reading

/// Read a column as points. Each row that is not a point is passed to `flaw`.
/// An error means the column as a whole cannot be read.
pub fn read_points(
    array: &dyn Array,
    encoding: &Encoding,
    mut flaw: impl FnMut(usize, Flaw),
) -> Result<Points, String> {
    let mut points = Points {
        xy: Vec::with_capacity(2 * array.len()),
        ok: Vec::with_capacity(array.len()),
    };
    match encoding {
        Encoding::Wkb => each_binary(array, |value| {
            let row = points.ok.len();
            let found = match value.map(parse) {
                None => Err(Flaw::Null),
                Some(Wkb::Point(xy)) => Ok(xy),
                Some(Wkb::Line { .. }) => Err(Flaw::Type("line")),
                Some(Wkb::Flawed(found)) => Err(found),
            };
            if let Err(found) = found {
                flaw(row, found);
            }
            points.xy.extend(found.unwrap_or([f64::NAN; 2]));
            points.ok.push(found.is_ok());
        })?,
        Encoding::Point => {
            let (xy, extra) = interleaved(array)?;
            points.xy = xy;
            for row in 0..array.len() {
                let found = if array.is_null(row) {
                    Some(Flaw::Null)
                } else if extra {
                    Some(Flaw::ExtraDimensions)
                } else if points.xy[2 * row].is_nan() && points.xy[2 * row + 1].is_nan() {
                    Some(Flaw::Empty)
                } else {
                    None
                };
                if let Some(found) = found {
                    flaw(row, found);
                }
                points.ok.push(found.is_none());
            }
        }
        Encoding::LineString => return Err("geometry column holds lines where points are needed".to_string()),
        Encoding::Other(name) => {
            return Err(format!(
                "geometry column is encoded as {name} where points are needed"
            ))
        }
    }
    Ok(points)
}

/// Read a column as lines. Each row that is not a line of at least two
/// vertices is passed to `flaw`. An error means the column as a whole cannot
/// be read.
pub fn read_lines(
    array: &dyn Array,
    encoding: &Encoding,
    mut flaw: impl FnMut(usize, Flaw),
) -> Result<Lines, String> {
    let mut lines = Lines {
        xy: Vec::new(),
        offsets: vec![0],
        ok: Vec::with_capacity(array.len()),
    };
    match encoding {
        Encoding::Wkb => {
            let mut too_long = false;
            each_binary(array, |value| {
                let row = lines.ok.len();
                let mut found = match value.map(parse) {
                    None => Some(Flaw::Null),
                    Some(Wkb::Line {
                        vertices,
                        data,
                        little,
                    }) => {
                        lines
                            .xy
                            .extend(data.chunks_exact(8).map(|bytes| number(bytes, little)));
                        (vertices == 1).then_some(Flaw::OneVertex)
                    }
                    Some(Wkb::Point(_)) => Some(Flaw::Type("point")),
                    Some(Wkb::Flawed(found)) => Some(found),
                };
                match i32::try_from(lines.xy.len() / 2) {
                    Ok(end) => lines.offsets.push(end),
                    Err(_) => {
                        too_long = true;
                        lines.offsets.push(i32::MAX);
                        found = found.or(Some(Flaw::Malformed));
                    }
                }
                if let Some(found) = found {
                    flaw(row, found);
                }
                lines.ok.push(found.is_none());
            })?;
            if too_long {
                return Err("geometry column has more than 2^31 vertices in one batch".to_string());
            }
        }
        Encoding::LineString => {
            let (offsets, values) = list_parts(array)?;
            let (xy, extra) = interleaved(values.as_ref())?;
            lines.xy = xy;
            lines.offsets = offsets;
            for row in 0..array.len() {
                let vertices = lines.offsets[row + 1] - lines.offsets[row];
                let found = if array.is_null(row) {
                    Some(Flaw::Null)
                } else if vertices == 0 {
                    Some(Flaw::Empty)
                } else if extra {
                    Some(Flaw::ExtraDimensions)
                } else if vertices == 1 {
                    Some(Flaw::OneVertex)
                } else {
                    None
                };
                if let Some(found) = found {
                    flaw(row, found);
                }
                lines.ok.push(found.is_none());
            }
        }
        Encoding::Point => return Err("geometry column holds points where lines are needed".to_string()),
        Encoding::Other(name) => {
            return Err(format!(
                "geometry column is encoded as {name} where lines are needed"
            ))
        }
    }
    Ok(lines)
}

// ---------------------------------------------------------------------------
// The geometry of a strict network

fn coordinate_field() -> Arc<Field> {
    Arc::new(Field::new("xy", DataType::Float64, false))
}

fn point_type() -> DataType {
    DataType::FixedSizeList(coordinate_field(), 2)
}

fn vertex_field() -> Arc<Field> {
    Arc::new(Field::new("vertices", point_type(), false))
}

fn coordinates(xy: Vec<f64>) -> FixedSizeListArray {
    FixedSizeListArray::new(coordinate_field(), 2, Arc::new(Float64Array::from(xy)), None)
}

/// A GeoArrow point array from interleaved XY coordinates.
pub fn point_array(xy: Vec<f64>) -> ArrayRef {
    Arc::new(coordinates(xy))
}

/// A GeoArrow line array from interleaved XY coordinates and the offsets of each line.
pub fn line_array(xy: Vec<f64>, offsets: Vec<i32>) -> ArrayRef {
    let offsets = OffsetBuffer::new(ScalarBuffer::from(offsets));
    Arc::new(ListArray::new(
        vertex_field(),
        offsets,
        Arc::new(coordinates(xy)),
        None,
    ))
}

fn geometry_field(source: &Field, data_type: DataType, extension: &str) -> Field {
    let mut metadata: HashMap<String, String> = source.metadata().clone().into();
    metadata.insert(EXTENSION_NAME.to_string(), extension.to_string());
    metadata
        .entry(EXTENSION_METADATA.to_string())
        .or_insert_with(|| "{}".to_string());
    Field::new(source.name(), data_type, false).with_metadata(metadata)
}

/// The field of a strict point column. It keeps the name and CRS of `source`.
pub fn point_field(source: &Field) -> Field {
    geometry_field(source, point_type(), POINT)
}

/// The field of a strict line column. It keeps the name and CRS of `source`.
pub fn line_field(source: &Field) -> Field {
    geometry_field(source, DataType::List(vertex_field()), LINESTRING)
}

/// The field of a WKB column. It keeps the name and CRS of `source`.
pub fn wkb_field(source: &Field) -> Field {
    geometry_field(source, DataType::Binary, WKB)
}

fn strict_coordinates(array: &dyn Array) -> Option<&[f64]> {
    let list = array.as_any().downcast_ref::<FixedSizeListArray>()?;
    let values = list.values().as_any().downcast_ref::<Float64Array>()?;
    let start = list.value_offset_at(0);
    (list.value_length() == 2).then(|| &values.values()[start..start + 2 * list.len()])
}

/// Write a strict point or line column as little-endian WKB.
pub fn to_wkb(array: &dyn Array, encoding: &Encoding) -> Result<BinaryArray, String> {
    let too_large = |_| "geometry column is too large to write as WKB in one batch".to_string();
    match encoding {
        Encoding::Point => {
            let xy = strict_coordinates(array).ok_or("geometry column is not a strict point column")?;
            i32::try_from(21 * array.len()).map_err(too_large)?;
            let mut builder = BinaryBuilder::with_capacity(array.len(), 21 * array.len());
            let mut value = [0u8; 21];
            value[..5].copy_from_slice(&[1, 1, 0, 0, 0]);
            for point in xy.chunks_exact(2) {
                value[5..13].copy_from_slice(&point[0].to_le_bytes());
                value[13..].copy_from_slice(&point[1].to_le_bytes());
                builder.append_value(value);
            }
            Ok(builder.finish())
        }
        Encoding::LineString => {
            let list = array.as_any().downcast_ref::<ListArray>();
            let list = list.ok_or("geometry column is not a strict line column")?;
            let xy = strict_coordinates(list.values().as_ref());
            let xy = xy.ok_or("geometry column is not a strict line column")?;
            let offsets = list.value_offsets();
            let first = offsets[0] as usize;
            let bytes = 9 * array.len() + 8 * (xy.len() - 2 * first);
            i32::try_from(bytes).map_err(too_large)?;
            let mut builder = BinaryBuilder::with_capacity(array.len(), bytes);
            let mut value = Vec::new();
            for pair in offsets.windows(2) {
                let (start, end) = (pair[0] as usize, pair[1] as usize);
                value.clear();
                value.extend([1, 2, 0, 0, 0]);
                value.extend(((end - start) as u32).to_le_bytes());
                value.extend(
                    xy[2 * start..2 * end]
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

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::LargeListArray;
    use arrow::datatypes::Fields;

    fn wkb_point(x: f64, y: f64) -> Vec<u8> {
        let mut bytes = vec![1, 1, 0, 0, 0];
        bytes.extend(x.to_le_bytes());
        bytes.extend(y.to_le_bytes());
        bytes
    }

    fn wkb_line(code: u32, numbers: &[f64], vertices: u32, little: bool) -> Vec<u8> {
        let mut bytes = vec![u8::from(little)];
        let put = |bytes: &mut Vec<u8>, value: &[u8]| {
            if little {
                bytes.extend(value);
            } else {
                bytes.extend(value.iter().rev());
            }
        };
        put(&mut bytes, &code.to_le_bytes());
        put(&mut bytes, &vertices.to_le_bytes());
        for number in numbers {
            put(&mut bytes, &number.to_le_bytes());
        }
        bytes
    }

    fn flaws_of_points(array: &dyn Array, encoding: &Encoding) -> (Points, Vec<(usize, Flaw)>) {
        let mut flaws = Vec::new();
        let points = read_points(array, encoding, |row, flaw| flaws.push((row, flaw))).unwrap();
        (points, flaws)
    }

    fn flaws_of_lines(array: &dyn Array, encoding: &Encoding) -> (Lines, Vec<(usize, Flaw)>) {
        let mut flaws = Vec::new();
        let lines = read_lines(array, encoding, |row, flaw| flaws.push((row, flaw))).unwrap();
        (lines, flaws)
    }

    #[test]
    fn wkb_points_are_read_and_other_rows_reported() {
        let line = wkb_line(2, &[0.0, 0.0, 1.0, 1.0], 2, true);
        let mut with_z = vec![1, 0xe9, 0x03, 0, 0];
        with_z.extend([0u8; 24]);
        let values: Vec<Option<Vec<u8>>> = vec![
            Some(wkb_point(1.5, -2.0)),
            None,
            Some(line),
            Some(wkb_point(f64::NAN, f64::NAN)),
            Some(with_z),
            Some(vec![1, 1, 0]),
            Some(vec![1, 3, 0, 0, 0, 0, 0, 0, 0]),
        ];
        let array = BinaryArray::from_iter(values);
        let (points, flaws) = flaws_of_points(&array, &Encoding::Wkb);
        assert_eq!(&points.xy[..2], [1.5, -2.0]);
        assert_eq!(points.ok, [true, false, false, false, false, false, false]);
        assert_eq!(
            flaws,
            [
                (1, Flaw::Null),
                (2, Flaw::Type("line")),
                (3, Flaw::Empty),
                (4, Flaw::ExtraDimensions),
                (5, Flaw::Malformed),
                (6, Flaw::Type("polygon")),
            ]
        );
    }

    #[test]
    fn wkb_lines_are_read_in_either_byte_order() {
        let numbers = [0.0, 0.5, 2.0, 3.0, -4.0, 5.0];
        let values: Vec<Option<Vec<u8>>> = vec![
            Some(wkb_line(2, &numbers, 3, true)),
            Some(wkb_line(2, &numbers[..4], 2, false)),
            Some(wkb_line(2, &numbers[..2], 1, true)),
            Some(wkb_line(2, &[], 0, true)),
            Some(wkb_line(0x8000_0002, &[0.0; 6], 2, true)),
            Some(wkb_point(0.0, 0.0)),
            Some(wkb_line(2, &numbers[..2], 2, true)),
        ];
        let array = LargeBinaryArray::from_iter(values);
        let (lines, flaws) = flaws_of_lines(&array, &Encoding::Wkb);
        assert_eq!(lines.line(0), numbers);
        assert_eq!(lines.line(1), &numbers[..4]);
        assert_eq!(lines.ok, [true, true, false, false, false, false, false]);
        assert_eq!(
            flaws,
            [
                (2, Flaw::OneVertex),
                (3, Flaw::Empty),
                (4, Flaw::ExtraDimensions),
                (5, Flaw::Type("point")),
                (6, Flaw::Malformed),
            ]
        );
    }

    #[test]
    fn strict_arrays_round_trip_through_wkb() {
        let xy = vec![0.0, 1.0, 2.5, -3.0, 1e300, f64::MIN_POSITIVE];
        let points = point_array(xy.clone());
        let wkb = to_wkb(points.as_ref(), &Encoding::Point).unwrap();
        let (read, flaws) = flaws_of_points(&wkb, &Encoding::Wkb);
        assert!(flaws.is_empty());
        assert_eq!(read.xy, xy);

        let offsets = vec![0, 2, 3];
        let lines = line_array(xy.clone(), offsets.clone());
        let wkb = to_wkb(lines.as_ref(), &Encoding::LineString).unwrap();
        let (read, flaws) = flaws_of_lines(&wkb, &Encoding::Wkb);
        assert_eq!(flaws, [(1, Flaw::OneVertex)]);
        assert_eq!((read.xy, read.offsets), (xy.clone(), offsets));

        // a slice writes only its own rows
        let wkb = to_wkb(lines.slice(1, 1).as_ref(), &Encoding::LineString).unwrap();
        let (read, _) = flaws_of_lines(&wkb, &Encoding::Wkb);
        assert_eq!(read.xy, &xy[4..]);
        let (read, _) = flaws_of_points(points.slice(1, 2).as_ref(), &Encoding::Point);
        assert_eq!(read.xy, &xy[2..]);
    }

    #[test]
    fn geoarrow_layouts_are_read() {
        let x = Arc::new(Float64Array::from(vec![0.0, 1.0, 2.0])) as ArrayRef;
        let y = Arc::new(Float64Array::from(vec![5.0, 6.0, 7.0])) as ArrayRef;
        let fields = Fields::from(vec![
            Field::new("x", DataType::Float64, false),
            Field::new("y", DataType::Float64, false),
        ]);
        let separated = StructArray::new(fields.clone(), vec![x, y], None);
        let (points, flaws) = flaws_of_points(&separated, &Encoding::Point);
        assert!(flaws.is_empty());
        assert_eq!(points.xy, [0.0, 5.0, 1.0, 6.0, 2.0, 7.0]);

        let item = Arc::new(Field::new("item", DataType::Struct(fields), false));
        let offsets = OffsetBuffer::new(ScalarBuffer::from(vec![0i64, 2, 2, 3]));
        let lines = LargeListArray::new(item, offsets, Arc::new(separated), None);
        let (lines, flaws) = flaws_of_lines(&lines, &Encoding::LineString);
        assert_eq!(flaws, [(1, Flaw::Empty), (2, Flaw::OneVertex)]);
        assert_eq!(lines.line(0), [0.0, 5.0, 1.0, 6.0]);

        let xyz = Arc::new(Float64Array::from(vec![0.0, 1.0, 9.0, 2.0, 3.0, 9.0]));
        let field = Arc::new(Field::new("xyz", DataType::Float64, false));
        let with_z = FixedSizeListArray::new(field, 3, xyz, None);
        let (points, flaws) = flaws_of_points(&with_z, &Encoding::Point);
        assert_eq!(points.xy, [0.0, 1.0, 2.0, 3.0]);
        assert_eq!(flaws, [(0, Flaw::ExtraDimensions), (1, Flaw::ExtraDimensions)]);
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
        let strict = point_field(&wkb);
        assert_eq!(encoding(&strict), Some(Encoding::Point));
        assert_eq!((strict.name().as_str(), crs(&strict)), ("shape", crs(&wkb)));
    }
}
