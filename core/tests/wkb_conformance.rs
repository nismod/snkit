//! Our reading and writing of WKB agrees with the `wkb` crate.
//!
//! The crates used here are for these tests only. Geometries are generated
//! with any dimensions and any numbers, and written in either byte order.

use std::sync::Arc;

use arrow::array::{Array, BinaryArray};
use arrow::datatypes::{DataType, Field};
use geo_traits::{
    CoordTrait, GeometryCollectionTrait, GeometryTrait, GeometryType, LineStringTrait, MultiLineStringTrait,
    MultiPointTrait, MultiPolygonTrait, PointTrait, PolygonTrait,
};
use proptest::prelude::*;
use snkit_core::geometry::{self, Dimensions, Encoding, Flaw};
use wkb::writer::WriteOptions;
use wkb::Endianness;
use wkt::types::{
    Coord, Dimension, GeometryCollection, LineString, MultiLineString, MultiPoint, MultiPolygon,
};
use wkt::types::{Point, Polygon};
use wkt::Wkt;

/// A vertex as its numbers, in the order X, Y, Z, M.
type Vertex = Vec<f64>;

const ALL: [Dimensions; 4] = [Dimensions::Xy, Dimensions::Xyz, Dimensions::Xym, Dimensions::Xyzm];

fn dimension(dimensions: Dimensions) -> Dimension {
    match dimensions {
        Dimensions::Xy => Dimension::XY,
        Dimensions::Xyz => Dimension::XYZ,
        Dimensions::Xym => Dimension::XYM,
        Dimensions::Xyzm => Dimension::XYZM,
    }
}

fn coord(vertex: &[f64], dimensions: Dimensions) -> Coord {
    Coord {
        x: vertex[0],
        y: vertex[1],
        z: dimensions.has_z().then(|| vertex[2]),
        m: dimensions.has_m().then(|| vertex[dimensions.size() - 1]),
    }
}

fn line(vertices: &[Vertex], dimensions: Dimensions) -> LineString {
    let coords = vertices.iter().map(|vertex| coord(vertex, dimensions)).collect();
    LineString::new(coords, dimension(dimensions))
}

fn point(vertex: &[f64], dimensions: Dimensions) -> Point {
    Point::new(Some(coord(vertex, dimensions)), dimension(dimensions))
}

/// Write a geometry as WKB with the `wkb` crate.
fn written(geometry: &Wkt, little: bool) -> Vec<u8> {
    let endianness = if little {
        Endianness::LittleEndian
    } else {
        Endianness::BigEndian
    };
    let mut bytes = Vec::new();
    wkb::writer::write_geometry(&mut bytes, geometry, &WriteOptions { endianness }).unwrap();
    bytes
}

fn numbers(coord: &impl CoordTrait<T = f64>) -> Vertex {
    (0..coord.dim().size())
        .map(|position| coord.nth_or_panic(position))
        .collect()
}

/// Every vertex of a geometry of any kind, in order, as its numbers.
fn vertices_of(geometry: &impl GeometryTrait<T = f64>, found: &mut Vec<Vertex>) {
    match geometry.as_type() {
        GeometryType::Point(point) => found.extend(point.coord().map(|coord| numbers(&coord))),
        GeometryType::LineString(line) => found.extend(line.coords().map(|coord| numbers(&coord))),
        GeometryType::Polygon(polygon) => {
            for line in polygon.exterior().into_iter().chain(polygon.interiors()) {
                found.extend(line.coords().map(|coord| numbers(&coord)));
            }
        }
        GeometryType::MultiPoint(points) => {
            for point in points.points() {
                found.extend(point.coord().map(|coord| numbers(&coord)));
            }
        }
        GeometryType::MultiLineString(lines) => {
            for line in lines.line_strings() {
                found.extend(line.coords().map(|coord| numbers(&coord)));
            }
        }
        GeometryType::MultiPolygon(polygons) => {
            for polygon in polygons.polygons() {
                for line in polygon.exterior().into_iter().chain(polygon.interiors()) {
                    found.extend(line.coords().map(|coord| numbers(&coord)));
                }
            }
        }
        GeometryType::GeometryCollection(collection) => {
            for geometry in collection.geometries() {
                vertices_of(&geometry, found);
            }
        }
        _ => panic!("a kind of geometry that WKB does not have"),
    }
}

/// Numbers compared bit for bit, so that negative zero, infinities and NaN are told apart.
fn bits(vertices: &[Vertex]) -> Vec<Vec<u64>> {
    vertices
        .iter()
        .map(|vertex| vertex.iter().map(|number| number.to_bits()).collect())
        .collect()
}

fn dimensions_of(geometry: &wkb::reader::Wkb) -> Dimensions {
    use wkb::reader::Dimension;
    match geometry.dimension() {
        Dimension::Xy => Dimensions::Xy,
        Dimension::Xyz => Dimensions::Xyz,
        Dimension::Xym => Dimensions::Xym,
        Dimension::Xyzm => Dimensions::Xyzm,
    }
}

fn any_dimensions() -> impl Strategy<Value = Dimensions> {
    prop::sample::select(ALL.to_vec())
}

/// Any number at all, including infinities and NaN.
fn any_vertices(dimensions: Dimensions, count: std::ops::Range<usize>) -> impl Strategy<Value = Vec<Vertex>> {
    prop::collection::vec(
        prop::collection::vec(prop::num::f64::ANY, dimensions.size()),
        count,
    )
}

/// Numbers that are not NaN, since a point of NaN is an empty point.
fn finite_vertex(dimensions: Dimensions) -> impl Strategy<Value = Vertex> {
    prop::collection::vec(
        prop::num::f64::NORMAL | prop::num::f64::ZERO | prop::num::f64::SUBNORMAL,
        dimensions.size(),
    )
}

fn wkb_field() -> Field {
    Field::new("geometry", DataType::Binary, true)
}

proptest! {
    #[test]
    fn the_wkb_crate_reads_the_lines_we_write(
        (dimensions, lines) in any_dimensions()
            .prop_flat_map(|d| (Just(d), prop::collection::vec(any_vertices(d, 0..6), 0..5)))
    ) {
        let mut offsets = vec![0i32];
        for line in &lines {
            offsets.push(offsets[offsets.len() - 1] + line.len() as i32);
        }
        let coords: Vec<f64> = lines.iter().flatten().flatten().copied().collect();
        let array = geometry::line_array(coords, offsets, dimensions);
        let ours = geometry::to_wkb(array.as_ref(), &Encoding::LineString).unwrap();
        prop_assert_eq!(ours.len(), lines.len());
        for (row, line) in lines.iter().enumerate() {
            let read = wkb::reader::read_wkb(ours.value(row)).unwrap();
            prop_assert!(matches!(read.as_type(), GeometryType::LineString(_)));
            prop_assert_eq!(dimensions_of(&read), dimensions);
            let mut found = Vec::new();
            vertices_of(&read, &mut found);
            prop_assert_eq!(bits(&found), bits(line));
        }
    }

    #[test]
    fn the_wkb_crate_reads_the_points_we_write(
        (dimensions, points) in any_dimensions()
            .prop_flat_map(|d| (Just(d), prop::collection::vec(finite_vertex(d), 0..6)))
    ) {
        let coords: Vec<f64> = points.iter().flatten().copied().collect();
        let array = geometry::point_array(coords, dimensions);
        let ours = geometry::to_wkb(array.as_ref(), &Encoding::Point).unwrap();
        for (row, point) in points.iter().enumerate() {
            let read = wkb::reader::read_wkb(ours.value(row)).unwrap();
            prop_assert!(matches!(read.as_type(), GeometryType::Point(_)));
            prop_assert_eq!(dimensions_of(&read), dimensions);
            let mut found = Vec::new();
            vertices_of(&read, &mut found);
            prop_assert_eq!(bits(&found), bits(std::slice::from_ref(point)));
        }
    }

    #[test]
    fn we_read_the_lines_the_wkb_crate_writes(
        (dimensions, lines) in any_dimensions()
            .prop_flat_map(|d| (Just(d), prop::collection::vec(any_vertices(d, 0..6), 1..5))),
        little in any::<bool>(),
    ) {
        let values = lines.iter().map(|vertices| written(&Wkt::LineString(line(vertices, dimensions)), little));
        let array = BinaryArray::from_iter_values(values);
        let mut flaws = Vec::new();
        let read = geometry::read_lines(&array, &Encoding::Wkb, None, |row, flaw| flaws.push((row, flaw))).unwrap();

        // a line of no vertices is empty and one of a single vertex is too short: every other line is read
        let expected: Vec<(usize, Flaw)> = lines.iter().enumerate().filter_map(|(row, vertices)| match vertices.len() {
            0 => Some((row, Flaw::Empty)),
            1 => Some((row, Flaw::OneVertex)),
            _ => None,
        }).collect();
        prop_assert_eq!(&flaws, &expected);
        if lines.iter().any(|vertices| !vertices.is_empty()) {
            prop_assert_eq!(read.dimensions, Some(dimensions));
        }
        for (row, vertices) in lines.iter().enumerate() {
            let found: Vec<Vertex> = read.line(row).chunks(dimensions.size()).map(<[f64]>::to_vec).collect();
            prop_assert_eq!(bits(&found), bits(vertices));
        }
    }

    #[test]
    fn we_read_the_points_the_wkb_crate_writes(
        (dimensions, points) in any_dimensions()
            .prop_flat_map(|d| (Just(d), prop::collection::vec(finite_vertex(d), 1..6))),
        little in any::<bool>(),
    ) {
        let values = points.iter().map(|vertex| written(&Wkt::Point(point(vertex, dimensions)), little));
        let array = BinaryArray::from_iter_values(values);
        let read = geometry::read_points(&array, &Encoding::Wkb, None, |row, flaw| {
            panic!("row {row} was reported as {flaw:?}")
        }).unwrap();
        prop_assert_eq!(read.dimensions, Some(dimensions));
        for (row, vertex) in points.iter().enumerate() {
            prop_assert_eq!(bits(&[read.point(row).to_vec()]), bits(std::slice::from_ref(vertex)));
        }
    }

    #[test]
    fn we_name_the_other_kinds_of_geometry(
        (dimensions, vertices) in any_dimensions().prop_flat_map(|d| (Just(d), any_vertices(d, 2..5))),
        little in any::<bool>(),
    ) {
        let dim = dimension(dimensions);
        let ring = line(&vertices, dimensions);
        let kinds: [(Wkt, &str); 5] = [
            (Wkt::Polygon(Polygon::new(vec![ring.clone()], dim)), "polygon"),
            (Wkt::MultiPoint(MultiPoint::new(vec![point(&vertices[0], dimensions)], dim)), "multipoint"),
            (Wkt::MultiLineString(MultiLineString::new(vec![ring.clone()], dim)), "multiline"),
            (Wkt::MultiPolygon(MultiPolygon::new(vec![Polygon::new(vec![ring.clone()], dim)], dim)), "multipolygon"),
            (Wkt::GeometryCollection(GeometryCollection::new(vec![Wkt::LineString(ring)], dim)), "geometry collection"),
        ];
        let array = BinaryArray::from_iter_values(kinds.iter().map(|(geometry, _)| written(geometry, little)));
        let mut flaws = Vec::new();
        geometry::read_lines(&array, &Encoding::Wkb, None, |row, flaw| flaws.push((row, flaw))).unwrap();
        let expected: Vec<(usize, Flaw)> = kinds.iter().enumerate().map(|(row, (_, name))| (row, Flaw::Type(name))).collect();
        prop_assert_eq!(flaws, expected);
    }

    #[test]
    fn the_wkb_crate_reads_what_is_left_when_we_remove_z_and_m(
        (dimensions, vertices) in any_dimensions().prop_flat_map(|d| (Just(d), any_vertices(d, 2..5))),
        place in any_dimensions().prop_flat_map(finite_vertex),
        little in any::<bool>(),
        (z, m) in any::<(bool, bool)>(),
    ) {
        // one geometry of every kind, with a point of its own numbers
        let dim = dimension(dimensions);
        let ring = line(&vertices, dimensions);
        let mut at = place;
        at.resize(dimensions.size(), 1.5);
        let polygon = Polygon::new(vec![ring.clone(), ring.clone()], dim);
        let geometries = [
            Wkt::Point(point(&at, dimensions)),
            Wkt::LineString(ring.clone()),
            Wkt::Polygon(polygon.clone()),
            Wkt::MultiPoint(MultiPoint::new(vec![point(&at, dimensions), point(&at, dimensions)], dim)),
            Wkt::MultiLineString(MultiLineString::new(vec![ring.clone(), ring.clone()], dim)),
            Wkt::MultiPolygon(MultiPolygon::new(vec![polygon.clone()], dim)),
            Wkt::GeometryCollection(GeometryCollection::new(
                vec![Wkt::Point(point(&at, dimensions)), Wkt::Polygon(polygon), Wkt::MultiLineString(MultiLineString::new(vec![], dim))],
                dim,
            )),
        ];
        let array = BinaryArray::from_iter(geometries.iter().map(|geometry| Some(written(geometry, little))).chain([None]));
        let (reduced, _) = geometry::without_dimensions(&array, &wkb_field(), z, m).unwrap();
        let reduced = Arc::clone(&reduced);
        let reduced = reduced.as_any().downcast_ref::<BinaryArray>().unwrap();
        prop_assert!(reduced.is_null(geometries.len()));

        let kept = Dimensions::new(dimensions.has_z() && !z, dimensions.has_m() && !m);
        for (row, geometry) in geometries.iter().enumerate() {
            let read = wkb::reader::read_wkb(reduced.value(row)).unwrap();
            prop_assert_eq!(dimensions_of(&read), kept);
            prop_assert_eq!(std::mem::discriminant(&read.geometry_type()), std::mem::discriminant(&wkb::reader::read_wkb(array.value(row)).unwrap().geometry_type()));
            let (mut before, mut after) = (Vec::new(), Vec::new());
            vertices_of(geometry, &mut before);
            vertices_of(&read, &mut after);
            let expected: Vec<Vertex> = before.iter().map(|vertex| {
                let mut left = vec![vertex[0], vertex[1]];
                left.extend(kept.has_z().then(|| vertex[2]));
                left.extend(kept.has_m().then(|| vertex[dimensions.size() - 1]));
                left
            }).collect();
            prop_assert_eq!(bits(&after), bits(&expected));
        }
    }
}
