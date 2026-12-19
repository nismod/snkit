//! How distance is measured.
//!
//! Distance is planar, in the units of the coordinates, or over a sphere, in
//! metres, where the coordinates are longitude and latitude in degrees. On
//! the sphere a place is a point in three dimensions, so a distance or a
//! search has no special case at the antimeridian or the poles.
//!
//! Every operation that measures does so through [`Metric`]. Whether the
//! coordinates of a network are longitude and latitude is for the caller to
//! say: the core does not read a coordinate reference system.

/// The mean radius of the Earth, in metres.
pub(crate) const RADIUS: f64 = 6_371_008.8;

/// The point on a unit sphere at a longitude and latitude in degrees.
pub(crate) fn on_sphere(longitude: f64, latitude: f64) -> [f64; 3] {
    let (longitude, latitude) = (longitude.to_radians(), latitude.to_radians());
    [
        latitude.cos() * longitude.cos(),
        latitude.cos() * longitude.sin(),
        latitude.sin(),
    ]
}

/// The straight distance between two points.
pub(crate) fn straight(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
}

/// How distance is measured.
#[derive(Clone, Copy)]
pub(crate) struct Metric {
    pub geographic: bool,
}

impl Metric {
    /// Where a node is for measuring: on the plane, or on a unit sphere.
    pub fn position(self, x: f64, y: f64) -> [f64; 3] {
        if self.geographic {
            on_sphere(x, y)
        } else {
            [x, y, 0.0]
        }
    }

    /// The distance between two positions: planar, or in metres over the sphere.
    pub fn distance(self, a: &[f64; 3], b: &[f64; 3]) -> f64 {
        let straight = straight(a, b);
        if self.geographic {
            2.0 * RADIUS * (straight / 2.0).min(1.0).asin()
        } else {
            straight
        }
    }

    /// The straight distance between positions that are `tolerance` apart.
    pub fn reach(self, tolerance: f64) -> f64 {
        if self.geographic {
            2.0 * (tolerance / (2.0 * RADIUS))
                .min(std::f64::consts::FRAC_PI_2)
                .sin()
        } else {
            tolerance
        }
    }

    /// The middle of some nodes, as coordinates: the mean of their positions.
    pub fn middle(self, members: &[usize], x: &[f64], y: &[f64], positions: &[[f64; 3]]) -> (f64, f64) {
        let first = members[0];
        // nodes at one place stay exactly there
        if members
            .iter()
            .all(|node| x[*node] == x[first] && y[*node] == y[first])
        {
            return (x[first], y[first]);
        }
        let count = members.len() as f64;
        let mut mean = [0.0; 3];
        for node in members {
            for axis in 0..3 {
                mean[axis] += positions[*node][axis] / count;
            }
        }
        if !self.geographic {
            return (mean[0], mean[1]);
        }
        let length = straight(&mean, &[0.0; 3]);
        if length < 1e-12 {
            // the nodes are spread evenly round the sphere, which has no middle
            return (x[first], y[first]);
        }
        let latitude = mean[2].atan2(mean[0].hypot(mean[1])).to_degrees();
        (mean[1].atan2(mean[0]).to_degrees(), latitude)
    }
}
