//! Pairs of points within a distance of each other.

/// Find all pairs of points no further apart than `tolerance`.
///
/// `xy` is interleaved. Each pair is returned once, lower position first,
/// sorted. Points are sorted into a grid of cells as wide as the tolerance, so
/// a point's partners are in its own cell or one of the eight around it.
/// Memory: 20 bytes per point, plus the pairs found.
pub fn point_pairs(xy: &[f64], tolerance: f64) -> (Vec<i64>, Vec<i64>) {
    let mut pairs = Vec::new();
    visit_point_pairs(xy, tolerance, |first, second| {
        pairs.push((i64::from(first), i64::from(second)));
    });
    pairs.sort_unstable();
    pairs.into_iter().unzip()
}

/// Return the first position in the connected group of each point.
///
/// Visit nearby pairs directly to keep working memory linear even if a dense
/// cluster has a quadratic number of matches.
pub fn point_components(xy: &[f64], tolerance: f64) -> Vec<i64> {
    let n = xy.len() / 2;
    assert!(n <= u32::MAX as usize, "more than 2^32 points");
    let mut parent: Vec<u32> = (0..n as u32).collect();
    visit_point_pairs(xy, tolerance, |first, second| {
        crate::components::link_pair(&mut parent, first, second);
    });
    crate::components::settle(&mut parent);
    parent.into_iter().map(i64::from).collect()
}

fn visit_point_pairs(xy: &[f64], tolerance: f64, mut visit: impl FnMut(u32, u32)) {
    let n = xy.len() / 2;
    assert!(n <= u32::MAX as usize, "more than 2^32 points");
    if n < 2 {
        return;
    }
    let cell = if tolerance > 0.0 {
        tolerance
    } else {
        // only coincident points match: any cell size is correct, so pick one
        // that puts about one point in each cell
        let (mut low, mut high) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
        for p in xy.chunks_exact(2) {
            low = [low[0].min(p[0]), low[1].min(p[1])];
            high = [high[0].max(p[0]), high[1].max(p[1])];
        }
        let side = ((high[0] - low[0]).max(high[1] - low[1]) / (n as f64).sqrt()).max(f64::MIN_POSITIVE);
        if side.is_finite() {
            side
        } else {
            1.0
        }
    };
    let cell_of = |i: usize| ((xy[2 * i] / cell).floor() as i64, (xy[2 * i + 1] / cell).floor() as i64);
    let mut sorted: Vec<((i64, i64), u32)> = (0..n).map(|i| (cell_of(i), i as u32)).collect();
    sorted.sort_unstable();

    let limit = tolerance * tolerance;
    for &((cx, cy), i) in &sorted {
        let (x, y) = (xy[2 * i as usize], xy[2 * i as usize + 1]);
        for dx in -1..=1 {
            // the three cells above one another are adjacent in sorted order
            let Some(column) = cx.checked_add(dx) else { continue };
            let from = sorted.partition_point(|&(c, _)| c < (column, cy.saturating_sub(1)));
            for &((ox, oy), j) in &sorted[from..] {
                if ox != column || oy > cy.saturating_add(1) {
                    break;
                }
                if j <= i {
                    continue;
                }
                let (ddx, ddy) = (xy[2 * j as usize] - x, xy[2 * j as usize + 1] - y);
                let nearby = if tolerance == 0.0 {
                    ddx == 0.0 && ddy == 0.0
                } else if limit.is_normal() {
                    ddx * ddx + ddy * ddy <= limit
                } else {
                    ddx.hypot(ddy) <= tolerance
                };
                if nearby {
                    visit(i, j);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_near_and_coincident_points() {
        let xy = [0.0, 0.0, 0.05, 0.0, 5.0, 5.0, 0.0, 0.0, -0.05, -0.05];
        assert_eq!(point_pairs(&xy, 0.0), (vec![0], vec![3]));
        assert_eq!(point_pairs(&xy, 0.06), (vec![0, 0, 1], vec![1, 3, 3]));
        assert_eq!(point_pairs(&xy, 0.08), (vec![0, 0, 0, 1, 3], vec![1, 3, 4, 3, 4]));
    }

    #[test]
    fn visits_transitive_groups_without_retaining_pairs() {
        let xy = [0.0, 0.0, 1.0, 0.0, 2.0, 0.0, 10.0, 0.0];
        assert_eq!(point_components(&xy, 1.0), vec![0, 0, 0, 3]);
    }

    #[test]
    fn extreme_coordinates_and_tolerances_do_not_change_exactness() {
        let xy = [1e200, 0.0, 1e200, 0.0, 1e201, 0.0];
        assert_eq!(point_pairs(&xy, 1e-200), (vec![0], vec![1]));
        assert_eq!(point_pairs(&xy, 1e200), (vec![0], vec![1]));
        assert_eq!(point_pairs(&[0.0, 0.0, 1e-200, 0.0], 0.0), (vec![], vec![]));
    }
}
