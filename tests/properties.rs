//! Property tests for line and polygon clipping.
//!
//! A unit test checks one input against its expected output. A property test checks a rule that
//! must hold for every input, and [proptest] looks for an input that breaks it.
//!
//! # Reading these tests
//!
//! ```ignore
//! fn stays_inside_window(line in line(), window in window()) { ... }
//! ```
//!
//! - `line in line()` means "run this test with many different lines". The part after `in` is a
//!   *strategy*, which describes how to generate a value. The strategies are below the tests.
//! - `prop_assert!` is like `assert!`. When it fails, proptest retries with simpler inputs and
//!   reports the simplest one that still fails.
//! - `prop_map` builds one strategy from another, such as a point from two numbers.
//! - `prop_oneof!` picks one of several strategies each time.
//!
//! # Running them
//!
//! `cargo test` tries the same 256 inputs per test every time. To search for new failures, try more
//! inputs with a different seed:
//!
//! ```shell
//! PROPTEST_CASES=1000000 PROPTEST_RNG_SEED=1 cargo test --release --test properties
//! ```
//!
//! When a test fails, add a unit test for the input it reports next to the code at fault. A test
//! that never finishes reports nothing, but the test runner names it after 60 seconds.
//!
//! [proptest]: https://proptest-rs.github.io/proptest/
#![allow(
    clippy::suboptimal_flops,
    reason = "mul_add makes the formulas harder to read"
)]

use std::env;

use line_clipping::cohen_sutherland::clip_line;
use line_clipping::sutherland_hodgman::clip_polygon;
use line_clipping::{LineSegment, Point, Polygon, Window};
use proptest::array::uniform4;
use proptest::collection::vec;
use proptest::prelude::*;
use proptest::sample::select;
use proptest::test_runner::RngSeed;

/// The rounding error allowed for coordinates between -10 and 10.
const TOLERANCE: f64 = 1e-9;

/// 2 to the power of 1000, or about 1e301.
const LARGE: f64 = f64::from_bits((1023 + 1000) << 52);

/// The first three rules define a correct result: it is inside the window, it is part of the
/// original line, and nothing visible is missing.
mod lines {
    use super::*;

    proptest! {
        #![proptest_config(config())]

        #[test]
        fn stays_inside_window(line in line(), window in window()) {
            if let Some(clipped) = clip_line(line, window) {
                prop_assert!(is_inside(clipped.p1, window, 0.0), "{clipped:?}");
                prop_assert!(is_inside(clipped.p2, window, 0.0), "{clipped:?}");
            }
        }

        #[test]
        fn stays_on_original_line(line in line(), window in window()) {
            if let Some(clipped) = clip_line(line, window) {
                prop_assert!(is_on_line(clipped.p1, line), "{clipped:?}");
                prop_assert!(is_on_line(clipped.p2, line), "{clipped:?}");
            }
        }

        /// Picks any visible point on the line, and checks that clipping doesn't remove it.
        #[test]
        fn keeps_visible_points((line, window, visible) in line_through_window()) {
            let clipped = clip_line(line, window);
            let is_kept = clipped.is_some_and(|clipped| is_on_line(visible, clipped));
            prop_assert!(is_kept, "{clipped:?}");
        }

        #[test]
        fn already_inside_is_unchanged(line in line(), window in window()) {
            let line = LineSegment::new(move_inside(line.p1, window), move_inside(line.p2, window));
            prop_assert_eq!(clip_line(line, window), Some(line));
        }

        #[test]
        fn swapping_endpoints_swaps_result((line, window, _) in line_through_window()) {
            let clipped = clip_line(line, window).unwrap();
            let swapped = clip_line(LineSegment::new(line.p2, line.p1), window).unwrap();
            prop_assert!(distance(clipped.p1, swapped.p2) < TOLERANCE, "{clipped:?} {swapped:?}");
            prop_assert!(distance(clipped.p2, swapped.p1) < TOLERANCE, "{clipped:?} {swapped:?}");
        }

        /// Multiplying by a power of two is exact, so the results must match exactly. The numbers are
        /// so large that multiplying two of them overflows.
        #[test]
        fn scaling_up_scales_result(line in line(), window in window()) {
            let scale = |point: Point| Point::new(point.x * LARGE, point.y * LARGE);
            let scale_line = |line: LineSegment| LineSegment::new(scale(line.p1), scale(line.p2));
            let Window { x_min, x_max, y_min, y_max } = window;
            let large_window =
                Window::new(x_min * LARGE, x_max * LARGE, y_min * LARGE, y_max * LARGE);
            let expected = clip_line(line, window).map(scale_line);
            prop_assert_eq!(clip_line(scale_line(line), large_window), expected);
        }

        /// Uses windows with reversed bounds, and numbers so large that the math overflows. There
        /// is nothing to assert, because this fails by never finishing.
        #[test]
        fn always_finishes(
            [x1, y1, x2, y2] in uniform4(extreme_coordinate()),
            [x_min, x_max, y_min, y_max] in uniform4(extreme_coordinate()),
        ) {
            let line = LineSegment::new(Point::new(x1, y1), Point::new(x2, y2));
            let _ = clip_line(line, Window::new(x_min, x_max, y_min, y_max));
        }
    }
}

mod polygons {
    use super::*;

    proptest! {
        #![proptest_config(config())]

        #[test]
        fn stays_inside_window(polygon in polygon(), window in window()) {
            let clipped = clip_polygon(&polygon, window);
            let is_inside = |&vertex: &Point| is_inside(vertex, window, TOLERANCE);
            prop_assert!(clipped.vertices.iter().all(is_inside), "{clipped:?}");
        }

        #[test]
        fn already_inside_is_unchanged(polygon in polygon(), window in window()) {
            let vertices = polygon.vertices.into_iter();
            let vertices: Vec<_> = vertices.map(|vertex| move_inside(vertex, window)).collect();
            let polygon = Polygon::from(vertices);
            prop_assert_eq!(clip_polygon(&polygon, window), polygon);
        }

        /// Cuts the polygon into four pieces that meet at a point, by clipping it to four windows:
        ///
        /// ```text
        /// ┌──────────┬─────┐ 10
        /// │ top left │     │
        /// ├──────────┼─────┤ y
        /// │          │     │
        /// └──────────┴─────┘ -10
        /// -10        x     10
        /// ```
        ///
        /// The areas of the pieces must add up to the area of the polygon. If clipping leaves a
        /// piece in several parts, the edges that join them enclose no area.
        #[test]
        fn pieces_add_up_to_original_area(polygon in polygon(), Point { x, y } in point()) {
            let area = |window| signed_area(&clip_polygon(&polygon, window));
            let top_left = area(Window::new(-10.0, x, y, 10.0));
            let top_right = area(Window::new(x, 10.0, y, 10.0));
            let bottom_left = area(Window::new(-10.0, x, -10.0, y));
            let bottom_right = area(Window::new(x, 10.0, -10.0, y));
            let total = top_left + top_right + bottom_left + bottom_right;
            prop_assert!((total - signed_area(&polygon)).abs() < TOLERANCE, "{total}");
        }
    }
}

/// Uses a fixed seed unless `PROPTEST_RNG_SEED` is set, so that a pull request only fails because
/// of its own changes.
fn config() -> ProptestConfig {
    let mut config = ProptestConfig {
        // Don't write failing inputs to a file. They belong in unit tests.
        failure_persistence: None,
        ..ProptestConfig::default()
    };
    if env::var_os("PROPTEST_RNG_SEED").is_none() {
        config.rng_seed = RngSeed::Fixed(0);
    }
    config
}

// Strategies: how to generate the inputs.

/// A line, a window it passes through, and a point on the line that is inside the window.
///
/// Most random lines miss a random window. This starts from a point on the line and puts the window
/// around it, so every line is useful. The window's edges are at least 0.1 from the point, because
/// rounding can reject a line that only touches a corner.
fn line_through_window() -> impl Strategy<Value = (LineSegment, Window, Point)> {
    let fraction_along_line = 0.0..=1.0;
    let distances_to_edges = uniform4(0.1..=5.0);
    (line(), fraction_along_line, distances_to_edges).prop_map(
        |(line, fraction, [left, right, bottom, top])| {
            let LineSegment { p1, p2 } = line;
            let x = p1.x + fraction * (p2.x - p1.x);
            let y = p1.y + fraction * (p2.y - p1.y);
            let window = Window::new(x - left, x + right, y - bottom, y + top);
            (line, window, Point::new(x, y))
        },
    )
}

fn line() -> impl Strategy<Value = LineSegment> {
    (point(), point()).prop_map(|(p1, p2)| LineSegment::new(p1, p2))
}

/// Up to eight vertices in any order, so the edges often cross each other.
fn polygon() -> impl Strategy<Value = Polygon> {
    vec(point(), 0..=8).prop_map(Polygon::from)
}

/// The window between two opposite corners. It sometimes has no width or height.
fn window() -> impl Strategy<Value = Window> {
    (point(), point())
        .prop_map(|(a, b)| Window::new(a.x.min(b.x), a.x.max(b.x), a.y.min(b.y), a.y.max(b.y)))
}

fn point() -> impl Strategy<Value = Point> {
    (coordinate(), coordinate()).prop_map(|(x, y)| Point::new(x, y))
}

/// A coordinate that may be too large to calculate with, or not a number.
fn extreme_coordinate() -> impl Strategy<Value = f64> {
    let extremes = [
        f64::MIN_POSITIVE,
        1e200,
        -1e200,
        f64::MAX,
        f64::MIN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ];
    prop_oneof![coordinate(), select(extremes.to_vec())]
}

/// Half the time a small whole number, so that points often line up with each other and with the
/// window's edges. Otherwise any number from -10 to 10.
fn coordinate() -> impl Strategy<Value = f64> {
    let whole_number = (-3..=3_i8).prop_map(f64::from);
    prop_oneof![whole_number, -10.0..=10.0]
}

// Helpers for the checks.

fn is_inside(point: Point, window: Window, tolerance: f64) -> bool {
    let x_range = window.x_min - tolerance..=window.x_max + tolerance;
    let y_range = window.y_min - tolerance..=window.y_max + tolerance;
    x_range.contains(&point.x) && y_range.contains(&point.y)
}

/// Whether going through `point` on the way from one end of the line to the other adds no distance.
///
/// A point slightly beside a line adds very little, so this allows points up to about 0.0001 away.
fn is_on_line(point: Point, line: LineSegment) -> bool {
    let distance_through_point = distance(line.p1, point) + distance(point, line.p2);
    distance_through_point - distance(line.p1, line.p2) < TOLERANCE
}

fn distance(a: Point, b: Point) -> f64 {
    (a.x - b.x).hypot(a.y - b.y)
}

/// Moves a point outside the window to the nearest edge.
fn move_inside(point: Point, window: Window) -> Point {
    let x = point.x.clamp(window.x_min, window.x_max);
    let y = point.y.clamp(window.y_min, window.y_max);
    Point::new(x, y)
}

/// The area by the [shoelace formula](https://en.wikipedia.org/wiki/Shoelace_formula), which is
/// negative for clockwise polygons.
fn signed_area(polygon: &Polygon) -> f64 {
    let vertices = &polygon.vertices;
    let next_vertices = vertices.iter().cycle().skip(1);
    let edges = vertices.iter().zip(next_vertices);
    let doubled_area: f64 = edges.map(|(a, b)| a.x * b.y - b.x * a.y).sum();
    doubled_area / 2.0
}
