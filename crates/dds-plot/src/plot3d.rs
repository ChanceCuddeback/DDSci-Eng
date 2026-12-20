use plotters::coord::Shift;
use plotters::coord::cartesian::Cartesian3d;
use plotters::coord::ranged1d::{BoldPoints, Ranged};
use plotters::coord::types::RangedCoordf64;
use plotters::prelude::*;
use plotters::style::text_anchor::{HPos, Pos, VPos};

use crate::{PALETTE, Result, draw_err};

/// How a [`Series3d`] is drawn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Style3d {
    /// Solid line through the points.
    Line {
        /// Stroke width in pixels.
        width: u32,
    },
    /// Unconnected circular markers.
    Points {
        /// Marker radius in pixels.
        size: u32,
    },
}

/// One `(x, y, z)` data series of a [`Plot3d`].
#[derive(Clone, Debug)]
#[must_use = "a series does nothing until it is added to a `Plot3d`"]
pub struct Series3d {
    /// Coordinates; `z` is the vertical axis.
    pub x: Vec<f64>,
    /// Second horizontal coordinate.
    pub y: Vec<f64>,
    /// Vertical coordinate.
    pub z: Vec<f64>,
    /// Legend entry; series without one are left out of the legend.
    pub label: Option<String>,
    /// Color; `None` picks the next entry of [`PALETTE`].
    pub color: Option<RGBColor>,
    /// Line or marker style.
    pub style: Style3d,
}

impl Series3d {
    /// Solid line through the points.
    ///
    /// # Panics
    ///
    /// If the coordinate slices have different lengths.
    pub fn line(x: &[f64], y: &[f64], z: &[f64]) -> Self {
        assert!(
            x.len() == y.len() && y.len() == z.len(),
            "x, y, z lengths differ"
        );
        Self {
            x: x.to_vec(),
            y: y.to_vec(),
            z: z.to_vec(),
            label: None,
            color: None,
            style: Style3d::Line { width: 1 },
        }
    }

    /// Markers at the points.
    ///
    /// # Panics
    ///
    /// If the coordinate slices have different lengths.
    pub fn points(x: &[f64], y: &[f64], z: &[f64]) -> Self {
        Self {
            style: Style3d::Points { size: 4 },
            ..Self::line(x, y, z)
        }
    }

    /// Legend entry.
    pub fn label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }

    /// Fixed color.
    pub fn color(mut self, color: RGBColor) -> Self {
        self.color = Some(color);
        self
    }

    /// Line width (or marker radius for points) in pixels.
    pub fn width(mut self, width: u32) -> Self {
        self.style = match self.style {
            Style3d::Line { .. } => Style3d::Line { width },
            Style3d::Points { .. } => Style3d::Points { size: width },
        };
        self
    }
}

/// A 3-D line/scatter plot panel (orthographic view; `z` vertical).
#[derive(Clone, Debug)]
#[must_use = "a plot does nothing until it is added to a `Figure`"]
pub struct Plot3d {
    /// Panel title.
    pub title: Option<String>,
    /// Axis names, drawn beside the middle of each labeled axis.
    pub labels: [String; 3],
    /// Data series, drawn in order.
    pub series: Vec<Series3d>,
    /// Fixed ranges per axis; `None` fits the data.
    pub ranges: [Option<(f64, f64)>; 3],
    /// Rotation about the vertical axis, in radians.
    pub yaw: f64,
    /// Elevation of the viewpoint, in radians.
    pub pitch: f64,
}

impl Default for Plot3d {
    fn default() -> Self {
        Self {
            title: None,
            labels: ["x".into(), "y".into(), "z".into()],
            series: Vec::new(),
            ranges: [None; 3],
            yaw: 0.6,
            pitch: 0.25,
        }
    }
}

impl Plot3d {
    /// Empty plot with automatic ranges and a default view.
    pub fn new() -> Self {
        Self::default()
    }

    /// Panel title.
    pub fn title(mut self, t: impl Into<String>) -> Self {
        self.title = Some(t.into());
        self
    }

    /// Axis names (default `x`, `y`, `z`).
    pub fn axis_labels(mut self, x: &str, y: &str, z: &str) -> Self {
        self.labels = [x.into(), y.into(), z.into()];
        self
    }

    /// Add a series.
    pub fn series(mut self, s: Series3d) -> Self {
        self.series.push(s);
        self
    }

    /// Viewing angles in radians: `yaw` about the vertical axis, `pitch` above the
    /// horizontal plane.
    pub fn view(mut self, yaw: f64, pitch: f64) -> Self {
        self.yaw = yaw;
        self.pitch = pitch;
        self
    }

    /// Fixed range for axis `axis` (0 = x, 1 = y, 2 = z).
    ///
    /// # Panics
    ///
    /// If `axis > 2`.
    pub fn range(mut self, axis: usize, lo: f64, hi: f64) -> Self {
        self.ranges[axis] = Some((lo, hi));
        self
    }

    fn fitted_range(&self, axis: usize) -> (f64, f64) {
        if let Some(r) = self.ranges[axis] {
            return r;
        }
        let (lo, hi) = self
            .series
            .iter()
            .flat_map(|s| match axis {
                0 => s.x.iter(),
                1 => s.y.iter(),
                _ => s.z.iter(),
            })
            .filter(|v| v.is_finite())
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| {
                (a.min(v), b.max(v))
            });
        if !lo.is_finite() {
            return (0.0, 1.0);
        }
        if hi > lo {
            (lo, hi)
        } else {
            (lo - 0.5, hi + 0.5)
        }
    }

    pub(crate) fn draw<DB: DrawingBackend>(&self, area: &DrawingArea<DB, Shift>) -> Result<()> {
        let [xr, yr, zr] = [0, 1, 2].map(|a| self.fitted_range(a));
        let mut builder = ChartBuilder::on(area);
        builder.margin(20);
        if let Some(t) = &self.title {
            builder.caption(t, ("sans-serif", 22));
        }
        // plotters draws its second axis vertically; pass (x, z, y) so `z` is up.
        let mut chart = builder
            .build_cartesian_3d(xr.0..xr.1, zr.0..zr.1, yr.0..yr.1)
            .map_err(draw_err)?;
        let (yaw, pitch) = (self.yaw, self.pitch);
        chart.with_projection(|mut pb| {
            pb.yaw = yaw;
            pb.pitch = pitch;
            pb.scale = 0.8;
            pb.into_matrix()
        });
        // plotters places its tick labels with a purely horizontal or vertical
        // offset, so labels of two axes collide where their edges meet. Keep its
        // panels, grid and axis lines, but draw ticks, labels and names ourselves.
        let blank = |_: &f64| String::new();
        chart
            .configure_axes()
            .light_grid_style(RGBColor(235, 235, 235))
            .max_light_lines(3)
            .tick_size(0)
            .x_formatter(&blank)
            .y_formatter(&blank)
            .z_formatter(&blank)
            .draw()
            .map_err(draw_err)?;
        let names = [&self.labels[0], &self.labels[2], &self.labels[1]];
        annotate_axes(chart.as_coord_spec(), area, [xr, zr, yr], names)?;
        let mut any_label = false;
        for (k, s) in self.series.iter().enumerate() {
            let color = s.color.unwrap_or(PALETTE[k % PALETTE.len()]);
            let pts =
                s.x.iter()
                    .zip(&s.z)
                    .zip(&s.y)
                    .map(|((&x, &z), &y)| (x, z, y));
            let anno = match s.style {
                Style3d::Line { width } => chart
                    .draw_series(LineSeries::new(pts, color.stroke_width(width)))
                    .map_err(draw_err)?,
                Style3d::Points { size } => chart
                    .draw_series(pts.map(|p| Circle::new(p, size, color.filled())))
                    .map_err(draw_err)?,
            };
            if let Some(l) = &s.label {
                any_label = true;
                anno.label(l.clone()).legend(move |(x, y)| {
                    PathElement::new([(x, y), (x + 20, y)], color.stroke_width(2))
                });
            }
        }
        if any_label {
            chart
                .configure_series_labels()
                .background_style(WHITE.mix(0.85))
                .border_style(BLACK)
                .position(SeriesLabelPosition::UpperRight)
                .draw()
                .map_err(draw_err)?;
        }
        Ok(())
    }
}

/// A box edge: start and end corners, in plotters' axis order.
type Edge = ([f64; 3], [f64; 3]);

type Coord3 = Cartesian3d<RangedCoordf64, RangedCoordf64, RangedCoordf64>;

/// Font size of tick labels and axis names, in pixels.
const TICK_FONT: f64 = 12.0;
const NAME_FONT: f64 = 16.0;

/// The box edge plotters draws axis `idx` on, in plotters' axis order (x, up, depth).
///
/// Mirrors `Cartesian3d`'s `draw_axis_panel` / `draw_axis` in plotters 0.3.7: each
/// axis has a back panel at its farther end, and the axis runs along the nearest
/// edge lying on one of the other two back panels (ties go to the higher edge).
fn axis_edge(coord: &Coord3, r: [(f64, f64); 3], idx: usize) -> Edge {
    let depth = |v: [f64; 3]| coord.projected_depth(&v[0], &v[1], &v[2]);
    let lo = [r[0].0, r[1].0, r[2].0];
    let back: [f64; 3] = std::array::from_fn(|a| {
        let mut c = lo;
        c[a] = r[a].1;
        if depth(lo) >= depth(c) {
            r[a].0
        } else {
            r[a].1
        }
    });
    let mut best: Option<((i32, i32), Edge)> = None;
    for i in (0..3).filter(|&i| i != idx) {
        let j = 3 - i - idx;
        for val in [r[j].0, r[j].1] {
            let mut s = [0.0; 3];
            s[i] = back[i];
            s[j] = val;
            let mut e = s;
            s[idx] = r[idx].0;
            e[idx] = r[idx].1;
            let y = |v: [f64; 3]| coord.translate(&(v[0], v[1], v[2])).1;
            let key = (depth(s) + depth(e), y(s) + y(e));
            if best.is_none_or(|(k, _)| key < k) {
                best = Some((key, (s, e)));
            }
        }
    }
    best.map_or((lo, lo), |(_, edge)| edge)
}

/// Approximate pixel extent of `text` in a sans-serif font of size `font`.
#[expect(clippy::cast_precision_loss, reason = "label lengths are tiny")]
fn text_size(text: &str, font: f64) -> (f64, f64) {
    (0.55 * font * text.chars().count() as f64, font)
}

/// Text anchor that puts a label on the side of its point that `n` points to.
fn anchor(n: (f64, f64)) -> Pos {
    let h = if n.0 > 0.4 {
        HPos::Left
    } else if n.0 < -0.4 {
        HPos::Right
    } else {
        HPos::Center
    };
    let v = if n.1 > 0.4 {
        VPos::Top
    } else if n.1 < -0.4 {
        VPos::Bottom
    } else {
        VPos::Center
    };
    Pos::new(h, v)
}

/// Bounding box `(x0, y0, x1, y1)` of a label of size `size` anchored at `p` by `pos`.
fn label_rect(p: (f64, f64), size: (f64, f64), pos: Pos) -> (f64, f64, f64, f64) {
    let x0 = match pos.h_pos {
        HPos::Left => p.0,
        HPos::Right => p.0 - size.0,
        HPos::Center => p.0 - size.0 / 2.0,
    };
    let y0 = match pos.v_pos {
        VPos::Top => p.1,
        VPos::Bottom => p.1 - size.1,
        VPos::Center => p.1 - size.1 / 2.0,
    };
    (x0, y0, x0 + size.0, y0 + size.1)
}

fn overlaps(a: (f64, f64, f64, f64), b: (f64, f64, f64, f64)) -> bool {
    const GAP: f64 = 2.0;
    a.0 < b.2 + GAP && b.0 < a.2 + GAP && a.1 < b.3 + GAP && b.1 < a.3 + GAP
}

/// Tick marks, tick labels and axis names on the edges plotters drew the axes on.
///
/// Labels sit outward from the box, perpendicular to their edge; a tick label that
/// would overlap one already drawn is skipped. `r` and `names` are in plotters'
/// axis order (x, up, depth).
#[expect(
    clippy::cast_possible_truncation,
    reason = "pixel coordinates are far inside i32"
)]
fn annotate_axes<DB: DrawingBackend>(
    coord: &Coord3,
    area: &DrawingArea<DB, Shift>,
    r: [(f64, f64); 3],
    names: [&String; 3],
) -> Result<()> {
    let px = |v: [f64; 3]| {
        let (x, y) = coord.translate(&(v[0], v[1], v[2]));
        (f64::from(x), f64::from(y))
    };
    let base = area.get_base_pixel();
    let local = |p: (f64, f64)| (p.0.round() as i32 - base.0, p.1.round() as i32 - base.1);
    let centre = px(std::array::from_fn(|a| f64::midpoint(r[a].0, r[a].1)));
    let mut placed: Vec<(f64, f64, f64, f64)> = Vec::new();
    for (idx, name) in names.into_iter().enumerate() {
        let (s, e) = axis_edge(coord, r, idx);
        let (ps, pe) = (px(s), px(e));
        let (dx, dy) = (pe.0 - ps.0, pe.1 - ps.1);
        let len = dx.hypot(dy);
        if len < 1.0 {
            continue; // axis seen end-on
        }
        let mid = (f64::midpoint(ps.0, pe.0), f64::midpoint(ps.1, pe.1));
        let mut n = (-dy / len, dx / len);
        if n.0 * (mid.0 - centre.0) + n.1 * (mid.1 - centre.1) < 0.0 {
            n = (-n.0, -n.1);
        }
        let pos = anchor(n);
        let style = TextStyle::from(("sans-serif", TICK_FONT).into_font()).pos(pos);
        let span = r[idx].1 - r[idx].0;
        let mut extent: f64 = 0.0;
        for v in RangedCoordf64::from(r[idx].0..r[idx].1).key_points(BoldPoints(10)) {
            let mut at = s;
            at[idx] = v;
            let p = px(at);
            let tick_end = (p.0 + 4.0 * n.0, p.1 + 4.0 * n.1);
            area.draw(&PathElement::new([local(p), local(tick_end)], BLACK))
                .map_err(draw_err)?;
            let text = crate::line_plot::tick(crate::line_plot::snap_zero(v, span));
            let size = text_size(&text, TICK_FONT);
            let at = (p.0 + 7.0 * n.0, p.1 + 7.0 * n.1);
            let rect = label_rect(at, size, pos);
            if placed.iter().any(|&q| overlaps(q, rect)) {
                continue;
            }
            placed.push(rect);
            extent = extent.max(size.0 * n.0.abs() + size.1 * n.1.abs());
            area.draw(&Text::new(text, local(at), style.clone()))
                .map_err(draw_err)?;
        }
        let offset = 7.0 + extent + 8.0;
        let at = (mid.0 + offset * n.0, mid.1 + offset * n.1);
        let size = text_size(name, NAME_FONT);
        placed.push(label_rect(at, size, pos));
        let style = TextStyle::from(("sans-serif", NAME_FONT).into_font()).pos(pos);
        area.draw(&Text::new(name.clone(), local(at), style))
            .map_err(draw_err)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges_fit_data_or_use_fixed() {
        let p = Plot3d::new()
            .series(Series3d::line(&[0.0, 2.0], &[-1.0, 1.0], &[5.0, 5.0]))
            .range(0, -3.0, 3.0);
        assert_eq!(p.fitted_range(0), (-3.0, 3.0));
        assert_eq!(p.fitted_range(1), (-1.0, 1.0));
        assert_eq!(p.fitted_range(2), (4.5, 5.5));
    }
}
