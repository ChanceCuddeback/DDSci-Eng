use plotters::coord::Shift;
use plotters::prelude::*;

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
    /// Axis names, drawn at the positive end of each axis.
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
        chart
            .configure_axes()
            .light_grid_style(RGBColor(235, 235, 235))
            .max_light_lines(3)
            .label_style(("sans-serif", 12))
            .draw()
            .map_err(draw_err)?;
        let font = ("sans-serif", 16).into_font();
        let axis_ends = [(xr.1, zr.0, yr.0), (xr.0, zr.0, yr.1), (xr.0, zr.1, yr.0)];
        for (label, at) in self.labels.iter().zip(axis_ends) {
            chart
                .draw_series(std::iter::once(Text::new(label.clone(), at, font.clone())))
                .map_err(draw_err)?;
        }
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
