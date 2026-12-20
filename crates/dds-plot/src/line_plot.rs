use plotters::coord::Shift;
use plotters::coord::ranged1d::{AsRangedCoord, ValueFormatter};
use plotters::prelude::*;

use crate::{PALETTE, Result, draw_err};

/// How a [`Series`] is drawn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SeriesStyle {
    /// Solid line.
    Line {
        /// Stroke width in pixels.
        width: u32,
    },
    /// Dashed line.
    Dashed {
        /// Stroke width in pixels.
        width: u32,
    },
    /// Unconnected circular markers.
    Points {
        /// Marker radius in pixels.
        size: u32,
    },
    /// Filled bars from zero to each `y`, centred on `x` (bar charts, histograms).
    Bars {
        /// Bar width as a percentage of the smallest spacing between `x` values.
        percent: u32,
    },
}

/// One `(x, y)` data series.
#[derive(Clone, Debug)]
#[must_use = "a series does nothing until it is added to a `LinePlot`"]
pub struct Series {
    /// Abscissae.
    pub x: Vec<f64>,
    /// Ordinates, same length as `x`.
    pub y: Vec<f64>,
    /// Legend entry; series without one are left out of the legend.
    pub label: Option<String>,
    /// Color; `None` picks the next entry of [`PALETTE`].
    pub color: Option<RGBColor>,
    /// Line or marker style.
    pub style: SeriesStyle,
}

impl Series {
    /// Solid line through the points.
    ///
    /// # Panics
    ///
    /// If `x` and `y` have different lengths.
    pub fn line(x: &[f64], y: &[f64]) -> Self {
        assert_eq!(x.len(), y.len(), "x and y lengths differ");
        Self {
            x: x.to_vec(),
            y: y.to_vec(),
            label: None,
            color: None,
            style: SeriesStyle::Line { width: 2 },
        }
    }

    /// Line against the index `0, 1, 2, ...` (like MATLAB's `plot(y)`).
    pub fn indexed(y: &[f64]) -> Self {
        let x: Vec<f64> = (0..y.len()).map(|i| i as f64).collect();
        Self::line(&x, y)
    }

    /// Unconnected markers.
    ///
    /// # Panics
    ///
    /// If `x` and `y` have different lengths.
    pub fn points(x: &[f64], y: &[f64]) -> Self {
        Self {
            style: SeriesStyle::Points { size: 3 },
            ..Self::line(x, y)
        }
    }

    /// Bars from zero to each `y`, centred on `x`, 80% as wide as the `x` spacing
    /// (like `plt.bar`; for a histogram pass the bin centres and counts).
    ///
    /// # Panics
    ///
    /// If `x` and `y` have different lengths.
    pub fn bars(x: &[f64], y: &[f64]) -> Self {
        Self {
            style: SeriesStyle::Bars { percent: 80 },
            ..Self::line(x, y)
        }
    }

    /// Legend entry.
    pub fn label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }

    /// Fixed color instead of the next palette entry.
    pub fn color(mut self, color: RGBColor) -> Self {
        self.color = Some(color);
        self
    }

    /// Line width in pixels, marker radius for a point series, or bar width in
    /// percent of the spacing for a bar series. The style
    /// (solid, dashed, points) is kept.
    pub fn width(mut self, width: u32) -> Self {
        self.style = match self.style {
            SeriesStyle::Line { .. } => SeriesStyle::Line { width },
            SeriesStyle::Dashed { .. } => SeriesStyle::Dashed { width },
            SeriesStyle::Points { .. } => SeriesStyle::Points { size: width },
            SeriesStyle::Bars { .. } => SeriesStyle::Bars { percent: width },
        };
        self
    }

    /// Draw as a dashed line.
    pub fn dashed(mut self) -> Self {
        let width = match self.style {
            SeriesStyle::Line { width } | SeriesStyle::Dashed { width } => width,
            SeriesStyle::Points { .. } | SeriesStyle::Bars { .. } => 2,
        };
        self.style = SeriesStyle::Dashed { width };
        self
    }
}

impl Series {
    /// Half the bar width in data units (zero unless drawn as bars).
    fn bar_half_width(&self) -> f64 {
        let SeriesStyle::Bars { percent } = self.style else {
            return 0.0;
        };
        let mut xs: Vec<f64> = self.x.iter().copied().filter(|v| v.is_finite()).collect();
        xs.sort_by(f64::total_cmp);
        let spacing = xs
            .windows(2)
            .map(|w| w[1] - w[0])
            .filter(|d| *d > 0.0)
            .fold(f64::INFINITY, f64::min);
        let spacing = if spacing.is_finite() { spacing } else { 1.0 };
        0.5 * spacing * f64::from(percent) / 100.0
    }
}

/// A 2-D line/scatter plot panel.
#[derive(Clone, Debug, Default)]
#[must_use = "a plot does nothing until it is added to a `Figure`"]
pub struct LinePlot {
    /// Panel title.
    pub title: Option<String>,
    /// X-axis label.
    pub x_label: Option<String>,
    /// Y-axis label.
    pub y_label: Option<String>,
    /// Data series, drawn in order.
    pub series: Vec<Series>,
    /// Logarithmic x axis.
    pub log_x: bool,
    /// Logarithmic y axis.
    pub log_y: bool,
    /// Fixed x range; `None` fits the data.
    pub x_range: Option<(f64, f64)>,
    /// Fixed y range; `None` fits the data with a small margin.
    pub y_range: Option<(f64, f64)>,
}

impl LinePlot {
    /// Empty plot with automatic axis ranges.
    pub fn new() -> Self {
        Self::default()
    }

    /// Panel title.
    pub fn title(mut self, t: impl Into<String>) -> Self {
        self.title = Some(t.into());
        self
    }

    /// X-axis label.
    pub fn x_label(mut self, l: impl Into<String>) -> Self {
        self.x_label = Some(l.into());
        self
    }

    /// Y-axis label.
    pub fn y_label(mut self, l: impl Into<String>) -> Self {
        self.y_label = Some(l.into());
        self
    }

    /// Add a data series.
    pub fn series(mut self, s: Series) -> Self {
        self.series.push(s);
        self
    }

    /// Logarithmic x axis (like `semilogx`, used for Bode plots). Points with
    /// non-positive x are dropped.
    pub fn log_x(mut self, on: bool) -> Self {
        self.log_x = on;
        self
    }

    /// Logarithmic y axis (like `semilogy`). Non-positive values are dropped.
    pub fn log_y(mut self, on: bool) -> Self {
        self.log_y = on;
        self
    }

    /// Fix the x range.
    pub fn x_range(mut self, lo: f64, hi: f64) -> Self {
        self.x_range = Some((lo, hi));
        self
    }

    /// Fix the y range.
    pub fn y_range(mut self, lo: f64, hi: f64) -> Self {
        self.y_range = Some((lo, hi));
        self
    }

    fn keep(&self, x: f64, y: f64) -> bool {
        x.is_finite() && y.is_finite() && (!self.log_x || x > 0.0) && (!self.log_y || y > 0.0)
    }

    fn data_bounds(&self) -> ((f64, f64), (f64, f64)) {
        let mut xb = (f64::INFINITY, f64::NEG_INFINITY);
        let mut yb = (f64::INFINITY, f64::NEG_INFINITY);
        for s in &self.series {
            let half = s.bar_half_width();
            for (&x, &y) in s.x.iter().zip(&s.y) {
                if !self.keep(x, y) {
                    continue;
                }
                xb = (xb.0.min(x - half), xb.1.max(x + half));
                yb = (yb.0.min(y), yb.1.max(y));
                if half > 0.0 && !self.log_y {
                    // Bars start at zero.
                    yb = (yb.0.min(0.0), yb.1.max(0.0));
                }
            }
        }
        #[expect(
            clippy::float_cmp,
            reason = "only an exactly zero-width range needs widening"
        )]
        let fix = |b: (f64, f64)| {
            if !b.0.is_finite() {
                (0.0, 1.0)
            } else if b.0 == b.1 {
                (b.0 - 0.5, b.1 + 0.5)
            } else {
                b
            }
        };
        (fix(xb), fix(yb))
    }

    pub(crate) fn draw<DB: DrawingBackend>(&self, area: &DrawingArea<DB, Shift>) -> Result<()> {
        let (xb, yb) = self.data_bounds();
        let x = self.x_range.unwrap_or(xb);
        let y = self.y_range.unwrap_or(if self.log_y {
            (yb.0 * 0.8, yb.1 * 1.25)
        } else {
            let pad = 0.05 * (yb.1 - yb.0);
            (yb.0 - pad, yb.1 + pad)
        });
        let (xr, yr) = (x.0..x.1, y.0..y.1);
        // Ticks within round-off of zero (e.g. -0.4 + 2 * 0.2) print as "0".
        // Only on linear axes: a log axis never has a tick at zero.
        let span = |lo: f64, hi: f64, log: bool| if log { 0.0 } else { (hi - lo).abs() };
        let spans = (span(x.0, x.1, self.log_x), span(y.0, y.1, self.log_y));
        // Log axes get explicit ticks: plotters places none on a range shorter
        // than a decade.
        let log_axis = |r: std::ops::Range<f64>| {
            let (major, minor) = log_ticks(r.start, r.end);
            r.log_scale()
                .with_key_points(major)
                .with_light_points(minor)
        };
        match (self.log_x, self.log_y) {
            (false, false) => self.draw_with(area, xr, yr, spans),
            (false, true) => self.draw_with(area, xr, log_axis(yr), spans),
            (true, false) => self.draw_with(area, log_axis(xr), yr, spans),
            (true, true) => self.draw_with(area, log_axis(xr), log_axis(yr), spans),
        }
    }

    fn draw_with<DB, X, Y>(
        &self,
        area: &DrawingArea<DB, Shift>,
        x: X,
        y: Y,
        (x_span, y_span): (f64, f64),
    ) -> Result<()>
    where
        DB: DrawingBackend,
        X: AsRangedCoord<Value = f64>,
        X::CoordDescType: ValueFormatter<f64>,
        Y: AsRangedCoord<Value = f64>,
        Y::CoordDescType: ValueFormatter<f64>,
    {
        let mut builder = ChartBuilder::on(area);
        builder
            .margin(12)
            .x_label_area_size(40)
            .y_label_area_size(60);
        if let Some(t) = &self.title {
            builder.caption(t, ("sans-serif", 22));
        }
        let mut chart = builder.build_cartesian_2d(x, y).map_err(draw_err)?;
        let x_fmt = |v: &f64| tick(snap_zero(*v, x_span));
        let y_fmt = |v: &f64| tick(snap_zero(*v, y_span));
        let mut mesh = chart.configure_mesh();
        mesh.light_line_style(RGBColor(235, 235, 235))
            .x_label_formatter(&x_fmt)
            .y_label_formatter(&y_fmt);
        if let Some(l) = &self.x_label {
            mesh.x_desc(l);
        }
        if let Some(l) = &self.y_label {
            mesh.y_desc(l);
        }
        mesh.draw().map_err(draw_err)?;

        let mut any_label = false;
        for (k, s) in self.series.iter().enumerate() {
            let color = s.color.unwrap_or(PALETTE[k % PALETTE.len()]);
            let pts =
                s.x.iter()
                    .zip(&s.y)
                    .filter(|&(&x, &y)| self.keep(x, y))
                    .map(|(&x, &y)| (x, y));
            let anno = match s.style {
                SeriesStyle::Line { width } if width > 1 => {
                    // plotters widens a polyline with mitered joins, which spike far
                    // past sharp turns (peaks of dense oscillating data); separate
                    // two-point segments have no joins.
                    let pts: Vec<(f64, f64)> = pts.collect();
                    let style = color.stroke_width(width);
                    chart
                        .draw_series(
                            pts.windows(2)
                                .map(move |w| PathElement::new(vec![w[0], w[1]], style)),
                        )
                        .map_err(draw_err)?
                }
                SeriesStyle::Line { width } => chart
                    .draw_series(LineSeries::new(pts, color.stroke_width(width)))
                    .map_err(draw_err)?,
                SeriesStyle::Dashed { width } => chart
                    .draw_series(DashedLineSeries::new(pts, 8, 5, color.stroke_width(width)))
                    .map_err(draw_err)?,
                SeriesStyle::Points { size } => chart
                    .draw_series(pts.map(|p| Circle::new(p, size, color.filled())))
                    .map_err(draw_err)?,
                SeriesStyle::Bars { .. } => {
                    let half = s.bar_half_width();
                    chart
                        .draw_series(pts.map(|(x, y)| {
                            Rectangle::new([(x - half, 0.0), (x + half, y)], color.filled())
                        }))
                        .map_err(draw_err)?
                }
            };
            if let Some(l) = &s.label {
                any_label = true;
                let style = s.style;
                anno.label(l)
                    .legend(move |(x, y)| -> DynElement<'static, _, _> {
                        match style {
                            SeriesStyle::Line { .. } | SeriesStyle::Dashed { .. } => {
                                PathElement::new(vec![(x, y), (x + 20, y)], color.stroke_width(2))
                                    .into_dyn()
                            }
                            SeriesStyle::Points { .. } => {
                                Circle::new((x + 10, y), 4, color.filled()).into_dyn()
                            }
                            SeriesStyle::Bars { .. } => {
                                Rectangle::new([(x + 4, y - 5), (x + 16, y + 5)], color.filled())
                                    .into_dyn()
                            }
                        }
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

/// Labeled (major) and grid-only (minor) ticks for a log axis over `[lo, hi]`.
///
/// Major ticks are the powers of ten in range; when there are fewer than three,
/// `1, 2, 5 × 10ᵏ`, and when even those are fewer than three, every
/// `m × 10ᵏ` for `m = 1…9`. Minor ticks are every `m × 10ᵏ`, or every
/// `m × 10ᵏ` at a tenth of that spacing when the major ticks already use them.
fn log_ticks(lo: f64, hi: f64) -> (Vec<f64>, Vec<f64>) {
    let (lo, hi) = (lo.min(hi), lo.max(hi));
    if !(lo > 0.0 && hi.is_finite()) {
        return (Vec::new(), Vec::new());
    }
    let in_range = |v: &f64| *v >= lo * (1.0 - 1e-12) && *v <= hi * (1.0 + 1e-12);
    #[expect(
        clippy::cast_possible_truncation,
        reason = "decade exponents of f64 fit in i32"
    )]
    let decades = (lo.log10().floor() as i32)..=(hi.log10().ceil() as i32);
    let with = |mantissas: &[f64], step: f64| -> Vec<f64> {
        decades
            .clone()
            .flat_map(|k| mantissas.iter().map(move |m| m * step * 10f64.powi(k)))
            .filter(in_range)
            .collect()
    };
    let all: Vec<f64> = (1..10).map(f64::from).collect();
    let tenths: Vec<f64> = (10..100).map(f64::from).collect();
    for major in [&[1.0][..], &[1.0, 2.0, 5.0]] {
        let ticks = with(major, 1.0);
        if ticks.len() >= 3 {
            return (ticks, with(&all, 1.0));
        }
    }
    (with(&all, 1.0), with(&tenths, 0.1))
}

/// `0` for values that are only round-off relative to the axis `span`.
pub(crate) fn snap_zero(v: f64, span: f64) -> f64 {
    if v.abs() <= 1e-9 * span { 0.0 } else { v }
}

/// Compact tick label: integers without a decimal point, otherwise up to 3 decimals
/// (or scientific notation, up to 4 significant digits, for very small/large
/// magnitudes).
pub(crate) fn tick(v: f64) -> String {
    let a = v.abs();
    if v == 0.0 {
        "0".into()
    } else if !(1e-3..1e6).contains(&a) {
        let s = format!("{v:.3e}");
        let (mantissa, exponent) = s.split_once('e').unwrap_or((&s, "0"));
        let mantissa = mantissa.trim_end_matches('0').trim_end_matches('.');
        format!("{mantissa}e{exponent}")
    } else if v.fract() == 0.0 {
        format!("{v:.0}")
    } else {
        let s = format!("{v:.3}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::{log_ticks, snap_zero, tick};

    fn close(got: &[f64], want: &[f64]) -> bool {
        got.len() == want.len()
            && got
                .iter()
                .zip(want)
                .all(|(g, w)| (g - w).abs() <= 1e-12 * w)
    }

    #[test]
    fn log_ticks_by_span() {
        // Several decades: powers of ten, minor grid at every m × 10^k.
        let (major, minor) = log_ticks(0.05, 2000.0);
        assert!(close(&major, &[0.1, 1.0, 10.0, 100.0, 1000.0]));
        assert_eq!(minor.len(), 5 + 9 * 4 + 2); // 0.05–0.09, four decades, 1000–2000
        // About one decade: 1-2-5.
        let (major, _) = log_ticks(1.5, 30.0);
        assert!(close(&major, &[2.0, 5.0, 10.0, 20.0]));
        // Under a decade: every integer mantissa.
        let (major, minor) = log_ticks(1.4, 4.2);
        assert!(close(&major, &[2.0, 3.0, 4.0]));
        assert!(minor.len() > major.len());
        assert!(log_ticks(0.0, 1.0).0.is_empty());
    }

    #[test]
    fn tick_labels() {
        assert_eq!(tick(100.0), "100");
        assert_eq!(tick(0.01), "0.01");
        assert_eq!(tick(0.1 + 0.2), "0.3");
        assert_eq!(tick(-2.5), "-2.5");
        assert_eq!(tick(1e-5), "1e-5");
        assert_eq!(tick(1.2e14), "1.2e14");
        assert_eq!(tick(2.5e8), "2.5e8");
        assert_eq!(tick(-4e8), "-4e8");
        assert_eq!(tick(snap_zero(-0.4 + 2.0 * 0.2, 1.8)), "0");
        assert_eq!(tick(snap_zero(1e-5, 1e-4)), "1e-5");
    }
}
