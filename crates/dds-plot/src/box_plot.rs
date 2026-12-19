use plotters::coord::Shift;
use plotters::prelude::*;

use crate::line_plot::{snap_zero, tick};
use crate::{PALETTE, Result, draw_err};

/// Five-number summary of one box, with matplotlib's `boxplot` conventions.
#[derive(Clone, Debug, PartialEq)]
pub struct BoxStats {
    /// First quartile (25th percentile, linear interpolation as `np.percentile`).
    pub q1: f64,
    /// Median.
    pub median: f64,
    /// Third quartile.
    pub q3: f64,
    /// Lowest sample at or above `q1 − 1.5 IQR`.
    pub whisker_lo: f64,
    /// Highest sample at or below `q3 + 1.5 IQR`.
    pub whisker_hi: f64,
    /// Samples beyond the whiskers.
    pub fliers: Vec<f64>,
}

impl BoxStats {
    /// Summary of the finite values in `samples`, or `None` if there are none.
    pub fn new(samples: &[f64]) -> Option<Self> {
        let mut v: Vec<f64> = samples.iter().copied().filter(|x| x.is_finite()).collect();
        if v.is_empty() {
            return None;
        }
        v.sort_by(f64::total_cmp);
        let pct = |p: f64| {
            let pos = p * (v.len() - 1) as f64;
            let (lo, frac) = (pos.floor() as usize, pos.fract());
            let hi = (lo + 1).min(v.len() - 1);
            v[lo] + frac * (v[hi] - v[lo])
        };
        let (q1, median, q3) = (pct(0.25), pct(0.5), pct(0.75));
        let iqr = q3 - q1;
        let (lo_fence, hi_fence) = (q1 - 1.5 * iqr, q3 + 1.5 * iqr);
        let inside = v
            .iter()
            .copied()
            .filter(|&x| x >= lo_fence && x <= hi_fence);
        let whisker_lo = inside.clone().fold(f64::INFINITY, f64::min).min(q1);
        let whisker_hi = inside.fold(f64::NEG_INFINITY, f64::max).max(q3);
        let fliers = v
            .iter()
            .copied()
            .filter(|&x| x < whisker_lo || x > whisker_hi)
            .collect();
        Some(Self {
            q1,
            median,
            q3,
            whisker_lo,
            whisker_hi,
            fliers,
        })
    }
}

/// Box-and-whisker plots of several samples side by side (like `plt.boxplot`), at
/// x positions `1, 2, …, n`.
#[derive(Clone, Debug, Default)]
#[must_use = "a plot does nothing until it is added to a `Figure`"]
pub struct BoxPlot {
    /// Panel title.
    pub title: Option<String>,
    /// X-axis label.
    pub x_label: Option<String>,
    /// Y-axis label.
    pub y_label: Option<String>,
    /// One summary per box (`None` for an empty sample, drawn as a gap).
    pub boxes: Vec<Option<BoxStats>>,
    /// Fixed y range; `None` fits the whiskers and outliers.
    pub y_range: Option<(f64, f64)>,
    /// Leave outliers out (they are drawn by default).
    pub hide_fliers: bool,
}

impl BoxPlot {
    /// One box per sample, at x = 1, 2, ….
    pub fn new<S: AsRef<[f64]>>(samples: impl IntoIterator<Item = S>) -> Self {
        Self {
            boxes: samples
                .into_iter()
                .map(|s| BoxStats::new(s.as_ref()))
                .collect(),
            ..Self::default()
        }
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

    /// Fix the y range (outliers outside it are clipped).
    pub fn y_range(mut self, lo: f64, hi: f64) -> Self {
        self.y_range = Some((lo, hi));
        self
    }

    /// Leave outliers out (`showfliers=False`).
    pub fn hide_fliers(mut self) -> Self {
        self.hide_fliers = true;
        self
    }

    fn y_bounds(&self) -> (f64, f64) {
        let mut b = (f64::INFINITY, f64::NEG_INFINITY);
        for s in self.boxes.iter().flatten() {
            b = (b.0.min(s.whisker_lo), b.1.max(s.whisker_hi));
            if !self.hide_fliers {
                for &f in &s.fliers {
                    b = (b.0.min(f), b.1.max(f));
                }
            }
        }
        if !b.0.is_finite() {
            return (0.0, 1.0);
        }
        let pad = 0.05 * (b.1 - b.0).max(1e-12 * b.1.abs().max(1.0));
        (b.0 - pad, b.1 + pad)
    }

    pub(crate) fn draw<DB: DrawingBackend>(&self, area: &DrawingArea<DB, Shift>) -> Result<()> {
        let n = self.boxes.len().max(1);
        let (y0, y1) = self.y_range.unwrap_or_else(|| self.y_bounds());
        let mut builder = ChartBuilder::on(area);
        builder
            .margin(12)
            .x_label_area_size(40)
            .y_label_area_size(60);
        if let Some(t) = &self.title {
            builder.caption(t, ("sans-serif", 22));
        }
        let mut chart = builder
            .build_cartesian_2d(0.5..n as f64 + 0.5, y0..y1)
            .map_err(draw_err)?;
        let y_span = (y1 - y0).abs();
        let y_fmt = |v: &f64| tick(snap_zero(*v, y_span));
        // Integer ticks only: the boxes sit at 1, 2, ….
        let x_fmt = |v: &f64| {
            if (v - v.round()).abs() < 1e-9 && *v >= 1.0 {
                format!("{}", v.round() as i64)
            } else {
                String::new()
            }
        };
        let mut mesh = chart.configure_mesh();
        mesh.light_line_style(RGBColor(235, 235, 235))
            .disable_x_mesh()
            .x_labels(n.min(30) + 1)
            .x_label_formatter(&x_fmt)
            .y_label_formatter(&y_fmt);
        if let Some(l) = &self.x_label {
            mesh.x_desc(l);
        }
        if let Some(l) = &self.y_label {
            mesh.y_desc(l);
        }
        mesh.draw().map_err(draw_err)?;

        let clip = |v: f64| v.clamp(y0.min(y1), y0.max(y1));
        let (edge, median) = (BLACK.stroke_width(1), PALETTE[1].stroke_width(2));
        let half = 0.25;
        for (k, s) in self.boxes.iter().enumerate() {
            let Some(s) = s else { continue };
            let x = (k + 1) as f64;
            let seg = |a: (f64, f64), b: (f64, f64), st: ShapeStyle| {
                PathElement::new(vec![(a.0, clip(a.1)), (b.0, clip(b.1))], st)
            };
            chart
                .draw_series([
                    Rectangle::new([(x - half, clip(s.q1)), (x + half, clip(s.q3))], edge)
                        .into_dyn(),
                    seg((x - half, s.median), (x + half, s.median), median).into_dyn(),
                    seg((x, s.q1), (x, s.whisker_lo), edge).into_dyn(),
                    seg((x, s.q3), (x, s.whisker_hi), edge).into_dyn(),
                    seg(
                        (x - half / 2.0, s.whisker_lo),
                        (x + half / 2.0, s.whisker_lo),
                        edge,
                    )
                    .into_dyn(),
                    seg(
                        (x - half / 2.0, s.whisker_hi),
                        (x + half / 2.0, s.whisker_hi),
                        edge,
                    )
                    .into_dyn(),
                ])
                .map_err(draw_err)?;
            if !self.hide_fliers {
                chart
                    .draw_series(
                        s.fliers
                            .iter()
                            .filter(|&&f| f >= y0.min(y1) && f <= y0.max(y1))
                            .map(|&f| Circle::new((x, f), 3, BLACK.stroke_width(1))),
                    )
                    .map_err(draw_err)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::BoxStats;

    #[test]
    fn stats_match_matplotlib() {
        // np.percentile([1..10, 30], [25, 50, 75]) = 3.5, 6, 8.5; IQR 5, fence 16.
        let mut v: Vec<f64> = (1..=10).map(f64::from).collect();
        v.push(30.0);
        let s = BoxStats::new(&v).unwrap();
        assert!((s.q1 - 3.5).abs() < 1e-12);
        assert!((s.median - 6.0).abs() < 1e-12);
        assert!((s.q3 - 8.5).abs() < 1e-12);
        assert!((s.whisker_lo - 1.0).abs() < 1e-12);
        assert!((s.whisker_hi - 10.0).abs() < 1e-12);
        assert_eq!(s.fliers.len(), 1);
        assert!(BoxStats::new(&[f64::NAN]).is_none());
    }
}
