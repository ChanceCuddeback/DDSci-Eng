use plotters::coord::Shift;
use plotters::element::BitMapElement;
use plotters::prelude::*;
use skeg_lab_core::Mat;
use skeg_lab_core::linalg::{max_abs, min_max};

use crate::{Colormap, Result, draw_err};

/// A matrix rendered as an image (like MATLAB's `imagesc` with `axis off`).
///
/// Entry `(i, j)` maps to pixel row `i`, column `j`. The aspect ratio is preserved.
#[derive(Clone, Debug)]
#[must_use = "a plot does nothing until it is added to a `Figure`"]
pub struct ImagePlot {
    /// The matrix to render.
    pub data: Mat,
    /// Panel title.
    pub title: Option<String>,
    /// Mapping from normalized value to color.
    pub colormap: Colormap,
    /// Value range mapped to the ends of the colormap; `None` uses the data min/max.
    pub range: Option<(f64, f64)>,
    /// Fill the whole panel instead of preserving the aspect ratio.
    pub stretch: bool,
}

impl ImagePlot {
    /// Grayscale image of `data`, scaled to its own min/max.
    pub fn new(data: Mat) -> Self {
        Self {
            data,
            title: None,
            colormap: Colormap::Gray,
            range: None,
            stretch: false,
        }
    }

    /// Panel title.
    pub fn title(mut self, t: impl Into<String>) -> Self {
        self.title = Some(t.into());
        self
    }

    /// Colormap (default [`Colormap::Gray`]).
    pub fn colormap(mut self, c: Colormap) -> Self {
        self.colormap = c;
        self
    }

    /// Fix the color range, e.g. `(0.0, 1.0)` for images so truncated
    /// reconstructions are not contrast-stretched.
    pub fn range(mut self, lo: f64, hi: f64) -> Self {
        self.range = Some((lo, hi));
        self
    }

    /// Fill the panel, ignoring the aspect ratio: for fields such as spectrograms or
    /// space-time plots whose two axes have different units.
    pub fn stretch(mut self) -> Self {
        self.stretch = true;
        self
    }

    /// Symmetric range `(-m, m)` with `m = max|x|`: use with [`Colormap::RdBu`].
    pub fn symmetric(mut self) -> Self {
        let m = max_abs(self.data.as_ref());
        self.range = Some((-m, m));
        self
    }

    pub(crate) fn draw<DB: DrawingBackend>(&self, area: &DrawingArea<DB, Shift>) -> Result<()> {
        let area = match &self.title {
            Some(t) => area.titled(t, ("sans-serif", 22)).map_err(draw_err)?,
            None => area.clone(),
        };
        let (aw, ah) = area.dim_in_pixel();
        let (rows, cols) = (self.data.nrows(), self.data.ncols());
        if rows == 0 || cols == 0 || aw < 4 || ah < 4 {
            return Ok(());
        }
        // Fit inside the area with a small margin, preserving aspect ratio unless stretched.
        let (mut sx, mut sy) = (
            f64::from(aw - 8) / cols as f64,
            f64::from(ah - 8) / rows as f64,
        );
        if !self.stretch {
            sx = sx.min(sy);
            sy = sx;
        }
        let w = ((cols as f64 * sx).floor() as u32).max(1);
        let h = ((rows as f64 * sy).floor() as u32).max(1);

        let (lo, hi) = self
            .range
            .or_else(|| min_max(self.data.as_ref()))
            .unwrap_or((0.0, 1.0));
        let span = if hi > lo { hi - lo } else { 1.0 };

        // Nearest-neighbour resample into an RGB buffer.
        let mut buf = Vec::with_capacity((w * h * 3) as usize);
        for py in 0..h {
            let i = ((f64::from(py) + 0.5) / sy) as usize;
            for px in 0..w {
                let j = ((f64::from(px) + 0.5) / sx) as usize;
                let v = self.data[(i.min(rows - 1), j.min(cols - 1))];
                let c = self.colormap.color((v - lo) / span);
                buf.extend_from_slice(&[c.0, c.1, c.2]);
            }
        }
        #[expect(
            clippy::cast_possible_wrap,
            reason = "pixel offsets are far below i32::MAX"
        )]
        let pos = (((aw - w) / 2) as i32, ((ah - h) / 2) as i32);
        let elem = BitMapElement::with_owned_buffer(pos, (w, h), buf)
            .ok_or_else(|| draw_err("bitmap buffer size mismatch"))?;
        area.draw(&elem).map_err(draw_err)?;
        Ok(())
    }
}
