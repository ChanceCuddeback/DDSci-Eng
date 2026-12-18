use dds_core::Mat;
use plotters::coord::Shift;
use plotters::element::BitMapElement;
use plotters::prelude::*;

use crate::{Colormap, Result, draw_err};

/// A matrix rendered as an image (like MATLAB's `imagesc` with `axis off`).
///
/// Entry `(i, j)` maps to pixel row `i`, column `j`. The aspect ratio is preserved.
#[derive(Clone, Debug)]
pub struct ImagePlot {
    pub data: Mat,
    pub title: Option<String>,
    pub colormap: Colormap,
    /// Value range mapped to the ends of the colormap; `None` uses the data min/max.
    pub range: Option<(f64, f64)>,
}

impl ImagePlot {
    pub fn new(data: Mat) -> Self {
        Self {
            data,
            title: None,
            colormap: Colormap::Gray,
            range: None,
        }
    }

    pub fn title(mut self, t: impl Into<String>) -> Self {
        self.title = Some(t.into());
        self
    }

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

    /// Symmetric range `(-m, m)` with `m = max|x|`: use with [`Colormap::RdBu`].
    pub fn symmetric(mut self) -> Self {
        let (lo, hi) = bounds(&self.data);
        let m = lo.abs().max(hi.abs());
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
        // Fit inside the area with a small margin, preserving aspect ratio.
        let scale = ((aw - 8) as f64 / cols as f64).min((ah - 8) as f64 / rows as f64);
        let w = ((cols as f64 * scale).floor() as u32).max(1);
        let h = ((rows as f64 * scale).floor() as u32).max(1);

        let (lo, hi) = self.range.unwrap_or_else(|| bounds(&self.data));
        let span = if hi > lo { hi - lo } else { 1.0 };

        // Nearest-neighbour resample into an RGB buffer.
        let mut buf = Vec::with_capacity((w * h * 3) as usize);
        for py in 0..h {
            let i = ((py as f64 + 0.5) / scale) as usize;
            for px in 0..w {
                let j = ((px as f64 + 0.5) / scale) as usize;
                let v = self.data[(i.min(rows - 1), j.min(cols - 1))];
                let c = self.colormap.color((v - lo) / span);
                buf.extend_from_slice(&[c.0, c.1, c.2]);
            }
        }
        let pos = (((aw - w) / 2) as i32, ((ah - h) / 2) as i32);
        let elem = BitMapElement::with_owned_buffer(pos, (w, h), buf)
            .ok_or_else(|| draw_err("bitmap buffer size mismatch"))?;
        area.draw(&elem).map_err(draw_err)?;
        Ok(())
    }
}

/// Min and max over the finite entries of `m`.
fn bounds(m: &Mat) -> (f64, f64) {
    let mut b = (f64::INFINITY, f64::NEG_INFINITY);
    for j in 0..m.ncols() {
        for i in 0..m.nrows() {
            let x = m[(i, j)];
            if x.is_finite() {
                b = (b.0.min(x), b.1.max(x));
            }
        }
    }
    if b.0.is_finite() { b } else { (0.0, 1.0) }
}
