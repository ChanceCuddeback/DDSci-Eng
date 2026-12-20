use std::path::Path;

use plotters::coord::Shift;
use plotters::prelude::*;

use crate::{BoxPlot, ImagePlot, LinePlot, Plot3d, Result, draw_err};

/// One cell of a [`Figure`].
#[derive(Clone, Debug)]
pub enum Panel {
    /// A line/scatter plot.
    Line(LinePlot),
    /// A matrix rendered as an image.
    Image(ImagePlot),
    /// Box-and-whisker plots.
    Box(BoxPlot),
    /// A 3-D line/scatter plot.
    Plot3d(Plot3d),
    /// A blank cell, to skip a grid position.
    Empty,
}

impl From<LinePlot> for Panel {
    fn from(p: LinePlot) -> Self {
        Self::Line(p)
    }
}

impl From<BoxPlot> for Panel {
    fn from(p: BoxPlot) -> Self {
        Self::Box(p)
    }
}

impl From<Plot3d> for Panel {
    fn from(p: Plot3d) -> Self {
        Self::Plot3d(p)
    }
}

impl From<ImagePlot> for Panel {
    fn from(p: ImagePlot) -> Self {
        Self::Image(p)
    }
}

/// A grid of panels, filled row by row.
#[derive(Clone, Debug)]
#[must_use = "a figure does nothing until `save` is called"]
pub struct Figure {
    rows: usize,
    cols: usize,
    panels: Vec<Panel>,
    title: Option<String>,
    /// Size of each panel in pixels.
    panel_size: (u32, u32),
}

impl Figure {
    /// Empty `rows × cols` grid of 640 × 480 panels.
    ///
    /// # Panics
    ///
    /// If `rows` or `cols` is zero.
    pub fn new(rows: usize, cols: usize) -> Self {
        assert!(rows > 0 && cols > 0, "figure grid must be at least 1 x 1");
        Self {
            rows,
            cols,
            panels: Vec::new(),
            title: None,
            panel_size: (640, 480),
        }
    }

    /// Overall title above all panels.
    pub fn title(mut self, t: impl Into<String>) -> Self {
        self.title = Some(t.into());
        self
    }

    /// Pixel size of each panel (default 640 × 480).
    pub fn panel_size(mut self, w: u32, h: u32) -> Self {
        self.panel_size = (w, h);
        self
    }

    /// Append the next panel (row-major order).
    ///
    /// # Panics
    ///
    /// If the grid already holds `rows × cols` panels.
    pub fn panel(mut self, p: impl Into<Panel>) -> Self {
        assert!(
            self.panels.len() < self.rows * self.cols,
            "figure grid is full"
        );
        self.panels.push(p.into());
        self
    }

    pub(crate) fn total_size(&self) -> (u32, u32) {
        let title_h = if self.title.is_some() { 50 } else { 0 };
        (
            self.panel_size.0 * self.cols as u32,
            self.panel_size.1 * self.rows as u32 + title_h,
        )
    }

    /// Render to `path`: `.svg` gives vector output, anything else a bitmap (PNG etc.).
    /// Parent directories are created as needed.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir)?;
        }
        let size = self.total_size();
        let is_svg = path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("svg"));
        if is_svg {
            self.render(&SVGBackend::new(path, size).into_drawing_area())
        } else {
            self.render(&BitMapBackend::new(path, size).into_drawing_area())
        }
    }

    pub(crate) fn render<DB: DrawingBackend>(&self, root: &DrawingArea<DB, Shift>) -> Result<()> {
        root.fill(&WHITE).map_err(draw_err)?;
        let body = match &self.title {
            Some(t) => root.titled(t, ("sans-serif", 30)).map_err(draw_err)?,
            None => root.clone(),
        };
        for (area, panel) in body
            .split_evenly((self.rows, self.cols))
            .iter()
            .zip(&self.panels)
        {
            match panel {
                Panel::Line(p) => p.draw(area)?,
                Panel::Image(p) => p.draw(area)?,
                Panel::Box(p) => p.draw(area)?,
                Panel::Plot3d(p) => p.draw(area)?,
                Panel::Empty => {}
            }
        }
        root.present().map_err(draw_err)?;
        Ok(())
    }
}
