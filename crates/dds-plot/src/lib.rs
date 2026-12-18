//! Figure helpers built on [`plotters`], aimed at reproducing book-style figures quickly.
//!
//! A [`Figure`] is a grid of panels; each panel is a [`LinePlot`] or an [`ImagePlot`].
//! Output format follows the file extension: `.svg` writes vector output, anything
//! else (normally `.png`) writes a bitmap.
//!
//! ```no_run
//! use dds_plot::{Figure, LinePlot, Series};
//! let x: Vec<f64> = (0..100).map(|i| i as f64 / 10.0).collect();
//! let y: Vec<f64> = x.iter().map(|t| t.sin()).collect();
//! Figure::new(1, 1)
//!     .panel(LinePlot::new().title("sin").series(Series::line(&x, &y).label("sin x")))
//!     .save("sin.png")
//!     .unwrap();
//! ```
//!
//! For anything these helpers do not cover, drop down to `plotters` (re-exported).

pub mod colormap;
mod figure;
mod image_plot;
mod line_plot;

pub use colormap::Colormap;
pub use figure::{Figure, Panel};
pub use image_plot::ImagePlot;
pub use line_plot::{LinePlot, Series, SeriesStyle};
pub use plotters;

/// Errors from drawing or writing a figure.
#[derive(Debug, thiserror::Error)]
pub enum PlotError {
    #[error("drawing failed: {0}")]
    Draw(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

pub type Result<T, E = PlotError> = std::result::Result<T, E>;

pub(crate) fn draw_err<E: std::fmt::Display>(e: E) -> PlotError {
    PlotError::Draw(e.to_string())
}

/// Default categorical palette (colorblind-friendly, Okabe–Ito based).
pub const PALETTE: [plotters::style::RGBColor; 6] = [
    plotters::style::RGBColor(0, 114, 178),
    plotters::style::RGBColor(213, 94, 0),
    plotters::style::RGBColor(0, 158, 115),
    plotters::style::RGBColor(204, 121, 167),
    plotters::style::RGBColor(230, 159, 0),
    plotters::style::RGBColor(86, 180, 233),
];
