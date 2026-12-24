//! Figure helpers built on [`plotters`], aimed at reproducing book-style figures quickly.
//!
//! A [`Figure`] is a grid of panels; each panel is a [`LinePlot`], an [`ImagePlot`], a
//! [`BoxPlot`] or a 3-D [`Plot3d`].
//! Output format follows the file extension: `.svg` writes vector output, anything
//! else (normally `.png`) writes a bitmap.
//!
//! ```no_run
//! use skeg_lab_plot::{Figure, LinePlot, Series};
//! let x: Vec<f64> = (0..100).map(|i| i as f64 / 10.0).collect();
//! let y: Vec<f64> = x.iter().map(|t| t.sin()).collect();
//! Figure::new(1, 1)
//!     .panel(LinePlot::new().title("sin").series(Series::line(&x, &y).label("sin x")))
//!     .save("sin.png")
//!     .unwrap();
//! ```
//!
//! An [`Animation`] strings figures together into a looping GIF.
//!
//! For anything these helpers do not cover, drop down to `plotters` (re-exported).

mod animation;
mod box_plot;
pub mod colormap;
mod figure;
mod image_plot;
mod line_plot;
mod plot3d;

pub use animation::Animation;
pub use box_plot::{BoxPlot, BoxStats};
pub use colormap::Colormap;
pub use figure::{Figure, Panel};
pub use image_plot::ImagePlot;
pub use line_plot::{LinePlot, Series, SeriesStyle};
pub use plot3d::{Plot3d, Series3d, Style3d};
pub use plotters;

use plotters::style::RGBColor;

/// Errors from drawing or writing a figure.
#[derive(Debug, thiserror::Error)]
pub enum PlotError {
    /// A plotters drawing backend failed (message from the backend).
    #[error("drawing failed: {0}")]
    Draw(String),
    /// Creating the output directory or writing the file failed.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// `Result` with [`PlotError`] as the default error type.
pub type Result<T, E = PlotError> = std::result::Result<T, E>;

pub(crate) fn draw_err<E: std::fmt::Display>(e: E) -> PlotError {
    PlotError::Draw(e.to_string())
}

/// Default categorical palette (colorblind-friendly, Okabe–Ito based).
pub const PALETTE: [RGBColor; 6] = [
    RGBColor(0, 114, 178),
    RGBColor(213, 94, 0),
    RGBColor(0, 158, 115),
    RGBColor(204, 121, 167),
    RGBColor(230, 159, 0),
    RGBColor(86, 180, 233),
];
