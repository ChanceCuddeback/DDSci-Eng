//! Animated GIFs built from a sequence of [`Figure`]s.

use std::path::Path;

use plotters::prelude::*;

use crate::{Figure, PlotError, Result, draw_err};

/// A looping animated GIF: one [`Figure`] per frame.
///
/// ```no_run
/// use skeg_lab_plot::{Animation, Figure, LinePlot, Series};
/// let x: Vec<f64> = (0..200).map(|i| i as f64 / 20.0).collect();
/// let mut anim = Animation::new(50);
/// for k in 0..20 {
///     let y: Vec<f64> = x.iter().map(|t| (t - 0.3 * k as f64).sin()).collect();
///     anim = anim.frame(Figure::new(1, 1).panel(LinePlot::new().series(Series::line(&x, &y))));
/// }
/// anim.save("wave.gif").unwrap();
/// ```
#[derive(Clone, Debug)]
#[must_use = "an animation does nothing until `save` is called"]
pub struct Animation {
    frames: Vec<Figure>,
    frame_delay_ms: u32,
}

impl Animation {
    /// Empty animation showing each frame for `frame_delay_ms` milliseconds
    /// (GIF stores delays in hundredths of a second, so this rounds to 10 ms).
    pub fn new(frame_delay_ms: u32) -> Self {
        Self {
            frames: Vec::new(),
            frame_delay_ms,
        }
    }

    /// Append a frame. Every frame must have the same grid and panel size.
    pub fn frame(mut self, figure: Figure) -> Self {
        self.frames.push(figure);
        self
    }

    /// Number of frames.
    pub fn len(&self) -> usize {
        self.frames.len()
    }

    /// Whether there are no frames.
    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    /// Write the animation as a looping GIF, creating parent directories as needed.
    ///
    /// # Errors
    ///
    /// If there are no frames, the frames differ in pixel size, or drawing or
    /// writing fails.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        let first = self
            .frames
            .first()
            .ok_or_else(|| PlotError::Draw("animation has no frames".into()))?;
        let size = first.total_size();
        if let Some(i) = self.frames.iter().position(|f| f.total_size() != size) {
            return Err(PlotError::Draw(format!(
                "frame {i} is {:?} pixels, frame 0 is {size:?}",
                self.frames[i].total_size()
            )));
        }
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir)?;
        }
        let root = BitMapBackend::gif(path, size, self.frame_delay_ms)
            .map_err(draw_err)?
            .into_drawing_area();
        // Each `render` ends with `present`, which appends one GIF frame.
        for frame in &self.frames {
            frame.render(&root)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{LinePlot, Series};

    fn frame(w: u32) -> Figure {
        Figure::new(1, 1)
            .panel_size(w, 60)
            .panel(LinePlot::new().series(Series::line(&[0.0, 1.0], &[0.0, 1.0])))
    }

    #[test]
    fn writes_gif_and_rejects_mismatched_frames() {
        let dir = std::env::temp_dir().join("skeg_lab_plot_animation_test");
        let path = dir.join("a.gif");
        Animation::new(100)
            .frame(frame(80))
            .frame(frame(80))
            .save(&path)
            .unwrap();
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(&bytes[..6], b"GIF89a");
        assert!(Animation::new(100).save(dir.join("empty.gif")).is_err());
        assert!(
            Animation::new(100)
                .frame(frame(80))
                .frame(frame(90))
                .save(dir.join("bad.gif"))
                .is_err()
        );
    }
}
