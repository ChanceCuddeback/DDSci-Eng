//! Colormaps for rendering matrices as images.

use std::sync::Arc;

use plotters::style::RGBColor;
use skeg_lab_core::MatRef;

/// Mapping from a normalized value in `[0, 1]` to a color.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum Colormap {
    /// Black to white, for photographs and magnitudes.
    #[default]
    Gray,
    /// Perceptually uniform dark purple to yellow, for general scalar fields.
    Viridis,
    /// Blue, white, red: for signed fields (modes, vorticity); center your data at 0.5.
    RdBu,
    /// A fixed list of colors, each taking an equal share of `[0, 1]` with no blending
    /// (matplotlib's `ListedColormap`). Build with [`Colormap::listed`].
    Listed(Arc<[(u8, u8, u8)]>),
}

const VIRIDIS: [(u8, u8, u8); 9] = [
    (68, 1, 84),
    (71, 44, 122),
    (59, 81, 139),
    (44, 113, 142),
    (33, 144, 141),
    (39, 173, 129),
    (92, 200, 99),
    (170, 220, 50),
    (253, 231, 37),
];

const RDBU: [(u8, u8, u8); 7] = [
    (33, 102, 172),
    (103, 169, 207),
    (209, 229, 240),
    (247, 247, 247),
    (253, 219, 199),
    (239, 138, 98),
    (178, 24, 43),
];

impl Colormap {
    /// A [`Colormap::Listed`] from an `N × 3` matrix of RGB values in `[0, 1]`, such as
    /// the book's `CC2.mat`. Values outside `[0, 1]` are clamped.
    ///
    /// # Panics
    ///
    /// If `rgb` is empty or does not have three columns.
    pub fn listed(rgb: MatRef<'_>) -> Self {
        assert!(
            rgb.nrows() > 0 && rgb.ncols() == 3,
            "need an N × 3 RGB table"
        );
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "clamped to [0, 255] before the cast"
        )]
        let byte = |v: f64| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
        Self::Listed(
            (0..rgb.nrows())
                .map(|i| (byte(rgb[(i, 0)]), byte(rgb[(i, 1)]), byte(rgb[(i, 2)])))
                .collect(),
        )
    }

    /// Color for `t` in `[0, 1]` (clamped).
    pub fn color(&self, t: f64) -> RGBColor {
        let t = if t.is_finite() {
            t.clamp(0.0, 1.0)
        } else {
            0.0
        };
        match self {
            Self::Gray => {
                let v = (t * 255.0).round() as u8;
                RGBColor(v, v, v)
            }
            Self::Viridis => interpolate(&VIRIDIS, t),
            Self::RdBu => interpolate(&RDBU, t),
            Self::Listed(colors) => {
                // matplotlib: bin ⌊t N⌋, with t = 1 in the last bin.
                let n = colors.len();
                let (r, g, b) = colors[((t * n as f64) as usize).min(n - 1)];
                RGBColor(r, g, b)
            }
        }
    }
}

fn interpolate(stops: &[(u8, u8, u8)], t: f64) -> RGBColor {
    let x = t * (stops.len() - 1) as f64;
    let i = (x.floor() as usize).min(stops.len() - 2);
    let f = x - i as f64;
    let lerp = |a: u8, b: u8| (f64::from(a) + f * (f64::from(b) - f64::from(a))).round() as u8;
    let (a, b) = (stops[i], stops[i + 1]);
    RGBColor(lerp(a.0, b.0), lerp(a.1, b.1), lerp(a.2, b.2))
}

/// Blend `c` toward white by `amount` in `[0, 1]` (0 = unchanged, 1 = white),
/// for de-emphasized background lines.
pub fn lighten(c: RGBColor, amount: f64) -> RGBColor {
    let t = amount.clamp(0.0, 1.0);
    let f = |v: u8| (f64::from(v) + t * (255.0 - f64::from(v))).round() as u8;
    RGBColor(f(c.0), f(c.1), f(c.2))
}

#[cfg(test)]
mod tests {
    use super::*;
    use skeg_lab_core::Mat;

    #[test]
    fn listed_colormap_bins_without_blending() {
        let rgb = Mat::from_fn(4, 3, |i, _| i as f64 / 3.0);
        let cm = Colormap::listed(rgb.as_ref());
        let gray = |t: f64| cm.color(t).0;
        assert_eq!(
            [gray(0.0), gray(0.24), gray(0.26), gray(0.99), gray(1.0)],
            [0, 0, 85, 255, 255]
        );
    }
}
