//! Principal component analysis (Section 1.5).
//!
//! Convention: each **row** of the data matrix is one observation (as in the
//! book's PCA section), and each column is a feature.

use skeg_lab_core::{Mat, MatRef, Result};

use crate::Svd;

/// A fitted PCA model.
#[derive(Clone, Debug)]
pub struct Pca {
    /// Per-feature mean that was subtracted (length = number of features).
    pub mean: Vec<f64>,
    /// Principal directions as columns (features × components).
    pub components: Mat,
    /// Singular values of the mean-centered data.
    pub singular_values: Vec<f64>,
    n_samples: usize,
}

impl Pca {
    /// Fit PCA to `x` (observations × features).
    pub fn fit(x: MatRef<'_>) -> Result<Self> {
        let (n, m) = (x.nrows(), x.ncols());
        let mean: Vec<f64> = (0..m)
            .map(|j| (0..n).map(|i| x[(i, j)]).sum::<f64>() / n as f64)
            .collect();
        let centered = Mat::from_fn(n, m, |i, j| x[(i, j)] - mean[j]);
        let svd = Svd::new(centered.as_ref())?;
        Ok(Self {
            mean,
            components: svd.v,
            singular_values: svd.s,
            n_samples: n,
        })
    }

    /// Variance explained by each component, `σᵢ² / (n − 1)`.
    pub fn explained_variance(&self) -> Vec<f64> {
        let d = (self.n_samples.max(2) - 1) as f64;
        self.singular_values.iter().map(|s| s * s / d).collect()
    }

    /// Project observations onto the first `r` principal components (scores).
    pub fn transform(&self, x: MatRef<'_>, r: usize) -> Mat {
        let centered = Mat::from_fn(x.nrows(), x.ncols(), |i, j| x[(i, j)] - self.mean[j]);
        let r = r.min(self.components.ncols());
        centered * self.components.as_ref().subcols(0, r)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_component_follows_dominant_direction() {
        // Points spread along (1, 1) with a little noise along (1, -1).
        let x = Mat::from_fn(50, 2, |i, j| {
            let t = i as f64 - 25.0;
            let e = 0.1 * ((i * 13 % 7) as f64 - 3.0);
            if j == 0 { t + e } else { t - e }
        });
        let pca = Pca::fit(x.as_ref()).unwrap();
        let c = pca.components.col(0);
        let cos = (c[0] + c[1]).abs() / 2f64.sqrt();
        assert!(cos > 0.9999, "cos angle to (1,1) = {cos}");
        let var = pca.explained_variance();
        assert!(var[0] > 100.0 * var[1]);
    }
}
