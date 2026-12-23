//! Discrete cosine transform (Section 3.3), with `scipy.fftpack`'s unnormalized
//! conventions (`norm=None`), as used by the book's compressed-sensing notebooks:
//!
//! * [`dct`] (DCT-II): `y_k = 2 Σ_n x_n cos(π k (2n + 1) / 2N)`;
//! * [`idct`] (DCT-III): `x_n = s_0 + 2 Σ_{k≥1} s_k cos(π k (2n + 1) / 2N)`.
//!
//! Unnormalized, `idct(dct(x)) = 2N x`.
//!
//! The transforms are evaluated directly from a table of `cos(π m / 2N)`, which is
//! `O(N²)` but exact in the index arithmetic; the book's sizes (`N ≤ 4096`) take
//! milliseconds.

use skeg_lab_core::Mat;

/// `cos(π m / 2N)` for `m = 0..4N`, with `cos(π k(2n+1)/2N)` at index `k(2n+1) mod 4N`.
struct CosTable {
    n: usize,
    table: Vec<f64>,
}

impl CosTable {
    fn new(n: usize) -> Self {
        let table = (0..4 * n)
            .map(|m| (std::f64::consts::PI * m as f64 / (2 * n) as f64).cos())
            .collect();
        Self { n, table }
    }

    /// `cos(π k (2i + 1) / 2N)`.
    fn get(&self, k: usize, i: usize) -> f64 {
        self.table[(k * (2 * i + 1)) % (4 * self.n)]
    }
}

/// DCT-II, `scipy.fftpack.dct(x)`.
pub fn dct(x: &[f64]) -> Vec<f64> {
    let t = CosTable::new(x.len());
    (0..x.len())
        .map(|k| {
            2.0 * x
                .iter()
                .enumerate()
                .map(|(i, v)| v * t.get(k, i))
                .sum::<f64>()
        })
        .collect()
}

/// DCT-III, `scipy.fftpack.idct(s)`: the unnormalized inverse of [`dct`] up to `2N`.
pub fn idct(s: &[f64]) -> Vec<f64> {
    let t = CosTable::new(s.len());
    (0..s.len())
        .map(|i| {
            s.iter()
                .enumerate()
                .skip(1)
                .map(|(k, v)| 2.0 * v * t.get(k, i))
                .sum::<f64>()
                + s.first().copied().unwrap_or(0.0)
        })
        .collect()
}

/// Selected rows of the DCT basis `Ψ = dct(I)` (`n × n`, applied along rows as SciPy
/// does): `Ψ_{ik} = 2 cos(π k (2i + 1) / 2n)`. With `Ψ_{rows,:}` a random subset, this is
/// the compressed-sensing matrix `Θ = CΨ` for point measurements (Eq. 3.11).
pub fn dct_matrix_rows(n: usize, rows: &[usize]) -> Mat {
    let t = CosTable::new(n);
    Mat::from_fn(rows.len(), n, |r, k| 2.0 * t.get(k, rows[r]))
}

/// The full DCT basis `Ψ = dct(I)`, `n × n`; see [`dct_matrix_rows`]. Its columns are
/// orthogonal (`‖ψ_0‖² = 4n`, `‖ψ_k‖² = 2n` otherwise).
pub fn dct_matrix(n: usize) -> Mat {
    dct_matrix_rows(n, &(0..n).collect::<Vec<_>>())
}

/// `idct(I)`, `n × n`: row `i` is `idct(e_i)`, so `C_{0k} = 1` and
/// `C_{ik} = 2 cos(π i (2k + 1) / 2n)` for `i ≥ 1`. The notebook's "bad" measurement
/// matrix is a block of its rows: it is coherent with `Ψ`.
pub fn idct_matrix(n: usize) -> Mat {
    let t = CosTable::new(n);
    Mat::from_fn(n, n, |i, k| if i == 0 { 1.0 } else { 2.0 * t.get(i, k) })
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn matches_the_definition_and_inverts_up_to_2n() {
        let x = [1.0, -2.0, 0.5, 3.0, 0.25];
        let n = x.len();
        let y = dct(&x);
        for (k, yk) in y.iter().enumerate() {
            let want: f64 = x
                .iter()
                .enumerate()
                .map(|(i, v)| {
                    2.0 * v
                        * (std::f64::consts::PI * (k * (2 * i + 1)) as f64 / (2 * n) as f64).cos()
                })
                .sum();
            assert_relative_eq!(*yk, want, epsilon = 1e-13);
        }
        for (a, b) in idct(&y).iter().zip(&x) {
            assert_relative_eq!(*a, 2.0 * n as f64 * b, epsilon = 1e-12);
        }
    }

    #[test]
    fn matrices_apply_the_transforms_row_wise() {
        let n = 6;
        let psi = dct_matrix(n);
        let c = idct_matrix(n);
        for i in 0..n {
            let mut e = vec![0.0; n];
            e[i] = 1.0;
            let (d, id) = (dct(&e), idct(&e));
            for k in 0..n {
                assert_relative_eq!(psi[(i, k)], d[k], epsilon = 1e-14);
                assert_relative_eq!(c[(i, k)], id[k], epsilon = 1e-14);
            }
        }
    }
}
