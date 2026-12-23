//! Read numeric arrays from MATLAB v5 `.mat` files (the format of the book's datasets).
//!
//! Only numeric arrays are supported: MATLAB objects (e.g. `ss` systems), structs
//! and cell arrays are not visible through this API.

use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use crate::{Error, Mat, Result};

/// A parsed `.mat` file.
#[derive(Debug)]
pub struct MatFile {
    inner: matfile::MatFile,
}

/// An N-dimensional real array in column-major (MATLAB) order.
#[derive(Clone, Debug)]
pub struct NdArray {
    /// Size along each dimension, as MATLAB's `size(A)`.
    pub shape: Vec<usize>,
    /// Entries in column-major order; `data.len()` is the product of `shape`.
    pub data: Vec<f64>,
}

impl NdArray {
    /// Interpret as a 2-D matrix, folding trailing dimensions into columns
    /// (`n × m × k` becomes `n × (m·k)`, like MATLAB's `reshape(A, n, [])`).
    pub fn into_mat(self) -> Mat {
        let rows = self.shape.first().copied().unwrap_or(0);
        let cols = self.data.len().checked_div(rows).unwrap_or(0);
        Mat::from_fn(rows, cols, |i, j| self.data[i + j * rows])
    }
}

impl MatFile {
    /// Open and parse a MATLAB v5 `.mat` file.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let reader = BufReader::new(File::open(path)?);
        let inner = matfile::MatFile::parse(reader)
            .map_err(|e| Error::Format(format!("{}: {e}", path.display())))?;
        Ok(Self { inner })
    }

    /// Names of the numeric variables in the file.
    pub fn names(&self) -> Vec<&str> {
        self.inner
            .arrays()
            .iter()
            .map(matfile::Array::name)
            .collect()
    }

    /// A variable as an N-d array of `f64` (any numeric class is converted).
    /// Complex variables are rejected; use [`MatFile::complex`].
    pub fn array(&self, name: &str) -> Result<NdArray> {
        let (real, imag) = self.real_imag(name)?;
        if imag.is_some() {
            return Err(Error::Format(format!(
                "`{name}` is complex; use `complex()`"
            )));
        }
        Ok(NdArray {
            shape: self.find(name)?.size().clone(),
            data: real,
        })
    }

    /// A variable as a 2-D matrix (see [`NdArray::into_mat`] for N-d variables).
    pub fn matrix(&self, name: &str) -> Result<Mat> {
        Ok(self.array(name)?.into_mat())
    }

    /// A scalar variable.
    pub fn scalar(&self, name: &str) -> Result<f64> {
        let a = self.array(name)?;
        match a.data.as_slice() {
            [x] => Ok(*x),
            _ => Err(Error::Format(format!(
                "`{name}` is not a scalar (shape {:?})",
                a.shape
            ))),
        }
    }

    /// Real and imaginary parts as two matrices (imaginary is zero for real data).
    pub fn complex(&self, name: &str) -> Result<(Mat, Mat)> {
        let shape = self.find(name)?.size().clone();
        let (re, im) = self.real_imag(name)?;
        let im = im.unwrap_or_else(|| vec![0.0; re.len()]);
        Ok((
            NdArray {
                shape: shape.clone(),
                data: re,
            }
            .into_mat(),
            NdArray { shape, data: im }.into_mat(),
        ))
    }

    fn find(&self, name: &str) -> Result<&matfile::Array> {
        self.inner.find_by_name(name).ok_or_else(|| {
            Error::Format(format!(
                "no numeric variable `{name}` (found: {:?})",
                self.names()
            ))
        })
    }

    fn real_imag(&self, name: &str) -> Result<(Vec<f64>, Option<Vec<f64>>)> {
        use matfile::NumericData as N;
        type Parts = (Vec<f64>, Option<Vec<f64>>);
        fn cv<T: Copy>(re: &[T], im: Option<&[T]>, to: impl Fn(T) -> f64) -> Parts {
            let f = |v: &[T]| v.iter().map(|&x| to(x)).collect();
            (f(re), im.map(f))
        }
        // i64/u64 have no lossless `From` into f64; those two convert with `as`.
        Ok(match self.find(name)?.data() {
            N::Double { real, imag } => (real.clone(), imag.clone()),
            N::Single { real, imag } => cv(real, imag.as_deref(), f64::from),
            N::Int8 { real, imag } => cv(real, imag.as_deref(), f64::from),
            N::UInt8 { real, imag } => cv(real, imag.as_deref(), f64::from),
            N::Int16 { real, imag } => cv(real, imag.as_deref(), f64::from),
            N::UInt16 { real, imag } => cv(real, imag.as_deref(), f64::from),
            N::Int32 { real, imag } => cv(real, imag.as_deref(), f64::from),
            N::UInt32 { real, imag } => cv(real, imag.as_deref(), f64::from),
            N::Int64 { real, imag } => cv(real, imag.as_deref(), |x| x as f64),
            N::UInt64 { real, imag } => cv(real, imag.as_deref(), |x| x as f64),
        })
    }
}

/// Shorthand for [`MatFile::open`].
pub fn load_mat(path: impl AsRef<Path>) -> Result<MatFile> {
    MatFile::open(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[expect(clippy::float_cmp, reason = "small integers are exact in f64")]
    fn nd_array_folds_trailing_dims() {
        // 2 x 2 x 2 in column-major order.
        let a = NdArray {
            shape: vec![2, 2, 2],
            data: (0..8).map(f64::from).collect(),
        };
        let m = a.into_mat();
        assert_eq!((m.nrows(), m.ncols()), (2, 4));
        assert_eq!(m[(1, 0)], 1.0);
        assert_eq!(m[(0, 2)], 4.0);
    }
}
