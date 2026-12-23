//! Shared helpers for the Chapter 6 examples: output paths and the book's datasets.
//!
//! One binary per section: `dog_cat_linear` (6.1), `activations` and
//! `dog_cat_patternnet` (6.2), `backprop` (6.3), `sgd_surface` (6.4), `letters_cnn`
//! (6.5) and `lorenz_nn` (6.6). Section 6.7 (the "neural network zoo", Fig. 6.18)
//! surveys architectures without code and has no example.

use anyhow::Context;
use skeg_lab::Mat;
use skeg_lab::core::matlab::load_mat;

/// `output/ch06/<name>`.
pub fn figure_path(name: &str) -> std::path::PathBuf {
    skeg_lab_examples::output_path("ch06", name)
}

/// The wavelet-transformed dog and cat images of Sections 5.x and 6.1
/// (`dogData_w.mat`, `catData_w.mat`): two `1024 × 80` matrices whose columns are
/// `32 × 32` images in column-major order.
pub fn load_dog_cat() -> anyhow::Result<(Mat, Mat)> {
    let load = |file: &str, var: &str| -> anyhow::Result<Mat> {
        let path = skeg_lab_examples::data_path(file);
        load_mat(&path)
            .with_context(|| format!("loading {} (book data submodule)", path.display()))?
            .matrix(var)
            .with_context(|| format!("reading `{var}`"))
    };
    Ok((
        load("dogData_w.mat", "dog_wave")?,
        load("catData_w.mat", "cat_wave")?,
    ))
}

/// The letters `A`, `B`, `C` of Section 6.5 (`lettersTrainSet.mat` or
/// `lettersTestSet.mat`): a `784 × 1500` matrix of `28 × 28` images (column-major,
/// values in `[0, 1]`) and labels 0, 1, 2.
///
/// The labels are stored as a MATLAB cell array of characters, which `load_mat`
/// cannot read; both files list 500 `A`s, then 500 `B`s, then 500 `C`s
/// (checked against `scipy.io.loadmat`), so the label is the index divided by 500.
pub fn load_letters(test: bool) -> anyhow::Result<(Mat, Vec<usize>)> {
    let (file, var) = if test {
        ("lettersTestSet.mat", "XTest")
    } else {
        ("lettersTrainSet.mat", "XTrain")
    };
    let path = skeg_lab_examples::data_path(file);
    let a = load_mat(&path)
        .with_context(|| format!("loading {} (book data submodule)", path.display()))?
        .array(var)
        .with_context(|| format!("reading `{var}`"))?;
    anyhow::ensure!(
        a.shape == [28, 28, 1, 1500],
        "unexpected shape {:?}",
        a.shape
    );
    let x = Mat::from_fn(784, 1500, |r, n| a.data[r + 784 * n]);
    let labels = (0..1500).map(|n| n / 500).collect();
    Ok((x, labels))
}

/// Row `i` of a matrix as a vector.
pub fn row(x: &Mat, i: usize) -> Vec<f64> {
    (0..x.ncols()).map(|k| x[(i, k)]).collect()
}

/// A `rows × cols` image from a column-major vector.
pub fn image(v: &[f64], rows: usize, cols: usize) -> Mat {
    Mat::from_fn(rows, cols, |i, j| v[i + j * rows])
}
