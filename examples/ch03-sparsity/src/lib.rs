//! Problem setups shared by the Chapter 3 binaries and the Python comparison tests:
//! the book's signals, datasets and train/test splits, so both run identical cases.
//! The algorithms themselves live in `skeg_lab::sparse`, `skeg_lab::spectral` and `skeg_lab::core`.

use std::f64::consts::PI;
use std::path::PathBuf;

use rand::{RngExt, SeedableRng, rngs::StdRng};
use rand_distr::StandardNormal;
use skeg_lab::Mat;
use skeg_lab::core::grid::linspace;
use skeg_lab::core::imgproc::resize;
use skeg_lab::core::matlab::load_mat;
use skeg_lab::plot::Colormap;

pub use skeg_lab_examples::data_path;

/// `output/ch03/<name>`.
pub fn figure_path(name: &str) -> PathBuf {
    skeg_lab_examples::output_path("ch03", name)
}

/// Seeded RNG, so every run draws the same data.
pub fn rng(seed: u64) -> StdRng {
    StdRng::seed_from_u64(seed)
}

/// `n` standard normal samples.
pub fn randn(n: usize, rng: &mut StdRng) -> Vec<f64> {
    (0..n)
        .map(|_| rng.sample::<f64, _>(StandardNormal))
        .collect()
}

/// `rows × cols` matrix of standard normal samples.
pub fn randn_mat(rows: usize, cols: usize, rng: &mut StdRng) -> Mat {
    let v = randn(rows * cols, rng);
    Mat::from_fn(rows, cols, |i, j| v[i + j * rows])
}

/// A uniformly random permutation of `0..n` (Fisher–Yates).
pub fn permutation(n: usize, rng: &mut StdRng) -> Vec<usize> {
    let mut p: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        p.swap(i, rng.random_range(0..=i));
    }
    p
}

/// The book's colormap `CC2.mat` (white through red to black), or a gray ramp if the
/// data is missing.
///
/// # Errors
///
/// If the file exists but cannot be read.
pub fn cc2_colormap() -> anyhow::Result<Colormap> {
    let path = data_path("CC2.mat");
    if !path.exists() {
        return Ok(Colormap::Gray);
    }
    Ok(Colormap::listed(load_mat(path)?.matrix("CC")?.as_ref()))
}

/// The two-tone signal of Section 3.3: `cos(2π·97 t) + cos(2π·777 t)` on `n` points
/// of `[0, 1]`.
pub fn two_tone(n: usize) -> (Vec<f64>, Vec<f64>) {
    let t = linspace(0.0, 1.0, n);
    let x = t
        .iter()
        .map(|&t| (2.0 * 97.0 * PI * t).cos() + (2.0 * 777.0 * PI * t).cos())
        .collect();
    (t, x)
}

/// The extended Yale B faces (`allFaces.mat`): 192 × 168 images stored as columns.
#[derive(Clone, Debug)]
pub struct Faces {
    /// One image per column, `n · m = 32256` rows, values 0–255.
    pub faces: Mat,
    /// Number of images of each of the 38 people, in column order.
    pub nfaces: Vec<usize>,
    /// Image height (192).
    pub n: usize,
    /// Image width (168).
    pub m: usize,
}

impl Faces {
    /// Load `allFaces.mat`.
    ///
    /// # Errors
    ///
    /// If the file is missing (run `git submodule update --init`) or malformed.
    pub fn load() -> anyhow::Result<Self> {
        let path = data_path("allFaces.mat");
        anyhow::ensure!(
            path.exists(),
            "{} not found: run `git submodule update --init`",
            path.display()
        );
        let mat = load_mat(&path)?;
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "small non-negative integers stored as uint8"
        )]
        let count = |v: f64| v as usize;
        Ok(Self {
            faces: mat.matrix("faces")?,
            nfaces: mat.array("nfaces")?.data.into_iter().map(count).collect(),
            n: count(mat.scalar("n")?),
            m: count(mat.scalar("m")?),
        })
    }

    /// Column index of person `k`'s first image.
    pub fn start(&self, k: usize) -> usize {
        self.nfaces[..k].iter().sum()
    }

    /// Column `j` as a vector.
    pub fn column(&self, j: usize) -> Vec<f64> {
        self.faces.col(j).iter().copied().collect()
    }

    /// Columns `range` as a matrix.
    pub fn columns(&self, range: std::ops::Range<usize>) -> Mat {
        self.faces.subcols(range.start, range.len()).to_owned()
    }

    /// A face vector as an `n × m` image (column-major, as MATLAB stores it).
    pub fn image(&self, v: &[f64]) -> Mat {
        let n = self.n;
        Mat::from_fn(n, self.m, |i, j| v[i + j * n])
    }
}

/// The notebook's split for sparse representation classification: the first 30
/// images of each of the first 20 people for training, the next 20 for testing.
#[derive(Clone, Debug)]
pub struct SrcSplit {
    /// Training faces, 30 consecutive columns per person.
    pub train: Mat,
    /// Test faces, 20 consecutive columns per person.
    pub test: Mat,
}

/// Training images per person.
pub const N_TRAIN: usize = 30;
/// Test images per person.
pub const N_TEST: usize = 20;
/// People in the classification library.
pub const N_PEOPLE: usize = 20;

impl SrcSplit {
    /// Build the split from the full dataset.
    pub fn new(f: &Faces) -> Self {
        let rows = f.faces.nrows();
        let pick = |offset: usize, per: usize| {
            Mat::from_fn(rows, per * N_PEOPLE, |i, j| {
                f.faces[(i, f.start(j / per) + offset + j % per)]
            })
        };
        Self {
            train: pick(0, N_TRAIN),
            test: pick(N_TRAIN, N_TEST),
        }
    }
}

/// Downsample a face to 12 × 10 = 120 pixels exactly as the notebook does with
/// `skimage.transform.resize(..., anti_aliasing=True)`, flattened column-major.
pub fn downsample_face(f: &Faces, v: &[f64]) -> Vec<f64> {
    let small = resize(f.image(v).as_ref(), 12, 10);
    (0..10)
        .flat_map(|j| (0..12).map(move |i| (i, j)))
        .map(|(i, j)| small[(i, j)])
        .collect()
}

/// The SRC library `Θ`: every training face downsampled, columns scaled to unit norm.
/// Returns `Θ` and the column norms before scaling.
pub fn src_library(f: &Faces, train: &Mat) -> (Mat, Vec<f64>) {
    let cols: Vec<Vec<f64>> = (0..train.ncols())
        .map(|k| downsample_face(f, &train.col(k).iter().copied().collect::<Vec<_>>()))
        .collect();
    let norms: Vec<f64> = cols
        .iter()
        .map(|c| c.iter().map(|v| v * v).sum::<f64>().sqrt())
        .collect();
    let theta = Mat::from_fn(120, cols.len(), |i, k| cols[k][i] / norms[k]);
    (theta, norms)
}

/// The book's mustache mask (`mustache.jpg`), 1 where the face is kept, as a face
/// vector.
///
/// # Errors
///
/// If the image is missing or not 192 × 168.
pub fn mustache_mask(f: &Faces) -> anyhow::Result<Vec<f64>> {
    let img = skeg_lab::core::image_io::load_grayscale_with(
        data_path("mustache.jpg"),
        skeg_lab::core::image_io::GrayMethod::Mean,
    )?;
    anyhow::ensure!(
        (img.nrows(), img.ncols()) == (f.n, f.m),
        "mustache.jpg is {} × {}, expected {} × {}",
        img.nrows(),
        img.ncols(),
        f.n,
        f.m
    );
    // NumPy's `.astype(int)`: only pure white (exactly 1.0) survives.
    Ok((0..f.m)
        .flat_map(|j| (0..f.n).map(move |i| (i, j)))
        .map(|(i, j)| img[(i, j)].trunc())
        .collect())
}

/// Section 3.8's setup: an `r`-mode eigenface basis from the first 20 people
/// (mean-subtracted), and a test face from person 21 that the basis never saw.
#[derive(Clone, Debug)]
pub struct SensorSetup {
    /// `Ψ_r`: the leading `r` left singular vectors of the centred training faces.
    pub basis: Mat,
    /// The mean training face.
    pub mean: Vec<f64>,
    /// The held-out face to reconstruct.
    pub test: Vec<f64>,
}

impl SensorSetup {
    /// Build the basis with `r` modes.
    ///
    /// # Errors
    ///
    /// If the SVD fails.
    pub fn new(f: &Faces, r: usize) -> anyhow::Result<Self> {
        let train = f.columns(0..f.start(20));
        let mean = skeg_lab::core::linalg::row_means(train.as_ref());
        let centred = Mat::from_fn(train.nrows(), train.ncols(), |i, j| train[(i, j)] - mean[i]);
        let svd = skeg_lab::decomp::Svd::new(centred.as_ref())?;
        Ok(Self {
            basis: svd.u.subcols(0, r).to_owned(),
            mean,
            test: f.column(f.start(20)),
        })
    }

    /// Reconstruct the test face from its pixels at `sensors`:
    /// `x̂ = x̄ + Ψ_r (CΨ_r)⁺ (y − C x̄)`.
    ///
    /// # Errors
    ///
    /// If a sensor index is out of range.
    pub fn reconstruct(&self, sensors: &[usize]) -> anyhow::Result<Vec<f64>> {
        let y: Vec<f64> = sensors
            .iter()
            .map(|&i| self.test[i] - self.mean[i])
            .collect();
        let fluct = skeg_lab::sparse::reconstruct(self.basis.as_ref(), sensors, &y)?;
        Ok(fluct.iter().zip(&self.mean).map(|(a, b)| a + b).collect())
    }
}
